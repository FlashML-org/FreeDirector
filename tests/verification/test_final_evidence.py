# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Evidence binding for the final edit."""
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from freedirector import agent
from freedirector.inference import sampler
from freedirector.runtime import servers
from freedirector.codecs import viz
from freedirector.edit.execution import calls
from freedirector.edit.execution.session import Session
from freedirector.harness.composition import chains
from freedirector.harness import client, jobs
from freedirector.harness.composition import layertools as L
from freedirector.harness.verification import observations
from freedirector.harness import registry, tools
from freedirector.harness.verification import verify
from freedirector.video_agent import Video
from freedirector.video_agent.workflow import review, subject


def _peak_and_strong(before, after, *, interval=None, threshold=30):
    """Compact independent NumPy check (full numerical oracle lives in R/lab/replay_19_pairs.py)."""
    t0, t1 = interval if interval is not None else (0, len(before))
    strong = np.abs(after[t0:t1].astype(np.int16) - before[t0:t1].astype(np.int16)).sum(axis=-1) > int(threshold * 3)
    per = strong.reshape(t1 - t0, -1).sum(axis=1)
    best = int(np.argmax(per))
    return int(per.sum()), (int(t0 + best) if per[best] else None), int(per[best])


def _make_job(jobs_dir, job_id, frames, *, kind="import", prompt="A mug stands on a wooden table.",
              clip_path=None, source=None):
    d = jobs_dir / job_id
    d.mkdir(parents=True, exist_ok=True)
    viz.write_video(str(d / "video.mp4"), frames, fps=24)
    n, h, w = frames.shape[:3]
    job = {"id": job_id, "kind": kind, "prompt": prompt}
    if clip_path is not None:
        job.update(path=str(clip_path), span_s=n / 24)
    if source is not None:
        job["source"] = source
    (d / "record.json").write_text(json.dumps({"job": job, "canvas": [w, h, n]}))
    return str(d / "video.mp4")


class FinalEvidenceBinding(unittest.TestCase):
    """Verify F1 final-candidate binding across public dispatch, overlays, chains, provenance variants, and negative guards."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.jobs = self.root / "runs" / "jobs"
        self.n, self.h, self.w = 24, 32, 64
        self.src = np.full((self.n, self.h, self.w, 3), 100, np.uint8)
        self.mask = np.zeros((self.n, self.h, self.w), bool)
        self.mask[:, 8:24, 16:40] = True  # 16x24 = 384 px inside

        # Raw repair output peaks outside mask at frame 6 (600 px); finished restores exterior -> peak shifts to frame 20 (384 px).
        self.raw = self.src.copy()
        self.raw[18:23, 8:20, 16:36] = 210
        self.raw[20, 8:24, 16:40] = 220
        self.raw[6, 0:15, 0:40] = 220
        self.raw[5, 0:10, 0:30] = 210
        self.raw[12, 0:8, 0:64] = 250  # bright exterior on middle LOOK_AT frame 12 in raw only

        self.fin = self.src.copy()
        self.fin[:, 8:24, 16:40] = self.raw[:, 8:24, 16:40]

        self.clip = self.root / "clip.mp4"
        viz.write_video(str(self.clip), self.src, fps=24)
        self.src_vid = _make_job(self.jobs, "imp_src", self.src, clip_path=self.clip)
        self.raw_vid = _make_job(self.jobs, "rep_p2", self.raw, kind="repair", source="imp_src",
                                 prompt="A brass mug stands on a wooden table.")
        _make_job(self.jobs, "rep_p1", self.raw, kind="repair", source="imp_src",
                  prompt="A brass mug stands on a wooden table.")
        self.fin_mp4 = str(self.root / "finished.mp4")
        viz.write_video(self.fin_mp4, self.fin, fps=24)

        cv = sampler.canvas(self.w, self.h, self.n)
        self.latent_mask = self.root / "region.pt"
        torch.save(torch.ones((cv.latent_frames, *cv.latent_hw), dtype=torch.bool), self.latent_mask)

        self.enterContext(patch.object(agent, "RH", str(self.root)))
        self.enterContext(patch.object(client, "OUT", str(self.root / "runs" / "out")))
        self.enterContext(patch.object(client, "JOBS", str(self.jobs)))
        self.enterContext(patch.dict(calls.GROUNDED, clear=True))

    def _build_env(self, *, finish_path=None, composite_path=None, custom_restyle=None,
                   direct=False, span_interval=None, owned=False):
        caption = "A mug stands on a wooden table."
        found = dict(
            shot=[0.0, 1.0], found=True, t=0.3, chosen_by="yes", others=[], tried=[],
            ambiguous=False, verified=True,
            members=[dict(point=[0.4375, 0.5, 0.3], box=[0.25, 0.25, 0.625, 0.75],
                          p_yes=1.0, image="g.png", followed=None, confirm=[])],
        )
        session_dir = self.root / f"sess_{len(list(self.root.glob('sess_*')))}"
        session_dir.mkdir(parents=True, exist_ok=True)
        draft_mp4 = str(session_dir / "draft.mp4")
        viz.write_video(draft_mp4, self.src, fps=24)
        pass_counter = {"n": 0}
        tool_calls = []

        def fake_step(steps, name, **args):
            if name == "make_mask":
                res = {"file_spec": {"latent_file": str(self.latent_mask)}}
            elif name == "draft_tint":
                res = {"draft": draft_mp4}
            elif name == "import_video":
                res = {"job": "imp_src", "status": "done"}
            elif name == "repair":
                pass_counter["n"] += 1
                res = {"job": "rep_p1" if pass_counter["n"] == 1 else "rep_p2", "status": "done"}
            elif name == "finish_edit":
                res = {"video": finish_path or self.fin_mp4}
            elif name == "composite":
                res = {"video": composite_path or self.fin_mp4}
            else:
                raise AssertionError(f"unexpected chain step: {name}")
            steps.append({"tool": name, "arguments": args, **res})
            return res

        prog_path = str(session_dir / "program.json")
        traced = []
        if owned:
            Path(prog_path).write_text(json.dumps({"harness": "freedirector", "program": traced, "jobs": []}))
        session = SimpleNamespace(
            dir=str(session_dir),
            a=SimpleNamespace(video=str(self.clip), finish_edit=True, dry_run_only=False, keep_images=0,
                              max_renders=10, prompt_file=None, look_prompt_file=None,
                              reference=[], reference_video=[]),
            images=[], program=prog_path if owned else "", made=set(), jobs=[],
            prompts={}, video=None, tool_preview=False, invoked_tool=None, recipe_tool=None,
        )

        def run_tool(name, args):
            tool_calls.append((name, dict(args)))
            if name == "plan_span":
                first, end = span_interval if span_interval else (0, self.n)
                return {"first": first, "end": end, "arguments": {"path": str(self.clip), "frames": self.n, "fps": 24}}
            if name == "import_video":
                return {"job": "imp_src", "status": "done"}
            if name == "find_shots":
                return {"shots": [{"shot": 1, "start": 0.0, "end": 1.0}]}
            if name == "scene":
                return {"words": []}
            if name == "ground":
                return {"words": args.get("words") or args.get("query", "mug"), "query": args.get("words") or "mug",
                        "group": False, "warnings": [], "shots": [found], "found": True}
            if name == "detect":
                return {"samples": [{"t": 0.3, "boxes": [[0.25, 0.25, 0.625, 0.75]]}]}
            if name == "reword_edit":
                return {"prompt": "A brass mug stands on a wooden table.",
                        "pairs": [[caption, "A brass mug stands on a wooden table."]], "refused": []}
            if name == "ask":
                return {"answers": [{"answer": caption, "p_yes": 0.1}]}
            if name == "colour":
                return {"rgb": [0.75, 0.55, 0.2]}
            if name == "fuller_words":
                return {"phrase": args.get("words", "brass mug")}
            if name in ("restyle_by_repair", "check_edit", "frames"):
                if name == "restyle_by_repair" and custom_restyle is not None:
                    out = custom_restyle(args)
                else:
                    dry = bool(args.get("dry_run"))
                    out = registry.call(name, {k: v for k, v in args.items() if k != "dry_run"}, dry_run=dry)
            elif name == "finish_edit":
                out = {"video": finish_path or self.fin_mp4}
            elif name == "composite":
                out = {"video": composite_path or self.fin_mp4}
            elif name == "export_video":
                out = {"views": {"edited": {"path": args["layer_video"], "packets_verified": True,
                                            "video": {"packet_hashes_sha256": f"pkt_{os.path.basename(args['layer_video'])}"}}}}
            else:
                raise AssertionError(f"unexpected tool: {name} {args}")
            if owned and name in ("restyle_by_repair", "finish_edit", "composite", "export_video") and not args.get("dry_run"):
                traced.append({"tool": name, "arguments": dict(args), "result": out})
                Path(prog_path).write_text(json.dumps({"harness": "freedirector", "program": traced, "jobs": []}))
                session.made.update(jobs.made_files(name, out))
                for j in chains.made_renders(name, out):
                    if j not in session.jobs:
                        session.jobs.append(j)
            return out

        session.run_tool = run_tool
        offered = [{"function": {"name": n}} for n in registry.TOOLS]
        video = Video(session, agent.fn, offered)
        video.direct = direct
        session.video = video
        return video, session, tool_calls, fake_step, draft_mp4

    def test_restyle_no_leave_dispatch_proof_single_check_recipe_and_frames(self):
        """Real dispatch proof: single looked/judge call on finished.mp4, actor/take/recipe agree on peak 20, frames inspects stages."""
        video, session, _, fake_step, draft_mp4 = self._build_env(owned=True)
        looked_videos, judge_top_bands = [], []
        orig_looked = chains.looked

        def spy_looked(source, vid, *a, **kw):
            looked_videos.append(os.path.realpath(vid))
            return orig_looked(source, vid, *a, **kw)

        def fake_judge(judge, change, words, phrase, pairs, beside=False):
            band = float(np.asarray(Image.open(pairs[len(pairs) // 2][1]))[:4].mean())
            judge_top_bands.append(band)
            return {"check": "change", "met": band < 150.0, "score": 0.85,
                    "p": {"is_there": 0.9, "old_left": 0.1, "damage": 0.05 if band < 150.0 else 0.9, "natural": 0.85},
                    "pictures": pairs}

        with (
            patch.object(chains, "_step", side_effect=fake_step),
            patch.object(chains, "looked", side_effect=spy_looked),
            patch.object(L, "_pixels", return_value=self.mask),
            patch.object(servers, "encoders", return_value=["http://fake"]),
            patch.object(verify, "check_change", side_effect=fake_judge),
        ):
            res = video.call("edit_subject", {"action": "restyle", "query": "mug", "target": "brass mug"})
            take = video.takes.read(res["take"])
            with patch.object(observations, "temporal", side_effect=AssertionError("must reuse bound observations")):
                rec_donor = video.call("edit_recipe", {"query": "donor_retouch", "on": res["take"]})
                rec_fixes = video.call("edit_recipe", {"query": "fixes", "on": res["take"]})

        raw_strong, raw_peak, _ = _peak_and_strong(viz.read_video(self.src_vid), viz.read_video(self.raw_vid))
        fin_strong, fin_peak, fin_peak_px = _peak_and_strong(viz.read_video(self.src_vid), viz.read_video(self.fin_mp4))
        self.assertEqual((raw_peak, fin_peak), (6, 20))
        self.assertNotEqual(raw_strong, fin_strong)

        # Single final check + single semantic judge on finished.mp4 (never raw rep_p2/video.mp4).
        self.assertEqual(looked_videos, [os.path.realpath(self.fin_mp4)])
        self.assertEqual(len(judge_top_bands), 1)
        self.assertLess(judge_top_bands[0], 150.0)
        self.assertEqual(res["look"]["other things damaged"], "no (0.05)")

        # Actor response, take receipt, and both recipe lookups agree on finished totals & file identity.
        self.assertEqual(res["look"]["complete_scan"]["strong_pixels"], fin_strong)
        peak = res["look"]["complete_scan"]["peak"]
        self.assertEqual((peak["frame"], peak["pixels"]), (fin_peak, fin_peak_px))
        self.assertEqual(take["look"]["observations"]["provenance"]["video_stamp"]["path"], os.path.realpath(self.fin_mp4))
        self.assertTrue(observations.provenance_matches(
            take["look"]["observations"], source="imp_src", source_video=self.src_vid, video=self.fin_mp4,
            canvas=(self.w, self.h, self.n), visible_box=(0, 0, self.w, self.h), interval=[0, self.n]))
        self.assertEqual(rec_fixes["take"]["look"]["complete_scan"]["peak"]["frame"], fin_peak)
        rev = rec_donor["recipes"]["donor_retouch"]["observations"]["review"]
        self.assertEqual(rev["candidate"], self.fin_mp4)
        self.assertTrue(rev["transitions"])
        self.assertIn("retouch_call", res)

        # Real frames tool inspects source, draft, and earlier pass without promoting draft or blinding inherit_target.
        self.assertEqual((res["files"]["draft"], res["files"]["passes"]), (draft_mp4, ["rep_p1", "rep_p2"]))
        for target in (res["files"]["source"], res["files"]["draft"], res["files"]["passes"][0]):
            out = video.call("tool_call", {"name": "frames", "args": {"video": target, "indices": [0]}, "dry_run": False})
            self.assertTrue(out.get("sheet") and os.path.isfile(out["sheet"]))
        self.assertIsNone(jobs.layer_owner(draft_mp4, session.program))
        self.assertFalse((video.folder / "spans" / "rep_p1.json").exists())
        self.assertTrue((video.folder / "spans" / "rep_p2.json").exists())

    def test_protected_overlay_and_chained_edit_preserve_final_binding(self):
        """Overlay after finish_edit measures post-overlay composite; chained on='take1' binds independently."""
        comp = self.fin.copy()
        comp[20, 8:24, 16:40] = 100  # foreground occluder restores frame 20 -> peak moves to frame 19
        comp[19, 8:24, 16:40] = 225
        comp_mp4 = str(self.root / "composited.mp4")
        viz.write_video(comp_mp4, comp, fps=24)

        video, _, _, fake_step, _ = self._build_env(composite_path=comp_mp4)
        looked_videos = []
        orig_looked = chains.looked
        with (
            patch.object(chains, "_step", side_effect=fake_step),
            patch.object(chains, "looked", side_effect=lambda s, v, *a, **kw: (looked_videos.append(os.path.realpath(v)), orig_looked(s, v, *a, **kw))[1]),
            patch.object(L, "_pixels", return_value=self.mask),
            patch.object(servers, "encoders", return_value=[]),
        ):
            res1 = video.call("edit_subject", {"action": "restyle", "query": "mug", "target": "brass mug", "foreground": ["hand"]})
            take1 = video.takes.read(res1["take"])

            # Chained edit on take1 uses take1's finished video as source -> binds final look to take2's finished video.
            fin2 = comp.copy()
            fin2[14, 8:24, 16:40] = 235
            fin2_mp4 = str(self.root / "finished2.mp4")
            viz.write_video(fin2_mp4, fin2, fps=24)
            _make_job(self.jobs, "imp_take1", viz.read_video(comp_mp4), clip_path=comp_mp4,
                      prompt="A brass mug stands on a wooden table.")
            orig_run = video.session.run_tool
            video.session.run_tool = lambda n, a: (
                {"job": "imp_take1", "status": "done"} if n == "import_video"
                else {"video": fin2_mp4} if n == "finish_edit" else orig_run(n, a)
            )
            res2 = video.call("edit_subject", {"action": "restyle", "query": "mug", "target": "copper mug", "on": res1["take"]})
            take2 = video.takes.read(res2["take"])

        _, comp_peak, _ = _peak_and_strong(viz.read_video(self.src_vid), viz.read_video(comp_mp4))
        self.assertEqual(comp_peak, 19)
        self.assertEqual(looked_videos, [os.path.realpath(comp_mp4), os.path.realpath(fin2_mp4)])
        self.assertEqual(res1["look"]["complete_scan"]["peak"]["frame"], 19)
        self.assertEqual(res1["files"]["pre_overlay"], self.fin_mp4)
        self.assertIn("pre_overlay_export_call", res1)
        self.assertEqual(take1["look"]["observations"]["provenance"]["video_stamp"]["path"], os.path.realpath(comp_mp4))
        self.assertEqual((res2["on"], res2["files"]["video"], res2["look"]["complete_scan"]["peak"]["frame"]),
                         ("take1", fin2_mp4, 14))
        self.assertEqual(take2["look"]["observations"]["provenance"]["video_stamp"]["path"], os.path.realpath(fin2_mp4))

    def test_provenance_revalidation_variants_and_missing_or_incomplete_stay_explicit(self):
        """Matching path overwritten, stale scope, missing/incomplete/static/wrong-grid/missing-source, and scoped check_path."""
        # 1. Backward compatibility: Session positional fields + check_edit positional dry_run + scoped check_path.
        self.assertEqual(list(inspect.signature(Session).parameters)[:6],
                         ["max_renders", "needs_plan", "dry_run", "program", "runner", "judge"])
        self.assertTrue(tools.check_edit("imp_src", self.fin_mp4, "restyle", "mug", "brass mug",
                                         None, None, None, False, None, True)["dry_run"])
        scoped_new = self.mask.copy()
        scoped_new[:7] = scoped_new[12:] = False
        with patch.object(L, "_pixels", return_value=self.mask), patch.object(L, "_whole", return_value=scoped_new), \
                patch.object(servers, "encoders", return_value=[]):
            scoped = tools.check_edit("imp_src", self.fin_mp4, "replace", "mug", "brass mug",
                                      new_query="brass mug", interval=[7, 12])
            bad_iv = tools.check_edit("imp_src", self.fin_mp4, "replace", "mug", "brass mug",
                                      new_query="brass mug", interval=[12, 7])
        self.assertEqual(scoped["path"], verify.check_path(self.mask[7:12], scoped_new[7:12]))
        self.assertTrue(scoped["path"]["met"])
        self.assertNotIn("path", bad_iv)
        self.assertEqual(bad_iv["observations"]["reason"], "invalid_visible_interval")

        # 2. Incomplete observations in chains.looked NEVER authorize met=True even when judge says met=True.
        with patch.object(L, "_pixels", return_value=self.mask), \
                patch.object(L, "_visible_view", side_effect=registry.ToolError("unknown visible crop")), \
                patch.object(servers, "encoders", return_value=["http://fake"]), \
                patch.object(verify, "check_change", return_value={"check": "change", "met": True, "score": 0.9, "p": {}}):
            inc_look = chains.looked("imp_src", self.fin_mp4, [self.mask], "restyle", "mug", "brass mug")
        self.assertFalse(inc_look["observations"]["complete"])
        self.assertIsNone(inc_look["met"])

        # 3. Shared fixture for _bind_final_look provenance variants (in-place overwrite, stale scope, missing obs,
        #    static/incomplete/wrong-grid, missing source, and check_edit returning missing obs).
        video, session, tool_calls, _, _ = self._build_env()
        made = SimpleNamespace(id="rep_p2", call={"tool": "restyle_by_repair", "args": {"query": "mug", "phrase": "brass mug"}})

        def run_bind(cand_path, prior_obs, *, span=None, res_extra=None):
            res = {"take_job": "rep_p2", **({"look": {"check": "change", "met": True, "score": 0.9, "p": {}, "observations": prior_obs}}
                                            if prior_obs is not None else {}), **(res_extra or {})}
            ev = {}
            subject._bind_final_look(video, "restyle", "imp_src", "mug", "brass mug", made, res, ev,
                                     cand_path, span or [0, self.n], self.n)
            return res, ev

        with patch.object(L, "_pixels", return_value=self.mask), patch.object(servers, "encoders", return_value=[]):
            # 3a. Matching path modified in place -> stale stamp rejected, revalidated on new pixels (peak 11).
            same_mp4 = str(self.root / "same_path.mp4")
            viz.write_video(same_mp4, self.raw, fps=24)
            stale_obs = chains.looked("imp_src", same_mp4, [self.mask], "restyle", "mug", "brass mug")["observations"]
            alt = self.src.copy()
            alt[11, 8:24, 16:40] = 225
            viz.write_video(same_mp4, alt, fps=24)
            res_ip, _ = run_bind(same_mp4, stale_obs)
            self.assertEqual(res_ip["look"]["observations"]["peak"]["frame"], 11)

            # 3b. Stale scope ([0, 24) vs [4, 20)) -> revalidates on exact sub-interval [4, 20).
            full_obs = chains.looked("imp_src", self.fin_mp4, [self.mask], "restyle", "mug", "brass mug")["observations"]
            res_sc, _ = run_bind(self.fin_mp4, full_obs, span=[4, 20])
            sc_strong, sc_peak, _ = _peak_and_strong(viz.read_video(self.src_vid), viz.read_video(self.fin_mp4), interval=(4, 20))
            self.assertEqual((res_sc["look"]["observations"]["frames"], res_sc["look"]["observations"]["peak"]["frame"],
                              res_sc["look"]["observations"]["strong_pixels"]), (16, sc_peak, sc_strong))

            # 3c. Missing observations -> revalidates; truly static -> no transitions required; wrong grid -> explicit incomplete.
            res_mo, _ = run_bind(self.fin_mp4, None, res_extra={"look": {"check": "change", "met": True, "score": 0.9, "p": {}}})
            self.assertEqual(res_mo["look"]["observations"]["peak"]["frame"], 20)
            static_mp4 = str(self.root / "static.mp4")
            viz.write_video(static_mp4, self.src, fps=24)
            res_st, _ = run_bind(static_mp4, None)
            self.assertEqual((res_st["look"]["observations"]["complete"], res_st["look"]["observations"]["strong_pixels"]), (True, 0))
            self.assertEqual(review.take_transitions(video, {"look": res_st["look"]}, "imp_src", static_mp4, [0, self.n], allow_scan=False)[0], [])

            wrong_mp4 = str(self.root / "wrong_grid.mp4")
            viz.write_video(wrong_mp4, np.full((self.n, 16, 32, 3), 100, np.uint8), fps=24)
            res_wg, _ = run_bind(wrong_mp4, None)
            self.assertEqual((res_wg["look"]["observations"]["complete"], res_wg["look"]["observations"]["reason"], res_wg["look"]["met"]),
                             (False, "unauthorized_candidate", None))
            direct_wg = chains.looked("imp_src", wrong_mp4, [self.mask], "restyle", "mug", "brass mug")
            self.assertEqual((direct_wg["observations"]["complete"], direct_wg["observations"]["reason"], direct_wg["met"]),
                             (False, "shape_mismatch", None))

            # 3d. check_edit returning missing observations -> rejected as stale_final_check.
            orig_run = session.run_tool
            session.run_tool = lambda n, a: {"check": "change", "met": True, "score": 0.9, "p": {}} if n == "check_edit" else orig_run(n, a)
            res_bo, _ = run_bind(self.fin_mp4, None)
            self.assertEqual(res_bo["look"]["observations"]["reason"], "stale_final_check")
            self.assertIsNone(res_bo["look"]["met"])
            session.run_tool = orig_run

            # 3e. Missing source video -> explicit missing_source_video (never keeps stale met=True).
            os.unlink(self.src_vid)
            res_ms, _ = run_bind(self.fin_mp4, None, res_extra={"look": {"check": "change", "met": True, "score": 0.9, "p": {}}})
            self.assertEqual(res_ms["look"]["observations"]["reason"], "missing_source_video")
            self.assertIsNone(res_ms["look"]["met"])

            # 3f. remove_by_layers deliberately absent look stays absent (no unplanned check_edit); stale look still re-checks.
            viz.write_video(self.src_vid, self.src, fps=24)
            rem_made = SimpleNamespace(id=self.fin_mp4, call={"tool": "remove_by_layers", "args": {"query": "mug"}})
            calls_before = len(tool_calls)
            res_abs, ev_abs = {"take": self.fin_mp4}, {}
            subject._bind_final_look(video, "remove", "imp_src", "mug", None, rem_made, res_abs, ev_abs,
                                     self.fin_mp4, [0, self.n], self.n)
            self.assertNotIn("look", res_abs)
            self.assertEqual(len(tool_calls), calls_before)
            res_rem_stale = {"take": self.fin_mp4, "look": {"check": "place", "met": True, "score": 0.9, "p": {}, "observations": stale_obs}}
            subject._bind_final_look(video, "remove", "imp_src", "mug", None, rem_made, res_rem_stale, {},
                                     self.fin_mp4, [0, self.n], self.n)
            self.assertEqual(res_rem_stale["look"]["observations"]["peak"]["frame"], 20)

    def test_direct_multi_try_raw_contract_and_stage_files_negative_guards(self):
        """direct=True preserves compact raw_look + refreshes final; raw verify=True intact; _stage_files rejects invalid artifacts."""
        video, _, _, fake_step, _ = self._build_env(direct=True)
        looked_videos = []
        orig_looked = chains.looked
        with (
            patch.object(chains, "_step", side_effect=fake_step),
            patch.object(chains, "looked", side_effect=lambda s, v, *a, **kw: (looked_videos.append(os.path.realpath(v)), orig_looked(s, v, *a, **kw))[1]),
            patch.object(L, "_pixels", return_value=self.mask),
            patch.object(servers, "encoders", return_value=[]),
        ):
            res = video.call("edit_subject", {"action": "restyle", "query": "mug", "target": "brass mug"})
            take = video.takes.read(res["take"])
            raw_res = registry.call("restyle_by_repair", {
                "source": "imp_src", "query": "mug",
                "prompt": "A brass mug stands on a wooden table.", "phrase": "brass mug",
            })

        self.assertEqual((looked_videos[0], looked_videos[1]), (os.path.realpath(self.raw_vid), os.path.realpath(self.fin_mp4)))
        self.assertEqual((res["look"]["observations"]["peak"]["frame"], take["result"]["raw_look"]["peak"]["frame"]), (20, 6))
        self.assertNotIn("observations", take["result"]["raw_look"])
        self.assertEqual(os.path.realpath(looked_videos[2]), os.path.realpath(self.raw_vid))
        self.assertIn("look", raw_res)

        # _stage_files negative guards: forged outside path, symlink, foreign job, nonexistent job, and missing calls trace.
        _make_job(self.jobs, "foreign_src", self.src, clip_path=self.clip)
        _make_job(self.jobs, "foreign_p1", self.raw, kind="repair", source="foreign_src")
        outside_mp4 = str(Path(self.enterContext(tempfile.TemporaryDirectory())) / "outside.mp4")
        viz.write_video(outside_mp4, self.src, fps=24)
        link_mp4 = str(self.root / "link_draft.mp4")
        os.symlink(self.fin_mp4, link_mp4)
        local_draft = str(self.root / "untraced.mp4")
        viz.write_video(local_draft, self.src, fps=24)

        for kept in (
            {"source": "imp_src", "draft": outside_mp4, "passes": ["foreign_p1", "rep_p2"],
             "calls": [{"tool": "draft_tint", "arguments": {"source": "imp_src"}, "draft": outside_mp4},
                       {"tool": "repair", "job": "foreign_p1"}, {"tool": "repair", "job": "rep_p2"}]},
            {"source": "imp_src", "draft": link_mp4, "passes": ["nonexistent_job", "rep_p2"],
             "calls": [{"tool": "draft_tint", "arguments": {"source": "imp_src"}, "draft": link_mp4},
                       {"tool": "repair", "job": "nonexistent_job"}, {"tool": "repair", "job": "rep_p2"}]},
            {"source": "imp_src", "draft": local_draft, "passes": ["rep_p1", "rep_p2"]},  # missing positive calls trace
        ):
            self.assertEqual(subject._stage_files(video, "imp_src", kept), (None, []))

        # Multi-try direct retry: discarded attempt's draft/passes are NOT exposed on the chosen retry.
        draft_bad = str(self.root / "discarded.mp4")
        viz.write_video(draft_bad, self.src, fps=24)
        _make_job(self.jobs, "rep_cells", self.raw, kind="repair", source="imp_src")
        attempts = {"n": 0}

        def two_try(args):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return {"source": "imp_src", "region": {}, "draft": draft_bad, "passes": ["rep_p1", "rep_p2"],
                        "take_job": "rep_p2", "look": {"p": {"is_there": 0.1, "old_left": 0.9}, "score": -1.2, "met": False},
                        "calls": [{"tool": "draft_tint", "arguments": {"source": "imp_src"}, "draft": draft_bad},
                                  {"tool": "repair", "job": "rep_p1"}, {"tool": "repair", "job": "rep_p2"}]}
            return {"source": "imp_src", "region": {}, "passes": ["rep_cells"], "take_job": "rep_cells",
                    "look": {"p": {"is_there": 0.9, "old_left": 0.1}, "score": 0.8, "met": True},
                    "calls": [{"tool": "repair", "job": "rep_cells"}]}

        video_d, _, _, _, _ = self._build_env(direct=True, custom_restyle=two_try)
        with patch.object(L, "_pixels", return_value=self.mask), patch.object(servers, "encoders", return_value=[]):
            res_d = video_d.call("edit_subject", {"action": "restyle", "query": "mug", "target": "brass mug"})
        self.assertEqual(res_d["take_job"], "rep_cells")
        self.assertNotIn("draft", res_d)
        self.assertNotIn("passes", res_d)


if __name__ == "__main__":
    unittest.main()
