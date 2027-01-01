# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Reachable owned retouch offer derivation, focused review evidence/sheets, and fail-closed validation."""
import json
import os
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from freedirector import agent
from freedirector.codecs import viz
from freedirector.harness import ToolError, client
from freedirector.harness.verification import observations, sheets
from freedirector.video_agent import Video
from freedirector.video_agent.workflow import review, subject
from freedirector.video_agent.recipes import context
from tests.media.test_film_audio import silent_video


def _write_scene(path, frames=24, w=96, h=64, *, edit_span=None, edit_box=None, pad_edit=False):
    arr = np.full((frames, h, w, 3), (60, 80, 100), dtype=np.uint8)
    for t in range(frames):
        arr[t, 12:24, 10 + t:22 + t] = (140, 120, 90)
    if edit_span and edit_box:
        t0, t1 = edit_span
        x0, y0, x1, y1 = edit_box
        arr[t0:t1, y0:y1, x0:x1] = (235, 30, 30)
    if pad_edit:
        arr[:, :, :8] = 250
    viz.write_video(str(path), arr, fps=24, crf=8)
    return arr


def _record_import(job_id, video_path, canvas, *, source_box=None, tail_frames=0):
    jdir = Path(client.job_dir(job_id))
    jdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(video_path, jdir / "video.mp4")
    rec = {
        "job": {"id": job_id, "kind": "import", "prompt": "A scene.", "path": str(video_path),
                "span_s": canvas[2] / 24, **({"pad": True} if source_box else {})},
        "canvas": list(canvas),
    }
    if source_box:
        rec["source_box"] = list(source_box)
    if tail_frames:
        rec["tail_frames"] = tail_frames
    (jdir / "record.json").write_text(json.dumps(rec))


def _write_program(program_path, tool_name, source_job, out_video):
    key = "video" if tool_name in ("finish_edit", "composite") else "take"
    args = {"original": source_job, "edited": "gen01"} if tool_name == "finish_edit" else {"source": source_job}
    rec = {"version": 1, "program": [{"tool": tool_name, "arguments": args, "result": {key: str(out_video)}}]}
    Path(program_path).write_text(json.dumps(rec))


def _make_session_video(root, clip, *, keep_images=2, direct=False, dry_run_only=False, finish_edit=True):
    sess_dir = root / "session"
    sess_dir.mkdir(parents=True, exist_ok=True)
    a = types.SimpleNamespace(
        session=str(sess_dir), video=str(clip), take=None, reference=[], reference_video=[],
        docs=[], finish_edit=finish_edit, dry_run_only=dry_run_only, keep_images=keep_images,
        prompt_file=None, look_prompt_file=None, max_renders=0, max_hours=None, effort=None,
        code=False, plan_only=False, tools=None,
    )
    s = agent.Session(a)
    offered = agent.offered(agent.harness_tools() + agent.own_tools([]), True)
    v = Video(s, agent.fn, offered, direct_edit=direct)
    s.video = v
    s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in v.tools}
    s.allowed = set(s.offered)
    return s, v


class ReviewAndRetouchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="test_m3_"))
        self.env = patch.dict(os.environ, {"FREEDIRECTOR_HOME": str(self.tmp)})
        self.env.start()
        self.out_patch = patch.object(client, "OUT", str(self.tmp / "runs" / "harness"))
        self.out_patch.start()
        self.jobs_patch = patch.object(client, "JOBS", str(self.tmp / "runs" / "jobs"))
        self.jobs_patch.start()
        Path(client.OUT, "layers").mkdir(parents=True, exist_ok=True)
        Path(client.OUT, "finish").mkdir(parents=True, exist_ok=True)

        self.clip = self.tmp / "clip.mp4"
        silent_video(self.clip, 24, 24)
        self.src_vid = self.tmp / "src_grid.mp4"
        _write_scene(self.src_vid, frames=24, w=96, h=64)
        self.source = "srcroot01"
        _record_import(self.source, self.src_vid, [96, 64, 24], source_box=[8, 4, 88, 60], tail_frames=4)

        self.layer = Path(client.OUT) / "finish" / "root_edit.mp4"
        _write_scene(self.layer, frames=24, w=96, h=64, edit_span=(6, 10), edit_box=(32, 18, 60, 42), pad_edit=True)
        self.delivered = self.tmp / "delivered.mp4"
        shutil.copy2(self.layer, self.delivered)

    def tearDown(self):
        self.jobs_patch.stop()
        self.out_patch.stop()
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _seed_verified_root(self, session, box, *, draft=None, source=None, with_program=True,
                            with_made=True, masks=None, retouch_call=None, on=None,
                            unresolved=None, manual_export_call=None, partial=None,
                            delivered=True, interval=(2, 20), look=None):
        src = source or self.source
        vid = str(draft or self.layer)
        (box.folder / "spans").mkdir(exist_ok=True)
        (box.folder / "spans" / f"{src}.json").write_text(json.dumps({
            "first": interval[0], "end": interval[1], "target": "A scene.",
        }))
        if with_program:
            _write_program(session.program, "finish_edit", src, vid)
        if with_made:
            session.made.add(os.path.abspath(vid))
        deliv_key = box.handles.save("export_video", "layer", dict(
            edited=src, layer_video=vid, start=interval[0], frames=interval[1] - interval[0]))
        delivery = dict(name="export_video", reuse=deliv_key, args={})
        result = dict(route="replace", way="cells", source=src, take_job="gen01", warnings=[])
        if masks is not None:
            result["masks"] = masks
        if retouch_call is not None:
            result["retouch_call"] = retouch_call
        if unresolved is not None:
            result["unresolved"] = unresolved
        if manual_export_call is not None:
            result["manual_export_call"] = manual_export_call
        if partial is not None:
            result["partial"] = partial
        if look is not None:
            result["look"] = look
        take = box.takes.add(
            on=on, root=src, source=src, frames=interval[1] - interval[0],
            action="replace", query="object", target="red box", how={}, way="cells",
            prompt="A scene.", video=vid, delivery=delivery, job="gen01",
            **({"look": look} if look is not None else {}),
        )
        if delivered:
            take = {**take, "delivered": str(self.delivered)}
        derived = review.derive_retouch_offer(box, take, result, {})
        if derived:
            result["retouch_call"] = derived
        box.takes.write({**take, "result": result})
        return take["take"], derived

    def test_verified_root_derives_offer_lookup_is_readonly_and_preview_blocks_post_drift_apply(self):
        session, box = _make_session_video(self.tmp, self.clip, keep_images=4)
        t1, derived = self._seed_verified_root(session, box)
        self.assertIsNotNone(derived)
        self.assertEqual(derived["name"], "layer_retouch")
        self.assertTrue(derived["dry_run"])

        # Unrelated lookups (browse, fixes, delivery, multi-match) NEVER scan temporally.
        with patch.object(observations, "temporal", wraps=observations.temporal) as spy_temp:
            handles_before = set(box.handles.directory.glob("*.json"))
            box.call("edit_recipe", {"query": "", "on": t1})
            box.call("edit_recipe", {"query": "fixes", "on": t1})
            box.call("edit_recipe", {"query": "delivery", "on": t1})
            box.call("edit_recipe", {"query": "repair", "on": t1})  # multi-match -> _fit -> allow_scan=False
            self.assertEqual(spy_temp.call_count, 0)
            self.assertEqual(set(box.handles.directory.glob("*.json")), handles_before)

            # Explicit single contextual donor_retouch runs ONE bounded scan, stays read-only on handles,
            # returns verified retouch_call + full-canvas review evidence + ONE paired source/result sheet.
            dr = box.call("edit_recipe", {"query": "donor_retouch", "on": t1})["recipes"]["donor_retouch"]
            self.assertEqual(spy_temp.call_count, 1)
            self.assertEqual(set(box.handles.directory.glob("*.json")), handles_before)
            self.assertEqual(dr["call"]["reuse"], derived["reuse"])
            self.assertIn(review.DONOR_RECIPE_ADVICE, dr["recovery"])
            self.assertEqual(json.dumps(dr).count(review.DONOR_RECIPE_ADVICE), 1)

            rev = dr["observations"]["review"]
            self.assertEqual(rev["source"], self.source)
            self.assertEqual(rev["candidate"], str(self.layer))
            self.assertEqual(rev["visible_box_px"], [8, 4, 88, 60])
            self.assertEqual(rev["visible_interval"], [2, 20])
            self.assertEqual(rev["coordinate_space"], "full_canvas_px")
            self.assertEqual(rev["caption"], review.EVIDENCE_CAPTION)
            pairs = sorted(tr["pair_frames"] for tr in rev["transitions"])
            self.assertEqual(pairs, [[5, 6], [9, 10]])
            for tr in rev["transitions"]:
                bx0, by0, bx1, by1 = tr["approx_box_px"]
                self.assertGreaterEqual(bx0, 8)
                self.assertGreaterEqual(by0, 4)
                self.assertLessEqual(bx1, 88)
                self.assertLessEqual(by1, 60)

            sheet_info = rev["sheet"]
            self.assertEqual(sheet_info["rows"], ["source", "result"])
            self.assertTrue(os.path.isfile(sheet_info["path"]))
            self.assertEqual(len(session.images), 1)

            # Second identical lookup reuses memo (zero duplicate temporal scan!) and does NOT duplicate sheet!
            dr2 = box.call("edit_recipe", {"query": "donor_retouch", "on": t1})["recipes"]["donor_retouch"]
            self.assertEqual(spy_temp.call_count, 1)
            self.assertEqual(len(session.images), 1)
            self.assertEqual(dr2["observations"]["review"]["sheet"]["path"], sheet_info["path"])

        # Preview via public dispatch tool_call using the derived offer.
        patch_spec = [dict(
            keys=[[6, 32, 18, 60, 18, 60, 42, 32, 42],
                  [9, 32, 18, 60, 18, 60, 42, 32, 42]],
        )]
        with patch.object(session, "run_tool", return_value={
            "dry_run": True, "geometry_available": True, "canvas": {"width": 96, "height": 64, "frames": 24},
            "visible_interval": [0, 20],
            "patches": [{"index": 0, "donor_source": "source", "covered_interval": [6, 10],
                         "proposed_polygon_bounds_px": [32.0, 18.0, 60.0, 42.0]}],
        }):
            preview = box.call("tool_call", {
                "name": "layer_retouch", "reuse": derived["reuse"],
                "args": {"patches": patch_spec}, "dry_run": True,
            })
        self.assertTrue(preview["dry_run"])
        prepared = preview["prepared"]
        self.assertEqual(prepared["name"], "layer_retouch")

        # Post-preview drift: mutating the draft video OR changing program ownership MUST block stale apply!
        self.layer.write_bytes(self.layer.read_bytes() + b"\x00")
        with self.assertRaises(ToolError):
            box.call("tool_call", prepared)

        # Even if draft bytes were restored, changing program ownership MUST still block stale apply!
        _write_scene(self.layer, frames=24, w=96, h=64, edit_span=(6, 10), edit_box=(32, 18, 60, 42), pad_edit=True)
        # Re-preview clean so layer_sha256 matches, then tamper program.json ownership.
        with patch.object(session, "run_tool", return_value={"dry_run": True, "geometry_available": True, "patches": []}):
            fresh_prev = box.call("tool_call", {
                "name": "layer_retouch", "reuse": derived["reuse"],
                "args": {"patches": patch_spec}, "dry_run": True,
            })
        _write_program(session.program, "finish_edit", "other_source", self.layer)
        with self.assertRaises(ToolError):
            box.call("tool_call", fresh_prev["prepared"])

    def test_negative_cases_fail_closed(self):
        session, box = _make_session_video(self.tmp, self.clip, keep_images=0)

        # 1. Missing program trace / not in session.made -> no offer derived.
        _, d_noprog = self._seed_verified_root(session, box, with_program=False)
        self.assertIsNone(d_noprog)
        session.made.clear()
        _, d_nomade = self._seed_verified_root(session, box, with_made=False)
        self.assertIsNone(d_nomade)

        # 2. Wrong owner in program.json -> no offer derived.
        _, d_wrong_owner = self._seed_verified_root(session, box, with_program=False)
        _write_program(session.program, "finish_edit", "wrong_src", self.layer)
        t_wo, d_wo = self._seed_verified_root(session, box, with_program=False)
        self.assertIsNone(d_wo)

        # 3. Cropped export draft (80x56 on 96x64 canvas) -> rejected!
        cropped = Path(client.OUT) / "finish" / "cropped.mp4"
        _write_scene(cropped, frames=24, w=80, h=56)
        _, d_crop = self._seed_verified_root(session, box, draft=cropped)
        self.assertIsNone(d_crop)

        # 4. Chained take (on="take1") -> NEVER auto-bound!
        _, d_chain = self._seed_verified_root(session, box, on="take1")
        self.assertIsNone(d_chain)

        # 5. Unresolved, partial, manual-only, or invalid mask -> NEVER auto-bound and NEVER bypasses invalid mask!
        _, d_unres = self._seed_verified_root(session, box, unresolved={"share_of_hole": 0.2})
        self.assertIsNone(d_unres)
        _, d_part = self._seed_verified_root(session, box, partial={"draft": str(self.layer)})
        self.assertIsNone(d_part)
        _, d_man = self._seed_verified_root(session, box, manual_export_call={"name": "export_video"})
        self.assertIsNone(d_man)

        bad_mask = self.tmp / "wrong_mask.npz"
        np.savez(bad_mask, tint_source="unrelated_job")
        _, d_mask = self._seed_verified_root(session, box, masks=str(bad_mask))
        self.assertIsNone(d_mask)

        # 6. Stale existing retouch_call -> NEVER rebound!
        _, d_stale = self._seed_verified_root(session, box, retouch_call={"name": "layer_retouch", "reuse": "0" * 20, "args": {}})
        self.assertIsNone(d_stale)

        # 7. Malformed / mixed arguments on valid_call -> fail closed!
        t_ok, valid_offer = self._seed_verified_root(session, box)
        self.assertIsNotNone(valid_offer)
        for bad in (
            {**valid_offer, "recipe": "donor_retouch"},
            {**valid_offer, "extra": 1},
            {**valid_offer, "dry_run": "yes"},
            {**valid_offer, "args": {"dry_run": False}},
            {**valid_offer, "name": "composite"},
        ):
            clean, _ = context.valid_call(box, bad, expected_tool="layer_retouch", expected_kinds=("retouch",),
                                          source=self.source, video=str(self.layer))
            self.assertIsNone(clean)

        # 8. Unsupported tool / finish_edit=False -> returns None.
        s_off, b_off = _make_session_video(self.tmp / "off", self.clip, finish_edit=False)
        _, d_off = self._seed_verified_root(s_off, b_off)
        self.assertIsNone(d_off)

    def test_keep_images_off_direct_and_clean_normal_route_without_transitions(self):
        # 1. Clean identical draft -> no transitions -> no review object, no extra sheets, take stays usable.
        clean_layer = Path(client.OUT) / "finish" / "clean.mp4"
        shutil.copy2(self.src_vid, clean_layer)
        s_clean, b_clean = _make_session_video(self.tmp / "clean", self.clip, keep_images=4)
        t_clean, offer = self._seed_verified_root(s_clean, b_clean, draft=clean_layer)
        self.assertIsNotNone(offer)
        dr = b_clean.call("edit_recipe", {"query": "donor_retouch", "on": t_clean})["recipes"]["donor_retouch"]
        self.assertNotIn("review", dr["observations"])
        self.assertEqual(s_clean.images, [])

        # 2. keep_images=0 returns structured review evidence WITHOUT attaching any image to session.images.
        s_noimg, b_noimg = _make_session_video(self.tmp / "noimg", self.clip, keep_images=0)
        t_noimg, _ = self._seed_verified_root(s_noimg, b_noimg)
        dr_noimg = b_noimg.call("edit_recipe", {"query": "donor_retouch", "on": t_noimg})["recipes"]["donor_retouch"]
        self.assertIn("review", dr_noimg["observations"])
        self.assertNotIn("sheet", dr_noimg["observations"]["review"])
        self.assertEqual(s_noimg.images, [])

        # 3. Direct non-agent execution runs no fresh scan and attaches zero images;
        # lazy text evidence is still returned when an aligned observation already exists.
        s_dir, b_dir = _make_session_video(self.tmp / "direct", self.clip, keep_images=4, direct=True)
        t_dir, _ = self._seed_verified_root(s_dir, b_dir)
        with patch.object(observations, "temporal", side_effect=AssertionError("direct must not scan")):
            dr_dir = b_dir.call("edit_recipe", {"query": "donor_retouch", "on": t_dir})["recipes"]["donor_retouch"]
        self.assertNotIn("review", dr_dir["observations"])
        self.assertEqual(s_dir.images, [])
        src_arr = viz.read_video(str(self.src_vid))
        lay_arr = viz.read_video(str(self.layer))
        mask = np.zeros(src_arr.shape[:3], dtype=bool)
        mask[:, 18:42, 32:60] = True
        obs = observations.measure(
            src_arr[2:20], lay_arr[2:20], mask[2:20], 18, 30,
            visible_box=(8, 4, 88, 60), frame_offset=2, full_canvas=(96, 64),
        )
        obs["provenance"] = observations.build_provenance(self.source, client.video(self.source), str(self.layer))
        tk = b_dir.takes.read(t_dir)
        tk["look"] = {"observations": obs}
        b_dir.takes.write(tk)
        dr_dir_obs = b_dir.call("edit_recipe", {"query": "donor_retouch", "on": t_dir})["recipes"]["donor_retouch"]
        self.assertIn("review", dr_dir_obs["observations"])
        self.assertNotIn("sheet", dr_dir_obs["observations"]["review"])
        self.assertEqual(s_dir.images, [])

    def test_sheets_render_row_labels_preserves_ref_video_contract(self):
        out_png = str(self.tmp / "paired.png")
        res = sheets.render([str(self.src_vid), str(self.layer)], [0.25, 0.3], None, None, "compact", 24,
                            out_png, row_labels=("source", "result"))
        self.assertTrue(os.path.isfile(out_png))
        self.assertEqual(res["rows"], ["ref", "video"])
        self.assertEqual(set(res["frames"]), {"ref", "video"})
        self.assertEqual(res["row_labels"], ["source", "result"])

    def test_real_subject_run_derives_offer_and_previews_via_public_dispatch(self):
        """Real take creation through subject.run -> edit_recipe(donor_retouch) -> real layer_retouch preview."""
        from freedirector.harness.composition import layertools
        session, box = _make_session_video(self.tmp / "e2e", self.clip, keep_images=4)
        (box.folder / "spans").mkdir(exist_ok=True)
        (box.folder / "spans" / f"{self.source}.json").write_text(json.dumps({
            "first": 2, "end": 20, "target": "A red cube.",
        }))
        src_arr = viz.read_video(str(self.src_vid))
        lay_arr = viz.read_video(str(self.layer))
        mask = np.zeros(src_arr.shape[:3], dtype=bool)
        mask[:, 18:42, 32:60] = True
        obs = observations.measure(
            src_arr[2:20], lay_arr[2:20], mask[2:20], 18, 30,
            visible_box=(8, 4, 88, 60), frame_offset=2, full_canvas=(96, 64),
        )
        obs["provenance"] = observations.build_provenance(self.source, client.video(self.source), str(self.layer))
        look = {"check": "change", "met": None, "score": 0.0, "p": {}, "observations": obs}
        sheet_png = str(self.tmp / "e2e_sheet.png")
        sheets.render([str(self.src_vid), str(self.layer)], [0.25, 0.5], None, None, "compact", 24, sheet_png)

        def fake_run_tool(name, args):
            if name == "ask":
                return {"answers": [{"answer": "A cube sits on a table."}]}
            if name == "import_video":
                return {"job": self.source, "status": "done"}
            if name == "find_shots":
                return {"shots": [{"shot": 1, "start": 0.0, "end": 20 / 24}]}
            if name == "ground":
                return {"words": args["words"], "query": args.get("query") or args["words"], "group": False,
                        "warnings": [], "shots": [{
                            "shot": [0.0, 20 / 24], "found": True, "t": 0.3, "chosen_by": "yes",
                            "others": [], "tried": [], "ambiguous": False, "verified": True,
                            "members": [{"point": [0.5, 0.5, 0.3], "box": [0.3, 0.3, 0.7, 0.7],
                                         "p_yes": 1.0, "image": "g.png", "followed": None, "confirm": []}],
                        }]}
            if name == "scene":
                return {"words": []}
            if name == "fuller_words":
                return {"words": args["words"], "phrase": "red cube"}
            if name == "reword_edit":
                return {"prompt": "A red cube sits on a table.", "pairs": [["cube", "red cube"]], "refused": []}
            if name == "detect":
                return {"samples": []}
            if name == "restyle_by_repair":
                return {"source": self.source, "region": {}, "passes": ["gen01"], "take_job": "gen01", "look": look,
                        "calls": [{"tool": "repair", "job": "gen01"}]}
            if name == "finish_edit":
                _write_program(session.program, "finish_edit", self.source, self.layer)
                session.made.add(os.path.abspath(str(self.layer)))
                return {"video": str(self.layer)}
            if name == "export_video":
                return {"views": {"edited": {"path": str(self.delivered), "packets_verified": True,
                                             "video": {"packet_hashes_sha256": "abc123"}}},
                        "finish_args": {"final_run": str(self.delivered)}}
            if name == "frames":
                return {"sheet": sheet_png, "times": [0.25, 0.5]}
            if name == "layer_retouch":
                return layertools.layer_retouch(**args)
            raise AssertionError(f"Unexpected tool: {name}")

        session.run_tool = fake_run_tool
        with patch.object(subject, "_open", return_value={"before": None, "root": self.source,
                                                          "source": self.source, "frames": 18,
                                                          "prompt": "A cube sits on a table.", "warnings": []}):
            res = box.call("edit_subject", {"query": "cube", "target": "red cube", "action": "replace"})

        self.assertEqual(res["take"], "take1")
        # Verified root layer with NO initial retouch_call derived a bound offer AND compact review evidence!
        self.assertIn("retouch_call", res)
        self.assertEqual(res["retouch_call"]["name"], "layer_retouch")
        self.assertTrue(res["retouch_call"]["dry_run"])
        self.assertIn("review", res)
        self.assertEqual(res["review"]["visible_box_px"], [8, 4, 88, 60])
        self.assertEqual(res["review"]["caption"], review.EVIDENCE_CAPTION)

        # Lookup on take1 reuses exact provenance (ZERO extra temporal scan!) and stays read-only.
        with patch.object(observations, "temporal", side_effect=AssertionError("should reuse exact provenance")):
            dr = box.call("edit_recipe", {"query": "donor_retouch", "on": "take1"})["recipes"]["donor_retouch"]
        self.assertEqual(dr["call"]["reuse"], res["retouch_call"]["reuse"])

        # Real CPU layer_retouch dry_run preview via public tool_call dispatch.
        patch_spec = [dict(
            keys=[[6, 32, 18, 60, 18, 60, 42, 32, 42],
                  [9, 32, 18, 60, 18, 60, 42, 32, 42]],
        )]
        prev = box.call("tool_call", {
            "name": "layer_retouch", "reuse": dr["call"]["reuse"],
            "args": {"patches": patch_spec}, "dry_run": True,
        })
        self.assertTrue(prev["dry_run"])
        self.assertTrue(prev["geometry_available"])
        self.assertEqual(prev["visible_interval"], [2, 20])
        self.assertEqual(prev["patches"][0]["covered_interval"], [6, 10])
        self.assertIn("prepared", prev)

    def test_search_dry_run_spaced_explicit_dedup_across_turns_and_malformed_transitions(self):
        """gate fresh scan & new sheet on explicit donor_retouch in non-dry-run agent; validate transitions."""
        # 1. Natural-language search matching one card must NOT scan or attach a review image.
        s_search, b_search = _make_session_video(self.tmp / "nlsearch", self.clip, keep_images=4)
        self._seed_verified_root(s_search, b_search)
        with patch.object(observations, "temporal", side_effect=AssertionError("search must not scan")):
            nl = b_search.call("edit_recipe", {"query": "how to repair a donor patch", "on": "take1"})
        self.assertIn("donor_retouch", nl["recipes"])
        self.assertEqual(s_search.images, [])

        # 2. dry_run_only=True must NOT scan or attach a review image even on exact donor_retouch.
        s_dry, b_dry = _make_session_video(self.tmp / "dryrun", self.clip, keep_images=4, dry_run_only=True)
        self._seed_verified_root(s_dry, b_dry)
        with patch.object(observations, "temporal", side_effect=AssertionError("dry_run_only must not scan")):
            dr_dry = b_dry.call("edit_recipe", {"query": "donor_retouch", "on": "take1"})
        self.assertIn("donor_retouch", dr_dry["recipes"])
        self.assertEqual(s_dry.images, [])

        # 3. Equivalent explicit spelling ("donor retouch") triggers bounded review once;
        # draining session.images between turns does NOT attach a second identical sheet.
        scan_calls = []
        orig_temporal = observations.temporal

        def counted_temporal(*a, **kw):
            scan_calls.append(a)
            return orig_temporal(*a, **kw)

        with patch.object(observations, "temporal", side_effect=counted_temporal):
            r1 = b_search.call("edit_recipe", {"query": "donor retouch", "on": "take1"})
            self.assertEqual(len(scan_calls), 1)
            self.assertEqual(len(s_search.images), 1)
            first_sheet = r1["recipes"]["donor_retouch"]["observations"]["review"]["sheet"]["path"]
            self.assertEqual(s_search.images[0], first_sheet)
            # Simulate agent draining session.images between turns.
            s_search.images = []
            r2 = b_search.call("edit_recipe", {"query": "donor_retouch", "on": "take1"})
            self.assertEqual(len(scan_calls), 1)
            self.assertEqual(s_search.images, [])
            self.assertEqual(r2["recipes"]["donor_retouch"]["observations"]["review"]["sheet"]["path"], first_sheet)

        # 4. Malformed optional transitions on an aligned observation must not crash ordinary recipe lookup.
        s_bad, b_bad = _make_session_video(self.tmp / "malformed_obs", self.clip, keep_images=4)
        self._seed_verified_root(s_bad, b_bad)
        prov = observations.build_provenance(self.source, client.video(self.source), str(self.layer))
        for bad_transitions in (
            42,
            "not-a-list",
            {"pair": [5, 6]},
            [None, "str", {"pair": [True, 6], "box": [8, 4, 24, 24], "mean": 10},
             {"pair": [5, 6], "box": [8, 4, 24, 24], "mean": "nan"},
             {"pair": [5, 6], "box": [8, 4, 24, 24], "mean": float("inf")},
             {"pair": [5, 6], "box": [8, 4, 24, 24], "mean": None}],
        ):
            tk = b_bad.takes.read("take1")
            tk["look"] = {"observations": {
                "complete": True, "canvas": [96, 64], "visible_box": [8, 4, 88, 60],
                "visible_interval": [2, 20], "provenance": prov, "transitions": bad_transitions,
            }}
            b_bad.takes.write(tk)
            res = b_bad.call("edit_recipe", {"query": "donor_retouch", "on": "take1"})
            self.assertIn("donor_retouch", res["recipes"])
            self.assertNotIn("review", res["recipes"]["donor_retouch"]["observations"])


if __name__ == "__main__":
    unittest.main()
