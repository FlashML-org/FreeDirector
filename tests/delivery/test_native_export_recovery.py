# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Regression tests for read-only same-session export recovery hints on generated native Take sessions.

Covers the real public Session + Take interface (tool_result / tool_call / frames / finish) with real
PyAV MP4+AAC export_video and real frames contact-sheet rendering.
"""
import contextlib
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np

from freedirector import agent
from freedirector.harness import ToolError, client, program, registry
from freedirector.video_agent import Take, Video


W, H, N = 96, 64, 12
RATE = 48000


def _write_mp4(path, color, *, frames=N, with_audio=False):
    """Encode a compact lossless 24 fps MP4 (optional 48 kHz mono AAC soundtrack)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.full((H, W, 3), color, dtype=np.uint8)
    with av.open(str(path), "w", options={"movie_timescale": str(math.lcm(RATE if with_audio else 24, 48))}) as out:
        v = out.add_stream("libx264", rate=24)
        v.time_base = v.codec_context.time_base = Fraction(1, 48)
        v.width, v.height, v.pix_fmt = W, H, "yuv420p"
        v.options = {"preset": "ultrafast", "crf": "0"}
        if with_audio:
            a = out.add_stream("aac", rate=RATE)
            a.layout = "mono"
        for i in range(frames):
            img = rgb.copy()
            img[0:4, 0:4] = (i * 17) % 255
            vf = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
            vf.pts = 2 * i
            vf.time_base = Fraction(1, 48)
            for pkt in v.encode(vf):
                out.mux(pkt)
        for pkt in v.encode():
            out.mux(pkt)
        if with_audio:
            total_samples = round(Fraction(frames * RATE, 24))
            t = np.arange(total_samples) / RATE
            wave = (np.sin(2 * math.pi * 440.0 * t) * 0.25).astype("float32")[None, :]
            for i in range(0, total_samples, 1024):
                af = av.AudioFrame.from_ndarray(wave[:, i:i + 1024], format="fltp", layout="mono")
                af.pts = i
                af.time_base = Fraction(1, RATE)
                af.sample_rate = RATE
                for pkt in a.encode(af):
                    out.mux(pkt)
            for pkt in a.encode():
                out.mux(pkt)
    return path


class NativeTakeExportRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runs = self.root / "runs"
        self.jobs_dir = self.runs / "jobs"
        self.out = self.runs / "harness"
        self.layers_dir = self.out / "layers"
        self.layers_dir.mkdir(parents=True)
        self.jobs_dir.mkdir(parents=True)

        self.gen_id = "gen01"
        self.branch_id = "br01"
        self.other_id = "other02"
        self.imp_id = "imp01"
        self.src_clip = _write_mp4(self.root / "external.mp4", (40, 80, 120), with_audio=True)

        self._make_job(self.gen_id, dict(id=self.gen_id, kind="generate", frames=N), (60, 100, 140), with_audio=True)
        self._make_job(self.branch_id, dict(id=self.branch_id, kind="branch", source=self.gen_id, start=2),
                       (90, 110, 150), with_audio=True)
        self._make_job(self.other_id, dict(id=self.other_id, kind="generate", frames=N), (130, 70, 50), with_audio=True)
        self._make_job(
            self.imp_id,
            dict(id=self.imp_id, kind="import", path=str(self.src_clip), start_s=0.0, span_s=N / 24),
            (40, 80, 120),
            with_audio=True,
            recon=True,
        )

        self.enterContext(patch.object(agent, "RH", str(self.root)))
        self.enterContext(patch.object(client, "OUT", str(self.out)))
        self.enterContext(patch.object(client, "JOBS", str(self.jobs_dir)))

    def _make_job(self, job_id, job_spec, color, *, with_audio=True, recon=False):
        jdir = self.jobs_dir / job_id
        jdir.mkdir(parents=True, exist_ok=True)
        video = _write_mp4(jdir / "video.mp4", color, with_audio=with_audio)
        if recon:
            shutil.copyfile(video, jdir / "recon.mp4")
        rec = dict(job=job_spec, canvas=[W, H, N])
        if job_spec.get("kind") == "import":
            rec["tail_frames"] = 0
        (jdir / "record.json").write_text(json.dumps(rec))

    def _make_layer(self, name, color):
        return str(_write_mp4(self.layers_dir / name, color, with_audio=False))

    def _session(self, name, *, take=None, video=None, finish_edit=True, dry_run_only=False,
                 with_box=True, keep_images=0):
        sess_dir = self.root / "sessions" / name
        sess_dir.mkdir(parents=True, exist_ok=True)
        args = SimpleNamespace(
            session=str(sess_dir),
            take=take or "",
            video=video,
            reference=[],
            reference_video=[],
            finish_edit=finish_edit,
            prompt_file="",
            look_prompt_file="",
            docs=list(agent.DOCS),
            dry_run_only=dry_run_only,
            plan_only=False,
            code=False,
            tools="",
            max_renders=0,
            keep_images=keep_images,
        )
        s = agent.Session(args)
        tools = agent.offered(agent.harness_tools() + agent.own_tools(args.docs), args.finish_edit)
        if with_box:
            if video:
                s.video = Video(s, agent.fn, tools)
                tools = s.video.tools
            elif take:
                s.video = Take(s, agent.fn, tools)
                tools = s.video.tools
        if keep_images == 0:
            tools = [t for t in tools if t["function"]["name"] != "view_image"]
        s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        s.allowed = set(s.offered)
        if s.video:
            s.allowed.update(s.video.names)
        return s

    def _dispatch(self, handlers=None, *, raw_error=False):
        handlers = handlers or {}

        def fake_tool(name, args, prog_path, dry, folder):
            if name in handlers:
                res = handlers[name](args, dry)
            elif name in ("export_video", "frames"):
                old_cwd = os.getcwd()
                try:
                    os.chdir(folder)
                    res = registry._run(name, dict(args), dry_run=dry)
                except ToolError as err:
                    res = {"error": str(err)} if raw_error else registry.error_payload(err)
                finally:
                    os.chdir(old_cwd)
            else:
                raise AssertionError(f"unexpected tool dispatch: {name}")
            if not dry and prog_path:
                with program.trace(prog_path):
                    for rec in program.recorders():
                        if isinstance(res, dict) and "error" in res:
                            rec.call(name, args, program.now(), program.now(), error=res["error"])
                        else:
                            rec.call(name, args, program.now(), program.now(), result=res)
            return res

        return patch.object(agent, "call_tool_cli", side_effect=fake_tool)

    def _call(self, s, name, args):
        return json.loads(s.tool_result(name, json.dumps(args)))

    def _produce_layer(self, s, owner, layer_path):
        with self._dispatch({
            "layer_remove": lambda args, dry: dict(
                draft=layer_path, masks=str(self.layers_dir / "m.npz"), plate=None,
                unknown_share=0.0, behind_seen=1.0, camera="static",
            ),
        }):
            res = self._call(s, "tool_call", dict(
                name="layer_remove", args=dict(source=owner, query="prop"), dry_run=False,
            ))
        self.assertNotIn("error", res)
        return res

    def _export_layer(self, s, owner, layer_path, *, start=0, frames=N):
        with self._dispatch():
            exp = self._call(s, "tool_call", dict(
                name="export_video",
                args=dict(edited=owner, layer_video=layer_path, start=start, frames=frames),
            ))
        self.assertNotIn("error", exp, exp)
        self.assertTrue(exp["views"]["edited"]["packets_verified"])
        return exp

    def _wrong_export(self, owner, start, end, subdir="wrong_digest_dir", leaf="edited.mp4"):
        base = self.out / "exports" / owner / f"{start}-{end}"
        return str((base / subdir / leaf) if subdir is not None else (base / leaf))

    def test_normal_paths_and_io_bounds(self):
        s = self._session("normal", take=self.gen_id, finish_edit=True)
        layer = self._make_layer("remove_gen01_norm.mp4", (200, 120, 40))
        self._produce_layer(s, self.gen_id, layer)

        real_reg_sha = agent._regular_file_sha256
        real_file_sha = agent._file_sha256
        reg_calls, file_calls = [], []

        def spy_reg(p):
            reg_calls.append(os.path.realpath(p))
            return real_reg_sha(p)

        def spy_file(p):
            file_calls.append(os.path.realpath(p))
            return real_file_sha(p)

        with patch.object(agent, "_regular_file_sha256", side_effect=spy_reg), \
             patch.object(agent, "_file_sha256", side_effect=spy_file):
            exp = self._export_layer(s, self.gen_id, layer)
            real_path = exp["views"]["edited"]["path"]
            self.assertEqual(exp["finish_args"], {"final_run": real_path})
            self.assertTrue(exp["views"]["edited"]["audio"])
            self.assertEqual(reg_calls, [os.path.realpath(real_path)])
            self.assertEqual(file_calls, [])

            reg_calls.clear()
            file_calls.clear()
            with self._dispatch():
                fr = self._call(s, "frames", dict(video=real_path, indices=[0, 5]))
                fin = self._call(s, "finish", dict(report="Delivered verified export.", **exp["finish_args"]))

        self.assertNotIn("error", fr)
        self.assertNotIn("export_recovery", fr)
        self.assertTrue(os.path.isfile(fr["sheet"]))
        self.assertIn(fr["sheet"], s.images)
        self.assertTrue(fin["ok"])
        self.assertEqual(fin["final_run"], real_path)
        self.assertNotIn("export_recovery", fin)
        self.assertEqual(reg_calls, [])
        self.assertEqual(file_calls, [])

    def test_failed_inspection_and_finish_then_same_session_correction(self):
        s = self._session("recover", take=self.gen_id, finish_edit=True)
        layer = self._make_layer("remove_gen01_rec.mp4", (180, 90, 210))
        self._produce_layer(s, self.gen_id, layer)
        exp = self._export_layer(s, self.gen_id, layer, start=0, frames=N)
        real_path = exp["views"]["edited"]["path"]

        wrong_dir = self._wrong_export(self.gen_id, 0, N, "hallucinated_dir")
        wrong_short = self._wrong_export(self.gen_id, 0, N, "short")
        missing_subdir = self._wrong_export(self.gen_id, 0, N, None)
        rh_alias = "$RH/runs/harness/exports/gen01/0-12/bad_dir/edited.mp4"
        rel_alias = os.path.relpath(wrong_dir, s.dir)

        with self._dispatch(), \
             patch("av.open", side_effect=AssertionError("recovery must not invoke decoder")):
            # Direct frames, tool_call frames, with ref, missing subdir, $RH alias, and relative path.
            for req, call_fn in (
                (wrong_dir, lambda v: self._call(s, "frames", dict(video=v, indices=[0, 4]))),
                (wrong_short, lambda v: self._call(s, "tool_call", dict(name="frames", args=dict(video=v, ref=self.gen_id, indices=[0, 4])))),
                (missing_subdir, lambda v: self._call(s, "frames", dict(video=v, indices=[0, 4]))),
                (rh_alias, lambda v: self._call(s, "frames", dict(video=v, indices=[0, 4]))),
                (rel_alias, lambda v: self._call(s, "frames", dict(video=v, indices=[0, 4]))),
            ):
                with self.subTest(frames_req=req):
                    r = call_fn(req)
                    self.assertIn("error", r)
                    self.assertIn("no video at", r["error"])
                    self.assertNotIn("sheet", r)
                    self.assertEqual(s.images, [])
                    rec = r.get("export_recovery")
                    self.assertIsInstance(rec, dict, r)
                    self.assertEqual(rec["edited_path"], real_path)
                    self.assertEqual(rec["finish_args"], {"final_run": real_path})
                    self.assertEqual(rec["owner"], self.gen_id)
                    self.assertEqual(rec["interval"], [0, N])
                    self.assertIn("not substituted", rec["note"])

            # Failed finish keeps original error, keeps session open, offers exact recovery.
            for fin_req in (wrong_dir, rh_alias, missing_subdir):
                with self.subTest(finish_req=fin_req):
                    f = self._call(s, "finish", dict(report="Tried wrong dir.", final_run=fin_req))
                    self.assertIn("error", f)
                    self.assertIn("none of this session's renders", f["error"])
                    self.assertNotIn("ok", f)
                    self.assertNotIn("final_run", f)
                    self.assertIsNone(s.done)
                    self.assertIsNone(s.final_run)
                    rec = f.get("export_recovery")
                    self.assertIsInstance(rec, dict, f)
                    self.assertEqual(rec["edited_path"], real_path)
                    self.assertEqual(rec["finish_args"], {"final_run": real_path})
                    self.assertEqual(rec["owner"], self.gen_id)
                    self.assertEqual(rec["interval"], [0, N])

            # Also verify raw ToolError format ("no video at ...") without "ToolError: " prefix.
            with self._dispatch(raw_error=True):
                r_raw = self._call(s, "frames", dict(video=wrong_dir, indices=[0]))
                self.assertEqual(r_raw["error"], f"no video at {wrong_dir}")
                self.assertEqual(r_raw["export_recovery"]["edited_path"], real_path)

            # Unrelated validation errors remain unchanged (no recovery hint).
            bad_val = self._call(s, "frames", dict(video=wrong_dir, times=[0.0], indices=[0]))
            self.assertIn("error", bad_val)
            self.assertNotIn("export_recovery", bad_val)
            s.plan = [{"step": "inspect", "status": "in_progress"}]
            open_plan = self._call(s, "finish", dict(report="Early.", final_run=wrong_dir))
            self.assertIn("open steps", open_plan["error"])
            self.assertNotIn("export_recovery", open_plan)
            s.plan = [{"step": "inspect", "status": "done", "result": "checked"}]

        # Same-session explicit correction using the offered paths succeeds cleanly.
        with self._dispatch():
            good_fr = self._call(s, "frames", dict(video=rec["edited_path"], ref=self.gen_id, indices=[0, 5]))
            self.assertNotIn("error", good_fr)
            self.assertTrue(os.path.isfile(good_fr["sheet"]))
            self.assertIn(good_fr["sheet"], s.images)
            good_fin = self._call(s, "finish", dict(report="Corrected.", **rec["finish_args"]))
            self.assertTrue(good_fin["ok"])
            self.assertEqual(good_fin["final_run"], real_path)
            self.assertEqual(s.final_run, real_path)

    def test_unrelated_paths_and_no_directory_scans(self):
        s = self._session("unrelated", take=self.gen_id, finish_edit=True)
        layer = self._make_layer("remove_gen01_unrel.mp4", (10, 200, 150))
        self._produce_layer(s, self.gen_id, layer)
        exp = self._export_layer(s, self.gen_id, layer)

        # Plant a foreign existing file inside exports that was NOT made by this session.
        foreign_existing = Path(self._wrong_export(self.gen_id, 0, N, "foreign_existing"))
        _write_mp4(foreign_existing, (1, 2, 3))

        unrelated = [
            str(Path(s.dir) / "edited.mp4"),
            str(self.layers_dir / "missing_layer.mp4"),
            str(self.out / "exports_other" / self.gen_id / f"0-{N}" / "x" / "edited.mp4"),
            str(self.out / "exports" / self.gen_id / "edited.mp4"),
            str(self.out / "exports" / self.gen_id / f"0-{N}" / "a" / "b" / "edited.mp4"),
            self._wrong_export(self.gen_id, 0, N, "wrong_dir", leaf="other.mp4"),
            self._wrong_export(self.gen_id, 0, N, "wrong_dir") + "/",
            str(foreign_existing),
        ]
        with self._dispatch():
            for p in unrelated:
                with self.subTest(path=p):
                    if p != str(foreign_existing):
                        fr = self._call(s, "frames", dict(video=p, indices=[0]))
                        self.assertIn("error", fr)
                        self.assertNotIn("export_recovery", fr)
                    fin = self._call(s, "finish", dict(report="r", final_run=p))
                    self.assertIn("error", fin)
                    self.assertNotIn("export_recovery", fin)

        # Fresh session with NO export_video must NEVER discover prior session's export on disk.
        s2 = self._session("other_session", take=self.gen_id, finish_edit=True)
        wrong = self._wrong_export(self.gen_id, 0, N, "another_wrong")
        self.assertTrue(os.path.isfile(exp["views"]["edited"]["path"]))
        with self._dispatch(), \
             patch("os.listdir", side_effect=AssertionError("must not scan directories")), \
             patch("os.scandir", side_effect=AssertionError("must not scan directories")):
            fr2 = self._call(s2, "frames", dict(video=wrong, indices=[0]))
            fin2 = self._call(s2, "finish", dict(report="r", final_run=wrong))
        self.assertIn("error", fr2)
        self.assertNotIn("export_recovery", fr2)
        self.assertIn("error", fin2)
        self.assertNotIn("export_recovery", fin2)

    def test_ambiguity_refuses_hint_even_with_prefix_or_length_match_or_deletion(self):
        s = self._session("ambig", take=self.gen_id, finish_edit=True)
        l1 = self._make_layer("remove_gen01_a1.mp4", (220, 40, 40))
        l2 = self._make_layer("remove_gen01_a2.mp4", (40, 40, 220))
        self._produce_layer(s, self.gen_id, l1)
        self._produce_layer(s, self.gen_id, l2)
        e1 = self._export_layer(s, self.gen_id, l1)
        e2 = self._export_layer(s, self.gen_id, l2)
        p1 = e1["views"]["edited"]["path"]
        p2 = e2["views"]["edited"]["path"]
        self.assertNotEqual(p1, p2)

        # Construct a 20-char wrong directory sharing a 16-char prefix with e1's digest dir.
        d1 = Path(p1).parent.name
        near_d1 = d1[:16] + ("ffff" if d1[16:] != "ffff" else "0000")
        self.assertEqual(len(near_d1), 20)
        wrong_near = self._wrong_export(self.gen_id, 0, N, near_d1)

        with self._dispatch():
            for name, cargs in (
                ("frames", dict(video=wrong_near, indices=[0])),
                ("finish", dict(report="r", final_run=wrong_near)),
            ):
                r = self._call(s, name, cargs)
                self.assertIn("error", r)
                self.assertNotIn("export_recovery", r)

            # Even if p1 is deleted, session still produced two exports for (gen01, 0, N): remain ambiguous.
            os.remove(p1)
            r_fr = self._call(s, "frames", dict(video=wrong_near, indices=[0]))
            r_fin = self._call(s, "finish", dict(report="r", final_run=wrong_near))
            self.assertNotIn("export_recovery", r_fr)
            self.assertNotIn("export_recovery", r_fin)

            # Explicit choice of p2 still succeeds normally.
            ok_fin = self._call(s, "finish", dict(report="Explicit p2.", final_run=p2))
            self.assertTrue(ok_fin["ok"])
            self.assertEqual(ok_fin["final_run"], p2)

    def test_resumed_export_without_live_digest_does_not_hint_and_blocks_false_uniqueness(self):
        s1 = self._session("res1", take=self.gen_id, finish_edit=True)
        l1 = self._make_layer("remove_gen01_r1.mp4", (150, 150, 30))
        self._produce_layer(s1, self.gen_id, l1)
        e1 = self._export_layer(s1, self.gen_id, l1)
        p1 = e1["views"]["edited"]["path"]

        # Replay e1 into a fresh session via agent.resumed (live=False).
        s2 = self._session("res2", take=self.gen_id, finish_edit=True)
        shutil.copyfile(s1.program, s2.program)
        tr = Path(s2.dir) / "transcript.jsonl"
        tr.write_text(json.dumps({
            "t": "2024-01-01T10:00:00+00:00",
            "role": "tool",
            "tool_call_id": "c1",
            "name": "tool_call",
            "made": [l1, p1],
            "content": json.dumps(e1),
        }) + "\n")
        agent.resumed(str(tr), [], s2)

        wrong = self._wrong_export(self.gen_id, 0, N, "wrong_resumed")
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s2, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s2, "finish", dict(report="r", final_run=wrong)))

            # A second live export on the same owner+interval does NOT become falsely unique.
            l2 = self._make_layer("remove_gen01_r2.mp4", (30, 150, 150))
            self._produce_layer(s2, self.gen_id, l2)
            self._export_layer(s2, self.gen_id, l2)
            self.assertNotIn("export_recovery", self._call(s2, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s2, "finish", dict(report="r", final_run=wrong)))

    def test_comparison_views_and_ref_errors_never_hint(self):
        s = self._session("views", take=self.gen_id, finish_edit=True)
        layer = self._make_layer("remove_gen01_v.mp4", (120, 210, 80))
        self._produce_layer(s, self.gen_id, layer)
        exp = self._export_layer(s, self.gen_id, layer)
        orig_path = exp["views"]["original"]["path"]
        wrong_orig = self._wrong_export(self.gen_id, 0, N, "wrong_dir", leaf="original.mp4")
        wrong_recon = self._wrong_export(self.gen_id, 0, N, "wrong_dir", leaf="recon.mp4")
        wrong_edited = self._wrong_export(self.gen_id, 0, N, "wrong_dir")

        with self._dispatch():
            # Existing comparison view rejected by finish without recovery hint.
            fin_orig = self._call(s, "finish", dict(report="r", final_run=orig_path))
            self.assertIn("comparison view", fin_orig["error"])
            self.assertNotIn("export_recovery", fin_orig)

            # Nonexistent original.mp4 / recon.mp4 never receive edited export recovery hints.
            for view_p in (wrong_orig, wrong_recon):
                fr = self._call(s, "frames", dict(video=view_p, indices=[0]))
                fin = self._call(s, "finish", dict(report="r", final_run=view_p))
                self.assertIn("error", fr)
                self.assertNotIn("export_recovery", fr)
                self.assertIn("error", fin)
                self.assertNotIn("export_recovery", fin)

            # Missing ref (even when ref is a wrong exports/edited.mp4) must NOT hint on frames.
            fr_ref = self._call(s, "frames", dict(video=self.gen_id, ref=wrong_edited, indices=[0]))
            self.assertIn("error", fr_ref)
            self.assertNotIn("export_recovery", fr_ref)
            fr_both_same = self._call(s, "frames", dict(video=wrong_edited, ref=wrong_edited, indices=[0]))
            self.assertIn("error", fr_both_same)
            self.assertNotIn("export_recovery", fr_both_same)

    def test_raw_unexported_layer_dry_run_and_unverified_exports_never_hint(self):
        s = self._session("unexported", take=self.gen_id, finish_edit=True)
        layer = self._make_layer("remove_gen01_raw.mp4", (200, 200, 10))
        self._produce_layer(s, self.gen_id, layer)
        wrong = self._wrong_export(self.gen_id, 0, N, "wrong_dir")

        with self._dispatch():
            # 1. Raw unexported layer only.
            self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="r", final_run=wrong)))

            # 2. Dry-run export_video does not register an export.
            dry = self._call(s, "tool_call", dict(
                name="export_video",
                args=dict(edited=self.gen_id, layer_video=layer, start=0, frames=N),
                dry_run=True,
            ))
            self.assertTrue(dry["dry_run"])
            self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="r", final_run=wrong)))

        # 3. Unverified export_video (packets_verified=False) does not register an export.
        fake_path = self._wrong_export(self.gen_id, 0, N, "unverified_dir")
        _write_mp4(fake_path, (200, 200, 10))
        with self._dispatch({
            "export_video": lambda args, dry: dict(
                edited=self.gen_id, start=0, frames=N, layer_video=layer,
                views=dict(edited=dict(path=fake_path, packets_verified=False)),
            ),
        }):
            self._call(s, "tool_call", dict(
                name="export_video", args=dict(edited=self.gen_id, layer_video=layer, start=0, frames=N),
            ))
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="r", final_run=wrong)))

    def test_non_owner_and_session_branch_ownership(self):
        s = self._session("owner", take=self.gen_id, finish_edit=True)
        # Export on a session branch render (br01 in s.jobs) and check strict owner separation.
        s.jobs.append(self.branch_id)
        l_br = self._make_layer("remove_br01_o.mp4", (50, 180, 230))
        self._produce_layer(s, self.branch_id, l_br)
        e_br = self._export_layer(s, self.branch_id, l_br)
        p_br = e_br["views"]["edited"]["path"]

        wrong_gen = self._wrong_export(self.gen_id, 0, N, "wrong_dir")
        wrong_other = self._wrong_export(self.other_id, 0, N, "wrong_dir")
        wrong_br = self._wrong_export(self.branch_id, 0, N, "wrong_dir")

        with self._dispatch():
            # Requesting gen01 or other02 must NOT return br01's export.
            for wrong_p in (wrong_gen, wrong_other):
                self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong_p, indices=[0])))
                self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="r", final_run=wrong_p)))

            # Requesting br01 DOES return br01's exact export.
            r_br = self._call(s, "frames", dict(video=wrong_br, indices=[0]))
            self.assertEqual(r_br["export_recovery"]["edited_path"], p_br)
            self.assertEqual(r_br["export_recovery"]["owner"], self.branch_id)

            # Foreign job NOT equal to take and NOT in s.jobs cannot be offered even if traced + exported.
            l_other = self._make_layer("remove_other02_o.mp4", (230, 50, 180))
            self._produce_layer(s, self.other_id, l_other)
            self._export_layer(s, self.other_id, l_other)
            self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong_other, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="r", final_run=wrong_other)))

            # If program.json ownership is lost/corrupted, br01 is no longer offered.
            Path(s.program).write_text("{corrupt")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong_br, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="r", final_run=wrong_br)))

    def test_wrong_interval_and_distinct_interval_separation(self):
        s = self._session("interval", take=self.gen_id, finish_edit=True)
        layer = self._make_layer("remove_gen01_int.mp4", (170, 60, 190))
        self._produce_layer(s, self.gen_id, layer)
        e_full = self._export_layer(s, self.gen_id, layer, start=0, frames=N)
        e_sub = self._export_layer(s, self.gen_id, layer, start=2, frames=6)
        p_full = e_full["views"]["edited"]["path"]
        p_sub = e_sub["views"]["edited"]["path"]

        with self._dispatch():
            # Wrong intervals never match either export.
            for bad_iv in ("0-10", "2-12", "0-6", "00-12", "12-0", "0-0", "abc-def"):
                wrong_p = str(self.out / "exports" / self.gen_id / bad_iv / "wrong_dir" / "edited.mp4")
                with self.subTest(bad_iv=bad_iv):
                    self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong_p, indices=[0])))
                    self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="r", final_run=wrong_p)))

            # Matching each distinct interval offers only its own exact export.
            w_full = self._wrong_export(self.gen_id, 0, N, "wrong_full")
            w_sub = self._wrong_export(self.gen_id, 2, 8, "wrong_sub")
            self.assertEqual(self._call(s, "frames", dict(video=w_full, indices=[0]))["export_recovery"]["edited_path"], p_full)
            self.assertEqual(self._call(s, "finish", dict(report="r", final_run=w_sub))["export_recovery"]["edited_path"], p_sub)

    def test_replaced_deleted_and_symlinked_bytes_refuse_hint(self):
        # 1. Replaced bytes on disk.
        s_rep = self._session("tamper_replace", take=self.gen_id, finish_edit=True)
        l_rep = self._make_layer("remove_gen01_rep.mp4", (11, 22, 33))
        self._produce_layer(s_rep, self.gen_id, l_rep)
        p_rep = self._export_layer(s_rep, self.gen_id, l_rep)["views"]["edited"]["path"]
        wrong = self._wrong_export(self.gen_id, 0, N, "wrong_tamper")
        _write_mp4(p_rep, (244, 233, 222))
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_rep, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_rep, "finish", dict(report="r", final_run=wrong)))

        # 2. Deleted file on disk.
        s_del = self._session("tamper_delete", take=self.gen_id, finish_edit=True)
        l_del = self._make_layer("remove_gen01_del.mp4", (44, 55, 66))
        self._produce_layer(s_del, self.gen_id, l_del)
        p_del = self._export_layer(s_del, self.gen_id, l_del)["views"]["edited"]["path"]
        os.remove(p_del)
        with self._dispatch():
            for req in (wrong, p_del):
                self.assertNotIn("export_recovery", self._call(s_del, "frames", dict(video=req, indices=[0])))
                self.assertNotIn("export_recovery", self._call(s_del, "finish", dict(report="r", final_run=req)))

        # 3. File replaced by symlink pointing to IDENTICAL bytes.
        s_sym = self._session("tamper_symlink_file", take=self.gen_id, finish_edit=True)
        l_sym = self._make_layer("remove_gen01_sym.mp4", (77, 88, 99))
        self._produce_layer(s_sym, self.gen_id, l_sym)
        p_sym = self._export_layer(s_sym, self.gen_id, l_sym)["views"]["edited"]["path"]
        backup_file = self.root / "identical_backup.mp4"
        shutil.move(p_sym, backup_file)
        os.symlink(backup_file, p_sym)
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_sym, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_sym, "finish", dict(report="r", final_run=wrong)))

        # 4. Parent digest directory replaced by symlink pointing to IDENTICAL bytes.
        s_dir = self._session("tamper_symlink_dir", take=self.gen_id, finish_edit=True)
        l_dir = self._make_layer("remove_gen01_sdir.mp4", (101, 102, 103))
        self._produce_layer(s_dir, self.gen_id, l_dir)
        p_dir = Path(self._export_layer(s_dir, self.gen_id, l_dir)["views"]["edited"]["path"])
        backup_dir = self.root / "identical_dir_backup"
        shutil.move(str(p_dir.parent), str(backup_dir))
        os.symlink(backup_dir, p_dir.parent)
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_dir, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_dir, "finish", dict(report="r", final_run=wrong)))

        # 5. Dangling symlink at requested wrong path is NOT nonexistent.
        s_dng = self._session("tamper_dangling_req", take=self.gen_id, finish_edit=True)
        l_dng = self._make_layer("remove_gen01_dng.mp4", (111, 121, 131))
        self._produce_layer(s_dng, self.gen_id, l_dng)
        self._export_layer(s_dng, self.gen_id, l_dng)
        dangling_req = Path(self._wrong_export(self.gen_id, 0, N, "dangling_dir"))
        dangling_req.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(self.root / "does_not_exist.mp4", dangling_req)
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_dng, "frames", dict(video=str(dangling_req), indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_dng, "finish", dict(report="r", final_run=str(dangling_req))))

        # 6. Source layer_video replaced by a symlink invalidates ownership check at offer time.
        s_lvsym = self._session("tamper_layer_symlink", take=self.gen_id, finish_edit=True)
        l_lvsym = self._make_layer("remove_gen01_lvsym.mp4", (141, 151, 161))
        self._produce_layer(s_lvsym, self.gen_id, l_lvsym)
        self._export_layer(s_lvsym, self.gen_id, l_lvsym)
        lv_backup = self.root / "layer_backup.mp4"
        shutil.move(l_lvsym, lv_backup)
        os.symlink(lv_backup, l_lvsym)
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_lvsym, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_lvsym, "finish", dict(report="r", final_run=wrong)))

    def test_composite_coalesce_and_unverified_overwrite_invalidation(self):
        # Images enabled (keep_images=None) + composite producer + repeated identical export coalescing.
        s = self._session("comp_coal", take=self.gen_id, finish_edit=True, keep_images=None)
        comp_path = self._make_layer("composite_gen01_c1.mp4", (95, 195, 145))
        with self._dispatch({
            "composite": lambda args, dry: dict(video=comp_path, frames=N),
        }):
            comp_res = self._call(s, "tool_call", dict(
                name="composite",
                args=dict(original=self.gen_id, edited=self.branch_id, take=["prop"]),
                dry_run=False,
            ))
        self.assertNotIn("error", comp_res)
        e1 = self._export_layer(s, self.gen_id, comp_path)
        e2 = self._export_layer(s, self.gen_id, comp_path)
        real_path = e1["views"]["edited"]["path"]
        self.assertEqual(e2["views"]["edited"]["path"], real_path)
        images_before = list(s.images)

        wrong = self._wrong_export(self.gen_id, 0, N, "wrong_comp_dir")
        with self._dispatch():
            r_fr = self._call(s, "frames", dict(video=wrong, indices=[0]))
            self.assertEqual(r_fr["export_recovery"]["edited_path"], real_path)
            self.assertEqual(s.images, images_before)

        # A subsequent unverified overwrite to the same path invalidates the recorded export.
        with self._dispatch({
            "export_video": lambda args, dry: dict(
                edited=self.gen_id, start=0, frames=N, layer_video=comp_path,
                views=dict(edited=dict(path=real_path, packets_verified=False)),
            ),
        }):
            self._call(s, "tool_call", dict(
                name="export_video", args=dict(edited=self.gen_id, layer_video=comp_path, start=0, frames=N),
            ))
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="r", final_run=wrong)))

    def test_non_native_and_disabled_surfaces_unchanged(self):
        # 1. Regular --video file edit session (with finish_edit=True, review_before_finish=False):
        #    no recovery hint and zero file-hashing overhead on layer export.
        s_vid = self._session("file_vid", video=str(self.src_clip), finish_edit=True)
        (Path(s_vid.dir) / "spans").mkdir(exist_ok=True)
        (Path(s_vid.dir) / "spans" / f"{self.imp_id}.json").write_text(json.dumps(dict(first=0, end=N)))
        l_vid = self._make_layer("remove_imp01_vid.mp4", (55, 165, 95))
        self._produce_layer(s_vid, self.imp_id, l_vid)
        with patch.object(agent, "_regular_file_sha256", side_effect=AssertionError("no extra hash in --video")), \
             patch.object(agent, "_file_sha256", side_effect=AssertionError("no extra hash in opt-out --video")):
            self._export_layer(s_vid, self.imp_id, l_vid)
        wrong_imp = self._wrong_export(self.imp_id, 0, N, "wrong_vid")
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_vid, "frames", dict(video=wrong_imp, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_vid, "finish", dict(report="r", final_run=wrong_imp)))

        # 2. Imported Take (--take <import_job> --finish-edit): not a generated native Take.
        s_imp = self._session("imp_take", take=self.imp_id, finish_edit=True)
        self.assertEqual(s_imp.video.planner.origin, "imported")
        l_imp = self._make_layer("remove_imp01_tk.mp4", (65, 155, 85))
        self._produce_layer(s_imp, self.imp_id, l_imp)
        self._export_layer(s_imp, self.imp_id, l_imp)
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_imp, "frames", dict(video=wrong_imp, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_imp, "finish", dict(report="r", final_run=wrong_imp)))

        # 3. Generated render-only workflow (finish_edit=False): no recovery hint.
        s_ro = self._session("render_only", take=self.gen_id, finish_edit=False)
        wrong_gen = self._wrong_export(self.gen_id, 0, N, "wrong_ro")
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_ro, "frames", dict(video=wrong_gen, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_ro, "finish", dict(report="r", final_run=wrong_gen)))

        # 4. Dry-run-only session: no recovery hint.
        s_dry = self._session("dry_only", take=self.gen_id, finish_edit=True, dry_run_only=True)
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_dry, "frames", dict(video=wrong_gen, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_dry, "finish", dict(report="r", final_run=wrong_gen)))

        # 5. Legacy Take session without Take toolbox (s.video = None): no recovery hint.
        s_leg = self._session("legacy_take", take=self.gen_id, finish_edit=True, with_box=False)
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_leg, "frames", dict(video=wrong_gen, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s_leg, "finish", dict(report="r", final_run=wrong_gen)))


if __name__ == "__main__":
    unittest.main()
