# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Focused tests for opt-in pre-finish export visual review (Session.review_before_finish)."""

import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from freedirector import agent
from freedirector.codecs import viz
from freedirector.harness.verification import observations
from freedirector.video_agent import Video
from freedirector.video_agent.workflow import review, subject
from freedirector.video_agent.session import takes


def _write_mp4(path, frames, fps=24):
    """Write a small synthetic RGB uint8 array (T, H, W, 3) to an MP4 without real media."""
    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for rgb in frames:
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in stream.encode(vf):
                out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)
    return str(path)


def _solid_frames(count, color, *, h=64, w=96):
    arr = np.zeros((count, h, w, 3), dtype=np.uint8)
    arr[:] = color
    return arr


def _make_args(session_dir, video_path, **overrides):
    base = dict(
        session=str(session_dir),
        video=str(video_path) if video_path is not None else "",
        reference=[],
        reference_video=[],
        docs=[],
        prompt_file="",
        look_prompt_file="",
        dry_run_only=False,
        plan_only=False,
        finish_edit=True,
        keep_images=None,
        max_renders=0,
        max_hours=None,
        api_key_file="",
        api_level="pixels",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _make_session(session_dir, video_path, *, review_before_finish=False, direct=False,
                  names=("export_video", "layer_retouch", "frames"), made=(), **arg_overrides):
    (Path(session_dir) / "input").mkdir(parents=True, exist_ok=True)
    a = _make_args(session_dir, video_path, **arg_overrides)
    s = agent.Session(a)
    s.made.update(made)
    s.video = SimpleNamespace(
        folder=Path(session_dir) / "input",
        path=Path(video_path) if video_path else None,
        names=set(names),
        controls=set(),
        direct=direct,
        _in_subject=False,
        unfinished_layers=(),
        layer_exports={},
        takes=takes.Takes(Path(session_dir) / "input"),
    )
    s.allowed = {"export_video", "finish", "view_image", "frames", "tool_call", "edit_subject"}
    if review_before_finish:
        s.review_before_finish = True
    return s


def _verified_export_receipt(orig_path, edited_path, *, edited="src0000001", layer_video=None,
                             start=0, frames=6, preroll=None, pkt_sha=None):
    if pkt_sha is None:
        pkt_sha = agent._video_packet_sha256(str(edited_path)) or "pkt_v1"
    rec = {
        "ok": True,
        "edited": edited,
        "start": start,
        "frames": frames,
        "views": {
            "original": {"path": str(orig_path), "packets_verified": True},
            "edited": {
                "path": str(edited_path),
                "packets_verified": True,
                "video": {"frames": frames, "packet_hashes_sha256": pkt_sha},
            },
        },
    }
    if layer_video is not None:
        rec["layer_video"] = str(layer_video)
    if preroll is not None:
        rec["preroll"] = preroll
    return rec


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReviewFramesAndSheetTest(unittest.TestCase):
    def test_noisy_closeup_keeps_whole_view_and_distinct_changes(self):
        diff = np.zeros((240, 400), np.uint8)
        diff[30:80, 290:350] = 90
        diff[0, 0] = 20
        diff[-1, -1] = 65
        self.assertEqual(takes.review_box(diff >= 18, diff), (284, 25, 356, 85))
        self.assertEqual(takes.review_box(diff >= 18, None), (0, 0, 400, 240))
        # A substantial faint edit elsewhere is not a stray compression dot.
        diff[120:220, :100] = 22
        self.assertEqual(takes.review_box(diff >= 18, diff), (0, 0, 400, 240))
        diff[120:220, :100] = 200
        self.assertEqual(takes.review_box(diff >= 18, diff), (0, 0, 400, 240))
        diff.fill(0)
        diff[-1, -1] = 60
        self.assertEqual(takes.review_box(diff >= 18, diff), (399, 239, 400, 240))

    def test_previous_export_is_only_a_live_same_interval_comparator(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = _solid_frames(8, (32, 32, 32))
        orig = _write_mp4(root / "orig.mp4", source)
        other = _write_mp4(root / "other.mp4", _solid_frames(8, (60, 60, 60)))
        first = source.copy()
        first[:, 16:48, 16:36] = (200, 40, 40)
        second = source.copy()
        second[:, 16:48, 64:80] = (40, 40, 200)
        current = _write_mp4(root / "current.mp4", second)
        for mode in ("same", "other_source", "later", "unseen", "overwritten", "invalidated"):
            with self.subTest(mode=mode):
                old = _write_mp4(root / "previous.mp4", first)
                session = _make_session(root / mode, orig, review_before_finish=True)

                def export(src, path, job, start=0):
                    receipt = _verified_export_receipt(src, path, edited=job, frames=8, start=start)
                    sheet = session._export_sheet(receipt)
                    self.assertIsNotNone(sheet)
                    return session._attach_export_review(
                        receipt, sheet_path=sheet, sheet_meta=session._last_export_sheet_meta)["export_review"]

                prev = export(orig, old, "first")
                self.assertNotIn("previous_export", prev)
                if mode != "unseen":
                    session._record_review_image_delivery(
                        [(prev["sheet"], None)], [], verified_shas={prev["sheet"]: prev["sheet_sha256"]})
                if mode == "overwritten":
                    Path(old).write_bytes(Path(current).read_bytes())
                if mode == "invalidated":
                    session._invalidate_review_export(old)
                with patch.object(viz, "read_video", wraps=viz.read_video) as read, \
                     patch.object(takes, "sheet", wraps=takes.sheet) as draw:
                    review = export(other if mode == "other_source" else orig, current, "second", int(mode == "later"))
                self.assertEqual(read.call_count, 2)
                self.assertEqual(review["canonical_final_run"], "second")
                self.assertEqual(review["layer_check"]["status"], "unknown")
                self.assertEqual("previous" in review["rows"], mode == "same")
                if mode != "same":
                    self.assertNotIn("previous_export", review)
                    continue
                self.assertEqual(review["previous_export"], {"sha256": _sha256_file(old), "final_run": "first"})
                self.assertEqual(review["frame_indices"], [0, 3, 6, 7])
                _, rows, cuts, _ = draw.call_args.args
                prior = dict(rows)["previous"]
                self.assertEqual(set(prior), {0, 3, 6, 7})
                self.assertTrue(all(x0 <= 16 and x1 >= 80 for _, (x0, _, x1, _) in cuts))
                np.testing.assert_array_equal(prior[6], viz.read_video(old)[6])

    def test_review_frames_short_clips_and_adjacent_end(self):
        self.assertEqual(takes.review_frames(0), [])
        self.assertEqual(takes.review_frames(1), [0])
        self.assertEqual(takes.review_frames(2), [0, 1])
        self.assertEqual(takes.review_frames(3), [0, 1, 2])
        self.assertEqual(takes.review_frames(4), [0, 1, 2, 3])
        self.assertEqual(takes.review_frames(5), [0, 2, 3, 4])
        self.assertEqual(takes.review_frames(6), [0, 2, 4, 5])
        self.assertEqual(takes.review_frames(24), [0, 11, 22, 23])
        self.assertEqual(takes.review_frames(72), [0, 35, 70, 71])
        for n in (1, 2, 3, 4, 5, 6, 12, 24, 72):
            idx = takes.review_frames(n)
            self.assertEqual(idx, sorted(set(idx)))
            self.assertLessEqual(len(idx), takes.COLUMNS)
            self.assertEqual(idx[0], 0)
            self.assertEqual(idx[-1], n - 1)
            if n >= 2:
                self.assertEqual(idx[-2], n - 2)
        # Default takes.spread remains unchanged for all other callers.
        self.assertEqual(takes.spread(24), [3, 9, 14, 20])
        self.assertEqual(takes.spread(72), [9, 27, 44, 62])

    def test_single_last_frame_whole_frame_regression_keeps_neighbor_frames_and_single_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig = _write_mp4(root / "orig.mp4", _solid_frames(8, (40, 120, 40)))
            edited_frames = _solid_frames(8, (40, 120, 40))
            edited_frames[7] = (220, 30, 30)  # whole-frame regression ONLY on final frame
            sess_dir = root / "sess"
            edited = _write_mp4(sess_dir / "edited.mp4", edited_frames)
            layer = _write_mp4(sess_dir / "layer.mp4", edited_frames)
            s = _make_session(sess_dir, orig, review_before_finish=True, made=(layer,))
            Path(s.program).write_text(json.dumps({"program": [
                {"tool": "layer_retouch", "arguments": {"source": "src0000001"}, "result": {"draft": layer}},
            ]}))
            res = _verified_export_receipt(orig, edited, layer_video=layer, start=10, frames=8)

            read_calls = []
            real_read = viz.read_video
            captured = {}
            real_sheet = takes.sheet

            def spy_read(p):
                read_calls.append(os.path.realpath(p))
                return real_read(p)

            def spy_sheet(path, rows, close=(), whole=(), *, label_frames=False):
                captured["path"] = path
                captured["rows"] = [name for name, _ in rows]
                captured["close"] = list(close)
                captured["whole"] = list(whole)
                captured["label_frames"] = label_frames
                return real_sheet(path, rows, close, whole, label_frames=label_frames)

            with patch.object(viz, "read_video", side_effect=spy_read), \
                 patch.object(takes, "sheet", side_effect=spy_sheet), \
                 patch.object(agent, "call_tool_cli", return_value=res):
                out = json.loads(s.tool_result("export_video", json.dumps({
                    "edited": "src0000001", "layer_video": layer, "start": 10, "frames": 8,
                })))

            # Exactly one decode of original and one decode of edited (no double decode / no second sheet).
            self.assertEqual(read_calls, [os.path.realpath(orig), os.path.realpath(edited)])
            self.assertTrue(captured["label_frames"])
            self.assertEqual(captured["whole"], [0, 3, 6, 7])
            self.assertEqual([i for i, _ in captured["close"]], [7])
            # Resulting sheet must be wider than 1 column (whole row preserved alongside close-up of frame 7).
            from PIL import Image
            with Image.open(out["sheet"]) as im:
                self.assertGreater(im.width, im.height)
            er = out["export_review"]
            self.assertEqual(er["candidate"], os.path.realpath(edited))
            self.assertEqual(er["candidate_sha256"], _sha256_file(edited))
            self.assertEqual(er["frame_indices"], [0, 3, 6, 7])
            self.assertEqual(er["frame_index_base"], "delivered_mp4_0_based")
            self.assertEqual(er["delivered_frames"], 8)
            self.assertEqual(er["job_frame_indices"], [10, 13, 16, 17])
            self.assertIn("not proof of visual success", er["guidance"])
            self.assertEqual(out["next_step"], review.VERIFIED_EXPORT_NOTE)


class MetadataOnlyLayerCheckTest(unittest.TestCase):
    def _write_program(self, path, calls):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"program": calls}, indent=1))
        return _sha256_file(path)

    def test_layer_check_verdicts_staleness_and_program_immutability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig = _write_mp4(root / "orig.mp4", _solid_frames(4, (20, 20, 20)))
            layer = _write_mp4(root / "layer.mp4", _solid_frames(4, (20, 180, 20)))
            edited = _write_mp4(root / "exported.mp4", _solid_frames(4, (20, 180, 20)))
            stamp = observations._file_stamp(layer)
            prog = root / "program.json"

            # 1. Passing layer evidence -> status='met', met=True
            res = _verified_export_receipt(orig, edited, edited="src0000001", layer_video=layer, start=0, frames=4)
            obs_ok = {"visible_interval": [0, 4], "provenance": {"source": "src0000001", "video_stamp": stamp}}
            before_sha = self._write_program(prog, [
                {
                    "tool": "layer_retouch",
                    "arguments": {"source": "src0000001"},
                    "result": {
                        "draft": layer,
                        "source": "src0000001",
                        "look": {"met": True, "observations": obs_ok},
                        "check": {"met": True, "observations": obs_ok},
                    },
                },
                {
                    "tool": "export_video",
                    "arguments": {"edited": "src0000001", "layer_video": layer, "start": 0, "frames": 4},
                    "result": res,
                },
            ])
            chk = review.export_layer_check(str(prog), res, edited_path=edited)
            self.assertEqual(chk["status"], "met")
            self.assertIs(chk["met"], True)
            self.assertEqual(chk["producer"], "layer_retouch")
            self.assertEqual(_sha256_file(prog), before_sha)

            # 2. Failing layer evidence -> status='not_met', met=False
            before_sha = self._write_program(prog, [
                {
                    "tool": "layer_retouch",
                    "arguments": {"source": "src0000001"},
                    "result": {
                        "draft": layer,
                        "source": "src0000001",
                        "look": {"met": False, "observations": obs_ok},
                    },
                },
                {
                    "tool": "export_video",
                    "arguments": {"edited": "src0000001", "layer_video": layer, "start": 0, "frames": 4},
                    "result": res,
                },
            ])
            chk = review.export_layer_check(str(prog), res, edited_path=edited)
            self.assertEqual(chk["status"], "not_met")
            self.assertIs(chk["met"], False)
            self.assertEqual(_sha256_file(prog), before_sha)

            # 3. remove_by_repair tri-state unknown (check.met=None, look.met=True -> None)
            before_sha = self._write_program(prog, [
                {
                    "tool": "remove_by_repair",
                    "arguments": {"source": "src0000001"},
                    "result": {
                        "video": layer,
                        "source": "src0000001",
                        "look": {"met": True, "observations": obs_ok},
                        "check": {"check": "gone", "met": None, "observations": obs_ok},
                    },
                },
                {
                    "tool": "export_video",
                    "arguments": {"edited": "src0000001", "layer_video": layer, "start": 0, "frames": 4},
                    "result": res,
                },
            ])
            chk = review.export_layer_check(str(prog), res, edited_path=edited)
            self.assertEqual(chk["status"], "unknown")
            self.assertIsNone(chk["met"])
            self.assertEqual(_sha256_file(prog), before_sha)

            # 4. Stale/overwritten layer_video on disk -> stamp conflict -> unknown (never leaks stale True)
            before_sha = self._write_program(prog, [
                {
                    "tool": "layer_retouch",
                    "arguments": {"source": "src0000001"},
                    "result": {
                        "draft": layer,
                        "source": "src0000001",
                        "look": {"met": True, "observations": obs_ok},
                    },
                },
                {
                    "tool": "export_video",
                    "arguments": {"edited": "src0000001", "layer_video": layer, "start": 0, "frames": 4},
                    "result": res,
                },
            ])
            _write_mp4(layer, _solid_frames(6, (180, 20, 20)))  # different size/content -> stamp conflict
            chk = review.export_layer_check(str(prog), res, edited_path=edited)
            self.assertEqual(chk["status"], "unknown")
            self.assertIsNone(chk["met"])
            self.assertEqual(_sha256_file(prog), before_sha)

            # 5. Mismatched packet digest between live receipt and program.json -> unknown
            res_other = _verified_export_receipt(
                orig, edited, edited="src0000001", layer_video=layer, start=0, frames=4, pkt_sha="pkt_v2"
            )
            chk = review.export_layer_check(str(prog), res_other, edited_path=edited)
            self.assertEqual(chk["status"], "unknown")
            self.assertIsNone(chk["met"])

            # 6. Native job export -> explicitly unknown, zero GPU / check_final calls
            native_res = _verified_export_receipt(orig, edited, edited="job0000001", layer_video=None, start=0, frames=4)
            with patch("freedirector.harness.verification.finished.check_final", side_effect=AssertionError("must not call check_final")):
                chk = review.export_layer_check(str(prog), native_res, edited_path=edited)
            self.assertEqual(chk["status"], "unknown")
            self.assertIsNone(chk["met"])
            self.assertEqual(_sha256_file(prog), before_sha)


class PreFinishHoldLifecycleTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.fdhome = self.root / "fdhome"
        self.runs = self.fdhome / "runs" / "work"
        self.sess_dir = self.root / "session"
        self.sess_dir.mkdir()
        self.orig = _write_mp4(self.runs / "orig.mp4", _solid_frames(6, (30, 30, 30)))
        self.layer1 = _write_mp4(self.runs / "layer1.mp4", _solid_frames(6, (30, 200, 30)))
        self.layer2 = _write_mp4(self.runs / "layer2.mp4", _solid_frames(6, (30, 30, 220)))
        self.out1 = _write_mp4(self.runs / "out1.mp4", _solid_frames(6, (30, 200, 30)))
        self.out2 = _write_mp4(self.runs / "out2.mp4", _solid_frames(6, (30, 30, 220)))
        self._rh_patch = patch.object(agent, "RH", str(self.fdhome))
        self._rh_patch.start()
        self._program_seed = {"program": [
            {"tool": "layer_retouch", "arguments": {"source": "src0000001"}, "result": {"draft": self.layer1}},
            {"tool": "layer_retouch", "arguments": {"source": "src0000001"}, "result": {"draft": self.layer2}},
        ]}
        self.program = self.sess_dir / "program.json"
        self.program.write_text(json.dumps(self._program_seed, indent=1))
        self.program_sha = _sha256_file(self.program)

    def tearDown(self):
        self._rh_patch.stop()
        self._tmp.cleanup()

    def _session(self, sub=None, **kw):
        d = self.sess_dir if sub is None else self.sess_dir / sub
        d.mkdir(parents=True, exist_ok=True)
        prog = d / "program.json"
        if not prog.exists():
            prog.write_text(json.dumps(self._program_seed, indent=1))
        return _make_session(d, self.orig, made=(self.layer1, self.layer2), **kw)

    def _assert_program_unchanged(self):
        self.assertEqual(_sha256_file(self.program), self.program_sha)

    def test_opt_in_default_false_and_disabled_controls(self):
        # Construction default must be False.
        s = self._session(review_before_finish=False)
        self.assertIs(s.review_before_finish, False)
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        with patch.object(agent, "call_tool_cli", return_value=rec):
            exp = json.loads(s.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
            self.assertNotIn("export_review", exp)
            fin = json.loads(s.tool_result("finish", json.dumps({"report": "done", "final_run": self.out1})))
        self.assertTrue(fin["ok"])
        self.assertEqual(s.final_run, self.out1)

        # keep_images == 0 disables review even if attribute is True.
        s_noimg = _make_session(self.sess_dir, self.orig, review_before_finish=True, keep_images=0)
        self.assertFalse(s_noimg._review_enabled())

        # dry_run_only disables review even if attribute is True.
        s_dry = _make_session(self.sess_dir, self.orig, review_before_finish=True, dry_run_only=True)
        self.assertFalse(s_dry._review_enabled())

        # direct mode disables review even if attribute is True.
        s_dir = _make_session(self.sess_dir, self.orig, review_before_finish=True, direct=True)
        self.assertFalse(s_dir._review_enabled())

        # non-video session disables review even if attribute is True.
        s_nonvid = _make_session(self.sess_dir, None, review_before_finish=True)
        self.assertFalse(s_nonvid._review_enabled())
        self._assert_program_unchanged()

    def test_already_shown_pass_needs_no_extra_hold_or_rerender(self):
        s = self._session(review_before_finish=True)
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        export_calls = 0

        def fake_tool(name, args, *unused):
            nonlocal export_calls
            if name == "export_video":
                export_calls += 1
                return rec
            raise AssertionError(f"unexpected tool {name}")

        with patch.object(agent, "call_tool_cli", side_effect=fake_tool):
            exp = json.loads(s.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
            self.assertEqual(exp["export_review"]["sheet_status"], "pending_image_delivery")
            self.assertEqual(len(s.images), 1)
            msg = s.image_message()
            self.assertTrue(agent.pictured(msg))
            fin = json.loads(s.tool_result("finish", json.dumps({"report": "looks good", "final_run": self.out1})))

        self.assertEqual(export_calls, 1)
        self.assertTrue(fin["ok"])
        self.assertEqual(fin["export_review_status"], "reviewed")
        self.assertEqual(s.done, "looks good")
        self.assertEqual(s.final_run, self.out1)
        self._assert_program_unchanged()

    def test_autonomous_export_needs_no_sheet_but_still_binds_the_exact_file(self):
        s = self._session(review_before_finish=True, autonomous=True)
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1)
        with patch.object(agent, "call_tool_cli", return_value=rec), patch.object(s, "_export_sheet") as sheet:
            result = s.run_tool("export_video", dict(edited="src0000001", layer_video=self.layer1, start=0, frames=6))
            args = dict(result["finish_args"], report="Green; motion uncertain.")
            original = Path(self.out1).read_bytes()
            Path(self.out1).write_bytes(original + b"changed")
            self.assertIn("modified or replaced", s.run_tool("finish", args)["error"])
            Path(self.out1).write_bytes(original)
            result = s.run_tool("finish", args)
            sheet.assert_not_called()
        self.assertTrue(result["ok"])
        self.assertEqual(result["export_review_status"], "optional_unreviewed")
        self.assertEqual(s.final_run, self.out1)
        self._assert_program_unchanged()

    def test_same_reply_export_and_double_finish_cannot_bypass_pending_images_and_no_repeated_hold(self):
        s = self._session(review_before_finish=True)
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        export_calls = 0

        def fake_tool(name, args, *unused):
            nonlocal export_calls
            export_calls += 1
            return rec

        with patch.object(agent, "call_tool_cli", side_effect=fake_tool):
            # Turn 1: export_video + finish + finish in the SAME reply (before image_message).
            exp = json.loads(s.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
            self.assertEqual(len(s.images), 1)
            f1 = json.loads(s.tool_result("finish", json.dumps({"report": "try 1", "final_run": self.out1})))
            f2 = json.loads(s.tool_result("finish", json.dumps({"report": "try 2", "final_run": self.out1})))

            # Appending filename without image_message() MUST NOT satisfy review; two finishes cannot bypass.
            for hold in (f1, f2):
                self.assertFalse(hold["ok"])
                self.assertTrue(hold["pending_review"])
                self.assertEqual(hold["status"], "review_required")
                self.assertNotIn("error", hold)
                self.assertEqual(hold["final_run"], self.out1)
                self.assertEqual(hold["finish_args"], {"final_run": self.out1})
                self.assertEqual(hold["export_review"]["candidate"], os.path.realpath(self.out1))
            self.assertIsNone(s.done)
            self.assertIsNone(s.final_run)
            self.assertEqual(len(s.images), 1)  # no duplicate sheet appended

            # Deliver the actual encoded image message.
            img_msg = s.image_message()
            self.assertTrue(agent.pictured(img_msg))

            # Turn 2: confirm unchanged -> succeeds immediately with NO repeated hold and NO rerender.
            f3 = json.loads(s.tool_result("finish", json.dumps({"report": "confirmed", "final_run": self.out1})))

        self.assertEqual(export_calls, 1)
        self.assertTrue(f3["ok"])
        self.assertEqual(f3["export_review_status"], "reviewed")
        self.assertEqual(s.done, "confirmed")
        self.assertEqual(s.final_run, self.out1)
        self._assert_program_unchanged()

    def test_productive_repair_needs_fresh_review_and_reselect_earlier_shown_needs_no_rerender(self):
        s = self._session(review_before_finish=True)
        rec1 = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6, pkt_sha="p1")
        rec2 = _verified_export_receipt(self.orig, self.out2, layer_video=self.layer2, start=0, frames=6, pkt_sha="p2")
        export_calls = []

        def fake_tool(name, args, *unused):
            export_calls.append(args["layer_video"])
            return rec1 if args["layer_video"] == self.layer1 else rec2

        with patch.object(agent, "call_tool_cli", side_effect=fake_tool):
            # Export & show candidate 1.
            s.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }))
            self.assertTrue(agent.pictured(s.image_message()))

            # Productive repair produces candidate 2; same-reply finish(out2) MUST hold for C2's own review.
            s.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer2, "start": 0, "frames": 6,
            }))
            hold_c2 = json.loads(s.tool_result("finish", json.dumps({"report": "try c2", "final_run": self.out2})))
            self.assertTrue(hold_c2["pending_review"])
            self.assertIsNone(s.done)

            # Show C2, then suppose editor decides C1 was actually better and reselects C1 -> immediate finish, no rerender!
            self.assertTrue(agent.pictured(s.image_message()))
            fin_c1 = json.loads(s.tool_result("finish", json.dumps({"report": "keep c1", "final_run": self.out1})))

        self.assertEqual(export_calls, [self.layer1, self.layer2])
        self.assertTrue(fin_c1["ok"])
        self.assertEqual(fin_c1["final_run"], self.out1)
        self.assertEqual(s.final_run, self.out1)

        # Also verify finishing repaired C2 directly after its review succeeds cleanly.
        s2 = self._session("s2", review_before_finish=True)
        with patch.object(agent, "call_tool_cli", side_effect=fake_tool):
            s2.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }))
            s2.image_message()
            s2.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer2, "start": 0, "frames": 6,
            }))
            hold = json.loads(s2.tool_result("finish", json.dumps({"report": "try c2", "final_run": self.out2})))
            self.assertTrue(hold["pending_review"])
            s2.image_message()
            ok_c2 = json.loads(s2.tool_result("finish", json.dumps({"report": "repaired c2", "final_run": self.out2})))
        self.assertTrue(ok_c2["ok"])
        self.assertEqual(s2.final_run, self.out2)

    def test_same_path_reexport_with_different_content_requires_new_review(self):
        s = self._session(review_before_finish=True)
        shared_path = self.sess_dir / "shared_delivery.mp4"
        _write_mp4(shared_path, _solid_frames(6, (30, 200, 30)))
        sha1 = _sha256_file(shared_path)
        rec1 = _verified_export_receipt(self.orig, shared_path, layer_video=self.layer1, start=0, frames=6, pkt_sha="p1")

        with patch.object(agent, "call_tool_cli", return_value=rec1):
            exp1 = json.loads(s.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
        sheet1 = exp1["sheet"]
        self.assertIn(sha1[:12], Path(sheet1).name)
        self.assertTrue(agent.pictured(s.image_message()))

        # Legitimate second export_video overwrites the SAME path with DIFFERENT content.
        _write_mp4(shared_path, _solid_frames(6, (220, 40, 40)))
        sha2 = _sha256_file(shared_path)
        self.assertNotEqual(sha1, sha2)
        rec2 = _verified_export_receipt(self.orig, shared_path, layer_video=self.layer2, start=0, frames=6, pkt_sha="p2")

        with patch.object(agent, "call_tool_cli", return_value=rec2):
            exp2 = json.loads(s.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer2, "start": 0, "frames": 6,
            })))
            sheet2 = exp2["sheet"]
            self.assertNotEqual(sheet1, sheet2)
            self.assertIn(sha2[:12], Path(sheet2).name)
            # Review of sha1 MUST NOT carry over to sha2 at the same path!
            hold = json.loads(s.tool_result("finish", json.dumps({"report": "new content", "final_run": str(shared_path)})))
            self.assertTrue(hold["pending_review"])
            self.assertIsNone(s.done)
            self.assertTrue(agent.pictured(s.image_message()))
            fin = json.loads(s.tool_result("finish", json.dumps({"report": "confirmed v2", "final_run": str(shared_path)})))
        self.assertTrue(fin["ok"])
        self.assertEqual(fin["export_review_status"], "reviewed")
        self.assertEqual(s.final_run, str(shared_path))

    def test_replaced_file_symlink_and_foreign_file_rejected(self):
        s = self._session(review_before_finish=True)
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        with patch.object(agent, "call_tool_cli", return_value=rec):
            s.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }))
        self.assertTrue(agent.pictured(s.image_message()))

        # 1. Foreign file outside session -> rejected with error.
        foreign = _write_mp4(self.root / "foreign.mp4", _solid_frames(4, (90, 90, 90)))
        bad_foreign = json.loads(s.tool_result("finish", json.dumps({"report": "foreign", "final_run": foreign})))
        self.assertIn("error", bad_foreign)
        self.assertIsNone(s.done)

        # 2. Unauthorized in-place replacement of delivered MP4 on disk -> rejected with error!
        _write_mp4(self.out1, _solid_frames(6, (250, 250, 10)))
        bad_replaced = json.loads(s.tool_result("finish", json.dumps({"report": "tampered", "final_run": self.out1})))
        self.assertIn("error", bad_replaced)
        self.assertIn("modified or replaced", bad_replaced["error"])
        self.assertIsNone(s.done)

        # 3. Replacing a delivered MP4 with a symlink to another session file -> rejected with error!
        link_path = self.sess_dir / "link_delivery.mp4"
        _write_mp4(link_path, _solid_frames(6, (10, 100, 200)))
        rec_link = _verified_export_receipt(self.orig, link_path, layer_video=self.layer2, start=0, frames=6)
        with patch.object(agent, "call_tool_cli", return_value=rec_link):
            s.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer2, "start": 0, "frames": 6,
            }))
        s.image_message()
        link_path.unlink()
        link_path.symlink_to(self.out2)
        s.made.add(self.out2)
        bad_sym = json.loads(s.tool_result("finish", json.dumps({"report": "symlink", "final_run": str(link_path)})))
        self.assertIn("error", bad_sym)
        self.assertIsNone(s.done)

    def test_auto_export_at_finish_native_job_and_named_take_preserve_canonical_final_run(self):
        # 1. Native job auto-export inside finish preserves canonical job ID as final_run.
        s_job = self._session(review_before_finish=True)
        job_id = "edit000001"
        s_job.jobs.append(job_id)
        native_rec = _verified_export_receipt(self.orig, self.out1, edited=job_id, layer_video=None, start=4, frames=6)
        export_calls = 0

        def fake_tool_job(name, args, *unused):
            nonlocal export_calls
            if name == "export_video":
                export_calls += 1
                return native_rec
            raise AssertionError(f"unexpected {name}")

        with patch.object(agent, "call_tool_cli", side_effect=fake_tool_job), \
             patch("freedirector.harness.client.record", return_value={"job": {"id": job_id, "kind": "branch"}}), \
             patch("freedirector.harness.rendering.film._import_record", return_value={"job": {"id": "src0000001"}}), \
             patch("freedirector.video_agent.recipes.bind.span", return_value={"first": 4, "end": 10}):
            hold = json.loads(s_job.tool_result("finish", json.dumps({"report": "native", "final_run": job_id})))
            self.assertTrue(hold["pending_review"])
            self.assertEqual(hold["final_run"], job_id)
            self.assertEqual(hold["finish_args"], {"final_run": job_id})
            self.assertEqual(hold["export_review"]["canonical_final_run"], job_id)
            self.assertEqual(hold["export_review"]["candidate"], os.path.realpath(self.out1))
            self.assertEqual(hold["export_review"]["job_frame_indices"], [4, 6, 8, 9])
            self.assertIsNone(s_job.done)
            self.assertIsNone(s_job.final_run)
            self.assertTrue(agent.pictured(s_job.image_message()))

            # Confirming with the exported view path ALSO resolves back to canonical job_id with zero rerender!
            ok = json.loads(s_job.tool_result("finish", json.dumps({"report": "native ok", "final_run": self.out1})))
        self.assertEqual(export_calls, 1)
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["final_run"], job_id)
        self.assertEqual(s_job.final_run, job_id)

        # 2. Unexported named take (`take1`) delivered inside finish holds, then confirms with zero rerender.
        s_take = self._session("take_sess", review_before_finish=True)
        Path(s_take.dir).mkdir(parents=True, exist_ok=True)
        s_take.video.takes.write({
            "take": "take1",
            "video": self.layer1,
            "delivery": {"name": "export_video", "args": {
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }},
        })
        take_rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        deliver_calls = 0

        def fake_box_call(name, args):
            nonlocal deliver_calls
            deliver_calls += 1
            return s_take.run_tool(args["name"], args["args"])

        s_take.video.call = fake_box_call
        with patch.object(agent, "call_tool_cli", return_value=take_rec):
            hold_t = json.loads(s_take.tool_result("finish", json.dumps({"report": "take1", "final_run": "take1"})))
            self.assertTrue(hold_t["pending_review"])
            self.assertEqual(hold_t["final_run"], self.out1)
            self.assertEqual(hold_t["finish_args"], {"final_run": "take1"})
            self.assertIsNone(s_take.done)
            self.assertTrue(agent.pictured(s_take.image_message()))
            ok_t = json.loads(s_take.tool_result("finish", json.dumps({"report": "take1 ok", "final_run": "take1"})))
        self.assertEqual(deliver_calls, 1)
        self.assertTrue(ok_t["ok"])
        self.assertEqual(ok_t["final_run"], self.out1)
        self.assertEqual(s_take.final_run, self.out1)

        # 3. Bound finished layer auto-exported at finish holds, then alias confirmation succeeds with zero rerender.
        s_layer = self._session("layer_sess", review_before_finish=True)
        s_layer.video.layer_exports = {os.path.realpath(self.layer1): "exp_handle_1"}
        s_layer.video.handles = SimpleNamespace(read=lambda k: {
            "tool": "export_video",
            "value": {"edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6},
        })
        layer_exports = 0

        def fake_tool_layer(name, args, *unused):
            nonlocal layer_exports
            layer_exports += 1
            return take_rec

        with patch.object(agent, "call_tool_cli", side_effect=fake_tool_layer):
            hold_l = json.loads(s_layer.tool_result("finish", json.dumps({"report": "auto layer", "final_run": self.layer1})))
            self.assertTrue(hold_l["pending_review"])
            self.assertEqual(hold_l["final_run"], os.path.realpath(self.out1))
            self.assertIn("export", hold_l)
            self.assertIsNone(s_layer.done)
            self.assertTrue(agent.pictured(s_layer.image_message()))
            # Confirming with the original layer alias reuses the already-exported view with zero rerender.
            ok_l = json.loads(s_layer.tool_result("finish", json.dumps({"report": "auto layer ok", "final_run": self.layer1})))
        self.assertEqual(layer_exports, 1)
        self.assertTrue(ok_l["ok"])
        self.assertEqual(ok_l["final_run"], os.path.realpath(self.out1))
        self.assertEqual(s_layer.final_run, os.path.realpath(self.out1))

    def test_failed_sheet_generation_and_image_decode_failure_are_honest_and_recoverable(self):
        # 1. _export_sheet returns None -> honest unavailable hold once, confirm next turn (no fabricated frames).
        s1 = self._session("fail1", review_before_finish=True)
        Path(s1.dir).mkdir(parents=True, exist_ok=True)
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(s1, "_export_sheet", return_value=None):
            exp = json.loads(s1.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
            er = exp["export_review"]
            self.assertIsNone(er["sheet"])
            self.assertEqual(er["sheet_status"], "unavailable")
            self.assertIn("sheet_error", er)
            self.assertNotIn("frame_indices", er)
            self.assertEqual(s1.images, [])

            hold = json.loads(s1.tool_result("finish", json.dumps({"report": "r1", "final_run": self.out1})))
            self.assertTrue(hold["pending_review"])
            self.assertEqual(hold["export_review"]["sheet_status"], "unavailable")
            self.assertIsNone(s1.done)

            ok = json.loads(s1.tool_result("finish", json.dumps({"report": "r2", "final_run": self.out1})))
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["export_review_status"], "sheet_unavailable")
            self.assertEqual(s1.final_run, self.out1)

        # 2. _export_sheet raises an exception -> caught cleanly, no crash, honest hold once + confirm next turn.
        s2 = self._session("fail2", review_before_finish=True)
        Path(s2.dir).mkdir(parents=True, exist_ok=True)
        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(s2, "_export_sheet", side_effect=RuntimeError("codec boom")):
            exp2 = json.loads(s2.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
            self.assertEqual(exp2["export_review"]["sheet_status"], "unavailable")
            self.assertIn("codec boom", exp2["export_review"]["sheet_error"])
            hold2 = json.loads(s2.tool_result("finish", json.dumps({"report": "r1", "final_run": self.out1})))
            self.assertTrue(hold2["pending_review"])
            ok2 = json.loads(s2.tool_result("finish", json.dumps({"report": "r2", "final_run": self.out1})))
            self.assertTrue(ok2["ok"])
            self.assertEqual(ok2["export_review_status"], "sheet_unavailable")

        # 3. Sheet renders, then corrupts before image_message() -> NOT counted as shown; next turn confirms honestly.
        s3 = self._session("fail3", review_before_finish=True)
        Path(s3.dir).mkdir(parents=True, exist_ok=True)
        with patch.object(agent, "call_tool_cli", return_value=rec):
            exp3 = json.loads(s3.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
            sheet_p = Path(exp3["sheet"])
            sheet_p.write_bytes(b"not a valid jpeg at all")
            # Same-reply finish MUST still hold while image is pending!
            hold3 = json.loads(s3.tool_result("finish", json.dumps({"report": "r1", "final_run": self.out1})))
            self.assertTrue(hold3["pending_review"])
            msg = s3.image_message()
            self.assertFalse(agent.pictured(msg))
            self.assertIn("Could not load images", msg["content"])
            # Candidate must NOT be in shown!
            self.assertEqual(s3._review_state()["shown"], set())
            ok3 = json.loads(s3.tool_result("finish", json.dumps({"report": "r2", "final_run": self.out1})))
            self.assertTrue(ok3["ok"])
            self.assertEqual(ok3["export_review_status"], "sheet_unavailable")

        # 4. Same-reply double finish during CLI turn (_in_turn=True) when sheet fails cannot bypass in same reply.
        s4 = self._session("fail4", review_before_finish=True)
        Path(s4.dir).mkdir(parents=True, exist_ok=True)
        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(s4, "_export_sheet", return_value=None):
            s4._in_turn = True
            s4._review_state()["reply_held"].clear()
            s4.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }))
            h_a = json.loads(s4.tool_result("finish", json.dumps({"report": "r1", "final_run": self.out1})))
            h_b = json.loads(s4.tool_result("finish", json.dumps({"report": "r2", "final_run": self.out1})))
            s4._in_turn = False
            self.assertTrue(h_a["pending_review"])
            self.assertTrue(h_b["pending_review"])
            self.assertIsNone(s4.done)
            # Next turn clears reply_held -> confirms cleanly with no repeated hold.
            s4._review_state()["reply_held"].clear()
            ok4 = json.loads(s4.tool_result("finish", json.dumps({"report": "r3", "final_run": self.out1})))
            self.assertTrue(ok4["ok"])
            self.assertEqual(ok4["export_review_status"], "sheet_unavailable")

    def test_forced_stop_time_and_allowed_finish_never_blocked(self):
        # 1. allowed == {"finish"} (forced stop) completes without hold.
        s1 = self._session("stop1", review_before_finish=True)
        Path(s1.dir).mkdir(parents=True, exist_ok=True)
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        with patch.object(agent, "call_tool_cli", return_value=rec):
            s1.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }))
            s1.allowed = {"finish"}
            fin = json.loads(s1.tool_result("finish", json.dumps({"report": "time up", "final_run": self.out1})))
        self.assertTrue(fin["ok"])
        self.assertEqual(fin["export_review_status"], "forced_stop_unreviewed")
        self.assertEqual(s1.final_run, self.out1)

        # 2. Expired deadline completes without hold.
        s2 = self._session("stop2", review_before_finish=True)
        Path(s2.dir).mkdir(parents=True, exist_ok=True)
        with patch.object(agent, "call_tool_cli", return_value=rec):
            s2.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }))
            s2.deadline = time.time() - 5.0
            fin2 = json.loads(s2.tool_result("finish", json.dumps({"report": "deadline", "final_run": self.out1})))
        self.assertTrue(fin2["ok"])
        self.assertEqual(fin2["export_review_status"], "forced_stop_unreviewed")

    def test_edit_subject_export_true_reuses_single_review_sheet(self):
        s = self._session("subj", review_before_finish=True)
        Path(s.dir).mkdir(parents=True, exist_ok=True)
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        box = s.video
        box.session = s
        box.names = {"export_video", "layer_retouch", "frames"}
        box.handles = SimpleNamespace(
            save=lambda *a, **kw: "h1",
            read=lambda k: {"tool": "export_video", "value": {
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }},
        )
        box._save_state = lambda: None
        box.call = lambda name, args: s.run_tool(args["name"], args["args"])

        # Simulate subject.run's export=True + _in_subject=True path around deliver() and sheet reuse.
        take = box.takes.write({
            "take": "take1",
            "on": None,
            "root": "src0000001",
            "video": self.layer1,
            "delivery": {"name": "export_video", "args": {
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }},
        })
        box._in_subject = True
        try:
            with patch.object(agent, "call_tool_cli", return_value=rec), \
                 patch.object(subject, "_evidence", side_effect=AssertionError("must not build a second sheet")):
                exported = subject.deliver(box, take)
                # Verify single review sheet was built and queued even while _in_subject is True.
                self.assertIn("sheet", exported)
                self.assertIn("export_review", exported)
                self.assertEqual(len(s.images), 1)
                self.assertEqual(s.images[0], exported["sheet"])
                # Same-reply finish("take1") holds before image_message().
                hold = json.loads(s.tool_result("finish", json.dumps({"report": "same turn", "final_run": "take1"})))
                self.assertTrue(hold["pending_review"])
                self.assertEqual(len(s.images), 1)
        finally:
            box._in_subject = False

        # Deliver image message -> next-turn finish("take1") succeeds immediately without rerender.
        self.assertTrue(agent.pictured(s.image_message()))
        ok = json.loads(s.tool_result("finish", json.dumps({"report": "after review", "final_run": "take1"})))
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["export_review_status"], "reviewed")
        self.assertEqual(s.final_run, self.out1)

    def test_resumed_restores_shown_and_missing_sheet_honestly(self):
        # 1. Valid sheet on disk -> resumed() replays image_message() -> finish succeeds immediately.
        s1 = self._session("res1", review_before_finish=True)
        Path(s1.dir).mkdir(parents=True, exist_ok=True)
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        with patch.object(agent, "call_tool_cli", return_value=rec):
            exp = json.loads(s1.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
        sheet_p = exp["sheet"]
        tr = Path(s1.dir) / "transcript.jsonl"
        tr.write_text("\n".join([
            json.dumps({"role": "assistant", "turn": 0, "content": "", "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "export_video", "arguments": "{}"}}
            ]}),
            json.dumps({"role": "tool", "name": "export_video", "tool_call_id": "c0",
                        "content": json.dumps(exp), "made": [self.out1]}),
            json.dumps({"role": "user", "images": [sheet_p]}),
        ]) + "\n")

        s_res = self._session("res1", review_before_finish=True)
        agent.resumed(str(tr), [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}], s_res)
        fin = json.loads(s_res.tool_result("finish", json.dumps({"report": "resumed ok", "final_run": self.out1})))
        self.assertTrue(fin["ok"])
        self.assertEqual(fin["export_review_status"], "reviewed")

        # 2. Sheet removed before resume -> NOT counted as shown -> holds once honestly, then confirms.
        Path(sheet_p).unlink()
        s_res2 = self._session("res1", review_before_finish=True)
        agent.resumed(str(tr), [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}], s_res2)
        hold = json.loads(s_res2.tool_result("finish", json.dumps({"report": "resumed miss", "final_run": self.out1})))
        self.assertTrue(hold["pending_review"])
        self.assertEqual(hold["export_review"]["sheet_status"], "unavailable")
        self.assertNotIn("frame_indices", hold["export_review"])
        ok = json.loads(s_res2.tool_result("finish", json.dumps({"report": "confirm miss", "final_run": self.out1})))
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["export_review_status"], "sheet_unavailable")

    def test_changed_review_sheet_bytes_rejected_on_load_and_resume_with_siblings_kept(self):
        from PIL import Image

        def write_jpeg(path, color):
            Image.new("RGB", (32, 32), color).save(path, "JPEG", quality=92)
            return str(path)

        sibling = write_jpeg(self.sess_dir / "sibling.jpg", (40, 200, 60))
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)

        # 1. Valid 32x32 purple JPEG written to exp["sheet"] between export_video and image_message():
        #    same-reply finishes stay held, purple JPEG is never decoded/attached, valid sibling survives,
        #    actionable feedback is emitted, and next-turn finish confirms honestly as sheet_unavailable.
        s1 = self._session("tamper1", review_before_finish=True)
        read_calls = []
        real_read = viz.read_video
        open_calls = []
        real_open = Image.open

        def spy_read(p):
            read_calls.append(os.path.realpath(p))
            return real_read(p)

        def spy_open(fp, *a, **kw):
            open_calls.append(fp)
            return real_open(fp, *a, **kw)

        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(viz, "read_video", side_effect=spy_read):
            exp = json.loads(s1.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
            sheet_p = exp["sheet"]
            self.assertEqual(exp["export_review"]["sheet_sha256"], _sha256_file(sheet_p))
            self.assertEqual(read_calls, [os.path.realpath(self.orig), os.path.realpath(self.out1)])

            # Replace generated sheet with a valid DIFFERENT 32x32 purple JPEG and add a valid sibling image.
            write_jpeg(sheet_p, (160, 32, 200))
            s1.images = [sibling, sheet_p]

            # Same-reply double finish before image_message() cannot bypass and reports unavailable honestly.
            h1 = json.loads(s1.tool_result("finish", json.dumps({"report": "try 1", "final_run": self.out1})))
            h2 = json.loads(s1.tool_result("finish", json.dumps({"report": "try 2", "final_run": self.out1})))
            for hold in (h1, h2):
                self.assertFalse(hold["ok"])
                self.assertTrue(hold["pending_review"])
                self.assertEqual(hold["export_review"]["sheet_status"], "unavailable")
                self.assertNotIn("frame_indices", hold["export_review"])
            self.assertIsNone(s1.done)

            # image_message() rejects tampered sheet without PIL-decoding it and keeps the valid sibling.
            with patch.object(Image, "open", side_effect=spy_open):
                msg = s1.image_message()
            self.assertEqual(len(read_calls), 2)  # no second video decode or re-render
            self.assertEqual(open_calls, [sibling])  # tampered sheet never decoded by PIL
            self.assertTrue(agent.pictured(msg))
            image_parts = [p for p in msg["content"] if p.get("type") == "image_url"]
            text_parts = [p["text"] for p in msg["content"] if p.get("type") == "text"]
            self.assertEqual(len(image_parts), 1)
            self.assertIn(sibling, text_parts[0])
            self.assertNotIn(sheet_p, text_parts[0])
            self.assertIn("Could not load images", text_parts[-1])
            self.assertIn(sheet_p, text_parts[-1])
            self.assertIn("changed on disk", text_parts[-1])
            self.assertEqual(s1._review_state()["shown"], set())

            # Following turn confirms honestly with sheet_unavailable (never "reviewed").
            ok1 = json.loads(s1.tool_result("finish", json.dumps({"report": "confirmed", "final_run": self.out1})))
            self.assertTrue(ok1["ok"])
            self.assertEqual(ok1["export_review_status"], "sheet_unavailable")
            self.assertEqual(s1.final_run, self.out1)

        # 2. Direct replacement with no sibling and no same-reply finish: view_image & image_message reject it.
        s2 = self._session("tamper2", review_before_finish=True)
        with patch.object(agent, "call_tool_cli", return_value=rec):
            exp2 = json.loads(s2.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
            write_jpeg(exp2["sheet"], (160, 32, 200))
            v_err = json.loads(s2.tool_result("view_image", json.dumps({"path": exp2["sheet"]})))
            self.assertIn("error", v_err)
            self.assertIn("changed on disk", v_err["error"])
            msg2 = s2.image_message()
            self.assertFalse(agent.pictured(msg2))
            self.assertIn("Could not load images", msg2["content"])
            self.assertIn("changed on disk", msg2["content"])
            self.assertEqual(s2._review_state()["shown"], set())
            ok2 = json.loads(s2.tool_result("finish", json.dumps({"report": "next turn", "final_run": self.out1})))
            self.assertTrue(ok2["ok"])
            self.assertEqual(ok2["export_review_status"], "sheet_unavailable")

        # 3. Symlink replacement of exp["sheet"] to a valid 32x32 purple JPEG is rejected.
        s3 = self._session("tamper3", review_before_finish=True)
        purple = write_jpeg(self.sess_dir / "purple_target.jpg", (160, 32, 200))
        with patch.object(agent, "call_tool_cli", return_value=rec):
            exp3 = json.loads(s3.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
            Path(exp3["sheet"]).unlink()
            Path(exp3["sheet"]).symlink_to(purple)
            msg3 = s3.image_message()
            self.assertFalse(agent.pictured(msg3))
            self.assertIn("symlink", msg3["content"])
            self.assertEqual(s3._review_state()["shown"], set())
            ok3 = json.loads(s3.tool_result("finish", json.dumps({"report": "after sym", "final_run": self.out1})))
            self.assertTrue(ok3["ok"])
            self.assertEqual(ok3["export_review_status"], "sheet_unavailable")

        # 4. Resume with changed sheet bytes (and valid sibling) AND path-only transcript without sheet_sha256:
        #    neither produces a false "reviewed" verdict or attaches the changed/unbound sheet.
        s4 = self._session("tamper_res", review_before_finish=True)
        with patch.object(agent, "call_tool_cli", return_value=rec):
            exp4 = json.loads(s4.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            })))
        res_sheet = exp4["sheet"]
        tr_changed = Path(s4.dir) / "transcript_changed.jsonl"
        tr_changed.write_text("\n".join([
            json.dumps({"role": "assistant", "turn": 0, "content": "", "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "export_video", "arguments": "{}"}}
            ]}),
            json.dumps({"role": "tool", "name": "export_video", "tool_call_id": "c0",
                        "content": json.dumps(exp4), "made": [self.out1]}),
            json.dumps({"role": "user", "images": [sibling, res_sheet]}),
        ]) + "\n")
        write_jpeg(res_sheet, (160, 32, 200))

        s4_res = self._session("tamper_res", review_before_finish=True)
        msgs4 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        agent.resumed(str(tr_changed), msgs4, s4_res)
        last_msg = msgs4[-1]
        self.assertTrue(agent.pictured(last_msg))
        self.assertEqual(sum(p.get("type") == "image_url" for p in last_msg["content"]), 1)
        self.assertIn("changed on disk", last_msg["content"][-1]["text"])
        self.assertEqual(s4_res._review_state()["shown"], set())
        ok4 = json.loads(s4_res.tool_result("finish", json.dumps({"report": "resumed", "final_run": self.out1})))
        self.assertTrue(ok4["ok"])
        self.assertEqual(ok4["export_review_status"], "sheet_unavailable")

        # Path-only transcript (export_review lacks sheet_sha256) must NOT pass on path-only match.
        exp_path_only = json.loads(json.dumps(exp4))
        exp_path_only["export_review"].pop("sheet_sha256", None)
        tr_path_only = Path(s4.dir) / "transcript_path_only.jsonl"
        tr_path_only.write_text("\n".join([
            json.dumps({"role": "assistant", "turn": 0, "content": "", "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "export_video", "arguments": "{}"}}
            ]}),
            json.dumps({"role": "tool", "name": "export_video", "tool_call_id": "c0",
                        "content": json.dumps(exp_path_only), "made": [self.out1]}),
            json.dumps({"role": "user", "images": [res_sheet]}),
        ]) + "\n")
        s4_po = self._session("tamper_res", review_before_finish=True)
        msgs_po = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        agent.resumed(str(tr_path_only), msgs_po, s4_po)
        self.assertFalse(agent.pictured(msgs_po[-1]))
        self.assertIn("Could not load images", msgs_po[-1]["content"])
        self.assertEqual(s4_po._review_state()["shown"], set())
        ok_po = json.loads(s4_po.tool_result("finish", json.dumps({"report": "path only", "final_run": self.out1})))
        self.assertTrue(ok_po["ok"])
        self.assertEqual(ok_po["export_review_status"], "sheet_unavailable")

    def test_tool_turn_context_blocks_failed_sheet_double_finish_cleans_up_and_keeps_last_turn(self):
        rec = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)

        # 1. Failed-sheet double finish inside `with s.tool_turn():` holds both, then next turn confirms.
        s = self._session("turn_api", review_before_finish=True)
        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(s, "_export_sheet", return_value=None):
            with s.tool_turn():
                self.assertTrue(s._in_turn)
                s.tool_result("export_video", json.dumps({
                    "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
                }))
                h1 = json.loads(s.tool_result("finish", json.dumps({"report": "r1", "final_run": self.out1})))
                h2 = json.loads(s.tool_result("finish", json.dumps({"report": "r2", "final_run": self.out1})))
            self.assertFalse(s._in_turn)
            self.assertEqual(s._review_state()["reply_held"], set())
            self.assertTrue(h1["pending_review"])
            self.assertTrue(h2["pending_review"])
            self.assertIsNone(s.done)

            with s.tool_turn():
                ok = json.loads(s.tool_result("finish", json.dumps({"report": "r3", "final_run": self.out1})))
            self.assertFalse(s._in_turn)
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["export_review_status"], "sheet_unavailable")
            self.assertEqual(s.final_run, self.out1)

        # 2. Exception inside `with s.tool_turn():` cleans up `_in_turn` and `reply_held` via try/finally.
        s_exc = self._session("turn_exc", review_before_finish=True)
        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(s_exc, "_export_sheet", return_value=None):
            with self.assertRaises(RuntimeError):
                with s_exc.tool_turn():
                    s_exc.tool_result("export_video", json.dumps({
                        "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
                    }))
                    h = json.loads(s_exc.tool_result("finish", json.dumps({"report": "r1", "final_run": self.out1})))
                    self.assertTrue(h["pending_review"])
                    self.assertTrue(bool(s_exc._review_state()["reply_held"]))
                    raise RuntimeError("caller interrupted")
            self.assertFalse(s_exc._in_turn)
            self.assertEqual(s_exc._review_state()["reply_held"], set())
            ok_exc = json.loads(s_exc.tool_result("finish", json.dumps({"report": "r2", "final_run": self.out1})))
            self.assertTrue(ok_exc["ok"])
            self.assertEqual(ok_exc["export_review_status"], "sheet_unavailable")

        # 3. Last-turn behavior is preserved via both `tool_turn(last_turn=True)` and pre-set `_last_turn`.
        s_last = self._session("turn_last", review_before_finish=True)
        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(s_last, "_export_sheet", return_value=None):
            with s_last.tool_turn(last_turn=True):
                s_last.tool_result("export_video", json.dumps({
                    "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
                }))
                fin = json.loads(s_last.tool_result("finish", json.dumps({"report": "last", "final_run": self.out1})))
            self.assertFalse(s_last._last_turn)
            self.assertTrue(fin["ok"])
            self.assertEqual(fin["export_review_status"], "forced_stop_unreviewed")

        s_last2 = self._session("turn_last2", review_before_finish=True)
        s_last2._last_turn = True
        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(s_last2, "_export_sheet", return_value=None):
            with s_last2.tool_turn():
                s_last2.tool_result("export_video", json.dumps({
                    "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
                }))
                fin2 = json.loads(s_last2.tool_result("finish", json.dumps({"report": "last2", "final_run": self.out1})))
            self.assertTrue(s_last2._last_turn)
            self.assertTrue(fin2["ok"])
            self.assertEqual(fin2["export_review_status"], "forced_stop_unreviewed")

    def test_opt_out_scoping_preserves_native_digests_and_avoids_redundant_mp4_hashes(self):
        real_sha = agent._file_sha256
        sha_calls = []

        def spy_sha(path):
            sha_calls.append(os.path.realpath(path))
            return real_sha(path)

        # 1. Opt-out layer session: zero _file_sha256 calls, no _review state, no new finish integrity check.
        opt_out = _write_mp4(self.runs / "opt_layer_out.mp4", _solid_frames(6, (30, 200, 30)))
        rec_opt = _verified_export_receipt(self.orig, opt_out, layer_video=self.layer1, start=0, frames=6)
        s_opt = self._session("opt_layer", review_before_finish=False)
        with patch.object(agent, "call_tool_cli", return_value=rec_opt), \
             patch.object(agent, "_file_sha256", side_effect=spy_sha):
            with s_opt.tool_turn():
                s_opt.tool_result("export_video", json.dumps({
                    "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
                }))
                # Opt-out finish does not run the review-only integrity check or hash layer MP4s.
                _write_mp4(opt_out, _solid_frames(6, (200, 200, 20)))
                fin_opt = json.loads(s_opt.tool_result("finish", json.dumps({"report": "opt", "final_run": opt_out})))
        self.assertTrue(fin_opt["ok"])
        self.assertIsNone(s_opt._review)
        self.assertEqual(sha_calls, [])

        # 2. Direct session (even with review_before_finish=True): zero _file_sha256 calls and no _review state.
        s_dir = self._session("opt_direct", review_before_finish=True, direct=True)
        with patch.object(agent, "call_tool_cli", return_value=rec_opt), \
             patch.object(agent, "_file_sha256", side_effect=spy_sha):
            s_dir.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }))
            fin_dir = json.loads(s_dir.tool_result("finish", json.dumps({"report": "dir", "final_run": opt_out})))
        self.assertTrue(fin_dir["ok"])
        self.assertIsNone(s_dir._review)
        self.assertEqual(sha_calls, [])

        # 3. Opt-out native job export STILL records digest in exported_renders and rejects tampered path alias.
        nat_out = _write_mp4(self.runs / "opt_native_out.mp4", _solid_frames(6, (50, 120, 200)))
        rec_nat = _verified_export_receipt(self.orig, nat_out, edited="edit000001", layer_video=None, start=0, frames=6)
        s_nat = self._session("opt_native", review_before_finish=False)
        s_nat.jobs.append("edit000001")
        with patch.object(agent, "call_tool_cli", return_value=rec_nat), \
             patch.object(agent, "_file_sha256", side_effect=spy_sha):
            s_nat.tool_result("export_video", json.dumps({"edited": "edit000001", "start": 0, "frames": 6}))
        self.assertIsNone(s_nat._review)
        self.assertEqual(sha_calls, [os.path.realpath(nat_out)])
        self.assertIn(os.path.realpath(nat_out), s_nat.exported_renders)
        self.assertIsNotNone(s_nat.exported_renders[os.path.realpath(nat_out)][2])
        _write_mp4(nat_out, _solid_frames(6, (250, 20, 20)))
        self.assertIsNone(s_nat._resolve_exported_render(nat_out))

        # 4. Enabled interactive session avoids redundant full MP4 hashes (1 per export, 1 per finish).
        sha_calls.clear()
        s_en = self._session("enabled_hash", review_before_finish=True)
        rec_l = _verified_export_receipt(self.orig, self.out1, layer_video=self.layer1, start=0, frames=6)
        with patch.object(agent, "call_tool_cli", return_value=rec_l), \
             patch.object(agent, "_file_sha256", side_effect=spy_sha):
            s_en.tool_result("export_video", json.dumps({
                "edited": "src0000001", "layer_video": self.layer1, "start": 0, "frames": 6,
            }))
            self.assertEqual(sha_calls, [os.path.realpath(self.out1)])
            self.assertTrue(agent.pictured(s_en.image_message()))
            sha_calls.clear()
            fin_l = json.loads(s_en.tool_result("finish", json.dumps({"report": "ok", "final_run": self.out1})))
            self.assertTrue(fin_l["ok"])
            self.assertEqual(fin_l["export_review_status"], "reviewed")
            self.assertEqual(sha_calls, [os.path.realpath(self.out1)])

        # Enabled native job export + path-alias finish: 1 MP4 hash on export, 1 on finish.
        sha_calls.clear()
        s_en_job = self._session("enabled_job_hash", review_before_finish=True)
        s_en_job.jobs.append("edit000002")
        rec_j = _verified_export_receipt(self.orig, self.out2, edited="edit000002", layer_video=None, start=0, frames=6)
        with patch.object(agent, "call_tool_cli", return_value=rec_j), \
             patch.object(agent, "_file_sha256", side_effect=spy_sha):
            s_en_job.tool_result("export_video", json.dumps({"edited": "edit000002", "start": 0, "frames": 6}))
            self.assertEqual(sha_calls, [os.path.realpath(self.out2)])
            self.assertTrue(agent.pictured(s_en_job.image_message()))
            sha_calls.clear()
            fin_j = json.loads(s_en_job.tool_result("finish", json.dumps({"report": "ok job", "final_run": self.out2})))
            self.assertTrue(fin_j["ok"])
            self.assertEqual(fin_j["final_run"], "edit000002")
            self.assertEqual(fin_j["export_review_status"], "reviewed")
            self.assertEqual(sha_calls, [os.path.realpath(self.out2)])


class CliMainActivationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.asset = Path(_write_mp4(self.root / "clip.mp4", _solid_frames(6, (40, 40, 40))))
        self.brief = self.root / "brief.txt"
        self.brief.write_text("Brighten the clip.")

    def tearDown(self):
        self._tmp.cleanup()

    def test_cli_stock_video_loop_enables_review_holds_same_reply_and_respects_max_turns(self):
        fdhome = self.root / "fdhome"
        runs = fdhome / "runs" / "export"
        sess = self.root / "cli_sess"
        orig = _write_mp4(runs / "orig.mp4", _solid_frames(6, (40, 40, 40)))
        layer = _write_mp4(runs / "layer.mp4", _solid_frames(6, (40, 180, 40)))
        out = _write_mp4(runs / "out.mp4", _solid_frames(6, (40, 180, 40)))
        rec = _verified_export_receipt(orig, out, edited="src0000001", layer_video=layer, start=0, frames=6)

        patch_args = dict(
            source="src0000001", draft=orig, out=layer,
            patches=[dict(frame=2, keys=[[0, 4, 4, 40, 4, 40, 40], [4, 4, 4, 40, 4, 40, 40]])],
        )

        def fake_tool(name, args, program_path, *unused):
            if name == "layer_retouch":
                res = {"draft": layer, "source": "src0000001"}
                Path(program_path).parent.mkdir(parents=True, exist_ok=True)
                Path(program_path).write_text(json.dumps({"program": [
                    {"tool": "layer_retouch", "arguments": dict(args), "result": res},
                ]}))
                return res
            if name == "export_video":
                return rec
            raise AssertionError(f"unexpected tool {name}")

        turn_idx = {"n": 0}
        seen_image_turn = {"ok": False}

        def provider(args, messages, tools):
            n = turn_idx["n"]
            turn_idx["n"] += 1
            if n == 0:
                # Produce session-owned layer, then same reply: export_video + two finish calls.
                return {"choices": [{"message": {"role": "assistant", "tool_calls": [
                    {"id": "t0a", "type": "function", "function": {
                        "name": "tool_call",
                        "arguments": json.dumps({"name": "layer_retouch", "args": patch_args}),
                    }},
                    {"id": "t0", "type": "function", "function": {
                        "name": "export_video",
                        "arguments": json.dumps({"edited": "src0000001", "layer_video": layer, "start": 0, "frames": 6}),
                    }},
                    {"id": "t1", "type": "function", "function": {
                        "name": "finish",
                        "arguments": json.dumps({"report": "premature 1", "final_run": out}),
                    }},
                    {"id": "t2", "type": "function", "function": {
                        "name": "finish",
                        "arguments": json.dumps({"report": "premature 2", "final_run": out}),
                    }},
                ]}}]}
            seen_image_turn["ok"] = agent.pictured(messages[-1])
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "t3", "type": "function", "function": {
                    "name": "finish",
                    "arguments": json.dumps({"report": "confirmed after sheet", "final_run": out}),
                }},
            ]}}]}

        with patch.object(agent, "complete", provider), \
             patch.dict(os.environ, FREEDIRECTOR_HOME=str(fdhome)), \
             patch.object(agent, "RH", str(fdhome)), \
             patch.object(agent, "call_tool_cli", side_effect=fake_tool), \
             patch.object(agent.Session, "final_check", return_value={"checked": True}):
            agent.main([str(sess), str(self.brief), "--video", str(self.asset), "--finish-edit",
                        "--max-turns", "4", "--model", "mock", "--base-url", "http://localhost:1122/v1"])

        self.assertTrue(seen_image_turn["ok"])
        records = [json.loads(line) for line in (sess / "transcript.jsonl").read_text().splitlines()]
        tools = [json.loads(r["content"]) for r in records if r["role"] == "tool"]
        self.assertIn("export_review", tools[1])
        self.assertTrue(tools[2]["pending_review"])
        self.assertTrue(tools[3]["pending_review"])
        self.assertTrue(tools[4]["ok"])
        self.assertEqual(tools[4]["export_review_status"], "reviewed")
        outcome = json.loads((sess / "outcome.json").read_text())
        self.assertEqual(outcome["ended"], "finish")
        self.assertEqual(outcome["final_run"], out)
        self.assertEqual(outcome["final_check"], {"checked": True})

        # Now verify --max-turns 1 (last-chance final turn) does NOT hold finish!
        sess_last = self.root / "cli_last"
        def last_provider(args, messages, tools):
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "u0a", "type": "function", "function": {
                    "name": "tool_call",
                    "arguments": json.dumps({"name": "layer_retouch", "args": patch_args}),
                }},
                {"id": "u0", "type": "function", "function": {
                    "name": "export_video",
                    "arguments": json.dumps({"edited": "src0000001", "layer_video": layer, "start": 0, "frames": 6}),
                }},
                {"id": "u1", "type": "function", "function": {
                    "name": "finish",
                    "arguments": json.dumps({"report": "last turn", "final_run": out}),
                }},
            ]}}]}

        with patch.object(agent, "complete", last_provider), \
             patch.dict(os.environ, FREEDIRECTOR_HOME=str(fdhome)), \
             patch.object(agent, "RH", str(fdhome)), \
             patch.object(agent, "call_tool_cli", side_effect=fake_tool), \
             patch.object(agent.Session, "final_check", return_value={"checked": True}):
            agent.main([str(sess_last), str(self.brief), "--video", str(self.asset), "--finish-edit",
                        "--max-turns", "1", "--model", "mock", "--base-url", "http://localhost:1122/v1"])

        outcome_last = json.loads((sess_last / "outcome.json").read_text())
        self.assertEqual(outcome_last["ended"], "finish")
        self.assertEqual(outcome_last["final_run"], out)

        # Verify --keep-images 0 does NOT activate review_before_finish.
        sess_noimg = self.root / "cli_noimg"
        with patch.object(agent, "complete", last_provider), \
             patch.dict(os.environ, FREEDIRECTOR_HOME=str(fdhome)), \
             patch.object(agent, "RH", str(fdhome)), \
             patch.object(agent, "call_tool_cli", side_effect=fake_tool), \
             patch.object(agent.Session, "final_check", return_value={"checked": True}):
            agent.main([str(sess_noimg), str(self.brief), "--video", str(self.asset), "--finish-edit",
                        "--max-turns", "3", "--keep-images", "0", "--model", "mock",
                        "--base-url", "http://localhost:1122/v1"])
        records_noimg = [json.loads(line) for line in (sess_noimg / "transcript.jsonl").read_text().splitlines()]
        tools_noimg = [json.loads(r["content"]) for r in records_noimg if r["role"] == "tool"]
        self.assertNotIn("export_review", tools_noimg[1])
        self.assertTrue(tools_noimg[2]["ok"])

        # Verify --dry-run-only does NOT activate review_before_finish.
        sess_dry = self.root / "cli_dry"
        dry_rec = {"dry_run": True, "would": "export_video", "edited": "src0000001"}
        def dry_provider(args, messages, tools):
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "d0", "type": "function", "function": {
                    "name": "export_video",
                    "arguments": json.dumps({"edited": "src0000001", "layer_video": layer, "start": 0, "frames": 6}),
                }},
                {"id": "d1", "type": "function", "function": {
                    "name": "finish",
                    "arguments": json.dumps({"report": "dry run done"}),
                }},
            ]}}]}

        with patch.object(agent, "complete", dry_provider), \
             patch.dict(os.environ, FREEDIRECTOR_HOME=str(fdhome)), \
             patch.object(agent, "RH", str(fdhome)), \
             patch.object(agent, "call_tool_cli", return_value=dry_rec), \
             patch.object(agent.Session, "final_check", return_value=None):
            agent.main([str(sess_dry), str(self.brief), "--video", str(self.asset), "--finish-edit",
                        "--max-turns", "2", "--dry-run-only", "--model", "mock",
                        "--base-url", "http://localhost:1122/v1"])
        records_dry = [json.loads(line) for line in (sess_dry / "transcript.jsonl").read_text().splitlines()]
        tools_dry = [json.loads(r["content"]) for r in records_dry if r["role"] == "tool"]
        self.assertNotIn("export_review", tools_dry[0])
        self.assertTrue(tools_dry[1]["ok"])


if __name__ == "__main__":
    unittest.main()
