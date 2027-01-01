# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Tests for pre-finish visual review on generated Take sessions (--take --finish-edit)."""
import argparse
import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

from freedirector import agent
from freedirector.codecs import viz
from freedirector.harness.rendering import cinema
from freedirector.harness import client
from freedirector.video_agent import Take
from freedirector.video_agent.session import takes


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_mp4(path, frames, *, fps=24):
    """Encode an RGB uint8 (T, H, W, 3) array into a real short H.264 MP4 on CPU."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(frames.shape[1]), int(frames.shape[2])
    with av.open(str(p), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "ultrafast"}
        for arr in frames:
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr, dtype=np.uint8), format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return str(p)


def _make_take_frames(n=8, h=64, w=96, *, mode="source"):
    """Synthetic short generated clip; 'reversal' edits frames 0..n-2 and reverts frame n-1."""
    out = np.zeros((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        out[i, :, :, 0] = 36
        out[i, :, :, 1] = 72 + i * 8
        out[i, :, :, 2] = 116
        out[i, 16:48, 20:76] = (48, 138, 196)
        if mode == "reversal":
            if i < n - 1:
                out[i, 16:48, 20:76] = (232, 62, 48)
        elif mode == "clean_edit":
            out[i, 16:48, 20:76] = (232, 62, 48)
        elif mode == "alt_edit":
            out[i, 16:48, 20:76] = (54, 210, 84)
    return out


def _make_job(jobs_dir, job_id, frames, *, kind="generate", source=None, fps=24, canvas=None, extra_job=None):
    jdir = Path(jobs_dir) / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    vpath = _write_mp4(jdir / "video.mp4", frames, fps=fps)
    job = {"id": job_id, "kind": kind}
    if source is not None:
        job["source"] = source
    if extra_job:
        job.update(extra_job)
    rec = {
        "job": job,
        "canvas": list(canvas) if canvas is not None else [int(frames.shape[2]), int(frames.shape[1]), int(frames.shape[0])],
    }
    (jdir / "record.json").write_text(json.dumps(rec))
    return vpath


def _verified_export_receipt(orig, edited, *, source_job, layer_video, start=0, frames=8, orig_verified=True):
    return {
        "views": {
            "original": {"path": orig, "packets_verified": orig_verified},
            "edited": {
                "path": edited,
                "packets_verified": True,
                "video": {"frames": frames, "packet_hashes_sha256": agent._video_packet_sha256(edited)},
            },
        },
        "edited": source_job,
        "layer_video": layer_video,
        "start": start,
        "frames": frames,
        "finish_args": {"final_run": edited},
    }


def _take_session(sess_dir, take_id, *, finish_edit=True, review_before_finish=True, keep_images=None,
                  dry_run_only=False, code=False, plan_only=False, tools=None, video_arg=None,
                  direct=False, jobs=(), made=()):
    ns = argparse.Namespace(
        session=sess_dir, take=take_id, video=video_arg, reference=[], reference_video=[],
        finish_edit=finish_edit, dry_run_only=dry_run_only, keep_images=keep_images,
        code=code, plan_only=plan_only, tools=tools,
        prompt_file=None, look_prompt_file=None, max_renders=0, max_turns=0,
        hours=None, check_timeout=30, docs=[],
    )
    s = agent.Session(ns)
    Path(sess_dir).mkdir(parents=True, exist_ok=True)
    fn = lambda name, desc, props, req=(): {
        "type": "function",
        "function": {"name": name, "description": desc,
                     "parameters": {"type": "object", "properties": props, "required": list(req)}},
    }
    base_tools = agent.harness_tools() + [
        fn("finish", "finish", {"report": {"type": "string"}, "final_run": {"type": "string"}}, ["report"]),
        fn("view_image", "view", {"path": {"type": "string"}}, ["path"]),
    ]
    if take_id is not None and not (code or plan_only or tools):
        s.video = Take(s, fn, base_tools)
        if direct:
            s.video.direct = True
    s.allowed = {"branch", "repair", "clip", "recanvas", "generate", "job", "export_video",
                 "finish", "view_image", "frames", "tool_call", "edit_recipe"}
    s.review_before_finish = review_before_finish
    s.jobs = list(jobs)
    s.made = set(made)
    return s


class TestGeneratedTakeReview(unittest.TestCase):
    """End-to-end CPU tests for generated Take pre-finish visual review."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.jobs_dir = self.root / "runs" / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._p_rh = patch.object(agent, "RH", str(self.root))
        self._p_jobs = patch.object(client, "JOBS", str(self.jobs_dir))
        self._p_rh.start()
        self._p_jobs.start()

        self.src_frames = _make_take_frames(8, mode="source")
        self.rev_frames = _make_take_frames(8, mode="reversal")
        self.clean_frames = _make_take_frames(8, mode="clean_edit")
        self.alt_frames = _make_take_frames(8, mode="alt_edit")

        self.gen_vid = _make_job(self.jobs_dir, "gen0", self.src_frames, kind="generate")
        self.imp_vid = _make_job(self.jobs_dir, "imp0", self.src_frames, kind="import")
        self.other_vid = _make_job(self.jobs_dir, "other0", self.alt_frames, kind="generate")

    def tearDown(self):
        self._p_jobs.stop()
        self._p_rh.stop()
        self._tmp.cleanup()

    def _finish(self, s, final_run, report="done"):
        args = {"report": report}
        if final_run is not None:
            args["final_run"] = final_run
        return json.loads(s.tool_result("finish", json.dumps(args)))

    def test_direct_render_holds_with_adjacent_last_frame_sheet_and_confirms_without_export_claim(self):
        sess_dir = str(self.root / "sess_direct")
        b1_vid = _make_job(self.jobs_dir, "b1", self.rev_frames, kind="branch", source="gen0")
        s = _take_session(sess_dir, "gen0")
        self.assertEqual(s.video.planner.origin, "generated")
        self.assertTrue(s._review_enabled())

        render_calls = 0

        def fake_tool(name, args, *unused):
            nonlocal render_calls
            if name == "branch":
                render_calls += 1
                return {"job": "b1", "status": "done"}
            raise AssertionError(f"unexpected {name}")

        with patch.object(agent, "call_tool_cli", side_effect=fake_tool):
            br = json.loads(s.tool_result("branch", json.dumps({"source": "gen0", "prompt": "red box"})))
            self.assertEqual(br["job"], "b1")
            self.assertIn("b1", s.jobs)

            # Same-reply duplicate finish inside tool_turn() must both hold and never consume the hold.
            with s.tool_turn():
                h1 = self._finish(s, "b1", "try 1")
                h2 = self._finish(s, "b1", "try 2")

            for hold in (h1, h2):
                self.assertFalse(hold["ok"])
                self.assertTrue(hold["pending_review"])
                self.assertEqual(hold["status"], "review_required")
                self.assertEqual(hold["final_run"], "b1")
                self.assertEqual(hold["finish_args"], {"final_run": "b1"})
                self.assertNotIn("export", hold)
                er = hold["export_review"]
                self.assertEqual(er["review_kind"], "direct_render")
                self.assertEqual(er["canonical_final_run"], "b1")
                self.assertEqual(er["candidate"], os.path.realpath(b1_vid))
                self.assertEqual(er["candidate_sha256"], _sha256_file(b1_vid))
                self.assertEqual(er["sheet_status"], "pending_image_delivery")
                self.assertEqual(er["rows"], ["source", "candidate", "changed"])
                self.assertEqual(er["frame_indices"], takes.review_frames(8))
                self.assertIn(6, er["frame_indices"])
                self.assertIn(7, er["frame_indices"])
                self.assertEqual(er["delivered_frames"], 8)
                self.assertIn("has not been run through export_video", er["guidance"])
                self.assertEqual(er["layer_check"]["status"], "unknown")
                self.assertNotIn("export_video", er["layer_check"]["reason"])
                self.assertTrue(os.path.isfile(er["sheet"]))
                self.assertEqual(er["sheet_sha256"], _sha256_file(er["sheet"]))
                with Image.open(er["sheet"]) as im:
                    self.assertGreater(im.size[0], 0)
                    self.assertGreater(im.size[1], 0)
            self.assertIsNone(s.done)
            self.assertIsNone(s.final_run)
            self.assertEqual(len(s.images), 1)

            # Deliver the queued review sheet on the next turn via image_message() and verify wire image bytes.
            img_msg = s.image_message()
            self.assertTrue(agent.pictured(img_msg))
            self.assertEqual(s.images, [])
            img_parts = [p for p in img_msg["content"] if isinstance(p, dict) and p.get("type") == "image_url"]
            self.assertEqual(len(img_parts), 1)
            self.assertTrue(img_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

            # Confirm finish: canonical job ID preserved, no export invented, no re-render, no extra hold.
            ok = self._finish(s, "b1", "verified visually")
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["final_run"], "b1")
            self.assertEqual(ok["export_review_status"], "reviewed")
            self.assertNotIn("export", ok)
            self.assertEqual(s.final_run, "b1")
            self.assertEqual(render_calls, 1)

    def test_verified_pixel_export_route_with_real_cinema_export(self):
        sess_dir = str(self.root / "sess_pixel")
        layer_path = _write_mp4(Path(sess_dir) / "layer_rev.mp4", self.rev_frames)
        exp_dir = self.root / "runs" / "harness" / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        s = _take_session(sess_dir, "gen0", made=[layer_path])
        self.assertTrue(s._review_enabled())

        export_calls = 0

        def fake_tool(name, args, *unused):
            nonlocal export_calls
            if name == "export_video":
                export_calls += 1
                with patch.object(client, "OUT", str(exp_dir)):
                    return cinema.export_video(
                        args["edited"], layer_video=args["layer_video"],
                        start=args["start"], frames=args["frames"],
                    )
            raise AssertionError(f"unexpected {name}")

        with patch.object(agent, "call_tool_cli", side_effect=fake_tool), \
             patch.object(agent, "layer_owner", return_value="gen0"):
            with s.tool_turn():
                exp = json.loads(s.tool_result("export_video", json.dumps({
                    "edited": "gen0", "layer_video": layer_path, "start": 0, "frames": 8,
                })))
                self.assertIn("export_review", exp)
                er = exp["export_review"]
                self.assertEqual(er["sheet_status"], "pending_image_delivery")
                self.assertEqual(er["rows"], ["original", "exported", "changed"])
                self.assertIn(6, er["frame_indices"])
                self.assertIn(7, er["frame_indices"])
                final_mp4 = exp["finish_args"]["final_run"]
                self.assertEqual(er["candidate_sha256"], _sha256_file(final_mp4))
                self.assertEqual(er["sheet_sha256"], _sha256_file(er["sheet"]))
                self.assertEqual(len(s.images), 1)

                # Same-reply finish (and duplicate finish) MUST hold before image_message().
                h1 = self._finish(s, final_mp4, "same reply 1")
                h2 = self._finish(s, final_mp4, "same reply 2")
                self.assertTrue(h1["pending_review"])
                self.assertTrue(h2["pending_review"])
                self.assertIsNone(s.done)

            # Next turn delivers the bound sheet image -> confirm succeeds with zero extra export.
            self.assertTrue(agent.pictured(s.image_message()))
            ok = self._finish(s, final_mp4, "confirmed after pixel export review")
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["final_run"], final_mp4)
            self.assertEqual(ok["export_review_status"], "reviewed")
            self.assertEqual(export_calls, 1)

    def test_repair_new_candidate_holds_fresh_reselect_earlier_shown_and_no_cross_route_borrowing(self):
        sess_dir = str(self.root / "sess_repair")
        b1_vid = _make_job(self.jobs_dir, "b1", self.rev_frames, kind="branch", source="gen0")
        b2_vid = _make_job(self.jobs_dir, "b2", self.clean_frames, kind="repair", source="b1")
        layer_path = _write_mp4(Path(sess_dir) / "layer_b1.mp4", self.rev_frames)
        orig_clip = _write_mp4(Path(sess_dir) / "exp_orig.mp4", self.src_frames)
        # Deliberately give pixel export the exact same bytes as b1_vid to test zero cross-route borrowing.
        exp_edit = Path(sess_dir) / "exp_edit.mp4"
        exp_edit.write_bytes(Path(b1_vid).read_bytes())

        s = _take_session(sess_dir, "gen0", jobs=["b1", "b2"], made=[layer_path])

        # 1. Review direct render b1.
        h_b1 = self._finish(s, "b1", "check b1")
        self.assertTrue(h_b1["pending_review"])
        self.assertTrue(agent.pictured(s.image_message()))

        # 2. Repair b2 (2-hop lineage b2 -> b1 -> gen0) must hold fresh and compare against gen0.
        h_b2 = self._finish(s, "b2", "check b2")
        self.assertTrue(h_b2["pending_review"])
        self.assertEqual(h_b2["export_review"]["canonical_final_run"], "b2")
        self.assertEqual(h_b2["export_review"]["candidate"], os.path.realpath(b2_vid))
        self.assertEqual(h_b2["export_review"]["sheet_status"], "pending_image_delivery")
        self.assertTrue(agent.pictured(s.image_message()))

        # 3. Verify pixel export on b1 with identical bytes CANNOT borrow b1's direct-render review.
        rec = _verified_export_receipt(orig_clip, str(exp_edit), source_job="b1", layer_video=layer_path, frames=8)
        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(agent, "layer_owner", return_value="b1"):
            exp = json.loads(s.tool_result("export_video", json.dumps({
                "edited": "b1", "layer_video": layer_path, "start": 0, "frames": 8,
            })))
            self.assertEqual(exp["export_review"]["sheet_status"], "pending_image_delivery")
            h_exp = self._finish(s, str(exp_edit), "try borrowing b1")
            self.assertTrue(h_exp["pending_review"])
            self.assertTrue(agent.pictured(s.image_message()))

        # 4. Conversely, a new unreviewed direct render b3 CANNOT borrow the reviewed pixel export!
        _make_job(self.jobs_dir, "b3", self.rev_frames, kind="branch", source="gen0")
        s.jobs.append("b3")
        h_b3 = self._finish(s, "b3", "try borrowing pixel export")
        self.assertTrue(h_b3["pending_review"])
        self.assertEqual(h_b3["export_review"]["review_kind"], "direct_render")

        # 5. Reselect earlier reviewed b1 -> succeeds immediately with zero re-render and zero extra hold!
        ok_b1 = self._finish(s, "b1", "reselect b1")
        self.assertTrue(ok_b1["ok"])
        self.assertEqual(ok_b1["final_run"], "b1")
        self.assertEqual(ok_b1["export_review_status"], "reviewed")

    def test_tampered_missing_and_symlink_swapped_delivery_bytes_rejected(self):
        # 1. Direct render modified BEFORE first finish (after branch pinned digest).
        sess1 = str(self.root / "sess_tamper_pre")
        b_pre = _make_job(self.jobs_dir, "b_pre", self.clean_frames, kind="branch", source="gen0")
        s1 = _take_session(sess1, "gen0")
        with patch.object(agent, "call_tool_cli", return_value={"job": "b_pre", "status": "done"}):
            s1.tool_result("branch", json.dumps({"source": "gen0", "prompt": "p"}))
        _write_mp4(b_pre, self.alt_frames)
        err_pre = self._finish(s1, "b_pre")
        self.assertIn("error", err_pre)
        self.assertIsNone(s1.done)

        # 2. Direct render modified AFTER finish hold + sheet delivery.
        sess2 = str(self.root / "sess_tamper_post")
        b_post = _make_job(self.jobs_dir, "b_post", self.clean_frames, kind="branch", source="gen0")
        s2 = _take_session(sess2, "gen0", jobs=["b_post"])
        self.assertTrue(self._finish(s2, "b_post")["pending_review"])
        self.assertTrue(agent.pictured(s2.image_message()))
        _write_mp4(b_post, self.alt_frames)
        err_post = self._finish(s2, "b_post")
        self.assertIn("error", err_post)
        self.assertIsNone(s2.done)

        # 3. Direct render video deleted on disk.
        sess3 = str(self.root / "sess_missing")
        b_miss = _make_job(self.jobs_dir, "b_miss", self.clean_frames, kind="branch", source="gen0")
        s3 = _take_session(sess3, "gen0", jobs=["b_miss"])
        os.unlink(b_miss)
        err_miss = self._finish(s3, "b_miss")
        self.assertIn("error", err_miss)

        # 4. Direct render video.mp4 swapped for a symlink.
        sess4 = str(self.root / "sess_sym_file")
        b_sym = _make_job(self.jobs_dir, "b_sym", self.clean_frames, kind="branch", source="gen0")
        target = _write_mp4(self.root / "outside_target.mp4", self.clean_frames)
        s4 = _take_session(sess4, "gen0", jobs=["b_sym"])
        os.unlink(b_sym)
        os.symlink(target, b_sym)
        err_sym = self._finish(s4, "b_sym")
        self.assertIn("error", err_sym)
        self.assertIn("symlink", err_sym["error"])

        # 5. Direct render job directory swapped for a symlink.
        sess5 = str(self.root / "sess_sym_dir")
        ext_job = self.root / "ext_job"
        ext_job.mkdir()
        _write_mp4(ext_job / "video.mp4", self.clean_frames)
        (ext_job / "record.json").write_text(json.dumps({"job": {"id": "b_dirsym", "kind": "branch", "source": "gen0"}}))
        os.symlink(str(ext_job), str(self.jobs_dir / "b_dirsym"))
        s5 = _take_session(sess5, "gen0", jobs=["b_dirsym"])
        err_dirsym = self._finish(s5, "b_dirsym")
        self.assertIn("error", err_dirsym)
        self.assertIn("symlink", err_dirsym["error"])

        # 6. Pixel export modified, missing, and symlink-swapped after export_video.
        sess6 = str(self.root / "sess_exp_tamper")
        layer = _write_mp4(Path(sess6) / "layer.mp4", self.clean_frames)
        orig = _write_mp4(Path(sess6) / "orig.mp4", self.src_frames)
        edited = _write_mp4(Path(sess6) / "edited.mp4", self.clean_frames)
        s6 = _take_session(sess6, "gen0", made=[layer])
        rec = _verified_export_receipt(orig, edited, source_job="gen0", layer_video=layer, frames=8)
        with patch.object(agent, "call_tool_cli", return_value=rec), \
             patch.object(agent, "layer_owner", return_value="gen0"):
            s6.tool_result("export_video", json.dumps({"edited": "gen0", "layer_video": layer, "start": 0, "frames": 8}))
        self.assertTrue(agent.pictured(s6.image_message()))

        # 6a. Modified bytes
        _write_mp4(edited, self.alt_frames)
        self.assertIn("error", self._finish(s6, edited))
        # 6b. Symlink-swapped
        os.unlink(edited)
        os.symlink(target, edited)
        self.assertIn("error", self._finish(s6, edited))
        # 6c. Missing file
        os.unlink(edited)
        self.assertIn("error", self._finish(s6, edited))

        # 7. Pixel export returned through a symlink at export_video time.
        sess7 = str(self.root / "sess_exp_sym_initial")
        layer7 = _write_mp4(Path(sess7) / "layer.mp4", self.clean_frames)
        orig7 = _write_mp4(Path(sess7) / "orig.mp4", self.src_frames)
        real7 = _write_mp4(Path(sess7) / "real_out.mp4", self.clean_frames)
        link7 = str(Path(sess7) / "link_out.mp4")
        os.symlink(real7, link7)
        s7 = _take_session(sess7, "gen0", made=[layer7])
        rec7 = _verified_export_receipt(orig7, link7, source_job="gen0", layer_video=layer7, frames=8)
        with patch.object(agent, "call_tool_cli", return_value=rec7), \
             patch.object(agent, "layer_owner", return_value="gen0"):
            out7 = json.loads(s7.tool_result("export_video", json.dumps({
                "edited": "gen0", "layer_video": layer7, "start": 0, "frames": 8,
            })))
            self.assertEqual(out7["export_review"]["sheet_status"], "unavailable")
        self.assertIn("error", self._finish(s7, link7))
        self.assertIn("error", self._finish(s7, real7))

    def test_keep_images_zero_and_forced_final_turns(self):
        # 1. --keep-images 0 disables review completely with zero _file_sha256 work.
        sess_noimg = str(self.root / "sess_noimg")
        _make_job(self.jobs_dir, "b_ni", self.clean_frames, kind="branch", source="gen0")
        s_ni = _take_session(sess_noimg, "gen0", keep_images=0, jobs=["b_ni"])
        self.assertFalse(s_ni._review_enabled())
        with patch.object(agent, "_file_sha256", side_effect=AssertionError("must not hash")):
            ok = self._finish(s_ni, "b_ni")
        self.assertTrue(ok["ok"])
        self.assertIsNone(s_ni._review)

        # 2. Forced final turn via _last_turn=True completes with forced_stop_unreviewed and zero decode/image leak.
        sess_last = str(self.root / "sess_last")
        _make_job(self.jobs_dir, "b_lt", self.clean_frames, kind="branch", source="gen0")
        s_lt = _take_session(sess_last, "gen0", jobs=["b_lt"])
        with patch.object(viz, "read_video", side_effect=AssertionError("must not decode on forced stop")):
            with s_lt.tool_turn(last_turn=True):
                fin = self._finish(s_lt, "b_lt")
        self.assertTrue(fin["ok"])
        self.assertEqual(fin["export_review_status"], "forced_stop_unreviewed")
        self.assertEqual(s_lt.images, [])

        # 3. Forced final turn via allowed == {"finish"}.
        sess_all = str(self.root / "sess_allowed")
        _make_job(self.jobs_dir, "b_al", self.clean_frames, kind="branch", source="gen0")
        s_al = _take_session(sess_all, "gen0", jobs=["b_al"])
        s_al.allowed = {"finish"}
        fin_al = self._finish(s_al, "b_al")
        self.assertTrue(fin_al["ok"])
        self.assertEqual(fin_al["export_review_status"], "forced_stop_unreviewed")

        # 4. Forced final turn via expired deadline.
        sess_dl = str(self.root / "sess_deadline")
        _make_job(self.jobs_dir, "b_dl", self.clean_frames, kind="branch", source="gen0")
        s_dl = _take_session(sess_dl, "gen0", jobs=["b_dl"])
        s_dl.deadline = time.time() - 5
        fin_dl = self._finish(s_dl, "b_dl")
        self.assertTrue(fin_dl["ok"])
        self.assertEqual(fin_dl["export_review_status"], "forced_stop_unreviewed")

    def test_missing_damaged_tampered_sheets_dropped_images_stale_receipts_and_same_reply_unavailable(self):
        # 1. Sheet rendering error -> same-reply duplicate finish both hold, next turn confirms sheet_unavailable.
        sess1 = str(self.root / "sess_unavail")
        _make_job(self.jobs_dir, "b_u1", self.clean_frames, kind="branch", source="gen0")
        s1 = _take_session(sess1, "gen0", jobs=["b_u1"])
        with patch.object(viz, "read_video", side_effect=RuntimeError("codec fail")):
            with s1.tool_turn():
                h1 = self._finish(s1, "b_u1", "u1")
                h2 = self._finish(s1, "b_u1", "u2")
        self.assertTrue(h1["pending_review"])
        self.assertTrue(h2["pending_review"])
        self.assertEqual(h1["export_review"]["sheet_status"], "unavailable")
        self.assertIn("codec fail", h1["export_review"]["sheet_error"])
        self.assertIn("has not been run through export_video", h1["export_review"]["guidance"])
        self.assertEqual(s1._review_state()["shown"], set())
        ok1 = self._finish(s1, "b_u1", "confirm unavailable")
        self.assertTrue(ok1["ok"])
        self.assertEqual(ok1["export_review_status"], "sheet_unavailable")

        # 2. Exception inside tool_turn() clears _in_turn and reply_held cleanly.
        sess_exc = str(self.root / "sess_exc")
        _make_job(self.jobs_dir, "b_exc", self.clean_frames, kind="branch", source="gen0")
        s_exc = _take_session(sess_exc, "gen0", jobs=["b_exc"])
        with patch.object(viz, "read_video", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                with s_exc.tool_turn():
                    self.assertTrue(self._finish(s_exc, "b_exc")["pending_review"])
                    self.assertTrue(bool(s_exc._review_state()["reply_held"]))
                    raise RuntimeError("turn crash")
        self.assertFalse(s_exc._in_turn)
        self.assertEqual(s_exc._review_state()["reply_held"], set())
        self.assertEqual(self._finish(s_exc, "b_exc")["export_review_status"], "sheet_unavailable")

        # 3. Sheet bytes tampered before image_message() -> rejected by image_message AND view_image, NOT shown.
        sess2 = str(self.root / "sess_tamper_sheet")
        _make_job(self.jobs_dir, "b_ts", self.clean_frames, kind="branch", source="gen0")
        s2 = _take_session(sess2, "gen0", jobs=["b_ts"])
        h_ts = self._finish(s2, "b_ts")
        sheet_p = h_ts["export_review"]["sheet"]
        Image.new("RGB", (32, 32), (10, 20, 30)).save(sheet_p, format="JPEG")
        vi_err = json.loads(s2.tool_result("view_image", json.dumps({"path": sheet_p})))
        self.assertIn("error", vi_err)
        s2.image_message()
        self.assertEqual(s2._review_state()["shown"], set())
        ok2 = self._finish(s2, "b_ts")
        self.assertTrue(ok2["ok"])
        self.assertEqual(ok2["export_review_status"], "sheet_unavailable")

        # 4. Sheet corrupted with garbage bytes / replaced by symlink before image_message() -> NOT shown.
        sess3 = str(self.root / "sess_corrupt_sheet")
        _make_job(self.jobs_dir, "b_cs", self.clean_frames, kind="branch", source="gen0")
        s3 = _take_session(sess3, "gen0", jobs=["b_cs"])
        sheet3 = self._finish(s3, "b_cs")["export_review"]["sheet"]
        Path(sheet3).write_bytes(b"not a jpeg at all")
        s3.image_message()
        self.assertEqual(s3._review_state()["shown"], set())
        self.assertEqual(self._finish(s3, "b_cs")["export_review_status"], "sheet_unavailable")

        sess3b = str(self.root / "sess_sym_sheet")
        _make_job(self.jobs_dir, "b_ss", self.clean_frames, kind="branch", source="gen0")
        s3b = _take_session(sess3b, "gen0", jobs=["b_ss"])
        sheet3b = self._finish(s3b, "b_ss")["export_review"]["sheet"]
        decoy_jpg = str(self.root / "decoy.jpg")
        Image.new("RGB", (32, 32), (99, 88, 77)).save(decoy_jpg, format="JPEG")
        os.unlink(sheet3b)
        os.symlink(decoy_jpg, sheet3b)
        s3b.image_message()
        self.assertEqual(s3b._review_state()["shown"], set())
        self.assertEqual(self._finish(s3b, "b_ss")["export_review_status"], "sheet_unavailable")

        # 5. Dropped queued image (s.images cleared before image_message) -> NOT shown, next finish re-queues & holds.
        sess4 = str(self.root / "sess_drop")
        _make_job(self.jobs_dir, "b_dr", self.clean_frames, kind="branch", source="gen0")
        s4 = _take_session(sess4, "gen0", jobs=["b_dr"])
        h_dr1 = self._finish(s4, "b_dr")
        self.assertTrue(h_dr1["pending_review"])
        s4.images.clear()
        s4.image_message()
        self.assertEqual(s4._review_state()["shown"], set())
        h_dr2 = self._finish(s4, "b_dr")
        self.assertTrue(h_dr2["pending_review"])
        self.assertEqual(len(s4.images), 1)
        self.assertTrue(agent.pictured(s4.image_message()))
        self.assertEqual(self._finish(s4, "b_dr")["export_review_status"], "reviewed")

        # 6. Stale / mismatched export_video receipt (args disagree with receipt) -> sheet unavailable, never reviewed.
        sess5 = str(self.root / "sess_stale")
        layer5 = _write_mp4(Path(sess5) / "layer.mp4", self.clean_frames)
        other_layer = _write_mp4(Path(sess5) / "other_layer.mp4", self.alt_frames)
        orig5 = _write_mp4(Path(sess5) / "orig.mp4", self.src_frames)
        edited5 = _write_mp4(Path(sess5) / "edited.mp4", self.clean_frames)
        s5 = _take_session(sess5, "gen0", made=[layer5, other_layer])
        stale_rec = _verified_export_receipt(orig5, edited5, source_job="gen0", layer_video=other_layer, frames=8)
        with patch.object(agent, "call_tool_cli", return_value=stale_rec), \
             patch.object(agent, "layer_owner", return_value="gen0"):
            exp_stale = json.loads(s5.tool_result("export_video", json.dumps({
                "edited": "gen0", "layer_video": layer5, "start": 0, "frames": 8,
            })))
        self.assertEqual(exp_stale["export_review"]["sheet_status"], "unavailable")
        self.assertIn("layer_video", exp_stale["export_review"]["sheet_error"])
        self.assertTrue(self._finish(s5, edited5)["pending_review"])
        self.assertEqual(self._finish(s5, edited5)["export_review_status"], "sheet_unavailable")

    def test_resume_intact_missing_tampered_path_only_and_video_modified(self):
        # Build a real direct-render hold + image delivery transcript.
        sess_dir = str(self.root / "sess_res_src")
        b1_vid = _make_job(self.jobs_dir, "b1", self.clean_frames, kind="branch", source="gen0")
        s0 = _take_session(sess_dir, "gen0", jobs=["b1"])
        hold = self._finish(s0, "b1", "hold before resume")
        sheet_p = hold["export_review"]["sheet"]
        self.assertTrue(os.path.isfile(sheet_p))

        def write_transcript(tpath, hold_payload, *, include_image_turn=True):
            recs = [
                {"role": "assistant", "turn": 0, "content": None,
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "branch", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "branch",
                 "renders": ["b1"], "content": json.dumps({"job": "b1"})},
                {"role": "assistant", "turn": 1, "content": None,
                 "tool_calls": [{"id": "c2", "type": "function",
                                 "function": {"name": "finish", "arguments": json.dumps({"report": "r", "final_run": "b1"})}}]},
                {"role": "tool", "tool_call_id": "c2", "name": "finish",
                 "content": json.dumps(hold_payload)},
            ]
            if include_image_turn:
                recs.append({"role": "user", "images": [sheet_p]})
            Path(tpath).write_text("\n".join(json.dumps(r) for r in recs) + "\n")

        # 1. Intact sheet on disk -> resumed restores shown -> confirms as reviewed.
        t1 = self.root / "t_intact.jsonl"
        write_transcript(t1, hold)
        s1 = _take_session(sess_dir, "gen0")
        agent.resumed(str(t1), [], s1)
        ok1 = self._finish(s1, "b1", "after intact resume")
        self.assertTrue(ok1["ok"])
        self.assertEqual(ok1["export_review_status"], "reviewed")

        # 2. Path-only transcript (no sheet_sha256) -> NOT counted as shown!
        hold_po = json.loads(json.dumps(hold))
        hold_po["export_review"].pop("sheet_sha256", None)
        t_po = self.root / "t_path_only.jsonl"
        write_transcript(t_po, hold_po)
        s_po = _take_session(sess_dir, "gen0")
        agent.resumed(str(t_po), [], s_po)
        self.assertEqual(s_po._review_state()["shown"], set())
        self.assertEqual(self._finish(s_po, "b1")["export_review_status"], "sheet_unavailable")

        # 3. Sheet tampered before resume -> NOT counted as shown -> sheet_unavailable.
        orig_sheet_bytes = Path(sheet_p).read_bytes()
        Image.new("RGB", (32, 32), (1, 2, 3)).save(sheet_p, format="JPEG")
        s_tam = _take_session(sess_dir, "gen0")
        agent.resumed(str(t1), [], s_tam)
        self.assertEqual(s_tam._review_state()["shown"], set())
        self.assertEqual(self._finish(s_tam, "b1")["export_review_status"], "sheet_unavailable")

        # 4. Sheet missing on disk before resume -> holds once honestly (unavailable), then confirms sheet_unavailable.
        os.unlink(sheet_p)
        s_miss = _take_session(sess_dir, "gen0")
        agent.resumed(str(t1), [], s_miss)
        self.assertEqual(s_miss._review_state()["shown"], set())
        h_miss = self._finish(s_miss, "b1")
        self.assertTrue(h_miss["pending_review"])
        self.assertEqual(h_miss["export_review"]["sheet_status"], "unavailable")
        self.assertNotIn("frame_indices", h_miss["export_review"])
        self.assertEqual(self._finish(s_miss, "b1")["export_review_status"], "sheet_unavailable")

        # 5. Video bytes modified on disk before resume -> finish MUST reject with error!
        Path(sheet_p).write_bytes(orig_sheet_bytes)
        _write_mp4(b1_vid, self.alt_frames)
        s_vmod = _take_session(sess_dir, "gen0")
        agent.resumed(str(t1), [], s_vmod)
        err_vmod = self._finish(s_vmod, "b1")
        self.assertIn("error", err_vmod)
        self.assertIsNone(s_vmod.done)

        # 6. Pixel export resume: intact restores shown, modified export bytes rejected.
        pe_dir = str(self.root / "sess_res_pixel")
        layer_pe = _write_mp4(Path(pe_dir) / "layer.mp4", self.clean_frames)
        orig_pe = _write_mp4(Path(pe_dir) / "orig.mp4", self.src_frames)
        edit_pe = _write_mp4(Path(pe_dir) / "edited.mp4", self.clean_frames)
        s_pe0 = _take_session(pe_dir, "gen0", made=[layer_pe])
        rec_pe = _verified_export_receipt(orig_pe, edit_pe, source_job="gen0", layer_video=layer_pe, frames=8)
        with patch.object(agent, "call_tool_cli", return_value=rec_pe), \
             patch.object(agent, "layer_owner", return_value="gen0"):
            exp_pe = json.loads(s_pe0.tool_result("export_video", json.dumps({
                "edited": "gen0", "layer_video": layer_pe, "start": 0, "frames": 8,
            })))
        pe_sheet = exp_pe["export_review"]["sheet"]
        t_pe = self.root / "t_pixel.jsonl"
        t_pe.write_text("\n".join(json.dumps(r) for r in [
            {"role": "assistant", "turn": 0, "content": None,
             "tool_calls": [{"id": "p1", "type": "function",
                             "function": {"name": "tool_call", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "p1", "name": "tool_call",
             "made": [edit_pe], "content": json.dumps(exp_pe)},
            {"role": "user", "images": [pe_sheet]},
        ]) + "\n")
        s_pe1 = _take_session(pe_dir, "gen0")
        agent.resumed(str(t_pe), [], s_pe1)
        ok_pe = self._finish(s_pe1, edit_pe)
        self.assertTrue(ok_pe["ok"])
        self.assertEqual(ok_pe["export_review_status"], "reviewed")
        _write_mp4(edit_pe, self.alt_frames)
        s_pe2 = _take_session(pe_dir, "gen0")
        agent.resumed(str(t_pe), [], s_pe2)
        self.assertIn("error", self._finish(s_pe2, edit_pe))

    def test_wrong_references_and_mismatched_timelines_rejected_as_unavailable(self):
        # Direct render wrong references / mismatched timelines:
        cases = [
            ("b_clip", self.clean_frames[:4], dict(kind="clip", source="gen0")),
            ("b_recanvas", _make_take_frames(8, h=80, w=96, mode="clean_edit"), dict(kind="recanvas", source="gen0")),
            ("b_gen", self.clean_frames, dict(kind="generate", source=None)),
            ("b_other", self.clean_frames, dict(kind="branch", source="other0")),
            ("b_len", self.clean_frames[:6], dict(kind="branch", source="gen0", canvas=[96, 64, 8])),
            ("b_dim", _make_take_frames(8, h=80, w=96, mode="clean_edit"), dict(kind="branch", source="gen0", canvas=[96, 64, 8])),
            ("b_fps", self.clean_frames, dict(kind="branch", source="gen0", fps=12)),
            ("b_canvas", self.clean_frames, dict(kind="branch", source="gen0", canvas=[96, 64, 12])),
        ]
        for jid, frames, kw in cases:
            with self.subTest(case=jid):
                _make_job(self.jobs_dir, jid, frames, **kw)
                s = _take_session(str(self.root / f"sess_{jid}"), "gen0", jobs=[jid])
                hold = self._finish(s, jid)
                self.assertTrue(hold["pending_review"])
                self.assertEqual(hold["export_review"]["sheet_status"], "unavailable")
                self.assertIsNone(hold["export_review"]["sheet"])
                self.assertNotIn("frame_indices", hold["export_review"])
                self.assertEqual(s.images, [])
                self.assertEqual(self._finish(s, jid)["export_review_status"], "sheet_unavailable")

        # Symlinked record.json on candidate -> unavailable.
        _make_job(self.jobs_dir, "b_symrec", self.clean_frames, kind="branch", source="gen0")
        rec_real = self.root / "ext_rec.json"
        rec_real.write_text(json.dumps({"job": {"id": "b_symrec", "kind": "branch", "source": "gen0"}}))
        os.unlink(self.jobs_dir / "b_symrec" / "record.json")
        os.symlink(str(rec_real), str(self.jobs_dir / "b_symrec" / "record.json"))
        s_sr = _take_session(str(self.root / "sess_symrec"), "gen0", jobs=["b_symrec"])
        h_sr = self._finish(s_sr, "b_symrec")
        self.assertEqual(h_sr["export_review"]["sheet_status"], "unavailable")

        # Symlinked source take video -> unavailable (never compares through symlink).
        _make_job(self.jobs_dir, "gen_sym", self.src_frames, kind="generate")
        ext_src = _write_mp4(self.root / "ext_src.mp4", self.src_frames)
        os.unlink(self.jobs_dir / "gen_sym" / "video.mp4")
        os.symlink(ext_src, str(self.jobs_dir / "gen_sym" / "video.mp4"))
        _make_job(self.jobs_dir, "b_from_sym", self.clean_frames, kind="branch", source="gen_sym")
        s_gs = _take_session(str(self.root / "sess_gen_sym"), "gen_sym", jobs=["b_from_sym"])
        h_gs = self._finish(s_gs, "b_from_sym")
        self.assertEqual(h_gs["export_review"]["sheet_status"], "unavailable")

        # Pixel export wrong references / mismatched timelines:
        runs_layers = self.root / "runs" / "layers"
        layer = _write_mp4(runs_layers / "layer.mp4", self.clean_frames)
        orig_ok = _write_mp4(runs_layers / "orig_ok.mp4", self.src_frames)
        orig_short = _write_mp4(runs_layers / "orig_short.mp4", self.src_frames[:5])
        orig_dim = _write_mp4(runs_layers / "orig_dim.mp4", _make_take_frames(8, h=80, w=96, mode="source"))
        orig_fps = _write_mp4(runs_layers / "orig_fps.mp4", self.src_frames, fps=12)
        orig_sym = str(runs_layers / "orig_sym.mp4")
        os.symlink(orig_ok, orig_sym)

        pe_cases = [
            ("self_ref", lambda ed: _verified_export_receipt(ed, ed, source_job="gen0", layer_video=layer, frames=8), "gen0"),
            ("unrelated_job", lambda ed: _verified_export_receipt(orig_ok, ed, source_job="other0", layer_video=layer, frames=8), "other0"),
            ("wrong_job_orig", lambda ed: _verified_export_receipt(self.other_vid, ed, source_job="gen0", layer_video=layer, frames=8), "gen0"),
            ("sym_orig", lambda ed: _verified_export_receipt(orig_sym, ed, source_job="gen0", layer_video=layer, frames=8), "gen0"),
            ("orig_unverified", lambda ed: _verified_export_receipt(orig_ok, ed, source_job="gen0", layer_video=layer, frames=8, orig_verified=False), "gen0"),
            ("short_orig", lambda ed: _verified_export_receipt(orig_short, ed, source_job="gen0", layer_video=layer, frames=8), "gen0"),
            ("dim_orig", lambda ed: _verified_export_receipt(orig_dim, ed, source_job="gen0", layer_video=layer, frames=8), "gen0"),
            ("fps_orig", lambda ed: _verified_export_receipt(orig_fps, ed, source_job="gen0", layer_video=layer, frames=8), "gen0"),
        ]
        for label, mk_rec, req_job in pe_cases:
            with self.subTest(pixel_export_case=label):
                sdir = str(self.root / f"sess_pe_{label}")
                ed = _write_mp4(Path(sdir) / "edited.mp4", self.clean_frames)
                s_pe = _take_session(sdir, "gen0", made=[layer])
                rec = mk_rec(ed)
                with patch.object(agent, "call_tool_cli", return_value=rec), \
                     patch.object(agent, "layer_owner", return_value=req_job):
                    out = json.loads(s_pe.tool_result("export_video", json.dumps({
                        "edited": req_job, "layer_video": layer, "start": 0, "frames": 8,
                    })))
                self.assertEqual(out["export_review"]["sheet_status"], "unavailable")
                self.assertIsNone(out["export_review"]["sheet"])
                self.assertEqual(s_pe.images, [])

    def test_legacy_opt_out_imported_unknown_and_non_edit_controls(self):
        b1_vid = _make_job(self.jobs_dir, "b1", self.clean_frames, kind="branch", source="gen0")

        # 1. Default Session.review_before_finish is False -> zero hashing, no _review state.
        s_def = _take_session(str(self.root / "s_def"), "gen0", review_before_finish=False, jobs=["b1"])
        self.assertFalse(s_def._review_enabled())
        with patch.object(agent, "_file_sha256", side_effect=AssertionError("must not hash")):
            ok = self._finish(s_def, "b1")
        self.assertTrue(ok["ok"])
        self.assertIsNone(s_def._review)

        # 2. Imported Take (even with finish_edit=True & review_before_finish=True) -> disabled!
        s_imp = _take_session(str(self.root / "s_imp"), "imp0", finish_edit=True, review_before_finish=True, jobs=["b1"])
        self.assertEqual(s_imp.video.planner.origin, "imported")
        self.assertFalse(s_imp._review_enabled())
        self.assertTrue(self._finish(s_imp, "b1")["ok"])
        self.assertIsNone(s_imp._review)

        # 3. Unknown-origin Take (broken ancestor) -> disabled!
        _make_job(self.jobs_dir, "broken0", self.src_frames, kind="branch", source="missing_parent")
        s_unk = _take_session(str(self.root / "s_unk"), "broken0", finish_edit=True, review_before_finish=True, jobs=["b1"])
        self.assertEqual(s_unk.video.planner.origin, "unknown")
        self.assertFalse(s_unk._review_enabled())

        # 4. Generated Take without --finish-edit -> disabled!
        s_nofe = _take_session(str(self.root / "s_nofe"), "gen0", finish_edit=False, review_before_finish=True, jobs=["b1"])
        self.assertFalse(s_nofe._review_enabled())

        # 5. Generated Take with --dry-run-only / --code / --plan-only / --tools / direct / plain brief -> disabled!
        for label, kw in [
            ("dry", dict(dry_run_only=True)),
            ("code", dict(code=True)),
            ("plan", dict(plan_only=True)),
            ("tools", dict(tools="frames")),
            ("direct", dict(direct=True)),
        ]:
            s_off = _take_session(str(self.root / f"s_{label}"), "gen0", review_before_finish=True, **kw)
            self.assertFalse(s_off._review_enabled(), msg=label)
        s_plain = _take_session(str(self.root / "s_plain"), None, review_before_finish=True)
        self.assertFalse(s_plain._review_enabled())

        # 6. Non-edit finish (no final_run) succeeds immediately without holding.
        s_ne = _take_session(str(self.root / "s_ne"), "gen0", review_before_finish=True, jobs=["b1"])
        ok_ne = self._finish(s_ne, None, "analysis only")
        self.assertTrue(ok_ne["ok"])
        self.assertNotIn("export_review_status", ok_ne)

        # 7. Untouched source take and raw file path to jobs/<id>/video.mp4 are rejected.
        s_rej = _take_session(str(self.root / "s_rej"), "gen0", review_before_finish=True, jobs=["b1"])
        self.assertIn("error", self._finish(s_rej, "gen0"))
        self.assertIn("error", self._finish(s_rej, b1_vid))

        # 8. Open plan steps still block finish before review hold.
        s_plan = _take_session(str(self.root / "s_open_plan"), "gen0", review_before_finish=True, jobs=["b1"])
        s_plan.plan = [{"step": "s1", "status": "open"}]
        err_plan = self._finish(s_plan, "b1")
        self.assertIn("error", err_plan)
        self.assertEqual(s_plan.images, [])

    def test_cli_main_enables_generated_take_review_and_respects_flags(self):
        brief = self.root / "brief.txt"
        brief.write_text("Turn the center box red cleanly across all frames.")
        _make_job(self.jobs_dir, "b_cli", self.rev_frames, kind="branch", source="gen0")

        def run_cli(label, extra_argv, turns, fake_tool):
            sess_dir = self.root / f"cli_{label}"
            it = iter(turns)
            seen_messages = []

            def provider(args, messages, tools):
                seen_messages.append(list(messages))
                return next(it)

            with patch.object(agent, "complete", side_effect=provider), \
                 patch.object(agent, "call_tool_cli", side_effect=fake_tool), \
                 patch.object(agent.Session, "final_check", return_value={"checked": True}):
                agent.main([
                    str(sess_dir), str(brief), "--model", "mock",
                    "--base-url", "http://localhost:1122/v1", *extra_argv,
                ])
            recs = [json.loads(line) for line in (sess_dir / "transcript.jsonl").read_text().splitlines() if line.strip()]
            tool_res = [json.loads(r["content"]) for r in recs if r.get("role") == "tool"]
            img_turns = [r for r in recs if r.get("role") == "user" and "images" in r]
            return tool_res, img_turns, seen_messages

        def mk_reply(calls):
            return {"choices": [{"message": {
                "role": "assistant",
                "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                    for cid, name, args in calls
                ],
            }}]}

        def fake_tool_branch(name, args, *unused):
            if name == "branch":
                return {"job": "b_cli", "status": "done"}
            raise AssertionError(f"unexpected {name}")

        done_plan = {"steps": [{"step": "render red box with branch", "status": "done", "result": "b_cli"}]}

        # 1. --take gen0 --finish-edit: branch + duplicate finish in same reply both hold, sheet delivered, then confirmed.
        tools1, imgs1, seen1 = run_cli(
            "enabled",
            ["--take", "gen0", "--finish-edit", "--max-turns", "4"],
            [
                mk_reply([
                    ("c0", "plan", done_plan),
                    ("c1", "tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "red"}, "dry_run": False}),
                    ("c2", "finish", {"report": "first", "final_run": "b_cli"}),
                    ("c3", "finish", {"report": "second", "final_run": "b_cli"}),
                ]),
                mk_reply([
                    ("c4", "finish", {"report": "confirmed", "final_run": "b_cli"}),
                ]),
            ],
            fake_tool_branch,
        )
        self.assertTrue(tools1[2]["pending_review"])
        self.assertTrue(tools1[3]["pending_review"])
        self.assertEqual(tools1[2]["export_review"]["review_kind"], "direct_render")
        self.assertEqual(len(imgs1), 1)
        self.assertTrue(agent.pictured(seen1[1][-1]))
        self.assertTrue(tools1[4]["ok"])
        self.assertEqual(tools1[4]["final_run"], "b_cli")
        self.assertEqual(tools1[4]["export_review_status"], "reviewed")
        self.assertNotIn("export", tools1[4])

        # 2. --take gen0 --finish-edit --keep-images 0: review disabled, finishes on turn 1.
        tools2, imgs2, _ = run_cli(
            "noimg",
            ["--take", "gen0", "--finish-edit", "--keep-images", "0", "--max-turns", "3"],
            [mk_reply([
                ("c0", "plan", done_plan),
                ("c1", "tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "red"}, "dry_run": False}),
                ("c2", "finish", {"report": "done", "final_run": "b_cli"}),
            ])],
            fake_tool_branch,
        )
        self.assertTrue(tools2[2]["ok"])
        self.assertNotIn("export_review_status", tools2[2])
        self.assertEqual(imgs2, [])

        # 3. --take gen0 WITHOUT --finish-edit: review disabled, finishes on turn 1.
        tools3, _, _ = run_cli(
            "nofinishedit",
            ["--take", "gen0", "--max-turns", "3"],
            [mk_reply([
                ("c0", "plan", done_plan),
                ("c1", "tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "red"}, "dry_run": False}),
                ("c2", "finish", {"report": "done", "final_run": "b_cli"}),
            ])],
            fake_tool_branch,
        )
        self.assertTrue(tools3[2]["ok"])
        self.assertNotIn("export_review_status", tools3[2])

        # 4. --take imp0 --finish-edit (imported Take): review disabled, finishes on turn 1.
        tools4, _, _ = run_cli(
            "imported",
            ["--take", "imp0", "--finish-edit", "--max-turns", "3"],
            [mk_reply([
                ("c0", "plan", done_plan),
                ("c1", "tool_call", {"name": "branch", "args": {"source": "imp0", "prompt": "red"}, "dry_run": False}),
                ("c2", "finish", {"report": "done", "final_run": "b_cli"}),
            ])],
            fake_tool_branch,
        )
        self.assertTrue(tools4[2]["ok"])
        self.assertNotIn("export_review_status", tools4[2])

        # 5. --take gen0 --finish-edit --max-turns 1: forced final turn finishes with forced_stop_unreviewed.
        tools5, imgs5, _ = run_cli(
            "maxturns1",
            ["--take", "gen0", "--finish-edit", "--max-turns", "1"],
            [mk_reply([
                ("c0", "plan", done_plan),
                ("c1", "tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "red"}, "dry_run": False}),
                ("c2", "finish", {"report": "last turn", "final_run": "b_cli"}),
            ])],
            fake_tool_branch,
        )
        self.assertTrue(tools5[2]["ok"])
        self.assertEqual(tools5[2]["export_review_status"], "forced_stop_unreviewed")
        self.assertEqual(imgs5, [])

        # 6. --take gen0 --finish-edit pixel export route via CLI loop: holds same-reply, delivers sheet, confirms.
        runs_px = self.root / "runs" / "px_cli"
        px_layer = _write_mp4(runs_px / "layer.mp4", self.rev_frames)
        px_orig = _write_mp4(runs_px / "orig.mp4", self.src_frames)
        px_edit = _write_mp4(runs_px / "edited.mp4", self.rev_frames)
        px_rec = _verified_export_receipt(px_orig, px_edit, source_job="gen0", layer_video=px_layer, frames=8)
        px_calls = {"n": 0}

        def fake_tool_px(name, args, program_path, *unused):
            if name == "layer_retouch":
                res = {"draft": px_layer, "source": "gen0"}
                Path(program_path).parent.mkdir(parents=True, exist_ok=True)
                Path(program_path).write_text(json.dumps({"program": [
                    {"tool": "layer_retouch", "arguments": dict(args), "result": res},
                ]}))
                return res
            if name == "export_video":
                px_calls["n"] += 1
                return px_rec
            raise AssertionError(f"unexpected {name}")

        patch_args = {
            "source": "gen0", "draft": px_orig, "out": px_layer,
            "patches": [{"frame": 2, "keys": [[0, 4, 4, 40, 4, 40, 40], [4, 4, 4, 40, 4, 40, 40]]}],
        }
        tools6, imgs6, seen6 = run_cli(
            "pixel_enabled",
            ["--take", "gen0", "--finish-edit", "--max-turns", "4"],
            [
                mk_reply([
                    ("p0", "plan", done_plan),
                    ("p1", "tool_call", {"name": "layer_retouch", "args": patch_args, "dry_run": False}),
                    ("p2", "tool_call", {"name": "export_video",
                                         "args": {"edited": "gen0", "layer_video": px_layer, "start": 0, "frames": 8},
                                         "dry_run": False}),
                    ("p3", "finish", {"report": "premature", "final_run": px_edit}),
                ]),
                mk_reply([
                    ("p4", "finish", {"report": "confirmed pixel", "final_run": px_edit}),
                ]),
            ],
            fake_tool_px,
        )
        self.assertIn("export_review", tools6[2])
        self.assertTrue(tools6[3]["pending_review"])
        self.assertEqual(len(imgs6), 1)
        self.assertTrue(agent.pictured(seen6[1][-1]))
        self.assertTrue(tools6[4]["ok"])
        self.assertEqual(tools6[4]["final_run"], px_edit)
        self.assertEqual(tools6[4]["export_review_status"], "reviewed")
        self.assertEqual(px_calls["n"], 1)


if __name__ == "__main__":
    unittest.main()
