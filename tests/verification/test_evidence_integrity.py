# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Regression tests for evidence integrity:
- check_story missing-frame detection on both rows in strip mode (including second batch)
- locate drawing overlays on the exact presentation PNG queried (including alternate FPS)
- read_attention actual latent frame group times and finite / non-zero-denominator guards

    python -m unittest tests.verification.test_evidence_integrity
"""
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import av
import numpy as np
from PIL import Image
import torch

from freedirector import agent, prompts
from freedirector.runtime import servers
from freedirector import video_agent
from freedirector.codecs import views
from freedirector import worker
from freedirector.harness import ToolError, call, client, registry, tools
from freedirector.video_agent.session import source as video_source


def _session(folder, video):
    Path(folder).mkdir(parents=True, exist_ok=True)
    s = agent.Session(types.SimpleNamespace(
        session=str(folder),
        video=str(video),
        docs=[],
        reference=[],
        reference_video=[],
        keep_images=0,
        prompt_file=None,
        look_prompt_file=None,
        max_renders=0,
        finish_edit=True,
        dry_run_only=False,
    ))
    offer = agent.offered(agent.harness_tools() + agent.own_tools([]), True)
    info = dict(width=128, height=64, frames=24, fps=24, survey=[dict(shot=1, first=0, end=24, keys=[0, 23])])
    with mock.patch.object(video_source, "stage", return_value=(Path(video), info)):
        s.video = video_agent.Video(s, agent.fn, offer)
    s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in s.video.tools}
    return s


def _make_video(path, count, rate=24, width=128, height=64, color_fn=None):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv444p"
        stream.options = {"crf": "0"}
        for i in range(count):
            rgb = color_fn(i) if color_fn else (min(255, i * 10), max(0, 255 - i * 10), 80)
            frame = np.full((height, width, 3), rgb, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


class CheckStoryStripMode(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for attr, sub in (("OUT", "out"), ("JOBS", "jobs"), ("QUEUE", "queue")):
            patch = mock.patch.object(client, attr, str(self.root / sub))
            patch.start()
            self.addCleanup(patch.stop)

        def in_process_tool(name, args, program, dry, folder, timeout=7200):
            try:
                return call(name, args, dry_run=dry)
            except ToolError as error:
                return registry.error_payload(error)

        tool_patch = mock.patch.object(agent, "call_tool_cli", side_effect=in_process_tool)
        tool_patch.start()
        self.addCleanup(tool_patch.stop)

    def _register_job(self, job_id, count, canvas_frames=24):
        folder = Path(client.JOBS) / job_id
        folder.mkdir(parents=True, exist_ok=True)
        vid = _make_video(folder / "video.mp4", count)
        (folder / "record.json").write_text(json.dumps({
            "id": job_id,
            "canvas": [128, 64, canvas_frames],
            "video": vid,
            "job": {"kind": "import"},
        }))
        return vid

    def test_strip_mode_detects_missing_frames_on_either_row_and_second_batch(self):
        full_ref = self._register_job("ref_ok", 24, canvas_frames=24)
        self._register_job("vid_ok", 24, canvas_frames=24)
        self._register_job("ref_short", 21, canvas_frames=24)
        short_vid = self._register_job("vid_short", 21, canvas_frames=24)

        session = _session(self.root / "ws", full_ref)
        # Positive control: two batches in strip mode with intact 24-frame videos.
        ok = session.run_tool("tool_call", {
            "recipe": "check_story",
            "args": {"ref": "ref_ok", "video": "vid_ok", "at": [0, 1, 2, 3, 4, 5, 21], "layout": "strip"},
        })
        self.assertNotIn("error", ok)
        self.assertEqual(len(ok["sheets"]), 2)
        self.assertEqual(ok["sheets"][1]["frames"], [21])

        # Negative controls: shortened video or shortened ref on batch 1 or batch 2 in strip mode.
        for ref_id, vid_id, at in [
            ("ref_ok", "vid_short", [0, 21]),
            ("ref_short", "vid_ok", [0, 21]),
            ("ref_ok", "vid_short", [0, 1, 2, 3, 4, 5, 21]),
            ("ref_short", "vid_ok", [0, 1, 2, 3, 4, 5, 21]),
        ]:
            with self.subTest(ref=ref_id, video=vid_id, at=at):
                with self.assertRaisesRegex(ToolError, "Decoded frames differ"):
                    session.run_tool("tool_call", {
                        "recipe": "check_story",
                        "args": {"ref": ref_id, "video": vid_id, "at": at, "layout": "strip"},
                    })

        # Compact mode continues to detect missing frames.
        with self.assertRaisesRegex(ToolError, "Decoded frames differ"):
            session.run_tool("tool_call", {
                "recipe": "check_story",
                "args": {"ref": "ref_ok", "video": "vid_short", "at": [0, 21], "layout": "compact"},
            })

        # Raw frames tool preserves last-image hold in strip mode and exposes actual indices.
        raw = call("frames", {"video": short_vid, "times": [0.0, 2.0], "layout": "strip"})
        self.assertEqual(raw["frames"], {"video": [0, 20]})
        self.assertEqual(raw["times"], [0.0, 2.0])
        self.assertTrue(Path(raw["sheet"]).is_file())


class LocateSamePng(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patch = mock.patch.object(client, "OUT", str(self.root / "out"))
        patch.start()
        self.addCleanup(patch.stop)

    def _run_locate_at(self, rate, count, t, expected_frame_idx):
        # Distinct solid color per source frame so frame mismatch is immediately observable.
        path = _make_video(
            self.root / f"clip_{rate}hz.mp4", count, rate=rate, width=160, height=96,
            color_fn=lambda i: (15 + 22 * i, 240 - 20 * i, 40 + 12 * i),
        )
        queried, judged = [], []

        def fake_ask(paths, q, **kw):
            queried.extend(paths)
            return {"text": '{"bbox_2d": [560, 200, 960, 800]}'}

        def fake_judge(paths, q, **kw):
            judged.extend(paths)
            return {"p_yes": 0.95}

        with mock.patch.object(servers, "encoders", return_value=[{}]), \
                mock.patch.object(prompts, "ask", side_effect=fake_ask), \
                mock.patch.object(prompts, "judge", side_effect=fake_judge):
            result = call("locate", {
                "video": path, "words": "the right side", "box": [0.1, 0.2, 0.25, 0.5], "t": t,
            })

        self.assertTrue(result["verified"])
        self.assertEqual(len(queried), 1)
        self.assertTrue(len(judged) >= 1)
        with Image.open(queried[0]) as q_im, Image.open(judged[0]) as j_im:
            q_arr = np.asarray(q_im.convert("RGB"))
            j_arr = np.asarray(j_im.convert("RGB"))
        self.assertEqual(q_arr.shape, j_arr.shape)
        # Corner pixels far outside the drawn moved box must match the queried PNG exactly.
        np.testing.assert_array_equal(j_arr[:8, :8], q_arr[:8, :8])
        expected_rgb = np.array([15 + 22 * expected_frame_idx, 240 - 20 * expected_frame_idx,
                                 40 + 12 * expected_frame_idx])
        self.assertLess(np.abs(q_arr[4, 4].astype(int) - expected_rgb).max(), 3)
        self.assertLess(np.abs(j_arr[4, 4].astype(int) - expected_rgb).max(), 3)

    def test_alternate_fps_draws_overlay_on_queried_presentation_frame(self):
        # At 12 Hz, t=0.25s is presentation frame 3 (not raw array index round(0.25*24)=6).
        self._run_locate_at(rate=12, count=10, t=0.25, expected_frame_idx=3)

    def test_standard_24hz_draws_overlay_on_queried_frame(self):
        self._run_locate_at(rate=24, count=10, t=0.25, expected_frame_idx=6)


class ReadAttentionIntegrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for target, attr, sub in (
            (client, "OUT", "out"),
            (client, "JOBS", "jobs"),
            (client, "QUEUE", "queue"),
            (worker, "JOBS", "jobs"),
        ):
            patch = mock.patch.object(target, attr, str(self.root / sub))
            patch.start()
            self.addCleanup(patch.stop)

    def _write_job(self, job_id, maps_tensor, steps=(1, 4), canvas=(256, 256, 22)):
        folder = Path(client.JOBS) / job_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "record.json").write_text(json.dumps({
            "id": job_id,
            "canvas": list(canvas),
            "job": {"kind": "edit", "record": [{"name": "alpha", "phrase": "ink", "layers": [1, 3]}]},
        }))
        torch.save({
            "maps": {"alpha": maps_tensor},
            "map_steps": {"alpha": list(steps)},
        }, folder / "traj.pt")
        return job_id

    def test_latent_times_match_actual_groups_and_legitimate_empty_slice_succeeds(self):
        # 22 frames -> 7 latent frames; latent grid 8x8 for 256x256 canvas (stride 32).
        m = torch.zeros((2, 7, 8, 8), dtype=torch.float32)
        m[0, :, 1, 2] = 2.0        # top half
        m[1, :, 6, 5] = 4.0        # bottom half
        self._write_job("ok_job", m)
        out = call("read_attention", {
            "job": "ok_job", "name": "alpha", "inside": {"box": [0, 0, 1, 0.5]},
        })
        expected_times = tools._latent_times(7, 22)
        self.assertEqual([fr["t"] for fr in out["frames"]], expected_times)
        self.assertNotEqual(out["frames"][-1]["t"], round(22 / 24, 2))
        self.assertEqual([row["inside"] for row in out["per_step"]], [1.0, 0.0])
        json.dumps(out, allow_nan=False)

        # Legitimate empty slice: latent frame 0 is all zero while frames 1..6 carry mass.
        m_empty_slice = m.clone()
        m_empty_slice[:, 0].zero_()
        self._write_job("empty_slice_job", m_empty_slice)
        out_slice = call("read_attention", {
            "job": "empty_slice_job", "name": "alpha", "inside": {"box": [0, 0, 1, 0.5]},
        })
        self.assertEqual([fr["t"] for fr in out_slice["frames"]], expected_times)
        self.assertEqual([row["inside"] for row in out_slice["per_step"]], [1.0, 0.0])
        json.dumps(out_slice, allow_nan=False)

    def test_corrupted_nonfinite_and_zero_denominator_refused_before_output(self):
        base = torch.zeros((2, 7, 8, 8), dtype=torch.float32)
        base[0, :, 1, 2] = 2.0
        base[1, :, 6, 5] = 4.0

        # NaN and +/-inf must be refused before any video output is rendered.
        for label, bad_val in [("nan", float("nan")), ("posinf", float("inf")), ("neginf", float("-inf"))]:
            corrupt = base.clone()
            corrupt[1, 0, 0, 0] = bad_val
            jid = self._write_job(f"bad_{label}", corrupt)
            with mock.patch.object(views, "attention_video") as render_vid:
                with self.assertRaisesRegex(ToolError, "non-finite"):
                    call("read_attention", {"job": jid, "name": "alpha", "inside": {"box": [0, 0, 1, 1]}, "video": True})
                render_vid.assert_not_called()

        # All-zero step with `inside` has zero denominator -> must be refused before output.
        zero_step = base.clone()
        zero_step[0].zero_()
        jid_zero = self._write_job("zero_step", zero_step)
        with mock.patch.object(views, "attention_video") as render_vid:
            with self.assertRaisesRegex(ToolError, "no finite positive attention mass"):
                call("read_attention", {"job": jid_zero, "name": "alpha", "inside": {"box": [0, 0, 1, 1]}, "video": True})
            render_vid.assert_not_called()

        # Without `inside`, there is no zero-denominator inside ratio; result stays finite JSON.
        out_no_inside = call("read_attention", {"job": jid_zero, "name": "alpha"})
        json.dumps(out_no_inside, allow_nan=False)

    def test_inside_attention_map_checks_consumed_only_and_preserves_tensor_ratio_precision(self):
        # 39 frames -> 12 latent slices; 256x128 canvas -> 4x8 token grid (stride 32).
        primary = torch.zeros((2, 12, 4, 8), dtype=torch.float32)
        primary[0, :10] = 1.0          # 10 * 32 = 320 active cells on step 1
        primary[1, :, 0, 0] = 1.0
        aux_valid = torch.zeros((2, 12, 4, 8), dtype=torch.float32)
        aux_valid[0, 0, 0, :3] = 2.0   # 6 smoothed cells selected -> 6 / 320 = 3 / 160 -> 0.0188 in float32 tensor div
        aux_valid[1, 0, 0, :3] = 2.0
        unrelated = torch.full((2, 12, 4, 8), float("nan"), dtype=torch.float32)

        def write_multi(job_id, aux_tensor, *, extra_unrelated=None):
            folder = Path(client.JOBS) / job_id
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "record.json").write_text(json.dumps({
                "id": job_id,
                "canvas": [256, 128, 39],
                "job": {"kind": "edit", "record": [{"name": "alpha", "phrase": "ink", "layers": [1, 3]}]},
            }))
            maps = {"alpha": primary, "aux": aux_tensor}
            msteps = {"alpha": [1, 4], "aux": [1, 4]}
            if extra_unrelated is not None:
                maps["unused_map"] = extra_unrelated
                msteps["unused_map"] = [1, 4]
            torch.save({"maps": maps, "map_steps": msteps, "steps": 8}, folder / "traj.pt")
            return job_id

        # 1. Nonfinite values in consumed inside.attention.names must be refused before attention_video
        for label, bad_val in (("nan", float("nan")), ("posinf", float("inf")), ("neginf", float("-inf"))):
            corrupt_aux = aux_valid.clone()
            corrupt_aux[0, 0, 0, 0] = bad_val
            jid = write_multi(f"aux_bad_{label}", corrupt_aux)
            with self.subTest(aux_bad=label), mock.patch.object(views, "attention_video") as render_vid:
                with self.assertRaisesRegex(ToolError, "non-finite"):
                    call("read_attention", {
                        "job": jid, "name": "alpha",
                        "inside": {"attention": {"names": ["aux"], "frac": 0.5}},
                        "video": True,
                    })
                render_vid.assert_not_called()

        # 2. Unrelated corrupt map and unused step slice in aux do not fail; zero slices remain valid;
        #    valid 3/160 ratio matches baseline tensor division (0.0188, not float64 0.0187).
        aux_unused_bad = aux_valid.clone()
        aux_unused_bad[1, 0, 0, 0] = float("nan")   # step 4 unused when inside.attention.steps=[1]
        jid_ok = write_multi("aux_ok_precision", aux_unused_bad, extra_unrelated=unrelated)
        out = call("read_attention", {
            "job": jid_ok, "name": "alpha",
            "inside": {"attention": {"names": ["aux"], "steps": [1], "frac": 0.5}},
        })
        self.assertEqual(out["per_step"][0]["inside"], 0.0188)
        json.dumps(out, allow_nan=False)

        # Normal all-zero slice inside consumed aux map still works
        aux_zero_slice = aux_valid.clone()
        aux_zero_slice[:, 1:].zero_()
        jid_zero_slice = write_multi("aux_zero_slice", aux_zero_slice)
        out_zero = call("read_attention", {
            "job": jid_zero_slice, "name": "alpha",
            "inside": {"attention": {"names": ["aux"], "frac": 0.5}},
        })
        self.assertEqual(out_zero["per_step"][0]["inside"], 0.0188)
        json.dumps(out_zero, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
