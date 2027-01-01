# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Delivery staging regression tests (Section 8):
- per-invocation staging of export_video views on the destination filesystem;
- no partial writes or overwrites of prior files on late layer, interval, nested preroll export_audio, or mux errors;
- scratch cleanup, unchanged public schemas/paths/metadata, direct export_audio untouched, no mutation of client.OUT.

    python -m unittest tests.delivery.test_delivery_staging
"""
import contextvars
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import av
import numpy as np

from freedirector.film import soundtrack
from freedirector.harness import TOOLS, ToolError, call, client
import freedirector.harness.rendering.film as HF

W, H, N = 128, 96, 22
RATE, CHANNELS = 48000, 1


def _drawing(w, h, n, seed):
    rng = np.random.default_rng(seed)
    tex = rng.integers(30, 210, (h, w), dtype=np.uint8)
    frames = np.full((n, h * 3 // 2, w), 128, dtype=np.uint8)
    frames[:, :h] = tex
    for i in range(n):
        frames[i, :h] += i % 5
        frames[i, h:] += i % 7
    return frames


def _encode(path, yuv_frames, *, rate=0, channels=1, offset_frame=0):
    """Encode lossless YUV420 MP4 at 24 fps using 1/48 s ticks; optional interior PTS perturbation."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with av.open(str(path), "w", options={"movie_timescale": str(math.lcm(rate or 24, 48))}) as out:
        v = out.add_stream("libx264", rate=24)
        v.time_base = v.codec_context.time_base = Fraction(1, 48)
        v.width = yuv_frames.shape[2]
        v.height = yuv_frames.shape[1] * 2 // 3
        v.pix_fmt = "yuv420p"
        v.options = {"preset": "ultrafast", "crf": "0"}
        if rate:
            a = out.add_stream("aac", rate=rate)
            layout = {1: "mono", 2: "stereo"}[channels]
            a.layout = layout
        for i, yuv in enumerate(yuv_frames):
            frame = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
            frame.pts = 2 * i + (1 if offset_frame == i and i != 0 else 0)
            frame.time_base = Fraction(1, 48)
            for pkt in v.encode(frame):
                out.mux(pkt)
        for pkt in v.encode():
            out.mux(pkt)
        if rate:
            count = round(Fraction(len(yuv_frames) * rate, 24))
            t = np.arange(count) / rate
            wave = np.stack([np.sin(2 * math.pi * ((367 + 263 * j) * t + 95 * t * t))
                             for j in range(channels)]) * 0.25
            for i in range(0, count, 1024):
                af = av.AudioFrame.from_ndarray(wave[:, i:i + 1024].astype("float32"),
                                                format="fltp", layout=layout)
                af.pts = i
                af.time_base = Fraction(1, rate)
                af.sample_rate = rate
                for pkt in a.encode(af):
                    out.mux(pkt)
            for pkt in a.encode():
                out.mux(pkt)
    return Path(path)


def _snapshot(folder):
    root = Path(folder)
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*") if p.is_file()
    }


def _stage_dirs(folder):
    root = Path(folder)
    if not root.exists():
        return []
    return [str(p.relative_to(root)) for p in root.rglob(".stage_*") if p.is_dir()]


class TestDeliveryStaging(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.jobs = self.root / "jobs"
        self.out = self.root / "harness"
        self.jobs.mkdir()
        self.out.mkdir()
        self.p_jobs = mock.patch.object(client, "JOBS", str(self.jobs))
        self.p_out = mock.patch.object(client, "OUT", str(self.out))
        self.p_jobs.start()
        self.p_out.start()

        self.begin = 2
        all_yuv = _drawing(W, H, N + 9, seed=101)
        self.src = _encode(self.root / "source.mp4", all_yuv, rate=RATE, channels=CHANNELS)
        self.orig = all_yuv[self.begin:self.begin + N].copy()
        self.recon = self.orig.copy()
        self.recon[:, 12:20, 28:36] ^= 16
        self.edited = self.recon.copy()
        self.edited[N // 2, 8:16, 8:16] ^= 64

        self._write_job("root", {
            "job": {"kind": "import", "id": "root", "path": str(self.src),
                    "start_s": self.begin / 24, "span_s": N / 24},
            "canvas": [W, H, N],
            "tail_frames": 0,
        })
        self._write_job("edit", {
            "job": {"kind": "branch", "id": "edit", "source": "root", "start": 2},
            "canvas": [W, H, N],
        })
        self.orig_mp4 = _encode(self.jobs / "root" / "video.mp4", self.orig)
        self.recon_mp4 = _encode(self.jobs / "root" / "recon.mp4", self.recon)
        self.edit_mp4 = _encode(self.jobs / "edit" / "video.mp4", self.edited)
        # Off-clock interior frame: same 24 fps average, same start/end, frame N//2 delayed by 1/48 s.
        self.bad_mp4 = _encode(self.root / "off_clock.mp4", self.edited, offset_frame=N // 2)

    def tearDown(self):
        self.p_out.stop()
        self.p_jobs.stop()
        self.tmp.cleanup()

    def _write_job(self, name, rec):
        d = self.jobs / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "record.json").write_text(json.dumps(rec))

    def test_public_schemas_and_client_out_unmodified(self):
        self.assertEqual(set(TOOLS["export_video"].parameters["properties"]),
                         {"edited", "frames", "start", "layer_video"})
        self.assertEqual(set(TOOLS["export_audio"].parameters["properties"]),
                         {"job", "source", "start_s", "recon", "fps", "sample_rate", "channels", "preroll", "gaps"})

        observed_outs = []
        real_interval = soundtrack.interval

        def spy_interval(*a, **kw):
            observed_outs.append(client.OUT)
            return real_interval(*a, **kw)

        with mock.patch.object(soundtrack, "interval", side_effect=spy_interval):
            res = call("export_video", {"edited": "edit", "start": 2, "frames": 16})
        self.assertEqual(observed_outs, [str(self.out)] * 3)
        self.assertEqual(set(res["views"]), {"original", "recon", "edited"})
        for role, view in res["views"].items():
            self.assertEqual(Path(view["path"]), self.out / "exports" / "edit" / "2-18" / f"{role}.mp4")
            self.assertTrue(Path(view["path"]).is_file())
            self.assertTrue(view["packets_verified"])
        self.assertEqual(_stage_dirs(self.out), [])

    def test_valid_layer_preroll_full_and_direct_export_audio_paths_and_metadata(self):
        # 1. Layer delivery
        layer_res = call("export_video", {
            "edited": "root", "start": 1, "frames": N - 2, "layer_video": str(self.edit_mp4),
        })
        digest20 = hashlib.sha256(self.edit_mp4.read_bytes()).hexdigest()[:20]
        for role, view in layer_res["views"].items():
            self.assertEqual(Path(view["path"]),
                             self.out / "exports" / "root" / f"1-{N - 1}" / digest20 / f"{role}.mp4")
            self.assertTrue(Path(view["path"]).is_file())
            self.assertEqual(view["video"]["frames"], N - 2)
            self.assertTrue(view["packets_verified"])

        # 2. Nested preroll export_audio (counts 3 registered export_audio calls, preserves client.OUT)
        audio_calls = []
        real_export_audio = TOOLS["export_audio"].fn

        def spy_export_audio(**kw):
            audio_calls.append((kw["job"], kw["recon"], kw["preroll"], client.OUT))
            return real_export_audio(**kw)

        with mock.patch.dict(TOOLS, {"export_audio": replace(TOOLS["export_audio"], fn=spy_export_audio)}):
            suf_res = call("export_video", {"edited": "edit", "frames": N - 4})
        self.assertEqual(len(audio_calls), 3)
        self.assertTrue(all(out_val == str(self.out) for *_, out_val in audio_calls))
        self.assertEqual(suf_res["preroll"], 4)
        for role, view in suf_res["views"].items():
            p = Path(view["path"])
            self.assertEqual(p.parent, self.out / "exports")
            self.assertTrue(p.is_file())
            self.assertEqual(view["video"]["frames"], N - 4)
            self.assertTrue(view["packets_verified"])

        # 3. Direct export_audio untouched
        direct = call("export_audio", {
            "job": "edit", "source": str(self.src), "start_s": self.begin / 24,
        })
        self.assertTrue(Path(direct["path"]).is_file())
        self.assertEqual(Path(direct["path"]).parent, self.out / "exports")
        self.assertTrue(direct["packets_verified"])
        self.assertIsNone(HF._EXPORT_STAGE.get())
        self.assertEqual(_stage_dirs(self.out), [])

    def test_late_layer_failure_publishes_nothing_and_cleans_scratch(self):
        before = _snapshot(self.out)
        with self.assertRaises(ValueError) as ctx:
            call("export_video", {
                "edited": "root", "start": 1, "frames": N - 2, "layer_video": str(self.bad_mp4),
            })
        self.assertIn("timestamp", str(ctx.exception))
        self.assertEqual(_snapshot(self.out), before)
        self.assertEqual(_stage_dirs(self.out), [])

    def test_late_interval_failure_preserves_prior_published_files(self):
        # First publish a valid delivery at exports/edit/1-21/.
        ok = call("export_video", {"edited": "edit", "start": 1, "frames": N - 2})
        self.assertEqual(len(ok["views"]), 3)
        before = _snapshot(self.out)
        self.assertEqual(len(before), 3)

        # Corrupt edit/video.mp4 with an interior off-clock frame (passes first two views, fails third).
        shutil.copyfile(self.bad_mp4, self.edit_mp4)
        with self.assertRaises(ValueError) as ctx:
            call("export_video", {"edited": "edit", "start": 1, "frames": N - 2})
        self.assertIn("timestamp", str(ctx.exception))
        self.assertEqual(_snapshot(self.out), before)
        self.assertEqual(_stage_dirs(self.out), [])

    def test_late_nested_preroll_and_full_export_audio_preserve_empty_and_prior_files(self):
        # Case A: empty destination, preroll fails on 3rd view ("edited").
        shutil.copyfile(self.bad_mp4, self.edit_mp4)
        for extra in [{"frames": N - 4}, {}]:
            with self.subTest(empty_args=extra):
                before = _snapshot(self.out)
                with self.assertRaises(ValueError):
                    call("export_video", {"edited": "edit", **extra})
                self.assertEqual(_snapshot(self.out), before)
                self.assertEqual(_stage_dirs(self.out), [])
                self.assertIsNone(HF._EXPORT_STAGE.get())

        # Case B: restore good video, publish valid preroll & full deliveries, then break edit/video.mp4.
        _encode(self.edit_mp4, self.edited)
        call("export_video", {"edited": "edit", "frames": N - 4})
        call("export_video", {"edited": "edit"})
        before = _snapshot(self.out)
        self.assertEqual(len(before), 6)

        shutil.copyfile(self.bad_mp4, self.edit_mp4)
        for extra in [{"frames": N - 4}, {}]:
            with self.subTest(prior_args=extra):
                with self.assertRaises(ValueError):
                    call("export_video", {"edited": "edit", **extra})
                self.assertEqual(_snapshot(self.out), before)
                self.assertEqual(_stage_dirs(self.out), [])
                self.assertIsNone(HF._EXPORT_STAGE.get())

    def test_mux_error_on_third_view_preserves_prior_files_and_resets_stage(self):
        call("export_video", {"edited": "edit", "frames": N - 4})
        before = _snapshot(self.out)
        real_export = soundtrack.export
        count = {"n": 0}

        def fail_third(*a, **kw):
            count["n"] += 1
            if count["n"] == 3:
                raise ValueError("simulated mux error on final view")
            return real_export(*a, **kw)

        with mock.patch.object(soundtrack, "export", side_effect=fail_third):
            with self.assertRaises(ValueError):
                call("export_video", {"edited": "edit", "frames": N - 4})
        self.assertEqual(count["n"], 3)
        self.assertEqual(_snapshot(self.out), before)
        self.assertEqual(_stage_dirs(self.out), [])
        self.assertIsNone(HF._EXPORT_STAGE.get())

    def test_early_validation_errors_write_nothing(self):
        before = _snapshot(self.out)
        with self.assertRaises(ToolError):
            call("export_video", {"edited": "edit", "start": 4, "frames": N})
        with self.assertRaises(ToolError):
            call("export_video", {"edited": "edit", "frames": N + 1})
        self.assertEqual(_snapshot(self.out), before)
        self.assertEqual(_stage_dirs(self.out), [])

    def test_context_var_isolates_concurrent_direct_export_audio(self):
        # Running direct export_audio in a separate context is unaffected even while another context is staged.
        other_ctx = contextvars.Context()
        stage_dir = self.out / "fake_stage"
        stage_dir.mkdir()
        pending = []
        token = HF._EXPORT_STAGE.set((stage_dir, pending))
        try:
            res = other_ctx.run(call, "export_audio", {
                "job": "edit", "source": str(self.src), "start_s": self.begin / 24,
            })
        finally:
            HF._EXPORT_STAGE.reset(token)
        self.assertEqual(pending, [])
        self.assertTrue(Path(res["path"]).is_file())
        self.assertEqual(Path(res["path"]).parent, self.out / "exports")


if __name__ == "__main__":
    unittest.main()
