# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""An AAC overlap at a non-packet boundary and a source clock with an internal gap."""
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

from freedirector.film import soundtrack
from freedirector.harness import call, client


def silent_video(path, rate, frames, *, delay_frame=None):
    with av.open(str(path), "w", options={"movie_timescale": "48000"}) as c:
        s = c.add_stream("libx264", rate=rate)
        s.width, s.height = 64, 32
        s.codec_context.time_base = Fraction(1, 2 * rate)
        s.options = {"x264-params": "b-adapt=0:bframes=2"}
        packets = []
        for i in range(frames):
            px = np.full((32, 64, 3), i, np.uint8)
            frame = av.VideoFrame.from_ndarray(px, format="rgb24")
            frame.pts = 2 * i
            packets.extend(s.encode(frame))
        packets.extend(s.encode())
        if delay_frame is not None:
            # Change one display PTS after encoding, preserving decode times and the average rate.
            next(p for p in packets if p.pts == 2 * delay_frame).pts += 1
        c.mux(packets)


class Soundtrack(unittest.TestCase):
    def test_silent_import_keeps_silence_and_exact_physical_interval(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(client, "OUT", folder), \
                patch.object(client, "JOBS", folder):
            root, child = Path(folder, "src"), Path(folder, "edited")
            root.mkdir()
            child.mkdir()
            for path in (root/"video.mp4", root/"recon.mp4", child/"video.mp4"):
                silent_video(path, 24, 22)
            imported = dict(id="src", kind="import", path=str(root/"video.mp4"))
            (root/"record.json").write_text(json.dumps(dict(job=imported, canvas=[64,32,22], tail_frames=0)))
            (child/"record.json").write_text(json.dumps(dict(job=dict(id="edited", kind="repair", source="src"))))
            for extra, length in [({}, 22), (dict(start=4, frames=11), 11),
                                  (dict(start=2, frames=7, edited="src", layer_video=str(child/"video.mp4")), 7)]:
                r = call("export_video", dict({"edited": "edited"}, **extra))
                for view in r["views"].values():
                    self.assertIsNone(view["audio"])
                    self.assertEqual(view["video"]["physical_frames"], length)
                    with av.open(view["path"], options={"ignore_editlist": "1"}) as movie:
                        self.assertFalse(movie.streams.audio)
                        self.assertEqual(len(list(movie.decode(video=0))), length)


    def test_mono_gap_policy_and_atomic_output(self):
        with tempfile.TemporaryDirectory() as folder:
            video, audio, output = [Path(folder, p) for p in ("video.mp4", "audio.mp4", "out.mp4")]
            silent_video(video, 25, 5)
            with av.open(str(audio), "w", options={"movie_timescale": "44100"}) as c:
                s = c.add_stream("aac", rate=44100)
                s.layout = "mono"
                for i in range(12):
                    f = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format="fltp", layout="mono")
                    f.sample_rate, f.time_base, f.pts = 44100, Fraction(1, 44100), 1024 * i + 48 * (i >= 4)
                    c.mux(s.encode(f))
                c.mux(s.encode())
            with self.assertRaisesRegex(ValueError, "gaps"):
                soundtrack.export(video, audio, 0, output)
            self.assertFalse(output.exists())
            report = soundtrack.export(video, audio, 0, output, fps=25, sample_rate=44100, channels=1, gaps="preserve")
            self.assertEqual(report["audio"]["missing"], 48)
            self.assertEqual(report["audio"]["samples"], 8820)

    def test_import_export_checks_display_pts_even_at_the_right_average_rate(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(client, "OUT", folder), \
                patch.object(client, "JOBS", folder):
            source = str(Path(folder, "source.m4a"))
            with av.open(source, "w") as c:
                s = c.add_stream("aac", rate=48000)
                s.layout = "mono"
                samples = np.zeros((1, 48000), np.float32)
                frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
                frame.sample_rate = 48000
                c.mux(s.encode(frame))
                c.mux(s.encode())
            root = Path(folder, "take")
            root.mkdir()
            imported = dict(id="take", kind="import", path=source)
            (root / "record.json").write_text(json.dumps(dict(job=imported, canvas=[64, 32, 22])))
            args = dict(job="take", source=source, start_s=0)
            video = client.video("take")
            silent_video(video, 24, 22, delay_frame=2)
            with av.open(video) as c:
                s = c.streams.video[0]
                self.assertEqual((s.frames, s.average_rate, s.duration * s.time_base), (22, 24, Fraction(22, 24)))
                pts = [p.pts * p.time_base * 24 for p in c.demux(s) if p.size]
                self.assertEqual(sorted(pts), [0, 1, Fraction(5, 2), *range(3, 22)])
            with self.assertRaisesRegex(ValueError, "presentation time at frame 2"):
                call("export_audio", args)
            with self.assertRaisesRegex(ValueError, "presentation time at frame 2"):
                call("export_audio", dict(args, preroll=3))
            self.assertFalse(list(Path(folder, "exports").glob("*.mp4")))

            silent_video(video, 24, 22)
            with av.open(video) as c:
                pts = [p.pts for p in c.demux(video=0) if p.size]
                self.assertNotEqual(pts, sorted(pts))  # valid B frames in decode order
            full = call("export_audio", args)
            self.assertTrue(full["packets_verified"])
            short = call("export_audio", dict(args, preroll=3))
            self.assertNotEqual(full["path"], short["path"])
            self.assertEqual(full["video"]["packet_hashes_sha256"], short["video"]["packet_hashes_sha256"])
            self.assertEqual(short["video"]["exact_visible_frames"], 19)
            self.assertEqual(short["video"]["first_job_frame"], 3)
            self.assertEqual(short["video"]["job_frames"], 22)
            self.assertEqual(short["audio"]["start_sample"], 6000)
            self.assertEqual(short["audio"]["samples"], 38000)
            with self.assertRaisesRegex(ValueError, "preroll"):
                call("export_audio", dict(args, preroll=22))
            with patch.object(soundtrack, "_visible", side_effect=ValueError("bad frame")):
                with self.assertRaisesRegex(ValueError, "bad frame"):
                    call("export_audio", dict(args, preroll=4))
            self.assertEqual(len(list(Path(folder, "exports").glob("*.mp4"))), 2)

            generated = Path(folder, "generated")
            generated.mkdir()
            (generated / "record.json").write_text(json.dumps(dict(job=dict(id="generated", kind="generate"))))
            silent_video(client.video("generated"), 25, 22)
            result = call("export_audio", dict(args, job="generated", fps=25))
            self.assertEqual(result["audio_origin"]["mode"], "caller")
            self.assertEqual(result["video"]["fps"], "25")
            short = call("export_audio", dict(args, job="generated", fps=25, preroll=2))
            self.assertEqual(short["video"]["exact_visible_frames"], 20)
            self.assertEqual(short["audio"]["start_sample"], 3840)


    def test_source_native_short_aac_tail_positive_and_negative(self):
        """Native video+AAC files whose AAC track ends slightly before the native video end (within one AAC
        frame and one video frame) export cleanly with original packets, while cuts, truncations, offsets,
        internal gaps, audio-only sources, and wrong starts remain strictly rejected."""
        def native_av(path, frames, audio_samples, *, rate=32000, fps=24, gap_at=None, audio_start=0):
            with av.open(str(path), "w", options={"movie_timescale": str(rate * 3), "use_editlist": "1"}) as c:
                vs = c.add_stream("libx264", rate=fps)
                vs.width, vs.height = 64, 32
                vs.codec_context.time_base = Fraction(1, 2 * fps)
                aus = c.add_stream("aac", rate=rate)
                aus.layout = "stereo"
                for i in range(frames):
                    px = np.full((32, 64, 3), i, np.uint8)
                    vf = av.VideoFrame.from_ndarray(px, format="rgb24")
                    vf.pts = 2 * i
                    c.mux(vs.encode(vf))
                c.mux(vs.encode())
                t = np.arange(audio_samples, dtype=np.float32) / rate
                wave = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.cos(2 * np.pi * 660 * t)])
                pos = 0
                while pos < audio_samples:
                    chunk = min(1024, audio_samples - pos)
                    af = av.AudioFrame.from_ndarray(wave[:, pos:pos + chunk], format="fltp", layout="stereo")
                    af.sample_rate, af.time_base = rate, Fraction(1, rate)
                    af.pts = audio_start + pos + (48 if gap_at is not None and pos >= gap_at else 0)
                    c.mux(aus.encode(af))
                    pos += chunk
                c.mux(aus.encode())

        with tempfile.TemporaryDirectory() as folder, patch.object(client, "OUT", folder), \
                patch.object(client, "JOBS", folder):
            src = Path(folder, "native_short.mp4")
            # 56 frames @ 24 fps = 2.333333 s (74667 samples @ 32 kHz); AAC = 74400 samples (2.325 s, -8.333 ms).
            native_av(src, 56, 74400)
            with av.open(str(src)) as c:
                a0 = c.streams.audio[0]
                src_pkts = [soundtrack._stamp(p) for p in soundtrack._packets(c, a0)]
                self.assertEqual(a0.duration, 74400)

            # 1. Direct soundtrack.export with default gaps="error" preserves exact packets & playable duration.
            out = Path(folder, "direct.mp4")
            rep = soundtrack.export(src, src, 0, out)
            self.assertTrue(rep["packets_verified"])
            self.assertEqual(rep["audio"]["samples"], 74400)
            self.assertAlmostEqual(rep["audio"]["duration_s"], 2.325, places=6)
            self.assertEqual(rep["audio"]["missing"], 0)
            self.assertEqual(rep["video"]["frames"], 56)
            with av.open(str(out)) as c:
                a1 = c.streams.audio[0]
                self.assertEqual([soundtrack._stamp(p) for p in soundtrack._packets(c, a1)], src_pkts)

            # 2. Equal and longer AAC files keep exact full video duration.
            for label, n_samples in (("equal", 74667), ("longer", 75200)):
                p = Path(folder, f"{label}.mp4")
                native_av(p, 56, n_samples)
                r = soundtrack.export(p, p, 0, Path(folder, f"{label}_out.mp4"))
                self.assertEqual(r["audio"]["samples"], 74667)

            # 3. Whole-packet -shortest native tail (72 * 1024 = 73728, 939 < 1024 samples short) passes.
            whole = Path(folder, "whole_short.mp4")
            native_av(whole, 56, 73728)
            r_whole = soundtrack.export(whole, whole, 0, Path(folder, "whole_out.mp4"))
            self.assertEqual(r_whole["audio"]["samples"], 73728)
            self.assertEqual(r_whole["audio"]["missing"], 0)

            # 4. Normal import -> repair -> export_video (default, start=0, layer_video, interior & suffix trims).
            root, child = Path(folder, "imp"), Path(folder, "rep")
            root.mkdir()
            child.mkdir()
            for p in (root / "video.mp4", root / "recon.mp4", child / "video.mp4"):
                silent_video(p, 24, 56)
            layer = Path(folder, "finish.mp4")
            silent_video(layer, 24, 56)
            (root / "record.json").write_text(json.dumps(dict(
                job=dict(id="imp", kind="import", path=str(src), start_s=0.0), canvas=[64, 32, 56], tail_frames=0)))
            (child / "record.json").write_text(json.dumps(dict(
                job=dict(id="rep", kind="repair", source="imp"))))

            full = call("export_video", dict(edited="rep"))
            self.assertTrue(full["views"]["edited"]["packets_verified"])
            self.assertEqual(full["views"]["edited"]["audio"]["samples"], 74400)
            self.assertEqual(full["views"]["edited"]["audio"]["packets"], len(src_pkts))

            layered = call("export_video", dict(edited="rep", start=0, layer_video=str(layer)))
            self.assertTrue(layered["views"]["edited"]["packets_verified"])
            self.assertEqual(layered["views"]["edited"]["audio"]["samples"], 74400)

            # Nonzero suffix trim ending at the native source end (both interval and preroll paths).
            suffix = call("export_video", dict(edited="rep", start=10, frames=46))
            self.assertTrue(suffix["views"]["edited"]["packets_verified"])
            self.assertEqual(suffix["views"]["edited"]["audio"]["samples"], 74400 - round(Fraction(10, 24) * 32000))
            preroll = call("export_video", dict(edited="rep", frames=46))
            self.assertEqual(preroll["preroll"], 10)
            self.assertEqual(preroll["views"]["edited"]["audio"]["samples"], 74400 - round(Fraction(10, 24) * 32000))

            # Nonzero interior trim inside the source keeps exact full interval duration.
            interior = call("export_video", dict(edited="rep", start=4, frames=40))
            self.assertEqual(interior["views"]["edited"]["audio"]["samples"], round(Fraction(40, 24) * 32000))

            # 5. NEGATIVE: audio-only .m4a with the exact same 74400-sample length MUST be rejected.
            m4a = Path(folder, "short_only.m4a")
            with av.open(str(src)) as sin, av.open(str(m4a), "w", format="mp4") as mout:
                ao = mout.add_stream_from_template(sin.streams.audio[0])
                for p in soundtrack._packets(sin, sin.streams.audio[0]):
                    p.stream = ao
                    mout.mux(p)
            with self.assertRaisesRegex(ValueError, "presentation interval"):
                soundtrack.export(child / "video.mp4", m4a, 0, Path(folder, "neg_m4a.mp4"))

            # 6. NEGATIVE: genuine truncation (>= 1 AAC frame short, e.g. 1024 samples or 0.5 s) MUST be rejected.
            for trunc_samples in (74667 - 1024, 58000):
                tp = Path(folder, f"trunc_{trunc_samples}.mp4")
                native_av(tp, 56, trunc_samples)
                with self.assertRaisesRegex(ValueError, "presentation interval"):
                    soundtrack.export(tp, tp, 0, Path(folder, f"neg_trunc_{trunc_samples}.mp4"))

            # 7. NEGATIVE: arbitrary interior cut past a truncated audio stream MUST be rejected.
            v40 = Path(folder, "v40.mp4")
            silent_video(v40, 24, 40)
            cut_src = Path(folder, "cut_trunc.mp4")
            native_av(cut_src, 56, round(Fraction(40, 24) * 32000) - 267)
            with self.assertRaisesRegex(ValueError, "presentation interval"):
                soundtrack.export(v40, cut_src, 0, Path(folder, "neg_cut.mp4"))

            # 8. NEGATIVE: wrong start_s and video longer than source MUST be rejected.
            for bad_start in (1 / 32000, 1 / 24):
                with self.assertRaisesRegex(ValueError, "presentation interval"):
                    soundtrack.export(src, src, bad_start, Path(folder, "neg_start.mp4"))
            v57 = Path(folder, "v57.mp4")
            silent_video(v57, 24, 57)
            with self.assertRaisesRegex(ValueError, "presentation interval"):
                soundtrack.export(v57, src, 0, Path(folder, "neg_len.mp4"))

            # 9. NEGATIVE: delayed/offset audio start MUST be rejected.
            delayed = Path(folder, "delayed.mp4")
            native_av(delayed, 56, 74400, audio_start=1600)
            with self.assertRaisesRegex(ValueError, "presentation interval|gaps"):
                soundtrack.export(delayed, delayed, 0, Path(folder, "neg_delay.mp4"))

            # 10. NEGATIVE: internal gap inside a short-tail native file still rejected under default gaps="error".
            gapped = Path(folder, "gapped_short.mp4")
            native_av(gapped, 56, 74400 - 48, gap_at=10240)
            with self.assertRaisesRegex(ValueError, "gaps"):
                soundtrack.export(gapped, gapped, 0, Path(folder, "neg_gap.mp4"))
            kept = soundtrack.export(gapped, gapped, 0, Path(folder, "ok_gap.mp4"), gaps="preserve")
            self.assertEqual(kept["audio"]["missing"], 48)

            # 11. NEGATIVE: silent source raises on direct soundtrack.export.
            with self.assertRaisesRegex(ValueError, "no audio stream"):
                soundtrack.export(child / "video.mp4", child / "video.mp4", 0, Path(folder, "neg_silent.mp4"))
