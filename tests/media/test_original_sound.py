"""An original, unretimed soundtrack can extend beyond the last picture."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import av
import numpy as np

from freedirector.film import soundtrack
from freedirector.harness import call, client


def clip(path, frames=20, rate=48000, samples=40809, *, clock=48000, fps=24, delay=False, step=12, base=0):
    with av.open(str(path), "w", options={"movie_timescale": str(clock), "use_editlist": "1"}) as dest:
        video = dest.add_stream("libx264", rate=fps)
        video.width, video.height = 64, 32
        video.codec_context.time_base = Fraction(1, 2 * fps)
        video.options = {"threads": "1", "x264-params": "b-adapt=0:bframes=2"}
        if samples:
            audio = dest.add_stream("aac", rate=rate)
            audio.layout = "mono"
        for i in range(frames):
            rgb = np.full((32, 64, 3), (base + step * i) % 256, np.uint8)
            picture = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            picture.pts = 2 * i
            dest.mux(video.encode(picture))
        for packet in video.encode():
            if delay and packet.pts == 4:
                packet.pts += 1
            dest.mux(packet)
        if samples:
            signal = np.linspace(-0.1, 0.1, samples, dtype=np.float32)[None]
            frame = av.AudioFrame.from_ndarray(signal, format="fltp", layout="mono")
            frame.sample_rate, frame.pts, frame.time_base = rate, 0, Fraction(1, rate)
            dest.mux(audio.encode(frame))
            dest.mux(audio.encode())


def signature(path):
    with av.open(str(path)) as movie:
        track = movie.streams.audio[0]
        header = track.start_time, track.time_base, track.duration, track.rate, track.channels
        packets = [(p.pts, p.dts, p.duration, p.is_discard, hashlib.sha256(bytes(p)).digest())
                   for p in movie.demux(track) if p.size]
    with av.open(str(path)) as movie:
        pcm = [(f.pts, f.samples, f.to_ndarray().tobytes()) for f in movie.decode(audio=0)]
    return header, packets, pcm


class OriginalSound(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.src = self.root / "input.mp4"
        self.video = self.root / "visual.mp4"
        self.out = self.root / "output.mp4"
        clip(self.src)
        clip(self.video, samples=0)

    def test_original_end_is_not_the_video_end(self):
        original = signature(self.src)
        self.assertEqual(original[0][2], 40809)
        r = soundtrack.export(self.video, self.src, 0, self.out, import_grid=(20, 24))
        restored = signature(self.out)
        self.assertEqual([p[-1] for p in original[1]], [p[-1] for p in restored[1]])
        self.assertEqual(restored[0][2], original[0][2])
        self.assertTrue(restored == original)
        self.assertEqual(r["audio"]["samples"], 40809)
        self.assertEqual(r["audio"]["decoded_samples"], sum(f[1] for f in original[2]))

    def test_registry_and_interval_keep_the_original_track(self):
        self.enterContext(patch.multiple(client, JOBS=str(self.root), OUT=str(self.root)))
        source, edited = self.root / "source", self.root / "edited"
        source.mkdir()
        edited.mkdir()
        for p in (source / "video.mp4", source / "recon.mp4", edited / "video.mp4"):
            p.write_bytes(self.video.read_bytes())
        job = dict(id="source", kind="import", path=str(self.src), start_s=0)
        (source / "record.json").write_text(json.dumps(dict(job=job, canvas=[64, 32, 20], tail_frames=0)))
        (edited / "record.json").write_text(json.dumps(dict(job=dict(id="edited", kind="repair", source="source"))))
        original = signature(self.src)
        for opts in ({}, dict(start=0), dict(start=0, layer_video=str(self.video))):
            with self.subTest(opts=opts):
                result = call("export_video", dict(edited="edited", **opts))
                for view in result["views"].values():
                    self.assertTrue(view["packets_verified"])
                    self.assertTrue(signature(view["path"]) == original)

    def test_movie_clock_and_last_packet_can_disagree(self):
        for clock, samples in ((1000, 40809), (48000, 41901), (1000, 39667), (48000, 40000),
                               (1000, 40000), (1000, 40888)):
            with self.subTest(clock=clock, samples=samples):
                clip(self.src, samples=samples, clock=clock)
                r = soundtrack.interval(self.video, self.src, 0, self.out, 20, 0, 20)
                self.assertTrue(signature(self.src) == signature(self.out))
                self.assertEqual(r["audio"]["max_abs_error"], 0)

    def test_only_the_complete_bound_grid_preserves_extra_audio(self):
        for first, length, crop in ((0, 18, None), (2, 18, None), (0, 20, [2, 0, 62, 32])):
            result = soundtrack.interval(self.video, self.src, 0, self.out, 20, first, length, source_box=crop)
            self.assertEqual(result["audio"]["samples"], length * 2000)
        for opts in ({}, dict(import_grid=(20, 24), preroll=1)):
            result = soundtrack.export(self.video, self.src, 0, self.out, **opts)
            self.assertEqual(result["audio"]["samples"], (20 - opts.get("preroll", 0)) * 2000)
        clip(self.src, frames=21, samples=42809)
        r = soundtrack.export(self.video, self.src, 0, self.out, import_grid=(20, 24))
        self.assertEqual(r["audio"]["samples"], 40000)
        r = soundtrack.export(self.video, self.src, Fraction(1, 24), self.out, import_grid=(20, 24))
        self.assertEqual(r["audio"]["samples"], 40000)

    def test_failed_verification_preserves_an_existing_destination(self):
        self.out.write_bytes(b"previous")
        with patch.object(soundtrack, "_verify_packets", side_effect=ValueError("drift")):
            with self.assertRaisesRegex(ValueError, "drift"):
                soundtrack.export(self.video, self.src, 0, self.out, import_grid=(20, 24))
        self.assertEqual(self.out.read_bytes(), b"previous")
        self.assertEqual(set(self.root.iterdir()), {self.video, self.src, self.out})

    def test_boxes_skip_decoys_and_refuse_truncation(self):
        decoy = (12).to_bytes(4) + b"mdatmoov"
        data = decoy + (1).to_bytes(4) + b"moov" + (20).to_bytes(8) + b"data"
        self.out.write_bytes(data)
        with self.out.open("rb") as f:
            self.assertEqual(list(soundtrack._boxes(f, 0, len(data), b"moov")), [(28, 32)])
            for end in range(20, len(data)):
                with self.assertRaises(ValueError):
                    list(soundtrack._boxes(f, 0, end, b"moov"))

    def test_failure_to_restore_the_end_cannot_pass_verification(self):
        clip(self.src, samples=40000, clock=1000)
        with patch.object(soundtrack, "_restore_audio_end"):
            with self.assertRaisesRegex(ValueError, "audio presentation interval"):
                soundtrack.export(self.video, self.src, 0, self.out, import_grid=(20, 24))
        self.assertFalse(self.out.exists())

    def test_source_display_grid_must_match_and_input_must_remain_static(self):
        clip(self.src, delay=True)
        with self.assertRaisesRegex(ValueError, "original video presentation"):
            soundtrack.export(self.video, self.src, 0, self.out, import_grid=(20, 24))
        clip(self.src)
        original = soundtrack._decoded_audio

        def substitute(path, *args):
            result = original(path, *args)
            if path == self.src:
                changed = self.root / "replacement.mp4"
                changed.write_bytes(self.src.read_bytes())
                changed.replace(self.src)
            return result

        with patch.object(soundtrack, "_decoded_audio", side_effect=substitute):
            with self.assertRaisesRegex(ValueError, "media changed"):
                soundtrack.export(self.video, self.src, 0, self.out, import_grid=(20, 24))
        self.assertFalse(self.out.exists())

    def test_mismatched_decode_is_never_published(self):
        with patch.object(soundtrack, "_decoded_audio", side_effect=[(40960, 0, b"a"), (40959, 0, b"b")]):
            with self.assertRaisesRegex(ValueError, "decoded original"):
                soundtrack.export(self.video, self.src, 0, self.out, import_grid=(20, 24))
        self.assertFalse(self.out.exists())
