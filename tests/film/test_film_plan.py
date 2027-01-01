# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Window alignment and presentation times, including a nonzero video origin."""
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

from freedirector import film
from freedirector.harness import call, client


class Span(unittest.TestCase):
    def test_f10_fresh_and_a03_budget(self):
        opts = dict(total=720, start=350, end=559, first_edit=370, cuts=[417], fresh=[417],
                    width=1024, height=576, radius=16, lengths=0, max_tokens=36000)
        win = min(film.windows(**opts), key=lambda w: w["rank"])
        self.assertEqual((win["first"], win["frames"], win["latent_frames"], win["tokens"]), (349, 209, 62, 35712))
        self.assertEqual(win["cuts"], [dict(cut=417, frame=68, nearest_group=20, delta=0, fresh=True)])
        opts.update(max_tokens=32000)
        self.assertFalse(list(film.windows(**opts)))
        opts.update(width=960, height=544)
        self.assertEqual(next(film.windows(**opts))["tokens"], 31620)
        opts.update(first_edit=402)
        self.assertLessEqual(min(film.windows(**opts), key=lambda w: w["rank"])["lead_s"], 2)
        with self.assertRaisesRegex(ValueError, "fresh"):
            list(film.windows(**dict(opts, fresh=[418])))

    def test_minimum_decodable_span(self):
        opts = dict(total=720, start=85, end=90, first_edit=87, cuts=[], fresh=[],
                    width=640, height=352, radius=16, lengths=1, max_tokens=None)
        win = min(film.windows(**opts), key=lambda w: w["rank"])
        self.assertEqual((win["first"], win["frames"], win["latent_frames"]), (85, 22, 7))
        self.assertFalse(list(film.windows(**dict(opts, max_tokens=1539))))
        self.assertFalse(list(film.windows(**dict(opts, total=21, start=0, end=5, first_edit=2))))

    def test_vfr_manifest_and_crop(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(client, "OUT", folder):
            path = str(Path(folder) / "source.mp4")
            with av.open(path, "w", options={"movie_timescale": "24000"}) as c:
                s = c.add_stream("libx264", rate=24)
                s.width, s.height = 96, 64
                for i in [1, 2, *range(4, 24)]:
                    f = av.VideoFrame.from_ndarray(np.full((64, 96, 3), (i % 8) * 32, np.uint8), format="rgb24")
                    f.pts, f.time_base = i, Fraction(1, 24)
                    c.mux(s.encode(f))
                c.mux(s.encode())
            args = dict(path=path, start=0, end=5, first_edit=2, width=32, height=32)
            call("plan_span", args, dry_run=True)
            self.assertFalse((Path(folder) / "plans").exists())
            out = call("plan_span", args)
            m = json.loads(Path(out["manifest"]).read_text())
            self.assertEqual(out["import_args"]["frames"], 22)
            self.assertEqual(m["native_index"], [0, 1, 1, *range(2, 21)])
            self.assertEqual(m["groups"][:2], [[0], [1, 2, 3, 4]])
            self.assertEqual(m["groups"][-1], [18, 19, 20, 21])
            self.assertEqual(m["first_pts"] * Fraction(m["time_base"]), Fraction(1, 24))
            self.assertAlmostEqual(out["import_args"]["start_s"], 1 / 24)
            with Image.open(out["preview"]) as preview:
                self.assertEqual(preview.size, (96, 32))
                self.assertAlmostEqual(preview.getpixel((48, 16))[0], 64, delta=4)

    def test_packet_clock_and_seek_to_preview(self):
        # Late window in a file with B frames. Count decoded frames over the entire planning call.
        with tempfile.TemporaryDirectory() as folder, patch.object(client, "OUT", folder):
            path = str(Path(folder) / "source.mp4")
            with av.open(path, "w") as c:
                s = c.add_stream("libx264", rate=24)
                s.width, s.height, s.gop_size = 64, 32, 8
                s.options = {"x264-params": "b-adapt=0:scenecut=0"}
                for i in range(120):
                    px = np.full((32, 64, 3), 2 * i, np.uint8)
                    c.mux(s.encode(av.VideoFrame.from_ndarray(px, format="rgb24")))
                c.mux(s.encode())
            with av.open(path) as c:
                pts = [f.pts for f in c.decode(video=0)]
            real_open, decoded = av.open, []

            class Count:
                def __init__(self, path):
                    self.reader = real_open(path)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.reader.close()

                def __getattr__(self, name):
                    return getattr(self.reader, name)

                def decode(self, *args, **kwargs):
                    for f in self.reader.decode(*args, **kwargs):
                        decoded.append(f.pts)
                        yield f

            with patch.object(av, "open", Count):
                result = call("plan_span", dict(path=path, start=92, end=114, first_edit=97,
                                                width=64, height=32, radius=0, lengths=0))
            m = json.loads(Path(result["manifest"]).read_text())
            self.assertEqual(m["pts"], pts[92:114])
            self.assertLessEqual(len(decoded), 24)
            with Image.open(result["preview"]) as preview:
                for j, frame in enumerate((92, 97, 113)):
                    self.assertAlmostEqual(preview.getpixel((64 * j + 32, 16))[0], 2 * frame, delta=4)
