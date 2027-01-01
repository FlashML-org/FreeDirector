# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""compare on short synthetic takes, silent or with a soundtrack, and its zoom (no model or GPU needed).

    python -m unittest tests.media.test_compare
"""
import os
import tempfile
import unittest
from unittest import mock

import av
import numpy as np

from freedirector.harness import ToolError, call, client

FRAMES, H, W, RATE = 24, 64, 96, 48000


def write(path, value, half=None, sound=False):
    """A take of FRAMES flat grey frames (`half`: the right half at that value), with a tone if `sound`."""
    frame = np.full((H, W, 3), value, np.uint8)
    if half is not None:
        frame[:, W // 2:] = half
    with av.open(path, "w") as c:
        vs = c.add_stream("libx264", rate=24)
        vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
        if sound:
            st = c.add_stream("aac", rate=RATE)
            st.layout = "mono"
        for _ in range(FRAMES):
            for p in vs.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                c.mux(p)
        for p in vs.encode():
            c.mux(p)
        if sound:
            tone = (0.1 * np.sin(np.arange(RATE) * 2 * np.pi * 440 / RATE)).astype(np.float32)[None]
            for i in range(0, tone.shape[1], 1024):
                fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(tone[:, i:i + 1024]), format="fltp",
                                                layout="mono")
                fr.sample_rate = RATE
                for p in st.encode(fr):
                    c.mux(p)
            for p in st.encode():
                c.mux(p)
    return path


class Compare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        patch = mock.patch.object(client, "OUT", tmp.name)
        patch.start()
        self.addCleanup(patch.stop)

    def compare(self, sound):
        original = write(os.path.join(self.dir, "original.mp4"), 100, sound=sound)
        edited = write(os.path.join(self.dir, "edited.mp4"), 100, half=200)
        plain = write(os.path.join(self.dir, "plain.mp4"), 200)
        res = call("compare", {"original": original, "edited": edited, "alternative": plain, "mask": "none",
                               "request": "the right half brighter"})
        self.assertAlmostEqual(res["edited_vs_original"]["changed"], 0.5, delta=0.05)
        self.assertAlmostEqual(res["alternative_vs_original"]["changed"], 1.0, delta=0.05)
        with av.open(res["video"]) as c:
            return len(c.streams.audio), sum(1 for _ in c.decode(video=0))

    def test_silent_takes(self):
        """The comparison video read every take's soundtrack, so a silent take failed it."""
        self.assertEqual(self.compare(sound=False), (0, FRAMES))

    def test_the_original_soundtrack_is_kept(self):
        self.assertEqual(self.compare(sound=True), (1, FRAMES))

    def test_the_zoom_shows_the_region_and_its_surroundings(self):
        """At each time the original's crop over the edit's: the region's box grown by at least 32 px."""
        import torch
        from PIL import Image
        original = write(os.path.join(self.dir, "original.mp4"), 100)
        edited = write(os.path.join(self.dir, "edited.mp4"), 100, half=200)
        grid = torch.zeros(2, 2, 3, dtype=torch.bool)             # 32 px cells of the 64 x 96 frame
        grid[1, 0, 2] = True                                      # the top right cell
        torch.save(grid, os.path.join(self.dir, "region.pt"))
        res = call("compare", {"original": original, "edited": edited, "mask": os.path.join(self.dir, "region.pt"),
                               "zoom": [0.2, 0.5]})
        self.assertEqual(res["zoom"]["box_px"], [32, 0, 96, 64])
        sheet = np.asarray(Image.open(res["zoom"]["image"]), np.float32)
        self.assertEqual(sheet.shape, (128, 128, 3))
        self.assertAlmostEqual(sheet[:64].mean(), 100, delta=3)               # the original, both times
        for left in (0, 64):                                                  # the edit's bright half from x 48
            self.assertAlmostEqual(sheet[64:, left + 20:left + 60].mean(), 200, delta=3)
            self.assertAlmostEqual(sheet[64:, left:left + 12].mean(), 100, delta=3)

    def test_the_zoom_needs_the_region(self):
        original = write(os.path.join(self.dir, "original.mp4"), 100)
        with self.assertRaisesRegex(ToolError, "zoom needs the edit's region"):
            call("compare", {"original": original, "edited": original, "mask": "none", "zoom": [0.2]})


if __name__ == "__main__":
    unittest.main()
