# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A restyle's chain is judged by the detector: detect gives the best box's score averaged over the samples that
show the phrase (`score`) and the share of samples that show it (`shown`). Stand-in detector, no model.

    python -m unittest tests.appearance.test_restyle
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from freedirector.codecs import viz
from freedirector.harness import call, client
from freedirector.harness.verification import sheets
from freedirector.harness import tools, ToolError

H, W, FRAMES = 64, 128, 24


class Zebra:
    """A "zebra" on the bright frames, as two boxes scored 0.4 and 0.9; nothing on the dark ones."""
    def boxes(self, image, query, threshold=0.3):
        if query != "zebra" or np.asarray(image)[0, 0, 0] < 128:
            return np.zeros((0, 4)), np.zeros(0)
        return np.array([[0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.9, 0.9]]), np.array([0.4, 0.9])


class Detect(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.video = os.path.join(tmp.name, "pass.mp4")
        frames = np.zeros((FRAMES, H, W, 3), np.uint8)
        frames[:FRAMES // 2] = 255                                # the zebra in the first half of the pass
        viz.write_video(self.video, frames)
        for patch in (mock.patch.object(client, "OUT", tmp.name), mock.patch.object(tools, "_perception", Zebra)):
            patch.start()
            self.addCleanup(patch.stop)

    def summary(self, query):
        return call("detect", {"video": self.video, "query": query})["summary"]

    def test_the_best_box_scored_over_the_frames_that_show_it(self):
        s = self.summary("zebra")
        self.assertEqual((s["samples"], s["score"], s["shown"]), (6, 0.9, 0.5))

    def test_a_pass_that_never_shows_it(self):
        s = self.summary("giraffe")
        self.assertEqual((s["score"], s["shown"]), (None, 0.0))

    def test_detect_labels_the_sample_used_for_crops(self):
        result = call("detect", {"video": self.video, "query": "zebra", "time": [.13, .75]})
        self.assertEqual(result["crops"]["frame"], 4)
        self.assertEqual(result["crops"]["t"], result["samples"][0]["t"])
        self.assertEqual(result["crops"]["boxes_shown"], 2)
        with open(result["report"]) as f:
            self.assertEqual(json.load(f)["crops"], result["crops"])
        self.assertNotIn("crops", call("detect", {"video": self.video, "query": "giraffe"}))

    def test_detect_uses_the_24_fps_display_clock_without_extending_the_last_picture(self):
        frames = np.zeros((12, H, W, 3), np.uint8)
        frames[3] = 255
        viz.write_video(self.video, frames, fps=12)
        args = dict(video=self.video, query="zebra", every=1, time=[6/24, 9/24])
        result = call("detect", args)
        self.assertEqual([x["count"] for x in result["samples"]], [2, 2, 0, 0])
        self.assertEqual(result["crops"]["frame"], 6)
        self.assertEqual(call("detect", dict(args, time=[0, 1]))["summary"]["samples"], 23)
        frames, picked = sheets.detection_frames(self.video, 2, [6/24, 1e10], 24, count_video=True)
        self.assertEqual((len(frames), picked), (23, list(range(6, 23, 2))))
        self.assertTrue(np.array_equal(frames[6], frames[7]))
        self.assertFalse(np.array_equal(frames[5], frames[6]))
        with self.assertRaisesRegex(ToolError, "no frame"):
            call("detect", dict(args, time=[1, 2]))

    def test_detect_uses_different_artifacts_for_identical_query_prefixes(self):
        args = dict(video=self.video, query="object in a very large group of otherwise similar subjects ")
        a, b = [call("detect", dict(args, query=args["query"]+suffix)) for suffix in ("red", "blue")]
        self.assertNotEqual(a["report"], b["report"])
        self.assertNotEqual(a["frames"], b["frames"])

    def test_crops_are_from_the_crowded_sample_in_score_order(self):
        frames = np.zeros((3, H, W, 3), dtype=np.uint8)
        frames[2, :, :W//2, 0] = 255
        frames[2, :, W//2:, 2] = 255
        samples = [tools._detection(1, [], []), tools._detection(
            2, [[.1, .4, .2, .6], [.8, .4, .9, .6]], [.3, .8])]
        path = self.video + ".png"
        result = sheets.detections(frames, [1, 2], samples, path)
        self.assertEqual(result["crops"]["frame"], 2)
        with Image.open(path) as image:
            x, y = image.width//2, image.height-80
            self.assertEqual(image.getpixel((x-80, y)), (0, 0, 255))
            self.assertEqual(image.getpixel((x+80, y)), (255, 0, 0))

    def test_a_window_between_two_samples_gives_its_middle_frame(self):
        """f2_byst_q4 program 21: [0.667, 0.74] holds frame 17 but none of every 4th, and detect said no frame falls
        in it."""
        res = call("detect", {"video": self.video, "query": "zebra", "time": [0.667, 0.74]})
        self.assertEqual([s["t"] for s in res["samples"]], [0.71])


if __name__ == "__main__":
    unittest.main()
