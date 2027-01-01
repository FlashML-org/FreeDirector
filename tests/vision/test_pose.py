# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The pose tool (freedirector/harness/tools/__init__.py) and freedirector.vision.pose's presence check: a followed person's body joints frame by
frame, with the tracker and RTMW-x stood in for (no model needed).

    python -m unittest tests.vision.test_pose
"""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from freedirector.vision import pose, regions
from freedirector.codecs import viz
from freedirector.harness import ToolError, call, tools


class Pose(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.video = os.path.join(tmp.name, "take.mp4")
        viz.write_video(self.video, np.full((24, 64, 128, 3), 100, np.uint8))
        self.person = np.zeros((24, 64, 128), bool)
        self.person[:12, 16:56, 41:61] = True              # followed for half a second, then lost
        self.asked, self.boxes = [], []

    def track(self, per, frames, query, a, small=False, at=None):
        self.asked.append((query, a.near, at, len(frames)))
        return self.person[:len(frames)]

    def joints(self, frame, box):
        self.boxes.append(box)
        k, s = np.zeros((133, 2)), np.zeros(133)
        k[0], s[0] = (32, 18), 5.0                         # the nose, confident
        k[9], s[9] = (26, 40), 1.0                         # the left wrist, not
        return k, s

    def pose(self, args, posed=True):
        with mock.patch.object(regions, "track_masks", self.track), mock.patch.object(pose, "joints", self.joints), \
                mock.patch.object(pose, "available", return_value=posed), \
                mock.patch.object(tools, "_perception", return_value=None):
            return call("pose", args)

    def test_a_followed_persons_joints_are_given_in_fractions_of_the_frame_and_none_where_he_is_lost(self):
        res = self.pose({"video": self.video, "point": [0.4, 0.5, 0.25]})
        self.assertEqual(self.asked, [("person", [0.4, 0.5, 0.25], 6, 24)])     # from the point's frame
        self.assertEqual([s["t"] for s in res["samples"]], [0.0, 0.167, 0.333, 0.5, 0.667, 0.833])
        self.assertEqual([s["joints"] is None for s in res["samples"]], [False] * 3 + [True] * 3)
        self.assertEqual(self.boxes[0], [41.0, 16.0, 61.0, 56.0])
        first = res["samples"][0]
        self.assertEqual(first["box"], [0.32, 0.25, 0.477, 0.875])
        self.assertEqual(list(first["joints"]), list(pose.BODY))
        self.assertEqual((first["joints"]["nose"], first["joints"]["left_wrist"]),
                         ([0.25, 0.281, 5.0, True], [0.203, 0.625, 1.0, False]))
        self.assertEqual(res["summary"], {"samples": 6, "followed": 0.5, "confident": round(1 / 13, 3)})
        self.assertEqual(res["conf"], pose.CONF)

    def test_without_the_model_it_says_how_to_install_it_and_a_dry_run_needs_none(self):
        with self.assertRaisesRegex(ToolError, r"pip install freedirector\[pose\]"):
            self.pose({"video": self.video}, posed=False)
        self.assertEqual(self.asked, [])
        with mock.patch.object(pose, "MODEL", os.path.join(self.tmp, "end2end.onnx")):
            self.assertFalse(pose.available())
        self.assertEqual(call("pose", {"video": self.video, "every": 2, "time": [0.0, 0.5]}, dry_run=True),
                         {"dry_run": True, "video": self.video, "query": "person", "every": 2, "time": [0.0, 0.5]})


if __name__ == "__main__":
    unittest.main()
