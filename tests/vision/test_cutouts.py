# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Tracked cutouts on synthetic plates. Tests compare pixels before any video compression."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from freedirector.layers import cutouts
from freedirector.harness import TOOLS, ToolError, call
from freedirector.video_agent import recipes


class Binding(unittest.TestCase):
    def test_shot_and_tool_selection(self):
        planner = recipes.Planner(TOOLS)
        self.assertNotIn("place_subject", recipes.Planner({"composite"}).cards)
        self.assertNotIn("place_subject", recipes.Planner(TOOLS, native=True).cards)
        self.assertIn("place_subject", planner.lookup("reposition and shrink a tracked object")["recipes"])
        card = planner.cards["place_subject"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"spans").mkdir()
            (folder/"spans"/"take.json").write_text(json.dumps(dict(timeline=[
                dict(shot=1, first=4, end=10), dict(shot=2, first=10, end=22)])))
            args = dict(source="take", plate="/plate.mp4", masks="/track.npz", scale=.5, pivot=[.5, 1])
            a = recipes.bind.expand(card, dict(args, shot=2, keep=["fence"]), folder)
            self.assertEqual(a, dict(original="take", edited="/plate.mp4", masks="/track.npz", keep=["fence"],
                                     place=dict(first=10, end=22, scale=.5, pivot=[.5, 1])))
            self.assertTrue(call("composite", a, dry_run=True)["dry_run"])
            for more in ({}, dict(first=6, end=11), dict(shot=1, path=[[10, .1, 0]]), dict(shot=1, first=3),
                         dict(shot=1, masks=None), dict(shot=1, grow=0)):
                with self.assertRaises(ToolError):
                    recipes.bind.expand(card, dict(args, **more), folder)

    def test_invalid_calls_fail_before_work(self):
        a = dict(original="take", edited="/plate.mp4", masks="/track.npz", place=dict(path=[[2, 0., .1]]))
        for p in ({}, dict(scale=0), dict(scale=float("inf")), dict(path=[[1, 0, 0]]), dict(scale=2, first=3),
                  dict(path=[[1, 0, .2], [1, .3, 0]]), dict(path=[[.1, .2, 0]]), dict(scale=.5, pivot=[0, 1.2]),
                  dict(scale=.5, smooth=-1), dict(scale=.5, first=1, end=1), dict(scale=.5, pivot=[.5, float("nan")])):
            with self.subTest(p=p), self.assertRaises(ToolError):
                call("composite", dict(a, place=p), dry_run=True)
        for key, value in dict(masks=None, take=["dog"], grow=3, shots=[[0., 1.]], all=True).items():
            with self.assertRaises(ToolError):
                call("composite", dict(a, **{key: value}), dry_run=True)

    def test_copy_requires_one_source_query_and_a_bounded_interval(self):
        args = dict(original="src", edited="src", take=["bag"], place=dict(first=0, end=20, path=[[0, .25, 0]]))
        self.assertTrue(call("composite", args, dry_run=True)["dry_run"])
        for bad in [dict(edited="other"), dict(take=["bag", "cup"]), dict(masks="missing.npz"),
                    dict(place=dict(path=[[0, .25, 0]])), dict(take_edit=["hat"])]:
            with self.assertRaises(ToolError):
                call("composite", dict(args, **bad), dry_run=True)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "layer operations need OpenCV")
class Cutouts(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((6, 20, 32), bool)
        self.body[:, 5:11, 6:10] = True
        self.hole = np.zeros_like(self.body)
        self.hole[:, 3:15, 4:12] = True
        self.frame = np.full((*self.body.shape, 3), 7, np.uint8)
        self.frame[self.body] = [217, 14, 0]
        self.hold = np.zeros_like(self.body)
        self.plate = np.full_like(self.frame, 139)

    def place(self, **kw):
        return cutouts.apply(self.frame, self.plate, self.hole, self.body, self.hold, 1, 5, **kw)

    def test_mirror_reflects_the_cutout_but_leaves_the_hold_and_background_in_place(self):
        self.hold[:, 8, 23] = True
        self.frame[:, 5, 6] = [7, 17, 90]
        out, report = self.place(mirror=True)
        expected = self.frame.copy()
        expected[1:5, 3:15, 4:12] = 139
        expected[1:5, 5:11, 22:26] = self.frame[1:5, 5:11, 6:10][:, :, ::-1]
        expected[self.hold] = self.frame[self.hold]
        np.testing.assert_array_equal(out, expected)
        self.assertEqual(report["placed_frames"], 4)

    def test_shifted_pixels_only_on_selected_interval_and_behind_foreground(self):
        self.body[3] = False
        self.hold[:, :, 7] = self.hold[:, :, 18] = True
        self.body &= ~self.hold
        self.frame[self.hold] = 82
        out, report = self.place(path=[[1, 10/32, -.1], [3, 14/32, .1]])
        expected = self.frame.copy()
        for i, x, y in ((1, 16, 3), (2, 18, 5), (4, 20, 7)):
            expected[i, 3:15, 4:12] = 139
            expected[i, y:y+6, x:x+4] = [217, 14, 0]
            expected[i, y:y+6, x+1] = 7
        expected[self.hold] = 82
        np.testing.assert_array_equal(out, expected)
        self.assertEqual(report["no_track"]["examples"], [3])
        self.assertEqual(report["placed_frames"], 3)

    def test_shrink_keeps_ground_contact_and_premultiplied_subpixels(self):
        self.body[:, 5, 6] = False
        self.frame[:, 5, 6] = [0, 0, 255]
        out, _ = self.place(scale=.5, pivot=[.5, 1], smooth=3)
        self.assertEqual(out[2, 10, 8].tolist(), [217, 14, 0])
        self.assertEqual(out[2, 11, 8].tolist(), [139]*3)
        self.assertEqual(out[2, 8, 7].tolist(), [198, 45, 35])
        self.assertEqual(out[2, 7, 7].tolist(), [139]*3)

    def test_reduction_conserves_a_thin_shape_during_a_subpixel_pan(self):
        self.body[:, 6:10] = False
        self.frame[:] = 0
        self.frame[self.body] = 220
        self.plate[:] = 0
        out, _ = self.place(scale=.41, path=[[1, .12, 0], [4, .58, .13]])
        totals = out[1:5, :, :, 0].sum((1, 2))
        np.testing.assert_allclose(totals, .41**2 * 8 * 220, atol=4)

    def test_enlargement_clips_at_canvas_and_fully_hidden_targets_fail(self):
        out, report = self.place(scale=2., path=[[1, -.2, 0]])
        self.assertEqual(report["clipped"]["frames"], 4)
        self.assertEqual(out[2, 7, 0].tolist(), [217, 14, 0])
        np.testing.assert_array_equal(out[1:5, :, 12:], self.frame[1:5, :, 12:])
        out, _ = self.place(scale=1e12)
        self.assertEqual(out[3, -1, -1].tolist(), [217, 14, 0])
        with self.assertRaisesRegex(ValueError, "No visible"):
            self.place(path=[[1, 1, 0]])
        with self.assertRaisesRegex(ValueError, "No visible"):
            self.place(scale=.00001)

    def test_anchor_smoothing_does_not_cross_a_visibility_gap(self):
        boxes = np.array([[x, 5, width, 4] for x, width in [(1, 6), (2, 4), (0, 0), (18, 4), (19, 2)]])
        xy = cutouts._centres(boxes, np.array([.5, .5]), 10)
        np.testing.assert_allclose(xy[:, 0], [4., 4., 0., 20., 20.])
