# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Dry-run single-shot branch recipes against a padded import record."""
import json
import unittest
from unittest.mock import patch

from freedirector.harness import ToolError, call, client
from freedirector.harness.rendering import kinds
from freedirector.harness import tools
from freedirector.video_agent.workflow import subject


class SpatialActions(unittest.TestCase):
    def branch(self, action, target=None, shift=None, prompt=None):
        imported = dict(job=dict(kind="import", id="clip"), canvas=[640, 352, 56], tail_frames=9)
        frames = imported["canvas"][2] - imported["tail_frames"]
        args = subject.spatial_branch(action, " cup ", target, shift, frames)
        self.assertEqual(json.loads(json.dumps(args, allow_nan=False)), args)
        self.assertEqual(set(args), {"edits", "keep_audio"})
        inputs = dict(source="clip", prompt=prompt or target or "A cup", **args)
        with (patch.object(client, "record", side_effect={"clip": imported}.get),
              patch.object(tools, "_device", return_value=None)):
            job = call("branch", inputs, dry_run=True)["submit"]
        self.assertEqual(job["kind"], "branch")
        self.assertNotIn("flowedit", job)
        self.assertTrue(job["keep_audio"])
        edit, = job["edits"]
        self.assertEqual(job["start"], kinds.KINDS[action].settings["start"])
        detector = job["kinds"][edit["name"]]["object"]["detector"]
        self.assertEqual(detector["query"], "cup")
        self.assertEqual(detector["within"], [0, frames / tools.FPS])
        self.assertTrue(detector["track"])
        self.assertEqual(detector.get("all", False), action == "count")
        return edit

    def test_mirror_and_count_use_the_caption_without_phrase_steering(self):
        for action, target, op in (("mirror", None, "mirror"), ("mirror", "cup on the left", "mirror"),
                                   ("count", "three cups", "renoise")):
            with self.subTest(action=action, target=target):
                edit = self.branch(action, target)
                self.assertEqual(edit["state_ops"][0]["type"], op)
                self.assertFalse(edit.get("region_bias"))

    def test_duplicate_shifts_the_copy_and_optionally_steers_it(self):
        edit = self.branch("duplicate", "two cups", [-.25, 0], "There are two cups on the table.")
        op, = edit["state_ops"]
        self.assertEqual((op["type"], op["dx"]), ("duplicate", -.25))
        self.assertEqual(edit["mask"]["intersect"][0]["shift"], [0, -.25])
        self.assertEqual(edit["region_bias"][0]["phrase"], "two cups")
        self.assertFalse(self.branch("duplicate", shift=[.2, 0]).get("region_bias"))
        with self.assertRaisesRegex(ToolError, "not in the prompt"):
            self.branch("duplicate", "two cups", [.2, 0], "An empty table.")

    def test_reject_invalid_requests_before_import(self):
        for args in (("move", "cup", None, None, 47), ("mirror", " ", None, None, 47),
                     ("mirror", "cup", "", None, 47), ("count", "cup", None, None, 47),
                     ("count", "cup", " ", None, 47), ("count", "cup", 3, None, 47),
                     ("count", "cup", "three cups", [.2, 0], 47), ("mirror", "cup", None, [0, 0], 47)):
            with self.subTest(args=args), self.assertRaises(ToolError):
                subject.spatial_branch(*args)
        for frames in (0, -1, True, 1.5, None):
            with self.subTest(frames=frames), self.assertRaises(ToolError):
                subject.spatial_branch("mirror", "cup", frames=frames)

    def test_duplicate_requires_a_nonzero_horizontal_fraction(self):
        for shift in (None, [], [.2], [.2, 0, 0], [0, 0], [.2, .1], [1, 0], [-1, 0], [2, 0],
                      ["0.3", 0], [.2, False], [float("nan"), 0], [float("inf"), 0]):
            with self.subTest(shift=shift), self.assertRaisesRegex(ToolError, "shift"):
                subject.spatial_branch("duplicate", "cup", shift=shift, frames=47)
