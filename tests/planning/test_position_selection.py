# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""CPU-only position checks with deterministic, frame-aware detector results."""
import unittest
from unittest.mock import patch

import numpy as np

from freedirector.harness.rendering import kinds
from freedirector.harness.verification import verify


class PositionSelection(unittest.TestCase):
    def measure(self, kind, before, after, *, at=(.2, .4, 0), shots=None, dx=.2):
        entry = dict(kind=kind, time=[0, 1], query="block", at=at, shots=shots)
        if kind == "move":
            entry["dx"] = dx
        seen = set()

        def movie(side, scene):
            frames = np.zeros((24, 40, 200, 3), np.uint8)
            for i, frame in enumerate(frames):
                frame[0, 0] = side, i, 0
                for j, x in enumerate(scene(i) if callable(scene) else scene):
                    col = round(x * 200)
                    frame[10:22, col - 4:col + 4, j % 3] = 200
            return frames

        def detect(_, frame, query, threshold=.35):
            side, i = map(int, frame[0, 0, :2])
            self.assertNotIn((side, i), seen)
            seen.add((side, i))
            scene = (before, after)[side]
            xs = scene(i) if callable(scene) else scene
            result = [[x-.02, .25, x+.02, .55] for x in xs]
            return result if (i+side) % 2 else result[::-1]

        with patch.object(verify, "boxes", detect):
            result = verify.checks(None, None, movie(0, before), movie(1, after), {"subject": {"entry": entry}}, None)
        return result["subject"], seen

    def test_selection_is_not_group_average(self):
        for kind, target in (("move", .4), ("mirror", .8)):
            for pin in ((.2, .4, 0), (.2, .4, .5)):
                result, seen = self.measure(kind, [.2, .5, .65], [target, .5, .65], at=pin)
                self.assertIs(result["met"], True, result)
                self.assertEqual((result["samples"], len(seen)), (8, 16))
            group, _ = self.measure(kind, [.2, .5, .65], [target, .5, .65], at=None)
            self.assertIs(group["met"], False)

    def test_wrong_object_ghost_occupied_and_missing_evidence(self):
        for kind, target in (("move", .4), ("mirror", .8)):
            for before, after in [
                ([.2, .55], [.2, .55]), ([.2, .55], [.2, target]),
                ([.2, .55], [.2, .55, target]), ([.2, target], [target]),
                ([.7], [target]), ([], []), ([.2], []),
            ]:
                result, _ = self.measure(kind, before, after)
                self.assertIn(result["met"], (False, None), result)
                if result["met"] is None:
                    self.assertTrue(result["why"])

    def test_noncontiguous_shots_skip_gap_and_reseed(self):
        def source(i):
            return [.2 if i < 9 else .65, .46]
        for kind in ("move", "mirror"):
            def dest(i):
                x = source(i)[0]
                return [x+.2 if kind == "move" else 1-x, .46]
            result, seen = self.measure(kind, source, dest, at=[[.2,.4,0],[.65,.4,.625]],
                                        shots=[[0,.375],[.625,1]])
            self.assertIs(result["met"], True, result)
            self.assertEqual(seen, {(side, i) for side in (0,1) for i in (0,3,6,15,18,21)})
            invalid, seen = self.measure(kind, source, dest, at=[.2,.4,.5], shots=[[0,.375],[.625,1]])
            self.assertIsNone(invalid["met"])
            self.assertFalse(seen)

    def test_cut_has_only_one_owner_in_mask_and_check(self):
        for kind in ("move", "mirror"):
            shots, pin = [[0,.5],[.5,1]], [.2,.4,.5]
            entry = dict(kind=kind, shots=shots, time=[0,1], at=pin, query="block")
            first, second = kinds._object(entry, {})["union"]
            self.assertNotIn("near", first["detector"])
            self.assertEqual(second["detector"]["near"], pin)
            a = lambda i: [.2] if i < 12 else [.2,.55]
            b = lambda i: ([.4] if kind=="move" else [.8]) + ([] if i < 12 else [.55])
            result, seen = self.measure(kind, a, b, at=pin, shots=shots)
            self.assertIs(result["met"], True, result)
            self.assertEqual(len(seen), 16)

    def test_repeated_pins_share_detections(self):
        for kind, x in (("move", .4), ("mirror", .8)):
            result, seen = self.measure(kind, [.2,.55], [x,.55],
                                        at=[[.2,.4,0],[.2,.4,10/24],[.2,.4,.5]])
            self.assertIs(result["met"], True, result)
            self.assertEqual(result["samples"], 8)
            self.assertEqual(len(seen), 17)  # One off-grid source anchor, no repeated detection.
            self.assertIn((0,10), seen)

    def test_negative_shift_and_moving_subject(self):
        a = lambda i: [.7-i/200, .28]
        b = lambda i: [.5-i/200, .28]
        result, _ = self.measure("move", a, b, at=[.64,.4,.5], dx=-.2)
        self.assertEqual((result["met"],result["shift"]), (True,-.2))

    def test_multiple_selected_subjects_leave_a_neighbour_alone(self):
        for kind, after in (("move", [.4,.65,.75]), ("mirror", [.8,.55,.75])):
            result, _ = self.measure(kind, [.2,.45,.75], after, at=[[.2,.4,0],[.45,.4,.5]])
            self.assertIs(result["met"], True, result)

    def test_ambiguous_pin_is_not_resolved_by_box_order(self):
        for kind in ("move", "mirror"):
            result, _ = self.measure(kind, [.375,.625], [.575,.625], at=[.5,.4,0])
            self.assertIsNone(result["met"])
            self.assertTrue(result["why"])

    def test_equal_distances_and_areas_must_not_break_ties_by_roundoff(self):
        for kind, target in (("move", .45), ("mirror", .75)):
            for before in ([.15, .25], [.25, .15]):
                with self.subTest(kind=kind, before=before):
                    result, seen = self.measure(kind, before, [.15, target], at=[.2, .4, 0])
                    self.assertIsNone(result["met"], result)
                    self.assertIn("ambiguous", result["why"])
                    self.assertEqual(seen, {(0, 0)})
            # An unambiguous pin on the same pair still receives credit.
            result, _ = self.measure(kind, [.15, .25], [.15, target], at=[.21, .4, 0])
            self.assertIs(result["met"], True, result)

        # Equal areas computed by subtracting different decimal endpoints.
        overlapping = [[.1, .2, .3, .6], [.2, .2, .4, .6]]
        entry = dict(kind="move", time=[0, 1], query="block", at=[.25, .4, 0], dx=.2)
        with patch.object(verify, "boxes", return_value=overlapping) as detect:
            result = verify.check_move(None, [None]*24, [None]*24, entry)
        self.assertIsNone(result["met"])
        self.assertIn("ambiguous", result["why"])
        self.assertEqual(detect.call_count, 1)
