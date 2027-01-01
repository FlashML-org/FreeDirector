# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
import unittest
from unittest.mock import patch

import numpy as np

from freedirector.harness.composition import chains
from freedirector.harness import client, tools
from freedirector.harness.verification import verify


class VisibleRemoval(unittest.TestCase):
    def check(self, tail, shots=None, point=0, visible_residual=False):
        rec = dict(job=dict(kind="import", id="clip"), canvas=[64, 32, 39], tail_frames=tail)
        src = np.ones((39, 32, 64, 3), dtype=np.uint8)
        edited = src.copy()
        edited[:24] = int(visible_residual)

        def checks(video, source, kinds):
            return dict(gone=verify.check_remove(None, src, edited, kinds["gone"]["entry"]))

        def detect(per, frame, *args):
            return [[.2, .3, .6, .7]] if frame.any() else []

        with (patch.object(client, "record", return_value=rec), patch.object(tools, "_checks_of", checks),
              patch.object(verify, "boxes", detect),
              patch.object(verify, "_drawn_back", side_effect=lambda per, frame, boxes, *args: bool(boxes))):
            return chains._gone("clip", "out", "sign", [[.4, .5, point]], shots, 39)

    def test_hidden_return_cannot_override_visible_result(self):
        self.assertFalse(self.check(0)["met"])
        visible = self.check(15)
        self.assertTrue(visible["met"])
        self.assertLess(visible["changed_around_worst"]["t"], 1)
        self.assertFalse(self.check(15, visible_residual=True)["met"])

    def test_shot_intersection_and_hidden_pins(self):
        self.assertTrue(self.check(15, [[0, 1.5]])["met"])
        self.assertIsNone(self.check(15, [[1, 1.5]], point=1.2)["met"])
        self.assertIsNone(self.check(15, point=1.2)["met"])
