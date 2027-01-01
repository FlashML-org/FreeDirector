# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Removal blend regressions on the working pixels, before lossy encoding."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from freedirector import layers
from freedirector.harness.composition import layertools, removal


@unittest.skipUnless(importlib.util.find_spec("cv2"), "the layer tools need OpenCV")
class PartialFill(unittest.TestCase):
    def setUp(self):
        self.clean = np.full((5, 96, 192, 3), 125, np.uint8)
        self.subject = np.zeros(self.clean.shape[:3], bool)
        for t in range(len(self.clean)):
            self.subject[t, 26:70, 34 + 12*t:106 + 12*t] = True

    def shot(self, level, *, steady=0, camera="flow"):
        frames = self.clean.copy()
        frames[self.subject] = level
        draft = removal.Draft(frames)
        empty = np.zeros_like(self.subject)
        masks = removal.Selection(self.subject, self.subject, empty, None, None, empty, None, [], "auto", None, [])
        layertools._remove_shot(
            draft, masks, frames, slice(0, len(frames)), "shot", empty[0], lambda: self.subject, None, "",
            camera=camera, grow=8, feet=0, carried=0, steady=steady, flow="dis", parts=False,
            reach=0, aligned=False, protect_frames=0)
        return draft

    def test_removed_colour_cannot_seed_the_blur_through_internal_flow_edges(self):
        # Real donor search and temporal smoothing. The moving block uncovers only
        # part of the wall; changing its colour should not change the repaired wall.
        with patch.object(layers.movers, "_paste", wraps=layers.movers._paste) as tone:
            dark, bright = self.shot(0, steady=3), self.shot(255, steady=3)
        matched = self.subject & ~dark.unknown
        gap = self.subject & dark.unknown
        self.assertTrue(matched.any((1, 2)).all() and gap.any((1, 2)).all())
        np.testing.assert_array_equal(bright.unknown, dark.unknown)
        np.testing.assert_array_equal(bright.video, dark.video)
        np.testing.assert_allclose(dark.video[matched], self.clean[matched], atol=1)
        self.assertLess(np.abs(dark.video[gap].astype(int) - 125).mean(), 3)
        tone.assert_not_called()  # flow never supplies exterior donors

    def test_moving_structure_is_preserved_right_up_to_unmatched_pixels(self):
        # A painted stripe moves down behind the occluder. Supply just the camera
        # translation, so this exercises seen, the real blend and inpainting together.
        camera = layers.identity(len(self.clean))
        for t, frame in enumerate(self.clean):
            frame[38 + 2*t:50 + 2*t] = (60, 92, 160)
            camera[t, 1, 2] = -2*t
        with patch.object(layers, "motion", return_value=camera):
            draft = self.shot(0)
        edge = self.subject & ~draft.unknown & layers.grow(draft.unknown, 1)
        self.assertTrue((edge & (self.clean[..., 0] == 60)).any((1, 2)).all())
        np.testing.assert_allclose(draft.video[edge], self.clean[edge], atol=1)
        np.testing.assert_array_equal(draft.video[~draft.hole], self.clean[~draft.hole])

    def test_plate_tone_is_still_read_when_there_is_exterior_evidence(self):
        plate = np.full_like(self.clean[0], 170, dtype=np.float32)
        known = np.ones(plate.shape[:2], bool)
        with patch.object(layers, "plate", return_value=(plate, known)), \
                patch.object(layertools, "_save_plate", return_value=(None, None)):
            draft = self.shot(0, camera="static")
        self.assertFalse(draft.unknown.any())
        np.testing.assert_allclose(draft.video[self.subject], self.clean[self.subject], atol=1)

    def test_partial_plate_without_a_tone_ring_keeps_its_valid_island(self):
        plate = self.clean[0].astype(np.float32)
        known = layers.grow(self.subject.all(0), -4)
        self.assertTrue(known.any())
        with patch.object(layers, "plate", return_value=(plate, known)), \
                patch.object(layertools, "_save_plate", return_value=(None, None)):
            draft = self.shot(255, camera="static")
        np.testing.assert_array_equal(draft.unknown, draft.hole & ~known)
        np.testing.assert_allclose(draft.video[:, known], self.clean[:, known], atol=1)

    def test_cropped_blend_matches_full_frame_even_at_borders_and_with_no_donors(self):
        frames = self.clean
        hole = self.subject.copy()
        hole[0, :12, :32] = True
        hole[1, -12:, -32:] = True
        donor = np.full_like(frames, (45, 180, 260), dtype=np.float32)
        known = hole.copy()
        known[-1] = False
        for rim in (True, False):
            out, missing = layers.remove(frames, hole, donor, known, poisson=False, rim=rim)
            np.testing.assert_array_equal(missing, hole & ~known)
            a = (layers.soft(hole, 1.5) * known if rim else layers.soft(known, 1.5))[..., None]
            fill = np.where(hole[..., None], donor, frames)
            expected = np.clip(a * fill + (1 - a) * frames, 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(out[~missing], expected[~missing])
