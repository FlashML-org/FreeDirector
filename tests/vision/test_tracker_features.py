# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Small CPU stand-in for the image-only part of the SAM 3.1 multiplex tracker."""
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from freedirector.vision.tracker_features import TrackerFeatures


class Nested:
    def __init__(self, tensors, mask):
        self.tensors, self.mask = tensors, mask


class Sam3MultiplexTrackingWithInteractivity:
    world_size = 1
    training = False
    calls = 0
    offset = 0

    def _prepare_backbone_feats(self, inference_state, frame_idx, reverse):
        self.calls += 1
        image = inference_state["input_batch"].img_batch.tensors[frame_idx]
        features = {}
        for index, name in enumerate(("interactive", "sam2_backbone_out")):
            t = image + index
            features[name] = dict(vision_features=t, vision_mask=None, backbone_fpn=[Nested(t, None)],
                                  vision_pos_enc=[torch.ones_like(t) + self.offset])
        inference_state["feature_cache"][frame_idx] = image, features


class Features(unittest.TestCase):
    def setUp(self):
        self.cache = TrackerFeatures(2048)
        self.predictor = SimpleNamespace(model=Sam3MultiplexTrackingWithInteractivity())
        self.model = self.predictor.model
        self.frames = np.arange(72, dtype=np.uint8).reshape(3, 2, 4, 3)

    def state(self, text="empty"):
        batch = SimpleNamespace(find_text_batch=[text], img_batch=Nested(torch.from_numpy(self.frames), None))
        return dict(input_batch=batch, num_frames=3, per_frame_geometric_prompt=[None]*3, feature_cache={})

    def prepare(self, i=1, reverse=False, state=None):
        state = self.state() if state is None else state
        with self.cache.tracking(self.predictor, self.frames):
            self.model._prepare_backbone_feats(state, i, reverse)
        return state["feature_cache"][i][1]

    def test_independent_state_and_images_in_both_directions(self):
        for reverse in (True, False):
            picked = self.prepare(reverse=reverse)
            picked["interactive"]["vision_features"].zero_()
            picked["sam2_backbone_out"]["vision_pos_enc"][0].zero_()
            state = self.state()
            state["feature_cache"].update({0: True, 2: True, "text": "own session"})
            result = self.prepare(reverse=reverse, state=state)
            self.assertEqual(state["feature_cache"]["text"], "own session")
            self.assertNotIn(2 if reverse else 0, state["feature_cache"])
            for n, branch in enumerate(result.values()):
                self.assertIs(branch["vision_features"], branch["backbone_fpn"][0].tensors)
                np.testing.assert_array_equal(branch["vision_features"].numpy(), self.frames[1] + n)
                self.assertTrue(branch["vision_pos_enc"][0].all())
        self.assertEqual(self.model.calls, 1)
        self.assertNotIn("_prepare_backbone_feats", vars(self.model))
        self.assertEqual(self.cache.used, 4*24)

    def test_changed_pixels_prompt_or_unsupported_tracking_cannot_hit(self):
        self.prepare()
        self.prepare(state=self.state("changed"))
        state = self.state()
        state["per_frame_geometric_prompt"][1] = True
        self.prepare(state=state)
        self.frames[-1, 1, 0, 0] ^= 1
        self.prepare()
        self.model.world_size = 2
        self.prepare()
        self.assertEqual(self.model.calls, 5)

    def test_alternating_shots_share_the_budget_and_evict_the_least_recent(self):
        self.cache = TrackerFeatures(384)
        original = self.frames.copy()

        def shot(offset):
            self.frames = original + offset
            for i in range(3):
                value = self.prepare(i)["interactive"]["vision_features"]
                self.assertTrue(torch.equal(value, torch.from_numpy(self.frames[i])))
                self.assertLessEqual(self.cache.used, self.cache.budget)

        shot(0)
        shot(3)
        self.assertEqual(self.cache.used, 384)
        shot(0)
        self.assertEqual(self.model.calls, 6)
        shot(7)
        shot(0)
        self.assertEqual(self.model.calls, 9)
        shot(3)
        self.assertEqual(self.model.calls, 12)
        self.cache.clear()
        self.assertFalse(self.cache.previous)
        self.assertFalse(self.cache.rows)
        self.assertEqual(self.cache.used, 0)

    def test_oversize_miss_retains_a_smaller_cached_shot(self):
        self.cache = TrackerFeatures(192)
        original = self.frames
        self.prepare()
        self.frames = np.concatenate([original, original])
        self.prepare()
        self.assertFalse(self.cache.rows)
        self.assertEqual(self.cache.used, 96)
        self.frames = original
        self.prepare()
        self.assertEqual(self.model.calls, 2)

    def test_changed_positions_in_one_shot_do_not_invalidate_other_shots(self):
        original = self.frames
        self.prepare()
        self.frames = self.frames + 3
        self.prepare()
        self.model.offset = 1
        self.prepare(2)
        self.assertFalse(self.cache.rows)
        self.model.offset = 0
        self.frames = original
        self.prepare()
        self.assertEqual(self.model.calls, 3)
        self.assertEqual(self.cache.used, 96)

    def test_budget_and_changing_positions_fall_back_to_normal_tracking(self):
        self.cache = TrackerFeatures(1)
        self.prepare()
        self.assertFalse(self.cache.rows)
        self.assertEqual(self.cache.used, 0)
        self.cache = TrackerFeatures(2048)
        self.prepare(0)
        self.model.offset = 1
        result = self.prepare(2)
        self.assertEqual(result["interactive"]["vision_pos_enc"][0].min().item(), 2)
        self.assertFalse(self.cache.rows)

    def test_clip_that_cannot_fit_never_copies_a_partial_pyramid(self):
        # Two positions once, two maps per frame. A single row fits in 96
        # bytes, but the full three-frame stack needs 192.
        self.cache = TrackerFeatures(191)
        with mock.patch.object(torch.Tensor, "to", side_effect=AssertionError("unexpected copy")):
            self.prepare()
            self.prepare()
        self.assertEqual(self.cache.used, 0)
        self.cache = TrackerFeatures(192)
        for i in range(3):
            self.prepare(i)
        self.assertEqual(self.cache.used, self.cache.budget)
        self.assertEqual(len(self.cache.rows), 3)

    def test_cache_copy_can_run_out_of_memory_without_losing_a_frame(self):
        expected = self.prepare()["interactive"]["vision_features"]
        for method in ("_restore", "_store"):
            with mock.patch.object(self.cache, method, side_effect=torch.cuda.OutOfMemoryError()):
                self.assertTrue(torch.equal(expected, self.prepare()["interactive"]["vision_features"]))
                self.assertEqual(self.cache.used, 0)
        self.assertEqual(self.model.calls, 3)

    def test_instance_override_is_restored_on_failure(self):
        original = self.model._prepare_backbone_feats
        self.model._prepare_backbone_feats = original
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with self.cache.tracking(self.predictor, self.frames):
                raise RuntimeError("interrupted")
        self.assertIs(self.model._prepare_backbone_feats, original)
