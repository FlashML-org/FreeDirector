# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""CPU regressions for independent motion measurements and protected instances."""
import contextlib
import unittest
from unittest import mock

import numpy as np
import torch

from freedirector.vision import measure, regions
from freedirector.harness.verification import verify


class Predictor:
    """A separate SAM-like session per request. Red pixels are the tracked object."""

    def __init__(self):
        self.model = torch.nn.Linear(1, 1).eval()
        self.model.world_size = 1
        self.starts = self.closes = 0
        self.omit = self.fail = None

    def handle_request(self, request):
        if request["type"] == "start_session":
            self.starts += 1
            self.frames = request["resource_path"]
            return {"session_id": self.starts}
        if request["type"] == "close_session":
            self.closes += 1
            del self.frames
            if self.fail == "close":
                raise RuntimeError("close")

    def handle_stream_request(self, request):
        at = request["start_frame_index"]
        forward = request["propagation_direction"] == "forward"
        for i in range(at, len(self.frames)) if forward else range(at, -1, -1):
            if i != self.omit:
                mask = np.asarray(self.frames[i])[..., 0] != 0
                yield dict(frame_index=i, outputs=dict(out_binary_masks=mask[None]))
        if not forward and self.fail == "stream":
            raise RuntimeError("stream")


def perception():
    per = measure.Perception.__new__(measure.Perception)
    per.sam3 = measure.Sam3("cpu")
    per.sam3._scope = contextlib.nullcontext
    per.sam3.video = Predictor()
    per.boxes = mock.Mock(return_value=(np.zeros((0, 4)), np.zeros(0)))
    return per


class PointTracks(unittest.TestCase):
    def setUp(self):
        self.per = perception()
        self.sam = self.per.sam3
        self.video = self.sam.video
        self.frames = np.zeros((5, 7, 11, 3), np.uint8)
        self.frames[:, 2:5, 3:8, 0] = 1

    def follow(self, frames=None, at=2, x=.1, y=.5):
        return self.per.video_masks(self.frames if frames is None else frames, at,
                                    [[x, .2, .9, .8]], [[.4, y]])

    def test_checks_recompute_agreement_and_measure_each_new_candidate(self):
        take = np.zeros((17, 64, 64, 3), np.uint8)
        take[:, 16:48, 16:48, 0] = 1
        kept = take.copy()
        kept[:, 0, 0, 2] = 3
        moved = np.roll(kept, 16, axis=2)
        cells = np.zeros((5, 4, 4), bool)
        cells[:, 1:3, 1:3] = True
        entry = dict(kind="look", time=[0, len(take)/24])

        def check(per):
            return [verify.check_motion(per, take.copy(), run, entry, cells) for run in (kept, moved)]

        uncached = perception()
        uncached.sam3.POINT_BYTES = 0
        expected = check(uncached)
        self.assertEqual([v["met"] for v in expected], [True, False])
        with mock.patch.object(verify, "agreement", wraps=verify.agreement) as agreement:
            self.assertEqual(check(self.per), expected)
            self.assertEqual(agreement.call_count, 2)
        self.assertEqual(self.per.boxes.call_count, 2)
        self.assertEqual((uncached.sam3.video.starts, self.video.starts, self.video.closes), (4, 3, 3))
        # Losing the source at the seed must still give "unknown", not a cached pass.
        take[:] = 0
        self.assertIsNone(verify.check_motion(self.per, take, kept, entry, cells)["met"])
        self.assertEqual(self.video.starts, 4)

    def test_full_rgb_shape_prompt_and_frame_match_and_results_are_private(self):
        expected = self.frames[..., 0] > 0
        first = self.follow()
        first[:] = False
        again = self.follow(self.frames.copy())
        np.testing.assert_array_equal(again, expected)
        again[:] = False
        np.testing.assert_array_equal(self.follow(), expected)
        self.assertEqual(self.video.starts, 1)
        self.follow(at=3)
        self.follow(x=.1 + 1e-12)
        self.follow(y=.5 + 1e-12)
        self.follow(self.frames.reshape(5, 11, 7, 3))
        self.frames[-1, -1, -1, -1] = 1
        self.follow()
        self.frames[-1, -1, -1, 0] = 1
        self.assertTrue(self.follow()[-1, -1, -1])
        self.assertEqual(self.video.starts, 7)

    def test_predictor_weight_and_precision_changes_do_not_hit(self):
        self.follow()
        with torch.no_grad():
            self.video.model.weight.add_(1)
        self.follow()
        self.video.model = Predictor().model
        self.follow()
        deterministic = torch.backends.cudnn.deterministic
        try:
            torch.backends.cudnn.deterministic = not deterministic
            self.follow()
        finally:
            torch.backends.cudnn.deterministic = deterministic
        self.assertEqual(self.video.starts, 4)
        self.sam.video = Predictor()
        self.sam.video.model = self.video.model
        self.follow()
        self.assertEqual(self.sam.video.starts, 1)

    def test_bypass_training_autocast_multi_box_and_box_only(self):
        self.follow()
        self.video.model.train()
        self.follow()
        self.video.model.eval()
        with torch.autocast("cpu"):
            self.follow()
        boxes = [[.1, .2, .9, .8]]
        for _ in range(2):
            self.per.video_masks(self.frames, 2, boxes)
            self.per.video_masks(self.frames, 2, boxes * 2, [[.4, .5]] * 2)
        self.assertEqual(self.video.starts, 7)
        self.assertEqual(len(self.sam._point_tracks), 1)

    def test_unsupported_contexts_and_cache_allocation_failure_use_the_live_result(self):
        expected = self.frames[..., 0] != 0
        with mock.patch.object(np, "packbits", side_effect=MemoryError):
            np.testing.assert_array_equal(self.follow(), expected)
        self.assertFalse(self.sam._point_tracks)
        self.follow()
        self.video.model.world_size = 2
        self.follow()
        self.video.model.world_size = 1
        self.follow(self.frames[:, :, ::-1])  # symmetric pixels but unsupported strides
        with torch.inference_mode():
            self.video.model.register_buffer("unversioned", torch.ones(1))
        for _ in range(2):
            np.testing.assert_array_equal(self.follow(), expected)
        self.assertEqual(self.video.starts, 6)

    def test_partial_failed_and_unanchored_streams_are_not_published(self):
        for self.video.fail in ("stream", "close"):
            with self.assertRaisesRegex(RuntimeError, self.video.fail):
                self.follow()
        self.video.fail = None
        self.video.omit = 4
        self.assertFalse(self.follow()[-1].any())
        self.video.omit = None
        no_seed = self.frames.copy()
        no_seed[2] = 0
        self.follow(no_seed)
        self.assertFalse(self.sam._point_tracks)
        self.assertTrue(self.follow()[-1].any())
        self.assertEqual((self.video.starts, self.video.closes), (5, 5))

    def test_byte_and_entry_bounds_evict_the_least_recent_shot(self):
        size = np.packbits(self.frames[..., 0]).nbytes
        for limit, budget in [(2, 10*size), (8, 2*size)]:
            self.per = perception()
            sam = self.per.sam3
            sam.POINT_TRACKS, sam.POINT_BYTES = limit, budget
            for at in (0, 1, 0, 2, 0, 1):
                self.follow(at=at)
            self.assertEqual(sam.video.starts, 4)
            self.assertEqual(sum(p.nbytes for p in sam._point_tracks.values()), 2*size)
            for _ in range(2):
                self.follow(np.repeat(self.frames, 11, axis=0))
            self.assertEqual((sam.video.starts, len(sam._point_tracks)), (6, 2))


def original_guard(masks, target, at=None):
    out = np.zeros(target.shape, bool)
    for m in masks:
        same = (m & target).sum() >= 0.5 * (m | target).sum()
        if not same and at is not None and 0 <= at < len(target):
            a, b = m[at], target[at]
            same = bool((a | b).any()) and (a & b).sum() >= 0.5 * (a | b).sum()
        if not same:
            out |= m & ~target if target.any() and (m & target).sum() >= regions.HOLDS * target.sum() else m
    return out


class GuardOverlap(unittest.TestCase):
    def test_half_union_half_owner_empty_anchor_and_drift(self):
        target = np.zeros((3, 5, 8), bool)
        target[1:, 1:3, 2:6] = True
        half = target.copy()
        half[:, :, 4:] = False
        owner = half.copy()
        owner[:, 3:] = True
        drift = target.copy()
        drift[2] = True
        rng = np.random.default_rng(942)
        for at in (None, -1, 0, 1, 2, 3):
            for masks in ([], [half], [owner], [drift], [owner, drift], rng.random((4, *target.shape)) < .4):
                for subject in (target, np.zeros_like(target)):
                    np.testing.assert_array_equal(regions.not_target(iter(masks), subject, at),
                                                  original_guard(masks, subject, at))
