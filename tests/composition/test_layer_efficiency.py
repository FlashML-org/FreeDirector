# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Small CPU checks for layer work avoided, exact sampling and independent query results."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from freedirector import layers
from freedirector.harness.composition import layertools as lt, removal
from freedirector.harness import timing
from freedirector.layers import flow

CV2 = importlib.util.find_spec("cv2") is not None


@unittest.skipUnless(CV2, "layer operations need OpenCV")
class Tracking(unittest.TestCase):
    def test_chain_matches_whole_float_frames_at_interpolation_ties_and_keeps_stop_views(self):
        rng = np.random.default_rng(81)
        frames = rng.integers(0, 256, (4, 72, 137, 3), np.uint8)[:, :, ::-1]
        blocked = np.zeros(frames.shape[:3], bool)
        blocked[2] = True
        f = np.zeros((3, 72, 137, 2), np.float32)
        f[:] = [1 / 64, -3 / 64]
        ys, xs = np.mgrid[28:50, 51:104].reshape(2, -1)
        with patch.object(flow, "_at", wraps=flow._at) as sample:
            (c, d, t, p), extra = flow._chain(frames, blocked, f, -f, 0, xs, ys, 1, 3, 1.5, finds=2, spacing=2)
        np.testing.assert_array_equal(t, np.broadcast_to([1, 3], t.shape))
        np.testing.assert_array_equal(extra[2], 0)
        for slot, i in enumerate((1, 3)):
            src = frames[i].astype(np.float32)
            x, y = xs.astype(np.float32) + i/64, ys.astype(np.float32) - 3*i/64
            np.testing.assert_array_equal(p[:, slot], np.stack((x, y), 1))
            rgb = flow._at(src, x, y)
            np.testing.assert_array_equal(c[:, slot], rgb)
            for k, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
                np.testing.assert_array_equal(d[:, slot, k], rgb - flow._at(src, x + dx, y + dy))
        masks = [call.args[0] for call in sample.call_args_list if call.kwargs.get("nearest")]
        self.assertTrue(masks and all(np.shares_memory(m, blocked) for m in masks))
        for call in sample.call_args_list:
            src = call.args[0]
            if src.ndim == 3 and src.shape[-1] == 3:
                self.assertLess(src.size, frames[0].size)

    def test_poisson_matches_stacked_neighbour_reduction_without_restacking(self):
        rng = np.random.default_rng(4)
        m = rng.random((32, 65)) > .23
        m[[0, -1]] = m[:, [0, -1]] = False
        guess = np.zeros((*m.shape, 3), np.float32)
        guess[m] = rng.normal(size=(m.sum(), 3))
        anchor, wt = rng.normal(size=guess.shape).astype(np.float32), rng.random(m.shape)
        diff = np.zeros((*m.shape, 4, 3), np.float32)
        # Zero gradients, fixed black boundary, irregular interior. Keep the
        # original stack and four-way sum as a reference for each CG step.
        index = np.full(m.shape, m.sum())
        index[m] = np.arange(m.sum())
        y, x = np.nonzero(m)
        nb = np.stack([index[y, x+1], index[y, x-1], index[y+1, x], index[y-1, x]], 1)

        def apply(v):
            return (4 + wt[m, None]) * v - np.vstack([v, np.zeros((1, 3))])[nb].sum(1)

        ref = guess[m].astype(np.float64)
        r = wt[m, None] * anchor[m] - apply(ref)
        p, rr = r.copy(), (r*r).sum(0)
        for _ in range(19):
            ap = apply(p)
            alpha = rr / np.maximum((p*ap).sum(0), 1e-12)
            ref += alpha * p
            r -= alpha * ap
            new = (r*r).sum(0)
            p = r + new / np.maximum(rr, 1e-12) * p
            rr = new
        with patch.object(np, "vstack", wraps=np.vstack) as stack:
            actual = flow._poisson(guess, diff, m, iters=19, tol=0, anchor=anchor, weight=wt)
        np.testing.assert_array_equal(actual[m], ref.astype(np.float32))
        np.testing.assert_array_equal(actual[~m], 0)
        stack.assert_not_called()

    def test_parallel_track_and_settle_match_separate_pass_and_preserve_wall_time(self):
        rng = np.random.default_rng(239)
        frames = rng.integers(0, 256, (6, 42, 67, 3), np.uint8)
        hole = np.zeros(frames.shape[:3], bool)
        for i in range(5):
            hole[i, 8:20, 7*i:7*i + 14] = True
        f = np.zeros((5, 42, 67, 2), np.float32)
        f[..., 0] = .375
        b = -f
        f.flags.writeable = b.flags.writeable = False
        fill, known, src = flow.track(frames, hole, hole, f, b, workers=1)
        snapshot = fill.copy()
        pair = flow.completed_flows(f, b, hole, carry=False)
        expected = flow.settled(fill, frames, hole, layers.grow(hole, 2), *pair, workers=1)
        np.testing.assert_array_equal(snapshot, fill)
        self.assertTrue(known.any() and np.all(src[known] >= 0))
        with timing.capture(), patch.object(lt, "_flows", return_value=(f, b)):
            actual, found, smooth = lt._moving_background(
                "track", frames, hole, hole, None, len(frames), "clip", None,
                flow="dis", parts=False, reach=0, aligned=False, steady=2, protect_frames=0)
            stages, phases = timing.seconds(), timing.parallel()
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(found, known)
        self.assertTrue(smooth)
        self.assertEqual(set(stages), {"background_track"})
        self.assertEqual(set(phases), {"track_complete", "track_exposure", "track_lamp",
                                       "track_setup", "track_frames", "track_settle"})
        self.assertGreater(phases["track_frames"], 0)
        self.assertLessEqual(sum(phases.values()), stages["background_track"] + .00001)

    def test_auto_plate_reuse_requires_unchanged_pixels_and_coverage(self):
        frames = np.full((5, 64, 112, 3), 106, np.uint8)
        obj = np.zeros(frames.shape[:3], bool)
        for i in range(5):
            obj[i, 23:32, 14*i+4:14*i+13] = True
        blank = np.zeros_like(obj)
        camera = np.repeat(np.eye(3)[None], 5, 0)
        camera[:, 0, 2] = np.arange(5)*2
        for carry, cast, calls in ((None, False, 1), (0, False, 1), (8, False, 2), (None, True, 2)):
            shadow = blank.copy()
            if cast:
                shadow[:, 32:42, 38:55] = True
            masks = removal.Selection(obj, obj, blank, None, None, shadow, None, [], "fill", None, [])
            draft = removal.Draft(frames)
            with (self.subTest(carry=carry, cast=cast), patch.object(layers, "motion", return_value=camera),
                  patch.object(layers, "plate", wraps=layers.plate) as plate,
                  patch.object(removal, "carried", return_value=np.roll(obj, 32, axis=2)),
                  patch.object(lt, "_save_plate", return_value=(None, None))):
                _, _, facts, _ = lt._remove_shot(draft, masks, frames, slice(0, 5), "key", blank[0], None,
                                                  None, "shot", camera="auto", grow=6, feet=0, carried=carry, steady=0)
                self.assertEqual(facts, dict(camera="moving", travel_px=8., misfit_share=0.))
                self.assertEqual(plate.call_count, calls)


class Detector:
    """A box-prompted tracker. Two different captions deliberately have the same box."""
    def __init__(self):
        self.singles, self.groups, self.seeds = [], [], []

    def result(self, q):
        if q == "absent":
            return np.empty((0, 4)), np.empty(0)
        x = {"bike": 8, "saddle": 8, "basket": 25, "person": 60}[q]
        return np.array([[x/96, 12/48, (x+14)/96, 32/48]]), np.array([.71 if q == "saddle" else .93])

    def boxes(self, image, query, threshold):
        self.singles.append((query, threshold))
        return self.result(query)

    def boxes_many(self, image, queries, threshold):
        self.groups.append((tuple(queries), threshold))
        return {q: self.result(q) for q in reversed(queries)}

    def masks(self, image, boxes):
        out = np.zeros((len(boxes), 48, 96), bool)
        for a, box in zip(out, boxes):
            x, y, r, b = np.rint(box * [96, 48, 96, 48]).astype(int)
            a[y:b, x:r] = True
        return out

    def video_masks(self, frames, start, boxes):
        self.seeds.append((int(start), boxes.tolist()))
        return np.repeat(self.masks(None, boxes), len(frames), axis=0)


@unittest.skipUnless(CV2, "layer operations need OpenCV")
class QueryGroups(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(lt, "_dir", return_value=str(self.root)))
        self.per = Detector()
        self.enterContext(patch.object(lt.T, "_perception", return_value=self.per))
        self.frames = np.zeros((4, 48, 96, 3), np.uint8)
        self.frames[:, 0, 0, 0] = np.arange(4)

    def test_boxes_many_dispatch_encodes_once_per_frame_with_separate_text_predictions(self):
        from collections import OrderedDict
        from freedirector.vision.measure import Perception, _FrameEncoder

        class Inputs(dict):
            def to(self, device):
                return self

        def process(images=None, text=None, **kwargs):
            row = Inputs()
            if images is not None:
                row.update(pixel_values=images, pixel_mask=object())
            if text is not None:
                row.update(input_ids=text)
            return row

        def predict(inputs, size, threshold, text_threshold):
            per._vision(inputs["pixel_values"], inputs["pixel_mask"])
            calls.append((inputs["input_ids"], threshold, text_threshold))
            return np.empty((0, 4)), np.empty(0)

        calls = []
        encoder = Mock(return_value=[object()])
        per = Perception.__new__(Perception)
        per.device, per.dm, per._detections = "cpu", Mock(training=False), OrderedDict()
        per.dp, per._vision, per._predict = process, _FrameEncoder(encoder), predict
        with patch.object(lt.T, "_perception", return_value=per):
            lt._instances("group", self.frames, "Bike", also=["basket", "bell.", "basket"])
            self.assertEqual(encoder.call_count, 4)
            self.assertEqual(calls, [(q, .3, .25) for q in ("bike.", "basket.", "bell.")]*4)
            per._detections.clear()
            encoder.reset_mock()
            calls.clear()
            with patch.object(lt.ENV.LAYER_BOXES_MANY, "value", 0):
                lt._instances("single", self.frames, "Bike", also=["basket", "bell.", "basket"])
            self.assertEqual(encoder.call_count, 12)
            self.assertEqual(calls, [(q, .3, .25) for q in ("bike.", "basket.", "bell.") for _ in range(4)])

    def test_same_frame_independent_captions_and_lazy_guard_match_single_calls(self):
        args = self.frames, "bike", None, ["saddle", "basket", "absent"]
        group = lt._instances("group", *args)
        self.assertEqual(self.per.groups, [(("bike", "saddle", "basket", "absent"), .3)]*4)
        self.assertEqual(self.per.singles, [("person", .3)]*4)
        self.assertEqual(len(self.per.seeds), 3)
        self.assertTrue(group[1][:, 12:32, 60:74].all())
        self.assertFalse((group[1] & group[0]).any())
        self.assertEqual(group[2]["riding"], ["saddle", "basket"])
        seeds = self.per.seeds.copy()
        self.per.seeds.clear()
        with patch.object(self.per, "boxes_many", None):
            single = lt._instances("single", *args)
        self.assertEqual(self.per.seeds, seeds)
        for a, b in zip(group[:2], single[:2]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(group[2], single[2])
        for q in ("bike", "saddle", "basket", "absent"):
            for a, b in zip(lt._detections("group", self.frames, q), lt._detections("single", self.frames, q)):
                for x, y in zip(a, b):
                    np.testing.assert_array_equal(x, y)
                    self.assertEqual(x.dtype, np.float64)

    def test_tracks_without_detections_and_partial_hits_do_not_trigger_extra_work(self):
        def select(key, also, **kwargs):
            return lt._instances(key, self.frames, "bike", also=also, others=False, **kwargs)

        select("a", None)
        self.assertEqual(self.per.singles, [("bike", .3)]*4)
        # Simulate a restored track cache with no corresponding detector files.
        for p in self.root.glob("det_*.npz"):
            p.rename(p.with_suffix(".offline"))
        self.per.singles.clear()
        lt._detections("a", self.frames, "basket")
        select("a", ["saddle", "saddle", "basket", "absent"])
        self.assertEqual(self.per.groups, [(("saddle", "absent"), .3)]*4)
        self.assertEqual(self.per.singles, [("basket", .3)]*4)
        with patch.object(lt.T, "_perception", side_effect=AssertionError("complete track cache")):
            select("a", ["saddle", "basket"])
        select("a", ["saddle"], box=[0, 0, .9, 1])
        self.assertEqual(self.per.singles[-4:], [("bike", .3)]*4)
        select("b", ["saddle"])
        self.assertEqual(self.per.groups[-4:], [(("bike", "saddle"), .3)]*4)

    def test_guard_only_group_waits_for_cache_and_missing_subject_never_asks_for_people(self):
        lt._instances("none", self.frames, "absent", also=["bike"])
        self.assertEqual(self.per.groups, [(("absent", "bike"), .3)]*4)
        self.assertFalse(self.per.singles)
        self.per.groups.clear()
        m = np.zeros(self.frames.shape[:3], bool)
        m[:, 12:32, 25:39] = True
        args = "guard", self.frames, ["person", "basket", "person"], m, m, m
        expected = lt._front(*args)
        self.assertTrue(expected[:, 12:32, 60:74].all())
        self.assertEqual(self.per.groups, [(("basket", "person"), .3)]*4)
        with patch.object(lt.T, "_perception", side_effect=AssertionError("cached guard")):
            np.testing.assert_array_equal(lt._front(*args), expected)
            self.assertFalse(lt._front("empty", self.frames, ["basket", "person"], m, m, np.zeros_like(m)).any())

    def test_unreadable_detection_retries_only_its_own_query(self):
        lt._detections("key", self.frames, "person")
        path, = self.root.glob("det_person_*.npz")
        path.write_bytes(b"truncated")
        self.per.singles.clear()
        rows = lt._detections("key", self.frames, "person")
        self.assertEqual(self.per.singles, [("person", .3)]*4)
        with patch.object(lt.T, "_perception", side_effect=AssertionError("repaired cache")):
            again = lt._detections("key", self.frames, "person")
        for (b, s), (boxes, scores) in zip(rows, again):
            np.testing.assert_array_equal(b, boxes)
            np.testing.assert_array_equal(s, scores)

    def test_failed_or_incomplete_group_retries_single_queries_and_never_loses_protection(self):
        many = self.per.boxes_many

        def flaky(image, queries, threshold):
            result = many(image, queries, threshold)
            if image.getpixel((0, 0))[0] == 2:
                if failure == "error":
                    raise RuntimeError("unsupported group")
                del result["person"]
            return result

        m = np.zeros(self.frames.shape[:3], bool)
        m[:, 12:32, 25:39] = True
        for failure in ("error", "missing"):
            self.per.singles.clear()
            with patch.object(self.per, "boxes_many", flaky):
                front = lt._front(failure, self.frames, ["person", "basket"], m, m, m)
            self.assertTrue(front[:, 12:32, 60:74].all())
            self.assertEqual(self.per.singles, [("basket", .3)]*4 + [("person", .3)]*4)
            self.assertEqual(len(self.per.groups), 3)
            self.per.groups.clear()

    def test_staging_limits_and_invalid_groups_publish_nothing(self):
        queries = ["bike", "person"]
        for cap, limit in [("_GROUP_BYTES", 319), ("_GROUP_ROWS", 7)]:
            with patch.object(lt, cap, limit):
                lt._detect_together("clip", self.frames, queries)
            self.assertFalse(list(self.root.glob("det_*")))
        with patch.object(self.per, "boxes_many") as many:
            lt._detect_together("clip", self.frames, [str(i) for i in range(17)])
            many.assert_not_called()
            for boxes, scores in (([[0, 0, .1, 1]], [np.nan]), ([[0, 0, -.2, 1]], [.8]),
                                  ([0., 0., .1, 1.], [.8]), ([[0, 0, .1, 1]], [.8, .4])):
                many.return_value = {"bike": self.per.result("bike"), "person": (boxes, scores)}
                lt._detect_together("clip", self.frames, queries)
                self.assertFalse(list(self.root.glob("det_*")))
            many.return_value = {q: self.per.result(q) for q in queries + ["absent"]}
            lt._detect_together("clip", self.frames, queries)
            self.assertFalse(list(self.root.glob("det_*")))
        with patch.object(self.per, "boxes", return_value=(np.zeros((1, 4)), [np.nan])):
            with self.assertRaises(lt.ToolError):
                lt._detections("clip", self.frames, "person")
        self.assertFalse(list(self.root.glob("det_*")))

    def test_corrupt_index_and_changed_input_are_cache_misses(self):
        def read():
            lt._detections("clip", self.frames, "person")
        read()
        path, = self.root.glob("det_*")
        b, s = self.per.result("person")
        for index, score in (([.5], s), ([4], s), ([0], [np.nan])):
            np.savez_compressed(path, frame=index, boxes=b, scores=score)
            self.per.singles.clear()
            read()
            read()
            self.assertEqual(len(self.per.singles), len(self.frames))
        self.per.singles.clear()
        self.frames[-1, -1, -1] = 1
        read()
        with patch.object(lt.ENV.LAYER_BOXES_MANY, "value", 0):
            read()
        self.assertEqual(len(self.per.singles), 2 * len(self.frames))
        args = "clip", self.frames, "person", None
        self.assertEqual(len({lt._track_path(*args, **opts)[0] for opts in
                              ({}, {"most": 2}, {"start": .7})}), 3)

    def test_concurrent_writers_publish_only_whole_entries(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        ready = Barrier(2)
        single = self.per.boxes

        def synchronized(image, query, threshold):
            if image.getpixel((0, 0))[0] == 0:
                ready.wait(timeout=10)
            return single(image, query, threshold)

        args = "clip", self.frames, "person"
        with patch.object(self.per, "boxes", synchronized), ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: lt._detections(*args), range(2)))
        with patch.object(lt.T, "_perception", side_effect=AssertionError("expected a hit")):
            results.append(lt._detections(*args))
        for rows in results:
            self.assertEqual(len(rows), len(self.frames))
            for row in rows:
                for got, want in zip(row, self.per.result("person")):
                    np.testing.assert_array_equal(got, want)

    def test_failed_cast_save_leaves_no_partial_entry(self):
        subject = np.zeros(self.frames.shape[:3], bool)
        args = "clip", self.frames, [], subject, 8

        def failed(path, **data):
            Path(path).write_bytes(b"partial")
            raise OSError("disk full")

        with patch.object(np, "savez_compressed", failed), self.assertRaises(OSError):
            lt._cast_seen(*args)
        self.assertFalse(list(self.root.glob("seen*.npz")))
        expected = lt._cast_seen(*args)
        with patch.object(lt.T, "_perception", side_effect=AssertionError("expected a hit")):
            for actual, first in zip(lt._cast_seen(*args), expected):
                np.testing.assert_array_equal(actual, first)
