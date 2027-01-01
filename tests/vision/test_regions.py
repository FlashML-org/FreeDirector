# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Tracked detector masks (freedirector.vision.regions, track), with a stand-in detector and tracker on synthetic takes (no
model needed).

    python -m unittest tests.vision.test_regions
"""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from freedirector.vision import regions
from freedirector.codecs import viz

H, W, FRAMES = 64, 128, 124                       # latent grid [37, 4, 8]: 16 px cells


class Concepts(unittest.TestCase):
    def test_absence_does_not_trigger_a_different_text_query(self):
        frames = np.zeros((4, H, W, 3), np.uint8)
        per = mock.Mock()
        per.sam3.text_masks.return_value = np.zeros(frames.shape[:3], bool)
        query = "small brass handle on the left"
        self.assertFalse(regions.concept_masks(per, frames, query).any())
        per.sam3.text_masks.assert_called_once_with(frames, query, all=False)
        per.video_masks.assert_not_called()

    def test_prefix_needs_an_interior_anchor_and_agreement_with_the_original_part(self):
        frames = np.zeros((4, H, W, 3), np.uint8)
        part = np.zeros(frames.shape[:3], bool)
        part[:, 15:32, 8:56] = True
        seen = part.copy()
        seen[:2] = False
        per = mock.Mock()
        per.sam3.text_masks.side_effect = [seen.copy(), seen.copy(), seen.copy()]
        per.video_masks.return_value = part[:3]
        np.testing.assert_array_equal(regions.concept_masks(per, frames, "blue work shirt"), part)
        self.assertEqual(per.sam3.text_masks.call_args.args[1], "blue work shirt")
        per.video_masks.return_value = np.ones_like(part[:3])
        np.testing.assert_array_equal(regions.concept_masks(per, frames, "shirt"), seen)
        np.testing.assert_array_equal(regions.concept_masks(per, frames, "shirt", all=True), seen)
        seen[2:, :, 0] = True
        per.sam3.text_masks.side_effect = [seen]
        np.testing.assert_array_equal(regions.concept_masks(per, frames, "shirt"), seen)
        self.assertEqual(per.video_masks.call_count, 2)


def dog_x(i):
    """The dog's left edge in frame i: 2 px a frame to the right, from 0 until it reaches 112."""
    return min(112, 2 * i)


def take(background=0, row=0):
    """FRAMES frames: a 16 px "dog" (pixels at 255) running right along a row of 16 px cells, over a flat
    background."""
    frames = np.full((FRAMES, H, W, 3), background, np.uint8)
    for i in range(FRAMES):
        frames[i, 16 * row:16 * row + 16, dog_x(i):dog_x(i) + 16] = 255
    return frames


class Stand_in:
    """Grounding DINO, SAM 2.1 and its video tracker for flat synthetic frames: a "dog" is the pixels near
    255; a box is their bounding box, a mask the box, and the tracker follows those pixels exactly."""
    LEVELS = {"dog": (230, 256)}

    def __init__(self):
        self.calls, self.seeds = 0, []

    def boxes(self, image, query, threshold=0.35):
        self.calls += 1
        lo, hi = self.LEVELS.get(query, (0, 0))
        level = np.asarray(image)[..., 0]
        a = (level >= lo) & (level < hi)
        if not a.any():
            return np.zeros((0, 4)), np.zeros(0)
        ys, xs = np.nonzero(a)
        return np.array([[xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H]]), np.ones(1)

    def masks(self, image, boxes):
        out = np.zeros((len(boxes), H, W), bool)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            out[i, round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)] = True
        return out

    def video_masks(self, frames, frame_idx, boxes):
        self.seeds.append(frame_idx)
        lo, hi = self.LEVELS["dog"]
        return (frames[..., 0] >= lo) & (frames[..., 0] < hi)


class Losing(Stand_in):
    """A tracker that loses the dog in video frames 40-59, as SAM 3.1's lost a cook's forearm lifting a board."""

    def video_masks(self, frames, frame_idx, boxes):
        out = super().video_masks(frames, frame_idx, boxes)
        out[40:60] = False
        return out


class Hue(unittest.TestCase):
    def test_lab_hue_crossing_zero_and_its_complement(self):
        rgb = np.array([[[238, 60, 180], [255, 0, 80], [60, 148, 80], [120, 120, 120]]], np.uint8)
        for pair, selected in [([330, 35], [1, 1, 0, 0]), ("35,330", [0, 0, 1, 0])]:
            np.testing.assert_array_equal(regions.hue_mask(rgb, regions.options(hue=pair)), [selected])


class Track(unittest.TestCase):
    def test_region_grid_is_published_last_and_timed(self):
        from freedirector.harness import timing
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(viz, "read_video", return_value=take()):
            path = os.path.join(folder, "target.pt")
            save = torch.save

            def interrupted(mask, temp):
                if temp.endswith("_guard.pt"):
                    return save(mask, temp)
                with open(temp, "wb") as stream:
                    stream.write(b"unfinished")
                raise OSError("disk")

            with mock.patch.object(torch, "save", side_effect=interrupted), \
                    self.assertRaisesRegex(OSError, "disk"):
                regions.make(Stand_in(), "file", path, "dog", track=True, fill=True)
            self.assertFalse(os.path.exists(path))
            with timing.capture():
                regions.make(Stand_in(), "file", path, "dog", track=True, fill=True, _stage=timing.stage)
                stages = timing.seconds()
            for name in ("track_pixels", "region_grid", "frame_masks", "load_frames", "store_region"):
                self.assertIn(name, stages)
            for suffix in (".pt", "_guard.pt", "_px.npz", ".png"):
                self.assertTrue(os.path.exists(path[:-3] + suffix))

    def test_fill_adds_what_the_tracker_lost_on_each_latent_frames_middle_frame(self):

        frames, opts = take(), dict(pixels=True, grid="latent", dilate=0, track=True)
        lost, _, px = regions.region_masks(Losing(), frames, "dog", **opts)
        filled, _, fpx = regions.region_masks(Losing(), frames, "dog", fill=True, **opts)
        whole, _ = regions.region_masks(Stand_in(), frames, "dog", grid="latent", dilate=0, track=True)
        own = viz.latent_frames(FRAMES, lost.shape[0])
        gone = [f for f, fr in enumerate(own) if set(fr) <= set(range(40, 60))]   # latent frames 11-14
        self.assertTrue(gone and not lost[gone].any())
        self.assertTrue(all(filled[f].any() for f in gone))
        self.assertTrue(bool((filled | lost).eq(filled).all()) and bool((filled | whole).eq(whole).all()))
        middle = own[gone[0]][len(own[gone[0]]) // 2]
        self.assertTrue(fpx[middle].any() and not px[middle].any())
        self.assertFalse(fpx[middle + 1].any())                                    # the detector looks there only

    def test_fill_needs_track_and_not_near(self):
        with self.assertRaisesRegex(ValueError, "give track too"):
            regions.region_masks(Stand_in(), take(), "dog", fill=True)
        with self.assertRaisesRegex(ValueError, "not near's one"):
            regions.region_masks(Stand_in(), take(), "dog", track=True, fill=True, near=[0.5, 0.5, 1.0])

    def test_a_latent_frame_takes_the_frames_it_decodes(self):
        """The per-frame detector looks at one video frame per latent frame: a moving subject's other
        frames fall outside its cells. Tracked, a latent frame is the union of the frames it decodes (a VAE chunk
        of 17 frames: the first alone, then 4 each)."""
        frames = take()
        tracked, _ = regions.region_masks(Stand_in(), frames, "dog", grid="latent", dilate=0, track=True)
        one, _ = regions.region_masks(Stand_in(), frames, "dog", grid="latent", dilate=0)
        own = viz.latent_frames(FRAMES, tracked.shape[0])
        dog = torch.from_numpy(take()[..., 0] > 0).float()
        union = torch.stack([dog[fr].amax(0) for fr in own])[:, None]
        self.assertTrue(torch.equal(tracked, F.adaptive_avg_pool2d(union, tracked.shape[1:])[:, 0] >= 0.2))
        self.assertGreater(int(tracked.sum()), int(one.sum()))
        self.assertTrue(bool((tracked | one).eq(tracked).all()))

    def test_the_tracker_starts_once_from_the_detectors_looks(self):
        per = Stand_in()
        regions.region_masks(per, take(), "dog", grid="latent", track=True)
        self.assertEqual(len(per.seeds), 1)
        self.assertEqual(per.seeds[0] % regions.SEED_EVERY, 0)
        self.assertEqual(per.calls, len(range(0, FRAMES, regions.SEED_EVERY)))

    def test_within_looks_only_at_its_frames(self):
        """One shot of a take: the detector and the tracker see the frames from t0 to just before t1 (a shot's end
        is the next shot's start), and a latent frame has cells only when most of the frames it decodes are in
        them: latent 7 decodes frames 22-25, two of them in, so it stays empty; 8-17 decode frames 26-59."""
        within = [1.0, 2.5]
        self.assertEqual(regions.frame_span(within, FRAMES), (24, 60))
        mask, _, px = regions.region_masks(Stand_in(), take(), "dog", pixels=True, grid="latent", dilate=0,
                                           track=True, within=within)
        self.assertTrue(px[24:60].any(axis=(1, 2)).all())
        self.assertFalse(px[:24].any() or px[60:].any())
        one, _ = regions.region_masks(Stand_in(), take(), "dog", grid="latent", dilate=0, within=within)
        inside = [8 <= f <= 17 for f in range(mask.shape[0])]
        for m in (mask, one):
            self.assertEqual(m.flatten(1).any(1).tolist(), inside)


class LatentTime(unittest.TestCase):
    def test_a_latent_frame_at_a_cut_goes_with_the_shot_holding_most_of_its_frames(self):

        own = viz.latent_frames(481, 142)
        self.assertEqual((own[57], own[58], own[55]), ([192, 193, 194, 195], [196, 197, 198, 199], [187]))
        self.assertEqual(sorted(i for fr in own for i in fr), list(range(481)))
        inside = viz.latents_in(8.125, 9.25, 481, 142)
        self.assertEqual((inside[57], inside[58]), (False, True))
        self.assertAlmostEqual(viz.latent_seconds(481, 142)[57], 193.5 / 24)

    def test_nothing_found_is_an_empty_mask(self):
        per = Stand_in()
        mask, guard, px = regions.region_masks(per, take(), "cat", pixels=True, grid="latent", track=True)
        self.assertEqual((int(mask.sum()), int(guard.sum()), int(px.sum()), per.seeds), (0, 0, 0, []))

    def test_pixels_round_trip(self):
        px = take()[..., 0] > 0
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.npz")
            regions.save_pixels(path, px)
            self.assertTrue(np.array_equal(regions.load_pixels(path), px))


class Near(unittest.TestCase):
    """Two people in every frame, the right one the detector's best: near names the left one at a second, and the
    tracker starts from that frame with its box."""
    PEOPLE = np.array([[0.6, 0.1, 0.9, 0.9], [0.1, 0.1, 0.4, 0.9]])

    class Two:
        def __init__(self):
            self.seeds = []

        def boxes(self, image, query, threshold=0.3):
            return Near.PEOPLE, np.array([0.9, 0.8])

        def video_masks(self, frames, frame_idx, boxes):
            self.seeds.append((frame_idx, np.asarray(boxes).tolist()))
            out = np.zeros(frames.shape[:3], bool)
            x0, y0, x1, y1 = boxes[0]
            out[:, round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)] = True
            return out

    def test_near_tracks_the_one_at_its_point_from_its_time(self):
        per = self.Two()
        mask, _ = regions.region_masks(per, take(), "person", grid="latent", dilate=0, track=True,
                                       near=[0.2, 0.5, 2.0], within=[1.0, 3.0])
        self.assertEqual(per.seeds, [(24, [self.PEOPLE[1].tolist()])])     # 2.0 s is frame 48, 24 into the shot
        self.assertTrue(mask[..., :4].any() and not mask[..., 4:].any())
        picked, _ = regions.region_masks(self.Two(), take(), "person", grid="latent", dilate=0, track=True,
                                         pick="leftmost", within=[1.0, 3.0])
        self.assertTrue(torch.equal(picked, mask))                         # pick agrees here: both boxes seen

    def test_near_takes_the_box_holding_the_point_or_a_close_one_never_a_far_one(self):
        self.assertEqual(regions.nearest_box(self.PEOPLE, 0.7, 0.5), 0)
        self.assertEqual(regions.nearest_box(self.PEOPLE, 0.45, 0.5), None)       # 0.2 from the nearest centre
        self.assertEqual(regions.nearest_box(np.array([[0.5, 0.5, 0.52, 0.52]]), 0.55, 0.51), 0)   # 0.04 from it
        inside = np.array([[0.0, 0.0, 1.0, 1.0], [0.6, 0.1, 0.9, 0.9]])
        self.assertEqual(regions.nearest_box(inside, 0.7, 0.5), 1)        # the smaller of two that hold it
        self.assertIsNone(regions.nearest_box(np.zeros((0, 4)), 0.5, 0.5))

    def test_near_at_a_point_no_box_holds_is_an_empty_mask_not_another_object(self):

        right = type("Right", (self.Two,), {"boxes": lambda self, image, query, threshold=0.3: (
            Near.PEOPLE[:1], np.array([0.9]))})()
        mask, _ = regions.region_masks(right, take(), "person", grid="latent", dilate=0, track=True,
                                       near=[0.2, 0.5, 2.0], within=[1.0, 3.0])
        self.assertFalse(mask.any())
        self.assertEqual(right.seeds, [])

    def test_near_needs_track(self):
        with self.assertRaisesRegex(ValueError, "give track"):
            regions.region_masks(self.Two(), take(), "person", grid="latent", near=[0.2, 0.5, 2.0])


class Protect(unittest.TestCase):

    RUNNER, MAN = np.array([0.0, 0.0, 0.25, 1.0]), np.array([0.5, 0.0, 1.0, 1.0])     # cells 0-1 and 4-7

    class People:
        def __init__(self):
            self.tracked = []

        def boxes(self, image, query, threshold=0.3):
            return np.array([Protect.MAN, Protect.RUNNER]), np.array([0.9, 0.8])

        def masks(self, image, boxes):
            out = np.zeros((len(boxes), H, W), bool)
            for i, (x0, y0, x1, y1) in enumerate(boxes):
                out[i, round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)] = True
            return out

        def video_masks(self, frames, frame_idx, boxes):
            self.tracked.append(len(boxes))
            return np.repeat(self.masks(None, boxes).any(0)[None], len(frames), 0)

    def test_a_protect_query_naming_the_object_too_spares_it(self):
        for track in (True, False):
            with self.subTest(track=track):
                per = self.People()
                given = dict(near=[0.2, 0.5, 1.0]) if track else dict(pick="leftmost")
                mask, guard = regions.region_masks(per, take(), "person", grid="latent", dilate=0, track=track,
                                                   protect=["man. woman."], **given)
                self.assertTrue(mask[:, :, :2].all() and not mask[:, :, 2:].any())       # the runner, whole
                self.assertTrue(guard[:, :, 4:].all() and not guard[:, :, :4].any())     # the man, held
                if track:
                    self.assertEqual(per.tracked, [1, 1, 1])        # the runner, then each protected one alone

    def test_a_protected_track_of_the_object_itself_drifting_away_is_still_the_object(self):

        target = np.zeros((6, 8, 8), bool)
        target[:, 2:5, 2:5] = True
        drifted = target.copy()
        drifted[2:, :, :] = False
        drifted[2:, 5:8, 5:8] = True                            # the same object's track, off it after frame 1
        other = np.zeros((6, 8, 8), bool)
        other[:, 6:8, 0:2] = True
        self.assertTrue(regions.not_target([drifted], target).any())          # over the track: held (the old way)
        self.assertFalse(regions.not_target([drifted], target, at=0).any())   # where it was picked: the object
        self.assertTrue((regions.not_target([drifted, other], target, at=0) == other).all())

    def test_a_protected_track_holding_most_of_the_object_holds_only_what_lies_outside_it(self):

        target = np.zeros((6, 8, 8), bool)
        target[:, 2:5, 2:5] = True
        rocks = np.zeros((6, 8, 8), bool)
        rocks[:, 1:8, 1:8] = True                               # the elephant and the rocks round it, in one track
        face = np.zeros((6, 8, 8), bool)
        face[:, 3, 3] = True
        held = regions.not_target([rocks, face], target)
        self.assertFalse((held & target & ~face).any())         # the elephant's cells are its edit's
        self.assertTrue((held[rocks & ~target]).all() and held[face].all())

    def test_the_protected_objects_are_followed_once_for_every_point_of_an_edit(self):
        """Each point is a mask of its own with the same protect words: a path of 35 points on the street clip
        followed the couple and the sedan again for each (over 15 minutes in one call). Kept per perception, they are
        followed once; the second point's masks are what following them again gives."""
        per = self.People()
        first = regions.region_masks(per, take(), "person", grid="latent", dilate=0, track=True,
                                     protect=["man. woman."], near=[0.2, 0.5, 1.0])
        second = regions.region_masks(per, take(), "person", grid="latent", dilate=0, track=True,
                                      protect=["man. woman."], near=[0.1, 0.5, 2.0])
        again = regions.region_masks(self.People(), take(), "person", grid="latent", dilate=0, track=True,
                                     protect=["man. woman."], near=[0.1, 0.5, 2.0])
        self.assertEqual(per.tracked, [1, 1, 1, 1])                 # the runner twice, the protected ones once
        self.assertTrue(all((x == y).all() for x, y in zip(second, again)) and (first[1] == second[1]).all())

    POINT = dict(grid="latent", dilate=0, track=True, protect=["man. woman."], near=[0.2, 0.5, 1.0])

    def test_guard_trials_reuse_only_the_unmodified_target_track(self):
        per = self.People()
        frames = take()
        plain = regions.region_masks(per, frames, "person", **dict(self.POINT, protect=[]))
        guarded = regions.region_masks(per, frames.copy(), "person", **self.POINT)
        self.assertEqual(per.tracked, [1, 1, 1])
        self.assertFalse(plain[1].any())
        self.assertTrue(guarded[1].any())
        self.assertTrue((plain[0] == guarded[0]).all())

    def test_seed_frame_box_and_pixels_are_all_required_for_a_hit(self):
        per = self.People()
        frames = take()
        seed = self.RUNNER[None]
        first = regions._box_track(per, frames, 1, seed)
        first[:] = False
        self.assertTrue(regions._box_track(per, frames.copy(), 1, seed.copy()).any())
        self.assertEqual(len(per.tracked), 1)
        regions._box_track(per, frames, 0, seed)
        regions._box_track(per, frames, 1, self.MAN[None])
        frames[0, 0, 0] ^= 1
        regions._box_track(per, frames, 1, seed)
        self.assertEqual(len(per.tracked), 4)

    def test_frames_that_differ_anywhere_are_followed_again(self):
        """The kept tracks are keyed on every pixel: frames changed in one frame between every fifth or in a patch
        under 8 px are followed again (the runner and the two protected), not served the first frames' tracks."""
        per = self.People()
        frames = take()
        regions.region_masks(per, frames, "person", **self.POINT)
        for at in ((1, slice(None), slice(None)), (slice(None), slice(1, 8), slice(1, 8))):
            other = frames.copy()
            other[at] = 128
            before = len(per.tracked)
            regions.region_masks(per, other, "person", **self.POINT)
            self.assertEqual(len(per.tracked) - before, 3)

    def test_the_kept_tracks_are_bounded_by_their_bytes(self):
        per = self.People()
        with mock.patch.object(regions, "KEPT_BYTES", 1):
            regions.region_masks(per, take(), "person", **self.POINT)
            regions.region_masks(per, take(background=9), "person", **self.POINT)      # the first clip's dropped
            before = len(per.tracked)
            regions.region_masks(per, take(), "person", **self.POINT)
        self.assertEqual(len(per.tracked) - before, 3)
        self.assertEqual(len(vars(per)["kept_tracks"]), 0)

    def test_incomplete_or_oversize_groups_do_not_store_partial_instances(self):
        per, frames = self.People(), take()
        masks = np.zeros((2, *frames.shape[:-1]), bool)
        masks[1] = True
        def tracks():
            return regions._tracks(per, frames, ("group",), lambda: iter(masks))
        with mock.patch.object(regions, "KEPT_BYTES", np.packbits(masks[0], axis=-1).nbytes):
            self.assertFalse(next(tracks()).any())
            self.assertFalse(per.kept_tracks)
            self.assertEqual([bool(m.all()) for m in tracks()], [False, True])
            self.assertFalse(per.kept_tracks)
        self.assertEqual(len(list(tracks())), 2)
        self.assertEqual(len(per.kept_tracks), 1)

    def test_an_object_inside_the_targets_own_mask_is_held(self):

        class Hood(self.People):
            def boxes(self, image, query, threshold=0.3):
                box = [0.0, 0.0, 1.0, 1.0] if query == "raincoat" else [0.25, 0.0, 0.5, 1.0]
                return np.array([box]), np.array([0.9])
        for track in (True, False):
            with self.subTest(track=track):
                given = dict(near=[0.1, 0.5, 1.0]) if track else dict(pick="leftmost")
                mask, guard = regions.region_masks(Hood(), take(), "raincoat", grid="latent", dilate=0, track=track,
                                                   protect=["face"], **given)
                self.assertTrue(guard[:, :, 2:4].all() and not guard[:, :, :2].any() and not guard[:, :, 4:].any())
                self.assertTrue(mask[:, :, :2].all() and mask[:, :, 4:].all() and not mask[:, :, 2:4].any())


class SelectBoxes(unittest.TestCase):
    """Three people, best first: a man on the left (the best box), a bystander beside him and one on the right."""
    PEOPLE = np.array([[0.1, 0.2, 0.3, 0.9], [0.4, 0.2, 0.5, 0.9], [0.8, 0.2, 0.9, 0.9]])

    class Detector:
        def boxes(self, image, query, threshold=0.3):
            if query == "person":
                return SelectBoxes.PEOPLE, np.array([0.9, 0.8, 0.7])
            if query == "man":
                return SelectBoxes.PEOPLE[:1], np.array([0.9])
            return np.zeros((0, 4)), np.zeros(0)

    def select(self, **given):
        return regions.select_boxes(self.Detector(), None, "person", regions.options(exclude=("man",), **given))[0]

    def test_pick_chooses_among_the_people_not_excluded(self):
        """The leftmost person not the man is the bystander beside him (picked first, the man was dropped after
        and left nothing)."""
        self.assertEqual(self.select(pick="leftmost").tolist(), self.PEOPLE[1:2].tolist())
        self.assertEqual(self.select(pick="rightmost").tolist(), self.PEOPLE[2:].tolist())

    def test_the_best_box_is_the_best_not_excluded(self):
        self.assertEqual(self.select().tolist(), self.PEOPLE[1:2].tolist())
        self.assertEqual(self.select(all=True).tolist(), self.PEOPLE[1:].tolist())


if __name__ == "__main__":
    unittest.main()
