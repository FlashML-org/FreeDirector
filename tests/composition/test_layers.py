# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector.layers on synthetic clips: a textured rigid block passes behind an occluder over a textured background
(skipped without OpenCV, the layer tools' optional dependency).

    python -m unittest tests.composition.test_layers
"""
import importlib.util
import unittest

import numpy as np

CV2 = importlib.util.find_spec("cv2") is not None
N, H, W = 24, 200, 360


def scene():
    import cv2
    rng = np.random.default_rng(0)
    smooth = lambda a: cv2.GaussianBlur(a, (0, 0), 1.2)
    bg = np.stack([smooth(rng.integers(60, 200, (H, W)).astype(np.float32)) for _ in range(3)], -1)
    tex = np.stack([smooth(rng.integers(120, 255, (80, 140)).astype(np.float32)) for _ in range(3)], -1)
    clean, frames = np.zeros((N, H, W, 3), np.uint8), np.zeros((N, H, W, 3), np.uint8)
    truck, walker = np.zeros((N, H, W), bool), np.zeros((N, H, W), bool)
    for i in range(N):
        f = bg.copy()
        x = 10 + 3 * i                                             # the block moves right 3 px a frame
        f[50:130, x:x + 140] = tex
        truck[i, 50:130, x:x + 140] = True
        clean[i] = f.astype(np.uint8)
        wx = 90 + 2 * i                                            # the occluder moves right 2 px a frame, in front
        f[30:170, wx:wx + 24] = (20, 30, 160)
        walker[i, 30:170, wx:wx + 24] = True
        frames[i] = f.astype(np.uint8)
    return frames, clean, truck & ~walker, walker


def pan(n=20, h=160, w=320, speed=6, near=7):
    """A camera that pans over a textured wall (the picture moves left `speed` px a frame) with a textured post
    standing nearer (it moves `near` px a frame), and an object the camera follows, still in the middle of the
    picture, over both. Returns (frames, clean: the same without the object, object, camera: each frame's matrix
    to the middle frame by the wall, post: the post's pixels)."""
    import cv2
    rng = np.random.default_rng(1)
    smooth = lambda a: cv2.GaussianBlur(a, (0, 0), 1.5)
    tex = lambda hh, ww, lo, hi: np.stack([smooth(rng.integers(lo, hi, (hh, ww)).astype(np.float32)) for _ in range(3)], -1)
    wall, bar = tex(h, w + speed * n, 40, 170), tex(h, 40, 150, 255)
    clean, frames = np.zeros((n, h, w, 3), np.uint8), np.zeros((n, h, w, 3), np.uint8)
    obj, post = np.zeros((n, h, w), bool), np.zeros((n, h, w), bool)
    for i in range(n):
        f = wall[:, speed * i:speed * i + w].copy()
        x = 150 + near * (n // 2 - i)                                   # the post, in the middle at the middle frame
        f[:, x:x + 40] = bar
        post[i, :, x:x + 40] = True
        clean[i] = f.astype(np.uint8)
        f[50:110, 130:190] = (20, 200, 40)
        obj[i, 50:110, 130:190] = True
        frames[i] = f.astype(np.uint8)
    cam = np.stack([np.array([[1, 0, speed * (i - n // 2)], [0, 1, 0], [0, 0, 1.0]]) for i in range(n)])
    return frames, clean, obj, cam, post


def two_depths(n=24, h=160, w=320, far=3, near=6):
    """A camera that pans over a textured wall (the picture moves left `far` px a frame) with a textured kerb
    along the bottom standing nearer (it moves `near` px a frame), and an object crossing both, walking right 4
    px a frame. Returns (frames, clean: the same without the object, object, kerb: the kerb's pixels)."""
    import cv2
    rng = np.random.default_rng(2)
    tex = lambda hh, ww: np.stack([cv2.GaussianBlur(rng.integers(40, 200, (hh, ww)).astype(np.float32), (0, 0), 1.5)
                                   for _ in range(3)], -1)
    wall, kerb = tex(h, w + far * n), tex(50, w + near * n)
    clean, frames = np.zeros((n, h, w, 3), np.uint8), np.zeros((n, h, w, 3), np.uint8)
    obj, low = np.zeros((n, h, w), bool), np.zeros((n, h, w), bool)
    for i in range(n):
        f = wall[:, far * i:far * i + w].copy()
        f[110:] = kerb[:, near * i:near * i + w]
        low[i, 110:] = True
        clean[i] = f.astype(np.uint8)
        x = 90 + 4 * i
        f[40:150, x:x + 44] = (20, 200, 40)
        obj[i, 40:150, x:x + 44] = True
        frames[i] = f.astype(np.uint8)
    return frames, clean, obj, low


def body():
    """A white body with a shaded half, and something narrow standing in front of it."""
    frames = np.full((2, 40, 60, 3), 90, np.uint8)
    frames[:, 10:30, 10:50] = 220
    frames[:, 10:30, 10:30] = 110
    subject = np.zeros((2, 40, 60), bool)
    subject[:, 10:30, 10:50] = True
    front = np.zeros_like(subject)
    front[:, 5:35, 40:45] = True
    return frames, subject, front


def cast_scene(mirror=False):
    """A red block slides right over a textured ground, 10 px a frame, and throws a shadow to its lower left (the
    ground at 0.55 of its brightness) or, mirror, lies as a pale copy in the ground under it. A dark patch of the
    ground itself stays where it is. Returns (frames, the clean ground, the block's pixels, the cast's)."""
    import cv2
    rng = np.random.default_rng(1)
    smooth = lambda a: cv2.GaussianBlur(a, (0, 0), 1.2)
    bg = np.stack([smooth(rng.integers(90, 190, (H, W)).astype(np.float32)) for _ in range(3)], -1)
    bg[150:175, 300:340] *= 0.55                                    # a dark patch of the ground itself
    frames = np.zeros((N, H, W, 3), np.uint8)
    block, thrown = np.zeros((N, H, W), bool), np.zeros((N, H, W), bool)
    for i in range(N):
        f = bg.copy()
        x = 40 + 10 * i
        if mirror:
            thrown[i, 100:140, x:x + 40] = True
            f[thrown[i]] = 0.4 * f[thrown[i]] + 0.6 * np.array([250, 250, 245])
        else:
            thrown[i, 100:124, x - 30:x + 36] = True
            f[thrown[i]] *= 0.55
        f[50:100, x:x + 40] = (200, 40, 40)
        block[i, 50:100, x:x + 40] = True
        frames[i] = f.astype(np.uint8)
    return frames, bg.astype(np.uint8), block, thrown


def overlap(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


@unittest.skipUnless(CV2, "the layer tools need OpenCV: pip install freedirector[layers]")
class Cast(unittest.TestCase):
    def test_a_shadow_is_what_is_darker_than_the_plate_and_joined_to_the_subject(self):
        from freedirector import layers
        frames, _, block, shadow = cast_scene()
        bg, known = layers.plate(frames, layers.grow(block, 6))
        found, off = layers.cast(frames, block, bg, known, how="darker")
        for i in (2, 10, N - 3):
            self.assertGreater(overlap(found[i], shadow[i]), 0.8, i)
        self.assertFalse(found[:, 150:175, 300:340].any())          # the ground's own dark patch is in the plate
        self.assertLess(off.max(), 0.02)

    def test_a_reflection_differs_from_the_plate_without_being_darker(self):
        from freedirector import layers
        frames, _, block, mirror = cast_scene(mirror=True)
        bg, known = layers.plate(frames, layers.grow(block, 6))
        self.assertGreater(overlap(layers.cast(frames, block, bg, known, how="differs")[0][10], mirror[10]), 0.7)
        self.assertLess(overlap(layers.cast(frames, block, bg, known, how="darker")[0][10], mirror[10]), 0.1)

    def test_a_plate_that_does_not_fit_gives_no_cast_and_leaves_the_detector_s_pieces_of_a_likely_size(self):
        from freedirector import layers
        frames, _, block, shadow = cast_scene()
        bg, known = layers.plate(frames, layers.grow(block, 6))
        wrong = bg * np.where(np.arange(W) // 16 % 2, 1.7, 0.7)[None, :, None]   # a plate of another place
        found, off = layers.cast(frames, block, wrong, known, how="darker")
        self.assertFalse(found.any())
        self.assertGreaterEqual(off.min(), 0.08)
        seen = shadow.copy()
        seen[:, 126:200, :] = True                                   # and the detector hands back the ground too
        found, _ = layers.cast(frames, block, wrong, known, how="darker", seen=seen)
        self.assertGreater(overlap(found[10], shadow[10]), 0.95)

    def test_the_detector_s_large_piece_counts_only_where_the_plate_shows_it(self):
        from freedirector import layers
        frames, _, block, shadow = cast_scene()
        bg, known = layers.plate(frames, layers.grow(block, 6))
        seen = shadow.copy()
        seen[:, 100:200, 200:360] = True                             # the ground, joined to the shadow in late frames
        found, _ = layers.cast(frames, block, bg, known, how="darker", seen=seen)
        self.assertGreater(overlap(found[N - 3], shadow[N - 3]), 0.8)
        soft = shadow.copy()
        soft[:, 124:130] = shadow[:, 118:124]                        # a soft end the plate does not show: it is small
        found, _ = layers.cast(frames, block, bg, known, how="darker", seen=soft)
        self.assertTrue(found[10][soft[10]].all())

    def test_joined_keeps_the_pieces_near_the_subject_and_none_of_an_unlikely_size(self):
        from freedirector import layers
        subject = np.zeros((1, 200, 360), bool)
        subject[0, 40:100, 100:130] = True                           # 60 px tall
        pieces = np.zeros_like(subject)
        pieces[0, 102:112, 90:140] = True                            # at its foot
        pieces[0, 115:120, 140:170] = True                           # 15 px off: within 0.35 of its height
        pieces[0, 160:170, 100:130] = True                           # 60 px off
        pieces[0, 20:30, 300:330] = True                             # somebody else's
        got = layers.joined(pieces, subject)
        self.assertTrue(got[0, 105, 100] and got[0, 117, 150])
        self.assertFalse(got[0, 165, 110] or got[0, 25, 310])
        pieces[0, 100:200, :] = True                                 # the ground: 20 times the subject
        self.assertFalse(layers.joined(pieces, subject).any())

    def test_a_long_shadow_the_plate_holds_too_is_kept_when_it_is_the_subject_s_for_certain(self):
        from freedirector import layers
        frames, _, block, shadow = cast_scene()
        long = np.zeros_like(shadow)
        for i in range(N):
            x = 40 + 10 * i
            long[i, 100:112, max(x - 160, 0):x + 36] = True          # 190 px long, 12 wide: larger than the block
            frames[i][long[i] & ~shadow[i]] = (frames[i][long[i] & ~shadow[i]] * 0.55).astype(np.uint8)
        known = np.ones((H, W), bool)
        held = np.median(frames, 0).astype(np.float32)               # a plate made with the shadow in it
        held[100:112] = frames[N // 2][100:112, 300:301].mean() * 0.55
        found, _ = layers.cast(frames, block, held, known, how="darker", seen=long)
        self.assertLess(overlap(found[12], long[12] & ~block[12]), 0.4)                 # refused: the plate has it
        found, _ = layers.cast(frames, block, held, known, how="darker", seen=long, sure=long)
        self.assertGreater(overlap(found[12], long[12] & ~block[12]), 0.6)

    def test_a_shade_that_keeps_its_ground_while_the_subject_moves_on_is_the_scene_s(self):
        from freedirector import layers
        subject, shade, shadow = (np.zeros((N, H, W), bool) for _ in range(3))
        for i in range(N):
            x = 20 + 12 * i
            subject[i, 60:100, x:x + 30] = True                      # 40 px long, travels 276 px
            shadow[i, 100:112, x - 60:x + 30] = True                 # its shadow goes with it
        shade[:, 100:180, 40:200] = True                             # the shade of a house it drives through
        self.assertEqual(layers.stays(shade, subject)[0], True)
        mine, part, travelled = layers.stays(shadow, subject)
        self.assertEqual((mine, part < 0.35, travelled > 5), (False, True, True))
        still = np.repeat(subject[:1], N, 0)                         # a subject that stays: nothing can be said
        self.assertEqual(layers.stays(shade, still)[0], False)
        cam = np.stack([np.array([[1, 0, 12.0 * i], [0, 1, 0], [0, 0, 1]]) for i in range(N)])
        self.assertEqual(layers.stays(np.repeat(shadow[:1], N, 0), np.repeat(subject[:1], N, 0), cam)[0], False)

    def test_one_way_drops_a_dark_piece_on_the_side_the_shadow_does_not_fall_to(self):
        from freedirector import layers
        n, h, w = 6, 120, 160
        subject, cast = np.zeros((n, h, w), bool), np.zeros((n, h, w), bool)
        for i in range(n):
            subject[i, 50:70, 60 + 4 * i:80 + 4 * i] = True
            cast[i, 72:100, 56 + 4 * i:84 + 4 * i] = True                 # its shadow, toward the camera
        cloud = np.zeros_like(cast)
        cloud[2:5, 20:30, 70:90] = True                                 # a dark cloud above it in three frames
        kept = layers.one_way(cast | cloud, subject)
        self.assertTrue(np.array_equal(kept, cast))
        ring = layers.grow(subject, 12) & ~layers.grow(subject, 2)      # a cast all round (a pool of shade): no way, all kept
        self.assertTrue(np.array_equal(layers.one_way(ring, subject), ring))

    def test_a_local_plate_finds_the_shadow_where_the_reference_plate_does_not_reach(self):
        from freedirector import layers
        frames, _, block, shadow = cast_scene()
        cam = np.stack([np.eye(3)] * N)
        bg, known = layers.plate(frames, layers.grow(block | shadow, 6), cam)
        known[90:140] = False                                        # the reference plate shows nothing round it
        found, _ = layers.cast(frames, block, bg, known, cam, how="darker")
        self.assertLess(overlap(found[12], shadow[12]), 0.2)
        found, _ = layers.cast(frames, block, bg, known, cam, how="darker", local=True)
        self.assertGreater(overlap(found[12], shadow[12]), 0.6)

    def test_remove_with_the_cast_in_the_hole_takes_the_shadow_out(self):
        from freedirector import layers
        frames, clean, block, shadow = cast_scene()
        bg, known = layers.plate(frames, layers.grow(block, 6))
        found, _ = layers.cast(frames, block, bg, known, how="darker")
        bare = layers.grow(block, 6)
        left, _ = layers.remove(frames, bare, bg, known, poisson=False)
        covered = layers.grow(block, 6) | layers.grow(found, 6)
        bg2, known2 = layers.plate(frames, covered)
        out, unknown = layers.remove(frames, bare | layers.grow(found, 8), bg2, known2, poisson=False)
        self.assertFalse(unknown.any())
        err = lambda video: np.abs(video[10].astype(float) - clean)[shadow[10] & ~bare[10]].mean()
        self.assertGreater(err(left), 30)                            # the shadow walks on alone
        self.assertLess(err(out), 4)

    def test_lift_takes_a_shadow_off_the_ground_and_keeps_the_ground_s_own_texture(self):
        from freedirector import layers
        frames, clean, block, shadow = cast_scene()
        bg, known = layers.plate(frames, layers.grow(block, 6) | layers.grow(shadow, 4))
        body = layers.grow(shadow[10], -6)
        err = lambda video: np.abs(video[10].astype(float) - clean)[body].mean()
        self.assertGreater(err(frames), 40)
        for plate in ((bg, known), (None, None)):                    # by the plate's light, by the ground's beside it
            out, lifted = layers.lift(frames, shadow, *plate, avoid=block)
            self.assertLess(err(out), 6, plate[0] is None)
            self.assertTrue(lifted[10][body].all())
            away = ~layers.grow(shadow[10], 12)
            self.assertTrue(np.array_equal(out[10][away], frames[10][away]))
            core = layers.grow(shadow[10], -8)                      # past the edge band, which is drawn in
            fine = lambda img: (img.astype(float) - __import__("cv2").GaussianBlur(img.astype(np.float32), (0, 0), 4))[core]
            self.assertGreater(np.corrcoef(fine(out[10]).ravel(), fine(clean).ravel())[0, 1], 0.9)   # its grain, not a blur

    def test_lift_leaves_what_is_not_a_shadow(self):
        from freedirector import layers
        frames, _, block, mirror = cast_scene(mirror=True)
        out, lifted = layers.lift(frames, mirror, avoid=block)
        self.assertFalse(lifted.any())
        self.assertTrue(np.array_equal(out, frames))

    def test_lift_leaves_a_frame_whose_shadow_lies_wholly_on_what_is_not_ground(self):
        from freedirector import layers
        frames = np.full((2, 40, 60, 3), 120, np.uint8)
        frames[:, 20:30, 10:40] = 50                               # a shadow
        shadow = np.zeros((2, 40, 60), bool)
        shadow[:, 20:30, 10:40] = True
        avoid = np.zeros_like(shadow)
        avoid[1] = layers.grow(shadow[1], 6)                       # in the second frame something stands on all of it
        out, lifted = layers.lift(frames, shadow, avoid=avoid)
        self.assertTrue(lifted[0].any() and not lifted[1].any())
        self.assertTrue((out[1] == frames[1]).all())

    def test_soft_plate_names_the_pieces_the_plate_does_not_know_or_does_not_fit(self):
        from freedirector import layers
        frames, _, block, shadow = cast_scene()
        slabs = np.where(np.arange(W) // 24 % 2, 1.25, 0.8)[None, None, :, None]     # paving slabs, 24 px wide
        frames = np.clip(frames * slabs, 0, 255).astype(np.uint8)
        bg, known = layers.plate(frames, layers.grow(block, 6) | layers.grow(shadow, 4))
        self.assertFalse(layers.soft_plate(shadow, frames, bg, known, avoid=block).any())       # the frame's own ground
        shifted = np.roll(bg, 12, 1)                                 # a plate that sits twelve px off
        self.assertTrue(layers.soft_plate(shadow, frames, shifted, known, avoid=block)[10][shadow[10]].all())
        unseen = known.copy()
        unseen[100:124] = False                                      # the ground under the shadow never seen
        self.assertTrue(layers.soft_plate(shadow, frames, bg, unseen, avoid=block)[10][shadow[10]].all())

    def test_tint_cast_paints_the_reflection_as_far_as_it_has_the_old_surface_s_colour(self):
        from freedirector import layers
        frames = np.full((2, 80, 60, 3), (40, 90, 70), np.uint8)    # green water
        frames[:, 10:30, 10:50] = (25, 25, 28)                       # a black body
        frames[:, 32:50, 10:50] = (30, 45, 40)                       # its dark reflection
        subject, mirror = np.zeros((2, 80, 60), bool), np.zeros((2, 80, 60), bool)
        subject[:, 10:30, 10:50] = True
        mirror[:, 32:60, 10:50] = True                               # the outline holds ten rows of plain water too
        draft, w = layers.tint(frames, subject, (240, 240, 236), "all")
        out = layers.tint_cast(frames, draft, subject, mirror, (240, 240, 236), w)
        self.assertGreater(out[0, 40, 30].astype(int).min(), 110)    # the reflection is pale now
        self.assertLess(np.abs(out[0, 56, 30].astype(int) - frames[0, 56, 30]).max(), 12)   # the water is water
        self.assertTrue(np.array_equal(out[0, 15, 30], draft[0, 15, 30]))                   # the body is tint's


@unittest.skipUnless(CV2, "the layer tools need OpenCV: pip install freedirector[layers]")
class Layers(unittest.TestCase):
    def test_temporal_median_matches_independent_ranks_even_with_missing_channels(self):
        import warnings
        from freedirector import layers
        rng = np.random.default_rng(8)
        for n in (1, 2, 7, 37):
            stack = rng.integers(0, 256, (n, 119, 113, 3)).astype(np.float32)
            stack[rng.random(stack.shape) < .4] = np.nan
            stack[:, 1, 2] = np.nan
            stack = stack[:, :, ::-1]
            before = stack.copy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                expected = np.nan_to_num(np.nanmedian(stack, axis=0))
            for workers in (1, 3):
                actual = layers.plates._median(stack, workers=workers)
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(stack, before)

    def test_static_plate_matches_identity_camera_including_sparse_donor_counts(self):
        from freedirector import layers
        rng = np.random.default_rng(17)
        clip = rng.integers(0, 256, (13, 128, 216, 3), np.uint8)
        cover = rng.random(clip.shape[:-1]) < .4
        cover[:, 1] = True
        cover[0, 2] = False
        cover[1:, 2] = True
        cover[:6, 3] = False
        cover[6:, 3] = True
        before = clip.copy()
        identity = layers.identity(len(clip))
        for least, share in ((1, 0), (2, .5)):
            static = layers.plate(clip, cover, least=least, share=share)
            warped = layers.plate(clip, cover, identity, least=least, share=share)
            for direct, projected in zip(static, warped):
                np.testing.assert_array_equal(direct, projected)
            self.assertFalse(static[0][1].any())
            self.assertFalse(static[1][1].any())
            self.assertEqual(static[1][2].all(), least == 1)
            self.assertEqual(static[1][3].all(), share <= 6/13)
        np.testing.assert_array_equal(clip, before)

    def test_lost_mover_uses_clear_anchors_on_both_sides_of_a_switch(self):
        from freedirector import layers
        shown = np.zeros((9, 52, 96), bool)
        target = np.zeros_like(shown)
        for i in range(len(shown)):
            shown[i, 12:28, 4 + 9*i:12 + 9*i] = True
        target[3:6, 4:36, 24:66] = True
        observed = shown.copy()
        observed[3:6] = target[3:6]
        body, same = layers.distinct_mover(observed, target)
        np.testing.assert_array_equal(np.flatnonzero(same), [3, 4, 5])
        self.assertFalse(body[same].any())
        self.assertTrue(observed[same].any())
        drifted = layers.identity(len(body))
        drifted[:, 0, 2] = np.arange(len(body)) * -4
        fixed = layers.anchor_mover(drifted, body, target)
        np.testing.assert_allclose(np.diff(fixed[:, 0, 2]), -9)
        np.testing.assert_array_equal(fixed[:, :, :2], drifted[:, :, :2])
        self.assertEqual(drifted[-1, 0, 2], -32)
        self.assertIs(layers.anchor_mover(drifted, np.zeros_like(body), target), drifted)

    def test_a_part_inside_the_target_is_not_a_switch(self):
        from freedirector import layers
        target = np.zeros((3, 24, 48), bool)
        target[:2] = True
        body = np.zeros_like(target)
        body[0, :, :8] = True
        body[1, :, :24] = True
        kept, same = layers.distinct_mover(body, target)
        np.testing.assert_array_equal(same, [False, True, False])
        np.testing.assert_array_equal(kept[0], body[0])

    def test_motion_follows_a_translating_block(self):
        from freedirector import layers
        frames, _, truck, walker = scene()
        m = layers.motion(frames, truck, walker)
        ref = N // 2
        for i in (0, 5, N - 1):
            self.assertLess(abs(m[i][0, 2] - 3 * (ref - i)), 1.0)
            self.assertLess(abs(m[i][1, 2]), 1.0)

    def test_travel_is_how_far_a_frames_corner_moves(self):
        from freedirector import layers
        still = layers.identity(3)
        panned = np.stack([np.eye(3), np.eye(3), np.array([[1.0, 0, 12], [0, 1, 0], [0, 0, 1]])])
        self.assertEqual((layers.travel(still, W, H), layers.travel(panned, W, H)), (0.0, 12.0))
        lost = np.stack([np.eye(3), np.array([[1.0, 0, 0], [0, 1, 0], [-1.0 / W, 0, 1]])])   # a corner to infinity
        self.assertEqual(layers.travel(lost, W, H), float("inf"))

    def test_remove_brings_back_the_hidden_block_and_background(self):
        from freedirector import layers
        frames, clean, truck, walker = scene()
        covered = layers.grow(walker, 3) | layers.grow(truck, 3)
        bg, known = layers.plate(frames, covered)
        mv = layers.mover(frames, truck, walker, layers.motion(frames, truck, walker))
        hole = layers.grow(walker, 3)
        out, unknown = layers.remove(frames, hole, bg, known, [mv], poisson=False)
        inner = slice(4, N - 4)
        err = np.abs(out[inner].astype(float) - clean[inner])[hole[inner] & ~unknown[inner]]
        self.assertLess(np.median(err), 3)
        self.assertLess(np.percentile(err, 90), 25)
        away = ~layers.grow(hole, 6)
        self.assertTrue(np.array_equal(out[away], frames[away]))             # nothing outside the hole moves

    def test_parallel_removal_matches_serial_with_movers_grain_and_extra_donors(self):
        from freedirector import layers
        frames, _, truck, walker = scene()
        plate, known = layers.plate(frames, layers.grow(walker | truck, 3))
        mover = layers.mover(frames, truck, walker, layers.motion(frames, truck, walker))
        holes = layers.grow(walker, 3)
        holes[3] = False
        bars = np.zeros((H, W), bool)
        bars[:6] = True
        args = dict(out_frames=N-2, grain=True, matte=bars, movers=[mover])
        old = layers.remove(frames, holes, plate, known, workers=1, camera=layers.identity(N), **args)
        parallel = layers.remove(frames, holes, plate, known, workers=3, **args)
        np.testing.assert_array_equal(parallel[0], old[0])
        np.testing.assert_array_equal(parallel[1], old[1])
        np.testing.assert_array_equal(parallel[0][3], frames[3])
        self.assertFalse(parallel[1][3].any())
        self.assertEqual(len(parallel[0]), N-2)

    def test_paste_sets_the_texture_in_the_frame_s_tone_and_nothing_outside(self):
        from freedirector import layers
        dst = np.full((64, 128, 3), 100, np.uint8)
        src = np.full_like(dst, 130)                    # a render lighter all over, a dark square in it
        src[24:40, 56:72] = 60
        where = np.zeros((64, 128), bool)
        where[8:56, 32:96] = True
        for margin in (0, 4):
            out = layers.paste(src, dst, where, margin=margin).astype(int)
            self.assertLess(abs(out[32, 64, 0] - 30), 8)                     # the square, as much darker
            self.assertLess(abs(out[16, 40, 0] - 100), 8)                    # round it, the frame's tone
            self.assertTrue(np.array_equal(out[~where], dst[~where]))

    def test_donor_measurement_does_not_repeat_the_forward_flow(self):
        from unittest.mock import Mock
        from freedirector import layers

        shape = (40, 48)
        gray = np.full((2, *shape), 90, np.uint8)
        free = np.ones_like(gray)
        box = layers.plates._Box(0, free[0], gray, free, layers.identity(2), 0, 1.5, 18.)
        box.dis = Mock()
        box.dis.calc.side_effect = lambda *_: np.zeros((*shape, 2), np.float32)
        f, good, ok, image = box.measured(gray[0], free[0].astype(bool), 1, box.onto(1))
        self.assertFalse(f.any())
        self.assertTrue(good.all() and ok.all())
        np.testing.assert_array_equal(image, gray[1])
        self.assertEqual(box.dis.calc.call_count, 2)
        # A rejected large realignment still checks the original forward flow in reverse.
        box.drift = Mock(return_value=np.array([[1., 0., 100.], [0., 1., 0.]]))
        box.dis.reset_mock()
        f2, good2, _, _ = box.measured(gray[0], free[0].astype(bool), 1, box.onto(1))
        np.testing.assert_array_equal(f, f2)
        np.testing.assert_array_equal(good, good2)
        self.assertEqual(box.dis.calc.call_count, 4)

    def test_seen_fills_a_followed_object_s_hole_from_the_frames_around_and_reads_a_nearer_post_s_depth(self):
        from freedirector import layers
        frames, clean, obj, cam, post = pan()
        hole, covered = layers.grow(obj, 4), layers.grow(obj, 6)
        mid = slice(6, 14)                                             # frames with neighbours on both sides
        errs = {}
        for depth in (False, True):
            fill, known, source = layers.seen(frames, hole, covered, cam, depth=depth)
            self.assertGreater(known[mid].mean() / hole[mid].mean(), 0.98)
            self.assertFalse((source[known] == np.nonzero(known)[0]).any())     # every pixel from another frame
            self.assertTrue(np.array_equal(fill[~hole], frames[~hole]))         # nothing outside the hole moves
            err = np.abs(fill - clean).mean(-1)
            errs[depth] = (float(np.median(err[mid][(known & ~post)[mid]])), float(np.median(err[mid][(known & post)[mid]])))
        self.assertLess(errs[True][0], 2)                              # the wall behind it, sharp
        self.assertLess(errs[True][1], 0.7 * errs[False][1])           # the post is not where the wall's flow puts it
        out, unknown = layers.remove(frames, hole, fill, known, poisson=False)   # a fill per frame, in place of a plate
        self.assertFalse(unknown[mid].mean() > 0.02 * hole[mid].mean())
        self.assertLess(np.median(np.abs(out[mid].astype(float) - clean[mid])[hole[mid] & ~unknown[mid]]), 3)


    def test_foreground_excludes_only_the_requested_flow_span_without_reseeding_from_projections(self):
        from freedirector import layers

        front = np.zeros((8, 4, 19), bool)
        front[3, 1, 8] = True
        front[4, 3, -1] = True
        forward = np.zeros((7, 4, 19, 2), np.float32)
        forward[..., 0] = 2
        expected = front.copy()
        for i in range(1, 6):
            expected[i, 1, 8 + 2 * (i - 3)] = True
        expected[2, 3, 14] = expected[3, 3, 16] = True
        actual = layers.donor_exclusion(front, forward, -forward, 2)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(int(front.sum()), 2)
        np.testing.assert_array_equal(layers.donor_exclusion(front, forward, -forward, 0), front)
        np.testing.assert_array_equal(layers.donor_exclusion(front[3:4], forward[:0], -forward[:0], 6), front[3:4])

    def test_track_follows_each_hidden_place_along_its_own_completed_motion_and_holds_still_in_time(self):
        from freedirector import layers
        frames, clean, obj, low = two_depths()
        hole, covered = layers.grow(obj, 4), layers.grow(obj, 6)
        mid = slice(5, 19)
        fill, known, source = layers.track(frames, hole, covered)
        self.assertGreater(known[mid].mean() / hole[mid].mean(), 0.97)
        self.assertTrue(np.array_equal(fill[~hole], frames[~hole].astype(np.float32)))    # nothing outside moves
        self.assertFalse((source[known] == np.nonzero(known)[0]).any())                 # every pixel from elsewhere
        err = np.abs(fill - clean).mean(-1)
        wall, kerb = (hole & ~low)[mid], (hole & low)[mid]
        self.assertLess(np.median(err[mid][wall]), 3)                 # the wall behind it, in place
        self.assertLess(np.median(err[mid][kerb]), 6)                 # the kerb: its motion read off round the hole
        # carried: each hidden place keeps the motion it had in view, so the nearer kerb keeps its own speed, and
        # the fill changes from frame to frame as the true background does, no more
        fill, known, _ = layers.track(frames, hole, covered, carry=True)
        near = np.abs(fill - clean).mean(-1)
        self.assertLess(np.median(near[mid][kerb]), 0.3 * np.median(err[mid][kerb]))
        both = hole[1:] & hole[:-1]
        jump = np.abs((fill[1:] - fill[:-1]) - (clean[1:].astype(np.float32) - clean[:-1])).mean(-1)[both]
        self.assertLess(np.median(jump), 2)
        # the exposure drifts through the clip: each piece is set to its frame's light
        gain = 1 + 0.03 * (np.arange(len(frames)) - len(frames) // 2)
        lit = np.clip(frames * gain[:, None, None, None], 0, 255).astype(np.uint8)
        want = np.clip(clean * gain[:, None, None, None], 0, 255)
        errs = {}
        for exposed in (False, True):
            got, k, _ = layers.track(lit, hole, covered, exposed=exposed, gradient=0, band=0, carry=True)
            errs[exposed] = float(np.abs(got - want).mean(-1)[mid][k[mid] & hole[mid]].mean())
        self.assertLess(errs[True], 0.7 * errs[False])

    def test_drift_reads_what_a_chained_flow_is_off_by_on_the_ring_and_carries_it_across_the_hole(self):
        from freedirector import layers
        frames, clean, obj, _ = two_depths()
        a, b = clean[4], clean[10]                                    # the wall moved 18 px left between them
        h, w = a.shape[:2]
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        inside = np.zeros((h, w), bool)
        inside[30:100, 120:200] = True
        usable = ~layers.grow(inside, 2)
        usable[110:] = False                                          # the wall only
        qx, qy = gx - 18 + 1.6, gy - 0.8                              # a chained flow that is off by (1.6, -0.8) px
        cx, cy = layers.flow._drift(a, b, qx, qy, usable, inside)
        wall = inside[:110]
        before = np.hypot(qx - (gx - 18), qy - gy)[:110][wall]
        after = np.hypot(cx - (gx - 18), cy - gy)[:110][wall]
        self.assertGreater(np.median(before), 1.5)
        self.assertLess(np.median(after), 0.5)                        # corrected in the hole, where it is not seen

    def test_alignment_collects_spaced_donors_on_one_walk_each_way(self):
        from unittest.mock import patch
        from freedirector import layers
        frames = np.broadcast_to(np.arange(9, dtype=np.uint8)[:, None, None, None], (9, 18, 25, 3)).copy()
        stop = np.zeros(frames.shape[:3], bool)
        stop[4, 7:9, 12] = True
        ys, xs = np.nonzero(stop[4])
        flow = np.zeros((8, 18, 25, 2), np.float32)
        for step in (-1, 1):
            # A donor-specific correction must not carry into the next step.
            def drift(frame, donor, x, y, usable, inside):
                return x + .5, y - .25

            with patch.object(layers.flow, "_steps", wraps=layers.flow._steps) as travel, \
                    patch.object(layers.flow, "_drift", side_effect=drift):
                rows, _ = layers.flow._aligned(frames, stop, flow, flow, 4, xs, ys, step, 4, 1.5, finds=2, spacing=2)
                travel.assert_called_once()
            colour, differences, distance, where = rows
            np.testing.assert_array_equal(distance, [[1, 3], [1, 3]])
            np.testing.assert_array_equal(colour[:, :, 0], 4 + step * distance)
            np.testing.assert_array_equal(differences, 0)
            for k in (0, 1):
                np.testing.assert_array_equal(where[:, k], np.stack([xs + .5, ys - .25], 1))

    def test_membrane_holds_known_values_each_round(self):
        import cv2
        from freedirector import layers
        rng = np.random.default_rng(18)
        for channels in (2, 3):
            field = rng.normal(size=(51, 35, channels)).astype(np.float32)[:, ::-1]
            known = rng.random(field.shape[:2]) > .6
            ref = layers.spread(field, known)
            for _ in range(7):
                ref = np.where(known[..., None], field, cv2.blur(ref, (5, 5)))
            np.testing.assert_array_equal(layers.masks._membrane(field, known, 7), ref)

    def test_track_aligned_finds_the_wall_where_it_is_and_settled_holds_a_jumping_frame_to_its_neighbours(self):
        from freedirector import layers
        frames, clean, obj, low = two_depths()
        hole, covered = layers.grow(obj, 4), layers.grow(obj, 6)
        mid = slice(5, 19)
        fill, known, source = layers.track(frames, hole, covered, aligned=True)
        self.assertGreater(known[mid].mean() / hole[mid].mean(), 0.95)
        self.assertTrue(np.array_equal(fill[~hole], frames[~hole].astype(np.float32)))    # nothing outside moves
        self.assertFalse((source[known] == np.nonzero(known)[0]).any())                 # every pixel from elsewhere
        err = np.abs(fill - clean).mean(-1)
        self.assertLess(np.median(err[mid][(hole & ~low)[mid]]), 3)    # the wall behind it, in place
        # one frame's fill jumps (another source won there, in another light): its neighbours, brought onto it
        # along the background's motion, outvote it, and the moving wall stays as sharp as it was
        fwd, bwd = layers.completed_flows(*layers.flows(frames), covered)
        jumped = fill.copy()
        jumped[12][hole[12]] += 40
        stop = layers.grow(covered, 2)
        held = layers.settled(jumped, frames, hole, stop, fwd, bwd, 2)
        e12 = np.abs(held[12] - clean[12]).mean(-1)[(hole & ~low)[12]]
        self.assertLess(np.median(e12), 4)
        ok = (hole & ~low)[mid]
        self.assertLess(np.median(np.abs(layers.settled(fill, frames, hole, stop, fwd, bwd, 2) - clean).mean(-1)[mid][ok]),
                        np.median(err[mid][ok]) + 1)

    def test_local_motion_weights_follow_unsorted_points_and_fall_back_near_the_rim(self):
        from freedirector import layers
        paths = np.stack([layers.identity(2) for _ in range(3)])
        paths[:, 1, 0, 2] = [4, 8, 12]
        whole = layers.identity(2)
        whole[1, 0, 2] = 2
        local = dict(whole=whole, ref=0, paths=paths, grid=np.array([[0, 1], [2, -1]]), origin=(0, 0), cell=10)
        points = [[10, 10], [0, 0], [-5, 0], [0, 5], [5, 5], [18, 0], [32, 0], [0, 0], [5, 0]]
        sample = layers.keys._path_sampler(local, 0, points)
        np.testing.assert_allclose(sample(1)[:, 0], [2, 4, 3, 8, 6.5, 3.2, 2, 4, 6])
        np.testing.assert_array_equal(sample(1)[:, 1], 0)
        np.testing.assert_array_equal(sample(0), 0)

    def test_camera_blocks_keep_ragged_pairs_independent(self):
        from freedirector import layers
        rng = np.random.default_rng(88)
        pairs = []
        for t, count in enumerate((4, 0, 37, 2, 13)):
            x = rng.uniform(-3, 7, (count, 2)).astype(np.float32)
            pairs.append((t, t + 1, x, x + rng.normal(size=x.shape)))
        weight = lambda t, x: np.abs(x[:, 0]) / (t + 9)
        mats = np.eye(3)[None] + rng.normal(0, .01, (len(pairs), 3, 3))
        centre = np.array([1., 3.])
        seen = []
        for group, p, q, weights in layers.keys._packed_pairs(pairs, weight):
            d, v = layers.keys._normal_blocks(mats[group], p, q, weights, centre, 7., 2.)
            for i, k in enumerate(group):
                t, _, x, y = pairs[k]
                clean = layers.keys._normal_blocks(mats[k:k+1], x[None].astype(float), y[None],
                                              weight(t, x)[None], centre, 7., 2.)
                np.testing.assert_array_equal(d[i], clean[0][0])
                np.testing.assert_array_equal(v[i], clean[1][0])
                seen.append(k)
        self.assertCountEqual(seen, range(len(pairs)))
        # A featureless clip still has the regularized solution.
        empty = dict(size=(100, 200), near=[], far=[], chain=layers.identity(3))
        np.testing.assert_array_equal(layers.path(empty), layers.identity(3))

    def test_keyed_blends_the_same_key_frames_into_every_frame_along_the_camera_s_path(self):
        from freedirector import layers
        frames, clean, obj, _ = two_depths(near=3)                    # one wall, the camera panning 3 px a frame
        hole, covered = layers.grow(obj, 4), layers.grow(obj, 6)
        mid = slice(5, 19)
        tracks = layers.sparse_tracks(frames, covered)
        cam = layers.path(tracks)                                     # the camera's path, fitted to the points
        spots = np.array([[100.0, 60.0], [200.0, 140.0]])
        for t in range(len(frames)):
            self.assertLess(np.abs(layers.masks._apply(cam[t], spots) - spots - [-3 * t, 0]).max(), 0.3)
        keys = layers.key_frames(tracks["chain"], covered)
        self.assertEqual((keys[0], keys[-1]), (0, len(frames) - 1))
        self.assertTrue(6 <= len(keys) < len(frames))
        fill, known, apart = layers.keyed(frames, hole, covered, tracks=tracks)
        self.assertGreater(known[mid].mean() / hole[mid].mean(), 0.98)
        self.assertTrue((apart[known] >= 1).all() and (apart[~known] == -1).all())      # from another frame, a key
        self.assertLess(apart[known].max(), len(frames))
        self.assertTrue(np.array_equal(fill[~hole], frames[~hole].astype(np.float32)))    # nothing outside moves
        err = np.abs(fill - clean).mean(-1)
        self.assertLess(np.median(err[mid][(hole & known)[mid]]), 1.5)                  # the wall behind it, in place
        both = hole[1:] & hole[:-1]                                   # and it changes as the true background does
        jump = np.abs((fill[1:] - fill[:-1]) - (clean[1:].astype(np.float32) - clean[:-1])).mean(-1)[both]
        self.assertLess(np.median(jump), 1.5)
        # the exposure drifts through the clip: each key frame is set to this frame's light before the blend
        gain = 1 + 0.03 * (np.arange(len(frames)) - len(frames) // 2)
        lit = np.clip(frames * gain[:, None, None, None], 0, 255).astype(np.uint8)
        want = np.clip(clean * gain[:, None, None, None], 0, 255)
        errs = {}
        for exposed in (False, True):
            got, k, _ = layers.keyed(lit, hole, covered, exposed=exposed, light=())
            errs[exposed] = float(np.abs(got - want).mean(-1)[mid][(hole & k)[mid]].mean())
        self.assertLess(errs[True], 0.3 * errs[False])
        got, k, _ = layers.keyed(lit, hole, covered, exposed=False)   # or, after it, matched to the frame round the hole
        self.assertLess(float(np.abs(got - want).mean(-1)[mid][(hole & k)[mid]].mean()), 0.7 * errs[False])

    def test_keyed_reads_a_nearer_kerb_s_slide_off_a_mesh_and_parts_give_each_surface_its_own_path(self):
        from freedirector import layers
        frames, clean, obj, low = two_depths(near=4)                  # the kerb slides 1 px a frame past the wall
        hole, covered = layers.grow(obj, 4), layers.grow(obj, 6)
        mid = slice(5, 19)
        wall, kerb = (hole & ~low)[mid], (hole & low)[mid]
        tracks = layers.sparse_tracks(frames, covered)
        local = layers.local_paths(frames, covered, tracks=tracks)
        errs = {}
        for name, kw in (("path", dict(cell=0)), ("mesh", dict()), ("parts", dict(parts=local))):
            fill, known, _ = layers.keyed(frames, hole, covered, tracks=tracks, **kw)
            self.assertGreater(known[mid].mean() / hole[mid].mean(), 0.98)
            err = np.abs(fill - clean).mean(-1)[mid]
            errs[name] = (float(np.median(err[wall])), float(np.median(err[kerb])))
        self.assertLess(errs["mesh"][0], 0.92 * errs["path"][0])       # one path for both is off on both
        self.assertLess(errs["mesh"][1], 0.92 * errs["path"][1])
        self.assertLess(errs["parts"][0], 0.5 * errs["mesh"][0])       # the wall, by its own path, is in place
        far = layers.path_flow(local, 8, 12, (100, 50, 40, 20)).reshape(-1, 2).mean(0)
        near = layers.path_flow(local, 8, 12, (100, 138, 40, 8)).reshape(-1, 2).mean(0)
        self.assertLess(abs(far[0] + 12), 0.5)                         # 3 px a frame over four frames
        self.assertLess(abs(near[0] + 16), 1.5)                        # 4 px a frame: the kerb's own

    def test_completed_flow_carries_the_background_s_motion_into_a_wide_hole(self):
        from freedirector import layers
        h, w = 120, 200
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        f = np.stack([-5 + 0.02 * xs + 0.03 * ys, 1 - 0.01 * xs], -1).astype(np.float32)   # a camera turning and zooming
        valid = np.ones((h, w), bool)
        valid[30:100, 50:160] = False
        out = layers.flow._completed(np.where(valid[..., None], f, 40.0), valid)       # what stood there moved otherwise
        self.assertLess(np.abs(out - f)[~valid].max(), 0.2)
        self.assertTrue(np.array_equal(out[valid], f[valid]))

    def test_a_plate_with_share_does_not_know_a_place_from_the_few_frames_in_which_the_outline_slipped(self):
        from freedirector import layers
        frames = np.full((60, 40, 60, 3), 100, np.uint8)
        frames[:, 8:32, 20:40] = 30                                # a dark figure that never leaves
        covered = np.zeros((60, 40, 60), bool)
        covered[:, 8:32, 20:40] = True
        covered[10:12, 8:32, 20:40] = False                        # two frames with no outline at all
        bg, known = layers.plate(frames, covered, share=0.05)
        self.assertFalse(known[8:32, 20:40].any())                 # 2 of 60 frames do not show the ground
        self.assertTrue(known[:8].all() and known[:, :20].all())
        self.assertTrue(layers.plate(frames, covered)[1].all())    # by default two frames are enough

    def test_remove_feathers_a_fill_known_in_parts_at_the_hole_s_rim_and_keeps_a_smooth_fill_where_none_is(self):
        from freedirector import layers
        frames = np.full((1, 40, 60, 3), 200, np.uint8)
        frames[0, 10:30, 10:50] = 20                                  # the object, dark
        hole = np.zeros((1, 40, 60), bool)
        hole[0, 8:32, 8:52] = True
        fill = np.full((1, 40, 60, 3), 120.0, np.float32)            # a fill per frame, known on the left half only
        known = hole.copy()
        known[0, :, 30:] = False
        old, _ = layers.remove(frames, hole, fill, known, poisson=False)
        rim, _ = layers.remove(frames, hole, fill, known, poisson=False, rim=True)
        inner = (0, slice(12, 28), slice(26, 30))                     # inside the hole, beside the part no one knows
        self.assertLess(old[inner][..., 0].astype(int).min(), 110)    # a share of the object at the part's rim
        self.assertTrue((rim[inner][..., 0] >= 119).all())             # the fill, not a share of the object
        kept, unknown = layers.remove(frames, hole, fill, known, poisson=False, rim=True, smooth=True)
        self.assertTrue(unknown[0, 12:28, 32:50].all() and (kept[0, 12:28, 32:50] == 120).all())

    def test_a_frame_s_border_leaves_no_dark_line_in_the_plate_of_a_moving_camera(self):
        from freedirector import layers
        n, h, w = 6, 60, 90
        frames, covered = np.full((n, h, w, 3), 200, np.uint8), np.zeros((n, h, w), bool)
        covered[4:, 10:50, 50:] = True                                     # the later frames show the object there
        camera = np.stack([[[1, 0, -4.6], [0, 1, 0.4], [0, 0, 1.0]]] * 4 + [np.eye(3)] * 2)
        plate, known = layers.plate(frames, covered, camera)
        self.assertTrue(known[20:40, 80:85].all())
        self.assertGreaterEqual(float(plate[known].min()), 199.0)

    def test_moving_with_finds_the_bag_an_object_carries_and_not_the_wall_or_the_post(self):
        from freedirector import layers
        frames, clean, obj, cam, post = pan(n=30, near=6)              # no parallax: the post is part of the wall
        bag = np.zeros_like(obj)
        bag[:, 60:80, 190:204] = True                                  # beside the object, outside its outline
        frames[bag] = (230, 210, 40)
        found = layers.moving_with(frames, obj, cam, reach=32)
        mid = slice(3, 27)
        self.assertGreater((found & bag)[mid].sum() / bag[mid].sum(), 0.85)
        self.assertLess((found & ~layers.grow(bag, 3))[mid].sum() / bag[mid].sum(), 0.1)
        self.assertFalse((found & obj).any())

    def test_spread_fills_a_gap_from_its_surroundings(self):
        from freedirector import layers
        field = np.zeros((40, 60, 2), np.float32)
        field[..., 0] = np.linspace(0, 6, 60)[None]
        valid = np.ones((40, 60), bool)
        valid[10:30, 20:40] = False
        out = layers.spread(np.where(valid[..., None], field, 99.0), valid)
        self.assertTrue(np.array_equal(out[valid], field[valid]))
        self.assertLess(np.abs(out - field)[~valid].max(), 0.6)

    def test_the_paste_takes_its_tone_from_outside_the_hole_and_nothing_from_the_object_in_it(self):
        from freedirector import layers
        h, w = 120, 160
        clean = np.tile(np.linspace(200, 80, h)[:, None, None], (1, w, 3)).astype(np.uint8)
        plate = clean.astype(np.float32) * 0.8 + 10                  # the fill's source, at another exposure
        known = np.ones((h, w), bool)
        for rows in (slice(24, 70), slice(0, 70)):                   # an object inside the frame, one cut by its top
            frame = clean.copy()
            frame[rows, 60:100] = 20
            hole = np.zeros((h, w), bool)
            hole[max(rows.start - 6, 0):76, 54:106] = True
            src = frame.astype(np.float32)
            src[hole] = plate[hole]
            out = layers.movers._paste(src.astype(np.uint8), frame, hole, hole, plate, known)
            err = np.abs(out.astype(int) - clean)[hole]
            self.assertLess(err.mean(), 2.5, rows)
            self.assertLess(err.max(), 9, rows)
            self.assertTrue(np.array_equal(out[~hole], frame[~hole]))

    def test_a_still_camera_s_fill_carries_the_frame_s_grain(self):
        from freedirector import layers
        rng = np.random.default_rng(3)
        n, h, w = 12, 80, 200
        ground = np.full((h, w, 3), 120, np.float32)
        frames = np.clip(ground + rng.normal(0, 6, (n, h, w, 3)), 0, 255).astype(np.uint8)   # noise, new in each frame
        hole = np.zeros((n, h, w), bool)
        hole[:, 20:60, 80:120] = True
        frames[hole] = 20
        known = np.ones((h, w), bool)
        calm, _ = layers.remove(frames, hole, ground, known)
        alive, _ = layers.remove(frames, hole, ground, known, grain=True)
        flicker = lambda v, m: np.abs(np.diff(v.astype(float), axis=0))[m[1:]].mean()
        inner = layers.grow(hole, -6)
        self.assertLess(flicker(calm, inner), 0.5)                   # a median's fill stands still
        self.assertGreater(flicker(alive, inner), 0.6 * flicker(frames, ~layers.grow(hole, 4)))
        self.assertLess(abs(alive[:, 30:50, 90:110].mean() - 120), 2)

    def test_the_grain_copies_no_edge_of_a_thing_beside_the_hole(self):
        from freedirector import layers
        rng = np.random.default_rng(4)
        n, h, w = 6, 80, 200
        ground = np.full((h, w, 3), 120, np.float32)
        frames = np.clip(ground + rng.normal(0, 2, (n, h, w, 3)), 0, 255).astype(np.uint8)
        frames[:, 10:70, 150:190] = 220                 # a look-alike kept beside the hole: it is not in the plate
        hole = np.zeros((n, h, w), bool)
        hole[:, 20:60, 80:120] = True
        frames[hole] = 20
        alive, _ = layers.remove(frames, hole, ground, np.ones((h, w), bool), grain=True)
        self.assertLess(np.abs(alive[:, 24:56, 84:116].astype(float) - 120).max(), 20)

    def test_steady_holds_a_fill_still_that_jumps_from_frame_to_frame(self):
        import cv2
        from freedirector import layers
        rng = np.random.default_rng(5)
        n, h, w = 10, 96, 200
        wall = np.stack([cv2.GaussianBlur(rng.integers(60, 200, (h, w + 3 * n)).astype(np.float32), (0, 0), 2.0)
                         for _ in range(3)], -1)
        clean = np.stack([wall[:, 3 * i:3 * i + w] for i in range(n)])               # a pan, 3 px a frame
        hole = np.zeros((n, h, w), bool)
        hole[:, 30:66, 80:120] = True
        frames = clean.copy()
        frames[1::3][hole[1::3]] += 25                               # every third frame's fill in another tone
        frames = np.clip(frames, 0, 255).astype(np.uint8)
        out = layers.steady(frames, hole, span=2)
        inner = layers.grow(hole, -4)[2:-2]
        jump = lambda v: np.abs(v[2:-2].astype(float) - clean[2:-2])[inner].mean()
        self.assertGreater(jump(frames), 6)
        self.assertLess(jump(out), 0.5 * jump(frames))
        self.assertTrue(np.array_equal(out[~layers.grow(hole, 6)], frames[~layers.grow(hole, 6)]))
        self.assertTrue(np.array_equal(layers.steady(frames, hole, span=0), frames))

    def test_steady_remaps_only_the_neighbourhood_and_matches_serial_with_bars(self):
        import cv2
        from unittest.mock import patch
        from freedirector import layers

        rng = np.random.default_rng(230)
        frames = rng.integers(255, size=(9, 110, 202, 3), dtype=np.uint8)
        hole = np.zeros((7, 110, 202), bool)
        hole[1, :15, :15] = True
        hole[2:5, 40:60, 80:100] = True
        hole[5:, 80:109, 5:13] = True
        bars = np.zeros((110, 202), bool)
        bars[:9] = True
        before = frames.copy()
        shapes = []
        remap = cv2.remap
        def record(image, x, y, *args, **kwargs):
            shapes.append(x.shape)
            return remap(image, x, y, *args, **kwargs)

        with patch.object(cv2, "remap", record):
            one = layers.steady(frames, hole, off=256., matte=bars, workers=1)
        self.assertTrue(shapes)
        self.assertTrue(all(h <= 70 and w <= 60 for h, w in shapes))
        many = layers.steady(frames, hole, off=256., matte=bars, workers=3)
        np.testing.assert_array_equal(many, one)
        np.testing.assert_array_equal(many[7:], before[7:])
        np.testing.assert_array_equal(frames, before)

    def test_the_paste_reads_no_tone_off_a_mover_beside_the_hole(self):
        from freedirector import layers
        frames, clean, truck, walker = scene()                       # a bright block passes behind the occluder
        covered = layers.grow(walker, 3) | layers.grow(truck, 3)
        bg, known = layers.plate(frames, covered)
        mv = layers.mover(frames, truck, walker, layers.motion(frames, truck, walker))
        hole = layers.grow(walker, 6)
        out, unknown = layers.remove(frames, hole, bg, known, [mv])
        inner = slice(4, N - 4)
        on_block = hole[inner] & truck[inner] & ~unknown[inner]      # the block's part of the fill: not washed out
        err = np.abs(out[inner].astype(float) - clean[inner])[on_block]
        self.assertLess(np.median(err), 4)
        self.assertLess(err.mean(), 12)

    def test_under_camera_flow_a_mover_in_a_corner_or_behind_the_object_leaves_none_of_it(self):
        """Under camera flow each frame's fill is known only inside the hole, so the paste reads no tone round it
        and leaves the fill to remove's soft blend. With a mover in the frame it set in the mover's part alone and
        kept the frame, the object in it, everywhere else, whether the mover stayed in a corner or passed behind."""
        import cv2
        from freedirector import layers
        _, clean, obj, cam, _ = pan()
        rng = np.random.default_rng(7)
        tex = np.stack([cv2.GaussianBlur(rng.integers(150, 255, (30, 40)).astype(np.float32), (0, 0), 1.5)
                        for _ in range(3)], -1).astype(np.uint8)
        hole, mid = layers.grow(obj, 4), slice(6, 14)
        for rows, x0, speed in ((slice(120, 150), 10, 1), (slice(65, 95), 40, 6)):    # in a corner; behind it
            back, block = clean.copy(), np.zeros_like(obj)
            for i in range(len(back)):
                back[i, rows, x0 + speed * i:x0 + speed * i + 40] = tex
                block[i, rows, x0 + speed * i:x0 + speed * i + 40] = True
            frames = back.copy()
            frames[obj] = (20, 200, 40)                                # the object, in front of both
            shown = block & ~obj
            mv = layers.mover(frames, shown, obj, layers.motion(frames, shown, obj))
            fill, known, _ = layers.seen(frames, hole, layers.grow(obj, 6) | layers.grow(block, 8), cam)
            out, unknown = layers.remove(frames, hole, fill, known, [mv])
            off = (hole & ~layers.grow(block, 6) & ~unknown)[mid]
            self.assertGreater(off.sum(), 0.4 * hole[mid].sum(), x0)
            self.assertLess(np.median(np.abs(out[mid].astype(float) - back[mid])[off]), 4, x0)

    def test_a_fill_whose_tone_no_ring_round_the_hole_shows_is_set_in_whole_beside_a_mover(self):
        """Where fewer than 16 pixels just round the hole are known (a mover over them, the frame's border, a place
        no frame showed), the paste reads no tone and leaves the fill to remove's soft blend; with a mover anywhere
        in the frame it set in the mover's part alone and kept the object everywhere else."""
        import cv2
        from freedirector import layers
        rng = np.random.default_rng(6)
        n, h, w = 8, 80, 200
        ground = np.stack([cv2.GaussianBlur(rng.integers(60, 200, (h, w)).astype(np.float32), (0, 0), 1.5)
                           for _ in range(3)], -1)
        tex = np.stack([cv2.GaussianBlur(rng.integers(150, 255, (20, 30)).astype(np.float32), (0, 0), 1.5)
                        for _ in range(3)], -1)
        clean, block = np.repeat(ground[None], n, 0), np.zeros((n, h, w), bool)
        for i in range(n):
            clean[i, 4:24, 4 + 3 * i:34 + 3 * i] = tex                 # a block passing along the top
            block[i, 4:24, 4 + 3 * i:34 + 3 * i] = True
        clean = clean.astype(np.uint8)
        frames, hole = clean.copy(), np.zeros((n, h, w), bool)
        hole[:, 40:72, 90:130] = True
        frames[hole] = (220, 30, 30)                                     # the object, standing still
        known = ~(layers.grow(hole[0], 6) & ~hole[0])                    # the plate knows nothing just round it
        mv = layers.mover(frames, block, hole, layers.motion(frames, block, hole))
        for movers in ([], [mv]):
            out, unknown = layers.remove(frames, hole, ground, known, movers)
            self.assertFalse(unknown.any())
            self.assertLess(np.abs(out.astype(float) - clean)[layers.grow(hole, -4)].mean(), 3, len(movers))

    def test_source_hues_are_observed_points_on_the_unprotected_track(self):
        from freedirector import layers
        frames = np.full((2, 1, 6, 3), 145, np.uint8)
        frames[0, 0, :2] = [200, 3, 0]
        frames[0, 0, 2:4] = [210, 0, 6]  # the other side of red
        frames[1, 0, 0] = [30, 45, 183]
        frames[:, :, 5] = [0, 255, 0]
        mask = np.ones(frames.shape[:-1], bool)
        mask[:, :, 5] = False
        colours = layers.source_hues(frames, mask)
        self.assertEqual([s["sample_share"] for s in colours], [.4, .1])
        self.assertEqual(layers.source_hues(frames, mask, limit=1), colours[:1])
        for swatch in colours:
            x, y = swatch["xy"]
            pixel = swatch["frame"], int(y), int(6*x)
            self.assertTrue(mask[pixel])
            np.testing.assert_array_equal(np.rint(np.array(swatch["rgb"]) * 255), frames[pixel])
        self.assertEqual(layers.source_hues(frames, ~np.ones_like(mask)), [])
        self.assertEqual(layers.source_hues(frames*0+145, mask), [])

    def test_source_hue_sampling_carries_the_stride_between_frames(self):
        from freedirector import layers
        frames = np.full((20, 1, 1, 3), 145, np.uint8)
        frames[1, 0, 0] = [100, 240, 100]
        frames[10, 0, 0] = [45, 45, 180]
        colours = layers.source_hues(frames, np.ones(frames.shape[:-1], bool), sample=2)
        self.assertEqual([(s["frame"], s["sample_share"]) for s in colours], [(10, .5)])

    def test_selected_hue_preserves_neutral_details_other_pigments_and_shadow(self):
        from freedirector import layers

        # A blue strip, a highlight, neutral trim, a different hue and a protected pixel of the same hue.
        pixels = [[0, 0, 200], [0, 0, 90], [185, 186, 230], [92, 94, 93], [0, 210, 50], [0, 0, 200]]
        frames = np.array([[pixels], [pixels]], np.uint8)
        frames[1, 0, 1] = [0, 0, 0]
        active = np.ones(frames.shape[:-1], bool)
        active[:, :, -1] = False
        out, weight = layers.tint_hue(frames, active, (255, 0, 0), [15, 15, 160])
        self.assertEqual(out[0, 0, :2].tolist(), [[200, 0, 0], [90, 0, 0]])
        self.assertGreater(out[0, 0, 2, 1], 170)
        self.assertEqual(out[0, 0, 2, 0], 230)
        np.testing.assert_array_equal(out[:, :, 3:], frames[:, :, 3:])
        self.assertFalse(weight[:, :, 3:].any())
        self.assertEqual(out[1, 0, 1].tolist(), [0, 0, 0])
        np.testing.assert_array_equal(out[0, 0, 0], out[1, 0, 0])
        np.testing.assert_array_equal(frames[0, 0], pixels)

    def test_match_value_maps_a_measured_shade_once_without_flattening_detail(self):
        from freedirector import layers

        # The second frame changes the lighting mix. Identical input pixels retain their output.
        samples = [[0, 0, 40], [0, 0, 80], [0, 0, 160], [195, 195, 195], [150, 0, 0], [0, 0, 80]]
        frames = np.array([[samples], [samples]], np.uint8)
        frames[1, 0, 2] = [0, 0, 60]
        active = np.ones(frames.shape[:-1], bool)
        active[:, :, -1] = False
        for source, colour in [([0, 0, 80], [0, 200, 20]), ([0, 0, 80], [10, 30, 20]),
                               ([0, 0, 255], [200, 80, 10])]:
            out, weight = layers.tint_hue(frames, active, colour, source, match_value=True)
            if source[-1] == 80:
                self.assertEqual(out[0, 0, 1].tolist(), colour)
                self.assertEqual((2 * out[0, 0, 0]).tolist(), colour)
                self.assertTrue((out[0, 0, 2] > out[0, 0, 1]).all())
            np.testing.assert_array_equal(out[0, 0, :2], out[1, 0, :2])
            np.testing.assert_array_equal(out[:, :, 3:], frames[:, :, 3:])
            self.assertFalse(weight[:, :, 3:].any())

    def test_match_value_uses_the_sample_even_when_more_saturated_pigment_is_present(self):
        from freedirector import layers

        source = [120, 72, 72]
        frames = np.array([[8 * [source] + 2 * [[200, 40, 40]] + [[175, 175, 175]]]], np.uint8)
        active = np.ones(frames.shape[:-1], bool)
        for colour in ([40, 40, 200], [30, 20, 10]):
            out, w = layers.tint_hue(frames, active, colour, source, match_value=True)
            self.assertEqual(w[0, 0, 0], 1.)
            self.assertEqual(out[0, 0, 0].tolist(), colour)
            self.assertTrue((out[0, 0, 8] > colour).all())
            self.assertEqual(out[0, 0, -1].tolist(), [175, 175, 175])

    def test_broad_hue_extension_fades_out_before_the_neighbouring_pigment(self):
        import cv2
        from freedirector import layers

        # The tracked surface varies around red in both directions. The last three samples
        # outside it are 10, 20 and 30 degrees away on the hue circle.
        hsv = np.array([[[i, 255, 220] for i in (174, 174, 0, 0, 0, 6, 6, 5, 10, 15)]], dtype=np.uint8)
        frames = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[None]
        subject = np.zeros(frames.shape[:-1], bool)
        subject[:, :, :7] = True
        w = subject.astype(np.float32)
        layers.paint._extend_hue(frames, subject, w, 12, None, None)
        self.assertEqual(w[0, 0, 7], 1.)
        self.assertTrue(0. < w[0, 0, 8] < 1.)
        self.assertEqual(w[0, 0, 9], 0.)

    def test_hue_extension_needs_a_nearby_match_in_each_frame_and_respects_guards(self):
        from freedirector import layers

        frames = np.full((3, 22, 60, 3), 110, np.uint8)
        frames[:, :, 8:15] = [200, 0, 10]
        frames[:, :, 17:20] = [170, 8, 0]       # neighbouring pigment across the hue wrap
        frames[:, :, 6:8] = [200, 0, 10]        # same hue but outside the box
        frames[:, :, 21:24] = [130, 160, 10]    # another pigment
        frames[:, :, 39:45] = [200, 0, 10]      # separate object beyond the requested distance
        active = np.zeros(frames.shape[:-1], bool)
        active[:2, :, 8:15] = True
        keep = np.zeros_like(active)
        keep[:, :10, 17:20] = True
        out, w = layers.tint_hue(frames, active, [0, 0, 255], [255, 0, 0], extend_px=12,
                                 keep=keep, box=[8/60, 0, 1, 1])
        self.assertTrue((out[:2, 10:, 17:20, 2] >= 160).all())
        self.assertFalse(w[keep].any())
        self.assertFalse(w[2].any())
        self.assertFalse(w[:, :, :8].any())
        self.assertFalse(w[:, :, 20:].any())
        self.assertFalse(w[:, :, 15:17].any())
        np.testing.assert_array_equal(out[w == 0], frames[w == 0])

    def test_hue_selection_wraps_and_empty_tracks_are_unchanged(self):
        from freedirector import layers

        frames = np.array([[[[200, 0, 25], [200, 25, 0]]]], np.uint8)
        mask = np.ones(frames.shape[:-1], bool)
        green = [0, 255, 0]
        out, _ = layers.tint_hue(frames, mask, green, (210, 0, 0), flatten=1)
        self.assertTrue((out == green).all())
        for m, hue in [(~mask, (210, 0, 0)), (mask, (0, 200, 205))]:
            out, w = layers.tint_hue(frames, m, green, hue)
            np.testing.assert_array_equal(out, frames)
            self.assertFalse(w.any())
        with self.assertRaisesRegex(ValueError, "needs a hue"):
            layers.tint_hue(frames, mask, green, (70, 70, 70))

    def test_tint_keeps_shading_and_what_stands_in_front(self):
        from freedirector import layers
        frames, subject, front = body()
        out, w = layers.tint(frames, subject, (200, 20, 20), select="all", keep=front, edge=0.5)
        lit, shaded = out[0, 20, 35].astype(int), out[0, 20, 20].astype(int)
        self.assertTrue(lit[0] > 170 and lit[1] < 60 and shaded[0] < lit[0] - 60)   # red, the shaded half darker
        self.assertTrue(np.array_equal(out[front], frames[front]))
        self.assertTrue(np.array_equal(out[0, 2, 2], frames[0, 2, 2]))

    def test_tint_local_windows_match_full_images_including_blank_frames_and_corners(self):
        from freedirector import layers

        frames = np.random.default_rng(41).integers(0, 256, size=(5, 49, 67, 3), dtype=np.uint8)
        subject = np.zeros(frames.shape[:-1], bool)
        subject[0, :13, :17] = subject[2, -9:, -17:] = subject[3] = True
        subject[4, 20, 31] = True
        before = frames.copy()
        colour = np.array([75, 170, 215], np.float32)
        for select in ("bright", "all", "dominant"):
            out, weights = layers.tint(frames, subject, colour, select, flatten=.3)
            lum = layers.masks._lum(frames)
            if select == "bright":
                chroma = np.ptp(frames.astype(np.float32), axis=-1)
                expected = subject * np.clip((lum - 95) / 50, 0, 1) * np.clip((60 - chroma) / 30, 0, 1)
                np.testing.assert_array_equal(weights, expected)
            ref = np.percentile(lum[weights > .5], 90)
            shade = np.clip(lum / max(float(ref), 1.), 0., 1.15) ** .7
            alpha = layers.soft(weights, 1.2)[..., None]
            expected = alpha * shade[..., None] * colour + (1 - alpha) * frames.astype(np.float32)
            np.testing.assert_array_equal(out, np.clip(expected, 0, 255).astype(np.uint8))
            np.testing.assert_array_equal(out[1], frames[1])
            np.testing.assert_array_equal(frames, before)
        out, weights = layers.tint(frames, np.zeros_like(subject), colour)
        self.assertFalse(weights.any())
        np.testing.assert_array_equal(out, frames)

    def test_local_blends_match_full_grid_weights_with_and_without_despill(self):
        from freedirector import layers
        rng = np.random.default_rng(36)
        frames, edit = rng.integers(256, size=(2, 9, 43, 71, 3), dtype=np.uint8)
        before = frames.copy()
        where = np.zeros((7, *frames.shape[1:3]), bool)
        where[1:4, :20, :15] = True
        where[4, -1, -1] = True
        where[5] = True
        where[6, 20:23, 33:36] = True
        held = np.zeros(frames.shape[:3], bool)
        held[2, :20, :15] = True
        held[3:, :, 9:18] = True
        for keep, spill in ((None, True), (held, False), (held, True)):
            n = len(where)
            a = layers.soft(where, 1.5)
            if keep is not None:
                a *= ~keep[:n]
            a = a[..., None]
            full = (a * edit[:n] + (1 - a) * frames[:n]).round().astype(np.uint8)
            if keep is not None and spill:
                layers.despill(frames[:n], edit[:n], full, keep[:n], where)
            np.testing.assert_array_equal(layers.blend(frames, edit, where, keep=keep, spill=spill), full)
            limit = rng.random(where.shape) > .5
            limited = layers.blend(frames, edit, where, keep=keep, spill=spill, limit=limit)
            np.testing.assert_array_equal(limited, np.where(limit[..., None], full, frames[:n]))
            np.testing.assert_array_equal(frames, before)

    def test_the_seam_between_the_subject_and_what_stands_in_front_is_the_subject_s(self):
        from freedirector import layers
        frames, subject, front = body()
        apart = subject.copy()
        apart[:, :, 34:40] = False                                     # the two outlines leave a seam between them
        out, _ = layers.tint(frames, apart, (200, 20, 20), select="all", keep=front, edge=0.5)
        self.assertTrue(out[0, 20, 37, 0] > 170 and out[0, 20, 37, 1] < 60)       # tinted
        edit = np.full_like(frames, 7)
        out = layers.blend(frames, edit, layers.taken(frames, edit, apart, front, grow_px=0), sigma=0.5, keep=front)
        self.assertLess(out[0, 20, 37, 0], 20)                                     # and composited
        self.assertTrue(np.array_equal(out[front], frames[front]))                 # the front kept

    def test_tint_paints_the_mixed_pixels_at_the_edge_of_what_stands_in_front(self):
        from freedirector import layers
        frames, subject, front = body()
        frames[:, 10:30, 10:38] = 220                                  # white all over, the surface's colour class
        frames[:, 10:30, 38:40] = 150                                  # but for mixed pixels beside the front
        out, _ = layers.tint(frames, subject, (200, 20, 20), select="dominant", keep=front, edge=0.5)
        self.assertGreater(out[0, 20, 39, 0], out[0, 20, 39, 1] + 60)  # tinted too: no pale rim

    def test_composite_takes_the_edit_only_on_the_subject_and_off_the_front(self):
        from freedirector import layers
        orig = np.zeros((2, 40, 60, 3), np.uint8)
        edit = np.full_like(orig, 200)
        take = np.zeros((2, 40, 60), bool)
        take[:, 10:30, 10:50] = True
        keep = np.zeros_like(take)
        keep[:, :, 28:34] = True
        out = layers.blend(orig, edit, layers.taken(orig, edit, take, keep, grow_px=0), sigma=0.5)
        self.assertTrue(out[0, 20, 15, 0] > 190 and out[0, 20, 30, 0] < 20 and out[0, 2, 2, 0] == 0)

    def test_composite_trims_the_rendered_surroundings_and_takes_strong_changes_at_the_subject_with_reach(self):
        from freedirector import layers
        orig = np.full((1, 80, 160, 3), 100, np.uint8)
        edit = orig.copy()
        edit[:, 30:50, 20:60] = 230                                     # the subject
        edit[:, 50:60, 30:40] = (20, 20, 20)                            # joined to it and very different (a reflection)
        edit[:, 10:70, 70:150] = 118                                    # redrawn surroundings: a little off everywhere
        edit[:, 35:45, 135:145] = (250, 20, 20)                         # a lamp lit far from the subject
        take = np.zeros((1, 80, 160), bool)
        take[:, 30:50, 20:60] = True
        rendered = np.ones_like(take)
        out = layers.blend(orig, edit, layers.taken(orig, edit, take, grow_px=0, rendered=rendered), sigma=0.5)
        self.assertGreater(out[0, 40, 40, 0], 220)                      # the subject is the edit's
        self.assertEqual(tuple(out[0, 55, 35]), (100, 100, 100))        # nothing outside its outline is, by default
        self.assertEqual(tuple(out[0, 40, 100]), (100, 100, 100))       # the redrawn surroundings are trimmed
        self.assertEqual(tuple(out[0, 40, 140]), (100, 100, 100))       # the far lamp too
        out = layers.blend(orig, edit, layers.taken(orig, edit, take, grow_px=0, rendered=rendered, reach=28),
                           sigma=0.5)
        self.assertLess(out[0, 55, 35, 0], 40)                          # with reach, the strong change joined to it
        self.assertEqual(tuple(out[0, 40, 100]), (100, 100, 100))
        self.assertEqual(tuple(out[0, 40, 140]), (100, 100, 100))

    def test_composite_keeps_the_front_exactly_and_frees_its_edge_of_the_old_colour(self):
        from freedirector import layers
        orig = np.full((1, 60, 120, 3), 220, np.uint8)                  # a white subject everywhere
        orig[:, 10:50, 50:70] = 40                                      # something dark in front of it
        orig[:, 10:50, [50, 69]] = 130                                  # whose edge pixels are half white
        edit = orig.copy()
        edit[orig[..., 0] == 220] = (200, 20, 20)                       # the subject red
        take = np.ones((1, 60, 120), bool)
        keep = np.zeros_like(take)
        keep[:, 10:50, 50:70] = True
        where = layers.taken(orig, edit, take, keep, grow_px=0)
        plain = layers.blend(orig, edit, where, sigma=1.5, keep=keep, spill=False)
        self.assertTrue(np.array_equal(plain[keep], orig[keep]))        # the soft edge does not reach into the front
        out = layers.blend(orig, edit, where, sigma=1.5, keep=keep)
        inner = keep.copy()
        inner[:, :, [50, 51, 68, 69]] = False
        inner[:, [10, 11, 48, 49], :] = False
        self.assertTrue(np.array_equal(out[inner], orig[inner]))        # inside it nothing moves
        edge = out[0, 30, 50].astype(int)
        self.assertTrue(edge[0] > edge[1] + 40 and edge[1] < 100)       # its half-white edge is now half red

    def test_matte_finds_a_letterbox_s_bars_and_nothing_dark_inside_the_picture(self):
        from freedirector import layers
        rng = np.random.default_rng(3)
        frames = rng.integers(30, 220, (6, 40, 64, 3)).astype(np.uint8)
        frames[:, 10:20, 20:30] = 0                                   # something dark in the picture
        boxed = frames.copy()
        boxed[:, :5], boxed[:, -4:], boxed[:, :, :3] = 2, 9, 0        # 5 rows above, 4 below, 3 columns on the left
        bars = np.zeros((40, 64), bool)
        bars[:5], bars[-4:], bars[:, :3] = True, True, True
        self.assertTrue(np.array_equal(layers.matte(boxed), bars))
        self.assertFalse(layers.matte(frames).any())
        self.assertFalse(layers.matte(np.zeros_like(frames)).any())     # a dark clip has no bars

    def test_subject_flow_tells_an_edit_that_keeps_the_subject_s_motion_from_one_that_slows_it(self):
        """For a motion check (BLEND's, feat/motion): a new look on the same walk keeps the take's motion inside the
        outline, a walk at half the speed does not, and under a pan the subject's own motion is the camera's less."""
        import cv2
        from freedirector import layers
        rng = np.random.default_rng(7)
        n, h, w = 10, 96, 200
        tex = lambda hh, ww, lo, hi: np.stack([cv2.GaussianBlur(rng.integers(lo, hi, (hh, ww)).astype(np.float32),
                                                                (0, 0), 1.5) for _ in range(3)], -1)
        wall, block = tex(h, w + 2 * n, 40, 140), tex(40, 50, 120, 255)

        def clip(speed, pan=0, look=(1.0, 1.0, 1.0)):
            """The textured block walking right `speed` px a frame, the camera panning `pan` px a frame."""
            frames, masks = np.zeros((n, h, w, 3), np.uint8), np.zeros((n, h, w), bool)
            for i in range(n):
                f = wall[:, pan * i:pan * i + w].copy()
                x = 20 + speed * i
                f[30:70, x:x + 50] = block * np.array(look, np.float32)
                masks[i, 30:70, x:x + 50] = True
                frames[i] = np.clip(f, 0, 255).astype(np.uint8)
            return frames, masks

        (take, at), (restyled, rs), (slow, sl) = clip(4), clip(4, look=(0.5, 1.0, 0.8)), clip(2)
        _, kept = layers.subject_flow(take, restyled, at, rs)
        _, slowed = layers.subject_flow(take, slow, at, sl)
        self.assertEqual(kept["frames"], n - 1)
        self.assertLess(kept["epe_px"], 0.5)
        self.assertAlmostEqual(kept["own_px"], 4, delta=0.5)
        self.assertGreater(slowed["epe_px"], 1.5)
        self.assertGreater(slowed["relative"], 0.4)
        panned, pm = clip(4, pan=2)                                     # over the wall it moves 4 + 2 px a frame
        cam = np.stack([np.array([[1, 0, 2.0 * (i - n // 2)], [0, 1, 0], [0, 0, 1]]) for i in range(n)])
        self.assertAlmostEqual(layers.subject_flow(panned, panned, pm, pm, cam)[1]["own_px"], 6, delta=0.7)
        self.assertEqual(layers.subject_flow(take, take, at, np.zeros_like(at))[1], {"frames": 0})

    def test_retouch_carries_a_view_and_preserves_the_rest_of_the_draft(self):
        from freedirector import layers
        source = np.zeros((5, 40, 70, 3), np.uint8)
        source[0, 10:30, 5:25] = [210, 90, 55]
        draft = np.full_like(source, 42)
        patch = dict(keys=[[1, 20, 10, 40, 10, 40, 30, 20, 30],
                           [3, 40, 10, 60, 10, 60, 30, 40, 30]],
                     points=[5, 10, 25, 10, 25, 30], frame=0)
        out = layers.retouch(source, draft, [patch])
        np.testing.assert_array_equal(out[[0, 4]], draft[[0, 4]])          # outside the keys' frames: the draft
        np.testing.assert_array_equal(out[2, 20, 40], [210, 90, 55])        # frame 0's square carried onto frame 2
        self.assertEqual(out[3, 20, 25, 0], 42)                             # outside the polygon: the draft
        source[:, :, 1::2] = 60
        out = layers.retouch(source, draft, [dict(keys=[patch["keys"][0]], texture=3, offset=[1, 0])])
        self.assertLess(out[1, 20, 31, 0], 25)                              # texture: the donor's stripes...
        self.assertGreater(out[1, 20, 30, 0], 60)                           # ...on the draft's colour
        with self.assertRaisesRegex(ValueError, "increase"):
            layers.retouch(source, draft, [dict(keys=patch["keys"][::-1])])

    def test_retouch_clips_the_final_shutter_and_feather_and_matches_the_surrounding_tone(self):
        from freedirector import layers

        donor = np.full((3, 64, 96, 3), 175, np.uint8)
        donor[:, 30:34, 45:51] = 210
        draft = np.full_like(donor, 105)
        area = np.zeros(draft.shape[:3], bool)
        area[1, 18:47, 33:63] = True
        area[1, 24:37, 36:39] = False
        draft[area] = 44
        patch = dict(keys=[[i, 15, 2, 79, 2, 79, 61, 15, 61] for i in (0, 2)], feather=3)
        patch_with_motion = dict(patch, shutter=[8, 4, .05])
        for style in (patch, patch_with_motion, dict(patch, feather=1e-50)):
            out = layers.retouch(donor, draft, [style], limit=area)
            np.testing.assert_array_equal(out[~area], draft[~area])
            self.assertGreater(out[1, 31, 47, 0], 155)
        missed = set()
        out = layers.retouch(donor, draft, [patch], limit=area, match_tone=True, misses=missed)
        self.assertFalse(missed)
        np.testing.assert_array_equal(out[~area], draft[~area])
        self.assertLess(abs(int(out[1, 24, 49, 0])-105), 4)
        self.assertLess(abs(int(out[1, 31, 49, 0])-140), 4)
        layers.retouch(donor, draft, [patch], limit=np.ones_like(area), match_tone=True, misses=missed)
        self.assertEqual(missed, {0, 1, 2})
        for bad in (area[:2], area.astype(np.uint8), []):
            with self.assertRaisesRegex(ValueError, "boolean mask"):
                layers.retouch(donor, draft, [patch], limit=bad)

    def test_retouch_exposes_a_moving_patch_over_the_shutter(self):
        from freedirector import layers
        source = np.zeros((3, 40, 60, 3), np.uint8)
        source[:, 15:25, 25:35] = 200
        draft = np.zeros_like(source)
        square = [[1, 25, 15, 35, 15, 35, 25, 25, 25]]
        sharp = layers.retouch(source, draft, [dict(keys=square, feather=0)])
        moving = layers.retouch(source, draft, [dict(keys=square, feather=0, shutter=[12, 0, 0])])
        self.assertEqual(sharp[1, 20, 22, 0], 0)                            # still: nothing left of the square
        self.assertGreater(moving[1, 20, 22, 0], 20)                        # smeared along its travel
        self.assertLess(moving[1, 20, 30, 0], sharp[1, 20, 30, 0])          # and thinner in the middle

    def test_threads_limits_and_restores_blas_threads(self):
        from unittest import mock
        from freedirector.layers import masks
        state = {"n": 8}
        seen = []

        def fake_get():
            return state["n"]

        def fake_set(val):
            state["n"] = val

        def work(i):
            seen.append(state["n"])
            return float(np.linalg.solve(np.eye(8) + 0.01 * i, np.ones(8)).sum())

        with mock.patch.object(masks, "_blas_controls", return_value=((fake_get, fake_set),)):
            out = masks._threads(work, list(range(8)), workers=4)
        self.assertEqual(len(out), 8)
        self.assertEqual(set(seen), {1})
        self.assertEqual(state["n"], 8)

    def test_threads_restores_blas_and_cv_limits_across_overlapping_and_nested_calls(self):
        import threading
        import types
        from unittest import mock
        from freedirector.layers import masks

        blas = {"n": 8}
        cv = {"n": 12}
        blas_calls = []
        cv_calls = []

        def blas_get():
            return blas["n"]

        def blas_set(val):
            blas_calls.append(val)
            blas["n"] = val

        def cv_get():
            return cv["n"]

        def cv_set(val):
            cv_calls.append(val)
            cv["n"] = val

        fake_cv = types.SimpleNamespace(getNumThreads=cv_get, setNumThreads=cv_set)
        with mock.patch.object(masks, "_cv", return_value=fake_cv), \
                mock.patch.object(masks, "_blas_controls", return_value=((blas_get, blas_set),)), \
                mock.patch("os.sched_getaffinity", return_value=set(range(12)), create=True):
            # Overlapping concurrent pools: cv2.setNumThreads is called ONLY at 0->1 (1) and 1->0 (12),
            # never mutated mid-flight while another pool is active.
            a_entered, b_entered = threading.Event(), threading.Event()
            a_release, b_release = threading.Event(), threading.Event()
            seen = {}
            errors = []

            def work_a(i):
                if i == 0:
                    seen["a_before_b"] = (blas["n"], cv["n"])
                    a_entered.set()
                    a_release.wait(timeout=5)
                return i

            def work_b(i):
                if i == 0:
                    seen["b_overlap"] = (blas["n"], cv["n"])
                    b_entered.set()
                    b_release.wait(timeout=5)
                    seen["b_after_a"] = (blas["n"], cv["n"])
                return i

            def run_pool(fn, todo, workers):
                try:
                    masks._threads(fn, todo, workers=workers)
                except BaseException as exc:
                    errors.append(exc)

            t_a = threading.Thread(target=run_pool, args=(work_a, [0, 1], 2))
            t_b = threading.Thread(target=run_pool, args=(work_b, [0, 1, 2, 3], 4))
            try:
                t_a.start()
                self.assertTrue(a_entered.wait(timeout=5))
                self.assertEqual(seen["a_before_b"], (1, 1))
                self.assertEqual(cv_calls, [1])

                t_b.start()
                self.assertTrue(b_entered.wait(timeout=5))
                self.assertEqual(seen["b_overlap"], (1, 1))
                self.assertEqual(cv_calls, [1])

                a_release.set()
                t_a.join(timeout=5)
                self.assertFalse(t_a.is_alive())
                self.assertEqual((blas["n"], cv["n"]), (1, 1))
                self.assertEqual(cv_calls, [1])

                b_release.set()
                t_b.join(timeout=5)
                self.assertFalse(t_b.is_alive())
            finally:
                a_release.set()
                b_release.set()
                if t_a.is_alive():
                    t_a.join(timeout=5)
                if t_b.is_alive():
                    t_b.join(timeout=5)

            self.assertEqual(errors, [])
            self.assertEqual(seen["b_after_a"], (1, 1))
            self.assertEqual((blas["n"], cv["n"]), (8, 12))
            self.assertEqual(cv_calls, [1, 12])
            self.assertEqual(blas_calls, [1, 8])
            self.assertEqual((masks._BLAS_DEPTH, masks._CV_SAVED, masks._BLAS_SAVED), (0, None, []))

            # Single-worker inline call overlapping a parallel pool must hold _BLAS_DEPTH so the pool
            # exiting first cannot restore process-wide limits while the inline call is still running.
            cv_calls.clear()
            blas_calls.clear()
            pool_in, single_in = threading.Event(), threading.Event()
            pool_go, single_go = threading.Event(), threading.Event()
            inline_obs = {}

            def pooled_work(i):
                if i == 0:
                    pool_in.set()
                    pool_go.wait(timeout=5)
                return i

            def single_work(i):
                inline_obs["before"] = (blas["n"], cv["n"])
                single_in.set()
                single_go.wait(timeout=5)
                inline_obs["after_pool_exit"] = (blas["n"], cv["n"])
                return i

            t_pool = threading.Thread(target=run_pool, args=(pooled_work, [0, 1], 2))
            t_single = threading.Thread(target=run_pool, args=(single_work, [0], 1))
            try:
                t_pool.start()
                self.assertTrue(pool_in.wait(timeout=5))
                t_single.start()
                self.assertTrue(single_in.wait(timeout=5))
                pool_go.set()
                t_pool.join(timeout=5)
                self.assertFalse(t_pool.is_alive())
                self.assertEqual((blas["n"], cv["n"]), (1, 1))
                single_go.set()
                t_single.join(timeout=5)
                self.assertFalse(t_single.is_alive())
            finally:
                pool_go.set()
                single_go.set()
                if t_pool.is_alive():
                    t_pool.join(timeout=5)
                if t_single.is_alive():
                    t_single.join(timeout=5)
            self.assertEqual(errors, [])
            self.assertEqual(inline_obs, {"before": (1, 1), "after_pool_exit": (1, 1)})
            self.assertEqual((blas["n"], cv["n"]), (8, 12))
            self.assertEqual(cv_calls, [1, 12])
            self.assertEqual(blas_calls, [1, 8])
            self.assertEqual((masks._BLAS_DEPTH, masks._CV_SAVED, masks._BLAS_SAVED), (0, None, []))

            # Nested pools (more workers, fewer workers, and inline workers=1): never mutate cv mid-flight.
            cv_calls.clear()
            nested = {}

            def outer_tighten(i):
                if i == 0:
                    nested["before"] = (blas["n"], cv["n"])
                    masks._threads(lambda j: nested.setdefault("inner", (blas["n"], cv["n"])), [0, 1, 2, 3], workers=4)
                    masks._threads(lambda j: nested.setdefault("inline", (blas["n"], cv["n"])), [0, 1], workers=1)
                    nested["after"] = (blas["n"], cv["n"])
                return i

            masks._threads(outer_tighten, [0, 1], workers=2)
            self.assertEqual(nested, {"before": (1, 1), "inner": (1, 1), "inline": (1, 1), "after": (1, 1)})
            self.assertEqual((blas["n"], cv["n"]), (8, 12))
            self.assertEqual(cv_calls, [1, 12])

            cv_calls.clear()
            looser = {}

            def outer_looser(i):
                if i == 0:
                    looser["before"] = (blas["n"], cv["n"])
                    masks._threads(lambda j: looser.setdefault("inner", (blas["n"], cv["n"])), [0, 1], workers=2)
                    looser["after"] = (blas["n"], cv["n"])
                return i

            masks._threads(outer_looser, [0, 1, 2, 3], workers=4)
            self.assertEqual(looser, {"before": (1, 1), "inner": (1, 1), "after": (1, 1)})
            self.assertEqual((blas["n"], cv["n"]), (8, 12))
            self.assertEqual(cv_calls, [1, 12])
            self.assertEqual((masks._BLAS_DEPTH, masks._CV_SAVED, masks._BLAS_SAVED), (0, None, []))

            # Disabled OpenCV (cv=0) is preserved as 0 throughout and restored as 0 (never raised to 1).
            cv["n"] = 0
            cv_calls.clear()
            zero_seen = {}

            def work_zero(i):
                if i == 0:
                    zero_seen["outer"] = (blas["n"], cv["n"])
                    masks._threads(lambda j: zero_seen.setdefault("inner", (blas["n"], cv["n"])), [0, 1], workers=2)
                return i

            masks._threads(work_zero, [0, 1], workers=2)
            self.assertEqual(zero_seen, {"outer": (1, 0), "inner": (1, 0)})
            self.assertEqual((blas["n"], cv["n"]), (8, 0))
            self.assertEqual(cv_calls, [])
            self.assertEqual((masks._BLAS_DEPTH, masks._CV_SAVED, masks._BLAS_SAVED), (0, None, []))

        # Setup rollback: when clamping one BLAS handle fails and restoring another also fails,
        # all remaining BLAS handles and cv2 are still restored cleanly.
        cv["n"] = 12
        cv_calls.clear()
        b1, b2, b3 = {"n": 8}, {"n": 6}, {"n": 4}

        def s1(val):
            b1["n"] = val

        def s2_fail_restore(val):
            if val != 1:
                raise RuntimeError("s2 restore failed")
            b2["n"] = val

        def s3_fail_setup(val):
            raise RuntimeError("s3 setup failed")

        setup_controls = (
            (lambda: b1["n"], s1),
            (lambda: b2["n"], s2_fail_restore),
            (lambda: b3["n"], s3_fail_setup),
        )
        with mock.patch.object(masks, "_cv", return_value=fake_cv), \
                mock.patch.object(masks, "_blas_controls", return_value=setup_controls):
            with self.assertRaisesRegex(RuntimeError, "s3 setup failed"):
                masks._threads(lambda i: i, [0, 1], workers=2)
        self.assertEqual((b1["n"], b3["n"], cv["n"]), (8, 4, 12))
        self.assertEqual(cv_calls, [1, 12])
        self.assertEqual((masks._BLAS_DEPTH, masks._CV_SAVED, masks._BLAS_SAVED), (0, None, []))

        # Teardown rollback: when restoring one BLAS handle raises, all remaining BLAS handles
        # and cv2 are still restored, globals are reset, and the restore error propagates.
        cv["n"] = 12
        cv_calls.clear()
        b1, b2, b3 = {"n": 8}, {"n": 6}, {"n": 4}

        def s3_ok(val):
            b3["n"] = val

        teardown_controls = (
            (lambda: b1["n"], s1),
            (lambda: b2["n"], s2_fail_restore),
            (lambda: b3["n"], s3_ok),
        )
        seen_teardown = {}

        def work_teardown(i):
            if i == 0:
                seen_teardown["inside"] = (b1["n"], b2["n"], b3["n"], cv["n"])
            return i

        with mock.patch.object(masks, "_cv", return_value=fake_cv), \
                mock.patch.object(masks, "_blas_controls", return_value=teardown_controls):
            with self.assertRaisesRegex(RuntimeError, "s2 restore failed"):
                masks._threads(work_teardown, [0, 1], workers=2)
        self.assertEqual(seen_teardown["inside"], (1, 1, 1, 1))
        self.assertEqual((b1["n"], b3["n"], cv["n"]), (8, 4, 12))
        self.assertEqual(cv_calls, [1, 12])
        self.assertEqual((masks._BLAS_DEPTH, masks._CV_SAVED, masks._BLAS_SAVED), (0, None, []))

        # When both worker and teardown raise, all other handles + cv2 are restored and worker error wins.
        cv["n"] = 12
        cv_calls.clear()
        b1, b2, b3 = {"n": 8}, {"n": 6}, {"n": 4}

        def work_boom(i):
            raise ValueError("worker boom")

        with mock.patch.object(masks, "_cv", return_value=fake_cv), \
                mock.patch.object(masks, "_blas_controls", return_value=teardown_controls):
            with self.assertRaisesRegex(ValueError, "worker boom"):
                masks._threads(work_boom, [0, 1], workers=2)
        self.assertEqual((b1["n"], b3["n"], cv["n"]), (8, 4, 12))
        self.assertEqual(cv_calls, [1, 12])
        self.assertEqual((masks._BLAS_DEPTH, masks._CV_SAVED, masks._BLAS_SAVED), (0, None, []))

    def test_blas_controls_does_not_permanently_cache_empty_proc_maps(self):
        import ctypes
        import io
        import sys
        import types
        from unittest import mock
        from freedirector.layers import masks

        real_open = open
        maps_pages = [
            "7f00-7f01 r-xp 0000 00:00 0 /usr/lib/libc.so.6\n",
            "7f00-7f01 r-xp 0000 00:00 0 /usr/lib/libopenblas.so.0\n",
        ]
        opens = []

        def fake_open(path, *args, **kwargs):
            if path == "/proc/self/maps":
                opens.append(path)
                return io.StringIO(maps_pages[len(opens) - 1])
            return real_open(path, *args, **kwargs)

        def fake_get():
            return 4

        def fake_set(val):
            pass

        fake_lib = types.SimpleNamespace(openblas_get_num_threads=fake_get, openblas_set_num_threads=fake_set)
        with mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(masks, "_BLAS_CONTROLS", None), \
                mock.patch("builtins.open", side_effect=fake_open), \
                mock.patch.object(ctypes, "CDLL", return_value=fake_lib) as cdll:
            self.assertEqual(masks._blas_controls(), ())
            self.assertIsNone(masks._BLAS_CONTROLS)
            self.assertEqual(len(opens), 1)

            self.assertEqual(masks._blas_controls(), ((fake_get, fake_set),))
            self.assertEqual(masks._BLAS_CONTROLS, ((fake_get, fake_set),))
            self.assertEqual(len(opens), 2)
            cdll.assert_called_once_with("/usr/lib/libopenblas.so.0")

            self.assertEqual(masks._blas_controls(), ((fake_get, fake_set),))
            self.assertEqual(len(opens), 2)

        # On Linux, a transient OSError reading /proc/self/maps does NOT cache () and retries next call.
        transient_opens = []

        def transient_open(path, *args, **kwargs):
            if path == "/proc/self/maps":
                transient_opens.append(path)
                if len(transient_opens) == 1:
                    raise OSError("transient /proc/self/maps error")
                return io.StringIO("7f00-7f01 r-xp 0000 00:00 0 /usr/lib/libopenblas.so.0\n")
            return real_open(path, *args, **kwargs)

        with mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(masks, "_BLAS_CONTROLS", None), \
                mock.patch("builtins.open", side_effect=transient_open), \
                mock.patch.object(ctypes, "CDLL", return_value=fake_lib) as cdll_retry:
            self.assertEqual(masks._blas_controls(), ())
            self.assertIsNone(masks._BLAS_CONTROLS)
            self.assertEqual(len(transient_opens), 1)

            self.assertEqual(masks._blas_controls(), ((fake_get, fake_set),))
            self.assertEqual(masks._BLAS_CONTROLS, ((fake_get, fake_set),))
            self.assertEqual(len(transient_opens), 2)
            cdll_retry.assert_called_once_with("/usr/lib/libopenblas.so.0")

            self.assertEqual(masks._blas_controls(), ((fake_get, fake_set),))
            self.assertEqual(len(transient_opens), 2)

        # On non-Linux (darwin), _blas_controls() permanently caches () without touching /proc/self/maps.
        darwin_opens = []

        def darwin_open(path, *args, **kwargs):
            if path == "/proc/self/maps":
                darwin_opens.append(path)
                raise FileNotFoundError(path)
            return real_open(path, *args, **kwargs)

        with mock.patch.object(sys, "platform", "darwin"), \
                mock.patch.object(masks, "_BLAS_CONTROLS", None), \
                mock.patch("builtins.open", side_effect=darwin_open):
            self.assertEqual(masks._blas_controls(), ())
            self.assertEqual(masks._BLAS_CONTROLS, ())
            self.assertEqual(masks._blas_controls(), ())
            self.assertEqual(len(darwin_opens), 0)

@unittest.skipUnless(CV2, "the layer tools need OpenCV: pip install freedirector[layers]")
class Instances(unittest.TestCase):
    @staticmethod
    def rider(n=30, h=80, w=200):
        """A block moving right 4 px a frame (a bike), a smaller one riding on it, a third that stays (a watcher)."""
        bike, rider, watcher = (np.zeros((n, h, w), bool) for _ in range(3))
        for i in range(n):
            x = 10 + 4 * i
            bike[i, 50:70, x:x + 30] = True
            rider[i, 30:50, x + 8:x + 20] = True
            watcher[i, 20:70, 100:112] = True
        return bike, rider, watcher

    def test_a_lost_instance_is_bridged_along_its_path_and_a_swollen_outline_is_a_lapse(self):
        from freedirector import layers
        bike = self.rider()[0]
        lost = bike.copy()
        lost[10:14] = False                                         # gone behind something for four frames
        lost[20, 0:80, 0:200] = True                                # the tracker took the ground for a frame
        bad = layers.lapses(lost)
        self.assertEqual(np.flatnonzero(bad).tolist(), [10, 11, 12, 13, 20])
        out, done = layers.bridge(lost, bad)
        self.assertEqual(np.flatnonzero(done).tolist(), [10, 11, 12, 13, 20])
        for i in (11, 20):
            self.assertGreater((out[i] & bike[i]).sum() / (out[i] | bike[i]).sum(), 0.85)
        far = bike.copy()
        far[5:25] = False                                           # too long to bridge, but one frame each side
        out, done = layers.bridge(far, layers.lapses(far))
        self.assertEqual(np.flatnonzero(done).tolist(), [5, 6, 23, 24])
        self.assertGreater((out[24] & bike[24]).sum() / bike[24].sum(), 0.85)

    def test_riding_takes_the_rider_and_not_one_who_is_passed_or_slides_by(self):
        from freedirector import layers
        bike, rider, watcher = self.rider()
        self.assertTrue(layers.riding(rider, bike))
        self.assertFalse(layers.riding(watcher, bike))              # touched only while the bike passes
        slider = np.zeros_like(bike)                                # beside it for half the clip, sliding along it
        for i in range(len(bike) // 2):
            x = 10 + 4 * i + 40 - 3 * i
            slider[i, 50:70, max(x, 0):max(x, 0) + 30] = True
        self.assertFalse(layers.riding(slider, bike))

    def test_touching_keeps_what_is_on_the_subject_and_leaves_the_others_of_its_kind(self):
        from freedirector import layers
        subject = np.zeros((1, 200, 360), bool)
        subject[0, 60:100, 150:180] = True
        riders = np.zeros_like(subject)
        riders[0, 40:62, 155:170] = True                             # on it
        riders[0, 40:62, 300:315] = True                             # watching from the fence
        got = layers.touching(riders, subject)
        self.assertTrue(got[0, 50, 160] and not got[0, 50, 305])
        self.assertFalse(layers.touching(riders, subject, reach=1, share=0.5).any())    # most of neither is on it

    def test_a_frame_in_which_the_tracker_let_go_takes_the_outline_of_the_whole_frames_beside_it(self):
        from freedirector import layers
        masks = np.zeros((12, 40, 60), bool)
        masks[:8, 8:32, 20:40] = True                              # a figure that stands, then is gone
        lapse = masks.copy()
        lapse[4, 14:32, 20:40] = False                             # one frame keeps a quarter of it
        out = layers.mended(lapse)
        self.assertTrue((out == masks).all())                      # that frame whole again, the empty ones empty
        small = masks.copy()
        small[:, 20:32] = False                                    # half the size all clip long: that is its size
        self.assertTrue((layers.mended(small) == small).all())

    def test_closed_shuts_a_gap_at_the_frame_edge_and_keeps_the_outline(self):
        from freedirector import layers
        wheel = np.zeros((1, 60, 80), bool)
        wheel[0, 10:50, 0:30] = True
        wheel[0, 25:35, 0:12] = False                               # the hub left out, open to the frame's edge
        out = layers.closed(wheel, 8)
        self.assertTrue(out[0, 25:35, 0:12].all())
        self.assertFalse(out[0, :8].any() or out[0, :, 34:].any())

    def test_scraps_are_small_pieces_touching_the_subject_and_a_bystander_is_not_one(self):
        from freedirector import layers
        bike = np.zeros((2, 60, 80), bool)
        bike[:, 20:50, 0:30] = True
        front = np.zeros_like(bike)
        front[:, 30:36, 30:36] = True                               # the hub read as another instance, touching
        front[1, 5:58, 50:70] = True                                # a bystander beside it, larger than a scrap
        front[1, 40:50, 31:50] = True
        out = layers.scraps(front, bike)
        self.assertTrue(out[0, 30:36, 30:36].all())
        self.assertTrue(out[1, 30:36, 30:36].all())
        self.assertFalse(out[1, 40:50, 31:50].any() or out[1, :, 50:70].any())  # the bystander's foot on it stays
        half = np.zeros_like(bike)                                  # half a wheel at the frame's edge
        half[:, 20:50, 0:8] = True
        bike2 = bike.copy()
        bike2[:, 20:50, 0:8] = False
        self.assertTrue(layers.scraps(half, bike2)[:, 20:50, 0:8].all())

    def test_thin_finds_the_strand_on_the_subject_not_the_body(self):
        from freedirector import layers
        front, where = np.zeros((1, 60, 80), bool), np.zeros((1, 60, 80), bool)
        front[0, 10:50, 40:70] = True                               # a spectator's body
        front[0, 20:40, 30:33] = True                               # a 3 px strand along a wheel's rim
        where[0, 15:45, 15:38] = True                               # where the rider and the wheel are
        out = layers.thin(front, where)
        self.assertTrue(out[0, 20:40, 30:33].all())
        self.assertFalse(out[0, 10:50, 42:70].any())

    def test_held_drops_what_is_kept_where_it_is_the_cast(self):
        from freedirector import layers
        front, cast = np.zeros((2, 40, 60), bool), np.zeros((2, 40, 60), bool)
        front[:, 5:15, 5:15] = True                                 # a bystander
        front[:, 25:35, 30:40] = True                               # a "person" in the reflection
        cast[:, 24:36, 28:42] = True
        out = layers.held(front, cast)
        self.assertTrue(out[:, 5:15, 5:15].all() and not out[:, 25:35, 30:40].any())

    def test_steady_cast_takes_a_frame_whose_cast_flips_from_its_neighbours_moved_with_the_feet(self):
        from freedirector import layers
        bike = self.rider()[0]
        cast = layers.down(bike, 6) & ~bike
        flipped = cast.copy()
        flipped[12, 0:50, :] = True                                 # half the crowd read as its shadow
        flipped[18] = False                                         # and nothing
        out, changed = layers.steady_cast(flipped, bike)
        self.assertEqual(np.flatnonzero(changed).tolist(), [12, 18])
        for i in (12, 18):
            self.assertGreater((out[i] & cast[i]).sum() / (out[i] | cast[i]).sum(), 0.8)
        self.assertTrue(np.array_equal(out[5], cast[5]))
        none = np.zeros_like(cast)                                  # no shadow at all, and a blob for a frame
        none[12, 0:50, :] = True
        out, changed = layers.steady_cast(none, bike)
        self.assertEqual((np.flatnonzero(changed).tolist(), int(out.sum())), ([12], 0))

    def test_voted_cast_drops_the_ground_s_shade_and_keeps_the_shadow_that_follows(self):
        from freedirector import layers
        bike = self.rider()[0]
        shadow = layers.down(bike, 8) & ~bike                       # moves with the bike, 4 px a frame
        cast = shadow.copy()
        cast[:16, 72:78, 175:179] = True                            # a ridge's shade, read as the bike's for a while
        for i in range(16, 30, 2):                                  # and then in every other frame
            cast[i, 72:78, 175:179] = True
        out, dropped = layers.voted_cast(cast, bike)
        self.assertFalse((out & ~shadow).any())
        self.assertGreater((out & shadow).sum() / shadow.sum(), 0.99)
        self.assertGreater(dropped[10], 0.0)
        self.assertEqual(float(dropped[17]), 0.0)
        still = np.zeros_like(bike)                                 # a subject that keeps its ground keeps its shade
        still[:, 50:70, 60:90] = True
        shade = layers.down(still, 8) & ~still
        out, _ = layers.voted_cast(shade, still)
        self.assertTrue(np.array_equal(out, shade))

    def test_still_cast_refuses_a_reading_a_standing_subject_has_in_a_few_frames_only(self):
        from freedirector import layers
        man = np.zeros((40, 60, 80), bool)
        man[:, 10:50, 30:40] = True
        dark = np.zeros_like(man)
        dark[5:9, 20:30, 40:60] = True                              # coats passing behind him for four frames
        out, refused = layers.still_cast(dark, man)
        self.assertTrue(refused)
        self.assertFalse(out.any())
        shade = layers.down(man, 6) & ~man                          # his own shade, every frame
        out, refused = layers.still_cast(shade, man)
        self.assertFalse(refused)
        self.assertTrue(np.array_equal(out, shade))
        walker = np.zeros_like(man)                                 # one who walks: a few frames may be all there is
        for i in range(40):
            walker[i, 10:50, i:i + 10] = True
        self.assertFalse(layers.still_cast(dark, walker)[1])

    def test_own_shade_keeps_the_shadow_that_moves_and_drops_the_ground_s_own_shade(self):
        from freedirector import layers
        bike = self.rider()[0]
        n = len(bike)
        frames = np.full(bike.shape + (3,), 150, np.uint8)
        frames[:, 72:80, 150:190] = 60                              # a dark stretch of road that never moves
        shadow = np.zeros_like(bike)
        for i in range(n):
            x = 10 + 4 * i
            shadow[i, 70:78, x:x + 30] = True
            frames[i][shadow[i]] = 70
            frames[i][bike[i]] = 230
        cast = shadow.copy()
        cast[10:13, 72:80, 150:190] = True                          # read as the bike's in a few frames
        out = layers.own_shade(frames, cast, bike)
        self.assertFalse(out[10:13, 72:80, 150:190].any())
        self.assertGreater((out & shadow).sum() / shadow.sum(), 0.97)

    def test_own_shade_drops_the_far_ground_shade_of_a_piece_that_meets_the_subject(self):
        from freedirector import layers
        bike = self.rider()[0]
        n = len(bike)
        frames = np.full(bike.shape + (3,), 150, np.uint8)
        frames[:, 70:80, 120:200] = 60                              # the dark under a ramp, never moving
        shadow = np.zeros_like(bike)
        for i in range(n):
            x = 10 + 4 * i
            shadow[i, 70:76, x:x + 30] = True
            frames[i][shadow[i]] = 70
            frames[i][bike[i]] = 230
        cast = shadow.copy()
        cast[20:23, 70:80, 100:200] = True                          # the bike rolls past it and takes it in
        out = layers.own_shade(frames, cast, bike)
        self.assertFalse(out[20:23, 70:80, 185:200].any())          # the far part goes
        self.assertGreater((out & shadow).sum() / shadow.sum(), 0.95)   # the shadow at the wheel stays


if __name__ == "__main__":
    unittest.main()
