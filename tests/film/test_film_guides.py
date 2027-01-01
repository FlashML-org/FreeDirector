# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Film guides run on CPU, including the normal branch validator and worker state operations."""
import unittest

import torch

from freedirector.inference import sampler
from freedirector.film.guides import sweep_mask, guarded_region, reference_path, reference_shot
from freedirector.harness import call
from freedirector.worker import Masks, Worker


class Alignment(unittest.TestCase):
    def test_ordered_match_repeats_only_compatible_groups_and_respects_the_requested_window(self):
        from freedirector.film.guides import _groups, group_map
        target, donor = _groups(39), _groups(56)
        def choose(ids, **spec):
            return group_map(spec, target, ids, donor, same_time=False)

        self.assertEqual(choose([1, 2, 3], window=[1, 5]), [1, 1, 1])
        self.assertEqual(choose(range(7), window=[17, 39]), list(range(5, 12)))
        # The one-frame group has only one possible match. The preceding samples must stay before it.
        self.assertEqual(choose([2, 3, 4, 5, 6], window=[13, 34]), [4, 4, 4, 5, 9])
        self.assertEqual(choose([1, 2], frames=[9, 2]), [3, 1])
        for invalid in (dict(window=[0, 3]), dict(window=[18, 22]), dict(window=[1, 18]),
                        dict(window=[0, 57]), dict(window=[0, 22], frames=[0, 1]), dict(frames=[0, 56])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                choose([0, 1], **invalid)


class Visibility(unittest.TestCase):
    def setUp(self):
        self.protect = torch.zeros((22, 64, 96), dtype=torch.bool)
        self.all = torch.ones((7, 4, 6), dtype=torch.bool)
        self.track = [(24, 24, 0)] * 22

    def test_last_frame_of_group_can_veto_one_cell_and_its_neighbors(self):
        self.protect[4, 31, 32] = True
        self.protect[17, 0, 0] = True
        plain = guarded_region(self.all, self.protect)
        self.assertEqual((~plain).nonzero().tolist(), [[1, 1, 2], [5, 0, 0]])
        padded = guarded_region(self.all, self.protect, pad=1)
        self.assertEqual((~padded[1]).nonzero().tolist(), [[1, 1], [1, 2], [2, 1], [2, 2]])
        self.assertEqual(int((~padded).sum()), 5)
        self.assertTrue(self.all.all())

    def test_sweep_tilt_singletons_and_missing_observation(self):
        self.track[4] = (40, 24, 0)
        self.track[6] = None
        self.track[17] = (24, 24, 1)
        self.track[21] = (72, 40, 0)
        keep = sweep_mask(self.track, self.protect, radii=(17, 5))
        self.assertEqual(keep.shape, self.all.shape)
        self.assertEqual(keep[0].sum(), 3)
        self.assertEqual(keep[1].sum(), 4)
        self.assertFalse(keep[2].any())
        self.assertEqual(keep[5].nonzero().tolist(), [[0, 0], [1, 1], [2, 2]])
        self.assertTrue(keep[6, 2, 4])

    def test_local_normalization_core_cannot_reopen_protected_or_outside_cells(self):
        # The last token is hot but outside the candidate. An unrelated slice is 100x brighter.
        heat = torch.tensor([0., 1., 100.]).expand(7, 2, 3).clone()
        heat[1] *= 100
        heat[2] = 0
        self.all[:, :, 3:] = False
        self.all[4] = False
        core = torch.zeros_like(self.all)
        core[:, 0, [0, 5]] = True
        self.protect[2, 0, 0] = True
        keep = guarded_region(self.all, self.protect, attention=heat, core=core, threshold=0.5)
        # First three interpolated values 0, .25, .75. Only the last clears half the local range.
        self.assertEqual(keep[0, 0].tolist(), [True, False, True, False, False, False])
        self.assertEqual(keep[1].sum(), 4)
        self.assertEqual(keep[2].nonzero().tolist(), [[0, 0]])
        self.assertFalse(keep[4].any())
        self.assertFalse((keep & ~self.all).any())

    def test_flat_attention_preserves_only_visible_inner_ellipse(self):
        self.protect[4, 24, 24] = True
        keep = sweep_mask(self.track, self.protect, radii=(32, 20), core_radii=(10, 10),
                               attention=torch.ones(7, 2, 3))
        self.assertFalse(keep[1].any())
        self.assertEqual(keep.sum(), 6)
        self.assertEqual(keep[:, 1, 1].sum(), 6)

    def test_validate_time_canvas_and_attention_before_use(self):
        for bad in [self.protect[:5], self.protect[:-1], self.protect[:, :, :-16], self.protect.float()]:
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                guarded_region(self.all, bad)
        for args in [dict(pad=-1), dict(pad=0.1), dict(threshold=1.1), dict(core=self.all[:-1]),
                     dict(attention=self.all.float()), dict(attention=torch.full((7, 2, 3), float("nan")))]:
            with self.subTest(keys=args.keys()), self.assertRaises(ValueError):
                guarded_region(self.all, self.protect, **args)
        for track, radii in [(self.track[:-1], (1, 1)), (self.track, (1, 0)),
                             ([(24, 24, float("nan"))] * 22, (5, 4))]:
            with self.assertRaises(ValueError):
                sweep_mask(track, self.protect, radii=radii)


class Shot(unittest.TestCase):
    def test_whole_shot_mask_and_worker_agree_at_both_cuts(self):
        cv = sampler.canvas(64, 32, 39)
        x = torch.zeros(1, 12, 2, 4)
        src = dict(video=x, eps=x)
        masks = Masks("cpu")
        video = torch.arange(1., 8.).view(1, 7, 1, 1).expand(1, 7, 4, 6)
        masks.traj_cache["ref"] = dict(geometry=(96, 64, 22), video=video)
        args = reference_shot("ref", frames=39, first=17, end=34, src_frame=1, gain=0.8)
        job = dict(source="take", start=4, start_reason="Guide the whole shot.", **args)
        call("branch", job, dry_run=True)
        active = masks.edit_region(args["mask"], "take", src, cv)
        self.assertEqual(active.flatten(1).any(1).nonzero().flatten().tolist(), list(range(5, 10)))
        out, _, _ = Worker.state_ops(masks, job, src, cv, x, 0.25)
        expected = x.clone()
        expected[:, 5:10] = torch.arange(2., 7.).view(1, 5, 1, 1) * 0.6
        torch.testing.assert_close(out, expected)

    def test_tail_and_unaligned_shots(self):
        args = reference_shot("ref", frames=107, first=68, end=107)
        op, = args["state_ops"]
        self.assertEqual((op["dst_frame"], op["count"]), (20, 12))
        for first, end in [(66, 107), (68, 106), (68, 68), (68, 0), (-1, 68), (68, 124)]:
            with self.subTest(first=first, end=end), self.assertRaises(ValueError):
                reference_shot("ref", frames=107, first=first, end=end)


class Carry(unittest.TestCase):
    def test_worker_uses_absolute_offsets_keeps_destination_noise_and_holds_other_cells(self):
        cv = sampler.canvas(96, 64, 22)
        x = torch.zeros(1, 7, 4, 6)
        eps = torch.arange(7.).view(1, 7, 1, 1).expand_as(x)
        src = dict(eps=eps, video=x.clone(), geometry=(96, 64, 22))
        src["video"][0, 1, :2, :2] = 12
        masks = Masks("cpu")
        donor_mask = dict(box=[0, 0, 1/3, 0.5])
        target = dict(box=[0, 0, 1, 1], feather=0)
        ops = reference_path("take", donor_mask, 1, target, [(2, 1/3, 0), (4, 2/3, 0.5)], gain=0.5)
        job = dict(source="take", mask=target, state_ops=ops, start=5, start_reason="Keep the donor pose.")
        call("branch", job, dry_run=True)
        out, noise, _ = Worker.state_ops(masks, job, src, cv, x, 0.25)
        expected = torch.zeros_like(x)
        expected[0, 2, :2, 2:4] = (12 * 0.75 + 2 * 0.25) / 2
        expected[0, 4, 2:, 4:] = (12 * 0.75 + 4 * 0.25) / 2
        torch.testing.assert_close(out, expected)
        self.assertTrue(torch.equal(noise, eps))

    def test_invalid_paths(self):
        for path in [[], [(0, 0, 0), (0, 0, 0)], [(-1, 0, 0)], [(1, 0, float("nan"))], [(1, 1, 0)]]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                reference_path("take", {}, 1, {}, path)
