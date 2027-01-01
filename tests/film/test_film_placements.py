# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The agent-facing film guides, on a small take with a cut and one-frame occlusion."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from freedirector.vision import regions
from freedirector.inference import sampler
from freedirector.harness import call, client, replay, trace
from freedirector.worker import Masks, Worker


class Placement(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)
        self.enterContext(patch.object(client, "JOBS", str(self.d)))
        self.enterContext(patch.object(client, "OUT", str(self.d)))
        self.take = self.d / "take"
        self.take.mkdir()
        self.canvas = (128, 64, 22)
        rec = dict(job=dict(id="take", kind="import"), canvas=self.canvas)
        (self.take / "record.json").write_text(json.dumps(rec))
        self.track = [[40, 24, 0]] * 22
        self.whole = dict(box=[0, 0, 1, 1], feather=0)

    def test_missing_entry_lists_actual_source_steps(self):
        from freedirector.harness import ToolError
        from freedirector.harness.rendering.placements import _entry
        with patch.object(client, "trajectory", return_value=dict(states=[dict(step=6), dict(step=5)])):
            with self.assertRaisesRegex(ToolError, r"take .*step 3.*\[5, 6\].*repair"):
                _entry("take", 3)

    def test_shot_and_path_return_branch_fields(self):
        args = dict(donor="take", first=17, end=22, frames=22)
        shot = call("reference_shot", args)
        call("branch", dict(source="take", **shot), dry_run=True)
        self.assertEqual(shot["state_ops"][0]["count"], 2)
        with self.assertRaisesRegex(ValueError, "whole latent"):
            call("reference_shot", dict(args, first=16))
        path = [dict(dst_frame=1, dx=0, dy=0), dict(dst_frame=2, src_frame=3, dx=1/8, dy=0)]
        a = dict(donor="take", src_frame=0, donor_mask=self.whole, mask=self.whole, path=path)
        moves = call("reference_path", a)
        call("branch", dict(source="take", mask=self.whole, **moves), dry_run=True)
        self.assertEqual([o["src_frame"] for o in moves["state_ops"]], [0, 3])
        self.assertEqual(moves["state_ops"][1]["affine"][2], -0.25)
        for p in [dict(degrees=45), dict(scale=0), dict(pivot=[1.1, 0.5]), dict(dx=1.)]:
            with self.subTest(p=p), self.assertRaises(ValueError):
                call("reference_path", dict(a, path=[dict(path[0], **p)]))

    def test_triple_about_off_center_point_and_rotate_on_rectangular_canvas(self):
        # Donor point (40,8). One cell right becomes three cells down after rotation.
        path = [dict(dst_frame=2, dx=0, dy=0, scale=3, degrees=90, pivot=[40/128, 8/64])]
        x = torch.zeros(1, 7, 4, 8)
        src = dict(video=x.clone(), geometry=self.canvas, eps=x)
        src["video"][0, 0, 0, 2:4] = torch.tensor([4., 12.])
        ops = call("reference_path", dict(donor="take", src_frame=0, donor_mask=self.whole,
                                         mask=self.whole, aspect=2, path=path))
        job = dict(source="take", mask=self.whole, **ops)
        val, _, _ = Worker.state_ops(Masks("cpu"), job, src, sampler.canvas(*self.canvas), x, 0.5)
        torch.testing.assert_close(val[0, 2, [0, 3], 2], torch.tensor([2., 6.]))
        self.assertFalse(val[:, :2].any() or val[:, 3:].any())

    def test_expression_replays_and_vetoes_occlusion(self):
        protected = torch.zeros(22, 64, 128, dtype=torch.bool)
        protected[4, 24, 48] = True
        regions.save_pixels(self.d / "block.npz", protected.numpy())
        self.track[6] = None
        args = dict(source="take", track=self.track, radii=[17, 6], pad=1, protect_pixels=str(self.d / "block.npz"))
        call("sweep_mask", args, dry_run=True)
        self.assertFalse((self.d / "guides").exists())
        with trace(str(self.d / "trace.json")):
            result = call("sweep_mask", args)
        region = result["mask"]
        active = torch.load(region["latent_file"], weights_only=True)
        hold = torch.load(region["protect"]["latent_file"], weights_only=True)
        self.assertTrue(torch.equal(~active, hold))
        self.assertEqual(active[1].nonzero().tolist(), [[1, 1]])
        self.assertFalse(active[2].any())
        self.assertEqual(result["cells"], int(active.sum()))
        self.assertEqual(result["coverage"]["grid"], [7, 4, 8])
        self.assertEqual(region["feather"], 0)
        self.assertEqual(replay(str(self.d / "trace.json"))["summary"], {"same": 1})
        call("branch", dict(source="take", mask=region), dry_run=True)

    def test_guarded_region_uses_recorded_steps_and_the_core_only_inside_safety(self):
        heat = torch.ones(3, 7, 2, 4)
        heat[0, :, :, 3] = 100
        torch.save(dict(maps=dict(joy=heat), map_steps=dict(joy=[1, 6, 7])), self.take / "traj.pt")
        candidate = torch.ones(7, 4, 8, dtype=torch.bool)
        candidate[:, :, 1] = False
        torch.save(candidate, self.d / "candidate.pt")
        protected = torch.zeros(22, 64, 128, dtype=torch.bool)
        protected[2, 3, 3] = True
        torch.save(protected, self.d / "protected.pt")
        a = dict(source="take", candidate=dict(latent_file=str(self.d / "candidate.pt")),
                 core=dict(box=[0, 0, .25, .5]), protect_pixels=str(self.d / "protected.pt"),
                 attention=dict(job="take", steps=[6, 7], name="joy"))
        use = call("guarded_region", a)
        mask = torch.load(use["mask"]["latent_file"], weights_only=True)
        self.assertEqual(mask[1].nonzero().tolist(), [[1, 0]])
        self.assertEqual(use["cells"], 13)
        for change in [dict(core=None), dict(candidate=dict(self.whole, feather=1)),
                       dict(source="../unknown"), dict(protect_pixels=str(self.d / "candidate.pt")),
                       dict(attention=dict(a["attention"], name="absent")),
                       dict(attention=dict(a["attention"], steps=[6, 6]))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                call("guarded_region", dict(a, **change))

    def test_registered_entry_has_exact_hold_noise_residual_and_corner_lift(self):
        # Nonzero residual and a donor translating in the opposite direction to the head.
        base = torch.arange(4.).view(1, 1, 4, 1).expand(1, 7, 4, 8).clone()
        base[:, 4] += torch.arange(8.)
        state = dict(step=6, sigma=.25, x=base + 100)
        torch.save(dict(video=base, states=[state]), self.take / "traj.pt")
        mask = torch.zeros_like(base[0], dtype=torch.bool)
        mask[1, 1, 1:4] = True
        mask[2, 1, 2:5] = True
        torch.save(mask, self.d / "patch.pt")
        poses = [dict(dst_frame=1, center=[40, 24], src_frame=4, donor_center=[72, 24], ramp=.5),
                 dict(dst_frame=2, center=[56, 24], src_frame=4, donor_center=[56, 24])]
        args = dict(source="take", donor="take", start=6, mask=dict(latent_file=str(self.d / "patch.pt")),
                    poses=poses, mix=.5, lift=16, radius=16)
        call("warp_entry", args, dry_run=True)
        for bad in (dict(radius=0), dict(donor_radius=-1), dict(source_scale_x=0), dict(donor_scale=[1, 0])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                call("warp_entry", dict(args, **bad), dry_run=True)
        self.assertFalse((self.d / "guides").exists())
        branch = call("warp_entry", args)
        call("branch", branch, dry_run=True)
        edited = torch.load(branch["extra"]["state"]["file"], weights_only=True)
        self.assertTrue(torch.equal(edited[:, ~mask], state["x"][:, ~mask]))
        delta = edited - state["x"]
        torch.testing.assert_close(delta[0, 1, 1, 1:4], .75 * torch.tensor([1.125, 1., 1.625]))
        torch.testing.assert_close(delta[0, 2, 1, 2:5], .75 * torch.tensor([1.5, 1.5, 2.5]))
        for bad in [dict(poses=poses[:1]), dict(poses=poses[::-1]), dict(start=5), dict(radius=0),
                    dict(poses=[dict(poses[0], src_frame=7), poses[1]]), dict(donor_scale=[1, 0])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                call("warp_entry", dict(args, **bad))

    def test_feature_entry_transfers_signal_before_readout_with_both_solvers(self):
        # Each of three channels has a different response axis. The RGB head must never run.
        class Hidden(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = self.b0 = self.b1 = self.b2 = torch.nn.Identity()
                self.out = torch.nn.Conv2d(3, 3, 3, bias=False)
                weight = torch.zeros_like(self.out.weight)
                weight[:, :, 1, 1] = torch.diag(torch.tensor([3., 2., 1.]))
                self.out.weight.data.copy_(weight)
                self.out.register_forward_hook(self.forbid)

            def forbid(self, *args):
                raise AssertionError("RGB head ran")

            def up1(self, x):
                return x.repeat_interleave(4, dim=1)

            up2 = up1

        base = torch.zeros(3, 7, 4, 8)
        base[0, :2, 1:3, 1:3] = 1
        state = dict(step=7, sigma=.5, x=base + 5)
        torch.save(dict(video=base, states=[state]), self.take / "traj.pt")
        mask = torch.zeros_like(base[0], dtype=torch.bool)
        mask[[5, 6], 1:3, 4:6] = True
        torch.save(mask, self.d / "plate.pt")
        region = dict(latent_file=str(self.d / "plate.pt"))
        path = [dict(src_frame=i, dst_frame=i+5, dx=3/8, dy=0) for i in range(2)]
        moves = call("reference_path", dict(donor="take", src_frame=0, donor_mask=self.whole, mask=region, path=path))
        a = dict(source="take", start=7, mask=region, **moves)
        with patch("freedirector.control.latent_tools.Preview") as preview:
            preview.return_value.model = Hidden()
            call("feature_entry", a, dry_run=True)
            preview.assert_not_called()
            for count in (0, 5):
                branch = call("feature_entry", dict(a, iterations=count))
                call("branch", branch, dry_run=True)
                edited = torch.load(branch["extra"]["state"]["file"], weights_only=True)
                self.assertTrue(torch.equal(edited[:, ~mask], state["x"][:, ~mask]))
                self.assertTrue((edited[0, mask] > 5.05).all())
                self.assertFalse((edited[1:] != state["x"][1:]).any())
            op = moves["state_ops"][0]
            for bad in [dict(full_state=True), dict(donor="other"), dict(src_frame=7),
                        dict(donor_mask=dict(box=[.7, .7, 1, 1])), dict(count=2)]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    call("feature_entry", dict(a, state_ops=[dict(op, **bad), moves["state_ops"][1]]))
            with self.assertRaisesRegex(ValueError, "every active slice"):
                call("feature_entry", dict(a, state_ops=[op]))

    def test_smaller_retry_restores_old_support_and_holds_approved_parent(self):
        base = torch.arange(4.).view(1, 1, 4, 1).expand(1, 7, 4, 8).clone()
        prior = self.d / "prior"
        prior.mkdir()
        (prior / "record.json").write_text(json.dumps(dict(job=dict(id="prior", kind="branch"), canvas=self.canvas)))
        for path, offset in [(self.take, 10), (prior, 90)]:
            torch.save(dict(video=base, states=[dict(step=6, sigma=.5, x=base + offset)]), path / "traj.pt")
        old = torch.zeros_like(base[0], dtype=torch.bool)
        old[1, 1, 0:2] = True
        small = torch.zeros_like(old)
        small[1, 1, 1:3] = True
        for name, mask in [("old", old), ("new", small)]:
            torch.save(mask, self.d / (name + ".pt"))
        args = dict(source="take", parent="prior", donor="take", start=6, mix=.5, lift=16, donor_follow=.5,
                    poses=[dict(dst_frame=1, src_frame=1, center=[24, 24], donor_center=[24, 24])], radius=16,
                    mask=dict(latent_file=str(self.d / "new.pt")), restore=dict(latent_file=str(self.d / "old.pt")))
        branch = call("warp_entry", args)
        call("branch", branch, dry_run=True)
        state = torch.load(branch["extra"]["state"]["file"], weights_only=True)
        self.assertEqual(branch["source"], "prior")
        self.assertTrue(torch.equal(torch.load(branch["mask"]["latent_file"], weights_only=True), old | small))
        self.assertTrue(torch.equal(state[:, ~(old | small)], (base + 90)[:, ~(old | small)]))
        torch.testing.assert_close(state[0, 1, 1, :3], torch.tensor([11., 11., 11.375]))
        del args["parent"]
        with self.assertRaisesRegex(ValueError, "restore requires"):
            call("warp_entry", args)
