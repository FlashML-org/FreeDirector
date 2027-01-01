# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Entry tensors of the real worker ops, without loading a model."""
import unittest

import torch

from freedirector.inference import sampler, transfer
from freedirector.harness import ToolError, call
from freedirector.worker import Masks, Worker

ALL = {"box": [0, 0, 1, 1]}
LEFT = {"box": [0, 0, 0.5, 1]}
RIGHT = {"box": [0.5, 0, 1, 1]}


class Transfer(unittest.TestCase):
    def setUp(self):
        self.cv = sampler.canvas(64, 32, 5)
        self.x = torch.full((1, 2, 2, 4), 2.0)
        self.src = dict(eps=torch.full_like(self.x, 4), video=torch.zeros_like(self.x))
        video = torch.arange(4.0).expand_as(self.x)
        self.donor = dict(geometry=(64, 32, 5), video=video, eps=torch.full_like(video, 10),
                          states=[dict(sigma=0.25, x=video + 20)])
        self.masks = Masks("cpu")
        self.masks.traj_cache["ref"] = self.donor
        self.op = dict(type="reference", mask=ALL, donor="ref", src_frame=0, dst_frame=1)
        self.job = dict(source="take", mask=ALL, state_ops=[self.op])

    def run_ops(self):
        return Worker.state_ops(self.masks, self.job, self.src, self.cv, self.x, 0.25)[:2]

    def test_clean_under_destination_noise_and_protected_outer_mask(self):
        self.job["mask"] = dict(ALL, protect=RIGHT)
        self.op.update(gain=0.5, affine=[1, 0, 1, 0, 1, 0], donor_mask=RIGHT)
        x, eps = self.run_ops()
        torch.testing.assert_close(x[0, 1, 0], torch.tensor([2.25, 2.625, 2, 2]))
        self.assertTrue(torch.equal(x[:, 0], self.x[:, 0]))
        self.assertTrue(torch.equal(eps, self.src["eps"]))

    def test_rigid_sequence_moves_noise_only_on_donor_support(self):
        self.op.update(dst_frame=0, count=2, full_state=True, donor_mask=LEFT)
        x, eps = self.run_ops()
        self.assertTrue(torch.equal(eps[..., :2], torch.full_like(eps[..., :2], 10)))
        self.assertTrue(torch.equal(eps[..., 2:], self.src["eps"][..., 2:]))
        self.assertEqual(x[0, :, 0].tolist(), [[20, 21, 2, 2]] * 2)
        self.donor["states"].clear()
        with self.assertRaisesRegex(ValueError, "sigma"):
            self.run_ops()

    def test_grid_boundaries_and_masked_interpolation(self):
        support = torch.ones_like(self.x[0], dtype=torch.bool)
        support[..., 2:] = False
        self.donor["video"] = self.donor["video"].clone()
        self.donor["video"][..., 2:] = 1000
        x, _ = transfer.reference(self.x, self.src["eps"], 0.25, ~torch.zeros_like(support), self.donor,
                                  support, 0, 0, affine=[1, 0, 0.2, 0, 1, 0])
        self.assertAlmostEqual(float(x[0, 0, 0, 1]), 1.75, places=5)
        self.assertTrue(torch.equal(x[..., 2:], self.x[..., 2:]))
        self.op.update(count=2)
        with self.assertRaisesRegex(ValueError, "latent range"):
            self.run_ops()

    def test_branch_and_edit_list_specs(self):
        for args in [self.job, dict(source="take", edits=[dict(name="place", start=1, mask=ALL, state_ops=[self.op])])]:
            call("branch", args, dry_run=True)
        for key, value in [("donor", "../bad"), ("gain", 2), ("seed", 0), ("affine", [1])]:
            with self.assertRaises(ToolError):
                call("branch", dict(self.job, state_ops=[dict(self.op, **{key: value})]), dry_run=True)

    def test_two_motifs_share_only_the_cut_slice(self):
        from unittest.mock import patch
        ops = [dict(type="cross_cut", mask=mask, src_frame=i, dst_frame=1, gain=g)
               for i, (mask, g) in enumerate([(LEFT, 0.58), (RIGHT, 0.70)])]
        self.job.update(state_ops=ops)
        self.src["video"][:, 0] = 2
        self.src["video"][:, 1] = 3
        self.masks.traj_cache["base"] = dict(video=torch.ones_like(self.x))
        with patch("freedirector.worker._import_of", return_value="base"):
            x, eps = self.run_ops()
        torch.testing.assert_close(x[0, 1, 0], torch.tensor([2.435, 2.435, 3.05, 3.05]))
        self.assertTrue(torch.equal(x[:, 0], self.x[:, 0]))
        self.assertTrue(torch.equal(eps, self.src["eps"]))
        call("branch", self.job, dry_run=True)
        with self.assertRaisesRegex(ToolError, "does not use"):
            call("branch", dict(self.job, state_ops=[dict(ops[0], full_state=True)]), dry_run=True)
        with self.assertRaisesRegex(ValueError, "grids"):
            transfer.cross_cut(self.x, 0.25, None, self.x, self.x[:, :1], 0, 1)

    def test_find_import_or_reject_unaligned_chain(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from freedirector.worker import _import_of

        with tempfile.TemporaryDirectory() as folder, patch("freedirector.worker.JOBS", folder):
            for name, parent, kind in [("x", "y", "repair"), ("y", "z", "branch"), ("z", None, "import"),
                                       ("b", "z", "clip"), ("loop", "loop", "branch")]:
                path = Path(folder, name)
                path.mkdir()
                (path / "record.json").write_text(json.dumps(dict(job=dict(source=parent, kind=kind))))
            self.assertEqual(_import_of("x"), "z")
            for source in ("b", "loop", "z", "../z"):
                with self.assertRaisesRegex(ValueError, "edited source"):
                    _import_of(source)
