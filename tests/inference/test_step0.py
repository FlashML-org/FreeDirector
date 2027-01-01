# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The state entering step 0 is pure noise (sigma 1): state ops that read the take's signal refuse it,
renoise replaces the noise in its region (no model or GPU needed).

    python -m unittest tests.inference.test_step0
"""
import tempfile
import types
import unittest
from unittest import mock

import torch

from freedirector.inference import sampler
from freedirector.harness import ToolError, call, client
from freedirector.worker import Worker

CV = sampler.canvas(960, 544, 124)
BOX = {"box": [0.2, 0.2, 0.6, 0.8]}


class StateAtStepZero(unittest.TestCase):
    def test_signal_is_refused_at_sigma_one(self):
        x = torch.randn(4, 8)
        with self.assertRaises(ValueError):
            sampler.signal(x, x, 1.0)

    def test_renoise_replaces_the_noise(self):
        """It computed noised(signal(x, eps, 1), fresh, 1) = 0 * inf: NaN in the region, on which the
        model's first step failed (the eggs counts' Cholesky errors)."""
        eps = torch.randn(1, 4, CV.latent_frames, 34, 60)
        x = eps.half().float()                                  # the stored state (fp16)
        region = torch.zeros(CV.latent_frames, 34, 60, dtype=torch.bool)
        region[:, 10:20, 20:40] = True
        stub = types.SimpleNamespace(dev="cpu", lat_mask=lambda spec, src_id, src, cv: region.float())
        job = {"source": "take", "state_ops": [{"type": "renoise", "mask": BOX, "seed": 3}]}
        x1, eps1, _ = Worker.state_ops(stub, job, {"eps": eps}, CV, x, 1.0)
        fresh = torch.randn(x.shape, generator=torch.Generator("cpu").manual_seed(3))
        self.assertTrue(torch.equal(x1, torch.where(region, fresh, x)))
        self.assertTrue(torch.equal(eps1, torch.where(region, fresh, eps)))


class BranchAtStepZero(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE"):
            patch = mock.patch.object(client, name, tmp.name)
            patch.start()
            self.addCleanup(patch.stop)

    def branch(self, op):
        return call("branch", {"source": "take", "start": 0, "start_reason": "redraw from pure noise",
                               "state_ops": [op]}, dry_run=True)

    def test_ops_that_read_the_signal_are_refused(self):
        for op in ({"type": "move", "mask": BOX, "dx": 0.1}, {"type": "mirror", "mask": BOX},
                   {"type": "remove", "mask": BOX}, {"type": "transform", "mask": BOX, "dx": 0.1},
                   {"type": "duplicate", "mask": BOX, "dx": 0.1}, {"type": "zoom", "end_scale": 1.2}):
            with self.subTest(op=op["type"]), self.assertRaisesRegex(ToolError, "pure noise"):
                self.branch(op)

    def test_renoise_and_reframe_are_queued(self):
        for op in ({"type": "renoise", "mask": BOX, "seed": 1}, {"type": "reframe", "end_scale": 1.2}):
            with self.subTest(op=op["type"]):
                self.assertEqual(self.branch(op)["would"], "submit")


if __name__ == "__main__":
    unittest.main()
