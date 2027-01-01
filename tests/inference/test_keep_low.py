# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""renoise's keep_low: the take's own noise below a spatial frequency, fresh noise above it, so a redrawn
subject keeps its place and motion (no model or GPU needed).

    python -m unittest tests.inference.test_keep_low
"""
import tempfile
import types
import unittest
from unittest import mock

import torch

from freedirector.inference import edits, sampler
from freedirector.harness import ToolError, call, client
from freedirector.worker import Worker

CV = sampler.canvas(960, 544, 124)
BOX = {"box": [0.2, 0.2, 0.6, 0.8]}


def low_band(h, w, cutoff):
    fy = torch.fft.fftfreq(h)[:, None]
    fx = torch.fft.rfftfreq(w)[None]
    return 2 * torch.sqrt(fy ** 2 + fx ** 2) < cutoff


class KeepLow(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.own = torch.randn(1, 4, CV.latent_frames, 34, 60, generator=g)
        self.fresh = torch.randn(1, 4, CV.latent_frames, 34, 60, generator=g)

    def test_low_frequencies_are_the_takes_and_the_rest_fresh(self):
        out = edits.keep_low(self.own, self.fresh, 0.25)
        low = low_band(34, 60, 0.25)
        spec, own, fresh = (torch.fft.rfft2(t) for t in (out, self.own, self.fresh))
        self.assertTrue(torch.allclose(spec[..., low], own[..., low], atol=1e-3))
        self.assertTrue(torch.allclose(spec[..., ~low], fresh[..., ~low], atol=1e-3))
        self.assertGreater(int(low.sum()), 1)

    def test_the_result_is_white_noise_of_the_same_variance(self):
        out = edits.keep_low(self.own, self.fresh, 0.5)
        self.assertAlmostEqual(out.std().item(), 1.0, delta=0.02)
        self.assertAlmostEqual(out.mean().item(), 0.0, delta=0.02)
        a = out[..., 1:, :].flatten()
        b = out[..., :-1, :].flatten()
        self.assertLess(abs(torch.corrcoef(torch.stack([a, b]))[0, 1].item()), 0.03)

    def test_cutoff_zero_is_all_fresh(self):
        self.assertTrue(torch.allclose(edits.keep_low(self.own, self.fresh, 0), self.fresh, atol=1e-5))

    def test_renoise_mixes_inside_the_region_only(self):
        eps = self.own
        sigma = 0.97
        x = sampler.noised(torch.randn(eps.shape, generator=torch.Generator().manual_seed(1)), eps, sigma)
        region = torch.zeros(CV.latent_frames, 34, 60, dtype=torch.bool)
        region[:, 10:20, 20:40] = True
        stub = types.SimpleNamespace(dev="cpu", lat_mask=lambda spec, src_id, src, cv: region.float())
        job = {"source": "take", "state_ops": [{"type": "renoise", "mask": BOX, "seed": 3, "keep_low": 0.25}]}
        x1, eps1, _ = Worker.state_ops(stub, job, {"eps": eps}, CV, x, sigma)
        fresh = torch.randn(x.shape, generator=torch.Generator("cpu").manual_seed(3))
        mixed = edits.keep_low(eps, fresh, 0.25)
        self.assertTrue(torch.equal(eps1, torch.where(region, mixed, eps)))
        expect = torch.where(region, sampler.noised(sampler.signal(x, eps, sigma), mixed, sigma), x)
        self.assertTrue(torch.allclose(x1, expect, atol=1e-6))


class KeepLowIsRenoiseOnly(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE"):
            patch = mock.patch.object(client, name, tmp.name)
            patch.start()
            self.addCleanup(patch.stop)

    def test_another_op_is_refused(self):
        with self.assertRaisesRegex(ToolError, "renoise only"):
            call("branch", {"source": "take", "start": 2,
                            "state_ops": [{"type": "move", "mask": BOX, "dx": 0.1, "keep_low": 0.25}]}, dry_run=True)

    def test_renoise_is_queued(self):
        r = call("branch", {"source": "take", "start": 1,
                            "state_ops": [{"type": "renoise", "mask": BOX, "seed": 1, "keep_low": 0.25}]},
                 dry_run=True)
        self.assertEqual(r["would"], "submit")


if __name__ == "__main__":
    unittest.main()
