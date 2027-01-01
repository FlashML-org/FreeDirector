# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A repair's pull with a band: the stage's shapes between two blur scales without its colour, so a redrawn
subject can keep a real one's layout and motion and take its look from the prompt (no model or GPU needed).

    python -m unittest tests.inference.test_layout_band
"""
import types
import unittest

import torch

from freedirector.control import direct, hooks


class Ctx:
    def __init__(self, x0, step=1):
        self.x0, self.step = x0, step


def band(z):
    return direct.blur(z, 1.0) - direct.blur(z, 3.0)


class LayoutBand(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.z = torch.randn(4, 3, 24, 32, generator=g)
        self.x0 = torch.randn(4, 3, 24, 32, generator=g) + 2.0      # other shapes and another colour level

    def pulled(self, *guides):
        ctx = Ctx(self.x0.clone())
        for g in guides:
            g(ctx)
        return ctx.x0

    def test_the_band_takes_the_shapes_and_keeps_the_colour(self):
        out = self.pulled(direct.LayoutGuide(self.z, {1: 1.0}, band=(1.0, 3.0)))
        self.assertLess((band(out) - band(self.z)).norm(), 0.8 * (band(self.x0) - band(self.z)).norm())
        self.assertAlmostEqual(out.mean().item(), self.x0.mean().item(), delta=0.05)

    def test_the_blur_takes_the_colour_too(self):
        out = self.pulled(direct.LayoutGuide(self.z, {1: 1.0}, sigma=2.0))
        self.assertAlmostEqual(out.mean().item(), self.z.mean().item(), delta=0.1)

    def test_no_pull_at_a_step_without_weight(self):
        out = self.pulled(direct.LayoutGuide(self.z, {2: 1.0}, band=(1.0, 3.0)))
        self.assertTrue(torch.equal(out, self.x0))

    def test_a_repair_applies_its_pulls_in_order_each_with_its_mask(self):
        head = torch.zeros(3, 24, 32)
        head[:, 4:10, 8:16] = 1
        stub = types.SimpleNamespace(lat_mask=lambda spec, src_id, src, cv: head)
        job = {"source": "take", "pull": [{"weights": {"1": 1.0}, "band": [1.0, 3.0]},
                                          {"weights": {"1": 1.0}, "sigma": 0.5, "mask": {"box": [0, 0, 1, 1]}}]}
        hook, _ = hooks.repair_guides(stub, job, {}, None, self.z, None, {})
        ctx = Ctx(self.x0.clone())
        hook(ctx)
        expect = self.pulled(direct.LayoutGuide(self.z, {1: 1.0}, band=(1.0, 3.0)),
                             direct.LayoutGuide(self.z, {1: 1.0}, sigma=0.5, mask=head))
        self.assertTrue(torch.allclose(ctx.x0, expect, atol=1e-6))
        outside = head[None].expand_as(ctx.x0) == 0
        once = self.pulled(direct.LayoutGuide(self.z, {1: 1.0}, band=(1.0, 3.0)))
        self.assertTrue(torch.allclose(ctx.x0[outside], once[outside], atol=1e-6))

    def test_one_pull_as_before(self):
        hook, _ = hooks.repair_guides(None, {"pull": {"weights": {"1": 1.0}, "sigma": 2.0}}, {}, None, self.z,
                                      None, {})
        ctx = Ctx(self.x0.clone())
        hook(ctx)
        self.assertTrue(torch.allclose(ctx.x0, self.pulled(direct.LayoutGuide(self.z, {1: 1.0}, sigma=2.0))))


if __name__ == "__main__":
    unittest.main()
