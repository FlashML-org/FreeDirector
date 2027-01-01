# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A margin around an edit region (a branch's or repair's `margin`): the band is the region grown by its cells, or a
band drawn as a mask, less the region and its protect cells; edits.Blend and the repair's hold give it the step's
weight, between the edit and the held source; with no margin both hold as before, and the tools refuse a margin
without a mask, or with both or neither of grow and mask (no model needed).

    python -m unittest tests.verification.test_margin
"""
import types
import unittest

import torch

from freedirector.inference import edits, sampler
from freedirector.harness import tools
from freedirector.harness.registry import TOOLS, ToolError
from freedirector.worker import HoldLatent, Masks, Worker

CV = sampler.canvas(960, 544, 124)                   # token grid [F, 17, 30], latent grid [F, 34, 60]
BOX = {"box": [0.4, 0.3, 0.6, 0.7]}
EDIT = torch.tensor([[[1.0, 0.0, 0.0]]])             # [F, H, W]: the region is the first cell
BAND = torch.tensor([[[0.0, 1.0, 0.0]]])             # the band the second; the third is held


def ctx(step):
    """A step whose edit update is 0 everywhere."""
    zero = torch.zeros(1, 1, 1, 3)
    return types.SimpleNamespace(step=step, sigma=0.5, sigma_next=0.4, x=zero, x0=zero, x_next=None)


def blend(step, band=None):
    """Blend's next state; the source's is 10 everywhere."""
    src = types.SimpleNamespace(states=[dict(step=s, x=torch.full((1, 1, 1, 3), 10.0)) for s in range(8)],
                                video=torch.full((1, 1, 1, 3), 10.0), stop=None)
    c = ctx(step)
    edits.Blend(src, EDIT, band=band)(c)
    return c.x_next.flatten().tolist()


def hold(step, band=None):
    """The repair's next state; the held latent re-noised (noise 0) is 0.6 * 10 = 6 everywhere."""
    c = ctx(step)
    HoldLatent(torch.full((1, 1, 1, 3), 10.0), torch.zeros(1, 1, 1, 3), EDIT, None, band)(c)
    return [round(v, 6) for v in c.x_next.flatten().tolist()]


class Weights(unittest.TestCase):
    def test_one_number_or_per_step(self):
        self.assertEqual(edits.margin_weight(0.5, 3), 0.5)
        self.assertEqual(edits.margin_weight({"5": 1, "6": 0.5}, 6), 0.5)
        self.assertEqual(edits.margin_weight({"5": 1}, 3), 0.0)          # steps not listed are held
        self.assertEqual(edits.margin_peak({"5": 0.25, "6": 0.75}), 0.75)
        self.assertEqual(edits.margin_peak(0), 0.0)


class Holds(unittest.TestCase):
    def test_without_a_margin_the_band_is_held(self):
        self.assertEqual(blend(3), [0.0, 10.0, 10.0])
        self.assertEqual(hold(3), [0.0, 6.0, 6.0])

    def test_the_band_takes_its_weight(self):
        self.assertEqual(blend(3, (BAND, 1.0)), [0.0, 0.0, 10.0])
        self.assertEqual(blend(3, (BAND, 0.5)), [0.0, 5.0, 10.0])
        self.assertEqual(blend(3, (BAND, 0.0)), [0.0, 10.0, 10.0])
        self.assertEqual(hold(3, (BAND, 0.5)), [0.0, 3.0, 6.0])

    def test_per_step_weights_hold_the_band_until_its_steps(self):
        late = (BAND, {"5": 1, "6": 1, "7": 1})
        self.assertEqual(blend(4, late), [0.0, 10.0, 10.0])
        self.assertEqual(blend(5, late), [0.0, 0.0, 10.0])
        self.assertEqual(hold(4, late), [0.0, 6.0, 6.0])
        self.assertEqual(hold(6, late), [0.0, 0.0, 6.0])


class Band(unittest.TestCase):
    def setUp(self):
        self.masks = Masks("cpu")

    def test_the_band_rings_the_region(self):
        core = self.masks.edit_region(BOX, None, None, CV)
        band = self.masks.margin_band(BOX, 2, None, None, CV)
        grown = edits.soften(self.masks.lat_mask({**BOX, "dilate": 2}, None, None, CV), 1)
        self.assertTrue((band[core >= 1] == 0).all())                  # nothing inside the region
        self.assertTrue((band[grown == 0] == 0).all())                 # nothing beyond the grown region
        self.assertTrue(torch.allclose(band + core, grown))            # together they are the grown region
        row = band[0, 17]                                              # a row through the region's middle
        self.assertEqual(int((row == 1).sum()), 2 * 3)                 # 4 latent px each side, less the feather

    def test_the_ramp_falls_to_the_held_background(self):
        core = self.masks.edit_region(BOX, None, None, CV)
        band = self.masks.margin_band(BOX, 2, None, None, CV, ramp=True)
        total = (core + band)[0, 17, 35:42].tolist()                  # from the region's last column (x 35) out
        self.assertEqual([round(v, 4) for v in total], [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0])
        self.assertTrue((band[core >= 1] == 0).all())
        self.assertTrue(((band + core) <= 1 + 1e-6).all())

    def test_a_drawn_band_stays_within_its_mask(self):
        drawn = {"box": [0.6, 0.3, 0.8, 0.7]}                         # only to the right of the region
        band = self.masks.margin_mask(BOX, drawn, None, None, CV)
        core = self.masks.edit_region(BOX, None, None, CV)
        within = edits.soften(self.masks.lat_mask(drawn, None, None, CV), 1) > 0
        self.assertTrue((band[~within] == 0).all())
        self.assertTrue((band[core >= 1] == 0).all())
        self.assertTrue((band[:, :, :24] == 0).all())                 # nothing left of the region (x 24-35)
        self.assertTrue((band == 1).any())

    def test_the_worker_takes_grow_or_a_drawn_band(self):
        record = {}
        job = {"mask": BOX, "source": None, "margin": {"mask": {"box": [0.6, 0.3, 0.8, 0.7]}, "weight": 0.5}}
        cells, weights = Worker.margin(self.masks, job, None, CV, record)
        self.assertTrue(torch.equal(cells, self.masks.margin_mask(BOX, job["margin"]["mask"], None, None, CV)))
        self.assertEqual(weights, 0.5)
        self.assertGreater(record["margin_band_fraction"], 0)
        job["margin"] = {"grow": 2, "ramp": True}
        cells, weights = Worker.margin(self.masks, job, None, CV, record)
        self.assertTrue(torch.equal(cells, self.masks.margin_band(BOX, 2, None, None, CV, ramp=True)))
        self.assertEqual(weights, 1.0)

    def test_protect_cells_stay_out_of_the_band(self):
        spec = {**BOX, "protect": {"box": [0.3, 0.3, 0.4, 0.7]}}
        protected = self.masks.lat_mask(spec["protect"], None, None, CV) > 0
        for ramp in (False, True):
            band = self.masks.margin_band(spec, 2, None, None, CV, ramp)
            self.assertTrue((band[protected] == 0).all())
            self.assertTrue((band[~protected] > 0).any())


class Tools(unittest.TestCase):
    def test_branch_and_repair_take_a_margin(self):
        for name in ("branch", "repair"):
            self.assertEqual(TOOLS[name].parameters["properties"]["margin"]["title"], "margin")

    def test_a_margin_needs_a_mask(self):
        with self.assertRaisesRegex(ToolError, "give a mask"):
            tools.branch("src", margin={"grow": 2})

    def test_a_margin_takes_grow_or_a_mask(self):
        for margin in ({"grow": 2, "mask": {"box": [0, 0, 1, 1]}}, {"weight": 0.5}):
            with self.assertRaisesRegex(ToolError, "one of the two"):
                tools.branch("src", mask=BOX, margin=margin)
            with self.assertRaisesRegex(ToolError, "one of the two"):
                tools.repair("src", 5, BOX, margin=margin)


if __name__ == "__main__":
    unittest.main()
