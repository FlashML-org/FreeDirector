# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The region a job records as edited is the region its denoising re-renders (no model needed).

    python -m unittest discover tests
"""
import os
import tempfile
import unittest

import torch

from freedirector.inference import edits, sampler
from freedirector.worker import Masks

CV = sampler.canvas(960, 544, 124)                   # token grid [F, 17, 30], latent grid [F, 34, 60]
BOX = {"box": [0.2, 0.2, 0.6, 0.8]}
PROTECT = {"box": [0.2, 0.2, 0.4, 0.8]}              # the left half of BOX


def latent(tok):
    return edits.to_latent(tok, CV) > 0


class RecordedRegion(unittest.TestCase):
    def setUp(self):
        self.masks = Masks("cpu")

    def region(self, spec, until=8):
        return self.masks.rendered(spec, None, None, CV, held=until >= 8)

    def assert_exact(self, lat, tok):
        """Every latent cell with weight > 0 is in a recorded token cell, and every cell outside the
        recorded region has weight 0 (it is held, so kept_region_psnr may count it as kept)."""
        self.assertEqual(tuple(tok.shape), CV.grid)
        self.assertTrue(latent(tok)[lat > 0].all())
        self.assertTrue((lat[~latent(tok)] == 0).all())

    def test_feather_ring_is_recorded(self):
        lat, tok = self.region({**BOX, "feather": 1})
        self.assert_exact(lat, tok)
        mask = self.masks.mask(BOX, None, None, CV)
        self.assertTrue((tok & ~mask).any())         # the ring outside the mask is partly re-rendered

    def test_protected_cells_are_held(self):
        lat, tok = self.region({**BOX, "feather": 1, "protect": PROTECT})
        self.assert_exact(lat, tok)
        protected = self.masks.mask(PROTECT, None, None, CV)
        self.assertFalse((tok & protected).any())
        self.assertTrue((tok & self.masks.mask(BOX, None, None, CV) & ~protected).any())

    def test_no_feather_is_the_mask(self):
        lat, tok = self.region({**BOX, "feather": 0})
        self.assertTrue(torch.equal(tok, self.masks.mask(BOX, None, None, CV)))

    def test_latent_file_footprint(self):
        f, lh, lw = CV.latent_frames, *CV.latent_hw
        m = torch.zeros(f, lh, lw)
        m[:, 9:14, 21:30] = 1                         # odd edges: not aligned with the 2x2 token cells
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "subject_lat.pt")
            torch.save(m, path)
            lat, tok = self.region({"latent_file": path, "feather": 1})
        self.assert_exact(lat, tok)
        self.assertEqual(int(tok[0].sum()), 4 * 6)    # latent rows 8-14 and columns 20-30 after the feather

    def test_free_last_steps_re_render_everything(self):
        _, tok = self.region({**BOX, "feather": 1}, until=6)
        self.assertTrue(tok.all())


if __name__ == "__main__":
    unittest.main()
