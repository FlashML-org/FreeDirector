# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A registered full-state reference changes eps, including in a mixed edit list."""
import unittest

import numpy as np
import torch

from freedirector.harness import call, client
from tests.film import test_film_patch
from tests.film.test_film_review import encode


class Noise(unittest.TestCase):
    def setUp(self):
        f = self.f = test_film_patch.Evidence()
        self.addCleanup(f.doCleanups)
        f.setUp()
        gray = np.full((22, 128, 128), 100, np.uint8)
        encode(f.path/"root"/"recon.mp4", gray)
        encode(client.video("right"), gray+5)
        area = dict(box=[.25, 0, 1, 1])
        region = dict(area, feather=0, protect=dict(box=[.75, 0, 1, 1]))
        op = dict(type="reference", donor="left", mask=area, full_state=True,
                  src_frame=1, dst_frame=4, count=3)
        self.edits = [dict(name="rigid", start=5, mask=dict(region, time=[13/24, 22/24]), state_ops=[op]),
                      dict(name="transition", start=7, mask=dict(region, time=[9/24, 13/24]),
                           state_ops=[dict(type="cross_cut", mask=area, src_frame=4, dst_frame=3)])]
        self.check = dict(edited="right", limbs=[])
        self.span = dict(edited="right", parent="root", first=0, end=5)

    def write(self):
        f = self.f
        _, t = f.write("right", f.z, "branch", source="root", start=5, keep_audio=True, edits=self.edits)
        t["eps"] = f.eps.clone()
        t["eps"][:, 4:7, :, 2:6] = f.eps[:, 1:4, :, 2:6]
        return t

    def save(self, t):
        torch.save(t, self.f.path/"right"/"traj.pt")

    def test_registered_noise_matches_donor_and_raw_stays_scoped(self):
        self.save(self.write())
        review = call("check_pass", self.check)
        self.assertNotIn("unverified", [v["kind"] for v in review["issues"]], review["missing"])
        self.assertEqual(review["scope"], "general only")
        self.assertIsNot(review["met"], True)
        continuity = call("check_continuity", self.span)
        self.assertEqual(review["noise_transfers"], continuity["noise_transfers"])
        item, = review["noise_transfers"]
        self.assertEqual((item["donor"], item["src_frame"], item["dst_frame"], item["count"]),
                         ("left", 1, 4, 3))
        self.assertEqual(item["changed_values"], 2*3*8*4)

    def test_changed_tensor_named_inside_outside_and_in_protected_cells(self):
        for key, col in (("eps", 3), ("eps", 0), ("eps", 7), ("eps_audio", None), ("audio", None)):
            with self.subTest(key=key, col=col):
                t = self.write()
                if col is None:
                    t[key] += 1
                else:
                    t[key][0, 4, 0, col] += 1
                self.save(t)
                review = call("check_pass", self.check)
                self.assertTrue(any(key in m for m in review["missing"]), review["missing"])
                with self.assertRaisesRegex(ValueError, key):
                    call("check_continuity", self.span)

    def test_omitted_or_unrequested_transfer_is_not_excused(self):
        t = self.write()
        t["eps"] = self.f.eps
        self.save(t)
        with self.assertRaisesRegex(ValueError, "eps"):
            call("check_continuity", self.span)
        self.edits[0]["state_ops"][0]["full_state"] = False
        self.save(self.write())
        with self.assertRaisesRegex(ValueError, "eps"):
            call("check_continuity", self.span)

    def test_partial_gain_with_donor_crop_and_registered_shift(self):
        op = self.edits[0]["state_ops"][0]
        # Shift sampling one latent cell right. Only donor columns 4,5 are visible.
        op.update(affine=[1, 0, .25, 0, 1, 0], gain=.5, donor_mask=dict(box=[.5, 0, .75, 1]))
        t = self.write()
        eps = self.f.eps
        t["eps"] = eps.clone()
        t["eps"][:, 4:7, :, 3:5] = torch.lerp(eps[:, 4:7, :, 3:5], eps[:, 1:4, :, 4:6], .5)
        self.save(t)
        result = call("check_continuity", self.span)
        self.assertEqual(result["noise_transfers"][0]["changed_values"], 2*3*8*2)
        t["eps"][:, 4, :, 3] = eps[:, 1, :, 4]
        self.save(t)
        with self.assertRaisesRegex(ValueError, "eps"):
            call("check_continuity", self.span)
