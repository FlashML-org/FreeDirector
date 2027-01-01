# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Compose references against a synthetic shot without a server or sample footage."""
import unittest

from freedirector.harness import ToolError, call


class FilmRecipes(unittest.TestCase):
    def test_window_and_foreground_masks(self):
        shot = call("reference_shot", dict(donor="alternate", first=17, end=22, frames=22))
        self.assertEqual(shot["state_ops"][0]["count"], 2)
        branch = call("branch", dict(source="input", **shot), dry_run=True)
        self.assertEqual(branch["submit"]["source"], "input")
        self.assertEqual(branch["submit"]["state_ops"], shot["state_ops"])
        with self.assertRaisesRegex(ValueError, "whole latent"):
            call("reference_shot", dict(donor="alternate", first=16, end=22, frames=22))

    def test_motion_in_donor_coordinates(self):
        box = dict(box=[.1, .1, .9, .9], feather=0)
        args = dict(donor="alternate", src_frame=0, donor_mask=box, mask=box,
                    path=[dict(dst_frame=i, dx=i / 8, dy=0.) for i in range(3)])
        ops = call("reference_path", args)["state_ops"]
        self.assertEqual([op["affine"][2] for op in ops], [0., -.25, -.5])
        submit = call("branch", dict(source="input", mask=box, state_ops=ops), dry_run=True)["submit"]
        self.assertEqual(submit["state_ops"], ops)
        with self.assertRaises(ValueError):
            call("reference_path", dict(args, path=list(reversed(args["path"]))))
