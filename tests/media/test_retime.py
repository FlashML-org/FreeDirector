# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""State op retime: a subject replays its own path backwards, turned round (freedirector.inference.edits), as the worker applies it
to a state and a mask and as the harness checks it (no model or GPU needed).

    python -m unittest tests.media.test_retime
"""
import os
import tempfile
import types
import unittest
from unittest import mock

import torch

from freedirector.inference import edits
from freedirector.vision import maskspec
from freedirector.inference import sampler
from freedirector.harness import ToolError, call, client
from freedirector.worker import Masks, Worker

CV = sampler.canvas(960, 544, 124)            # latent grid [37, 34, 60]
F_, H, W = CV.latent_frames, *CV.latent_hw


def path():
    """A subject two cells wide that grows to three, moving right over frames 1..4 of 6 on a 4 x 12 grid."""
    m = torch.zeros(6, 4, 12, dtype=torch.bool)
    for f, (x0, x1) in {1: (0, 1), 2: (3, 4), 3: (6, 8), 4: (9, 11)}.items():
        m[f, 1:3, x0:x1 + 1] = True
    m[4, 1, 9] = False                                   # an asymmetric frame: the turn shows
    return m


def car():
    """A car on the latent grid that drives right over frames 5..30 and grows as it nears the camera."""
    m = torch.zeros(F_, H, W, dtype=torch.bool)
    for f in range(5, 31):
        x0, size = 2 * (f - 5), 4 + (f - 5) // 5
        m[f, 14:14 + size, x0:x0 + 2 * size] = True
        m[f, 14, x0] = False                             # its front, which turns round
    return m


class Plan(unittest.TestCase):
    def test_plan_reverses_the_visible_span(self):
        self.assertEqual(edits.retime_plan(path()), {1: (4, 9, 11), 2: (3, 6, 8), 3: (2, 3, 4), 4: (1, 0, 1)})
        self.assertEqual(edits.retime_plan(torch.zeros(3, 2, 2, dtype=torch.bool)), {})

    def test_mask_takes_the_place_and_size_of_the_other_frame_turned_round(self):
        m, new = path(), edits.retime_mask(path())
        self.assertFalse(new[0].any() or new[5].any())
        self.assertEqual(int(new[1].sum()), int(m[4].sum()))           # the size it had there
        self.assertTrue(torch.equal(new[1][:, 9:12], m[4][:, 9:12].flip(-1)))
        self.assertFalse(new[1][1, 11])                                  # the missing cell went to the other end
        self.assertTrue(torch.equal(edits.retime_mask(new), m))          # its own inverse

    def test_state_moves_signal_and_noise_together(self):
        m = path()
        g = torch.Generator().manual_seed(0)
        signal, eps, fresh = (torch.randn(3, 6, 4, 12, generator=g) for _ in range(3))
        plate, sigma = torch.full_like(signal, 7.0), 0.9
        x = edits.noised(signal, eps, sigma)
        out, out_eps = edits.retime_subject(x, eps, sigma, m, plate, fresh)
        new = edits.retime_mask(m)
        cells = new[1][:, 9:12]
        self.assertTrue(torch.equal(out[:, 1][:, :, 9:12][:, cells], x[:, 4][:, :, 9:12].flip(-1)[:, cells]))
        self.assertTrue(torch.equal(out_eps[:, 1][:, :, 9:12][:, cells], eps[:, 4][:, :, 9:12].flip(-1)[:, cells]))
        left = m & ~new                                                  # where it was and no longer is
        self.assertTrue(torch.allclose(edits.signal(out, out_eps, sigma)[:, left], plate[:, left], atol=1e-4))
        self.assertTrue(torch.equal(out_eps[:, left], fresh[:, left]))
        outside = ~(m | new)
        self.assertTrue(torch.equal(out[:, outside], x[:, outside]))
        self.assertTrue(torch.equal(out_eps[:, outside], eps[:, outside]))


class InTheWorker(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.subject = car()
        self.z = torch.where(self.subject[None], 3.0, torch.randn(4, F_, H, W, generator=g))
        self.eps = torch.randn(self.z.shape, generator=g)
        self.sigma = 0.6

    def run_op(self, op):
        stub = types.SimpleNamespace(dev="cpu", lat_mask=lambda spec, src_id, src, cv: self.subject.float())
        x = sampler.noised(self.z, self.eps, self.sigma)
        return Worker.state_ops(stub, {"source": "take", "state_ops": [op]}, {"eps": self.eps, "video": self.z},
                                CV, x, self.sigma)

    def test_the_subject_takes_its_own_frames_backwards_and_its_old_place_the_take_s_background(self):
        x, e, fills = self.run_op({"type": "retime", "mask": {"box": [0, 0, 1, 1]}, "seed": "take"})
        new = edits.retime_mask(self.subject)
        x_take = sampler.noised(self.z, self.eps, self.sigma)
        f, (g, x0, x1) = 6, edits.retime_plan(self.subject)[6]
        self.assertEqual(g, 29)                                           # 5 + 30 - 6: the car near and large
        cols, turned = slice(x0, x1 + 1), new[f][:, x0:x1 + 1]
        self.assertTrue(torch.equal(x[:, f][:, :, cols][:, turned], x_take[:, g][:, :, cols].flip(-1)[:, turned]))
        self.assertEqual(int(new[f].sum()), int(self.subject[g].sum()))  # the size it had there
        left = self.subject & ~new
        plate = edits.background_fill(self.z, self.subject)
        self.assertTrue(torch.equal(e[:, left], self.eps[:, left]))      # the take's own noise there
        self.assertTrue(torch.allclose(sampler.signal(x, e, self.sigma)[:, left], plate[:, left], atol=1e-4))
        self.assertEqual(fills["notes"], [])

    def test_a_seed_draws_the_old_place_s_noise(self):
        _, e, _ = self.run_op({"type": "retime", "mask": {"box": [0, 0, 1, 1]}, "seed": 3})
        left = self.subject & ~edits.retime_mask(self.subject)
        drawn = torch.randn(self.z.shape, generator=torch.Generator("cpu").manual_seed(3))
        self.assertTrue(torch.equal(e[:, left], drawn[:, left]))

    def test_the_mask_modifier_gives_the_subject_s_new_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "car.pt")
            torch.save(self.subject, path)
            got = Masks("cpu").lat_mask({"latent_file": path, "retime": True}, None, None, CV) > 0
        self.assertTrue(torch.equal(got, edits.retime_mask(self.subject)))
        self.assertEqual(maskspec.problems({"latent_file": "m.pt", "retime": True}), [])


class InTheHarness(unittest.TestCase):
    A, B = {"box": [0.1, 0.3, 0.4, 0.7]}, {"box": [0.3, 0.3, 0.5, 0.7]}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE", "OUT"):
            patch = mock.patch.object(client, name, os.path.join(tmp.name, name.lower()))
            patch.start()
            self.addCleanup(patch.stop)

    def branch(self, op):
        return call("branch", {"source": "take", "edits": [{"name": "car", "start": 2, "mask": self.A,
                                                             "state_ops": [op]}]}, dry_run=True)

    def test_its_mask_is_the_whole_subject_and_it_takes_no_fill(self):
        cut = self.branch({"type": "retime", "mask": {"minus": [self.A, self.B]}})
        self.assertEqual([w["code"] for w in cut["warnings"]], ["op_cut"])
        with self.assertRaisesRegex(ToolError, "fill applies to remove, mirror and move"):
            self.branch({"type": "retime", "mask": self.A, "fill": "plate"})


if __name__ == "__main__":
    unittest.main()
