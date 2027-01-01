# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Jobs name steps on VDN-H3's 8-step grid and MiniMax-H3 as released samples 50: each is mapped to the
step at the nearest noise level, the worker continues a take on its own grid and holds the source
there to the end (no model needed).

    python -m unittest tests.inference.test_steps
"""
import os
import tempfile
import types
import unittest
from unittest import mock

import torch

from freedirector.inference import edits, sampler
from freedirector import worker
from freedirector.worker import Masks, Worker

CV = sampler.canvas(960, 544, 124)
BOX = {"box": [0.2, 0.2, 0.6, 0.8]}


def base_worker(steps=50):
    w = Worker.__new__(Worker)                                  # no model
    Masks.__init__(w, "cpu")
    w.name, w.gen, w.model, w.steps = "T", None, "h3-base", steps
    return w


class StepMap(unittest.TestCase):
    def test_vdn_steps_on_the_50_step_grid(self):
        self.assertEqual([sampler.model_step(k, 50) for k in range(9)], [0, 6, 12, 19, 25, 31, 37, 44, 50])
        self.assertEqual([sampler.model_step(k, 8) for k in range(9)], list(range(9)))

    def test_the_noise_levels_agree(self):
        vdn, base = (sampler.schedules(n, "cpu")[0].sigmas for n in (8, 50))
        for k in range(9):
            self.assertLess(abs(float(base[sampler.model_step(k, 50)] - vdn[k])), 0.012)

    def test_each_vdn_step_spans_its_model_steps(self):
        self.assertEqual(sampler.model_steps(range(8), 50), list(range(50)))
        self.assertEqual(sampler.model_steps([1], 50), list(range(6, 12)))
        self.assertEqual(sampler.model_steps([7, 5], 50), list(range(31, 37)) + list(range(44, 50)))
        self.assertEqual(sampler.model_steps([2, 3], 8), [2, 3])


class OnTheBaseGrid(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patch = mock.patch.object(worker, "JOBS", os.path.join(tmp.name, "jobs"))
        patch.start()
        self.addCleanup(patch.stop)
        self.worker = base_worker()

    def test_steps_of_the_job_fields(self):
        self.assertEqual((self.worker.step(2), self.worker.step(8)), (12, 50))
        self.assertEqual(self.worker.steps_for([1]), list(range(6, 12)))
        self.assertIsNone(self.worker.steps_for(None))

    def test_margin_weights_cover_each_vdn_step_s_span(self):
        job = {"mask": BOX, "source": "take", "margin": {"grow": 1, "weight": {"2": 0.5, "3": 1.0}}}
        with mock.patch.object(Masks, "margin_band", return_value=torch.ones(1, 2, 2)):
            _, weight = self.worker.margin(job, None, CV, {})
        self.assertEqual(weight, {**{j: 0.5 for j in range(12, 19)}, **{j: 1.0 for j in range(19, 25)}})
        self.assertEqual([edits.margin_weight(weight, j) for j in (11, 12, 24, 25)], [0.0, 0.5, 1.0, 0.0])

    def test_a_take_of_another_grid_is_refused(self):
        """Its states are VDN's 8: branching it on the 50-step grid would start from a state that isn't there."""
        self.worker.traj_cache = {"take": dict(geometry=(960, 544, 124), states=[], stop=None)}
        with self.assertRaisesRegex(ValueError, "8-step trajectory"):
            self.worker._run({"id": "j", "kind": "branch", "source": "take", "start": 2})

    def test_unmapped_experimental_fields_are_refused(self):
        with self.assertRaisesRegex(ValueError, "shot_route"):
            self.worker._run({"id": "j", "kind": "generate", "prompt": "a dog", "shot_route": {"steps": [0, 1]}})

    def test_the_source_is_held_to_the_end_of_its_grid(self):
        """After a 50-step take's last step the held part is its video, the state entering step 50."""
        take = dict(states=[dict(step=s, x=torch.full((1, 1, 2, 2), float(s))) for s in range(50)],
                    video=torch.full((1, 1, 2, 2), 99.0), stop=None, steps=50)
        for step, held in ((48, 49.0), (49, 99.0)):
            ctx = types.SimpleNamespace(step=step, sigma=0.5, sigma_next=0.4, x=torch.zeros(1, 1, 2, 2),
                                        x0=torch.zeros(1, 1, 2, 2), x_next=None)
            edits.Blend(worker._AsResult(take, "cpu"), torch.zeros(1, 2, 2), until=self.worker.step(8))(ctx)
            self.assertEqual(float(ctx.x_next.flatten()[0]), held)


if __name__ == "__main__":
    unittest.main()
