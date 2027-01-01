# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""FlowEdit, level 2 of an edit (freedirector.inference.sampler.flowedit and the harness's flowedit tool): the edit moves by the
difference of the two prompts' predictions at the same noise, in its region only, and the tool locates each new
look's object as a kind does, with no room round it (no model needed: the model and the masks are stood in for).

    python -m unittest tests.inference.test_flowedit
"""
import os
import tempfile
import types
import unittest
from unittest import mock

import torch

from freedirector.inference import sampler
from freedirector.harness import ToolError, call, client, tools
from freedirector.harness.rendering import kinds as K

SHIRT = dict(name="shirt", kind="look", time=[0, 5.0], query="grey t-shirt", phrase="bright red t-shirt",
             protect=["cardboard box"])
FIRE = dict(name="fire", kind="effect", time=[5.833, 6.85], query="engine", of="airplane", phrase="engine on fire",
            trail=2)
PROMPT = "A man in a bright red t-shirt carries a cardboard box. The airplane's engine on fire streaks past."


class Sampler(unittest.TestCase):
    """A stand-in model whose clean prediction is its prompt (a number) everywhere."""

    def flowedit(self, region, start=1, seed=0):
        seen = []

        def predict(gen, prompt, cv, x, xa, step):
            seen.append((prompt, step, x.clone()))
            return torch.full_like(x, prompt)
        z = torch.linspace(-1, 1, 4 * 3 * 2 * 2).reshape(4, 3, 2, 2)
        with mock.patch.object(sampler, "prediction", predict):
            out = sampler.flowedit(mock.Mock(steps=8, device="cpu"), 1.0, 3.0, None, z, lambda i: torch.zeros(1),
                                   start, region, seed, steps=8)
        return z, out, seen

    def test_the_region_moves_by_the_difference_of_the_predictions_and_nothing_else_does(self):
        region = torch.zeros(3, 2, 2)
        region[1] = 1
        z, out, seen = self.flowedit(region)
        self.assertTrue(torch.allclose((out - z)[:, 1], torch.full_like(z[:, 1], 2.0)))   # target 3 less source 1
        self.assertTrue(torch.equal(out[:, [0, 2]], z[:, [0, 2]]))
        self.assertEqual(sorted({step for _, step, _ in seen}), list(range(1, 8)))       # two predictions a step

    def test_both_predictions_see_the_same_noise_drawn_afresh_each_step(self):
        z, _, seen = self.flowedit(torch.ones(3, 2, 2), start=5, seed=7)
        sig = sampler.schedules(8, "cpu")[0].sigmas.tolist()
        g = torch.Generator().manual_seed(7)
        d = torch.zeros_like(z)
        for k, step in enumerate((5, 6, 7)):
            (_, s_t, x_t), (_, s_s, x_s) = seen[2 * k], seen[2 * k + 1]
            noise = torch.randn(z.shape, generator=g)
            self.assertEqual((s_t, s_s), (step, step))
            self.assertTrue(torch.allclose(x_s, sampler.noised(z, noise, sig[step]), atol=1e-6))
            self.assertTrue(torch.allclose(x_t - x_s, d, atol=1e-6))                     # the edit is the source + d
            d = d + (1 - sig[step + 1] / sig[step]) * (2.0 - d)


class Blend(unittest.TestCase):
    """flowedit with a replacement's redraw blended in. FlowEdit's stand-in predicts prompt * (1 + x / 10) (source 1,
    target 3: its pull reads the draws); the redraw's steps toward 5 in the region and holds the source's states
    outside it, as a branch's edit list does. The region: a core, a feathered rim and cells outside it."""

    def setUp(self):
        self.z = torch.linspace(-1, 1, 4 * 3 * 2 * 2).reshape(4, 3, 2, 2)
        self.eps = torch.randn(self.z.shape, generator=torch.Generator().manual_seed(5))
        self.region = torch.zeros(3, 2, 2)
        self.region[1] = 1
        self.region[2, 0] = 0.5
        self.sig = sampler.schedules(8, "cpu")[0].sigmas.tolist()
        self.entered = sampler.noised(torch.where(self.region == 1, 2.0, self.z), self.eps, self.sig[1])  # painted 2

    def redraw_step(self, i, x, xa=None):
        r, w = self.sig[i + 1] / self.sig[i], self.region[None]
        return w * (r * x + (1 - r) * 5.0) + (1 - w) * sampler.noised(self.z, self.eps, self.sig[i + 1])

    def flowedit(self, redraw=None):
        """(the result, the steps of FlowEdit's predictions, the states the redraw stepped from)."""
        seen, stepped = [], []

        def predict(gen, prompt, cv, x, xa, step):
            seen.append(step)
            return prompt * (1 + x / 10)

        def step(i, x, xa):
            stepped.append(x.clone())
            return self.redraw_step(i, x)
        redraw = None if redraw is None else sampler.Redraw(redraw, self.entered, step)
        with mock.patch.object(sampler, "prediction", predict):
            out = sampler.flowedit(mock.Mock(steps=8, device="cpu"), 1.0, 3.0, None, self.z, lambda i: torch.zeros(1),
                                   1, self.region, 0, steps=8, redraw=redraw)
        return out, seen, stepped

    def test_strength_0_is_flowedit_as_it_is_the_redraw_never_called(self):
        out, seen, stepped = self.flowedit(0.0)
        self.assertTrue(torch.equal(out, self.flowedit()[0]))
        self.assertEqual((len(seen), stepped), (14, []))                    # two model calls a step

    def test_strength_1_is_the_redraw_as_it_is_with_no_flowedit_call(self):
        out, seen, stepped = self.flowedit(1.0)
        x = self.entered
        for i in range(1, 8):
            x = self.redraw_step(i, x)
        self.assertTrue(torch.equal(out, x))
        self.assertEqual((seen, len(stepped)), ([], 7))                     # one model call a step

    def test_between_each_step_goes_to_the_blend_of_both_and_the_rest_stays_the_sources(self):
        out, seen, stepped = self.flowedit(0.5)
        self.assertEqual((len(seen), len(stepped)), (14, 7))                # three model calls a step
        self.assertTrue(torch.equal(out[:, self.region == 0], self.z[:, self.region == 0]))
        self.assertTrue(torch.allclose(out, (self.flowedit(0.0)[0] + self.flowedit(1.0)[0]) / 2, atol=1e-6))
        g, d, w = torch.Generator().manual_seed(0), torch.zeros_like(self.z), self.region[None]
        for k, i in enumerate(range(1, 7)):                                 # FlowEdit's d, from the same draws
            r = self.sig[i + 1] / self.sig[i]
            zs = sampler.noised(self.z, torch.randn(self.z.shape, generator=g), self.sig[i])
            d = d + w * (1 - r) * (3 * (1 + (zs + d) / 10) - (1 + zs / 10) - d)
            ahead = self.redraw_step(i, stepped[k])
            want = (ahead + torch.where(w > 0, r * stepped[k] + (1 - r) * (self.z + d), ahead)) / 2
            self.assertTrue(torch.allclose(stepped[k + 1], want, atol=1e-5), i)


class RedrawJob(unittest.TestCase):
    """Worker.redraw: a flowedit job's redraw is one edit of an edit list over the job's mask, entering at its start,
    steered in its own model call only (the session, the steering and the sampler stood in for)."""

    def test_the_redraw_is_an_edit_over_the_jobs_mask_steered_in_its_own_call_only(self):
        from freedirector.inference import attention
        from freedirector.worker import Worker
        made, seen, painted, hold = [], [], torch.ones(1), object()
        stub = types.SimpleNamespace(gen="gen", steering=lambda job, src, cv, enc: ["steer"],
                                     session=lambda job, src, cv, x, sig, start, out, record, run:
                                     made.append((job, start, run)) or (painted, hold, None))
        cells = {"latent_file": "jacket.pt"}
        parts = {"state_ops": [{"type": "renoise", "seed": "take", "mask": cells, "fill_rgb": [0.1, 0.2, 0.9]}],
                 "region_bias": [{"phrase": "bright blue jacket", "inside": 3, "outside": 0.0, "region": cells}],
                 "lock": {"from": 3, "blur": 2}}
        job = {"source": "take", "start": 1, "mask": {**cells, "feather": 1},
               "flowedit": {"seed": 1, "redraw": {"strength": 0.5, **parts}}}
        src = {"seed": 7}

        def sample(gen, prompt_at, cv, seed, start=0, stop=None, x=None, xa=None, hook=None, keep=True):
            seen.append((prompt_at(start), seed, start, stop, hook, keep, list(attention.CONTROL.edits)))
            return types.SimpleNamespace(video=x + 1)
        with mock.patch.object(sampler, "sample", sample):
            redraw = Worker.redraw(stub, job, src, "cv", "enc", torch.zeros(1), [1.0, 0.9], 1, "out", {})
            nxt = redraw.step(3, torch.zeros(1), torch.zeros(1))
        self.assertEqual(made, [({"source": "take", "edits": [{"name": "redraw", "start": 1, "mask": job["mask"],
                                                                **parts}]}, 1, src)])
        self.assertEqual(redraw.strength, 0.5)
        self.assertIs(redraw.x, painted)
        self.assertEqual(seen, [("enc", 7, 3, 4, hold, False, ["steer"])])
        self.assertEqual((attention.CONTROL.edits, nxt.tolist()), ([], [1.0]))


class Tool(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE", "OUT"):
            patch = mock.patch.object(client, name, os.path.join(tmp.name, name.lower()))
            patch.start()
            self.addCleanup(patch.stop)

    def plan(self, edits, **more):
        """flowedit's dry run, each look's object check stood in for (no take on disk)."""
        checked = []

        def check(source, made, dry_run):
            checked.append(made)
            return {"coverage": {"mean": 0.01}, "overlay": "o.png"}, []
        with mock.patch.object(tools, "_object_check", check):
            args = {"source": "my_take", "edits": edits, "prompt": PROMPT, **more}
            return call("flowedit", args, dry_run=True), checked

    def test_a_look_is_its_objects_own_cells_and_an_effect_its_cells_and_trail(self):
        shirt = K.look_region(SHIRT)["detector"]
        self.assertEqual({k: shirt[k] for k in ("query", "min_share", "dilate", "protect", "track", "within")},
                         {"query": "grey t-shirt", "min_share": 0.02, "dilate": 0, "protect": ["cardboard box"],
                          "track": True, "within": [0, 5.0]})
        self.assertNotIn("bbox", shirt)
        fire = K.look_region(FIRE)
        engine, holder = fire["intersect"]
        self.assertEqual((engine["detector"]["dilate"], holder["detector"]["query"], fire["trail"]),
                         (1, "airplane", 2))
        shifted = K.look_region(dict(FIRE, trail=[[0, -0.07]]))
        self.assertEqual(shifted["union"][1], {**shifted["union"][0], "shift": [0, -0.07]})

    def test_what_a_look_needs_and_what_it_does_not_use(self):
        self.assertEqual(K.look_problems({"name": "s", "kind": "look", "time": [0, 1], "query": "shirt"}),
                         ["look needs phrase"])
        self.assertEqual(K.look_problems(dict(SHIRT, trail=2, attempt=2, dx=0.1)),
                         ["look does not use attempt, dx, trail"])
        self.assertIn("a kind of branch", K.look_problems(dict(SHIRT, kind="replace"))[0])

    def test_the_job_is_one_flowedit_branch_over_every_looks_region(self):
        res, checked = self.plan([SHIRT, FIRE], source_prompt="A man in a grey t-shirt carries a cardboard box.",
                                 seed=3)
        job = res["submit"]
        self.assertEqual((job["kind"], job["start"], job["prompt"], job["keep_audio"]), ("branch", 1, PROMPT, True))
        self.assertEqual(job["flowedit"], {"seed": 3, "source_prompt": "A man in a grey t-shirt carries a cardboard "
                                           "box."})
        union = {"union": [K.look_region(SHIRT), K.look_region(FIRE)], "feather": 1}
        self.assertEqual(job["mask"], tools._resolve(union, "my_take", True, []))
        self.assertIn("protect", job["mask"])                     # the box's cells held over the whole region
        self.assertEqual([m["object"] for m in checked], [K.look_region(SHIRT), K.look_region(FIRE)])
        self.assertEqual({n: k["kind"] for n, k in job["kinds"].items()}, {"shirt": "look", "fire": "effect"})
        self.assertEqual(res["kinds"]["shirt"]["mask"], {"coverage": {"mean": 0.01}, "overlay": "o.png"})
        self.assertNotIn("edits", job)

    def test_a_strength_blends_in_the_replacements_redraw_of_each_looks_own_cells(self):
        blue = dict(SHIRT, rgb=[0.1, 0.2, 0.9])
        res, _ = self.plan([blue], strength=0.5, start=4)
        cells = tools._resolve(K.look_region(blue), "my_take", True, [])
        self.assertEqual(res["submit"]["flowedit"], {"seed": 1, "redraw": {
            "strength": 0.5,
            "state_ops": [{"type": "renoise", "seed": "take", "mask": cells, "fill_rgb": [0.1, 0.2, 0.9]}],
            "region_bias": [{"phrase": "bright red t-shirt", "inside": 3, "outside": 0.0, "region": cells}],
            "lock": {"from": 4, "blur": 2}}})
        self.assertEqual(res["submit"]["mask"], tools._resolve({**K.look_region(blue), "feather": 1}, "my_take", True,
                                                               []))
        self.assertEqual(self.plan([blue])[0]["submit"]["flowedit"], {"seed": 1})    # 0: FlowEdit's job as it was

    def test_a_strength_needs_each_looks_rgb_and_takes_no_effect(self):
        with self.assertRaisesRegex(ToolError, r"give \['shirt'\] their rgb"):
            self.plan([SHIRT], strength=0.5)
        with self.assertRaisesRegex(ToolError, r"an effect has none: give \['fire'\]"):
            self.plan([dict(SHIRT, rgb=[0.1, 0.2, 0.9]), FIRE], strength=1)
        with self.assertRaisesRegex(ToolError, "effect does not use rgb"):
            self.plan([dict(FIRE, rgb=[0.1, 0.2, 0.9])])

    def test_the_refusals(self):
        with self.assertRaisesRegex(ToolError, r"not in the prompt: \['engine on fire'\]"):
            self.plan([FIRE], prompt="A man in a bright red t-shirt carries a cardboard box.")
        with self.assertRaisesRegex(ToolError, "give prompt or prompt_file"):
            call("flowedit", {"source": "my_take", "edits": [SHIRT]}, dry_run=True)
        with self.assertRaisesRegex(ToolError, r"flowedit: .*kind: 'replace' is not one of \['look', 'effect'\]"):
            self.plan([dict(SHIRT, kind="replace")])
        with self.assertRaisesRegex(ToolError, "edit names repeat"):
            self.plan([SHIRT, SHIRT])
        with self.assertRaisesRegex(ToolError, "give which .* or at .*, not both"):
            self.plan([dict(SHIRT, which="the man on the left", at=[0.3, 0.5, 1.0])])

    def test_the_old_look_left_in_the_prompt_is_named_against_the_full_source_words(self):
        was = "A man in a grey t-shirt carries a cardboard box. The man in the grey t-shirt looks down."
        kept = PROMPT + " The man in the grey t-shirt looks down."
        res, _ = self.plan([SHIRT], prompt=kept, source_prompt=was)
        [w] = res["warnings"]
        self.assertEqual((w["edit"], w["code"]), ("shirt", "old_words"))
        self.assertIn("grey t-shirt looks down", w["message"])
        self.assertNotIn("warnings", self.plan([SHIRT], source_prompt=was)[0])


if __name__ == "__main__":
    unittest.main()
