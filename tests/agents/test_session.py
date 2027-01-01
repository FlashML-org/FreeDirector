# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""An edit list (branch's `edits`): freedirector.inference.edits.Session holds each edit's region on the source until its own
entry step, where its state ops see the source's state, and the branch tool refuses what an edit list cannot
take (no model or GPU needed).

    python -m unittest tests.agents.test_session
"""
import json
import os
import tempfile
import types
import unittest
from unittest import mock

import torch

from freedirector.inference import edits
from freedirector.harness import ToolError, call, client

BOX = {"box": [0.2, 0.2, 0.6, 0.8]}


class Hold(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.states = [dict(step=k, x=torch.randn(2, 3, 4, 4, generator=g)) for k in range(4)]
        self.video = torch.randn(2, 3, 4, 4, generator=g)
        self.src = types.SimpleNamespace(states=self.states, video=self.video, stop=None, steps=4)
        self.a, self.b = torch.zeros(3, 4, 4), torch.zeros(3, 4, 4)
        self.a[:, 0], self.b[:, 3] = 1, 1             # edit a re-renders row 0 from step 1, edit b row 3 from step 2
        self.seen = []

    def op(self, x, eps, sigma):
        """Edit b's state op: what it was given, then +100 in its row."""
        self.seen.append((x.clone(), sigma))
        return x + 100 * self.b[None], eps + self.b[None]

    def run_session(self):
        hook = edits.Session(self.src, [self.a, self.b], [1, 2], {2: [self.op]}, torch.zeros(2, 3, 4, 4))
        x, out = self.states[1]["x"].clone(), []
        for step in (1, 2, 3):
            ctx = types.SimpleNamespace(step=step, sigma=1 - step / 4, sigma_next=1 - (step + 1) / 4, x=x,
                                        x0=x + 1.0, x_next=None)
            hook(ctx)
            x = ctx.x_next
            out.append(x)
        return hook, out

    def test_each_region_is_held_until_its_entry(self):
        hook, (after1, after2, after3) = self.run_session()
        rest = slice(1, 3)
        self.assertTrue(torch.equal(after1[:, :, rest], self.states[2]["x"][:, :, rest]))
        self.assertTrue(torch.equal(after2[:, :, rest], self.states[3]["x"][:, :, rest]))
        self.assertTrue(torch.equal(after3[:, :, rest], self.video[:, :, rest]))
        self.assertFalse(torch.equal(after1[:, :, 0], self.states[2]["x"][:, :, 0]))      # a re-rendered from step 1
        self.assertFalse(torch.equal(after2[:, :, 3], self.states[3]["x"][:, :, 3]))      # b from step 2

    def test_a_guide_acts_on_the_prediction_once_its_edit_has_entered(self):
        """Edit b's guide (it enters at step 2) changes the prediction at steps 2 and 3, not at 1; the update uses it."""
        seen = []

        def guide(step, x0):
            seen.append(step)
            return x0 + 1000 * self.b[None]

        hook = edits.Session(self.src, [self.a, self.b], [1, 2], {}, torch.zeros(2, 3, 4, 4), guides={1: guide})
        x = self.states[1]["x"].clone()
        for step in (1, 2, 3):
            ctx = types.SimpleNamespace(step=step, sigma=1 - step / 4, sigma_next=1 - (step + 1) / 4, x=x,
                                        x0=x + 1.0, x_next=None)
            hook(ctx)
            if step == 2:
                r = ctx.sigma_next / ctx.sigma
                self.assertTrue(torch.equal(ctx.x_next[:, :, 3], (r * x + (1 - r) * (x + 1.0 + 1000))[:, :, 3]))
            x = ctx.x_next
        self.assertEqual(seen, [2, 3])

    def test_plate_cells_follow_their_plate_inside_a_region(self):
        """A plate fill's held cells (two of edit b's row) follow noised(plate, noise) at every step, as the cells
        outside the regions follow the source; the rest of the row is re-rendered (the kNN gap shimmered at about
        twice the still street's frame-to-frame change, trv_p2_*)."""
        plate, noise = torch.full((2, 3, 4, 4), 5.0), torch.full((2, 3, 4, 4), 0.5)
        held = torch.zeros(3, 4, 4, dtype=torch.bool)
        held[:, 3, :2] = True
        hook = edits.Session(self.src, [self.a, self.b], [1, 2], {}, torch.zeros(2, 3, 4, 4))
        hook.plates.append((plate, noise, held))
        x = self.states[1]["x"].clone()
        for step in (1, 2, 3):
            ctx = types.SimpleNamespace(step=step, sigma=1 - step / 4, sigma_next=1 - (step + 1) / 4, x=x,
                                        x0=x + 1.0, x_next=None)
            hook(ctx)
            want = (1 - ctx.sigma_next) * 5.0 + ctx.sigma_next * 0.5
            self.assertTrue(torch.allclose(ctx.x_next[:, held], torch.full_like(ctx.x_next[:, held], want)))
            if step >= 2:
                r = ctx.sigma_next / ctx.sigma
                free = (r * x + (1 - r) * (x + 1.0))[:, :, 3, 2:]
                self.assertTrue(torch.allclose(ctx.x_next[:, :, 3, 2:], free))
            x = ctx.x_next

    def test_a_replayed_edit_follows_the_run_it_resumes(self):
        """Edit a (row 0) replayed, its cells grown to rows 0-1: they follow the resumed run's states at every step,
        but row 1 once edit b re-renders it (from step 2); rows 2-3 follow the source (e18, which re-rendered the
        edits it left as they were from its resume step, gave the couple new rain: 28 dB from e16)."""
        g = torch.Generator().manual_seed(5)
        run = {k: dict(step=k, x=torch.randn(2, 3, 4, 4, generator=g)) for k in range(4)}
        run_video = torch.randn(2, 3, 4, 4, generator=g)
        b = torch.zeros(3, 4, 4)
        b[:, 1] = 1
        cells = torch.zeros(3, 4, 4, dtype=torch.bool)
        cells[:, :2] = True
        hook = edits.Session(self.src, [self.a, b], [0, 2], {}, torch.zeros(2, 3, 4, 4))
        hook.replayed, hook.replay = {0}, (run, run_video, cells)
        x = run[1]["x"].clone()
        for step in (1, 2, 3):
            ctx = types.SimpleNamespace(step=step, sigma=1 - step / 4, sigma_next=1 - (step + 1) / 4, x=x,
                                        x0=x + 1.0, x_next=None)
            hook(ctx)
            on_run = run[step + 1]["x"] if step < 3 else run_video
            on_src = self.states[step + 1]["x"] if step < 3 else self.video
            self.assertTrue(torch.equal(ctx.x_next[:, :, 0], on_run[:, :, 0]))
            self.assertTrue(torch.equal(ctx.x_next[:, :, 2:], on_src[:, :, 2:]))
            r = ctx.sigma_next / ctx.sigma
            row1 = on_run[:, :, 1] if step == 1 else (r * x + (1 - r) * (x + 1.0))[:, :, 1]
            self.assertTrue(torch.allclose(ctx.x_next[:, :, 1], row1))
            x = ctx.x_next

    def test_an_op_sees_the_source_state_at_its_entry(self):
        hook, (after1, _, _) = self.run_session()
        (given, sigma), = self.seen
        self.assertEqual(sigma, 1 - 2 / 4)
        self.assertTrue(torch.equal(given[:, :, 3], self.states[2]["x"][:, :, 3]))
        self.assertTrue(torch.equal(after1[:, :, 3], self.states[2]["x"][:, :, 3] + 100))
        self.assertTrue(torch.equal(hook.eps, self.b[None].expand(2, 3, 4, 4)))


class Refine(unittest.TestCase):
    def test_cells_a_refine_drops_follow_the_source_from_its_step(self):
        """Edit a re-renders rows 0-1 from step 1; its refine at step 2 keeps row 0 only: after step 2's update row 1
        is the source's state, row 0 still the edit's."""
        g = torch.Generator().manual_seed(2)
        states = [dict(step=k, x=torch.randn(2, 3, 4, 4, generator=g)) for k in range(4)]
        src = types.SimpleNamespace(states=states, video=torch.randn(2, 3, 4, 4, generator=g), stop=None, steps=4)
        region = torch.zeros(3, 4, 4)
        region[:, :2] = 1
        kept = torch.zeros(3, 4, 4)
        kept[:, 0] = 1

        def refine(session, ctx):
            session.regions[0] = kept

        hook = edits.Session(src, [region], [1], {}, None, refines={2: refine})
        x = states[1]["x"].clone()
        for step in (1, 2):
            ctx = types.SimpleNamespace(step=step, sigma=1 - step / 4, sigma_next=1 - (step + 1) / 4, x=x,
                                        x0=x + 1.0, x_next=None)
            hook(ctx)
            x = ctx.x_next
        self.assertTrue(torch.equal(x[:, :, 1], states[3]["x"][:, :, 1]))
        self.assertFalse(torch.equal(x[:, :, 0], states[3]["x"][:, :, 0]))

    def test_a_lock_keeps_the_coarse_picture_and_lets_the_detail_change(self):
        region = torch.zeros(2, 8, 8)
        region[:, 2:6, 2:6] = 1
        lock = edits.CoarseLock(lambda: region, at=3, blur=1)
        first = torch.randn(4, 2, 8, 8, generator=torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(lock(3, first), first))                  # the step it keeps
        later = first + 5.0                                                  # a coarse shift (the colour turning)
        held = lock(4, later)
        torch.testing.assert_close(held[:, :, 2:6, 2:6], first[:, :, 2:6, 2:6])
        self.assertTrue(torch.equal(held[:, :, 0, 0], later[:, :, 0, 0]))   # outside the region: as predicted

    def test_a_ramp_band_falls_to_zero(self):
        cells = torch.zeros(1, 1, 7, dtype=torch.bool)
        cells[0, 0, 3] = True
        band = edits.ramp_band(cells, 2)[0, 0].tolist()
        self.assertEqual([round(v, 3) for v in band], [0.0, 0.333, 0.667, 0.0, 0.667, 0.333, 0.0])


class Margin(unittest.TestCase):
    def test_a_margin_joins_its_edit_at_its_weight(self):
        """An edit's band is blended at its step's weight once the edit has entered, and not before."""
        region, band = torch.zeros(3, 4, 4), torch.zeros(3, 4, 4)
        region[:, 0], band[:, 1] = 1, 1
        src = types.SimpleNamespace(states=[], video=None, stop=None, steps=4)
        hook = edits.Session(src, [region], [2], {}, None, [(band, {"2": 0.5, "3": 1.0})])
        self.assertIsNone(hook.editable(1))
        self.assertTrue(torch.equal(hook.editable(2), region + 0.5 * band))
        self.assertTrue(torch.equal(hook.editable(3), region + band))


class Resume(unittest.TestCase):
    """Worker.session with resume_from: the edits that entered before the resume step go on from the earlier
    run's state and noise, those entering at it start over from the source's."""

    def setUp(self):
        from freedirector.worker import rendered_tokens
        g = torch.Generator().manual_seed(1)
        shape = (2, 3, 4, 4)
        self.src = {"states": [dict(step=k, x=torch.randn(shape, generator=g)) for k in range(4)],
                    "video": torch.randn(shape, generator=g), "eps": torch.randn(shape, generator=g)}
        self.run = {"states": [dict(step=k, x=torch.randn(shape, generator=g)) for k in range(3)],
                    "video": torch.randn(shape, generator=g), "eps": torch.randn(shape, generator=g), "stop": 2}
        self.regions = {"a": torch.zeros(3, 4, 4), "b": torch.zeros(3, 4, 4)}
        self.regions["a"][:, 0], self.regions["b"][:, 3] = 1, 1
        stub = types.SimpleNamespace(dev="cpu", step=lambda k: k, margin=None, _edit_ops=None)
        stub.rendered = lambda spec, src_id, src, cv: (self.regions[spec["file"]],
                                                       rendered_tokens(self.regions[spec["file"]]))
        self.stub = stub

    def test_live_edits_go_on_and_everything_else_starts_over(self):
        """Edit a (entered at 1) goes on from the earlier run's state and noise; edit b (entering at the resume step)
        and the cells no live edit holds start over from the source's."""
        from freedirector.worker import Worker
        job = {"source": "take", "resume_from": "probe",
               "edits": [{"name": "a", "start": 1, "mask": {"file": "a"}},
                         {"name": "b", "start": 2, "mask": {"file": "b"}}]}
        record = {}
        x, hook, _ = Worker.session(self.stub, job, self.src, None, self.run["video"], [1, 0.75, 0.5, 0.25, 0],
                                    2, None, record, self.run)
        a, b, rest = slice(0, 1), slice(3, 4), slice(1, 3)
        self.assertTrue(torch.equal(x[:, :, a], self.run["video"][:, :, a]))
        self.assertTrue(torch.equal(x[:, :, b], self.src["states"][2]["x"][:, :, b]))
        self.assertTrue(torch.equal(x[:, :, rest], self.src["states"][2]["x"][:, :, rest]))
        self.assertTrue(torch.equal(hook.eps[:, :, a], self.run["eps"][:, :, a]))
        self.assertTrue(torch.equal(hook.eps[:, :, b], self.src["eps"][:, :, b]))
        self.assertTrue(torch.equal(hook.eps[:, :, rest], self.src["eps"][:, :, rest]))
        self.assertEqual(record["resumed_from"], "probe")

    def test_a_replayed_edit_starts_on_the_run_and_is_held_on_it(self):
        """Edit a replayed (its refine's margin of 1 grows its cells to rows 0-1): those cells take the finished
        run's state at the resume step, and the session holds them on that run; the record names it."""
        from freedirector.worker import Worker
        g = torch.Generator().manual_seed(3)
        run = dict(self.run, stop=None, states=self.run["states"] + [dict(step=3, x=torch.randn(2, 3, 4, 4,
                                                                                              generator=g))])
        a = {"name": "a", "start": 1, "mask": {"file": "a"}, "replay": True, "refine": {"at": 1, "query": "toy"}}
        job = {"source": "take", "resume_from": "e16", "edits": [a, {"name": "b", "start": 2, "mask": {"file": "b"}}]}
        record = {}
        x, hook, _ = Worker.session(self.stub, job, self.src, None, run["states"][2]["x"], [1, 0.75, 0.5, 0.25, 0],
                                    2, None, record, run)
        self.assertTrue(torch.equal(x[:, :, :2], run["states"][2]["x"][:, :, :2]))
        self.assertTrue(torch.equal(x[:, :, 2:], self.src["states"][2]["x"][:, :, 2:]))
        self.assertEqual(hook.replayed, {0})
        self.assertEqual(hook.replay[2][:, :, 0].tolist(), [[True, True, False, False]] * 3)
        self.assertEqual(hook.refines, {})
        self.assertEqual(record["replayed"], ["a"])

    def test_an_edit_entering_after_the_resume_step_replays_without_its_ops(self):
        """Resumed at step 1, edit b (entering at 2, a state op with it) replayed: the op is not scheduled and its
        cells start on the run's state at step 1 (the run held them on the source until b's entry)."""
        from freedirector.worker import Worker
        g = torch.Generator().manual_seed(4)
        run = dict(self.run, stop=None, states=self.run["states"] + [dict(step=3, x=torch.randn(2, 3, 4, 4,
                                                                                              generator=g))])
        b = {"name": "b", "start": 2, "mask": {"file": "b"}, "replay": True,
             "state_ops": [{"type": "renoise", "mask": {"file": "b"}, "seed": 1}]}
        job = {"source": "take", "resume_from": "e16", "edits": [{"name": "a", "start": 1, "mask": {"file": "a"}}, b]}
        x, hook, _ = Worker.session(self.stub, job, self.src, None, run["states"][1]["x"], [1, 0.75, 0.5, 0.25, 0],
                                    1, None, {}, run)
        self.assertEqual(hook.enter, {})
        self.assertTrue(torch.equal(x[:, :, 3], run["states"][1]["x"][:, :, 3]))
        self.assertEqual(hook.replayed, {1})

    def test_a_replayed_edit_entering_later_keeps_the_sources_noise_until_its_entry(self):
        """Resumed at step 1, edit b (entering at 2 in the run) replayed: its cells hold the source's state at step 1,
        so their noise is the source's until step 2 and the run's from then on (the run's final noise at the resume
        step put the mirror's and the move's cells against the wrong noise: their signal up to 590, lv_t6_a5 -> a6)."""
        from freedirector.worker import Worker
        g = torch.Generator().manual_seed(6)
        run = dict(self.run, stop=None, states=self.run["states"] + [dict(step=3, x=torch.randn(2, 3, 4, 4,
                                                                                              generator=g))])
        b = {"name": "b", "start": 2, "mask": {"file": "b"}, "replay": True}
        job = {"source": "take", "resume_from": "e16", "edits": [{"name": "a", "start": 1, "mask": {"file": "a"}}, b]}
        x, hook, _ = Worker.session(self.stub, job, self.src, None, run["states"][1]["x"], [1, 0.75, 0.5, 0.25, 0],
                                    1, None, {}, run)
        self.assertTrue(torch.equal(hook.eps[:, :, 3], self.src["eps"][:, :, 3]))
        hook(types.SimpleNamespace(step=1, sigma=0.75, sigma_next=0.5, x=x, x0=x + 1.0, x_next=None))
        self.assertTrue(torch.equal(hook.eps[:, :, 3], run["eps"][:, :, 3]))
        self.assertTrue(torch.equal(hook.eps[:, :, 0], self.src["eps"][:, :, 0]))      # a starts over: the source's

    def test_replay_needs_a_finished_run(self):
        from freedirector.worker import Worker
        sig = [1, 0.75, 0.5, 0.25, 0]
        for why, run, start in (("no resume", self.src, 1), ("a probe", self.run, 2)):
            job = {"source": "take", "edits": [{"name": "a", "start": 1, "mask": {"file": "a"}, "replay": True}]}
            with self.subTest(why), self.assertRaisesRegex(ValueError, "replay"):
                Worker.session(self.stub, job, self.src, None, self.src["video"], sig, start, None, {}, run)


class BlurSignal(unittest.TestCase):
    def test_renoise_can_keep_only_the_old_objects_place(self):
        """renoise with blur_signal: fresh noise, and under the mask the signal is its 3 x 3 mean (the object's place
        and size, not its shape)."""
        from freedirector.inference import sampler
        from freedirector.worker import Worker
        eps = torch.randn(2, 1, 6, 6, generator=torch.Generator().manual_seed(5))
        m = torch.zeros(2, 1, 6, 6)
        m[:, :, 2:4, 2:4] = 4.0
        x = sampler.noised(m, eps, 0.5)
        region = torch.ones(1, 6, 6)
        stub = types.SimpleNamespace(dev="cpu", lat_mask=lambda spec, src_id, src, cv: region)
        job = {"source": "take", "state_ops": [{"type": "renoise", "mask": BOX, "seed": 1, "blur_signal": 1}]}
        x1, eps1, _ = Worker.state_ops(stub, job, {"eps": eps}, sampler.canvas(960, 544, 124), x, 0.5)
        self.assertFalse(torch.equal(eps1, eps))
        torch.testing.assert_close(sampler.signal(x1, eps1, 0.5), edits.lowpass(m, 1))


class BlurBySize(unittest.TestCase):
    def test_the_blur_follows_the_objects_width_in_each_frame(self):
        """With scale 0.5, an object 2 cells wide is blurred over a radius of 1, one 6 cells wide over 3; cells
        outside the object keep their signal."""
        m = torch.randn(2, 2, 9, 9, generator=torch.Generator().manual_seed(6))
        inside = torch.zeros(2, 9, 9, dtype=torch.bool)
        inside[0, 4, 3:5] = True
        inside[1, 4, 1:7] = True
        out = edits.blur_inside(m, inside, 1, scale=0.5)
        for f, r in ((0, 1), (1, 3)):
            want = edits.lowpass(m[:, f:f + 1], r)[:, 0]
            torch.testing.assert_close(out[:, f][:, inside[f]], want[:, inside[f]])
            self.assertTrue(torch.equal(out[:, f][:, ~inside[f]], m[:, f][:, ~inside[f]]))


class FillSignal(unittest.TestCase):
    def test_the_old_object_becomes_one_flat_colour_per_frame(self):
        """With rgb = the first three channels (A = [I | 0], b = 0), every masked pixel of a frame gets the target in
        those channels and the frame's masked mean in the unseen fourth; cells outside the mask keep their values."""
        from freedirector.control import analysis
        z = torch.randn(4, 2, 3, 3, generator=torch.Generator().manual_seed(7))
        mask = torch.zeros(2, 3, 3, dtype=torch.bool)
        mask[0, :2, :2] = True
        mask[1, 1:, 1:] = True
        a = torch.cat([torch.eye(3), torch.zeros(3, 1)], 1)
        out = analysis.fill_color(z, mask, a, torch.zeros(3), [0.25, 0.38, 0.05])
        for f in range(2):
            inside = out[:, f][:, mask[f]]
            torch.testing.assert_close(inside[:3], torch.tensor([0.25, 0.38, 0.05])[:, None].expand(3, 4))
            torch.testing.assert_close(inside[3], z[3, f][mask[f]].mean().expand(4))
            self.assertTrue(torch.equal(out[:, f][:, ~mask[f]], z[:, f][:, ~mask[f]]))

    def test_renoise_fills_the_signal_under_blur_mask_only(self):
        """renoise with fill_rgb: fresh noise in the op's mask, the signal under blur_mask flat, the rest of the
        mask keeps its signal."""
        from freedirector.control import analysis
        from freedirector.inference import sampler
        from freedirector.worker import Worker
        eps = torch.randn(4, 1, 6, 6, generator=torch.Generator().manual_seed(8))
        m = torch.randn(4, 1, 6, 6, generator=torch.Generator().manual_seed(9))
        x = sampler.noised(m, eps, 0.5)
        box = torch.ones(1, 6, 6, dtype=torch.bool)
        obj = torch.zeros(1, 6, 6, dtype=torch.bool)
        obj[0, 2:4, 1:5] = True
        stub = types.SimpleNamespace(dev="cpu", preview=types.SimpleNamespace(frames=lambda z: None),
                                     lat_mask=lambda spec, src_id, src, cv: obj if spec == "obj" else box)
        a, b = torch.cat([torch.eye(3), torch.zeros(3, 1)], 1), torch.zeros(3)
        job = {"source": "take", "state_ops": [{"type": "renoise", "mask": BOX, "seed": 1, "blur_mask": "obj",
                                                "fill_rgb": [0.25, 0.38, 0.05]}]}
        with mock.patch.object(analysis, "fit_latent_rgb", return_value=(a, b, torch.ones(3))):
            x1, eps1, fills = Worker.state_ops(stub, job, {"eps": eps, "video": m}, sampler.canvas(960, 544, 124), x,
                                               0.5)
        self.assertFalse(torch.equal(eps1, eps))
        got = sampler.signal(x1, eps1, 0.5)
        torch.testing.assert_close(got, analysis.fill_color(m, obj, a, b, [0.25, 0.38, 0.05]))
        self.assertEqual(fills["notes"][0]["fill_rgb"], [0.25, 0.38, 0.05])

    def test_the_colour_probe_is_fitted_on_the_takes_latents(self):
        """A resumed state's signal is garbage where a replayed edit moved its noise after this step (lv_t6_a6: up to
        590 in the mirror's and the move's frames at step 1, the probe's r2 0.00, the toy painted as one flat lime
        block): renoise's fill and recolor map colours to latents by a probe fitted on the take's own latents."""
        from freedirector.control import analysis
        from freedirector.inference import sampler
        from freedirector.worker import Worker
        eps = torch.randn(4, 1, 6, 6, generator=torch.Generator().manual_seed(8))
        take = torch.randn(4, 1, 6, 6, generator=torch.Generator().manual_seed(9))
        x = sampler.noised(take, eps, 0.98)
        x[:, :, :, 4:] += 50.0                          # a replayed edit's cells: their noise moved after this step
        obj = torch.zeros(1, 6, 6, dtype=torch.bool)
        obj[0, 2:4, 1:3] = True
        stub = types.SimpleNamespace(dev="cpu", preview=types.SimpleNamespace(frames=lambda z: z),
                                     lat_mask=lambda spec, src_id, src, cv: obj)
        a, b = torch.cat([torch.eye(3), torch.zeros(3, 1)], 1), torch.zeros(3)
        for op in ({"type": "renoise", "mask": BOX, "seed": 1, "blur_mask": "obj", "fill_rgb": [0.25, 0.38, 0.05]},
                   {"type": "recolor", "mask": BOX, "target_rgb": [0.9, 0.1, 0.1]}):
            fitted = []
            with self.subTest(op=op["type"]), \
                    mock.patch.object(analysis, "fit_latent_rgb",
                                      side_effect=lambda z, preview: fitted.append(z) or (a, b, torch.ones(3))):
                Worker.state_ops(stub, {"source": "take", "state_ops": [op]}, {"eps": eps, "video": take},
                                 sampler.canvas(960, 544, 124), x, 0.98)
                self.assertEqual(len(fitted), 1)
                self.assertTrue(torch.equal(fitted[0], take))


class StateOps(unittest.TestCase):
    """Worker.state_ops on a state entering a step: the cells its ops take, and their state and noise after."""

    def setUp(self):
        g = torch.Generator().manual_seed(11)
        self.take, self.eps = torch.randn(4, 2, 6, 6, generator=g), torch.randn(4, 2, 6, 6, generator=g)
        self.masks = {"box": torch.zeros(2, 6, 6, dtype=torch.bool), "car": torch.zeros(2, 6, 6, dtype=torch.bool)}
        self.masks["box"][:, 1:5, 1:5] = True
        self.masks["car"][:, 3:5, 3:5] = True
        self.stub = types.SimpleNamespace(dev="cpu", preview=types.SimpleNamespace(frames=lambda z: z),
                                          lat_mask=lambda spec, src_id, src, cv: self.masks[spec["file"]].float())

    def ops(self, op, eps=None, seed=7):
        from freedirector.control import analysis
        from freedirector.inference import sampler
        from freedirector.worker import Worker
        eps = self.eps if eps is None else eps
        a, b = torch.cat([torch.eye(3), torch.zeros(3, 1)], 1), torch.zeros(3)
        with mock.patch.object(analysis, "fit_latent_rgb", return_value=(a, b, torch.ones(3))), \
                mock.patch.object(analysis, "knn_fill", side_effect=lambda m, hole, *k, **kw: torch.zeros_like(m)):
            x, e, _ = Worker.state_ops(self.stub, {"source": "take", "state_ops": [op]},
                                       {"eps": eps, "video": self.take, "seed": seed}, sampler.canvas(960, 544, 124),
                                       sampler.noised(self.take, eps, 0.7), 0.7)
        return x, e, sampler.noised(self.take, eps, 0.7)

    def test_visible_move_reconstructs_only_the_envelope_and_keeps_destination_noise(self):
        from freedirector.control import analysis
        from freedirector.inference import sampler
        from freedirector.worker import Worker, Masks
        self.stub.edit_region = lambda *args: Masks.edit_region(self.stub, *args)
        region = dict(file="box", protect=dict(file="guard"), feather=0)
        self.masks["guard"] = guard = torch.zeros_like(self.masks["car"])
        guard[0, 1, 3] = True
        guard[1] = True
        writable = self.masks["box"] & ~guard
        donor = self.masks["car"] & writable
        moved = donor.roll(-2, 1) & writable
        self.assertTrue(moved.any())
        op = dict(type="move", from_visible=True, mask=dict(file="car"), dy=-2/6, fill="knn")
        entering = self.take + 100
        # A preceding step can already have different noise from the stored parent.
        noise = self.eps.flip(-1)
        with mock.patch.object(analysis, "knn_fill", return_value=torch.zeros_like(self.take)) as fill:
            x, eps, _ = Worker.state_ops(self.stub, dict(source="take", mask=region, state_ops=[op]),
                                         dict(eps=self.eps, video=self.take), sampler.canvas(960, 544, 124),
                                         entering, .7, noise)
        self.assertTrue(torch.equal(fill.call_args.args[1], donor))
        self.assertTrue(torch.equal(eps, noise))
        self.assertTrue(torch.equal(x[:, ~writable], entering[:, ~writable]))
        expected = torch.where(donor, 0., self.take)
        expected = torch.where(moved, self.take.roll(-2, 2), expected)
        torch.testing.assert_close(x[:, writable], sampler.noised(expected, noise, .7)[:, writable])

    def test_scaled_move_uses_the_subject_centre_even_with_a_hold_on_one_edge(self):
        from freedirector.inference import edits, sampler, transfer
        from freedirector.worker import Worker, Masks
        self.stub.edit_region = lambda *args: Masks.edit_region(self.stub, *args)
        self.masks["hold"] = hold = torch.zeros_like(self.masks["box"])
        hold[:, :, 1] = True
        region = dict(file="box", protect=dict(file="hold"), feather=0)
        op = dict(type="move", from_visible=True, mask=dict(file="box"), scale=.55, fill="knn")
        initial = self.take + 100
        with mock.patch.object(transfer, "move_visible", wraps=transfer.move_visible) as move, \
                mock.patch("freedirector.control.analysis.knn_fill", return_value=torch.zeros_like(self.take)):
            x, _, _ = Worker.state_ops(self.stub, dict(source="take", mask=region, state_ops=[op]),
                                       dict(eps=self.eps, video=self.take), sampler.canvas(960, 544, 124),
                                       initial, .7, self.eps)
        _, subject, theta, writable = move.call_args.args
        self.assertTrue(torch.equal(subject, self.masks["box"] & ~hold))
        self.assertTrue(torch.equal(subject, writable))
        torch.testing.assert_close(theta, edits.subject_theta(self.masks["box"], 0, 0, .55))
        self.assertTrue(torch.equal(x[:, hold], initial[:, hold]))

    def test_visible_move_preserves_noise_in_vacated_plate_cells_and_their_guards(self):
        from freedirector.inference import sampler
        from freedirector.worker import Worker, Masks
        self.stub.edit_region = lambda *args: Masks.edit_region(self.stub, *args)
        self.masks["tip"] = tip = torch.zeros_like(self.masks["car"])
        tip[:, 1, 3] = True
        region = dict(file="box", feather=0)
        op = dict(type="move", from_visible=True, mask=dict(file="car", protect=dict(file="tip")), dy=-2/6,
                  fill="plate")
        initial = self.take + 100
        noise = self.eps.flip(-1)
        x, eps, fills = Worker.state_ops(self.stub, dict(source="take", mask=region, state_ops=[op]),
                                         dict(eps=self.eps, video=self.take), sampler.canvas(960, 544, 124),
                                         initial, .7, noise)
        self.assertTrue(torch.equal(x[:, tip], initial[:, tip]))
        self.assertTrue(torch.equal(eps, noise))
        self.assertTrue(torch.equal(fills["plate"][1], noise))
        self.assertFalse((fills["plate"][3] & tip).any())
        self.assertEqual(fills["notes"][0]["fresh_cells"], 0)

    def test_protected_cells_keep_their_state_and_noise(self):
        """The harness puts a detector's guards (the car in front of the T-rex) in an op mask's protect; state_ops
        read the mask without it, and the toy's box took 1,612 of the car's cells into its renoise."""
        guarded = {"file": "box", "protect": {"file": "car"}}
        car = self.masks["car"]
        for op in ({"type": "renoise", "mask": guarded, "blur_mask": guarded, "fill_rgb": [0.5, 0.9, 0.2], "seed": 1},
                   {"type": "remove", "mask": guarded, "seed": 1}):
            with self.subTest(op=op["type"]):
                x, e, before = self.ops(op)
                self.assertTrue(torch.equal(x[:, car], before[:, car]))
                self.assertTrue(torch.equal(e[:, car], self.eps[:, car]))
                rest = self.masks["box"] & ~car
                self.assertFalse(torch.equal(e[:, rest], self.eps[:, rest]))

    def test_the_first_try_reuses_the_takes_own_noise(self):

        box = self.masks["box"]
        own = torch.randn(4, 2, 6, 6, generator=torch.Generator().manual_seed(1))     # a take made with seed 1
        for take_seed, eps in ((7, self.eps), (1, own)):
            with self.subTest(take_seed=take_seed):
                _, e, _ = self.ops({"type": "renoise", "mask": {"file": "box"}, "seed": "take"}, eps=eps, seed=take_seed)
                self.assertTrue(torch.equal(e[:, box], eps[:, box]))
        _, e, _ = self.ops({"type": "renoise", "mask": {"file": "box"}, "seed": 3})
        drawn = torch.randn(4, 2, 6, 6, generator=torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(e[:, box], drawn[:, box]))

    def test_a_removal_leaves_its_state_and_noise_together(self):
        """remove put fresh noise in the state's hole and kept the old noise as the state's: the signal there read
        hundreds (487 at step 1 with a seed of its own)."""
        from freedirector.inference import sampler
        box = self.masks["box"]
        x, e, _ = self.ops({"type": "remove", "mask": {"file": "box"}, "seed": 1})
        torch.testing.assert_close(sampler.signal(x, e, 0.7)[:, box], torch.zeros(4, int(box.sum())))

    def test_a_recolor_leaves_the_cells_outside_its_mask_exactly(self):
        x, _, before = self.ops({"type": "recolor", "mask": {"file": "box"}, "target_rgb": [0.9, 0.1, 0.1]})
        outside = ~self.masks["box"]
        self.assertTrue(torch.equal(x[:, outside], before[:, outside]))


class RefineNoise(unittest.TestCase):
    def test_cells_a_refine_drops_get_the_sources_noise_back(self):
        """The cells a refine drops follow the source from its step on, but kept the noise the edit's op gave them
        (the mirror's flipped noise on the 303 its refine dropped at step 3: their signal up to 63 at step 4)."""
        import numpy as np
        from freedirector.worker import Worker
        shape = (4, 7, 6, 6)
        src = {"eps": torch.randn(shape, generator=torch.Generator().manual_seed(7))}
        region = torch.zeros(7, 6, 6)
        region[:, :, :4] = 1                                   # the edit's region: columns 0-3
        found = torch.zeros(7, 6, 6, dtype=torch.bool)
        found[:, :, 0] = True                                  # the new object, column 0; its margin, column 1
        session = edits.Session(types.SimpleNamespace(states=[]), [region], [1], {}, torch.full(shape, 9.0))
        stub = types.SimpleNamespace(gen=types.SimpleNamespace(devices=["cpu"]))
        items = [(0, {"name": "m", "mask": {"file": "m"}}, {"at": 3, "query": "robot", "dilate": 0, "margin": 1})]
        with tempfile.TemporaryDirectory() as out, mock.patch("freedirector.vision.measure.Perception"), \
                mock.patch("freedirector.codecs.media.decode_video", return_value=np.zeros((7, 24, 24, 3), np.uint8)), \
                mock.patch("freedirector.vision.regions.region_masks", return_value=(found, None)):
            Worker._refine(stub, {"source": "take"}, src, types.SimpleNamespace(latent_frames=7), out, {}, items,
                           session, types.SimpleNamespace(step=3, x0=torch.zeros(shape)))
        self.assertTrue(torch.equal(session.eps[..., 2:4], src["eps"][..., 2:4]))
        self.assertTrue(bool((session.eps[..., :2] == 9.0).all()))


class KnnScale(unittest.TestCase):
    def test_a_frames_row_preference_is_in_its_own_units(self):
        """kNN's row term was scaled by the whole clip's spread, so cells of another shot (a state against the wrong
        noise, its signal in the hundreds) reweighted this frame's matches."""
        import sys
        from freedirector.control import analysis
        z = torch.randn(4, 2, 6, 6, generator=torch.Generator().manual_seed(3))
        hole = torch.zeros(2, 6, 6, dtype=torch.bool)
        hole[0, 2:4, 2:4] = True
        seen = []

        def knn(dispatch, q, cands):
            seen.append(cands[:, -1].clone())
            return torch.zeros(q.shape[0], 1, dtype=torch.long)
        loud = z.clone()
        loud[:, 1] *= 1000                                     # the other frame
        with mock.patch.dict(sys.modules, {"flashlib": types.SimpleNamespace(flash_knn_dispatch=None)}), \
                mock.patch.object(analysis, "_bucketed_knn", knn):
            analysis.knn_fill(z, hole)
            calm = seen[0]
            seen.clear()
            analysis.knn_fill(loud, hole)
        torch.testing.assert_close(seen[0], calm)


class RecolorPixels(unittest.TestCase):
    def test_circular_hue_keeps_both_sides_of_red_and_excludes_neutrals(self):
        from freedirector.control import analysis
        rgb = [[1., .1, .25], [1., .2, .1], [.1, .8, .1], [.61, .6, .6]]
        z = torch.tensor(rgb).T[:, None, None]
        mask = torch.ones(1, 1, 4, dtype=torch.bool)
        out, share = analysis.recolor_pixels(z, mask, torch.eye(3), torch.zeros(3), [0, 0, 1], hue=[340, 15])
        self.assertAlmostEqual(share, .5)
        self.assertTrue(torch.all(out[2, :, :, :2] > .9))
        self.assertTrue(torch.equal(out[..., 2:], z[..., 2:]))

    def test_yellow_pixels_turn_blue_at_their_luminance_and_red_stays(self):
        """With rgb = the latent itself (A = I, b = 0), the yellow pixels of the mask become the target's hue at their
        own luminance; a red pixel in the mask and a yellow one outside it are not touched."""
        from freedirector.control import analysis
        z = torch.zeros(3, 1, 1, 4)
        z[:, 0, 0, 0] = torch.tensor([0.9, 0.8, 0.1])          # bright yellow, in the mask
        z[:, 0, 0, 1] = torch.tensor([0.45, 0.4, 0.05])        # dark yellow, in the mask
        z[:, 0, 0, 2] = torch.tensor([0.8, 0.1, 0.1])          # red, in the mask
        z[:, 0, 0, 3] = torch.tensor([0.9, 0.8, 0.1])          # yellow, outside
        mask = torch.tensor([[[True, True, True, False]]])
        out, share = analysis.recolor_pixels(z, mask, torch.eye(3), torch.zeros(3), [0.15, 0.45, 0.95], hue=[30, 90])
        luma = lambda v: float(0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2])
        for i in (0, 1):
            new = out[:, 0, 0, i]
            self.assertGreater(float(new[2]), float(new[0]))                       # blue now dominates red
            self.assertAlmostEqual(luma(new), min(luma(z[:, 0, 0, i]), 1.3 * luma([0.15, 0.45, 0.95])), delta=0.06)
        self.assertTrue(torch.equal(out[:, 0, 0, 2], z[:, 0, 0, 2]))
        self.assertTrue(torch.equal(out[:, 0, 0, 3], z[:, 0, 0, 3]))
        self.assertAlmostEqual(share, 2 / 3, places=5)


class Refusals(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE"):
            patch = mock.patch.object(client, name, tmp.name)
            patch.start()
            self.addCleanup(patch.stop)

    def branch(self, edit_list, **more):
        return call("branch", {"source": "take", "prompt": "a cat", "edits": edit_list, **more}, dry_run=True)

    def test_single_edit_fields_are_refused(self):
        with self.assertRaisesRegex(ToolError, "single edit's fields"):
            self.branch([{"name": "a", "start": 1, "mask": BOX}], mask=BOX)

    def test_visible_move_needs_an_enclosing_region_and_uses_destination_noise(self):
        op = dict(type="move", mask=BOX, from_visible=True, dy=-.1)
        with self.assertRaisesRegex(ToolError, "enclosing"):
            call("branch", dict(source="take", state_ops=[op]), dry_run=True)
        for extra, message in [({"seed": 1}, "noise"), ({"type": "mirror"}, "move only")]:
            with self.assertRaisesRegex(ToolError, message):
                self.branch([dict(name="a", start=2, mask=BOX, state_ops=[dict(op, **extra)])])

    def test_names_repeat(self):
        with self.assertRaisesRegex(ToolError, "repeat"):
            self.branch([{"name": "a", "start": 1, "mask": BOX}, {"name": "a", "start": 2, "mask": BOX}])

    def test_a_start_after_an_entry_is_refused(self):
        with self.assertRaisesRegex(ToolError, "after edit a's entry"):
            self.branch([{"name": "a", "start": 1, "mask": BOX}, {"name": "b", "start": 3, "mask": BOX}], start=2)

    def test_a_plate_fill_reaches_the_job_with_its_subject(self):
        """It was refused (the session held no plate); now one per edit, its subject resolved like its mask."""
        job = self.branch([{"name": "a", "start": 2, "mask": BOX,
                            "state_ops": [{"type": "remove", "mask": BOX, "fill": "plate", "subject": BOX}]}])["submit"]
        self.assertEqual(job["edits"][0]["state_ops"][0]["fill"], "plate")
        self.assertIn("subject", job["edits"][0]["state_ops"][0])
        with self.assertRaisesRegex(ToolError, "one state op of an edit"):
            self.branch([{"name": "a", "start": 2, "mask": BOX,
                          "state_ops": [{"type": "remove", "mask": BOX, "fill": "plate"},
                                        {"type": "mirror", "mask": BOX, "fill": "auto"}]}])

    def test_a_stop_must_follow_the_start(self):
        with self.assertRaisesRegex(ToolError, "stop 2 must come after"):
            self.branch([{"name": "a", "start": 2, "mask": BOX}], stop=2)

    def test_a_refine_or_lock_before_the_entry_is_refused(self):
        for key, value in (("refine", {"at": 1, "query": "toy"}), ("lock", {"from": 1})):
            with self.subTest(key=key), self.assertRaisesRegex(ToolError, "before its entry step"):
                self.branch([{"name": "a", "start": 2, "mask": BOX, key: value}])

    def test_refines_at_two_steps_reach_the_job(self):
        """A refine at step 3 and a closer one at step 5, each with its mask, limited to the edit's time."""
        job = self.branch([{"name": "a", "start": 1, "mask": BOX, "time": [1.0, 2.0],
                            "refine": [{"at": 3, "query": "toy", "with": BOX, "dilate": 1},
                                       {"at": 5, "query": "toy", "with": BOX, "dilate": 0}]}])["submit"]
        refines = job["edits"][0]["refine"]
        self.assertEqual([(r["at"], r["dilate"]) for r in refines], [(3, 1), (5, 0)])
        self.assertTrue(all(r["with"]["intersect"][1]["time"] == [1.0, 2.0] for r in refines))

    def test_resume_needs_an_edit_list_and_a_start(self):
        with self.assertRaisesRegex(ToolError, "continues an edit list"):
            call("branch", {"source": "take", "prompt": "a cat", "mask": BOX, "resume_from": "probe"}, dry_run=True)
        with self.assertRaisesRegex(ToolError, "needs start"):
            self.branch([{"name": "a", "start": 1, "mask": BOX}], resume_from="probe")

    def test_a_resume_may_start_after_an_entry(self):
        """Resumed at step 3, an edit that entered at 1 goes on (no refusal), and the job starts at 3."""
        job = self.branch([{"name": "a", "start": 1, "mask": BOX}], resume_from="probe", start=3)["submit"]
        self.assertEqual((job["start"], job["resume_from"]), (3, "probe"))

    def test_replay_keeps_an_edit_of_a_finished_resume_from(self):
        """replay needs resume_from, the same name in that run's edit list and a run that finished (not a probe
        stopped at the step); then it reaches the job, whether the edit entered before the resume step or after."""
        for job_id, job in (("e16", {"kind": "branch", "start": 1, "edits": [{"name": "a"}]}),
                            ("probe", {"kind": "explore", "start": 1, "stop": 3, "edits": [{"name": "a"}]})):
            os.makedirs(client.job_dir(job_id))
            with open(os.path.join(client.job_dir(job_id), "record.json"), "w") as f:
                json.dump({"job": job}, f)
        a = {"name": "a", "start": 1, "mask": BOX, "replay": True}
        for edit_list, more, why in (([a], {}, "give resume_from"),
                                     ([dict(a, name="b")], {"resume_from": "e16", "start": 3}, "none of that name"),
                                     ([a], {"resume_from": "probe", "start": 3}, "stopped at step 3")):
            with self.subTest(why), self.assertRaisesRegex(ToolError, why):
                self.branch(edit_list, **more)
        job = self.branch([a, {"name": "b", "start": 3, "mask": BOX}], resume_from="e16", start=3)["submit"]
        self.assertTrue(job["edits"][0]["replay"])
        job = self.branch([dict(a, start=4)], resume_from="e16", start=3)["submit"]
        self.assertEqual((job["edits"][0]["start"], job["edits"][0]["replay"]), (4, True))

    def test_a_replayed_edit_given_by_name_comes_from_the_record(self):
        """A replayed edit given only its name and replay is the resumed run's edit (start, mask and all); a field
        the record holds otherwise is refused, and an edit that is not replayed must give start and mask."""
        made = {"name": "a", "start": 1, "mask": dict(BOX, feather=1), "region_bias": [{"phrase": "cat", "inside": 2}]}
        os.makedirs(client.job_dir("e17"))
        with open(os.path.join(client.job_dir("e17"), "record.json"), "w") as f:
            json.dump({"job": {"kind": "branch", "start": 1, "edits": [made]}}, f)
        job = self.branch([{"name": "a", "replay": True}, {"name": "b", "start": 3, "mask": BOX}],
                          resume_from="e17", start=3)["submit"]
        self.assertEqual(job["edits"][0], {**made, "replay": True})
        same = self.branch([dict(made, replay=True)], resume_from="e17", start=3)["submit"]
        self.assertEqual(same["edits"][0], {**made, "replay": True})
        with self.assertRaisesRegex(ToolError, r"\['mask'\] differ from it"):
            self.branch([{"name": "a", "replay": True, "mask": {"box": [0, 0, 1, 1]}}], resume_from="e17", start=3)
        with self.assertRaisesRegex(ToolError, r"edits\[0\] \(b\): missing 'mask'"):
            self.branch([{"name": "b", "start": 1}])

    def test_an_edit_list_queues_one_job(self):
        """The job starts at the earliest entry, each edit's time limits its region, and a stop makes it an
        explore job."""
        res = self.branch([{"name": "a", "start": 2, "mask": BOX, "time": [1.0, 2.0]},
                           {"name": "b", "start": 1, "mask": BOX}], stop=4)
        job = res["submit"]
        self.assertEqual((job["kind"], job["start"], job["stop"]), ("explore", 1, 4))
        self.assertEqual(job["edits"][0]["mask"]["intersect"][1], {"box": [0, 0, 1, 1], "time": [1.0, 2.0]})
        self.assertNotIn("time", job["edits"][0])


if __name__ == "__main__":
    unittest.main()
