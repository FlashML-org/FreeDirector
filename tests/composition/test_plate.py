# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The plate fill: the spot a subject leaves gets the take's own background (each location's mean over
the frames the subject leaves it uncovered) on the take's own noise, and the branch holds it there at
every step, so only the subject's new place, the cells the take never shows and a one-cell seam are
re-rendered (no model or GPU needed).

    python -m unittest tests.composition.test_plate
"""
import json
import os
import re
import tempfile
import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from freedirector.inference import edits, sampler
from freedirector.harness import client
from freedirector.worker import Worker, rendered_tokens

CV = sampler.canvas(960, 544, 124)
FR, H, W = CV.latent_frames, 34, 60
BOX = {"box": [0.1, 0.3, 0.3, 0.7]}
SIGMA = 0.6


def take(pan=0, parked=False):
    """A smooth textured background (rolled by `pan` cells a frame, a pan) with a bright square running
    left to right across it (or standing still); returns the clean latent, the background and the
    square's mask."""
    g = torch.Generator().manual_seed(0)
    bg = 3 * F.avg_pool2d(torch.randn(4, 1, H, W, generator=g), 9, stride=1, padding=4)
    z = torch.cat([torch.roll(bg, f * pan, dims=-1) for f in range(FR)], 1)
    z = z + 0.01 * torch.randn(z.shape, generator=g)
    subject = torch.zeros(FR, H, W, dtype=torch.bool)
    for f in range(FR):
        x0 = 4 if parked else 4 + f
        subject[f, 12:22, x0:x0 + 8] = True
    return torch.where(subject[None], torch.full_like(z, 3.0), z), bg, subject


def run_ops(op, z, subject, knn=None):
    """Worker.state_ops on the take's state entering a step at SIGMA; kNN replaced by `knn` (it needs
    FlashLib). Returns the new state, its noise, the take's noise and the fill."""
    eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(1))
    stub = types.SimpleNamespace(dev="cpu", lat_mask=lambda spec, src_id, src, cv: subject.float())
    job = {"source": "take", "state_ops": [op]}
    with mock.patch("freedirector.control.analysis.knn_fill", side_effect=knn or (lambda m, hole, *a, **k: torch.zeros_like(m))):
        x, e, fills = Worker.state_ops(stub, job, {"eps": eps, "video": z}, CV, sampler.noised(z, eps, SIGMA), SIGMA)
    return x, e, eps, fills


class PlateFill(unittest.TestCase):
    def test_knn_donors_come_from_clean_take_and_only_fill_the_hole(self):
        z, _, subject = take()
        eps = torch.zeros_like(z)
        x = sampler.noised(z + 5, eps, SIGMA)
        excluded = subject.roll(12, -1)
        stub = types.SimpleNamespace(dev="cpu", lat_mask=lambda spec, *a: subject if spec == BOX else excluded)
        for typ in ("remove", "move", "mirror", "transform"):
            op = dict(type=typ, mask=BOX)
            if typ == "remove":
                op.update(fill="knn", exclude={"other": True})
            if typ in ("move", "transform"):
                op["dx"] = .2
            with self.subTest(typ=typ), mock.patch("freedirector.control.analysis.knn_fill", return_value=z) as match:
                y, _, _ = Worker.state_ops(stub, {"source": "take", "state_ops": [op]},
                                           {"eps": eps, "video": z}, CV, x.clone(), SIGMA)
                clean, hole, omit = match.call_args.args
                self.assertTrue(torch.equal(clean, z))
                self.assertTrue(torch.equal(hole, subject))
                if typ == "remove":
                    self.assertTrue(torch.equal(omit, excluded))
                    self.assertTrue(torch.equal(y[:, ~subject], x[:, ~subject]))
                self.assertTrue(torch.allclose(y[:, :, :5], x[:, :, :5]))

    def test_mirror_gives_the_old_spot_the_take_background_on_its_own_noise(self):
        """It got kNN background and fresh noise, and was re-rendered: the model redrew the park along the
        dog's path and invented a lamp post and a man where the dog had been."""
        z, bg, subject = take()
        x, e, eps, fills = run_ops({"type": "mirror", "mask": BOX, "seed": 3, "fill": "plate"}, z, subject)
        vacated = subject & ~subject.flip(-1)
        self.assertLess((sampler.signal(x, e, SIGMA) - bg.expand_as(z))[:, vacated].abs().max().item(), 0.05)
        self.assertTrue(torch.equal(e[:, vacated], eps[:, vacated]))
        plate, noise, held, rendered = fills["plate"]
        self.assertTrue(torch.equal(held, vacated))
        self.assertTrue(torch.equal(rendered, subject.flip(-1)))
        self.assertTrue(torch.equal(noise, eps))
        self.assertEqual(fills["notes"], [{"op": "mirror", "fill": "plate", "fresh_cells": 0}])   # no seed in it

    def test_the_plate_keeps_the_first_latent_frame_of_each_vae_chunk_apart(self):
        """A VAE chunk's first latent frame encodes one video frame and the others four, so their latents
        differ on a still background too: one mean for both flashed the old spot at every chunk start
        (every 17 video frames) in the dog's v3."""
        z, bg, subject = take()
        first = (torch.arange(FR) % edits.CHUNK == 0).float()[None, :, None, None]
        plate = edits.background_fill(torch.where(subject[None], z, z + first), subject)
        spot = subject.any(0)
        self.assertLess((plate - bg - first)[:, :, spot].abs().max().item(), 0.05)

    def test_move_and_remove_fill_with_the_plate(self):
        z, bg, subject = take()
        for op in ({"type": "move", "mask": BOX, "dx": 0.2, "fill": "plate"},
                   {"type": "remove", "mask": BOX, "fill": "plate"}):
            with self.subTest(op=op["type"]):
                x, e, eps, fills = run_ops(op, z, subject)
                plate, noise, held, rendered = fills["plate"]
                self.assertTrue(held.any())
                self.assertFalse((held & ~subject).any())
                self.assertLess((sampler.signal(x, e, SIGMA) - bg.expand_as(z))[:, held].abs().max().item(), 0.05)
                self.assertFalse((held & rendered).any())
                if op["type"] == "remove":                    # a removed subject's border is re-rendered
                    self.assertFalse((rendered & ~subject).any())

    def test_a_spot_the_take_never_shows_is_re_rendered_not_held(self):
        """A parked subject covers its spot in every frame: its plate is a smooth guess, which held at
        every step would stay a blurred patch."""
        z, bg, subject = take(parked=True)
        x, e, eps, fills = run_ops({"type": "remove", "mask": BOX, "seed": 3, "fill": "plate"}, z, subject)
        plate, noise, held, rendered = fills["plate"]
        self.assertFalse(held.any())
        self.assertTrue(torch.equal(rendered, subject))
        fresh = torch.randn(z.shape, generator=torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(e[:, subject], fresh[:, subject]))
        self.assertEqual(fills["notes"][0]["fresh_cells"], int(subject.sum()))

    def test_without_fill_the_old_spot_keeps_knn_and_fresh_noise(self):
        z, bg, subject = take()
        knn = mock.Mock(side_effect=lambda m, hole, *a, **k: torch.zeros_like(m))
        x, e, eps, fills = run_ops({"type": "mirror", "mask": BOX, "seed": 3}, z, subject, knn)
        vacated = subject & ~subject.flip(-1)
        fresh = torch.randn(z.shape, generator=torch.Generator("cpu").manual_seed(3))
        knn.assert_called_once()
        self.assertTrue(torch.equal(e[:, vacated], fresh[:, vacated]))
        self.assertIsNone(fills["plate"])

    def test_a_knn_remove_draws_its_noise_from_the_op_seed(self):
        """It drew unseeded noise, so the same remove job rendered differently each time."""
        z, bg, subject = take()
        op = {"type": "remove", "mask": BOX, "seed": 3}
        first, e = run_ops(op, z, subject)[:2]
        again, other = (run_ops(o, z, subject)[0] for o in (op, dict(op, seed=4)))
        self.assertTrue(torch.equal(first, again))
        self.assertFalse(torch.equal(first, other))
        fresh = torch.randn(z.shape, generator=torch.Generator().manual_seed(3))
        self.assertTrue(torch.allclose(first[:, subject], SIGMA * fresh[:, subject]))   # kNN stand-in: zeros
        self.assertTrue(torch.equal(e[:, subject], fresh[:, subject]))      # the state's noise goes with it

    def test_knn_hold_copies_the_take_background_in_and_holds_it(self):
        """A kNN seed only at the gap's entry drifted from the real background (darker beside the toy, e19):
        knn_hold copies the take's final background into the hole and holds it at every step, its border
        re-rendered."""
        z, bg, subject = take()
        knn = mock.Mock(side_effect=lambda m, hole, *a, **k: torch.where(hole[None], bg.expand_as(m), m))
        x, e, eps, fills = run_ops({"type": "remove", "mask": BOX, "fill": "knn_hold"}, z, subject, knn)
        plate, noise, held, rendered = fills["plate"]
        self.assertTrue(torch.equal(knn.call_args[0][0], z))
        self.assertTrue(torch.equal(held | rendered, subject) and not (held & rendered).any())
        self.assertTrue(held.any() and rendered.any())
        self.assertTrue(torch.equal(noise, eps) and torch.equal(e[:, held], eps[:, held]))
        self.assertLess((sampler.signal(x, e, SIGMA) - bg.expand_as(z))[:, held].abs().max().item(), 1e-4)

    def test_a_knn_remove_never_copies_from_its_exclude(self):
        """A hole beside a new object (the T-rex's cells a toy leaves) copied the toy's latents into the hole; with
        exclude the fill gets those cells as never-copied-from."""
        z, bg, subject = take()
        toy = torch.zeros_like(subject)
        toy[:, 12:22, 2:4] = True
        eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(1))
        stub = types.SimpleNamespace(dev="cpu", lat_mask=lambda spec, src_id, src, cv: (toy if spec == "toy" else subject).float())
        seen = []
        knn = lambda m, hole, exclude=None, **k: seen.append(exclude) or torch.zeros_like(m)
        for op, want in (({"type": "remove", "mask": BOX, "seed": 3, "exclude": "toy"}, toy), ({"type": "remove", "mask": BOX}, None)):
            seen.clear()
            with mock.patch("freedirector.control.analysis.knn_fill", side_effect=knn):
                Worker.state_ops(stub, {"source": "take", "state_ops": [op]}, {"eps": eps, "video": z}, CV,
                                 sampler.noised(z, eps, SIGMA), SIGMA)
            self.assertEqual(len(seen), 1)
            self.assertTrue(seen[0] is None if want is None else torch.equal(seen[0], want))

    def test_the_plate_counts_its_subject_as_covered(self):
        """The hole is the moving square's left half (the cells a new object leaves of an old one); the plate of
        those cells took in frames where the square's right half covered them; with the whole square as subject
        it is the background."""
        z, bg, square = take()
        hole = square.clone()
        for f in range(FR):
            hole[f, :, 4 + f + 4:] = False
        eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(1))
        stub = types.SimpleNamespace(dev="cpu",
                                     lat_mask=lambda spec, src_id, src, cv: (square if spec == "square" else hole).float())
        def plate_of(op):
            x, e, fills = Worker.state_ops(stub, {"source": "take", "state_ops": [op]}, {"eps": eps, "video": z}, CV,
                                           sampler.noised(z, eps, SIGMA), SIGMA)
            plate, noise, held, rendered = fills["plate"]
            return plate, held
        base = {"type": "remove", "mask": BOX, "seed": 3, "fill": "plate"}
        own, held_own = plate_of(base)
        whole, held_whole = plate_of(dict(base, subject="square"))
        self.assertTrue(held_whole.any())
        err = lambda p, h: (p - bg.expand_as(z))[:, h].abs().max().item()
        self.assertLess(err(whole, held_whole), 0.05)
        self.assertGreater(err(own, held_own), 0.3)              # the square's brightness averaged in

    def test_seam_zero_holds_the_whole_seen_hole(self):
        """A remove's plate re-renders the hole's one-cell border: a two-cell-wide hole was all border and the plate
        held none of it; with seam 0 it holds every cell the take shows."""
        z, bg, square = take(parked=True)
        hole = square.clone()
        hole[:, :, 6:] = False                              # columns 4 and 5 of the parked square: two cells wide
        moving_z, _, moving = take()
        stub = types.SimpleNamespace(dev="cpu", lat_mask=lambda spec, src_id, src, cv: (moving if spec == "seen" else hole).float())
        eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(1))
        def held_of(op):
            x, e, fills = Worker.state_ops(stub, {"source": "take", "state_ops": [op]}, {"eps": eps, "video": moving_z},
                                           CV, sampler.noised(moving_z, eps, SIGMA), SIGMA)
            return fills["plate"][2]
        base = {"type": "remove", "mask": BOX, "fill": "plate", "subject": "seen"}
        self.assertFalse(held_of(base).any())
        self.assertTrue(torch.equal(held_of(dict(base, seam=0)), hole & ((~moving).sum(0) >= 4)[None]))

    def test_auto_takes_the_plate_on_a_still_camera_that_shows_the_spot(self):
        for name, kw, want in (("still", {}, "plate"), ("pan", {"pan": 1}, "knn"), ("parked", {"parked": True}, "knn")):
            with self.subTest(take=name):
                z, bg, subject = take(**kw)
                x, e, eps, fills = run_ops({"type": "remove", "mask": BOX, "fill": "auto"}, z, subject)
                self.assertEqual(fills["notes"][0]["fill"], want)
                self.assertEqual(fills["plate"] is not None, want == "plate")


class PlateHold(unittest.TestCase):
    def test_blend_holds_the_plate_cells_at_every_step(self):
        z, bg, subject = take()
        eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(1))
        sig = [0.9, 0.8, 0.6, 0.45, 0.3, 0.15, 0.0]                         # entering steps 2..8
        src = types.SimpleNamespace(states=[{"step": 2 + j, "x": sampler.noised(z, eps, s)} for j, s in enumerate(sig[:-1])],
                                    video=z)
        plate = torch.zeros_like(z)
        editable = torch.zeros(FR, H, W)
        editable[:, :, 40:] = 1
        blend = edits.Blend(src, editable, plate=(plate, eps, subject))
        for j in range(len(sig) - 1):
            ctx = types.SimpleNamespace(step=2 + j, sigma=sig[j], sigma_next=sig[j + 1], x=torch.randn_like(z),
                                        x0=torch.randn_like(z))
            blend(ctx)
            r = sig[j + 1] / sig[j]
            src_next = src.states[j + 1]["x"] if j + 1 < len(src.states) else z
            held = torch.where(subject[None], sampler.noised(plate, eps, sig[j + 1]), src_next)
            want = editable[None] * (r * ctx.x + (1 - r) * ctx.x0) + (1 - editable[None]) * held
            self.assertTrue(torch.allclose(ctx.x_next, want))
        self.assertTrue(torch.equal(ctx.x_next[:, subject & (editable == 0)], plate[:, subject & (editable == 0)]))

    def test_hold_plate_re_renders_only_the_new_place_and_its_seam(self):
        z, bg, subject = take()
        mirrored = subject.flip(-1)
        region = edits.soften((subject | mirrored).float(), 1)               # both places, as with kNN
        hook = edits.Blend(types.SimpleNamespace(states=[], video=z), region)
        plate = (z, z, subject & ~mirrored, mirrored)
        hook, tok, plate_tok = Worker.hold_plate(types.SimpleNamespace(dev="cpu"), hook, {}, {}, plate)
        self.assertTrue(torch.equal(hook.editable, region * edits.soften(mirrored.float(), 1)))
        far = subject & ~edits.dilate_mask(mirrored, 1)
        self.assertEqual(hook.editable[far].max().item(), 0.0)
        self.assertIs(hook.plate[2], plate[2])
        self.assertTrue(plate_tok.any())
        self.assertLess(tok.sum().item(), rendered_tokens(region).sum().item())
