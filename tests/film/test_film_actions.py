# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Run the published high-level actions on a tiny imported grid with a stand-in for the queue."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from freedirector import edit
from freedirector.edit.execution import session
from freedirector.harness import call, client, trace
from freedirector.harness.program import _read
from tests.film.test_film_review import encode


class SmallPreview(torch.nn.Module):
    """Same spatial and channel arrangement as the preview's two upsamplers."""
    def __init__(self):
        super().__init__()
        self.inp = self.b0 = self.b1 = self.b2 = torch.nn.Identity()
        self.out = torch.nn.Conv2d(3, 3, 3, bias=False)

    def up1(self, x):
        return x.repeat_interleave(4, dim=1)

    up2 = up1


class Interface(unittest.TestCase):
    def test_iterative_fit_preserves_cpu_readout_and_retries_only_memory_failures(self):
        from freedirector.film import features
        from freedirector.harness import timing, tools
        model = SmallPreview()
        readout = features._extractor(model)
        clean = torch.ones(2, 3, 4, 5)
        goal = torch.zeros_like(readout(clean))
        args = (readout, clean, goal, torch.ones_like(clean[:, :1]), 2, .002, torch.ones_like(goal[:, :1]))
        with patch.object(features.ENV.FIT_CUDA, "value", 0), patch.object(tools, "_device") as choose:
            expected = features._refine(*args)
            choose.assert_not_called()
        device = torch.device("cpu")
        with patch.object(features.ENV.FIT_CUDA, "value", 1), patch.object(tools, "_device") as choose:
            choose.return_value = None
            info = {}
            self.assertTrue(torch.equal(expected, features._refine(*args, info=info)))
            self.assertEqual(info, dict(device="cpu", fallback="no harness GPU"))
            with patch.object(features.ENV.FIT_CUDA, "value", 2), self.assertRaisesRegex(ValueError, "requires a GPU"):
                features._refine(*args)
            choose.return_value = (device, [], False)
            replica = readout.on(device)
            self.assertIsNot(replica.model, model)
            self.assertTrue(torch.equal(replica.filters, readout.filters))
            self.assertTrue(torch.equal(expected, features._refine(*args)))
            with patch.object(features._Readout, "on", side_effect=torch.cuda.OutOfMemoryError), \
                    patch.object(torch.cuda, "empty_cache") as release, timing.capture():
                info = {"device": "cuda:0"}
                self.assertTrue(torch.equal(expected, features._refine(*args, info=info)))
                self.assertEqual(info, dict(device="mixed", fallback="GPU out of memory"))
                self.assertTrue(torch.equal(expected, features._refine(*args, info=info)))
                self.assertEqual(set(timing.seconds()), {"fit_cpu", "fit_cuda"})
                release.assert_called_once()
                with patch.object(features.ENV.FIT_CUDA, "value", 2), self.assertRaisesRegex(ValueError, "out of memory"):
                    features._refine(*args)
            original = torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic
            with patch.object(features._Readout, "on", side_effect=RuntimeError("broken")):
                with self.assertRaisesRegex(RuntimeError, "broken"):
                    features._refine(*args)
            self.assertEqual(original, (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic))
        self.assertTrue((clean == 1).all())

    def test_every_api_level_offers_actions_and_honors_preview_cap_and_retry(self):
        take = edit.Take(id="base", width=256, height=256, seconds=22/24, shots=(), prompt="A prop.")
        for level in edit.LEVELS:
            self.assertTrue({"place_reference", "check_pass", "export_video"} <= edit.api(level).keys())
        args = dict(video=take, mode="carry", prompt="The prop moves.", first=0, box=[.3,.3,.5,.7])
        with session.opened(max_renders=2) as s:
            preview = edit.place_reference(**args, dry_run=True)
            self.assertFalse(s.renders)

            def result(name, q, dry_run=False):
                self.assertEqual(name, "place_reference")
                job = "retry" if q["variant"] == "tight" else "first"
                return dict(job=job, calls=[dict(tool="branch",job=job)], settings={}, met=False,
                            retry=dict(variant="tight"), issues=[dict(kind="drift",frames=[[3,4]])],
                            next_step="Use a smaller mask.")
            with patch("freedirector.edit.call", side_effect=result):
                run = preview.render()
                self.assertIs(run.met, False)
                self.assertEqual(run.checks["issues"][0]["frames"], [[3,4]])
                self.assertEqual(run.retry().id, "retry")
                self.assertEqual(s.renders, ["first", "retry"])
                with self.assertRaisesRegex(edit.EditError, "spent"):
                    edit.place_reference(**args)

    def test_incompatible_modes(self):
        args = dict(source="take", first=0, prompt="She smiles.", mode="carry")
        with self.assertRaisesRegex(ValueError, "box"):
            call("place_reference", args, dry_run=True)
        with self.assertRaisesRegex(ValueError, "warp"):
            call("place_reference", dict(args, box=[.2,.4,.5,.6], warp=dict(lift=.1, radius=.5)), dry_run=True)
        with self.assertRaisesRegex(ValueError, "reference"):
            call("place_reference", dict(args, mode="shot"), dry_run=True)
        with self.assertRaisesRegex(ValueError, "option"):
            call("place_reference", dict(args, mode="shot", box=[0,0,1,1], reference="other"), dry_run=True)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "needs the layers extra")
class Actions(unittest.TestCase):
    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for field in ["JOBS", "OUT"]:
            self.enterContext(patch.object(client, field, str(self.d)))
        self.canvas = (256, 256, 22)
        self.take = self.d / "source"
        self.take.mkdir()
        base = torch.randn(3, 7, 16, 16, generator=torch.Generator().manual_seed(1))
        self.states = [dict(step=k, sigma=1-k/10, x=base+1) for k in range(8)]
        self.data = dict(geometry=self.canvas, states=self.states, steps=8, video=base, eps=torch.zeros_like(base),
                         audio=torch.zeros(1), eps_audio=torch.zeros(1))
        torch.save(self.data, self.take/"traj.pt")
        self.pixels = np.stack([np.random.default_rng(42).integers(0, 240, (256, 256), dtype=np.uint8)]*22)
        encode(self.take/"video.mp4", self.pixels)
        encode(self.take/"recon.mp4", self.pixels)
        spec = dict(id="source", kind="import", prompt="The source.")
        record = dict(job=spec, canvas=self.canvas, grid_steps=8)
        (self.take/"record.json").write_text(json.dumps(record))
        self.enterContext(patch("freedirector.control.latent_tools.Preview")).return_value.model = SmallPreview()
        self.enterContext(patch("freedirector.harness.composition.chains._step", side_effect=self.submit))

    def submit(self, calls, name, **args):
        self.assertEqual(name, "branch")
        job = call("branch", args, dry_run=True)["submit"]
        path = self.d/job["id"]
        path.mkdir()
        state = torch.load(job["state"]["file"], weights_only=True)
        mask = torch.load(job["mask"]["latent_file"], weights_only=True)
        k = job["start"]
        self.assertTrue(torch.equal(state[:,~mask], self.states[k]["x"][:,~mask]))
        self.assertFalse(torch.equal(state, self.states[k]["x"]))
        states = [dict(s, x=state) if s["step"] == k else s for s in self.states]
        torch.save(dict(self.data, states=states), path/"traj.pt")
        (path/"record.json").write_text(json.dumps(dict(job=job, canvas=self.canvas, grid_steps=8)))
        encode(path/"video.mp4", self.pixels)
        calls.append(dict(job=job["id"], tool=name, status="done"))
        return dict(job=job["id"], status="done")

    def test_all_modes_make_one_checked_pass_each_and_detect_an_unchanged_decode(self):
        args = dict(source="source", prompt="The action.", first=0, box=[.36,.45,.64,.7], limbs=[])
        variants = dict(shot=dict(box=None, reference="source", reference_frame=17, end=5),
                        carry=dict(shift=[.16,0], scale=1.1),
                        warp=dict(warp=dict(lift=-.15, radius=.4, ramp=2)))
        program = str(self.d/"program.json")
        with trace(program):
            for mode, extra in variants.items():
                with self.subTest(mode=mode):
                    r = call("place_reference", dict(args, mode=mode, **extra))
                    self.assertEqual(len(r["calls"]), 1)
                    self.assertFalse(r["met"])
                    self.assertIn("weak", [q["kind"] for q in r["issues"]])
                    self.assertEqual(r["missing"], [])
                    self.assertEqual(len(json.loads(Path(r["report"]).read_text())["frames"]), 22)
                    self.assertEqual(r["settings"]["mode"], mode)
        _, calls = _read(program)
        self.assertEqual([c["tool"] for c in calls], ["place_reference"]*len(variants))

    def test_tracked_preview_matches_the_live_write_and_respects_guards(self):
        box = [.26, .25, .74, .75]
        for variant in ("normal", "tight"):
            with self.subTest(variant=variant):
                args = dict(source="source", prompt="A curved stripe.", first=0, box=box, mode="warp",
                            warp=dict(lift=.1, radius=.42), variant=variant, limbs=[],
                            anchors=[dict(frame=21, box=[.30, .23, .74, .69])],
                            protect=dict(box=[0., 0., .42, 1.]))
                preview = call("place_reference", args, dry_run=True)
                self.assertTrue(Path(preview["write_preview"]["sheet"]).is_file())
                self.assertEqual(preview["write_preview"]["parts"][0]["name"], "warp")
                measured = torch.load(preview["mask"]["latent_file"], weights_only=True)
                self.assertFalse(measured[..., :7].any())
                live = call("place_reference", args)["settings"]
                actual = torch.load(live["mask"]["latent_file"], weights_only=True)
                self.assertTrue(torch.equal(measured, actual))
                self.assertEqual(int(actual.sum()), preview["cells"])

    def test_observations_must_cover_the_last_frame(self):
        args = dict(source="source", mode="warp", warp=dict(lift=.1, radius=.5), prompt="A curve.", first=0, box=[.3,.5,.7,.67])
        with self.assertRaisesRegex(ValueError, "anchor"):
            call("place_reference", dict(args, anchors=[dict(frame=5, box=args["box"])]))
        with self.assertRaisesRegex(ValueError, r"ending at frame 6 .*end=7.*Received \[5\]"):
            call("place_reference", dict(args, end=7, anchors=[dict(frame=5, box=args["box"])]))
        with self.assertRaisesRegex(ValueError, "visible"):
            call("place_reference", dict(args, protect=dict(box=[0,0,1,1])))

    def test_last_real_sample_shares_a_group_only_with_import_padding(self):
        args = dict(source="source", prompt="One motion.", first=0, end=19, limbs=[])
        box = [.35, .41, .65, .72]
        motion = dict(mode="warp", box=box, warp=dict(lift=.1, radius=.5), anchors=[dict(frame=18, box=box)])
        self.assertEqual(call("place_reference", dict(args, **motion), dry_run=True)["end"], 18)
        path = self.take/"record.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), tail_frames=3)))
        preview = call("place_reference", dict(args, **motion), dry_run=True)
        self.assertEqual((preview["end"], preview["visible_end"], preview["padding"]), (22, 19, 3))
        self.assertTrue(torch.load(preview["mask"]["latent_file"], weights_only=True)[-1].any())
        # Anchor and per-frame box counts stay on the real clock, including the last partial group.
        local = dict(args, mode="replace", box=box)
        self.assertEqual(call("edit_region", local, dry_run=True)["visible_end"], 19)
        part = dict(kind="redraw", name="subject", first=18, end=19, boxes=[box])
        multi = dict(args, mode="compose", regions=[part])
        result = call("edit_region", multi, dry_run=True)
        self.assertEqual(result["regions"][0]["groups"], [6])
        self.assertEqual(result["regions"][0]["padding"], 3)
        self.assertEqual((result["first"], result["end"], result["padding"]), (18, 22, 3))
        short = dict(kind="redraw", name="subject", first=0, end=13, box=box)
        early = call("edit_region", dict(multi, regions=[short]), dry_run=True)
        self.assertEqual(early["end"], 13)
        self.assertNotIn("padding", early)
        self.assertNotIn("visible_end", early)
        with self.assertRaisesRegex(ValueError, "interval"):
            call("edit_region", dict(multi, regions=[dict(part, first=19)]), dry_run=True)
        with self.assertRaisesRegex(ValueError, "cut splits"):
            call("edit_region", dict(local, boundary="exact"), dry_run=True)
        # An earlier split still has real neighbours, even if the same import has a working tail.
        earlier = call("edit_region", dict(local, end=15), dry_run=True)
        self.assertEqual(earlier["end"], 13)
        self.assertNotIn("padding", earlier)

    def test_template_reused_only_for_identical_media_grid_and_selection(self):
        from freedirector.film import actions
        box = [.3,.5,.7,.67]
        with patch.object(actions, "_match", wraps=actions._match) as match:
            first, _ = actions.track("source", self.canvas, 0, 20, box)
            again, _ = actions.track("source", list(self.canvas), 0, 20, list(box))
            np.testing.assert_array_equal(first, again)
            self.assertEqual(match.call_count, 1)
            actions.track("source", self.canvas, 0, 20, box, [dict(frame=19, box=box)])
            self.assertEqual(match.call_count, 1)
            actions.track("source", self.canvas, 0, 21, box)
            actions.track("source", self.canvas, 0, 20, [.35,.5,.7,.67])
            encode(self.take/"video.mp4", 255 - self.pixels)
            actions.track("source", self.canvas, 0, 20, box)
            self.assertEqual(match.call_count, 4)
