# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Pixel scope for same-shape repairs. Real masks and composites, synthetic tracker and worker."""
import unittest
from unittest.mock import patch

import numpy as np

from freedirector.vision import regions
from freedirector.codecs import viz
from freedirector.harness import ToolError, call
from freedirector.harness.composition import chains
from freedirector.harness import client
from freedirector.harness.composition import compositing
from freedirector.harness import jobs
from freedirector.harness.composition import layertools
from tests.composition.test_layertools import CV2, Jobs, N, flat


@unittest.skipUnless(CV2, "composite needs OpenCV")
class MaterialGuard(Jobs, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.per.LEVELS = dict(self.per.LEVELS, panel=[(230, 256), (160, 175), (130, 150)])
        self.args = dict(source="src", query="panel", prompt="A red panel.", phrase="red panel",
                         change="restyle", verify=False, id="surface")
        frames = flat()
        frames[:, 8:56, 24:104] = 248
        frames[:, 8:32, 60:68] = 100                 # a slot, inside a latent cell
        frames[10:20, 32:52, 98:112] = 200           # hand crosses the moving outline
        frames[:, 16:32, 32:48] = 168
        frames[:, 24:44, 76:84] = (140, 20, 220)
        self.job("src", frames)
        self.original = viz.read_video(client.video("src"))
        self.worker(drawn=np.full_like(frames, (230, 30, 20)))

    def test_default_surface_clips_before_export_without_tracking_again(self):
        args = dict(self.args, shots=[[5/24, 27/24]], at=[[.4, .7, .5]])
        with patch.object(layertools, "_pixels", side_effect=AssertionError("no new inference")), \
                patch.object(viz, "write_video", wraps=viz.write_video) as write:
            preview = call("restyle_by_repair", args, dry_run=True)
            result = call("restyle_by_repair", args)
        self.assertEqual(preview["steps"], [s["tool"] for s in result["calls"]])
        self.assertEqual(preview["steps"], ["make_mask", "repair", "repair", "composite"])
        self.assertEqual(self.per.tracked, [22])
        self.assertEqual([args["start"] for _, args in self.asked], [4, 5])
        self.assertEqual(chains.made_renders("restyle_by_repair", result), result["passes"])
        made, *_, comp = result["calls"]
        self.assertEqual(comp["arguments"]["tracks"], dict(take=made["tracked_pixels"]))
        selected = regions.load_pixels(made["tracked_pixels"])
        pixels = write.call_args.args[1]
        np.testing.assert_array_equal(pixels[~selected], self.original[~selected])
        self.assertTrue((pixels[selected] != self.original[selected]).any(-1).all())
        self.assertEqual(jobs.made_files("restyle_by_repair", result), [result["take"]])
        self.assertNotIn("pre_overlay", result)
        self.assertNotIn("look", result)
        out = viz.read_video(result["take"])
        self.assertEqual(len(out), N)
        for at in [(4, 44, 50), (27, 44, 50), (12, 20, 64), (12, 42, 100), (12, 44, 112)]:
            np.testing.assert_allclose(out[at], self.original[at], atol=8)
        for i in (5, 12, 26):
            np.testing.assert_allclose(out[i, 44, 50], [230, 30, 20], atol=8)

        np.testing.assert_allclose(out[25, 42, 100], [230, 30, 20], atol=8)

        # Ordinary latent finishing alone retains both defects on this exact repair.
        baseline = call("finish_edit", dict(edited=result["take_job"], original="src"))
        old = viz.read_video(baseline["video"])
        for pos in [(12, 20, 64), (12, 42, 100)]:
            self.assertGreater(np.abs(old[pos].astype(int) - self.original[pos]).mean(), 70)

    def test_disjoint_shots_share_no_boundary_pixels_and_look_reuses_the_measured_track(self):
        args = dict(self.args, shots=[[0, 10/24], [18/24, 32/24]], verify=True)
        with patch.object(layertools, "_pixels", side_effect=AssertionError("no new inference")), \
                patch.object(chains, "looked", return_value={"met": True}) as look:
            result = call("restyle_by_repair", args)
        self.assertEqual(self.per.tracked, [10, 14])
        where, = look.call_args.args[2]
        self.assertEqual(np.flatnonzero(where.any((1, 2))).tolist(), [*range(10), *range(18, 32)])
        out = viz.read_video(result["take"])
        for i in (10, 17, 32):
            np.testing.assert_allclose(out[i, 44, 50], self.original[i, 44, 50], atol=8)
        for i in (9, 18, 31):
            np.testing.assert_allclose(out[i, 44, 50], [230, 30, 20], atol=8)

    def test_grid_only_does_not_guess_a_contour_or_retrack(self):
        step = chains._step

        def grid_only(steps, name, **args):
            result = step(steps, name, **args)
            if name == "make_mask":
                result.pop("tracked_pixels", None)
            return result

        with patch.object(chains, "_step", side_effect=grid_only), \
                patch.object(layertools, "_pixels", side_effect=AssertionError("no new inference")):
            result = call("restyle_by_repair", self.args)
        self.assertNotIn("take", result)
        self.assertIn("outline", " ".join(result["warnings"]))
        self.assertEqual(result["take_job"], result["passes"][-1])

    def test_relief_is_a_separate_optional_composite_of_the_same_guarded_render(self):
        from pathlib import Path
        from freedirector.video_agent.session.handles import Handles

        result = call("restyle_by_repair", dict(self.args, leave=["hat"], protect=["face"]))
        tracks = result["surface_tracks"]
        self.assertEqual(tracks, result["calls"][-1]["arguments"]["tracks"])
        self.assertEqual(len(tracks["keep"]), 2)
        args = dict(original="src", edited=result["take_job"], tracks=tracks, grow=2)
        self.assertEqual(call("composite", args, dry_run=True)["out"], result["take"])
        self.assertEqual(call("composite", dict(args, relief_px=0), dry_run=True)["out"], result["take"])
        with patch.object(viz, "write_video", wraps=viz.write_video) as write:
            fix = call("composite", dict(args, relief_px=8))
        self.assertEqual(fix["relief_px"], 8)
        self.assertNotEqual(fix["video"], result["take"])
        selected, _ = compositing.read_tracks(tracks, self.original.shape[:3])
        np.testing.assert_array_equal(write.call_args.args[1][~selected], self.original[~selected])
        for invalid in (dict(tracks={"take_edit": tracks["take"]}),
                        dict(keep=["person"]), dict(base_video=result["take"]), dict(relief_px=33)):
            with self.assertRaises(ToolError):
                call("composite", {**args, "relief_px": 8, **invalid}, dry_run=True)
        handles = Handles(client.OUT)
        key = handles.save("composite", "layer", dict(args, relief_px=8))
        self.assertTrue(set(compositing.track_paths(tracks)) <= handles.read(key)["mask_sha256"].keys())
        Path(tracks["keep"][-1]).write_bytes(b"changed guard")
        with self.assertRaisesRegex(ToolError, "measured mask"):
            handles.read(key)

    def test_relief_recovers_dark_features_not_old_color_or_glints(self):
        orig = np.full((3, 40, 64, 3), 170, np.uint8)
        orig[:, :, 25:29] = (5, 20, 45)
        orig[:, :, 50:53] = 255
        mask = np.zeros(orig.shape[:3], bool)
        mask[:2, 5:34, 8:56] = True
        mask[:, 10:14] = False
        donor = np.full_like(orig, (200, 100, 50))
        donor[1, :, 25:29] = (10, 5, 2)
        new = donor.copy()
        compositing.restore_relief(orig, new, mask, 10)
        np.testing.assert_array_equal(new[~mask], donor[~mask])
        np.testing.assert_array_equal(new[:, :, 50:53], donor[:, :, 50:53])
        self.assertLess(new[0, 20, 26, 0], 90)
        np.testing.assert_allclose(new[0, 20, 26], new[0, 20, 26, 0] * np.array([1, .5, .25]), atol=1)
        np.testing.assert_array_equal(new[1, 20, 26], donor[1, 20, 26])
        self.assertTrue(np.all(new <= donor))

    def test_guards_survive_decoder_changes_and_only_real_foreground_is_offered(self):
        args = dict(self.args, change="recolor", protect=["face"], leave=["hat", "missing"], verify=True,
                    rgb=[.9, .1, .1], flatten=0, inside=3, start=5)
        with patch.object(chains, "looked", return_value={"met": True}) as look:
            result = call("restyle_by_repair", args)
        self.assertEqual(result["restored_front"], ["hat"])
        self.assertIn("missing", " ".join(result["warnings"]))
        self.assertEqual(look.call_args.args[1], result["take"])
        self.assertEqual([c["tool"] for c in result["calls"]], call("restyle_by_repair", args, dry_run=True)["steps"])
        self.assertEqual(result["calls"][1]["arguments"]["flatten"], 0)
        self.assertEqual(result["passes"], ["surface_p1"])
        _, repair = self.asked[-1]
        self.assertEqual(repair["mask"]["protect"], result["held"])
        self.assertEqual(repair["region_bias"][0]["inside"], 3)
        self.assertEqual(jobs.made_files("restyle_by_repair", result), [result["take"], result["pre_overlay"]])
        before, after = (viz.read_video(result[key]) for key in ("pre_overlay", "take"))
        for frame in (before, after):
            np.testing.assert_allclose(frame[5, 22, 40], self.original[5, 22, 40], atol=8)
            np.testing.assert_allclose(frame[5, 20, 64], self.original[5, 20, 64], atol=8)
            np.testing.assert_allclose(frame[5, 32, 72], [230, 30, 20], atol=8)
        np.testing.assert_allclose(before[5, 32, 80], [230, 30, 20], atol=8)
        np.testing.assert_allclose(after[5, 32, 80], self.original[5, 32, 80], atol=8)

    def test_unmatched_or_disjoint_foreground_does_not_claim_a_restore(self):
        result = call("restyle_by_repair", dict(self.args, leave=["missing", "person"]))
        self.assertIn("missing", " ".join(result["warnings"]))
        self.assertNotIn("restored_front", result)
        self.assertNotIn("pre_overlay", result)
        self.assertEqual(sum(c["tool"] == "composite" for c in result["calls"]), 1)
        frame = viz.read_video(result["take"])[12]
        np.testing.assert_allclose(frame[42, 100], self.original[12, 42, 100], atol=8)

    def test_replacement_room_and_early_start_are_not_forced_inside_the_old_outline(self):
        for i, options in enumerate((dict(change="replace"), dict(change="replace", start=5), dict(start=0),
                                     dict(room=True, seed=7), dict(start=3))):
            with self.subTest(options=options):
                args = {**self.args, "id": f"raw{i}", **options}
                result = call("restyle_by_repair", args)
                self.assertNotIn("take", result)
                self.assertEqual(result["take_job"], result["passes"][-1])
                self.assertNotIn("composite", [s["tool"] for s in result["calls"]])
                self.assertEqual(len(result["passes"]), chains.renders_needed("restyle_by_repair", args))
                out = viz.read_video(client.video(result["take_job"]))
                np.testing.assert_allclose(out[12, 20, 64], [230, 30, 20], atol=8)
