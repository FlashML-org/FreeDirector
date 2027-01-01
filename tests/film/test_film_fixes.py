# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Regression cases from the independent review, on small native grids."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from freedirector.harness import call, replay


class Timing(unittest.TestCase):
    def test_whole_shot_rejects_equal_group_counts_with_different_lengths(self):
        args = dict(mode="shot", source="take", prompt="A guest", reference="donor", limbs=[])
        with patch("freedirector.film.actions._canvas", return_value=(448, 256, 39)), \
                patch("freedirector.film.actions.call", side_effect=AssertionError("placement must not start")):
            for start, end, donor in [(17, 26, 1), (1, 9, 34)]:
                with self.subTest(start=start), self.assertRaisesRegex(ValueError, "shot timing"):
                    call("place_reference", dict(args, first=start, end=end, reference_frame=donor))


class ReceiptReplay(unittest.TestCase):
    def test_rebind_even_if_an_old_receipt_is_still_readable(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        file = folder / "run.json"
        file.write_text(json.dumps([
            dict(tool="hold_static", arguments={}, result=dict(receipt="old")),
            dict(tool="check_hold", arguments=dict(receipt="old"), result=dict(met=True))]))
        for made in [dict(receipt="fresh"), dict(met=False)]:
            seen = []

            def run(name, args, dry_run):
                if name == "hold_static":
                    return made
                seen.append(args["receipt"])
                return dict(met=True)

            with patch("freedirector.harness.program.call", side_effect=run):
                result = replay(str(file))
            self.assertEqual(seen, ["fresh"] if made.get("receipt") else [])
            self.assertEqual(result["calls"][1]["replay"], "same" if seen else "error")
            self.assertEqual(json.loads(file.read_text())[1]["arguments"]["receipt"], "old")


class PlateChain(unittest.TestCase):
    def test_audit_union_cut_and_comparison_with_independent_plate_damage(self):
        import numpy as np
        import torch
        from tests.film.test_film_patch import Evidence
        from tests.film.test_film_review import encode
        from freedirector.film.plate import reference, transfer
        from freedirector.harness import client
        from freedirector.harness.verification.containment import effective_region
        from freedirector.harness.rendering.placements import _region, _save

        f = Evidence()
        self.addCleanup(f.doCleanups)
        f.setUp()
        z, mask, info = transfer("root", "right", f.mask)
        carrier = reference("root", z, mask, 6, info)
        free = torch.zeros_like(mask)
        free[3, 0, 0] = True
        _, t = f.write("trial", z, "branch", source=carrier, start=6, mask=_region(free, 22)["mask"],
                       state=dict(file=_save("state", z)))
        t["states"] = torch.load(f.path/carrier/"traj.pt", weights_only=True)["states"]
        path = f.path/"trial"/"traj.pt"
        torch.save(t, path)
        frames = np.full((22, 128, 128), 100, np.uint8)
        original = str(f.path/"root"/"recon.mp4")
        encode(original, frames)
        encode(client.video("trial"), frames)
        args = dict(edited="trial")
        report = call("audit_latents", args)
        self.assertTrue(report["exact"])
        from freedirector import edit
        self.assertTrue(torch.equal(torch.load(edit.audit_latents("trial")["mask"]["latent_file"],
                                               weights_only=True), mask | free))
        self.assertEqual(report["passes"][0]["plate"]["cells"], 18)
        self.assertEqual(report["passes"][0]["writable"]["cells"], 1)
        self.assertTrue(torch.equal(effective_region("trial"), free | mask))
        self.assertFalse(effective_region("trial", step=5).any())
        self.assertEqual(call("check_cuts", dict(args, cuts=[5]))["original"], "root")
        call("compare", dict(args, original=original, mask="chain", video=False))
        t["states"][6]["x"][0, 2, 3, 3] += 2
        t["states"][5]["x"][0, 2, 3, 3] += 2
        torch.save(t, path)
        damaged = call("audit_latents", args)
        self.assertFalse(damaged["exact"])
        steps = damaged["passes"][0]["steps"]
        self.assertEqual(steps["5"]["parent"]["changed_outside"], 1)
        self.assertEqual(steps["6"]["plate"]["changed_outside"], 1)


class Criteria(unittest.TestCase):
    def test_contact_failure_survives_recheck_and_moving_material_has_its_own_test(self):
        from tests.film.test_film_patch import Evidence
        from tests.film.test_film_review import encode
        from freedirector.film.review import review
        from freedirector.harness import client
        from freedirector.harness.rendering.placements import _region, _save
        import torch
        import numpy as np

        a = Evidence()
        self.addCleanup(a.doCleanups)
        a.setUp()
        frames = np.full((22, 128, 128), 100, np.uint8)
        encode(a.path/"root"/"recon.mp4", frames)
        frames[:, 28:96, 28:96] += 10
        encode(client.video("right"), frames)
        a.mask[:] = True
        _, right = a.write("right", a.z+a.mask*2, "branch", source="root", start=2,
                           mask=_region(a.mask, 22)["mask"], state=dict(file=_save("state", a.z)))
        right["states"][:2] = torch.load(a.path/"root"/"traj.pt", weights_only=True)["states"][:2]
        torch.save(right, a.path/"right"/"traj.pt")
        result = review("right", contacts=[[.2, .2, .4, .4]], limbs=[])
        self.assertFalse(result["met"])
        repeat = call("check_pass", dict(edited="right", limbs=[]))
        self.assertFalse(repeat["met"])
        self.assertIn("contact", [issue["kind"] for issue in repeat["issues"]])
        # No change against the immediate parent is needed to preserve a reference.
        original = frames.copy()
        encode(client.video("left"), original)
        targets = [dict(name=k, reference="left", tolerance=1,
                        boxes=[[x+i/1024, .3, x+.1+i/1024, .4] for i in range(22)])
                   for x, k in [(.25, "left"), (.55, "right"), (.8, "sleeve")]]
        review("right", retain=targets, limbs=[])
        frames[6, 36:54, 65:87] += 50
        frames[11, 36:54, 99:120] += 50
        encode(client.video("right"), frames)
        again = call("check_pass", dict(edited="right", limbs=[]))
        issues = {it["kind"]: it["frames"] for it in again["issues"]}
        self.assertEqual(issues["retention"], [[6, 6], [11, 11]])


class Orientation(unittest.TestCase):
    def test_feature_basis_is_independent_of_the_svd_sign(self):
        import torch
        from freedirector.film.features import _extractor
        from tests.film.test_film_actions import SmallPreview

        p = torch.randn(3, 80, 80, generator=torch.Generator().manual_seed(12))
        model = SmallPreview()
        batch = p[None, :, :8, :8]
        measured = _extractor(model)(batch)
        u, s, v = torch.linalg.svd(model.out.weight.flatten(1), full_matrices=False)
        with patch("torch.linalg.svd", return_value=(-u, s, -v)):
            torch.testing.assert_close(measured, _extractor(model)(batch))

class PromisedAudio(unittest.TestCase):
    def test_keep_audio_checks_noise_too(self):
        from tests.film.test_film_patch import Evidence
        from freedirector.film.review import _evidence
        from freedirector.harness.rendering.placements import _region
        from freedirector.film.continuity import check
        from freedirector.harness.registry import ToolError
        import torch
        f = Evidence()
        self.addCleanup(f.doCleanups)
        f.setUp()
        for key in ("eps_audio", "audio", "eps"):
            with self.subTest(key=key):
                rec, t = f.write("trial", f.z, "branch", source="root", start=3,
                                 mask=_region(f.mask, 22)["mask"], keep_audio=True)
                t[key] = t[key]+1
                torch.save(t, f.path/"trial"/"traj.pt")
                with self.assertRaisesRegex(ValueError, "noise or audio"):
                    _evidence(rec, f.mask)
                with self.assertRaisesRegex(ToolError, "noise or soundtrack"):
                    check("trial", "root", 0, 5, [], [])

class Preview(unittest.TestCase):
    def test_moving_residual_and_pose_weights_before_render(self):
        from freedirector import edit
        from freedirector.edit.execution import session
        from tests.film.test_film_patch import Evidence
        f = Evidence()
        self.addCleanup(f.doCleanups)
        f.setUp()
        take = edit.Take(id="root", width=128, height=128, seconds=22/24, shots=(), prompt="A face")
        with session.opened(max_renders=1) as current:
            guides = [dict(job="right", mirror=True), dict(job="left")]
            dry = edit.edit_region(take, "transition", "A pose", 0, box=[0,0,1,1], references=guides, dry_run=True)
            a, b = dry.settings["references"]
            self.assertTrue(a["mirror"])
            self.assertEqual([a["weights"][0], a["weights"][-1], b["weights"][-1]], [1, 0, 1])
            self.assertEqual(dry.settings["cells"], 7*64)
            self.assertEqual(dry.settings["start"], 6)
            dry = edit.edit_region(take, "residual", "The grip", 0, box=[0,0,1,1],
                                  donor="right", base="root", dry_run=True)
            self.assertEqual(dry.settings["references"][0]["groups"], list(range(7)))
            self.assertEqual(current.renders, [])

class LayerRange(unittest.TestCase):
    def test_bias_constrains_steps_and_blocks(self):
        import torch
        from freedirector.worker import bias_options
        from freedirector.inference.edits import region_bias
        from freedirector.harness import call
        rb = dict(phrase="the grip", layers=[17, 19], inside=4., steps=[5], region=dict(box=[.2,.2,.5,.5]))
        call("branch", dict(prompt="Draw the grip", source="take", start=5, mask=rb["region"],
                            start_reason="Keep the pose.", region_bias=[rb]), dry_run=True)
        b = region_bias([0], torch.ones(1, 2, 3, dtype=torch.bool), steps=rb["steps"], **bias_options(rb))
        self.assertEqual([i for i in range(50) if b.applies(5, i)], [17,18,19])
        self.assertFalse(b.applies(4, 17))
        with self.assertRaises(ValueError):
            bias_options(dict(layers=[19,17]))
