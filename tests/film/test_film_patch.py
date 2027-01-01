# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Exercise actual stored steps, masks and official tool schemas without a checkpoint."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from freedirector import edit
from freedirector.edit.execution import session
from freedirector.film.guides import _groups
from freedirector.film.patch import _aligned, select
from freedirector.film.plate import matching_groups, median_plate, reference, transfer, verified_reference
from freedirector.film.review import _evidence
from freedirector.harness import call, client
from freedirector.harness.rendering.placements import _region
from freedirector.inference.sampler import noised, schedules


class Recorded(unittest.TestCase):
    def test_prompt_redraw_with_reference_points_to_supported_transfer(self):
        from freedirector.harness.rendering import cinema
        from freedirector.harness import ToolError
        region = dict(box=[.2, .1, .7, .9])
        refs = [dict(job="donor", **region)]
        with self.assertRaisesRegex(ToolError, "references.*transfer.*compose.*guides"):
            cinema.check_patch("replace", references=refs, **region)
        cinema.check_patch("transfer", references=refs, attenuate=region, **region)
        cinema.check_patch("replace", **region)

    def test_split_interval_error_shows_real_edges_and_parent_scope(self):
        groups = [range(2), range(2, 6), range(6, 9), range(9, 13)]
        with self.assertRaisesRegex(ValueError, r"whole group.*\[2,6\).*entire interval.*boundary=patch"):
            select(groups, 3, 5, "parent")
        with self.assertRaisesRegex(ValueError, r"\[2,6\), \[9,13\).*boundary=parent edits only \[6,9\)"):
            select(groups, 4, 11, "exact")
        self.assertEqual(select(groups, 4, 11, "parent"), [2])
        self.assertEqual(select(groups, 4, 11, "patch"), [1, 2, 3])


    def test_median_even_support_exclusion_phase_and_no_wrap(self):
        video = torch.arange(7.).view(1, 7, 1, 1).expand(1, 7, 2, 5)
        target = torch.zeros_like(video[0], dtype=torch.bool)
        target[1] = True
        hidden = target.clone()
        hidden[2, 0, 1] = True
        result, held, stats = median_plate(video, target, hidden, {1: [(0, 0, 0), (2, 1, 0), (3, 1, 0)]})
        self.assertEqual(float(result[0, 1, 0, 0]), 3.)
        self.assertEqual(float(result[0, 1, 1, 0]), 2.5)
        self.assertFalse(held[1, :, -1].any())
        self.assertEqual(stats, dict(strip=0, observed=8, unknown=2))
        _, valid = _aligned(video[:, 1], [0, 0, 1, 1], [.5, 0, 1, 1], (2, 5))
        self.assertFalse(valid[:, 0].any())


    def test_api_and_modes(self):
        for level in edit.LEVELS:
            self.assertTrue({"edit_region", "hold_static", "check_hold", "check_continuity"} <= edit.api(level).keys())
        with self.assertRaisesRegex(ValueError, "attenuate"):
            call("edit_region", dict(source="p", first=0, prompt="A smile", box=[0, 0, 1, 1],
                                   mode="transfer", donor="d", attenuation=.9), dry_run=True)
        take = edit.Take(id="parent", width=128, height=128, seconds=22/24, shots=(), prompt="A face")
        with session.opened(max_renders=2) as current:
            dry = edit.edit_region(take, "fix", "A hand", 0, box=[0, 0, 1, 1], dry_run=True)
            self.assertEqual(current.renders, [])
            def rendered(name, args, dry_run=False):
                self.assertEqual(name, "edit_region")
                self.assertEqual(args["source"], "parent")
                job = args["variant"]
                return dict(job=job, calls=[dict(tool="repair", job=job)], settings={}, met=False, issues=[],
                            retry=dict(variant="tight"), next_step="Use the smaller box.")
            with patch("freedirector.edit.call", side_effect=rendered):
                run = dry.render()
                self.assertEqual(run.retry().id, "tight")
                self.assertEqual(current.renders, ["normal", "tight"])


class Evidence(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for key in ("JOBS", "OUT"):
            self.enterContext(patch.object(client, key, str(self.path)))
        self.z = torch.zeros(2, 7, 8, 8)
        self.eps = torch.randn(self.z.shape, generator=torch.Generator().manual_seed(33))
        self.mask = torch.zeros_like(self.z[0], dtype=torch.bool)
        self.mask[2:4, 3:6, 2:5] = True
        self.sig = schedules(8, "cpu")[0].sigmas.tolist()
        self.write("root", self.z, "import")
        self.write("left", self.z+1, "branch", source="root", start=2)
        self.write("right", self.z+self.mask*2, "branch", source="root", start=2)

    def write(self, name, z, kind, **options):
        d = self.path/name
        d.mkdir(exist_ok=True)
        states = [dict(step=i, x=noised(z, self.eps, s).half(), sigma=s, x0=z.half())
                  for i, s in enumerate(self.sig[:8]) if kind != "repair" or i >= options["start"]]
        t = dict(video=z, states=states, eps=self.eps, audio=torch.zeros(1), eps_audio=torch.zeros(1),
                 steps=8, geometry=(128, 128, 22))
        torch.save(t, d/"traj.pt")
        r = dict(job=dict(id=name, kind=kind, **options), canvas=list(t["geometry"]), grid_steps=8)
        (d/"record.json").write_text(json.dumps(r))
        return r, t

    def test_merge_requires_authorized_priority(self):
        with self.assertRaisesRegex(ValueError, "shared cells"):
            transfer("left", "right", self.mask, "root")
        with self.assertRaisesRegex(ValueError, "outside"):
            transfer("left", "right", ~self.mask, "root")
        z, mask, info = transfer("left", "right", self.mask, "root", self.mask)
        self.assertEqual(info["shared"], 18)
        self.assertTrue((z[:, mask] == 2).all() and (z[:, ~mask] == 1).all())

    def test_correct_clock_and_phase_required(self):
        def imported(job):
            return (dict(path=__file__, id=job, start_s=0 if job == "left" else 1/48), 22)
        with patch("freedirector.film.plate.native", side_effect=imported):
            with self.assertRaisesRegex(ValueError, "subframe"):
                matching_groups("left", "right", [1])

    def test_exact_transfer_rejects_a_different_native_rectangle_on_the_same_canvas(self):
        def owner(job):
            return dict(job=dict(id=job, path=__file__, pad=True), source_box=[0, 4, 128, 124],
                        canvas=[128, 128, 22])
        a, b = owner("left"), owner("right")
        with patch("freedirector.film.plate._import_record", side_effect=lambda job: a if job == "left" else b):
            self.assertEqual(matching_groups("left", "right", [1]), [1])
            b["source_box"] = [0, 2, 128, 126]
            with self.assertRaisesRegex(ValueError, "padding"):
                matching_groups("left", "right", [1])
            del b["source_box"]
            with self.assertRaisesRegex(ValueError, "source box"):
                matching_groups("left", "right", [1])
            b["job"]["pad"] = False
            with self.assertRaisesRegex(ValueError, "padding"):
                matching_groups("left", "right", [1])

    def test_repair_checks_every_entry_cell_and_held_at_later_steps(self):
        r, t = self.write("repair", self.z+1, "repair", source="left", start=3, mask=_region(self.mask, 22)["mask"])
        # Change the stored parent state without changing its clean signal or noise.
        f = self.path/"left"/"traj.pt"
        old = torch.load(f, weights_only=True)
        old["states"][3]["x"] += 2
        torch.save(old, f)
        self.assertFalse(any(_evidence(r, self.mask)[1]))
        t["states"][0]["x"][1, 2, 3, 3] += 1
        t["states"][2]["x"][1, 4, 0, 0] += 1
        torch.save(t, self.path/"repair"/"traj.pt")
        errors = _evidence(r, None)[1]
        self.assertEqual(errors[2], [dict(step=3, cells=1)])
        self.assertEqual(errors[4], [dict(step=5, cells=1)])

    def test_plate_mismatch_at_one_intermediate_step_and_tampering(self):
        z, held, plan = transfer("root", "right", self.mask)
        name = reference("root", z, held, 6, plan)
        self.assertTrue(torch.equal(held, verified_reference(name)))
        r, t = self.write("result", z, "branch", source=name, start=6)
        f = self.path/"result"/"traj.pt"
        inp = torch.load(self.path/name/"traj.pt", weights_only=True)
        t["states"] = inp["states"]
        torch.save(t, f)
        free = torch.zeros_like(held)
        self.assertFalse(any(_evidence(r, free)[1]))
        t["states"][7]["x"][1, 2, 3, 3] += 1
        torch.save(t, f)
        self.assertEqual(_evidence(r, free)[1][2], [dict(step=7, cells=1)])
        with (self.path/name/"traj.pt").open("ab") as handle:
            handle.write(b"x")
        with self.assertRaisesRegex(ValueError, "changed"):
            verified_reference(name)

    def test_guides_attenuate_selected_cells_and_map_predictive_frames(self):
        from freedirector.film.patch import _guide
        boxes = {t: [0, 0, 1, 1] for t in range(7)}
        details = {}
        guide = _guide("transfer", "root", [dict(job="left")], None, _groups(22), list(boxes),
                       ~self.mask, boxes, 1., ~self.mask, details, attenuation=.9)
        self.assertEqual(details["references"][0]["groups"], [0, 1, 2, 3, 4, 0, 1])
        self.assertTrue((guide[:, self.mask] == 0).all())
        torch.testing.assert_close(guide[:, ~self.mask], torch.full_like(guide[:, ~self.mask], .1))
        triple = [dict(job=name) for name in ("left", "root", "root")]
        guide = _guide("transfer", "root", triple, None, _groups(22), list(boxes),
                       ~self.mask, boxes, 1., self.mask, details)
        self.assertEqual([r["weight"] for r in details["references"]], [.6, .2, .2])
        torch.testing.assert_close(guide[:, ~self.mask], torch.full_like(guide[:, ~self.mask], .6))
        with self.assertRaisesRegex(ValueError, "phase"):
            _guide("texture", "root", [dict(job="left", frames=[1])], None, _groups(22),
                   [0], self.mask, boxes, 1., None, {})

    def test_transfer_check_uses_the_first_mapped_donor_frame(self):
        args = dict(source="root", mode="transfer", first=1, end=5, box=[0, 0, 1, 1],
                    attenuate=dict(box=[.25, .5, .75, .75]), prompt="A speaking face.")
        for mapping, frame in [({"window": [17, 22]}, 18), ({"frames": [20]}, 20), ({}, 1)]:
            with self.subTest(mapping=mapping), patch("freedirector.harness.rendering.cinema._preview_plan") as preview:
                call("edit_region", dict(args, references=[dict(job="left", **mapping)]), dry_run=True)
                self.assertEqual(preview.call_args.args[2]["reference_frame"], frame)

    def test_separate_preencode_and_file_failures_on_the_protected_interval(self):
        import numpy as np
        from tests.film.test_film_review import encode
        frames = np.full((22, 128, 128), 100, np.uint8)
        raw = np.repeat(frames[..., None], 3, -1)
        rgb = [str(self.path / f"{name}.npy") for name in ("original", "after")]
        np.save(rgb[0], raw)
        raw[3, 0, 1, 2] += 1
        np.save(rgb[1], raw)
        encode(self.path / "root" / "recon.mp4", frames)
        frames[[4, 17]] += 20
        encode(client.video("right"), frames)
        from freedirector.harness.rendering.placements import _save
        self.write("right", self.z + self.mask*2, "branch", source="root", start=2,
                   mask=_region(self.mask, 22)["mask"], state=dict(file=_save("state", self.z)))
        # The child must share the exact held prefix with its parent.
        self_path = self.path / "right" / "traj.pt"
        right = torch.load(self_path, weights_only=True)
        right["states"][:2] = torch.load(self.path / "root" / "traj.pt", weights_only=True)["states"][:2]
        torch.save(right, self_path)
        result = edit.check_continuity("right", "root", 5, rgb=rgb)
        self.assertEqual({i["kind"]: i["frames"] for i in result["issues"]}, {"rgb": [[3, 3]], "file": [[4, 4]]})
        self.assertEqual(result["supplemental"], ["rgb"])
        self.assertTrue(result["rgb_checked"])
        self.assertFalse(result["display_and_audio_checked"])
        self.assertTrue(edit.check_continuity("right", "root", 3, rgb=rgb)["met"])

    def test_edit_region_preview_bounds_against_actual_job_and_preserves_unresolved_when_missing(self):
        from freedirector.harness import ToolError

        base = dict(source="root", mode="fix", prompt="A bright dock.", box=[0, 0, .5, .5])
        with patch("freedirector.film.patch.plan") as planning:
            for overrun in (dict(first=0, end=23), dict(first=22), dict(first=25, end=30)):
                with self.subTest(overrun=overrun):
                    with self.assertRaisesRegex(ToolError, "exceeds working canvas length 22"):
                        call("edit_region", dict(base, **overrun), dry_run=True)
            compose = dict(source="root", mode="compose", prompt="A bright dock.", first=0, end=22,
                           regions=[dict(name="dock", kind="redraw", box=[0, 0, .5, .5], first=0, end=23)])
            with self.assertRaisesRegex(ToolError, "dock: .*exceeds working canvas length 22"):
                call("edit_region", compose, dry_run=True)
            planning.assert_not_called()

        # Endpoint equal to working canvas length (22) and omitted end remain valid.
        for legal in (dict(first=0, end=22), dict(first=0)):
            with self.subTest(legal=legal):
                res = call("edit_region", dict(base, **legal), dry_run=True)
                self.assertTrue(res["resolved"])

        # Missing job record without any authoritative length preserves explicitly unresolved preview.
        unresolved = call("edit_region", dict(base, source="absent_job", first=0, end=50), dry_run=True)
        self.assertFalse(unresolved["resolved"])
        self.assertEqual((unresolved["source"], unresolved["first"], unresolved["end"]), ("absent_job", 0, 50))
