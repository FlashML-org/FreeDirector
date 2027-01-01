# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Prepared calls preserve explicit control and pass through the original harness."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from freedirector.harness import ToolError, call, client
from freedirector.video_agent import contract
from freedirector.video_agent.session.handles import Handles


class HandlesTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.saved = Handles(self.folder)
        self.mask = dict(box=[.1, .1, .7, .9])

    def test_branch_reuses_measured_masks_and_rejects_stale_named_files(self):
        self.enterContext(patch.object(client, "OUT", str(self.folder)))
        file = self.folder / "masks" / "saved.pt"
        file.parent.mkdir()
        file.write_bytes(b"first mask")
        spec = dict(latent_file=str(file), feather=0, protect={"box": [0, 0, .3, .7]})
        made = self.saved.describe("make_mask", dict(source="scene"), dict(file_spec=spec))
        ref = made["mask_ref"]
        op = dict(type="renoise", mask=ref, blur_mask=ref)
        args = dict(source="scene", edits=[dict(name="cloth", mask=ref, state_ops=[op])])
        resolved = self.saved.resolve("branch", args)
        self.assertEqual(resolved["edits"][0]["mask"], spec)
        self.assertEqual(resolved["edits"][0]["state_ops"][0], dict(op, mask=spec, blur_mask=spec))
        self.assertEqual(op["mask"], ref)
        self.assertEqual(self.saved.resolve("repair", dict(source="scene", mask=ref))["mask"], spec)
        with self.assertRaisesRegex(ToolError, "measured on"):
            self.saved.resolve("branch", dict(args, source="next"))
        with self.assertRaisesRegex(ToolError, "alone"):
            self.saved.resolve("branch", dict(source="scene", mask=dict(ref, feather=1)))
        prep = self.saved.describe("branch", dict(resolved, dry_run=True), {})["prepared"]
        file.write_bytes(b"second mask")
        for kwargs in [dict(name="branch", args=args), prep]:
            with self.assertRaisesRegex(ToolError, "changed"):
                Handles(self.folder).resolve(**kwargs)
        self.assertNotIn("mask_ref", self.saved.describe("make_mask", dict(source="scene", dry_run=True),
                                                         dict(file_spec=spec)))

    def test_donor_mask_is_bound_to_the_donor_and_only_named_slots_accept_handles(self):
        spec = dict(file="track.pt")
        ref = self.saved.describe("make_mask", dict(source="guide"), dict(file_spec=spec))["mask_ref"]
        op = dict(type="reference", donor="guide", donor_mask=ref)
        args = dict(source="base", state_ops=[op], unrelated=ref)
        self.assertEqual(self.saved.resolve("branch", args),
                         dict(args, state_ops=[dict(op, donor_mask=spec)]))
        with self.assertRaisesRegex(ToolError, "measured on"):
            self.saved.resolve("branch", dict(args, state_ops=[dict(op, donor="other")]))
        for name in ("branch", "repair"):
            schema = contract(name)["parameters"]
            self.assertIn("mask_ref", schema["$defs"])
            self.assertEqual(schema["properties"]["mask"]["anyOf"][1]["$ref"], "#/$defs/mask_ref")

    def track(self, count):
        data = dict(donor="reference", src_frame=0, donor_mask=self.mask, mask=self.mask,
                    path=[dict(dst_frame=i, dx=.001*i, dy=-.003*i) for i in range(count)])
        ops = call("reference_path", data)
        self.assertEqual(self.saved.describe("reference_path", data, ops, full=True), ops)
        return ops, self.saved.describe("reference_path", data, ops)

    def test_roundtrip_through_real_dry_runs_and_restart(self):
        shapes = contract("branch")["parameters"]["properties"]["state_ops"]["anyOf"]
        self.assertEqual([shape["type"] for shape in shapes], ["array", "object"])
        for length in (3, 17, 83):
            with self.subTest(length=length):
                original, info = self.track(length)
                args = dict(source="boat", mask=self.mask, state_ops=info["state_ops"], start=4,
                            start_reason="retain the pose", prompt="A bright red sail.")
                vote = self.saved.resolve("branch", args)
                self.assertEqual(vote["state_ops"], original["state_ops"])
                dry = call("branch", vote, dry_run=True)
                display = self.saved.describe("branch", dict(vote, dry_run=True), dry)
                prepared = display["prepared"]
                after = Handles(self.folder)
                self.assertEqual(after.resolve(**prepared), vote)
                changed = after.resolve("branch", dict(start=5), prepared["reuse"])
                self.assertEqual(changed, dict(vote, start=5))
                self.assertEqual(after.resolve(**prepared), vote)
                self.assertLess(len(json.dumps(prepared)), len(json.dumps(vote)))
                self.assertEqual(display["submit"]["operations"]["count"], length)

    def test_reference_settings_are_applied_to_all_steps_without_changing_the_source(self):
        original, info = self.track(11)
        ref = dict(info["state_ops"], full_state=True, gain=.8)
        revised = self.saved.resolve("branch", {"state_ops": ref})
        self.assertEqual(revised["state_ops"], [dict(x, full_state=True, gain=.8) for x in original["state_ops"]])
        self.assertEqual(self.saved.resolve("branch", {"state_ops": info["state_ops"]}), original)
        raw = dict(source="boat", edits=[dict(name="flag", state_ops=ref, mask=self.mask)])
        local = self.saved.resolve("branch", raw)
        self.assertEqual(local["edits"][0]["state_ops"], revised["state_ops"])
        self.assertEqual(raw["edits"][0]["state_ops"], ref)
        props = contract("branch")["parameters"]["$defs"]["edit"]["properties"]
        self.assertEqual([s["type"] for s in props["state_ops"]["anyOf"]], ["array", "object"])
        with self.assertRaises(ToolError):
            self.saved.resolve("branch", {"state_ops": dict(ref, donor="another")})

    def test_type_session_and_integrity_checks(self):
        key = self.saved.save("branch", "preview", {"source": "sail"})
        with self.assertRaises(ToolError):
            self.saved.resolve("repair", {}, key)
        with self.assertRaises(ToolError):
            self.saved.resolve("branch", {"state_ops": {"ref": key}})
        with self.assertRaises(ToolError):
            Handles(self.folder / "another").read(key)
        with self.assertRaises(ToolError):
            self.saved.read("../elsewhere")
        (self.folder / "handles" / f"{key}.json").write_text("{}")
        with self.assertRaises(ToolError):
            self.saved.resolve("branch", {}, key)
        failed = dict(error="invalid geometry")
        self.assertEqual(self.saved.describe("branch", dict(dry_run=True), failed), failed)

    def test_conflicting_regions_can_be_previewed_on_successive_parents(self):
        parts = [dict(name="panels", kind="redraw", box=[.1, .2, .5, .8]),
                 dict(name="trim", kind="redraw", box=[.4, .6, .9, .95], protect=self.mask)]
        request = dict(mode="compose", source="base", first=3, end=18, entry=3, id="together",
                       prompt="Painted panels with white trim.", regions=parts, protect=self.mask,
                       supersede="b"*64)
        failure = dict(error="overlapping regions")
        reply = self.saved.describe("edit_region", request, failure)
        self.assertEqual(reply["error"], failure["error"])
        self.assertEqual(set(reply["part_previews"]), {"panels", "trim"})
        for part in parts:
            hint = dict(reply["part_previews"][part["name"]])
            self.assertTrue(hint.pop("dry_run"))
            saved = self.saved.resolve(**hint)
            self.assertEqual(saved["regions"], [part])
            self.assertEqual(saved["protect"], self.mask)
            self.assertTrue({"id", "supersede"}.isdisjoint(saved))
            hint["args"] = {"source": "newparent"}
            self.assertEqual(self.saved.resolve(**hint)["source"], "newparent")
        self.assertNotIn("part_previews", self.saved.describe("edit_region", request, dict(failure, job="made")))

    def test_group_previews_keep_order_bounds_protection_and_original_plan(self):
        parts = [dict(name=name, kind="redraw", first=first, end=end, protect=self.mask)
                 for name, first, end in (("A", 3, 9), ("B", 5, 10), ("C", 5, 18), ("D", 7, 13), ("E", 9, 14))]
        del parts[-1]["end"]
        request = dict(mode="compose", source="base", first=1, end=20, entry=4, prompt="shot",
                       id="whole", supersede="a"*64, regions=parts)
        # The middle layer must follow both A and C. E must follow the middle layer.
        pairs = [dict(earlier=a, later=b) for a, b in [("B", "E"), ("A", "B"), ("A", "D"), ("C", "D")]]
        result = self.saved.describe("edit_region", request, dict(error="overlap", conflicts=pairs))
        groups = result["group_previews"]
        self.assertEqual([g["regions"] for g in groups], [["A", "C"], ["B", "D"], ["E"]])
        for group, window in zip(groups, [(3, 18), (5, 13), (9, 20)], strict=True):
            hint = dict(group["preview"])
            self.assertTrue(hint.pop("dry_run"))
            hint["args"]["source"] = "kept"
            saved = self.saved.resolve(**hint)
            self.assertEqual((saved["first"], saved["end"]), window)
            self.assertEqual(saved["regions"], [p for p in parts if p["name"] in group["regions"]])
            self.assertEqual((saved["source"], saved["entry"]), ("kept", 4))
            self.assertTrue({"id", "supersede"}.isdisjoint(saved))
            preview = self.saved.scope(dict(saved, dry_run=True), {"prepared": hint}, hint["reuse"])
            self.assertEqual(preview["write_scope"]["planned_count"], 5)
            self.assertEqual(preview["write_scope"]["plan"], result["plan"])

    def test_recovery_subsets_pin_protection_before_a_parent_change(self):
        self.enterContext(patch.object(client, "OUT", str(self.folder)))
        path = self.folder / "masks" / "guard.pt"
        path.parent.mkdir()
        path.write_bytes(b"first mask")
        args = dict(mode="compose", source="base", protect=dict(latent_file=str(path)),
                    regions=[dict(name=n, kind="redraw") for n in ("a", "b", "c")])
        failure = dict(error="overlap", conflicts=[dict(earlier="a", later="b")])
        reply = self.saved.describe("edit_region", args, failure)
        group = reply["group_previews"][0]["preview"]
        part = reply["part_previews"]["a"]
        path.write_bytes(b"second mask")
        for choice in (part, group):
            with self.assertRaisesRegex(ToolError, "changed"):
                self.saved.resolve("edit_region", dict(source="next"), choice["reuse"])

    def test_revise_regions_preserves_unmentioned_inputs_and_rejects_silent_drops(self):
        a = dict(name="banner", kind="guide", guides=[dict(job="donor", weight=.35)], protect=self.mask)
        b = dict(name="pole", kind="redraw", box=[.2, .1, .3, .9], anchors=[dict(frame=12, box=[.3, .1, .4, .9])])
        req = dict(source="src", mode="compose", first=0, end=14, prompt="Carrying a flag", regions=[a, b])
        failed = self.saved.describe("edit_region", req, dict(error="anchors"))
        key = failed["plan"]
        self.assertIn("region_changes", failed["revise"])
        retry = dict(region_changes={"pole": {"anchors": [dict(b["anchors"][0], frame=13)]}}, dry_run=True)
        got = self.saved.resolve("edit_region", retry, key)
        self.assertEqual(got, dict(req, regions=[a, dict(b, **retry["region_changes"]["pole"])], dry_run=True))
        self.assertEqual(self.saved.read(key)["value"], req)
        self.assertNotIn("regions", retry)
        for invalid in ({}, {"region_changes": {}}, {"region_changes": None},
                        {"region_changes": {"other": {"box": b["box"]}}},
                        {"region_changes": {"pole": {"name": "banner"}}},
                        {"region_changes": {"pole": []}}, dict(retry, regions=[b]), dict(retry, mode="fix")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ToolError, "region_changes"):
                self.saved.resolve("edit_region", invalid, key)
        with self.assertRaises(ToolError):
            self.saved.resolve("edit_region", retry)
        with self.assertRaises(ToolError):
            self.saved.resolve("branch", retry, key)

    def test_no_group_suggestion_from_invalid_conflicts_or_unwritable_parts(self):
        parts = [dict(name=n, kind="redraw") for n in ["a", "b", "c"]]
        args = dict(mode="compose", source="base", regions=parts)
        bad = [None, {}, [0], [{}], [dict(earlier=v, later="b") for v in ("a", [])],
               [dict(earlier=v, later="b") for v in ("b", "c")], [dict(earlier="d", later="b")]]
        for conflicts in bad:
            reply = self.saved.describe("edit_region", args, dict(error="failed", conflicts=conflicts))
            self.assertNotIn("group_previews", reply)
        for kind in ("plate", "median"):
            parts[1]["kind"] = kind
            failure = dict(error="failed", conflicts=[dict(earlier="a", later="b")])
            self.assertNotIn("group_previews", self.saved.describe("edit_region", args, failure))

    def test_finish_edit_outputs_under_finish_dir_are_fingerprinted_on_layer_handles(self):
        """Reviewer B F1: finish_edit writes to runs/harness/finish/*.mp4; layer handles must SHA-256 pin it."""
        self.enterContext(patch.object(client, "OUT", str(self.folder)))
        finish_dir = self.folder / "finish"
        finish_dir.mkdir(parents=True, exist_ok=True)
        pre_overlay = finish_dir / "genjob01_12345678.mp4"
        pre_overlay.write_bytes(b"pre-overlay-v1")
        key = self.saved.save("export_video", "layer", dict(
            edited="src1", layer_video=str(pre_overlay), start=0, frames=16))
        rec = self.saved.read(key)
        self.assertIn(str(pre_overlay), rec.get("layer_sha256", {}))
        # Mutating the finish_edit output on disk MUST fail closed on read/resolve!
        pre_overlay.write_bytes(b"tampered-v2")
        with self.assertRaisesRegex(ToolError, "changed"):
            self.saved.read(key)
