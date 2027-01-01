"""Public operation boundaries, including the only supported input for recorded names."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from freedirector import edit
from freedirector.harness import TOOLS, ToolError, call, replay, specs
from freedirector.video_agent import catalog
from freedirector.video_agent.recipes import CARDS, Planner, bind

OLD = ("film_edit", "film_patch", "film_check", "film_export", "film_continuity", "film_audit",
       "animation_hold", "animation_check", "expression_entry", "expression_mask", "film_path")
BOX = [.2, .2, .8, .8]
BASE = dict(source="pending", first=0, end=22, box=BOX, prompt="A curved stripe.")


class PublicOperations(unittest.TestCase):
    def test_one_registry_without_legacy_aliases(self):
        names = [n for group in catalog.GROUPS.values() for n in group]
        self.assertCountEqual(names, list(TOOLS))
        for name in OLD:
            with self.subTest(name=name):
                self.assertFalse(hasattr(edit, name))
                with self.assertRaisesRegex(ToolError, "unknown tool"):
                    call(name, {}, dry_run=True)
        for fmt in ("plain", "openai", "mcp", "anthropic"):
            surface = json.dumps(specs(fmt))
            for name in (*OLD, "tip_and_settle", "regain_balance", "film_protect"):
                self.assertNotIn(name, surface)
        self.assertIn("reference_path", TOOLS)
        for name in ("place_reference", "edit_region", "check_pass", "check_continuity",
                     "audit_latents", "export_video", "hold_static", "check_hold"):
            self.assertIn(name, TOOLS)
            self.assertTrue(callable(getattr(edit, name)))
        self.assertFalse({"tip_and_settle", "regain_balance"} & {c.key for c in CARDS})
        for card in CARDS:
            for name in (*OLD, "film_protect", "tip_and_settle", "regain_balance"):
                self.assertNotIn(name, str(card))
            if card.tool:
                self.assertIn(card.tool, TOOLS)
                schema = TOOLS[card.tool].parameters["properties"]
                self.assertLessEqual(card.defaults.keys(), schema.keys(), card.key)
                if "mode" in card.defaults:
                    self.assertIn(card.defaults["mode"], schema["mode"]["enum"])

    def test_no_scene_modes_or_silent_parameter_fallbacks(self):
        for mode in ("tip", "enlarge", "recover", "reaction"):
            with self.subTest(mode=mode), self.assertRaises(ToolError):
                call("place_reference", dict(BASE, mode=mode), dry_run=True)
        for extra in (dict(land=8), dict(shoulder=.1), dict(warp=dict(lift=.1, radius=.4))):
            with self.assertRaises(ToolError):
                call("place_reference", dict(BASE, mode="carry", **extra), dry_run=True)
        for extra in ({}, dict(warp={}), dict(warp={"lift": .2}), dict(warp=dict(radius=.3, lift=0, ramp=0))):
            with self.assertRaises(ToolError):
                call("place_reference", dict(BASE, mode="warp", **extra), dry_run=True)
        for extra in (dict(mode="portrait"), dict(mode="gesture"), dict(mode="fix", mouth=dict(box=BOX)),
                      dict(mode="transfer", donor="take", attenuation=.8)):
            with self.assertRaises(ToolError):
                call("edit_region", dict(BASE, **extra), dry_run=True)
        with self.assertRaisesRegex(ToolError, "mouth"):
            call("edit_region", dict(source="pending", mode="compose", first=0, prompt="A stripe.",
                                     regions=[dict(name="stripe", kind="guide", box=BOX, mouth=dict(box=BOX))]),
                 dry_run=True)
        warp = dict(lift=-.11, radius=.5)
        preview = call("place_reference", dict(BASE, mode="warp", warp=warp), dry_run=True)
        self.assertEqual(preview["warp"], warp)
        self.assertNotIn("scale", preview)

    def test_mouth_recipe_selects_optional_reference_without_mutating_defaults(self):
        for cue in ("smile", "smiling", "微笑"):
            self.assertEqual([c.key for c in CARDS if cue in c.cues.split("|")], ["mouth_reaction"])
        card = Planner({"place_reference"}).cards["mouth_reaction"]
        with tempfile.TemporaryDirectory() as d:
            for extra, mix in (({}, 0), (dict(reference="other", reference_frame=8, reference_box=BOX), .55), ({}, 0)):
                args = bind.expand(card, dict(BASE, **extra), Path(d))
                self.assertEqual(args["mode"], "warp")
                self.assertEqual(args["warp"], dict(lift=.24, radius=.37, ramp=3, mix=mix,
                                                    donor_follow=.4, source_scale_x=.93))
                self.assertEqual(call(card.tool, args, dry_run=True)["warp"], args["warp"])
            self.assertNotIn("mix", card.defaults["warp"])

    def test_unresolved_preview_checks_anchor_timing_before_source_exists(self):
        for tool, extra in (("place_reference", dict(mode="warp", warp=dict(lift=-.1, radius=.3))),
                            ("edit_region", dict(mode="fix"))):
            args = dict(BASE, **extra)
            last = dict(frame=21, box=BOX)
            with self.assertRaisesRegex(ToolError, "box already sets frame"):
                call(tool, dict(args, anchors=[dict(frame=0, box=BOX), last]), dry_run=True)
            self.assertFalse(call(tool, dict(args, anchors=[last]), dry_run=True)["resolved"])

    def test_hold_reports_must_belong_to_the_recorded_receipt(self):
        from freedirector.harness import client, jobs
        with tempfile.TemporaryDirectory() as d, patch.object(client, "OUT", str(Path(d).resolve())):
            trace = Path(d) / "trace.json"
            receipt = "a" * 64
            output = Path(client.OUT)
            for name in ("hold_static", "check_hold", "animation_hold", "animation_check"):
                for path, allowed in ((output / "animation" / receipt / "frames.json", True),
                                      (output / "animation" / ("b" * 64) / "frames.json", False),
                                      (output / "film" / "frames.json", False)):
                    trace.write_text(json.dumps([dict(tool=name, result=dict(report=str(path), receipt=receipt))]))
                    self.assertEqual(jobs.film_report(str(path), str(trace)), allowed)
                trace.write_text(json.dumps([dict(tool=name, result=dict(report=str(path)))]))
                self.assertFalse(jobs.film_report(str(path), str(trace)))

    def test_recorded_names_only_on_replay_and_no_implicit_permission(self):
        args = dict(edited="take", layers=[dict(kind="background", first=0, end=10, box=BOX)], authorized=False)
        with self.assertRaisesRegex(ToolError, "explicit permission"):
            call("hold_static", args, dry_run=True)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "history.json"
            before = json.dumps([dict(tool="animation_hold", args=args),
                                 dict(tool="film_edit", args=dict(BASE, mode="carry", scale=.8)),
                                 dict(tool="film_edit", args=dict(BASE, mode="tip")),
                                 dict(tool="film_patch", args=dict(BASE, mode="portrait", donor="other",
                                                                  mouth=dict(box=BOX)))])
            p.write_text(before)
            calls = replay(str(p), dry_run=True)["calls"]
            self.assertIn("explicit permission", calls[0]["error"])
            self.assertEqual(calls[1]["tool"], "place_reference")
            self.assertEqual(calls[1]["replay"], "would run")
            self.assertEqual(calls[2]["replay"], "error")
            self.assertEqual(calls[3]["tool"], "edit_region")
            self.assertEqual(calls[3]["replay"], "would run")
            self.assertEqual(p.read_text(), before)
