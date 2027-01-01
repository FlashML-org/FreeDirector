# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""CPU checks for timed, protected colour guides and ordinary branch reuse."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from freedirector.harness import TOOLS, ToolError, call, client
from freedirector.inference.sampler import canvas
from freedirector.video_agent import Toolbox
from freedirector.video_agent.recipes import layout, takes
from freedirector.worker import Masks


class AppearanceRoutes(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(client, "JOBS", str(self.root)))
        (self.root / "parent").mkdir()
        record = dict(canvas=[320, 192, 73], job=dict(kind="generate", id="parent", prompt="A red coat."))
        (self.root / "parent/record.json").write_text(json.dumps(record))
        (self.root / "spans").mkdir()
        plan = dict(target="A travelling blue light.", timeline=[dict(first=2, end=32), dict(first=32, end=73)])
        (self.root / "spans/parent.json").write_text(json.dumps(plan))
        session = SimpleNamespace(dir=self.root, a=SimpleNamespace(dry_run_only=True), run_tool=self.preview)
        self.box = Toolbox(session, [TOOLS["branch"].spec("openai")], native=True)
        self.guide = dict(source="parent", shot=1, id="light", box=[.1, .2, .3, .45], rgb=[0, .4, 1],
                          path=[[2, 0, 0], [17, .3, .1], [29, .6, .15]], phrase="blue light")

    def preview(self, name, args):
        self.assertTrue(args.pop("dry_run"))
        return call(name, args, dry_run=True)

    def test_timed_core_excludes_foreground_and_reuses_the_preview(self):
        result = self.box.recipe("branch", "traveling_effect", dict(self.guide, protect=[.4, 0, .6, 1]))
        args, scope = self.box.handles.resolve(**result["prepared"]), result["layout"]
        self.assertEqual((scope["first"], scope["end"], args["time"]), (5, 30, [5/24, 30/24]))
        self.assertEqual((args["id"], scope["visible_groups"]), ("light", 6))
        self.assertEqual(args["mask"]["minus"][0]["shift_path"][1], [17/24, .1, .3])
        self.assertTrue(args["keep_audio"])
        job = result["submit"]
        op, = job["state_ops"]
        self.assertEqual((op["type"], op["seed"], op["fill_rgb"]), ("renoise", "take", self.guide["rgb"]))
        self.assertEqual(job["mask"], dict(op["mask"], feather=0))
        self.assertEqual(job["region_bias"][0]["region"], op["mask"])
        cells = Masks("cpu").lat_mask(op["mask"], "parent", None, canvas(320, 192, 73))
        self.assertFalse(cells[:, :, 8:12].any())
        self.assertEqual(cells.any(dim=(1, 2)).nonzero().flatten().tolist(), [2, 3, 4, 6, 7, 8])
        parts = [dict(name="core", reuse=result["prepared"]["reuse"]),
                 dict(name="foreground", start=3, shot=1, mask=dict(box=[.4, 0, .6, 1], feather=0))]
        joint = self.box.recipe("branch", "staggered_edits", dict(source="parent", edits=parts))
        self.assertNotIn("shared_cells", joint)
        core = self.box.handles.resolve(**joint["prepared"])["edits"][0]
        self.assertEqual(core.pop("name"), "core")
        self.assertEqual(core, {k: args[k] for k in ("start", "time", "mask", "state_ops", "region_bias")})

    def test_guard_belongs_to_the_parent_and_covers_the_shot(self):
        guard = dict(box=[.4, 0, .6, 1], shift_path=[[0, 0, 0], [1, 0, -.2]])
        data = dict(source="parent", first=2, end=32, mask=dict(guard, feather=0))
        for change in ({}, dict(source="other"), dict(first=12), dict(end=27)):
            ref = self.box.handles.save("make_mask", "guard", dict(data, **change))
            values = dict(self.guide, protect=dict(ref=ref))
            if change:
                with self.assertRaises(ToolError):
                    layout.effect(self.root, values)
            else:
                args, _ = layout.effect(self.root, values)
                self.assertEqual(args["mask"]["minus"][1], guard)
                self.assertEqual(layout.effect(self.root, dict(self.guide, guard=ref))[0], args)
                with self.assertRaisesRegex(ToolError, "distinct visible"):
                    layout.effect(self.root, dict(values, path=[[2, 0, 0], [29, 0, 0]]))

    def test_native_points_cannot_fall_back_to_a_different_instance(self):
        values = dict(source="parent", query="coat", before="red coat", phrase="green coat", protect=["hand"],
                      time=[0, 2], shots=[[0, 1], [1, 2]], at=[[.3, .6, .5], [.4, .6, 1.2]])
        edit, = takes.appearance(values)["edits"]
        for key in ("protect", "shots", "at"):
            self.assertEqual(edit[key], values[key])
        for change in (dict(at=values["at"][:1]), dict(at=[[.3, .6, 2]]), dict(at=[values["at"][0], [.4, .6, 1]]),
                       dict(group=True), dict(which="left")):
            with self.subTest(change=change), self.assertRaises(ToolError):
                takes.appearance(dict(values, **change))

    def test_no_travel_bad_paths_and_mixed_modes_fail_before_dispatch(self):
        for bad in (dict(path=[]), dict(path=[[2, 0, 0], [32, .3, 0]]), dict(path=[[4, .1, 0], [2, 0, 0]]),
                    dict(path=[[2, 0, 0], [3, .3, 0]]), dict(protect=[0, 0, 1, 1]), dict(time=[0, 1]),
                    dict(rgb=[0, -1, 1]), dict(state_ops=[]), dict(shot=1, end=33)):
            with self.subTest(bad=bad), self.assertRaises(ToolError):
                layout.effect(self.root, dict(self.guide, **bad))
        mask = dict(box=self.guide["box"], shift_path=[[0, 0, 0], [1, .1, .3]])
        raw = dict(source="parent", mask=mask, time=[0, 1], keep_audio=False, start=3, start_reason="Detail",
                   state_ops=[dict(type="renoise", mask=mask, seed=8)])
        preview = self.box.recipe("branch", "traveling_effect", raw)
        self.assertEqual(self.box.handles.resolve(**preview["prepared"]), raw)
