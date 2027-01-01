# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Exercise a measured colour draft and a branch from the native source with a stand-in worker."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from freedirector import agent
from freedirector.harness import TOOLS, ToolError, call, client, registry
from freedirector.video_agent import Take, recipes
from tests.composition.test_layertools import CV2, Jobs, flat, latent_frames_with_cells


@unittest.skipUnless(CV2, "needs OpenCV")
class Reference(Jobs, unittest.TestCase):
    def setUp(self):
        super().setUp()
        frames = flat()
        frames[30:34, :32, 64:96] = 255
        self.job("take", frames, prompt="A white dog runs down the hill.")
        self.calls = []
        self.session = agent.Session(SimpleNamespace(session=client.job_dir("take"), take="take", docs=agent.DOCS,
                                      prompt_file="", look_prompt_file="", dry_run_only=False, max_renders=0))
        self.session.run_tool = self.dispatch
        self.box = Take(self.session, agent.fn, agent.harness_tools())
        self.paint = self.box.invoke("draft_tint", dict(source="take", query="dog", rgb=[.8, .3, .2], select="all"))
        self.args = dict(paint_ref=self.paint["paint_ref"], before="white dog", phrase="brown dog")

    def dispatch(self, name, args):
        args = dict(args)
        dry = args.pop("dry_run", False)
        self.calls.append((name, args, dry))
        self.assertFalse(registry.misfit(name, args, TOOLS[name].parameters))
        if name == "draft_tint" or name == "import_video" and dry:
            return call(name, args, dry_run=dry)
        if name == "import_video":
            return dict(job="registered", status="done")
        if name == "branch":
            return dict(dry_run=True, would="submit", job="demo") if dry else dict(job="result", status="done")
        raise AssertionError(name)

    def test_paint_on_original_noise_and_preview_replay(self):
        self.assertEqual(latent_frames_with_cells(self.paint["painted_region"]), [9])
        preview = self.box.recipe("branch", "tint_reference", self.args)
        self.assertNotIn("prepared", preview)
        self.assertIn("run_call", preview["preview_note"])
        self.assertEqual(preview["reference_would"], "submit")
        self.assertIn("no record yet", preview["next_step"])
        self.assertEqual([(n, dry) for n, _, dry in self.calls[1:]], [("import_video", True), ("branch", True)])
        live = self.box.call("tool_call", preview["run_call"])
        self.assertEqual((live["job"], live["reference_job"], live["parent"]), ("result", "registered", "take"))
        self.assertEqual([(n, dry) for n, _, dry in self.calls[-2:]], [("import_video", False), ("branch", False)])
        imp, branch = [c[1] for c in self.calls[-2:]]
        self.assertEqual(imp["noise_from"], branch["source"])
        self.assertEqual(imp["prompt"], "A brown dog runs down the hill.")
        self.assertEqual(branch["start"], 7)
        self.assertTrue(branch["keep_audio"])
        self.assertEqual(branch["state_ops"], [dict(type="reference", donor="registered", count=37,
                          mask=self.paint["painted_region"], src_frame=0, dst_frame=0)])
        self.assertEqual(branch["mask"], dict(self.paint["painted_region"], feather=0))
        self.assertEqual(len(imp["input_sha256"]), 64)

    def test_branch_name_survives_preview_without_naming_the_donor(self):
        for key in ["../elsewhere", "", False, "x" * 129, "trail\n"]:
            with self.assertRaisesRegex(ToolError, "branch id"):
                self.box.recipe("branch", "tint_reference", dict(self.args, id=key), dry_run=False)
        with self.assertRaisesRegex(ToolError, "misspelled"):
            self.box.recipe("branch", "tint_reference", dict(self.args, misspelled=True))
        self.assertEqual(len(self.calls), 1)
        preview = self.box.recipe("branch", "tint_reference", dict(self.args, id="my_take"))
        self.box.call("tool_call", preview["run_call"])
        for name, args, _ in self.calls[1:]:
            self.assertEqual(args.get("id"), "my_take" if name == "branch" else None)

    def test_bad_inputs_and_overwritten_artifacts(self):
        for override in [dict(start=0), dict(start=8), dict(start=True), dict(source="another"),
                         dict(before="black dog"), dict(prompt="Edited"), dict(full_state=True)]:
            with self.subTest(override=override), self.assertRaises(ToolError):
                self.box.recipe("branch", "tint_reference", dict(self.args, **override), dry_run=False)
        self.assertEqual(len(self.calls), 1)
        Path(self.paint["draft"]).write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.box.recipe("branch", "tint_reference", self.args)
        Path(self.paint["painted_region"]["latent_file"]).write_bytes(b"replaced")
        with self.assertRaisesRegex(ToolError, "painted region"):
            self.box.recipe("branch", "tint_reference", self.args)

    def test_session_preview_only_and_disabled_tools(self):
        self.session.a.dry_run_only = True
        self.box.recipe("branch", "tint_reference", dict(paint_ref=self.paint["paint_ref"], prompt="Edited"),
                        dry_run=False)
        self.assertTrue(all(dry for _, _, dry in self.calls[1:]))
        for missing in ("draft_tint", "import_video", "branch"):
            self.assertNotIn("tint_reference", recipes.Planner(set(TOOLS)-{missing}, native=True).cards)
        self.assertNotIn("tint_reference", recipes.Planner(TOOLS, native=False).cards)

    def test_import_error_does_not_submit_a_branch(self):
        with patch.object(self.session, "run_tool", return_value={"error": "unavailable"}) as run:
            result = self.box.recipe("branch", "tint_reference", self.args, dry_run=False)
            self.assertEqual(result["phase"], "import_video")
            self.assertEqual(run.call_count, 1)

    def test_branch_policy_precedes_even_the_donor_import(self):
        self.session.allowed = {"import_video"}
        with self.assertRaisesRegex(ToolError, "unavailable"):
            self.box.recipe("branch", "tint_reference", self.args, dry_run=False)
        self.session.allowed.update(("plan", "branch"))
        with self.assertRaisesRegex(ToolError, "plan first"):
            self.box.recipe("branch", "tint_reference", self.args, dry_run=False)
        self.session.plan = []
        self.session.a.max_renders = 1
        self.session.jobs.append("other")
        with self.assertRaisesRegex(ToolError, "renders are spent"):
            self.box.recipe("branch", "tint_reference", self.args, dry_run=False)
        pinned = Path(self.session.dir) / "fixed.txt"
        pinned.write_text("A different scene.")
        self.session.prompts["prompt"] = str(pinned)
        for dry in (True, False):
            with self.assertRaisesRegex(ToolError, "prompt is fixed"):
                self.box.recipe("branch", "tint_reference", self.args, dry_run=dry)
        self.assertEqual(len(self.calls), 1)

    def test_branch_preview_uses_the_harness_without_submitting(self):
        def preview(name, args):
            self.assertTrue(args.pop("dry_run"))
            return call(name, args, dry_run=True)

        with patch.object(self.session, "run_tool", side_effect=preview), patch.object(client, "submit") as submit:
            result = self.box.recipe("branch", "tint_reference", self.args)
            submit.assert_not_called()
        self.assertEqual(result["would"], "submit")
        self.assertGreater(result["mask_size"]["coverage"], 0)
        self.assertEqual(result["run_call"]["args"], self.args)

    def test_painted_cells_do_not_reintroduce_the_guard(self):
        frames = flat()
        frames[:, :32, :96] = 255
        frames[:, 16:48, 88:104] = 200
        self.job("crowd", frames)
        result = call("draft_tint", dict(source="crowd", query="dog", rgb=[.9, .1, .1],
                                         select="all", protect=["person"]))
        guard, paint = [torch.load(result[k]["latent_file"], weights_only=True) for k in ("guard", "painted_region")]
        self.assertFalse((paint & guard).any())
        self.assertGreater(result["painted_cells"], 0)
        self.assertLess(result["transfer"]["share"], 1)
        self.assertTrue(Path(result["transfer"]["overlay"]).is_file())

        # A repair on the draft holds a wider rim of the new colour. For a
        # reference on the original that same rim would hold the old colour.
        args = dict(source="crowd", query="dog", rgb=[.9, .1, .1], select="all", protect=["person"])
        native = self.box.invoke("draft_tint", args)
        self.assertEqual(native["transfer"]["guard"], "touch")
        self.assertNotIn("guard", args)
        self.assertGreater(native["transfer"]["pixels"], result["transfer"]["pixels"])
        self.assertGreater(native["transfer"]["share"], result["transfer"]["share"])
        self.assertEqual(native["transfer"]["frames"], len(frames))
        touch, selected = [torch.load(native[k]["latent_file"], weights_only=True)
                           for k in ("guard", "painted_region")]
        self.assertFalse((touch & selected).any())
        self.assertTrue((guard & selected).any())
        again = self.box.invoke("draft_tint", dict(args, guard="wide"))
        self.assertEqual(again["transfer"], result["transfer"])
