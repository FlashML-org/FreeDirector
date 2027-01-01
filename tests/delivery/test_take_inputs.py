# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A take is a pixel layer until a real edit needs a latent parent."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from freedirector import agent
from freedirector.harness import ToolError, client
from freedirector.video_agent import Video
from tests.media.test_film_audio import silent_video


class TakeInputs(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        silent_video(root / "clip.mp4", 24, 22)
        a = SimpleNamespace(session=str(root), video=str(root / "clip.mp4"), reference=[], finish_edit=True,
                            prompt_file=None, look_prompt_file=None, docs=[], dry_run_only=False, max_renders=0)
        self.s = agent.Session(a)
        self.box = self.s.video = Video(self.s, agent.fn, agent.harness_tools())
        self.take = self.box.takes.add(root="origin", source="parent", video=str(root / "layer.mp4"),
                                       delivered=str(root / "delivery.mp4"), prompt="A vase.")
        self.enterContext(patch.object(client, "record", return_value={"canvas": [64, 32, 22]}))
        self.calls = []

        def dispatch(name, args, program, dry, folder):
            self.calls.append((name, args, dry))
            if name == "import_video":
                return dict(job="opened", status="done")
            return dict(dry_run=dry)

        self.enterContext(patch.object(agent, "call_tool_cli", side_effect=dispatch))

    def test_unopened_previews_and_reads_never_import_or_rewrite_a_take(self):
        for whole in (False, True):
            self.s.a.dry_run_only = whole
            base = dict(source="take1", prompt="take1")
            self.s.run_tool("repair", {**base, "dry_run": not whole})
            self.box.call("tool_call", dict(name="repair", args=base.copy(), dry_run=not whole))
            self.s.run_tool("frames", dict(video="take1"))
        self.assertEqual([(n, dry) for n, _, dry in self.calls], [("repair", True)] * 2 + [("frames", False)]
                         + [("repair", True)] * 2 + [("frames", False)])
        for name, args, _ in self.calls:
            if name == "repair":
                self.assertEqual((args["source"], args["prompt"]), ("parent", "take1"))
            else:
                self.assertEqual(args["video"], self.take["delivered"])
        self.assertEqual(self.box.takes.read("take1"), self.take)

    def test_preview_reuse_resolves_the_actual_take_only_at_execution(self):
        preview = self.box.call("tool_call", dict(name="repair", args=dict(source="take1"), dry_run=True))
        self.assertEqual([n for n, _, _ in self.calls], ["repair"])
        self.assertEqual(self.box.takes.read("take1"), self.take)
        for _ in range(2):
            self.box.call("tool_call", preview["prepared"])
        self.assertEqual([n for n, _, _ in self.calls], ["repair", "import_video", "repair", "repair"])
        self.assertEqual(self.calls[1][1]["path"], self.take["video"])
        self.assertEqual([args["source"] for _, args, _ in self.calls[-2:]], ["opened", "opened"])

    def test_pixel_arguments_use_the_layer_grid_and_never_submit(self):
        for name, field in (("composite", "base_video"), ("composite", "edited"), ("layer_retouch", "draft"),
                            ("check_edit", "edited"), ("import_video", "path"), ("finish_edit", "original"),
                            ("check_seams", "original"), ("plate_complete", "drawn")):
            self.s.run_tool(name, {field: "take1", "dry_run": True})
            self.assertEqual(self.calls[-1], (name, {field: self.take["video"]}, True))
        self.s.run_tool("composite", dict(original="parent", edited="parent",
                                          subjects=[dict(edited="take1", fill="take1")], dry_run=True))
        self.assertEqual(self.calls[-1][1]["subjects"], [dict(edited=self.take["video"], fill=self.take["video"])])
        with patch.object(agent, "layer_owner", return_value="parent"):
            self.s.made.add(self.take["video"])
            self.s.run_tool("export_video", dict(edited="parent", layer_video="take1", dry_run=True))
        self.assertEqual(self.calls[-1][1]["layer_video"], self.take["video"])
        self.assertEqual(len(self.calls), 10)
        self.assertEqual(self.box.takes.read("take1"), self.take)

    def test_view_arguments_and_custom_video_schemas_never_import(self):
        self.s.run_tool("compare", dict(original="@source", edited="take1", alternative="take1"))
        self.assertEqual(self.calls[-1], (
            "compare",
            dict(original=str(self.box.path), edited=self.take["delivered"], alternative=self.take["delivered"]),
            False,
        ))
        self.s.run_tool("check_final", dict(final="take1", take="@source"))
        self.assertEqual(self.calls[-1][1], dict(final=self.take["delivered"], take=str(self.box.path)))
        self.assertEqual(self.box.takes.read("take1"), self.take)

    def test_nested_job_spec_and_status_respect_preview_and_read_only_isolation(self):
        self.s.run_tool("job", dict(spec=dict(kind="repair", source="take1"), dry_run=True))
        self.assertEqual(self.calls[-1], ("job", dict(spec=dict(kind="repair", source="parent")), True))
        self.s.run_tool("job", dict(spec=dict(kind="import", path="take1"), dry_run=True))
        self.assertEqual(self.calls[-1], ("job", dict(spec=dict(kind="import", path=self.take["video"])), True))
        with self.assertRaisesRegex(ToolError, "job"):
            self.s.run_tool("status", dict(jobs=["take1"]))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.box.takes.read("take1"), self.take)

    def test_refused_or_invalid_calls_never_materialize_a_take_import(self):
        self.s.a.max_renders = 1
        self.s.jobs = ["r1"]
        over_budget = self.s.run_tool("repair", dict(source="take1", start=3, mask=dict(box=[0, 0, 1, 1])))
        self.assertIn("error", over_budget)
        self.s.a.max_renders = 0
        bad_path = self.s.run_tool("repair", dict(source="take1", start=3, mask=dict(file="/etc/hosts")))
        self.assertIn("error", bad_path)
        missing_mask = self.s.run_tool("repair", dict(
            source="take1", start=3, mask=dict(file=str(Path(client.OUT) / "masks" / "missing.pt"))))
        self.assertIn("Missing mask file", missing_mask["error"])
        self.assertFalse(self.calls)
        self.assertEqual(self.box.takes.read("take1"), self.take)

    def test_job_inspection_of_an_unopened_layer_cannot_queue_work(self):
        with self.assertRaisesRegex(ToolError, "job"):
            self.s.run_tool("find_shots", dict(job="take1"))
        with self.assertRaisesRegex(ToolError, "job"):
            self.s.run_tool("check_edit", dict(source="take1", edited="take1", change="recolor", words="vase", phrase="blue"))
        self.assertFalse(self.calls)
        self.assertEqual(self.box.takes.read("take1"), self.take)
