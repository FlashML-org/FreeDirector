# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Exercise freedirector edit with a local video and no provider or worker."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from freedirector import agent, cli
from freedirector.harness import TOOLS, call, client, trace
from freedirector.video_agent.workflow import subject
from tests.media.test_film_audio import silent_video


class SyntheticSession(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(agent, "RH", str(root)))
        self.enterContext(patch("freedirector.edit.execution.calls.GROUNDED", {}))
        self.session = root / "session"
        self.video = root / "clip.mp4"
        silent_video(self.video, 24, 22)
        self.enterContext(patch.object(client, "JOBS", str(root / "runs" / "jobs")))
        self.enterContext(patch.object(client, "OUT", str(root / "runs" / "harness")))
        self.find_spec = self.enterContext(patch.object(agent, "importlib")).util.find_spec
        self.enterContext(patch.object(agent, "api_key", side_effect=AssertionError("unexpected credentials")))
        self.enterContext(patch.object(agent, "complete", side_effect=AssertionError("unexpected model call")))
        self.run_tool = self.enterContext(patch.object(agent, "call_tool_cli", side_effect=AssertionError("unexpected harness call")))

    def edit(self, raw, *options, stdin="", status=0):
        out = io.StringIO()
        with patch.object(cli, "json_stdout", return_value=nullcontext(out)), patch("sys.stdin", io.StringIO(stdin)):
            code = cli.main(["edit", str(self.video), raw, "--session", str(self.session), *options])
        self.assertEqual(code, status, out.getvalue())
        return json.loads(out.getvalue())

    def wire_removal(self):
        found = dict(shot=[0., 22 / 24], found=True, t=.3, chosen_by="yes", others=[], tried=[], ambiguous=False,
                     verified=True, members=[dict(point=[.5, .5, .3], box=[.2, .2, .8, .8], p_yes=1., image="g.png",
                                                  followed=None, confirm=[])])
        answers = dict(
            ask=lambda **kwargs: dict(answers=[dict(answer="A bag lies on a bench.", p_yes=.1)]),
            find_shots=lambda **kwargs: dict(shots=[dict(shot=1, start=0., end=22 / 24)]),
            ground=lambda words, **kwargs: dict(words=words, query=words, group=False, warnings=[], shots=[found]),
            scene=lambda **kwargs: dict(words=[]),
            hole_phrases=lambda **kwargs: dict(behind=[], things=[], place="the plain empty bench", answers={}),
            reword_edit=lambda **kwargs: dict(prompt="A bench.", pairs=[["A bag lies on a bench.", "A bench."]],
                                              refused=[]))

        def imported(path, **kwargs):
            folder = Path(client.job_dir("original"))
            folder.mkdir(parents=True)
            for name in ("video.mp4", "recon.mp4"):
                shutil.copyfile(path, folder / name)
            job = dict(id="original", kind="import", path=path)
            (folder / "record.json").write_text(json.dumps(dict(job=job, canvas=[64, 32, 22], tail_frames=0)))
            return dict(job="original", status="done")

        def removed(query, prompt, camera, place, **kwargs):
            # The clip's own layers take the bag out by default, told what a drawing would have to show.
            self.assertEqual((query, prompt, camera, place, kwargs["seeds"], "draw" in kwargs),
                             ("bag", "A bench. In the middle of the frame is the plain empty bench.", "auto",
                              "the plain empty bench", [0], False))         # one render left: one drawing
            layer = self.session / "layer.mp4"
            shutil.copyfile(self.video, layer)
            return dict(source="original", first=str(layer), take=str(layer), masks=None, plate=None,
                        unresolved=None, behind_seen=1., unknown_share=0., camera="track",
                        calls=[dict(tool="layer_remove")])

        def local(name, args, program, dry, folder):
            self.assertIn(name, ("import_video", "remove_by_layers", "export_video", *answers))
            with trace(program):
                return call(name, args, dry_run=dry)

        self.run_tool.side_effect = local
        fakes = dict(import_video=imported, remove_by_layers=removed, **answers)
        self.enterContext(patch.dict(TOOLS, {k: replace(TOOLS[k], fn=fn) for k, fn in fakes.items()}))


class DirectEdit(SyntheticSession):
    def test_list_needs_no_session(self):
        with redirect_stdout(io.StringIO()) as out, patch.object(agent, "Session", side_effect=AssertionError):
            self.assertEqual(cli.main(["edit", "--list"]), 0)
        self.assertEqual(out.getvalue(), json.dumps(subject.ACTIONS, indent=2) + "\n")

    def test_unavailable_control_cannot_bypass_session_tools(self):
        self.find_spec.return_value = None
        result = self.edit('{"query":"bag","action":"remove"}', status=1)
        self.assertIn("OpenCV", result["error"])
        self.run_tool.assert_not_called()

    def test_preview_from_stdin_cannot_enable_writes(self):
        def preview(name, args, program, dry, folder):
            self.assertEqual((name, dry), ("import_video", True))
            return call(name, args, dry_run=True)

        self.run_tool.side_effect = preview
        result = self.edit("-", "--dry-run",
                           stdin='{"query":"coat","target":"blue coat","dry_run":false,"verify":true,"seeds":[0,2]}')
        self.assertTrue(result["dry_run"])
        self.assertIn("blue coat", result["target"])
        self.assertEqual((result["route"], result["way"]), ("recolor", "draft"))
        self.assertEqual(result["renders"], [])
        self.run_tool.assert_called_once()
        self.assertFalse((self.session / "program.json").exists())

    def test_remove_uses_traced_layer_and_verified_export(self):
        self.wire_removal()
        result = self.edit('{"query":"bag","action":"remove"}', "--max-renders", "1")
        view = result["views"]["edited"]
        self.assertTrue(view["packets_verified"])
        self.assertEqual(result["finish_args"]["final_run"], view["path"])
        self.assertEqual((result["renders"], result["chain"], result["camera"], "check" in result),
                         ([], "remove_by_layers", "track", False))          # 0 NFE: nothing rendered, nothing checked
        steps = json.loads((self.session / "program.json").read_text())["program"]
        self.assertEqual([step["tool"] for step in steps],
                         ["ask", "import_video", "find_shots", "ground", "scene", "reword_edit", "ask", "ask",
                          "ask", "hole_phrases", "remove_by_layers", "export_video"])          # every call of the action traced here
        self.assertIn("A bag lies on a bench.", steps[1]["arguments"]["prompt"])

    def test_render_cap_stops_second_render(self):
        def twice(box, **kwargs):
            box.session.run_tool("repair", dict(source="original"))
            return box.session.run_tool("repair", dict(source="first"))

        self.run_tool.side_effect = None
        self.run_tool.return_value = dict(job="first", status="done")
        with patch.object(subject, "run", twice):
            result = self.edit('{"query":"coat","target":"blue coat"}', "--max-renders", "1", status=1)
        self.assertIn("renders are spent", result["error"])
        self.run_tool.assert_called_once()

    def test_failed_import_returns_the_harness_details(self):
        self.run_tool.side_effect = None
        self.run_tool.return_value = dict(status="failed", error="import failed", partial={"job": "original"})
        result = self.edit('{"query":"bag","action":"remove"}', status=1)
        self.assertEqual(result["error"], "import failed")
        self.assertEqual(result["partial"], {"job": "original"})
        self.assertEqual([c.args[0] for c in self.run_tool.call_args_list], ["ask", "import_video"])   # no caption, then

    def test_reject_invalid_inputs_and_existing_session(self):
        for raw in ("{", "[]"):
            self.assertIn("error", self.edit(raw, status=1))
        self.assertIn("--max-renders", self.edit("{}", "--max-renders", "-1", status=1)["error"])
        self.assertFalse(self.session.exists())
        result = self.edit('{"query":"coat","unsupported":true}', status=1)
        self.assertIn("unsupported", result["error"])
        source = self.session / "source.json"
        source.write_text("keep")
        self.assertIn("FileExistsError", self.edit("{}", status=1)["error"])
        self.assertEqual(source.read_text(), "keep")
        self.run_tool.assert_not_called()
