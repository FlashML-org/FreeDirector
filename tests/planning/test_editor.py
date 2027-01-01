"""Single-edit API checks on small synthetic frames. No external calls."""
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
from unittest.mock import patch

from freedirector import agent, cli, Editor, EditResult
from freedirector.video_agent.recipes import browse
from tests.agents.test_direct_edit import SyntheticSession
from tests.agents.test_autonomous import reply


class SingleEdit(SyntheticSession):
    def test_instruction_uses_real_session_and_selected_export(self):
        self.wire_removal()
        self.enterContext(patch.object(agent, "api_key", return_value=""))
        answer = [reply("edit_subject", action="remove", query="bag"),
                  reply("finish", final_run="take1", report="Inspect the removal.")]
        endpoint = self.enterContext(patch.object(agent, "complete", side_effect=answer))
        editor = Editor.from_pretrained("vdn-h3", model="local", base_url="http://localhost:8000/v1")
        result = editor.edit(video=self.video, instruction="Take the bag off the bench.", autonomous=True,
                             max_turns=5, max_renders=1, session=self.session)
        self.assertIn("unchecked", result.outcome["final_check"])
        self.assertEqual(endpoint.call_count, 2)
        self.assertIn("Take the bag off the bench.", str(endpoint.call_args_list[0].args[1]))
        self.assertEqual(result.outcome["ended"], "finish")
        self.assertTrue(result.path.is_file())
        self.assertNotEqual(result.path, self.session / "layer.mp4")
        output = result.save(self.session / "final.mp4")
        self.assertEqual(output.read_bytes(), result.path.read_bytes())

    def test_cli_instruction_returns_json(self):
        self.wire_removal()
        self.enterContext(patch.object(agent, "api_key", return_value=""))
        answer = [reply("edit_subject", action="remove", query="bag"),
                  reply("finish", final_run="take1", report="Review the edit.")]
        self.enterContext(patch.object(agent, "complete", side_effect=answer))
        out = io.StringIO()
        target = self.video.with_name("result.mp4")
        with patch.object(cli, "json_stdout", return_value=nullcontext(out)):
            status = cli.main(["edit", str(self.video), "--instruction", "Remove the bag.",
                               "--model", "local", "--base-url", "http://localhost:8000/v1",
                               "--session", str(self.session), "--output", str(target), "--autonomous",
                               "--max-turns", "5", "--max-renders", "1"])
        self.assertEqual(status, 0, out.getvalue())
        self.assertEqual(json.loads(out.getvalue())["output"], str(target))
        self.assertTrue(target.is_file())

    def test_direct_delivery_and_replacement_protection(self):
        self.wire_removal()
        editor = Editor.from_pretrained()
        result = editor.direct(video=self.video, request={"action": "remove", "query": "bag"},
                               session=self.session, max_renders=1)
        self.assertIsInstance(result, EditResult)
        with self.assertRaises(FileExistsError):
            result.save(self.video)
        target = self.video.with_name("result.mp4")
        result.path.write_bytes(b"modified")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            result.save(target)
        self.assertFalse(target.exists())

    def test_refuse_unconfigured_provider_or_no_selection(self):
        with patch.dict(os.environ, FREEDIRECTOR_CHAT_MODEL="", FREEDIRECTOR_CHAT_BASE_URL=""):
            with self.assertRaisesRegex(ValueError, "FREEDIRECTOR_CHAT"):
                Editor.from_pretrained().edit(video=self.video, instruction="edit")
        self.enterContext(patch.object(agent, "api_key", return_value=""))
        self.enterContext(patch.object(agent, "complete", return_value=reply("finish", report="No edit.")))
        editor = Editor(model="local", base_url="http://localhost:8000/v1")
        with self.assertRaisesRegex(RuntimeError, "No finished export"):
            editor.edit(video=self.video, instruction="edit", session=self.session, max_turns=1, autonomous=True)
        self.assertFalse((self.session / "final.mp4").exists())

    def test_origin_lookup_does_not_create_a_session(self):
        self.assertIn("latent_remove", browse("latent_remove", origin="generated")["recipes"])
        self.assertIn("flow_fill", browse("flow_fill", origin="imported", finish_edit=True)["recipes"])
        self.assertFalse(self.session.exists())
