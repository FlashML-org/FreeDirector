# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The editor owns the workflow, never the delivery or resource limits. CPU only."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from freedirector import agent
from freedirector.clients import launch, mcp
from freedirector.orchestration.check_limit import CheckBudget
from freedirector.harness import client, tools
from tests.verification.test_generated_take_review import _make_job, _make_take_frames, _take_session
from tests.verification.test_prefinish_review import _make_session


def reply(name, /, **args):
    call = dict(id="c", type="function", function=dict(name=name, arguments=json.dumps(args)))
    return {"choices": [{"message": dict(role="assistant", tool_calls=[call])}]}


class AutonomousTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.jobs = self.root / "runs" / "jobs"
        self.enterContext(patch.object(client, "JOBS", str(self.jobs)))
        self.enterContext(patch.object(agent, "RH", str(self.root)))
        _make_job(self.jobs, "src", _make_take_frames())
        self.video = Path(_make_job(self.jobs, "b1", _make_take_frames(mode="clean_edit"),
                                    kind="branch", source="src"))
        self.folder = self.root / "session"
        brief = self.root / "brief.md"
        brief.write_text("Turn the object green.")
        self.argv = [str(self.folder), str(brief), "--finish-edit", "--autonomous",
                     "--model", "mock", "--base-url", "http://localhost:1122/v1"]

    def run_agent(self, responses, *flags):
        source = [] if "--video" in flags else ["--take", "src"]
        with patch.object(agent, "complete", side_effect=responses) as model, \
                patch.object(agent, "call_tool_cli", return_value=dict(job="b1", status="done")) as call_tool_cli:
            agent.main([*self.argv, *source, *flags])
        events = list(map(json.loads, (self.folder / "transcript.jsonl").read_text().splitlines()))
        outcome = json.loads((self.folder / "outcome.json").read_text())
        return model, call_tool_cli, events, outcome

    def test_render_without_plan_then_finish_with_open_steps_and_no_extra_turn(self):
        branch = reply("tool_call", name="branch", args=dict(source="src", prompt="green box"))
        model, call_tool_cli, events, outcome = self.run_agent([
            branch, reply("plan", steps=[dict(step="try another color", status="pending")]),
            branch, reply("finish", final_run="b1", report="One pass; color uncertain."),
        ], "--max-renders", "1", "--max-turns", "6")
        self.assertEqual(model.call_count, 4)
        prompt = model.call_args_list[0].args[1][0]["content"]
        self.assertIn("Autonomous editing", prompt)
        self.assertNotIn("The order of an edit", prompt)
        self.assertEqual(call_tool_cli.call_count, 1)
        self.assertIs(call_tool_cli.call_args.args[1]["verify"], False)
        results = [json.loads(e["content"]) for e in events if e["role"] == "tool"]
        self.assertNotIn("before_finish", results[1])
        self.assertIn("spent", results[2]["error"])
        self.assertEqual(results[3]["export_review_status"], "optional_unreviewed")
        self.assertEqual((outcome["autonomous"], outcome["final_run"]), (True, "b1"))
        self.assertIn("unchecked", outcome["final_check"])

    def test_truncated_reply_is_not_executed_and_last_reply_keeps_context_and_tools(self):
        truncated = reply("tool_call", name="repair", args=dict(source="src"))
        truncated["choices"][0]["finish_reason"] = "length"
        model, call_tool_cli, events, outcome = self.run_agent([
            reply("tool_call", name="branch", args=dict(source="src", prompt="green box")),
            truncated, reply("finish", final_run="b1", report="The first pass."),
        ], "--max-turns", "3")
        self.assertEqual(call_tool_cli.call_count, 1)
        self.assertFalse(any(e["role"] in ("rollover", "policy") for e in events))
        self.assertIn("tool_call", {t["function"]["name"] for t in model.call_args.args[2]})
        self.assertIn("Reply truncated", str(model.call_args.args[1]))
        self.assertEqual(outcome["final_run"], "b1")

    def test_no_automatic_winner_when_editor_did_not_choose(self):
        _, _, events, outcome = self.run_agent([
            reply("tool_call", name="branch", args=dict(source="src", prompt="green box")),
        ], "--max-turns", "1")
        self.assertEqual((outcome["ended"], outcome["final_run"]), ("turn limit", None))
        self.assertFalse(any(e["role"] == "policy" for e in events))

    def test_resume_rejects_a_replaced_render_and_keeps_the_turn_limit(self):
        _, _, events, _ = self.run_agent([
            reply("tool_call", name="branch", args=dict(source="src", prompt="green box")),
        ], "--max-turns", "1")
        # Restore the transcript prefix that would exist on interruption just after the render.
        transcript = self.folder / "transcript.jsonl"
        transcript.write_text("".join(json.dumps(e) + "\n" for e in events if e["role"] != "end"))
        self.video.write_bytes(self.video.read_bytes() + b"changed")
        model, _, events, outcome = self.run_agent([
            reply("finish", final_run="b1", report="Review complete."),
        ], "--max-turns", "2")
        self.assertEqual(model.call_count, 1)
        self.assertIsNone(outcome["final_run"])
        self.assertIn("modified or replaced", [e for e in events if e["role"] == "tool"][-1]["content"])

    def test_time_reserve_allows_finish_but_no_extra_renders(self):
        clock = [100.0]

        def answer(*unused):
            if clock[0] == 100.0:
                clock[0] += 92
                return reply("tool_call", name="branch", args=dict(source="src", prompt="green box"))
            if clock[0] == 192.0:
                clock[0] += 1
                return reply("tool_call", name="branch", args=dict(source="src", prompt="another edit"))
            return reply("finish", final_run="b1", report="best")

        with patch.object(agent.time, "time", lambda: clock[0]):
            model, call_tool_cli, events, outcome = self.run_agent(answer, "--max-hours", str(100 / 3600), "--max-turns", "4")
        self.assertEqual(call_tool_cli.call_count, 1)
        self.assertEqual([t["function"]["name"] for t in model.call_args.args[2]], ["finish"])
        self.assertIn("only finish", [e for e in events if e["role"] == "tool"][1]["content"])
        self.assertEqual(outcome["final_run"], "b1")

    def test_repeated_inspections_keep_candidates_and_do_not_force_selection(self):
        s = _take_session(str(self.folder), "src", jobs=["b1"])
        s.a.autonomous = True
        budget = CheckBudget()
        budget.after(s, [("tool_call", "branch", dict(job="b1", status="done"))])
        for _ in range(CheckBudget.LIMIT + 1):
            self.assertIsNone(budget.after(s, [("frames", None, {})], stale=CheckBudget.REPEATS))
        self.assertIn("b1", budget.candidates)
        self.assertIsNone(budget.reason)

    def test_direct_render_integrity_and_delivery_guard_still_apply_without_images(self):
        s = _take_session(str(self.folder), "src", keep_images=0)
        s.a.autonomous = True
        with patch.object(agent, "call_tool_cli", return_value=dict(job="b1", status="done")):
            s.run_tool("branch", dict(source="src", prompt="green box"))
        args = dict(report="best", final_run="b1")
        s.delivery_guard = lambda final, path: "missing lineage"
        self.assertTrue(s.run_tool("finish", args)["invalid_delivery"])
        s.delivery_guard = None
        self.video.write_bytes(self.video.read_bytes() + b"changed")
        self.assertIn("modified or replaced", s.run_tool("finish", args)["error"])
        self.assertIsNone(s.done)

    def test_code_sandbox_keeps_limits_and_dry_run(self):
        from freedirector.edit import landlock, sandbox
        with patch.object(sandbox, "Sandbox") as box, patch.object(agent, "unconfined_server", return_value=None), \
                patch.object(landlock, "abi", lambda: 8):
            box.return_value.run.return_value = dict(images=[], renders=[], landlock=8)
            model, _, _, _ = self.run_agent([reply("python", code="pass"), reply("finish", report="Preview")],
                                             "--code", "--max-renders", "2", "--dry-run-only")
        rules = box.return_value.run.call_args.args[1]
        self.assertEqual((rules["needs_plan"], rules["max_renders"], rules["dry_run"]), (False, 2, True))
        self.assertIn("Autonomous editing", model.call_args.args[1][0]["content"])

    def test_sandbox_tool_preserves_review_choice_across_the_wait(self):
        from freedirector import edit

        for verify in (False, True):
            with edit.session.opened(autonomous=True, runner=lambda *unused: dict(job="b1")) as session:
                args = dict(source="src", prompt="green box")
                if verify:
                    args["verify"] = True
                edit.tool("branch", args)
                self.assertEqual([c["tool"] for c in session.calls], ["branch", "wait"])
                self.assertEqual([c["arguments"]["verify"] for c in session.calls], [verify, verify])
                self.assertEqual(session.renders, ["b1"])

    def test_autonomous_video_uses_source_and_preserves_prompt_pin(self):
        model, call_tool_cli, _, _ = self.run_agent([reply("finish", report="No work")], "--video", str(self.video),
                                         "--prompt-file", self.argv[1], "--dry-run-only")
        system = model.call_args.args[1][0]["content"]
        self.assertIn("Autonomous editing", system)
        self.assertIn("Source metadata:", system)
        self.assertIn("prompts are fixed", system)
        self.assertNotIn("At an inspection warning", system)
        call_tool_cli.assert_not_called()

    def test_launch_and_mcp_keep_tools_and_allow_explicit_checks(self):
        codex, _ = launch.command("codex", autonomous=True)
        self.assertIn("--autonomous", next(s for s in codex if ".args=" in s))
        claude, _ = launch.command("claude", autonomous=True)
        prompt = claude[claude.index("--append-system-prompt") + 1]
        out = io.StringIO()
        server = mcp.Server(out, autonomous=True)
        server.handle(dict(id=1, method="initialize"))
        self.assertEqual(json.loads(out.getvalue())["result"]["instructions"], prompt)
        self.assertIn("## Types", prompt)
        self.assertNotIn("The order of an edit", prompt)
        with patch.object(client, "status", return_value="done"), patch.object(client, "queued", return_value=[]), \
                patch.object(client, "wait", return_value={}), patch.object(client, "summary", return_value={}), \
                patch.object(tools, "recorded_checks", return_value={"color": {"met": False}}) as check:
            self.assertNotIn("checks", server.run("wait", dict(job="b1"), False))
            check.assert_not_called()
            result = server.run("wait", dict(job="b1", verify=True), False)
            check.assert_called_once_with("b1")
            self.assertFalse(result["checks"]["color"]["met"])

    def test_mcp_branch_keeps_job_criteria_and_runs_the_judge_only_on_request(self):
        from tests.planning.test_kinds import TOY

        server = mcp.Server(io.StringIO(), autonomous=True)
        args = dict(source="my_take", prompt="a toy dinosaur stomps", edits=[TOY])
        with patch.object(tools, "_object_check", return_value=({"coverage": {}}, [])), \
                patch.object(tools, "_resolve", side_effect=lambda spec, *unused: spec), \
                patch.object(tools, "_check_source_step"), \
                patch.object(tools, "_submit", side_effect=lambda *unused: dict(job="j1", status="done")) as submit, \
                patch.object(tools, "_kind_checks", return_value={"toy": {"met": False}}) as check:
            self.assertNotIn("checks", server.run("branch", args, False))
            check.assert_not_called()
            pending = submit.call_args.args[0]["kinds"]
            self.assertIn("toy", pending)
            checked = server.run("branch", dict(args, verify=True), False)
            check.assert_called_once()
            self.assertFalse(checked["checks"]["toy"]["met"])
            self.assertEqual(submit.call_args.args[0]["kinds"], pending)

    def test_split_worker_wait_and_dry_run(self):
        s = _make_session(self.folder, self.video, autonomous=True, names=("branch",))
        s.allowed = {"branch"}
        with patch.object(agent, "script", return_value={"job": "b1", "status": "done"}) as send:
            s.run_tool("branch", dict(source="src", prompt="new"))
            self.assertEqual([json.loads(c.kwargs["stdin"])["verify"] for c in send.call_args_list], [False, False])
            send.reset_mock()
            s.run_tool("branch", dict(source="src", prompt="new", dry_run=True))
            self.assertEqual(send.call_count, 1)
            self.assertIn("--dry-run", send.call_args.args[0])
