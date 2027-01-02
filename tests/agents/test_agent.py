# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector agent with no model: its path rule (a harness call and view_image name files only in the session's folder, the
takes and the runs), its fixed prompts, and its requests to the endpoint it is given (OpenRouter's own fields only on
OpenRouter, a key only where one is named).

    python -m unittest tests.agents.test_agent
"""
import contextlib
import http.server
import io
import json
import os
import subprocess
import tempfile
import threading
import time
import types
import unittest
import urllib.error
from unittest import mock

from PIL import Image

from freedirector import agent
from freedirector.edit import landlock
from freedirector.harness import ToolError, registry

TMP = tempfile.TemporaryDirectory()
HOME = TMP.name
LOCAL = "http://localhost:8000/v1"


def tearDownModule():
    TMP.cleanup()


class InHome(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(agent, "RH", HOME)
        patch.start()
        self.addCleanup(patch.stop)


class PathRule(InHome):
    def setUp(self):
        super().setUp()
        self.folder = os.path.join(HOME, "agents", "s1")
        os.makedirs(self.folder, exist_ok=True)

    def test_paths_outside_the_folder_the_takes_and_the_runs_are_named(self):
        args = {"source": "sample6r2_vdn_s1", "prompt_file": f"{HOME}/programs/bench_sample_goals.json",
                "edits": [{"name": "w", "mask": {"file": f"{HOME}/agents/s2/notes.md"}},
                          {"name": "v", "query": "../../programs/goals.json"}],
                "times": [1.0, 2.0], "ref": "/outside/private/notes.json",
                "video": "~/clip.mp4", "report": f"{HOME}/grades/t6_pass.json"}
        self.assertEqual(agent.outside(args, self.folder),
                         [f"{HOME}/programs/bench_sample_goals.json", f"{HOME}/agents/s2/notes.md",
                          "../../programs/goals.json", "/outside/private/notes.json",
                          "~/clip.mp4", f"{HOME}/grades/t6_pass.json"])

    def test_words_job_names_and_the_named_folders_pass(self):
        args = {"source": "t6s5a_pass", "query": "man. woman.", "question": "Is the man/woman on the left?",
                "prompt_file": "prompts/new.txt", "video": f"{HOME}/runs/jobs/t6s5a_pass/video.mp4",
                "edits": [{"mask": {"file": f"{HOME}/runs/harness/masks/m.pt"}}], "prompt": f"{HOME}/takes/sc.txt"}
        self.assertEqual(agent.outside(args, self.folder), [])

    def test_paths_inside_an_object_sent_as_json_text_are_named_too(self):
        """Some models send an object as its JSON text, which the harness decodes before the tool reads it: the path
        rule (and a confined server's, which reads strings the same way) reads the paths inside it too."""
        args = {"spec": json.dumps({"kind": "import", "path": "/etc/passwd.mp4", "prompt": "a dog"}),
                "mask": json.dumps([{"file": f"{HOME}/runs/harness/masks/m.pt"}]), "query": "[a dog"}
        self.assertEqual(agent.outside(args, self.folder), ["/etc/passwd.mp4"])

    def test_a_session_refuses_the_call_before_running_it(self):
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, prompt_file="",
                                                look_prompt_file="", docs=agent.DOCS))
        res = s.run_tool("branch", {"source": "sample6r2_vdn_s1", "prompt_file": "$RH/programs/goals.json"})
        self.assertIn(f"not {HOME}/programs/goals.json", res["error"])
        image = os.path.join(HOME, "programs", "sheet.png")
        os.makedirs(os.path.dirname(image), exist_ok=True)
        Image.new("RGB", (1, 1)).save(image)
        self.assertIn("error", s.run_tool("view_image", {"path": image}))
        mine = os.path.join(self.folder, "sheet.png")
        Image.new("RGB", (1, 1)).save(mine)
        self.assertEqual(s.run_tool("view_image", {"path": "sheet.png"}), {"shown": mine})
        res = s.run_tool("read_file", {"path": "runs/jobs/take1/record.json"})
        self.assertIn("a relative name is from your folder; a job's record is $RH/runs/jobs/<id>/record.json",
                      res["error"])

    def test_a_harness_call_works_in_the_folder_so_a_relative_name_is_the_file_there(self):

        os.makedirs(os.path.join(self.folder, "prompts"), exist_ok=True)
        with open(os.path.join(self.folder, "prompts", "p.txt"), "w") as fh:
            fh.write("a red coat")
        seen = []

        def run(cmd, **kw):
            seen.append(kw)
            return types.SimpleNamespace(stdout='{"job": "j1"}', stderr="", returncode=0)
        with mock.patch.object(agent.subprocess, "run", run):
            agent.call_tool_cli("branch", {"prompt_file": "prompts/p.txt"}, "program.json", True, self.folder)
        self.assertEqual((seen[0]["cwd"], seen[0]["env"]["PYTHONPATH"].split(os.pathsep)[0]),
                         (self.folder, agent.ROOT))
        code = "import json, freedirector; print(json.dumps({'text': open('prompts/p.txt').read(), 'at': freedirector.__file__}))"
        with mock.patch.dict(os.environ, {"PYTHONPATH": ""}):
            out = agent.script(["-c", code], 120, cwd=self.folder)
        self.assertEqual(out["text"], "a red coat")
        self.assertTrue(out["at"].startswith(agent.ROOT + os.sep), out)

    def test_with_a_resident_server_a_renders_submit_and_wait_go_there(self):

        seen = []

        def run(cmd, **kw):
            seen.append(cmd)
            out = '{"job": "j1", "status": "cached"}' if "--no-wait" in cmd else '{"job": "j1", "status": "done"}'
            return types.SimpleNamespace(stdout=out, stderr="", returncode=0)
        url = "http://127.0.0.1:1920"
        with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", url), \
                mock.patch.object(agent.subprocess, "run", side_effect=AssertionError), \
                mock.patch("freedirector.clients.serve.remote", side_effect=[dict(job="j1", status="cached"),
                                                               dict(job="j1", status="done")]) as remote:
            args = {"source": "take1", "prompt_file": "look.txt"}
            result = agent.call_tool_cli("branch", args, "program.json", False, self.folder)
            self.assertEqual(result["status"], "cached")
            self.assertNotIn("wait", args)
            self.assertEqual(args["prompt_file"], "look.txt")
            submitted = dict(tool="branch", arguments=dict(source="take1", wait=False,
                             prompt_file=os.path.join(self.folder, "look.txt")),
                             trace=os.path.join(self.folder, "program.json"), dry_run=False)
            poll = dict(tool="wait", arguments=dict(job="j1", timeout=5400), trace=None, dry_run=False)
            self.assertEqual(remote.call_args_list, [mock.call(url, "/call", submitted, timeout=7200),
                                                    mock.call(url, "/call", poll, timeout=7200)])
        with mock.patch.object(agent.subprocess, "run", run), mock.patch.object(agent.ENV.HARNESS_SERVER, "value", None):
            agent.call_tool_cli("branch", {"source": "take1"}, "program.json", False, self.folder)
            made = agent.call_tool_cli("clip", {"source": "take1", "latents": [0, 11]}, "program.json", False, self.folder)
        self.assertEqual([(c[c.index("call") + 1], c[c.index("--server") + 1] if "--server" in c else None)
                          for c in seen], [("branch", None), ("wait", None), ("clip", None), ("wait", None)])
        self.assertEqual(("--no-wait" in seen[-2], made["status"]), (True, "cached"))

    def test_resident_errors_are_reported_once_without_retrying_a_write(self):
        errors = [agent.ToolError("bad box"), TimeoutError("wait"), http.client.IncompleteRead(b"")]
        with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", "http://localhost:1234"), \
                mock.patch("freedirector.clients.serve.remote", side_effect=errors) as remote:
            for dry, error in zip((True, False, False), errors):
                out = agent.call_tool_cli("branch", {"source": "t"}, "log", dry, self.folder, timeout=2)
                self.assertEqual(out, {"error": f"{type(error).__name__}: {error}"})
                self.assertEqual(remote.call_args.kwargs["timeout"], 2)
                self.assertEqual(remote.call_args.args[2]["dry_run"], dry)
                self.assertEqual(remote.call_args.args[2]["trace"] is None, dry)
            self.assertEqual(remote.call_count, len(errors))

    def test_a_module_the_agent_wrote_in_its_folder_never_runs_in_place_of_ours(self):
        """The agent writes files in its folder, where freedirector call runs: an freedirector/__init__.py of its own there
        would otherwise be imported first, and run with the runner's environment."""
        os.makedirs(os.path.join(self.folder, "freedirector"), exist_ok=True)
        with open(os.path.join(self.folder, "freedirector", "__init__.py"), "w") as fh:
            fh.write("raise RuntimeError('the folder shadowed freedirector')\n")
        code = "import json, freedirector; print(json.dumps({'at': freedirector.__file__}))"
        out = agent.script(["-c", code], 120, cwd=self.folder)
        tools = agent.script(["-m", "freedirector.cli", "tools", "--format", "plain"], 120, cwd=self.folder)
        self.assertTrue(out.get("at", "").startswith(agent.ROOT + os.sep), out)
        self.assertNotIn("shadowed", json.dumps(tools))

    def test_script_propagates_resolved_relative_path_env(self):
        seen = []

        def run(cmd, **kw):
            seen.append(kw)
            return types.SimpleNamespace(stdout='{"ok": true}', stderr="", returncode=0)

        with mock.patch.dict(os.environ, {"FREEDIRECTOR_HOME": "rel/fd_home", "FREEDIRECTOR_LOGS": "rel/fd_logs"}), \
                mock.patch.object(agent.subprocess, "run", run):
            expected_home = os.path.abspath("rel/fd_home")
            expected_logs = os.path.abspath("rel/fd_logs")
            self.assertEqual(agent.script(["-c", "pass"], 30, cwd=self.folder), {"ok": True})
        self.assertEqual(seen[0]["cwd"], self.folder)
        self.assertEqual(seen[0]["env"]["FREEDIRECTOR_HOME"], expected_home)
        self.assertEqual(seen[0]["env"]["FREEDIRECTOR_LOGS"], expected_logs)


class Docs(InHome):
    def setUp(self):
        super().setUp()
        self.code = os.path.join(HOME, "code")
        os.makedirs(os.path.join(self.code, "docs"), exist_ok=True)
        for name, text in (("README.md", "the sample's worked example"), ("docs/tools.md", "the tools"),
                           ("docs/FORMULATION.md", "more of the example")):
            with open(os.path.join(self.code, name), "w") as fh:
                fh.write(text)
        patch = mock.patch.object(agent, "CODE", self.code)
        patch.start()
        self.addCleanup(patch.stop)
        self.folder = os.path.join(HOME, "agents", "s4")
        os.makedirs(self.folder, exist_ok=True)

    def test_the_model_reads_only_the_docs_it_is_given(self):
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, prompt_file="",
                                                look_prompt_file="", docs=["docs/tools.md"]))
        self.assertEqual(s.run_tool("read_file", {"path": "$CODE/docs/tools.md"})["text"], "the tools")
        for refused in ("$CODE/README.md", "$CODE/docs/FORMULATION.md"):
            self.assertIn("readable: $CODE/docs/tools.md,", s.run_tool("read_file", {"path": refused})["error"])
        read = [t for t in agent.own_tools(["docs/tools.md"]) if t["function"]["name"] == "read_file"][0]
        self.assertIn("($CODE/docs/tools.md)", read["function"]["description"])
        everything = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, prompt_file="",
                                                         look_prompt_file="", docs=["README.md", "docs"]))
        self.assertEqual(everything.run_tool("read_file", {"path": "$CODE/README.md"})["text"],
                         "the sample's worked example")

    def test_docs_stay_inside_the_repository(self):
        for docs in ("/etc", "docs,../../etc", ".", "docs,./"):
            with self.assertRaises(SystemExit) as stop:
                agent.main([HOME, "brief.md", "--model", "m", "--base-url", LOCAL, "--docs", docs])
            self.assertIn("--docs", str(stop.exception))


class FixedPrompt(InHome):
    def setUp(self):
        super().setUp()
        self.folder = os.path.join(HOME, "agents", "s3")
        os.makedirs(os.path.join(HOME, "takes"), exist_ok=True)
        os.makedirs(self.folder, exist_ok=True)
        self.path = os.path.join(HOME, "takes", "edit.txt")
        with open(self.path, "w") as fh:
            fh.write("A toy dinosaur.\n")
        self.look = os.path.join(HOME, "takes", "look.txt")
        with open(self.look, "w") as fh:
            fh.write("A toy dinosaur, its engine on fire.\n")
        self.s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False,
                                                     prompt_file="$RH/takes/edit.txt",
                                                     look_prompt_file="$RH/takes/look.txt", docs=agent.DOCS))

    def test_a_branch_renders_under_the_fixed_prompt_whatever_it_gives(self):
        for given in ({}, {"prompt_file": self.path}, {"prompt": "A toy dinosaur."}):
            args = {"source": "take", **given}
            self.assertIsNone(self.s.fixed("branch", args))
            self.assertEqual(args, {"source": "take", "prompt_file": self.path})
        with open(os.path.join(self.folder, "same.txt"), "w") as fh:
            fh.write("A toy dinosaur.")
        args = {"source": "take", "prompt_file": "same.txt"}
        self.assertIsNone(self.s.fixed("branch", args))
        self.assertEqual(args["prompt_file"], self.path)

    def test_film_action_on_a_pinned_take_uses_only_the_fixed_prompt(self):
        args = dict(source="take", mode="carry", first=0, box=[.3, .4, .5, .6])
        self.assertIsNone(self.s.fixed("place_reference", args))
        self.assertEqual(args["prompt"], "A toy dinosaur.")
        refused = self.s.run_tool("place_reference", dict(args, prompt="Something else."))
        self.assertIn("prompt is fixed", refused["error"])

    def test_raw_action_and_composition_recipe_use_the_pin_without_a_span(self):
        from freedirector.video_agent import Toolbox

        tools = Toolbox(self.s, agent.harness_tools())
        args = dict(source="take", first=0, end=17, box=[.3, .4, .5, .6])
        with mock.patch.object(agent, "call_tool_cli", return_value={"dry_run": True}) as run:
            tools.invoke("place_reference", dict(args, mode="carry", shift=[.1,0], dry_run=True))
            tools.recipe("edit_region", "compose_edits", dict(args, phrase="toy dinosaur"))
            self.assertEqual([c.args[1]["prompt"] for c in run.call_args_list], ["A toy dinosaur."] * 2)
            result = tools.recipe("edit_region", "compose_edits", dict(args, prompt="Another target."))
            self.assertIn("prompt is fixed", result["error"])
            self.assertEqual(run.call_count, 2)

    def test_a_repair_gets_the_fixed_prompt_and_another_prompt_is_refused(self):
        args = {"source": "take", "start": 5}
        self.assertIsNone(self.s.fixed("repair", args))
        self.assertEqual(args["prompt"], "A toy dinosaur.")
        for given in ({"prompt": "A realistic T-rex."}, {"prompt_file": "missing.txt"}):
            self.assertIn("prompt is fixed", self.s.fixed("branch", {"source": "take", **given}))
        res = self.s.run_tool("repair", {"source": "take", "start": 5, "prompt": "A realistic T-rex."})
        self.assertIn("prompt is fixed", res["error"])

    def test_a_new_take_renders_under_the_edits_prompt_and_another_is_refused(self):

        for given in ({}, {"prompt": "A toy dinosaur."}):
            args = {"seed": 3, **given}
            self.assertIsNone(self.s.fixed("generate", args))
            self.assertEqual(args, {"seed": 3, "prompt": "A toy dinosaur."})
        self.assertIn("prompt is fixed", self.s.fixed("generate", {"prompt": "A realistic T-rex."}))

    def test_a_worker_job_as_written_is_refused_where_the_prompts_are_fixed(self):
        """A job's prompt is not checked against the session's fixed prompts, so job is refused there."""
        res = self.s.run_tool("job", {"spec": {"kind": "repair", "source": "take", "start": 5, "prompt": "A T-rex.",
                                               "mask": {"box": [0, 0, 1, 1]}}})
        self.assertIn("prompts are fixed", res["error"])

    def test_a_flowedit_renders_under_the_looks_prompt(self):
        args = {"source": "pass", "edits": [], "prompt": "A toy dinosaur, its engine on fire."}
        self.assertIsNone(self.s.fixed("flowedit", args))
        self.assertEqual(args, {"source": "pass", "edits": [], "prompt_file": self.look})
        self.assertIn("prompt is fixed", self.s.fixed("flowedit", {"source": "pass", "prompt": "A toy dinosaur."}))
        args = {"source": "take", "prompt": "A toy dinosaur."}
        self.assertIsNone(self.s.fixed("branch", args))                 # the edit's prompt, not the looks'
        self.assertEqual(args["prompt_file"], self.path)


def turn(*calls):
    """A model turn calling tools: (name, arguments) pairs."""
    return {"choices": [{"message": {"content": "", "tool_calls": [
        {"id": f"c{k}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        for k, (name, args) in enumerate(calls)]}}]}


PLANNED = ("plan", {"steps": [{"step": "probe the mirror (branch, stop 4)", "status": "in_progress"}]})
CLOSED = ("plan", {"steps": [{"step": "probe the mirror (branch, stop 4)", "status": "done", "result": "r1: swapped"}]})


class OnATake(InHome):
    """freedirector agent --take: the brief is the user's request, sent as their message; the session's part of the system
    prompt is the runner's; a new take is the agent's to choose; a render waits for a plan and finish for its steps
    closed; --max-renders refuses a render past the cap, counted again when the session goes on; finish names one of
    the session's renders, written to outcome.json."""

    def setUp(self):
        super().setUp()
        self.folder = os.path.join(HOME, "agents", self.id().rsplit(".", 1)[-1])      # a session of its own
        os.makedirs(os.path.join(HOME, "runs", "jobs", "take1"), exist_ok=True)
        with open(os.path.join(HOME, "runs", "jobs", "take1", "record.json"), "w") as fh:
            fh.write("{}")
        self.request = os.path.join(HOME, "request.md")
        with open(self.request, "w") as fh:
            fh.write("Swap the couple in the first shot, as in a mirror.\n")
        self.ids = iter(f"r{k}" for k in range(1, 20))

    def session(self, turns, *options, chain=None, checked=None, turn_s=0):
        """Run freedirector agent with the model's turns given (`chain`: what a chain's call returns, `checked` what check_final
        returns, or does given its arguments and timeout; `turn_s`: the seconds each model turn takes, on a clock of
        the test's own); when they run out the container stops (no end is written) and the outcome is None."""
        sent, clock = [], [time.time()]
        self.final_checks = []

        def complete(a, messages, tools):
            sent.append((json.loads(json.dumps(messages)), [t["function"]["name"] for t in tools]))
            clock[0] += turn_s
            if not turns:
                raise SystemExit("the container stopped")
            if isinstance(turns[0], Exception):
                raise turns.pop(0)
            return turns.pop(0)

        def call_tool_cli(name, args, program, dry, folder, timeout=None):
            if name == "check_final":
                self.final_checks.append((args, program))
                return checked(args, timeout) if callable(checked) else dict(checked or {"unchecked": "a stand-in"})
            return dict(chain) if name in agent.chains.CHAINS else {"job": next(self.ids)}
        timed = mock.patch.object(agent.time, "time", lambda: clock[0]) if turn_s else contextlib.nullcontext()
        with mock.patch.object(agent, "complete", complete), mock.patch.object(agent, "call_tool_cli", call_tool_cli), timed, \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                agent.main([self.folder, self.request, "--model", "m", "--base-url", LOCAL, "--take", "take1", *options])
            except SystemExit as e:
                if str(e) != "the container stopped":
                    raise
                return sent, None
        with open(os.path.join(self.folder, "outcome.json")) as fh:
            return sent, json.load(fh)

    def test_the_request_is_the_users_message_and_the_session_the_runners(self):
        sent, outcome = self.session([turn(("finish", {"report": "nothing to do"}))])
        (messages, tools), = sent
        self.assertEqual(messages[1], {"role": "user", "content": "Swap the couple in the first shot, as in a mirror."})
        self.assertIn("The take to edit is `take1`", messages[0]["content"])
        self.assertIn(f"Your folder is `{self.folder}`", messages[0]["content"])
        self.assertNotIn("renders (each generate", messages[0]["content"])           # no cap given
        self.assertEqual((outcome["ended"], outcome["final_run"], outcome["renders"]), ("finish", None, []))
        with self.assertRaisesRegex(SystemExit, "no job take2"):
            agent.main([self.folder, self.request, "--model", "m", "--base-url", LOCAL, "--take", "take2"])

    def test_recipes_filter_search_and_actions_by_take_origin(self):
        from freedirector.harness import client
        root = self.folder
        for origin in ("imported", "generated", "unknown"):
            self.folder = os.path.join(root, origin)
            error = ToolError("unavailable") if origin == "unknown" else None
            with self.subTest(origin=origin), \
                    mock.patch.object(client, "record", return_value={"job": "take1"}, side_effect=error), \
                    mock.patch("freedirector.harness.rendering.film._import_record", return_value={} if origin == "imported" else None):
                sent, outcome = self.session([
                    turn(("edit_recipe", {"raw": True, "query": "keyframes"})),
                    turn(("edit_recipe", {"query": "story_beats"})),
                    turn(("edit_recipe", {"query": "latent_object"})),
                    turn(("finish", {"report": "Inspected the available methods."})),
                ], "--finish-edit")
                found, story, latent = [json.loads(m["content"]) for m in sent[-1][0] if m["role"] == "tool"]
                self.assertNotIn("shot_survey", json.dumps(found))
                self.assertEqual(story["origin"], origin)
                self.assertEqual(bool(story["recipes"]), origin == "imported")
                self.assertEqual(bool(latent["recipes"]), origin == "generated")
                if origin == "imported":
                    card = story["recipes"]["story_beats"]
                    self.assertNotIn("direct", card)
                    self.assertEqual(card["tool_call"], dict(recipe="story_beats", args={}))
                self.assertFalse(outcome["renders"])

    def test_take_recipe_reads_the_actual_origin_without_rendering(self):
        with open(os.path.join(HOME, "runs", "jobs", "take1", "record.json"), "w") as fh:
            json.dump({"job": {"id": "take1", "kind": "generate"}}, fh)
        from freedirector.harness import client
        with mock.patch.object(client, "JOBS", os.path.join(HOME, "runs", "jobs")):
            sent, outcome = self.session([turn(("edit_recipe", {"query": "remove an object"})),
                                          turn(("finish", {"report": "Planned only."}))], "--finish-edit")
        self.assertIn("edit_recipe", sent[0][1])
        self.assertIn("latent_object", sent[0][0][0]["content"])
        self.assertIn("keep_audio=true", sent[0][0][0]["content"])
        self.assertIn("export_video with layer_video", sent[0][0][0]["content"])
        response = json.loads(next(m["content"] for m in sent[-1][0] if m["role"] == "tool"))
        self.assertEqual(response["origin"], "generated")
        self.assertIn("latent_remove", response["recipes"])
        self.assertEqual(outcome["renders"], [])

    def test_turn_budget_leaves_the_choice_of_delivery_and_tools_to_the_editor(self):
        sent, outcome = self.session([turn(("edit_recipe", {"query": "inspect"})) for _ in range(4)] +
                                     [turn(("finish", {"report": "Inspection only."}))], "--max-turns", "5")
        notices = [m["content"] for m in sent[-1][0] if m["role"] == "user"
                   and m["content"].startswith("Session budget update")]
        self.assertEqual(len(notices), 2)
        self.assertIn("Four replies", notices[0])
        self.assertIn("last reply", notices[1])
        self.assertEqual(sent[0][1], sent[-1][1])
        self.assertEqual(outcome["ended"], "finish")

    def test_take_discovers_tools_without_expanding_or_enabling_hidden_actions(self):
        sent, _ = self.session([turn(("edit_recipe", {"raw": True, "query": "latent state"})),
                                turn(("tool_call", {"name": "branch"})),
                                turn(("tool_call", {"name": "layer_remove"})),
                                turn(("tool_call", {"name": "branch", "args": {"source": "take1"}})),
                                turn(("finish", {"report": "Inspection only."}))])
        tools = sent[0][1]
        self.assertTrue({"edit_recipe", "tool_call", "plan", "guide", "frames"} <= set(tools))
        self.assertNotIn("branch", tools)
        answers = [json.loads(m["content"]) for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn("branch", answers[0])
        self.assertEqual(answers[1]["name"], "branch")
        self.assertIn("error", answers[2])
        self.assertIn("plan", answers[3]["error"])

    def test_a_render_waits_for_a_plan_and_finish_for_its_steps_closed(self):
        branch = ("branch", {"source": "take1", "edits": []})
        two = {"steps": [{"step": "a", "status": "in_progress"}, {"step": "b", "status": "in_progress"}]}
        unsaid = {"steps": [{"step": "find the shot (find_shots)", "status": "done"}]}
        sent, outcome = self.session([turn(branch), turn(("plan", {"steps": []})), turn(branch), turn(("plan", two)),
                                      turn(("plan", unsaid)), turn(PLANNED), turn(branch),
                                      turn(("finish", {"report": "r"})), turn(CLOSED),
                                      turn(("finish", {"report": "one pass", "final_run": "r1"}))])
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn("write your plan first", results[0])
        self.assertIn("plan: $.steps: needs at least 1 items. Its form: plan(steps)", results[1])
        self.assertIn("write your plan first", results[2])                  # an empty plan opens no gate
        self.assertIn("one step in_progress at a time", results[3])
        self.assertIn("steps [1] are closed without a result", results[4])
        self.assertIn('"next": "probe the mirror (branch, stop 4)"', results[5])
        self.assertIn('"job": "r1"', results[6])
        self.assertIn("your plan has 1 open steps (the first: probe the mirror", results[7])
        with open(os.path.join(self.folder, "plan.md")) as fh:
            self.assertEqual(fh.read(), "- [x] probe the mirror (branch, stop 4) (r1: swapped)\n")
        self.assertEqual((outcome["ended"], outcome["final_run"], outcome["renders"]), ("finish", "r1", ["r1"]))

    def test_an_argument_a_tool_has_not_is_refused_naming_the_one_meant(self):
        sent, outcome = self.session([turn(PLANNED), turn(("branch", {"source": "take1", "edits": []})),
                                      turn(CLOSED), turn(("finish", {"report": "one pass", "run": "r1"})),
                                      turn(("finish", {"report": "one pass", "final_run": "r1"}))])
        refused = [m["content"] for m in sent[-1][0] if m["role"] == "tool"][-1]
        self.assertIn("finish: $: unknown parameter 'run' (did you mean 'final_run'? allowed: report, final_run)",
                      refused)
        self.assertEqual((outcome["ended"], outcome["final_run"], outcome["renders"]), ("finish", "r1", ["r1"]))
        with self.assertRaisesRegex(ToolError, r"branch: \$: unknown parameter 'edit' \(did you mean 'edits'\?"):
            registry.call("branch", {"source": "take1", "edit": []}, dry_run=True)

    def test_a_call_that_does_not_fit_its_tool_is_told_what_is_wrong_and_the_tool_s_form(self):

        with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", None), \
                mock.patch.object(landlock, "abi", lambda: 8):
            sent, _ = self.session([turn(("python", {"command": "ls"})), turn(("plan", {"steps": [{"status": "done"}]})),
                                    turn(("finish", {"report": None, "final_run": 3}))], "--code")
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn("python: $: missing 'code'; $: unknown parameter 'command' (did you mean 'code'? allowed: code). "
                      "Its form: python(code)", results[0])
        self.assertIn("plan: $.steps[0]: missing 'step'. Its form: plan(steps)", results[1])
        self.assertIn("finish: $: missing 'report'; $.final_run: expected string, got int. Its form: finish(report, "
                      "final_run=...)", results[2])
        with self.assertRaisesRegex(ToolError, r"^branch: \$: missing 'source'\. Its form: branch\(source, start=\.\.\."):
            registry.call("branch", {"prompt": "a dance"}, dry_run=True)

    def test_a_refused_model_call_ends_the_session_with_its_reason(self):
        refusal = 'HTTP 400: {"error": {"message": "data_inspection_failed"}}'
        with self.assertRaisesRegex(SystemExit, "^model call refused: HTTP 400: "):
            self.session([turn(PLANNED), turn(("branch", {"source": "take1", "edits": []})), agent.Refused(refusal)])
        with open(os.path.join(self.folder, "outcome.json")) as fh:
            outcome = json.load(fh)
        with open(os.path.join(self.folder, "report.md")) as fh:
            report = fh.read()
        with open(os.path.join(self.folder, "transcript.jsonl")) as fh:
            end = json.loads(fh.readlines()[-1])
        self.assertEqual((outcome["ended"], outcome["reason"], outcome["final_run"], outcome["renders"]),
                         ("model call refused", refusal, None, ["r1"]))
        self.assertEqual(report, f"(no report: the session ended: model call refused, {refusal})\n")
        self.assertEqual((end["role"], end["ended"], end["reason"]), ("end", "model call refused", refusal))

    def test_at_the_time_limit_the_model_has_a_last_turn_to_finish(self):
        branch = ("branch", {"source": "take1", "edits": []})
        sent, outcome = self.session([turn(PLANNED), turn(branch),
                                      turn(("finish", {"report": "one pass", "final_run": "r1"}))],
                                     "--max-hours", "1", turn_s=1700)
        self.assertGreater(len(sent[1][1]), 1)
        self.assertEqual(sent[2][1], ["finish"])
        self.assertEqual(sent[2][0][-1], {"role": "user", "content": agent.TIME_UP.format(renders="r1")})
        self.assertEqual((outcome["ended"], outcome["final_run"], outcome["renders"]), ("time limit", "r1", ["r1"]))

    def test_the_last_turn_comes_early_enough_for_the_final_check(self):

        branch = ("branch", {"source": "take1", "edits": []})
        sent, outcome = self.session([turn(PLANNED), turn(branch),
                                      turn(("finish", {"report": "one pass", "final_run": "r1"}))],
                                     "--max-hours", "1", turn_s=1600)
        self.assertEqual([offered == ["finish"] for _, offered in sent], [False, False, True])
        late = {"unchecked": "no time was left of the session's hours (--max-hours) for check_final"}
        self.assertEqual((outcome["ended"], self.final_checks, outcome["final_check"]), ("time limit", [], late))

    def test_the_final_check_runs_in_what_is_left_of_the_hours_and_the_report_is_written_before_it(self):

        seen = []

        def check(args, timeout):
            with open(os.path.join(self.folder, "outcome.json")) as fh:
                seen.append((round(timeout), json.load(fh)["final_check"]))
            raise subprocess.TimeoutExpired("freedirector call check_final", timeout)
        branch = ("branch", {"source": "take1", "edits": []})
        sent, outcome = self.session([turn(PLANNED), turn(branch), turn(CLOSED),
                                      turn(("finish", {"report": "one pass", "final_run": "r1"}))],
                                     "--max-hours", "1", checked=check, turn_s=500)
        stopped = {"unchecked": "the session stopped before its final check ended"}
        late = {"unchecked": "check_final took longer than the 1600 s left of the session's hours (--max-hours)"}
        self.assertEqual((seen, outcome["ended"], outcome["final_check"]), ([(1600, stopped)], "finish", late))
        with open(os.path.join(self.folder, "report.md")) as fh:
            self.assertEqual(fh.read(), "one pass" + agent.checked_line(late))

    def test_a_short_session_keeps_normal_turns_for_most_of_its_hours(self):

        branch = ("branch", {"source": "take1", "edits": []})
        finish = ("finish", {"report": "one pass", "final_run": "r1"})

        def check(args, timeout):                                   # a stand-in saying the time it was given
            return {"unchecked": f"{timeout:.0f} s were left"}
        for hours, turn_s, renders, left in (("0.3", 100, 7, 80), (str(10 / 60), 50, 8, 50)):
            self.folder = os.path.join(HOME, "agents", f"short_{turn_s}")                  # a session each,
            self.ids = iter(f"r{k}" for k in range(1, 20))                                   # its renders r1, r2, ...
            turns = [turn(PLANNED)] + [turn(branch) for _ in range(renders)] + [turn(CLOSED), turn(finish)]
            with self.subTest(hours=hours):
                sent, outcome = self.session(turns, "--max-hours", hours, checked=check, turn_s=turn_s)
                self.assertEqual([offered == ["finish"] for _, offered in sent], [False] * (renders + 2) + [True])
                self.assertEqual((outcome["ended"], outcome["final_run"], outcome["final_check"]),
                                 ("time limit", "r1", {"unchecked": f"{left} s were left"}))

    def test_a_finish_that_keeps_no_run_says_so(self):
        self.session([turn(("finish", {"report": "nothing to keep"}))])
        with open(os.path.join(self.folder, "transcript.jsonl")) as fh:
            records = [json.loads(line) for line in fh]
        finish, end = [r for r in records if r["role"] == "tool"][-1], records[-1]
        self.assertIn('"note": "no final run is recorded"', finish["content"])
        self.assertEqual((end["role"], end["ended"], end["final_run"]), ("end", "finish", None))

    def test_a_worker_job_as_written_counts_by_its_kind_one_from_noise_too(self):

        analyze = ("job", {"spec": {"kind": "analyze", "source": "take1"}})
        repair = ("job", {"spec": json.dumps({"kind": "repair", "source": "take1", "mask": {"box": [0, 0, 1, 1]}})})
        noise = ("job", {"spec": {"kind": "generate", "prompt": "A dog on a lawn."}})
        sent, outcome = self.session([turn(PLANNED), turn(analyze), turn(repair), turn(noise), turn(repair),
                                      turn(CLOSED), turn(("finish", {"report": "a new take", "final_run": "r3"}))],
                                     "--max-renders", "2")
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn("job", sent[0][1])
        self.assertIn('"job": "r1"', results[1])
        self.assertIn('"job": "r2"', results[2])
        self.assertIn('"job": "r3"', results[3])
        self.assertIn("renders are spent (r2, r3)", results[4])
        self.assertEqual((outcome["final_run"], outcome["renders"]), ("r3", ["r2", "r3"]))

    def test_a_new_take_is_the_agents_to_choose_and_counts(self):

        new = ("generate", {"prompt": "A dog on a lawn.", "seed": 3})
        sent, outcome = self.session([turn(PLANNED), turn(new), turn(new), turn(CLOSED),
                                      turn(("finish", {"report": "a new take", "final_run": "r1"}))],
                                     "--max-renders", "1")
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn("generate", sent[0][1])
        self.assertIn('"job": "r1"', results[1])
        self.assertIn("renders are spent (r1)", results[2])
        self.assertEqual((outcome["final_run"], outcome["renders"]), ("r1", ["r1"]))

    def test_the_final_run_is_checked_at_finish_and_an_unchecked_one_says_so(self):

        new = ("generate", {"prompt": "A dog on a lawn.", "seed": 3})
        done = turn(("finish", {"report": "The people and their moves held.\n", "final_run": "r1"}))
        _, outcome = self.session([turn(PLANNED), turn(new), turn(CLOSED), done],
                                  checked={"unchecked": "its request names no words to check its look against"})
        with open(os.path.join(self.folder, "report.md")) as fh:
            report = fh.read()
        self.assertEqual(self.final_checks, [({"final": "r1", "program": os.path.join(self.folder, "program.json"),
                                               "take": "take1"}, os.path.join(self.folder, "program.json"))])
        self.assertEqual(outcome["final_check"], {"unchecked": "its request names no words to check its look against"})
        self.assertEqual(report.splitlines()[-1], "The harness's check of the final run: unchecked (its request names "
                                                  "no words to check its look against).")
        failed = {"request": "branch", "job": "r2", "met": False,
                  "checks": {"final": {"met": False, "look_met": False, "motion": {"met": True}}}}
        self.folder += "_failed"
        _, outcome = self.session([turn(PLANNED), turn(new), turn(CLOSED),
                                   turn(("finish", {"report": "held", "final_run": "r2"}))], checked=failed)
        with open(os.path.join(self.folder, "report.md")) as fh:
            self.assertEqual(fh.read(), "held\nThe harness's check of the final run (branch): not met: final not met "
                                        "(look not met, motion met).\n")
        self.assertFalse(outcome["final_check"]["met"])
        self.assertTrue(agent.checked_line(dict(failed, unseen="which runs and seconds it is made of")).endswith(
            "(look not met, motion met); it could not see which runs and seconds it is made of.\n"))
        self.folder += "_none"
        _, outcome = self.session([turn(("finish", {"report": "nothing to do"}))])
        self.assertEqual((self.final_checks, "final_check" in outcome), ([], False))

    def test_a_session_that_writes_code_runs_it_in_its_sandbox_under_the_sessions_rules(self):
        """--code: the python tool beside plan, guide and finish; the API of its level in the system prompt; each
        run gets the plan gate, the cap and the renders so far; its renders are the session's, the calls it left
        waiting for the agent's decision are said, and its frames are shown; the sandbox is closed at the end."""
        from freedirector.edit import sandbox
        image = self.folder + "_frames.png"
        Image.new("RGB", (8, 8)).save(image)
        seen = {"rules": []}

        class Stand:
            def __init__(self, folder, scratch, level, drop_env=()):
                seen["level"] = level

            def run(self, code, rules, timeout):
                seen["rules"].append(rules)
                return {"stdout": f"ran {code}\n", "error": None, "images": [image], "renders": ["r1"], "landlock": 6,
                        "waiting": ["remove: nothing rendered: its grounding waits"] if code == "a" else []}

            def close(self):
                seen["closed"] = True
        turns = [turn(("python", {"code": "a"})), turn(PLANNED), turn(("python", {"code": "b"})), turn(CLOSED),
                 turn(("finish", {"report": "done", "final_run": "r1"}))]
        with mock.patch.object(sandbox, "Sandbox", Stand), mock.patch.object(landlock, "abi", lambda: 8):
            sent, outcome = self.session(turns, "--code", "--api-level", "actions", "--max-renders", "3")
        system, tools = sent[0][0][0]["content"], sent[0][1]
        self.assertEqual(set(tools), {"python", "plan", "guide", "finish"})
        self.assertIn("# Editing a take by writing code", system)
        self.assertIn('The take to edit is `take1`: `take = open_take("take1")`', system)
        self.assertIn("### remove(", system)
        self.assertNotIn("### batch(", system)                       # the actions level
        self.assertEqual([(r["needs_plan"], r["max_renders"], r["renders"]) for r in seen["rules"]],
                         [(True, 3, []), (False, 3, ["r1"])])
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn('"renders": ["r1"]', results[0])
        self.assertIn('"waiting": ["remove: nothing rendered: its grounding waits"]', results[0])
        self.assertNotIn("renders", results[2])                       # r1 is already the session's
        self.assertNotIn("waiting", results[2])
        self.assertEqual((seen["level"], seen["closed"], outcome["renders"], outcome["final_run"]),
                         ("actions", True, ["r1"], "r1"))
        self.assertIn("image_url", json.dumps(sent[1][0][-1]))         # the frames the code showed, next turn
        with self.assertRaisesRegex(SystemExit, "--code edits a take"):
            agent.main([self.folder + "x", self.request, "--model", "m", "--base-url", LOCAL, "--code"])

    def test_a_session_that_writes_code_gets_every_level_unless_told(self):

        from freedirector.edit import sandbox
        seen = {}

        class Stand:
            def __init__(self, folder, scratch, level, drop_env=()):
                seen["level"] = level

            def run(self, code, rules, timeout):
                return {"stdout": "", "error": None, "images": [], "renders": [], "landlock": 6}

            def close(self):
                pass
        with mock.patch.object(sandbox, "Sandbox", Stand), mock.patch.object(landlock, "abi", lambda: 8):
            sent, _ = self.session([turn(("python", {"code": "a"}))], "--code")
        system = " ".join(sent[0][0][0]["content"].split())
        self.assertEqual(seen["level"], "pixels")
        for name in ("tool", "job", "read_frames", "write_video"):
            self.assertIn(f"### {name}(", system)
        self.assertIn("Every level of the editing API above is yours: start in words, and use any level, or a method "
                      "of your own that combines them, whenever the request needs it.", system)

    def test_in_a_session_that_writes_code_its_model_judges_what_ground_finds(self):

        from freedirector.edit import sandbox
        seen = []

        class Stand:
            def __init__(self, folder, scratch, level, drop_env=()):
                pass

            def run(self, code, rules, timeout):
                seen.append(rules)
                return {"stdout": "", "error": None, "images": [], "renders": [], "landlock": 6}

            def close(self):
                pass
        with mock.patch.object(sandbox, "Sandbox", Stand), mock.patch.object(landlock, "abi", lambda: 8):
            self.session([turn(("python", {"code": "g = take.ground('the cone')"}))], "--code")
        self.assertEqual(seen[0]["judge"], "agent")

    def test_what_the_sandbox_left_out_of_its_answer_is_told(self):
        from freedirector.edit import sandbox
        note = "calls[0].arguments.ref is left out of the answer: a function, which JSON cannot hold (<function take"

        class Stand:
            def __init__(self, folder, scratch, level, drop_env=()):
                pass

            def run(self, code, rules, timeout):
                return {"stdout": "", "error": None, "images": [], "renders": [], "landlock": 6, "notes": [note]}

            def close(self):
                pass
        with mock.patch.object(sandbox, "Sandbox", Stand), mock.patch.object(landlock, "abi", lambda: 8):
            sent, _ = self.session([turn(("python", {"code": "show(run7, ref=take)"}))], "--code")
        self.assertIn(json.dumps({"notes": [note]}), [m["content"] for m in sent[-1][0] if m["role"] == "tool"][0])

    def test_the_renders_a_stopped_or_ended_run_of_code_queued_stay_the_sessions(self):

        from freedirector.edit import sandbox
        program, seen = os.path.join(self.folder, "program.json"), []
        queues = {"a": [{"job": "rp_draft", "kind": "import"}, {"job": "rp_p1", "kind": "repair"}],
                  "b": [{"job": "g1", "kind": "generate"}], "c": [], "close": [{"job": "rp_p2", "kind": "repair"}]}

        def queue(jobs):            # as the program's trace writes them, in the sandbox or on a resident server
            held = []
            if os.path.exists(program):
                with open(program) as fh:
                    held = json.load(fh)["jobs"]
            with open(program, "w") as fh:
                json.dump({"program": [], "jobs": held + jobs}, fh)

        class Stand:
            def __init__(self, folder, scratch, level, drop_env=()):
                pass

            def run(self, code, rules, timeout):
                seen.append(rules["renders"])
                queue(queues[code])
                return {"stdout": "", "error": None, "images": [], "renders": list(rules["renders"]), "landlock": 6}

            def close(self):
                queue(queues["close"])
        turns = [turn(("python", {"code": code})) for code in "abc"] + [turn(("finish", {"report": "r"}))]
        with mock.patch.object(sandbox, "Sandbox", Stand), mock.patch.object(landlock, "abi", lambda: 8):
            sent, outcome = self.session(turns, "--code", "--max-renders", "3")
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertEqual(seen, [[], ["rp_p1"], ["rp_p1", "g1"]])
        self.assertIn('"renders": ["rp_p1"]', results[0])
        self.assertIn('"renders": ["g1"]', results[1])
        self.assertNotIn("renders", results[2])
        self.assertEqual(outcome["renders"], ["rp_p1", "g1", "rp_p2"])

    def test_code_is_refused_where_no_landlock_keeps_it_from_the_keys_file(self):
        """Before any of it runs (without Landlock, generated Python is unconfined), and again if the sandbox says
        it applied none — unconditionally, whether api_key_file is set or empty."""
        from freedirector.edit import sandbox
        ran, dropped = [], []

        class Bare:
            def __init__(self, folder, scratch, level, drop_env=()):
                dropped.append(drop_env)

            def run(self, code, rules, timeout):
                ran.append(code)
                return {"stdout": "", "error": None, "images": [], "renders": [], "landlock": 0}

            def close(self):
                pass
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=0,
                                                api_key_file="/k", api_key_env="MY_AUTH", api_level="edits", max_hours=1))
        with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", None):
            for key_file in ("/k", ""):
                s.a.api_key_file = key_file
                with mock.patch.object(sandbox, "Sandbox", Bare), mock.patch.object(landlock, "abi", lambda: 0):
                    self.assertIn("no Landlock", s.run_code(f"print({key_file!r}, 0)")["error"])
                self.assertIsNone(s.sandbox)
                with mock.patch.object(sandbox, "Sandbox", Bare), mock.patch.object(landlock, "abi", lambda: 8):
                    self.assertIn("no Landlock", s.run_code(f"print({key_file!r}, 8)")["error"])
                self.assertIsNone(s.sandbox)
        self.assertEqual(ran, ["print('/k', 8)", "print('', 8)"])
        self.assertEqual(dropped, [("MY_AUTH",), ("MY_AUTH",)])

    def test_code_fails_fast_at_startup_before_creating_session_or_calling_model(self):
        from freedirector.clients import serve
        for label, abi_val, server, health, needle in (
            ("abi0", 0, None, None, "Landlock ABI >= 4"),
            ("abi3", 3, None, None, "Landlock ABI >= 4"),
            ("auth_server", 8, "http://127.0.0.1:1920", {"confined": True, "auth": True}, "FREEDIRECTOR_API_KEY"),
        ):
            with self.subTest(case=label):
                folder = os.path.join(HOME, "agents", f"failfast_{label}")
                self.assertFalse(os.path.exists(folder))
                remote_ctx = (
                    mock.patch.object(serve, "remote", lambda s, r, req=None, timeout=None: health)
                    if server else contextlib.nullcontext()
                )
                with mock.patch.object(agent, "complete", side_effect=AssertionError("complete called")) as comp, \
                        mock.patch.object(agent.ENV.HARNESS_SERVER, "value", server), \
                        mock.patch.object(agent.ENV.API_KEY, "value", None), \
                        mock.patch.object(landlock, "abi", lambda v=abi_val: v), \
                        remote_ctx:
                    with self.assertRaises(SystemExit) as stop:
                        agent.main([folder, self.request, "--model", "m", "--base-url", LOCAL,
                                    "--take", "take1", "--code"])
                self.assertIn(needle, str(stop.exception))
                comp.assert_not_called()
                self.assertFalse(os.path.exists(folder))

        # OpenRouter default --effort max must refuse before calling top_effort() over the network.
        folder = os.path.join(HOME, "agents", "failfast_openrouter")
        self.assertFalse(os.path.exists(folder))
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-key"}), \
                mock.patch.object(agent, "top_effort", side_effect=AssertionError("top_effort called")) as top, \
                mock.patch.object(agent, "complete", side_effect=AssertionError("complete called")) as comp, \
                mock.patch.object(agent.ENV.HARNESS_SERVER, "value", None), \
                mock.patch.object(landlock, "abi", lambda: 0):
            with self.assertRaises(SystemExit) as stop:
                agent.main([folder, self.request, "--model", "m", "--take", "take1", "--code"])
        self.assertIn("Landlock ABI >= 4", str(stop.exception))
        top.assert_not_called()
        comp.assert_not_called()
        self.assertFalse(os.path.exists(folder))

    def test_run_code_enforces_strict_landlock_abi_and_handles_transport_errors(self):
        from freedirector.edit import sandbox
        os.makedirs(self.folder, exist_ok=True)
        img = os.path.join(self.folder, "shot.png")
        Image.new("RGB", (4, 4)).save(img)
        clip = os.path.join(self.folder, "clip.mp4")
        open(clip, "w").close()
        closed = []

        def make_box(payload):
            class Box:
                def __init__(self, folder, scratch, level, drop_env=()):
                    pass

                def run(self, code, rules, timeout):
                    return dict(payload)

                def close(self):
                    closed.append(True)
            return Box

        bad_payloads = (
            ("abi0", {"stdout": "x", "error": None, "images": [img], "renders": ["r1"], "made": [clip],
                      "calls": [{"tool": "branch", "made": [clip]}], "landlock": 0}),
            ("abi3", {"stdout": "x", "error": None, "images": [img], "renders": ["r1"], "made": [clip],
                      "calls": [{"tool": "branch", "made": [clip]}], "landlock": 3}),
            ("none", {"stdout": "x", "error": None, "images": [img], "renders": ["r1"], "made": [clip],
                      "calls": [{"tool": "branch", "made": [clip]}], "landlock": None}),
            ("false", {"stdout": "x", "error": None, "images": [img], "renders": ["r1"], "made": [clip],
                       "calls": [{"tool": "branch", "made": [clip]}], "landlock": False}),
            ("true", {"stdout": "x", "error": None, "images": [img], "renders": ["r1"], "made": [clip],
                      "calls": [{"tool": "branch", "made": [clip]}], "landlock": True}),
            ("missing", {"stdout": "x", "error": None, "images": [img], "renders": ["r1"], "made": [clip],
                         "calls": [{"tool": "branch", "made": [clip]}]}),
        )
        for label, payload in bad_payloads:
            with self.subTest(bad=label):
                closed.clear()
                s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                        prompt_file="", look_prompt_file="", docs=agent.DOCS,
                                                        max_renders=0, api_key_file="", api_level="edits", max_hours=1))
                with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", None), \
                        mock.patch.object(sandbox, "Sandbox", make_box(payload)), \
                        mock.patch.object(landlock, "abi", lambda: 8):
                    res = s.run_code("print(1)")
                self.assertEqual(res, {"error": agent.NO_LANDLOCK})
                self.assertIsNone(s.sandbox)
                self.assertEqual(closed, [True])
                self.assertEqual((s.jobs, s.made, s.images), ([], set(), []))
                self.assertFalse(os.path.exists(os.path.join(self.folder, "calls.jsonl")))

        for err_val, expected in (("boom", "boom"), (None, "the sandbox stopped unexpectedly")):
            with self.subTest(transport_error=err_val):
                closed.clear()
                s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                        prompt_file="", look_prompt_file="", docs=agent.DOCS,
                                                        max_renders=0, api_key_file="", api_level="edits", max_hours=1))
                payload = {"stdout": "", "error": err_val, "transport_error": True, "images": [img],
                           "renders": ["r1"], "made": [clip], "calls": [{"tool": "branch"}], "landlock": None}
                with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", None), \
                        mock.patch.object(sandbox, "Sandbox", make_box(payload)), \
                        mock.patch.object(landlock, "abi", lambda: 8):
                    res = s.run_code("print(1)")
                self.assertEqual(res, {"error": expected})
                self.assertNotIn("Landlock", res["error"])
                self.assertIsNone(s.sandbox)
                self.assertEqual(closed, [True])
                self.assertEqual((s.jobs, s.made, s.images), ([], set(), []))
                self.assertFalse(os.path.exists(os.path.join(self.folder, "calls.jsonl")))

        # A worker that queued a render before dying must still count toward self.jobs and report it.
        from freedirector.harness import program
        closed.clear()
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS,
                                                max_renders=1, api_key_file="", api_level="edits", max_hours=1))
        payload = {"stdout": "", "error": "stopped after 60s", "transport_error": True, "images": [],
                   "renders": [], "made": [], "calls": [], "landlock": None}
        with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", None), \
                mock.patch.object(sandbox, "Sandbox", make_box(payload)), \
                mock.patch.object(landlock, "abi", lambda: 8), \
                mock.patch.object(program, "queued", return_value=[{"job": "r_timeout", "kind": "branch"}]):
            res = s.run_code("branch(...)")
        self.assertEqual(res, {"error": "stopped after 60s", "renders": ["r_timeout"]})
        self.assertEqual(s.jobs, ["r_timeout"])
        self.assertIsNone(s.sandbox)
        self.assertEqual(closed, [True])

    def test_the_calls_the_code_made_are_kept_in_calls_jsonl(self):
        """Dry runs are not traced into program.json; calls.jsonl keeps every call the code made, for a planning session's score
        and a reader."""
        from freedirector.edit import sandbox

        class Bare:
            def __init__(self, folder, scratch, level, drop_env=()):
                pass

            def run(self, code, rules, timeout):
                return {"stdout": "", "error": None, "images": [], "renders": [], "landlock": 8,
                        "calls": [{"tool": "branch", "arguments": {"source": "take1"}, "dry_run": True}]}

            def close(self):
                pass
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=0,
                                                api_key_file="", api_level="edits", max_hours=1))
        with mock.patch.object(sandbox, "Sandbox", Bare), mock.patch.object(landlock, "abi", lambda: 8):
            s.run_code("print(1)")
            s.run_code("print(2)")
        with open(os.path.join(self.folder, "calls.jsonl")) as fh:
            kept = [json.loads(line) for line in fh]
        self.assertEqual([(c["tool"], c["arguments"], c["dry_run"]) for c in kept], [("branch", {"source": "take1"},
                                                                                     True)] * 2)

    def test_code_is_refused_against_a_harness_server_not_confined_to_the_home(self):
        from freedirector.clients import serve
        from freedirector.edit import sandbox

        class Bare:
            def __init__(self, folder, scratch, level, drop_env=()):
                pass

            def run(self, code, rules, timeout):
                return {"stdout": "", "error": None, "images": [], "renders": [], "landlock": 8}

            def close(self):
                pass
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=0,
                                                api_key_file="/k", api_level="edits", max_hours=1))
        with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", "http://127.0.0.1:1920"), \
                mock.patch.object(agent.ENV.API_KEY, "value", None), \
                mock.patch.object(sandbox, "Sandbox", Bare), \
                mock.patch.object(landlock, "abi", lambda: 8):
            for health in ({"ok": True, "confined": False}, {"ok": True}):
                with mock.patch.object(serve, "remote", lambda server, route, request=None, timeout=None: health):
                    self.assertIn("is not confined to the home (freedirector serve --confine)", s.run_code("print(1)")["error"])
            with mock.patch.object(serve, "remote", lambda server, route, request=None, timeout=None: {"confined": True}):
                self.assertNotIn("error", s.run_code("print(1)"))

    def test_code_is_refused_against_an_authenticated_harness_server(self):
        from freedirector.clients import serve
        from freedirector.edit import sandbox
        ran = []

        class Bare:
            def __init__(self, folder, scratch, level, drop_env=()):
                pass

            def run(self, code, rules, timeout):
                ran.append(code)
                return {"stdout": "", "error": None, "images": [], "renders": [], "landlock": 8}

            def close(self):
                pass
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=0,
                                                api_key_file="", api_level="edits", max_hours=1))
        with mock.patch.object(agent.ENV.HARNESS_SERVER, "value", "http://127.0.0.1:1920"), \
                mock.patch.object(sandbox, "Sandbox", Bare), \
                mock.patch.object(landlock, "abi", lambda: 8):
            with mock.patch.object(agent.ENV.API_KEY, "value", None), \
                    mock.patch.object(serve, "remote",
                                      lambda server, route, request=None, timeout=None: {"confined": True, "auth": True}):
                self.assertIn("FREEDIRECTOR_API_KEY", agent.unconfined_server())
                self.assertIn("FREEDIRECTOR_API_KEY", s.run_code("print(1)")["error"])
            with mock.patch.object(agent.ENV.API_KEY, "value", "k"), \
                    mock.patch.object(serve, "remote",
                                      lambda server, route, request=None, timeout=None: {"confined": True}):
                self.assertIn("FREEDIRECTOR_API_KEY", agent.unconfined_server())
                self.assertIn("FREEDIRECTOR_API_KEY", s.run_code("print(2)")["error"])
            self.assertEqual(ran, [])
            with mock.patch.object(agent.ENV.API_KEY, "value", "k"), \
                    mock.patch.object(serve, "remote",
                                      lambda server, route, request=None, timeout=None: {"confined": True, "auth": False}):
                self.assertIsNone(agent.unconfined_server())
                self.assertNotIn("error", s.run_code("print(3)"))
            s.close()
            with mock.patch.object(agent.ENV.API_KEY, "value", None), \
                    mock.patch.object(serve, "remote",
                                      lambda server, route, request=None, timeout=None: {"confined": True, "auth": False}):
                self.assertIsNone(agent.unconfined_server())
                self.assertNotIn("error", s.run_code("print(4)"))
        self.assertEqual(ran, ["print(3)", "print(4)"])

    def test_a_session_offered_no_render_may_finish_with_its_plan_open(self):

        offered, turns = [], [turn(PLANNED), turn(("finish", {"report": "planned"}))]

        def complete(a, messages, tools):
            offered.append({t["function"]["name"] for t in tools})
            return turns.pop(0)
        with mock.patch.object(agent, "complete", complete), contextlib.redirect_stdout(io.StringIO()):
            agent.main([self.folder, self.request, "--model", "m", "--base-url", LOCAL, "--tools",
                        "guide,read_file,write_file,plan"])
        with open(os.path.join(self.folder, "outcome.json")) as fh:
            self.assertEqual(json.load(fh)["ended"], "finish")
        self.assertEqual(offered[0], {"guide", "read_file", "write_file", "plan", "finish"})

    def test_a_session_that_only_plans_offers_no_job_and_finishes_with_its_steps_open(self):
        sent, outcome = self.session([turn(PLANNED), turn(("finish", {"report": "planned"}))], "--plan-only")
        (system, request), tools = sent[0][0][:2], sent[0][1]
        self.assertIn("This session only plans", system["content"])
        self.assertEqual(request["content"], "Swap the couple in the first shot, as in a mirror.")
        self.assertLessEqual({"find_shots", "frames", "detect", "guide", "plan"}, set(tools))
        self.assertFalse(agent.QUEUED & set(tools))
        self.assertNotIn("make_mask", tools)                 # it takes a worker for a k-means mask
        self.assertEqual((outcome["ended"], outcome["renders"]), ("finish", []))
        with self.assertRaisesRegex(SystemExit, "give --take"):
            agent.main([self.folder, self.request, "--model", "m", "--base-url", LOCAL, "--plan-only"])

    def test_a_render_past_the_cap_is_refused_and_counted_again_when_the_session_goes_on(self):
        """A render past the cap is refused; a session whose container stopped goes on counting its renders from its
        transcript and keeps its plan; a session that ended is not taken up again."""
        branch = ("branch", {"source": "take1", "edits": []})
        sent, outcome = self.session([turn(PLANNED), turn(branch), turn(branch)], "--max-renders", "1")
        self.assertIn("This session has 1 renders", sent[0][0][0]["content"])
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn('"job": "r1"', results[1])
        self.assertIn("renders are spent (r1)", results[2])
        self.assertIsNone(outcome)                                  # stopped: no end written
        sent, outcome = self.session([turn(branch), turn(branch), turn(CLOSED),
                                      turn(("finish", {"report": "r", "final_run": "r9"})),
                                      turn(("finish", {"report": "two", "final_run": "r2"}))], "--max-renders", "2")
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn('"job": "r2"', results[-4])                   # the plan.json kept: no plan asked for again
        self.assertIn("renders are spent (r1, r2)", results[-3])    # r1 from the transcript, r2 made now
        self.assertIn("final_run r9 is none of this session's renders", results[-1])
        self.assertEqual((outcome["final_run"], outcome["renders"]), ("r2", ["r1", "r2"]))
        with self.assertRaisesRegex(SystemExit, "holds a session that has ended"):
            agent.main([self.folder, self.request, "--model", "m", "--base-url", LOCAL, "--take", "take1"])

    def test_a_chain_renders_as_the_session_does_and_its_take_job_may_end_it(self):
        """restyle_by_draft renders through its steps: it waits for a plan, needs a render
        left per seed, counts each repair it made (not its import), the same once the session goes on, and finish
        takes its chosen repair; a session offered only a chain can render."""
        chain = ("restyle_by_draft", {"source": "take1", "query": "white robe", "rgb": [0.6, 0.1, 0.1], "prompt": "p",
                                      "phrase": "a crimson robe", "seeds": [0, 1]})
        made = {"take": "/x/rb.mp4", "take_job": "rb_k4_n1", "calls": [
            {"tool": "draft_tint"}, {"tool": "import_video", "job": "rb_draft"}, {"tool": "repair", "job": "rb_k4"},
            {"tool": "composite"}, {"tool": "detect"}, {"tool": "repair", "job": "rb_k4_n1"}, {"tool": "composite"},
            {"tool": "detect"}]}
        many = (chain[0], dict(chain[1], seeds=[0, 1, 2, 3]))
        branch = ("branch", {"source": "take1", "edits": []})
        with mock.patch.object(agent.importlib.util, "find_spec", lambda name: mock.Mock()):   # offered as with OpenCV
            sent, outcome = self.session([turn(chain), turn(PLANNED), turn(many), turn(chain)], "--max-renders", "3",
                                         "--finish-edit", chain=made)
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn("write your plan first", results[0])
        self.assertIn("restyle_by_draft renders once per seed (4 here) and this session has 3 left", results[2])
        self.assertIn('"take_job": "rb_k4_n1"', results[3])
        self.assertIsNone(outcome)
        with mock.patch.object(agent.importlib.util, "find_spec", lambda name: mock.Mock()):
            sent, outcome = self.session([turn(branch), turn(branch), turn(CLOSED),
                                          turn(("finish", {"report": "crimson", "final_run": "rb_k4_n1"}))],
                                         "--max-renders", "3", "--finish-edit", chain=made)
        results = [m["content"] for m in sent[-1][0] if m["role"] == "tool"]
        self.assertIn('"job": "r1"', results[-3])
        self.assertIn("renders are spent (rb_k4, rb_k4_n1, r1)", results[-2])     # two from the transcript
        self.assertEqual((outcome["final_run"], outcome["renders"]), ("rb_k4_n1", ["rb_k4", "rb_k4_n1", "r1"]))
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, prompt_file="",
                                                look_prompt_file="", docs=agent.DOCS))
        s.allowed = {"plan", "remove_by_layers"}
        self.assertTrue(s.can_render())

    def test_finish_takes_a_file_a_layer_tool_made_from_one_of_the_sessions_renders(self):

        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, prompt_file="",
                                                look_prompt_file="", docs=agent.DOCS))
        s.jobs, s.allowed = ["branch_30b864cd07"], {"plan", "python", "finish"}
        os.makedirs(self.folder, exist_ok=True)
        made = []
        for name in ("branch_30b864cd07_1a2b3c4d.mp4", "composite_branch_30b864cd07_5e6f7a8b.mp4",
                     "branch_30b864cd0_9c0d1e2f.mp4"):
            made.append(os.path.join(self.folder, name))
            open(made[-1], "w").close()
        self.assertEqual([s.run_tool("finish", {"report": "r", "final_run": p}).get("ok") for p in made],
                         [True, True, None])
        missing = os.path.join(self.folder, "branch_30b864cd07_00000000.mp4")
        refused = s.run_tool("finish", {"report": "r", "final_run": missing})
        self.assertIn("none of this session's renders", refused["error"])
        self.assertEqual(s.final_run, made[1])

    def test_video_branch_rejects_a_missing_local_mask_before_submitting(self):
        from freedirector.harness import client
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=6,
                                                api_key_file=None, api_level="edits"))
        s.video = types.SimpleNamespace(controls={})
        s.allowed = {"branch"}
        bad = os.path.join(self.folder, "masks", "absent.pt}, ")
        args = dict(source="scene", edits=[dict(name="cloth", state_ops=[dict(type="renoise", mask=dict(file=bad))])])
        with mock.patch.object(client, "OUT", self.folder), mock.patch.object(agent, "call_tool_cli") as call_tool_cli:
            response = s.run_tool("branch", args)
            self.assertIn("mask_ref", response["error"])
            call_tool_cli.assert_not_called()

    def test_export_video_identifies_session_render_for_finish_without_admitting_another_path(self):
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=6,
                                                api_key_file=None, api_level="edits"))
        s.allowed = {"finish", "export_video"}
        s.jobs.append("edit")
        os.makedirs(self.folder, exist_ok=True)
        view = os.path.join(self.folder, "edited.mp4")
        open(view, "w").close()
        with mock.patch.object(agent, "call_tool_cli", return_value={"views": {"edited": {"path": view}}}):
            result = s.run_tool("export_video", {"edited": "edit"})
            self.assertEqual(result.get("finish_args"), {"final_run": "edit"})
            self.assertNotIn("finish_args", s.run_tool("export_video", {"edited": "other"}))
            self.assertNotIn("finish_args", s.run_tool("export_video", {"edited": "edit", "dry_run": True}))
        self.assertIn("error", s.run_tool("finish", dict(report="partial", final_run=view)))
        self.assertTrue(s.run_tool("finish", dict(report="partial", **result["finish_args"]))["ok"])

    def test_finish_maps_verified_latent_export_video_view_path_to_session_render_id(self):
        """verified same-session views.edited.path resolves to the canonical render job ID
        both live and on resume, while original/recon, unverified, missing, replaced, displaced/ambiguous, unrelated,
        and nonmatching-interval paths stay rejected."""
        args = types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                     prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=6,
                                     api_key_file=None, api_level="edits")
        s = agent.Session(args)
        s.allowed = {"finish", "export_video"}
        s.jobs.extend(["repair_1234abcd", "repair_second"])
        os.makedirs(self.folder, exist_ok=True)
        own_view = os.path.join(self.folder, "own_edited.mp4")
        orig_view = os.path.join(self.folder, "own_original.mp4")
        recon_view = os.path.join(self.folder, "own_recon.mp4")
        foreign_view = os.path.join(self.folder, "foreign_edited.mp4")
        short_view = os.path.join(self.folder, "short_edited.mp4")
        shared_view = os.path.join(self.folder, "shared_edited.mp4")
        for p, data in ((own_view, b"v1"), (orig_view, b"o"), (recon_view, b"r"),
                        (foreign_view, b"f"), (short_view, b"s"), (shared_view, b"a")):
            with open(p, "wb") as fh:
                fh.write(data)
        own_res = {
            "edited": "repair_1234abcd", "start": 0, "frames": 48,
            "views": {
                "original": {"path": orig_view, "packets_verified": True},
                "recon": {"path": recon_view, "packets_verified": True},
                "edited": {"path": own_view, "packets_verified": True},
            },
        }
        foreign_res = {"edited": "repair_other", "start": 0, "frames": 48,
                       "views": {"edited": {"path": foreign_view, "packets_verified": True}}}
        short_res = {"edited": "repair_1234abcd", "start": 0, "frames": 10,
                     "views": {"edited": {"path": short_view, "packets_verified": True}}}
        ambig1 = {"edited": "repair_1234abcd", "start": 0, "frames": 48,
                  "views": {"edited": {"path": shared_view, "packets_verified": True}}}
        ambig2 = {"edited": "repair_second", "start": 0, "frames": 48,
                  "views": {"edited": {"path": shared_view, "packets_verified": True}}}
        with mock.patch.object(agent, "call_tool_cli", side_effect=[own_res, foreign_res, short_res, ambig1, ambig2]):
            out_own = s.run_tool("export_video", {"edited": "repair_1234abcd", "start": 0, "frames": 48})
            out_foreign = s.run_tool("export_video", {"edited": "repair_other", "start": 0, "frames": 48})
            s.run_tool("export_video", {"edited": "repair_1234abcd", "start": 0, "frames": 10})
            s.run_tool("export_video", {"edited": "repair_1234abcd", "start": 0, "frames": 48})
            s.run_tool("export_video", {"edited": "repair_second", "start": 0, "frames": 48})
        self.assertEqual(out_own.get("finish_args"), {"final_run": "repair_1234abcd"})
        self.assertNotIn("finish_args", out_foreign)
        # Negative controls: foreign job, original/recon views, displaced/ambiguous path.
        self.assertIn("error", s.run_tool("finish", {"report": "x", "final_run": foreign_view}))
        self.assertIn("error", s.run_tool("finish", {"report": "x", "final_run": orig_view}))
        self.assertIn("error", s.run_tool("finish", {"report": "x", "final_run": recon_view}))
        self.assertIn("error", s.run_tool("finish", {"report": "x", "final_run": shared_view}))
        # Negative control: nonmatching interval rejected when session has a recorded delivery span [0, 48).
        s.video = types.SimpleNamespace(folder=self.folder, names=(), controls={})
        with mock.patch.object(s, "_expected_render_span", return_value=(0, 48)):
            self.assertIn("error", s.run_tool("finish", {"report": "x", "final_run": short_view}))
            done = s.run_tool("finish", {"report": "ok", "final_run": own_view})
        self.assertTrue(done["ok"])
        self.assertEqual(done["final_run"], "repair_1234abcd")
        self.assertEqual(s.final_run, "repair_1234abcd")
        # Negative control: replaced/modified file rejected live!
        with open(own_view, "wb") as fh:
            fh.write(b"replaced-bytes")
        self.assertIn("error", s.run_tool("finish", {"report": "x", "final_run": own_view}))
        # Negative control: missing file rejected live!
        os.unlink(own_view)
        self.assertIn("error", s.run_tool("finish", {"report": "x", "final_run": own_view}))
        # Resume from transcript preserves exact verified mapping & checks packet digest when present.
        with open(own_view, "wb") as fh:
            fh.write(b"v1")
        tr = os.path.join(self.folder, "transcript.jsonl")
        resumed_receipt = dict(out_own, views={"edited": {"path": own_view, "packets_verified": True,
                                                          "video": {"packet_hashes_sha256": "deadbeef"}}})
        with open(tr, "w") as fh:
            fh.write(json.dumps({"role": "tool", "tool_call_id": "c1", "name": "repair", "content": "{}",
                                 "render": "repair_1234abcd"}) + "\n")
            fh.write(json.dumps({"role": "tool", "tool_call_id": "c2", "name": "export_video",
                                 "content": json.dumps(resumed_receipt)}) + "\n")
        s2 = agent.Session(args)
        s2.allowed = {"finish"}
        agent.resumed(tr, [], s2)
        with mock.patch.object(agent, "_video_packet_sha256", return_value="wronghash"):
            self.assertIn("error", s2.run_tool("finish", {"report": "bad", "final_run": own_view}))
        with mock.patch.object(agent, "_video_packet_sha256", return_value="deadbeef"):
            done2 = s2.run_tool("finish", {"report": "resumed", "final_run": own_view})
        self.assertTrue(done2["ok"])
        self.assertEqual(done2["final_run"], "repair_1234abcd")

    def test_finish_takes_a_video_one_of_the_sessions_calls_made(self):
        """remove_by_layers names its output after the take (remove_<take>_<query>_<digest>.mp4),
        not after a render, and a removal no frame leaves unseen renders nothing: finish refused the session's own
        output, from a tool call and from a call of its code."""
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=6,
                                                api_key_file=None, api_level="edits"))
        s.allowed = {"python", "finish", "remove_by_layers", "detect", "compare"}
        os.makedirs(self.folder, exist_ok=True)
        tool, code, take, other, side = (os.path.join(self.folder, n) for n in (
            "remove_take1_person_1a2b3c4d.mp4", "remove_take1_cone_1a2b3c4d.mp4", "take1.mp4", "branch_other.mp4",
            "compare_take1_branch_other.mp4"))
        for path in (tool, code, take, other, side):
            open(path, "w").close()
        with mock.patch.object(agent, "call_tool_cli", return_value={"take": tool, "masks": "m.pt", "plate": "p.png",
                                                          "calls": []}):
            s.run_tool("remove_by_layers", {"source": "take1", "query": "person"})
        with mock.patch.object(agent, "call_tool_cli", return_value={"video": take, "boxes": []}):
            s.run_tool("detect", {"video": "take1", "query": "person"})
        with mock.patch.object(agent, "call_tool_cli", return_value={"original": take, "edited": other, "video": side}):
            s.run_tool("compare", {"original": "take1", "edited": "branch_other"})
        ran = {"stdout": "", "error": None, "images": [], "renders": [], "landlock": 8,
               "calls": [{"tool": "remove_by_layers", "arguments": {}, "dry_run": False, "made": [code]}]}
        s.sandbox = mock.Mock(run=mock.Mock(return_value=ran))
        s.run_code("run = take.remove_by_layers('the orange cone')")
        self.assertEqual([s.run_tool("finish", {"report": "r", "final_run": p}).get("ok")
                          for p in (take, other, side, tool, code)], [None, None, None, True, True])

    def test_finish_takes_a_clip_the_sessions_code_wrote(self):
        """A cut composed from finished runs at the pixel level (write_video) is the session's: the answer names it
        and finish takes it, and only it, as the final run."""
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, plan_only=False,
                                                prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=6,
                                                api_key_file=None, api_level="pixels"))
        s.allowed = {"python", "finish"}
        os.makedirs(self.folder, exist_ok=True)
        cut, other = (os.path.join(self.folder, n) for n in ("cut.mp4", "other.mp4"))
        for path in (cut, other):
            open(path, "w").close()
        ran = {"stdout": "", "error": None, "images": [], "renders": [], "made": [cut], "calls": [], "landlock": 8}
        s.sandbox = mock.Mock(run=mock.Mock(return_value=ran))
        self.assertEqual(s.run_code("write_video(np.concatenate([a, b]), 'cut')"), {"wrote": [cut]})
        self.assertEqual([s.run_tool("finish", {"report": "r", "final_run": p}).get("ok") for p in (other, cut)],
                         [None, True])

    def test_finish_reads_a_path_from_the_folder_and_a_name_after_a_render_only_in_the_folder_or_the_runs(self):

        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, prompt_file="",
                                                look_prompt_file="", docs=agent.DOCS))
        s.jobs, s.allowed = ["branch_30b864cd07"], {"plan", "python", "finish"}
        layer, cut, runs, spoof = (os.path.join(d, n) for d, n in (
            (self.folder, "branch_30b864cd07_1a2b3c4d.mp4"), (os.path.join(self.folder, "clips"), "cut.mp4"),
            (os.path.join(HOME, "runs", "harness"), "composite_branch_30b864cd07_5e6f7a8b.mp4"),
            (os.path.join(HOME, "elsewhere"), "spoof_branch_30b864cd07_1a2b3c4d.mp4")))
        for path in (layer, cut, runs, spoof):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").close()
        s.made.add(cut)
        cwd = os.getcwd()
        os.chdir(os.path.dirname(spoof))
        self.addCleanup(os.chdir, cwd)
        named = ("branch_30b864cd07_1a2b3c4d.mp4", "clips/cut.mp4",
                 "$RH/runs/harness/composite_branch_30b864cd07_5e6f7a8b.mp4", spoof)
        self.assertEqual([s.run_tool("finish", {"report": "r", "final_run": p}).get("final_run") for p in named],
                         [layer, cut, runs, None])

    def test_finish_judges_a_file_where_its_path_leads(self):
        """A session's folder reached through a link: its code's process and a layer tool name their files from the
        folder's real path, so a clip its code wrote, named relatively, and a file a tool named after one of its
        renders are the session's (compared as named, both were refused)."""
        real = os.path.join(HOME, "real", os.path.basename(self.folder))
        os.makedirs(real)
        os.makedirs(os.path.dirname(self.folder), exist_ok=True)
        os.symlink(real, self.folder)
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, prompt_file="",
                                                look_prompt_file="", docs=agent.DOCS))
        s.jobs, s.allowed = ["branch_30b864cd07"], {"plan", "python", "finish"}
        cut, layer = os.path.join(real, "cut.mp4"), os.path.join(real, "finish", "branch_30b864cd07_1a2b3c4d.mp4")
        for path in (cut, layer):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").close()
        s.made.add(cut)
        self.assertEqual([s.run_tool("finish", {"report": "r", "final_run": p}).get("final_run")
                          for p in ("cut.mp4", layer)], [os.path.join(self.folder, "cut.mp4"), layer])

    @unittest.skipUnless(landlock.abi() >= getattr(landlock, "MIN_ABI", 4), "Landlock ABI 4+ is Linux's (6.7 and later)")
    def test_a_clip_the_code_wrote_is_the_final_checked_whole_saying_what_it_could_not_see(self):

        import numpy as np
        from freedirector.codecs import viz
        from freedirector.harness import call, client
        from freedirector.harness.verification import finished
        from freedirector.harness import tools
        viz.write_video(os.path.join(HOME, "runs", "jobs", "take1", "video.mp4"), np.full((24, 64, 96, 3), 120, np.uint8))
        request = {"spec": {"kind": "repair", "source": "take1",
                            "region_bias": [{"phrase": "a watercolor painting", "weight": 1}]}}
        os.makedirs(self.folder)
        with open(os.path.join(self.folder, "program.json"), "w") as fh:           # a render the session made before
            json.dump({"program": [{"tool": "job", "arguments": request, "result": {"job": "r1", "status": "done"}}]}, fh)
        records = {"r1": {"job": {"id": "r1", **request["spec"]}}, "take1": {"canvas": [64, 96, 24]}}
        given = []

        def checks_of(run, source, made, moved=None):
            given.append((run, source, made))
            return {"final": {"met": True, "look_met": True, "motion": {"met": None}}}
        code = "cut = read_frames('take1', [0.0, 0.5])\nprint(write_video(cut, 'cut'))"
        with mock.patch.dict(os.environ, {"FREEDIRECTOR_HOME": HOME}), mock.patch.object(client, "record", records.get), \
                mock.patch.object(tools, "_checks_of", checks_of):
            sent, outcome = self.session([turn(("python", {"code": code})),
                                          turn(("finish", {"report": "A cut of the take.\n", "final_run": "cut.mp4"}))],
                                         "--code", checked=lambda args, timeout: call("check_final", args))
        clip = os.path.join(self.folder, "cut.mp4")
        wrote = [m["content"] for m in sent[-1][0] if m["role"] == "tool"][0]
        self.assertEqual((json.loads(wrote)["wrote"], len(viz.read_video(clip))), ([clip], 12))
        entry = {"name": "final", "kind": "look", "query": "scene", "phrase": "a watercolor painting", "time": [0.0, 1.0]}
        self.assertEqual(given, [(clip, "take1", {"final": {"entry": entry}})])
        check = outcome["final_check"]
        self.assertEqual((outcome["final_run"], check["request"], check["job"], check["unseen"], check["met"]),
                         (clip, "job", "r1", finished.COMPOSED, True))
        with open(os.path.join(self.folder, "report.md")) as fh:
            self.assertEqual(fh.read().splitlines()[-1], "The harness's check of the final run (job): met: final met "
                             f"(look met, motion no verdict); it could not see {finished.COMPOSED}.")

    def test_a_call_keeps_the_video_it_wrote_and_a_resumed_session_knows_it(self):
        """A call's kept record carries only the video its tool wrote (remove_by_layers' take),
        never one it read (detect's take), and the transcript's tool record keeps what the session made for a
        resumed session's finish."""
        from freedirector.edit.execution import calls
        out, take = (os.path.join(self.folder, n) for n in ("remove_take1_person_1a2b3c4d.mp4", "take1.mp4"))
        kept = []
        with mock.patch.object(calls.session, "current", return_value=types.SimpleNamespace(calls=kept)):
            with mock.patch.object(calls, "_run", return_value={"take": out, "plate": "p.png", "calls": [{"x": take}]}):
                calls.call("remove_by_layers", {"source": "take1", "query": "person"})
            with mock.patch.object(calls, "_run", return_value={"video": take, "boxes": []}):
                calls.call("detect", {"video": "take1", "query": "person"})
        self.assertEqual([k.get("made") for k in kept], [[out], None])
        os.makedirs(self.folder, exist_ok=True)
        open(out, "w").close()
        transcript = os.path.join(self.folder, "transcript.jsonl")
        with open(transcript, "w") as fh:
            fh.write(json.dumps({"role": "tool", "tool_call_id": "c1", "content": "{}", "made": [out]}) + "\n")
        s = agent.Session(types.SimpleNamespace(session=self.folder, dry_run_only=False, prompt_file="",
                                                look_prompt_file="", docs=agent.DOCS))
        s.allowed = {"finish"}
        agent.resumed(transcript, [], s)
        self.assertTrue(s.run_tool("finish", {"report": "r", "final_run": out}).get("ok"))


class DryRunOnly(unittest.TestCase):
    def test_every_tool_that_queues_a_job_is_a_dry_run_in_a_session_with_no_worker(self):
        for name in ("generate", "import_video", "preview_steps", "analyze_latent", "branch", "flowedit", "clip",
                     "latent_edit", "repair", "restyle_by_draft", "remove_by_layers"):   # the chains wait themselves
            self.assertIn(name, agent.QUEUED)
        for name in ("detect", "find_shots", "frames", "ask", "make_mask", "compare", "check_seams", "draft_tint",
                     "composite", "status", "wait"):
            self.assertNotIn(name, agent.QUEUED)

    def test_a_render_is_submitted_then_waited_for_so_its_call_frees_the_harness_gpu(self):
        self.assertIn("flowedit", agent.RENDERS)
        self.assertLessEqual(set(agent.WAITED), agent.QUEUED)        # every name a tool that queues a job

    def test_a_pixel_finish_needs_finish_edit_and_the_layer_tools_need_opencv(self):

        names = lambda tools: {t["function"]["name"] for t in tools}
        everything = agent.harness_tools()
        self.assertLessEqual({"finish_edit", "composite", "draft_tint"}, names(everything))
        with mock.patch.object(agent.importlib.util, "find_spec", lambda name: mock.Mock()):
            self.assertEqual(names(everything) - names(agent.offered(everything, False)),
                             {"finish_edit", "composite", "restyle_by_draft", "remove_by_repair", "remove_by_layers",
                              "layer_remove", "layer_retouch"})
            self.assertEqual(names(agent.offered(everything, True)), names(everything))
        with mock.patch.object(agent.importlib.util, "find_spec", lambda name: None):
            hidden = names(everything) - names(agent.offered(everything, True))
        self.assertEqual(hidden, set(agent.layertools.NEEDS_OPENCV) | {
            "check_relative_motion", "place_reference", "edit_region", "check_pass", "hold_static", "check_hold",
            "rotate_subject",
        })


def settings(**given):
    a = dict(model="m", base_url=agent.OPENROUTER, api_key_file="", api_key_env=None, effort="high", extra_body={},
             temperature=1.0, top_p=0.95, max_tokens=64, keep_recent=0, keep_images=0)
    return types.SimpleNamespace(**{**a, **given})


TURN = [{"role": "system", "content": "s"}, {"role": "user", "content": "Begin."}]


class Endpoint(unittest.TestCase):
    def test_openrouter_gets_its_reasoning_and_usage_fields_and_its_key(self):
        a = settings()
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k1"}):
            a.key = agent.api_key(a)
        body, headers = agent.request(a, TURN, [])
        self.assertEqual((body["reasoning"], body["usage"]), ({"effort": "high"}, {"include": True}))
        self.assertNotIn("reasoning_effort", body)
        self.assertEqual(headers["Authorization"], "Bearer k1")

    def test_another_endpoint_gets_no_openrouter_fields_and_never_the_openrouter_key(self):
        a = settings(base_url=LOCAL)
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k1"}):
            a.key = agent.api_key(a)
        body, headers = agent.request(a, TURN, [])
        self.assertEqual(a.key, "")
        self.assertNotIn("Authorization", headers)
        self.assertNotIn("reasoning", body)
        self.assertNotIn("usage", body)
        self.assertEqual(body["reasoning_effort"], "high")
        self.assertNotIn("reasoning_effort", agent.request(settings(base_url=LOCAL, effort="max", key=""), TURN, [])[0])

    def test_a_named_key_and_the_servers_own_fields_go_with_the_request(self):
        with tempfile.NamedTemporaryFile("w", suffix=".key", delete=False) as fh:
            fh.write("  k2\n")
        self.addCleanup(os.remove, fh.name)
        a = settings(base_url=LOCAL, api_key_file=fh.name,
                     extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        a.key = agent.api_key(a)
        body, headers = agent.request(a, TURN, [])
        self.assertEqual(headers["Authorization"], "Bearer k2")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        with mock.patch.dict(os.environ, {"MY_KEY": "k3"}):
            self.assertEqual(agent.api_key(settings(base_url=LOCAL, api_key_env="MY_KEY")), "k3")

    def test_openrouter_with_no_key_stops_before_any_call(self):
        with mock.patch.dict(os.environ), mock.patch.object(agent.OPENER, "open") as opener:
            for k in ("OPENROUTER_API_KEY", "FREEDIRECTOR_CHAT_BASE_URL",
                      "FREEDIRECTOR_CHAT_API_KEY_ENV", "FREEDIRECTOR_CHAT_MODEL"):
                os.environ.pop(k, None)
            with self.assertRaises(SystemExit) as stop:
                agent.main([HOME, os.path.join(HOME, "brief.md"), "--model", "m"])
        self.assertIn("needs a key", str(stop.exception))
        opener.assert_not_called()

    def test_a_turn_is_posted_to_the_endpoint_given(self):
        sent = []

        def urlopen(req, timeout):
            sent.append(req)
            return contextlib.closing(io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()))

        a = settings(base_url=LOCAL, key="")
        with mock.patch.object(agent.OPENER, "open", urlopen):
            self.assertEqual(agent.complete(a, TURN, [])["choices"][0]["message"]["content"], "ok")
        self.assertEqual(sent[0].full_url, f"{LOCAL}/chat/completions")
        self.assertEqual(json.loads(sent[0].data)["model"], "m")

    def test_openrouter_is_openrouter_only_over_https(self):
        self.assertTrue(agent.on_openrouter("https://openrouter.ai/api/v1"))
        for url in ("http://openrouter.ai/api/v1", "https://openrouter.ai.evil.com/v1", "https://evil.com/openrouter.ai"):
            self.assertFalse(agent.on_openrouter(url), url)
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k1"}):
            self.assertEqual(agent.api_key(settings(base_url="http://openrouter.ai/api/v1")), "")

    def test_a_url_with_a_user_or_password_or_not_http_is_refused(self):
        self.assertEqual(agent.endpoint("https://host.example/v1/"), "https://host.example/v1")
        for url in ("https://alice:secret@host.example/v1", "https://alice@host.example/v1", "ftp://host/v1", "host/v1"):
            with self.assertRaises(SystemExit, msg=url) as stop:
                agent.endpoint(url)
            self.assertNotIn("secret", str(stop.exception))

    def test_a_redirect_is_refused_so_the_key_goes_nowhere_else(self):
        seen = []

        class Server(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path, self.headers.get("Authorization")))
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/elsewhere")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        a = settings(base_url=f"http://127.0.0.1:{server.server_port}/v1", key="k4")
        with self.assertRaises(agent.Refused) as stop:
            agent.complete(a, TURN, [])
        self.assertIn("HTTP 302", str(stop.exception))
        self.assertEqual(seen, [("/v1/chat/completions", "Bearer k4")])     # asked once, never followed

    def test_a_refused_call_stops_at_once_and_a_rate_limit_is_retried(self):
        def refuse(code):
            def urlopen(req, timeout):
                raise urllib.error.HTTPError(req.full_url, code, "no", {}, io.BytesIO(b'{"error": "bad model"}'))
            return urlopen

        a = settings(base_url=LOCAL, key="")
        with mock.patch.object(agent.OPENER, "open", refuse(400)), mock.patch.object(agent.time, "sleep") as sleep:
            with self.assertRaises(agent.Refused) as stop:
                agent.complete(a, TURN, [])
        self.assertIn("bad model", str(stop.exception))
        sleep.assert_not_called()
        replies = [refuse(429), lambda req, timeout: contextlib.closing(io.BytesIO(b'{"choices": []}'))]
        with mock.patch.object(agent.OPENER, "open", lambda req, timeout: replies.pop(0)(req, timeout)), \
                mock.patch.object(agent.time, "sleep") as sleep:
            self.assertEqual(agent.complete(a, TURN, []), {"choices": []})
        sleep.assert_called_once()

    def test_secrets_are_redacted_from_refused_errors_and_logged_extra_body(self):
        provider_key = "custom-secret-provider-val"
        err_body = (
            f'{{"error": "rejected key={provider_key} auth=Bearer live-bearer-999 '
            f'alt=sk-live1234567890 hf=hf_AbCdEfGh123456"}}'
        ).encode()

        def refuse(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(err_body))

        a = settings(base_url=LOCAL, key=provider_key)
        with mock.patch.object(agent.OPENER, "open", refuse):
            with self.assertRaises(agent.Refused) as stop:
                agent.complete(a, TURN, [])
        msg = str(stop.exception)
        self.assertIn("HTTP 401:", msg)
        self.assertIn("Bearer [REDACTED]", msg)
        for leaked in (provider_key, "live-bearer-999", "sk-live1234567890", "hf_AbCdEfGh123456"):
            self.assertNotIn(leaked, msg)

        extra = {
            "api_key": "extra-secret-1",
            "headers": {"Authorization": "Bearer hdr-tok-2"},
            "provider": {"token": "nested-tok-3", "only": ["ok"]},
            "note": f"using sk-extrabody12345678 and {provider_key}",
        }
        posted = []

        def capture_and_refuse(req, timeout):
            posted.append(json.loads(req.data))
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(err_body))

        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "sess")
            brief = os.path.join(tmp, "brief.md")
            with open(brief, "w") as fh:
                fh.write("Inspect.")
            with mock.patch.dict(os.environ, {"TEST_PROVIDER_AUTH": provider_key}), \
                    mock.patch.object(agent.OPENER, "open", capture_and_refuse), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as stop:
                    agent.main([folder, brief, "--model", "m", "--base-url", LOCAL,
                                "--api-key-env", "TEST_PROVIDER_AUTH", "--extra-body", json.dumps(extra)])
            if os.name == "posix":
                self.assertEqual(os.stat(folder).st_mode & 0o777, 0o700)
            exit_msg = str(stop.exception)
            self.assertIn("model call refused: HTTP 401:", exit_msg)
            self.assertEqual(posted[0]["api_key"], "extra-secret-1")
            self.assertEqual(posted[0]["headers"]["Authorization"], "Bearer hdr-tok-2")
            self.assertEqual(posted[0]["provider"]["token"], "nested-tok-3")
            self.assertEqual(posted[0]["provider"]["only"], ["ok"])
            self.assertEqual(posted[0]["note"], extra["note"])

            with open(os.path.join(folder, "transcript.jsonl")) as fh:
                raw_transcript = fh.read()
            records = [json.loads(line) for line in raw_transcript.splitlines()]
            start, end = records[0], records[-1]
            self.assertEqual(start["extra_body"]["api_key"], "[REDACTED]")
            self.assertEqual(start["extra_body"]["headers"]["Authorization"], "[REDACTED]")
            self.assertEqual(start["extra_body"]["provider"]["token"], "[REDACTED]")
            self.assertEqual(start["extra_body"]["provider"]["only"], ["ok"])
            self.assertIn("[REDACTED]", start["extra_body"]["note"])
            self.assertIn("Bearer [REDACTED]", end["reason"])

            with open(os.path.join(folder, "outcome.json")) as fh:
                raw_outcome = fh.read()
            with open(os.path.join(folder, "report.md")) as fh:
                raw_report = fh.read()
            all_leaked = (
                provider_key, "live-bearer-999", "sk-live1234567890", "hf_AbCdEfGh123456",
                "extra-secret-1", "hdr-tok-2", "nested-tok-3", "sk-extrabody12345678",
            )
            for label, blob in (("exit", exit_msg), ("transcript", raw_transcript),
                                ("outcome", raw_outcome), ("report", raw_report)):
                for leaked in all_leaked:
                    self.assertNotIn(leaked, blob, f"{label} leaked {leaked}")

    def test_secondary_credentials_boundary_truncation_short_keys_and_safe_token_keys(self):
        # 1. Secondary opaque credential in extra_body echoed inside HTTP error body,
        #    straddling byte 2000, and past byte 2000 is redacted before truncation.
        opaque = "opaque-xyz-999"
        for label, body_bytes in (
            ("inline", f'{{"error": "bad cred {opaque}", "server_secret": "srv-only-888", "max_tokens": "4096"}}'.encode()),
            ("straddle", ("x" * 1994 + opaque + " tail").encode()),
            ("past2000", ("x" * 2500 + opaque).encode()),
        ):
            with self.subTest(body=label):
                def refuse(req, timeout, data=body_bytes):
                    raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(data))

                a = settings(base_url=LOCAL, key="", extra_body={"provider_secret": opaque})
                with mock.patch.object(agent.OPENER, "open", refuse):
                    with self.assertRaises(agent.Refused) as stop:
                        agent.complete(a, TURN, [])
                msg = str(stop.exception)
                self.assertNotIn(opaque, msg)
                self.assertNotIn("opaque", msg)
                if label == "inline":
                    self.assertNotIn("srv-only-888", msg)
                    self.assertIn('"max_tokens": "4096"', msg)
                elif label == "straddle":
                    self.assertTrue(msg.endswith("[REDAC"))

        # 2. Short key ("k4") echoed as a token is redacted without corrupting normal words.
        redacted_short = agent._redact("bad key k4 and key=k4 and Bearer k4 beside desk4 k40 ok40", "k4")
        self.assertEqual(redacted_short, "bad key [REDACTED] and key=[REDACTED] and Bearer [REDACTED] beside desk4 k40 ok40")

        # 3. URLError / TimeoutError / ConnectionError retry prints and final exception redact secrets
        #    while preserving exact exception types.
        for exc_cls, exc_factory in (
            (urllib.error.URLError, lambda: urllib.error.URLError(f"proxy rejected {opaque} and k4")),
            (TimeoutError, lambda: TimeoutError(f"timeout carrying {opaque} and k4")),
            (ConnectionResetError, lambda: ConnectionResetError(f"reset with {opaque} and k4")),
        ):
            with self.subTest(exc=exc_cls.__name__):
                out = io.StringIO()
                a = settings(base_url=LOCAL, key="k4", extra_body={"provider_secret": opaque})

                def fail(req, timeout, factory=exc_factory):
                    raise factory()

                with mock.patch.object(agent.OPENER, "open", fail), \
                        mock.patch.object(agent.time, "sleep"), \
                        contextlib.redirect_stdout(out):
                    with self.assertRaises(exc_cls) as stop:
                        agent.complete(a, TURN, [])
                self.assertIs(type(stop.exception), exc_cls)
                for blob in (out.getvalue(), str(stop.exception)):
                    self.assertIn("[REDACTED]", blob)
                    self.assertNotIn(opaque, blob)
                    self.assertNotIn(" k4", blob)

        # 4. Safe token keys (max_tokens, stop_token_ids) are NOT redacted in transcript.jsonl,
        #    while secret keys in extra_body and --escalate are redacted.
        extra = {"max_tokens": 4096, "stop_token_ids": [1, 2], "provider_secret": opaque}
        esc_step = json.dumps({"effort": "high", "extra_body": {"max_tokens": 8192, "backup_token": "esc-tok-777"}})

        def refuse_opaque(req, timeout):
            raise urllib.error.HTTPError(
                req.full_url, 401, "Unauthorized", {},
                io.BytesIO(f'{{"error": "rejected {opaque} and esc-tok-777"}}'.encode()),
            )

        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "sess")
            brief = os.path.join(tmp, "brief.md")
            with open(brief, "w") as fh:
                fh.write("Inspect.")
            with mock.patch.object(agent.OPENER, "open", refuse_opaque), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as stop:
                    agent.main([folder, brief, "--model", "m", "--base-url", LOCAL, "--api-key-env", "",
                                "--effort", "low", "--extra-body", json.dumps(extra), "--escalate", esc_step])
            with open(os.path.join(folder, "transcript.jsonl")) as fh:
                raw_tr = fh.read()
            start = json.loads(raw_tr.splitlines()[0])
            self.assertEqual(start["extra_body"]["max_tokens"], 4096)
            self.assertEqual(start["extra_body"]["stop_token_ids"], [1, 2])
            self.assertEqual(start["extra_body"]["provider_secret"], "[REDACTED]")
            self.assertEqual(start["escalate"][0]["extra_body"]["max_tokens"], 8192)
            self.assertEqual(start["escalate"][0]["extra_body"]["backup_token"], "[REDACTED]")
            for blob in (str(stop.exception), raw_tr):
                self.assertNotIn(opaque, blob)
                self.assertNotIn("esc-tok-777", blob)

    def test_the_servers_fields_and_the_key_options_are_checked_before_any_call(self):
        brief = os.path.join(HOME, "brief.md")
        for extra in ("[1, 2]", '{"model": "other"}', '{"messages": []}', "not json"):
            with self.assertRaises(SystemExit) as stop:
                agent.main([HOME, brief, "--model", "m", "--base-url", LOCAL, "--extra-body", extra])
            self.assertIn("--extra-body", str(stop.exception))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            agent.main([HOME, brief, "--model", "m", "--api-key-file", "k", "--api-key-env", "K"])
        self.assertEqual(stop.exception.code, 2)                       # one of the two, as the docs say
        with mock.patch.dict(os.environ), self.assertRaises(SystemExit):
            os.environ.pop("UNSET_KEY", None)
            agent.api_key(settings(base_url=LOCAL, api_key_env="UNSET_KEY"))
        with tempfile.NamedTemporaryFile("w", suffix=".key", delete=False) as fh:
            fh.write("k5\nk6")
        self.addCleanup(os.remove, fh.name)
        with self.assertRaises(SystemExit) as stop:
            agent.api_key(settings(base_url=LOCAL, api_key_file=fh.name))
        self.assertNotIn("k6", str(stop.exception))

    def test_agent_cli_reads_chat_env_vars_and_guards_overridden_base_url(self):
        brief = os.path.join(HOME, "brief.md")
        stripped = ("OPENROUTER_API_KEY", "MISSING_PROVIDER_KEY", "STRAY_KEY")
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in stripped and not k.endswith(("CHAT_MODEL", "CHAT_BASE_URL", "CHAT_API_KEY_ENV"))
        }
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(agent.OPENER, "open", side_effect=AssertionError("unexpected network call")):
            brief_file = os.path.join(tmp, "b.md")
            with open(brief_file, "w") as fh:
                fh.write("Check the clip.")

            # Missing --model without env var fails with argparse exit code 2.
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as stop:
                agent.main([os.path.join(tmp, "s0"), brief_file])
            self.assertEqual(stop.exception.code, 2)

            # With FREEDIRECTOR_CHAT_* set, missing referenced key fails before starting the session.
            missing_key_env = {
                **clean_env,
                "FREEDIRECTOR_CHAT_BASE_URL": LOCAL,
                "FREEDIRECTOR_CHAT_MODEL": "env-vision-model",
                "FREEDIRECTOR_CHAT_API_KEY_ENV": "MISSING_PROVIDER_KEY",
            }
            with mock.patch.dict(os.environ, missing_key_env, clear=True), \
                    self.assertRaises(SystemExit) as stop:
                agent.main([os.path.join(tmp, "s1"), brief_file])
            self.assertIn("MISSING_PROVIDER_KEY", str(stop.exception))

            # Overriding --base-url to a different host does NOT inherit FREEDIRECTOR_CHAT_API_KEY_ENV,
            # so api_key() succeeds with "" and execution reaches the --take check instead.
            with mock.patch.dict(os.environ, missing_key_env, clear=True), \
                    self.assertRaises(SystemExit) as stop:
                agent.main([os.path.join(tmp, "s2"), brief, "--base-url", "http://127.0.0.1:9999/v1",
                            "--take", "no-such-job"])
            self.assertIn("--take", str(stop.exception))

            # Trailing slash differences still match FREEDIRECTOR_CHAT_BASE_URL.
            with mock.patch.dict(os.environ, missing_key_env, clear=True), \
                    self.assertRaises(SystemExit) as stop:
                agent.main([os.path.join(tmp, "s3"), brief_file, "--base-url", LOCAL + "/"])
            self.assertIn("MISSING_PROVIDER_KEY", str(stop.exception))

            # Stray FREEDIRECTOR_CHAT_API_KEY_ENV without FREEDIRECTOR_CHAT_BASE_URL is not
            # inherited onto implicit OpenRouter.
            stray_key_env = {**clean_env, "FREEDIRECTOR_CHAT_API_KEY_ENV": "STRAY_KEY"}
            with mock.patch.dict(os.environ, stray_key_env, clear=True), \
                    self.assertRaises(SystemExit) as stop:
                agent.main([os.path.join(tmp, "s4"), brief_file, "--model", "m"])
            self.assertIn("OPENROUTER_API_KEY", str(stop.exception))

            # Editor applies the exact same cross-host guard and preserves explicit api_key_env="".
            import freedirector as fd
            with mock.patch.dict(os.environ, missing_key_env, clear=True):
                self.assertEqual(fd.Editor().api_key_env, "MISSING_PROVIDER_KEY")
                self.assertEqual(fd.Editor(base_url=LOCAL + "/").api_key_env, "MISSING_PROVIDER_KEY")
                self.assertIsNone(fd.Editor(base_url="http://127.0.0.1:9999/v1", model="m").api_key_env)
                self.assertEqual(fd.Editor(api_key_env="").api_key_env, "")

    def test_agent_is_a_command(self):
        from freedirector import cli
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as stop:
            cli.main(["agent", "--help"])
        self.assertEqual(stop.exception.code, 0)
        self.assertIn("--base-url", out.getvalue())
        self.assertIn("agent", cli.HELP)


if __name__ == "__main__":
    unittest.main()
