# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Tracing and replaying programs, with stand-in tools (no model, no worker)."""
import datetime
import io
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from freedirector.harness import ToolError, call, client, program, replay, timing, tools, trace
from freedirector.harness.registry import TOOLS, Tool
from freedirector.runtime.paths import RUNS

FINISHED, ISSUED, BROKEN = set(), [], set()
_FIXTURE_TOOLS = {}


def _fixture_tool(name, group, description, properties, required=()):
    parameters = {"type": "object", "properties": properties, "required": list(required),
                  "additionalProperties": False}

    def register(fn):
        _FIXTURE_TOOLS[name] = Tool(name, group, " ".join(description.split()), parameters, fn)
        return fn
    return register


@_fixture_tool("t_double", "verify", "Doubles x.", {"x": {"type": "number"}}, required=["x"])
def t_double(x, dry_run=False):
    return {"dry_run": True} if dry_run else {"value": 2 * x, "wall_s": time.time()}


@_fixture_tool("t_job", "act", "Queues job `id` without waiting.", {"id": {"type": "string"}, "worker": {"type": "string"}},
               required=["id"])
def t_job(id, worker=None, dry_run=False):
    ISSUED.append((id, worker))
    if dry_run:
        return {"dry_run": True, "job": id, "would": "cached" if id in FINISHED else "submit"}
    status = "cached" if id in FINISHED else "submitted"
    FINISHED.add(id)
    return {"job": id, "status": status, "worker": worker}


@_fixture_tool("t_read", "observe", "Reads a job's video.", {"video": {"type": "string"}}, required=["video"])
def t_read(video, dry_run=False):
    return {"video": video, "ready": video in FINISHED}


@_fixture_tool("t_try", "verify", "Fails while x is broken.", {"x": {"type": "number"}}, required=["x"])
def t_try(x, dry_run=False):
    if x in BROKEN:
        raise RuntimeError(f"no luck with {x}")
    return {"value": x}


@_fixture_tool("t_chain", "act", "Queues jobs <id>_1 and <id>_2 as its steps, then tries x.",
               {"id": {"type": "string"}, "x": {"type": "number"}}, required=["id"])
def t_chain(id, x=None, dry_run=False):
    if dry_run:
        return {"dry_run": True}
    steps = [{"tool": "t_job", **call("t_job", {"id": f"{id}_{k}"})} for k in (1, 2)]
    if x is not None:
        call("t_try", {"x": x})
    return {"calls": steps}


@_fixture_tool("t_passes", "act", "Queues repairs <id>_1 and <id>_2 on the harness's own queue, waiting for each.",
               {"id": {"type": "string"}}, required=["id"])
def t_passes(id, dry_run=False):
    return {"calls": [tools._submit({"id": f"{id}_{k}", "kind": "repair"}, "w", True, 60, dry_run) for k in (1, 2)]}


class Programs(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(TOOLS, _FIXTURE_TOOLS)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "program.json")
        FINISHED.clear()
        ISSUED.clear()
        BROKEN.clear()

    def read(self):
        with open(self.path) as f:
            return json.load(f)

    def write(self, calls):
        with open(self.path, "w") as f:
            json.dump({"harness": "test", "program": calls}, f)

    def test_trace_records_calls_but_not_dry_runs(self):
        with trace(self.path):
            call("t_double", {"x": 2})
            call("t_double", {"x": 3}, dry_run=True)
        prog = self.read()
        self.assertTrue(prog["harness"].startswith("freedirector "))
        self.assertEqual([(c["tool"], c["arguments"], c["result"]["value"]) for c in prog["program"]],
                         [("t_double", {"x": 2}, 4)])
        call("t_double", {"x": 5})                                   # outside the block: not recorded
        with trace(self.path):                                       # an existing program is extended
            call("t_double", {"x": 6})
        self.assertEqual([c["arguments"]["x"] for c in self.read()["program"]], [2, 6])

    def test_calls_and_the_program_record_their_wall_clock_times(self):
        with trace(self.path):
            call("t_double", {"x": 2})
            self.assertIsNone(self.read()["ended_at"])               # open while the trace runs
        prog = self.read()
        c = prog["program"][0]
        times = [datetime.datetime.fromisoformat(t)
                 for t in (prog["started_at"], c["started_at"], c["ended_at"], prog["ended_at"])]
        self.assertTrue(all(t.tzinfo is not None for t in times))
        self.assertEqual(times, sorted(times))
        with trace(self.path):                                       # extending keeps the start and the times
            call("t_double", {"x": 3})
        again = self.read()
        self.assertEqual(again["started_at"], prog["started_at"])
        self.assertEqual(again["program"][0], c)
        self.assertGreaterEqual(again["ended_at"], again["program"][1]["ended_at"])
        for k in ("started_at", "ended_at"):                          # replay does not compare them
            again["program"][0][k] = "2000-01-01T00:00:00.000+00:00"
            again["program"][1]["result"][k] = "2000-01-01T00:00:00.000+00:00"
        with open(self.path, "w") as f:
            json.dump(again, f)
        self.assertEqual([c["replay"] for c in replay(self.path)["calls"]], ["same", "same"])

    def test_a_chain_is_one_call_and_its_replay_reissues_it_once_and_finds_its_jobs(self):
        with trace(self.path):
            call("t_chain", {"id": "c"})
        prog = self.read()
        self.assertEqual([c["tool"] for c in prog["program"]], ["t_chain"])      # not its steps on their own
        self.assertEqual([s["job"] for s in prog["program"][0]["result"]["calls"]], ["c_1", "c_2"])
        ISSUED.clear()
        out = replay(self.path)
        self.assertEqual(ISSUED, [("c_1", None), ("c_2", None)])                 # each step once, by the chain
        self.assertEqual(out["calls"], [{"call": 1, "tool": "t_chain", "job": "c_1, c_2", "replay": "cached"}])

    def test_the_jobs_a_call_queues_are_in_its_program_as_they_are_queued_though_it_is_cut_short(self):

        with mock.patch.object(tools, "_missing_server", return_value=None), \
                mock.patch.object(client, "record", return_value=None), \
                mock.patch.object(client, "submit", return_value="submitted"), \
                mock.patch.object(client, "wait", side_effect=[{}, KeyboardInterrupt]), \
                mock.patch.object(client, "summary", side_effect=lambda job, rec: {"job": job}):
            with self.assertRaises(KeyboardInterrupt), trace(self.path):
                call("t_passes", {"id": "rp"})
            with trace(self.path):
                call("t_double", {"x": 1})
        passes = [{"job": "rp_1", "kind": "repair"}, {"job": "rp_2", "kind": "repair"}]
        prog = self.read()
        self.assertEqual(([c["tool"] for c in prog["program"]], prog["jobs"]), (["t_double"], passes))
        self.assertEqual((program.queued(self.path), program.queued(self.path + ".none")), (passes, []))

    def test_a_chain_whose_step_fails_is_recorded_once_as_failed_and_tracing_goes_on(self):
        BROKEN.add(9)
        with trace(self.path):
            with self.assertRaises(RuntimeError):
                call("t_chain", {"id": "d", "x": 9})
            call("t_double", {"x": 2})                                         # traced again after the failure
        prog = self.read()["program"]
        self.assertEqual([(c["tool"], c.get("failed")) for c in prog], [("t_chain", True), ("t_double", None)])
        self.assertEqual(prog[0]["error"], "RuntimeError: no luck with 9")

    def test_replay_compares_results_but_not_timings(self):
        with trace(self.path):
            call("t_double", {"x": 2})
            call("t_double", {"x": 3})
        prog = self.read()
        prog["program"][1]["result"]["value"] = 7
        with open(self.path, "w") as f:
            json.dump(prog, f)
        out = replay(self.path)
        self.assertEqual([c["replay"] for c in out["calls"]], ["same", "differs"])
        self.assertEqual(out["calls"][1]["differences"], ["result.value: 7 recorded, 6 now"])

    def test_replay_waits_for_jobs_a_later_call_names(self):
        self.write([{"tool": "t_job", "arguments": {"id": "a1", "worker": "w1"}},
                    {"tool": "t_job", "arguments": {"id": "b1"}},
                    {"tool": "t_read", "arguments": {"video": "/runs/jobs/a1/video.mp4"}}])
        FINISHED.add("b1")
        waited = []
        with mock.patch.object(client, "wait", lambda job, timeout: waited.append((job, len(ISSUED)))):
            out = replay(self.path, worker="w2")
        self.assertEqual([c["replay"] for c in out["calls"]], ["submitted", "cached", "ran"])
        self.assertEqual(waited, [("a1", 2)])                        # before the read, after both jobs
        self.assertEqual(ISSUED, [("a1", "w2"), ("b1", "w2")])

    def test_dry_run_replay_runs_nothing(self):
        self.write([{"tool": "t_job", "arguments": {"id": "a1"}}, {"tool": "t_job", "arguments": {"id": "b1"}},
                    {"tool": "t_read", "arguments": {"video": "a1"}}, {"tool": "t_nope", "arguments": {}}])
        FINISHED.add("b1")
        out = replay(self.path, dry_run=True)
        self.assertEqual([c["replay"] for c in out["calls"]], ["would submit", "cached", "would run", "error"])
        self.assertNotIn("a1", FINISHED)

    def test_trace_profiles_exclusive_stages_even_on_failure_without_changing_replay(self):
        def measured(x, dry_run=False):
            with timing.stage("plan"):
                with timing.stage("lookup"):
                    if x < 0:
                        raise ToolError("no plan")
            return {"value": x*2, "wall_s": 1.}

        with mock.patch.dict(TOOLS, {"t_double": mock.Mock(fn=measured, parameters=TOOLS["t_double"].parameters,
                                                          group="verify")}):
            with trace(self.path), mock.patch.object(timing, "perf_counter", side_effect=[0, 1, 2, 5, 8, 10]*2):
                self.assertEqual(call("t_double", {"x": 3}), dict(value=6, wall_s=1.))
                with self.assertRaisesRegex(ToolError, "no plan"):
                    call("t_double", {"x": -1})
        self.assertEqual(timing.seconds(), {})
        with trace(self.path):
            call("t_double", {"x": 5})
        a, b, c = self.read()["program"]
        for entry in (a, b):
            self.assertEqual(entry["stages_s"], dict(plan=4., lookup=3., other=3.))
        self.assertTrue(b["failed"])
        self.assertEqual(set(c["stages_s"]), {"other"})
        self.assertEqual(replay(self.path)["calls"][0]["replay"], "same")

    def test_a_call_that_raises_is_recorded_as_failed(self):
        BROKEN.add(1)
        with trace(self.path):
            call("t_double", {"x": 2})
            with self.assertRaisesRegex(RuntimeError, "no luck"):
                call("t_try", {"x": 1})
            with self.assertRaises(ToolError):
                call("t_double", {"x": "two"})                       # refused by its schema
            call("t_double", {"x": 3})
        calls = self.read()["program"]
        self.assertEqual([(c["tool"], c["arguments"], c.get("failed")) for c in calls],
                         [("t_double", {"x": 2}, None), ("t_try", {"x": 1}, True), ("t_double", {"x": "two"}, True),
                          ("t_double", {"x": 3}, None)])
        failed = calls[1]
        self.assertEqual(failed["error"], "RuntimeError: no luck with 1")
        self.assertNotIn("result", failed)
        self.assertLessEqual(calls[0]["ended_at"], failed["started_at"])
        self.assertLessEqual(failed["started_at"], failed["ended_at"])
        self.assertTrue(calls[2]["error"].startswith("t_double: "))

    def test_two_sessions_at_once_record_their_own_calls_and_a_failed_write_keeps_the_calls_outcome(self):

        paths = [os.path.join(self.dir.name, f"s{k}", "program.json") for k in (0, 1)]
        both, moved, replace = threading.Barrier(2, timeout=60), [], os.replace

        def session(k):
            with trace(paths[k]):
                both.wait()                                          # both traces open before either calls
                for x in range(20):
                    call("t_double", {"x": 100 * k + x})
                both.wait()

        with mock.patch.object(os, "replace", lambda a, b: moved.append(a) or replace(a, b)):
            threads = [threading.Thread(target=session, args=(k,)) for k in (0, 1)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(120)
        for k, path in enumerate(paths):
            with open(path) as f:
                self.assertEqual([c["arguments"]["x"] for c in json.load(f)["program"]],
                                 [100 * k + x for x in range(20)])
        self.assertEqual((len(moved), len(set(moved))), (42, 42))             # 20 calls and the last write each
        BROKEN.add(3)
        with trace(self.path), mock.patch.object(os, "replace", side_effect=FileNotFoundError("program.json.tmp")), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as said:
            with self.assertRaisesRegex(RuntimeError, "no luck with 3"):
                call("t_try", {"x": 3})
            self.assertEqual(call("t_double", {"x": 2})["value"], 4)
        self.assertEqual(said.getvalue().count("a program trace failed to record"), 2)
        self.assertEqual([c["tool"] for c in self.read()["program"]], ["t_try", "t_double"])
        left = [n for d in (self.dir.name, *map(os.path.dirname, paths)) for n in os.listdir(d) if n.endswith(".tmp")]
        self.assertEqual(left, [])

    def test_two_traces_of_one_program_at_once_keep_each_others_calls(self):

        both = threading.Barrier(2, timeout=60)

        def session(k):
            with trace(self.path):
                both.wait()                                          # both traces open before either calls
                for x in range(20):
                    call("t_double", {"x": 100 * k + x})
                both.wait()

        threads = [threading.Thread(target=session, args=(k,)) for k in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        prog = self.read()
        xs = [c["arguments"]["x"] for c in prog["program"]]
        self.assertEqual([[x for x in xs if x // 100 == k] for k in (0, 1)],
                         [[100 * k + x for x in range(20)] for k in (0, 1)])      # every call, each trace's in order
        self.assertEqual(len(xs), 40)
        self.assertIsNotNone(prog["ended_at"])

    def test_replay_reports_a_failed_call_by_its_arguments_and_goes_on(self):
        BROKEN.add(1)
        with trace(self.path):
            call("t_double", {"x": 2})
            with self.assertRaises(RuntimeError):
                call("t_try", {"x": 1})
            call("t_double", {"x": 3})
        prog = self.read()
        prog["program"][1]["error"] = "another message"               # messages are not compared
        with open(self.path, "w") as f:
            json.dump(prog, f)
        out = replay(self.path)
        self.assertEqual([c["replay"] for c in out["calls"]], ["same", "failed", "same"])
        self.assertEqual(out["calls"][1]["error"], "RuntimeError: no luck with 1")
        BROKEN.clear()
        out = replay(self.path)
        self.assertEqual([c["replay"] for c in out["calls"]], ["same", "differs", "same"])
        self.assertEqual(out["calls"][1]["differences"], ["failed when recorded, returns now"])

    def test_a_call_that_fails_on_replay_does_not_stop_it(self):
        with trace(self.path):
            call("t_try", {"x": 1})
            call("t_double", {"x": 2})
        BROKEN.add(1)
        out = replay(self.path)
        self.assertEqual([c["replay"] for c in out["calls"]], ["error", "same"])
        self.assertEqual(out["calls"][0]["error"], "RuntimeError: no luck with 1")

    def test_paths_under_the_runs_directory_are_written_as_a_template(self):
        video = os.path.join(RUNS, "jobs", "a1", "video.mp4")
        for _ in range(2):                                           # the second extends the program
            with trace(self.path):
                call("t_read", {"video": video})
        prog = self.read()
        self.assertEqual([(c["arguments"]["video"], c["result"]["video"]) for c in prog["program"]],
                         [("${RUNS}/jobs/a1/video.mp4",) * 2] * 2)
        self.assertEqual(program._read(self.path)[1][0]["arguments"]["video"], video)
        self.assertEqual([c["replay"] for c in replay(self.path)["calls"]], ["same", "same"])

    def test_replay_reads_runs_that_list_their_calls(self):
        def run(x, value):
            return {"call": "t_double", "args": {"x": x},
                    "calls": [{"tool": "t_double", "args": {"x": x}, "result": {"value": value}}]}
        with open(self.path, "w") as f:
            json.dump({"harness_commit": "abc1234", "programs": [run(2, 4), run(3, 5)]}, f)
        out = replay(self.path)
        self.assertEqual(out["harness"], "abc1234")
        self.assertEqual([c["replay"] for c in out["calls"]], ["same", "differs"])

    def test_attach_wait_records_worker_wait_without_breaking_replay(self):
        """Split no-wait -> wait calls attach wait_s and worker:<kind> onto the traced entry while keeping replay intact."""
        with trace(self.path):
            call("t_job", {"id": "j_3"})
        program.attach_wait(self.path, "j_3", 24.5, {"status": "done", "timings": {"run_s": 21.2}})
        prog = self.read()
        entry = prog["program"][0]
        self.assertEqual(entry["wait_s"], 24.5)
        self.assertEqual(entry["stages_s"]["worker:t_job"], 24.5)
        self.assertEqual(entry["worker_timings"], {"run_s": 21.2})
        # Replay still succeeds identically (j_3 is already in FINISHED -> cached)
        out = replay(self.path)
        self.assertEqual([c["replay"] for c in out["calls"]], ["cached"])


class ProgramFixtureIsolation(unittest.TestCase):
    def test_import_does_not_leak_stand_in_tools(self):
        self.assertFalse(_FIXTURE_TOOLS.keys() & TOOLS.keys())
        self.assertEqual(len(TOOLS), 61)

    def test_setup_failure_restores_tools_registry(self):
        original = dict(TOOLS)
        result = unittest.TestResult()
        with mock.patch.object(tempfile, "TemporaryDirectory", side_effect=OSError("boom")):
            Programs("test_trace_records_calls_but_not_dry_runs").run(result)
        self.assertEqual(len(result.errors), 1)
        self.assertEqual(TOOLS, original)

    def test_exception_during_test_restores_tools_registry(self):
        original = dict(TOOLS)
        result = unittest.TestResult()
        with mock.patch.object(time, "time", side_effect=RuntimeError("explode")):
            Programs("test_trace_records_calls_but_not_dry_runs").run(result)
        self.assertEqual(len(result.errors), 1)
        self.assertEqual(TOOLS, original)

    def test_repeated_program_runs_keep_registry_clean(self):
        original = dict(TOOLS)
        for _ in range(2):
            result = unittest.TestResult()
            Programs("test_trace_records_calls_but_not_dry_runs").run(result)
            self.assertTrue(result.wasSuccessful(), (result.failures, result.errors))
            self.assertEqual(TOOLS, original)


if __name__ == "__main__":
    unittest.main()
