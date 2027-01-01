# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from freedirector.orchestration.session_timing import report, summarize


def call(key, **args):
    return {"id": key, "function": {"name": "tool_call", "arguments": json.dumps(args)}}


class SessionTiming(unittest.TestCase):
    def test_recipe_preview_revision_and_execution_follow_prepared_handles(self):
        rows = []
        for args, key in [
            (dict(recipe="lift_contact", args={"envelope": "e"}), "first"),
            (dict(name="branch", reuse="first", args={"start": 5}, dry_run=True), "second"),
            (dict(reuse="second", args={}), None),
            (dict(name="repair", reuse="second", args={}), None),
        ]:
            rows.append(dict(role="assistant", tool_calls=[call("a", **args)]))
            result = dict(dry_run=True, prepared=dict(name="branch", reuse=key)) if key else {"job": "take"}
            rows.append(dict(role="tool", name="tool_call", tool_call_id="a", content=result, tool_s=.5))
        tools = summarize(rows)["tools"]
        self.assertEqual(tools["branch/lift_contact/preview"]["calls"], 2)
        self.assertEqual(tools["branch/lift_contact"]["calls"], 1)
        self.assertEqual(tools["repair"]["calls"], 1)

    def test_network_intervals_are_nested_and_missing_measurements_are_not_zero(self):
        result = summarize([dict(role="assistant", model_s=7., timing=dict(
            connect_s=.5, write_s=1., response_wait_s=2., headers_s=3.5, ttft_s=4.)),
                            dict(role="assistant", model_s=8., timing=dict(headers_s=4.5))])
        metrics = result["metrics"]
        self.assertEqual([metrics[k]["samples"] for k in ("connect_s", "write_s", "response_wait_s")], [1]*3)
        self.assertEqual(metrics["headers_s"]["total"], 8.)
        self.assertEqual(metrics["model_s"]["total"], 15.)

    def test_ttft_distinguishes_unknown_from_uncached_replies(self):
        rows = [dict(role="assistant", timing=dict(ttft_s=t, uncached_tokens=prompt),
                     usage=dict(prompt_tokens_details=dict(cached_tokens=cached)))
                for t, prompt, cached in [(.8, 10, 7), (.7, 9, 5), (1., 10, 0), (None, None, None)]]
        result = summarize(rows)
        cache = result["ttft_s_by_cache"]
        self.assertEqual(cache["some_cached"]["median"], .75)
        self.assertEqual(cache["none_cached"]["replies"], 1)
        self.assertEqual((cache["unknown"]["replies"], cache["unknown"]["samples"]), (1, 0))
        self.assertEqual(result["metrics"]["uncached_tokens"]["total"], 29)
        self.assertEqual(result["metrics"]["prefill_s"]["samples"], 0)

    def test_worker_records_keep_preview_step_and_full_decode_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "transcript.jsonl").write_text('{"role":"tool","name":"branch","tool_s":8}\n')
            jobs = folder / "jobs"
            specs = [("ingest", "import", dict(encode_s=2, decode_s=1, nfe=0)),
                     ("first", "explore", dict(prediction_decode_s=1.5, denoise_s=1, nfe=1)),
                     ("second", "branch", dict(decode_s=2, denoise_s=3, nfe=3)),
                     ("check", "decode_steps", dict(decode_s_step0=.3, decode_s_step2=.6))]
            ledger = []
            for key, kind, metrics in specs:
                (jobs / key).mkdir(parents=True)
                rec = dict(job=dict(id=key, kind=kind, prompt="private"), wall_s=6, **metrics)
                (jobs / key / "record.json").write_text(json.dumps(rec))
                ledger.append(dict(job=key, kind=kind))
            (folder / "program.json").write_text(json.dumps(dict(jobs=ledger + [ledger[0], dict(job="inflight")])))
            self.assertNotIn("worker", report(folder))
            command = [sys.executable, "-B", "-m", "freedirector.cli", "timing", tmp, "--jobs-dir", str(jobs)]
            result = json.loads(subprocess.check_output(command, text=True))
            self.assertEqual(result["metrics"]["tool_s"]["total"], 8)
            worker = result["worker"]
            self.assertEqual((worker["jobs"], worker["duplicates"], worker["unavailable"]), (4, 1, 1))
            self.assertEqual(worker["by_kind"]["import"]["metrics"]["encode_s"]["total"], 2)
            totals = {k: v["total"] for k, v in worker["metrics"].items()}
            self.assertEqual(totals, dict(nfe=4, wall_s=24, encode_s=2, denoise_s=4, decode_s=3,
                                          prediction_decode_s=1.5, step_decode_s=.9))
            self.assertNotIn("private", json.dumps(result))

    def test_worker_summary_does_not_follow_external_paths_or_mismatched_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "transcript.jsonl").write_text("")
            jobs = folder / "jobs"
            jobs.mkdir()
            self.assertIn("worker_warning", report(folder, jobs))
            outside = folder / "outside"
            outside.mkdir()
            (outside / "record.json").write_text('{"job":{"id":"link","kind":"import"},"wall_s":80}')
            (jobs / "link").symlink_to(outside)
            (jobs / "wrong").mkdir()
            (jobs / "wrong" / "record.json").write_text('{"job":{"id":"other","kind":"import"}}')
            (jobs / "partial").mkdir()
            (jobs / "partial" / "record.json").write_text("{")
            ledger = [dict(job=k) for k in ("../outside", "link", "wrong", "partial", None)]
            (folder / "program.json").write_text(json.dumps(dict(jobs=ledger)))
            worker = report(folder, jobs)["worker"]
            self.assertEqual((worker["jobs"], worker["unavailable"]), (0, len(ledger)))
            self.assertIsNone(worker["metrics"]["wall_s"]["total"])

    def test_effective_preview_includes_failed_binding_and_forced_previews(self):
        calls = [call("a", name="edit_region", recipe="compose_edits", args=dict(first=2)),
                 call("b", name="place_reference", args=dict(first=2), dry_run=False)]
        rows = [dict(role="assistant", tool_calls=calls)]
        for key in ("a", "b"):
            rows.append(dict(role="tool", name="tool_call", tool_call_id=key, dry_run=True,
                             content=json.dumps({"error": "bad region"}), tool_s=.2))
        tools = summarize(rows)["tools"]
        self.assertEqual(set(tools), {"edit_region/compose_edits/preview", "place_reference/preview"})
        self.assertTrue(all(v["errors"] == 1 for v in tools.values()))

    def test_cli_recognizes_schema_responses_even_with_empty_preview_arguments(self):
        calls = [call("a", name="edit_region", args={}, dry_run=True),
                 call("b", name="make_mask", recipe="foreground_guard", args={})]
        rows = [dict(role="assistant", tool_calls=calls)]
        for key, response in (("a", dict(name="edit_region", parameters={})),
                              ("b", dict(origin="imported", recipes={"foreground_guard": {}}))):
            rows.append(dict(role="tool", name="tool_call", tool_call_id=key, tool_s=.01,
                             content=json.dumps(response)))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "transcript.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
            command = [sys.executable, "-B", "-m", "freedirector.cli", "timing", tmp]
            output = subprocess.check_output(command, text=True)
        self.assertEqual(set(json.loads(output)["tools"]), {"edit_region/schema", "make_mask/foreground_guard/schema"})

    def test_preview_and_live_times_are_distinct_in_the_same_turn(self):
        calls = [dict(id="p", function=dict(name="place_reference", arguments='{"dry_run":true}')),
                 dict(id="r", function=dict(name="place_reference", arguments="{}")),
                 call("a", name="edit_region", args={"dry_run": True}),
                 call("b", name="edit_region", recipe="compose_edits", args={}),
                 call("c", name="edit_region", recipe="compose_edits", args={}, dry_run=False),
                 call("d", name="edit_region", reuse="key", args={})]
        rows = [dict(role="assistant", tool_calls=calls)]
        for key, duration, result in [("p", .9, {}), ("r", 420, {"job": "result"}),
                                      ("a", .8, {"error": "bad window"}), ("b", .4, {"prepared": {"name": "edit_region"}}),
                                      ("c", 100, {"job": "final"}), ("d", .3, {"dry_run": True})]:
            rows.append(dict(role="tool", tool_call_id=key, tool_s=duration, content=json.dumps(result)))
        summary = summarize(rows)
        tools = summary["tools"]
        self.assertEqual(tools["place_reference"]["seconds"]["median"], 420)
        self.assertEqual(tools["place_reference/preview"]["seconds"]["median"], .9)
        self.assertEqual(tools["edit_region/compose_edits/preview"]["seconds"]["total"], .4)
        self.assertEqual(tools["edit_region/compose_edits"]["seconds"]["total"], 100)
        self.assertEqual(tools["edit_region/preview"]["errors"], 1)
        self.assertEqual(tools["edit_region/preview"]["calls"], 2)
        self.assertEqual(summary["metrics"]["tool_s"]["total"], 522.4)

    def test_missing_overlapping_and_interrupted_calls(self):
        rows = [
            dict(role="start", model="base"),
            dict(role="assistant", provider="one", timing={"channels": {
                "tool": {"span_s": .5}, "reasoning": {"span_s": 1.}}, "output_window_s": 1.},
                 usage={"cost": .004, "completion_tokens_details": {"reasoning_tokens": 50}},
                 model_s=3., tool_calls=[call("a", name="branch"), call("b", name="frames", args={})]),
            dict(role="tool", name="tool_call", tool_call_id="a", content="{}", tool_s=0.),
            dict(role="start", model="base"),
            dict(role="assistant", provider="one", timing=None, model_s=1.,
                 tool_calls=[call("a", name="make_mask", recipe="track_subject", args={})]),
            dict(role="tool", name="tool_call", tool_call_id="a", tool_s=.1, content='{"error":"bad"}'),
            dict(role="user", images=["missing.png"], image_s=.02),
        ]
        summary = summarize(rows)
        self.assertEqual(summary["routes"], [dict(model="base", provider="one")])
        self.assertEqual((summary["replies"], summary["multi_call_turns"], summary["unanswered_calls"]), (2, 1, 1))
        m = summary["metrics"]
        self.assertEqual(m["model_s"], dict(samples=2, total=4., median=2., max=3.))
        self.assertEqual(m["output_window_s"]["total"], 1.)
        self.assertEqual(m["reasoning_tokens"]["total"], 50)
        self.assertEqual(m["prefill_s"]["samples"], 0)
        self.assertIsNone(m["prefill_s"]["total"])
        self.assertEqual(m["image_s"]["total"], .02)
        self.assertEqual(summary["tools"]["branch/schema"]["seconds"]["total"], 0.)
        self.assertEqual(summary["tools"]["make_mask/track_subject"]["errors"], 1)
        self.assertIsNone(summary["ended"])

    def test_live_stages_summarized_without_combining_with_agent_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "transcript.jsonl").write_text('{"role":"tool","name":"ask","tool_s":8}\n')
            (folder / "program.json").write_text(json.dumps({"program": [
                dict(tool="ask", arguments={"question": "private"}, stages_s=dict(encoder_text=5, other=1)),
                dict(tool="ask", stages_s=dict(other=1), admission_s=dict(gpu_wait=2.5), failed=True),
                dict(tool="legacy"),
                dict(tool="place_reference", stages_s={"step/branch": 12}, overlap_s={"parent_detection": 9})]}))
            data = report(folder)
            self.assertEqual(data["tools"]["ask"]["seconds"]["total"], 8)
            stages = data["harness_stages_s"]["ask"]
            self.assertEqual(stages["encoder_text"]["total"], 5)
            self.assertEqual(stages["other"]["samples"], 2)
            self.assertEqual(data["harness_stages_s"]["place_reference"]["step/branch"]["total"], 12)
            self.assertEqual(data["harness_overlap_s"]["place_reference"]["parent_detection"]["total"], 9)
            self.assertEqual(data["harness_admission_s"]["ask"]["gpu_wait"]["total"], 2.5)
            self.assertNotIn("private", json.dumps(data))
            (folder / "program.json").write_text("{")
            self.assertIn("program_warning", report(folder))

    def test_report_needs_only_the_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "transcript.jsonl"
            file.write_text('{"role":"assistant","content":"private text","model_s":2}\n'
                            '{"role":"end","ended":"finish","final_check_s":4}\n')
            data = report(file)
            self.assertEqual(report(tmp), data)
            self.assertEqual(data["metrics"]["final_check_s"]["total"], 4.)
            self.assertNotIn("private text", json.dumps(data))
            self.assertEqual(data["ended"], "finish")
            file.write_text('{"bogus":true}\n')
            with self.assertRaisesRegex(ValueError, "transcript"):
                report(file)
