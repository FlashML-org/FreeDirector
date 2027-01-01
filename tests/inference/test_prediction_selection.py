# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Tests for excluding prediction-only completions from CheckBudget direct nominations."""
import builtins
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from freedirector import agent
from freedirector.orchestration.check_limit import CheckBudget
from freedirector.harness import TOOLS, ToolError, client, tools
from freedirector.video_agent import Take  # noqa: F401 (preload before file I/O guard test)
from tests.verification.test_generated_take_review import _make_job, _take_session
from tests.verification.test_prefinish_review import _make_session, _solid_frames


class PredictionSelectionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.jobs_dir = self.root / "runs" / "jobs"
        self.out_dir = self.root / "runs" / "harness"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for p in (
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(self.root)),
            patch.object(agent, "RH", str(self.root)),
            patch.object(client, "JOBS", str(self.jobs_dir)),
            patch.object(client, "OUT", str(self.out_dir)),
        ):
            p.start()
            self.addCleanup(p.stop)

        self.src_frames = _solid_frames(8, (40, 60, 200))
        self.edit_frames = _solid_frames(8, (220, 40, 40))
        _make_job(self.jobs_dir, "gen0", self.src_frames, kind="generate")
        self.s = _take_session(str(self.root / "sess"), "gen0")
        self.addCleanup(self.s.close)
        self.s.jobs = ["exp1", "exp2", "exp3", "real1", "real2", "explore_001", "explore_002", "branch_003"]
        self.limit = CheckBudget()
        self.inspect = [("frames", None, {}), ("tool_call", "make_mask", {})]

    def batch(self, rows, **kwargs):
        return self.limit.after(self.s, rows, **kwargs)

    def test_prediction_only_excluded_across_done_cached_and_wait_wrappers(self):
        cases = [
            ("tool_call", "branch", dict(job="exp1", kind="explore", status="done",
                                         files=["prediction.mp4", "record.json"])),
            ("tool_call", "branch", dict(job="exp1", kind="explore", status="cached",
                                         files=["prediction.mp4", "preview.png", "record.json", "traj.pt"])),
            ("branch", None, dict(job="exp2", kind="explore", status="done",
                                  files=["prediction.mp4", "record.json"])),
            ("job", None, dict(job="exp2", kind="recanvas", status="cached",
                               files=["prediction.mp4", "record.json"])),
            ("tool_call", "wait", dict(job="exp3", kind="explore", status="done",
                                       files=["prediction.mp4", "record.json"])),
            ("wait", None, dict(job="exp3", kind="explore", status="done",
                                files=["prediction.mp4", "preview.png", "record.json"])),
        ]
        for row in cases:
            self.batch([row])
        self.assertEqual(self.limit.candidates, [])
        self.assertEqual(self.limit.evidence, {})
        self.assertEqual((self.limit.checks, self.limit.consecutive, self.limit.repeats), (0, 0, 0))
        self.assertIsNone(self.limit.reason)

        # wait returning a real completion with video.mp4 is still nominated.
        self.batch([("tool_call", "wait", dict(job="real1", kind="branch", status="done",
                                               files=["video.mp4", "record.json"]))])
        self.assertEqual(self.limit.candidates, ["real1"])

    def test_positive_files_evidence_not_job_id_kind_preview_or_quality(self):
        # Explore job ID & kind WITH video.mp4 -> nominated.
        self.batch([("tool_call", "branch", dict(job="explore_001", kind="explore", status="done",
                                                 files=["video.mp4", "record.json"]))])
        # Explore job ID & kind WITHOUT files metadata -> nominated (no guessing from ID/kind).
        self.batch([("tool_call", "branch", dict(job="explore_002", kind="explore", status="done"))])
        # Branch job ID & kind WITH prediction-only files + preview + high quality -> excluded.
        self.batch([("tool_call", "branch", dict(job="branch_003", kind="branch", status="done",
                                                 files=["prediction.mp4", "preview.png", "record.json"],
                                                 look=dict(met=True, score=0.99)))])
        # Low-quality render with video.mp4 and no preview -> nominated.
        self.batch([("tool_call", "repair", dict(job="real1", kind="repair", status="done",
                                                 files=["video.mp4", "record.json"],
                                                 look=dict(met=False, score=0.05)))])
        # Inventory lacking both prediction.mp4 and video.mp4 has no positive prediction-only evidence -> nominated.
        self.batch([("tool_call", "branch", dict(job="real2", kind="branch", status="done",
                                                 files=["record.json"]))])
        self.assertEqual(self.limit.candidates, ["explore_001", "explore_002", "real1", "real2"])
        self.assertNotIn("branch_003", self.limit.evidence)

    def test_keeps_both_videos_missing_legacy_other_types_exports_takes_layers_and_unrelated(self):
        # Both prediction.mp4 and video.mp4 -> valid nomination.
        self.batch([("tool_call", "branch", dict(job="exp1", kind="explore", status="done",
                                                 files=["prediction.mp4", "video.mp4", "record.json"]))])
        # Missing/empty/non-list/non-matching files metadata -> kept intact without error.
        other_files = [
            ("miss", {}),
            ("empty", {"files": []}),
            ("none", {"files": None}),
            ("str", {"files": "prediction.mp4"}),
            ("dict", {"files": {"prediction.mp4": True}}),
            ("int", {"files": 123}),
            ("bool", {"files": True}),
            ("tuple", {"files": ("prediction.mp4",)}),
            ("non_str_items", {"files": [123, None, {"name": "prediction.mp4"}]}),
            ("prefixed", {"files": ["my_prediction.mp4", "record.json"]}),
            ("nested_path", {"files": ["sub/prediction.mp4", "record.json"]}),
        ]
        for suffix, extra in other_files:
            jid = f"j_{suffix}"
            self.s.jobs.append(jid)
            self.batch([("tool_call", "branch", dict(job=jid, status="done", **extra))])
            self.assertIn(jid, self.limit.candidates, suffix)

        # Prediction list mixed with unhashable/non-str items still excludes safely without TypeError.
        self.s.jobs.append("exp_mixed")
        self.batch([("tool_call", "branch", dict(job="exp_mixed", status="done",
                                                 files=["prediction.mp4", {"bad": 1}, 42]))])
        self.assertNotIn("exp_mixed", self.limit.candidates)

        # Verified export stays intact even if result happens to carry a prediction-only files field.
        self.s.exported.add("exp2")
        self.batch([("export_video", None, dict(finish_args=dict(final_run="exp2"),
                                               files=["prediction.mp4"]))])
        self.assertIn("exp2", self.limit.candidates)

        # Named take and bound layer output in a file session stay intact.
        fs = _make_session(self.root / "file_sess", self.root / "src.mp4", review_before_finish=True)
        self.addCleanup(fs.close)
        layer = str(self.root / "protected.mp4")
        fs.made.add(layer)
        fs.video.layer_exports[os.path.realpath(layer)] = "handle"
        fs.video.takes.add(video=layer)
        flimit = CheckBudget()
        flimit.after(fs, [("edit_subject", None, dict(take="take1", files=["prediction.mp4"]))])
        flimit.after(fs, [("tool_call", "layer_retouch", dict(finish_args=dict(final_run=layer),
                                                              files=["prediction.mp4"]))])
        self.assertEqual(flimit.candidates, ["take1", layer])

        # Unrelated results (e.g. status summary with nested prediction-only job, frames, edit_recipe) stay untouched.
        status_res = {
            "jobs": {"exp3": {"job": "exp3", "status": "done", "files": ["prediction.mp4", "record.json"]}},
            "servers": [],
            "waiting": {},
        }
        before = list(self.limit.candidates)
        self.batch([("status", None, status_res), ("frames", None, {"sheet": "/tmp/s.png"}),
                    ("edit_recipe", None, {"topics": []})])
        self.assertEqual(self.limit.candidates, before)

    def test_skipped_prediction_does_not_reset_inspection_streak_or_displace_real_edit(self):
        real = dict(job="real1", kind="branch", status="done", files=["video.mp4", "record.json"],
                    look=dict(met=False, score=0.2))
        pred_done = dict(job="exp1", kind="explore", status="done", files=["prediction.mp4", "record.json"],
                         look=dict(met=True, score=0.99))
        pred_cached = dict(job="exp2", kind="explore", status="cached",
                           files=["prediction.mp4", "preview.png", "record.json"])

        before_warn = CheckBudget.CONSECUTIVE - 2
        self.batch([("tool_call", "branch", real)])
        for _ in range(before_warn):
            self.assertIsNone(self.batch(self.inspect))
        self.assertEqual((self.limit.checks, self.limit.consecutive), (before_warn, before_warn))
        self.assertIsNone(self.limit.reason)

        # Standalone skipped prediction (branch and wait) does not reset streak or displace real1.
        self.batch([("tool_call", "branch", pred_done)])
        self.assertEqual((self.limit.checks, self.limit.consecutive), (before_warn, before_warn))
        self.assertEqual(self.limit.candidates, ["real1"])
        self.assertEqual(self.limit.ranked(self.s), ["real1"])
        self.assertEqual(self.limit.evidence, {"real1": (False, 0.2)})
        self.assertIsNone(self.limit.reason)

        self.batch([("tool_call", "wait", pred_cached)])
        self.assertEqual((self.limit.checks, self.limit.consecutive), (before_warn, before_warn))
        self.assertEqual(self.limit.candidates, ["real1"])

        # Check at CONSECUTIVE - 1 triggers the near-limit warning; CONSECUTIVE paired with a skipped prediction hits budget.
        warn = self.batch(self.inspect)
        self.assertIn("limit", warn)
        self.assertEqual((self.limit.checks, self.limit.consecutive),
                         (CheckBudget.CONSECUTIVE - 1, CheckBudget.CONSECUTIVE - 1))
        self.assertIsNone(self.limit.reason)
        self.batch(self.inspect + [("tool_call", "branch", pred_done)])
        self.assertEqual((self.limit.checks, self.limit.consecutive),
                         (CheckBudget.CONSECUTIVE, CheckBudget.CONSECUTIVE))
        self.assertEqual(self.limit.reason, "inspection_budget")
        self.assertEqual(self.limit.candidates, ["real1"])

        # Repeated-observation streak (seen + repeats) also survives a skipped prediction.
        img_path = self.root / "sheet.png"
        img_path.write_bytes(b"identical-sheet-bytes")
        rlimit = CheckBudget()
        rlimit.after(self.s, [("tool_call", "branch", real)])
        for expected_repeats in range(CheckBudget.REPEATS):
            self.s.images = [str(img_path)]
            warn = rlimit.after(self.s, [("view_image", None, {"shown": str(img_path)})])
            self.assertEqual(rlimit.repeats, expected_repeats)
            if expected_repeats == CheckBudget.REPEATS - 1:
                self.assertIn("limit", warn)
            elif expected_repeats == CheckBudget.REPEAT_NUDGE:
                self.assertEqual(warn, CheckBudget.REPEAT_NOTE)
                self.assertNotIn("limit", warn)
            else:
                self.assertIsNone(warn)
            self.assertIsNone(rlimit.reason)
        self.s.images = []
        rlimit.after(self.s, [("tool_call", "branch", pred_done)])
        self.assertEqual((rlimit.checks, rlimit.consecutive, rlimit.repeats),
                         (CheckBudget.REPEATS, CheckBudget.REPEATS, CheckBudget.REPEATS - 1))
        self.assertEqual(rlimit.candidates, ["real1"])
        self.assertIsNone(rlimit.reason)
        self.s.images = [str(img_path)]
        rlimit.after(self.s, [("view_image", None, {"shown": str(img_path)})])
        self.assertEqual(rlimit.repeats, CheckBudget.REPEATS)
        self.assertEqual(rlimit.reason, "repeated_observations")
        self.assertEqual(rlimit.candidates, ["real1"])

    def test_prediction_filter_performs_no_file_io(self):
        def forbid(*args, **kwargs):
            raise AssertionError(f"unexpected file I/O: {args!r}")

        self.s.images = []
        with (
            patch.object(os, "listdir", side_effect=forbid),
            patch.object(os, "stat", side_effect=forbid),
            patch.object(os, "lstat", side_effect=forbid),
            patch.object(os, "open", side_effect=forbid),
            patch.object(os.path, "exists", side_effect=forbid),
            patch.object(os.path, "isfile", side_effect=forbid),
            patch.object(builtins, "open", side_effect=forbid),
            patch.object(client, "record", side_effect=forbid),
        ):
            self.assertIsNone(CheckBudget._candidate(
                self.s, "tool_call",
                dict(job="exp1", kind="explore", status="done", files=["prediction.mp4", "record.json"]),
            ))
            self.assertEqual(CheckBudget._candidate(
                self.s, "tool_call",
                dict(job="real1", kind="branch", status="done", files=["video.mp4", "record.json"]),
            ), "real1")
            self.batch([("tool_call", "branch", dict(job="exp1", kind="explore", status="done",
                                                     files=["prediction.mp4", "record.json"]))])
            self.batch([("tool_call", "wait", dict(job="exp2", kind="explore", status="cached",
                                                   files=["prediction.mp4", "record.json"]))])
            self.batch([("tool_call", "branch", dict(job="real1", kind="branch", status="done",
                                                     files=["prediction.mp4", "video.mp4", "record.json"]))])
            self.assertEqual(self.limit.candidates, ["real1"])

    def test_async_wait_prediction_excluded_while_render_accounting_preserved(self):
        s = _take_session(str(self.root / "sess_async"), "gen0")
        self.addCleanup(s.close)
        s.allowed.add("wait")
        checks = CheckBudget()

        def fake_tool(name, args, *unused):
            if name == "branch":
                return {"job": "exp_async", "status": "submitted", "worker": "w0", "dir": str(self.jobs_dir / "exp_async")}
            if name == "wait":
                return {"job": "exp_async", "kind": "explore", "status": "done",
                        "files": ["prediction.mp4", "record.json"]}
            raise AssertionError(f"unexpected {name}")

        with patch.object(agent, "call_tool_cli", side_effect=fake_tool):
            sub = json.loads(s.tool_result(
                "tool_call",
                json.dumps({"name": "branch", "args": {"source": "gen0", "prompt": "probe", "stop": 4, "wait": False}}),
            ))
            self.assertEqual(sub["status"], "submitted")
            self.assertEqual(s.jobs, ["exp_async"])
            checks.after(s, [("tool_call", "branch", sub)])
            self.assertEqual(checks.candidates, [])

            waited = json.loads(s.tool_result(
                "tool_call",
                json.dumps({"name": "wait", "args": {"job": "exp_async"}}),
            ))
            self.assertEqual(waited["status"], "done")
            checks.after(s, [("tool_call", "wait", waited)])
            self.assertEqual(checks.candidates, [])
            self.assertEqual(s.jobs, ["exp_async"])

    def test_cli_prediction_only_excluded_keeps_render_accounting_and_restarts_on_length(self):
        folder = self.root / "cli_pred"
        brief = self.root / "brief.txt"
        brief.write_text("Turn the clip red.")
        # Worker created prediction.mp4 only for exp1 (no video.mp4), and real video.mp4 for b1.
        exp_dir = self.jobs_dir / "exp1"
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "prediction.mp4").write_bytes(b"pred")
        (exp_dir / "record.json").write_text(json.dumps({
            "job": {"id": "exp1", "kind": "explore", "source": "gen0", "stop": 4},
            "canvas": [96, 64, 8],
        }))
        _make_job(self.jobs_dir, "b1", self.edit_frames, kind="branch", source="gen0")

        calls = []

        def fake_tool(name, args, *unused):
            self.assertEqual(name, "branch")
            if args.get("stop"):
                return {"job": "exp1", "kind": "explore", "status": "done",
                        "files": ["prediction.mp4", "record.json"]}
            return {"job": "b1", "kind": "branch", "status": "done",
                    "files": ["video.mp4", "record.json"]}

        def tool(action, **values):
            return {
                "id": f"{len(calls)}_{action}",
                "type": "function",
                "function": {"name": action, "arguments": json.dumps(values)},
            }

        done_plan = {"steps": [{"step": "probe then render", "status": "done", "result": "ok"}]}

        def provider(args, messages, tools):
            idx = len(calls)
            if idx == 0:
                batch = [
                    tool("plan", **done_plan),
                    tool("tool_call", name="branch", args={"source": "gen0", "prompt": "red", "stop": 4}),
                ]
            elif idx == 1:
                batch = [tool("tool_call", name="frames", args={"video": "gen0"})]
                calls.append(batch)
                return {"choices": [{"finish_reason": "length",
                                     "message": {"role": "assistant", "tool_calls": batch}}]}
            elif idx == 2:
                # Truncation with only a prediction-only job restarts fresh editing with full tools, not finish-only.
                tool_names = [t["function"]["name"] for t in tools]
                self.assertGreater(len(tool_names), 1)
                self.assertIn("tool_call", tool_names)
                self.assertIn("finish", tool_names)
                self.assertIn("Fresh editing session. There is no deliverable edit yet.", str(messages[-1]))
                self.assertNotIn("Selection only", str(messages[-1]))
                batch = [tool("tool_call", name="branch", args={"source": "gen0", "prompt": "red"})]
            elif idx == 3:
                batch = [tool("finish", final_run="b1", report="Completed real edit")]
            else:
                batch = [tool("finish", final_run="b1", report="Confirmed real edit")]
            calls.append(batch)
            return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

        with (
            patch.object(agent, "complete", side_effect=provider),
            patch.object(agent, "call_tool_cli", side_effect=fake_tool),
            patch.object(agent.Session, "final_check", return_value={"checked": True}),
        ):
            agent.main([
                str(folder), str(brief), "--take", "gen0", "--finish-edit",
                "--max-turns", "6", "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        events = [json.loads(line) for line in (folder / "transcript.jsonl").read_text().splitlines() if line.strip()]
        rollovers = [e for e in events if e["role"] == "rollover"]
        self.assertEqual(len(rollovers), 1)
        self.assertEqual(rollovers[0]["reason"], "length")
        self.assertFalse(rollovers[0]["selecting"])
        self.assertEqual(rollovers[0]["candidates"], [])

        outcome = json.loads((folder / "outcome.json").read_text())
        self.assertEqual(outcome["ended"], "finish")
        self.assertEqual(outcome["final_run"], "b1")
        # Prediction-only job exp1 remains in render accounting alongside b1.
        self.assertEqual(outcome["renders"], ["exp1", "b1"])

    def test_cli_last_reply_fallback_for_branch_open_plan_report_finish_and_controls(self):
        brief = self.root / "brief_last.txt"
        brief.write_text("Turn the clip red.")
        _make_job(self.jobs_dir, "b1", self.edit_frames, kind="branch", source="gen0")
        _make_job(self.jobs_dir, "b_good", self.edit_frames, kind="branch", source="gen0")
        bad_dir = self.jobs_dir / "b_bad"
        bad_dir.mkdir(parents=True, exist_ok=True)
        (bad_dir / "record.json").write_text(json.dumps({
            "job": {"id": "b_bad", "kind": "branch", "source": "gen0"},
            "canvas": [96, 64, 8],
        }))
        exp_dir = self.jobs_dir / "exp1"
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "prediction.mp4").write_bytes(b"pred")
        (exp_dir / "record.json").write_text(json.dumps({
            "job": {"id": "exp1", "kind": "explore", "source": "gen0", "stop": 4},
            "canvas": [96, 64, 8],
        }))

        open_plan = {"steps": [{"step": "render branch", "status": "in_progress"}]}
        done_plan = {"steps": [{"step": "render branch", "status": "done", "result": "ok"}]}

        def mk_batch(items):
            return [
                {
                    "id": f"c{k}_{action}",
                    "type": "function",
                    "function": {"name": action, "arguments": json.dumps(values)},
                }
                for k, (action, values) in enumerate(items)
            ]

        def run_case(label, argv, items, fake_tool):
            folder = self.root / f"cli_last_{label}"
            model_calls = []
            tool_calls = []

            def wrapped_tool(name, args, *unused):
                tool_calls.append((name, args))
                return fake_tool(name, args)

            def provider(args, messages, offered_tools):
                self.assertEqual(len(model_calls), 0)
                batch = mk_batch(items)
                model_calls.append(batch)
                return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

            with (
                patch.object(agent, "complete", side_effect=provider),
                patch.object(agent, "call_tool_cli", side_effect=wrapped_tool),
                patch.object(agent.Session, "final_check", return_value={"checked": True}),
            ):
                agent.main([
                    str(folder), str(brief), *argv, "--max-turns", "1",
                    "--model", "mock", "--base-url", "http://localhost:1122/v1",
                ])

            events = [json.loads(line) for line in (folder / "transcript.jsonl").read_text().splitlines() if line.strip()]
            outcome = json.loads((folder / "outcome.json").read_text())
            report = (folder / "report.md").read_text()
            return len(model_calls), len(tool_calls), events, outcome, report

        def stub_b1(name, args):
            self.assertEqual(name, "branch")
            return {"job": "b1", "kind": "branch", "status": "done", "files": ["video.mp4", "record.json"]}

        # 1. Valid branch on the last reply with an open plan and no finish call.
        mc, gc, events, outcome, report = run_case(
            "open_plan",
            ["--take", "gen0", "--finish-edit"],
            [
                ("plan", open_plan),
                ("tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "red"}}),
            ],
            stub_b1,
        )
        self.assertEqual((mc, gc), (1, 1))
        policies = [e for e in events if e["role"] == "policy"]
        self.assertEqual(len(policies), 1)
        self.assertEqual(policies[0]["reason"], "turn_limit")
        pres = json.loads(policies[0]["content"])
        self.assertTrue(pres["ok"])
        self.assertEqual(pres["final_run"], "b1")
        self.assertEqual(pres["export_review_status"], "forced_stop_unreviewed")
        self.assertEqual((outcome["ended"], outcome["final_run"], outcome["renders"]), ("finish", "b1", ["b1"]))
        self.assertIn("automatic fallback", report)

        # 2. Valid branch + report-only finish in the same batch on the last reply.
        mc, gc, events, outcome, _ = run_case(
            "report_finish",
            ["--take", "gen0", "--finish-edit"],
            [
                ("plan", done_plan),
                ("tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "red"}}),
                ("finish", {"report": "No result"}),
            ],
            stub_b1,
        )
        self.assertEqual((mc, gc), (1, 1))
        tool_finishes = [json.loads(e["content"]) for e in events if e["role"] == "tool" and e.get("name") == "finish"]
        self.assertEqual(len(tool_finishes), 1)
        self.assertIn("final_run", tool_finishes[0].get("error", ""))
        policies = [e for e in events if e["role"] == "policy"]
        self.assertEqual(len(policies), 1)
        self.assertEqual(json.loads(policies[0]["content"])["export_review_status"], "forced_stop_unreviewed")
        self.assertEqual((outcome["ended"], outcome["final_run"]), ("finish", "b1"))

        # 3. Failed first candidate (missing video.mp4) falls back to valid second choice without bypassing validation.
        def stub_pair(name, args):
            self.assertEqual(name, "branch")
            if args.get("prompt") == "bad":
                return {"job": "b_bad", "kind": "branch", "status": "done",
                        "files": ["video.mp4", "record.json"], "look": {"met": True, "score": 0.9}}
            return {"job": "b_good", "kind": "branch", "status": "done",
                    "files": ["video.mp4", "record.json"], "look": {"met": False, "score": 0.2}}

        mc, gc, events, outcome, _ = run_case(
            "second_choice",
            ["--take", "gen0", "--finish-edit"],
            [
                ("plan", open_plan),
                ("tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "bad"}}),
                ("tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "good"}}),
            ],
            stub_pair,
        )
        self.assertEqual((mc, gc), (1, 2))
        policies = [json.loads(e["content"]) for e in events if e["role"] == "policy"]
        self.assertEqual(len(policies), 2)
        self.assertIn("error", policies[0])
        self.assertTrue(policies[1]["ok"])
        self.assertEqual(policies[1]["final_run"], "b_good")
        self.assertEqual(policies[1]["export_review_status"], "forced_stop_unreviewed")
        self.assertEqual((outcome["ended"], outcome["final_run"]), ("finish", "b_good"))

        # 4. Prediction-only job on the last reply is not delivered.
        def stub_pred(name, args):
            self.assertEqual(name, "branch")
            return {"job": "exp1", "kind": "explore", "status": "done",
                    "files": ["prediction.mp4", "record.json"]}

        mc, gc, events, outcome, _ = run_case(
            "pred_only",
            ["--take", "gen0", "--finish-edit"],
            [
                ("plan", open_plan),
                ("tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "red", "stop": 4}}),
            ],
            stub_pred,
        )
        self.assertEqual((mc, gc), (1, 1))
        self.assertFalse([e for e in events if e["role"] == "policy"])
        self.assertEqual((outcome["ended"], outcome["final_run"], outcome["renders"]), ("turn limit", None, ["exp1"]))

        # 5. Ordinary non-review mode (no --finish-edit) is unchanged.
        mc, gc, events, outcome, _ = run_case(
            "non_review",
            ["--take", "gen0"],
            [
                ("plan", open_plan),
                ("tool_call", {"name": "branch", "args": {"source": "gen0", "prompt": "red"}}),
            ],
            stub_b1,
        )
        self.assertEqual((mc, gc), (1, 1))
        self.assertFalse([e for e in events if e["role"] == "policy"])
        self.assertEqual((outcome["ended"], outcome["final_run"]), ("turn limit", None))

    def test_cached_async_submit_includes_files_and_filters_prediction_only(self):
        exp_job = {"id": "exp_cached", "kind": "explore", "source": "gen0", "stop": 4}
        exp_dir = self.jobs_dir / "exp_cached"
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "record.json").write_text(json.dumps({"job": exp_job}))
        (exp_dir / "prediction.mp4").write_bytes(b"pred")

        vid_job = {"id": "vid_cached", "kind": "branch", "source": "gen0", "prompt": "red"}
        vid_dir = self.jobs_dir / "vid_cached"
        vid_dir.mkdir(parents=True, exist_ok=True)
        (vid_dir / "record.json").write_text(json.dumps({"job": vid_job}))
        (vid_dir / "video.mp4").write_bytes(b"vid")

        new_job = {"id": "async_new", "kind": "branch", "source": "gen0", "prompt": "blue"}
        queue_dir = self.root / "runs" / "queue"

        with (
            patch.object(client, "QUEUE", str(queue_dir)),
            patch.object(tools, "_missing_server", return_value=None),
        ):
            exp_res = tools._submit(exp_job, "w0", False, 60, False)
            vid_res = tools._submit(vid_job, "w0", False, 60, False)
            sub_res = tools._submit(new_job, "w0", False, 60, False)
            queued_res = tools._submit(new_job, "w0", False, 60, False)

        self.assertEqual(exp_res, {
            "job": "exp_cached",
            "status": "cached",
            "worker": "w0",
            "dir": str(exp_dir),
            "files": ["prediction.mp4", "record.json"],
        })
        self.assertEqual(exp_res["files"], client.summary("exp_cached")["files"])
        self.assertEqual(vid_res, {
            "job": "vid_cached",
            "status": "cached",
            "worker": "w0",
            "dir": str(vid_dir),
            "files": ["record.json", "video.mp4"],
        })
        self.assertEqual(vid_res["files"], client.summary("vid_cached")["files"])
        self.assertEqual(sub_res, {
            "job": "async_new",
            "status": "submitted",
            "worker": "w0",
            "dir": str(self.jobs_dir / "async_new"),
        })
        self.assertNotIn("files", sub_res)
        self.assertEqual(queued_res, {
            "job": "async_new",
            "status": "queued",
            "worker": "w0",
            "dir": str(self.jobs_dir / "async_new"),
        })
        self.assertNotIn("files", queued_res)

        self.s.jobs.extend(["exp_cached", "vid_cached", "async_new"])

        def forbid(*args, **kwargs):
            raise AssertionError(f"unexpected file I/O: {args!r}")

        with (
            patch.object(os, "listdir", side_effect=forbid),
            patch.object(builtins, "open", side_effect=forbid),
            patch.object(client, "record", side_effect=forbid),
        ):
            self.batch([("tool_call", "branch", exp_res)])
            self.batch([("tool_call", "branch", sub_res)])
            self.batch([("tool_call", "branch", queued_res)])
            self.assertEqual(self.limit.candidates, [])
            self.batch([("tool_call", "branch", vid_res)])
            self.assertEqual(self.limit.candidates, ["vid_cached"])

    def test_exclude_validation_and_branch_stop_description(self):
        box = {"box": [0.1, 0.1, 0.5, 0.5]}
        excl = {"box": [0.6, 0.1, 0.9, 0.5]}

        # Direct _check_op validation: move.exclude rejected (with and without where), other non-remove rejected.
        with self.assertRaises(ToolError) as ctx:
            tools._check_op({"type": "move", "mask": box, "dx": 4, "exclude": excl})
        msg = str(ctx.exception)
        self.assertIn("move", msg)
        self.assertIn("remove kNN", msg)
        self.assertIn("omit", msg.lower())

        with self.assertRaises(ToolError) as ctx:
            tools._check_op({"type": "move", "mask": box, "dx": 4, "exclude": excl}, "edit swap: ")
        msg = str(ctx.exception)
        self.assertTrue(msg.startswith("edit swap: "), msg)
        self.assertIn("move", msg)
        self.assertIn("remove kNN", msg)
        self.assertIn("omit", msg.lower())

        with self.assertRaises(ToolError) as ctx:
            tools._check_op({"type": "mirror", "mask": box, "exclude": excl}, "edit flip: ")
        msg = str(ctx.exception)
        self.assertTrue(msg.startswith("edit flip: "), msg)
        self.assertIn("mirror", msg)
        self.assertIn("remove kNN", msg)

        # Unmodified move and valid remove with exclude remain accepted.
        tools._check_op({"type": "move", "mask": box, "dx": 4})
        tools._check_op({"type": "move", "mask": box, "dx": 4, "from_visible": True})
        tools._check_op({"type": "remove", "mask": box, "exclude": excl})
        tools._check_op({"type": "remove", "mask": box, "fill": "knn", "exclude": excl})

        # Through tools.branch (offline dry_run): single-edit and multi-edit move.exclude rejected,
        # while unmodified move and valid remove with exclude succeed.
        with (
            patch.object(client, "steps_of", return_value=list(range(8))),
            patch.object(tools, "_mask_size", return_value={"coverage": 0.1, "re_rendered": 0.1}),
        ):
            with self.assertRaises(ToolError) as ctx:
                tools.branch(
                    source="gen0", mask=box,
                    state_ops=[{"type": "move", "mask": box, "dx": 4, "exclude": excl}],
                    worker="w0", dry_run=True,
                )
            self.assertIn("move", str(ctx.exception))
            self.assertIn("remove kNN", str(ctx.exception))

            with self.assertRaises(ToolError) as ctx:
                tools.branch(
                    source="gen0",
                    edits=[{"name": "swap", "start": 2, "mask": box,
                            "state_ops": [{"type": "move", "mask": box, "dx": 4, "exclude": excl}]}],
                    worker="w0", dry_run=True,
                )
            self.assertIn("edit swap: ", str(ctx.exception))
            self.assertIn("move", str(ctx.exception))

            move_res = tools.branch(
                source="gen0", mask=box,
                state_ops=[{"type": "move", "mask": box, "dx": 4}],
                worker="w0", dry_run=True,
            )
            self.assertTrue(move_res["dry_run"])
            self.assertEqual(move_res["submit"]["state_ops"], [{"type": "move", "mask": box, "dx": 4}])

            rm_res = tools.branch(
                source="gen0",
                edits=[{"name": "rm", "start": 1, "mask": box,
                        "state_ops": [{"type": "remove", "mask": box, "exclude": excl}]}],
                worker="w0", dry_run=True,
            )
            self.assertTrue(rm_res["dry_run"])
            self.assertEqual(
                rm_res["submit"]["edits"][0]["state_ops"],
                [{"type": "remove", "mask": box, "exclude": excl}],
            )

        stop_desc = TOOLS["branch"].parameters["properties"]["stop"]["description"]
        self.assertIn("prediction.mp4 only", stop_desc)
        self.assertIn("frames(job id)", stop_desc)
        self.assertIn("finish", stop_desc)
        self.assertIn("video.mp4", stop_desc)
        self.assertIn("resume_from=<this job> and start=stop", stop_desc)

    def test_branch_probe_note_helper(self):
        box = {"box": [0.1, 0.1, 0.5, 0.5]}
        edits = [{"name": "swap", "start": 2, "mask": box, "state_ops": [{"type": "move", "mask": box, "dx": 4}]}]
        actual_probe = {
            "status": "done",
            "job": "exp_swap_01",
            "kind": "explore",
            "source": "gen0",
            "dir": str(self.jobs_dir / "exp_swap_01"),
            "files": ["maps_s4.pt", "prediction.mp4", "preview_s4_swap.png", "record.json", "x0_s4.pt"],
            "elapsed_s": 18.4,
            "worker": "w0",
            "canvas": [96, 64, 8],
        }

        # Finished prediction-only branch probe with edits and integer stop -> resume guidance.
        for status in ("done", "cached"):
            res = dict(actual_probe, status=status)
            note = agent._branch_probe_note("branch", {"source": "gen0", "edits": edits, "stop": 4}, res)
            self.assertIsInstance(note, str)
            self.assertIn("prediction.mp4", note)
            self.assertIn("preview", note)
            self.assertIn("view_image", note)
            self.assertIn("frames(exp_swap_01)", note)
            self.assertIn("resume_from=exp_swap_01", note)
            self.assertIn("start=4", note)
            self.assertIn("omit stop", note)
            self.assertIn("audio", note)

        # Without edits or without a positive integer stop -> completed edit without stop (no resume_from).
        no_resume_args = [
            {"source": "gen0", "prompt": "swap", "stop": 4},
            {"source": "gen0", "edits": [], "stop": 4},
            {"source": "gen0", "edits": edits},
            {"source": "gen0", "edits": edits, "stop": None},
            {"source": "gen0", "edits": edits, "stop": "4"},
            {"source": "gen0", "edits": edits, "stop": True},
            {"source": "gen0", "edits": edits, "stop": 0},
        ]
        for args in no_resume_args:
            note = agent._branch_probe_note("branch", args, actual_probe)
            self.assertIsInstance(note, str, args)
            self.assertIn("prediction.mp4", note)
            self.assertIn("view_image", note)
            self.assertIn("frames(exp_swap_01)", note)
            self.assertIn("without stop", note)
            self.assertNotIn("resume_from", note)

        # Negative cases: real video.mp4, both videos, dry run, error, non-branch, non-finished status, bad job id.
        valid_args = {"source": "gen0", "edits": edits, "stop": 4}
        self.assertIsNone(agent._branch_probe_note(
            "branch", valid_args, dict(actual_probe, kind="branch", files=["record.json", "video.mp4"]),
        ))
        self.assertIsNone(agent._branch_probe_note(
            "branch", valid_args, dict(actual_probe, files=["prediction.mp4", "record.json", "video.mp4"]),
        ))
        self.assertIsNone(agent._branch_probe_note("branch", valid_args, actual_probe, dry=True))
        self.assertIsNone(agent._branch_probe_note(
            "branch", valid_args, dict(actual_probe, dry_run=True),
        ))
        self.assertIsNone(agent._branch_probe_note(
            "branch", valid_args, dict(actual_probe, error="worker failed"),
        ))
        for other_tool in ("wait", "repair", "generate", "job", "frames"):
            self.assertIsNone(agent._branch_probe_note(other_tool, valid_args, actual_probe), other_tool)
        for bad_status in ("submitted", "queued", "running", "failed", None):
            self.assertIsNone(agent._branch_probe_note(
                "branch", valid_args, dict(actual_probe, status=bad_status),
            ), bad_status)
        for bad_job in ("", "   ", None, 123):
            self.assertIsNone(agent._branch_probe_note(
                "branch", valid_args, dict(actual_probe, job=bad_job),
            ), bad_job)

    def test_run_tool_probe_note_actual_shape_and_exclusions(self):
        s = _take_session(str(self.root / "sess_probe_note"), "gen0")
        self.addCleanup(s.close)
        s.allowed.add("wait")
        checks = CheckBudget()
        box = {"box": [0.1, 0.1, 0.5, 0.5]}
        edits = [{"name": "swap", "start": 2, "mask": box, "state_ops": [{"type": "move", "mask": box, "dx": 4}]}]

        probe_edits = {
            "status": "done",
            "job": "exp_probe_1",
            "kind": "explore",
            "source": "gen0",
            "dir": str(self.jobs_dir / "exp_probe_1"),
            "files": ["maps_s4.pt", "prediction.mp4", "preview_s4_swap.png", "record.json", "x0_s4.pt"],
            "elapsed_s": 14.2,
            "worker": "w0",
            "canvas": [96, 64, 8],
            "warnings": [{"edit": "swap", "code": "note", "message": "kept"}],
        }
        probe_single = {
            "status": "cached",
            "job": "exp_probe_2",
            "kind": "explore",
            "source": "gen0",
            "dir": str(self.jobs_dir / "exp_probe_2"),
            "files": ["prediction.mp4", "record.json"],
            "worker": "w0",
        }
        real_branch = {
            "status": "done",
            "job": "br_real_1",
            "kind": "branch",
            "source": "gen0",
            "dir": str(self.jobs_dir / "br_real_1"),
            "files": ["record.json", "video.mp4"],
            "worker": "w0",
        }
        dry_branch = {
            "dry_run": True,
            "job": "exp_dry_1",
            "worker": "w0",
            "would": "submit",
            "submit": {"id": "exp_dry_1", "kind": "explore", "source": "gen0", "stop": 4},
        }
        err_branch = {
            "status": "done",
            "job": "exp_err_1",
            "kind": "explore",
            "files": ["prediction.mp4", "record.json"],
            "error": "worker crashed",
        }
        wait_probe = dict(probe_edits, job="exp_wait_1")

        def fake_tool(name, args, program, dry, folder):
            if name == "wait":
                return dict(wait_probe)
            if name == "branch":
                if dry:
                    return dict(dry_branch)
                if args.get("prompt") == "err":
                    return dict(err_branch)
                if args.get("stop") and args.get("edits"):
                    return dict(probe_edits)
                if args.get("stop"):
                    return dict(probe_single)
                return dict(real_branch)
            raise AssertionError(f"unexpected {name}")

        with patch.object(agent, "call_tool_cli", side_effect=fake_tool):
            # 1. Prediction-only branch probe with edits + stop attaches probe_note without dropping fields.
            r1 = s.run_tool("branch", {"source": "gen0", "edits": edits, "stop": 4, "preview_at": [4]})
            self.assertIn("probe_note", r1)
            self.assertIn("resume_from=exp_probe_1", r1["probe_note"])
            self.assertIn("start=4", r1["probe_note"])
            self.assertIn("view_image", r1["probe_note"])
            self.assertIn("frames(exp_probe_1)", r1["probe_note"])
            self.assertEqual({k: v for k, v in r1.items() if k != "probe_note"}, probe_edits)
            checks.after(s, [("tool_call", "branch", r1)])
            self.assertEqual(checks.candidates, [])
            self.assertEqual(s.jobs, ["exp_probe_1"])

            # Wrapped tool_call path also receives probe_note and keeps all fields.
            wrapped = json.loads(s.tool_result(
                "tool_call",
                json.dumps({"name": "branch", "args": {"source": "gen0", "edits": edits, "stop": 4, "preview_at": [4]}}),
            ))
            self.assertIn("probe_note", wrapped)
            self.assertIn("resume_from=exp_probe_1", wrapped["probe_note"])
            for k, v in probe_edits.items():
                self.assertEqual(wrapped[k], v, k)

            # 2. Cached prediction-only branch probe without edits attaches non-resume probe_note.
            r2 = s.run_tool("branch", {"source": "gen0", "prompt": "probe", "stop": 4})
            self.assertIn("probe_note", r2)
            self.assertIn("without stop", r2["probe_note"])
            self.assertNotIn("resume_from", r2["probe_note"])
            self.assertEqual({k: v for k, v in r2.items() if k != "probe_note"}, probe_single)
            checks.after(s, [("tool_call", "branch", r2)])
            self.assertEqual(checks.candidates, [])

            # 3. Completed branch with video.mp4 gets no probe_note and remains nominated.
            r3 = s.run_tool("branch", {"source": "gen0", "edits": edits})
            self.assertNotIn("probe_note", r3)
            self.assertEqual(r3, real_branch)
            checks.after(s, [("tool_call", "branch", r3)])
            self.assertEqual(checks.candidates, ["br_real_1"])

            # 4. Dry run gets no probe_note.
            r4 = s.run_tool("branch", {"source": "gen0", "edits": edits, "stop": 4, "dry_run": True})
            self.assertNotIn("probe_note", r4)
            self.assertEqual(r4, dry_branch)

            # 5. Error branch result gets no probe_note.
            r5 = s.run_tool("branch", {"source": "gen0", "prompt": "err", "stop": 4})
            self.assertNotIn("probe_note", r5)
            self.assertEqual(r5, err_branch)

            # 6. Non-branch tool (wait) returning a prediction-only result gets no probe_note.
            r6 = s.run_tool("wait", {"job": "exp_wait_1"})
            self.assertNotIn("probe_note", r6)
            self.assertEqual(r6, wait_probe)


if __name__ == "__main__":
    unittest.main()
