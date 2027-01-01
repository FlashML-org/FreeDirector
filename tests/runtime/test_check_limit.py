# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Real Session selection, a scripted CLI and negative inspection controls."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from freedirector import agent
from freedirector.orchestration.check_limit import CheckBudget
from freedirector.harness import client
from tests.verification.test_generated_take_review import _make_job
from tests.verification.test_prefinish_review import _make_session, _solid_frames, _verified_export_receipt, _write_mp4


class LimitTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.s = _make_session(self.root/"session", self.root/"src.mp4", review_before_finish=True)
        self.addCleanup(self.s.close)
        self.s.jobs = ["first", "second"]
        self.limit = CheckBudget()
        self.finish = Mock(return_value={"error": "fixture"})
        self.inspect = [("frames", None, {}), ("tool_call", "make_mask", {})]

    def batch(self, rows, **kwargs):
        return self.limit.after(self.s, rows, **kwargs)

    def test_default_limits(self):
        self.assertEqual((CheckBudget.CONSECUTIVE, CheckBudget.LIMIT, CheckBudget.REPEATS), (18, 60, 5))
        self.assertEqual(CheckBudget.REPEAT_NUDGE, 2)

    def test_new_candidate_breaks_streak_but_not_cumulative_limit(self):
        self.s.jobs.extend(["third", "fourth"])
        group = CheckBudget.LIMIT // 4
        self.assertLess(group, CheckBudget.CONSECUTIVE)
        self.assertEqual(group * 4, CheckBudget.LIMIT)
        self.batch([("tool_call", "frames", dict(job="first", status="done", met=False))])
        for idx, job in enumerate(("second", "third", "fourth"), start=1):
            for _ in range(group):
                self.assertIsNone(self.batch(self.inspect))
            self.assertEqual((self.limit.checks, self.limit.consecutive), (group * idx, group))
            self.assertIsNone(self.limit.reason)
            self.batch(self.inspect + [("tool_call", "repair", dict(job=job, status="done"))])
            self.assertEqual((self.limit.checks, self.limit.consecutive), (group * idx, 0))
            self.finish.assert_not_called()
        for _ in range(group - 2):
            self.assertIsNone(self.batch(self.inspect))
        self.assertIsNone(self.limit.reason)
        self.assertIn("limit", self.batch(self.inspect))
        self.assertIsNone(self.limit.reason)
        self.batch(self.inspect)
        self.assertEqual(self.limit.checks, CheckBudget.LIMIT)
        self.assertEqual(self.limit.reason, "inspection_budget")
        self.finish.assert_not_called()
        self.limit.fallback(self.s, self.finish, self.limit.reason)
        self.assertEqual([c.args[0]["final_run"] for c in self.finish.call_args_list],
                         ["first", "second", "third", "fourth"])
        self.assertIsNone(self.s.done)

    def test_lookup_interrupts_consecutive_checks_but_does_not_reset_total(self):
        group = CheckBudget.LIMIT // 4
        self.assertLess(group, CheckBudget.CONSECUTIVE)
        self.assertEqual(group * 4, CheckBudget.LIMIT)
        self.s.exported.add("first")
        self.batch([("export_video", None, dict(finish_args=dict(final_run="first")))])
        for g in range(4):
            self.batch([("edit_recipe", None, {})])
            for k in range(group):
                note = self.batch(self.inspect)
                if g == 3 and k == group - 2:
                    self.assertIn("limit", note)
                else:
                    self.assertIsNone(note)
            if g < 3:
                self.assertIsNone(self.limit.reason)
        self.assertEqual((self.limit.checks, self.limit.consecutive), (CheckBudget.LIMIT, group))
        self.assertEqual(self.limit.reason, "inspection_budget")

    def test_no_failed_or_foreign_or_unfinished_or_implicit_probe(self):
        for bad in (dict(job="first", status="failed"), dict(job="first", status="submitted"),
                    dict(take_job="first", dry_run=True), dict(job="outside", status="done"),
                    dict(take_job="second", partial=True), dict(take_job="first", error="bad"),
                    dict(take_job="first", take="/overlay.mp4"), dict(take_job="first", manual_export_call=True),
                    dict(finish_args={"final_run": "/unowned.mp4"})):
            self.batch([("tool_call", "repair", bad)])
        for _ in range(10):
            self.batch(self.inspect, stale=CheckBudget.REPEATS)
        self.finish.assert_not_called()
        self.assertFalse(self.limit.candidates)
        self.assertEqual(self.limit.checks, 0)
        self.assertIsNone(self.limit.reason)

    def test_selection_accepts_only_an_explicit_choice_from_this_session(self):
        self.batch([("tool_call", "repair", dict(job="first", status="done"))])
        choice = dict(final_run="first", report="Best available")
        self.assertTrue(self.limit.accepts("finish", choice))
        self.assertFalse(self.limit.accepts("repair", choice))
        for args in (None, {}, dict(choice, report=" "), dict(choice, final_run="second"),
                     dict(choice, final_run="/outside.mp4")):
            self.assertFalse(self.limit.accepts("finish", args))

    def test_review_choice_limits_final_decision_to_two_finalists_and_reset_clears(self):
        self.s.jobs.append("third")
        for job in ("first", "second", "third"):
            self.batch([("tool_call", "repair", dict(job=job, status="done"))])
        hold = dict(ok=False, pending_review=True, final_run="/resolved/alias.mp4")

        self.assertIsNone(self.limit.review_choice("first", dict(ok=True, final_run="first")))
        self.assertIsNone(self.limit.review_choice("first", dict(pending_review=True, error="bad")))
        self.assertIsNone(self.limit.review_choice("outside", hold))
        self.assertEqual(self.limit.finalists, [])

        first_note = self.limit.review_choice("first", hold)
        self.assertIsInstance(first_note, str)
        self.assertEqual(self.limit.finalists, ["first"])
        self.assertIsNone(self.limit.review_choice("first", hold))
        for target in ("first", "second", "third"):
            self.assertTrue(self.limit.accepts("finish", dict(final_run=target, report="pick")))

        second_note = self.limit.review_choice("second", hold)
        self.assertIsInstance(second_note, str)
        self.assertIn(json.dumps("first"), second_note)
        self.assertIn(json.dumps("second"), second_note)
        self.assertEqual(self.limit.finalists, ["first", "second"])
        self.assertIsNone(self.limit.review_choice("third", hold))
        self.assertTrue(self.limit.accepts("finish", dict(final_run="first", report="pick first")))
        self.assertTrue(self.limit.accepts("finish", dict(final_run="second", report="pick second")))
        self.assertFalse(self.limit.accepts("finish", dict(final_run="third", report="pick third")))
        self.assertFalse(self.limit.accepts("finish", dict(final_run="/resolved/alias.mp4", report="alias")))

        self.limit.reset()
        self.assertEqual(self.limit.finalists, [])
        self.assertEqual(self.limit.candidates, [])

    def test_prefer_bound_protected_layer_over_raw_take(self):
        layer = str(self.root/"protected.mp4")
        self.s.made.add(layer)
        self.s.video.layer_exports[layer] = "handle"
        self.batch([("tool_call", "restyle_by_repair", dict(take_job="first", take=layer,
                                                           finish_args=dict(final_run=layer)))])
        self.batch(self.inspect, stale=CheckBudget.REPEATS)
        self.assertEqual(self.limit.reason, "repeated_observations")
        self.limit.fallback(self.s, self.finish, self.limit.reason)
        self.assertEqual(self.finish.call_args.args[0]["final_run"], layer)
        self.finish.assert_called_once()

    def test_shown_export_not_committed_at_warning_and_explicit_finish_wins(self):
        self.s.exported.add("first")
        self.batch([("export_video", None, dict(finish_args=dict(final_run="first")))])
        nudge = self.batch(self.inspect, stale=CheckBudget.REPEAT_NUDGE)
        self.assertEqual(nudge, CheckBudget.REPEAT_NOTE)
        self.assertNotIn("limit", nudge)
        self.assertIsNone(self.limit.reason)
        self.assertIsNone(self.batch(self.inspect, stale=3))
        self.assertIsNone(self.limit.reason)
        self.assertIn("limit", self.batch(self.inspect, stale=CheckBudget.REPEATS - 1))
        self.assertIsNone(self.limit.reason)
        self.finish.assert_not_called()
        self.s.done = "selected a different candidate"
        self.batch(self.inspect, stale=CheckBudget.REPEATS)
        self.finish.assert_not_called()

    def test_real_cli_requests_selection_after_three_repeated_images(self):
        self._select_green("repeated_observations", turns=CheckBudget.REPEATS + 8,
                           expected_calls=CheckBudget.REPEATS + 4)

    def test_cli_reserves_final_available_reply_for_a_choice(self):
        self._select_green("turn_reserve", turns=3, expected_calls=3)

    def test_cli_discards_a_truncated_request_instead_of_editing_again(self):
        self._select_green("length", turns=10, expected_calls=4)

    def test_cli_selection_confirmation_switch_delivers_unreviewed_branch(self):
        root = self.root.resolve()
        jobs_dir = root / "runs" / "jobs"
        out_dir = root / "runs" / "harness"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        folder = root / "cli_switch"
        brief = root / "brief.txt"
        brief.write_text("Turn the clip green.")

        _make_job(jobs_dir, "gen0", _solid_frames(8, (40, 60, 200)), kind="generate")
        _make_job(jobs_dir, "b1", _solid_frames(8, (220, 40, 40)), kind="branch", source="gen0")
        _make_job(jobs_dir, "b2", _solid_frames(8, (40, 210, 50)), kind="branch", source="gen0")

        calls = []

        def fake_tool(name, args, *unused):
            self.assertEqual(name, "branch")
            job_id = "b1" if args.get("prompt") == "red" else "b2"
            return {"job": job_id, "kind": "branch", "status": "done", "files": ["video.mp4", "record.json"]}

        def tool(action, **values):
            return {
                "id": f"{len(calls)}_{action}",
                "type": "function",
                "function": {"name": action, "arguments": json.dumps(values)},
            }

        done_plan = {"steps": [{"step": "render branches", "status": "done", "result": "b1, b2"}]}

        def provider(args, messages, tools):
            idx = len(calls)
            if idx == 0:
                batch = [
                    tool("plan", **done_plan),
                    tool("tool_call", name="branch", args={"source": "gen0", "prompt": "red"}),
                ]
            elif idx == 1:
                batch = [tool("tool_call", name="branch", args={"source": "gen0", "prompt": "green"})]
            elif idx == 2:
                batch = [tool("tool_call", name="frames", args={"video": "b1"})]
                calls.append(batch)
                return {"choices": [{"finish_reason": "length",
                                     "message": {"role": "assistant", "tool_calls": batch}}]}
            elif idx == 3:
                self.assertEqual([t["function"]["name"] for t in tools], ["finish"])
                self.assertEqual(len(messages), 2)
                self.assertIn("Selection only", str(messages[1]))
                batch = [tool("finish", final_run="b1", report="Provisional b1")]
            elif idx == 4:
                self.assertEqual([t["function"]["name"] for t in tools], ["finish"])
                pending_msg = next(
                    json.loads(m["content"]) for m in messages
                    if m["role"] == "tool" and m["tool_call_id"] == "3_finish"
                )
                self.assertTrue(pending_msg["pending_review"])
                self.assertEqual(pending_msg["final_run"], "b1")
                self.assertTrue(agent.pictured(messages[-1]))
                batch = [tool("finish", final_run="b2", report="Switched to b2 after review")]
            elif idx == 5:
                self.assertEqual([t["function"]["name"] for t in tools], ["finish"])
                pending_msg = next(
                    json.loads(m["content"]) for m in messages
                    if m["role"] == "tool" and m["tool_call_id"] == "4_finish"
                )
                self.assertTrue(pending_msg["pending_review"])
                self.assertEqual(pending_msg["final_run"], "b2")
                self.assertTrue(agent.pictured(messages[-1]))
                self.assertIn(json.dumps("b1"), str(messages[-1]))
                self.assertIn(json.dumps("b2"), str(messages[-1]))
                batch = [tool("finish", final_run="b2", report="Confirmed b2 after comparison")]
            else:
                self.fail(f"unexpected extra model call {idx}")
            calls.append(batch)
            return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

        with (
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(root)),
            patch.object(agent, "RH", str(root)),
            patch.object(client, "JOBS", str(jobs_dir)),
            patch.object(client, "OUT", str(out_dir)),
            patch.object(agent, "complete", side_effect=provider),
            patch.object(agent, "call_tool_cli", side_effect=fake_tool),
            patch.object(agent.Session, "final_check", return_value={"checked": True}),
        ):
            agent.main([
                str(folder), str(brief), "--take", "gen0", "--finish-edit",
                "--max-turns", "8", "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        events = [json.loads(line) for line in (folder / "transcript.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual(len(calls), 6)
        rollovers = [e for e in events if e["role"] == "rollover"]
        self.assertEqual(len(rollovers), 1)
        self.assertEqual(rollovers[0]["reason"], "length")
        self.assertTrue(rollovers[0]["selecting"])
        self.assertEqual(rollovers[0]["candidates"], ["b1", "b2"])
        self.assertFalse(any(e["role"] == "policy" for e in events))

        finishes = [json.loads(e["content"]) for e in events if e["role"] == "tool" and e.get("name") == "finish"]
        self.assertEqual(len(finishes), 3)
        self.assertTrue(finishes[0]["pending_review"])
        self.assertEqual(finishes[0]["final_run"], "b1")
        self.assertTrue(finishes[1]["pending_review"])
        self.assertEqual(finishes[1]["final_run"], "b2")
        self.assertTrue(finishes[2]["ok"])
        self.assertEqual(finishes[2]["final_run"], "b2")
        self.assertEqual(finishes[2]["export_review_status"], "reviewed")
        self.assertNotEqual(finishes[2]["export_review_status"], "forced_stop_unreviewed")

        outcome = json.loads((folder / "outcome.json").read_text())
        self.assertEqual(outcome["ended"], "finish")
        self.assertEqual(outcome["final_run"], "b2")
        self.assertEqual(outcome["renders"], ["b1", "b2"])
        self.assertIn("Confirmed b2 after comparison", (folder / "report.md").read_text())

    def _select_green(self, reason, *, turns, expected_calls):
        from PIL import Image

        folder = self.root/"cli"
        brief = self.root/"brief.txt"
        brief.write_text("Turn the gray surface green.")
        runs = self.root/"runs"
        source = _write_mp4(runs/"source.mp4", _solid_frames(6, (50, 50, 50)))
        exports, calls, receipts = [], [], {}
        for i, color in enumerate(((40, 180, 40), (180, 40, 40))):
            layer = _write_mp4(runs/f"layer{i}.mp4", _solid_frames(6, color))
            out = _write_mp4(runs/f"out{i}.mp4", _solid_frames(6, color))
            receipts[layer] = _verified_export_receipt(source, out, edited="src", layer_video=layer)
        first, second = [r["views"]["edited"]["path"] for r in receipts.values()]
        original = Path(first).read_bytes()

        def run_tool(name, args, program, *unused):
            if name == "layer_retouch":
                res = dict(draft=args["out"], source="src")
                data = json.loads(Path(program).read_text()) if Path(program).exists() else dict(program=[])
                data["program"].append(dict(tool=name, arguments=args, result=res))
                Path(program).write_text(json.dumps(data))
                return res
            self.assertEqual(name, "export_video")
            exports.append(args["layer_video"])
            return receipts[args["layer_video"]]

        def provider(args, messages, tools):
            def tool(action, **values):
                return dict(id=str(len(calls))+action, type="function",
                            function=dict(name=action, arguments=json.dumps(values)))
            if len(calls) < 2:
                layer = list(receipts)[len(calls)]
                retouch = dict(source="src", draft=source, out=layer,
                               patches=[dict(frame=2, keys=[[0, 4, 4, 40, 4, 40, 40], [4, 4, 4, 40, 4, 40, 40]])])
                batch = [tool("tool_call", name="layer_retouch", args=retouch)]
                batch.append(tool("export_video", edited="src", layer_video=layer, start=0, frames=6))
            elif len(tools) == 1:
                self.assertEqual(tools[0]["function"]["name"], "finish")
                self.assertEqual(len(messages), 2)
                self.assertIn("Selection only", str(messages[1]))
                # Read the actual preview pixels; neither candidate order nor
                # the latest export tells the selector which one is green.
                parts = messages[1]["content"]
                greens = {}
                for i, part in enumerate(parts):
                    if part["type"] == "text" and part["text"].startswith('{"final_run"'):
                        target = json.loads(part["text"])["final_run"]
                        jpeg = parts[i+1]["image_url"]["url"].split(",", 1)[1]
                        with Image.open(BytesIO(base64.b64decode(jpeg))) as img:
                            greens[target] = img.getpixel((144, 81))[1]
                self.assertEqual(set(greens), {first, second})
                self.assertGreater(greens[first], greens[second])
                batch = [tool("finish", final_run=max(greens, key=greens.get), report="Best available")]
            elif reason == "length":
                self.assertEqual(len(calls), 2)
                batch = [tool("export_video", edited="src", layer_video="truncated")]
                calls.append(batch)
                return {"choices": [dict(finish_reason="length", message=dict(role="assistant", tool_calls=batch))]}
            else:
                last = next(json.loads(m["content"]) for m in messages if m["role"] == "tool"
                            and m["tool_call_id"] == "0export_video")
                batch = [tool("view_image", path=last["sheet"])]
            calls.append(batch)
            return {"choices": [dict(message=dict(role="assistant", tool_calls=batch))]}

        with (patch.object(agent, "complete", provider), patch.dict(os.environ, FREEDIRECTOR_HOME=str(self.root)),
              patch.object(agent, "RH", str(self.root)), patch.object(agent, "call_tool_cli", run_tool),
              patch.object(agent.Session, "final_check", return_value={"checked": True})):
            agent.main([str(folder), str(brief), "--video", source, "--finish-edit",
                        "--max-turns", str(turns), "--model", "mock", "--base-url", "http://localhost:1122/v1"])
        events = list(map(json.loads, (folder/"transcript.jsonl").read_text().splitlines()))
        self.assertEqual(len(calls), expected_calls)
        self.assertEqual(exports, list(receipts))
        policy, = [e for e in events if e["role"] == "rollover"]
        self.assertEqual(policy["reason"], reason)
        self.assertFalse(any(e["role"] == "policy" for e in events))
        self.assertEqual(json.loads([e for e in events if e["role"] == "tool"][-1]["content"])
                         ["export_review_status"], "reviewed")
        self.assertEqual(json.loads((folder/"outcome.json").read_text())["final_run"], first)
        self.assertEqual(Path(first).read_bytes(), original)

    def test_reimport_only_binds_the_staged_original_on_the_same_grid(self):
        path = _write_mp4(self.root/"work.mp4", _solid_frames(22, (20, 30, 40)))
        self.s.made.add(path)
        args = dict(path=path, frames=18, width=96, height=64)
        master = dict(canvas=[96, 64, 22], tail_frames=4,
                      job=dict(kind="import", id="src", path=str(self.s.video.path)))
        with patch.object(agent, "layer_owner", return_value="src"), patch.object(client, "record", return_value=master):
            self.assertEqual(self.s._layer_reimport(args), dict(args, audio_from="src"))
            for override in (dict(audio_from="user"), dict(noise_from="donor"), dict(start_s=1),
                             dict(width=128), dict(frames=10), dict(span_s=2), dict(path="/foreign")):
                custom = dict(args, **override)
                self.assertEqual(self.s._layer_reimport(custom), custom)
            master["job"]["path"] = "/unrelated.mp4"
            self.assertEqual(self.s._layer_reimport(args), args)

    def test_resume_keeps_cost_and_candidates_without_previous_reasoning(self):
        path = self.root / "transcript.jsonl"
        self.s.jobs = []
        rows = [
            dict(role="assistant", turn=0, content="old context", usage=dict(cost=.1)),
            dict(role="tool", name="tool_call", invoked="repair", render="v1", tool_call_id="a",
                 content=json.dumps(dict(status="done", job="v1"))),
            dict(role="aside", turn=1, finish_reason="length", usage=dict(cost=5)),
            dict(role="rollover", turn=2, reason="length", selecting=True, candidates=["v1"]),
        ]
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        opening = [dict(role="user", content="initial brief")]
        messages, cost, turn, _ = agent.resumed(path, list(opening), self.s, self.limit)
        self.assertEqual(messages, opening)
        self.assertEqual((cost, turn, self.limit.reason, self.limit.candidates), (5.1, 2, "length", ["v1"]))

    def test_unobserved_or_negative_is_still_deliverable(self):
        self.batch([("tool_call", "repair", dict(job="first", status="done", look=dict(met=False)))])
        self.batch([("tool_call", "repair", dict(job="second", status="done", check=dict(gone=True)))])
        self.assertEqual(self.limit.ranked(self.s), ["second", "first"])
        self.batch([("tool_call", "repair", dict(job="second", status="done",
                                                  look=dict(not_checked="offline", met=False)))])
        self.assertEqual(self.limit.ranked(self.s), ["second", "first"])

    def test_cli_delivery_required_upfront_generated_file_deadline_and_controls(self):
        root = self.root.resolve()
        jobs_dir = root / "runs" / "jobs"
        out_dir = root / "runs" / "harness"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        brief = root / "brief.txt"
        brief.write_text("Turn the clip red.")

        _make_job(jobs_dir, "gen0", _solid_frames(8, (40, 60, 200)), kind="generate")
        _make_job(jobs_dir, "b1", _solid_frames(8, (220, 40, 40)), kind="branch", source="gen0")
        done_plan = {"steps": [{"step": "render", "status": "done", "result": "ok"}]}

        def mk_tool(idx, action, **values):
            return {
                "id": f"{idx}_{action}",
                "type": "function",
                "function": {"name": action, "arguments": json.dumps(values)},
            }

        # 1. Generated --take --finish-edit --max-hours 1.25 rejects empty finish on reply 1,
        #    immediately after a no-candidate length restart, and in the same batch as a valid branch.
        gen_folder = root / "cli_gen_req"
        gen_calls = []

        def gen_tool(name, args, *unused):
            self.assertEqual(name, "branch")
            return {"job": "b1", "kind": "branch", "status": "done", "files": ["video.mp4", "record.json"]}

        def gen_provider(args, messages, tools):
            idx = len(gen_calls)
            fdesc = next(t["function"]["description"] for t in tools if t["function"]["name"] == "finish")
            self.assertEqual(fdesc, agent.FINISH_DESC_REQUIRED)
            self.assertNotIn("none if nothing made is kept", fdesc)
            if idx == 0:
                batch = [mk_tool(idx, "plan", **done_plan), mk_tool(idx, "finish", report="No result")]
            elif idx == 1:
                batch = [mk_tool(idx, "tool_call", name="frames", args={"video": "gen0"})]
                gen_calls.append(batch)
                return {"choices": [{"finish_reason": "length",
                                     "message": {"role": "assistant", "tool_calls": batch}}]}
            elif idx == 2:
                self.assertIn("Fresh editing session. There is no deliverable edit yet.", str(messages[-1]))
                batch = [mk_tool(idx, "finish", report="No result")]
            elif idx == 3:
                batch = [
                    mk_tool(idx, "tool_call", name="branch", args={"source": "gen0", "prompt": "red"}),
                    mk_tool(idx, "finish", report="No result"),
                ]
            elif idx == 4:
                batch = [mk_tool(idx, "finish", final_run="b1", report="Deliver b1")]
            elif idx == 5:
                self.assertTrue(agent.pictured(messages[-1]))
                batch = [mk_tool(idx, "finish", final_run="b1", report="Confirmed b1")]
            else:
                self.fail(f"unexpected extra model call {idx}")
            gen_calls.append(batch)
            return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

        with (
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(root)),
            patch.object(agent, "RH", str(root)),
            patch.object(client, "JOBS", str(jobs_dir)),
            patch.object(client, "OUT", str(out_dir)),
            patch.object(agent, "complete", side_effect=gen_provider),
            patch.object(agent, "call_tool_cli", side_effect=gen_tool),
            patch.object(agent.Session, "final_check", return_value={"checked": True}),
        ):
            agent.main([
                str(gen_folder), str(brief), "--take", "gen0", "--finish-edit",
                "--max-hours", "1.25", "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        self.assertEqual(len(gen_calls), 6)
        gen_events = [json.loads(line) for line in (gen_folder / "transcript.jsonl").read_text().splitlines() if line.strip()]
        gen_finishes = [json.loads(e["content"]) for e in gen_events if e["role"] == "tool" and e.get("name") == "finish"]
        self.assertEqual(len(gen_finishes), 5)
        for rejected in gen_finishes[:3]:
            self.assertIn("final_run", rejected.get("error", ""))
        self.assertTrue(gen_finishes[3]["pending_review"])
        self.assertTrue(gen_finishes[4]["ok"])
        self.assertEqual(gen_finishes[4]["export_review_status"], "reviewed")
        gen_outcome = json.loads((gen_folder / "outcome.json").read_text())
        self.assertEqual(gen_outcome["ended"], "finish")
        self.assertEqual(gen_outcome["final_run"], "b1")

        # 2. Timed session with no results still exits cleanly at the existing deadline.
        dl_folder = root / "cli_gen_deadline"
        dl_calls = []
        clock = [1_700_000_000.0]

        def dl_provider(args, messages, tools):
            idx = len(dl_calls)
            fdesc = next(t["function"]["description"] for t in tools if t["function"]["name"] == "finish")
            self.assertNotIn("none if nothing made is kept", fdesc)
            if idx == 0:
                self.assertEqual(fdesc, agent.FINISH_DESC_REQUIRED)
                self.assertGreater(len(tools), 1)
                clock[0] += 3100.0
                batch = [mk_tool(idx, "plan", **done_plan), mk_tool(idx, "finish", report="No result")]
            elif idx == 1:
                self.assertEqual(fdesc, agent.FINISH_DESC_OPTIONAL)
                self.assertEqual([t["function"]["name"] for t in tools], ["finish"])
                self.assertIn(agent.TIME_UP.format(renders="none"), str(messages[-1]["content"]))
                batch = [mk_tool(idx, "finish", report="No result by deadline")]
            else:
                self.fail(f"unexpected extra deadline model call {idx}")
            dl_calls.append(batch)
            return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

        with (
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(root)),
            patch.object(agent, "RH", str(root)),
            patch.object(client, "JOBS", str(jobs_dir)),
            patch.object(client, "OUT", str(out_dir)),
            patch.object(agent.time, "time", lambda: clock[0]),
            patch.object(agent, "complete", side_effect=dl_provider),
            patch.object(agent.Session, "final_check", return_value=None),
        ):
            agent.main([
                str(dl_folder), str(brief), "--take", "gen0", "--finish-edit",
                "--max-hours", "1", "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        self.assertEqual(len(dl_calls), 2)
        dl_events = [json.loads(line) for line in (dl_folder / "transcript.jsonl").read_text().splitlines() if line.strip()]
        dl_finishes = [json.loads(e["content"]) for e in dl_events if e["role"] == "tool" and e.get("name") == "finish"]
        self.assertEqual(len(dl_finishes), 2)
        self.assertIn("final_run", dl_finishes[0].get("error", ""))
        self.assertTrue(dl_finishes[1]["ok"])
        self.assertIsNone(dl_finishes[1]["final_run"])
        dl_outcome = json.loads((dl_folder / "outcome.json").read_text())
        self.assertEqual(dl_outcome["ended"], "time limit")
        self.assertIsNone(dl_outcome["final_run"])

        # 3. File --video --finish-edit --max-hours 1.25 rejects empty finish on reply 1
        #    and in the same batch as a verified export_video.
        runs = root / "runs"
        source = _write_mp4(runs / "src_req.mp4", _solid_frames(6, (50, 50, 50)))
        layer = _write_mp4(runs / "layer_req.mp4", _solid_frames(6, (40, 180, 40)))
        out = _write_mp4(runs / "out_req.mp4", _solid_frames(6, (40, 180, 40)))
        receipt = _verified_export_receipt(source, out, edited="src", layer_video=layer)
        edited_path = receipt["views"]["edited"]["path"]
        retouch = {
            "source": "src",
            "draft": source,
            "out": layer,
            "patches": [{"frame": 2, "keys": [[0, 4, 4, 40, 4, 40, 40], [4, 4, 4, 40, 4, 40, 40]]}],
        }

        def file_tool(name, args, program, *unused):
            if name == "layer_retouch":
                res = {"draft": args["out"], "source": "src"}
                data = json.loads(Path(program).read_text()) if Path(program).exists() else {"program": []}
                data["program"].append({"tool": name, "arguments": args, "result": res})
                Path(program).write_text(json.dumps(data))
                return res
            self.assertEqual(name, "export_video")
            return receipt

        file_folder = root / "cli_file_req"
        file_calls = []

        def file_provider(args, messages, tools):
            idx = len(file_calls)
            if idx == 0:
                batch = [mk_tool(idx, "finish", report="No result")]
            elif idx == 1:
                batch = [
                    mk_tool(idx, "tool_call", name="layer_retouch", args=retouch),
                    mk_tool(idx, "export_video", edited="src", layer_video=layer, start=0, frames=6),
                    mk_tool(idx, "finish", report="No result"),
                ]
            elif idx == 2:
                self.assertTrue(agent.pictured(messages[-1]))
                batch = [mk_tool(idx, "finish", final_run=edited_path, report="Confirmed export")]
            else:
                self.fail(f"unexpected extra file model call {idx}")
            file_calls.append(batch)
            return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

        with (
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(root)),
            patch.object(agent, "RH", str(root)),
            patch.object(agent, "complete", side_effect=file_provider),
            patch.object(agent, "call_tool_cli", side_effect=file_tool),
            patch.object(agent.Session, "final_check", return_value={"checked": True}),
        ):
            agent.main([
                str(file_folder), str(brief), "--video", source, "--finish-edit",
                "--max-hours", "1.25", "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        self.assertEqual(len(file_calls), 3)
        file_events = [json.loads(line) for line in (file_folder / "transcript.jsonl").read_text().splitlines() if line.strip()]
        file_finishes = [json.loads(e["content"]) for e in file_events if e["role"] == "tool" and e.get("name") == "finish"]
        self.assertEqual(len(file_finishes), 3)
        self.assertIn("final_run", file_finishes[0].get("error", ""))
        self.assertIn("final_run", file_finishes[1].get("error", ""))
        self.assertTrue(file_finishes[2]["ok"])
        self.assertEqual(file_finishes[2]["export_review_status"], "reviewed")
        file_outcome = json.loads((file_folder / "outcome.json").read_text())
        self.assertEqual(file_outcome["ended"], "finish")
        self.assertEqual(file_outcome["final_run"], edited_path)

        # 4. File session last-reply fallback must not invent a visual review for an unseen sheet.
        file_last_folder = root / "cli_file_last"
        file_last_calls = []

        def file_last_provider(args, messages, tools):
            idx = len(file_last_calls)
            self.assertEqual(idx, 0)
            batch = [
                mk_tool(idx, "tool_call", name="layer_retouch", args=retouch),
                mk_tool(idx, "export_video", edited="src", layer_video=layer, start=0, frames=6),
            ]
            file_last_calls.append(batch)
            return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

        with (
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(root)),
            patch.object(agent, "RH", str(root)),
            patch.object(agent, "complete", side_effect=file_last_provider),
            patch.object(agent, "call_tool_cli", side_effect=file_tool),
            patch.object(agent.Session, "final_check", return_value={"checked": True}),
        ):
            agent.main([
                str(file_last_folder), str(brief), "--video", source, "--finish-edit",
                "--max-turns", "1", "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        self.assertEqual(len(file_last_calls), 1)
        fl_events = [json.loads(line) for line in (file_last_folder / "transcript.jsonl").read_text().splitlines() if line.strip()]
        fl_policies = [e for e in fl_events if e["role"] == "policy"]
        self.assertEqual(len(fl_policies), 1)
        fl_res = json.loads(fl_policies[0]["content"])
        self.assertTrue(fl_res["ok"])
        self.assertEqual(fl_res["export_review_status"], "forced_stop_unreviewed")
        self.assertEqual(json.loads((file_last_folder / "outcome.json").read_text())["final_run"], edited_path)

        # 5. Unbounded report-only and non-delivery modes keep accepting empty finish on reply 1.
        controls = (
            ("unbounded_gen", ["--take", "gen0", "--finish-edit"]),
            ("no_finish_edit", ["--take", "gen0", "--max-hours", "1.25"]),
            ("disabled_review", ["--take", "gen0", "--finish-edit", "--keep-images", "0", "--max-hours", "1.25"]),
            ("dry_run", ["--take", "gen0", "--finish-edit", "--dry-run-only", "--max-hours", "1.25"]),
            ("plan_only", ["--take", "gen0", "--finish-edit", "--plan-only", "--max-hours", "1.25"]),
            ("tools_only", ["--take", "gen0", "--finish-edit", "--tools", "frames", "--max-hours", "1.25"]),
            ("unbounded_file", ["--video", source, "--finish-edit"]),
            ("file_no_finish_edit", ["--video", source, "--max-hours", "1.25"]),
        )
        for label, extra in controls:
            with self.subTest(control=label):
                ctrl_folder = root / f"cli_ctrl_{label}"
                ctrl_calls = []

                def ctrl_provider(args, messages, tools, calls=ctrl_calls):
                    idx = len(calls)
                    self.assertEqual(idx, 0)
                    fdesc = next(t["function"]["description"] for t in tools if t["function"]["name"] == "finish")
                    self.assertEqual(fdesc, agent.FINISH_DESC_OPTIONAL)
                    self.assertNotIn("none if nothing made is kept", fdesc)
                    batch = [mk_tool(idx, "finish", report="No result")]
                    calls.append(batch)
                    return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

                with (
                    patch.dict(os.environ, FREEDIRECTOR_HOME=str(root)),
                    patch.object(agent, "RH", str(root)),
                    patch.object(client, "JOBS", str(jobs_dir)),
                    patch.object(client, "OUT", str(out_dir)),
                    patch.object(agent, "complete", side_effect=ctrl_provider),
                    patch.object(agent.Session, "final_check", return_value=None),
                ):
                    agent.main([
                        str(ctrl_folder), str(brief), *extra,
                        "--model", "mock", "--base-url", "http://localhost:1122/v1",
                    ])
                self.assertEqual(len(ctrl_calls), 1)
                ctrl_outcome = json.loads((ctrl_folder / "outcome.json").read_text())
                self.assertEqual(ctrl_outcome["ended"], "finish")
                self.assertIsNone(ctrl_outcome["final_run"])

    def test_plan_one_open_step_receipt_controls_and_pending_report_blocks_finish(self):
        def make_plain_session(name, *, finish_edit, allowed=None):
            folder = self.root / name
            folder.mkdir(parents=True, exist_ok=True)
            args = SimpleNamespace(
                session=str(folder),
                finish_edit=finish_edit,
                prompt_file="",
                look_prompt_file="",
                docs=(),
            )
            sess = agent.Session(args)
            sess.allowed = allowed
            self.addCleanup(sess.close)
            return sess

        sess = make_plain_session("plan_edit", finish_edit=True, allowed=None)
        self.assertTrue(sess.can_render())

        # Multi-open negative control: unchanged receipt with no before_finish hint.
        multi = [
            {"step": "render branch", "status": "in_progress"},
            {"step": "prepare the report", "status": "pending"},
        ]
        multi_res = sess.set_plan(multi)
        self.assertEqual(multi_res, {"saved": "plan.md", "steps": 2, "open": 2, "next": "render branch"})
        self.assertNotIn("before_finish", multi_res)

        # One-step conditional receipt applies regardless of step text (no text matching) and never auto-closes.
        one_non_report = [
            {"step": "inspect take", "status": "done", "result": "checked"},
            {"step": "render branch", "status": "in_progress"},
        ]
        one_res = sess.set_plan(one_non_report)
        self.assertEqual(one_res["saved"], "plan.md")
        self.assertEqual(one_res["steps"], 2)
        self.assertEqual(one_res["open"], 1)
        self.assertEqual(one_res["next"], "render branch")
        self.assertIn("before_finish", one_res)
        self.assertIn("plan", one_res["before_finish"])
        self.assertIn("finish", one_res["before_finish"])
        self.assertIn("report", one_res["before_finish"])
        self.assertEqual(sess.plan[1]["status"], "in_progress")

        # Pending report step receives before_finish, stays open, and still blocks a normal finish.
        pending_report = [
            {"step": "render branch", "status": "done", "result": "b1"},
            {"step": "prepare the report", "status": "pending"},
        ]
        report_res = sess.set_plan(pending_report)
        self.assertEqual(report_res["open"], 1)
        self.assertEqual(report_res["next"], "prepare the report")
        self.assertIn("before_finish", report_res)
        self.assertEqual(sess.plan[1]["status"], "pending")
        self.assertEqual(json.loads((Path(sess.dir) / "plan.json").read_text())[1]["status"], "pending")

        blocked = sess.run_tool("finish", {"report": "Final summary"})
        self.assertIn("error", blocked)
        self.assertIn("1 open steps", blocked["error"])
        self.assertIn("prepare the report", blocked["error"])
        self.assertIsNone(sess.done)

        # Closed (zero-open) negative control: unchanged receipt with no before_finish hint.
        closed = [
            {"step": "render branch", "status": "done", "result": "b1"},
            {"step": "prepare the report", "status": "done", "result": "report ready"},
        ]
        closed_res = sess.set_plan(closed)
        self.assertEqual(closed_res, {"saved": "plan.md", "steps": 2, "open": 0})
        self.assertNotIn("before_finish", closed_res)

        # Non-renderable negative control: finish_edit=True but can_render() is False.
        non_render = make_plain_session("plan_non_render", finish_edit=True, allowed={"plan", "finish"})
        self.assertFalse(non_render.can_render())
        non_render_res = non_render.set_plan(pending_report)
        self.assertEqual(non_render_res, {"saved": "plan.md", "steps": 2, "open": 1, "next": "prepare the report"})
        self.assertNotIn("before_finish", non_render_res)

        # Non-edit negative control: finish_edit=False with can_render() True.
        non_edit = make_plain_session("plan_non_edit", finish_edit=False, allowed=None)
        self.assertTrue(non_edit.can_render())
        non_edit_res = non_edit.set_plan(pending_report)
        self.assertEqual(non_edit_res, {"saved": "plan.md", "steps": 2, "open": 1, "next": "prepare the report"})
        self.assertNotIn("before_finish", non_edit_res)

    def test_generated_take_prompts_clarify_plan_closing_and_top_level_dry_run(self):
        self.assertIn(
            "the looks; preparing the report. Do not list finish as a step. "
            "Close the plan with results before calling finish.",
            agent.PLAN,
        )
        self.assertIn(
            "In a session that can render, finish is refused while a step is pending or in progress.",
            agent.PLAN,
        )
        self.assertNotIn("the looks; the report.", agent.PLAN)
        self.assertIn("After closing all plan steps, call finish", agent.SESSION)
        self.assertNotIn("When you are done, call finish", agent.SESSION)
        expected_dry_run = (
            "For low-level operations use edit_recipe(query, raw=true), then tool_call(name=tool) for its schema.\n"
            "Preview with tool_call(name=tool, dry_run=true, args={...}); never put dry_run inside args."
        )
        self.assertIn(expected_dry_run, agent.TAKE_TOOLS)

        root = self.root.resolve()
        jobs_dir = root / "runs" / "jobs"
        out_dir = root / "runs" / "harness"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        folder = root / "cli_gen_prompt_check"
        brief = root / "brief_prompt_check.txt"
        brief.write_text("Turn the clip red.")
        _make_job(jobs_dir, "gen0", _solid_frames(8, (40, 60, 200)), kind="generate")

        seen_system = []

        def provider(args, messages, tools):
            seen_system.append(next(m["content"] for m in messages if m["role"] == "system"))
            call = {
                "id": "0_finish",
                "type": "function",
                "function": {"name": "finish", "arguments": json.dumps({"report": "Prompt check"})},
            }
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [call]}}]}

        with (
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(root)),
            patch.object(agent, "RH", str(root)),
            patch.object(client, "JOBS", str(jobs_dir)),
            patch.object(client, "OUT", str(out_dir)),
            patch.object(agent, "complete", side_effect=provider),
            patch.object(agent.Session, "final_check", return_value=None),
        ):
            agent.main([
                str(folder), str(brief), "--take", "gen0", "--finish-edit",
                "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        self.assertEqual(len(seen_system), 1)
        self.assertIn(expected_dry_run, seen_system[0])
        self.assertIn("After closing all plan steps, call finish", seen_system[0])
