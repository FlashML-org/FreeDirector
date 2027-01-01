# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Tests for adaptive effort escalation (freedirector/orchestration/effort.py) and agent resume / portability (freedirector/agent.py)."""
import argparse
import json
import os
import tempfile
import types
import unittest
from pathlib import Path

from freedirector import agent
from freedirector.orchestration.effort import Effort, steps
from freedirector.video_agent.session.takes import Takes


def _args(**over):
    base = dict(
        model="qwen/qwen3-vl",
        base_url="http://localhost:8000/v1",
        effort="low",
        escalate=[],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        temperature=1.0,
        top_p=0.95,
        key="",
        max_tokens=None,
        keep_recent=None,
        keep_images=None,
        stream_timing=False,
    )
    base.update(over)
    return argparse.Namespace(**base)


def _call(name, args):
    return {"id": f"c_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class EffortTests(unittest.TestCase):
    def _session_with_takes(self, tmp, entries):
        takes = Takes(Path(tmp))
        for e in entries:
            takes.add(**e)
        return types.SimpleNamespace(video=types.SimpleNamespace(takes=takes))

    def test_pre_doubt_escalates_on_consecutive_errors_without_wasted_model_call(self):
        eff = Effort(_args(escalate=["high"]))
        msgs = [
            {"role": "tool", "tool_call_id": "1", "content": json.dumps({"error": "bad mask"})},
            {"role": "tool", "tool_call_id": "2", "content": json.dumps({"error": "missing file"})},
        ]
        found = eff.pre_doubt(types.SimpleNamespace(), msgs)
        self.assertEqual(found[0], "errors")
        note = eff.up(types.SimpleNamespace(), found)
        self.assertEqual(eff.level, 1)
        self.assertIn("last 2 calls failed", note)
        # Never re-raises at the same level
        self.assertIsNone(eff.pre_doubt(types.SimpleNamespace(), msgs))

    def test_edit_subject_key_distinguishes_queries_and_normalizes_source_handle(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = self._session_with_takes(tmp, [
                dict(on=None, root="in1", source="in1", frames=48, action="replace", query="shirt",
                     prompt="p", video=os.path.join(tmp, "v1.mp4"), delivery={}, look={"met": False}),
                dict(on=None, root="in1", source="in1", frames=48, action="replace", query="shirt",
                     prompt="p", video=os.path.join(tmp, "v2.mp4"), delivery={}, look={"met": False}),
            ])
            eff = Effort(_args(escalate=["high"]))
            # Editing a DIFFERENT subject ("hat") on the same parent does NOT falsely escalate
            self.assertIsNone(eff.doubt(s, [], [_call("edit_subject", {"query": "hat", "target": "cap"})]))
            # Editing the SAME subject ("shirt") with on="@source" normalizes to None and DOES escalate
            found = eff.doubt(s, [], [_call("edit_subject", {"query": "shirt", "target": "jacket", "on": "@source"})])
            self.assertIsNotNone(found)
            self.assertEqual(found[0], "again @source::shirt")

    def test_finish_matches_take_name_file_path_and_job_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            delivered = os.path.join(tmp, "delivered.mp4")
            Path(delivered).write_bytes(b"fake")
            s = self._session_with_takes(tmp, [
                dict(on=None, root="in1", source="in1", frames=48, action="replace", query="shirt",
                     prompt="p", video=os.path.join(tmp, "v1.mp4"), delivered=delivered, job="rep_abc123",
                     delivery={}, look={"met": False}),
            ])
            for candidate in ("take1", delivered, "rep_abc123"):
                with self.subTest(candidate=candidate):
                    eff = Effort(_args(escalate=["high"]))
                    found = eff.doubt(s, [], [_call("finish", {"report": "done", "final_run": candidate})])
                    self.assertIsNotNone(found)
                    self.assertEqual(found[0], "finish take1")

    def test_settle_resets_on_raw_recovery_tools_and_finish(self):
        for tool_name, args in [
            ("export_video", {"edited": "in1", "start": 0, "frames": 48}),
            ("remove_by_layers", {"source": "in1", "query": "cup"}),
            ("finish", {"report": "done", "final_run": "take1"}),
        ]:
            with self.subTest(tool=tool_name):
                eff = Effort(_args(escalate=["high"]))
                eff.level, eff.open = 1, "again @source::cup"
                eff.settle([_call(tool_name, args)], [json.dumps({"ok": True})])
                self.assertEqual((eff.level, eff.open), (0, None))

    def test_extra_body_isolation_and_none_clearing_and_foreign_reasoning_stripped_both_ways(self):
        a = _args(escalate=[json.dumps({"effort": "high", "model": "other/model"})])
        eff = Effort(a)
        eff.level = 1
        step_args = eff.args()
        # Base model's server-specific extra_body must NOT leak onto a foreign model
        self.assertEqual(step_args.extra_body, {})
        self.assertEqual(step_args.model, "other/model")

        # Bidirectional foreign-reasoning stripping & no internal _model field on wire
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "a1", "reasoning": "model-A thoughts", "_model": "qwen/qwen3-vl"},
            {"role": "user", "content": "retry"},
            {"role": "assistant", "content": "b1", "reasoning": "model-B thoughts",
             "reasoning_details": [{"type": "text", "text": "b"}], "_model": "other/model"},
        ]
        # Sending to model B strips model A's reasoning, keeps model B's
        body_b, _ = agent.request(step_args, msgs, [])
        self.assertNotIn("reasoning", body_b["messages"][2])
        self.assertNotIn("_model", body_b["messages"][2])
        self.assertEqual(body_b["messages"][4].get("reasoning"), "model-B thoughts")
        self.assertNotIn("_model", body_b["messages"][4])

        # Settling back to model A strips model B's reasoning, keeps model A's
        eff.level = 0
        body_a, _ = agent.request(eff.args(), msgs, [])
        self.assertEqual(body_a["messages"][2].get("reasoning"), "model-A thoughts")
        self.assertNotIn("reasoning", body_a["messages"][4])
        self.assertNotIn("reasoning_details", body_a["messages"][4])

        # Portable optional sampling & None-clearing via extra_body
        strict = _args(temperature=None, top_p=None, effort="medium",
                       extra_body={"reasoning_effort": None, "custom": 1})
        body_s, _ = agent.request(strict, [{"role": "user", "content": "hi"}], [])
        self.assertNotIn("temperature", body_s)
        self.assertNotIn("top_p", body_s)
        self.assertNotIn("reasoning_effort", body_s)
        self.assertEqual(body_s["custom"], 1)

    def test_effort_state_persists_across_resume_and_rejects_noop_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "effort_state.json")
            e1 = Effort(_args(escalate=["high"]), state_path=state)
            e1.up(types.SimpleNamespace(), ("errors", "the last 2 calls failed"))
            self.assertEqual(e1.level, 1)
            e2 = Effort(_args(escalate=["high"]), state_path=state)
            self.assertEqual((e2.level, e2.open, e2.raised), (1, "errors", [("errors", 0)]))
        with self.assertRaises(SystemExit) as stop:
            steps(_args(effort="high", escalate=["high"]))
        self.assertIn("step 1", str(stop.exception))

        secret_step = json.dumps({"effort": "high", "extra_body": {"api_key": "top-secret-escalate-val"}})
        with self.assertRaises(SystemExit) as stop:
            steps(_args(effort="low", escalate=[secret_step, secret_step]))
        self.assertIn("step 2", str(stop.exception))
        self.assertNotIn("top-secret-escalate-val", str(stop.exception))
        self.assertNotIn("api_key", str(stop.exception))

        base_secret = {"provider_secret": "base-secret-dup-val"}
        dup_step = json.dumps({"effort": "low", "extra_body": base_secret})
        with self.assertRaises(SystemExit) as stop:
            steps(_args(effort="low", extra_body=base_secret, escalate=[dup_step]))
        self.assertIn("step 1", str(stop.exception))
        self.assertNotIn("base-secret-dup-val", str(stop.exception))
        self.assertNotIn("provider_secret", str(stop.exception))

    def test_append_user_merges_adjacent_user_messages(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "first"}]
        agent.append_user(msgs, {"role": "user", "content": "second"})
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[-1]["content"], "first\n\nsecond")
        agent.append_user(msgs, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]})
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[-1]["content"][0], {"type": "text", "text": "first\n\nsecond"})
        self.assertEqual(msgs[-1]["content"][1]["type"], "image_url")

    def test_toolbox_state_persists_across_restart(self):
        from freedirector.video_agent import Toolbox
        with tempfile.TemporaryDirectory() as tmp:
            sess = types.SimpleNamespace(dir=tmp, a=types.SimpleNamespace(video=None))
            t1 = Toolbox(sess, [])
            t1.flags["x"] = True
            t1.shown_plans.add("p1")
            t1.unfinished_layers.add(("src1", "/tmp/a.mp4"))
            t1._save_state()
            t2 = Toolbox(sess, [])
            self.assertEqual(t2.flags, {"x": True})
            self.assertEqual(t2.shown_plans, {"p1"})
            self.assertEqual(t2.unfinished_layers, {("src1", "/tmp/a.mp4")})

    def test_toolbox_save_state_handles_large_recent_paint_bitmask(self):
        from freedirector.video_agent import Toolbox
        with tempfile.TemporaryDirectory() as tmp:
            sess = types.SimpleNamespace(dir=tmp, a=types.SimpleNamespace(video=None))
            t1 = Toolbox(sess, [])
            t1.flags["ok"] = True
            # layers._compare_paint stores multi-million-digit bitmask ints (>4300 decimal digits).
            t1.recent_paint.append(("import_1", (56, 480, 864), "canopy", (1 << 20000) | 1))
            t1._save_state()
            t2 = Toolbox(sess, [])
            self.assertEqual(t2.flags, {"ok": True})
            self.assertEqual(t2.recent_paint, [])

    def test_toolbox_state_roundtrips_tuple_keys_sets_retouch_and_layer_exports(self):
        from freedirector.video_agent import Toolbox
        with tempfile.TemporaryDirectory() as tmp:
            sess = types.SimpleNamespace(dir=tmp, a=types.SimpleNamespace(video=None))
            t1 = Toolbox(sess, [])
            t1.flags["rep1"] = {"seam", "drift"}
            t1.flags[("imp1", 0, 48)] = {"held"}
            t1.flags["plain"] = True
            t1.retouch_inputs[("imp1", "/tmp/draft.mp4")] = "h_retouch_1"
            t1.layer_exports["/tmp/comp.mp4"] = "h_export_1"
            t1._save_state()
            t2 = Toolbox(sess, [])
            self.assertEqual(t2.flags["rep1"], {"seam", "drift"})
            self.assertEqual(t2.flags[("imp1", 0, 48)], {"held"})
            self.assertIs(t2.flags["plain"], True)
            self.assertEqual(t2.retouch_inputs, {("imp1", "/tmp/draft.mp4"): "h_retouch_1"})
            self.assertEqual(t2.layer_exports, {"/tmp/comp.mp4": "h_export_1"})

    def test_malformed_non_string_arguments_do_not_crash_or_escalate(self):
        """malformed non-string args (e.g. query=['coat']) must reach ordinary schema
        validation without raising AttributeError or spuriously changing effort."""
        with tempfile.TemporaryDirectory() as tmp:
            s = self._session_with_takes(tmp, [
                dict(on=None, root="in1", source="in1", frames=48, action="replace", query="coat",
                     prompt="p", video=os.path.join(tmp, "v1.mp4"), delivery={}, look={"met": False}),
                dict(on=None, root="in1", source="in1", frames=48, action="replace", query="coat",
                     prompt="p", video=os.path.join(tmp, "v2.mp4"), delivery={}, look={"met": False}),
            ])
            for bad_args in (
                {"query": ["coat"]},
                {"query": 123},
                {"query": {"text": "coat"}},
                {"query": "coat", "on": ["take1"]},
                {"query": "coat", "action": ["recolor"]},
            ):
                with self.subTest(bad_args=bad_args):
                    eff = Effort(_args(escalate=["high"]))
                    self.assertIsNone(eff.doubt(s, [], [_call("edit_subject", bad_args)]))
                    self.assertEqual(eff.level, 0)
            # Even with s=None (exact lead reproducer)
            eff = Effort(_args(escalate=["high"]))
            self.assertIsNone(eff.doubt(None, [], [_call("edit_subject", {"query": ["coat"]})]))
            # Non-string final_run on finish also does not crash
            self.assertIsNone(eff.doubt(s, [], [_call("finish", {"final_run": ["take1"], "report": "x"})]))

    def test_visible_tool_call_and_preview_settlement(self):
        """executed tool_call / reuse / Recipe recovery settles to level 0, while
        raw dry-run previews, prepared Recipe previews, schema reads, handle reads, and errors stay at level 1."""
        # Executed tool_call variants settle when execution metadata records the actual recovery tool.
        for call, meta, res in (
            (_call("tool_call", {"name": "composite", "args": {"original": "s", "edited": "e"}}),
             [{"invoked": "composite", "preview": False}], {"video": "result.mp4"}),
            (_call("tool_call", {"name": "composite", "reuse": "h1", "args": {}}),
             [{"invoked": "composite", "preview": False}], {"video": "result.mp4"}),
            (_call("tool_call", {"reuse": "h1", "args": {}}),
             [{"invoked": "composite", "preview": False}], {"video": "result.mp4"}),
            (_call("tool_call", {"recipe": "pixel_finish", "args": {"original": "s", "edited": "e"}, "dry_run": False}),
             [{"invoked": "composite", "preview": False}], {"video": "result.mp4"}),
            (_call("composite", {"original": "s", "edited": "e"}),
             [{"invoked": None, "preview": False}], {"video": "result.mp4"}),
        ):
            with self.subTest(settled=call):
                eff = Effort(_args(escalate=["high"]))
                eff.level, eff.open = 1, "again @source::jacket"
                eff.settle([call], [json.dumps(res)], meta=meta)
                self.assertEqual((eff.level, eff.open), (0, None))

        # Previews, schema reads, handle reads, and errors must NOT settle.
        for call, meta, res in (
            (_call("composite", {"original": "s", "edited": "e", "dry_run": True}),
             [{"invoked": None, "preview": True}], {"dry_run": True}),
            (_call("composite", {"original": "s", "edited": "e", "dry_run": True}),
             None, {"dry_run": True}),
            (_call("export_video", {"edited": "e", "start": 0, "frames": 48, "dry_run": True}),
             None, {"dry_run": True}),
            (_call("tool_call", {"recipe": "pixel_finish", "args": {"original": "s", "edited": "e"}}),
             [{"invoked": "composite", "preview": True}], {"prepared": {"reuse": "h1"}, "dry_run": True}),
            (_call("tool_call", {"name": "composite"}),
             [{"invoked": None, "preview": False}], {"tool": "composite", "parameters": {}}),
            (_call("tool_call", {"name": "composite", "reuse": "h1"}),
             [{"invoked": None, "preview": False}], {"executed": False, "tool": "composite"}),
            (_call("tool_call", {"name": "composite", "args": {"original": "s"}}),
             [{"invoked": "composite", "preview": False}], {"error": "bad args"}),
            (_call("edit_subject", {"query": "jacket", "target": "blue", "dry_run": True}),
             [{"invoked": None, "preview": True}], {"dry_run": True, "route": "recolor"}),
        ):
            with self.subTest(unsettled=call):
                eff = Effort(_args(escalate=["high"]))
                eff.level, eff.open = 1, "again @source::jacket"
                eff.settle([call], [json.dumps(res)], meta=meta)
                self.assertEqual((eff.level, eff.open), (1, "again @source::jacket"))

    def test_internal_take_evidence_open_span_parents_and_no_loop(self):
        """settle reads internal saved take look.met (not actor-facing look.finds),
        keeps distinct open_span job parents separate, and prevents repeated escalation loops."""
        with tempfile.TemporaryDirectory() as tmp:
            # Two takes on open_span job import_shot1; zero takes on import_shot2.
            s = self._session_with_takes(tmp, [
                dict(on=None, root="import_shot1", source="import_shot1", frames=48, action="recolor", query="jacket",
                     prompt="p", video=os.path.join(tmp, "v1.mp4"), delivery={}, look={"met": False}),
                dict(on=None, root="import_shot1", source="import_shot1", frames=48, action="recolor", query="jacket",
                     prompt="p", video=os.path.join(tmp, "v2.mp4"), delivery={}, look={"met": False}),
            ])
            eff = Effort(_args(escalate=["high"]))
            # Distinct open_span job parent import_shot2 does NOT alias import_shot1!
            self.assertIsNone(eff.doubt(s, [], [_call("edit_subject", {"query": "jacket", "on": "import_shot2"})]))
            # Same open_span job parent import_shot1 DOES escalate with distinct key.
            found = eff.doubt(s, [], [_call("edit_subject", {"query": "jacket", "on": "import_shot1"})])
            self.assertIsNotNone(found)
            self.assertEqual(found[0], "again import_shot1::jacket")
            eff.up(s, found)
            self.assertEqual(eff.level, 1)

            # A failing take3 (internal met=False, public look={'finds': 'a fault'}) stays at level 1.
            s.video.takes.add(on=None, root="import_shot1", source="import_shot1", frames=48, action="recolor",
                              query="jacket", prompt="p", video=os.path.join(tmp, "v3.mp4"), delivery={},
                              look={"met": False})
            eff.settle([_call("edit_subject", {"query": "jacket", "on": "import_shot1"})],
                       [json.dumps({"take": "take3", "look": {"finds": "a fault"}})], s=s)
            self.assertEqual(eff.level, 1)

            # A passing take4 with public shape {'finds': 'no fault'} (NO public 'met') settles via internal take!
            s.video.takes.add(on=None, root="import_shot1", source="import_shot1", frames=48, action="recolor",
                              query="jacket", prompt="p", video=os.path.join(tmp, "v4.mp4"), delivery={},
                              look={"met": True})
            eff.settle([_call("edit_subject", {"query": "jacket", "on": "import_shot1"})],
                       [json.dumps({"take": "take4", "look": {"finds": "no fault"}})], s=s)
            self.assertEqual((eff.level, eff.open), (0, None))

            # Previously raised (key, level=0) does NOT ping-pong into repeated escalation loops.
            self.assertIsNone(eff.doubt(s, [], [_call("edit_subject", {"query": "jacket", "on": "import_shot1"})]))
            # Switching to distinct open_span parent import_shot2 settles an open import_shot1 escalation.
            eff2 = Effort(_args(escalate=["high"]))
            eff2.level, eff2.open = 1, "again import_shot1::jacket"
            eff2.settle([_call("edit_subject", {"query": "jacket", "on": "import_shot2"})],
                        [json.dumps({"take": "take5", "look": {"finds": "a fault"}})], s=s)
            self.assertEqual((eff2.level, eff2.open), (0, None))


if __name__ == "__main__":
    unittest.main()
