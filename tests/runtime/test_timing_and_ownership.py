# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Regression tests for definite timing contradictions and explicit removal shot ownership."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import freedirector.harness  # noqa: F401 - register tools
from freedirector import agent, video_agent
from freedirector.harness import ToolError
from freedirector.harness.composition import chains
from freedirector.harness import client
from freedirector.harness.rendering import kinds
from freedirector.harness.composition import layertools
from freedirector.harness.verification import verify
from freedirector.video_agent.workflow import passes
from freedirector.video_agent.session import source as video_source


def _make_session(root, *, video_name="clip.mp4", max_renders=4):
    root = Path(root)
    work = root / "work"
    work.mkdir(parents=True, exist_ok=True)
    vid = root / video_name
    vid.write_bytes(b"video")
    s = agent.Session(types.SimpleNamespace(
        session=str(work),
        video=str(vid),
        docs=[],
        reference=[],
        reference_video=[],
        keep_images=0,
        prompt_file=None,
        look_prompt_file=None,
        max_renders=max_renders,
        finish_edit=True,
        dry_run_only=False,
    ))
    offer = agent.offered(agent.harness_tools() + agent.own_tools([]), True)
    info = dict(width=128, height=96, frames=39, fps=24, survey=[dict(shot=1, first=0, end=39, keys=[0, 38])])
    with patch.object(video_source, "stage", return_value=(vid, info)):
        s.video = video_agent.Video(s, agent.fn, offer)
    s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in s.video.tools}
    return s, s.video


def _seed_preview(video, tool, value):
    import hashlib
    data = json.dumps({"tool": tool, "kind": "preview", "value": value}, allow_nan=False).encode()
    key = hashlib.sha256(data).hexdigest()[:20]
    folder = video.handles.directory
    folder.mkdir(exist_ok=True)
    (folder / f"{key}.json").write_bytes(data)
    return key


class LayerTimingAndStructure(unittest.TestCase):
    def test_quoted_and_typed_layer_pins_and_shots_across_raw_recipe_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = _make_session(tmp)
            n, lo, cut, hi = 39, 5, 17, 34
            cuts = [[lo / 24, cut / 24], [cut / 24, hi / 24]]
            # Inherited source record (child has no canvas; ancestor has canvas=39)
            records = {
                "base_src": {"job": {"id": "base_src", "kind": "import"}, "status": "done", "canvas": [128, 96, n]},
                "child_src": {"job": {"id": "child_src", "kind": "branch", "source": "base_src"}, "status": "done"},
                "donor_src": {"job": {"id": "donor_src", "kind": "import"}, "status": "done", "canvas": [128, 96, n]},
            }
            # Span-only plan (arguments.frames=n, delivery trim end=25 must NOT cap working length)
            spans = Path(s.dir) / "spans"
            spans.mkdir(exist_ok=True)
            (spans / "plan_src.json").write_text(json.dumps({
                "first": 0, "end": 25, "arguments": {"frames": n},
            }))
            # Conflicting span on base_src (must lose to record canvas=39)
            (spans / "base_src.json").write_text(json.dumps({
                "first": 0, "end": 20, "arguments": {"frames": n - 5},
            }))

            sent = []

            def fake_tool(name, args, program, dry, folder, timeout=7200):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry, "out": str(Path(folder) / "out.mp4")}

            q = lambda v: " \n " + json.dumps(v, separators=(",", ":"))
            pt = lambda f: [[0.35, 0.42, f / 24]]

            with patch.object(client, "record", side_effect=lambda k: records.get(k)), \
                 patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                # Record precedence over shorter span (39 beats span 34)
                self.assertEqual(passes.working_canvas_frames(s.dir, "base_src"), n)
                self.assertEqual(passes.working_canvas_frames(s.dir, "child_src"), n)
                self.assertEqual(passes.working_canvas_frames(s.dir, "plan_src"), n)
                self.assertIsNone(passes.working_canvas_frames(s.dir, "unknown_src"))

                ok_prec = json.loads(s.tool_result("tool_call", json.dumps({
                    "name": "draft_tint", "dry_run": True,
                    "args": {"source": "base_src", "query": "cup", "rgb": [0.1, 0.4, 0.8], "shots": q([[0, n / 24]])},
                })))
                self.assertNotIn("error", ok_prec)
                # Longer span still loses to record canvas=39
                (spans / "base_src.json").write_text(json.dumps({"arguments": {"frames": n + 5}}))
                sent.clear()
                bad_prec = json.loads(s.tool_result("tool_call", json.dumps({
                    "name": "draft_tint", "dry_run": True,
                    "args": {"source": "base_src", "query": "cup", "rgb": [0.1, 0.4, 0.8], "shots": q([[0, (n + 1) / 24]])},
                })))
                self.assertIn("error", bad_prec)
                self.assertEqual(sent, [])

                # Adjacent cut pin (cut is valid in [cut, hi); hi is invalid) across raw + recipe + quoted + typed
                for tool, recipe in (
                    ("draft_tint", "tint_preview"),
                    ("layer_remove", "instance_removal"),
                    ("cast", "cast_shadow"),
                    ("composite", "pixel_finish"),
                ):
                    for frame, valid in ((cut, True), (hi, False)):
                        if tool == "composite":
                            data = {
                                "original": "child_src", "edited": "donor_src",
                                "subjects": [{"take": ["cup"], "at": pt(lo)}, {"take_edit": ["mug"], "at": pt(frame)}],
                                "keep": ["glass"], "shots": cuts,
                            }
                        elif tool == "cast":
                            data = {"source": "child_src", "query": "cup", "at": pt(lo), "keep": pt(frame), "shots": cuts}
                        else:
                            data = {"source": "child_src", "query": "cup", "at": pt(frame), "shots": cuts}
                            if tool == "draft_tint":
                                data["rgb"] = [0.1, 0.4, 0.8]
                        quoted = {k: q(v) if isinstance(v, list) else v for k, v in data.items()}
                        for payload in (
                            {"name": tool, "args": data, "dry_run": True},
                            {"name": tool, "args": quoted, "dry_run": True},
                            {"recipe": recipe, "args": quoted, "dry_run": True},
                        ):
                            sent.clear()
                            res = json.loads(s.tool_result("tool_call", json.dumps(payload)))
                            if valid:
                                self.assertNotIn("error", res, (tool, payload, res))
                                self.assertEqual(len(sent), 1)
                            else:
                                self.assertIn("error", res, (tool, payload, res))
                                self.assertEqual(sent, [])

                # Overlap away from pin is preserved; pin inside overlap or gap is refused
                sent.clear()
                ok_overlap = json.loads(s.tool_result("tool_call", json.dumps({
                    "name": "layer_remove", "dry_run": True,
                    "args": {"source": "plan_src", "query": "cup",
                             "shots": q([[lo / 24, (cut + 2) / 24], [cut / 24, hi / 24]]), "at": q(pt(lo))},
                })))
                self.assertNotIn("error", ok_overlap)
                self.assertEqual(len(sent), 1)

                for bad_shots, bad_f in (
                    ([[lo / 24, (cut + 2) / 24], [cut / 24, hi / 24]], cut + 1),
                    ([[lo / 24, (cut - 1) / 24], [cut / 24, hi / 24]], cut - 1),
                ):
                    sent.clear()
                    bad = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "layer_remove", "dry_run": True,
                        "args": {"source": "plan_src", "query": "cup", "shots": q(bad_shots), "at": q(pt(bad_f))},
                    })))
                    self.assertIn("error", bad)
                    self.assertEqual(sent, [])

                # Whole-length pin checks (omitted shots), inherited record, unknown source, longer context
                for src, frame, valid in (
                    ("plan_src", n - 1, True),
                    ("plan_src", n, False),
                    ("child_src", n, False),
                    ("unknown_src", n, True),
                ):
                    sent.clear()
                    res = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "draft_tint", "dry_run": True,
                        "args": {"source": src, "query": "cup", "rgb": [0.1, 0.4, 0.8], "at": q(pt(frame))},
                    })))
                    if valid:
                        self.assertNotIn("error", res)
                    else:
                        self.assertIn("error", res)
                        self.assertEqual(sent, [])

                # Longer context allows pin past source length but refuses past context.frames
                for frame, valid in ((n, True), (n + 17, False)):
                    sent.clear()
                    res = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "layer_remove", "dry_run": True,
                        "args": {"source": "plan_src", "query": "cup", "at": pt(frame),
                                 "context": q({"path": "long.mp4", "frames": n + 17})},
                    })))
                    if valid:
                        self.assertNotIn("error", res)
                    else:
                        self.assertIn("error", res)
                        self.assertEqual(sent, [])

                # Composite take_edit ownership: never infer unknown edited length from original
                for ed, valid in (("unknown_edit", True), ("plan_src", False)):
                    sent.clear()
                    res = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite", "dry_run": True,
                        "args": {"original": "plan_src", "edited": ed,
                                 "subjects": q([{"take_edit": ["ball"], "at": pt(n)}])},
                    })))
                    if valid:
                        self.assertNotIn("error", res)
                    else:
                        self.assertIn("error", res)
                        self.assertEqual(sent, [])

                # Malformed decoded structure rejected before arithmetic or dispatch
                for tool, bad_args in (
                    ("draft_tint", {"source": "plan_src", "query": "cup", "rgb": [0.1, 0.4, 0.8], "shots": "["}),
                    ("composite", {"original": "plan_src", "edited": "donor_src", "subjects": q([None])}),
                    ("composite", {"original": "plan_src", "edited": "donor_src",
                                   "subjects": q([{"take": ["cup"], "at": [[0.2, 0.2, "seconds"]]}])}),
                ):
                    sent.clear()
                    res = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": tool, "args": bad_args, "dry_run": True,
                    })))
                    self.assertIn("error", res)
                    self.assertEqual(sent, [])

                # Span becoming known between preview and reuse
                unknown_key = _seed_preview(s.video, "draft_tint", {
                    "source": "later_src", "query": "cup", "rgb": [0.1, 0.4, 0.8], "at": pt(n),
                })
                (spans / "later_src.json").write_text(json.dumps({"arguments": {"frames": n}}))
                sent.clear()
                self.assertIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                    "reuse": unknown_key, "args": {}, "dry_run": True,
                }))))
                self.assertEqual(sent, [])
                ok_fix = json.loads(s.tool_result("tool_call", json.dumps({
                    "reuse": unknown_key, "args": {"at": q(pt(n - 1))}, "dry_run": True,
                })))
                self.assertNotIn("error", ok_fix)
                self.assertEqual(len(sent), 1)

                # Legacy invalid preview stays read-only on args=None, refuses on args={} and literal lock
                bad_wire = {"source": "plan_src", "query": "cup", "draw": False,
                            "shots": q(cuts), "at": q(pt(hi))}
                bad_key = _seed_preview(s.video, "remove_by_layers", bad_wire)
                sent.clear()
                read_out = json.loads(s.tool_result("tool_call", json.dumps({"reuse": bad_key})))
                self.assertIs(read_out.get("executed"), False)
                self.assertEqual(sent, [])
                for override in ({}, bad_wire):
                    refused = json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": bad_key, "args": override, "dry_run": True,
                    })))
                    self.assertIn("error", refused)
                    self.assertEqual(sent, [])

    def test_standalone_track_pixels_and_layer_tools_refuse_out_of_range_pins_without_clamping(self):
        n = 22
        rec = {"job": {"id": "src22", "kind": "import"}, "status": "done", "canvas": [128, 96, n]}
        with patch.object(client, "record", side_effect=lambda k: rec if k == "src22" else None):
            # Standalone dry_run tools refuse out-of-range pins even with omitted shots
            with self.assertRaises(ToolError):
                layertools.draft_tint("src22", "cup", [0.1, 0.2, 0.3], at=[[0.5, 0.5, n / 24]], dry_run=True)
            with self.assertRaises(ToolError):
                layertools.cast("src22", "cup", at=[[0.5, 0.5, 0.0]], keep=[[0.6, 0.5, n / 24]], dry_run=True)
            with self.assertRaises(ToolError):
                layertools.layer_remove("src22", "cup", at=[[0.5, 0.5, n / 24]], dry_run=True)
            with self.assertRaises(ToolError):
                layertools.composite("src22", "src22", subjects=[{"take": ["cup"], "at": [[0.5, 0.5, n / 24]]}], dry_run=True)
            with self.assertRaises(ToolError):
                chains.remove_by_layers("src22", "cup", at=[[0.5, 0.5, n / 24]], dry_run=True)
            with self.assertRaises(ToolError):
                chains.restyle_by_repair("src22", "cup", "a red cup", "red cup", at=[[0.5, 0.5, n / 24]], dry_run=True)
            with self.assertRaises(ToolError):
                chains.remove_by_repair("src22", "cup", "empty table", at=[[0.5, 0.5, n / 24]], dry_run=True)
            # Valid neighbor n - 1 succeeds
            self.assertTrue(layertools.draft_tint("src22", "cup", [0.1, 0.2, 0.3],
                                                  at=[[0.5, 0.5, (n - 1) / 24]], dry_run=True)["dry_run"])

        # _track_pixels itself must not silently clamp out-of-range pins when shots is omitted
        frames = np.zeros((n, 16, 16, 3), dtype=np.uint8)
        with patch.object(layertools.T, "_perception", side_effect=AssertionError("must refuse before perception")):
            with self.assertRaises(ToolError):
                layertools._track_pixels(frames, "cup", False, None, None, [[0.5, 0.5, n / 24]])

    def test_scaled_point_and_shot_time_overflow_refuses_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = _make_session(tmp)
            native_dir = Path(tmp) / "native"
            native_dir.mkdir()
            native = agent.Session(types.SimpleNamespace(
                session=str(native_dir),
                video=None,
                docs=[],
                reference=[],
                reference_video=[],
                keep_images=0,
                prompt_file=None,
                look_prompt_file=None,
                max_renders=4,
                finish_edit=True,
                dry_run_only=False,
            ))
            n = 39
            records = {
                "orig39": {"job": {"id": "orig39", "kind": "import"}, "status": "done", "canvas": [128, 96, n]},
                "edit39": {"job": {"id": "edit39", "kind": "branch", "source": "orig39"}, "status": "done"},
            }
            sent = []

            def fake_tool(name, args, program, dry, folder, timeout=7200):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry, "out": str(Path(folder) / "out.mp4")}

            from freedirector import harness

            with patch.object(client, "record", side_effect=lambda k: records.get(k)), \
                 patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                # 1. Overflowing point times (1.3e307, 1e308): finite floats whose *24 overflows to inf
                for bad_t in (1.3e307, 1e308):
                    for shots in (None, [[0, 1.5]]):
                        sub_edit = [{"take_edit": ["cup"], "at": [[0.5, 0.5, bad_t]]}]
                        sub_take = [{"take": ["cup"], "at": [[0.5, 0.5, bad_t]]}]
                        comp_base = {"original": "orig39", "edited": "edit39"}
                        if shots is not None:
                            comp_base["shots"] = shots
                        rm_base = {"source": "orig39", "query": "cup"}
                        if shots is not None:
                            rm_base["shots"] = shots
                        cases = [
                            ("composite", {**comp_base, "subjects": sub_edit}, True),
                            ("composite", {**comp_base, "subjects": json.dumps(sub_edit)}, False),
                            ("composite", {**comp_base, "subjects": sub_take}, True),
                            ("remove_by_layers", {**rm_base, "at": [[0.5, 0.5, bad_t]]}, True),
                            ("remove_by_layers", {**rm_base, "keep": [[0.5, 0.5, bad_t]]}, True),
                        ]
                        for tool_name, payload, also_direct in cases:
                            with self.subTest(tool=tool_name, bad_t=bad_t, shots=shots, direct=also_direct):
                                # File session path
                                sent.clear()
                                res_file = json.loads(s.tool_result("tool_call", json.dumps({
                                    "name": tool_name, "args": payload, "dry_run": True,
                                })))
                                self.assertIn("error", res_file, res_file)
                                self.assertEqual(sent, [])

                                # Native session path
                                sent.clear()
                                res_native = native.run_tool(tool_name, {**payload, "dry_run": True})
                                self.assertIn("error", res_native, res_native)
                                self.assertEqual(sent, [])

                                # Direct harness.call path
                                if also_direct:
                                    with self.assertRaises(ToolError):
                                        harness.call(tool_name, payload, dry_run=True)

                # 2. Overflowing shot times on _shot_points, direct harness.call, and sessions
                for bad_t in (1.3e307, 1e308):
                    with self.assertRaises(ToolError):
                        layertools._shot_points([[0.5, 0.5, 0.5]], [[0, bad_t]])
                    for tool_name, payload in (
                        ("composite", {
                            "original": "orig39", "edited": "edit39",
                            "subjects": [{"take_edit": ["cup"], "at": [[0.5, 0.5, 0.5]]}],
                            "shots": [[0, bad_t]],
                        }),
                        ("remove_by_layers", {
                            "source": "orig39", "query": "cup",
                            "at": [[0.5, 0.5, 0.5]],
                            "shots": [[0, bad_t]],
                        }),
                    ):
                        with self.assertRaises(ToolError):
                            harness.call(tool_name, payload, dry_run=True)
                        sent.clear()
                        self.assertIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                            "name": tool_name, "args": payload, "dry_run": True,
                        }))))
                        self.assertEqual(sent, [])
                        self.assertIn("error", native.run_tool(tool_name, {**payload, "dry_run": True}))
                        self.assertEqual(sent, [])

                # 3. Finite huge 1e306 (still finite when *24) refuses as out of [0, 39), with no arbitrary cap
                big = 1e306
                big_f = round(big * 24)
                self.assertEqual(layertools._point_groups([[0.5, 0.5, big]], [(0, big_f + 1)]), [[[0.5, 0.5, big]]])
                with self.assertRaises(ToolError):
                    harness.call("composite", {
                        "original": "orig39", "edited": "edit39",
                        "subjects": [{"take_edit": ["cup"], "at": [[0.5, 0.5, big]]}],
                    }, dry_run=True)

                # 4. Exact integer/float rounding, half-open ownership, legal near-end 38/24 vs past-end 39/24
                self.assertEqual(
                    layertools._shot_points([[0.5, 0.5, 1], [0.5, 0.5, (10 - 0.25) / 24], [0.5, 0.5, 10 / 24]],
                                            [[0, 10 / 24], [10 / 24, n / 24]]),
                    [[], [[0.5, 0.5, 1], [0.5, 0.5, (10 - 0.25) / 24], [0.5, 0.5, 10 / 24]]],
                )
                huge_int = 10**400
                self.assertEqual(
                    layertools._shot_points([[0.5, 0.5, huge_int]], [[huge_int, huge_int + 1]]),
                    [[[0.5, 0.5, huge_int]]],
                )
                for tool_name, ok_payload, bad_payload in (
                    ("composite",
                     {"original": "orig39", "edited": "edit39",
                      "subjects": [{"take_edit": ["cup"], "at": [[0.5, 0.5, 38 / 24]]}]},
                     {"original": "orig39", "edited": "edit39",
                      "subjects": [{"take_edit": ["cup"], "at": [[0.5, 0.5, 39 / 24]]}]}),
                    ("remove_by_layers",
                     {"source": "orig39", "query": "cup", "at": [[0.5, 0.5, 38 / 24]]},
                     {"source": "orig39", "query": "cup", "at": [[0.5, 0.5, 39 / 24]]}),
                ):
                    self.assertTrue(harness.call(tool_name, ok_payload, dry_run=True)["dry_run"])
                    sent.clear()
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "name": tool_name, "args": ok_payload, "dry_run": True,
                    }))))
                    self.assertEqual(len(sent), 1)
                    sent.clear()
                    self.assertNotIn("error", native.run_tool(tool_name, {**ok_payload, "dry_run": True}))
                    self.assertEqual(len(sent), 1)

                    with self.assertRaises(ToolError):
                        harness.call(tool_name, bad_payload, dry_run=True)
                    sent.clear()
                    self.assertIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "name": tool_name, "args": bad_payload, "dry_run": True,
                    }))))
                    self.assertEqual(sent, [])
                    self.assertIn("error", native.run_tool(tool_name, {**bad_payload, "dry_run": True}))
                    self.assertEqual(sent, [])

                # 5. Unknown/deferred clocks without shots remain deferred (not rejected eagerly)
                for tool_name, deferred in (
                    ("composite", {"original": "unknown_orig", "edited": "unknown_edit",
                                   "subjects": [{"take_edit": ["cup"], "at": [[0.5, 0.5, 5.0]]}]}),
                    ("remove_by_layers", {"source": "unknown_orig", "query": "cup", "at": [[0.5, 0.5, 5.0]]}),
                ):
                    self.assertTrue(harness.call(tool_name, deferred, dry_run=True)["dry_run"])
                    sent.clear()
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "name": tool_name, "args": deferred, "dry_run": True,
                    }))))
                    self.assertEqual(len(sent), 1)
                    sent.clear()
                    self.assertNotIn("error", native.run_tool(tool_name, {**deferred, "dry_run": True}))
                    self.assertEqual(len(sent), 1)

    def test_exact_wide_integer_points_in_file_session_refuse_without_overflow(self):
        from freedirector import harness

        with tempfile.TemporaryDirectory() as tmp:
            s, _ = _make_session(tmp)
            handles_dir = Path(s.dir) / "handles"

            def handle_files():
                return sorted(p.name for p in handles_dir.iterdir()) if handles_dir.is_dir() else []

            n = 56
            records = {
                "job56": {"job": {"id": "job56", "kind": "import"}, "status": "done", "canvas": [128, 96, n]},
            }
            sent = []

            def fake_tool(name, args, program, dry, folder, timeout=7200):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry, "steps": ["layer_remove"]}

            wide = (1 << 1024) + 11
            huge = 10**400

            with patch.object(client, "record", side_effect=lambda k: records.get(k)), \
                 patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                bad_points = (
                    ("wide_x", [[wide, 0.5, 0.5]]),
                    ("wide_y", [[0.5, wide, 0.5]]),
                    ("wide_t", [[0.5, 0.5, wide]]),
                    ("huge_t", [[0.5, 0.5, huge]]),
                    ("neg_wide_x", [[-wide, 0.5, 0.5]]),
                    ("neg_wide_t", [[0.5, 0.5, -wide]]),
                    ("int_x_oob", [[2, 0.5, 0.5]]),
                    ("int_y_oob", [[0.5, 2, 0.5]]),
                    ("int_t_oob", [[0.5, 0.5, 3]]),
                    ("bool_x", [[True, 0.5, 0.5]]),
                    ("bool_y", [[0.5, False, 0.5]]),
                    ("bool_t_true", [[0.5, 0.5, True]]),
                    ("bool_t_false", [[0.5, 0.5, False]]),
                    ("inf_t", [[0.5, 0.5, float("inf")]]),
                    ("nan_t", [[0.5, 0.5, float("nan")]]),
                    ("scaled_float_1", [[0.5, 0.5, 1.3e307]]),
                    ("scaled_float_2", [[0.5, 0.5, 1e308]]),
                )

                for field in ("at", "keep"):
                    for rep in ("typed", "encoded"):
                        for label, pts in bad_points:
                            with self.subTest(field=field, rep=rep, case=label):
                                val = pts if rep == "typed" else (" \t" + json.dumps(pts, separators=(",", ":")) + "\n")
                                before = handle_files()
                                sent.clear()
                                raw = s.tool_result("tool_call", json.dumps({
                                    "name": "remove_by_layers",
                                    "args": {"source": "job56", "query": "cup", field: val},
                                    "dry_run": True,
                                }))
                                res = json.loads(raw)
                                self.assertIn("error", res, res)
                                self.assertEqual(sent, [])
                                self.assertEqual(handle_files(), before)

                # Combined at + keep with wide integer time (distinct and identical) must refuse cleanly
                for label, at_pts, keep_pts in (
                    ("distinct_wide", [[0.5, 0.5, wide]], [[0.2, 0.3, 0]]),
                    ("shared_wide", [[0.5, 0.5, wide]], [[0.5, 0.5, wide]]),
                ):
                    with self.subTest(combined=label):
                        before = handle_files()
                        sent.clear()
                        payload = {"source": "job56", "query": "cup", "at": at_pts, "keep": keep_pts}
                        res = json.loads(s.tool_result("tool_call", json.dumps({
                            "name": "remove_by_layers", "args": payload, "dry_run": True,
                        })))
                        self.assertIn("error", res, res)
                        self.assertEqual(sent, [])
                        self.assertEqual(handle_files(), before)
                        with self.assertRaises(ToolError):
                            harness.call("remove_by_layers", payload, dry_run=True)

                # Legal integer neighbors succeed and dispatch in both typed and encoded forms
                for field in ("at", "keep"):
                    for rep in ("typed", "encoded"):
                        for pts in ([[0, 1, 0]], [[1, 0, 2]]):
                            with self.subTest(legal_field=field, rep=rep, pts=pts):
                                val = pts if rep == "typed" else json.dumps(pts)
                                sent.clear()
                                res = json.loads(s.tool_result("tool_call", json.dumps({
                                    "name": "remove_by_layers",
                                    "args": {"source": "job56", "query": "cup", field: val},
                                    "dry_run": True,
                                })))
                                self.assertNotIn("error", res, res)
                                self.assertEqual(len(sent), 1)

                # Deferred unknown clock preserves exact-int defer without arbitrary cap, while explicit shots enforce
                sent.clear()
                res_def = json.loads(s.tool_result("tool_call", json.dumps({
                    "name": "remove_by_layers",
                    "args": {"source": "unknown_job", "query": "cup", "at": [[0, 1, wide]]},
                    "dry_run": True,
                })))
                self.assertNotIn("error", res_def, res_def)
                self.assertEqual(len(sent), 1)

                before = handle_files()
                sent.clear()
                res_shot = json.loads(s.tool_result("tool_call", json.dumps({
                    "name": "remove_by_layers",
                    "args": {"source": "unknown_job", "query": "cup", "shots": [[0, 2]], "at": [[0, 1, wide]]},
                    "dry_run": True,
                })))
                self.assertIn("error", res_shot, res_shot)
                self.assertEqual(sent, [])
                self.assertEqual(handle_files(), before)

    def test_unprintable_frame_diagnostic_preserves_point_ownership_error(self):
        from freedirector import harness

        limit = sys.get_int_max_str_digits()
        if not limit:
            self.skipTest("integer string conversion digit limit is disabled")
        last = (10**limit - 1) // 24
        over = last + 1
        alt_over = 10**(limit - 1)
        ordinary = 3
        self.assertEqual(len(str(last * 24)), limit)
        with self.assertRaises(ValueError):
            str(over * 24)
        with self.assertRaises(ValueError):
            str(alt_over * 24)

        with tempfile.TemporaryDirectory() as tmp:
            s, _ = _make_session(tmp)
            handles_dir = Path(s.dir) / "handles"

            def handle_files():
                return sorted(p.name for p in handles_dir.iterdir()) if handles_dir.is_dir() else []

            native_dir = Path(tmp) / "native"
            native_dir.mkdir()
            native = agent.Session(types.SimpleNamespace(
                session=str(native_dir),
                video=None,
                docs=[],
                reference=[],
                reference_video=[],
                keep_images=0,
                prompt_file=None,
                look_prompt_file=None,
                max_renders=4,
                finish_edit=True,
                dry_run_only=False,
            ))

            n = 56
            records = {
                "job56": {"job": {"id": "job56", "kind": "import"}, "status": "done", "canvas": [128, 96, n]},
                "edit56": {"job": {"id": "edit56", "kind": "branch", "source": "job56"}, "status": "done"},
            }
            sent = []

            def fake_tool(name, args, program, dry, folder, timeout=7200):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry, "steps": [name]}

            with patch.object(client, "record", side_effect=lambda k: records.get(k)), \
                 patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                # Direct _point_groups: printable keeps exact frame, unprintable omits only numeric frame
                with self.assertRaises(ToolError) as cm_ok:
                    layertools._point_groups([[0.5, 0.5, last]], [(0, n)])
                self.assertIs(type(cm_ok.exception), ToolError)
                self.assertEqual(
                    str(cm_ok.exception),
                    f"Point at frame {last * 24} must be inside exactly one selected shot [first,end)",
                )
                for spans in ([(0, n)], [(over * 24, (over + 1) * 24), (over * 24, (over + 2) * 24)]):
                    with self.assertRaises(ToolError) as cm_unp:
                        layertools._point_groups([[0.5, 0.5, over]], spans)
                    self.assertIs(type(cm_unp.exception), ToolError)
                    self.assertEqual(
                        str(cm_unp.exception),
                        "Point must be inside exactly one selected shot [first,end)",
                    )
                # Exact membership still accepts an in-range huge shot without precision loss
                self.assertEqual(
                    layertools._point_groups([[0.5, 0.5, over]], [(over * 24, (over + 1) * 24)]),
                    [[[0.5, 0.5, over]]],
                )

                # Both sides of the decimal limit + ordinary neighbor across known clock and explicit shots
                scenarios = (
                    ("known_clock", {"source": "job56", "query": "cup"}, f"; working frames [0,{n})"),
                    ("explicit_shots", {"source": "unmeasured", "query": "cup", "shots": [[0, 1]]}, ""),
                )
                for scen_name, base_args, clock_suffix in scenarios:
                    for field in ("at", "keep"):
                        for rep in ("typed", "encoded"):
                            for label, sec, printable in (
                                ("ordinary", ordinary, True),
                                ("boundary_printable", last, True),
                                ("boundary_unprintable", over, False),
                                ("alt_unprintable", alt_over, False),
                            ):
                                pts = [[0, 1, sec]]
                                val = pts if rep == "typed" else json.dumps(pts, separators=(",", ":"))
                                payload = {**base_args, field: val}
                                expected_core = (
                                    f"{field}: Point at frame {sec * 24} must be inside exactly one selected shot [first,end){clock_suffix}"
                                    if printable else
                                    f"{field}: Point must be inside exactly one selected shot [first,end){clock_suffix}"
                                )
                                with self.subTest(scen=scen_name, field=field, rep=rep, case=label):
                                    # Direct harness.call
                                    with self.assertRaises(ToolError) as cm:
                                        harness.call("remove_by_layers", payload, dry_run=True)
                                    self.assertIs(type(cm.exception), ToolError)
                                    self.assertEqual(str(cm.exception), expected_core)

                                    # File session
                                    before = handle_files()
                                    sent.clear()
                                    res_file = json.loads(s.tool_result("tool_call", json.dumps({
                                        "name": "remove_by_layers", "args": payload, "dry_run": True,
                                    })))
                                    self.assertIn("error", res_file, res_file)
                                    self.assertIn(expected_core, res_file["error"])
                                    self.assertNotIn("Exceeds the limit", res_file["error"])
                                    self.assertEqual(sent, [])
                                    self.assertEqual(handle_files(), before)

                                    # Native session
                                    sent.clear()
                                    res_native = json.loads(native.tool_result(
                                        "remove_by_layers", json.dumps({**payload, "dry_run": True}),
                                    ))
                                    self.assertIn("error", res_native, res_native)
                                    self.assertIn(expected_core, res_native["error"])
                                    self.assertNotIn("Exceeds the limit", res_native["error"])
                                    self.assertEqual(sent, [])

                # Nested composite subjects[0].at with unprintable frame preserves field and working clock context
                for rep in ("typed", "encoded"):
                    subs = [{"take_edit": ["cup"], "at": [[0.5, 0.5, over]]}]
                    comp_payload = {
                        "original": "job56",
                        "edited": "edit56",
                        "subjects": subs if rep == "typed" else json.dumps(subs, separators=(",", ":")),
                    }
                    expected_sub = f"subjects[0].at: Point must be inside exactly one selected shot [first,end); working frames [0,{n})"
                    with self.subTest(composite_subject_rep=rep):
                        with self.assertRaises(ToolError) as cm:
                            harness.call("composite", comp_payload, dry_run=True)
                        self.assertIs(type(cm.exception), ToolError)
                        self.assertEqual(str(cm.exception), expected_sub)
                        sent.clear()
                        res_file = json.loads(s.tool_result("tool_call", json.dumps({
                            "name": "composite", "args": comp_payload, "dry_run": True,
                        })))
                        self.assertIn(expected_sub, res_file.get("error", ""))
                        self.assertEqual(sent, [])
                        res_native = json.loads(native.tool_result(
                            "composite", json.dumps({**comp_payload, "dry_run": True}),
                        ))
                        self.assertIn(expected_sub, res_native.get("error", ""))
                        self.assertEqual(sent, [])

                # Legal valid neighbors on known clock and explicit shots succeed
                for payload in (
                    {"source": "job56", "query": "cup", "at": [[0.5, 0.5, 2]]},
                    {"source": "unmeasured", "query": "cup", "shots": [[0, 1]], "at": [[0.5, 0.5, 0]]},
                ):
                    self.assertTrue(harness.call("remove_by_layers", payload, dry_run=True)["dry_run"])
                    sent.clear()
                    res_file = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "remove_by_layers", "args": payload, "dry_run": True,
                    })))
                    self.assertNotIn("error", res_file, res_file)
                    self.assertEqual(len(sent), 1)
                    sent.clear()
                    res_native = json.loads(native.tool_result(
                        "remove_by_layers", json.dumps({**payload, "dry_run": True}),
                    ))
                    self.assertNotIn("error", res_native, res_native)
                    self.assertEqual(len(sent), 1)

                # Unknown clock with no shots preserves deferred preview and exact wire value
                for field in ("at", "keep"):
                    deferred = {"source": "unmeasured", "query": "cup", field: [[0, 1, over]]}
                    self.assertTrue(harness.call("remove_by_layers", deferred, dry_run=True)["dry_run"])
                    sent.clear()
                    res_file = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "remove_by_layers", "args": deferred, "dry_run": True,
                    })))
                    self.assertNotIn("error", res_file, res_file)
                    self.assertEqual(len(sent), 1)
                    self.assertEqual(sent[0][1][field], [[0, 1, over]])
                    sent.clear()
                    res_native = json.loads(native.tool_result(
                        "remove_by_layers", json.dumps({**deferred, "dry_run": True}),
                    ))
                    self.assertNotIn("error", res_native, res_native)
                    self.assertEqual(len(sent), 1)
                    self.assertEqual(sent[0][1][field], [[0, 1, over]])


class FilmTimingContradictions(unittest.TestCase):
    def test_edit_region_child_containment_exact_edges_and_whole_angle_donors(self):
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = _make_session(tmp)
            n = 39  # H3 grid: [0], [1..4], [5..8], [9..12], [13..16], [17], [18..21], [22..25], [26..29], [30..33], [34], [35..38]
            records = {
                "src39": {"job": {"id": "src39", "kind": "import"}, "status": "done", "canvas": [128, 96, n]},
                "child39": {"job": {"id": "child39", "kind": "branch", "source": "src39"}, "status": "done"},
                "donor39": {"job": {"id": "donor39", "kind": "import"}, "status": "done", "canvas": [128, 96, n]},
                "donor22": {"job": {"id": "donor22", "kind": "import"}, "status": "done", "canvas": [128, 96, 22]},
            }
            spans = Path(s.dir) / "spans"
            spans.mkdir(exist_ok=True)
            (spans / "plan39.json").write_text(json.dumps({
                "target": "A harbor at dusk.", "arguments": {"frames": n},
            }))
            (spans / "unknown39.json").write_text(json.dumps({"target": "A harbor at dusk."}))

            sent = []

            def fake_tool(name, args, program, dry, folder, timeout=7200):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry, "resolved": True}

            box = [0.2, 0.2, 0.6, 0.6]
            part = {"name": "edge", "kind": "redraw", "box": box}

            with patch.object(client, "record", side_effect=lambda k: records.get(k)), \
                 patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                # Child containment on known and unknown sources (patch mode keeps non-group edges)
                base = {"source": "plan39", "first": 5, "end": 34, "boundary": "patch"}
                for child, valid in (
                    (part, True),
                    ({**part, "first": 6, "end": 33}, True),
                    ({**part, "end": 35}, False),
                    ({**part, "first": 4}, False),
                    ({**part, "first": 34}, False),
                ):
                    for payload in (
                        {"name": "edit_region", "dry_run": True,
                         "args": {**base, "mode": "compose", "prompt": "A harbor at dusk.",
                                  "regions": json.dumps([child])}},
                        {"recipe": "compose_edits", "dry_run": True,
                         "args": {**base, "regions": json.dumps([child])}},
                    ):
                        sent.clear()
                        res = json.loads(s.tool_result("tool_call", json.dumps(payload)))
                        if valid:
                            self.assertNotIn("error", res, (child, payload, res))
                            self.assertEqual(len(sent), 1)
                        else:
                            self.assertIn("error", res, (child, payload, res))
                            self.assertEqual(sent, [])

                # Child containment fails even when source length is unknown
                sent.clear()
                bad_unknown = json.loads(s.tool_result("tool_call", json.dumps({
                    "name": "edit_region", "dry_run": True,
                    "args": {"source": "unknown39", "mode": "compose", "prompt": "A harbor.",
                             "first": 5, "end": 34, "boundary": "patch",
                             "regions": json.dumps([{**part, "first": 0}])},
                })))
                self.assertIn("error", bad_unknown)
                self.assertEqual(sent, [])

                # boundary="exact" requires exact H3 group boundaries for pass and children
                for first, end, child, valid in (
                    (0, 17, part, True),
                    (0, 16, part, False),
                    (0, 17, {**part, "first": 1, "end": 17}, True),
                    (0, 17, {**part, "first": 2, "end": 17}, False),
                ):
                    sent.clear()
                    res = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "edit_region", "dry_run": True,
                        "args": {"source": "child39", "mode": "compose", "prompt": "A harbor.",
                                 "first": first, "end": end, "boundary": "exact", "regions": [child]},
                    })))
                    if valid:
                        self.assertNotIn("error", res)
                    else:
                        self.assertIn("error", res)
                        self.assertEqual(sent, [])

                # Whole-angle place_reference (raw mode="shot" and recipe="replace_angle")
                for first, end, donor, ref, valid in (
                    (0, 17, "donor39", 0, True),       # [1,4,4,4,4] == [1,4,4,4,4]
                    (0, 17, "donor39", 17, True),      # [1,4,4,4,4] == [1,4,4,4,4] at chunk 1
                    (0, 16, "donor39", 0, False),      # split destination group
                    (0, 17, "donor39", 2, False),      # interior donor frame
                    (0, 5, "donor39", 1, False),       # wrong phase: target [1,4] vs donor [4,4]
                    (0, 39, "donor22", 0, False),      # donor too short
                ):
                    vals = {"source": "plan39", "first": first, "end": end,
                            "reference": donor, "reference_frame": ref}
                    for payload in (
                        {"name": "place_reference", "dry_run": True,
                         "args": {**vals, "mode": "shot", "prompt": "A harbor."}},
                        {"recipe": "replace_angle", "dry_run": True, "args": vals},
                    ):
                        sent.clear()
                        res = json.loads(s.tool_result("tool_call", json.dumps(payload)))
                        if valid:
                            self.assertNotIn("error", res, (vals, payload, res))
                            self.assertEqual(len(sent), 1)
                        else:
                            self.assertIn("error", res, (vals, payload, res))
                            self.assertEqual(sent, [])

                # Reuse override on whole-angle preview catches bad donor start before dispatch
                prep = json.loads(s.tool_result("tool_call", json.dumps({
                    "recipe": "replace_angle", "dry_run": True,
                    "args": {"source": "plan39", "first": 0, "end": 17,
                             "reference": "donor39", "reference_frame": 0},
                })))
                sent.clear()
                bad_ov = json.loads(s.tool_result("tool_call", json.dumps({
                    "reuse": prep["prepared"]["reuse"], "args": {"reference_frame": 2}, "dry_run": True,
                })))
                self.assertIn("error", bad_ov)
                self.assertEqual(sent, [])

                # Non-angle interior references (mouth_reaction), overrun, and unknown source preserved
                sent.clear()
                ok_react = json.loads(s.tool_result("tool_call", json.dumps({
                    "recipe": "mouth_reaction", "dry_run": True,
                    "args": {"source": "plan39", "first": 17, "end": n, "box": json.dumps(box), "reference_frame": 2},
                })))
                self.assertNotIn("error", ok_react)
                self.assertEqual(len(sent), 1)

                sent.clear()
                bad_over = json.loads(s.tool_result("tool_call", json.dumps({
                    "recipe": "mouth_reaction", "dry_run": True,
                    "args": {"source": "plan39", "first": 17, "end": n + 1, "box": json.dumps(box), "reference_frame": 2},
                })))
                self.assertIn("error", bad_over)
                self.assertEqual(sent, [])

                sent.clear()
                ok_unk = json.loads(s.tool_result("tool_call", json.dumps({
                    "recipe": "mouth_reaction", "dry_run": True,
                    "args": {"source": "unknown39", "first": 17, "end": n + 1, "box": json.dumps(box), "reference_frame": 2},
                })))
                self.assertNotIn("error", ok_unk)
                self.assertEqual(len(sent), 1)

    def test_native_session_malformed_film_inputs_return_structured_errors_and_preserve_valid_previews(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "native"
            work.mkdir()
            s = agent.Session(types.SimpleNamespace(
                session=str(work),
                video=None,
                docs=[],
                reference=[],
                reference_video=[],
                keep_images=0,
                prompt_file=None,
                look_prompt_file=None,
                max_renders=0,
                finish_edit=True,
                dry_run_only=False,
            ))
            sent = []

            def fake_tool(name, args, program, dry, folder, timeout=7200):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry, "resolved": True}

            box = [0.2, 0.2, 0.6, 0.6]
            part = {"name": "edge", "kind": "redraw", "box": box}

            with patch.object(client, "record", return_value=None), \
                 patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                bad_cases = [
                    ("place_reference", {"source": "sym", "mode": "carry", "prompt": "A harbor.",
                                   "first": 1, "end": "10", "box": box, "dry_run": True}, "$.end"),
                    ("edit_region", {"source": "sym", "mode": "compose", "prompt": "A harbor.",
                                    "first": 1, "end": [10], "regions": [part], "dry_run": True}, "$.end"),
                    ("edit_region", {"source": "sym", "mode": "compose", "prompt": "A harbor.",
                                    "first": 1, "regions": 1, "dry_run": True}, "$.regions"),
                    ("edit_region", {"source": "sym", "mode": "compose", "prompt": "A harbor.",
                                    "first": 1, "regions": json.dumps([{**part, "first": "2"}]), "dry_run": True},
                     "$.regions[0].first"),
                    ("edit_region", {"source": "sym", "mode": "compose", "prompt": "A harbor.",
                                    "first": 1, "regions": json.dumps([{**part, "end": {}}]), "dry_run": True},
                     "$.regions[0].end"),
                ]
                for tool_name, payload, want_path in bad_cases:
                    with self.subTest(tool=tool_name, want=want_path):
                        sent.clear()
                        res = json.loads(s.tool_result(tool_name, json.dumps(payload)))
                        self.assertIn("error", res, res)
                        self.assertIn(want_path, res["error"])
                        self.assertIn("Its form:", res["error"])
                        self.assertEqual(sent, [])

                # Valid typed, quoted, and null-as-absent previews still dispatch cleanly on native sessions
                for tool_name, payload in (
                    ("place_reference", {"source": "sym", "mode": "carry", "prompt": "A harbor.",
                                   "first": 1, "end": 10, "box": box, "dry_run": True}),
                    ("place_reference", {"source": "sym", "mode": "carry", "prompt": "A harbor.",
                                   "first": 1, "end": None, "box": box, "dry_run": True}),
                    ("edit_region", {"source": "sym", "mode": "compose", "prompt": "A harbor.",
                                    "first": 1, "end": 10,
                                    "regions": json.dumps([{**part, "first": 2, "end": 8}]),
                                    "dry_run": True}),
                ):
                    with self.subTest(valid=tool_name, end=payload.get("end")):
                        sent.clear()
                        res = json.loads(s.tool_result(tool_name, json.dumps(payload)))
                        self.assertNotIn("error", res, res)
                        self.assertEqual(len(sent), 1)

    def test_exact_intervals_across_edit_region_modes_and_unknown_dest_donor_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            s, _ = _make_session(tmp)
            records = {
                "base73": {"id": "base73", "canvas": [128, 96, 73], "job": {"kind": "import"}},
                "donor56": {"id": "donor56", "canvas": [128, 96, 56], "job": {"kind": "import"}},
            }
            spans = Path(s.dir) / "spans"
            spans.mkdir(exist_ok=True)
            (spans / "base73.json").write_text(json.dumps({"target": "A harbor at dusk.", "arguments": {"frames": 73}}))
            (spans / "unknown_dst.json").write_text(json.dumps({"target": "A harbor at dusk."}))

            sent = []

            def fake_tool(name, args, program, dry, folder, timeout=7200):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry, "resolved": True}

            box = [0.2, 0.2, 0.6, 0.6]
            with patch.object(client, "record", side_effect=lambda k: records.get(k)), \
                 patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                # On 73 frames, [18,22) is a native group; [19,34) splits it, [18,34) is exact
                for mode, boundary, first, end, extra, valid in (
                    ("replace", "exact", 19, 34, {"box": box}, False),
                    ("replace", "exact", 18, 34, {"box": box}, True),
                    ("replace", "parent", 19, 34, {"box": box}, True),
                    ("replace", "patch", 19, 34, {"box": box}, True),
                    ("restore", None, 19, 34, {"donor": "donor56"}, False),
                    ("restore", None, 18, 34, {"donor": "donor56"}, True),
                    ("restore", "parent", 19, 34, {"donor": "donor56"}, True),
                    ("restore", "patch", 19, 34, {"donor": "donor56"}, True),
                    ("merge", None, 19, 34, {"donor": "donor56", "base": "base73"}, False),
                    ("merge", None, 18, 34, {"donor": "donor56", "base": "base73"}, True),
                    ("merge", "parent", 19, 34, {"donor": "donor56", "base": "base73"}, True),
                    ("merge", "patch", 19, 34, {"donor": "donor56", "base": "base73"}, True),
                ):
                    with self.subTest(mode=mode, boundary=boundary, first=first):
                        args = {"source": "base73", "mode": mode, "prompt": "A harbor at dusk.",
                                "first": first, "end": end, **extra}
                        if boundary is not None:
                            args["boundary"] = boundary
                        sent.clear()
                        res = json.loads(s.tool_result("tool_call", json.dumps({
                            "name": "edit_region", "dry_run": True, "args": args,
                        })))
                        if valid:
                            self.assertNotIn("error", res, res)
                            self.assertEqual(len(sent), 1)
                        else:
                            self.assertIn("error", res, res)
                            self.assertEqual(sent, [])

                # replace_subject recipe with boundary="exact" and reuse override modifying first
                sent.clear()
                bad_recipe = json.loads(s.tool_result("tool_call", json.dumps({
                    "recipe": "replace_subject", "dry_run": True,
                    "args": {"source": "base73", "first": 19, "end": 34, "box": box, "boundary": "exact"},
                })))
                self.assertIn("error", bad_recipe)
                self.assertEqual(sent, [])

                prep = json.loads(s.tool_result("tool_call", json.dumps({
                    "recipe": "replace_subject", "dry_run": True,
                    "args": {"source": "base73", "first": 18, "end": 34, "box": box, "boundary": "exact"},
                })))
                self.assertIn("prepared", prep, prep)
                sent.clear()
                bad_reuse = json.loads(s.tool_result("tool_call", json.dumps({
                    "reuse": prep["prepared"]["reuse"], "args": {"first": 19}, "dry_run": True,
                })))
                self.assertIn("error", bad_reuse)
                self.assertEqual(sent, [])

                # Unknown destination length stays deferred for exact/restore
                sent.clear()
                ok_unk = json.loads(s.tool_result("tool_call", json.dumps({
                    "name": "edit_region", "dry_run": True,
                    "args": {"source": "unknown_dst", "mode": "restore", "prompt": "A harbor.",
                             "first": 19, "end": 34, "donor": "donor56"},
                })))
                self.assertNotIn("error", ok_unk)
                self.assertEqual(len(sent), 1)

                # Whole-angle place_reference with unknown destination and known 56-frame donor suffix checks
                for end, donor, ref, valid in (
                    (34, "donor56", 34, False),       # needs 34 frames, only 22 remain
                    (22, "donor56", 34, True),        # exact fit (22 == 22)
                    (17, "donor56", 34, True),        # sufficient suffix (17 <= 22)
                    (None, "donor56", 34, True),      # omitted end stays deferred
                    (34, "unknown_donor", 0, True),   # unknown donor stays deferred
                ):
                    vals = {"source": "unknown_dst", "first": 0, "reference": donor, "reference_frame": ref}
                    if end is not None:
                        vals["end"] = end
                    payloads = [
                        {"name": "place_reference", "dry_run": True,
                         "args": {**vals, "mode": "shot", "prompt": "A harbor."}},
                    ]
                    if end is not None:
                        payloads.append({"recipe": "replace_angle", "dry_run": True, "args": vals})
                    for payload in payloads:
                        with self.subTest(end=end, donor=donor, payload=payload):
                            sent.clear()
                            res = json.loads(s.tool_result("tool_call", json.dumps(payload)))
                            if valid:
                                self.assertNotIn("error", res, res)
                                self.assertEqual(len(sent), 1)
                            else:
                                self.assertIn("error", res, res)
                                self.assertEqual(sent, [])

                # Non-angle mode is unchanged when destination is unknown and donor suffix is shorter than end-first
                sent.clear()
                ok_non_angle = json.loads(s.tool_result("tool_call", json.dumps({
                    "name": "place_reference", "dry_run": True,
                    "args": {"source": "unknown_dst", "mode": "carry", "prompt": "A harbor.",
                             "first": 0, "end": 34, "box": box, "reference": "donor56", "reference_frame": 34},
                })))
                self.assertNotIn("error", ok_non_angle)
                self.assertEqual(len(sent), 1)

    def test_edit_only_composite_uses_edited_shot_clock_across_session_and_harness(self):
        from freedirector.codecs import viz
        from freedirector.harness import call

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "runs" / "harness"
            (out / "layers").mkdir(parents=True)
            s, _ = _make_session(root / "file")
            ns = agent.Session(types.SimpleNamespace(
                session=str(root / "native"), video=None, docs=[], reference=[], reference_video=[],
                keep_images=0, prompt_file=None, look_prompt_file=None, max_renders=4,
                finish_edit=True, dry_run_only=False,
            ))
            (root / "native").mkdir()
            runs = root / "runs" / "jobs"
            orig_dir = runs / "orig39"
            ed_dir = runs / "ed56"
            orig_dir.mkdir(parents=True)
            ed_dir.mkdir(parents=True)
            orig_mp4 = orig_dir / "video.mp4"
            ed_mp4 = ed_dir / "video.mp4"
            recs = {
                "orig39": {"id": "orig39", "canvas": [64, 48, 39],
                           "job": {"id": "orig39", "kind": "import", "path": str(orig_mp4)}},
                "ed56": {"id": "ed56", "canvas": [64, 48, 56],
                         "job": {"id": "ed56", "kind": "import", "path": str(ed_mp4)}},
                "ed_child": {"id": "ed_child", "job": {"id": "ed_child", "kind": "branch", "source": "ed56"}},
            }
            sent = []

            def fake_tool(name, args, program, dry, cwd):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry, "out": str(out / "layers" / "comp.mp4")}

            with patch.object(client, "OUT", str(out)), \
                 patch.object(client, "record", side_effect=lambda j: recs.get(j)), \
                 patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                for mode, run in (
                    ("file", lambda args: json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite", "args": args, "dry_run": True,
                    })))),
                    ("native", lambda args: json.loads(ns.tool_result("composite", json.dumps({
                        **args, "dry_run": True,
                    })))),
                ):
                    for ed_id in ("ed56", "ed_child"):
                        # Edit-only composite tracks on edited (56 frames): valid up to 56/24 and pin 53/24
                        for ok_args in (
                            {"original": "orig39", "edited": ed_id,
                             "take_edit": ["person"], "shots": [[0, 56 / 24]]},
                            {"original": "orig39", "edited": ed_id,
                             "take_edit": ["person"], "shots": json.dumps([[0, 56 / 24]])},
                            {"original": "orig39", "edited": ed_id, "shots": [[0, 56 / 24]],
                             "subjects": [{"take_edit": ["person"], "at": [[0.5, 0.5, 53 / 24]]}]},
                        ):
                            with self.subTest(mode=mode, ed=ed_id, ok=ok_args):
                                sent.clear()
                                res = run(ok_args)
                                self.assertNotIn("error", res, res)
                                self.assertEqual(len(sent), 1)

                        # Past edited's 56 frames -> refused before dispatch
                        for bad_args in (
                            {"original": "orig39", "edited": ed_id,
                             "take_edit": ["person"], "shots": [[0, 57 / 24]]},
                            {"original": "orig39", "edited": ed_id, "shots": [[0, 56 / 24]],
                             "subjects": [{"take_edit": ["person"], "at": [[0.5, 0.5, 56 / 24]]}]},
                        ):
                            with self.subTest(mode=mode, ed=ed_id, bad=bad_args):
                                sent.clear()
                                res = run(bad_args)
                                self.assertIn("error", res, res)
                                self.assertEqual(sent, [])

                        # Any original-side tracking or base_video stays bounded by original's 39 frames
                        for orig_bound in (
                            {"original": "orig39", "edited": ed_id, "take": ["person"], "shots": [[0, 56 / 24]]},
                            {"original": "orig39", "edited": ed_id, "take": ["person"],
                             "take_edit": ["person"], "shots": [[0, 56 / 24]]},
                            {"original": "orig39", "edited": ed_id, "take_edit": ["person"],
                             "keep": ["post"], "shots": [[0, 56 / 24]]},
                            {"original": "orig39", "edited": ed_id, "shots": [[0, 56 / 24]],
                             "subjects": [{"take_edit": ["person"], "leave": ["hat"]}]},
                            {"original": "orig39", "edited": ed_id, "take_edit": ["person"],
                             "base_video": str(out / "layers" / "base.mp4"), "shots": [[0, 56 / 24]]},
                        ):
                            with self.subTest(mode=mode, ed=ed_id, orig_bound=orig_bound):
                                sent.clear()
                                res = run(orig_bound)
                                self.assertIn("error", res, res)
                                self.assertEqual(sent, [])

                    # Shorter edited (39) with longer original (56): edit-only must cap at edited's 39
                    sent.clear()
                    short_ed = run({"original": "ed56", "edited": "orig39",
                                    "take_edit": ["person"], "shots": [[0, 56 / 24]]})
                    self.assertIn("error", short_ed, short_ed)
                    self.assertEqual(sent, [])

            # Direct harness composite with real 39f original + 56f edited reaches tracker with (56, 53)
            viz.write_video(str(orig_mp4), np.full((39, 48, 64, 3), 20, dtype=np.uint8), crf=0)
            viz.write_video(str(ed_mp4), np.full((56, 48, 64, 3), 180, dtype=np.uint8), crf=0)
            seen = []

            def fake_whole(key, frames, q, all_flag, shots, at=None):
                seen.append((len(frames), round(at[0][2] * 24) if at else None, shots))
                m = np.zeros(frames.shape[:3], dtype=bool)
                m[:, 8:24, 8:24] = True
                return m

            with patch.object(client, "OUT", str(out)), \
                 patch.object(client, "JOBS", str(runs)), \
                 patch.object(client, "record", side_effect=lambda j: recs.get(j)), \
                 patch.object(layertools, "_whole", side_effect=fake_whole):
                res = call("composite", {
                    "original": "orig39",
                    "edited": "ed56",
                    "shots": [[0, 56 / 24]],
                    "subjects": [{"take_edit": ["person"], "at": [[0.5, 0.5, 53 / 24]]}],
                    "out": str(out / "layers" / "edit_only_56.mp4"),
                })
            self.assertEqual(seen, [(56, 53, [[0, 56 / 24]])])
            self.assertEqual(res["frames"], 39)

    def test_untimed_native_preview_vs_real_call_and_exact_split_diagnostic(self):
        from freedirector.harness import call
        from freedirector.harness.rendering.cinema import check_patch_bounds

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s, box = _make_session(root / "sess")
            layer_mp4 = Path(s.dir) / "take1.mp4"
            layer_mp4.write_bytes(b"MP4")
            box.takes.add(source="parent", root="parent", frames=39, video=str(layer_mp4),
                          action="remove", query="hat", prompt="empty")
            sent = []

            def fake_tool(name, args, program, dry, cwd):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry}

            # Untimed native preview converts take refs on mocked transport; real call rejects undeclared field
            with patch.object(agent, "call_tool_cli", side_effect=fake_tool), \
                 patch.object(client, "record", return_value=None):
                s.run_tool("composite", {
                    "original": "parent", "edited": "parent",
                    "subjects": [{"edited": "take1", "fill": "take1"}], "dry_run": True,
                })
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0][1]["subjects"], [{"edited": str(layer_mp4), "fill": str(layer_mp4)}])

                # Timed native call still validates subjects before dispatch
                sent.clear()
                timed_bad = s.run_tool("composite", {
                    "original": "parent", "edited": "parent", "shots": [[0, 1.0]],
                    "subjects": [{"edited": "take1", "fill": "take1"}], "dry_run": True,
                })
                self.assertIn("error", timed_bad)
                self.assertEqual(sent, [])

            with self.assertRaises(ToolError):
                call("composite", {
                    "original": "parent", "edited": "parent",
                    "subjects": [{"edited": str(layer_mp4), "fill": str(layer_mp4)}],
                }, dry_run=True)

        # check_patch_bounds reports both "cut splits" and exact group boundaries on pass and child splits
        with self.assertRaises(ToolError) as pass_cm:
            check_patch_bounds(0, 19, frames=22, mode="replace", boundary="exact")
        self.assertIn("cut splits", str(pass_cm.exception))
        self.assertIn("[18,22)", str(pass_cm.exception))
        self.assertIn("group boundaries", str(pass_cm.exception))

        with self.assertRaises(ToolError) as child_cm:
            check_patch_bounds(0, 22, regions=[{"name": "sub", "first": 0, "end": 19}],
                               frames=22, mode="compose", boundary="exact")
        self.assertIn("sub: ", str(child_cm.exception))
        self.assertIn("cut splits", str(child_cm.exception))
        self.assertIn("[18,22)", str(child_cm.exception))
        self.assertIn("group boundaries", str(child_cm.exception))

        # Exact boundary neighbor passes cleanly
        check_patch_bounds(0, 18, regions=[{"name": "sub", "first": 1, "end": 17}],
                           frames=22, mode="compose", boundary="exact")


class ExplicitRemovalShotOwnership(unittest.TestCase):
    def _observe(self, entry, n):
        frames = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, 32, 32, 3))
        src_frames, run_frames = [], []

        def fake_boxes(per, image, *args):
            idx = int(image[0, 0, 0])
            (run_frames if idx >= 128 else src_frames).append(idx % 128)
            return [[0.2, 0.25, 0.4, 0.45]]

        with patch.object(verify, "boxes", side_effect=fake_boxes):
            res = verify.checks(None, None, frames, frames + 128, {"edit": {"entry": entry}}, None)["edit"]
        self.assertEqual(res["samples"], len(src_frames))
        self.assertEqual(src_frames, run_frames)
        return src_frames

    def test_kinds_and_verify_use_rounded_half_open_ownership_for_explicit_removal_shots(self):
        n, cut = 22, 10
        adj = [[0.0, round(cut / 24, 3)], [round(cut / 24, 3), round(n / 24, 3)]]

        # 1. Single pin right on cut belongs ONLY to shot 1 -> shot 0 is bare -> rejected in kinds
        single_on_cut = {
            "name": "rm_cut", "kind": "remove", "query": "bottle",
            "time": [0.0, n / 24], "shots": adj, "at": [0.25, 0.35, cut / 24],
        }
        self.assertTrue(kinds.problems(single_on_cut))
        with self.assertRaises(ValueError):
            kinds.expand(single_on_cut)
        # Meanwhile chains._subject preserves optional unpinned-shot behavior
        chain_obj = chains._subject("bottle", [[0.25, 0.35, cut / 24]], adj)
        self.assertEqual([leaf["detector"].get("near") for leaf in chain_obj["union"]],
                         [None, [0.25, 0.35, cut / 24]])

        # 2. Adjacent cut pins [cut-2, cut] assign one leaf per shot, preserving wire values, of & protect
        two_pins = {
            "name": "rm_adj", "kind": "remove", "query": "bottle",
            "time": [0.0, n / 24], "shots": adj,
            "at": [[0.25, 0.35, (cut - 2) / 24], [0.26, 0.35, cut / 24]],
            "protect": ["hand"], "of": "person",
        }
        self.assertEqual(kinds.problems(two_pins), [])
        _, info = kinds.expand(two_pins)
        obj = info["object"]
        self.assertIn("intersect", obj)
        leaves = obj["intersect"][0]["union"]
        self.assertEqual([[l["detector"]["within"], l["detector"]["near"], l["detector"]["protect"]] for l in leaves], [
            [adj[0], [0.25, 0.35, (cut - 2) / 24], ["hand"]],
            [adj[1], [0.26, 0.35, cut / 24], ["hand"]],
        ])
        # Verify follower does NOT cross from frame 8 into frame 10 (shot 1)
        sampled = self._observe(two_pins, n)
        self.assertEqual(sampled, [8, 5, 2, 10, 13, 16, 19])

        # 3. Rounded decimal point (cut - 0.25)/24 rounds to cut -> shot 1; point 1/24 -> shot 0
        rounded = {
            "name": "rm_round", "kind": "remove", "query": "bottle",
            "time": [0.0, n / 24], "shots": adj,
            "at": [[0.25, 0.35, (cut - 0.25) / 24], [0.26, 0.35, 1 / 24]],
        }
        self.assertEqual(kinds.problems(rounded), [])
        _, info_r = kinds.expand(rounded)
        self.assertEqual([[l["detector"]["within"], l["detector"]["near"]] for l in info_r["object"]["union"]], [
            [adj[0], [0.26, 0.35, 1 / 24]],
            [adj[1], [0.25, 0.35, (cut - 0.25) / 24]],
        ])
        # Point order is preserved in verify.check_remove (shot 1 point first, then shot 0 point)
        self.assertEqual(self._observe(rounded, n), [10, 13, 16, 19, 1, 4, 7])

        # 4. Single-frame shot [10, 11) + [11, 22)
        single_frame = {
            "name": "rm_one", "kind": "remove", "query": "bottle",
            "time": [0.0, n / 24], "shots": [[10 / 24, 11 / 24], [11 / 24, n / 24]],
            "at": [[0.25, 0.35, 10 / 24], [0.26, 0.35, 11 / 24]],
        }
        self.assertEqual(kinds.problems(single_frame), [])
        self.assertEqual(self._observe(single_frame, n), [10, 11, 14, 17, 20])

        # 5. Ambiguous overlap rejected in both kinds and verify
        ambig = {
            "name": "rm_ambig", "kind": "remove", "query": "bottle",
            "time": [0.0, n / 24], "shots": [[0.0, (cut + 2) / 24], [cut / 24, n / 24]],
            "at": [0.25, 0.35, (cut + 1) / 24],
        }
        self.assertTrue(kinds.problems(ambig))
        with self.assertRaises(ToolError):
            self._observe(ambig, n)

        # 6. Time-only removal (no shots) keeps inclusive end unchanged (no global end shift!)
        time_only = {
            "name": "rm_time", "kind": "remove", "query": "bottle",
            "time": [0.0, cut / 24], "at": [0.25, 0.35, (cut - 3) / 24],
        }
        self.assertEqual(kinds.problems(time_only), [])
        self.assertIn(cut, self._observe(time_only, n))  # 7, 10, 4, 1 includes inclusive end 10

        # 7. Non-removal kinds keep existing shot matching unchanged
        non_rm = {
            "name": "mv", "kind": "move", "query": "bottle", "dx": 0.1,
            "time": [0.0, n / 24], "shots": adj, "at": [0.25, 0.35, cut / 24],
        }
        self.assertEqual(kinds.problems(non_rm), [])
        _, info_mv = kinds.expand(non_rm)
        self.assertEqual(len(info_mv["object"]["union"]), 2)


if __name__ == "__main__":
    unittest.main()
