# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import freedirector.harness  # noqa: F401 - register tools
from freedirector import agent, edit, video_agent
from freedirector.edit.execution import session as edit_session
from freedirector.harness import ToolError, call
from freedirector.harness.composition import chains
from freedirector.harness import client, registry
from freedirector.video_agent.session import source as video_source


def _plain_session(folder, video=None, *, max_renders=0):
    return agent.Session(types.SimpleNamespace(
        session=str(folder),
        video=str(video) if video else None,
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


def _file_session(folder, *, max_renders=0):
    clip = Path(folder) / "fixture.mp4"
    clip.write_bytes(b"identity-only")
    s = _plain_session(folder, video=clip, max_renders=max_renders)
    offer = agent.offered(agent.harness_tools() + agent.own_tools([]), True)
    info = dict(width=128, height=96, frames=22, fps=24, survey=[dict(shot=1, first=0, end=22, keys=[0, 21])])
    with mock.patch.object(video_source, "stage", return_value=(clip, info)):
        s.video = video_agent.Video(s, agent.fn, offer)
    s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in s.video.tools}
    return s


class DeclaredSchemaValidation(unittest.TestCase):
    def test_exclusive_bounds_and_bool_not_number(self):
        schema_lo = {"type": "number", "exclusiveMinimum": 0}
        self.assertTrue(registry.validate(0, schema_lo))
        self.assertTrue(registry.validate(-0.1, schema_lo))
        self.assertTrue(registry.validate(float("nan"), schema_lo))
        self.assertTrue(registry.validate(True, schema_lo))
        self.assertEqual(registry.validate(1e-6, schema_lo), [])

        schema_hi = {"type": "number", "minimum": 0, "exclusiveMaximum": 1}
        self.assertTrue(registry.validate(1, schema_hi))
        self.assertTrue(registry.validate(1.0, schema_hi))
        self.assertTrue(registry.validate(1.1, schema_hi))
        self.assertTrue(registry.validate(float("nan"), schema_hi))
        self.assertTrue(registry.validate(False, schema_hi))
        self.assertEqual(registry.validate(0, schema_hi), [])
        self.assertEqual(registry.validate(0.999, schema_hi), [])

    def test_min_length_uses_code_points_without_trimming(self):
        schema = {"type": "string", "minLength": 1}
        self.assertTrue(registry.validate("", schema))
        self.assertEqual(registry.validate(" ", schema), [])
        self.assertEqual(registry.validate("\u00e9", schema), [])

        plain = {"type": "string"}
        self.assertEqual(registry.validate("", plain), [])

        # anyOf with minLength on both branches (remove_by_layers.place)
        place_schema = registry.TOOLS["remove_by_layers"].parameters["properties"]["place"]
        self.assertTrue(registry.validate("", place_schema))
        self.assertTrue(registry.validate([""], place_schema))
        self.assertEqual(registry.validate(" ", place_schema), [])
        self.assertEqual(registry.validate(["empty floor"], place_schema), [])

    def test_anchored_pattern_rejects_trailing_newline(self):
        sha = "0123456789abcdef" * 4
        schema = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
        self.assertEqual(registry.validate(sha, schema), [])
        self.assertTrue(registry.validate(sha + "\n", schema))
        self.assertTrue(registry.validate("\n" + sha, schema))
        self.assertTrue(registry.validate(sha.upper(), schema))
        self.assertTrue(registry.validate(sha[:-1], schema))
        self.assertTrue(registry.validate(sha + "0", schema))

        # Unanchored patterns retain substring search semantics
        unanchored = {"type": "string", "pattern": "abc"}
        self.assertEqual(registry.validate("xxabcyy", unanchored), [])
        self.assertTrue(registry.validate("xyz", unanchored))

    def test_schema_valued_additional_properties_checks_undeclared_keys_only(self):
        schema = {
            "type": "object",
            "properties": {"known": {"type": "string"}},
            "additionalProperties": {"type": "number", "minimum": 0},
        }
        self.assertEqual(registry.validate({"known": "ok", "extra": 0.5}, schema), [])
        self.assertTrue(registry.validate({"known": "ok", "extra": -1}, schema))
        self.assertTrue(registry.validate({"known": "ok", "extra": "bad"}, schema))
        self.assertTrue(registry.validate({"known": 123}, schema))

        # Preserve open objects and additionalProperties: False and null rules
        self.assertEqual(registry.validate({"anything": [1, 2]}, {"type": "object"}), [])
        self.assertTrue(registry.validate({"x": 1}, {"type": "object", "properties": {}, "additionalProperties": False}))
        nullable = {"type": ["number", "null"], "exclusiveMinimum": 0}
        self.assertEqual(registry.validate(None, nullable), [])
        self.assertTrue(registry.validate(0, nullable))
        self.assertEqual(registry.validate(0.5, nullable), [])

        # Declared map schemas on repair.margin.weight and branch.check
        margin_schema = registry.TOOLS["repair"].parameters["properties"]["margin"]
        self.assertTrue(registry.validate({"grow": 1, "weight": {"2": True}}, margin_schema))
        self.assertTrue(registry.validate({"grow": 1, "weight": {"2": -1}}, margin_schema))
        self.assertTrue(registry.validate({"grow": 1, "weight": {"2": 2}}, margin_schema))
        self.assertEqual(registry.validate({"grow": 1, "weight": {"2": 0.5}}, margin_schema), [])
        self.assertEqual(registry.validate({"grow": 1, "weight": 0.5}, margin_schema), [])

        check_schema = registry.TOOLS["branch"].parameters["properties"]["check"]
        self.assertTrue(registry.validate({"rim": False}, check_schema))
        self.assertTrue(registry.validate({"rim": {}}, check_schema))
        self.assertEqual(registry.validate({"rim": {"kind": "replace", "extra": 1}}, check_schema), [])

    def test_declared_tool_calls_reject_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.mp4"
            clip.write_bytes(b"fixture-video")
            sha = hashlib.sha256(clip.read_bytes()).hexdigest()

            # import_video: anchored hex pattern rejects trailing newline before handler
            with self.assertRaisesRegex(ToolError, r"input_sha256.*pattern"):
                call("import_video", {"path": str(clip), "prompt": "p", "input_sha256": sha + "\n"}, dry_run=True)
            ok_imp = call("import_video", {"path": str(clip), "prompt": "p", "input_sha256": sha}, dry_run=True)
            self.assertEqual(ok_imp["submit"]["input_sha256"], sha)

            # place_reference: valid mode/first/box so negative controls fail only for declared rules
            base_film = {"source": "job_01", "mode": "carry", "prompt": "p", "first": 0, "box": [0, 0, 1, 1]}
            with mock.patch.object(client, "record", return_value=None):
                with self.assertRaisesRegex(ToolError, r"scale.*must be greater than 0"):
                    call("place_reference", {**base_film, "scale": 0}, dry_run=True)
                with self.assertRaisesRegex(ToolError, r"supersede.*pattern"):
                    call("place_reference", {**base_film, "supersede": sha + "\n"}, dry_run=True)
                with self.assertRaisesRegex(ToolError, r"prompt.*minLength"):
                    call("place_reference", {**base_film, "prompt": ""}, dry_run=True)
                ok_film = call("place_reference", {**base_film, "scale": 1.5, "supersede": sha}, dry_run=True)
                self.assertEqual(ok_film["resolved"], False)

            # check_pass: strict fraction > 0
            retain_base = {"name": "r", "reference": "job_00", "box": [0.1, 0.1, 0.5, 0.5]}
            with self.assertRaisesRegex(ToolError, r"fraction.*must be greater than 0"):
                call("check_pass", {"edited": "job_01",
                                    "retain": [{**retain_base, "fraction": 0}]}, dry_run=True)
            ok_chk = call("check_pass", {"edited": "job_01",
                                         "retain": [{**retain_base, "fraction": 0.01}]},
                          dry_run=True)
            self.assertEqual(ok_chk["edited"], "job_01")

            # remove_by_layers: minLength on words and place branches
            with self.assertRaisesRegex(ToolError, r"words.*minLength"):
                call("remove_by_layers", {"source": "job_01", "query": "cup", "words": ""}, dry_run=True)
            with self.assertRaisesRegex(ToolError, r"place.*matches none of the allowed forms"):
                call("remove_by_layers", {"source": "job_01", "query": "cup", "place": [""]}, dry_run=True)
            ok_rm = call("remove_by_layers", {"source": "job_01", "query": "cup", "words": "a",
                                              "prompt": "empty floor", "place": ["empty floor"], "draw": False},
                         dry_run=True)
            self.assertTrue(ok_rm["dry_run"])

            # branch & repair: schema-valued additionalProperties checked before handler
            with self.assertRaisesRegex(ToolError, r"check\.bad.*missing 'kind'"):
                call("branch", {"source": "job_01", "start": 1, "mask": {"box": [0, 0, 1, 1]}, "prompt": "p",
                                "check": {"bad": {}}}, dry_run=True)
            with self.assertRaisesRegex(ToolError, r"check\.rim.*expected object, got bool"):
                call("branch", {"source": "job_01", "start": 1, "mask": {"box": [0, 0, 1, 1]}, "prompt": "p",
                                "check": {"rim": False}}, dry_run=True)
            with self.assertRaisesRegex(ToolError, r"margin\.weight.*matches none of the allowed forms"):
                call("repair", {"source": "job_01", "start": 1, "mask": {"box": [0, 0, 1, 1]}, "prompt": "p",
                                "margin": {"grow": 1, "weight": {"2": True}}}, dry_run=True)
            self.assertIsNone(registry.misfit("repair", {"source": "job_01", "start": 1, "mask": {"box": [0, 0, 1, 1]},
                                                         "prompt": "p", "margin": {"grow": 1, "weight": {"2": 0.5}}},
                                              registry.TOOLS["repair"].parameters))

            # make_mask: strict exclusiveMaximum on shape.inner
            with self.assertRaisesRegex(ToolError, r"inner.*must be less than 1"):
                call("make_mask", {"source": "job_01",
                                   "mask": {"shape": {"kind": "ellipse", "box": [0, 0, 1, 1], "inner": 1}}},
                     dry_run=True)
            self.assertIsNone(registry.misfit("make_mask", {
                "source": "job_01", "mask": {"shape": {"kind": "ellipse", "box": [0, 0, 1, 1], "inner": 0.99}},
            }, registry.TOOLS["make_mask"].parameters))


class EncodedSeedBilling(unittest.TestCase):
    def test_renders_needed_decodes_json_string_seeds_without_mutation(self):
        args = {"source": "job_01", "query": "cup", "seeds": "[0, 1, 2]"}
        self.assertEqual(chains.renders_needed("restyle_by_draft", args), 3)
        self.assertEqual(args["seeds"], "[0, 1, 2]")

        args_ws = {"source": "job_01", "query": "cup", "seeds": " [0, 1] "}
        self.assertEqual(chains.renders_needed("remove_by_layers", args_ws), 2)
        self.assertEqual(args_ws["seeds"], " [0, 1] ")

        # Edge and zero-cost cases preserved
        self.assertEqual(chains.renders_needed("restyle_by_draft", {"finish": "tint", "seeds": "[0, 1]"}), 0)
        self.assertEqual(chains.renders_needed("remove_by_layers", {"draw": False, "seeds": "[0, 1, 2]"}), 0)
        self.assertEqual(chains.renders_needed("restyle_by_draft", {"seeds": "not-json"}), 1)
        self.assertEqual(chains.renders_needed("restyle_by_draft", {"seeds": "[]"}), 1)
        self.assertEqual(chains.renders_needed("restyle_by_draft", {"seeds": "{}"}), 1)
        self.assertEqual(chains.renders_needed("restyle_by_repair", {"change": "restyle"}), 2)
        self.assertEqual(chains.renders_needed("restyle_by_repair", {"change": "replace"}), 1)
        self.assertEqual(chains.renders_needed("repair", {"seeds": "[0, 1, 2]"}), 1)
        self.assertEqual(chains.renders_needed("remove_by_repair", {"seeds": "[0, 1, 2]"}), 1)

    def test_session_and_reuse_bill_encoded_seeds_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Native Session.tool_result
            native_dir = tmp_path / "native"
            native_dir.mkdir()
            s = _plain_session(native_dir, max_renders=1)
            offer = agent.offered(agent.harness_tools() + agent.own_tools([]), True)
            s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in offer}
            restyle_payload = {"source": "job_01", "query": "cup", "rgb": [1, 0, 0], "prompt": "a red cup",
                               "phrase": "red cup", "seeds": "[0, 1, 2]"}
            sent = []

            def fake_tool(name, args, program, dry, cwd):
                sent.append((name, dict(args), dry))
                if dry:
                    return call(name, args, dry_run=True)
                return {"dry_run": False, "take": str(native_dir / "out.mp4"), "calls": []}

            with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                out = json.loads(s.tool_result("restyle_by_draft", json.dumps(restyle_payload)))
                self.assertIn("error", out)
                self.assertIn("3 here", out["error"])
                self.assertEqual(sent, [])

                # Exact cap allows dispatch and preserves wire string
                s.a.max_renders = 3
                ok = json.loads(s.tool_result("restyle_by_draft", json.dumps(restyle_payload)))
                self.assertNotIn("error", ok)
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0][1]["seeds"], "[0, 1, 2]")

                # Zero-cost finish=tint runs even with 0 renders left
                s.a.max_renders = 1
                s.jobs = ["prior"]
                sent.clear()
                tint_ok = json.loads(s.tool_result("restyle_by_draft", json.dumps({
                    **restyle_payload, "finish": "tint", "seeds": "[0]",
                })))
                self.assertNotIn("error", tint_ok)
                self.assertEqual(len(sent), 1)

                # Native remove_by_layers with invalid quoted seed item reports $.seeds[1], not 2-render cap
                s.jobs = []
                s.a.max_renders = 1
                sent.clear()
                bad_native_seed = json.loads(s.tool_result("remove_by_layers", json.dumps({
                    "source": "job_01", "query": "cup", "prompt": "empty table", "draw": True, "seeds": "[7, false]",
                })))
                self.assertIn("error", bad_native_seed)
                self.assertIn("$.seeds[1]", bad_native_seed["error"])
                self.assertIn("Its form:", bad_native_seed["error"])
                self.assertNotIn("renders once per seed", bad_native_seed["error"])
                self.assertEqual(sent, [])

            # 2. File Video session: preview, read-only, reuse cap/overrides, literal locks, typed-only recipe
            file_dir = tmp_path / "file"
            file_dir.mkdir()
            fs = _file_session(file_dir, max_renders=1)
            raw_seeds = "  [0, 1]\n"
            rm_args = {"source": "job_01", "query": "cup", "prompt": "empty table", "draw": True, "seeds": raw_seeds}
            sent.clear()

            with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                # Prepare preview handle
                prep = json.loads(fs.tool_result("tool_call", json.dumps({
                    "name": "remove_by_layers", "args": rm_args, "dry_run": True,
                })))
                self.assertIn("prepared", prep)
                key = prep["prepared"]["reuse"]
                self.assertEqual(fs.video.handles.read(key)["value"]["seeds"], raw_seeds)

                # Read-only without args does not dispatch
                sent.clear()
                ro = json.loads(fs.tool_result("tool_call", json.dumps({"reuse": key})))
                self.assertIs(ro["executed"], False)
                self.assertEqual(sent, [])

                # Reuse execute below cap refuses before dispatch
                refused = json.loads(fs.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                self.assertIn("error", refused)
                self.assertIn("2 here", refused["error"])
                self.assertEqual(sent, [])

                # Override down to 1 seed fits remaining cap=1 and dispatches
                down = json.loads(fs.tool_result("tool_call", json.dumps({"reuse": key, "args": {"seeds": "[4]"}})))
                self.assertNotIn("error", down)
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0][1]["seeds"], "[4]")

                # Exact cap=2 dispatches saved handle untouched
                fs.a.max_renders = 2
                sent.clear()
                exact = json.loads(fs.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                self.assertNotIn("error", exact)
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0][1]["seeds"], raw_seeds)

                # Override up to 3 seeds refuses before dispatch at cap=2
                sent.clear()
                up = json.loads(fs.tool_result("tool_call", json.dumps({"reuse": key, "args": {"seeds": "[0, 1, 2]"}})))
                self.assertIn("error", up)
                self.assertIn("3 here", up["error"])
                self.assertEqual(sent, [])

                # Literal lock on draw=False handle: exact wire value or {} allowed; typed/reformatted/draw=True refused
                fs.a.max_renders = 1
                fs.jobs = ["prior"]
                lock_prep = json.loads(fs.tool_result("tool_call", json.dumps({
                    "name": "remove_by_layers", "args": {**rm_args, "draw": False}, "dry_run": True,
                })))
                lock_key = lock_prep["prepared"]["reuse"]
                sent.clear()
                for bad_override in ({"seeds": [0, 1]}, {"seeds": "[0, 1]"}, {"draw": True}):
                    blocked = json.loads(fs.tool_result("tool_call", json.dumps({
                        "reuse": lock_key, "args": bad_override,
                    })))
                    self.assertIn("error", blocked)
                    self.assertEqual(sent, [])
                for good_override in ({}, {"seeds": raw_seeds}):
                    allowed = json.loads(fs.tool_result("tool_call", json.dumps({
                        "reuse": lock_key, "args": good_override,
                    })))
                    self.assertNotIn("error", allowed)
                self.assertEqual(len(sent), 2)

                # Typed-only recipe gate on direct layer recipes rejects quoted seeds independent of render budget
                handles_dir = fs.video.handles.directory
                for recipe_name, base_args, quoted_seeds, typed_seeds in (
                    ("unknown_background", rm_args, "[2, 7]", [2, 7]),
                    ("hybrid_restyle", {
                        "source": "job_01", "query": "cup", "rgb": [0.2, 0.5, 0.8],
                        "prompt": "a blue cup on wood", "phrase": "blue cup",
                    }, "[3, 9]", [3, 9]),
                ):
                    for label, cap, dry in (("below", 1, False), ("preview", 2, True), ("exact", 2, False)):
                        fs.jobs = []
                        fs.a.max_renders = cap
                        before_handles = sorted(handles_dir.glob("*.json")) if handles_dir.is_dir() else []
                        sent.clear()
                        bad_quoted = json.loads(fs.tool_result("tool_call", json.dumps({
                            "recipe": recipe_name,
                            "args": {**base_args, "seeds": quoted_seeds},
                            "dry_run": dry,
                        })))
                        self.assertIn("error", bad_quoted, (recipe_name, label, bad_quoted))
                        self.assertIn("$.seeds", bad_quoted["error"], (recipe_name, label, bad_quoted))
                        self.assertNotIn("renders once per seed", bad_quoted["error"])
                        self.assertNotIn("prepared", bad_quoted)
                        self.assertEqual(sent, [])
                        after_handles = sorted(handles_dir.glob("*.json")) if handles_dir.is_dir() else []
                        self.assertEqual(after_handles, before_handles)

                    # Typed seeds on recipe obey render cap before dispatch
                    fs.jobs = []
                    fs.a.max_renders = 1
                    sent.clear()
                    cap_recipe = json.loads(fs.tool_result("tool_call", json.dumps({
                        "recipe": recipe_name, "args": {**base_args, "seeds": typed_seeds}, "dry_run": False,
                    })))
                    self.assertIn("error", cap_recipe)
                    self.assertIn("2 here", cap_recipe["error"])
                    self.assertEqual(sent, [])
                    fs.a.max_renders = 2
                    ok_recipe = json.loads(fs.tool_result("tool_call", json.dumps({
                        "recipe": recipe_name, "args": {**base_args, "seeds": typed_seeds}, "dry_run": False,
                    })))
                    self.assertNotIn("error", ok_recipe)
                    self.assertEqual(len(sent), 1)

                # Mixed valid/invalid pair: typed seeds alongside quoted timing works; quoted seeds alongside
                # quoted timing is still rejected at $.seeds independent of budget (different values)
                fs.jobs = []
                fs.a.max_renders = 2
                sent.clear()
                mixed_valid = json.loads(fs.tool_result("tool_call", json.dumps({
                    "recipe": "unknown_background",
                    "args": {**rm_args, "shots": "[[0, 0.5]]", "seeds": [5, 11]},
                    "dry_run": False,
                })))
                self.assertNotIn("error", mixed_valid, mixed_valid)
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0][1]["shots"], [[0, 0.5]])
                self.assertEqual(sent[0][1]["seeds"], [5, 11])

                sent.clear()
                before_handles = sorted(handles_dir.glob("*.json")) if handles_dir.is_dir() else []
                mixed_invalid = json.loads(fs.tool_result("tool_call", json.dumps({
                    "recipe": "unknown_background",
                    "args": {**rm_args, "shots": "[[0, 0.75]]", "seeds": "[13, 19]"},
                    "dry_run": False,
                })))
                self.assertIn("error", mixed_invalid)
                self.assertIn("$.seeds", mixed_invalid["error"])
                self.assertNotIn("prepared", mixed_invalid)
                self.assertEqual(sent, [])
                self.assertEqual(sorted(handles_dir.glob("*.json")), before_handles)

                # Invalid seed item in quoted seeds with 1 render left reports $.seeds[1], not 2-render cap
                fs.jobs = []
                fs.a.max_renders = 1
                self.assertEqual(chains.renders_needed("remove_by_layers", {"seeds": "[7, false]"}), 1)
                self.assertEqual(chains.renders_needed("remove_by_layers", {"seeds": [7, False]}), 1)
                self.assertEqual(chains.renders_needed("remove_by_layers", {"seeds": [-1, 2]}), 1)
                self.assertEqual(chains.renders_needed("remove_by_layers", {"seeds": "[7, 11]"}), 2)
                for req in (
                    {"name": "remove_by_layers", "args": {**rm_args, "seeds": "[7, false]"}},
                    {"reuse": key, "args": {"seeds": "[7, false]"}},
                ):
                    sent.clear()
                    bad_item = json.loads(fs.tool_result("tool_call", json.dumps(req)))
                    self.assertIn("error", bad_item)
                    self.assertIn("$.seeds[1]", bad_item["error"])
                    self.assertIn("Its form:", bad_item["error"])
                    self.assertNotIn("renders once per seed", bad_item["error"])
                    self.assertEqual(sent, [])

    def test_edit_tool_bills_encoded_seeds_before_execution(self):
        payload = {"source": "job_01", "query": "cup", "rgb": [1, 0, 0], "prompt": "a red cup",
                   "phrase": "red cup", "seeds": "[0, 1, 2]"}
        calls = []

        def runner(name, args, dry_run):
            calls.append((name, dict(args), dry_run))
            return {"take": "/tmp/out.mp4", "calls": []}

        with edit_session.opened(max_renders=1, runner=runner):
            with self.assertRaisesRegex(edit.EditError, r"makes 3 renders"):
                edit.tool("restyle_by_draft", payload)
        self.assertEqual(calls, [])
        self.assertEqual(payload["seeds"], "[0, 1, 2]")

        # Exact cap allows dispatch without mutating wire string
        with edit_session.opened(max_renders=3, runner=runner):
            res = edit.tool("restyle_by_draft", payload)
        self.assertEqual(res["take"], "/tmp/out.mp4")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["seeds"], "[0, 1, 2]")

        # Zero-cost remove_by_layers(draw=False) allowed even when cap is spent
        calls.clear()
        with edit_session.opened(max_renders=1, renders=["prior"], runner=runner):
            edit.tool("remove_by_layers", {"source": "job_01", "query": "cup", "draw": False, "seeds": "[0, 1]"})
        self.assertEqual(len(calls), 1)

    def test_strict_recipe_malformed_seeds_and_native_typed_only_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file_dir = root / "file_sess"
            native_dir = root / "native_sess"
            file_dir.mkdir()
            native_dir.mkdir()
            fs = _file_session(file_dir, max_renders=2)
            ns = _plain_session(native_dir, max_renders=2)
            native_box = video_agent.Toolbox(ns, agent.harness_tools(), native=True)
            self.assertIn("latent_remove", native_box.planner.cards)
            self.assertNotIn("latent_remove", fs.video.planner.cards)

            sent = []

            def fake_tool(name, args, program, dry, cwd):
                sent.append((name, dict(args), dry))
                return {"dry_run": dry, "job": "ok_01", "status": "done"}

            rm_args = {"source": "src_01", "query": "cup", "prompt": "empty table", "place": "table"}
            with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool), \
                 mock.patch.object(client, "record", return_value=None):
                # 1. Direct unknown_background: malformed array text fails at $.seeds before dispatch
                fs_handles = fs.video.handles.directory
                for dry in (True, False):
                    before = sorted(fs_handles.glob("*.json")) if fs_handles.is_dir() else []
                    sent.clear()
                    bad = json.loads(fs.tool_result("tool_call", json.dumps({
                        "recipe": "unknown_background",
                        "args": {**rm_args, "seeds": "[0,"},
                        "dry_run": dry,
                    })))
                    self.assertIn("error", bad, bad)
                    self.assertIn("$.seeds", bad["error"])
                    self.assertNotIn("prepared", bad)
                    self.assertEqual(sent, [])
                    after = sorted(fs_handles.glob("*.json")) if fs_handles.is_dir() else []
                    self.assertEqual(after, before)

                # Valid typed neighbor reaches dispatch cleanly
                fs.jobs = []
                sent.clear()
                good = json.loads(fs.tool_result("tool_call", json.dumps({
                    "recipe": "unknown_background",
                    "args": {**rm_args, "seeds": [7, 11]},
                    "dry_run": False,
                })))
                self.assertNotIn("error", good, good)
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0][1]["seeds"], [7, 11])

                # 2. Native non-SHOTS typed-only recipe latent_remove: typed mask works; quoted & malformed fail
                ns_handles = native_box.handles.directory
                valid_mask = {"box": [0.2, 0.2, 0.6, 0.8]}
                for dry in (True, False):
                    for bad_label, bad_mask in (
                        ("quoted_object", json.dumps(valid_mask)),
                        ("malformed_object", '{"box":'),
                    ):
                        with self.subTest(recipe="latent_remove", case=bad_label, dry=dry):
                            before = sorted(ns_handles.glob("*.json")) if ns_handles.is_dir() else []
                            sent.clear()
                            with self.assertRaises(ToolError) as cm:
                                native_box.call("tool_call", {
                                    "recipe": "latent_remove",
                                    "args": {"source": "gen_01", "prompt": "empty table", "mask": bad_mask},
                                    "dry_run": dry,
                                })
                            self.assertIn("$.mask", str(cm.exception))
                            self.assertIn("$.state_ops[0].mask", str(cm.exception))
                            self.assertEqual(sent, [])
                            after = sorted(ns_handles.glob("*.json")) if ns_handles.is_dir() else []
                            self.assertEqual(after, before)

                    with self.subTest(recipe="latent_remove", case="typed_mask", dry=dry):
                        ns.jobs = []
                        sent.clear()
                        ok = native_box.call("tool_call", {
                            "recipe": "latent_remove",
                            "args": {"source": "gen_01", "prompt": "empty table", "mask": valid_mask},
                            "dry_run": dry,
                        })
                        self.assertNotIn("error", ok, ok)
                        self.assertEqual(len(sent), 1)
                        self.assertEqual(sent[0][0], "branch")
                        self.assertEqual(sent[0][1]["state_ops"][0]["mask"], valid_mask)


if __name__ == "__main__":
    unittest.main()
