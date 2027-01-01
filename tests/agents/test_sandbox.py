# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The sandbox an agent's code runs in (freedirector.edit.sandbox and landlock): the code's namespace (the API of its level,
plain imports only), its variables kept from one run to the next, its output and its error, the session's rules and
the images it showed, its calls traced into the session's program, the models it loaded kept, its calls on a
resident server; the runner's environment free of secrets; and on Linux, Landlock keeping a process from files it was
not left and from TCP but to the ports it was left, end to end through the runner's Sandbox.

    python -m unittest tests.agents.test_sandbox
"""
import contextlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

import numpy as np

from freedirector.runtime import paths
from freedirector.codecs import viz
from freedirector.edit import landlock, sandbox
from freedirector.edit.operations import see
from freedirector.runtime.env import ENV
from freedirector.harness import tools


class Runs(unittest.TestCase):
    def test_variables_stay_imports_are_few_and_an_error_names_its_line(self):
        ns = sandbox.namespace("actions")
        self.assertIsNone(sandbox.run("x = 21", ns, {})["error"])
        out = sandbox.run("import math\nprint(x * 2, math.floor(2.5))", ns, {})
        self.assertEqual((out["stdout"], out["error"]), ("42 2\n", None))
        self.assertEqual(sandbox.run("import os", ns, {})["error"],
                         "line 1: import os\nImportError: import os: your code has the editing API and imports only "
                         "math, statistics, json, re, collections, itertools, functools, numpy")
        self.assertEqual(sandbox.run("y = 1\nfind_it()", ns, {})["error"],
                         "line 2: find_it()\nNameError: name 'find_it' is not defined")
        self.assertEqual(("batch" in ns, "batch" in sandbox.namespace("edits"), "tool" in sandbox.namespace("harness")),
                         (False, True, True))
        long = sandbox.run("print('a' * 50000)", ns, {})["stdout"]
        self.assertEqual((len(long) < 21000, "\n...\n" in long), (True, True))

    def test_a_run_keeps_its_sessions_rules_and_gives_back_its_images_and_renders(self):
        ns = sandbox.namespace("edits")
        with mock.patch.object(see, "call", lambda name, args=None, dry_run=False: {"sheet": "s.png"}):
            out = sandbox.run('show("take1", [1.0])', ns, {"renders": ["r1"]})
        self.assertEqual((out["images"], out["renders"], out["error"]), (["s.png"], ["r1"], None))
        out = sandbox.run('t = Take("take1", "a cup", (Shot(1, 0.0, 2.0),), 2.0, 960, 544)\n'
                          'remove(t, "cup", at=[0.5, 0.5, 1.0])', ns, {"needs_plan": True})
        self.assertEqual(out["error"].splitlines()[-1], "EditError: write your plan first (the plan tool): the steps "
                                                        "you will take, each with what it must show, then render")

    def test_the_codes_calls_go_into_the_sessions_program(self):
        with tempfile.TemporaryDirectory() as tmp:
            program = os.path.join(tmp, "program.json")
            out = sandbox.run('print(len(tool("guide", {})["topics"]) > 3)', sandbox.namespace("harness"), {}, program)
            with open(program) as fh:
                calls = json.load(fh)["program"]
        self.assertEqual((out["stdout"], [(c["tool"], c["arguments"]) for c in calls]), ("True\n", [("guide", {})]))

    def test_a_run_keeps_the_models_it_loaded(self):
        with mock.patch.dict(tools._PERCEPTION, {"detector": "loaded"}):
            sandbox.run("x = 1", sandbox.namespace("edits"), {})
            self.assertEqual(tools._PERCEPTION.get("detector"), "loaded")

    def test_with_a_resident_server_the_codes_calls_go_there_and_only_its_port_is_open(self):
        sent, url = [], "http://127.0.0.1:1920"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ENV.HARNESS_SERVER, "value", url), \
                mock.patch("freedirector.clients.serve.remote", lambda server, route, request=None: sent.append(
                    (server, route, request)) or {"topics": ["a", "b", "c", "d"]}):
            program = os.path.join(tmp, "program.json")
            out = sandbox.run('print(len(tool("guide", {})["topics"]))', sandbox.namespace("harness"), {}, program)
            written = os.path.exists(program)
            ports = sandbox.allowed_ports()
        self.assertEqual((out["stdout"], written, ports), ("4\n", False, [1920]))
        self.assertEqual(sent, [(url, "/call", {"tool": "guide", "arguments": {}, "dry_run": False, "trace": program})])
        self.assertEqual(out["calls"], [{"tool": "guide", "arguments": {}, "dry_run": False}])
        with mock.patch.object(ENV.HARNESS_SERVER, "value", None):
            self.assertEqual(sandbox.allowed_ports(), [])

    def test_a_model_folder_linked_from_elsewhere_is_left_to_read(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as elsewhere:
            sam3 = os.path.join(home, "models", "sam3")
            os.makedirs(os.path.dirname(sam3))
            os.symlink(elsewhere, sam3)
            with mock.patch.object(paths, "HOME", home), mock.patch.object(paths, "SAM3", sam3):
                read, _, _ = sandbox.allowed_paths(home)
        self.assertIn(os.path.realpath(elsewhere), read)

    def test_with_a_resident_server_the_code_writes_no_runs(self):
        """The server writes the runs then: code writing them could queue a job to the workers past its checks."""
        with tempfile.TemporaryDirectory() as home:
            runs = os.path.join(home, "runs")
            with mock.patch.object(paths, "RUNS", runs):
                with mock.patch.object(ENV.HARNESS_SERVER, "value", "http://127.0.0.1:1920"):
                    _, served, _ = sandbox.allowed_paths(os.path.join(home, "agents", "s1"))
                with mock.patch.object(ENV.HARNESS_SERVER, "value", None):
                    _, here, _ = sandbox.allowed_paths(os.path.join(home, "agents", "s1"))
        self.assertEqual((runs in served, runs in here), (False, True))

    @unittest.skipUnless(landlock.abi() >= landlock.MIN_ABI, "Landlock ABI >= 4 requires Linux 6.7+")
    def test_a_module_the_code_wrote_in_its_folder_never_runs_in_place_of_ours(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "freedirector"))
            with open(os.path.join(tmp, "freedirector", "__init__.py"), "w") as fh:
                fh.write("raise RuntimeError('the folder shadowed freedirector')\n")
            box = sandbox.Sandbox(tmp, os.path.join(tmp, ".scratch"))
            try:
                out = box.run("print(1)", {}, 300)
            finally:
                box.close()
        self.assertEqual((out["stdout"], out["error"]), ("1\n", None))

    @unittest.skipUnless(landlock.abi() >= landlock.MIN_ABI, "Landlock ABI >= 4 requires Linux 6.7+")
    def test_a_value_json_cannot_hold_leaves_the_sandbox_and_the_codes_variables_as_they_are(self):

        with tempfile.TemporaryDirectory() as tmp:
            box = sandbox.Sandbox(tmp, os.path.join(tmp, ".scratch"))
            try:
                first = box.run('kept = 1\nw = Reworded("a mug", "a cup", "a mug")\ntool("guide", {"topic": w})', {},
                                300)
                second = box.run('from numpy import *\ntool("guide", {"topic": take, "n": float32(2)})', {}, 300)
                third = box.run("print(kept, w.prompt)", {}, 300)
            finally:
                box.close()
        self.assertTrue(first["error"].endswith("guide: $.topic: expected string, got Reworded. Its form: "
                                                "guide(topic=...)"), first["error"])
        self.assertEqual(first["calls"][0]["arguments"], {"topic": {"Reworded": {
            "edit": "a mug", "source": "a cup", "prompt": "a mug", "pairs": [], "refused": [], "names": [],
            "decided": False, "video": None}}})
        self.assertNotIn("notes", first)
        self.assertEqual(second["calls"][0]["arguments"], {"topic": None, "n": 2.0})
        self.assertRegex(second["notes"][0], r"^calls\[0\]\.arguments\.topic is left out of the answer: a \w+, which "
                                             r"JSON cannot hold \(<function take at ")
        self.assertEqual((third["stdout"], third["error"]), ("1 a mug\n", None))

    @unittest.skipUnless(landlock.abi() >= landlock.MIN_ABI, "Landlock ABI >= 4 requires Linux 6.7+")
    def test_a_value_inside_itself_or_failing_its_repr_is_left_out_and_the_variables_kept(self):

        code = textwrap.dedent("""\
            import numpy
            kept = 1
            d = {"n": 1}
            d["self"] = d
            class Quirk:
                def __repr__(self):
                    raise RuntimeError("no repr")
            tool("guide", {"topic": d, "odd": Quirk(), "cells": numpy.array([print], dtype=object)})""")
        with tempfile.TemporaryDirectory() as tmp:
            box = sandbox.Sandbox(tmp, os.path.join(tmp, ".scratch"))
            try:
                first = box.run(code, {}, 300)
                second = box.run("print(kept)", {}, 300)
            finally:
                box.close()
        self.assertEqual(first["calls"][0]["arguments"], {"topic": {"n": 1, "self": None}, "odd": None,
                                                          "cells": [None]})
        self.assertEqual(first["notes"], [
            "calls[0].arguments.topic.self is left out of the answer: a dict, which holds itself ({'n': 1, 'self': "
            "{...}})",
            "calls[0].arguments.odd is left out of the answer: a Quirk, which JSON cannot hold (its repr failed: "
            "RuntimeError)",
            "calls[0].arguments.cells[0] is left out of the answer: a builtin_function_or_method, which JSON cannot "
            "hold (<built-in function print>)"])
        self.assertEqual((second["stdout"], second["error"]), ("1\n", None))

    @unittest.skipUnless(landlock.abi() >= landlock.MIN_ABI, "Landlock ABI >= 4 requires Linux 6.7+")
    def test_code_past_its_time_is_stopped_where_it_is_and_the_variables_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            box = sandbox.Sandbox(tmp, os.path.join(tmp, ".scratch"))
            try:
                box.run("kept = 1", {}, 300)
                late = box.run("n = 0\nwhile True:\n    n += 1", {}, 1)
                after = box.run("print(kept, n > 0)", {}, 300)
            finally:
                box.close()
        self.assertEqual((after["stdout"], after["error"]), ("1 True\n", None))
        self.assertRegex(late["error"], r"^line [23]: (while True:|n \+= 1)\n" + re.escape(sandbox.STOPPED) + "$")

    @unittest.skipUnless(landlock.abi() >= landlock.MIN_ABI, "Landlock ABI >= 4 requires Linux 6.7+")
    def test_code_that_does_not_stop_ends_the_sandbox_and_the_error_says_so(self):
        stuck = "while True:\n    try:\n        while True:\n            pass\n    except KeyboardInterrupt:\n        pass"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(sandbox, "STOP_S", 1):
            box = sandbox.Sandbox(tmp, os.path.join(tmp, ".scratch"))
            try:
                box.run("kept = 1", {}, 300)
                ended = box.run(stuck, {}, 1)
                gone = box.run("print(kept)", {}, 300)
            finally:
                box.close()
        self.assertEqual(ended["error"], "your code ran past 1 s and did not stop; its variables are gone: open the "
                                         "take again")
        self.assertTrue(ended.get("transport_error"))
        self.assertTrue(gone["error"].endswith("NameError: name 'kept' is not defined"), gone["error"])

    def test_serve_refuses_without_running_code_when_landlock_abi_is_below_min(self):
        payload = (json.dumps({"code": "1 / 0", "rules": {}}) + "\n"
                   + json.dumps({"code": "2 / 0", "rules": {}}) + "\n")
        for abi in (0, 3):
            with self.subTest(abi=abi), tempfile.TemporaryDirectory() as tmp:
                r_fd, w_fd = os.pipe()
                sys.stdout.flush()
                saved_stdout_fd = os.dup(1)
                err_buf = io.StringIO()
                try:
                    os.dup2(w_fd, 1)
                    os.close(w_fd)
                    w_fd = -1
                    with mock.patch.object(landlock, "restrict", return_value=abi), \
                            mock.patch.object(sandbox, "run",
                                              side_effect=AssertionError("sandbox.run must not be called")) as run_mock, \
                            mock.patch.object(sys, "stdin", io.StringIO(payload)), \
                            contextlib.redirect_stderr(err_buf):
                        sandbox.serve(tmp)
                finally:
                    os.dup2(saved_stdout_fd, 1)
                    os.close(saved_stdout_fd)
                    if w_fd >= 0:
                        os.close(w_fd)
                with os.fdopen(r_fd, "r") as reader:
                    lines = reader.read().splitlines()
                run_mock.assert_not_called()
                self.assertEqual(len(lines), 1)
                reply = json.loads(lines[0])
                self.assertEqual(reply["landlock"], abi)
                self.assertIn("Landlock", reply["error"])
                self.assertEqual(reply["error"], sandbox.NO_LANDLOCK)
                self.assertEqual((reply["stdout"], reply["images"], reply["renders"], reply["made"],
                                  reply["calls"], reply["waiting"]), ("", [], [], [], [], []))

    def test_sandbox_run_marks_transport_error_when_child_produces_no_reply(self):
        with tempfile.TemporaryDirectory() as tmp:
            box = sandbox.Sandbox(tmp, os.path.join(tmp, ".scratch"))
            fake_proc = mock.Mock()
            fake_proc.poll.return_value = None
            fake_proc.stdin = io.StringIO()
            fake_proc.stdout = io.StringIO("")
            box.proc = fake_proc
            box.log = io.StringIO()
            with mock.patch.object(box, "answers", return_value=True):
                out = box.run("print(1)", {"renders": ["r1"]}, 5)
        self.assertTrue(out.get("transport_error"))
        self.assertIsNone(out["landlock"])
        self.assertEqual(out["renders"], ["r1"])
        self.assertIn("stopped the sandbox", out["error"])

    def test_the_sandboxs_environment_holds_no_secret(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-x",
                                                                                "HF_TOKEN": "hf-x",
                                                                                "FREEDIRECTOR_API_KEY": "fd-x",
                                                                                "LANG": "C"}):
            env = sandbox.Sandbox(tmp, os.path.join(tmp, ".scratch")).environment()
        self.assertEqual(({"OPENROUTER_API_KEY", "HF_TOKEN", "FREEDIRECTOR_API_KEY"} & set(env),
                          env["LANG"], env["HOME"], env["HF_HUB_OFFLINE"]),
                         (set(), "C", os.path.abspath(tmp), "1"))

    def test_the_sandboxs_environment_strips_drop_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            hf_dir = os.path.join(tmp, "hf_cache")
            os.makedirs(hf_dir)
            with mock.patch.dict(os.environ, {
                "MY_OPAQUE_CRED": "secret",
                "RANDOM_VAR": "x",
                "MY_CUSTOM_AUTH": "opaque-cred",
                "LANG": "C",
                "CUDA_VISIBLE_DEVICES": "0",
                "FREEDIRECTOR_HOME": os.path.join(tmp, "fd_home"),
                "FREEDIRECTOR_MODEL": "vdn",
                "HF_HOME": hf_dir,
            }):
                base = sandbox.Sandbox(tmp, os.path.join(tmp, ".scratch")).environment()
                stripped = sandbox.Sandbox(
                    tmp, os.path.join(tmp, ".scratch"),
                    drop_env=("FREEDIRECTOR_HOME", "HF_HOME", "FREEDIRECTOR_MODEL", "LANG"),
                ).environment()
        for forbidden in ("MY_OPAQUE_CRED", "RANDOM_VAR", "MY_CUSTOM_AUTH"):
            self.assertNotIn(forbidden, base)
            self.assertNotIn(forbidden, stripped)
        self.assertEqual(base["LANG"], "C")
        self.assertEqual(base["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(base["FREEDIRECTOR_HOME"], os.path.abspath(os.path.join(tmp, "fd_home")))
        self.assertEqual(base["FREEDIRECTOR_MODEL"], "vdn")
        self.assertEqual(base["HF_HOME"], os.path.abspath(hf_dir))
        for dropped in ("FREEDIRECTOR_HOME", "HF_HOME", "FREEDIRECTOR_MODEL", "LANG"):
            self.assertNotIn(dropped, stripped)
        self.assertEqual(stripped["CUDA_VISIBLE_DEVICES"], "0")

    def test_the_sandboxs_environment_preserves_resolved_freedirector_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            user_home = os.path.join(tmp, "user_home")
            folder = os.path.join(tmp, "session")
            scratch = os.path.join(folder, ".scratch")
            with mock.patch.dict(os.environ, {"HOME": user_home}):
                os.environ.pop("FREEDIRECTOR_HOME", None)
                env_unset = sandbox.Sandbox(folder, scratch).environment()
            self.assertEqual(env_unset["HOME"], os.path.abspath(folder))
            self.assertEqual(env_unset["FREEDIRECTOR_HOME"], os.path.abspath(os.path.join(user_home, "freedirector")))
            with mock.patch.dict(os.environ, {"HOME": user_home, "FREEDIRECTOR_HOME": "rel/fd_home",
                                              "FREEDIRECTOR_LOGS": "rel/fd_logs"}):
                expected_home = os.path.abspath("rel/fd_home")
                expected_logs = os.path.abspath("rel/fd_logs")
                env_rel = sandbox.Sandbox(folder, scratch).environment()
            self.assertEqual(env_rel["HOME"], os.path.abspath(folder))
            self.assertEqual(env_rel["FREEDIRECTOR_HOME"], expected_home)
            self.assertEqual(env_rel["FREEDIRECTOR_LOGS"], expected_logs)
            self.assertTrue(os.path.isabs(env_rel["FREEDIRECTOR_HOME"]))

    def test_the_sandboxs_environment_and_allowed_paths_preserve_default_model_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            user_home = os.path.join(tmp, "user_home")
            hf_cache = os.path.join(user_home, ".cache", "huggingface")
            torch_cache = os.path.join(user_home, ".cache", "torch")
            os.makedirs(hf_cache)
            os.makedirs(torch_cache)
            folder = os.path.join(tmp, "session")
            scratch = os.path.join(folder, ".scratch")
            with mock.patch.dict(os.environ, {"HOME": user_home}):
                for key in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME"):
                    os.environ.pop(key, None)
                env = sandbox.Sandbox(folder, scratch).environment()
                read_parent, _, _ = sandbox.allowed_paths(folder)
            caches = os.path.join(scratch, "caches")
            self.assertEqual(env["HOME"], os.path.abspath(folder))
            self.assertEqual(env["XDG_CACHE_HOME"], caches)
            self.assertEqual(env["HF_HOME"], os.path.abspath(hf_cache))
            self.assertEqual(env["TORCH_HOME"], os.path.abspath(torch_cache))
            self.assertIn(os.path.realpath(hf_cache), read_parent)
            self.assertIn(os.path.realpath(torch_cache), read_parent)
            with mock.patch.dict(os.environ, env, clear=True):
                read_child, _, _ = sandbox.allowed_paths(folder)
            self.assertIn(os.path.realpath(hf_cache), read_child)
            self.assertIn(os.path.realpath(torch_cache), read_child)

    def test_path_env_respects_custom_environ_home_and_ambient_defaults(self):
        from freedirector.runtime import env as runtime_env
        with tempfile.TemporaryDirectory() as tmp:
            custom_home = os.path.join(tmp, "custom_home")
            out = runtime_env.path_env({
                "HOME": custom_home,
                "FREEDIRECTOR_HOME": "~/my_fd",
                "FREEDIRECTOR_LOGS": "~/my_logs",
            })
            self.assertEqual(out["FREEDIRECTOR_HOME"], os.path.abspath(os.path.join(custom_home, "my_fd")))
            self.assertEqual(out["FREEDIRECTOR_LOGS"], os.path.abspath(os.path.join(custom_home, "my_logs")))

            out_default = runtime_env.path_env({"HOME": custom_home})
            self.assertEqual(out_default["FREEDIRECTOR_HOME"],
                             os.path.abspath(os.path.join(custom_home, "freedirector")))

            with mock.patch.dict(os.environ, {"HOME": custom_home}):
                os.environ.pop("FREEDIRECTOR_HOME", None)
                out_changed = runtime_env.path_env()
            self.assertEqual(out_changed["FREEDIRECTOR_HOME"],
                             os.path.abspath(os.path.join(custom_home, "freedirector")))

            patched = os.path.join(tmp, "patched_home")
            home_patch = {} if runtime_env._IMPORT_HOME is None else {"HOME": runtime_env._IMPORT_HOME}
            with mock.patch.dict(os.environ, home_patch), mock.patch.object(runtime_env.ENV.HOME, "value", patched):
                if runtime_env._IMPORT_HOME is None:
                    os.environ.pop("HOME", None)
                os.environ.pop("FREEDIRECTOR_HOME", None)
                out_unchanged = runtime_env.path_env()
            self.assertEqual(out_unchanged["FREEDIRECTOR_HOME"], patched)


@unittest.skipUnless(landlock.abi() >= landlock.MIN_ABI, "Landlock ABI >= 4 requires Linux 6.7+")
class Landlock(unittest.TestCase):
    def test_a_restricted_process_reads_only_what_it_was_left_and_connects_nowhere(self):
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as other:
            mine, theirs = os.path.join(left, "notes.txt"), os.path.join(other, "key")
            for path, text in ((mine, "mine"), (theirs, "sk-secret")):
                with open(path, "w") as fh:
                    fh.write(text)
            code = textwrap.dedent(f"""
                import socket
                from freedirector.edit import landlock
                print(landlock.restrict(write=[{left!r}]))
                print(open({mine!r}).read())
                try:
                    print(open({theirs!r}).read())
                except PermissionError:
                    print("refused")
                try:
                    socket.create_connection(("127.0.0.1", {server.getsockname()[1]}), timeout=5)
                    print("connected")
                except PermissionError:
                    print("refused")
            """)
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        abi, read, other_read, connect = out.stdout.split()
        self.assertEqual((int(abi) > 0, read, other_read), (True, "mine", "refused"))
        self.assertEqual(connect, "refused" if int(abi) >= 4 else "connected")

    def test_a_restricted_process_writes_files_but_makes_no_link_where_it_may_write(self):
        """A link the code made in its folder would lead the harness server, which follows it outside the sandbox,
        to any file the code names through it."""
        with tempfile.TemporaryDirectory() as left:
            code = textwrap.dedent(f"""
                import os
                from freedirector.edit import landlock
                landlock.restrict(read=["/usr", "/lib", "/etc"], write=[{left!r}])
                with open(os.path.join({left!r}, "notes.txt"), "w") as fh:
                    fh.write("mine")
                try:
                    os.symlink("/etc/hostname", os.path.join({left!r}, "leak"))
                    print("linked")
                except PermissionError:
                    print("refused")
            """)
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
            wrote = os.path.exists(os.path.join(left, "notes.txt"))
        self.assertEqual((out.stdout.split(), wrote), (["refused"], True))

    def test_a_restricted_process_connects_only_to_the_port_it_was_left(self):
        ports = []
        for _ in range(2):
            server = socket.socket()
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            self.addCleanup(server.close)
            ports.append(server.getsockname()[1])
        code = textwrap.dedent(f"""
            import socket
            from freedirector.edit import landlock
            print(landlock.restrict(ports=[{ports[0]}]))
            for port in {ports}:
                s = socket.socket()
                try:
                    s.connect(("127.0.0.1", port))
                    print("connected")
                except PermissionError:
                    print("refused")
                s.close()
        """)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        abi, left, other = out.stdout.split()
        self.assertEqual((left, other), ("connected", "refused" if int(abi) >= 4 else "connected"))

    def test_the_runners_sandbox_keeps_variables_and_refuses_a_file_outside(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as elsewhere:
            folder = os.path.join(tmp, "agents", "s1")
            os.makedirs(folder)
            key = os.path.join(elsewhere, "openrouter_key")
            with open(key, "w") as fh:
                fh.write("sk-secret")
            box = sandbox.Sandbox(folder, os.path.join(folder, ".scratch"))
            try:
                first = box.run("x = 1\nprint(x)\nopen('notes.md', 'w').write('kept')", {}, 300)
                second = box.run(f"print(x + 1)\nprint(open({key!r}).read())", {}, 300)
            finally:
                box.close()
            with open(os.path.join(folder, "notes.md")) as fh:
                notes = fh.read()
        self.assertEqual((first["stdout"], first["error"], first["landlock"] > 0, notes), ("1\n", None, True, "kept"))
        self.assertEqual((second["stdout"], second["error"].splitlines()[-1].split(":")[0]), ("2\n", "PermissionError"))

    def test_the_codes_frames_come_from_the_homes_runs_and_its_clips_go_in_its_folder_only(self):
        """The pixel level end to end: the code reads a take's frames from the home's runs and writes its clip in its
        folder (the answer names it, for finish); a clip anywhere else is refused, by the API and by Landlock."""
        with tempfile.TemporaryDirectory() as tmp:
            home = os.path.realpath(tmp)
            folder, takes = os.path.join(home, "agents", "s1"), os.path.join(home, "takes")
            take = os.path.join(home, "runs", "jobs", "take1", "video.mp4")
            for d in (folder, takes, os.path.dirname(take)):
                os.makedirs(d)
            viz.write_video(take, np.full((24, 64, 96, 3), 120, np.uint8))
            with mock.patch.dict(os.environ, {"FREEDIRECTOR_HOME": home}):
                box = sandbox.Sandbox(folder, os.path.join(folder, ".scratch"), "pixels")
                try:
                    wrote = box.run("cut = read_frames('take1', [0.5, 1.0])\nprint(cut.shape)\n"
                                    "print(write_video(cut, 'cut'))", {}, 300)
                    refused = box.run("write_video(cut, '../../takes/x')", {}, 300)
                    denied = box.run(f"open({os.path.join(takes, 'x.mp4')!r}, 'wb')", {}, 300)
                finally:
                    box.close()
            clip = os.path.join(folder, "cut.mp4")
            kept = len(viz.read_video(clip))
        self.assertEqual((wrote["stdout"], wrote["error"], wrote["made"], kept),
                         (f"(12, 64, 96, 3)\n{clip}\n", None, [clip], 12))
        self.assertIn("EditError: write_video writes only in your folder", refused["error"])
        self.assertEqual(denied["error"].splitlines()[-1].split(":")[0], "PermissionError")


if __name__ == "__main__":
    unittest.main()
