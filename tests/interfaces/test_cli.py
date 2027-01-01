# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The command line, the MCP server, freedirector launch and freedirector serve, on an empty FREEDIRECTOR_HOME (no GPU, model or
server needed; freedirector serve's routes only where FastAPI and uvicorn are installed).

    python -m unittest tests.interfaces.test_cli
"""
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import types
import unittest
from unittest import mock

from freedirector import cli
from freedirector.clients import launch
from freedirector.harness import ToolError


def clean_env(home, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FREEDIRECTOR_")}
    return dict(env, FREEDIRECTOR_HOME=home, **extra)


class Arguments(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(cli.read_args(['{"job": "a", "steps": [1, 2]}']), {"job": "a", "steps": [1, 2]})
        self.assertEqual(cli.read_args(["steps=[1, 2]", "query=dog", "all=true", "dilate=2", "note=a=b"]),
                         {"steps": [1, 2], "query": "dog", "all": True, "dilate": 2, "note": "a=b"})
        self.assertEqual(cli.read_args(["-"], io.StringIO('{"video": "v"}')), {"video": "v"})
        self.assertEqual(cli.read_args([]), {})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "args.json")
            with open(path, "w") as f:
                json.dump({"mask": {"box": [0, 0, 0.5, 1]}}, f)
            self.assertEqual(cli.read_args(["@" + path]), {"mask": {"box": [0, 0, 0.5, 1]}})
        for bad in (["dog"], ["[1, 2]"], ['{"a": ']):
            with self.assertRaises(ToolError):
                cli.read_args(bad)

    def test_relative_paths_made_absolute(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "m"))
            for name in ("take.mp4", "m/area.pt"):
                open(os.path.join(d, name), "w").close()
            out = cli.absolute_paths({"video": "take.mp4", "mask": {"or": [{"file": "m/area.pt"}, {"file": "gone.pt"}]},
                                      "query": "dog.png", "job": "my_take"}, d)
        self.assertEqual(out["video"], os.path.join(d, "take.mp4"))
        self.assertEqual(out["mask"]["or"], [{"file": os.path.join(d, "m", "area.pt")}, {"file": "gone.pt"}])
        self.assertEqual((out["query"], out["job"]), ("dog.png", "my_take"))

    def test_prompt_paths_always_refer_to_the_callers_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "words.txt"), "w") as f:
                f.write("A copper bird.")
            req = cli.call_request("flowedit", dict(prompt_file="words.txt", source_prompt_file="missing",
                                                   prompt="words.txt"), cwd=folder)
            self.assertEqual(req["arguments"], dict(prompt_file=os.path.join(folder, "words.txt"),
                                                    source_prompt_file=os.path.join(folder, "missing"),
                                                    prompt="words.txt"))

    def test_new_layer_output_stays_with_the_caller_and_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            for out in ("layer.mp4", "runs/layers/tint.mp4", os.path.join(folder, "file.npz")):
                req = cli.call_request("composite", dict(out=out), cwd=folder, trace="program.json")
                self.assertEqual(req["arguments"]["out"], os.path.join(folder, out))
                self.assertEqual(req["trace"], os.path.join(folder, "program.json"))
            self.assertNotIn("out", cli.call_request("composite", {}, cwd=folder)["arguments"])

    def test_a_relative_array_file_is_made_absolute_as_a_pt_is(self):
        """The raw level hands states and masks back as .npy files too (a job's state, file), which a server working
        in another folder must find."""
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "state.npy"), "w").close()
            out = cli.absolute_paths({"spec": {"kind": "repair", "state": {"file": "state.npy"}}}, d)
        self.assertEqual(out["spec"]["state"]["file"], os.path.join(d, "state.npy"))

class Commands(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)

    def run_cli(self, *args, stdin=None, cwd=None, **env):
        return subprocess.run([sys.executable, "-m", "freedirector.cli", *args], capture_output=True, text=True,
                              input=stdin, cwd=cwd, env=clean_env(self.home, **env), timeout=300)

    def test_only_json_on_stdout(self):
        code = ("import os, sys\nfrom freedirector import cli\n"
                "def noisy():\n    print('from python'); os.system('echo from a child'); return {'ok': 1}\n"
                "sys.exit(cli._json_out(noisy))")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(p.stdout), {"ok": 1})
        self.assertIn("from python", p.stderr)
        self.assertIn("from a child", p.stderr)

    def test_errors_and_dry_runs(self):
        self.assertTrue(self.run_cli("--version").stdout.startswith("freedirector "))
        self.assertEqual(self.run_cli("frobnicate").returncode, 2)
        p = self.run_cli("call", "frobnicate")
        self.assertEqual(p.returncode, 1)
        self.assertIn("unknown tool", json.loads(p.stdout)["error"])
        p = self.run_cli("call", "generate", "-", "--dry-run", stdin=json.dumps({"prompt": "a dog runs", "id": "t1"}))
        self.assertEqual({k: json.loads(p.stdout)[k] for k in ("job", "would")}, {"job": "t1", "would": "submit"})
        self.assertIn("status", [t["name"] for t in json.loads(self.run_cli("tools", "--format", "mcp").stdout)])
        p = self.run_cli("selftest")
        self.assertEqual((p.returncode, json.loads(p.stdout)["ok"]), (1, False))

    def test_no_wait_status_wait_and_trace(self):
        work = os.path.join(self.home, "work")
        os.makedirs(work)
        p = self.run_cli("call", "generate", "prompt=a dog runs on the grass", "id=t2", "--no-wait", "--trace", "prog.json",
                    cwd=work)
        out = json.loads(p.stdout)
        self.assertEqual(out["status"], "submitted")
        self.assertIn("no worker serves queue A", out["notes"][0])
        with open(os.path.join(work, "prog.json")) as f:
            self.assertEqual([c["tool"] for c in json.load(f)["program"]], ["generate"])
        rows = json.loads(self.run_cli("call", "status", 'jobs=["t2", "t9"]').stdout)
        self.assertEqual(rows["jobs"], {"t2": {"status": "queued", "queue": "A"}, "t9": {"status": "unknown"}})
        self.assertEqual(rows["waiting"], {"A": 1})
        p = self.run_cli("call", "wait", "job=t2")
        self.assertEqual(p.returncode, 1)
        self.assertIn("which no worker serves", json.loads(p.stdout)["error"])
        p = self.run_cli("call", "generate", "prompt=a dog runs on the grass", "id=t3")
        self.assertIn("not queued: no worker serves queue A", json.loads(p.stdout)["error"])

class Mcp(unittest.TestCase):
    def test_session(self):
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home)
        proc = subprocess.Popen([sys.executable, "-m", "freedirector.cli", "mcp"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=clean_env(home))
        timer = threading.Timer(120, proc.kill)
        timer.start()

        def send(message):
            proc.stdin.write(json.dumps(dict(message, jsonrpc="2.0")) + "\n")
            proc.stdin.flush()

        def ask(mid, method, params=None):
            send({"id": mid, "method": method, "params": params or {}})
            return json.loads(proc.stdout.readline())

        try:
            init = ask(1, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                         "clientInfo": {"name": "test", "version": "0"}})["result"]
            self.assertEqual((init["protocolVersion"], init["serverInfo"]["name"]), ("2025-03-26", "freedirector"))
            self.assertIn("## The order of an edit", init["instructions"])
            self.assertIn("## Types", init["instructions"])            # the types the specs only name
            send({"method": "notifications/initialized"})
            tools = {t["name"]: t for t in ask(2, "tools/list")["result"]["tools"]}
            self.assertIn("dry_run", tools["branch"]["inputSchema"]["properties"])
            self.assertNotIn("title", json.dumps(tools["branch"]["inputSchema"]["properties"]["edits"]))
            self.assertIn("frames", tools)
            self.assertNotIn("recipe", tools)
            res = ask(3, "tools/call", {"name": "generate",
                                        "arguments": {"prompt": "a dog runs", "id": "m1", "dry_run": True}})["result"]
            self.assertFalse(res["isError"])
            self.assertEqual(json.loads(res["content"][0]["text"])["would"], "submit")
            res = ask(4, "tools/call", {"name": "frobnicate", "arguments": {}})["result"]
            self.assertTrue(res["isError"])
            self.assertIn("unknown tool", json.loads(res["content"][0]["text"])["error"])
            self.assertEqual(ask(5, "ping"), {"jsonrpc": "2.0", "id": 5, "result": {}})
            self.assertEqual(ask(6, "resources/list")["error"]["code"], -32601)
        finally:
            timer.cancel()
            proc.stdin.close()
            proc.wait(30)
            proc.stdout.close()

    def test_bare_out_filename_resolves_against_cwd_and_writable_handles_bare_paths(self):
        from freedirector.clients import serve
        from freedirector.clients.mcp import Server
        from freedirector.harness import tools
        prev = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                cwd = os.getcwd()
                expected = os.path.join(cwd, "draft.mp4")

                local_calls = []
                local_out = io.StringIO()
                with mock.patch("freedirector.harness.call",
                                lambda name, args, dry_run=False: local_calls.append((name, args, dry_run)) or {"ok": True}):
                    Server(local_out).call(1, {"name": "composite", "arguments": {"out": "draft.mp4", "dry_run": True}})
                local_reply = json.loads(local_out.getvalue())["result"]
                self.assertFalse(local_reply["isError"])
                self.assertEqual(local_calls, [("composite", {"out": expected}, True)])

                remote_calls = []
                remote_out = io.StringIO()
                with mock.patch.object(serve, "remote",
                                       lambda url, route, req: remote_calls.append((url, route, req)) or {"ok": True}):
                    Server(remote_out, server="http://127.0.0.1:1920").call(
                        2, {"name": "composite", "arguments": {"out": "draft.mp4"}})
                remote_reply = json.loads(remote_out.getvalue())["result"]
                self.assertFalse(remote_reply["isError"])
                self.assertEqual(remote_calls, [(
                    "http://127.0.0.1:1920", "/call",
                    {"tool": "composite", "arguments": {"out": expected}, "dry_run": False},
                )])

                self.assertEqual(tools._writable("draft.mp4"), "draft.mp4")
                nested = os.path.join(cwd, "nested", "draft.mp4")
                self.assertEqual(tools._writable(nested), nested)
                self.assertTrue(os.path.isdir(os.path.join(cwd, "nested")))
            finally:
                os.chdir(prev)


class Launch(unittest.TestCase):
    def test_agent_commands(self):
        with mock.patch.dict(os.environ, {"FREEDIRECTOR_HOME": "/x/freedirector", "FREEDIRECTOR_API_KEY": "dummy", "HF_HOME": "/x/hf"}):
            argv, env = launch.command("claude", "http://h:1920")
            entry = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["freedirector"]
            self.assertEqual(entry["args"], ["-m", "freedirector.cli", "mcp", "--server", "http://h:1920",
                                             "--no-instructions"])               # its system prompt has them
            self.assertIn("## The order of an edit", argv[argv.index("--append-system-prompt") + 1])
            self.assertEqual(entry["env"]["FREEDIRECTOR_HOME"], "/x/freedirector")
            self.assertNotIn("dummy", json.dumps(argv))
            self.assertEqual(env["FREEDIRECTOR_API_KEY"], "dummy")
            argv, _ = launch.command("codex")
        self.assertEqual(argv[1::2][:4], ["-c"] * 4)
        sets = dict(a.split("=", 1) for a in argv[2::2])
        parsed = tomllib.loads("\n".join(f"{k.rsplit('.', 1)[1]} = {v}" for k, v in sets.items()))
        self.assertEqual(parsed["args"], ["-m", "freedirector.cli", "mcp"])
        self.assertEqual((parsed["env"]["HF_HOME"], parsed["tool_timeout_sec"]), ("/x/hf", 3600))
        self.assertNotIn("FREEDIRECTOR_API_KEY", parsed["env"])

    def test_an_mcp_server_without_instructions_leaves_them_out_of_initialize(self):
        from freedirector.clients.mcp import Server
        for given in (True, False):
            out = io.StringIO()
            Server(out, None, given).handle({"id": 1, "method": "initialize", "params": {}})
            self.assertEqual("instructions" in json.loads(out.getvalue())["result"], given)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("uvicorn"),
                     "freedirector serve needs fastapi and uvicorn")
class Serve(unittest.TestCase):
    def test_routes(self):
        import uvicorn

        from freedirector.clients import serve
        from freedirector.runtime.env import ENV
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(serve.app("k"), host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 30)
        self.addCleanup(setattr, server, "should_exit", True)
        deadline = time.time() + 30
        while not server.started and time.time() < deadline:
            time.sleep(0.1)
        url = f"http://127.0.0.1:{port}"
        with mock.patch.object(ENV.API_KEY, "value", None):
            self.assertEqual(serve.remote(url, "/health")["ok"], True)
            self.assertEqual(serve.remote(url, "/health")["confined"], False)
            with self.assertRaisesRegex(ToolError, "HTTP 401"):
                serve.remote(url, "/tools")
        with mock.patch.object(ENV.API_KEY, "value", "k"):
            self.assertIn("status", [t["name"] for t in serve.remote(url, "/tools")])
            out = serve.remote(url, "/call", {"tool": "generate", "dry_run": True,
                                              "arguments": {"prompt": "a dog runs", "id": "s1"}})
            self.assertEqual(out["would"], "submit")
            with self.assertRaisesRegex(ToolError, "HTTP 400: ToolError: unknown tool"):
                serve.remote(url, "/call", {"tool": "frobnicate"})
            with self.assertRaisesRegex(ToolError, "HTTP 400: missing field 'tool'"):
                serve.remote(url, "/call", {})
            from freedirector import agent
            pairs = [dict(earlier="poster", later="trim", cells=3, groups=1, spans=[[0, 1]])]
            partial = {"draft": "unfinished.mp4"}
            with mock.patch.object(serve, "run", side_effect=ToolError("overlap", conflicts=pairs, partial=partial)), \
                    mock.patch.object(ENV.HARNESS_SERVER, "value", url):
                reply = agent.call_tool_cli("edit_region", {}, None, True, os.getcwd())
                self.assertIn("HTTP 400: ToolError: overlap", reply["error"])
                self.assertEqual(reply["conflicts"], pairs)
                self.assertEqual(reply["partial"], partial)
                failed = subprocess.run([sys.executable, "-m", "freedirector.cli", "call", "status", "--server", url],
                                        capture_output=True, text=True, timeout=60,
                                        env=dict(os.environ, FREEDIRECTOR_API_KEY="k"))
                self.assertEqual(failed.returncode, 1)
                self.assertEqual(json.loads(failed.stdout)["conflicts"], pairs)
                self.assertEqual(json.loads(failed.stdout)["partial"], partial)
        p = subprocess.run([sys.executable, "-m", "freedirector.cli", "call", "status", "--server", url], capture_output=True,
                           text=True, env=dict(os.environ, FREEDIRECTOR_API_KEY="k"), timeout=60)
        self.assertEqual(sorted(json.loads(p.stdout)), ["jobs", "servers", "waiting"])

    def test_the_models_load_before_serving_unless_lazy(self):
        from freedirector.clients import serve
        for argv, loads in (([], 1), (["--lazy"], 0)):
            with mock.patch.object(serve, "load") as load, mock.patch("uvicorn.run"):
                self.assertEqual(serve.main(argv), 0)
            self.assertEqual(load.call_count, loads)

    def test_a_confined_server_works_from_the_home(self):
        """Where its rule reads a relative path from, so one opens what was checked."""
        from freedirector.runtime import paths
        from freedirector.clients import serve
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home)
        self.addCleanup(os.chdir, os.getcwd())
        seen = []
        with mock.patch.object(paths, "HOME", home), mock.patch.object(serve, "load"), \
                mock.patch("uvicorn.run", lambda *a, **k: seen.append(os.getcwd())):
            self.assertEqual(serve.main(["--confine"]), 0)
        self.assertEqual(seen, [os.path.realpath(home)])


def gpu_free():
    """Whether another thread could take the harness's GPU lock now."""
    from freedirector.harness import tools
    got = []

    def probe():
        got.append(tools.GPU.acquire(blocking=False))
        if got[0]:
            tools.GPU.release()
    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return got[0]


class ServeLock(unittest.TestCase):
    def test_a_tool_holds_the_harness_gpu_and_wait_only_for_its_checks(self):
        from freedirector.clients import serve
        from freedirector.harness import client, tools
        with mock.patch("freedirector.harness.call", lambda tool, args, dry_run=False: {"gpu_free": gpu_free()}):
            self.assertEqual(serve.run("call", {"tool": "detect", "arguments": {}}), {"gpu_free": False})
        seen, record = {}, {"job": {"id": "b1", "source": "take1", "kinds": {"gone": {"kind": "remove", "entry": 3}}}}
        with mock.patch.object(client, "status", lambda job: "done"), mock.patch.object(client, "queued", lambda job: []), \
                mock.patch.object(client, "wait", lambda job, timeout: seen.setdefault("waiting", gpu_free()) and record), \
                mock.patch.object(client, "record", lambda job: record), \
                mock.patch.object(client, "summary", lambda job, rec: {"job": job}), \
                mock.patch.object(tools, "_kind_checks", lambda job, source, made: seen.setdefault(
                    "checking", gpu_free()) or {"gone": {"met": True}}):
            out = serve.run("call", {"tool": "wait", "arguments": {"job": "b1"}})
        self.assertEqual((out["checks"], seen), ({"gone": {"met": True}}, {"waiting": True, "checking": False}))

    def test_a_layer_chain_leaves_the_gpu_while_a_worker_renders_its_steps(self):
        """A chain's import and repairs wait minutes on the worker, which other sessions' detector calls need not
        wait for; its steps that run here hold the GPU."""
        from freedirector.clients import serve
        from freedirector.harness.composition import chains
        results = {"layer_remove": {"draft": "d.mp4", "unknown_share": 0.1, "behind_seen": 0.4, "masks": "m",
                                    "plate": "p", "unknown_region": {"file": "u.pt"}, "unknown_masks": "u.npz"},
                   "import_video": {"job": "i1"}, "repair": {"job": "r1"}, "composite": {"video": "c.mp4"}}
        seen = []
        with mock.patch.object(chains, "call", lambda name, args: seen.append((name, gpu_free())) or results[name]), \
                mock.patch.object(chains.T, "_canvas", lambda source: (960, 544, 141)):
            out = serve.run("call", {"tool": "remove_by_layers", "arguments": {"source": "c1", "query": "elk",
                                                                               "prompt": "a field of grass"}})
        self.assertEqual(seen, [("layer_remove", False), ("import_video", True), ("repair", True), ("composite", False)])
        self.assertEqual((out["first"], out["take"]), ("d.mp4", "c.mp4"))

    def test_mcp_holds_the_harness_gpu_as_serve_does(self):
        """freedirector mcp's lock was its own, so wait's checks (which take the harness's) could run beside another tool."""
        from freedirector.clients.mcp import Server
        with mock.patch("freedirector.harness.call", lambda name, args, dry_run=False: {"gpu_free": gpu_free()}):
            names = ("detect", "wait", "remove_by_layers", "generate", "clip", "import_video")
            held = [Server(io.StringIO()).run(name, {}, False)["gpu_free"] for name in names]
        self.assertEqual(held, [False, True, True, True, True, True])        # a worker's job holds nothing here

    def test_a_confined_server_refuses_a_path_outside_the_home(self):
        """Sandboxed code reaches the harness server over its port; the server's calls are not in the sandbox, so a
        confined one refuses what would read or write outside the home (the key's file, a file to overwrite): by a
        link planted in the home, by a relative path read from elsewhere, or inside a program it would replay."""
        from freedirector.runtime import paths
        from freedirector.clients import serve
        top = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, top)
        home, elsewhere = os.path.join(top, "home"), os.path.join(top, "elsewhere")
        for folder in (os.path.join(home, "runs"), elsewhere):
            os.makedirs(folder)
        with open(os.path.join(elsewhere, "secret.txt"), "w") as fh:
            fh.write("key")
        os.symlink(os.path.join(elsewhere, "secret.txt"), os.path.join(home, "runs", "leak.txt"))
        os.symlink(elsewhere, os.path.join(home, "agents"))
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(home)
        calls = []
        with mock.patch.object(paths, "HOME", home), \
                mock.patch("freedirector.harness.call", lambda tool, args, dry_run=False: calls.append(tool) or {"ok": 1}):
            for args in ({"video": "/etc/passwd"}, {"out": "../../x.mp4"}, {"path": "~/.config/private/settings"},
                         {"prompt_file": "runs/leak.txt"}, {"prompt_file": os.path.join(home, "runs", "leak.txt")}):
                with self.subTest(args=args), self.assertRaisesRegex(ToolError, "confined to"):
                    serve.run("call", {"tool": "frames", "arguments": args}, confine=True)
            with self.assertRaisesRegex(ToolError, "confined to"):
                serve.run("call", {"tool": "frames", "arguments": {}, "trace": "agents/s1/program.json"}, confine=True)
            with self.assertRaisesRegex(ToolError, "replays no program"):
                serve.run("replay", {"program": os.path.join(home, "runs", "p.json")}, confine=True)
            ok = {"tool": "detect", "arguments": {"video": "take1", "query": "a man w/ a hat", "times": [1.0]}}
            self.assertEqual(serve.run("call", ok, confine=True), {"ok": 1})
            os.chdir(elsewhere)
            with self.assertRaisesRegex(ToolError, "confined to"):
                serve.run("call", {"tool": "repair", "arguments": {"prompt_file": "secret.txt"}}, confine=True)
            self.assertEqual(serve.run("call", {"tool": "frames", "arguments": {"video": "/etc/passwd"}}), {"ok": 1})
        self.assertEqual(calls, ["detect", "frames"])

    def test_the_models_load_under_the_lock_and_without_a_gpu_on_first_use(self):
        from freedirector.clients import serve
        from freedirector.harness import tools
        loaded, said, sam3 = [], [], mock.Mock()

        def perception():
            loaded.append(gpu_free())
            return types.SimpleNamespace(sam3=sam3)

        def no_gpu():
            raise ToolError("this process sees no GPU")
        for made in (perception, no_gpu):
            out = io.StringIO()
            with mock.patch.object(tools, "_perception", made), mock.patch("sys.stdout", out):
                serve.load()
            said.append(out.getvalue().split(" in ")[0].strip())
        self.assertEqual((loaded, said, sam3.load.call_count), (
            [False], ["detector and segmenter loaded", "the models load on first use: this process sees no GPU"], 1))


if __name__ == "__main__":
    unittest.main()
