# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Settings and server state files: FREEDIRECTOR_* variables, the locations under FREEDIRECTOR_HOME, and the
state files `freedirector up`, `freedirector status` and `freedirector down` read (no GPU needed).

    python -m unittest tests.runtime.test_servers
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from freedirector.runtime import servers
from freedirector.runtime.env import EnvVar, _path


class Settings(unittest.TestCase):
    def test_value_source_and_secret(self):
        v = EnvVar(25, int)
        with mock.patch.dict(os.environ, {"FREEDIRECTOR_SPLIT_T": "30"}):
            v._init("FREEDIRECTOR_SPLIT_T")
        self.assertEqual((v.value, v.source), (30, "FREEDIRECTOR_SPLIT_T"))
        v = EnvVar(_path("~/freedirector"), _path)
        with mock.patch.dict(os.environ, {"FREEDIRECTOR_HOME_T": ""}):
            v._init("FREEDIRECTOR_HOME_T")
        self.assertEqual((v.value, v.source), (_path("~/freedirector"), "default"))
        with mock.patch.dict(os.environ, {"FREEDIRECTOR_SPLIT_T": "half"}), self.assertRaises(ValueError):
            EnvVar(25, int)._init("FREEDIRECTOR_SPLIT_T")
        key = EnvVar(None, str, secret=True)
        self.assertIsNone(key.shown())
        with mock.patch.dict(os.environ, {"FREEDIRECTOR_API_KEY_T": "dummy"}):
            key._init("FREEDIRECTOR_API_KEY_T")
        self.assertEqual(key.shown(), "(set)")

    def test_locations_follow_home(self):
        code = "from freedirector.runtime import paths; print(paths.RUNS, paths.VDN, paths.CKPT_8STEP, paths.LOGS)"
        env = {k: v for k, v in os.environ.items() if not k.startswith("FREEDIRECTOR_")}
        out = subprocess.run([sys.executable, "-c", code], env=dict(env, FREEDIRECTOR_HOME="/x/freedirector"), check=True,
                             capture_output=True, text=True).stdout.split()
        self.assertEqual(out, ["/x/freedirector/runs", "/x/freedirector/models/vdn-minimax-h3",
                               "/x/freedirector/models/vdn-minimax-h3/ckpts/stage-dmd-step-250", "/x/freedirector/logs"])
        out = subprocess.run([sys.executable, "-c", code], env=dict(env, FREEDIRECTOR_HOME="/x/work", FREEDIRECTOR_VDN="/x/vdn"),
                             check=True, capture_output=True, text=True).stdout.split()
        self.assertEqual(out[:3], ["/x/work/runs", "/x/vdn", "/x/vdn/ckpts/stage-dmd-step-250"])


class States(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.patch = mock.patch.object(servers, "SERVERS", self.dir)
        self.patch.start()
        self.handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    def tearDown(self):
        for s, h in self.handlers.items():
            signal.signal(s, h)
        self.patch.stop()
        shutil.rmtree(self.dir)

    def test_lifecycle(self):
        st = servers.State("worker", "T", queue="q")
        path = servers.state_path("worker", "T")
        data = servers.read_json(path)
        self.assertEqual((data["state"], data["pid"], data["queue"]), ("loading", os.getpid(), "q"))
        st.set(state="ready")
        [row] = servers.servers()
        self.assertEqual((row["state"], row["file"]), ("ready", path))
        self.assertFalse(st.stop_requested())
        open(path[:-5] + ".stop", "w").close()
        self.assertTrue(st.stop_requested())
        st.close()
        self.assertEqual(os.listdir(self.dir), [])
        st.set(state="busy")                                  # after close: no file again
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_second_live_server_is_refused(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "freedirector.worker"])
        try:
            time.sleep(0.5)
            servers.write_json(servers.state_path("worker", "T"),
                               {"role": "worker", "name": "T", "pid": proc.pid, "host": socket.gethostname()})
            with self.assertRaises(RuntimeError):
                servers.State("worker", "T")
            self.assertEqual([s["alive"] for s in servers.servers()], [True])
        finally:
            proc.kill()
            proc.wait()
        self.assertEqual([s["alive"] for s in servers.servers()], [False])
        servers.State("worker", "T").close()                  # its file was stale

    def test_other_hosts_by_heartbeat(self):
        now = time.time()
        self.assertTrue(servers.alive({"host": "elsewhere", "pid": 1, "beat": now - 30}, now))
        self.assertFalse(servers.alive({"host": "elsewhere", "pid": 1, "beat": now - servers.STALE - 1}, now))

    def test_written_whole(self):
        path = os.path.join(self.dir, "a", "b.json")
        servers.write_json(path, {"x": 1})
        with open(path) as f:
            self.assertEqual(json.load(f), {"x": 1})
        self.assertEqual(os.listdir(os.path.dirname(path)), ["b.json"])


if __name__ == "__main__":
    unittest.main()
