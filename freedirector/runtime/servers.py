# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The running servers. Each worker and encoder keeps a state file, runs/servers/<role>_<name>.json (what
it serves, its GPUs, loading / ready / busy, a heartbeat every 15 s), and removes it when it exits;
`freedirector up` records what it started in run/up.json. `freedirector status` reads both, `freedirector down` stops the servers, and a
tool that waits for a job first checks that a worker serves the job's queue. Standard library only."""
import json
import os
import signal
import socket
import threading
import time

from freedirector.runtime.env import ENV
from freedirector.runtime.paths import RUN, SERVERS

UP = os.path.join(RUN, "up.json")
BEAT = 15             # seconds between heartbeats
STALE = 120           # a state file whose heartbeat is older belongs to a server that is gone
MODULES = {"worker": "freedirector.worker", "encoder": "freedirector.prompts"}


def write_json(path, data):
    """Write `path` whole: under a name of this process's own first, then moved into place."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def state_path(role, name):
    return os.path.join(SERVERS, f"{role}_{name}.json")


def pid_runs(pid, role=None):
    """Whether process `pid` on this host runs (and, given its role, runs that server's module)."""
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return role is None
    if role is None:
        return True
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = f.read().split(b"\0")
    except OSError:
        return False                                # never signal an unverified server
    return MODULES[role].encode() in argv


def alive(state, now=None):
    """Whether the server of a state file still runs: by its pid on this host, else by its heartbeat."""
    if not state:
        return False
    if state.get("host") == socket.gethostname():
        return pid_runs(state["pid"], state.get("role"))
    return (now or time.time()) - state.get("beat", 0) < STALE


def servers():
    """Every state file's contents with `alive` added, oldest first."""
    out = []
    if os.path.isdir(SERVERS):
        for name in sorted(os.listdir(SERVERS)):
            if name.endswith(".json"):
                s = read_json(os.path.join(SERVERS, name))
                if s:
                    out.append(dict(s, alive=alive(s), file=os.path.join(SERVERS, name)))
    return sorted(out, key=lambda s: s.get("started", 0))


def workers(queue=None):
    """The live workers (of one queue, if given)."""
    return [s for s in servers() if s["role"] == "worker" and s["alive"] and queue in (None, s["name"])]


def encoders():
    return [s for s in servers() if s["role"] == "encoder" and s["alive"]]


def harness_gpu():
    """The --gpu entry of the harness's own models: $FREEDIRECTOR_HARNESS_GPU, else the GPU (its ID) that
    `freedirector up` set aside on this host, else None (the first visible GPU)."""
    if ENV.HARNESS_GPU.value:
        return ENV.HARNESS_GPU.value
    up = read_json(UP)
    if up and up.get("host") == socket.gethostname():
        return up.get("harness_gpu")
    return None


class State:
    """This server's state file, kept current by a heartbeat thread. SIGTERM, SIGINT or a stop file
    next to it (<file>.stop, what `freedirector down` writes for a server on another host) ends the server; the
    file goes when it exits. A second live server of the same role and name is refused (a worker's
    name is its queue, and one worker serves a queue)."""

    def __init__(self, role, name, **fields):
        self.path = state_path(role, name)
        self.stop_path = self.path[:-5] + ".stop"
        other = read_json(self.path)
        if other and other.get("pid") != os.getpid() and alive(other):
            raise RuntimeError(f"{role} {name} already runs (pid {other['pid']} on {other['host']}): stop it "
                               "(freedirector down) or choose another name")
        _remove(self.stop_path)
        self.closed = False
        self.lock = threading.Lock()
        self.data = dict(role=role, name=name, pid=os.getpid(), host=socket.gethostname(), started=time.time(),
                         state="loading", **fields)
        self.set()
        threading.Thread(target=self._beat, daemon=True).start()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, _exit)

    def set(self, **fields):
        with self.lock:
            if self.closed:
                return
            self.data.update(fields, beat=time.time())
            write_json(self.path, self.data)

    def _beat(self):
        while not self.closed:
            time.sleep(BEAT)
            self.set()

    def stop_requested(self):
        return os.path.exists(self.stop_path)

    def close(self):
        with self.lock:
            self.closed = True
            if (read_json(self.path) or {}).get("pid") == os.getpid():
                _remove(self.path)
            _remove(self.stop_path)


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _exit(signum, frame):
    raise SystemExit(128 + signum)
