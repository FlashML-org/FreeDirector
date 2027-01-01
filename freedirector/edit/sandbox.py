# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The sandbox an agent's code runs in: one process per session that keeps the code's variables from one run to the
next, with the editing API in its namespace and a few plain modules to import. Before any code runs, Landlock leaves
it the code tree, Python, the models and the home's takes to read, the session's folder, the home's runs and a
scratch folder to write, the GPUs, and no TCP but to the resident harness server's port (FREEDIRECTOR_HARNESS_SERVER);
the runner gives it an environment with no key or token in it.

The runner (freedirector agent) starts it with Sandbox and sends each piece of code with the session's rules; the answer is
what the code printed, its error, the images it showed, the renders it made, the clips it wrote and the calls it made,
with a note for any value of theirs JSON cannot hold (left out, the process and the code's variables kept). Code past
its time is stopped where it is (SIGINT), the variables kept as they were there; only code that does not stop ends the
process. The process's own output (the libraries') goes to its log, never into the answers.

    python -m freedirector.edit.sandbox <session folder>          (the runner starts it; one JSON request a line)"""
import builtins
import contextlib
import dataclasses
import io
import json
import os
import select
import signal
import subprocess
import sys
import sysconfig
import traceback

import numpy

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the code tree
IMPORTS = ("math", "statistics", "json", "re", "collections", "itertools", "functools", "numpy")
MAX_OUTPUT = 20000
MAX_ITEMS = 4096                    # the most numbers of an array an answer writes
STOP_S = 30                         # how long code past its time may take to stop before the process is ended
SECRET = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
CODE = "<your code>"
STOPPED = "stopped there: your code ran past its time; your variables are kept as they were at that line"
NO_LANDLOCK = ("this machine lacks Landlock ABI >= 4 (Linux 6.7+), so sandboxed --code execution cannot confine "
               "filesystem and TCP access: run --code on Linux 6.7+ with Landlock enabled")
ENV_ALLOW = frozenset({
    "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TERM", "USER", "LOGNAME", "SHELL",
    "VIRTUAL_ENV", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "HF_HOME", "TORCH_HOME", "CUDA_HOME", "ROCM_PATH", "HIP_PATH",
    "LD_LIBRARY_PATH", "LIBRARY_PATH", "PYTHONPATH", "PYTHONUTF8", "PYTHONNOUSERSITE",
})
ENV_PREFIXES = (
    "LC_", "CUDA_", "NVIDIA_", "HIP_", "ROCR_", "HSA_", "NCCL_", "RCCL_",
    "TORCH_", "PYTORCH_", "TRITON_", "HF_", "HUGGINGFACE_", "TRANSFORMERS_",
    "OMP_", "MKL_", "OPENBLAS_", "BLIS_", "NUMEXPR_", "CONDA_", "FREEDIRECTOR_",
)


def secret(name):
    """Whether an environment variable may hold a secret: the sandbox's environment leaves it out."""
    return any(word in name.upper() for word in SECRET)


def _env_allowed(name):
    return name in ENV_ALLOW or name.startswith(ENV_PREFIXES)


def _model_cache_dirs(environ):
    """Resolve HF_HOME and TORCH_HOME, falling back to parent XDG/HOME defaults when those directories exist."""
    parent_home = environ.get("HOME", "")
    parent_xdg = environ.get("XDG_CACHE_HOME") or (os.path.join(parent_home, ".cache") if parent_home else "")
    found = {}
    for key, subdir in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch")):
        val = environ.get(key)
        if val:
            found[key] = os.path.abspath(os.path.expanduser(val))
        elif parent_xdg:
            cand = os.path.join(os.path.expanduser(parent_xdg), subdir)
            if os.path.isdir(cand):
                found[key] = os.path.abspath(cand)
    return found


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in IMPORTS:
        raise ImportError(f"import {name}: your code has the editing API and imports only {', '.join(IMPORTS)}")
    return __import__(name, globals, locals, fromlist, level)


def namespace(level="pixels"):
    """The code's globals: the editing API at `level`, the builtins, and imports of IMPORTS only."""
    from freedirector.edit import api
    allowed = dict(vars(builtins), __import__=_import)
    return {"__builtins__": allowed, "__name__": "__agent__", **api(level)}


def _error(code, last=None):
    """The error of `code`, which just ran: its frames in the code (each line and its source), then the error (or
    `last`)."""
    kind, value, tb = sys.exc_info()
    lines = code.splitlines()
    mine = [f"line {f.lineno}: {lines[f.lineno - 1].strip() if 0 < f.lineno <= len(lines) else ''}"
            for f in traceback.extract_tb(tb) if f.filename == CODE]
    return "\n".join(mine + [last or f"{kind.__name__}: {value}"])


@contextlib.contextmanager
def stoppable():
    """In the sandbox's process, which ignores SIGINT (serve), the runner's SIGINT stops the code while it runs, as a
    KeyboardInterrupt where it is; in any other process nothing changes."""
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
        yield
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def _cut(text):
    return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT // 2] + "\n...\n" + text[-MAX_OUTPUT // 2:]


def run(code, ns, rules, program=None):
    """Run `code` in `ns` under the session's rules, every harness call it makes traced into `program` (by the
    resident server when calls go to one, else here): {"stdout", "error" (for code the runner stopped, the line it
    stopped at, then STOPPED), "images", "renders", "made" (the clips it wrote), "calls", "waiting" (what each call
    left waiting for the code's decision says)}. Models a call loads here stay loaded for the session's next runs."""
    from freedirector.edit.execution import session
    from freedirector.runtime.env import ENV
    from freedirector.harness import program as programs
    out, error = io.StringIO(), None
    here = program and not ENV.HARNESS_SERVER.value
    with session.opened(**rules, program=program) as s, (programs.trace(program) if here else
                                                         contextlib.nullcontext()):
        try:
            compiled = compile(code, CODE, "exec")
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), stoppable():
                exec(compiled, ns)
        except KeyboardInterrupt:
            error = _error(code, STOPPED)
        except Exception:  # noqa: BLE001 (the agent reads its error and goes on)
            error = _error(code)
    return {"stdout": _cut(out.getvalue()), "error": error, "images": list(s.images), "renders": list(s.renders),
            "made": list(s.made), "calls": list(s.calls), "waiting": [str(p) for p in s.waiting]}


def plain(value, where, notes, within=()):
    """`value` as JSON holds it: the API's values (a Grounded, a Reworded, a Run, an operation...) as {their type:
    their fields}, numpy's numbers and small arrays as numbers and lists; any other value left out (None), with a
    note in `notes` naming where it was, and so is a value inside itself (`within`: the ids of the values it is in)."""
    if value is None or isinstance(value, (str, int, float)):
        return value
    if id(value) in within:
        return _left(value, where, notes, "which holds itself")
    inside = (*within, id(value))
    if isinstance(value, dict):
        return {str(k): plain(v, f"{where}.{k}" if where else str(k), notes, inside) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v, f"{where}[{i}]", notes, inside) for i, v in enumerate(value)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {type(value).__name__: {f.name: plain(getattr(value, f.name), f"{where}.{f.name}", notes, inside)
                                       for f in dataclasses.fields(value) if f.repr}}
    if isinstance(value, (numpy.generic, numpy.ndarray)) and numpy.size(value) <= MAX_ITEMS:
        return plain(value.tolist(), where, notes, inside)
    return _left(value, where, notes, "which JSON cannot hold")


def _left(value, where, notes, why):
    """None, for a value the answer leaves out, and a note saying where it was, what it is and why."""
    try:
        shown = f"{value!r:.60}"
    except Exception as e:  # noqa: BLE001 (the code's own class may fail its repr; the answer goes on)
        shown = f"its repr failed: {type(e).__name__}"
    notes.append(f"{where} is left out of the answer: a {type(value).__name__}, {why} ({shown})")
    return None


def written(answer):
    """An answer as one line of JSON, whatever its calls hold (plain); what it left out named in its notes."""
    notes = []
    out = plain(answer, "", notes)
    return json.dumps({**out, **({"notes": notes} if notes else {})})


def allowed_paths(folder):
    """(read, write, devices) for Landlock: what the code and the harness under it need, and nothing of the
    machine's other files (the home directory's key among them). Landlock judges a path where its links lead, so
    a model folder linked from elsewhere is left where it is. The CUDA driver writes its own process's /proc
    entries as it starts: /proc/self, which the rule resolves
    to the sandbox's own process. The runs are written only by the harness: here, or by the resident server when
    calls go to one (so the code cannot queue jobs to the workers behind the server's back)."""
    from freedirector.runtime import paths
    from freedirector.runtime.env import ENV, setting_name
    env = os.environ
    model_caches = _model_cache_dirs(env)
    for key, subdir in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch")):
        if key not in model_caches:
            cand = os.path.expanduser(f"~/.cache/{subdir}")
            if os.path.isdir(cand):
                model_caches[key] = os.path.abspath(cand)
    read = {sys.prefix, sys.base_prefix, ROOT, paths.HOME, "/usr", "/lib", "/lib64", "/bin", "/etc", "/proc", "/sys",
            *(sysconfig.get_paths()[k] for k in ("stdlib", "platstdlib", "purelib", "platlib")),
            *model_caches.values(),
            *(env[k] for k in (setting_name("H3_BASE"), setting_name("CODE"), "CUDA_HOME") if env.get(k))}
    read |= {p for p in sys.path if p and os.path.isabs(p)}
    read |= {os.path.realpath(p) for p in (*read, paths.MODELS, paths.SAM3, paths.PREVIEW_DECODER, paths.FONTS)}
    runs = () if ENV.HARNESS_SERVER.value else (paths.RUNS,)
    write = {os.path.abspath(folder), *runs, env.get("TMPDIR", "/tmp"), "/dev/shm", "/proc/self"}
    return sorted(read), sorted(write), ["/dev"]


def allowed_ports():
    """The TCP ports the code's calls may connect to: the resident harness server's, if calls go to one."""
    from urllib.parse import urlparse
    from freedirector.runtime.env import ENV
    if not ENV.HARNESS_SERVER.value:
        return []
    url = urlparse(ENV.HARNESS_SERVER.value)
    return [url.port or (443 if url.scheme == "https" else 80)]


def serve(folder, level="pixels"):
    """Answer one JSON request a line on stdin ({"code", "rules"}) with one JSON answer a line, the libraries'
    output sent to stderr; the calls traced into the folder's program.json."""
    with os.fdopen(os.dup(1), "w") as answers:
        os.dup2(2, 1)
        from freedirector.edit import landlock
        read, write, devices = allowed_paths(folder)
        applied = landlock.restrict(read, write, devices, ports=allowed_ports())
        status = (f"{applied} (< {landlock.MIN_ABI})" if applied and applied < landlock.MIN_ABI
                  else (applied or "not available"))
        print(f"sandbox: landlock {status}; read {read}; write {write}", file=sys.stderr, flush=True)
        if applied < landlock.MIN_ABI:
            for _ in sys.stdin:
                answers.write(written({"stdout": "", "error": NO_LANDLOCK, "images": [], "renders": [], "made": [],
                                       "calls": [], "waiting": [], "landlock": applied}) + "\n")
                answers.flush()
                break
            return
        signal.signal(signal.SIGINT, signal.SIG_IGN)          # the runner's stop reaches only running code (stoppable)
        ns, program = namespace(level), os.path.join(os.path.abspath(folder), "program.json")
        for line in sys.stdin:
            request = json.loads(line)
            answer = run(request["code"], ns, request.get("rules", {}), program)
            answers.write(written({**answer, "landlock": applied}) + "\n")
            answers.flush()


class Sandbox:
    """The runner's side: a sandbox process for a session's folder, its environment free of secrets and its
    caches inside its scratch folder; run() sends code and returns the answer, stopping code that runs past its time
    (the variables kept) and restarting the process (the variables lost) only when the code does not stop."""

    def __init__(self, folder, scratch, level="pixels", *, drop_env=()):
        self.folder, self.scratch, self.level, self.proc, self.log = os.path.abspath(folder), scratch, level, None, None
        self.drop_env = frozenset(name for name in drop_env if name)

    def environment(self):
        from freedirector.runtime.env import path_env
        model_caches = _model_cache_dirs(os.environ)
        env = {k: v for k, v in os.environ.items() if _env_allowed(k) and not secret(k) and k not in self.drop_env}
        env.update(path_env(os.environ))
        env.update(model_caches)
        caches = os.path.join(self.scratch, "caches")
        env.update(HOME=self.folder, TMPDIR=self.scratch, XDG_CACHE_HOME=caches, TRITON_CACHE_DIR=caches,
                   CUDA_CACHE_PATH=caches, MPLCONFIGDIR=caches, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   PYTHONPATH=os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH")) if p))
        return {k: v for k, v in env.items() if not secret(k) and k not in self.drop_env}

    def start(self):
        """The sandbox process, started with -P: a module the code wrote in its folder (where the process starts)
        would otherwise be imported in place of ours, before Landlock is applied."""
        os.makedirs(os.path.join(self.scratch, "caches"), exist_ok=True)
        self.log = open(os.path.join(self.folder, "sandbox.log"), "a")
        self.proc = subprocess.Popen([sys.executable, "-P", "-m", "freedirector.edit.sandbox", self.folder, self.level],
                                     cwd=self.folder,
                                     env=self.environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, bufsize=1)

    def run(self, code, rules, timeout):
        """{"stdout", "error", "images", "renders", "landlock"} of `code` under `rules`."""
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        self.proc.stdin.write(json.dumps({"code": code, "rules": rules}) + "\n")
        self.proc.stdin.flush()
        late = not self.answers(timeout)
        if late:
            self.proc.send_signal(signal.SIGINT)
        line = self.proc.stdout.readline() if not late or self.answers(STOP_S) else ""
        if line:
            return json.loads(line)
        self.close()
        why = f"ran past {timeout:.0f} s and did not stop" if late else "stopped the sandbox (its log: sandbox.log)"
        return {"stdout": "", "error": f"your code {why}; its variables are gone: open the take again",
                "images": [], "renders": list(rules.get("renders", [])), "calls": [], "landlock": None,
                "transport_error": True}

    def answers(self, timeout):
        """Whether the process answers (or ends) within `timeout` s."""
        return bool(select.select([self.proc.stdout], [], [], timeout)[0])

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.log.close()
        self.proc = self.log = None


if __name__ == "__main__":
    serve(*sys.argv[1:3])
