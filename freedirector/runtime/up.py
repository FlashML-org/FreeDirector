# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""`freedirector up`, `freedirector status` and `freedirector down`: the encoder and N workers as local background processes, each
seeing only its assigned GPUs. Logs default to $FREEDIRECTOR_HOME/logs. Keep the supervisor
attached with freedirector up --foreground.

Reserve one or two devices for the encoder, then assign workers to the remaining
devices or co-locate them if the estimated budgets allow. Prefer a device with
no worker for the detector, segmenter and preview decoder."""
import json
import os
import signal
import socket
import string
import subprocess
import sys
import time
from pathlib import Path

from freedirector.runtime import gpu_select, servers
from freedirector.runtime.env import ENV, _path
from freedirector.harness import client
from freedirector.runtime.paths import HOME, LOGS

# Planning budgets in GiB. Peak usage depends on the model, frame count, resolution,
# attention recordings and decoder workspace. Larger shots may need more memory.
WORKER_GIB = {1: 97, 2: (44, 54)}    # two GPUs: blocks 0-24, then 25-49 and the decoders; one GPU: their sum
ENCODER_GIB = 65                     # the Qwen3-VL encoder answering a question about three frames
HARNESS_GIB = 8                      # estimate for the harness detector and segmenter
ENCODER_HEADROOM_GIB = 6             # the encoder leaves this much of each of its GPUs free (prompts.py)
STREAM_WORKER_GIB = 62               # 40 GiB of blocks plus decoders, activations and workspace
STREAM_ENCODER_GIB = 16              # offload remaining weights to the host
RESIDENT_MIB = 40 * 1024


class UpError(RuntimeError):
    pass


def _available_ram():
    """Linux MemAvailable, also respecting finite limits in the cgroup v2 hierarchy."""
    try:
        available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
        root = Path("/sys/fs/cgroup")
        for entry in Path("/proc/self/cgroup").read_text().splitlines():
            if entry.startswith("0::"):
                folder = root / entry[3:].lstrip("/")
                while folder.is_relative_to(root):
                    limit = folder / "memory.max"
                    if limit.exists() and (cap := limit.read_text().strip()) != "max":
                        available = min(available, int(cap) - int((folder / "memory.current").read_text()))
                    folder = folder.parent
        return available / 2**30
    except (OSError, ValueError, IndexError, StopIteration) as e:
        raise UpError("cannot verify available host RAM for streaming") from e


def _stream_plan(gpu, workers, worker_gpus, encoder_gpus):
    if workers not in (None, 1) or worker_gpus not in (None, 1) or encoder_gpus not in (None, 0, 1):
        raise UpError("single-device streaming supports one worker and at most one encoder GPU")
    if ENV.MODEL.value != "vdn" or ENV.STAGE.value or ENV.REVIEW_PREFETCH.value or ENV.FIT_CUDA.value:
        raise UpError("automatic streaming requires VDN, no staging, review prefetch or CUDA feature fits")
    for setting, expected in ((ENV.STREAM, 1), (ENV.STREAM_RESIDENT_MIB, RESIDENT_MIB)):
        if setting.source != "default" and setting.value != expected:
            raise UpError(f"automatic streaming requires {setting.name}={expected} or unset")
    # Both tracker and flow caches reside on the host. Keep room for two predictors.
    cache = (2 * max(0, ENV.TRACKER_CACHE_MIB.value) + max(0, ENV.FLOW_CACHE_MIB.value)) / 1024
    i = gpu["index"]
    roles = [dict(role="worker", name="A", gpus=[i], args=["--stream"], resident_mib=RESIDENT_MIB)]
    need = STREAM_WORKER_GIB + HARNESS_GIB
    if encoder_gpus != 0:
        roles.append(dict(role="encoder", name="E", gpus=[i],
                          args=["--max-memory-gib", str(STREAM_ENCODER_GIB), "--answer-cache-gib", "0"]))
        need += STREAM_ENCODER_GIB + ENCODER_HEADROOM_GIB
    if not gpu.get("id", "").startswith("GPU-") or not gpu.get("free_gib", 0) >= need:
        raise UpError(f"single-device streaming requires {need} GiB free on one visible CUDA GPU")
    if _available_ram() <= 156 + cache:
        raise UpError(f"single-device streaming requires more than {156 + cache:g} GiB available host RAM")
    return dict(servers=roles, harness=i, need_gib={i: need},
                streaming=dict(resident_mib=RESIDENT_MIB, host_cache_gib=cache,
                               note="Small shots only. Larger frames, long clips and concurrent jobs may not fit."))


def plan(gpus, workers=None, worker_gpus=None, encoder_gpus=None):
    """The servers to start on `gpus` (gpu_select.inventory() entries, in the order to use them):
    {"servers": [{"role", "name", "gpus": [index, ...]}], "harness": index, "need_gib": {index: GiB}}."""
    if not gpus:
        raise UpError("no GPU to use (freedirector doctor lists the GPUs this machine has)")
    size = {g["index"]: g["memory_gib"] for g in gpus}
    order = [g["index"] for g in gpus]
    smallest = min(size.values())
    if len(gpus) == 1 and 94 <= smallest < WORKER_GIB[1]:
        return _stream_plan(gpus[0], workers, worker_gpus, encoder_gpus)
    wg = worker_gpus or (1 if smallest >= WORKER_GIB[1] else 2)
    if wg not in (1, 2):
        raise UpError("a worker runs on one GPU or two")
    if (wg == 1 and smallest < WORKER_GIB[1]) or (wg == 2 and smallest < max(WORKER_GIB[2])):
        raise UpError(f"GPUs of {smallest:g} GiB cannot hold a worker: it needs one GPU of {WORKER_GIB[1]} GiB or "
                      f"two of {max(WORKER_GIB[2])} GiB")
    room = smallest - ENCODER_HEADROOM_GIB
    eg = encoder_gpus if encoder_gpus is not None else (1 if room >= ENCODER_GIB else 2)
    if eg > len(order) or (eg and room * eg < ENCODER_GIB):
        raise UpError(f"the encoder ({ENCODER_GIB} GiB) does not fit on {eg} of these GPUs ({smallest:g} GiB "
                      "each): use more GPUs, or freedirector up --encoder-gpus 0 (cached prompts only, and no `ask`)")
    used = dict.fromkeys(order, 0.0)
    out = []
    if eg:
        enc = order[-eg:]
        for i in enc:
            used[i] += ENCODER_GIB / eg
        out.append({"role": "encoder", "name": "E", "gpus": enc})
    free = [i for i in order if not used[i]]
    groups = [free[k:k + wg] for k in range(0, len(free) - wg + 1, wg)]
    need = [WORKER_GIB[1]] if wg == 1 else list(WORKER_GIB[2])
    if not groups:                               # big GPUs hold a worker beside the encoder
        groups = [g for g in (order[k:k + wg] for k in range(len(order) - wg + 1))
                  if all(size[i] - used[i] >= gib for i, gib in zip(g, need))][:1]
    if not groups:
        raise UpError(f"no GPU left for a worker: it needs {wg} GPU(s) beside the encoder's {eg}; use more GPUs, "
                      "or freedirector up --encoder-gpus 0 (cached prompts only, and no `ask`)")
    count = workers or len(groups)
    if count > len(groups):
        raise UpError(f"{count} workers asked, {len(groups)} fit on these GPUs ({wg} GPU(s) each)")
    for name, group in zip(string.ascii_uppercase, groups[:count]):
        for i, gib in zip(group, need):
            used[i] += gib
        out.append({"role": "worker", "name": name, "gpus": group})
    by_worker = {i for s in out if s["role"] == "worker" for i in s["gpus"]}
    rooms = sorted(order, key=lambda i: (i in by_worker, -(size[i] - used[i])))
    harness = next((i for i in rooms if size[i] - used[i] >= HARNESS_GIB), None)
    if harness is None:
        raise UpError(f"no GPU has {HARNESS_GIB} GiB left for the harness's detector: use fewer workers")
    used[harness] += HARNESS_GIB
    return {"servers": out, "harness": harness, "need_gib": {i: round(used[i], 1) for i in order if used[i]}}


def _gpus(spec):
    """(the GPUs to use, all GPUs, rocm), read in a child process so that `freedirector up` itself never starts
    the GPU runtime (in --foreground it lives as long as the servers)."""
    p = subprocess.run([sys.executable, "-m", "freedirector.runtime.gpu_select", str(spec) if spec is not None else ""],
                       capture_output=True, text=True)
    if p.returncode:
        raise UpError(f"listing the GPUs failed:\n{p.stderr.strip()[-2000:]}")
    found = json.loads(p.stdout.strip().splitlines()[-1])
    gpus = found["gpus"]
    by_index = {g["index"]: g for g in gpus}
    chosen = [by_index[i] for i in gpu_select.resolve(gpu_select.parse_gpu_spec(spec), gpus)]
    return chosen, gpus, found["rocm"]


def _tail(path, lines=25):
    try:
        with open(path, errors="replace") as f:
            text = [line.rstrip("\n") for line in f.readlines()[-400:] if "MIOpen(HIP): Warning" not in line]
    except FileNotFoundError:
        return "(no log)"
    return "\n".join(text[-lines:])


def _say(text):
    print(text, file=sys.stderr, flush=True)


def _spawn(role, name, indices, gpus, rocm, extra, resident_mib=None):
    by_index = {g["index"]: g for g in gpus}
    ids = [by_index[i]["id"] for i in indices]
    cmd = [sys.executable, "-u", "-m", servers.MODULES[role]] + (["serve", "--name", name] if role == "encoder"
                                                                 else [name]) + ["--gpu", ",".join(ids)] + extra
    env = gpu_select.child_env(indices, gpus, rocm)
    for _, var in ENV.items():
        if var.fn is _path and var.value:
            env[var.name] = var.value
    env["FREEDIRECTOR_HOME"] = HOME
    if resident_mib is not None:
        env["FREEDIRECTOR_STREAM_RESIDENT_MIB"] = str(resident_mib)
    log = os.path.join(LOGS, f"{role}_{name}.log")
    os.makedirs(LOGS, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"\n=== freedirector up {time.strftime('%Y-%m-%d %H:%M:%S')} on {socket.gethostname()}: {' '.join(cmd)}\n")
        f.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, cwd=HOME)
    return proc, {"role": role, "name": name, "pid": proc.pid, "gpus": ids, "indices": indices, "log": log,
                  "cmd": cmd}


def up(gpu=None, workers=None, worker_gpus=None, encoder_gpus=None, split=25, foreground=False, timeout=1200,
       dry_run=False):
    """Start the servers, wait until every one is ready and return what runs (see the module docstring)."""
    recorded = servers.read_json(servers.UP)
    running = [s for s in servers.servers() if s["alive"]]
    if recorded and any(s["alive"] and s["pid"] in {e["pid"] for e in recorded["servers"]} for s in running):
        raise UpError(f"already up (started {time.ctime(recorded['started'])} on {recorded['host']}): freedirector status shows "
                      "it, freedirector down stops it")
    chosen, gpus, rocm = _gpus(gpu)
    layout = plan(chosen, workers, worker_gpus, encoder_gpus)
    by_index = {g["index"]: g for g in gpus}
    clash = [f"{s['role']} {s['name']}" for s in running for p in layout["servers"]
             if (s["role"], s["name"]) == (p["role"], p["name"])]
    if clash:
        raise UpError(f"{', '.join(clash)} already run. Inspect freedirector status first")
    summary = {"host": socket.gethostname(), "home": HOME, "rocm": rocm,
               "gpus": [dict(by_index[i], need_gib=layout["need_gib"].get(i, 0)) for i in [g["index"] for g in chosen]],
               "harness_gpu": by_index[layout["harness"]]["id"], "harness_index": layout["harness"]}
    if "streaming" in layout:
        summary["streaming"] = layout["streaming"]
    if dry_run:
        return dict(summary, dry_run=True, servers=[dict(s, gpus=[by_index[i]["id"] for i in s["gpus"]],
                                                         indices=s["gpus"]) for s in layout["servers"]])
    procs, entries = [], []
    start = time.monotonic()
    record = dict(summary, started=time.time(), supervisor=os.getpid() if foreground else None, servers=entries)
    try:
        for s in layout["servers"]:
            if "streaming" in layout and procs:
                # Avoid overlapping cold loads. Recheck the remaining space before placing E.
                _wait_ready(procs, entries, timeout - (time.monotonic() - start))
                current, _, _ = _gpus(gpu)
                if (procs[0].poll() is not None or time.monotonic() - start >= timeout):
                    raise UpError("worker exited or startup timeout elapsed before loading the encoder")
                if ([g["id"] for g in current] != [chosen[0]["id"]] or
                        current[0].get("free_gib", 0) < ENCODER_HEADROOM_GIB + STREAM_ENCODER_GIB + HARNESS_GIB or
                        _available_ram() <= 103 + layout["streaming"]["host_cache_gib"]):
                    raise UpError("insufficient headroom or GPU changed after loading the streamed worker")
            extra = ["--split", str(split)] if len(s["gpus"]) == 2 and s["role"] == "worker" else s.get("args", [])
            proc, entry = _spawn(s["role"], s["name"], s["gpus"], gpus, rocm, extra, s.get("resident_mib"))
            procs.append(proc)
            entries.append(entry)
            if "streaming" in layout:
                servers.write_json(servers.UP, record)
            _say(f"started {s['role']} {s['name']} on GPU {','.join(map(str, s['gpus']))} (pid {proc.pid}); log {entry['log']}")
        if "streaming" not in layout:
            servers.write_json(servers.UP, record)
        _wait_ready(procs, entries, timeout - (time.monotonic() - start))
    except BaseException:
        _stop_entries(entries, 30)
        if servers.read_json(servers.UP) == record:
            os.remove(servers.UP)
        raise
    result = dict(record, ready=True)
    if foreground:
        print(json.dumps(result, indent=1), flush=True)
        _supervise(procs, entries)
        return None
    return result


def _wait_ready(procs, entries, timeout):
    started, pending = time.time(), list(zip(procs, entries))
    said = started
    while pending:
        for proc, e in list(pending):
            st = servers.read_json(servers.state_path(e["role"], e["name"]))
            if st and st.get("pid") == e["pid"] and st.get("state") == "ready":
                pending.remove((proc, e))
                _say(f"{e['role']} {e['name']} ready after {time.time() - started:.0f} s")
            elif proc.poll() is not None:
                raise UpError(f"{e['role']} {e['name']} exited with status {proc.returncode} while loading; the end "
                              f"of {e['log']}:\n{_tail(e['log'])}")
        if pending and time.time() - started > timeout:
            raise UpError(f"not ready after {timeout:.0f} s: {', '.join(e['role'] + ' ' + e['name'] for _, e in pending)} "
                          f"(logs: {', '.join(e['log'] for _, e in pending)})")
        if pending and time.time() - said > 30:
            said = time.time()
            _say(f"loading ({time.time() - started:.0f} s): {', '.join(e['role'] + ' ' + e['name'] for _, e in pending)}")
        time.sleep(2)


def _supervise(procs, entries):
    """--foreground: wait for the servers, stopping them on SIGTERM or SIGINT; return when all exited."""
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: stop.append(signum))
    try:
        while any(p.poll() is None for p in procs):
            if stop:
                _say("stopping the servers")
                _stop_entries(entries, 60)
                break
            for p, e in zip(procs, entries):
                if p.returncode is not None and not e.get("reported"):
                    e["reported"] = True
                    _say(f"{e['role']} {e['name']} exited with status {p.returncode}; the end of its log:\n{_tail(e['log'])}")
            time.sleep(2)
    finally:
        if os.path.exists(servers.UP):
            os.remove(servers.UP)


def _signal(state, sig):
    """Signal only the recorded process if it still runs the expected module."""
    pid = state["pid"]
    if not servers.pid_runs(pid, state["role"]):
        return False
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return False
    return True


def _stop_entries(entries, timeout):
    """Stop servers ({role, name, pid} each): SIGTERM here, a stop file for one on another host; SIGKILL
    after `timeout` for those here that still run. Returns {"role name": outcome}."""
    host = socket.gethostname()
    outcome, waiting = {}, []
    for e in entries:
        key = f"{e['role']} {e['name']}"
        st = servers.read_json(servers.state_path(e["role"], e["name"]))
        st = st if st and st.get("pid") == e["pid"] else dict(e, host=e.get("host", host))
        if st.get("host") == host:
            if _signal(st, signal.SIGTERM):
                waiting.append(st)
                outcome[key] = "stopped"
            else:
                outcome[key] = "not running"
        elif servers.alive(st):
            with open(servers.state_path(e["role"], e["name"])[:-5] + ".stop", "w") as f:
                f.write(f"freedirector down from {host} at {time.ctime()}\n")
            waiting.append(st)
            outcome[key] = f"asked to stop (on {st['host']})"
        else:
            outcome[key] = "not running"
    deadline = time.time() + timeout
    while waiting and time.time() < deadline:
        waiting = [st for st in waiting if (servers.pid_runs(st["pid"], st["role"]) if st["host"] == host
                                            else os.path.exists(servers.state_path(st["role"], st["name"])))]
        time.sleep(1)
    for st in waiting:
        key = f"{st['role']} {st['name']}"
        if st["host"] == host and _signal(st, signal.SIGKILL):
            outcome[key] = "killed after SIGTERM"
            path = servers.state_path(st["role"], st["name"])
            if (servers.read_json(path) or {}).get("pid") == st["pid"]:
                os.remove(path)
        else:
            outcome[key] = f"still running on {st['host']} after {timeout:.0f} s"
    return outcome


def down(every=False, timeout=60):
    """Stop what `freedirector up` started (with every, also every other live server of this FREEDIRECTOR_HOME)."""
    recorded = servers.read_json(servers.UP)
    entries = [dict(e, host=recorded["host"]) for e in recorded["servers"]] if recorded else []
    if every:
        known = {(e["role"], e["name"]) for e in entries}
        entries += [s for s in servers.servers() if s["alive"] and (s["role"], s["name"]) not in known]
    if not entries:
        return {"stopped": {}, "note": "nothing runs (freedirector status)"}
    outcome = _stop_entries(entries, timeout)
    if recorded and not any(v.startswith("still") for v in outcome.values()) and os.path.exists(servers.UP):
        os.remove(servers.UP)
    return {"stopped": outcome}


def status():
    """What runs: freedirector up's record, every server's state and each queue's waiting jobs."""
    now = time.time()
    recorded = servers.read_json(servers.UP)
    logs = {(e["role"], e["name"]): e["log"] for e in (recorded or {}).get("servers", [])}
    rows = []
    for s in servers.servers():
        row = {k: s.get(k) for k in ("role", "name", "state", "alive", "host", "pid", "gpus", "devices", "job")}
        row["heartbeat_age_s"] = round(now - s.get("beat", now))
        if s.get("job"):
            row["job_for_s"] = round(now - s.get("job_started", now))
        if (s["role"], s["name"]) in logs:
            row["log"] = logs[(s["role"], s["name"])]
        rows.append(row)
    up_info = None
    if recorded:
        up_info = {k: recorded.get(k) for k in ("host", "harness_gpu", "supervisor")}
        up_info["started"] = time.ctime(recorded["started"])
    return {"home": HOME, "up": up_info, "servers": rows, "waiting_jobs": client.waiting(),
            "ready": any(r["role"] == "worker" and r["alive"] and r["state"] in ("ready", "busy") for r in rows)}
