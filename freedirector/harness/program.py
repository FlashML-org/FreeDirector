# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Programs: the tool calls of an edit in order, with their results, recorded as they run and replayed.

    from freedirector.harness import call, replay, trace
    with trace("program.json"):
        call("branch", {"source": "my_take", "edits": [...]})
    replay("program.json")

    freedirector call branch @edits.json --trace program.json
    freedirector replay program.json [--dry-run] [--worker NAME]

A program file is {"harness": "freedirector <version>", "started_at", "ended_at", "program": [{"tool",
"started_at", "ended_at", "arguments", "result"}, ...], "jobs": [{"job", "kind"}, ...]}: every tool call, with its
arguments and the JSON it returned; a call that raised has its message as "error" and "failed": true
instead of a result, so a try that crashed stays in the program. Its jobs are the worker jobs its calls queued (a
chain's steps' too), each written as it is queued, so a call cut short (its code stopped, its process ended) still
names the renders it left running: freedirector agent counts them as the session's. The times are wall-clock ISO 8601 with
the time zone: each call's, and the program's from its first trace's start to its last trace's end
(null while a trace is open), so the time between calls is the caller's own. Paths under the runs
directory are written as ${RUNS}/... and read as this installation's (freedirector.runtime.paths.RUNS), so a program
replays wherever FREEDIRECTOR_HOME points. Tracing extends an existing file, so separate `call` commands can
build one program; dry runs and the reads of the jobs (status, wait) are not recorded, nor are the calls a
tool makes inside itself (a chain's steps: the chain is one call, its steps and their jobs in its result).
A program with inputs_sha256 lists the SHA-256 digest of each import path. A live replay verifies
all those files before its first call and binds each import to its digest. A dry replay reports "needs input" for an absent master.
Replay re-issues the calls in order. Jobs keep their ids, so a job that already ran with the same spec is
found cached (a finished program re-measures without re-rendering) and a changed spec is refused. A call naming a job
that an earlier call submitted without waiting waits for it first. Each call is reported as cached (its
job had run), submitted (a new job ran), same (the result equals the recorded one), differs (it does
not, the job id exists with another spec, or a call recorded as failed returns now), failed (a call
recorded as failed fails again: it is compared by its arguments only, not by its message) or error (it
fails now); no failure stops the replay. Run state, notes, timings, times and peak GPU memory are not
compared."""
import contextlib
import hashlib
import json
import os
import re
import sys
import threading
import types
import uuid
from collections import Counter

from freedirector import __version__
from freedirector.harness import client, timing
from freedirector.harness.registry import TOOLS, ToolError, call, describe, now, recorders
from freedirector.runtime.paths import RUNS

HARNESS = f"freedirector {__version__}"
TIMES = ("started_at", "ended_at")
UNCOMPARED = re.compile(r"^(status|worker|notes|ms|gpu_peak_gib|started_at|ended_at)$|_s(_step\d+)?$")
RUNS_VAR = "${RUNS}"
WRITING = threading.Lock()  # held while a trace reads its program file and writes it back with its new calls


def _paths(v, old, new):
    """v with `old` replaced by `new` in every string (keys stay)."""
    if isinstance(v, dict):
        return {k: _paths(x, old, new) for k, x in v.items()}
    if isinstance(v, list):
        return [_paths(x, old, new) for x in v]
    return v.replace(old, new) if isinstance(v, str) else v


@contextlib.contextmanager
def trace(path):
    """Record every tool call made inside the block, in this thread, into the program at `path`, extending the file
    if it exists (and keeping its start). Each call is added to the file as it is then, under a lock, so traces of one
    file in two threads (freedirector serve's, freedirector mcp's) keep each other's calls; through a temp file of that write's own, so a
    program cut short keeps what ran. Each job a call queues (a chain's steps too) is added to the file's jobs as it
    is queued. A write that fails is said on stderr and its calls go with the next write; the calls go on as they
    would."""
    started, mine, written = now(), [], [0]           # written: how many of this trace's calls the file holds
    jobs, listed = [], [0]                            # listed: how many of this trace's jobs the file holds

    def write(ended_at=None):
        with WRITING:
            head, calls = _load(path) if os.path.exists(path) else ({}, [])
            ledger = head.get("jobs", []) + jobs[listed[0]:]
            if not calls and not mine and not ledger:
                return
            prog = {"harness": head.get("harness") or HARNESS, "started_at": head.get("started_at") or started,
                    "ended_at": ended_at, "program": calls + mine[written[0]:], **({"jobs": ledger} if ledger else {})}
            if "inputs_sha256" in head:
                prog["inputs_sha256"] = head["inputs_sha256"]
            tmp = f"{path}.{os.getpid()}-{uuid.uuid4().hex}.tmp"
            try:
                with open(tmp, "x") as f:
                    json.dump(prog, f, indent=1)
                    f.write("\n")
                os.replace(tmp, path)
                written[0], listed[0] = len(mine), len(jobs)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.remove(tmp)              # left by a write that failed

    def record(tool, arguments, started_at, ended_at, result=None, error=None):
        outcome = {"result": json.loads(json.dumps(result))} if error is None else {"error": error, "failed": True}
        if wait := timing.admission():
            outcome["admission_s"] = wait
        if overlap := timing.parallel():
            outcome["overlap_s"] = overlap
        mine.append(_paths({"tool": tool, "started_at": started_at, "ended_at": ended_at,
                            "arguments": arguments, "stages_s": timing.seconds(), **outcome}, RUNS, RUNS_VAR))
        write()

    def job(spec):
        jobs.append({"job": spec["id"], "kind": spec["kind"]})
        write()

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    recorder = types.SimpleNamespace(call=record, job=job)
    recorders().append(recorder)
    try:
        yield
    finally:
        recorders().remove(recorder)
        try:
            write(now())
        except Exception as e:  # noqa: BLE001 (the block's own result or error stands)
            print(f"the program trace {path} failed to write: {describe(e)}", file=sys.stderr, flush=True)


def _read(path):
    """(the harness that wrote it, its calls) of a program file, with ${RUNS} read as RUNS."""
    head, calls = _load(path)
    return head.get("harness"), [_recorded_call(c) for c in _paths(calls, RUNS_VAR, RUNS)]


def queued(path):
    """The jobs the calls of the program at `path` queued ({"job", "kind"}, in order; none without a file): those of a
    call cut short too, which its result never named."""
    return _load(path)[0].get("jobs", []) if os.path.exists(path) else []


def _load(path):
    """(its head: the harness, the program's times and its jobs, its calls) as written. A bare list of calls is
    read too, and so is the older format, written before recipes went, a list of runs that each list their
    calls with "args": {"harness_commit": ..., "programs": [{"recipe": ..., "args": {...}, "calls": [...]}, ...]}."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        data = {"program": data}
    if "programs" in data:
        data = {"harness": data.get("harness_commit"),
                "program": [c for run in data["programs"] for c in run["calls"]]}
    calls = []
    for c in data["program"]:
        calls.append({"tool": c["tool"], **{k: c[k] for k in TIMES if k in c},
                      "arguments": c.get("arguments", c.get("args", {})),
                      **{k: c[k] for k in ("result", "error", "failed", "stages_s", "overlap_s", "admission_s",
                                           "wait_s", "worker_timings")
                         if k in c}})
    return {k: data[k] for k in ("harness", *TIMES, "jobs", "inputs_sha256") if data.get(k)}, calls


def attach_wait(path, job_id, waited_s, done=None):
    """Attribute a split no-wait -> wait call's elapsed worker wait back to its submitting entry in `program.json`.
    Leaves `arguments` and `result` untouched so replay() stays identical."""
    if not path or not os.path.exists(path) or not job_id:
        return
    with WRITING:
        head, calls = _load(path)
        for c in reversed(calls):
            res = c.get("result")
            if isinstance(res, dict) and res.get("job") == job_id:
                waited = round(float(waited_s), 3)
                c["ended_at"] = now()
                c["wait_s"] = round(float(c.get("wait_s", 0.0)) + waited, 3)
                stages = dict(c.get("stages_s") or {})
                kind = next((j.get("kind") for j in reversed(head.get("jobs", ())) if j.get("job") == job_id), c["tool"])
                stage_key = f"worker_cached:{kind}" if res.get("status") == "cached" else f"worker:{kind}"
                stages[stage_key] = round(float(stages.get(stage_key, 0.0)) + waited, 3)
                c["stages_s"] = stages
                if isinstance(done, dict) and isinstance(done.get("timings"), dict):
                    c["worker_timings"] = done["timings"]
                prog = {"harness": head.get("harness") or HARNESS,
                        "started_at": head.get("started_at"),
                        "ended_at": head.get("ended_at"),
                        "program": calls,
                        **({"jobs": head["jobs"]} if head.get("jobs") else {}),
                        **({"inputs_sha256": head["inputs_sha256"]} if "inputs_sha256" in head else {})}
                tmp = f"{path}.{os.getpid()}-{uuid.uuid4().hex}.tmp"
                try:
                    with open(tmp, "x") as f:
                        json.dump(prog, f, indent=1)
                        f.write("\n")
                    os.replace(tmp, path)
                finally:
                    with contextlib.suppress(FileNotFoundError):
                        os.remove(tmp)
                return


def _recorded_call(c):
    """Translate old recordings only. Never register aliases or infer a removed scene action."""
    name = c["tool"]
    current = {
        "film_edit": "place_reference", "film_patch": "edit_region", "film_check": "check_pass",
        "film_export": "export_video", "film_continuity": "check_continuity",
        "animation_hold": "hold_static", "animation_check": "check_hold",
        "expression_mask": "sweep_mask", "expression_entry": "warp_entry",
    }.get(name)
    if current is None:
        return c
    args = c["arguments"]
    if name == "film_patch":
        args = dict(args)
        if args.get("mode") in ("portrait", "gesture"):
            args["mode"] = "transfer" if args["mode"] == "portrait" else "transition"
        regions = args.get("regions")
        for part in [args, *(regions if isinstance(regions, list) else [])]:
            if isinstance(part, dict) and "mouth" in part and not {"attenuate", "attenuation"} & part.keys():
                part.update(attenuate=part.pop("mouth"), attenuation=.9)
    return dict(c, tool=current, arguments=args)


def replay(path, dry_run=False, worker=None, timeout=3600):
    """Re-issue the program at `path` call by call (see the module docstring); `worker` queues new jobs
    there instead of on the recorded worker. Returns each call's outcome and their counts."""
    head, calls = _load(path)
    harness = head.get("harness")
    inputs = head.get("inputs_sha256", {})
    if inputs:
        sources = {c["arguments"]["path"] for c in calls if c["tool"] == "import_video"}
        if sources != set(inputs):
            raise ToolError("input manifest must name exactly the imported files")
        if not dry_run:
            # Check every master before submitting even the first donor or accepting a cache hit.
            for name in sorted(sources):
                filename = os.path.expanduser(name.replace(RUNS_VAR, RUNS))
                if not os.path.isfile(filename):
                    raise ToolError(f"missing input {filename}")
                with open(filename, "rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != inputs[name]:
                        raise ToolError(f"input SHA-256 mismatch for {filename}")
        for c in calls:
            if c["tool"] != "import_video":
                continue
            args = c["arguments"]
            value = inputs[args["path"]]
            if args.get("input_sha256", value) != value:
                raise ToolError("import SHA-256 disagrees with the manifest")
            args["input_sha256"] = value
            # A pathname can be reused. Stop before a dependent call can read stale outputs.
            name = args.get("id")
            if not dry_run and name and client.ID.fullmatch(name):
                cached = client.record(name)
                if cached and cached["job"].get("input_sha256") != value:
                    raise ToolError(f"cached import {name} lacks the required SHA-256. Use a fresh id")
    from freedirector.harness.jobs import queues_job
    calls = [_recorded_call(c) for c in _paths(calls, RUNS_VAR, RUNS)]
    report, pending = [], {}                      # pending: job id -> the entry of the call that queued it
    receipts = {}
    for i, c in enumerate(calls, 1):
        args = dict(c["arguments"])
        # Replaying on another home or another encode can change the display digest.
        # A failed producer must invalidate the old reference, even when still cached.
        produced = (c.get("result") or {}).get("receipt") if c["tool"] == "hold_static" else None
        if produced and not dry_run:
            receipts[produced] = None
        if (worker and "worker" in getattr(TOOLS.get(c["tool"]), "parameters", {}).get("properties", {})
                and (c["tool"] != "rotate_subject" or queues_job(c["tool"], args))):
            args["worker"] = worker
        entry = {"call": i, "tool": c["tool"]}
        report.append(entry)
        if not dry_run:
            for job in sorted(set(pending) & _names(args)):
                _finish(pending.pop(job), job, timeout)
        try:
            if c["tool"] == "check_hold" and args.get("receipt") in receipts:
                args["receipt"] = receipts[args["receipt"]]
                if not args["receipt"]:
                    raise ValueError("this replay produced no display for check_hold")
            new = call(c["tool"], args, dry_run=dry_run)
            if produced and not dry_run:
                receipts[produced] = new.get("receipt")
        except Exception as e:
            if (dry_run and inputs and c["tool"] == "import_video" and isinstance(e, ToolError)
                    and str(e).startswith("no video at ")):
                entry.update(replay="needs input", path=args["path"])
                continue
            error = describe(e)
            entry.update(replay="failed" if c.get("failed") else "differs" if "another spec" in error else "error",
                         error=error)
            continue
        jobs = _jobs(new)
        if jobs:
            entry["job"] = ", ".join(jobs)
        if dry_run:
            diffs = []
        elif c.get("failed"):
            diffs = ["failed when recorded, returns now"]
        else:
            diffs = _diff(c["result"], new) if "result" in c else []
        if diffs:
            entry["differences"] = diffs if len(diffs) <= 10 else diffs[:10] + [f"... {len(diffs) - 10} more"]
        states = set(jobs.values())
        if diffs or "conflict" in states:
            entry["replay"] = "differs"
        elif states - {"cached"}:
            entry["replay"] = "would submit" if dry_run else "submitted"
        elif states:
            entry["replay"] = "cached"
        else:
            entry["replay"] = "would run" if dry_run else ("same" if "result" in c else "ran")
        if not dry_run:
            pending.update({j: entry for j, s in jobs.items() if s in ("submitted", "queued")})
    for job, entry in pending.items():
        _finish(entry, job, timeout)
    return {"program": path, "harness": harness, "dry_run": dry_run, "calls": report,
            "summary": dict(Counter(e["replay"] for e in report))}


def _finish(entry, job, timeout):
    try:
        client.wait(job, timeout)
    except (client.JobFailed, TimeoutError) as e:
        entry.update(replay="error", error=str(e))


def _names(v):
    """Every string in a call's arguments, and the parts of paths (a job's files are under its id)."""
    if isinstance(v, dict):
        return set().union(*map(_names, v.values()))
    if isinstance(v, list):
        return set().union(*map(_names, v))
    return {v, *v.split(os.sep)} if isinstance(v, str) else set()


def _jobs(result):
    """{job id: status} of the jobs a result names (a chain's in the list of its steps too); a dry run's "would"
    (submit, cached, conflict) is the status."""
    if isinstance(result, list):
        return {j: s for v in result for j, s in _jobs(v).items()}
    if not isinstance(result, dict):
        return {}
    if "job" in result and ("status" in result or "would" in result):
        return {result["job"]: result.get("status") or result["would"]}
    return {j: s for v in result.values() for j, s in _jobs(v).items()}


def _diff(old, new, where="result"):
    """Where a replayed result differs from the recorded one."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new)):
            if UNCOMPARED.search(k):
                continue
            if k in old and k in new:
                out += _diff(old[k], new[k], f"{where}.{k}")
            else:
                out.append(f"{where}.{k}: only in the {'recorded' if k in old else 'new'} result")
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in _diff(a, b, f"{where}[{i}]")]
    return [] if old == new else [f"{where}: {_brief(old)} recorded, {_brief(new)} now"]


def _brief(v):
    s = json.dumps(v)
    return s if len(s) <= 80 else s[:77] + "..."
