# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The jobs tools: what queued jobs and the servers are doing (status) and a job's result once it
finishes (wait), for calls made with wait=false (`freedirector call --no-wait`). They only read, so programs do
not record them (replay waits for the jobs it queues itself)."""
import os
import re

from freedirector.harness import client
from freedirector.harness.registry import ToolError, tool

# These render tools can queue a single job and return its result through wait.
NATIVE_TRAJECTORY_TOOLS = frozenset(("relight", "rotate_subject"))
RENDERS = ("generate", "branch", "flowedit", "relight", "repair", "latent_edit", "rotate_subject")
WAITED = (*RENDERS, "clip", "import_video", "job")                      # each queues one job on a worker


def queues_job(name, args):
    """Subject previews run locally. Only the latent branch queues a job."""
    return name in WAITED and (name != "rotate_subject" or args.get("mode") == "branch")


def editor_args(name, args):
    """Autonomous calls default to self-review. Never override a requested check or a seed comparison."""
    if (name in ("branch", "flowedit", "wait", "restyle_by_draft", "restyle_by_repair")
            and "verify" not in args and not args.get("check") and not args.get("seeds")):
        return dict(args, verify=False)
    return args


def wait_args(job, args, timeout):
    """Carry a split render's review choice to the process that actually runs the checks."""
    return dict(job=job, timeout=args.get("timeout", timeout),
                **({"verify": args["verify"]} if "verify" in args else {}))


def waited(queued, done):
    """A call queued with wait=false, once wait returned its job's result: what the blocking call returns (its status
    "cached" for a job done before)."""
    return {**{k: v for k, v in queued.items() if k != "status"}, **done,
            **({"status": "cached"} if queued.get("status") == "cached" else {})}


OUTPUTS = {"finish_edit": "video", "composite": "video", "layer_remove": "draft", "layer_retouch": "draft",
           "remove_by_layers": "take",
           "restyle_by_draft": "take", "restyle_by_repair": "take", "remove_by_repair": "take"}  # the key each names the video it wrote by
                                                                    # (draft_tint's: a raw draft)


def made_files(name, result):
    """The videos a call of tool `name` wrote, absolute: its own output (OUTPUTS; restyle_by_draft's tries too), never
    a video it was given or only read (the take's in detect's result, two renders in compare's). remove_by_layers
    names its output after the take, not after a render, so a session's renders alone do not say it made it."""
    if name == "export_video" and isinstance(result, dict) and result.get("layer_video"):
        view = result.get("views", {}).get("edited", {})
        if view.get("packets_verified") and view.get("path"):
            return [os.path.abspath(view["path"])]
    if name == "hold_static" and isinstance(result, dict):
        receipt = result.get("receipt", "")
        if (result.get("met") is True and result.get("live_verified") is True
                and result.get("worker_job") and len(receipt) == 64
                and all(c in "0123456789abcdef" for c in receipt)):
            path = os.path.join(client.OUT, "animation", receipt, "edited.mp4")
            if result.get("edited") == path:
                return [path]
    key = OUTPUTS.get(name)
    if not key or not isinstance(result, dict):
        return []
    tries = [t.get("video") for t in result.get("tries") or () if isinstance(t, dict)] \
        if name == "restyle_by_draft" else []
    extras = [result.get("pre_overlay")] if name == "restyle_by_repair" else []
    return list(dict.fromkeys(os.path.abspath(f) for f in [result.get(key), *tries, *extras]
                              if isinstance(f, str) and f.endswith(".mp4")))


def layer_source(name, args):
    """Select the original timeline and audio when a layer edit descends from a silent draft."""
    original = args.get("original")
    if name == "composite" or name == "finish_edit" and client.ID.fullmatch(original or ""):
        return original
    return args.get("source", args.get("edited"))


def layer_owner(path, program):
    """Find the job supplying timeline and sound for the latest traced write of the file."""
    from freedirector.harness.program import _read
    if not os.path.isfile(program) or os.path.islink(path):
        return None
    for item in reversed(_read(program)[1]):
        name = item["tool"]
        if name not in OUTPUTS or path not in made_files(name, item.get("result")):
            continue
        return layer_source(name, item["arguments"])
    return None


def unregistered_role(path, program):
    """Identify a known non-deliverable session artifact from `program` after ownership checks reject it.

    Read-only fail-closed diagnostic: never authorizes a file, never leaks unrelated paths, and returns
    None if the file was registered as an authorized layer output by any traced call.
    """
    from freedirector.harness.program import _read
    if not isinstance(program, (str, os.PathLike)) or not os.path.isfile(program):
        return None
    try:
        entries = _read(program)[1]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    real = os.path.realpath(path) if isinstance(path, str) and path else None
    if not real:
        return None
    same = lambda c: isinstance(c, str) and bool(c) and os.path.realpath(c) == real
    role = None
    for item in reversed(entries):
        if not isinstance(item, dict) or not isinstance(item.get("result"), dict):
            continue
        name, result = item.get("tool"), item["result"]
        if any(os.path.realpath(m) == real for m in made_files(name, result)):
            if name in OUTPUTS:
                return None
            if name == "export_video" and role is None:
                role = "exported_delivery"
        elif role is None:
            if name == "remove_by_layers" and same(result.get("first")):
                role = "remove_by_layers_first"
            elif name in ("draft_tint", "restyle_by_draft") and same(result.get("draft")):
                role = "draft_tint"
            elif name == "export_video" and isinstance(result.get("views"), dict):
                if any(isinstance(result["views"].get(k), dict) and same(result["views"][k].get("path"))
                       for k in ("original", "recon")):
                    role = "export_view"
    return role


def display_proof(path, program, jobs=None):
    """The session trace survives resume. Only its authorized producer may claim this exact file."""
    from freedirector.harness.program import _read
    if not os.path.isfile(program) or os.path.islink(path):
        raise ToolError("missing animation producer")
    for item in reversed(_read(program)[1]):
        result, args = item.get("result", {}), item["arguments"]
        if item["tool"] != "hold_static" or path not in made_files(item["tool"], result):
            continue
        job = args.get("edited")
        if args.get("authorized") is not True or jobs is not None and job not in jobs:
            continue
        from freedirector.film.animation import checked
        proof = checked(result["receipt"])
        if proof["met"] is True and job == proof["worker_job"] == result["worker_job"] and proof["edited"] == path:
            return proof
    raise ToolError("no successful authorized animation hold for this job and display")


def film_report(path, program):
    """Allow only the exact frame reports named in this session's trace."""
    from freedirector.harness.program import _read
    if not os.path.isfile(program) or os.path.realpath(path) != path:
        return False
    for item in reversed(_read(program)[1]):
        if item["tool"] not in ("check_pass", "place_reference", "edit_region", "check_continuity",
                                "hold_static", "check_hold"):
            continue
        result = item.get("result", {})
        if result.get("report") != path:
            continue
        if item["tool"] in ("hold_static", "check_hold"):
            receipt = result.get("receipt")
            return (isinstance(receipt, str) and bool(re.fullmatch("[0-9a-f]{64}", receipt))
                    and path == os.path.join(client.OUT, "animation", receipt, "frames.json"))
        return os.path.dirname(path) == os.path.join(client.OUT, "film") and path.endswith(".json")
    return False


@tool("status", "jobs", """
What jobs and servers are doing, at once: for each listed job, done | running | queued | failed | unknown,
with its numbers and files when done or the worker's error when failed; every live worker and encoder
server with its state (loading, ready, busy) and current job; and the jobs waiting in each queue.""", dict(
    jobs={"type": "array", "items": {"type": "string"}, "description": "job ids (default none: the servers only)"}))
def status(jobs=None, dry_run=False):
    from freedirector.runtime import servers
    out = {}
    for job in jobs or []:
        state = client.status(job)
        row = {"status": state}
        if state == "done":
            row.update(client.summary(job))
        elif state == "failed":
            err = client.error(job)
            row["error"] = (f"{err.get('error')} (worker {err.get('worker')}; the traceback is in "
                            f"{os.path.join(client.job_dir(job), 'error.json')})" if err else
                            "it left the queue with neither a record nor an error.json; its worker's log has the traceback")
        elif state in ("queued", "running"):
            row["queue"] = os.path.basename(os.path.dirname(client.queued(job)[0]))
        out[job] = row
    live = [{k: s.get(k) for k in ("role", "name", "state", "job", "host", "gpus")} for s in servers.servers()
            if s["alive"]]
    return {"jobs": out, "servers": live, "waiting": client.waiting()}


@tool("wait", "jobs", """
Wait for a job queued with wait=false and return what the queuing call would have returned: the job's id,
files and record, and for a branch with edits by kind each kind's own check of the result (`checks`: a removal
gone, a move shifted, a new look or effect seen). Fails with the worker's traceback if the job failed, and at once
if no worker serves the job's queue.""", dict(
    job={"type": "string", "description": "the job id"},
    verify={"type": "boolean", "description": "run recorded visual checks on the finished job"},
    timeout={"type": "number", "description": "seconds to wait (default 1800)"}), required=["job"])
def wait(job, timeout=1800, dry_run=False, verify=True):
    from freedirector.runtime import servers
    state = client.status(job)
    if dry_run:
        return {"dry_run": True, "job": job, "status": state}
    if state == "unknown":
        raise ToolError(f"no job {job}: it is neither queued nor finished")
    queues = [os.path.basename(os.path.dirname(p)) for p in client.queued(job)]
    if queues and state == "queued" and not any(servers.workers(q) for q in queues):
        raise ToolError(f"job {job} waits on queue {queues[0]}, which no worker serves (freedirector status; freedirector up starts one)")
    try:
        rec = client.wait(job, timeout)
    except (client.JobFailed, TimeoutError, ValueError) as e:
        raise ToolError(str(e)) from None
    from freedirector.harness import tools
    checks = tools.recorded_checks(job) if verify else None
    return {"status": "done", **client.summary(job, rec), **({"checks": checks} if checks else {})}
