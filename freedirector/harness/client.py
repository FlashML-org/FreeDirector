# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The worker's file queue from the agent's side. A worker (python -m freedirector.worker <name>) runs
runs/queue/<name>/*.json in name order; a job writes runs/jobs/<id>/, its record.json last, or
error.json (the error and its traceback) if it fails, and then its file moves to
queue/<name>/done/. A finished job's stored trajectory (traj.pt) is read here too, as data."""
from functools import lru_cache
import glob
import json
import os
import re
import time

from freedirector.runtime import servers
from freedirector.runtime.env import ENV
from freedirector.harness.registry import ToolError
from freedirector.runtime.paths import RUNS, atomic_output as atomic_output

QUEUE = os.path.join(RUNS, "queue")
JOBS = os.path.join(RUNS, "jobs")
OUT = os.path.join(RUNS, "harness")             # what the harness writes itself: masks, frames, reports
ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
UNSERVED = 2 * servers.STALE                    # seconds a queued job may wait with no live worker on its queue


class JobFailed(RuntimeError):
    pass


def default_worker():
    return ENV.WORKER.value


def job_dir(job_id):
    return os.path.join(JOBS, job_id)


def video(job_or_path):
    """A job id's video.mp4, or the path as given."""
    if os.sep in job_or_path or job_or_path.endswith(".mp4"):
        return job_or_path
    return os.path.join(job_dir(job_or_path), "video.mp4")


def record(job_id):
    return _read(os.path.join(job_dir(job_id), "record.json"))


def native_entry(job_id, *, planned=False):
    """First state of this generated edit, or None for imports and incomplete lineages.

    An ordinary branch inherits its earlier states from its parent. FlowEdit
    rebuilds all states from the edited video. A clip keeps its parent's grid.
    """
    seen = set()
    entry = None
    while isinstance(job_id, str) and ID.fullmatch(job_id) and job_id not in seen:
        rec = record(job_id)
        if rec is None:
            return 0 if planned and not seen else None
        if not isinstance(rec, dict) or not isinstance(rec.get("job"), dict):
            return None
        job = rec["job"]
        kind = job.get("kind")
        if job.get("id", job_id) != job_id or kind in (None, "import"):
            return None
        if entry is None and kind != "clip":
            if kind == "latent_edit" or job.get("stop"):
                return None
            entry = 0 if "flowedit" in job else job.get("start", 0)
            if type(entry) is not int or entry < 0:
                return None
        if not job.get("source"):
            return entry if kind in ("generate", "explore") else None
        seen.add(job_id)
        job_id = job.get("source")
    return None


def error(job_id):
    """What the worker wrote when the job's last try failed (error.json: error, traceback, worker), or None."""
    return _read(os.path.join(job_dir(job_id), "error.json"))


def _read(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def queued(job_id):
    """The job's files waiting in (or being run from) any worker's queue."""
    return sorted(glob.glob(os.path.join(QUEUE, "*", job_id + ".json")))


def waiting():
    """{queue: jobs waiting in it (the one running included)} of every queue that has any."""
    counts = {}
    for path in glob.glob(os.path.join(QUEUE, "*", "*.json")):
        name = os.path.basename(os.path.dirname(path))
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def status(job_id):
    """done | running | queued | failed | unknown ("running" once the worker made its directory)."""
    if record(job_id) is not None:
        return "done"
    if error(job_id) is not None:
        return "failed"
    if queued(job_id):
        return "running" if os.path.isdir(job_dir(job_id)) else "queued"
    if _left_queue(job_id):
        return "failed"
    return "unknown"


def _left_queue(job_id):
    return bool(glob.glob(os.path.join(QUEUE, "*", "done", job_id + ".json")))


def submit(job, worker=None):
    """Queue `job` (the worker's format, with an id) on `worker`'s queue. A job that already ran
    with exactly this spec is not run again (its record stands: outputs are never overwritten);
    the same id with another spec is refused. Returns "cached", "queued" (already waiting) or
    "submitted"."""
    job_id = job["id"]
    if not ID.match(job_id):
        raise ValueError(f"job id {job_id!r}: use letters, digits, _ . - (at most 128 characters)")
    rec = record(job_id)
    if rec is not None:
        if same(rec["job"], job):
            return "cached"
        raise ValueError(f"job {job_id} already exists with another spec ({job_dir(job_id)}); choose another id")
    for path in queued(job_id):
        try:
            with open(path) as f:
                waiting = json.load(f)
        except FileNotFoundError:          # finished in the meantime
            return submit(job, worker)
        if same(waiting, job):
            return "queued"
        raise ValueError(f"job {job_id} is already queued with another spec ({path})")
    stale = os.path.join(job_dir(job_id), "error.json")
    if os.path.exists(stale):
        os.remove(stale)                   # the last try's: this one starts afresh
    q = os.path.join(QUEUE, worker or default_worker())
    os.makedirs(q, exist_ok=True)
    tmp = os.path.join(q, job_id + ".json.tmp")
    with open(tmp, "w") as f:
        json.dump(job, f, indent=1)
    os.replace(tmp, os.path.join(q, job_id + ".json"))
    return "submitted"


def wait(job_id, timeout=1800, poll=None):
    """The job's record once written. JobFailed (with the worker's error and traceback) if it
    failed, or if no live worker has served its queue for UNSERVED seconds (one stopped: the job
    stays queued for the next one); TimeoutError after `timeout` seconds."""
    deadline = time.time() + timeout
    unserved = None
    while True:
        rec, err = record(job_id), error(job_id)
        if rec is not None:
            return rec
        if err is not None:
            raise JobFailed(_failure(job_id, err))
        waiting = queued(job_id)
        if not waiting:
            rec, err = record(job_id), error(job_id)          # written just before the file moved
            if rec is not None:
                return rec
            if err is not None:
                raise JobFailed(_failure(job_id, err))
            if not _left_queue(job_id):
                raise ValueError(f"job {job_id} is neither queued nor finished")
            raise JobFailed(f"job {job_id} left the queue with neither a record nor an error.json (a worker "
                            "from before error.json, or one stopped while writing); its log has the traceback")
        names = [os.path.basename(os.path.dirname(p)) for p in waiting]
        queues = ", ".join(names)
        if any(servers.workers(n) for n in names):
            unserved = None
        elif unserved is None:
            unserved = time.time()
        elif time.time() - unserved > UNSERVED:
            raise JobFailed(f"job {job_id} is queued on {queues}, where no worker has run for {UNSERVED:.0f} s (one "
                            "stopped: its log says why); it stays queued for the next worker")
        remaining = deadline - time.time()
        if remaining <= 0:
            raise TimeoutError(f"job {job_id} not finished after {timeout:.0f} s ({status(job_id)} on queue "
                               f"{queues}); is a worker serving it?")
        if poll is not None:
            time.sleep(min(remaining, poll))
            continue
        # Look for the two atomic completion files four times a second, but
        # keep the expensive queue and worker heartbeat scans at 2 s.
        until = time.monotonic() + min(2.0, remaining)
        while (delay := until - time.monotonic()) > 0:
            time.sleep(min(delay, 0.25))
            if (os.path.exists(os.path.join(job_dir(job_id), "record.json"))
                    or os.path.exists(os.path.join(job_dir(job_id), "error.json"))):
                break


def _failure(job_id, err, lines=25):
    """A failed job's error.json as a message: the error, then the end of its traceback."""
    tb = err.get("traceback", "").rstrip().splitlines()[-lines:]
    return f"job {job_id} failed on worker {err.get('worker')}: {err.get('error')}\n" + "\n".join(tb)


def trajectory(job_id):
    """A finished job's traj.pt, read as data and memory-mapped (a tensor is read where it is sliced); the last one
    kept."""
    if not isinstance(job_id, str) or not ID.fullmatch(job_id):
        raise ToolError(f"{job_id!r} is not a job id")
    path = os.path.join(job_dir(job_id), "traj.pt")
    if not os.path.isfile(path):
        raise ToolError(f"{job_id} keeps no trajectory (it is {status(job_id)}): give a finished take or run")
    info = os.stat(path)
    return _load_trajectory(path, info.st_ino, info.st_mtime_ns)


@lru_cache(maxsize=1)
def _load_trajectory(path, inode, mtime_ns):
    """Share one entry across readers. A replaced file invalidates it even with the same timestamp."""
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:                              # older torch archives cannot be mapped
        return torch.load(path, map_location="cpu", weights_only=True)


def recorded_map(job_id, name, step=None):
    """A recorded attention map of a finished job, [latent frames, height / 32, width / 32] at `step`, or each step
    it was recorded at stacked first."""
    t = trajectory(job_id)
    maps = t.get("maps") or {}
    if name not in maps:
        raise ToolError(f"{job_id} recorded {sorted(maps) or 'no attention map'}, not {name!r}: a job records a "
                        "phrase's map with record: [phrase]")
    steps = list(t["map_steps"][name])
    if step is None:
        return maps[name]
    if step not in steps:
        raise ToolError(f"{name} was recorded at steps {steps}, not {step!r}")
    return maps[name][steps.index(step)]


def prompt_of(job_id):
    """The prompt a finished job ran with (a job without one uses its source's)."""
    seen = set()
    while job_id and job_id not in seen:
        seen.add(job_id)
        rec = record(job_id)
        if rec is None:
            return None
        if rec["job"].get("prompt"):
            return rec["job"]["prompt"]
        job_id = rec["job"].get("source")
    return None


def seed_of(job_id):
    """The noise seed of a finished take: a job with a source continues its source's trajectory and keeps
    its seed (freedirector.worker); None if a record is missing."""
    seen = set()
    while job_id not in seen:
        seen.add(job_id)
        rec = record(job_id)
        if rec is None:
            return None
        if not rec["job"].get("source"):
            return rec["job"].get("seed", 0)
        job_id = rec["job"]["source"]
    return None


def steps_of(job_id):
    """The denoising steps whose states a finished job kept (where a branch can enter); None if
    unknown, [] for a job that keeps only its final latent (latent_edit)."""
    rec = record(job_id)
    if rec is None:
        return None
    job = rec["job"]
    kind, start = job["kind"], job.get("start", 0)
    if kind == "latent_edit":
        return []
    if kind == "film_plate":
        return steps_of(job["source"])
    if kind == "clip":                     # the source's states, cut to the clip's frames
        return steps_of(job["source"])
    if kind not in ("generate", "branch", "explore", "repair", "harmonize", "recanvas", "import"):
        return None
    stop = (job.get("stop") or 8) if kind in ("explore", "recanvas") else 8
    own = list(range(start, stop))
    earlier = []
    base = job.get("resume_from") or job.get("source")
    if kind in ("generate", "branch", "explore") and base:
        earlier = [s for s in steps_of(base) or [] if s < start]
    return earlier + own


def summary(job_id, rec=None):
    """A finished job as an agent needs it: its numbers and its files, no tensors."""
    rec = rec or record(job_id)
    numbers = {k: rounded(v) for k, v in rec.items() if k not in ("job", "worker", "guide_log", "stage_log")}
    d = job_dir(job_id)
    return {"job": job_id, "kind": rec["job"]["kind"], "source": rec["job"].get("source"),
            "worker": rec.get("worker"), "dir": d, "files": sorted(os.listdir(d)), "record": numbers}


def rounded(v, digits=4):
    if isinstance(v, float):
        return round(v, digits)
    if isinstance(v, dict):
        return {k: rounded(x, digits) for k, x in v.items()}
    if isinstance(v, list):
        return [rounded(x, digits) for x in v]
    return v
