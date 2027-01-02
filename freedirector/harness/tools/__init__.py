# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The harness's tools. Acting tools build jobs in the worker's format (freedirector/worker.py) and queue
them; observing and verifying tools run the existing analyses in this process: attention statistics
from a job's traj.pt, Grounding DINO + SAM 2.1 or SAM 3.1 (freedirector.vision.measure; its masks from freedirector.vision.regions),
Qwen3-VL through the encoder server (freedirector.prompts) and the visualisation videos (freedirector.codecs.views); the tools on
finished renders (compare, check_seams, check_final, finish_edit) are verification/finished.py's. Every tool returns compact JSON
(ids, paths and key numbers) and takes dry_run, which returns the job it would queue or what it would compute or
render, instead of doing it. Heavy modules are imported inside the tools, so importing the harness loads neither
torch nor a model."""
import hashlib
import json
import os
import re

from freedirector.harness import client
from freedirector.harness.verification import prefetch
from freedirector.harness.registry import ToolError, record_job
from freedirector.harness.timing import stage

FPS = 24
VERIFY_KINDS = {"type": "boolean", "description": "run visual checks on the finished edit by kind when waiting; "
                "false leaves the criteria in the job for a later wait(verify=true)"}
TIME = {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 2, "maxItems": 2,
        "description": "[t0, t1] seconds: only these frames of the take may change, every other frame held (a shot "
                       "or part of one: find_shots gives each shot's start and end). A latent frame decodes up to "
                       "four video frames, so one at a cut goes with the shot holding most of them, and the one or "
                       "two frames of the other shot in it change or stay with it"}


# ---- helpers ------------------------------------------------------------------------------------

def _digest(obj, n=10):
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:n]


def _slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(str(text))).strip("_")[:48] or "x"


def _pixels(frame, n=8):
    """Identify the frame by its pixels so that identical boxes on different frames remain distinct."""
    return hashlib.sha1(frame.tobytes()).hexdigest()[:n]


def _writable(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


_DEVICE = {}


def _device():
    """The harness's own GPU: (torch device, this process's GPUs, rocm), from servers.harness_gpu()
    (FREEDIRECTOR_HARNESS_GPU, or the GPU `freedirector up` set aside on this host), else the first GPU; None without one."""
    if "d" not in _DEVICE:
        import torch
        from freedirector.runtime import gpu_select, servers
        if not torch.cuda.is_available():
            return None
        gpus, rocm = gpu_select.inventory()
        spec = servers.harness_gpu()
        try:
            index = gpu_select.resolve(gpu_select.parse_gpu_spec(spec), gpus)[0] if spec else 0
        except ValueError as e:
            raise ToolError(f"the harness's GPU {spec}: {e}") from None
        torch.cuda.set_device(index)
        _DEVICE["d"] = (torch.device("cuda", index), gpus, rocm)
    return _DEVICE["d"]


def _finished(job_id, edit=False):
    """A finished job's record; a video file named where a take is wanted is refused (_video_file), or where an
    edit is (edit: its region is read from the job that made it)."""
    rec = client.record(job_id)
    if rec is None:
        if edit and client.video(job_id) == job_id:
            raise ToolError(f"{job_id} is a video file: give the branch or repair that made it (its region is read "
                            "from that job; a layer chain's is its take_job)")
        _video_file(job_id)
        raise ToolError(f"job {job_id} is {client.status(job_id)}, not finished")
    return rec


def _video_file(source):
    """A video file named where a take is wanted (finish_edit's or a layer tool's mp4) has no stored states to edit,
    and is refused with the way in, import_video, on a dry run too."""
    if client.video(source) == source and client.record(source) is None:
        raise ToolError(f"{source} is a video file, not a take: import_video it first (a take keeps the states an "
                        "edit re-renders), then give the take's id")


def _existing_video(video, dry_run):
    path = client.video(video)
    if not dry_run and not os.path.exists(path):
        raise ToolError(f"no video at {path}")
    return path


def _job(kind, id, **fields):
    """A worker job of `kind`. Fields that are None or False are left to the worker's defaults;
    without an id, one derived from the content, so the same request finds the same job."""
    job = {k: v for k, v in fields.items() if v is not None and v is not False}
    key = [kind, job]
    if kind in ("branch", "explore") and any(isinstance(hue, (tuple, list)) and len(hue) == 2
                                              and hue[0] > hue[1] for hue in _found(job, "hue")):
        key.append("circular hue")
    return {"id": id or f"{kind}_{_digest(key)}", "kind": kind, **job}


def _missing_server(job, worker):
    """Why a new job would not run now: no live worker serves its queue, or its prompt is not encoded yet
    and no encoder server runs; None if it would."""
    from freedirector.runtime import servers
    if not servers.workers(worker):
        return f"no worker serves queue {worker}"
    texts = [t for t in (job.get("prompt"), (job.get("flowedit") or {}).get("source_prompt")) if t]
    if texts and job["kind"] != "import" and not servers.encoders():     # an import only keeps its caption
        from freedirector.prompts import cache_path
        if not all(os.path.exists(cache_path(t)) for t in texts):
            return "its prompt is not encoded yet and no encoder server runs"
    return None


RE_RENDERS = ("margin", "until", "state_ops")      # what of a branch re-renders cells outside its masks


def _empty_region(job):
    """Find an empty branch, edit or FlowEdit mask on the worker's exact latent grid.
    Skip checks for unbuilt masks or when a separate operation also re-renders the take."""
    if job.get("kind") != "branch" or any(job.get(k) for k in RE_RENDERS):
        return None
    masks = [("its mask", job.get("mask"))] + [(f"edit {e.get('name', i)!r}", e.get("mask"))
                                               for i, e in enumerate(job.get("edits") or ())
                                               if not any(e.get(k) for k in RE_RENDERS)]
    return next((which for which, spec in masks if spec and _stretches(spec, job["source"]) == []), None)


def _submit(job, worker, wait, timeout, dry_run):
    worker = worker or client.default_worker()
    empty = None if dry_run else _empty_region(job)
    if empty:
        raise ToolError(f"branch: {empty} holds no latent cell, so nothing would re-render: a latent frame is 4 frames "
                        "(about 0.17 s at 24 fps); widen its time or region (dry_run=True shows each mask's size)")
    if dry_run:
        rec = client.record(job["id"])
        would = "submit" if rec is None else ("cached" if client.same(rec["job"], job) else "conflict")
        return {"dry_run": True, "job": job["id"], "worker": worker, "would": would, "submit": job}
    missing = None if client.record(job["id"]) else _missing_server(job, worker)
    if missing and wait:
        raise ToolError(f"job {job['id']} not queued: {missing} (freedirector status shows what runs, freedirector up starts the "
                        "servers; wait=false queues it anyway)")
    try:
        state = client.submit(job, worker)
    except ValueError as e:
        raise ToolError(str(e)) from None
    record_job(job)
    if not wait:
        d = client.job_dir(job["id"])
        res = {"job": job["id"], "status": state, "worker": worker, "dir": d}
        if state == "cached":
            try:
                res["files"] = sorted(os.listdir(d))
            except OSError:
                pass
        return _with_notes(res, [f"{missing}: it runs once one does"] if missing else None)
    try:
        kind = job.get("kind", "job")
        with stage(f"worker_cached:{kind}" if state == "cached" else f"worker:{kind}"):
            with prefetch.waiting(job, state):
                rec = client.wait(job["id"], timeout)
    except (client.JobFailed, TimeoutError) as e:
        raise ToolError(str(e)) from None
    return {"status": "cached" if state == "cached" else "done", **client.summary(job["id"], rec)}


def _with_notes(result, notes):
    return {**result, "notes": notes} if notes else result


def _check_phrases(prompt, phrases):
    """The phrases a job reads must be words of its prompt (else the worker fails after loading)."""
    missing = [p for p in phrases if prompt is not None and p.lower() not in prompt.lower()]
    if missing:
        raise ToolError(f"not in the prompt: {missing} (record, region_bias and reweight phrases must be words of "
                        "the job's prompt)")


def _phrases(record=None, region_bias=None, reweight=None):
    return ([r if isinstance(r, str) else r["phrase"] for r in record or []]
            + [b["phrase"] for b in (region_bias or []) + (reweight or [])])


def _records(record, layer_groups):
    """The job's `record`: as given, plus every phrase per layer group as <name>_L<lo>."""
    if not record:
        return None
    out = []
    for r in record:
        phrase = r if isinstance(r, str) else r["phrase"]
        name = r if isinstance(r, str) else r.get("name", phrase)
        out.append(r)
        out += [{"phrase": phrase, "name": f"{name}_L{lo}", "layers": [lo, hi]} for lo, hi in layer_groups or []]
    return out


# ---- helpers the checks share (verification/finished.py) ------------------------------------------------------


def _latent_times(f, n):
    """Each of f latent frames' time in a take of n video frames: the mean of the frames it decodes, in seconds."""
    from freedirector.codecs import viz
    return [round(t, 2) for t in viz.latent_seconds(n, f, FPS)]


def _found(value, key):
    """Every value of `key` in a call's arguments, at any depth, in order."""
    if isinstance(value, dict):
        return ([value[key]] if key in value else []) + [v for x in value.values() for v in _found(x, key)]
    if isinstance(value, list):
        return [v for x in value for v in _found(x, key)]
    return []


# Register in schema order and expose shared helpers to the other tool families.
from .observations import (
    generate, import_video, _recorded, _attention_stats, _median, read_attention, preview_steps,
    analyze_latent, _PERCEPTION, GPU, _perception, load_models, _detection, frame_detections, detect,
    pose, find_shots, _visible_frames, _clip_shots, ground, reword_edit, hole_phrases, scene, colour,
    fuller_words, locate, _frame_png, _FRAME_CROP, frames, ask, check_edit,
)
from .masks import (
    MASKS_BUILT, _resolve, _one, _points_guards, _resolve_node, _check_margin, _resolve_items, _uses,
    _LazyTraj, _canvas, working_canvas, working_frames, _masks, _evaluate, _coverage, _files, _mask_size,
    _overlay, make_mask,
)
from .actions import (
    MOVES, _start, FILLS, LATEST_REMOVE, REPAIR_GAP_S, RENOISE_ONLY, CARRY, SEVERAL, _check_op, _leaves,
    _masks_of, _cuts, _warnings, _check_source_step, _extra, _in_time, _timed, STEER, _expanded, _which,
    recorded_checks, _judge, _judge_group, _kind_checks, _redrawn, _checks_of, _object_of, _mask_cells,
    _boxes, _part_png, _last_previews, _lower_half, _upper_half, _half, _stretches, _object_check,
    _points_missed, branch, _branch_edits, _given_text, flowedit, _old_words, _check_resume, _check_kept,
    _check_replay, _replayed, _timed_edit, clip, latent_edit, repair,
)
from .relight import relight as relight
from .repose import rotate_subject as rotate_subject
