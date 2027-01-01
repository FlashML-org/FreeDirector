# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The bottom level of the editing API, under the harness: one worker job as the worker reads it (job), a take's
stored trajectory read as arrays (trajectory, latent, attention_map), and a mask or a latent state handed back as a
file a job names (mask_file, state_file). Arrays come a step or a slice at a time: a take keeps hundreds of MB. A job
that renders counts against the session's renders once it is queued, the job tool's guards stay, and the worker reads
what comes back as data, never as code."""
import hashlib
import os
from pathlib import Path

import numpy as np

from freedirector.edit.execution.session import EditError
from freedirector.edit.values import job_of
from freedirector.harness import ToolError, client
from freedirector.harness.rendering import raw as harness_raw

HANDED = "handed"            # the folder (in the session's) of the files handed back, each named by its contents
PARTS = ("x", "x0", "video", "eps")


def job_format():
    """The worker's job kinds, their fields and the mask forms: freedirector/worker.py's header, read as text (the worker is
    not imported), less the experimental fields a job given here cannot name."""
    import ast
    worker = Path(__file__).resolve().parents[2] / "worker.py"
    doc = ast.get_docstring(ast.parse(worker.read_text(encoding="utf-8")))
    start, experimental, masks = (doc.find(s) for s in ("Job kinds (JSON):", "The untyped fields", "Masks ("))
    return doc[start:experimental] + doc[masks:] if 0 <= start < experimental < masks else doc


def job(spec, dry_run=False, timeout=1800):
    """One worker job of any kind, written in the worker's own format, for what no action's or tool's parameters
    reach (a repair's region_bias steps and inside value, a margin's grow and weight, a state of your own). The
    worker's job format (after this group's functions: freedirector/worker.py's header) gives each kind's fields; the
    harness's job tool checks the job first.

    Args:
        spec: the job as the worker reads it: "kind" (generate, explore, branch, harmonize, recanvas, repair,
            maskview, latent_edit, analyze, early_check, decode_steps, import, clip) and its fields; "id" optional
            (default derived from its content, so the same spec returns the job already made). Masks in the
            worker's form: {"latent_file": path, "feather": 1} (mask_file hands one back; a detector's object is
            tool("make_mask", ...)["file_spec"]), {"box": [x0, y0, x1, y1]}, unions; a state as {"file": path}
            (state_file); a relative path is from your folder.
        dry_run: check the job and return what would be queued, rendering nothing.
        timeout: seconds to wait for it.

    Returns:
        A dict: the job's id, dir, files and record (its numbers), its status ("done", or "cached" for a spec made
        before) and notes; a dry run's {"would": "submit" | "cached" | "conflict", "submit": the job}. A job of a kind
        that denoises counts against the session's renders once queued, failed or not.

    Example:
        >>> man = tool("make_mask", {"source": take.id, "mask": {"detector": {"query": "man", "track": True,
        ...                          "grid": "latent", "dilate": 1}}})["file_spec"]
        >>> job({"kind": "repair", "source": take.id, "start": 3, "prompt": prompt, "mask": {**man, "feather": 1},
        ...      "margin": {"grow": 2, "weight": 1}, "region_bias": [{"phrase": "ninja", "region": man,
        ...      "inside": 4, "outside": 0.0, "steps": [3, 4, 5, 6, 7]}], "record": ["ninja"]})
    """
    from freedirector.edit import tool
    return tool("job", {"spec": harness_raw.absolute(spec), "timeout": timeout}, dry_run=dry_run)


def _traj(video):
    """A take's traj.pt as the harness reads it (client.trajectory), a refusal said as the API's."""
    try:
        return client.trajectory(job_of(video))
    except ToolError as e:
        raise EditError(str(e)) from None


def trajectory(video):
    """What a take's stored trajectory holds, to read with latent and attention_map: the states entering each step,
    the finished latent, the noise and the attention maps its jobs recorded.

    Args:
        video: a Take, a Run or a job id.

    Returns:
        A dict: job, prompt, seed, geometry [width, height, frames], steps (the generator's grid: 8 for VDN-H3),
        states (the steps whose entering state is kept, each with its sigma), latent (the shape of a state, the
        finished latent and the noise: [24, latent frames, height / 16, width / 16]), tokens (the token grid
        [latent frames, height / 32, width / 32]: a token mask's and an attention map's shape), dtype (the states'
        as stored: latent returns float32), maps ({name: the steps it was recorded at}), complete, stop (a probe's
        last step) and clip_of (a clip's take and frames).

    Example:
        >>> t = trajectory(take)
        >>> [s["step"] for s in t["states"]], t["latent"], t["maps"]
    """
    t = _traj(video)
    states, video_latent = t.get("states") or [], t["video"]
    return {"job": job_of(video), "prompt": t.get("prompt"), "seed": t.get("seed"),
            "geometry": list(t.get("geometry") or ()), "steps": t.get("steps", 8),
            "states": [{"step": s["step"], "sigma": float(s["sigma"])} for s in states],
            "latent": list(video_latent.shape),
            "tokens": [video_latent.shape[1], video_latent.shape[2] // 2, video_latent.shape[3] // 2],
            "dtype": str((states[0]["x"] if states else video_latent).dtype).replace("torch.", ""),
            "maps": {name: list(steps) for name, steps in (t.get("map_steps") or {}).items()},
            "complete": t.get("complete"), "stop": t.get("stop"), "clip_of": t.get("clip_of")}


def latent(video, step=None, part="x", frames=None):
    """One latent of a take's trajectory as an array: the state entering a step, the model's prediction of the
    finished latent there, the finished latent or the noise.

    Args:
        video: a Take, a Run or a job id.
        step: for part "x" and "x0", a step trajectory(video)["states"] lists (VDN-H3's 0-7).
        part: "x", the state entering `step` (kept in float16), where a job starting there continues from (a
            branch's start; what state_file hands back); "x0", the model's prediction of the finished latent at
            `step`; "video", the finished latent; "eps", the take's noise (a repair starting at a step noises the
            finished latent back with it: (1 - sigma) * video + sigma * eps, state_file gives it exactly).
        frames: [f0, f1), the latent frames to read (default all; a latent frame decodes up to 4 video frames).

    Returns:
        A numpy float32 array [24, f1 - f0, height / 16, width / 16].

    Example:
        >>> x3 = latent(take, 3)
        >>> x0 = latent(take, 3, "x0", frames=[8, 16])
    """
    t = _traj(video)
    if part not in PARTS:
        raise EditError(f"part {part!r}: one of {', '.join(PARTS)}")
    if part in ("x", "x0"):
        kept = {s["step"]: s for s in t.get("states") or ()}
        if step not in kept:
            raise EditError(f"{job_of(video)} keeps the states entering steps {sorted(kept)}, not {step!r}" if kept
                            else f"{job_of(video)} keeps no states (a latent_edit's or a clip's): read part \"video\"")
        a = kept[step][part]
    else:
        a = t[part]
    f0, f1 = frames or (0, a.shape[1])
    if not 0 <= f0 < f1 <= a.shape[1]:
        raise EditError(f"frames [{f0}, {f1}): the latent has frames 0-{a.shape[1] - 1}")
    return a[:, f0:f1].float().numpy()


def attention_map(video, name, step=None):
    """A recorded attention map of a take: how much each token cell of the video attends to a phrase (a job's
    `record`), per latent frame.

    Args:
        video: a Take, a Run or a job id.
        name: the map's name (trajectory(video)["maps"] lists them: a recorded phrase, or its name).
        step: one of the steps it was recorded at; default all.

    Returns:
        A numpy float32 array [latent frames, height / 32, width / 32], or [steps, latent frames, height / 32,
        width / 32] for all its steps.
    """
    try:
        return client.recorded_map(job_of(video), name, step).float().numpy()
    except ToolError as e:
        raise EditError(str(e)) from None


def _handed(kind, a):
    """`a` saved as <your folder>/handed/<kind>_<its contents' digest>.pt, one tensor (the worker reads it as data):
    its absolute path. The same contents give the same file, other contents another, so a job naming it is never
    one made from other contents."""
    import torch
    a = np.ascontiguousarray(a)
    digest = hashlib.sha1(f"{a.dtype.str}{a.shape}".encode() + a.tobytes()).hexdigest()[:12]
    path = os.path.abspath(os.path.join(HANDED, f"{kind}_{digest}.pt"))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(torch.from_numpy(a.copy()), f"{path}.tmp")
        os.replace(f"{path}.tmp", path)
    return path


def mask_file(video, mask):
    """Hand a mask you computed back as a file a job names (a region the recipes do not draw: cells picked from the
    attention maps or the latents, a mask grown or cut by your own rule).

    Args:
        video: the take the mask is of (a Take, a Run or a job id).
        mask: an array, nonzero inside: [latent frames, height / 16, width / 16] on the latent grid (16 px cells)
            or [latent frames, height / 32, width / 32] on the token grid (32 px cells); trajectory() gives both.

    Returns:
        {"latent_file": path} or {"file": path}, by its grid: a mask of the worker's form, to name in a job's mask or
        region, with "feather", "dilate", "time" and the other modifiers beside it. The file is in your folder's
        handed/, named by its contents.

    Example:
        >>> heat = attention_map(take, "the man", 5)
        >>> job({"kind": "repair", "source": take.id, "start": 5, "mask": {**mask_file(take, heat > 0.5),
        ...      "feather": 1}})
    """
    shape = tuple(_traj(video)["video"].shape)
    m = np.asarray(mask)
    latent_grid, token_grid = shape[1:], (shape[1], shape[2] // 2, shape[3] // 2)
    key = {latent_grid: "latent_file", token_grid: "file"}.get(tuple(m.shape))
    if key is None:
        raise EditError(f"a mask of {job_of(video)} is [latent frames, rows, columns] on its latent grid "
                        f"{list(latent_grid)} or its token grid {list(token_grid)}, not {list(m.shape)}")
    return {key: _handed("mask", m != 0)}


def state_file(video, state):
    """Hand a latent state you made back as a file a job starts from (`state` in a repair's spec, or a branch's from
    the take): the worker takes it in place of the state entering the job's start, every cell the job holds still
    held on the take.

    A branch starts from the state its take keeps, latent(take, start), so that state unchanged is the same start. A
    repair starts from its source's finished latent noised back in float32: with s = np.float32(sigma) (trajectory's
    sigma at the start), (1 - s) * latent(source, part="video") + s * latent(source, part="eps"). Handed back, that
    state renders the same job bit for bit; the kept float16 state only comes near.

    Args:
        video: the take the state is of (a Take, a Run or a job id).
        state: a float array of the latent's shape (trajectory(video)["latent"]), every value finite: e.g. latent(take,
            3) changed by your own operation.

    Returns:
        {"file": path}, the job's "state"; the file is in your folder's handed/, named by its contents.

    Example:
        >>> x = latent(take, 3)
        >>> x[:, :, 10:20, 30:40] = latent(take, part="eps")[:, :, 10:20, 30:40]
        >>> job({"kind": "branch", "source": take.id, "start": 3, "state": state_file(take, x)})
    """
    shape = tuple(_traj(video)["video"].shape)
    x = np.asarray(state)
    if x.shape != shape:
        raise EditError(f"a state of {job_of(video)} is {list(shape)} (trajectory()[\"latent\"]), not {list(x.shape)}")
    if not np.issubdtype(x.dtype, np.floating):
        raise EditError(f"a state holds floats, not {x.dtype}")
    if not np.isfinite(x).all():
        raise EditError("the state holds NaN or inf")
    return {"file": _handed("state", x.astype(np.float32))}
