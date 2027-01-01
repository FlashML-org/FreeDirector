# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Build branch inputs from measured film tracks. No render or model required."""
import hashlib
import json
import math
import os
import tempfile

from freedirector.vision import maskspec
from freedirector.harness import client
from freedirector.harness.rendering import raw
from freedirector.harness import schema as S
from freedirector.harness.rendering.film import FRAME
from freedirector.harness.registry import ToolError, tool
from freedirector.harness.tools import _canvas, _check_op, _coverage, _masks, _uses, working_canvas


def _check_resolved_mask(spec, where="mask", *, zero_feather=True):
    errors = maskspec.problems(spec, where=where) or list(raw._mask_types(spec, where))
    if errors:
        raise ToolError("; ".join(errors))
    if _uses(spec, "detector") or (zero_feather and spec.get("feather", 0)):
        raise ToolError(f"{where}: resolve detector masks with make_mask and set feather to zero")

NUMBER = {"type": "number"}
POSITIVE = {**NUMBER, "exclusiveMinimum": 0}
FRACTION = {**NUMBER, "minimum": 0, "maximum": 1}
PAIR = {"type": "array", "minItems": 2, "maxItems": 2, "items": NUMBER}
WAYPOINT = dict(type="object", required=["dst_frame", "dx", "dy"], additionalProperties=False,
                properties=dict(dst_frame=FRAME, src_frame=FRAME, dx=NUMBER, dy=NUMBER,
                                pivot={**PAIR, "items": FRACTION}, scale=NUMBER, degrees=NUMBER))


@tool("reference_shot", "observe", """
Prepare mask and state_ops for branch. Whole canvas on decoded frames [first,end) of an H3 take with
the given frame count. Both boundaries must align with complete groups. src_frame is the first donor latent slice.
Check the donor length and branch at a step with signal. No job is queued.""", dict(
    donor=S.JOB, frames=FRAME, first=FRAME, end=FRAME, src_frame=FRAME, gain=FRACTION),
    required=["donor", "frames", "first", "end"])
def reference_shot(donor, frames, first, end, src_frame=0, gain=1., dry_run=False):
    from freedirector.film.guides import reference_shot
    result = reference_shot(donor, frames=frames, first=first, end=end, src_frame=src_frame, gain=gain)
    _check_op(result["state_ops"][0])
    return result


@tool("reference_path", "observe", """
Prepare reference state_ops for branch. Give one waypoint per destination latent slice in increasing
order. Each moves the donor slice (src_frame, overridable per waypoint) by absolute canvas fractions
dx, dy right and down. Optional scale and clockwise degrees act about pivot [x,y] in donor fractions
(default center) before translation. For rotation give aspect = width/height on matching aspect grids.
Use resolved masks. Give branch a separate outer mask limited to the visible destination cells and times.
No interpolation. Default retains destination noise. No job is queued.""", dict(
    donor=S.JOB, src_frame=FRAME, donor_mask=S.MASK, mask=S.MASK, gain=FRACTION, full_state={"type": "boolean"},
    path={"type": "array", "items": WAYPOINT, "minItems": 1}, aspect=NUMBER),
    required=["donor", "donor_mask", "src_frame", "mask", "path"])
def reference_path(donor, donor_mask, src_frame, mask, path, gain=1., full_state=False, aspect=None, dry_run=False):
    from freedirector.film.guides import placement, reference_path
    _check_resolved_mask(donor_mask, "donor_mask", zero_feather=False)
    _check_resolved_mask(mask, "mask", zero_feather=False)
    offsets = [(p["dst_frame"], p["dx"], p["dy"]) for p in path]
    ops = reference_path(donor, donor_mask, src_frame, mask, offsets, gain=gain, full_state=full_state)
    for op, point in zip(ops, path, strict=True):
        op["src_frame"] = point.get("src_frame", src_frame)
        op["affine"] = placement(**{k: v for k, v in point.items() if k not in ("src_frame", "dst_frame")},
                                 aspect=aspect)
        _check_op(op)
    return dict(state_ops=ops)


def _identity(cpu):
    h = hashlib.sha256(str((cpu.dtype, tuple(cpu.shape))).encode())
    h.update(memoryview(cpu.contiguous().numpy()).cast("B"))
    return h.hexdigest()


def _save(kind, tensor):
    """Content-addressed in the harness output tree, so traces also work after moving RUNS."""
    import torch
    cpu = tensor.contiguous().cpu()
    folder = os.path.join(client.OUT, "guides")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{kind}_{_identity(cpu)}.pt")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        torch.save(cpu, os.path.join(tmp, "array.pt"))
        os.replace(os.path.join(tmp, "array.pt"), path)
    return path


def _canvas_of(source):
    if not client.ID.fullmatch(source):
        raise ToolError("give a job id")
    return _canvas(source)


def _cells(source, spec, where="mask"):
    _check_resolved_mask(spec, where)
    masks, src, cv = _masks(source)
    return masks.edit_region(dict(spec, feather=0), source, src, cv).bool().cpu()


def _observations(source, protect_pixels, attention):
    import torch
    width, height, frames = _canvas_of(source)
    if protect_pixels is None:
        block = torch.zeros(1, dtype=torch.bool).expand(frames, height, width)
    elif protect_pixels.endswith(".npz"):
        from freedirector.vision.regions import load_pixels
        block = torch.from_numpy(load_pixels(protect_pixels))
    else:
        from freedirector.worker import load_array
        block = load_array(protect_pixels, "protect_pixels")
    if block.shape != (frames, height, width) or block.dtype != torch.bool:
        raise ToolError("expected Boolean protection on the source grid [frames, height, width]")
    heat = None
    if attention:
        job, steps = attention["job"], attention["steps"]
        if tuple(_canvas_of(job)) != (width, height, frames) or len(set(steps)) != len(steps):
            raise ToolError("attention needs a matching canvas and distinct steps")
        heat = torch.stack([client.recorded_map(job, attention["name"], k).float() for k in steps]).mean(0)
    return block, heat


def _region(keep, frames):
    if not keep.any():
        raise ToolError("no visible cells remain")
    spec = dict(latent_file=_save("mask", keep), feather=0, protect=dict(latent_file=_save("mask", ~keep)))
    return dict(mask=spec, cells=int(keep.sum()), coverage=_coverage(keep, frames))


GUARD = dict(source=S.JOB, pad=FRAME, threshold=FRACTION,
             protect_pixels={"type": "string", "description": "Boolean [frames,height,width] .pt or .npy, or a "
                             "packed .npz from a tracked detector. True vetoes the entire cell on any frame."},
             attention=dict(type="object", additionalProperties=False, required=["job", "name", "steps"],
                            properties=dict(job=S.JOB, name={"type": "string"},
                                            steps={"type": "array", "items": FRAME, "minItems": 1})))
TRACK = {"type": "array", "minItems": 1, "items": {"anyOf": [
    {"type": "null"}, {"type": "array", "items": NUMBER, "minItems": 3, "maxItems": 3}]}}


@tool("sweep_mask", "mask", """
Build a branch mask from one [center x, center y, slope] per decoded frame in canvas pixels.
A null entry holds that entire latent slice. Sweep the ellipse with radii [rx,ry]. Give protect_pixels
and pad in pixels to veto contact. With attention, average the named steps and keep cells above threshold
(default 0.05) after per-slice normalization or inside core_radii. Protection always wins. The returned
mask has zero feather and a protected complement.""", dict(**GUARD, track=TRACK, radii=PAIR, core_radii=PAIR),
    required=["source", "track", "radii"])
def sweep_mask(source, track, radii, core_radii=None, protect_pixels=None, pad=0, attention=None,
                    threshold=0.05, dry_run=False):
    if not client.ID.fullmatch(source):
        raise ToolError("give a job id")
    for label, pair in (("radii", radii), ("core_radii", core_radii)):
        if pair is not None and not all(type(v) in (int, float) and 0 < v < math.inf for v in pair):
            raise ToolError(f"{label}: expected positive finite radii")
    canvas = working_canvas(source)
    if canvas is not None:
        width, height, count = canvas
        if len(track) != count:
            raise ToolError("need one track entry per decoded frame")
        from freedirector.harness.rendering.cinema import _native_groups
        groups = _native_groups(count)
        if groups is not None:
            for group in groups:
                if any(track[i] is None for i in group):
                    continue
                for i in group:
                    cx, cy, slope = track[i]
                    if not (0 <= cx < width and 0 <= cy < height and math.isfinite(slope)):
                        raise ToolError(f"invalid center or slope at frame {i}")
    if dry_run:
        return dict(source=source, frames=len(track), radii=radii)
    from freedirector.film.guides import sweep_mask
    block, heat = _observations(source, protect_pixels, attention)
    keep = sweep_mask(track, block, radii=radii, core_radii=core_radii, pad=pad, attention=heat,
                           threshold=threshold)
    return _region(keep, len(track))


@tool("guarded_region", "mask", """
Apply the sweep_mask visibility and optional recorded attention test to a custom candidate, e.g. a
tracked patch. Give resolved candidate and optional core masks without feather. The core bypasses weak
attention only. Returns a zero-feather branch mask with its complement protected and coverage per slice.""",
    dict(**GUARD, candidate=S.MASK, core=S.MASK), required=["source", "candidate"])
def guarded_region(source, candidate, core=None, protect_pixels=None, pad=0, attention=None, threshold=0.05,
                   dry_run=False):
    if not client.ID.fullmatch(source):
        raise ToolError("give a job id")
    _check_resolved_mask(candidate, "candidate")
    if core is not None:
        _check_resolved_mask(core, "core")
    if dry_run:
        return dict(source=source, candidate=candidate)
    from freedirector.film.guides import guarded_region
    block, heat = _observations(source, protect_pixels, attention)
    keep = guarded_region(_cells(source, candidate, "candidate"), block, pad=pad, attention=heat,
                          core=_cells(source, core, "core") if core else None, threshold=threshold)
    return _region(keep, len(block))


def _entry(source, start):
    take = client.trajectory(source)
    states = take.get("states", ())
    entry = next((s for s in states if s["step"] == start), None)
    if entry is None:
        kept = sorted(s["step"] for s in states)
        raise ToolError(f"{source} has no stored entry at step {start}. Stored steps: {kept}. "
                        "Use a stored step where supported. For a fresh masked redraw on a finished job, "
                        "repair can re-noise the final latent at another step.")
    return take["video"], entry


def _branch(source, start, active, result, reason, parent, restore):
    # A smaller retry needs to remove the earlier treatment across its whole support.
    # Keep the accepted parent elsewhere, including at entry before the worker's first hold.
    if restore:
        if not parent:
            raise ToolError("restore requires a parent")
        active = active | _cells(source, restore)
    if parent:
        if tuple(_canvas_of(source)) != tuple(_canvas_of(parent)):
            raise ToolError("parent canvas mismatch")
        _, base = _entry(source, start)
        _, prior = _entry(parent, start)
        if base["sigma"] != prior["sigma"] or prior["x"].shape != result.shape:
            raise ToolError("parent entry or noise level mismatch")
        result[:, ~active] = prior["x"].float()[:, ~active]
    exact = _region(active, _canvas_of(source)[2])
    return dict(source=parent or source, start=start, start_reason=reason, keep_audio=True,
                mask=exact["mask"], extra=dict(state=dict(file=_save("state", result))))


RETRY = dict(parent={**S.JOB, "description": "accepted branch on the source grid to keep outside the intervention"},
             restore={**S.MASK, "description": "also reopen old support on parent, initializing extra cells from source"})


POSE = dict(type="object", additionalProperties=False, required=["dst_frame", "src_frame", "center", "donor_center"],
            properties=dict(dst_frame=FRAME, src_frame=FRAME, center=PAIR, donor_center=PAIR, slope=NUMBER,
                            donor_slope=NUMBER, ramp=FRACTION))


@tool("warp_entry", "mask", """
Prepare a branch with a registered local warp. Give an exact zero-feather mask from sweep_mask or
guarded_region and one pose per active latent slice, in order. Each pose gives dst_frame, src_frame,
center and donor_center in pixels, optional local slopes and ramp in [0,1]. Align the clean signals
in local coordinates. Bend the sampling grid quadratically by lift at radius from lift_offset, in pixels.
The ramp scales lift and donor mix. Optional donor_lift at donor_radius acts before mixing and donor_scale
multiplies x,y sampling offsets. source_scale_x multiplies the original horizontal sampling offset.
donor_follow adds a fraction of the ramped source lift to the donor sampling height. Keep the stored residual
and all held cells. Add prompt and steering to the returned branch arguments. No job is queued.""", dict(
    source=S.JOB, donor=S.JOB, start=S.STEP, mask=S.MASK, poses={"type": "array", "items": POSE, "minItems": 1},
    mix=FRACTION, lift=NUMBER, radius=POSITIVE, lift_offset=NUMBER, donor_lift=NUMBER,
    donor_radius=POSITIVE, donor_scale={**PAIR, 'items': POSITIVE}, source_scale_x=POSITIVE, donor_follow=NUMBER, **RETRY),
    required=["source", "donor", "start", "mask", "poses", "mix", "lift", "radius"])
def warp_entry(source, donor, start, mask, poses, mix, lift, radius, lift_offset=0., donor_lift=0.,
                     donor_radius=None, donor_scale=(1., 1.), source_scale_x=1., donor_follow=0.,
                     parent=None, restore=None, dry_run=False):
    if start == 0 or not all(client.ID.fullmatch(j) for j in (source, donor)):
        raise ToolError("expected job ids, a step with signal and a zero-feather mask")
    _check_resolved_mask(mask, "mask")
    if parent is not None and not client.ID.fullmatch(parent):
        raise ToolError("parent must be a job id")
    if restore is not None:
        if not parent:
            raise ToolError("restore requires a parent")
        _check_resolved_mask(restore, "restore")
    if dry_run:
        return dict(source=source, donor=donor, start=start, slices=len(poses))
    from freedirector.film.guides import warp_signal
    active = _cells(source, mask, "mask")
    base, entry = _entry(source, start)
    ref = client.trajectory(donor)
    result = warp_signal(entry["x"], entry["sigma"], base, ref["video"], active, poses,
                                   mix=mix, lift=lift, radius=radius, lift_offset=lift_offset, donor_lift=donor_lift,
                                   donor_radius=donor_radius, donor_scale=donor_scale,
                                   source_scale_x=source_scale_x, donor_follow=donor_follow)
    return _branch(source, start, active, result, "Warp the local signal and align the donor.", parent, restore)


@tool("feature_entry", "mask", """
Prepare a branch for thin details from reference_path state_ops on one take. Fit transformed internal
features of the frozen preview model before RGB readout. Use one same-source reference per placement
(count 1, clean signal, zero-feather masks). Place in order, e.g. neighboring wood then reflection then
object. Cover every active slice in the outer mask. Keep destination noise and every held cell.
Default fits separate local ridge inverses for first and predictive slices. Set iterations > 0 for
slower direct optimization instead. ridge regularizes either fit (default 0.002). gain scales the resulting
latent change (default 1). Needs the preview weights on CPU. Add prompt and steering to returned branch
arguments. No job is queued.""", dict(
    source=S.JOB, start=S.STEP, mask=S.MASK, state_ops={"type": "array", "items": S.STATE_OP, "minItems": 1},
    gain=NUMBER, ridge=NUMBER, iterations=FRAME, **RETRY),
    required=["source", "start", "mask", "state_ops"])
def feature_entry(source, start, mask, state_ops, gain=1., ridge=.002, iterations=0, parent=None,
                  restore=None, dry_run=False):
    if start == 0 or not client.ID.fullmatch(source):
        raise ToolError("expected a job id, a step with signal and a zero-feather mask")
    _check_resolved_mask(mask, "mask")
    if parent is not None and not client.ID.fullmatch(parent):
        raise ToolError("parent must be a job id")
    if restore is not None:
        if not parent:
            raise ToolError("restore requires a parent")
        _check_resolved_mask(restore, "restore")
    canvas = working_canvas(source)
    slices = None
    if canvas is not None:
        from freedirector.harness.rendering.cinema import _native_groups
        groups = _native_groups(canvas[2])
        if groups is not None:
            slices = len(groups)
    for idx, op in enumerate(state_ops):
        _check_op(op)
        if (op["type"] != "reference" or op["donor"] != source or op.get("full_state")
                or op.get("count", 1) != 1 or not op.get("mask")):
            raise ToolError("give one same-source clean reference per placement with a destination mask")
        _check_resolved_mask(op["mask"], f"state_ops[{idx}].mask")
        if "donor_mask" in op:
            _check_resolved_mask(op["donor_mask"], f"state_ops[{idx}].donor_mask")
        if slices is not None and max(op["src_frame"], op["dst_frame"]) >= slices:
            raise ToolError("feature slice out of range")
    if dry_run:
        return dict(source=source, start=start, placements=len(state_ops))
    from freedirector.film.features import feature_state
    from freedirector.control.latent_tools import Preview
    cache = {}

    def cells(spec):
        key = json.dumps(spec, sort_keys=True)
        if key not in cache:
            cache[key] = _cells(source, spec)
        return cache[key]

    active = cells(mask)
    transfers = []
    for op in state_ops:
        i, j = op["src_frame"], op["dst_frame"]
        if max(i, j) >= len(active):
            raise ToolError("feature slice out of range")
        donor = cells(op.get("donor_mask", dict(box=[0, 0, 1, 1])))
        transfers.append((i, j, donor[i], cells(op["mask"])[j], op.get("affine", [1, 0, 0, 0, 1, 0]), op.get("gain", 1)))
    base, entry = _entry(source, start)
    info = {}
    result = feature_state(Preview("cpu").model, entry["x"], entry["sigma"], base, active, _canvas_of(source)[2],
                           transfers, gain=gain, ridge=ridge, iterations=iterations, info=info)
    reason = "Fit thin structures in the preview model before readout."
    if info:
        reason += f" Iterative fit on {info['device']}."
        if "fallback" in info:
            reason += f" Switched to CPU ({info['fallback']})."
    return _branch(source, start, active, result, reason, parent, restore)
