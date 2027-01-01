# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Mask resolution, geometry, validation and persistence."""
import json
import os
from collections.abc import Mapping
from freedirector.vision import maskspec
from freedirector.runtime.env import ENV
from freedirector.harness import client
from freedirector.harness import schema as S
from freedirector.harness.registry import ToolError, tool, validate
from freedirector.harness.timing import stage
from freedirector.harness import tools as T


# ---- masks --------------------------------------------------------------------------------------

# Bump this value whenever region_masks changes its output for the same options.
MASKS_BUILT = "a latent frame pools the video frames it decodes; temporal growth stays in within"


def _resolve(spec, source, dry_run, notes, *, pixels=False):
    """The mask spec, checked (its form, freedirector.vision.maskspec, and every mask against the mask schema), with
    each {"detector": {...}} leaf replaced by the mask file it makes (freedirector.vision.regions on the source's
    video, cached by its options). A detector with protect or minus objects also writes their cells
    (<file>_guard.pt): they join the spec's protect, so a region's feather never reaches them; a minus's
    second mask is taken away, so its guard holds nothing. One object's points (a union's detectors of one
    query, shot and protect words) join theirs less the points' own cells: a point's protect word may name
    another point's object (two bystanders under "young man"), which its guard would hold in the take."""
    errors = maskspec.problems(spec)
    if errors:
        raise ToolError("; ".join(errors))
    guards = []
    out = _resolve_node(spec, source, dry_run, notes, guards, "mask", pixels=pixels)
    if guards:
        out["protect"] = _one(([out["protect"]] if "protect" in out else []) + guards)
    return out


def _one(masks):
    return masks[0] if len(masks) == 1 else {"union": masks}


def _points_guards(parts, resolved, guards):
    """A union's guards, those of each object's points (its detectors of one query, shot and protect or minus words,
    two files or more) joined as one: their guards less their own cells."""
    points = {}
    for part, done in zip(parts, resolved):
        d = part.get("detector")
        if d and (d.get("protect") or d.get("minus")):
            key = json.dumps([d.get(k) for k in ("query", "within", "protect", "minus")])
            file = {k: v for k, v in done.items() if k in ("file", "latent_file")}
            if file not in points.setdefault(key, []):
                points[key].append(file)
    out = list(guards)
    for files in points.values():
        if len(files) > 1:
            theirs = [{k: v[:-3] + "_guard.pt" for k, v in f.items()} for f in files]
            at = min(out.index(g) for g in theirs)
            out = [g for g in out if g not in theirs]
            out.insert(at, {"minus": [_one(theirs), _one(files)]})
    return out


def _resolve_node(spec, source, dry_run, notes, guards, where, *, pixels=False):
    """_resolve below the top: `guards` collects the guard files (None where they do not count: in
    protect, in a minus's second mask and in k-means' overlap)."""
    errors = validate(spec, S.MASK, where)
    if errors:
        raise ToolError("; ".join(errors))
    if "detector" in spec:
        opt = spec["detector"]
        video = client.video(opt.get("video") or source)
        if not os.path.exists(video) and not dry_run:
            raise ToolError(f"detector mask: no video at {video}")
        stamp = os.path.getmtime(video) if os.path.exists(video) else None
        opts = {k: v for k, v in opt.items() if k != "video"}
        # Separate mask caches by segmenter and by the semantics of near and protect.
        # MASKS_BUILT lets incompatible mask changes invalidate old results.
        made = ([video, stamp, opts] + ([ENV.SEGMENTER.value] if ENV.SEGMENTER.value != "sam2.1" else [])
                + (["near holds the point"] if opts.get("near") else [])
                + (["protect spares the object where it was picked"] if opts.get("protect") else []) + [T.MASKS_BUILT])
        if opts.get("hue") and opts["hue"][0] > opts["hue"][1]:
            made.append("circular hue")
        path = os.path.join(client.OUT, "masks", f"{T._slug(opt['query'])}_{T._digest(made)}.pt")
        # Only a direct track measurement needs the sidecar. A cached grid is still usable offline.
        if not os.path.exists(path) or (pixels and not dry_run and not os.path.isfile(path[:-3] + "_px.npz")
                                        and T._device() is not None):
            if dry_run:
                notes.append({"detector": {"video": video, "out": path, **opts}})
            else:
                from freedirector.vision import regions
                with stage("detector_mask"):
                    notes.append({"detector": regions.make(T._perception(), video, T._writable(path),
                                                           _stage=stage, **opts)})
        key = "latent_file" if opt.get("grid") == "latent" else "file"
        if guards is not None and (opt.get("protect") or opt.get("minus")):
            guards.append({key: path[:-3] + "_guard.pt"})
        out = {key: path, **{k: v for k, v in spec.items() if k != "detector"}}
    else:
        out = dict(spec)
    for key in ("union", "intersect", "minus"):
        if key in spec:
            mine = None if guards is None else []
            out[key] = [_resolve_node(s, source, dry_run, notes, None if key == "minus" and i else mine,
                                      f"{where}.{key}[{i}]") for i, s in enumerate(spec[key])]
            if mine:
                guards += _points_guards(spec[key], out[key], mine) if key == "union" else mine
    if "protect" in spec:
        out["protect"] = _resolve_node(spec["protect"], source, dry_run, notes, None, f"{where}.protect")
    if "kmeans" in spec and "overlap" in spec["kmeans"]:
        out["kmeans"] = dict(spec["kmeans"], overlap=_resolve_node(spec["kmeans"]["overlap"], source, dry_run, notes,
                                                                   None, f"{where}.kmeans.overlap"))
    return out


def _check_margin(margin):
    if margin and ("grow" in margin) == ("mask" in margin):
        raise ToolError("a margin takes grow (a band all round the region) or mask (a band of your drawing), "
                        "one of the two")


def _resolve_items(items, keys, source, dry_run, notes):
    """Ops or steering entries with their mask-valued keys resolved."""
    if not items:
        return None
    out = []
    for item in items:
        resolved = {k: T._resolve(v, source, dry_run, notes) if k in keys else v for k, v in item.items()}
        if item.get("type") == "reference":
            if not dry_run:
                T._finished(item["donor"])
            if "donor_mask" in item:
                resolved["donor_mask"] = T._resolve(item["donor_mask"], item["donor"], dry_run, notes)
        out.append(resolved)
    return out


def _uses(spec, key):
    if isinstance(spec, dict):
        return key in spec or any(_uses(v, key) for v in spec.values())
    if isinstance(spec, list):
        return any(_uses(v, key) for v in spec)
    return False


class _LazyTraj(Mapping):
    """A job's traj.pt, loaded on first use (box and file masks never need it)."""

    def __init__(self, job_id):
        self.job_id, self._traj = job_id, None

    def _load(self):
        if self._traj is None:
            from freedirector.worker import load_traj
            self._traj = load_traj(self.job_id)
        return self._traj

    def __getitem__(self, key):
        return self._load()[key]

    def __iter__(self):
        return iter(self._load())

    def __len__(self):
        return len(self._load())


def _canvas(job_id):
    """The canvas (width, height, frames) of a finished job, from its record or its source's."""
    seen = set()
    while job_id and job_id not in seen:
        seen.add(job_id)
        rec = T._finished(job_id)
        if "canvas" in rec:
            return rec["canvas"]
        job_id = rec["job"].get("source")
    raise ToolError("no canvas recorded")


def working_canvas(source):
    """Return the authoritative working canvas [width, height, frames] from the job record
    (following inherited source records), or None when unavailable."""
    if not isinstance(source, str) or not client.ID.fullmatch(source):
        return None
    key, seen = source, set()
    while isinstance(key, str) and client.ID.fullmatch(key) and key not in seen:
        seen.add(key)
        rec = client.record(key)
        if not isinstance(rec, dict):
            break
        canvas = rec.get("canvas")
        if (isinstance(canvas, (list, tuple)) and len(canvas) == 3
                and all(type(v) is int and v > 0 for v in canvas)):
            return list(canvas)
        spec = rec.get("job")
        key = spec.get("source") if isinstance(spec, dict) else None
    return None


def working_frames(source, folder=None):
    """Return the authoritative working canvas frame count from the job record (following inherited
    source records) or an existing import span's arguments.frames, or None when unavailable.
    Never reads a delivery trim or survey."""
    if not isinstance(source, str) or not client.ID.fullmatch(source):
        return None
    canvas = working_canvas(source)
    if canvas is not None:
        return canvas[2]
    if folder is not None:
        path = os.path.join(str(folder), "spans", f"{source}.json")
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    plan = json.load(f)
            except (OSError, ValueError):
                plan = None
            if isinstance(plan, dict):
                arguments = plan.get("arguments")
                frames = arguments.get("frames") if isinstance(arguments, dict) else None
                if type(frames) is int and frames > 0:
                    return frames
    return None


def _masks(source):
    """The worker's mask evaluator on `source`'s grid: (Masks, trajectory, canvas)."""
    from freedirector.inference import sampler
    from freedirector.worker import Masks
    gpu = T._device()
    masks = Masks(gpu[0] if gpu else "cpu")
    src = _LazyTraj(source)
    masks.traj_cache = {source: src}
    return masks, src, sampler.canvas(*T._canvas(source))


def _evaluate(spec, source):
    """Token mask [F, h, w] of a resolved spec on `source`'s grid, as the worker computes it."""
    masks, src, cv = T._masks(source)
    return masks.mask(spec, source, src, cv)


def _coverage(tok, frames=None):
    """A mask's share of the frame (mean, per latent frame to 3 significant digits, so a frame holding a cell is
    never 0) and, where it has cells, its horizontal extent x_range (0 = left edge, 1 = right edge, compare detect's
    boxes) and with `frames` its seconds span_s."""
    per = tok.float().flatten(1).mean(1).tolist()
    out = {"mean": round(float(tok.float().mean()), 4), "min": round(min(per), 4), "max": round(max(per), 4),
           "grid": list(tok.shape), "per_frame": [float(f"{p:.3g}") for p in per]}
    on = tok.flatten(1).any(1).nonzero().flatten().tolist()
    if on:
        cols = tok[on].any(0).any(0).nonzero().flatten()
        out["x_range"] = [round(int(cols.min()) / tok.shape[2], 3), round((int(cols.max()) + 1) / tok.shape[2], 3)]
        if frames:
            times = T._latent_times(tok.shape[0], frames)
            out["span_s"] = [times[on[0]], times[on[-1]]]
    return out


def _files(spec):
    if isinstance(spec, dict):
        return [v for k, v in spec.items() if k in ("file", "latent_file")] + [f for v in spec.values() for f in _files(v)]
    return [f for v in spec for f in _files(v)] if isinstance(spec, list) else []


def _mask_size(spec, source, supports=None):
    """A dry run's size of a resolved mask: its coverage and the share of the frame a branch with it
    re-renders, as make_mask reports them; or why it is not known yet."""
    if client.record(source) is None:
        return {"unknown": f"source {source} is {client.status(source)}"}
    missing = [f for f in _files(spec) if not os.path.exists(f)]
    if missing:
        return {"unknown": f"the detector makes {', '.join(missing)} on a real run"}
    if _uses(spec, "kmeans") and T._device() is None:
        return {"unknown": "k-means masks need a GPU here"}
    masks, src, cv = T._masks(source)
    m, _ = masks.grid_mask(spec, source, src, cv)
    weights, tokens = masks.rendered(spec, source, src, cv)
    if supports is not None:
        supports.append((weights > 0).cpu().numpy())
    return {"coverage": round(float(m.float().mean()), 4),
            "re_rendered": round(float(tokens.float().mean()), 4)}


def _overlay(tok, video_path, out_path, count=6, *, frames=None):
    """The mask tinted over `count` frames of the video, side by side: frames spread over the latent frames where
    it has cells (all of the video if it has none), each titled with its time and cells."""
    import numpy as np
    from PIL import Image
    from freedirector.codecs import viz
    if frames is None:
        frames = viz.read_video(video_path)
    f = tok.shape[0]
    groups = viz.latent_frames(len(frames), f)
    size = (320, round(320 * frames.shape[1] / frames.shape[2]))
    on = tok.flatten(1).any(1).nonzero().flatten().numpy()
    picks = on[np.linspace(0, len(on) - 1, count).round().astype(int)] if len(on) else np.linspace(0, f - 1, count)
    tiles = []
    for t in sorted({int(round(p)) for p in picks}):
        i = groups[t][len(groups[t]) // 2]
        tiles.append(viz.panel(viz.mask_frame(frames[i], tok[t].numpy()), f"{i / T.FPS:.2f} s, {int(tok[t].sum())} cells",
                               size))
    Image.fromarray(np.concatenate(tiles, 1)).save(T._writable(out_path))
    return out_path


# ---- masks --------------------------------------------------------------------------------------

@tool("make_mask", "mask", """
Build and check a mask on a finished take before an edit uses it. Detector leaves ({"detector": {...}})
run Grounding DINO + """ + S.SAM + """ (on a GPU) and become mask files; the whole spec is then evaluated exactly as
the worker will, saved as a file on its grid (latent if a latent_file is in it, else token), and drawn
over six frames. Returns `spec` (the resolved spec, for branch / repair / latent_edit), `file_spec` (the
same region frozen as a file), the coverage per latent frame, `re_rendered` (the share of the frame a
branch or repair with `spec` re-renders: the mask feathered by `feather` latent cells, default 1, less the
`protect` cells; the job records it as its editable_fraction) and the overlay image (the region tinted magenta
with its outline over six frames where it has cells, each titled with its time and cells). A re-rendered region
about 5-15% of the frame keeps the edit local; attention masks of diffusely read phrases can cover half
the frame. feather and protect only shape the re-rendered region and are kept in both specs. `warnings` names a
detector query of several objects without all, pick or near (one_box), as branch does. A single tracked detector
on the source returns `tracked_pixels` when available, a packed full-video .npz before pooling, dilation or
feathering. Use this path for pixel contours or guards. On the latent grid it also reports track_window
[first,end) in job frames. Use file_spec for grid edits. k-means masks need a GPU
here; without one the worker evaluates them (maskview) and only their mean coverage is returned.""", dict(
    source={**S.JOB, "description": "the finished take the mask is for"},
    mask={**S.MASK, "description": "the mask to build: " + S.MASK["description"]},
    name={"type": "string", "description": "file prefix (default derived from the spec). The measured grid "
          "determines the suffix. Reuse the returned file_spec. A dry run reports only the file_prefix."},
    overlay={"type": "boolean", "description": "draw the overlay image (default true)"},
    worker={"type": "string", "description": "worker for k-means masks without a local GPU"}),
      required=["source", "mask"])
def make_mask(source, mask, name=None, overlay=True, worker=None, dry_run=False):
    notes = []
    warned = [{"code": code, "message": msg} for code, msg in T._warnings({"name": "mask", "mask": mask})]
    done = lambda res: T._with_notes({**res, "warnings": warned} if warned else res, notes)
    detector = mask.get("detector", {})
    source_track = (detector.get("track", False) and set(mask) <= {"detector", "time", "feather"}
                    and ("time" not in mask or mask["time"] == detector.get("within"))
                    and client.video(detector.get("video") or source) == client.video(source))
    spec = T._resolve(mask, source, dry_run, notes, pixels=source_track)
    name = name or f"mask_{T._slug(source)}_{T._digest(spec)}"
    if not client.ID.fullmatch(name):
        raise ToolError(f"mask name {name!r}: use letters, digits, _ . -")
    prefix = os.path.join(client.OUT, "masks", name)
    region_keys = {k: spec[k] for k in ("feather", "protect") if k in spec}
    if dry_run:
        return done({"dry_run": True, "source": source, "spec": spec, "file_prefix": prefix,
                     "mask_size": T._mask_size(spec, source)})
    import torch
    if _uses(spec, "kmeans") and not torch.cuda.is_available():
        res = T._submit(T._job("maskview", None, source=source, masks={name: spec}, k=spec.get("kmeans", {}).get("k", 6)),
                      worker, True, 1800, False)
        return done({"source": source, "spec": spec, "coverage": {"mean": res["record"][f"fraction_{name}"]},
                     "overlay": os.path.join(res["dir"], f"mask_{name}.png"), "evaluated_by": res["job"]})
    masks, src, cv = T._masks(source)
    m, fine = masks.grid_mask(spec, source, src, cv)
    re_rendered = round(float(masks.rendered(spec, source, src, cv)[1].float().mean()), 4)
    # Worker jobs refer to frozen grids by path. A new measurement must not
    # change an earlier queued edit or inherit the earlier render's cache key.
    from freedirector.harness.rendering.placements import _identity
    grid = m.contiguous().cpu()
    path = f"{prefix}_{T._digest([source, _identity(grid)], 32)}" + ("_lat.pt" if fine else ".pt")
    with client.atomic_output(path) as temp:
        torch.save(grid, temp)
    res = {"source": source, "spec": spec, "file_spec": {"latent_file" if fine else "file": path, **region_keys},
           "coverage": _coverage(m, cv.frames),
           "re_rendered": re_rendered}
    if source_track:
        # The sidecar belongs to the resolved leaf, never the frozen grid or a composite.
        leaf = spec.get("latent_file") or spec.get("file")
        if leaf and os.path.isfile(pixels := leaf[:-3] + "_px.npz"):
            res["tracked_pixels"] = pixels
        else:
            notes.append({"detector": "Grid only. Rerun make_mask with the detector available for tracked_pixels."})
        if fine and spec.get("latent_file"):
            from freedirector.vision import regions
            res["track_window"] = list(regions.frame_span(detector.get("within"), cv.frames))
    if overlay:
        with stage("mask_overlay"):
            res["overlay"] = _overlay(m, client.video(source), path[:-3] + ".png")
    return done(res)
