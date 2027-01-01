# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Plan disjoint registered edits against one immutable parent and one entry state."""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from freedirector.film import phrase_problem, unique_phrase
from freedirector.film import anchor_frames
from freedirector.film.actions import _box, _rect, _working_end, track
from freedirector.film.guides import _groups, group_map, guarded_region
from freedirector.film.patch import _edge_samples, _mask, boxes, select
from freedirector.film.plate import digest, median_plate, native, reference, transfer
from freedirector.harness import client
from freedirector.harness.rendering.placements import _canvas_of, _cells, _entry, _observations, _save
from freedirector.harness.registry import ToolError


def _series(item, key, ids, default):
    values = item.get(key, [default]*len(ids))
    if len(values) != len(ids):
        raise ToolError(f"give one {key} value for each group {ids}")
    return values


def _support(source, p, canvas, groups, ids, first, end, guard):
    w, h, _ = canvas
    active = torch.zeros_like(guard)
    active[ids] = True
    missed = []
    box = p.get("box")
    if (box and "boxes" in p or not (box or p.get("boxes") or p.get("region"))
            or (p.get("follow") or "anchors" in p) and not box):
        raise ToolError("use a box, per-frame boxes or region. Tracking needs an initial box")
    if p.get("follow") or "anchors" in p:
        observed, missed = track(source, canvas, first, end, box, p.get("anchors", ()))
    else:
        path = p.get("boxes", [box or [0, 0, 1, 1]]*(end-first))
        if len(path) != end-first:
            raise ToolError("supply one target box for every decoded frame in the region")
        observed = np.stack([_rect(b, w, h) for b in path])
    active &= boxes(canvas, groups, ids, first, observed, 0)
    targets = []
    for t in ids:
        rows = np.clip(np.array(groups[t])-first, 0, end-first-1)
        targets.append(_box(observed[rows].mean(0), w, h))
    if "region" in p:
        active &= _cells(source, p["region"])
    if "protect" in p:
        guard = guard | _cells(source, p["protect"])
    if "attention" in p or "protect_pixels" in p:
        block, heat = _observations(source, p.get("protect_pixels"), p.get("attention"))
        core = _cells(source, p["core"]) if "core" in p else None
        active, veto = guarded_region(active, block, pad=p.get("pad", 0), attention=heat,
                                      core=core, threshold=p.get("threshold", .05), return_veto=True)
        guard = guard | veto
    active &= ~guard
    if not active.any():
        raise ToolError("no visible cells after protection")
    return active, targets, missed, guard


def _sample(z, cells, dst, crop, mirror=False, degrees=0., sag=0., offset=(0, 0), fit="center"):
    """Inverse registration around the measured center. Sag is a quadratic drop toward both ends.

    With bounds fitting, rotate the axes before scaling the donor crop onto the destination.
    For a quarter turn a portrait crop can fill a landscape destination without stretching its
    short side across the long side. Occluders never change the scale.
    """
    h, w = cells.shape
    left, top, right, bottom = dst
    x0, y0, x1, y1 = crop
    if mirror:
        x0, x1 = x1, x0
    y, x = torch.meshgrid(torch.arange(h)+.5, torch.arange(w)+.5, indexing="ij")
    x = x - w*(left+right)/2 + offset[0]/16
    y = y - h*(top+bottom)/2 + offset[1]/16
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    width, height = w*(right-left), h*(bottom-top)
    if fit == "bounds":
        width, height = abs(c)*width + abs(s)*height, abs(s)*width + abs(c)*height
    u = (c*x+s*y)/width
    v = (c*y-s*x-sag*(2*u)**2/16)/height
    grid = torch.stack((x0+x1-1+2*u*(x1-x0), y0+y1-1+2*v*(y1-y0)), -1)
    if not degrees and not sag and not any(offset):
        grid = _edge_samples(grid, dst, (x0, y0, x1, y1))
    points = grid[cells]
    if (points.abs() > 1).any():
        lo, hi = (points.amin(0)+1)/2, (points.amax(0)+1)/2
        bounds = [round(float(v), 4) for v in (*lo, *hi)]
        tip = ('For a rotated crop try fit="bounds". ' if degrees and fit == "center" else "")
        raise ToolError(f"registration samples outside the donor at {bounds} (xyxy in 0..1). "
                        f"{tip}Reduce offsets or narrow the donor crop and preview again.")
    return F.grid_sample(z[None].float(), grid[None], padding_mode="border", align_corners=False)[0]


def _guides(p, z, mappings, ids, active, targets):
    out = z.clone()
    used = []
    guides = p["guides"]
    total = np.zeros(len(ids))
    for g, mapping in zip(guides, mappings, strict=True):
        if "weight" in g and "weights" in g or "box" in g and "boxes" in g:
            raise ToolError("choose one weight or weights, and one crop or boxes per guide")
        job = g["job"]
        w, h, _ = _canvas_of(job)
        donor = client.trajectory(job)["video"]
        residual = "base" in g
        if residual:
            if _canvas_of(g["base"]) != _canvas_of(job) or native(job)[0]["id"] != native(g["base"])[0]["id"]:
                raise ToolError("register a difference against a base on the same import")
            donor = donor.float() - client.trajectory(g["base"])["video"].float()
        weights = _series(g, "weights", ids, g.get("weight", 1/len(guides)))
        if not residual:
            total += weights
            if np.any(total > 1+1e-6):
                raise ToolError("absolute guide weights exceed one in a group")
        angles = ([g["degrees"]] * len(ids) if isinstance(g.get("degrees"), (int, float))
                  else _series(g, "degrees", ids, 0.))
        bends = _series(g, "sag", ids, 0.)
        crops = _series(g, "boxes", ids, g.get("box", targets[0]))
        for j, (t, k) in enumerate(zip(ids, mapping, strict=True)):
            _rect(crops[j], w, h)
            cells = active[t]
            if weights[j] and cells.any():
                try:
                    sample = _sample(donor[:, k], cells, targets[j], crops[j], g.get("mirror"), angles[j],
                                     bends[j], fit=g.get("fit", "center"))
                except ToolError as error:
                    raise ToolError(f"{p['name']} guide {job} at group {t}: {error}") from error
                delta = sample if residual else sample-z[:, t]
                out[:, t, cells] += weights[j]*delta[:, cells]
        used.append(dict(g, groups=mapping, weights=weights, crops=crops, mirror=g.get("mirror", False),
                         sha256=digest(Path(client.job_dir(job), "traj.pt"))))
    return out, used


def _warp(p, z, ids, active, targets):
    out = z.clone()
    weights = _series(p, "weights", ids, 1.)
    offsets = _series(p, "offsets", ids, None)
    for t, dst, shift, mix in zip(ids, targets, offsets, weights, strict=True):
        sample = _sample(z[:, t], active[t], dst, dst, offset=shift)
        if "radius" in p:
            x = (torch.arange(z.shape[-1])+.5)*16
            distance = x-8*z.shape[-1]*(dst[0]+dst[2])
            mix = mix*torch.exp(-.5*(distance/p["radius"])**2)
        out[:, t] += mix*(sample-z[:, t])
    return out, weights


def _options(p):
    kind = p["kind"]
    allowed = dict(guide={"guides", "attenuate", "attenuation"}, warp={"offsets", "weights", "radius"},
                   redraw=set(), plate={"donor"}, reset={"donor"}, median={"offsets", "hidden", "strip"})
    excluded = set.union(*allowed.values()) - allowed[kind]
    if kind in ("plate", "median", "reset"):
        excluded.update(("seed", "biases"))
    if "attention" not in p:
        excluded.update(("core", "threshold"))
    if "protect_pixels" not in p:
        excluded.add("pad")
    need = dict(guide="guides", reset="donor", plate="donor", warp="offsets").get(kind)
    if need and need not in p:
        raise ToolError(f"{kind} needs {need}")
    if "attenuation" in p and "attenuate" not in p:
        raise ToolError("attenuation requires an attenuate mask")
    if excluded & p.keys():
        raise ToolError(f"{kind} cannot use {sorted(excluded & p.keys())}")


def _schedules(q, groups, boundary, end):
    """Surface incompatible intervals and guide schedules together, before any tracking or writing."""
    problems, schedules, seen = [], [], set()
    for p in q["regions"]:
        name = p["name"]
        first, stop = p.get("first", q["first"]), p.get("end", end)
        try:
            _options(p)
            if not name.strip() or name in seen or not q["first"] <= first < stop <= end:
                raise ToolError("use unique names and intervals inside the pass")
            seen.add(name)
            if p.get("anchors"):
                anchor_frames(first, stop, p["anchors"])
            working = _working_end(q["source"], groups, stop) if boundary == "parent" else stop
            ids = select(groups, first, working, boundary)
        except ToolError as error:
            problems.append(f"{name}: {error}")
            continue
        mappings = []
        for i, guide in enumerate(p.get("guides", [])):
            try:
                frames = _canvas_of(guide["job"])[2]
                mappings.append(group_map(guide, groups, ids, _groups(frames), same_time=True))
                for key in ("weights", "boxes", "sag", "degrees"):
                    if isinstance(guide.get(key), list):
                        _series(guide, key, ids, None)
            except ToolError as error:
                problems.append(f"{name} guide {i}: {error}")
        schedules.append((p, first, stop, working, ids, mappings))
    if problems:
        raise ToolError(" ".join(problems))
    return schedules


def _supports(source, canvas, groups, schedules, guard):
    """Check every pair on the protected grid before saving masks or preparing an entry."""
    occupied = torch.zeros_like(guard)
    supports, conflicts = [], []
    for p, first, stop, _, ids, _ in schedules:
        name = p["name"]
        try:
            support = _support(source, p, canvas, groups, ids, first, stop, guard)
        except ToolError as error:
            raise ToolError(f"{name}: {error}") from error
        cells = support[0]
        if (cells & occupied).any():
            # Even when three parts coincide, report all three pairs. One owner per cell loses edges.
            for i, prior in enumerate(supports):
                overlap = cells & prior[0]
                if overlap.any():
                    clashes = torch.where(overlap.flatten(1).any(1))[0].tolist()
                    conflicts.append(dict(earlier=schedules[i][0]["name"], later=name, cells=int(overlap.sum()),
                                          groups=len(clashes),
                                          spans=[[groups[t][0], groups[t][-1]+1] for t in clashes[:4]]))
        supports.append(support)
        occupied |= cells
    if conflicts:
        hit = conflicts[0]
        more = f" and {hit['groups']-4} more" if hit["groups"] > 4 else ""
        pairs = f" {len(conflicts)} conflicting pairs in total." if len(conflicts) > 1 else ""
        raise ToolError(f"{hit['later']} overlaps {hit['cells']} occupied cells of {hit['earlier']} in job "
                        f"frame groups [first,end) {hit['spans']}{more}.{pairs} "
                        "Exclude them with protect or stage separate edits.", conflicts=conflicts)
    return supports


def compose(q, before, canvas, groups, boundary, end):
    source = q["source"]
    start = q["entry"]
    if start is None:
        default = 4 if any("seed" in p for p in q["regions"]) else 6
        start = default + {"strong": -1, "gentle": 1}.get(q["variant"], 0)
    if not start:
        raise ToolError("entry must retain signal. Choose steps 1 through 7")
    if q["record"]:
        from freedirector.harness.tools import _check_phrases, _phrases
        _check_phrases(q["prompt"], _phrases(q["record"]))
    schedules = _schedules(q, groups, boundary, end)
    guard = (_cells(source, q["protect"]) if q["protect"]
             else torch.zeros_like(before["video"][0], dtype=torch.bool))
    supports = _supports(source, canvas, groups, schedules, guard)
    _, entry = _entry(source, start)
    state, sigma = entry["x"].float().clone(), entry["sigma"]
    original = before["video"].float()
    held = before["video"].clone()
    plate = torch.zeros_like(original[0], dtype=torch.bool)
    free = torch.zeros_like(plate)
    parts, regions, biases, uncertain = {}, [], [], set()
    labels = torch.zeros_like(plate, dtype=torch.int32) if q["dry_run"] else None
    for schedule, support in zip(schedules, supports, strict=True):
        p, first, stop, working_stop, ids, mappings = schedule
        name, kind = p["name"], p["kind"]
        cells, targets, missed, local_guard = support
        if labels is not None:
            labels[cells] = len(parts)+1
        uncertain.update(missed)
        path = _save("mask", cells)
        detail = dict(p, groups=ids, targets=targets, mask=path, cells=int(cells.sum()),
                      counts=cells[ids].flatten(1).sum(1).tolist())
        if working_stop > stop and cells[ids[-1]].any():
            detail.update(visible_end=stop, padding=working_stop-stop)
        parts[name] = dict(kind=kind, mask=path)
        regions.append(detail)
        if kind in ("plate", "median"):
            if kind == "plate":
                clean, _, info = transfer(source, p["donor"], cells)
            else:
                shifts = _series(p, "offsets", ids, [0, 0])
                obs = {t: [(j, round((x-u)/16), round((y-v)/16)) for j, (x,y) in zip(ids, shifts)]
                       for t, (u,v) in zip(ids, shifts)}
                hidden = _cells(source, p["hidden"]) if "hidden" in p else cells
                # A foreground veto applies at donor coordinates too, even beyond the writable cells.
                clean, known, info = median_plate(before["video"], cells, hidden | local_guard,
                                                  obs, p.get("strip"))
                if (cells & ~known).any():
                    raise ToolError(f"{name} lacks {info['unknown']} visible samples. Add observations or a strip")
            held[:, cells] = clean[:, cells]
            detail.update(info)
            plate |= cells
            continue
        free |= cells
        if kind == "reset":
            _, old = _entry(p["donor"], start)
            if (native(source)[0]["id"] != native(p["donor"])[0]["id"] or old["sigma"] != sigma
                    or old["x"].shape != state.shape):
                raise ToolError("reset needs a matching entry on the same import")
            state[:, cells] = old["x"].float()[:, cells]
            continue
        clean = original
        if kind == "guide":
            clean, detail["guides"] = _guides(p, original, mappings, ids, cells, targets)
            if "attenuate" in p:
                sub = cells & _cells(source, p["attenuate"])
                if not sub.any():
                    raise ToolError("attenuate must intersect the guide")
                attenuation = p.get("attenuation", .5)
                clean[:, sub] = torch.lerp(original[:, sub], clean[:, sub], 1 - attenuation)
                detail.update(attenuated_cells=int(sub.sum()), attenuation=attenuation)
        if kind == "warp":
            clean, detail["weights"] = _warp(p, original, ids, cells, targets)
        noise = before["eps"][:, cells].float()
        if "seed" in p:
            noise = torch.randn(noise.shape, generator=torch.Generator().manual_seed(p["seed"]))
        state[:, cells] = (1-sigma)*clean[:, cells] + sigma*noise
        for bias in p.get("biases", []):
            steps = bias.get("steps", list(range(start, 8)))
            if not unique_phrase(q["prompt"], bias["phrase"]):
                raise ToolError(phrase_problem(q["prompt"], bias["phrase"], name))
            if not steps or min(steps) < start:
                raise ToolError(f"{name} needs bias steps at or after entry {start}")
            if "layers" in bias and bias["layers"][0] > bias["layers"][1]:
                raise ToolError("give increasing bias layers")
            biases.append(dict(bias, region=dict(latent_file=path), steps=steps))
    if not free.any() or not state.isfinite().all():
        raise ToolError("need a finite state and at least one writable region")
    # A pass may allow a wider window than its parts, including a padded group.
    selected = torch.where((free | plate).flatten(1).any(1))[0].tolist()
    details = dict(mode="compose", variant=q["variant"], start=start, boundary=boundary, regions=regions,
                   first=groups[selected[0]][0], end=groups[selected[-1]][-1]+1, biases=biases,
                   cells=int(free.sum()), plate=int(plate.sum()), parent=int((~(free | plate)).sum()))
    if boundary == "parent" and details["end"] > end:
        details.update(visible_end=end, padding=details["end"]-end)
    checks = dict(planned=free, parts=parts, uncertain=sorted(uncertain))
    if labels is not None:
        checks["preview"] = (groups, labels.numpy(), list(parts))
    prepared = source
    if plate.any():
        details["held_mask"] = _save("mask", plate)
        if not q["dry_run"]:
            prepared = reference(source, held, plate, start, details)
            _, carrier = _entry(prepared, start)
            state[:, plate] = carrier["x"].float()[:, plate]
    args = dict(source=prepared, start=start, mask=_mask(free), keep_audio=True, until=8, region_bias=biases,
                extra=dict(state=dict(file=_save("state", state))), start_reason="Register disjoint regions once.")
    return "branch", args, checks, details
