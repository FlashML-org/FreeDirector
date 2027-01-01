# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""One local intervention or an exact hand-off between latent trajectories."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from freedirector.film import phrase_problem, unique_phrase
from freedirector.film.actions import _box, _rect, _working_end, track
from freedirector.film.guides import _groups, group_map
from freedirector.film.plate import digest, median_plate, native, reference, transfer
from freedirector.harness import client
from freedirector.harness.rendering.placements import _cells, _entry, _save
from freedirector.harness.registry import ToolError
from freedirector.harness.tools import _canvas


def select(groups, first, end, boundary):
    if not 0 <= first < end <= groups[-1][-1]+1:
        raise ToolError("span outside the imported take")
    inside = [i for i, g in enumerate(groups) if first <= g[0] and g[-1] < end]
    touched = [i for i, g in enumerate(groups) if first <= g[-1] and g[0] < end]
    if boundary == "patch":
        return touched
    if not inside or (inside != touched and boundary == "exact"):
        reason = "cut splits a group" if boundary == "exact" else "need at least one whole group"
        edges = [i for i in (touched[0], touched[-1]) if i not in inside]
        spans = ", ".join(f"[{groups[i][0]},{groups[i][-1]+1})" for i in dict.fromkeys(edges))
        retained = (f"boundary=parent edits only [{groups[inside[0]][0]},{groups[inside[-1]][-1]+1})"
                    if inside else "boundary=parent leaves this entire interval unchanged")
        raise ToolError(f"{reason} in [{first},{end}). Shared groups {spans}. {retained}. "
                        "Align the interval or preview boundary=patch only if neighbouring frames can change. "
                        "Check both sides of any cut.")
    return inside


def boxes(canvas, groups, ids, first, observed, pad):
    w, h, n = canvas
    support = torch.zeros(len(groups), h//16, w//16, dtype=torch.bool)
    for t in ids:
        for f in groups[t]:
            x, y, a, b = observed[min(len(observed)-1, max(0, f-first))]
            l, u = np.floor([(x-a/2)/16, (y-b/2)/16]).astype(int) - pad
            r, d = np.ceil([(x+a/2)/16, (y+b/2)/16]).astype(int) + pad
            if l < r and u < d:
                support[t, max(0, u):max(0, d), max(0, l):max(0, r)] = True
    return support


def _mask(cells):
    return dict(latent_file=_save("mask", cells), feather=0, protect=dict(latent_file=_save("mask", ~cells)))


def _edge_samples(grid, dst, crop):
    """Resolve a partial edge cell whose centre projects off the donor canvas.

    A rectangle selects all intersecting cells, including those whose centres
    lie just outside it. For an axis that would read off the image, sample at
    the midpoint of the actual intersection on that axis. Leave cells wholly
    outside the destination invalid and keep every valid coordinate unchanged.
    """
    outside = grid.abs() > 1
    if not outside.any():
        return grid
    h, w = grid.shape[:2]
    left, top, right, bottom = dst
    x0, y0, x1, y1 = crop

    def axis(n, start, stop, a, b):
        edges = torch.arange(n+1, dtype=torch.float64, device=grid.device) / n
        lo, hi = edges[:-1].clamp_min(start), edges[1:].clamp_max(stop)
        sample = 2*a - 1 + (lo+hi-2*start)*(b-a)/(stop-start)
        return hi > lo, sample.to(grid.dtype)

    cols, x = axis(w, left, right, x0, x1)
    rows, y = axis(h, top, bottom, y0, y1)
    clipped = torch.stack((x.expand(h, w), y[:, None].expand(h, w)), -1)
    return torch.where(outside & (rows[:, None] & cols)[..., None], clipped, grid)


def _aligned(z, crop, dst, shape, mirror=False):
    """Sample only valid donor coordinates. Both rectangles are normalized."""
    left, top, right, bottom = dst
    x0, y0, x1, y1 = crop
    if mirror:
        x0, x1 = x1, x0
    y, x = torch.meshgrid(*[(torch.arange(n)+.5)/n for n in shape], indexing="ij")
    u = x0 + (x-left)*(x1-x0)/(right-left)
    v = y0 + (y-top)*(y1-y0)/(bottom-top)
    grid = torch.stack((2*u-1, 2*v-1), -1)
    grid = _edge_samples(grid, dst, (x0, y0, x1, y1))
    valid = (grid.abs() <= 1).all(-1)
    return F.grid_sample(z[None].float(), grid[None], align_corners=False, padding_mode="border")[0], valid


def _guide(mode, video, refs, base, groups, ids, active, targets, gain, attenuate, settings, attenuation=.5):
    """The frame map may repeat or skip observations, but never exchange incompatible VAE phases."""
    z = client.trajectory(video)["video"].float()
    clean = z.clone()
    weights = [.6, .2, .2] if len(refs) == 3 else [1/len(refs)]*len(refs)
    used = []
    for j, ref in enumerate(refs):
        name = ref["job"]
        w, h, n = _canvas(name)
        src_groups = _groups(n)
        mapping = group_map(ref, groups, ids, src_groups, same_time=mode == "residual")
        src = client.trajectory(name)["video"]
        if mode == "residual":
            if _canvas(base) != _canvas(name):
                raise ToolError("residual needs the clean base of the same size")
            src = src - client.trajectory(base)["video"]
        crop = ref.get("box", targets[ids[0]])
        _rect(crop, w, h)
        effective = []
        for i, (t, k) in enumerate(zip(ids, mapping, strict=True)):
            region = active[t]
            if not region.any():
                effective.append(0.)
                continue
            if mode == "light":
                a, b, r, d = crop
                part = src[:, k, int(h*b/16):int(np.ceil(h*d/16)), int(w*a/16):int(np.ceil(w*r/16))]
                lamp = part.float().mean((1, 2))[:, None]
                pane = z[:, t, region].mean(1, keepdim=True)
                guide = lamp + .45*(lamp-pane)
                weight = min(.72, .13*(i+1))*gain
                effective.append(weight)
                clean[:, t, region] = torch.lerp(z[:, t, region], guide.expand_as(z[:, t, region]), weight)
                continue
            placed, valid = _aligned(src[:, k], crop, targets[t], region.shape, ref.get("mirror", False))
            if (region & ~valid).any():
                raise ToolError(f"donor leaves the canvas in group {t}. Recenter or shrink the box")
            if mode == "residual":
                change = placed
            elif mode == "texture":
                change = .83*placed - .77*z[:, t]
            else:
                change = placed - z[:, t]
            weight = ref.get("weight", weights[j])*gain
            if mode == "transition" and len(refs) == 2 and "weight" not in ref:
                mix = i/max(1, len(ids)-1)
                weight = gain*(mix if j else 1-mix)
            effective.append(weight)
            clean[:, t, region] += weight*change[:, region]
        constant = effective[0] if len(set(effective)) == 1 else None
        used.append(dict(job=name, groups=mapping, crop=crop, weight=constant, weights=effective,
                         **({"window": ref["window"]} if "window" in ref else {}),
                         mirror=ref.get("mirror", False),
                         digest=digest(Path(client.job_dir(name), "traj.pt"))))
    if attenuate is not None:
        clean[:, attenuate] = torch.lerp(z[:, attenuate], clean[:, attenuate], 1 - attenuation)
        settings.update(attenuated_cells=int(attenuate.sum()), attenuation=attenuation)
    settings.update(references=used, gain=gain, groups=ids, targets=[targets[t] for t in ids])
    return clean


def plan(q):
    source, mode, first, variant = (q[k] for k in ("source", "mode", "first", "variant"))
    native(source)
    w, h, n = canvas = _canvas(source)
    groups = _groups(n)
    if any(not 0 < c < n for c in q["cuts"] or []):
        raise ToolError("expected cuts inside the job")
    for box in (q["contacts"] or []) + ([q["forbidden"]] if q["forbidden"] else []):
        _rect(box, w, h)
    end = n if q["end"] is None else q["end"]
    exact = mode in ("restore", "merge")
    repair = mode in ("fix", "replace")
    boundary = q["boundary"] or ("exact" if exact else "parent")
    working_end = _working_end(source, groups, end) if boundary == "parent" else end
    ids = select(groups, first, working_end, boundary)
    ids_set = set(ids)
    support = torch.zeros(len(groups), h//16, w//16, dtype=torch.bool)
    support[ids] = True
    if q["phrase"] and not unique_phrase(q["prompt"], q["phrase"]):
        raise ToolError(phrase_problem(q["prompt"], q["phrase"], mode))
    before = client.trajectory(source)
    if before["steps"] != 8 or before.get("stop") is not None:
        raise ToolError("use the native eight-step grid")
    if mode == "compose":
        from freedirector.film.regions import compose
        return compose(q, before, canvas, groups, boundary, end)
    box = q["box"]
    checks, uncertain, targets = {}, [], {}
    if box:
        initial = _rect(box, w, h)
        if q["anchors"] or q["follow"]:
            observed, uncertain = track(source, canvas, first, end, box, q["anchors"] or ())
        else:
            observed = np.tile(initial, (end-first, 1))
        pad = {"tight": -1, "wide": 1}.get(variant, 0) + (2 if mode == "replace" else 0)
        support &= boxes(canvas, groups, ids, first, observed, pad)
        for t in ids:
            rows = np.clip(np.array(groups[t])-first, 0, len(observed)-1)
            targets[t] = _box(observed[rows].mean(0), w, h)
    if q["region"]:
        support &= _cells(source, q["region"])
    guard = _cells(source, q["protect"]) if q["protect"] else torch.zeros_like(support)
    support &= ~guard
    if not support.any():
        raise ToolError("nothing visible. Enlarge the box or revise the protection")
    free = support.clone()
    plate = torch.zeros_like(free)
    start = dict(fix=3, replace=3, restore=7, merge=7, refill=6, transfer=4,
                 residual=6, light=5, texture=5, transition=6)[mode]
    if not exact:
        start += {"gentle": 1, "strong": -1}.get(variant, 0)
    details = dict(mode=mode, start=start, variant=variant, first=groups[ids[0]][0], end=groups[ids[-1]][-1]+1,
                   boundary=boundary, shared_frames=sorted(set(range(first, end)) ^ {f for t in ids for f in groups[t]}))
    if working_end > end:
        details.update(visible_end=end, padding=working_end-end)
    donor, base = q["donor"], q["base"]
    clean = before["video"]
    prepared = source
    if exact:
        priority = _cells(source, q["priority"]) if q["priority"] else None
        clean, plate, info = transfer(source, donor, support, base, priority)
        details.update(info, donor=donor, donor_sha256=digest(Path(client.job_dir(donor), "traj.pt")))
        free = _cells(source, q["redraw"]) if q["redraw"] else torch.zeros_like(plate)
        if free[[i for i in range(len(groups)) if i not in ids_set]].any() or (free & (plate | guard)).any():
            raise ToolError("transition repair must be in the interval and clear of the plate and guards")
    elif mode == "refill":
        hidden = _cells(source, q["hidden"]) if q["hidden"] else support
        observations = {}
        shifts = q["offsets"] or [[0, 0]]*len(ids)
        if len(shifts) != len(ids):
            raise ToolError(f"give one measured [dx,dy] per group {ids}, in pixels")
        for t, a in zip(ids, shifts, strict=True):
            observations[t] = [(j, round((x-a[0])/16), round((y-a[1])/16))
                               for j, (x, y) in zip(ids, shifts, strict=True)]
        clean, plate, stats = median_plate(clean, support, hidden | guard, observations, q["strip"])
        details.update(stats, offsets=shifts)
        free &= ~plate
    elif not repair:
        refs = q["references"] or [dict(job=donor)]
        attenuate = None
        if q["attenuate"]:
            attenuate = _cells(source, q["attenuate"]) & free
            if not attenuate.any():
                raise ToolError("attenuate must intersect the writable region")
        gain = {"strong": 1.12, "gentle": .75}.get(variant, 1.)
        clean = _guide(mode, source, refs, base, groups, ids, free, targets, gain, attenuate, details,
                       .5 if q["attenuation"] is None else q["attenuation"])
        if mode == "transfer":
            ref = refs[0]
            first_group = details["references"][0]["groups"][0]
            donor_frames = ref.get("frames") or _groups(_canvas(ref["job"])[2])[first_group]
            checks.update(boxes=[targets.get(t) for t, g in enumerate(groups) for _ in g], reference=ref["job"],
                          reference_frame=donor_frames[0], reference_box=ref.get("box", box))
        if mode == "residual" and q["follow"] and len(observed) > 1:
            a, b = initial[2:]
            checks["motion"] = dict(first=first, anchors=observed[:-1, :2].tolist(), targets=[[0, 0, .36*a, .3*b]],
                                    reference=[0, -b, .45*a, .35*b])
    if q["phrase"] and not free.any():
        raise ToolError("a phrase needs a region to redraw")
    if plate.any():
        details["held_mask"] = _save("mask", plate)
        if not q["dry_run"]:
            prepared = reference(source, clean, plate, start, dict(details))
    if not (free | plate).any():
        raise ToolError("no changed donor cells")
    mask = _mask(free)
    args = dict(source=prepared, start=start, keep_audio=True, mask=mask)
    if not repair:
        _, entry = _entry(prepared, start)
        state = entry["x"].float().clone()
        if free.any():
            sig = entry["sigma"]
            state[:, free] = (1-sig)*clean[:, free] + sig*before["eps"][:, free]
        args.update(extra=dict(state=dict(file=_save("state", state))), until=8,
                    start_reason="Follow the measured reference and hold every other cell.")
    if q["phrase"]:
        args["region_bias"] = [dict(phrase=q["phrase"], region=dict(latent_file=mask["latent_file"]),
                                    inside=4. if mode == "replace" else 3.5, outside=0., steps=list(range(start, 8)))]
    details.update(cells=int(free.sum()), plate=int(plate.sum()), parent=int((~(free | plate)).sum()))
    checks.update(planned=free, uncertain=uncertain)
    return "repair" if repair else "branch", args, checks, details
