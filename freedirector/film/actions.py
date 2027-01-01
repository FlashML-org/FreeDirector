# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Film action planning on the import's frame grid. All guides below act on the latent trajectory."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from freedirector.film import _decoded, anchor_frames
from freedirector.film.guides import _groups
from freedirector.harness import client
from freedirector.harness.rendering.placements import _cells, _region, _save
from freedirector.harness.registry import ToolError, call
from freedirector.harness.tools import _canvas


def _rect(box, w, h):
    x, y, r, b = box
    if not (0 <= x < r <= 1 and 0 <= y < b <= 1 and (r-x)*w >= 8 and (b-y)*h >= 8):
        raise ToolError("give a normalized box at least 8 pixels on each side")
    return np.array([(x+r)*w/2, (y+b)*h/2, (r-x)*w, (b-y)*h])


def _box(rect, w, h):
    x, y, a, b = rect
    return [max(0., (x-a/2)/w), max(0., (y-b/2)/h), min(1., (x+a/2)/w), min(1., (y+b/2)/h)]


def track(source, canvas, first, end, box, anchors=()):
    """Sparse observations override tracking. Otherwise search for the same source template locally,
    allowing slow zoom. Only numeric positions and confidence leave this function."""
    import cv2 as cv
    w, h, _ = canvas
    initial = _rect(box, w, h)
    if anchors:
        times = anchor_frames(first, end, anchors)
        values = np.stack([initial, *(_rect(p["box"], w, h) for p in anchors)])
        return np.stack([np.interp(np.arange(first, end), times, col) for col in values.T], axis=1), []
    # A prepared preview and its submission can be separate CLI processes. Only share
    # numeric template observations. Anchors above always take precedence.
    video = client.video(source)
    try:
        with open(video, "rb") as media:
            digest = hashlib.file_digest(media, "sha256").hexdigest()
    except OSError:
        return _match(video, canvas, first, end, initial)
    key = json.dumps(["template-v1", cv.__version__, digest, list(canvas), first, end, initial.tolist()])
    path = Path(client.OUT, "tracks", hashlib.sha256(key.encode()).hexdigest() + ".json")
    try:
        rows, missed = json.loads(path.read_text())
        values = np.asarray(rows, dtype=float)
        if (values.shape == (end-first, 4) and np.isfinite(values).all() and (values[:, 2:] > 0).all()
                and isinstance(missed, list) and all(type(i) is int and first <= i < end for i in missed)):
            return values, missed
    except (OSError, TypeError, ValueError, OverflowError):
        pass
    values, missed = _match(video, canvas, first, end, initial)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            pending = Path(tmp, "track.json")
            pending.write_text(json.dumps([values.tolist(), missed]))
            os.replace(pending, path)
    except OSError:
        pass  # A read-only cache must not prevent editing.
    return values, missed


def _match(video, canvas, first, end, initial):
    import cv2 as cv
    x, y, a, b = initial
    template = None
    result, uncertain = [], []
    for i, frame in enumerate(_decoded(video, canvas)):
        if not first <= i < end:
            continue
        image = frame.to_ndarray(format="gray")
        if template is None:
            template = image[round(y-b/2):round(y+b/2), round(x-a/2):round(x+a/2)].copy()
        pad = max(16, round(.3*max(a, b)))
        left, top = max(0, round(x-a/2)-pad), max(0, round(y-b/2)-pad)
        roi = image[top:round(y+b/2)+pad, left:round(x+a/2)+pad]
        candidates = []
        for scale in (1., .98, 1.02):
            tw = max(8, round(a*scale))
            th = max(8, round(tw*initial[3]/initial[2]))
            if tw <= roi.shape[1] and th <= roi.shape[0]:
                pattern = cv.resize(template, (tw, th), interpolation=cv.INTER_LINEAR)
                _, score, _, (dx, dy) = cv.minMaxLoc(cv.matchTemplate(roi, pattern, cv.TM_CCOEFF_NORMED))
                candidates.append((score, (left+dx+tw/2, top+dy+th/2, tw, th)))
        if not candidates or template.std() < 3 or max(candidates)[0] < .45:
            uncertain.append(i)
        else:
            x, y, a, b = max(candidates, key=lambda item: item[0])[1]
        result.append([x, y, a, b])
    if len(uncertain) > .2*(end-first):
        raise ToolError(f"lost subject at frames {uncertain[:8]}. Give anchors on the filmed object through {end-1}")
    return np.array(result), uncertain


def _mask(cells):
    return dict(latent_file=_save("mask", cells), feather=0)


def _working_end(source, groups, end):
    """Complete the last visible group only when all extra samples are recorded import padding."""
    from freedirector.codecs.clip import CHUNK
    from freedirector.harness.rendering.film import _import_record
    n = groups[-1][-1]+1
    if not n-CHUNK < end < n:
        return end
    stop = next((g[-1]+1 for g in reversed(groups) if g[0] < end <= g[-1]), None)
    if stop is None:
        return end
    owner = _import_record(source, dry_run=True)
    if owner and owner.get("tail_frames") == n-end and owner["canvas"][2] == n:
        return stop
    return end


class Plan:
    def __init__(self, source, first, end, protect, *, exact=False):
        self.source = source
        self.canvas = w, h, n = _canvas(source)
        self.groups = _groups(n)
        self.first, self.end = first, n if end is None else end
        if not 0 <= first < self.end <= n:
            raise ToolError(f"choose a frame span inside [0,{n})")
        self.working_end = self.end if exact else _working_end(source, self.groups, self.end)
        self.slices = [t for t, frames in enumerate(self.groups) if first <= frames[0] and frames[-1] < self.working_end]
        if not self.slices:
            raise ToolError("no complete group. Expand the frame span")
        self.xy = torch.meshgrid(torch.arange(w//16)*16+8., torch.arange(h//16)*16+8., indexing="xy")
        self.protect = _cells(source, protect) if protect else None
        self.active = None
        self.boxes = [None]*n
        self.uncertain = []

    def layers(self, *names):
        return {k: torch.zeros(len(self.groups), *self.xy[0].shape, dtype=torch.bool) for k in names}

    def combine(self, layers):
        union = torch.stack(list(layers.values())).any(0)
        if self.protect is not None:
            union &= ~self.protect
        if not union.any():
            raise ToolError("no visible support. Expand the box or shorten the protected range")
        self.active = union
        return union

    def observe(self, box, anchors):
        measurements, self.uncertain = track(self.source, self.canvas, self.first, self.end, box, anchors)
        if self.working_end > self.end:
            measurements = np.pad(measurements, ((0, self.working_end-self.end), (0, 0)), mode="edge")
        samples = {t: measurements[np.array(self.groups[t])-self.first].mean(0) for t in self.slices}
        return measurements, samples


def _warp(plan, box, anchors, reference, reference_frame, reference_box, variant, warp):
    """Track a bounded patch, register a donor and deform its local coordinates."""
    w, h, n = plan.canvas
    observed, samples = plan.observe(box, anchors)
    donor = reference or plan.source
    if tuple(_canvas(donor)) != tuple(plan.canvas):
        raise ToolError("import the reference on the destination grid")
    if reference_frame is not None and not 0 <= reference_frame < n:
        raise ToolError("pick a donor frame inside the reference")
    fixed = next((i for i, g in enumerate(plan.groups) if reference_frame in g), None)
    crop = _rect(reference_box, w, h) if reference_box else None
    area = plan.layers("region")
    X, Y = plan.xy
    poses = []
    factor = .82 if variant == "tight" else 1.
    ramp = min(warp.get("ramp", 1), len(samples))
    for j, (t, (x, y, a, b)) in enumerate(samples.items()):
        cells = ((X-x)/(.5*a*factor)).square() + ((Y-y)/(.5*b*factor)).square() <= 1
        # Keep only full cells inside the observed patch throughout this latent slice.
        for i in plan.groups[t]:
            u, v, width, height = observed[i-plan.first]
            cells &= ((X-u).abs()+8 <= width/2) & ((Y-v).abs()+8 <= height/2)
            plan.boxes[i] = _box((u, v, width, height), w, h)
        if plan.protect is not None:
            cells &= ~plan.protect[t]
        if not cells.any():
            plan.uncertain.extend(plan.groups[t])
            continue
        area["region"][t] = cells
        src = t if fixed is None else fixed
        if fixed is not None and len(plan.groups[fixed]) == 1 and len(plan.groups[t]) > 1:
            src = min(fixed+1, len(plan.groups)-1)
        center = [x, y] if crop is None else list(crop[:2])
        poses.append(dict(src_frame=src, dst_frame=t, center=[x, y], donor_center=center,
                          ramp=min(1., (j+1)/ramp)))
    active = plan.combine(area)
    a, b = observed[0, 2:]
    scale = list(crop[2:]/[a, b]) if crop is not None else [1., 1.]
    strength = {"strong": 1.35, "gentle": .68}.get(variant, 1.)
    return call("warp_entry", dict(
        source=plan.source, donor=donor, start=6, mask=_mask(active), poses=poses,
        mix=min(1., warp.get("mix", 0.)*strength), radius=a*warp["radius"],
        lift=b*warp["lift"]*strength, donor_follow=warp.get("donor_follow", 0.),
        source_scale_x=warp.get("source_scale_x", 1.), donor_scale=scale))


def _carry(plan, box, shift, scale, reference, reference_frame, reference_box, variant):
    w, h, n = plan.canvas
    x,y,a,b = _rect(box, w, h)
    dx,dy,da,db = _rect(reference_box or box, w, h)
    donor = reference or plan.source
    dw, dh, dn = _canvas(donor)
    if (dw,dh) != (w,h):
        raise ToolError("import the reference at the same resolution")
    i = plan.first if reference_frame is None else reference_frame
    if not 0 <= i < dn:
        raise ToolError("donor frame outside the reference")
    src = next(t for t, frames in enumerate(_groups(dn)) if i in frames)
    layers = plan.layers("feature")
    X,Y = plan.xy
    path = []
    for j,t in enumerate(plan.slices):
        f = j/max(1, len(plan.slices)-1)
        u,v = x+shift[0]*w*f, y+shift[1]*h*f
        z = 1 + (scale-1)*f
        pad = 0 if variant == "tight" else 8
        layers["feature"][t] = ((X-u).abs() <= a*z/2+pad) & ((Y-v).abs() <= b*z/2+pad)
        for k in plan.groups[t]:
            plan.boxes[k] = _box((u,v,a*z,b*z), w,h)
        path.append(dict(dst_frame=t, pivot=[dx/w,dy/h], scale=z*min(a/da,b/db), dx=(u-dx)/w, dy=(v-dy)/h))
    mask = _region(plan.combine(layers), n)["mask"]
    ops = call("reference_path", dict(donor=donor, src_frame=src, donor_mask=dict(box=reference_box or box),
               mask=mask, path=path, gain=.78 if variant == "gentle" else 1.))
    return dict(source=plan.source, mask=mask, start=4 if variant == "strong" else 5, keep_audio=True,
                start_reason="Place the reference on the filmed path.", **ops)


def prepare(source, mode, first, end, box, reference, reference_frame, reference_box, scale, shift,
            protect, anchors, warp, variant, *, preview=False):
    plan = Plan(source, first, end, protect, exact=mode == "shot")
    w, h, n = plan.canvas
    checks, detail = {}, {}
    if mode == "warp":
        args = _warp(plan, box, anchors, reference, reference_frame, reference_box, variant, warp)
        detail["warp"] = warp
    elif mode == "carry":
        args = _carry(plan, box, shift, scale, reference, reference_frame, reference_box, variant)
        checks.update(reference=reference or source, reference_frame=first if reference_frame is None else reference_frame,
                      reference_box=reference_box or box)
    elif mode == "shot":
        dw, dh, dn = _canvas(reference)
        if (w,h) != (dw,dh):
            raise ToolError("import the angle on the same canvas")
        donor_groups = _groups(dn)
        starts = [g[0] for g in donor_groups]
        if (reference_frame or 0) not in starts:
            raise ToolError(f"start the donor at a group boundary such as {starts[:6]}")
        offset = starts.index(reference_frame or 0)
        if offset + len(plan.slices) > len(starts):
            raise ToolError("choose a longer donor shot")
        for index, t in enumerate(plan.slices, offset):
            if len(plan.groups[t]) != len(donor_groups[index]):
                raise ToolError(f"shot timing mismatch at group {t}. Align singleton and four-frame groups")
        shot = call("reference_shot", dict(donor=reference, frames=n, first=first, end=plan.end,
                    src_frame=offset, gain=.78 if variant == "gentle" else 1.))
        plan.combine(dict(shot=_cells(source, shot["mask"])))
        start = {"strong": 3, "tight": 6}.get(variant, 4)
        args = dict(source=source, start=start, keep_audio=True,
                    start_reason="Replace a whole angle on group boundaries.", state_ops=shot["state_ops"],
                    mask=_region(plan.active, n)["mask"])
        plan.boxes[first:plan.end] = [[0,0,1,1]]*(plan.end-first)
        checks.update(reference=reference, reference_start=reference_frame or 0, first=first)
    else:
        raise ToolError(f"unsupported reference placement: {mode}")
    if args.get("state_ops"):
        # Prepare a clean reference placement before queueing, just as for warp_entry.
        # These plans deliberately leave the destination noise unchanged.
        from freedirector.inference import sampler
        from freedirector.harness.rendering.placements import _entry
        from freedirector.worker import Masks, Worker
        _, entry = _entry(source, args["start"])
        x = entry["x"].float()
        masks = Masks("cpu")
        for op in args["state_ops"]:
            if op["donor"] != source and op["donor"] not in masks.traj_cache:
                masks.traj_cache[op["donor"]] = client.trajectory(op["donor"])
        state, _, _ = Worker.state_ops(masks, args, client.trajectory(source), sampler.canvas(*plan.canvas), x, entry["sigma"])
        if not torch.equal(state[:, ~plan.active], entry["x"].float()[:, ~plan.active]):
            raise ToolError("reference placement left the planned region")
        args.pop("state_ops")
        args["extra"] = dict(state=dict(file=_save("state", state)))
    checks.update(boxes=plan.boxes, planned=plan.active, uncertain=plan.uncertain)
    if preview:
        checks["preview"] = (plan.groups, plan.active.numpy().astype(np.uint8), [mode])
    detail.update(start=args["start"], cells=int(plan.active.sum()), first=plan.groups[plan.slices[0]][0],
                  end=plan.groups[plan.slices[-1]][-1]+1, variant=variant, mode=mode)
    if plan.working_end > plan.end:
        detail.update(visible_end=plan.end, padding=plan.working_end-plan.end)
    return args, checks, detail
