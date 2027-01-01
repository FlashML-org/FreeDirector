# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Build a branch reference from measured clean observations. The worker still owns the entire decode."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from freedirector.codecs.clip import FPS
from freedirector.film.guides import _groups
from freedirector.harness import client
from freedirector.harness.rendering.film import _import_record, _source_box
from freedirector.harness.rendering.placements import _identity, _save
from freedirector.harness.registry import ToolError
from freedirector.harness.tools import _finished
from freedirector.inference.sampler import noised


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def native(job):
    rec = _import_record(job)
    if not rec or rec["canvas"] != _finished(job)["canvas"]:
        raise ToolError("use an import or a descendant with unchanged geometry")
    spec = rec["job"]
    n = rec["canvas"][2]
    if abs(spec.get("span_s", n/FPS) - n/FPS) > 1e-8:
        raise ToolError("transfer requires a native-speed import")
    if box := _source_box(rec):
        spec = dict(spec, source_box=box)
    return spec, n


def matching_groups(source, donor, indices):
    """A shorter reimport must start on the same master samples and the same VAE phases."""
    a, n = native(source)
    b, m = native(donor)
    if _finished(source)["canvas"][:2] != _finished(donor)["canvas"][:2]:
        raise ToolError("match donor and destination resolution")
    if a.get("source_box") != b.get("source_box"):
        raise ToolError("match donor and destination padding and native source box for an exact transfer")
    if a["id"] != b["id"] and not os.path.samefile(a["path"], b["path"]):
        raise ToolError("use the same master for an exact transfer")
    offset = (b.get("start_s", 0.) - a.get("start_s", 0.))*FPS
    if abs(offset - round(offset)) > 1e-6:
        raise ToolError("subframe offset between imports")
    groups = _groups(n)
    lookup = {tuple(i+round(offset) for i in g): j for j, g in enumerate(_groups(m))}
    mapped = [lookup.get(tuple(groups[i])) for i in indices]
    if any(j is None or i % 5 != j % 5 for i, j in zip(indices, mapped, strict=True)):
        raise ToolError("reimport at a chunk boundary covering the same whole groups and phases")
    return mapped


def transfer(source, donor, selected, base=None, priority=None):
    """An entire interval, or just a sibling's actual changes. Priority is an explicit overlap permit."""
    dst = selected.flatten(1).any(1).nonzero().flatten().tolist()
    src = matching_groups(source, donor, dst)
    parent = client.trajectory(source)["video"]
    clean = parent.clone()
    incoming = client.trajectory(donor)["video"][:, src]
    overlap = torch.zeros_like(selected)
    held = selected.clone()
    if base:
        if native(base)[0]["id"] != native(source)[0]["id"] or native(donor)[0]["id"] != native(base)[0]["id"]:
            raise ToolError("merge requires siblings of the same import")
        for child in (source, donor):
            current, seen = child, set()
            while current != base:
                if current in seen:
                    raise ToolError("cyclic merge ancestry")
                seen.add(current)
                current = _finished(current)["job"].get("source")
                if not current:
                    raise ToolError("both layers must descend from base")
        old = client.trajectory(base)["video"]
        delta = (client.trajectory(donor)["video"] != old).any(0)
        if (delta & ~selected).any():
            raise ToolError("donor changed cells outside the declared merge region")
        held = delta
        overlap = held & (parent != old).any(0)
        if overlap.any() and (priority is None or (overlap & ~priority).any()):
            raise ToolError(f"{int(overlap.sum())} shared cells. Name the foreground with priority or separate the edits")
    clean[:, dst] = torch.where(held[dst][None], incoming, parent[:, dst])
    return clean, held, dict(groups=dst, donor_groups=src, shared=int(overlap.sum()))


def median_plate(video, target, hidden, observations, fallback=None):
    """Same-shot native-cell translations, with no wrap or interpolation. Unknown cells stay free."""
    result = video.clone()
    count = torch.zeros_like(target, dtype=torch.int32)
    filled = torch.zeros_like(target)
    height, width = target.shape[-2:]
    for t in target.flatten(1).any(1).nonzero().flatten().tolist():
        y, x = target[t].nonzero().T
        samples = []
        for src, dx, dy in observations[t]:
            if not 0 <= src < len(target):
                raise ToolError("plate observation outside the take")
            if (src % 5 == 0) != (t % 5 == 0):
                continue
            u, v = x+dx, y+dy
            good = (u >= 0) & (v >= 0) & (u < width) & (v < height)
            u, v = u.clamp(0, width-1), v.clamp(0, height-1)
            good &= ~hidden[src, v, u]
            samples.append(video[:, src, v, u].masked_fill(~good, float("nan")))
            count[t, y, x] += good.int()
        if samples:
            values = torch.stack(samples, -1).sort().values
            k = count[t, y, x].long()
            lo = (k-1).clamp_min(0)//2
            hi = k//2
            cols = torch.arange(len(k))
            mid = (values[:, cols, lo] + values[:, cols, hi])*.5
            result[:, t, y[k > 0], x[k > 0]] = mid[:, k > 0]
        if fallback:
            u = x + fallback
            ok = (count[t, y, x] == 0) & (u >= 0) & (u < width)
            ok &= ~hidden[t, y, u.clamp(0, width-1)]
            result[:, t, y[ok], x[ok]] = video[:, t, y[ok], u[ok]]
            filled[t, y[ok], x[ok]] = True
    return result, (count > 0) | filled, dict(observed=int((count > 0).sum()), strip=int(filled.sum()),
                                              unknown=int((target & (count == 0) & ~filled).sum()))


def _name(spec):
    return "film_plate_" + hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:32]


def reference(source, clean, held, start, provenance):
    """A content-addressed, non-rendering harness input for the worker's ordinary Blend.
    Only the requested plate changes. At entry and beyond it follows the destination noise.
    Keep the real source record reachable, and never overwrite a worker job."""
    if not held.any() or not clean.isfinite().all():
        raise ToolError("the plate needs visible finite observations")
    parent = client.trajectory(source)
    spec = dict(kind="film_plate", source=source, start=start, plate=_save("mask", held),
                signal=_identity(clean[:, held]), provenance=provenance,
                parent_sha256=digest(Path(client.job_dir(source), "traj.pt")))
    name = _name(spec)
    dst = Path(client.job_dir(name))
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=client.JOBS) as tmp:
            states = []
            for s in parent["states"]:
                if s["step"] < start:
                    states.append(s)
                    continue
                x = s["x"].clone()
                z = clean[:, held]
                x[:, held] = noised(z, parent["eps"][:, held], s["sigma"]).to(x)
                x0 = s["x0"].clone()
                x0[:, held] = z.to(x0)
                states.append(dict(s, x=x, x0=x0))
            path = Path(tmp, "traj.pt")
            torch.save(dict(parent, states=states, video=clean, maps={}, map_steps={}), path)
            rec = dict(job=dict(id=name, **spec), canvas=list(parent["geometry"]), grid_steps=parent["steps"],
                       trajectory_sha256=digest(path), producer="harness", rendered=False)
            Path(tmp, "record.json").write_text(json.dumps(rec, indent=2))
            try:
                os.rename(tmp, dst)
            except OSError:
                if not dst.exists():
                    raise
    verified_reference(name)
    return name


def verified_reference(name):
    rec = _finished(name)
    spec = rec["job"].copy()
    if (rec.get("producer") != "harness" or rec.get("rendered") is not False
            or not client.ID.fullmatch(spec.get("source", "")) or rec.get("grid_steps") != 8):
        raise ToolError("unsupported plate provenance")
    if (spec.pop("id") != name or _name(spec) != name or spec["kind"] != "film_plate"
            or digest(Path(client.job_dir(name), "traj.pt")) != rec["trajectory_sha256"]
            or digest(Path(client.job_dir(spec["source"]), "traj.pt")) != spec["parent_sha256"]):
        raise ToolError("plate input or parent changed")
    p = Path(spec["plate"])
    if p.parent.resolve() != Path(client.OUT, "guides").resolve():
        raise ToolError("unknown plate mask location")
    mask = torch.load(p, weights_only=True, map_location="cpu")
    if mask.dtype != torch.bool or p.name != f"mask_{_identity(mask)}.pt":
        raise ToolError("plate mask changed")
    if _identity(client.trajectory(name)["video"][:, mask]) != spec["signal"]:
        raise ToolError("plate signal changed")
    return mask
