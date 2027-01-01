# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Rebuild a film edit's effective 16 px region and verify its held trajectory on CPU."""
import os
from collections import Counter

from freedirector.harness import client, schema as S
from freedirector.harness.registry import ToolError, tool
from freedirector.harness.verification.finished import _part_weights, _regions_of
from freedirector.harness.tools import _finished, _masks


def _plate_hold(rec):
    """An edit list registers plate holds in fill notes, without the single branch's plate_fraction.
    An automatic fill is safe to compare to the source only when its recorded choice was plain kNN."""
    notes = rec.get("fill", [])
    if "plate_fraction" in rec or any(n.get("fill") in ("plate", "knn_hold") for n in notes):
        return True
    resolved = Counter((n.get("edit"), n.get("op")) for n in notes if n.get("fill") == "knn")
    for part in _regions_of(rec["job"]):
        ops = part.get("state_ops", [])
        for op in ops:
            if op.get("fill") in ("plate", "knn_hold"):
                return True
            if op.get("fill") == "auto":
                expected = sum(o["type"] == op["type"] and "fill" in o for o in ops)
                if resolved[part.get("name"), op["type"]] != expected:
                    return True
    return False


def chain(job_id):
    """The import and its edits in order. Never silently truncate the chain."""
    passes, seen = [], set()
    while True:
        if not client.ID.fullmatch(job_id) or job_id in seen:
            raise ToolError(f"invalid or cyclic source {job_id!r}")
        seen.add(job_id)
        rec = _finished(job_id)
        job = rec["job"]
        if job["id"] != job_id:
            raise ToolError(f"inconsistent record for {job_id}")
        if job["kind"] == "import" and passes:
            # Older imports kept the grid count only on traj.pt. The first pass recorded it too.
            steps = rec.get("grid_steps", passes[-1].get("grid_steps"))
            grids = [r.get("grid_steps") for r in passes] + [steps]
            if any(type(n) is not int or n < 1 or n != steps for n in grids):
                raise ToolError(f"{job_id}: inconsistent or missing model grid in the chain records")
            if not rec.get("canvas") or any(r.get("canvas") != rec["canvas"] for r in passes):
                raise ToolError(f"{job_id}: canvas mismatch in the chain records")
            return job_id, passes[::-1]
        if job["kind"] not in ("branch", "repair") or not _regions_of(job) or job.get("until", 8) < 8:
            raise ToolError(f"{job_id}: need a masked branch or repair held to the end, rooted in import_video")
        if _plate_hold(rec) or "resume_from" in job:
            raise ToolError(f"{job_id}: plate and resume holds have a different reference trajectory")
        passes.append(rec)
        job_id = job["source"]
        if not client.ID.fullmatch(job_id):
            raise ToolError("invalid source id")
        carrier = _finished(job_id)["job"]
        if carrier["kind"] == "film_plate":
            from freedirector.film.plate import verified_reference
            if (job["kind"] != "branch" or job_id in seen or carrier["start"] != job["start"]
                    or _finished(job_id)["canvas"] != rec["canvas"]):
                raise ToolError("a plate requires its matching branch")
            verified_reference(job_id)
            seen.add(job_id)
            job_id = carrier["source"]


def _verify_inputs(rec):
    """Check recorded raw-job digests for mask dependencies. Old jobs without a support snapshot
    can only reconstruct literal geometry and files with recorded digests. Their refines, attention
    maps and clustered masks were never pinned, so a replay cannot certify them."""
    from freedirector.harness.rendering.raw import ARRAYS, _digest, _fields
    job, pinned = rec["job"], "support_sha256" in rec
    if not pinned and rec.get("refines"):
        raise ValueError("refine output has no recorded support")
    inputs = job.get("inputs", {})
    for part in _regions_of(job):
        specs = [part.get(key) for key in ("mask", "margin", "refine")]
        for key, value in _fields(specs):
            if not pinned and key in ("attention", "kmeans"):
                raise ValueError(f"{key} mask has no recorded support")
            if key in ARRAYS:
                if value in inputs:
                    if _digest(value) != inputs[value]:
                        raise ValueError(f"mask digest mismatch for {value}")
                elif not pinned:
                    raise ValueError(f"mask has no recorded digest for {value}")


def _regions(rec):
    """Use the worker's recorded support. Never fall back to live masks if a snapshot is missing
    or damaged. The same checks apply to the latent and both decoded comparisons."""
    from freedirector.inference import sampler, support
    job, steps = rec["job"], rec["grid_steps"]
    folder = client.job_dir(job["id"])
    try:
        if "support_sha256" not in rec and not rec.get("refines"):
            from freedirector.film.review import _planned_support
            legacy = _planned_support(rec)
            if legacy is not None:
                import torch
                start = sampler.model_step(job["start"], steps)
                return [legacy.clone() if k >= start else torch.zeros_like(legacy) for k in range(steps+1)]
        _verify_inputs(rec)
        if "support_sha256" in rec:
            return support.read(folder, rec, sampler.canvas(*rec["canvas"]))
        if os.path.exists(os.path.join(folder, "support.bin")):
            raise ValueError("support snapshot has no recorded digest")
        masks, src, cv = _masks(job["source"])
        starts, regions, bands = [], [], []
        for part in _regions_of(job):
            starts.append(0 if "flowedit" in job else sampler.model_step(part["start"], steps))
            region, band = _part_weights(rec, part, masks, src, cv)
            regions.append(region)
            weight = part.get("margin", {}).get("weight", 1.0)
            if isinstance(weight, dict):
                weight = {j: w for k, w in weight.items() for j in sampler.model_steps([int(k)], steps)}
            bands.append((band, weight) if band is not None else None)
        _verify_inputs(rec)
        return support.Support(steps, starts, regions, bands).cells
    except (OSError, ValueError) as error:
        raise ToolError(f"{job['id']}: unverifiable support provenance: {error}") from error


def _partition(rec):
    """Writable layers and plate support stay separate for the actual equality checks."""
    own = _regions(rec)
    source = rec["job"]["source"]
    carrier = _finished(source)["job"]
    if carrier["kind"] != "film_plate":
        return own, None, source
    from freedirector.film.plate import verified_reference
    plate = verified_reference(source)
    if any((region & plate).any() for region in own):
        raise ToolError("plate intersects writable cells")
    return [region | plate if k >= carrier["start"] else region for k, region in enumerate(own)], plate, carrier["source"]


def effective_region(job_id, *, step=None, include_ancestors=True):
    """Boolean CPU [latent time, height, width] support of a held film edit. By default the final
    latent relative to the import. Give a stored model step or request only the last pass."""
    _, passes = chain(job_id)
    k = passes[-1]["grid_steps"] if step is None else step
    if not 0 <= k <= passes[-1]["grid_steps"]:
        raise ToolError(f"step {k} is outside the stored grid")
    result = _partition(passes[-1])[0][k].clone()
    if include_ancestors:
        for rec in passes[:-1]:
            result |= _partition(rec)[0][k]
    return result


def _trajectory(job_id, steps, first=0):
    import torch
    path = os.path.join(client.job_dir(job_id), "traj.pt")
    traj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if type(traj.get("steps")) is not int or traj["steps"] != steps:
        raise ToolError(f"{job_id}: trajectory grid disagrees with the chain's {steps} steps")
    states = {s["step"]: s["x"] for s in traj["states"]}
    expected = set(range(first, steps))
    complete = states and all(type(k) is int for k in states) and set(states) == expected
    if not complete or len(states) != len(traj["states"]) or traj.get("stop") is not None:
        raise ToolError(f"{job_id}: missing, repeated or unfinished trajectory")
    return {**states, "final": traj["video"]}


def _difference(x, ref, region):
    import torch
    if x.shape != ref.shape or x.shape[1:] != region.shape:
        raise ToolError("trajectory and mask grids must match")
    delta = (x.float() - ref.float()).abs().amax(0)
    if not torch.isfinite(delta).all():
        raise ToolError("non-finite latent difference")
    changed = delta != 0
    return dict(held=int((~region).sum()), changed_outside=int((changed & ~region).sum()),
                max_abs_outside=float(delta.masked_fill(region, 0).max()), changed_inside=int((changed & region).sum()))


def _coverage(region):
    return dict(shape=list(region.shape), cells=int(region.sum()), share=float(region.float().mean()),
                per_frame=region.sum((1, 2)).tolist())


@tool("audit_latents", "verify", """
Check exact containment of a masked branch or repair chain back to import_video. Verify the worker's
saved support including feather, protection, margins and refines. Check verified film plates separately. Refuse unknown
plate holds and unverifiable masks. Older jobs need literal regions or files with recorded digests. Compare stored video states and
the final latent outside this pass against the parent, and outside the union against the import.
A repair can re-noise its parent's clean latent differently from the stored trajectory. Report that difference too.
Use compare for the decode.""", dict(edited=S.JOB), required=["edited"])
def audit_latents(edited, dry_run=False):
    import torch
    if dry_run:
        return dict(edited=edited, check="held video states and final latent against parent and import")
    from freedirector.inference import sampler
    root, passes = chain(edited)
    steps = passes[0]["grid_steps"]
    parent = original = _trajectory(root, steps)
    report, union, exact = [], None, True
    first = 0
    for rec in passes:
        job = rec["job"]
        own, plate, source = _partition(rec)
        details = {}
        if plate is not None:
            before, after = client.trajectory(source), client.trajectory(job["id"])
            signal = client.trajectory(job["source"])["video"][:, plate]
            sigma = sampler.schedules(steps, "cpu")[0].sigmas.tolist()
            details.update(plate=_coverage(plate), writable=_coverage(own[-1] & ~plate), carrier=job["source"])
            if not all(torch.equal(before[k], after[k]) for k in ("eps", "audio", "eps_audio")):
                raise ToolError("plate noise or audio changed")
        if union is None:
            union = [torch.zeros_like(m) for m in own]
        for a, b in zip(union, own):
            a |= b
        # A repair saves only the suffix. A branch inherits every earlier state the parent saved.
        if job["kind"] == "repair":
            first = sampler.model_step(job["start"], steps)
            if rec.get("model_start", first) != first:
                raise ToolError(f"{job['id']}: inconsistent repair start")
        states, checks = _trajectory(job["id"], steps, first), {}
        for k, x in states.items():
            if k not in parent or k not in original:
                raise ToolError(f"{job['id']}: missing reference state {k}")
            i = len(own) - 1 if k == "final" else k
            checks[str(k)] = {"parent": _difference(x, parent[k], own[i]),
                              "import": _difference(x, original[k], union[i])}
            if plate is not None and i >= job["start"]:
                expected = signal if k == "final" else sampler.noised(signal, before["eps"][:, plate], sigma[i])
                checks[str(k)]["plate"] = _difference(x[:, plate], expected.to(x), torch.zeros(int(plate.sum()), dtype=torch.bool))
            exact &= all(d["changed_outside"] == 0 for d in checks[str(k)].values())
        provenance = "worker snapshot" if "support_sha256" in rec else "verified reconstruction"
        report.append(dict(job=job["id"], source=source, provenance=provenance, **details,
                           region=_coverage(own[-1]), steps=checks))
        parent = states
    from freedirector.harness.rendering.placements import _save
    return dict(edited=edited, original=root, exact=exact, union=_coverage(union[-1]), passes=report,
                mask=dict(latent_file=_save("mask", union[-1]), feather=0))
