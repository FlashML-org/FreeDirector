# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Frame-indexed checks of a single film pass against its immediate parent and appearance reference."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from freedirector import film
from freedirector.codecs import viz
from freedirector.codecs.clip import FPS
from freedirector.harness import client
from freedirector.harness.verification.containment import _regions, _trajectory
from freedirector.harness.registry import ToolError, call
from freedirector.harness.timing import stage
from freedirector.harness.tools import _finished, frame_detections

MIN_CHANGE = 1.  # Mean absolute luma difference used by the weak signal screen.

# A diagnosis always names a concrete next action. Inability to measure is never a pass.
ADVICE = {
    "retention": "Restore the measured reference or protect the named moving mount or foreground.",
    "contact": "Recheck the two mounts and the contact boxes on the donor and destination.",
    "guard": "Move the patch away from the protected band or enlarge protect.",
    "track": "Add measured anchors through the final frame or restrict this action to a single shot.",
    "held": "Reject this run. Restore the parent outside the requested cells and remove any margin.",
    "cut": "Compare both sides of the flagged cut with the parent and check the intended shot boundaries.",
    "extra": "Exclude the passing limb with protect or narrow the subject box. Retry tight.",
    "likeness": "Choose a closer reference pose or a smaller tracked region. Retry gentle.",
    "drift": "Track the patch against a stable neighbor. Exclude unrelated motion. Retry tight.",
    "seam": "Move the boundary off the contour and protect the foreground. Retry gentle.",
    "flicker": "Use a donor of the same temporal phase and reduce the change. Retry gentle.",
    "weak": "Use a clearer donor or describe the visible change in the prompt. Retry strong.",
    "unverified": "Compare uncertain frames and their neighbors with the parent. Recover any missing evidence.",
}


def _spans(indices):
    """Inclusive frame ranges compact enough for a tool reply."""
    result = []
    for i in indices:
        if result and i == result[-1][1] + 1:
            result[-1][1] = i
        else:
            result.append([i, i])
    return result


def _temporal_support(rows, parts):
    """Screen for absent signal and describe its timing without requiring a duration."""
    samples = {}
    for row in rows:
        if parts:
            for name, detail in row.get("regions", {}).items():
                samples.setdefault(name, {})[row["frame"]] = detail["change"]
        elif row["active"] and row["held_errors"] is not None:
            samples.setdefault(None, {})[row["frame"]] = row["change"]
    summaries = []
    for name, changes in samples.items():
        peak = max(changes, key=changes.get)
        changed = [i for i, change in changes.items() if change >= MIN_CHANGE]
        if not changed and name is not None and parts[name]["kind"] in ("guide", "warp", "redraw"):
            for i in changes:
                rows[i]["regions"][name]["issues"].append("weak")
                if "weak" not in rows[i]["issues"]:
                    rows[i]["issues"].append("weak")
        result = dict(region=name, active_frames=len(changes), active_spans=_spans(changes),
                      changed_frames=len(changed), changed_spans=_spans(changed), min_mean_abs_luma=MIN_CHANGE,
                      median_change=round(float(np.median(list(changes.values()))), 4),
                      peak_frame=peak, peak_change=changes[peak])
        # A brief peak can ride on continuous lower-level differences.
        strong = [i for i in changed if changes[i] >= changes[peak] / 2]
        if len(strong) < len(changed):
            result["half_peak_spans"] = _spans(strong)
        summaries.append(result)
    return summaries


def _transitions(rows):
    """Find a pair to inspect where each measured write starts or stops inside a shot.

    A persistent step is invisible to the three-frame flash test. Rank by the increase in
    full-frame luma change over the parent. This is an observation, never a rejection.
    """
    best = {}
    for old, new in zip(rows, rows[1:]):
        if new.get("expected_cut") or not new.get("jump"):
            continue
        parent, edited = new["jump"]
        increase = round(edited - parent, 3)
        if increase <= 0:
            continue
        left, right = set(old.get("regions", ())), set(new.get("regions", ()))
        changed = left ^ right
        if not left and not right and bool(old.get("active")) != bool(new.get("active")):
            changed = {None}
        for name in sorted(changed):
            if name in best and best[name]["increase"] >= increase:
                continue
            best[name] = dict(region=name, frames=[old["frame"], new["frame"]],
                              parent_jump=parent, edited_jump=edited, increase=increase)
    return sorted(best.values(), key=lambda row: -row["increase"])


def _save_report(rows, edited, parent):
    folder = Path(client.OUT, "film")
    folder.mkdir(exist_ok=True, parents=True)
    data = json.dumps(dict(edited=edited, parent=parent, frames=rows), allow_nan=False, sort_keys=True).encode()
    target = folder / (hashlib.sha256(data).hexdigest() + ".json")
    with tempfile.TemporaryDirectory(dir=folder) as folder:
        path = Path(folder, "report.json")
        path.write_bytes(data)
        os.replace(path, target)
    return str(target)


def _planned_support(record):
    """Legacy workers: verify the pair of immutable film mask names in the original job.
    This can prove the planned region only, never a general refined/feathered worker support."""
    from freedirector.harness.rendering.placements import _identity
    from freedirector.worker import load_array
    job = record["job"]
    mask = job.get("mask", {})
    if ("support_sha256" in record or "inputs" in job or ("state" not in job and job["kind"] != "repair")
            or Path(client.job_dir(job["id"]), "support.bin").exists()
            or any(k in job for k in ("margin", "refine", "edits", "flowedit", "state_ops"))
            or set(mask) != {"latent_file", "feather", "protect"} or mask["feather"] != 0
            or set(mask["protect"]) != {"latent_file"}):
        return None
    pair = []
    for spec in (mask, mask["protect"]):
        path = Path(spec["latent_file"])
        if path.parent.resolve() != Path(client.OUT, "guides").resolve():
            return None
        cells = load_array(str(path), "recorded film support")
        if cells.dtype != torch.bool or path.name != f"mask_{_identity(cells)}.pt":
            raise ValueError("recorded film mask digest mismatch")
        pair.append(cells)
    if not torch.equal(pair[0], ~pair[1]):
        raise ValueError("film mask complement mismatch")
    return pair[0]


def _video_noise(record, parent):
    """Rebuild only declared full-state transfers, in worker entry and operation order."""
    from freedirector.inference import sampler, transfer
    from freedirector.harness.rendering.raw import ARRAYS, _digest, _fields
    from freedirector.harness.tools import _masks

    job, steps = record["job"], record["grid_steps"]
    expected = parent.get("eps")
    transfers = []
    parts = sorted(job.get("edits", [job]), key=lambda p: sampler.model_step(p["start"], steps))
    for part in parts:
        for op in part.get("state_ops", []):
            if op["type"] != "reference" or not op.get("full_state"):
                continue
            for k, path in _fields([part["mask"], op["mask"], op.get("donor_mask")]):
                if k in ARRAYS and job.get("inputs", {}).get(path) != _digest(path):
                    raise ValueError("unverified eps transfer mask")
            step = sampler.model_step(part["start"], steps)
            sigma = float(sampler.schedules(steps, "cpu")[0].sigmas[step])
            source = job["source"]
            masks, src, cv = _masks(source)
            target = masks.edit_region(part["mask"], source, src, cv) > 0
            target &= masks.edit_region(dict(op["mask"], feather=0), source, src, cv) > 0
            target = target.cpu()
            donor = op["donor"]
            masks, src, cv = _masks(donor)
            spec = dict(op.get("donor_mask", {"box": [0, 0, 1, 1]}), feather=0)
            support = masks.edit_region(spec, donor, src, cv) > 0
            params = {k: op[k] for k in ("src_frame", "dst_frame", "count", "gain", "affine") if k in op}
            # Use the native nearest-sample placement, including donor support, gain and affine.
            # The signal output is irrelevant here. Only the noise must match bit for bit.
            prior = expected.float()
            _, expected = transfer.reference(prior, prior, sigma, target, client.trajectory(donor), support.cpu(),
                                             full_state=True, **params)
            transfers.append(dict(job=job["id"], donor=donor, step=step, **params,
                                  changed_values=int((expected != prior).sum())))
    return expected, transfers


@stage("state_check")
def _evidence(record, planned, *, continuity=False, noise_transfers=None):
    """Compare every stored step, including entry, separately for each decoded group."""
    job, steps = record["job"], record["grid_steps"]
    if job["kind"] not in ("branch", "repair") or "resume_from" in job or job.get("until", 8) < 8:
        raise ValueError("exact checks require a held branch without a resumed trajectory")
    from freedirector.inference.sampler import model_step, noised, schedules
    start = model_step(job["start"], steps)
    source = job["source"]
    carrier = _finished(source)["job"]
    plate = None
    if carrier["kind"] == "film_plate":
        from freedirector.film.plate import verified_reference
        plate = verified_reference(source)
        source = carrier["source"]
    repair = job["kind"] == "repair"
    if repair and any(k in job for k in ("renoise_seed", "margin")):
        raise ValueError("use a repair with parent noise and zero margin")
    parent, child = client.trajectory(source), client.trajectory(job["id"])
    first = min(s["step"] for s in parent["states"])
    if first > start and not repair:
        raise ValueError("branch start precedes the first recorded parent step")
    before = _trajectory(source, steps, first)
    after = _trajectory(job["id"], steps, start if repair else first)
    promised = repair or plate is not None or job.get("keep_audio") or continuity
    expected, transfers = _video_noise(record, parent)
    if promised or transfers:
        bad = [k for k in ("audio", "eps_audio") if promised and not torch.equal(parent[k], child[k])]
        if expected is None or not torch.equal(expected, child["eps"]):
            bad.append("eps")
        if bad:
            reason = ", ".join(bad)
            if continuity:
                raise ToolError(f"noise or soundtrack differs in {job['id']}: {reason}")
            raise ValueError(f"noise or audio changed: {reason}")
        sigma = schedules(steps, "cpu")[0].sigmas.tolist()
        if plate is not None:
            signal = client.trajectory(job["source"])["video"][:, plate]
    if planned is None:
        planned = _planned_support(record)
    if planned is None:
        own = _regions(record)
    else:
        # Use the independently planned region. A worker opening extra cells cannot excuse a leak.
        own = [planned if k >= start else torch.zeros_like(planned) for k in range(steps + 1)]
    if plate is not None and (start != carrier["start"] or (own[-1] & plate).any()):
        raise ValueError("plate entry or writable cells disagree")
    if transfers and ((expected != parent["eps"]).any(0) & ~own[-1]).any():
        raise ValueError("eps transfer outside recorded support")
    if noise_transfers is not None:
        noise_transfers.extend(transfers)
    errors = [[] for _ in range(len(own[-1]))]
    for step, state in after.items():
        active = own[-1 if step == "final" else step]
        if state.shape != before["final"].shape or state.shape[1:] != active.shape:
            raise ValueError("state and support disagree")
        reference = before["final"] if repair else before[step]
        if repair and step != "final":
            reference = noised(parent["video"], parent["eps"], sigma[step]).to(state)
            if step == start and "state" not in job:
                active = torch.zeros_like(active)
        elif plate is not None and (step == "final" or step >= start):
            reference = reference.clone()
            value = signal if step == "final" else noised(signal, parent["eps"][:, plate], sigma[step])
            reference[:, plate] = value.to(reference)
        delta = (state.float() - reference.float()).abs().amax(0)
        if not delta.isfinite().all():
            raise ValueError("non-finite latent state")
        changed = ((delta != 0) & ~active).flatten(1).sum(1)
        for i in changed.nonzero().flatten().tolist():
            errors[i].append(dict(step=step, cells=int(changed[i])))
    return (own[-1] if plate is None else own[-1] | plate), errors


def _decode(job):
    rec = _finished(job)
    return os.path.join(client.job_dir(job), "recon.mp4") if rec["job"]["kind"] == "import" else client.video(job)


def _gray(frame):
    return frame.to_ndarray(format="gray")


def _crop(im, box):
    h, w = im.shape
    x, y, r, b = [round(p*n) for p, n in zip(box, (w, h, w, h), strict=True)]
    if not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError("box must be [left,top,right,bottom] inside the canvas")
    return im[y:b, x:r]


def _likeness(cv, im, ref):
    """Appearance agreement in registered crops. Blank crops contain no identity evidence."""
    a, b = [cv.resize(x, (48, 48), interpolation=cv.INTER_AREA).astype(np.float32) for x in (im, ref)]
    if min(a.std(), b.std()) < 3:
        return None
    return round(float(cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0]), 4)


def _boundary(cv, before, after, cells):
    """New high-contrast edges at the pass boundary vs the same edges in the unedited shot."""
    h, w = before.shape
    mask = cv.resize(cells, (w, h), interpolation=cv.INTER_NEAREST)
    residual = after.astype(np.float32) - before
    band = cv.morphologyEx(mask, cv.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
    energy = cv.morphologyEx(residual, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    seam = float(np.mean(energy[band > 0] > 32)) if band.any() else 0.
    magnitude = np.abs(residual)
    change = float(magnitude[mask > 0].mean()) if mask.any() else 0.
    # Downsample signed change for a temporal impulse test without storing a movie in memory.
    size = cells.shape[1]*2, cells.shape[0]*2
    return seam, change, cv.resize(residual, size, interpolation=cv.INTER_AREA)


def _cuts(rows, cuts):
    """Screen detected cuts and compare weaker, explicitly marked jumps with their source."""
    jumps = np.array([row.get("jump", [0, 0]) for row in rows])
    expected, evidence = set(cuts or ()), []
    rows[0].update(parent_cut=False, expected_cut=False, observed_cut=False)
    for i, row in enumerate(rows[1:], 1):
        # A one-level floor keeps rounding noise in a still shot from becoming a peak.
        background = np.maximum(1., np.median(jumps[max(i-4, 0):i+5], axis=0))
        peak = jumps[i] > 2.4 * background
        detected = peak & (jumps[i] > 18) & (np.asarray(row["jump_share"]) > .4)
        parent, edited = map(bool, detected)
        if cuts is None and parent:
            expected.add(i)
        row.update(parent_cut=parent, expected_cut=i in expected, observed_cut=edited)
        if edited:
            status = "detected" if i in expected else "unexpected"
        elif i not in expected:
            continue
        elif parent or (peak[0] and jumps[i, 1] <= min(background)):
            status = "dropped"
        elif peak.all() and row["jump_error"] < min(row["jump"]):
            # The signed transition agrees more closely than either agrees with no transition.
            status = "preserved_jump"
        else:
            status = "inconclusive"
        row["cut_status"] = status
        item = dict(frame=i, status=status, parent_cut=parent, observed_cut=edited,
                    jump=row["jump"], jump_share=row["jump_share"])
        if not parent and not edited:
            item["jump_error"] = row["jump_error"]
        evidence.append(item)
        if status in ("dropped", "unexpected"):
            row["issues"].append("cut")
        elif status == "inconclusive" and "unverified" not in row["issues"]:
            row["issues"].append("unverified")
    return expected, evidence


@stage("visual_check")
def _visual(rows, paths, canvas, masks, boxes, cuts, reference, reference_frame, reference_box,
            reference_start, first, parts):
    import cv2 as cv
    fixed = source_frames = None
    if reference_frame is not None:
        if not reference:
            raise ValueError("reference_frame needs a reference job")
        owner = _finished(reference)
        for i, f in enumerate(film._decoded(_decode(reference), owner["canvas"])):
            if i == reference_frame:
                fixed = _gray(f)
        if fixed is None:
            raise ValueError("reference_frame outside the reference job")
    elif reference_start is not None:
        source_frames = film._decoded(_decode(reference), _finished(reference)["canvas"])
        for _ in range(reference_start):
            next(source_frames)
    elif reference:
        paths.append(_decode(reference))
    streams = [film._decoded(p, canvas) for p in paths]
    prev, signals = None, []
    for i, fs in enumerate(zip(*streams, strict=True)):
        before, after, *donor = map(_gray, fs)
        row = rows[i]
        if prev is not None:
            differences = [cv.absdiff(a, b) for a, b in zip(prev, (before, after), strict=True)]
            row["jump"] = [round(float(d.mean()), 3) for d in differences]
            row["jump_share"] = [round(float((d > 18).mean()), 4) for d in differences]
            if cuts and i in cuts:
                # Equal jump magnitudes can hide unrelated or even opposite transitions.
                a, b = (cv.subtract(x, y, dtype=cv.CV_16S) for x, y in zip((before, after), prev, strict=True))
                row["jump_error"] = round(float(cv.absdiff(a, b).mean()), 3)
        prev = before, after
        mask = masks[row["slice"]]
        seam, change, delta = _boundary(cv, before, after, mask)
        row.update(active=bool(mask.any()), seam=round(seam, 5), change=round(change, 4))
        if seam > .08:
            row["issues"].append("seam")
        for name, (kind, cells) in parts.items():
            selected = cells[row["slice"]]
            if not selected.any():
                continue
            edge, local, _ = _boundary(cv, before, after, selected)
            flags = ["seam"] if edge > .08 else []
            if row["held_errors"]:
                flags.append("held")
            row.setdefault("regions", {})[name] = dict(kind=kind, cells=int(selected.sum()), seam=round(edge, 5),
                                                       change=round(local, 4), issues=flags)
            row["issues"].extend(flag for flag in flags if flag not in row["issues"])
        box = boxes[i]
        if box:
            ref = fixed if fixed is not None else donor[0] if donor else before
            if source_frames is not None and i >= first:
                frame = next(source_frames, None)
                if frame is None:
                    raise ValueError("short reference shot")
                ref = _gray(frame)
            score = _likeness(cv, _crop(after, box), _crop(ref, reference_box or box))
            row["likeness"] = score
            if score is None:
                row["issues"].append("unverified")
                row["missing"] = "no reference texture"
            elif score < .45:
                row["issues"].append("likeness")
        signals.append(delta)
        if len(signals) == 3:
            a, b, c = signals
            # A flash must depart in both directions and the two neighbors must agree.
            impulse = np.minimum(np.abs(b-a), np.abs(b-c)) - np.abs(c-a)
            region = cv.resize(masks[rows[i-1]["slice"]], b.shape[::-1], interpolation=cv.INTER_NEAREST)
            rows[i-1]["flicker"] = round(float(np.mean(impulse[region > 0] > 20)), 5) if region.any() else 0.
            middle = rows[i-1]
            for name, detail in middle.get("regions", {}).items():
                selection = parts[name][1][middle["slice"]]
                local = cv.resize(selection, b.shape[::-1], interpolation=cv.INTER_NEAREST)
                detail["flicker"] = round(float(np.mean(impulse[local > 0] > 20)), 5)
            signals.pop(0)

    if source_frames is not None:
        for _ in source_frames:
            pass

    # Do not call motion across an expected cut flicker.
    expected, evidence = _cuts(rows, cuts)
    for i, row in enumerate(rows):
        if i in expected or i+1 in expected:
            continue
        if row.get("flicker", 0) > .12:
            row["issues"].append("flicker")
        for detail in row.get("regions", {}).values():
            if detail.get("flicker", 0) > .12:
                detail["issues"].append("flicker")
                if "flicker" not in row["issues"]:
                    row["issues"].append("flicker")
    return evidence


@stage("anatomy_check")
def _anatomy(rows, before, after, queries, masks, angle=None, observations=None):
    """A surplus detection is a candidate, including a one-frame or partial limb. Never infer a count
    for frames the detector did not sample."""
    if observations is None:
        observations = {}

    def observe(video, n):
        missing = [q for q in queries if (video, q, n) not in observations]
        if missing:
            measured = frame_detections(video, missing, threshold=.35)
            for query in missing:
                samples = measured.get(query, [])
                if len(samples) != n or any(round(s["t"] * FPS) != i for i, s in enumerate(samples)):
                    raise ValueError(f"incomplete detections for {query}")
                observations[video, query, n] = samples
        return {q: observations[video, q, n] for q in queries}

    parent, edited = observe(before, len(rows)), observe(after, len(rows))
    if angle:
        donor, start, first = angle
        source = observe(_decode(donor), _finished(donor)["canvas"][2])
    for query in queries:
        for row, a, b in zip(rows, parent[query], edited[query], strict=True):
            # The new angle can legitimately show a hand that was out of view in the parent.
            # Compare the replacement to its own donor for the duration of that shot.
            if angle and masks[row["slice"]].any():
                i = start + row["frame"] - first
                if not 0 <= i < len(source[query]):
                    raise ValueError("missing donor detections for replacement angle")
                row["anatomy_reference"] = dict(job=donor, frame=i)
                a = source[query][i]
            row.setdefault("counts", {})[query] = [a["count"], b["count"]]
            mask = masks[row["slice"]]
            h, w = mask.shape

            def near(sample):
                local = 0
                for x,y,r,d,_ in sample["boxes"]:
                    overlap = mask[max(0,int(y*h)):math.ceil(d*h), max(0,int(x*w)):math.ceil(r*w)]
                    # A detector sometimes calls a whole torso a hand or leg. A small
                    # edit does not substantiate a new limb spanning the entire frame.
                    if overlap.size and overlap.mean() >= .1:
                        local += 1
                return local

            pair = [near(a), near(b)]
            row.setdefault("local_counts", {})[query] = pair
            if pair[1] > pair[0] and b["count"] > a["count"]:
                row["issues"].append("extra")


def _contacts(row, hits, forbidden):
    row["contact_hits"] = hits
    if hits and min(hits) == 0:
        row["issues"].append("contact")
    if forbidden is not None:
        row["forbidden_hits"] = forbidden
        if forbidden:
            row["issues"].append("guard")


@stage("review")
def review(edited, **criteria):
    from freedirector.film.criteria import recheck
    return recheck(edited, action=True, **criteria)


def _review(edited, *, observations=None, boxes=None, reference=None, reference_frame=None, reference_box=None,
           cuts=None, limbs=(), planned=None, motion=None, uncertain=(), reference_start=None,
           first=0, contacts=None, forbidden=None, retain=None, parts=None):
    """Full report on disk and compact, actionable intervals for an agent."""
    rec = _finished(edited)
    job, canvas = rec["job"], rec["canvas"]
    parent = job.get("source")
    if not parent or not client.ID.fullmatch(parent) or job["id"] != edited or _finished(parent)["canvas"] != canvas:
        raise ToolError("need a finished edit and a parent on the same grid")
    carrier = _finished(parent)["job"]
    if carrier["kind"] == "film_plate":
        parent = carrier["source"]
    w, h, n = canvas
    if cuts is not None and any(not 0 < c < n for c in cuts):
        raise ToolError("cuts must be inside the job")
    missing = []
    from freedirector.worker import bias_ranges
    scoped = bias_ranges(job)
    if scoped and rec.get("bias_layers") != scoped:
        missing.append("worker did not confirm the requested bias layers")
    noise_transfers = []
    try:
        mask, errors = _evidence(rec, planned, noise_transfers=noise_transfers)
        if job.get("record"):
            data = client.trajectory(edited)
            expected = list(range(rec.get("model_start", job["start"]), rec["grid_steps"]))
            for request in job["record"]:
                name = request if isinstance(request, str) else request.get("name", request["phrase"])
                steps = data.get("map_steps", {}).get(name)
                if steps != expected or name not in data.get("maps", {}):
                    missing.append(f"missing attention for {name}. Use measured tracks or a worker with recording")
    except (ValueError, OSError, RuntimeError, KeyError, ToolError, StopIteration) as error:
        missing.append(f"held cells: {error}")
        mask = torch.ones((5*((n-5)//17)+2, h//16, w//16), dtype=torch.bool)
        errors = [None]*len(mask)
    groups = viz.latent_frames(n, len(mask))
    rows = [dict(frame=f, slice=i, held_errors=errors[i], issues=["held"] if errors[i] else [])
            for i, group in enumerate(groups) for f in group]
    for i in uncertain:
        rows[i]["issues"].append("track")
    keys = (w//16, h//16)
    if len(rows) != n or mask.shape[1:] != keys[::-1]:
        raise ToolError("support does not match the decoded canvas")
    paths = [_decode(parent), client.video(edited)]
    boxes = boxes or [None]*n
    # A recheck returns its first result. Keep distinct observations from saved criteria
    # visible there too, even when only a later check knows the names or explicit cuts.
    if observations is None:
        observations = {}
    temporal = observations.setdefault("temporal_support", [])
    boundaries = observations.setdefault("cut_evidence", [])
    try:
        from freedirector.film.criteria import verified_mask
        named = {name: (p["kind"], verified_mask(p["mask"]).byte().numpy()) for name, p in (parts or {}).items()}
        evidence = _visual(rows, paths.copy(), canvas, mask.byte().numpy(), boxes, cuts, reference, reference_frame,
                           reference_box, reference_start, first, named)
    except (ValueError, ImportError, OSError, ToolError) as error:
        missing.append(f"decode: {error}")
    else:
        for target, items in ((temporal, _temporal_support(rows, parts)), (boundaries, evidence)):
            target.extend(item for item in items if item not in target)
    if retain:
        from freedirector.film.criteria import material_checks
        try:
            material_checks(rows, edited, canvas, retain)
        except (ValueError, ToolError, OSError, IndexError) as error:
            missing.append(f"retention: {error}")
    if contacts or forbidden:
        try:
            streams = [film._decoded(p, canvas) for p in paths]
            for row, a, b in zip(rows, *streams, strict=True):
                if not mask[row["slice"]].any():
                    continue
                change = np.abs(_gray(a).astype(np.int16) - _gray(b))
                hits = [int((_crop(change, box) > 20).sum()) for box in contacts or ()]
                quiet = int((_crop(change, forbidden) > 20).sum()) if forbidden else None
                _contacts(row, hits, quiet)
        except (ValueError, OSError) as error:
            missing.append(f"contact: {error}")
    if limbs:
        try:
            angle = (reference, reference_start, first) if reference_start is not None else None
            _anatomy(rows, *paths, limbs, mask.numpy(), angle, observations)
        except (ValueError, ToolError, RuntimeError, OSError, ImportError) as error:
            missing.append(f"anatomy: {error}")
    gaps = {}
    if motion:
        from freedirector.film.motion import IncompleteMotion
        try:
            try:
                with stage("motion_check"):
                    pairs = call("check_relative_motion", dict(edited=edited, **motion))["pairs"]
            except IncompleteMotion as error:
                gaps, pairs = error.gaps, error.pairs
            for pair in pairs:
                row = rows[pair["end_frame"]]
                row["motion"] = pair["targets"]
                if any(t["new_opposed"] or t["residual"] > 2. for t in pair["targets"]):
                    row["issues"].append("drift")
        except (ValueError, ToolError, RuntimeError, OSError, ImportError) as error:
            missing.append(f"motion: {error}")
    weak = not missing and max(r["change"] for r in rows) < MIN_CHANGE
    motion_only = gaps and not missing and all("unverified" not in r["issues"] for r in rows)
    for i, row in enumerate(rows):
        if weak and row["active"] and "weak" not in row["issues"]:
            row["issues"].append("weak")
        if (missing or i in gaps) and "unverified" not in row["issues"]:
            row["issues"].append("unverified")
        if i in gaps:
            row["motion_missing"] = gaps[i]  # Index each pair by its end frame, as for drift.
    if gaps:
        missing.append(f"motion: insufficient probes in {len(gaps)} pairs, indexed by end frame")
    issues = []
    for kind, action in ADVICE.items():
        flagged = [r["frame"] for r in rows if kind in r["issues"]]
        if flagged:
            problem = dict(kind=kind, frames=_spans(flagged), count=len(flagged), next_step=action)
            if kind == "unverified" and motion_only:
                problem.update(scope="motion_pairs", next_step=(
                    "Inspect the flagged pairs visually. For more evidence use check_relative_motion with "
                    "a textured reference. Repeating the same check cannot add texture."))
            if parts:
                problem["regions"] = sorted({name for r in rows for name, info in r.get("regions", {}).items()
                                             if kind in info["issues"]})
            issues.append(problem)
    met = False if any(i["kind"] != "unverified" for i in issues) else None if issues else True
    return dict(edited=edited, parent=parent, frames=n, met=met, issues=issues, missing=missing,
                noise_transfers=noise_transfers, transitions=_transitions(rows), cut_evidence=boundaries,
                temporal_support=temporal, next_step=issues[0]["next_step"] if issues else (
                    "Screens passed. Use temporal_support to compare quieter frames and peaks with the parent. "
                    "Luma differences alone cannot confirm the requested effect or its duration."),
                report=_save_report(rows, edited, parent))
