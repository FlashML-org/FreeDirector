# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Durable per-job acceptance criteria. A general recheck cannot waive an earlier test."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from freedirector import film
from freedirector.film.plate import digest
from freedirector.harness import client
from freedirector.harness.rendering.placements import _identity, _save
from freedirector.harness.registry import ToolError
from freedirector.harness.tools import _finished


def _folder(job):
    return Path(client.OUT, "film", "criteria", job)


def remember(job, criteria, supersede=None):
    spec = dict(criteria)
    if spec.get("planned") is not None:
        spec["planned"] = _save("mask", spec["planned"])
    data = json.dumps(spec, allow_nan=False, default=lambda x: x.tolist()).encode()
    folder = _folder(job)
    key = hashlib.sha256(data).hexdigest()
    if supersede is not None:
        previous = next((p for p in folder.glob("*.json") if p.stem == supersede), None)
        if previous is None or digest(previous) != supersede:
            raise ToolError("supersede needs an active check_id for this job")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp, "checks.json")
        path.write_bytes(data)
        os.replace(path, folder/(key+".json"))
    if supersede is not None and supersede != key:
        # Install the replacement first. An interrupted update must keep at least the old checks.
        archive = folder/"superseded"
        archive.mkdir(exist_ok=True)
        os.replace(previous, archive/previous.name)
    return key


def verified_mask(filename):
    path = Path(filename)
    if path.parent.resolve() != Path(client.OUT, "guides").resolve():
        raise ToolError("unknown planned support")
    cells = torch.load(path, weights_only=True, map_location="cpu")
    if cells.dtype != torch.bool or path.name != f"mask_{_identity(cells)}.pt":
        raise ToolError("planned support changed")
    return cells


def _read(job):
    for p in sorted(_folder(job).glob("*.json")):
        if p.stem != digest(p):
            raise ToolError("film criteria changed. Recover the original checks")
        spec = json.loads(p.read_text())
        if spec.get("rest"):
            raise ToolError("saved criteria require the original version for verification")
        spec.pop("rest", None)
        if spec.get("planned"):
            spec["planned"] = verified_mask(spec["planned"])
        yield p.stem, spec


def recheck(job, *, action=False, supersede=None, save_extra=False, **criteria):
    """Evaluate the current request once and include every other saved requirement."""
    from freedirector.film.review import _review, _save_report, _spans, ADVICE
    # Share identical whole-video detections only within this recheck. All masks, reference
    # choices and saved requirements are evaluated independently against those observations.
    observations = {}
    general = _review(job, observations=observations, **criteria)
    # An extra check can augment an existing action, never establish one on a raw job.
    save = action or (save_extra and any(_folder(job).glob("*.json")))
    key = remember(job, criteria, supersede) if save else None
    saved = dict(_read(job))
    general.update(saved_checks=len(saved), check_ids=list(saved),
                   check_lifetime="saved" if save else "temporary")
    if save:
        general["check_id"] = key
    if not saved:
        general["scope"] = "general only"
        if general["met"] is True:
            general.update(met=None, next_step="Original criteria unavailable. Repeat the action before acceptance.")
            general["missing"].append("original acceptance criteria")
        return general
    general["scope"] = "saved action checks" if action else "saved and general"
    results = [general] + [_review(job, observations=observations, **spec) for k, spec in saved.items() if k != key]
    if len(results) == 1:
        return general
    evidence = [json.loads(Path(r["report"]).read_text())["frames"] for r in results]
    rows = []
    for parts in zip(*evidence, strict=True):
        flags = sorted({x for row in parts for x in row["issues"]})
        rows.append(dict(parts[0], issues=flags, additional_checks=list(parts[1:])))
    issues = []
    for name, message in ADVICE.items():
        frames = [r["frame"] for r in rows if name in r["issues"]]
        if frames:
            matches = [i for r in results for i in r["issues"] if i["kind"] == name]
            regions = {p for issue in matches for p in issue.get("regions", [])}
            problem = dict(kind=name, frames=_spans(frames), count=len(frames), next_step=message,
                           regions=sorted(regions))
            if matches and all(i.get("scope") == "motion_pairs" for i in matches):
                problem.update(scope="motion_pairs", next_step=matches[0]["next_step"])
            issues.append(problem)
    met = [r["met"] for r in results]
    missing = sorted({s for r in results for s in r["missing"]})
    general.update(met=False if False in met else None if None in met else True,
                   issues=issues, missing=missing, report=_save_report(rows, job, general["parent"]))
    if issues:
        general["next_step"] = issues[0]["next_step"]
    return general


def material_checks(rows, edited, canvas, specs):
    """Test retention of actual reference samples, even outside a merge's active region."""
    from freedirector.film.review import _decode
    w, h, n = canvas
    for item in specs:
        name = item["name"]
        jobs = [edited, item["reference"]]
        if item.get("base"):
            jobs.append(item["base"])
        if any(list(_finished(job)["canvas"]) != list(canvas) for job in jobs):
            raise ToolError("retain evidence requires matching canvases")
        streams = [film._decoded(_decode(j), canvas) for j in jobs]
        first = item.get("first", 0)
        for i, frames in enumerate(zip(*streams, strict=True)):
            if not first <= i < item.get("end", n):
                continue
            box = item["boxes"][i-first] if "boxes" in item else item["box"]
            l, t, r, b = [round(x*s) for x, s in zip(box, (w, h, w, h), strict=True)]
            crops = [im.to_ndarray(format="rgb24")[t:b, l:r].astype(np.int16) for im in frames]
            # A base isolates the actual retained mark from surrounding unchanged wood or cloth.
            target, ref = crops[:2]
            visible = np.ones(target.shape[:2], dtype=bool)
            if len(crops) == 3:
                visible &= np.max(np.abs(ref-crops[2]), axis=2) > item.get("contrast", 20)
            error = np.max(np.abs(target-ref), axis=2)
            count = int(visible.sum())
            kept = int((visible & (error <= item.get("tolerance", 16))).sum())
            passed = count > 0 and kept/count >= item.get("fraction", .9)
            rows[i].setdefault("retention", {})[name] = dict(samples=count, retained=kept, met=passed)
            if not passed:
                rows[i]["issues"].append("retention")


def validate_material(specs, n):
    if len({r["name"] for r in specs}) != len(specs):
        raise ToolError("use distinct retention check names")
    for item in specs:
        for job in (item["reference"], item.get("base")):
            if job is not None and not client.ID.fullmatch(job):
                raise ToolError("retention requires job ids")
        if not 0 < item.get("fraction", .9) <= 1:
            raise ToolError("retained fraction must be in (0, 1]")
        first, end = item.get("first", 0), item.get("end", n)
        if not 0 <= first < end <= n or ("boxes" in item) == ("box" in item):
            raise ToolError("give one retention box or one per visible frame")
        if "boxes" in item and len(item["boxes"]) != end-first:
            raise ToolError("supply a retention box for every requested frame")
        for x, y, r, b in item.get("boxes") or [item["box"]]:
            if x >= r or y >= b:
                raise ToolError("invalid retention box")
