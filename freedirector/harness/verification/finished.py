# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Compare final renders, check seams and evaluate the requested change on the finished frames.
finish_edit can restore source pixels outside the edit. Import heavy dependencies inside the tools."""
import json
import os

from freedirector.harness import client
from freedirector.harness.rendering import kinds as K
from freedirector.harness import schema as S
from freedirector.harness import tools as T
from freedirector.harness.registry import ToolError, tool


def _grid_to_pixels(mask, f, h, w):
    """A [F', gh, gw] grid mask's cells for latent frame f, at frame size h x w."""
    import numpy as np
    m = mask[f]
    return np.repeat(np.repeat(m, h // m.shape[0], 0), w // m.shape[1], 1)[:h, :w]


def _diff_stats(a, b, mask=None):
    """Frame means and pooled counts on the compared prefix. A masked frame with no region
    contributes zero to that frame mean and no pixels to the corresponding pooled fraction."""
    import numpy as np
    from freedirector.codecs import viz

    def pooled(changed, pixels):
        return dict(changed=changed, pixels=pixels, fraction=changed / pixels if pixels else None)

    n = min(len(a), len(b))
    if not n:
        raise ValueError("no frames to compare")
    pixels = a.shape[1] * a.shape[2]
    total = inside_pixels = inside_changed = 0
    shares, inside, outside, sq_out, sq = [], [], [], 0.0, 0.0
    for i in range(n):
        d = a[i].astype(np.float32) - b[i].astype(np.float32)
        big = np.abs(d).mean(2) > 20
        changed = int(big.sum())
        total += changed
        shares.append(changed / pixels)
        sq += float((d ** 2).mean())
        if mask is not None:
            m = _grid_to_pixels(mask, viz.latent_index(i, n, mask.shape[0]), *a.shape[1:3])
            count, size = int((big & m).sum()), int(m.sum())
            inside_changed += count
            inside_pixels += size
            inside.append(count / max(size, 1))
            outside.append((changed - count) / max(pixels - size, 1))
            sq_out += float((d[~m] ** 2).sum())
    psnr = lambda mse: round(float(10 * np.log10(255 ** 2 / max(mse, 1e-10))), 2)
    res = {"changed": round(sum(shares) / n, 4),
           "changed_per_second": [round(shares[s], 4) for s in range(0, n, T.FPS)],
           "psnr_db": psnr(sq / n), "frames": n, "pooled": {"all": pooled(total, n * pixels)}}
    if mask is not None:
        outside_pixels = n * pixels - inside_pixels
        res["pooled"].update(inside=pooled(inside_changed, inside_pixels),
                             outside=pooled(total - inside_changed, outside_pixels))
        res.update(region_share=round(float(mask.mean()), 4), changed_inside=round(sum(inside) / n, 4),
                   changed_outside=round(sum(outside) / n, 4), psnr_outside_db=psnr(sq_out / max(3 * outside_pixels, 1)))
    return res


def _zoom(a, b, mask, times, out):
    """The region's box grown by half its size on each side (at least 32 px), at native resolution: the
    original's crop at each time in the top row, the edit's below it."""
    import numpy as np
    from PIL import Image
    cells = np.argwhere(mask.any(0))
    if not len(cells):
        raise ToolError("zoom: the edit's region is empty")
    h, w = a.shape[1:3]
    (r0, c0), (r1, c1) = cells.min(0).tolist(), (cells.max(0) + 1).tolist()
    y0, y1 = round(r0 * h / mask.shape[1]), round(r1 * h / mask.shape[1])
    x0, x1 = round(c0 * w / mask.shape[2]), round(c1 * w / mask.shape[2])
    py, px = max(32, (y1 - y0) // 2), max(32, (x1 - x0) // 2)
    y0, y1, x0, x1 = max(0, y0 - py), min(h, y1 + py), max(0, x0 - px), min(w, x1 + px)
    picks = [min(round(t * T.FPS), min(len(a), len(b)) - 1) for t in times]
    rows = [np.concatenate([v[i, y0:y1, x0:x1] for i in picks], 1) for v in (a, b)]
    Image.fromarray(np.concatenate(rows, 0)).save(out)
    return {"image": out, "box_px": [x0, y0, x1, y1], "times": times}


@tool("compare", "verify", """
Measure the fraction of pixels whose mean absolute RGB change exceeds 20 levels and the PSNR.
The per-second series samples the first frame each second. Regional fractions average over all
compared frames, counting an empty side as zero. The region share counts grid cells. Pooled
counts give changed and total pixel positions across displayed frames and their fraction (null for
no pixels). With "auto", measure inside and outside the edited job's editable_tok.pt and its
plate_tok.pt if present. Chain mode checks each decode against the canvas, frame count and 24 fps
presentation grid. With an alternative, also measure it and optionally show all three views
(original | alternative | edit) with change maps.""", dict(
    original=S.VIDEO, edited=S.VIDEO,
    alternative={**S.VIDEO, "description": "another way to get the result (job id or .mp4), e.g. the re-prompt"},
    mask={"type": "string", "description": "\"auto\" (default), \"chain\" (32 px union back to import_video), "
                                           "\"none\", or a token- or latent-grid .pt"},
    request={"type": "string", "description": "the caption: what was asked ('|' breaks lines)"},
    labels={"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2,
            "description": "the video's panel titles for the alternative and the edit"},
    video={"type": "boolean", "description": "write the comparison video when there is an alternative (default "
           "true)"},
    zoom={"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 1,
          "description": "seconds: also save a still of the region and its surroundings at native resolution, the "
                         "original over the edit at each time, to look at what the edit drew around the object "
                         "(needs the region)"}), required=["original", "edited"])
def compare(original, edited, alternative=None, mask="auto", request="", labels=None, video=True, zoom=None,
            dry_run=False):
    po, pe = T._existing_video(original, dry_run), T._existing_video(edited, dry_run)
    pa = T._existing_video(alternative, dry_run) if alternative else None
    plate_path = None
    if mask == "auto":
        auto, plate = (os.path.join(client.job_dir(edited), f) for f in ("editable_tok.pt", "plate_tok.pt"))
        mask_path = auto if os.path.exists(auto) else None
        plate_path = plate if mask_path and os.path.exists(plate) else None
    else:
        mask_path = None if mask == "none" else mask
    digest = T._digest([po, pa, pe, mask_path, request, labels], 6)
    out = os.path.join(client.OUT, "compare", f"{T._slug(edited)}_vs_{T._slug(original)}_{digest}.mp4")
    if dry_run:
        return {"dry_run": True, "original": po, "edited": pe, "alternative": pa, "mask": mask_path,
                "render": out if pa and video else None, **({"zoom": out[:-4] + "_zoom.png"} if zoom else {})}
    import torch
    from freedirector.codecs import compare as cmp
    from freedirector.codecs import viz
    read = viz.read_video
    if mask == "chain":
        from functools import partial
        from freedirector.film import read_decode
        from freedirector.harness.verification.containment import effective_region
        from freedirector.worker import rendered_tokens
        m = rendered_tokens(effective_region(edited)).numpy()
        read = partial(read_decode, canvas=T._canvas(edited))
    else:
        m = torch.load(mask_path, weights_only=True).bool().numpy() if mask_path else None
    if plate_path:
        m = m | torch.load(plate_path, weights_only=True).bool().numpy()
    if zoom and m is None:
        raise ToolError("zoom needs the edit's region: mask \"auto\" on a job that re-rendered one, or a mask file")
    fo, fe = read(po), read(pe)
    res = {"original": po, "edited": pe, "mask": mask_path, "edited_vs_original": _diff_stats(fo, fe, m)}
    if plate_path:
        res["plate"] = plate_path
    if pa:
        res["alternative"] = pa
        res["alternative_vs_original"] = _diff_stats(fo, read(pa))
        if video:
            cmp.video(po, pa, pe, T._writable(out), request, labels or cmp.LABELS)
            res["video"] = out
    if zoom:
        res["zoom"] = _zoom(fo, fe, m, zoom, T._writable(out[:-4] + "_zoom.png"))
    return res


def _regions_of(job):
    """The parts of a job that each re-render a region: an edit list's edits, or the job itself."""
    return job.get("edits") or ([job] if "mask" in job else [])


def _edited_parts(rec):
    """A finished branch's or repair's re-rendered latent weights [F, H, W]: its region (feathered, less its
    protect cells; for an edit list, every edit's, as its last refine left it) and its margin band at the band's
    largest weight (None without a margin); and (masks, src, cv) on its source's grid."""
    import torch
    job = rec["job"]
    if job.get("kind") == "latent_edit":          # a chain: what its source re-rendered, and its ops' masks
        base = client.record(job["source"])
        if base and (base["job"].get("kind") == "latent_edit" or _regions_of(base["job"])):
            region, band, parts = _edited_parts(base)
        else:
            parts, band = T._masks(job["source"]), None
            region = torch.zeros(parts[2].latent_frames, *parts[2].latent_hw)
        masks, src, cv = parts
        for op in job["ops"]:
            if op.get("mask"):
                region = torch.maximum(region, masks.lat_mask(op["mask"], job["source"], src, cv).cpu())
        return region, band, parts
    if not _regions_of(job) or job.get("until", 8) < 8:
        raise ToolError(f"job {job['id']} holds no part of its source (no mask or edits, or until < 8), so it has "
                        "no seams")
    masks, src, cv = T._masks(job["source"])
    region = band = None
    for part in _regions_of(job):
        r, b = _part_weights(rec, part, masks, src, cv)
        region = r if region is None else torch.maximum(region, r)
        if b is not None:
            band = b if band is None else torch.maximum(band, b)
    return region, band, (masks, src, cv)


def _chain_parts(rec, original):
    """_edited_parts of the last edit joined by every earlier pass of its chain back to `original` (repairs and latent
    edits, each made on the one before): every pass's region is part of the edit."""
    import torch
    region, band, parts = _edited_parts(rec)
    seen, src = {rec["job"]["id"]}, rec["job"].get("source")
    while src and src != original and src not in seen:
        seen.add(src)
        base = client.record(src)
        if base is None or not (base["job"].get("kind") == "latent_edit" or _regions_of(base["job"])):
            break
        r, b, _ = _edited_parts(base)
        region = torch.maximum(region, r)
        if b is not None:
            band = b if band is None else torch.maximum(band, b)
        src = base["job"].get("source")
    return region, band, parts


def _part_weights(rec, part, masks, src, cv):
    """One region's re-rendered latent weights and margin band (None without one). After a refine, the region its
    last refine kept (refine_<edit>_s<step>_region.pt in the job's folder) and the ramped band it joined it with."""
    import torch
    from freedirector.inference import edits
    source = rec["job"]["source"]
    protect = (masks.lat_mask(part["mask"]["protect"], source, src, cv).cpu() if "protect" in part["mask"] else None)
    done = [r for r in rec.get("refines", []) if r["edit"] == part.get("name")]
    if done:
        keep = torch.load(os.path.join(client.job_dir(rec["job"]["id"]),
                                       f"refine_{part['name']}_s{done[-1]['step']}_region.pt"), map_location="cpu",
                          weights_only=True)
        refines = part["refine"] if isinstance(part["refine"], list) else [part["refine"]]
        spec = next((r for r in refines if r["at"] == done[-1]["step"]), refines[-1])
        band = edits.ramp_band(keep.bool(), spec.get("margin", 1)) * keep.flatten(1).any(1)[:, None, None]
        return keep.float(), band if protect is None else band * (1 - protect)
    region = masks.edit_region(part["mask"], source, src, cv).cpu()
    mg = part.get("margin")
    if not mg:
        return region, None
    band = (masks.margin_mask(part["mask"], mg["mask"], source, src, cv) if "mask" in mg else
            masks.margin_band(part["mask"], mg["grow"], source, src, cv, mg.get("ramp", False)))
    return region, edits.margin_peak(mg.get("weight", 1.0)) * band.cpu()


def _cells(lat):
    """The token cells [F, h, w] at least half covered by latent weights [F, H, W] (scaled to their largest)."""
    import torch.nn.functional as F
    top = float(lat.max())
    return F.avg_pool2d(lat.float()[:, None] / max(top, 1e-8), 2)[:, 0] >= 0.5


def _seam_sheet(frames, weight, seam, halo, band, times, out, count=6):
    """The frames with the most cuts (evenly spaced when there are none): the edge of the re-rendered area in white,
    the cuts in red, the halos (a step with no new content behind it) in orange, the proposed margin tinted yellow."""
    import numpy as np
    from PIL import Image, ImageDraw
    from freedirector.vision import seams
    from freedirector.codecs import viz
    f, n = seam.shape[0], len(frames)
    per = seam.flatten(1).sum(1)
    picks = (np.argsort(-per.numpy(), kind="stable")[:count] if per.any() else np.linspace(0, f - 1, count).round())
    size = (320, round(320 * frames.shape[1] / frames.shape[2]))
    tiles = []
    for k in sorted({int(p) for p in picks}):
        img = frames[min(n - 1, round(k / max(f - 1, 1) * (n - 1)))].copy()
        if band is not None:
            img = viz.mask_frame(img, band[k].numpy(), color=(255, 210, 0))
        m = seams.grid_pixels(weight[k:k + 1], *img.shape[:2])
        img[(m & ~seams.shrink(m, 3))[0].numpy()] = (255, 255, 255)
        im = Image.fromarray(img)
        draw = ImageDraw.Draw(im)
        for cells, colour in ((halo[k], (255, 150, 0)), (seam[k], (255, 40, 40))):
            for r, c in zip(*np.nonzero(cells.numpy())):
                x, y = c * seams.CELL, r * seams.CELL
                draw.rectangle([x, y, x + seams.CELL - 1, y + seams.CELL - 1], outline=colour, width=3)
        tiles.append(viz.panel(np.asarray(im), f"{times[k]:.2f} s: {int(per[k])} cuts, {int(halo[k].sum())} halos",
                               size))
    Image.fromarray(np.concatenate(tiles, 1)).save(T._writable(out))
    return out


def _read_grid(path, canvas, *, allow_longer=False, label="video"):
    """Decode one video against canvas=(width, height, frames) at 24 fps with native timing and end tolerance.
    When allow_longer=True (an external original path), accept a valid longer prefix whose next frame starts at
    frames/24."""
    from fractions import Fraction
    import av
    import numpy as np
    from freedirector.film import _decoded

    width, height, frames = canvas
    fps = T.FPS
    out = np.empty((frames, height, width, 3), dtype=np.uint8)
    if not allow_longer:
        try:
            for i, frame in enumerate(_decoded(path, canvas)):
                out[i] = frame.to_ndarray(format="rgb24")
        except (ValueError, OSError, IndexError) as e:
            raise ToolError(f"{label} must match the working {fps} fps grid: {e}") from e
        return out
    try:
        with av.open(path) as c:
            stream = c.streams.video[0]
            count = 0
            for i, frame in enumerate(c.decode(stream)):
                if frame.pts is None or frame.pts * frame.time_base * fps != i:
                    raise ValueError(f"{path}: unaligned presentation time at frame {i}")
                if i == frames:
                    return out
                if (frame.width, frame.height) != (width, height):
                    raise ValueError(f"{path}: decoded sizes differ from the canvas at frame {i}")
                out[i] = frame.to_ndarray(format="rgb24")
                count += 1
            if count < frames:
                raise ValueError(f"{path}: decoded frame counts differ from the canvas ({count} vs {frames})")
            if stream.start_time is None or stream.duration is None:
                raise ValueError(f"{path}: missing video presentation end")
            end = (stream.start_time + stream.duration) * stream.time_base
            if abs(end - Fraction(frames, fps)) > Fraction(1, 1000):
                raise ValueError(f"{path}: video presentation end {end}s differs from {frames}/{fps}s")
    except (ValueError, OSError, IndexError) as e:
        raise ToolError(f"{label} must cover the working {fps} fps grid: {e}") from e
    return out


VISIBLE = {"type": "number", "minimum": 0, "description": "a visible difference of colour, CIELAB delta E between "
           "means over a latent cell (default 5, about two just-noticeable differences)"}


@tool("check_seams", "verify", """
Where an edit needs a margin, measured on its output, frame by frame and place by place. A branch or repair
re-renders its region and holds the rest; where the two meet, the edit can leave a step in colour of two kinds: a
cut, new content (the new subject, its light or shadow) stopping at the region's edge, which a margin lets
continue; or a halo, the re-drawn background a little off the held one, which a margin only moves outward and
finish_edit removes. Along the edge of what the edit re-rendered (its region, and its margin if it had one), in every
latent frame and 32 px cell, the step from the re-rendered rim to the held pixels just past the feather is measured in
the edit and in what it held (CIELAB delta E between means over a latent cell); a step of `threshold` or more that
the original does not have is a cut where the rim straight across shows new content, a difference from the original
above the edit's own split between re-drawn and new (Otsu's, over everything it re-rendered: `content_threshold`),
and a halo elsewhere. Returns the cuts and halos by time, `seam_excess` (the cuts' delta E over the threshold,
summed), the sheet (the edge in white, cuts in red, halos in orange, the proposed margin in yellow) and `margin`:
exactly the held cells with a cut, in those latent frames, joined to the edit's own margin. Pass it to the same pass
run again (same arguments plus this margin) and check the rerun; stop when `margin` is null (no cut) or when a
rerun's seam_excess is not lower than the pass it came from (keep the pass with the lowest).""", dict(
    edited={**S.JOB, "description": "the finished branch or repair"},
    original={**S.VIDEO, "description": "what the edit held (default the edited job's source)"},
    threshold=VISIBLE), required=["edited"])
def check_seams(edited, original=None, threshold=5.0, dry_run=False):
    rec = client.record(edited)
    if dry_run and rec is None and client.video(edited) != edited:     # a planned edit: what it will check
        return {"dry_run": True, "edited": edited, "original": original, "threshold": threshold}
    rec = rec or T._finished(edited, edit=True)
    po = T._existing_video(original or rec["job"]["source"], dry_run)
    pe = T._existing_video(edited, dry_run)
    key = T._digest([po, threshold], 8)
    sheet = os.path.join(client.OUT, "seams", f"{T._slug(edited)}_{key}.png")
    if dry_run:
        return {"dry_run": True, "edited": pe, "original": po, "threshold": threshold, "sheet": sheet}
    import torch
    from freedirector.vision import seams
    orig_arg = original or rec["job"]["source"]
    orig_is_external = client.video(orig_arg) == orig_arg and client.record(orig_arg) is None
    canvas = T._canvas(edited)
    region, band, _ = _edited_parts(rec)
    weight = region if band is None else (region + band).clamp(0, 1)
    fo = _read_grid(po, canvas, allow_longer=orig_is_external, label="original")
    fe = _read_grid(pe, canvas, allow_longer=False, label="edited")
    n = canvas[2]
    f, times = weight.shape[0], T._latent_times(weight.shape[0], n)
    feather = 1 if band is not None else max((p["mask"].get("feather", 1) for p in _regions_of(rec["job"])),
                                             default=1)
    step, new, content = seams.scores(fo, fe, seams.grid_pixels(weight, *fe.shape[1:3]), seams.LATENT * feather)
    cut = seams.cut(step, new)
    seam = seams.hits(cut, threshold)
    halo = seams.hits(step, threshold) & ~seam
    per = seam.flatten(1).sum(1)
    res = {"edited": pe, "original": po, "threshold": threshold, "content_threshold": round(content, 1),
           "edge_cells": int(torch.isfinite(step).sum()), "seam_cells": int(seam.sum()),
           "halo_cells": int(halo.sum()), "seam_excess": round(seams.excess(cut, threshold), 1),
           "largest_cut": round(float(torch.nan_to_num(cut, nan=0.0).max()), 1),
           "seams_by_time": {str(times[k]): int(per[k]) for k in range(f) if per[k]},
           "region_share": round(float(_cells(region).float().mean()), 4), "margin": None, "margin_share": 0.0}
    proposal = None
    if seam.any():
        proposal = seams.margin(cut, _cells(weight), threshold, previous=None if band is None else _cells(band))
        path = os.path.join(client.OUT, "masks", f"margin_{T._slug(edited)}_{key}.pt")
        torch.save(proposal, T._writable(path))
        res.update(margin={"mask": {"file": path}, "weight": 1},
                   margin_share=round(float(proposal.float().mean()), 4))
    res["sheet"] = _seam_sheet(fe, weight, seam, halo, proposal, times, sheet)
    return res


def _unmeasured_check(entry=None, *, name=None, why=None):
    """Conservative unknown check entry for a required or malformed per-kind check."""
    kind = entry.get("kind") if isinstance(entry, dict) else None
    check_name = (kind if isinstance(kind, str) and kind
                  else name if isinstance(name, str) and name else "unknown")
    if why is None:
        if kind == "count":
            why = "count has no per-kind check: not measured"
        elif isinstance(kind, str) and kind:
            why = f"{kind} check was not returned: not measured"
        else:
            why = "check was not returned: not measured"
    return {"check": check_name, "met": None, "why": why}


def _normalize_check(value, entry=None, *, name=None):
    """Copy one check entry without mutating `value`, requiring a strict bool-or-None verdict."""
    if not isinstance(value, dict):
        why = value if (entry is None and isinstance(value, str) and value) else "invalid check result: not measured"
        return _unmeasured_check(entry, name=name, why=why)
    out = dict(value)
    if "met" not in out:
        if "check" not in out:
            kind = entry.get("kind") if isinstance(entry, dict) else None
            if isinstance(kind, str) and kind:
                out["check"] = kind
        out["met"] = None
        if "why" not in out and "not_checked" not in out:
            out["why"] = "check returned no verdict: not measured"
        return out
    verdict = out["met"]
    if verdict is not None and not isinstance(verdict, bool):
        out["met"] = None
        if "why" not in out and "not_checked" not in out:
            out["why"] = "check returned non-boolean verdict: not measured"
    return out


def _finalize_kind_checks(required, raw_checks):
    """Ensure every required entry has a visible check dict and compute the conservative final verdict."""
    raw = raw_checks if isinstance(raw_checks, dict) else {}
    checks = {}
    for name, entry in required.items():
        checks[name] = (_normalize_check(raw[name], entry, name=name)
                        if name in raw else _unmeasured_check(entry, name=name))
    for name, value in raw.items():
        if name not in checks:
            checks[name] = _normalize_check(value, name=name)
    if required.get("final", {}).get("query") == FRAME and isinstance(raw.get("final"), dict):
        checks["final"] = {**checks["final"],
                           "motion": {"check": "motion", "met": None, "why": "its request names no subject"}}
    verdicts = [c["met"] for c in checks.values()]
    req_verdicts = [checks[name]["met"] for name in required]
    if any(v is False for v in verdicts):
        met = False
    elif required and all(v is True for v in req_verdicts) and all(v is True for v in verdicts):
        met = True
    else:
        met = None
    return met, checks


def _removal_final_met(check, look):
    """Aggregate remove_by_repair's tracking/shadow check with a local look without upgrading unverified tracking."""
    has_check = isinstance(check, dict)
    check_met = check.get("met") if has_check else None
    gone = check.get("gone", True) if has_check else None
    skipped = bool(check.get("not_checked")) if has_check else False
    look_bad = isinstance(look, dict) and look.get("met") is False
    if check_met is False or gone is False or look_bad:
        return False
    if check_met is True and gone is True and not skipped:
        return True
    return None


@tool("check_final", "verify", """
A session's final run checked as finish checks it (freedirector agent, at the end): the check of the request that made it,
found in the session's program, on the final's own frames against the take. An edit by kind is checked by its kinds;
any other request (a redraw, a compose, a fix, a job as written, a chain's pass under a composite or finish_edit) by
the same look check against its words one sees (its expect, else its phrase, else the words its passes pull in), and
by the motion check where it names a subject (its query, or the detector's in its mask). A clip no call made (one
the session's code wrote from finished runs) has no record of its parts: it is checked whole against the request of
the session's last job that names words, and the check says what it could not see (`unseen`). A final no request
gives words to remains unchecked. The result explains what evidence was unavailable.""", dict(
    final={"type": "string", "description": "the final run: a job id, or the path of a video a layer tool or the "
                                            "session's code wrote"},
    program={"type": "string", "description": "the session's program file (its program.json)"},
    take={**S.VIDEO, "description": "the take the session edits (default the source of the run the final is)"}),
      required=["final", "program"])
def check_final(final, program, take=None, dry_run=False):
    if os.path.abspath(final).startswith(os.path.join(client.OUT, "animation") + os.sep):
        from freedirector.harness.jobs import display_proof
        proof = display_proof(final, program)
        return dict(final=final, job=proof["worker_job"], request="hold_static", met=True,
                    checks=dict(display=proof), unseen="artistic intent and the underlying edit")
    call, job = _made_by(final, program)
    composed = call is None and os.sep in final
    if composed:
        call, job = _last_request(program)
    if call is None:
        return {"final": final, "unchecked": "no call of the session's program made it" +
                (", and none of its jobs names words to check it against" if composed else "")}
    if (call["tool"] == "export_video" and job is None
            and isinstance(call["arguments"].get("layer_video"), str) and call["arguments"]["layer_video"]):
        delivery = dict(met=True, frames=call["result"].get("frames"))
        checks = dict(delivery=delivery)
        producer_tool, look, check = _select_layer_evidence(call, final, program)
        if look is not None:
            checks["look"] = look
        if check is not None:
            checks["edit"] = check
        verdicts = [v.get("met") for v in (look, check) if isinstance(v, dict) and "met" in v]
        if verdicts:
            if producer_tool == "remove_by_repair" or (isinstance(check, dict) and check.get("check") == "gone"):
                met = _removal_final_met(check, look)
            else:
                met = False if False in verdicts else (True if True in verdicts else None)
            return dict(final=final, request="export_video",
                        **({"producer": producer_tool} if producer_tool else {}),
                        met=met, checks=checks)
        return dict(final=final, request="export_video", met=None,
                    checks=checks, unseen="the visual edit and story")
    job_spec = (client.record(job) or {}).get("job", {}) if job else {}
    take = take or job_spec.get("source")
    out = {"final": final, "request": call["tool"], "job": job, **({"unseen": COMPOSED} if composed else {})}
    source = client.record(take) if take else None
    if source is None:
        return {**out, "unchecked": f"no record of its take ({take}) here to check it against"}
    made = T._redrawn(job_spec, {n: {"entry": k["entry"], **({"object": k["object"]} if k.get("object") else {})}
                               for n, k in (job_spec.get("kinds") or {}).items()
                               if isinstance(k, dict) and isinstance(k.get("entry"), dict)})
    if not made:
        entry = _request_entry(call["arguments"], source["canvas"][2])
        if entry is None:
            return {**out, "unchecked": "its request names no words to check its look against (no expect, phrase or "
                                        "pull)"}
        try:
            made = {"final": {"entry": entry, **_subject_of(entry)}}
        except ValueError as e:
            return {**out, "unchecked": f"its subject's mask cannot be built: {e}"}
    if dry_run:
        return {"dry_run": True, **out, "entries": [m["entry"] for m in made.values()]}
    required = {n: dict(m["entry"]) for n, m in made.items()}
    try:
        with T.GPU:
            raw_checks = T._checks_of(T._existing_video(final, dry_run), take, made)
    except Exception as e:  # noqa: BLE001 (a check that cannot run leaves the final unchecked, and says why)
        return {**out, "unchecked": f"its check could not run: {type(e).__name__}: {e}"}
    met, checks = _finalize_kind_checks(required, raw_checks)
    return {**out, "met": met, "checks": checks}


FRAME = "scene"     # what the look check of a request naming no subject asks about: "has the scene become ...?"
COMPOSED = ("which runs and seconds it is made of: no call made it (the session's code wrote it), so it is checked "
            "whole against the request of the session's last job that names words")


def _subject_of(entry):
    """Return the motion tracker's subject mask for a final entry, or {} for the whole frame."""
    return {} if entry["query"] == FRAME else {"object": K.look_region(dict(entry, kind="look"))}


def _made_by(final, program):
    """The call of a session's program (its file) that made `final`, a job id or a file of one, or a video a call
    wrote (named in its result, not its arguments), and the job it is: a layer tool's video is made by the call that
    made the run it finishes (its `edited`), a chain's pass by its chain; (None, None) when no call made it."""
    from freedirector.harness import program as programs
    from freedirector.harness.jobs import made_files
    for c in _makers(program):
        # A trimmed layer export has a different grid. Its directory names the audio source.
        if c["tool"] == "export_video" and final in made_files("export_video", c["result"]):
            return c, None
        jobs = list(programs._jobs(c["result"]))
        own = [j for j in jobs if j in final.split(os.sep)]
        if own:
            return c, own[0]
        if os.sep in final and final in json.dumps(c["result"]) and final not in json.dumps(c["arguments"]):
            if not c["arguments"].get("edited"):
                return c, jobs[-1] if jobs else None
            final = c["arguments"]["edited"]
    return None, None


def _same_layer_path(a, b):
    """Exact path identity for layer evidence selection without reading media or following file symlinks."""
    if not (isinstance(a, str) and a and "\x00" not in a and isinstance(b, str) and b and "\x00" not in b):
        return False
    pa, pb = os.path.abspath(a), os.path.abspath(b)
    if pa == pb:
        return True
    return (not os.path.islink(pa) and not os.path.islink(pb)
            and os.path.realpath(pa) == os.path.realpath(pb))


def _layer_output_role(entry, layer_path):
    """Whether `entry` directly produced `layer_path` as its primary selected output ("selected"),
    another authorized output in `jobs.made_files` ("secondary"), or not at all (None)."""
    from freedirector.harness.jobs import OUTPUTS, made_files
    name = entry.get("tool")
    res = entry.get("result")
    key = OUTPUTS.get(name)
    if not key or not isinstance(res, dict) or res.get("dry_run") or res.get("error"):
        return None
    if _same_layer_path(res.get(key), layer_path):
        return "selected"
    if any(_same_layer_path(p, layer_path) for p in made_files(name, res)):
        return "secondary"
    return None


def _export_field(args, res, key, valid):
    """Non-conflicting validated value from export arguments/result; None if absent, False on conflict/invalid."""
    vals = []
    for side in (args, res):
        if key in side and side[key] is not None:
            v = side[key]
            if not valid(v):
                return False
            vals.append(v)
    if not vals:
        return None
    return vals[0] if len(set(vals)) == 1 else False


def _valid_interval(value):
    """Normalized half-open [lo, hi] strict-int frame interval, or None if invalid."""
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and type(value[0]) is int and type(value[1]) is int and 0 <= value[0] < value[1]):
        return [value[0], value[1]]
    return None


def _raw_video_stamp(ev):
    """Explicit provenance video_stamp field on an evidence payload, if present."""
    obs = ev.get("observations") if isinstance(ev, dict) else None
    prov = obs.get("provenance") if isinstance(obs, dict) else None
    return prov.get("video_stamp") if isinstance(prov, dict) else None


def _video_stamp_matches(stamp, layer_path):
    """True unless an explicit provenance video_stamp conflicts with `layer_path`."""
    if stamp is None:
        return True
    if not isinstance(stamp, dict):
        return False
    if "path" in stamp and stamp["path"] is not None and not _same_layer_path(stamp["path"], layer_path):
        return False
    if "path_sha256" in stamp and stamp["path_sha256"] is not None:
        import hashlib
        if not isinstance(stamp["path_sha256"], str):
            return False
        pa = os.path.abspath(layer_path)
        candidates = {pa}
        if not os.path.islink(pa):
            candidates.add(os.path.realpath(pa))
        if not any(hashlib.sha256(p.encode("utf-8", "surrogateescape")).hexdigest() == stamp["path_sha256"]
                   for p in candidates):
            return False
    return True


def _stamps_conflict(a, b):
    """True if two video_stamp dicts for the same path disagree on any shared file-identity field."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    for key in ("dev", "ino", "size", "mtime_ns", "ctime_ns", "sample_sha256"):
        if key in a and key in b and a[key] is not None and b[key] is not None:
            if type(a[key]) is not type(b[key]) or a[key] != b[key]:
                return True
    return False


def _layer_evidence_matches(ev, *, layer_path, export_source, export_interval,
                            explicit_sources=(), explicit_intervals=()):
    """Metadata-only consistency check for layer visual evidence against an export_video call.
    Legacy metadata without observations passes when path and any explicit source/interval match;
    where present, conflicting explicit source, video_stamp, or visible_interval is rejected."""
    if not isinstance(ev, dict) or ev.get("dry_run") or ev.get("error"):
        return False
    if export_source is False or export_interval is False:
        return False
    sources = [s for s in explicit_sources if s is not None]
    if "source" in ev and ev["source"] is not None:
        sources.append(ev["source"])
    intervals = [iv for iv in explicit_intervals if iv is not None]

    obs = ev.get("observations")
    if obs is not None:
        if not isinstance(obs, dict):
            return False
        if "visible_interval" in obs and obs["visible_interval"] is not None:
            intervals.append(obs["visible_interval"])
        prov = obs.get("provenance")
        if prov is not None:
            if not isinstance(prov, dict):
                return False
            if "source" in prov and prov["source"] is not None:
                sources.append(prov["source"])
            if "video_stamp" in prov and prov["video_stamp"] is not None:
                if not _video_stamp_matches(prov["video_stamp"], layer_path):
                    return False

    for src in sources:
        if not isinstance(src, str) or not src:
            return False
        if export_source is not None and src != export_source:
            return False
    if len(set(sources)) > 1:
        return False

    norm_intervals = []
    for iv in intervals:
        norm = _valid_interval(iv)
        if norm is None:
            return False
        if export_interval is not None and norm != export_interval:
            return False
        norm_intervals.append(tuple(norm))
    return len(set(norm_intervals)) <= 1


def _select_layer_evidence(call, final, program):
    """Select direct, non-conflicting visual evidence (`producer_tool`, `look`, `check`) for a
    `export_video(layer_video=...)` delivery strictly from program metadata (no media I/O)."""
    from freedirector.harness.jobs import layer_source, made_files
    export_args = call.get("arguments") or {}
    export_res = call.get("result") if isinstance(call.get("result"), dict) else {}
    raw_layer = export_args["layer_video"]
    if "\x00" in raw_layer:
        return None, None, None
    layer_path = os.path.abspath(raw_layer)
    if ("layer_video" in export_res and export_res["layer_video"] is not None
            and not _same_layer_path(export_res["layer_video"], layer_path)):
        return None, None, None

    export_source = _export_field(export_args, export_res, "edited", lambda v: isinstance(v, str) and bool(v))
    start = _export_field(export_args, export_res, "start", lambda v: type(v) is int and v >= 0)
    frames = _export_field(export_args, export_res, "frames", lambda v: type(v) is int and v > 0)
    if export_source is False or start is False or frames is False:
        return None, None, None
    export_interval = [start, start + frames] if (start is not None and frames is not None) else None

    chronological = list(reversed(_makers(program)))
    export_idx = None
    for i in range(len(chronological) - 1, -1, -1):
        c = chronological[i]
        if c["tool"] == "export_video" and final in made_files("export_video", c["result"]):
            export_idx = i
            break

    # Latest direct producer of `layer_path` before this export (never recursing through ancestry).
    prod = prod_role = None
    prod_idx = -1
    search_end = export_idx if export_idx is not None else len(chronological)
    for i in range(search_end - 1, -1, -1):
        role = _layer_output_role(chronological[i], layer_path)
        if role is not None:
            prod, prod_role, prod_idx = chronological[i], role, i
            break

    # Stop accepting post-export rechecks if a later producer overwrote the same path.
    recheck_limit = len(chronological)
    if export_idx is not None:
        for i in range(export_idx + 1, len(chronological)):
            if _layer_output_role(chronological[i], layer_path) is not None:
                recheck_limit = i
                break

    producer_tool = prod["tool"] if prod is not None else None
    prod_res = prod.get("result") if (prod is not None and isinstance(prod.get("result"), dict)) else None
    prod_look = prod_res.get("look") if (prod_res is not None and prod_role == "selected") else None
    prod_check = prod_res.get("check") if (prod_res is not None and prod_role == "selected") else None
    prod_look_stamp = _raw_video_stamp(prod_look)
    prod_check_stamp = _raw_video_stamp(prod_check)
    prod_stamp_for_layer = next(
        (s for s in (prod_look_stamp, prod_check_stamp)
         if isinstance(s, dict) and _video_stamp_matches(s, layer_path)),
        None,
    )

    def matching_check_edit(entry):
        if entry["tool"] != "check_edit":
            return None
        args = entry.get("arguments") or {}
        res = entry.get("result")
        if not isinstance(res, dict) or not _same_layer_path(args.get("edited"), layer_path):
            return None
        if "edited" in res and res["edited"] is not None and not _same_layer_path(res["edited"], layer_path):
            return None
        if not _layer_evidence_matches(
            res, layer_path=layer_path, export_source=export_source, export_interval=export_interval,
            explicit_sources=(args.get("source"),), explicit_intervals=(args.get("interval"),),
        ):
            return None
        return res

    pre_look = None
    for i in range(search_end - 1, prod_idx, -1):
        pre_look = matching_check_edit(chronological[i])
        if pre_look is not None:
            break

    pre_stamp = _raw_video_stamp(pre_look) if pre_look is not None else None
    export_stamp = pre_stamp if isinstance(pre_stamp, dict) else prod_stamp_for_layer

    look = pre_look
    if export_idx is not None:
        for i in range(recheck_limit - 1, export_idx, -1):
            post_look = matching_check_edit(chronological[i])
            if post_look is not None and not _stamps_conflict(export_stamp, _raw_video_stamp(post_look)):
                look = post_look
                break

    check = None
    if prod is not None and prod_role == "selected" and prod_res is not None:
        prod_args = prod.get("arguments") or {}
        prod_sources = (layer_source(prod["tool"], prod_args), prod_res.get("source"))
        prod_look_ok = True
        if isinstance(prod_look, dict):
            prod_look_ok = _layer_evidence_matches(
                prod_look, layer_path=layer_path, export_source=export_source, export_interval=export_interval,
                explicit_sources=prod_sources,
            )
            if look is None and prod_look_ok:
                look = prod_look
        if isinstance(prod_check, dict):
            look_stamp = _raw_video_stamp(look) if (look is not None and look is not prod_look) else None
            stamp_ok = (prod_look_ok
                        and not _stamps_conflict(prod_look_stamp, prod_check_stamp)
                        and not _stamps_conflict(prod_look_stamp, look_stamp)
                        and not _stamps_conflict(prod_check_stamp, look_stamp))
            if stamp_ok and _layer_evidence_matches(
                prod_check, layer_path=layer_path, export_source=export_source, export_interval=export_interval,
                explicit_sources=prod_sources,
            ):
                check = prod_check

    return producer_tool, look, check


def _makers(program):
    """The calls of a session's program (its file) that may have made a job or a video, last first: those with a
    result, but status and wait, which report on a job another call made (else a final queued without waiting would be
    read as its wait's request, which names no words). None before the program has a file: the session's code made
    no call of the harness (a clip it wrote from the take's own frames)."""
    from freedirector.harness import program as programs
    if not os.path.exists(program):
        return []
    return [c for c in reversed(programs._read(program)[1]) if "result" in c and c["tool"] not in ("status", "wait")]


def _last_request(program):
    """The session's last call whose job names words to check a clip no call made against (an edit by kind's kinds,
    or its request's words), and the job; (None, None) when none does."""
    from freedirector.harness import program as programs
    for c in _makers(program):
        for job in reversed(list(programs._jobs(c["result"]))):
            if (client.record(job) or {}).get("job", {}).get("kinds") or _request_entry(c["arguments"], 1):
                return c, job
    return None, None


def _request_entry(args, frames):
    """A request's entry for the look check of its run, over the whole take of `frames` frames (or the request's
    shots): a chain's words (expect, else phrase) on its query and points; else the first words a pass pulls in
    (region_bias) on the first detector query of its masks, or asked of the whole frame (FRAME); None for a request
    that names no words."""
    from freedirector.harness.verification import verify
    if args.get("expect") or args.get("phrase"):
        words, subject = args.get("expect") or args["phrase"], args.get("query")
    else:
        pulls = [p["phrase"] for bias in T._found(args, "region_bias") for p in bias if p.get("phrase")]
        if not pulls:
            return None
        words, subject = pulls[0], next((d["query"] for d in T._found(args, "detector") if d.get("query")), None)
    return {"name": "final", "kind": "replace" if subject else "look", "query": subject or FRAME, "phrase": words,
            "time": [0.0, round(frames / verify.FPS, 3)],
            **{k: args[k] for k in ("shots", "at") if args.get(k) and subject}}


def _keep_pixels(spec, parts, source, n, h, w):
    """What finish_edit keeps beyond the region, as bool pixels [n, h, w]: a tracked detector's own pixels when the
    spec is only its mask file (for a union, each member's), else the spec's cells."""
    import torch
    import torch.nn.functional as F
    from freedirector.vision import regions, seams
    if list(spec) == ["union"]:
        return torch.stack([_keep_pixels(s, parts, source, n, h, w) for s in spec["union"]]).any(0)
    files = [v for k, v in spec.items() if k in ("file", "latent_file")]
    px = files[0][:-3] + "_px.npz" if len(spec) == 1 and files else None
    if px and os.path.exists(px):
        p = torch.from_numpy(regions.load_pixels(px))
        if tuple(p.shape[1:]) != (h, w):
            p = F.interpolate(p.float()[:, None], size=(h, w), mode="nearest")[:, 0] > 0.5
        return p[torch.arange(n).clamp(max=len(p) - 1)]
    masks, src, cv = parts
    grid, _ = masks.grid_mask(spec, source, src, cv)
    return seams.to_pixels(grid.cpu(), n, h, w)


def _rerendered(edited, original, weight):
    """The latent cells [F, H, W] that differ between the edited take and the original take (every pass of a chain
    holds the rest bit for bit), or, when the original is not a take, those the edited job re-rendered."""
    import torch
    paths = [os.path.join(client.job_dir(j), "traj.pt") for j in (edited, original)]
    if os.sep in original or original.endswith(".mp4") or not all(os.path.exists(p) for p in paths):
        return weight > 0
    za, zb = (torch.load(p, map_location="cpu", mmap=True, weights_only=True)["video"] for p in paths)
    if za.shape != zb.shape:
        return weight > 0
    return (za != zb).any(0)


@tool("finish_edit", "act", """
Pixel finishing, after the last latent edit: the edit set back into the original where it only re-drew it. The
model re-draws everything it re-renders, so a region's surroundings and a margin's band come back with the same
scene in new texture, often a little off in colour; finishing keeps the edit on the edited job's region (and on every
earlier pass's of its chain back to `original`: repairs and latent edits made one on another) and wherever else it
shows new content (a difference from the original, CIELAB delta E between means over a latent cell, above the
edit's own split between re-drawn and new: Otsu's over what it re-rendered; `threshold` only raises it), plus the
new subject's own pixels if `query` names it (every instance, followed by the tracker in the edit; or `keep`, a
mask), and brings back the original's pixels everywhere else, the edit fading into them over one latent cell. With
`trim` the region is trimmed too: where the model drew a new subject inside an old one's outline (a robot arm in a
human arm's region), the outline's re-drawn background comes back off at its edge, and only the new content (gaps
up to two latent cells closed, specks under one opened) and the kept subject's pixels stay, each pixel held a video
frame either way, fainter new content (a shadow) fading in. A trim brings the original back wherever the edit changed
it little, the old subject too: when the edit replaced one, keep both subjects' tracked masks (a union of the new
one's, made in the edit, and the old one's, in the original). Only latent cells the edit (or any pass of a chain
since `original`) re-rendered can be kept. It writes an mp4 (with the edit's sound), not a take: nothing branches
from it, so run it last. Returns the share of the frame taken from the edit, the share of the margin band (and
with trim, of the region) set back to the original, and check_seams' cuts along the finished edge (one there means
new content was cut: name it in `query`; trimmed, that edge is the subject's outline, its own contrast counted
too).""", dict(
    edited={**S.JOB, "description": "the last edit, a finished branch or repair, or a latent_edit after one (its "
            "region is that run's and its ops' masks)"},
    original={**S.VIDEO, "description": "the take set back (default the edited job's source; for a chain, the take "
              "it started from)"},
    query={"type": "string", "description": "the new subject (every instance: both arms of a pair), followed by the "
           "tracker in the edit"},
    keep={**S.MASK, "description": "instead of query, what to keep beyond the region (a tracked mask's own pixels, "
          "each member's for a union): " + S.MASK["description"]},
    threshold=VISIBLE,
    trim={"type": "boolean", "description": "set the region back too where it only re-drew the take (default false: "
          "the region is kept whole)"},
    out={"type": "string", "description": "the mp4 to write (default runs/harness/finish/<edited>_<digest>.mp4)"}),
      required=["edited"])
def finish_edit(edited, original=None, query=None, keep=None, threshold=5.0, trim=False, out=None, dry_run=False):
    if query and keep:
        raise ToolError("finish_edit keeps the region, what changed visibly and one more thing: query (the new "
                        "subject's pixels) or keep (a mask), not both")
    rec = client.record(edited)
    if dry_run and rec is None and client.video(edited) != edited:
        return {"dry_run": True, "edited": edited, "original": original, "query": query, "keep": keep}
    rec = rec or T._finished(edited, edit=True)
    source = rec["job"]["source"]
    original = original or source
    po, pe = T._existing_video(original, dry_run), T._existing_video(edited, dry_run)
    notes = []
    raw_spec = {"detector": {"query": query, "all": True, "track": True, "video": edited}} if query else keep
    if dry_run:
        spec = T._resolve(raw_spec, source, True, notes) if raw_spec else None
        made = [po, spec, threshold] + (["trim"] if trim else [])
        path = out or os.path.join(client.OUT, "finish", f"{T._slug(edited)}_{T._digest(made, 8)}.mp4")
        return T._with_notes({"dry_run": True, "edited": pe, "original": po, "keep": spec, "out": path}, notes)
    if raw_spec:
        from freedirector.vision import maskspec
        errors = maskspec.problems(raw_spec)
        if errors:
            raise ToolError("; ".join(errors))
    import torch
    from freedirector.codecs import media
    from freedirector.vision import seams
    from freedirector.codecs import viz
    region, band, parts = _chain_parts(rec, original)
    weight = region if band is None else (region + band).clamp(0, 1)
    canvas = T._canvas(edited)
    orig_is_external = client.video(original) == original and client.record(original) is None
    fo = _read_grid(po, canvas, allow_longer=orig_is_external, label="original")
    fe = _read_grid(pe, canvas, allow_longer=False, label="edited")
    spec = T._resolve(raw_spec, source, False, notes) if raw_spec else None
    made = [po, spec, threshold] + (["trim"] if trim else [])
    path = out or os.path.join(client.OUT, "finish", f"{T._slug(edited)}_{T._digest(made, 8)}.mp4")
    n, h, w = fe.shape[:3]
    core = seams.to_pixels(region, n, h, w)
    open_px = seams.to_pixels(_rerendered(edited, original, weight).float(), n, h, w)
    diff = seams.differences(fo, fe)
    content = max(threshold, seams.otsu(diff[open_px]))
    own = _keep_pixels(spec, parts, source, n, h, w) & open_px if spec else None
    if trim:
        alpha = seams.matte(diff, open_px, content, own)
    else:
        kept = core | ((diff >= content) & open_px)
        alpha = seams.alpha(kept if own is None else kept | own)
    frames = seams.finish(fo, fe, alpha)
    silent = path[:-4] + ".silent.mp4"
    viz.write_video(T._writable(silent), frames, crf=12)
    media.mux_audio(silent, pe, path)
    os.remove(silent)
    step, new, _ = seams.scores(fo, frames, alpha >= 0.5, seams.LATENT // 2)
    cut = seams.cut(step, new)
    res = {"video": path, "edited": pe, "original": po, "content_threshold": round(content, 1),
           "from_edit": round(float(alpha.mean()), 4),
           "seam_cells": int(seams.hits(cut, threshold).sum()),
           "seam_excess": round(seams.excess(cut, threshold), 1), "edge_cells": int(torch.isfinite(step).sum())}
    if band is not None:
        in_band = seams.to_pixels(band / max(float(band.max()), 1e-8), n, h, w) & ~core
        res["band_set_back"] = round(float((alpha[in_band] < 0.5).float().mean()), 4) if in_band.any() else 0.0
    if trim:
        res["region_set_back"] = round(float((alpha[core] < 0.5).float().mean()), 4) if core.any() else 0.0
    res["sheet"] = media.contact_sheet(torch.from_numpy(frames), T._writable(path[:-4] + "_sheet.png"), width=320,
                                       title=f"{T._slug(edited)} finished")
    return T._with_notes(res, notes)
