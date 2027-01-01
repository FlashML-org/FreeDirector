# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Authorized holds of static animation elements. Every address is an observed integer YUV sample."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import av
import cv2 as cv
import numpy as np

from freedirector import film
from freedirector.codecs.clip import FPS
from freedirector.film import soundtrack
from freedirector.film.plate import digest, native
from freedirector.harness import client
from freedirector.harness.registry import ToolError
from freedirector.harness.tools import _finished


class Unsafe(ValueError):
    def __init__(self, frame, reason, kind="visibility", **measurements):
        self.frame, self.kind, self.measurements = frame, kind, measurements
        super().__init__(reason)


def _native(frame):
    if frame.format.name != "yuv420p":
        raise ToolError("need an 8-bit native YUV 4:2:0 worker decode")
    return frame.to_ndarray()


def planes(frame):
    h = frame.shape[0]*2//3
    u, v = np.split(frame[h:].reshape(h, -1), 2)
    return frame[:h], u, v


def rectangle(box, h, w):
    x, y, r, d = box
    if not 0 <= x < r <= 1 or not 0 <= y < d <= 1:
        raise ToolError("use normalized [left, top, right, bottom] boxes")
    m = np.zeros((h, w), bool)
    m[int(y*h):int(np.ceil(d*h)), int(x*w):int(np.ceil(r*w))] = True
    return m


def safe_blocks(mask):
    h, w = mask.shape[-2:]
    return mask.reshape(*mask.shape[:-2], h//2, 2, w//2, 2).all((-3, -1))


def _expand(mask):
    return mask.repeat(2, -2).repeat(2, -1)


def translation(origin, current, mask, frame, *, drawing=False):
    def unsafe(camera, prop):
        if drawing:
            return Unsafe(frame, "Camera check passed. " + prop, "drawing")
        return Unsafe(frame, camera, "camera")

    points = cv.goodFeaturesToTrack(origin, 600, .0005, 5, mask=mask.astype("uint8"))
    if points is None or len(points) < 6:
        raise unsafe("Too few stationary corners. Give separate textured scenery boxes.",
                     "Too few corners on the prop. Check its contour and anchor.")
    dest, status, _ = cv.calcOpticalFlowPyrLK(origin, current, points, None, winSize=(27, 27), maxLevel=4)
    good = status.ravel().astype(bool)
    if good.sum() < 6:
        raise unsafe("Insufficient scenery matches. Shorten the exposure.",
                     "Insufficient prop matches. Check visibility against the anchor.")
    src, dst = points[good].reshape(-1, 2), dest[good].reshape(-1, 2)
    model, keep = cv.estimateAffinePartial2D(src, dst, ransacReprojThreshold=1.)
    if model is None or keep.sum() < max(6, .6*len(src)) or np.linalg.norm(model[:, :2]-np.eye(2)) > .022:
        raise unsafe("Unstable scenery geometry, scale or rotation. Split at camera changes.",
                     "The prop does not align with the anchor. Check for deformation or occlusion. "
                     "Repair changes to the drawing on the original trajectory before a hold.")
    delta = (dst-src)[keep.ravel().astype(bool)]
    return np.median(delta, axis=0), len(delta)


def measure(y, patches, anchor, first, moving):
    """Register every observation directly to the anchor. Never accumulate noisy increments."""
    masks = [rectangle(p, *y.shape[1:]) for p in patches]
    if not masks:
        raise ToolError("give a textured scenery patch")
    if moving and (len(masks) < 2 or all((m & masks[0]).any() for m in masks[1:])):
        raise ToolError("a pan requires at least two separated stationary patches")
    shifts, counts = [], []
    for i, im in enumerate(y):
        parts = [translation(y[anchor], im, m, first+i) for m in masks]
        offsets, votes = zip(*parts)
        offsets = np.asarray(offsets)
        offset = np.median(offsets, axis=0)
        if np.max(np.linalg.norm(offsets-offset, axis=1)) > .8 or (not moving and np.linalg.norm(offset) > .8):
            raise Unsafe(first+i, "Camera motion or parallax. Use a measured pan or shorter stationary runs.",
                         "camera", shift_px=offset.tolist())
        for m in masks:
            v, u = np.where(m)
            r, d = np.rint(offset).astype(int)
            ok = (v+d >= 0) & (u+r >= 0) & (v+d < im.shape[0]) & (u+r < im.shape[1])
            if ok.mean() < .5 or abs(float(im[v[ok]+d, u[ok]+r].mean()-y[anchor, v[ok], u[ok]].mean())) > 12:
                raise Unsafe(first+i, "lighting or visibility changed. Choose a shorter exposure")
        shifts.append(offset if moving else [0., 0.])
        counts.append(sum(votes))
    return np.array(shifts), counts


def exposures(centres, camera, starts, anchor):
    """Keep measured pose changes and round on the 4:2:0 grid."""
    if not starts or starts[0] != 0 or any(a >= b for a, b in zip(starts, starts[1:]+[len(centres)])):
        raise ToolError("exposures must start at first and increase within the interval")
    local = np.asarray(centres) - camera
    for lo, hi in zip(starts, starts[1:]+[len(local)]):
        local[lo:hi] = np.median(local[lo:hi], axis=0)
    absolute = local + camera
    return 2*np.rint((absolute-absolute[anchor])/2).astype(np.int32)


def addresses(visible, offsets, anchor, prop=False):
    """One donor per set coordinate. A prop drawing must be visible throughout."""
    n, h, w = visible.shape
    dx, dy = offsets.max(0)
    dw, dh = offsets.max(0)-offsets.min(0)
    world = np.full((h+dh, w+dw), -1, np.int32)
    def window(t):
        x, y = dx-offsets[t, 0], dy-offsets[t, 1]
        return world[y:y+h, x:x+w]
    if prop:
        window(anchor)[visible[anchor]] = anchor
        for t in range(n):
            u, v = offsets[t]-offsets[anchor]
            a = window(anchor)
            y, x = np.where(a >= 0)
            ok = (x+u >= 0) & (x+u < w) & (y+v >= 0) & (y+v < h)
            ok[ok] &= visible[t, y[ok]+v, x[ok]+u]
            a[y[~ok], x[~ok]] = -1
    else:
        for t in [anchor, *range(n)]:
            part = window(t)
            part[visible[t] & (part < 0)] = t
    return np.stack([np.where(visible[t], window(t), -1) for t in range(n)])


def coverage(requested, held, first):
    """Count the entire requested contour after vetoing unsafe chroma blocks."""
    rows = []
    for i, (want, have) in enumerate(zip(requested, held, strict=True)):
        rows.append(dict(frame=first+i, requested=int(want.sum()), uncovered=int((want & ~have).sum())))
    return rows


def _layer(spec, raw, donor, canvas):
    w, h, n = canvas
    first, end, kind = spec["first"], spec["end"], spec["kind"]
    if not 0 <= first < end <= n or end-first < 2:
        raise ToolError("use at least two frames inside one shot")
    prop = kind in ("prop", "exposure")
    moving = kind in ("pan", "exposure")
    region = rectangle(spec["box"], h, w)
    allow = np.ones((end-first, h, w), bool)
    for box in spec.get("protect", []):
        allow[:, rectangle(box, h, w)] = False
    if "protect_pixels" in spec:
        from freedirector.vision.regions import load_pixels
        excluded = load_pixels(spec["protect_pixels"])
        if excluded.shape != (n, h, w):
            raise ToolError("foreground guard must span the whole job")
        allow &= ~excluded[first:end]
    contour = None
    if "contour" in spec:
        from freedirector.vision.regions import load_pixels
        contour = load_pixels(spec["contour"])
        if contour.shape != (n, h, w):
            raise ToolError("contour must span the whole job")
        contour = contour[first:end]
        allow &= contour
    y = np.stack([planes(a)[0] for a in raw[first:end]])
    for i in range(1, len(y)):
        delta = cv.absdiff(y[i-1], y[i])
        if delta.mean() > 18 and (delta > 18).mean() > .4:
            raise Unsafe(first+i, "possible cut or flash. Start a new observation bank")
    candidates = [i for i in range(len(y)) if first+i not in spec.get("caption_frames", [])]
    if "anchor" in spec:
        anchor = spec["anchor"]-first
    elif prop and candidates:
        samples = y[:, region]
        mid = np.median(samples, axis=0)
        anchor = min(candidates, key=lambda k: np.abs(samples[k]-mid).mean())
    else:
        anchor = 0
    if anchor not in candidates:
        raise Unsafe(first, "choose an anchor outside the caption frames, inside this shot")
    patches = spec.get("scenery") or [spec["box"]]
    camera, votes = measure(y, patches, anchor, first, moving)
    info = dict(anchor=anchor+first, camera=camera.tolist(), inliers=votes, first=first, end=end, kind=kind)
    # Object motion is distinct from the camera, especially in a loose scenery box.
    object_mask = allow[anchor] & region
    requested = safe_blocks(allow) if contour is not None and prop else None
    if kind == "exposure":
        centres = []
        for i, image in enumerate(y):
            pos, _ = translation(y[anchor], image, object_mask, first+i, drawing=True)
            centres.append(pos)
        starts = [i-first for i in spec.get("exposures", [])]
        motion = exposures(centres, camera, starts, anchor)
        errors = np.linalg.norm(motion - np.array(centres), axis=1)
        if errors.max() > 3:
            raise Unsafe(first + int(errors.argmax()), "rigid motion disagrees with the exposures. Split at pose changes")
        info.update(centres=np.array(centres).tolist(), exposures=starts)
    else:
        motion = camera
    if prop and spec.get("donor"):
        raise ToolError("a prop drawing must come from this worker decode")
    if kind == "exposure":
        for t, (u, v) in enumerate(motion):
            shifted = np.zeros_like(region)
            yy, xx = np.where(region)
            if (xx+u).min() < 0 or (xx+u).max() >= w or (yy+v).min() < 0 or (yy+v).max() >= h:
                raise Unsafe(first+t, "prop leaves the canvas. Split the exposure")
            shifted[yy+v, xx+u] = True
            allow[t] &= shifted
    else:
        allow &= region
    safe = safe_blocks(allow)
    if donor is not raw:
        ref = np.stack([planes(a)[0] for a in donor[first:end]])
        deviation = np.median(np.abs(y[:, region].astype(float) - ref[:, region]), axis=1)
        if deviation.max() > 12:
            raise Unsafe(first + int(deviation.argmax()), "archived scenery does not agree with the job")
    if requested is None:
        requested = safe
    data = dict(requested=requested)
    for plane, scale, visible in [("y", 1, _expand(safe)), ("uv", 2, safe)]:
        off = np.rint(motion/scale).astype(np.int32)
        labels = addresses(visible, off, anchor, prop)
        if plane == "y":
            rows = coverage(_expand(requested), labels >= 0, first)
            missed = [r["frame"] for r in rows if r["uncovered"]]
            if missed:
                error = Unsafe(missed[0], "Requested pixels lost. Split at pose changes or correct the contour.")
                error.coverage = rows
                raise error
        for k, row in enumerate(labels):
            if not (row >= 0).any():
                raise Unsafe(first+k, "no continuously visible area. Recheck guards and observation")
        data["offset_"+plane] = off
        data["frame_"+plane] = np.where(labels < 0, -1, labels+first)
    if kind == "prop":
        for i, image in enumerate(y):
            delta, _ = translation(y[anchor], image, object_mask, first+i, drawing=True)
            if np.linalg.norm(delta) > .8:
                raise Unsafe(first+i, "Drawing moved. Split into observed exposures.", "drawing",
                             shift_px=delta.tolist())
            change = cv.absdiff(y[anchor], image)
            if contour is None:
                # A wide box can follow the scenery even while the drawing jumps.
                # Apply the same residual test locally, counting only jointly visible pixels.
                changed = object_mask & allow[i] & (change > 20)
                local = cv.boxFilter(changed.astype(np.float32), -1, (16, 16), borderType=cv.BORDER_CONSTANT)
                if local.max() > .12:
                    raise Unsafe(first+i, "Local change inside the box. Give a tight contour or split at the pose change.",
                                 "drawing", local_changed_fraction=float(local.max()))
            changed_share = float((change[object_mask] > 20).mean())
            if changed_share > .12:
                raise Unsafe(first+i, "Drawing changed inside its contour. Recheck the pose.", "drawing",
                             changed_fraction=changed_share)
    data["visible"] = safe
    return info, data


def _read(job, canvas):
    return [_native(f) for f in film._decoded(client.video(job), canvas)]


def _render(raw, layers, frame):
    out = raw[frame].copy()
    result = planes(out)
    owned = [np.zeros_like(a, bool) for a in result]
    for info, maps, donor in layers:
        if not info["first"] <= frame < info["end"]:
            continue
        k = frame-info["first"]
        for j, name in enumerate(("y", "uv", "uv")):
            labels, off = maps["frame_"+name][k], maps["offset_"+name]
            if (owned[j] & (labels >= 0)).any():
                raise Unsafe(frame, "overlapping holds. Keep the prop and scenery disjoint")
            for t in np.unique(labels[labels >= 0]):
                i = t-info["first"]
                if not 0 <= i < len(off):
                    raise Unsafe(frame, "donor crosses the shot boundary")
                dx, dy = off[i]-off[k]
                y, x = np.where(labels == t)
                yy, xx = y+dy, x+dx
                if xx.min() < 0 or yy.min() < 0 or yy.max() >= len(labels) or xx.max() >= labels.shape[1]:
                    raise Unsafe(frame, "donor address is outside the canvas")
                result[j][y, x] = planes(donor[t])[j][yy, xx]
            owned[j] |= labels >= 0
    return out, owned


def _write(path, raw, layers, canvas):
    w, h, n = canvas
    with av.open(str(path), "w", format="mp4") as out:
        stream = out.add_stream("libvpx-vp9", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"lossless": "1", "cpu-used": "5", "lag-in-frames": "0", "threads": "4"}
        for i in range(n):
            array, _ = _render(raw, layers, i)
            frame = av.VideoFrame.from_ndarray(array, format="yuv420p")
            frame.pts = i
            out.mux(stream.encode(frame))
        out.mux(stream.encode())


def _audio(path):
    with av.open(str(path)) as stream:
        if not stream.streams.audio:
            return []
        return [soundtrack._stamp(p) for p in soundtrack._packets(stream, stream.streams.audio[0])]


def _verify_crop(original, output, canvas, delivery):
    """The map uses the entire working grid. Compare every delivered YUV sample on its native rectangle."""
    visible = film._decoded(str(output), delivery["canvas"])
    working = film._decoded(str(original), canvas)
    for i, frame in enumerate(visible):
        raw = _native(next(working))
        if delivery.get("source_box"):
            raw = soundtrack._crop420(raw, delivery["source_box"])
        if not np.array_equal(_native(frame), raw):
            raise ToolError(f"animation delivery differs from the verified grid at frame {i}")


def _check_maps(info, data):
    first, end = info["first"], info["end"]
    for name in ("y", "uv"):
        labels = data["frame_"+name]
        visible = data["visible"]
        if name == "y":
            visible = _expand(visible)
        if len(labels) != end-first or labels.shape != visible.shape:
            raise ToolError("invalid observation dimensions")
        # Rebuild the observation bank from the safe footprints, including both ends of each address.
        expected = addresses(visible, data["offset_"+name], info["anchor"]-first,
                             info["kind"] in ("prop", "exposure"))
        if not np.array_equal(labels, np.where(expected < 0, -1, expected+first)):
            raise ToolError("a held address changed donor, crossed a guard or left the shot")


def verify(folder, record):
    """Read back the published stream. Enumerate the held and untouched samples independently."""
    worker, display = folder/"job_decode.mp4", folder/"edited.mp4"
    for path in (worker, display, folder/"observations.npz"):
        if digest(path) != record["files"][path.name]:
            raise ToolError(f"changed hold artifact {path.name}")
    canvas = record["canvas"]
    audio = _audio(worker)
    expect_audio = not record.get("silent", False)
    if bool(audio) != expect_audio or audio != _audio(display):
        raise ToolError("AAC packet timing or content differs")
    if delivery := record.get("delivery"):
        working = folder/"worker_canvas.mp4", folder/"held_canvas.mp4"
        for video, out in zip(working, (worker, display)):
            if digest(video) != record["files"][video.name]:
                raise ToolError(f"changed hold artifact {video.name}")
            _verify_crop(video, out, canvas, delivery)
        worker, display = working
    layers = []
    raw = [_native(f) for f in film._decoded(str(worker), canvas)]
    with np.load(folder/"observations.npz", allow_pickle=False) as archive:
        for i, info in enumerate(record["layers"]):
            prefix = f"layer{i}_"
            maps = {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}
            _check_maps(info, maps)
            wanted = maps["requested"]
            if (not np.array_equal(wanted, maps["frame_uv"] >= 0)
                    or not np.array_equal(_expand(wanted), maps["frame_y"] >= 0)):
                raise ToolError("observation map lost requested coverage")
            donor = raw
            if "donor" in info:
                if digest(client.video(info["donor"])) != info["donor_sha256"]:
                    raise ToolError("archived donor file changed")
                donor = _read(info["donor"], canvas)
            layers.append((info, maps, donor))
    rows, issues = [], []
    for f, frame in enumerate(film._decoded(str(display), canvas)):
        held_errors = outside = 0
        count = []
        edge = 0
        for j, (current, original) in enumerate(zip(planes(_native(frame)), planes(raw[f]), strict=True)):
            seen = np.zeros_like(current, bool)
            name = "y" if j == 0 else "uv"
            for info, maps, donor in layers:
                k = f-info["first"]
                if not 0 <= k < info["end"]-info["first"]:
                    continue
                labels = maps["frame_"+name][k]
                offsets = maps["offset_"+name]
                selected = labels >= 0
                if (selected & seen).any():
                    raise Unsafe(f, "display layers overlap")
                seen |= selected
                for t in np.unique(labels[selected]):
                    y, x = np.where(labels == t)
                    sx, sy = offsets[k]
                    dx, dy = offsets[t-info["first"]]
                    expected = planes(donor[t])[j][y-sy+dy, x-sx+dx]
                    held_errors += int(np.count_nonzero(expected != current[y, x]))
            outside += int(np.count_nonzero((current != original)&~seen))
            count.append(int(seen.sum()))
            for axis in (0, 1):
                border = np.diff(seen, axis=axis)
                if border.any():
                    def contrast(v):
                        return np.abs(np.diff(v.astype(np.int16), axis=axis))[border]
                    edge = max(edge, int((contrast(current)-contrast(original)).max()))
        if held_errors or outside:
            raise Unsafe(f, "sample mismatch. Reject the display and recover the worker decode")
        if edge > 40:
            issues.append(f)
        rows.append(dict(frame=f, held=count, requested=count[0], uncovered=0,
                         held_mismatches=held_errors, outside_mismatches=outside,
                         added_edge_contrast=edge))
    from freedirector.film.review import _spans
    advice = "Trim the contour or widen the guard at the reported seam." if issues else "Hold verified. Keep both files."
    return dict(met=not issues, frames=len(rows), audio_packets=len(audio), next_step=advice,
                issues=[dict(kind="seam", frames=_spans(issues), count=len(issues), next_step=advice)] if issues else [],
                held_luma=sum(r["held"][0] for r in rows), held_chroma_pairs=sum(r["held"][1] for r in rows)), rows


def _receipt(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def checked(receipt, *, archive_only=False):
    if len(receipt) != 64 or any(c not in "0123456789abcdef" for c in receipt):
        raise ToolError("give the hold receipt digest")
    folder = Path(client.OUT, "animation", receipt)
    record = json.loads((folder/"manifest.json").read_text())
    if receipt != _receipt(record):
        raise ToolError("hold manifest changed")
    job = record["edited"]
    if not archive_only:
        live = Path(client.video(job))
        if not live.is_file() or digest(live) != record["worker_sha256"]:
            raise ToolError("live worker file changed or missing. Archive evidence alone cannot approve delivery")
    result, rows = verify(folder, record)
    if "delivery" in record:
        result["delivery"] = record["delivery"]
    if any(s["kind"] == "prop" and "contour" not in s for s in record["specs"]):
        result["prop_scope"] = "Rectangle checks only. Verify the drawing with a tight contour."
    if archive_only:
        result.update(met=None, next_step="Archive only. Recheck the live worker before delivery.")
    if rows != json.loads((folder/"frames.json").read_text()):
        raise ToolError("per-frame report differs")
    return dict(**result, worker_job=job, live_verified=not archive_only, receipt=receipt, manifest=str(folder/"manifest.json"), report=str(folder/"frames.json"),
                edited=str(folder/"edited.mp4"), raw=str(folder/"job_decode.mp4"), map=str(folder/"observations.npz"))


def hold(edited, specs, cuts):
    job, n = native(edited)
    if job["id"] == edited:
        raise ToolError("use a finished edit, with its original import for the soundtrack")
    if any(not 0 < c < n for c in cuts):
        raise ToolError("expected cuts inside the job")
    canvas = _finished(edited)["canvas"]
    tail = _finished(job["id"]).get("tail_frames")
    if tail is None:
        from freedirector.codecs.clip import import_tail
        tail = import_tail(job, n)
    box = job.get("source_box")
    silent = not soundtrack.has_soundtrack(job["path"])
    raw = _read(edited, canvas)
    layers, arrays = [], {}
    for i, spec in enumerate(specs):
        first, end = spec["first"], spec["end"]
        if any(first < c < end for c in cuts):
            raise Unsafe(first, "split the hold at every cut")
        donor = raw
        name = spec.get("donor")
        if name:
            if native(name)[0]["id"] != job["id"]:
                raise ToolError("the scenery donor must share the same import")
            donor = _read(name, canvas)
        info, data = _layer(spec, raw, donor, canvas)
        if name:
            info.update(donor=name, donor_sha256=digest(client.video(name)))
        layers.append((info, data, donor))
        arrays.update({f"layer{i}_{k}": v for k, v in data.items()})
    parent = Path(client.OUT, "animation")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp)
        np.savez_compressed(folder/"observations.npz", **arrays)
        held = folder/"held_canvas.mp4"
        _write(held, raw, layers, canvas)
        worker = client.video(edited)
        details = {}
        if silent:
            details["silent"] = True
        if box or tail:
            # Keep the maps and both decodes in job coordinates. Only publish the source samples.
            x, y, right, bottom = box or [0, 0, *canvas[:2]]
            details["delivery"] = dict(canvas=[right-x, bottom-y, n-tail], source_box=box)
            worker = shutil.copyfile(worker, folder/"worker_canvas.mp4")
        for video, output in [(worker, "job_decode.mp4"), (held, "edited.mp4")]:
            if box or tail or silent:
                soundtrack.interval(video, job["path"], job.get("start_s", 0.), folder/output, n, 0, n-tail,
                                    source_box=box)
            else:
                soundtrack.export(video, job["path"], job.get("start_s", 0.), folder/output, import_grid=(n, FPS))
        if not (box or tail):
            held.unlink()
        files = {p.name: digest(p) for p in folder.iterdir()}
        record = dict(edited=edited, canvas=canvas, files=files, layers=[a for a, _, _ in layers], cuts=cuts,
                      origin=0, native=-1, offset_units="integer plane samples", permissions="static animation",
                      worker_sha256=digest(client.video(edited)), specs=specs, **details)
        receipt = _receipt(record)
        (folder/"manifest.json").write_text(json.dumps(record, indent=2))
        _, rows = verify(folder, record)
        (folder/"frames.json").write_text(json.dumps(rows))
        if not (parent/receipt).exists():
            os.rename(folder, parent/receipt)
    return checked(receipt)
