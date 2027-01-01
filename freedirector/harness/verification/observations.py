# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Deterministic measurements on aligned visible RGB frames and binary latent masks.

Produces typed, JSON-safe observations only. Never emits semantic verdicts, never mutates files,
never changes global OpenCV thread settings, and never caches persistently across sessions.
"""
import hashlib
import math
import os
import pickle
import zipfile
import zlib
from pathlib import Path

from freedirector.harness import client
from freedirector.harness.tools import FPS

# Format and resource limits (not visual decisions):
# - FPS (24): canonical native clip grid.
# - MAX_SCAN_FRAMES (96): bounded on-demand read-only decode cap for short clips.
# - RIM_PX (6), NEAR_PX (40): spatial bands aligned with verify.beside (6-40 px exterior ring).
# - _SAMPLE_WINDOW (64 KiB x 4): bounded file-identity digest windows.
MAX_SCAN_FRAMES = 96
RIM_PX = 6
NEAR_PX = 40
_SAMPLE_WINDOW = 65536


def _strict_int(value):
    return type(value) is int


def is_binary_mask(arr):
    import numpy as np

    if not isinstance(arr, np.ndarray):
        return False
    if arr.dtype == np.bool_:
        return True
    if np.issubdtype(arr.dtype, np.integer):
        return bool(((arr == 0) | (arr == 1)).all())
    return False


def _file_stat(path):
    if not isinstance(path, str) or not path or not os.path.isfile(path):
        return None
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
        return {
            "path": real,
            "dev": int(st.st_dev),
            "ino": int(st.st_ino),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "ctime_ns": int(st.st_ctime_ns),
        }
    except OSError:
        return None


def _sample_digest(real, size):
    try:
        h = hashlib.sha256()
        with open(real, "rb") as fh:
            if size <= _SAMPLE_WINDOW * 4:
                h.update(fh.read())
            else:
                max_off = size - _SAMPLE_WINDOW
                for off in (0, max_off // 3, (2 * max_off) // 3, max_off):
                    fh.seek(off)
                    h.update(fh.read(_SAMPLE_WINDOW))
        return h.hexdigest()
    except OSError:
        return None


def _file_stamp(path, *, redact_path=False):
    """Lightweight file identity: realpath (or hash when redacted) + stat + bounded <=256 KiB sample digest."""
    meta = _file_stat(path)
    digest = _sample_digest(meta["path"], meta["size"]) if meta else None
    if not digest:
        return None
    if redact_path:
        meta["path_sha256"] = hashlib.sha256(meta.pop("path").encode("utf-8", "surrogateescape")).hexdigest()
    return {**meta, "sample_sha256": digest}


def _validate_visible_box(visible_box, width, height):
    if visible_box is None:
        return (0, 0, width, height)
    if (not isinstance(visible_box, (list, tuple)) or len(visible_box) != 4
            or not all(_strict_int(v) for v in visible_box)):
        return None
    x0, y0, x1, y1 = visible_box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        return None
    return (x0, y0, x1, y1)


def visible_box_of(source, canvas):
    """Return validated full-canvas visible box (x0, y0, x1, y1), or None if correspondence is unknown."""
    from freedirector.harness import ToolError
    from freedirector.harness.rendering.film import _import_record, _source_box

    if (not isinstance(canvas, (list, tuple)) or len(canvas) < 2
            or not (_strict_int(canvas[0]) and _strict_int(canvas[1]) and canvas[0] > 0 and canvas[1] > 0)):
        return None
    width, height = canvas[0], canvas[1]
    if not isinstance(source, str) or not client.ID.fullmatch(source):
        return (0, 0, width, height)
    try:
        owner = _import_record(source, dry_run=True)
        box = _source_box(owner)
    except ToolError:
        return None
    if box is None:
        return (0, 0, width, height)
    return _validate_visible_box(box, width, height)


def _downsample_visible(frame, vbox, size):
    import cv2

    vx0, vy0, vx1, vy1 = vbox
    return cv2.resize(frame[vy0:vy1, vx0:vx1], size, interpolation=cv2.INTER_AREA)


def _rank_transitions(ranked, limit=2):
    return [item for _, item in sorted(ranked, key=lambda x: (-x[0], x[1]["pair"]))[:limit]]


def unavailable(reason, *, expected=None, canvas=None, visible_box=None, frame_offset=0):
    """Structured unavailable pixel observation. Missing or invalid evidence never proves identity."""
    out = {
        "status": "unavailable",
        "complete": False,
        "frames": 0,
        "expected": int(expected) if _strict_int(expected) and expected >= 0 else 0,
        "coordinate_space": "full_canvas_px",
        "reason": str(reason),
    }
    if canvas is not None:
        out["canvas"] = [int(canvas[0]), int(canvas[1])]
    if visible_box is not None:
        out["visible_box"] = [int(v) for v in visible_box]
    if _strict_int(frame_offset) and frame_offset >= 0 and _strict_int(expected) and expected >= 0:
        out["visible_interval"] = [int(frame_offset), int(frame_offset + expected)]
    return out


def transition(prev, current, index, width, height, *, origin=(0, 0), full_canvas=None):
    """Extract the dominant bounded residual-transition component mapped to full-canvas half-open edges."""
    import cv2
    import numpy as np

    diff = cv2.absdiff(current, prev)
    d = np.clip(np.max(diff, axis=2), 0, 255).astype(np.uint8)
    if not d.any():
        return None
    _, binary = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num, lab, regions, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num <= 1:
        return None
    sums = np.bincount(lab.ravel(), weights=d.ravel())
    comp = int(np.argmax(sums[1:])) + 1
    x, y, w, h, area = map(int, regions[comp])
    if area <= 0:
        return None
    sx, sy = width / d.shape[1], height / d.shape[0]
    ox, oy = int(origin[0]), int(origin[1])
    bx0 = ox + int(x * sx)
    by0 = oy + int(y * sy)
    bx1 = ox + min(width, math.ceil((x + w) * sx))
    by1 = oy + min(height, math.ceil((y + h) * sy))
    if full_canvas is not None:
        fw, fh = int(full_canvas[0]), int(full_canvas[1])
        bx0 = max(0, min(bx0, fw - 1))
        by0 = max(0, min(by0, fh - 1))
        bx1 = max(bx0 + 1, min(bx1, fw))
        by1 = max(by0 + 1, min(by1, fh))
    return (
        float(sums[comp]),
        {
            "pair": [int(index - 1), int(index)],
            "box": [int(bx0), int(by0), int(bx1), int(by1)],
            "mean": int(round(float(sums[comp]) / area)),
        },
    )


def measure(before, after, masks, expected, threshold, *,
            visible_box=None, frame_offset=0, full_canvas=None, per_frame_out=None):
    """Scan all aligned visible frames in place without allocating another full RGB movie.

    Only exact decoded equality over complete comparable visible coverage yields
    complete=True and unequal_pixels=0. Missing, partial, or mismatched evidence fails safely.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return unavailable("opencv_unavailable", expected=expected, frame_offset=frame_offset)

    if not _strict_int(expected) or expected <= 0:
        return unavailable("invalid_expected_frames", expected=expected if _strict_int(expected) else 0)
    if not _strict_int(frame_offset) or frame_offset < 0:
        return unavailable("invalid_frame_offset", expected=expected)
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or threshold < 0):
        return unavailable("invalid_threshold", expected=expected, frame_offset=frame_offset)
    if before is None or after is None or masks is None:
        return unavailable("missing_inputs", expected=expected, frame_offset=frame_offset)
    try:
        len_before, len_after, len_masks = len(before), len(after), len(masks)
    except TypeError:
        return unavailable("malformed_inputs", expected=expected, frame_offset=frame_offset)
    if min(len_before, len_after, len_masks) <= 0:
        return unavailable("empty_inputs", expected=expected, frame_offset=frame_offset)

    try:
        a0 = np.asarray(before[0])
        b0 = np.asarray(after[0])
        m0 = np.asarray(masks[0])
    except (IndexError, TypeError, ValueError):
        return unavailable("malformed_frame", expected=expected, frame_offset=frame_offset)

    if a0.ndim != 3 or b0.ndim != 3 or a0.shape[2] != 3 or b0.shape[2] != 3:
        return unavailable("channel_mismatch", expected=expected, frame_offset=frame_offset)
    if a0.shape != b0.shape:
        return unavailable("shape_mismatch", expected=expected, frame_offset=frame_offset)
    if a0.dtype != np.uint8 or b0.dtype != np.uint8:
        return unavailable("dtype_mismatch", expected=expected, frame_offset=frame_offset)
    if m0.ndim != 2 or m0.shape != a0.shape[:2] or not is_binary_mask(m0):
        return unavailable("mask_mismatch", expected=expected, frame_offset=frame_offset)

    full_h, full_w = int(a0.shape[0]), int(a0.shape[1])
    if full_canvas is not None:
        if (not isinstance(full_canvas, (list, tuple)) or len(full_canvas) != 2
                or not all(_strict_int(v) for v in full_canvas)
                or (full_canvas[0], full_canvas[1]) != (full_w, full_h)):
            return unavailable("canvas_mismatch", expected=expected, canvas=(full_w, full_h),
                               frame_offset=frame_offset)

    vbox = _validate_visible_box(visible_box, full_w, full_h)
    if vbox is None:
        return unavailable("invalid_visible_box", expected=expected, canvas=(full_w, full_h),
                           frame_offset=frame_offset)

    vx0, vy0, vx1, vy1 = vbox
    vw, vh = vx1 - vx0, vy1 - vy0
    size = (max(1, vw // 4), max(1, vh // 4))
    threshold_sum = int(math.floor(threshold * 3))
    k6 = np.ones((2 * RIM_PX + 1, 2 * RIM_PX + 1), np.uint8)
    k40 = np.ones((2 * NEAR_PX + 1, 2 * NEAR_PX + 1), np.uint8)

    n = min(len_before, len_after, len_masks, expected)
    regions = ("inside", "rim_0_6", "near_6_40", "far")
    counts = dict.fromkeys(regions, 0)
    peak = {"frame": None, "pixels": 0}
    first = last = None
    nonzero = pixels = mask_frames = 0
    ranked, prev = [], None
    scanned = 0
    mismatch = False

    for i in range(n):
        try:
            a_full = np.asarray(before[i])
            b_full = np.asarray(after[i])
            m_full = np.asarray(masks[i])
        except (IndexError, TypeError, ValueError):
            mismatch = True
            break
        if (a_full.shape != (full_h, full_w, 3) or b_full.shape != (full_h, full_w, 3)
                or a_full.dtype != np.uint8 or b_full.dtype != np.uint8
                or m_full.shape != (full_h, full_w) or not is_binary_mask(m_full)):
            mismatch = True
            break

        frame_idx = frame_offset + i
        a = a_full[vy0:vy1, vx0:vx1]
        b = b_full[vy0:vy1, vx0:vx1]
        m = m_full[vy0:vy1, vx0:vx1]
        mu8 = m.astype(np.uint8, copy=False)
        has_mask = bool(cv2.countNonZero(mu8))
        if has_mask:
            mask_frames += 1

        delta = cv2.absdiff(a, b)
        c0, c1, c2 = cv2.split(delta)
        total = np.add(c0, c1, dtype=np.uint16)
        total += c2
        frame_unequal = int(cv2.countNonZero(total))
        nonzero += frame_unequal

        strong = cv2.compare(total, threshold_sum, cv2.CMP_GT)
        count = int(cv2.countNonZero(strong))
        if count:
            pixels += count
            if first is None:
                first = frame_idx
            last = frame_idx
            if count > peak["pixels"]:
                bx, by, bw, bh = cv2.boundingRect(strong)
                peak = {
                    "frame": frame_idx,
                    "pixels": count,
                    "box": [vx0 + bx, vy0 + by, vx0 + bx + bw, vy0 + by + bh],
                }
            if has_mask:
                inside_c = int(cv2.countNonZero(cv2.bitwise_and(mu8, strong)))
                rim_area = cv2.dilate(mu8, k6)
                rim_c = int(cv2.countNonZero(cv2.bitwise_and(rim_area, strong)))
                band_area = cv2.dilate(mu8, k40)
                band_c = int(cv2.countNonZero(cv2.bitwise_and(band_area, strong)))
                fc, fr, fs, ff = inside_c, rim_c - inside_c, band_c - rim_c, count - band_c
            else:
                fc, fr, fs, ff = 0, 0, 0, count
            counts["inside"] += fc
            counts["rim_0_6"] += fr
            counts["near_6_40"] += fs
            counts["far"] += ff
        else:
            fc = fr = fs = ff = 0

        if per_frame_out is not None:
            per_frame_out.append({
                "frame": frame_idx,
                "unequal_pixels": frame_unequal,
                "strong_pixels": count,
                "inside": fc,
                "rim_0_6": fr,
                "near_6_40": fs,
                "far": ff,
            })

        residual = cv2.subtract(
            _downsample_visible(b_full, vbox, size),
            _downsample_visible(a_full, vbox, size),
            dtype=cv2.CV_16S,
        )
        if prev is not None:
            event = transition(prev, residual, frame_idx, vw, vh,
                               origin=(vx0, vy0), full_canvas=(full_w, full_h))
            if event is not None:
                ranked.append(event)
        prev = residual
        scanned += 1

    complete = (not mismatch) and (scanned == expected)
    out = {
        "status": "complete" if complete else "incomplete",
        "complete": bool(complete),
        "frames": int(scanned),
        "expected": int(expected),
        "coordinate_space": "full_canvas_px",
        "canvas": [full_w, full_h],
        "visible_box": [vx0, vy0, vx1, vy1],
        "visible_interval": [int(frame_offset), int(frame_offset + expected)],
        "mask_frames": int(mask_frames),
        "unequal_pixels": int(nonzero),
        "rgb_mae_gt": threshold,
        "strong_pixels": int(pixels),
        "strong_by_region": counts,
        "first_strong": first,
        "last_strong": last,
        "peak": peak,
        "transitions": _rank_transitions(ranked),
    }
    if not complete:
        out["reason"] = "frame_mismatch" if mismatch else "partial_frame_coverage"
    return out


def temporal(source, draft, canvas, first, end, *, visible_box=None, fps=FPS, max_frames=MAX_SCAN_FRAMES):
    """Bounded, read-only residual-transition scan on two aligned 24 fps full-canvas videos."""
    try:
        import av
        import cv2
    except ImportError:
        return []

    if (not isinstance(source, str) or not isinstance(draft, str)
            or not os.path.isfile(source) or not os.path.isfile(draft)):
        return []
    if (not isinstance(canvas, (list, tuple)) or len(canvas) != 3
            or not all(_strict_int(v) and v > 0 for v in canvas)):
        return []
    w, h, total = canvas
    if not (_strict_int(fps) and fps > 0 and _strict_int(max_frames) and max_frames > 0):
        return []
    if (not _strict_int(first) or not _strict_int(end)
            or not (0 <= first < end <= min(max_frames, total)) or end - first < 2):
        return []
    vbox = _validate_visible_box(visible_box, w, h)
    if vbox is None:
        return []

    vx0, vy0, vx1, vy1 = vbox
    vw, vh = vx1 - vx0, vy1 - vy0
    size = (max(1, vw // 4), max(1, vh // 4))
    prev, ranked = None, []
    prev_pts = [None, None]
    try:
        with av.open(source) as a, av.open(draft) as b:
            if not a.streams.video or not b.streams.video:
                return []
            streams = (a.streams.video[0], b.streams.video[0])
            for stream in streams:
                if ((stream.width, stream.height) != (w, h)
                        or stream.average_rate is None or stream.average_rate != fps
                        or stream.time_base is None or stream.time_base <= 0):
                    return []
                stream.thread_count = 1
            left, right = a.decode(video=0), b.decode(video=0)
            for t in range(end):
                pair = (next(left), next(right))
                for idx, frame in enumerate(pair):
                    if (frame.pts is None or frame.time_base is None
                            or (frame.width, frame.height) != (w, h)):
                        return []
                    if prev_pts[idx] is not None and frame.pts <= prev_pts[idx]:
                        return []
                    if abs(float(frame.pts * frame.time_base) * fps - t) > 0.01:
                        return []
                    prev_pts[idx] = frame.pts
                if t < first:
                    continue
                small_a = _downsample_visible(pair[0].to_ndarray(format="rgb24"), vbox, size)
                small_b = _downsample_visible(pair[1].to_ndarray(format="rgb24"), vbox, size)
                residual = cv2.subtract(small_b, small_a, dtype=cv2.CV_16S)
                if prev is not None:
                    event = transition(prev, residual, t, vw, vh,
                                       origin=(vx0, vy0), full_canvas=(w, h))
                    if event is not None:
                        ranked.append(event)
                prev = residual
    except (OSError, ValueError, TypeError, StopIteration, IndexError, av.error.FFmpegError, cv2.error):
        return []
    return _rank_transitions(ranked)


def resolve_source_input(source, source_video=None, *, owner=None):
    """Resolve trusted source input read by _frames: (mode, import_path_or_None); never follows actor paths."""
    if owner is None and isinstance(source, str) and client.ID.fullmatch(source):
        try:
            owner = client.record(source)
        except (OSError, ValueError):
            return "unavailable", None
    job = owner.get("job") if isinstance(owner, dict) else None
    if not isinstance(job, dict):
        return "source_video", None
    if job.get("id") not in (None, source):
        return "unavailable", None
    if job.get("kind") != "import":
        return "source_video", None
    path = job.get("path")
    if not (isinstance(path, str) and path and os.path.isfile(path)):
        return "fallback", None
    if isinstance(source_video, str) and source_video and os.path.realpath(path) == os.path.realpath(source_video):
        return "source_video", None
    return "import_input", path


def build_provenance(source, source_video, video):
    """Lightweight provenance record for exact in-session observation reuse without full-file hashing."""
    mode, imp = resolve_source_input(source, source_video)
    return {
        "source": source if isinstance(source, str) else None,
        "video_stamp": _file_stamp(video),
        "source_stamp": _file_stamp(source_video),
        "source_input": mode,
        **({"source_input_stamp": _file_stamp(imp, redact_path=True)} if mode == "import_input" else {}),
    }


def _stamp_matches(saved, path, *, redact_path=False):
    cur = _file_stat(path) if isinstance(saved, dict) else None
    if cur is None or (redact_path and "path" in saved):
        return False
    real = cur["path"]
    if redact_path:
        cur["path_sha256"] = hashlib.sha256(cur.pop("path").encode("utf-8", "surrogateescape")).hexdigest()
    keys = ("path_sha256" if redact_path else "path", "dev", "ino", "size", "mtime_ns", "ctime_ns")
    if any(saved.get(k) != cur.get(k) for k in keys):
        return False
    digest = _sample_digest(real, cur["size"])
    return bool(digest) and saved.get("sample_sha256") == digest


def provenance_matches(obs, *, source, source_video, video, canvas, visible_box, interval, require_complete=True):
    """True only when obs matches the exact source, draft, grid, box, span, and measured input.
    Incomplete observations never match when require_complete is True; legacy records lacking source_input fail closed."""
    if not isinstance(obs, dict):
        return False
    if require_complete and obs.get("complete") is not True:
        return False
    unknown_view = not require_complete and obs.get("reason") == "unknown_visible_correspondence"
    if not unknown_view:
        if canvas is None or obs.get("canvas") != [int(canvas[0]), int(canvas[1])]:
            return False
        if visible_box is None or obs.get("visible_box") != [int(v) for v in visible_box]:
            return False
        if interval is None or obs.get("visible_interval") != [int(interval[0]), int(interval[1])]:
            return False
    prov = obs.get("provenance")
    if not isinstance(prov, dict) or prov.get("source") != source:
        return False
    if not (_stamp_matches(prov.get("video_stamp"), video) and _stamp_matches(prov.get("source_stamp"), source_video)):
        return False
    mode, imp = resolve_source_input(source, source_video)
    if mode == "unavailable" or prov.get("source_input") != mode:
        return False
    if mode == "import_input":
        return _stamp_matches(prov.get("source_input_stamp"), imp, redact_path=True)
    return "source_input_stamp" not in prov


def _trusted_latent_path(spec):
    if not isinstance(spec, dict):
        return None
    raw = spec.get("latent_file")
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    try:
        if path.is_symlink() or not path.is_file():
            return None
        resolved = path.resolve()
        trusted_root = Path(client.OUT).resolve()
        if not resolved.is_relative_to(trusted_root):
            return None
        return resolved
    except OSError:
        return None


def _load_trusted_mask(spec):
    path = _trusted_latent_path(spec)
    if path is None:
        return None
    import torch

    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile, zlib.error,
            RuntimeError, ValueError, TypeError):
        return None
    if not isinstance(tensor, torch.Tensor):
        return None
    return tensor


def _is_binary_tensor(tensor):
    import torch

    if tensor.ndim != 3 or not tensor.numel():
        return False
    if tensor.dtype == torch.bool:
        return True
    if tensor.is_floating_point() and not torch.isfinite(tensor).all():
        return False
    return bool(((tensor == 0) | (tensor == 1)).all())


def _support_unavailable(reason):
    return {
        "status": "unavailable",
        "scope": "nominal_before_feather",
        "grid": "latent_16px",
        "reason": reason,
        "note": "Nominal latent-grid cell support before feathering is unavailable.",
    }


def nominal_support(region, protection=None, *, expected_shape=None):
    """Compute nominal binary latent-cell support before feathering."""
    import torch

    if not isinstance(region, torch.Tensor) or not _is_binary_tensor(region):
        return _support_unavailable("invalid_region_mask")
    shape = tuple(int(v) for v in region.shape)
    if expected_shape is not None and tuple(int(v) for v in expected_shape) != shape:
        return _support_unavailable("grid_shape_mismatch")
    if protection is not None:
        if not isinstance(protection, torch.Tensor) or not _is_binary_tensor(protection):
            return _support_unavailable("invalid_protection_mask")
        if tuple(int(v) for v in protection.shape) != shape:
            return _support_unavailable("protection_shape_mismatch")

    wanted = region.bool().cpu()
    free = wanted if protection is None else (wanted & ~protection.bool().cpu())
    total = int(wanted.sum())
    remaining = int(free.sum())
    blocked = [int(i) for i in (wanted.any((1, 2)) & ~free.any((1, 2))).nonzero().flatten().tolist()]

    return {
        "status": "ok",
        "scope": "nominal_before_feather",
        "grid": "latent_16px",
        "shape": list(shape),
        "requested": total,
        "held_inside": total - remaining,
        "available": remaining,
        "held_fraction": round(1.0 - remaining / total, 6) if total else None,
        "fully_blocked_steps": blocked,
        "fully_blocked_count": len(blocked),
        "note": "Nominal latent-grid cell support before feathering.",
    }


def nominal_support_from_specs(region_spec, held_spec=None, *, expected_shape=None):
    """Load exact trusted repair masks under client.OUT and compute nominal support."""
    if not isinstance(region_spec, dict):
        return _support_unavailable("missing_region_spec")
    region = _load_trusted_mask(region_spec)
    if region is None:
        return _support_unavailable("untrusted_or_missing_region")

    # Combine explicit held_spec with any embedded protect spec on region_spec; never silently drop a failed load.
    prot_specs = []
    if held_spec is not None:
        prot_specs.append(held_spec)
    if isinstance(region_spec.get("protect"), dict):
        prot_specs.append(region_spec["protect"])
    elif region_spec.get("protect") is not None:
        return _support_unavailable("invalid_embedded_protection")

    protection = None
    for spec in prot_specs:
        loaded = _load_trusted_mask(spec)
        if loaded is None:
            return _support_unavailable("untrusted_or_missing_protection")
        if not _is_binary_tensor(loaded):
            return _support_unavailable("invalid_protection_mask")
        if loaded.shape != region.shape:
            return _support_unavailable("protection_shape_mismatch")
        protection = loaded.bool().cpu() if protection is None else (protection | loaded.bool().cpu())

    return nominal_support(region, protection, expected_shape=expected_shape)
