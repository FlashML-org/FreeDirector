# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Verified retouch offer derivation, focused review evidence, and preview/shorthand helpers."""
import math
import os
from pathlib import Path

from freedirector.harness import ToolError, client, jobs
from freedirector.harness.verification import observations, sheets
from freedirector.harness.tools import FPS, _digest

# Each step or recipe supplies only its own review guidance.
SELECTION_HELP = (
    "Use keep for parts of the target that must stay unchanged. Use foreground for a separate object "
    "in front of it. Broad background or overlay masks can block the edit. Check the remaining region "
    "before retrying."
)
EVIDENCE_CAPTION = (
    "Compare the labeled source and result on both sides of the change. These boxes show possible "
    "changes in the edit. Motion and compression can also cause them. Verify the whole feature and "
    "its timing before choosing a patch."
)
DONOR_RECIPE_ADVICE = (
    "For lost detail, restore only that detail from the same-time source. For a brief artifact in the "
    "edit, use an aligned clean draft frame outside the faulty interval. Keep moving surroundings out "
    "of a fixed patch. If no donor is credible, reconsider the selection or method."
)
RECT_ENTRY_ADVICE = (
    "Use the named take and full-canvas pixel edges. First and last are inclusive. One key changes one "
    "frame. Choose source without frame for matching times or draft with an aligned clean frame."
)
SELF_COPY_WARNING = (
    "This would copy the same draft pixels onto themselves. Change the donor or destination and preview again."
)
VERIFIED_PREVIEW_NOTE = (
    "Preview only. No pixels changed. Check donor, bounds and time. If correct, pass prepared unchanged "
    "to tool_call, including args={}. Otherwise revise the original patch."
)
VERIFIED_APPLY_NOTE = (
    "Inspect the returned draft at the change and its boundary. Compare with the previous version. "
    "If this layer is best, use its finish_args with a report. Preserve the earlier version if it was better."
)
VERIFIED_EXPORT_NOTE = (
    "Use the returned finish_args exactly and add your report. Copy final_run verbatim."
)
MATERIAL_CHECK_ADVICE = (
    "Compare the subject's outline and moving parts with the source at two times. "
    "If the material changed but the shape broke, preserve more of the original with a later start or a tracked draft. "
    "Stronger repainting can make the damage worse."
)
PRE_OVERLAY_SELECTION_HELP = (
    "Compare 'before restore' and 'current' for the requested change and real occluders. "
    "If only 'before restore' works, pass pre_overlay_export_call unchanged to tool_call and "
    "use the returned finish_args after verification. If 'current' works, keep this take. "
    "If neither works, diagnose the remaining problem."
)
EXPORT_REVIEW_GUIDANCE = (
    "This is a technical export verification (packets/audio), not proof of visual success. "
    "Check the request and preservation separately on the delivered MP4, including the adjacent final frames. "
    "After removal, follow background edges, lettering and motion through the gap; an empty patch can still "
    "duplicate or smear them. For appearance changes check cutouts, contact, occluders and texture. "
    "Repair or reselect an earlier candidate only for a concrete defect; otherwise confirm finish."
)
EXPORT_REVIEW_UNAVAILABLE_GUIDANCE = (
    "This is a technical export verification (packets/audio), not proof of visual success, and "
    "the automatic comparison sheet is unavailable (do not treat this as visual confirmation). "
    "Inspect the delivered MP4 with frames/ask if needed, repair or reselect for a concrete defect, "
    "or confirm finish if you are satisfied with this candidate."
)


def video_dimensions(path):
    """Return (width, height) from container metadata without decoding frames, or None if unreadable."""
    if not isinstance(path, str) or not path or os.path.islink(path) or not os.path.isfile(path):
        return None
    try:
        import av
        with av.open(path) as container:
            if not container.streams.video:
                return None
            stream = container.streams.video[0]
            w, h = int(stream.width), int(stream.height)
            return (w, h) if w > 0 and h > 0 else None
    except (ImportError, OSError, ValueError, TypeError, av.error.FFmpegError):
        return None


def _layer_grid_ok(path, canvas):
    """Verify full working-canvas geometry and 24 fps job-clock timing from container metadata only."""
    if (not isinstance(path, str) or not path or os.path.islink(path) or not os.path.isfile(path)
            or not (isinstance(canvas, (list, tuple)) and len(canvas) == 3)):
        return False
    try:
        import av
    except ImportError:
        return False
    try:
        with av.open(path) as container:
            if not container.streams.video:
                return False
            stream = container.streams.video[0]
            return ([int(stream.width), int(stream.height), int(stream.frames)] == list(canvas)
                    and stream.average_rate == FPS and stream.start_time == 0)
    except (OSError, ValueError, TypeError, av.error.FFmpegError):
        return False


def owner_ok(box, path, source, *, require_program=False):
    """Verify layer ownership against the active session trace and made-file registry."""
    if not isinstance(path, str) or not path or os.path.islink(path) or not os.path.isfile(path):
        return False
    if not isinstance(source, str) or not source:
        return False
    program = getattr(box.session, "program", None)
    has_program = isinstance(program, str) and os.path.isfile(program)
    if require_program and not has_program:
        return False
    if not has_program:
        return True
    abs_path = os.path.abspath(path)
    real_path = os.path.realpath(path)
    made = getattr(box.session, "made", None)
    if require_program and not isinstance(made, (set, list, tuple)):
        return False
    if isinstance(made, (set, list, tuple)):
        made_set = {os.path.abspath(p) for p in made if isinstance(p, str)} | {
            os.path.realpath(p) for p in made if isinstance(p, str)
        }
        if abs_path not in made_set and real_path not in made_set:
            return False
    return jobs.layer_owner(abs_path, program) == source


def _source_video(source):
    if not isinstance(source, str) or not client.ID.fullmatch(source):
        return None
    try:
        path = client.video(source)
        return path if isinstance(path, str) and os.path.isfile(path) else None
    except (ToolError, OSError):
        return None


def derive_retouch_offer(box, take, result, exported=None):
    """Derive a bound dry-run layer_retouch offer only for a verified, owned, exported full-grid root layer.

    Never rebinds stale offers, never infers from paths, never bypasses invalid masks, and never auto-binds
    chained, unresolved, unverified, partial, unfinished, or manual-only takes.
    """
    from freedirector.video_agent.workflow import layers
    from freedirector.video_agent.recipes import context

    if not getattr(box.session.a, "finish_edit", False) or "layer_retouch" not in box.names:
        return None
    if not isinstance(take, dict) or not isinstance(result, dict):
        return None
    # Never rebind an existing (including stale) retouch_call.
    if result.get("retouch_call") is not None:
        return None
    # Never auto-bind chained, errored, unresolved, partial, or manual-only takes.
    if (take.get("on") or result.get("error") or (exported or {}).get("error")
            or result.get("unresolved") or result.get("partial") or result.get("manual_export_call")):
        return None

    source = take.get("source")
    root = take.get("root")
    draft = take.get("video")
    delivered = take.get("delivered")
    if not (isinstance(source, str) and source and source == root and context._is_job_id(source)):
        return None
    if not (isinstance(draft, str) and draft and not os.path.islink(draft) and os.path.isfile(draft)):
        return None
    if not (isinstance(delivered, str) and delivered and os.path.isfile(delivered)):
        return None
    if layers._layer_key(source, draft) in getattr(box, "unfinished_layers", ()):
        return None

    # Require verified session trace ownership (producer record + made set + current program).
    if not owner_ok(box, draft, source, require_program=True):
        return None

    # Require verified delivery handle & interval matching this exact source and full-grid layer.
    deliv_clean, deliv_saved = context.valid_call(
        box, take.get("delivery"), expected_tool="export_video", expected_kinds=("layer",),
        source=source, video=draft,
    )
    if not deliv_clean or not deliv_saved:
        return None
    eff = deliv_saved.get("effective") or {}
    start, frames = eff.get("start"), eff.get("frames")
    if type(start) is not int or type(frames) is not int or start < 0 or frames <= 0:
        return None
    interval = [start, start + frames]

    # Require exact full-grid layer dimensions and known visible-box correspondence (reject cropped exports).
    canvas, avail = context._record_info(source)
    if canvas is None or avail is None or interval[1] > avail:
        return None
    if observations.visible_box_of(source, canvas) is None:
        return None
    if video_dimensions(draft) != (canvas[0], canvas[1]):
        return None

    # Validate masks if present; never silently strip/bypass an invalid mask.
    inputs = dict(source=source, draft=draft)
    if result.get("masks") is not None:
        if not context._mask_ok(result["masks"], source):
            return None
        inputs["masks"] = result["masks"]

    key = box.handles.save("layer_retouch", "retouch", inputs)
    box.retouch_inputs[source, draft] = key
    offer = dict(name="layer_retouch", reuse=key, args={}, dry_run=True)
    clean, _ = context.valid_call(
        box, offer, expected_tool="layer_retouch", expected_kinds=("retouch",),
        source=source, video=draft, interval=interval,
    )
    return clean


def _stat_tuple(path):
    st = observations._file_stat(path)
    if not st:
        return None
    return (st["path"], st["dev"], st["ino"], st["size"], st["mtime_ns"], st["ctime_ns"])


def _strict_int(value):
    return type(value) is int


def _valid_transitions(raw, interval, vbox):
    """Validate and normalize up to two transition events without crashing on malformed optional fields."""
    if not isinstance(raw, (list, tuple)) or not isinstance(interval, list) or len(interval) != 2 or not vbox:
        return []
    lo, hi = interval
    if not (_strict_int(lo) and _strict_int(hi) and 0 <= lo < hi):
        return []
    vx0, vy0, vx1, vy1 = vbox
    out = []
    for ev in raw:
        if len(out) >= 2:
            break
        if not isinstance(ev, dict):
            continue
        pair = ev.get("pair")
        box = ev.get("box")
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(_strict_int(x) for x in pair)
                or not (lo <= pair[0] < pair[1] < hi)):
            continue
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or not all(_strict_int(x) for x in box)
                or not (vx0 <= box[0] < box[2] <= vx1 and vy0 <= box[1] < box[3] <= vy1)):
            continue
        mean_raw = ev.get("mean", 0)
        if _strict_int(mean_raw):
            mean_val = mean_raw
        elif isinstance(mean_raw, float) and math.isfinite(mean_raw):
            mean_val = int(round(mean_raw))
        else:
            continue
        if mean_val < 0:
            continue
        out.append({
            "pair": [pair[0], pair[1]],
            "box": [box[0], box[1], box[2], box[3]],
            "mean": mean_val,
        })
    return out


def _interactive_agent(box):
    if getattr(box, "direct", False):
        return False
    a = getattr(getattr(box, "session", None), "a", None)
    if getattr(a, "dry_run_only", False):
        return False
    return True


def take_transitions(box, take, source, draft, interval, *, allow_scan=False):
    """Return (transitions, mode) using exact provenance reuse, in-session memo, or one bounded scan."""
    from freedirector.video_agent.recipes import context

    if not (isinstance(source, str) and isinstance(draft, str) and isinstance(interval, list) and len(interval) == 2):
        return [], "unavailable"
    lo, hi = interval
    if not (_strict_int(lo) and _strict_int(hi)) or lo < 0 or hi <= lo:
        return [], "unavailable"
    canvas, avail = context._record_info(source)
    if canvas is None or avail is None or hi > avail:
        return [], "unavailable"
    vbox = observations.visible_box_of(source, canvas)
    if vbox is None:
        return [], "unavailable"
    src_video = _source_video(source)
    if not src_video or not os.path.isfile(draft) or os.path.islink(draft):
        return [], "unavailable"

    # 1. Reuse existing aligned observation only when provenance matches exactly.
    res_dict = take.get("result") if isinstance(take, dict) and isinstance(take.get("result"), dict) else {}
    look = (take.get("look") if isinstance(take, dict) and isinstance(take.get("look"), dict)
            else res_dict.get("look"))
    obs = look.get("observations") if isinstance(look, dict) and isinstance(look.get("observations"), dict) else None
    if observations.provenance_matches(
        obs, source=source, source_video=src_video, video=draft,
        canvas=canvas, visible_box=vbox, interval=interval,
    ):
        return _valid_transitions(obs.get("transitions"), interval, vbox), "reused"

    # 2. Session-scoped non-persistent memo keyed by full file stats + geometry + interval.
    src_st = _stat_tuple(src_video)
    dft_st = _stat_tuple(draft)
    if not src_st or not dft_st:
        return [], "unavailable"
    memo_key = (source, src_st, dft_st, tuple(canvas), vbox, lo, hi)
    cache = getattr(box, "_scan_cache", None)
    if isinstance(cache, dict) and memo_key in cache:
        return _valid_transitions(cache[memo_key], interval, vbox), "reused"

    if not allow_scan or not _interactive_agent(box):
        return [], "none"

    # 3. One bounded, read-only scan on demand for supported short full-grid takes.
    if hi > min(observations.MAX_SCAN_FRAMES, avail) or hi - lo < 2:
        return [], "unsupported"
    if video_dimensions(draft) != (canvas[0], canvas[1]):
        return [], "unsupported"
    if not owner_ok(box, draft, source, require_program=False):
        return [], "unsupported"

    events = _valid_transitions(observations.temporal(src_video, draft, canvas, lo, hi, visible_box=vbox), interval, vbox)
    if isinstance(cache, dict):
        if len(cache) >= 32:
            cache.pop(next(iter(cache)))
        cache[memo_key] = list(events)
    return list(events), "scanned"


def _images_allowed(box):
    if not _interactive_agent(box):
        return False
    a = getattr(box.session, "a", None)
    if getattr(a, "keep_images", 1) == 0:
        return False
    return isinstance(getattr(box.session, "images", None), list)


# Display-framing limits for optional review/preview crops (not visual decisions).
CROP_PAD_MIN_PX = 24
CROP_PAD_FRAC = 0.25
MAX_CROP_COVERAGE = 0.65


def _crop_for_box(box_px, vbox, width, height):
    """Expand an approximate pixel box inside visible bounds; omit crop when >=MAX_CROP_COVERAGE of visible area."""
    vx0, vy0, vx1, vy1 = vbox
    bx0, by0, bx1, by1 = box_px
    pad_x = max(CROP_PAD_MIN_PX, int((bx1 - bx0) * CROP_PAD_FRAC))
    pad_y = max(CROP_PAD_MIN_PX, int((by1 - by0) * CROP_PAD_FRAC))
    cx0, cy0 = max(vx0, bx0 - pad_x), max(vy0, by0 - pad_y)
    cx1, cy1 = min(vx1, bx1 + pad_x), min(vy1, by1 + pad_y)
    if cx1 > cx0 and cy1 > cy0 and (cx1 - cx0) * (cy1 - cy0) < MAX_CROP_COVERAGE * max(1, (vx1 - vx0) * (vy1 - vy0)):
        norm = [round(cx0 / width, 4), round(cy0 / height, 4), round(cx1 / width, 4), round(cy1 / height, 4)]
        if norm[0] < norm[2] and norm[1] < norm[3]:
            return norm, [cx0, cy0, cx1, cy1]
    if vbox != (0, 0, width, height):
        return [round(vx0 / width, 4), round(vy0 / height, 4), round(vx1 / width, 4), round(vy1 / height, 4)], list(vbox)
    return None, None


def _render_dedup_sheet(box, *, prefix, tag, src_video, draft, indices, norm_crop, extra_seen=(),
                        row_labels=("source", "result")):
    """Render one paired comparison sheet and attach it to box.session.images once per session."""
    times = [round(i / FPS, 4) for i in indices]
    labels = ("source", "result") if row_labels is None else tuple(row_labels)
    sig_parts = [_stat_tuple(src_video), _stat_tuple(draft), indices, norm_crop, tag]
    if labels != ("source", "result"):
        sig_parts.append(list(labels))
    sig = _digest(sig_parts, 16)
    sheet_dir = Path(client.OUT) / "sheets"
    sheet_path = str(sheet_dir / f"{prefix}_{sig}.png")
    try:
        sheet_dir.mkdir(parents=True, exist_ok=True)
        if not os.path.isfile(sheet_path):
            sheets.render([src_video, draft], times, norm_crop, None, "compact", FPS,
                          sheet_path, row_labels=labels)
        if not os.path.isfile(sheet_path):
            return None
        existing = {os.path.realpath(p) for p in box.session.images if isinstance(p, str)}
        attached = getattr(box, "_attached_sheets", None)
        if isinstance(attached, set):
            existing.update(attached)
        for p in extra_seen:
            if isinstance(p, str) and p:
                existing.add(os.path.realpath(p))
        real_sheet = os.path.realpath(sheet_path)
        if real_sheet not in existing:
            box.session.images.append(sheet_path)
            if isinstance(attached, set):
                attached.add(real_sheet)
        return sheet_path
    except (ToolError, OSError, ValueError, RuntimeError):
        return None


def _attach_pre_overlay_comparison(
    box, take, *, source, pre_overlay, video, interval,
    pre_export_call, pre_export_saved, extra_seen=(),
):
    """Attach one deduplicated ('before restore', 'current') sheet for a validated pre_overlay_export_call.

    Trusts recipe_context.validated_calls for pre_overlay_export call/source/owner/handle validation; adds only
    checks absent from valid_call: interactive image policy, executable non-dry-run call, non-optional pre_overlay
    and delivery interval bounds (including root tail_frames), distinct owned current take video, working-canvas
    geometry/24 fps timing, and confirmed new session attachment.
    """
    from freedirector.video_agent.workflow import layers
    from freedirector.video_agent.recipes import context

    if not _images_allowed(box):
        return None
    if (not isinstance(pre_export_call, dict) or pre_export_call.get("dry_run")
            or not isinstance(pre_export_saved, dict)):
        return None
    eff = pre_export_saved.get("effective")
    if not isinstance(eff, dict):
        return None
    if (not isinstance(pre_overlay, str) or not pre_overlay or os.path.islink(pre_overlay) or not os.path.isfile(pre_overlay)
            or not context._same_path(eff.get("layer_video"), pre_overlay)):
        return None
    if not isinstance(video, str) or not video or os.path.islink(video) or not os.path.isfile(video):
        return None

    if context._same_path(pre_overlay, video):
        return None
    pre_stat, vid_stat = _stat_tuple(pre_overlay), _stat_tuple(video)
    if not pre_stat or not vid_stat or (pre_stat[1], pre_stat[2]) == (vid_stat[1], vid_stat[2]):
        return None
    root = take.get("root") if isinstance(take, dict) else None
    forbidden = [_source_video(source)]
    if isinstance(root, str) and root and root != source:
        forbidden.append(_source_video(root))
    if isinstance(take, dict):
        res = take.get("result") if isinstance(take.get("result"), dict) else {}
        job_id = take.get("job") or res.get("take_job")
        forbidden.extend((_source_video(job_id) if job_id else None, res.get("draft"), res.get("first")))
    if any(isinstance(p, str) and p and (context._same_path(pre_overlay, p) or context._same_path(video, p))
           for p in forbidden):
        return None
    unfinished = getattr(box, "unfinished_layers", ())
    if layers._layer_key(source, pre_overlay) in unfinished or layers._layer_key(source, video) in unfinished:
        return None
    if not owner_ok(box, video, source, require_program=False):
        return None

    if not (isinstance(interval, (list, tuple)) and len(interval) == 2):
        return None
    lo, hi = interval[0], interval[1]
    start, frames = eff.get("start"), eff.get("frames")
    if not (_strict_int(lo) and _strict_int(hi) and _strict_int(start) and _strict_int(frames)):
        return None
    if not (0 <= lo < hi and start == lo and frames == hi - lo):
        return None

    canvas, avail = context._record_info(source)
    if canvas is None or avail is None or hi > avail:
        return None
    if isinstance(root, str) and root and root != source:
        root_canvas, root_avail = context._record_info(root)
        if root_canvas != canvas or root_avail is None or hi > root_avail:
            return None
    vbox = observations.visible_box_of(source, canvas)
    if vbox is None:
        return None
    if not (_layer_grid_ok(pre_overlay, canvas) and _layer_grid_ok(video, canvas)):
        return None

    w, h = canvas[0], canvas[1]
    norm_crop = None
    if vbox != (0, 0, w, h):
        vx0, vy0, vx1, vy1 = vbox
        cand = [round(vx0 / w, 4), round(vy0 / h, 4), round(vx1 / w, 4), round(vy1 / h, 4)]
        if cand[0] < cand[2] and cand[1] < cand[3]:
            norm_crop = cand

    mid = (lo + hi - 1) // 2
    indices = sorted({lo, mid, hi - 1})

    before = len(box.session.images)
    try:
        sheet_path = _render_dedup_sheet(
            box,
            prefix="pre_overlay",
            tag="before_restore_current",
            src_video=pre_overlay,
            draft=video,
            indices=indices,
            norm_crop=norm_crop,
            extra_seen=extra_seen,
            row_labels=("before restore", "current"),
        )
    except Exception as error:
        try:
            import av
            if isinstance(error, av.error.FFmpegError):
                return None
        except ImportError:
            pass
        raise
    if (not sheet_path or len(box.session.images) <= before
            or not isinstance(box.session.images[-1], str)
            or os.path.realpath(box.session.images[-1]) != os.path.realpath(sheet_path)):
        return None
    return sheet_path


def build_review_evidence(box, take, *, source, draft, interval, events, attach_images=False, seen_sheet=None):
    """Build compact review evidence and at most one deduplicated paired source/result boundary sheet."""
    from freedirector.video_agent.recipes import context

    if not events or not isinstance(interval, list) or len(interval) != 2:
        return None
    lo, hi = interval
    canvas, avail = context._record_info(source)
    if canvas is None or avail is None or hi > avail:
        return None
    vbox = observations.visible_box_of(source, canvas)
    if vbox is None:
        return None
    w, h = canvas[0], canvas[1]

    formatted = []
    for ev in _valid_transitions(events, interval, vbox):
        pair = ev["pair"]
        b = ev["box"]
        formatted.append({
            "pair_frames": [pair[0], pair[1]],
            "pair_times_s": [round(pair[0] / FPS, 3), round(pair[1] / FPS, 3)],
            "approx_box_px": [b[0], b[1], b[2], b[3]],
            "mean_residual_jump": ev["mean"],
        })
    if not formatted:
        return None

    out = {
        "source": source,
        "candidate": draft,
        "canvas_px": [w, h],
        "visible_box_px": list(vbox),
        "visible_interval": [lo, hi],
        "coordinate_space": "full_canvas_px",
        "transitions": formatted,
        "caption": EVIDENCE_CAPTION,
    }

    if attach_images and _images_allowed(box):
        src_video = _source_video(source)
        if src_video and os.path.isfile(draft) and not os.path.islink(draft):
            top = formatted[0]
            a, b = top["pair_frames"]
            indices = sorted({max(lo, a - 1), a, b, min(hi - 1, b + 1)})
            norm_crop, crop_px = _crop_for_box(top["approx_box_px"], vbox, w, h)
            res_dict = take.get("result") if isinstance(take, dict) and isinstance(take.get("result"), dict) else {}
            rev_dict = res_dict.get("review") if isinstance(res_dict.get("review"), dict) else {}
            sheet_dict = rev_dict.get("sheet") if isinstance(rev_dict.get("sheet"), dict) else {}
            sheet_path = _render_dedup_sheet(
                box, prefix="review", tag="source_result", src_video=src_video, draft=draft,
                indices=indices, norm_crop=norm_crop, extra_seen=(seen_sheet, sheet_dict.get("path")),
            )
            if sheet_path:
                out["sheet"] = {
                    "path": sheet_path,
                    "rows": ["source", "result"],
                    "frames": indices,
                    "times_s": [round(i / FPS, 3) for i in indices],
                    **({"normalized_crop": norm_crop, "crop_px": crop_px} if norm_crop else {}),
                }
    return out


def expand_rectangle(box, spec):
    """Validate rectangle shorthand against one active take's bound retouch offer and return (reuse, patch)."""
    from freedirector.video_agent.workflow import layers
    from freedirector.video_agent.session import takes as take_store
    from freedirector.video_agent.recipes import bind, context

    if not (hasattr(box, "takes") and getattr(box.session.a, "finish_edit", False) and "layer_retouch" in box.names):
        raise ToolError("rectangle preview is unavailable in this session.")
    required = {"take", "box", "first", "last", "donor"}
    if not isinstance(spec, dict) or set(spec) not in (required, required | {"frame"}):
        raise ToolError(
            "rectangle requires take, box, first, last, and donor (with frame only for donor='draft'); "
            "unknown or extra fields are not allowed."
        )
    take_name = spec["take"]
    if not isinstance(take_name, str) or not take_store.NAME.fullmatch(take_name.strip()):
        raise ToolError("Pass an explicit active take name (e.g. 'take1') in rectangle.take.")
    take = box.takes.read(take_name.strip())
    res = take.get("result") if isinstance(take.get("result"), dict) else {}
    if res.get("error") or res.get("partial"):
        raise ToolError(f"Take {take['take']!r} is incomplete or errored and cannot be patched with rectangle.")

    offer = res.get("retouch_call")
    if (not isinstance(offer, dict) or offer.get("name") != "layer_retouch"
            or offer.get("dry_run") is not True or not isinstance(offer.get("reuse"), str)
            or not offer["reuse"] or offer.get("args")):
        raise ToolError(f"Take {take['take']!r} has no active bound retouch preview offer.")

    source = take.get("source")
    draft = take.get("video")
    if not (isinstance(source, str) and context._is_job_id(source) and isinstance(draft, str) and draft):
        raise ToolError(f"Take {take['take']!r} lacks a valid source or draft layer.")
    if layers._layer_key(source, draft) in getattr(box, "unfinished_layers", ()):
        raise ToolError(f"Take {take['take']!r} is an unfinished layer and cannot use rectangle preview.")

    canvas, avail = context._record_info(source)
    if canvas is None or avail is None or avail <= 0:
        raise ToolError(f"Source grid for {take['take']!r} is unavailable.")
    vbox = observations.visible_box_of(source, canvas)
    if vbox is None:
        raise ToolError(f"Visible box correspondence for {take['take']!r} is unknown.")

    deliv_interval = None
    if take.get("delivery") is not None:
        d_clean, d_saved = context.valid_call(
            box, take["delivery"], expected_tool="export_video", expected_kinds=("layer", "preview"),
            source=source, video=draft,
        )
        if not d_clean or not d_saved:
            raise ToolError(f"Delivery binding on {take['take']!r} is stale or mismatched.")
        deff = d_saved.get("effective") or {}
        d_start, d_frames = deff.get("start"), deff.get("frames")
        if not (_strict_int(d_start) and _strict_int(d_frames) and 0 <= d_start and d_frames > 0):
            raise ToolError(f"Delivery interval on {take['take']!r} is invalid.")
        deliv_interval = [d_start, d_start + d_frames]
    elif res.get("manual_export_call"):
        raise ToolError(f"Take {take['take']!r} is manual-export-only and cannot use rectangle preview.")

    span_interval = None
    try:
        plan = bind.span(box.folder, source)
    except (ToolError, OSError, ValueError):
        plan = {}
    if _strict_int(plan.get("first")) and _strict_int(plan.get("end")) and 0 <= plan["first"] < plan["end"]:
        span_interval = [plan["first"], plan["end"]]

    if deliv_interval and span_interval and deliv_interval != span_interval:
        raise ToolError(f"Take {take['take']!r} delivery interval does not match the recorded session span.")
    vis_interval = deliv_interval or span_interval or [0, avail]
    lo, hi = vis_interval
    if not (0 <= lo < hi <= avail):
        raise ToolError(f"Validated visible interval on {take['take']!r} is outside available frames.")

    clean_offer, _ = context.valid_call(
        box, offer, expected_tool="layer_retouch", expected_kinds=("retouch",),
        source=source, video=draft, interval=vis_interval,
    )
    if not clean_offer:
        raise ToolError(f"Retouch offer on {take['take']!r} is stale, mismatched, or failed ownership/mask checks.")

    raw_box = spec["box"]
    first, last = spec["first"], spec["last"]
    if (not isinstance(raw_box, list) or len(raw_box) != 4
            or not all(_strict_int(x) for x in [first, last, *raw_box])):
        raise ToolError("rectangle requires strict integer pixel edges [left, top, right, bottom] and integer first/last.")
    left, top, right, bottom = raw_box
    vx0, vy0, vx1, vy1 = vbox
    if not (vx0 <= left < right <= vx1 and vy0 <= top < bottom <= vy1):
        raise ToolError(
            f"rectangle.box {raw_box} must be non-empty and within validated visible bounds {[vx0, vy0, vx1, vy1]}."
        )
    if not (lo <= first <= last < hi):
        raise ToolError(
            f"rectangle first/last [{first}, {last}] must be inclusive within visible frames [{lo}, {hi - 1}]."
        )

    points = [left, top, right, top, right, bottom, left, bottom]
    keys = [[first, *points]] if first == last else [[first, *points], [last, *points]]
    donor = spec["donor"]
    if donor == "source":
        if "frame" in spec:
            raise ToolError("Omit rectangle.frame when donor='source' (source uses same-time frames).")
        patch = {"keys": keys}
    elif donor == "draft":
        if "frame" not in spec or not _strict_int(spec["frame"]):
            raise ToolError("Provide a strict integer rectangle.frame when donor='draft'.")
        frame = spec["frame"]
        if not (lo <= frame < hi):
            raise ToolError(
                f"rectangle.frame {frame} must lie within validated visible frames [{lo}, {hi - 1}]."
            )
        if first <= frame <= last:
            raise ToolError(
                f"rectangle.frame {frame} must lie outside the faulty inclusive interval [{first}, {last}]."
            )
        patch = {"keys": keys, "draft": True, "frame": frame}
    else:
        raise ToolError("rectangle.donor must be 'source' or 'draft'.")
    return clean_offer["reuse"], patch


def identical_donor(args, result):
    """Detect a single untransformed self-copy onto draft using verified preview geometry only."""
    if not isinstance(args, dict) or not isinstance(result, dict):
        return False
    if not result.get("geometry_available") or args.get("match_tone"):
        return False
    patches = args.get("patches")
    rows = result.get("patches")
    if not isinstance(patches, list) or len(patches) != 1 or not isinstance(rows, list) or len(rows) != 1:
        return False
    patch, row = patches[0], rows[0]
    if not isinstance(patch, dict) or not isinstance(row, dict):
        return False
    if row.get("donor_source") != "draft" or patch.get("plate") is not None:
        return False
    if row.get("mapping") != "offset":
        return False
    offset = patch.get("offset", [0, 0])
    if (not isinstance(offset, (list, tuple)) or len(offset) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) != 0.0 for v in offset)):
        return False
    cons = row.get("constraints") if isinstance(row.get("constraints"), dict) else {}
    if (cons.get("has_shutter") or cons.get("has_bias") or cons.get("has_highlights")
            or cons.get("has_sharp") or cons.get("texture", 0) != 0):
        return False
    vis = row.get("visible_interval") or row.get("covered_interval")
    if not (isinstance(vis, list) and len(vis) == 2 and _strict_int(vis[0]) and _strict_int(vis[1]) and vis[0] < vis[1]):
        return False
    donor_timing = row.get("donor_timing")
    if donor_timing == "same_time":
        return True
    donor_frame = row.get("donor_frame")
    if donor_timing == "fixed_frame" and _strict_int(donor_frame):
        return vis == [donor_frame, donor_frame + 1]
    return False


def render_preview_crop(box, args, result):
    """Render one optional compact pre-write crop for an explicit layer_retouch preview."""
    from freedirector.video_agent.recipes import context

    if not _images_allowed(box) or not isinstance(result, dict) or not result.get("prepared"):
        return None
    if not result.get("geometry_available"):
        return None
    source = args.get("source")
    draft = args.get("draft")
    rows = result.get("patches")
    if not (isinstance(source, str) and isinstance(draft, str) and isinstance(rows, list) and rows):
        return None
    src_video = _source_video(source)
    canvas, avail = context._record_info(source)
    if not src_video or canvas is None or avail is None or not os.path.isfile(draft) or os.path.islink(draft):
        return None
    vbox = observations.visible_box_of(source, canvas)
    if vbox is None:
        return None
    w, h = canvas[0], canvas[1]

    row = rows[0] if isinstance(rows[0], dict) else {}
    box_px = row.get("proposed_polygon_bounds_px")
    vis = row.get("visible_interval") or row.get("covered_interval")
    if (not isinstance(box_px, list) or len(box_px) != 4
            or not isinstance(vis, list) or len(vis) != 2 or not (_strict_int(vis[0]) and _strict_int(vis[1]))
            or vis[0] >= vis[1]):
        return None
    lo, hi = vis[0], vis[1]
    bx0 = max(vbox[0], int(math.floor(box_px[0])))
    by0 = max(vbox[1], int(math.floor(box_px[1])))
    bx1 = min(vbox[2], int(math.ceil(box_px[2])))
    by1 = min(vbox[3], int(math.ceil(box_px[3])))
    if bx1 <= bx0 or by1 <= by0:
        return None

    mid = (lo + hi - 1) // 2
    indices = sorted({lo, mid, hi - 1})
    donor_frame = row.get("donor_frame") if _strict_int(row.get("donor_frame")) else None
    if donor_frame is not None and 0 <= donor_frame < avail and donor_frame not in indices:
        indices = sorted({*indices, donor_frame})[:4]

    norm_crop, crop_px = _crop_for_box([bx0, by0, bx1, by1], vbox, w, h)
    sheet_path = _render_dedup_sheet(
        box, prefix="preview", tag="preview_crop", src_video=src_video, draft=draft,
        indices=indices, norm_crop=norm_crop,
    )
    if not sheet_path:
        return None
    return {
        "path": sheet_path,
        "label": "proposed_extent_pre_write_pixels",
        "rows": ["source", "result"],
        "frames": indices,
        "times_s": [round(i / FPS, 3) for i in indices],
        "proposed_bounds_px": [bx0, by0, bx1, by1],
        **({"donor_frame": donor_frame} if donor_frame is not None else {}),
        **({"normalized_crop": norm_crop, "crop_px": crop_px} if norm_crop else {}),
        "note": "Pre-write pixels around the proposed patch extent only; no pixels have changed.",
    }


def export_layer_check(program, res, *, edited_path=None):
    """Metadata-only pre-finish check for a verified export_video using finished._select_layer_evidence.

    Performs no rendering, no GPU work, no media decoding, and never writes to `program`.
    Unverified, native-job, untraced, conflicting, or stale-stamp cases return explicit status='unknown', met=None.
    """
    from freedirector.harness.verification import finished

    if not isinstance(res, dict):
        return {"status": "unknown", "met": None, "scope": "metadata_only", "reason": "missing export receipt"}
    layer_video = res.get("layer_video")
    if not isinstance(layer_video, str) or not layer_video or "\x00" in layer_video:
        return {
            "status": "unknown",
            "met": None,
            "scope": "metadata_only",
            "reason": "no metadata-only layer check for native job export; inspect the delivered sheet",
        }
    if not isinstance(program, str) or not program or not os.path.isfile(program):
        return {
            "status": "unknown",
            "met": None,
            "scope": "metadata_only_layer_check",
            "reason": "session program metadata unavailable",
        }
    views = res.get("views") if isinstance(res.get("views"), dict) else {}
    edited_view = views.get("edited") if isinstance(views.get("edited"), dict) else {}
    raw_final = edited_path or edited_view.get("path")
    if not isinstance(raw_final, str) or not raw_final or "\x00" in raw_final:
        return {
            "status": "unknown",
            "met": None,
            "scope": "metadata_only_layer_check",
            "reason": "missing delivered view path",
        }
    try:
        final = os.path.abspath(raw_final)
        call, job = finished._made_by(final, program)
        if call is None and not os.path.islink(final):
            alt = os.path.realpath(final)
            if alt != final:
                call, job = finished._made_by(alt, program)
                if call is not None:
                    final = alt
        if call is None or job is not None or call.get("tool") != "export_video":
            return {
                "status": "unknown",
                "met": None,
                "scope": "metadata_only_layer_check",
                "reason": "export not traced in session program",
            }
        call_args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
        call_res = call.get("result") if isinstance(call.get("result"), dict) else {}
        if not finished._same_layer_path(call_args.get("layer_video"), layer_video):
            return {
                "status": "unknown",
                "met": None,
                "scope": "metadata_only_layer_check",
                "reason": "traced export layer_video does not match this export",
            }
        for key in ("edited", "start", "frames"):
            want = res.get(key)
            if want is not None:
                if call_args.get(key) not in (None, want) or call_res.get(key) not in (None, want):
                    return {
                        "status": "unknown",
                        "met": None,
                        "scope": "metadata_only_layer_check",
                        "reason": f"traced export {key} does not match this export",
                    }
        res_pkt = (edited_view.get("video") or {}).get("packet_hashes_sha256") if isinstance(edited_view.get("video"), dict) else None
        call_edited = (call_res.get("views") or {}).get("edited") if isinstance(call_res.get("views"), dict) else None
        call_pkt = (call_edited.get("video") or {}).get("packet_hashes_sha256") if isinstance(call_edited, dict) and isinstance(call_edited.get("video"), dict) else None
        if isinstance(res_pkt, str) and isinstance(call_pkt, str) and res_pkt and call_pkt and res_pkt != call_pkt:
            return {
                "status": "unknown",
                "met": None,
                "scope": "metadata_only_layer_check",
                "reason": "traced export packet digest does not match this export",
            }
        producer_tool, look, check = finished._select_layer_evidence(call, final, program)
        look_stamp = finished._raw_video_stamp(look)
        check_stamp = finished._raw_video_stamp(check)
        if isinstance(look_stamp, dict) or isinstance(check_stamp, dict):
            live_stamp = observations._file_stamp(layer_video)
            look_stale = isinstance(look_stamp, dict) and (
                live_stamp is None or finished._stamps_conflict(live_stamp, look_stamp)
            )
            check_stale = isinstance(check_stamp, dict) and (
                live_stamp is None or finished._stamps_conflict(live_stamp, check_stamp)
            )
            if look_stale or check_stale:
                look = None
                check = None
    except (OSError, ValueError, TypeError, KeyError):
        return {
            "status": "unknown",
            "met": None,
            "scope": "metadata_only_layer_check",
            "reason": "session program metadata could not be read",
        }

    verdicts = [v.get("met") for v in (look, check) if isinstance(v, dict) and "met" in v]
    if verdicts:
        if producer_tool == "remove_by_repair" or (isinstance(check, dict) and check.get("check") == "gone"):
            met = finished._removal_final_met(check, look)
        else:
            met = False if False in verdicts else (True if True in verdicts else None)
        status = "met" if met is True else ("not_met" if met is False else "unknown")
        out = {
            "status": status,
            "met": met,
            "scope": "metadata_only_layer_check",
            **({"producer": producer_tool} if producer_tool else {}),
            **({"look_met": look.get("met")} if isinstance(look, dict) and "met" in look else {}),
            **({"edit_met": check.get("met")} if isinstance(check, dict) and "met" in check else {}),
        }
        if met is None:
            out["reason"] = "recorded layer metadata has no conclusive verdict"
        # These are weak signals from the matched producer, not measurements of the
        # final file. In particular, "empty" and "clean" answer different questions.
        scores = look.get("p") if isinstance(look, dict) else None
        if isinstance(scores, dict):
            cues = {k: scores[k] for k in ("clean", "natural") if type(scores.get(k)) in (float, int)
                    and 0 <= scores[k] <= 1}
            if cues:
                out["producer_quality_cues"] = cues
        return out
    return {
        "status": "unknown",
        "met": None,
        "scope": "metadata_only_layer_check",
        **({"producer": producer_tool} if producer_tool else {}),
        "reason": "no matching verified layer evidence in session program",
    }


def build_export_review(program, res, *, edited_path, candidate_sha256, canonical_final_run,
                        sheet_path=None, sheet_meta=None, sheet_error=None, sheet_status=None):
    """Build a compact, honest pre-finish review summary for one verified export_video delivery."""
    has_sheet = isinstance(sheet_path, str) and bool(sheet_path)
    status = sheet_status or ("pending_image_delivery" if has_sheet else "unavailable")
    out = {
        "candidate": os.path.realpath(edited_path),
        "candidate_sha256": candidate_sha256,
        "canonical_final_run": canonical_final_run,
        "sheet": sheet_path if has_sheet else None,
        "sheet_status": status,
    }
    if has_sheet and isinstance(sheet_meta, dict) and isinstance(sheet_meta.get("frames"), list):
        frames = list(sheet_meta["frames"])
        out["frame_indices"] = frames
        out["frame_index_base"] = "delivered_mp4_0_based"
        if _strict_int(sheet_meta.get("total_frames")):
            out["delivered_frames"] = sheet_meta["total_frames"]
        if isinstance(sheet_meta.get("rows"), list):
            out["rows"] = list(sheet_meta["rows"])
        offset = (res.get("start") if isinstance(res, dict) and _strict_int(res.get("start"))
                  else res.get("preroll") if isinstance(res, dict) and _strict_int(res.get("preroll"))
                  else None)
        if offset is not None:
            out["job_frame_indices"] = [offset + i for i in frames]
    elif not has_sheet and sheet_error:
        out["sheet_error"] = str(sheet_error)
    out["layer_check"] = export_layer_check(program, res, edited_path=edited_path)
    out["guidance"] = EXPORT_REVIEW_GUIDANCE if (has_sheet and status != "unavailable") else EXPORT_REVIEW_UNAVAILABLE_GUIDANCE
    if (has_sheet and status != "unavailable" and isinstance(sheet_meta, dict)
            and "previous" in out.get("rows", []) and sheet_meta.get("previous_export")):
        out["previous_export"] = sheet_meta["previous_export"]
        out["guidance"] += (
            " Compare 'previous' and 'exported' at the same moments. If the new version damages a feature "
            "that was intact and the previous one meets the request, finish with previous_export.final_run."
        )
    return out
