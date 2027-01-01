# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Read-only contextual recipe lookup and call validation for a persisted take.

Never creates or mutates handles, never executes tools, and validates every optional or
prepared call against the actual producing job, file state, interval and grid.
"""
from copy import deepcopy
import math
import os
import re
import zipfile

from freedirector.harness import TOOLS, ToolError, client
from freedirector.video_agent.session import takes as take_store
from . import bind

_VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi")


def _same_path(a, b):
    return isinstance(a, str) and isinstance(b, str) and bool(a) and bool(b) and os.path.realpath(a) == os.path.realpath(b)


def _is_job_id(value):
    return isinstance(value, str) and bool(client.ID.fullmatch(value)) and not value.lower().endswith(_VIDEO_EXTS)


def _record_info(job):
    """Return (canvas, visible_frames) for a recorded job, subtracting alignment tail_frames when present."""
    if not _is_job_id(job):
        return None, None
    try:
        rec = client.record(job) or {}
    except ToolError:
        return None, None
    canvas = rec.get("canvas")
    if not (isinstance(canvas, (list, tuple)) and len(canvas) == 3
            and all(type(v) is int and v > 0 for v in canvas)):
        return None, None
    tail = rec.get("tail_frames")
    avail = max(0, canvas[2] - tail) if type(tail) is int and tail > 0 else canvas[2]
    return list(canvas), avail


def _mask_ok(path, source=None):
    """Verify a .npz limit-mask sidecar exists, is valid, and matches this source job when tagged."""
    if not isinstance(path, str) or not path or not path.lower().endswith(".npz") or not os.path.isfile(path):
        return False
    if not zipfile.is_zipfile(path):
        return False
    if not source:
        return True
    import numpy as np
    try:
        with np.load(path, allow_pickle=False) as data:
            for key in ("cutout_source", "tint_source"):
                if key in data:
                    raw = data[key]
                    val = str(raw.item() if hasattr(raw, "item") else raw)
                    if val != source:
                        return False
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False
    return True


def valid_call(box, call, *, expected_tool, expected_kinds=None,
               source=None, video=None, expected_video=None, interval=None, job=None, require_draw=None):
    """Fail-closed validation of an optional or saved-handle call for its role, tool, handle kind, and effective args."""
    from freedirector.video_agent.workflow import review

    if (not isinstance(call, dict) or expected_tool not in box.names or "recipe" in call
            or (set(call) - {"name", "reuse", "args", "dry_run"})):
        return None, None
    if "dry_run" in call and type(call["dry_run"]) is not bool:
        return None, None
    reuse = call.get("reuse")
    overrides = call.get("args")
    if overrides is not None and (not isinstance(overrides, dict) or "dry_run" in overrides):
        return None, None

    if expected_kinds is None:
        # Read-only non-handle slot (frames inspection only): never accept a handle or any write tool.
        if reuse is not None or call.get("name") != expected_tool or expected_tool != "frames" or not isinstance(overrides, dict):
            return None, None
        vid = overrides.get("video")
        if not isinstance(vid, str) or not vid or not os.path.isfile(vid):
            return None, None
        allowed_videos = [p for p in (video, expected_video) if isinstance(p, str) and p]
        if allowed_videos and not any(_same_path(vid, p) for p in allowed_videos):
            return None, None
        ref = overrides.get("ref")
        if ref is not None:
            if not isinstance(ref, str) or not ref:
                return None, None
            if _is_job_id(ref):
                if (source and ref != source and (not job or ref != job)) or _record_info(ref)[0] is None:
                    return None, None
            elif not os.path.isfile(ref):
                return None, None
        indices = overrides.get("indices")
        if indices is not None:
            if not isinstance(indices, list) or not indices or not all(type(i) is int and i >= 0 for i in indices):
                return None, None
            if interval and any(not (interval[0] <= i < interval[1]) for i in indices):
                return None, None
            if _is_job_id(source):
                canvas, avail = _record_info(source)
                if canvas is None or any(i >= avail for i in indices):
                    return None, None
        times = overrides.get("times")
        if times is not None:
            if (not isinstance(times, list) or not times
                    or not all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) and t >= 0
                               for t in times)):
                return None, None
            from freedirector.harness.tools import FPS
            if interval and any(not (interval[0] <= round(t * FPS) < interval[1]) for t in times):
                return None, None
            if _is_job_id(source):
                canvas, avail = _record_info(source)
                if canvas is None or any(round(t * FPS) >= avail for t in times):
                    return None, None
        return deepcopy(call), None

    # Handle-backed slot: require exact expected tool, allowed handle kind, immutability, and valid effective args.
    if not isinstance(reuse, str) or not reuse:
        return None, None
    try:
        saved = box.handles.read(reuse)
    except ToolError:
        return None, None
    tool = call.get("name") or saved.get("tool")
    val = saved.get("value")
    if (tool != expected_tool or saved.get("tool") != expected_tool
            or saved.get("kind") not in expected_kinds or not isinstance(val, dict)):
        return None, None
    if saved["kind"] == "retouch" and overrides:
        if any(k in overrides and overrides[k] != v for k, v in val.items()):
            return None, None
    if tool == "composite" and "tracks" in val and overrides:
        if any(k in overrides and overrides[k] != val[k] for k in ("original", "edited", "tracks")):
            return None, None
    if tool == "export_video" and overrides:
        if any(k in overrides and overrides[k] != val.get(k) for k in ("edited", "layer_video", "start", "frames")):
            return None, None

    eff = {**val, **(overrides or {})}
    if tool == "layer_retouch":
        draft = eff.get("draft")
        if source and eff.get("source") != source:
            return None, None
        canvas, _ = _record_info(eff.get("source"))
        if canvas is None:
            return None, None
        if (not isinstance(draft, str) or os.path.islink(draft) or not os.path.isfile(draft)
                or (video and not _same_path(draft, video))):
            return None, None
        if review.video_dimensions(draft) != (canvas[0], canvas[1]):
            return None, None
        if not review.owner_ok(box, draft, eff.get("source"), require_program=False):
            return None, None
        if eff.get("masks") is not None and not _mask_ok(eff.get("masks"), eff.get("source")):
            return None, None
    elif tool == "remove_by_layers":
        if source and eff.get("source") != source:
            return None, None
        if _record_info(eff.get("source"))[0] is None:
            return None, None
        if eff.get("masks") is not None and not _mask_ok(eff.get("masks"), eff.get("source")):
            return None, None
        cast = eff.get("cast")
        if isinstance(cast, str) and (cast.lower().endswith(".npz") or os.sep in cast):
            if not _mask_ok(cast, eff.get("source")):
                return None, None
        if require_draw is False:
            from freedirector.video_agent.workflow import layers
            if val.get("draw") is not False or eff.get("draw") is not False:
                return None, None
            if not isinstance(eff.get("query"), str) or not eff["query"].strip():
                return None, None
            if overrides and any(k in overrides and overrides[k] != val.get(k) for k in overrides):
                return None, None
            bound_span = (saved.get("plan") or {}).get("export_interval") if isinstance(saved.get("plan"), dict) else None
            cur_span = layers._export_interval(box, eff["source"])
            if (not (isinstance(bound_span, list) and len(bound_span) == 2 and all(type(v) is int for v in bound_span))
                    or cur_span != bound_span or (interval and interval != bound_span)):
                return None, None
            if eff.get("shots") is not None:
                try:
                    layers.check_shots(box.folder, eff["source"], eff["shots"])
                except ToolError:
                    return None, None
    elif tool == "composite":
        if source and eff.get("original") != source:
            return None, None
        if _record_info(eff.get("original"))[0] is None:
            return None, None
        edited = eff.get("edited")
        if not isinstance(edited, str) or not edited:
            return None, None
        if not (os.path.isfile(edited) or (_is_job_id(edited) and _record_info(edited)[0] is not None)):
            return None, None
        base_video = eff.get("base_video")
        if base_video is not None and (not isinstance(base_video, str) or not os.path.isfile(base_video)):
            return None, None
        tracks = eff.get("tracks")
        if isinstance(tracks, dict):
            for entry in tracks.values():
                paths = [entry] if isinstance(entry, str) else entry if isinstance(entry, list) else ()
                if any(isinstance(p, str) and p.lower().endswith(".npz") and not _mask_ok(p, eff.get("original")) for p in paths):
                    return None, None
    elif tool == "export_video":
        edited = eff.get("edited")
        if source and edited != source:
            return None, None
        canvas, avail = _record_info(edited)
        if canvas is None:
            return None, None
        layer = eff.get("layer_video")
        target_video = expected_video or video
        if (not isinstance(layer, str) or os.path.islink(layer) or not os.path.isfile(layer)
                or (target_video and not _same_path(layer, target_video))):
            return None, None
        if not review.owner_ok(box, layer, edited, require_program=False):
            return None, None
        start, frames = eff.get("start"), eff.get("frames")
        if type(start) is not int or type(frames) is not int or start < 0 or frames <= 0:
            return None, None
        if interval and (start != interval[0] or frames != interval[1] - interval[0]):
            return None, None
        if start + frames > avail:
            return None, None
    else:
        return None, None

    clean = dict(name=tool, reuse=reuse, args=dict(overrides or {}))
    if call.get("dry_run"):
        clean["dry_run"] = True
    return clean, dict(saved, effective=eff)


def validated_calls(box, *, source, video, pre_overlay=None, interval=None, job=None,
                    inspect=None, retouch=None, repair=None, draft=None, composite=None,
                    pre_overlay_export=None, deliver=None):
    """Single source of truth for validating every optional call slot on a take or receipt."""
    specs = (
        ("inspect", inspect, "frames", None, dict(source=source, video=video, expected_video=pre_overlay, interval=interval, job=job)),
        ("retouch", retouch, "layer_retouch", ("retouch",), dict(source=source, video=video)),
        ("repair", repair, "remove_by_layers", ("layer", "preview"), dict(source=source)),
        ("draft", draft, "remove_by_layers", ("layer",), dict(source=source, require_draw=False)),
        ("composite", composite, "composite", ("layer", "preview"), dict(source=source, video=video)),
        ("pre_overlay_export", pre_overlay_export, "export_video", ("layer", "preview"),
         dict(source=source, expected_video=pre_overlay, interval=interval)),
        ("deliver", deliver, "export_video", ("layer", "preview"),
         dict(source=source, expected_video=video, interval=interval)),
    )
    calls, saved, rejected = {}, {}, {}
    for slot, raw, tool, kinds, kw in specs:
        if raw is None:
            continue
        clean, rec = valid_call(box, raw, expected_tool=tool, expected_kinds=kinds, **kw)
        if clean is None:
            rejected[slot] = f"Stored {slot} call is invalid, stale, or mismatched for {tool}; omitted for safety."
        else:
            calls[slot] = clean
            if rec is not None:
                saved[slot] = rec
    return calls, saved, rejected


def _facts(box, take):
    res = take.get("result") or {}
    source = take.get("source")
    plan = {}
    if _is_job_id(source):
        try:
            plan = bind.span(box.folder, source)
        except (ToolError, OSError, ValueError):
            plan = {}
    first, end = plan.get("first"), plan.get("end")
    interval = [first, end] if type(first) is int and type(end) is int and 0 <= first < end else None
    video, delivered, masks = take.get("video"), take.get("delivered"), res.get("masks")
    pre = take.get("pre_overlay") or res.get("pre_overlay")
    return dict(
        take=take["take"], raw=take, res=res, source=source, interval=interval,
        action=take.get("action") or res.get("route"), way=take.get("way") or res.get("way"),
        on=take.get("on"), root=take.get("root"),
        video=video, video_ok=isinstance(video, str) and os.path.isfile(video),
        delivered=delivered, delivered_ok=isinstance(delivered, str) and os.path.isfile(delivered),
        job=take.get("job") or res.get("take_job"),
        masks=masks, masks_ok=_mask_ok(masks, source),
        detector_query=take.get("detector_query") or res.get("detector_query"),
        foreground_restored=take.get("foreground_restored") or res.get("foreground_restored") or res.get("restored_front"),
        pre_overlay=pre, pre_ok=isinstance(pre, str) and os.path.isfile(pre),
        unresolved=res.get("unresolved"),
        same_as=take.get("same_as") or res.get("same_as"),
        repair_support=res.get("repair_support"),
        look=take_store.look(take.get("look") if take.get("look") is not None else res.get("look")),
        warnings=list(res.get("warnings") or ()),
    )


def _summary(facts):
    out = dict(take=facts["take"], action=facts["action"], source=facts["source"])
    for k in ("way", "on", "root", "interval", "job", "detector_query", "same_as", "foreground_restored", "repair_support"):
        if facts.get(k):
            out[k] = facts[k]
    if facts["look"]:
        out["look"] = facts["look"]
    if facts["unresolved"]:
        out["unresolved"] = {k: v for k, v in facts["unresolved"].items()
                             if k in ("share_of_hole", "unknown_share", "unknown_masks")}
    if facts["warnings"]:
        out["warnings"] = facts["warnings"]
    return out


def _prepared(box, facts):
    """Build actor-facing prepared action descriptors from validated_calls without private sentinel keys."""
    res = facts["res"]
    delivered_ready = facts["delivered_ok"] and not res.get("error")
    first = res.get("first")
    draft_raw = None if _same_path(first, facts["video"]) else res.get("draft_call")
    calls, saved, rejected = validated_calls(
        box, source=facts["source"], video=facts["video"], pre_overlay=facts["pre_overlay"],
        interval=facts["interval"], job=facts["root"],
        inspect=res.get("inspect_call"), retouch=res.get("retouch_call"),
        repair=res.get("repair_call"), draft=draft_raw, composite=res.get("composite_call"),
        pre_overlay_export=res.get("pre_overlay_export_call"),
        deliver=None if delivered_ready else facts["raw"].get("delivery"),
    )
    actions = {}
    if "inspect" in calls:
        actions["inspect"] = dict(destination="tool_call", call=calls["inspect"], status="ready_to_execute", executable=True)
    if "retouch" in calls:
        has_rect = "rectangle" in ((getattr(box, "planner", None) and box.planner.controls.get("tool_call", {}).get("properties")) or {})
        actions["retouch"] = dict(
            destination="tool_call", call=calls["retouch"], status="incomplete_prepared_call", executable=False,
            missing_required=["args.patches"],
            note=("Preview with tool_call(rectangle=...) or add args.patches on this bound retouch_call with dry_run=true."
                  if has_rect else "Fill args.patches on this bound retouch_call and keep dry_run=true to preview first."),
        )
    if "repair" in calls:
        eff = (saved.get("repair") or {}).get("effective") or {}
        needs_prompt = not bool(eff.get("prompt"))
        actions["repair"] = dict(
            destination="tool_call", call=calls["repair"],
            status="incomplete_prepared_call" if needs_prompt else "prepared_preview_ready",
            executable=not needs_prompt,
            **({"missing_required": ["args.prompt"]} if needs_prompt else {}),
            note="Preview unknown-region repair before running; denoising applies only when dry_run=false.",
        )
    if "draft" in calls:
        actions["retain_draft"] = dict(
            destination="tool_call", call=calls["draft"],
            status="ready_to_execute", executable=True,
            note="0 NFE draw=false replay with the exact bound settings; then run its returned export_call (export_video) and finish.",
        )
    if "composite" in calls:
        actions["composite"] = dict(destination="tool_call", call=calls["composite"], status="ready_to_execute", executable=True)
    if "pre_overlay_export" in calls:
        actions["pre_overlay_export"] = dict(
            destination="tool_call", call=calls["pre_overlay_export"], status="ready_to_execute", executable=True,
            note="Inspect files.pre_overlay first; removing protection can harm an occluder.",
        )
    if delivered_ready:
        actions["deliver"] = dict(
            destination="finish", call=dict(final_run=facts["take"]),
            status="incomplete_prepared_call", executable=False, missing_required=["report"],
            note="Supply your grounded report when calling finish(final_run=..., report=...).",
        )
    elif "deliver" in calls:
        actions["deliver"] = dict(destination="tool_call", call=calls["deliver"], status="ready_to_execute", executable=True)
    return actions, saved, rejected


def _base(planner, card):
    from . import _method
    row = _method(card, planner.controls)
    return {k: v for k, v in row.items() if k not in ("tool_call", "direct", "inputs")}


def _missing(planner, card, reason, *, observations=None):
    out = dict(_base(planner, card), status="missing_prerequisite", executable=False, missing_prerequisite=reason)
    if observations:
        out["observations"] = observations
    return out


def _template(planner, card, known, missing, *, observations=None, note=None, extra=None):
    from . import preview_by_default
    call = dict(recipe=card.key, args=known, **({"dry_run": True} if preview_by_default(card) else {}))
    out = dict(_base(planner, card), destination="tool_call", call=call, known_inputs=known,
               missing_required=missing, status="incomplete_template", executable=False)
    if observations:
        out["observations"] = observations
    if note:
        out["note"] = note
    if extra:
        out.update(extra)
    return out


def _bind(planner, box, card, facts, prepared, saved, *, explicit_donor=False):
    from freedirector.video_agent.workflow import review
    from . import inputs
    key, src, span, res = card.key, facts["source"], facts["interval"], facts["res"]

    if key == "donor_retouch":
        if "retouch" in prepared:
            val = (saved.get("retouch") or {}).get("effective") or {}
            obs = dict(source=val.get("source"), draft=val.get("draft"),
                       has_limit_masks=bool(val.get("masks")))
            can_review = bool(explicit_donor and span and review._interactive_agent(box))
            events, _ = review.take_transitions(
                box, facts["raw"], val.get("source"), val.get("draft"), span, allow_scan=can_review,
            )
            if events:
                rev = review.build_review_evidence(
                    box, facts["raw"], source=val.get("source"), draft=val.get("draft"),
                    interval=span, events=events, attach_images=can_review, seen_sheet=res.get("sheet"),
                )
                if rev:
                    obs["review"] = rev
            return dict(_base(planner, card), **prepared["retouch"], observations=obs)
        stale = "Saved retouch_call handle is stale or mismatched." if res.get("retouch_call") else None
        if not (src and facts["video_ok"]):
            return _missing(planner, card, stale or "No valid full-grid draft video on this take for donor_retouch.")
        known = dict(source=src, draft=facts["video"], **({"masks": facts["masks"]} if facts["masks_ok"] else {}))
        note = ("No compatible limit mask is bound; never widen patches to the whole frame."
                if not facts["masks_ok"] else "Bound to full-grid draft and limit masks; add patches to preview.")
        return _template(planner, card, known, ["patches"],
                         observations=dict(has_limit_masks=facts["masks_ok"]),
                         note=f"{stale} {note}" if stale else note)

    if key == "unknown_background":
        if "repair" in prepared:
            val = (saved.get("repair") or {}).get("effective") or {}
            return dict(_base(planner, card), **prepared["repair"],
                        observations=dict(source=val.get("source"), unresolved=facts["unresolved"]))
        if "retain_draft" in prepared:
            val = (saved.get("draft") or {}).get("effective") or {}
            return dict(_base(planner, card), **prepared["retain_draft"],
                        observations=dict(source=val.get("source"), first=res.get("first")))
        if res.get("first") and not _same_path(res.get("first"), facts["video"]):
            from freedirector.video_agent.workflow import layers
            stale = "Saved draft_call handle is stale, forged, or mismatched. " if res.get("draft_call") else ""
            return _template(planner, card, dict(source=src, draw=False) if src else dict(draw=False), ["query"],
                             observations=dict(first=res.get("first")),
                             note=f"{stale}{layers.DRAFT_FALLBACK_TIP}")
        if not facts["unresolved"]:
            return _missing(planner, card, "This take has no recorded unresolved unknown region to repair.")
        stale = "Saved repair_call handle is stale or mismatched. " if res.get("repair_call") else ""
        return _template(planner, card, dict(source=src) if src else {}, ["query", "prompt"],
                         observations=dict(unresolved=facts["unresolved"]),
                         note=f"{stale}Supply the target query and unobstructed scene prompt explicitly.")

    if key == "pixel_finish":
        job = facts["job"]
        jc, _ = _record_info(job)
        if not (src and jc is not None):
            return _missing(planner, card, "No recorded generated files.job on this take; do not pass a delivered crop or pixel layer as edited.")
        sc, _ = _record_info(src)
        if sc and sc != jc:
            return _missing(planner, card, f"Source canvas {sc} does not match generated job canvas {jc}.")
        obs = dict(source=src, job=job, **({"pre_overlay": facts["pre_overlay"]} if facts["pre_overlay"] else {}))
        return _template(planner, card, dict(original=src, edited=job),
                         ["take or take_edit (explicit outline choice; optional keep/base_video)"],
                         observations=obs,
                         note="Choose outlines and foreground protection explicitly. If stacking on base_video, use a full-grid layer.")

    if key == "delivery":
        actions = {}
        if "deliver" in prepared:
            actions["deliver_take"] = prepared["deliver"]
        if "retain_draft" in prepared:
            actions["retain_draft"] = prepared["retain_draft"]
        if "pre_overlay_export" in prepared:
            actions["pre_overlay_export"] = prepared["pre_overlay_export"]
            if facts["pre_ok"] and "frames" in box.names and src:
                actions["inspect_pre_overlay"] = dict(
                    destination="tool_call",
                    call=dict(name="frames", args=dict(video=facts["pre_overlay"], ref=src)),
                    status="ready_to_execute", executable=True,
                    note="Optional: pass args.indices or args.times to target specific frames.",
                )
        obs = dict(source=src, visible_interval=span, delivered=facts["delivered"], pre_overlay=facts["pre_overlay"])
        if not actions:
            return _missing(planner, card, "No validated delivery handle or delivered file on this take.", observations=obs)
        primary = actions.get("deliver_take") or next(iter(actions.values()))
        out = dict(_base(planner, card), actions=actions, destination=primary["destination"], call=primary["call"],
                   status=primary["status"], executable=primary["executable"], observations=obs)
        if primary.get("missing_required"):
            out["missing_required"] = list(primary["missing_required"])
        return out

    if key == "tint_preview":
        obs = {k: v for k, v in (("draft", facts["video"] if facts["video_ok"] else None),
                                 ("masks", facts["masks"] if facts["masks_ok"] else None)) if v}
        extra = {"prepared_composite": prepared["composite"]} if "composite" in prepared else None
        return _template(planner, card, dict(source=src) if src else {}, ["query", "rgb"],
                         observations=obs, extra=extra,
                         note="Supply desired pigment (rgb), query, selection and exclusions explicitly. A track is not a paint mask.")

    if card.control in planner.controls:
        missing = list(planner.controls[card.control]["required"])
        return dict(_base(planner, card), destination=card.control, call=dict(dry_run=True),
                    known_inputs={}, missing_required=missing, status="incomplete_template", executable=False)

    props = TOOLS[card.tool].parameters.get("properties", {})
    known = {}
    if src and "source" in props:
        known["source"] = src
    elif src and key in ("locate_part", "cross_shot_identity"):
        known["video"] = src
    if span and (card.tool in bind.SHOT_TOOLS or key in ("locate_part", "track_subject", "foreground_guard")):
        known["first"], known["end"] = span
    missing = [k for k in inputs(card) if k not in known and not k.startswith("optional ")
               and not ("first" in known and ("first/end" in k or "shot" in k))]
    obs, note = {}, None
    if key in ("locate_part", "track_subject", "foreground_guard"):
        if facts["detector_query"]:
            obs["detector_query"] = facts["detector_query"]
        if span:
            obs["visible_interval"] = span
        note = "Choose query/point explicitly; a previous detector_query may reflect an earlier failed selection."
    return _template(planner, card, known, missing or ["query"], observations=obs, note=note)


def _fit(planner, box, card, facts, prepared, saved):
    """Derive multi-match suitability directly from _bind so fit and bindings never drift."""
    bound = _bind(planner, box, card, facts, prepared, saved)
    if bound.get("status") == "missing_prerequisite":
        return dict(fit="incompatible", contraindication=bound["missing_prerequisite"])
    note = bound.get("note")
    if not note and bound.get("destination") == "finish":
        note = f"Ready to finish ({facts['take']}) once report is provided."
    return dict(fit="compatible", **({"note": note} if note else {}))


def _match_fixes(query, fixes):
    """Match natural-language defect descriptions against this take's applicable ladders.FIXES rows."""
    from . import STOP
    q = query.casefold()
    q_words = {w for w in re.findall(r"[a-z0-9]+", q) if len(w) >= 3 and w not in STOP}
    q_cjk = re.findall(r"[\u3400-\u9fff]{2,}", q)
    if not (q_words or q_cjk):
        return []
    scored = []
    for row in fixes:
        hay = " ".join(str(row.get(k, "")) for k in ("if", "then", "do")).casefold()
        h_words = {w for w in re.findall(r"[a-z0-9]+", hay) if len(w) >= 3 and w not in STOP}
        hits = len(q_words & h_words) + sum(1 for tok in q_cjk if tok in hay)
        if hits:
            scored.append((hits, row))
    scored.sort(key=lambda item: -item[0])
    return [row for _, row in scored[:4]]


def lookup(planner, box, query, take):
    from freedirector.video_agent.workflow import subject
    from . import FIX_QUERIES, GROUPS, LAYER_QUERIES, PARENT, _guidance_for

    facts = _facts(box, take)
    prepared, saved, rejected = _prepared(box, facts)
    tname, summary = facts["take"], _summary(facts)
    text = query.strip().casefold()

    if text in FIX_QUERIES:
        from freedirector.video_agent.workflow import review
        return dict(
            origin=planner.origin, on=tname, take=summary, fixes=subject.fixes_for_take(take),
            selection_help=review.SELECTION_HELP,
            **({"prepared_actions": prepared} if prepared else {}),
            **({"omitted_actions": rejected} if rejected else {}),
            note=f"Full advice for {tname} from ladders.FIXES and verified state. "
                 f"Pass a recipe key or defect description with on={tname!r} for method details.",
        )
    if text in LAYER_QUERIES:
        return dict(planner.lookup(query), on=tname, take=summary,
                    note=f"Enabled layer recipe keys for {tname}. Call edit_recipe(query=key, on={tname!r}) for verified bindings.")
    if text in planner.enabled and text not in PARENT:
        return dict(planner.lookup(query), on=tname, take=summary)
    if any(not text or g.path == text or g.path.startswith(text + "/") for g in GROUPS):
        return dict(planner.lookup(query), on=tname, take=summary,
                    **({"prepared_action_slots": sorted(prepared)} if prepared else {}),
                    note=f"Read-only browse on {tname}. Use query='fixes', a defect or a recipe key with on={tname!r}.")

    keys = list(dict.fromkeys(s.strip() for s in query.casefold().split(",")))
    exact = bool(keys) and any(k in PARENT for k in keys) and all(k.isidentifier() for k in keys)
    spaced = next((k for k in planner.cards if "_" in k and text == k.replace("_", " ")), None)
    if spaced and not exact:
        cards, exact = [planner.cards[spaced]], True
    else:
        cards = planner.match(query, key_phrases=True)

    matched_fixes = [] if exact else _match_fixes(query, subject.fixes_for_take(take))
    if not cards:
        if matched_fixes:
            return dict(
                origin=planner.origin, on=tname, take=summary, recipes={}, fixes=matched_fixes,
                **({"prepared_actions": prepared} if prepared else {}),
                **({"omitted_actions": rejected} if rejected else {}),
                note=f"Conditional lexical matches for {tname} from ladders.FIXES; check frames or "
                     f"call edit_recipe(query='fixes', on={tname!r}) for all options.",
            )
        return dict(origin=planner.origin, on=tname, recipes={},
                    note=f"No enabled recipe matched for {tname}. Use edit_recipe(query='fixes', on={tname!r}), "
                         "edit_recipe() for topics, or edit_recipe(raw=true) without on for raw tools.")

    guidance = _guidance_for(cards, planner.enabled)
    if exact or len(cards) == 1:
        return dict(origin=planner.origin, on=tname, take=summary,
                    recipes={c.key: _bind(planner, box, c, facts, prepared, saved,
                                          explicit_donor=(exact and c.key == "donor_retouch")) for c in cards},
                    **({"matching_fixes": matched_fixes} if matched_fixes else {}),
                    **({"note": f"Conditional match for {tname}; check frames or call edit_recipe(query='fixes', on={tname!r})."}
                       if not exact else {}),
                    guidance=guidance)
    matched = {c.key: dict(when=c.tip, method=c.method, recovery=c.recovery, **_fit(planner, box, c, facts, prepared, saved))
               for c in cards}
    return dict(origin=planner.origin, on=tname, take=summary, recipes=matched,
                **({"matching_fixes": matched_fixes} if matched_fixes else {}), guidance=guidance,
                note=f"Multiple methods matched for {tname} (conditional). Call edit_recipe(query='<key>', on={tname!r}) "
                     "for verified inputs, or query='fixes' for all options.")
