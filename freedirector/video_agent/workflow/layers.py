# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Layer tool calls in a session: input checks before any tracking, and the optional next calls offered on a
result (a retouch on the measured hole, a stack on saved masks, a placement, a guarded retry, an export with the
source sound, a tint reference on a generated take). An offer is a prepared call the agent runs explicitly.
Nothing here spends NFE."""
import math
import os
from pathlib import Path

from freedirector.harness import TOOLS, ToolError, client, jobs
from freedirector.harness.composition import layertools
from freedirector.harness import registry, tools
from freedirector.harness.rendering.film import _import_record
from freedirector.video_agent.workflow import passes
from freedirector.video_agent.recipes.bind import span
from freedirector.video_agent.session.source import digest


def shot_owner(name, view):
    """Return the job whose working clock bounds `shots`."""
    if name != "composite" or any(view.get(k) is not None for k in ("base_video", "place", "tracks")):
        return view.get("source", view.get("original"))
    subs = view.get("subjects")
    sub_dicts = [s for s in subs if isinstance(s, dict)] if isinstance(subs, list) else []
    orig_side = bool(view.get("take") or view.get("keep")
                     or any(s.get("take") or s.get("leave") for s in sub_dicts))
    edit_side = bool(view.get("take_edit") or any(s.get("take_edit") for s in sub_dicts))
    if edit_side and not orig_side:
        return view.get("edited")
    return view.get("original")


def check_inputs(folder, name, args):
    """Report independent mistakes in a layer request together, before any tracking."""
    schema = TOOLS[name].parameters
    props = schema["properties"]
    if props.get("shots") is not layertools.SHOTS:
        return
    view = registry.decode_containers(args, schema)
    for field in ("source", "original", "edited"):
        if field in props and field in view and view[field] is not None:
            errors = registry.validate(view[field], props[field], "$." + field)
            if errors:
                raise ToolError("; ".join(errors))
    shots = view.get("shots")
    if "shots" in view and shots is not None and (not isinstance(shots, list) or not shots):
        errors = registry.validate(shots, props["shots"], "$.shots")
        if errors:
            raise ToolError("; ".join(errors))
    problems = []
    try:
        check_shots(folder, shot_owner(name, view), shots)
    except ToolError as error:
        problems.append(str(error))
    bad_points = False
    for field in ("at", "keep"):
        if field not in view or view[field] is None or props.get(field, {}).get("items") is not layertools.S.POINT:
            continue
        points = view[field]
        if (not isinstance(points, list) or not points or any(
                not isinstance(p, list) or len(p) != 3 or
                not all(type(v) is int or (type(v) is float and math.isfinite(v)) for v in p) or
                not (0 <= p[0] <= 1 and 0 <= p[1] <= 1 and p[2] >= 0)
                for p in points)):
            bad_points = True
            problems.append(f"Give {field}=[[x,y,seconds]] even for one point. Use x,y in 0..1 and "
                            "job time in seconds inside the selected shot.")
    if (not bad_points
            and props.get("at", {}).get("items") is layertools.S.POINT
            and props.get("keep", {}).get("items") is layertools.S.POINT
            and view.get("at") is not None and view.get("keep") is not None):
        try:
            layertools._check_at_keep(view["at"], view["keep"])
        except ToolError as error:
            problems.append(str(error))
    if not problems:
        checked = {k: v for k, v in view.items() if k not in ("dry_run", "worker") and v is not None}
        errors = registry.validate(checked, dict(schema, required=[]))
        if errors:
            problems.append("; ".join(errors))
    if not problems:
        try:
            layertools.check_point_timing(props, view, folder=folder)
        except ToolError as error:
            problems.append(str(error))
    if (name in ("restyle_by_repair", "restyle_by_draft") and view.get("finish") != "tint"
            and isinstance(view.get("prompt"), str) and isinstance(view.get("phrase"), str)):
        try:
            tools._check_phrases(view["prompt"], [view["phrase"]])
        except ToolError:
            problems.append("Copy phrase as one continuous span from prompt. Use expect for a separate check.")
    if problems:
        raise ToolError(" ".join(problems))


def check_shots(folder, source, shots):
    """Catch frame/second mix-ups when a session knows its imported job length."""
    if not isinstance(shots, list) or not shots:
        return
    # Working canvas record (including inherited source records) takes precedence over span arguments.frames.
    frames = passes.working_canvas_frames(folder, source)
    for s in shots:
        if not isinstance(s, list) or len(s) != 2 or not all(
                type(t) is int or type(t) is float and math.isfinite(t*24) for t in s):
            raise ToolError("Raw shots takes [[start_seconds,end_seconds],...]. "
                            "A layer recipe accepts shot or first/end in job frames.")
        if (s[0] < 0 or round(s[0]*24) >= round(s[1]*24)
                or frames and round(s[1]*24) > frames):
            length = f" The known range ends at {frames}/24 seconds." if frames else ""
            raise ToolError("Use increasing [start_seconds,end_seconds] pairs in shots." + length +
                            " For frames use a layer recipe with first/end instead.")


def _compare_paint(history, source, query, path):
    """Compare exact pre-encode writes within one live session. Never count protected pixels."""
    from sys import getsizeof
    from zipfile import BadZipFile
    import numpy as np

    if not isinstance(path, str):
        return
    file = Path(path)
    budget = 64 << 20
    try:
        if (not file.name.startswith("paint_") or file.is_symlink() or
                file.resolve().parent != (Path(client.OUT) / "layers").resolve()):
            return
        with np.load(file, allow_pickle=False) as data:
            shape = tuple(int(n) for n in data["tint_shape"])
            if len(shape) != 3 or min(shape) <= 0 or str(data["tint_source"]) != source:
                return
            n, h, w = shape
            if n*h*((w+7)//8) > budget:
                return
            bits = data["tint_bits"]
            if bits.dtype != np.uint8 or bits.shape != (n, h, (w+7)//8):
                return
    except (BadZipFile, OSError, ValueError, KeyError, TypeError, EOFError):
        return
    # A Python integer gives an exact, vectorized population count even on older NumPy.
    sample = int.from_bytes(bits, "little")
    if not sample:
        return
    best = None
    for job, dims, label, previous in reversed(history):
        if job != source or dims != shape:
            continue
        iou = (sample & previous).bit_count() / (sample | previous).bit_count()
        if best is None or iou > best[0]:
            best = iou, label
    history.append((source, shape, query, sample))
    while len(history) > 8 or sum(getsizeof(row[-1]) for row in history) > budget:
        history.pop(0)
    if best:
        return dict(earlier_query=best[1], changed_pixel_iou=round(best[0], 5),
                    note="Closest recent paint mask on this source. Near 1 means nearly the same pixels, "
                         "even with a different query. If spill persists, narrow the selection or change method.")


def _has_patch(result):
    patches = result.get("patch")
    return any(patches) if isinstance(patches, list) else bool(patches)


def _call(box, name, inputs, **options):
    return dict(name=name, reuse=box.handles.save(name, "layer", inputs), args={}, **options)


def _retry(box, name, args, **changes):
    inputs = {k: v for k, v in args.items() if k not in ("dry_run", "out")}
    return _call(box, name, {**inputs, **changes}, dry_run=True)


def _stack(box, result, source, video, masks, required=True, **options):
    inputs = dict(edited=video, original=source, masks=masks, **options)
    tip = (
        "Raw draft_tint is an intermediate preview with no delivery action. Inspect it first, then run "
        "composite_call with args={} (and use its finish_args or export_call after checking). To stack onto "
        "a full-grid prior layer, set args.base_video (and keep + keep_source=base_video for foreground there)."
        if required else
        "To stack this layer onto a full-grid prior layer instead of delivering it alone, run composite_call "
        "with args.base_video (and keep + keep_source=base_video for foreground there)."
    )
    return dict(result, composite_call=_call(box, "composite", inputs), stack_tip=tip)


def _inspect_stack(box, args, result):
    """Offer a comparison at measured crossings or mismatches. A shape change can be intentional."""
    guard = result.get("keep_coverage", {})
    prior = result.get("base_overlap", {})
    tips = []
    if args.get("base_video") and args.get("keep") and result.get("keep_source") == "original":
        result = dict(result, base_keep_call=_retry(box, "composite", args, keep_source="base_video"))
        tips.append("keep followed original. For foreground on the accepted layer preview base_keep_call.")
    if guard.get("frames_seen") == 0:
        tips.append("No effective keep pixels. Check the query, source and visible interval.")
    elif guard.get("peak_share", 0) >= .5:
        tips.append(f"Peak keep coverage is {guard['peak_share']:.1%} of the target. Check the visible interval.")
    if prior.get("changed_again_px"):
        tips.append("Review overlapping changes at base_overlap.peak_frame for layer order.")
    indices = [d["peak_frame"] for d in (guard, prior) if "peak_frame" in d]
    low = [s["overlap_min_frame"] for s in result.get("subjects", [result])
           if s.get("overlap_min", 1) < .5 and "overlap_min_frame" in s]
    if low:
        indices.extend(low)
        tips.append("Old/new outline IoU dips below 0.5. Check for double edges if the shape should agree.")
    if tips:
        result = dict(result, stack_tip=" ".join(tips))
    if indices and "frames" in box.names:
        view = dict(video=result["video"], ref=args.get("base_video") or args["original"],
                    indices=sorted(set(indices))[:12], layout="compact")
        result = dict(result, inspect_call=dict(name="frames", args=view))
    return result


DRAFT_FALLBACK_TIP = (
    "first is an intermediate 0-NFE preview with no direct delivery action (neither export_video nor finish "
    "accepts it; no exact safe replay handle could be bound). Call remove_by_layers explicitly with draw=false "
    "and the exact same source, selection, camera, foreground, cast and interval settings, then use its "
    "returned export_call or finish_args."
)


def traced_layer_draft(source, result, *, roots=None):
    """Return result['first'] only when distinct from result['take'] and positively traced to layer_remove on source."""
    if not (isinstance(source, str) and source and isinstance(result, dict) and result.get("source") == source):
        return None
    first, take, calls = result.get("first"), result.get("take"), result.get("calls")
    if not (isinstance(first, str) and isinstance(take, str) and first and take and isinstance(calls, list) and calls):
        return None
    real_first, real_take = os.path.realpath(first), os.path.realpath(take)
    if real_first == real_take or os.path.islink(first) or not os.path.isfile(first):
        return None
    if roots is not None:
        from freedirector import agent
        if not (agent.inside(first, roots) and agent.inside(real_first, roots)):
            return None
    else:
        try:
            if not Path(first).resolve().is_relative_to(Path(client.OUT).resolve()):
                return None
        except (OSError, ValueError):
            return None
    if not any(isinstance(c, dict) and c.get("tool") == "layer_remove" and isinstance(c.get("draft"), str)
               and os.path.realpath(c["draft"]) == real_first
               and isinstance(c.get("arguments"), dict) and c["arguments"].get("source") == source
               for c in calls):
        return None
    return first


def _export_interval(box, source):
    """Verified visible delivery interval [first, end) for `source`, or None if unproved."""
    plan = span(box.folder, source)
    record = client.record(source)
    if not plan and box.planner.origin == "generated":
        # A generated session can also import donors. A donor may have padding or a separate timeline.
        if record and record.get("canvas") and _import_record(source) is None:
            plan = dict(first=0, end=record["canvas"][2])
    first, end = plan.get("first"), plan.get("end")
    if not (type(first) is int and type(end) is int and 0 <= first < end):
        return None
    canvas = record.get("canvas") if isinstance(record, dict) else None
    if isinstance(canvas, (list, tuple)) and len(canvas) == 3 and type(canvas[2]) is int:
        tail = record.get("tail_frames")
        avail = max(0, canvas[2] - tail) if type(tail) is int and tail > 0 else canvas[2]
        if end > avail:
            return None
    return [first, end]


def _draft_replay(box, args, result):
    """Build a fail-closed 0-NFE draw=false replay call when remove_by_layers selected a drawing over first."""
    from freedirector.video_agent.recipes import context

    first, take = result.get("first"), result.get("take")
    if not (isinstance(first, str) and isinstance(take, str) and first and take):
        return {}
    if os.path.realpath(first) == os.path.realpath(take):
        return {}
    source, query = args.get("source"), args.get("query")
    export_interval = _export_interval(box, source) if isinstance(source, str) else None
    if not ("remove_by_layers" in box.names and isinstance(source, str) and context._record_info(source)[0] is not None
            and isinstance(query, str) and query.strip() and export_interval is not None
            and traced_layer_draft(source, result)):
        return dict(draft_tip=DRAFT_FALLBACK_TIP)
    props = TOOLS["remove_by_layers"].parameters["properties"]
    inputs = {k: v for k, v in args.items() if k not in ("dry_run", "out") and k in props}
    cast = inputs.get("cast")
    if isinstance(cast, str) and (cast.lower().endswith(".npz") or os.sep in cast):
        if not context._mask_ok(cast, source):
            return dict(draft_tip=DRAFT_FALLBACK_TIP)
    if inputs.get("shots") is not None:
        try:
            check_shots(box.folder, source, inputs["shots"])
        except ToolError:
            return dict(draft_tip=DRAFT_FALLBACK_TIP)
    inputs["draw"] = False
    key = box.handles.save("remove_by_layers", "layer", inputs, plan={"export_interval": export_interval})
    return dict(
        draft_call=dict(name="remove_by_layers", reuse=key, args={}),
        draft_tip=(
            "first is an intermediate 0-NFE preview with no direct delivery action (neither export_video nor "
            "finish accepts it); finish_args and export_call belong to take. To deliver that 0-NFE fill instead, "
            "run draft_call (remove_by_layers with draw=false), then use its returned export_call or finish_args."
        ),
    )


def _retouch(box, name, args, result):
    """Offer the original hole with this exact draft. Keep unrestricted patches available."""
    if (result.get("error") or "layer_retouch" not in box.names
            or name not in ("layer_remove", "remove_by_layers", "layer_retouch")):
        return result
    source = args.get("source")
    if name == "layer_retouch" and not args.get("masks"):
        key = box.retouch_inputs.get((source, args.get("draft")))
        if key and args.get("patches"):
            try:
                inputs = box.handles.read(key)["value"]
            except ToolError:
                return result
            return dict(result, guarded_retry=_retry(box, name, args, **inputs),
                        scope_note="Unrestricted patches can erase crossing foreground. guarded_retry previews "
                                   "the same patches on the input draft clipped to its measured masks.")
        return result
    if result.get("dry_run") or args.get("dry_run"):
        return result
    draft = result.get("take" if name == "remove_by_layers" else "draft")
    masks = args.get("masks") if name == "layer_retouch" else result.get("masks")
    if not source or not draft or not masks:
        return result
    inputs = dict(source=source, draft=draft, masks=masks)
    key = box.handles.save("layer_retouch", "retouch", inputs)
    box.retouch_inputs[source, draft] = key
    return dict(result, retouch_call=dict(name="layer_retouch", reuse=key, args={}, dry_run=True),
                retouch_tip="For donor repair add args.patches to retouch_call. Its mask keeps the polygon "
                            "and feather inside the measured area. Check the mask at crossings.")


def _layer_key(source, path):
    return (source, os.path.realpath(path)) if isinstance(path, str) and path else (source, path)


def _retouch_visible_span(box, args, result):
    """Narrow layer_retouch preview visible_interval using the session's recorded delivery span when present."""
    if not result.get("geometry_available") or not isinstance(result.get("patches"), list) or not isinstance(args.get("source"), str):
        return result
    plan = span(box.folder, args["source"])
    first, end = plan.get("first"), plan.get("end")
    if not (isinstance(first, int) and isinstance(end, int) and 0 <= first < end):
        return result
    base = result.get("visible_interval")
    if isinstance(base, list) and len(base) == 2 and all(isinstance(x, int) for x in base):
        vis = [max(base[0], first), min(base[1], end)]
    else:
        vis = [first, end]
    if vis[0] >= vis[1]:
        return result
    patches = []
    for row in result["patches"]:
        if isinstance(row, dict) and isinstance(row.get("covered_interval"), list) and len(row["covered_interval"]) == 2:
            lo = max(row["covered_interval"][0], vis[0])
            hi = min(row["covered_interval"][1], vis[1])
            row = dict(row)
            if lo < hi:
                row["visible_interval"] = [lo, hi]
                row["visible_first"] = lo
                row["visible_last"] = hi - 1
                row["visible_frame_count"] = hi - lo
                row["destination_times_s"] = [round(lo / tools.FPS, 3), round((hi - 1) / tools.FPS, 3)]
            else:
                row["visible_interval"] = None
                row["visible_frame_count"] = 0
                row.pop("visible_first", None)
                row.pop("visible_last", None)
                row.pop("destination_times_s", None)
        patches.append(row)
    return dict(result, visible_interval=vis, visible_first=vis[0], visible_last=vis[1] - 1,
                visible_frame_count=vis[1] - vis[0], patches=patches)


def next_layer(box, name, args, result):
    """Prepare optional calls from observed files and the original delivery interval."""
    if not getattr(box.session.a, "finish_edit", False):
        return result
    result = _retouch(box, name, args, result)
    if result.get("dry_run") or args.get("dry_run"):
        if name == "layer_retouch" and not result.get("error"):
            return _retouch_visible_span(box, args, result)
        return result
    if result.get("error"):
        partial = result.get("partial")
        if (name == "remove_by_layers" and not args.get("prompt") and isinstance(partial, dict)
                and partial.get("source") == args.get("source") and partial.get("draft")):
            box.unfinished_layers.add(_layer_key(args["source"], partial["draft"]))
            return dict(result, repair_call=_call(box, name, args, dry_run=True),
                        next_step="Check partial.draft first. If the selection is correct, add args.prompt "
                                  "describing the uncovered scene to repair_call. Preview before denoising.")
        return result
    if (name in ("place_reference", "edit_region", "branch", "repair") and "pixel_finish" in box.planner.cards
            and args.get("source") and result.get("job") and result.get("status") in ("done", "cached")):
        return dict(result, layer_option=(
            f"If pixel delivery is allowed and only the subject is good, use pixel_finish with "
            f"original={args['source']}, edited={result['job']}, take_edit=[new query]. "
            "Check the old outline before adding take. Continue model work from a job."))
    if result.get("source_hues") and "draft_tint" in box.names and "source_rgb" not in args:
        tip = ("For white or silver keep select=bright and omit source_rgb. Check the track at occlusions. "
               "The chromatic samples in source_hues can belong to other surfaces." if args.get("select") == "bright"
               else "For visible spill, inspect source_hues at the given frame and normalized xy. "
                    "For a distinct hue reuse the track with its old rgb as source_rgb and omit select. "
                    "For white or silver use select=bright alone.")
        result = dict(result, colour_tip=tip + " Each leave query can track every bystander separately.")
    if name == "draft_tint" and result.get("draft") and result.get("masks") and "composite" in box.names:
        if not result.get("frames_with_tint"):
            return dict(result, warning="No painted frames. Check the old colour and track.")
        overlap = _compare_paint(box.recent_paint, args["source"], args["query"], result["masks"])
        if overlap:
            result = dict(result, paint_overlap=overlap)
        return _stack(box, result, args["source"], result["draft"], result["masks"], grow=2)
    if name in ("layer_remove", "remove_by_layers"):
        if name == "remove_by_layers":
            replay = _draft_replay(box, args, result)
            if replay:
                result = dict(result, **replay)
        if name == "remove_by_layers" and result.get("unresolved"):
            drew = isinstance(result.get("drawings"), list) and bool(result["drawings"])
            intro = "A drawing was tried and rejected. This take uses the layer fill." if drew else "No model ran."
            result = dict(result, repair_call=_retry(box, name, args, draw=True),
                          unresolved_tip=f"{intro} Look at the take where unresolved.masks holds unknown pixels "
                                         "first. A clean frame of the place: add patches to retouch_call (0 NFE). "
                                         "The model's drawing of those pixels only: preview repair_call (it costs "
                                         "denoising; its prompt describes the scene without the object).")
        if result.get("cutout") and "composite" in box.names:
            result = dict(result, placement_tip="For relocation give these masks and a clean plate to "
                          "place_subject. With base_video and keep it tracks foreground on that layer by default. "
                          "Set keep_source=original for the source track.")
        foreground = result.get("foreground") or {}
        video = result.get("draft" if name == "layer_remove" else "take")
        if video and foreground.get("crossing") and "frames" in box.names:
            view = dict(video=video, ref=args["source"], **foreground["crossing"])
            result = dict(result, crossing_frames=view, inspect_call=dict(name="frames", args=view))
            if foreground.get("overlap_with_hole_px"):
                result["crossing_tip"] = ("Check inspect_call. For a reliable foreground track try "
                                          "protect_mode=exact and check for target residue.")
                if name == "layer_remove" and args.get("protect") and args.get("protect_mode") != "exact":
                    result["exact_call"] = _retry(box, name, args, protect_mode="exact")
            elif args.get("camera") == "track" and not args.get("protect_frames"):
                result["crossing_tip"] = ("Check inspect_call. For a duplicate caused by a track "
                                          "gap, try protect_frames covering that gap. Check unknown areas.")
    return offer_export(box, name, args, result)


def _repair(box, args, result):
    """Never silently discard a supplied plate or a camera setting for a hybrid repair."""
    inputs = {k: v for k, v in args.items() if k != "dry_run"}
    if ("remove_by_layers" in box.names and box.planner.origin == "imported"
            and inputs.keys() <= TOOLS["remove_by_layers"].parameters["properties"].keys()):
        return dict(result, repair_call=_call(box, "remove_by_layers", inputs, dry_run=True),
                    next_step="Inspect the selection and unseen areas. Add args.prompt describing the uncovered "
                              "scene to repair_call. Preview first. Running it costs denoising.")
    return dict(result, next_step="Inspect the placeholder. Repair unseen areas before delivery.")


def _export_plan(box, name, source, video, result):
    """Read-only export inputs and visible interval when lineage and output are locally verified."""
    if video not in jobs.made_files(name, result) or "export_video" not in box.names:
        return None, None
    interval = _export_interval(box, source)
    if not interval:
        return None, None
    first, end = interval
    inputs = dict(edited=source, layer_video=video, start=first, frames=end - first)
    return inputs, interval


_PRIORITY_KEYS = (
    "source", "take", "video", "draft", "first",
    "finish_args", "export_call", "manual_export_call",
    "draft_call", "draft_tip", "next_step", "repair_call",
)


def _compact_order(result):
    """Keep action/delivery handles ahead of bulky traces (e.g. calls) under old-message compaction."""
    if not isinstance(result, dict):
        return result
    head = {k: result[k] for k in _PRIORITY_KEYS if k in result}
    mid = {k: v for k, v in result.items() if k not in head and k != "calls"}
    tail = {"calls": result["calls"]} if "calls" in result else {}
    return {**head, **mid, **tail}


def _manual_export(box, name, source, video, result):
    """Offer an explicit manual export_video action without registering automatic finish eligibility."""
    inputs, interval = _export_plan(box, name, source, video, result)
    if not inputs:
        return _compact_order(result)
    tip = result.get("next_step") or ""
    if "manual_export_call" not in tip:
        result = dict(result, next_step=f"{tip} For this draft, use its manual_export_call after inspection.".strip())
    return _compact_order(dict(result, manual_export_call=_call(box, "export_video", inputs),
                               export_source=source, export_interval=interval))


def offer_export(box, name, args, result):
    """Keep timing, sound and unresolved placeholders bound to the actual layer lineage."""
    if (name not in jobs.OUTPUTS or result.get("error") or result.get("dry_run")
            or args.get("dry_run") or not getattr(box.session.a, "finish_edit", False)):
        return result
    video = result.get(jobs.OUTPUTS[name])
    source = jobs.layer_source(name, args)
    if not source or not video:
        return result
    if name == "composite":
        result = _inspect_stack(box, args, result)
    if name == "restyle_by_draft":
        # Only the selected composite belongs to this export, even after multiple seeds.
        for step in result.get("calls", []):
            if step.get("tool") == "composite" and step.get("video") == video:
                stack = _inspect_stack(box, step["arguments"], step)
                keys = ("stack_tip", "inspect_call", "overlap", "overlap_min", "overlap_min_frame")
                result = dict(result, **{k: stack[k] for k in keys if k in stack})
                break
    if name == "layer_remove" and (_has_patch(result) or result.get("unknown_region")):
        box.unfinished_layers.add(_layer_key(source, video))
        return _manual_export(box, name, source, video, _repair(box, args, result))
    parents = {"layer_retouch": ("draft",), "composite": ("edited", "base_video")}.get(name, ())
    if any(_layer_key(source, args.get(key)) in box.unfinished_layers for key in parents):
        box.unfinished_layers.add(_layer_key(source, video))
        out = dict(result, next_step="Inspect all unseen areas inherited from the removal. "
                   "A local patch may leave placeholders.")
        return _manual_export(box, name, source, video, out)
    box.unfinished_layers.discard(_layer_key(source, video))
    if video not in jobs.made_files(name, result):
        return result
    if name in ("layer_remove", "remove_by_layers", "layer_retouch") and "composite" in box.names:
        masks = args.get("masks") if name == "layer_retouch" else result.get("masks")
        if masks:
            result = _stack(box, result, source, video, masks, required=False)
    inputs, interval = _export_plan(box, name, source, video, result)
    if not inputs:
        return _compact_order(result)
    export_call = _call(box, "export_video", inputs)
    box.layer_exports[os.path.realpath(video)] = export_call["reuse"]
    return _compact_order(dict(result, export_call=export_call, export_source=source,
                               export_interval=interval, finish_args={"final_run": video}))


def after_draft(result):
    """Advise from reported visibility and actual per-shot modes. Never spend NFE here."""
    plate = _has_patch(result)
    moving = bool(result.get("unknown_region"))
    modes = result.get("camera")
    modes = modes if isinstance(modes, list) else [modes]
    tips = []
    if moving:
        tips.append("unknown_background")
    if plate:
        tips.append("complete_plate")
    if any(m in ("keys", "track", "flow") for m in modes):
        tips.append("choose_camera")
    if plate or moving or result.get("warnings") or result.get("unknown_share"):
        options = ["remove_by_layers", "repair", "composite"]
        if plate:
            options.append("plate_complete")
        if not plate and not moving:
            tips.append("donor_retouch")
        return tips, options
    return tips, ["layer_retouch", "export_video"]


def offer_tint(box, args, result):
    """Bind only a session's measured paint on a generated trajectory."""
    if args.get("dry_run") or result.get("error") or not result.get("draft"):
        return result
    if not result.get("painted_region"):
        return dict(result, warning="No usable painted cells. Check the track, hue and guards.")
    source = args["source"]
    if _import_record(source) or not client.steps_of(source):
        return result
    canvas = tools._canvas(source)
    if result["frames"] != canvas[2]:
        return dict(result, warning="Draft and source frame counts differ. Inspect the draft.")
    mask = result["painted_region"]
    path = Path(mask["latent_file"])
    if path.parent != Path(client.OUT, "guides") or path.is_symlink() or not path.is_file():
        raise ToolError("Missing painted region. Run draft_tint again on this take.")
    value = dict(source=source, mask=mask, canvas=canvas, draft=result["draft"],
                 input_sha256=digest(result["draft"]))
    key = box.handles.save("draft_tint", "paint", value)
    if args.get("source_rgb") is not None and not args.get("match_value"):
        result = dict(result, colour_tip="The old brightness still affects this hue. For a new brightness "
                      "sample source_rgb on a midtone and try match_value=true in draft_tint.")
    return dict(result, paint_ref=key, next_step=(
        "Inspect the draft, transfer.share and transfer.overlay at crossings. Only selected cells transfer. "
        "Preview tint_reference with this paint_ref and exact before/phrase or a complete prompt. "
        "Its run_call registers the donor and renders one branch."))
