# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Recipe workflows that make several calls through the session: tracking and grounding adapters, measured moves,
colour layouts, staggered edits, the tint reference and the evidence checks. Recipes stay declarative and only bind
arguments (freedirector/video_agent/recipes). Every call still goes through the Toolbox and the harness trace."""
from freedirector.harness import ToolError, client
from freedirector.video_agent.workflow import evidence
from freedirector.video_agent.session import survey
from freedirector.video_agent.recipes import bind, layout, locate, staggered, takes


COLOUR_LAYOUT = "colour_layout"
STAGGERED_EDITS = "staggered_edits"
WORKFLOWS = locate.KEYS | evidence.PAIRS | {
    "check_progress", "check_position", "check_preservation", "motion_check", "tint_reference",
    COLOUR_LAYOUT, STAGGERED_EDITS, "lift_contact", "traveling_effect",
}


def _show(box, paths):
    """Use the normal viewer and its file restrictions. Images are optional evidence."""
    if "view_image" not in (getattr(box.session, "allowed", None) or ()):
        return 0
    return sum(bool(box.session.run_tool("view_image", {"path": p}).get("shown"))
               for p in dict.fromkeys(paths) if p)


def show_plan(box, result, full):
    """Offer evidence of resolved writes. Suppress duplicate image uploads for identical support."""
    preview = result.get("write_preview") or {}
    path = preview.get("sheet")
    if not path:
        return result
    shown = False
    if full or path not in box.shown_plans:
        shown = bool(_show(box, [path]))
        if shown:
            box.shown_plans.add(path)
    note = "Planned cells only. Check attachment, foreground and coverage in motion."
    if result.get("render_regions"):
        note += (" Check peak_frame_share per region. Text alone cannot specify displacement. "
                 "For measured motion reuse a move_tracked preview in staggered_edits.")
    return dict(result, write_preview=dict(preview, attached=shown, note=note))


def subject(box, result, full, video):
    """Show the detector's existing sheet. Preserve every measured candidate for later inspection."""
    samples = result.get("samples")
    if not samples:
        return result
    attached = _show(box, [result.get("frames")])
    counts = [s["count"] for s in samples]
    notes = ["Boxes are [left,top,right,bottom,score]. Check the intended part in context."]
    if max(counts) > 1:
        notes.append("Multiple candidates. Rank and x follow confidence, not identity. "
                     "Select visually and use near=[x,y,seconds] to track one instance.")
    if min(counts) == 0:
        notes.append("Missing detections do not establish absence. Inspect those times.")
    shown = dict(result, attached=attached, selection=" ".join(notes))
    key = None
    if (isinstance(video, str) and client.ID.fullmatch(video) and not video.endswith(".mp4")
            and result.get("video") == client.video(video) and max(counts)):
        key = box.handles.save("detect", "detail", result)
        shown.update(box_ref=dict(ref=key), box_tip="In a film recipe pass box_ref as box at an exact sampled "
                     "first or anchor frame on this job. For multiple boxes add rank starting at 1. "
                     "Use a numeric box to adjust the extent.")
    if full or len(samples) <= 6:
        return shown
    # Match the six evenly spaced samples in detect. Also retain an example of each extreme count.
    indices = {round(i * (len(samples) - 1) / 5) for i in range(6)}
    indices.update((counts.index(min(counts)), counts.index(max(counts))))
    if len(indices) == len(samples):
        return shown
    key = key or box.handles.save("detect", "detail", result)
    return dict(shown, samples=[samples[i] for i in sorted(indices)], sampled=len(samples),
                read_full_detection=dict(name="detect", reuse=key))


def _window(box, values, job):
    return bind.window(values, bind.span(box.folder, job).get("timeline", []))


def _ground(box, values, dry, full):
    ids = values.pop("shot_ids", None)
    if ids is not None:
        if not isinstance(ids, list) or not ids or {"shot", "shots", "first", "end"} & values.keys():
            raise ToolError("Give shot_ids alone for several views")
        table = bind.span(box.folder, values.get("video")).get("timeline", [])
        views = [survey.get(table, i) for i in ids]
        values["shots"] = [[v["first"]/24, v["end"]/24] for v in views]
    elif "shots" not in values:
        first, end = _window(box, values, values.get("video"))
        values["shots"] = [[first/24, end/24]]
    if values.get("judge", "agent") != "agent":
        raise ToolError("Use ground directly for a separate model judge")
    result = box.bound("ground", dict(values, judge="agent"), dry, full)
    if dry or "error" in result:
        return result
    paths = []
    for row in result.get("shots", []):
        paths.extend(row.get("sheets", []))
        for member in row.get("members", []):
            paths.append(member.get("image"))
            paths.extend(c.get("image") for c in member.get("confirm", []))
    return dict(result, attached=_show(box, paths))


def _mask(box, key, values, dry, full):
    one_instance = False
    if key == "motion_envelope":
        args, metadata = locate.envelope(box.handles, values)
        kind = "envelope"
    else:
        source = values.pop("source", None)
        if "mask" in values:
            nested = values.pop("mask")
            if not isinstance(nested, dict) or "query" not in nested:
                raise ToolError("For this recipe give source, query and shot or first/end directly in args. "
                                "Use make_mask without a recipe for a raw mask.")
            if any(k in values and values[k] != v for k, v in nested.items()):
                raise ToolError("Conflicting track inputs. Give query and timing once, directly in args.")
            values.update(nested)
        first, end = _window(box, values, source)
        if ("near" in values or "pick" in values) and values.get("fill") is True:
            values.pop("fill")
            one_instance = True
        args = dict(source=source, mask=locate.tracking(values, first, end))
        kind = "guard" if key == "foreground_guard" else "track"
    result = box.bound("make_mask", args, dry, full)
    if one_instance:
        result = dict(result, selection_note="Omitted fill because frame detections can switch instances.")
    if dry and kind == "envelope" and "error" not in result:
        return dict(result, note="Preview only. Run motion_envelope with dry_run=false to measure the "
                                 "envelope and get move_preview. This does not render an edit.")
    if dry or "error" in result or not result.get("file_spec"):
        return result
    result = dict(result, attached=_show(box, [result.get("overlay")]))
    coverage = result.get("coverage", {})
    if not coverage.get("max") or not coverage.get("grid"):
        return dict(result, note="No measured support. Inspect the selection before continuing.")
    if kind in ("guard", "track"):
        first, end = result.get("track_window", (first, end))
        if "near" in values and not first <= round(values["near"][2] * 24) < end:
            raise ToolError(f"Choose near inside the measured job frames [{first},{end}).")
        metadata = dict(first=first, end=end)
    data = dict(metadata, source=args["source"], mask=result["file_spec"], grid=coverage["grid"])
    track = result.pop("track", None)
    if kind == "track":
        result[kind] = track or box.handles.save_track(data, result)
    elif kind == "guard":
        result[kind] = box.handles.save_track(data, result, kind)
    else:
        result[kind] = box.handles.save("make_mask", kind, data)
    if kind in ("guard", "track"):
        result["mask_ref"] = dict(ref=result[kind])
    if kind == "envelope" and "move_tracked" in box.planner.cards:
        result["move_preview"] = dict(recipe="move_tracked", dry_run=True,
                                      args=dict(source=args["source"], envelope=result[kind]))
    if not full:
        result.pop("spec", None)
        result["coverage"] = {k: v for k, v in coverage.items() if k != "per_frame"}
    return result


def tint_reference(box, values, dry, full):
    """Register an approved colour draft as a donor on the original noise, then denoise once."""
    from freedirector.film.guides import _groups
    from freedirector.harness.tools import _canvas
    params = dict(values)
    name = bind.branch_name(params)
    saved = box.handles.read(params.pop("paint_ref", None))
    if saved["tool"] != "draft_tint" or saved["kind"] != "paint":
        raise ToolError("Use paint_ref from a live draft_tint on the generated take.")
    guide = saved["value"]
    source = guide["source"]
    if params.pop("source", source) != source or list(_canvas(source)) != guide["canvas"]:
        raise ToolError("The draft must match the same source job and grid.")
    start = params.pop("start", 7)
    if type(start) is not int or not 1 <= start < 8 or start not in (client.steps_of(source) or ()):
        raise ToolError("Use a saved source step between 1 and 7. Start late to retain motion.")
    prompt = params.pop("prompt", None)
    if prompt is None:
        prompt = takes.replace_words(source, params.pop("before", None), params.pop("phrase", None),
                                     params.pop("replace_all", False))
    if params:
        raise ToolError("Unexpected tint_reference arguments: " + ", ".join(sorted(params)) +
                        ". Choose either prompt or before/phrase with optional replace_all.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ToolError("Give paint_ref, optional start and either prompt or before/phrase with optional replace_all.")
    dry = dry or box.session.a.dry_run_only
    # A rejected branch should not first enqueue a donor import. Actual calls still go through run_tool.
    if box.session.allowed is not None and "branch" not in box.session.allowed:
        raise ToolError("branch is unavailable in this step.")
    refusal = box.session.harness_refusal("branch", dict(prompt=prompt), dry)
    if refusal:
        raise ToolError(refusal)
    w, h, n = guide["canvas"]
    count = len(_groups(n))
    inputs = dict(path=guide["draft"], input_sha256=guide["input_sha256"], prompt=prompt, width=w,
                  height=h, frames=n, noise_from=source)
    donor = box.bound("import_video", inputs, dry, True)
    if donor.get("error") or donor.get("would") == "conflict" or not donor.get("job"):
        return dict(donor, phase="import_video")
    if not dry and donor.get("status") not in ("done", "cached"):
        return dict(donor, phase="import_video", executed=False)
    op = dict(type="reference", donor=donor["job"], mask=guide["mask"], src_frame=0, dst_frame=0, count=count)
    branch = dict(source=source, start=start, mask=dict(guide["mask"], feather=0), prompt=prompt,
                  state_ops=[op], keep_audio=True, start_reason="Change colour on the original motion and noise.",
                  **name)
    result = box.bound("branch", branch, dry, full)
    if dry:
        result.pop("prepared", None)  # The branch depends on the live import.
        if "preview_note" in result:
            result["preview_note"] = "No edit ran. Use run_call before inspecting the planned output."
        result["run_call"] = dict(recipe="tint_reference", args=values, dry_run=False)
        result["reference_would"] = donor.get("would", "submit")
        if result["reference_would"] != "cached":
            result["next_step"] = ("Both jobs are previews. The donor has no record yet. "
                                   "Use run_call to register the draft and render the branch.")
    return dict(result, reference_job=donor["job"], parent=source, step=start, phase="branch")


def run(box, card, values, dry, full):
    key = card.key
    if key == STAGGERED_EDITS:
        return box.bound(card.tool, staggered.prepare(box, values), dry, full)
    if key in (COLOUR_LAYOUT, "traveling_effect"):
        prepare = layout.prepare if key == COLOUR_LAYOUT else layout.effect
        args, scope = prepare(box.folder, values)
        return dict(box.bound(card.tool, args, dry, full), layout=scope)
    if key == "tint_reference":
        return tint_reference(box, values, dry, full)
    if key == "check_progress":
        if not values.get("source") or set(values)-{"source", "plan"}:
            raise ToolError("Give source=current job and optionally plan=the original preview ID")
        return evidence.check_progress(box, **values, dry_run=dry)
    if key in evidence.PAIRS:
        return evidence.inspect(box, key, values, dry)
    if key == "check_position":
        ref = values.pop("ref", None)
        first, end = _window(box, values, values.get("video"))
        if not ref or not values.get("video") or not values.get("query") or "time" in values:
            raise ToolError("Give video, ref and query for the same interval")
        samples = []
        for video in (ref, values["video"]):
            args = dict(values, video=video, time=[first/24, (end-1)/24])
            result = box.bound(card.tool, args, dry, full)
            if result.get("error"):
                return result
            samples.append(result)
        if dry:
            return dict(dry_run=True, calls=samples)
        report = evidence.positions(*samples)
        return dict(report, observations=samples) if full else report
    if key == "motion_check":
        first, end = _window(box, values, values.get("edited"))
        result = box.bound(card.tool, evidence.probes(values, first, end), dry, full)
        if not full and isinstance(result.get("pairs"), list):
            result = dict(result, pairs=len(result["pairs"]))
        return result
    if key == "check_preservation":
        first, end = _window(box, values, values.get("edited"))
        return box.bound(card.tool, dict(values, first=first, end=end), dry, full)
    if key in locate.GROUND:
        return _ground(box, values, dry, full)
    if key in ("move_tracked", "lift_contact"):
        prepare = locate.move if key == "move_tracked" else locate.lift
        args = prepare(box.handles, values)
        if not {"prompt", "prompt_file"} & args.keys():
            target = bind.span(box.folder, args["source"]).get("target")
            if target:
                args["prompt"] = target
        return box.bound(card.tool, args, dry, full)
    if key in locate.TRACK or key == "motion_envelope":
        return _mask(box, key, values, dry, full)
    raise ToolError("No shortcut for this card")
