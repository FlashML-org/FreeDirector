# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Optional recipe shorthand. Produce ordinary harness arguments, never execute an edit."""
import json

from freedirector.film import phrase_problem, unique_phrase
from freedirector.harness import ToolError
from freedirector.harness.rendering import cinema
from freedirector.harness import client, registry
from freedirector.video_agent.workflow import passes
from freedirector.video_agent.session import survey
from freedirector.video_agent.session.handles import Handles
from . import takes


SHOT_TOOLS = {"layer_remove", "cast", "draft_tint", "restyle_by_repair", "restyle_by_draft", "remove_by_layers"}


def only(values, keys):
    extra = set(values) - set(keys)
    if extra:
        raise ToolError("Unexpected recipe arguments: " + ", ".join(sorted(extra)))


def branch_name(args):
    """Pass a supplied id only to the final render, even in recipes with a donor import."""
    if "id" not in args:
        return {}
    value = args.pop("id")
    if not isinstance(value, str) or not client.ID.fullmatch(value):
        raise ToolError("Use a branch id starting with a letter or digit, then letters, digits, _ . - "
                        "(at most 128 characters). Omit id for a name derived from the edit.")
    return dict(id=value)


def span(folder, source):
    if not isinstance(source, str) or not client.ID.fullmatch(source):
        raise ToolError("Give the job ID from import or the accepted parent. @source selects the input file.")
    path = folder / "spans" / f"{source}.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def interval(values, timeline):
    """A job shot is always numbered in the imported plan, even after a trimmed opening."""
    if "shot" not in values:
        return
    row = survey.get(timeline, values.pop("shot"))
    first, end = values.setdefault("first", row["first"]), values.setdefault("end", row["end"])
    if type(first) is not int or type(end) is not int or not row["first"] <= first < end <= row["end"]:
        raise ToolError("Keep first/end in the named job shot. Omit shot for a custom span.")
    return row


def window(values, timeline, *, optional=False):
    """Consume a shot or a pair of bounds. All internal intervals are half-open job frames."""
    interval(values, timeline)
    if optional and not {"first", "end"} & values.keys():
        return None, None
    first, end = values.pop("first", None), values.pop("end", None)
    if type(first) is not int or type(end) is not int or not 0 <= first < end:
        raise ToolError("Give a saved job shot or increasing first/end in job frames, end exclusive")
    return first, end


def whole_groups(source, n, first, end):
    """Admit only complete groups, with invisible tail padding when warranted by the import."""
    from freedirector.film.actions import _working_end
    from freedirector.film.guides import _groups

    if type(first) is not int or type(end) is not int or not 0 <= first < end <= n:
        raise ToolError("Give shot or first/end in job frames inside the parent")
    groups = _groups(n)
    stop = _working_end(source, groups, end)
    used = [g for g in groups if first <= g[0] and g[-1] < stop]
    if not used:
        raise ToolError("The interval contains no complete latent group. Inspect the shot boundaries.")
    return used[0][0], used[-1][-1] + 1


def _job(value, field):
    if not isinstance(value, str) or not client.ID.fullmatch(value):
        raise ToolError(f"Give {field} as a finished job ID on its own clock.")
    return value


def _donors(part, field, folder, handles):
    """A reference uses its own job clock, even when the destination has a saved shot."""
    if field not in part:
        return
    guides = part[field]
    if not isinstance(guides, list) or not guides or not all(isinstance(g, dict) for g in guides):
        raise ToolError(f"Give {field} as a nonempty list of donor crops with job and optional box.")
    part[field] = [dict(g) for g in guides]
    for i, guide in enumerate(part[field]):
        label = f"{field}[{i}]"
        job = _job(guide.get("job"), label + ".job")
        if len({"shot", "window", "frames"} & guide.keys()) > 1:
            raise ToolError(f"Choose one donor shot, window or explicit frames in {label}.")
        if "shot" in guide:
            row = survey.get(span(folder, job).get("timeline", []), guide.pop("shot"))
            guide["window"] = [row["first"], row["end"]]
        pair = guide.get("window")
        if "window" in guide and (registry.validate(pair, cinema.GUIDE["properties"]["window"])
                                  or pair[0] >= pair[1]):
            raise ToolError(f"Use {label}.window=[first,end] in donor job frames, end exclusive.")
        if "base" in guide:
            _job(guide["base"], label + ".base")
        frames = guide.get("window", guide.get("frames"))
        frame = frames[0] if isinstance(frames, list) and frames else None
        part[field][i] = handles._box(guide, job, frame)


def _measured(part, args, handles):
    """A track bounds a write. A foreground guard never chooses when to edit."""
    from . import locate

    for key, field in (("track", "region"), ("guard", "protect")):
        if key not in part:
            continue
        if field in part:
            raise ToolError(f"Choose {key} or explicit {field} for the same region.")
        value = locate._read(handles, part.pop(key), key)
        if value["source"] != args["source"]:
            raise ToolError(f"The {key} belongs to {value['source']}. Measure it on this source ({args['source']}).")
        lo, hi = value["first"], value["end"]
        if key == "track":
            for k, bound in (("first", lo), ("end", hi)):
                if k not in args:
                    part.setdefault(k, bound)
        first, end = (part.get(k, args.get(k)) for k in ("first", "end"))
        if type(first) is not int or type(end) is not int or not lo <= first < end <= hi:
            raise ToolError(f"Keep first/end within the {key} on {args['source']} [{lo},{hi}) "
                            f"or measure a {key} covering the entire edit.")
        mask = value["mask"]
        if mask.get("feather", 0):
            raise ToolError(f"Film {key} needs feather=0. Give the measured file_spec with feather=0 as {field}.")
        part[field] = mask


def _compose(args, timeline, folder, handles, row):
    regions = args.pop("regions", None)
    if {"box", "boxes", "region", "track"} & args.keys():
        if regions is not None:
            raise ToolError("Give one destination or a regions list.")
        fields = (cinema.PART["properties"].keys() | {"phrase", "track"}) - {"first", "end", "protect"}
        regions = [{k: args.pop(k) for k in list(args) if k in fields}]
    if regions is None and row is not None:
        if "write" not in row:
            raise ToolError("No planned write for that shot. Supply a box, region or track.")
        regions = [row["write"]]
    if regions is None:
        regions = [dict(s["write"], shot=s["shot"]) for s in timeline if s.get("write")]
    args["regions"] = regions
    passes.compose(args)
    parts = args["regions"]
    for raw, part in zip(regions, parts):
        if "offsets" in raw and "kind" not in raw and "guides" not in raw:
            part["kind"] = "warp"
        _donors(part, "guides", folder, handles)
        interval(part, timeline)
        _measured(part, args, handles)
    for field, select in (("first", min), ("end", max)):
        if field not in args and all(type(r.get(field)) is int for r in parts):
            args[field] = select(r[field] for r in parts)
    # A partial latent group can straddle two distinct shot writes. Keep it with the parent.
    args.setdefault("boundary", "parent")


def _place(args, folder):
    from freedirector.layers import cutouts

    if not all(args.get(k) for k in ("source", "plate", "masks")):
        raise ToolError("Use source, plate and the full layer_remove masks, with path or scale")
    source, plate = args.pop("source"), args.pop("plate")
    timeline = span(folder, source).get("timeline", [])
    interval(args, timeline)
    if timeline and not ({"first", "end"} & args.keys()):
        if len(timeline) != 1:
            raise ToolError("Choose one job shot for placement or give first/end inside it")
        args.update(first=timeline[0]["first"], end=timeline[0]["end"])
    place = {k: args.pop(k) for k in ("path", "scale", "pivot", "smooth", "mirror", "first", "end") if k in args}
    if set(args) - {"masks", "keep", "keep_source", "base_video", "out"}:
        raise ToolError("Give placement settings directly. Optional layer inputs are keep, keep_source, base_video and out.")
    try:
        cutouts.validate(place)
    except ValueError as e:
        raise ToolError(str(e)) from e
    if timeline and not any(s["first"] <= place["first"] < place["end"] <= s["end"] for s in timeline):
        raise ToolError("Keep placement inside a single job shot")
    return dict(original=source, edited=plate, place=place, **args)


def _difference(part):
    guides = part.get("guides")
    return guides and all(g.get("base") for g in guides)


def _film(card, args, supplied, folder):
    plan = span(folder, args.get("source"))
    timeline = plan.get("timeline", [])
    prompt = args.setdefault("prompt", plan.get("target"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ToolError("Give a nonempty prompt for a source without a saved target.")
    if args["mode"] != card.defaults["mode"]:
        raise ToolError("Use the raw tool to change a recipe's mode")
    row = interval(args, timeline)
    passes.protect(args)
    handles = Handles(folder)
    if args["mode"] == "compose":
        _compose(args, timeline, folder, handles, row)
        # The compiler selects the entry for retry variants and difference-only guides.
        if "entry" not in supplied and (supplied.get("variant", "normal") != "normal"
                                        or all(_difference(p) for p in args["regions"])):
            args.pop("entry", None)
    if card.key == "mouth_reaction" and "warp" not in supplied:
        # A measured donor can supply part of the signal. Otherwise bend only the source.
        mix = .55 if any(k in args for k in ("reference", "reference_frame", "reference_box")) else 0.
        args["warp"] = dict(args["warp"], mix=mix)
    if card.key == "reference_identity" and not args.get("attenuate"):
        raise ToolError("Give attenuate as a mask for the speaking area or use raw transfer without it.")
    if card.tool == "place_reference" and {"track", "region"} & args.keys():
        raise ToolError("Use an initial box for place_reference. A track supplies a region for edit_region.")
    _measured(args, args, handles)
    window(dict(args), timeline)
    if card.tool == "place_reference":
        job = _job(args.get("reference", args["source"]), "reference")
        if "reference_box" in args:
            frame = args.get("reference_frame", args["first"] if args["mode"] == "carry" else None)
            args["reference_box"] = handles._box(dict(box=args["reference_box"]), job, frame)["box"]
    elif args["mode"] != "compose":
        if not args.get("box") and "follow" not in supplied:
            args.pop("follow", None)
        _donors(args, "references", folder, handles)
        phrase = args.get("phrase")
        if isinstance(phrase, str) and not unique_phrase(prompt, phrase):
            raise ToolError(phrase_problem(prompt, phrase, args["mode"]))
    if timeline:
        args.setdefault("cuts", [s["first"] for s in timeline[1:]])


def _pixel_finish(args, folder):
    if {"track", "edit_track", "guard"} & args.keys():
        raise ToolError("Put measured handles in tracks={take: original track, take_edit: edited track, "
                        "keep: [foreground guards]}. Top-level take, take_edit and keep are text queries.")
    if "tracks" in args:
        only(args, ("original", "edited", "tracks", "base_video", "grow", "out", "keep", "keep_source"))
        args.update(Handles(folder).pixel_tracks(args, require_handles=True))
        return
    if {"at", "leave"} & args.keys():
        if "subjects" in args or args.get("all") or not (args.get("take") or args.get("take_edit")):
            raise ToolError("Use at or leave with take or take_edit for one subject. "
                            "For several or custom selections, put them inside subjects=[{...}].")
        args["subjects"] = [{k: args.pop(k) for k in ("take", "take_edit", "at", "cast", "leave") if k in args}]
    subjects = registry.decode_containers(
        args.get("subjects"), registry.TOOLS["composite"].parameters["properties"]["subjects"]
    )
    saved_cast = isinstance(subjects, list) and any(isinstance(s, dict) and s.get("cast") for s in subjects)
    if {"shot", "first", "end"} & args.keys() and (args.get("masks") or args.get("cast") or saved_cast):
        raise ToolError("Saved masks and cast already have timing. Set the interval when measuring them. "
                        "Use shot or first/end with fresh take or take_edit queries.")


def expand(card, supplied, folder):
    """Expand defaults and timelines. The session resolves handles and checks the resulting call."""
    args = {**card.defaults, **supplied}
    if card.tool == "relight":
        if args["mode"] != card.defaults["mode"]:
            raise ToolError("Choose the lighting recipe for the requested mode.")
        if {"before", "phrase"} & args.keys():
            if "prompt" in args or args["mode"] == "fade":
                raise ToolError("Use before and phrase only in place of a target lighting prompt.")
            source = _job(args.get("source"), "source")
            args["prompt"] = takes.replace_words(source, args.pop("before", None), args.pop("phrase", None), False)
    if card.tool == "composite" and args.get("base_video") and args.get("keep"):
        args.setdefault("keep_source", "base_video")
    if card.key == "pixel_finish":
        _pixel_finish(args, folder)
    if card.key == "place_subject":
        args = _place(args, folder)
    elif card.key == "delivery" and not {"start", "frames"} & args.keys():
        plan = span(folder, args.get("edited"))
        if "first" in plan and "end" in plan:
            args.update(start=plan["first"], frames=plan["end"]-plan["first"])
    elif card.key == "latent_appearance":
        args = takes.appearance(args)
    elif card.key == "latent_remove":
        if not args.get("mask") or "state_ops" in args or "edits" in args:
            raise ToolError("Supply a subject mask for latent_remove. Use branch for custom operations.")
        args["state_ops"] = [dict(type="remove", mask=args["mask"], fill=args.pop("fill", "auto"))]
    elif card.key == "shot_subject":
        if "shot" not in args or "time" in args:
            raise ToolError("Supply video=job or @source, shot and query for a measured subject position")
        if args.get("video") == "@source":
            path = folder / "source.json"
            shots = json.loads(path.read_text()).get("survey", []) if path.is_file() else []
        else:
            shots = span(folder, args.get("video")).get("timeline", [])
        interval(args, shots)
        args["time"] = [args.pop("first")/24, (args.pop("end")-1)/24]
    elif card.tool in ("place_reference", "edit_region"):
        args = registry.decode_containers(args, registry.TOOLS[card.tool].parameters)
        _film(card, args, supplied, folder)
    elif (card.tool in SHOT_TOOLS or card.key == "pixel_finish") and {"shot", "first", "end"} & args.keys():
        if "shots" in args:
            raise ToolError("Use shot or job frames first/end or shots for explicit ranges in seconds")
        owner = "original" if card.key == "pixel_finish" else "source"
        timeline = span(folder, args.get(owner)).get("timeline", [])
        first, end = window(args, timeline)
        cuts = [s["first"] for s in timeline[1:] if first < s["first"] < end]
        boundaries = [first, *cuts, end]
        args["shots"] = [[lo/24, hi/24] for lo, hi in zip(boundaries, boundaries[1:])]
    return args
