# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Small video-session conveniences over the existing film operators."""
import json
from pathlib import Path

from freedirector.film import phrase_problem, unique_phrase
from freedirector.harness import ToolError, client
from freedirector.harness.rendering.cinema import check_compose_variant


def working_canvas_frames(folder, source):
    """Return the authoritative working canvas length from the actual job record (including
    inherited source records) or an existing import span's arguments.frames, or None when
    unavailable. A story's selected range is not the canvas."""
    from freedirector.harness import tools
    return tools.working_frames(source, folder)


GUIDE_TIP = ("For a donor put guides=[{job,box,weight}] inside the intended region. "
             "Use its box for the destination and each guide's box for the donor crop. "
             "For a moving reference give window=[first,end] on the donor job clock. "
             "In raw edit_region set that region's kind to guide.")


def compose(values):
    """Expand shorthand once. The film compiler still owns masks, overlaps, held state and checks."""
    if {"references", "reference", "guides"} & values.keys():
        raise ToolError(GUIDE_TIP)
    misplaced = {"phrase", "box", "follow", "anchors"}.intersection(values)
    if misplaced:
        raise ToolError("Put box, tracking and phrase inside each region.")
    regions = values.get("regions")
    if not isinstance(regions, list) or not regions or not all(isinstance(r, dict) for r in regions):
        raise ToolError("Give measured regions, a box, or explicit writes in open_span")
    prompt = values["prompt"]
    parts, problems = [], []
    for index, raw in enumerate(regions, 1):
        part = {"name": f"part{index}", "kind": "guide" if "guides" in raw else "redraw", **raw}
        if {"reference", "references"} & raw.keys() or ("guides" in raw and part["kind"] != "guide"):
            raise ToolError(GUIDE_TIP)
        if "phrase" in part:
            text = part.pop("phrase")
            if not isinstance(text, str) or not text.strip() or "biases" in part:
                raise ToolError("Give one nonempty phrase or explicit biases")
            if not unique_phrase(prompt, text):
                problems.append(phrase_problem(prompt, text, part["name"]))
            part["biases"] = [dict(phrase=text)]
        protect(part)
        parts.append(part)
    if problems:
        raise ToolError(" ".join(problems))
    values["regions"] = parts


def protect(part):
    if isinstance(part.get("protect"), list):
        part["protect"] = dict(box=part["protect"])


def continuation(job, result):
    """Expose the repair's recorded branch points without loading its tensors."""
    if not isinstance(job, str) or not client.ID.fullmatch(job):
        return result
    try:
        steps = client.steps_of(job)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, ToolError):
        return result
    if steps is None or steps == list(range(8)):
        return result
    note = ("Use a listed step for branch start or compose entry on this job. "
            if steps else "This job has no stored branch entries. ")
    return dict(result, branch_steps=steps, continuation=note + (
        "For another start use repair with a mask and time in job seconds to limit it to a shot."))


def shot_support(job, plan, can_review):
    """Compare requested shots to saved masks on this lineage only. No detector or live mask replay."""
    from freedirector.harness.verification import containment

    requested = plan["requested_shots"]
    try:
        root, chain = containment.chain(job)
        from freedirector.inference import sampler, support
        from freedirector.codecs import viz

        canvas = sampler.canvas(*chain[0]["canvas"])
        n = chain[0]["canvas"][2]
        parent, active = root, set()
        for record in chain:
            spec = record["job"]
            if spec["source"] != parent:
                raise ValueError("separate plate support")
            cells = support.read(client.job_dir(spec["id"]), record, canvas)
            active.update(cells[-1].flatten(1).any(1).nonzero().flatten().tolist())
            parent = spec["id"]
        frames = viz.latent_frames(n, canvas.latent_frames)
        touched = {i for group in active for i in frames[group]}
        missing = [s["shot"] for s in plan["timeline"] if s["shot"] in requested
                   and touched.isdisjoint(range(s["first"], s["end"]))]
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ToolError):
        return dict(requested=requested, note="Shot support unavailable. Compare each requested shot visually.")
    report = dict(requested=requested, no_support=missing,
                  note="Final latent masks across this chain. Check visible changes and timing separately.")
    if can_review:
        report["review_call"] = dict(recipe="check_story", args=dict(video=job, ref=root, shot_ids=requested))
    return report


def comparisons(args, result):
    """Request small, aligned before/after sheets, including a flagged frame if available."""
    settings = result.get("settings") or {}
    flags = [(span[0], issue.get("scope") == "motion_pairs" or issue.get("kind") == "drift")
             for issue in result.get("issues") or [] if isinstance(issue, dict)
             for span in issue.get("frames") or [] if isinstance(span, list) and span]
    for part in args.get("regions") or [args]:
        first = part.get("first", args["first"])
        end = part.get("end", args.get("end") or settings.get("end") or result.get("frames"))
        if not isinstance(end, int) or end <= first:
            continue
        frames = {first, (first + end - 1) // 2, end - 1}
        for signal in result.get("temporal_support") or ():
            if (signal["region"] == part.get("name") and signal["changed_frames"]
                    and first <= signal["peak_frame"] < end):
                frames.add(signal["peak_frame"])
                break
        for edge in result.get("transitions", ()):
            if edge.get("region") == part.get("name") and all(first <= f < end for f in edge["frames"]):
                frames.update(edge["frames"])
                break
        for frame, pair in flags:
            if not isinstance(frame, int) or not first <= frame < end:
                continue
            extra = {frame - 1, frame} if pair and frame > first else {frame}
            if extra - frames:
                frames.update(extra)
                break
        sample = dict(video=result["job"], ref=args["source"], times=[f / 24 for f in sorted(frames)], scale=.4)
        boxes = [part["box"]] if part.get("box") else []
        boxes.extend(a["box"] for a in part.get("anchors", []))
        boxes.extend(part.get("boxes", []))
        if boxes and (not part.get("follow") or len(boxes) > 1):
            left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
            right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
            x, y = max(.05, (right-left)*.2), max(.05, (bottom-top)*.2)
            sample.update(crop=[max(0, left-x), max(0, top-y), min(1, right+x), min(1, bottom+y)],
                          scale=min(1., .4 / max(.1, right-left+2*x)))
        yield part.get("name", "edit"), sample


def guidance(args, result, history):
    """Show recurring symptoms across passes. No decision, extra render or hard retry limit."""
    kinds = {i["kind"] for i in result.get("issues") or [] if isinstance(i, dict) and "kind" in i}
    span = (args["source"], args["first"], args.get("end"))
    previous = history.get(args["source"], set()) | history.get(span, set())
    history[span] = kinds
    history[result["job"]] = kinds
    if (kinds == {"unverified"} and all(i.get("scope") == "motion_pairs" for i in result["issues"])):
        return ("Motion evidence is incomplete. Inspect the flagged pairs. Do not resubmit the same check "
                "or rerender just to increase the number of optical flow probes.")
    if result.get("missing") or kinds & {"held", "unverified", "cut"}:
        return "Inspect the reported integrity problem before using this result as a parent."
    if kinds & previous:
        return "Recurring flags: " + ", ".join(sorted(kinds & previous)) + (
            ". Compare visually. If the defect persists, change the method or keep the better parent.")
    if kinds:
        return "Check the flags against the images. Retry only for a visible defect with a specific correction."
    return "Check the requested change visually. Keep useful work and continue with any unfinished changes."


def check_recipe(name, args):
    """Check resolved edit options before dispatching a recipe to the harness."""
    from freedirector.harness.rendering import cinema

    check = cinema.check_action if name == "place_reference" else cinema.check_patch
    check(**args)


def film_inputs(args):
    """Ignore an exact duplicate of the initial measurement. Keep conflicting claims visible."""
    if args.get("mode") == "compose":
        if {"references", "reference", "guides"} & args.keys():
            raise ToolError(GUIDE_TIP)
        check_compose_variant(args.get("entry"), args.get("variant", "normal"))

    def normalize(part):
        anchors = part.get("anchors")
        if (isinstance(anchors, list) and len(anchors) > 1 and "box" in part
                and anchors[0] == {"frame": part.get("first", args.get("first")), "box": part["box"]}):
            return dict(part, anchors=anchors[1:])
        return part

    args = normalize(args)
    regions = args.get("regions")
    if isinstance(regions, list) and all(isinstance(r, dict) for r in regions):
        args = dict(args, regions=[normalize(r) for r in regions])
    return args


def mask_help(args, result):
    """Give the next observation for a film mask error, without starting a detector in a preview."""
    from freedirector.harness.tools import _uses

    if not args.get("source") or ("make_mask" not in str(result.get("error", ""))
                                  and result.get("resolved") is not False):
        return result
    parts = [("", args)]
    if isinstance(args.get("regions"), list):
        parts += [(f"regions[{i}].", r) for i, r in enumerate(args["regions"]) if isinstance(r, dict)]
    calls = {}
    for prefix, part in parts:
        for field in ("protect", "region", "attenuate", "hidden", "core", "priority", "redraw"):
            mask = part.get(field)
            if isinstance(mask, dict) and _uses(mask, "detector"):
                calls[prefix + field] = dict(name="make_mask", args=dict(source=args["source"], mask=mask))
    if not calls:
        return result
    return dict(result, mask_calls=calls, mask_help=(
        "Use tool_call for these observations. Replace each listed field with the returned file_spec "
        "at feather=0 before the film preview. Detection can use GPU. A dry run does not create a mask."))
