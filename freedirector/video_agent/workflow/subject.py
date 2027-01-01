# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""edit_subject: one change to one thing in words, one take. Shared by the video agent and freedirector edit.

An appearance change or a removal runs the Python action in words (freedirector/edit/planning/actions.py, by imported.py with
freedirector/harness/targeting/subject.py's decisions), its harness calls made through this session. This module owns the operator's
lifecycle: what a take is made on (the original, an opened span or an accepted take), the caption, the settings a caller gives
(`how`, the same for a person and an agent), the finish onto the source's pixels, the delivery, and the evidence: a sheet of the take
below the source, what the look says and what to change for each defect (freedirector/harness/rendering/ladders.py FIXES)."""
import json
import os
from pathlib import Path
import re

from freedirector.harness import ToolError, client
from freedirector.harness.rendering import kinds, ladders
from freedirector.harness.composition import layertools
from freedirector.harness import registry
from freedirector.harness.targeting import rewording
from freedirector.harness import schema
from freedirector.harness.targeting import subject as shared
from freedirector.harness.tools import FPS
from freedirector.video_agent.workflow import layers
from freedirector.video_agent.session import takes


REQUIRES = {"import_video", "make_mask", "branch", "repair", "remove_by_layers", "remove_by_repair",
            "colour", "fuller_words", "restyle_by_draft", "restyle_by_repair", "composite", "finish_edit", "export_video",
            "ask", "ground", "scene", "reword_edit", "detect", "hole_phrases", "find_shots", "check_edit"}
CAPTION = ("These frames are in order from one video shot. Describe the shot in one paragraph as a prompt a video "
           "generator could render: each visible person, animal and object with its colour, material and place in "
           "the frame, what each does and how it moves, the setting and background, the camera's framing and "
           "movement, and the light. Use plain present-tense sentences, at most 90 words, no text overlays.")
APPEARANCE = shared.APPEARANCE
ACTIONS = {
    "recolor": "query, target color. Change the surface color while preserving shape and shading.",
    "restyle": "query, target appearance. The same object in another material, pattern or surface.",
    "replace": "query, target object. Another object in the old one's place and motion.",
    "remove": "Give query alone to erase. Omit target. Describe the exposed background in context if useful.",
    "move": "query, shift [dx,dy] in screen fractions. Move the cutout, optionally with scale.",
    "resize": "query, scale factor. Resize around the center.",
    "mirror": "query. Reflect the subject around the frame center and fill its old footprint.",
    "duplicate": "query, shift [dx,0]. Copy the subject horizontally.",
    "count": "query, target including a count. Redraw all matches together.",
    "add": "query naming the visible support, target describing the result with the new object.",
    "effect": "query, target with the local effect or light. Allow spill around the subject.",
    "expression": "query naming the feature, target expression. Preserve the surrounding face.",
    "pose": "query naming the moving part, target pose. Allow space for small gestures.",
    "repair": "query naming a visible defect or region, target describing the corrected detail.",
}
HINT = """
edit_subject runs one change through a shot, finishes it on the source, delivers it with the source's sound and returns a take (take1, take2, ...) with a comparison sheet: source above, take below at the same moments (close up and whole), then a grey row with a cyan contour around the tracked outline and red where pixels changed outside it (0% red outside does not rule out spill inside a wide outline).
`look` is a small local check (not visual approval); use the returned comparison sheet first, and call frames(video="take1", indices=[...]) only for missing evidence at different moments or crops. When verified, use `finish_args` if provided or finish(final_run="take1") for the chosen take without re-exporting.
Only if continuing on an accepted take, pass on="take1", with query naming what is visible in that parent and target naming the desired result; when switching how.route, omit earlier-route settings. Only if a render is good with bad surroundings, inspect files.job and isolate it with pixel_finish (original=files.source, edited=files.job).
"""
CHANGED_ROW = "outline & outside"
SPANS = """
This source has several shots or references. Open the interval first with open_span and give its source as `on`. edit_subject does not see reference images: describe the wanted look in target.
"""
LOOKS = ("route", "start", "seed", "seeds", "pull_strength", "rgb", "tries", "verify", "find")
SETTINGS = {**dict.fromkeys(APPEARANCE, LOOKS), "replace": (*LOOKS, "shape"), "recolor": (*LOOKS, "select"),
            "remove": ("route", "draw", "cast", "camera", "seed", "seeds", "tries", "find"),
            **dict.fromkeys(("move", "resize", "mirror"), ("camera",))}     # what `how` takes, by the action


def settings(direct=False):
    """The schema of the settings by name: a person gives them flat, an agent in `how`."""
    return dict(
        route=dict(type="string", enum=[*shared.ROUTES, "layers"],
                   description="Looks: cells (from noise in its own place), box (with room round it), over (painted and drawn "
                               "over it), draft (on the source's pixels). Removal: layers or repair."),
        shape=dict(type="string", enum=["same", "new"], description="Replacement: new is route box."),
        start=dict(type="integer", minimum=0, maximum=7, description="First step of route over or draft."),
        seed=dict(type="integer", minimum=0, description="The noise it is drawn from."),
        seeds=dict(layertools.SEEDS, uniqueItems=True, description="Candidates of a draft, or a removal's drawings in turn."),
        pull_strength=dict(type="number", description="How hard the new look is pulled in."),
        rgb=dict(schema.RGB, description="The colour it is painted, 0..1."),
        select=dict(type="string", enum=layertools.SELECT["enum"], description="Route draft: which of its pixels are painted."),
        draw=dict(type="boolean", description="Removal: draw what no frame shows, true always, false never."),
        cast=dict(type="string", enum=list(layertools.KINDS), description="Removal: take its shadow or reflection along."),
        camera=dict(type="string", enum=layertools.CAMERA["enum"], description="Removal and placement. Omit for auto."),
        find=dict(type="string", minLength=1, description="The detector's plain word for the object (\"dog\")."),
        verify=dict(type="boolean", description="Have the draft check itself too."),
        tries=dict(type="integer", minimum=1, maximum=5, description="Takes the call may make itself where one fails its look."))


def control(fn, *, direct=False, autonomous=False):
    text = dict(type="string", minLength=1)
    # One operator for both. A person's settings are flat; an agent finds the few it needs beside each take.
    how = settings() if direct else dict(how=dict(
        type="object", description="Optional settings (route, normalized rgb [r,g,b] in 0..1, find as detector phrase override; "
                                   "observed detector_query is read-only). Omit on a first call or when switching route."))
    delivery = ("Returns a take. Use frames to review it or how.verify=true for appearance checks."
                if autonomous else "Returns a take, delivered, with a sheet of it below the source.")
    return fn("edit_subject", "One change to one thing through the shot: give query and target, action=remove, or shift/scale. "
              "For add name the supporting object. For count include a number in target. " + delivery,
              dict(query=dict(text, description="Current visible target to change (include its current color or cue)."),
                   target=dict(text, description="Desired result by kind: plain color name for recolor (or use how.rgb in 0..1), "
                                                 "material/pattern/surface for restyle, new object phrase for replace. "
                                                 "Do not mix scene description here. Omit for remove, move, resize and mirror."),
                   action=dict(type="string", enum=list(ACTIONS),
                               description="Edit kind (optional for plain recolor or replacement; restyle for material/pattern; remove without target)."),
                   on=dict(text, description="An accepted take (take1) or an open_span source to edit. Omit for the original."),
                   shift=dict(type="array", minItems=2, maxItems=2, items=dict(type="number", minimum=-1, maximum=1),
                              description="[dx,dy] as screen fractions, right and down positive. For duplicate use dy=0."),
                   scale=dict(type="number", exclusiveMinimum=0),
                   keep=dict(type="array", items=text, minItems=1,
                             description="Parts of the subject itself to leave as they are (\"face\", \"logo\")."),
                   foreground=dict(type="array", items=text, minItems=1,
                                   description="Separate things in front of the subject, whose own pixels stay."),
                   context=dict(text, description="Optional unchanged visual facts (lighting or exposed background). Omit desired color here."),
                   **how,
                   export=dict(type="boolean", description="Deliver the take (default true). False for a step of several."),
                   dry_run=dict(type="boolean", description="Plan only.")), ["query"])


def copy_offset(shift):
    if registry.validate(shift, schema.PAIR) or shift[1] != 0 or not 0 < abs(shift[0]) < 1:
        raise ToolError("Duplicate needs shift=[dx, 0] with a nonzero fraction of frame width in (-1, 1).")
    return shift[0]


def spatial_branch(action, query, target=None, shift=None, frames=None):
    """Branch arguments for one tracked mirror, duplicate or count on [0, frames) of the unpadded job clock. Add the
    import ID as source and the edited caption as prompt before calling branch. Include target verbatim in that
    caption when given. Mirror and duplicate track one match. Duplicate requires shift=[dx, 0] in frame widths.
    Count redraws all matches and requires a target describing the desired count.
    """
    if action not in ("mirror", "duplicate", "count"):
        raise ToolError("Choose mirror, duplicate or count for action.")
    if not isinstance(query, str) or not query.strip():
        raise ToolError("Give a short object name in query.")
    if type(frames) is not int or frames < 1:
        raise ToolError("Give frames as a positive integer excluding padding.")
    if (action == "count" or target is not None) and (not isinstance(target, str) or not target.strip()):
        raise ToolError("Give a visible target phrase. For count include the desired number.")

    entry = dict(name=action, kind=action, query=query.strip(), time=[0, frames / FPS])
    if action == "duplicate":
        entry["dx"] = copy_offset(shift)
        if target is not None:
            entry["phrase"] = target.strip()
    elif shift is not None:
        raise ToolError("Only duplicate takes shift.")

    if errors := registry.validate(entry, schema.EDIT) or kinds.problems(entry):
        raise ToolError(" ".join(errors))
    return dict(edits=[entry], keep_audio=True)


def _caption(box, frames):
    """Qwen3-VL's description of the shot: the imported clip's prompt, which an edit in words rewords."""
    last = frames - 1
    times = sorted({round(last * t) / FPS for t in (.1, .5, .9)})
    said = box.bound("ask", dict(video=str(box.path), times=times, question=CAPTION, together=True,
                                 max_new_tokens=160), False, full=True)
    if said.get("error"):
        raise ToolError(said["error"])
    return " ".join(said["answers"][0]["answer"].split())


def _through(box, results, *, single_tint=False):
    """An edit session's runner: each harness call made through this session, traced with its files and renders, its
    result kept in `results`."""
    from freedirector.edit.execution import session

    def runner(name, args, dry_run):
        if name == "restyle_by_repair" and not dry_run and not args.get("leave") and session.current().defer_look:
            args = {**args, "verify": False}
        elif name == "restyle_by_repair" and getattr(box.session.a, "autonomous", False):
            args.setdefault("verify", not session.current().autonomous)
        if single_tint and name == "check_edit" and not dry_run and "interval" not in args and results:
            # The selected composite is already final. Measure its delivery span first, so pre-roll
            # doesn't force a second look. _bind_final_look still validates the actual file and scope.
            draft = results[-1]
            if (draft.get("export_interval") and draft.get("export_source") == args["source"]
                    and draft.get("take") == args["edited"]):
                args = {**args, "interval": draft["export_interval"]}
        result = box.bound(name, args, dry_run, full=True)
        if result.get("error"):
            raise ToolError(result["error"])
        results.append(result)
        return result
    return runner


def _tint_prompt(take, found, target):
    """Reuse ground's quoted colour + noun for a tint. The prompt is for subsequent edits, not the paint."""
    from freedirector.harness.targeting import appearance

    if (not found.context or found.group or found.warnings or len(found.shots) != 1
            or not found.verified or found.ambiguous or len(found.at) != 1 or not take.prompt):
        return None
    old = rewording.bare(found.context)
    if not re.fullmatch(r"[a-z]+ [a-z]+(?:-[a-z]+)*", old, re.I):
        return None
    # A trailing relation may identify the owner, but a longer noun (e.g. "coat pocket") is not the coat.
    if not re.fullmatch(re.escape(old) + r"(?: (?:[a-z]+ed|worn|held) by .+)?", rewording.bare(found.words), re.I):
        return None
    _, noun, colour = appearance.surface(old)
    if not isinstance(colour, list) or colour == appearance.color_request("", target):
        return None
    # Refuse competing mentions, including plurals. Require a determiner so the quote can't be
    # the end of a different colour description ("red and blue scarf", "light-blue scarf").
    forms = "|".join(map(re.escape, rewording.forms(noun.lower())))
    if len(re.findall(rf"\b(?:{forms})\b", take.prompt, re.I)) != 1:
        return None
    match = re.search(rf"(?<![\w-])(an?|the|his|her|its|their) ({re.escape(old)})(?![\w-])", take.prompt, re.I)
    if not match or not any(match[0] in sentence for _, sentence in rewording.pictured(take.prompt)):
        return None
    new = f"{target} {match[2].split()[1]}"
    new = rewording.an(new) if match[1].lower() in ("a", "an") else f"{match[1]} {new}"
    if match[0][0].isupper():
        new = new[0].upper() + new[1:]
    return take.prompt[:match.start()] + new + take.prompt[match.end():]


def _in_words(box, action, source, query, target, keep, foreground, how, context=""):
    """The Python action in words on the opened shot (freedirector/edit/planning/actions.py, by imported.py), the one implementation: its
    Run and the chain's own result for the take it kept."""
    from freedirector.edit.planning import actions
    from freedirector.edit.operations import see
    from freedirector.edit.execution import session
    from freedirector.harness.targeting import appearance
    cap = getattr(box.session.a, "max_renders", 0)
    left = max(cap - len(getattr(box.session, "jobs", ())), 1) if cap else 0
    results, given = [], {k: v for k, v in how.items() if k != "find"}
    if "find" in how:
        given["kind"] = how["find"]
    if context and context.strip():
        given["context"] = context.strip()
    if action == "remove" and "seed" in given:
        given["seeds"] = [given.pop("seed")]
    if action != "remove":
        given["leave"] = foreground or None
        given["parts"] = list(keep) if keep else None
    single_tint = (action == "recolor" and how.get("tries") == 1 and how.get("route", "draft") == "draft"
                   and how.keys() <= {"tries", "route"} and not (keep or foreground or context)
                   and not getattr(box.session.a, "prompt_file", None)
                   and not (getattr(box.session, "prompts", None) or {}).get("prompt")
                   and isinstance(appearance.color_request("", target), list)
                   and isinstance(appearance.surface(query)[2], list))
    runner = _through(box, results, single_tint=single_tint)
    with session.opened(runner=runner, max_renders=left, defer_look=(action != "remove"),
                        autonomous=_self_review(box, how)):
        take = see.open_take(source)
        if action == "remove":
            made = actions.remove(take, words=query, protect=(keep or []) + (foreground or []) or None, **given)
        elif action == "restyle":
            if "seed" in given and "route" not in given:
                given["route"] = ladders.route_of(action, how)
            made = actions.restyle(take, words=query, into=target, **{k: v for k, v in given.items() if k != "shape"})
        elif single_tint and take.outside and len(take.shots) == 1:
            # Pass the same grounding through the shared action, including on fallback (prompt=None).
            # Its ambiguity checks, automatic protection, tracked points and verification still apply.
            found = see.ground(take, query, judge="qwen3-vl")
            made = actions.recolor(take, found, into=target, prompt=_tint_prompt(take, found, target), **given)
        else:
            act = actions.recolor if action == "recolor" else actions.replace
            made = act(take, words=query, into=target, **({} if action == "recolor" else {"recolour": False}), **given)
    kept = next((r for r in reversed(results) if made.id in (r.get("take"), r.get("take_job"))), {})
    if client.ID.fullmatch(made.id or ""):
        # A repair queued on the import shares its clock and export interval.
        box.inherit_target(source, made.id)
    return made, kept


def _self_review(box, how):
    """Requested checks and multi-candidate ranking still need their visual evidence."""
    return (getattr(box.session.a, "autonomous", False) and how.get("tries", 1) == 1
            and not how.get("seeds") and not how.get("verify"))


def _plate(box, source, query, prompt, place, keep, camera):
    settings = shared.removal(keep, camera)
    clean = box.bound("remove_by_layers", dict(source=source, query=query, pick="surest", others=True, prompt=prompt,
                                               **settings), False)
    if clean.get("error") or not clean.get("take"):
        return clean
    # Keep placement and its coverage report on the exported interval, excluding import padding.
    place = dict(place, first=0, end=box.info["frames"])
    comp = dict(original=source, edited=clean["take"], masks=clean["masks"], place=place,
                **({"keep": keep} if keep else {}))
    placed = box.bound("composite", comp, False)
    for key in ("camera", "unknown_share", "foreground"):
        if key in clean:
            placed[key] = clean[key]
    placed["warnings"] = clean.get("warnings", []) + placed.get("warnings", [])
    return placed


# First denoise step and extra latent cells. Detail edits stay inside the source outline.
_REDRAW = dict(add=(3, 1), effect=(4, 1), expression=(5, 0),
               pose=(3, 1), repair=(5, 0))


def _pinned_prompt(box):
    """If the session has a pinned --prompt-file, return (path, text); else (None, None)."""
    fixed = (getattr(getattr(box, "session", None), "prompts", None) or {}).get("prompt")
    if fixed and Path(fixed).is_file():
        return fixed, Path(fixed).read_text().strip()
    return None, None


def _prompt_with_target(box, base, after, context):
    """Bind requested target wording and optional context into an editable prompt (preserving shot/dialogue
    separation via rewording.saying), or keep the session's pinned prompt verbatim."""
    _, pinned = _pinned_prompt(box)
    if pinned is not None:
        return pinned
    prompt = base or ""
    if after and after.lower() not in prompt.lower():
        prompt = rewording.saying(prompt, after) if prompt else after
    if context and context.lower() not in prompt.lower():
        prompt = rewording.saying(prompt, context) if prompt else context
    return prompt


def _redraw(box, source, query, target, prompt, action, keep):
    fixed_path, pinned = _pinned_prompt(box)
    effective = pinned if pinned is not None else prompt
    if effective is not None and target.lower() not in effective.lower():
        where = f"pinned prompt ({fixed_path})" if fixed_path else "prompt"
        raise ToolError(f"target {target!r} is not in the {where}; use wording present in the prompt "
                        "for region_bias (or remove --prompt-file to edit the prompt)")
    start, grow = _REDRAW[action]
    detector = dict(query=query, track=True, grid="latent", dilate=grow)
    if keep and grow:
        detector.update(protect=keep)
    mask = box.bound("make_mask", dict(source=source, overlay=False, mask=dict(detector=detector)), False)
    if not mask.get("track") or not mask.get("tracked_pixels"):
        return dict(mask, error=mask.get("error") or "Missing outline. Inspect with track_subject.")
    region = mask["file_spec"]
    bias = dict(phrase=target, region=region, inside=4., outside=0.)
    take = box.bound("repair", dict(source=source, start=start, prompt=effective, mask=dict(region, feather=1),
                                    margin=dict(grow=2, weight=1), region_bias=[bias], keep_audio=True), False)
    if take.get("error") or take.get("status") not in ("done", "cached"):
        return take
    if grow:
        # New motion or light can extend beyond the tracked subject. Keep the repaired region.
        return take
    selection = dict(tracks=dict(take=mask["track"]))
    if keep:
        selection["keep"] = keep
    return box.bound("composite", dict(original=source, edited=take["job"], **selection), False)


def _settings(action, how, flat):
    """The settings of one call: `how`'s, and those given flat, for this action."""
    given = {**(how or {}), **{k: v for k, v in flat.items() if v is not None}}
    known = SETTINGS.get(action, ())
    wrong = [k for k in given if k not in known]
    if wrong:
        raise ToolError(f"{', '.join(wrong)}: not a setting of {action}, which takes "
                        f"{', '.join(known) if known else 'none'}. Leave how out for the defaults.")
    spec = {k: v for k, v in settings().items() if k in given}
    if errors := registry.validate(given, dict(type="object", properties=spec, additionalProperties=False)):
        raise ToolError("how: " + " ".join(errors))
    if len(set(given.get("seeds") or ())) != len(given.get("seeds") or ()):
        raise ToolError("Give distinct candidate seeds.")
    if given.pop("shape", None) == "new":
        if action != "replace" or given.get("route", "box") != "box":
            raise ToolError('shape="new" is a replacement by route "box": give no other route with it.')
        given["route"] = "box"
    allowed = shared.REMOVE_ROUTES if action == "remove" else shared.ROUTES
    if given.get("route") not in (None, *allowed):
        raise ToolError(f"route of {action} is one of {', '.join(allowed)}.")
    if "draw" in given and given.get("route") == "repair":
        raise ToolError("draw is a removal's by the clip's layers: false never draws what no frame shows, true always.")
    if action in APPEARANCE:
        route = ladders.route_of(action, given)
        repair, fresh = route != "draft", route in ("cells", "box")
        if repair and given.get("seeds"):
            raise ToolError(f'{action}: seeds is only for route "draft"; omit seeds when using route {route!r} '
                            "(pass only settings for the new route).")
        if not repair and (given.get("pull_strength") is not None or given.get("seed") is not None):
            raise ToolError(f'{action}: pull_strength and seed are for routes "cells", "box" or "over", not "draft"; '
                            'omit them when using route "draft".')
        if repair and given.get("select") is not None:
            raise ToolError(f'{action}: select is only for route "draft"; omit select when switching to route {route!r}.')
        if fresh and given.get("start") is not None:
            raise ToolError(f'{action}: start is only for route "over" or "draft" (route {route!r} draws from step 0); '
                            f'omit start when switching to route {route!r}.')
    return given


def _reusable_span(box, frames):
    """Return an already-imported full-clip span matching [0, frames) if present and finished on disk."""
    folder = box.folder / "spans"
    if not folder.is_dir():
        return None
    for path in sorted(folder.glob("*.json")):
        job = path.stem
        if not client.ID.fullmatch(job):
            continue
        try:
            plan = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if (plan.get("offset") == 0 and plan.get("first") == 0 and plan.get("end") == frames
                and client.record(job) is not None):
            return job, plan
    return None


def _open(box, on, words, query, after, context, dry_run):
    """What a take is made on: dict(source, prompt, frames, root, before, warnings). The original in one shot is imported whole under
    Qwen3-VL's caption of it. An open_span source is used as it is. A take's finished frames are imported on its source's noise,
    so its timing and sound stay the original's (harness/rendering/film.py _import_record)."""
    ctx = (context or "").strip()
    if on in (None, "@source"):
        shots = len(box.info.get("survey", ()))
        if shots != 1:
            raise ToolError(f"This video has {shots or 'no'} surveyed shots. Open the interval to edit with open_span and give "
                            "its source as on.")
        frames, said = box.info["frames"], []
        if words and not dry_run:
            reused = _reusable_span(box, frames)
            if reused is not None:
                job, plan = reused
                return dict(plan, source=job, status="cached", prompt=client.prompt_of(job) or plan.get("target"),
                            frames=frames, root=job, before=None, warnings=said)
            kept = box.takes.folder / "caption.txt"
            if kept.is_file():
                caption = kept.read_text()
            else:
                try:
                    caption = _caption(box, frames)
                    kept.parent.mkdir(exist_ok=True)
                    kept.write_text(caption)
                except ToolError as error:
                    caption, said = query, [f"No shot description ({error}): the import's prompt names the subject alone."]
            scene = dict(before=caption)
        else:
            scene = dict(before=query, after=after)
        # Keep words-mode import prompt stable (free of per-call context) so changing context never busts import cache.
        plan = box.open_span(0, frames, [scene], context="" if words else ctx, dry_run=dry_run)
        return dict(plan, prompt=plan.get("target"), frames=frames, root=plan.get("source"), before=None, warnings=said)
    if takes.NAME.fullmatch(on):
        parent = box.takes.read(on)
        prompt = parent["prompt"] if words else _prompt_with_target(box, parent["prompt"], after, ctx)
        if dry_run:
            return dict(source=parent["source"], prompt=prompt, dry_run=True, warnings=[], frames=parent["frames"])
        return dict(source=_as_job(box, on), prompt=prompt, frames=parent["frames"], root=parent["root"], before=on, warnings=[])
    span = box.folder / "spans" / f"{on}.json"
    if not client.ID.fullmatch(on) or not span.is_file():
        raise ToolError(f"on: {on!r} is neither a take of this session ({', '.join(box.takes.names()) or 'none yet'}) nor an "
                        "open_span source.")
    plan = json.loads(span.read_text())
    prompt = client.prompt_of(on) if words else _prompt_with_target(box, plan.get("target") or "", after, ctx)
    return dict(source=on, prompt=prompt, frames=plan["end"] - plan["first"], root=on, before=None, warnings=[],
                **({"dry_run": True} if dry_run else {}))


def _as_job(box, name):
    """A take as a job another edit is made on: its finished frames on its source's noise, imported once."""
    take = box.takes.read(name)
    if not take.get("opened"):
        if box.session.a.dry_run_only:
            raise ToolError("A preview cannot import a take.")
        w, h, n = (client.record(take["root"]) or {})["canvas"]
        made = box.bound("import_video", dict(path=take["video"], prompt=take["prompt"], frames=n, width=w, height=h,
                                              noise_from=take["root"]), False)
        if made.get("error") or not made.get("job"):
            raise ToolError(made.get("error") or f"{name} could not be opened for another edit.")
        box.inherit_target(take["root"], made["job"])
        take = box.takes.write({**take, "opened": made["job"]})
    return take["opened"]


# Some tools replace the shared schema's description. Distinguish files on the working
# grid from delivered views (trimmed and possibly cropped), and both from latent jobs.
_LAYERS = {
    ("composite", "base_video"), ("composite", "edited"),
    ("layer_retouch", "draft"), ("check_edit", "edited"),
    ("finish_edit", "original"), ("check_seams", "original"),
    ("export_video", "layer_video"), ("import_video", "path"),
    ("plate_complete", "drawn"), ("export_audio", "source"),
}
_VIEWS = {
    ("frames", "ref"), ("ask", "against"), ("plan_span", "path"),
    ("compare", "alternative"), ("check_final", "final"), ("check_final", "take"),
}
_JOBS = {
    "source", "original", "edited", "parent", "noise_from", "audio_from", "job",
    "donor", "base", "reference", "resume_from",
}


def _resolve_video(box, value, *, layer):
    """Resolve @source or an existing take handle to a file path without submitting work."""
    if value == "@source":
        return str(box.path)
    if isinstance(value, str) and takes.NAME.fullmatch(value) and value in box.takes.names():
        return box.takes.read(value)["video"] if layer else box.takes.file(value)
    return value


_VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"})


def _resolve_job(box, tool, name, field, value, *, dry):
    """Resolve a take handle for a latent job parameter without importing on previews or reads."""
    if not (isinstance(value, str) and takes.NAME.fullmatch(value) and value in box.takes.names()):
        if isinstance(value, str) and Path(value).suffix.lower() in _VIDEO_EXTS:
            raise ToolError(f"{name}.{field} expects a job ID (e.g. files.source) or a take name (take1), "
                            f"not a video file path ({value!r}).")
        return value
    if name == "export_video" and field == "edited":
        raise ToolError(f'{value} needs no export_video: finish(final_run="{value}") delivers it with the source\'s '
                        "timing and sound.")
    take = box.takes.read(value)
    if take.get("opened"):
        return take["opened"]
    if dry is None:
        return value
    if dry:
        return take["source"]
    if box.session.a.dry_run_only or tool.group not in ("act", "mask"):
        raise ToolError(f"{name}.{field} needs a job; {value} is a pixel layer. Inspect it with frames or ask.")
    return _as_job(box, value)


def _decode_json(value, kind):
    if not (isinstance(value, str) and value.lstrip().startswith("[" if kind is list else "{")):
        return None
    try:
        parsed = json.loads(value)
    except ValueError:
        return None
    return parsed if isinstance(parsed, kind) else None


def _opened_subject(box, item):
    encoded = isinstance(item, str)
    raw = _decode_json(item, dict) if encoded else item
    if not isinstance(raw, dict):
        return item, False
    changes = {}
    for k in ("edited", "fill"):
        if isinstance(raw.get(k), str):
            resolved = _resolve_video(box, raw[k], layer=True)
            if resolved != raw[k]:
                changes[k] = resolved
    if not changes:
        return item, False
    updated = {**raw, **changes}
    return (json.dumps(updated) if encoded else updated), True


def _opened_subjects(box, value):
    encoded = isinstance(value, str)
    items = _decode_json(value, list) if encoded else value
    if not isinstance(items, list):
        return value
    out = []
    changed = False
    for item in items:
        resolved, item_changed = _opened_subject(box, item)
        out.append(resolved)
        changed |= item_changed
    if not changed:
        return value
    return json.dumps(out) if encoded else out


def opened(box, name, args, *, dry=None):
    """During binding (dry=None) leave unopened job handles symbolic, including in saved
    previews. Only dispatch may materialize a job, after permission and budget checks."""
    tool = registry.TOOLS[name]
    out = dict(args)
    for field, value in args.items():
        spec = tool.parameters["properties"].get(field)
        if not spec:
            continue
        if name == "job" and field == "spec" and isinstance(value, dict):
            spec_out = dict(value)
            if spec_out.get("kind") == "import" and isinstance(spec_out.get("path"), str):
                spec_out["path"] = _resolve_video(box, spec_out["path"], layer=True)
            for key in ("source", "noise_from"):
                if isinstance(spec_out.get(key), str):
                    spec_out[key] = _resolve_job(box, tool, name, f"spec.{key}", spec_out[key], dry=dry)
            out[field] = spec_out
            continue
        if name == "status" and field == "jobs" and isinstance(value, list):
            out[field] = [_resolve_job(box, tool, name, field, item, dry=dry) if isinstance(item, str) else item
                          for item in value]
            continue
        if name == "composite" and field == "subjects":
            out[field] = _opened_subjects(box, value)
            continue
        if not isinstance(value, str) or spec.get("type") != "string":
            continue
        layer = (name, field) in _LAYERS
        watched = layer or spec == schema.VIDEO or (name, field) in _VIEWS
        job = not watched and (spec == schema.JOB or field in _JOBS)
        if watched:
            out[field] = _resolve_video(box, value, layer=layer)
        elif job:
            out[field] = _resolve_job(box, tool, name, field, value, dry=dry)
    return out


def _delivery_interval(box, take, avail):
    """Job-relative half-open delivery interval [first, end) for `take` (excluding pre-roll and tail padding)."""
    from freedirector.video_agent.recipes.bind import span
    plan = span(box.folder, take["root"]) if take.get("root") else {}
    first, end = plan.get("first"), plan.get("end")
    if not (isinstance(first, int) and isinstance(end, int) and 0 <= first < end):
        delivery = take.get("delivery") or {}
        if isinstance(delivery, dict) and delivery.get("reuse"):
            try:
                inputs = box.handles.read(delivery["reuse"]).get("value") or {}
            except ToolError:
                inputs = {}
            if isinstance(inputs.get("start"), int) and isinstance(inputs.get("frames"), int) and inputs["frames"] > 0:
                first, end = inputs["start"], inputs["start"] + inputs["frames"]
    if not (isinstance(first, int) and isinstance(end, int) and 0 <= first < end):
        first, end = 0, take["frames"]
    if avail <= 0:
        return 0, 0
    first = max(0, min(first, avail - 1))
    end = max(first + 1, min(end, avail))
    return first, end


def _evidence(box, take, seen):
    """A take's sheet: the source, what it was made on and the take, close up where the edit is and whole. Shown to an agent
    that sees images."""
    import numpy as np

    from freedirector.codecs import viz
    from freedirector.harness.composition import layertools as L
    try:
        source = L._frames(take["root"])[0]
        rows = [("source", source)]
        if take["on"]:
            rows.append((take["on"], viz.read_video(box.takes.read(take["on"])["video"])))
        rows.append((take["take"], viz.read_video(take["video"])))
        avail = min(len(frames) for _, frames in rows)
        first, end = _delivery_interval(box, take, avail)
        close = takes.across([(i, b) for i, b in (seen or {}).get("seen_at", ()) if first <= i < end])
        if close and (seen or {}).get("outline"):
            with np.load(seen["outline"]) as kept:
                outlines = {int(i): m for i, m in zip(kept["frames"], kept["outline"]) if int(i) in dict(close)}
            rows.append((CHANGED_ROW, takes.marked(rows[-2][1], rows[-1][1], outlines)))
        whole = [first + k for k in takes.spread(end - first)] if end > first else []
        path = takes.sheet(box.takes.folder / f"{take['take']}.jpg", rows, close, whole)
    except (ToolError, OSError, ValueError, IndexError, KeyError, ImportError) as error:
        return dict(sheet_error=f"No sheet ({error}): look with frames(video={take['take']!r}).")
    if getattr(box.session.a, "keep_images", None) != 0 and not box.direct:
        box.session.images.append(path)
    return dict(sheet=path)


DRAW_UNSEEN_THEN = "what no frame shows is drawn by the model instead of filled"
REJECTED_DRAWING_DO = (
    "Inspect the unresolved area. Retouch from a clean source or change the background description "
    "before drawing again."
)


def _actor_fix(row):
    """Project a ladders.FIXES row into seed-free actor advice without mutating global rows."""
    if set(row.how) == {"seed"}:
        return None
    how = {k: v for k, v in row.how.items() if k != "seed"}
    does = DRAW_UNSEEN_THEN if "seed" in row.how and how.get("draw") is True else row.does
    return how, does


def _fixes(change, how, look, result=None):
    """What to change for each defect of a take made so, for the caller to pick by what it sees."""
    if change not in SETTINGS or change in ("move", "resize", "mirror"):
        return []
    route = ladders.route_of(change, how)
    has_region = None
    drew = None
    selected_draw = None
    if change == "remove" and route == "layers" and isinstance(result, dict):
        raw_drawings = result.get("drawings")
        if isinstance(raw_drawings, dict):
            drew = bool(raw_drawings.get("attempted"))
            selected_draw = raw_drawings.get("selected")
        else:
            drew = bool(raw_drawings)
        has_region = (bool(result["has_unseen_region"]) if "has_unseen_region" in result
                      else bool((result.get("unresolved") or {}).get("unknown_region") or drew))
    out = []
    for row, said in ladders.fixes(change, how, look):
        actor = _actor_fix(row)
        if actor is None:
            continue
        fix_how, does = actor
        if fix_how and all(how.get(k) == v for k, v in fix_how.items()):
            continue
        if fix_how.get("draw") is True:
            if has_region is False:
                continue
            if drew is True:
                fix_how, does = {}, REJECTED_DRAWING_DO
        elif fix_how.get("draw") is False and (drew is False or selected_draw is False):
            continue
        out.append({"if": row.seen, **({"how": fix_how, "then": does} if fix_how else {"do": does}),
                    **({"look_says_so": True} if said else {})})
    if isinstance(result, dict) and result.get("restored_front"):
        out.append({
            "if": f"foreground_restored ({', '.join(result['restored_front'])}) pasted old target pixels back over the edit",
            "do": "inspect files.pre_overlay with frames(video=files.pre_overlay, ref=files.source, indices=[...]) "
                  "(or replay finish_edit with original=files.source, edited=files.job) and deliver it at 0 extra NFE "
                  "via pre_overlay_export_call (or finish_edit's export_call)",
        })
    return out


def fixes_for_take(take):
    """Recompute the full applicable defect advice for a persisted take from verified state."""
    res = take.get("result") or {}
    action = take.get("action") or res.get("route")
    how = dict(take.get("how") or {})
    if take.get("way"):
        how["route"] = take["way"]
    look = take.get("look") if take.get("look") is not None else res.get("look")
    return _fixes(action, how, look, res)


def _compact_fixes(all_fixes):
    """Keep at most one hint backed by a structured look_says_so measurement for the compact receipt."""
    for row in all_fixes:
        if row.get("look_says_so"):
            return [row]
    return []


def _grounding_error(box, error):
    """Format a grounding failure at the file-agent boundary without leaking Python-only directions."""
    bits = []
    if error.query:
        bits.append(f"detector query {error.query!r}")
    if error.shots:
        bits.append(f"scope {list(error.shots)}")
    detail = f" ({', '.join(bits)})" if bits else ""
    if box.direct:
        return f"{error.cause}{detail}; try --find with a plain detector word or refine the description."
    tips = []
    cards = box.planner.cards
    if "locate_part" in cards:
        tips.append('tool_call(recipe="locate_part", ...) or edit_recipe("locate") to pick points by eye')
    elif "ground" in box.names:
        tips.append('tool_call(name="ground", args={"judge": "agent", ...}) to pick points by eye')
    if "track_subject" in cards:
        tips.append('tool_call(recipe="track_subject", ...) with near=[x, y, t]')
    elif "make_mask" in box.names:
        tips.append('tool_call(name="make_mask", ...) with near=[x, y, t]')
    next_step = (f"; or refine query/how.find, or use {' and '.join(tips)} with a Recipe/raw tool that takes anchored points"
                 if tips else "; or refine query or how.find")
    return f"{error.cause}{detail}{next_step}."


_PRESERVE_CLAUSE = re.compile(
    r"(?:^|\b)(?:while|keeping|keep|preserving|preserve|leaving|leave|without\s+changing|unchanged|"
    r"same\s+(?:background|scene|lighting|surroundings)|background|surroundings|rest\s+of|everything\s+else)\b",
    re.I,
)
_MIXED_TARGET_SPLIT = re.compile(
    r"(?:[,;:.\n]+|\s+(?:and\s+)?(?=(?:while|keeping|keep|preserving|preserve|leaving|leave|"
    r"without\s+changing|with\s+the\s+rest|everything\s+else)\b))",
    re.I,
)


def _check_target_color_mix(query, target, action, draft, how):
    """Reject a target that mixes a recolor value with scene/preservation prose, before charging any edit."""
    from freedirector.harness.targeting import appearance

    if not target:
        return
    _, subject_name, _ = appearance.surface(query)
    is_recolor = action == "recolor" or (draft is not None and draft.change == "recolor")
    parts = _MIXED_TARGET_SPLIT.split(target, maxsplit=1)
    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        head, tail = parts[0].strip(), parts[1].strip()
        if appearance.color_request(subject_name, head) is not None and (is_recolor or _PRESERVE_CLAUSE.search(tail)):
            raise ToolError(
                f"target {target!r} mixes a color with extra scene or preservation description: "
                "put only a plain color name in target (or pass how={'rgb': [r, g, b]} in 0..1), "
                "put unchanged scene facts in context, and put parts/occluders in keep or foreground."
            )
    if draft and draft.change == "recolor" and draft.colour is None:
        if "rgb" not in how:
            raise ToolError(
                f"Unrecognized target color {target!r} for recolor: use a plain color name "
                "(e.g. 'white', 'red', 'dark blue') or pass how={'rgb': [r, g, b]} in 0..1. "
                "Put unchanged scene facts in context."
            )
        if any(ch in target for ch in ",;.\n:") or len(target.split()) > 3:
            raise ToolError(
                f"target {target!r} mixes extra scene description into recolor: "
                "keep only a short plain color name in target with how={'rgb': [r, g, b]} in 0..1, "
                "and put unchanged scene facts in context."
            )


def run(box, query, target=None, action=None, shift=None, scale=None, context="", dry_run=False,
        keep=None, foreground=None, on=None, how=None, export=True, **flat):
    from freedirector.layers import cutouts
    from freedirector.edit.execution.session import EditError, GroundingError

    query = query.strip()
    target = target.strip() if target is not None else None
    if not query or target == "" or query.casefold() == (target or "").casefold():
        raise ToolError("Give a visible object and a distinct desired change.")
    dry_run = dry_run or bool(getattr(box.session.a, "dry_run_only", False))
    protected = (keep or []) + (foreground or [])
    if any(not item.strip() or item.strip().casefold() == query.casefold() for item in protected):
        raise ToolError("Name distinct visible parts or occluders in keep and foreground.")
    draft = None
    if not action and (shift is not None or scale is not None):
        action = "move" if shift is not None else "resize"
    elif target and action in (None, *APPEARANCE):
        draft = shared.draft(query, target, action)
        action = draft.change
    action = action or "replace"
    how = _settings(action, how, flat)
    if action in APPEARANCE:
        _check_target_color_mix(query, target, action, draft, how)
    words = action in APPEARANCE or action == "remove"
    frames = box.info["frames"] if on in (None, "@source") else _open(box, on, words, query, target or query, context, True)["frames"]
    branch, place = None, None
    if action == "count" or (target and action in ("mirror", "duplicate")):
        if scale is not None or how:
            raise ToolError("Use resize to scale a subject. Omit target for a mirror on a camera plate.")
        branch = spatial_branch(action, query, target, shift, frames)
        if protected:
            branch["edits"][0].update(protect=protected)
        after = target
    elif action == "duplicate":
        if scale is not None:
            raise ToolError(ACTIONS[action])
        place = dict(first=0, end=frames, path=[[0, copy_offset(shift), 0]])
        after = f"Two instances of {query}"
    elif action in ("remove", "move", "resize", "mirror"):
        if target or (action == "move") != (shift is not None) or (action in ("remove", "mirror") and scale is not None):
            raise ToolError(ACTIONS[action])
        if action == "mirror":
            place = dict(mirror=True)
        elif action != "remove":
            place = dict(scale=scale if scale is not None else 1)
            if shift is not None:
                place["path"] = [[0, *shift]]
            cutouts.validate(place)
        after = "Uninterrupted background continuing the surrounding scene"
    else:
        if not target or shift is not None or scale is not None:
            raise ToolError(ACTIONS[action])
        after = target
    if words and not box.direct:
        how.setdefault("tries", 1)          # the agent looks and decides on the next itself
    self_review = _self_review(box, how)
    route = ladders.route_of(action, how) if words else None
    opened = _open(box, on, words, query, after, context, dry_run)
    if opened.get("error") or opened.get("dry_run") or not opened.get("source"):
        return dict({k: v for k, v in opened.items() if k not in ("before", "root")}, route=action,
                    **({"way": route} if words else {}))
    source, prompt, warnings = opened["source"], opened["prompt"], list(opened["warnings"])
    evidence, detector_query, made, kept = {}, None, None, {}
    if words:
        try:
            made, kept = _in_words(box, action, source, query, target, keep, foreground, how, context=context)
        except GroundingError as error:
            return dict(error=_grounding_error(box, error), route=action, source=source,
                        **({"detector_query": error.query} if error.query else {}),
                        **({"scope": list(error.shots)} if error.shots else {}))
        except (ToolError, EditError) as error:
            return dict(error=str(error), route=action, source=source)
        result = dict(kept, warnings=warnings + list(made.warnings))
        route, how = _made_by(made, action, route, how)
        raw_q = (made.call.get("args") or {}).get("query")
        if isinstance(raw_q, str) and raw_q.strip():
            detector_query = raw_q.strip()
        if made.checks.get("look"):
            result["look"] = made.checks["look"]
        prompt = made.call["args"].get("prompt") or prompt
        evidence = dict(chain=made.call["tool"], **({"tries": list(made.tries)} if made.tries else {}))
        if not result.get("export_call") and client.ID.fullmatch(made.id or ""):
            # The repair passes leave a latent take: finish it onto the original before export.
            result.setdefault("take_job", made.id)
            finished = box.bound("finish_edit", dict(original=source, edited=made.id), False)
            result = dict(result, **{k: v for k, v in finished.items() if k != "warnings"},
                          warnings=result["warnings"] + finished.get("warnings", []))
            if foreground and finished.get("video"):
                # What stands in front was drawn again with the rest. Its own pixels go back over the finished edit.
                front = box.bound("composite", dict(original=source, edited=source, base_video=finished["video"],
                                                    take=list(foreground), all=True), False)
                if front.get("video"):
                    result = dict(result, **{k: v for k, v in front.items() if k != "warnings"},
                                  restored_front=list(foreground), pre_overlay=finished["video"],
                                  warnings=result["warnings"] + front.get("warnings", []))
                else:
                    result["warnings"].append(f"{', '.join(foreground)} not set back in front: {front.get('error')}")
    elif branch:
        result = box.bound("branch", dict(branch, source=source, prompt=prompt), False)
    elif action == "duplicate":
        args = dict(original=source, edited=source, take=[query], place=place)
        if protected:
            args["keep"] = protected
        result = box.bound("composite", args, False)
    elif action in _REDRAW:
        result = _redraw(box, source, query, target, prompt, action, protected)
    else:
        result = _plate(box, source, query, prompt, place, protected, how.get("camera"))
    if not result.get("error") and result.get("job") and result.get("status") in ("done", "cached"):
        # A raw branch or repair still contains reconstructed pixels outside the edit.
        result = box.bound("finish_edit", dict(original=source, edited=result["job"]), False)
        if foreground and result.get("video"):
            base_video = result["video"]
            front = box.bound("composite", dict(original=source, edited=source, base_video=base_video,
                                                take=list(foreground), all=True), False)
            if front.get("video"):
                result = dict(result, **{k: v for k, v in front.items() if k != "warnings"},
                              restored_front=list(foreground), pre_overlay=base_video,
                              warnings=result.get("warnings", []) + front.get("warnings", []))
            else:
                result.setdefault("warnings", []).append(
                    f"{', '.join(foreground)} not set back in front: {front.get('error')}")
    if result.get("error"):
        return dict(result, route=action, source=source)
    if not result.get("export_call"):
        return dict(result, error="No finished edit to export.", route=action, source=source)
    delivery = result["export_call"]
    video_path = _finished(box, delivery)
    span_interval = None
    if source:
        plan = layers.span(box.folder, source)
        if isinstance(plan.get("first"), int) and isinstance(plan.get("end"), int) and 0 <= plan["first"] < plan["end"]:
            span_interval = [plan["first"], plan["end"]]
    if words and made is not None:
        _bind_final_look(box, action, source, query, target, made, result, evidence, video_path, span_interval,
                         opened.get("frames"), self_review=self_review)
    prior = [box.takes.read(n) for n in box.takes.names()]
    take = box.takes.add(on=opened["before"], root=opened["root"], source=source, frames=opened["frames"], action=action,
                         query=query, **({"target": target} if target else {}), how=how, **({"way": route} if words else {}),
                         prompt=prompt, video=video_path, delivery=delivery,
                         **({"job": result["take_job"]} if result.get("take_job") else {}),
                         **({"look": result["look"]} if result.get("look") else {}))
    exported = deliver(box, take) if export else {}
    packet_hash = (((exported.get("views") or {}).get("edited") or {}).get("video") or {}).get("packet_hashes_sha256")
    same_as = next((p["take"] for p in prior
                    if (video_path and p.get("video") == video_path)
                    or (packet_hash and p.get("packet_hash") == packet_hash)), None)
    keys = ("check", "look", "guards", "take_job", "camera", "unknown_share", "foreground",
            "stack_tip", "inspect_call",
            "overlap", "overlap_min", "overlap_min_frame", "seam_excess", "placement", "behind_seen", "unresolved",
            "retouch_call", "repair_call", "unresolved_tip", "first", "draft_call", "draft_tip",
            "restored_front", "pre_overlay", "masks",
            "has_unseen_region", "composite_call", "exact_call", "crossing_frames", "crossing_tip",
            "paint_overlap", "source_hues", "export_source", "export_interval", "repair_support")
    evidence.update({k: result[k] for k in keys if k in result})
    draft_path, pass_jobs = _stage_files(box, source, kept)
    if draft_path:
        evidence["draft"] = draft_path
    if pass_jobs:
        evidence["passes"] = pass_jobs
    repair_support = dict(evidence["repair_support"]) if isinstance(evidence.get("repair_support"), dict) else None
    restored_front = list(result.get("restored_front") or ())
    pre_overlay = (result.get("pre_overlay")
                   if restored_front and isinstance(result.get("pre_overlay"), str) and os.path.isfile(result["pre_overlay"])
                   else None)
    pre_export = None
    if pre_overlay and "export_video" in box.names and span_interval:
        pre_export = layers._call(box, "export_video", dict(
            edited=source, layer_video=pre_overlay, start=span_interval[0], frames=span_interval[1] - span_interval[0]))
        box.layer_exports[os.path.realpath(pre_overlay)] = pre_export["reuse"]
        box._save_state()
    from freedirector.video_agent.workflow import review
    warnings = list(dict.fromkeys(result.get("warnings", []) + exported.get("warnings", [])))
    export_review = exported.get("export_review") if isinstance(exported.get("export_review"), dict) else None
    if self_review:
        seen = {}
    elif export_review is not None and box.session._review_enabled():
        if exported.get("sheet"):
            seen = {"sheet": exported["sheet"]}
        elif export_review.get("sheet_status") == "unavailable":
            seen = {"sheet_error": export_review.get("sheet_error")
                    or f"No export review sheet available: look with frames(video={take['take']!r})."}
        else:
            seen = {}
    else:
        seen = _evidence(box, take, result.get("look"))
    take_now = box.takes.read(take["take"])
    if not evidence.get("retouch_call"):
        derived_retouch = review.derive_retouch_offer(box, take_now, result, exported)
        if derived_retouch:
            evidence["retouch_call"] = derived_retouch
            box._save_state()
    rev_events, _ = review.take_transitions(
        box, {**take_now, "look": result.get("look")}, source, take["video"], span_interval, allow_scan=False,
    )
    rev_info = (
        review.build_review_evidence(
            box, take_now, source=source, draft=take["video"], interval=span_interval,
            events=rev_events, attach_images=(not box.direct), seen_sheet=seen.get("sheet"),
        )
        if rev_events and not self_review else None
    )
    drawings_summary = ({"attempted": len(result["drawings"]), "selected": bool(how.get("draw"))}
                        if action == "remove" and result.get("drawings") else None)
    full = dict(exported, take=take["take"], route=action, **({"way": route} if words else {}), source=source,
                **({"detector_query": detector_query} if detector_query else {}),
                **({"drawings": drawings_summary} if drawings_summary else {}),
                **({"foreground_restored": restored_front} if restored_front else {}),
                **({"pre_overlay_export_call": pre_export} if pre_export else {}),
                **({"review": rev_info} if rev_info else {}),
                **({"same_as": same_as} if same_as else {}), warnings=warnings, **evidence, **seen)
    take_saved = box.takes.write({**take, "result": full, **({"packet_hash": packet_hash} if packet_hash else {}),
                                  **({"detector_query": detector_query} if detector_query else {}),
                                  **({"foreground_restored": restored_front} if restored_front else {}),
                                  **({"pre_overlay": pre_overlay} if pre_overlay else {}),
                                  **({"same_as": same_as} if same_as else {}),
                                  **({"delivered": take_now.get("delivered")} if export else {})})
    if box.direct:
        return full
    from freedirector.video_agent.recipes import context as recipe_context
    settled = {k: v for k, v in how.items() if k != "tries"}
    flagged = _compact_fixes(_fixes(action, {**how, "route": route} if words else how, result.get("look"), result))
    tname = take["take"]
    delivered_ok = bool(export and not exported.get("error"))
    done_hint = (f"Use finish_args for {tname} if verified (already delivered)"
                 if delivered_ok else f"Finish with {tname} if verified")
    if self_review and not same_as:
        note = f"Use frames(video={tname!r}) for optional review, or finish(final_run={tname!r}, report=...)."
    elif not same_as:
        if action == "restyle":
            stages = [n for n, v in (("files.draft", draft_path), ("files.passes", pass_jobs), ("files.job", take.get("job"))) if v]
            stage_tip = (f" Compare files.source with {', '.join(stages)} via frames if needed."
                         if draft_path or pass_jobs else "")
            note = (f"{review.MATERIAL_CHECK_ADVICE}{stage_tip} {done_hint}, "
                    f"or call edit_recipe(query='fixes', on={tname!r}) for all recovery options.")
        elif flagged:
            note = (f"Inspect the sheet against source. {done_hint}, "
                    f"or use edit_recipe(query='fixes', on={tname!r}) for all options.")
        else:
            note = (f"Inspect the sheet against source (no local warning is not approval). {done_hint}, "
                    f"or call edit_recipe(query='fixes', on={tname!r}) or a defect description with on={tname!r}.")
    elif detector_query and detector_query.casefold() != query.casefold():
        note = (f"Same output artifact as {same_as} (detector_query={detector_query!r}). "
                "Set how.find or use locate_part + an explicit layer to change the tracked region, "
                "try another route, or finish with an earlier take.")
    else:
        note = f"Same output artifact as {same_as}. Try a different setting or route, or finish with an earlier take."
    # Validate every actor-visible optional call via the shared context validator.
    first_path = evidence.get("first")
    raw_draft_call = (None if isinstance(first_path, str) and os.path.realpath(first_path) == os.path.realpath(take["video"])
                      else evidence.get("draft_call"))
    checked, saved_calls, rejected_calls = recipe_context.validated_calls(
        box, source=source, video=take["video"], pre_overlay=pre_overlay, interval=span_interval, job=opened["root"],
        pre_overlay_export=pre_export, retouch=evidence.get("retouch_call"),
        repair=evidence.get("repair_call"), draft=raw_draft_call, inspect=evidence.get("inspect_call"),
    )
    slot_names = (("pre_overlay_export", "pre_overlay_export_call"), ("retouch", "retouch_call"),
                  ("repair", "repair_call"), ("draft", "draft_call"), ("inspect", "inspect_call"))
    valid_calls = {field: checked[slot] for slot, field in slot_names if slot in checked}
    optional_tips = {k: evidence[k] for k in ("unresolved_tip", "stack_tip", "crossing_tip", "draft_tip") if evidence.get(k)}
    if "stack_tip" in optional_tips and evidence.get("composite_call"):
        optional_tips.pop("stack_tip", None)
    if "unresolved_tip" in optional_tips and not (valid_calls.get("repair_call") or result.get("unresolved")):
        optional_tips.pop("unresolved_tip", None)
    if "draft" in rejected_calls:
        optional_tips["draft_tip"] = layers.DRAFT_FALLBACK_TIP
    elif "draft_tip" in optional_tips and not (
        valid_calls.get("draft_call")
        or (isinstance(first_path, str) and os.path.realpath(first_path) != os.path.realpath(take["video"]))
    ):
        optional_tips.pop("draft_tip", None)
    if draft_path and os.path.realpath(draft_path) != os.path.realpath(take["video"]):
        if "draft_tip" in optional_tips:
            take_ref = f"finish_args belongs to {tname}." if delivered_ok else f"finish(final_run={tname!r}) delivers {tname}."
            optional_tips["draft_tip"] = (
                optional_tips["draft_tip"]
                .replace("first is ", "files.draft (remove_by_layers.first) is ", 1)
                .replace("finish_args and export_call belong to take.", take_ref)
            )
        else:
            optional_tips["draft_tip"] = "files.draft is an intermediate preview with no delivery action."
    need_selection_help = bool(
        keep or foreground or restored_front
        or (isinstance(repair_support, dict) and (
            (repair_support.get("held_inside") or 0) > 0
            or repair_support.get("available") == 0
            or repair_support.get("status") not in (None, "ok")
        ))
    )
    pre_overlay_sheet = (
        review._attach_pre_overlay_comparison(
            box, take_saved, source=source, pre_overlay=pre_overlay, video=take["video"],
            interval=span_interval, pre_export_call=valid_calls["pre_overlay_export_call"],
            pre_export_saved=saved_calls.get("pre_overlay_export"),
            extra_seen=(seen.get("sheet"), ((rev_info or {}).get("sheet") or {}).get("path")),
        )
        if "pre_overlay_export_call" in valid_calls and not self_review else None
    )
    selection_help = (
        review.PRE_OVERLAY_SELECTION_HELP if pre_overlay_sheet
        else review.SELECTION_HELP if need_selection_help
        else None
    )
    return dict(
        take=tname, **({"on": take["on"]} if take["on"] else {}), edit=action,
        **({"finish_args": {"final_run": tname}} if delivered_ok else {}),
        **({"how": {**settled, "route": route}} if words else {}),
        **({"detector_query": detector_query} if detector_query else {}),
        **({"drawings": drawings_summary} if drawings_summary else {}),
        **({"foreground_restored": restored_front} if restored_front else {}),
        **valid_calls, **optional_tips,
        look=takes.look(result.get("look")),
        **({"review": rev_info} if rev_info else {}),
        **({"repair_support": repair_support} if repair_support else {}),
        **({"selection_help": selection_help} if selection_help else {}),
        **({"same_as": same_as} if same_as else {}),
        **({k: evidence[k] for k in ("tries", "behind_seen") if evidence.get(k)}), **_left(result),
        **({"warnings": warnings} if warnings else {}),
        **({"error": exported["error"]} if exported.get("error") else {}),
        **({"export_review": export_review} if export_review is not None else {}),
        **seen, **({"fixes": flagged} if flagged else {}),
        files=dict(video=take["video"], source=source, **({"job": take["job"]} if take.get("job") else {}),
                   **({"passes": pass_jobs} if pass_jobs else {}),
                   **({"draft": draft_path} if draft_path else {}),
                   **({"pre_overlay": pre_overlay} if pre_overlay else {}),
                   **({"masks": result["masks"]} if isinstance(result.get("masks"), str) else {})),
        note=note)


def _left(result):
    """What a removal filled and did not draw, for a caller who looks."""
    left = result.get("unresolved")
    if not left:
        return {}
    said = "filled with a blur of what is round it" + (": a drawing was made and showed something else there" if result.get("drawings") else "")
    return {"unresolved": {"share_of_its_place_in_no_frame": left["share_of_hole"], "there": said,
                           **({"masks": left["unknown_masks"]} if left.get("unknown_masks") else {})}}


def _made_by(made, action, route, how):
    """The way and settings the kept take was really made by, where the call left them to the tool."""
    args = made.call["args"]
    route = next((t["route"] for t in made.tries or () if t.get("id") == made.id and t.get("route")), route)
    if action in APPEARANCE and made.call.get("tool") == "restyle_by_draft":
        route = "draft"
    if route and "route" in how:
        how = {**how, "route": route}
    if action == "remove":
        how = {**how, "draw": made.id in [d["video"] for d in (made.checks or {}).get("drawings") or ()]} if route == "layers" else how
    elif route == "draft":
        how = {**how, "select": args.get("select", "all")} if action == "recolor" else how
    return route, how


def _stage_files(box, source, kept):
    """Return validated inspect-only prior stage files (draft path, repair pass IDs) proved by the selected chain."""
    calls = kept.get("calls") if isinstance(kept, dict) else None
    if not isinstance(calls, list) or kept.get("source") != source:
        return None, []
    from freedirector import agent
    roots = agent.named_roots(box.session.dir)
    safe_file = lambda p: (isinstance(p, str) and not os.path.islink(p) and os.path.isfile(p)
                           and agent.inside(p, roots) and agent.inside(os.path.realpath(p), roots))

    raw_draft = kept.get("draft")
    draft_path = raw_draft if (safe_file(raw_draft) and any(
        isinstance(c, dict) and c.get("tool") == "draft_tint" and c.get("draft") == raw_draft
        and (c.get("arguments") or {}).get("source") == source for c in calls
    )) else layers.traced_layer_draft(source, kept, roots=roots)

    valid_sources = {source}
    if draft_path:
        for c in calls:
            jid = c.get("job") if isinstance(c, dict) and c.get("tool") == "import_video" else None
            if (isinstance(jid, str) and client.ID.fullmatch(jid)
                    and (c.get("arguments") or {}).get("path") == draft_path):
                imp = (client.record(jid) or {}).get("job") or {}
                if jid == source or imp.get("noise_from") == source or imp.get("audio_from") == source:
                    valid_sources.add(jid)

    sess_jobs = box.session.jobs if isinstance(getattr(box.session, "jobs", None), list) else None
    traced_repairs = {c.get("job") for c in calls if isinstance(c, dict) and c.get("tool") == "repair"}
    pass_jobs = []
    for jid in (kept.get("passes") or ()):
        if not (isinstance(jid, str) and client.ID.fullmatch(jid) and jid in traced_repairs and jid not in pass_jobs):
            continue
        if sess_jobs is not None and jid not in sess_jobs:
            continue
        rec, vid = client.record(jid), client.video(jid)
        if not (isinstance(rec, dict) and safe_file(vid) and (rec.get("job") or {}).get("source") in valid_sources):
            continue
        valid_sources.add(jid)
        pass_jobs.append(jid)
    return draft_path, (pass_jobs if len(pass_jobs) > 1 else [])


def _bind_final_look(box, action, source, query, target, made, result, evidence, video_path, span_interval,
                     opened_frames, *, self_review=False):
    """Ensure result['look'] describes the actual final full-grid candidate after finish_edit and overlays."""
    from freedirector.harness.verification import observations
    from freedirector.video_agent.workflow import review
    from freedirector.video_agent.recipes import context as recipe_context

    canvas, avail = recipe_context._record_info(source)
    vbox = observations.visible_box_of(source, canvas) if canvas else None
    src_video = review._source_video(source)
    interval = span_interval
    if interval is None and isinstance(opened_frames, int) and opened_frames > 0:
        interval = [0, min(opened_frames, avail) if isinstance(avail, int) and avail > 0 else opened_frames]
    elif interval is None and isinstance(avail, int) and avail > 0:
        interval = [0, avail]

    prior = result.get("look")
    if prior is None and (made.call or {}).get("tool") == "remove_by_layers" and not result.get("pre_overlay"):
        return
    if isinstance(prior, dict) and prior:
        if src_video and observations.provenance_matches(
            prior.get("observations"), source=source, source_video=src_video, video=video_path,
            canvas=canvas, visible_box=vbox, interval=interval, require_complete=False,
        ):
            if prior["observations"].get("complete") is not True and prior.get("met") is True:
                result["look"] = {**prior, "met": None}
            return
        prior_obs = prior.get("observations") if isinstance(prior.get("observations"), dict) else {}
        raw_summary = {k: v for k, v in (("met", prior.get("met")), ("score", prior.get("score")),
                                         ("peak", prior_obs.get("peak"))) if v is not None}
        if raw_summary:
            evidence["raw_look"] = raw_summary
        result.pop("look", None)

    if self_review:
        return  # Never report a draft's evidence as the final candidate's.

    def _fail(reason, prefix, why):
        lo, exp = (interval[0], interval[1] - interval[0]) if interval else (0, 0)
        result["look"] = {
            "check": "place" if action == "remove" else "change", "met": None, "score": 0.0, "p": {}, "why": why,
            "observations": observations.unavailable(reason, expected=exp, canvas=canvas, visible_box=vbox, frame_offset=lo),
        }
        result.setdefault("warnings", []).append(f"{prefix}: {why}")

    if not src_video:
        return _fail("missing_source_video", "Final look unavailable",
                     "Source video is unavailable for final verification.")
    if (not isinstance(video_path, str) or os.path.islink(video_path) or not os.path.isfile(video_path)
            or not review.owner_ok(box, video_path, source, require_program=False)
            or (canvas is not None and review.video_dimensions(video_path) != (canvas[0], canvas[1]))):
        return _fail("unauthorized_candidate", "Final look skipped",
                     "Final candidate failed authorization or full-grid check.")

    a = (made.call or {}).get("args") or {}
    change = a.get("change") or action
    phrase_arg = None if change == "remove" else (a.get("expect") or a.get("phrase") or target)
    check_args = {
        "source": source, "edited": video_path, "change": change,
        "words": a.get("words") or a.get("query") or query,
        "beside": change == "replace",
        **({"phrase": phrase_arg} if phrase_arg else {}),
        **({k: a[k] for k in ("query", "at", "shots") if a.get(k)}),
        **({"interval": list(span_interval)} if span_interval else {}),
    }
    try:
        checked = box.bound("check_edit", check_args, False)
    except (ToolError, ValueError, OSError) as error:
        return _fail("final_check_failed", "Final look failed", str(error))
    if not isinstance(checked, dict) or checked.get("error"):
        return _fail("final_check_failed", "Final look failed",
                     str((checked or {}).get("error") or "check_edit returned no result"))
    final_look = {k: v for k, v in checked.items() if k not in ("source", "edited")}
    obs = final_look.get("observations")
    if not observations.provenance_matches(
        obs, source=source, source_video=src_video, video=video_path,
        canvas=canvas, visible_box=vbox, interval=interval, require_complete=False,
    ):
        return _fail("stale_final_check", "Final look rejected",
                     "Final check observations missing or did not match the authorized candidate.")
    if obs.get("complete") is not True and final_look.get("met") is True:
        final_look = {**final_look, "met": None}
    result["look"] = final_look


def _finished(box, delivery):
    """The finished video a delivery is of."""
    return box.handles.read(delivery["reuse"])["value"]["layer_video"]


def deliver(box, take):
    """A take's delivery: its finished frames with the source's timing and sound, once."""
    call = take["delivery"]
    out = box.call("tool_call", call)
    path = ((out.get("views") or {}).get("edited") or {}).get("path")
    if path and not out.get("error"):
        box.takes.write({**box.takes.read(take["take"]), "delivered": path})
    return out
