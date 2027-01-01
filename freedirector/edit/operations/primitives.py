# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The primitives: each makes one render or one chain and returns its Run (or, with dry_run=True, a Preview of its
masks that no render cap counts): kinds' Edits in one branch pass (render_edits; finish makes a probe's pass, render
a Preview, refill a replacement's second pass), a Region redrawn (redraw), latent operations composed (compose), one
region repaired (fix), a clip cut and put back (clip, insert), a FlowEdit look or effect (render_flowedit), and the
chains on a clip from outside (restyle_by_repair, restyle_by_draft, remove_by_repair, remove_by_layers, composite,
finish_edit). A render's check gives its met, and its next_try is the step its recipe or ladder selects
(freedirector/harness/rendering/kinds.py, ladders.py), named, never taken: the edits in words (planning/actions.py) ground, reword, route and
take tries. A run whose check fails shows the take's frames above its own at the edit's seconds. Each kind's docstring
takes its latent part from its recipe, so it says what the code does."""
import dataclasses
import functools
import operator
import os
import re

from freedirector.edit.operations import ops
from freedirector.edit.execution import session
from freedirector.edit.planning.intents import points
from freedirector.edit.region import Region
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Preview, Run, Take, Video, corners, job_of, span
from freedirector.edit.execution.calls import call
from freedirector.harness.composition import chains
from freedirector.harness import client
from freedirector.harness.targeting import grounding
from freedirector.harness.rendering import kinds, ladders

LOOK_LATENT = ("from the entry step each step draws fresh noise, puts the source and the edit at that same noise, and "
               "moves the edit by the model's prediction under the new prompt less its prediction under the old one, "
               "in the object's own cells only (an effect's grown a cell and joined to its trail): what the two prompts "
               "share, its shape and motion, cancels out, and every other cell and the sound stay the source's")
REDRAW_LATENT = ("at the entry step the region's cells get noise (the take's own with seed take, else fresh) and are "
                 "re-rendered from there under the prompt, the pull words drawn into the region and the push words "
                 "out of it; every other cell is held on the source")
FIX_LATENT = ("the run's final latent is noised back to the entry step with its own noise (or fresh noise in the "
              "region: seed) and denoised to the end; only the region is re-rendered, every other cell held on the "
              "run at every step: 5-6 smooth a seam, 3-4 redraw what the region holds")


def documented(kind=None, latent=None):
    """Fill a docstring's {latent}, {knobs} and {tries}: from the kind's recipe, or the latent text given."""
    def fill(fn):
        doc = fn.__doc__
        if kind:
            recipe = kinds.KINDS[kind]
            tries = "; ".join(f"{kinds.said(change)} ({failure})" for change, failure in recipe.tries)
            doc = doc.replace("{latent}", recipe.latent).replace("{tries}", tries)
            doc = doc.replace("{knobs}", kinds.said(kinds.knob_values(kind, kinds.settings(kind))))
        fn.__doc__ = doc.replace("{latent}", latent) if latent else doc
        return fn
    return fill


def video_of(video):
    """A Video from a Video or a job id."""
    if isinstance(video, Video):
        return video
    from freedirector.edit.operations.see import open_take
    return open_take(video)


def _start(action, edits):
    """The earliest entry step of the edits, their knobs checked against their kinds."""
    try:
        return min(kinds.settings(e.kind, **e.knobs)["start"] for e in edits)
    except ValueError as e:
        raise EditError(f"{action}: {e}") from None


def _tool(name, args, dry_run):
    """freedirector.edit.tool, the one rule for a session's renders: refused past its cap, counted once queued, failed or
    not, as the code's own tool() and job() are."""
    from freedirector.edit import tool              # not at the top: freedirector.edit imports this module
    return tool(name, args, dry_run=dry_run)


def _submit(action, tool, video, args, edits=(), name=None, probe=False, dry_run=False, carried=None):
    """Run the harness's `tool` on `args` under the session's rules (_tool): a Preview for a dry run, else the Run."""
    dry = dry_run or session.current().dry_run
    args = {k: v for k, v in args.items() if v is not None}
    if session.current().autonomous and tool in ("branch", "flowedit") and not dry:
        # High-level actions rely on the verdict for their retry policy; raw tool() is editor-led.
        args.setdefault("verify", True)
    res = _tool(tool, args, dry)
    made = {"tool": tool, "args": args, "video": video, "edits": tuple(edits), "action": action,
            "name": name or (edits[0].name if len(edits) == 1 else None), "probe": probe}
    return _preview(res, made) if dry else _run(res, made, carried)


def _preview(res, made):
    """The Preview of a dry run: each edit's mask (its overlay shown) and the warnings."""
    s = session.current()
    masks = {n: k["mask"] for n, k in (res.get("kinds") or {}).items() if k.get("mask")}
    if not masks and res.get("mask_size"):
        masks = {made["name"] or made["action"]: res["mask_size"]}
    for mask in masks.values():
        if isinstance(mask, dict) and mask.get("overlay"):
            s.show(mask["overlay"])
    return Preview(made["action"], job_of(made["video"]), masks, tuple(w["message"] for w in res.get("warnings", [])),
                   call=made)


def _previews(job, name):
    """A probe's preview sheets of edit `name`, in step order."""
    d = client.job_dir(job)
    if not os.path.isdir(d):
        return []
    found = sorted((int(m.group(1)), f) for f in os.listdir(d)
                   if (m := re.fullmatch(rf"preview_s(\d+)_{re.escape(name)}\.png", f)))
    return [os.path.join(d, f) for _, f in found]


def _next(edit, info, check=None):
    """An edit's next try: its recipe's; for a new look that held while its object's motion was not followed, one
    entry step later (kinds.later_entry), the knobs it has kept."""
    nxt = info.get("next")
    if check and kinds.motion_lost(check):
        nxt = kinds.later_entry(info.get("settings", {}).get("start", 1), check["motion"])
    return {"knobs": {**edit.knobs, **nxt["change"]}, "for": nxt["for"]} if nxt else None


def _run(res, made, carried=None):
    """The Run of a render: its check (one edit's, or each edit's for a batch), the recipe's next try, the warnings;
    a probe's last previews shown, and a failed check's frames beside the take's."""
    s = session.current()
    job, video, edits, args = res.get("job"), made["video"], made["edits"], made["args"]
    checks = {**(carried or {}), **(res.get("checks") or {})}
    info = res.get("kinds") or {}
    knobs = {e.name: kinds.knob_values(info[e.name]["kind"], info[e.name]["settings"]) if info.get(e.name, {}).get(
        "settings") else dict(e.knobs) for e in edits}
    if len(edits) != 1 and edits:
        mets = [checks.get(e.name, {}).get("met") for e in edits]
        met = False if False in mets else True if all(m is True for m in mets) else None
        nexts = {e.name: _next(e, info.get(e.name, {}), checks.get(e.name)) for e in edits
                 if checks.get(e.name, {}).get("met") is False}
        check, next_try = {e.name: checks.get(e.name, {}) for e in edits}, {n: v for n, v in nexts.items() if v} or None
    elif made["tool"] == "flowedit":
        check = checks.get(made["name"], {})
        met, knobs = check.get("met"), {"entry": args.get("start", 1), "seed": args.get("seed", 1),
                                        "strength": args.get("strength") or 0}
        next_try = look_next(check, knobs) if met is False and args["edits"][0]["kind"] == "look" else None
    else:
        check = checks.get(made["name"], {}) if made["name"] else {}
        met = check.get("met")
        next_try = _next(edits[0], info.get(edits[0].name, {}), check) if edits and met is not True else None
        knobs = knobs.get(edits[0].name, {}) if edits else {k: args[k] for k in ("start", "seed") if k in args}
    names = [e["name"] for e in args.get("edits") or [] if isinstance(e, dict) and "name" in e]
    previews = [p for n in names for p in _previews(job, n)[-1:]] if made["probe"] else []
    for path in previews:
        s.show(path)
    run = Run(id=job, prompt=args.get("prompt") or video.prompt, shots=video.shots, seconds=video.seconds,
              width=video.width, height=video.height, fps=video.fps, source=video.id, action=made["action"],
              knobs=knobs, met=met, checks=check, next_try=next_try,
              warnings=tuple(w["message"] for w in res.get("warnings", [])), probe=made["probe"],
              previews=tuple(previews), edits=edits, call=made)
    if met is False and not made["probe"]:
        _show_failure(run, edits, args)
    return run


def _show_failure(run, edits, args):
    """The take's frames above the run's at three seconds of the failed edits, so the failure can be seen."""
    from freedirector.edit.operations.see import show
    when = [e.request["time"] for e in edits if e.request.get("time")] or [args.get("time") or [0, run.seconds]]
    t0, t1 = min(w[0] for w in when), max(w[1] for w in when)
    show(run, [round(t0 + (t1 - t0) * k / 4, 3) for k in (1, 2, 3)], ref=run.source)


def render_edits(action, video, edits, prompt, probe, dry_run, carried=None, resume=None):
    """Render kinds' Edits, each in the detector's words with its points, in one branch pass (a probe: stopped two
    steps after the earliest entry, previews at the two steps before; resume: (the run to go on from, its edits
    replayed as it made them, their checks carried))."""
    start = _start(action, edits)
    entries = [e.entry(video) for e in edits]
    edits = [dataclasses.replace(e, request={**e.request, "time": entry["time"]}) for e, entry in zip(edits, entries)]
    args = {"source": video.id, "edits": entries, "prompt": prompt, "keep_audio": True}
    replayed = []
    if resume:
        run, replayed = resume
        args.update(resume_from=run.id, start=start, edits=[{"name": e.name, "replay": True} for e in replayed] +
                    entries)
    if probe:
        stop = max(start + 2, 4)
        args.update(stop=stop, preview_at=[stop - 2, stop - 1])
    return _submit(action, "branch", video, args, list(replayed) + edits, probe=probe, dry_run=dry_run,
                   carried=carried)


def partial(out, left):
    """A run not met while its edits in words leave shots unedited where their object was found (left: actions'
    {"edit", "shot", "why"}), each said in its warnings and kept in run.unedited, a refilled run's first pass too; a
    Preview says them and keeps them for its render. A preview's render, a probe's finish and a refill go on from
    what they were made from, so they keep its shots unedited."""
    if not left or not isinstance(out, (Run, Preview)):
        return out
    left = tuple({(u["edit"], u["shot"]): u for u in tuple(out.unedited) + tuple(left)}.values())
    said = tuple(f"{u['edit']}: shot {u['shot']} is left unedited ({u['why']}): pick and confirm it there (ground "
                 "with judge=\"agent\") and call again on the Grounded, or ground it with when= the shots it is in if "
                 "it is not in that one" for u in left)
    warnings = tuple(dict.fromkeys(tuple(out.warnings) + said))
    if isinstance(out, Preview):
        return dataclasses.replace(out, warnings=warnings, unedited=left)
    first = out.call.get("first")
    call = {**out.call, "first": partial(first, left)} if first else out.call
    return dataclasses.replace(out, met=False, unedited=left, warnings=warnings, call=call)


REFILL_AT = 4           # the step a replacement's second pass resumes at: the new object's shape set, its detail not


def refilled(first, name, query=None, entry=REFILL_AT, seed="take", push_strength=-3.0):
    """The replacement `name` of a first pass refilled from step `entry` (_refill), the first's id, notes and tries in
    its own; or, when the refill cannot follow it (_unrefilled), the first pass as it is, said why."""
    why = _unrefilled(first, name, query, entry)
    if why:
        return dataclasses.replace(first, warnings=first.warnings + (f"{first.id}: not refilled: {why}",))
    second = _refill(first, name, query, entry, seed, push_strength, False)
    said = f"{first.id}: the first pass; refilled from step {entry} in {second.id}"
    return dataclasses.replace(second, warnings=tuple(dict.fromkeys(first.warnings + second.warnings + (said,))),
                               tries=first.tries)


def _unrefilled(first, name, query=None, entry=REFILL_AT):
    """Why the replacement `name` of a first pass is kept as it is, not refilled from step `entry`, else None: it entered at or after that step, it pulls nothing, the session has no render left, or the new
    object is not found in it by the refill's query, by default the old one's words (another kind: the refill would
    fill it away; refill(run, query=...) names it)."""
    s = session.current()
    own = first.knobs.get(name, {}) if len(first.edits) > 1 else first.knobs
    if own.get("entry", 1) >= entry:
        return f"it entered at step {own.get('entry', 1)}, not before the refill's {entry}"
    if own.get("pull_strength", 3) <= 0:
        return "its pull_strength pulls nothing into the new object's cells"
    if s.max_renders and len(s.renders) >= s.max_renders:
        return "the session's renders are spent"
    r = next(e for e in first.edits if e.name == name).request
    word = query or r["query"]
    if not call("make_mask", {"source": first.id, "mask": _found(r, word, first).spec,
                              "overlay": False}).get("coverage", {}).get("max"):
        return f"no {word!r} is found in it (a new kind of object: refill(run, query=...) names it)"
    return None


def _found(request, word, video=None):
    """The cells `word` finds at a replacement's points in each of its shots, its protect left out, in `video`'s frames
    (a render's) or the take's: one Region for the refill and for the check that it can follow (_unrefilled), so both
    find the same cells from one segmentation."""
    at, held = points(request.get("at")) or [], tuple(request.get("protect") or ())
    parts = [Region.object(word, w, at=next((p for p in at if w[0] <= p[2] <= w[1]), None), protect=held, video=video)
             for w in request.get("shots") or [request["time"]]]
    return functools.reduce(operator.or_, parts)


def refill(run, edit=None, query=None, entry=REFILL_AT, seed="take", push_strength=-3.0, dry_run=False):
    """The second pass of a replacement (replace makes it by default). The first pass
    redrew the box round the old object from step 1, and the new object took its own shape and size there; where it
    is smaller, the old object's cells it left were drawn from the prompt. This pass resumes that run at step `entry`: the replacement goes on in exactly the new
    object's cells, found in the run's frames at the old object's points; the old object's cells it does not cover
    take the background, copied by kNN from beyond both objects on the take's own noise, the new object's words pushed
    out; every other cell of the box is the take's again, and the run's other edits are replayed.

    Args:
        run: a Run of replace, or of a batch holding a replacement.
        edit: the replacement's name in a batch (default its one replacement).
        query: the new object as the detector finds it in the run (default the old object's words: a toy dinosaur is
            a "dinosaur", a taxi a "car").
        entry: the step it resumes at (default 4: the new object's shape is set, its detail is not).
        seed: the noise of the refilled cells: "take" (the take's own) or a number.
        push_strength: how hard the new object's words are pushed out of the refilled cells (below 0).
        dry_run: build and show its masks, render nothing.

    Returns:
        Run, the replacement checked as the first pass was (its look, and more people than the take), and not met
        while the first pass left shots unedited (run.unedited).

    Example:
        >>> run = batch(take, [Edit.remove("person", at=runner), Edit.replace("dinosaur", toy, when, rgb=lime)])
        >>> run = refill(run, edit="replace")
    """
    return _refill(run, edit, query, entry, seed, push_strength, dry_run)


def _refill(run, edit, query, entry, seed, push_strength, dry_run):
    replaced = [e for e in run.edits if e.kind in ("replace", "replace_shape")] if isinstance(run, Run) else []
    if not replaced:
        raise EditError("refill: give a Run of replace, or of a batch holding a replacement")
    e = next((x for x in replaced if x.name == edit), None) if edit else replaced[0] if len(replaced) == 1 else None
    if e is None:
        raise EditError(f"refill: name the replacement (edit=), one of {[x.name for x in replaced]}")
    take, r = Take(run.source, run.prompt, run.shots, run.seconds, run.width, run.height, run.fps), e.request
    own = run.knobs.get(e.name, {}) if len(run.edits) > 1 else run.knobs
    if entry <= own.get("entry", 1):
        raise EditError(f"refill: entry {entry} is not after the replacement's own entry step {own.get('entry', 1)}")
    if own.get("pull_strength", 3.0) <= 0:
        raise EditError("refill: the replacement's pull_strength pulls nothing: the second pass pulls its words into "
                        "the new object's cells")
    shots = r.get("shots") or [r["time"]]
    old, new = _found(r, r["query"]), _found(r, query or r["query"], run)
    when, gap = [shots[0][0], shots[-1][1]], old - new
    kept = ops.Pass(new, when, steer=(ops.pull(r["phrase"], own.get("pull_strength", 3.0)),),
                    entry=own.get("entry", 1), feather=0)
    filled = ops.Pass(gap, when, ops=(ops.Fill(gap, "knn", seed, exclude=old | new),),
                      steer=(ops.push(r["phrase"], push_strength),), entry=entry, feather=0)
    others = [x for x in run.edits if x.name != e.name]
    args = {"source": take.id, "prompt": run.prompt, "keep_audio": True, "resume_from": run.id, "start": entry,
            "edits": [{"name": x.name, "replay": True} for x in others] + [kept.edit(e.name),
                                                                          filled.edit(f"{e.name}_refill")],
            "check": {e.name: e.entry(take)}}
    out = _submit("refill", "branch", take, args, run.edits, dry_run=dry_run,
                  carried={x.name: run.checks.get(x.name, {}) for x in others} if others else None)
    if isinstance(out, Run):
        how = {"edit": e.name, "query": query, "entry": entry, "seed": seed, "push_strength": push_strength}
        late = tuple(w for w in out.warnings if not w.startswith("the remove op"))   # its fill is a small gap's, late
        out = dataclasses.replace(out, warnings=late, call={**out.call, "first": run, "refill": how})
    return partial(out, run.unedited)


def finish(probe):
    """The pass of a probe: the same edits, on from the step the probe stopped at, on its state.

    Args:
        probe: a Run made with probe=True.

    Returns:
        Run, checked on its finished frames, and not met while the probe left shots unedited (run.unedited).

    Example:
        >>> p = remove(take, "person", at=runner, prompt=prompt, probe=True)
        >>> run = finish(p)                        # or p.finish()
    """
    if not probe.probe:
        raise EditError(f"finish: {probe.id} is not a probe (made with probe=True)")
    args = {k: v for k, v in probe.call["args"].items() if k not in ("stop", "preview_at")}
    args.update(resume_from=probe.id, start=probe.call["args"]["stop"])
    return partial(_submit(probe.action, "branch", probe.call["video"], args, probe.edits), probe.unedited)


def render(preview):
    """Make what a Preview showed.

    Args:
        preview: a Preview (an action called with dry_run=True).

    Returns:
        Run, checked as the action's would be, and not met while the shots the Preview names stay unedited.

    Example:
        >>> p = mirror(take, "man. woman. yellow raincoat.", take.shot(1), group=True, dry_run=True)
        >>> run = p.render()                        # its mask looked right
    """
    c = preview.call
    if c["tool"] in ("place_reference", "edit_region"):
        from freedirector.edit.operations.film import _film
        return _film(c["video"], c["args"], False, c["tool"])
    if c["tool"] in ("remove_by_layers", "restyle_by_draft"):
        run = chain_run(c["action"], c["tool"], c["video"], c["args"], "take", False)
        if c["tool"] == "restyle_by_draft":
            run = draft_checked(run, c["args"]["start"])
        return partial(run, preview.unedited)
    return partial(_submit(c["action"], c["tool"], c["video"], c["args"], c["edits"], c["name"], c["probe"]),
                   preview.unedited)


def render_flowedit(action, video, edit, prompt, source_prompt, entry, seed, strength, name, dry_run):
    """One FlowEdit render of a look or an effect: its Edit's entry (in the detector's words, with its points) under
    the prompt, from step `entry`, a look's strength above 0 blending in its replacement's redraw."""
    args = {"source": video.id, "edits": [edit.entry(video)], "prompt": prompt, "source_prompt": source_prompt,
            "start": entry, "seed": seed, "strength": strength or None}
    return _submit(action, "flowedit", video, args, name=name, dry_run=dry_run)


def colour(words):
    """Qwen3-VL's main colour of `words`, and the note that says it was painted."""
    rgb = call("colour", {"words": words})["rgb"]
    return rgb, f"painted {rgb} first: Qwen3-VL's main colour of {words!r}"


REPLACED = 2                # where the replacement of the same shape stands among a look's strengths, past 1
FAILED = {ladders.NOT_TAKEN: {"met": False, "look_met": False},           # a look's two failures as a check shows them
          ladders.MOTION_LOST: {"met": False, "look_met": True, "motion": {"met": False}}}


def look_walk(tried):
    """The next try of a look from its tries so far [(strength, entry, look held, motion followed)]: (strength, entry,
    the rung of its ladder it takes), the step FlowEdit's ladder picks (ladders.step, in the table's order): while no
    look took, from the last try (an entry earlier, to 1: an earlier entry changes more of the object; then a strength
    up; past 1, REPLACED, the ladder's replacement of the same shape); once one took without its object's motion, from
    the weakest strength that took at its latest entry (an entry later, to kinds.LATEST_FOLLOWED). The strength is the
    look's knob and the entry, the noise level, the motion's: a strength lowered for the motion blends FlowEdit's
    object into the replacement's. Settings are ordered by strength, then by entry the other way round (a later entry keeps more of the
    take), and the next is never one tried, nor at or under a setting whose look did not take, nor at or over one that
    broke the motion; None when nothing is left."""
    order = lambda w, e: (w, -e)
    took = [(x, y) for x, y, h, _ in tried if h]
    if took:
        top = min(x for x, _ in took)
        now, failed = {"strength": top, "entry": max(y for x, y in took if x == top)}, ladders.MOTION_LOST
    else:
        now, failed = {"strength": tried[-1][0], "entry": tried[-1][1]}, ladders.NOT_TAKEN
    chosen = ladders.step("flowedit", FAILED[failed], now)
    if chosen:
        r, value = chosen
        now = {**now, r.knob: value}
        nxt = (now["strength"], now["entry"], r)
    else:
        nxt = None if took else (REPLACED, 1, ladders.rung("flowedit", "route", "replace"))
    low = [order(x, y) for x, y, h, _ in tried if not h]
    high = [order(x, y) for x, y, h, kept in tried if h and kept is False]
    if (nxt is None or nxt[:2] in [t[:2] for t in tried] or low and order(*nxt[:2]) <= max(low)
            or high and order(*nxt[:2]) >= min(high)):
        return None
    return nxt


def look_try(check, knobs):
    """A look's flowedit run among its tries, from its check and knobs: (strength, entry, look held, motion
    followed)."""
    return (knobs["strength"], knobs["entry"], bool(check.get("look_met", check.get("met"))),
            (check.get("motion") or {}).get("met"))


def look_failure(check):
    """Why a look's run is tried again, in words."""
    if kinds.motion_lost(check):
        return f"the look held but its object's motion was not followed ({kinds.followed(check['motion'])})"
    return "the new look did not take"


def look_next(check, knobs, tried=None):
    """A look's flowedit run's next try (look_walk from the tries given, by default it alone): its knobs and the
    failure they answer, in the words of the rung it takes; None when none is left, and past strength 1, where restyle
    in words goes on to a replacement of the same shape."""
    nxt = look_walk(tried or [look_try(check, knobs)])
    if nxt is None or nxt[0] > 1:
        return None
    w, e, r = nxt
    return {"knobs": {**knobs, "strength": w, "entry": e}, "for": f"{look_failure(check)}: {r.does}"}


def flowedit_again(run, **knobs):
    """A flowedit run made again with other knobs (entry, seed, strength, rgb; at a strength above 0 its look is
    painted rgb first, by default Qwen3-VL's colour of its phrase): the run's own call, its object, prompt and protect
    as grounded and worded for it, with no new grounding or rewording; and Qwen3-VL's colour said when it was asked."""
    unknown = sorted(set(knobs) - {"entry", "seed", "strength", "rgb"})
    if unknown:
        raise EditError(f"retry: a {run.action} run takes entry, seed, strength and rgb, not {unknown}")
    c, now = run.call, {**run.knobs, **knobs}
    look, said = dict(c["args"]["edits"][0]), None
    if knobs.get("rgb") is not None:
        look["rgb"] = list(knobs["rgb"])
    if now["strength"] and "rgb" not in look:
        rgb, said = colour(look["phrase"])
        look["rgb"] = rgb
    args = {**c["args"], "edits": [look], "start": now["entry"], "seed": now["seed"], "strength": now["strength"] or None}
    again = _submit(c["action"], "flowedit", c["video"], args, name=c["name"])
    return dataclasses.replace(again, warnings=again.warnings + (said,)) if said else again


def _region(region, when=None):
    """A Region's spec, from a Region, a Box or [x0, y0, x1, y1]."""
    return (region if isinstance(region, Region) else Region.box(region, when)).spec


@documented(latent=REDRAW_LATENT)
def redraw(video, region, when, prompt=None, entry=1, seed="take", pull=None, pull_strength=3.0, push=(),
           push_strength=-2.0, probe=False, dry_run=False, name="redraw"):
    """Re-render a region the code builds, from a step, under the prompt: the edit a recipe leaves to the code.

    In the latent: {latent}.

    Args:
        video: the Take (or a Run) to edit.
        region: a Region (Region.object, Region.box, combined with |, &, -, grown, shifted), a Box or [x0, y0, x1, y1].
        when: its shot or [t0, t1].
        prompt: the take's prompt with the region's words changed (reword).
        entry: the step it enters at: 1 redraws the most, 3-4 keep the take's layout.
        seed: "take" (the take's own noise) or a number (fresh noise in the region).
        pull: the prompt's words drawn into the region, at pull_strength.
        push: the prompt's words pushed out of it, at push_strength.
        probe, dry_run, name: as remove.

    Returns:
        Run (no check of its own: show, ask and compare).

    Example:
        >>> band = Region.object("man. woman.", take.shot(2), every=True).grow(1) - Region.object(
        ...     "man. woman.", take.shot(2), every=True).shift(dx=0.12)
        >>> run = redraw(take, band, take.shot(2), entry=4, seed=2, push=["the couple"])
    """
    steer = ((ops.pull(pull, pull_strength),) if pull else ()) + tuple(ops.push(w, push_strength) for w in push)
    passed = ops.Pass(region, when, ops=(ops.Renoise(region, seed),), steer=steer, entry=entry)
    return _compose("redraw", video, [passed], prompt, probe, dry_run, name)


def compose(video, passes, prompt=None, probe=False, dry_run=False, name="compose"):
    """Render passes built from the latent operations, in one branch: what no action's recipe makes, or a recipe
    changed in one place (Edit.latent gives an action's Pass; pass.changed(...) changes it).

    Args:
        video: the Take (or a Run) to edit.
        passes: a Pass, or a list of them (one region each): Pass(region, when, ops=(Fill, Shift, Flip, Renoise or
            Copy values), steer=(pull(...), push(...)), entry=1, lock=Lock(), refine=Refine(...)).
        prompt: the take's prompt with the edited words changed (reword).
        probe: stop two steps after the earliest entry and show the previews.
        dry_run, name: as remove (several passes are named name1, name2, ...).

    Returns:
        Run (no check of its own: show, ask and compare).

    Example:
        >>> p = Edit.remove("person", at=runner, push=["curious bystanders"]).latent(take)
        >>> p.ops                                   # (Fill(region, method='auto', seed='take'),)
        >>> run = compose(take, p.changed(ops=(Fill(p.region, "knn", seed=2),)), prompt=prompt)
    """
    return _compose("compose", video, [passes] if isinstance(passes, ops.Pass) else list(passes), prompt, probe,
                    dry_run, name)


def _compose(action, video, passes, prompt, probe, dry_run, name):
    if not passes:
        raise EditError(f"{action}: give a Pass, or a list of them")
    video = video_of(video)
    names = [name] if len(passes) == 1 else [f"{name}{i}" for i in range(1, len(passes) + 1)]
    args = {"source": video.id, "edits": [p.edit(n) for p, n in zip(passes, names)], "prompt": prompt,
            "keep_audio": True}
    if probe:
        stop = max(min(p.entry for p in passes) + 2, 4)
        args.update(stop=stop, preview_at=[stop - 2, stop - 1])
    return _submit(action, "branch", video, args, name=name, probe=probe, dry_run=dry_run)


@documented(latent=FIX_LATENT)
def fix(video, region, when, entry=5, seed=None, prompt=None, margin=None, dry_run=False, name="fix"):
    """Re-render one region of a finished run: a seam, a smudge or something left behind.

    In the latent: {latent}.

    Args:
        video: the Run (or the Take) to fix.
        region: a Region, a Box (find's, maybe grown) or [x0, y0, x1, y1].
        when: [t0, t1]: only those seconds change (one stretch of time a call).
        entry: the step it starts from: 5-6 smooth a seam, 3-4 redraw what the region holds.
        seed: fresh noise of this seed in the region, so what was there does not come back faintly.
        prompt: the run's prompt, or one saying what the region should show (reword).
        margin: the margin seams() returned, re-rendered with it.
        dry_run, name: as remove.

    Returns:
        Run (no check of its own: show and ask, then compare with the run).

    Example:
        >>> fixed = fix(run, Box(0.42, 0.6, 0.58, 1.0, 1, 1.3), [1.0, 1.46], entry=4, seed=2)
    """
    video = video_of(video)
    args = {"source": video.id, "start": entry, "mask": _region(region), "time": span(when), "prompt": prompt,
            "renoise_seed": seed, "margin": margin, "keep_audio": True}
    return _submit("fix", "repair", video, args, name=name, dry_run=dry_run)


def _canvas(video):
    """(video frames, latent frames) of a take: a canvas of 17n + 5 frames decodes from 5n + 2 latent frames."""
    frames = round(video.seconds * video.fps)
    n = (frames - 5) // 17
    if frames != 17 * n + 5:
        raise EditError(f"{video.id}: {frames} frames is not a take's canvas (17n + 5): clip a take the model made")
    return frames, 5 * n + 2


def clip_latents(video, when):
    """[l0, l1]: the fewest latent frames a clip of `when` can take (its first at or before t0, its last at or after
    t1, l0 a multiple of 5 and 5n + 2 of them, as the clip tool takes)."""
    from freedirector.codecs import viz
    frames, lat = _canvas(video)
    t0, t1 = span(when)
    if t1 > video.seconds + 0.05:
        raise EditError(f"clip: {[t0, t1]} is not inside {video.id} (0-{video.seconds} s)")
    secs = viz.latent_seconds(frames, lat, video.fps)
    t1 = min(t1, secs[-1])                  # the last latent frame holds the take's end
    fits = [(l0, l1) for l0 in range(0, lat, 5) for l1 in range(l0 + 1, lat, 5) if secs[l0] <= t0 and secs[l1] >= t1]
    return list(min(fits, key=lambda c: c[1] - c[0]))


def clip(video, when, prompt, dry_run=False, name="clip"):
    """Cut a stretch of a take the model made into a take of its own (its stored states and all), to edit a few
    shots on their frames only; insert puts the edited clip back.

    Args:
        video: the Take (a generated take, or a branch of one).
        when: the seconds to cut (a Shot or [t0, t1]); the clip takes the fewest latent frames round them.
        prompt: the clip's own prompt: the shots it holds, timed from its start ("[Shot 1] ... [Shot 2] At 00:01.250,
            ...").
        dry_run, name: as remove.

    Returns:
        Take: the clip, its shots found anew (a Preview with dry_run).

    Example:
        >>> part = clip(take, take.shot(7), prompt=part_prompt)
        >>> run = part.remove("person", at=[0.3, 0.55, 0.5], prompt=part.reword({"Three": "Two"}, shot=1))
        >>> whole = insert(take, run)
    """
    video = video_of(video)
    made = _submit("clip", "clip", video, {"source": video.id, "latents": clip_latents(video, when), "prompt": prompt},
                   name=name, dry_run=dry_run)
    if isinstance(made, Preview):
        return made
    from freedirector.edit.operations.see import open_take
    return open_take(made.id)


def _clip_start(job, take):
    """The latent frame of `take` where the clip that `job` was made on starts, following its sources back (an
    import's: the clip whose noise it shares, open_video's noise_from)."""
    seen, at = set(), job
    while at and at not in seen:
        seen.add(at)
        made = (client.record(at) or {}).get("job", {})
        if made.get("kind") == "clip" and made.get("source") == take:
            return made["latents"][0]
        at = made.get("source") or made.get("noise_from")
    raise EditError(f"insert: {job} was not made on a clip of {take}; give at, the take's latent frame it starts at")


def insert(video, edited, at=None, dry_run=False, name="insert"):
    """Put an edited clip back into the take it was cut from, over the same latent frames (latent_edit's insert).

    Args:
        video: the take the clip was cut from.
        edited: the clip's edit (a Run on the clip, or on its import with the clip's noise, or the clip itself).
        at: the take's latent frame the clip starts at (default found from the clip the edit was made on).
        dry_run, name: as remove.

    Returns:
        Run: the take with the edit in it (its seams at the clip's ends: look, and fix one if it shows).
    """
    video, edited = video_of(video), video_of(edited)
    at = _clip_start(edited.id, video.id) if at is None else at
    return _submit("insert", "latent_edit", video,
                   {"source": video.id, "ops": [{"type": "insert", "job": edited.id, "at": at}]}, name=name,
                   dry_run=dry_run)


def chain_run(action, tool, video, args, out, dry_run):
    """A layer chain's or a finishing call: a Run whose id is the mp4 it wrote (not a take: open_video brings it in
    to edit further), its checks what the tool measured; a chain's renders (its repairs, one a seed) count against
    the session's cap as freedirector agent's tool calls count them (_tool)."""
    dry = dry_run or session.current().dry_run
    args = {k: v for k, v in args.items() if v not in (None, [], ())}
    res = _tool(tool, args, dry)
    made = {"tool": tool, "args": args, "video": video, "edits": (), "action": action, "name": action,
            "probe": False}
    if dry:
        return Preview(action, video.id, {}, call=made)
    key = out if isinstance(out, str) else next(k for k in out if res.get(k))
    return Run(id=res[key], prompt=args.get("prompt") or video.prompt, shots=video.shots, seconds=video.seconds,
               width=video.width, height=video.height, fps=video.fps, source=video.id, action=action,
               checks={k: v for k, v in res.items() if k not in (key, "calls")}, call=made)


def restyle_by_draft(video, what, rgb, into, prompt, protect=(), leave=(), also=(), select="dominant", start=4,
                     seeds=(0,), shots=None, flatten=None, guard=None, at=None, cast=None, expect=None, dry_run=False,
                     name="restyle", *, new_query=None, verify=True, finish="redraw", source_rgb=None,
                     source_near=False):
    """A clip from outside (open_video) given a new look in its subject's own place: its subject painted rgb with
    its own shading, re-rendered from step `start` under the prompt with `into` steered in, and set back into the
    clip on the subject's own pixels. For a take the model made, restyle is the simpler way.

    Args:
        video: the imported clip (or a take).
        what: the subject as it is, in the detector's words ("white robe").
        rgb: the new look's colour, [r, g, b] in 0..1.
        into: the new subject in the prompt's words, steered into its region.
        new_query: the detector's words for the edited subject during compositing (default into).
        finish: redraw both outlines (default), replace the whole old object with a new one, refine within the
            painted area, or tint with no repair.
        source_rgb: optional old hue in 0..1 for tint or refine. Leave select at its default.
        source_near: source_rgb is a colour word's value: where its hue selects little of the surface, its dominant
            colour class is painted.
        prompt: the clip's prompt with only the subject's words rewritten (reword).
        protect: what stands in front of the subject, held as it is.
        leave: parts inside its outline left as they are ("face", "hands").
        also: things of the old subject outside its outline, taken with it ("bell").
        select: paint the "dominant" colour class, "bright" highlights, "neutral" surfaces or "all" pixels. With
            redraw only these old pixels are set in.
        start: the step the repair starts from (4: the draft fixes pose and shape; 3 reshapes more and takes a new look
            more surely; 5 keeps more of the subject's own pose, motion and detail).
        seeds: the tries (0: the import's own noise); the one the detector finds surest, on the old outline, is kept.
        shots: each shot (Shot or [t0, t1]) the subject is followed in on its own.
        flatten: how far its surface is evened out before the paint, 0..1 (default 0; 0.2 folded cloth, 0.5 a smooth
            new surface over patterned clothes).
        guard: the cells the repair keeps for what is protected: "wide" (default: what stands in front and apart),
            "touch" (a garment against skin and hands) or "tight" (what sits on the subject or what it holds: the box).
        at: points on the one meant (a Box from find, [x, y, t], or ground's points): only that instance is painted
            and set in.
        cast: its reflection in water or on a floor, the cast tool's masks (tool("cast", {..., "kind":
            "reflection"}): look at its overlay first): painted, repaired and set in with it.
        expect: as restyle_by_repair's.
        verify: check appearance and motion (default True). False skips those checks and, for one seed, the
            final detection. With multiple seeds the detector still ranks the candidates.
        dry_run, name: as remove.

    Returns:
        Run: its id the clip in the new look, an mp4 (open_video brings it in to edit further); met is True when the
        new look holds (the frame alone and beside the clip's both answer yes at three times) and the subject's outline
        follows the clip's (checks["motion"]); else next_try: a step later when the look held without the motion, a
        step earlier when the look did not take (3 to 5; run.retry()); checks: each try's detector score, the share
        of frames showing it, its outline's overlap with the old and its check, and take_job. With verify=False,
        checks["not_checked"] gives the reason and both met and next_try are None.
    """
    video = video_of(video)
    args = {"source": video.id, "query": what, "rgb": list(rgb), "prompt": prompt, "phrase": into,
            "protect": list(protect), "leave": list(leave), "also": list(also), "select": select, "start": start,
            "seeds": list(seeds), "shots": [span(s) for s in shots] if shots else None, "flatten": flatten,
            "guard": guard, "at": points(at), "cast": cast, "expect": expect, "new_query": new_query, "verify": verify}
    if finish != "redraw":
        args["finish"] = finish
    if source_rgb is not None:
        args["source_rgb"] = list(source_rgb)
        if source_near:
            args["source_near"] = True
    return draft_checked(chain_run(name, "restyle_by_draft", video, args, "take", dry_run),
                         None if finish == "tint" else start)


def draft_checked(run, start):
    """A restyle_by_draft run with its check's verdict (its look and its subject's motion) as its met, its start as its
    knobs, and its next try, the step of the draft's ladder its check selects (ladders.LADDERS: a step later when the
    look held without the motion, a step earlier when the look did not take, 3 to 5)."""
    if not isinstance(run, Run):
        return run
    check, nxt = run.checks.get("check") or {}, None
    if start is None:
        return dataclasses.replace(run, met=check.get("met"), checks={**run.checks, **check})
    chosen = ladders.step("restyle_by_draft", check, {"start": start}) if check.get("met") is False else None
    if chosen:
        nxt = {"knobs": {"start": chosen[1]}, "for": f"{look_failure(check)}: {chosen[0].does}"}
    return dataclasses.replace(run, met=check.get("met"), knobs={"start": start}, checks={**run.checks, **check},
                               next_try=nxt)


def restyle_by_repair(video, what, into, prompt, start=None, pull_strength=None, protect=(), shots=None, at=None,
                      expect=None, recolour=None, dry_run=False, name="restyle", *, change=None, words=None, rgb=None,
                      flatten=None, leave=(), room=False, seed=None):
    """A subject made into something else in its own place: another animal or object, a person's costume or character
    (change "replace"), or itself in a new material (change "restyle"), drawn on the clip's or take's own latent with
    everything round it shown to the model as it is. A new object is drawn from noise in the old one's cells, so nothing of
    the old one stays (start 0, one pass); with room in the box round it, for another outline; painted rgb first, or from a
    later start, over the old one, whose size, stance and moves then stay (two passes).

    Args:
        video: the take, or a clip from outside (open_video: imported with the seed's noise, whose noise holds nothing
            of the clip, so only its latent carries the old subject's pose).
        what: the subject in the detector's words ("man").
        into: the new look in the prompt's words, pulled into the subject.
        prompt: the source's prompt with the subject's words rewritten to say the new look in full (reword): the
            fuller it says the look, the surer it takes. From noise, with no word left of the old one's shape or parts.
        start: the first pass's step: 0 from noise (a replacement's default), later over the old one (default 4 for a
            restyle or a recolour, 2 for a replacement painted with rgb; a later one keeps more of the subject's outline
            and moves and less of the look).
        pull_strength: the first pass's pull inside the subject (default 2 from noise, else 4; 7 draws the new look in
            harder).
        change: "replace", "restyle" or "recolor": what its look is asked, and the default start (default "recolor" where
            into is what in another colour, else "replace").
        words: the subject as a person says it ("the white speaker"), which its look is asked about (default what).
        rgb: the new look's main colour, [r, g, b] in 0..1 (colour's), painted over the whole subject first, then drawn
            over (default none).
        flatten: how far the paint evens the old surface out, 0..1 (default 0.7: its form stays and its details go; 0 keeps
            every fold and highlight).
        leave: what stands before the subject, in the detector's words, not painted (["ladder"] for a hut's).
        protect: the subject's own parts held as they are, in the detector's words, followed and left out of the region
            (for example, ["face"] for a garment).
        room: from noise in the box round the subject, for an outline the old one cannot hold (a boot for a low shoe);
            what else the box shows is drawn again (default False).
        seed: from noise, which noise (default 1): another draws another one.
        shots: each shot (Shot or [t0, t1]) the subject is followed in on its own.
        at: points on the one meant (a Box from find, [x, y, t], or ground's points): only that instance is redrawn.
        expect: the new look in words one sees, which its look is asked about where into says more (default into):
            "a ninja in a black hood and mask", never an epithet.
        dry_run, name: as remove.

    Returns:
        Run: its id the last pass's job (a take to edit further). checks["look"] is how it looks beside the source
        (check_edit): the new look there, a part of the old one left, anything else new or changed; met where none is
        wrong. It finds faults and proves nothing, and does not see the motion: watch the video. Not met, next_try
        (run.retry()) is the way the table of defects names for what the look says (ladders.FIXES): the box round it, its
        own cells, painted over, or for a plain colour the draft. A face or a part you see changed on the frames:
        run.retry(protect=["face"]) holds it, the same start; its pose or moves lost: run.retry(route="over").

    Example:
        >>> prompt = reword(take.prompt, {"A shirtless boxer with a red headband": "A ninja in a black hooded suit "
        ...                 "and mask with wrapped hands"})
        >>> run = restyle_by_repair(take, "man", "A ninja in a black hooded suit and mask with wrapped hands", prompt,
        ...                         rgb=[0.08, 0.08, 0.1], protect=["face"])
    """
    if change is None and recolour is not None:
        change = "recolor" if recolour else "replace"
    video, change = video_of(video), change or ("recolor" if grounding.recoloured(what, expect or into) else "replace")
    args = {"source": video.id, "query": what, "prompt": prompt, "phrase": into, "start": start, "inside": pull_strength,
            "change": change, "words": words, "rgb": None if rgb is None else list(rgb), "flatten": flatten,
            "leave": list(leave or ()),
            "protect": list(protect or ()), "room": room or None, "seed": seed, "shots": [span(s) for s in shots] if shots else None,
            "at": points(at), "expect": expect}
    return repair_checked(chain_run(name, "restyle_by_repair", video, args, ("take", "take_job"), dry_run))


def repair_way(a):
    """The way (subject.ROUTES) a restyle_by_repair call's arguments make, and what else they set."""
    first = chains.first_pass(a)
    return {"route": "box" if a.get("room") else "cells" if first == 0 else "over",
            **({"start": first} if first else {}), **({"seed": a["seed"]} if a.get("seed") is not None else {})}


def repair_checked(run, start=None, pull=None, recolour=None):
    """A restyle_by_repair run with its look's verdict as its met, its first pass as its knobs, and its next try, the row its
    look selects in the table of defects (ladders.FIXES), as retry's knobs."""
    if not isinstance(run, Run):
        return run
    look, a = run.checks.get("look") or {}, run.call["args"]
    how = repair_way(a)
    change = a.get("change") or ("recolor" if recolour else "replace")
    if start is not None and not how.get("start") and start:
        how["start"] = start
    inside = a.get("inside") if a.get("inside") is not None else pull
    knobs = {**how, **({"pull_strength": inside} if inside is not None else {})}
    fix = ladders.recover(change, how, look, [how, *run.call.get("tried", ())]) if look.get("met") is False else None
    nxt = {"knobs": {k: v for k, v in fix[1].items() if k != "route" or v != how["route"]},
           "for": f"{look_failure(look)}: {fix[0].does}"} if fix else None
    return dataclasses.replace(run, met=look.get("met"), knobs=knobs, next_try=nxt)


def repaired_again(run, route=None, protect=None, **knobs):
    """A restyle_by_repair run made again: another way (cells, box, over), or its own with another start, seed or pull, or a part held."""
    c, a, now = run.call, dict(run.call["args"]), repair_way(run.call["args"])
    if "start" in knobs and not route:
        route = "over" if knobs["start"] else "cells"
    if route and route != now["route"]:
        rgb = (a.get("rgb") or colour(a.get("expect") or a["phrase"])[0]) if route == "over" else None
        a.update(start=0 if route == "cells" else None, room=route == "box" or None, rgb=rgb, seed=None, inside=None)
    a.update({{"pull_strength": "inside"}.get(k, k): v for k, v in knobs.items()})
    if protect is not None:
        a["protect"] = list(protect)
    again = chain_run(c["action"], "restyle_by_repair", c["video"], {k: v for k, v in a.items() if v is not None}, ("take", "take_job"), False)
    return repair_checked(dataclasses.replace(again, call={**again.call, "tried": [now, *c.get("tried", ())]}))


def remove_by_repair(video, what, prompt, protect=(), pull=(), push=(), start=1, shadow=False, cast=None, shots=None,
                     at=None, dry_run=False, name="remove", *, words=None):
    """Take an object out of a clip from outside (or a take) by redrawing its place on its own latent: its tracked cells, what stands next to it held out, redrawn from step `start` under the prompt without
    it, the scenery's phrases pulled in and the things' pushed out, then finished onto the clip's own pixels outside
    the edit (finish_edit). A removal in words on an imported clip takes it with route="repair" (by default the
    clip's own layers take it out, the model drawing only what no frame shows).

    Args:
        video: the imported clip (or a take).
        what: what to take out, in the detector's words ("person"; with at, the instance holding the points).
        prompt: the clip's prompt with its words taken out (reword_edit with fewer), never "no ...": a negation
            keeps its words for the model.
        protect: what stands next to it, in the detector's words, held as it is (its own kind holds its look-alikes,
            its own instance spared); held when that leaves it at least half its own cells.
        pull: the prompt's phrases for the ground and the scenery round it, drawn into its place (hole_phrases).
        push: the prompt's phrases for people, animals and things, pushed out of its place (hole_phrases); not its
            own words, which the prompt without it has not (refused, a dry run too).
        start: the step its place is redrawn from (1; 2 keeps more of the clip's layout there, and of its outline).
        shadow: read its shadow after the repair (needs OpenCV): one left fails the check, its next try cast.
        cast: what it throws, redrawn with it: "shadow", "reflection" or "all", or the cast tool's masks.
        shots: each shot (Shot or [t0, t1]) it is followed in on its own.
        at: points on the one meant (a Box from find, [x, y, t], or ground's points; one in each shot it is in): the
            check follows it from them (without them, nothing is checked).
        dry_run, name: as remove.

    Returns:
        Run: its id the clip without it, an mp4 (open_video brings it in to edit further); met is True when the
        instance is gone (seen in at most a quarter of its shot's samples) and no shadow is left; the check does not
        see something else drawn in its place, so look at the frames. Else next_try (run.retry()): drawn back where
        other frames show at least 90% of its place, route "layers" (remove_by_layers fills it from them); a shadow
        left, cast its masks. checks: the check's numbers (seen_share, gone, behind_seen, shadow with cast_left),
        take_job, the region redrawn, the protect words held and the share of its own cells kept.

    Example:
        >>> prompt = reword(clip.prompt, {", an orange traffic cone at the left": ""})       # its words taken out
        >>> run = remove_by_repair(clip, "traffic cone", prompt, protect=["bollard"], at=[0.21, 0.62, 1.2],
        ...                        pull=["sunny paved city path"], push=["a cyclist"])
        >>> run if run.met else run.retry()
    """
    video = video_of(video)
    args = {"source": video.id, "query": what, "prompt": prompt, "protect": list(protect), "pull": list(pull),
            "push": list(push), "start": start, "shadow": shadow or None, "cast": cast, "words": words,
            "shots": [span(s) for s in shots] if shots else None, "at": points(at)}
    return removal_checked(chain_run(name, "remove_by_repair", video, args, "take", dry_run))


def removal_checked(run):
    """A remove_by_repair run with its check's verdict as its met, its start (and cast) as its knobs, and its next
    try, the step of the removal ladder its check selects (ladders.LADDERS): drawn back where other frames show at
    least ladders.PLATES_SEEN of its place, route "layers" (remove_by_layers' plates fill it from the clip itself);
    else a shadow left (more than ladders.CAST_LEFT of it outside what was redrawn), cast its masks (redrawn with
    it)."""
    if not isinstance(run, Run):
        return run
    check, args, nxt = run.checks.get("check") or {}, run.call["args"], None
    knobs = {"start": args["start"], **({"cast": args["cast"]} if args.get("cast") else {})}
    chosen = ladders.step("remove_by_repair", check, knobs)
    if chosen:
        r, value = chosen
        why = (f"it is drawn back where other frames show {check['behind_seen']:.0%} of its place"
               if r.failure == ladders.DRAWN_BACK else
               f"its shadow is left ({check['shadow']['cast_left']:.0%} of it outside what was redrawn)")
        nxt = {"knobs": {r.knob: value}, "for": f"{why}: {r.does}"}
    return dataclasses.replace(run, met=check.get("met"), next_try=nxt, checks={**run.checks, **check}, knobs=knobs)


def remove_by_layers(video, what, prompt=None, movers=(), box=None, camera="static", shots=None, feet=None, grow=None,
                     seeds=None, context=None, at=None, keep=None, carried=None, protect=(), steady=None, cast=None,
                     shadow=None, dry_run=False, name="remove", *, pick=None, also=(), others=None, flow=None,
                     parts=None, reach=None, aligned=None, start=None, protect_mode=None, protect_frames=None,
                     draw=None, place=None, push=(), words=None):
    """Take selected objects out of an imported clip by the clip's own layers: the background other
    frames show takes its place; what no frame shows is drawn by the model under `prompt` beside it, or with draw=False
    left as the layers fill it (0 NFE, checks["unresolved"] says where). For a take the model made, remove is the simpler
    way.

    Args:
        video: the imported clip (or a take).
        what: what to take out, in the detector's words ("person": every instance).
        prompt: the scene without it and without the movers, with a sentence saying what its empty place shows
            (needed only when part of the background is in no frame: the call says so).
        place: the prompt's phrase for that empty place, pulled into what is drawn ("the plain empty yellow cushion,
            with a window continuing behind it": hole_phrases says it); a list says it once for each of seeds, the
            first being the prompt's.
        push: the prompt's phrases for things elsewhere in the picture, pushed out of it.
        words: the object as a person says it: the take, and each drawing, is looked at beside the original for it and
            for anything new in its place (checks["look"], met).
        movers: rigid things passing behind it, in the detector's words.
        box: [x0, y0, x1, y1] the object stays inside (only that instance).
        at: points on the one meant (a Box from find, [x, y, t], or ground's points; one in each shot it is in):
            only the instance holding each point is taken.
        keep: points on look-alikes beside it whose pixels are never in the hole (where two overlap, the front one
            stays the clip's own; a remove in words passes the other boxes grounding found).
        camera: "static", "moving" (one plate under the background's homography), "flow" or "track" (a pan, a camera
            that follows or travels: each frame filled from its neighbours; track follows each hidden place along the
            background's motion, so the fill holds still), "keys" (a registered camera path), or "auto" (per shot:
            static for a still camera; track when the picture moves by more than half its width either way from the
            middle frame, or one plate is off round the hole; moving otherwise: checks say which it took, travel_px and
            misfit_share why; a remove in words on a clip from outside uses auto).
        pick: "all" or "surest" for individual tracks, shared with the built-in cast step.
        also: queries for things travelling with the subject, such as a rider.
        others: protect nearby unselected instances with pick or also (default true).
        flow: "dis" on CPU by default, or "raft" on GPU for track and distant keys.
        parts: fit separate paths for different surfaces in keys.
        reach: maximum key distance in frames before falling back to flow, zero for keys alone.
        aligned: correct drift over long track paths.
        protect_mode: "exact" to keep the full detected foreground at crossings. The default "margin"
            excludes the removal target's own fringe from protection.
        protect_frames: with camera="track", avoid foreground in background samples this many frames
            either side of detection. Does not extend which pixels are held in the output.
        start: repair entry step for background no frame shows.
        shots: each shot (Shot or [t0, t1]) on its own.
        feet: px taken below it (default 28: a standing person's feet and shadow; 0 for a hat, whose below is a face).
        grow: px its outline is grown by (default 12; more when a rim of it is left).
        carried: px round it in which what moves with it is taken too (a bag, the board under a rider; default 48
            under flow, else 0).
        protect: what stands or passes in front of it, in the detector's words: those pixels stay the clip's own.
        steady: under a moving camera, the frames each side whose fills hold each frame's fill (default 3; 0: off).
            Each costs a dense flow onto every frame with a hole: under camera moving the default about doubles the
            layer removal's time, and 0 takes it back.
        cast: its shadow or reflection, taken out with it: "shadow", "reflection" or "all" (the cast tool finds it:
            checks["cast"] has its overlay to look at), or the masks of a cast call of your own.
        shadow: how a shadow in cast goes: "lift" (its pixels lit up to the ground beside it), "fill" or "auto".
        seeds: the drawings tried for what no frame shows (default [0]), each a render, the next only where the one before
            fails its look (words).
        draw: draw what no frame shows (default: when it is more than a sliver of the place; True: however little).
            False stops at the layers, no render: checks["unresolved"] names what no frame shows (its share of the
            hole, the masks npz with its unknown pixels, the unknown_region a drawing would take), None when other
            frames show it all.
        context: a longer cut of the same shot whose frames show more of the background ({"path", "frames",
            "start_s", "span_s"}, as remove_by_layers' tool takes it).
        dry_run, name: as remove.

    Returns:
        Run: its id the clip without the object, an mp4 (open_video brings it in to edit further); checks: the share
        of its place other frames show (behind_seen; unknown_share is the drawn rest's share of the frames), each
        drawing, the camera of each shot and how far it moved, and the cast.
    """
    video = video_of(video)
    args = {"source": video.id, "query": what, "prompt": prompt, "movers": list(movers),
            "box": corners(box) if box is not None else None, "camera": camera,
            "shots": [span(s) for s in shots] if shots else None, "feet": feet, "grow": grow,
            "seeds": list(seeds) if seeds is not None else None, "context": context, "at": points(at),
            "keep": points(keep), "carried": carried, "protect": list(protect), "steady": steady, "cast": cast,
            "shadow": shadow, "pick": pick, "also": list(also), "others": others, "flow": flow, "parts": parts,
            "reach": reach, "aligned": aligned, "start": start, "protect_mode": protect_mode,
            "protect_frames": protect_frames, "draw": draw, "place": place, "push": list(push), "words": words}
    run = chain_run(name, "remove_by_layers", video, args, "take", dry_run)
    return dataclasses.replace(run, met=(run.checks.get("look") or {}).get("met")) if isinstance(run, Run) else run


def composite(edited, original, take=(), take_edit=(), keep=(), grow=4, shots=None, subjects=None, reach=None,
              cast=(), dry_run=False, name="composite"):
    """Set an edit into a clip from outside at pixel precision: the edit's pixels on its subject (followed in the
    original by `take`, its new outline in the edit by `take_edit`) and off what stands in front (`keep`), the
    original's pixels everywhere else. Run it last.

    Args:
        edited: the edit (a Run, or an mp4 path).
        original: the imported clip it started from.
        take: the subject in the original, in the detector's words.
        take_edit: the new subject in the edit, in the detector's words.
        keep: what stands in front of the subject, in the detector's words.
        grow: px each outline is grown by.
        shots: each shot (Shot or [t0, t1]) followed on its own.
        subjects: several edits set in at once, in place of take and take_edit: each a dict as composite's tool takes
            it (freedirector tools --format markdown: take, take_edit, leave, select; paste "gradient" and fill for a new object larger than
            the old, a helmet over a straw hat).
        reach: px beyond the outline in which a strong change joined to it is kept (a head larger than the old one).
        cast: the cast tool's masks of the subject's shadow or reflection (the old one's and, when the shape changed,
            the new one's from cast on the edit): the edit is taken there too.
        dry_run, name: as remove.

    Returns:
        Run: its id the composite mp4; checks: the shares of the frame taken from the edit and kept, and how well
        the new outline sits on the old (overlap, its lowest over the frames).
    """
    original = video_of(original)
    args = {"edited": job_of(edited), "original": original.id, "take": list(take), "take_edit": list(take_edit),
            "keep": list(keep), "grow": grow, "shots": [span(s) for s in shots] if shots else None,
            "subjects": subjects, "reach": reach, "cast": list(cast)}
    return chain_run(name, "composite", original, args, "video", dry_run)


def finish_edit(edited, original=None, query=None, dry_run=False, name="finish"):
    """Set the last edit back into the original wherever it only re-drew it (pixel finishing): the edit kept on its
    region, wherever it shows new content and on `query`'s pixels; the original's pixels everywhere else. Run it last.

    Args:
        edited: the last edit (a Run).
        original: the take set back (default the edit's source; for a chain of edits, the take it started from).
        query: the new subject, in the detector's words, followed in the edit.
        dry_run, name: as remove.

    Returns:
        Run: its id the finished mp4; checks: the share of the frame taken from the edit, of the margin band set
        back, and the seams along the finished edge (one there cut new content: name it in query).
    """
    edited = video_of(edited)
    args = {"edited": edited.id, "original": job_of(original) if original is not None else None, "query": query}
    return chain_run(name, "finish_edit", edited, args, "video", dry_run)
