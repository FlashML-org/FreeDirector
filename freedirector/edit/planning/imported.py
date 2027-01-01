# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Actions in words on a clip from outside (an imported clip), routed to its chains: a removal by the clip's layers
(remove_by_layers, the default: the background from the frames that show it, and where too little of the place is seen
in any, the rest drawn by the model beside it) or by a latent repair (remove_by_repair, route "repair"), and a new look by one
of the ways freedirector/harness/targeting/subject.py names (from noise in the old object's cells or in its box, painted and drawn over, or
painted on the clip's own pixels). Each take is then looked at beside the original. What the look says decides which way the
call's own next take is made, where it may make one (tries), by the one table of defects (freedirector/harness/rendering/ladders.py FIXES).
This module is the one implementation behind clip.replace, clip.recolor, clip.restyle and clip.remove and behind edit_subject
(freedirector edit and the file agent): grounding, rewording, default protection and tries."""
import dataclasses
import re

from freedirector.edit.execution import session
from freedirector.edit.execution.calls import call
from freedirector.edit.planning.intents import Edit
from freedirector.edit.planning.grounded import CHANGES, _aimed, _pulled, _reworded, _unsaid, _words
from freedirector.edit.operations.primitives import colour, remove_by_layers, remove_by_repair, restyle_by_draft, restyle_by_repair
from freedirector.edit.planning.retries import _drafted, _left, _room, _tried
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Run
from freedirector.harness import ToolError
from freedirector.harness.targeting import grounding
from freedirector.harness.rendering import ladders
from freedirector.harness.targeting import rewording, subject


ROUTES, REMOVE_ROUTES = subject.ROUTES, subject.REMOVE_ROUTES
SHADOW = "Does {} cast a visible shadow on the ground or on a surface next to it? Answer yes or no."
UNDER = "Is the ground or surface under or right beside {} darkened by it (a shadow, however soft)? Answer yes or no."
REFLECTION = "Does {} have a visible reflection in water, a wet floor or a shiny surface below it? Answer yes or no."


def _removed(video, edit, prompt, dry_run, tries=None, route=None, *, cast=None, camera=None, seeds=None, draw=None,
             context=None):
    """Ground and reword once. Layers (the default) keep neighbouring instances by point; repair (route "repair")
    holds them by kind. cast (a kind or the cast tool's masks) is taken with the object on either route; camera (default
    auto) is the layers', also the repair's next try by them. draw: None, the default, has the model draw what no
    frame shows when that is more than a sliver of the object's place (chains.SEEN), told what the place shows once
    empty and looked at after; False never (0 NFE, what is left named in the run's checks["unresolved"]); True however
    little. seeds: the drawings tried in turn, each only where the one before fails its look. tries: how many the call may make
    (default subject.DRAWINGS); where nothing was drawn and the place is a blur, the next is the drawing (ladders.FIXES)."""
    grounded, dry = [], dry_run or session.current().dry_run
    layers = route != "repair"
    if (seeds or draw) and not layers:
        raise EditError('remove: seeds and draw are the layers\' drawings of what no frame shows; route "repair" '
                        "redraws the whole place")
    (aimed,), notes, changes = _aimed("remove", video, [edit], grounded, layered=layers, asks=not dry)
    hole = changes[0]["fewer"]           # its boxed image and its kind; r["query"] may add what it carries
    if layers:
        changes[0]["cut"] = _words(edit)     # what is drawn is only its empty place: no sentence of it stays, reworded
    if not isinstance(prompt, str):
        prompt, reworded, _ = _reworded("remove", video, changes, prompt)
        notes += reworded
    prompt, r = prompt or video.prompt, aimed.request
    found = grounded[0][1]
    shots = r.get("shots") or [r["time"]]
    protect = r.get("protect") or ()
    ctx = (context or "").strip()
    if layers:
        keep = [o["point"] for shot in found for o in shot.get("others", [])]
        thrown = None if dry or cast else _thrown(video, _words(edit), found[0]["t"], under=True)
        steer = {} if dry else dict(words=grounding.query_of(_words(edit))[0])     # looked at beside the original
        if not dry and draw is not False:
            said = call("hole_phrases", {**hole, "prompt": prompt, "caption": video.prompt})
            if ctx:
                places = [ctx] + [p for p in (said.get("places") or ([said["place"]] if said.get("place") else []))
                                  if p.lower() != ctx.lower()]
                primary = ctx
                chosen_place = places
            else:
                primary = said["place"]
                chosen_place = said.get("places") or said["place"]
            if primary:
                prompt = rewording.placed(prompt, found[0]["members"][0]["box"], primary,
                                          video.shot_at(found[0]["t"]).number)
            steer.update(place=chosen_place, push=said["things"])
            notes += (f"where no frame shows its place, drawn as {primary or 'the prompt says'}; pushed out of it: "
                      f"{said['things']} (hole_phrases)",)
        elif ctx and ctx.lower() not in prompt.lower():
            prompt = rewording.saying(prompt, ctx)
            if not dry:
                steer.setdefault("place", ctx)
        most = tries or max(_left(subject.DRAWINGS), 1)
        removal = subject.removal(protect, camera, cast or thrown)
        make = lambda draw, seeds: remove_by_layers(video, r["query"], prompt=prompt, at=r["at"], keep=keep or None, shots=shots,
                                                    carried=r.get("carried"), seeds=seeds, dry_run=dry_run, name=edit.name,
                                                    draw=draw, **steer, **removal)
        run = make(draw, seeds or list(range(most)))
        look = (getattr(run, "checks", None) or {}).get("look") or {}
        if most > 1 and look.get("met") is False and not run.checks.get("drawings") and _room(1):
            fix = ladders.recover("remove", {"draw": draw}, look, [{"draw": draw}])
            if fix and "draw" in fix[1]:
                again = make(fix[1]["draw"], seeds or [fix[1]["seed"]])
                notes += (f"{run.id}: {fix[0].seen}; {fix[0].does} in {again.id}",)
                run = again if ladders.better(look, again.checks.get("look") or {}) is not look else run
        notes += (f"kept as they are: {len(keep)} look-alikes beside it (their pixels never in the hole)",) * bool(keep)
        notes += _chose(getattr(run, "checks", {}), thrown, removal["camera"])
        notes += _unresolved(getattr(run, "checks", {}), draw)
        notes += ("a dry run asks Qwen3-VL nothing past the grounding and the rewording: what its box holds is held "
                  "and no shadow taken; the call itself asks",) * dry
        return _chain_notes(run, notes)
    pull = push = ()
    if not dry:
        said = call("hole_phrases", {**hole, "prompt": prompt})
        pull, push = list(said["behind"]), said["things"]
        if ctx:
            prompt = rewording.placed(prompt, found[0]["members"][0]["box"], ctx, video.shot_at(found[0]["t"]).number)
            pull = [ctx] + [p for p in pull if p.lower() != ctx.lower()]
        notes += (f"drawn into its place: {pull}; pushed out of it: {push} (hole_phrases)",)
    elif ctx and ctx.lower() not in prompt.lower():
        prompt = rewording.saying(prompt, ctx)
    thrown = None if dry or cast else _thrown(video, _words(edit), found[0]["t"])
    run = remove_by_repair(video, r["query"], prompt, protect=protect, pull=pull, push=push,
                           shadow=thrown in ("shadow", "all"), cast=cast or thrown, shots=shots, at=r["at"],
                           words=None if dry else grounding.query_of(_words(edit))[0], dry_run=dry_run, name=edit.name)
    notes += (f"what it casts taken with it (cast {thrown!r}: Qwen3-VL sees it; a skater's shadow, read only "
              "after the repair, was drawn back); cast=... chooses otherwise",) * bool(thrown)
    notes += ("a dry run asks Qwen3-VL nothing past the grounding and the rewording: no phrases steered and no "
              "shadow read; the call itself asks, and remove_by_repair makes its mask only then (none in the "
              "preview)",) * dry
    route_note = ("a clip from outside: redrawn on its own latent (remove_by_repair at the grounded points, "
                  "route=\"repair\"; by default the clip's own layers take it out)",)
    if not isinstance(run, Run):
        return dataclasses.replace(run, warnings=tuple(run.warnings) + notes + route_note)
    kept = {"edit": edit, **({"camera": camera} if camera else {})}
    return _tried(dataclasses.replace(run, warnings=tuple(run.warnings) + route_note, call={**run.call, **kept}),
                  notes, tries or subject.REMOVAL_TRIES)


def _looked(video, run, change, words, phrase, **more):
    """The run of a new look with how it looks beside its original (words became phrase) as its checks["look"] and its met: its
    chain's own where it looked itself, else check_edit's, asked where the edit was grounded."""
    if "look" in (run.checks or {}):
        return run
    a = run.edits[0].request if run.edits else run.call["args"]
    look = call("check_edit", {k: v for k, v in dict(source=video.id, edited=run.id, change=change, words=words, phrase=phrase,
                                                     query=a["query"], at=a.get("at"), shots=a.get("shots"), **more).items()
                               if v is not None})
    look = {k: v for k, v in look.items() if k not in ("source", "edited")}
    return dataclasses.replace(run, met=run.met if look["met"] is None else look["met"],
                               checks={**(run.checks or {}), "look": look})


def _failed(run, name):
    """Why a take fails its look, said for the warnings."""
    look = run.checks["look"]
    path = f", its path {look['path']}" if look.get("path") else ""
    return f"{run.id}, {name}, fails its look ({look['p']}, score {look['score']}{path})"


def _recovered(run, change, how, again, most, stay=False):
    """More takes of a new look that fails its look, up to `most` in all: each by the way the defects' table names for what the
    look says of the last (ladders.recover), none twice; the best by its look kept (ladders.better: the fewest defects, then a
    clearly higher score, else the first). stay: the caller named the way, so the next takes keep it. The first take comes back, said why, when no other way can be made or the session's
    renders are spent."""
    look = lambda r: (r.checks or {}).get("look") or {}
    if not isinstance(run, Run) or look(run).get("met") is not False:
        return run
    made, tried, said = [(run, how)], [how], (_failed(run, ladders.route_of(change, how)),)
    while len(tried) < most and look(made[-1][0]).get("met") is False:
        last, now = made[-1]
        fix = ladders.recover(change, now, look(last), tried, stay)
        if fix is None:
            break
        if not _room(1):
            said += ("not made another way: the session's renders are spent",)
            break
        row, more = fix
        way = {**{k: v for k, v in now.items() if k == "rgb"}, **more}
        tried.append(way)
        try:
            two = again(**way)
        except (ToolError, EditError) as error:
            said += (f"not made another way ({row.does}): {error}",)
            continue
        made.append((two, way))
        said += (_failed(two, row.does) if look(two).get("met") is False else f"made once more, {row.does}: {two.id}",)
    best = made[0][0]
    for r, _ in made[1:]:
        best = r if ladders.better(look(best), look(r)) is look(r) else best
    if len(made) == 1:
        return dataclasses.replace(best, warnings=tuple(best.warnings) + said)
    said += (f"kept {best.id}, the best of {len(made)} by its look",)
    tries = tuple({"id": r.id, "route": ladders.route_of(change, h), "met": r.met, "score": look(r).get("score", 0.0)}
                  for r, h in made)
    return dataclasses.replace(best, tries=tries, warnings=tuple(dict.fromkeys(tuple(best.warnings) + said)))


def _unresolved(checks, draw):
    """What a removal by the layers left to decide where nothing was drawn: the share of its place no frame shows and
    the ways on, each an explicit choice; nothing to say of a drawing, which the chain looked at itself."""
    if not checks or checks.get("drawings"):
        return ()
    open_ = checks.get("unresolved")
    if not open_:
        return ("0 NFE: every pixel of its place is the clip's own, from the frames that show it",)
    return (f"0 NFE, nothing drawn: {open_['share_of_hole']:.0%} of its place ({open_['unknown_share']:.2%} of the "
            "frames) is in no frame of its shot and is left as the layers fill it (checks[\"unresolved\"]: its masks' "
            "unknown pixels" + ("" if draw is False else ", too little to draw by default") + "); look at the take first, "
            "then choose: layer_retouch (polygon patches from a frame that shows the place clean, 0 NFE), draw=True "
            "(remove_by_layers draws only those pixels, a render), or route=\"repair\" (the whole place redrawn on the "
            "clip's latent, a render)",)


def _chain_notes(run, notes):
    """Include the chain's warnings alongside the grounding and rewording notes."""
    chain = run.call["tool"]
    chained = tuple(getattr(run, "checks", {}).get("warnings", ()))
    how = "redrawn on its own latent" if chain == "restyle_by_repair" else "edited on its own pixels"
    note = f"a clip from outside: {how} ({chain} at the grounded points)"
    return dataclasses.replace(run, warnings=tuple(run.warnings) + chained + notes + (note,))


def _target_rgb(planned, change):
    """Target RGB for appearance paint: reuse exact numeric recolor values, else ask colour() for the
    requested pigment without source words on pure recolors or planned.phrase for materials/replacements."""
    if change == "recolor" and isinstance(planned.colour, list):
        return list(planned.colour), ()
    pigment = planned.colour if (change == "recolor" and isinstance(planned.colour, str)) else planned.phrase
    rgb, note = colour(pigment)
    return rgb, (note,)


def _appearance(action, video, edit, prompt, dry_run, route=None, tries=None, verify=False, recolour=None, seeds=None,
                leave=None, start=None, pull_strength=None, seed=None, select=None, context=None, *, parts=None):
    """A new look in words on a clip from outside, grounded and reworded once, by the way its plan names (subject.draft) or `route`
    (subject.ROUTES). A new object, and a new surface drawn from noise, is said in a caption written anew, with no word left of
    the old one. leave: what stands in front of it, not painted over; what it holds goes where it goes, the face of a garment's
    wearer is held. The take is looked at beside the original. tries: how many takes the call may make itself, each after the first
    only where the last fails its look and by the way that look calls for (_recovered); by default one where a route, seeds
    or a seed is given, else subject.TAKES. verify: the draft checks its own appearance and motion too. start, pull_strength and
    seed are restyle_by_repair's first step, its push and the noise a take is drawn from; seeds are the draft's candidates (a
    recolour's then refined inside its paint), select which of its pixels the draft paints."""
    if route not in (None,) + ROUTES:
        raise EditError(f"{edit.name}: route is one of {list(ROUTES)}, not {route!r}")
    if not isinstance(verify, bool):
        raise EditError(f"{action}: verify must be a boolean")
    most = tries or (1 if route or seeds or seed is not None else subject.TAKES)
    # With no override, replace in words infers the change just like edit_subject.
    change = None if action == "replace" else action
    if recolour is not None:
        change = "recolor" if recolour else action
    named, dry = grounding.query_of(_words(edit))[0], dry_run or session.current().dry_run   # the words' own noun and pigment
    own = route == "draft" and most > 1 and change != "recolor"      # a surface by the draft: its next tries go by its own check
    planned = subject.draft(named, edit.request["phrase"], change, verify=verify or own, seeds=seeds)
    change = planned.change
    way, made = subject.way(change, route or ("draft" if seeds else None))
    repair, fresh = made is not None, way in ("cells", "box")
    if repair and seeds:
        raise EditError(f"{action}: seeds are the draft's candidates: give route=\"draft\", or seed for a new object drawn from noise")
    if not repair and (pull_strength is not None or seed is not None):
        raise EditError(f"{action}: pull_strength and seed are restyle_by_repair's (routes cells, box and over)")
    if select is not None and repair:
        raise EditError(f"{action}: select is the draft's: give route=\"draft\" with it")
    if fresh and start:
        raise EditError(f"{action}: route {way!r} draws from noise, step 0: start is for route \"over\"")
    default_protect, given = edit.request.get("protect", ()) is None and parts is None, prompt
    (aimed,), notes, changes = _aimed(action, video, [edit], layered=True, asks=not dry, paint=False,
                                      goes=change == "replace", redrawn=repair)
    r, options = aimed.request, planned.options
    anew = repair and (change == "replace" or fresh) and prompt is None and not planned.plain
    if prompt is None or isinstance(prompt, str) and planned.phrase.lower() in prompt.lower():
        # its words name the surface with its new colour ("blue" is "blue raincoat")
        changes[0]["change"] = CHANGES[edit.kind].format(words=_words(edit), phrase=planned.phrase)
        if changes[0].get("renamed"):
            changes[0]["renamed"] = dict(changes[0]["renamed"], new=planned.phrase)
        aimed = dataclasses.replace(aimed, request={**r, "phrase": planned.phrase})
    if anew:
        fuller = call("fuller_words", {"words": planned.phrase})["phrase"]
        changes[0]["anew"] = {"old": named, "new": fuller, "short": planned.phrase, **({"same": True} if change != "replace" else {})}
        aimed = dataclasses.replace(aimed, request={**aimed.request, "phrase": fuller})
        if fuller != planned.phrase:
            notes += (f"{planned.phrase!r} said with what makes it easy to recognise (Qwen3-VL): {fuller!r}",)
    if not isinstance(prompt, str):
        prompt, reworded, applied = _reworded(action, video, changes, prompt)
        notes += reworded
        (aimed,) = _said_as(aimed, prompt, planned.phrase) if anew else _pulled([aimed], changes, prompt, applied)
        phrase = aimed.request["phrase"]
        if prompt and phrase.lower() not in prompt.lower():         # a pair for "sweater" cut its new words short
            prompt = rewording.saying(prompt, f"{rewording.an(phrase)} is seen clearly" if change == "replace" else
                                      f"The {rewording.bare(named)} is {rewording.an(phrase)}")
            notes += (f"the reworded prompt did not say {phrase!r}: a sentence that does was added",)
    prompt, r = prompt or video.prompt, aimed.request
    ctx = (context or "").strip()
    if ctx and prompt and ctx.lower() not in prompt.lower():
        prompt = rewording.saying(prompt, ctx)
    asked = r.get("expect") if edit.request.get("expect") else edit.request["phrase"]    # what its look asks about: the call's own words
    if repair or options.get("finish") != "tint":       # the tint renders nothing under the prompt
        _unsaid(action, [aimed], prompt, notes)
    protect, before, held_parts = list(r.get("protect") or ()), list(leave or ()), list(parts or ())
    if repair and default_protect:              # drawn again where it was, not held: held, it keeps a rim of the old surface
        protect, before = [], list(dict.fromkeys(before + protect))
    if default_protect and "face" not in protect:
        kind = edit.request["query"] if isinstance(edit.request["query"], str) else None
        face = _worn(video, r, _words(edit), asks=not dry, kind=kind)
        if face:
            protect.append("face")
            notes += ("its wearer's face held as it is: its words name something a person wears and a person's box "
                      "holds it (protect=() redraws the face too)",)
        elif face is None:
            notes += ("its wearer's face not held on this dry run: the call asks Qwen3-VL whether its words name a "
                      "person or something a person wears",)
    rgb = r.get("rgb")
    if rgb is None and not fresh:
        rgb, said = _target_rgb(planned, change)
        notes += said
    common = dict(into=r["phrase"], prompt=prompt, at=r["at"], shots=r.get("shots") or [r["time"]],
                  dry_run=dry_run, name=edit.name)
    cur = session.current()
    defer = bool(repair and cur.defer_look and most == 1 and not before)
    prev_defer, cur.defer_look = cur.defer_look, defer
    try:
        if repair:
            run = restyle_by_repair(video, r["query"], change=change, words=named, rgb=None if fresh else rgb,
                                    leave=before, protect=list(dict.fromkeys(protect + held_parts)), expect=asked,
                                    room=way == "box", start=0 if way == "cells" else start,
                                    pull_strength=pull_strength, seed=seed, **common)
        else:
            if select is not None:
                options = {**{k: v for k, v in options.items() if k not in ("source_rgb", "source_near")}, "select": select}
            if start is not None:
                options = {**options, "start": start, "finish": options.get("finish", "refine").replace("tint", "refine")}
            if parts is not None:
                draft_protect = list(dict.fromkeys(protect + before))
                draft_leave = list(held_parts)
            elif before and protect and not default_protect:
                draft_protect, draft_leave = list(before), list(protect)
            else:
                draft_protect, draft_leave = list(dict.fromkeys(protect + before)), []
            run = _drafted(restyle_by_draft(video, r["query"], rgb, protect=draft_protect, leave=draft_leave,
                                            expect=r.get("expect"), **common, **options), most if route or seeds else 1)
        notes += ("a dry run asks Qwen3-VL nothing past the grounding, the rewording and the colour it paints (rgb= gives yours); "
                  "the call itself asks",) * dry
        run = _chain_notes(run, notes)
        if not isinstance(run, Run):
            return run
        if cur.autonomous and most == 1 and not verify and not seeds:
            return run  # No automatic second opinion for a single editor-selected attempt.
        if not (defer and "look" not in (run.checks or {})):
            run = _looked(video, run, change, named, asked)
        spent = len(getattr(run, "tries", ())) or 1
        remaining = max(most - spent + 1, 1)
        if remaining == 1:
            return run
        how = {k: v for k, v in dict(route=way, start=start, seed=seed, rgb=edit.request.get("rgb"),
                                     select=None if repair else options["select"]).items() if v is not None}
        request = {k: v for k, v in edit.request.items() if k != "rgb"}

        def again(route=None, rgb=None, **more):
            """The same edit made another way, its caption written once for each kind of way."""
            kept = anew and (change == "replace" or subject.way(change, route)[0] in ("cells", "box"))
            use_rgb = rgb if rgb is not None else edit.request.get("rgb")
            same = dataclasses.replace(edit, request={**request, **({"rgb": use_rgb} if use_rgb is not None else {}),
                                                      "expect": asked, **({"phrase": r["phrase"]} if kept else {})})
            return _appearance(action, video, same, prompt if kept else given, False, route, 1,
                               False, change == "recolor" if action == "replace" else recolour, None, leave,
                               context=context, parts=parts, **more)
        return _recovered(run, change, how, again, remaining, stay=route is not None)
    finally:
        cur.defer_look = prev_defer


def _said_as(edit, prompt, short):
    """The edit (in a list) with its new object as a caption written anew says it: its fuller words or caller
    target verbatim when present in the caption; otherwise retain the caller's target so existing prompt binding
    keeps the real target instead of matching an unrelated trailing suffix."""
    ways = [edit.request["phrase"], rewording.bare(edit.request["phrase"]), short, rewording.bare(short)]
    said = next((prompt[at:at + len(w)] for w in ways if w and (at := prompt.lower().find(w.lower())) >= 0), None)
    return [dataclasses.replace(edit, request={**edit.request, "phrase": said or short or edit.request["phrase"]})]


def _worn(video, request, words, asks=True, kind=None):
    """Whether a replacement's object, named by `words`, is something a person wears, by the grounding's own notion of
    a person: a person's box (the detector's) holds its first point there, and its kind, the call's where it gave one
    ("wingsuit"), is another than "person"; with none, the words name a thing someone has (grounding.owned: "his
    black wingsuit") or Qwen3-VL, asked with the frame there, says a person wears it (grounding.WORN: "the black
    jacket" yes; an elephant
    the detector boxed as a person, or a mug held in a hand, no). In no person's box (a dog beside them),
    it is not. None on a dry run (asks False) of words that own nothing and no kind: Qwen3-VL is not asked."""
    if request["query"] == "person" or not request.get("at"):
        return False
    x, y, t = request["at"][0]
    found = call("detect", {"video": video.id, "query": "person", "every": 1, "threshold": 0.3,
                            "time": [t, round(t + 0.05, 3)]})
    if not any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for s in found["samples"] for b in s["boxes"]):
        return False
    if kind is not None:
        return grounding.detector_word(kind) != "person"
    if grounding.owned(words):
        return True
    if not asks:
        return None
    said = call("ask", {"video": video.id, "question": grounding.WORN.format(words), "times": [t], "mode": "yes_no"})
    return said["answers"][0]["p_yes"] >= grounding.PICK_P


def _thrown(video, words, t, under=False):
    """What Qwen3-VL sees the object cast at time t, where it was found, for a removal to take with it (the cast
    tool's kind): "shadow", "reflection", "all" (both) or None. A hat's below is a face, not its shadow; a duck's
    mirror image in the pond is its reflection (asked only about a shadow, it stayed). under: the soft
    dark under it counts too, and one kind is taken, the reflection first: what removal by the layers does."""
    asked = dict(shadow=SHADOW, reflection=REFLECTION, **({"under": UNDER} if under else {}))
    said = {k: call("ask", {"video": video.id, "question": q.format(words), "times": [t], "mode": "yes_no"})
            ["answers"][0]["p_yes"] for k, q in asked.items()}
    if under:
        return "reflection" if said["reflection"] >= 0.5 else "shadow" if max(said["under"], said["shadow"]) >= 0.5 else None
    return {(True, True): "all", (True, False): "shadow", (False, True): "reflection"}.get(
        tuple(said[k] >= grounding.PICK_P for k in ("shadow", "reflection")))


def _chose(checks, thrown, camera=None):
    """What a removal by the clip's layers used (chosen by auto or explicitly requested), each with the way to choose
    otherwise, for the agent to judge from the evidence: the camera of each shot and how far its background moved
    (per shot: the shots it had a hole in, by their spans), and what it casts."""
    out = []
    cams = checks.get("camera")
    cams = cams if isinstance(cams, list) else [cams]
    each = lambda fact: checks.get(fact) if isinstance(checks.get(fact), list) else [checks.get(fact)] * len(cams)
    spans = checks.get("shots") if len(cams) > 1 and len(checks.get("shots") or ()) == len(cams) else None
    took = []
    for k, (c, px, off) in enumerate(zip(cams, each("travel_px"), each("misfit_share"))):
        if not c:
            continue
        facts = ([f"the background's corners moved {px} px"] if px is not None else []) + \
                ([f"one plate was off round {off} of the hole"] if off is not None else [])
        took.append(f"{c}" + (f" in {spans[k]}" if spans else "") + (f" ({'; '.join(facts)})" if facts else ""))
    if took:
        lead = "camera auto took " if camera == "auto" else "camera used "
        out.append(lead + ", ".join(took) + ": remove_by_layers' camera chooses (\"moving\": one "
                   "plate; \"track\": each hidden place followed along the background's motion to the frames that "
                   "show it; \"keys\": key frames blended along the camera's path)")
    cast = checks.get("cast")
    if cast:
        out.append(f"what it casts taken with it ({thrown or 'cast'}): cast found {cast['cast_share']:.1%} of the "
                   f"frame in {cast['frames_with_cast']:.0%} of the frames (look at {cast['overlay']})"
                   + (f", {checks['lifted_share']:.1%} lifted in place" if checks.get("lifted_share") else "")
                   + "; remove_by_layers without cast leaves it")
    elif checks and not thrown:
        out.append("nothing cast taken (Qwen3-VL sees no shadow or reflection): remove_by_layers with cast \"shadow\" "
                   "or \"reflection\" finds one")
    return tuple(out)


def _redrafted(run):
    """A restyle_by_repair run's new look drafted instead (route "draft"), planned as a first draft of its words (expect's
    where given) is: subject.draft's start, finish (a plain colour tinted from the clip's own shading) and selection, its paint
    the run's, checked; restyle_by_draft at its points under its prompt, holding its protect and what stands in front, every
    pixel of it where that holds its wearer's face (select all: a garment)."""
    c, a = run.call, run.call["args"]
    words, held = a.get("expect") or a["phrase"], list(a.get("protect", ()))
    plain = a.get("change") == "recolor" or grounding.recoloured(a["query"], words)
    planned, rgb, said = subject.draft(a["query"], words, "recolor" if plain else None), a.get("rgb"), ()
    if rgb is None:
        rgb, said = _target_rgb(planned, planned.change)
    options = dict(planned.options, verify=True, **({"select": "all"} if "face" in held else {}))
    before = list(a.get("leave", ()))
    draft_protect, draft_leave = (before, held) if before else (held, [])
    again = restyle_by_draft(c["video"], a["query"], rgb, a["phrase"], a["prompt"],
                             protect=draft_protect, leave=draft_leave,
                             shots=a.get("shots"), at=a.get("at"), expect=a.get("expect"), name=c["action"], **options)
    again = _looked(c["video"], again, a.get("change", "replace"), a.get("words", a["query"]), words)
    return dataclasses.replace(again, warnings=tuple(again.warnings) + said)


def _relayered(run):
    """A remove_by_repair run's object taken out by the clip's own layers instead (route "layers"): a removal in words
    by its layers (_removed: grounded again, the prompt as reworded), else remove_by_layers at the run's points
    under its prompt, camera auto, holding its protect but the object's own kind, its query's words compared whole
    (its own pixels are the hole; "man" is held beside "woman")."""
    c, a = run.call, run.call["args"]
    if c.get("edit"):
        return _removed(c["video"], c["edit"], a["prompt"], False, route="layers", camera=c.get("camera"))
    own = lambda w: re.search(rf"\b{re.escape(w)}\b", a["query"], re.I)
    return remove_by_layers(c["video"], a["query"], prompt=a["prompt"], at=a.get("at"), shots=a.get("shots"),
                            name=c["action"], draw=False,
                            **subject.removal([w for w in a.get("protect", ()) if not own(w)],
                                              cast="shadow" if a.get("shadow") else None))
