# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The editing actions: each takes a request in plain terms (its object in the detector's words or grounded, or as a
person names it: words=) and its knobs by name, makes it ready and renders it by a primitive (operations/primitives.py),
returning a Run (or, with dry_run=True, a Preview of its masks that no render cap counts). An edit in words (words=,
or a Grounded) is grounded first, the take's prompt reworded for the edit and an edit on a clip from outside routed
to its layer chains; it edits the shots its object is confirmed in, and one that leaves a shot its object was found
in unedited is not met (run.unedited names the shots). A call renders once and names its next try (run.next_try,
retry takes it); asked for more (tries=), it takes the recipe's next tries itself while the check fails, each in
the run's warnings and run.tries, within the session's render cap. Where the caller decides (its grounding and
rewording where it judges, the knobs of a retry with no next try) the call returns a Pending, and resolve goes on
with the decision. The kinds' recipes are freedirector/harness/rendering/kinds.py, each a composition of the latent operations
(freedirector/edit/operations/ops.py; Edit.latent shows an edit's); latent looks and effects run FlowEdit. batch renders several Edits
in one pass, and retry renders a run again with its next try (a batch's passing edits replayed).

The parts: pending.py holds the calls that wait for a decision, grounded.py makes an edit in words ready,
retries.py takes a call's own tries and imported.py routes an edit in words on a clip from outside to its chains."""
import dataclasses

from freedirector.edit.planning import retries
from freedirector.edit.execution import session
from freedirector.edit.planning.grounded import _aimed, _defaulted, _high, _implicit_words, _pulled, _reworded, _unsaid, _words
from freedirector.edit.planning.imported import REMOVE_ROUTES, _appearance, _redrafted, _relayered, _removed
from freedirector.edit.planning.intents import Edit, object_of, request
from freedirector.edit.planning.pending import _LEFT, _no_try, _waits
from freedirector.edit.operations.primitives import (LOOK_LATENT, chain_run, colour, documented, draft_checked, flowedit_again,
                                    look_failure, look_next, look_try, look_walk, refilled, removal_checked,
                                    render_edits, render_flowedit, repaired_again, video_of)
from freedirector.edit.planning.retries import _best, _kept, _room, _tried, _tries
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Grounded, Run
from freedirector.harness import ToolError
from freedirector.harness.targeting import grounding
from freedirector.harness.rendering import kinds


def _render(action, video, edits, prompt, probe, dry_run, carried=None, resume=None, tries=1):
    """Render kinds' Edits in one branch pass (render_edits). An edit in words (words=, or a Grounded) is aimed by
    grounding it first (_aimed), and with no prompt given the take's prompt is reworded for it (_reworded); a grounded
    move's push words and a copy's phrase are then the final prompt's (_defaulted). Given tries above 1, the run's next
    tries are taken (_tried)."""
    video = video_of(video)
    names = [e.name for e in edits]
    if len(set(names)) != len(names):
        raise EditError(f"{action}: the edits' names repeat ({names}): give each its own name=")
    edits, notes, changes = _aimed(action, video, edits)
    if not isinstance(prompt, str) and (prompt is not None or changes):
        prompt, reworded, applied = _reworded(action, video, changes, prompt)
        notes += reworded
        edits = _pulled(edits, changes, prompt, applied)
    _unsaid(action, edits, prompt, notes)
    edits = _defaulted(edits, changes, prompt or video.prompt)
    out = render_edits(action, video, edits, prompt, probe, dry_run, carried, resume)
    if tries > 1 and isinstance(out, Run):
        return _tried(out, notes, tries)
    return dataclasses.replace(out, warnings=out.warnings + notes) if notes else out

IMPORTED_KNOBS = ("start", "pull_strength", "seed", "select")     # a new look's in words on a clip from outside


@_waits
@documented("remove")
def remove(video, what=None, at=None, when=None, protect=None, push=(), prompt=None, probe=False, dry_run=False,
           name="remove", route=None, words=None, kind=None, tries=None, draw=None, camera=None, cast=None, seeds=None,
           context=None, **knobs):
    """Take a person or an object out, the background in its place.

    In the latent: {latent}.

    Args:
        video: the Take (or a Run) to edit.
        what: the object in the detector's words ("person", with at; a lone one alone: "dinosaur"), or a Grounded
            (ground: decided, its shots and points); or none, with words.
        words: the object as a person names it ("the hooded runner on the left"), grounded and checked in each
            shot. A Grounded already holds those decisions. On an imported clip without push, knobs or probe,
            remove(clip, "the hooded runner") also grounds the object when neither at nor when is given.
        kind: with words, the detector's words for it ("wingsuit"), taken as they are: the grounding finds it by
            them alone (default its guesses from the words, tried in turn: their head and Qwen3-VL's word for them,
            asked without a frame, which was "person" for "his black wingsuit").
        at: a point on the one meant: a Box from find, or [x, y, t]; one in each shot it is in (default none).
        when: its shot or [t0, t1] (default the shot of the first point; in words, every shot it is confirmed in).
        protect: what it touches or passes, held as it is (["sedan car", "young man", "young woman"]); by default,
            in words, its own kind and what the scene names that touches it; () holds nothing.
        push: the prompt's words for it, pushed out of its place (["curious bystanders in dark hooded raincoats"]).
        prompt: the take's prompt with only its number changed (reword), or your decision on its rewording: pairs
            {old: new} (each old phrase words of the prompt, changed wherever it occurs) or a decided Reworded
            (reword_edit). By default, in words, the take's prompt reworded for the removal (reword_edit: every count
            of it changed); where you judge (judge "agent", the default where a model writes the code) the call
            waits there, nothing rendered (a Pending), with Qwen3-VL's pairs and the prompt's sentences about the
            object for you to decide. Else the take's as it is.
        probe: stop at step 4 and show the previews; then run.finish() or try other knobs.
        dry_run: build and show its mask, render nothing (a Preview; preview.render() makes it). On a clip from
            outside it shows no mask (the chain makes it when it runs) and asks Qwen3-VL nothing past the grounding
            and the rewording: no phrases steered and no shadow read or taken (by the clip's layers, what its box
            holds is held), and the call itself asks.
        name: its name in the run's checks.
        route: on an imported clip, "layers" (default) uses the clip's own layers with camera auto (track for a
            camera that pans, follows or travels): the hole filled from the frames that show what is behind it,
            look-alikes kept by point, what stands in front of it held, and carried objects and what Qwen3-VL sees it
            cast taken with it. Where too little of its place is seen in any frame, the model draws the rest beside it
            (draw). "repair" uses remove_by_repair: the object's place redrawn on the
            clip's latent under the reworded prompt, the scenery's phrases pulled in and the things' pushed out,
            checked as gone; its next tries take a shadow mask, or the clip's layers where the object came back and
            other frames show its place.
        draw: by the layers, the model's drawing of what no frame shows. None (default): when that is more than a
            sliver of its place, or the place left as filled is a blur; the drawing is looked at.
            False: never, no model runs (0 NFE), what is left named in checks["unresolved"] for you to look at and
            decide. True: however little is unseen.
        camera, cast, seeds: by the layers, how the clip's camera moves (default auto, chosen per shot), what it throws
            taken along ("shadow", "reflection", or the cast tool's masks; default what Qwen3-VL sees), and the drawings
            tried in turn, each only where the one before fails its look (default by tries).
        tries: how many of its recipe's tries the call makes itself, the first included (default 1: one render, its
            next try named for you in next_try). In words on a clip from outside 2 by default: by its layers a second drawing
            of what no frame shows where the first fails its look, by route "repair" its measured next try (the clip's
            layers where it was drawn back and other frames show its place, or its shadow cast); more takes the next ones while its check fails, each said in run.warnings and every run kept in
            run.tries, never past the session's render cap.
        knobs: by name; first try {knobs}.

    Returns:
        Run. Layer removal returns an mp4 and coverage measurements, with met=None. Repair checks whether the
        object and its shadow are gone. A latent branch checks removal and background retention and offers
        these tries in order: {tries}. In words, never met while a shot it was found in is left unedited (not confirmed
        there, or its pick rejected): run.unedited names each, as every action's run does. Where you judge, in words:
        a Pending first, its grounding, then its rewording, for your decision (print it, then .resolve()).

    Example:
        >>> run = remove(take, words="the bystander on the right")     # grounded, reworded, protected
        >>> run = remove(take, words="the bystander on the right", tries=3)    # and its next tries taken itself
        >>> runner = find(take, "person", take.shot(2)).nearest(0.146, 0.555, 0.71)
        >>> prompt = take.prompt
        >>> for n in (1, 2):                    # each shot whose text counts them
        ...     prompt = reword(prompt, {"Three curious bystanders": "Two curious bystanders"}, shot=n)
        >>> run = remove(take, "person", at=runner, protect=["sedan car", "young man", "young woman"],
        ...              push=["curious bystanders in dark hooded raincoats"], prompt=prompt)
        >>> run.retry() if run.next_try else run
    """
    video = video_of(video)
    outside = getattr(video, "outside", False) and not (push or knobs or probe)
    if outside:
        what, words = _implicit_words(what, words, at, when)
    edit = Edit.remove(what, at, when, protect=protect, push=push, name=name, words=words, kind=kind, **knobs)
    outside = outside and _high(edit)
    _tries("remove", 1 if tries is None else tries)
    if route is not None and (route not in REMOVE_ROUTES or not outside):
        raise EditError(f"remove: route is one of {list(REMOVE_ROUTES)}, for an edit in words (words=, or a Grounded) "
                        f"on a clip from outside with no push, knobs or probe, not {route!r} here")
    if outside:
        return _removed(video, edit, prompt, dry_run, tries, route, draw=draw, camera=camera, cast=cast, seeds=seeds,
                        context=context)
    if any(x is not None for x in (draw, camera, cast, seeds)):
        raise EditError("remove: draw, camera, cast and seeds are the clip's layers' (what no frame shows drawn, how its "
                        "camera moves, the shadow taken along), for an edit in words on a clip from outside")
    return _render("remove", video, [edit], prompt, probe, dry_run, tries=tries or 1)


@_waits
@documented("move")
def move(video, what=None, dx=None, when=None, phrase=None, push=(), group=False, at=None, protect=None, prompt=None,
         probe=False, dry_run=False, name="move", to=None, words=None, kind=None, tries=1, **knobs):
    """Shift a subject (or a group) sideways inside its shot.

    In the latent: {latent}.

    Args:
        video: the Take (or a Run) to edit.
        what: the subject and what goes with it, its shadow or reflection ("man. woman. shadow."): a shadow left
            behind makes the model draw the subject back above it; or a Grounded; or none, with words.
        words: the subject as a person names it ("the running couple"), grounded first (ground), as remove's.
        kind: as remove's.
        dx: the shift, a fraction of the frame's width (+ to the right): the target's x minus the subject's box
            centre from find, measured, not guessed; or none, with to.
        when: its shot or [t0, t1] (in words, every shot the subject is confirmed in).
        to: where it goes, in words ("the right side of the road"): with the subject in words, the place is
            located (locate) and dx is the least move that puts the subject in it, checked.
        phrase: the prompt's words for where it now is ("along the right side of the road"), pulled in there.
        push: the subject's words, pushed out of its old place.
        group: every box of the query is the subject: a couple, or one person with what they carry and their shadow,
            each its own item of the query ("man. guitar case. shadow."), all moved together.
        at: a point on the one meant when the query finds several.
        protect: what it passes, held as it is (default as remove).
        prompt: the take's prompt saying where it now is and that the old place is empty (reword), or pairs or a
            Reworded as remove's; by default, in words, the take's prompt reworded for the move (where you judge, for
            your decision first, as remove's).
        probe, dry_run, name, tries: as remove.
        knobs: by name; first try {knobs}.

    Returns:
        Run: met is True when its boxes moved at least half of dx, its way, and nothing of it is left at the old
        place in more than a quarter of the samples; else next_try. Tries in order: {tries}.

    Example:
        >>> couple = find(take, "man. woman.", take.shot(2))
        >>> dx = 0.62 - couple.best(1.0).center[0]
        >>> prompt = take.reword({"along the center line": "along the right side of the road"}, shot=2)
        >>> run = move(take, "man. woman. shadow.", dx, take.shot(2), phrase="along the right side of the road",
        ...            push=["the couple"], group=True, prompt=prompt)
    """
    _tries("move", tries)
    edit = Edit.move(what, dx, when, phrase=phrase, push=push, group=group, at=at, protect=protect, name=name, to=to,
                     words=words, kind=kind, **knobs)
    return _render("move", video, [edit], prompt, probe, dry_run, tries=tries)


@_waits
@documented("mirror")
def mirror(video, what=None, when=None, group=False, at=None, protect=None, prompt=None, probe=False, dry_run=False,
           name="mirror", words=None, kind=None, tries=1, **knobs):
    """Swap a subject (or a group) left and right inside its shot, the scene kept.

    In the latent: {latent}.

    Args:
        video: the Take (or a Run) to edit.
        what: each person and what each carries or holds ("man. woman. yellow raincoat."): a held thing left out
            stays at its old side, cut by the region's edge; or a Grounded; or none, with words.
        words: them as a person names them ("the arguing couple"), grounded first: the shot they are confirmed in,
            one group when they are every box there, what they carry taken along, what stands beside them held, the
            prompt's sides reworded.
        kind: as remove's.
        when: its shot or [t0, t1] (in words, the shot they are confirmed in).
        group: every box of the query is the subject: a couple, or one person and what they carry, each its own item
            of the query ("man. guitar case."), all swapped together; what stands beside them goes in protect.
        at: a point on the one meant when the query finds several.
        protect: what stands beside it, held as it is (default as remove).
        prompt: the take's prompt with the sides swapped (reword), or as remove's.
        probe, dry_run, name, tries: as remove.
        knobs: by name; first try {knobs}.

    Returns:
        Run: met is True when at least 60% of the samples show each box at its mirrored place (x becoming 1 - x,
        each paired by its colour) and as many boxes as the take; else next_try. Tries in order: {tries}.

    Example:
        >>> prompt = take.reword({"the young man on the left": "the young man on the right"}, shot=1)
        >>> run = mirror(take, "man. woman. yellow raincoat.", take.shot(1), group=True, prompt=prompt)
    """
    _tries("mirror", tries)
    edit = Edit.mirror(what, when, group=group, at=at, protect=protect, name=name, words=words, kind=kind, **knobs)
    return _render("mirror", video, [edit], prompt, probe, dry_run, tries=tries)


@documented("count")
def count(video, what, when, protect=(), prompt=None, probe=False, dry_run=False, name="count", **knobs):
    """Change how many of an object there are (more, fewer, none): every instance drawn again under the new number.

    In the latent: {latent}.

    Args:
        video: the Take (or a Run) to edit.
        what: the object in the detector's words ("croissant").
        when: its shot or [t0, t1].
        protect: the instances or things kept as they are.
        prompt: the take's prompt with the new number (reword), or pairs or a Reworded as remove's.
        probe, dry_run, name: as remove.
        knobs: by name; first try {knobs}.

    Returns:
        Run (no check of its own: count with find and ask at two times). Tries in order: {tries}. One more of an
        instance as it is: duplicate; fewer: remove the ones meant, in words.
    """
    return _render("count", video, [Edit.count(what, when, protect=protect, name=name, **knobs)], prompt, probe,
                   dry_run)


@_waits
@documented("duplicate")
def duplicate(video, what=None, dx=None, when=None, phrase=None, at=None, protect=None, prompt=None, probe=False,
              dry_run=False, name="duplicate", to=None, words=None, kind=None, tries=1, **knobs):
    """Add one more of an object: a copy of one instance beside it, the instance and the rest of the take kept.

    In the latent: {latent}.

    Args:
        video: the Take (or a Run) to edit.
        what: the instance in the detector's words, with at; or a Grounded; or none, with words.
        words: the instance as a person names it ("the hooded runner on the left"), grounded first (what it carries
            is copied with it, the prompt's count of it one up).
        kind: as remove's.
        dx: where the copy goes, a fraction of the frame's width from the instance (+ to the right), measured from
            find's boxes: the copy needs a free place its own width away; or none, with to.
        when: its shot or [t0, t1] (in words, every shot the instance is confirmed in).
        to: the copy's place in words ("the empty right side of the road"): located (locate) as a move's is.
        phrase: the prompt's words for the copy or its place, pulled into the copy's place.
        at: a point on the instance copied when the query finds several.
        protect: what is held as it is (default as remove).
        prompt: the take's prompt with one more of it (reword), or pairs or a Reworded as remove's; by default, in
            words, the take's prompt reworded for the copy (where you judge, for your decision first).
        probe, dry_run, name, tries: as remove.
        knobs: by name; first try {knobs}.

    Returns:
        Run: met is True when the run shows one box of the object more than the take, at a take box's place moved
        dx, in at least 60% of the samples; else next_try. Tries in order: {tries}.

    Example:
        >>> run = duplicate(take, words="the hooded runner on the left", to="the empty pavement on the right")
        >>> runner = find(take, "person", take.shot(2)).nearest(0.146, 0.555, 0.71)
        >>> run = duplicate(take, "person", 0.2, take.shot(2), at=runner)
    """
    _tries("duplicate", tries)
    edit = Edit.duplicate(what, dx, when, phrase=phrase, at=at, protect=protect, name=name, to=to, words=words,
                          kind=kind, **knobs)
    return _render("duplicate", video, [edit], prompt, probe, dry_run, tries=tries)


@_waits
@documented("replace")
def replace(video, what=None, into=None, when=None, rgb=None, shape=None, shots=None, at=None, protect=None, of=None,
            prompt=None, probe=False, dry_run=False, name="replace", refill=True, route=None, words=None, kind=None,
            expect=None, recolour=None, tries=None, verify=False, seeds=None, leave=None, context=None, *, parts=None, **knobs):
    """Turn an object into another in its place: of about its shape (shape "same", painted rgb first), or of a new
    shape (shape "new", in the box round it, no paint). On an imported clip in words the new object is drawn from noise in
    the old one's own place under a caption with no word left of the old one (restyle_by_repair), looked at beside the
    original, and made again another way where that fails: with room round it, or painted over the old one. A plain colour is
    a recolour.

    In the latent: {latent}.

    Args:
        video: the Take (or a Run) to edit.
        what: detector words with a location, or a Grounded. On an imported clip, replace(clip, "bag", "basket")
            grounds "bag" as words= when no location or latent controls are given.
        words: the old object as a person names it ("the dinosaur"), grounded first: every shot it is confirmed in,
            its colour from into's words, the prompt reworded (on a clip from outside, no knobs, probe or of: by route,
            at its points).
        kind: as remove's.
        into: the new object in the prompt's words ("a giant wind-up toy dinosaur"), pulled into its place.
        expect: what its check asks about: the new object in words one sees ("a ninja in a black hood and mask",
            never an epithet), taken as they are (default into).
        when: [t0, t1] of the edit (its shots inside it); in words, the object's words find its shots.
        rgb: the new object's main colour, [r, g, b] in 0..1 (default, in words, Qwen3-VL's: the colour a photograph
            shows on it).
        shape: "same" or "new" (default "same"; on an imported clip in words "new" is route "box").
        shots: each shot it is in (Shots or [t0, t1]): the tracker loses it at a cut.
        at: a point on the one meant when the query finds several.
        protect: what stands in front of it or inside its box, held as it is (the box redraws all it holds;
            default as remove; on an imported clip in words, by default what Qwen3-VL sees in front of it is left
            unpainted, what it holds goes with it, and the face of the person who wears it is held).
        leave: on an imported clip in words, what stands in front of it, in the detector's words: not painted over.
        of: another object whose cells its own lie on or beside (the sword of the fighter).
        prompt: the take's prompt with the old object's look gone and the new one described in full (reword), or
            pairs or a Reworded as remove's; by default, in words, the take's prompt reworded for it (where you
            judge, for your decision first: every clause of the old object's look, what it wears or carries too).
        probe: stop at step 4 and show the previews: the new shape and colour should already be there.
        dry_run, name: as remove. A draft may also ask for the colour it paints.
        tries: how many takes the call makes itself, the first included, each next one only where the last fails its check.
            By default one on a generated take; on an imported clip in words up to three, each by the way the look calls for
            (freedirector/harness/rendering/ladders.py FIXES), or one where a route, seeds or a seed is given (with tries it keeps that route).
        refill: give cells left by the new object the background in a second latent pass (default True); with
            shape "new" the refill finds the new object by into's words. For latent replacements.
        route: on an imported clip in words, the way it is made. "cells" (a new object's default): from noise in the old one's
            own place, its neighbours kept. "box": from noise in the box round it, room for its own outline; a neighbour in
            the box may change. "over" (a new material's default): painted and drawn over the old one, whose stance and moves
            stay. "draft" (a plain colour's default): painted on the clip's own pixels (restyle_by_draft). A garment
            wearer's face is held by default.
        start, seed, pull_strength: on an imported clip in words, the first step of route "over", the noise "cells" and "box"
            are drawn from, and how hard the new look is pulled in.
        select: which of its pixels route "draft" paints: "all", its "dominant" colour, its "bright" or "neutral" ones.
        verify: have the draft check its own appearance and motion too (default False). A failed check can suggest an
            earlier start for a weak look or a later one for lost motion.
        seeds: the draft's candidates, on an imported clip in words (a recolour's refined inside its paint).
        recolour: override whether into changes only the colour.
        knobs: by name; first try {knobs} (shape "new" takes entry, seed, grow and pull_strength); room="object"
            redraws only the object's own cells grown by grow, not the box round it.

    Returns:
        On an imported clip in words, a Run with how it looks beside the original in checks["look"] and its met; where it
        was made twice, both in tries. A checked run records the verdict and any next_try. A latent replacement with refill returns the second pass. Tries in order: {tries}.

    Example:
        >>> run = replace(take, "dinosaur", "a giant wind-up toy dinosaur of bright lime-green glossy plastic",
        ...               [0.708, 3.875], rgb=[0.6, 0.85, 0.18], shots=[take.shot(2), take.shot(3)],
        ...               protect=["silver sedan"], prompt=prompt, room="object")
    """
    _tries("replace", 1 if tries is None else tries)
    video = video_of(video)
    outside = getattr(video, "outside", False) and of is None and not probe and not set(knobs) - set(IMPORTED_KNOBS)
    if outside:
        what, words = _implicit_words(what, words, at, when, shots)
    given = dict(rgb=rgb, shots=shots, at=at, protect=() if (parts is not None and protect is None) else protect,
                 of=of, name=name, words=words, kind=kind, expect=expect, **knobs)
    if outside and (words is not None or isinstance(what, Grounded)):
        if shape == "new" and route not in (None, "box"):
            raise EditError(f'{name}: shape "new" is route "box" (the box round the old object drawn from noise), not {route!r}')
        edit = Edit.replace(what, into, when, **{k: v for k, v in given.items() if k not in knobs})
        return _appearance("replace", video, edit, prompt, dry_run, "box" if shape == "new" else route, tries, verify, recolour,
                           seeds, leave, context=context, parts=parts, **knobs)
    edit = Edit.replace(what, into, when, shape=shape or "same", **given)
    if route is not None or recolour or seeds is not None:
        said = "route" if route is not None else "recolour" if recolour else "seeds"
        raise EditError(f"{name}: {said} is for a clip from outside in words (words=, or a Grounded; shape \"same\", no knobs, "
                        "probe or of); this replace runs in the latent")
    first = _render("replace", video, [edit], prompt, probe, dry_run, tries=tries or 1)
    if not (refill and isinstance(first, Run) and first.met is not False and not probe):
        return first
    return refilled(first, name, query=grounding.query_of(into)[0] if edit.kind == "replace_shape" else None)


@_waits
def batch(video, edits, prompt=None, probe=False, dry_run=False):
    """Render several edits of a take in one pass: one render instead of one each, every edit checked.

    Args:
        video: the Take (or a Run) to edit.
        edits: Edit values (Edit.remove(...), Edit.move(...), Edit.mirror(...), Edit.count(...),
            Edit.replace(...); their arguments are the actions'), each with its own name.
        prompt: the take's prompt with every edit's words changed (reword), or pairs or a Reworded as remove's; by
            default, with edits in words, the take's prompt reworded for each (where you judge, for your decision
            first).
        probe: stop two steps after the earliest entry and show each edit's previews.
        dry_run: build and show every mask, render nothing (a Preview).

    Returns:
        Run: met is True when every edit's check passed; checks and next_try are per edit name. run.retry(edit=name)
        renders a failed edit again with its next try, the others replayed as this run made them.

    Example:
        >>> run = batch(take, [Edit.remove("person", at=runner, push=["curious bystanders"]),
        ...                    Edit.mirror("man. woman. yellow raincoat.", take.shot(1), group=True)], prompt=prompt)
        >>> run.checks["remove"]["met"], run.checks["mirror"]["met"]
    """
    return _render("batch", video, list(edits), prompt, probe, dry_run)


@_waits
def retry(run, edit=None, **knobs):
    """Render a run's edit again: with its next try's knobs (run.next_try), or with the knobs given over its own.

    Args:
        run: a Run of remove, move, mirror, count, replace or batch; a refilled one (replace's second pass, refill)
            retries its first pass and refills that again, or returns it, said why, when the refill cannot follow it
            (as replace does); a restyle or add_effect run is sent again as it was, with other entry, seed, strength
            or rgb; a restyle_by_draft run with another start; a restyle_by_repair run with another start or
            pull_strength, with room (a new outline), or with protect (a part seen changed on its frames held, the same
            start), or drafted (route
            "draft": restyle_by_draft); a remove_by_repair run with another start or cast, or by the clip's own layers
            (route "layers": remove_by_layers).
        edit: for a batch, the edit's name (default the one that failed; of a refilled batch, else its replacement);
            the others are replayed as the run made them, so they stay exactly as they were.
        knobs: knobs to set (default the next try's: for a new look that did not take, an earlier entry, then a
            higher strength; for one that took without its object's motion, a later entry; for restyle_by_draft a
            later or an earlier start; for restyle_by_repair room, an earlier first pass, a stronger pull, then route "draft"
            for a plain colour; for remove_by_repair route "layers" where it was drawn back and other frames show its
            place, cast where a shadow is left).

    Returns:
        Run, checked as the first was, and not met while the shots its edits in words left unedited stay so
        (run.unedited); given no knobs, a run with no next try (it passed, or its recipe's tries are made) returns a
        Pending: .resolve(grow=2) tries it again with your knobs.

    Example:
        >>> run = remove(take, "person", at=runner, push=["curious bystanders"], prompt=prompt)
        >>> if not run.met:
        ...     run = run.retry()                  # e.g. grow=2 for a faint remnant
        >>> look = restyle(take, "person", "a ninja in a black hooded suit", take.shot(1), prompt, strength=1,
        ...                rgb=[0.05, 0.05, 0.06])
        >>> if look.checks.get("motion", {}).get("met") is False:
        ...     look = look.retry(entry=2)         # a later entry keeps more of the take's motion
    """
    _LEFT.get().extend(run.unedited)
    if run.call.get("tool") in ("place_reference", "edit_region"):
        from freedirector.edit.operations.film import again
        return again(run, knobs)
    passed = "passed its check" if run.met else "has no next try left"
    if not run.edits and run.call.get("tool") == "restyle_by_draft":
        knobs = knobs or (run.next_try or {}).get("knobs")
        said = "give start (3 reshapes more, 5 keeps more of the motion)"
        if not knobs:
            raise _no_try(run, f"restyle_by_draft {passed}: {said}")
        if set(knobs) != {"start"}:
            raise EditError(f"retry: restyle_by_draft takes start alone: {said}")
        c = run.call
        args = {**c["args"], **knobs, "verify": True}
        return draft_checked(chain_run(c["action"], "restyle_by_draft", c["video"], args, "take", False),
                             knobs["start"])
    if not run.edits and run.call.get("tool") == "restyle_by_repair":
        knobs = knobs or (run.next_try or {}).get("knobs")
        said = ("give route (\"cells\": from noise in its own place, \"box\": in the box round it, \"over\": painted and drawn over it, "
                "\"draft\" alone: restyle_by_draft paints it on the clip's own pixels), start (over it: a later one keeps more of its "
                "outline and moves), seed (from noise: another draws another one), pull_strength (7 draws the new look in harder) or "
                "protect (a part you see changed, e.g. [\"face\"], held)")
        if not knobs:
            raise _no_try(run, f"restyle_by_repair {passed}: {said}")
        if not (set(knobs) <= {"route", "start", "seed", "pull_strength", "protect"}) or knobs.get("route") == "draft" and len(knobs) > 1:
            raise EditError(f"retry: restyle_by_repair takes route, start, seed, pull_strength and protect: {said}")
        return _redrafted(run) if knobs.get("route") == "draft" else repaired_again(run, **knobs)
    if not run.edits and run.call.get("tool") == "remove_by_repair":
        knobs = knobs or (run.next_try or {}).get("knobs")
        said = ("give start (2 keeps more of the clip's layout in its place), cast (\"shadow\", or the cast tool's "
                "masks) or route=\"layers\" (remove_by_layers fills its place from other frames)")
        if not knobs:
            raise _no_try(run, f"remove_by_repair {passed}: {said}")
        if not (set(knobs) <= {"start", "cast"} or knobs == {"route": "layers"}):
            raise EditError(f"retry: remove_by_repair takes start and cast, or route \"layers\" alone: {said}")
        if "route" in knobs:
            return _relayered(run)
        c = run.call
        again = removal_checked(chain_run(c["action"], "remove_by_repair", c["video"], {**c["args"], **knobs}, "take",
                                          False))
        return dataclasses.replace(again, call={**again.call, "edit": c["edit"]}) if c.get("edit") else again
    if not run.edits:
        if run.call.get("tool") != "flowedit":
            raise EditError(f"retry: a {run.action} run is made again by calling {run.action} with other knobs")
        if not knobs and not run.next_try:
            why = ("passed its check" if run.met else
                   f"has no next try left (past strength 1, replace; past entry {kinds.LATEST_FOLLOWED} for the "
                   "motion; in words, its warnings say each try)")
            raise _no_try(run, f"{run.action} {why}: give knobs (entry, seed, strength, rgb)")
        return flowedit_again(run, **(knobs or run.next_try["knobs"]))
    if run.action == "refill":                      # its first pass again, then refilled as before
        first, how = run.call["first"], run.call["refill"]
        if edit is None and len(run.edits) > 1:
            failed = [e.name for e in run.edits if (run.checks.get(e.name) or {}).get("met") is False]
            edit = failed[0] if len(failed) == 1 else how["edit"]
        name = edit if len(first.edits) > 1 else first.edits[0].name
        check = (first.checks.get(name) or {}) if len(first.edits) > 1 else first.checks
        if not knobs and check.get("met") is True:
            raise _no_try(run, f"{run.id} refilled {first.id}, whose {name} met its check and so has no next try: "
                               f"give knobs (they retry {first.id}, then refill it again), or "
                               "refill(run.call['first'], seed=2) to draw the gap again")
        again = retry(first, edit=edit, **knobs)
        if not isinstance(again, Run) or again.met is False:
            return again
        return refilled(again, how["edit"], how["query"], how["entry"], how["seed"], how["push_strength"])
    if len(run.edits) == 1:
        old, nxt = run.edits[0], run.next_try
    else:
        failed = [e.name for e in run.edits if (run.checks.get(e.name) or {}).get("met") is False]
        chosen = edit or (failed[0] if len(failed) == 1 else None)
        if chosen not in {e.name for e in run.edits}:
            raise EditError(f"retry: name the edit to retry (edit=), one of {[e.name for e in run.edits]}")
        old = next(e for e in run.edits if e.name == chosen)
        nxt = (run.next_try or {}).get(chosen)
    if not knobs and not nxt:
        met = (run.checks.get(old.name, run.checks) or {}).get("met") is True
        why = "passed its check" if met else "has no next try left in its recipe"
        raise _no_try(run, f"{old.name} {why}: give knobs, or try another action")
    new = old.with_knobs(**knobs) if knobs else dataclasses.replace(old, knobs=dict(nxt["knobs"]))
    prompt, video = run.call["args"].get("prompt"), run.call["video"]
    if len(run.edits) == 1:
        return _render(run.action, video, [new], prompt, run.probe, False)
    replayed = [e for e in run.edits if e.name != new.name]
    carried = {e.name: run.checks.get(e.name, {}) for e in replayed}
    return _render(run.action, video, [new], prompt, False, False, carried=carried, resume=(run, replayed))


def _flowedit(action, video, kind, query, words, phrase, when, prompt, source_prompt, at, shots, protect, of, trail,
              entry, seed, dry_run, name, strength=0, rgb=None, expect=None):
    """A new look or an effect by FlowEdit (render_flowedit): one look-edit entry, located as a kind locates its
    object (object_of's query and words); in words, grounded first as the actions' objects are (the whole object: the
    jet, whose effect is its engine's fire), its prompt reworded, an effect's trail its own motion's (2) unless given.
    A look's strength above 0 blends in its replacement's redraw, its cells painted rgb first (in words by default
    Qwen3-VL's colour of the phrase). Its check asks about expect where given, else the phrase."""
    video = video_of(video)
    e, notes, changes = Edit(kind, request(query, when, at=at, shots=shots, protect=protect, of=of, phrase=phrase,
                                           trail=trail, rgb=None if rgb is None else list(rgb), words=words,
                                           expect=expect), {}, name), (), ()
    if _high(e):
        (e,), notes, changes = _aimed(action, video, [e])
        if kind == "effect" and trail is None:
            e = dataclasses.replace(e, request={**e.request, "trail": 2})
        if strength and rgb is None:
            rgb, said = colour(phrase)
            e, notes = dataclasses.replace(e, request={**e.request, "rgb": rgb}), notes + (said,)
    if not isinstance(prompt, str) and (prompt is not None or changes):
        prompt, reworded, applied = _reworded(action, video, changes, prompt)
        notes += reworded
        (e,) = _pulled([e], changes, prompt, applied)
    _unsaid(action, [e], prompt, notes)
    out = render_flowedit(action, video, e, prompt, source_prompt, entry, seed, strength, name, dry_run)
    return dataclasses.replace(out, warnings=out.warnings + notes) if notes else out


@_waits
@documented(latent=LOOK_LATENT)
def restyle(video, what=None, into=None, when=None, prompt=None, at=None, shots=None, protect=None, of=None,
            source_prompt=None, entry=None, seed=None, strength=None, rgb=None, dry_run=False, name="look", words=None,
            kind=None, expect=None, tries=None, verify=False, route=None, seeds=None, leave=None, start=None,
            pull_strength=None, context=None, *, parts=None):
    """Give an object a new colour, material or surface. On an imported clip, restyle(clip, "white robe", "red")
    grounds the robe and drafts a red robe. Giving a detector query with when or at, or specifying entry, seed,
    strength, source_prompt or of, uses FlowEdit. Generated takes use FlowEdit.

    In the latent: {latent}. With strength, its share of each step is the replacement's: the object's cells painted rgb
    at the entry step on the take's own noise and redrawn with into pulled in, their coarse colour held to the paint
    from step 3.

    Args:
        video: the Take, or the Run (a pass) to give the look.
        what: the object in the detector's words ("raincoat"), or a Grounded; or none, with words.
        words: the object as a person names it ("the yellow raincoat"), grounded first: the shots it is confirmed in,
            its points, the prompt reworded.
        kind: as remove's.
        into: the whole object in its new look, in the prompt's words ("a bright blue raincoat"); for a part, still
            the whole ("a toy dinosaur with rounded plastic toes"): the check asks whether the object became it.
        expect: as replace's: what its check asks about where into says more (default into).
        when: its shot or [t0, t1] (in words, the shots it is confirmed in).
        prompt: the source's prompt with only the look's words changed (reword), or pairs or a Reworded as remove's;
            by default, in words, the source's reworded for the look (where you judge, for your decision first).
        at, shots, protect, of: as replace. FlowEdit holds nothing by default.
        route, seeds, verify: as replace on imported clips: a new look by default "repair" (restyle_by_repair: painted, then
            drawn from step 4), a plain colour "draft" (the tint); "draft" for a new look paints it and repairs from 4.
        source_prompt: a clip from outside: the clip written out in full (clothes, poses, objects, camera, light).
        entry: the step it enters at, 1-3: 1 changes the most; a later one keeps more of the take's motion of the
            object and may weaken the new look.
        seed: the noise each step draws.
        strength: the replacement's share of each step, 0..1: 0 FlowEdit alone (the object kept, its look changed), 1
            the replacement's redraw alone (the object itself changed), between both at once; a higher one takes a
            look that does not take at 0 (the motion is the entry's knob, not this one). A step costs 2 model calls
            at 0, 1 at 1 and 3 between.
        rgb: the new look's main colour, [r, g, b] in 0..1, painted first when strength is above 0 (by default in
            words, Qwen3-VL's colour of into).
        dry_run, name: as remove.
        tries: how many tries the call makes itself, the first included (default 1: below; on an imported clip in words, as
            replace's).

    Returns:
        Run: met is True when the new look holds (the frame alone and beside the source's both answer yes at three
        times) and the object's outline follows the take's (checks["motion"]). One that fails says its next knobs in
        next_try (retry takes them): for a look that did not take, an entry earlier at its strength (down to 1), then
        a strength up (0.5, then 1), past 1 none (a replacement of the same shape is replace's); for one that took
        without its object's motion, an entry later at its strength (2, then 3). Given tries above 1 a look that did
        not take is tried again by the call itself, from an earlier entry, then stronger (the first call sent again,
        its object and prompt as they were; from entry 3 the entries 2 and 1 come first, so the fourth try is the
        first stronger one), then past strength 1 as a replacement of the same shape (replace: the box round it
        redrawn, then refilled: two renders); one whose look held without its motion comes back with its
        next_try for you (retry), its later entries tried too only under SEARCH_MOTION. The first run passing both
        ends them, else the best of them comes back (its look held, the motion best followed), each try said in the
        run's warnings with its numbers and kept in run.tries, and its next_try the walk's next from all the tries, None when none is left between the
        two sides. A try that cannot be made, or that the session's renders leave no room for, leaves the last run,
        said why.

    Example:
        >>> blue = restyle(run, "raincoat", "a bright blue raincoat", take.shot(1),
        ...                run.reword({"yellow raincoat": "bright blue raincoat"}), strength=0.5, rgb=[0.1, 0.3, 0.9])
    """
    _tries("restyle", 1 if tries is None else tries)
    video = video_of(video)
    outside = getattr(video, "outside", False) and all(
        arg is None for arg in (of, source_prompt, entry, strength, None if route else seed))
    if outside:
        what, words = _implicit_words(what, words, at, when, shots)
    query, words = object_of("restyle", what, words, at, kind=kind)
    if not into:
        raise EditError("restyle: give into, the whole object in its new look in the prompt's words")
    if outside and (words is not None or isinstance(query, Grounded)):
        edit = Edit.replace(what, into, when, rgb=rgb, shots=shots, at=at,
                            protect=() if (parts is not None and protect is None) else protect, name=name,
                            words=words, kind=kind, expect=expect)
        return _appearance("restyle", video, edit, prompt, dry_run, route, tries, verify, seeds=seeds, leave=leave, start=start,
                           pull_strength=pull_strength, seed=seed, context=context, parts=parts)
    if any(x is not None for x in (route, seeds, leave, start, pull_strength)):
        raise EditError("restyle: route, seeds, leave, start and pull_strength are for an imported clip in words without FlowEdit knobs or of")
    tries = 1 if tries is None else tries
    entry, seed = 1 if entry is None else entry, 1 if seed is None else seed
    strength = 0.0 if strength is None else strength
    if strength and rgb is None and words is None and not isinstance(query, Grounded):
        raise EditError("restyle: strength paints the new look's colour first: give rgb, [r, g, b] in 0..1 (in words, "
                        "words= or a Grounded, it comes from into's words)")
    run = _flowedit("restyle", video, "look", query, words, into, when, prompt, source_prompt, at, shots,
                    () if protect is None else protect, of, None, entry, seed, dry_run, name, strength, rgb, expect)
    first, tried, runs = run, [], [run]
    rgb = rgb or (run.call["args"]["edits"][0].get("rgb") if isinstance(run, Run) else None)
    while (isinstance(run, Run) and run.met is False and run.call["tool"] == "flowedit" and len(runs) < tries
           and (retries.SEARCH_MOTION or not kinds.motion_lost(run.checks))):
        nxt = look_walk([look_try(r.checks, r.knobs) for r in runs])
        if nxt is None:
            break
        w, e, _ = nxt
        how = (f"at strength {w:g}" + (f" from entry {e}" if max(e, run.knobs["entry"]) > 1 else "") if w <= 1 else
               "as a replacement of the same shape")
        if not _room(1 if w <= 1 else 2):
            tried.append(f"{run.id}: not tried again {how}: the session's renders are spent")
            break
        try:
            if 0 < w <= 1 and rgb is None:
                rgb, said = colour(into)
                tried.append(said)
            again = (flowedit_again(run, strength=w, entry=e, rgb=rgb) if w <= 1 else
                     replace(video, what, into, when, rgb=rgb, shots=shots, at=at, protect=protect, of=of,
                             prompt=prompt, name=name, words=words, kind=kind, expect=expect, verify=True))
        except (ToolError, EditError) as err:
            tried.append(f"{run.id}: not tried again {how}: {err}")
            break
        tried.append(f"{run.id}: {look_failure(run.checks)}; tried again {how} in {again.id}")
        run = again
        runs.append(run)
    if len(runs) > 1 and run.met is False and any("motion" in r.checks for r in runs):
        run, said = _best(runs)
        if run.call["tool"] == "flowedit":
            walk = [look_try(r.checks, r.knobs) for r in runs if r.call["tool"] == "flowedit"]
            run = dataclasses.replace(run, next_try=look_next(run.checks, run.knobs, walk))
        tried.append(said)
    return _kept(run, runs, first.warnings + tuple(tried))


@_waits
def recolor(video, what=None, into=None, when=None, **options):
    """Give an object another colour, its shape, surface and moves kept. On an imported clip,
    recolor(clip, "black swan", "white") grounds the swan and paints its tracked surface from its own shading
    in the colour a photograph shows on it (restyle_by_draft, finish tint: nothing rendered), as freedirector edit's recolor does;
    route="repair" redraws it on the clip's latent instead. A take the model made is restyled (FlowEdit).

    Args:
        video: the Take (or a Run) to edit.
        what: the object in words ("black swan"), or a Grounded; or none, with words=.
        into: the new colour ("white", "burgundy") or the object in it ("a white swan").
        when: as replace.
        options: replace's (words, protect, prompt, route, tries, verify, rgb, dry_run, ...); on a take the model
            made, restyle's.

    Returns:
        Run: as replace with recolour=True: painted (0 NFE), looked at beside the original, and where that fails its look
        drawn anew in its colour on the clip's latent, the better of the two kept.

    Example:
        >>> run = take.recolor("black swan", "white")
    """
    if not getattr(video_of(video), "outside", False):
        return restyle(video, what, into, when, **{"name": "recolor", **options})
    return replace(video, what, into, when, recolour=True, **{"name": "recolor", **options})


@_waits
@documented(latent=LOOK_LATENT)
def add_effect(video, on=None, effect=None, when=None, prompt=None, trail=None, at=None, shots=None, protect=(),
               of=None, source_prompt=None, entry=1, seed=1, dry_run=False, name="effect", words=None, kind=None,
               expect=None):
    """Add an effect on an object or a part of it that moves with it: fire, smoke, light (FlowEdit).

    In the latent: {latent}.

    Args:
        video: the Take or the Run to give the effect.
        on: the object in the detector's words ("airplane"), or a Grounded; or none, with words.
        words: the object as a person names it ("the jet"), the whole object even for a part's effect, grounded
            first: the shots it is confirmed in, its points, the prompt reworded.
        kind: as remove's.
        effect: the effect in the prompt's words ("engine on fire").
        expect: as replace's: what its check asks about where effect says more (default effect).
        when: its seconds [t0, t1] (in words, the shots it is confirmed in).
        prompt: the source's prompt saying the effect (reword), or pairs or a Reworded as remove's; by default, in
            words, the source's reworded for it (where you judge, for your decision first).
        trail: the region joined to the object's path behind it: n latent frames of its own motion (2: smoke behind
            a train; the default in words), or fixed [dy, dx] shifts ([[0, -0.07], [0, -0.14]] behind a jet flying
            right).
        at, shots, protect, of: as replace (of: the engine of the airplane).
        source_prompt, entry, seed, dry_run, name: as restyle.

    Returns:
        Run: met is True when the effect is seen at three times, alone and beside the source.
    """
    query, words = object_of("add_effect", on, words, at, arg="on", kind=kind)
    if not effect:
        raise EditError("add_effect: give effect, the effect in the prompt's words")
    return _flowedit("add_effect", video, "effect", query, words, effect, when, prompt, source_prompt, at, shots,
                     protect, of, trail, entry, seed, dry_run, name, expect=expect)
