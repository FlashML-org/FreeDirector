# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Shared decisions for one subject edit on an imported clip.

edit_subject (freedirector edit and the file agent, freedirector/video_agent/workflow/subject.py) and the Python actions in words on an
imported clip (freedirector/edit/planning/imported.py) plan an appearance change or a removal here. The plan is pure and costs
nothing. Each caller keeps its own lifecycle: how it finds the subject, which prompt it renders under, what it
protects and how it runs, finishes and reports the edit.

A new look has four ways (route), the first three restyle_by_repair's on the clip's own latent, all but the subject's place
shown to the model clean:
  cells   drawn from noise in the old one's own place: nothing of the old one stays, its neighbours do. A new object's first.
  box     the same in the box round it, for a new outline the old one cannot hold. What else the box shows is drawn again too.
  over    painted in the new look's main colour, then drawn over: the old one's outline, stance and moves stay. A new
          surface's first.
  draft   Use restyle_by_draft on the original pixels. For plain colour changes, tint preserves shading and
          surface detail without denoising. A named source colour selects bright, neutral or hue-matched pixels,
          falling back to the dominant class when too few pixels match. Generative refinement enters at step 5
          for recolour, step 4 for restyling and step 3 for replacement.
"repair" names the change's first way of the three. A removal takes the clip's own layers (route "layers": remove_by_layers,
the camera chosen per shot unless given: track for a camera that pans, follows or travels), and the model draws only what no
frame shows, when that is more than a sliver of the object's place (draw false: never, true: however little); route "repair"
redraws its whole place on the clip's own latent (remove_by_repair) and goes to the layers where it was drawn back and other
frames show its place. Which way a take that shows a defect should be made again is the defects' table's
(freedirector/harness/rendering/ladders.py FIXES), one for a call's own further takes, for the agent and for the Recipes."""
from dataclasses import dataclass

APPEARANCE = ("recolor", "restyle", "replace")
START = {"recolor": 5, "restyle": 4, "replace": 3}
ROUTE = {"recolor": "draft", "restyle": "over", "replace": "cells"}      # a new look's first way
ROUTES = ("cells", "box", "over", "draft", "repair")
REMOVE_ROUTES = ("layers", "repair")
TAKES = 3           # Initial appearance edit plus at most two further candidates.
DRAWINGS = 2        # Allow a second drawing of the unseen background after a failed check.
REMOVAL_TRIES = 2   # A repair can retry with layers if another frame shows the missing background.


@dataclass(frozen=True)
class Draft:
    """One planned appearance change. phrase is the whole subject in its new look, what the prompt says and the colour tool
    is asked about. colour is the colour its words name, RGB fractions for an exact CSS name, else the words, or None.
    options are the shared settings of restyle_by_draft. route is the first way (ROUTES). plain: its words ask only for another colour and name no object."""
    change: str
    phrase: str
    colour: list[float] | str | None
    options: dict
    route: str = "draft"
    plain: bool = False


def way(change, route=None):
    """A route's name and the settings of restyle_by_repair that make it (None: the draft's). paint: the subject is painted first."""
    route = ROUTE[change] if route is None else route
    if route == "repair":
        route = "over" if ROUTE[change] == "draft" else ROUTE[change]
    return route, {"cells": dict(start=0), "box": dict(room=True), "over": dict(paint=True), "draft": None}[route]


def draft(query, target, action=None, *, verify=False, seeds=None, tries=1):
    """Plan turning `query` into `target`. Without an action the words decide: a colour of the subject is a
    recolour and anything else a replacement. A restyle to a plain colour is a recolour. recolor and replace are
    taken as given. seeds are the draft's candidates and tries the call's own next tries: either checks each draft,
    and a recolour's candidates are refined inside its paint."""
    from freedirector.harness.targeting import appearance

    if action not in (None, *APPEARANCE):
        raise ValueError(f"appearance change {action!r}: one of {', '.join(APPEARANCE)}")
    owner, subject, old = appearance.surface(query)
    colour = appearance.color_request(subject, target)
    if action == "recolor" and colour is None and len((target or "").split()) == 1:
        colour = target.strip()             # a colour name the colour tool reads ("burgundy" is no CSS name)
    change, plain = action or "replace", colour is not None
    if action in (None, "restyle") and colour is not None:
        change = "recolor"
    if change == "replace" and colour is None:
        # A leading literal colour can guide the draft without shortening the replacement prompt.
        _, _, colour = appearance.surface(target)
    words = appearance.describe(owner, subject, target, change)
    options = dict(new_query=words["new_query"], verify=verify or tries > 1, start=START[change], select="dominant")
    if seeds:
        options["seeds"] = list(seeds)
    if change == "replace":
        options["finish"] = "replace"
    if change == "recolor":
        options["finish"] = "refine" if seeds or tries > 1 else "tint"
        if old is None:
            options["select"] = "all"
        elif isinstance(old, list):
            if max(old) == min(old):
                options["select"] = "bright" if old[0] >= .75 else "neutral"
            else:
                options.update(source_rgb=old, source_near=True)   # a colour word's hue, not a measured swatch
    return Draft(change, words["phrase"], colour, options, ROUTE[change], plain)


def removal(protect=(), camera=None, cast=None):
    """remove_by_layers settings every surface shares: the camera chosen per shot unless given, what stands in front
    held, and a shadow or reflection taken with the subject only when asked."""
    out = dict(camera=camera or "auto")
    if protect:
        out["protect"] = list(protect)
    if cast:
        out["cast"] = cast
    return out
