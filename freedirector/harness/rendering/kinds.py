# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Edit builders used by the action tools in tools/actions.py.
Each builder turns a subject, time range, location and requested changes into the state
operation, render region and text steering for the worker. These implementations provide
the settings used by the agent's advisory recipes.

The first attempt uses the take's original noise, its own background for a still camera
and gentle guidance. Each later attempt changes one setting, such as guidance strength
or entry step, so the effect can be compared. Attempts are one-based. Explicitly named
knobs override their defaults.

An edit is one of three levels. Level 1 moves what is there, copies it or takes it out (remove, mirror, move, count,
duplicate): a state op,
the prompt changed only in the places and numbers it states. Level 3 makes an object another (replace,
replace_shape): the box round it re-rendered (or its own cells: room object), the new words steered in. Both are
kinds of branch (KINDS). Level 2 gives the same object a new look, its shape kept (a colour, a material, an effect on
it): FlowEdit, in the object's own cells (LOOKS, look_region: the flowedit tool); a look's strength above 0 blends in
replace's redraw of those cells, which changes the object itself (look_redraw)."""
import copy
import json
from dataclasses import dataclass
from typing import Callable

from freedirector.harness.registry import validate


@dataclass(frozen=True)
class Knob:
    """A setting an agent may give an edit by name: its value's schema and what it changes in the latent."""
    schema: dict
    does: str


KNOBS = {
    "entry": Knob({"type": "integer", "minimum": 1, "maximum": 6},
                  "the denoising step (of 8) the edit enters at: its state op acts on the state entering it and its "
                  "region is re-rendered from there. 1 redraws the most (a new object), 2 the scene round a moved "
                  "subject, 3-4 keep more of the take (a small or far subject the model pulls back from 2; a "
                  "replacement's object's own motion, which it may weaken the new look to keep), 5-6 only "
                  "harmonise"),
    "seed": Knob({"anyOf": [{"type": "integer"}, {"type": "string", "enum": ["take"]}]},
                 "the noise the re-rendered cells get: take (the take's own, its origin noise) keeps the result "
                 "closest to the take; a number draws other noise, for a result right in kind but wrong in detail"),
    "grow": Knob({"type": "integer", "minimum": 0, "maximum": 4},
                 "the 32 px cells the re-rendered region reaches past the object's outline"),
    "fill": Knob({"type": "string", "enum": ["auto", "plate", "knn", "hold"]},
                 "what goes where the subject was: plate, the take's own background (each place's mean over the "
                 "frames that show it: a still camera); knn, nearby background with fresh noise (a moving camera); "
                 "hold (remove only), nearby background copied in and held at every step, nothing new drawn there; "
                 "auto, plate when the camera is still and the take shows half the place, else knn"),
    "push_strength": Knob({"type": "number", "maximum": 0},
                          "the attention bias on the push words where the object was: each -2 gives them about 7 "
                          "times less attention there"),
    "pull_strength": Knob({"type": "number", "minimum": 0},
                          "the attention bias on the phrase inside its region (the new place, the box)"),
    "refine": Knob({"type": "boolean"},
                   "at step 3 (or the entry step, if later) the subject is found again in the predicted frame and "
                   "the region cut to it"),
    "lock": Knob({"type": "boolean"},
                 "from step 3 (or the entry step, if later) the region's coarse colour is held to its painted "
                 "outline"),
    "paint": Knob({"type": "boolean"},
                  "the old outline is painted in the new rgb before the redraw, so the new object takes its place"),
    "room": Knob({"type": "string", "enum": ["box", "object"]},
                 "the region redrawn: box, the box round the object in each latent frame (space for a new shape; "
                 "whatever else the box holds is drawn again too); object, its own cells grown by grow (the rest "
                 "kept)"),
}


@dataclass(frozen=True)
class Recipe:
    """A kind of edit: what it is for and does to the latent, its first try's settings, its knobs (each to its place
    in the settings), its tries after the first ((the knobs it changes, the failure it answers), in order), the
    entry's fields it reads and needs beyond the common ones, and its builder: (entry, settings, object) -> the
    edit's mask, state ops and steering."""
    about: str
    latent: str
    settings: dict
    knobs: dict
    tries: tuple
    uses: tuple
    needs: tuple
    build: Callable


def points_of(at):
    """An entry's points on its object: none, one [x, y, t], or several [[x, y, t], ...] (one per stretch of a shot
    the tracker would lose it in)."""
    if not at:
        return []
    return [list(p) for p in at] if isinstance(at[0], (list, tuple)) else [list(at)]


def detector(query, within, mask, near=None, group=False, protect=None):
    """The object's tracked detector leaf in one shot, as the kind masks it."""
    leaf = {"query": query, "track": True, "grid": "latent", "within": list(within), **mask}
    leaf.update({"near": list(near)} if near else {"all": True} if group else {})
    leaf.update({"protect": list(protect)} if protect else {})
    return {"detector": leaf}


def _union(parts):
    return parts[0] if len(parts) == 1 else {"union": parts}


def _shot_points(points, shots):
    """Assign tracked points to explicit half-open shots using native 24 Hz rounding."""
    from freedirector.harness.composition import layertools
    return layertools._shot_points(points, shots)


def _object(entry, mask, group=False):
    """An entry's object: its tracked detector in each shot (on each point given there, else the one box found, or
    every box with group), its cells as `mask` says, its protected objects left out; with `of`, only its cells on or
    beside that other object."""
    shots = entry.get("shots") or [entry["time"]]
    points, group = points_of(entry.get("at")), entry.get("group", False) or group
    leaves = []
    if entry.get("kind") in ("remove", "move", "mirror") and entry.get("shots") and points:
        groups = _shot_points(points, shots)
    else:
        groups = [[p for p in points if w[0] <= p[2] <= w[1]] for w in shots]
    for w, mine in zip(shots, groups):
        leaves += ([detector(entry["query"], w, mask, p, False, entry.get("protect")) for p in mine] if mine else
                   [detector(entry["query"], w, mask, None, group, entry.get("protect"))])
    obj = _union(leaves)
    if entry.get("of"):
        holder = _union([detector(entry["of"], w, {"min_share": 0.02, "dilate": OF_REACH}, None, True) for w in shots])
        obj = {"intersect": [obj, holder]}
    return obj


def _in_shots(entry, mask, grow):
    """Grow object masks separately within each shot. Include temporal neighbours in the
    replacement region and painted outline to cover brief tracking gaps without spilling over cuts."""
    shots = entry.get("shots") or [entry["time"]]
    return _union([{"intersect": [{**_object(dict(entry, shots=[w]), mask), **grow},
                                  {"box": [0, 0, 1, 1], "time": list(w)}]} for w in shots])


def _remove(entry, s, obj):
    """The object's cells take the background (the op's fill), its words pushed out of them."""
    return {"mask": {**obj, "feather": 1}, "state_ops": [{**s["op"], "mask": obj}],
            "region_bias": [{"phrase": w, "inside": s["push"]} for w in entry.get("push") or []]}


def _mirror(entry, s, obj):
    """The subject's cells flipped about the frame's centre; its old place and its mirror image re-rendered."""
    edit = {"mask": {"union": [obj, {**obj, "flip": True}], "feather": 1}, "state_ops": [{**s["op"], "mask": obj}]}
    if s.get("refine"):
        edit["refine"] = {**s["refine"], "query": entry["query"], "with": obj}
    return edit


def _move(entry, s, obj):
    """The subject's cells shifted dx; the phrase pulled into the new place, the push words out of the old one."""
    new = {**obj, "shift": [0, entry["dx"]]}
    old = {"minus": [obj, {**new, "dilate": 1}]}
    pull = [{"phrase": entry["phrase"], "inside": s["inside"], "region": new}] if entry.get("phrase") else []
    return {"mask": {"union": [obj, new], "feather": 1}, "state_ops": [{**s["op"], "dx": entry["dx"], "mask": obj}],
            "region_bias": pull + [{"phrase": w, "inside": s["push"], "region": old} for w in entry.get("push") or []]}


def _count(entry, s, obj):
    """Every instance's cells get fresh noise: drawn again under the prompt's new number."""
    return {"mask": {**obj, "feather": 1}, "state_ops": [{**s["op"], "mask": obj}]}


def _duplicate(entry, s, obj):
    """The instance's cells copied dx into a new place, the instance kept as it is; only the copy's place
    re-rendered, the phrase pulled in there."""
    new = {**obj, "shift": [0, entry["dx"]]}
    pull = [{"phrase": entry["phrase"], "inside": s["inside"], "region": new}] if entry.get("phrase") else []
    return {"mask": {**new, "feather": 1}, "state_ops": [{**s["op"], "dx": entry["dx"], "mask": obj}],
            "region_bias": pull}


def _replace(entry, s, obj):
    """The room (the box round the object, or its own cells) re-noised, its old outline painted in the new colour,
    the phrase pulled in, its coarse colour locked from step 3."""
    room = _in_shots(entry, s["mask"], s["room"])
    op = {**s["op"], "mask": room}
    if s.get("paint"):
        op.update(fill_rgb=list(entry["rgb"]), blur_mask=_in_shots(entry, s["mask"], {"temporal": 1}))
    edit = {"mask": {**room, "feather": 1}, "state_ops": [op],
            "region_bias": [{"phrase": entry["phrase"], "inside": s["inside"], "outside": 0.0}]}
    if s.get("lock"):
        edit["lock"] = dict(s["lock"])
    return edit


BASE_KNOBS = {"entry": ("start",), "seed": ("op", "seed")}    # every kind but duplicate (its copy keeps its noise)

KINDS = {
    "remove": Recipe(
        about="a person or object taken out, the background in its place",
        latent="at the entry step the object's cells (its tracked mask, grown by grow) take the background: fill "
               "plate puts the take's own background there and holds the cells the take shows to it at every step, "
               "re-rendering only the hole's border; knn copies nearby background in under the op's noise and "
               "re-renders the region; hold copies the take's nearby background in and holds it at every step. The "
               "push words are steered out of the region from the entry step on",
        settings={"start": 1, "mask": {"min_share": 0.02, "dilate": 1, "temporal": 1},
                  "op": {"type": "remove", "fill": "auto", "seed": "take"}, "push": -2},
        knobs={**BASE_KNOBS, "grow": ("mask", "dilate"), "fill": ("op", "fill"), "push_strength": ("push",)},
        tries=(({"seed": 2}, "the background where it was smeared or repeated"),
               ({"grow": 2}, "a faint remnant at its old place"),
               ({"push_strength": -4}, "it grows back whole"),
               ({"push_strength": -6}, "it grows back whole at push_strength -4")),
        uses=("push",), needs=("at",), build=_remove),
    "mirror": Recipe(
        about="a subject, or a group, swapped left-right inside its shot, the scene kept",
        latent="at the entry step the subject's cells, signal and noise, are flipped about the frame's vertical "
               "centre into their mirror image; the cells it leaves take the background (fill), and its old place "
               "and its mirror image are re-rendered from there; refine cuts the region to the subject found again "
               "at step 3",
        settings={"start": 2, "mask": {"min_share": 0.2, "dilate": 1},
                  "op": {"type": "mirror", "fill": "auto", "seed": "take"},
                  "refine": {"at": 3, "dilate": 1, "margin": 1}},
        knobs={**BASE_KNOBS, "grow": ("mask", "dilate"), "fill": ("op", "fill"), "refine": ("refine",)},
        tries=(({"seed": 2}, "figures or smudges where a subject stood, or a poor swap"),
               ({"refine": False}, "the refine cut away a part of a person")),
        uses=(), needs=(), build=_mirror),
    "move": Recipe(
        about="a subject, or a group, shifted sideways inside its shot; its phrase (the prompt's words for where it "
              "now is) steered into its new place, its push words out of the old one; a small or far subject the "
              "model pulls back at step 2 stays where it is put from a later entry",
        latent="at the entry step the subject's cells, signal and noise, are shifted dx of the frame's width; the "
               "cells it leaves take the background (fill), and its old and new place are re-rendered from there, "
               "the phrase pulled into the new place (pull_strength) and the push words out of the old one "
               "(push_strength)",
        settings={"start": 2, "mask": {"min_share": 0.2, "dilate": 1},
                  "op": {"type": "move", "fill": "auto", "seed": "take"}, "inside": 2, "push": -2},
        knobs={**BASE_KNOBS, "grow": ("mask", "dilate"), "fill": ("op", "fill"), "pull_strength": ("inside",),
               "push_strength": ("push",)},
        tries=(({"pull_strength": 3}, "pulled back to the old place"),
               ({"entry": 3}, "pulled back at pull_strength 3"),
               ({"entry": 4}, "pulled back from step 3"),
               ({"push_strength": -4}, "moved, but a ghost of it at the old place")),
        uses=("dx", "push", "phrase"), needs=("dx",), build=_move),
    "count": Recipe(
        about="the number of an object changed (more, fewer, none): every instance's area re-rendered from step 1 "
              "under the prompt's new number, the instances kept named in protect",
        latent="at the entry step every instance's cells (every box of the query, grown by grow) get fresh noise "
               "(seed) and are drawn again under the prompt's new number, the protected ones held",
        settings={"start": 1, "mask": {"dilate": 2}, "op": {"type": "renoise", "seed": "take"}},
        knobs={**BASE_KNOBS, "grow": ("mask", "dilate")},
        tries=(({"seed": 2}, "the number is wrong"), ({"seed": 3}, "the number is wrong at seed 2")),
        uses=(), needs=(), build=_count),
    "duplicate": Recipe(
        about="one more of an object: a copy of one instance (the point's) put dx of the frame's width beside it, the "
              "instance and the rest of the take kept; its phrase (the prompt's words for the copy or its place) "
              "steered into the copy's place. Fewer is a removal of the ones meant",
        latent="at the entry step the instance's cells, signal and noise, are copied dx of the frame's width into the "
               "new place (the instance kept as it is), and only the copy's place is re-rendered from there, the "
               "phrase pulled in (pull_strength)",
        settings={"start": 2, "mask": {"min_share": 0.2, "dilate": 1}, "op": {"type": "duplicate"}, "inside": 2},
        knobs={"entry": ("start",), "grow": ("mask", "dilate"), "pull_strength": ("inside",)},
        tries=(({"entry": 3}, "the copy fades into the background (pulled back, as a moved subject is from step 2)"),
               ({"entry": 4}, "the copy still fades after entering at step 3")),
        uses=("dx", "phrase"), needs=("dx",), build=_duplicate),
    "replace": Recipe(
        about="an object turned into another of about its shape and place: the box round it re-rendered (a cell "
              "wider, and over the latent frames beside it), its old outline painted in the new colour (rgb); "
              "what the box holds beyond the new object is drawn with the scene in the same pass. Flat colour in "
              "a bright scene: the tries drop the lock, then the paint",
        latent="at the entry step the room (room box: each latent frame's box round the object, grown by grow, over "
               "the frames beside it; room object: its own cells grown by grow) gets fresh noise (seed), its old "
               "outline painted in rgb first (paint); the room is re-rendered from there with the phrase pulled in "
               "(pull_strength), its coarse colour held to the painted outline from step 3 (lock)",
        settings={"start": 1, "mask": {"min_share": 0.02, "dilate": 0},
                  "room": {"bbox": True, "dilate": 1, "temporal": 1}, "op": {"type": "renoise", "seed": "take"},
                  "paint": True, "inside": 3, "lock": {"from": 3, "blur": 2}},
        knobs={**BASE_KNOBS, "grow": ("room", "dilate"), "room": ("room", "bbox"), "pull_strength": ("inside",),
               "paint": ("paint",), "lock": ("lock",)},
        tries=(({"lock": False}, "the old object's look comes back"),
               ({"paint": False, "lock": False}, "the old look comes back without the lock"),
               ({"pull_strength": 4}, "the new object too faint"),
               ({"seed": 2}, "a smear")),
        uses=("phrase", "rgb", "expect"), needs=("phrase", "rgb"), build=_replace),
    "replace_shape": Recipe(
        about="an object turned into another of a different shape, in the box round it, the old outline not "
              "painted",
        latent="as replace, the old outline not painted and no lock: the new object takes its shape from the prompt "
               "alone, in the box round the old one (grow)",
        settings={"start": 1, "mask": {"min_share": 0.02, "dilate": 0},
                  "room": {"bbox": True, "dilate": 1, "temporal": 1}, "op": {"type": "renoise", "seed": "take"},
                  "inside": 3},
        knobs={**BASE_KNOBS, "grow": ("room", "dilate"), "pull_strength": ("inside",)},
        tries=(({"grow": 2}, "cut at the box's edge"), ({"pull_strength": 4}, "too faint"), ({"seed": 2}, "a smear")),
        uses=("phrase", "expect"), needs=("phrase",), build=_replace),
}

LOOKS = {
    "look": {"about": "the same object with another colour, material or surface, its shape and motion kept (a red "
                      "shirt, the man as a robot in his own pose): its own cells",
             "mask": {"min_share": 0.02, "dilate": 0}},
    "effect": {"about": "an effect on an object or a part of it that moves with it (fire, smoke, light): its cells "
                        "grown a cell and joined to its path behind it (trail)",
               "mask": {"min_share": 0.02, "dilate": 1}},
}

COMMON = ("name", "kind", "attempt", "knobs", "time", "shots", "query", "at", "which", "group", "protect", "of")
OF_REACH = 8            # latent cells an `of` object's mask is grown by: a held sword reaches past its holder
LOOK_USES = {"look": ("phrase", "rgb", "expect"), "effect": ("phrase", "trail", "expect")}
KIND_ONLY = sorted((set(COMMON) | {f for r in KINDS.values() for f in r.uses}) - {"name", "kind", "time"})
SWITCHES = ("refine", "lock", "paint")


def _set(kind, s, name, value):
    """Knob `name` of `kind` set to `value` in settings `s`: a switch on takes the kind's own form, off removes it;
    room box is the box round the object; fill hold is the worker's knn_hold."""
    *path, key = KINDS[kind].knobs[name]
    box = s
    for p in path:
        box = box[p]
    if name in SWITCHES:
        if value:
            box[key] = copy.deepcopy(KINDS[kind].settings[key])
        else:
            box.pop(key, None)
    elif name == "room":
        if value == "box":
            box[key] = True
        else:
            box.pop(key, None)
    else:
        box[key] = "knn_hold" if name == "fill" and value == "hold" else value


def knob_problems(kind, knobs):
    """What is wrong with knobs given to `kind` by name: one it does not take, a value outside its schema."""
    out = []
    for name, value in knobs.items():
        if name not in KINDS[kind].knobs:
            out.append(f"kind {kind} takes no knob {name} (its knobs: {', '.join(KINDS[kind].knobs)})")
            continue
        out += validate(value, KNOBS[name].schema, name)
        if name == "fill" and value == "hold" and kind != "remove":
            out.append("fill hold is remove's: nothing moves into a held place")
    return out


def settings(kind, attempt=1, **knobs):
    """The kind's settings: its first try's, with its try attempt - 1 (attempt k > 1) and then `knobs` set over
    them by name. Refine and lock act at their step or the entry step, the later."""
    recipe = KINDS[kind]
    if not 1 <= attempt <= len(recipe.tries) + 1:
        raise ValueError(f"{kind} has attempts 1-{len(recipe.tries) + 1} (its tries: {tries_said(kind)})")
    errors = knob_problems(kind, knobs)
    if errors:
        raise ValueError("; ".join(errors))
    s = copy.deepcopy(recipe.settings)
    for name, value in {**(recipe.tries[attempt - 2][0] if attempt > 1 else {}), **knobs}.items():
        _set(kind, s, name, value)
    for key, step in (("refine", "at"), ("lock", "from")):
        if key in s and s[key][step] < s["start"]:
            s[key][step] = s["start"]
    return s


def knob_values(kind, s):
    """The value of each of `kind`'s knobs in settings `s` (the inverse of setting them)."""
    out = {}
    for name, (*path, key) in KINDS[kind].knobs.items():
        box = s
        for p in path:
            box = box.get(p, {})
        if name in SWITCHES:
            out[name] = key in box
        elif name == "room":
            out[name] = "box" if box.get(key) else "object"
        else:
            out[name] = "hold" if name == "fill" and box.get(key) == "knn_hold" else box.get(key)
    return out


def _value(v):
    return json.dumps(v) if isinstance(v, bool) or v is None else str(v)


def said(knobs):
    """Knobs as words: "entry 1, seed take, grow 1"."""
    return ", ".join(f"{name} {_value(v)}" for name, v in knobs.items())


def tries_said(kind):
    """A kind's tries after the first, in order, each its knobs: "seed 2; grow 2; ..."."""
    return "; ".join(said(change) for change, _ in KINDS[kind].tries)


def table():
    """The kinds as a markdown table: what each is for, its first try's knobs and its tries after it, one knob
    each, in order."""
    rows = ["| kind | for | first try | then, one knob each |", "|---|---|---|---|"]
    for kind, r in KINDS.items():
        rows.append(f"| {kind} | {r.about} | {said(knob_values(kind, settings(kind)))} | {tries_said(kind)} |")
    return "\n".join(rows)


def reference():
    """Every kind and knob in Markdown. Include its action on the latent, the knobs'
    first values and what each changes, its tries in order with the failure each answers."""
    out = ["# The kinds of edit and their knobs", "",
           "Generated from freedirector/harness/rendering/kinds.py. Each kind describes what it does to the "
           "latent, the knobs an action tool takes by name and the tries in order, one knob each.", ""]
    for kind, r in KINDS.items():
        first = knob_values(kind, settings(kind))
        out += [f"## {kind}", "", f"{r.about}.", "", f"**In the latent:** {r.latent}.", "",
                "| knob | first try | what it changes |", "|---|---|---|"]
        out += [f"| {name} | {_value(first[name])} | {KNOBS[name].does} |" for name in r.knobs]
        out += ["", "**Then, one knob each:**", ""]
        out += [f"{k}. {said(change)}: {failure}" for k, (change, failure) in enumerate(r.tries, 2)]
        out.append("")
    return "\n".join(out)


def problems(entry):
    """What is wrong with an edit-list entry of a kind: a kind not known, a field it needs missing, one it does not
    use, a knob it does not take or a value outside its schema, a shot of a removal without a point on its object."""
    kind = entry.get("kind")
    if kind in LOOKS:
        return [f"kind {kind} is a new look of the same object, its shape kept (level 2): give it to flowedit, on the "
                "pass of this edit list, not to branch"]
    if kind not in KINDS:
        return [f"kind {kind!r} is not one of {', '.join(KINDS)}"]
    recipe = KINDS[kind]
    needed = [k for k in ("time", "query") + recipe.needs
              if entry.get(k) is None and not (k == "at" and entry.get("which"))]
    out = [f"kind {kind} needs " + ("at (points on it) or which (it in words)" if k == "at" else k) for k in needed]
    unused = sorted(set(entry) - set(COMMON) - set(recipe.uses))
    if unused:
        out.append(f"kind {kind} does not use {', '.join(unused)}")
    out += knob_problems(kind, entry.get("knobs") or {})
    points, time = points_of(entry.get("at")), entry.get("time")
    if kind in ("remove", "move", "mirror") and points:
        shots = entry.get("shots")
        if shots:
            from freedirector.harness.registry import ToolError
            try:
                groups = _shot_points(points, shots)
            except ToolError as err:
                out.append(str(err))
            else:
                bare = [w for w, mine in zip(shots, groups) if not mine]
                if bare and kind == "remove":
                    out.append(f"a removal names its object in every shot: no point of `at` falls in {bare}")
        elif kind == "remove":
            bare = [w for w in [time] if w and not any(w[0] <= p[2] <= w[1] for p in points)]
            if bare:
                out.append(f"a removal names its object in every shot: no point of `at` falls in {bare}")
    out += _shots_outside(entry)
    if kind == "count" and points:
        out.append("a count re-renders every instance of its query: it takes no point (at)")
    return out


def look_problems(entry):
    """What is wrong with a flowedit entry: a look not known, a field it needs missing, one it does not use."""
    kind = entry.get("kind")
    if kind not in LOOKS:
        level = f": {kind} is a kind of branch (levels 1 and 3)" if kind in KINDS else ""
        return [f"kind {kind!r} is not one of flowedit's {', '.join(LOOKS)}{level}"]
    out = [f"{kind} needs {k}" for k in ("time", "query", "phrase") if entry.get(k) is None]
    unused = sorted(set(entry) - (set(COMMON) - {"attempt", "knobs"}) - set(LOOK_USES[kind]))
    if unused:
        out.append(f"{kind} does not use {', '.join(unused)}")
    return out + _shots_outside(entry)


def _shots_outside(entry):
    time = entry.get("time")
    beyond = [w for w in entry.get("shots") or [] if time and not time[0] - 0.05 <= w[0] < w[1] <= time[1] + 0.05]
    return [f"shots {beyond} are not inside the edit's time {time}: each shot is a part of it"] if beyond else []


def _edit(entry, s):
    """(edit, object mask) for an entry of a kind under settings `s`."""
    kind = entry["kind"]
    obj = _object(entry, s["mask"], kind == "count")
    return {"name": entry["name"], "start": s["start"], "time": list(entry["time"]),
            **KINDS[kind].build(entry, s, obj)}, obj


def expand(entry):
    """(edit, info) for an edit-list entry of a kind: the edit branch renders, and its kind, attempt, the knobs it
    gave, its settings, the next try that changes the edit (its attempt, its change and the failure it answers;
    None when none is left) and the object's mask, for its check. The next try is the first later one whose change,
    over the knobs in force (the attempt's and those given), changes the edit, whose knobs are not all already at
    their values or a later try's, and which sets no knob given at a value no try gives (the caller's own, kept): a
    call's tries accumulate their knobs. Preserve explicit settings and skip redundant retries.
    Reject attempts that leave the first edit unchanged, including changes to push strength
    without corresponding words."""
    errors = problems(entry)
    if errors:
        raise ValueError("; ".join(errors))
    kind, attempt, knobs = entry["kind"], entry.get("attempt", 1), entry.get("knobs") or {}
    recipe = KINDS[kind]
    s = settings(kind, attempt, **knobs)
    edit, obj = _edit(entry, s)
    first = _edit(entry, settings(kind, 1, **knobs))[0]
    changing = [k for k in range(2, len(recipe.tries) + 2) if _edit(entry, settings(kind, k, **knobs))[0] != first]
    if attempt > 1 and attempt not in changing:
        raise ValueError(f"{kind}'s attempt {attempt} ({said(recipe.tries[attempt - 2][0])}) leaves this edit as "
                         f"attempt 1 builds it (a knob it does not use, such as push_strength with no push words, or "
                         f"one its knobs already set): its attempts that change it are {changing or 'none'}")
    now = {**(dict(recipe.tries[attempt - 2][0]) if attempt > 1 else {}), **knobs}   # the knobs in force
    tries = range(2, len(recipe.tries) + 2)
    given = lambda name: {change[name] for change, _ in recipe.tries if name in change}
    own = {name for name, value in now.items() if value not in given(name)}         # the caller's own values
    passed = lambda k: bool(own & set(recipe.tries[k - 2][0])) or all(name in now and any(
        j >= k and recipe.tries[j - 2][0].get(name) == now[name] for j in tries)
        for name in recipe.tries[k - 2][0])    # it changes the caller's own, or its knobs are at theirs or later ones
    later = [k for k in range(attempt + 1, len(recipe.tries) + 2) if not passed(k)
             and _edit(entry, settings(kind, 1, **{**now, **recipe.tries[k - 2][0]}))[0] != edit]
    nxt = None
    if later:
        change, failure = recipe.tries[later[0] - 2]
        nxt = {"attempt": later[0], "change": dict(change), "for": failure}
    return edit, {"kind": kind, "attempt": attempt, "knobs": dict(knobs), "settings": s, "next": nxt, "object": obj}


LATEST_FOLLOWED = 3     # the latest entry a new look is tried again at to keep the take's motion of its object


def motion_lost(check):
    """Whether a check's new look held while its object's motion was not followed (verify.check_motion)."""
    return bool(check.get("look_met")) and (check.get("motion") or {}).get("met") is False


def followed(motion):
    """A motion check's share in words: "its outline followed the take's in 60% of the frames" (its joints, where the
    check read a person's: verify.joint_scores; its box, a new shape's: verify.box_scores)."""
    read = "joints" if "joints" in motion else "box" if motion.get("shape") == "new" else "outline"
    return f"its {read} followed the take's in {motion.get('kept', 0):.0%} of the frames"


def later_entry(start, motion):
    """The next try of an edit whose new look held while its object's motion was not followed: one entry step later,
    which keeps more of the take's motion and may weaken the look, up to LATEST_FOLLOWED; None past it."""
    if start >= LATEST_FOLLOWED:
        return None
    return {"change": {"entry": start + 1}, "for": f"the look held but the object's motion was not followed "
                                                   f"({followed(motion)}): a later entry keeps more of it"}


def look_region(entry):
    """Level 2's region of a flowedit entry: its object's own cells in each shot, with no room (FlowEdit keeps the
    object's shape, so nothing new needs space); an effect's grown a cell and joined to its path behind it (trail: n
    latent frames of its own motion, or fixed [dy, dx] shifts). Raises ValueError for an entry that cannot say it."""
    errors = look_problems(entry)
    if errors:
        raise ValueError("; ".join(errors))
    obj, trail = _object(entry, LOOKS[entry["kind"]]["mask"]), entry.get("trail")
    if isinstance(trail, int):
        return {**obj, "trail": trail}
    return _union([obj] + [{**obj, "shift": list(d)} for d in trail or []])


def look_redraw(entries, regions, start):
    """flowedit's redraw of its looks at a strength above 0, which the worker blends into each step: replace's first
    try on each look's own cells (`regions`, one a look), with no room: at the entry step `start` the cells get the
    take's own noise, painted the look's rgb first; its phrase is pulled into them, and their coarse colour is held to
    the paint from step 3 (or the entry step, if later)."""
    s = settings("replace")
    return {"state_ops": [{**s["op"], "mask": r, "fill_rgb": list(e["rgb"])} for e, r in zip(entries, regions)],
            "region_bias": [{"phrase": e["phrase"], "inside": s["inside"], "outside": 0.0, "region": r}
                            for e, r in zip(entries, regions)],
            "lock": {**s["lock"], "from": max(s["lock"]["from"], start)}}


def looks_table():
    """flowedit's looks as a markdown table: what each is for and its region's cells."""
    rows = ["| kind | for | cells |", "|---|---|---|"]
    rows += [f"| {kind} | {k['about']} | mask (min_share {k['mask']['min_share']}, dilate {k['mask']['dilate']}) |"
             for kind, k in LOOKS.items()]
    return "\n".join(rows)
