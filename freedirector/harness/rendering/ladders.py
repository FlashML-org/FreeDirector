# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Retry guidance for imported footage and appearance edits.

FIXES links observed defects to changes in the next tool call. LADDERS orders the
retry steps shared by chains, Python actions and the guide. A nonempty reading
explains a recommended step. A step without a reading is an option for manual
review, so keep that distinction when updating the table. FIRST lists starting
choices for imported clips. Generated takes also have per-kind tries in kinds.KINDS.
"""
import dataclasses

from freedirector.harness.rendering import kinds

# Try layers if another frame covers this fraction of the hole and the object came back.
PLATES_SEEN = 0.9
# Revisit a shadow when more than this share is outside the redraw.
CAST_LEFT = 0.5
LATER, EARLIER, HIGHER, LOWER, MASKS = "later", "earlier", "higher", "lower", "masks"


@dataclasses.dataclass(frozen=True)
class Rung:
    """A possible response to a failed check or a visible defect.

    LATER and EARLIER move one step within the given limits. HIGHER and LOWER
    select the next listed value. MASKS reuses a mask from the check.
    """
    failure: str
    knob: str
    to: object
    said: str
    does: str
    reading: str = None
    steps: tuple = ()


MOTION_LOST = "the look held without the motion"
NOT_TAKEN = "the look did not take"
PLAIN_LEFT = "a plain colour did not take"
SHAPE_LEFT = "a new object or material did not take"
DRAWN_BACK = "drawn back where other frames show its place"
SHADOW_LEFT = "its shadow left"
FAILURES = {    # a check's failures by their names: whether a run's check shows it (`recoloured`: its call asked
                # only another colour, grounding.recoloured)
    MOTION_LOST: kinds.motion_lost,
    NOT_TAKEN: lambda check: check.get("met") is False and not check.get("look_met"),
    PLAIN_LEFT: lambda check: FAILURES[NOT_TAKEN](check) and check.get("recoloured") is True,
    SHAPE_LEFT: lambda check: FAILURES[NOT_TAKEN](check) and check.get("recoloured") is not True,
    DRAWN_BACK: lambda check: (check.get("gone") is False and isinstance(check.get("behind_seen"), float)
                               and check["behind_seen"] >= PLATES_SEEN),
    SHADOW_LEFT: lambda check: ((check.get("shadow") or {}).get("cast_left") or 0) > CAST_LEFT,
}

LADDERS = {
    "restyle_by_draft": (
        Rung(MOTION_LOST, "start", LATER, "`start` 5", "a later start keeps more of the draft's pose and motion",
             "Check whether later denoising preserves the tracked outline.", steps=(3, 5)),
        Rung(NOT_TAKEN, "start", EARLIER, "`start` 3", "an earlier start lets the model reshape more",
             "A weak material change can need more denoising steps.", steps=(3, 5)),
        Rung("the old surface still showing", "rgb", None, "an `rgb` nearer the target", "a paint nearer the new look"),
        Rung("its reflection left in the old colour", "cast", None, "`cast`, the cast tool's masks of kind reflection",
             "redrawn with it (look at its overlay first)"),
    ),
    "remove_by_repair": (
        Rung(DRAWN_BACK, "route", "layers", "`route=\"layers\"`", "remove_by_layers fills it from them",
             "When the subject returns, other frames may supply the background."),
        Rung(SHADOW_LEFT, "cast", MASKS, "`cast` \"shadow\" (or the cast tool's masks)", "redrawn with it",
             "A subject mask can miss the shadow on the ground."),
        Rung("a neighbour redrawn or moved on the frames", "protect", None, "name it in `protect`",
             "held as it is",
             "Include nearby objects in the hold when their edges intersect the redraw."),
        Rung("nothing shows behind it on the frames", "repair", None, "a repair of that part, never a draft's blur",
             "the latent redraws what no frame shows"),
        Rung("a residue or a ghost in one stretch", "repair", None,
             "a repair of that stretch from step 2 with fresh noise",
             "limits the repair to that stretch"),
        Rung("seams at its edge", "band", None, "the margin band, then a late-step repair of the band",
             "the band blends the redrawn place into the clip"),
        Rung("something else drawn where it was, on the frames", "route", "layers",
             "the layers when other frames show its place",
             "the plate reuses pixels from other frames"),
        Rung("the clip's layout lost where it was", "start", 2, "`start` 2",
             "a later entry may preserve more of the layout and some of the old outline"),
    ),
    "flowedit": (
        Rung(NOT_TAKEN, "entry", EARLIER, "an earlier `start`", "an earlier entry changes more of the object",
             "Try changing the entry before increasing the redraw.", steps=(1, kinds.LATEST_FOLLOWED)),
        Rung(NOT_TAKEN, "strength", HIGHER, "`strength` 0.5, then 1",
             "a higher strength blends in more of the replacement's redraw",
             "Compare both appearance and motion as the redraw gains influence.",
             steps=(0.5, 1.0)),
        Rung("the look did not take at strength 1", "route", "replace", "a replace of the same shape",
             "the object itself redrawn",
             "A replacement can recast a surface that retained its old appearance."),
        Rung(MOTION_LOST, "entry", LATER, "a later `start`, the noise level",
             "a later entry keeps more of the take's motion",
             "Check the worst motion frames again after changing the entry.", steps=(1, kinds.LATEST_FOLLOWED)),
    ),
    "effect": (
        Rung("the effect cut off behind the object", "trail", None, "a longer `trail`",
             "the region reaches further back along the object's path"),
        Rung("the effect spread over the object", "trail", None, "no `trail`",
             "the object's cells alone, grown a cell"),
        Rung("the effect spread over the object", "of", None, "the part named with `of`", "the part's cells alone"),
    ),
}


@dataclasses.dataclass(frozen=True)
class Fix:
    """A defect of a take in words on an imported clip and what to change: the edits it is `of`, the ways it is met `on` (none: any),
    the defect as one sees it beside the original (`seen`), what the next call sets (`how`, the names edit_subject and the Python
    actions take; none: words, which `does` says), and what that does. sign: the look's own signs of it (SIGNS). own: a call's further
    takes follow it; any other is the eye's to choose."""
    of: tuple
    on: tuple
    seen: str
    how: dict
    does: str
    sign: tuple = ()
    own: bool = False


def _p(look, key, none=0.0):
    return (look.get("p") or {}).get(key, none)


SIGNS = {   # how a look (verify.check_change, check_place) says a defect
    "missing": lambda look: _p(look, "is_there", 1.0) < 0.5 or look.get("no_change") is True,
    "left": lambda look: _p(look, "old_left") >= 0.5,
    "damage": lambda look: _p(look, "damage") >= 0.5,
    "beside": lambda look: _p(look, "added") >= 0.5,
    "strays": lambda look: (look.get("path") or {}).get("met") is False,
    "still": lambda look: _p(look, "still_there") >= 0.3,
    "filled": lambda look: max(_p(look, "new_thing"), _p(look, "swapped")) >= 0.3,
    "blurred": lambda look: look.get("blurred") is True,
    "occupied": lambda look: _p(look, "empty", 1.0) < 0.5,
}
NEW = ("replace", "restyle", "recolor")
FIXES = (   # replacements at native size: from noise in the object's own cells keeps neighbours; in its box gives room for a
            # new silhouette at the cost of nearby redraws; drawn over keeps pose and stance
    Fix(("replace",), ("cells",), "squeezed into the old outline, lying or facing wrong, or with odd, missing or doubled parts",
        {"route": "box"}, "drawn in the box round the old object, with room for its own outline", ("missing", "strays"), True),
    Fix(("replace",), ("cells",), "a part of the old object is left, or another thing stands beside the new one",
        {"route": "box"}, "what is round it is drawn too, so nothing of the old one stays", ("left", "beside"), True),
    Fix(("replace",), ("box",), "a neighbour in front, beside or behind it changed or vanished",
        {"route": "cells"}, "only the old object's own place is drawn, its neighbours stay the source's",
        ("left", "beside", "damage"), True),
    Fix(("replace",), ("box",), "the new object is not there or goes its own way",
        {"route": "over"}, "painted over the old object and drawn again: its place, stance and moves stay",
        ("missing", "strays"), True),
    Fix(("replace",), ("over", "draft"), "the old object shows in it (its surface, parts or outline)",
        {"route": "cells"}, "drawn from noise in its place, nothing of the old one under it", ("missing", "left", "beside"), True),
    Fix(("replace",), ("cells", "box"), "its pose or direction must be the old one's and is not",
        {"route": "over"}, "painted over the old object and drawn again: its place, stance and moves stay"),
    Fix(("restyle",), ("over", "draft"), "the old surface or colour still shows, or the new look is faint",
        {"route": "cells"}, "drawn from noise in its own place: the surface is new throughout", ("missing", "left"), True),
    Fix(("restyle",), ("over",), "its form, face or details were lost",
        {"start": 5}, "drawn from a later step: preserves more original outline and moving parts (or try route='draft' / restyle_by_draft for a tracked draft)"),
    Fix(("restyle",), ("cells",), "its new shape has no room (a head or limb cut off or missing)",
        {"route": "box"}, "drawn in the box round it, with room for its own outline", ("missing", "left"), True),
    Fix(("restyle",), ("cells", "box"), "it is another individual, or stands or moves otherwise",
        {"route": "over"}, "painted and drawn over: its outline, stance and moves stay"),
    Fix(("recolor",), ("draft",), "the old colour shows in parts of it",
        {"select": "all"}, "every pixel of it is painted, its prints and trims too: name those that must stay in keep",
        ("missing", "left"), True),
    Fix(("recolor",), ("draft",), "every part is painted, but flat, muddy or glowing",
        {"route": "over"}, "painted, then drawn again with real light and folds; its details and what touches it may change",
        ("missing", "left"), True),
    Fix(("recolor",), ("over",), "its shape, print or details changed",
        {"route": "draft"}, "only its colour is painted, on the source's own pixels: every detail stays",
        ("missing", "damage"), True),
    Fix(("recolor", "restyle"), ("draft", "over"), "the shade is wrong: too bright, too dark, or another hue", {},
        "set how.rgb to the colour asked for as a camera sees it in this light, [r, g, b] in 0..1"),
    Fix(NEW, (), "edit spills onto adjacent parts inside the tracked outline", {},
        "inspect the tracked outline; if wording changed but the outline did not, pass a narrower detector query or ground points for an explicit layer",
        ("damage",)),
    Fix(("replace", "restyle"), ("cells", "box"), "right in kind and size, but melted, mottled or garbled",
        {"seed": 2}, "drawn once from other noise"),
    Fix(NEW, (), "a thing in front of it is painted over or gone", {}, "name that thing in foreground", ("damage",)),
    Fix(NEW, (), "a part of it that should have stayed changed (a face, a logo, a hand)", {},
        "name that part in keep", ("damage",)),
    Fix(NEW, (), "whole and real, but not what was asked", {},
        "say in target what is missing: its kind, colour, material and the parts one knows it by"),
    Fix(("remove",), ("layers",), "its place is a blur or a smear",
        {"draw": True, "seed": 2}, "what no frame shows is drawn by the model, from new noise, instead of filled", ("blurred",), True),
    Fix(("remove",), ("layers",), "something else was drawn in its place",
        {"seed": 2}, "drawn once from other noise", ("filled",)),
    Fix(("remove",), ("layers",), "an invented thing stands there and what is behind it is plain",
        {"draw": False}, "filled from other frames and what is round it, nothing drawn", ("filled",)),
    Fix(("remove",), ("layers",), "it, or a thing it carries, is still there", {},
        "say it more fully in query, with what goes with it (\"cyclist with his bicycle\")", ("still",)),
    Fix(("remove",), ("repair",), "it or another thing was drawn back in its place",
        {"route": "layers"}, "filled from the frames that show what is behind it", ("still", "filled"), True),
    Fix(("remove",), (), "its shadow or reflection is left", {"cast": "shadow"},
        "taken out with it (\"reflection\" for one in water or glass, \"all\" for both)"),
    Fix(("remove",), (), "something in front of or beside it is cut, smeared or gone", {}, "name that thing in foreground"),
    Fix(("remove",), (), "what continues in its place is wrong", {},
        "say in context what the empty place shows (\"bare asphalt with the kerb running through\")", ("occupied",)),
)


def route_of(change, how):
    """The way a call's settings make a new look or a removal by."""
    from freedirector.harness.targeting import subject
    if change == "remove":
        return how.get("route") or subject.REMOVE_ROUTES[0]
    route = how.get("route") or ("draft" if how.get("seeds") else None)
    return subject.way(change, route)[0]


def problems(look):
    """The defects a look that does not hold says it sees."""
    return [k for k, seen in SIGNS.items() if seen(look)] if look and look.get("met") is False else []


def fixes(change, how, look=None):
    """The defects' rows for a take of `change` made by the settings `how`, those its look says first: [(row, whether the look says it)]."""
    now, seen = route_of(change, how), problems(look)
    rows = [f for f in FIXES if change in f.of and (not f.on or now in f.on)
            and not (f.how and all(how.get(k) == v for k, v in f.how.items()))]
    return sorted(((f, bool(set(f.sign) & set(seen))) for f in rows), key=lambda x: not x[1])


def recover(change, how, look, tried=(), stay=False):
    """The settings a call's own next take is made by, and the row they are from: the first of its rows (own) whose defect the look
    says, else the first of them, whose way was not taken before; None when there is none. stay: the caller chose the way, so only
    a row that keeps it, any of them."""
    made = lambda h: {**h, "route": route_of(change, h)}
    ways = [{k: v for k, v in made(h).items() if k != "rgb"} for h in tried]        # a colour given is every take's
    for f, said in fixes(change, how, look):
        new = made({**({k: v for k, v in how.items() if k in ("route", "draw")} if stay or change == "remove" else {}), **f.how})
        used = new["route"] in {w["route"] for w in ways} if set(f.how) == {"route"} else new in ways
        if (f.how and not used and ("route" not in f.how if stay else f.own)
                and (said or change != "remove")):
            return f, {k: v for k, v in new.items() if k != "route" or change != "remove"}
    return None


def better(a, b, margin=0.15):
    """The better of two looks at takes of one edit, a made first: a passing look beats an unchecked one, which beats
    a failing one; among ties, fewer defects, then a score higher by more than the margin, else the first."""
    rank = lambda look: (0 if look.get("met") is True else 1 if look.get("met") is None else 2, len(problems(look)))
    ra, rb = rank(a), rank(b)
    return b if rb < ra or rb == ra and b.get("score", 0.0) > a.get("score", 0.0) + margin else a


FIRST = (   # an edit's first try on a clip from outside (rung 0) by what it asks: what, its call, why
    ("a plain colour", "`restyle_by_draft`",
     "Use the tracked surface and its original shading for a tint."),
    ("a new surface or material", "`restyle_by_repair`",
     "Paint a guide, then redraw the texture in the selected region."),
    ("another object, animal, character, costume or garment in its place", "`restyle_by_repair`",
     "Start from noise in the old object's cells and describe the new subject."),
    ("a light look or an effect", "`flowedit`",
     "Compare source and target predictions at the same noise level."),
    ("a removal", "`remove_by_layers`",
     "Use visible background from other frames before drawing missing areas."),
)


def steps(ladder):
    """Return recommended steps in priority order."""
    return [r for r in LADDERS[ladder] if r.reading]


def options(ladder):
    """Return additional options that require manual selection."""
    return [r for r in LADDERS[ladder] if not r.reading]


def rung(ladder, knob, to):
    """The ladder's step that sets `knob` to `to`."""
    return next(r for r in steps(ladder) if (r.knob, r.to) == (knob, to))


def advice(ladder, failure):
    """The call a ladder's first step for `failure` makes and what it does, in words for a check's `adjust`."""
    r = next(r for r in steps(ladder) if r.failure == failure)
    return f"{r.said.replace('`', '')}: {r.does}"


def step(ladder, check, knobs):
    """The next try a run's check selects on a ladder: (the first step whose failure the check shows and whose knob it
    would change, the knob's value), None when none is left. A rung is never repeated: no step from the run's knob
    past its `steps`, no value the knob is at or past, no masks where the run gave some."""
    for r in steps(ladder):
        if r.failure in FAILURES and FAILURES[r.failure](check):
            value = _value(r, knobs, check)
            if value is not None:
                return r, value
    return None


def _value(r, knobs, check):
    now = knobs.get(r.knob)
    if r.to in (LATER, EARLIER):
        value = now + (1 if r.to == LATER else -1)
        return value if r.steps[0] <= value <= r.steps[1] else None
    if r.to == HIGHER:
        return min([x for x in r.steps if x > now], default=None)
    if r.to == LOWER:
        return max([x for x in r.steps if x < now], default=None)
    if r.to == MASKS:
        return None if now else (check.get("shadow") or {}).get("masks")
    if isinstance(r.to, (int, float)):
        return r.to if now is None or now < r.to else None
    return r.to
