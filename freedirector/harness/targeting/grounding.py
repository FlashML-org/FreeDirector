# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Grounding: an object named in words found in a take, shot by shot, and checked before anything is edited.

The words give the detector a short query, their head ("the hooded runner in front of the parked car" boxes "hooded
runner"), and Qwen3-VL the whole description: in each shot, at its middle (then a quarter and three quarters in), each
of the detector's boxes is drawn alone and Qwen3-VL asked whether it is the object the words name; the surest box it
calls so is the instance. The pick is then checked twice: another box it also calls so makes the words ambiguous, and
the instance, followed through the shot by its box, is asked about again at two other times, so a box that became
another object along the way is caught. Words naming several ("the running couple", "the bystanders") take every box
called one of them. A shot the object is not in is said so, not forced. With the judge "agent" Qwen3-VL is asked
nothing: the agent picks among each shot's boxes at those three times, numbered on a sheet per frame, and checks its
pick by looking at it followed and drawn at two other times (candidates, picked)."""
import re

from freedirector.harness.targeting import rewording
from freedirector.harness.verification import verify

LEAD = {"the", "a", "an", "this", "that", "these", "those", "each", "every"}
DISTANCE = {"nearest", "closest", "farthest", "furthest"}
BREAK = {",", "in", "on", "at", "near", "beside", "behind", "by", "next", "with", "who", "that", "which", "whose",
         "from", "to", "into", "under", "over", "across", "along", "toward", "towards", "of",
         "while", "as", "and", "or"} | DISTANCE
GROUPS = {"couple", "pair", "group", "crowd", "people", "family", "trio", "team"}    # one word for several people
OBJECT = LEAD | {"his", "her", "its", "their", "some", "two", "three"}    # a participle's object begins so
OWNERS = {"his", "her", "its", "their", "my", "your", "our"}              # a thing someone has begins so
COLOURS = {"red", "orange", "yellow", "green", "blue", "purple", "violet", "pink", "brown", "black", "white", "grey",
           "gray", "silver", "gold", "golden", "beige", "tan", "maroon", "navy", "teal", "turquoise", "cyan",
           "magenta", "crimson", "scarlet", "lime"}
SHADES = {"bright", "dark", "light", "pale", "deep", "vivid", "neon", "pastel"}
PICK_P = 0.5                   # Qwen3-VL's yes at which a box is the object the words name
CONFIRM = (1 / 6, 5 / 6)       # where in a shot the followed instance is asked about again


def _phrase(tokens, owner):
    """Leading noun phrase up to a relation or participle, stripped of leading articles/distance and possessives."""
    # A distance before a noun modifies it. After a noun it starts a relation.
    lead = next((i for i, t in enumerate(tokens) if t not in LEAD | DISTANCE), len(tokens))
    tokens, owner = tokens[lead:], owner[lead:]
    head = []
    for i, t in enumerate(tokens):
        after = tokens[i + 1] if i + 1 < len(tokens) else None
        # Keep an ambiguous final word. A suffix alone cannot tell whether it names the subject.
        participle = t.endswith("ing") and after in OBJECT
        if t in BREAK or (head and participle):
            break
        head.append(t)
    cut = max([i + 1 for i, t in enumerate(head[:-1]) if owner[i] or (i == 0 and t in OWNERS)], default=0)
    return head[cut:] or tokens[:1], cut > 0, len(head), tokens, owner


def _head(words):
    """The words before any relation, without an owner before them ("his black wingsuit",
    "the dancer's black jacket", "the dogs' collars": black wingsuit, black jacket, collars; "a model s car" has none),
    whether they had one, and whether a leading collective quantified an "of"-phrase ("a pair of brown boots":
    brown boots, grouped)."""
    found = re.findall(r"([a-z]+(?:-[a-z]+)*)('s|')?(?![a-z])|(,)", words.lower().replace("\u2019", "'"))
    tokens, owner = [w or c for w, _, c in found], [bool(m) for _, m, _ in found]    # owner: a possessive's word
    head, has_owner, end, rest, rest_owner = _phrase(tokens, owner)
    grouped = False
    if head and head[-1] in GROUPS and end < len(rest) and rest[end] == "of":
        inner, inner_owner, _, _, _ = _phrase(rest[end + 1:], rest_owner[end + 1:])
        if inner and inner[0] not in BREAK:
            head, has_owner, grouped = inner, has_owner or inner_owner, True
    return head, has_owner, grouped


def owned(words):
    """Whether the words name a thing someone has ("his black wingsuit", "the dancer's jacket"): that thing is the
    object, not its owner."""
    return _head(words)[1]


def recoloured(words, into):
    """Whether `into` asks for the thing `words` names only in another colour: into says the last word of words' head
    after a colour words do not say, and nothing else but shades ("the black jacket" as "a bright yellow jacket"; not
    as "a black leather jacket" or "a yellow jacket with red stripes", nor "his black wingsuit" as "a white space
    suit")."""
    old = _head(words)[0]
    new = re.findall(r"[a-z]+(?:-[a-z]+)*", into.lower())
    new = new[next((i for i, t in enumerate(new) if t not in LEAD | OWNERS), len(new)):]
    split = lambda tokens: {w for t in tokens for w in t.split("-")}
    added = split(new[:-1]) - split(old[:-1])
    return bool(old and new) and new[-1] == old[-1] and bool(added & COLOURS) and added <= COLOURS | SHADES


def query_of(words):
    """The detector's query for an object named in words, and whether the words name several: the words before any
    relation (a comma, a preposition, a relative clause, a participle introducing an object such as "holding
    a cup"), a thing someone has without its owner ("his black wingsuit": "black
    wingsuit"); an -ing word before its noun ("the young running couple") is part of it. A collective quantifying
    an "of"-phrase ("a pair of brown boots", "a group of bicycles") keeps the specified object with plural True;
    a standalone collective ("couple", "people") is asked for as "person"."""
    head, _, grouped = _head(words)
    if not head:
        raise ValueError(f"no object in the words {words!r}")
    last = head[-1]
    plural = grouped or (last.endswith("s") and not last.endswith(("ss", "us", "is")) and len(last) > 3)
    if last in GROUPS:
        return "person", True
    return " ".join(head), plural


WEARS = {"in", "with", "wearing", "holding", "carrying"}      # after the object: what it wears or carries follows


def worn_words(words):
    """The nouns the words may say the object wears or carries, for Qwen3-VL to confirm: the last word of each
    item after in, with, wearing, holding or carrying, items split by "and" or a comma, up to the next relation ("the
    fighter in the red jacket" -> ["jacket"], "a man wearing a hat and a scarf, holding a cup" -> ["hat", "scarf",
    "cup"]; "in front of" is a place, and "the man in the car" names a car Qwen3-VL will say he does not wear)."""
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)*|,", words.lower())
    out = []
    for i, t in enumerate(tokens):
        if t not in WEARS or tokens[i + 1:i + 2] == ["front"]:
            continue
        item = []
        for u in tokens[i + 1:] + [None]:
            ends = u is None or u in WEARS or (u in BREAK and u not in (",", "and"))
            if item and (ends or u in (",", "and")):
                out.append(item[-1])
                item = []
            if ends:
                break
            if u not in OBJECT and u not in (",", "and"):
                item.append(u)
    return list(dict.fromkeys(out))


SAYS = {"like", "wears", "carries", "holds", "has"}           # words of a description that name nothing


def named(words, whole=False):
    """The words that may name an object in its take's prompt, for the sentences that say it: the words' head (up to
    the first relation; whole: every word, as of the take's own words for it) and what they say it wears or carries,
    without articles, numbers, ordinals, colours, relations, verbs of having and -ing modifiers ("the
    fighter in the red jacket" -> ["fighter", "jacket"]; "the running couple" -> ["couple"])."""
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)*|,", words.lower())
    head = tokens if whole else tokens[:next((i for i, t in enumerate(tokens) if t in BREAK), len(tokens))]
    skip = LEAD | OBJECT | BREAK | COLOURS | SAYS | set(ORDINALS) | set(rewording.COUNTS)
    terms = [t for t in head[:-1] if not t.endswith("ing")] + head[-1:] + worn_words(words)
    return [t for t in dict.fromkeys(terms) if len(t) > 2 and t not in skip]


ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}
SPATIAL = [   # (pattern, how its boxes are ordered): an ordinal from a side, a side, nearer or farther from the camera
    (r"\b(first|second|third|fourth|fifth)\b((?:\s+[a-z-]+){0,3}?)\s+from the (left|right)\b", "ordinal"),
    (r"\b(?:on |at |to )?the (?:far |very )?(left|right)(?: side)?(?: of the (?:frame|picture|image|shot))?\b"
     r"|\b(left|right)most\b", "side"),
    (r"\b(?:nearest|closest)(?: to)? the camera\b|\bin (?:the )?front of the frame\b|\bin the foreground\b|"
     r"\b(?:largest|biggest)\b", "near"),
    (r"\b(?:farthest|furthest)(?: from)? the camera\b|\bin the background\b|\bsmallest\b", "far"),
]


def spatial(words):
    """The words without their place in the frame, and that place: (kind, {"side": "left"|"right", "rank": k (0 the
    outermost), "depth": "near"|"far"}), the place empty when the words give none. "The second bystander from the
    left" is ("the bystander", {"side": "left", "rank": 1}); "the bystander nearest the camera on the left" is ("the
    bystander", {"side": "left", "rank": 0, "depth": "near"})."""
    kind, place = words.lower(), {}
    for pattern, how in SPATIAL:
        m = re.search(pattern, kind)
        if not m:
            continue
        if how == "ordinal":
            place.update(side=m.group(3), rank=ORDINALS[m.group(1)])
            kind = kind[:m.start()] + m.group(2).strip() + kind[m.end():]
        else:
            if how == "side":
                place.setdefault("side", m.group(1) or m.group(2))
                place.setdefault("rank", 0)
            else:
                place["depth"] = how
            kind = kind[:m.start()] + kind[m.end():]
    kind = re.sub(r"\s+", " ", re.sub(r"\s*,\s*(,\s*)*", ", ", kind)).strip(" ,")
    return kind, place


def by_place(boxes, place):
    """The index of the box `place` names among `boxes` ([x0, y0, x1, y1] each): with a depth, the largest (near) or
    smallest (far), among those on its side of the frame if it has one; else the rank-th from its side."""
    order = sorted(range(len(boxes)), key=lambda k: verify.centre(boxes[k])[0], reverse=place.get("side") == "right")
    if place.get("depth"):
        side = [k for k in order if (verify.centre(boxes[k])[0] < 0.5) == (place.get("side") == "left")] \
            if place.get("side") else order
        area = lambda k: (boxes[k][2] - boxes[k][0]) * (boxes[k][3] - boxes[k][1])
        return max(side or order, key=area) if place["depth"] == "near" else min(side or order, key=area)
    rank = place.get("rank", 0)
    return order[rank] if rank < len(order) else None


def question(words, group):
    return (f"Is the object inside the green box one of {words}? Answer yes or no." if group else
            f"Is the object inside the green box {words}? Answer yes or no.")


def follow(per, frames, query, point, window):
    """The instance at `point` followed EVERY frames at a time through `window`, both ways, while the box nearest its
    last moves at most verify.FOLLOW and keeps its size (half to twice): {frame index: box}. Unlike the checks'
    following, stop at the first missed sample to avoid switching subjects. The window excludes the
    first frame of the next shot."""
    i0 = round(point[2] * verify.FPS)
    lo, hi = round(window[0] * verify.FPS), min(len(frames), round(window[1] * verify.FPS))
    if not 0 <= lo <= i0 < hi:
        return {}
    found = verify.boxes(per, frames[i0], query, verify.CANDIDATE)
    if not found:
        return {}
    here = [point[0] - 0.001, point[1] - 0.001, point[0] + 0.001, point[1] + 0.001]
    start = min(found, key=lambda b: verify.apart(b, here))
    area = lambda b: max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    track = {i0: start}
    for step in (verify.EVERY, -verify.EVERY):
        last, i = start, i0 + step
        while lo <= i < hi:
            near = min(verify.boxes(per, frames[i], query, verify.CANDIDATE), key=lambda b: verify.apart(b, last),
                       default=None)
            if near is None or verify.apart(near, last) > verify.FOLLOW or not 0.5 <= area(near) / area(last) <= 2:
                break
            track[i], last = near, near
            i += step
    return track


def again_at(track, i0, window):
    """The frames a followed instance (follow, from frame i0) is looked at again: the followed samples nearest CONFIRM
    of the shot `window`, not its own frame."""
    lo, hi = round(window[0] * verify.FPS), round(window[1] * verify.FPS)
    away = [i for i in track if abs(i - i0) > verify.EVERY]
    asked = []
    for share in CONFIRM:
        if not away:
            break
        i = min(away, key=lambda j: abs(j - (lo + share * (hi - lo))))
        if i not in asked:
            asked.append(i)
    return asked


def confirm(per, ask, frames, query, point, window, png):
    """The instance at `point` followed through `window` by its box (follow), and asked about again at the followed
    samples nearest CONFIRM of the shot, not its own frame: (the seconds it was followed over, [{t, box, p_yes}])."""
    track = follow(per, frames, query, point, window)
    if not track:
        return None, []
    asked = again_at(track, min(len(frames) - 1, round(point[2] * verify.FPS)), window)
    followed = [round(min(track) / verify.FPS, 3), round(max(track) / verify.FPS, 3)]
    return followed, [{"t": round(i / verify.FPS, 3), "box": [round(v, 3) for v in track[i]],
                       "p_yes": round(float(ask(png(frames[i], track[i]))), 3)} for i in asked]


def _samples(window, count):
    """Probe the middle and quarters on the same half-open frame grid as follow."""
    lo, hi = (round(t * verify.FPS) for t in window)
    hi = min(hi, count)
    if lo < 0 or hi <= lo:
        return ()
    return dict.fromkeys(min(hi - 1, round(lo + (hi - lo) * f)) for f in (.5, .25, .75))


def candidates(per, frames, query, window, sheet):
    """The detector's boxes of `query` in the shot `window` [t0, t1) for the agent to pick from itself (the judge
    "agent"), Qwen3-VL asked nothing: at the shot's middle, a quarter and three quarters in, each frame's boxes
    numbered from the left on a sheet of its own, on from the sheet before (`sheet(frame, boxes, first)`, CHOICE's
    image). Return ground_shot's
    dict, its members empty and not verified until the agent picks and checks them, with the candidates ({point, box}
    each, in the sheets' order) and the sheets; or found False."""
    t0, t1 = window
    tried, offered, sheets = [], [], []
    for i in _samples(window, len(frames)):
        found = sorted(verify.boxes(per, frames[i], query, verify.CANDIDATE), key=lambda b: verify.centre(b)[0])
        tried.append({"t": round(i / verify.FPS, 2), "boxes": len(found)})
        if found:
            sheets.append(sheet(frames[i], found, len(offered) + 1))
            offered += [{"point": [*(round(v, 3) for v in verify.centre(b)), round(i / verify.FPS, 3)],
                         "box": [round(v, 3) for v in b]} for b in found]
    if not offered:
        return {"shot": [t0, t1], "found": False, "tried": tried}
    return {"shot": [t0, t1], "found": True, "t": round(offered[0]["point"][2], 2), "members": [],
            "chosen_by": "agent", "others": [], "ambiguous": False, "verified": False, "tried": tried,
            "candidates": offered, "sheets": sheets}


def picked(per, frames, query, points, window, png):
    """The boxes the agent picked in the shot `window` (a point [x, y, t] on each), for it to check itself: each the
    detector's box of `query` nearest its point, followed through the shot (follow) and drawn there and at the frames
    Qwen3-VL would be asked about again (again_at). ground_shot's dict, chosen_by "agent", each member's confirmations
    ({t, box, image}) its track's frames, not verified until the agent says so. ValueError when the detector has no
    box at a point's frame."""
    members = []
    for p in points:
        track = follow(per, frames, query, p, window)
        if not track:
            raise ValueError(f"the detector has no {query!r} box at {p[2]} s: pick one of the shot's candidates")
        i0 = min(len(frames) - 1, round(p[2] * verify.FPS))
        box = track[i0]
        members.append({"point": [*(round(v, 3) for v in verify.centre(box)), round(i0 / verify.FPS, 3)],
                        "box": [round(v, 3) for v in box], "image": png(frames[i0], box),
                        "followed": [round(min(track) / verify.FPS, 3), round(max(track) / verify.FPS, 3)],
                        "confirm": [{"t": round(i / verify.FPS, 3), "box": [round(v, 3) for v in track[i]],
                                     "image": png(frames[i], track[i])} for i in again_at(track, i0, window)]})
    return {"shot": list(window), "found": True, "t": round(members[0]["point"][2], 2), "members": members,
            "chosen_by": "agent", "others": [], "ambiguous": False, "verified": False}


CHOICE = ("The boxes in this image are numbered 1 to {n}. Which box shows {words}? Answer with its number only, or 0 if "
          "none of them does.")


PART = ("Is only a part of the {} inside the green box, with the rest of it outside the box? Answer yes or no.")
NESTED = 0.85           # the share of a box inside a larger one at which it is asked whether it holds only a part


GROUP = ("The boxes in this image are numbered 1 to {n}. Which boxes show {words}? Answer with their numbers separated "
         "by commas, or 0 if none of them do.")


def choice(answer, n):
    """The index of the box Qwen3-VL's answer to CHOICE names (its first number, 1..n), else None (0, or no number)."""
    m = re.search(r"\d+", answer or "")
    return int(m.group()) - 1 if m and 1 <= int(m.group()) <= n else None


def choices(answer, n):
    """The indexes of the boxes Qwen3-VL's answer to GROUP names (every number 1..n, in order, once each). With no such
    number, "all" names every box and "both" every box of two (of more, none); 0 or "none" names none, beside "all"
    too ("All 0")."""
    picked = list(dict.fromkeys(int(m) - 1 for m in re.findall(r"\d+", answer or "") if 1 <= int(m) <= n))
    every = re.match(r"\s*(all|both)\b", answer or "", re.I)
    if picked or not every or re.search(r"\b(?:0|none)\b", answer or "", re.I):
        return picked
    return list(range(n)) if every.group(1).lower() == "all" or n == 2 else []


def numbered(frame, boxes, path, first=1):
    """`frame` with `boxes` drawn and numbered from `first`, saved to `path`: the image a CHOICE question shows."""
    import os
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame)
    d, (w, h) = ImageDraw.Draw(im), im.size
    for k, b in enumerate(boxes, first):
        d.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=(0, 255, 0), width=4)
        d.rectangle([b[0] * w, b[1] * h, b[0] * w + 26, b[1] * h + 26], fill=(0, 255, 0))
        d.text((b[0] * w + 8, b[1] * h + 6), str(k), fill=(0, 0, 0))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path)
    return path


def _area(b):
    return max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)


def _inside(a, b):
    """Whether box `a` lies in the larger box `b` (NESTED of it)."""
    over = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    return _area(b) > _area(a) and _area(over) >= NESTED * _area(a)


def ground_shot(per, judge, frames, query, words, window, png, group=False, ask=None, sheet=None, context=None):
    """The object `words` names in the shot `window` [t0, t1] (with group, every one of them), checked. Every box of
    the detector is asked about; of those Qwen3-VL calls it, the words' place in the frame picks one (spatial: the box
    is then asked about by the words without their place), else, when it calls several, a numbered question among them
    (`ask(paths, question)` answers in words, `sheet(frame, boxes)` draws them numbered); a pick neither settles is
    ambiguous. A pick inside another box called it is asked whether it holds only a part (PART), and gives way to the
    enclosing box if so. Exclude its parts from the other candidates. Follow the pick and confirm it
    again on later frames. Return found, t, members (each with its point
    [x, y, t], box, yes, image, the seconds followed over and the confirmations), chosen_by ("yes", "place", "choice",
    "group"), others (the other boxes called it), ambiguous, verified (most of each member's looks yes, its pick and
    at least one confirmation); or found False with what
    each frame showed. `judge(paths, question)` gives Qwen3-VL's yes; `png(frame, box)` draws a box alone; `context`,
    the take's own words for the object, goes with the questions that pick it, not with the confirmations (a part of
    it in view along its track is still it: the airplane leaving the frame). Words for several (group) are picked by
    one numbered question over every box (GROUP) when it can be drawn, and each member is confirmed as one of its
    kind. Omit the single-object context when selecting a group."""
    t0, t1 = window
    kind, place = (words, {}) if group else spatial(words)
    if not re.sub(r"\b(?:the|a|an)\b", "", kind).strip():
        kind = "the object"
    told = (lambda w: f"{w} ({context})") if context else (lambda w: w)
    said = lambda path: judge([path], question(told(kind if place else words), group))
    one = rewording.singular(query) or query                     # "a bystander", not "a bystanders"
    again = (lambda path: judge([path], question(f"a {one}", False))) if group and ask and sheet else \
        (lambda path: judge([path], question(kind if place else words, group)))         # a part in view still is it
    tried = []
    for i in _samples(window, len(frames)):
        found = verify.boxes(per, frames[i], query, verify.CANDIDATE)
        if not found:
            continue
        images = [png(frames[i], b) for b in found]
        if group and ask and sheet:
            picked = choices(ask([sheet(frames[i], found)], GROUP.format(n=len(found), words=words)), len(found))
            p = [1.0 if k in picked else 0.0 for k in range(len(found))]
        else:
            picked, p = None, [float(said(path)) for path in images]
        tried.append({"t": round(i / verify.FPS, 2), "boxes": len(found), "p_yes": [round(v, 3) for v in p]})
        called = sorted((k for k in range(len(found)) if p[k] >= PICK_P), key=lambda k: -p[k])
        ambiguous = False
        if picked is not None:
            chosen, how = picked, "group"
            if not chosen:
                continue
        elif not called:
            continue
        elif group:
            chosen, how = called, "group"
        elif place:
            k = by_place([found[c] for c in called], place)
            if k is None:
                continue
            chosen, how = [called[k]], "place"
        elif len(called) > 1 and ask and sheet:
            k = choice(ask([sheet(frames[i], [found[c] for c in called])],
                           CHOICE.format(n=len(called), words=told(words))), len(called))
            chosen, how, ambiguous = [called[0 if k is None else k]], "choice", k is None
        else:
            chosen, how, ambiguous = called[:1], "yes", len(called) > 1
        part = lambda k: float(judge([images[k]], PART.format(query_of(words)[0]))) >= PICK_P
        if how != "group":
            k, parts = chosen[0], []
            while (larger := [c for c in called if _inside(found[k], found[c])]) and part(k):
                parts.append(k)
                k = min(larger, key=lambda c: _area(found[c]))
            parts += [c for c in called if c not in [k, *parts] and _inside(found[c], found[k]) and part(c)]
            chosen, called = [k], [c for c in called if c not in parts]
            ambiguous = ambiguous and len(called) > 1
        point = lambda k: [*(round(v, 3) for v in verify.centre(found[k])), round(i / verify.FPS, 3)]
        members = []
        for k in chosen:
            followed, confirmations = confirm(per, again, frames, query, point(k), window, png)
            members.append({"point": point(k), "box": [round(v, 3) for v in found[k]], "p_yes": round(p[k], 3),
                            "image": images[k], "followed": followed, "confirm": confirmations})
        others = [{"point": point(k), "box": [round(v, 3) for v in found[k]], "p_yes": round(p[k], 3)}
                  for k in called if k not in chosen]
        # Most of an instance's looks (its pick and the later ones) must call it the object: one look at it passing
        # behind something cannot veto two that agree, and only the looks that call it seed its track (_path).
        verified = all(m["confirm"] and 2 * sum(p >= PICK_P for p in [m["p_yes"]] + [c["p_yes"] for c in m["confirm"]])
                       > 1 + len(m["confirm"]) for m in members)
        return {"shot": [t0, t1], "found": True, "t": round(i / verify.FPS, 2), "members": members, "chosen_by": how,
                "others": others, "ambiguous": ambiguous, "verified": verified, "tried": tried}
    return {"shot": [t0, t1], "found": False, "tried": tried}


def detector_word(answer):
    """Qwen3-VL's answer to NAME as a detector's query: one to three plain words (a word for several people as
    "person"), else None."""
    words = re.findall(r"[a-z]+(?:-[a-z]+)*", (answer or "").lower())
    if not 1 <= len(words) <= 3:
        return None
    return "person" if words[-1] in GROUPS else " ".join(words)


WORN = 'Is "{}" something a person is wearing, such as clothing or an accessory? Answer yes or no.'
NAME = ('An object detector is given one common word for the thing described as "{}". Which word? Answer with that '
        'word only (person, car, dog, chair, airplane, engine, ...).')
DESCRIBE = ('Here is the description a video was made from: "{prompt}". How does it describe "{words}"? Answer with a '
            'short phrase taken from the description, or "none" if it does not describe them.')
SIDE = (r"\s*\b(?:[a-z-]+(?:ed|ing)\s+)?(?:at|on|to|by|near|along|beside|behind)\s+the\s+(?:far\s+|very\s+)?"
        r"(?:left|right)\b[\w\s-]*")


def described(answer):
    """Extract two to twelve words from the first descriptive clause, stripping any frame-side qualifier.
    The same object may occupy different sides across shots. Return None for an unusable answer."""
    phrase = re.split(r"[,;]", (answer or "").strip().strip('"'))[0]
    phrase = re.sub(SIDE, "", phrase, flags=re.I).strip(' ".')
    words = phrase.split()
    return phrase if 2 <= len(words) <= 12 and phrase.lower() != "none" else None


def ground(per, judge, frames, words, shots, png, query=None, group=None, name=None, ask=None, sheet=None,
           describe=None, worn=None):
    """Ground the requested object across shots and return words, query, group, context and per-shot results.
    A supplied detector query takes priority. Otherwise try the model's detector name, the head noun
    and the original wording. Prefer the more specific head for colours, owned objects and clothing,
    reducing accidental selection of the wearer. Use the take's description without spatial qualifiers
    as context when judging each candidate."""
    head, several = query_of(words)
    _, has_owner, grouped = _head(words)
    group = several if group is None else group
    context = described(describe(spatial(words)[0])) if describe else None
    named = detector_word(name(words)) if name and not query else None
    head_noun = rewording.singular(head.split()[-1]) or head.split()[-1]
    named_noun = (rewording.singular(named.split()[-1]) or named.split()[-1]) if named else None
    coloured = named and head_noun == named_noun and COLOURS & set(head.split()[:-1])
    garment = worn and named and named_noun != head_noun and worn(words) >= PICK_P
    non_person_group = grouped and head != "person" and named == "person"
    tries = []
    for q in ([query] if query else [head, named, words]
              if coloured or has_owner or garment or non_person_group else [named, head, words]):
        if q and q.lower() not in (t.lower() for t in tries):
            tries.append(q)
    for q in tries:
        found = [ground_shot(per, judge, frames, q, words, list(w), png, group, ask, sheet, context) for w in shots]
        if any(s["found"] for s in found):
            break
    return {"words": words, "query": q, "group": group, "context": context, "shots": found}


def offered(per, frames, words, shots, sheet, query=None, group=None):
    """The object `words` names in each of `shots`, for the agent to pick and check itself (the judge "agent"):
    ground's dict, each shot's record the detector's boxes numbered on sheets (candidates), Qwen3-VL asked nothing.
    The detector's query is the one given, else the words' head (query_of), then the whole words, until one finds
    boxes in a shot."""
    head, several = query_of(words)
    tries = []
    for q in [query] if query else [head, words]:
        if q.lower() not in (t.lower() for t in tries):
            tries.append(q)
    for q in tries:
        found = [candidates(per, frames, q, list(w), sheet) for w in shots]
        if any(s["found"] for s in found):
            break
    return {"words": words, "query": q, "group": several if group is None else group, "context": None,
            "shots": found}


def warnings(grounded):
    """What a grounding leaves uncertain, in words: ambiguous shots, members not confirmed along their track, shots
    the object is not in or the agent left it out of (rejected)."""
    words, out = grounded["words"], []
    for s in grounded["shots"]:
        if s.get("rejected"):
            out.append(f"{words!r} is left out of the shot {s['shot']}: its pick there was rejected")
            continue
        if not s["found"]:
            asked = " and Qwen3-VL's yes" if any("p_yes" in t for t in s["tried"]) else ""  # an offer asks it nothing
            out.append(f"{words!r} is not found in the shot {s['shot']} (the detector's {grounded['query']!r} boxes"
                       f"{asked} per frame: {s['tried'] or 'no boxes'})")
            continue
        if s["ambiguous"]:
            taken = s["members"][0]
            seen = "; ".join(f"at {o['point'][:2]} (yes {o['p_yes']})" for o in s["others"])
            out.append(f"in the shot {s['shot']} {len(s['others']) + 1} objects are called {words!r} at {s['t']} s: the "
                       f"one taken at {taken['point'][:2]} (yes {taken['p_yes']}), others {seen}: say which more "
                       "exactly (where it is, what it is beside), or give at")
        for m in s["members"]:
            doubt = [c for c in m["confirm"] if "p_yes" in c and c["p_yes"] < PICK_P]     # the agent's have none
            if not m["confirm"]:
                out.append(f"the object taken in the shot {s['shot']} at {m['point']} could not be followed to another "
                           "time to check it again")
            elif doubt:
                out.append(f"the object taken in the shot {s['shot']} at {m['point']}, followed through the shot, is "
                           f"not called {words!r} at {[c['t'] for c in doubt]} s (yes {[c['p_yes'] for c in doubt]}): "
                           "it may have become another object there; look at its frames")
    return out
