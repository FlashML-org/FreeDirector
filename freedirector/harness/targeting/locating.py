# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Locating: a place named in words ("the right side of the road") found in a frame, and how far a subject must
move sideways to stand in it, checked before anything is edited.

Qwen3-VL boxes the place (its "bbox_2d", 0..1000 of the frame); a whole side of a road comes back wide, past the
curb, so the subject goes to the place's near edge, not its middle. The subject's box, drawn where it would stand, is
asked about (is it on the place now?) at TRIES moves, least first: from its centre MARGIN inside the near edge to its
whole box inside. Choose the smallest displacement the model accepts."""
import re

MARGIN = 0.02        # how far inside the place's near edge the subject's centre, or box, ends up (fractions)
TRIES = 3            # moves asked about, from the subject's centre just inside the place to its whole box inside
PLACE = 'Output the bounding box of "{}" in this image as JSON.'
ON = "Is the object inside the green box on {}? Answer yes or no."


def where(words):
    """The place's words without a leading "to", "onto", "into" or "on" ("to the right side of the road")."""
    return re.sub(r"^(?:to|onto|into|on)\s+", "", words.strip(), flags=re.I)


def place_box(answer):
    """The first box in Qwen3-VL's answer to PLACE as [x0, y0, x1, y1] in 0..1, else None."""
    m = re.search(r'"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]', answer or "")
    if not m:
        return None
    x0, y0, x1, y1 = (min(1.0, float(v) / 1000) for v in m.groups())
    return [x0, y0, x1, y1] if x1 > x0 and y1 > y0 else None


def shift_into(subject, place):
    """The sideways move dx (fractions of the frame) that puts the `subject` box wholly inside the `place` box,
    MARGIN past its near edge; 0 when it is inside already; None when the place is narrower than the subject."""
    half = (subject[2] - subject[0]) / 2
    centre = (subject[0] + subject[2]) / 2
    lo, hi = place[0] + half + MARGIN, place[2] - half - MARGIN
    if lo > hi:
        return None
    return round(lo - centre, 3) if centre < lo else round(hi - centre, 3) if centre > hi else 0.0


def moves(subject, place):
    """The moves asked about, least first: TRIES from the one that puts the subject's centre MARGIN inside the place's
    near edge to shift_into's (its whole box inside); [shift_into's] alone when the centre is that far in already or
    it is 0; [] when the place is narrower than the subject."""
    full = shift_into(subject, place)
    if not full:
        return [] if full is None else [full]
    centre = (subject[0] + subject[2]) / 2
    least = place[0] + MARGIN - centre if full > 0 else place[2] - MARGIN - centre
    if least * full <= 0 or abs(least) >= abs(full):
        return [full]
    return [round(least + (full - least) * k / (TRIES - 1), 3) for k in range(TRIES)]


def locate(ask, judge, frame_png, drawn, subject, words):
    """Where the place `words` names is in the frame (`frame_png`, its image's path) and how far `subject` ([x0, y0,
    x1, y1]) must move to stand in it: {"place": its box or None, "dx" (the least move Qwen3-VL calls on the place, or
    the whole-box one when it calls none), "verified", "p_yes", "image", "tried": [{dx, p_yes}]}. `ask(paths, question)`
    answers in words, `judge(paths, question)` gives a yes, and `drawn(box)` draws a box on the frame and returns its
    path."""
    place = place_box(ask([frame_png], PLACE.format(where(words))))
    if place is None:
        return {"place": None, "dx": None, "verified": False}
    tried = []
    for dx in moves(subject, place):
        moved = [subject[0] + dx, subject[1], subject[2] + dx, subject[3]]
        image = drawn(moved)
        tried.append({"dx": dx, "p_yes": round(float(judge([image], ON.format(where(words)))), 3)})
        if tried[-1]["p_yes"] >= 0.5:
            break
    if not tried:
        return {"place": place, "dx": None, "verified": False}
    return {"place": [round(v, 3) for v in place], "dx": tried[-1]["dx"], "moved": [round(v, 3) for v in moved],
            "p_yes": tried[-1]["p_yes"], "verified": tried[-1]["p_yes"] >= 0.5, "image": image, "tried": tried}
