# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Default protection for edits in words. The scene model names separate objects.
Their boxes determine proximity to the selected subject. Explicit protection
does not go through this selection."""
import re

SCENE = ('Here is the description a video was made from: "{prompt}"\n\nWhich separate things does it name that an '
         'object detector can box (people, animals, vehicles, objects; not the ground, a surface, the sky or a '
         'building)? Answer with one common word for each, separated by commas (person, car, dog, ...).')
FRONT = ("Look at {words} and at the {word}. Is any part of the {word} in front of {words}, nearer to the camera and hiding "
         "part of it? Answer yes or no.")
FRONT_P = 0.5        # its mean yes over the shot at which a neighbour is kept where the object is taken out or redrawn
CONTENTS = ("Is the {word} inside {words}, as its contents? Answer yes or no.",
            "Does {words} contain or hold the {word}, so that the {word} would go if {words} were taken away with everything "
            "in it? Answer yes or no.")
MOST = 8             # kinds kept from Qwen3-VL's answer
REACH = 0.25         # how far round the object's box (a share of its size) a box touches it
SAME = 0.5           # box IoU at which a box is the object itself


def scene_words(answer):
    """Qwen3-VL's answer to SCENE as detector words: each a word or two, in order, at most MOST."""
    out = []
    for w in re.split(r"[,;\n]", answer or ""):
        w = w.strip().strip(".").lower()
        if re.fullmatch(r"[a-z]+(?:[ -][a-z]+)?", w) and w not in out:
            out.append(w)
    return out[:MOST]


def _iou(a, b):
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.0


CARRIED = 0.8        # the share of a box inside a member's box at which it is carried or worn by it


def carried(target, boxes):
    """The first of `boxes` that a member of `target` carries or wears: at least CARRIED of it inside the member's
    box and smaller than it (the raincoat she carries, not the car behind her nor a lamp post taller than her);
    None if none is."""
    area = lambda b: max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    inside = lambda b, m: max(0.0, min(b[2], m[2]) - max(b[0], m[0])) * max(0.0, min(b[3], m[3]) - max(b[1], m[1]))
    return next((list(b[:4]) for b in boxes for m in target
                 if _iou(m, b[:4]) < SAME and area(b) < area(m) and inside(b, m) >= CARRIED * area(b)), None)


def the(words):
    """The object's words as a question names it: "the white speaker", "his backpack", "the man's shirt"."""
    words = words.strip()
    return words if re.match(r"(?:the|a|an|his|her|their|its|my|your|our|this|that)\s", words, re.I) else f"the {words}"


def touching(target, boxes):
    """The first of `boxes` that touches the subject's expanded boxes, a neighbour; None if none does. An enclosing
    detection with no boundary in the local area is insufficient evidence of
    a separate neighbour. The subject itself is excluded by overlap."""
    grown = []
    for b in target:
        w, h = b[2] - b[0], b[3] - b[1]
        grown.append([max(0, b[0] - REACH * w), max(0, b[1] - REACH * h),
                      min(1, b[2] + REACH * w), min(1, b[3] + REACH * h)])
    for b in boxes:
        if any(_iou(m, b[:4]) >= SAME for m in target):
            continue
        for g in grown:
            if b[0] <= g[0] and b[1] <= g[1] and b[2] >= g[2] and b[3] >= g[3]:
                continue
            if _iou(g, b[:4]) > 0:
                return list(b[:4])
    return None
