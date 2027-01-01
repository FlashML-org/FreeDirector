# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""What the harness tells the agent about its own edits by their kinds: each kind's check on a finished run (Grounding
DINO for where an object is, Qwen3-VL for how it looks) or on a probe's preview, and the take prompt's words for an
object whose look changes that a new prompt still holds (the instance words name: freedirector.harness.targeting.grounding). The
checks are the kinds' own."""
import os
import re

import numpy as np

FPS = 24
EVERY = 3              # frames between the samples of a position check
CANDIDATE = 0.25       # the detector's score threshold for an instance's candidates and its track (regions.CANDIDATE)
FOLLOW = 0.08          # the most an instance's box centre moves in EVERY frames (fractions of the frame)
EDGE = 0.01            # a box this near the frame's left or right side is leaving: missed next, it has left
SAME = 0.3             # box IoU at which a run's box is the take's instance still there
GONE_AT_MOST = 0.25    # a removal holds when its object is seen in at most this share of the samples
BACK_NEAR = 0.5        # a removal's object drawn back near its place: a run box's centre in its box grown by this share
MOVED_AT_LEAST = 0.5   # a move holds when the subject's centre moved at least this share of dx, its way
OLD_NEAR = 0.25        # a run box within this share of |dx| of the take's box centre is the subject left at its place
LEFT_AT_MOST = 0.25    # a move holds only when a box is left at the old place in at most this share of the samples
MIRRORED = 0.08        # how near a run box's centre is to a take box's mirrored centre (x and y, fractions summed)
MIRRORED_AT_LEAST = 0.6  # a mirror holds when every box has its mirrored partner in at least this share of samples
COPIED = 0.08          # how near a new run box's centre is to a take box's centre shifted dx (x and y, summed)
COPIED_AT_LEAST = 0.6  # a duplicate holds when the run has its copy, and only it, in at least this share of samples
RING = (0.1, 0.5)      # a removal's ring: its instance's box grown by 0.5 of its size on each side, less grown by 0.1
CHANGED = 30           # a pixel's mean RGB change (0-255) from the take at which it counts as changed
AROUND_WARN = 0.2      # the share of the ring changed above which something beside the object was redrawn
LOOK_P = 0.5           # a new look holds when Qwen3-VL says yes with at least this probability at two of three times
LOOK = ("replace", "replace_shape", "look")
PLAIN = {"green", "white", "black", "red", "blue", "yellow", "orange", "purple", "pink", "brown", "grey", "gray",
         "large", "small", "giant", "gigantic", "huge", "tiny", "little", "young", "bright", "dark", "light", "with",
         "from", "that", "this", "their", "other"}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def boxes(per, frame, query, threshold=0.35):
    """The detector's boxes [x0, y0, x1, y1] in 0..1 of `query` in an RGB frame, best first."""
    from PIL import Image
    b, s = per.boxes(Image.fromarray(frame), query, threshold=threshold)
    order = np.argsort(-np.asarray(s))
    return [list(map(float, np.asarray(b)[k][:4])) for k in order]


def apart(a, b):
    """The distance between two boxes' centres (fractions of the frame)."""
    (ax, ay), (bx, by) = centre(a), centre(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _instance(per, take, query, point, window):
    """The take's instance of `query` nearest `point` [x, y, t], followed EVERY frames at a time through `window`: at
    each sample the box whose centre is nearest the last one's, within FOLLOW per sample since it was last seen (two
    samples it is missed in are skipped, unless its last box was at the frame's side: it left, and the box near there
    later could be a different instance). Return a mapping from frame indices to boxes."""
    i0 = min(len(take) - 1, round(point[2] * FPS))
    lo, hi = round(window[0] * FPS), min(len(take) - 1, round(window[1] * FPS))
    found = boxes(per, take[i0], query, CANDIDATE)
    if not found:
        return {}
    here = [point[0] - 0.001, point[1] - 0.001, point[0] + 0.001, point[1] + 0.001]
    start = min(found, key=lambda b: apart(b, here))
    return _follow(lambda i: boxes(per, take[i], query, CANDIDATE), start, i0, lo, hi + 1)


def _follow(at, start, i0, lo, end, phase=None):
    """Follow in both directions on one sampling grid, never beyond this shot."""
    pinned = phase is not None
    if phase is None:
        phase = i0
    track = {i0: start} if (i0 - phase) % EVERY == 0 else {}
    for step in (EVERY, -EVERY):
        # With multiple pins, start at the next sample in this direction.
        first = i0 + ((phase - i0) % step or step)
        last, i, missed = start, first, 0
        while lo <= i < end and missed <= 2:
            found = at(i)
            near = min(found, key=lambda b: apart(b, last), default=None)
            if near is not None and apart(near, last) <= FOLLOW * (1 + missed):
                if pinned and any(b != near and np.isclose(apart(b, last), apart(near, last)) for b in found):
                    return {}
                track[i], last, missed = near, near, 0
            elif last[0] <= EDGE or last[2] >= 1 - EDGE:
                break
            else:
                missed += 1
            i += step
    return track


def _seconds(entry):
    return entry.get("shots") or [entry["time"]]


def _pixels(box, grow, w, h):
    """A box in 0..1 grown by `grow` of its size on each side, as pixel bounds (x0, y0, x1, y1) inside the frame."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    return (max(0, int((box[0] - grow * bw) * w)), max(0, int((box[1] - grow * bh) * h)),
            min(w, int(np.ceil((box[2] + grow * bw) * w))), min(h, int(np.ceil((box[3] + grow * bh) * h))))


def changed_around(take, run, i, box):
    """The share of frame i's pixels in the ring round `box` (RING) whose mean RGB change from the take to the run is
    CHANGED or more: what beside a removed object the edit redrew."""
    h, w = take[i].shape[:2]
    ring = np.zeros((h, w), bool)
    x0, y0, x1, y1 = _pixels(box, RING[1], w, h)
    ring[y0:y1, x0:x1] = True
    x0, y0, x1, y1 = _pixels(box, RING[0], w, h)
    ring[y0:y1, x0:x1] = False
    if not ring.any():
        return 0.0
    diff = np.abs(run[i].astype(np.int16) - take[i].astype(np.int16)).mean(-1)
    return float((diff[ring] >= CHANGED).mean())


def _drawn_back(per, take_frame, found, box, query):
    """Whether one of the run frame's boxes of the query (`found`) is the removed instance still there (IoU >= SAME
    with its box) or drawn again near its place: its centre in the box grown by BACK_NEAR of its size on each side, and on
    no other instance in the original frame, preserving nearby instances."""
    if any(iou(b, box) >= SAME for b in found):
        return True
    w, h = box[2] - box[0], box[3] - box[1]
    near = [b for b in found if box[0] - BACK_NEAR * w <= centre(b)[0] <= box[2] + BACK_NEAR * w
            and box[1] - BACK_NEAR * h <= centre(b)[1] <= box[3] + BACK_NEAR * h]
    if not near:
        return False
    others = [o for o in boxes(per, take_frame, query, CANDIDATE) if iou(o, box) < SAME]
    return any(all(iou(b, o) < SAME for o in others) for b in near)


def check_remove(per, take, run, entry):
    """Whether the removed instance is gone: the take's instance at each point, followed through its shot, and in
    the run's same frames a box of the query on it or drawn again near it (_drawn_back) counted as still seen. Beside
    it, the share of the ring round its box that changed (changed_around): a neighbour the removal redrew (a parked
    car) shows there."""
    from freedirector.harness.rendering.kinds import points_of
    from freedirector.harness.registry import ToolError
    seen, samples, around = 0, 0, []
    shots = entry.get("shots")
    spans = [(round(a * FPS), round(b * FPS)) for a, b in shots] if shots else None
    for point in points_of(entry.get("at")):
        if spans is not None:
            frame = round(point[2] * FPS)
            owners = [(lo, hi) for lo, hi in spans if lo <= frame < hi]
            if len(owners) != 1:
                raise ToolError(f"Point at frame {frame} must be inside exactly one selected shot [first,end)")
            lo, hi = owners[0]
            window = [lo / FPS, (hi - 1) / FPS]
        else:
            window = entry["time"]
        for i, box in _instance(per, take, entry["query"], point, window).items():
            samples += 1
            seen += _drawn_back(per, take[i], boxes(per, run[i], entry["query"], CANDIDATE), box, entry["query"])
            around.append((changed_around(take, run, i, box), i, box))
    share = round(seen / samples, 3) if samples else None
    out = {"check": "gone", "met": bool(share is not None and share <= GONE_AT_MOST), "seen_share": share,
           "samples": samples, "rule": f"the instance seen in at most {GONE_AT_MOST:.0%} of the samples of its shot"}
    if around:
        worst = max(around)
        out["changed_around"] = round(float(np.median([a for a, _, _ in around])), 3)
        out["changed_around_worst"] = {"t": round(worst[1] / FPS, 2), "share": round(worst[0], 3),
                                       "box": [round(v, 3) for v in worst[2]]}
        if out["changed_around"] > AROUND_WARN:
            out["warn"] = (f"{out['changed_around']:.0%} of the ring round the removed object changed (worst at "
                           f"{out['changed_around_worst']['t']} s): something beside it was redrawn; look there and "
                           "protect it")
    return out


def _position_samples(per, take, run, entry):
    """Pair the requested subjects only. Never give a pin credit for another instance.

    In a pinned shot, follow the selected boxes in the source. Reserve each
    unchanged neighbour's detection in the edit before measuring the remainder.
    A shot without a pin retains the existing whole-query interpretation.
    """
    from functools import cache
    from freedirector.harness.rendering.kinds import points_of

    query = entry["query"]
    n = min(len(take), len(run))
    # Legacy time-only checks include the last sample. Cuts are half-open.
    inclusive = 0 if entry.get("shots") else 1
    spans = [(max(0, round(a * FPS)), min(n, round(b * FPS) + inclusive))
             for a, b in _seconds(entry)]
    points = points_of(entry.get("at"))
    groups = [[] for _ in spans]
    if points:
        from freedirector.harness.composition.layertools import _point_groups
        from freedirector.harness.registry import ToolError
        from freedirector.vision.regions import nearest_box
        try:
            groups = _point_groups(points, spans)
        except ToolError as err:
            return [], str(err)

    @cache
    def source(i):
        return boxes(per, take[i], query, CANDIDATE)

    samples = []
    for (lo, end), pins in zip(spans, groups):
        if not pins:
            for i in range(lo, end, EVERY):
                a = boxes(per, take[i], query)
                if a:
                    samples.append((i, a, boxes(per, run[i], query)))
            continue

        selected = {}
        phase = min(round(t * FPS) for _, _, t in pins)
        for x, y, t in pins:
            anchor = round(t * FPS)
            found = source(anchor)
            idx = nearest_box(found, x, y, unique=True)
            if idx is None:
                return [], f"missing or ambiguous source selection at frame {anchor}; pin one distinct subject"
            track = _follow(source, found[idx], anchor, lo, end, phase)
            if not track:
                return [], f"cannot follow the selected point in frame {anchor}"
            for i, target in track.items():
                row = selected.setdefault(i, [])
                if target not in row:
                    row.append(target)

        for i, targets in sorted(selected.items()):
            edited = list(boxes(per, run[i], query, CANDIDATE))
            if len(edited) != len(source(i)):
                return [], f"missing or extra detection at frame {i}; check for a lost subject or a duplicate"
            reserved = set()
            for other in source(i):
                if other in targets:
                    continue
                matches = [k for k, b in enumerate(edited) if iou(b, other) >= SAME]
                if len(matches) != 1 or matches[0] in reserved:
                    return [], f"cannot distinguish the selected subject from a neighbour at frame {i}"
                reserved.add(matches[0])
            edited = [b for k, b in enumerate(edited) if k not in reserved]
            if len(edited) != len(targets):
                return [], f"ambiguous selected detections at frame {i}"
            samples.append((i, targets, edited))
    return samples, None


def check_move(per, take, run, entry):
    """Whether the subject moved its way by at least MOVED_AT_LEAST of dx: the mean centre of the query's boxes in
    the take and in the run, sample by sample over the edit's time; and whether a box of it stays at the old place
    (left_at_old: a copy, or the subject pulled back), a run box at a take box's place and at none's moved place by
    the sample's own shift (one of a group can land where another stood, after a move of all of dx or part of it)."""
    dx = entry["dx"]
    near = OLD_NEAR * abs(dx)
    shifts, left = [], 0
    samples, why = _position_samples(per, take, run, entry)
    for _, a, b in samples:
        if a and b:
            was = [centre(x)[0] for x in a]
            shift = np.mean([centre(y)[0] for y in b]) - np.mean(was)
            shifts.append(shift)
            left += any(any(abs(y - x) <= near for x in was) and all(abs(y - x - shift) > near for x in was)
                        for y in (centre(z)[0] for z in b))
    shift = round(float(np.median(shifts)), 3) if shifts else None
    left_share = round(left / len(shifts), 3) if shifts else None
    moved = shift is not None and shift * np.sign(dx) >= MOVED_AT_LEAST * abs(dx)
    out = {"check": "moved", "met": bool(moved and left_share <= LEFT_AT_MOST), "shift": shift, "dx": dx,
           "left_at_old": left_share, "samples": len(shifts),
           "rule": f"the subject's centre moved at least {MOVED_AT_LEAST:.0%} of dx, its way, and a box of it is left "
                   f"at the old place in at most {LEFT_AT_MOST:.0%} of the samples"}
    if why:
        out.update(met=None, why=why)
    elif shift is not None and not moved and not re.search(r"\b(shadows?|reflections?)\b", entry["query"]):
        out["warn"] = ("the subject came back to its old place, and the query names no shadow: left behind, its shadow "
                       "makes the model draw it back above it. Name it with the subject (\"man. woman. shadow.\"), "
                       "then take the next tries (a later entry), the prompt saying where it now is (phrase, push, the "
                       "prompt reworded); a move in words to a place, with its tries (move(take, words=\"the running "
                       "couple\", to=\"the right side of the road\", tries=3)), does all of these")
    return out


def _colour(frame, box):
    """The mean RGB of a frame inside a box."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = _pixels(box, 0, w, h)
    patch = frame[y0:y1, x0:x1].reshape(-1, frame.shape[2])
    return patch.mean(0) if len(patch) else np.zeros(frame.shape[2])


def check_mirror(per, take, run, entry):
    """Whether the subject is mirrored: in each sample of its time where the take shows it, the run has as many boxes
    of the query, and each take box's own box in the run sits at its mirrored centre (1 - x, y), within MIRRORED. A
    take box's own box is the run box nearest it in mean colour, one each: a pair standing symmetrically fills the
    same places mirrored or not, so places alone would take the unmirrored take for its mirror image. Samples whose run
    shows more boxes than the take (a figure drawn where a subject stood) or fewer (a subject lost) are counted apart
    and warned of."""
    good, samples, more, fewer = 0, 0, [], []
    pairs, why = _position_samples(per, take, run, entry)
    for i, a, b in pairs:
        samples += 1
        if len(b) != len(a):
            (more if len(b) > len(a) else fewer).append(round(i / FPS, 2))
            continue
        ca, cb = [_colour(take[i], x) for x in a], [_colour(run[i], y) for y in b]
        near = sorted((float(np.abs(p - q).sum()), j, k) for j, p in enumerate(ca) for k, q in enumerate(cb))
        mine, ok = {}, True
        for _, j, k in near:
            if j not in mine and k not in mine.values():
                mine[j] = k
        for j, k in mine.items():
            (xa, ya), (xb, yb) = centre(a[j]), centre(b[k])
            ok = ok and abs(xb - (1 - xa)) + abs(yb - ya) <= MIRRORED
        good += ok
    share = round(good / samples, 3) if samples else None
    out = {"check": "mirrored", "met": bool(share is not None and share >= MIRRORED_AT_LEAST), "mirrored_share": share,
           "samples": samples, "rule": f"as many boxes as the take's, each take box's own (nearest in colour) at its "
                                       f"mirrored centre, in at least {MIRRORED_AT_LEAST:.0%} of the samples"}
    if why:
        out.update(met=None, why=why)
    if more or fewer:
        out["boxes_off"] = {"more": more, "fewer": fewer}
        said = [f"more boxes of the query than the take at {more} s (a figure drawn where a subject stood?)"] * bool(more)
        said += [f"fewer at {fewer} s (a subject lost?)"] * bool(fewer)
        out["warn"] = f"the run shows {' and '.join(said)}: look at the frames there"
    return out


def check_copy(per, take, run, entry):
    """Whether one more of the object is there: in each sample of its shots where the take shows it and a take box's
    centre shifted dx stays in the frame, the run has one box of the object more than the take, and one of them sits
    at a take box's shifted centre, within COPIED, where no take box is. The object is its query's first word (what
    it carries is copied with it and excluded from the count)."""
    query, dx, good, samples = entry["query"].split(".")[0].strip() or entry["query"], entry["dx"], 0, 0
    for t0, t1 in entry.get("shots") or [entry["time"]]:
        for i in range(round(t0 * FPS), min(round(t1 * FPS), len(take) - 1, len(run) - 1) + 1, EVERY):
            a = [centre(x) for x in boxes(per, take[i], query)]
            aims = [(x + dx, y) for x, y in a if 0 < x + dx < 1]
            if not aims:
                continue
            samples += 1
            b = [centre(y) for y in boxes(per, run[i], query)]
            new = [p for p in b if all(abs(p[0] - x) + abs(p[1] - y) > COPIED for x, y in a)]
            good += len(b) == len(a) + 1 and any(abs(p[0] - x) + abs(p[1] - y) <= COPIED for p in new
                                                 for x, y in aims)
    share = round(good / samples, 3) if samples else None
    return {"check": "copied", "met": bool(share is not None and share >= COPIED_AT_LEAST), "copied_share": share,
            "samples": samples, "rule": f"one box of the query more than the take's, at a take box's centre shifted "
                                        f"dx, in at least {COPIED_AT_LEAST:.0%} of the samples"}


def _expected(entry):
    """Check the caller's visible description if provided, otherwise the prompt phrase."""
    return entry.get("expect") or entry["phrase"]


def question(entry):
    """The yes/no question of an edit's new look or effect, from its words (_expected)."""
    if entry["kind"] == "effect":
        return f"Does the {entry['query']} in this frame show {_expected(entry)}? Answer yes or no."
    return f"Does this frame show {_expected(entry)}? Answer yes or no."


def pair_question(entry):
    """Compare edited and original frames to distinguish a partial change from the requested appearance."""
    said = "The first image is the original, the second the edit."
    if entry["kind"] == "effect":
        return f"{said} Does the {entry['query']} in the second image show {_expected(entry)}, which the first does " \
               "not? Answer yes or no."
    return f"{said} In the second image, has the {entry['query']} become {_expected(entry)}, with its look in the " \
           "first image gone? Answer yes or no."


def check_look(judge, pngs, entry, takes=None, *, judge_group=None):
    """Whether the new look or effect is there: Qwen3-VL's yes at three times of the edit (or on a probe's preview);
    with `takes` (the take's frames at the same times), also its yes to pair_question on each take and run frame
    together, and the look holds only where both say yes."""
    rows = [([path], question(entry)) for path in pngs]
    count = len(rows)
    if takes is not None:
        rows.extend(([before, after], pair_question(entry)) for before, after in zip(takes, pngs))
    answers = judge_group(rows) if judge_group else [judge(paths, q) for paths, q in rows]
    scores = [round(float(p), 3) for p in answers]
    if len(scores) != len(rows):
        raise ValueError("Missing answers for the appearance check")
    p = scores[:count]
    need = min(2, len(p))
    out = {"check": "look", "question": question(entry), "p_yes": p}
    if takes is None:
        return dict(out, met=bool(sum(v >= LOOK_P for v in p) >= need),
                    rule=f"yes with p >= {LOOK_P} at {need} of {len(p)} frames")
    pair = scores[count:]
    both = sum(v >= LOOK_P and w >= LOOK_P for v, w in zip(p, pair))
    return dict(out, met=bool(both >= need), pair_question=pair_question(entry), p_pair=pair,
                rule=f"yes with p >= {LOOK_P} to both questions at {need} of {len(p)} frames")


PLACE = {   # Compare the vacated area with its source using independent questions.
    "still_there": (-1, "Is the {w}, or any part of it, still visible in the second image?"),
    "new_thing": (-1, "Has something new that is not in the first image been put where the {w} was (an object, an animal, "
                      "a person, a vehicle, letters)?"),
    "swapped": (-1, "Was the {w} replaced by another object in the second image, instead of just being taken away?"),
    "empty": (1, "Is the place where the {w} stood empty in the second image, with only the background there?"),
    "blurred": (-1, "Is the place where the {w} was blurry, smeared or ghostly in the second image?"),
    "clean": (1, "Is the removal clean, the place of the {w} showing only background that continues its surroundings, "
                 "sharp and without smears?")}
PLACE_P = 0.3        # a yes this likely to one of the first three at any moment, and the place is not empty,
EMPTY_P = 0.7        # nor when it is called empty with less than this
SHARP_LEAST = 0.5    # Relative detail threshold used alongside the visual blur check.


CHANGE = {   # Rate requested changes and collateral damage separately.
    "replace": {
        "is_there": (1, "Does the second image show a {t} where the {w} was?"),
        "old_left": (-1, "Is any part of the old {w} still visible in the second image?"),
        "natural": (1, "Does the {t} in the second image look complete, sharp and natural, like a real one filmed in this "
                       "place?"),
        "damage": (-1, "Has anything other than the {w} been changed, blurred or damaged in the second image?")},
    "recolor": {
        "is_there": (1, "Is the {w} {t} in the second image?"),
        "old_left": (-1, "Does a part of the {w} still have its old colour in the second image?"),
        "natural": (1, "Do the light, folds and texture of the {w} in the second image look natural?"),
        "damage": (-1, "Has anything other than the {w} changed its colour in the second image?")},
    "restyle": {
        "is_there": (1, "Does the {w} look like a {t} in the second image?"),
        "old_left": (-1, "Does a part of the {w} still have its old look in the second image?"),
        "natural": (1, "Does it look complete, sharp and natural in the second image, like a real one filmed in this place?"),
        "damage": (-1, "Has anything other than the {w} been changed, blurred or damaged in the second image?")}}
ADDED = (-1, "Apart from the {t}, has a new object appeared in the second image that is not in the first image?")   # asked
             # only where the place beside a new object was drawn too (a pale teapot behind the kettle)
ASKED = {"replace": "replace the {w} with a {t}", "recolor": "make the {w} {t}", "restyle": "turn the {w} into a {t}"}


def round_hole(hole, w, h):
    """The part of the frame a changed place is looked at in: its box and as much again round it, in px."""
    import numpy as np
    ys, xs = np.where(hole)
    side = max(np.ptp(xs), 1.3 * np.ptp(ys), 170) * 1.45
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    return (int(max(0, cx - side / 2)), int(max(0, cy - side / 2.6)),
            int(min(w, cx + side / 2)), int(min(h, cy + side / 2.6)))


def beside(before, after, where, moments, place=False):
    """What can be measured of an edit round its object: changed_beside, the share of the pixels in a band just outside
    `where` whose colour changed (CHANGED); changed_inside, the share inside `where`; mask_share & mask_range, the share
    of the frame covered by `where`; edit_share, the share of the whole frame that changed; for an emptied `place`, sharp:
    its fine detail over that of the band round it."""
    import numpy as np
    try:
        import cv2
    except ImportError:
        return {}
    fine = lambda f: (lambda g: np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.6)))(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32))
    grown = lambda m, px: cv2.dilate(m, np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0
    changed, inside, shares, edit_shares, sharp = [], [], [], [], []
    for i in moments:
        m, a, b = where[i].astype(np.uint8), np.asarray(before[i]), np.asarray(after[i])
        band = grown(m, 40) & ~grown(m, 6)
        if m.sum() < 100 or band.sum() < 200:
            continue
        delta = np.abs(a.astype(np.int16) - b).mean(-1) > CHANGED
        changed.append(float(delta[band].mean()))
        inside.append(float(delta[m > 0].mean()))
        shares.append(float((m > 0).mean()))
        edit_shares.append(float(delta.mean()))
        inner = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
        if place and inner.sum() >= 200:
            f = fine(b)
            sharp.append(float(f[inner].mean() / max(f[band].mean(), 0.3)))
    return {**({"changed_beside": round(float(np.median(changed)), 3)} if changed else {}),
            **({"changed_inside": round(float(np.median(inside)), 3)} if inside else {}),
            **({"mask_share": round(float(np.median(shares)), 4),
                "mask_range": [round(float(min(shares)), 4), round(float(max(shares)), 4)]} if shares else {}),
            **({"edit_share": round(float(np.median(edit_shares)), 4)} if edit_shares else {}),
            **({"sharp": round(float(np.median(sharp)), 2)} if sharp else {})}


def outline_edge(outline):
    """A thin 2-px contour of the tracked `outline` mask for visual inspection on contact sheets."""
    import numpy as np
    m = (np.asarray(outline) > 0).astype(np.uint8)
    try:
        import cv2
        k = np.ones((3, 3), np.uint8)
        return (cv2.dilate(m, k) > 0) & ~(cv2.erode(m, k) > 0)
    except ImportError:
        padded = np.pad(m, 1, mode="constant")
        eroded = (padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:] & m) > 0
        return (m > 0) & ~eroded


def changed_outside(before, after, outline, px=4):
    """The pixels of one frame that changed (CHANGED) outside an edit's own `outline`, specks left out."""
    import cv2
    import numpy as np
    moved = np.abs(np.asarray(before).astype(np.int16) - after).mean(-1) > CHANGED
    moved &= ~(cv2.dilate(outline.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0)
    return cv2.morphologyEx(moved.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def _worst(judge_group, told, questions, pairs, **words):
    """Qwen3-VL's yes to each question on each (original, edited) picture pair, the worst moment of each, and their
    signed sum: it ranks the takes of one edit, and says nothing across edits."""
    rows = [(list(pair), (told + q + " Answer yes or no.").format(**words)) for _, q in questions.values() for pair in pairs]
    p, n = [float(x) for x in judge_group(rows)] if rows else [], len(pairs)
    worst = {k: round((min if good > 0 else max)(p[i * n:(i + 1) * n]), 3)
             for i, (k, (good, _)) in enumerate(questions.items())} if n else {}
    return {"p": worst, "score": round(sum(questions[k][0] * v for k, v in worst.items()), 3)}


def check_place(judge_group, words, pairs, sharp=None, filled=False):
    """Whether a removal left its place empty: Qwen3-VL's yes to PLACE on each (original, edited) picture pair, and whether it
    is a blur: called blurry and measured so (`sharp`, beside), as neither tells alone. `filled`: what no frame shows was only
    filled from its surroundings. In this case a visual blur report suffices even on a smooth surface."""
    out = _worst(judge_group, "The first image is the original, the second the same picture with the {w} removed. ", PLACE,
                 pairs, w=words)
    p = out["p"]
    blurred = bool(p) and p["blurred"] >= LOOK_P and (filled or sharp is not None and sharp < SHARP_LEAST)
    blur_rule = (
        f"not flagged blurred (blurred requires p >= {LOOK_P} alone for filled=True)"
        if filled else
        f"not flagged blurred (blurred requires both p >= {LOOK_P} and local sharpness < {SHARP_LEAST:g} relative to surroundings)"
    )
    return {"check": "place", **out, "blurred": blurred,
            "met": (max(p[k] for k in ("still_there", "new_thing", "swapped")) < PLACE_P
                    and p["empty"] >= EMPTY_P and not blurred) if p else None,
            "rule": f"local check only (not final quality approval): at {len(pairs)} sampled moments, "
                    f"still_there/new_thing/swapped each < {PLACE_P}, empty >= {EMPTY_P}, and {blur_rule}"}


def check_change(judge_group, change, words, phrase, pairs, beside=False):
    """Whether an object (`words`) took its new look (`phrase`: a replacement's new object, a recolour's colour, a
    restyle's look): Qwen3-VL's yes to CHANGE on each (original, edited) picture pair; `beside`, where what is round a
    new object was drawn too, asks for something else there."""
    questions = {**CHANGE[change], **({"added": ADDED} if beside and change == "replace" else {})}
    bare = lambda said: re.sub(r"^(?:the|a|an|his|her|their|its|my|your|our)\s+", "", said.strip().strip("."), flags=re.I)
    out = _worst(judge_group, "The first image is the original, the second the edited one. The request was \""
                 + ASKED[change] + "\". ", questions, pairs, w=bare(words), t=bare(phrase))
    p = out["p"]
    if p:
        met = p["is_there"] >= LOOK_P and max(p["old_left"], p["damage"], p.get("added", 0.0)) < LOOK_P
    else:
        met = None
    what = "object" if change == "replace" else "look"
    rule = (f"the new {what} seen, nothing of the old one{', nothing else new' if 'added' in p else ''} "
            f"and no collateral damage, each at p {LOOK_P}")
    return {"check": "change", "change": change, **out, "met": met, "rule": f"{rule}, at {len(pairs)} moments"}


def look_times(entry, span=None):
    """Sample at one quarter, one half and three quarters of the edited shot intervals.
    Intersect with the object's span where available and never sample gaps between shots."""
    parts = [list(w) for w in entry.get("shots") or [entry["time"]]]
    if span:
        parts = [[max(a, span[0]), min(b, span[1])] for a, b in parts if max(a, span[0]) < min(b, span[1])] or parts
    total, out = sum(b - a for a, b in parts), []
    for k in (1, 2, 3):
        left = total * k / 4
        for a, b in parts:
            if left < b - a:
                out.append(round(a + left, 2))
                break
            left -= b - a
    return out


def more_people(per, take, run, times):
    """Find sampled times where more people are detected in the edit than in the source."""
    out = []
    for t in times:
        i = min(round(t * FPS), len(take) - 1, len(run) - 1)
        if len(boxes(per, run[i], "person")) > len(boxes(per, take[i], "person")):
            out.append(t)
    return out


AROUND = 0.25      # a look's check frame: its object's box widened by this share of its size on each side,
SMALLEST = 0.3     # and at least this share of the frame's width and height (a headband seen with the head under it)


def around(boxes, t):
    """The part of the frame a look's check asks about at t seconds: its object's box ([x0, y0, x1, y1], fractions) in
    the latent frame nearest t, widened by AROUND of its size and to SMALLEST of the frame, shifted inside it; None
    with no boxes or none there (the whole frame is asked). boxes: [(t, box or None)] of the object's mask."""
    if not boxes:
        return None
    box = min(boxes, key=lambda tb: abs(tb[0] - t))[1]
    if box is None:
        return None
    out = []
    for lo, hi in ((box[0], box[2]), (box[1], box[3])):
        half = max((hi - lo) * (1 + 2 * AROUND), SMALLEST) / 2
        a = min(max((lo + hi) / 2 - half, 0.0), max(1.0 - 2 * half, 0.0))
        out.append((round(a, 3), round(min(a + 2 * half, 1.0), 3)))
    return [out[0][0], out[1][0], out[0][1], out[1][1]]


CARRIER = "person"     # an object's motion is followed on the person it is on (a headband's, a robe's: their wearer's)
CARRIES = 0.5          # ... the detector's box at the seed frame holding at least this share of the object's cells
NEAR = 0.015           # the take's outline may lie this far (a share of the subject's size) outside the run's
BULK = 0.15            # and the run's this far outside the take's: the bulk a new costume may add (a cel robe's sleeves)
OFF = 0.02             # a frame is off when what lies past those exceeds this share of the take's outline's area
PATH_OFF = 0.2         # a new shape's frame is off where its box's centre lies this share of its size from the take's
SIZE_OFF = 0.3         # ... or its box's diagonal is this share larger or smaller than the take's
KEPT_AT_LEAST = 0.9    # the motion holds when at least this share of the frames is not off
SEED_AGREES = 0.5      # the take's outline at the seed covers the object's mask and lies in its seed box this far
SEEN_AT_LEAST = 0.0005     # a frame is scored where the take's outline covers at least this share of it
WORST, WORST_APART = 3, 0.5    # a motion check names its WORST frames (the farthest past their limit), at least
                               # WORST_APART s apart
JOINTS_READ = 6        # a person's frame is read on joints where the take shows this many of his confident (freedirector.vision.pose)
JOINT_OFF = 0.12       # ... and is off where the second farthest lies more than this share of his size from the take's
                       # (about a hand's length), or the run shows fewer than half of them
ADJUST = "a later entry (the noise level: 2, then 3) keeps more of the take's motion; it may weaken the new look"


def _inner(cells):
    """The most inner of bool cells [rows, columns] (eroded until one step before none is left): (x, y) fractions."""
    import torch
    from freedirector.vision import seams
    c = torch.as_tensor(np.asarray(cells))[None]
    while seams.shrink(c, 1).any():
        c = seams.shrink(c, 1)
    ys, xs = np.nonzero(c[0].numpy())
    i = len(ys) // 2
    return float((xs[i] + 0.5) / cells.shape[1]), float((ys[i] + 0.5) / cells.shape[0])


def seeds(entry, cells, n):
    """The tracker's seed in each of the edit's shots of a take of n frames: (the shot's first frame, its end, the seed
    frame, the object's box there [x0, y0, x1, y1], a point on it (x, y)), from its mask's cells (bool [latent
    frames, rows, columns]): the entry's first grounded point in the shot, the box where the point is; without one,
    the frame with the largest box, using a point well inside the mask to avoid nearby distractors."""
    from freedirector.vision import regions, seams
    cells = np.asarray(cells)
    lat, out = seams.latent_of(n, len(cells)), []
    for shot in entry.get("shots") or [entry["time"]]:
        lo, hi = regions.frame_span(shot, n)
        boxes = {}
        for k in range(lo, hi):
            ys, xs = np.nonzero(cells[lat[k]])
            if len(ys):
                gh, gw = cells.shape[1:]
                boxes[k] = [xs.min() / gw, ys.min() / gh, (xs.max() + 1) / gw, (ys.max() + 1) / gh]
        if not boxes:
            continue
        at = [p for p in entry.get("at") or [] if lo <= round(p[2] * FPS) < hi]
        if at:
            k, point = min(boxes, key=lambda f: abs(f - round(at[0][2] * FPS))), tuple(at[0][:2])
        else:
            k = max(boxes, key=lambda f: (boxes[f][2] - boxes[f][0]) * (boxes[f][3] - boxes[f][1]))
            point = _inner(cells[lat[k]])
        out.append((lo, hi, k, boxes[k], point))
    return out


def carrier(per, frame, cells, box):
    """The box the object's motion is followed from at its seed frame (an RGB frame; cells: the object's there, bool
    [rows, columns]; box: its own, 0..1): the detector's CARRIER box (its candidates' threshold) holding the most of
    its cells, at least CARRIES, else its own: (the box, CARRIER or "object"). A new look's outline is the segmenter's
    guess at the new surface. The wearer's outline can be more reliable when clothing changes."""
    ys, xs = np.nonzero(np.asarray(cells))
    x, y = (xs + 0.5) / cells.shape[1], (ys + 0.5) / cells.shape[0]
    held = lambda b: float(np.mean((b[0] <= x) & (x <= b[2]) & (b[1] <= y) & (y <= b[3]))) if len(x) else 0.0
    best = max(boxes(per, frame, CARRIER, CANDIDATE), key=held, default=None)
    if best is not None and held(best) >= CARRIES:
        return best, CARRIER
    return box, "object"


def agreement(outline, cells, box):
    """How a tracked outline (bool [H, W]) sits on its seed: the lesser of the share of the object's mask cells there
    (bool [rows, columns]) it covers and the share of it inside the seed's box (0..1), each grown a cell."""
    import torch
    from freedirector.vision import seams
    gh, gw = cells.shape
    h, w = outline.shape[0] // gh * gh, outline.shape[1] // gw * gw
    o = torch.as_tensor(np.asarray(outline)[:h, :w]).reshape(gh, h // gh, gw, w // gw).any(3).any(1)[None]
    m = torch.as_tensor(np.asarray(cells))[None]
    b = torch.zeros_like(m)
    b[0, int(box[1] * gh):int(np.ceil(box[3] * gh)), int(box[0] * gw):int(np.ceil(box[2] * gw))] = True
    covered = (m & seams.grow(o, 1)).sum() / m.sum().clamp(min=1)
    inside = (o & seams.grow(b, 1)).sum() / o.sum().clamp(min=1)
    return round(float(min(covered, inside)), 3)


def outlines(per, take, run, entry, cells):
    """The outline the object's motion is followed on (carrier: its wearer's, else its own) in the take's frames and in
    the run's over each of the edit's shots, both followed by the segmenter's tracker from the same seed (seeds), so
    the run's outline is found where the take's was, by place and not by words, which may not name the new look:
    ([(the shot's first frame, the take's bool [n, H, W], the run's)], [the seed frames of shots left out: the take's
    outline there not on its seed (SEED_AGREES)], what was followed: CARRIER or "object" per shot)."""
    from freedirector.vision import seams
    n, out, lost, on = min(len(take), len(run)), [], [], []
    cells = np.asarray(cells)
    lat = seams.latent_of(n, len(cells))
    for lo, hi, k, box, point in seeds(entry, cells, n):
        seed, what = carrier(per, take[k], cells[lat[k]], box)
        a = per.video_masks(take[lo:hi], k - lo, [seed], [point])
        if agreement(a[k - lo], cells[lat[k]], seed) < SEED_AGREES:
            lost.append(k)
            continue
        out.append((lo, a, per.video_masks(run[lo:hi], k - lo, [seed], [point])))
        on.append(what)
    return out, lost, on


def beyond(a, b, d):
    """Per frame, how many px of an outline a (bool [n, H, W]) lie farther than d px from outline b (a square)."""
    import torch
    from freedirector.vision import seams
    a, b = torch.as_tensor(np.asarray(a)), torch.as_tensor(np.asarray(b))
    return (a & ~seams.grow(b, d)).flatten(1).sum(1)


def _box(outline):
    """An outline's (bool [H, W]) box: its centre (x, y) and its diagonal, in px."""
    ys, xs = np.nonzero(outline.any(1))[0], np.nonzero(outline.any(0))[0]
    h, w = ys[-1] - ys[0] + 1, xs[-1] - xs[0] + 1
    return np.array([xs[0] + w / 2, ys[0] + h / 2]), float(np.hypot(h, w))


def object_size(outline):
    """An object's size in px: its outline's (bool [n, H, W]) median box diagonal over the frames it is seen in."""
    diag = [_box(m)[1] for m in np.asarray(outline) if m.mean() >= SEEN_AT_LEAST]
    return float(np.median(diag)) if diag else 0.0


def motion_scores(pairs):
    """[(t, off)] of each frame of outlines' pairs where the take's outline is seen (SEEN_AT_LEAST): the share of the
    take's outline's area lying farther than NEAR of the subject's size outside the run's, and of the run's farther
    than BULK outside the take's. An arm or a leg moved, a punch not thrown, a body shifted or reframed is off; a new
    costume's bulk (the run's outline round the take's) and the tracker's jitter at the edge are not, nor is a limb's
    width out of place averaged away over the whole outline."""
    import torch
    out = []
    for lo, a, b in pairs:
        size = object_size(a)
        near, bulk = max(1, round(NEAR * size)), max(1, round(BULK * size))
        for i in range(0, len(a), 16):
            x, y = a[i:i + 16], b[i:i + 16]
            area = torch.as_tensor(np.asarray(x)).flatten(1).sum(1).clamp(min=1)
            for j, v in enumerate(((beyond(x, y, near) + beyond(y, x, bulk)) / area).tolist()):
                if x[j].mean() >= SEEN_AT_LEAST:
                    out.append((round((lo + i + j) / FPS, 3), round(v, 3)))
    return out


def new_shape(entry, redraw=0):
    """Use location, size and path checks for objects with a new silhouette.
    Always apply these to replace_shape. Apply them to replace or a look blended with
    redraw when the expected description contains none of the original query terms."""
    if entry["kind"] == "replace_shape":
        return True
    if entry["kind"] != "replace" and not (entry["kind"] == "look" and redraw):
        return False
    said = _expected(entry).lower()
    return not any(re.search(rf"\b{w}(e?s)?\b", said) for w in re.findall(r"[a-z]+", entry["query"].lower())
                   if len(w) > 2 and w not in PLAIN | {"the", "and"})


def box_scores(pairs):
    """[(t, d)] of each frame of outlines' pairs where the take's outline is seen (SEEN_AT_LEAST): how far the run's box
    round its outline strays from the take's, the larger of its centre's distance over PATH_OFF of the subject's size
    (object_size) and its diagonal's change over SIZE_OFF (as log ratios), so a frame is off past 1; inf where the
    run's outline is not seen. A new shape keeps the take's place, size and path, not its outline: a panda for a man
    that stands where he dances is read on his joints (joint_scores), a creature of another build on its box."""
    out = []
    for lo, a, b in pairs:
        size = object_size(a)
        for i in range(len(a)):
            x, y = np.asarray(a[i]), np.asarray(b[i])
            if x.mean() < SEEN_AT_LEAST:
                continue
            t = round((lo + i) / FPS, 3)
            if y.mean() < SEEN_AT_LEAST:
                out.append((t, float("inf")))
                continue
            (ca, da), (cb, db) = _box(x), _box(y)
            d = max(np.hypot(*(cb - ca)) / (PATH_OFF * size), abs(np.log(db / da)) / np.log(1 + SIZE_OFF))
            out.append((t, round(float(d), 3)))
    return out


def check_path(old, new):
    """Whether a new object with an outline of its own goes where the old one went (bool [n, H, W] each): how far the
    centres of their boxes come apart, less the distance they usually keep (a bottle stands lower than the cup it
    replaced), against the old one's size. Mark missing detections or deviations beyond PATH_OFF."""
    n, size = min(len(old), len(new)), object_size(old)
    apart = [_box(b)[0] - _box(a)[0] if b.mean() >= SEEN_AT_LEAST else None
             for a, b in zip(old[:n], new[:n]) if a.mean() >= SEEN_AT_LEAST]
    seen = [d for d in apart if d is not None]
    usual = np.median(seen, 0) if seen else 0
    off = [float("inf") if d is None else float(np.hypot(*(d - usual))) / size for d in apart]
    kept = round(sum(d <= PATH_OFF for d in off) / len(off), 3) if off else None
    return {"check": "path", "kept": kept, "furthest": round(max((d for d in off if np.isfinite(d)), default=0.0), 3),
            "met": None if kept is None else kept >= KEPT_AT_LEAST,
            "rule": f"its centre within {PATH_OFF} of the old one's size of where the old one went in {KEPT_AT_LEAST:.0%} "
                    "of the frames"}


def joint_scores(take, run, pairs):
    """[(t, d)] of each frame of a person's outlines' pairs where the take's outline is seen (SEEN_AT_LEAST, the frames
    motion_scores reads) and the take shows JOINTS_READ of his confident joints (freedirector.vision.pose, in the box round both
    outlines, the same box in the take and the run): the second largest of his joints' distances from the take's over
    his size (the median diagonal of their box over the shot), inf where the run shows fewer than half of them; none
    where his size is no size (his joints all at one point). Limb movements generally affect several
    joints while a change of clothing may affect the silhouette alone."""
    from freedirector.vision import pose
    j, out = list(pose.JOINTS), []
    for lo, a, b in pairs:
        read = []
        for i in range(len(a)):
            if np.asarray(a[i]).mean() < SEEN_AT_LEAST:
                continue
            ys, xs = np.nonzero(np.asarray(a[i]) | np.asarray(b[i]))
            box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            (kt, st), (kr, sr) = pose.joints(take[lo + i], box), pose.joints(run[lo + i], box)
            read.append((lo + i, kt[j], st[j] >= pose.CONF, kr[j], sr[j] >= pose.CONF))
        diag = [np.hypot(*np.ptp(kt[ct], 0)) for _, kt, ct, _, _ in read if ct.sum() >= JOINTS_READ]
        size = float(np.median(diag)) if diag else 0.0
        if size <= 0:
            continue
        for f, kt, ct, kr, cr in read:
            if ct.sum() < JOINTS_READ:
                continue
            both = ct & cr
            if both.sum() < ct.sum() / 2:
                out.append((round(f / FPS, 3), float("inf")))
                continue
            d = np.sort(np.linalg.norm(kt - kr, axis=1)[both])[::-1] / size
            out.append((round(f / FPS, 3), float(d[1] if len(d) > 1 else d[0])))
    return out


def check_motion(per, take, run, entry, cells, redraw=0):
    """Whether the run keeps the take's motion of the object: the outline of the person it is or is on (carrier; else
    its own) followed in the take and in the run (outlines; cells: the object's mask cells), each frame off when one
    lies past the other (motion_scores) by more than OFF of its area, or for a new shape (new_shape, with flowedit's
    `redraw` strength) when the run's box strays from the take's past PATH_OFF or SIZE_OFF (box_scores); a person's
    frame is read on his joints instead where the pose model is here and finds them (joint_scores: off past
    JOINT_OFF). It holds when at least KEPT_AT_LEAST of the frames are not off. Names the WORST frames (the farthest
    past their limit), and when it fails the knobs that keep more of the take (ADJUST); not measured for a group
    (several objects' outline) or where the tracker did not follow the object."""
    from freedirector.vision import pose
    if entry.get("group"):
        return {"check": "motion", "met": None, "why": "a group's outline is several objects': not measured"}
    if cells is None:
        return {"check": "motion", "met": None, "why": "no mask of the object to seed the tracker: not measured"}
    pairs, lost, on = outlines(per, take, run, entry, cells)
    new = new_shape(entry, redraw)
    scores, limit = (box_scores(pairs), 1.0) if new else (motion_scores(pairs), OFF)
    if not scores:
        why = f"the tracker's outline did not hold the object at frames {lost}" if lost else "no outline of it"
        return {"check": "motion", "met": None, "why": f"{why} in the take: not measured"}
    person = [p for p, w in zip(pairs, on) if w == CARRIER]
    joints = joint_scores(take, run, person) if person and pose.available() else []
    read = {t: (v, v <= limit, v / limit) for t, v in scores}
    read.update({t: (d, d <= JOINT_OFF, d / JOINT_OFF) for t, d in joints})
    kept = float(np.mean([k for _, k, _ in read.values()]))
    worst = []
    for t, (v, _, _) in sorted(read.items(), key=lambda tv: -tv[1][2]):
        if len(worst) < WORST and all(abs(t - u) >= WORST_APART for u, _ in worst):
            worst.append([t, "lost" if v == float("inf") else round(v, 3)])
    met = kept >= KEPT_AT_LEAST
    whose = f"the {CARRIER}" if CARRIER in on else "the object"
    lines = (f"box round the tracker's outline in the run against the take's (a new shape: its outline is not the "
             f"take's), a frame off when its centre lies more than {PATH_OFF:g} of its size from the take's or it is "
             f"more than {SIZE_OFF:.0%} larger or smaller" if new else
             f"outline in the run against the take's, a frame off when more than {OFF:g} of its area lies past the "
             f"other's (the take's by {NEAR:g} of its size, the run's by {BULK:g})")
    held = f"the motion holds when at least {KEPT_AT_LEAST:g} of the frames it is seen in are not off"
    rule = (f"{whose}'s joints (RTMW-x) in the run against the take's where the take shows {JOINTS_READ} of them, a "
            f"frame off when the run shows fewer than half of them or the second farthest lies more than "
            f"{JOINT_OFF:g} of his size from the take's; elsewhere his {lines}; {held}" if joints else
            f"{whose}'s {lines}; {held}")
    kept_by = round(float(np.mean([v <= limit for _, v in scores])), 3)
    return {"check": "motion", "on": whose, "kept": round(kept, 3), "frames": len(read), "worst": worst, "met": met,
            "rule": rule, **({"shape": "new"} if new else {}),
            **({"joints": {"read": len(joints), ("box" if new else "outline") + "_kept": kept_by}} if joints else {}),
            **({"not_followed_at": lost} if lost else {}), **({} if met else {"adjust": ADJUST})}


def checks(per, judge, take, run, made, png_at, take_png_at=None, moved=None, *, judge_group=None):
    """Check each edit in made against the source frames and return checks keyed by name.
    png_at(t) and take_png_at(t) provide the edited and original frame paths. When boxes are
    available, png_at(t, part) restricts the question to the subject. A look or replacement
    must pass both appearance and motion. Preserve the separate look_met result.
    Use moved for motion when a composite could hide the repair's actual pose. The redraw
    strength determines whether a FlowEdit look changes shape. Count has no automated check."""
    out = {}
    for name, m in made.items():
        entry = m["entry"]
        if entry["kind"] == "remove":
            out[name] = check_remove(per, take, run, entry)
        elif entry["kind"] == "move":
            out[name] = check_move(per, take, run, entry)
        elif entry["kind"] == "mirror":
            out[name] = check_mirror(per, take, run, entry)
        elif entry["kind"] == "duplicate":
            out[name] = check_copy(per, take, run, entry)
        elif entry["kind"] in LOOK + ("effect",):
            times = look_times(entry, m.get("span"))
            parts = [around(m.get("boxes"), t) for t in times]
            at = lambda frame_at, t, part: frame_at(t) if part is None else frame_at(t, part)
            out[name] = check_look(judge, [at(png_at, t, p) for t, p in zip(times, parts)], entry,
                                   [at(take_png_at, t, p) for t, p in zip(times, parts)] if take_png_at else None,
                                   judge_group=judge_group)
            if any(parts):
                out[name]["parts"] = parts
            more = more_people(per, take, run, times) if entry["kind"] in ("replace", "replace_shape") else []
            if more:
                out[name].update(people_more=more, warn=f"the run shows more people than the take at {more} s (a "
                                                        "figure drawn in the replaced region?): look at the frames there")
            if entry["kind"] in LOOK and per is not None and len(take) and len(run):
                try:
                    motion = check_motion(per, take, run if moved is None else moved, entry, m.get("cells"),
                                          m.get("redraw", 0))
                except Exception as e:  # noqa: BLE001 (a tracker that cannot follow it leaves the look's verdict)
                    motion = {"check": "motion", "met": None, "why": f"not measured: {type(e).__name__}: {e}"}
                out[name].update(look_met=out[name]["met"], motion=motion,
                                 met=out[name]["met"] and motion["met"] is not False)
    return out


def preview_checks(judge, previews, made, half, upper=None):
    """A probe's look checks: each look or effect edit's question on the run's half (the lower) of its last preview
    sheet, and with `upper` (the source's half, above it) also asked against the source. previews: {edit name: the
    sheet's path}; half(path), upper(path): the lower and the upper half saved as a PNG path."""
    return {name: check_look(judge, [half(previews[name])], m["entry"],
                             [upper(previews[name])] if upper else None) for name, m in made.items()
            if m["entry"]["kind"] in LOOK + ("effect",) and name in previews}


def _words(query):
    return {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) > 3 and w not in PLAIN}


def _segments(prompt):
    """(start seconds or None for the take-wide text, text) of an H3 prompt's description: its text before the first
    shot's time, then each shot from its "At mm:ss.sss" on; the soundscape and music after it are left out."""
    text = re.split(r"\boverall_soundscape:|\bnon_diegetic_music:", prompt)[0]
    times = list(re.finditer(r"\bAt (\d+):(\d+(?:\.\d+)?)", text))
    if not times:
        return [(None, text)]
    out = [(None, text[:times[0].start()])]
    for k, m in enumerate(times):
        end = times[k + 1].start() if k + 1 < len(times) else len(text)
        out.append((int(m.group(1)) * 60 + float(m.group(2)), text[m.start():end]))
    return out


def kept_words(take_prompt, new_prompt, query, time):
    """Clauses of the take prompt about an object (its sentences that name a word of `query`, two of them for a query
    of three words or more, so an object worn or held by another is not taken for it; in each, the clauses from the one
    that names it on, since what comes before, a camera move or a place, is not about it, up to one that begins
    another item with "and" without naming it: "and carries a raincoat", "and a jet crosses the sky"; a trait said
    before the name is missed) in the take-wide text or in the shots overlapping `time` [t0, t1], that `new_prompt`
    still holds word for word: the old look's words that the re-rendered region still reads. Empty when the prompts
    are the same."""
    if not take_prompt or not new_prompt or take_prompt.strip() == new_prompt.strip():
        return []
    words, new = _words(query), " ".join(new_prompt.lower().split())
    need = 2 if len(words) >= 3 else 1
    segs = _segments(take_prompt)
    starts = [s for s, _ in segs if s is not None] + [float("inf")]
    kept = []
    for start, text in segs:
        if start is not None:
            end = starts[starts.index(start) + 1]
            if end <= time[0] or start >= time[1]:
                continue
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if sum(bool(re.search(rf"\b{w}", sentence.lower())) for w in words) < need:
                continue
            named = False
            for clause in re.split(r"[,;:]", sentence):
                names = any(re.search(rf"\b{w}", clause.lower()) for w in words)
                if named and not names and clause.strip().lower().startswith("and "):
                    break
                named = named or names
                clause = " ".join(clause.split()).strip(" .")
                if named and len(clause.split()) >= 3 and clause.lower() in new and clause not in kept:
                    kept.append(clause)
    return kept


def drawn(frame, box, path):
    """`frame` with `box` drawn on it in green, saved to `path`."""
    from PIL import Image
    from freedirector.codecs import viz
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(viz.boxes_frame(frame, [box], width=4)).save(path)
    return path
