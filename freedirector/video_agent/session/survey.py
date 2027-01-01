# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Shot observations on the same 24 fps clock as open_span. No semantic guesses."""
from bisect import bisect_left, bisect_right
import json
import math

from freedirector.harness import ToolError


def motion_box(diff):
    """Coarse, localized change only. A pan or a flash is poor evidence for a subject."""
    import numpy as np

    y, x = np.where(diff > max(12., 2.5 * float(np.median(diff))))
    if len(x) < 3:
        return None
    h, w = diff.shape
    left, top, right, bottom = int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)
    if (bottom-top)*(right-left) > .65*w*h:
        return None
    return [round(v, 3) for v in (left/w, top/h, right/w, bottom/h)]


def grid_frame(t):
    """First grid sample showing this PTS, matching clip.pick's tolerance."""
    return max(0, math.ceil((t-1e-6)*24))


def candidates(times, levels, layouts):
    """Use persistent layout changes as evidence on dim footage. Group a burst into one cue."""
    import numpy as np
    import torch
    from freedirector.codecs import shots

    delta = torch.tensor(levels)
    salience = shots.salience(delta)
    grey = np.stack(layouts)
    # Common black margins can dominate cosine similarity across a real cut.
    # Ignore only edges that stay dark for the whole clip. Keep the original
    # grid for motion boxes, brightness changes and timestamps.
    rows, cols = np.nonzero(grey.max(axis=0) > shots.FLAT)
    if len(rows) > 1:
        grey = grey[:, rows.min():rows.max()+1, cols.min():cols.max()+1]
    grey = torch.from_numpy(grey).flatten(1)
    spread = grey.std(1, keepdim=True)
    z = (grey-grey.mean(1, keepdim=True))/spread.clamp_min(1e-3)
    flat = spread[:, 0] < shots.FLAT
    picks = []
    for i in range(1, len(times)):
        if salience[i] < shots.MISSED or delta[i] < shots.MISSED * shots.FLAT:
            continue
        # Compare sustained views across the jump. A single bright flash can score twice.
        if i >= 2 and i+1 < len(times) and not flat[i-2] and not flat[i+1]:
            across = 1 - float((z[i-2] * z[i+1]).mean())
            if across < shots.LAYOUT:
                continue
        if flat[i] or flat[i-1]:
            if delta[i] < shots.MISSED_LEVELS:
                continue
        elif shots.layout_change(z, flat, i) < shots.LAYOUT:
            continue
        if picks and grid_frame(times[i]) - grid_frame(times[picks[-1]]) < shots.MIN_SHOT:
            if delta[i] > delta[picks[-1]]:
                picks[-1] = i
        else:
            picks.append(i)
    return [grid_frame(times[i]) for i in picks]


def timeline(times, levels, boxes, cuts):
    """Keep the native indices corresponding to the working 24 fps clock."""
    total = 1 + math.floor(times[-1] * 24 + 1e-6)
    bounds = [0, *(c for c in sorted(set(cuts)) if 0 < c < total), total]
    shots = []
    clock = [grid_frame(t) for t in times]

    def native(frame):
        return max(0, bisect_right(times, frame / 24 + 1e-6)-1)

    for i, (first, end) in enumerate(zip(bounds, bounds[1:]), 1):
        # Never count the transition into this shot as its strongest motion.
        lo, hi = bisect_left(clock, first + 1), bisect_left(clock, end)
        peak = max(range(lo, hi), default=None, key=levels.__getitem__)
        row = dict(shot=i, first=first, end=end)
        keys = {first, (first + end - 1)//2, end - 1}
        if peak is not None and levels[peak] >= 1:
            row.update(peak=clock[peak], change=round(levels[peak], 1))
            if boxes[peak]:
                row["motion_box"] = boxes[peak]
            keys.add(clock[peak])
        row["keys"] = sorted(keys)
        row["native"] = [native(f) for f in row["keys"]]
        shots.append(row)
    return shots


def summary(shots):
    """Bound initial context on long files. The full table stays in source.json."""
    if not shots:
        return ""
    if len(shots) > 32:
        return (f"\n{len(shots)} candidate shots, numbered from 1 between successive candidate_cuts. "
                "Use the shot_survey recipe for any shot IDs.")
    rows = [[s["shot"], s["first"], s["end"], s.get("peak"), s.get("motion_box")] for s in shots]
    return ("\nCandidate [shot,first,end,peak motion frame,local change box] at 24 fps. "
            "Flashes can be cuts. Change boxes are observations only, never subject masks. "
            + json.dumps(rows, separators=(",", ":")))


def get(shots, number):
    if type(number) is not int or not 1 <= number <= len(shots):
        if not shots:
            raise ToolError("No shot map for this source. Give explicit frames or use a source with a saved plan.")
        raise ToolError(f"Use a shot number in 1..{len(shots)}")
    return shots[number - 1]


def sample(shots, ids):
    """Return observations and one ordered batch on the source's 24 fps clock."""
    if not isinstance(ids, list) or not ids or not all(type(i) is int for i in ids):
        raise ValueError("Give shots as a list of candidate shot numbers")
    selected = [get(shots, i) for i in dict.fromkeys(ids)]
    rows = [{k: v for k, v in row.items() if k != "native"} for row in selected]
    picks = list(dict.fromkeys(key for row in selected for key in row["keys"]))
    return rows, picks, [index / 24 for index in picks]
