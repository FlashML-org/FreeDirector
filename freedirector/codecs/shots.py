"""The shots of a take: where its picture cuts, found in its frames near the times its prompt lists.

H3 prompts list shots as "[Shot k] At mm:ss.sss, the camera cuts to ...", and the model cuts near, not exactly at,
those times. A cut is where a frame differs from the one before it far more than the frames around it differ from
theirs (the difference of mean colours over 32 px cells, so motion and texture count little and a new picture counts
fully): each planned cut is the most salient frame within a second of its time that changes the picture's layout (a
flash of light only brightens it). A prompt without shot times is one shot."""
import math
import re

import numpy as np
import torch
import torch.nn.functional as F

FPS = 24
SHOT = re.compile(r"\[Shot (\d+)\](?:\s*At (\d+):(\d+(?:\.\d+)?))?")
WINDOW = FPS // 2           # frames on each side a frame's difference is compared with
SEARCH = 1.0                # seconds around a planned cut
MISSED = 3.0                # a frame inside a shot standing out this much is another cut (or a flash): other_cuts,
MISSED_LEVELS = 20.0        # when it also differs this much from the one before (a cut: 45-50 levels, motion 11-16)
LAYOUT = 0.4                # a cut changes the picture's layout this much (1 - cosine of the brightness-free grey
                            # cells, two frames each side; cuts 0.5-1.2), a lightning flash brightens it (0.1-0.2)
FLAT = 2.0                  # grey cells spread less than this (levels): a flat picture, no layout to compare
MIN_SHOT = FPS // 4         # frames a shot runs at least: a frame just after a cut, straddling it, is not another


def planned(prompt):
    """The shots a prompt lists: [(k, planned start in seconds or None, its text)]."""
    marks = list(SHOT.finditer(prompt or ""))
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(prompt)
        text = prompt[m.end():end].split("overall_soundscape:")[0].strip(" ,.\n")
        start = 0.0 if i == 0 else (int(m.group(2)) * 60 + float(m.group(3)) if m.group(2) else None)
        out.append((int(m.group(1)), start, text))
    return out


def _cells(frames):
    """The frames' mean colours over 32 px cells -> [N, 3, h, w]."""
    return torch.cat([F.avg_pool2d(torch.as_tensor(np.ascontiguousarray(frames[s:s + 32])).permute(0, 3, 1, 2)
                                   .float(), 32) for s in range(0, len(frames), 32)])


def differences(frames):
    """Per frame, how far its picture is from the one before (0 for the first): the mean absolute difference of
    the frames' mean colours over 32 px cells, in RGB levels -> [N]."""
    cells = _cells(frames)
    d = (cells[1:] - cells[:-1]).abs().mean((1, 2, 3))
    return torch.cat([torch.zeros(1), d])


def layouts(frames):
    """Each frame's grey cells less their mean, over their spread -> [N, cells]: the picture's layout, its
    brightness and contrast left out (a flash of light keeps it, a cut does not); and whether each frame is flat
    (its cells spread less than FLAT levels) -> [N]."""
    grey = _cells(frames).mean(1).flatten(1)
    spread = grey.std(1, keepdim=True)
    return (grey - grey.mean(1, keepdim=True)) / spread.clamp_min(1e-3), spread[:, 0] < FLAT


def layout_change(z, flat, i, width=2):
    """How far the layout of the `width` frames from frame i is from that of the `width` before it: 1 - cosine;
    1 where a flat frame among them has none to compare."""
    lo, hi = max(0, i - width), i + width
    if bool(flat[lo:hi].any()):
        return 1.0
    return float(1 - F.cosine_similarity(z[lo:i].mean(0), z[i:hi].mean(0), dim=0))


def salience(d):
    """Each frame's difference over the median of the differences around it (WINDOW frames on each side)."""
    n = len(d)
    around = torch.stack([torch.cat([d[max(0, i - WINDOW):i], d[i + 1:i + 1 + WINDOW]]).median() for i in range(n)])
    return d / around.clamp_min(1e-3)


def stands_out(salient, d, i):
    """Whether frame i stands out from the frames around it as much as a cut does (or a flash)."""
    return salient[i] >= MISSED and d[i] >= MISSED_LEVELS


def cuts(salient, d, starts, change=lambda i: 1.0):
    """The frame each planned shot after the first cuts at (None past the take's end): the most salient frame within
    SEARCH s of its planned start (seconds), never within MIN_SHOT frames of a cut before it (on one at most: two
    planned shots on one frame). Where it keeps the picture's layout (change(i) < LAYOUT: so does a flash of light,
    and a cut between alike pictures), a frame of the window that stands out as a cut (as other_cuts do) and changes
    the layout takes its place; with none, and it does not stand out either, the planned shot falls on the cut before
    it. An earlier planned cut's frame gives way to a later frame in the window, nearer the planned start, that
    stands out as a cut: the take cut twice, its first cut the more salient. Two planned shots can still fall on one
    frame: the take cut once where the prompt plans two cuts, or cut a second early or late, so the texts after it
    can sit one shot off."""
    n, out = len(salient), []
    for t in starts[1:]:
        lo, hi = max(1, round((t - SEARCH) * FPS)), min(n, round((t + SEARCH) * FPS) + 1)
        made = [f for f in out if f is not None]
        last = max(made, default=None)
        frames = [i for i in range(lo, hi) if all(i == f or abs(i - f) >= MIN_SHOT for f in made)]
        if not frames:
            out.append(last if last is not None and lo <= last < hi else None)
            continue
        best = max(frames, key=lambda i: float(salient[i]))
        if change(best) < LAYOUT:
            cut = [i for i in frames if stands_out(salient, d, i) and change(i) >= LAYOUT]
            if cut:
                best = max(cut, key=lambda i: float(salient[i]))
            elif last is not None and not stands_out(salient, d, best):
                best = last
        if last is not None and best <= last:
            later = [i for i in frames if i > last and stands_out(salient, d, i)
                     and abs(i / FPS - t) < abs(last / FPS - t)]
            best = max(later, key=lambda i: float(salient[i])) if later else best
        out.append(best)
    return out


def shots(frames, prompt=None):
    """The take's shots: [{"shot", "start", "end" (s), "frames": [first, last], "cut_salience" (how far its first
    frame stands out from the frames around it), "other_cuts" (frames inside it that stand out as much as a cut,
    [{"t", "salience"}]: a cut the plan missed, or a flash), "planned", "text"}], from the prompt's shot list (by
    order); a shot whose first frame two planned shots fell on names them in "planned_shots"."""
    plan = planned(prompt)
    timed = len(plan) > 1 and all(p[1] is not None for p in plan)
    d = differences(frames)
    s = salience(d)
    z, flat = layouts(frames)
    at = cuts(s, d, [p[1] for p in plan], lambda i: layout_change(z, flat, i)) if timed else []
    bounds = [0] + sorted({f for f in at if f is not None}) + [len(frames)]
    out = []
    for k, (a, b) in enumerate(zip(bounds, bounds[1:])):
        p = plan[k] if k < len(plan) else (k + 1, None, "")
        other = [{"t": round(i / FPS, 3), "salience": round(float(s[i]), 1)} for i in range(a + 1, b)
                 if stands_out(s, d, i)]
        out.append({"shot": k + 1, "start": round(a / FPS, 3), "end": math.ceil(b / FPS * 1000) / 1000,
                    "frames": [a, b - 1], "cut_salience": None if a == 0 else round(float(s[a]), 1),
                    "other_cuts": other, "planned": p[1], "text": p[2]})
        fell = [plan[i + 1][0] for i, f in enumerate(at) if f == a]
        if len(fell) > 1:
            out[-1]["planned_shots"] = fell
    return out
