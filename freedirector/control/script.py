"""The structure of an H3 film-script prompt as the text encoder sees it: shots with their time
ranges and text rows, and dialogue lines with their speaker. These are the agent's handles on
the conditioning: attention can be read or biased per shot, per line or per phrase."""
import re
from dataclasses import dataclass

import torch

SHOT = re.compile(r"\[Shot (\d+)\](?:\s*At (\d+):(\d+(?:\.\d+)?))?")
LINE = re.compile(r"<d>\[(\w+)\]\s*(.*?)</d>")
SPEAKER = re.compile(r"\((S\d+)\)")
DESCRIPTION = "integrated_multimodal_description:"


@dataclass
class Shot:
    index: int
    start: float          # seconds into the clip
    end: float
    span: tuple           # characters of the prompt
    rows: list            # text rows of the encoding


@dataclass
class Line:
    shot: int
    speaker: str
    text: str
    rows: list


def _rows(encoded, a, b):
    return [i for i, (x, y) in enumerate(encoded["offsets"].tolist()) if x < b and y > a]


def shots(encoded, duration):
    """The [Shot N] sections of the description, each until the next shot (the last one until
    the end of the description line); a shot without "At mm:ss" starts at 0."""
    text = encoded["prompt"]
    head = max(text.find(DESCRIPTION), 0)
    stop = text.find("\n", head)
    stop = len(text) if stop < 0 else stop
    marks = list(SHOT.finditer(text, head, stop))
    starts = [0.0 if m.group(2) is None else int(m.group(2)) * 60 + float(m.group(3)) for m in marks]
    out = []
    for i, m in enumerate(marks):
        b = marks[i + 1].start() if i + 1 < len(marks) else stop
        end = starts[i + 1] if i + 1 < len(marks) else duration
        out.append(Shot(int(m.group(1)), starts[i], end, (m.start(), b), _rows(encoded, m.start(), b)))
    return out


def lines(encoded, duration):
    """Every <d>[lang] ...</d> line with its shot and the last (Sn) tag before it."""
    text = encoded["prompt"]
    out = []
    for s in shots(encoded, duration):
        part = text[s.span[0]:s.span[1]]
        for m in LINE.finditer(part):
            tags = SPEAKER.findall(part[:m.start()])
            a, b = s.span[0] + m.start(), s.span[0] + m.end()
            out.append(Line(s.index, tags[-1] if tags else "?", m.group(2), _rows(encoded, a, b)))
    return out


def shot_frames(shot, cv):
    """Token-grid frame indices inside the shot (the worker's time convention)."""
    secs = torch.linspace(0, cv.frames / 24, cv.grid[0])
    return ((secs >= shot.start) & (secs < shot.end)).nonzero().squeeze(1)
