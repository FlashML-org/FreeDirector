# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The takes of a session's edits in words, and what one sees of them.

Each edit_subject call leaves a take (take1, take2, ..): the request, the settings that made it, what it was made on, its finished
video, its delivery and what was seen of it, kept in takes/<name>.json. A later call edits an accepted one (on), frames, ask and
detect open one by its name, and finish delivers one. A take's sheet sets it below the source, close up and whole."""
import json
import re
from pathlib import Path

from freedirector.harness import ToolError

NAME = re.compile(r"take[1-9]\d*")
COLUMNS = 4
CELL = 480           # px a sheet's column is wide at most
PIXELS = 2.5e6       # and all of a sheet: about what the providers' models read without shrinking it
MOST_OF = 0.7        # close-ups that show more of the frame than this are shown alone


class Takes:
    def __init__(self, folder):
        self.folder = Path(folder) / "takes"

    def names(self):
        return sorted((p.stem for p in self.folder.glob("take*.json") if NAME.fullmatch(p.stem)),
                      key=lambda n: int(n[4:]))

    def read(self, name):
        path = self.folder / f"{name}.json"
        if not NAME.fullmatch(str(name)) or not path.is_file():
            raise ToolError(f"No take {name!r} in this session: {', '.join(self.names()) or 'none was made yet'}.")
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise ToolError(f"Take {name!r} record is unreadable: {error}") from None
        if not isinstance(data, dict) or data.get("take") != name:
            raise ToolError(f"Take {name!r} record is invalid or belongs to another take.")
        res = data.get("result")
        str_lists = ("warnings", "restored_front", "foreground_restored")
        if (any(data.get(k) is not None and not isinstance(data[k], str) for k in ("action", "way", "source"))
                or any(data.get(k) is not None and not isinstance(data[k], dict) for k in ("result", "how", "look"))
                or any(data.get(k) is not None and (not isinstance(data[k], list) or not all(isinstance(x, str) for x in data[k]))
                       for k in str_lists)
                or (isinstance(res, dict) and (
                    any(res.get(k) is not None and not isinstance(res[k], str) for k in ("route", "way", "source"))
                    or any(res.get(k) is not None and not isinstance(res[k], dict) for k in ("look", "unresolved"))
                    or any(res.get(k) is not None and (not isinstance(res[k], list) or not all(isinstance(x, str) for x in res[k]))
                           for k in str_lists)))):
            raise ToolError(f"Take {name!r} record has malformed nested fields.")
        return data

    def write(self, take):
        self.folder.mkdir(exist_ok=True)
        (self.folder / f"{take['take']}.json").write_text(json.dumps(take, indent=1))
        return take

    def add(self, **record):
        """A new take's record, under the next name."""
        return self.write({"take": f"take{len(self.names()) + 1}", **record})

    def file(self, name):
        """The video of a take: what was delivered, else its finished frames."""
        take = self.read(name)
        return take.get("delivered") or take["video"]


def spread(n, columns=COLUMNS):
    """The frames a sheet of n frames shows where no moment is given."""
    return [round((n - 1) * (k + 0.5) / columns) for k in range(columns)]


def review_frames(n, columns=COLUMNS):
    """Delivered real frame indices for pre-finish export review: first, middle, and last two adjacent
    real frames within `columns`, deduplicated for short clips without padding."""
    if n <= 0 or columns <= 0:
        return []
    if columns == 1:
        return [0]
    if n <= columns:
        return list(range(n))
    if columns == 2:
        return [0, n - 1]
    if columns == 3:
        return [0, n - 2, n - 1]
    if columns == 4:
        return [0, (n - 1) // 2, n - 2, n - 1]
    mid_count = columns - 3
    interior = [round((n - 2) * (k + 1) / (mid_count + 1)) for k in range(mid_count)]
    return sorted(dict.fromkeys([0, *interior, n - 2, n - 1]))


def across(moments, columns=COLUMNS):
    """The first, the last and those evenly between them of the moments an edit is seen at."""
    return [moments[i] for i in dict.fromkeys(round(k * (len(moments) - 1) / (columns - 1)) for k in range(columns))] if moments else []


def review_box(extent, magnitude):
    """Exclusive pixel bounds. A few distant codec specks must not erase the close-up.

    Tighten only if the strong changes are concentrated and the smaller crop still
    explains most changes. Its area is then below MOST_OF, so sheet also shows the
    full, unfiltered comparison. Never use this focus box as a mask or a verdict.
    """
    import numpy as np
    ys, xs = np.nonzero(extent)
    left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1
    full = left, top, right, bottom
    if magnitude is None:
        return full
    strong = magnitude >= 36
    trim = np.count_nonzero(strong) // 500
    if not trim:
        return full

    def interval(counts):
        # Ignore at most 0.2% per end, then leave space for the boundary and its context.
        a = int(np.searchsorted(counts.cumsum(), trim, side="right"))
        b = len(counts) - int(np.searchsorted(counts[::-1].cumsum(), trim, side="right"))
        margin = max(4, (b-a)//10)
        return max(0, a-margin), min(len(counts), b+margin)

    x0, x1 = interval(np.count_nonzero(strong, axis=0))
    y0, y1 = interval(np.count_nonzero(strong, axis=1))
    if (2 * (x1-x0) * (y1-y0) < (right-left) * (bottom-top)
            and np.count_nonzero(extent[y0:y1, x0:x1]) >= .8 * len(xs)):
        return x0, y0, x1, y1
    return full


def marked(before, after, outlines):
    """{frame: the take in grey with the tracked outline contour in cyan and changes outside it in red} for `outlines`."""
    import numpy as np

    from freedirector.harness.verification import verify
    out = {}
    for i, outline in outlines.items():
        grey = np.repeat(after[i].mean(-1, keepdims=True), 3, -1) * 0.6 + 60
        grey[verify.outline_edge(outline)] = (0, 220, 255)
        grey[verify.changed_outside(before[i], after[i], outline)] = (255, 30, 30)
        out[i] = grey.astype(np.uint8)
    return out


def sheet(path, rows, close=(), whole=(), *, label_frames=False):
    """A picture of the same moments of several versions, one version a row: first cut to `close` ([[frame, box in px], ...]), then
    whole at `whole`'s frames, or cut only where the cut covers `whole` and is most of the frame. rows: [(name, frames)],
    the source first; a version with only some frames ({frame: picture}) shows in the cut rows alone."""
    from PIL import Image, ImageDraw

    from freedirector.harness.tools import FPS
    h, w = rows[0][1].shape[1:3]
    if (close and {i for i, _ in close} >= set(whole)
            and min((x1 - x0) * (y1 - y0) for _, (x0, y0, x1, y1) in close) > MOST_OF * w * h):
        whole = ()
    blocks = [[(name, frames, i, tuple(box)) for i, box in close] for name, frames in rows] if len(close) else []
    blocks += [[(name, frames, i, (0, 0, w, h)) for i in whole] for name, frames in rows if not isinstance(frames, dict)] \
        if len(whole) else []
    shape = [min(max((y1 - y0) / max(x1 - x0, 1) for *_, (x0, y0, x1, y1) in cells), 1.0) for cells in blocks]
    across = max(map(len, blocks))
    cell = int(min(CELL, (PIXELS / (across * sum(shape))) ** 0.5))
    lines = []
    for cells, tall in zip(blocks, shape):
        line = Image.new("RGB", (cell * len(cells), max(1, round(cell * tall))), "black")
        for k, (name, frames, i, box) in enumerate(cells):
            cut = Image.fromarray(frames[i if isinstance(frames, dict) else min(i, len(frames) - 1)]).crop(box)
            scale = min(cell / cut.width, line.height / cut.height)
            cut = cut.resize((max(1, round(cut.width * scale)), max(1, round(cut.height * scale))), Image.LANCZOS)
            line.paste(cut, (k * cell + (cell - cut.width) // 2, 0))
            said = f"{name}  f{i} {i / FPS:.2f}s" if label_frames else f"{name}  {i / FPS:.1f}s"
            pen = ImageDraw.Draw(line)
            right = min((k + 1) * cell, k * cell + 7 * len(said) + 8) if label_frames else k * cell + 7 * len(said) + 8
            pen.rectangle((k * cell, 0, right, 15), fill="black")
            pen.text((k * cell + 4, 2), said, fill="white")
        lines.append(line)
    out = Image.new("RGB", (max(line.width for line in lines), sum(line.height + 4 for line in lines)), "white")
    y = 0
    for line in lines:
        out.paste(line, (0, y))
        y += line.height + 4
    Path(path).parent.mkdir(exist_ok=True)
    out.save(path, quality=92)
    return str(path)


SAID = {
    "is_there": "as asked",
    "old_left": "old one left",
    "natural": "looks natural",
    "damage": "other things damaged",
    "added": "something new beside it",
    "still_there": "still there",
    "new_thing": "something new in its place",
    "swapped": "another object in its place",
    "empty": "place empty",
    "blurred": "looks blurred",
    "clean": "place clean",
}


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _look_scope(seen, p):
    """Describe what the local check covered versus what remains unverified (no second verifier)."""
    met = seen.get("met")
    has_target_p = any(_is_num(p.get(k)) for k in ("is_there", "old_left", "still_there", "empty", "new_thing", "swapped"))
    if seen.get("no_change"):
        target = "unchanged"
    elif met is True:
        target = "sampled_passed"
    elif met is False and has_target_p:
        target = "sampled"
    else:
        target = "unverified"

    obs = seen.get("observations") if isinstance(seen.get("observations"), dict) else {}
    has_surr_p = any(_is_num(p.get(k)) for k in ("damage", "added"))
    if met is True and has_surr_p:
        surroundings = "sampled_passed"
    elif has_surr_p or _is_num(seen.get("changed_beside")) or obs.get("complete"):
        surroundings = "measured" if obs.get("complete") else "sampled_reported"
    else:
        surroundings = "unverified"

    path = seen.get("path")
    if isinstance(path, dict) and path.get("met") is False:
        time_scope = "path_failed"
    elif isinstance(path, dict) and path.get("met") is True:
        time_scope = "path_only"
    elif obs.get("complete"):
        time_scope = "pixel_scan_only"
    else:
        time_scope = "unverified"
    return {"target": target, "surroundings": surroundings, "structure": "unverified", "time": time_scope}


def look(seen):
    """A look's answers in words: what Qwen3-VL says of the close-ups, and what was measured round the object."""
    if not isinstance(seen, dict) or not seen:
        return {}
    p = seen.get("p") if isinstance(seen.get("p"), dict) else {}
    out = {name: f"{'yes' if p[k] >= 0.5 else 'no'} ({p[k]:.2f})" for k, name in SAID.items() if k in p and _is_num(p[k])}
    if seen.get("met") is None and seen.get("why"):
        out["not_asked"] = seen["why"]
    elif seen.get("met") is not None:
        out["finds"] = "local check passed (shape/time unverified)" if seen["met"] else "a fault"
    out["scope"] = _look_scope(seen, p)
    if seen.get("no_change"):
        stats = seen.get("observations") if isinstance(seen.get("observations"), dict) else {}
        out["change"] = (
            "Identical decoded RGB across the full visible canvas."
            if stats.get("complete") and stats.get("unequal_pixels") == 0
            else "No strong change found in sampled areas. Verify visually."
        )
    if seen.get("blurred"):
        out["place"] = "a blur or a smear"
    if isinstance(seen.get("path"), dict) and seen["path"].get("met") is False:
        out["path"] = "goes its own way, not the old one's"
    if _is_num(seen.get("changed_inside")):
        out["changed_inside_subject"] = f"{seen['changed_inside']:.0%} of the pixels"
    if _is_num(seen.get("changed_beside")):
        out["changed_just_beside_it"] = f"{seen['changed_beside']:.0%} of the pixels"
    if _is_num(seen.get("mask_share")):
        mr = seen.get("mask_range")
        if isinstance(mr, list) and len(mr) >= 2 and _is_num(mr[0]) and _is_num(mr[1]):
            lo, hi = mr[0], mr[1]
        else:
            lo = hi = seen["mask_share"]
        span = f" ({lo:.2%}-{hi:.2%})" if abs(hi - lo) >= 1e-4 else ""
        from freedirector.harness.verification import observations, verify
        out["tracked_outline"] = (
            f"{seen['mask_share']:.2%} of frame{span} "
            f"(cyan contour; sample medians, mean RGB change >{verify.CHANGED}, "
            f"beside = {observations.RIM_PX}–{observations.NEAR_PX} px)"
        )
        if _is_num(seen.get("edit_share")):
            out["edited_pixels"] = f"{seen['edit_share']:.2%} of frame"
    if _is_num(p.get("damage")) and p["damage"] >= 0.5 and seen.get("changed_beside") == 0.0:
        from freedirector.harness.verification import observations
        out["outline_note"] = (
            f"Damage flagged despite low sampled change {observations.RIM_PX}–{observations.NEAR_PX} px "
            "from the outline. Check whether the cyan mask expanded onto adjacent parts"
        )
    if seen.get("met") is True and _is_num(p.get("natural")) and p["natural"] < 0.2:
        out["caution"] = (f"low naturalness ({p['natural']:.2f}): occurs on both intact and damaged edits; "
                          "inspect shape and motion before finishing")
    obs = seen.get("observations")
    if isinstance(obs, dict) and obs:
        if obs.get("complete"):
            scan = {
                "scope": "complete_visible",
                "frames": obs.get("frames"),
                "expected": obs.get("expected"),
                "unequal_pixels": obs.get("unequal_pixels"),
                "strong_pixels": obs.get("strong_pixels"),
                "strong_by_region": obs.get("strong_by_region"),
                "rgb_mae_gt": obs.get("rgb_mae_gt"),
            }
            if obs.get("first_strong") is not None:
                scan["first_strong"] = obs["first_strong"]
                scan["last_strong"] = obs["last_strong"]
            if isinstance(obs.get("peak"), dict) and obs["peak"].get("pixels"):
                scan["peak"] = obs["peak"]
            out["complete_scan"] = scan
        else:
            out["complete_scan"] = {
                "scope": "incomplete_or_unavailable",
                "status": obs.get("status", "unavailable"),
                "frames": obs.get("frames", 0),
                "expected": obs.get("expected"),
                **({"reason": obs["reason"]} if obs.get("reason") else {}),
            }
    return out
