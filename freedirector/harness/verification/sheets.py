# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Contact sheets for frame inspection. Preserve time order and pair each reference with its edit."""
import math
from pathlib import Path

from freedirector.harness import client
from freedirector.harness.registry import ToolError


MAX_SIDE = 1600
GAP = 4
LABEL = 20


def detections(frames, picked, samples, path):
    """One overview plus legible crops for a crowded sample, indexed by that sample's score order."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps
    from freedirector.codecs import viz

    height, width = frames[picked[0]].shape[:2]
    scale = min(320/width, 320/height)
    size = max(1, round(scale*width)), max(1, round(scale*height))
    indices = np.linspace(0, len(samples)-1, min(6, len(samples))).round().astype(int)
    tiles = []
    for i in indices:
        sample = samples[i]
        marked = viz.boxes_frame(frames[picked[i]], [b[:4] for b in sample["boxes"]])
        tiles.append(viz.panel(marked, f"{sample['t']:.2f} s: {sample['count']}", size))
    overview = Image.fromarray(viz.grid(tiles, min(3, len(tiles))))
    anchor = max(range(len(samples)), key=lambda i: samples[i]["count"])
    sample = samples[anchor]
    if sample["count"] < 2:
        with client.atomic_output(path) as tmp:
            overview.save(tmp, compress_level=1)
        return {}

    # The x summary and the top-ranked detection can switch subjects at any sample.
    # Preserve the source aspect and show local context without obscuring small details.
    image = Image.fromarray(frames[picked[anchor]])
    boxes = sample["boxes"][:4]
    side = 168
    out = Image.new("RGB", (max(overview.width, side*len(boxes)), overview.height+LABEL+side), "#151619")
    out.paste(overview, ((out.width-overview.width)//2, 0))
    draw = ImageDraw.Draw(out)
    for j, (l, t, r, b, _) in enumerate(boxes):
        cx, cy = (l+r)*width/2, (t+b)*height/2
        radius = max(2., (r-l)*width*.75, (b-t)*height*.75)
        crop = image.crop((math.floor(cx-radius), math.floor(cy-radius),
                           math.ceil(cx+radius), math.ceil(cy+radius)))
        x, y = (out.width-side*len(boxes))//2+j*side, overview.height
        draw.text((x+4, y+1), f"f{picked[anchor]}  box #{j+1}", fill="#ffe678", font=viz.font(14))
        out.paste(ImageOps.contain(crop, (side-2, side-2), Image.BICUBIC), (x, y+LABEL))
    with client.atomic_output(path) as tmp:
        out.save(tmp, compress_level=1)
    return dict(crops=dict(frame=picked[anchor], t=sample["t"], boxes_shown=len(boxes),
                           order="Numbered from 1 in this sample only. Ranks can change across frames."))


def _on_screen(video, ids, fps):
    """Yield (requested grid index, decoded index, frame) for each distinct request in order.

    Source files may run on another clock. Match the displayed frame at each 24 fps
    sample, holding the last picture for requests past the end, as on a job.
    """
    yield from _grid_samples(video, sorted(set(ids)), fps, hold_tail=True)


def _grid_samples(video, indices, fps, *, hold_tail=False):
    """Read increasing grid indices, optionally stopping at the last presentation timestamp."""
    import av

    pending = iter(indices)
    want = next(pending, None)
    if want is None:
        return
    with av.open(video) as c:
        stream = c.streams.video[0]
        first = previous = None
        for i, frame in enumerate(c.decode(stream)):
            if frame.pts is None:
                raise ToolError("Missing frame timestamp")
            if first is None:
                first = frame.pts
            t = float((frame.pts - first) * stream.time_base)
            if previous is not None and frame.pts < previous.pts:
                raise ToolError("Frame timestamps out of presentation order")
            while want / fps + 1e-6 < t:
                yield want, i-1, previous
                want = next(pending, None)
                if want is None:
                    return
            previous = frame
        if previous is None:
            raise ToolError("No video frames decoded")
        if not hold_tail:
            if want / fps <= t + 1e-6:
                yield want, i, previous
            return
        yield want, i, previous
        for want in pending:
            yield want, i, previous


def detection_frames(video, every, time, fps, count_video=False):
    """Sample the same on-screen picture as frames(). Keep RGB only where the detector or movie needs it."""
    from itertools import count, takewhile

    if time:
        lo, hi = time
        if not 0 <= lo <= hi or not math.isfinite(hi):
            raise ToolError("Use a finite increasing detection time range in seconds")
        start = math.ceil(lo * fps / every - 1e-10) * every
        stop = math.floor(hi * fps + 1e-10)
        indices = range(start, stop + 1, every) if start <= stop else [round((lo + hi) * fps / 2)]
    else:
        indices = count(0, every)
    if count_video:
        frames = [f.to_ndarray(format="rgb24") for _, _, f in _grid_samples(video, count(), fps)]
        picked = list(takewhile(lambda i: i < len(frames), indices))
        return frames, picked
    frames = {i: f.to_ndarray(format="rgb24") for i, _, f in _grid_samples(video, indices, fps)}
    return frames, list(frames)


def _crop(image, crop):
    if not crop:
        return image
    left, top, right, bottom = (round(x * size) for x, size in zip(crop, image.size * 2))
    if left >= right or top >= bottom:
        raise ToolError("Give a crop [left,top,right,bottom] covering at least one pixel")
    return image.crop((left, top, right, bottom))


def frame_files(video, times, fps, dry_run=False, crop=None):
    """Cache independent PNGs for the visual encoder in one pass over the missing frames."""
    from freedirector.harness.tools import _digest

    try:
        stat = Path(video).stat()
        key = [video, stat.st_ino, stat.st_size, stat.st_mtime_ns]
    except FileNotFoundError:
        if not dry_run:
            raise
        key = [video]
    if crop:
        if crop[0] >= crop[2] or crop[1] >= crop[3]:
            raise ToolError("Give a crop [left,top,right,bottom] with positive area")
        key.append(crop)
    folder = Path(client.OUT, "frames", _digest([*key, "pts", fps], 20))
    ids = [round(t*fps) for t in times]
    paths = {i: folder / f"f{i}.png" for i in ids}
    missing = {i for i, path in paths.items() if not dry_run and not path.is_file()}
    for i, _, frame in _on_screen(video, missing, fps):
        with client.atomic_output(paths[i]) as tmp:
            _crop(frame.to_image(), crop).save(tmp, compress_level=1)
    return [str(paths[i]) for i in ids]


def _samples(path, times, crop, fps):
    """Decode each requested frame at most once, including repeated or clamped times."""
    ids = [round(t * fps) for t in times]
    native, found = {}, {}
    for i, index, frame in _on_screen(path, ids, fps):
        native[i] = index
        if index in found:
            continue
        found[index] = _crop(frame.to_image(), crop)
    picks = [native[i] for i in ids]
    return picks, [found[p] for p in picks]


def _grid(count, rows, width, height, compact):
    """Maximize the resolution of each tile after fitting the entire sheet to the viewer."""
    def fit(cols):
        bands = math.ceil(count / cols)
        lines = bands * rows
        w = (MAX_SIDE - (cols-1)*GAP) // cols
        h = (MAX_SIDE - (lines-1)*GAP) // lines - LABEL
        return min(1., w/width, h/height), -bands*cols, cols

    scale, _, cols = max(fit(i) for i in range(1, count+1))
    if compact:
        # A long ribbon wastes the viewer's height, but filling the entire square inflates
        # every later request in a full-history session. Keep at least the strip's detail.
        strip = min(MAX_SIDE / (count*(width+GAP)-GAP), MAX_SIDE / (rows*(height+GAP)-GAP))
        budget = (MAX_SIDE / 2) / math.sqrt(width*height*count*rows)
        scale = min(scale, max(strip, budget))
    return cols, max(1, round(width*scale)), max(1, round(height*scale))


def render(paths, times, crop, scale, layout, fps, sheet, tracked_pixels=None, *, row_labels=None):
    import av
    from PIL import Image, ImageDraw

    if not times:
        with av.open(paths[-1]) as c:
            stream = c.streams.video[0]
            pts = [p.pts for p in c.demux(stream) if p.size and p.pts is not None and not p.is_discard]
            if not pts:
                raise ToolError("No timestamped video packets for the sheet")
            last = float((max(pts) - min(pts)) * stream.time_base)
        times = [round(k * last / 5, 2) for k in range(6)]
    rows = [_samples(path, times, None if tracked_pixels else crop, fps) for path in paths]
    names = ["ref", "video"] if len(rows) > 1 else ["video"]
    labels = list(row_labels) if row_labels is not None and len(row_labels) == len(rows) else names
    result = dict(sheet=sheet, times=times, rows=names, frames={n: r[0] for n, r in zip(names, rows)})
    if row_labels is not None and len(row_labels) == len(rows):
        result["row_labels"] = labels
    if tracked_pixels:
        from freedirector.harness.composition import displacement
        from freedirector.harness.timing import stage
        with stage("feature_shift"):
            result["displacement"] = displacement.measure(rows, tracked_pixels, [round(t*fps) for t in times])
        if crop:
            rows = [(ids, [_crop(img, crop) for img in images]) for ids, images in rows]
    scale = scale or (1. if crop else .5)
    w, h = (max(1, round(v * scale)) for v in rows[0][1][0].size)
    cols, label = len(times), 0
    if layout != "strip":
        cols, w, h = _grid(len(times), len(rows), w, h, layout == "compact")
        label = LABEL
        result.update(layout=layout, columns=cols)
    lines = math.ceil(len(times)/cols) * len(rows)
    out = Image.new("RGB", (cols*(w+GAP)-GAP, lines*(h+label+GAP)-GAP), "#151619" if label else "white")
    pen = ImageDraw.Draw(out)
    for r, (indices, images) in enumerate(rows):
        for i, image in enumerate(images):
            x = i % cols * (w+GAP)
            y = (i//cols * len(rows) + r) * (h+label+GAP)
            if label:
                text = f"{labels[r]}  {indices[i]}" if w >= 80 else str(indices[i])
                pen.text((x+2, y+2), text, fill="white")
            fit = min(w/image.width, h/image.height)
            tw, th = (max(1, round(size*fit)) for size in image.size)
            out.paste(image.resize((tw, th), Image.LANCZOS), (x+(w-tw)//2, y+label+(h-th)//2))
    with client.atomic_output(sheet) as tmp:
        out.save(tmp, **({"compress_level": 1} if label else {}))
    return result


def layout(source, ops, region):
    """Preview geometric colour guides on the same grid and clock used by a branch."""
    import numpy as np
    from freedirector.codecs import viz
    from freedirector.harness import tools

    # Keep this optional preview local and cheap. Never infer a detector mask
    # or open a stored trajectory to draw it.
    video = client.video(source)
    if (not ops or not all(op["type"] == "renoise" and op.get("fill_rgb") for op in ops)
            or not tools._uses(region, "shape") or not Path(video).is_file()
            or any(tools._uses([region, ops], key) for key in
                   ("detector", "kmeans", "attention", "file", "latent_file", "blur_mask"))):
        return None
    masks, traj, canvas = tools._masks(source)

    def cells(spec):
        return masks.lat_mask(spec, source, traj, canvas).numpy() > .5

    active = cells(region)
    if region.get("protect"):
        active &= ~cells(region["protect"])
    labels = active.astype(np.int32)
    names, palette = ["redraw"], ["#fea5cc"]
    for i, op in enumerate(ops, 1):
        labels[active & cells(op["mask"])] = i + 1
        names.append(f"guide {i}")
        palette.append("#" + bytes(round(255*v) for v in op["fill_rgb"]).hex())
    return support(video, viz.latent_frames(canvas.frames, len(active)), labels, names, palette=palette)


def branch_regions(source, edits, masks, stop):
    """Preview the feathered, guarded edit masks. State operations and steering have their own scope."""
    import numpy as np
    from freedirector.codecs import viz
    from freedirector.harness import tools

    groups = viz.latent_frames(tools._canvas(source)[2], len(masks[0]))
    labels = np.zeros(masks[0].shape, dtype=np.int32)
    shared = np.zeros_like(masks[0])
    names = []
    for edit, active in zip(edits, masks, strict=True):
        names.append(edit["name"])
        shared |= active & (labels > 0)
        labels[active] = len(names)

    def limits(mask):
        ids = np.flatnonzero(mask.any((1, 2)))
        return [groups[ids[0]][0], groups[ids[-1]][-1]+1] if len(ids) else None

    regions = []
    for edit, mask in zip(edits, masks, strict=True):
        # A short edit can cover almost the whole image while using few cells over the full clip.
        shares = mask.mean(axis=(1, 2))
        regions.append(dict(name=edit["name"], start=edit["start"], cells=int(mask.sum()),
                            span=limits(mask), peak_frame_share=round(float(shares.max()), 4),
                            state_ops=[op["type"] for op in edit.get("state_ops") or ()],
                            pending=stop is not None and stop <= edit["start"]))
    result = dict(render_regions=regions)
    if shared.any():
        result["shared_cells"] = dict(cells=int(shared.sum()), span=limits(shared),
                                      names=[name for name, m in zip(names, masks) if (m & shared).any()],
                                      note="Check shared cells including feather. Separate interfering edits "
                                           "or adjust the regions before running.")
        label = "overlap"
        while label in names:
            label = "_" + label
        names.append(label)
        labels[shared] = len(names)
    try:
        video = client.video(source)
        if labels.any() and Path(video).is_file():
            result["write_preview"] = support(video, groups, labels, names)
            result["write_preview"]["scope"] = ("Render masks including feather and pending entries. "
                                                "Check state operation and steering masks separately.")
    except (ToolError, ValueError, OSError) as error:
        result["preview_warning"] = str(error)  # The measured regions still apply without a sheet.
    return result


def support(video, groups, labels, names, limit=8, *, palette=None):
    """Mark the final grid of disjoint writes on decoded source frames before any render."""
    import numpy as np
    from PIL import Image, ImageDraw
    from freedirector.codecs import viz
    from freedirector.film.plate import digest
    from freedirector.harness import tools

    # Include short events even when another region lasts the whole shot.
    active = [np.flatnonzero((labels == k).any((1, 2))) for k in range(1, len(names)+1)]
    samples = []
    for position in (0, -1, None):
        for ids in active:
            if len(ids):
                t = int(ids[len(ids)//2 if position is None else position])
                if t not in samples:
                    samples.append(t)
    if not samples:
        raise ToolError("No occupied groups to preview")
    samples = sorted(samples[:limit])
    frames = [groups[t][len(groups[t])//2] for t in samples]
    palette = palette or ("#ff5ac3", "#36efff", "#ffc248", "#74ff6c", "#9895ff", "#ff735a")
    key = {name: palette[i % len(palette)] for i, name in enumerate(names)}
    shown = set(np.unique(labels[samples]))
    fingerprint = tools._digest([digest(video), frames, labels.shape, tools._pixels(labels[samples], 32),
                                 names, palette, MAX_SIDE, LABEL, GAP], 24)
    sheet = Path(client.OUT, "guides", f"plan_{fingerprint}.png")
    summary = dict(sheet=str(sheet), frames=frames, parts=[dict(name=name, color=key[name], number=i)
                   for i, name in enumerate(names, 1) if i in shown],
                   omitted=[name for i, name in enumerate(names, 1) if i not in shown])
    if sheet.is_file() and not sheet.is_symlink():
        try:
            with Image.open(sheet, formats=["PNG"]) as cached:
                cached.verify()
            return summary
        except (OSError, SyntaxError, ValueError):
            pass  # Regenerate a truncated or corrupt sheet.
    picks, images = _samples(video, [f/24 for f in frames], None, 24)
    if picks != frames:
        raise ToolError("Source video ends before the planned groups")
    width, height = images[0].size
    scale = min(1., 480 / max(width, height))
    cols, w, h = _grid(len(images), 1, width*scale, height*scale, True)
    out = Image.new("RGB", (cols*(w+GAP)-GAP, math.ceil(len(images)/cols)*(h+LABEL+GAP)-GAP), "#151619")
    pen = ImageDraw.Draw(out)
    for i, (t, frame, image) in enumerate(zip(samples, frames, images)):
        x, y = i % cols * (w+GAP), i // cols * (h+LABEL+GAP)
        tile = np.asarray(image.resize((w, h), Image.LANCZOS))
        pen.text((x+2, y+2), f"frame {frame}", fill="white")
        pos = x+82
        for k in np.unique(labels[t]):
            if k == 0:
                continue
            name = names[k-1]
            colour = key[name]
            rgb = bytes.fromhex(colour[1:])
            tile = viz.mask_frame(tile, labels[t] == k, tuple(rgb), alpha=.25)
            pen.text((pos, y+2), f"#{k}", fill=colour)
            pos += 32
        out.paste(Image.fromarray(tile), (x, y+LABEL))
    with client.atomic_output(sheet) as tmp:
        out.save(tmp, compress_level=1)
    return summary
