"""Reposition a visible subject on a matching clean plate. Coordinates refer to the job canvas."""
import math
from zipfile import BadZipFile

import numpy as np

from freedirector.vision.maskspec import valid_scale


def check_path(path, first, end):
    """Share the frame and direction convention of the tracked motion recipe."""
    if not isinstance(path, list) or not path:
        raise ValueError("Supply path=[[job_frame,dx,dy], ...] in screen fractions")
    prev = first - 1
    for p in path:
        if (not isinstance(p, list) or len(p) != 3 or type(p[0]) is not int or not prev < p[0] < end
                or not all(type(v) in (int, float) and -1 <= v <= 1 for v in p[1:])):
            raise ValueError("Use increasing job frames inside the track and dx,dy in [-1,1]")
        prev = p[0]


def validate(place):
    scale = place.get("scale", 1.)
    if not valid_scale(scale):
        raise ValueError("Use a positive finite scale factor")
    if "pivot" in place and not all(0 <= v <= 1 for v in place["pivot"]):
        raise ValueError("Use finite pivot fractions in [0,1]")
    first, end = place.get("first"), place.get("end")
    if first is not None or end is not None:
        if type(first) is not int or type(end) is not int or not 0 <= first < end:
            raise ValueError("Give both first and end in increasing job frames, end exclusive")
    if "path" in place:
        check_path(place["path"], first or 0, end or math.inf)
    if not place.get("mirror") and scale == 1 and not any(x or y for _, x, y in place.get("path", ())):
        raise ValueError("Give a displacement path, a scale different from 1 or mirror=true")


def load(masks, source, shape, place):
    """A saved selection includes the exact grid and shot boundaries used by the removal."""
    n, h, w = shape
    try:
        file = np.load(masks, allow_pickle=False)
        if not isinstance(file, np.lib.npyio.NpzFile):
            raise ValueError
        with file:
            job = str(file["cutout_source"])
            spans = file["cutout_spans"]
            hole = file["hole"]
            subject, hold = file["cutout_bits"], file["hold_bits"]
    except (ValueError, OSError, KeyError, EOFError, BadZipFile) as e:
        raise ValueError("Use the full masks file from a layer_remove with cutout support") from e
    if job != source:
        raise ValueError("Use the layer_remove source job as original")
    if (hole.shape != shape or hole.dtype != bool or any(
            a.shape != (n, h, (w+7)//8) or a.dtype != np.uint8 for a in (subject, hold))):
        raise ValueError("Saved cutout must match the full original job grid")
    if spans.ndim != 2 or spans.shape[1] != 2 or spans.dtype.kind not in "iu":
        raise ValueError("Invalid shot intervals in the removal masks")
    if "first" not in place:
        if len(spans) != 1:
            raise ValueError("Choose one removal shot with place.first and place.end in job frames")
        place = dict(place, first=int(spans[0, 0]), end=int(spans[0, 1]))
    validate(place)
    first, end = place["first"], place["end"]
    if not any(0 <= lo <= first < end <= hi <= n for lo, hi in spans):
        raise ValueError("Keep placement inside a single removal shot")
    active = np.unpackbits(subject, axis=-1, count=w).view(bool)
    held = np.unpackbits(hold, axis=-1, count=w).view(bool)
    active &= hole
    return hole, active, held, place


def _area(pixels, edges, axis):
    """Integrate piecewise constant, premultiplied texels between consecutive source coordinates.

    Clamping before integration makes samples outside the crop transparent. Dividing by the
    nominal width happens after both axes so a thin line keeps its opacity during reduction.
    """
    rows = pixels.swapaxes(0, axis)
    u = np.clip(edges, 0, len(rows))
    i = np.minimum(u.astype(np.intp), len(rows) - 1)
    prefix = np.zeros((len(rows) + 1, *rows.shape[1:]), dtype=np.float64)
    np.cumsum(rows, axis=0, dtype=np.float64, out=prefix[1:])
    samples = prefix[i] + (u - i)[:, None, None] * rows[i]
    return np.diff(samples, axis=0).swapaxes(0, axis)


def _paste(frame, image, mask, hold, box, pivot, delta, scale):
    """Map crop edges about a moving pivot. Bound temporary arrays by the visible destination."""
    import cv2

    h, w = mask.shape
    x, y, width, height = box
    anchor = pivot + delta
    start = anchor + scale * ([x, y] - pivot)
    stop = anchor + scale * ([x + width, y + height] - pivot)
    clipped = bool((start < 0).any() or (stop > [w, h]).any())
    lo = np.floor(start).clip([0, 0], [w, h]).astype(int)
    hi = np.ceil(stop).clip([0, 0], [w, h]).astype(int)
    if (hi <= lo).any():
        return 0, clipped
    crop = np.s_[y:y+height, x:x+width]
    m = mask[crop]
    rgba = np.empty((*m.shape, 4), dtype=np.float32)
    rgba[..., :3] = image[crop] * m[..., None]
    rgba[..., 3] = m
    if scale < 1:
        cols = (np.arange(lo[0], hi[0]+1) - start[0]) / scale
        rows = (np.arange(lo[1], hi[1]+1) - start[1]) / scale
        warped = _area(_area(rgba, cols, 1), rows, 0) * (scale * scale)
    else:
        # Sample at destination pixel centres. Replicate edge texels within the transformed
        # rectangle and attenuate partial coverage of its outside row and column.
        ox, oy = (lo + .5 - anchor) / scale + pivot - [x, y] - .5
        inverse = np.array([[1/scale, 0., ox], [0., 1/scale, oy]])
        warped = cv2.warpAffine(rgba, inverse, tuple(hi - lo), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        for dim, n in enumerate(hi - lo):
            edges = np.arange(n + 1) + lo[dim]
            weight = np.diff(np.clip(edges, start[dim], stop[dim]))
            warped *= weight[None, :, None] if dim == 0 else weight[:, None, None]
    dst = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    a = warped[..., 3]
    # Below half a code level even maximum contrast cannot change a decoded pixel.
    active = (a >= .5 / 255) & ~hold[dst]
    result = warped[..., :3] + (1 - a[..., None]) * frame[dst]
    frame[dst][active] = np.rint(result[active]).clip(0, 255).astype(np.uint8)
    return int(active.sum()), clipped


def _centres(boxes, pivot, smooth):
    """Smooth the pivot only within uninterrupted observations. Never bridge a missing silhouette."""
    centres = boxes[:, :2] + boxes[:, 2:] * pivot
    if smooth:
        seen = boxes[:, 2] > 0
        runs = np.flatnonzero(np.diff(np.r_[False, seen, False])).reshape(-1, 2)
        for a, b in runs:
            radius = min(smooth, b-a-1)
            if radius:
                import cv2
                centres[a:b] = cv2.GaussianBlur(centres[a:b], (1, 2*radius+1), radius/2)
    return centres


def apply(base, plate, hole, subject, hold, first, end, *, path=None, pivot=(.5, .5), scale=1., smooth=0, mirror=False):
    """Replace only the old footprint and the new silhouette. Report gaps rather than painting through them."""
    import cv2

    _, h, w = hole.shape
    scale = float(scale)
    frames = base.copy()
    # Reflect the source pixels and their support together. The hole and foreground stay on the original grid.
    source = base
    if mirror:
        source, subject = base[:, :, ::-1], subject[:, :, ::-1]
    keys = np.array(path or [[first, 0, 0]], float).T
    indices = np.arange(first, end)
    delta = np.column_stack([np.interp(indices, keys[0], axis) for axis in keys[1:]]) * [w, h]
    boxes = np.array([cv2.boundingRect(m.view(np.uint8)) for m in subject[first:end]])
    centres = _centres(boxes, np.array(pivot, float), smooth)
    gaps, hidden, cropped = [], [], []
    copies = pixels = erased = 0
    for i, box, anchor, shift in zip(indices, boxes, centres, delta):
        if not box[2]:
            gaps.append(int(i))
            continue
        if not mirror and scale == 1 and not shift.any():
            continue
        area = hole[i] & ~hold[i]
        np.copyto(frames[i], plate[i], where=area[..., None])
        erased += int(area.sum())
        wrote, clipped = _paste(frames[i], source[i], subject[i], hold[i], box, anchor, shift, scale)
        if clipped:
            cropped.append(int(i))
        if not wrote:
            hidden.append(int(i))
        else:
            copies += 1
            pixels += wrote
    if not copies:
        raise ValueError("No visible placement. Check the selection, scale, path, foreground and interval.")
    report = dict(first=first, end=end, placed_frames=copies, placed_px=pixels, plate_px=erased)
    for key, missed in (("no_track", gaps), ("hidden", hidden), ("clipped", cropped)):
        if missed:
            report[key] = dict(frames=len(missed), examples=missed[:6])
    return frames, report
