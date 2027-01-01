# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Compare local motion with a nearby control on common, round-trip checked probes."""
import numpy as np

from freedirector.film import _decoded


class SparseProbes(ValueError):
    """The optical flow cannot validate this pair at the requested probe density."""


class IncompleteMotion(ValueError):
    """A strict check still fails, but the film review can retain all measured pairs."""

    def __init__(self, gaps, pairs):
        self.gaps, self.pairs = gaps, pairs
        super().__init__(f"{next(iter(gaps.values()))} ({len(gaps)} unmeasured frame pairs)")


def _flow(cv2, before, after, points):
    opts = dict(winSize=(23, 23), maxLevel=2, minEigThreshold=1.5e-5,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .001))
    end, forward, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **opts)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(after, before, end, None, **opts)
    valid = (forward[:, 0] > 0) & (reverse[:, 0] > 0) & (np.linalg.norm(back - points, axis=1) < 1)
    h, w = before.shape
    valid &= ((end >= 0) & (end < (w, h))).all(1)
    return end - points, valid


def _pair(cv2, before, after, center, regions, step, min_probes, threshold, frame):
    cx, cy = center
    h, w = before[0].shape
    x = np.arange(round(cx) % step, w, step)
    y = np.arange(round(cy) % step, h, step)
    texture = cv2.cornerMinEigenVal(before[0], 13)[np.ix_(y, x)] > 1e-5
    x, y = np.meshgrid(x, y)
    ellipses = []
    for dx, dy, rx, ry in regions:
        area = ((x - cx - dx) / rx) ** 2 + ((y - cy - dy) / ry) ** 2 < 1
        ellipses.append(area & texture)
    selected = np.logical_or.reduce(ellipses)
    if not selected.any():
        raise SparseProbes(f"no textured probes at job frame {frame}")
    points = np.stack([x[selected], y[selected]], -1).astype(np.float32)
    flows, good = zip(*(_flow(cv2, a, b, points) for a, b in zip(before, after, strict=True)))
    common = np.logical_and.reduce(good)
    velocities, counts = [], []
    for index, area in enumerate(ellipses):
        valid = area[selected] & common
        count = int(valid.sum())
        if count < min_probes:
            raise SparseProbes(f"only {count} valid probes in region {index} at job frame {frame}")
        counts.append(count)
        velocities.append(np.array([np.median(v[valid], axis=0) for v in flows]))

    control, *targets = velocities
    stats = []
    for target in targets:
        relative = target - control
        opposed = [bool(x @ y < 0 and min(np.linalg.norm(x), np.linalg.norm(y)) >= threshold)
                   for x, y in zip(target, control, strict=True)]
        stats.append(dict(residual=float(np.linalg.norm(relative[2] - relative[1])),
                          opposed=opposed, new_opposed=opposed[2] and not any(opposed[:2])))
    return dict(end_frame=frame + 1, valid=counts, velocities=[v.tolist() for v in velocities], targets=stats)


def relative_motion(paths, canvas, first, anchors, reference, targets, *, crop, step, min_probes, threshold):
    """One anchor at the beginning of each pair. Exhaust all three streams to verify their full grids."""
    try:
        import cv2
    except ImportError as error:
        raise ValueError("install the layers extra for motion checks") from error
    w, h, n = canvas
    left, top, right, bottom = crop or (0, 0, w, h)
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("expected crop inside the job canvas")
    if first + len(anchors) >= n:
        raise ValueError("need a following frame for every anchor")
    if any(not (left <= x < right and top <= y < bottom) for x, y in anchors):
        raise ValueError("anchor outside crop")
    regions = [reference, *targets]
    if not np.isfinite(regions).all() or any(min(rx, ry) <= 0 for _, _, rx, ry in regions):
        raise ValueError("expected finite regions with positive radii")
    pairs = []
    gaps = {}
    previous = None
    streams = [_decoded(path, canvas) for path in paths]
    for i, frames in enumerate(zip(*streams, strict=True)):
        if not first <= i <= first + len(anchors):
            continue
        images = [cv2.cvtColor(f.to_ndarray(format="bgr24")[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
                  for f in frames]
        if previous is not None:
            x, y = anchors[i - first - 1]
            try:
                pairs.append(_pair(cv2, previous, images, (x - left, y - top), regions, step, min_probes, threshold, i - 1))
            except SparseProbes as error:
                gaps[i] = str(error)
        previous = images

    if gaps:
        raise IncompleteMotion(gaps, pairs)
    summary = []
    for index in range(len(targets)):
        residuals = [p["targets"][index]["residual"] for p in pairs]
        summary.append(dict(p90=float(np.percentile(residuals, 90)), maximum=max(residuals),
                            max_end_frame=pairs[int(np.argmax(residuals))]["end_frame"],
                            new_reversals=[p["end_frame"] for p in pairs if p["targets"][index]["new_opposed"]]))
    return dict(summary=summary, min_valid=np.min([p["valid"] for p in pairs], axis=0).tolist(), pairs=pairs)
