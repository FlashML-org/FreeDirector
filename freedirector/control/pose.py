"""Depth-guided rotation of a tracked subject under a fixed camera.

Depth gives relative positions on *visible* surfaces. Only the source of a
projected sample may be used as a hard anchor; disocclusions are reported.
Coordinates are image right, image down, and away from the viewer.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from freedirector.codecs.viz import latent_frames
from freedirector.inference.sampler import Canvas

from .pose_depth import depths, estimate


@dataclass
class PoseGuide:
    frames: np.ndarray
    grid: np.ndarray
    confidence: np.ndarray
    editable: np.ndarray
    holes: np.ndarray
    report: dict


def save_guide(guide, path):
    """Store only arrays needed by the native worker, without pickles or embedded paths."""
    with open(path, "wb") as f:
        np.savez(f, frames=guide.frames, grid=guide.grid, confidence=guide.confidence, editable=guide.editable)


def _rotation(yaw, pitch):
    a, b = map(math.radians, (yaw, pitch))
    c, s = math.cos(a), math.sin(a)
    u, v = math.cos(b), math.sin(b)
    return np.float32([[1, 0, 0], [0, u, -v], [0, v, u]]) @ np.float32([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _transform(x, y, z, rotation, focal, center):
    """Rotate points around a 3D pivot."""
    px, py, pz = center
    xyz = np.stack((x * z / focal - px, y * z / focal - py, z - pz), -1) @ rotation.T
    zz = xyz[..., 2] + pz
    if zz.min() <= 0:
        raise ValueError("Requested pose crosses the camera plane; reduce the angle or change the pivot")
    return (xyz[..., 0] + px) * focal / zz, (xyz[..., 1] + py) * focal / zz, zz


def _pivot(z, x, y, focal, pivot, fg):
    h, w = z.shape
    if pivot is None:
        return np.median(x[fg] * z[fg]) / focal, np.median(y[fg] * z[fg]) / focal, np.median(z[fg])
    j, i = round(pivot[0] * (w - 1)), round(pivot[1] * (h - 1))
    if not fg[i, j]:
        raise ValueError("The pivot falls outside the selected subject. Omit it to follow the mask.")
    return x[i, j] * z[i, j] / focal, y[i, j] * z[i, j] / focal, z[i, j]


def _raster(x, y, z, src_x, src_y, fg):
    """Forward splat the subject over a stationary background with a z-buffer."""
    h, w = src_x.shape
    x, y = np.where(fg, x, src_x), np.where(fg, y, src_y)
    visible = (x > -1) & (x < w) & (y > -1) & (y < h)
    if not (fg & visible).any():
        raise ValueError("The requested pose moves the subject or scene out of view")
    x, y, z = x[visible], y[visible], z[visible]
    sx, sy = src_x[visible], src_y[visible]
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    dx, dy = x - ix, y - iy

    def taps():
        for ox, wx in ((0, 1 - dx), (1, dx)):
            for oy, wy in ((0, 1 - dy), (1, dy)):
                u, v, weight = ix + ox, iy + oy, wx * wy
                take = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (weight > 0.001)
                yield v[take] * w + u[take], take, weight[take]

    closest = np.full(h * w, np.inf, np.float32)
    for indices, take, _ in taps():
        np.minimum.at(closest, indices, z[take])
    accum = np.zeros((3, h * w), dtype=np.float32)
    for indices, take, weight in taps():
        weight *= z[take] <= closest[indices] * 1.02
        for channel, values in zip(accum, (weight, weight * sx[take], weight * sy[take])):
            channel += np.bincount(indices, weights=values, minlength=h * w)
    total, mx, my = accum.reshape(3, h, w)
    uv = np.stack((mx, my), -1) / np.maximum(total[..., None], 0.001)
    return uv, total


def _frame(rgb, d, x, y, focal, rotation, pivot, fg):
    h, w = d.shape
    z = 1.0 / (0.08 + 0.92 * d)
    center = _pivot(z, x, y, focal, pivot, fg)
    xx, yy, zz = _transform(x, y, z, rotation, focal, center)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    zz = np.where(fg, zz, z)
    uv, weight = _raster(xx + cx, yy + cy, zz, x + cx, y + cy, fg)
    missing = (weight < 0.045).astype(np.uint8)
    if missing.all():
        raise ValueError("No visible surface in requested pose")
    distance = cv2.distanceTransform(missing, cv2.DIST_L2, 5)
    # A provisional fill for viewing and VAE context only. Unknown cells are never held to this guess.
    projected = cv2.remap(rgb, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if missing.any():
        projected = cv2.inpaint(projected, missing, 3, cv2.INPAINT_TELEA)
    size = w // 16, h // 16
    reliability = np.clip(weight * 3, 0, 1)
    reliability[missing > 0] = 0.0
    confidence = cv2.resize(reliability, size, interpolation=cv2.INTER_AREA)
    valid = 1.0 - missing.astype(np.float32)
    coverage = cv2.resize(valid, size, interpolation=cv2.INTER_AREA)
    coords = cv2.resize(uv * valid[..., None], size, interpolation=cv2.INTER_AREA) / np.maximum(
        coverage[..., None], 0.01
    )
    # Cells without correspondence keep their own source noise.
    grid = (coords + 0.5) * np.float32([2 / w, 2 / h]) - 1
    blank = (coverage < 0.05) | (np.abs(grid) > 1).any(axis=-1)
    iy, ix = np.nonzero(blank)
    grid[iy, ix] = np.stack(((ix + 0.5) * 32 / w - 1, (iy + 0.5) * 32 / h - 1), axis=-1)
    moved = cv2.remap(fg.astype(np.uint8), uv, None, cv2.INTER_NEAREST) > 0
    area = fg | (moved & (valid > 0))
    cells = cv2.resize(area.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    editable = cv2.dilate(cells, np.ones((3, 3), np.uint8)) > 0
    return projected, grid, confidence, editable, distance


def project(frames, depth, *, subject, yaw=0.0, pitch=0.0, fov=56.0, pivot=None):
    """Rotate a subject in RGB frames [N,H,W,3] and build a guide for H3.

    Pass relative inverse depth per shot, frame or H3 group and a mask per frame.
    Angles are in degrees. A normalized pivot (x, y) overrides the tracked center.
    """
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB video [N,H,W,3]")
    n, h, w, _ = frames.shape
    if min(h, w) < 16 or h % 16 or w % 16:
        raise ValueError("Pose needs a native H3 canvas with spatial multiples of 16")
    if not (0 < fov < 180 and abs(yaw) < 90 and abs(pitch) < 90):
        raise ValueError("Need 0 < fov < 180 and absolute angles below 90 degrees")
    if pivot is not None and (len(pivot) != 2 or not all(0 <= p <= 1 for p in pivot)):
        raise ValueError("Expected a normalized [x,y] pivot")
    masks = np.asarray(subject)
    if masks.shape != (n, h, w) or masks.dtype not in (np.bool_, np.uint8):
        raise ValueError("Expected a bool/uint8 subject mask [N,H,W]")
    masks = masks.astype(bool, copy=False)
    area = masks.reshape(n, -1).sum(1)
    if np.any((area == 0) | (area == h * w)):
        raise ValueError("Need a visible, isolated subject in every frame")

    groups = latent_frames(n, Canvas(w, h, n).latent_frames)
    # Use the same representative frame for depth inference, interpolation and noise transport.
    samples = [round(sum(group) / len(group)) for group in groups]
    if depth is None:
        depth = estimate(frames, samples)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x -= (w - 1) / 2
    y -= (h - 1) / 2
    focal = w / (2 * math.tan(math.radians(fov / 2)))
    rotation = _rotation(yaw, pitch)
    projected = np.empty((n, h, w, 3), np.uint8)
    holes = np.empty((n, h, w), np.uint8)
    maps = depths(frames, depth, samples)
    grids, anchors, regions, fractions = [], [], [], []
    max_gap = 0.0
    for group, sample in zip(groups, samples):
        confs, edits = [], []
        for i in group:
            projected[i], grid, confidence, editable, dist = _frame(
                frames[i], next(maps), x, y, focal, rotation, pivot, masks[i]
            )
            if i == sample:
                grids.append(grid)
            confs.append(confidence)
            edits.append(editable)
            holes[i] = dist > 2
            fractions.append(float(holes[i].mean()))
            max_gap = max(max_gap, float(dist.max()))
        # All the frames encoded together must agree that a surface is reliable.
        q = np.minimum.reduce(confs)
        neighbor = cv2.erode(q, np.ones((3, 3), np.uint8))
        alpha = np.clip((q - 0.55) / 0.43, 0.0, 1.0) * (0.35 + 0.65 * neighbor)
        anchors.append(np.where((q > 0.99) & (neighbor > 0.94), 1.0, alpha))
        regions.append(np.logical_or.reduce(edits))

    warnings = [
        "Relative depth gives approximate angles. Inspect identity and occlusion boundaries throughout the shot."
    ]
    if max(fractions) > 0:
        warnings.append("New surfaces lack source evidence. Inspect the highlighted gaps before rendering.")
    report = {
        "mean_missing": float(np.mean(fractions)),
        "max_missing": max(fractions),
        "max_gap_px": max_gap,
        "warnings": warnings,
    }
    return PoseGuide(projected, np.stack(grids), np.stack(anchors), np.stack(regions), holes, report)
