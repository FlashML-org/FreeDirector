# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Prepare film masks and reference operations on the CPU. No worker, model or media writes."""
from bisect import bisect_left, bisect_right
import math

import torch
import torch.nn.functional as F

from freedirector.codecs import viz


def _groups(frames):
    n, remainder = divmod(frames - 5, 17)
    if type(frames) is not int or n < 1 or remainder:
        raise ValueError("expected 17n+5 frames (n >= 1)")
    return viz.latent_frames(frames, 5 * n + 2)


def _aligned(target, donor, window):
    """Assign each target group a whole donor group in order, allowing holds and skips."""
    from freedirector.harness.registry import ToolError
    first, end = window
    if not 0 <= first < end <= donor[-1][-1]+1:
        raise ToolError(f"give window=[first,end] in donor job frames, end exclusive, within [0,{donor[-1][-1]+1})")
    available = {}
    for k, g in enumerate(donor):
        if first <= g[0] and g[-1] < end:
            available.setdefault(len(g), []).append(k)
    # Find the latest usable choice for every group. Independent nearest matches can go backwards
    # at a singleton or consume the only compatible group for a later change of phase.
    bound, latest = len(donor), []
    for g in reversed(target):
        candidates = available.get(len(g), [])
        index = bisect_right(candidates, bound) - 1
        if index < 0:
            raise ToolError(f"donor window [{first},{end}) lacks an ordered match for the {len(g)}-frame "
                            f"group [{g[0]},{g[-1]+1}). Choose a wider interval within one shot, "
                            "split the target or give frames explicitly.")
        bound = candidates[index]
        latest.append(bound)
    offset = target[0][0]
    scale = (end-first)/(target[-1][-1]+1-offset)
    selected = []

    def centre(k):
        return (donor[k][0]+donor[k][-1]+1)/2

    for g, last in zip(target, reversed(latest), strict=True):
        wanted = first + ((g[0]+g[-1]+1)/2-offset)*scale
        candidates = available[len(g)]
        lo = bisect_left(candidates, selected[-1]) if selected else 0
        hi = bisect_right(candidates, last)
        i = bisect_left(candidates, wanted, lo, hi, key=centre)
        closest = min(candidates[max(lo, i-1):min(hi, i+1)], key=lambda k: abs(centre(k)-wanted))
        selected.append(closest)
    return selected


def group_map(guide, groups, ids, donor, *, same_time):
    """Resolve an explicit map, a donor window or the tool's existing default."""
    from freedirector.harness.registry import ToolError
    frames = guide.get("frames")
    if "window" in guide:
        if frames is not None:
            raise ToolError("choose donor window or frames, not both")
        return _aligned([groups[t] for t in ids], donor, guide["window"])
    if frames is None:
        mapping = list(ids) if same_time and groups == donor else [t % viz.VAE_LATENTS for t in ids]
    else:
        if len(frames) != len(ids):
            lengths = [len(groups[t]) for t in ids]
            raise ToolError(f"give one frames value for each group {ids} ({len(ids)} donor frames, "
                            f"decoded lengths {lengths}). Or replace frames with window=[first,end] "
                            "in donor job frames for automatic alignment.")
        ends = [g[-1] for g in donor]
        mapping = [bisect_left(ends, f) if f >= 0 else -1 for f in frames]
    for i, (k, t) in enumerate(zip(mapping, ids, strict=True)):
        if not 0 <= k < len(donor) or len(groups[t]) != len(donor[k]):
            raise ToolError(f"wrong donor phase or missing frame at group {t}. Position {i} needs a "
                            f"{len(groups[t])}-frame group. Use a donor window for automatic alignment.")
    return mapping


def _grid(protect):
    if protect.ndim != 3 or protect.dtype != torch.bool or protect.device.type != "cpu":
        raise ValueError("protect must be a Boolean CPU tensor [frames, height, width]")
    frames, h, w = protect.shape
    if not h or not w or h % 32 or w % 32:
        raise ValueError("expected a canvas divisible by 32")
    return _groups(frames), h // 16, w // 16


def guarded_region(candidate, protect, *, pad=0, attention=None, core=None, threshold=0.05, return_veto=False):
    """Veto a 16 px cell if any decoded frame touches a protected pixel within pad pixels.
    Optionally prune by a step-averaged [L,H/32,W/32] phrase map normalized within each safe
    slice. Core cells bypass the attention test only. Inputs and the Boolean output live on CPU.
    With return_veto also return pixel exclusions across the full grid for donor sampling.
    """
    groups, h, w = _grid(protect)
    for mask in (candidate,) if core is None else (candidate, core):
        if mask.dtype != torch.bool or mask.device.type != "cpu" or mask.shape != (len(groups), h, w):
            raise ValueError("candidate and core must be Boolean CPU masks on the 16 px latent grid")
    if type(pad) is not int or pad < 0 or pad > max(protect.shape[1:]) or not 0 <= threshold <= 1:
        raise ValueError("expected a pixel pad within the canvas and a threshold in [0,1]")
    if attention is not None:
        if (attention.shape != (len(groups), h // 2, w // 2) or attention.device.type != "cpu"
                or not attention.is_floating_point() or not torch.isfinite(attention).all()):
            raise ValueError("expected finite floating point CPU attention on the 32 px token grid")
        heat = F.interpolate(attention.float()[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0]

    keep = candidate.clone()
    excluded = torch.zeros_like(keep) if return_veto else None
    for t, frames in enumerate(groups):
        if not return_veto and not keep[t].any():
            continue
        blocked = protect[frames[0]:frames[-1] + 1].any(dim=0)
        # Each window covers the entire cell plus a square border, including across cell edges.
        veto = F.max_pool2d(blocked[None].float(), 16 + 2 * pad, stride=16, padding=pad)
        if return_veto:
            excluded[t] = veto[0] > 0
        keep[t] &= veto[0] == 0
        if attention is not None and keep[t].any():
            lo, hi = torch.aminmax(heat[t][keep[t]])
            score = (heat[t] - lo) / (hi - lo).clamp_min(1e-6)
            selected = score > threshold
            if core is not None:
                selected |= core[t]
            keep[t] &= selected
    return (keep, excluded) if return_veto else keep


def sweep_mask(track, protect, *, radii, core_radii=None, pad=0, attention=None, threshold=0.05):
    """Sweep a tracked ellipse over each slice. Track entries are (x_px, y_px, slope)
    on the presented canvas or None to hold the entire slice. Radii are horizontal and vertical
    pixels. A core can survive weak attention. Visibility takes precedence over both ellipses.
    """
    groups, h, w = _grid(protect)
    if len(track) != len(protect):
        raise ValueError("need one track entry per decoded frame")
    for rx, ry in (radii,) if core_radii is None else (radii, core_radii):
        if not (0 < rx < math.inf and 0 < ry < math.inf):
            raise ValueError("expected positive finite radii")
    x = torch.arange(w) * 16.0 + 8
    y = torch.arange(h)[:, None] * 16.0 + 8
    region = torch.zeros((len(groups), h, w), dtype=torch.bool)
    core = torch.zeros_like(region)
    for t, frames in enumerate(groups):
        if any(track[i] is None for i in frames):
            continue
        for i in frames:
            cx, cy, slope = track[i]
            if not (0 <= cx < 16 * w and 0 <= cy < 16 * h and math.isfinite(slope)):
                raise ValueError(f"invalid center or slope at frame {i}")
            dx = x - cx
            dy = y - cy - slope * dx
            region[t] |= (dx / radii[0]).square() + (dy / radii[1]).square() <= 1
            if core_radii is not None:
                core[t] |= (dx / core_radii[0]).square() + (dy / core_radii[1]).square() <= 1
    return guarded_region(region, protect, pad=pad, attention=attention, core=core, threshold=threshold)


def reference_shot(donor, *, frames, first, end, src_frame=0, gain=1.0):
    """Branch arguments for an entire shot in a 24 Hz import. [first, end) are decoded frame
    indices. src_frame is the donor's first latent slice. Require exact boundaries so the
    adjacent shots stay held. The worker checks donor length against the resulting count.
    """
    from freedirector.codecs.clip import FPS

    starts = [group[0] for group in _groups(frames)] + [frames]
    if (type(first) is not int or type(end) is not int or first >= end
            or first not in starts or end not in starts):
        raise ValueError("shot must cover whole latent slices between two ordered boundaries")
    if type(src_frame) is not int or src_frame < 0 or not 0 <= gain <= 1:
        raise ValueError("expected a nonnegative donor slice and gain in [0,1]")
    dst = starts.index(first)
    shot = dict(box=[0, 0, 1, 1], time=[first / FPS, end / FPS], feather=0)
    op = dict(type="reference", donor=donor, src_frame=src_frame, dst_frame=dst,
              mask=shot.copy(), count=starts.index(end) - dst, gain=gain)
    return dict(mask=shot, state_ops=[op])


def reference_path(donor, donor_mask, src_frame, mask, path, *, gain=1.0, full_state=False):
    """Build branch state_ops from (destination slice, dx, dy) waypoints. Offsets are fractions
    of the canvas relative to the same donor slice, positive right and down. No interpolation
    between waypoints. The branch mask must also constrain when and where denoising can run.
    """
    if type(src_frame) is not int or src_frame < 0 or not 0 <= gain <= 1:
        raise ValueError("expected a nonnegative donor slice and gain in [0,1]")
    ops = []
    for dst, dx, dy in path:
        if type(dst) is not int or dst < 0 or (ops and dst <= ops[-1]["dst_frame"]):
            raise ValueError("destination slices must be nonnegative and strictly increasing")
        if not (-1 < dx < 1 and -1 < dy < 1):
            raise ValueError("offsets must leave some overlap with the canvas")
        # The sampler reads target -> donor in [-1, 1] coordinates.
        ops.append(dict(type="reference", donor=donor, donor_mask=donor_mask, src_frame=src_frame,
                        mask=mask, dst_frame=dst, gain=gain, full_state=full_state,
                        affine=[1, 0, -2 * dx, 0, 1, -2 * dy]))
    if not ops:
        raise ValueError("empty reference path")
    return ops


def placement(dx, dy, *, pivot=(0.5, 0.5), scale=1., degrees=0., aspect=None):
    """Inverse sampling matrix for a screen-space similarity transform on equal-aspect grids.

    Scale and rotate clockwise about the donor pivot, then translate. Locations and
    displacements use canvas fractions. Rotation needs width / height to remain rigid.
    """
    if not all(math.isfinite(v) for v in (dx, dy, *pivot, scale, degrees)) or scale <= 0:
        raise ValueError("expected finite placement coordinates and positive scale")
    if degrees and aspect is None:
        raise ValueError("rotation requires the canvas aspect ratio")
    if aspect is not None and not 0 < aspect < math.inf:
        raise ValueError("expected a positive finite aspect ratio")
    angle = math.radians(degrees)
    c, s = math.cos(angle) / scale, math.sin(angle) / scale
    b, d = s / (aspect or 1.), -s * (aspect or 1.)
    x, y = (2 * p - 1 for p in pivot)
    u, v = x + 2 * dx, y + 2 * dy
    result = [c, b, x - c * u - b * v, d, c, y - d * u - c * v]
    if not all(math.isfinite(k) for k in result):
        raise ValueError("invalid placement matrix")
    return result


def warp_signal(state, sigma, base, donor, region, poses, *, mix, lift, radius,
                          lift_offset=0., donor_lift=0., donor_radius=None, donor_scale=(1., 1.),
                          source_scale_x=1., donor_follow=0.):
    """Add a registered clean-signal change to the stored entry. All coordinates are in canvas pixels.

    Place the two centers independently per latent slice. A positive lift samples farther down
    away from the center. The source lift and mix ramp together. A donor has its own fixed curvature.
    """
    if base.ndim != 4 or state.shape != base.shape or region.shape != base.shape[1:] or region.dtype != torch.bool:
        raise ValueError("expected aligned base, entry and Boolean region")
    if donor.ndim != 4 or base.shape[0] != donor.shape[0]:
        raise ValueError("expected a donor with matching channels")
    if donor_radius is None:
        donor_radius = radius
    if not (0 < sigma < 1 and 0 <= mix <= 1 and all(0 < v < math.inf for v in (radius, donor_radius, source_scale_x, *donor_scale))
            and all(math.isfinite(v) for v in (lift, lift_offset, donor_lift, donor_follow))):
        raise ValueError("expected a step with signal, finite lift, positive scales and mix in [0,1]")
    if [p["dst_frame"] for p in poses] != region.flatten(1).any(1).nonzero().flatten().tolist():
        raise ValueError("supply one ordered pose for every active slice and no others")

    def sample(z, t, x, y):
        h, w = z.shape[-2:]
        grid = torch.stack((x / (8 * w) - 1, y / (8 * h) - 1), -1)
        if not torch.isfinite(grid).all():
            raise ValueError("non-finite sampling coordinates")
        return F.grid_sample(z[:, t].float()[None], grid[None], padding_mode="border", align_corners=False)[0]

    def center(xy, z):
        x, y = xy
        if not (0 <= x < 16 * z.shape[-1] and 0 <= y < 16 * z.shape[-2]):
            raise ValueError("sampling center outside canvas")
        return x, y

    out = state.float().clone()
    y, x = torch.meshgrid(*(16. * torch.arange(n) + 8 for n in base.shape[2:]), indexing="ij")
    for p in poses:
        i, j = p["dst_frame"], p["src_frame"]
        if not 0 <= j < donor.shape[1]:
            raise ValueError("donor slice out of range")
        cx, cy = center(p["center"], base)
        u, v = center(p["donor_center"], donor)
        dx = x - cx
        dy = y - cy - p.get("slope", 0.) * dx
        ramp = p.get("ramp", 1.)
        if not 0 <= ramp <= 1:
            raise ValueError("ramp must be in [0,1]")
        bend = ((dx - lift_offset) / radius).square().clamp_max(1) * lift * ramp
        raised = sample(base, i, cx + dx * source_scale_x, y + bend)
        offset = (dx / donor_radius).square().clamp_max(1) * donor_lift + dx * p.get("donor_slope", 0.)
        target = sample(donor, j, u + dx * donor_scale[0], v + dy * donor_scale[1] + offset + bend * donor_follow)
        guide = torch.lerp(raised, target, mix * ramp)
        active = region[i]
        out[:, i, active] += (1. - sigma) * (guide[:, active] - base[:, i, active].float())
    if not torch.isfinite(out).all():
        raise ValueError("non-finite warped state")
    return out
