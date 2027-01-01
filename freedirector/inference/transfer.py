"""Transfer a donor's signal into a masked noisy state. Coordinates and times are latent."""
import math

import torch
import torch.nn.functional as F


def _indices(start, count, length):
    if start < 0 or count < 1 or start + count > length:
        raise ValueError(f"latent range [{start}, {start + count}) outside {length} frames")
    return slice(start, start + count)


def _place(values, support, grid, full):
    """Interpolate within the donor only. For a rigid noisy transfer keep individual noise samples."""
    mode = "nearest" if full else "bilinear"
    weights = support[:, None].float()
    coverage = F.grid_sample(weights, grid, mode=mode, align_corners=False)
    sampled = F.grid_sample(values.transpose(0, 1) * weights, grid, mode=mode, align_corners=False)
    return (sampled / coverage.clamp_min(1e-6)).transpose(0, 1), coverage[:, 0] >= 0.5


def move_visible(clean, subject, theta, writable):
    """Shift the parent's final signal per frame. Normalize at edges to keep background out of the donor."""
    grid = F.affine_grid(theta.to(clean), (len(subject), 1, *clean.shape[-2:]), align_corners=False)
    signal, moved = _place(clean, subject, grid, False)
    return signal, moved & writable


def reference(x, eps, sigma, mask, donor, support, src_frame, dst_frame, count=1, gain=1,
              affine=(1, 0, 0, 0, 1, 0), full_state=False):
    """Place a donor sequence on the destination grid. The affine maps target to donor in [-1,1]
    coordinates (align_corners=False). Outside mask and the warped donor support, x and eps stay exact."""
    if not 0 <= gain <= 1 or not 0 < sigma < 1:
        raise ValueError("reference requires gain in [0,1] and an entry step with 0 < sigma < 1")
    src = _indices(src_frame, count, donor["video"].shape[1])
    dst = _indices(dst_frame, count, x.shape[1])
    if donor["video"].shape[0] != x.shape[0] or support.shape != donor["video"].shape[1:]:
        raise ValueError("donor channels or mask grid mismatch")
    theta = x.new_tensor(affine).reshape(1, 2, 3)
    if not torch.isfinite(theta).all():
        raise ValueError("non-finite affine transform")
    grid = F.affine_grid(theta.expand(count, -1, -1), (count, 1, *x.shape[-2:]), align_corners=False)
    support = support[src].to(x.device)
    values = donor["video"]
    if full_state:
        state = next((s for s in donor["states"] if math.isclose(s["sigma"], sigma, abs_tol=1e-6)), None)
        if state is None:
            raise ValueError("donor has no stored state at this sigma")
        values = state["x"]
    guide, valid = _place(values[:, src].to(x), support, grid, full_state)
    active = valid & mask[dst].to(x.device)
    if not active.any():
        raise ValueError("reference does not intersect writable target cells")
    if full_state:
        noise, _ = _place(donor["eps"][:, src].to(x), support, grid, True)
        eps = eps.clone()
        eps[:, dst] = torch.where(active, torch.lerp(eps[:, dst], noise, gain), eps[:, dst])
    else:
        guide = (1 - sigma) * guide + sigma * eps[:, dst]
    out = x.clone()
    out[:, dst] = torch.where(active, torch.lerp(x[:, dst], guide, gain), x[:, dst])
    return out, eps


def cross_cut(x, sigma, mask, edited, original, src_frame, dst_frame, gain=1):
    """Add one motif's signal residual to a cut-straddling latent slice. The mask lives at
    the destination time. Repeated calls add independently, always from the same clean pair."""
    if not 0 <= gain <= 1 or not 0 < sigma < 1:
        raise ValueError("cross_cut requires gain in [0,1] and an entry step with 0 < sigma < 1")
    if edited.shape != original.shape or x.shape != edited.shape:
        raise ValueError("cross_cut needs aligned source and import grids")
    _indices(src_frame, 1, x.shape[1])
    _indices(dst_frame, 1, x.shape[1])
    support = mask[dst_frame].to(x.device)
    if not support.any():
        raise ValueError("cross_cut has no writable cells at the destination")
    delta = edited[:, src_frame].to(x) - original[:, src_frame].to(x)
    out = x.clone()
    out[:, dst_frame] += torch.where(support, (1 - sigma) * gain * delta, 0)
    return out
