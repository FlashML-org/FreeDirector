"""Lighting guides applied to a saved state before ordinary branch denoising."""

import math

import torch
import torch.nn.functional as F

from freedirector.codecs.viz import latent_seconds


def samples(path, frames, z):
    """Decode a small RGB sample at each latent time. Keep no full-resolution frame stack."""
    import av
    import numpy as np

    _, count, h, w = z.shape
    indices = [min(frames - 1, round(t * 24)) for t in latent_seconds(frames, count)]
    wanted = set(indices)
    scale = min(8, 512 / max(h, w))
    with av.open(path) as stream:
        picked = {
            i: f.reformat(
                width=round(w * scale), height=round(h * scale), format="rgb24", interpolation="BICUBIC"
            ).to_ndarray()
            for i, f in enumerate(stream.decode(video=0))
            if i in wanted
        }
    if set(picked) != wanted:
        raise ValueError("relight needs the source video on its original frame grid")
    return torch.from_numpy(np.stack([picked[i] for i in indices])).permute(0, 3, 1, 2).float() / 255


def _track(fg, floor):
    """Horizontal foreground centroid above the floor, smoothed over adjacent latent times."""
    n, h, w = fg.shape
    mass = fg[:, : max(1, round(h * floor))].sum(1)
    total = mass.sum(1)
    valid = total > 0.001 * w * h
    if not valid.any():
        raise ValueError("follow found no moving foreground. Use fixed with an explicit center.")
    if (total / (w * h)).median() > 0.4:
        raise ValueError("follow needs one moving subject against a stationary background")
    cx = (mass @ torch.linspace(0, 1, w)) / total.clamp(min=1e-6)
    # A brief occlusion should not drag the light to the left edge.
    good = torch.where(valid)[0]
    nearest = (torch.arange(n)[:, None] - good[None]).abs().argmin(1)
    centers = cx[good[nearest]]
    return F.avg_pool1d(F.pad(centers[None, None], (1, 1), mode="replicate"), 3, 1).flatten()


def _field(rgb, spec):
    """One floor receiver and a soft foreground estimate for a locked, single-subject shot."""
    n, _, h, w = rgb.shape
    y, x = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    diff = (rgb - rgb.median(0).values).abs().mean(1)
    fg = ((diff - 0.11) / 0.19).clamp(0, 1)
    moving = spec["mode"] == "follow"
    if moving:
        floor = spec["floor"]
        centers = _track(fg, floor)
    else:
        center, floor = spec["center"]
        centers = torch.full((n,), float(center))
    rx, ry = spec["radius"]
    dx = x - centers[:, None, None]
    pool = torch.sigmoid((1 - (dx / rx).square() - ((y - floor) / ry).square()) * 3.5)
    size = 2 * max(1, round(h / 64)) + 1
    person = F.max_pool2d(fg[:, None], size, 1, size // 2)
    person = F.avg_pool2d(person, size, 1, size // 2)[:, 0]
    # Fixed light falls across the subject from the upper left. A follow spot travels with it.
    column = torch.sigmoid((0.84 * rx - (dx + 0.1 * (floor - y)).abs()) * 58)
    if moving:
        coverage = torch.maximum(pool, 0.85 * person)
    else:
        coverage = torch.lerp(pool, column, person)
    ambient = rgb.new_tensor([0.38, 0.43, 0.55])
    warm = rgb.new_tensor([1.19, 1.09, 0.97])
    gain = ambient[:, None, None] + (warm - ambient)[:, None, None] * coverage[:, None]
    if not moving:
        # Approximate cast shadow on the floor by projecting the moving silhouette.
        height = (y - floor) / 0.44
        rays = torch.stack((x - 0.21 * height, floor - height), -1)
        shadow = F.grid_sample(fg[:, None], (rays * 2 - 1).expand(n, -1, -1, -1), align_corners=True)
        shadow = F.avg_pool2d(shadow, size, 1, size // 2)[:, 0] * (height > 0) * (1 - person)
        gain = gain * (1 - 0.62 * shadow * pool)[:, None] - 0.33 * (person * (1 - column))[:, None]
    return (rgb * gain).clamp(0, 1), centers


def spotlight(x, clean, sigma, rgb, spec):
    """Project only the RGB residual onto the clean signal. Keep the take's original noise."""
    c, t, h, w = clean.shape
    target, centers = _field(rgb, spec)

    def grid(images):
        return F.adaptive_avg_pool2d(images, (h, w)).permute(0, 2, 3, 1).reshape(-1, 3)

    # Fit once per shot on CPU. Only three channels are projected back to the state.
    src = grid(rgb)
    features = clean.float().permute(1, 2, 3, 0).reshape(-1, c)
    centered = features - features.mean(0)
    probe = torch.linalg.lstsq(centered, src - src.mean(0)).solution
    delta = (grid(target) - src) @ torch.linalg.pinv(probe, rtol=1e-3)
    delta = delta.reshape(t, h, w, c).permute(3, 0, 1, 2)
    return x + spec["strength"] * (1 - sigma) * delta, centers


def fade(x, other, frames, interval):
    """Blend corresponding states along time. The model still denoises the resulting sequence."""
    begin, end = interval
    if x.shape != other.shape or not 0 <= begin < end <= frames / 24:
        raise ValueError("relight fade needs matching states and an interval inside the shot")
    ts = torch.tensor(latent_seconds(frames, x.shape[1]))
    weights = 0.5 - 0.5 * torch.cos(math.pi * ((ts - begin) / (end - begin)).clamp(0, 1))
    return torch.lerp(x, other.float(), weights[None, :, None, None])
