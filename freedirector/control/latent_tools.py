# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Agent-side views of a latent video without the VAE: FreeVideo's tiny preview decoder,
FlashLib PCA / k-means / kNN on latent pixels. All of these take milliseconds."""
import importlib.util
import os

import numpy as np
import torch
from PIL import Image

from freedirector.runtime.paths import PREVIEW_DECODER

PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
                    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
                    [0, 128, 128], [170, 110, 40]], dtype=np.uint8)


def pixels(z):
    """[C, F, H, W] -> [F*H*W, C] float32 on z's device."""
    c = z.shape[0]
    return z.float().permute(1, 2, 3, 0).reshape(-1, c).contiguous()


def preview_module(directory=PREVIEW_DECODER):
    """FreeVideo's frame_preview_decoder.py, loaded from its file (it reads its weights next to it)."""
    path = os.path.join(directory, "frame_preview_decoder.py")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no preview decoder at {path}: set FREEDIRECTOR_PREVIEW_DECODER to the directory with "
                                "frame_preview_decoder.py and frame_preview_decoder.safetensors")
    spec = importlib.util.spec_from_file_location("frame_preview_decoder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Preview:
    """FreeVideo's ~1M-parameter latent -> RGB decoder (quarter of the final size)."""

    def __init__(self, device):
        self.mod = preview_module()
        self.model = self.mod.load(device)
        self.device = device

    def frames(self, z, latent_frames=None):
        """z [C, F, H, W] -> uint8 [n, 4H, 4W, 3] for the chosen latent frames."""
        idx = list(range(z.shape[1])) if latent_frames is None else list(latent_frames)
        x = z[:, idx].permute(1, 0, 2, 3).to(self.device, torch.float32)
        out = self.mod.decode(self.model, x).clamp(0, 1)
        return (out.permute(0, 2, 3, 1) * 255).round().to(torch.uint8).cpu()


def pca_rgb(z, k=3, basis=None):
    """Project latent pixels on their top-3 principal directions -> uint8 [F, H, W, 3].
    Pass `basis` (mean, components) to reuse one projection across states."""
    from flashlib import flash_pca
    x = pixels(z)
    if basis is None:
        mean = x.mean(0, keepdim=True)
        _, comps = flash_pca(x - mean, k)
        basis = (mean, comps)
    mean, comps = basis
    y = (x - mean) @ comps
    lo, hi = y.quantile(0.01, dim=0), y.quantile(0.99, dim=0)
    y = ((y - lo) / (hi - lo)).clamp(0, 1)
    _, f, h, w = z.shape
    return (y.reshape(f, h, w, k) * 255).round().to(torch.uint8).cpu(), basis


def kmeans_labels(z, k=6, iters=30, xy_weight=0.0, seed=0):
    """k-means of latent pixels (optionally with weighted (y, x) appended) -> labels [F, H, W]."""
    from flashlib import flash_kmeans
    x = pixels(z)
    if xy_weight:
        _, f, h, w = z.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                                torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        pos = torch.stack([yy, xx], -1).reshape(1, h * w, 2).expand(f, -1, -1).reshape(-1, 2)
        x = torch.cat([x / x.std(0, keepdim=True), xy_weight * pos], 1).contiguous()
    torch.manual_seed(seed)
    labels, centroids, _ = flash_kmeans(x, k, max_iters=iters)
    _, f, h, w = z.shape
    return labels.reshape(f, h, w).cpu(), centroids


def label_rgb(labels):
    return torch.from_numpy(PALETTE[labels.numpy() % len(PALETTE)])


def strip(images, path, count=6, width=240):
    """images: uint8 [n, h, w, 3] (any n) -> one row of `count` evenly spaced tiles."""
    n = images.shape[0]
    picks = np.linspace(0, n - 1, count).round().astype(int)
    tiles = []
    for i in picks:
        im = Image.fromarray(images[i].numpy())
        tiles.append(im.resize((width, round(im.height * width / im.width)), Image.NEAREST))
    out = Image.new("RGB", (width * count, tiles[0].height), "white")
    for j, t in enumerate(tiles):
        out.paste(t, (j * width, 0))
    out.save(path)
    return out
