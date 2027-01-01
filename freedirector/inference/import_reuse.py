# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The resident worker's recent VAE round trips, not jobs or trajectories."""
from collections import OrderedDict
import hashlib
import os
import weakref

import torch

from freedirector.codecs import media


def _identity(obj):
    """Don't keep a replaced model alive, or match a new model allocated at its old address."""
    try:
        ref = weakref.ref(obj)
        hash(ref)
    except TypeError:  # Lightweight stand-ins without weak references.
        return id(obj)
    return id(obj), ref


class ImportReuse:
    """A worker runs serially with fixed eval weights. H3 samples the posterior with its own
    fixed seed, independently of the job's seed and prompt. Keep independent CPU snapshots
    of complete pairs; 512 MiB fits two default 141-frame canvases including their latents."""

    def __init__(self, budget=512 << 20):
        self.budget = budget
        self._pairs = OrderedDict()
        self._mp4 = {}
        self._bytes = 0

    def _key(self, model, gen, px):
        # clip.load returns contiguous CPU uint8. Hash its buffer in place, including padding
        # and the working tail. Don't materialize another clip or scan one too large to keep.
        vae = getattr(gen, "vae", None)
        if (px.device.type != "cpu" or px.dtype != torch.uint8 or not px.is_contiguous()
                or px.nbytes >= self.budget or getattr(vae, "training", False)):
            return None
        matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
        return (model, _identity(gen), _identity(vae), getattr(gen, "model", None),
                getattr(gen, "vae_device", None), getattr(gen, "dtype", None), getattr(vae, "dtype", None),
                torch.get_default_dtype(), torch.get_float32_matmul_precision(), torch.backends.fp32_precision,
                matmul.fp32_precision, cudnn.fp32_precision, cudnn.conv.fp32_precision,
                matmul.allow_fp16_reduced_precision_reduction, matmul.allow_fp16_accumulation,
                torch.is_autocast_enabled(), torch.get_autocast_dtype("cuda"),
                torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"),
                px.shape, px.dtype, hashlib.sha256(px.numpy().data).digest())

    def encode(self, model, gen, px, *, record=None):
        key = self._key(model, gen, px)
        if record is not None:
            record["vae_reuse"] = "bypass" if key is None else "hit" if key in self._pairs else "miss"
        if key in self._pairs:
            self._pairs.move_to_end(key)
            return key, self._pairs[key][0].clone()
        return key, media.encode_video(gen, px).float().cpu()

    def decode(self, key, gen, z):
        # Defer even a hit's full-size copy until after noise validation and inversion.
        if key in self._pairs:
            return self._pairs[key][1].clone()
        recon = media.decode_video(gen, z)
        if key is not None and z.device.type == recon.device.type == "cpu":
            size = z.nbytes + recon.nbytes
            if size <= self.budget:
                while self._bytes + size > self.budget or len(self._pairs) >= 8:
                    old, pair = self._pairs.popitem(last=False)
                    self._bytes -= sum(t.nbytes for t in pair)
                    if old in self._mp4:
                        video, reconstruction, _ = self._mp4.pop(old)
                        self._bytes -= len(video) + len(reconstruction)
                self._pairs[key] = z.detach().clone(), recon.detach().clone()
                self._bytes += size
        return recon

    def publish(self, key, out):
        """Restore both silent working views or neither. PSNR describes their raw inputs."""
        if key not in self._mp4:
            return None
        video, reconstruction, psnr = self._mp4[key]
        for name, data in (("video", video), ("recon", reconstruction)):
            partial = os.path.join(out, name + ".partial.mp4")
            with open(partial, "wb") as stream:
                stream.write(data)
            os.replace(partial, os.path.join(out, name + ".mp4"))
        return psnr

    def save(self, key, out, px, recon, psnr):
        """Store small encoded views within the same LRU budget, only as a complete pair."""
        limit = min(16 << 20, self.budget - self._bytes) if key in self._pairs else 0
        video = media.save_mp4(px, os.path.join(out, "video.mp4"), snapshot_limit=limit)
        remaining = limit - len(video) if isinstance(video, bytes) and len(video) <= limit else 0
        reconstruction = media.save_mp4(recon, os.path.join(out, "recon.mp4"), snapshot_limit=remaining)
        if remaining and isinstance(reconstruction, bytes) and 0 < len(reconstruction) <= remaining:
            self._mp4[key] = video, reconstruction, psnr
            self._bytes += len(video) + len(reconstruction)
