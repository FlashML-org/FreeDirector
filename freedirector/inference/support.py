# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Per-step 16 px support, captured from the masks the sampler actually uses."""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from freedirector.inference import edits


class Support:
    """Union on entry to each step and at the final latent. Entry ops can write at the entry step.
    A margin or refine used at step k affects the state at k+1. The lists are the live session's,
    so a refine replaces only the remaining suffix, retaining the history of cells it dropped."""

    def __init__(self, steps, starts, regions, bands):
        self.cells = torch.zeros(steps + 1, *regions[0].shape, dtype=torch.bool)
        self.starts, self.regions, self.bands = starts, regions, bands
        self.update(0)

    def update(self, first):
        self.cells[first:] = False
        for start, region, band in zip(self.starts, self.regions, self.bands):
            self.cells[max(first, start):] |= (region > 0).cpu()
            if band is not None:
                edge = (band[0] > 0).cpu()
                for k in range(max(first, start + 1), len(self.cells)):
                    if edits.margin_weight(band[1], k - 1) > 0:
                        self.cells[k] |= edge

    def save(self, out, record):
        """One bit per latent cell. The record binds the digest, grid length and canvas."""
        data = np.packbits(self.cells.numpy()).tobytes()
        (Path(out) / "support.bin").write_bytes(data)
        record["support_sha256"] = hashlib.sha256(data).hexdigest()


def read(folder, record, cv):
    """Verify and unpack the same bytes, without reopening the worker's input or refine files."""
    shape = (record["grid_steps"] + 1, cv.latent_frames, *cv.latent_hw)
    count = math.prod(shape)
    data = (Path(folder) / "support.bin").read_bytes()
    if len(data) != (count + 7) // 8 or hashlib.sha256(data).hexdigest() != record["support_sha256"]:
        raise ValueError("support size or digest mismatch")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=count)
    return torch.from_numpy(bits.reshape(shape)).bool()
