"""Experimental VDN-H3 branch guided by visible source surfaces.

For each target cell, re-use the source's intermediate residual following
the projected surface. Preserve the source trajectory outside a subject edit.
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch


def validate(job, src, steps):
    if (
        job["kind"] != "branch"
        or job.get("start") != 4
        or not job.get("keep_audio")
        or steps != 8
        or not src
        or not src.get("complete")
    ):
        raise ValueError("pose_guide needs a complete native VDN-H3 branch at step 4 with keep_audio")
    clash = sorted(
        k
        for k in (
            "mask",
            "state",
            "state_ops",
            "edits",
            "move",
            "flip",
            "flip_time",
            "flowedit",
            "relight",
            "margin",
            "until",
            "resume_from",
            "hold",
            "stage",
            "init_stage",
            "hold_stage",
            "reframe_at",
            "defocus",
            "color",
        )
        if k in job
    )
    if clash:
        raise ValueError(f"pose_guide owns the initial state and write region; incompatible fields: {clash}")


def _read(spec, cv):
    if not isinstance(spec, dict) or set(spec) != {"file"}:
        raise ValueError("Expected pose_guide with a single .npz file")
    path = Path(spec["file"])
    shape = (cv.latent_frames, *cv.latent_hw)
    fields = {
        "frames": ((cv.frames, cv.height, cv.width, 3), np.uint8),
        "grid": ((*shape, 2), np.float32),
        "confidence": (shape, np.float32),
        "editable": (shape, np.bool_),
    }
    if path.suffix != ".npz" or path.stat().st_size > 2**30:
        raise ValueError("Expected a pose .npz file of at most 1 GiB")
    result = {}
    with ZipFile(path) as archive:
        if len(archive.infolist()) != len(fields):
            raise ValueError("Unexpected pose guide contents")
        for key, (size, dtype) in fields.items():
            info = archive.getinfo(key + ".npy")
            if info.file_size > np.prod(size) * np.dtype(dtype).itemsize + 4096:
                raise ValueError(f"Oversized pose guide field {key}")
            with archive.open(info) as stream:
                arr = np.load(stream, allow_pickle=False)
            if arr.shape != size or arr.dtype != dtype:
                raise ValueError(f"Invalid shape or dtype for pose guide {key}")
            result[key] = torch.from_numpy(arr)
    grid, confidence = result["grid"], result["confidence"]
    if not ((grid.abs() <= 1).all() and ((confidence >= 0) & (confidence <= 1)).all()):
        raise ValueError("Pose grid must be in [-1,1] and confidence in [0,1]")
    if not result["editable"].any():
        raise ValueError("Pose guide has no editable cells")
    return result


class Transport:
    """Split one noise vector across all of its projected destinations without duplicating it.

    For n recipients of ε, give each ε/√n + η_i − mean(η) with independent standard
    Gaussian η. The normalized sum is ε and the marginal variance is preserved
    for a fixed map. Draw once and use the same residual correction at every step.
    """

    def __init__(self, grid, reliable, like, seed):
        c, t, h, w = like.shape
        coords = ((grid + 1) * torch.tensor([w, h]) / 2 - 0.5).round().long()
        index = coords[..., 1].clamp(0, h - 1) * w + coords[..., 0].clamp(0, w - 1)
        valid = reliable.reshape(1, t, h * w)
        index = index.reshape(1, t, h * w)
        count = torch.zeros_like(index).scatter_add_(2, index, valid.long())
        n = count.gather(2, index).clamp_min(1).float()
        self.index = index.expand(c, -1, -1)
        self.scale = valid / n.sqrt()
        eta = torch.randn((c, t, h * w), generator=torch.Generator().manual_seed(seed))
        total = torch.zeros_like(eta).scatter_add_(2, self.index, eta * valid)
        self.offset = eta - total.gather(2, self.index) * (valid / n)

    def __call__(self, residual):
        moved = residual.flatten(2).gather(2, self.index)
        return (moved * self.scale + self.offset).reshape_as(residual)


class PoseBranch:
    """One native projected branch. Uncertain cells are left to the model on every step."""

    def __init__(self, src, data, encoded, record):
        self.src = src
        self.reference = {s["step"]: s["x"] for s in src["states"]}
        self.reference[8] = src["video"]
        self.region = data["editable"]
        self.alpha = data["confidence"]
        self.clean = encoded.float().cpu()
        if self.clean.shape != src["video"].shape or not torch.isfinite(self.clean).all():
            raise ValueError("VAE returned an invalid pose reference")
        self.move = Transport(data["grid"], self.alpha > 0.5, src["eps"], int(src["seed"]) ^ 0x504F5345)
        self.eps = torch.where(self.region, self.move(src["eps"].float()), src["eps"].float())
        record["pose"] = {
            "held": int(((self.alpha == 1) & self.region).sum()),
            "protected": int((~self.region).sum()),
            "steps": [],
        }
        self.audit = record["pose"]["steps"]

    def _target(self, step, sigma):
        if step == 8:
            return self.clean
        x = self.reference[step].float()
        residual = (x - (1 - sigma) * self.src["video"].float()) / sigma
        # Keep the guide's temporary RGB hole fill out of the initial clean signal.
        return (1 - sigma) * self.alpha * self.clean + sigma * self.move(residual)

    def entry(self, start, sigma):
        return torch.where(self.region, self._target(start, sigma), self.reference[start].float())

    def __call__(self, ctx):
        step = ctx.step + 1
        ref = self.reference[step].to(ctx.x)
        region = self.region.to(ctx.x.device)
        target = self._target(step, ctx.sigma_next).to(ctx.x)
        weight = self.alpha.to(ctx.x)
        ratio = ctx.sigma_next / ctx.sigma
        proposal = ctx.x_next if ctx.x_next is not None else ratio * ctx.x + (1 - ratio) * ctx.x0
        blended = torch.where(weight == 1, target, torch.lerp(proposal, target, weight))
        ctx.x_next = torch.where(region, blended, ref)
        self.audit.append(step)


def prepare(gen, cv, spec, src, record):
    from freedirector.codecs import media
    from freedirector.inference.model import to_transformer

    data = _read(spec, cv)
    # H3 samples the VAE posterior. Keep the sample reproducible without altering subsequent jobs.
    with torch.random.fork_rng():
        torch.manual_seed(int(src["seed"]))
        try:
            encoded = media.encode_video(gen, data.pop("frames"))
        finally:
            to_transformer(gen)
    return PoseBranch(src, data, encoded, record)
