# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Fit local changes to a take's clean signal using a frozen preview model, before RGB readout."""
import copy
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from freedirector.film.guides import _groups
from freedirector.runtime.env import ENV
from freedirector.harness.timing import stage


@dataclass(frozen=True)
class _Readout:
    model: torch.nn.Module
    filters: torch.Tensor

    def on(self, device):
        # Keep both the shared CPU model and the orientation of the original SVD intact.
        return _Readout(copy.deepcopy(self.model).to(device), self.filters.to(device))

    def __call__(self, z):
        model = self.model
        x = model.b0(model.inp(z))
        x = model.b1(F.pixel_shuffle(model.up1(x), 2))
        x = F.gelu(model.b2(F.pixel_shuffle(model.up2(x), 2)))
        return F.conv2d(x, self.filters, padding=1)


def _extractor(model):
    # The right singular vectors give three orthogonal directions in the last hidden layer.
    # Orient each filter toward negative luminance for consistent feature coordinates.
    model.eval().requires_grad_(False)
    weight = model.out.weight
    left, _, right = torch.linalg.svd(weight.flatten(1), full_matrices=False)
    luma = weight.new_tensor([.2126, .7152, .0722]) @ left
    dominant = left.gather(0, left.abs().argmax(0, keepdim=True))[0]
    sign = torch.where(luma.abs() > 1e-6, luma, dominant).sign()
    filters = (-sign[:, None] * right).reshape_as(weight)

    return _Readout(model, filters)


def _patches(x):
    # 3 x 3 latent cells at four responses per cell on each axis.
    return F.unfold(x, kernel_size=12, padding=4, stride=4).transpose(1, 2)


def _inverse(features, clean, indices, ridge):
    """Fit one regularized local inverse per temporal phase. Only accumulate normal equations."""
    size = features.shape[1] * 144 + 1
    gram = torch.zeros(size, size, dtype=torch.float64)
    cross = torch.zeros(size, clean.shape[1], dtype=torch.float64)
    for ids in indices.split(4):
        rows = _patches(features[ids]).flatten(0, 1).double()
        rows = torch.cat([rows, torch.ones_like(rows[:, :1])], 1)
        values = clean[ids].movedim(1, -1).flatten(0, 2).double()
        gram.addmm_(rows.T, rows)
        cross.addmm_(rows.T, values)
    gram.diagonal().add_(ridge * len(indices) * math.prod(clean.shape[-2:]))
    # The intercept cancels when taking the difference.
    return torch.linalg.solve(gram, cross)[:-1].float()


def _refine(extract, clean, target, active, iterations, penalty, emphasis=None, *, info=None):
    """Only the local optimization can use CUDA. A failed allocation leaves the CPU inputs intact."""
    info = {} if info is None else info
    mode = ENV.FIT_CUDA.value
    if mode in (1, 2) and "fallback" not in info:
        from freedirector.harness import tools
        with tools.GPU:
            selected = tools._device()
            reason = "no harness GPU"
            if selected is not None:
                device = selected[0]
                try:
                    with stage("fit_cuda"), torch.backends.cudnn.flags(
                            enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
                        out = _optimize(extract.on(device), clean.to(device), target.to(device), active.to(device),
                                        iterations, penalty, None if emphasis is None else emphasis.to(device)).cpu()
                    info.update(device=str(device), cudnn_tf32=False, cudnn_deterministic=True)
                    return out
                except torch.cuda.OutOfMemoryError:
                    reason = "GPU out of memory"
                # Leave the exception scope before releasing the failed fit's storage.
                torch.cuda.empty_cache()
            if mode == 2:
                raise ValueError(f"FREEDIRECTOR_FIT_CUDA=2 requires a GPU fit ({reason}). No job was submitted.")
            # After an allocation failure avoid trying the same device for every remaining chunk.
            info["fallback"] = reason
    if "device" not in info:
        info["device"] = "cpu"
    elif info["device"] != "cpu":
        info["device"] = "mixed"
    with stage("fit_cpu"):
        return _optimize(extract, clean, target, active, iterations, penalty, emphasis)


def _optimize(extract, clean, target, active, iterations, penalty, emphasis):
    """Alternatively optimize only the writable cells. Keep responses around them near their source."""
    with torch.enable_grad():
        delta = torch.zeros_like(clean, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=.092)
        weights = clean.new_tensor([1., .09, .09])[None, :, None, None]
        if emphasis is not None:
            weights = weights*emphasis
        for i in range(iterations):
            if i == iterations * 3 // 4:
                optimizer.param_groups[0]["lr"] = .032
            optimizer.zero_grad(set_to_none=True)
            error = (extract(clean + delta * active) - target).square() * weights
            loss = error.mean() + penalty * delta.square().mean()
            loss.backward()
            optimizer.step()
    return delta.detach()


def _transfer(target, source, support, destination, affine, gain):
    matrix = source.new_tensor(affine).reshape(1, 2, 3)
    grid = F.affine_grid(matrix, (1, *source.shape), align_corners=False)
    if not grid.isfinite().all():
        raise ValueError("non-finite sampling grid")
    donor = F.grid_sample(source[None], grid, mode="bicubic", padding_mode="border", align_corners=False)
    support = F.grid_sample(support[None, None].float(), grid, mode="nearest", align_corners=False)
    visible = F.interpolate(destination[None, None].float(), scale_factor=4)
    alpha = (gain * support * visible)[0]
    if not alpha.any():
        raise ValueError("no feature overlap on the writable cells")
    target.lerp_(donor[0], alpha)


def feature_state(model, state, sigma, base, region, frames, transfers, *, gain, ridge, iterations, info=None):
    """Each transfer is (source index, destination index, source support, destination, affine, mix)."""
    groups = _groups(frames)
    if (base.ndim != 4 or state.shape != base.shape or region.shape != base.shape[1:]
            or region.dtype != torch.bool or len(groups) != base.shape[1]):
        raise ValueError("expected aligned H3 signal, entry and Boolean region")
    if not (0 < sigma < 1 and 0 < gain < math.inf and 0 < ridge < math.inf):
        raise ValueError("need signal at entry, positive finite gain and regularization")
    clean = base.float().transpose(0, 1).contiguous()
    active = region[:, None]
    extract = _extractor(model)
    features = torch.cat([extract(batch) for batch in clean.split(4)])
    target = features.clone()
    used = set()
    for src, dst, support, destination, affine, mix in transfers:
        _transfer(target[dst], features[src], support, destination & region[dst], affine, mix)
        used.add(dst)
    if used != set(region.flatten(1).any(1).nonzero().flatten().tolist()):
        raise ValueError("need a placement on every active slice")
    delta = torch.zeros_like(clean)
    info = {} if info is None else info
    # Initial and predictive slices have different statistics. Never mix them in the regression.
    for singleton in (True, False):
        all_ids = torch.tensor([i for i, g in enumerate(groups) if (len(g) == 1) == singleton])
        selected = torch.tensor([int(i) for i in all_ids if int(i) in used], dtype=torch.long)
        if not len(selected):
            continue
        if not iterations:
            inverse = _inverse(features, clean, all_ids, ridge)
        for ids in selected.split(4):
            if iterations:
                delta[ids] = _refine(extract, clean[ids], target[ids], active[ids], iterations, ridge, info=info)
            else:
                response = _patches(target[ids] - features[ids]) @ inverse
                delta[ids] = response.transpose(1, 2).reshape_as(clean[ids])
    out = state.float().clone()
    out[:, region] += (1 - sigma) * gain * delta.transpose(0, 1)[:, region]
    if not torch.isfinite(out).all():
        raise ValueError("non-finite feature entry")
    return out
