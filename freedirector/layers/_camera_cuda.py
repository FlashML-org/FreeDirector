"""Optional FP64 backend for the independent grid fits in keys.local_paths."""
import os

import numpy as np

from .keys import _apply, _columns, _pairs, _penalty

_GIB = 1 << 30


def _batch_size(free, frames, rows):
    # Budget for padded point designs, Jacobians, weighted blocks and dense systems.
    # Leave room for the CUDA context, solver workspace and allocator fragmentation.
    budget = min(4 * _GIB, (free - 2 * _GIB) // 2)
    per_path = rows * 1024 + frames * frames * 4096
    return min(4, budget // per_path) if free >= 4 * _GIB else 0


def local_fits(tracks, whole, to_ref, places, sigma, floor):
    """Return a complete array or None. Never choose a GPU from an unrestricted device list."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    n = len(whole)
    if "," in visible or not (visible.isdecimal() or visible.startswith(("GPU-", "MIG-"))):
        return None
    if not 32 <= n <= 160 or len(places) < 16:
        return None
    pairs = _pairs(tracks)
    counts = [len(p) for _, _, p, _ in pairs]
    if not counts or sum(counts) * len(places) < 1_000_000:
        return None
    width = max(counts)
    rows = len(pairs) * width
    if rows > 2_000_000 or not np.isfinite(whole).all():
        return None
    if any(not 0 <= i < j < n or not isinstance(p, np.ndarray) or not isinstance(q, np.ndarray)
           or p.shape != q.shape or p.shape != (len(p), 2)
           or not np.isfinite(p).all() or not np.isfinite(q).all() for i, j, p, q in pairs):
        return None
    try:
        import torch
    except ImportError:
        return None
    if not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        return None
    try:
        # A collapsed or nearly collinear reference is a poor basis for a projective fit.
        for points in pairs[counts.index(width)][2:]:
            if np.linalg.matrix_rank(points - points.mean(0), tol=1e-5) < 2:
                return None
        free, _ = torch.cuda.mem_get_info(0)
        batch = _batch_size(free, n, rows)
        if not batch:
            return None
        here = _apply(np.linalg.inv(to_ref)[:, None], places).transpose(1, 0, 2)
        if not np.isfinite(here).all():
            return None
        with torch.no_grad():
            return _fit(pairs, counts, len(pairs) - len(tracks["far"]), tracks["size"],
                        whole, here, sigma, floor, batch, torch.device("cuda:0"))
    except (torch.cuda.OutOfMemoryError, torch.linalg.LinAlgError, np.linalg.LinAlgError):
        return None
    except RuntimeError as error:
        if "CUSOLVER_STATUS_" not in str(error):
            raise
        return None


def _project(m, p):
    import torch
    x, y = p.unbind(-1)

    def dot(row):
        return x * row[..., 0, None] + y * row[..., 1, None] + row[..., 2, None]

    a, b, c = m.unbind(-2)
    z = dot(c)
    z = torch.where(z.abs() < 1e-9, 1e-9, z)
    return torch.stack((dot(a) / z, dot(b) / z), -1)


def _blocks(motion, p, q, left, right, weight, offsets, radius):
    """Form both sides of the normal equations for all frame pairs in a batch."""
    import torch
    z = _project(motion, p)
    residual = q - z
    jac = torch.stack([_project(motion, p + delta) - z for delta in offsets], -1)
    wt = weight / (1 + residual.square().sum(-1) / radius ** 2)
    a = torch.cat((-(jac @ left), right), -1)
    b = (a * wt[..., None, None]).flatten(2, 3).transpose(-1, -2)
    return b @ a.flatten(2, 3), (b @ residual.flatten(2, 3)[..., None]).squeeze(-1)


def _assemble(d, v, ends, cross, penalty):
    """Scatter each edge's four 8x8 blocks, summing shared frame diagonals."""
    import torch
    b, n = len(d), len(penalty) // 8
    blocks = d.new_zeros((b, n * n, 8, 8))
    blocks.index_add_(1, ends * (n + 1), torch.cat((d[:, :, :8, :8], d[:, :, 8:, 8:]), 1))
    blocks.index_add_(1, cross, torch.cat((d[:, :, :8, 8:], d[:, :, 8:, :8]), 1))
    mat = blocks.view(b, n, n, 8, 8).transpose(2, 3).reshape(b, n * 8, n * 8) + penalty
    rhs = v.new_zeros((b, n, 8))
    rhs.index_add_(1, ends, torch.cat((v[:, :, :8], v[:, :, 8:]), 1))
    return mat, rhs.flatten(1)


def _fit(pairs, counts, near_count, size, whole, here, sigma, floor, batch, device):
    import torch

    def upload(x):
        return torch.as_tensor(x, dtype=torch.float64, device=device)

    n, width = len(whole), max(counts)
    h, w = size
    scale = .55 * h
    centre = upload([w / 2, h / 2])
    transform = np.array([[scale, 0, w / 2], [0, scale, h / 2], [0, 0, 1.]])
    u, inverse = upload(transform), upload(np.linalg.inv(transform))
    eye = torch.eye(3, device=device, dtype=torch.float64)
    offsets = tuple(eye[:2, :2])
    start, penalty = upload(whole), upload(_penalty(n))
    points = np.zeros((2, len(pairs), width, 2))
    for k, (_, _, p, q) in enumerate(pairs):
        points[0, k, :len(p)] = p
        points[1, k, :len(q)] = q
    source, target = upload(points)
    i, j = torch.tensor([(a, b) for a, b, _, _ in pairs], device=device).T.contiguous()
    ends = torch.cat((i, j))
    cross = torch.cat((i * n + j, j * n + i))
    axis = torch.arange(width, device=device)
    valid = axis < torch.tensor(counts, device=device)[:, None]

    def design(xy):
        x, y = ((xy - centre) / scale).unbind(-1)
        return torch.stack(_columns(x, y, torch.ones_like(x), torch.zeros_like(x)), -1).unflatten(-1, (2, 8))

    def solve(paths, p, q, weight):
        b = len(paths)
        left, right = design(p), design(q)
        failed = torch.zeros((), device=device, dtype=torch.bool)
        for step in range(5):
            inv, info = torch.linalg.inv_ex(paths)
            d, v = _blocks(paths[:, j] @ inv[:, i], p, q, left, right, weight, offsets, max(2, 6 - step))
            mat, rhs = _assemble(d, v, ends, cross, penalty)
            coeff, status = torch.linalg.solve_ex(mat, rhs)
            error = ((mat @ coeff[..., None]).squeeze(-1) - rhs).abs().amax(1)
            failed |= info.any() | status.any() | ~torch.isfinite(error).all()
            failed |= (error > 1e-7 * rhs.abs().amax(1).clamp_min(1)).any()
            # Keep non-finite updates out of subsequent solves. Reject the entire batch below.
            dx, dy, c, d, e, f, g, k = torch.where(failed, 0., coeff).reshape(b, n, 8).unbind(-1)
            delta = torch.stack((c, d, dx, e, f, dy, -g, -k, torch.zeros_like(g)), -1).view(b, n, 3, 3)
            paths = (u @ (eye + delta / scale) @ inverse) @ paths
        inv, info = torch.linalg.inv_ex(paths)
        result = paths @ inv[:, :1]
        if failed | info.any() | ~torch.isfinite(result).all():
            return None
        return result.cpu().numpy()

    result = np.empty((len(here), n, 3, 3))
    for first in range(0, len(here), batch):
        centres = upload(here[first:first + batch])
        b = len(centres)
        distance = (source - centres[:, i, None, :]).square().sum(-1)
        weight = (1 + distance / sigma ** 2).square().reciprocal()
        # Match local_paths' thinning, including path's minimum of four points for neighbours.
        keep = ((weight > .02) | (axis % 8 == 0)) & valid
        keep[:, :near_count] &= (keep[:, :near_count].sum(-1) > 3)[..., None]
        weight = torch.where(weight > .02, weight, 8 * weight.clamp_min(floor)) * keep
        count = int(keep.sum(-1).max())
        if not count:
            return None
        order = torch.where(keep, axis, axis + width).topk(count, largest=False).indices

        def gather(x):
            return x.expand(b, -1, -1, -1).gather(2, order[..., None].expand(-1, -1, -1, 2))

        fitted = solve(start.expand(b, -1, -1, -1), gather(source), gather(target), weight.gather(2, order))
        if fitted is None:
            return None
        result[first:first + b] = fitted
    return result
