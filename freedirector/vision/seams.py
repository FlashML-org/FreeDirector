# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Where an edit meets the held take, and the edit set back into the take where it only re-drew it.

Everything here is measured on the edit and its source, in one unit: the visible difference of colour, CIELAB
delta E (CIE76), between means over a latent cell, so texture the model merely re-drew averages out and what it
changed (a subject, its light, its shadow) stays. The only fixed sizes are the model's own: the 16 px latent cell
(the finest the model edits, and the width of a region's feather) and the 32 px token cell (a margin's unit).

A pass re-renders a region and holds the rest. Where the two meet the edit can leave a step in colour, of two
kinds: new content cut at the edge (the new subject, its light or shadow, which a margin lets continue), or the
re-drawn background a little off the held one (which a margin only moves outward, and finishing removes). What is
new is told from what is re-drawn by the edit itself: Otsu's split of its difference from the take over everything
it re-rendered. `scores` measures, per latent frame and token cell, the step from the edited area's rim to the held
pixels just past its feather against the take's own step there, and whether the rim straight across shows new
content; `cut` keeps the steps with new content behind them; `margin` is the cells with a visible cut (nothing
around them, no other frames); `alpha` and `finish` blend the edit into the take: the edit where it is kept (its
region and its new content), the take elsewhere, over one latent cell. `matte` keeps less: only what the edit
changed, its region included, so a new subject drawn inside an old one's outline meets the take at its own edge."""
import numpy as np
import torch
import torch.nn.functional as F

from freedirector.codecs import viz

CELL = 32                  # px per token cell: a margin's unit
LATENT = 16                # px per latent cell: the finest the model edits, and a region's feather per step of it
RIM = OUTER = LATENT // 2  # the edited area's outer half cell, against the held half cell past the feather
MIN_RIM = 16               # rim pixels the mean straight across a held pixel needs
MIN_HELD = 32              # compared held pixels a cell needs for a score
VISIBLE = 5.0              # a visible difference of colour: delta E 5, about two just-noticeable ones
CHUNK = 16                 # video frames at a time
CLOSE = LATENT             # px each way: a trimmed edit's gaps up to two latent cells wide are closed
OPEN = LATENT // 2         # px each way: its specks under one latent cell wide are opened
EDGE = 3                   # px a new subject's own pixels are grown (its blurred edge)
LOW = 0.4                  # fainter new content fades in from this share of the content threshold

_XYZ = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                     [0.0193339, 0.1191920, 0.9503041]]) / torch.tensor([0.95047, 1.0, 1.08883])[:, None]


def lab(x):
    """sRGB [N, 3, H, W] in 0..255 -> CIELAB (D65) [N, 3, H, W]."""
    c = x / 255
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    t = torch.einsum("ij,njhw->nihw", _XYZ, lin)
    f = torch.where(t > (6 / 29) ** 3, t.clamp_min(1e-12) ** (1 / 3), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def box(x, r):
    """Sums of x [..., H, W] over (2r+1) x (2r+1) windows (zero past the frame), from cumulative sums."""
    for dim in (-2, -1):
        c = torch.cumsum(F.pad(x.movedim(dim, -1), (r + 1, r)), -1)
        x = (c[..., 2 * r + 1:] - c[..., :-(2 * r + 1)]).movedim(-1, dim)
    return x


def grow(m, px):
    """A bool mask [N, H, W] dilated by px (a square)."""
    return box(m.float(), px) > 0.5 if px > 0 else m


def shrink(m, px):
    return ~grow(~m, px)


def latent_of(n, f):
    """The latent frame of each of n video frames (freedirector.codecs.viz.latent_index)."""
    return [viz.latent_index(i, n, f) for i in range(n)]


def grid_pixels(grid, h, w):
    """A grid [F, gh, gw] (weights or bools, any cell size that divides the frame) as bool pixels [F, h, w] at 0.5."""
    return F.interpolate(torch.as_tensor(grid).float()[:, None], size=(h, w), mode="nearest")[:, 0] >= 0.5


def to_pixels(grid, n, h, w):
    """grid_pixels for each of n video frames, each taking its latent frame's cells."""
    return grid_pixels(grid, h, w)[latent_of(n, len(grid))]


def _lab(frames):
    return lab(torch.as_tensor(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float())


def strips(edited, ring=LATENT):
    """(inside, outside) bool [..., H, W]: the edited area's outer RIM px, and the OUTER px past `ring` px beyond it
    (the feather, where the edit and the take are blended)."""
    return edited & ~shrink(edited, RIM), grow(edited, ring + OUTER) & ~grow(edited, ring)


def _shift(t, dy, dx):
    """t [..., H, W] moved so that out[y, x] = t[y + dy, x + dx]; -1 where that falls outside."""
    out = torch.full_like(t, -1)
    h, w = t.shape[-2:]
    if abs(dy) >= h or abs(dx) >= w:
        return out
    src_y, dst_y = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    src_x, dst_x = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[..., dst_y, dst_x] = t[..., src_y, src_x]
    return out


def nearest(seed, reach):
    """Each pixel's nearest pixel of `seed` (bool [H, W]), found by jump flooding: its (y, x) [2, H, W] and whether
    it lies within `reach` px."""
    h, w = seed.shape
    # All candidate coordinates, including the -1 sentinel, fit in this distance bound.
    dtype = torch.int32 if h * h + w * w + 1 <= torch.iinfo(torch.int32).max else torch.int64
    grid = torch.stack(torch.meshgrid(torch.arange(h, dtype=dtype), torch.arange(w, dtype=dtype), indexing="ij"))
    near = torch.where(seed, grid, -1)
    far = h * h + w * w + 1
    dist = torch.full_like(grid[0], far).masked_fill_(seed, 0)
    k = 1 << max(reach - 1, 1).bit_length()
    while k >= 1:
        for dy, dx in [(dy, dx) for dy in (-k, 0, k) for dx in (-k, 0, k) if dy or dx]:
            cand = _shift(near, dy, dx)
            y, x = (cand - grid).unbind(0)
            d = y.square().addcmul_(x, x).masked_fill_(cand[0] < 0, far)
            better = d < dist
            near, dist = torch.where(better, cand, near), torch.where(better, d, dist)
        k //= 2
    return near.long(), dist <= min(reach * reach, far - 1)


def _means(x, mask):
    """Means of x [k, 3, H, W] over the pixels of mask [H, W] within half a latent cell of each pixel."""
    return box(x * mask, RIM) / box(mask.float(), RIM).clamp_min(1)


def _delta_e(x):
    """Euclidean lengths of three Lab planes, vectorized over pixels.

    Accumulate the three squares in input precision, then round the root once to
    float32. Direct vectorized float32 sqrt can shift pixels at a histogram edge.
    """
    return x.square().sum(1).double().sqrt_().to(x.dtype)


def differences(a, b):
    """The visible difference between frames b and a [N, H, W, 3] at each pixel: delta E between their means over a
    latent cell -> [N, H, W]."""
    out = []
    for s in range(0, len(b), CHUNK):
        d = _lab(b[s:s + CHUNK]) - _lab(a[s:s + CHUNK])
        out.append(_delta_e(box(d, LATENT // 2) / box(torch.ones_like(d[:, :1]), LATENT // 2)))
    return torch.cat(out)


def _content(la, lb, edited):
    """The edit's difference from the take inside its edited area: delta E between their CIELAB frames la, lb
    [k, 3, H, W], each averaged over the edited pixels within half a latent cell (so a rim is not diluted by the
    held pixels past it), averaged over the frames -> [H, W]."""
    return _delta_e(_means(lb - la, edited)).mean(0)


def otsu(values, bins=256):
    """The threshold splitting `values` into two classes with the largest variance between them (Otsu)."""
    top = float(values.max()) if values.numel() else 0.0
    if top <= 0:
        return 0.0
    p = torch.histc(values.float(), bins, 0, top)
    p = p / p.sum()
    centre = (torch.arange(bins) + 0.5) * top / bins
    w0, m0 = p.cumsum(0), (p * centre).cumsum(0)
    between = (m0[-1] * w0 - m0) ** 2 / (w0 * (1 - w0)).clamp_min(1e-12)
    return float((int(between[:-1].argmax()) + 1) * top / bins)


def scores(a, b, edited, ring=LATENT):
    """Seams where an edit meets the held take, per latent frame and token cell (NaN off the edge): (step, new)
    [F, gh, gw] and the content threshold. step: at each held pixel just past the feather, the colour step from
    the edited area's rim straight across (its nearest rim pixel) in the edit b, less the take a's own step there,
    averaged over the cell's held pixels and the latent frame's video frames (delta E). new: the share of those
    held pixels whose rim straight across shows new content, a difference from the take at least the threshold:
    Otsu's split of the edit's difference over everything it re-rendered (re-drawn texture below, a new subject or
    its light above), and at least VISIBLE. a, b uint8 [N, H, W, 3]; edited: bool pixels [F, H, W] of the area the
    edit re-rendered in each latent frame."""
    n, h, w = b.shape[:3]
    f, gh, gw = len(edited), h // CELL, w // CELL
    lat = latent_of(n, f)
    frames = [[i for i in range(n) if lat[i] == k] for k in range(f)]
    # Compute each frame's Lab planes once. Only the edited values and the rim
    # samples used by the held pixels have to survive until the global Otsu split.
    inside, samples = [], []
    step_out, new_out = torch.full((f, gh * gw), float("nan")), torch.full((f, gh * gw), float("nan"))
    for k, idx in enumerate(frames):
        if not idx:
            inside.append(torch.zeros(int(edited[k].sum())))
            continue
        la, lb = _lab(a[idx]), _lab(b[idx])
        diff = _content(la, lb, edited[k])
        inside.append(diff[edited[k]])
        rim, strip = strips(edited[k], ring)
        if not rim.any() or not strip.any():
            continue
        near, close = nearest(rim, ring + RIM + OUTER)
        at = strip & close
        at[at.clone()] = box(rim.float(), RIM)[near[0][at], near[1][at]] >= MIN_RIM
        if not at.any():
            continue
        qy, qx = near[0][at], near[1][at]
        steps = [(_means(x, rim)[:, :, qy, qx] - _means(x, strip)[:, :, at]).norm(dim=1).mean(0)
                 for x in (la, lb)]
        ys, xs = torch.nonzero(at, as_tuple=True)
        cell = (ys // CELL) * gw + xs // CELL
        count = torch.zeros(gh * gw).index_add_(0, cell, torch.ones(len(cell)))
        samples.append((k, cell, count, steps[1] - steps[0], diff[qy, qx]))
    threshold = max(VISIBLE, otsu(torch.cat(inside))) if inside else VISIBLE
    for k, cell, count, step, delta in samples:
        for out, v in ((step_out, step), (new_out, (delta >= threshold).float())):
            total = torch.zeros(gh * gw).index_add_(0, cell, v)
            out[k] = torch.where(count >= MIN_HELD, total / count.clamp_min(1), torch.nan)
    return step_out.reshape(f, gh, gw), new_out.reshape(f, gh, gw), threshold


def cut(step, new):
    """The seam steps where the rim straight across shows new content (for half the cell's held pixels or more):
    the new subject or its light cut at the edge. 0 at the other edge cells, NaN off the edge."""
    return torch.where(new >= 0.5, step, torch.where(torch.isnan(step), step, torch.zeros_like(step)))


def hits(score, threshold=VISIBLE):
    """Measured finite scores meeting threshold (strictly positive when threshold is zero)."""
    finite = torch.isfinite(score)
    return finite & (score > 0 if threshold <= 0 else score >= threshold)


def margin(score, edited, threshold=VISIBLE, previous=None):
    """A margin as bool token cells [F, gh, gw]: the cells whose score (a cut) is visible and that the edit did not
    mostly re-render (the held cells at its edge, in those latent frames only), joined to a `previous` margin.
    edited: bool token cells [F, gh, gw]."""
    band = hits(score, threshold) & ~edited
    return band | previous if previous is not None else band


def excess(score, threshold=VISIBLE):
    """The seams' total: delta E over the threshold, summed over the cells that have one."""
    active = hits(score, threshold)
    return float(torch.where(active, score - threshold, torch.zeros_like(score)).clamp_min(0).sum())


def alpha(kept, feather=LATENT):
    """The edit's weight [N, H, W] in a finished frame: 1 on `kept` (bool [N, H, W]), falling linearly to 0 over
    `feather` px beyond it."""
    r, out = feather // 2, []
    for s in range(0, len(kept), CHUNK):
        m = grow(kept[s:s + CHUNK], r).float()
        out.append(box(m, r) / box(torch.ones_like(m), r) if r else m)
    return torch.cat(out)


def matte(diff, opened, content, keep=None):
    """An edit's weight [N, H, W] trimmed to what it changed. Within `opened` (bool pixels it re-rendered): 1 where it
    shows new content (`diff` [N, H, W] at least `content`), closed over gaps up to two latent cells and opened over
    specks under one, and on `keep` (subjects' own pixels, grown EDGE px for their blurred edge, thin parts too),
    held a video frame either way (its edge does not flicker), then feathered over one latent cell; partial where the
    difference is fainter, rising from LOW x content (a shadow or a reflection fades out instead of being cut); 0 where
    it only re-drew the take."""
    kept = opened & (diff >= content)
    kept = torch.cat([shrink(grow(m, CLOSE), CLOSE) for m in kept.split(CHUNK)]) & opened
    kept = torch.cat([grow(shrink(m, OPEN), OPEN) for m in kept.split(CHUNK)])
    if keep is not None:
        kept |= torch.cat([grow(m, EDGE) for m in keep.split(CHUNK)]) & opened
    held = kept.clone()
    held[1:] |= kept[:-1]
    held[:-1] |= kept[1:]
    held &= opened
    lo = max(VISIBLE, LOW * content)
    soft = ((diff - lo) / max(content - lo, 1e-3)).clamp(0, 1)
    return torch.maximum(alpha(held), soft * soft * (3 - 2 * soft) * opened)


def finish(a, b, weight):
    """weight * the edit b + (1 - weight) * the take a, as uint8 frames [N, H, W, 3]."""
    out = np.empty_like(b)
    for s in range(0, len(b), CHUNK):
        w = weight[s:s + CHUNK, ..., None].numpy()
        mix = w * b[s:s + CHUNK].astype(np.float32) + (1 - w) * a[s:s + CHUNK].astype(np.float32)
        out[s:s + CHUNK] = np.clip(np.rint(mix), 0, 255)
    return out
