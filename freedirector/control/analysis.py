"""FlashLib instruments for reading and editing the latent video numerically.

All of these run on the GPU in milliseconds, so an agent can call them between (or inside)
denoising steps:

    fit_latent_rgb      ridge regression latent pixel (24) -> preview RGB; its pseudo-inverse is
                        the smallest latent change that produces a requested colour change
    recolor             apply such a change inside a mask (region-mean colour shift)
    components          connected regions of a token mask per frame (duplicate detection)
    motion_field        kNN correspondences of latent pixels between consecutive frames
    shared_pca          one PCA basis for many states, so steps can be compared visually
"""
import torch
import torch.nn.functional as F


def _pixels(z):
    c = z.shape[0]
    return z.float().permute(1, 2, 3, 0).reshape(-1, c)


def fit_latent_rgb(z, preview, alpha=1e-2):
    """rgb ~ A @ latent + b, fitted with FlashLib ridge on every latent pixel of a clip.
    z: [C, F, H, W]; preview: uint8 [F, 4H, 4W, 3] from the tiny decoder (same latent).
    Returns (A [3, C], b [3], r2 [3])."""
    from flashlib import flash_ridge_regression
    c, f, h, w = z.shape
    x = _pixels(z)
    x1 = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device)], 1).contiguous()
    rgb = preview.float().to(z.device).permute(0, 3, 1, 2) / 255.0          # [F, 3, 4H, 4W]
    y = F.avg_pool2d(rgb, 4).permute(0, 2, 3, 1).reshape(-1, 3)               # block mean per latent pixel
    coefs, r2 = [], []
    for ch in range(3):
        wv = flash_ridge_regression(x1, y[:, ch].contiguous(), alpha=alpha)
        pred = x1 @ wv
        r2.append(1 - ((pred - y[:, ch]) ** 2).mean() / y[:, ch].var())
        coefs.append(wv)
    wmat = torch.stack(coefs)                                                 # [3, C+1]
    return wmat[:, :c], wmat[:, c], torch.stack(r2)


def recolor(z, mask_lat, a, b, target_rgb, strength=1.0, keep_luma=True):
    """Shift the masked region's mean colour to `target_rgb` with the minimal-norm latent change
    dz = pinv(A) @ drgb (same dz for every masked pixel, so shading and texture are kept).
    mask_lat: [F, H, W] bool/float. With keep_luma the target is rescaled to the region's mean
    luminance. Returns (edited z, predicted mean RGB before, after)."""
    m = mask_lat.float().to(z.device)
    x = _pixels(z)
    sel = m.flatten() > 0.5
    rgb = x @ a.t() + b
    mean_rgb = rgb[sel].mean(0)
    target = torch.tensor(target_rgb, device=z.device, dtype=torch.float32)
    if keep_luma:
        luma = lambda v: 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
        target = target * (luma(mean_rgb) / luma(target).clamp_min(1e-4))
    drgb = strength * (target - mean_rgb)
    dz = torch.linalg.pinv(a) @ drgb                                          # [C]
    out = z + dz[:, None, None, None] * m[None]
    after = (_pixels(out)[sel] @ a.t() + b).mean(0)
    return out, mean_rgb, after


def hue_range(h, lo, hi):
    """Inclusive degree interval on a hue circle. A descending pair crosses zero."""
    return ((h >= lo) & (h <= hi)) if lo <= hi else ((h >= lo) | (h <= hi))


def recolor_pixels(z, mask_lat, a, b, target_rgb, hue=None, min_chroma=0.1, max_gain=1.3):
    """Move each masked latent pixel's colour to `target_rgb` at the pixel's own luminance (the target scaled by
    the luminance ratio, at most `max_gain`, clipped to [0, 1]), by the minimal latent change for that pixel,
    dz = pinv(A) @ drgb: shading and folds stay, the colour class changes. With `hue` [lo, hi] degrees only the pixels
    whose predicted colour has that hue and at least `min_chroma` (max - min of rgb) change (yellow to blue leaves
    a red coat, skin and the background alone). Returns (edited z, the share of masked pixels changed)."""
    c = z.shape[0]
    x = _pixels(z)
    sel = mask_lat.float().to(z.device).flatten() > 0.5
    rgb = x[sel] @ a.t() + b
    luma = lambda v: 0.2126 * v[..., 0] + 0.7152 * v[..., 1] + 0.0722 * v[..., 2]
    target = torch.tensor(target_rgb, device=z.device, dtype=torch.float32)
    gain = (luma(rgb).clamp_min(0) / luma(target).clamp_min(1e-4)).clamp(max=max_gain)
    want = (target[None] * gain[:, None]).clamp(0, 1)
    take = torch.ones(len(rgb), dtype=torch.bool, device=z.device)
    if hue is not None:
        hi_, lo_ = rgb.amax(1), rgb.amin(1)
        chroma = hi_ - lo_
        r, g, bl = rgb.unbind(1)
        h = torch.where(hi_ == r, ((g - bl) / chroma.clamp_min(1e-6)) % 6,
                        torch.where(hi_ == g, (bl - r) / chroma.clamp_min(1e-6) + 2,
                                    (r - g) / chroma.clamp_min(1e-6) + 4)) * 60
        take = (chroma >= min_chroma) & hue_range(h, *hue)
    dz = (want - rgb) @ torch.linalg.pinv(a).t()                              # [N, C]
    x = x.clone()
    rows = sel.nonzero().squeeze(1)[take]
    x[rows] += dz[take]
    _, f, h, w = z.shape
    return x.reshape(f, h, w, c).permute(3, 0, 1, 2).contiguous(), take.float().mean().item()


def fill_color(z, mask_lat, a, b, target_rgb):
    """Every masked latent pixel becomes its frame's masked mean moved to `target_rgb` by the minimal latent change,
    mean + pinv(A) @ (target - (A @ mean + b)): one flat colour inside the mask's outline, so an object replaced by
    another of a different look keeps its outline and loses its own colours and shading. Returns the edited z."""
    m = mask_lat.bool().to(z.device)
    target = torch.tensor(target_rgb, device=z.device, dtype=torch.float32)
    pinv = torch.linalg.pinv(a)
    out = z.clone()
    for f in range(z.shape[1]):
        if m[f].any():
            mean = z[:, f][:, m[f]].float().mean(1)
            flat = mean + pinv @ (target - (a @ mean + b))
            out[:, f][:, m[f]] = flat[:, None].to(z.dtype)
    return out


def components(mask, min_size=4, iters=64):
    """Per-frame 4-connected components of a token mask [F, h, w] by min-label propagation
    on the GPU. Returns (labels [F, h, w] with 0 = background, sizes per frame: list of lists)."""
    f, h, w = mask.shape
    m = mask.bool()
    big = f * h * w + 1
    lab = torch.where(m, torch.arange(1, f * h * w + 1, device=mask.device).reshape(f, h, w), big)
    for _ in range(iters):
        p = F.pad(lab.float()[:, None], (1, 1, 1, 1), value=big)[:, 0]
        nb = torch.stack([p[:, 1:-1, 1:-1], p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]]).amin(0)
        new = torch.where(m, nb.long(), big)
        if torch.equal(new, lab):
            break
        lab = new
    sizes = []
    for t in range(f):
        ids, counts = torch.unique(lab[t][m[t]], return_counts=True)
        sizes.append(sorted([int(c) for c in counts if c >= min_size], reverse=True))
    return torch.where(m, lab, 0), sizes


def motion_field(z, mask=None, k=1):
    """For each latent pixel of frame t (optionally only inside mask [F, H, W]), its nearest
    neighbour in frame t+1 (FlashLib kNN on latent vectors plus a weak position term).
    Returns per-frame mean displacement (dy, dx) in latent pixels: [F-1, 2]."""
    from flashlib import flash_knn_dispatch
    c, f, h, w = z.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=z.device), torch.arange(w, device=z.device), indexing="ij")
    pos = torch.stack([yy, xx], -1).reshape(-1, 2).float()
    feats = z.float().permute(1, 2, 3, 0).reshape(f, h * w, c)
    feats = feats / feats.std().clamp_min(1e-6)
    out = []
    for t in range(f - 1):
        a = torch.cat([feats[t], 0.15 * pos], 1).contiguous()
        bq = torch.cat([feats[t + 1], 0.15 * pos], 1).contiguous()
        sel = torch.ones(h * w, dtype=torch.bool, device=z.device) if mask is None else mask[t].flatten().to(z.device)
        if not bool(sel.any()):
            out.append(torch.zeros(2, device=z.device))
            continue
        _, idx = flash_knn_dispatch(a[sel].contiguous(), bq, k)
        out.append((pos[idx[:, 0]] - pos[sel]).mean(0))
    return torch.stack(out)


def _bucket(n, lo):
    b = lo
    while b < n:
        b *= 2
    return b


def _bucketed_knn(knn, q, cands):
    """1-NN indices with queries and candidates padded to power-of-two sizes, so the Triton
    kernels compile for a handful of shapes instead of one per call; padded candidates are
    placed far away and never selected."""
    nq, nc = q.shape[0], cands.shape[0]
    bq, bc = _bucket(nq, 64), _bucket(nc, 256)
    if bq > nq:
        q = torch.cat([q, q[:1].expand(bq - nq, -1)])
    if bc > nc:
        cands = torch.cat([cands, torch.full((bc - nc, cands.shape[1]), 1e4, device=cands.device, dtype=cands.dtype)])
    _, nn = knn(q.contiguous(), cands.contiguous(), 1)
    return nn[:nq]


def knn_fill(z, hole, exclude=None, row_weight=0.5, max_rings=64, sources=None):
    """Exemplar inpainting in latent space, frame by frame, from the hole's edge inward: every
    edge pixel copies the latent of the known background pixel whose surrounding context
    (masked 3x3 and 7x7 means) is nearest (FlashLib kNN), with a weak preference for the same
    row (perspective). z: [C, F, H, W]; hole, exclude: [F, H, W] bool (exclude = never copied
    from, e.g. the moved subject); `sources` ([F, H, W] long, -1 elsewhere) receives the flat
    index within its frame of the cell each filled cell copied. Returns the filled latent."""
    from flashlib import flash_knn_dispatch
    z = z.clone()
    c, f, h, w = z.shape
    rows = torch.arange(h, device=z.device).float()[:, None].expand(h, w) / h
    for t in range(f):
        todo = hole[t].to(z.device).clone()
        if not bool(todo.any()):
            continue
        source = ~todo & (~exclude[t].to(z.device) if exclude is not None else True)
        known = ~todo
        # the row preference in this frame's own units: the whole clip's spread let cells of another shot (a
        # replayed edit's state against the wrong noise, |signal| in the hundreds) reweight this frame's matches
        scale = z[:, t][:, known].std() if bool(known.any()) else z[:, t].std()
        for _ in range(max_rings):
            if not bool(todo.any()):
                break
            kf = known.float()[None, None]
            zt = z[:, t][None] * kf
            ctx = []
            for r in (1, 3):
                num = F.avg_pool2d(zt, 2 * r + 1, stride=1, padding=r)
                den = F.avg_pool2d(kf, 2 * r + 1, stride=1, padding=r).clamp_min(1e-6)
                ctx.append((num / den)[0])
            feat = torch.cat(ctx + [row_weight * rows[None] * scale], 0)              # [2C+1, H, W]
            edge = todo & (F.max_pool2d(kf, 3, stride=1, padding=1)[0, 0] > 0)
            if not bool(edge.any()):
                break
            q = feat.permute(1, 2, 0)[edge].contiguous()
            cand_idx = torch.nonzero(source.flatten(), as_tuple=True)[0]
            cands = feat.permute(1, 2, 0).reshape(-1, feat.shape[0])[cand_idx].contiguous()
            nn = _bucketed_knn(flash_knn_dispatch, q, cands)
            src_flat = cand_idx[nn[:, 0]]
            zt_flat = z[:, t].reshape(c, -1)
            edge_flat = torch.nonzero(edge.flatten(), as_tuple=True)[0]
            zt_flat[:, edge_flat] = zt_flat[:, src_flat]
            z[:, t] = zt_flat.reshape(c, h, w)
            if sources is not None:
                sources[t].view(-1)[edge_flat.to(sources.device)] = src_flat.to(sources.device)
            todo &= ~edge
            known |= edge
    return z


def shared_pca(latents, k=3, sample=60000):
    """One PCA basis (mean, components [C, k]) fitted on a subsample of all given latents."""
    from flashlib import flash_pca
    x = torch.cat([_pixels(z) for z in latents])
    if x.shape[0] > sample:
        x = x[torch.randperm(x.shape[0], device=x.device)[:sample]]
    mean = x.mean(0, keepdim=True)
    _, comps = flash_pca((x - mean).contiguous(), k)
    return mean, comps
