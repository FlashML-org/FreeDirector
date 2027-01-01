# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Direct the denoising with a staged proxy video. Its VAE latent pins the
coarse layout of the predicted clean video during the first steps, and each character's projected
silhouette steers where that character's phrase is read. Detail stays the model's."""
import torch
import torch.nn.functional as F


def blur(z, sigma):
    """Per-frame Gaussian blur of [C, F, H, W] with `sigma` latent pixels (replicate edges)."""
    k = 2 * int(3 * sigma) + 1
    x = torch.arange(k, device=z.device, dtype=z.dtype) - k // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    c, f, h, w = z.shape
    y = z.permute(1, 0, 2, 3).reshape(f * c, 1, h, w)
    y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1))
    return y.reshape(f, c, h, w).permute(1, 0, 2, 3)


class LayoutGuide:
    """At step s with weight w_s: x0 <- x0 + w_s * M * (L(z_stage) - L(x0)), L the per-frame blur of
    `sigma` latent pixels. The predicted clean video takes the stage's coarse layout, colour and
    camera motion and keeps its own detail; with the weights fading over the first steps, the model
    is free to finish. M (latent mask [F, H, W], default everywhere) limits the pull to some objects.
    With `band` = (lo, hi), L = blur(lo) - blur(hi): the stage's shapes between those scales without
    their colour, which the wider blur holds."""

    def __init__(self, z_stage, weights, sigma=2.0, mask=None, basis=None, band=None):
        self.weights = {int(k): float(v) for k, v in weights.items()}
        self.sigma, self.band = sigma, band
        self.target = self.layout(z_stage.float())
        self.mask = None if mask is None else mask.float().to(self.target.device)[None]
        self.basis = None if basis is None else basis.float().to(self.target.device)   # [C, k] orthonormal
        self.log = []

    def layout(self, z):
        if self.band is None:
            return blur(z, self.sigma)
        return blur(z, self.band[0]) - blur(z, self.band[1])

    def __call__(self, ctx):
        w = self.weights.get(ctx.step, 0.0)
        if w <= 0:
            return
        gap = self.target.to(ctx.x0.device) - self.layout(ctx.x0.float())
        if self.basis is not None:                       # only along the latent's top principal directions
            gap = torch.einsum("ck,kfhw->cfhw", self.basis, torch.einsum("ck,cfhw->kfhw", self.basis, gap))
        if self.mask is not None:
            gap = gap * self.mask.to(gap.device)
        self.log.append(dict(step=ctx.step, weight=w, gap_rms=round(float(gap.pow(2).mean().sqrt()), 4)))
        ctx.x0 = ctx.x0 + w * gap.to(ctx.x0.dtype)


class ReframeAt:
    """Camera reframe inside the loop: the state entering step `at` keeps its seed noise and gets
    its signal magnified by a ramp start_scale -> end_scale about `center`. At step 2 the signal is
    ~3% of the state and the noise's layout wins (the model undoes it); from step 3-5 it holds, and
    leaving the noise white avoids the blotches a warped noise field produces."""

    def __init__(self, at, eps, start_scale, end_scale, center=(0.5, 0.5)):
        self.at, self.eps = at, eps
        self.start_scale, self.end_scale, self.center = start_scale, end_scale, center

    def __call__(self, ctx):
        if ctx.step != self.at - 1:
            return
        from freedirector.inference import edits
        if ctx.x_next is None:
            r = ctx.sigma_next / ctx.sigma
            ctx.x_next = r * ctx.x + (1 - r) * ctx.x0
        eps = self.eps.to(ctx.x_next.device)
        x, _ = edits.zoom_state(ctx.x_next.float(), eps, ctx.sigma_next, self.end_scale, self.center, True,
                                self.start_scale)
        ctx.x_next = x.to(ctx.x_next.dtype)


class DefocusGuide:
    """Shallow depth of field from the model's own prediction: at the weighted steps, pull x0
    toward its own blur inside the background mask [F, H, W] (latent grid); subjects stay sharp."""

    def __init__(self, mask, weights, sigma=1.5):
        self.mask = mask.float()[None]
        self.weights = {int(k): float(v) for k, v in weights.items()}
        self.sigma = sigma

    def __call__(self, ctx):
        w = self.weights.get(ctx.step, 0.0)
        if w <= 0:
            return
        m = self.mask.to(ctx.x0.device)
        x0 = ctx.x0.float()
        ctx.x0 = (x0 + w * m * (blur(x0, self.sigma) - x0)).to(ctx.x0.dtype)


class ColorLayoutGuide:
    """At step s: x0 <- x0 + w_s * pinv(A) (blur(C_stage) - (A blur(x0) + b)), with (A, b) a linear
    latent -> RGB probe. Only the coarse colour field follows the stage; the latent directions
    that carry texture stay the model's. (Pulling the whole low band of the latent toward a
    flat-shaded proxy turned the video into a cartoon: blurred latents still encode texture.)
    rgb_stage: the stage's colour on the latent grid [3, F, H, W], 0..1 like the probe."""

    def __init__(self, rgb_stage, a, b, weights, sigma=2.0):
        self.weights = {int(k): float(v) for k, v in weights.items()}
        self.sigma = sigma
        self.a, self.b = a.float(), b.float()
        self.p = torch.linalg.pinv(self.a)
        self.target = blur(rgb_stage.float().to(self.a.device), sigma)
        self.log = []

    def __call__(self, ctx):
        w = self.weights.get(ctx.step, 0.0)
        if w <= 0:
            return
        x0 = blur(ctx.x0.float(), self.sigma)
        rgb = torch.einsum("rc,cfhw->rfhw", self.a, x0) + self.b[:, None, None, None]
        gap = self.target - rgb
        self.log.append(dict(step=ctx.step, weight=w, rgb_gap=round(float(gap.abs().mean()), 4)))
        ctx.x0 = ctx.x0 + w * torch.einsum("cr,rfhw->cfhw", self.p, gap).to(ctx.x0.dtype)


def stage_rgb(rgb, cv):
    """The stage's frames [T, H, W, 3] uint8 at the latent grid and latent-frame times -> [3, F, h, w]
    in 0..1 (the scale of analysis.fit_latent_rgb)."""
    f = cv.latent_frames
    lh, lw = cv.latent_hw
    secs = torch.linspace(0, cv.frames / 24, f)
    frames = (secs * 24).round().long().clamp(max=rgb.shape[0] - 1)
    x = rgb[frames].permute(0, 3, 1, 2).float() / 255.0
    return F.adaptive_avg_pool2d(x, (lh, lw)).permute(1, 0, 2, 3)


def latent_mask(ids, names, cv, objects, dilate=2, share=0.1):
    """Latent-grid mask [F, H, W] of the listed objects (pixels share >= `share`), dilated."""
    f = cv.latent_frames
    lh, lw = cv.latent_hw
    secs = torch.linspace(0, cv.frames / 24, f)
    frames = (secs * 24).round().long().clamp(max=ids.shape[0] - 1)
    m = torch.zeros(f, ids.shape[1], ids.shape[2])
    for name in (o for o in objects if o in names):              # a stage may lack some labels
        m += (ids[frames] == names.index(name)).float()
    m = F.adaptive_avg_pool2d(m[:, None], (lh, lw))[:, 0] >= share
    return F.max_pool2d(m.float()[:, None], 2 * dilate + 1, stride=1, padding=dilate)[:, 0]


def largest_region(mask):
    """Keep, per frame, the largest 4-connected region of a bool mask [F, h, w]."""
    out = torch.zeros_like(mask)
    for f in range(mask.shape[0]):
        m, h, w = mask[f].tolist(), mask.shape[1], mask.shape[2]
        seen, best = set(), []
        for i in range(h):
            for j in range(w):
                if not m[i][j] or (i, j) in seen:
                    continue
                stack, comp = [(i, j)], []
                seen.add((i, j))
                while stack:
                    a, b = stack.pop()
                    comp.append((a, b))
                    for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= c < h and 0 <= d < w and m[c][d] and (c, d) not in seen:
                            seen.add((c, d))
                            stack.append((c, d))
                if len(comp) > len(best):
                    best = comp
        for a, b in best:
            out[f, a, b] = True
    return out


def _box(m):
    """(cy, cx, height) of a [H, W] bool mask, or None."""
    ys, xs = torch.nonzero(m, as_tuple=True)
    if len(ys) < 4:
        return None
    return (ys.float().min() + ys.float().max()) / 2, (xs.float().min() + xs.float().max()) / 2, \
        float(ys.max() - ys.min() + 1)


def _warp(x, src_box, dst_box):
    """Resample x [C, H, W] so the content of src_box lands on dst_box (uniform scale by height)."""
    c, h, w = x.shape
    (sy, sx, sh), (dy, dx, dh) = src_box, dst_box
    s = dh / sh
    ys = torch.arange(h, device=x.device, dtype=torch.float32)
    xs = torch.arange(w, device=x.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(sy + (ys - dy) / s, sx + (xs - dx) / s, indexing="ij")
    grid = torch.stack([gx / (w - 1) * 2 - 1, gy / (h - 1) * 2 - 1], -1)[None]
    return F.grid_sample(x[None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]


def relayout(z, eps, draft, stage, fill):
    """Move every object of a finished draft to where the stage puts it, frame by frame: the draft
    object's box (centre, height) is mapped onto the stage's, its latent AND seed noise move
    together, the vacated background is filled (`fill(z, hole)`), objects are pasted smallest
    (farthest) first. z, eps [C, F, H, W]; draft, stage: {name: [F, H, W] bool} on the latent grid."""
    hole = torch.zeros(z.shape[1:], dtype=torch.bool, device=z.device)
    for m in draft.values():
        hole |= m.to(z.device)
    hole = F.max_pool2d(hole.float()[:, None], 3, stride=1, padding=1)[:, 0] > 0.5
    z2, e2 = fill(z, hole), eps.clone()
    notes = []
    for f in range(z.shape[1]):
        boxes = {n: (_box(draft[n][f]), _box(stage[n][f])) for n in draft}
        order = sorted((n for n, (a, b) in boxes.items() if a and b), key=lambda n: boxes[n][1][2])
        for n in order:
            src, dst = boxes[n]
            m = draft[n][f].float().to(z.device)[None]
            zw = _warp(torch.cat([z[:, f] * m, eps[:, f] * m, m]), src, dst)
            keep = zw[-1:] > 0.5
            c = z.shape[0]
            z2[:, f] = torch.where(keep, zw[:c] / zw[-1:].clamp_min(1e-3), z2[:, f])
            e2[:, f] = torch.where(keep, zw[c:2 * c] / zw[-1:].clamp_min(1e-3), e2[:, f])
        if f % 10 == 0:
            notes.append({n: dict(scale=round(b[1][2] / b[0][2], 2), shift=[round(float(b[1][0] - b[0][0]), 1),
                                                                             round(float(b[1][1] - b[0][1]), 1)])
                          for n, b in boxes.items() if b[0] and b[1]})
    return z2, e2, notes


def token_masks(ids, names, cv, share=0.25):
    """{name: token-grid mask [F, h, w]}: the tokens whose pixels are at least `share` that
    object, at each token frame's time (the worker's time convention)."""
    f, gh, gw = cv.grid
    secs = torch.linspace(0, cv.frames / 24, f)
    frames = (secs * 24).round().long().clamp(max=ids.shape[0] - 1)
    out = {}
    for k, name in enumerate(names):
        m = (ids[frames] == k).float()[:, None]
        out[name] = F.adaptive_avg_pool2d(m, (gh, gw))[:, 0] >= share
    return out
