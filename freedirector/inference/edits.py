# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Edit operations on a denoising trajectory (freedirector.inference.sampler.Result).

Masks live on the token grid [F, h, w] (one token per 2x2 latent patch); `to_latent` makes
them [F, H, W] for latent arithmetic. Every operation is a hook for sampler.sample or a
function that produces the state a branch starts from.
"""
import functools
import math

import torch
import torch.nn.functional as F

from freedirector.inference import attention
from freedirector.inference.sampler import noised, signal


# ---- masks ------------------------------------------------------------------------------

def map_grid(record, cv, steps=None):
    """A Record's mean attention map as [F, h, w], averaged over `steps` (default all)."""
    f, h, w = cv.grid
    steps = sorted(record.sums) if steps is None else list(steps)
    return torch.stack([record.map(s) for s in steps]).mean(0).reshape(f, h, w)


def threshold_mask(heat, frac=0.5, dilate=1, temporal=1):
    """Binary mask from a map: per frame, tokens above `frac` of that frame's (smoothed)
    maximum; then dilated spatially by `dilate` tokens and temporally by `temporal` frames."""
    heat = heat.float()
    smooth = F.avg_pool2d(heat[:, None], 3, stride=1, padding=1)[:, 0]
    peak = smooth.flatten(1).amax(1).clamp_min(1e-8)[:, None, None]
    mask = smooth >= frac * peak
    return dilate_mask(mask, dilate, temporal)


def dilate_mask(mask, spatial=1, temporal=0):
    m = mask.float()[None, None]
    k_t, k_s = 2 * temporal + 1, 2 * spatial + 1
    if k_t > 1 or k_s > 1:
        m = F.max_pool3d(m, (k_t, k_s, k_s), stride=1, padding=(temporal, spatial, spatial))
    return m[0, 0] > 0.5


def bbox_mask(mask):
    """Each frame of a [F, h, w] mask filled out to its cells' bounding rectangle (an empty frame stays empty)."""
    def span(on):                              # [F, n]: True from each row's first True to its last
        idx = torch.arange(on.shape[1], device=on.device)
        first = torch.where(on, idx, on.shape[1]).amin(1, keepdim=True)
        last = torch.where(on, idx, -1).amax(1, keepdim=True)
        return (idx >= first) & (idx <= last)
    m = mask.bool()
    return span(m.any(2))[:, :, None] & span(m.any(1))[:, None, :]


def to_latent(mask, cv):
    """[F, h, w] token mask -> [F, H, W] latent mask (float)."""
    return mask.float().repeat_interleave(2, 1).repeat_interleave(2, 2)


def soften(mask_latent, radius=1):
    """Feather a [F, H, W] latent mask spatially (box blur), keeping 1 inside."""
    if radius <= 0:
        return mask_latent
    k = 2 * radius + 1
    m = F.avg_pool2d(mask_latent[:, None], k, stride=1, padding=radius)[:, 0]
    return torch.maximum(m, mask_latent)


def box_mask(cv, boxes):
    """Token mask from per-frame boxes in normalized coords: boxes(f) -> (x0, y0, x1, y1)."""
    f, h, w = cv.grid
    mask = torch.zeros(f, h, w, dtype=torch.bool)
    for t in range(f):
        x0, y0, x1, y1 = boxes(t)
        mask[t, max(0, math.floor(y0 * h)):min(h, math.ceil(y1 * h)),
             max(0, math.floor(x0 * w)):min(w, math.ceil(x1 * w))] = True
    return mask


# ---- branching and blending ---------------------------------------------------------------

def branch_state(src, step):
    """The source states entering `step` (x, xa), to start a branch from."""
    s = {s["step"]: s for s in src.states}[step]
    return s["x"].float(), s["xa"].float()


def margin_weight(weights, step):
    """A margin's edit weight at `step`: one number for every step, or {step: weight} with the steps not
    listed held (0)."""
    if isinstance(weights, dict):
        return float(weights.get(str(step), weights.get(step, 0.0)))
    return float(weights)


def margin_peak(weights):
    """A margin's largest edit weight over the steps."""
    return max(map(float, weights.values()), default=0.0) if isinstance(weights, dict) else float(weights)


class Blend:
    """Keep the source outside `keep` (latent mask [F, H, W], 1 = editable): after each
    step j < `until`, x_{j+1} = M * x_edit + (1 - M) * x_src_{j+1}. The final steps from
    `until` on run unblended so the model can harmonise the seam. The source's states are
    looked up by step number; its video is the state entering src.stop (if it has none, the end of
    its grid: src.steps, 8 for a VDN-H3 take).
    With `plate` = (clean latent, noise, cells [F, H, W] bool) the held part of `cells` follows
    noised(plate, noise, sigma_{j+1}) instead of the source: the spot a subject left, held to the
    take's own background. With `band` = (cells [F, H, W], weights) a margin around the region joins M
    with its step's weight (margin_weight): 1 re-renders it with the region, 0 holds it, a weight between
    blends the edit with the source there."""

    def __init__(self, src, editable, until=8, final_video=None, plate=None, band=None):
        self.src, self.until = src, until
        self.editable = editable
        self.final_video = final_video
        self.plate = plate
        self.band = band
        self.states = {s["step"]: s for s in src.states}
        self.video_step = getattr(src, "stop", None) or getattr(src, "steps", 8)

    def __call__(self, ctx):
        if ctx.step >= self.until:
            return
        m = self.editable.to(ctx.x.device)
        if self.band is not None:
            m = m + margin_weight(self.band[1], ctx.step) * self.band[0].to(ctx.x.device)
        m = m[None]
        r = ctx.sigma_next / ctx.sigma
        x_next = r * ctx.x + (1 - r) * ctx.x0
        nxt = ctx.step + 1
        if nxt in self.states:
            src_next = self.states[nxt]["x"].float().to(ctx.x.device)
        elif nxt == self.video_step:
            src_next = self.src.video.to(ctx.x.device)
        else:
            raise ValueError(f"the source kept no state entering step {nxt} (it kept {sorted(self.states)})")
        if self.plate is not None:
            plate, noise, cells = self.plate
            src_next = torch.where(cells.to(ctx.x.device)[None], noised(plate, noise, ctx.sigma_next), src_next)
        ctx.x_next = m * x_next + (1 - m) * src_next


class Session:
    """Several edits in one run. Edit i re-renders its region (latent weights [F, H, W]) from its entry step
    starts[i] on; until then the region is held on the source like the rest of the frame, so at its entry it
    holds the source's state, and the edit's state ops (`enter[step]`: callables (x, eps, sigma) -> (x, eps))
    change it there as a branch from that step would. bands[i] is the edit's margin (cells, weights as
    Blend's band) or None. `eps` is the run's noise as the ops leave it. A replayed edit (index in `replayed`)
    is not re-rendered: `replay` = (the states by step and the video of the run a resume continues, cells
    [F, H, W] bool) holds its cells on that run, where no re-rendered edit takes them; `replay_eps` = [(step,
    cells, noise)] gives a replayed edit's cells that run's noise from the step it entered there, as its states
    have it from then on."""

    def __init__(self, src, regions, starts, enter, eps, bands=None, guides=None, refines=None):
        self.src, self.regions, self.starts, self.enter, self.eps = src, regions, starts, enter, eps
        self.bands = bands or [None] * len(regions)
        self.guides = guides or {}            # edit index -> callable(step, x0) -> x0, once the edit has entered
        self.refines = refines or {}          # step -> callable(session, ctx): sets edits' regions and bands anew
        self.plates = []                      # (plate, noise, held cells) an edit's plate fill holds from its entry on
        self.replayed, self.replay, self.replay_eps = set(), None, []
        self.states = {s["step"]: s for s in src.states}
        self.video_step = getattr(src, "stop", None) or getattr(src, "steps", 8)

    def editable(self, step):
        """The regions (and margins) of the re-rendered edits that have entered by `step`, as one weight map (None:
        none has)."""
        live = [r if b is None else torch.maximum(r, margin_weight(b[1], step) * b[0].to(r.device))
                for i, (r, s, b) in enumerate(zip(self.regions, self.starts, self.bands))
                if s <= step and i not in self.replayed]
        return None if not live else functools.reduce(torch.maximum, live)

    def __call__(self, ctx):
        nxt = ctx.step + 1
        if nxt in self.states:
            src_next = self.states[nxt]["x"].float().to(ctx.x.device)
        elif nxt == self.video_step:
            src_next = self.src.video.to(ctx.x.device)
        else:
            raise ValueError(f"the source kept no state entering step {nxt} (it kept {sorted(self.states)})")
        if ctx.step in self.refines:          # before this step's update: cells a region drops follow the source
            self.refines[ctx.step](self, ctx)
        for i, guide in self.guides.items():
            if self.starts[i] <= ctx.step:
                ctx.x0 = guide(ctx.step, ctx.x0)
        m = self.editable(ctx.step)
        if self.replay is not None:
            states, video, cells = self.replay
            run_next = (states[nxt]["x"] if nxt in states else video).float().to(ctx.x.device)
            cells = cells.to(ctx.x.device) if m is None else cells.to(ctx.x.device) & (m <= 0)
            src_next = torch.where(cells[None], run_next, src_next)
        for plate, noise, held in self.plates:   # held cells follow their plate as the rest follows the source
            held = held.to(ctx.x.device)
            src_next = torch.where(held[None], noised(plate, noise, ctx.sigma_next), src_next)
            m = None if m is None else m * (~held).float()
        r = ctx.sigma_next / ctx.sigma
        x_next = src_next if m is None else m[None] * (r * ctx.x + (1 - r) * ctx.x0) + (1 - m[None]) * src_next
        for op in self.enter.get(nxt, []):
            x_next, self.eps = op(x_next, self.eps, ctx.sigma_next)
        for step, cells, noise in self.replay_eps:
            if step == nxt:
                self.eps = torch.where(cells.to(self.eps.device)[None], noise.to(self.eps.device), self.eps)
        ctx.x_next = x_next


class CoarseLock:
    """Hold the coarse picture of an edit from a step on: at step `at` the prediction's low frequencies (a
    (2 blur + 1)^2 latent-cell mean) are kept; at later steps the prediction inside the edit's region (`region()`,
    its weights at that step) is its own detail on the kept coarse picture. Once a middle step shows the edit as
    meant, the object cannot turn back into what the take's other shots show (the toy into the monster)."""

    def __init__(self, region, at, blur=2):
        self.region, self.at, self.blur, self.low = region, at, blur, None

    def __call__(self, step, x0):
        if step == self.at:
            self.low = lowpass(x0, self.blur)
        elif step > self.at and self.low is not None:
            m = self.region().to(x0.device)[None]
            x0 = x0 + m * (self.low - lowpass(x0, self.blur))
        return x0


def blur_inside(m, inside, blur, scale=None):
    """A signal [C, F, H, W] with its cells under `inside` [F, H, W] replaced by their spatial mean: over
    (2 blur + 1)^2 cells, or with `scale`, per frame a radius of that fraction of the object's width there (at least
    `blur`), so an object's shape goes at any size (a 7-cell mean kept a close-up head's open jaw, e12)."""
    out = m.clone()
    for f in range(m.shape[1]):
        cells = inside[f]
        if not bool(cells.any()):
            continue
        r = blur
        if scale:
            cols = cells.any(0).nonzero()
            r = max(blur, round(scale * int(cols[-1] - cols[0] + 1)))
        low = lowpass(m[:, f:f + 1], r)
        out[:, f] = torch.where(cells[None], low[:, 0], m[:, f])
    return out


def lowpass(x, blur):
    """A latent [C, F, H, W]'s spatial low frequencies: each cell the mean of its (2 blur + 1)^2 neighbourhood."""
    k = 2 * blur + 1
    return F.avg_pool2d(x.permute(1, 0, 2, 3), k, stride=1, padding=blur, count_include_pad=False).permute(1, 0, 2, 3)


def ramp_band(cells, width):
    """A margin of `width` latent cells round bool cells [F, H, W]: the weight falls linearly from the cells' edge
    to 0 at the band's outer edge (float [F, H, W], 0 on the cells themselves)."""
    band = torch.zeros(cells.shape, dtype=torch.float32, device=cells.device)
    inner = cells
    for k in range(1, width + 1):
        outer = dilate_mask(cells, k)
        band[outer & ~inner] = 1 - k / (width + 1)
        inner = outer
    return band


class Chain:
    def __init__(self, *hooks):
        self.hooks = [h for h in hooks if h is not None]

    def __call__(self, ctx):
        for h in self.hooks:
            h(ctx)


# ---- latent surgery -----------------------------------------------------------------------

CHUNK = 5   # latent frames per VAE chunk of 17 video frames: its first latent frame encodes one, the others four


def background_fill(m, subject):
    """Estimate what lies under the subject: per location, the mean over frames where the
    location is not covered, taken apart for the first latent frame of each VAE chunk (its
    latents differ from the others', so one mean for both decodes to a flash at every chunk
    start); a location with no free frame of one kind takes the mean of all its free frames,
    and locations covered in every frame get a harmonic fill from their surroundings.
    m: [C, F, H, W]; subject: [F, H, W] bool (latent grid)."""
    first = torch.zeros(m.shape[1], dtype=torch.bool, device=m.device)
    first[::CHUNK] = True
    free = (~subject).float()[None]

    def mean(frames):
        n = free[:, frames].sum(1, keepdim=True)
        return (m[:, frames] * free[:, frames]).sum(1, keepdim=True) / n.clamp_min(1), n

    (a, na), (b, nb) = mean(first), mean(~first)
    both = (a * na + b * nb) / (na + nb).clamp_min(1)
    fill = torch.where(first[None, :, None, None], torch.where(na > 0, a, both), torch.where(nb > 0, b, both))
    hole = (na + nb)[0, 0] == 0
    if bool(hole.any()):
        fill = harmonic_fill(torch.where(hole, 0.0, fill), hole)
    return fill


def background_change(z, subject):
    """How far a take's background drifts: per location outside the subject (one cell and one frame
    wider), the mean absolute difference of its means over the first and the last third of the latent
    frames after the first, over its mean absolute spatial spread; the median over locations, so people
    or leaves moving in a few places don't count. z: [C, F, H, W]; subject: [F, H, W] bool."""
    w = (~dilate_mask(subject, 1, 1)).float()[None]
    n = (z.shape[1] - 1) // 3

    def mean(frames):
        return (z[:, frames] * w[:, frames]).sum(1) / w[:, frames].sum(1).clamp_min(1), w[0, frames].sum(0) > 0

    first, seen_first = mean(slice(1, 1 + n))
    last, seen_last = mean(slice(z.shape[1] - n, z.shape[1]))
    spread = (z - z.mean((2, 3), keepdim=True)).abs().mean((0, 1))
    r = ((first - last).abs().mean(0) / spread.clamp_min(1e-6))[seen_first & seen_last]
    return r.median().item() if r.numel() else float("inf")


def harmonic_fill(x, hole, iters=200):
    """Fill hole [H, W] in x [C, F, H, W] by repeated neighbour averaging (Jacobi)."""
    y = x.clone()
    known = (~hole).float()[None, None]
    y = y * known
    for _ in range(iters):
        avg = F.avg_pool2d(y.flatten(0, 1)[:, None], 3, stride=1, padding=1)[:, 0].view_as(y)
        y = torch.where(hole[None, None], avg, x)
    return y


def translate(x, mask, shift):
    """Move the masked content of every latent frame by shift(f) = (dy, dx) latent pixels.
    x: [C, F, H, W]; mask: [F, H, W] bool. Returns (moved content, moved mask)."""
    out = torch.zeros_like(x)
    moved = torch.zeros_like(mask)
    for f in range(x.shape[1]):
        dy, dx = (int(round(v)) for v in shift(f))
        out[:, f] = torch.roll(x[:, f] * mask[f], shifts=(dy, dx), dims=(1, 2))
        moved[f] = torch.roll(mask[f], shifts=(dy, dx), dims=(0, 1))
        # torch.roll wraps around; drop what wrapped
        if dy > 0:
            moved[f, :dy] = False
        elif dy < 0:
            moved[f, dy:] = False
        if dx > 0:
            moved[f, :, :dx] = False
        elif dx < 0:
            moved[f, :, dx:] = False
    return out * moved[None], moved


def trail(mask, frames):
    """A [F, h, w] mask joined to its own path behind it: in each frame, the cells it covers when shifted back by up
    to `frames` times its centre's step from the frame before (averaged over three frames), every cell of the way,
    so smoke or a flame follows the object, a turning or swinging one's too. A step from or to an empty frame, or
    longer than a quarter of the frame (a cut), counts as none."""
    m = mask.bool()
    f, h, w = m.shape
    area = m.flatten(1).sum(1).float()
    centre = torch.stack([(m * torch.arange(n, dtype=torch.float32).view(*shape)).flatten(1).sum(1)
                          for n, shape in ((h, (1, h, 1)), (w, (1, 1, w)))], 1) / area.clamp(min=1)[:, None]
    step = torch.zeros(f, 2)
    step[1:] = centre[1:] - centre[:-1]
    step[1:][(area[1:] == 0) | (area[:-1] == 0)] = 0
    step[(step[:, 0].abs() > h / 4) | (step[:, 1].abs() > w / 4)] = 0
    step = F.avg_pool1d(step.T[None], 3, stride=1, padding=1, count_include_pad=False)[0].T
    n = max(1, math.ceil(frames * float(step.abs().max())))
    out = m.clone()
    for j in range(1, n + 1):
        out |= translate(m.float()[None], m, lambda t: (-frames * j / n * step[t]).tolist())[1]
    return out


def move_subject(x, eps, sigma, subject, shift):
    """Latent surgery on a state x = (1 - sigma) m + sigma eps: the subject's signal AND its
    seed noise move together (so the same details re-form at the new place); the vacated
    area gets the background estimate and its original noise."""
    m = signal(x, eps, sigma)
    bg = background_fill(m, subject)
    m_base = torch.where(subject[None], bg, m)
    m_moved, moved = translate(m, subject, shift)
    e_moved, _ = translate(eps, subject, shift)
    m_new = torch.where(moved[None], m_moved, m_base)
    e_new = torch.where(moved[None], e_moved, eps)
    return noised(m_new, e_new, sigma), e_new, moved


def warp_frames(x, theta, mode="bilinear", padding="zeros"):
    """Per-frame affine resampling of [C, F, H, W]; theta [F, 2, 3] maps output to input coords
    (normalised, align_corners=False)."""
    c, f, h, w = x.shape
    grid = F.affine_grid(theta, (f, c, h, w), align_corners=False)
    y = F.grid_sample(x.permute(1, 0, 2, 3), grid, mode=mode, padding_mode=padding, align_corners=False)
    return y.permute(1, 0, 2, 3)


def subject_theta(mask, dx, dy, scale):
    """Per-frame theta that scales each frame's subject about its box centre and shifts it by
    (dx, dy) fractions of the frame; frames without the subject get the identity."""
    f = mask.shape[0]
    theta = torch.zeros(f, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    for t in range(f):
        ys, xs = torch.nonzero(mask[t], as_tuple=True)
        if len(ys) == 0:
            continue
        cx = ((xs.min() + xs.max() + 1).float() / mask.shape[2]) - 1          # box centre in -1..1
        cy = ((ys.min() + ys.max() + 1).float() / mask.shape[1]) - 1
        s = scale(t) if callable(scale) else scale
        ddx, ddy = (dx(t), dy(t)) if callable(dx) else (dx, dy)
        theta[t, 0, 0] = theta[t, 1, 1] = 1 / s
        theta[t, 0, 2] = cx - (cx + 2 * ddx) / s
        theta[t, 1, 2] = cy - (cy + 2 * ddy) / s
    return theta


def transform_subject(x, eps, sigma, subject, theta, fill):
    """Move / scale a subject inside a state x = (1 - sigma) m + sigma eps: its signal (bilinear)
    and its seed noise (nearest, so it stays Gaussian) are resampled together by theta; the area
    it leaves gets fill(m, hole) as signal and keeps its own noise. subject [F, H, W] bool."""
    m = signal(x, eps, sigma)
    sub = subject.float()[None].to(x.device)
    th = theta.to(x.device)
    m_moved = warp_frames(m * sub, th)
    cover = warp_frames(sub, th)
    e_moved = warp_frames(eps * sub, th, mode="nearest")
    inside = cover > 0.5
    m_base = fill(m, subject.to(x.device))
    m_new = torch.where(inside, m_moved / cover.clamp_min(1e-3), m_base)
    e_new = torch.where(inside, e_moved, eps)
    return noised(m_new, e_new, sigma), e_new, inside[0]


def warp_state(x, theta, padding="reflection"):
    """Warp a whole state (signal and noise together, as CamTrol rearranges noisy latents): the
    layout is carried by the noise at early steps, so moving only the signal is undone by the
    model. Bilinear resampling shrinks the noise variance; each channel-frame keeps its std."""
    y = warp_frames(x, theta, mode="bilinear", padding=padding)
    s0 = x.flatten(2).std(2)[..., None, None]
    s1 = y.flatten(2).std(2)[..., None, None].clamp_min(1e-6)
    return y * (s0 / s1)


def reframe_state(x, eps, sigma, start_scale, end_scale, center=(0.5, 0.5)):
    """Camera reframe of a whole state: magnification ramp start_scale -> end_scale about center."""
    c, f, h, w = x.shape
    s = start_scale + (end_scale - start_scale) * torch.linspace(0, 1, f)
    cx, cy = 2 * center[0] - 1, 2 * center[1] - 1
    theta = torch.zeros(f, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = 1 / s
    theta[:, 0, 2] = cx * (1 - 1 / s)
    theta[:, 1, 2] = cy * (1 - 1 / s)
    th = theta.to(x.device)
    return warp_state(x, th), warp_frames(eps, th, mode="nearest", padding="reflection")


def move_state(x, eps, sigma, subject, theta, fill, fresh):
    """Move / scale a subject's whole noisy latent (signal + noise) by theta; the area it leaves
    gets the filled background signal with the op's noise `fresh` (the take's own, or a seed's draw)."""
    m = signal(x, eps, sigma)
    sub = subject.float()[None].to(x.device)
    th = theta.to(x.device)
    moved = warp_frames(x * sub, th)
    cover = warp_frames(sub, th)
    inside = cover > 0.5
    moved = moved / cover.clamp_min(1e-3)
    ref = x[sub.expand_as(x) > 0.5].std() if bool(subject.any()) else x.std()
    got = moved[inside.expand_as(moved)].std() if bool(inside.any()) else ref
    moved = moved * (ref / got.clamp_min(1e-6))
    vacated = noised(fill(m, subject.to(x.device)), fresh, sigma)
    old = sub > 0.5
    x_new = torch.where(inside, moved, torch.where(old, vacated, x))
    e_new = torch.where(inside, warp_frames(eps * sub, th, mode="nearest"), torch.where(old, fresh, eps))
    return x_new, e_new


def remove_subject(x, eps, sigma, subject, fill, fresh):
    """Replace a subject by background in a state: filled signal under it with the op's noise `fresh` (the take's
    own, or a seed's draw), the rest of the state untouched. Returns the state and its noise."""
    m = signal(x, eps, sigma)
    hole = subject.to(x.device)[None]
    return torch.where(hole, noised(fill(m, subject.to(x.device)), fresh, sigma), x), torch.where(hole, fresh, eps)


def retime_plan(subject):
    """Where a subject goes when it replays its own path backwards: {frame f: (frame g, x0, x1)} with g = a + b - f
    over the frames a..b that show it, and x0..x1 the columns it spans in g. In f it takes the place it had in g,
    turned round about its own centre (those columns reversed). subject: [F, H, W] bool, on any grid."""
    has = subject.flatten(1).any(1).nonzero().squeeze(1).tolist()
    if not has:
        return {}
    a, b = has[0], has[-1]
    plan = {}
    for f in range(a, b + 1):
        cols = subject[a + b - f].any(0).nonzero().squeeze(1)
        if len(cols):
            plan[f] = (a + b - f, int(cols.min()), int(cols.max()))
    return plan


def retime_mask(subject):
    """The cells a subject covers after retime_plan, [F, H, W] bool (its own inverse: twice gives it back)."""
    new = torch.zeros_like(subject)
    for f, (g, x0, x1) in retime_plan(subject).items():
        new[f][:, x0:x1 + 1] = subject[g][:, x0:x1 + 1].flip(-1)
    return new


def retime_subject(x, eps, sigma, subject, plate, fresh):
    """A subject's direction reversed in a state x = (1 - sigma) m + sigma eps by replaying its path backwards
    (retime_plan): its old cells get the background `plate` under the op's noise `fresh` (the take's own, or a seed's
    draw), then frame f gets the subject of frame g, signal and noise together, in g's place and turned round. A
    mirror puts the subject of the same frame on the other side of the frame, where the scene's perspective may want
    another size (a car that grows as it nears the camera is large on the far side: the model redraws it small and it
    is gone before the edge); here every place and size is one the take already shows (retime_mask's cells).
    Returns (x, eps)."""
    subject = subject.to(x.device).bool()
    out = torch.where(subject[None], noised(plate, fresh, sigma), x)
    out_eps = torch.where(subject[None], fresh, eps)
    for f, (g, x0, x1) in retime_plan(subject).items():
        cols = slice(x0, x1 + 1)
        m = subject[g][:, cols].flip(-1)
        out[:, f][:, :, cols] = torch.where(m[None], x[:, g][:, :, cols].flip(-1), out[:, f][:, :, cols])
        out_eps[:, f][:, :, cols] = torch.where(m[None], eps[:, g][:, :, cols].flip(-1), out_eps[:, f][:, :, cols])
    return out, out_eps


def keep_low(own, fresh, cutoff):
    """`fresh` noise with `own`'s spatial frequencies below `cutoff` (a fraction of the latent grid's
    Nyquist frequency), per channel and latent frame: the take's coarse noise, which sets where a subject
    is and how it moves, with fresh detail. Each frequency comes from one of two white noises, so the
    result is white noise of the same variance."""
    h, w = own.shape[-2:]
    fy = torch.fft.fftfreq(h, device=own.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=own.device)[None]
    low = 2 * torch.sqrt(fy ** 2 + fx ** 2) < cutoff
    spec = torch.where(low, torch.fft.rfft2(own.float()), torch.fft.rfft2(fresh.float()))
    return torch.fft.irfft2(spec, s=(h, w)).to(fresh.dtype)


def zoom_state(x, eps, sigma, end_scale, center=(0.5, 0.5), keep_noise=True, start_scale=1.0):
    """Camera reframe on a state: frame t's signal is magnified by a linear ramp from start_scale to
    end_scale about `center` (below 1 = wider; the model re-renders the new borders); the seed
    noise is kept as is (keep_noise) or resampled with it (nearest)."""
    c, f, h, w = x.shape
    m = signal(x, eps, sigma)
    s = start_scale + (end_scale - start_scale) * torch.linspace(0, 1, f)
    cx, cy = 2 * center[0] - 1, 2 * center[1] - 1
    theta = torch.zeros(f, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = 1 / s
    theta[:, 0, 2] = cx * (1 - 1 / s)
    theta[:, 1, 2] = cy * (1 - 1 / s)
    th = theta.to(x.device)
    m2 = warp_frames(m, th, padding="border")
    e2 = eps if keep_noise else warp_frames(eps, th, mode="nearest", padding="border")
    return noised(m2, e2, sigma), e2


# ---- attention steering -------------------------------------------------------------------

def region_bias(rows, region, inside=2.0, outside=0.0, steps=None, layers=None):
    """Steer where the phrase `rows` is read: logit bias `inside` for video queries in the
    token mask `region` [F, h, w] and `outside` elsewhere (0 by default: a negative value also
    pushes the phrase out of the rest of the frame, strongly: exp(-4) is 1/55)."""
    qb = torch.where(region.flatten(), torch.tensor(inside), torch.tensor(outside)).float()
    return attention.Bias(rows, qb, steps=steps, layers=layers)


def reweight(rows, weight, steps=None, layers=None, region=None):
    """Multiply the attention to `rows` by `weight` (everywhere, or only inside `region`)."""
    b = math.log(weight)
    if region is None:
        return attention.Bias(rows, b, steps=steps, layers=layers)
    qb = torch.where(region.flatten(), torch.tensor(b), torch.tensor(0.0)).float()
    return attention.Bias(rows, qb, steps=steps, layers=layers)
