# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The hole followed along the background's dense flow: the flow between frames, completed through the hole,
each hidden place chained to the frames that show it and set in in the gradient domain (track)."""
from contextlib import nullcontext
import warnings
import numpy as np

from .masks import _at, _cv, _lum, _membrane, _threads, grow
from .plates import exposure, lamp


def flows(frames, model="dis", device=None, batch=8, workers=None):
    """The dense flow between each pair of neighbouring frames, both ways: (forward [N-1, H, W, 2]: frame i -> i + 1,
    backward [N-1, H, W, 2]: frame i + 1 -> i), float32 px. model dis (OpenCV's, on the CPU) or raft (torchvision's
    RAFT on `device`, default cuda when there is one: sharper at a moving edge and steadier on plain
    ground). The flow is measured on the frames as they are, object and all; track completes it where the object
    stands."""
    cv2 = _cv()
    n = len(frames)
    if model == "raft":
        import torch
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = raft_large(weights=Raft_Large_Weights.DEFAULT).eval().to(dev)
        h, w = frames.shape[1:3]
        ph, pw = (-h) % 8, (-w) % 8
        t = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
        fwd, bwd = np.zeros((n - 1, h, w, 2), np.float32), np.zeros((n - 1, h, w, 2), np.float32)
        with torch.no_grad():
            for k in range(0, n - 1, batch):
                e = min(n - 1, k + batch)
                a = t[k:e].to(dev).float() / 127.5 - 1
                b = t[k + 1:e + 1].to(dev).float() / 127.5 - 1
                a = torch.nn.functional.pad(a, (0, pw, 0, ph), mode="replicate")
                b = torch.nn.functional.pad(b, (0, pw, 0, ph), mode="replicate")
                fwd[k:e] = net(a, b)[-1][:, :, :h, :w].permute(0, 2, 3, 1).cpu().numpy()
                bwd[k:e] = net(b, a)[-1][:, :, :h, :w].permute(0, 2, 3, 1).cpu().numpy()
        del net
        return fwd, bwd
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    if n < 2:
        raise ValueError("need at least one array to stack")
    fwd = np.empty((n - 1, *gray[0].shape, 2), np.float32)
    bwd = np.empty_like(fwd)

    def one(i):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        # Keep DIS's initial estimate unchanged. Publish directly into this
        # pair's rows instead of retaining and then stacking a second clip.
        fwd[i] = dis.calc(gray[i], gray[i + 1], None)
        bwd[i] = dis.calc(gray[i + 1], gray[i], None)

    _threads(one, list(range(n - 1)), workers)
    return fwd, bwd


def _completed(f, valid, reach=48, rng=None):
    """A flow field [H, W, 2] known on `valid`, completed elsewhere (where the object stood, where the flow there
    does not return). Per place it is missing, a motion model: the homography the whole picture's background
    follows (a camera turning, or moving over one ground plane: right across a wide hole) or an affine motion
    (shift, turn, scale, shear) fitted on a ring of `reach` px round the place, whichever fits that ring better;
    then what the flow on the ring leaves of it, carried smoothly in from the ring (a smooth change of depth). The
    ring alone is read for that rest: a value from far off says nothing of the place."""
    cv2 = _cv()
    gap = ~valid
    if not gap.any():
        return f
    if valid.sum() < 50:
        return np.zeros_like(f)
    rng = np.random.default_rng(0) if rng is None else rng
    h, w = valid.shape
    out = f.copy()

    def fit(mask, affine, x0=0, y0=0):
        # Same raster order and random sample, only expand coordinates for the sampled pixels.
        points = np.flatnonzero(mask)
        pick = rng.choice(len(points), min(5000, len(points)), replace=False)
        gy, gx = np.divmod(points[pick], mask.shape[1])
        gx += x0
        gy += y0
        p = np.stack([gx, gy], 1).astype(np.float32)
        q = p + f[gy, gx]
        if affine:
            m = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=1.0)[0]
            return None if m is None else np.vstack([m, [0, 0, 1.0]])
        return cv2.findHomography(p, q, cv2.RANSAC, 1.0)[0] if len(p) >= 8 else None

    def field(m, x0, y0, cw, ch):
        xs = np.arange(x0, x0 + cw, dtype=np.float64)[None, :]
        ys = np.arange(y0, y0 + ch, dtype=np.float64)[:, None]
        d = m[2, 0] * xs + m[2, 1] * ys + m[2, 2]
        d = np.where(np.abs(d) < 1e-6, 1e-6, d)
        return np.stack([(m[0, 0] * xs + m[0, 1] * ys + m[0, 2]) / d - xs,
                         (m[1, 0] * xs + m[1, 1] * ys + m[1, 2]) / d - ys], -1).astype(np.float32)

    whole = fit(valid, False)
    count, labels = cv2.connectedComponents(grow(gap, reach // 2).view(np.uint8))
    for c in range(1, count):
        part = labels == c
        # The ellipse hits all four axial extremes. Its bounding box is the padded
        # component box, including when clipped at the frame edge.
        x, y, bw, bh = cv2.boundingRect(part.view(np.uint8))
        pad = reach + 2
        box = np.s_[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad]
        part = part[box]
        ring = grow(part, reach) & valid[box]
        if np.count_nonzero(ring) < 50:
            continue
        x, y = box[1].start, box[0].start
        bh, bw = ring.shape
        fb = f[box]
        best = None
        for m in (whole, fit(ring, True, x, y)):
            if m is None:
                continue
            base = field(m, x, y, bw, bh)
            miss = float(np.median(np.hypot(*(fb - base)[ring].T)))
            if best is None or miss < best[0]:
                best = (miss, base)
        base = np.zeros_like(fb) if best is None else best[1]
        rest = _membrane(np.where(ring[..., None], fb - base, 0), ring, rounds=24)
        put = part & gap[box]
        np.copyto(out[box], base + rest, where=put[..., None], casting="unsafe")
    return out.astype(np.float32, copy=False)


def donor_exclusion(foreground, fwd, bwd, reach):
    """Block foreground donors for up to reach frames either way within one shot.

    Transport the last observed mask with the original flow. A transported pixel can
    exclude a background sample but cannot preserve any pixels in the output.
    """
    cv2 = _cv()
    n, h, w = foreground.shape
    blocked = foreground.copy()
    if not reach or n < 2 or not blocked.any():
        return blocked
    grid = np.moveaxis(np.indices((h, w), dtype=np.float32)[::-1], 0, -1)
    for order, field in ((range(n), bwd), (reversed(range(n)), fwd)):
        remaining = np.zeros((h, w), np.float32)
        previous = None
        for i in order:
            if previous is not None:
                coords = grid + field[min(i, previous)]
                remaining = cv2.remap(remaining, coords, None, cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT)
                remaining -= 1
                blocked[i] |= remaining > 0
            remaining[foreground[i]] = min(reach, n) + 1
            previous = i
    return blocked


def completed_flows(fwd, bwd, covered, margin=4, agree=1.0, carry=True):
    """The neighbour flows (flows') with the object's motion taken out: in each frame the flow is dropped where
    something covered stands (grown by `margin`), where it lands on something covered in the other frame, and where
    the flow back does not return within `agree` px (and 5 % of its length), and is completed there. carry: a place
    hidden in this frame was mostly in view a frame or a few before (the object moves over it, or the camera brings
    it under the object), where its own motion was measured: that motion is carried along to it, frame by frame
    (forward flows from the start of the clip, backward ones from its end), and what the motion of the background
    round the hole has changed since (the camera speeding up, turning) is added, smooth. A pole behind the object
    keeps its own speed though the wall round the hole moves at another. What was never in view takes the
    completion from the background round it (_completed). Returns (forward, backward), the same shapes."""
    cv2 = _cv()
    n1, h, w = fwd.shape[:3]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wide = grow(covered, margin)
    out_f, out_b = np.empty_like(fwd), np.empty_like(bwd)
    carry = carry and n1 >= 2
    ok_f = np.empty((n1, h, w), bool) if carry else None
    ok_b = np.empty_like(ok_f) if carry else None

    def one(i):
        for f, r, a, b, out, oks in ((fwd[i], bwd[i], i, i + 1, out_f, ok_f), (bwd[i], fwd[i], i + 1, i, out_b, ok_b)):
            tx, ty = xs + f[..., 0], ys + f[..., 1]
            back = cv2.remap(r, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ok = np.hypot(f[..., 0] + back[..., 0], f[..., 1] + back[..., 1]) < agree + 0.05 * np.hypot(f[..., 0], f[..., 1])
            lands = cv2.remap(wide[b].view(np.uint8), tx, ty, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            ok &= ~wide[a] & (lands == 0) & (tx >= 0) & (tx <= w - 1) & (ty >= 0) & (ty <= h - 1)
            out[i] = _completed(f, ok, rng=np.random.default_rng(i))
            if carry:
                oks[i] = ok

    _threads(one, list(range(n1)))
    if not carry:
        return out_f, out_b
    del wide
    for flow, oks, link, order in ((out_f, ok_f, out_b, range(1, n1)), (out_b, ok_b, out_f, range(n1 - 2, -1, -1))):
        for i in order:
            k = i - 1 if flow is out_f else i + 1                    # the pair before (forward) or after (backward)
            gap = ~oks[i]
            if not gap.any():
                continue
            # where each place of this pair's first frame was in the first frame of pair k
            step = link[i - 1] if flow is out_f else link[i + 1]
            # forward: frame i -> i-1 is out_b[i-1] at frame i; backward: frame i+1 -> i+2 is out_f[i+1] at frame i+1
            qx, qy = xs + step[..., 0], ys + step[..., 1]
            then = cv2.remap(flow[k], qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            known = cv2.remap(oks[k].view(np.uint8), qx, qy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
            use = gap & known
            if not use.any():
                continue
            ring = oks[i] & grow(gap, 32)
            if ring.sum() < 50:
                continue
            change = _membrane(np.where(ring[..., None], flow[i] - then, 0), ring, 16)   # the camera's change since
            np.copyto(flow[i], then + change, where=use[..., None])
            # This slice is only read as the previous pair after this iteration.
            oks[i] |= use
    return out_f, out_b


def _bytes(mask):
    """OpenCV tests these samples for zero. A boolean mask already has one byte per pixel."""
    return mask.view(np.uint8) if mask.dtype == bool else mask.astype(np.uint8, copy=False)


def _rgb(frame, x, y, gradients=False):
    """Sample float RGB, converting just the donor window for byte frames.

    Include the four neighbours and their bilinear taps. Shift *after* adding
    each offset in frame coordinates so remap rounds even half-steps identically.
    """
    h, w = frame.shape[:2]
    x0 = y0 = 0
    if frame.dtype == np.uint8 and x.size:
        xlo, xhi, ylo, yhi = x.min(), x.max(), y.min(), y.max()
        if 0 <= xlo <= xhi < w and 0 <= ylo <= yhi < h:
            x0, y0 = max(0, int(xlo) - 1), max(0, int(ylo) - 1)
            frame = frame[y0:int(yhi) + 3, x0:int(xhi) + 3]
    src = frame.astype(np.float32, copy=False)

    def sample(px, py):
        if x0:
            px = px.astype(np.float32, copy=False) - x0
        if y0:
            py = py.astype(np.float32, copy=False) - y0
        return _at(src, px, py)

    c = sample(x, y)
    if not gradients:
        return c
    d = np.empty((len(c), 4, 3), np.float32)
    for j, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        np.subtract(c, sample(x + dx, y + dy), out=d[:, j])
    return c, d


def settled(fill, frames, hole, stop, fwd, bwd, span=2, workers=None, *, inplace=False):
    """The fills of neighbouring frames held together along the background's motion: each hole pixel takes the
    median of itself and of the same place in the `span` frames before and after, found by the completed neighbour
    flows (fwd, bwd) chained a frame at a time; in a frame where that place is out of the hole and shows no covered
    thing (`stop`) the frame's own pixel stands, else that frame's fill. Unlike a median of the frames at the same
    pixel (steady's) it does not blur a background that moves: a fill that jumps in one frame (another source frame
    won there) is outvoted by its neighbours, and a moving texture stays sharp. With inplace, publish just the
    selected pixels back into a separate fill buffer after all workers have sampled it."""
    n, h, w = hole.shape
    out = fill if inplace else fill.copy()

    def one(i):
        ys, xs = np.nonzero(hole[i])
        cands = [fill[i][ys, xs]]
        for e in (1, -1):
            px, py = xs.astype(np.float32), ys.astype(np.float32)
            ok = np.ones(len(xs), bool)
            t = i
            for _ in range(span):
                if not 0 <= t + e < min(n, len(fwd) + 1):
                    break
                u = _at(fwd[t] if e > 0 else bwd[t - 1], px, py)
                px, py, t = px + u[:, 0], py + u[:, 1], t + e
                ok &= (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
                inh = _at(_bytes(hole[t]), px, py, nearest=True) > 0
                bad = ~inh & (_at(_bytes(stop[t]), px, py, nearest=True) > 0)
                src = _at(fill[t], px, py).astype(np.result_type(fill.dtype, np.float32), copy=False)
                visible = ok & ~inh & ~bad
                if visible.any():
                    src[visible] = _rgb(frames[t], px[visible], py[visible])
                src[~ok | bad] = np.nan
                cands.append(src)
        c = np.stack(cands, 0)
        del cands
        lum = np.where(np.isnan(c).any(-1), np.nan, c.mean(-1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(lum, 0)
        pick = np.nanargmin(np.where(np.isnan(lum), np.inf, np.abs(lum - med[None])), 0)
        pixels = c[pick, np.arange(len(xs))]
        if inplace:
            return pixels
        out[i][ys, xs] = pixels

    todo = [i for i in range(n) if hole[i].any()]
    selected = _threads(one, todo, workers)
    if inplace:
        for i, pixels in zip(todo, selected):
            out[i][hole[i].astype(bool, copy=False)] = pixels
    return out


def _landing(ret, blocked, ox, oy, nx, ny, u, free, agree):
    """Refine only the points landing on visible ground, by the return flow."""
    h, w = blocked.shape
    start_x, start_y = ox[free], oy[free]
    fx, fy = guess_x, guess_y = nx[free], ny[free]
    for _ in range(4):
        v = _at(ret, fx, fy)
        fx = np.clip(start_x - v[:, 0], 0, w - 1)
        fy = np.clip(start_y - v[:, 1], 0, h - 1)
    v = _at(ret, fx, fy)
    sure = np.hypot(fx + v[:, 0] - start_x, fy + v[:, 1] - start_y) < 0.5
    sure &= np.hypot(fx - guess_x, fy - guess_y) < agree + 0.25 * np.hypot(u[free, 0], u[free, 1])
    sure &= _at(blocked, fx, fy, nearest=True) == 0
    nx[free] = np.where(sure, fx, guess_x)
    ny[free] = np.where(sure, fy, guess_y)
    return sure


def _chain(frames, stop, fwd, bwd, i, xs, ys, step, reach, agree, finds=1, spacing=4, blind=None):
    """The hole's pixels (xs, ys) of frame i followed along the completed flow, frame by frame in direction `step`,
    until each lands on a place no covered thing stands on (`stop`) in some frame, and on, up to `finds` such
    places at least `spacing` frames apart (more than one witness: a shade or a passer-by that one frame shows
    there is outvoted). For each find: the colour there, its four differences with the next pixel right, left,
    down and up (the texture's gradient, for the gradient-domain fusion), and how many frames away it was found.
    The step that brings a pixel out from under the object is taken by the flow measured on the side it lands
    on (the place that frame's flow brings back onto it), not by the completed one it leaves: what was guessed
    does not decide where the pixel lands. A pixel that the flow there does not bring back within `agree` px (and
    a quarter of the step: something else hides that place in that frame) is no longer followed; its first such
    landing is kept as a stand-in, used where nothing else is found. A pixel that leaves the picture, or that has
    been carried more than `blind` steps by completed flow alone (under the object: each such step adds the
    completion's error, and after many of them it lands on something else, a facade for the road), is not found
    that way. Returns (colour [K, finds, 3], diffs [K, finds, 4, 3], frames away [K, finds]: 0 for none, the
    place found [K, finds, 2]: x, y) for the finds, and (colour [K, 3], diffs [K, 4, 3], frames away [K], place
    [K, 2]) for the stand-ins."""
    n, h, w = stop.shape
    k = len(xs)
    ox, oy = xs.astype(np.float32), ys.astype(np.float32)
    idx = np.arange(k)
    colour, diff = np.zeros((k, finds, 3), np.float32), np.zeros((k, finds, 4, 3), np.float32)
    dist, got = np.zeros((k, finds), np.int32), np.zeros(k, np.int32)
    where = np.zeros((k, finds, 2), np.float32)
    colour2, diff2, dist2 = np.zeros((k, 3), np.float32), np.zeros((k, 4, 3), np.float32), np.zeros(k, np.int32)
    where2 = np.zeros((k, 2), np.float32)
    last = np.full(k, -10 ** 6, np.int64)
    dark = np.zeros(k, np.int32) if blind is not None else None
    t = i
    while len(idx) and 0 <= t + step < n and abs(t + step - i) <= reach:
        go = fwd[t] if step > 0 else bwd[t - 1]                     # t -> t + step
        ret = bwd[t] if step > 0 else fwd[t - 1]                    # t + step -> t
        u = _at(go, ox, oy)
        nx, ny = ox + u[:, 0], oy + u[:, 1]
        inside = (nx >= 0) & (nx <= w - 1) & (ny >= 0) & (ny <= h - 1)
        t += step
        blocked = _bytes(stop[t])
        free = inside & (_at(blocked, nx, ny, nearest=True) == 0)
        alive = inside
        pos = np.flatnonzero(free)
        if len(pos):
            sure = _landing(ret, blocked, ox, oy, nx, ny, u, pos, agree)
            candidates = idx[pos]
            land = sure & (np.abs(t - last[candidates]) >= spacing)
            hidden = ~sure & (got[candidates] == 0) & (dist2[candidates] == 0)
            for sel, second in ((land, False), (hidden, True)):
                if not sel.any():
                    continue
                take = pos[sel]
                j, lx, ly = idx[take], nx[take], ny[take]
                c, d = _rgb(frames[t], lx, ly, gradients=True)
                if second:
                    colour2[j], diff2[j], dist2[j], where2[j] = c, d, abs(t - i), np.stack([lx, ly], 1)
                else:
                    slot = got[j]
                    colour[j, slot], diff[j, slot], dist[j, slot] = c, d, abs(t - i)
                    where[j, slot] = np.stack([lx, ly], 1)
                    got[j] += 1
                    last[j] = t
            alive[pos] = sure & (got[candidates] < finds)
        if blind is not None:
            dark[idx[~free]] += 1
            alive &= dark[idx] <= blind
        if not alive.all():
            idx, nx, ny = idx[alive], nx[alive], ny[alive]
        ox, oy = nx.astype(np.float32, copy=False), ny.astype(np.float32, copy=False)
    return (colour, diff, dist, where), (colour2, diff2, dist2, where2)


def _steps(fwd, bwd, stop, i, px, py, step, reach, agree, blind=None):
    """The points (px, py) of frame i (float32 [K]) carried along the completed flow, frame after frame in
    direction `step`: yields (t, px, py, alive, free) for each frame t reached, `free` where the point lands on no
    covered thing in t. Each step that brings a point out from under the object is taken by the flow measured
    where it lands (the place that frame's flow brings back onto it, _chain's way); a point the flow there does not
    bring back is hidden by something else in that frame and is followed no further, nor is one that leaves the
    picture or has been carried more than `blind` steps under the object."""
    n, h, w = stop.shape
    px, py = px.astype(np.float32), py.astype(np.float32)
    alive = np.ones(len(px), bool)
    dark = np.zeros(len(px), np.int32)
    t = i
    while alive.any() and 0 <= t + step < n and abs(t + step - i) <= reach:
        idx = np.nonzero(alive)[0]
        go = fwd[t] if step > 0 else bwd[t - 1]
        ret = bwd[t] if step > 0 else fwd[t - 1]
        ox, oy = px[idx], py[idx]
        u = _at(go, ox, oy)
        nx, ny = ox + u[:, 0], oy + u[:, 1]
        inside = (nx >= 0) & (nx <= w - 1) & (ny >= 0) & (ny <= h - 1)
        t += step
        blocked = _bytes(stop[t])
        free = inside & (_at(blocked, nx, ny, nearest=True) == 0)
        sure = np.zeros(len(idx), bool)
        if free.any():
            sure[free] = _landing(ret, blocked, ox, oy, nx, ny, u, free, agree)
        dead = ~inside | (free & ~sure)
        if blind is not None:
            dark[idx[~free]] += 1
            dead |= dark[idx] > blind
        alive[idx[dead]] = False
        px[idx], py[idx] = nx, ny
        out = np.zeros(len(px), bool)
        out[idx] = free & sure
        yield t, px, py, alive.copy(), out


def _drift(frame_i, frame_t, qx, qy, usable, inside, most=6.0):
    """What the flow carried over many frames is off by, read round the hole and carried smoothly across it: frame
    t brought onto frame i's crop at the places (qx, qy) [h, w] the flow gives, and the small flow (OpenCV DIS)
    from frame i's crop to it measured where both show the background (`usable`, the ring round the hole); inside
    the hole (`inside`) it is not measured but taken smooth from the ring. Returns the corrected places (qx, qy):
    frame i's pixel x is frame t's place at x + drift(x). A ring too small or a measure that does not hold (more
    than `most` px) leaves the places as they are."""
    cv2 = _cv()
    if usable.sum() < 150:
        return qx, qy
    warped = cv2.remap(frame_t, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.cvtColor(np.ascontiguousarray(frame_i), cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    a = np.where(inside | ~usable, b, a)                              # nothing of the object to pull the measure
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    d = dis.calc(a, b, None)
    good = usable & (np.hypot(d[..., 0], d[..., 1]) < most)
    if good.sum() < 150:
        return qx, qy
    d = _membrane(np.where(good[..., None], d, 0), good, 24)
    h, w = qx.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + d[..., 0], gy + d[..., 1]
    return (cv2.remap(qx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
            cv2.remap(qy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))


def _aligned(frames, stop, fwd, bwd, i, xs, ys, step, reach, agree, finds=1, spacing=4, blind=None, pad=24,
             hole_i=None):
    """_chain's finds, with what the flow carried over many frames is off by taken out: every pixel of a box round
    the hole (the hole's pixels xs, ys and a `pad` px ring round them) is carried along the completed flow
    (_steps); each hole pixel's finds are the first `finds` frames, `spacing` apart, in which it lands on the
    background. Then, for each frame something was found in, that frame is brought onto this one by the carried
    places of the whole box, the ring round the hole (which both frames show) is matched (_drift) and the hole's
    places are corrected by the ring's misfit carried smoothly across: small errors of a flow chained over tens of
    frames (a window doubled, a kerb stepped at the hole's edge) are measured where the truth is seen, not
    guessed. Returns what _chain does, without stand-ins (zeros)."""
    n, h, w = stop.shape
    k = len(xs)
    x0, y0 = max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0)
    x1, y1 = min(int(xs.max()) + pad + 1, w), min(int(ys.max()) + pad + 1, h)
    bh, bw = y1 - y0, x1 - x0
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    gx, gy = gx.ravel(), gy.ravel()
    mine = (ys - y0) * bw + (xs - x0)                                # the hole pixels' places in the box
    want = np.zeros(bh * bw, bool)
    want[mine] = True
    got, last = np.zeros(bh * bw, np.int32), np.full(bh * bw, -10 ** 6, np.int64)
    colour, diff = np.zeros((k, finds, 3), np.float32), np.zeros((k, finds, 4, 3), np.float32)
    dist, where = np.zeros((k, finds), np.int32), np.zeros((k, finds, 2), np.float32)
    back = np.full(bh * bw, -1, np.int64)
    back[mine] = np.arange(k)
    inside = np.zeros((bh, bw), bool)
    inside.flat[mine] = True
    if hole_i is not None:
        inside |= hole_i[y0:y1, x0:x1]
    ring = ~grow(inside | stop[i][y0:y1, x0:x1], 2)
    # The drift correction belongs only to the current donor. Read its
    # samples immediately, leaving the carried coordinates untouched.
    for t, px, py, alive, free in _steps(fwd, bwd, stop, i, gx, gy, step, reach, agree, blind):
        land = free & want & (got < finds) & (np.abs(t - last) >= spacing)
        if land.any():
            j = np.nonzero(land)[0]
            slot = got[j]
            got[j] += 1
            last[j] = t
            qx, qy = px.reshape(bh, bw), py.reshape(bh, bw)
            usable = free.reshape(bh, bw) & ring
            qx, qy = _drift(frames[i][y0:y1, x0:x1], frames[t], qx, qy, usable, inside)
            lx, ly = qx.ravel()[j], qy.ravel()[j]
            c, d = _rgb(frames[t], lx, ly, gradients=True)
            r = back[j]
            colour[r, slot], diff[r, slot], dist[r, slot] = c, d, abs(t - i)
            where[r, slot] = np.stack([lx, ly], 1)
        if not (alive & want & (got < finds)).any():
            break
    none = (np.zeros((k, 3), np.float32), np.zeros((k, 4, 3), np.float32), np.zeros(k, np.int32),
            np.zeros((k, 2), np.float32))
    return (colour, diff, dist, where), none


def _poisson(guess, diffs, inside, iters=400, tol=1e-3, anchor=None, weight=0.0):
    """The colours [h, w, 3] on `inside` whose differences with their four neighbours are, as near as can be, the
    `diffs` [h, w, 4, 3] (right, left, down, up; the colour of a neighbour outside `inside` is fixed): a
    gradient-domain fill, so pieces taken from different frames, in different light, meet without a seam and the
    whole takes the light of the frame round it. anchor [h, w, 3], weight: each colour is also held to the anchor
    with this weight (per pixel or one for all; a screened fill: one wrong edge among the differences then shifts
    its own neighbourhood, not the level of everything beyond it). Solved by conjugate gradients from `guess`."""
    h, w = inside.shape
    ys, xs = np.nonzero(inside)
    m = len(ys)
    index = np.full((h, w), -1, np.int64)
    index[ys, xs] = np.arange(m)
    nb = np.full((4, m), m, np.intp)                                 # m: no unknown there (a zero row)
    rhs = np.zeros((m, 3), np.float64)
    deg = np.zeros(m, np.float64)
    opposite = (1, 0, 3, 2)
    for d, (ox, oy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        qx, qy = xs + ox, ys + oy
        there = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
        q = np.full(m, -1, np.int64)
        q[there] = index[qy[there], qx[there]]
        mine = diffs[ys, xs, d].astype(np.float64)
        both = q >= 0
        g = mine.copy()
        g[both] = 0.5 * (mine[both] - diffs[ys[both] + oy, xs[both] + ox, opposite[d]])
        fixed = there & ~both
        rhs[there] += g[there]
        rhs[fixed] += guess[qy[fixed], qx[fixed]]
        deg += there
        nb[d, both] = q[both]
    if anchor is not None:
        wt = (np.broadcast_to(np.asarray(weight, np.float64), (h, w)))[ys, xs]
        rhs += wt[:, None] * anchor[ys, xs]
        deg = deg + wt
    deg = np.maximum(deg, 1e-3)

    # Keep the sentinel outside the active search direction. Gather one direction at
    # a time, in the original right/left/down/up order, into reusable RGB rows.
    # All indices are in [0, m]; mode='clip' avoids take's buffered 'raise' output.
    padded = np.zeros((m + 1, 3), np.float64)
    p = padded[:m]
    ap, work = np.empty_like(p), np.empty_like(p)

    def apply():
        np.take(padded, nb[0], axis=0, mode="clip", out=ap)
        for neighbours in nb[1:]:
            np.take(padded, neighbours, axis=0, mode="clip", out=work)
            np.add(ap, work, out=ap)
        np.multiply(deg[:, None], p, out=work)
        np.subtract(work, ap, out=ap)

    x = guess[ys, xs].astype(np.float64)
    p[:] = x
    apply()
    r = rhs - ap
    p[:] = r
    rr = (r * r).sum(0)
    stop = tol * tol * max(float((rhs * rhs).sum()), 1.0)
    for _ in range(iters):
        if rr.sum() <= stop:
            break
        apply()
        alpha = rr / np.maximum(np.multiply(p, ap, out=work).sum(0), 1e-12)
        x += np.multiply(alpha, p, out=work)
        r -= np.multiply(alpha, ap, out=work)
        new = np.multiply(r, r, out=work).sum(0)
        np.multiply(new / np.maximum(rr, 1e-12), p, out=work)
        np.add(r, work, out=p)
        rr = new
    out = guess.astype(np.float32)
    out[ys, xs] = x
    return out


def track(frames, hole, covered=None, fwd=None, bwd=None, model="dis", out_frames=None, margin=2, agree=1.5,
          reach=None, gradient=0.001, band=4, exposed=True, lit=True, carry=False, complete=True, finds=1, spacing=4,
          clash=24.0, blind=None, aligned=False, settle=0, workers=None, *, profile=nullcontext):
    """Each frame's hole filled with what is behind the object, carried in from the other frames along the
    background's own motion. The flow between neighbouring frames (flows') is measured, dropped where the object
    stands and completed there (completed_flows: the homography of the whole background or the affine motion of
    the ring round the hole, whichever fits the ring, and the ring's smooth rest; with `carry` the motion each
    hidden place had when it was in view): the motion of the hidden place is known before any pixel is moved, so what
    comes in lands where it belongs (no doubled windows, bent poles or stepped kerbs from a flow pulled by the
    object). Each hole pixel is then followed frame by frame forward and backward along that flow until it lands
    on background in some frame (_chain: the last step by the flow measured where it lands; something else hiding
    the place there does not count; `finds` such places per direction, `spacing` frames apart; at most `blind`
    steps under the object, default any). The finds are fused robustly: the one the others agree with most
    (weighted by how near in time each is), and those within `clash` grey levels of it, blended by nearness. A
    place is followed along the same motion in every frame, so the fill of neighbouring frames comes from the same
    pixels of the same source frames and does not jump. Each find is set to this frame's light first: its
    frame's exposure (`exposed`: exposure') and, with `lit`, the light the camera carries over the picture
    (lamp': a lamp on the camera, a vignette), and what the `band` px round the hole still differ by from their
    own finds is carried smoothly across the hole. With `gradient` (> 0), the fill is then set in in the
    gradient domain: its texture (each pixel's differences with its neighbours, as its own source frame shows
    them) is kept and its colours are held to the finds with this small weight, so finds from different frames
    meet without a seam and the fill takes the light of the frame round the hole; what no frame shows is a smooth
    fill there. covered: what is not background (default the hole), margin: px it is grown by where a pixel may
    land; reach: frames followed at most (default the clip). fwd/bwd: the neighbour flows, if made already
    (flows'). aligned: each find's place corrected by what the chained flow is off by on the ring round the hole
    (_aligned). settle: the fills of that many frames before and after held together along the background's motion
    (settled'). Returns (fill float32 [n, H, W, 3], known bool [n, H, W], source int16 [n, H, W]: the frame the
    nearest find came from, -1 for none), n = out_frames."""
    cv2 = _cv()
    n_all, h, w = hole.shape
    n = n_all if out_frames is None else out_frames
    covered = hole if covered is None else covered | hole
    if fwd is None:
        with profile("track_flow"):
            fwd, bwd = flows(frames, model)
    if complete:
        with profile("track_complete"):
            fwd, bwd = completed_flows(fwd, bwd, covered, carry=carry)
    with profile("track_exposure"):
        light = exposure(frames, fwd, covered) if exposed else None
    with profile("track_lamp"):
        pool = lamp(frames, fwd, covered, light=light) if lit else None
    with profile("track_setup"):
        stop = grow(covered, margin)
        reach = n_all if reach is None else reach
        fill = frames[:n].astype(np.float32)
        known, source = np.zeros((n, h, w), bool), np.full((n, h, w), -1, np.int16)

    def one(i):
        x, y, bw, bh = cv2.boundingRect(_bytes(hole[i]))
        pad = band + 2
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        x, y = max(0, x - pad), max(0, y - pad)
        c = np.s_[y:y1, x:x1]
        inside = hole[i][c]
        around = grow(inside, band) & ~inside if band else np.zeros_like(inside)
        cy, cx = np.nonzero(inside | around)
        ys, xs = cy + y, cx + x
        find = (lambda e: _aligned(frames, stop, fwd, bwd, i, xs, ys, e, reach, agree, finds, spacing, blind,
                                   hole_i=hole[i])) if aligned else \
            (lambda e: _chain(frames, stop, fwd, bwd, i, xs, ys, e, reach, agree, finds, spacing, blind))
        (ca, da, ta, pa), sa = find(1)
        (cb, db, tb, pb), sb = find(-1)
        cols = np.concatenate([ca, cb], 1)                           # [K, M, 3]: every find, forward then backward
        difs = np.concatenate([da, db], 1)
        away = np.concatenate([ta, tb], 1)
        when = np.concatenate([i + ta, i - tb], 1)
        place = np.concatenate([pa, pb], 1)
        del ca, cb, da, db, ta, tb, pa, pb
        for (c2, d2, t2, p2), e in ((sa, 1), (sb, -1)):              # nothing found either way: the stand-in
            alone = ~(away > 0).any(1) & (t2 > 0)
            cols[alone, 0], difs[alone, 0], away[alone, 0] = c2[alone], d2[alone], t2[alone]
            when[alone, 0], place[alone, 0] = i + e * t2[alone], p2[alone]
        del sa, sb, c2, d2, t2, p2
        if light is not None or pool is not None:
            g = np.zeros(cols.shape, np.float32)
        if light is not None:                                        # each find in this frame's exposure
            g += (light[i][None, None] - light[np.clip(when, 0, n_all - 1)]).astype(np.float32)
        if pool is not None:                                         # and in the light the camera carries, here
            here = pool[ys, xs][:, None] - _at(pool, place[..., 0].ravel(), place[..., 1].ravel()).reshape(place.shape[:2])
            g += here[..., None]
        if light is not None or pool is not None:
            np.exp(g, out=g)
            cols *= g
            difs *= g[:, :, None]
            del g
        has = away > 0
        wt = np.where(has, 1.0 / np.maximum(away, 1), 0.0)
        # the find the others agree with most (each counted by its weight, a big difference capped), and the
        # finds that agree with it, blended by how near in time they are
        apart = np.minimum(np.abs(cols[:, :, None] - cols[:, None]).mean(-1), 60.0)     # [K, M, M]
        score = (apart * wt[:, None, :]).sum(-1) + np.where(has, 0.0, 1e9)
        best = np.argmin(score, 1)
        mid = np.take_along_axis(cols, best[:, None, None], 1)
        wt = wt * (np.abs(cols - mid).mean(-1) <= clash)
        wt = wt / np.maximum(wt.sum(1, keepdims=True), 1e-9)
        ok = has.any(1)
        fused = (wt[..., None] * cols).sum(1)
        if gradient:
            fused_d = (wt[..., None, None] * difs).sum(1)
        nearest = np.where(has, away, 10 ** 6).argmin(1)
        del cols, difs, place, apart, score, wt
        col = np.zeros((*inside.shape, 3), np.float32)
        col[cy[ok], cx[ok]] = fused[ok]
        have = np.zeros(inside.shape, bool)
        have[cy, cx] = ok
        own = frames[i][c].astype(np.float32, copy=False)
        # the other light: what the band differs by from its finds, evened along it, carried across the hole
        ring = around & have
        if ring.sum() >= 16:
            d = np.where(ring[..., None], own - col, 0)
            lum = _lum(d)
            lvl = lum[ring]
            mid = float(np.median(lvl))
            ring &= np.abs(lum - mid) <= max(4.5 * float(np.median(np.abs(lvl - mid))), 10.0)
        if ring.sum() >= 16:
            r = ring.astype(np.float32)
            wr = cv2.GaussianBlur(r, (0, 0), 3.0)
            d = cv2.GaussianBlur(np.where(ring[..., None], own - col, 0), (0, 0), 3.0) / np.maximum(wr, 1e-3)[..., None]
            col = col + _membrane(d, ring, 8)
        got = inside & have
        known[i][c] |= got
        src = np.where(ok, np.take_along_axis(when, nearest[:, None], 1)[:, 0], -1).astype(np.int16)
        inh = inside[cy, cx]
        source[i][ys[inh], xs[inh]] = src[inh]
        if not gradient:
            fill[i][c][got] = col[got]
            return
        smooth = _membrane(np.where(inside[..., None], 0, own), ~inside, 8)
        anchor = np.where(got[..., None], col, smooth)
        dd = np.zeros((*inside.shape, 4, 3), np.float32)
        use = ok & inh
        dd[cy[use], cx[use]] = fused_d[use]
        del fused_d
        start = np.where(inside[..., None], anchor, own)
        solved = _poisson(start, dd, inside, anchor=anchor, weight=np.where(got, gradient, 0.0))
        fill[i][c][inside] = np.clip(solved, 0, 255)[inside]

    # Wall time around the joined pool. Frame workers run chain, fusion and
    # Poisson concurrently, so their individual durations cannot be added.
    with profile("track_frames"):
        _threads(one, [i for i in range(n) if hole[i].any()], workers)
    if settle:
        with profile("track_settle"):
            fill = settled(fill, frames, hole[:n], stop, fwd, bwd, settle, workers, inplace=True)
    return fill, known, source
