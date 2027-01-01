# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The background under the camera: how it moves (motion, travel), plates from the frames that show each
place, each frame's hole from its neighbours under a moving camera (seen) and the light that goes with
the camera (exposure, lamp)."""
import numpy as np

from .masks import _at, _cv, _lum, _threads, _warp, grow, identity, spread


def motion(frames, region, avoid=None, model="similarity", reference=None, inset=3):
    """How the pixels of `region` move: per frame a 3x3 matrix taking that frame to the reference frame (the
    middle one by default). Corners tracked from each frame to the one before (Lucas-Kanade) inside the region and
    off `avoid`, a similarity (a rigid object seen from far) or a homography (the background under a moving
    camera) fitted by RANSAC, the steps chained. A frame with too few corners repeats the step before it."""
    cv2 = _cv()
    n, h, w = region.shape
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    clear = region if avoid is None else region & ~grow(avoid, 6)
    vis = grow(clear, -inset)
    step = [np.eye(3)]                                               # step[i]: frame i -> frame i - 1
    for i in range(1, n):
        m = None
        pts = cv2.goodFeaturesToTrack(gray[i], 600, 0.01, 4, mask=vis[i].astype(np.uint8) * 255)
        if pts is not None and len(pts) >= 8:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[i - 1], pts, None, winSize=(21, 21), maxLevel=3)
            ok = st[:, 0] == 1
            p, q = pts[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)
            inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
            inside[inside] &= grow(region[i - 1], 4)[q[inside, 1].astype(int), q[inside, 0].astype(int)]
            if inside.sum() >= 6:
                if model == "homography":
                    m, _ = cv2.findHomography(p[inside], q[inside], cv2.RANSAC, 2.0)
                else:
                    a, _ = cv2.estimateAffinePartial2D(p[inside], q[inside], method=cv2.RANSAC, ransacReprojThreshold=1.5)
                    m = None if a is None else np.vstack([a, [0, 0, 1]])
        step.append(m if m is not None else step[-1].copy())
    chain = [np.eye(3)]                                              # frame i -> frame 0
    for i in range(1, n):
        chain.append(chain[i - 1] @ step[i])
    ref = n // 2 if reference is None else reference
    back = np.linalg.inv(chain[ref])
    return np.stack([back @ c for c in chain])


def travel(camera, w, h):
    """The farthest a frame's corner moves under any of `camera`'s matrices (motion's), in px: how far it moved;
    infinite where a matrix sends a corner to infinity (the max of a NaN would have read as a still camera)."""
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float).T
    moved = [m @ corners for m in camera]
    if any(np.abs(p[2]).min() < 1e-6 for p in moved):
        return float("inf")
    return max(float(np.abs(p[:2] / p[2] - corners[:2]).max()) for p in moved) if moved else 0.0


def plate(frames, covered, camera=None, least=2, share=0.0):
    """The background in the reference frame: per pixel the median over the frames in which nothing of `covered`
    is on it (camera: each frame's matrix to the reference, for a camera that moves; None for a static one).
    Returns (plate float32 [H, W, 3], known bool [H, W]: seen in at least `least` frames, and in at least `share`
    of the frames that look at the place: where something stands nearly all clip long, the two or three frames in
    which its outline slipped do not show the background, they show the thing)."""
    n, h, w = covered.shape
    if camera is None and frames.dtype == np.uint8:
        count = n - covered.sum(axis=0)
        return _median(frames, covered), (count >= least) & (count >= share * n)
    camera = identity(n) if camera is None else camera
    stack = np.full((n, h, w, 3), np.nan, np.float32)
    looks = np.zeros((h, w), np.int32)
    for i in range(n):
        free = _warp(~covered[i], camera[i], (w, h), nearest=True)
        img = _warp(frames[i], camera[i], (w, h))
        np.copyto(stack[i], img, where=free[..., None])
        if share:
            looks += _warp(np.ones((h, w), bool), camera[i], (w, h), nearest=True)
    count = (~np.isnan(stack[..., 0])).sum(0)
    return _median(stack), (count >= least) & (count >= share * looks)


def _median(stack, covered=None, workers=None):
    """Median of visible RGB samples, zero where none exist. Leave the input untouched."""
    n, h, w, channels = stack.shape
    result = np.empty((h, w, channels), np.float32)
    # Sort contiguous time series in small strips. The still-camera path can
    # convert directly from bytes here without a video-sized float stack.
    step = max(1, (4 << 20) // (result.itemsize * w * channels * n))

    def rows(y):
        band = slice(y, y + step)
        data = stack[:, band].transpose(1, 2, 3, 0).astype(np.float32, order="C", copy=True)
        if covered is not None:
            np.copyto(data, np.nan, where=covered[:, band].transpose(1, 2, 0)[:, :, None])
        count = np.count_nonzero(~np.isnan(data), axis=-1, keepdims=True)
        data.sort(axis=-1)  # NaNs sort last, including both middle samples of an empty series.
        low = np.take_along_axis(data, (count - 1) // 2, axis=-1)
        high = np.take_along_axis(data, count // 2, axis=-1)
        result[band] = np.nan_to_num((low + high)[..., 0] * .5)

    _threads(rows, range(0, h, step), workers)
    return result


class _Box:
    """One frame's box around its hole (or its object), and the other frames brought into it: the camera's homography
    first, then the dense flow that measures what the homography leaves. For seen and moving_with."""

    def __init__(self, i, around, gray, free, camera, pad, agree, look):
        cv2 = _cv()
        h, w = around.shape
        x, y, bw, bh = cv2.boundingRect(around.astype(np.uint8))
        self.x0, self.y0 = max(0, x - pad), max(0, y - pad)
        self.cw, self.ch = min(w, x + bw + pad) - self.x0, min(h, y + bh + pad) - self.y0
        self.box = (slice(self.y0, self.y0 + self.ch), slice(self.x0, self.x0 + self.cw))
        self.xs, self.ys = np.meshgrid(np.arange(self.cw, dtype=np.float32), np.arange(self.ch, dtype=np.float32))
        self.here = np.stack([self.xs, self.ys], -1)
        self.corners = (np.array([0, self.cw, 0, self.cw], np.float32), np.array([0, 0, self.ch, self.ch], np.float32))
        self.to_box = np.array([[1, 0, -self.x0], [0, 1, -self.y0], [0, 0, 1.0]]) @ np.linalg.inv(camera[i])
        self.gray, self.free, self.camera, self.agree, self.look = gray, free, camera, agree, look
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)     # one each: frames run in threads
        self.rng = np.random.default_rng(i)

    def at(self, img, x, y):
        return _cv().remap(img, x, y, _cv().INTER_LINEAR)

    def at2(self, f, x, y):
        return np.stack([self.at(f[..., 0], x, y), self.at(f[..., 1], x, y)], -1)

    def onto(self, j):
        """Frame j -> the box, by the camera."""
        return self.to_box @ self.camera[j]

    def visible(self, j, m):
        """Screen donors using just the background mask before resampling their picture."""
        cv2 = _cv()
        return cv2.warpPerspective(self.free[j], m, (self.cw, self.ch), flags=cv2.INTER_NEAREST).astype(bool)

    def forward(self, ga, oka, gb, okb):
        """The dense flow from picture a to picture b (each with where it shows background) and where to trust it:
        where both show background and look alike. Each picture's other
        places are shown the other's pixels first, so an object's own motion does not pull the flow around it."""
        a, b = ga.copy(), gb.copy()
        a[~oka], b[~okb] = gb[~oka], ga[~okb]
        a[~oka & ~okb] = b[~oka & ~okb] = 128
        f = self.dis.calc(a, b, None)
        tx, ty = self.xs + f[..., 0], self.ys + f[..., 1]
        good = oka & (self.at(okb.astype(np.float32), tx, ty) > 0.99)
        good &= np.abs(self.at(gb, tx, ty).astype(np.float32) - ga) < self.look
        return f, good, a, b

    def checked(self, f, good, a, b):
        """Verify the same forward field used for the drift fit by following it back."""
        r = self.dis.calc(b, a, None)
        tx, ty = self.xs + f[..., 0], self.ys + f[..., 1]
        good &= np.hypot(f[..., 0] + self.at(r[..., 0], tx, ty), f[..., 1] + self.at(r[..., 1], tx, ty)) < self.agree
        return f, good

    def drift(self, f, good):
        """The shift, turn and scale most of a flow follows, a 2x3 matrix (None when no fit). Not a homography:
        fitted on one side of a hole, its perspective terms run away across it."""
        cv2 = _cv()
        gy, gx = np.nonzero(good)
        if len(gx) < 50:
            return None
        pick = self.rng.choice(len(gx), min(3000, len(gx)), replace=False)
        p = np.stack([gx[pick], gy[pick]], 1).astype(np.float32)
        return cv2.estimateAffinePartial2D(p, p + f[gy[pick], gx[pick]], method=cv2.RANSAC, ransacReprojThreshold=1.0)[0]

    @staticmethod
    def moved(a, px, py):
        return np.stack([a[0, 0] * px + a[0, 1] * py + a[0, 2], a[1, 0] * px + a[1, 1] * py + a[1, 2]], -1).astype(np.float32)

    def carried(self, f, good):
        """A flow carried into the places it is not trusted in: its drift as fitted, the rest spread."""
        a = self.drift(f, good)
        base = np.zeros_like(f) if a is None else self.moved(a, self.xs, self.ys) - self.here
        return base + spread(f - base, good)

    def measured(self, ga, oka, j, m, okb=None):
        """The flow from picture a (in the box) to frame j brought on by m, and where to trust it. A first reading
        gives the drift; where that is more than half a pixel the flow is read again from there, where it is small
        and read more finely. Also j's background and picture."""
        if okb is None:
            okb = self.visible(j, m)
        gb = _cv().warpPerspective(self.gray[j], m, (self.cw, self.ch))
        forward = self.forward(ga, oka, gb, okb)
        f, good = forward[:2]
        a = self.drift(f, good) if good.sum() >= 200 else None
        if a is not None and np.abs(self.moved(a, *self.corners) - np.stack(self.corners, -1)).max() > 0.5:
            aligned = np.linalg.inv(np.vstack([a, [0, 0, 1]])) @ m
            g2 = _cv().warpPerspective(self.gray[j], aligned, (self.cw, self.ch))
            f2, good2 = self.checked(*self.forward(ga, oka, g2, self.visible(j, aligned)))
            if good2.sum() >= 200:
                return self.moved(a, self.xs + f2[..., 0], self.ys + f2[..., 1]) - self.here, good2, okb, gb
        f, good = self.checked(*forward)
        return f, good, okb, gb

    def sampled(self, frame, m, tx, ty):
        """A frame's colours at the box's places (tx, ty) in the picture m brings on: sampled once, from the frame."""
        cv2, back = _cv(), np.linalg.inv(m)
        d = back[2, 0] * tx + back[2, 1] * ty + back[2, 2]
        sx = ((back[0, 0] * tx + back[0, 1] * ty + back[0, 2]) / d).astype(np.float32)
        sy = ((back[1, 0] * tx + back[1, 1] * ty + back[1, 2]) / d).astype(np.float32)
        return cv2.remap(frame, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def seen(frames, hole, covered, camera=None, out_frames=None, pad=96, margin=6, agree=1.5, look=18.0, least=0.0,
         depth=True, workers=None):
    """Each frame's hole filled from the other frames that show what is behind it, for a camera that moves: per
    frame, not one plate. For a frame i and another frame j (the nearest in time first), j is brought roughly onto
    i by the camera's homography and the dense flow between the two (DIS) measures what the homography leaves:
    the drift of a long chain, parallax, the lens. That flow is kept where both frames show background, look alike
    there and the flow back returns (each frame's covered places are shown the other's pixels first, so the
    object's own motion does not pull the flow around it), and is carried across the hole from its surroundings:
    its shift, turn and scale as fitted, the rest spread.
    depth: what is behind the hole can stand at another depth than what is around it (a pillar before a facade),
    and no flow around the hole says so. A third frame k does: one that shows the same background as j, on the
    other side of frame i in time where there is one. The flow from j to k is measured on that background itself,
    and under a steadily moving camera each of its points is, at frame i, the matching part of the way from its
    place in j to its place in k; what that leaves out is read off around the hole and spread across it.
    Each hole pixel that lands on a background pixel of j takes its colour, sampled once from frame j, so it stays
    sharp. covered: what is not background (the object, what moves with it, movers), camera: each frame's matrix to
    a reference (motion's; None for a static one); least: a frame that shows less than this share of the hole's
    remaining pixels is passed over; workers: frames filled at a time (default up to 16). Returns (fill float32
    [n, H, W, 3], known bool [n, H, W], source int16 [n, H, W]: the frame each pixel came from, -1 for none),
    n = out_frames."""
    cv2 = _cv()
    n_all, h, w = hole.shape
    n = n_all if out_frames is None else out_frames
    camera = identity(n_all) if camera is None else camera
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    wide = grow(covered, margin)
    free = (~wide).astype(np.uint8)
    fill = frames[:n].astype(np.float32)
    known, source = np.zeros((n, h, w), bool), np.full((n, h, w), -1, np.int16)

    def one(i):
        b = _Box(i, hole[i], gray, free, camera, pad, agree, look)
        xs, ys = b.xs, b.ys
        need, gi, oki = hole[i][b.box].copy(), gray[i][b.box], ~wide[i][b.box]
        least_px = max(12, 0.002 * int(need.sum()))
        for j in sorted(range(n_all), key=lambda j: abs(j - i)):
            if j == i:
                continue
            left = int(need.sum())
            if left < 4:
                break
            m = b.onto(j)
            visible = b.visible(j, m)
            want = need & visible
            count = want.sum()
            if count < max(least_px, least * left):
                continue
            f, good, okj, gj = b.measured(gi, oki, j, m, visible)
            if good.sum() < 200:
                continue
            tx = ty = None
            if depth:
                step, d = (1 if j > i else -1), max(abs(j - i), 3)
                best = None
                for k in ([i - step * e for e in (d, 3 * d // 2, 2 * d, 3 * d, 4 * d, 6 * d)]
                          + [j + step * e for e in (d, d // 2, 2 * d, max(2, d // 4))]):
                    if not 0 <= k < n_all or k in (i, j):
                        continue
                    visible = b.visible(k, b.onto(k))
                    share = (want & visible).sum() / count
                    if best is None or share > best[0] + 0.1:
                        best = (share, k, visible)
                    if share > 0.7:
                        break
                if best is not None and best[0] > 0.3:
                    _, k, visible = best
                    g, gok = b.measured(gj, okj, k, b.onto(k), visible)[:2]  # j -> k, on the background itself
                    px, py = xs + f[..., 0], ys + f[..., 1]
                    both = good & (b.at(gok.astype(np.float32), px, py) > 0.99)
                    if both.sum() >= 200:
                        g, part = b.carried(g, gok), (i - j) / (k - j)
                        rest = b.carried(f + part * b.at2(g, px, py), both)
                        tx, ty = xs + rest[..., 0] - part * g[..., 0], ys + rest[..., 1] - part * g[..., 1]
                        for _ in range(4):                                   # the place in j that comes to lie here
                            gq = b.at2(g, tx, ty)
                            tx, ty = xs + rest[..., 0] - part * gq[..., 0], ys + rest[..., 1] - part * gq[..., 1]
            if tx is None:
                f = b.carried(f, good)
                tx, ty = xs + f[..., 0], ys + f[..., 1]
            get = need & (b.at(okj.astype(np.float32), tx, ty) > 0.99)
            if not get.any():
                continue
            fill[i][b.box][get] = b.sampled(frames[j], m, tx, ty)[get]
            source[i][b.box][get] = j
            need &= ~get
        known[i][b.box] = hole[i][b.box] & ~need

    _threads(one, [i for i in range(n) if hole[i].any()], workers)
    return fill, known, source


def exposure(frames, fwd, covered):
    """Each frame's light against the first, per channel, as a log gain [N, 3]: the camera's exposure follows the
    scene, a cloud passes, the sun comes out. Read between neighbouring frames on the background both show (frame
    i + 1 brought onto frame i by the flow; mid-tones only, nothing covered), the median of their log ratio, and
    chained. A piece taken from another frame is multiplied by the difference before it is set in."""
    cv2 = _cv()
    n, h, w = covered.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    step = np.zeros((n, 3))

    def one(i):
        a = frames[i].astype(np.float32)
        b = cv2.remap(frames[i + 1], xs + fwd[i][..., 0], ys + fwd[i][..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        ok = ~grow(covered[i], 8) & ~grow(covered[i + 1], 8)
        lum = _lum(a)
        ok &= (lum > 24) & (lum < 232)
        ok[::2] = False                                              # every other row is plenty
        if ok.sum() < 500:
            return
        step[i + 1] = np.median(np.log(b[ok] + 1) - np.log(a[ok] + 1), 0)

    _threads(one, list(range(n - 1)))
    return np.cumsum(step, 0)


def lamp(frames, fwd, covered, grid=(9, 16), smooth=4.0, light=None, sample=3000, seed=0):
    """The light that goes with the camera, as a log brightness over the picture [H, W] (mean 0): a lamp on the
    camera, its own shade, a vignette, a lamp pool the camera carries. A place lights up as the camera brings it
    nearer the middle of such a pool, so a piece of ground taken from another frame, where it stood elsewhere in
    the picture, is in another light; it is multiplied by the difference of this field between where it stood
    there and where it is set. Read on the background between neighbouring frames (frame i + 1 brought onto
    frame i by the flow: a place's brightness changes by the field's change between its two places, less the
    frame's exposure, `light`: exposure's), on a grid of nodes over the picture held smooth (`smooth`), least
    squares twice, the second time without the places that do not fit (a passer-by, a flow error)."""
    n, h, w = covered.shape
    gh, gw = grid
    rng = np.random.default_rng(seed)
    m = gh * gw
    ys_n, xs_n = (h - 1) / (gh - 1), (w - 1) / (gw - 1)

    def basis(x, y):
        fx, fy = np.clip(x / xs_n, 0, gw - 1 - 1e-6), np.clip(y / ys_n, 0, gh - 1 - 1e-6)
        x0, y0 = fx.astype(int), fy.astype(int)
        ax, ay = fx - x0, fy - y0
        idx = np.stack([y0 * gw + x0, y0 * gw + x0 + 1, (y0 + 1) * gw + x0, (y0 + 1) * gw + x0 + 1], 1)
        wt = np.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay], 1)
        return idx, wt

    rows_i, rows_w, rhs = [], [], []
    for i in range(n - 1):
        ok = ~grow(covered[i], 8)
        gy, gx = np.nonzero(ok)
        if len(gx) < 200:
            continue
        pick = rng.choice(len(gx), min(sample, len(gx)), replace=False)
        x, y = gx[pick].astype(np.float32), gy[pick].astype(np.float32)
        u = fwd[i][gy[pick], gx[pick]]
        x2, y2 = x + u[:, 0], y + u[:, 1]
        inside = (x2 >= 0) & (x2 <= w - 1) & (y2 >= 0) & (y2 <= h - 1)
        inside &= _at(grow(covered[i + 1], 8).astype(np.uint8), x2, y2, nearest=True) == 0
        a = _lum(frames[i][gy[pick], gx[pick]].astype(np.float32))
        b = _lum(_at(frames[i + 1].astype(np.float32), x2, y2))
        inside &= (a > 12) & (a < 240) & (b > 12) & (b < 240)
        if inside.sum() < 50:
            continue
        r = np.log(b + 1) - np.log(a + 1)
        if light is not None:
            r -= float(np.mean(light[i + 1] - light[i]))
        i2, w2 = basis(x2[inside], y2[inside])
        i1, w1 = basis(x[inside], y[inside])
        rows_i.append(np.concatenate([i2, i1], 1))
        rows_w.append(np.concatenate([w2, -w1], 1))
        rhs.append(r[inside])
    if not rhs:
        return np.zeros((h, w), np.float32)
    idx, wts, r = np.concatenate(rows_i), np.concatenate(rows_w), np.concatenate(rhs)
    lap = []                                                         # the grid held smooth
    for y in range(gh):
        for x in range(gw):
            for dy, dx in ((0, 1), (1, 0)):
                if y + dy < gh and x + dx < gw:
                    lap.append((y * gw + x, (y + dy) * gw + x + dx))
    keep = np.ones(len(r), bool)
    sol = np.zeros(m)
    for _ in range(2):
        ata, atb = np.zeros((m, m)), np.zeros(m)
        ii, ww, rr = idx[keep], wts[keep], r[keep]
        for c1 in range(8):
            for c2 in range(8):
                np.add.at(ata, (ii[:, c1], ii[:, c2]), ww[:, c1] * ww[:, c2])
            np.add.at(atb, ii[:, c1], ww[:, c1] * rr)
        scale = smooth * len(rr) / max(len(lap), 1) * 0.01
        for p_, q_ in lap:
            ata[p_, p_] += scale; ata[q_, q_] += scale; ata[p_, q_] -= scale; ata[q_, p_] -= scale
        ata += 1e-6 * np.eye(m) + np.full((m, m), 1.0 / m)           # mean 0
        sol = np.linalg.solve(ata, atb)
        res = r - (wts * sol[idx]).sum(1)
        mad = np.median(np.abs(res - np.median(res))) + 1e-4
        keep = np.abs(res - np.median(res)) < 4 * 1.4826 * mad
    nodes = sol.reshape(gh, gw).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    i_, w_ = basis(xx.ravel(), yy.ravel())
    return (w_ * nodes.ravel()[i_]).sum(1).reshape(h, w).astype(np.float32)


def in_frame(background, known, camera, i):
    """The plate and its known pixels as frame i sees them (camera: each frame's matrix to the plate's frame)."""
    if camera is None:
        return background, known
    h, w = known.shape
    back = np.linalg.inv(camera[i])
    return _warp(background.astype(np.float32, copy=False), back, (w, h)), _warp(known, back, (w, h), nearest=True)
