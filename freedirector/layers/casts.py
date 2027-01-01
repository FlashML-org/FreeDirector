"""A subject's shadow or reflection found, judged against the subject and the camera, and lifted or filled."""
import numpy as np

from .masks import _cv, _kernel, _lum, _warp, down, grow, identity, soft
from .plates import _median, in_frame


def cast(frames, subject, background, known, camera=None, how="both", dark=0.8, differ=18.0, reach=64, join=10,
         slack=None, avoid=None, seen=None, trust=0.08, most=4.0, large=0.75, sure=None, local=False):
    """What a subject casts on the scene, bool [N, H, W]: its shadow on the ground, its reflection in water or on a
    floor, and what it carries that the tracker left out (a racket). No tracker follows a shadow (it is not an
    object), but the plate shows each place without it. In every frame the plate is brought to the frame and to its
    exposure (the median ratio of the two away from the subject); the pixels darker than `dark` times the plate
    (how = "darker": a shadow) or further than `differ` from it in CIELAB (how = "differs": a reflection, a
    racket) are candidates, with their fainter edges (halfway to the plate), and the ones joined to the subject
    (within `join` px of its outline, or on `seen`) and no further than `reach` px along the candidates from
    there are its cast: a plate that is a little off (ripples, a camera that is not quite followed) lights up in
    patches that run into each other, and the cast is not allowed to run away along them. avoid: other things'
    pixels, never part of it.
    seen: a second reading, the detector's pixels of the subject's "shadow" or "reflection" (joined's), which are
    part of the cast in every frame, and clear candidates for the plate's reading (so the soft end of a shadow the
    detector outlined comes with it); a piece of it larger than `large` times the subject is refused where the
    plate knows the place and does not show it. The plate is only as good as the camera's motion is known: a frame in which
    more than `trust` of the pixels away from the subject are candidates that are not its cast, or the cast comes
    out more than `most` times the subject's size, has no plate to speak of, and only `seen` counts there (its
    pieces up to `most` times the subject). sure: pixels of `seen` that are the subject's cast for certain (a shade
    that moves over the ground with it, stays'): never refused for their size and not counted against `most`, and
    kept where the plate is not used. local: under a camera that moves, where the plate (one picture in the
    reference frame) does not reach round the subject (a long pan leaves it beyond the plate's canvas near the
    clip's ends), a local plate is built in the frame's own search box from the frames within a second and a half,
    each brought on by the camera and, for a shadow, by the dense flow off what is covered (the brighter of them,
    the 80th percentile, so a shadow that moves slowly is not in it). Returns
    (cast, off): off [N] is that share per frame (`trust` or more: the plate was not used)."""
    cv2 = _cv()
    if how not in ("darker", "differs", "both"):
        raise ValueError(f"how {how!r}: darker, differs or both")
    n, h, w = subject.shape
    slack = (0 if camera is None else 4) if slack is None else slack
    out, off, held = np.zeros((n, h, w), bool), np.zeros(n, np.float32), {}
    for i in range(n):
        if not subject[i].any():
            continue
        bg, kn = in_frame(background, known, camera, i)
        near = cv2.distanceTransform((~subject[i]).astype(np.uint8), cv2.DIST_L2, 3) <= max(320, reach + 64)
        if seen is not None and seen[i].any():
            near |= grow(seen[i], reach + 8)
        x, y, bw, bh = cv2.boundingRect(near.astype(np.uint8))
        s = np.s_[y:y + bh, x:x + bw]
        # compared at half size (a shadow has no fine detail, and the plate's is not to be trusted)
        hw = (max(bw // 2, 1), max(bh // 2, 1))
        half = lambda m: cv2.resize(m.astype(np.uint8), hw, interpolation=cv2.INTER_NEAREST).astype(bool)
        f = cv2.GaussianBlur(cv2.resize(frames[i][s], hw, interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1.0)
        b = cv2.resize(np.ascontiguousarray(bg[s], np.float32), hw, interpolation=cv2.INTER_AREA)
        sub = subject[i][s]
        if local:
            kn2 = half(kn[s])
            if camera is not None:
                if "cover" not in held:                              # what no local plate is made from
                    held["cover"] = grow(subject, 12) | (grow(seen, 6) if seen is not None else False)
                b, kn2 = _local_plate(frames, held["cover"], camera, how, i, s, hw, b, kn2, half(near[s] & ~sub))
            ok = cv2.resize(kn2.astype(np.uint8), (bw, bh), interpolation=cv2.INTER_NEAREST).astype(bool)
            ok &= near[s] & ~sub
        else:
            ok = kn[s] & near[s] & ~sub
        if avoid is not None:
            ok &= ~avoid[i][s]
        b = cv2.GaussianBlur(b, (0, 0), 1.0)
        sub2, ok2 = half(sub), half(ok)
        lf, lb = _lum(f), np.maximum(_lum(b), 4.0)
        far = ok2 & ~grow(sub2, 12)
        gain = float(np.median((lf / lb)[far])) if far.sum() > 50 else 1.0
        strong, weak = np.zeros(sub2.shape, bool), np.zeros(sub2.shape, bool)
        # the plate sits a few px off under a moving camera (one homography for a scene with depth), so a pixel is
        # compared with every plate pixel within `slack` px: darker than the darkest of them, far from all of them
        r2 = slack // 2
        if how in ("darker", "both"):
            r = lf / ((cv2.erode(lb, _kernel(r2)) if r2 else lb) * gain)
            strong |= r < dark
            weak |= r < (1 + dark) / 2
        if how in ("differs", "both"):
            la = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
            lc = cv2.cvtColor(np.clip(b * gain, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
            d = np.full(sub2.shape, np.inf, np.float32)
            for dy in range(-r2, r2 + 1):
                for dx in range(-r2, r2 + 1):
                    if dx * dx + dy * dy <= r2 * r2:
                        e = la - np.roll(lc, (dy, dx), (0, 1))
                        d = np.minimum(d, (e * e).sum(-1))
            strong |= d > differ ** 2
            weak |= d > (0.75 * differ) ** 2
        strong &= ok2
        loose = strong & far
        weak = cv2.morphologyEx((weak & ok2).astype(np.uint8), cv2.MORPH_CLOSE, _kernel(2)).astype(bool) & ok2
        seed = grow(sub2, max(join // 2, 1))
        saw = None
        if seen is not None:
            # a piece of the detector's reading larger than `large` times the subject is refused where the plate
            # knows the place (half of the piece or more) and does not show it (under half of that a candidate):
            # asked for a shadow, the detector sometimes hands back a dark wall or the ground, and those are in
            # the plate. A long shadow that stays where it is all clip long is not: the plate never saw under it
            saw = half(seen[i][s]) & ~sub2
            own2 = half(sure[i][s]) & saw if sure is not None else None
            k, labels, stats, _ = cv2.connectedComponentsWithStats(saw.astype(np.uint8))
            for c in range(1, k):
                if stats[c, cv2.CC_STAT_AREA] > large * sub2.sum():
                    piece = labels == c
                    if own2 is not None and (piece & own2).sum() > 0.5 * piece.sum():
                        continue                                     # the subject's for certain, whatever its size
                    if (piece & ok2).sum() >= 0.5 * piece.sum() and weak[piece & ok2].mean() < 0.5:
                        saw[piece] = False
            strong |= saw & weak
            seed |= saw
        # a faint edge counts where it continues a clear one: the weak candidates' pieces that hold a strong pixel
        # and touch the subject, as far as `reach` px along them from where they touch
        k, labels = cv2.connectedComponents(weak.astype(np.uint8))
        hit = np.intersect1d(labels[seed & weak], labels[strong & weak])
        found = np.isin(labels, hit[hit > 0])
        front, cross = (seed & found).astype(np.uint8), np.ones((3, 3), np.uint8)
        for _ in range(max(reach // 2, 1)):
            front = cv2.dilate(front, cross) & found
        found = front.astype(bool)
        off[i] = float((loose & ~found).sum() / far.sum()) if far.sum() > 50 else 1.0
        full = lambda m: cv2.resize(m.astype(np.uint8), (bw, bh), interpolation=cv2.INTER_NEAREST).astype(bool)
        count = found if sure is None or saw is None else found & ~half(sure[i][s])
        if off[i] > trust or count.sum() > most * sub2.sum():        # no plate to speak of in this frame
            off[i] = max(off[i], trust)
            if seen is not None:                                     # the detector's pieces of a likely size
                k, labels, stats, _ = cv2.connectedComponentsWithStats((seen[i] & ~subject[i]).astype(np.uint8))
                fine = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] <= most * subject[i].sum())
                out[i] = np.isin(labels, fine[fine > 0])
                if sure is not None:
                    out[i] |= sure[i] & seen[i] & ~subject[i]
            continue
        out[i][s] = full(found) & ok
        if seen is not None:
            out[i][s] |= full(saw) & seen[i][s] & ~sub
    return out, off


def _local_plate(frames, cover, camera, how, i, s, hw, b, kn2, around):
    """cast's local plate for frame i: where the reference plate does not know most of the candidates' area round
    the subject (`around`, at half size in the box `s`), the frames within 36 of it (every third, three or more
    apart) are brought into the box at half size by the camera (and, for a shadow, by the dense flow between the
    two off what is covered, `cover`, capped at 24 px), and where two or more show the place off `cover` it takes
    their median (a shadow: their 80th percentile in light, above a slowly moving shadow that lies there in half
    of them). Returns the plate and what it knows, at half size."""
    cv2 = _cv()
    if not around.any() or (kn2 & around).sum() >= 0.75 * around.sum():
        return b, kn2
    n = len(frames)
    y, x = s[0].start, s[1].start
    bw, bh = s[1].stop - x, s[0].stop - y
    sx, sy = hw[0] / max(float(bw), 1.0), hw[1] / max(float(bh), 1.0)
    to_box = np.array([[sx, 0.0, -x * sx], [0.0, sy, -y * sy], [0.0, 0.0, 1.0]]) @ np.linalg.inv(camera[i])
    nbrs = [j for j in range(max(0, i - 36), min(n, i + 37), 3) if abs(j - i) >= 3]
    if len(nbrs) < 2:
        return b, kn2
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setGradientDescentIterations(10)
    dis.setVariationalRefinementIterations(1)
    gi = cv2.cvtColor(cv2.resize(frames[i][s], hw, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    cov_i = cv2.resize(cover[i][s].astype(np.uint8), hw, interpolation=cv2.INTER_NEAREST).astype(bool)
    yy, xx = np.mgrid[0:hw[1], 0:hw[0]].astype(np.float32)
    stack = np.full((len(nbrs), hw[1], hw[0], 3), np.nan, np.float32)
    for k, j in enumerate(nbrs):
        m = to_box @ camera[j]
        free = cv2.warpPerspective((~cover[j]).astype(np.uint8), m, hw, flags=cv2.INTER_NEAREST, borderValue=0) > 0
        if free.sum() < 100:
            continue
        img = cv2.warpPerspective(frames[j], m, hw, flags=cv2.INTER_LINEAR)
        if how == "darker":
            gj = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            a, c = gi.copy(), gj.copy()
            a[cov_i & free] = gj[cov_i & free]
            c[~free & ~cov_i] = gi[~free & ~cov_i]
            fl = dis.calc(a, c, None)
            fl = fl * np.minimum(1.0, 24.0 / np.maximum(np.linalg.norm(fl, axis=-1, keepdims=True), 1e-6))
            img = cv2.remap(img, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            free = cv2.remap(free.astype(np.uint8), xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        stack[k][free] = img[free]
    count = (~np.isnan(stack[..., 0])).sum(0)
    use = ~kn2 & (count >= 2)
    if not use.any():
        return b, kn2
    if how == "darker":
        ranked = np.sort(np.where(np.isnan(stack), -1.0, stack), axis=0)
        at = np.clip(len(nbrs) - 1 - (0.2 * count).astype(np.int32), 0, len(nbrs) - 1)
        plate_ = np.take_along_axis(ranked, at[None, :, :, None], axis=0)[0]
    else:
        plate_ = _median(stack)
    b, kn2 = b.copy(), kn2.copy()
    b[use], kn2[use] = plate_[use], True
    return b, kn2


def lift(frames, shadow, background=None, known=None, camera=None, avoid=None, sigma=7.0, fine=2.5, lightest=1.12,
         deepest=4.5):
    """A shadow taken off the ground in place: the frame's own texture, the light of the ground beside it. A shadow
    dims what it lies on by a factor that changes slowly from place to place, so its pixels are multiplied by the
    ratio of the lit ground's local colour to the shadowed ground's (per colour channel). The lit ground is the
    plate's under the shadow where the plate knows it (brought to the frame's exposure on a ring round the
    shadow; its low frequencies hold even when it sits a few px off), and the frame's own just outside the shadow,
    carried inwards, where it does not. In the shadow's body the ratio is the two colours' means over the pixels
    as dark as the body (a blur of `sigma` px), so the gravel, the paving joints and the grain stay the clip's; a
    fill from the plate would blur them under a moving camera, and has nothing to offer under a shadow that never
    leaves its place. A mask is wider than its shadow and a shadow has a half-lit edge: a pixel less dimmed than
    the body takes its own ratio (a blur of `fine` px), down to none for a lit one. A piece dimmed by less than
    `lightest` is no shadow (a reflection, a racket) and one by more than `deepest` holds too little of the ground
    to multiply up; both are left for the fill. avoid: pixels that are not ground (the subject, other objects).
    Returns (frames, lifted bool [N, H, W]: the pieces changed)."""
    cv2 = _cv()
    n, h, w = shadow.shape
    out, lifted = frames.copy(), np.zeros((n, h, w), bool)
    blur = lambda a, s_: cv2.GaussianBlur(a, (0, 0), s_)
    for i in range(n):
        if not shadow[i].any():
            continue
        no = avoid[i] if avoid is not None else np.zeros((h, w), bool)
        sh = grow(shadow[i], 3) & ~no
        if not sh.any():                                             # all of it lies on what is not ground
            continue
        x, y, bw, bh = cv2.boundingRect(grow(sh, 48).astype(np.uint8))
        c = np.s_[y:y + bh, x:x + bw]
        f, m, off = frames[i][c].astype(np.float32), sh[c], no[c]
        # the lit ground under the shadow: the plate's where it knows, the surroundings' carried inwards elsewhere
        lit, have = np.zeros_like(f), np.zeros(m.shape, bool)
        if background is not None:
            bg, kn = in_frame(background, known, camera, i)
            b, kn = np.ascontiguousarray(bg[c], np.float32), kn[c]
            ring = grow(m, 24) & ~grow(m, 5) & kn & ~off
            gain = np.median(f[ring], 0) / np.maximum(np.median(b[ring], 0), 1.0) if ring.sum() > 100 else 1.0
            lit[kn], have = (b * gain)[kn], kn.copy()
        if (m & ~have).any():
            o = (grow(m, 16) & ~grow(m, 4) & ~off).astype(np.float32)
            for s_ in (6.0, 18.0, 54.0, 160.0):                      # the nearest ground first
                wn = blur(o, s_)
                fresh = m & ~have & (wn > 1e-3)
                if fresh.any():
                    lit[fresh] = (blur(f * o[..., None], s_) / np.maximum(wn, 1e-3)[..., None])[fresh]
                    have |= fresh
        m = m & have
        if not m.any():
            continue
        base = np.where(m[..., None], lit, f)                        # the frame with its shadow's ground lit
        lit_s, dim_s = blur(base, fine), np.maximum(blur(f, fine), 1.0)
        r_fine = np.clip(lit_s / dim_s, 1.0, deepest * 1.3)
        level = _lum(lit_s) / np.maximum(_lum(dim_s), 1.0)
        # piece by piece: how much its body is dimmed (its darkest tenth), and which pixels are body
        k_, labels = cv2.connectedComponents(m.astype(np.uint8))
        good, body, depth = np.zeros(m.shape, bool), np.zeros(m.shape, bool), np.ones(m.shape, np.float32)
        for p in range(1, k_):
            piece = labels == p
            d = float(np.percentile(level[piece], 90))
            if piece.sum() > 20 and lightest <= d <= deepest:
                good |= piece
                depth[piece] = d
                body |= piece & (level > 1 + 0.85 * (d - 1))
        if not good.any():
            continue
        bf = body.astype(np.float32)
        w_b = blur(bf, sigma)[..., None]
        r_body = blur(lit_s * bf[..., None], sigma) / np.maximum(blur(dim_s * bf[..., None], sigma), 1e-3)
        r_body = np.where(w_b > 0.03, r_body, r_fine)
        part = np.clip(((level - 1) / np.maximum(_lum(r_body) - 1, 0.05) - 0.7) / 0.2, 0, 1)[..., None]
        ratio = part * r_body + (1 - part) * r_fine                  # the body's ratio, a fainter pixel's own
        a = (soft(grow(good, 2), 1.5) * ~(m & ~good))[..., None]
        res = f * (1 + a * (ratio - 1))
        # where the dimming changes within a few px (a hard shadow's edge) no blur's ratio fits the pixel, and a
        # line stays: that band takes the plate's pixels where it has them (a few px of plate do not show) and
        # is drawn in from both sides where it has not
        steep = cv2.dilate(level, _kernel(2)) - cv2.erode(level, _kernel(2)) > 0.3 * (depth - 1)
        band = cv2.dilate((steep & grow(good, 3)).astype(np.uint8), _kernel(1)).astype(bool) & grow(good, 4) & ~off
        if band.any():
            res8 = np.clip(res, 0, 255).round().astype(np.uint8)
            drawn = cv2.inpaint(res8, band.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA).astype(np.float32)
            if background is not None:
                drawn = np.where((band & kn)[..., None], b * gain, drawn)
            wb = soft(band, 1.0)[..., None]
            res = wb * drawn + (1 - wb) * res
        out[i][c] = np.clip(res, 0, 255).round().astype(np.uint8)
        lifted[i][c] = good
    return out, lifted


def soft_plate(masks, frames, background, known, camera=None, avoid=None, share=0.5, off=4.0):
    """The pieces of `masks` [N, H, W] a fill from the plate would not serve: per frame the connected pieces the
    plate does not know (less than `share` of their pixels seen: a shadow that stays where it is), and the ones
    under which it does not fit the frame: on the ground round the piece the plate, at the frame's exposure,
    lies more than `off` grey levels from the frame on average (both blurred past their grain: a median over
    frames one homography does not quite line up is a soft, shifted copy). Under the rest the plate is the
    frame's own ground. avoid: pixels that are not ground (the subject)."""
    cv2 = _cv()
    out = np.zeros(masks.shape, bool)
    for i in range(len(masks)):
        if not masks[i].any():
            continue
        bg, kn = in_frame(background, known, camera, i)
        f = cv2.GaussianBlur(frames[i].astype(np.float32), (0, 0), 1.5)
        b = cv2.GaussianBlur(np.ascontiguousarray(bg, np.float32), (0, 0), 1.5)
        k, labels, stats, _ = cv2.connectedComponentsWithStats(masks[i].astype(np.uint8))
        # Every piece tests the same ground. Only its own 24 px dilation
        # depends on the component, and it cannot reach beyond this box.
        ground = ~grow(masks[i], 4) & kn
        if avoid is not None:
            ground &= ~grow(avoid[i], 4)
        lum = _lum(f)
        for p in range(1, k):
            x, y, w, h, _ = stats[p]
            c = np.s_[max(0, y - 24):y + h + 24, max(0, x - 24):x + w + 24]
            piece = labels[c] == p
            if share and kn[c][piece].mean() < share:
                out[i][c] |= piece
                continue
            ring = grow(piece, 24) & ground[c]
            if np.count_nonzero(ring) > 50:
                gain = np.median(f[c][ring], 0) / np.maximum(np.median(b[c][ring], 0), 1.0)
                if np.abs(lum[c] - _lum(b * gain)[c])[ring].mean() > off:
                    out[i][c] |= piece
    return out


def joined(masks, subject, join=10, most=4.0, feet=0, near=0.35):
    """The pieces of `masks` [N, H, W] that go with the subject: in each frame the connected pieces within reach of
    it, none of them more than `most` times its size. Within reach: `join` px from its outline extended `feet` px
    downwards (a shadow starts under the board, not at the boot), or `near` times its height (a runner's
    reflection and a jumper's shadow leave the body between steps). A detector asked for a "shadow" or a
    "reflection" returns the neighbours' too and, now and then, half the frame."""
    cv2 = _cv()
    out = np.zeros(masks.shape, bool)
    for i in range(len(masks)):
        if not (masks[i].any() and subject[i].any()):
            continue
        m = masks[i] & ~subject[i]
        k, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        body = down(subject[i], feet) if feet else subject[i]
        ys = np.flatnonzero(subject[i].any(1))
        gap = max(join, near * (ys[-1] - ys[0] + 1))
        close = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3) <= gap
        hit = np.unique(labels[close & m])
        hit = hit[(hit > 0) & (stats[hit, cv2.CC_STAT_AREA] <= most * subject[i].sum())]
        out[i] = np.isin(labels, hit)
    return out


def theirs(masks, subject, others):
    """The pieces of `masks` [N, H, W] that go with `others` rather than with the subject: in each frame the connected
    pieces nearer to the others' pixels than to the subject's (a look-alike's own shadow beside it). A piece as near
    to both goes with the subject."""
    cv2 = _cv()
    out = np.zeros(masks.shape, bool)
    for i in range(len(masks)):
        if not (masks[i].any() and others[i].any()):
            continue
        k, labels = cv2.connectedComponents(masks[i].astype(np.uint8))
        near = []
        for body in (subject[i], others[i]):
            far = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3)
            low = np.full(k, np.inf, np.float32)
            np.minimum.at(low, labels.ravel(), far.ravel())
            near.append(low)
        out[i] = (near[1] < near[0])[labels] & masks[i]
    return out


def stays(masks, subject, camera=None, moved=1.0, least=5, always=0.8, share=0.5):
    """Whether what `masks` [N, H, W] follows is the scene's and not the subject's: it keeps its ground while the
    subject moves on. Brought to the reference frame (camera: each frame's matrix, None for a still camera), a
    place under a shadow that goes with its subject is shaded in some of the frames that show it and lit in the
    others; under the shade of a house or a dark stretch of road it is shaded in all of them. Returns (scene,
    fixed, travelled): fixed is the share of the places the masks ever cover (and at least `least` of their frames
    show) that are covered in more than `always` of those frames, travelled how far the subject's feet go, in its
    own lengths; scene is True when it travels more than `moved` of them and fixed is over `share`. (False, None,
    None) where nothing can be said."""
    n, h, w = masks.shape
    camera = identity(n) if camera is None else camera
    on, looks, feet, lengths = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), [], []
    for i in range(n):
        if not (subject[i].any() and masks[i].any()):
            continue
        on += _warp(masks[i] & ~subject[i], camera[i], (w, h), nearest=True)
        looks += _warp(~subject[i], camera[i], (w, h), nearest=True)
        ys, xs = np.nonzero(subject[i])
        p = camera[i] @ np.array([xs.mean(), ys.max(), 1.0])
        feet.append(p[:2] / p[2])
        lengths.append(max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))
    places = (looks >= least) & (on > 0)
    if len(feet) < 2 or not places.any():
        return False, None, None
    feet = np.array(feet)
    travelled = float(np.linalg.norm(feet.max(0) - feet.min(0)) / np.median(lengths))
    fixed = float((on[places] / looks[places] > always).mean())
    return bool(travelled > moved and fixed > share), fixed, travelled


def one_way(cast, subject, share=0.3, back=0.25):
    """A subject casts one way. cast, subject [N, H, W]: over the clip, where the cast's pieces lie from the subject
    (their centres from its centre, in units of its size, weighed by their area) gives the way the light throws
    it; a piece that lies the other way by more than `back` of the subject's size, and holds under `share` of its
    frame's cast, is something else that is dark (a cloud above a dog whose shadow runs to the camera) and goes.
    Where the pieces lie all round (no way stands out) nothing is dropped. Returns the cast."""
    cv2 = _cv()
    pieces, total = [], np.zeros(2)
    for i in np.flatnonzero(cast.any((1, 2)) & subject.any((1, 2))):
        ys, xs = np.nonzero(subject[i])
        centre, size = np.array([xs.mean(), ys.mean()]), float(np.sqrt(len(xs)))
        k, lab, stats, cen = cv2.connectedComponentsWithStats(cast[i].astype(np.uint8))
        whole = float(cast[i].sum())
        for j in range(1, k):
            d = (cen[j] - centre) / size
            pieces.append((i, lab == j, d, stats[j, cv2.CC_STAT_AREA] / whole))
            total += stats[j, cv2.CC_STAT_AREA] * d / max(np.linalg.norm(d), 1e-6)
    area = sum(float(m.sum()) for _, m, _, _ in pieces)
    if not pieces or np.linalg.norm(total) < 0.5 * area:
        return cast
    way = total / np.linalg.norm(total)
    out = cast.copy()
    for i, m, d, part in pieces:
        if float(d @ way) < -back and part < share:
            out[i] &= ~m
    return out


def own_shade(frames, cast, subject, camera=None, dark=0.85, least=3, share=0.6, gap=4, every=2, reach=3, far=40):
    """The pixels of a shadow `cast` [N, H, W] that are the subject's: dropped are those whose place, seen in other
    frames (brought over by the background's motion, `camera`; None for a still one) where neither the subject nor
    its cast lies on it, is as dark there as here (not brighter by 1/`dark`) in more than `share` of them (at least
    `least` such frames). The road's own shade, the dark under a ramp or a dark patch of tarmac stays dark
    whatever the subject does, and a cast that takes it in some frames and not in others lifts and drops it as the
    subject goes by. Only whole pieces apart from the subject go (not within 10 px of it), when most of what can be
    told of them is the ground's: a piece that meets the subject is its shadow, and a long one the camera follows is
    seen free only where the reading missed it in some frame; but its parts further than `far` px from the subject
    that are the ground's own (the dark under a ramp running down from the wheel on it) go as blocks, when most of
    what can be told of those far parts is the ground's. Compared on blurred light at half size, each frame at the
    exposure of this one (the median ratio of the two round the subject), the other frame's darkest within `reach`
    half-size px (one homography does not quite line up a scene with depth, and a narrow band of shade beside a
    kerb would be missed). Returns the cast."""
    cv2 = _cv()
    n, h, w = cast.shape
    camera = identity(n) if camera is None else camera
    hw = (w // 2, h // 2)
    half = lambda m: cv2.resize(m.astype(np.uint8), hw, interpolation=cv2.INTER_NEAREST).astype(bool)
    lum = [cv2.GaussianBlur(_lum(cv2.resize(f, hw, interpolation=cv2.INTER_AREA).astype(np.float32)), (0, 0), 2.0)
           for f in frames]
    s2 = np.array([half(grow(subject[i], 10)) for i in range(n)])
    c2 = np.array([half(grow(cast[i], 8)) for i in range(n)])       # with the blur's reach past its edge
    scale = np.diag([0.5, 0.5, 1.0])
    out = cast.copy()
    for i in np.flatnonzero(cast.any((1, 2))):
        same, valid = np.zeros(hw[::-1], np.float32), np.zeros(hw[::-1], np.float32)
        ring = grow(s2[i] | c2[i], 40) & ~grow(s2[i] | c2[i], 8)
        for j in range(0, n, every):
            if abs(j - i) < gap:
                continue
            to_i = scale @ np.linalg.inv(camera[i]) @ camera[j] @ np.linalg.inv(scale)       # frame j -> frame i
            lj = _warp(cv2.erode(lum[j], _kernel(reach)), to_i, hw)   # its darkest nearby: the warp is a few px off
            seen = _warp(np.ones(hw[::-1], bool), to_i, hw, nearest=True)
            free = seen & ~_warp(s2[j] | c2[j], to_i, hw, nearest=True)
            r = ring & free
            if r.sum() < 50:
                continue
            gain = float(np.median(lum[i][r] / np.maximum(lj[r], 1.0)))
            ok = free & half(cast[i])
            valid += ok
            same += ok & (lum[i] >= dark * gain * lj)
        scene = (valid >= least) & (same > share * np.maximum(valid, 1))
        if not scene.any():
            continue
        # whole pieces: one that meets the subject is its shadow (a long one the camera follows is seen free only
        # where the reading missed it in another frame, and would be torn to shreds); one apart from it goes when
        # most of what can be told of it is the ground's own
        k, labels = cv2.connectedComponents(half(cast[i]).astype(np.uint8))
        away = cv2.distanceTransform((~s2[i]).astype(np.uint8), cv2.DIST_L2, 3) > far / 2 if far else None
        for p in range(1, k):
            piece = labels == p
            told = piece & (valid >= least)
            if (piece & s2[i]).any() and away is not None and told.sum() >= 0.5 * piece.sum():
                # one that meets the subject keeps what lies near it; its far parts that are the ground's own (the
                # dark under the ramp it rolls past, running down from the wheel) go where most of them are, as
                # a block, not torn pixel by pixel
                far_part = piece & away
                if far_part.any() and (scene & far_part).sum() >= share * max((far_part & (valid >= least)).sum(), 1):
                    k2, lab2 = cv2.connectedComponents((scene & far_part).astype(np.uint8))
                    for q in range(1, k2):
                        block = lab2 == q
                        if block.sum() >= 0.1 * far_part.sum():
                            out[i] &= ~cv2.resize(grow(block, 1).astype(np.uint8), (w, h),
                                                  interpolation=cv2.INTER_NEAREST).astype(bool)
                continue
            if (piece & s2[i]).any() or told.sum() < 0.5 * piece.sum() or (scene & piece).sum() < 0.5 * told.sum():
                continue
            out[i] &= ~cv2.resize(piece.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return out


def steady_cast(cast, subject, span=4, low=0.35, high=2.5, floor=0.2):
    """A cast read the same way from frame to frame: a frame whose cast is over `high` times the median of the
    frames around it (`span` each side, against the subject's size in each; at least `floor` of the subject's
    size, so a blob where the frames round it have none counts) takes instead the cast of the nearest trusted
    frames before and after, moved with the subject's feet (the bottom middle of its outline); one under `low`
    times it adds theirs to its own (a stride's reflection comes and goes with the legs, and what the frame did
    find is the truest). A detector asked for a shadow now and then hands back half the crowd for a frame or two,
    or nothing; the cast then flips on and off, and the removal with it. Returns (cast, changed bool [N])."""
    n, h, w = cast.shape
    sub = subject.reshape(n, -1).sum(1).astype(np.float64)
    ratio = cast.reshape(n, -1).sum(1) / np.maximum(sub, 1.0)
    bad, short = np.zeros(n, bool), np.zeros(n, bool)
    for i in np.flatnonzero(sub > 0):
        around = [ratio[j] for j in range(max(0, i - span), min(n, i + span + 1)) if j != i and sub[j] > 0]
        if len(around) < 2:
            continue
        med = float(np.median(around))
        bad[i] = ratio[i] > high * max(med, floor)
        short[i] = med > 0.02 and ratio[i] < low * med
    out = cast.copy()
    feet = lambda i: np.array([np.nonzero(subject[i].any(0))[0].mean(), np.nonzero(subject[i].any(1))[0].max()])
    good = np.flatnonzero(~bad & ~short & (sub > 0))
    for i in np.flatnonzero(bad | short):
        near = [g for g in (good[good < i][-1:].tolist() + good[good > i][:1].tolist()) if abs(g - i) <= 2 * span]
        if bad[i]:
            out[i] = False
        for g in near:
            dx, dy = feet(i) - feet(g)
            m = np.float64([[1, 0, dx], [0, 1, dy]])
            out[i] |= _cv().warpAffine(cast[g].astype(np.uint8), m, (w, h), flags=_cv().INTER_NEAREST).astype(bool)
        out[i] &= ~subject[i]
    return out, bad | short


def still_cast(cast, subject, least=0.25, same=0.6):
    """The cast of a subject that stands still all clip long (its first and last outlines overlap by more than
    `same`), or none: such a subject casts the same in every frame, and a reading found in fewer than `least` of its
    frames is the dark of what passes behind or beside it (a crowd's coats walking past a man who stands), which
    would take the passers out with the hole. Returns (cast, refused)."""
    life = np.flatnonzero(subject.any((1, 2)))
    if len(life) < 8:
        return cast, False
    a, b = subject[life[0]], subject[life[-1]]
    if (a & b).sum() / max((a | b).sum(), 1) <= same or cast[life].any((1, 2)).mean() >= least:
        return cast, False
    return np.zeros_like(cast), True


def voted_cast(cast, subject, camera=None, span=2, slack=2, keep=10):
    """A cast that goes where the subject goes: each pixel of it is weighed by the frames within `span` of its own,
    once with their casts moved with the subject's feet (the bottom middle of its outline) and once moved with the
    ground (`camera`: each frame's matrix to a common frame, None for a still camera), each grown by `slack` px; a
    pixel that more of them hold on the ground than under the subject is the ground's own shade and goes. A
    shadow or a reflection moves with the subject; the shade of a lump of sand or a kerb that the reading joins to
    it in some frames stays on the ground as the subject passes, and would otherwise flip in and out of the hole
    (the ridges at a dog's feet lifted in every other frame). Where the subject keeps its ground the two agree and
    the pixel stays. Pixels within `keep` px of the subject always stay (the contact shade where it stands).
    Returns (cast, the share of each frame's cast dropped [N])."""
    cv2 = _cv()
    n, h, w = cast.shape
    camera = identity(n) if camera is None else camera
    feet = {}
    for i in np.flatnonzero(subject.any((1, 2))):
        feet[i] = np.array([np.nonzero(subject[i].any(0))[0].mean(), np.nonzero(subject[i].any(1))[0].max()])
    grown = {}
    out, dropped = cast.copy(), np.zeros(n, np.float32)
    for i in np.flatnonzero(cast.any((1, 2))):
        if i not in feet:
            continue
        others = [j for j in range(max(0, i - span), min(n, i + span + 1)) if j != i and j in feet]
        if not others:
            continue
        under, ground = np.zeros((h, w), np.int16), np.zeros((h, w), np.int16)
        back = np.linalg.inv(camera[i])
        for j in others:
            if j not in grown:
                grown[j] = grow(cast[j], slack).astype(np.uint8)
            dx, dy = feet[i] - feet[j]
            under += cv2.warpAffine(grown[j], np.float64([[1, 0, dx], [0, 1, dy]]), (w, h),
                                    flags=cv2.INTER_NEAREST).astype(np.int16)
            ground += cv2.warpPerspective(grown[j], back @ camera[j], (w, h), flags=cv2.INTER_NEAREST).astype(np.int16)
        out[i] = cast[i] & ((ground <= under) | grow(subject[i], keep))
        dropped[i] = 1 - out[i].sum() / max(cast[i].sum(), 1)
    return out, dropped
