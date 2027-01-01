"""What moves with a subject though its outline leaves it out, rigid movers gathered from the frames that
show them, and the object taken out (remove) or pasted in the gradient domain."""
import numpy as np

from .masks import _apply, _cv, _kernel, _lum, _membrane, _threads, _warp, grow, identity, soft
from .plates import _Box, _median
from .tracks import box_of


def moving_with(frames, obj, camera=None, reach=48, differ=24.0, most=5, pad=64, workers=None):
    """What moves with an object though its outline leaves it out: a bag, a racket, the board under a rider, its
    shadow on the ground. Taken out without them an object leaves them floating, and frames that fill its hole
    bring them back, once per frame they came from. A pixel within `reach` px of the object is one of these when
    it shows, in this frame, something else than the background there does in the frames where the object has
    moved clear of the place (by its own length and `reach`, by its path under the camera's motion): each such
    frame is brought on by the camera's homography and the background's flow (its drift and a smooth rest, so a
    thing moving on its own is not followed; a flow that matches within 12 px of it is parallax and is; a frame
    whose background further out does not line up is no witness), and the pixel differs by more than `differ`
    levels in three in four of them, two at least. Only what is joined to the object counts, and what is there in
    a neighbouring frame too. Returns bool [N, H, W], the object's own pixels
    not among them."""
    cv2 = _cv()
    n, h, w = obj.shape
    camera = identity(n) if camera is None else camera
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    soft_ = [cv2.GaussianBlur(f, (0, 0), 1.5) for f in frames]
    wide = grow(obj, 6)
    free = (~wide).astype(np.uint8)
    out = np.zeros((n, h, w), bool)
    there = obj.any((1, 2))
    place, size = np.zeros((n, 2)), np.zeros((n, 2))                 # the object in the reference frame's picture
    for i in np.nonzero(there)[0]:
        x, y, bw, bh = cv2.boundingRect(obj[i].astype(np.uint8))
        c = camera[i] @ np.array([x + bw / 2, y + bh / 2, 1.0])
        place[i], size[i] = c[:2] / c[2], (bw, bh)

    def clear(i, share):
        """The frames in which the object has moved clear of where it is in frame i (by `share` of its length along
        its path and of reach), the nearest first, two frames apart at least."""
        got = []
        for j in sorted(range(n), key=lambda j: abs(j - i)):
            d = place[j] - place[i]
            far = np.hypot(*d)
            away = not there[j] or (far >= 1 and far >= share * ((abs(d[0]) * size[i][0] + abs(d[1]) * size[i][1]) / far
                                                                + reach))
            if away and not any(abs(j - k) < 2 for k in got):       # a frame without the object is clear of it
                got.append(j)
        return got

    def one(i):
        near = grow(obj[i], reach)
        b = _Box(i, near, gray, free, camera, pad, 1.5, 18.0)
        gi, oki, mine = gray[i][b.box], ~wide[i][b.box], soft_[i][b.box].astype(np.int16)
        differs, same = np.zeros((b.ch, b.cw), np.int32), np.zeros((b.ch, b.cw), np.int32)
        used, tried = 0, set()
        for share in (1.0, 0.6):                                     # nearer frames only if too few are clear of it
            for j in clear(i, share):
                if used == most:
                    break
                if j in tried:
                    continue
                tried.add(j)
                m = b.onto(j)
                visible = b.visible(j, m)
                if visible[near[b.box]].mean() < 0.2:                 # frame j looks elsewhere
                    continue
                f, good, okj, _ = b.measured(gi, oki, j, m, visible)
                if good.sum() < 200:
                    continue
                a = b.drift(f, good)
                base = np.zeros_like(f) if a is None else b.moved(a, b.xs, b.ys) - b.here
                wt = cv2.GaussianBlur(good.astype(np.float32), (0, 0), 24)
                rest = cv2.GaussianBlur((f - base) * good[..., None], (0, 0), 24) / np.maximum(wt, 1e-3)[..., None]
                ground = base + rest * (wt > 0.05)[..., None]        # the background's motion, nothing small in it
                f = np.where((good & (np.hypot(*np.moveaxis(f - ground, -1, 0)) < 12))[..., None], f, ground)
                tx, ty = b.xs + f[..., 0], b.ys + f[..., 1]
                valid = b.at(okj.astype(np.float32), tx, ty) > 0.99
                d = np.abs(b.sampled(soft_[j], m, tx, ty).astype(np.int16) - mine).max(-1) > differ
                far = valid & ~near[b.box]
                if far.sum() > 500 and d[far].mean() > 0.12:         # the background itself does not line up: no witness
                    continue
                differs += valid & d
                same += valid & ~d
                used += 1
            if used >= 3:
                break
        moving = (differs >= 2) & (differs >= 3 * same) & near[b.box] & ~obj[i][b.box]
        moving = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_OPEN, _kernel(2)).astype(bool)
        body = grow(obj[i][b.box], 5)
        _, labels = cv2.connectedComponents((moving | body).astype(np.uint8))
        joined = np.isin(labels, np.unique(labels[body])) & moving
        out[i][b.box] = cv2.morphologyEx(joined.astype(np.uint8), cv2.MORPH_CLOSE, _kernel(4)).astype(bool) & ~obj[i][b.box]

    _threads(one, list(np.nonzero(there)[0]), workers)
    kept = out.copy()
    for i in range(n):                                               # a thing that moves with it is there next frame too
        around = [grow(out[k], 12) for k in (i - 1, i + 1) if 0 <= k < n]
        if around:
            kept[i] &= np.any(around, 0)
    return kept


def distinct_mover(body, subject):
    """Drop frames in which the tracker switched to the subject being removed.

    Use the same half-union rule as regions.not_target before adding ground
    under the mover. Padding a mistaken match leaves an artificial shadow.
    """
    overlap = (body & subject).sum((1, 2))
    same = (overlap > 0) & (2 * overlap >= (body | subject).sum((1, 2)))
    if same.any():
        body = body.copy()
        body[same] = False
    return body, same


def anchor_mover(to_ref, body, avoid):
    """Correct translation drift across a lost track using clear views of a rigid mover.

    A repeated optical-flow step can place a second copy far from the observed
    object. Only use centres away from the occluder. Carry the correction through
    the gap while retaining the measured scale and rotation.
    """
    clear = body.any((1, 2)) & ~(body & grow(avoid, 6)).any((1, 2))
    at = np.flatnonzero(clear)
    if len(at) < 2:
        return to_ref
    projected = []
    for i in at:
        x, y, r, d = box_of(body[i])
        projected.append(_apply(to_ref[i], [[(x+r-1)*.5, (y+d-1)*.5]])[0])
    delta = np.median(projected, axis=0) - projected
    fixed = to_ref.copy()
    for k in range(2):
        fixed[:, k, 2] += np.interp(np.arange(len(body)), at, delta[:, k])
    return fixed


def mover(frames, layer, avoid, to_ref):
    """A rigid moving layer gathered in its reference frame. layer: its pixels per frame (an object with the ground
    under it, so its shadow moves with it); avoid: what hides it; to_ref: its motion. Returns a dict: sprite (the
    median over the frames that show each part), alpha (its whole outline, hidden parts included: the places most
    of the frames that could see them call part of it), to_ref, valid and loose (per frame, the layer's visible
    pixels, tight and as tracked)."""
    cv2 = _cv()
    n, h, w = layer.shape
    clear = ~grow(avoid, 8)
    stack = np.full((n, h, w, 3), np.nan, np.float32)
    seen = np.zeros((h, w), np.int32)
    valid = grow(layer, -1) & clear
    for i in range(n):
        img = _warp(frames[i], to_ref[i], (w, h))
        v = _warp(valid[i], to_ref[i], (w, h), nearest=True)
        stack[i][v] = img[v]
        seen += _warp(clear[i], to_ref[i], (w, h), nearest=True)
    count = (~np.isnan(stack[..., 0])).sum(0)
    alpha = ((count >= 2) & (count >= 0.5 * np.maximum(seen, 1))).astype(np.uint8)
    alpha = cv2.morphologyEx(cv2.morphologyEx(alpha, cv2.MORPH_OPEN, _kernel(2)), cv2.MORPH_CLOSE, _kernel(3))
    return dict(sprite=_median(stack), alpha=alpha.astype(bool), to_ref=to_ref, valid=grow(layer, -2) & clear,
                loose=layer & ~grow(avoid, 6))


def remove(frames, hole, background, known, movers=(), camera=None, poisson=True, out_frames=None, grain=False,
           matte=None, rim=False, smooth=False, workers=None):
    """The clip with `hole` filled from its own layers. In each frame, where a mover's outline crosses the hole its
    pixels come from the nearest frame that shows that part, moved by the mover's motion between the two frames
    (so they stay sharp); the rest of the hole takes the background plate. The fill keeps its texture and takes
    the frame's tone: what the frame just round the hole differs by from the fill's source there, carried smoothly
    across it (_paste; a soft edge where too little round it is read). Returns (frames, unknown): unknown
    [N, H, W] marks hole pixels no layer knows (plate never seen, off every mover), filled here by a blur of their
    surroundings for the model to redraw. out_frames: how many frames to write (the layers may come from more).
    matte: the clip's bars [H, W] (matte's), read for no tone and no blur, and left as they are. rim: a fill set in
    whole, with no tone read round it, is feathered at the hole's rim only: at the rim of a part no layer knows,
    inside the hole, the frame's own pixel is the object's, and a share of it left there is an outline the blur then
    spreads (as with a partial fill from seen). smooth: a fill per frame that already holds a smooth
    fill where it is not known (track's, solved with the rest of the hole in the frame's light) keeps it there: a
    second blur laid over it from the hole's rim stands out of the fill round it as a shard."""
    cv2 = _cv()
    n_all, h, w = hole.shape
    n = n_all if out_frames is None else out_frames
    out, unknown = frames[:n].copy(), np.zeros((n, h, w), bool)
    if background.ndim == 3:
        background = background.astype(np.float32, copy=False)

    def one(i):
        fill = frames[i].astype(np.float32)
        if background.ndim == 4:                                     # a fill per frame (seen's)
            bg, kn = background[i], known[i]
        elif camera is None:
            bg, kn = background, known
        else:
            back = np.linalg.inv(camera[i])
            bg = _warp(background, back, (w, h))
            kn = _warp(known, back, (w, h), nearest=True)
        if matte is not None:
            kn = kn & ~matte
        fill[hole[i]] = bg[hole[i]]
        covered, there = np.zeros((h, w), bool), np.zeros((h, w), bool)
        for mv in movers:
            inv = np.linalg.inv(mv["to_ref"][i])
            outline = _warp(mv["alpha"], inv, (w, h), nearest=True)
            there |= outline
            need = hole[i] & outline
            missing = need.copy()
            for source in (mv["valid"], mv["loose"]):                # tight outlines first, then what is left
                for j in sorted(range(n_all), key=lambda j: abs(j - i)):
                    if not missing.any():
                        break
                    if j == i:
                        continue
                    m = inv @ mv["to_ref"][j]                        # frame j -> frame i, following the mover
                    v = _warp(source[j], m, (w, h), nearest=True) & missing
                    if v.any():
                        fill[v] = _warp(frames[j], m, (w, h))[v]
                        missing[v] = False
            if missing.any():                                        # parts no frame shows well: the median sprite
                fill[missing] = _warp(mv["sprite"], inv, (w, h))[missing]
            covered |= need
        ok = hole[i] & (kn | covered)
        unknown[i] = hole[i] & ~ok
        f8 = None
        if poisson and ok.any():
            src = np.clip(fill, 0, 255).astype(np.uint8)
            f8 = _paste(src, frames[i], ok, hole[i], bg, kn, there)
        if f8 is None:
            # Keep the full Gaussian support, but only blend RGB where the fill contributes.
            f8 = out[i]
            alpha = soft(hole[i], 1.5) * ok if rim else soft(ok, 1.5)
            x, y, bw, bh = cv2.boundingRect((alpha > 0).astype(np.uint8))
            box = np.s_[y:y + bh, x:x + bw]
            a = alpha[box][..., None]
            f8[box] = np.clip(a * fill[box] + (1 - a) * frames[i][box], 0, 255)
        if unknown[i].any() and smooth and background.ndim == 4:
            f8[unknown[i]] = np.clip(bg[unknown[i]], 0, 255).round().astype(np.uint8)
        elif unknown[i].any():
            bar = np.zeros((h, w), bool) if matte is None else matte & grow(unknown[i], 8)
            f8 = cv2.inpaint(f8, (unknown[i] | bar).astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        if grain and background.ndim == 3:
            f8 = _grain(f8, frames[i], bg, kn, hole[i])
        if matte is not None:
            f8[matte] = frames[i][matte]
        out[i] = f8

    _threads(one, [i for i in range(n) if hole[i].any()], workers)
    return out, unknown


def paste(src, dst, where, poisson=True, margin=0):
    """One frame: `src` [H, W, 3] set into `dst` on `where` [H, W] in the gradient domain (src's texture, dst's tone
    at the edge, cv2.seamlessClone), the frame's border row and column plainly; a soft blend where the solver fails
    or without poisson. The solver keeps src's gradients only ~4 px inside the mask it is given, so `margin` px of
    src round `where` go in with it (4: src's texture on all of `where`; src must be real there); the solver's
    result is kept on `where` alone. Returns the new frame (uint8)."""
    cv2 = _cv()
    m8 = (grow(where, margin) if margin else where).astype(np.uint8) * 255
    m8[[0, -1], :], m8[:, [0, -1]] = 0, 0                   # the solver needs the frame's own pixels round the paste
    if poisson and m8.any():
        src8 = np.clip(src, 0, 255).astype(np.uint8)
        x, y, bw, bh = cv2.boundingRect(m8)
        try:                                                # a copy: OpenCV 5 erodes and inverts the mask it is given
            out = cv2.seamlessClone(src8[y:y + bh, x:x + bw], dst.copy(), m8[y:y + bh, x:x + bw].copy(),
                                    (x + bw // 2, y + bh // 2), cv2.NORMAL_CLONE)
        except cv2.error:
            pass
        else:
            out[~where] = dst[~where]
            edge = where & (m8 == 0)
            out[edge] = src8[edge]
            return out
    a = soft(where, 1.5)[..., None]
    return np.clip(a * src + (1 - a) * dst, 0, 255).astype(np.uint8)


def _grain(out, frame, bg, kn, hole, sigma=1.2, thing=24.0):
    """The frame's grain on a fill from the plate. A plate is a median over the clip: it has no noise, and under a
    still camera its fill sits in the picture as a calm, too-clean patch that does not flicker with the rest. The
    frame's own fine difference from the plate (finer than `sigma` px) is read beside the hole and laid over the
    fill, each hole pixel taking it from a fixed offset away, the same in every frame, so the grain there changes
    from frame to frame exactly as it does where it was read. Not where the frame differs from the plate by more
    than `thing` beyond their exposures' difference, nor 2 px round it: that is a thing that is not in the plate (a
    look-alike kept beside the hole, a passer-by), and its edges would be copied into the fill."""
    cv2 = _cv()
    h, w = hole.shape
    diff = frame.astype(np.float32) - bg
    free = kn & ~grow(hole, 2)
    if free.sum() >= 100:
        free &= ~grow(np.abs(diff - np.median(diff[free], 0)).max(-1) > thing, 2)
    if not hole.any() or free.sum() < 100:
        return out
    fine = diff - cv2.GaussianBlur(diff, (0, 0), sigma)
    rng = np.random.default_rng(0)
    res, todo = out.astype(np.float32), hole.copy()
    for _ in range(32):
        if not todo.any():
            break
        dx = int(rng.integers(64, max(w // 2, 65))) * int(rng.choice((-1, 1)))
        dy = int(rng.integers(-40, 41))
        ok = np.roll(free, (dy, dx), (0, 1)) & todo
        if dx > 0:
            ok[:, :dx] = False
        else:
            ok[:, dx:] = False
        if dy > 0:
            ok[:dy] = False
        elif dy < 0:
            ok[dy:] = False
        if ok.any():
            res[ok] += np.roll(fine, (dy, dx), (0, 1))[ok]
            todo &= ~ok
    return np.clip(res, 0, 255).round().astype(np.uint8)


def _paste(src, frame, ok, hole, bg, kn, movers=None):
    """The fill `src` set into the frame on `ok` with the frame's tone: what the frame's own pixels just outside
    the hole differ by from the fill's source there (the plate `bg`, known on `kn`: another exposure, another
    moment's light) is carried smoothly across the hole and added to the fill. Only pixels outside the whole
    hole are read, so nothing of the object reaches the fill (a solver that takes the hole's own border as its
    edge leaves the object's figure in it, and a dark cap where a runner is cut by the top of the frame), and a
    hole that reaches the frame's border is simply open there. movers: the pixels of rigid things passing behind
    the object in this frame. They are no plate: a truck beside the hole differs from the wall behind it by a
    truck, not by a tone, so they are not read, and the part of the fill that is theirs (from the nearest frame
    that shows it) is set in as it is. A pixel beside the hole that differs from the plate far more than the rest
    (a passer-by) is not read either. Returns the frame, or None where fewer than 16 such pixels are read (always
    under camera flow, whose fill is known only inside the hole): the caller then blends in the whole fill, the
    movers' part with the rest."""
    cv2 = _cv()
    h, w = ok.shape
    theirs = np.zeros((h, w), bool) if movers is None else movers
    ring = grow(hole, 4) & ~grow(hole, 1) & kn & ~grow(theirs, 4)
    if ring.sum() < 16:
        return None
    x, y, bw, bh = cv2.boundingRect(grow(hole, 8).astype(np.uint8))
    c = np.s_[y:y + bh, x:x + bw]
    diff = frame[c].astype(np.float32) - bg[c]
    level = _lum(diff)
    middle = float(np.median(level[ring[c]]))
    spread = float(np.median(np.abs(level[ring[c]] - middle)))
    near_it = ring[c] & (np.abs(level - middle) <= max(4.5 * spread, 10.0))
    if near_it.sum() < 16:
        return None
    r = near_it.astype(np.float32)
    diff = diff * r[..., None]
    near = cv2.GaussianBlur(r, (0, 0), 3.0)                         # the ring's values evened along it: a tone, not grain
    diff = cv2.GaussianBlur(diff, (0, 0), 3.0) / np.maximum(near, 1e-3)[..., None]
    tone = _membrane(diff, near_it)
    out = frame.copy()
    out[ok & theirs] = src[ok & theirs]
    m = ok[c] & ~theirs[c]
    out[c][m] = np.clip(src[c].astype(np.float32) + tone, 0, 255).round().astype(np.uint8)[m]
    return out
