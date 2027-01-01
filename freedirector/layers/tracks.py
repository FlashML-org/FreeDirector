"""A tracker's pixel masks checked and mended: lapses bridged along a subject's path, what rides on it or
touches it, thin strands and scraps, and boxes compared."""
import numpy as np

from .masks import _cv, _kernel, grow


def box_of(mask):
    """The bounding box [x0, y0, x1, y1] (px, x1 and y1 past the last pixel) of a mask [H, W], None if empty."""
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(ys):
        return None
    return np.array([xs[0], ys[0], xs[-1] + 1, ys[-1] + 1], np.float64)


def box_iou(a, b):
    """The overlap of two boxes [x0, y0, x1, y1] over their union."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def lapses(masks, drop=0.4, jump=3.0, span=4):
    """The frames, bool [N], in which a tracked instance's outline is not to be trusted, between the first and the
    last frame that show it: empty (the tracker let go of it behind something, or across a fast move), under
    `drop` of its size in the frames around it (the median over `span` each side: half a figure), or over `jump`
    times it (the tracker took the thing in front of it, or the ground). A tracker that has lost its object does not
    say so; its outline just stops, shrinks or swells."""
    n = len(masks)
    area = masks.reshape(n, -1).sum(1).astype(np.float64)
    out = np.zeros(n, bool)
    seen = np.flatnonzero(area > 0)
    if not len(seen):
        return out
    for i in range(seen[0], seen[-1] + 1):
        around = area[max(0, i - span):i + span + 1]
        around = around[around > 0]
        med = float(np.median(around)) if len(around) else 0.0
        out[i] = area[i] == 0 or area[i] < drop * med or area[i] > jump * med
    return out


def _moved(mask, src, dst, size):
    """A mask [H, W] taken from box `src` to box `dst` (scaled and shifted, nearest pixel)."""
    sx = (dst[2] - dst[0]) / max(src[2] - src[0], 1.0)
    sy = (dst[3] - dst[1]) / max(src[3] - src[1], 1.0)
    m = np.array([[sx, 0, dst[0] - sx * src[0]], [0, sy, dst[1] - sy * src[1]]], np.float64)
    return _cv().warpAffine(mask.astype(np.uint8), m, size, flags=_cv().INTER_NEAREST).astype(bool)


def predicted(masks, bad, i, far=12):
    """Where an instance should be in frame i, from the good frames (not `bad`) on each side: its box [x0, y0, x1,
    y1] interpolated between the nearest good frame before and after, or the nearer one's where there is one on
    one side only or they lie more than `far` frames apart (where it went in between is anyone's guess), with
    those frames' indices (before, after; None where there is none)."""
    good = np.flatnonzero(~bad & masks.reshape(len(masks), -1).any(1))
    before, after = good[good < i], good[good > i]
    a = int(before[-1]) if len(before) else None
    b = int(after[0]) if len(after) else None
    if a is None and b is None:
        return None, None, None
    if a is None or b is None:
        return box_of(masks[a if b is None else b]), a, b
    if b - a > far:
        return box_of(masks[a if i - a <= b - i else b]), a, b
    t = (i - a) / (b - a)
    return (1 - t) * box_of(masks[a]) + t * box_of(masks[b]), a, b


def bridge(masks, bad, far=6, edge=2):
    """An instance's outline carried over the frames it is lost in (`bad`, bool [N]) that lie between two good
    frames at most `far` frames apart on either side: the outlines of the good frames before and after, each
    moved and scaled from its own box to the box interpolated between them (a rider passing behind a post goes on
    along his path). Within `edge` frames of a good frame on one side only (a long lapse, or the clip's end) the
    outline goes on from that side at its speed there: the wheel that still shows the frame before the bike comes
    out from behind a spectator. Returns (masks, bridged bool [N]); the rest of a lapse is left as it is."""
    n, h, w = masks.shape
    out, done = masks.copy(), np.zeros(n, bool)
    good = np.flatnonzero(~bad & masks.reshape(n, -1).any(1))
    for i in np.flatnonzero(bad):
        box, a, b = predicted(masks, bad, i)
        if a is None and b is None:
            continue
        if a is None or b is None or i - a > far or b - i > far:
            side = [g for g in (a, b) if g is not None and abs(i - g) <= edge]
            if not side:
                continue
            g = side[0]
            nxt = good[(good - g) * np.sign(g - i) > 0]               # the good frame beyond it, away from i
            if not len(nxt):
                continue
            g2 = int(nxt[np.argmin(np.abs(nxt - g))])
            bg, bg2 = box_of(masks[g]), box_of(masks[g2])
            step = (bg - bg2) / (g - g2)
            m = _moved(masks[g], bg, bg + step * (i - g), (w, h))
            # a fast-emerging rim (a front tyre poking out beside an occluder) moves slightly off a 1-step guess
            out[i] = grow(m | masks[g], 8)
            done[i] = True
            continue
        m = _moved(masks[a], box_of(masks[a]), box, (w, h)) | _moved(masks[b], box_of(masks[b]), box, (w, h))
        out[i] = m | (masks[i] if masks[i].sum() <= m.sum() * 1.5 else False)
        done[i] = True
    return out, done


def riding(track, subject, reach=16, share=0.5, least=3, life=0.3, slide=0.25):
    """Whether an instance goes with the subject (the rider on the bike, the men on the cart) rather than passing
    it (a spectator the camera sees across it): it is within `reach` px of the subject in more than `share` of the
    frames that show both, those are at least `least` and `life` of the frames that show the subject, and where it
    sits against the subject (its centre from the subject's, in the subject's box diagonals) moves by under `slide`
    over them (the middle 80% of the frames), unless it is near it in nearly all of the frames (nine in ten) for
    most of the subject's (six in ten): the man who pushes the cart and lets go. One frame of contact says nothing:
    a figure in front of the track touches the rider on the picture as he passes, and a car the camera's car
    overtakes slides along behind it."""
    both = np.flatnonzero(track.any((1, 2)) & subject.any((1, 2)))
    if len(both) < max(least, life * subject.any((1, 2)).sum()):
        return False
    near = sum(bool((grow(subject[i], reach) & track[i]).any()) for i in both)
    if near <= share * len(both):
        return False
    at = []
    for i in both:
        a, b = box_of(track[i]), box_of(subject[i])
        at.append(((a[:2] + a[2:]) / 2 - (b[:2] + b[2:]) / 2) / np.hypot(b[2] - b[0], b[3] - b[1]))
    at = np.array(at)
    if near >= 0.9 * len(both) and len(both) >= 0.6 * subject.any((1, 2)).sum():
        return True                                               # on it nearly all the way: the man pushing the cart
    return bool((np.percentile(at, 90, 0) - np.percentile(at, 10, 0)).max() < slide)


def touching(masks, subject, reach=16, share=0.0):
    """The pieces of `masks` [N, H, W] that are on the subject or within `reach` px of it, whole: the rider of the
    horse and not the riders waiting by the fence, the men on the cart and not the ones watching it. share: only
    the pieces with more than that part of them there."""
    cv2 = _cv()
    out = np.zeros(masks.shape, bool)
    for i in range(len(masks)):
        if not (masks[i].any() and subject[i].any()):
            continue
        k, labels = cv2.connectedComponents(masks[i].astype(np.uint8))
        at = np.bincount(labels[grow(subject[i], reach) & masks[i]], minlength=k)
        hit = np.flatnonzero(at > share * np.bincount(labels.ravel(), minlength=k))
        out[i] = np.isin(labels, hit[hit > 0])
    return out


def thin(masks, where, r=5):
    """The thin parts of `masks` [N, H, W] that lie on `where`: what an opening by a disc of radius `r` takes away
    (strands under 2r px across) there. A segmenter outlining a bystander lets the outline run along a dark
    edge that touches it, the rim of a wheel or a cable; a body is thicker than that."""
    cv2 = _cv()
    out = np.zeros(masks.shape, bool)
    k = _kernel(r)
    for i in range(len(masks)):
        if not (masks[i].any() and where[i].any()):
            continue
        body = cv2.morphologyEx(masks[i].astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
        out[i] = masks[i] & ~grow(body, 1) & grow(where[i], 2)
    return out


def mended(masks, drop=0.5, span=3, far=6):
    """Tracked pixels [N, H, W] with the tracker's lapses mended: a frame in which the outline falls under `drop`
    of its size in the frames around it (the median over `span` each side) takes with its own pixels the outline
    of the nearest whole frame before and after it (within `far` frames). A tracker lets go of half a figure for
    a frame or two when something passes in front of it, and those frames then show the figure to the plate as
    background and leave it standing in the result."""
    n = len(masks)
    area = masks.reshape(n, -1).sum(1).astype(np.float64)
    whole = np.array([area[i] >= drop * np.median(area[max(0, i - span):i + span + 1]) for i in range(n)])
    whole &= area > 0
    out = masks.copy()
    for i in np.flatnonzero(~whole & (area > 0)):
        for step in (-1, 1):
            j = i + step
            while 0 <= j < n and abs(j - i) <= far and not whole[j]:
                j += step
            if 0 <= j < n and abs(j - i) <= far and whole[j]:
                out[i] |= masks[j]
    return out


def scraps(front, subject, share=0.15, edge=0.5, reach=4):
    """The pieces of `front` [N, H, W] that are scraps of the subject: a connected piece that touches the subject
    (within `reach` px) and is smaller than `share` of it in that frame, or than `edge` of it when the piece runs
    out of the frame. The detector reads the half of a wheel leaving the frame as an instance of its own; kept as
    something else's, it stays standing at the frame's edge when the bike is gone. A bystander's piece is the
    whole bystander, far larger than a scrap, and stays. Returns bool [N, H, W]."""
    cv2 = _cv()
    out = np.zeros_like(front)
    for i in np.flatnonzero(front.any((1, 2)) & subject.any((1, 2))):
        k, labels, stats, _ = cv2.connectedComponentsWithStats(front[i].astype(np.uint8), connectivity=8)
        near = grow(subject[i], reach)
        size = subject[i].sum()
        h, w = front[i].shape
        for c in range(1, k):
            x, y, bw, bh = stats[c, :4]
            out_of_frame = x == 0 or y == 0 or x + bw == w or y + bh == h
            most = (edge if out_of_frame else share) * size
            if stats[c, cv2.CC_STAT_AREA] < most and near[labels == c].any():
                out[i] |= labels == c
    return out


def held(front, cast):
    """What is kept in front of a removal, without the pieces of it that are the subject's cast: a protected
    "person" the detector found in a runner's reflection is the reflection, and goes with him. front, cast
    [N, H, W]: per frame the connected pieces of `front` with more than a third of them on the cast are dropped."""
    cv2 = _cv()
    out = front.copy()
    for i in np.flatnonzero(front.any((1, 2)) & cast.any((1, 2))):
        k, labels = cv2.connectedComponents(front[i].astype(np.uint8))
        on = np.bincount(labels[cast[i]], minlength=k)
        size = np.bincount(labels.ravel(), minlength=k)
        drop = np.flatnonzero(on > size / 3)
        out[i] &= ~np.isin(labels, drop[drop > 0])
    return out


def closed(masks, r=10):
    """Masks [N, H, W] with their notches and gaps narrower than about 2 * `r` px closed (a morphological closing
    that treats the frame's edge as open, so a gap that runs out of the frame closes too). The segmenter leaves
    the hub and spokes of a wheel at the frame's edge out of the subject; the hole then has a gap there that no
    path round the outside closes, and the fill keeps a crisp black stub of the axle at the edge."""
    cv2 = _cv()
    out = masks.copy()
    k = _kernel(r)
    for i in range(len(masks)):
        if masks[i].any():
            pad = cv2.copyMakeBorder(masks[i].astype(np.uint8), r, r, r, r, cv2.BORDER_REPLICATE)
            shut = cv2.erode(cv2.dilate(pad, k), k)[r:-r, r:-r].astype(bool)
            out[i] |= shut
    return out
