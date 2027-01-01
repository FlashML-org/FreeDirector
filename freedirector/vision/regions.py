# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Masks of an object in a finished take, for a held local edit: the harness's {"detector": ...} masks. Grounding DINO boxes and SAM 3.1 (or SAM 2.1) masks on the video
frames around each latent frame (union, so moving objects stay covered), or with track the segmenter's video
tracker following the detector's boxes through every frame (each latent frame the union of the video
frames it spans; with fill, joined by the detector's own masks on the frame it looks at untracked), optionally
narrowed to a colour class; protected objects are subtracted at pixel level;
the result is pooled to the token or the (twice finer) latent grid, each boundary cell going to the
object that covers more of it, and dilated (never into protected cells)."""
import collections
from contextlib import nullcontext
import hashlib
import types

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from freedirector.control import analysis
from freedirector.vision import measure
from freedirector.codecs import viz
from freedirector.runtime.paths import atomic_output

# all: every instance of the query (else the best one); pick: one instance, leftmost, rightmost or
# largest; near: [x, y, t], with track, the instance whose box holds (or is nearest) the point (x, y), in
# fractions of the frame, at t seconds; exclude: drop instances overlapping the best box of these
# queries; protect: objects whose cells are held (people, hands), whatever their size; minus: small
# objects (< 10% of the frame) kept
# out, larger boxes counting as misdetections; hue: [lo, hi] degrees of CIELAB hue, with min_chroma;
# track: follow the objects through every frame (the video tracker); fill: with track, the detector's own
# masks on each latent frame's middle frame added (what the tracker lost there: a limb moving fast for a few
# frames); within: [t0, t1] seconds, the only frames looked at (from t0 to just before t1: one shot, since the
# tracker loses an object at a cut);
# window: video frames on each side of a latent frame's time (with track, by default the frames the latent
# frame spans); min_share: share of a cell the object must cover; dilate (cells) and temporal (latent
# frames): growth after pooling.
DEFAULTS = dict(all=False, pick=None, near=None, exclude=(), protect=(), minus=(), hue=None, min_chroma=10.0,
                track=False, fill=False, within=None, grid="token", window=0, min_share=0.2, dilate=1, temporal=0)
SEED_EVERY = 6                     # video frames between the detector's looks for the tracker's seed
BACKTRACK_IOU = .7                 # minimum agreement with the named mask before extending a track backwards
FPS = 24
KEPT_BYTES = 2 << 30               # one packed cache for subject and protected tracks per perception
HOLDS = 0.5                        # a protected mask holding this share of the object's pixels holds the object too


def options(**given):
    """The detector's options: the given ones over DEFAULTS."""
    unknown = sorted(set(given) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown detector options {unknown}; options: {', '.join(DEFAULTS)}")
    return types.SimpleNamespace(**{**DEFAULTS, **{k: v for k, v in given.items() if v is not None}})


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def select_boxes(per, im, query, a, threshold=0.3):
    """The detector's boxes [n, 4] and scores [n] of `query` in one image, best first: those overlapping
    a.exclude's best boxes dropped, then a.pick's one, or a.all's every one, or the best one."""
    boxes, scores = per.boxes(im, query, threshold=threshold)
    boxes, scores = np.asarray(boxes).reshape(-1, 4), np.asarray(scores).reshape(-1)
    others = [b for q in a.exclude for b in per.boxes(im, q, threshold=0.3)[0][:1]]
    keep = [i for i in range(len(boxes)) if all(iou(boxes[i], o) < 0.3 for o in others)]
    if a.pick:
        key = {"leftmost": lambda i: boxes[i][0], "rightmost": lambda i: -boxes[i][2],
               "largest": lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])}[a.pick]
        keep = sorted(keep, key=key)[:1]
    elif not a.all:
        keep = keep[:1]
    return boxes[keep], scores[keep]


def small_boxes(boxes, scores):
    """The boxes under 10% of the frame (larger ones count as misdetections of a small object)."""
    keep = [i for i, b in enumerate(boxes) if (b[2] - b[0]) * (b[3] - b[1]) < 0.1]
    return boxes[keep], scores[keep]


def hue_mask(rgb, a):
    """The pixels of one frame whose CIE Lab hue is in a.hue with at least a.min_chroma."""
    lo, hi = (float(v) for v in (a.hue.split(",") if isinstance(a.hue, str) else a.hue))
    lab = measure.srgb_to_lab(rgb)
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    return analysis.hue_range(hue, lo, hi) & (np.hypot(lab[..., 1], lab[..., 2]) >= a.min_chroma)


def not_target(masks, target, at=None):
    """The union of `masks` without those that are `target` itself (their overlap at least half their union, over
    the track or, with `at`, in that frame, where the target was picked: two tracks of one object drift apart over a
    shot): a protect query that also names the
    edited object ("man" boxes a hooded runner too) would hold the object's cells and leave it in the take, while an
    object inside the target's mask is held (two faces under a raincoat's hood). Of a mask holding at least HOLDS of
    the target's pixels only what lies outside the target is held."""
    out = np.zeros(target.shape, bool)
    area = np.count_nonzero(target)
    for m in masks:
        # Count each boolean intersection once, even for whole-shot tracks.
        overlap = np.count_nonzero(m & target)
        same = overlap >= 0.5 * (area + np.count_nonzero(m) - overlap)
        if not same and at is not None and 0 <= at < len(target):
            a, b = m[at], target[at]
            union = np.count_nonzero(a | b)
            same = union > 0 and np.count_nonzero(a & b) >= 0.5 * union
        if not same:
            out |= m & ~target if area and overlap >= HOLDS * area else m
    return out


def frame_masks(per, rgb, a):
    """(object pixels, protected pixels) of one frame for options `a` (with a.query); the object's
    pixels exclude protected ones, and a protected object that is the object itself is not protected."""
    im = Image.fromarray(rgb)
    boxes = select_boxes(per, im, a.query, a)[0]
    whole = per.masks(im, boxes).any(0) if len(boxes) else np.zeros(rgb.shape[:2], bool)
    guard = np.zeros(rgb.shape[:2], bool)
    for q in a.protect:
        b = per.boxes(im, q, threshold=0.3)[0]
        if len(b):
            guard |= not_target(per.masks(im, b), whole)
    for q in a.minus:
        b = small_boxes(*per.boxes(im, q, threshold=0.25))[0]
        if len(b):
            guard |= per.masks(im, b).any(0)
    region = whole & hue_mask(rgb, a) if a.hue else whole
    return region & ~guard, guard


NEAR = 0.08                # without a box holding the point, a box centre this close (fractions of the frame) is it
NEAR_FRAMES = 12           # video frames on each side of the point's time searched for a box holding it


def nearest_box(boxes, x, y, *, unique=False):
    """The index of the box [x0, y0, x1, y1] holding the point (x, y), the smallest if several do, else of the box
    whose centre is within NEAR of it, else None. Verification can require a unique winner at detector precision."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    if not len(boxes):
        return None
    holds = [i for i, b in enumerate(boxes) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
    if len(holds) == 1:
        return holds[0]
    if holds:
        held = boxes[holds]
        scores = (held[:, 2] - held[:, 0]) * (held[:, 3] - held[:, 1])
    else:
        scores = np.hypot((boxes[:, 0] + boxes[:, 2]) / 2 - x, (boxes[:, 1] + boxes[:, 3]) / 2 - y)
        if not scores.min() <= NEAR:
            return None
    best = int(np.argmin(scores))
    if unique and np.count_nonzero(np.abs(scores - scores[best]) <= np.finfo(np.float32).eps) != 1:
        return None
    return holds[best] if holds else best


def _tracks(per, frames, selection, compute):
    """Stream independent tracks. Cache only complete selections within the byte budget."""
    kept = vars(per).setdefault("kept_tracks", collections.OrderedDict())
    key = (hashlib.sha256(np.ascontiguousarray(frames).data).digest(), frames.shape, frames.dtype,
           selection, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
           torch.is_autocast_enabled())
    if key in kept:
        kept.move_to_end(key)
        for packed in kept[key]:
            yield np.unpackbits(packed, axis=-1, count=frames.shape[2]).astype(bool)
        return
    rows, size = [], 0
    for raw in compute():
        mask = np.asarray(raw, bool)
        if size <= KEPT_BYTES:
            packed = np.packbits(mask, axis=-1)
            size += packed.nbytes
            if size <= KEPT_BYTES:
                rows.append(packed)
            else:
                rows.clear()
        yield mask.copy()
    if rows:
        while kept and size + sum(p.nbytes for v in kept.values() for p in v) > KEPT_BYTES:
            kept.popitem(last=False)
        kept[key] = rows


def _box_track(per, frames, at, boxes):
    # A new guard or hue changes the final mask, but not SAM's response to the same seed.
    b = np.asarray(boxes)
    key = ("boxes", at, b.shape, b.dtype, b.tobytes())
    result, = _tracks(per, frames, key, lambda: [per.video_masks(frames, at, boxes)])
    return result


def concept_masks(per, frames, query, *, all=False):
    """Track a named surface. If the concept detector takes time to acquire a
    part already in view, follow its first good outline back to the shot start.
    A track entering from the edge or locking onto the whole owner at the
    anchor cannot supply the missing frames.
    """
    mask = per.sam3.text_masks(frames, query, all=all)
    if all or mask[0].any() or not mask.any():
        return mask
    first = int(mask.any((1, 2)).argmax())
    anchor = mask[first]
    h, w = anchor.shape
    y, x = np.where(anchor)
    if x.min() == 0 or y.min() == 0 or x.max() == w-1 or y.max() == h-1:
        return mask
    box = [x.min() / w, y.min() / h, (x.max()+1) / w, (y.max()+1) / h]
    back = per.video_masks(frames[:first+1], first, [box])
    if (back[first] & anchor).sum() >= BACKTRACK_IOU * (back[first] | anchor).sum():
        mask[:first] = back[:first]
    return mask


def track_masks(per, frames, query, a, small=False, at=None):
    """An object's pixels [N, H, W] in every frame: the detector looks at every SEED_EVERY-th frame, and
    the segmenter's video tracker starts from its boxes where it is surest (with a.all, where it finds the
    most instances) and follows each instance forwards and backwards. With a.near and `at` (the frame of its
    time), it starts from the box holding the point (or a centre within NEAR of it) in the frame nearest `at` that
    has one, NEAR_FRAMES each side; with none the mask is empty. small: only boxes under 10% of the frame (the minus
    objects)."""
    if a.near and at is not None:
        for k in sorted(range(max(0, at - NEAR_FRAMES), min(len(frames), at + NEAR_FRAMES + 1)),
                        key=lambda k: abs(k - at)):
            boxes, _ = per.boxes(Image.fromarray(frames[k]), query, threshold=0.3)
            boxes = np.asarray(boxes).reshape(-1, 4)
            i = nearest_box(boxes, a.near[0], a.near[1])
            if i is not None:
                return _box_track(per, frames, k, boxes[[i]])
        return np.zeros(frames.shape[:3], bool)     # nothing of the query at the point: the mask is empty
    seed = tracker_seed(per, frames, query, a, small)
    if seed is None:
        return np.zeros(frames.shape[:3], bool)
    return _box_track(per, frames, *seed)


def tracker_seed(per, frames, query, a, small=False):
    """(frame, boxes) the tracker starts from: the detector looks at every SEED_EVERY-th frame and takes the one it
    is surest of (with a.all, the one where it finds the most instances); None where it finds nothing."""
    best, seed = None, None
    for i in range(0, len(frames), SEED_EVERY):
        boxes, scores = select_boxes(per, Image.fromarray(frames[i]), query, a, threshold=0.25 if small else 0.3)
        if small:
            boxes, scores = small_boxes(boxes, scores)
        if not len(boxes):
            continue
        key = (len(boxes), float(scores.mean())) if a.all else (float(scores.max()),)
        if best is None or key > best:
            best, seed = key, (i, boxes)
    return seed


def instance_tracks(per, frames, query):
    """Each instance of `query` followed through `frames` (the tracker from the detector's surest frame), bool
    [N, H, W] each, unpacked one at a time. Every point of an edit is a mask of its own with the same protected
    objects, so their tracks are kept on the perception (packed, the newest up to KEPT_BYTES), keyed on every pixel of
    the frames, and not followed again for the next point."""
    def follow():
        seed = tracker_seed(per, frames, query, options(all=True))
        if seed is not None:
            for box in seed[1]:
                yield per.video_masks(frames, seed[0], box[None])

    return _tracks(per, frames, ("instances", query), follow)


def tracked(per, frames, a, at=None):
    """(object pixels, protected pixels) [N, H, W] in every frame, each object followed by the tracker (with
    a.near, the instance nearest its point in frame `at`); the object's pixels exclude protected ones, and a
    protected instance that is the object itself (each is followed on its own) is not protected."""
    whole = track_masks(per, frames, a.query, a, at=at)
    guard = np.zeros(frames.shape[:3], bool)
    for q in a.protect:
        guard |= not_target(instance_tracks(per, frames, q), whole, at if a.near else None)
    for q in a.minus:
        guard |= track_masks(per, frames, q, options(all=True), small=True)
    region = whole & np.stack([hue_mask(f, a) for f in frames]) if a.hue else whole
    return region & ~guard, guard


def frame_span(within, n):
    """The video frames [lo, hi) of `within` [t0, t1] seconds: from t0 to just before t1 (a shot's end is the next
    shot's start); all n frames without it."""
    if not within:
        return 0, n
    return max(0, round(within[0] * FPS)), min(n, round(within[1] * FPS))


@measure.image_mask_batch()
def region_masks(per, frames, query, pixels=False, _stage=nullcontext, **opts):
    """The object's cells and the protected cells, bool [F, gh, gw] each on the take's token or latent
    grid, from its RGB frames [N, h, w, 3] (per: a measure.Perception); with pixels and track, also the
    object's pixels in every frame [N, h, w]. With within, the frames outside it are not looked at."""
    # Pixel-only tracking and foreground guards do not need the generator's layout code.
    from freedirector.inference.sampler import canvas
    a = options(**opts)
    a.query = query
    h, w = frames[0].shape[:2]
    cv = canvas(w, h, len(frames))
    f_lat = cv.latent_frames
    gh, gw = cv.latent_hw if a.grid == "latent" else cv.grid[1:]
    own = viz.latent_frames(len(frames), f_lat)
    kept = viz.latents_in(*a.within, len(frames), f_lat) if a.within else [True] * f_lat
    lo, hi = frame_span(a.within, len(frames))
    if a.near and not a.track:
        raise ValueError("near names one instance for the tracker to follow from its time: give track too")
    if a.fill and not a.track:
        raise ValueError("fill adds the detector's masks where the tracker lost the object: give track too")
    if a.fill and a.near:
        raise ValueError("fill adds the instances the detector picks, not near's one: give one of them")
    if a.track:
        reg_px, grd_px = np.zeros(frames.shape[:3], bool), np.zeros(frames.shape[:3], bool)
        at = min(max(round(a.near[2] * FPS) - lo, 0), hi - lo - 1) if a.near else None
        if hi > lo:
            with _stage("track_pixels"):
                reg_px[lo:hi], grd_px[lo:hi] = tracked(per, frames[lo:hi], a, at)
        for i in [fr[len(fr) // 2] for fr in own if lo <= fr[len(fr) // 2] < hi] if a.fill else ():
            with _stage("frame_masks"):
                r, g = frame_masks(per, frames[i], a)
            grd_px[i] |= g
            reg_px[i] = (reg_px[i] | r) & ~grd_px[i]
        looked = own                                 # every frame a latent frame decodes: tracked already
        masks_of = lambda i: (reg_px[i], grd_px[i])
    else:
        reg_px, cache = None, {}
        looked = [fr[len(fr) // 2:len(fr) // 2 + 1] for fr in own]
        empty = np.zeros((h, w), bool)

        def masks_of(i):
            if not lo <= i < hi:
                return empty, empty
            if i not in cache:
                with _stage("frame_masks"):
                    cache[i] = frame_masks(per, frames[i], a)
            return cache[i]

    share = lambda m: F.adaptive_avg_pool2d(torch.from_numpy(m).float()[None, None], (gh, gw))[0, 0]
    out = torch.zeros(f_lat, gh, gw, dtype=torch.bool)
    guard = torch.zeros(f_lat, gh, gw, dtype=torch.bool)
    for f, picked in enumerate(looked):
        if not kept[f]:
            continue
        reg = np.zeros((h, w), bool)
        grd = np.zeros((h, w), bool)
        near = {min(len(frames) - 1, max(0, c + d)) for c in picked for d in range(-a.window, a.window + 1)}
        for i in sorted(near):
            r, g = masks_of(i)
            reg |= r
            grd |= g
        # A cell on the boundary goes to the object covering more of it: any visible part of the
        # edited object is re-rendered (a held sliver would leave its old outline as a ghost);
        # a cell is protected only where a protected object is at least 30% and dominates.
        rs, gs = share(reg), share(grd)
        out[f] = (rs >= a.min_share) & (rs >= gs)
        guard[f] = (gs >= 0.3) & (gs > rs)
    if a.dilate or a.temporal:
        k, d = a.temporal, a.dilate
        out = F.max_pool3d(out.float()[None, None], (2 * k + 1, 2 * d + 1, 2 * d + 1), stride=1,
                           padding=(k, d, d))[0, 0] > 0.5
        out &= torch.tensor(kept)[:, None, None]      # temporal growth stays in `within`: never into the next shot
    return (out & ~guard, guard, reg_px) if pixels else (out & ~guard, guard)


def save_pixels(path, px):
    """Bool pixel masks [N, h, w] as a small .npz (bits packed along the rows)."""
    np.savez_compressed(path, bits=np.packbits(px, axis=-1), shape=np.array(px.shape))


def load_pixels(path):
    with np.load(path) as z:
        n, h, w = (int(v) for v in z["shape"])
        # Unpacked bits are already one byte each and exactly zero or one.
        return np.unpackbits(z["bits"], axis=-1, count=w).view(bool).reshape(n, h, w)


def overlay(frames, out, guard, path):
    """The mask (magenta) and the protected cells (green) over four frames where the mask has cells (any four if
    it has none), for a visual check."""
    h, w = frames[0].shape[:2]
    f_lat, gh, gw = out.shape
    own = viz.latent_frames(len(frames), f_lat)
    on = out.flatten(1).any(1).nonzero().flatten().numpy()
    picks = on[np.linspace(0, len(on) - 1, 4).round().astype(int)] if len(on) else np.linspace(0, f_lat - 1, 4)
    tiles = []
    for f in sorted({int(round(p)) for p in picks}):
        rgb = frames[own[f][len(own[f]) // 2]].astype(np.float32)
        up = out[f].float().repeat_interleave(h // gh, 0).repeat_interleave(w // gw, 1).numpy()[:h, :w, None]
        gd = guard[f].float().repeat_interleave(h // gh, 0).repeat_interleave(w // gw, 1).numpy()[:h, :w, None]
        tiles.append((rgb * (1 - 0.5 * up - 0.3 * gd) + np.array([255, 0, 255]) * 0.5 * up
                      + np.array([0, 255, 0]) * 0.3 * gd).astype(np.uint8))
    Image.fromarray(np.concatenate(tiles, 1)).resize((len(tiles) * 480, round(h * 480 / w))).save(path)


def make(per, video, out, query, _stage=nullcontext, **opts):
    """Write the object's mask of a take's video to `out` (.pt), its protected cells to <out>_guard.pt
    (same grid), with track its pixels in every frame to <out>_px.npz, and the overlay to <out>.png;
    returns a one-line summary."""
    from freedirector.codecs import viz
    with _stage("load_frames"):
        frames = viz.read_video(video)
    with _stage("region_grid"):
        mask, guard, px = region_masks(per, frames, query, pixels=True, _stage=_stage, **opts)
    # The grid is the cache marker. Write its dependencies first.
    with _stage("store_region"):
        with atomic_output(out[:-3] + "_guard.pt") as temp:
            torch.save(guard, temp)
        if px is not None:
            with atomic_output(out[:-3] + "_px.npz") as temp:
                save_pixels(temp, px)
        with atomic_output(out[:-3] + ".png") as temp:
            overlay(frames, mask, guard, temp)
        with atomic_output(out) as temp:
            torch.save(mask, temp)
    n = mask.flatten(1).sum(1)
    return (f"{out}: {options(**opts).grid} grid {mask.shape[1]}x{mask.shape[2]}, {mask.float().mean():.1%} of cells, "
            f"per frame min {int(n.min())} max {int(n.max())}, protected {guard.float().mean():.1%}")
