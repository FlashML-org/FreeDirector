# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Finishing a removal draft: steady fills, a subject's flow against the clip, the patch the model draws
for what no frame shows, and keyed polygon retouches from a donor."""
import numpy as np

from freedirector.codecs.clip import FPS
from .masks import _cv, _membrane, _threads, grow, soft
from .movers import _paste


def steady(frames, hole, span=3, grain=0.6, off=10.0, matte=None, workers=None):
    """A fill made frame by frame, held still in time. Each frame's fill has its own sources and its own tone, so
    under a moving camera a seam between two sources, a patch's tone or a shard of something passing behind
    jumps from frame to frame. Here the `span` frames before and after are brought onto each frame by the dense
    flow between the two (the object is out of them, so the flow is the background's), and the hole takes the
    median of them and itself: what one frame alone shows goes, what they agree on stays. The median of warped
    frames is a little soft, so the frame's own finest detail (finer than `grain` px) is laid back over it. A
    neighbour whose flow does not fit on the ring round the hole (more than `off` grey levels there) is left out,
    and so is what a neighbour brings from the clip's bars (matte [H, W], matte's: the frame's own there).
    frames [N, H, W, 3] with their holes [N, H, W]; returns the frames, changed in the holes only."""
    cv2 = _cv()
    n = min(len(frames), len(hole))
    h, w = hole.shape[1:]
    if span < 1 or n < 3:
        return frames
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames[:n]]
    bars = None if matte is None else matte.astype(np.float32)
    out = frames.copy()

    def one(i):
        # Keep the full motion context. Only resample colours and bars at destinations we use.
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        x, y, bw, bh = cv2.boundingRect(grow(hole[i], 20).astype(np.uint8))
        c = np.s_[y:y + bh, x:x + bw]
        gx = np.arange(x, x + bw, dtype=np.float32)
        gy = np.arange(y, y + bh, dtype=np.float32)[:, None]
        own = frames[i][c].astype(np.float32)
        ring = (grow(hole[i], 16) & ~grow(hole[i], 3))[c]
        if matte is not None:
            ring &= ~matte[c]
        check = ring.sum() > 50
        stack = [own]
        for j in range(max(0, i - span), min(n, i + span + 1)):
            if j == i:
                continue
            flow = dis.calc(gray[i], gray[j], None)[c]
            tx, ty = gx + flow[..., 0], gy + flow[..., 1]
            near = cv2.remap(frames[j], tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            if bars is not None:
                barred = cv2.remap(bars, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0
                near[barred] = own[barred]
            if check and np.abs(near - own).mean(-1)[ring].mean() > off:
                continue
            stack.append(near)
        if len(stack) < 3:
            return
        still = np.median(np.stack(stack), 0)
        if grain:
            still = still + own - cv2.GaussianBlur(own, (0, 0), grain) - (still - cv2.GaussianBlur(still, (0, 0), grain))
        a = soft(hole[i], 1.5)[c][..., None]
        out[i][c] = np.clip(a * still + (1 - a) * own, 0, 255).round().astype(np.uint8)

    _threads(one, [i for i in range(n) if hole[i].any()], workers)
    return out


def subject_flow(take, run, take_masks, run_masks, camera=None, agree=1.0, least=50):
    """How a subject moves in an edit (`run`) against the clip (`take`), frame to frame, by the dense flow (DIS) of
    each video inside its own outline (the tracker's masks, bool [N, H, W]; frames uint8 [N, H, W, 3] on one canvas).
    An outline check sees where the subject is; this sees how its pixels move inside it (a limb, a turn, a slower
    walk). For each frame i to i+1, on the pixels both outlines hold where each video's flow comes back from i+1
    within `agree` px: the mean distance between the two flows (`epe_px`), the distance between their medians
    (`shift_px`), and the subject's own motion in the take (`own_px`: its median flow less the camera's; camera:
    motion's matrices to the reference frame, None for a still one). A frame with fewer than `least` such pixels
    is None. Returns (per frame i a record or None, a summary: the frames read, the median and 90th percentile of
    epe_px, the median own_px, and `relative`, the median epe_px per px the subject moved, at least 0.5)."""
    cv2 = _cv()
    n = min(len(take), len(run), len(take_masks), len(run_masks))
    h, w = take_masks.shape[1:]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    gray = lambda f: cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    length = lambda v: np.hypot(v[..., 0], v[..., 1])

    def flow(frames, i):
        a, b = gray(frames[i]), gray(frames[i + 1])
        f, r = dis.calc(a, b, None), dis.calc(b, a, None)
        back = np.stack([cv2.remap(r[..., k], gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR) for k in (0, 1)], -1)
        return f, length(f + back) < agree

    def background(i):
        if camera is None:
            return np.zeros((h, w, 2), np.float32)
        m = np.linalg.inv(camera[i + 1]) @ camera[i]
        d = m[2, 0] * gx + m[2, 1] * gy + m[2, 2]
        return np.stack([(m[0, 0] * gx + m[0, 1] * gy + m[0, 2]) / d - gx,
                         (m[1, 0] * gx + m[1, 1] * gy + m[1, 2]) / d - gy], -1)

    rows = []
    for i in range(n - 1):
        both = take_masks[i] & run_masks[i]
        if both.sum() < least:
            rows.append(None)
            continue
        (ft, kt), (fr, kr) = flow(take, i), flow(run, i)
        ok = both & kt & kr
        if ok.sum() < least:
            rows.append(None)
            continue
        own = length((ft - background(i))[take_masks[i] & kt])
        rows.append({"frame": i, "pixels": int(ok.sum()), "epe_px": round(float(length(ft[ok] - fr[ok]).mean()), 2),
                     "shift_px": round(float(length(np.median(ft[ok], 0) - np.median(fr[ok], 0))), 2),
                     "own_px": round(float(np.median(own)), 2)})
    read = [r for r in rows if r]
    if not read:
        return rows, {"frames": 0}
    epe, own = np.array([r["epe_px"] for r in read]), np.array([r["own_px"] for r in read])
    return rows, {"frames": len(read), "epe_px": round(float(np.median(epe)), 2),
                  "epe_p90": round(float(np.percentile(epe, 90)), 2), "own_px": round(float(np.median(own)), 2),
                  "relative": round(float(np.median(epe / np.maximum(own, 0.5))), 3)}


def plate_patch(background, known, scale=2, margin=7, needed=None):
    """The plate's largest never-seen patch, ready for the model: a crop of the plate around it at 1/scale of the
    frame, enlarged to the frame (so the patch has scale^2 times the pixels), its unknown pixels marked. needed:
    the plate's pixels a hole asks for; a never-seen place no frame needs (a corner the camera left) is no patch.
    Returns a dict (image uint8 [H, W, 3], unknown bool [H, W], box (x0, y0, cw, ch), start: the plate with every
    unknown pixel blurred in from its surroundings, unknown_full: the crop's unknown pixels in the plate, outside:
    the count of unknown pixels outside the crop) or None when everything needed is known."""
    cv2 = _cv()
    h, w = known.shape
    every = cv2.dilate((~known).astype(np.uint8), np.ones((margin, margin), np.uint8))
    unk = every if needed is None else cv2.dilate((~known & needed).astype(np.uint8), np.ones((margin, margin), np.uint8))
    if not unk.any():
        return None
    start = cv2.inpaint(np.clip(background, 0, 255).astype(np.uint8), every * 255, 7, cv2.INPAINT_TELEA)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(unk)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, _ = stats[k]
    cw, ch = w // scale, h // scale
    x0 = int(np.clip(x + bw // 2 - cw // 2, 0, w - cw))
    y0 = int(np.clip(y + bh // 2 - ch // 2, 0, h - ch))
    crop = cv2.resize(start[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LANCZOS4)
    cu = cv2.resize(unk[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    inside = np.zeros((h, w), bool)
    inside[y0:y0 + ch, x0:x0 + cw] = unk[y0:y0 + ch, x0:x0 + cw].astype(bool)
    return dict(image=crop, unknown=cu, box=(x0, y0, cw, ch), start=start, unknown_full=inside,
                outside=int(unk.sum() - inside.sum()))


def drawing(frames, unknown):
    """The model's drawing of a patch in a still clip [N, H, W, 3]: (the median of its frames, the first and last
    four left out of a clip of more than 12; how much it flickers, the mean difference of the frames from it on the
    `unknown` pixels; how busy it is there, mean chroma plus edge strength in CIELAB)."""
    cv2 = _cv()
    fr = frames.astype(np.float32)
    core = fr[4:-4] if len(fr) > 12 else fr
    med = np.median(core, 0)
    lab = cv2.cvtColor(med.round().astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    edges = np.abs(cv2.Laplacian(lab[..., 0], cv2.CV_32F))
    busy = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)[unknown].mean() + edges[unknown].mean()
    return med, float(np.abs(core - med)[:, unknown].mean()), float(busy)


def plate_done(patch, drawn):
    """The completed plate: the model's drawing of the patch (uint8 [H, W, 3], at the crop's scale: the median of
    the frames it rendered) brought back down into the plate on the patch's unknown pixels."""
    cv2 = _cv()
    h, w = patch["unknown"].shape
    x0, y0, cw, ch = patch["box"]
    # the model draws the patch in a light of its own: the step between the plate just outside the patch and the
    # drawing just inside it is carried across the patch and taken off, so the drawing joins the plate's tone
    unk = patch["unknown"].astype(bool)
    inner, outer = unk & ~grow(unk, -4), grow(unk, 4) & ~unk
    mean = lambda img, m: cv2.GaussianBlur(img.astype(np.float32) * m[..., None], (0, 0), 4.0) / np.maximum(
        cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4.0), 1e-3)[..., None]
    step = mean(patch["image"], outer) - mean(drawn, inner)
    drawn = np.clip(drawn.astype(np.float32) + _membrane(step, inner) * unk[..., None], 0, 255)
    wb = soft(grow(patch["unknown"], 6), 3.0)[..., None]
    big = (wb * drawn + (1 - wb) * patch["image"]).round().astype(np.uint8)
    small = cv2.resize(big, (cw, ch), interpolation=cv2.INTER_AREA)
    done = patch["start"].copy()
    wf = soft(grow(patch["unknown_full"], 3), 1.5)[y0:y0 + ch, x0:x0 + cw, None]
    done[y0:y0 + ch, x0:x0 + cw] = (wf * small + (1 - wf) * done[y0:y0 + ch, x0:x0 + cw]).round().astype(np.uint8)
    return done


def _broad(image, radius):
    """A Gaussian blur of `radius` px; a wide one is made at reduced resolution, where it costs a small fraction and
    looks the same (the blur hides the resampling)."""
    cv2 = _cv()
    if radius < 4:
        return cv2.GaussianBlur(image, (0, 0), radius)
    h, w = image.shape[:2]
    size = (max(1, round(3 * w / radius)), max(1, round(3 * h / radius)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (w, h))


def _patch_keys(keys, n=None):
    """A retouch patch's polygon in each frame it covers: keys are [frame, x1, y1, x2, y2, ...] (at least three
    vertices, the same number in every key, frames increasing inside the clip of `n` frames); between two keys every
    vertex moves on a straight line, and the last key's frame is included. Yields (frame, vertices [K, 2])."""
    if not keys or any(not isinstance(k, (list, tuple)) or len(k) != len(keys[0]) or len(k) < 7 or len(k) % 2 == 0
                       for k in keys):
        raise ValueError("all patch keys must have the same number of vertices, at least three")
    times = [k[0] for k in keys]
    if (any(isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t)
            or int(t) != t or t < 0 or (n is not None and t >= n) for t in times)
            or min(np.diff(times), default=1) <= 0):
        raise ValueError("patch frames must increase within the draft")
    poly = np.float32(keys)[:, 1:].reshape(len(times), -1, 2)
    if not np.isfinite(poly).all():
        raise ValueError("patch coordinates must be finite")
    for i in range(len(times) - 1):
        steps = int(times[i + 1] - times[i])
        for j in range(steps):
            yield int(times[i]) + j, poly[i] + (poly[i + 1] - poly[i]) * (j / steps)
    yield int(times[-1]), poly[-1]


def _validate_patch_header(patch, n=None, *, plate_shapes=None, frame_shape=None):
    """Validate per-patch donor, shutter, plate, and offset/points metadata shared by preview and execution."""
    if not isinstance(patch, dict) or "keys" not in patch:
        raise ValueError("each patch must be a dict with keys")
    motion = np.float32(patch.get("shutter", [0, 0, 0]))
    if motion.shape != (3,) or not np.isfinite(motion).all() or abs(motion[2]) >= 2:
        raise ValueError("shutter needs dx, dy and a fractional scale change under two")
    still = patch.get("plate")
    if still is not None:
        if "frame" in patch or patch.get("draft"):
            raise ValueError("a plate replaces the donor clip and frame")
        if plate_shapes is not None:
            if not plate_shapes or still not in plate_shapes:
                raise ValueError("the plate must match the draft")
            if frame_shape is not None and plate_shapes[still][:2] != frame_shape[:2]:
                raise ValueError("the plate must match the draft")
    ref = patch.get("frame")
    if ref is not None:
        if isinstance(ref, bool) or not isinstance(ref, int) or ref < 0 or (n is not None and ref >= n):
            raise ValueError("donor frame outside the source")
    offset = np.float32(patch.get("offset", [0, 0]))
    if offset.shape != (2,) or not np.isfinite(offset).all():
        raise ValueError("offset must be two finite pixel coordinates")
    return motion, still, ref, offset


def _check_patch_geometry(poly, patch, offset):
    """Validate polygon triangle area and donor affine/perspective mapping for one keyed frame."""
    cv2 = _cv()
    if abs(cv2.contourArea(poly[:3])) < .5:
        raise ValueError("the first three patch points must form a triangle")
    if "points" in patch:
        raw_pts = np.float32(patch["points"])
        if raw_pts.ndim != 1 or len(raw_pts) % 2 != 0 or not np.isfinite(raw_pts).all():
            raise ValueError("supply three or four donor points")
        donor = raw_pts.reshape(-1, 2)
    else:
        donor = np.float32(poly[:3] + offset)
    if len(donor) == 4:
        if len(poly) < 4 or not cv2.isContourConvex(poly[:4]) or not cv2.isContourConvex(donor):
            raise ValueError("perspective requires four ordered convex corners")
    elif len(donor) != 3:
        raise ValueError("supply three or four donor points")
    return donor


def inspect_patches(patches, shape=None, *, visible_interval=None, plate_shapes=None):
    """Validate patches through _patch_keys and return bounded metadata-only preview records (zero video decode)."""
    if not isinstance(patches, list) or not patches:
        raise ValueError("patches must be a non-empty list")
    n = shape[0] if shape is not None else None
    frame_shape = shape[1:] if shape is not None else None
    vis = None
    if visible_interval is not None and len(visible_interval) == 2:
        vis = (int(visible_interval[0]), int(visible_interval[1]))
    reports = []
    for idx, patch in enumerate(patches):
        motion, still, ref, offset = _validate_patch_header(
            patch, n, plate_shapes=plate_shapes, frame_shape=frame_shape,
        )
        if ref is not None and vis is not None and ref >= vis[1]:
            raise ValueError("donor frame inside alignment tail padding")
        xs_min = ys_min = float("inf")
        xs_max = ys_max = float("-inf")
        first_t = last_t = None
        for t, poly in _patch_keys(patch["keys"], n):
            _check_patch_geometry(poly, patch, offset)
            if first_t is None:
                first_t = t
            last_t = t
            xs_min = min(xs_min, float(poly[:, 0].min()))
            ys_min = min(ys_min, float(poly[:, 1].min()))
            xs_max = max(xs_max, float(poly[:, 0].max()))
            ys_max = max(ys_max, float(poly[:, 1].max()))
        covered = [int(first_t), int(last_t) + 1]
        if still is not None:
            donor_source, donor_timing = "plate", "plate"
        else:
            donor_source = "draft" if patch.get("draft") else "source"
            donor_timing = "fixed_frame" if ref is not None else "same_time"
        has_points = "points" in patch
        mapping = ("points_perspective" if has_points and len(patch["points"]) == 8
                   else "points_affine" if has_points else "offset")
        row = {
            "index": idx,
            "donor_source": donor_source,
            "donor_timing": donor_timing,
            **({"donor_frame": ref, "donor_time_s": round(ref / FPS, 3)} if ref is not None else {}),
            "mapping": mapping,
            "points_supersede_offset": bool(has_points and "offset" in patch),
            "key_count": len(patch["keys"]),
            "covered_interval": covered,
            "proposed_polygon_bounds_px": [round(xs_min, 2), round(ys_min, 2), round(xs_max, 2), round(ys_max, 2)],
            "constraints": {
                "feather": patch.get("feather", 2),
                "opacity": patch.get("opacity", 1),
                "texture": patch.get("texture", 0),
                "has_shutter": bool(motion.any()),
                "has_bias": bool(patch.get("bias") and any(patch["bias"])),
                "has_highlights": bool(patch.get("highlights")),
                "has_sharp": bool(patch.get("sharp")),
            },
        }
        if vis is not None:
            lo, hi = max(covered[0], vis[0]), min(covered[1], vis[1])
            if lo < hi:
                row["visible_interval"] = [lo, hi]
                row["visible_first"] = lo
                row["visible_last"] = hi - 1
                row["visible_frame_count"] = hi - lo
                row["destination_times_s"] = [round(lo / FPS, 3), round((hi - 1) / FPS, 3)]
            else:
                row["visible_interval"] = None
                row["visible_frame_count"] = 0
        reports.append(row)
    return reports


def _expose(sample, alpha, pivot, motion):
    """A patch as a camera would record it while it moves during the exposure: its colour and its coverage moved
    together over `motion` = (dx, dy, zoom) and averaged, the keyed pose in the middle of the travel. The zoom
    scales about `pivot` (the patch's top centre), so a walker's feet travel further than the head. Colour is
    averaged premultiplied by coverage, so what lies outside a cut-out does not bleed into the moving shape.
    Returns (colour [h, w, 3], coverage [h, w])."""
    cv2 = _cv()
    h, w = alpha.shape
    dx, dy, zoom = motion
    distance = np.hypot(dx, dy) + abs(zoom) * np.hypot(h, w)
    count = int(np.clip(np.ceil(distance), 2, 65))
    rgba = np.dstack((sample * alpha[..., None], alpha))
    total = np.zeros_like(rgba)
    for time in (np.arange(count) + .5) / count - .5:
        shift = (motion[:2] - zoom * pivot) * time
        scale = 1 + zoom * time
        matrix = np.float32([[scale, 0, shift[0]], [0, scale, shift[1]]])
        total += cv2.warpAffine(rgba, matrix, (w, h), flags=cv2.INTER_LINEAR)
    weight = total[..., 3]
    return total[..., :3] / np.maximum(weight[..., None], 1e-6), weight / count


def retouch(frames, draft, patches, plates=None, *, limit=None, match_tone=False, misses=None, stats=None):
    """A removal draft refined by patches, in order: each patch is a polygon keyed over frames (_patch_keys) whose
    pixels are replaced by a donor's. The donor is the original clip (default; `draft`: the draft itself), in the
    same frame or a fixed `frame`, or a still `plate` (a png, e.g. plate_complete's) given in `plates`, at the
    polygon's own place moved by `offset`, or warped onto it from donor `points`: three (an affine map of the first
    three vertices, which carries a view of a place from another frame where the camera has moved) or four (a
    perspective map of the first four, for a plane seen at another angle). A removal by layers is right almost
    everywhere; what is left is local (a ghost of the outline, a line that does not continue, a flat patch), and a
    person or an agent that sees it can name the place and where a clean view of it is: this applies exactly that,
    with the warp held to the polygon's feathered edge (`feather` px). `texture` (> 0) takes only the donor's detail
    finer than that blur and keeps the draft's colour; `sharp` adds (or, negative, removes) fine detail; `bias` adds
    RGB levels; `highlights` takes that share off what lies above mid-grey; `opacity` blends; `shutter` (dx, dy,
    zoom) smears the patch as a camera's exposure would (_expose): a cut-out of a walker in a long exposure.
    frames, draft: uint8 [N, H, W, 3] of the same shape. A boolean limit clips the final write, even after
    exposure and feathering. match_tone estimates a smooth colour correction from the surrounding draft
    outside the limit. On insufficient evidence retain the requested clone and record the frame in misses.
    Returns the refined draft."""
    cv2 = _cv()
    if frames.shape != draft.shape:
        raise ValueError("the draft must match the source")
    n, h, w = frames.shape[:3]
    if limit is not None and (not isinstance(limit, np.ndarray) or limit.shape != (n, h, w) or limit.dtype != bool):
        raise ValueError("the retouch limit must be a boolean mask on the draft's frame grid")
    if match_tone and limit is None:
        raise ValueError("match_tone needs masks to identify the surrounding background")
    plate_shapes = {k: v.shape for k, v in (plates or {}).items()}
    applied_frames, applied_pixels = set(), 0
    out = draft.copy()
    for patch in patches:
        motion, still, ref, offset = _validate_patch_header(
            patch, n, plate_shapes=plate_shapes, frame_shape=draft.shape[1:],
        )
        src = draft if patch.get("draft") else frames
        radius = patch.get("feather", 2)
        blur = patch.get("texture", 0)
        pad = int(np.ceil(max(3 * radius, 3 * blur, 6)))
        for t, poly in _patch_keys(patch["keys"], n):
            donor = _check_patch_geometry(poly, patch, offset)
            x, y, dx, dy = cv2.boundingRect(poly)
            margin = pad
            if motion.any():
                travel = np.max(np.abs(motion[:2])) + abs(motion[2]) * (max(dx, dy) + pad)
                margin += int(np.ceil(travel * .5))
            r, b = min(w, x + dx + margin), min(h, y + dy + margin)
            x, y = max(0, x - margin), max(0, y - margin)
            if x >= r or y >= b:
                continue
            local = poly - np.float32([x, y])
            alpha = np.zeros((b - y, r - x), np.float32)
            cv2.fillPoly(alpha, [np.int32(np.rint(local * 16))], 1, shift=4)
            if radius:
                alpha = _broad(alpha, radius)
            if len(donor) == 4:
                m, warp = cv2.getPerspectiveTransform(local[:4], donor), cv2.warpPerspective
            else:
                m, warp = cv2.getAffineTransform(local[:3], donor), cv2.warpAffine
            view = plates[still] if still is not None else src[t if ref is None else ref]
            dest = out[t, y:b, x:r].astype(np.float32)
            sample = warp(view, m, (r - x, b - y), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT).astype(np.float32)
            if limit is not None:
                mask = limit[t, y:b, x:r]
                if not mask.any():
                    continue
                if match_tone and (mask & (alpha > 0)).any():
                    adjusted = _paste(sample, dest, mask, mask, sample, alpha > 0)
                    if adjusted is not None:
                        sample[mask] = adjusted[mask]
                    elif misses is not None:
                        misses.add(t)
            if blur:
                sample = _broad(dest, blur) + sample - _broad(sample, blur)
            if patch.get("sharp"):
                sample += patch["sharp"] * (sample - _broad(sample, 1.8))
            sample += np.float32(patch.get("bias", [0, 0, 0]))
            if patch.get("highlights"):
                sample -= np.maximum(sample - 128, 0) * patch["highlights"]
            if motion.any():
                pivot = np.float32([.5 * (local[:, 0].min() + local[:, 0].max()), local[:, 1].min()])
                sample, alpha = _expose(sample, alpha, pivot, motion)
            if limit is not None:
                if radius > 1:  # The first interior pixel is already a full pixel from the edge.
                    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
                    alpha *= np.minimum(distance, radius) / radius
                else:
                    alpha *= mask
            weight = (alpha * patch.get("opacity", 1))[..., None]
            if stats is not None:
                nz = int((weight[..., 0] > 0).sum())
                if nz:
                    applied_frames.add(t)
                    applied_pixels += nz
            out[t, y:b, x:r] = np.clip(dest + (sample - dest) * weight + .5, 0, 255)
    if stats is not None:
        stats["frames"] = sorted(applied_frames)
        stats["pixels"] = applied_pixels
    return out
