"""A subject's surface in a new colour with its own shading: the pixels a recolour paints, the old hues
sampled on it, and the tinted draft with its reflection."""
from contextlib import nullcontext

import numpy as np

from .masks import _cv, _local, _lum, behind, grow, soft


def body_weights(frames, subject, select="dominant", sample=40000, seed=0):
    """Which of the subject's pixels are the surface to recolour, weights [N, H, W] in 0..1.
    all: every pixel of it. dominant: the pixels of its largest colour class (k-means, k = 3, in CIELAB), which
    leaves a vehicle's windows, tyres and lamps or an animal's eyes as they are, and of each class of its hue when
    both are clearly coloured (a cardboard box in light and in shade). bright: its bright, nearly grey pixels (a white
    or silver surface). neutral: grey material in light and shade, excluding saturated accents."""
    cv2 = _cv()
    if select == "all":
        return subject.astype(np.float32)
    if select == "neutral":
        out = np.zeros(subject.shape, np.float32)
        for frame, mask, weight in zip(frames, subject, out):
            if mask.any():
                lab = cv2.cvtColor(frame[mask][None], cv2.COLOR_RGB2LAB)[0]
                ab = lab[:, 1:].astype(np.float32) - 128
                # A soft chroma boundary keeps shading continuous through mild colour casts.
                weight[mask] = np.clip((30 - np.linalg.norm(ab, axis=1)) / 12, 0, 1)
        return out
    if select == "bright":
        out = np.zeros(subject.shape, np.float32)
        for frame, mask, weight in zip(frames, subject, out):
            if mask.any():
                pixels = frame[mask].astype(np.float32)
                chroma = np.ptp(pixels, axis=-1)
                light = np.clip((_lum(frame)[mask] - 95) / 50, 0, 1)
                weight[mask] = light * np.clip((60 - chroma) / 30, 0, 1)
        return out
    if select != "dominant":
        raise ValueError(f"select {select!r}: all, dominant, neutral or bright")
    if np.count_nonzero(subject) < 50:
        return subject.astype(np.float32)
    # Cluster only the tracked pixels, in the same frame and scanline order as the full images.
    lab = [cv2.cvtColor(f[m][None], cv2.COLOR_RGB2LAB)[0].astype(np.float32) if m.any() else None
           for f, m in zip(frames, subject)]
    pts = np.concatenate([p for p in lab if p is not None])
    rng = np.random.default_rng(seed)
    pick = pts[rng.choice(len(pts), min(sample, len(pts)), replace=False)]
    _, labels, centres = cv2.kmeans(pick, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                                    cv2.KMEANS_PP_CENTERS)
    main = np.bincount(labels[:, 0], minlength=3).argmax()
    # a coloured surface in light and in shade falls into two or three lightness classes of one hue, all of them its
    # surface; on a grey or black one lightness is all that tells the parts apart (the windows, the tyres)
    ab = centres[:, 1:] - 128.0
    chroma, hue = np.hypot(ab[:, 0], ab[:, 1]), np.degrees(np.arctan2(ab[:, 1], ab[:, 0]))
    turn = np.abs((hue - hue[main] + 180) % 360 - 180)
    same = np.flatnonzero((np.arange(len(centres)) == main) | ((chroma >= 10) & (chroma[main] >= 10) & (turn <= 30)))
    out = np.zeros(subject.shape, np.float32)
    for i, (l, m) in enumerate(zip(lab, subject)):
        if l is not None:
            d = np.linalg.norm(l[:, None] - centres[None], axis=-1)
            out[i][m] = np.isin(d.argmin(-1), same)
    return out


def source_hues(frames, subject, limit=3, sample=40000):
    """Observed chromatic swatches in a track. Include a point to distinguish the intended surface from spill.

    Rank by chroma mass in a circular window. Suppress neighbouring peaks within the strong
    match angle of tint_hue. No colour word, subject identity or preferred swatch is inferred.
    """
    locations, colours = [], []
    stride = max(1, int(np.ceil(np.count_nonzero(subject) / sample)))
    height, width = subject.shape[1:]
    offset = 0
    for i, (rgb, mask) in enumerate(zip(frames, subject)):
        indices = np.flatnonzero(mask)
        take = indices[offset::stride]
        offset = (offset - len(indices)) % stride
        if len(take):
            y, x = np.divmod(take, width)
            locations.append(np.column_stack([np.full_like(x, i), x, y]))
            colours.append(rgb[y, x])
    if not locations:
        return []
    loc, rgb = np.concatenate(locations), np.concatenate(colours).astype(np.float32)
    chroma = np.ptp(rgb, axis=1)
    ok = chroma >= 30  # tint_hue's full chroma weight
    r, g, b = rgb.T
    hue = np.rint(np.degrees(np.arctan2(np.sqrt(3) * (g-b), 2*r-g-b))).astype(int) % 360
    angle = np.degrees(np.arccos(.9))
    bins = np.arange(360)
    window = np.maximum(0, 1 - np.minimum(bins, 360-bins)/angle)
    swatches = []
    while len(swatches) < limit and ok.any():
        hist = np.bincount(hue[ok], weights=chroma[ok], minlength=360)
        score = np.convolve(np.tile(hist, 2), window, mode="full")[360:720]
        peak = score.argmax()
        distance = np.abs((hue-peak+180) % 360 - 180)
        group = ok & (distance <= angle)
        typical = np.median(rgb[group], axis=0)
        j = np.argmin(np.where(group, np.sum((rgb - typical)**2, axis=1), np.inf))
        frame, x, y = map(int, loc[j])
        swatches.append(dict(rgb=[round(float(c)/255, 4) for c in rgb[j]], frame=frame,
                             xy=[round((x+.5)/width, 4), round((y+.5)/height, 4)],
                             sample_share=float(f"{group.mean():.4g}")))
        ok &= ~group
    return swatches


def _extend_hue(frames, subject, weight, distance, keep, box):
    """Recover small missed islands of the same pigment near a tracked surface.

    Estimate a robust hue band from the strongest matches over the whole clip. Widen only
    outside the original support, within reach of real matches in that particular frame.
    A small circular band accommodates hue wrapping and fades before nearby colours.
    """
    cv = _cv()
    histogram = np.zeros(180, np.int64)
    for frame, w in zip(frames, weight):
        strong = w >= .95
        if strong.any():
            hue = cv.cvtColor(frame[strong].reshape(-1, 1, 3), cv.COLOR_RGB2HSV)[:, 0, 0]
            histogram += np.bincount(hue, minlength=180)
    if not histogram.any():
        return
    # Unwrap about the mode, then use the median and median absolute deviation. Two degrees per HSV bin.
    bins = np.arange(180)
    mode = histogram.argmax()
    centre = (np.searchsorted(np.roll(histogram, 90-mode).cumsum(), histogram.sum()/2) + mode-90) % 180
    delta = np.abs((bins-centre+90) % 180 - 90)
    mad = np.searchsorted(np.bincount(delta, weights=histogram).cumsum(), histogram.sum()/2)
    # Use degrees throughout. Even with a broad distribution the fade must finish inside
    # the high-confidence angle. Extending onto an adjacent colour also expands the repair mask.
    angle = np.degrees(np.arccos(.9))
    width = np.clip(3 * (2 * mad), angle / 4, angle / 2)
    confidence = np.clip(2 - (2 * delta) / width, 0, 1).astype(np.float32)
    for i, (frame, mask, w) in enumerate(zip(frames, subject, weight)):
        strong = w >= .95
        if not strong.any():
            continue
        d = cv.distanceTransform((~strong).astype(np.uint8), cv.DIST_L2, 5)
        near = (d <= distance) & ~mask
        if keep is not None:
            near &= ~keep[i]
        if box is not None:
            height, width_px = mask.shape
            x0, y0, x1, y1 = (int(v*s) for v, s in zip(box, (width_px, height, width_px, height)))
            near[:y0] = near[y1:] = False
            near[:, :x0] = near[:, x1:] = False
        if not near.any():
            continue
        rgb = frame[near]
        hue = cv.cvtColor(rgb.reshape(-1, 1, 3), cv.COLOR_RGB2HSV)[:, 0, 0]
        chroma = np.ptp(rgb, axis=1).astype(np.float32)
        edge = np.clip((distance + 1 - d[near]) / max(1, distance * .1), 0, 1)
        w[near] = confidence[hue] * np.clip((chroma-5)/25, 0, 1) * edge


def _matched_shade(pixels, colour, sample):
    """Map the sampled pigment to the chosen RGB and retain extra neutral light in mixed pixels."""
    sample = np.asarray(sample, np.float32)
    colour = np.asarray(colour, np.float32)
    pivot = max(1., float(sample.max()))
    saturation = np.ptp(sample) / pivot
    if not saturation:
        raise ValueError("sample needs a hue")
    value = pixels.max(-1, keepdims=True)
    amount = np.minimum(value, (value - pixels.min(-1, keepdims=True)) / saturation)
    shade = np.minimum(value / pivot, 1)
    light = np.maximum(value - pivot, 0) / max(255 - pivot, 1e-6)
    pigment = shade * colour + light * (255 - colour)
    return value - amount + (amount / np.maximum(value, 1)) * pigment


def _rgb_extrema(pixels):
    """Per-pixel range endpoints without a reduction over millions of three-element rows."""
    r, g, b = pixels.T
    return np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)


def tint_hue(frames, subject, colour, source_rgb, flatten=0.0, *, extend_px=0, keep=None, box=None,
             match_value=False, _stage=nullcontext):
    """Recolour a specified hue within the tracked surface. Both colours use RGB in 0..255.

    Project onto the plane perpendicular to grey. The direction there specifies the hue independently of
    brightness and neutral reflections. Fade the selection through intermediate hues and near-grey pixels.
    A single saturation reference across the clip keeps a highlight passing over the surface from pumping
    its colour. With match_value, the sampled old shade maps to the requested colour. Preserve
    darker folds and brighter highlights with the same two linear ramps in every frame.
    """
    axis = np.asarray(source_rgb, np.float32)
    if not np.ptp(axis):
        raise ValueError("source_rgb needs a hue. Use select=bright for a neutral surface.")
    axis = axis - axis.mean()
    axis /= np.linalg.norm(axis)
    with _stage("paint_hue_weights"):
        weight = np.zeros(subject.shape, np.float32)
        histogram = np.zeros(256, np.int64)
        for frame, mask, w in zip(frames, subject, weight):
            indices = np.flatnonzero(mask)
            if not len(indices):
                continue
            # One scan of the mask for gathering RGB and scattering the weights in row order.
            pix = np.take(frame.reshape(-1, 3), indices, axis=0).astype(np.float32)
            offset = pix - pix.mean(-1, keepdims=True)
            cosine = (offset @ axis) / np.maximum(np.linalg.norm(offset, axis=-1), 1)
            value, low = _rgb_extrema(pix)
            chroma = value - low
            # Full weight within ~26 degrees, none beyond 60. Ignore small colour errors in compressed greys.
            alpha = np.clip((cosine - .5) / .4, 0, 1) * np.clip((chroma - 5) / 25, 0, 1)
            w.ravel()[indices] = alpha
            saturation = chroma / np.maximum(value, 1)
            histogram += np.bincount((255 * saturation[alpha > .5]).round().astype(int), minlength=256)
    with _stage("paint_copy"):
        out = frames.copy()
    if not histogram.any():
        return out, weight
    if extend_px:
        _extend_hue(frames, subject, weight, extend_px, keep, box)
    # Map the strongly lit pigment to the target while retaining the neutral component of mixed pixels.
    ref = max(.25, np.searchsorted(histogram.cumsum(), .9 * histogram.sum()) / 255)
    colour = np.asarray(colour, np.float32)
    target = colour / 255
    with _stage("paint_hue_apply"):
        for frame, w in zip(out, weight):
            take = np.flatnonzero(w > 0)
            if not len(take):
                continue
            pixels = frame.reshape(-1, 3)
            pix = np.take(pixels, take, axis=0).astype(np.float32)
            if match_value:
                dyed = _matched_shade(pix, colour, source_rgb)
            else:
                high, low = _rgb_extrema(pix)
                value = high[:, None]
                amount = np.minimum(value, (high - low)[:, None] / ref)
                dyed = value - amount + amount * target
            if flatten:
                dyed += (colour - dyed) * flatten
            rgb = pix + w.ravel()[take, None] * (dyed - pix)
            pixels[take] = rgb.round().clip(0, 255).astype(np.uint8)
    return out, weight


def tint(frames, subject, colour, select="dominant", flatten=0.0, keep=None, edge=1.2, *, _stage=nullcontext):
    """The subject's surface in `colour` (r, g, b) with its own shading: each pixel's brightness relative to the
    surface's bright level multiplies the colour, so folds, panels and shadows carry over. flatten (0..1) evens
    out that relative brightness, for a patterned surface (a pinto's patches) that should come out plain.
    keep: pixels in front of the subject, left as they are. Returns the frames and the weights used."""
    with _stage("paint_weights"):
        if keep is None:
            w = body_weights(frames, subject, select)
        elif select == "all" and keep.shape == subject.shape:
            # Every unprotected pixel already has unit weight, including the rim. Keep
            # the temporary dilations and occlusion mask to one frame at a time.
            w = np.empty(subject.shape, np.float32)
            for mask, front, weight in zip(subject, keep, w):
                weight[:] = (mask | behind(mask, front)) & ~front if front.any() else mask
        else:
            subject = subject | behind(subject, keep)
            w = body_weights(frames, subject & ~keep, select)
            # Mixed pixels right at an occluder's edge can fall out of the colour class.
            rim = grow(keep, 3) & subject & ~keep
            w[rim] = 1.
    # Keep a single exposure for the whole clip. Limit temporary RGB arrays to one local window.
    with _stage("paint_exposure"):
        samples = [_lum(frame)[weight > .5] for frame, weight in zip(frames, w) if weight.any()]
        ref = (float(np.percentile(np.concatenate(samples), 90, overwrite_input=True))
               if any(p.size for p in samples) else 255.)
    del samples
    with _stage("paint_copy"):
        out = frames.copy()
    colour = np.asarray(colour, np.float32)
    exponent = 1. - flatten
    if select == "neutral":
        # A large lift otherwise magnifies every shadow and compression error
        # by target / ref. Keep unit luminance slope at the reference shade.
        exponent *= max(ref, 1.) / max(ref, float(_lum(colour)), 1.)
    with _stage("paint_shade"):
        for i, (frame, weight) in enumerate(zip(frames, w)):
            if not weight.any():
                continue
            alpha = soft(weight, edge)
            if keep is not None:
                alpha[keep[i]] = 0
            x, y, width, height = _cv().boundingRect((alpha > 0).astype(np.uint8))
            if width:
                region = np.s_[y:y+height, x:x+width]
                a = alpha[region]
                # Keep the original row width (and matrix-vector reduction order).
                light = _lum(frame[y:y+height])[:, x:x+width]
                if select == "neutral":
                    # Preserve dark fine detail when lifting a grey surface towards white.
                    local = _cv().GaussianBlur(light, (0, 0), 2)
                    detail = np.clip(1. - (local - light) / max(ref, 1.), 0, 1)
                    a = a * detail
                shade = np.clip(light / max(ref, 1.), 0., 1.15) ** exponent
                dyed, original = a * shade, 1 - a
                for c in range(3):
                    channel = dyed * colour[c] + original * frame[region][..., c]
                    out[i][region][..., c] = np.clip(channel, 0, 255).astype(np.uint8)
    return out, w


def tint_cast(frames, draft, subject, mirror, colour, body, flatten=0.0, strength=0.7, edge=2.0, *, sample=None):
    """A recoloured subject's reflection in the same colour: `draft` (tint's frames) with the pixels of `mirror`
    (cast's) painted as the surface was, by their own brightness against the surface's bright level, so the ripples
    carry over. A reflection's outline holds plain water too: each pixel is painted as far as it has the old
    surface's colour and not the water's around it (the local mean off the subject and the mirror), times
    `strength` (a reflection is never the full colour). With a sample the surface and mirror use the same
    brightness ramps. body: tint's weights. Returns the frames."""
    cv2 = _cv()
    out = draft.copy()
    if not ((body > 0.5).any() and mirror.any()):
        return out
    if sample is None:
        lum = _lum(frames)
        ref = float(np.percentile(lum[body > 0.5], 90))
    lab = lambda img: cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    old = np.median(np.concatenate([lab(f)[w > 0.5] for f, w in zip(frames, body) if (w > 0.5).any()]), 0)
    for i in range(len(frames)):
        if not mirror[i].any():
            continue
        water, wt = _local(frames[i], grow(mirror[i] | subject[i], 40) & ~grow(mirror[i] | subject[i], 3), 14.0)
        px, wa = lab(cv2.GaussianBlur(frames[i], (0, 0), 1.5)), lab(water)
        d_old, d_water = np.linalg.norm(px - old, axis=-1), np.linalg.norm(px - wa, axis=-1)
        like = np.where(wt > 0.02, d_water / np.maximum(d_water + d_old, 1.0), 1.0)
        a = (soft(mirror[i] & ~subject[i], edge) * np.clip(2 * like, 0, 1) * strength)[..., None]
        if sample is None:
            shade = np.clip(lum[i] / max(ref, 1.0), 0.0, 1.15) ** (1.0 - flatten)
            painted = a * shade[..., None] * np.asarray(colour, np.float32) + (1 - a) * draft[i].astype(np.float32)
            out[i] = np.clip(painted, 0, 255).astype(np.uint8)
        else:
            take = a[..., 0] > 0
            if take.any():
                dyed = _matched_shade(frames[i][take].astype(np.float32), colour, sample)
                if flatten:
                    dyed += (np.asarray(colour, np.float32) - dyed) * flatten
                painted = a[take] * dyed + (1 - a[take]) * draft[i][take]
                out[i][take] = np.clip(painted, 0, 255).round().astype(np.uint8)
    return out
