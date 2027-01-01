# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Pixel masks and the helpers every layer operation shares: morphology, soft edges, luminance, bilinear
sampling, warps, worker threads, membrane interpolation, and an edit set into the original (taken,
blend, despill)."""
import numpy as np



def _cv():
    try:
        import cv2
    except ImportError as e:                                   # an optional dependency: only the layer tools need it
        raise RuntimeError("layer operations need OpenCV: pip install opencv-python-headless") from e
    return cv2


def _kernel(r):
    return _cv().getStructuringElement(_cv().MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def grow(mask, r):
    """A mask [H, W] or masks [N, H, W] grown by r px (r < 0 shrinks)."""
    if r == 0:
        return mask.astype(bool)
    if mask.ndim == 3:
        out = np.empty(mask.shape, bool)
        for i, m in enumerate(mask):
            out[i] = grow(m, r)
        return out
    cv2 = _cv()
    op = cv2.dilate if r > 0 else cv2.erode
    return op(mask.astype(np.uint8), _kernel(abs(r))).astype(bool)


def down(mask, px, step=4):
    """A mask extended downwards by px: a walker's feet and the shadow under them, the ground under a vehicle."""
    out = mask.copy()
    for k in range(step, px + 1, step):
        out[..., k:, :] |= mask[..., :-k, :]
    return out


def filled(mask):
    """A mask [H, W] or masks [N, H, W] with the holes it encloses filled."""
    if mask.ndim == 3:
        return np.stack([filled(m) for m in mask])
    cv2 = _cv()
    out = np.zeros(mask.shape, np.uint8)
    outlines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, outlines, -1, 1, cv2.FILLED)
    return out.astype(bool) | mask


def drop_specks(mask):
    """Drop isolated 1-pixel specks that have no neighbors in a 7x7 spatial window and no adjacent-frame
    non-singleton support. Preserves thin lines, small >=2 px parts, nearby edge pixels, temporally supported tips,
    and pure point masks with no larger body."""
    m = np.asarray(mask, bool)
    if m.ndim == 2:
        return drop_specks(m[None])[0]
    if m.ndim != 3 or not m.any():
        return m
    # Only the adjacent frames can support a tip. Keep their connected pixels
    # in a rolling window instead of padding and combining eight clip-sized views.
    def connected(frame):
        p = np.pad(frame, 1)
        neighbours = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] |
            p[1:-1, :-2]               | p[1:-1, 2:] |
            p[2:, :-2]  | p[2:, 1:-1]  | p[2:, 2:]
        )
        return frame & neighbours

    if not any(connected(frame).any() for frame in m):
        return m  # A pure point track has no larger body anywhere in the clip.
    n, _, w = m.shape
    previous, current = None, connected(m[0])
    out = None
    for f, frame in enumerate(m):
        following = connected(m[f+1]) if f+1 < n else None
        for index in np.flatnonzero(frame & ~current):
            y, x = divmod(int(index), w)
            if frame[max(0, y-3):y+4, max(0, x-3):x+4].sum() > 1:
                continue
            near = np.s_[max(0, y-1):y+2, max(0, x-1):x+2]
            if ((previous is not None and previous[near].any())
                    or (following is not None and following[near].any())):
                continue
            if out is None:
                out = m.copy()
            out[f, y, x] = False
        previous, current = current, following
    return out if out is not None else m


def matte(frames, dark=16, share=0.99):
    """A letterboxed or pillarboxed clip's bars: the rows at its top and bottom and the columns at its sides dark in
    every channel (under `dark`) in nearly all (`share`) of their pixels over its frames. They are no picture:
    nothing is filled from them, nor into them. bool [H, W]; none for a clip that is dark all over."""
    dim = frames.max(-1) < dark
    rows, cols = dim.mean((0, 2)) >= share, dim.mean((0, 1)) >= share
    out = np.zeros(frames.shape[1:3], bool)
    if rows.all() or cols.all():
        return out
    top, bottom, left, right = (int(np.argmin(v)) for v in (rows, rows[::-1], cols, cols[::-1]))
    out[:top], out[len(rows) - bottom:], out[:, :left], out[:, len(cols) - right:] = True, True, True, True
    return out


def soft(mask, sigma):
    """A mask [H, W] or masks [N, H, W] blurred to weights in 0..1 (float32)."""
    if mask.ndim == 3:
        return np.stack([soft(m, sigma) for m in mask])
    w = _cv().GaussianBlur(mask.astype(np.float32, copy=False), (0, 0), sigma)
    w[w < 0.002] = 0                                              # below one grey level of any pixel: exactly off
    return w


def changed(original, edit, within, threshold=14.0, blur=2.0):
    """Where the edit shows something else than the original, inside `within` [N, H, W]: a CIELAB difference above
    `threshold` between the two after a blur of `blur` px (so a surface re-drawn with the same look does not
    count), specks dropped and small gaps closed. The part of a new subject the tracker missed (a head, an ear) and
    the leftovers of the old one (a bell under a cow's neck) are found this way."""
    cv2 = _cv()
    n = min(len(original), len(edit))
    out = np.zeros(within[:n].shape, bool)
    for i in range(n):
        if not within[i].any():
            continue
        a = cv2.cvtColor(cv2.GaussianBlur(original[i], (0, 0), blur), cv2.COLOR_RGB2LAB).astype(np.float32)
        b = cv2.cvtColor(cv2.GaussianBlur(edit[i], (0, 0), blur), cv2.COLOR_RGB2LAB).astype(np.float32)
        d = (np.linalg.norm(a - b, axis=-1) > threshold) & within[i]
        d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, _kernel(2))
        out[i] = cv2.morphologyEx(d, cv2.MORPH_CLOSE, _kernel(4)).astype(bool)
    return out


def taken(original, edit, take, keep=None, grow_px=4, rendered=None, reach=0, strong=30.0):
    """Where a composite takes the edit, bool [N, H, W]: on `take` (grown by grow_px) and off `keep`, nowhere else.
    take: the subject's own pixels, old and new. Everything the edit re-rendered around it (water, grass, a wall)
    is trimmed away: it only looks like the original, and taking any of it shows as a shimmer round the subject.
    keep: what stands in front of the subject (a walker before a truck). With reach > 0 and `rendered` (the pixels
    the edit re-rendered), the edit is also taken within `reach` px of the subject where it differs from the
    original by more than `strong` and that change touches the subject; off by default, since on water it brings
    the redrawn ripples back (name what is left of the old subject, a bell, a leash, in `take` instead)."""
    n = min(len(original), len(edit))
    region = grow(take[:n], grow_px)
    if rendered is not None and reach > 0:
        band = grow(take[:n], reach) & rendered[:n]
        more = changed(original, edit, band, threshold=strong)
        near = grow(take[:n], grow_px + 4)
        for i in range(n):
            if more[i].any():
                k, labels = _cv().connectedComponents((more[i] | region[i]).astype(np.uint8))
                touch = np.unique(labels[near[i]])
                region[i] |= more[i] & np.isin(labels, touch[touch > 0])
    if keep is not None:
        region |= behind(take[:n], keep[:n])                         # no strip of the old surface along the occluder
        region &= ~keep[:n]
    return region


def behind(subject, front, gap=8):
    """The seam between a subject and what stands in front of it: two segmentations leave a few pixels between
    their outlines that belong to neither, and the subject goes on behind the other. The pixels within `gap` px
    of both, off the front object, count as the subject's."""
    return grow(subject, gap) & grow(front, gap) & ~front


def _local(img, mask, sigma):
    """(the mean of img over mask near each pixel [H, W, 3], how much of mask is near [H, W])."""
    cv2 = _cv()
    m = mask.astype(np.float32)
    wt = cv2.GaussianBlur(m, (0, 0), sigma)
    return cv2.GaussianBlur(img.astype(np.float32) * m[..., None], (0, 0), sigma) / np.maximum(wt, 1e-4)[..., None], wt


def despill(original, edit, out, keep, region, rim=2, halo=3, *, limit=None):
    """A clean edge between what stands in front and the edited subject behind it, on both sides of the outline.
    Outside it: the edit's pixels within `halo` px of the front object carry a blurred copy of that object (the
    decoder widens its edge), which shows as a pale line; they are replaced by the edit's colour from a little
    further out. Inside it: the object's outermost `rim` px are a mix with the old subject (a walker's edge against
    a white truck); for each, the share of the object in it is read off the line between the object's colour just
    inside and the old subject's colour just outside, and the rest of it moves from the old colour to the new.
    out [N, H, W, 3] is changed in place."""
    for i in range(len(out)):
        if not region[i].any() or not keep[i].any():
            continue
        near = grow(keep[i], halo)
        if halo >= rim + 1 and not (near & region[i]).any():
            continue
        clear = region[i] & ~near                                    # the edit away from the object's blurred edge
        new_bg, w_new = _local(edit[i], clear, 3.0)
        outer = near & region[i] & ~keep[i] & (w_new > 0.03)
        if limit is not None:
            outer &= limit[i]
        if outer.any():
            out[i][outer] = np.clip(new_bg[outer], 0, 255).round().astype(np.uint8)
        edge = keep[i] & ~grow(keep[i], -rim) & grow(region[i], rim + 1)
        if limit is not None:
            edge &= limit[i]
        if not edge.any():
            continue
        old_bg, w_bg = _local(original[i], region[i] & ~grow(keep[i], 1), 3.0)
        fg, w_fg = _local(original[i], grow(keep[i], -(rim + 1)), 4.0)
        ok = edge & (w_bg > 0.03) & (w_fg > 0.05) & (w_new > 0.03)
        if not ok.any():
            continue
        px = original[i][ok].astype(np.float32)
        f, b0, b1 = fg[ok], old_bg[ok], new_bg[ok]
        v = b0 - f
        vv = (v * v).sum(-1)
        share_bg = np.clip(((px - f) * v).sum(-1) / np.maximum(vv, 1.0), 0.0, 1.0)
        share_bg[vv < 400] = 0.0                                     # object and old subject alike: nothing to read
        out[i][ok] = np.clip(px + share_bg[:, None] * (b1 - b0), 0, 255).round().astype(np.uint8)
    return out


def blend(original, edit, where, sigma=1.5, keep=None, spill=True, *, limit=None):
    """The edit on `where` [N, H, W], the original everywhere else, a soft edge of sigma px between them. Not one
    pixel of `keep` takes the edit (the soft edge stops at it); with spill, the edge between it and the subject is
    cleaned on both sides (despill). An optional hard limit bounds both feather and despill."""
    n = len(where)
    out = original[:n].copy()
    for i, mask in enumerate(where):
        if not mask.any():
            continue
        # Blur on the original grid so the feather at the image boundary is unchanged.
        alpha = soft(mask, sigma)
        if keep is not None:
            alpha[keep[i]] = 0
        if limit is not None:
            alpha[~limit[i]] = 0
        x, y, width, height = _cv().boundingRect((alpha > 0).astype(np.uint8))
        if width:
            window = np.s_[i, y:y+height, x:x+width]
            # Keep temporaries single-channel and preserve the float32 operation order.
            w = alpha[y:y+height, x:x+width]
            rest = 1 - w
            for c in range(3):
                mixed = w * edit[window][..., c] + rest * original[window][..., c]
                out[window][..., c] = mixed.round().astype(np.uint8)
    if keep is not None and spill:
        despill(original[:n], edit[:n], out, keep[:n], where, limit=limit)
    return out


def _lum(rgb):
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def _warp(img, m, size, nearest=False):
    """img under the 3x3 matrix m, on a canvas of `size` (w, h). A mask (nearest) is empty outside the frame; a picture
    repeats its border there: mixed with black at its edge, the last pixel of each frame stood in the plate as a dark
    line (for example, a pole on an empty road)."""
    cv2 = _cv()
    src = img.astype(np.uint8) if img.dtype == bool else img
    flag, border = (cv2.INTER_NEAREST, cv2.BORDER_CONSTANT) if nearest else (cv2.INTER_LINEAR, cv2.BORDER_REPLICATE)
    out = cv2.warpPerspective(src, m, size, flags=flag, borderMode=border)
    return out.astype(bool) if img.dtype == bool else out


def identity(n):
    return np.stack([np.eye(3)] * n)


def spread(field, valid):
    """A field [H, W, C] (float32) known on `valid`, filled in everywhere else from what surrounds each gap: a
    pyramid, the known values averaged going down and each gap taking the coarser level's value coming up."""
    cv2 = _cv()
    f, w = field * valid[..., None].astype(np.float32), valid.astype(np.float32)
    levels = [(f, w)]
    while min(f.shape[:2]) > 2:
        size = ((f.shape[1] + 1) // 2, (f.shape[0] + 1) // 2)
        f, w = cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.resize(w, size, interpolation=cv2.INTER_AREA)
        levels.append((f, w))
    cur = f / np.maximum(w, 1e-6)[..., None]
    for f, w in levels[-2::-1]:
        up = cv2.resize(cur, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.clip(w, 0, 1)[..., None]
        cur = a * (f / np.maximum(w, 1e-6)[..., None]) + (1 - a) * up
    return cur


import threading

_BLAS_LOCK = threading.Lock()
_BLAS_DEPTH = 0
_BLAS_SAVED = []
_CV_SAVED = None
_BLAS_CONTROLS = None


def _blas_controls():
    """Loaded OpenBLAS/MKL (get_threads, set_threads) handles on Linux, discovered from /proc/self/maps.
    Avoids BLAS worker oversubscription/crashes when ThreadPoolExecutor runs np.linalg calls in parallel."""
    global _BLAS_CONTROLS
    if _BLAS_CONTROLS is not None:
        return _BLAS_CONTROLS
    import sys
    if sys.platform != "linux":
        _BLAS_CONTROLS = ()
        return _BLAS_CONTROLS
    import ctypes
    import os
    found = []
    seen = set()
    syms = (
        ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
        ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
        ("openblas_get_num_threads64_", "openblas_set_num_threads64_"),
        ("openblas_get_num_threads", "openblas_set_num_threads"),
        ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
    )
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split(None, 5)
                if len(parts) < 6:
                    continue
                path = parts[5]
                if not path.startswith("/") or path in seen:
                    continue
                low = os.path.basename(path).lower()
                if "openblas" not in low and "mkl_rt" not in low:
                    continue
                seen.add(path)
                try:
                    lib = ctypes.CDLL(path)
                except OSError:
                    continue
                for gname, sname in syms:
                    get_fn = getattr(lib, gname, None)
                    set_fn = getattr(lib, sname, None)
                    if get_fn is not None and set_fn is not None:
                        get_fn.argtypes = []
                        get_fn.restype = ctypes.c_int
                        set_fn.argtypes = [ctypes.c_int]
                        set_fn.restype = None
                        found.append((get_fn, set_fn))
                        break
    except OSError:
        return ()
    if found:
        _BLAS_CONTROLS = tuple(found)
        return _BLAS_CONTROLS
    return ()


def _threads(one, todo, workers=None):
    """one(i) for each frame of todo, several frames at a time (each writes its own rows; OpenCV releases the lock)."""
    global _BLAS_DEPTH, _BLAS_SAVED, _CV_SAVED
    import os
    from concurrent.futures import ThreadPoolExecutor
    cv2 = _cv()
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    workers = min(16, cores, len(todo)) if workers is None else workers

    def _restore(saved_blas, saved_cv):
        first_err = None
        for set_fn, prev in reversed(saved_blas):
            try:
                set_fn(prev)
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        if saved_cv is not None:
            try:
                cv2.setNumThreads(saved_cv)
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        return first_err

    with _BLAS_LOCK:
        if _BLAS_DEPTH == 0:
            saved_cv = cv2.getNumThreads()
            saved_blas = []
            cv_clamped = False
            try:
                if saved_cv > 1:
                    cv2.setNumThreads(1)
                    cv_clamped = True
                for get_fn, set_fn in _blas_controls():
                    prev = get_fn()
                    if prev > 1:
                        set_fn(1)
                        saved_blas.append((set_fn, prev))
            except BaseException:
                _restore(saved_blas, saved_cv if cv_clamped else None)
                raise
            _CV_SAVED = saved_cv if cv_clamped else None
            _BLAS_SAVED = saved_blas
        _BLAS_DEPTH += 1
    work_failed = False
    try:
        if workers <= 1:
            return [one(i) for i in todo]
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(one, todo))
    except BaseException:
        work_failed = True
        raise
    finally:
        with _BLAS_LOCK:
            _BLAS_DEPTH -= 1
            if _BLAS_DEPTH == 0:
                saved_blas, _BLAS_SAVED = _BLAS_SAVED, []
                saved_cv, _CV_SAVED = _CV_SAVED, None
                restore_err = _restore(saved_blas, saved_cv)
                if restore_err is not None and not work_failed:
                    raise restore_err


def _at(img, x, y, nearest=False):
    """img [H, W] or [H, W, C] sampled at the points (x, y) (float arrays of one shape), bilinear (or nearest), the
    border repeated. Returns [K] or [K, C] for K points."""
    cv2 = _cv()
    k = x.size
    rows = max(1, -(-k // 1024))
    mx, my = np.zeros(rows * 1024, np.float32), np.zeros(rows * 1024, np.float32)
    mx[:k], my[:k] = x.ravel(), y.ravel()
    out = cv2.remap(img, mx.reshape(rows, 1024), my.reshape(rows, 1024),
                    cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape((rows * 1024,) + out.shape[2:])[:k]


def _apply(m, p):
    """Transform [..., 2] points with a broadcastable homography, without starting BLAS worker threads."""
    m, p = np.asarray(m, np.float64), np.asarray(p, np.float64)
    x, y = p[..., 0], p[..., 1]
    d = m[..., 2, 0] * x + m[..., 2, 1] * y + m[..., 2, 2]
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    return np.stack([(m[..., 0, 0] * x + m[..., 0, 1] * y + m[..., 0, 2]) / d,
                     (m[..., 1, 0] * x + m[..., 1, 1] * y + m[..., 1, 2]) / d], -1)


def _membrane(field, valid, rounds=16):
    """A field [H, W, C] (float32) known on `valid`, carried smoothly into the rest: spread's pyramid, then a few
    rounds of smoothing in the gap."""
    cv2 = _cv()
    cur = spread(field, valid)
    keep = valid.astype(np.uint8)
    for _ in range(rounds):
        cur = cv2.blur(cur, (5, 5))
        cv2.copyTo(field, keep, cur)
    return cur
