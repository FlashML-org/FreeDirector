# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Local image correspondence between co-timed frames, independent of detector box centers."""
import numpy as np

from freedirector.harness.registry import ToolError


def _features(a, b, area):
    from freedirector.layers.masks import _cv
    cv = _cv()
    src = cv.goodFeaturesToTrack(a, 250, .008, 5, mask=area)
    if src is None:
        return dict(candidates=0, matched=0)
    params = dict(winSize=(17, 17), maxLevel=3)
    dst, forward, error = cv.calcOpticalFlowPyrLK(a, b, src, None, **params)
    back, reverse, _ = cv.calcOpticalFlowPyrLK(b, a, dst, None, **params)
    # Reject points outside the image and weak patch or round-trip matches.
    inside = ((dst[:, 0] >= 0) & (dst[:, 0] < a.shape[::-1])).all(axis=1)
    valid = inside & forward[:, 0].astype(bool) & reverse[:, 0].astype(bool)
    valid &= (np.linalg.norm(src[:, 0] - back[:, 0], axis=1) < 1.5) & (error[:, 0] < 24)
    result = dict(candidates=len(src), matched=int(valid.sum()))
    if result["matched"] >= 3:
        delta = dst[valid, 0] - src[valid, 0]
        low, middle, high = np.percentile(delta, (25, 50, 75), axis=0)
        result.update(median=middle.round(2).tolist(), iqr=(high-low).round(2).tolist())
    return result


def _masks(path, indices, w, h):
    """Unpack only displayed rows. The sidecar is in full reference pixels."""
    from zipfile import BadZipFile
    try:
        with np.load(path, allow_pickle=False) as data:
            shape, bits = data["shape"], data["bits"]
    except (OSError, EOFError, TypeError, ValueError, KeyError, BadZipFile) as e:
        raise ToolError("Use the tracked_pixels .npz from make_mask on the reference job.") from e
    if (shape.shape != (3,) or shape.dtype.kind not in "iu" or tuple(shape[1:]) != (h, w)
            or max(indices) >= shape[0] or bits.dtype != np.uint8 or bits.shape != (shape[0], h, (w+7)//8)):
        raise ToolError("The tracked_pixels grid must cover the selected reference frames at full resolution.")
    return np.unpackbits(bits[indices], axis=-1, count=w)


def measure(rows, path, indices):
    """Estimate translations of reference texture and its surroundings in the full-resolution edit."""
    from freedirector.layers.masks import _cv
    cv = _cv()
    if len(rows) != 2 or any(ids != indices for ids, _ in rows):
        raise ToolError("Use matching 24 fps frames for tracked_pixels. Check the frame bounds on both jobs.")
    size = rows[0][1][0].size
    if any(img.size != size for _, images in rows for img in images):
        raise ToolError("The reference and edit must use the same pixel grid for tracked_pixels.")
    masks = _masks(path, indices, *size)
    samples = []
    with_pixels = zip(indices, masks, rows[0][1], rows[1][1])
    for frame, mask, before, after in with_pixels:
        a, b = (cv.cvtColor(np.asarray(img), cv.COLOR_RGB2GRAY) for img in (before, after))
        # Prefer interior texture to boundary patches. The nearby band is
        # separate evidence, and may contain other moving subjects.
        inside = cv.erode(mask, np.ones((9, 9), np.uint8))
        around = cv.dilate(mask, np.ones((121, 121), np.uint8)) - cv.dilate(mask, np.ones((45, 45), np.uint8))
        samples.append(dict(frame=frame, subject=_features(a, b, inside), nearby=_features(a, b, around)))
    return dict(canvas=list(size), samples=samples,
                note="Median and interquartile range of matched [dx,dy] in full-frame pixels "
                "from ref to video, right and down positive. The crop is for display only. Fewer than three "
                "matches, low retention or wide spread are inconclusive. Check identity and contact visually.")
