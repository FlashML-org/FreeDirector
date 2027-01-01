"""Measured pixel outlines and pre-encode checks for layer composition."""
from freedirector.harness.registry import ToolError


_PATH = dict(type="string", minLength=1)
TRACKS = dict(type="object", additionalProperties=False,
              properties=dict(take=_PATH, take_edit=_PATH, keep=dict(type="array", minItems=1, items=_PATH)),
              description="Full-grid tracked_pixels from make_mask. Union take on original and take_edit on "
                          "edited, subtract all keep paths. Clip the feather inside the measured selection.")


def read_tracks(paths, shape):
    """Preserve frame-level support. Latent mask expansion and pooling do not belong here."""
    from zipfile import BadZipFile
    import numpy as np

    n, h, w = shape

    def read(key, path):
        try:
            with np.load(path, allow_pickle=False) as data:
                dims = data["shape"]
                if dims.dtype.kind not in "iu" or not np.array_equal(dims, shape):
                    raise ValueError
                bits = data["bits"]
                if bits.dtype != np.uint8 or bits.shape != (n, h, (w+7)//8):
                    raise ValueError
                mask = np.unpackbits(bits, axis=-1, count=w).view(bool)
        except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as error:
            raise ToolError(f"tracks.{key} needs tracked_pixels on the full original grid {shape}") from error
        if not mask.any():
            raise ToolError(f"tracks.{key} contains no tracked pixels. Check the instance and interval.")
        return mask

    old, new = (read(k, paths[k]) if k in paths else None for k in ("take", "take_edit"))
    info = overlap(old, new) if old is not None and new is not None else {}
    selected = old if old is not None else new
    if old is not None and new is not None:
        selected |= new
    if paths.get("keep"):
        keep = np.zeros_like(selected)
        for i, path in enumerate(paths["keep"]):
            keep |= read(f"keep[{i}]", path)
        info["keep_coverage"] = keep_coverage(keep, selected)
        info["kept_share"] = round(float(keep.mean()), 4)
        selected &= ~keep
        if not selected.any():
            raise ToolError("The guard covers the entire selection. Check the measured tracks before compositing.")
    return selected, info


def track_paths(tracks):
    """Enumerate measured inputs for preview pinning and overwrite checks."""
    return [tracks[k] for k in ("take", "take_edit") if k in tracks] + tracks.get("keep", [])


def restore_relief(original, frames, selected, width):
    """Darken the new material at lost creases, in place. Only for aligned, same-shape surfaces.

    Estimate shaded fractions against each material's own local illumination. A shadow
    already present needs no more darkening. Ignore small variations, retain donor hue,
    and exclude both the background and protected pixels from the estimate.
    """
    import cv2
    import numpy as np

    def blur(x):
        return cv2.GaussianBlur(x, (0, 0), width / 2, borderType=cv2.BORDER_CONSTANT)

    for src, dst, mask in zip(original, frames, selected):
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        if not w:
            continue
        box = np.s_[y:y+h, x:x+w]
        keep = mask[box]
        weight = np.maximum(blur(keep.astype(np.float32)), 1e-6)

        def shade(frame):
            lum = cv2.cvtColor(frame[box], cv2.COLOR_RGB2GRAY).astype(np.float32)
            ref = blur(lum * keep) / weight
            return np.clip((ref - lum - 12) / np.maximum(ref - 12, 32.), 0., .85)

        gain = np.minimum(1., (1 - shade(src)) / (1 - shade(dst)))
        patch = dst[box]
        patch[keep] = np.rint(patch[keep] * gain[keep, None])


def base_overlap(original, base, frames):
    """Count visible changes to earlier work before encoding. Ignore small codec differences."""
    import cv2

    threshold = 16

    def changed(a, b):
        return cv2.inRange(cv2.absdiff(a, b), (0, 0, 0), (threshold,) * 3) == 0

    total, repeated = 0, []
    for a, b, c in zip(original, base, frames):
        earlier = changed(a, b)
        count = int(earlier.sum())
        total += count
        repeated.append(int((earlier & changed(b, c)).sum()) if count else 0)
    report = dict(rgb_difference_gt=threshold, base_changed_px=total, changed_again_px=sum(repeated))
    if report["changed_again_px"]:
        report["peak_frame"] = repeated.index(max(repeated))
    return report


def keep_coverage(front, target):
    """Effective keep against the requested selection before growth and feathering."""
    import numpy as np

    seen = np.flatnonzero(front.any((1, 2)))
    sizes = target.sum((1, 2))
    held = (target & front).sum((1, 2))
    report = dict(frames_seen=len(seen), target_px=int(sizes.sum()), held_target_px=int(held.sum()))
    if len(seen):
        report.update(first=int(seen[0]), last=int(seen[-1]))
    if held.any():
        share = held / np.maximum(sizes, 1)
        report.update(peak_share=round(float(share.max()), 4), peak_frame=int(share.argmax()))
    return report


def overlap(old, new):
    """How well a new subject's outline sits on the old one's: their overlap (intersection over union), mean and
    lowest over the frames that show either; nothing without both."""
    import numpy as np
    if not (old.any() and new.any()):
        return {}
    both = old.any((1, 2)) | new.any((1, 2))
    iou = (old & new).sum((1, 2)) / np.maximum((old | new).sum((1, 2)), 1)
    index = int(np.flatnonzero(both)[iou[both].argmin()])
    return {"overlap": round(float(iou[both].mean()), 3), "overlap_min": round(float(iou[index]), 3),
            "overlap_min_frame": index}
