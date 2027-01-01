# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Sample a video on the 24 fps job clock. Fit a requested crop or preserve the source with edge padding."""
import numpy as np

FPS = 24
CHUNK = 17


def tail_frames(last_s, start_s, frames, span_s=None):
    """Only a native H3 canvas may hold the last observation to finish one partial chunk."""
    if frames < CHUNK + 5 or (frames - 5) % CHUNK or (
            span_s is not None and abs(span_s - frames / FPS) > 1e-9):
        return 0
    available = int(np.floor((last_s - start_s + 1e-6) * FPS)) + 1
    extra = frames - available
    return extra if 0 < extra < CHUNK else 0


def import_tail(job, frames):
    """Recover the working tail on existing imports without decoding a film to check its length."""
    start = job.get("start_s", 0.)
    if frames < CHUNK + 5 or (frames - 5) % CHUNK or (
            job.get("span_s") is not None and abs(job["span_s"] - frames / FPS) > 1e-9):
        return 0
    import av
    with av.open(job["path"]) as c:
        if not c.streams.video:
            raise ValueError("missing video stream for the import")
        stream = c.streams.video[0]
        last = None
        for p in c.demux(stream):
            if not p.size or p.is_discard or p.pts is None:
                continue
            t = float(p.pts * stream.time_base)
            if t + 1e-6 >= start + (frames - 1) / FPS:
                return 0
            if last is None or t > last:
                last = t
    if last is None:
        raise ValueError("missing video timestamps for the import")
    tail = tail_frames(last, start, frames, job.get("span_s"))
    if not tail:
        raise ValueError("import exceeds the available source video by more than a partial chunk")
    return tail


def times(path):
    """The presentation time (s) of each frame of the file's first video stream, in display order."""
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        return np.array([float(f.pts * s.time_base) for f in c.decode(s)])


def _sample_times(start_s, frames, span_s):
    span_s = span_s or frames / FPS
    if frames < 1 or span_s <= 0:
        raise ValueError("the requested clip must have a positive length")
    return start_s + np.arange(frames) * span_s / frames


def _check_end(last, want, start_s, span_s, canvas):
    frames = len(want)
    span_s = span_s or frames / FPS
    tail = tail_frames(last, start_s, frames, span_s)
    if want[-1] > last + 1e-6 and not (canvas and tail):
        fit = (int((last - start_s) * frames / span_s) + 1 - 5) // 17 * 17 + 5
        raise ValueError(f"the window ends at {want[-1]:.2f} s, after the clip's last frame at {last:.2f} s: "
                         f"at most {fit} frames (17n + 5) fit from {start_s:g} s at this speed")
    return tail


def pick(times, start_s, frames, span_s=None, *, canvas=False):
    """The index of the frame on screen at each of `frames` times spread over `span_s` seconds from `start_s`
    (default frames / 24 s: the clip's own speed, a longer span plays it faster, a shorter one slower)."""
    want = _sample_times(start_s, frames, span_s)
    _check_end(times[-1], want, start_s, span_s, canvas)
    return np.clip(np.searchsorted(times, want + 1e-6) - 1, 0, len(times) - 1)


def fit(px, width, height):
    """uint8 frames [T, h, w, 3] scaled to cover height x width (bicubic, antialiased), then centre-cropped."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(px).permute(0, 3, 1, 2).float()
    s = max(height / t.shape[-2], width / t.shape[-1])
    t = F.interpolate(t, size=(round(t.shape[-2] * s), round(t.shape[-1] * s)), mode="bicubic", antialias=True)
    y0, x0 = (t.shape[-2] - height) // 2, (t.shape[-1] - width) // 2
    return t[..., y0:y0 + height, x0:x0 + width].clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1)


def source_box(w, h, width, height):
    """Place native pixels on the canvas. Use even offsets to keep YUV 4:2:0 blocks intact."""
    if w % 2 or h % 2 or not (0 < w <= width and 0 < h <= height):
        raise ValueError("Padding requires even source dimensions inside the job canvas")
    left, top = (width-w)//4*2, (height-h)//4*2
    return [left, top, left+w, top+h]


def load(path, start_s, frames, span_s, width, height, *, canvas=False, record=None, pad=False):
    """Choose the frames from `pick` in one decode. Keep the current source until its successor
    establishes the end of its presentation interval, then fit only the samples that use it."""
    want = _sample_times(start_s, frames, span_s)
    targets = want + 1e-6
    import torch
    out = torch.empty((frames, height, width, 3), dtype=torch.uint8)

    def store(source, lo, hi):
        rgb = source.to_ndarray(format="rgb24")
        if pad:
            x, y, right, bottom = box
            if rgb.shape[:2] != (bottom-y, right-x):
                raise ValueError("Source dimensions changed during the padded import")
            if rgb.shape[:2] != (height, width):
                rgb = np.pad(rgb, [(y, height-bottom), (x, width-right), (0, 0)], mode="edge")
        fitted = torch.from_numpy(rgb) if rgb.shape[:2] == (height, width) else fit(rgb[None], width, height)[0]
        out[lo:hi].copy_(fitted)

    prior = last = None
    first = tail = 0
    import av
    with av.open(path) as c:
        stream = c.streams.video[0]
        if pad:
            box = source_box(stream.width, stream.height, width, height)
        for current in c.decode(stream):
            if current.pts is None:
                raise ValueError("missing video timestamp")
            t = float(current.pts * stream.time_base)
            if last is not None and t < last:
                raise ValueError("video timestamps out of presentation order")
            if targets[first] <= t:
                end = int(np.searchsorted(targets, t, side="right"))
                store(current if prior is None else prior, first, end)
                first = end
                if first == frames:
                    break
            prior, last = current, t
        else:
            if prior is None:
                raise ValueError("no frames in the requested video")
            tail = _check_end(last, want, start_s, span_s, canvas)
            store(prior, first, frames)
    if record is not None:
        record["tail_frames"] = tail
        if pad:
            record["source_box"] = box
    return out
