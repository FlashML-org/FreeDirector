# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Visualisation videos: decoded frames with attention heat maps, masks and boxes drawn on them,
as captioned panels in a grid, written as mp4. Maps and masks live on the token grid (32 px)
or the latent grid (16 px) and in latent time (the VAE's chunks: 17 video frames to 5 latent frames)."""
import functools

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from freedirector.runtime.paths import FONTS

FONT = f"{FONTS}/DejaVuSans.ttf"
PANEL = (480, 272)
_ANCHORS = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66],
                     [245, 125, 21], [250, 193, 39], [252, 255, 164]], dtype=np.float32)   # inferno


@functools.lru_cache(maxsize=None)
def font(size):
    """DejaVu Sans at `size`: $FREEDIRECTOR_HOME/fonts's copy, else the system's (compute nodes often have
    none), else Pillow's built-in font."""
    for path in (FONT, "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def read_video(path):
    with av.open(path) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


VAE_CHUNK, VAE_LATENTS = 17, 5          # one VAE chunk's video and latent frames (sampler.Canvas.latent_frames)


def latent_index(i, total, f_lat):
    """The latent frame that decodes video frame i of a take of `total` frames: a VAE chunk of 17 frames is 5
    latent frames, its first frame alone, then 4 frames each. A grid of another frame count maps linearly."""
    if (total - 5) % VAE_CHUNK == 0 and f_lat == VAE_LATENTS * ((total - 5) // VAE_CHUNK) + 2:
        c, r = divmod(i, VAE_CHUNK)
        return min(f_lat - 1, VAE_LATENTS * c + (r + 3) // 4)
    return min(f_lat - 1, int(round(i / max(total - 1, 1) * (f_lat - 1))))


def latent_frames(total, f_lat):
    """The video frames each latent frame decodes (latent_index turned round), a list per latent frame; one with
    none (a grid finer than the video) gets its nearest frame."""
    out = [[] for _ in range(f_lat)]
    for i in range(total):
        out[latent_index(i, total, f_lat)].append(i)
    for f, own in enumerate(out):
        if not own:
            own.append(min(total - 1, int(round(f / max(f_lat - 1, 1) * (total - 1)))))
    return out


def latent_seconds(total, f_lat, fps=24):
    """Each latent frame's time: the mean of the video frames it decodes, in seconds."""
    return [sum(own) / len(own) / fps for own in latent_frames(total, f_lat)]


def latents_in(t0, t1, total, f_lat, fps=24):
    """Whether each latent frame belongs to [t0, t1] seconds: most of the video frames it decodes lie from t0 to
    just before t1. A latent frame decodes up to four video frames, so one at a cut goes with the shot that holds
    most of them, and the other shot's frames in it (one to two) change with it or stay with it."""
    lo, hi = round(t0 * fps), round(t1 * fps)
    return [2 * sum(lo <= i < hi for i in own) > len(own) for own in latent_frames(total, f_lat)]


def upsample(grid, h, w, smooth=True):
    t = torch.as_tensor(np.asarray(grid), dtype=torch.float32)[None, None]
    if smooth:
        return F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
    return F.interpolate(t, size=(h, w), mode="nearest")[0, 0].numpy()


def colormap(x):
    """[h, w] in [0, 1] -> [h, w, 3] uint8."""
    x = np.clip(x, 0, 1) * (len(_ANCHORS) - 1)
    lo = np.floor(x).astype(int).clip(0, len(_ANCHORS) - 2)
    t = (x - lo)[..., None]
    return ((1 - t) * _ANCHORS[lo] + t * _ANCHORS[lo + 1]).astype(np.uint8)


def heat_frame(frame, heat, alpha=0.65):
    """A grid map (normalised to its max) blended over an RGB frame."""
    h, w = frame.shape[:2]
    m = np.clip(upsample(heat / max(float(heat.max()), 1e-8), h, w), 0, 1)
    a = (alpha * m ** 0.7)[..., None]
    return (frame * (1 - a) + colormap(m) * a).astype(np.uint8)


def mask_frame(frame, mask, color=(255, 0, 255), alpha=0.35):
    """A boolean grid mask tinted over a frame, with its outline."""
    h, w = frame.shape[:2]
    m = upsample(np.asarray(mask, dtype=np.float32), h, w, smooth=False) > 0.5
    out = frame.copy()
    out[m] = (out[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    inner = ~(F.max_pool2d(torch.as_tensor(~m, dtype=torch.float32)[None, None], 5, 1, 2)[0, 0].numpy() > 0.5)
    out[m & ~inner] = color
    return out


def boxes_frame(frame, boxes, color=(0, 255, 120), width=3):
    """Boxes [x0, y0, x1, y1] in 0..1 drawn on a frame."""
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    h, w = frame.shape[:2]
    for b in boxes:
        d.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=color, width=width)
    return np.asarray(im)


def text(img, xy, s, size=15, color=(255, 230, 120)):
    im = Image.fromarray(img)
    ImageDraw.Draw(im).text(xy, s, fill=color, font=font(size))
    return np.asarray(im)


def panel(frame, label, size=PANEL):
    """A frame resized to a panel, with a caption strip above it."""
    im = Image.fromarray(frame).resize(size, Image.BICUBIC)
    out = Image.new("RGB", (size[0], size[1] + 24), (12, 12, 12))
    out.paste(im, (0, 24))
    ImageDraw.Draw(out).text((6, 4), label, fill=(255, 230, 120), font=font(15))
    return np.asarray(out)


def grid(panels, cols):
    h, w = panels[0].shape[:2]
    rows = (len(panels) + cols - 1) // cols
    out = np.full((rows * h, cols * w, 3), 12, np.uint8)
    for k, p in enumerate(panels):
        r, c = divmod(k, cols)
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = p
    return out


def titled(img, title, right="", lines=()):
    """A title bar above the image (and optional explanation lines under the title)."""
    bar = np.full((30 + 20 * len(lines), img.shape[1], 3), 24, np.uint8)
    bar = text(bar, (8, 5), title, size=18, color=(255, 255, 255))
    if right:
        bar = text(bar, (img.shape[1] - 90, 5), right, size=18, color=(255, 255, 255))
    for k, s in enumerate(lines):
        bar = text(bar, (8, 30 + 20 * k), s, size=14, color=(200, 200, 200))
    return np.concatenate([bar, img])


def write_video(path, frames, fps=24, crf=18):
    """uint8 RGB frames as an H.264 mp4 at quality crf (lower is closer to lossless: 8 for a clip encoded again)."""
    frames = list(frames)
    h, w = frames[0].shape[:2]
    with av.open(path, "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.height, s.width = h - h % 2, w - w % 2
        s.pix_fmt, s.options = "yuv420p", {"crf": str(crf)}
        for fr in frames:
            fr = np.ascontiguousarray(fr[:s.height, :s.width])
            for pk in s.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)
