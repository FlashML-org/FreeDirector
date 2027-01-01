# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Original vs plain re-prompt vs agentic edit, with what each changed:

    top:    original | plain re-prompt (same seed, edited prompt) | agentic edit (held local re-render)
    bottom: caption  | changed vs original (red)                   | changed vs original (red)

An empty request leaves the caption panel blank (no text). Sound: the original soundtrack (the agentic
edit keeps it exactly), none if the original is silent."""
import av
import numpy as np
from PIL import Image, ImageDraw

FPS = 24
W = 640
LABELS = ("plain generation: re-prompt, same seed", "agentic: local edit, rest held")


def read(path):
    """The video's frames, and its soundtrack ([channels, samples] float) and rate, or None, None."""
    with av.open(path) as c:
        frames = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    with av.open(path) as c:
        if not c.streams.audio:
            return frames, None, None
        st = c.streams.audio[0]
        rate, ch = st.rate, st.channels
        chunks = []
        for f in c.decode(audio=0):
            a = f.to_ndarray()
            a = a.reshape(-1, ch).T if a.shape[0] != ch else a
            chunks.append(a.astype(np.float32) / (32768.0 if a.dtype == np.int16 else 1.0))
    return frames, np.concatenate(chunks, 1), rate


def tile(img, label):
    im = Image.fromarray(img).resize((W, round(img.shape[0] * W / img.shape[1])), Image.BICUBIC)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 10 + 6 * len(label), 15], fill=(0, 0, 0))
    d.text((5, 2), label, fill=(255, 255, 0))
    return np.asarray(im)


def changed(a, b):
    """The change map of frame b against a (red where they differ) and the share of pixels off by more
    than 20 levels."""
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(2)
    alpha = np.clip(diff / 30.0, 0, 1)[..., None]
    vis = (b.astype(np.float32) * 0.3 * (1 - alpha) + np.array([255, 40, 40]) * alpha).astype(np.uint8)
    return vis, (diff > 20).mean()


def caption(lines, h):
    im = Image.new("RGB", (W, h), (20, 20, 20))
    d = ImageDraw.Draw(im)
    for i, line in enumerate(lines):
        d.text((12, 14 + 18 * i), line, fill=(255, 255, 255))
    return np.asarray(im)


def video(original, plain, agentic, out, request="", labels=LABELS):
    """Write the three-panel video of three takes' .mp4 files; returns the share of each frame the plain
    re-prompt and the agentic edit changed, [(plain, agentic), ...]."""
    mid, right = labels
    fo, ao, rate = read(original)
    fp, _, _ = read(plain)
    fa, _, _ = read(agentic)
    n = min(len(fo), len(fp), len(fa))
    rows, stats = [], []
    for i in range(n):
        top = np.concatenate([tile(fo[i], "original"), tile(fp[i], mid), tile(fa[i], right)], 1)
        vp, cp = changed(fo[i], fp[i])
        va, ca = changed(fo[i], fa[i])
        stats.append((cp, ca))
        lines = (request.split("|") + ["", "red = pixels that differ from the original",
                                       f"regenerated: {cp:5.1%} of the frame changed",
                                       f"agentic fix: {ca:5.1%} of the frame changed", f"t = {i / FPS:4.2f} s"]
                 if request else [])
        cap = caption(lines, top.shape[0])
        bottom = np.concatenate([cap, tile(vp, "regenerated vs original"), tile(va, "agentic fix vs original")], 1)
        rows.append(np.concatenate([top, bottom], 0))
    with av.open(out, "w") as c:
        vs = c.add_stream("libx264", rate=FPS)
        vs.width, vs.height, vs.pix_fmt = rows[0].shape[1], rows[0].shape[0] // 2 * 2, "yuv420p"
        vs.options = {"crf": "18"}
        if ao is not None:                     # streams go in before the first packet
            st = c.add_stream("aac", rate=rate)
            st.layout = "stereo" if ao.shape[0] == 2 else "mono"
        for r in rows:
            for p in vs.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(r[:vs.height]), format="rgb24")):
                c.mux(p)
        for p in vs.encode():
            c.mux(p)
        if ao is not None:
            for i in range(0, ao.shape[1], 1024):
                fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(ao[:, i:i + 1024]), format="fltp",
                                                layout=st.layout)
                fr.sample_rate = rate
                for p in st.encode(fr):
                    c.mux(p)
            for p in st.encode():
                c.mux(p)
    return stats
