# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The visualisation videos the harness renders: the recorded attention as heat maps over a take, the denoising process as the
predicted clean video at each step, and the detector's boxes and counts on several takes."""
import os

import numpy as np
import torch
from PIL import Image

from freedirector.codecs import viz

STEPS_PANEL = (240, 136)


def heat_series(maps, have, want):
    """[F, h, w]: the mean over the wanted steps (all if None) of each step's map normalised per frame."""
    pick = [i for i, s in enumerate(have) if s in want] if want else list(range(len(have)))
    m = maps[pick].float()
    return (m / m.flatten(2).amax(2).clamp_min(1e-8)[..., None, None]).mean(0)


def attention_video(job_dir, out, specs, video=None, cols=3, title="", lines=()):
    """Where in each frame the video tokens read a prompt phrase, as a heat map over the decoded take
    (each step normalised to the frame's maximum). A spec is "<name>[@<steps>][=<label>]": a map the
    job recorded; @1,2,3 averages those denoising steps (default: all recorded), @each draws one panel
    per recorded step. The maps come from the job's traj.pt, drawn over its video.mp4 or over `video`
    (e.g. the source of a branch). Returns the number of frames and panels."""
    traj = torch.load(os.path.join(job_dir, "traj.pt"), map_location="cpu", weights_only=True)
    frames = viz.read_video(video or os.path.join(job_dir, "video.mp4"))
    panels = []
    for spec in specs:
        spec, _, label = spec.partition("=")
        name, _, steps = spec.partition("@")
        maps, have = traj["maps"][name], traj["map_steps"][name]
        label = label or name
        if steps == "each":
            panels += [(f"{label}, step {s}", heat_series(maps, have, [s])) for s in have]
        else:
            want = [int(s) for s in steps.split(",")] if steps else None
            panels.append((f"{label}, steps {','.join(map(str, want or have))}", heat_series(maps, have, want)))
    frames_out = []
    for i, fr in enumerate(frames):
        tiles = [viz.panel(viz.heat_frame(fr, h[viz.latent_index(i, len(frames), h.shape[0])].numpy()), lab)
                 for lab, h in panels]
        frames_out.append(viz.titled(viz.grid(tiles, min(cols, len(tiles))), title, f"{i / 24:.2f} s", lines))
    viz.write_video(out, frames_out)
    return len(frames_out), len(panels)


def parse_steps(s):
    """A range a-b or a list a,b,c of denoising steps."""
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in s.split(",")]


def steps_video(out, rows, pca=False, title="", lines=(), device="cuda:0"):
    """The denoising process as video: each row a trajectory, each panel the predicted clean video at
    one step, decoded with FreeVideo's tiny preview decoder (no VAE), with `pca` also a FlashLib PCA
    view of the same latent (one shared projection, so colours compare across steps and rows). A row is
    "label=job:steps[+job:steps...]", e.g. "flipped at step 4=dog_src:0-3+dog_flip_k4:4-7". Returns the
    number of frames."""
    from freedirector.control import latent_tools as lt
    from freedirector.worker import load_traj
    preview = lt.Preview(device)
    cells_by_row = []                          # (label, [(step label, x0 latent)])
    for spec in rows:
        label, chain = spec.rsplit("=", 1)
        cells = []
        for part in chain.split("+"):
            job, steps = part.split(":")
            states = {s["step"]: s["x0"] for s in load_traj(job)["states"]}
            cells += [(f"step {s}", states[s].float().to(device)) for s in parse_steps(steps)]
        cells_by_row.append((label, cells))
    basis = None
    if pca:
        _, basis = lt.pca_rgb(torch.cat([x for _, cells in cells_by_row for _, x in cells[-1:]], 1))
    views = []                                 # per row: list of (caption, frames uint8 [F, h, w, 3])
    for label, cells in cells_by_row:
        views.append([(f"{label}: {s}", preview.frames(x).numpy()) for s, x in cells])
        if pca:
            views.append([(f"{label}: PCA, {s}", lt.pca_rgb(x, basis=basis)[0].numpy()) for s, x in cells])
    f_lat = views[0][0][1].shape[0]
    total = round(f_lat * 124 / 37)
    cols = max(len(v) for v in views)
    frames_out = []
    for i in range(total):
        f = viz.latent_index(i, total, f_lat)
        tiles = []
        for row in views:
            row_tiles = [viz.panel(fr[f], cap, STEPS_PANEL) for cap, fr in row]
            tiles += row_tiles + [np.full_like(row_tiles[0], 12)] * (cols - len(row_tiles))
        frames_out.append(viz.titled(viz.grid(tiles, cols), title, f"{i / 24:.2f} s", lines))
    viz.write_video(out, frames_out)
    return len(frames_out)


def count_video(per, out, query, takes, every=4, threshold=0.3, position=False, mask=None, cols=3, title="",
                lines=()):
    """How the agent counts and places: Grounding DINO boxes (per: a measure.Perception) for one query on
    every `every`-th frame of several takes [(video path or list of RGB frames, label), ...], side by side, each panel showing
    its boxes and count (with `position`, the best box's horizontal centre instead); the caption carries
    the take's median, which is what the agent compares with the brief. A mask (bool token- or
    latent-grid array) is outlined on every panel. Returns each take's counts or centres."""
    found = []
    for path, label in takes:
        frames = path if isinstance(path, list) else viz.read_video(path)
        boxes, values = [], []
        for i in range(0, len(frames), every):
            b, s = per.boxes(Image.fromarray(frames[i]), query, threshold=threshold)
            b = np.asarray(b)
            if position:                       # the best box only, and its horizontal centre
                b = b[np.argmax(np.asarray(s))][None] if len(b) else b
                values.append(round(float(b[0][0] + b[0][2]) / 2, 2) if len(b) else float("nan"))
            else:
                values.append(len(b))
            boxes.append(b)
        median = np.nanmedian(values)
        summary = f"x = {median:.2f}" if position else f"median {int(median)} '{query}'"
        found.append((frames, boxes, values, f"{label}: {summary}"))
    n = min(len(t[0]) for t in found)
    frames_out = []
    for i in range(n):
        tiles = []
        for frames, boxes, values, label in found:
            k = min(i // every, len(boxes) - 1)
            fr = frames[i]
            if mask is not None:
                fr = viz.mask_frame(fr, mask[viz.latent_index(i, n, mask.shape[0])], (0, 200, 255), alpha=0.1)
            shown = f"x={values[k]:.2f}" if position else f"{values[k]}"
            fr = viz.text(viz.boxes_frame(fr, boxes[k]), (12, 10), shown, size=44, color=(0, 255, 120))
            tiles.append(viz.panel(fr, label))
        frames_out.append(viz.titled(viz.grid(tiles, min(cols, len(tiles))), title, f"{i / 24:.2f} s", lines))
    viz.write_video(out, frames_out)
    return [values for _, _, values, _ in found]
