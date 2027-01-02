# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A resident generator for an agent: VDN-H3 is loaded once, then edit jobs are executed from
a queue directory, each leaving its video, cheap views and a cost record behind.

    python -m freedirector.worker A [--gpu 0,1] [--split 25]   # serves runs/queue/A/*.json in name order
    python -m freedirector.worker A --gpu 0 --stage 22         # swap in the decoders on one GPU

The planner in freedirector.runtime.up estimates whether to split the transformer
across two GPUs. Each job records peak reserved memory per device (gpu_peak_gib).
Additional devices for VAE windows and feed-forward rows are experimental,
disabled by default and unverified on hardware. See docs/single-request.md.

A job writes runs/jobs/<id>/, its record.json last; a job that fails writes error.json there instead
(its message and traceback). Both are written whole (to a temporary file, then renamed), and the
job's file then moves to queue/A/done/.

Job kinds (JSON):
    generate   prompt, seed, width, height, frames, record
    explore    like branch, but stops after `stop` and keeps only a preview
    branch     source, start: k, prompt, mask, margin, move, reweight, region_bias, until
    harmonize  source, start: k, op: {type: zoom|pan}           (camera ops on the finished latent)
    recanvas   source, start: k, op: {type: slowmo|extend|outpaint}   (change the number of latents)
    repair     source, start: k, mask (re-rendered region), margin, region_bias   (the final fix step)
    branch / explore with `edits`: a list of {name, start, mask, state_ops, region_bias, reweight} in place of
               mask and state_ops: every edit in one pass, each held on the source until its own entry step
               (Worker.session); `preview_at`: steps at which each edit's prediction is written beside the
               source's while the job runs (Worker.observer)
    branch with `pose_guide`: projected RGB and surface correspondence from rotate_subject.
               Use a complete native VDN-H3 source, start 4 and keep_audio.
    branch with `relight`: fixed/follow guide the entry state using the floor spot and foreground of this
               shot. fade interpolates the take and its lighting donor at a common entry step.
    branch with `flowedit`: {seed, source_prompt, redraw}: FlowEdit inside mask from start (Worker.flowedit);
               redraw {strength, state_ops, region_bias, lock} blends in the replacement's redraw (Worker.redraw)
    import     path, prompt, start_s, span_s, width, height, frames, seed   (a video from outside as a take)
    early_check  source, early: {...}   (no denoising: the early readout on a stored trajectory)
    a repair, or a branch / explore / generate from a source (not a flowedit), takes `state`: {"file": .npy or .pt}
               in place of the video state entering its start (a branch's from its source, a repair's its source's
               latent noised there): a float array of that state's shape, every value finite; whatever the job holds
               (outside its mask, its margin's share) is still held on the source

`record` lists phrases (all layers) or {"phrase", "name", "layers": [lo, hi]}; maps are kept
per step in traj["maps"][name] as [steps, F, h, w].

Steps: a take keeps the state entering every step of the generator's grid (traj["steps"]: 8 for VDN-H3,
50 for MiniMax-H3 as released, FREEDIRECTOR_MODEL), and its branches continue on that grid. Jobs name
steps on VDN's 8-step grid (start, until, stop, the steps of region_bias, reweight, margin weights and
attention masks), each mapped to the model's step at the nearest noise level (sampler.model_step).

The untyped fields below run in freedirector.control.hooks (off the typed harness path; the harness
passes them through `extra`).

`early`: {"steps": [..], "expect": [...], "colors": {name: rgb}} - per-shot attention stats of
the recorded names at those steps, checked against the continuity table (control.early), with
a tinted preview per shot; no VAE decode needed. `shot_route`: {"inside", "outside", "steps",
"exempt": [phrases]} biases every shot's text rows up for the video frames of that shot and
down elsewhere (control.script gives the shots from the prompt's [Shot N] At mm:ss marks).

`stage`: {"path": stage.pt (user-supplied stage tensors), "weights":
{step: w}, "sigma", "objects", "dilate", "exclude", "exclude_dilate", "bias": [{"phrase", "object",
"inside", "outside", "steps"}]} directs the video with a target: its VAE latent guides the coarse layout
of x0 at the weighted steps (control.direct; only inside the listed objects if "objects" is given,
never in cells touching the "exclude" objects), and each object's silhouette steers where its phrase is
read.
A branch with `init_stage`: {"seed"} starts from the stage latent noised to its start step (fresh noise
of that seed) instead of the source's state; the audio continues from the source. `hold_stage`:
{"objects", "until", "dilate"} keeps those objects exactly on the stage latent (that noise) before
step `until`, then lets the model add detail.

Masks (editable regions; one base each, freedirector.vision.maskspec checks the form) compose:
    {"attention": {"names": [..], "steps": [..], "frac": 0.5, "from": job}}
    {"kmeans": {"k": 6, "clusters": [..] | "overlap": <mask>, "min_overlap": 0.3, "from": job}}
    {"box": [x0, y0, x1, y1]}   {"union": [..]}   {"minus": [a, b]}   {"intersect": [..]}
    {"file": token-grid .pt}   {"latent_file": latent-grid .pt (freedirector.vision.regions, grid "latent")}
  (or a .npy: every array file a job names is read as data, never as code: a .npy with no pickled objects, a .pt by
  torch's weights-only load), with modifiers "time": [t0, t1] s, "shift": [dy, dx] (fractions), "flip", "bbox" (each
  frame's bounding rectangle), "dilate" (32 px cells), "temporal" (latent frames), "invert". A latent_file is
  evaluated on its 16 px grid, and so is any composition holding one (its token-grid parts upsampled); a token mask
  of it is its footprint.
A job's re-rendered region also takes "feather" (latent px) and "protect": <mask> (always held).
A branch's or repair's `margin` {"grow": n, "weight": w, "ramp": false} blends a band around that region: the region
grown by n 32 px cells, less the region and its protect cells, takes w * edit + (1 - w) * held at each step (w one
number, or {step: w} with the steps not listed held; with "ramp" w falls linearly to 0 across the band), so a new
subject that moves or sits differently, and the seam around it, can join the background instead of being cut at the
region's edge. {"mask": <mask>} in place of grow draws the band itself (e.g. only ahead of a moving subject). The band
keeps the take's own noise: what it shows is redrawn as it was unless the edit needs more.
A repair with `hold` "clean" shows the model the held cells as they are at every step (sampler.sample's held) instead of
noised with the region: from an early start the region is then drawn to join what is round it (a hole filled).
"""
import argparse
import functools
import json
import math
import os
import shutil
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from freedirector.inference import attention, edits
from freedirector.vision import maskspec
from freedirector.codecs import media
from freedirector import prompts
from freedirector.inference import sampler
from freedirector.codecs import viz
from freedirector.control import latent_tools as lt
from freedirector.runtime.env import ENV
from freedirector.control import hooks
from freedirector.runtime.paths import RUNS
from freedirector.inference.support import Support

QUEUE = f"{RUNS}/queue"
JOBS = f"{RUNS}/jobs"
KINDS = ("generate", "explore", "branch", "harmonize", "recanvas", "repair", "maskview", "latent_edit", "analyze",
         "early_check", "decode_steps", "import", "clip")
STATED = ("generate", "explore", "branch", "repair")    # kinds that take a "state" (all but a repair from a source)
HOLDS = ("noised", "clean")                             # how a repair shows the model the cells it holds
MAX_FILE = 2 ** 30   # upper bound on one array supplied by a job
STILL = 0.45         # background_change threshold for automatic still-camera fills
SEEN = 4             # the plate holds a cell the take shows in at least this many latent frames (~0.5 s)
UNSPLIT_MB = 8192    # the GPU's caching allocator splits no cached block of this many MiB or more (serve)


def job_dir(job_id):
    return os.path.join(JOBS, job_id)


def write_json(path, obj):
    """Write a JSON file whole: a reader sees the old file, no file, or all of the new one."""
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump(obj, fh, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_traj(job_id):
    """A job's stored trajectory, read as data: tensors, numbers, strings, lists and dicts, never a pickled object (where
    no harness server answers, an agent's sandbox may write runs/, and the worker runs outside it)."""
    return torch.load(os.path.join(job_dir(job_id), "traj.pt"), map_location="cpu", weights_only=True)


def _import_of(source):
    """The original on the same grid as a branch or repair. Never follow a clip or a recanvas."""
    seen = set()
    while source not in seen and source not in ("", ".", "..") and os.path.basename(source) == source:
        with open(os.path.join(job_dir(source), "record.json")) as file:
            job = json.load(file)["job"]
        if job["kind"] == "import" and seen:
            return source
        if job["kind"] not in ("branch", "repair"):
            break
        seen.add(source)
        source = job["source"]
    raise ValueError("cross_cut needs an edited source descended from import_video")


def label_strip_with_ids(labels, path, count=6, width=240):
    """k-means labels as colours, with each cluster's id written at its centre per tile."""
    n = labels.shape[0]
    picks = np.linspace(0, n - 1, count).round().astype(int)
    rgb = lt.label_rgb(labels)
    tiles = []
    for i in picks:
        im = Image.fromarray(rgb[i].numpy()).resize((width, round(labels.shape[1] * width / labels.shape[2])),
                                                     Image.NEAREST)
        draw = ImageDraw.Draw(im)
        sy, sx = im.height / labels.shape[1], im.width / labels.shape[2]
        for c in torch.unique(labels[i]).tolist():
            ys, xs = torch.nonzero(labels[i] == c, as_tuple=True)
            if len(ys) > 8:
                draw.text((float(xs.float().median()) * sx, float(ys.float().median()) * sy), str(c),
                          fill=(0, 0, 0))
        tiles.append(im)
    out = Image.new("RGB", (width * count, tiles[0].height), "white")
    for j, t in enumerate(tiles):
        out.paste(t, (j * width, 0))
    out.save(path)


def mask_overlay(frames_preview, tok, path, color=(0, 255, 0)):
    """Outline-free overlay of a token mask [F, h, w] on preview frames [F, 4H, 4W, 3]."""
    f = tok.shape[0]
    m = tok.float().repeat_interleave(8, 1).repeat_interleave(8, 2)[..., None]
    tint = torch.tensor(color, dtype=torch.float32)
    over = frames_preview.float() * (1 - 0.45 * m) + tint * 0.45 * m
    lt.strip(over.round().clamp(0, 255).to(torch.uint8), path)


def shape_cells(shape, h, w):
    """Select latent cell centres in a rotated shape. Measure angles on the actual canvas."""
    l, t, r, b = shape["box"]
    angle = math.radians(shape.get("degrees", 0))
    c, s = math.cos(angle), math.sin(angle)
    x = torch.arange(w, dtype=torch.float64)[None, :] + .5 - (l + r) * w / 2
    y = torch.arange(h, dtype=torch.float64)[:, None] + .5 - (t + b) * h / 2
    u, v = (c*x + s*y) / ((r-l)*w/2), (c*y - s*x) / ((b-t)*h/2)
    inner = shape.get("inner", 0)
    if shape["kind"] == "ellipse":
        radius2 = u.square() + v.square()
        return (radius2 <= 1) & (radius2 >= inner**2)
    radius = torch.maximum(u.abs(), v.abs())
    return (radius <= 1) & (radius >= inner)


class Masks:
    """The composable mask specs above, evaluated on stored trajectories. No model is needed (only
    k-means needs a GPU), so an agent's process can check a mask before a job uses it."""

    def __init__(self, device):
        self.dev = device
        self.kmeans_cache = {}
        self.traj_cache = {}

    def traj(self, job_id):
        if job_id not in self.traj_cache:
            self.traj_cache = {job_id: load_traj(job_id)}   # keep one
        return self.traj_cache[job_id]

    # ---- masks -----------------------------------------------------------------------------
    def kmeans(self, job_id, z, k):
        key = (job_id, k)
        if key not in self.kmeans_cache:
            labels, _ = lt.kmeans_labels(z[:, 1:-1].to(self.dev), k=k)
            self.kmeans_cache[key] = torch.cat([labels[:1], labels, labels[-1:]])
        return self.kmeans_cache[key]

    def grid_mask(self, spec, src_id, src, cv):
        """(mask, fine): a mask spec as bool [F, h, w] on the token grid, or [F, H, W] on the 16 px
        latent grid (fine) when a latent_file is in it. Raises ValueError on a malformed spec."""
        return self._eval(maskspec.check(spec), src_id, src, cv)

    def mask(self, spec, src_id, src, cv):
        """Token mask [F, h, w] (bool) from a (composable) mask spec; a 16 px one gives its footprint."""
        m, fine = self.grid_mask(spec, src_id, src, cv)
        return footprint(m) if fine else m

    def lat_mask(self, spec, src_id, src, cv):
        """Latent-grid mask [F, H, W] (float): at 16 px when a latent_file is in the spec (twice as fine
        as the token grid, so object edges line up), else the token mask upsampled."""
        m, fine = self.grid_mask(spec, src_id, src, cv)
        return m.float() if fine else edits.to_latent(m, cv)

    def _eval(self, spec, src_id, src, cv):
        """grid_mask of a checked spec: a composition takes the finest grid of its parts; the modifiers
        apply on the mask's own grid, "dilate" in 32 px cells (two 16 px cells each)."""
        f, gh, gw = cv.grid
        key = next((k for k in ("union", "intersect", "minus") if k in spec), None)
        if key:
            parts = [self._eval(s, src_id, src, cv) for s in spec[key]]
            fine = any(p for _, p in parts)
            ms = [edits.to_latent(m, cv) > 0.5 if fine and not p else m for m, p in parts]
            if key == "union":
                m = functools.reduce(torch.logical_or, ms)
            elif key == "intersect":
                m = functools.reduce(torch.logical_and, ms)
            else:
                m = ms[0] & ~ms[1]
        elif "shape" in spec:
            m = shape_cells(spec["shape"], 2 * gh, 2 * gw).expand(f, -1, -1)
            fine = True
        elif "latent_file" in spec:
            m, fine = _load_grid(spec["latent_file"], (f, 2 * gh, 2 * gw), "latent_file"), True
        elif "detector" in spec:
            raise ValueError("a detector mask is made by the harness (make_mask or a tool's mask), which passes "
                             "the worker its file")
        else:
            m, fine = self._token_base(spec, src_id, src, cv), False
        h, w = m.shape[1:]
        if "time" in spec:
            inside = torch.tensor(viz.latents_in(*spec["time"], cv.frames, f), device=m.device)
            m = m & inside[:, None, None]
        if "scale" in spec:
            # Use the move operation's inverse map. Resizing an already shifted
            # mask would use a different centre after clipping at the canvas.
            if not fine:
                m, fine = edits.to_latent(m, cv) > .5, True
            dy, dx = spec.get("shift", (0., 0.))
            if "shift_path" in spec:
                ts, ys, xs = zip(*spec["shift_path"])
                times = viz.latent_seconds(cv.frames, f)
                dx, dy = np.interp(times, ts, xs).__getitem__, np.interp(times, ts, ys).__getitem__
            theta = edits.subject_theta(m, dx, dy, spec["scale"])
            m = edits.warp_frames(m.float()[None], theta.to(m.device))[0] >= .5
        elif "shift" in spec:
            dy, dx = spec["shift"]
            m = edits.translate(m.float()[None], m, lambda t: (round(dy * h), round(dx * w)))[1]
        elif "shift_path" in spec:
            ts, dy, dx = zip(*spec["shift_path"])
            times = viz.latent_seconds(cv.frames, f)
            ys, xs = np.interp(times, ts, dy) * h, np.interp(times, ts, dx) * w
            m = edits.translate(m.float()[None], m, lambda t: (ys[t], xs[t]))[1]
        if spec.get("trail"):
            m = edits.trail(m, spec["trail"])
        if spec.get("flip"):
            m = m.flip(-1)
        if spec.get("retime"):
            m = edits.retime_mask(m)
        if spec.get("bbox"):
            m = edits.bbox_mask(m)
        m = edits.dilate_mask(m, spec.get("dilate", 0) * (2 if fine else 1), spec.get("temporal", 0))
        if spec.get("invert"):
            m = ~m
        return m, fine

    def _tokens(self, spec, src_id, src, cv):
        m, fine = self._eval(spec, src_id, src, cv)
        return footprint(m) if fine else m

    def _token_base(self, spec, src_id, src, cv):
        """The token mask of a base that lives on the token grid (attention, kmeans, box, file)."""
        f, gh, gw = cv.grid
        if "attention" in spec:
            at = spec["attention"]
            traj = self.traj(at["from"]) if "from" in at else src
            heat = torch.zeros(f, gh, gw)
            for name in at["names"]:
                maps, steps = traj["maps"][name], traj["map_steps"][name]
                want = sampler.model_steps(at["steps"], take_steps(traj)) if "steps" in at else steps
                pick = [i for i, s in enumerate(steps) if s in want] or list(range(len(steps)))
                selected = maps[pick].float()
                if not torch.isfinite(selected).all():
                    raise ValueError(f"attention map {name!r} contains non-finite values")
                h = selected.mean(0)
                if not torch.isfinite(h).all():
                    raise ValueError(f"attention map {name!r} mean produced non-finite values")
                heat += h / h.flatten(1).amax(1).clamp_min(1e-8)[:, None, None]
            if not torch.isfinite(heat).all():
                raise ValueError("attention mask heat contains non-finite values")
            tok = edits.threshold_mask(heat, frac=at.get("frac", 0.5), dilate=0, temporal=0)
        elif "kmeans" in spec:
            km = spec["kmeans"]
            traj = self.traj(km["from"]) if "from" in km else src
            labels = self.kmeans(km.get("from", src_id), traj["video"], km.get("k", 6))
            if "clusters" in km:
                clusters = km["clusters"]
                region = None
            else:
                region = self._tokens(km["overlap"], src_id, src, cv)
                region_lat = region.repeat_interleave(2, 1).repeat_interleave(2, 2)
                clusters = []
                for c in range(km.get("k", 6)):
                    member = labels == c
                    inside = (member & region_lat).float().sum()
                    if inside == 0:
                        continue
                    if (inside / member.float().sum() >= km.get("min_overlap", 0.3)
                            or inside / region_lat.float().sum() >= km.get("min_share", 0.1)):
                        clusters.append(c)
            lat = torch.zeros_like(labels, dtype=torch.bool)
            for c in clusters:
                lat |= labels == c
            lat = F.avg_pool2d(lat.float()[:, None], 3, stride=1, padding=1)[:, 0] > 0.5
            tok = F.max_pool2d(lat.float()[:, None], 2)[:, 0] > 0.5
            if region is not None:
                tok &= edits.dilate_mask(region, km.get("within", 2), 1)
        elif "box" in spec:
            x0, y0, x1, y1 = spec["box"]
            tok = edits.box_mask(cv, lambda t: (x0, y0, x1, y1))
        else:                                     # a token-grid mask [F, h, w] written by the agent's analysis
            tok = _load_grid(spec["file"], (f, gh, gw), "file")
        return tok

    def edit_region(self, spec, src_id, src, cv):
        """The re-rendered latent region of a mask spec: feathered outward, then the cells of
        spec["protect"] (people, hands next to the edit) set back to 0 so they are always held."""
        lat = edits.soften(self.lat_mask(spec, src_id, src, cv), spec.get("feather", 1))
        if "protect" in spec:
            lat = lat * (1 - self.lat_mask(spec["protect"], src_id, src, cv))
        return lat

    def rendered(self, spec, src_id, src, cv, held=True):
        """The re-rendered region of a mask spec: its latent weights (edit_region) and the token cells
        they touch, which the job records as its edited region. With held=False (the held steps end
        before the last, `until`) every cell is re-rendered."""
        lat = self.edit_region(spec, src_id, src, cv)
        return lat, rendered_tokens(lat if held else torch.ones_like(lat))

    def margin_band(self, spec, grow, src_id, src, cv, ramp=False):
        """A margin around a mask spec's re-rendered region, its protect cells left out (latent weights
        [F, H, W]): the region grown by `grow` 32 px cells less the region, at full weight up to a one-cell
        feather; with `ramp`, a weight falling linearly from the region's edge to 0 at the grown edge."""
        core = self.edit_region(spec, src_id, src, cv)
        if not ramp:
            grown = self.edit_region(dict(spec, dilate=spec.get("dilate", 0) + grow), src_id, src, cv)
            return (grown - core).clamp(0, 1)
        base, width = self.lat_mask(spec, src_id, src, cv) > 0.5, 2 * grow
        fall = base.float()
        for k in range(1, width + 1):
            fall[edits.dilate_mask(base, k) & ~edits.dilate_mask(base, k - 1)] = 1 - k / (width + 1)
        if "protect" in spec:
            fall = fall * (1 - self.lat_mask(spec["protect"], src_id, src, cv))
        return (fall - core).clamp(0, 1)

    def margin_mask(self, spec, band_spec, src_id, src, cv):
        """A margin drawn as its own mask spec (feathered by one cell) less a mask spec's re-rendered region and
        its protect cells (latent weights [F, H, W])."""
        band = edits.soften(self.lat_mask(band_spec, src_id, src, cv), 1)
        if "protect" in spec:
            band = band * (1 - self.lat_mask(spec["protect"], src_id, src, cv))
        return (band - self.edit_region(spec, src_id, src, cv)).clamp(0, 1)


def take_steps(traj):
    """The steps of a take's grid (takes kept before there was a choice are VDN-H3's 8)."""
    return traj.get("steps", sampler.VDN_STEPS)


# Additional control fields (freedirector.control.hooks): their steps are VDN-H3's, refused on another grid
VDN_ONLY = ("early", "pull", "guide", "shot_route", "reframe_at", "defocus", "color", "stage", "hold_stage")


def rendered_tokens(lat):
    """Token cells [F, h, w] with any latent weight > 0 in [F, H, W]: only the other cells are held."""
    return F.max_pool2d(lat.float()[:, None], 2)[:, 0] > 0


def footprint(lat):
    """The token cells [F, h, w] a bool latent-grid mask [F, H, W] touches."""
    return F.max_pool2d(lat.float()[:, None], 2)[:, 0] > 0.5


def load_array(path, what):
    """An array file a job names (a mask's file or latent_file, a state's file), read as data, never as code: a .npy
    with no pickled objects in it, or a .pt holding one tensor (torch's weights-only load)."""
    if not os.path.isfile(path):
        raise ValueError(f"{what} {path}: no such file")
    if os.path.getsize(path) > MAX_FILE:
        raise ValueError(f"{what} {path}: {os.path.getsize(path) >> 20} MiB, more than any array of a take")
    try:
        if path.endswith(".npy"):
            a = np.load(path, allow_pickle=False)
            a = torch.from_numpy(np.ascontiguousarray(a, a.dtype.newbyteorder("="))) if isinstance(a, np.ndarray) else a
        else:
            a = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001 (a file the agent wrote: whatever refuses it, the job says what)
        raise ValueError(f"{what} {path}: not an array the worker reads as data ({type(e).__name__}: "
                         f"{(str(e).splitlines() or [''])[0]})") from None
    if not isinstance(a, torch.Tensor):
        raise ValueError(f"{what} {path} holds a {type(a).__name__}, not one array")
    return a


def _all_finite(m):
    if m.is_floating_point() and m.element_size() == 1:
        return bool(torch.isfinite(m.to(torch.float32)).all())
    try:
        return bool(torch.isfinite(m).all())
    except NotImplementedError:
        if m.is_floating_point() and m.element_size() < 4:
            return bool(torch.isfinite(m.to(torch.float32)).all())
        if m.is_complex() and m.element_size() < 8:
            return bool(torch.isfinite(m.to(torch.complex64)).all())
        raise


def _load_grid(path, shape, key):
    """A mask file, checked against the take's grid for its key (file: token, latent_file: latent): its nonzero
    cells."""
    m = load_array(path, key)
    if tuple(m.shape) != tuple(shape):
        other = "file" if key == "latent_file" else "latent_file"
        raise ValueError(f"{key} {path} has shape {list(m.shape)}, not the take's {list(shape)}; is it a mask for "
                         f"{other!r}?")
    if (m.is_floating_point() or m.is_complex()) and not _all_finite(m):
        raise ValueError(f"{key} {path} holds NaN or inf")
    return m.bool()


def handed_state(spec, like):
    """A job's "state" ({"file": a .npy or .pt}): the video state it starts from in place of `like`, the one entering
    its start; a float array of exactly that shape, every value finite (float32, on like's device)."""
    x = load_array(spec["file"], "state")
    if tuple(x.shape) != tuple(like.shape):
        raise ValueError(f"state {spec['file']} has shape {list(x.shape)}, not {list(like.shape)}: the video state "
                         "entering the job's start is [channels, latent frames, height / 16, width / 16]")
    if not x.is_floating_point():
        raise ValueError(f"state {spec['file']} holds {x.dtype}, not floats")
    x = x.float()
    if not torch.isfinite(x).all():
        raise ValueError(f"state {spec['file']} holds NaN or inf")
    return x.to(like.device)


def bias_ranges(job):
    return [b["layers"] for item in [job, *job.get("edits", [])] if not item.get("replay")
            for b in item.get("region_bias", []) if "layers" in b]


def bias_options(spec):
    """The public block range includes both endpoints, as for attention recording."""
    options = {k: spec[k] for k in ("inside", "outside") if k in spec}
    if "layers" in spec:
        lo, hi = spec["layers"]
        if not 0 <= lo <= hi < 50:
            raise ValueError("give increasing bias layers in [0,49]")
        options["layers"] = range(lo, hi+1)
    return options


class Worker(Masks):
    model, steps = "vdn", sampler.VDN_STEPS       # the generator's (freedirector.inference.model)

    def __init__(self, name, devices=("cuda:0", "cuda:1"), split=25, stage=0, stream=False):
        from freedirector.inference.model import Generator
        self.name = name
        self.gen = Generator(devices=devices, split=split, stage=stage, stream=stream)
        self.model, self.steps = self.gen.model, self.gen.steps
        super().__init__(self.gen.device)
        self.preview = lt.Preview(self.dev)

    def step(self, k):
        """The generator's step for step k (0-8) of VDN's grid."""
        return sampler.model_step(k, self.steps)

    def steps_for(self, ks):
        """The generator's steps that VDN steps `ks` span (None: every step)."""
        return None if ks is None else sampler.model_steps(ks, self.steps)

    def gpus(self):
        """The generator's devices; none for a worker without the generator."""
        return self.gen.devices if self.gen is not None else []

    def peaks(self):
        """GiB of GPU memory reserved at most per device since the last reset (torch's caching allocator)."""
        return {str(d): round(torch.cuda.max_memory_reserved(d) / 2 ** 30, 2) for d in self.gpus()}

    # ---- jobs ------------------------------------------------------------------------------
    def run(self, job):
        """Run one job; the attention control it set up is cleared even when it fails."""
        try:
            return self._run(job)
        finally:
            attention.CONTROL.clear()

    def _run(self, job):
        out = job_dir(job["id"])
        os.makedirs(out, exist_ok=True)
        kind = job["kind"]
        if kind not in KINDS:
            raise ValueError(f"unknown job kind {kind!r}")
        if "state" in job and (kind not in STATED or kind != "repair" and ("source" not in job or "flowedit" in job)):
            raise ValueError("state is the state a job starts from: a repair's, or a branch's, explore's or generate's "
                             "from a source (not a flowedit)")
        started = time.time()
        for d in self.gpus():
            torch.cuda.reset_peak_memory_stats(d)
        record = dict(job=job, worker=self.name)
        src = self.traj(job["source"]) if "source" in job else None
        if (src is not None and take_steps(src) != self.steps
                and kind in ("generate", "explore", "branch", "harmonize", "recanvas", "decode_steps", "early_check")):
            raise ValueError(f"{job['source']} keeps the states of a {take_steps(src)}-step trajectory and this "
                             f"worker runs {self.model} in {self.steps} steps (FREEDIRECTOR_MODEL)")
        if "pose_guide" in job:
            from freedirector.inference import pose_branch

            pose_branch.validate(job, src, self.steps)
        unmapped = sorted(set(job) & set(VDN_ONLY)) if self.steps != sampler.VDN_STEPS else []
        if unmapped:
            raise ValueError(f"{unmapped} name steps of VDN-H3's 8 and are not mapped to {self.model}'s {self.steps}")
        geom = tuple(src["geometry"]) if src else (job.get("width", 960), job.get("height", 544), job.get("frames", 124))
        cv = sampler.canvas(*geom)
        if kind == "import":
            return self.import_clip(job, cv, out, record, started)
        if kind == "clip":
            return self.clip_take(job, src, cv, out, record, started)
        if kind == "maskview":                       # no denoising: draw candidate masks on the source
            prev = self.preview.frames(src["video"].to(self.dev))
            for name, spec in job["masks"].items():
                tok = self.mask(spec, job["source"], src, cv)
                mask_overlay(prev, tok, os.path.join(out, f"mask_{name}.png"))
                record[f"fraction_{name}"] = tok.float().mean().item()
            label_strip_with_ids(self.kmeans(job["source"], src["video"], job.get("k", 6)),
                                 os.path.join(out, f"labels{job.get('k', 6)}.png"))
            return self._finish_record(record, out, started)
        if kind == "analyze":
            record.update(self.analyze(job, src, cv, out))
            return self._finish_record(record, out, started)
        if kind == "early_check":
            record.update(hooks.early_readout(self, job["early"], src["maps"], src["map_steps"], src["states"],
                                              prompts.load(src["prompt"]), cv, out))
            return self._finish_record(record, out, started)
        if kind == "decode_steps":                  # the predicted clean video at given steps, VAE-decoded
            x0s = {s["step"]: s["x0"] for s in src["states"]}
            for step in job["steps"]:
                t = time.time()
                frames = media.decode_video(self.gen, x0s[self.step(step)].float())
                media.save_mp4(frames, os.path.join(out, f"step{step}.mp4"))
                record[f"decode_s_step{step}"] = round(time.time() - t, 1)
            return self._finish_record(record, out, started)
        if kind == "latent_edit":
            return self.latent_edit(job, src, cv, out, record, started)
        if kind == "branch" and "flowedit" in job:
            return self.flowedit(job, src, cv, out, record, started)
        seed = src["seed"] if src else job.get("seed", 0)
        prompt_text = job.get("prompt") or (src["prompt"] if src else None)
        enc = prompts.load(prompt_text)
        first = min((e["start"] for e in job["edits"]), default=0) if job.get("edits") else 0
        hook, x, xa, start, band, held = None, None, None, self.step(job.get("start", first)), None, None
        if job.get("hold", "noised") not in HOLDS or "hold" in job and kind != "repair":
            raise ValueError(f"hold is a repair's, one of {list(HOLDS)}, not {job['hold']!r}")
        until = self.step(job.get("until", sampler.VDN_STEPS))
        editable_tok, plate_tok, moved_eps, color_guide, session, run = None, None, None, None, None, None
        video_sched, audio_sched = sampler.schedules(self.steps, self.dev)
        sig, asig = video_sched.sigmas.tolist(), audio_sched.sigmas.tolist()
        record.update(model=self.model, grid_steps=self.steps, model_start=start, start_sigma=round(sig[start], 5))

        if kind == "recanvas":
            self._continue_info = None
            cv, x, xa, hook, editable_tok = self.recanvas(job, src, cv, seed, sig, asig)
            if self._continue_info:
                record["continue"] = self._continue_info
        elif kind in ("generate", "explore", "branch") and src is not None:
            if "resume_from" in job and not job.get("edits"):
                raise ValueError("resume_from continues an edit list: give edits")
            run = load_traj(job["resume_from"]) if "resume_from" in job else src
            if run.get("stop") == start:
                x, xa = run["video"].float(), run["audio"].float()     # continue an explore job
            else:
                entering = {s["step"]: s for s in run["states"]}
                if start not in entering:
                    raise ValueError(f"{job.get('resume_from', job['source'])} kept no state entering step {start}")
                x, xa = entering[start]["x"].float(), entering[start]["xa"].float()
            if "state" in job:
                x = handed_state(job["state"], x)
            if "pose_guide" in job:
                hook = pose_branch.prepare(self.gen, cv, job["pose_guide"], src, record)
                x = hook.entry(start, sig[start])
                lat, moved_eps = hook.region, hook.eps
                editable_tok = rendered_tokens(lat)
            if "relight" in job:
                from freedirector.control import relight
                t0 = time.perf_counter()
                spec = job["relight"]
                if spec["mode"] == "fade":
                    target = load_traj(spec["donor"])
                    if target["geometry"] != src["geometry"] or take_steps(target) != self.steps:
                        raise ValueError("relight donor has a different canvas or schedule")
                    other = {s["step"]: s for s in target["states"]}[start]["x"]
                    x = relight.fade(x, other, cv.frames, spec["time"])
                    del target, other
                elif spec["mode"] in ("fixed", "follow"):
                    rgb = relight.samples(os.path.join(job_dir(job["source"]), "video.mp4"), cv.frames, src["video"])
                    x, centers = relight.spotlight(x, src["video"], sig[start], rgb, spec)
                    record["light_center_x"] = centers.tolist()
                    del rgb
                else:
                    raise ValueError("unknown relight guide")
                record["relight_s"] = time.perf_counter() - t0
            if job.get("flip"):
                x = x.flip(-1)                     # mirror the state (signal and noise together)
                if xa is not None:
                    xa = xa.clone()
            if job.get("edits"):
                x, hook, editable_tok = self.session(job, src, cv, x, sig, start, out, record, run)
                session = hook
            if "flip_time" in job:
                x = hooks.flip_time(job, x, cv, record)
            if "move" in job:
                mv = job["move"]
                lat = self.lat_mask(mv["mask"], job["source"], src, cv).bool().to(self.dev)
                lh, lw = cv.latent_hw
                dy, dx = int(round(mv["shift"][0] * lh / 2)) * 2, int(round(mv["shift"][1] * lw / 2)) * 2
                x, _, _ = edits.move_subject(x.to(self.dev), src["eps"].to(self.dev), sig[start], lat,
                                             lambda t: (dy, dx))
                record["moved_tokens_fraction"] = footprint(lat.cpu()).float().mean().item()
            if "mask" in job:
                lat, editable_tok = self.rendered(job["mask"], job["source"], src, cv, held=until >= self.steps)
                band = self.margin(job, src, cv, record)
                hook = edits.Blend(_AsResult(src, self.dev), lat.to(self.dev), until=until, band=band)
            if "state_ops" in job:                 # edit the state itself before continuing (early-step control)
                x, moved_eps, fills = self.state_ops(job, src, cv, x.to(self.dev).float(), sig[start])
                record["state_ops"] = [o["type"] for o in job["state_ops"]]
                if fills["notes"]:
                    record["fill"] = fills["notes"]
                if fills["plate"] is not None:
                    hook, editable_tok, plate_tok = self.hold_plate(hook, src, job, fills["plate"])
                    record["plate_fraction"] = plate_tok.float().mean().item()
            if "init_stage" in job:
                x = hooks.init_stage(self, job, x, sig[start])
        elif kind == "harmonize":
            z = apply_op(src["video"].to(self.dev), job["op"])
            x = sampler.noised(z, src["eps"].to(self.dev), sig[start])
            xa = {s["step"]: s for s in src["states"]}[start]["xa"].float()
        elif kind == "repair":
            lat, editable_tok = self.rendered(job["mask"], job["source"], src, cv)
            lat = lat.to(self.dev)
            z, eps = src["video"].to(self.dev), src["eps"].to(self.dev)
            if "renoise_seed" in job:     # the take's own noise still encodes what was there (it comes back faintly)
                g = torch.Generator(self.dev).manual_seed(job["renoise_seed"])
                eps = torch.where(lat[None] >= 0.999, torch.randn(eps.shape, generator=g, device=self.dev,
                                                                  dtype=eps.dtype), eps)
            x = sampler.noised(z, eps, sig[start])
            if "state" in job:
                x = handed_state(job["state"], x)
            xa = sampler.noised(src["audio"].to(self.dev), src["eps_audio"].to(self.dev), asig[start])
            band = self.margin(job, src, cv, record)
            hook = HoldLatent(z, eps, lat, sig, band)
            hook, color_guide = hooks.repair_guides(self, job, src, cv, z, hook, record)
        if band is not None and edits.margin_peak(band[1]) > 0:
            editable_tok = editable_tok | rendered_tokens(band[0]).cpu()
        if job.get("hold") == "clean":
            held = src["video"], ~editable_tok

        f, gh, gw = cv.grid
        attention.CONTROL.clear()
        recs = {}
        for spec in job.get("record", []):
            spec = {"phrase": spec} if isinstance(spec, str) else spec
            layers = range(spec["layers"][0], spec["layers"][1] + 1) if "layers" in spec else None
            recs[spec.get("name", spec["phrase"])] = attention.Record(
                spec.get("name", spec["phrase"]), prompts.token_rows(enc, spec["phrase"]), layers=layers)
        attention.CONTROL.records = list(recs.values())
        for rw in job.get("reweight", []):
            region = self.mask(rw["region"], job.get("source"), src, cv) if "region" in rw else None
            attention.CONTROL.edits.append(edits.reweight(
                prompts.token_rows(enc, rw["phrase"]), rw["weight"], steps=self.steps_for(rw.get("steps")),
                region=region))
        for rb in job.get("region_bias", []):
            region = self.mask(rb["region"], job.get("source"), src, cv)
            attention.CONTROL.edits.append(edits.region_bias(
                prompts.token_rows(enc, rb["phrase"]), region, steps=self.steps_for(rb.get("steps")),
                **bias_options(rb)))
        attention.CONTROL.edits += self.steering(job, src, cv, enc)
        scoped = bias_ranges(job)
        if scoped:
            record["bias_layers"] = scoped
        hook, color_guide, stage_guide = hooks.steer(self, job, src, cv, enc, hook, moved_eps, color_guide, record)
        observe = self.observer(job, src, cv, out, recs) if src is not None else None
        if observe is not None:
            hook = edits.Chain(observe, hook)

        # Freeze the actual resolved masks, including protected cells and any later refines. An audit
        # cannot trust paths that a subsequent run may overwrite, or the coarser editable_tok.pt.
        support = None
        if "pose_guide" in job:
            support = Support(self.steps, [start], [lat], [None])
        elif (kind in ("branch", "repair") and src is not None and "mask" in job
                and plate_tok is None and until == self.steps):
            support = Support(self.steps, [start], [lat], [band])
        elif kind == "branch" and session is not None and "resume_from" not in job:
            support = Support(self.steps, session.starts, session.regions, session.bands)
            if session.refines:
                def after_refine(ctx):
                    if ctx.step in session.refines:
                        support.update(ctx.step + 1)
                hook = edits.Chain(hook, after_refine)

        stop = self.step(job["stop"]) if kind in ("explore", "recanvas") and job.get("stop") is not None else None
        res = sampler.sample(self.gen, lambda i: enc, cv, seed, start=start, stop=stop, x=x, xa=xa, hook=hook, held=held)
        attention.CONTROL.clear()
        if support is not None and (session is None or not session.plates):
            support.save(out, record)
        if session is not None:
            moved_eps = session.eps
        if job.get("keep_audio") and src is not None:            # a video-only fix keeps the soundtrack exactly
            res.audio = src["audio"].to(res.audio.device, res.audio.dtype)
        earlier = ([s for s in (run or src)["states"] if s["step"] < start]
                   if (src and kind in ("branch", "explore", "generate")) else [])
        if kind == "recanvas" and "resume_from" in job:          # the take's steps belong to this trajectory
            earlier = [s for s in load_traj(job["resume_from"])["states"] if s["step"] < start]
        states = earlier + res.states
        eps_keep = src["eps"] if (src is not None and kind in ("branch", "repair", "harmonize", "explore")) else res.eps.cpu()
        eps_audio_keep = (src["eps_audio"] if (src is not None and kind in ("branch", "repair", "harmonize", "explore"))
                          else res.eps_audio.cpu())
        if kind == "recanvas":
            eps_keep, eps_audio_keep = self._recanvas_eps
        if moved_eps is not None:                                  # the noise moved with edited subjects
            eps_keep = moved_eps.cpu()
        maps = {n: torch.stack([r.map(s).reshape(f, gh, gw) for s in sorted(r.sums)]) for n, r in recs.items() if r.sums}
        traj = dict(prompt=prompt_text, seed=seed, geometry=(cv.width, cv.height, cv.frames), states=states,
                    video=res.video.cpu(), audio=res.audio.cpu(), eps=eps_keep, eps_audio=eps_audio_keep,
                    maps=maps, map_steps={n: sorted(r.sums) for n, r in recs.items() if r.sums},
                    complete=(kind in ("generate", "branch") and (start == 0 or src is not None)), stop=stop,
                    steps=self.steps)
        torch.save(traj, os.path.join(out, "traj.pt"))
        self.traj_cache = {job["id"]: traj}
        record.update(nfe=len(res.seconds), denoise_s=sum(res.seconds), canvas=[cv.width, cv.height, cv.frames])
        if color_guide is not None:
            record["guide_log"] = color_guide.log
        if stage_guide is not None:
            record["stage_log"] = stage_guide.log
        if "early" in job:
            record.update(hooks.early_readout(self, job["early"], maps, traj["map_steps"], res.states, enc, cv, out))
        if stop is not None:                  # a probe: its last prediction, decoded, is what goals are measured on
            lt.strip(self.preview.frames(res.states[-1]["x0"].float().to(self.dev)), os.path.join(out, "preview.png"))
            t = time.time()
            media.save_mp4(media.decode_video(self.gen, res.states[-1]["x0"].float().to(self.dev)),
                           os.path.join(out, "prediction.mp4"))
            record["prediction_decode_s"] = time.time() - t
            return self._finish_record(record, out, started)

        t = time.time()
        frames = media.decode_video(self.gen, res.video)
        audio, sr = media.decode_audio(self.gen, res.audio, cv.audio_latents)
        record["decode_s"] = time.time() - t
        media.save_mp4(frames, os.path.join(out, "video.mp4"), audio=audio, sample_rate=sr)
        media.contact_sheet(frames, os.path.join(out, "sheet.png"), width=320, title=f"{job['id']}")
        prev = self.preview.frames(res.video)
        lt.strip(prev, os.path.join(out, "preview.png"))
        if editable_tok is not None:                              # the token cells actually re-rendered
            mask_overlay(prev, editable_tok, os.path.join(out, "mask.png"))
            torch.save(editable_tok.cpu(), os.path.join(out, "editable_tok.pt"))
            record["editable_fraction"] = editable_tok.float().mean().item()
        if plate_tok is not None:                                 # and those held to the take's background
            torch.save(plate_tok, os.path.join(out, "plate_tok.pt"))
        for n, m in maps.items():
            heat = m.float()
            heat = (heat / heat.flatten(2).amax(2).clamp_min(1e-8)[..., None, None]).mean(0)   # per-frame norm, step mean
            media.heat_overlay(frames, heat, os.path.join(out, f"attn_{n}.png"),
                               title=f"{n}: video->text attention, mean over steps {traj['map_steps'][n]}")
        if src is not None and kind not in ("recanvas",):
            src_prev = self.preview.frames(src["video"].to(self.dev))
            record["preview_psnr_vs_source"] = _psnr(prev, src_prev)
            if editable_tok is not None and not editable_tok.all():
                kept = ~editable_tok if plate_tok is None else ~(editable_tok | plate_tok.to(editable_tok.device))
                keep = kept.repeat_interleave(8, 1).repeat_interleave(8, 2)
                record["kept_region_psnr"] = _psnr(prev, src_prev, keep)
        return self._finish_record(record, out, started)

    def flowedit(self, job, src, cv, out, record, started):
        """A branch by FlowEdit (sampler.flowedit, the harness's flowedit tool) from its `start` on, inside its `mask`:
        the job's prompt the target, the source described by job["flowedit"]["source_prompt"] or else its own prompt,
        the draws' seed job["flowedit"]["seed"]; every other cell and the audio stay the source's. Its states are the
        edited latents under the source's noise, as an imported clip's, so it can be branched from in turn. With
        job["flowedit"]["redraw"] the replacement's redraw (Worker.redraw) takes its strength's share of each step."""
        fe, start = job["flowedit"], self.step(job["start"])
        lat, editable_tok = self.rendered(job["mask"], job["source"], src, cv)
        entering = {s["step"]: s for s in src["states"]}
        attention.CONTROL.clear()
        sig = sampler.schedules(self.steps, self.dev)[0].sigmas.tolist()
        target = prompts.load(job["prompt"])
        redraw = (self.redraw(job, src, cv, target, entering[start]["x"], sig, start, out, record)
                  if "redraw" in fe else None)
        share = redraw.strength if redraw else 0
        t = time.time()
        video = sampler.flowedit(self.gen, prompts.load(fe.get("source_prompt") or src["prompt"]), target, cv,
                                 src["video"].to(self.dev).float(), lambda i: entering[i]["xa"].float(), start, lat,
                                 fe.get("seed", 0), steps=self.steps, redraw=redraw)
        record.update(model=self.model, grid_steps=self.steps, model_start=start, start_sigma=round(sig[start], 5),
                      nfe=(2 * (share < 1) + (share > 0)) * (self.steps - start), denoise_s=time.time() - t,
                      canvas=[cv.width, cv.height, cv.frames])
        # FlowEdit stores the final edit re-noised across the entire grid, including before start.
        Support(self.steps, [0], [lat], [None]).save(out, record)
        z, eps = video.cpu(), src["eps"].float()
        kept = [dict(s, x=sampler.noised(z, eps, s["sigma"]).half(), x0=z.half())
                for _, s in sorted(entering.items())]
        torch.save(dict(prompt=job["prompt"], seed=src["seed"], geometry=(cv.width, cv.height, cv.frames), states=kept,
                        video=z, audio=src["audio"], eps=src["eps"], eps_audio=src["eps_audio"], maps={}, map_steps={},
                        complete=True, stop=None, steps=self.steps), os.path.join(out, "traj.pt"))
        t = time.time()
        frames = media.decode_video(self.gen, video)
        audio, sr = media.decode_audio(self.gen, src["audio"].to(self.dev), cv.audio_latents)
        record["decode_s"] = time.time() - t
        media.save_mp4(frames, os.path.join(out, "video.mp4"), audio=audio, sample_rate=sr)
        media.contact_sheet(frames, os.path.join(out, "sheet.png"), width=320, title=f"{job['id']}")
        prev, src_prev = self.preview.frames(video), self.preview.frames(src["video"].to(self.dev))
        lt.strip(prev, os.path.join(out, "preview.png"))
        mask_overlay(prev, editable_tok, os.path.join(out, "mask.png"))
        torch.save(editable_tok.cpu(), os.path.join(out, "editable_tok.pt"))
        record.update(editable_fraction=editable_tok.float().mean().item(),
                      preview_psnr_vs_source=_psnr(prev, src_prev))
        if not editable_tok.all():
            keep = (~editable_tok).repeat_interleave(8, 1).repeat_interleave(8, 2)
            record["kept_region_psnr"] = _psnr(prev, src_prev, keep)
        return self._finish_record(record, out, started)

    def redraw(self, job, src, cv, enc, x, sig, start, out, record):
        """The replacement's redraw a flowedit job blends in (sampler.Redraw): job["flowedit"]["redraw"] = {"strength"
        (its share of each step, 0..1), "state_ops", "region_bias", "lock"} is one edit of branch's edit list over
        the job's mask, entering at the job's start: the state entering there (x) changed by its ops (each look's cells
        painted its rgb, on the take's own noise), then each step one model call under the job's prompt (enc) with its
        steering, on for that call only (FlowEdit's calls see none), and its hold (its lock; every cell outside the
        mask the source's)."""
        rd = job["flowedit"]["redraw"]
        edit = {"name": "redraw", "start": job["start"], "mask": job["mask"],
                **{k: rd[k] for k in ("state_ops", "region_bias", "lock") if k in rd}}
        redrawn = {"source": job["source"], "edits": [edit]}
        x, hold, _ = self.session(redrawn, src, cv, x, sig, start, out, record, src)
        steer = self.steering(redrawn, src, cv, enc)

        def step(i, x, xa):
            attention.CONTROL.edits = steer
            try:
                return sampler.sample(self.gen, lambda k: enc, cv, src["seed"], start=i, stop=i + 1, x=x, xa=xa,
                                      hook=hold, keep=False).video
            finally:
                attention.CONTROL.edits = []
        return sampler.Redraw(rd["strength"], x, step)

    # ---- a video from outside -----------------------------------------------------------------
    @functools.cached_property
    def _import_reuse(self):
        from freedirector.inference.import_reuse import ImportReuse
        return ImportReuse()

    def import_clip(self, job, cv, out, record, started):
        """A clip as a take (freedirector.codecs.clip): its frames encoded by the VAE, and each step's state the one the sampler
        would hold there, (1 - sigma) z + sigma eps, with the seed's noise, another job's (`noise_from`, a take of
        the same canvas), or with noise "invert" the states found by running the sampler backwards from z (invert).
        It has no recorded attention, and the clip's sound is not brought in. video.mp4 is the clip's frames,
        recon.mp4 the VAE's reconstruction."""
        from freedirector.codecs import clip
        from freedirector import prompts
        load_started = time.perf_counter()
        px = clip.load(job["path"], job.get("start_s", 0.0), cv.frames, job.get("span_s"), cv.width, cv.height,
                       canvas=True, record=record, pad=job.get("pad", False))
        record["clip_load_s"] = time.perf_counter() - load_started
        t = time.time()
        key, z = self._import_reuse.encode(self.model, self.gen, px, record=record)
        record["encode_s"] = time.time() - t
        seed = job.get("seed", 0)
        eps, eps_audio = sampler.seed_noise(cv, seed, "cpu")
        if job.get("noise_from"):
            ref = self.traj(job["noise_from"])
            if tuple(ref["eps"].shape) != tuple(eps.shape):
                raise ValueError(f"noise_from {job['noise_from']}: its noise is {tuple(ref['eps'].shape)}, this "
                                 f"canvas's {tuple(eps.shape)}")
            eps = ref["eps"].to("cpu", torch.float32, copy=True)
            eps_audio = ref["eps_audio"].to("cpu", torch.float32, copy=True)
        audio = torch.zeros_like(eps_audio)
        video_sched, audio_sched = sampler.schedules(self.steps, "cpu")
        sig, asig = video_sched.sigmas.tolist(), audio_sched.sigmas.tolist()
        if job.get("noise") == "invert":
            states, eps, record["inversion"] = self.invert(prompts.load(job["prompt"]), cv, z, audio, eps_audio, sig,
                                                           asig, job.get("invert_iters", 2))
        else:
            states = [dict(step=i, sigma=sig[i], x=sampler.noised(z, eps, sig[i]).half(), x0=z.half(),
                           xa=sampler.noised(audio, eps_audio, asig[i]), x0a=audio.clone()) for i in range(self.steps)]
        traj = dict(prompt=job["prompt"], seed=seed, geometry=(cv.width, cv.height, cv.frames), states=states,
                    video=z, audio=audio, eps=eps, eps_audio=eps_audio, maps={}, map_steps={}, complete=True, stop=None,
                    steps=self.steps)
        torch.save(traj, os.path.join(out, "traj.pt"))
        self.traj_cache = {job["id"]: traj}
        t = time.perf_counter()
        psnr = self._import_reuse.publish(key, out)
        record["import_mp4_reused"] = psnr is not None
        decode_s = 0.
        if psnr is None:
            recon = self._import_reuse.decode(key, self.gen, z)
            decode_s = time.perf_counter() - t
            psnr = round(_psnr(recon, px), 2)
            t = time.perf_counter()
            self._import_reuse.save(key, out, px, recon, psnr)
        record.update(nfe=0, denoise_s=0.0, decode_s=decode_s, canvas=[cv.width, cv.height, cv.frames],
                      grid_steps=self.steps, recon_psnr_db=psnr, import_mp4_s=time.perf_counter() - t)
        media.contact_sheet(px, os.path.join(out, "sheet.png"), width=320, title=job["id"])
        lt.strip(self.preview.frames(z.to(self.dev)), os.path.join(out, "preview.png"))
        return self._finish_record(record, out, started)

    def invert(self, enc, cv, z, audio, eps_audio, sig, asig, iters):
        """The states of a trajectory that ends at z, found backwards from the last step: a step takes x_i to
        x_{i+1} = x_i + (sigma_i - sigma_{i+1}) v(x_i), so x_i is solved from x_{i+1} by `iters` fixed-point model
        calls starting at x_{i+1}, each moved (1 - sigma_i) / (1 - sigma_{i+1}) of the way (the signal's prediction
        changes 1 / (1 - sigma) times as fast as the state, so the plain iteration overshoots by sigma_i - sigma_{i+1}
        over 1 - sigma_i: 1.7 times at VDN's last step); the audio rows follow their seed noise. Returns the states as
        import keeps them, the noise (the state at sigma 1) and each step's last relative change (how far the solve
        was from settling)."""
        t, x_next = time.time(), z.to(self.dev).float()
        states, change = [None] * self.steps, [None] * self.steps
        for i in reversed(range(self.steps)):
            xa = sampler.noised(audio, eps_audio, asig[i]).to(self.dev)
            x = x_next.clone()
            damp = (1 - sig[i]) / (1 - sig[i + 1]) if i else 1.0
            for _ in range(iters):
                st = sampler.sample(self.gen, lambda s: enc, cv, 0, start=i, stop=i + 1, x=x, xa=xa).states[0]
                new = x_next - (sig[i] - sig[i + 1]) * (st["x0"].to(self.dev).float() - x) / sig[i]
                change[i] = round(float((new - x).norm() / x.norm().clamp_min(1e-8)), 5)
                x = x + damp * (new - x)
            states[i] = dict(step=i, sigma=sig[i], x=x.half().cpu(), x0=st["x0"], xa=xa.cpu(), x0a=st["x0a"])
            x_next = x
        return states, x.cpu(), {"iters": iters, "nfe": iters * self.steps, "seconds": round(time.time() - t, 1),
                                 "change": change}

    # ---- a clip of a take, as a take ----------------------------------------------------------
    def clip_take(self, job, src, cv, out, record, started):
        """Latent frames job["latents"] [l0, l1] of a stored take as a take of its own: every stored state, the seed
        noise and the soundtrack's latents over the same seconds, under the clip's own prompt (its shots timed from
        the clip's start), so an edit of a few shots runs on their frames only. l0 is a VAE chunk's first latent
        frame and the clip holds 5n + 2 of them (a canvas of 17n + 5 frames, as the VAE cuts the take); its video is
        decoded from its slice of the take's final latent. traj["clip_of"] says where it came from (latent_edit's
        insert puts an edited clip back)."""
        l0, l1 = job["latents"]
        count = l1 - l0 + 1
        if l0 % edits.CHUNK or count % edits.CHUNK != 2 or l1 >= cv.latent_frames:
            raise ValueError(f"latents {l0}-{l1}: a clip starts at a VAE chunk's first latent frame (a multiple of "
                             f"{edits.CHUNK}) and holds 5n + 2 latent frames of the take's {cv.latent_frames}")
        frames = 17 * (count // edits.CHUNK) + 5
        part = sampler.canvas(cv.width, cv.height, frames)
        f0 = 17 * (l0 // edits.CHUNK)
        a0 = min(round(f0 / 24 * 40), cv.audio_latents - part.audio_latents)    # 40 audio latents a second
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MINIMAX_H3_AUDIO_CHANNELS
        rows = torch.cat([torch.arange(c * cv.audio_latents + a0, c * cv.audio_latents + a0 + part.audio_latents)
                          for c in range(MINIMAX_H3_AUDIO_CHANNELS)])
        cut = lambda v: v[:, l0:l1 + 1].clone()
        states = [dict(s, x=cut(s["x"]), x0=cut(s["x0"]), xa=s["xa"][rows].clone(), x0a=s["x0a"][rows].clone())
                  for s in src["states"]]
        traj = dict(prompt=job["prompt"], seed=src["seed"], geometry=(cv.width, cv.height, frames), states=states,
                    video=cut(src["video"]), audio=src["audio"][rows].clone(), eps=cut(src["eps"]),
                    eps_audio=src["eps_audio"][rows].clone(), maps={}, map_steps={}, complete=True, stop=None,
                    steps=take_steps(src), clip_of=dict(source=job["source"], latents=[l0, l1],
                                                        frames=[f0, f0 + frames - 1], audio=[a0, a0 + part.audio_latents]))
        torch.save(traj, os.path.join(out, "traj.pt"))
        self.traj_cache = {job["id"]: traj}
        t = time.time()
        px = media.decode_video(self.gen, traj["video"].to(self.dev))
        audio, sr = media.decode_audio(self.gen, traj["audio"].to(self.dev), part.audio_latents)
        media.save_mp4(px, os.path.join(out, "video.mp4"), audio=audio, sample_rate=sr)
        media.contact_sheet(px, os.path.join(out, "sheet.png"), width=320, title=job["id"])
        record.update(nfe=0, decode_s=time.time() - t, canvas=[cv.width, cv.height, frames], clip_of=traj["clip_of"])
        return self._finish_record(record, out, started)

    # ---- FlashLib: direct numerical edits and readouts ------------------------------------------
    def latent_edit(self, job, src, cv, out, record, started):
        """Edit the finished latent directly (0 NFE); a later `repair` job harmonises it."""
        from freedirector.control import analysis
        z = src["video"].to(self.dev).float()
        notes, saved = [], {}
        for op in job["ops"]:
            t0 = time.perf_counter()
            if op["type"] == "recolor":
                lat = self.lat_mask(op["mask"], job["source"], src, cv)
                a, b, r2 = analysis.fit_latent_rgb(z, self.preview.frames(z))
                z, before, after = analysis.recolor(z, lat, a, b, op["target_rgb"], op.get("strength", 1.0),
                                                    op.get("keep_luma", True))
                notes.append(dict(op="recolor", r2=r2.tolist(), rgb_before=before.tolist(), rgb_after=after.tolist()))
            elif op["type"] == "move":
                lat = self.lat_mask(op["mask"], job["source"], src, cv).bool().to(self.dev)
                lh, lw = cv.latent_hw
                dy, dx = int(round(op["shift"][0] * lh / 2)) * 2, int(round(op["shift"][1] * lw / 2)) * 2
                zero = torch.zeros_like(z)
                z, _, _ = edits.move_subject(z, zero, 0.0, lat, lambda t: (dy, dx))
                saved.update(move_mask=lat.cpu(), move_shift=(dy, dx))
                notes.append(dict(op="move", shift_latent_px=[dy, dx], tokens=footprint(lat.cpu()).float().mean().item()))
            elif op["type"] in ("zoom", "pan"):
                z = apply_op(z, op)
                notes.append(dict(op=op["type"]))
            elif op["type"] == "flip":
                z = z.flip(-1)
                notes.append(dict(op="flip"))
            elif op["type"] == "relayout":          # move the draft's people to where a 3D stage puts them
                z, eps_moved, moves = hooks.relayout(self, op, src, cv, z)
                notes.append(dict(op="relayout", moves=moves))
            elif op["type"] == "fill":
                lat = self.lat_mask(op["mask"], job["source"], src, cv).bool().to(self.dev)
                tok = footprint(lat.cpu())
                if op.get("method", "harmonic") == "knn":
                    excl = (self.lat_mask(op["exclude"], job["source"], src, cv).bool()
                            if "exclude" in op else None)
                    sources = torch.full(lat.shape, -1, dtype=torch.long)
                    z = analysis.knn_fill(z, lat, excl, row_weight=op.get("row_weight", 0.5), sources=sources)
                    saved.update(knn_sources=sources, fill_exclude=None if excl is None else excl.cpu())
                else:
                    for t in range(z.shape[1]):
                        if bool(lat[t].any()):
                            z[:, t:t + 1] = edits.harmonic_fill(z[:, t:t + 1], lat[t], iters=op.get("iters", 300))
                saved["fill_hole"] = lat.cpu()
                notes.append(dict(op="fill", method=op.get("method", "harmonic"), tokens=tok.float().mean().item()))
            elif op["type"] == "insert":            # an (edited) clip's latent frames back in their place
                part = load_traj(op["job"])["video"].to(self.dev).float()
                at = op["at"]
                if at < 0 or at + part.shape[1] > z.shape[1] or part.shape[2:] != z.shape[2:]:
                    raise ValueError(f"{op['job']}'s {part.shape[1]} latent frames do not fit at {at} of {z.shape[1]}")
                z[:, at:at + part.shape[1]] = part
                notes.append(dict(op="insert", job=op["job"], latents=[at, at + part.shape[1] - 1]))
            elif op["type"] == "paste":             # frames made in pixel space (e.g. inpainted), inside the mask
                import av
                with av.open(op["video"]) as c:
                    px = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
                pasted = media.encode_video(self.gen, torch.from_numpy(px)).float().to(self.dev)
                lat = self.lat_mask(op["mask"], job["source"], src, cv).bool().to(self.dev)
                z = torch.where(lat[None], pasted, z)
                notes.append(dict(op="paste", cells=lat.float().mean().item()))
            else:
                raise ValueError(op["type"])
            torch.cuda.synchronize(self.dev)
            notes[-1]["ms"] = (time.perf_counter() - t0) * 1e3
        if saved:
            torch.save(saved, os.path.join(out, "edit_masks.pt"))
        traj = dict(src, video=z.cpu(), states=[], maps={}, map_steps={}, complete=False, stop=None)
        if any(o["type"] == "relayout" for o in job["ops"]):
            traj["eps"] = eps_moved.cpu()                           # the noise moved with the content
        torch.save(traj, os.path.join(out, "traj.pt"))
        self.traj_cache = {job["id"]: traj}
        t = time.time()
        frames = media.decode_video(self.gen, z)
        audio, sr = media.decode_audio(self.gen, src["audio"], cv.audio_latents)
        record.update(nfe=0, denoise_s=0.0, decode_s=time.time() - t, ops=notes)
        media.save_mp4(frames, os.path.join(out, "video.mp4"), audio=audio, sample_rate=sr)
        media.contact_sheet(frames, os.path.join(out, "sheet.png"), width=320, title=job["id"])
        lt.strip(self.preview.frames(z), os.path.join(out, "preview.png"))
        return self._finish_record(record, out, started)

    def analyze(self, job, src, cv, out):
        """Readouts of a trajectory: shared-PCA view of every step's predicted clean video,
        k-means layout agreement with the final, the subject's mean motion per step (kNN), and
        connected subject regions per frame (duplicates)."""
        from freedirector.control import analysis
        res = {}
        z = src["video"].to(self.dev).float()
        states = src.get("states", [])
        if states:
            x0s = [s["x0"].float().to(self.dev) for s in states] + [z]
            mean, comps = analysis.shared_pca(x0s)
            rows, names = [], []
            for s, x0 in zip([st["step"] for st in states] + ["final"], x0s):
                rgb, _ = lt.pca_rgb(x0, basis=(mean, comps))
                rows.append(lt.strip(rgb, os.path.join(out, f".pca_{s}.png")))
                names.append(f"shared-PCA view of the predicted clean video at step {s}")
            media.grid_sheet(rows, os.path.join(out, "dynamics_pca.png"), names)
        if "subject" in job:
            lat = self.lat_mask(job["subject"], job["source"], src, cv).bool()
            tok = footprint(lat)
            per_step = []
            for s in states:
                mf = analysis.motion_field(s["x0"].float().to(self.dev), lat)
                per_step.append(dict(step=s["step"], mean_dx=mf[:, 1].mean().item(), mean_dy=mf[:, 0].mean().item()))
            mf = analysis.motion_field(z, lat)
            per_step.append(dict(step="final", mean_dx=mf[:, 1].mean().item(), mean_dy=mf[:, 0].mean().item()))
            res["subject_motion"] = per_step
            _, sizes = analysis.components(tok.to(self.dev), min_size=job.get("min_size", 4))
            res["subject_regions_per_frame"] = [len(s) for s in sizes]
            res["subject_region_sizes_mid"] = sizes[len(sizes) // 2]
        with open(os.path.join(out, "analysis.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        return res

    def session(self, job, src, cv, x, sig, start, out, record, run):
        """A branch with an edit list (job["edits"]): each edit {"name", "start" (its entry step), "mask" (its
        re-rendered region, with "protect" and "feather" as in a job's mask), "margin", "state_ops",
        "region_bias", "reweight"} is held on the source until its entry step, then changed by its state ops and
        re-rendered under the job's prompt. `run` is the trajectory the state entering `start` comes from: the
        source, or job["resume_from"] (an earlier run of edits, e.g. a probe that stopped at `start`), whose
        edits that entered before `start` go on from its state inside their (possibly new) regions, while
        everything else starts over from the source's state there: edits entering at `start` or later (a
        rollback of one edit) and the cells an edit's region no longer holds (a region cut down to the object
        once its shape is set). An edit with "replay" is not re-rendered and runs no ops: its cells (its region
        and margin, grown by its refines' margins) follow that run's states from `start` to the end, which held
        them on the source until its entry, so the edits a resume leaves as they were come out as that run made
        them, whatever their entry. Returns that state, the hook and the token cells edited."""
        names = [e["name"] for e in job["edits"]]
        if len(set(names)) != len(names):
            raise ValueError(f"edit names repeat: {names}")
        clash = sorted({"mask", "state_ops", "move", "flip", "margin", "until"} & set(job))
        if clash:
            raise ValueError(f"{clash} are a single edit's fields; with an edit list each edit carries its own")
        regions, bands, starts, enter, tok, plates = [], [], [], {}, None, []
        for e in job["edits"]:
            lat, t = self.rendered(e["mask"], job["source"], src, cv)
            k = self.step(e["start"])
            if k < start and run is src:
                raise ValueError(f"edit {e['name']} enters at step {e['start']}, before the job's start")
            band = (self.margin({"margin": e["margin"], "mask": e["mask"], "source": job["source"]}, src, cv, {})
                    if "margin" in e else None)
            if band is not None and edits.margin_peak(band[1]) > 0:
                t = t | rendered_tokens(band[0]).cpu()
            regions.append(lat.to(self.dev))
            bands.append(band)
            starts.append(k)
            tok = t if tok is None else tok | t
            if e.get("state_ops") and k >= start and not e.get("replay"):
                enter.setdefault(k, []).append(functools.partial(self._edit_ops, e, job["source"], src, cv, plates,
                                                                 record))
        replayed, replay_cells, replay_parts = [i for i, e in enumerate(job["edits"]) if e.get("replay")], None, []
        for i in replayed:
            e = job["edits"][i]
            if run is src or run.get("stop") is not None:
                raise ValueError(f"edit {e['name']}: replay holds it as a finished resume_from rendered it")
            c = regions[i] > 0 if bands[i] is None else (regions[i] > 0) | (bands[i][0].to(self.dev) > 0)
            grow = max((spec.get("margin", 1) for spec in _refines(e)), default=0)  # a refine's margin, past the region
            c = edits.dilate_mask(c, grow) if grow else c
            replay_cells = c if replay_cells is None else replay_cells | c
            replay_parts.append((starts[i], c))
        eps = run["eps"].to(self.dev).float()
        x = x.to(self.dev).float()
        late = []
        if run is not src:                         # everything but the regions of the edits that go on starts over
            held = {s["step"]: s for s in src["states"]}[start]["x"].to(self.dev).float()
            none = torch.zeros_like(held[0], dtype=torch.bool)
            grown = [(r > 0) if b is None else (r > 0) | (b[0] > 0) for r, b in zip(regions, bands)]
            either = lambda masks: functools.reduce(torch.logical_or, masks, none)
            anew = either([g for i, (g, k) in enumerate(zip(grown, starts)) if k >= start and i not in replayed])
            # the run's noise is its final one: it fits the run's state only where its edit had entered by `start`
            # (a replayed edit entering later was held on the source there, its noise moved by its ops later)
            on_run = (either([g for g, k in zip(grown, starts) if k < start])
                      | either([c for k, c in replay_parts if k <= start])) & ~anew
            late = [(k, c & ~anew & ~on_run) for k, c in replay_parts if k > start]
            keep = on_run | either([c for _, c in late])
            x = torch.where(keep[None], x, held)
            run_eps, eps = eps, torch.where(on_run[None], eps, src["eps"].to(self.dev).float())
            late = [(k, c, run_eps) for k, c in late]
            record["resumed_from"] = job["resume_from"]
        for op in enter.get(start, []):
            x, eps = op(x, eps, sig[start])
        guides, fit = {}, None
        for i, e in enumerate(job["edits"]):
            if "color" in e and i not in replayed:
                if fit is None:                    # the latent -> rgb probe, fitted once on the source's take
                    from freedirector.control import analysis
                    z = src["video"].to(self.dev).float()
                    fit = analysis.fit_latent_rgb(z, self.preview.frames(z))[:2]
                guides[i] = functools.partial(_color_guide, e["color"], regions[i] > 0, *fit,
                                              self.steps_for(e["color"].get("steps")))
        record["edits"] = [{"name": e["name"], "start": e["start"],
                            "editable_fraction": round(rendered_tokens(r).float().mean().item(), 4)}
                           for e, r in zip(job["edits"], regions)]
        session = edits.Session(_AsResult(src, self.dev), regions, starts, enter, eps, bands, guides)
        session.plates = plates                    # the edits' plate fills, registered at their entry
        if replayed:
            session.replayed = set(replayed)
            session.replay = ({s["step"]: s for s in run["states"]}, run["video"], replay_cells)
            session.replay_eps = late
            tok = tok | rendered_tokens(replay_cells).cpu()
            record["replayed"] = [job["edits"][i]["name"] for i in replayed]
        at = {}
        for i, e in enumerate(job["edits"]):
            if i in replayed:
                continue
            for spec in _refines(e):
                at.setdefault(self.step(spec["at"]), []).append((i, e, spec))
            if "lock" in e:
                if i in session.guides:
                    raise ValueError(f"edit {e['name']}: a lock and a colour guide on one edit")
                session.guides[i] = edits.CoarseLock(functools.partial(lambda k: session.regions[k], i),
                                                     self.step(e["lock"]["from"]), e["lock"].get("blur", 2))
        session.refines = {k: functools.partial(self._refine, job, src, cv, out, record, items)
                           for k, items in at.items()}
        return x, session, tok

    def steering(self, job, src, cv, enc):
        """An edit list's steering (attention edits under the prompt enc): each edit's reweight and region_bias from
        its entry step on unless it lists steps, one without a region on the edit's mask; a replayed edit has none."""
        out = []
        for e in job.get("edits", []):
            if e.get("replay"):
                continue
            after = list(range(e["start"], sampler.VDN_STEPS))
            own = {k: v for k, v in e["mask"].items() if k not in maskspec.REGION}
            for rw in e.get("reweight", []):
                out.append(edits.reweight(
                    prompts.token_rows(enc, rw["phrase"]), rw["weight"], steps=self.steps_for(rw.get("steps", after)),
                    region=self.mask(rw.get("region", own), job["source"], src, cv)))
            for rb in e.get("region_bias", []):
                out.append(edits.region_bias(
                    prompts.token_rows(enc, rb["phrase"]), self.mask(rb.get("region", own), job["source"], src, cv),
                    steps=self.steps_for(rb.get("steps", after)),
                    **bias_options(rb)))
        return out

    def _refine(self, job, src, cv, out, record, items, session, ctx):
        """The edits' refines at this step, before its update (items: [(edit index, edit, refine)]): SAM finds each
        edit's new object (refine["query"]) in this step's prediction, VAE-decoded over the edit's frames, and the
        edit's region becomes that object and what it replaces (refine["with"], whose cells must be redrawn: the
        original latents there hold the old object), grown by refine["dilate"] latent cells (16 px), inside its
        region so far; a ramped margin of refine["margin"] latent cells joins it to the take, outside protected
        cells; the region's other cells (the room a large box gave the object) follow the source's latents from this
        update on. A later refine fits the sharper object closer. The masks are kept (refine_<edit>_s<step>_found.pt:
        the object; _region.pt), for the finish."""
        from freedirector.vision import regions
        from freedirector.vision.measure import Perception
        torch.cuda.empty_cache()
        per = Perception(str(self.gen.devices[0]))
        try:
            for i, e, spec in items:
                old = session.regions[i] > 0
                span = old.flatten(1).any(1).nonzero().squeeze(1)
                if not len(span):
                    continue
                lo = int(span[0]) // edits.CHUNK * edits.CHUNK
                n = max(1, math.ceil((int(span[-1]) - lo - 1) / edits.CHUNK))
                hi = lo + edits.CHUNK * n + 1                       # a decodable window: 5n + 2 latent frames
                if hi >= cv.latent_frames:
                    hi = cv.latent_frames - 1
                    lo = max(0, hi + 1 - (edits.CHUNK * n + 2))
                px = media.decode_video(self.gen, ctx.x0[:, lo:hi + 1].float())
                px = px.cpu().numpy() if torch.is_tensor(px) else np.asarray(px)
                found, _ = regions.region_masks(per, px, spec["query"], grid="latent", all=True, dilate=0)
                obj = torch.zeros_like(old)
                obj[lo:lo + found.shape[0]] = found.to(old.device)[:hi + 1 - lo]
                obj &= old.flatten(1).any(1)[:, None, None]          # only in the edit's own frames
                keep = obj.clone()
                if "with" in spec:
                    keep |= self.lat_mask(spec["with"], job["source"], src, cv).to(old.device) > 0
                keep = edits.dilate_mask(keep, spec.get("dilate", 1)) & old
                session.regions[i] = keep.float()
                band = edits.ramp_band(keep, spec.get("margin", 1)) * old.flatten(1).any(1)[:, None, None]
                if "protect" in e["mask"]:
                    band = band * (1 - self.lat_mask(e["mask"]["protect"], job["source"], src, cv).to(band.device))
                session.bands[i] = (band, 1.0)
                # Once cells leave the edited region, restore both source state and source noise.
                dropped = old & ~keep & ~(band > 0).to(old.device)
                for j, r in enumerate(session.regions):
                    if j != i:
                        dropped &= ~(r > 0).to(old.device)
                session.eps = torch.where(dropped[None].to(session.eps.device),
                                          src["eps"].to(session.eps.device).float(), session.eps)
                name = f"refine_{e['name']}_s{ctx.step}"
                torch.save(obj.cpu(), os.path.join(out, name + "_found.pt"))
                torch.save(keep.cpu(), os.path.join(out, name + "_region.pt"))
                record.setdefault("refines", []).append({
                    "edit": e["name"], "step": ctx.step, "query": spec["query"], "window": [lo, hi],
                    "found_cells": int(obj.sum()), "region_before": round(rendered_tokens(old).float().mean().item(), 4),
                    "region_after": round(rendered_tokens(keep).float().mean().item(), 4)})
        finally:
            del per
            torch.cuda.empty_cache()

    def _edit_ops(self, e, src_id, src, cv, plates, record, x, eps, sigma):
        """One edit's state ops at its entry; a plate fill's held cells join `plates` (the session's), which holds
        them to the plate from then on, and the ops' notes join the record's "fill", named by the edit."""
        x, eps, fills = self.state_ops({"state_ops": e["state_ops"], "source": src_id, "mask": e["mask"]},
                                        src, cv, x, sigma, eps)
        if fills["notes"]:
            record.setdefault("fill", []).extend({"edit": e["name"], **note} for note in fills["notes"])
        if fills["plate"] is not None:
            plate, noise, held, _ = fills["plate"]
            plates.append((plate, noise, held))
        return x, eps

    def observer(self, job, src, cv, out, recs):
        """At the steps job["preview_at"] lists (VDN steps), before the step's update: for each edit, its
        predicted clean video beside the source's at the same step (preview decoder, four latent frames
        across the edit's region: source above, the run below) in preview_s<step>_<edit>.png, the
        prediction itself in x0_s<step>.pt (fp16) and the records' maps of that step in maps_s<step>.pt."""
        steps = {self.step(s) for s in job.get("preview_at", [])}
        if not steps:
            return None
        src_x0 = {s["step"]: s["x0"] for s in src["states"]}
        f, gh, gw = cv.grid
        spans = {e["name"]: self.lat_mask(e["mask"], job["source"], src, cv).flatten(1).any(1).nonzero().squeeze(1)
                 for e in job.get("edits", [])}

        def observe(ctx):
            if ctx.step not in steps:
                return
            torch.save(ctx.x0.half().cpu(), os.path.join(out, f"x0_s{ctx.step}.pt"))
            torch.save({n: r.map(ctx.step).reshape(f, gh, gw) for n, r in recs.items() if ctx.step in r.sums},
                       os.path.join(out, f"maps_s{ctx.step}.pt"))
            for name, frames in spans.items():
                if not len(frames):
                    continue
                pick = frames[np.linspace(0, len(frames) - 1, min(4, len(frames))).round().astype(int)].tolist()
                rows = [self.preview.frames(src_x0[ctx.step], pick), self.preview.frames(ctx.x0, pick)]
                sheet = torch.cat([torch.cat(list(r), 1) for r in rows], 0)
                Image.fromarray(sheet.numpy()).save(os.path.join(out, f"preview_s{ctx.step}_{name}.png"))
        return observe

    def state_ops(self, job, src, cv, x, sigma, eps=None):
        """Apply transform / duplicate / move / mirror / retime / renoise / remove / zoom to the state entering
        the start step. Masks are mask specs, used on the latent grid (lat_mask). mirror, move and remove
        give the spot the subject leaves kNN background and fresh noise, or with fill "plate" the take's
        own background (plate_fill); retime gives it the take's background under the op's noise. `eps` is
        the state's noise (default: the source's). Returns the state, its noise and the fill: {"notes": one
        per op that names its fill, "plate": None, or (plate, noise, held, rendered) for hold_plate}."""
        from freedirector.control import analysis
        def fill(m, hole, exclude=None):
            # The entering state can contain earlier edits and its noise need not be the original
            # noise. Match donors on the clean take, then write only the hole into the current signal.
            clean = src["video"].to(m.device, m.dtype)
            filled = analysis.knn_fill(clean, hole, exclude, row_weight=0.5)
            return torch.where(hole[None], filled, m)

        keep = lambda m, hole: m
        eps = (src["eps"] if eps is None else eps).to(self.dev).float()
        secs = viz.latent_seconds(cv.frames, cv.latent_frames)
        fills = {"notes": [], "plate": None}
        seen = lambda lat: ((~lat).sum(0) >= SEEN).expand_as(lat)     # the take shows the background there

        def use_plate(op, lat, vacated):
            """fill "plate", or "auto" when the camera is still and the take shows at least half of the
            vacated cells; an op that names its fill gets a note of the choice."""
            if "fill" not in op:
                return False
            note = {"op": op["type"], "fill": op["fill"]}
            if note["fill"] == "auto":
                note["background_change"] = round(edits.background_change(src["video"].to(self.dev).float(), lat), 3)
                note["seen_share"] = round(seen(lat)[vacated].float().mean().item(), 3) if vacated.any() else 0.0
                still = note["background_change"] < STILL and note["seen_share"] >= 0.5
                note["fill"] = "plate" if still else "knn"
            fills["notes"].append(note)
            return note["fill"] == "plate"

        def hold_fill(op, x, eps, plate, vacated, held):
            """The vacated cells get `plate`: the `held` ones keep the take's own noise and are held to it at
            every step, the others get fresh noise (the op's seed) and are re-rendered."""
            if fills["plate"] is not None:
                raise ValueError("only one state op of a job can hold a fill (plate or knn_hold)")
            if op.get("from_visible"):
                noise = fresh = eps
                fills["notes"][-1]["fresh_cells"] = 0
            else:
                noise = src["eps"].to(self.dev).float()
                fresh = op_noise(op, x)
                fills["notes"][-1]["fresh_cells"] = int((vacated & ~held).sum())
            fills["plate"] = (plate, noise, held, vacated & ~held)
            new = torch.where(held[None], noise, fresh)
            return (torch.where(vacated[None], edits.noised(plate, new, sigma), x),
                    torch.where(vacated[None], new, eps))

        def plate_fill(op, x, eps, lat, vacated, rendered):
            """The vacated cells get the plate (each location's mean over the frames the subject leaves it
            uncovered). Those the take shows in at least SEEN latent frames, outside `rendered`, keep the
            take's own noise and are held to the plate at every step; the others get fresh noise and are
            re-rendered with `rendered`."""
            covered = (self.lat_mask(op["subject"], job["source"], src, cv).bool().to(self.dev)   # the whole old object
                       if "subject" in op else lat)
            plate = edits.background_fill(src["video"].to(self.dev).float(), covered)
            x, eps = hold_fill(op, x, eps, plate, vacated, vacated & seen(covered) & ~rendered)
            fills["plate"] = fills["plate"][:3] + (rendered | fills["plate"][3],)
            return x, eps

        def cells(spec):
            """Select latent cells, excluding any protected by the detector or the caller."""
            lat = self.lat_mask(spec, job["source"], src, cv).bool()
            if "protect" in spec:
                lat = lat & ~self.lat_mask(spec["protect"], job["source"], src, cv).bool().to(lat.device)
            return lat

        def op_noise(op, like):
            """Reuse the original noise for seed="take", otherwise draw noise with the given seed (default 0)."""
            if op.get("seed") == "take":
                return src["eps"].to(like.device, like.dtype)
            return torch.randn(like.shape, generator=torch.Generator(self.dev).manual_seed(op.get("seed", 0)),
                               device=like.device, dtype=like.dtype)

        @functools.cache  # One fit per source for all colour guides in this call.
        def rgb_probe():
            """Fit the RGB probe on the original latents. Moving noise can distort resumed states."""
            z = src["video"].to(self.dev).float()
            return analysis.fit_latent_rgb(z, self.preview.frames(z))

        def keyed(v, default):                # a number, or [[t_seconds, value], ...] -> per latent frame
            v = default if v is None else v
            if isinstance(v, list):
                ts, vs = zip(*v)
                return lambda f: float(np.interp(secs[f], ts, vs))
            return lambda f: float(v)

        for op in job["state_ops"]:
            lat = cells(op["mask"]) if "mask" in op else None
            if op["type"] in ("reference", "cross_cut"):
                from freedirector.inference import transfer
                region = self.edit_region(job["mask"], job["source"], src, cv)
                writable = lat.to(x.device) & (region.to(x.device) > 0)
                params = {k: v for k, v in op.items() if k not in ("type", "mask", "donor", "donor_mask")}
                if op["type"] == "cross_cut":
                    base = self.traj(_import_of(job["source"]))
                    x = transfer.cross_cut(x, sigma, writable, src["video"], base["video"], **params)
                    continue
                donor_id = op["donor"]
                donor = src if donor_id == job["source"] else self.traj(donor_id)
                donor_cv = sampler.canvas(*donor["geometry"])
                spec = dict(op.get("donor_mask", {"box": [0, 0, 1, 1]}), feather=0)
                support = self.edit_region(spec, donor_id, donor, donor_cv) > 0
                x, eps = transfer.reference(x, eps, sigma, writable, donor, support, **params)
            elif op["type"] in ("transform", "duplicate"):
                theta = edits.subject_theta(lat, keyed(op.get("dx"), 0.0), keyed(op.get("dy"), 0.0),
                                            keyed(op.get("scale"), 1.0))
                x, eps, _ = edits.transform_subject(x, eps, sigma, lat, theta,
                                                    fill if op["type"] == "transform" else keep)
            elif op["type"] == "move":
                # A foreground hold can hide one side of the donor. Keep the
                # centre used by the scaled envelope before clipping the pixels.
                theta = edits.subject_theta(lat, keyed(op.get("dx"), 0.0), keyed(op.get("dy"), 0.0),
                                            keyed(op.get("scale"), 1.0))
                if op.get("from_visible"):
                    # A restored branch may retain a rejected scene in its earlier noisy states.
                    # Initialize the enclosing region from its final signal and keep the destination noise.
                    region = self.edit_region(job["mask"], job["source"], src, cv)
                    writable = region.to(lat.device) > 0
                    if "protect" in op["mask"]:
                        writable &= ~self.lat_mask(op["mask"]["protect"], job["source"], src, cv).bool().to(lat.device)
                    lat = lat & writable
                    if not lat.any():
                        raise ValueError("move from_visible has no subject in the writable region")
                lat = lat.to(x.device)
                if op.get("from_visible"):
                    from freedirector.inference import transfer
                    writable = writable.to(x.device)
                    clean = src["video"].to(x)
                    guide, moved = transfer.move_visible(clean, lat, theta, writable)
                    plate = use_plate(op, lat, lat & ~moved)
                    background = clean if plate or not (lat & ~moved).any() else fill(clean, lat)
                    signal = torch.where(moved, guide, background)
                    x = torch.where(writable, edits.noised(signal, eps, sigma), x)
                else:
                    moved = edits.warp_frames(lat.float()[None], theta.to(x.device))[0] > 0.5
                    plate = use_plate(op, lat, lat & ~moved)
                    x, eps = edits.move_state(x, eps, sigma, lat, theta, keep if plate else fill, op_noise(op, x))
                if plate:
                    x, eps = plate_fill(op, x, eps, lat, lat & ~moved, moved)
            elif op["type"] == "reframe":        # camera: warp the whole state (signal and noise)
                x, eps = edits.reframe_state(x, eps, sigma, op.get("start_scale", 1.0), op["end_scale"],
                                             tuple(op.get("center", (0.5, 0.5))))
            elif op["type"] == "renoise":         # the op's noise in the region: the model re-draws what is there
                fresh = op_noise(op, x)
                if op.get("keep_low"):
                    fresh = edits.keep_low(eps, fresh, op["keep_low"])
                region = lat[None].to(x.device)
                if sigma >= 1:                     # step 0: the state is its noise
                    x = torch.where(region, fresh, x)
                else:
                    m = edits.signal(x, eps, sigma)
                    inside = (cells(op["blur_mask"]) if "blur_mask" in op else lat).to(x.device)
                    if op.get("fill_rgb"):                # the old object's outline in the new one's colour
                        a, b, r2 = rgb_probe()
                        m = analysis.fill_color(m, inside, a, b, op["fill_rgb"])
                        fills["notes"].append({"op": "renoise", "fill_rgb": op["fill_rgb"],
                                               "fit_r2": [round(v, 3) for v in r2.tolist()]})
                    elif op.get("blur_signal") or op.get("blur_scale"):   # the old object's place and size, not shape
                        m = edits.blur_inside(m, inside, op.get("blur_signal", 1), op.get("blur_scale"))
                    x = torch.where(region, edits.noised(m, fresh, sigma), x)
                eps = torch.where(region, fresh, eps)
            elif op["type"] == "mirror":         # only the subject goes to the mirrored side; the scene stays
                fresh = op_noise(op, x)
                lat = lat.to(x.device)
                mirrored = lat.flip(-1)
                x = torch.where(mirrored[None], x.flip(-1), x)
                eps = torch.where(mirrored[None], eps.flip(-1), eps)
                vacated = lat & ~mirrored
                if use_plate(op, lat, vacated):
                    x, eps = plate_fill(op, x, eps, lat, vacated, mirrored)
                else:                                   # background signal by kNN, fresh noise
                    # The clean source still contains the entire old subject, even at the overlap.
                    if vacated.any():
                        m = fill(edits.signal(x, eps, sigma), lat)
                        x = torch.where(vacated[None], edits.noised(m, fresh, sigma), x)
                        eps = torch.where(vacated[None], fresh, eps)
            elif op["type"] == "retime":         # the subject replays its own path backwards, turned round
                plate = edits.background_fill(src["video"].to(self.dev).float(), lat.to(self.dev))
                x, eps = edits.retime_subject(x, eps, sigma, lat, plate, op_noise(op, x))
            elif op["type"] == "remove":
                lat = lat.to(x.device)
                if use_plate(op, lat, lat):             # only the hole's border (seam cells wide) is re-rendered
                    seam = op.get("seam", 1)
                    x, eps = plate_fill(op, x, eps, lat, lat,
                                        lat & edits.dilate_mask(~lat, seam) if seam else torch.zeros_like(lat))
                elif op.get("fill") == "knn_hold":     # the take's own background copied in and held at every step
                    excl = (self.lat_mask(op["exclude"], job["source"], src, cv).bool().to(x.device)
                            if "exclude" in op else None)
                    plate = analysis.knn_fill(src["video"].to(self.dev).float(), lat, excl, row_weight=0.5)
                    seam = op.get("seam", 1)
                    border = lat & edits.dilate_mask(~lat, seam) if seam else torch.zeros_like(lat)
                    x, eps = hold_fill(op, x, eps, plate, lat, lat & ~border)
                else:
                    fresh = op_noise(op, x)
                    excl = (self.lat_mask(op["exclude"], job["source"], src, cv).bool().to(x.device)
                            if "exclude" in op else None)
                    x, eps = edits.remove_subject(x, eps, sigma, lat, lambda m, hole: fill(m, hole, excl), fresh)
            elif op["type"] == "zoom":
                x, eps = edits.zoom_state(x, eps, sigma, op["end_scale"], tuple(op.get("center", (0.5, 0.5))),
                                          op.get("keep_noise", True), op.get("start_scale", 1.0))
            elif op["type"] == "recolor":        # the region's colour changed in the state's signal, its noise kept
                m = edits.signal(x, eps, sigma)
                a, b, r2 = rgb_probe()
                m, share = analysis.recolor_pixels(m, lat.to(x.device), a, b, op["target_rgb"], op.get("hue"),
                                                   op.get("min_chroma", 0.1))
                x = torch.where(lat[None].to(x.device), edits.noised(m, eps, sigma), x)
                fills["notes"].append({"op": "recolor", "fit_r2": [round(v, 3) for v in r2.tolist()],
                                       "changed_share": round(share, 3)})
            else:
                raise ValueError(op["type"])
        return x, eps, fills

    def margin(self, job, src, cv, record):
        """A job's `margin` around its mask's region, {"grow", "ramp"} or {"mask"}, and "weight": (band cells on
        the device, weights), or None."""
        if "margin" not in job:
            return None
        mg = job["margin"]
        if "mask" in mg:
            cells = self.margin_mask(job["mask"], mg["mask"], job["source"], src, cv)
        else:
            cells = self.margin_band(job["mask"], mg["grow"], job["source"], src, cv, mg.get("ramp", False))
        record["margin_band_fraction"] = (cells > 0).float().mean().item()
        weight = mg.get("weight", 1.0)
        if isinstance(weight, dict):                       # per VDN step: each step of the generator's it spans
            weight = {j: w for k, w in weight.items() for j in self.steps_for([int(k)])}
        return cells.to(self.dev), weight

    def hold_plate(self, hook, src, job, plate):
        """Hold the spot a state op vacated to its plate: the job's region is cut down to the cells the op
        re-renders (the subject's new place, a removed subject's border, the vacated cells the take
        doesn't show) and a one-cell seam around them, and the held cells outside follow
        noised(plate, the take's noise, sigma) at every step instead of the source. Returns the hook and
        the token cells re-rendered and held to the plate."""
        plate, noise, held, rendered = plate
        seam = edits.soften(rendered.float(), 1)
        steps = take_steps(src)                                  # the branch continues its source's grid
        until = sampler.model_step(job.get("until", sampler.VDN_STEPS), steps)
        if hook is None:
            hook = edits.Blend(_AsResult(src, self.dev), seam, until=until)
        hook.editable = hook.editable.to(seam.device) * seam
        hook.plate = (plate, noise, held)
        editable = hook.editable if until >= steps else torch.ones_like(hook.editable)
        return hook, rendered_tokens(editable).cpu(), rendered_tokens(held & (editable < 1)).cpu()

    def _finish_record(self, record, out, started):
        record["wall_s"] = time.time() - started
        record["gpu_peak_gib"] = self.peaks()
        write_json(os.path.join(out, "record.json"), record)
        return record

    # ---- changing the number of latents -------------------------------------------------------
    def recanvas(self, job, src, cv, seed, sig, asig):
        """Build the new canvas, its start state and the hook that keeps the known region.
        slowmo: latent frames interpolated in time, re-noised to `start` (no known region).
        extend: source frames kept, new frames appended and generated (`keep_until` frames kept).
        outpaint: source placed inside a larger canvas; the new margins are generated."""
        op = job["op"]
        start = self.step(job.get("start", 0))
        z, dev = src["video"].to(self.dev), self.dev
        f_src = z.shape[1]
        if op["type"] == "slowmo":
            want = (f_src - 1) * op.get("factor", 2) + 1
            n = max(2, round((want - 2) / 5))
            new = sampler.Canvas(cv.width, cv.height, 17 * n + 5)
        elif op["type"] == "extend":
            new = sampler.canvas(cv.width, cv.height, cv.frames + op["add_frames"])
        elif op["type"] == "outpaint":
            new = sampler.canvas(op["width"], op.get("height", cv.height), cv.frames)
        elif op["type"] == "continue":
            hold, add = op.get("hold_chunks", 4), op["new_chunks"]
            new = sampler.Canvas(cv.width, cv.height, 17 * (hold + add) + 5)
        else:
            raise ValueError(op["type"])
        eps2, eps_a2 = sampler.seed_noise(new, op.get("seed", seed), dev)
        self._recanvas_eps = (eps2.cpu(), eps_a2.cpu())
        fn, (lh, lw) = new.latent_frames, new.latent_hw
        a_new = new.audio_latents
        audio_final = _resample_audio(src["audio"].to(dev), cv.audio_latents, a_new)
        if op["type"] == "slowmo":
            idx = torch.linspace(0, f_src - 1, fn, device=dev)
            lo = idx.floor().long().clamp(max=f_src - 1)
            hi = (lo + 1).clamp(max=f_src - 1)
            w = (idx - lo.float())[None, :, None, None]
            z2 = z[:, lo] * (1 - w) + z[:, hi] * w
            x = sampler.noised(z2, eps2, sig[start])
            xa = sampler.noised(audio_final, eps_a2, asig[start])
            return new, x, xa, None, None
        known = torch.zeros(fn, lh, lw, dtype=torch.bool, device=dev)
        audio_hold = None
        if op["type"] == "continue":
            hold_lat = 2 + 5 * hold
            p0 = f_src - hold_lat
            soft = op.get("soft_frames", 2)
            known[:hold_lat - soft] = True

            def embed(t):
                out = torch.zeros(t.shape[0], fn, lh, lw, device=dev)
                out[:, :hold_lat] = t.to(dev)[:, p0:]
                return out

            a_src = cv.audio_latents
            seconds = (5 + 17 * hold - 7) / 24.0                       # held video minus the soft frames
            a_keep = int(a_src / (cv.frames / 24.0) * seconds)
            rows_new = torch.zeros(2 * a_new, dtype=torch.bool, device=dev)
            src_rows, new_rows = [], []
            for c in range(2):
                src_rows.append(torch.arange(c * a_src + a_src - a_keep, c * a_src + a_src, device=dev))
                new_rows.append(torch.arange(c * a_new, c * a_new + a_keep, device=dev))
            src_rows, new_rows = torch.cat(src_rows), torch.cat(new_rows)
            rows_new[new_rows] = True
            audio_hold = (rows_new, src_rows, new_rows)
            self._continue_info = dict(hold_latent_frames=hold_lat, new_video_from_frame=5 + 17 * hold,
                                       audio_held_seconds=seconds)
        elif op["type"] == "extend":
            keep = op.get("keep_until", f_src - 2)
            known[:keep] = True

            def embed(t):
                out = torch.zeros(t.shape[0], fn, lh, lw, device=dev)
                out[:, :f_src] = t.to(dev)
                return out
        else:
            oy = op.get("offset_y", (lh - z.shape[2]) // 2)
            ox = op.get("offset_x", (lw - z.shape[3]) // 2)
            band = op.get("band", 2)
            known[:, oy + band:oy + z.shape[2] - band, ox + band:ox + z.shape[3] - band] = True

            def embed(t):
                out = torch.zeros(t.shape[0], fn, lh, lw, device=dev)
                out[:, :, oy:oy + t.shape[2], ox:ox + t.shape[3]] = t.to(dev)
                return out
        editable_lat = (~known).float()
        if op["type"] == "outpaint":
            editable_lat = edits.soften(editable_lat, 1)
        states = {s["step"]: s for s in src["states"]}
        if 0 not in states:                       # a source resumed from a take: x at step 0 is its seed noise
            states[0] = dict(x=src["eps"], xa=src["eps_audio"])
        target = {j: embed(states[j]["x"].float()) for j in states}
        target[self.steps] = embed(z)
        guess = torch.zeros_like(eps2)
        if op["type"] == "extend" and op.get("init") == "repeat_last":
            keep = op.get("keep_until", f_src - 2)
            guess[:, keep:] = z[:, keep - 1:keep]          # frozen last kept frame as the starting guess
        x = editable_lat * (eps2 * 1.0 if start == 0 else sampler.noised(guess, eps2, sig[start])) + \
            (1 - editable_lat) * target[start]
        xa = eps_a2 if start == 0 else sampler.noised(audio_final, eps_a2, asig[start])
        audio_targets = None
        if audio_hold is not None:
            rows_new, src_rows, new_rows = audio_hold
            audio_targets = {}
            for j in list(states) + [self.steps]:
                rows = src["audio"] if j == self.steps else states[j]["xa"]
                t = torch.zeros_like(eps_a2)
                t[new_rows] = rows.float().to(dev)[src_rows]
                audio_targets[j] = t
            xa = torch.where(rows_new[:, None], audio_targets[start], xa)
            audio_targets = (audio_targets, rows_new.float()[:, None], asig)
        hook = HoldTargets(target, editable_lat, audio_targets)
        if "resume_from" in job:                  # finish a recanvas job that was explored for a few steps
            r = load_traj(job["resume_from"])
            if r.get("stop") != start:
                raise ValueError(f"resume_from stopped at {r.get('stop')}, job starts at {start}")
            x, xa = r["video"].to(dev).float(), r["audio"].to(dev).float()
        return new, x, xa, hook, rendered_tokens(editable_lat).cpu()


def _refines(e):
    """An edit's refines, a list (one refine may be given alone)."""
    r = e.get("refine")
    return [] if r is None else r if isinstance(r, list) else [r]


def _color_guide(spec, mask, a, b, steps, step, x0):
    """An edit's colour guide (its "color"): at its steps (None: every step), the pixels of the predicted clean video
    in its region (of spec's hue, if given) moved to spec's target at their own luminance (analysis.recolor_pixels),
    `strength` of the way (default all). The state's own noise leads a colour changed only in the state back to the
    take's (sigma is 0.97 at step 2 on VDN's grid), so the prediction is held to it at every step instead."""
    if steps is not None and step not in steps:
        return x0
    from freedirector.control import analysis
    new, _ = analysis.recolor_pixels(x0, mask, a, b, spec["target_rgb"], spec.get("hue"), spec.get("min_chroma", 0.1))
    return x0 + spec.get("strength", 1.0) * (new - x0)


class _AsResult:
    """The trajectory dict seen through the attributes edits.Blend reads (`stop`: the step its video
    enters, for an explore job; None for a finished take; `steps`: its grid's)."""

    def __init__(self, traj, device):
        self.states = traj["states"]
        self.video = traj["video"].to(device)
        self.stop = traj.get("stop")
        self.steps = take_steps(traj)


class HoldLatent:
    """Fix step: outside the editable mask keep the edited latent z exactly, re-noised with its
    own seed noise to each step's level; inside, the model re-renders. `band` = (cells, weights): a margin
    joining the mask with its step's weight, as in edits.Blend."""

    def __init__(self, z, eps, editable, sigmas, band=None):
        self.z, self.eps, self.m, self.sig = z, eps, editable[None], sigmas
        self.band = band

    def __call__(self, ctx):
        r = ctx.sigma_next / ctx.sigma
        x_next = r * ctx.x + (1 - r) * ctx.x0
        keep = sampler.noised(self.z, self.eps, ctx.sigma_next) if ctx.sigma_next > 0 else self.z
        m = self.m
        if self.band is not None:
            m = m + edits.margin_weight(self.band[1], ctx.step) * self.band[0][None].to(m.device)
        ctx.x_next = m * x_next + (1 - m) * keep


class HoldTargets:
    """Keep the known region on a stored set of per-step states (an embedded source); with
    `audio` = (targets, held-row mask, audio sigmas) the held audio rows are kept the same way."""

    def __init__(self, targets, editable, audio=None):
        self.t, self.m = targets, editable[None]
        self.audio = audio

    def __call__(self, ctx):
        r = ctx.sigma_next / ctx.sigma
        x_next = r * ctx.x + (1 - r) * ctx.x0
        ctx.x_next = self.m * x_next + (1 - self.m) * self.t[ctx.step + 1]
        if self.audio is not None:
            targets, held, asig = self.audio
            ra = asig[ctx.step + 1] / asig[ctx.step]
            xa_next = ra * ctx.xa + (1 - ra) * ctx.x0a
            ctx.xa_next = held * targets[ctx.step + 1] + (1 - held) * xa_next


def _resample_audio(rows, a_src, a_new):
    """Packed audio rows [2*A, 32] -> [2*A', 32] by linear resampling in time."""
    if a_src == a_new:
        return rows
    lat = rows.reshape(2, a_src, 32).permute(0, 2, 1)
    lat = F.interpolate(lat, size=a_new, mode="linear", align_corners=True)
    return lat.permute(0, 2, 1).reshape(2 * a_new, 32).contiguous()


def _psnr(a, b, keep=None):
    if a.shape != b.shape:
        return float("nan")
    if (keep is None and a.ndim == 4 and a.numel() and a.dtype == b.dtype == torch.uint8
            and a.device.type == b.device.type == "cpu"):
        # Full resolution import: avoid several movie-sized float copies. Squared
        # byte differences are exact in float32, including for strided decoder RGB.
        scratch = np.empty(a.shape[1:], np.float32)
        total = 0.
        for x, y in zip(a.numpy(), b.numpy()):
            np.subtract(x, y, out=scratch, dtype=np.float32)
            np.square(scratch, out=scratch)
            total += scratch.sum(dtype=np.float64)
        return 10 * np.log10(255.0 ** 2 / max(total / a.numel(), 1e-10))
    d = (a.float() - b.float()) ** 2
    if keep is not None:
        m = keep[..., None].expand_as(d)
        d = d[m]
    return 10 * np.log10(255.0 ** 2 / max(d.mean().item(), 1e-10))


def apply_op(z, op):
    """Latent camera operations on a clean latent [C, F, H, W] (per-frame affine resampling)."""
    c, f, h, w = z.shape
    t = torch.linspace(0, 1, f, device=z.device)
    if op["type"] == "zoom":
        scale = 1 + (op.get("end_scale", 1.15) - 1) * t ** op.get("ease", 1.0)
        cx, cy = op.get("center", [0.5, 0.5])
        theta = torch.zeros(f, 2, 3, device=z.device)
        theta[:, 0, 0] = 1 / scale
        theta[:, 1, 1] = 1 / scale
        theta[:, 0, 2] = (2 * cx - 1) * (1 - 1 / scale)
        theta[:, 1, 2] = (2 * cy - 1) * (1 - 1 / scale)
    elif op["type"] == "pan":
        theta = torch.zeros(f, 2, 3, device=z.device)
        theta[:, 0, 0] = theta[:, 1, 1] = 1 / op.get("scale", 1.1)
        theta[:, 0, 2] = 2 * op.get("dx_end", 0.08) * t
        theta[:, 1, 2] = 2 * op.get("dy_end", 0.0) * t
    else:
        raise ValueError(f"unknown op {op['type']!r}")
    grid = F.affine_grid(theta, (f, c, h, w), align_corners=False)
    frames = z.permute(1, 0, 2, 3)
    warped = F.grid_sample(frames, grid, mode="bicubic", padding_mode="reflection", align_corners=False)
    return warped.permute(1, 0, 2, 3).contiguous()


def devices(gpu=None, stage=0):
    """The worker's devices for a --gpu value: those GPUs (one or two); without one, the first GPU if it
    holds the whole generator (freedirector.runtime.up.WORKER_GIB) or the worker is staged or streamed (stage true), else the first
    two."""
    from freedirector.runtime import gpu_select, up
    entries = gpu_select.parse_gpu_spec(gpu)
    if entries is not None and len(entries) > 2:
        raise ValueError(f"--gpu {gpu}: a worker runs on one GPU or two")
    count = None
    if entries is None:
        gpus, _ = gpu_select.inventory()
        count = 1 if stage or (gpus and gpus[0]["memory_gib"] >= up.WORKER_GIB[1]) else 2
    return gpu_select.bind(gpu, count)


def run_queued(worker, path, done):
    """Run the job of queue file `path`: it leaves its record.json, or if it fails error.json (its
    message and traceback, also printed to the log); then the file moves to `done`. The GPU's cached
    blocks are freed after each job: the harness's detector and SAM run on the same GPU. A CUDA error
    (a device-side assert, an illegal address) leaves the GPU's context broken for every later job, so
    the worker then stops, its job already out of the queue."""
    broken = None
    try:
        with open(path) as fh:
            job = json.load(fh)
    except FileNotFoundError:
        return                                # withdrawn after the listing
    job_id = job.get("id") if isinstance(job, dict) else None
    error = os.path.join(job_dir(job_id), "error.json") if isinstance(job_id, str) else None
    if error and os.path.exists(error):
        os.remove(error)                      # an earlier try's
    try:
        rec = worker.run(job)
        print(f"{job_id}: {json.dumps({k: v for k, v in rec.items() if k != 'job'})}", flush=True)
    except Exception as e:
        tb = traceback.format_exc()
        print(f"{job_id}: FAILED\n{tb}", flush=True)
        if error:
            os.makedirs(os.path.dirname(error), exist_ok=True)
            write_json(error, dict(job=job, worker=worker.name, error=f"{type(e).__name__}: {e}", traceback=tb))
        if "CUDA error:" in str(e):
            broken = e
    if os.path.exists(path):
        shutil.move(path, os.path.join(done, os.path.basename(path)))
    if broken is not None:
        raise SystemExit(f"worker {worker.name}: the GPU's context is broken by job {job_id} ({broken}); restart "
                         "the worker")
    torch.cuda.empty_cache()


def serve(name, gpu=None, split=25, poll=1.0, stage=0, stream=False, *, parallel_gpus=None, parallel_ff=False):
    """Run the jobs of runs/queue/<name>/ in file-name order until stopped (SIGTERM, or freedirector down's stop
    file between jobs). Keep large cached allocations intact to limit fragmentation across renders
    unless the operator already supplied an allocator configuration."""
    from freedirector.runtime import gpu_select, servers
    if not torch._C._accelerator_getAllocatorSettings():
        torch._C._accelerator_setAllocatorSettings(f"max_split_size_mb:{UNSPLIT_MB}")
    queue = os.path.join(QUEUE, name)
    state = servers.State("worker", name, queue=queue)
    try:
        devs = devices(gpu, stage or stream)
        gpus, _ = gpu_select.inventory()
        extra = []
        if parallel_gpus is not None or parallel_ff:
            from freedirector.inference import parallel
            extra = parallel.helpers(parallel_gpus, devs, gpus, stage=stage, stream=stream, parallel_ff=parallel_ff)
        assigned = [*devs, *extra]
        state.set(devices=[str(d) for d in assigned], gpus=[gpus[d.index]["id"] for d in assigned],
                  split=split if len(devs) > 1 else None, stage=stage if len(devs) == 1 and stage else None,
                  stream=stream or None)
        worker = Worker(name, devs, split, stage, stream)
        if extra:
            parallel.enable(worker.gen, extra, parallel_ff=parallel_ff)
            state.set(parallel_gpus=[str(d) for d in extra], parallel_ff=parallel_ff)
        done = os.path.join(queue, "done")
        os.makedirs(done, exist_ok=True)
        state.set(state="ready", loaded_gib=worker.peaks())
        print(f"worker {name} ready on {', '.join(map(str, assigned))}", flush=True)
        while not state.stop_requested():
            for fname in sorted(f for f in os.listdir(queue) if f.endswith(".json")):
                job_id = fname[:-len(".json")]
                state.set(state="busy", job=job_id, job_started=time.time())
                run_queued(worker, os.path.join(queue, fname), done)
                state.set(state="ready", job=None, last_job=job_id)
                if state.stop_requested():
                    break
            time.sleep(poll)
        print(f"worker {name} stopped", flush=True)
    finally:
        state.close()


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m freedirector.worker",
                                description="Serve one job queue (runs/queue/<name>/) with VDN-H3 loaded once.")
    p.add_argument("name", help="the queue's name, e.g. A")
    p.add_argument("--gpu", help="one GPU or two, indices or IDs as freedirector doctor lists them (default: the first GPU "
                   "if it holds the generator, else the first two)")
    p.add_argument("--split", type=int, default=ENV.SPLIT.value,
                   help="on two GPUs, the transformer blocks (of 50) on the first (default 25)")
    p.add_argument("--stage", type=int, default=ENV.STAGE.value,
                   help="on one GPU, how many transformer blocks swap with the decoders (default 0)")
    p.add_argument("--stream", action="store_true", default=bool(ENV.STREAM.value),
                   help="stream block weights from pinned host memory on one GPU. FREEDIRECTOR_STREAM_RESIDENT_MIB "
                        "can reserve a prefix of blocks. Leave headroom for decoders and activations.")
    parallel = p.add_argument_group("Experimental single-request parallelism (off by default, unverified on hardware)")
    parallel.add_argument("--parallel-gpus", help="two or more extra GPUs for native VAE windows, e.g. 2,3. "
                          "Requires resident weights without staging or streaming.")
    parallel.add_argument("--parallel-ff", action="store_true",
                          help="also split feed-forward rows across the devices in --parallel-gpus")
    a = p.parse_args(argv)
    serve(a.name, a.gpu, a.split, stage=a.stage, stream=a.stream,
          parallel_gpus=a.parallel_gpus, parallel_ff=a.parallel_ff)


if __name__ == "__main__":
    main()
