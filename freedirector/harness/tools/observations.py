# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Generation, video import, inspection and grounding."""
import hashlib
import json
import math
import os
import re
from collections import Counter
from freedirector.harness import client
from freedirector.harness.verification import prefetch
from freedirector.harness import schema as S
from freedirector.harness.registry import ToolError, tool
from freedirector.harness.timing import stage
from freedirector.harness import tools as T


# ---- observe ------------------------------------------------------------------------------------

@tool("generate", "observe", """
Generate a take: VDN-H3 (MiniMax H3, 8 denoising steps) renders video and sound from a prompt and a seed.
Every step's state is kept, so later jobs can branch from it, and the video-to-text attention of the
`record` phrases is stored per step (read_attention reads it; attention masks are built from it). Frames
snap up to 17n+5 (124 = 5.2 s, 141 = 5.9 s at 24 fps; one latent frame is about 0.14 s); width and height
are multiples of 32. Prompts already in runs/prompt_cache need no encoder server. Returns the job's id,
its files (video.mp4, sheet.png, attn_<name>.png, traj.pt) and its timings.""", dict(
    prompt={"type": "string", "description": "the prompt in H3's form: integrated_multimodal_description: ... "
            "overall_soundscape: ... non_diegetic_music: ..."},
    seed={"type": "integer", "description": "noise seed (default 0)"},
    frames={"type": "integer", "minimum": 5, "description": "video frames at 24 fps (default 124)"},
    width={"type": "integer", "minimum": 32, "description": "default 960"},
    height={"type": "integer", "minimum": 32, "description": "default 544"},
    record=S.RECORD, layer_groups=S.LAYER_GROUPS, **S.queue_params()), required=["prompt"])
def generate(prompt, seed=0, frames=124, width=960, height=544, record=None, layer_groups=None, id=None,
             worker=None, wait=True, timeout=1800, dry_run=False):
    if width % 32 or height % 32:
        raise ToolError("width and height must be multiples of 32")
    rec = T._records(record, layer_groups)
    T._check_phrases(prompt, T._phrases(rec))
    job = T._job("generate", id, prompt=prompt, seed=seed, width=width, height=height, frames=frames, record=rec)
    return T._submit(job, worker, wait, timeout, dry_run)


@tool("import_video", "observe", """
Bring a video from outside in as a take to edit. `frames` frames (minimum 6, default 141; snapped up to the 17n+5
H3 canvas grid, minimum 22, e.g. 6-22 -> 22, 23-39 -> 39) at 24 fps are taken over
`span_s` seconds of the clip from `start_s` (by default at the clip's own speed; a longer span plays it faster),
each scaled to cover width x height and centre-cropped (544x960 for a portrait clip), then encoded by the worker's
VAE. Each step's state is the one the sampler would hold there, (1 - sigma) z + sigma eps, so make_mask, repair,
branch and compare take it as a generated take; it has no recorded attention and no sound. The noise eps is the
seed's by default; `noise_from` takes another take's (the true noise, when the clip is a take's own video); `noise`
"invert" finds the states by running the sampler backwards from the clip's latent under `prompt` (8 x invert_iters
model calls, the noise the state at sigma 1), for a clip with no generation noise of its own.
Use an H3-style caption for the clip and change only the words affected by the edit. video.mp4
contains the sampled frames. recon.mp4 is the VAE reconstruction. recon_psnr_db reports its
peak signal-to-noise ratio in decibels. Holding the latent outside the edit can still change decoded
pixels. To retain motion while changing a subject, consider a sequence of repair passes.
Returns the take's id, files and record.""", dict(
    path={"type": "string", "description": "the video file (any format the av package reads), readable by the "
          "worker"},
    prompt={"type": "string", "description": "a caption of the clip in H3's form: integrated_multimodal_description: "
            "... overall_soundscape: ... non_diegetic_music: ..."},
    start_s={"type": "number", "minimum": 0, "description": "where in the clip the take starts, in seconds (default 0)"},
    span_s={"type": "number", "minimum": 0.05, "description": "seconds of the clip the frames cover (default "
            "frames / 24, the clip's own speed)"},
    frames={"type": "integer", "minimum": 6, "description": "requested video frames at 24 fps (minimum 6, "
            "default 141 = 5.9 s). Snapped up to the 17n+5 H3 canvas grid (minimum 22; 6-22 -> 22, 23-39 -> 39). "
            "A native 17n+5 import can repeat the final frame for less than one chunk. export_video excludes "
            "these working frames."},
    width={"type": "integer", "minimum": 32, "description": "default 960"},
    height={"type": "integer", "minimum": 32, "description": "default 544"},
    pad={"type": "boolean", "description": "Preserve the complete even-sized source inside a larger canvas "
         "by extending edge pixels. export_video removes this padding. Default false for a custom crop."},
    seed={"type": "integer", "description": "noise seed of the states (default 0)"},
    noise_from={**S.JOB, "description": "a finished take of the same canvas whose noise the states take instead of "
                "the seed's (e.g. the take whose own video this clip is: its true generation noise)"},
    audio_from={**S.JOB, "description": "a finished take whose original clip supplies timeline, crop and soundtrack "
                "when importing a painted or removed draft without noise_from"},
    noise={"type": "string", "enum": ["seed", "invert"], "description": "seed (default: the seed's or noise_from's "
           "noise), or invert: the states found backwards from the clip's latent by the model"},
    input_sha256={"type": "string", "pattern": "^[a-f0-9]{64}$",
                  "description": "Verify the master bytes and include this digest in import identity."},
    invert_iters={"type": "integer", "minimum": 1, "maximum": 6, "description": "invert: fixed-point model calls per "
                  "step (default 2)"},
    **S.queue_params()), required=["path", "prompt"])
def import_video(path, prompt, start_s=0.0, span_s=None, frames=141, width=960, height=544, seed=0, noise_from=None,
                 audio_from=None, noise="seed", invert_iters=None, id=None, worker=None, wait=True, timeout=1800,
                 dry_run=False, input_sha256=None, pad=False):
    if frames is None:
        frames = 141
    if type(frames) is not int or frames < 6:
        raise ToolError("import_video requires at least 6 frames (snaps up to the 22-frame minimum 17n+5 H3 canvas)")
    if width % 32 or height % 32:
        raise ToolError("width and height must be multiples of 32")
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        raise ToolError(f"no video at {path}")
    if pad:
        import av
        from freedirector.codecs.clip import source_box
        with av.open(path) as movie:
            if not movie.streams.video:
                raise ToolError("Padding requires a video stream")
            stream = movie.streams.video[0]
            source_box(stream.width, stream.height, width, height)
    if input_sha256 is not None:
        with open(path, "rb") as master:
            if hashlib.file_digest(master, "sha256").hexdigest() != input_sha256:
                raise ToolError(f"input SHA-256 mismatch for {path}")
    if noise_from and client.steps_of(noise_from) is None:
        T._video_file(noise_from)
        if not dry_run:
            raise ToolError(f"noise_from {noise_from} is {client.status(noise_from)}; give a finished take")
    if audio_from and client.record(audio_from) is None:
        T._video_file(audio_from)
        if not dry_run:
            raise ToolError(f"audio_from {audio_from} is {client.status(audio_from)}; give a finished take")
    if invert_iters and noise != "invert":
        raise ToolError("invert_iters applies to noise invert")
    job = T._job("import", id, path=path, prompt=prompt, start_s=start_s, span_s=span_s, frames=frames, width=width,
               height=height, seed=seed, noise_from=noise_from, audio_from=audio_from,
               noise=None if noise == "seed" else noise,
               invert_iters=invert_iters, input_sha256=input_sha256, pad=pad)
    return T._submit(job, worker, wait, timeout, dry_run)


def _recorded(rec):
    """(map name, phrase, layers) of each phrase a job recorded."""
    out = []
    for r in rec["job"].get("record", []):
        r = {"phrase": r} if isinstance(r, str) else r
        out.append((r.get("name", r["phrase"]), r["phrase"], r.get("layers")))
    return out


def _attention_stats(heat, area):
    """Per latent frame: the peak cell, the centroid of the area's attention, the area's share of the
    frame and the share of the frame's attention inside it (concentration); heat [F, h, w] in 0..1."""
    import torch
    f, gh, gw = heat.shape
    inside = heat * area
    mass = inside.flatten(1).sum(1).clamp_min(1e-8)
    xs, ys = (torch.arange(gw) + 0.5) / gw, (torch.arange(gh) + 0.5) / gh
    cx, cy = (inside.sum(1) * xs).sum(1) / mass, (inside.sum(2) * ys).sum(1) / mass
    peak = heat.flatten(1).argmax(1)
    conc = mass / heat.flatten(1).sum(1).clamp_min(1e-8)
    share = area.float().flatten(1).mean(1)
    return [{"peak": [round(float((p % gw + 0.5) / gw), 3), round(float((p // gw + 0.5) / gh), 3)],
             "centroid": [round(float(x), 3), round(float(y), 3)], "area": round(float(a), 4),
             "concentration": round(float(c), 3)} for p, x, y, a, c in zip(peak, cx, cy, share, conc)]


def _median(values):
    values = sorted(values)
    n = len(values)
    return None if not n else (values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2)


@tool("read_attention", "observe", """
Read where the video reads a recorded phrase: per latent frame, the peak cell, the centroid of the area
above `frac` of the frame's peak (the same area an {"attention": ...} mask with this frac selects), the
area's share of the frame and the share of the frame's attention inside it (concentration: near the area
share means diffuse). Positions are x, y in 0..1 of the frame. Also for every recorded denoising step
(`steps` picks only the steps the per-frame numbers average), so you see how early the layout is decided;
with `inside` (a mask), the share of each step's attention inside that region.
Small or crowded subjects read diffusely: check the area before using an attention mask.
`video`: also render the heat-map video over the take.""", dict(
    job=S.JOB,
    name={"type": "string", "description": "the recorded map's name (default: the one matching phrase and "
          "layers, or the job's only map)"},
    phrase={"type": "string", "description": "a recorded phrase (instead of name)"},
    layers={"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
            "description": "with phrase: the recorded layer range, e.g. [40, 49] (default: all layers)"},
    steps={**S.STEPS, "description": "steps averaged for the frame statistics (default all recorded)"},
    frac={"type": "number", "minimum": 0, "maximum": 1, "description": "area threshold (default 0.5)"},
    inside={**S.MASK, "description": "a region: each step's share of attention inside it: " + S.MASK["description"]},
    video={"type": "boolean", "description": "also write a heat-map video (default false)"}), required=["job"])
def read_attention(job, name=None, phrase=None, layers=None, steps=None, frac=0.5, inside=None, video=False,
                   dry_run=False):
    rec = T._finished(job)
    maps = _recorded(rec)
    if name is None:
        hits = [m for m in maps if phrase is None or (m[1].lower() == phrase.lower() and m[2] == layers)]
        if len(hits) != 1:
            raise ToolError(f"{job} recorded {[m[0] for m in maps] or 'no maps'}; give name, or phrase and layers")
        name = hits[0][0]
    elif name not in [m[0] for m in maps]:
        raise ToolError(f"{job} has no map {name!r}; recorded: {[m[0] for m in maps]}")
    notes = []
    inside = T._resolve(inside, job, dry_run, notes) if inside else None
    out_video = os.path.join(client.OUT, "attention", f"{job}_{T._slug(name)}_{T._digest(steps, 6)}.mp4")
    if dry_run:
        return T._with_notes({"dry_run": True, "job": job, "name": name, "steps": steps, "frac": frac, "inside": inside,
                            "render": out_video if video else None}, notes)
    import torch
    from freedirector.inference import edits
    traj = T._LazyTraj(job)
    if name not in traj["maps"]:
        raise ToolError(f"{job} kept no map {name!r} (a latent_edit keeps none; read its source)")
    m, have = traj["maps"][name].float(), traj["map_steps"][name]
    if not torch.isfinite(m).all():
        raise ToolError(f"{job} map {name!r} contains non-finite values")
    pick = [i for i, s in enumerate(have) if s in steps] if steps else list(range(len(have)))
    if not pick:
        raise ToolError(f"steps {steps} not recorded for {name}; recorded: {have}")
    norm = lambda h: h / h.flatten(1).amax(1).clamp_min(1e-8)[:, None, None]
    heat = norm(m[pick].mean(0))
    area = edits.threshold_mask(heat, frac=frac, dilate=0, temporal=0)
    frames = _attention_stats(heat, area)
    for fr, t in zip(frames, T._latent_times(len(frames), T._canvas(job)[2]), strict=True):
        fr["t"] = t
    try:
        region = T._evaluate(inside, job) if inside else None
    except ToolError:
        raise
    except ValueError as e:
        raise ToolError(str(e)) from None
    per_step = []
    for i, s in enumerate(have):
        h = norm(m[i])
        st = _attention_stats(h, edits.threshold_mask(h, frac=frac, dilate=0, temporal=0))
        row = {"step": s, "area": round(sum(x["area"] for x in st) / len(st), 4),
               "concentration": round(sum(x["concentration"] for x in st) / len(st), 3),
               "centroid_x": round(_median([x["centroid"][0] for x in st]), 3)}
        if region is not None:
            total = h.flatten(1).sum(1).sum()
            if not (torch.isfinite(total) and total > 0):
                raise ToolError(f"{job} map {name!r} step {s} has no finite positive attention mass for inside share")
            share = float((h * region).flatten(1).sum(1).sum() / total)
            if not math.isfinite(share):
                raise ToolError(f"{job} map {name!r} step {s} produced a non-finite inside share")
            row["inside"] = round(share, 4)
        per_step.append(row)
    cx = [fr["centroid"][0] for fr in frames]
    res = {"job": job, "name": name, "steps": [have[i] for i in pick], "frac": frac,
           "summary": {"area_mean": round(sum(fr["area"] for fr in frames) / len(frames), 4),
                       "concentration_mean": round(sum(fr["concentration"] for fr in frames) / len(frames), 3),
                       "centroid_x_first": cx[0], "centroid_x_median": round(_median(cx), 3), "centroid_x_last": cx[-1]},
           "per_step": per_step, "frames": frames}
    if region is not None:
        res["inside_share_of_frame"] = round(float(region.float().mean()), 4)
    if video:
        from freedirector.codecs import views
        spec = f"{name}@{','.join(str(have[i]) for i in pick)}" if steps else name
        res["video"] = out_video
        views.attention_video(client.job_dir(job), T._writable(out_video), [spec])
    return T._with_notes(res, notes)


@tool("preview_steps", "observe", """
See what the model predicts at each denoising step: the predicted clean video x0 of each listed step.
Method "vae" queues a decode_steps job with a full-quality MP4 per step. Method "preview" uses
FreeVideo's preview decoder on a GPU in this process and combines all steps into one video.
Set pca to add a FlashLib PCA view of the same latents. Inspect early steps (1–2) for layout and
later steps (4–5) for detail.""", dict(
    job=S.JOB, steps=S.STEPS,
    method={"type": "string", "enum": ["vae", "preview"], "description": "default vae"},
    pca={"type": "boolean", "description": "preview: add a PCA row (default false)"},
    **S.queue_params()), required=["job"])
def preview_steps(job, steps=None, method="vae", pca=False, id=None, worker=None, wait=True, timeout=1800,
                  dry_run=False):
    have = client.steps_of(job)
    if have is None and not dry_run:
        raise ToolError(f"job {job} is {client.status(job)}; it has no stored steps")
    steps = steps or have or list(range(8))
    if have is not None and any(s not in have for s in steps):
        raise ToolError(f"{job} kept the states of steps {have}")
    if method == "vae":
        res = T._submit(T._job("decode_steps", id, source=job, steps=steps), worker, wait, timeout, dry_run)
        if "dir" in res and wait and not dry_run:
            res["videos"] = {s: os.path.join(res["dir"], f"step{s}.mp4") for s in steps}
        return res
    out = os.path.join(client.OUT, "steps", f"{job}_{'-'.join(map(str, steps))}{'_pca' if pca else ''}.mp4")
    if dry_run:
        return {"dry_run": True, "job": job, "steps": steps, "render": out}
    from freedirector.codecs import views
    views.steps_video(T._writable(out), [f"{job}={job}:{','.join(map(str, steps))}"], pca)
    return {"job": job, "steps": steps, "video": out}


@tool("analyze_latent", "observe", """
FlashLib readouts of a finished take's latent: a shared-PCA colour view of every step's predicted clean
video (dynamics_pca.png: objects are separate colour blobs from the first steps), k-means labels of the
final latent with each cluster's id drawn on it (labels<k>.png; use the ids in {"kmeans": {"clusters":
[...]}} masks), and, with a subject mask, the subject's mean motion per step from kNN matching between
consecutive latent frames (latent px per frame; negative dx = leftward) and its connected regions per
frame (more than one = a duplicate). Queues two short jobs (analyze, maskview) on the worker.""", dict(
    job=S.JOB,
    subject={**S.MASK, "description": "the subject: its motion per step and its regions per frame: "
             + S.MASK["description"]},
    k={"type": "integer", "minimum": 2, "maximum": 32, "description": "k-means clusters (default 6)"},
    min_size={"type": "integer", "minimum": 1, "description": "smallest region counted, in cells (default 4)"},
    **{k: v for k, v in S.queue_params().items() if k != "id"}), required=["job"])
def analyze_latent(job, subject=None, k=6, min_size=None, worker=None, wait=True, timeout=1800, dry_run=False):
    notes = []
    subject = T._resolve(subject, job, dry_run, notes) if subject else None
    analyze = T._job("analyze", None, source=job, subject=subject, min_size=min_size if subject else None)
    view = T._job("maskview", None, source=job, masks={"subject": subject} if subject else {}, k=k)
    res = {"analyze": T._submit(analyze, worker, wait, timeout, dry_run),
           "kmeans": T._submit(view, worker, wait, timeout, dry_run)}
    if wait and not dry_run:
        res["pca_view"] = os.path.join(client.job_dir(analyze["id"]), "dynamics_pca.png")
        res["labels"] = os.path.join(client.job_dir(view["id"]), f"labels{k}.png")
    return T._with_notes(res, notes)


_PERCEPTION = {}
GPU = prefetch.DeviceLock()  # Shared by server calls, chain steps and speculative parent checks.


def _perception():
    import torch
    gpu = T._device()
    if gpu is None:
        raise ToolError(f"detect and detector masks run Grounding DINO + {S.SAM} on a GPU, and this process sees "
                        "none (freedirector up sets one aside; FREEDIRECTOR_HARNESS_GPU chooses another)")
    if "p" not in _PERCEPTION:
        from freedirector.vision.measure import Perception
        # MIOpen otherwise picks convolution algorithms per run: box scores moved in the 5th decimal
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        _PERCEPTION["p"] = Perception(str(gpu[0]))
    return _PERCEPTION["p"]


def load_models():
    """Load the detector and the segmenter onto the harness's GPU now, not on the first call that needs them."""
    with GPU:
        perception = T._perception()
        if perception.sam3:
            perception.sam3.load()


def _detection(frame, boxes, scores):
    """The same ordered, rounded boxes for film measurements and standalone reports."""
    import numpy as np
    order = np.argsort(-np.asarray(scores))
    b, s = np.asarray(boxes)[order], np.asarray(scores)[order]
    return {"t": round(frame / T.FPS, 2), "count": int(len(b)),
            "x": round(float(b[0][0] + b[0][2]) / 2, 3) if len(b) else None,
            "boxes": [[round(float(v), 3) for v in box] + [round(float(sc), 2)] for box, sc in zip(b, s)]}


def frame_detections(video, queries, threshold, *, stop=None):
    """Measure each frame for film review, decoding once without writing discarded contact sheets."""
    from PIL import Image
    from freedirector.codecs import viz
    samples = {q: [] for q in queries}
    if stop is not None and stop.is_set():
        return samples
    per = None
    for i, rgb in enumerate(viz.read_video(T._existing_video(video, False))):
        if stop is not None and stop.is_set():
            break
        if not GPU.acquire(blocking=stop is None):
            break
        try:
            if per is None:
                per = T._perception()
            if stop is not None and stop.is_set():
                break
            found = per.boxes_many(Image.fromarray(rgb), samples, threshold=threshold)
        finally:
            GPU.release()
        for q in samples:
            samples[q].append(_detection(i, *found[q]))
    return samples


@tool("detect", "observe", """
Count and place an object in a video with Grounding DINO: boxes for a text query on every `every`-th frame,
with per sample the count, the best box's horizontal centre x (0 = left edge, 1 = right edge) and the
boxes [x0, y0, x1, y1, score] in 0..1; and the median count, the count histogram, x first / median /
last over the take, the best box's score averaged over the samples that show one (`score`) and the share of
samples that show one (`shown`): how surely a pass shows a new subject (a restyle keeps the pass with the
highest score and stops at one that loses it). Detection miscounts stacked or overlapping objects: for counts
that decide an edit, ask a second check (ask, or another view). With `time`, only those seconds are sampled
(one shot of a multi-shot take: find_shots), and a window no sampled frame falls in gives the frame at its middle.
Runs on a GPU in this process. Saves six of the sampled frames
with their boxes as one image (`frames`) and the full result as JSON (`report`). For multiple candidates,
compare numbered crops with that sample's boxes. Confidence ranks can switch instances. `count_video` also renders
the boxes-and-counts video.""", dict(
    video=S.VIDEO, query={"type": "string", "description": "what to detect, e.g. \"croissant\""},
    every={"type": "integer", "minimum": 1, "description": "sample every n-th frame on the 24 fps clock (default 4)"},
    threshold={"type": "number", "minimum": 0, "maximum": 1, "description": "box score threshold (default 0.3)"},
    time={**T.TIME, "description": "[t0, t1] seconds: sample only these (default the whole take)"},
    count_video={"type": "boolean", "description": "also write the counts video (default false)"}),
      required=["video", "query"])
def detect(video, query, every=4, threshold=0.3, time=None, count_video=False, dry_run=False):
    path = T._existing_video(video, dry_run)
    stem = (f"{T._slug(video if os.sep not in video else path)}_{T._slug(query)}_"
            f"{T._digest([path, query, every, threshold, time])}")
    out_video = os.path.join(client.OUT, "detect", stem + ".mp4")
    if dry_run:
        return {"dry_run": True, "video": path, "query": query, "every": every, "threshold": threshold,
                "time": time, "render": out_video if count_video else None}
    from PIL import Image
    from freedirector.harness.verification import sheets
    with stage("sample_frames"):
        frames, picked = sheets.detection_frames(path, every, time, T.FPS, count_video)
    if not picked:
        raise ToolError(f"no frame of {path} falls in time {time}")
    per = T._perception()
    samples = []
    with stage("detect_boxes"):
        for i in picked:
            b, s = per.boxes(Image.fromarray(frames[i]), query, threshold=threshold)
            samples.append(_detection(i, b, s))
    counts = [x["count"] for x in samples]
    xs = [x["x"] for x in samples if x["x"] is not None]
    scores = [x["boxes"][0][4] for x in samples if x["boxes"]]
    res = {"video": path, "query": query, "every": every, "threshold": threshold, **({"time": time} if time else {}),
           "summary": {"median_count": _median(counts), "count_hist": {str(c): n for c, n in sorted(Counter(counts).items())},
                       "x_first": xs[0] if xs else None, "x_median": round(_median(xs), 3) if xs else None,
                       "x_last": xs[-1] if xs else None, "samples": len(samples),
                       "score": round(sum(scores) / len(scores), 3) if scores else None,
                       "shown": round(len(scores) / len(samples), 3)},
           "samples": samples}
    res["frames"] = os.path.join(client.OUT, "detect", stem + "_frames.png")
    res.update(sheets.detections(frames, picked, samples, res["frames"]))
    report = T._writable(os.path.join(client.OUT, "detect", stem + ".json"))
    with client.atomic_output(report) as tmp, open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    res["report"] = report
    if count_video:
        from freedirector.codecs import views
        views.count_video(per, T._writable(out_video), query, [(frames, T._slug(video))], every, threshold)
        res["count_video"] = out_video
    return res


@tool("pose", "observe", """
A person's body joints in a video, frame by frame: the person followed by the segmenter's tracker (SAM 3.1) from
`point` (the instance holding it at its time; without one the detector's surest), and on every `every`-th frame
RTMW-x's 17 COCO body points in the box round the outline, each [x, y, score, confident] (x and y in 0..1 of the
frame; the score raw, confident from `conf`). The motion check reads 13 of them the same way (the nose, shoulders,
elbows, wrists, hips, knees and ankles), the take's against a run's: to see where a run's moves left the take's, ask
both at the same times. A frame where the tracker lost the person has no box and no joints (`followed`: the share of
samples with them). With `time`, only those seconds: one shot, since the tracker loses a person at a cut. The tracker
runs on a GPU in this process, RTMW-x on the CPU (rtmlib on onnxruntime: pip install freedirector[pose]; the model's
end2end.onnx in models/rtmw-x-384).""", dict(
    video=S.VIDEO, query={"type": "string", "description": "the person as the detector finds them (default \"person\")"},
    point={**S.POINT, "description": "[x, y, t] on the person meant (ground's points)"},
    every={"type": "integer", "minimum": 1, "description": "every n-th frame (default 4)"},
    time={**T.TIME, "description": "[t0, t1] seconds: only these (default the whole take)"}), required=["video"])
def pose(video, query="person", point=None, every=4, time=None, dry_run=False):
    path = T._existing_video(video, dry_run)
    given = {"video": path, "query": query, "every": every, **({"point": point} if point else {}),
             **({"time": time} if time else {})}
    if dry_run:
        return {"dry_run": True, **given}
    import numpy as np
    from freedirector.vision import pose as model, regions
    from freedirector.codecs import viz
    if not model.available():
        raise ToolError(f"pose: RTMW-x is not here (pip install freedirector[pose], and its end2end.onnx at {model.MODEL})")
    frames = viz.read_video(path)
    lo, hi = regions.frame_span(time, len(frames))
    if hi <= lo:
        raise ToolError(f"no frame of {path} falls in time {time}")
    if point:
        px = regions.track_masks(T._perception(), frames[lo:hi], query, regions.options(near=list(point)),
                                 at=min(hi - lo - 1, max(0, round(point[2] * T.FPS) - lo)))
    else:
        px = regions.track_masks(T._perception(), frames[lo:hi], query, regions.options())
    h, w = frames.shape[1:3]
    samples = []
    for i in range(0, hi - lo, every):
        ys, xs = np.nonzero(px[i])
        sample = {"t": round((lo + i) / T.FPS, 3), "box": None, "joints": None}
        if len(xs):
            box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            k, s = model.joints(frames[lo + i], box)
            sample["box"] = [round(box[0] / w, 3), round(box[1] / h, 3), round(box[2] / w, 3), round(box[3] / h, 3)]
            sample["joints"] = {name: [round(float(k[j][0]) / w, 3), round(float(k[j][1]) / h, 3),
                                       round(float(s[j]), 2), bool(s[j] >= model.CONF)]
                                for j, name in enumerate(model.BODY)}
        samples.append(sample)
    seen = [x for x in samples if x["joints"]]
    sure = [np.mean([x["joints"][model.BODY[j]][3] for j in model.JOINTS]) for x in seen]
    return {**given, "conf": model.CONF, "samples": samples,
            "summary": {"samples": len(samples), "followed": round(len(seen) / len(samples), 3),
                        "confident": round(float(np.mean(sure)), 3) if sure else None}}


@tool("find_shots", "observe", """
The shots of a multi-shot take, to edit some frames of some shots. H3 prompts list shots as "[Shot k] At mm:ss.sss,
the camera cuts to ..." and the model cuts near those times: each cut is the frame within a second of its planned
time that differs most from the one before it, measured against how much the frames around it differ (mean colours
over 32 px cells). Returns per shot its start and end in seconds (the `time` a branch, repair or detect
takes to change only that shot), its frames, `cut_salience` (how many times more its first frame differs than the
frames around it: a clean cut is far above 1), `other_cuts` (frames inside the shot that stand out as a cut does,
salience 3 or more and 20 levels: a cut the prompt's plan missed, or a flash; look at the frames there and split the
shot at a real one) and its text in the prompt; and a sheet of each shot's first, middle and last frames. A take
whose prompt lists no shot times is one shot. The texts follow the plan's order: where two planned cuts fall on one
frame (the take cut a second early or late), `warnings` says so, and the texts from there on may sit one shot off:
match each text to its view on the sheet.""", dict(
    job={**S.JOB, "description": "the take (its prompt lists the shots)"}), required=["job"])
def find_shots(job, dry_run=False):
    path = T._existing_video(job, dry_run)
    sheet = os.path.join(client.OUT, "shots", f"{T._slug(job)}_{T._digest(path, 6)}.png")
    if dry_run:
        return {"dry_run": True, "video": path, "sheet": sheet}
    import numpy as np
    from PIL import Image
    from freedirector.codecs import shots, viz
    frames = viz.read_video(path)
    found = shots.shots(frames, client.prompt_of(job))
    size = (320, round(320 * frames.shape[1] / frames.shape[2]))
    rows = [np.concatenate([viz.panel(frames[i], f"shot {s['shot']}: {i / T.FPS:.2f} s", size)
                            for i in (s["frames"][0], (s["frames"][0] + s["frames"][1]) // 2, s["frames"][1])], 1)
            for s in found]
    Image.fromarray(np.concatenate(rows, 0)).save(T._writable(sheet))
    out = {"job": job, "shots": found, "sheet": sheet}
    planned = len(shots.planned(client.prompt_of(job)))
    warn = [f"planned shots {s['planned_shots']} fell on one cut at {s['start']} s ({len(found)} shots found for "
            f"{planned} planned): the texts from shot {s['shot']} on may sit one shot off; match each text to its view "
            "on the sheet (an other_cut nearby can be the cut the plan put there)" for s in found if "planned_shots" in s]
    return {**out, "warnings": warn} if warn else out


def _visible_frames(video):
    """Recorded visible frame count on the job clock for an import (or same-length descendant) with a padded tail."""
    if not isinstance(video, str) or not client.ID.fullmatch(video):
        return None
    rec = client.record(video)
    if not rec or not rec.get("canvas"):
        return None
    from freedirector.harness.rendering.film import _import_record
    owner = _import_record(video, dry_run=True)
    if not owner or not owner.get("canvas"):
        return None
    source = owner if owner["canvas"][2] == rec["canvas"][2] else (rec if rec["job"].get("kind") == "import" else None)
    if not source:
        return None
    total = source["canvas"][2]
    tail = source.get("tail_frames")
    if tail is None and os.path.isfile(source["job"]["path"]):
        from freedirector.codecs.clip import import_tail
        try:
            tail = import_tail(source["job"], total)
        except (ValueError, OSError):
            tail = 0
    return total - tail if isinstance(tail, int) and 0 < tail < total else None


def _clip_shots(shots, visible):
    """Pair each default working shot [a, b] with its visible observation window inside [0, visible)."""
    import math
    end_s = math.ceil(visible / T.FPS * 1000) / 1000
    paired = []
    for a, b in shots:
        lo, hi = round(a * T.FPS), round(b * T.FPS)
        if lo >= visible:
            continue
        paired.append(([a, b], [a, end_s] if hi > visible else [a, b]))
    return paired


@tool("ground", "observe", """
Find an object named in words in a take, shot by shot, and check the find before anything is edited: the words' head
boxed by Grounding DINO, each box drawn alone and Qwen3-VL asked whether it is the object the words name (the surest
box it calls so is taken). Then the find is checked: another box it also calls so is reported (the words are
ambiguous), and the object, followed through the shot by its box, is asked about again at two other times (a box that
became another object along the way is caught). Words naming several ("the running couple", "the bystanders") take
every box called one of them. Returns per shot whether it is there, each object's point [x, y, t] (what an edit's `at`
takes), box, Qwen3-VL's yes and its confirmations, `verified`, the points of every shot, and warnings for what stays
uncertain. Runs the detector here and asks the encoder server's Qwen3-VL.
With judge "agent" the caller picks and checks the object itself by looking, Qwen3-VL asked nothing: for several
similar objects, a small or occluded object along its track, a part of a person (a garment, a headband) against the
person. Each shot then gives the detector's boxes at its middle, a quarter and three quarters in as candidates (point
and box each), numbered from the left on a sheet image per frame, on from the sheet before, to look at; given pick
(the chosen candidates' points in one shot), each is followed through its shot and drawn there and at two other times
(its confirmations' images): the points are an edit's `at` once those frames show the object, and `verified` stays
false until the caller has looked.""", dict(
    video=S.VIDEO,
    words={"type": "string", "description": "the object as a person names it (\"the hooded runner in front of the "
           "parked car\")"},
    query={"type": "string", "description": "the detector's words for it (default the words' head: \"hooded runner\")"},
    shots={"type": "array", "items": T.TIME, "minItems": 1,
           "description": "the shots [t0, t1] to look in (default every shot of the take, as find_shots finds them)"},
    group={"type": "boolean", "description": "the words name several: every box called one of them (default from the "
           "words)"},
    judge={"type": "string", "enum": ["qwen3-vl", "agent"], "description": "who picks the object and checks its "
           "track: qwen3-vl (default) or agent (the caller, by looking at the sheets and the track's frames)"},
    pick={"type": "array", "items": S.POINT, "minItems": 1, "description": "with judge agent: the points [x, y, t] of "
          "the candidates chosen in one shot (several for words naming several), each followed through it"}),
      required=["video", "words"])
def ground(video, words, query=None, shots=None, group=None, judge="qwen3-vl", pick=None, dry_run=False):
    from freedirector.harness.targeting import grounding
    from freedirector.harness.verification import verify
    path = T._existing_video(video, dry_run)
    try:
        head = query or grounding.query_of(words)[0]
    except ValueError as e:
        raise ToolError(str(e)) from None
    if pick and judge != "agent":
        raise ToolError("pick is the caller's own choice of candidates: give judge \"agent\" with it")
    if not dry_run and T._device() is None:
        raise ToolError("ground runs the detector on the harness's GPU, which this process lacks")
    paired = None
    if not dry_run and not shots:
        full = [[s["start"], s["end"]] for s in T.find_shots(video)["shots"]]
        visible = _visible_frames(video)
        if visible is not None:
            clipped = _clip_shots(full, visible)
            if clipped:
                paired = clipped
                shots = [obs for _, obs in paired]
            else:
                shots = full
        else:
            shots = full
    if pick and shots is not None:
        # Candidate timestamps are rounded to milliseconds. Compare frame indices at a cut.
        indices = [round(p[2] * verify.FPS) for p in pick]
        window = next(([a, b] for a, b in shots if round(a * verify.FPS) <= min(indices)
                       and max(indices) < round(b * verify.FPS)), None)
        if window is None:
            raise ToolError(f"pick's points are not all in one of the shots {shots}: give one shot's candidates' points")
    if dry_run:
        return {"dry_run": True, "video": path, "words": words, "query": head, "shots": shots}
    from freedirector import prompts
    from freedirector.runtime import servers
    from freedirector.codecs import viz
    if judge != "agent" and not servers.encoders():
        raise ToolError("ground asks the encoder server's Qwen3-VL, and none runs (freedirector up)")
    stem = os.path.join(client.OUT, "ground", T._digest([path, words, query, shots, group], 10))
    png = lambda frame, box: verify.drawn(frame, box, f"{stem}_{T._pixels(frame)}_{T._digest(box, 6)}.png")
    def sheet(frame, boxes, first=1):
        return grounding.numbered(frame, boxes, f"{stem}_n{T._pixels(frame)}_{T._digest([boxes, first], 6)}.png", first)
    per, frames = T._perception(), viz.read_video(path)
    if pick:
        try:
            found = {"words": words, "query": head, "context": None,
                     "group": grounding.query_of(words)[1] if group is None else group,
                     "shots": [grounding.picked(per, frames, head, pick, window, png)]}
        except ValueError as e:
            raise ToolError(str(e)) from None
    elif judge == "agent":
        found = grounding.offered(per, frames, words, shots, sheet, query, group)
    else:
        name = lambda w: prompts.ask([], grounding.NAME.format(w), max_new_tokens=8)["text"]
        ask = lambda paths, q: prompts.ask(paths, q, max_new_tokens=12)["text"]
        describe = lambda w: prompts.ask([], grounding.DESCRIBE.format(prompt=client.prompt_of(video), words=w),
                                         max_new_tokens=24)["text"]
        worn = lambda w: prompts.judge([], grounding.WORN.format(w))["p_yes"]
        found = grounding.ground(per, lambda paths, q: prompts.judge(paths, q)["p_yes"], frames, words, shots, png,
                                 query, group, name, ask, sheet, describe, worn)
    if paired:
        by_obs = {tuple(obs): full_w for full_w, obs in paired}
        for s in found["shots"]:
            full_w = by_obs.get(tuple(s["shot"]))
            if full_w is not None and full_w != s["shot"]:
                s["observed_shot"] = list(s["shot"])
                s["shot"] = list(full_w)
    found["points"] = [m["point"] for s in found["shots"] if s["found"] for m in s["members"]]
    found["verified"] = bool(found["points"]) and all(s["verified"] for s in found["shots"] if s["found"])
    warn = grounding.warnings(found)
    return {"video": video, **found, **({"warnings": warn} if warn else {})}


@tool("reword_edit", "observe", """
Rewrite a take's prompt for an edit described in words. The encoder's Qwen3-VL proposes old and
new phrase pairs. Each old phrase must occur verbatim in the prompt. Apply replacements across
occurrences, including repeated counts. Returns the rewritten prompt, accepted pairs and reasons
for refusals. With about, compare clauses mentioning the subject or its belongings before and
after rewriting to catch any missed details. For removal, cut drops whole sentences about the
subject. For replacement, anew rewrites the description for the new object.""", dict(
    video=S.VIDEO, change={"type": "string", "description": "the edit in words"},
    prompt={"type": "string", "description": "the prompt to change (default the take's)"},
    about={"type": "array", "items": {"type": "string"}, "description": "the edited subject as a person names it, "
           "then what it wears or carries ([\"the chef in the white apron\", \"ladle\"]): the prompt's sentences "
           "that name them (a thing by its noun) come back as clauses"},
    fewer={"type": "object", "description": "the edit takes one object out: {\"image\": its frame with its green box "
           "(ground's member image), \"kind\": the detector's word}; Qwen3-VL names the prompt's phrase for it from the "
           "image and the count in that phrase goes one down everywhere; Qwen3-VL's pairs only take words out (one "
           "that says it is absent, as \"no orange traffic cone\", or is longer than its old phrase is refused: a "
           "negation keeps its words for the model), and a phrase with no count still in the new prompt has its "
           "sentences cut (warned of instead when its shot would say nothing else)",
           "properties": {"image": {"type": "string"}, "kind": {"type": "string"}}, "required": ["image", "kind"]},
    more={"type": "object", "description": "the edit adds one more of an object (a duplicate): as fewer, the count "
          "in the prompt's phrase for it one up everywhere (a count of one is left to Qwen3-VL's pairs)",
          "properties": {"image": {"type": "string"}, "kind": {"type": "string"}}, "required": ["image", "kind"]},
    renamed={"type": "object", "description": "the edit turns an object into another: {\"old\": the old object's "
             "words, \"new\": the new one's}; each word for the old object (its noun) the pairs leave is said as the "
             "new one's words, unless those hold the noun",
             "properties": {"old": {"type": "string"}, "new": {"type": "string"}}, "required": ["old", "new"]},
    anew={"type": "object", "description": "the edit puts a new object in an old one's place: {\"old\": the old one's words, "
          "\"new\": the new one's with its recognisable parts (fuller_words), \"short\": its plain words}; the picture is "
          "written anew for it, so that no word of the old one's shape, material or parts is left, and pairs are asked for "
          "only when the answer does not hold (it drops other things, or still names the old one). \"same\" true: it is the "
          "old object with a new surface",
          "properties": {"old": {"type": "string"}, "new": {"type": "string"}, "short": {"type": "string"},
                         "same": {"type": "boolean"}},
          "required": ["old", "new", "short"]},
    cut={"type": "string", "description": "with fewer, the object as a person names it: every sentence Qwen3-VL says "
         "mentions it or is about it is cut whole, and pairs are asked for only when a shot would then say nothing. For "
         "a place drawn anew: a sentence about the object, reworded, still describes a picture of something"}),
      required=["video", "change"])
def reword_edit(video, change, prompt=None, about=None, fewer=None, more=None, renamed=None, dry_run=False, cut=None,
                anew=None):
    from freedirector.harness.targeting import grounding, rewording
    if dry_run:
        return {"dry_run": True, "video": video, "change": change}
    from freedirector import prompts
    from freedirector.runtime import servers
    if not servers.encoders():
        raise ToolError("reword_edit asks the encoder server's Qwen3-VL, and none runs (freedirector up)")
    if cut and not fewer:
        raise ToolError("cut reads the object off its boxed image: give fewer with it")
    base = prompt or client.prompt_of(video)

    def read_beside(applied):
        """The clauses about names, as the prompt says them and as the pairs reword them (about)."""
        if not about:
            return {}
        own = grounding.described(prompts.ask([], grounding.DESCRIBE.format(
            prompt=base, words=grounding.spatial(about[0])[0]), max_new_tokens=24)["text"])
        names = list(dict.fromkeys(grounding.named(about[0]) + (grounding.named(own, whole=True) if own else [])
                                   + [w for a in about[1:] for w in grounding.named(a)[-1:]]))   # a thing: its noun
        return {"clauses": rewording.clauses(base, names, applied), "names": names}

    if cut:
        said = rewording.pictured(base)
        p = [float(r["p_yes"]) for r in prompts.judge_questions(
            [([fewer["image"]], q.format(prompt=base, words=cut, sentence=s))
             for q in (rewording.ABOUT, rewording.MENTIONED) for _, s in said])]
        new, cuts, whole = rewording.cut_about(base, {s for (_, s), a, b in zip(said, p, p[len(said):])
                                                      if max(a, b) >= rewording.ABOUT_P})
        if not whole:
            return {"video": video, "change": change, "prompt": new, "pairs": cuts, "refused": [], **read_beside(cuts)}
    if anew:
        new, pairs = rewording.said_anew(base, anew["old"], anew["new"], anew["short"],
                                         lambda q: prompts.ask([], q, max_new_tokens=400)["text"], anew.get("same", False))
        if pairs:
            return {"video": video, "change": change, "prompt": new, "pairs": pairs, "refused": [], "anew": True,
                    **read_beside(pairs)}
    proposed, gone = [], None
    for counted, recount in ((fewer, rewording.fewer), (more, rewording.more)):
        if not counted:
            continue
        phrase = rewording.quoted(prompts.ask([counted["image"]], rewording.PHRASE.format(
            prompt=base, kind=counted["kind"]), max_new_tokens=40)["text"], base)
        changed = recount(phrase) if phrase else None
        if changed and counted is fewer and rewording.from_two(phrase):      # one left: its singular, in its words
            said = prompts.ask([], rewording.ONE.format(phrase=phrase), max_new_tokens=60)["text"]
            changed = rewording.one_of(phrase, said) or changed
        proposed += [[phrase, changed]] if changed else []
        gone = phrase if counted is fewer and not changed else gone
    ask = rewording.ASK + rewording.OUT * bool(fewer)
    answer = rewording.pairs(prompts.ask([], ask.format(prompt=base, change=change), max_new_tokens=400)["text"])
    answer = rewording.echoed(answer, base)
    answer, dropped = rewording.taking_out(answer) if fewer else (answer, [])
    new, applied, refused = rewording.apply(base, proposed + answer)
    refused = dropped + refused
    warn = [] if applied else [f"Qwen3-VL names no phrase of the prompt that {change!r} changes: give the prompt "
                               "(reword) if it says what is gone or changed"]
    if renamed:
        new, names = rewording.renamed(new, grounding.query_of(renamed["old"])[0].split()[-1],
                                       grounding.query_of(renamed["new"])[0])
        applied += names
        warn += [f"the prompt still named the old object: said as {renamed['new']!r} there "
                 f"({'; '.join(o for o, _ in names)})"] if names else []
    if gone and gone in new:
        new, cuts = rewording.cut_naming(new, gone)
        applied += cuts
        warn.append(f"the prompt still named what is taken out: {gone!r}, so its sentences are cut (a pair of your "
                    "own keeps what else they said)" if cuts else
                    f"the prompt still names what is taken out: {gone!r} (a pair of your own cuts it)")
    return {"video": video, "change": change, "prompt": new, "pairs": applied, "refused": refused,
            **read_beside(applied),
            **({"warnings": warn} if warn else {})}


@tool("hole_phrases", "observe", """
The phrases a removal's place is redrawn under, from the object's image (ground's member image, its green box) and
the prompt it is redrawn under (the scene without it, its words taken out): `behind`, the prompt's phrases for the
ground and the scenery round it, pulled into its place; `things`, its phrases for people, animals and objects, none
of them what the object rests on or what goes on behind it, pushed out of it. Each list contains at most
four phrases from the prompt. The returned `place` is
one phrase of its own: what the place shows once it is empty (what the object rests on, plain and empty, and what goes
on behind it), for a sentence added to the prompt and remove_by_layers' `place`; null when no surface was read.
`places` is the same said in up to two ways, the first of them `place`: what it rests on in the caption's own words
where they are true of the image, then as read off the image. Asks the encoder server's Qwen3-VL.""", dict(
    image={"type": "string", "description": "the object's frame with its green box (ground's member image)"},
    kind={"type": "string", "description": "the object in the detector's words"},
    prompt={"type": "string", "description": "the prompt its place is redrawn under (the scene without it)"},
    caption={"type": "string", "description": "the source's own description, the object in it (default: prompt)"}),
      required=["image", "kind", "prompt"])
def hole_phrases(image, kind, prompt, caption=None, dry_run=False):
    from freedirector.harness.targeting import rewording
    if dry_run:
        return {"dry_run": True, "image": image, "kind": kind}
    from freedirector import prompts
    from freedirector.runtime import servers
    if not servers.encoders():
        raise ToolError("hole_phrases asks the encoder server's Qwen3-VL, and none runs (freedirector up)")
    said = {"behind": prompts.ask([image], rewording.BEHIND.format(prompt=prompt, kind=kind),
                                  max_new_tokens=80)["text"],
            "things": prompts.ask([], rewording.THINGS.format(prompt=prompt), max_new_tokens=120)["text"]}
    named = rewording.phrases(said["behind"], prompt)
    checked = prompts.judge_questions([([image], rewording.BEHIND_ONE.format(kind=kind, phrase=b)) for b in named])
    said["behind_p"] = [round(float(r["p_yes"]), 3) for r in checked]
    behind = [b for b, p in zip(named, said["behind_p"]) if p >= 0.5]
    things = [t for t in rewording.phrases(said["things"], prompt) if not any(b in t or t in b for b in behind)
              and t.split()[-1].lower() not in rewording.RECORDING]
    said["things_p"] = [round(float(r["p_yes"]), 3) for r in prompts.judge_questions(
        [([image], rewording.UNDER_ONE.format(kind=kind, phrase=t)) for t in things])] if things else []
    things = [t for t, p in zip(things, said["things_p"]) if p < 0.5]
    said["rests"], said["goes_on"] = (prompts.ask([image], q.format(kind=kind), max_new_tokens=40)["text"]
                                      for q in (rewording.RESTS, rewording.GOES_ON))
    own = said["rests_said"] = prompts.ask([], rewording.RESTS_SAID.format(prompt=caption or prompt, kind=kind),
                                           max_new_tokens=24)["text"].strip().strip('".')
    if own.lower() != "none" and own.lower() in (caption or prompt).lower():
        said["rests_said_p"] = round(float(prompts.judge([image], rewording.UNDER_ONE.format(kind=kind, phrase=own))["p_yes"]), 3)
    listed = [x for x in re.split(r"\s*,\s*|\s+and\s+", said["goes_on"].strip().strip('".')) if x and
              x.lower() not in ("nothing", "none")][:3]
    said["goes_on_p"] = [round(float(r["p_yes"]), 3) for r in prompts.judge_questions(
        [([image], rewording.GOES_ON_ONE.format(kind=kind, phrase=x)) for x in listed])] if listed else []
    round_it = [x for x, p in zip(listed, said["goes_on_p"]) if p >= 0.5]
    places = [rewording.empty_place(rests, round_it, kind.replace(".", " ").split()[-1:])
              for rests in [own] * (said.get("rests_said_p", 0) >= 0.5) + [said["rests"]]]
    places = list(dict.fromkeys(filter(None, places)))
    return {"behind": behind, "things": rewording.not_of(things, " ".join(places)), "place": places[0] if places else None,
            "places": places, "answers": said}


@tool("scene", "observe", """
The kinds of things a take's prompt names that a detector can box ("person", "car", "airplane", ...), each a word or
two, at most eight: what an edit of an object named in words protects by default when they touch it. Asks the encoder
server's Qwen3-VL.""", dict(video=S.VIDEO), required=["video"])
def scene(video, dry_run=False):
    from freedirector.harness.targeting import protecting
    if dry_run:
        return {"dry_run": True, "video": video}
    from freedirector import prompts
    from freedirector.runtime import servers
    if not servers.encoders():
        raise ToolError("scene asks the encoder server's Qwen3-VL, and none runs (freedirector up)")
    answer = prompts.ask([], protecting.SCENE.format(prompt=client.prompt_of(video)), max_new_tokens=60)["text"]
    return {"video": video, "words": protecting.scene_words(answer), "answer": answer}


@tool("colour", "observe", """
Ask the encoder server's Qwen3-VL for the dominant colour of a described object such as a glazed
teal mug. Convert its RGB values from 0..255 to fractions for the initial paint in a replacement.""",
      dict(words={"type": "string", "description": "the thing, as the replacement names it"}),
      required=["words"])
def colour(words, dry_run=False):
    from freedirector.harness.targeting import colours, rewording
    if dry_run:
        return {"dry_run": True, "words": words}
    from freedirector import prompts
    from freedirector.runtime import servers
    if not servers.encoders():
        raise ToolError("colour asks the encoder server's Qwen3-VL, and none runs (freedirector up)")
    answer = prompts.ask([], colours.COLOUR.format(rewording.bare(words)), max_new_tokens=16)["text"]
    found = colours.rgb(answer)
    if found is None:
        raise ToolError(f"Qwen3-VL gives no colour for {words!r} ({answer!r}): give rgb")
    return {"words": words, "rgb": found, "answer": answer}


@tool("fuller_words", "observe", """
A new object named in words, said again with the two or three visible parts that make it easy to recognise ("a red alarm
clock with a round face, white numerals and a shiny plastic casing"): the phrase a replacement's prompt says and pulls in,
where the old object's place has another shape than the new one's. Asks the encoder server's Qwen3-VL, no picture. Returns the `phrase`, the words
themselves where the answer does not begin with them.""", dict(
    words={"type": "string", "minLength": 1, "description": "the new object, as the replacement names it"}), required=["words"])
def fuller_words(words, dry_run=False):
    from freedirector.harness.targeting import rewording
    if dry_run:
        return {"dry_run": True, "words": words}
    from freedirector import prompts
    from freedirector.runtime import servers
    if not servers.encoders():
        raise ToolError("fuller_words asks the encoder server's Qwen3-VL, and none runs (freedirector up)")
    answer = prompts.ask([], rewording.FULLER.format(rewording.bare(words)), max_new_tokens=48)["text"]
    return {"words": words, "phrase": rewording.fuller(words, answer), "answer": answer}


@tool("locate", "observe", """
Find a place named in words in a frame of a take ("the right side of the road") and how far a subject must move
sideways to stand in it, checked before anything is edited: Qwen3-VL boxes the place; the subject goes to its near
edge (a side of a road is boxed wide, past the curb), the least move that puts the subject's box inside it; then the
subject's box drawn where it would stand is asked about (is it on the place?). Returns the place's box, dx (what a
move takes), the moved box, Qwen3-VL's yes and `verified`. Asks the encoder server's Qwen3-VL.""", dict(
    video=S.VIDEO, words={"type": "string", "description": "the place (\"the right side of the road\")"},
    box={"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 4, "maxItems": 4,
         "description": "the subject's box [x0, y0, x1, y1] at t (ground's member box)"},
    t={"type": "number", "minimum": 0, "description": "the second of the frame looked at"}),
      required=["video", "words", "box", "t"])
def locate(video, words, box, t, dry_run=False):
    from freedirector.harness.targeting import locating
    from freedirector.harness.verification import verify
    path = T._existing_video(video, dry_run)
    if dry_run:
        return {"dry_run": True, "video": path, "words": words, "box": box, "t": t}
    import numpy as np
    from PIL import Image
    from freedirector import prompts
    from freedirector.runtime import servers
    if not servers.encoders():
        raise ToolError("locate asks the encoder server's Qwen3-VL, and none runs (freedirector up)")
    png = _frame_png(path, t)
    with Image.open(png) as im:
        frame = np.array(im.convert("RGB"))
    stem = os.path.join(client.OUT, "locate", T._digest([path, words, box, t], 10))
    return {"video": video, "words": words, **locating.locate(
        lambda paths, q: prompts.ask(paths, q, max_new_tokens=60)["text"],
        lambda paths, q: prompts.judge(paths, q)["p_yes"], png,
        lambda b: verify.drawn(frame, b, f"{stem}_{T._digest(b, 6)}.png"), box, words)}


def _frame_png(video, t, dry_run=False):
    from freedirector.harness.verification import sheets
    return sheets.frame_files(video, [t], T.FPS, dry_run)[0]


_FRAME_CROP = {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
               "minItems": 4, "maxItems": 4,
               "description": "[x0, y0, x1, y1] fractions of each frame (default the whole frame)"}


@tool("frames", "observe", """
Inspect up to 12 frames by times (seconds) or indices (24 fps grid). A reference appears above at the same times.
For a small translation use tracked_pixels from a measured reference mask to compare local feature shifts.
Use crop [x0,y0,x1,y1] in fractions of each frame for detail. Scale is 0.05 to 2 inclusive (maximum 2);
for finer detail use a tighter fractional crop, not a larger scale. A grid wraps long sheets in
time order, labels actual decoded indices and keeps each reference above its edit.""", dict(
    video=S.VIDEO, ref={**S.VIDEO, "description": "the reference row above (default none): the take, to compare"},
    times={"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 1, "maxItems": 12,
           "description": "seconds into the video (default six spread over it); a time past its end is its last frame"},
    indices={"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1, "maxItems": 12,
             "description": "Zero-based frames on the 24 fps clock. Omit times."},
    crop=_FRAME_CROP,
    tracked_pixels={"type": "string", "minLength": 1,
                    "description": "make_mask tracked_pixels .npz on ref. Report matched [dx,dy] in canvas "
                                   "pixels and spread for the subject and nearby features. Use aligned 24 fps jobs."},
    scale={"type": "number", "minimum": 0.05, "maximum": 2,
           "description": "tile scale before fitting (default 1 with a crop, else 0.5), 0.05 to 2 inclusive (maximum 2). "
                          "For finer detail use a tighter fractional crop, not a larger scale."},
    layout={"enum": ["strip", "compact", "grid"], "description": "compact grid in the video agent by default, "
            "grid for extra detail, strip for one row per video (raw tool default)"}), required=["video"])
def frames(video, ref=None, times=None, crop=None, scale=None, dry_run=False, layout="strip", indices=None,
           tracked_pixels=None):
    from freedirector.harness.verification import sheets

    if indices is not None:
        if times is not None:
            raise ToolError("Choose times in seconds or indices in 24 fps frames")
        times = [i/T.FPS for i in indices]
    if tracked_pixels and not ref:
        raise ToolError("Give ref for tracked_pixels. Measure the track on this reference.")
    paths = [T._existing_video(v, dry_run) for v in ([ref] if ref else []) + [video]]
    key = [paths, times, crop, scale] + ([layout] if layout != "strip" else [])
    sheet = os.path.join(client.OUT, "frames", f"{T._slug(video)}_{T._digest(key, 8)}.png")
    if dry_run:
        return {"dry_run": True, "videos": paths, "sheet": sheet}
    return sheets.render(paths, times, crop, scale, layout, T.FPS, T._writable(sheet), tracked_pixels)


@tool("ask", "observe", """
Ask Qwen3-VL (H3's own text encoder, served by the encoder server) about frames of a video. Use mode
"yes_no" for a binary question (probability of Yes in one forward pass). Default "text" generates a
separate answer for each frame (and extracts a number for counts). Generation can be very slow on a
CPU-offloaded encoder. With together, all frames go into one question in time order for motion checks.
With against, compare each matched pair of frames. The reference video comes first, then the edited
video. Ask about both the intended change and whether the original appearance remains.
Use crop to focus on a small part in both views. Check wider framing separately for unintended changes.
Needs the encoder server (freedirector up starts it); answers are cached per frame and
question. The VLM and the detector can disagree on stacked or small objects; treat agreement as the
check.""", dict(
    video=S.VIDEO, question={"type": "string", "description": "the question, asked of each frame (of all frames "
                             "at once with together), e.g. \"How many croissants are on the plate?\""},
    against={"type": "string", "description": "a video (path or job id) whose frame at each time is shown before "
             "the video's, for a question comparing the two (not with together)"},
    times={"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 1,
           "description": "seconds into the video (default [1, 3, 5])"},
    mode={"type": "string", "enum": ["text", "yes_no"], "description": "use yes_no for a binary check, text for a description (default)"},
    together={"type": "boolean", "description": "one question over all frames (default false: one per frame)"},
    crop=_FRAME_CROP,
    max_new_tokens={"type": "integer", "minimum": 1, "maximum": 1024,
                    "description": "tokens per text answer (default 160). Use a short limit for counts and labels"},
    timeout={"type": "number", "description": "seconds per independent answer (default 600), summed per batch"}),
      required=["video", "question"])
def ask(video, question, times=None, mode="text", together=False, against=None, max_new_tokens=160, timeout=600,
        dry_run=False, crop=None):
    if against and together:
        raise ToolError("ask: against does not go with together. Omit together to compare each pair. "
                        "The first image is against, the second is video.")
    path = T._existing_video(video, dry_run)
    times = times or [1.0, 3.0, 5.0]
    from freedirector.harness.verification import sheets
    other = T._existing_video(against, dry_run) if against else None
    with stage("extract_frames"):
        pngs = sheets.frame_files(path, times, T.FPS, dry_run, crop)
        befores = sheets.frame_files(other, times, T.FPS, dry_run, crop) if other else None
    evidence = {"crop": crop} if crop else {}
    if befores:
        evidence.update(against=befores, image_order=["against", "video"])
    if dry_run:
        return {"dry_run": True, "video": path, "question": question, "mode": mode, "frames": pngs, **evidence}
    from freedirector import prompts
    from freedirector.runtime import servers
    encoders = servers.encoders()
    if not encoders:
        raise ToolError("ask needs the encoder server, and none runs (freedirector status shows what runs; freedirector up starts it)")
    if together:
        groups = [(times, pngs)]
    else:
        groups = [([t], [b, p] if befores else [p]) for t, p, b in zip(times, pngs, befores or pngs)]
    # Mixed-version pools and the default single-answer server take text answers one by one. Judgements keep their own keys and
    # are answered one by one whatever waits, so they are asked together.
    capacity = min(s.get("answer_batch_size", 1) if isinstance(s, dict) else 1 for s in encoders)
    size = 1 if together else max(1, capacity) if mode == "text" else len(groups)
    answers, batches = [], []
    try:
        for start in range(0, len(groups), size):
            block = groups[start:start+size]
            ts, ps = block[0]
            if mode == "yes_no":
                rows = prompts.judge_many([paths for _, paths in block], question, timeout=timeout*len(block))
                for (ts, _), row in zip(block, rows, strict=True):
                    answers.append({"t": ts if together else ts[0], "p_yes": round(row["p_yes"], 3)})
                continue
            if len(block) == 1:
                texts = [prompts.ask(ps, question, max_new_tokens, timeout=timeout)["text"]]
            else:
                # A busy or memory-constrained encoder may service the block row by row.
                result = prompts.ask_batch([paths for _, paths in block], question, max_new_tokens,
                                           timeout=timeout * len(block))
                texts = result["texts"]
                batches.append(dict(first=start, rows=len(block), batch_size=result["batch_size"],
                                    **({"fallback": result["fallback"]} if "fallback" in result else {})))
            for (ts, _), text in zip(block, texts, strict=True):
                text = text.strip()
                number = re.search(r"\d+", text)
                answers.append({"t": ts if together else ts[0], "answer": text,
                                "number": int(number.group()) if number else None})
    except TimeoutError as e:
        raise ToolError(f"{e}: is the encoder server busy or stuck? (freedirector status; its log is in "
                        "$FREEDIRECTOR_HOME/logs)") from None
    return {"video": path, "question": question, "mode": mode, "answers": answers, "frames": pngs,
            **({"answer_batches": batches} if batches else {}),
            **evidence}


@tool("check_edit", "observe", """
How a finished edit of one object looks beside its original, whichever tool made it: Qwen3-VL is asked yes/no questions,
each alone, of the two pictures cut round the object. A removal: is it or a part
of it still there, has something new come there, is the place empty, blurred, clean. A replacement, a recolour or a
restyle: is the new look there, is a part of the old one left, does it look natural, is anything else changed. `p` has
each question's worst moment. `met` is false where something is wrong: look at `pictures` (original, edited) before you
act on it. `score` ranks takes of the same edit, so make a second take by another route and keep the better; it says
nothing across edits. A small flaw passes. For a new object with an outline of its own, `path` tells whether it goes
where the old one went. Asks the encoder server's Qwen3-VL.""", dict(
    source={**S.JOB, "description": "the original take or imported clip"},
    edited={**S.VIDEO, "description": "the edited take: a job id or an mp4 of the same frames"},
    change={"type": "string", "enum": ["remove", "replace", "recolor", "restyle"]},
    words={"type": "string", "minLength": 1, "description": "the object as a person says it (\"white speaker\")"},
    phrase={"type": "string", "minLength": 1, "description": "what it became: the new object, the colour or the look, as "
            "asked for (\"red alarm clock\"); not for a removal"},
    query={"type": "string", "description": "the object in the detector's words (default words)"},
    at={"type": "array", "items": S.POINT, "minItems": 1, "description": "points [x, y, t] on the one meant"},
    new_query={"type": "string", "description": "the new object in the detector's words: its path is read beside the old "
               "one's (a replacement drawn with its own outline)"},
    beside={"type": "boolean", "description": "the place beside a new object was drawn too: ask for anything else new "
            "there (default false)"},
    shots={"type": "array", "items": S.SECONDS, "minItems": 1, "description": "[t0, t1] seconds of each shot it is in"},
    interval={"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2,
              "description": "[first, end) visible job frames to measure (default the source's visible span)"}),
      required=["source", "edited", "change", "words"])
def check_edit(source, edited, change, words, phrase=None, query=None, at=None, new_query=None, beside=False, shots=None,
               dry_run=False, *, interval=None):
    from freedirector.harness.composition import chains, layertools as L
    from freedirector.harness.verification import verify
    if (phrase is None) != (change == "remove"):
        raise ToolError("check_edit: give phrase, what the object became, for every change but a removal")
    if dry_run:
        return {"dry_run": True, "source": source, "edited": edited, "change": change}
    from freedirector.codecs import viz
    video, path = T._existing_video(edited, False), None
    with GPU:
        frames, key = L._frames(source)
        where = L._pixels(key, frames, query or words, shots=shots, at=at)
        if not where.any():
            raise ToolError(f"check_edit: the detector finds no {query or words!r} in {source}")
        if new_query:
            new_mask = L._whole(L._key(video, video), viz.read_video(video), new_query, True, shots)
            if interval is None:
                path = verify.check_path(where, new_mask)
            else:
                try:
                    t_sl = L._visible_view(source, frames.shape[:3])[0]
                    t0 = 0 if t_sl.start is None else int(t_sl.start)
                    t1 = len(frames) if t_sl.stop is None else int(t_sl.stop)
                    lo, hi, ok = chains._scoped_interval(t0, t1, interval)
                    if ok:
                        path = verify.check_path(where[lo:hi], new_mask[lo:hi])
                except ToolError:
                    path = None
    out = chains.looked(source, video, [where], change, words, phrase, beside,
                        **({"interval": interval} if interval is not None else {}))
    if path:
        out = {**out, "path": path, "met": False if path["met"] is False else out["met"]}
    return {"source": source, "edited": edited, **out}
