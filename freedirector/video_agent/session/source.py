# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The first view of an imported video and exact, reusable edit windows on the H3 clock."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from freedirector.video_agent.session import survey


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(video, folder):
    """Give the ordinary path checks a private input. Never overwrite a resumed session's source."""
    folder = Path(folder)
    source = folder / "input" / ("source" + Path(video).suffix.lower())
    source.parent.mkdir(exist_ok=True)
    checksum = digest(video)
    if not source.exists():
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
            copy = Path(tmp) / "video"
            shutil.copyfile(video, copy)
            if digest(copy) != checksum:
                raise ValueError("Source changed while preparing the session")
            os.link(copy, source)
    if source.is_symlink() or digest(source) != checksum:
        raise ValueError("Use a new session for a different video")
    meta = folder / "source.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        if info["sha256"] != checksum:
            raise ValueError("Source differs from the saved session")
        if (folder / "overview.jpg").exists() and "survey" in info:
            return source, info
    info = overview(source, folder / "overview.jpg")
    info["sha256"] = checksum
    meta.write_text(json.dumps(info, indent=2))
    return source, info


def overview(path, output):
    """Decode once. Sample by PTS and keep only a thumbnail grid and a small motion trace."""
    import av
    import numpy as np
    from PIL import Image, ImageDraw

    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        width, height = stream.width, stream.height
        if not stream.duration and not c.duration:
            raise ValueError("A video duration is needed for the overview")
        span = float(stream.duration * stream.time_base) if stream.duration else c.duration / av.time_base
        targets = np.linspace(0, max(0, span - 1/24), 24)
        first = prev = None
        thumbs, delta, times, boxes, layouts = [], [], [], [], []
        for frame in c.decode(stream):
            if frame.pts is None:
                raise ValueError("Missing video presentation timestamp")
            if first is None:
                first = frame.pts
            t = float((frame.pts - first) * stream.time_base)
            small = frame.reformat(32, 18, format="rgb24").to_ndarray().astype("float32")
            layouts.append(small.mean(axis=2))
            diff = np.abs(small - prev).mean(axis=2) if prev is not None else None
            delta.append(float(diff.mean()) if diff is not None else 0.)
            boxes.append(survey.motion_box(diff) if diff is not None and diff.max() > 12 else None)
            prev = small
            times.append(t)
            if len(thumbs) < len(targets) and t >= targets[len(thumbs)] - 1e-6:
                im = frame.to_image()
                im.thumbnail((248, 144))
                thumbs.append((im, t))
        if len(times) < 2:
            raise ValueError("Need at least two video frames")
        audio = bool(c.streams.audio)
    cuts = survey.candidates(times, delta, layouts)
    sheet = Image.new("RGB", (6 * 256, math.ceil(len(thumbs) / 6) * 170), "#111111")
    draw = ImageDraw.Draw(sheet)
    for i, (im, t) in enumerate(thumbs):
        x, y = (i % 6) * 256 + 4, (i // 6) * 170 + 4
        sheet.paste(im, (x, y))
        draw.text((x, y + 145), f"{round(t * 24)}   {t:.3f} s", fill="white")
    sheet.save(output, quality=91)
    table = survey.timeline(times, delta, boxes, cuts)
    return dict(width=width, height=height, audio=audio, frames=table[-1]["end"],
                candidate_cuts=[s["first"] for s in table[1:]], fps=24, survey=table)


def _window(path, info, first, end, cuts):
    from freedirector import film

    native = info["width"], info["height"]
    # A native 4:2:0 frame can be kept intact on the next legal H3 canvas.
    pad = all(v % 2 == 0 for v in native) and any(v % 32 for v in native)
    width, height = (max(32, (math.ceil if pad else round)(v / 32) * 32) for v in native)
    _, manifest = film.plan(str(path), start=first, end=end, first_edit=first, cuts=cuts, fresh=[],
                            width=width, height=height, radius=21, lengths=1, max_tokens=None, cover=True)
    inputs, window = manifest["import_args"], manifest["window"]
    if pad:
        from freedirector.codecs.clip import source_box
        inputs["pad"] = True
        window["geometry"] = dict(canvas=[width, height], source_box=source_box(*native, width, height),
                                  delivery=list(native), units="job pixels [left,top,right,bottom), padding excluded at export")
    return inputs, window


def plan(path, info, first, end, scenes, soundscape, music, context=""):
    """Build source and edited prompts from paired shot descriptions. Timing stays source-relative."""
    from freedirector import film

    if not 0 <= first < end <= info["frames"]:
        raise ValueError(f"Use a range inside [0, {info['frames']})")
    candidates = info.get("survey", [])
    starts = []
    for i, part in enumerate(scenes, 1):
        if "shot" in part:
            if type(part["shot"]) is int and part["shot"] > len(candidates) and "first" in part:
                raise ValueError(f"Only {len(candidates)} candidate shots. If a cut is missing, keep first "
                                 "on each confirmed scene and omit shot. Do not drop the scene.")
            row = survey.get(candidates, part["shot"])
            if row["end"] <= first or row["first"] >= end:
                raise ValueError("Candidate shot is outside the requested interval")
            start = max(first, row["first"])
            if "first" in part and part["first"] != start:
                raise ValueError(f"Scene {i} first={part['first']} conflicts with candidate shot {part['shot']} "
                                 f"(source first={start} in this span)")
            starts.append(start)
        elif "first" in part:
            starts.append(part["first"])
        elif len(scenes) == 1 and any(s["first"] <= first and end <= s["end"] for s in candidates):
            starts.append(first)
        else:
            raise ValueError(f"Give source first or candidate shot for scene {i}. "
                             "Omit both only for one scene within a single candidate shot")
    if not starts or starts[0] != first or starts != sorted(set(starts)) or starts[-1] >= end:
        raise ValueError("Start the first shot at first and list later shots in time order inside the span")
    inputs, win = _window(path, info, first, end, starts[1:])
    shots, changes, timeline = [], {}, []
    for i, part in enumerate(scenes):
        name = f"view{i}"
        start = (starts[i] - win["first"]) / 24 if i else 0.
        shared = " ".join(v.strip() for v in (context, part.get("view", "")) if v.strip())
        clauses = [dict(name=name + "_fixed", text=shared)] if shared else []
        clauses.append(dict(name=name, text=part["before"]))
        shots.append(dict(start_s=start, clauses=clauses))
        row = dict(shot=i+1, first=starts[i]-win["first"],
                   end=(starts[i+1] if i+1 < len(starts) else end)-win["first"])
        if "write" in part:
            if not part.get("after"):
                raise ValueError("Give an after clause for each planned write")
            row["write"] = part["write"]
        timeline.append(row)
        if part.get("after"):
            changes[name] = part["after"]
    prompts = film.paired_prompts(shots, changes, soundscape, music)
    args = dict(inputs, prompt=prompts["source"], input_sha256=info["sha256"])
    return dict(arguments=args, target=prompts["target"], timeline=timeline,
                requested_shots=[i for i, scene in enumerate(scenes, 1) if scene.get("after")],
                offset=win["first"], first=first-win["first"],
                end=end-win["first"], cuts=win["cuts"], tokens=win["tokens"],
                tail_frames=win.get("tail_frames", 0), **({"geometry": win["geometry"]} if "geometry" in win else {}))


def references(paths, folder):
    """Keep supplied references in order. Reopening a session must use the same material."""
    from PIL import Image

    manifest = folder / "references.json"
    hashes = [digest(p) for p in paths]
    if manifest.exists() and hashes != json.loads(manifest.read_text()):
        raise ValueError("Reference images differ from the saved session")
    files = []
    for i, path in enumerate(paths, 1):
        local = folder / "input" / f"ref-{i}.png"
        if not local.exists():
            with Image.open(path) as im:
                im.convert("RGB").save(local)
        files.append(local)
    manifest.write_text(json.dumps(hashes))
    return files


def reference_videos(paths, folder):
    """Keep each supplied clip's survey, frame origin and identity separate from the edit."""
    manifest = folder / "reference-videos.json"
    hashes = [digest(p) for p in paths]
    if manifest.exists() and hashes != json.loads(manifest.read_text()):
        raise ValueError("Reference videos differ from the saved session")
    clips = []
    for i, path in enumerate(paths, 1):
        root = folder / "input" / f"video-{i}"
        root.mkdir(parents=True, exist_ok=True)
        staged, info = stage(path, root)
        if info["sha256"] != hashes[i - 1]:
            raise ValueError("Reference video changed while preparing the session")
        clips.append((staged, info, root / "overview.jpg"))
    manifest.write_text(json.dumps(hashes))
    return clips


def donor(path, info, prompt, first, end):
    """Select a donor interval on its own clock, including the exact job-relative frame range."""
    if first is None or end is None or not 0 <= first < end <= info["frames"]:
        raise ValueError(f"Give first and end in the reference video's [0, {info['frames']}) range")
    args, window = _window(path, info, first, end, [])
    offset = window["first"]
    return (dict(args, input_sha256=info["sha256"], prompt=prompt),
            dict(first=first-offset, end=end-offset, offset=offset, tail_frames=window.get("tail_frames", 0),
                 **({"geometry": window["geometry"]} if "geometry" in window else {})))


def still(image):
    """Make a native-speed import for a reference. Preserve aspect ratio with a small neutral pad."""
    import av
    from PIL import Image, ImageOps

    path = image.with_suffix(".mp4")
    with Image.open(image) as im:
        im.thumbnail((960, 960))
        size = tuple(math.ceil(side / 32) * 32 for side in im.size)
        donor = ImageOps.pad(im, size, color=(128, 128, 128))
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=image.parent) as tmp:
            dest = Path(tmp) / path.name
            with av.open(str(dest), "w") as out:
                stream = out.add_stream("libx264", rate=24)
                stream.width, stream.height = size
                stream.options = {"crf": "0"}
                for _ in range(22):
                    out.mux(stream.encode(av.VideoFrame.from_image(donor)))
                out.mux(stream.encode())
            os.replace(dest, path)
    return path, size
