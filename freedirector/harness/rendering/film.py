# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Film tools keep model and media imports inside calls."""
import contextvars
import json
import os
from pathlib import Path

from freedirector.harness import client, schema as S
from freedirector.harness.registry import ToolError, tool
from freedirector.harness.tools import FPS, _digest, _writable

# Per-invocation staging context for multi-view export_video (never mutates client.OUT or process globals).
_EXPORT_STAGE = contextvars.ContextVar("_freedirector_export_stage", default=None)

FRAME = {"type": "integer", "minimum": 0}
FRAMES = {"type": "array", "items": FRAME}


@tool("plan_span", "observe", """
Rank native-speed import_video windows (17n+5 frames, minimum 22 for H3). Positions are frame numbers at 24 fps from
the first video PTS, end exclusive. Prefer at most two seconds before first_edit, fresh 17-frame chunks at
the listed fresh cuts, then latent group starts at all cuts. Return import arguments, a native PTS and group
manifest and a crop preview at setup, change and end. Use a seekable file with one timestamped packet
per displayed frame. The token budget is for the whole canvas.""", dict(
    path={"type": "string"}, start=FRAME, end=FRAME, first_edit=FRAME, cuts=FRAMES, fresh=FRAMES,
    width={"type": "integer", "minimum": 32}, height={"type": "integer", "minimum": 32},
    radius={**FRAME, "description": "search this many frames either side of start (default 16)"},
    lengths={**FRAME, "description": "search this many chunks either side of the nearest length (default 1)"},
    max_tokens={"type": "integer", "minimum": 1}, top={"type": "integer", "minimum": 1, "maximum": 50}),
    required=["path", "start", "end", "first_edit"])
def plan_span(path, start, end, first_edit, cuts=(), fresh=(), width=960, height=544, radius=16, lengths=1,
              max_tokens=None, top=5, dry_run=False):
    from freedirector import film
    path = os.path.abspath(os.path.expanduser(path))
    opts = dict(start=start, end=end, first_edit=first_edit, cuts=cuts, fresh=fresh, width=width, height=height,
                radius=radius, lengths=lengths, max_tokens=max_tokens)
    if dry_run:
        return dict(path=path, search=opts)
    ranked, manifest = film.plan(path, **opts)
    stem = os.path.join(client.OUT, "plans", _digest(manifest))
    with open(_writable(stem + ".json"), "w") as f:
        json.dump(manifest, f)
    film.preview(manifest, stem + ".png")
    return dict(windows=ranked[:top], import_args=manifest["import_args"], manifest=stem + ".json",
                preview=stem + ".png")


@tool("check_cuts", "verify", """
Compare the job decode to the import reconstruction. Give cuts as zero-based frame numbers of the first
frame after each cut. Count pixels changing by more than threshold (mean absolute RGB, default 20 of 255)
inside and outside the chain's 32 px footprint. Report luma jumps near the cuts and the worst leaks anywhere.
Unlike audit_latents, this includes codec and decoder differences.""", dict(
    edited=S.JOB, cuts={**FRAMES, "minItems": 1},
    radius={**FRAME, "description": "frames on each side (default 4)"},
    threshold={"type": "number", "minimum": 0, "maximum": 255}), required=["edited", "cuts"])
def check_cuts(edited, cuts, radius=4, threshold=20, dry_run=False):
    if dry_run:
        return dict(edited=edited, cuts=cuts, radius=radius, threshold=threshold)
    from freedirector import film
    from freedirector.harness.verification.containment import chain, effective_region
    from freedirector.worker import rendered_tokens
    root, passes = chain(edited)
    tokens = rendered_tokens(effective_region(edited)).numpy()
    recon = os.path.join(client.job_dir(root), "recon.mp4")
    result = film.cut_changes(recon, client.video(edited), tokens, passes[-1]["canvas"], cuts, radius, threshold)
    return dict(original=root, edited=edited, **result)


def _import_record(job, recon=False, dry_run=False):
    """The record of the clip from outside a take descends from, for its grid and its sound; None for a generated take. A
    painted or otherwise edited version of a take, imported on that take's noise (noise_from), is not that clip."""
    seen, current = set(), job
    while current:
        if not client.ID.fullmatch(current) or current in seen:
            raise ToolError(f"invalid or cyclic source {current!r}")
        seen.add(current)
        rec = client.record(current)
        if rec is None:
            if dry_run:
                return None
            raise ToolError(f"no finished record for {current}")
        spec = rec["job"]
        if spec["id"] != current:
            raise ToolError(f"record mismatch for {current}")
        if recon and spec["kind"] != "import":
            raise ToolError("recon requires the import job id")
        parent = (spec.get("noise_from") or spec.get("audio_from")) if spec["kind"] == "import" else spec.get("source")
        if spec["kind"] == "import" and (recon or not parent):
            return rec
        current = parent
    return None


def _source_box(owner):
    """Return the recorded visible rectangle, or None for a fitted or generated take."""
    if owner is None or not owner["job"].get("pad"):
        return None
    from freedirector.codecs.clip import source_box
    box = owner.get("source_box")
    if not box:
        raise ToolError("Padded import lacks a recorded source box. Reimport with a compatible worker.")
    try:
        x, y, r, b = box
        if any(type(v) is not int for v in box) or source_box(r-x, b-y, *owner["canvas"][:2]) != box:
            raise ValueError
    except (TypeError, ValueError):
        raise ToolError("Padded import has an invalid source box. Reimport with a compatible worker.") from None
    return box


def _audio_import(job, source, start_s, recon, dry_run):
    """Bind the soundtrack to its import where present. A generated take has no original audio."""
    rec = _import_record(job, recon, dry_run)
    if rec is None:
        return None, None
    spec = rec["job"]
    current = spec["id"]
    if os.path.realpath(source) != os.path.realpath(spec["path"]):
        raise ToolError(f"source differs from import {current}")
    if abs(start_s - spec.get("start_s", 0.0)) > 1e-9:
        raise ToolError(f"start_s differs from import {current}")
    frames = rec["canvas"][2]
    span = spec.get("span_s")
    if span is not None and abs(span - frames / FPS) > 1e-9:
        raise ToolError(f"import {current} does not use a native-speed span")
    return current, frames


@tool("export_audio", "verify", """
Mux the job's encoded video with source audio by presentation time. Accepts AAC only, on a sample clock.
For import_video and its descendants the source path, start_s and native-speed span must match the import.
Generated takes use caller-selected audio. Checks packet payloads, timestamps, durations and decoded audio
samples before publishing an MP4. Rates and channels are optional checks, never conversions. Internal gaps
must match exactly with preserve, otherwise refused. Optional preroll hides the first N frames via an
MP4 edit list, keeps all packets, advances the audio equally and checks every visible native frame.
Give the original import start_s even with preroll.""", dict(
    job=S.JOB, source={"type": "string"}, start_s={"type": "number", "minimum": 0},
    recon={"type": "boolean", "description": "use recon.mp4 (requires the import job id)"},
    fps={"anyOf": [{"type": "number"}, {"type": "string"}], "description": "frame rate or fraction like 30000/1001"},
    sample_rate={"type": "integer", "minimum": 1}, channels={"type": "integer", "minimum": 1},
    preroll={"type": "integer", "minimum": 0}, gaps={"enum": ["error", "preserve"]}), required=["job", "source", "start_s"])
def export_audio(job, source, start_s, recon=False, fps=None, sample_rate=None, channels=None, gaps="error",
                 preroll=0, dry_run=False):
    from freedirector.film.soundtrack import export
    if not client.ID.fullmatch(job):
        raise ValueError("give a job id")
    video = os.path.join(client.job_dir(job), "recon.mp4" if recon else "video.mp4")
    source = os.path.abspath(os.path.expanduser(source))
    key = [video, source, start_s] + ([preroll] if preroll else [])
    output = os.path.join(client.OUT, "exports", job + "_" + _digest(key) + ".mp4")
    origin, frames = _audio_import(job, source, start_s, recon, dry_run)
    if frames is not None and preroll >= frames:
        raise ToolError("preroll must leave at least one frame")
    if dry_run:
        return dict(video=video, source=source, start_s=start_s, path=output, preroll=preroll)
    staged = _EXPORT_STAGE.get()
    if staged is None:
        target = output
    else:
        stage_dir, pending = staged
        if Path(output).resolve() in (Path(video).resolve(), Path(source).resolve()):
            raise ValueError("choose a separate output")
        target = os.path.join(stage_dir, f"{len(pending)}_{os.path.basename(output)}")
    result = export(video, source, start_s, target, fps=fps, sample_rate=sample_rate, channels=channels, gaps=gaps,
                    import_grid=(frames, FPS) if origin else None, preroll=preroll)
    if staged is not None:
        pending.append((Path(target), Path(output)))
        result["path"] = output
    result["audio_origin"] = dict(mode="import" if origin else "caller", import_job=origin,
                                  source=source, start_s=start_s)
    return result


CLAUSE = {"type": "object", "properties": {"name": {"type": "string"}, "text": {"type": "string"}},
          "required": ["name", "text"], "additionalProperties": False}
SHOT = {"type": "object", "properties": {"start_s": {"type": "number", "minimum": 0},
                                         "clauses": {"type": "array", "items": CLAUSE, "minItems": 1}},
        "required": ["start_s", "clauses"], "additionalProperties": False}
PHRASES = {"type": "array", "items": {"type": "string"}}


@tool("paired_prompts", "observe", """
Build source and target H3 prompts from shots starting at zero in time order. Each clause has a unique
name and its source text. Only the named replacements change. Keep sound and music identical.
Check the target's phrases and the source's source_phrases each occur exactly once (case-insensitive).""", dict(
    shots={"type": "array", "items": SHOT, "minItems": 1},
    replacements={"type": "object", "description": "clause name to new text"},
    overall_soundscape={"type": "string"}, non_diegetic_music={"type": "string"},
    phrases=PHRASES, source_phrases=PHRASES),
    required=["shots", "replacements", "overall_soundscape", "non_diegetic_music"])
def paired_prompts(shots, replacements, overall_soundscape, non_diegetic_music, phrases=(), source_phrases=(),
                   dry_run=False):
    from freedirector import film
    try:
        pair = film.paired_prompts(shots, replacements, overall_soundscape, non_diegetic_music, phrases, source_phrases)
    except ValueError as error:
        raise ToolError(str(error)) from error
    return dict(valid=True, shots=len(shots)) if dry_run else pair


def _vector(n, item):
    return {"type": "array", "minItems": n, "maxItems": n, "items": item}


PROBES = dict(
    first=FRAME, anchors={"type": "array", "items": _vector(2, {"type": "number"}), "minItems": 1},
    reference=_vector(4, {"type": "number"}),
    targets={"type": "array", "items": _vector(4, {"type": "number"}), "minItems": 1},
    crop=_vector(4, FRAME), step={"type": "integer", "minimum": 1},
    min_probes={"type": "integer", "minimum": 1}, threshold={"type": "number", "minimum": 0})


@tool("check_relative_motion", "verify", """
Check whether an edited feature follows a nearby reference, e.g. a label vs its container. Requires OpenCV (layers).
Give one [x,y] anchor in canvas pixels at the start of each consecutive frame pair from first (job frames,
before any preroll). Reference and each target are ellipses [dx,dy,rx,ry] relative to the anchor in pixels.
Optional crop [left,top,right,bottom] in canvas pixels limits the flow search. Probe spacing step defaults
to 4 px. Require min_probes (default 6) common round-trip tracks per ellipse in original, recon and edit.
Returns per-target p90 and peak changes in relative velocity from recon (px/frame), plus pair end frames
with newly opposed motion (both speeds at least threshold, default 1 px/frame). Counts and velocities
list reference then targets. Velocities and opposition list original, recon, edit. This is a decode check.""",
    dict(edited=S.JOB, **PROBES),
    required=["edited", "first", "anchors", "reference", "targets"])
def check_relative_motion(edited, first, anchors, reference, targets, crop=None, step=4, min_probes=6,
                          threshold=1., dry_run=False):
    if dry_run:
        return dict(edited=edited, first=first, pairs=len(anchors))
    from freedirector.film.motion import relative_motion
    root = _import_record(edited)
    if root is None or root["job"]["id"] == edited:
        raise ToolError("expected an edit descended from an import")
    take = root["job"]["id"]
    paths = [client.video(take), os.path.join(client.job_dir(take), "recon.mp4"), client.video(edited)]
    result = relative_motion(paths, root["canvas"], first, anchors, reference, targets, crop=crop, step=step,
                             min_probes=min_probes, threshold=threshold)
    return dict(original=take, edited=edited, **result)
