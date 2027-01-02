"""Depth-guided subject rotation on generated H3 takes."""

import hashlib
import tempfile
from pathlib import Path

from .. import client
from .. import schema as S
from ..registry import ToolError, tool
from .actions import branch

_UNIT = {"type": "number", "minimum": 0, "maximum": 1}
_MASK = {
    "type": "object",
    "description": "One isolated subject. Prefer detector for a moving subject or file for a checked track.",
    "properties": {
        "detector": {
            "type": "object",
            "properties": {"query": {"type": "string", "minLength": 1}, "track": {"type": "boolean", "enum": [True]}},
            "required": ["query"],
            "additionalProperties": False,
        },
        "file": {"type": "string", "description": "make_mask tracked_pixels .npz or per-frame bool/uint8 .npy"},
        "box": {
            "type": "array",
            "items": _UNIT,
            "minItems": 4,
            "maxItems": 4,
            "description": "Static normalized [left,top,right,bottom]. Rotates all pixels inside.",
        },
    },
    "additionalProperties": False,
}


def _subject(mask, frames, key):
    import numpy as np

    from ..composition import layertools

    if "detector" in mask:
        return layertools._pixels(key, frames, mask["detector"]["query"])
    if "file" in mask:
        path = mask["file"]
        if path.endswith(".npz"):
            from freedirector.vision import regions

            return regions.load_pixels(path)
        return np.load(path, allow_pickle=False)
    left, top, right, bottom = mask["box"]
    n, h, w = frames.shape[:3]
    pixels = np.zeros((n, h, w), bool)
    pixels[:, round(top * h) : round(bottom * h), round(left * w) : round(right * w)] = True
    return pixels


def _sheet(frames, guide, path):
    from PIL import Image

    n, h, w = frames.shape[:3]
    scale = min(1.0, 384 / w, 288 / h)
    size = (round(w * scale), round(h * scale))
    sheet = Image.new("RGB", (3 * size[0], 2 * size[1]))
    for col, i in enumerate((0, n // 2, n - 1)):
        marked = guide.frames[i].copy()
        marked[guide.holes[i] != 0] = (255, 165, 0)
        for row, frame in enumerate((frames[i], marked)):
            sheet.paste(Image.fromarray(frame).resize(size), (col * size[0], row * size[1]))
    sheet.save(path)
    return _publish(path)


def _publish(temp):
    """Publish a complete file under a stable name so job reuse and program replay work."""
    with temp.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    path = temp.parent.parent / f"{digest}{temp.suffix}"
    temp.replace(path)
    return str(path)


@tool(
    "rotate_subject",
    "act",
    """
Turn one isolated object in a generated shot, keeping the camera fixed. Start with mode=preview (default,
0 NFE). Inspect the track, silhouette and amber gaps before mode=branch (experimental, 4 NFE).
A single view cannot establish the appearance of a hidden side. Check identity and nearby surfaces.
""",
    dict(
        mask=_MASK,
        source={**S.JOB, "description": "Original generated H3 take id."},
        yaw={"type": "number", "description": "Degrees. Positive moves nearby surfaces toward screen left."},
        pitch={
            "type": "number",
            "description": "Degrees. Positive tips the subject downward.",
        },
        pivot={
            "type": "array",
            "items": _UNIT,
            "minItems": 2,
            "maxItems": 2,
            "description": "Optional normalized [x,y] anchor.",
        },
        fov={"type": "number", "description": "Approximate field of view in degrees. Default 56."},
        depth={
            "type": "string",
            "description": "Relative inverse depth .npy [N,h,w] or [h,w]. Omit to use "
            "the local model configured in FREEDIRECTOR_DEPTH_ONNX.",
        },
        mode={
            "type": "string",
            "enum": ["preview", "branch"],
        },
        prompt={"type": "string", "minLength": 1, "description": "Rendering only. Defaults to source prompt."},
        **S.queue_params(),
    ),
    required=["source", "mask"],
)
def rotate_subject(
    source,
    mask,
    *,
    yaw=0.0,
    pitch=0.0,
    fov=56.0,
    pivot=None,
    depth=None,
    mode="preview",
    prompt=None,
    dry_run=False,
    **queue,
):
    if not client.ID.fullmatch(source):
        raise ToolError("source must be a generated take id")
    if len(mask) != 1:
        raise ToolError("choose exactly one of mask.detector, mask.file or mask.box")
    if "box" in mask:
        left, top, right, bottom = mask["box"]
        if left >= right or top >= bottom:
            raise ToolError("mask.box needs normalized [left,top,right,bottom] with positive area")
    if "file" in mask and not mask["file"].endswith((".npy", ".npz")):
        raise ToolError("mask.file needs tracked_pixels .npz or a .npy array")
    if "detector" in mask and not mask["detector"]["query"].strip():
        raise ToolError("give a nonempty subject query")
    if depth is not None and not depth.endswith(".npy"):
        raise ToolError("depth must be a .npy file of relative inverse depth")
    if not (0 < fov < 180 and abs(yaw) < 90 and abs(pitch) < 90):
        raise ToolError("need 0 < fov < 180 and absolute angles below 90 degrees")
    if mode != "branch" and (prompt is not None or queue):
        raise ToolError("only a render accepts prompt, id, worker, wait or timeout")
    if prompt is not None and not prompt.strip():
        raise ToolError("prompt must describe the target shot")
    record = client.record(source)
    if record is not None and (client.native_entry(source) is None or record["job"]["kind"] != "generate"):
        raise ToolError("use an original generated H3 take for this experimental edit")
    if yaw == pitch == 0:
        raise ToolError("specify a nonzero yaw or pitch")
    plan = {
        "mode": mode,
        "yaw": yaw,
        "pitch": pitch,
        "fov": fov,
        "pivot": pivot,
        "vdn_nfe": 4 if mode == "branch" else 0,
    }
    if mode == "branch":
        plan["start"] = 4
        plan["keep_audio"] = True
    if dry_run:
        return {
            "source": source,
            "pose": plan,
            "dry_run": True,
            "next_step": "Plan only. Set dry_run=false with mode=preview to inspect the projection.",
        }

    from freedirector.control import pose

    from ..composition import layertools

    frames, key = layertools._frames(source)
    try:
        subject = _subject(mask, frames, key)
        guide = pose.project(frames, depth, yaw=yaw, pitch=pitch, fov=fov, pivot=pivot, subject=subject)
    except ToolError:
        raise
    except (OSError, ValueError) as e:
        raise ToolError(str(e)) from e

    root = Path(client.OUT) / "repose" / source
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        return _result(source, frames, guide, plan, Path(work), prompt, queue)


def _result(source, frames, guide, plan, folder, prompt, queue):
    mode = plan["mode"]
    result = {
        "source": source,
        "pose": plan,
        "coverage": guide.report,
        "sheet": _sheet(frames, guide, folder / "preview.png"),
        "legend": "Original above, geometric projection below. Amber marks unseen areas. "
        "Measure coordinates within one frame.",
    }
    if mode == "preview":
        result["next_step"] = (
            "Check the outline and gaps. If acceptable, repeat with mode=branch and "
            "dry_run=false for a 4 NFE render. Reduce the turn if markings disappear."
        )
    else:
        from freedirector.control import pose

        prompt = prompt or client.prompt_of(source)
        if not prompt or not prompt.strip():
            raise ToolError("give a prompt describing the shot from the new angle")
        path = folder / "guide.npz"
        pose.save_guide(guide, path)
        result.update(
            branch(
                source=source,
                prompt=prompt,
                keep_audio=True,
                start=4,
                start_reason="Preserve visible surfaces and motion while filling disocclusions.",
                extra={"pose_guide": {"file": _publish(path)}},
                **queue,
            )
        )
        if result.get("status") == "cached":
            plan["vdn_nfe"] = 0
    return result
