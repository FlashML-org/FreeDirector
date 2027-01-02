"""One lighting request compiles to one ordinary, audio-preserving branch."""

from .. import client
from .. import schema as S
from ..registry import ToolError, tool
from .actions import _check_source_step, branch

_MODES = {
    "scene": {"source_prompt", "protect"},
    "local": {"mask", "region_bias"},
    "fixed": {"center", "radius", "strength"},
    "follow": {"floor", "radius", "strength"},
    "fade": {"donor", "time", "protect"},
}
_UNIT = {"type": "number", "minimum": 0, "maximum": 1}


@tool(
    "relight",
    "act",
    """
Change the light on a generated take or its native branch. Keep its saved trajectory.
Supply the complete target prompt, keeping action and camera unchanged.
scene uses FlowEdit for a new environment (14 NFE). local lights only the mask or the union of region_bias
regions (7 NFE). fixed and follow guide a warm floor spotlight in a locked shot (2 NFE). follow estimates
the horizontal position of one moving foreground. fade reuses a finished lighting branch from this source
to bring its light up over time (2 more NFE). Costs assume the default VDN-H3 schedule. Keeps source audio.
""",
    dict(
        source={**S.JOB, "description": "Generated take or native branch with saved denoising states."},
        mode={"type": "string", "enum": list(_MODES)},
        prompt={
            "type": "string",
            "minLength": 1,
            "description": "Target shot description. For fade omit to reuse donor prompt.",
        },
        source_prompt={"type": "string", "minLength": 1, "description": "scene only. Defaults to the take's prompt."},
        start={
            **S.STEP,
            "minimum": 1,
            "description": "Earlier allows more change. Default 1 for scene/local, 6 otherwise. "
            "State edits start no earlier than the current branch by default.",
        },
        mask=S.MASK,
        protect={**S.MASK, "description": "Scene or fade. Hold these cells on the source trajectory."},
        region_bias={
            "type": "array",
            "minItems": 1,
            "items": S.REGION_BIAS,
            "description": "local only. Give the emitter and spill their own phrases and regions.",
        },
        center={
            **S.PAIR,
            "items": _UNIT,
            "description": "fixed floor center [x,y] in screen fractions, default [0.5,0.8].",
        },
        floor={**_UNIT, "description": "follow floor y in screen fractions, default 0.8."},
        radius={
            **S.PAIR,
            "items": {"type": "number", "minimum": 0.01, "maximum": 1},
            "description": "Spotlight radii [horizontal,vertical] in screen fractions, default [0.22,0.11].",
        },
        strength={"type": "number", "minimum": 0.05, "maximum": 3, "description": "Spotlight guide gain. Default 2.5."},
        donor=S.JOB,
        time={**S.PAIR, "description": "fade [begin,end] in seconds, holding the new light afterwards."},
        **S.queue_params(),
    ),
    required=["source", "mode"],
)
def relight(
    source,
    mode,
    prompt=None,
    start=None,
    source_prompt=None,
    mask=None,
    protect=None,
    region_bias=None,
    center=None,
    floor=None,
    radius=None,
    strength=None,
    donor=None,
    time=None,
    id=None,
    worker=None,
    wait=True,
    timeout=1800,
    dry_run=False,
):
    options = {
        "source_prompt": source_prompt,
        "mask": mask,
        "protect": protect,
        "region_bias": region_bias,
        "center": center,
        "floor": floor,
        "radius": radius,
        "strength": strength,
        "donor": donor,
        "time": time,
    }
    unused = [k for k, v in options.items() if v is not None and k not in _MODES[mode]]
    if unused:
        raise ToolError(f"relight {mode} does not use {', '.join(unused)}")
    if not client.ID.fullmatch(source):
        raise ToolError("source must be a take id")
    entry = client.native_entry(source, planned=dry_run)
    if entry is None:
        raise ToolError(
            "relight requires a generated take or native branch with its saved trajectory. "
            "Use the original job ID. Imported and reimported videos are unsupported."
        )
    # Scene FlowEdit reads the final video. Other modes start from a saved state.
    if start is None:
        start = 1 if mode == "scene" else max(entry, 1 if mode == "local" else 6)
    extra = {}
    window = None
    if mode == "scene":
        mask = {"box": [0, 0, 1, 1]}
        seed = client.seed_of(source)
        extra["flowedit"] = {"seed": 1 if seed is None else seed}
        if source_prompt:
            extra["flowedit"]["source_prompt"] = source_prompt
    elif mode == "local":
        if mask is None:
            if not region_bias:
                raise ToolError("local needs a mask or region_bias for the light and its spill")
            mask = {"union": [r["region"] for r in region_bias], "feather": 1}
    elif mode == "fade":
        if not donor or not client.ID.fullmatch(donor) or not time or not 0 <= time[0] < time[1]:
            raise ToolError("fade needs a donor and increasing [begin,end] seconds")
        rec = client.record(donor)
        job = (rec or {}).get("job", {})
        if job.get("kind") != "branch" or job.get("source") != source or job.get("stop") is not None:
            raise ToolError("donor must be a finished lighting branch directly from source")
        if any(job.get(key) for key in ("edits", "state_ops", "flip", "move", "pose_guide")):
            raise ToolError("fade needs an aligned lighting branch without structural edits")
        if "flowedit" not in job and start < job.get("start", 0):
            raise ToolError("fade must enter at or after the lighting branch start")
        duration = rec["canvas"][2] / 24
        if time[1] > duration:
            raise ToolError("fade ends outside the shot")
        window = [time[0], duration]
        _check_source_step(donor, start, dry_run)
        prompt = prompt or client.prompt_of(donor)
        mask = job.get("mask") or {"box": [0, 0, 1, 1]}
        extra["relight"] = {"mode": mode, "donor": donor, "time": time}
    else:
        spot = {"mode": mode, "radius": radius or [0.22, 0.11], "strength": strength or 2.5}
        if mode == "fixed":
            spot["center"] = center or [0.5, 0.8]
        else:
            spot["floor"] = 0.8 if floor is None else floor
        extra["relight"] = spot
    if not prompt or not prompt.strip():
        raise ToolError("give the target prompt with the lighting change")
    if protect is not None:
        # A fade may add a guard without dropping the donor's existing protections.
        if "protect" in mask:
            protect = {"union": [mask["protect"], protect]}
        mask = {**mask, "protect": protect}
    # Reuse the branch's measured support. Never rerun tracking to draw the preview.
    supports = [] if dry_run and (mode == "local" or protect is not None) else None
    result = branch(
        source=source,
        prompt=prompt,
        mask=mask,
        start=start,
        keep_audio=True,
        time=window,
        start_reason="Retain the take's motion while changing the light.",
        region_bias=region_bias,
        extra=extra,
        id=id,
        worker=worker,
        wait=wait,
        timeout=timeout,
        dry_run=dry_run,
        _supports=supports,
    )
    if supports:
        from ..verification import sheets

        try:
            result.update(sheets.branch_regions(source, [{"name": "light", "start": start}], supports, None))
        except (ToolError, ValueError, OSError) as error:
            result["preview_warning"] = str(error)
    result["relight"] = {"mode": mode, "start": start, "vdn_nfe": (8 - start) * (2 if mode == "scene" else 1)}
    return result
