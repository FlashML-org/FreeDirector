# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Checked edits and delivery. Keep media and model imports lazy, as in the rest of the harness."""
import os

from freedirector.harness import client
from freedirector.harness.verification import prefetch
from freedirector.harness import schema as S
from freedirector.harness.rendering.film import FRAME, FRAMES, PROBES, _import_record, _source_box, _vector
from freedirector.harness.rendering.placements import FRACTION, GUARD, NUMBER, POSITIVE
from freedirector.harness.registry import ToolError, call, tool
from freedirector.harness.timing import stage
from freedirector.harness.tools import _finished, working_frames


BOX = {**_vector(4, {"type": "number", "minimum": 0, "maximum": 1}),
       "description": "normalized [left,top,right,bottom] on the job canvas"}
LIMBS = {"type": "array", "items": {"type": "string", "minLength": 1},
         "description": "Expensive anatomy check on every frame of both versions. Use [] for a prop clear of bodies."}
BODY = ("hand", "arm", "leg")
SUPERSEDE = dict(type="string", pattern="^[a-f0-9]{64}$", description=(
    "On an intentional change, replace just this saved check_id on the same cached job. "
    "Omit to keep all past requirements. See check_pass for the active check_ids."))
RETAIN = dict(type="array", items=dict(type="object", required=["name", "reference"], additionalProperties=False,
              properties=dict(name={"type": "string", "minLength": 1}, reference=S.JOB, base=S.JOB,
                              first=FRAME, end=FRAME, box=BOX, boxes=dict(type="array", items=BOX),
                              tolerance=FRAME, contrast=FRAME, fraction={"type": "number", "exclusiveMinimum": 0,
                                                                        "maximum": 1})))


def _check_id(job):
    if not client.ID.fullmatch(job):
        raise ToolError("expected a job id")


def _validate_retain(specs, frames=None):
    """Mirror criteria.validate_material without heavy imports; skip bounds needing an unknown canvas length."""
    if not specs:
        return
    if len({r["name"] for r in specs}) != len(specs):
        raise ToolError("use distinct retention check names")
    for item in specs:
        for job in (item["reference"], item.get("base")):
            if job is not None and not client.ID.fullmatch(job):
                raise ToolError("retention requires job ids")
        if not 0 < item.get("fraction", .9) <= 1:
            raise ToolError("retained fraction must be in (0, 1]")
        if ("boxes" in item) == ("box" in item):
            raise ToolError("give one retention box or one per visible frame")
        first = item.get("first", 0)
        end = item.get("end", frames)
        if end is not None:
            if not 0 <= first < end or (frames is not None and end > frames):
                raise ToolError("give one retention box or one per visible frame")
            if "boxes" in item and len(item["boxes"]) != end - first:
                raise ToolError("supply a retention box for every requested frame")
        elif first < 0:
            raise ToolError("give one retention box or one per visible frame")
        elif "boxes" in item and not item["boxes"]:
            raise ToolError("supply a retention box for every requested frame")
        for x, y, r, b in item.get("boxes") or [item["box"]]:
            if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
                raise ToolError("invalid retention box")


@tool("check_pass", "verify", """
Check a held film branch, plate transfer or repair against its parent. Flag suspect frames for flicker, seams,
missing or new cuts and changed held cells at every stored step. Count extra limbs against the parent
(default hand, arm and leg). Give a box for registered appearance checks against the parent or a reference
job, optionally a fixed reference_frame and reference_box. Cuts default to the parent's measured jumps.
Frame ranges in issues are inclusive job indices before preroll. Read the suggested next step and the per-frame report.
Repeat saved action criteria as well as general checks. Without saved criteria the result cannot approve.
On reviewed jobs new retain, box, cuts or explicit detector checks persist by default. Set temporary=true
for a one-call probe. check_lifetime describes this request. Saved checks always run.
Use retain with named reference boxes to verify actual material. A base isolates marks from their background.""", dict(
    edited=S.JOB, box=BOX, cuts=FRAMES, limbs=LIMBS, retain=RETAIN, temporary={"type": "boolean"},
    reference=S.JOB, reference_frame=FRAME, reference_box=BOX),
    required=["edited"])
def check_pass(edited, box=None, retain=None, cuts=None, limbs=BODY, reference=None, reference_frame=None, reference_box=None,
               temporary=False, dry_run=False):
    _check_id(edited)
    if reference:
        _check_id(reference)
    if not box and any(v is not None for v in (reference, reference_frame, reference_box)):
        raise ToolError("give the target box to compare appearance")
    if dry_run:
        rec = client.record(edited)
        known_frames = rec["canvas"][2] if rec and rec.get("canvas") else None
        _validate_retain(retain or [], known_frames)
        return dict(edited=edited, limbs=list(limbs), cuts=cuts)
    from freedirector.film.criteria import recheck, validate_material
    frames = _finished(edited)["canvas"][2]
    validate_material(retain or [], frames)
    extra = bool(retain or box or cuts is not None or (limbs and limbs is not BODY))
    return recheck(edited, save_extra=extra and not temporary, retain=retain, boxes=[box]*frames,
                   cuts=cuts, limbs=limbs, reference=reference,
                   reference_frame=reference_frame, reference_box=reference_box)


def _stage_parent(target_dir):
    """Deepest existing ancestor of target_dir (down to client.OUT) so per-invocation staging stays
    on the destination filesystem without leaving empty subdirectories behind on refusal."""
    from pathlib import Path
    root = Path(client.OUT)
    cur = Path(target_dir)
    while cur != root and not cur.is_dir():
        if cur.parent == cur:
            break
        cur = cur.parent
    if not cur.is_dir():
        root.mkdir(parents=True, exist_ok=True)
        return root
    return cur


@tool("export_video", "verify", """
Export original, reconstruction and edited with the import's AAC. Silent sources stay silent (audio=null).
Give the number of frames to show
(e.g. 240 on a 243-frame job) or omit for the full take. Automatically choose the decoder preroll.
Give start (zero-based job frame) to export only the requested interval physically, with no hidden frames.
This uses a lossless video trim when necessary. Omit start to keep the original packet-copy behavior
on unpadded imports. A working tail or edge padding for H3 alignment is always trimmed from delivery.
For a pixel finish, set layer_video to the finished full-length mp4, edited to the source job used to
make that file and start to the first delivery frame. A layer made on a generated take uses that job's
own soundtrack and returns original and edited views. A generated render alone can be delivered by job ID.
Check the presentation grid, video packets, audio samples and any preroll's visible frames. No render.""",
      dict(edited=S.JOB, frames={"type": "integer", "minimum": 1}, start=FRAME,
           layer_video={"type": "string", "minLength": 1}), required=["edited"])
def export_video(edited, frames=None, dry_run=False, start=None, layer_video=None):
    _check_id(edited)
    if layer_video is not None and start is None:
        raise ToolError("give start in job frames for a layer video (0 for the beginning)")
    layer = {"layer_video": layer_video} if layer_video is not None else {}
    if dry_run:
        return dict(dry_run=True, edited=edited, frames=frames, **layer, **({"start": start} if start is not None else {}))
    owner = _import_record(edited)
    native = owner is None
    if not layer and (native or owner["job"]["id"] == edited):
        raise ToolError("give an edited job descended from an import")
    from freedirector.film.soundtrack import has_soundtrack, interval
    crop = {}
    if native:
        owner = _finished(edited)
        job = dict(id=edited, path=client.video(edited))
        available = n = owner["canvas"][2]
    else:
        job, n = owner["job"], owner["canvas"][2]
        tail = owner.get("tail_frames")
        if tail is None:
            from freedirector.codecs.clip import import_tail
            tail = import_tail(job, n)
        available = n - tail
        if box := _source_box(owner):
            crop["source_box"] = box
    if start is None and (available < n or crop or not has_soundtrack(job["path"])):
        start = available - (frames or available)
    if start is not None:
        import tempfile
        from freedirector.harness.rendering.film import _audio_import
        from pathlib import Path

        if not native:
            _audio_import(edited, job["path"], job.get("start_s", 0.), False, False)
        count = available - start if frames is None else frames
        if not 0 <= start < start + count <= available:
            raise ToolError(f"start and frames must fit inside the edit's {available} source frames")
        out = Path(client.OUT, "exports", edited, f"{start}-{start+count}")
        if layer:
            import hashlib
            import av

            with av.open(layer_video) as data:
                stream = data.streams.video[0] if data.streams.video else None
                if not stream or [stream.width, stream.height, stream.frames] != list(owner["canvas"]) or (
                        stream.average_rate != 24 or stream.start_time != 0):
                    raise ToolError("layer_video must match the full job canvas, frame count and 24 fps grid")
            with open(layer_video, "rb") as fh:
                out = out / hashlib.file_digest(fh, "sha256").hexdigest()[:20]
        views = {}
        names = ("original", "edited") if native else ("original", "recon", "edited")
        with tempfile.TemporaryDirectory(dir=_stage_parent(out), prefix=".stage_") as stage_dir:
            stage = Path(stage_dir)
            pending = []
            for name in names:
                folder = client.job_dir(edited if name == "edited" else job["id"])
                path = Path(folder, "recon.mp4" if name == "recon" else "video.mp4")
                if name == "edited" and layer:
                    path = Path(layer_video)
                dst_out = out / (name + ".mp4")
                if dst_out.resolve() in {path.resolve(), Path(job["path"]).resolve()}:
                    raise ValueError("choose a separate output")
                src_out = stage / (name + ".mp4")
                view = interval(path, job["path"], job.get("start_s", 0.), src_out,
                                n, start, count, original_audio=not native, **crop)
                pending.append((src_out, dst_out))
                views[name] = dict(view, path=str(dst_out))
            out.mkdir(parents=True, exist_ok=True)
            for src_out, dst_out in pending:
                os.replace(src_out, dst_out)
        return dict(edited=edited, start=start, frames=count, views=views, **layer)
    skip = n - (frames or n)
    if skip < 0:
        raise ToolError("requested length exceeds the job. Import an earlier lead-in")
    import tempfile
    from pathlib import Path
    from freedirector.harness.rendering.film import _EXPORT_STAGE

    shared = dict(source=job["path"], start_s=job.get("start_s", 0.), preroll=skip)
    exports_dir = Path(client.OUT, "exports")
    views = {}
    with tempfile.TemporaryDirectory(dir=_stage_parent(exports_dir), prefix=".stage_") as stage_dir:
        pending = []
        token = _EXPORT_STAGE.set((Path(stage_dir), pending))
        try:
            for name in ("original", "recon", "edited"):
                args = dict(shared, job=edited if name == "edited" else job["id"], recon=name == "recon")
                view = call("export_audio", args)
                views[name] = {k: view[k] for k in ("path", "video", "audio", "packets_verified")}
        finally:
            _EXPORT_STAGE.reset(token)
        if pending:
            exports_dir.mkdir(parents=True, exist_ok=True)
            for src_out, dst_out in pending:
                dst_out.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src_out, dst_out)
    return dict(edited=edited, preroll=skip, views=views)


ANCHOR = dict(type="object", additionalProperties=False, required=["frame", "box"],
              properties=dict(frame=FRAME, box=BOX))
MODES = ("carry", "shot", "warp")
WARP = dict(type="object", required=["lift", "radius"], additionalProperties=False, properties=dict(
    lift=NUMBER, radius=POSITIVE, mix=FRACTION,
    donor_follow=NUMBER, source_scale_x=POSITIVE,
    ramp={"type": "integer", "minimum": 1}))
VARIANTS = ("normal", "tight", "gentle", "strong")


def check_compose_variant(entry, variant):
    """A compose pass selects one entry step and has no top-level box to resize."""
    if variant in ("tight", "wide"):
        raise ToolError("Omit variant for a size change in compose. Adjust the named region's box and anchors. "
                        "Keep entry if supplied. For strength use gentle or strong without entry.")
    if entry is not None and variant != "normal":
        raise ToolError("Choose entry or variant. Omit entry to use gentle or strong.")


def check_action(mode, first, end=None, box=None, shift=None, scale=None, reference=None,
                 reference_box=None, anchors=(), warp=None, **_):
    """Validate before a recipe preview or a raw render."""
    if mode not in MODES:
        raise ToolError(f"unknown reference placement {mode}")
    if mode == "shot":
        if not reference or box or reference_box:
            raise ToolError("A whole shot needs reference. Its only framing option is reference_frame. Omit both boxes.")
    elif not box:
        raise ToolError(f"Give {mode} an initial box at first.")
    if end is not None and end <= first:
        raise ToolError("end must follow first")
    if anchors and mode != "warp":
        raise ToolError("Use anchors only for warp.")
    if mode != "carry" and (shift is not None or scale is not None):
        raise ToolError("Use shift or scale only for carry.")
    if (mode == "warp") != (warp is not None):
        raise ToolError("Give warp with lift and radius only for mode warp.")


@tool("place_reference", "act", """
Place a reference in one checked branch. Use job frames [first,end), including preroll.
carry moves a detail from box by shift=[dx,dy] in screen fractions with optional final scale.
shot replaces a whole aligned interval from reference. Omit box for shot.
warp tracks a patch from box, optionally with anchors after first through end minus one.
Set warp.lift in box heights and warp.radius in box widths for a quadratic bend. Optional ramp
is the number of latent groups to full strength. mix blends a registered reference (default 0).
source_scale_x scales horizontal sampling and donor_follow applies a fraction of the bend to the donor.
protect vetoes cells. Dry run previews the actual support. A render returns a job and saved checks.""", dict(
    source=S.JOB, mode={"enum": list(MODES)}, prompt={"type": "string", "minLength": 1},
    first=FRAME, end=FRAME, box=BOX, shift=_vector(2, {"type": "number", "minimum": -1, "maximum": 1}),
    scale={"type": "number", "exclusiveMinimum": 0}, reference=S.JOB, reference_frame=FRAME,
    reference_box=BOX, protect=S.MASK, warp=WARP,
    anchors={"type": "array", "items": ANCHOR}, cuts=FRAMES, limbs=LIMBS,
    supersede=SUPERSEDE, variant={"enum": list(VARIANTS)}, **{k:v for k,v in S.queue_params().items() if k != "wait"}),
    required=["source", "mode", "prompt", "first"])
def place_reference(source, mode, prompt, first, end=None, box=None, shift=None, scale=None, reference=None,
              reference_frame=None, reference_box=None, protect=None, warp=None, anchors=(), cuts=None,
              limbs=None, variant="normal", id=None, worker=None, timeout=1800, supersede=None, dry_run=False):
    _check_id(source)
    if reference:
        _check_id(reference)
    check_action(**locals())
    check_film_timing("place_reference", dict(source=source, mode=mode, first=first, end=end, anchors=anchors,
                                               reference=reference, reference_frame=reference_frame))
    scale = scale if scale is not None else 1.
    if not prompt.strip():
        raise ToolError("give the resulting shot in words")
    if not scale > 0:
        raise ToolError("scale must be positive")
    shift = shift or [0., 0.]
    if limbs is None:
        limbs = BODY if mode in ("warp", "shot") else ()
    if dry_run and not client.record(source):
        options = {}
        if mode == "carry":
            options.update(scale=scale, shift=shift)
        elif mode == "warp":
            options.update(warp=warp)
        return dict(resolved=False, source=source, mode=mode, first=first, end=end, variant=variant, **options,
                    limbs=list(limbs), renders=1, checks="held states, flicker, seams, cuts, likeness and anatomy")
    from freedirector.film.actions import prepare
    from freedirector.film.review import review
    from freedirector.harness import tools
    from freedirector.harness.composition.chains import _step
    with tools.GPU, stage("plan"):
        args, checks, settings = prepare(source, mode, first, end, box, reference, reference_frame, reference_box,
                                        scale, shift, protect, anchors, warp, variant, preview=dry_run)
    if cuts is not None and any(not 0 < c < _finished(source)["canvas"][2] for c in cuts):
        raise ToolError("expected cuts inside the job")
    settings.update(mask=args["mask"], limbs=list(limbs))
    if dry_run:
        return _preview_plan(source, settings, checks)
    steps = []
    with prefetch.review(source, limbs):
        result = _step(steps, "branch", **args, prompt=prompt, id=id, worker=worker, timeout=timeout)
    with tools.GPU:
        report = review(result["job"], supersede=supersede, cuts=cuts, limbs=limbs, **checks)
    issues = {i["kind"] for i in report["issues"]}
    retry = None
    if issues and not issues & {"held", "cut", "unverified", "track"}:
        if issues & {"drift", "extra"}:
            suggested = "tight"
        elif issues == {"weak"}:
            suggested = "strong"
        else:
            suggested = "gentle"
        if suggested != variant:
            retry = dict(variant=suggested)
    return dict(job=result["job"], status=result["status"], calls=steps, settings=settings, retry=retry, **report)


def _preview_plan(source, settings, checks):
    if "preview" in checks:
        from freedirector.harness.verification import sheets
        try:
            video = client.video(source)
            if os.path.isfile(video):
                settings["write_preview"] = sheets.support(video, *checks["preview"])
        except (OSError, ValueError) as error:
            settings["preview_warning"] = str(error)
    return dict(settings, source=source, resolved=True, renders=1)


PATCHES = ("fix", "replace", "restore", "merge", "refill", "transfer", "residual", "light", "texture", "transition")
GUIDE = dict(type="object", additionalProperties=False, required=["job"], properties=dict(
    job=S.JOB, box=BOX,
    frames=dict(FRAMES, description="One donor job frame per target latent group of matching decoded length."),
    window=dict(_vector(2, FRAME), description=(
        "Optional donor job interval [first,end). Map compatible whole groups automatically in order. "
        "May repeat or skip groups. Choose one shot. Omit frames when using window.")),
    weight={"type": "number", "minimum": 0, "maximum": 1},
    mirror={"type": "boolean"}))
POINT = _vector(2, NUMBER)
BOXES = {"type": "array", "items": BOX, "minItems": 1}
BIASES = dict(type="array", minItems=1, items=dict(type="object", required=["phrase"], additionalProperties=False,
              properties=dict(phrase=S.PHRASE, steps=S.STEPS, layers=S.LAYER_GROUPS["items"],
                              inside=S.INSIDE, outside=S.OUTSIDE)))
ROTATION = dict(degrees=dict(anyOf=[NUMBER, dict(type="array", items=NUMBER, minItems=1)],
                             description="Clockwise rotation in degrees. One number or one per latent group."),
                fit=dict(enum=["center", "bounds"], description="center rotates around the destination centre. "
                         "bounds scales the donor crop to the rotated destination axes, useful for quarter turns."))
SCHEDULE = dict(GUIDE, properties=dict(GUIDE["properties"], **ROTATION, base=S.JOB, boxes=BOXES,
                weights=dict(type="array", items=FRACTION),
                sag=dict(type="array", items=NUMBER)))
PART = dict(type="object", required=["name", "kind"], additionalProperties=False, properties=dict(
    name=dict(type="string", minLength=1), kind=dict(enum=["guide", "warp", "redraw", "reset", "plate", "median"]),
    first=FRAME, end=FRAME, region=S.MASK, protect=S.MASK, box=BOX, boxes=BOXES, follow=dict(type="boolean"),
    anchors=dict(type="array", items=ANCHOR, minItems=1), guides=dict(type="array", items=SCHEDULE, minItems=1),
    seed=dict(type="integer", minimum=0, maximum=2**32-1), biases=BIASES, attenuate=S.MASK, attenuation=FRACTION, donor=S.JOB,
    offsets=dict(type="array", items=POINT), radius=dict(type="number", exclusiveMinimum=0),
    weights=dict(type="array", items=FRACTION), hidden=S.MASK, strip=dict(type="integer"), core=S.MASK,
    **{k: v for k, v in GUARD.items() if k != "source"}))
MOTION = dict(type="object", required=["first", "anchors", "targets", "reference"],
              additionalProperties=False, properties=PROBES)


def check_patch(mode, box=None, region=None, donor=None, base=None, priority=None, redraw=None,
                attenuate=None, attenuation=None, hidden=None, strip=None, offsets=None, references=None, follow=False,
                anchors=None, phrase=None, variant="normal", regions=None, entry=None, record=None, **_):
    """Check the expanded region and donor choices without loading a job or running a detector."""
    multi = mode == "compose"
    if multi:
        if not regions or any((box, region, donor, base, references, follow, anchors, phrase, priority, redraw,
                               hidden, offsets, attenuate, attenuation is not None, strip is not None)):
            raise ToolError("compose takes regions. Put guides, tracks and biases inside their named parts")
        check_compose_variant(entry, variant)
    elif regions or entry is not None or record:
        raise ToolError("regions, entry and attention recording require compose")
    exact = mode in ("restore", "merge")
    guided = mode in ("transfer", "residual", "light", "texture", "transition")
    if (exact and not donor or not multi and not exact and not box and not region or guided and not box
            or guided and bool(donor) == bool(references) or (follow or anchors) and not box):
        raise ToolError("restore or merge needs donor. Local edits need a region. Guides need box and donor or references")
    if bool(base) != (mode in ("merge", "residual")):
        raise ToolError("give base only for merge and residual")
    if attenuation is not None and not attenuate:
        raise ToolError("attenuation requires an attenuate mask")
    if mode == "transition" and len(references or []) != 2:
        raise ToolError("Transition needs exactly two references")
    if references and not guided or donor and not (exact or guided):
        raise ToolError(f"{mode} cannot use references or donor. Use transfer with a box or compose with guides.")
    if priority and mode != "merge":
        raise ToolError("priority applies only to merge")
    if redraw and not exact:
        raise ToolError("redraw applies only to restore or merge")
    if (hidden or strip is not None or offsets) and mode != "refill":
        raise ToolError("hidden, strip and offsets apply only to refill")
    if attenuate and mode != "transfer":
        raise ToolError("attenuate applies only to transfer or a guide inside a compose region")
    if references and mode in ("light", "residual") and len(references) != 1:
        raise ToolError("light and residual need a single guide")
    if references and mode == "light" and any(k in references[0] for k in ("mirror", "weight")):
        raise ToolError("light uses the mean of one crop and its own ramp")
    if references and any("weight" in item for item in references):
        weights = [item["weight"] for item in references if "weight" in item]
        if len(weights) != len(references) or abs(sum(weights) - 1) > 1e-6:
            raise ToolError("give every reference a weight with total one, or omit all weights")
    if variant in ("tight", "wide") and not box or exact and variant in ("strong", "gentle"):
        raise ToolError("A size variant needs a box. A strength variant needs a writable guide or repair.")


def _native_groups(length):
    """Exact H3 VAE latent frame groups for a known native 17n+5 grid (n >= 1), or None."""
    if type(length) is not int or length < 22 or (length - 5) % 17 != 0:
        return None
    f_lat = 5 * ((length - 5) // 17) + 2
    out = [[] for _ in range(f_lat)]
    for i in range(length):
        c, r = divmod(i, 17)
        out[min(f_lat - 1, 5 * c + (r + 3) // 4)].append(i)
    return out


def _exact_split_error(groups, lo, hi, label=""):
    inside = [i for i, g in enumerate(groups) if lo <= g[0] and g[-1] < hi]
    touched = [i for i, g in enumerate(groups) if lo <= g[-1] and g[0] < hi]
    edges = [i for i in (touched[0], touched[-1]) if i not in inside]
    spans = ", ".join(f"[{groups[i][0]},{groups[i][-1] + 1})" for i in dict.fromkeys(edges))
    kind = "interval" if label else "pass"
    raise ToolError(f"{label}cut splits a group in [{lo},{hi}) (shared groups {spans}); "
                    f"exact {kind} must start and end at group boundaries")


def check_patch_bounds(first, end=None, regions=None, frames=None, *, mode=None, boundary=None):
    """Refuse knowable film interval contradictions: canvas overruns, pass bounds, child containment and exact edges."""
    n = frames if type(frames) is int and frames > 0 else None
    stop = n if end is None else end
    if n is not None and (first < 0 or first >= n or (stop is not None and stop > n)):
        raise ToolError(f"edit_region interval [{first},{stop}) exceeds working canvas length {n}")
    if first < 0 or (stop is not None and first >= stop):
        raise ToolError(f"Expected an increasing job interval [{first},{stop})"
                        + (f" inside working frames [0,{n})" if n else ""))
    eff_boundary = boundary or ("exact" if mode in ("restore", "merge") else "parent")
    exact = _native_groups(n) if eff_boundary == "exact" else None
    edges = ({g[0] for g in exact} | {n}) if exact else None
    if exact and (first not in edges or stop not in edges):
        _exact_split_error(exact, first, stop)
    for part in regions or ():
        if not isinstance(part, dict):
            continue
        p_first = part.get("first")
        lo = first if p_first is None else p_first
        p_end = part.get("end")
        hi = stop if p_end is None else p_end
        label = f"{part['name']}: " if isinstance(part.get("name"), str) and part["name"] else ""
        if n is not None and (lo < 0 or lo >= n or (hi is not None and hi > n)):
            raise ToolError(f"{label}edit_region interval [{lo},{hi}) exceeds working canvas length {n}")
        if (lo < first or (hi is not None and lo >= hi)
                or (stop is not None and hi > stop)):
            raise ToolError(f"{label}increasing interval [{lo},{hi}) must fit pass [{first},{stop})")
        if exact and (lo not in edges or hi not in edges):
            _exact_split_error(exact, lo, hi, label)


def check_film_timing(name, args, folder=None):
    """Check knowable place_reference / edit_region pass bounds, child containment, exact splits and whole-angle donors."""
    n = working_frames(args.get("source"), folder)
    first, end = args["first"], args.get("end")
    check_patch_bounds(first, end, args.get("regions"), n, mode=args.get("mode"), boundary=args.get("boundary"))
    for part in args.get("regions") or [args]:
        stop = part.get("end", end)
        if part.get("anchors") and stop is not None:
            from freedirector.film import anchor_frames
            anchor_frames(part.get("first", first), stop, part["anchors"])
    if name == "place_reference" and args.get("mode") == "shot" and args.get("reference"):
        dn = working_frames(args["reference"], folder)
        target, donor = _native_groups(n), _native_groups(dn)
        stop = n if end is None else end
        if target:
            exact = [g for g in target if first <= g[0] and g[-1] < stop]
            if not exact or exact[0][0] != first or exact[-1][-1] + 1 != stop:
                raise ToolError("Whole angle requires exact destination group boundaries")
        if donor:
            ref_start = args.get("reference_frame")
            start = 0 if ref_start is None else ref_start
            offset = next((i for i, g in enumerate(donor) if g[0] == start), None)
            if offset is None:
                raise ToolError(f"Choose a donor group start inside [0,{dn}); received {start}")
            if target:
                if [len(g) for g in exact] != [len(g) for g in donor[offset:offset + len(exact)]]:
                    raise ToolError("Choose a long enough donor with matching ordered group lengths")
            elif stop is not None and stop - first > dn - start:
                raise ToolError("Choose a long enough donor with matching ordered group lengths")


@tool("edit_region", "act", """
One checked local edit or plate transfer. Use guide topic edit_region. Give job frames [first,end),
the prompt and a normalized box or a resolved region. fix redraws inside the region, replace also expands the
sweep. For either give an optional unique phrase. restore takes a complete aligned span from donor.
merge takes only the differences from a shared base and requires priority on shared foreground cells.
refill takes the median where hidden is clear. transfer blends aligned references.
An optional attenuate mask reduces guide change by attenuation (0 to 1, default 0.5).
residual transports donor minus base. light seeds illumination, texture guides material, transition
crossfades two references. For guides give donor or references with crop boxes and optional donor frame per group.
compose uses named disjoint regions with one optional entry step and one branch. Put box, boxes or
region inside each part. For steering use regions[i].biases=[{"phrase":"..."}] with the phrase
appearing once in prompt. Omit top-level phrase, box and follow. Resolve detector masks with
make_mask first and use zero feather. guide uses independent guides with per-group weights and optional
base for a residual. For a sideways guide use degrees with fit="bounds" to swap its axes on a quarter turn.
warp samples the current frame at offsets in pixels. redraw may have a seed.
reset takes a donor entry, plate holds a donor, median holds visible samples. motion checks relative flow.
Use record for attention maps on a subsequent pass. Preview reports resolved masks and schedules on a live source.
protect vetoes entire cells. At the visible end boundary=parent can include recorded import padding
to complete the last group. Each pass checks every frame and reports what to do next.""", dict(
    source=S.JOB, mode={"enum": [*PATCHES, "compose"]}, prompt={"type": "string", "minLength": 1},
    first=FRAME, end=FRAME, box=BOX, region=S.MASK, protect=S.MASK, donor=S.JOB, base=S.JOB,
    regions=dict(type="array", items=PART, minItems=1), entry={**S.STEP, "minimum": 1}, motion=MOTION, record=S.RECORD,
    priority=S.MASK, redraw=S.MASK, attenuate=S.MASK, attenuation=FRACTION, hidden=S.MASK, strip={"type": "integer"},
    offsets={"type": "array", "items": POINT}, references={"type": "array", "items": GUIDE, "minItems": 1, "maxItems": 3},
    boundary={"enum": ["exact", "parent", "patch"]}, follow={"type": "boolean"},
    anchors={"type": "array", "items": ANCHOR}, phrase={"type": "string", "minLength": 1},
    contacts={"type": "array", "items": BOX}, forbidden=BOX, retain=RETAIN, cuts=FRAMES, limbs=LIMBS,
    supersede=SUPERSEDE, variant={"enum": [*VARIANTS, "wide"]}, **{k: v for k, v in S.queue_params().items() if k != "wait"}),
    required=["source", "mode", "prompt", "first"])
def edit_region(source, mode, prompt, first, end=None, box=None, region=None, protect=None, donor=None, base=None,
               priority=None, redraw=None, attenuate=None, attenuation=None, hidden=None, strip=None, offsets=None, references=None,
               boundary=None, follow=False, anchors=None, phrase=None, contacts=None, forbidden=None, cuts=None,
               limbs=None, retain=None, variant="normal", regions=None, entry=None, motion=None, record=None,
               worker=None, id=None, timeout=1800, supersede=None, dry_run=False):
    q = locals().copy()
    for name in [source, donor, base, *(r["job"] for r in references or [])]:
        if name is not None:
            _check_id(name)
    if not prompt.strip() or (end is not None and end <= first):
        raise ToolError("give a nonempty prompt and increasing interval")
    check_patch(**q)
    exact = mode in ("restore", "merge")
    if limbs is None:
        limbs = () if mode in ("light", "texture", "refill") else BODY
    source_record = client.record(source)
    check_film_timing("edit_region", q)
    if dry_run and not source_record:
        return dict(resolved=False, source=source, mode=mode, renders=1, first=first, end=end, limbs=list(limbs))
    from freedirector.film.criteria import validate_material
    validate_material(retain or [], _finished(source)["canvas"][2])
    from freedirector.film.patch import plan
    from freedirector.film.review import review
    from freedirector.harness import tools
    from freedirector.harness.composition.chains import _step
    with tools.GPU, stage("plan"):
        name, args, checks, settings = plan(q)
    if record:
        args["record"] = settings["record"] = record
    if motion:
        if motion["first"] + len(motion["anchors"]) >= _finished(source)["canvas"][2]:
            raise ToolError("motion pairs end outside the take")
        checks["motion"] = motion
    settings.update(mask=args["mask"], limbs=list(limbs))
    if dry_run:
        return _preview_plan(source, settings, checks)
    steps = []
    with prefetch.review(source, limbs):
        result = _step(steps, name, **args, prompt=prompt, worker=worker, id=id, timeout=timeout)
    with tools.GPU:
        report = review(result["job"], supersede=supersede, **checks, cuts=cuts, limbs=limbs,
                        contacts=contacts, forbidden=forbidden, retain=retain)
    issues = {i["kind"] for i in report["issues"]}
    retry = None
    if not exact and entry is None and variant == "normal" and issues and not issues & {"held", "cut", "unverified", "track"}:
        suggestion = "tight" if box and issues & {"drift", "extra", "guard"} else "gentle"
        if issues == {"weak"}:
            suggestion = "strong"
        retry = dict(variant=suggestion)
    return dict(job=result["job"], status=result["status"], calls=steps, settings=settings, retry=retry, **report)


HOLD = dict(type="object", additionalProperties=False, required=["kind", "first", "end", "box"], properties=dict(
    kind={"enum": ["background", "pan", "prop", "exposure"]}, first=FRAME, end=FRAME, box=BOX,
    anchor={**FRAME, "description": "clean job frame in [first,end) outside caption_frames, for instance a fixed prop"},
    protect=BOXES, protect_pixels={"type": "string", "description": "full-job packed .npz path for moving exclusions"},
    contour={"type": "string", "description": "full-job packed .npz path for the prop outline. Use box for coordinates."},
    scenery={**BOXES, "description": "textured background boxes for camera measurement, separate from the prop"},
    donor={**S.JOB, "description": "optional scenery job from the same import. For a prop use anchor instead."},
    caption_frames=FRAMES, exposures=FRAMES))


@tool("hold_static", "verify", """
Only when the user explicitly allows a hold on a static animation background or rigid drawn prop.
Keep disabled for people, moving elements and live action. Give one layer per shot interval, end
exclusive. Mark scenery with normalized boxes (at least two for a pan), protect captions throughout,
and supply any moving foreground guards in protect_pixels as a packed mask. For contour and protect_pixels
use tracked_pixels from make_mask for a single tracked detector on this job. Use prop for a fixed
drawing and exposure for one at measured poses. Set anchor to the clean job frame inside the
interval, outside caption_frames. Only scenery takes a separate donor job. Returns worker and display files, donor maps,
per-frame checks, receipt and next step. No render.""", dict(
    edited=S.JOB, authorized={"type": "boolean"}, layers={"type": "array", "items": HOLD, "minItems": 1},
    cuts=FRAMES), required=["edited", "authorized", "layers"])
def hold_static(edited, layers, authorized=False, cuts=(), dry_run=False):
    if not authorized:
        raise ToolError("a static animation hold requires explicit permission")
    _check_id(edited)
    for spec in layers:
        first, end = spec["first"], spec["end"]
        if end - first < 2:
            raise ToolError("Use at least two frames inside one shot, end exclusive")
        if spec["kind"] in ("prop", "exposure") and "donor" in spec:
            raise ToolError("A prop uses its own edit. Give anchor as a job frame and omit donor.")
        if "anchor" in spec and (not first <= spec["anchor"] < end
                                 or spec["anchor"] in spec.get("caption_frames", [])):
            raise ToolError("Use an anchor job frame inside [first,end) outside caption_frames")
        if spec.get("donor"):
            _check_id(spec["donor"])
        for field in ("contour", "protect_pixels"):
            if field in spec and not (spec[field].lower().endswith(".npz") or os.path.isfile(spec[field])):
                raise ToolError(f"{field} needs a full-job packed mask path. Use tracked_pixels from "
                                "make_mask with one detector and track=true. Give coordinates in box.")
        if spec.get("caption_frames") and not spec.get("protect"):
            raise ToolError("protect the caption strip for the entire interval")
    if dry_run:
        return dict(edited=edited, layers=len(layers), renders=0,
                    checks_pending="Motion, visibility, coverage and source files are checked on execution.")
    from freedirector.film.animation import hold, Unsafe
    try:
        return hold(edited, layers, list(cuts))
    except Unsafe as error:
        if hasattr(error, "coverage"):
            from freedirector.film.review import _spans
            missed = [row["frame"] for row in error.coverage if row["uncovered"]]
            return dict(met=False, coverage=error.coverage, next_step=str(error),
                        issues=[dict(kind="coverage", frames=_spans(missed), count=len(missed), next_step=str(error))])
        return dict(met=False, issues=[dict(kind=error.kind, frames=[[error.frame, error.frame]],
                    count=1, next_step=str(error), **error.measurements)], next_step=str(error))


@tool("check_hold", "verify", """
Recheck a static animation hold by receipt. Read both files and recorded observation maps.
Verify requested coverage, samples, guards, timestamps, audio and the live worker file.
Use archive_only for a non-approving file check after losing the worker. No render.""",
      dict(receipt={"type": "string"}, archive_only={"type": "boolean"}), required=["receipt"])
def check_hold(receipt, archive_only=False, dry_run=False):
    if dry_run:
        return dict(receipt=receipt, renders=0)
    from freedirector.film.animation import checked
    return checked(receipt, archive_only=archive_only)


FILES = _vector(2, {"type": "string"})


@tool("check_continuity", "verify", """
Check a protected span of an edit against its ancestor. Audit each intervening pass against its
correct held states. Report verified full_state donor noise transfers in noise_transfers.
Compare exact clean cells and decoded samples by frame. Optional rgb gives two
uncompressed uint8 .npy arrays before encoding. Optional display gives two published MP4s with AAC.
These supplemental pairs are in ancestor, edited order. Omitted stages remain unchecked. No render.""", dict(
    edited=S.JOB, parent=S.JOB, first=FRAME, end=FRAME, rgb=FILES, display=FILES),
    required=["edited", "parent", "end"])
def check_continuity(edited, parent, end, first=0, rgb=(), display=(), dry_run=False):
    _check_id(edited)
    _check_id(parent)
    if dry_run:
        return dict(edited=edited, parent=parent, first=first, end=end, renders=0)
    from freedirector.film.continuity import check
    return check(edited, parent, first, end, rgb, display)
