# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Checked edits and delivery for imported takes."""
from freedirector.edit.execution import session
from freedirector.edit.operations.primitives import _tool, video_of
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Preview, Run, job_of


def place_reference(video, mode, prompt, first, box=None, end=None, *, warp=None, reference=None, reference_frame=None,
              reference_box=None, anchors=None, shift=None, scale=None, protect=None, cuts=None,
              limbs=None, variant="normal", dry_run=False, supersede=None):
    """Make one checked branch on an imported take. See guide topic place_reference. No latent code needed.

    Args:
        video: a Take or Run from an import.
        mode: carry a detail, replace an aligned shot, or warp a tracked patch.
        prompt: the resulting scene in words.
        first, end: job frames including preroll, end exclusive (default through the end).
        box: normalized [left,top,right,bottom] at first. Omit for shot.
        warp: for mode warp give lift in box heights, radius in box widths and optional
            mix, source_scale_x, donor_follow and ramp (latent groups).
        reference, reference_frame, reference_box: optional donor job and pose. For shot give a donor.
        anchors: optional [{"frame": i, "box": [...]}, ...] after first through end minus one if tracking fails.
        shift, scale: total [dx,dy] in screen fractions and final magnification for carry.
        protect: resolved mask or Region to exclude. cuts: expected cut frames, default measured on the parent.
        limbs: detector queries, default hand, arm and leg for people. Use [] for a prop.
        supersede: replace one saved check_id on the same job only when intentionally revising its criteria.
        variant: normal, tight, gentle or strong. dry_run: preview without a render.

    Returns:
        Run with checks, frame ranges, suggested next step and a retry when available, or a Preview.
        met=None means incomplete evidence. Check issues before accepting any candidate.
    """
    video = video_of(video)
    args = dict(source=video.id, mode=mode, prompt=prompt, first=first, box=box, end=end, warp=warp,
                reference=job_of(reference), reference_frame=reference_frame, reference_box=reference_box,
                anchors=anchors, shift=shift, scale=scale, protect=getattr(protect, "spec", protect),
                cuts=cuts, limbs=limbs, variant=variant, supersede=supersede)
    return _film(video, {k:v for k,v in args.items() if v is not None}, dry_run)


def edit_region(video, mode, prompt, first, box=None, end=None, *, donor=None, base=None, references=None,
               region=None, protect=None, redraw=None, priority=None, attenuate=None, attenuation=None, hidden=None, strip=None,
               offsets=None, phrase=None, boundary=None, follow=False, anchors=None, contacts=None,
               forbidden=None, cuts=None, limbs=None, retain=None, variant="normal",
               regions=None, entry=None, motion=None, record=None, dry_run=False, supersede=None):
    """One checked repair, donor guide or exact plate. Read guide topic edit_region.

    Args:
        video: the approved parent. first, end: job frames, end exclusive.
        mode: fix a defect, replace a subject, restore a shot, merge siblings, refill a set,
            or use transfer, residual, light, texture or transition. prompt: resulting shot.
        box: normalized target rectangle. follow: track it. anchors: optional measured frame and box list.
        region, protect: resolved masks or Regions for the patch and absolute exclusions.
        donor: approved take. base: common parent of a merge or bare take for a residual.
        references: donor dictionaries with job, box and optional weight, mirror and frames (one per group).
        redraw: separate transition mask. priority: mask where the incoming donor wins a merge.
        attenuate: mask reducing transfer gain by attenuation (0 to 1, default 0.5). hidden: occlusions on the refill observations.
        strip: optional same-row fallback in cells. offsets: measured camera pixels per group.
        boundary: parent preserves shared groups, patch includes them, exact refuses split groups.
        phrase: one occurrence to emphasize. contacts: boxes requiring change. forbidden: quiet box.
        regions: named compose parts with independent geometry, guides, biases and plate holds.
        record: prompt phrases for a subsequent attention-guided pass in compose.
        entry: optional fixed compose step. motion: relative motion arguments without edited.
        supersede: replace one saved check_id on the same job only when intentionally revising its criteria.
        retain: named reference and box or per-frame boxes for moving mounts and foreground.
        cuts, limbs: expected cuts and queries. variant: normal, tight, wide, gentle or strong.
        dry_run: return a Preview without rendering.

    Returns:
        A Run with settings, frame-indexed checks and retry advice.
    """
    args = locals().copy()
    args.pop("dry_run")
    video = video_of(args.pop("video"))
    args["source"] = video.id
    for key in ("donor", "base"):
        args[key] = job_of(args[key])
    for key in ("region", "protect", "redraw", "priority", "attenuate", "hidden"):
        args[key] = getattr(args[key], "spec", args[key])
    if regions:
        args["regions"] = []
        for item in regions:
            part = dict(item)
            for key in ("region", "protect", "attenuate", "core", "hidden"):
                if key in part:
                    part[key] = getattr(part[key], "spec", part[key])
            if "donor" in part:
                part["donor"] = job_of(part["donor"])
            if "guides" in part:
                part["guides"] = [{k: job_of(v) if k in ("job", "base") else v for k,v in g.items()}
                                  for g in part["guides"]]
            args["regions"].append(part)
    if references:
        args["references"] = [dict(r, job=job_of(r["job"])) for r in references]
    return _film(video, {k: v for k, v in args.items() if v is not None}, dry_run, "edit_region")


def _film(video, args, dry_run, tool="place_reference"):
    dry = dry_run or session.current().dry_run
    result = _tool(tool, args, dry)
    made = dict(action=tool, tool=tool, video=video, args=args)
    if not dry:
        args.pop("supersede", None)  # never repeat an intentional replacement on a retry
    if dry:
        return Preview(tool, video.id, {}, call=made, settings=result)
    next_try = dict(knobs=result["retry"], **{"for": result["next_step"]}) if result["retry"] else None
    return Run(id=result["job"], prompt=args["prompt"], shots=video.shots, seconds=video.seconds,
               width=video.width, height=video.height, fps=video.fps, source=video.id, action=tool,
               knobs=result["settings"], met=result["met"], checks={k: v for k, v in result.items() if k != "calls"},
               next_try=next_try, call=made)


def again(run, knobs):
    options = knobs or (run.next_try or {}).get("knobs")
    if not options or "source" in options:
        raise EditError(f"{run.action}: follow the next step in run.checks or supply corrected options")
    args = {**run.call["args"], **options}
    del args["source"]
    action = edit_region if run.action == "edit_region" else place_reference
    return action(run.call["video"], **args)


def check_pass(video, box=None, reference=None, reference_frame=None, reference_box=None, cuts=None, limbs=None, retain=None,
               temporary=False):
    """Screen a branch, plate transfer or repair against its parent without rendering again.

    Args:
        video: an edited Run or job id. box: optional normalized likeness region.
        reference, reference_frame, reference_box: reference job, optional fixed frame and crop.
        retain: named material checks with a reference job and box or boxes. Saved criteria also run.
        temporary: if true, probe once. Extra checks on reviewed jobs otherwise persist.
        cuts: expected first frames after cuts. limbs: queries to count on both decodes, [] for props.

    Returns:
        Dict with met, issues by inclusive frame ranges, next step and the complete per-frame JSON report.
    """
    return _tool("check_pass", dict(edited=job_of(video), box=box, retain=retain, reference=job_of(reference),
                 reference_frame=reference_frame, reference_box=reference_box, cuts=cuts, limbs=limbs,
                 temporary=temporary), False)


def export_video(video, frames=None, *, start=None, layer_video=None):
    """Verify and export the three synchronized views. No render.

    Args:
        video: an edited Run or job id. For a layer file, give its original source job.
        frames: number of frames to deliver.
        start: first job frame to deliver, trimming the file physically. Required for a layer video.
        layer_video: full-grid pixel output as a Run or mp4 path.

    Returns:
        Dict with checked original, reconstruction and edited paths under views.
    """
    args = dict(edited=job_of(video), frames=frames, start=start, layer_video=job_of(layer_video))
    return _tool("export_video", {k: v for k, v in args.items() if v is not None}, False)


def hold_static(video, layers, *, authorized=False, cuts=None):
    """Only for a user-authorized static animation background or prop. Off by default.

    Args:
        video: an edited Run. authorized: true only with explicit permission.
        layers: dictionaries giving kind (background, pan, prop or exposure), first, exclusive end,
            normalized box, optional scenery and protect boxes, anchor, caption_frames, exposures,
            contour or protect_pixels. Use two scenery patches for a pan. Protect the caption strip.
        cuts: expected first frames of new shots. Never extend one layer across a cut.

    Returns:
        A dict with met, issues, next step, and on success the receipt, both files and the sample map.
    """
    return _tool("hold_static", dict(edited=job_of(video), layers=layers, authorized=authorized, cuts=cuts), False)


def check_hold(receipt, *, archive_only=False):
    """Reconstruct a static animation hold and check every sample and AAC packet.

    Args:
        receipt: the digest returned by hold_static. Keep the two videos, map and manifest.
        archive_only: check archived files without approving delivery or checking the live worker.

    Returns:
        The verified report with frame ranges and next step. A changed artifact raises an error.
    """
    return _tool("check_hold", dict(receipt=receipt, archive_only=archive_only), False)


def check_continuity(video, parent, end, first=0, rgb=None, display=None):
    """Audit the protected interval [first,end) against an ancestor. No render.

    Args:
        video: edited Run or job id. parent: approved ancestor on the same import.
        first, end: protected job frame interval, end exclusive.
        rgb: optional pair of uncompressed uint8 .npy arrays in parent, edited order.
        display: optional pair of published MP4s with AAC, in the same order.

    Returns:
        Affected frames and next step for each stage checked. Omitted stages remain unchecked.
    """
    return _tool("check_continuity", dict(edited=job_of(video), parent=job_of(parent), first=first,
                                         end=end, rgb=rgb, display=display), False)


def audit_latents(video):
    """Verify all passes and return the combined native mask used by compare and check_cuts.

    Args:
        video: edited Run or job id descended from an import.

    Returns:
        The full audit with exact, passes, union counts and the resolved mask.
    """
    return _tool("audit_latents", dict(edited=job_of(video)), False)
