# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The chains: one call that runs several tools as its steps and returns what they made.

    restyle_by_draft   draft_tint, optional import_video and repair, then composite
    restyle_by_repair  make_mask, an optional draft_tint and import_video, then two repair passes in the subject's cells: a
                       new object, character, costume or material in the old one's place
    remove_by_repair   make_mask, repair and finish_edit: an object's place redrawn on its own latent, checked as gone
    remove_by_layers   layer_remove, then what no frame shows drawn on its draft (import_video, repair, composite)

The film tools place_reference and edit_region (rendering/cinema.py) run their branches through the same step. A chain's steps are
ordinary calls of their tools, listed in its result with their jobs. Calls made inside a tool are not traced, so a
program records the chain once and its replay re-issues the chain, whose jobs come back cached. The layer tools the
chains call are in layertools.py, their pixel operations in freedirector/layers.
"""
import contextlib
import os
import re

from freedirector.harness import client
from freedirector.harness.rendering import ladders
from freedirector.harness.composition import layertools as L
from freedirector.harness import schema as S
from freedirector.harness import tools as T
from freedirector.harness.composition.layertools import (AT, BOX, CAMERA, CARRIED, CHAIN, CHAIN_ID, CONTEXT, EXPECT, GUARDS, KEEP,
                                        KINDS, LEAVE, PROTECT, PROTECT_FRAMES, PROTECT_MODE, REMOVAL_MOTION,
                                        REMOVAL_SUBJECT, SEEDS, SELECT, SHADOW, SHOTS, STEADY)
from freedirector.harness.registry import TOOLS, ToolError, call, decode_containers, tool, validate
from freedirector.harness.timing import stage

# Each chain queues its own steps and releases the GPU while waiting for a worker job.
CHAINS = ("place_reference", "edit_region", "restyle_by_draft", "remove_by_layers", "restyle_by_repair", "remove_by_repair")
WAITING = ("import_video", "repair", "branch")
SPAN_PAD_S = 0.4       # seconds round each stretch a repair redraws (stretches are more than tools.REPAIR_GAP_S apart)
LATER_START = ladders.advice("restyle_by_draft", ladders.MOTION_LOST) + "; it may weaken the new look"
FIRST = {"replace": 0, "restyle": 4, "recolor": 4}    # Enter early for new geometry, later for surfaces.
PAINTED = 2             # and a new object's painted over the old one (rgb), for its exact size, stance and moves
EVEN = 0.7              # Smooth surface detail while retaining form.
FINISH = (5, 7.0)       # Later pass with stronger guidance to retain the first pose.
FRESH = {"inside": 2.0, "seed": 1, "room": 1}   # Initial steering, noise seed and box padding in cells.
REMOVE_PULL = 2.0       # Guide the hole toward the background phrases.
REMOVE_STEER = 4.0      # and its push of the things' phrases out of it
SEEN = 0.97             # remove_by_layers draws the rest when other frames show less of the object's place than this
CAST_MOST = 1.5         # Reject oversized shadows that may include the supporting surface.
LOOK_AT = {"place": (0.2, 0.4, 0.6, 0.8), "change": (1 / 6, 0.5, 5 / 6)}   # moments of the visible span looked at
SHEET_AT = tuple(i / 16 for i in range(17))      # and those a sheet can show it at, for eyes: four of them inside the delivered span
LOOK_PX = 640            # the longer side of a new look's cut pictures
HELD_MOST = 0.5         # a protect is used while the subject keeps at least this share of its own cells with it


def renders_needed(name, args):
    """The renders a call will make, for a session's cap: a chain's one a seed, so at least that (remove_by_layers'
    one a seed for each patch it draws or, under camera flow, for each stretch of time of what no frame shows;
    restyle_by_draft's one a seed and remove_by_repair's one for each stretch of time its subject is in: none is
    known before its masks are), restyle_by_repair's one a pass, another render's one."""
    if name == "restyle_by_draft" and args.get("finish") == "tint" or \
            name == "remove_by_layers" and args.get("draw") is False:
        return 0
    if name == "restyle_by_repair":
        return len(_passes(args.get("change") or "replace", args.get("start"), args.get("inside"), args.get("rgb"),
                           args.get("room")))
    seeds = args.get("seeds")
    if name in CHAINS and seeds is not None:
        tool_spec = TOOLS.get(name)
        seed_schema = (tool_spec.parameters.get("properties") or {}).get("seeds") if tool_spec else None
        if seed_schema is not None:
            if isinstance(seeds, str):
                seeds = decode_containers(seeds, seed_schema)
            if isinstance(seeds, tuple):
                seeds = list(seeds)
            if isinstance(seeds, list) and seeds and not validate(seeds, seed_schema):
                return len(seeds)
    return 1


def made_renders(name, res):
    """The render jobs a call made: its job, or a chain's (the renders among its steps in `calls`: its repairs, not
    its import). A chain that fails partway names none."""
    from freedirector.harness.jobs import RENDERS     # not at the top: jobs registers status and wait, listed after these
    if name in CHAINS:
        return [c["job"] for c in res.get("calls", []) if c.get("tool") in RENDERS and c.get("job")]
    return [res["job"]] if res.get("job") else []


def _inverted(job_id):
    """Whether a take's noise is an inversion's: its own (an import with noise invert) or one it carries (a branch,
    clip, repair or latent edit keeps its source's noise; an import with noise_from takes that take's)."""
    seen = set()
    while job_id and job_id not in seen:
        seen.add(job_id)
        job = (client.record(job_id) or {}).get("job", {})
        if job.get("noise") == "invert":
            return True
        job_id = job.get("noise_from") if job.get("kind") == "import" else job.get("source")
    return False


def _step(steps, name, **args):
    """A chain's step: an ordinary call of the tool (checked as any call; not traced, the chain is), listed in `steps`
    with its arguments and its job and status, or its files and numbers. A step holds the harness's GPU (tools.GPU)
    while it runs, but one that waits on a worker's job (WAITING) leaves it to other calls meanwhile."""
    args = {k: v for k, v in args.items() if v is not None}
    with contextlib.nullcontext() if name in WAITING else T.GPU:
        with stage(f"step/{name}"):
            res = call(name, args)
    shown = ({k: res[k] for k in ("job", "status", "dir") if k in res} if "job" in res and "status" in res
             else {k: v for k, v in res.items() if k != "samples"})
    steps.append({"tool": name, "arguments": args, **shown})
    return res


def _checked(source, video, repair, query, phrase, region, n, shots=None, at=None, adjust=LATER_START, expect=None,
             visible_frames=None):
    """Check the requested appearance at three times, alone and against the source.
    Use expect when provided, otherwise phrase. Compare motion on the repair using
    the draft's region as a seed. Return the chain's own adjustment for missing
    motion or explain why the check could not run."""
    from freedirector.harness.verification import verify
    # Keep mask cells on the full latent clock. Only the observation interval is shortened.
    end = round((visible_frames or n) / verify.FPS, 3)
    if shots and visible_frames and visible_frames < n:
        shots = [[lo, min(hi, end)] for lo, hi in shots if lo < end]
    entry = {"kind": "replace", "query": query, "phrase": phrase, "time": [0.0, end],
             **({"expect": expect} if expect else {}), **({"shots": [list(s) for s in shots]} if shots else {}),
             **({"at": at} if at else {})}
    mask = {"file_spec": region}
    try:
        with T.GPU, stage("check_appearance"):
            check = T._checks_of(video, source, {"look": {"entry": entry, "boxes": T._boxes(mask, n),
                                                          "cells": T._mask_cells(mask)}},
                                 client.video(repair) if repair else video)["look"]
    except Exception as e:  # noqa: BLE001 (a check that cannot run leaves the try as it is)
        return {"not_checked": f"{type(e).__name__}: {e}"}
    if "adjust" in check.get("motion", {}):
        check["motion"]["adjust"] = adjust
    return check


def _seen(steps, video, query, shots=None, visible_frames=None):
    """How surely detect finds `query` in a composite: the lowest best-box score over the sampled frames that show it,
    and the share of the sampled frames (in `shots`) that show it."""
    interval = [0, (visible_frames - 1) / T.FPS] if visible_frames else None  # detect includes the end
    r = _step(steps, "detect", video=video, query=query, every=4, time=interval)
    s = [x for x in r["samples"] if not shots or any(a <= x["t"] <= b for a, b in shots)]
    scores = [x["boxes"][0][4] for x in s if x["boxes"]]
    return (round(min(scores), 3) if scores else 0.0), round(len(scores) / max(len(s), 1), 3)


def _repaired(steps, source, mask, prompt, start, seed, name, worker, timeout, bias=None, margin=None, hold=None):
    """A chain's repair of `mask` on `source`, its job: a repair redraws one stretch of time, so a mask in stretches
    more than tools.REPAIR_GAP_S apart is repaired a stretch at a time, each on the one before it (job <name>_t<k>
    for stretch k). One stretch takes no time, which would drop the latent frames at its ends (a stretch runs from
    the middle of its first to its last)."""
    spans = T._stretches(T._resolve(mask, source, False, []), source) or []
    spans = [[max(0.0, a - SPAN_PAD_S), b + SPAN_PAD_S] for a, b in spans] if len(spans) > 1 else [None]
    job = source
    for k, span in enumerate(spans):
        job = _step(steps, "repair", source=job, start=start, mask=mask, prompt=prompt, region_bias=bias,
                    margin=margin, renoise_seed=seed or None, keep_audio=True, time=span, worker=worker, hold=hold,
                    timeout=timeout, id=(f"{name}_t{k}" if k else name) if name else None)["job"]
    return job


@tool("restyle_by_draft", "act", """
For a change of colour alone use finish=tint. It composites the protected paint over the original, with no
repair job or seed selection. With finish=refine the repair stays inside the same painted area. For either
mode, use source_rgb to isolate an old hue. Tracking uses the supplied query unchanged.
The default finish=redraw can change the outline. For a whole new object use finish=replace: `select` only
chooses the painted pixels, and the composite takes every pixel of the old instance.
A subject of a clip the model did not generate in a new look in its own place, in one call: draft_tint
paints it in `rgb` with its own shading (protect and leave as they are); import_video brings the draft in on the
source's canvas and noise (noise_from the source; a seed's noise when the source was imported by inversion, whose
noise draws the old subject back); repair re-renders its cells from step `start` under `prompt`, the
new `phrase` steered inside (region_bias `inside`, 0 outside) and the protected cells held, once per seed (0: the
import's own noise, others fresh noise in the region; a subject in stretches of time more than a second apart is
repaired a stretch at a time, each on the one before); composite sets each repair into the source on the subject's
pixels (`query` and `also` in the original, `new_query` in the edit), off `protect` and `leave`, with redraw's `select`.
By default, detect looks for `new_query` in each composite. The visual check compares the new look alone and beside
the source at three times (using `expect` or else `phrase`) and the subject's motion in the repair against the
source's. Tries that pass both checks rank first. With `verify=false`, `check` reports `not_checked` and a single
seed also skips detection after compositing. With multiple seeds, detect still runs to rank tries by the product
of the lowest detection score, the share of frames showing the subject and the overlap of the new outline with
the old. The import's working tail is excluded from detection, overlap and visual checks.
Each step is a call of its tool, listed in `calls` with its job. A program records this one call, and
its replay re-issues it and finds the jobs cached. Its jobs are <id>_draft and
<id>_k<start> (_n<seed> for a later seed, _t<k> for stretch k, each a render), or each id from its content without
`id`. With `at`, only the instance holding each point is painted and set in; with `cast` (the cast tool's masks of
its reflection) the reflection is painted with it, repaired and set in too. Returns the draft and its region,
`guards` and `warnings` when provided by draft_tint, each try (its repair job, composite and checks), `take`
(the chosen composite, an mp4 without sound), `take_job` (its repair or null for tint) and its `check`.""", dict(
    source={**S.JOB, "description": "the take or imported clip"},
    query={"type": "string", "description": "the subject as it is, e.g. \"white robe\""},
    rgb={**S.RGB, "description": "the draft's colour, rgb in 0..1"},
    source_rgb=L.SOURCE_RGB,
    source_near={"type": "boolean", "description": "source_rgb is a colour word's value: where its hue selects little "
                 "of the surface, draft_tint paints its dominant colour class (default false)"},
    prompt={"type": "string", "description": "the source's caption with only the subject's words rewritten"},
    phrase={"type": "string", "description": "the new subject in the prompt's words, steered into its region"},
    expect={**EXPECT, "description": f"the new subject in words one sees, {EXPECT['description']}"},
    new_query={"type": "string", "description": "the new subject as the detector finds it in the edit (default "
               "phrase)"},
    select={**SELECT, "description": "which of the subject's pixels are painted, and taken with redraw (default "
            "dominant)"},
    finish={"type": "string", "enum": ["tint", "refine", "redraw", "replace"], "description": "tint for colour only "
            "(0 NFE), refine for a repair within the painted area, redraw for a new outline (default), replace for "
            "a new object set in over the complete old instance"},
    flatten={"type": "number", "minimum": 0, "maximum": 1, "description": "how far a patterned surface is evened out "
             "(default 0)"},
    protect={**S.QUERIES, "description": "detector queries of what stands in front of the subject"},
    leave=LEAVE,
    guard={"type": "string", "enum": list(GUARDS), "description": "the cells the repair keeps for a protected object, "
           "as draft_tint's (default wide)"},
    also={**S.QUERIES, "description": "things of the old subject outside its outline, taken with it (a bell, a "
          "leash)"},
    start={**S.STEP, "description": "the step the repair starts from (default 4: the draft fixes pose and shape; 3 "
           "lets the model reshape more and takes a new look more surely, 5 keeps more of the subject's own pose, "
           "motion and detail)"},
    dilate={"type": "integer", "minimum": 0, "description": "cells the repair's region is grown by (default 1; 2 from "
            "step 3 or earlier, where a new head needs room past the old outline)"},
    inside={"type": "number", "description": "the phrase's push inside the region (default 2)"},
    seeds={**SEEDS, "description": "the tries: 0 the import's own noise, others fresh noise in the region (default "
           "[0])"},
    verify={"type": "boolean", "description": "check each try's appearance and motion (default true). With false, "
            "detect runs after compositing only to rank multiple seeds."},
    all={"type": "boolean", "description": "every instance of the query (default: the surest)"},
    cast={"type": "string", "description": "the subject's reflection in water or on a floor (the cast tool's masks, "
          "kind reflection): painted with it, in the repair's region, and set in with it"},
    box=BOX, at=AT, shots=SHOTS, id=CHAIN_ID, **CHAIN), required=["source", "query", "rgb", "prompt", "phrase"])
def restyle_by_draft(source, query, rgb, prompt, phrase, new_query=None, select="dominant", flatten=0.0, protect=None,
                     leave=None, guard="wide", also=None, start=4, dilate=None, inside=2.0, seeds=(0,), all=False,
                     box=None, shots=None, id=None, worker=None, timeout=3600, at=None, cast=None, expect=None,
                     dry_run=False, *, verify=True, finish="redraw", source_rgb=None, source_near=False):
    paint = finish == "tint"
    if not paint:                   # the tint renders nothing under the prompt (a sail's recolour was refused for its words)
        T._check_phrases(prompt, [phrase])
    L.check_point_timing(TOOLS["restyle_by_draft"].parameters["properties"],
                         dict(source=source, shots=shots, at=at))
    fixed = finish in ("tint", "refine")
    if source_rgb is not None:
        if not fixed:
            raise ToolError("Use finish=tint or refine with source_rgb to preserve the selected surface.")
        L.check_source_rgb(source_rgb, select)
    if fixed and also:
        raise ToolError("Omit also to keep the painted outline or use finish=redraw to include other objects.")
    if paint and tuple(seeds) != (0,):
        raise ToolError("Omit seeds for a tint or use finish=refine to render candidates.")
    names = [f"{id}_k{start}" + (f"_n{s}" if s else "") for s in seeds] if id else [None] * len(seeds)
    detect = verify or len(seeds) > 1
    if dry_run:
        if paint:
            return dict(dry_run=True, jobs=[], steps=["draft_tint", "composite"] + (["detect"] if verify else []))
        per_seed = ["repair", "composite"] + (["detect"] if detect else [])
        return {"dry_run": True, "jobs": [f"{id}_draft"] + names if id else "each id from its job's content",
                "steps": ["draft_tint", "import_video"] + per_seed * len(seeds),
                "stretches": f"a subject in several stretches of time (more than {T.REPAIR_GAP_S:g} s apart) is "
                             "repaired once a stretch, each repair a render on the one before: job <name>_t<k> for "
                             "stretch k"}
    steps, new_query = [], new_query or phrase
    d = _step(steps, "draft_tint", source=source, query=query, rgb=rgb, select=select, flatten=flatten,
              protect=protect, leave=leave, guard=guard, all=all, box=box, shots=shots, cast=cast,
              source_rgb=source_rgb, source_near=True if source_near and source_rgb is not None else None,
              at=at or None, fixed_outline=True if fixed else None)
    w, h, n = T._canvas(source)
    if not paint:
        nf = None if _inverted(source) else source
        imp = _step(steps, "import_video", path=d["draft"], prompt=prompt, frames=n, width=w, height=h,
                    noise_from=nf, audio_from=source if nf is None else None, id=f"{id}_draft" if id else None,
                    worker=worker, timeout=timeout)["job"]
        mask = dict(d["region"], feather=1)
        dilate = (2 if start <= 3 else 1) if dilate is None else dilate
        if dilate:
            mask["dilate"] = dilate
        if d.get("guard"):
            mask["protect"] = d["guard"]
        bias = [{"phrase": phrase, "region": d["region"], "inside": inside, "outside": 0.0}]
    if fixed:
        # A saved draft over a base is confined to that draft's support, including its guards.
        placement = dict(masks=d["masks"], base_video=source, grow=2)
    else:
        # A replacement takes the whole old instance: a colour cut there would leave old parts beside the new one.
        subject = {"take": [query] + list(also or []), "take_edit": [new_query], "leave": leave,
                   "select": select if finish == "redraw" else None, "at": at, "cast": [cast] if cast else None}
        placement = dict(subjects=[{k: v for k, v in subject.items() if v}], keep=protect, all=all, shots=shots)
    tries = []
    for s, name in zip(seeds, names):
        job = None if paint else _repaired(steps, imp, mask, prompt, start, s, name, worker, timeout, bias)
        c = _step(steps, "composite", edited=job or d["draft"], original=source, **placement)
        trial = {"job": job, "seed": None if paint else s, "video": c["video"], "edit_share": c["edit_share"]}
        if detect:
            trial["score_min"], trial["shown"] = _seen(steps, c["video"], new_query, shots, d.get("visible_frames"))
        if verify:
            if not fixed:
                trial.update(overlap=c.get("overlap", 1.0), overlap_min=c.get("overlap_min", 1.0))
            trial["check"] = _checked(source, c["video"], job, query, phrase, d["region"], n, shots, at,
                                      adjust="Inspect the surface track." if paint else LATER_START, expect=expect,
                                      visible_frames=d.get("visible_frames"))
        else:
            trial.update({k: c[k] for k in ("overlap", "overlap_min", "overlap_min_frame") if k in c})
            trial["check"] = {"not_checked": "verify=false"}
        tries.append(trial)
    best = tries[0]
    if len(tries) > 1:
        best = max(tries, key=lambda t: (t["check"].get("met") is True,
                                         t["score_min"] * t["shown"] * t.get("overlap", 1.0), -t["seed"]))
    return {"source": source, "draft": d["draft"], "region": d["region"], "guard": d.get("guard"),
            **{k: d[k] for k in ("guards", "warnings") if k in d},
            "source_hues": d.get("source_hues", []),
            "subject_share": d["subject_share"], "tries": tries, "take": best["video"], "take_job": best["job"],
            "check": best["check"], "calls": steps}


def _subject(query, at=None, shots=None, protect=None):
    """A subject tracked by SAM 3.1 in each shot (from each of its points there, else the detector's surest box), on
    the latent grid and grown a cell: the mask spec of restyle_by_repair's and remove_by_repair's region. With
    `protect`, those objects (each followed by SAM 3.1, the subject's own spared) are out of its cells and their
    guard joins its protect."""
    leaves = []
    windows = [list(s) for s in shots] if shots else [None]
    for w, mine in zip(windows, L._shot_points(at, shots)):
        leaf = {"query": query, "track": True, "grid": "latent", "dilate": 1, **({"within": w} if w else {}),
                **({"protect": list(protect)} if protect else {})}
        leaves += [{"detector": {**leaf, "near": p}} for p in mine] or [{"detector": leaf}]
    return leaves[0] if len(leaves) == 1 else {"union": leaves}


def first_pass(args):
    """The step a restyle_by_repair call's first pass starts from."""
    return _passes(args.get("change") or "replace", args.get("start"), args.get("inside"), args.get("rgb"), args.get("room"))[0][0]


def _boxed(subject):
    """A subject's mask spec as each latent frame's box round it, with the frames beside it, grown FRESH's room."""
    if "union" in subject:
        return {"union": [_boxed(leaf) for leaf in subject["union"]]}
    return {**subject, "bbox": True, "dilate": FRESH["room"], "temporal": 1}


def _passes(change, start=None, inside=None, rgb=None, room=False):
    """restyle_by_repair's passes [(step, push)]: one from noise (step 0), else the first and FINISH after it."""
    if start is None:
        start = 0 if room else PAINTED if rgb and change == "replace" else FIRST[change]
    if start == 0:
        return [(0, FRESH["inside"] if inside is None else inside)]
    first = (start, 4.0 if inside is None else inside)
    return [first, FINISH] if start < FINISH[0] else [first]


def _pixel_track(px):
    """Freeze an already measured mask for composite.tracks; do not run the detector again."""
    from freedirector.vision import regions
    # Stored composite previews pin tracked pixels under the same root as make_mask.
    name = f"surface_{T._digest([px.shape, L._mark(px)], 20)}.npz"
    path = T._writable(os.path.join(client.OUT, "masks", name))
    with client.atomic_output(path) as temp:
        regions.save_pixels(temp, px)
    return path


def _surface_track(made, shape):
    """The tracked pixels of _subject, before spatial/temporal pooling. Never use a partial union."""
    if made.get("tracked_pixels"):
        return made["tracked_pixels"]
    leaves = made.get("spec", {}).get("union")
    if not leaves:
        return None
    import numpy as np
    from freedirector.vision import regions

    # make_mask only exposes a single detector's sidecar. For multiple points/shots, regions.make
    # saved one beside each resolved detector leaf, not beside the frozen union.
    whole = np.zeros(shape, bool)
    for leaf in leaves:
        grid = leaf.get("latent_file")
        if not grid or not os.path.isfile(path := grid[:-3] + "_px.npz"):
            return None
        px = regions.load_pixels(path)
        if px.shape != shape:
            raise ToolError("A measured surface track does not match the source grid.")
        whole |= px
    return _pixel_track(whole) if whole.any() else None


def _held_parts(source, query, protect, at=None, shots=None, *, pixel_guards=None):
    """Build a latent_file mask for tracked protected parts, or None if none are found.
    Exclude detections that cover the whole subject. Include every touched cell and
    expand it by the wide guard radius to keep the part's edges out of the edit."""
    frames, key = L._frames(source)
    parts = L._union(key, frames, protect, shots=shots, subject=L._pixels(key, frames, query, shots=shots, at=at))
    if not parts.any():
        return None
    if pixel_guards is not None:
        pixel_guards.append(_pixel_track(parts))
    return L._to_latent(parts, f"held_{T._slug(source)}_{T._digest([key, query, list(protect), at, shots], 8)}",
                      *GUARDS["wide"])


def _surface_front(source, tracks, leave, shots, warnings):
    """Only a visible intersection needs restoring: the rest is already outside the strict composite."""
    from freedirector.harness.composition import compositing
    frames, key = L._frames(source)
    subject, _ = compositing.read_tracks(tracks, frames.shape[:3])
    view = L._visible_view(source, subject.shape)
    matched = []

    def report(role, query, px):
        if not px[view].any():
            warnings.append(f"The {role} query {query!r} protected no visible pixels. Check its track.")
        elif (subject[view] & px[view]).any():
            matched.append(query)

    # The same all-instance queries that the foreground paste would run, including shot gaps.
    front = L._union(key, frames, leave, shots=shots, report=report)
    return matched, _pixel_track(front) if matched else None


@tool("restyle_by_repair", "act", """
A subject of a clip or a take made into something else in its own place, in one call: another animal or object (`change`
replace), a person's costume or character, a new surface or material of the same thing (restyle). make_mask follows the
subject (SAM 3.1, tracked in each shot from its points, on the latent grid, grown a cell); repair draws it anew there under
`prompt` with `phrase` steered in, and every cell outside is shown to the model clean (repair's hold), so that it joins its
surroundings and they stay the source's. Three ways:

- from noise (`start` 0, a replacement's default): one pass, nothing of the old one under it, so that no part, surface or
  colour of it can stay. The new object takes the old one's place, size, light and path, and its neighbours stay. Say the new
  object in `prompt` with no word left of the old one's shape or parts (reword_edit's anew): a clock said to be
  "fabric-covered, dome-shaped" after the speaker it replaced had a fabric dome behind it in five takes of five.
- with `room`: the same in the box round it, for an object whose own outline the old one's cannot hold (a boot for a
  low shoe, an upright bottle for a wide cup). What else the box shows is drawn again too, so it may change.
- over the old one (`start` 1 or later, a new surface's default): two passes, the second from step 5 at +7. With `rgb` the
  subject is first painted in that colour with its own shading (draft_tint) and imported on the source's noise. It keeps the
  old one's outline, stance and moves most closely, and the likest of its details.

Drawing from noise produces clean replacements without old-object ghosts while preserving surrounding pixels. A subject in stretches of time more than a second apart is repaired a stretch at
a time, each on the one before. `look` is what Qwen3-VL answers of the last pass beside the source (check_edit's questions for
this `change`, asked about `words`, the old subject, and `expect`, else `phrase`): it finds faults and proves no success, so
look at the video, its motion too. Each step is a call of its tool, listed in `calls` with its job: a program records this
one call, and its replay re-issues it and finds the jobs cached. Its jobs are <id>_paint (with `rgb`), <id>_p1 and <id>_p2
(_t<k> for stretch k, each a render), or each id from its content without `id`. With `at`, only the instance holding each
point is redrawn. With `protect`, each instance of what it names is tracked too (not in the frames where it is the subject
itself), and every latent cell it touches and one more round it are held as they are, out of the region: ["face"] keeps the
face of a person whose garment is redrawn. `leave` names what stands before
the subject (a ladder leaning on a hut): it is not painted, and its pixels are restored onto the finished output before `look` runs. Returns the subject's `region`, with `protect` the cells held
(`held`, null where none is found), with `rgb` the painted `draft`, each pass's job (`passes`), `take_job` (the last, a take
to edit further), `take` (the foreground-restored mp4 when `leave` is given) and its `look`.""", dict(
    source={**S.JOB, "description": "the take or imported clip"},
    query={"type": "string", "description": "the subject as the detector finds it, e.g. \"man\""},
    prompt={"type": "string", "description": "the source's caption with the subject's words rewritten to say its new "
            "look in full"},
    phrase={"type": "string", "description": "the new look in the prompt's words, steered into the subject"},
    change={"type": "string", "enum": list(FIRST), "description": "what it becomes: another object or character (replace, "
            "default), or itself with a new surface (restyle) or colour (recolor): its first step and what its look asks"},
    words={"type": "string", "minLength": 1, "description": "the subject as a person says it (\"white speaker\"), for the "
           "look (default query)"},
    expect={**EXPECT, "description": f"the new look in words one sees, {EXPECT['description']}"},
    rgb={**S.RGB, "description": "the new look's main colour, rgb in 0..1: the subject is painted in it first and drawn over "
         "(default no paint; not from noise)"},
    select={**SELECT, "description": "which of its pixels are painted (default all: nothing of the old one left)"},
    flatten={"type": "number", "minimum": 0, "maximum": 1, "description": f"how far the old surface is evened out in the "
             f"paint (default {EVEN}: its form stays, its details go; 0 keeps every fold and highlight)"},
    start={**S.STEP, "description": f"the first pass's step: 0 from noise (a replacement's default), later over the old one "
           f"(default {FIRST['restyle']} for a new surface or colour, {PAINTED} for a replacement painted with rgb): a later "
           "one keeps more of its outline, detail and moves and less of the look"},
    inside={"type": "number", "description": f"the first pass's push inside the subject (default {FRESH['inside']:g} from "
            "noise, else 4; 7 draws the new look in harder)"},
    protect={**S.QUERIES, "description": "detector queries of the subject's own parts held as they are (\"face\"), every "
             "cell they touch and one more round them (default none)"},
    leave={**S.QUERIES, "description": "detector queries of what stands before the subject, not painted (default none)"},
    room={"type": "boolean", "description": "from noise in the box round it, each latent frame's grown a cell, for a new "
          "outline (default false: in its own cells)"},
    seed={"type": "integer", "minimum": 0, "description": f"from noise, the noise it is drawn from (default {FRESH['seed']}): "
          "another draws another one"},
    verify={"type": "boolean", "description": "check the rendered output beside the source (default true)"},
    at=AT, shots=SHOTS, id=CHAIN_ID, **CHAIN), required=["source", "query", "prompt", "phrase"])
def restyle_by_repair(source, query, prompt, phrase, start=None, inside=None, protect=None, at=None, shots=None,
                      id=None, expect=None, worker=None, timeout=3600, dry_run=False, *, change="replace", words=None,
                      rgb=None, select="all", flatten=EVEN, leave=None, room=False, seed=None, verify=True):
    T._check_phrases(prompt, [phrase])
    passes = _passes(change, start, inside, rgb, room)
    fresh = passes[0][0] == 0
    if fresh and rgb or room and not fresh:
        raise ToolError("restyle_by_repair: " + ("rgb paints the old object to draw over it: give start 1 or later with it"
                                                 if rgb else "room draws from noise: give it without start"))
    if seed is not None and not fresh:
        raise ToolError("restyle_by_repair: seed is the noise a new object is drawn from: give start 0 or room with it")
    L.check_point_timing(TOOLS["restyle_by_repair"].parameters["properties"],
                         dict(source=source, shots=shots, at=at))
    # Only late same-object edits promise the old outline. An early start explicitly allows reshaping.
    surface = change in ("restyle", "recolor") and passes[0][0] >= FIRST[change]
    if dry_run:
        return {"dry_run": True, "jobs": [f"{id}_paint"] * bool(rgb) + [f"{id}_p{k}" for k in range(1, len(passes) + 1)]
                if id else "each id from its job's content",
                "steps": ["make_mask"] + ["draft_tint", "import_video"] * bool(rgb) + ["repair"] * len(passes)
                + (["composite"] * (1 + bool(leave)) if surface else ["finish_edit", "composite"] * bool(leave)),
                "stretches": f"a subject in several stretches of time (more than {T.REPAIR_GAP_S:g} s apart) is "
                             "repaired once a stretch, each repair a render on the one before: job <name>_t<k> for "
                             "stretch k"}
    steps, (w, h, n) = [], T._canvas(source)
    subject = _subject(query, at, shots)
    made = _step(steps, "make_mask", source=source, overlay=False, mask=_boxed(subject) if room else subject)
    region = made["file_spec"]
    track = _surface_track(made, (n, h, w)) if surface else None
    warns, pixel_guards = [], []
    if surface and not track:
        warns.append("No complete measured pixel outline. Check the repair's edges and nearby objects before export.")
    if track:
        try:
            import cv2  # noqa: F401 (optional for a repair without paint or foreground)
        except ImportError:
            track = None
            warns.append("OpenCV unavailable. The repair was not clipped to the source outline.")
    held = None
    if protect:
        with T.GPU:
            held = _held_parts(source, query, protect, at, shots, pixel_guards=pixel_guards if track else None)
    from freedirector.inference import sampler
    from freedirector.harness.verification import observations
    try:
        cv = sampler.canvas(w, h, n)
        expected_grid = (cv.latent_frames, *cv.latent_hw)
    except ValueError:
        expected_grid = None
    repair_support = observations.nominal_support_from_specs(region, held, expected_shape=expected_grid)
    job, noise, jobs, draft = source, 1 if _inverted(source) else None, [], None
    if fresh:
        noise = FRESH["seed"] if seed is None else seed
    if rgb:
        draft = _step(steps, "draft_tint", source=source, query=query, rgb=rgb, select=select, flatten=flatten, at=at or None,
                      shots=shots, protect=list(protect or []) + list(leave or []) or None)["draft"]
        nf = None if noise else source
        job = _step(steps, "import_video", path=draft, prompt=prompt, frames=n, width=w, height=h,
                    noise_from=nf, audio_from=source if nf is None else None, id=f"{id}_paint" if id else None,
                    worker=worker, timeout=timeout)["job"]
        noise = None                                # the painted clip's own is a seed's
    mask = dict(region, feather=1, **({"protect": held} if held else {}))
    for k, (step, push) in enumerate(passes, 1):
        bias = [{"phrase": phrase, "region": region, "inside": push, "outside": 0.0,
                 "steps": list(range(step, S.STEP["maximum"] + 1))}]
        job = _repaired(steps, job, mask, prompt, step, noise, f"{id}_p{k}" if id else None, worker, timeout, bias,
                        hold="clean")
        jobs.append(job)
    restored, pre_overlay, restored_front = None, None, []
    held_front = list(leave or ())
    if track:
        # A pooled, dilated cell can span a hole, a moving edge or the next shot. Keep its context
        # for both repair passes, but clip the final feather to the original frame's actual pixels.
        tracks = {"take": track, **({"keep": pixel_guards} if pixel_guards else {})}
        restored = _step(steps, "composite", original=source, edited=job, tracks=tracks, grow=2)["video"]
        if held_front:
            try:
                with T.GPU:
                    matched, front_track = _surface_front(source, tracks, held_front, shots, warns)
                if front_track:
                    # Render both alternatives from the same job, without a second lossy encode.
                    guarded = dict(tracks, keep=[*pixel_guards, front_track])
                    front = _step(steps, "composite", original=source, edited=job, tracks=guarded, grow=2)
                    pre_overlay, restored = restored, front["video"]
                    tracks = guarded
                    restored_front = matched
            except ToolError as error:
                warns.append(f"{', '.join(held_front)} not set back in front: {error}")
    elif held_front:
        finished = _step(steps, "finish_edit", original=source, edited=job)
        restored = pre_overlay = finished["video"]
        try:
            front = _step(steps, "composite", original=source, edited=source, base_video=restored,
                          take=held_front, all=True, shots=shots)
            if front.get("video"):
                restored = front["video"]
                restored_front = list(held_front)
            elif front.get("error"):
                warns.append(f"{', '.join(held_front)} not set back in front: {front['error']}")
        except ToolError as error:
            warns.append(f"{', '.join(held_front)} not set back in front: {error}")
    look = None
    if verify:
        with T.GPU, stage("check_edit"):
            if track:
                from freedirector.harness.composition import compositing
                where, _ = compositing.read_tracks({"take": track}, (n, h, w))
            else:
                frames, key = L._frames(source)
                where = L._pixels(key, frames, query, shots=shots, at=at)
            look = looked(source, restored or client.video(job), [where], change, words or query, expect or phrase,
                          beside=change == "replace")
    return {"source": source, "region": region, **({"held": held} if protect else {}), **({"draft": draft} if rgb else {}),
            "passes": jobs, "take_job": job, **({"take": restored} if restored else {}),
            **({"surface_tracks": tracks} if track else {}),
            **({"restored_front": restored_front, "pre_overlay": pre_overlay} if restored_front else {}),
            **({"warnings": warns} if warns else {}), "repair_support": repair_support,
            **({"look": look} if look is not None else {}), "calls": steps}


def _held_out(steps, source, query, at, shots, protect):
    """remove_by_repair's mask (_subject) with `protect`'s objects held out of it: all the words, then each alone, the
    first whose guard holds a cell and leaves the subject at least HELD_MOST of its own cells (a protect that takes
    the subject's cells would leave part of it in the clip); else none. Returns (the mask spec, the words held, the
    share of its own cells kept)."""
    alone = _step(steps, "make_mask", source=source, mask=_subject(query, at, shots), overlay=False)
    own = (alone.get("coverage") or {}).get("mean") or 0.0
    tries = [list(protect)] + ([[w] for w in protect] if len(protect) > 1 else []) if protect and own else []
    for words in tries:
        made = _step(steps, "make_mask", source=source, mask=_subject(query, at, shots, words), overlay=False)
        guard, kept = made["file_spec"].get("protect"), ((made.get("coverage") or {}).get("mean") or 0.0) / own
        if guard and kept >= HELD_MOST and \
                (_step(steps, "make_mask", source=source, mask=guard, overlay=False).get("coverage") or {}).get("mean"):
            return made["file_spec"], words, round(kept, 3)
    return alone["file_spec"], [], 1.0


def _gone(source, video, query, at, shots, n):
    """remove_by_repair's check (verify.check_remove): the instance followed from its points in the source through
    its shot, gone when seen in at most verify.GONE_AT_MOST of the samples; why, when it cannot run."""
    from freedirector.harness.verification import verify
    if not at:
        return {"check": "gone", "met": None, "not_checked": "no points (at): the check follows the instance from them"}
    entry = {"kind": "remove", "query": query, "at": at, "time": [0.0, round(n / verify.FPS, 3)],
             **({"shots": [list(s) for s in shots]} if shots else {})}
    try:
        # The last working chunk may contain repeated context frames which
        # export_video cannot select. Shot ends are exclusive; a bare `time`
        # end is inclusive. Use explicit shots so a pin in padding cannot
        # silently count as a sample from the visible clip.
        rec = client.record(source) or {}
        spec, tail = rec.get("job", {}), rec.get("tail_frames")
        if (spec.get("kind") == "import" and spec.get("id") == source
                and not (spec.get("noise_from") or spec.get("audio_from"))
                and type(tail) is int and 0 < tail < n and rec.get("canvas", [])[-1:] == [n]):
            end = (n - tail) / verify.FPS
            visible = [[a, min(b, end)] for a, b in (shots or [[0., end]]) if round(a * verify.FPS) < n - tail]
            if not visible:
                return {"check": "gone", "met": None, "not_checked": "no visible frames in selected shots"}
            entry.update(time=[0., end], shots=visible)
        with T.GPU:
            return dict(T._checks_of(video, source, {"gone": {"entry": entry}})["gone"])
    except Exception as e:  # noqa: BLE001 (a check that cannot run leaves the take as it is)
        return {"check": "gone", "met": None, "not_checked": f"{type(e).__name__}: {e}"}


def _shadow_left(steps, source, query, at, shots, job, n, h, w):
    """The object's shadow in the source (the cast tool) and the share of it outside what the repair redrew
    (`cast_left`); why, when the cast tool cannot run (no OpenCV, no object found)."""
    try:
        found = _step(steps, "cast", source=source, query=query, kind="shadow", camera="auto", shots=shots,
                      **({"at": at} if at else {}))
    except (ToolError, RuntimeError) as e:
        return {"not_checked": f"{type(e).__name__}: {e}"}
    px, redrawn = L._cast_of(found["masks"], n, h, w), L._rendered(job, source, n, h, w)
    left = px & ~(redrawn > 0.5) if redrawn is not None else px
    return {"masks": found["masks"], "overlay": found["overlay"], "cast_share": found["cast_share"],
            "cast_left": round(float(left.sum() / max(px.sum(), 1)), 3)}


def _behind_seen(steps, source, query, at, shots):
    """The share of the object's hole some other frame shows (layer_remove's behind_seen, camera auto), what
    remove_by_layers' plates would fill it from; why, when layer_remove cannot run (no OpenCV)."""
    try:
        return _step(steps, "layer_remove", source=source, query=query, camera="auto", shots=shots,
                     **({"at": at} if at else {}))["behind_seen"]
    except (ToolError, RuntimeError) as e:
        return f"not measured: {type(e).__name__}: {e}"


@tool("remove_by_repair", "act", f"""
An object taken out of a clip or a take by redrawing its place on its own latent (an alternative to remove_by_layers
when the background is never revealed), in one call. make_mask follows it (SAM 3.1, tracked in each shot from its points, on the latent
grid, grown a cell) with `protect`'s objects (each followed by SAM 3.1, its own instance spared) out of its cells and
held out of the repair's region, feather and band: all the words, then each alone, the first that holds a cell and
leaves it at least half its own cells (else none). repair redraws its cells from step `start` under `prompt` (the
scene without it, its words taken out, never a negation) with a one-cell margin band, on the source's own noise (a
source imported by inversion, whose noise draws the object back, gets a seed's), `pull`'s phrases drawn into its
place and `push`'s pushed out (region_bias +{REMOVE_PULL:g} and -{REMOVE_STEER:g} inside it, from `start` on); an object in stretches of time more
than a second apart is repaired a stretch at a time. finish_edit sets the source's own pixels back outside the edit.
`check`: the instance followed from its points in the source (`gone` when seen in at most a quarter of its shot's
samples; it cannot see something else drawn there); with `shadow`, the cast tool reads its shadow in the source and
`cast_left` is the share of it outside what was redrawn (more than {ladders.CAST_LEFT:.0%}: left); when it is still
seen, `behind_seen`, the share of its place other frames show (layer_remove's). Met when gone with no shadow left;
`adjust` names the next way: cast "shadow" (or the cast tool's masks) redraws a shadow left with it; a hole other
frames show at least {ladders.PLATES_SEEN:.0%} of goes to remove_by_layers, whose plates fill it from the clip
itself. The shadow and the share need OpenCV and are skipped without it. Each step is a call of its tool, listed in
`calls` with its job: a program records this one call, and its replay re-issues it and finds the jobs cached. Its
job is <id> (<id>_t<k> for stretch k, each a
render), or each id from its content without `id`. Returns `take` (the finished mp4: import_video brings it in to
edit further), `take_job` (the repair's), the `region` redrawn, the protect words `held` and the share of its own cells
`kept`, and `check`.""", dict(
    source={**S.JOB, "description": "the take or imported clip"},
    query={"type": "string", "description": "what to take out, in the detector's words, e.g. \"person\""},
    prompt={"type": "string", "description": "the scene without it: the source's caption with its words taken out, "
            "never a negation (reword_edit with fewer)"},
    protect={**S.QUERIES, "description": "detector queries of the objects next to it, held as they are (its own kind "
             "holds its look-alikes: each instance is followed, its own spared)"},
    pull={"type": "array", "items": {"type": "string"}, "description": "verbatim phrases for the exposed surface "
          "inside the hole. Keep neighboring objects and lettering in the scene description, not in pull: positive "
          "bias can duplicate them in the hole."},
    push={"type": "array", "items": {"type": "string"}, "description": "the prompt's phrases for people, animals and "
          "objects, pushed out of its place (hole_phrases' things; not its own words, which the prompt without it "
          "has not)"},
    start={**S.STEP, "description": "the step its place is redrawn from (default 1: from almost nothing; 2 keeps more "
           "of the clip's layout there, and of its own outline)"},
    shadow={"type": "boolean", "description": "read its shadow after the repair: how much of it is left (OpenCV)"},
    cast={"type": "string", "description": "what it throws, redrawn with it: shadow, reflection or all (the cast tool "
          "finds it first, one of the calls), or the cast tool's masks (npz)"},
    words={"type": "string", "description": "the object as a person says it, asked about in the look check (default query)"},
    at=AT, shots=SHOTS, id=CHAIN_ID, **CHAIN), required=["source", "query", "prompt"])
def remove_by_repair(source, query, prompt, protect=None, pull=None, push=None, start=1, shadow=False, cast=None,
                     at=None, shots=None, id=None, worker=None, timeout=3600, dry_run=False, *, words=None):
    T._check_phrases(prompt, (pull or []) + (push or []))
    L.check_point_timing(TOOLS["remove_by_repair"].parameters["properties"],
                         dict(source=source, shots=shots, at=at))
    if dry_run:
        return {"dry_run": True, "jobs": [id] if id else "each id from its job's content",
                "steps": ["make_mask"] + ["cast"] * (cast in KINDS) + ["repair", "finish_edit"]
                + ["cast"] * bool(shadow) + ["layer_remove, when it is still seen"],
                "stretches": f"an object in several stretches of time (more than {T.REPAIR_GAP_S:g} s apart) is "
                             "repaired once a stretch, each repair a render on the one before: job <id>_t<k> for "
                             "stretch k"}
    steps, (w, h, n) = [], T._canvas(source)
    area, held, kept = _held_out(steps, source, query, at, shots, protect or [])
    region = {k: v for k, v in area.items() if k not in ("feather", "protect")}
    if cast:
        masks = _step(steps, "cast", source=source, query=query, kind=cast, camera="auto", shots=shots,
                      **({"at": at} if at else {}))["masks"] if cast in KINDS else cast
        region = {"union": [region, L._to_latent(L._cast_of(masks, n, h, w), os.path.basename(masks)[:-4] + "_cells")]}
    steer = list(range(start, S.STEP["maximum"] + 1))
    bias = [{"phrase": p, "region": region, "inside": s, "outside": 0.0, "steps": steer}
            for words, s in ((pull or [], REMOVE_PULL), (push or [], -REMOVE_STEER)) for p in words]
    mask = {**region, "feather": 1, **({"protect": area["protect"]} if held else {})}
    job = _repaired(steps, source, mask, prompt, start, 1 if _inverted(source) else 0, id, worker, timeout,
                    bias or None, {"grow": 1, "weight": 1})
    take = _step(steps, "finish_edit", edited=job, original=source)["video"]
    check, adjust, left = _gone(source, take, query, at, shots, n), [], 0.0
    gone = check["met"]
    if shadow:
        check["shadow"] = _shadow_left(steps, source, query, at, shots, job, n, h, w)
        left = check["shadow"].get("cast_left") or 0.0
        if left > ladders.CAST_LEFT:
            adjust.append(f"its shadow is left ({left:.0%} of it outside what was redrawn): cast \"shadow\" (or "
                          f"the cast tool's masks, {check['shadow']['masks']}) redraws it with it")
    if gone is False:
        check["behind_seen"] = seen = _behind_seen(steps, source, query, at, shots)
        if isinstance(seen, float) and seen >= ladders.PLATES_SEEN:
            adjust.append(f"it is drawn back where other frames show {seen:.0%} of its place: remove_by_layers fills "
                          "it from them (its plates)")
        elif pull:
            adjust.append("Check the exposed surface against the adjoining edges. If nearby structures are repeated, "
                          "keep them in prompt but remove them from pull. Bias only the surface inside the gap; "
                          "changing shadow coverage alone cannot correct duplicated geometry.")
    look = None
    if os.path.isfile(take):
        try:
            with T.GPU, stage("check_edit"):
                frames, key = L._frames(source)
                look = looked(source, take, [L._pixels(key, frames, query, shots=shots, at=at)], "remove",
                              words or query, "", beside=False)
        except (ToolError, ImportError, OSError):
            look = None
    look_bad = isinstance(look, dict) and look.get("met") is False
    met = False if (gone is False or left > ladders.CAST_LEFT or look_bad) else (
        True if gone is True else None)
    check.update(gone=gone, met=met, **({"adjust": adjust} if adjust else {}))
    return {"source": source, "take": take, "take_job": job, "region": region, "held": held, "kept": kept,
            "check": check, **({"look": look} if look is not None else {}), "calls": steps}


_DRAFT_COVERAGE_WARN = re.compile(
    r"^(estimated \d+% of the hole has no matched background fill under this camera method)\b.*"
)


def _scope_repaired_warnings(warnings):
    out = []
    for w in warnings:
        if isinstance(w, str) and (m := _DRAFT_COVERAGE_WARN.match(w)):
            out.append(
                f"Pre-repair draft coverage ({m.group(1)}): this estimate and draft advice apply to the "
                "initial layer_remove draft (first), not a current unfilled hole in the selected take. "
                "Generated repair was applied to the unseen region (not a claim of visual success); "
                "inspect the selected take."
            )
        else:
            out.append(w)
    return out


@tool("remove_by_layers", "act", """
An object taken out of a clip the model did not generate by the clip's own layers, in one call: layer_remove fills its
place with what other frames show of it, and where no frame shows it the model draws the rest. For the drawing
import_video brings the draft in, repair redraws only the unseen region (layer_remove's `unknown_region`, a stretch of
time at a time) under `prompt` with every other cell shown clean (hold clean), and composite sets it into the draft on
those pixels. The words decide what is drawn there: `prompt` says what the place shows once it is empty (first what
the object rested on, "the plain empty grey asphalt road", then what goes on behind it; a phrase left out comes back as
something new), `place` is that phrase, pulled into the region, and `push` the phrases of things elsewhere in the
picture, pushed out of it. A place at least SEEN shown by other frames is not drawn unless `draw` is true; with `draw`
false nothing is (0 NFE). With `words` (the object, as a person says it) each drawing is looked at by Qwen3-VL for the
object and for anything new in its place; the next of `seeds` is drawn only when it sees one, and the better take is
kept (`look` in `drawings`). Without `words` every seed is drawn and the first is the take.
With `cast` shadow, reflection or all, the cast tool finds what the object throws first (one of the calls: look at its
`overlay`; its camera static or auto as given, else moving), and layer_remove takes it out with the object (a shadow
lifted in place or filled: `shadow`). `protect` is for what stands in FRONT of the object: holding a neighbour behind or
beside it hides its place in other frames (only foreground occluders should be listed). Both steps use the same `pick`, `also` and `others`. With
instance selection, inspect `subject` for tracking gaps. Each step is a call of its tool, listed in `calls` with its
job: a program records this one call, and its replay re-issues it and finds the jobs cached. Its jobs are <id>_draft and
<id>_draft_k<start> (_n<seed>; _t<k> for stretch k), or each id from its content without `id`. With `at`, only the
instance holding each point is taken. Returns `take` (the clip without the object, an mp4 of the canvas), the masks
(composite's masks), the plate, each drawing tried, `unresolved` when something no frame shows was left as layer_remove
fills it (the share of the hole, the masks npz with its `unknown` pixels, and the `unknown_region` a drawing would
take; null otherwise), and layer_remove's `shots` (its pieces), `behind_seen` (estimated share of the hole matched by
this camera method, not visual proof), `unknown_share` (the unmatched rest's share of the frames), `warnings`, the camera of each shot and how far it moved
(`camera`, `travel_px`, `misfit_share`), the shares carried with the object and lifted in place, and with a cast kind
the cast tool's masks, overlay and shares (`cast`).""", dict(
    source={**S.JOB, "description": "the take or imported clip"},
    query={"type": "string", "description": "what to take out, e.g. \"person\" (every instance)"},
    prompt={"type": "string", "description": "the scene without the object, in H3's form, with a sentence that says "
            "what its empty place shows (needed only when part of the background is in no frame)"},
    place={"anyOf": [{"type": "string", "minLength": 1}, {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}}],
           "description": "the prompt's own phrase for the empty place (\"the plain empty yellow cushion, with a window "
           "continuing behind it\"), pulled into what is drawn. A list says it once for each of `seeds`: the first is the "
           "prompt's, each other one stands in its stead in the prompt of its drawing"},
    push={**S.QUERIES, "description": "the prompt's phrases for things elsewhere in the picture, pushed out of it"},
    words={"type": "string", "minLength": 1, "description": "the object as a person says it (\"black cat\"): each "
           "drawing is then looked at for it and for anything new in its place, and the next seed drawn only when "
           "one is seen"},
    movers={**S.QUERIES, "description": "rigid objects passing behind the target. Use protect for foreground "
            "occluders. Check warnings for tracks that switch to the removal target."},
    box=BOX, at=AT, keep=KEEP,
    camera=CAMERA,
    context=CONTEXT,
    grow={"type": "integer", "minimum": 6, "description": "px the object's outline is grown by (default 12)"},
    feet={"type": "integer", "minimum": 0, "description": "px it is extended downwards (default 28; 0 for a hat)"},
    carried=CARRIED, protect=PROTECT, protect_mode=PROTECT_MODE, protect_frames=PROTECT_FRAMES, steady=STEADY,
    cast={"type": "string", "description": "what the object throws, taken out with it: shadow, reflection or all (the "
          "cast tool finds it on the object first, one of the calls; its overlay comes back to look at), or the cast "
          "tool's masks (npz) from a call of your own"},
    shadow=SHADOW,
    start={**S.STEP, "description": "the step the unseen region is drawn from (default 1)"},
    seeds={**SEEDS, "description": "the drawings: 0 the import's own noise, others fresh noise (default [0]; with "
           "`words`, each next one only where the one before fails its look)"},
    draw={"type": "boolean", "description": "draw what no frame shows with the model (default: when it is more than a "
          "sliver of the place). true: however little. false: never, 0 NFE, left as layer_remove fills it and named "
          "in `unresolved`"},
    shots=SHOTS, id=CHAIN_ID, **REMOVAL_SUBJECT, **REMOVAL_MOTION, **CHAIN), required=["source", "query"])
def remove_by_layers(source, query, prompt=None, movers=None, box=None, camera="static", context=None, grow=12, feet=28,
                     start=1, seeds=None, shots=None, id=None, worker=None, timeout=3600, at=None, keep=None,
                     carried=None, protect=None, steady=None, cast=None, shadow=None, dry_run=False, *,
                     pick=None, also=None, others=None, flow=None, parts=None, reach=None, aligned=None,
                     protect_mode=None, protect_frames=None, draw=None, place=None, push=None, words=None):
    L._one_cut(shots, context)
    L._check_foreground(camera, protect, protect_mode, protect_frames)
    L._check_at_keep(at, keep)
    L.check_point_timing(TOOLS["remove_by_layers"].parameters["properties"],
                         dict(source=source, shots=shots, at=at, keep=keep, context=context))
    places = [place] if isinstance(place, str) else place or [None]
    T._check_phrases(prompt or "", [p for p in places[:1] if p] + (push or []))
    if dry_run:
        return {"dry_run": True, "steps": ["cast"] * (cast in KINDS) + ["layer_remove"] + [
            "where no frame shows its place: import_video of the draft, repair of its unknown region and composite, "
            "once per seed"] * (draw is not False)}
    steps, found, given_cast, broad = [], None, cast, None
    subject = dict(source=source, query=query, box=box, feet=feet, shots=shots, at=at, keep=keep,
                   pick=pick, also=also, others=others)
    if cast in KINDS:                                       # its shadow or reflection, as layer_remove will take it
        found = _step(steps, "cast", **subject, kind=cast, all=True,
                      camera=camera if camera in ("static", "auto") else "moving")
        cast = found["masks"]
        if found["cast_vs_subject"] > CAST_MOST:
            broad = (f"what was found as its {given_cast} is {found['cast_vs_subject']} times its own size, so what it "
                     f"stands on rather than what it casts, and is left as it is (look at {found['overlay']}; cast "
                     f"{cast!r} takes it all the same)")
            found = cast = None
    first = _step(steps, "layer_remove", **subject, movers=movers, camera=camera, context=context, grow=grow,
                  flow=flow, parts=parts, reach=reach, aligned=aligned, carried=carried, protect=protect,
                  protect_mode=protect_mode, protect_frames=protect_frames, steady=steady, cast=cast, shadow=shadow)
    res = {"source": source, "first": first["draft"], "take": first["draft"], "masks": first["masks"],
           "plate": first["plate"], "unknown_share": first["unknown_share"], "unresolved": None,
           **{k: first[k] for k in ("behind_seen", "shots", "warnings", "camera", "travel_px", "misfit_share",
                                    "carried_share", "lifted_share", "subject", "foreground") if first.get(k) is not None},
           **({"cast": {k: found[k] for k in ("masks", "overlay", "cast_share", "cast_vs_subject", "frames_with_cast")}}
              if found else {})}
    if broad:
        res["warnings"] = [*res.get("warnings", ()), broad]
    draft, region, unseen = first["draft"], first.get("unknown_region"), first.get("unknown_masks")
    res["has_unseen_region"] = bool(region)
    def look(video):
        """The take beside the original: the object's place."""
        return looked(source, video, [_mask(first["masks"], "hole")], "remove", words,
                      filled=video == draft and first["behind_seen"] < SEEN) if words else None

    left = {"unresolved": {"share_of_hole": round(1 - first["behind_seen"], 4), "unknown_share": first["unknown_share"],
                           "masks": first["masks"], **({"unknown_region": region, "unknown_masks": unseen} if region else {})}
            } if first["unknown_share"] > 0 else {}
    if not region or not (draw or draw is None and first["behind_seen"] < SEEN):
        if draw is True and not region:
            res["warnings"] = [*res.get("warnings", ()),
                               "draw=True had no unseen hole region on this layer; nothing drawn (0 NFE)"]
        seen = look(draft)
        return {**res, **left, **({"look": seen} if seen else {}), "calls": steps}
    if not prompt:
        partial = {k: first[k] for k in ("draft", "masks", "frames", "unknown_region", "unknown_masks", "camera",
                                         "behind_seen", "unknown_share", "warnings") if k in first}
        raise ToolError("part of the hole has no estimated background fill under this camera method: give prompt "
                        "(the scene without the object, saying what its empty place shows) to draw it, or pass "
                        "draw=false to keep the 0-NFE draft. Inspect partial.draft first (compare another camera "
                        "mode or retouch where clean same-shot pixels exist).", partial=dict(partial, source=source))
    w, h, n = T._canvas(source)
    imp = _step(steps, "import_video", path=draft, prompt=prompt, frames=n, width=w, height=h,
                audio_from=source, id=f"{id}_draft" if id else None, worker=worker, timeout=timeout)["job"]
    away = [dict(phrase=p, region=region, inside=-REMOVE_STEER, outside=0.0) for p in push or []]
    tried = []
    for k, s in enumerate(seeds or [0]):
        said = places[min(k, len(places) - 1)]
        text = re.sub(re.escape(places[0]), lambda _: said, prompt, flags=re.I) if said else prompt
        job = _repaired(steps, imp, dict(region, feather=1), text, start, s,
                        f"{id}_draft_k{start}" + (f"_n{s}" if s else "") if id else None, worker, timeout,
                        bias=away + [dict(phrase=said, region=region, inside=REMOVE_PULL, outside=0.0)] * bool(said) or None,
                        hold="clean")
        c = _step(steps, "composite", edited=job, original=imp, masks=unseen)
        tried.append({"job": job, "seed": s, "video": c["video"], **({"place": said} if len(places) > 1 else {})})
        seen = look(c["video"])
        if seen:
            tried[-1]["look"] = seen
        if not seen or seen["met"] is not False:
            break
    kept, *others = [t for t in tried if "look" in t] or tried[:1]
    for t in others:                    # the one with fewer defects, whatever its score
        kept = t if ladders.better(kept["look"], t["look"], 0.0) is t["look"] else kept
    res["drawings"] = tried
    if "look" in kept and kept["look"]["met"] is False and draw is None:
        fill = look(draft)              # nothing drawn can be better than something invented there
        tries = f"each of {len(tried)} drawings" if len(tried) > 1 else "the drawing"
        if ladders.better(kept["look"], fill, 0.0) is fill:
            return {**res, **left, "take": draft, "look": fill, "calls": steps, "warnings": [
                *res.get("warnings", ()), f"{tries} put something else there ({kept['look']['p']}), so what no frame "
                f"shows is left as the layers fill it, a blur of what is round it ({fill['p']}): look at it; other words "
                "for the place change it more than another seed"]}
    if res.get("warnings"):
        res["warnings"] = _scope_repaired_warnings(res["warnings"])
    if "look" in kept and kept["look"]["met"] is False:
        res["warnings"] = [*res.get("warnings", ()), f"what was drawn in its place still shows something else or the object "
                           f"itself ({kept['look']['p']}): look at it; other words for the place change it more than "
                           "another seed"]
    return {**res, "take": kept["video"], **({"look": kept["look"]} if "look" in kept else {}), "calls": steps}


def _mask(path, name):
    import numpy as np
    with np.load(path) as z:
        return z[name]


def _scoped_interval(t0, t1, interval):
    """Validate optional explicit [first, end) job-frame interval against [t0, t1). Returns (lo, hi, ok)."""
    if interval is None:
        return t0, t1, True
    if (isinstance(interval, (list, tuple)) and len(interval) == 2
            and all(type(v) is int for v in interval) and t0 <= interval[0] < interval[1] <= t1):
        return interval[0], interval[1], True
    return t0, t1, False


def looked(source, video, where, change, words, phrase=None, beside=False, filled=False, *, interval=None):
    """How a finished edit looks beside its original (verify.check_place, a removal's; verify.check_change): the two
    frames cut round the pixels of `where` (bool [frames, h, w], several joined) at a few of the moments they are shown
    in; why, when nothing can be asked. seen_at: the moments a sheet can show and their cuts; outline: the pixels of `where` there;
    changed_beside: the share of what lies just round it that changed; sharp: an emptied place's fine detail over its
    surroundings'. filled: a place whose unseen part was filled from what is round it, not drawn."""
    import json
    import numpy as np
    from PIL import Image
    from freedirector.runtime import servers
    from freedirector.codecs import viz
    from freedirector.harness.verification import observations, verify
    kind = "place" if change == "remove" else "change"
    before, after = L._frames(source)[0], viz.read_video(video)
    h_full, w_full = before.shape[1:3]
    unknown_view = False
    try:
        view = L._visible_view(source, before.shape[:3])
    except ToolError:
        unknown_view = True
        view = (slice(0, len(before)), slice(0, h_full), slice(0, w_full))
    if isinstance(view, tuple) and len(view) == 3:
        t_sl, y_sl, x_sl = view
    else:
        t_sl = view[0]
        y_sl = slice(0, h_full)
        x_sl = slice(0, w_full)
    t0 = 0 if t_sl.start is None else int(t_sl.start)
    t1 = len(before) if t_sl.stop is None else int(t_sl.stop)
    bad_interval = False
    if interval is not None and not unknown_view:
        t0, t1, ok = _scoped_interval(t0, t1, interval)
        bad_interval = not ok
    y0 = 0 if y_sl.start is None else int(y_sl.start)
    y1 = h_full if y_sl.stop is None else int(y_sl.stop)
    x0 = 0 if x_sl.start is None else int(x_sl.start)
    x1 = w_full if x_sl.stop is None else int(x_sl.stop)
    expected = max(0, t1 - t0)
    visible_box = (x0, y0, x1, y1)

    per_frame = []
    masks_shape_ok = (bool(where)
                      and all(isinstance(m, np.ndarray) and m.ndim == 3 and m.shape[1:] == (h_full, w_full)
                              for m in where))
    masks_binary_ok = (masks_shape_ok
                       and all(observations.is_binary_mask(m[t0:min(t1, len(m))]) for m in where))
    if unknown_view:
        stats = observations.unavailable("unknown_visible_correspondence", expected=expected, canvas=(w_full, h_full),
                                         visible_box=visible_box, frame_offset=t0)
        n = min(t1, len(before), len(after), *(len(m) for m in where)) if masks_binary_ok else 0
        where_arr = np.any([m[:n] for m in where], 0) if n > 0 else np.zeros((0, h_full, w_full), bool)
    elif bad_interval:
        stats = observations.unavailable("invalid_visible_interval", expected=0, canvas=(w_full, h_full),
                                         visible_box=visible_box, frame_offset=t0)
        where_arr = np.zeros((0, h_full, w_full), bool)
    elif not where:
        stats = observations.unavailable("missing_masks", expected=expected, canvas=(w_full, h_full),
                                         visible_box=visible_box, frame_offset=t0)
        where_arr = np.zeros((0, h_full, w_full), bool)
    elif not masks_shape_ok:
        stats = observations.unavailable("mask_shape_mismatch", expected=expected, canvas=(w_full, h_full),
                                         visible_box=visible_box, frame_offset=t0)
        where_arr = np.zeros((0, h_full, w_full), bool)
    elif not masks_binary_ok:
        stats = observations.unavailable("non_binary_mask", expected=expected, canvas=(w_full, h_full),
                                         visible_box=visible_box, frame_offset=t0)
        where_arr = np.zeros((0, h_full, w_full), bool)
    else:
        mask_end = min(t1, *(len(m) for m in where))
        where_arr = np.any([m[:mask_end] for m in where], 0) if mask_end > 0 else np.zeros((0, h_full, w_full), bool)
        stats = observations.measure(
            before[t0:t1], after[t0:t1], where_arr[t0:mask_end], expected, verify.CHANGED,
            visible_box=visible_box, frame_offset=t0, full_canvas=(w_full, h_full),
            per_frame_out=per_frame,
        )
        n = min(mask_end, len(before), len(after))
        where_arr = where_arr[:n]

    source_video = None
    if isinstance(source, str) and client.ID.fullmatch(source):
        try:
            cand = client.video(source)
            if isinstance(cand, str) and os.path.isfile(cand):
                source_video = cand
        except (ToolError, OSError):
            source_video = None
    prov = observations.build_provenance(source, source_video, video)
    if (prov.get("video_stamp") and prov.get("source_stamp")
            and (prov.get("source_input_stamp") if prov["source_input"] == "import_input"
                 else prov["source_input"] in ("fallback", "source_video"))):
        stats["provenance"] = prov
    if per_frame:
        try:
            receipt = T._writable(os.path.join(L._dir(), f"obs_{T._digest([video, t0, t1, visible_box], 10)}.json"))
            with open(receipt, "w") as fh:
                json.dump({**stats, "by_frame": per_frame}, fh)
            stats["receipt"] = receipt
        except OSError:
            pass

    shown, (h, w) = np.flatnonzero(where_arr.any((1, 2))), where_arr.shape[1:]
    if t0 > 0 and len(shown):
        shown = shown[shown >= t0]
    at = lambda moments: shown[np.round(np.array(moments) * (len(shown) - 1)).astype(int)] if len(shown) else ()
    moments = list(dict.fromkeys(map(int, at(SHEET_AT))))
    outline = T._writable(os.path.join(L._dir(), f"outline_{T._digest([video, moments], 10)}.npz"))
    np.savez_compressed(outline, frames=np.array(moments, int), outline=where_arr[moments])
    aligned_spatial = (before.ndim == 4 and after.ndim == 4 and before.shape[1:] == after.shape[1:]
                       and before.shape[3] == 3)
    sampled = (verify.beside(before, after, where_arr, at(np.linspace(0.05, 0.95, 7)), kind == "place")
               if aligned_spatial and len(shown) else {})
    seen = {"seen_at": [[i, list(map(int, verify.round_hole(where_arr[i], w, h)))] for i in moments],
            "outline": outline, **sampled, "observations": stats}
    no_change = bool(stats.get("complete") and stats.get("unequal_pixels") == 0)
    if no_change:
        seen["no_change"] = True
    if not servers.encoders():
        return {"check": kind, "met": False if no_change else None, "score": 0.0, "p": {}, **seen,
                "why": "Qwen3-VL runs on the encoder server, and none runs (freedirector up)"}
    if not aligned_spatial or not len(shown):
        return {"check": kind, "met": False if no_change else None, "score": 0.0, "p": {}, **seen,
                "why": "Unaligned or empty visible comparison cannot be cropped for visual check"}
    pairs = []
    for i in at(LOOK_AT[kind]):
        x0_c, y0_c, x1_c, y1_c = box = verify.round_hole(where_arr[i], w, h)
        pair = []
        for name, frames in (("before", before), ("after", after)):
            path = T._writable(os.path.join(L._dir(), f"{kind}_{T._digest([video, int(i), box], 10)}_{name}.png"))
            cut = Image.fromarray(np.asarray(frames[i][y0_c:y1_c, x0_c:x1_c]))
            if kind == "change":            # its details asked about at one size
                k = LOOK_PX / max(cut.size)
                cut = cut.resize((round(cut.width * k), round(cut.height * k)), Image.LANCZOS)
            cut.save(path)
            pair.append(path)
        pairs.append(pair)
    out = verify.check_place(T._judge_group, words, pairs, seen.get("sharp"), filled) if kind == "place" else \
        verify.check_change(T._judge_group, change, words, phrase, pairs, beside)
    if no_change:
        out = {**out, "met": False}
    elif not stats.get("complete") and out.get("met") is True:
        out = {**out, "met": None}
    return {**out, **seen, "pictures": pairs}
