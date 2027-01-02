# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Trajectory edits, branch controls and repair."""
import os
import re
from freedirector.harness import client
from freedirector.harness.rendering import kinds as K
from freedirector.harness import schema as S
from freedirector.harness.registry import ToolError, tool
from freedirector.harness import tools as T


# ---- act ----------------------------------------------------------------------------------------

MOVES = ("move", "mirror", "retime", "transform")


def _start(start, state_ops, reason):
    """The step a branch re-enters: by default 2 when a state op moves or mirrors a subject already there
    (by step 2 the layout is set), else 1 (the edit changes what is in a region); another needs a reason."""
    default = 2 if any(op["type"] in MOVES for op in state_ops or []) else 1
    if start is None:
        return default
    if start != default and not reason:
        edit = "moves or mirrors a subject" if default == 2 else "changes what is in a region"
        raise ToolError(f"start {start}: this edit {edit}, so it starts at step {default} by default; give "
                        "start_reason to start elsewhere")
    return start


FILLS = {"remove": ("knn", "plate", "auto", "knn_hold"), "mirror": ("knn", "plate", "auto"),
         "move": ("knn", "plate", "auto")}
LATEST_REMOVE = 3      # a whole object removed later comes back: the take's layout is set by then
REPAIR_GAP_S = 1.0     # a repair's region in stretches of time this far apart is several edits' at once
RENOISE_ONLY = ("keep_low", "fill_rgb", "blur_mask", "blur_signal", "blur_scale")
CARRY = ("remove", "move", "mirror", "retime", "transform", "duplicate")
SEVERAL = re.compile(r"\band\b|&|,|\.\s*\w", re.I)


def _check_op(op, where=""):
    """A state op's fields that its type does not use are refused: a call never relies on one that does nothing."""
    kind = op["type"]
    if "from_visible" in op and kind != "move":
        raise ToolError(f"{where}from_visible applies to move only")
    if op.get("from_visible") and "seed" in op:
        raise ToolError(f"{where}move with from_visible keeps destination noise. Omit seed.")
    if "exclude" in op and kind != "remove":
        raise ToolError(f"{where}exclude only applies to remove kNN, not {kind}. Omit exclude for this op.")
    placement = {"gain", "src_frame", "dst_frame"}
    reference = {"donor", "affine", "donor_mask", "count", "full_state"}
    if kind in ("reference", "cross_cut"):
        required = {"src_frame", "dst_frame"}
        if kind == "reference":
            required.add("donor")
        missing = required - op.keys()
        if missing:
            raise ToolError(f"{where}{kind} needs {sorted(missing)}")
        if kind == "reference" and not client.ID.fullmatch(op["donor"]):
            raise ToolError(f"{where}donor must be a job id")
        unused = op.keys() - {"type", "mask"} - placement
        if kind == "reference":
            unused -= reference
    else:
        unused = op.keys() & (placement | reference)
    if unused:
        raise ToolError(f"{where}{kind} does not use {sorted(unused)}")
    if "fill" in op and op["fill"] not in FILLS.get(kind, ()):
        takes = FILLS.get(kind)
        raise ToolError(f"{where}fill {op['fill']!r} does nothing on a {kind} op: "
                        + (f"{kind} takes {', '.join(takes)}" if takes else "fill applies to remove, mirror and move"))
    unused = [k for k in RENOISE_ONLY if k in op and kind != "renoise"]
    if unused:
        raise ToolError(f"{where}{' and '.join(unused)} {'applies' if len(unused) == 1 else 'apply'} to renoise "
                        f"only, not {kind}")


def _leaves(spec):
    """The bases of a mask spec: its detector, file, latent_file, box, attention and kmeans parts."""
    if not isinstance(spec, dict):
        return []
    own = [spec] if any(k in spec for k in ("detector", "file", "latent_file", "box", "attention", "kmeans")) else []
    return own + [leaf for key in ("union", "intersect", "minus") for part in spec.get(key, []) for leaf in _leaves(part)]


def _masks_of(edit):
    """Every mask an edit carries: its region and protect, its state ops', its steering regions, its refines' and
    its margin's."""
    region = edit.get("mask") or {}
    out = [region, region.get("protect")]
    for op in edit.get("state_ops") or []:
        out += [op.get(k) for k in ("mask", "blur_mask", "exclude", "subject")]
    out += [b.get("region") for b in (edit.get("region_bias") or []) + (edit.get("reweight") or [])]
    refines = edit.get("refine") or []
    out += [r.get("with") for r in (refines if isinstance(refines, list) else [refines])]
    out.append((edit.get("margin") or {}).get("mask"))
    return [m for m in out if isinstance(m, dict)]


def _cuts(spec):
    """Whether a mask spec subtracts a mask ({"minus": [a, b]}) anywhere in its composition."""
    if not isinstance(spec, dict):
        return False
    return "minus" in spec or any(_cuts(part) for key in ("union", "intersect") for part in spec.get(key, []))


def _warnings(edit):
    """Mistakes that can silently undo an edit. Return (code, problem and fix) pairs."""
    out = []
    colours = [op for op in edit.get("state_ops") or [] if op["type"] == "recolor"]
    if edit.get("color"):
        colours.append(edit["color"])
    if any(c.get("hue") and not 0 <= c.get("min_chroma", .1) <= 1 for c in colours):
        out.append(("rgb_chroma", "recolor and color use max(RGB) - min(RGB) in 0..1. "
                    "Try min_chroma=0.1. Detector masks use CIE Lab units."))
    several = [leaf["detector"]["query"] for m in _masks_of(edit) for leaf in _leaves(m)
               if "detector" in leaf and SEVERAL.search(leaf["detector"]["query"])
               and not any(leaf["detector"].get(k) for k in ("all", "pick", "near"))]
    if several:
        out.append(("one_box", f"the detector keeps its best box only, so {several[0]!r} masks one of the objects it "
                    "names. To select the full group add "
                    "\"all\": true, with \"within\" its shot"))
    cut = [op["type"] for op in edit.get("state_ops") or [] if op["type"] in CARRY and _cuts(op.get("mask"))]
    if cut:
        out.append(("op_cut", f"the {cut[0]} op's mask subtracts a mask, so the object's cells under it stay in the "
                    "state and can restore the object. Use the whole object for the operation and put "
                    "neighbours in the edit's protect mask."))
    if (edit.get("start") or 0) > LATEST_REMOVE and any(op["type"] == "remove" for op in edit.get("state_ops") or []):
        out.append(("late_remove", f"the remove op enters at step {edit['start']}: a whole object removed after step "
                    f"{LATEST_REMOVE} comes back (the take's layout is set by then, and the model draws it again); "
                    "remove from step 1, as the remove kind does (a late fill suits a small gap only)"))
    return out


def _check_source_step(source, start, dry_run):
    have = client.steps_of(source)
    if have is None:
        T._video_file(source)
        if not dry_run:
            raise ToolError(f"source {source} is {client.status(source)}; branch from a finished generate or branch "
                            "job")
    if have is not None and start not in have:
        hint = " (a latent_edit keeps only its final latent: use repair)" if have == [] else ""
        raise ToolError(f"{source} kept the states of steps {have}; start must be one of them{hint}")


def _extra(extra, job_fields):
    """Disallow overrides of tool parameters and external stage files, as in raw jobs."""
    from freedirector.harness.rendering.raw import no_stage              # not at the top: raw imports this module
    clash = sorted(set(extra or {}) & (set(job_fields) | {"id", "kind"}))
    if clash:
        raise ToolError(f"extra repeats the tool's own parameters: {clash}")
    no_stage(extra or {})
    return extra or {}


def _in_time(spec, time):
    """A mask spec limited to `time` [t0, t1] seconds, applied after everything inside it (its spread over frames
    included), so no frame outside it changes; a region's feather and protect stay at its top."""
    if not spec or not time:
        return spec
    top = {k: spec[k] for k in ("feather", "protect") if k in spec}
    inner = {k: v for k, v in spec.items() if k not in top}
    return {"intersect": [inner, {"box": [0, 0, 1, 1], "time": list(time)}], **top}


def _timed(fields, time):
    """branch's and repair's resolved fields with every mask they edit by (region, margin, state ops, steering)
    limited to `time`."""
    if not time:
        return fields
    if fields.get("until") not in (None, 8):
        raise ToolError("time holds every frame outside it, and until < 8 releases the hold: leave until at 8")
    out = dict(fields, mask=_in_time(fields.get("mask"), time))
    if out.get("margin") and "mask" in out["margin"]:
        out["margin"] = dict(out["margin"], mask=_in_time(out["margin"]["mask"], time))
    for key, sub in (("state_ops", "mask"), ("region_bias", "region"), ("reweight", "region")):
        if out.get(key):
            out[key] = [dict(item, **{sub: _in_time(item[sub], time)}) if sub in item else item for item in out[key]]
    return out


STEER = dict(
    region_bias={"type": "array", "items": S.REGION_BIAS, "description": "steer where phrases are read"},
    reweight={"type": "array", "items": S.REWEIGHT, "description": "scale the attention to phrases"},
    record=S.RECORD, layer_groups=S.LAYER_GROUPS,
    keep_audio={"type": "boolean", "description": "copy the source's soundtrack exactly (default false: the sound is "
                "denoised with the video); use it for video-only fixes"},
    extra={"type": "object", "description": "other worker job fields passed through as supplied (see "
           "freedirector/control/hooks.py: early, defocus, color, reframe_at, shot_route, flip_time, pull, guide; "
           "the stage's fields are refused, its file made outside the sandbox)"})


def _expanded(edits, source=None, dry_run=False):
    """An edit list with each entry of a kind built from the kind's defaults (freedirector.harness.rendering.kinds), and {name: what
    built it}; an entry's `which` becomes its points first (_which); edits given whole and replays pass as they
    are."""
    out, made = [], {}
    for e in edits:
        if "kind" not in e:
            given = [f for f in K.KIND_ONLY if f in e]
            if given:
                raise ToolError(f"edit {e.get('name')}: {given} are read only with a kind (give `kind`); an edit "
                                "given whole says them in its own fields: its mask's detector (query, near, protect), "
                                "region_bias (a phrase drawn in, words pushed out) and its state ops (dx, rgb)")
            out.append(e)
            continue
        if e.get("replay"):
            raise ToolError(f"edit {e['name']}: a replay gives only its name and \"replay\": true")
        picked = None
        if e.get("which"):
            if e.get("at"):
                raise ToolError(f"edit {e['name']}: give which (the instance in words) or at (points on it), not both")
            e, picked = T._which(e, source, dry_run)
        try:
            edit, info = K.expand(e)
        except ValueError as err:
            raise ToolError(f"edit {e['name']}: {err}") from None
        out.append(edit)
        made[e["name"]] = dict(info, entry=e, **({"which": picked} if picked else {}))
    return out, made


def _which(entry, source, dry_run):
    """An entry with its `which` (the instance in words) turned into points `at`, one per shot (freedirector.harness
    .grounding on the take's frames: Qwen3-VL's pick among the detector's boxes, checked), and what each pick saw."""
    if T._device() is None:
        raise ToolError(f"edit {entry['name']}: which is resolved on the harness's GPU (the detector, then Qwen3-VL), "
                        "which this process lacks: give at (points on the instance) instead")
    from freedirector import prompts
    from freedirector.runtime import servers
    from freedirector.codecs import viz
    from freedirector.harness.targeting import grounding
    from freedirector.harness.verification import verify
    if not servers.encoders():
        raise ToolError(f"edit {entry['name']}: which asks the encoder server's Qwen3-VL, and none runs (freedirector up)")
    video = T._existing_video(source, dry_run)
    frames = viz.read_video(video)
    stem = os.path.join(client.OUT, "which", T._digest([video, entry["query"], entry["which"]], 10))
    points, picked = [], []
    for w in entry.get("shots") or [entry["time"]]:
        s = grounding.ground_shot(T._perception(), lambda paths, q: prompts.judge(paths, q)["p_yes"], frames,
                                  entry["query"], entry["which"], list(w),
                                  lambda frame, box: verify.drawn(frame, box, f"{stem}_{T._digest(box, 6)}.png"),
                                  ask=lambda paths, q: prompts.ask(paths, q, max_new_tokens=4)["text"],
                                  sheet=lambda frame, boxes: grounding.numbered(frame, boxes,
                                                                                f"{stem}_n{T._digest(boxes, 6)}.png"))
        if not s["found"]:
            raise ToolError(f"edit {entry['name']}: in the shot {list(w)} Qwen3-VL calls none of the detector's "
                            f"{entry['query']!r} boxes {entry['which']!r} ({s['tried'] or 'the detector finds none'}): "
                            "name it otherwise, or give at")
        m = s["members"][0]
        points.append(m["point"])
        picked.append({"shot": list(w), "point": m["point"], "t": s["t"], "p_yes": m["p_yes"], "others": s["others"],
                       "chosen_by": s["chosen_by"], "ambiguous": s["ambiguous"], "confirm": m["confirm"],
                       "verified": s["verified"]})
    return {**entry, "at": points}, picked


def recorded_checks(job_id):
    """The kinds' own checks of a finished branch from its record (the entries its job keeps), or None for a job with
    no edit by kind: what branch returns when it waits, for a job queued with wait=false (the wait tool)."""
    job = (client.record(job_id) or {}).get("job", {})
    made = {n: {"entry": k["entry"], **({"object": k["object"]} if k.get("object") else {})}
            for n, k in (job.get("kinds") or {}).items() if "entry" in k}
    if not made:
        return None
    with T.GPU:
        return T._kind_checks(job, job["source"], made)


def _judge(paths, q):
    """Qwen3-VL's probability of yes to q about the frames at paths."""
    from freedirector import prompts
    from freedirector.runtime import servers
    if not servers.encoders():           # its question would wait 30 minutes for an answer no server gives
        raise RuntimeError("no encoder server is up to judge the frames (freedirector up starts one)")
    return prompts.judge(paths, q)["p_yes"]


def _judge_group(rows):
    """_judge of independent (paths, question) rows, asked together: a look's questions wait for the encoder once, not once each."""
    from freedirector import prompts
    from freedirector.runtime import servers
    if not servers.encoders():
        raise RuntimeError("no encoder server is up to judge the frames (freedirector up starts one)")
    return [r["p_yes"] for r in prompts.judge_questions(rows, timeout=1800 * max(1, len(rows)))]


def _kind_checks(job, source, made):
    """The kinds' own checks of a finished run (verify.checks), or of a probe's last previews (verify.preview_checks);
    a check that cannot run says why in place of its result."""
    from freedirector.harness.verification import verify
    try:
        if job.get("stop") is not None:
            return verify.preview_checks(_judge, _last_previews(job["id"]), made, _lower_half, _upper_half)
        return T._checks_of(client.video(job["id"]), source, _redrawn(job, made))
    except Exception as e:  # noqa: BLE001 (a check that cannot run leaves the render as it is)
        return {"not_checked": f"{type(e).__name__}: {e}"}


def _redrawn(job, made):
    """`made` with the strength of the replacement's redraw a flowedit job blends into its looks, which may draw
    another shape (verify.new_shape)."""
    strength = ((job.get("flowedit") or {}).get("redraw") or {}).get("strength", 0)
    return {n: dict(m, redraw=strength) for n, m in made.items()} if strength else made


def _checks_of(run_video, source, made, moved_video=None):
    """verify.checks of a run's video (a job's, or a chain's mp4) against its source's: each look's object found by
    its mask (make_mask of its object), unless its info has its cells already; the motion read on moved_video when
    given (a composite's repair)."""
    from freedirector.codecs import viz
    from freedirector.harness.verification import verify
    take_video = client.video(source)
    take, run = viz.read_video(take_video), viz.read_video(run_video)
    moved = viz.read_video(moved_video) if moved_video else None
    for m in made.values():
        if m["entry"]["kind"] in verify.LOOK + ("effect",) and m.get("object"):
            mask = T.make_mask(source, m["object"], overlay=False)
            m["span"] = (mask.get("coverage") or {}).get("span_s")
            if m["entry"]["kind"] in verify.LOOK:              # an effect's smoke goes past its object
                m["boxes"], m["cells"] = T._boxes(mask, len(take)), T._mask_cells(mask)
    return verify.checks(T._perception(), _judge, take, run, made,
                         lambda t, part=None: _part_png(T._frame_png(run_video, t), part),
                         lambda t, part=None: _part_png(T._frame_png(take_video, t), part), moved,
                         judge_group=T._judge_group)


def _object_of(entry):
    """Build the object's span and location for a whole-entry check. Return {} for unsupported kinds."""
    try:
        return {"object": K.expand(entry)[1]["object"]}
    except (ValueError, KeyError):
        return {}


def _mask_cells(mask):
    """make_mask's result's cells, bool [latent frames, rows, columns]; None when it has no mask file."""
    import torch
    spec = mask.get("file_spec") or {}
    path = spec.get("latent_file") or spec.get("file")
    return torch.load(path, weights_only=True).bool() if path and os.path.exists(path) else None


def _boxes(mask, frames):
    """[(t, [x0, y0, x1, y1] or None)]: each latent frame's time in a take of `frames` video frames and the box of the
    cells make_mask's result has there (fractions of the frame), for a look's check to ask about the object's part
    of the frame (verify.around); None when the result has no mask file."""
    m = T._mask_cells(mask)
    if m is None:
        return None
    out = []
    for t, cells in zip(T._latent_times(m.shape[0], frames), m):
        rows, cols = cells.any(1).nonzero().flatten(), cells.any(0).nonzero().flatten()
        out.append((t, [round(int(cols.min()) / m.shape[2], 3), round(int(rows.min()) / m.shape[1], 3),
                        round((int(cols.max()) + 1) / m.shape[2], 3), round((int(rows.max()) + 1) / m.shape[1], 3)]
                    if len(rows) else None))
    return out


def _part_png(path, part):
    """The PNG at `path` cut to `part` ([x0, y0, x1, y1], fractions; None: as it is), saved beside it."""
    if part is None:
        return path
    from PIL import Image
    out = f"{path[:-4]}_part{T._digest(part, 6)}.png"
    if not os.path.exists(out):
        with Image.open(path) as im:
            w, h = im.size
            im.crop((round(part[0] * w), round(part[1] * h), round(part[2] * w), round(part[3] * h))).save(out)
    return out


def _last_previews(job_id):
    """{edit name: its preview sheet at the latest step} of a probe's previews (preview_s<step>_<edit>.png)."""
    best = {}
    for name in os.listdir(client.job_dir(job_id)):
        m = re.fullmatch(r"preview_s(\d+)_(.+)\.png", name)
        if m and int(m.group(1)) >= best.get(m.group(2), (-1, None))[0]:
            best[m.group(2)] = (int(m.group(1)), os.path.join(client.job_dir(job_id), name))
    return {edit: path for edit, (_, path) in best.items()}


def _lower_half(path):
    """A preview sheet's lower half (the run's prediction; the source's is above it) as a PNG beside it."""
    return _half(path, "_run.png", lower=True)


def _upper_half(path):
    """A preview sheet's upper half (the source's prediction) as a PNG beside it."""
    return _half(path, "_source.png", lower=False)


def _half(path, suffix, lower):
    from PIL import Image
    out = path[:-4] + suffix
    if not os.path.exists(out):
        im = Image.open(path)
        im.crop((0, im.height // 2 if lower else 0, im.width, im.height if lower else im.height // 2)).save(out)
    return out


def _stretches(spec, source):
    """The [t0, t1] seconds of each stretch of time a resolved mask covers (stretches less than REPAIR_GAP_S apart
    joined), or None when it cannot be built here yet."""
    rec = client.record(source)
    frames = (rec or {}).get("canvas", [0, 0, 0])[2]
    if not frames or any(not os.path.exists(f) for f in T._files(spec)) or (T._uses(spec, "kmeans") and T._device() is None):
        return None
    masks, src, cv = T._masks(source)
    m, _ = masks.grid_mask(spec, source, src, cv)
    times = T._latent_times(m.shape[0], frames)
    out = []
    for f, on in enumerate(m.flatten(1).any(1).tolist()):
        if on and out and times[f] - out[-1][1] <= REPAIR_GAP_S:
            out[-1][1] = times[f]
        elif on:
            out.append([times[f], times[f]])
    return out


def _object_check(source, made, dry_run):
    """A kind's object mask built on the harness's GPU (cached by its spec, so the run reuses it) and checked: no
    latent frame of the edit's time empty, its cells at the points given. Returns its coverage and overlay, and the
    warnings; a dry run on a machine with no GPU leaves it unchecked."""
    if client.record(source) is None:
        return {"unknown": f"source {source} is {client.status(source)}"}, []
    if dry_run and T._device() is None:
        return {"unknown": "not checked: its mask is built on the harness's GPU, which this process lacks"}, []
    entry, mask = made["entry"], T.make_mask(source, made["object"])
    cov, out = mask.get("coverage") or {}, []
    points, (t0, t1) = K.points_of(entry.get("at")), entry["time"]
    frames = client.record(source).get("canvas", [0, 0, 0])[2]
    times = T._latent_times(len(cov.get("per_frame", [])), frames) if frames else []
    empty = [t for t, share in zip(times, cov.get("per_frame", [])) if t0 <= t <= t1 and share == 0]
    if points and not cov.get("max"):
        out.append(f"no box of {entry['query']!r} holds the points {points}: the detector names that object otherwise "
                   "(try \"person\"), or a point is off it (detect's boxes there)")
    elif empty:
        out.append(f"the object's mask is empty at {empty} s inside the edit's time: the tracker lost it (add a point "
                   "on it just after the gap to `at`), or the time runs past its span")
    xr = cov.get("x_range")
    off = [p for p in points if xr and not xr[0] - 0.05 <= p[0] <= xr[1] + 0.05]
    if off:
        out.append(f"the object's mask lies at x {xr}, not at the points {off}: it follows another instance; look at "
                   "the overlay")
    elif points and cov.get("max"):
        missed = _points_missed(mask, points, frames)
        if missed:
            out.append(f"the object's mask does not hold its points {missed}: a protect or minus took the object's "
                       "own cells (a query that names it too), or a point is off it; look at the overlay")
    return {"coverage": {k: v for k, v in cov.items() if k != "per_frame"}, "overlay": mask.get("overlay")}, out


def _points_missed(mask, points, frames):
    """The points [x, y, t] whose latent cell (or a cell next to it) the built mask does not hold."""
    import torch
    from freedirector.codecs import viz
    path = next(iter(v for k, v in (mask.get("file_spec") or {}).items() if k in ("file", "latent_file")), None)
    if not path or not os.path.exists(path):
        return []
    m = torch.load(path, map_location="cpu", weights_only=True).bool()
    f_lat, gh, gw = m.shape
    out = []
    for x, y, t in points:
        f = viz.latent_index(min(frames - 1, round(t * T.FPS)), frames, f_lat)
        r, c = min(gh - 1, int(y * gh)), min(gw - 1, int(x * gw))
        if not m[f, max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].any():
            out.append([x, y, t])
    return out


@tool("branch", "act", """
Re-run the denoising of a finished take from step `start` (0-7): its stored state entering that step is
taken, optionally edited by `state_ops` (fresh noise, removal, moving or mirroring a subject: see the ops),
and the remaining steps run with `prompt` (default the source's). With `mask`, the re-rendered region is
the mask feathered by `feather` latent cells (default 1) less its `protect` cells; every other latent cell
is held on the source trajectory at every step, so only that region changes (the record's
editable_fraction is its size on the token grid, kept_region_psnr checks the rest); without a mask the
whole frame may change. Early
starts (1-2) let the model redraw layout and count; late starts (4-6) change only detail. The default
start follows the edit: step 1 when it changes what is in a region (count, removal, attribute, kind), step
2 when a state op moves or mirrors a subject already there (move, mirror, retime, transform), since by step 2 the
layout is set and from step 1 the model pulled a moved subject back; another start needs `start_reason`.
Attention can be steered while it runs (region_bias, reweight). With `time` only those seconds of the take may
change (the region, its margin, the state ops and the steering are limited to them, every other frame is held):
one shot of a multi-shot take, or part of one (find_shots). `edits` runs several edits in one pass, each given
whole (its start, mask, state ops and steering) or by its kind (kind, time, query and the kind's own fields; the
kind's defaults fill in the rest, and attempt k changes only its knob k - 1); for each edit of a kind the result
gives its settings and the next attempt that changes the edit, and its object's mask is built (cached for the run)
and returned with its coverage and overlay. Fields an op does not use are refused; `warnings` names two mistakes
that render but undo an edit (one_box, op_cut) and a kind's object mask empty in frames of its time or away from its
points (object_mask). Correct these before running. Returns the new job's id, files and record.""", dict(
    source={**S.JOB, "description": "a finished generate or branch job"},
    start={**S.STEP, "description": "the step to re-enter (its stored state is the starting point); default 1, "
           "or 2 with a move, mirror, retime or transform state op"},
    start_reason={"type": "string", "description": "why this edit starts at another step than its default (needed "
                  "then; kept in the program's trace)"},
    prompt={"type": "string", "description": "the prompt for the remaining steps (default the source's); keep "
            "every word you do not mean to change"},
    mask={**S.MASK, "description": "the region allowed to change (see make_mask): " + S.MASK["description"]},
    margin=S.MARGIN,
    until={"type": "integer", "minimum": 1, "maximum": 8,
           "description": "hold outside the region before this step (default 8: every step; with less, the "
           "last steps re-render the whole frame and the record says so)"},
    state_ops={"type": "array", "items": S.STATE_OP,
               "description": "edits of the state entering step `start`, applied in order"},
    flip={"type": "boolean", "description": "mirror the whole state, scene included (default false)"},
    edits={"type": "array", "items": S.EDIT, "minItems": 1,
           "description": "several edits in one pass, each given whole or by its kind (in place of mask, state_ops, "
           "margin, until, flip and time): every change a take needs in one run, under one prompt that carries all "
           "of them; the job starts at the earliest entry step"},
    stop={"type": "integer", "minimum": 1, "maximum": 7,
          "description": "end before this step and keep the predicted video there instead of decoding "
          "(prediction.mp4 only; frames(job id) and finish require a completed video.mp4): a probe "
          "that shows what the edits have become before the remaining steps are paid for (with preview_at); "
          "with edits, a later branch with resume_from=<this job> and start=stop finishes it"},
    preview_at={**S.STEPS, "description": "steps at which the run writes, before the step's update, each edit's "
                "predicted frames under the source's (preview_s<step>_<edit>.png: the source's prediction on the top "
                "row, the edit's below it, at the same times), the prediction (x0_s<step>.pt) "
                "and the recorded maps (maps_s<step>.pt): what the edit has become, while it runs"},
    resume_from={**S.JOB, "description": "with edits: start from this earlier run's state entering `start` (a probe "
                 "that stopped there, or any run of these edits) instead of the source's, the rest still held on "
                 "the source; edits that entered before `start` go on from that state, those entering at `start` "
                 "or later start over from the source's (to redo one edit, give it start=`start`): a good probe "
                 "is finished from its stop, a failing edit redone from a middle step, without the earlier steps"},
    prompt_file={"type": "string", "description": "instead of prompt: a text file holding it (a long prompt written "
                 "with write_file; its path in your folder)"},
    check={"type": "object", "additionalProperties": {"type": "object", "required": ["kind"]},
           "description": "with edits: edits given whole, each checked as a kind, {its name: its entry as that kind "
           "(kind, query, time, at, phrase, ...)}: a pass built from the latent operations (a replacement's refill) "
           "gets the kind's own check"},
    time=T.TIME, verify=T.VERIFY_KINDS, **STEER, **S.queue_params()), required=["source"])
def branch(source, start=None, start_reason=None, prompt=None, mask=None, margin=None, until=None, state_ops=None,
           flip=False, edits=None, stop=None, preview_at=None, resume_from=None, time=None, region_bias=None,
           reweight=None, record=None, layer_groups=None, keep_audio=False, extra=None, id=None, worker=None,
           wait=True, timeout=1800, dry_run=False, prompt_file=None, check=None, verify=True, *, _supports=None):
    prompt = _given_text(prompt, prompt_file, "prompt")
    if check and not edits:
        raise ToolError("check names edits of an edit list: give edits")
    if edits:
        return _branch_edits(source, start, prompt, edits, stop, preview_at, resume_from, region_bias, reweight,
                             record, layer_groups, keep_audio, extra, id, worker, wait, timeout, dry_run,
                             dict(mask=mask, margin=margin, until=until, state_ops=state_ops, flip=flip, time=time,
                                  start_reason=start_reason), check, verify)
    if resume_from:
        raise ToolError("resume_from continues an edit list: give edits")
    if margin and not mask:
        raise ToolError("a margin is a band around the mask's region: give a mask")
    if time and not mask:
        raise ToolError("time limits the region to some frames: give a mask")
    if not any((mask, state_ops, flip, prompt, region_bias, reweight)):
        raise ToolError("branch with nothing to change (no edits, mask, state_ops, flip, prompt or steering) "
                        "re-renders the take as it is. A call cut short sends only source and id: give a long prompt "
                        "as prompt_file, and edits by their kind")
    T._check_margin(margin)
    start = _start(start, state_ops, start_reason)
    T._check_source_step(source, start, dry_run)
    for op in state_ops or []:
        if start == 0 and op["type"] not in ("renoise", "reframe"):
            raise ToolError(f"state op {op['type']} needs the take's signal, and the state entering step 0 is pure "
                            "noise (sigma 1): start at step 1 or later (renoise and reframe work at step 0)")
        if op["type"] not in ("zoom", "reframe") and "mask" not in op:
            raise ToolError(f"state op {op['type']} needs a mask (the subject)")
        if op["type"] in ("zoom", "reframe") and "end_scale" not in op:
            raise ToolError(f"state op {op['type']} needs end_scale")
        if (op["type"] in ("reference", "cross_cut") or op.get("from_visible")) and not mask:
            raise ToolError(f"{op['type']} needs an enclosing branch mask")
        _check_op(op)
    found = [{"edit": "edit", "code": code, "message": msg} for code, msg in _warnings(
        {"name": "edit", "start": start, "mask": mask, "state_ops": state_ops, "region_bias": region_bias,
         "margin": margin})]
    notes = []
    rec = T._records(record, layer_groups)
    fields = dict(source=source, start=start, prompt=prompt,
                  state_ops=T._resolve_items(state_ops, ("mask",), source, dry_run, notes),
                  mask=T._resolve(mask, source, dry_run, notes) if mask else None,
                  margin=T._resolve_items([margin], ("mask",), source, dry_run, notes)[0] if margin else None,
                  until=until, flip=flip,
                  keep_audio=keep_audio, region_bias=T._resolve_items(region_bias, ("region",), source, dry_run, notes),
                  reweight=T._resolve_items(reweight, ("region",), source, dry_run, notes), record=rec)
    fields = _timed(fields, time)
    T._check_phrases(prompt or client.prompt_of(source), T._phrases(rec, region_bias, reweight))
    job = T._job("explore" if stop else "branch", id, **fields, stop=stop, preview_at=preview_at,
               **_extra(extra, fields))
    res = T._submit(job, worker, wait, timeout, dry_run)
    if dry_run and fields["mask"]:
        res["mask_size"] = T._mask_size(fields["mask"], source, _supports)
        if fields.get("state_ops") and T._uses(fields["mask"], "shape"):
            from freedirector.harness.verification import sheets
            try:
                if preview := sheets.layout(source, fields["state_ops"], fields["mask"]):
                    res["write_preview"] = preview
            except (ValueError, OSError) as error:
                res["preview_warning"] = str(error)
    if found:
        res["warnings"] = found
    return T._with_notes(res, notes)


def _branch_edits(source, start, prompt, edits, stop, preview_at, resume_from, region_bias, reweight, record,
                  layer_groups, keep_audio, extra, id, worker, wait, timeout, dry_run, single, check=None, verify=True):
    """branch with an edit list: each edit of a kind built from its defaults, each edit's masks resolved and limited
    to its time, the job's start its earliest entry (or `start`, which may not be later), or with resume_from the
    step it resumes at; `check`'s edits given whole are checked as the kinds their entries name."""
    given = sorted(k for k, v in single.items() if v and k != "start_reason")
    if given:
        raise ToolError(f"{given} are a single edit's fields: with edits, each edit carries its own")
    names = [e["name"] for e in edits]
    if len(set(names)) != len(names):
        raise ToolError(f"edit names repeat: {names}")
    unknown = sorted(set(check or {}) - set(names))
    if unknown:
        raise ToolError(f"check names {unknown}, which this list has no edit of: {names}")
    edits, made = _expanded(edits, source, dry_run)
    _check_replay(resume_from, edits)
    _check_kept(resume_from, edits)
    edits = _replayed(resume_from, edits)
    missing = [f"edits[{i}] ({e['name']}): missing '{k}'" for i, e in enumerate(edits) for k in ("start", "mask")
               if k not in e]
    if missing:
        raise ToolError("; ".join(missing) + ": every edit gives its kind, or its start and mask, except a replayed "
                        "one")
    for e in edits:
        for op in e.get("state_ops", []):
            if e["start"] == 0 and op["type"] not in ("renoise", "reframe"):
                raise ToolError(f"edit {e['name']}: state op {op['type']} needs the take's signal; enter at step 1 "
                                "or later")
            if op["type"] not in ("zoom", "reframe") and "mask" not in op:
                raise ToolError(f"edit {e['name']}: state op {op['type']} needs a mask (the subject)")
            _check_op(op, f"edit {e['name']}: ")
        if sum(op.get("fill") in ("plate", "auto") for op in e.get("state_ops", [])) > 1:
            raise ToolError(f"edit {e['name']}: one state op of an edit can fill with the plate")
        T._check_margin(e.get("margin"))
        refines = e.get("refine", [])
        for key, step, specs in (("refine", "at", refines if isinstance(refines, list) else [refines]),
                                 ("lock", "from", [e["lock"]] if "lock" in e else [])):
            for spec in specs:
                if spec[step] < e["start"]:
                    raise ToolError(f"edit {e['name']}: its {key} at step {spec[step]} comes before its entry step "
                                    f"{e['start']}")
    found = [{"edit": e["name"], "code": code, "message": msg} for e in edits if not e.get("replay")
             for code, msg in _warnings(e)]
    first = min(e["start"] for e in edits)
    if resume_from:
        if start is None:
            raise ToolError("resume_from needs start: the step whose state the run continues from")
        _check_resume(resume_from, start, dry_run)
    elif start is not None and start > first:
        raise ToolError(f"start {start} is after edit {names[[e['start'] for e in edits].index(first)]}'s entry "
                        f"step {first}")
    start = first if start is None else start
    T._check_source_step(source, start, dry_run)
    if stop is not None and stop <= start:
        raise ToolError(f"stop {stop} must come after the start step {start}")
    rec = T._records(record, layer_groups)
    phrases = T._phrases(rec, region_bias, reweight) + [b["phrase"] for e in edits
                                                      for b in e.get("region_bias", []) + e.get("reweight", [])]
    T._check_phrases(prompt or client.prompt_of(source), phrases)
    kinds = {}
    for name, m in made.items():
        mask, warned = T._object_check(source, m, dry_run)
        kinds[name] = {"kind": m["kind"], "attempt": m["attempt"], "settings": m["settings"], "next": m["next"],
                       "object": m["object"], "mask": mask, **({"which": m["which"]} if "which" in m else {})}
        found += [{"edit": name, "code": "object_mask", "message": w} for w in warned]
        found += [{"edit": name, "code": "old_words", "message": w} for w in T._old_words(source, prompt, m["entry"])]
    notes, out = [], []
    for e in edits:
        refines = e.get("refine", [])
        refines = refines if isinstance(refines, list) else [refines]
        own = {k: v for k, v in e.items() if k != "time"}
        own["mask"] = T._resolve(e["mask"], source, dry_run, notes)
        if e.get("margin"):
            own["margin"] = T._resolve_items([e["margin"]], ("mask",), source, dry_run, notes)[0]
        if refines:
            own["refine"] = [dict(r, **{"with": T._resolve(r["with"], source, dry_run, notes)}) if "with" in r else r
                             for r in refines]
        for key, subs in (("state_ops", ("mask", "blur_mask", "exclude", "subject")), ("region_bias", ("region",)),
                          ("reweight", ("region",))):
            if e.get(key):
                own[key] = T._resolve_items(e[key], subs, source, dry_run, notes)
        if e.get("time"):
            own = _timed_edit(own, e["time"])
        out.append(own)
    fields = dict(source=source, start=start, prompt=prompt, edits=out, keep_audio=keep_audio, resume_from=resume_from,
                  region_bias=T._resolve_items(region_bias, ("region",), source, dry_run, notes),
                  reweight=T._resolve_items(reweight, ("region",), source, dry_run, notes), record=rec,
                  kinds={**{n: {**{k: v[k] for k in ("kind", "attempt", "object")}, "entry": made[n]["entry"]}
                            for n, v in kinds.items()},
                         **{n: {"entry": entry, **_object_of(entry)} for n, entry in (check or {}).items()}} or None)
    job = T._job("explore" if stop else "branch", id, **fields, stop=stop, preview_at=preview_at,
               **_extra(extra, fields))
    res = T._submit(job, worker, wait, timeout, dry_run)
    checked = {**made, **{n: {"entry": entry, **_object_of(entry)} for n, entry in (check or {}).items()}}
    if dry_run:
        simple = len(out) > 1 and not any(e.get(k) for e in out for k in ("margin", "refine", "lock", "replay"))
        supports = [] if simple else None
        res["mask_sizes"] = {e["name"]: T._mask_size(e["mask"], source, supports) for e in out}
        if supports and len(supports) == len(out):
            from freedirector.harness.verification import sheets
            try:
                res.update(sheets.branch_regions(source, out, supports, stop))
            except (ToolError, ValueError, OSError) as error:
                res["preview_warning"] = str(error)
    elif wait and checked and verify:
        res["checks"] = T._kind_checks(job, source, checked)
        for name, k in kinds.items():
            c = res["checks"].get(name) or {}
            if K.motion_lost(c):
                k["next"] = K.later_entry(k["settings"]["start"], c["motion"])
    if kinds:
        res["kinds"] = kinds
    if found:
        res["warnings"] = found
    return T._with_notes(res, notes)


def _given_text(text, path, name):
    """A text given in place or as a file (`<name>_file`, read and stripped); both given is refused, and so is a
    text whose line breaks are the two characters \\n (escaped twice on the way), which no take's prompt has."""
    if path:
        if text:
            raise ToolError(f"give {name} or {name}_file, not both")
        if not os.path.exists(path):
            raise ToolError(f"{name}_file {path}: no such file")
        with open(path) as f:
            text = f.read().strip()
    if text and "\\n" in text:
        raise ToolError(f"{name}{'_file' if path else ''} holds a line break written as the two characters \\n: "
                        "write real line breaks, as the take's prompt has (a write_file content in JSON takes \\n, "
                        "not \\\\n)")
    return text


@tool("flowedit", "act", """
Level 2 of an edit: the same object with a new look, its shape and motion kept: a colour, a material or a surface (a
red shirt, the man as a robot in his own pose), or an effect on it (fire, smoke, light). FlowEdit (Kulikov et al.
2024), with no inversion and no new noise in the object: from step `start` each step draws fresh noise, puts the
source and the edit at that same noise, and moves the edit by the model's prediction under `prompt` less its
prediction under the source's words, inside the edits' regions only; every other cell and the sound stay the source's
exactly. Each edit locates its object as a kind of branch does (query, time, shots, at or which, protect, of): a
look's region is the object's own cells, an effect's its cells grown a cell and its trail; there is no room around
them, as nothing new needs space (an object that becomes another is a replace of branch). `prompt` is the source's
prompt with only the edited words changed, each edit's `phrase` among them. A clip from outside has only its caption,
which leaves the model to guess what it does not say: give `source_prompt`, the clip described as fully as a
generation prompt (each person's clothes, pose and gaze, each object's state, the camera, the light), and write
`prompt` from it. Step 1 changes the most; a later start, less. `strength` blends in the replacement's redraw of each
look's cells (painted its `rgb` first on the take's own noise, its phrase pulled in, its coarse colour held to the
paint from step 3): each step the region's state takes that share of the redraw's step and the rest of FlowEdit's. 0
(the default) is FlowEdit as it is, which keeps the object and changes its look; 1 the redraw alone, which changes the
object itself; between, both at once. A step costs 2 model calls at 0, 1 at 1 and 3 between; looks only. Run it
last, on the pass that made the edits of branch (or on the take): its result is a take, whose states are its latents
under the source's noise. Returns the job and each edit's mask (coverage, overlay), and when it waits each edit's
check: a look's at three times and its object's motion (the outline of the person it is on, or its own, against the
take's; its box where a `strength` above 0 redraws it under words naming another object: met needs both). A look that
held without the motion goes to a later `start` (2, then 3) at its `strength`, one that did not take to a higher
`strength`; either way the other side may give, so read both.""", dict(
    source={**S.JOB, "description": "the take or the pass to give the new looks"},
    edits={"type": "array", "items": S.LOOK_EDIT, "minItems": 1, "description": "the new looks, made together"},
    prompt={"type": "string", "description": "the target: the source's prompt with only the edited words changed"},
    prompt_file={"type": "string", "description": "instead of prompt: a text file holding it"},
    source_prompt={"type": "string", "description": "the source in full words, the edited ones as they are now "
                   "(default the source's own prompt): for a clip from outside"},
    source_prompt_file={"type": "string", "description": "instead of source_prompt: a text file holding it"},
    start={"type": "integer", "minimum": 1, "maximum": 7, "description": "the step FlowEdit enters at (default 1; "
           "a later one keeps more of the source's motion and may weaken the new look)"},
    seed={"type": "integer", "description": "seed of the fresh noise each step draws (default 1)"},
    strength={"type": "number", "minimum": 0, "maximum": 1, "description": "the replacement's share of each step "
              "in the looks' cells, each look painted its rgb first: 0 FlowEdit alone (default), 1 the redraw alone; "
              "a higher one takes a look FlowEdit leaves out (the object's motion is start's: a later start keeps "
              "more of it)"},
    verify=T.VERIFY_KINDS, **S.queue_params()), required=["source", "edits"])
def flowedit(source, edits, prompt=None, prompt_file=None, source_prompt=None, source_prompt_file=None, start=1,
             seed=1, strength=0, id=None, worker=None, wait=True, timeout=1800, dry_run=False, verify=True):
    target = _given_text(prompt, prompt_file, "prompt")
    described = _given_text(source_prompt, source_prompt_file, "source_prompt")
    if not target:
        raise ToolError("give prompt or prompt_file: the source's prompt with only the edited words changed")
    names = [e["name"] for e in edits]
    if len(set(names)) != len(names):
        raise ToolError(f"edit names repeat: {names}")
    T._check_source_step(source, start, dry_run)
    T._check_phrases(target, [e["phrase"] for e in edits])
    effects, bare = [e["name"] for e in edits if e["kind"] != "look"], [e["name"] for e in edits if "rgb" not in e]
    if strength and effects:
        raise ToolError(f"strength blends a look with its replacement, and an effect has none: give {effects} a "
                        "flowedit of their own")
    if strength and bare:
        raise ToolError(f"strength paints each look's cells its new colour first, as replace does: give {bare} their "
                        "rgb, [r, g, b] in 0..1")
    regions, made, kinds, found, notes = [], {}, {}, [], []
    for e in edits:
        picked = None
        if e.get("which"):
            if e.get("at"):
                raise ToolError(f"edit {e['name']}: give which (the instance in words) or at (points on it), not both")
            e, picked = T._which(e, source, dry_run)
        try:
            region = K.look_region(e)
        except ValueError as err:
            raise ToolError(f"edit {e['name']}: {err}") from None
        mask, warned = T._object_check(source, {"entry": e, "object": region}, dry_run)
        kinds[e["name"]] = {"kind": e["kind"], "object": region, "mask": mask, **({"which": picked} if picked else {})}
        found += [{"edit": e["name"], "code": "object_mask", "message": w} for w in warned]
        found += [{"edit": e["name"], "code": "old_words", "message": w}
                  for w in T._old_words(source, target, e, was=described)]
        made[e["name"]] = {"entry": e, "object": region}
        regions.append(region)
    looks = [made[n]["entry"] for n in names]
    mask = T._resolve({**(regions[0] if len(regions) == 1 else {"union": regions}), "feather": 1}, source, dry_run,
                    notes)
    fe = {"seed": seed, **({"source_prompt": described} if described else {})}
    if strength:
        cells = [T._resolve(r, source, dry_run, []) for r in regions]     # their detectors ran for the mask, noted there
        fe["redraw"] = {"strength": strength, **K.look_redraw(looks, cells, start)}
    job = T._job("branch", id, source=source, start=start, prompt=target, mask=mask, keep_audio=True, flowedit=fe,
               kinds={n: {"kind": k["kind"], "object": k["object"], "entry": made[n]["entry"]}
                      for n, k in kinds.items()})
    res = T._submit(job, worker, wait, timeout, dry_run)
    if dry_run:
        res["mask_size"] = T._mask_size(mask, source)
    elif wait and verify:
        res["checks"] = T._kind_checks(job, source, made)
    res["kinds"] = kinds
    if found:
        res["warnings"] = found
    return T._with_notes(res, notes)


def _old_words(source, prompt, entry, was=None):
    """What an edit's prompt still says of an object that goes or changes look (freedirector.harness.verification.verify.kept_words),
    against the source's prompt or `was`, its words in full: warnings, none when the prompt is the take's own."""
    from freedirector.harness.verification import verify
    if entry["kind"] not in verify.LOOK + ("remove",) or not prompt:
        return []
    kept = verify.kept_words(was or client.prompt_of(source), prompt, entry["query"], entry["time"])
    if not kept:
        return []
    what = (f"the removed {entry['query']!r}" if entry["kind"] == "remove" else f"the old {entry['query']!r}")
    instead = ("leave them out, or say who is left" if entry["kind"] == "remove"
               else f"say them of the new look ({entry['phrase']}) or leave them out")
    return [f"the prompt still describes {what} in the take-wide text or the edit's shots, word for word: {kept}; the "
            f"re-rendered region reads the whole prompt, so these words draw the old object back: {instead}"]


def _check_resume(job_id, start, dry_run):
    """resume_from must hold the state entering `start`: a kept step, or the step a probe stopped at."""
    have = client.steps_of(job_id)
    if have is None:
        if not dry_run:
            raise ToolError(f"resume_from {job_id} is {client.status(job_id)}; give a finished branch or probe")
        return
    stop = client.record(job_id)["job"].get("stop")
    if start not in have and start != stop:
        raise ToolError(f"resume_from {job_id} kept the states of steps {have}"
                        + (f" and stopped at {stop}" if stop else "") + f"; start {start} is neither")


def _check_kept(job_id, edits):
    """Every edit resume_from made is in the new list (replayed, or given again): one left out would start over from
    the take in its region and be lost from the run without a word."""
    if not job_id or client.steps_of(job_id) is None:     # a dry run planned before resume_from finishes
        return
    had = [e["name"] for e in client.record(job_id)["job"].get("edits", [])]
    left = [name for name in had if name not in {e["name"] for e in edits}]
    if left:
        raise ToolError(f"resume_from {job_id} made the edits {had}; this list leaves out {left}, which would start "
                        "over from the take and be lost from the run: list each one ({\"name\": ..., \"replay\": "
                        "true} keeps it as that run made it), or branch from the take without resume_from to drop "
                        "them")


def _check_replay(job_id, edits):
    """A replayed edit is one of resume_from's edits, in a run that finished."""
    replayed = [e for e in edits if e.get("replay")]
    if not replayed:
        return
    if not job_id:
        raise ToolError(f"edit {replayed[0]['name']}: replay keeps an edit as resume_from made it; give resume_from")
    if client.steps_of(job_id) is None:           # a dry run planned before resume_from finishes
        return
    job = client.record(job_id)["job"]
    if job.get("stop") is not None:
        raise ToolError(f"resume_from {job_id} stopped at step {job['stop']}: replay needs a finished run")
    missing = [e["name"] for e in replayed if e["name"] not in {x["name"] for x in job.get("edits", [])}]
    if missing:
        raise ToolError(f"edits {missing} replay {job_id}, whose edit list has none of that name")


def _replayed(job_id, edits):
    """The edit list with each replayed edit filled in from resume_from's record: given its name and "replay": true,
    it is that run's edit of the same name; a field given that the record holds otherwise is refused."""
    if not any(e.get("replay") for e in edits):
        return edits
    if client.steps_of(job_id) is None:                # a dry run planned before resume_from finishes
        if any(e.get("replay") and not ("start" in e and "mask" in e) for e in edits):
            raise ToolError(f"{job_id} has not finished: plan the replay once it has (its edits come from its record)")
        return edits
    made = {e["name"]: e for e in client.record(job_id)["job"].get("edits", [])}
    out = []
    for e in edits:
        if not e.get("replay"):
            out.append(e)
            continue
        was = {k: v for k, v in made[e["name"]].items() if k != "replay"}
        other = sorted(k for k, v in e.items() if k in was and k != "name" and was[k] != v)
        if other:
            raise ToolError(f"edit {e['name']} replays {job_id}: give only its name and \"replay\": true, its fields "
                            f"come from that run's record; {other} differ from it")
        out.append({**was, **e})
    return out


def _timed_edit(edit, time):
    """One edit of an edit list with its region, its state ops' masks and its steering regions limited to `time`
    (a region_bias without a region steers the edit's mask, which is limited already)."""
    out = dict(edit, mask=_in_time(edit["mask"], time))
    if out.get("margin") and "mask" in out["margin"]:
        out["margin"] = dict(out["margin"], mask=_in_time(out["margin"]["mask"], time))
    if out.get("refine"):
        out["refine"] = [dict(r, **{"with": _in_time(r["with"], time)}) if "with" in r else r for r in out["refine"]]
    for key, subs in (("state_ops", ("mask", "blur_mask")), ("region_bias", ("region",)), ("reweight", ("region",))):
        if out.get(key):
            out[key] = [dict(item, **{s: _in_time(item[s], time) for s in subs if s in item}) for item in out[key]]
    return out


@tool("clip", "act", """
Cut a stretch of a stored take into a take of its own, its stored states and all: latent frames
latents [l0, l1] inclusive of every step's state, the seed noise and the soundtrack's latents over the same
seconds, under the clip's own prompt (the shots it holds, timed from its start). An edit of a few
shots then runs on their frames only (a 3.75 s clip of a 20 s take: a fifth of the tokens), from the
take's own middle states, not a re-encoded video (import_video). l0 must start a VAE chunk (a multiple
of 5) and l1 must be 1 past a multiple of 5 for 5n + 2 latent frames (17n + 5 video frames). Take whole shots, a
cut-straddling latent frame on each side. latent_edit's insert puts the edited clip back. Returns the
clip's job (its video.mp4 decoded from its slice of the take's final latent).""", dict(
    source={**S.JOB, "description": "a take with stored states (generate or branch)"},
    latents={"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2,
             "description": "[l0, l1], inclusive latent frames of the take"},
    prompt={"type": "string", "description": "the clip's prompt: its shots, timed from the clip's start"},
    **S.queue_params()), required=["source", "latents", "prompt"])
def clip(source, latents, prompt, id=None, worker=None, wait=True, timeout=1800, dry_run=False):
    l0, l1 = latents
    canvas = (client.record(source) or {}).get("canvas")
    if canvas and canvas[2] >= 5 and (canvas[2]-5) % 17 == 0:
        last = 5*((canvas[2]-5)//17) + 1
        if max(l0, l1) > last:
            raise ToolError(f"Use inclusive latent indices in [0,{last}] for this {canvas[2]}-frame take.")
    if l1 < l0:
        raise ToolError("Use latents [l0,l1] in increasing order, both inclusive.")
    if l0 % 5 or l1 % 5 != 1:
        lo = l0 - l0 % 5
        hi = l1 + (1-l1) % 5
        raise ToolError(f"latents {l0}-{l1}: use inclusive [l0,l1] with l0=5k and l1=5m+1, for 5n + 2 latent "
                        f"frames. The smallest covering interval is [{lo},{hi}]. Check both ends before using it.")
    if client.steps_of(source) is None:
        T._video_file(source)
        if not dry_run:
            raise ToolError(f"source {source} is {client.status(source)}; clip a finished take")
    return T._submit(T._job("clip", id, source=source, latents=[l0, l1], prompt=prompt), worker, wait, timeout, dry_run)


@tool("latent_edit", "act", """
Edit a finished take's latent directly, with no denoising: ops run in order (move a subject, fill a hole
by FlashLib kNN exemplar copy, recolour a region, flip, paste pixels, zoom or pan). Takes seconds plus a
VAE decode (a kNN fill of a 5 s take: 2.5 s). The seams and the old spot usually need a repair pass from
step 4-5 on the changed region afterwards. Returns the new job (edit_masks.pt keeps the masks it used and
each filled cell's donor).""", dict(
    source={**S.JOB, "description": "any finished take (its final latent is edited)"},
    ops={"type": "array", "items": S.LATENT_OP, "minItems": 1, "description": "the edits, applied in order"},
    **S.queue_params()), required=["source", "ops"])
def latent_edit(source, ops, id=None, worker=None, wait=True, timeout=1800, dry_run=False):
    if not dry_run:
        T._finished(source)
    notes, out = [], []
    for op in ops:
        op = dict(op)
        if op["type"] == "mirror":
            if "mask" in op:
                raise ToolError("latent_edit's mirror flips the whole latent; to mirror only a subject, use branch "
                                "with state op mirror")
            op["type"] = "flip"
        need = {"move": ("mask", "shift"), "fill": ("mask",), "recolor": ("mask", "target_rgb"),
                "paste": ("mask", "video"), "insert": ("job", "at")}.get(op["type"], ())
        missing = [k for k in need if k not in op]
        if missing:
            raise ToolError(f"latent op {op['type']} needs {missing}")
        if op["type"] == "fill":
            op.setdefault("method", "knn")
        if op["type"] == "paste":
            op["video"] = T._existing_video(op["video"], dry_run)
        if op["type"] == "insert" and not dry_run:
            T._finished(op["job"])
        out.append({k: T._resolve(v, source, dry_run, notes) if k in ("mask", "exclude") else v for k, v in op.items()})
    job = T._job("latent_edit", id, source=source, ops=out)
    return T._with_notes(T._submit(job, worker, wait, timeout, dry_run), notes)


@tool("repair", "act", """
A masked fix pass over a finished take (typically after latent_edit): its final latent is noised back to
step `start` with the take's own noise and denoised to the end. The re-rendered region is `mask` feathered
by `feather` latent cells (default 1) less its `protect` cells; every other latent cell is held on that
latent at every step, so the seams inside are re-rendered and the rest stays. Late starts (5-6)
only harmonise; earlier starts redraw more. renoise_seed puts fresh noise inside the mask, so what was
there does not come back faintly. hold "clean" shows the model the held cells as they are at every step, as H3 holds
the pictures it is given, instead of noised with the region: for a hole to fill from its surroundings (start 1, renoise_seed, a
prompt that says what the place shows). With `time` only those seconds may change (one shot: find_shots). Three
steps on a 5.2 s take took 45 s. Returns the new job.""", dict(
    source={**S.JOB, "description": "any finished take (a finished mp4 is not one: import_video it first)"},
    start={**S.STEP, "description": "the step the fix pass starts from (5 = three steps)"},
    mask={**S.MASK, "description": "the region to re-render: " + S.MASK["description"]},
    margin=S.MARGIN,
    prompt={"type": "string", "description": "default the source's prompt"},
    prompt_file={"type": "string", "description": "instead of prompt: a text file holding it (written with "
                 "write_file; its path in your folder)"},
    renoise_seed={"type": "integer", "description": "fresh noise of this seed inside the mask"},
    hold={"enum": ["noised", "clean"], "description": "how the model sees the cells it does not re-render: noised to "
          "each step's level (default), or clean at every step, so that an early start still joins them"},
    time=T.TIME, **STEER, **S.queue_params()), required=["source", "start", "mask"])
def repair(source, start, mask, margin=None, prompt=None, renoise_seed=None, time=None, region_bias=None,
           reweight=None, record=None, layer_groups=None, keep_audio=False, extra=None, id=None, worker=None,
           wait=True, timeout=1800, dry_run=False, prompt_file=None, hold=None):
    prompt = _given_text(prompt, prompt_file, "prompt")
    T._check_margin(margin)
    if not dry_run or client.video(source) == source:          # a video file is no take in a dry run either
        T._finished(source)
    notes = []
    rec = T._records(record, layer_groups)
    fields = dict(source=source, start=start, prompt=prompt, mask=T._resolve(mask, source, dry_run, notes),
                  margin=T._resolve_items([margin], ("mask",), source, dry_run, notes)[0] if margin else None,
                  renoise_seed=renoise_seed, hold=hold, keep_audio=keep_audio,
                  region_bias=T._resolve_items(region_bias, ("region",), source, dry_run, notes),
                  reweight=T._resolve_items(reweight, ("region",), source, dry_run, notes), record=rec)
    fields = _timed(fields, time)
    T._check_phrases(prompt or client.prompt_of(source), T._phrases(rec, region_bias, reweight))
    spread = T._stretches(fields["mask"], source)
    if spread == [] and not dry_run:
        raise ToolError("the repair's region holds no latent cell, so nothing would re-render: a latent frame is 4 "
                        "frames (about 0.17 s at 24 fps), and a shorter time, or parts of the mask that do not meet, "
                        "leave it empty; widen its time (dry_run=True shows its size first)")
    if spread and len(spread) > 1:
        raise ToolError(f"the repair's region covers {spread} s, stretches apart in time (several edits at once); a "
                        "repair re-renders its whole region from its start step and redraws what each stretch holds: "
                        "repair one stretch per call")
    job = T._job("repair", id, **fields, **_extra(extra, fields))
    res = T._submit(job, worker, wait, timeout, dry_run)
    if dry_run:
        res["mask_size"] = T._mask_size(fields["mask"], source)
    return T._with_notes(res, notes)
