# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Layer tools: pixel drafts and pixel compositing around the model's edits of a clip it did not generate
(freedirector/layers, which needs OpenCV: pip install freedirector[layers]).

    cast              a subject's shadow or reflection as pixel masks, for draft_tint, layer_remove and composite
    draft_tint        a subject's surface in a new colour with its own shading, as a clip to import and repair
    layer_remove      an object taken out by the clip's own layers, as a clip; what no frame shows comes back as a patch
    plate_complete    the model's drawing of that patch put into the background plate
    composite         edits set into the original on their subjects' pixels and off what stands in front of them
    layer_retouch     a removal draft refined by keyed polygon patches, each from a donor frame, place or plate

The chains that run these tools with the model's repairs as one call (restyle_by_draft, remove_by_layers, ...) are in
chains.py. Instance selection, foreground and the schemas here are shared with them.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import os

from freedirector.runtime.env import ENV
from freedirector.harness import client
from freedirector.harness.composition import compositing
from freedirector.harness.verification import finished
from freedirector.harness import schema as S
from freedirector.harness import tools as T
from freedirector.harness.registry import TOOLS, ToolError, tool
from freedirector.harness.timing import stage

BOX = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
       "description": "[x0, y0, x1, y1] in 0..1: only detections inside it count (drops a look-alike elsewhere)"}
STILL_PX = 3.0         # camera auto: the background's corners moving at most this far (px) is a still camera
MISFIT = 0.5           # camera auto: one plate off round more of the hole than this share takes camera flow
REACH = 48             # carried under camera flow: px round the object in which what moves with it goes with it
CAMERA = {"type": "string", "enum": ["static", "moving", "flow", "auto", "track", "keys"], "description": "static "
          "(default), moving (a gentle move: one plate under the background's homography), flow (a pan, a camera "
          "that follows or travels: each frame filled from its neighbours by dense flow) or auto, per shot: static "
          f"when no frame's corner travels more than {STILL_PX:g} px under the homography, track when the picture "
          "moves by more than half its width either way from the middle frame (its own width over the clip) or one "
          f"plate is off round more than {MISFIT:.0%} of the hole (near and far things slide past each other), moving "
          "otherwise. For the same cameras as flow: track (chosen by auto; the background's motion "
          "completed through the hole first, each hidden place followed along it to the frames that show it, set in "
          "in the gradient domain in this frame's light; it does not jump from frame to frame) or keys (no dense "
          "flow: the camera's path is fitted to points of the background followed across the whole clip, and each "
          "frame's hole is a slowly changing blend of the same few key frames, each brought on by that path and a "
          "mesh read off the points round the hole and set to this frame's light: the calmest of the three in time, "
          "a little softer, and a fraction of their cost on the CPU; `parts` for a camera that travels past near and "
          "far things)"}
CARRIED = {"type": "integer", "minimum": 0, "description": "px around the object in which what moves with it is taken "
           f"out too (default {REACH} with camera flow, track or keys, else 0: only the object and `feet`)"}
PROTECT = {**S.QUERIES, "description": "detector queries of what stands or passes in front of the object (a lamp post, "
           "a walker). Its pixels stay out of background donors and are held where the margin would bite into it."}
PROTECT_MODE = {"type": "string", "enum": ["margin", "exact"],
                "description": "margin (default) leaves the target's fringe free for removal. exact holds every "
                               "pixel detected by protect, even at crossings. Check for missed or false detections."}
PROTECT_FRAMES = {"type": "integer", "minimum": 0,
                  "description": "With camera=track, exclude foreground from donor samples for this many frames "
                                 "either side of detection using flow. Default 0. Useful for a duplicated foreground "
                                 "after a lost track. Longer spans can lose valid donors."}
STEADY = {"type": "integer", "minimum": 0, "description": "under a moving camera, how many frames before and after have "
          "their fills brought onto each frame, the hole taking the median of them, so a seam between two sources or "
          "a patch's tone does not jump from frame to frame (default 3; 0: each frame's fill as it is). Each of those "
          "frames costs a dense flow onto every frame with a hole: under camera moving the default about doubles the "
          "call's time, and 0 takes it back. Camera track brings them along the background's own motion and keeps "
          "the one median pixel, so a moving background is not blurred; camera keys, whose blend changes slowly "
          "already, takes none"}
SHADOW = {"type": "string", "enum": ["auto", "lift", "fill"], "description": "how a shadow in `cast` goes: lift (its "
          "pixels are multiplied up to the light of the ground beside it, so the ground's texture stays the clip's "
          "own), fill (from the plate, like the object), or auto (default: lift where the plate never saw the ground, "
          "or does not fit the frame round the shadow; fill otherwise). Under a still camera the lifted frames make "
          "the plate and the place is filled from it, one ground for every frame; under camera flow auto fills from "
          "the neighbouring frames and lift takes the light beside the shadow in its own frame. A cast of kind "
          "reflection is always filled"}
AT = {"type": "array", "items": S.POINT, "minItems": 1, "description": "points [x, y, t] (fractions of the frame, "
      "seconds) on the one meant, one in each shot it is in or several along its way: only the instance holding each "
      "point is taken, followed from there in its shot (ground's points)"}
KEEP = {"type": "array", "items": S.POINT, "minItems": 1, "description": "points [x, y, t] on other instances of the "
        "query (look-alikes beside the one taken out): their pixels, followed from there, are never in the hole, so "
        "where two overlap the front one stays the clip's own (ground's others)"}
CONTEXT = {"type": "object", "description": "a longer cut of the same shot whose first frames are the source's, "
           "{path, frames, start_s, span_s}: more frames show more of the background", "properties": {
               "path": {"type": "string", "description": "the video file"},
               "frames": {"type": "integer", "minimum": 5, "description": "video frames at 24 fps"},
               "start_s": {"type": "number", "minimum": 0, "description": "where in the file it starts (default 0)"},
               "span_s": {"type": "number", "minimum": 0.05, "description": "seconds the frames cover (default "
                          "frames / 24)"}},
           "required": ["path", "frames"], "additionalProperties": False}
OUT = {"type": "string", "description": "the file to write (default under runs/harness/layers/)"}
SHOTS = {"type": "array", "items": S.SECONDS, "minItems": 1, "description": "[t0, t1] seconds of each shot the subject "
         "is in (find_shots): every query is tracked in each shot on its own, since the tracker loses an object at a "
         "cut, and nothing changes outside them (default: the whole clip as one shot)"}
LEAVE = {**S.QUERIES, "description": "detector queries of parts inside the subject's outline that are not the subject "
         "(a face and hands inside a person's; a garment's outline leaves them out): left as they are, but an instance "
         "is no part in the frames where it is the subject itself (the whole person a detector boxes for \"hands\" in "
         "a wide shot, a hand the tracker carried onto the subject)"}
SELECT = {"type": "string", "enum": ["dominant", "bright", "neutral", "all"]}
SOURCE_RGB = {**S.RGB, "description": "Optional old hue in 0..1 for selective recolouring. Omit select. "
              "For neutral surfaces use select=bright or neutral."}
EXPECT = {"type": "string", "description": "visible features for the look check, useful when the prompt "
          "includes names or attributes that cannot be seen (default phrase)"}
GUARDS = {"wide": (0.02, 1), "touch": (0.02, 0), "tight": (0.3, 0)}        # (share of a cell, cells grown)
NAMED_LEAST = 0.25     # Use the dominant colour class when too few pixels match the named source hue.
NEEDS_OPENCV = ("cast", "draft_tint", "layer_remove", "plate_complete", "composite", "layer_retouch", "restyle_by_draft",
                "remove_by_layers")                                         # freedirector.layers is OpenCV's
CHAIN = {k: v for k, v in S.queue_params(3600).items() if k in ("worker", "timeout")}
CHAIN_ID = {"type": "string", "description": "the chain's name: its jobs' ids start with it (default: each job's id "
            "derived from its content)"}
SEEDS = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1}
PICK = {"type": "string", "enum": ["all", "surest"], "description": "each instance of the query followed on its own "
        "and taken: all, or the surest (the detector's scores summed over the frames it is followed in); with `at`, "
        "the ones at its points (the outline holding the point in that frame, else the nearest within a fifth of the "
        "frame: one car of several in a lane). Where the tracker lets go of one between two sightings, the frame is "
        "asked again and a short lapse is bridged along its path (`subject` in the result says which frames were: "
        "redetected, bridged; which lie behind what is kept: hidden; and which show it with nothing taken out: "
        "uncovered), and the others are kept (`others`)"}
ALSO = {**S.QUERIES, "description": "detector queries of what goes with the subject and is taken as one with it: "
        "their instances that ride along with it (near it in most frames that show both, keeping their place on it: "
        "the rider on a horse, the men on a cart, not the ones watching or passing); each instance is followed on "
        "its own, as with `pick`"}
OTHERS = {"type": "boolean", "description": "with `pick` or `also`, keep the others (default true): every instance of "
          "the query and of `also` that is not taken, and every person the detector finds, within reach of the "
          "subject, is left as it is where the hole's margin, the cast or what is carried would bite into it (a "
          "bystander's feet, the car behind, a spectator who crosses in front; a thin strand of its outline lying on "
          "the subject, a wheel's rim beside an arm, is the subject's)"}
# Instance selection is shared by the cast and every removal. Camera reach is in frames,
# independent of the cast tool's shadow reach in pixels.
REMOVAL_SUBJECT = dict(
    pick={**PICK, "description": PICK["description"] + "; default: the query tracked as one (every instance, or "
          "the one at each of `at`'s points)"},
    also=ALSO, others=OTHERS)
REMOVAL_MOTION = dict(
    flow={"type": "string", "enum": ["dis", "raft"], "description": "camera track (and keys' far places): the dense "
          "flow it measures, dis (OpenCV's, default) or raft (torchvision's RAFT, on the GPU: steadier on plain ground "
          "and at fast motion); kept per clip, so it is measured once"},
    parts={"type": "boolean", "description": "camera keys: the path is fitted part by part round the hole, each part "
           "of the scene with its own (a facade, the road before it and the far side of the street slide past a "
           "travelling camera each its own way; default false: one path for the whole background and the mesh for "
           "what is left)"},
    reach={"type": "integer", "minimum": 0, "description": "camera keys: a place that no key frame within this many "
           "frames shows (the ground under an object the camera follows) is filled camera track's way instead, "
           "followed along the completed flow (`flow`), where the path across so many frames would bring what lies "
           "beside it (default 0: key frames only)"},
    aligned={"type": "boolean", "description": "camera track: what the flow chained over many frames is off by is "
             "measured on the ring round the hole in each source frame (which shows the truth there) and taken out "
             "across the hole, so a far source frame's window or kerb lands where it belongs (default false: about "
             "twice the time)"})
KEPT_REACH = 48        # px round the subject in which the others are kept (_front)
FRONT = 3              # the version of what is kept round the subject (its cache)
TRACKS = 4             # the version of the repairs on the tracker's outlines (their cache)


def _dir():
    return os.path.join(client.OUT, "layers")


def _key(name, path):
    """Source identity. Bind it to the actual decoded pixels before looking up a layer."""
    return [name, os.path.realpath(path), os.stat(path).st_mtime_ns, ENV.SEGMENTER.value]


class _FrameKey(tuple):
    """A fingerprint shared by nested readers of one immutable, decoded input."""


def _frame_key(key, frames):
    if isinstance(key, _FrameKey):
        return key
    import hashlib
    import numpy as np
    # Bind crops, padding and tails too. Never keep a reference to the clip or
    # memoize by array identity: the next call may reuse the same backing store.
    h = hashlib.sha256()
    for frame in frames:
        h.update(np.ascontiguousarray(frame))
    return _FrameKey((key, frames.shape, frames.dtype.str, h.hexdigest()))


_LOAD_META = ContextVar("_layertools_load_meta", default=None)


@stage("load_frames")
def _frames(source):
    """A take's own pixels, uint8 [N, H, W, 3] (an import's clip as it was fitted to the canvas, not its
    reconstruction: from the clip while it is where the import's record says, else from the import's own copy of
    those frames, as in a home moved to another machine; another take's video), and the key of masks made on them."""
    from freedirector.codecs import clip, viz
    from freedirector.harness.verification import observations
    from freedirector.harness.rendering.film import _source_box
    owner = T._finished(source)
    job = owner["job"]
    w, h, n = T._canvas(source)
    box = _source_box(owner) if job["kind"] == "import" else None
    meta = _LOAD_META.get()
    mode, imp = observations.resolve_source_input(source, owner=owner)
    if imp:
        info = {}
        frames = clip.load(imp, job.get("start_s", 0.0), n, job.get("span_s"), w, h,
                           canvas=True, pad=box is not None, record=info)
        if info.get("source_box") != box:
            raise ToolError("The source dimensions no longer match the recorded padded import")
        if meta is not None:
            meta["owner"], meta["source_input"], meta["loaded_tail"] = owner, mode, info.get("tail_frames")
        frames = frames.numpy()
        return frames, _frame_key(_key(source, imp) + ([box] if box else []), frames)
    path = client.video(source)
    if meta is not None:
        meta["owner"], meta["source_input"], meta["loaded_tail"] = owner, mode, None
    frames = viz.read_video(path)[:n]
    return frames, _frame_key(_key(source, path), frames)


def _context(ctx, w, h, box=None):
    from freedirector.codecs import clip
    path = os.path.abspath(os.path.expanduser(ctx["path"]))
    if not os.path.exists(path):
        raise ToolError(f"context: no video at {path}")
    info = {}
    frames = clip.load(path, ctx.get("start_s", 0.0), ctx["frames"], ctx.get("span_s"), w, h,
                       record=info, pad=box is not None)
    if info.get("source_box") != box:
        raise ToolError("Use context at the same native dimensions as the padded import")
    return frames.numpy(), path


@stage("flow")
def _flows(key, frames, model="dis"):
    """The flow between neighbouring frames, both ways (layers.flows), made once per clip and model and kept beside
    the masks (half floats: a hundredth of a pixel at the speeds a camera moves): RAFT runs on the GPU, so a
    removal that reads it again, on another object or after a change of masks, does not need the GPU a second time,
    and a caller that makes the flows first (under the GPU lock) can fill on the CPU afterwards."""
    import numpy as np
    from freedirector import layers
    if ENV.FLOW_CACHE_MIB.value > 0:
        from freedirector.harness.composition.removal import host_flows
        dev = T._device() if model == "raft" else None
        return host_flows(frames, model, ENV.FLOW_CACHE_MIB.value << 20, device=dev[0] if dev else None)
    # The same shot can have different pixels after shadow lifting.
    stamp = _frame_key([key, model], frames)
    path = T._writable(os.path.join(_dir(), f"flows_{model}_{T._digest(stamp, 24)}.npz"))
    if os.path.exists(path):
        with stage("load_flow"), np.load(path) as z:
            return z["fwd"].astype(np.float32), z["bwd"].astype(np.float32)
    dev = T._device() if model == "raft" else None
    device = dev[0] if dev else None
    with stage("estimate_flow"):
        fwd, bwd = layers.flows(frames, model) if device is None else layers.flows(frames, model, device=device)
    with stage("store_flow"), client.atomic_output(path) as temp:
        np.savez_compressed(temp, fwd=fwd.astype(np.float16), bwd=bwd.astype(np.float16))
    return fwd, bwd


def _tracked(per, frames, query, opts, subject=None, *, concept=False):
    """The tracker's pixels of a query in `frames`. It loses a subject across a fast pan or a cut: a run of frames
    without it is looked at again on its own (the detector seeds inside the run, the tracker follows there). With
    `subject` (bool [N, H, W]; the query names parts of it), each instance is followed on its own and dropped in each
    frame where it is the subject itself (regions.not_target): in a wide shot the detector boxes a whole person for
    "hands", and the tracker can carry a hand onto the subject for a while."""
    import numpy as np
    from freedirector.vision import regions

    def attached(mask):
        if subject is None or not concept:
            return mask
        # Both trackers can return the owner along with unrelated matches.
        # Apply not_target's half-union test inside each visible owner so
        # other matches cannot dilute the overlap or count as protection.
        area = subject.sum((1, 2))
        overlap = (mask & subject).sum((1, 2))
        usable = (area == 0) | ((overlap > 0) & (2 * overlap < area))
        return mask & usable[:, None, None]

    # Both trackers get the same query. A box around a part can seed its owner,
    # so try the named pixels first for a fixed outline.
    if concept and getattr(per, "sam3", None) is not None:
        with stage("text_masks"):
            mask = regions.concept_masks(per, frames, query, all=opts.all)
        if mask.any():
            return attached(mask)

    def track(i, j):
        if subject is None:
            return regions.track_masks(per, frames[i:j], query, opts)
        out = np.zeros(frames[i:j].shape[:3], bool)
        if opts.all:
            # Reuse the unfiltered instances. Which ones cover the subject can change every frame.
            tracks = regions.instance_tracks(per, frames[i:j], query)
        else:
            seed = regions.tracker_seed(per, frames[i:j], query, opts)
            tracks = (per.video_masks(frames[i:j], seed[0], box[None]) for box in seed[1]) if seed else ()
        for m in tracks:
            out |= np.stack([regions.not_target([a], b) for a, b in zip(m, subject[i:j])])
        return out

    px = track(0, len(frames))
    empty = ~px.any((1, 2))
    if px.any() and empty.any():
        i, n = 0, len(px)
        while i < n:
            if not empty[i]:
                i += 1
                continue
            j = i
            while j < n and empty[j]:
                j += 1
            if j - i >= 3:
                px[i:j] = track(i, j)
            i = j
    return attached(px)


def _mark(px):
    """A digest of a mask's pixels, which a cache made against it is keyed by."""
    import hashlib
    import numpy as np
    return hashlib.sha256(np.packbits(px).tobytes()).hexdigest()[:16]


def _point_key(at, shots):
    # Older point caches could cross a cut, including when a point fell between selected shots.
    return ([at, "shot-frames-v2"] if shots else [at]) if at else []


def _frame_index(seconds, what="time"):
    """Convert seconds to an exact 24 fps frame index without letting finite * FPS overflow to infinity."""
    if type(seconds) is int:
        return seconds * T.FPS
    if type(seconds) is float:
        scaled = seconds * T.FPS
        if math.isfinite(scaled):
            return round(scaled)
    raise ToolError(f"{what} {seconds!r} is not a representable {T.FPS} fps frame time")


def _point_groups(at, spans):
    """Group by displayed frame, with exclusive ends even at adjacent cuts."""
    groups = [[] for _ in spans]
    for point in at or ():
        frame = _frame_index(point[2], "Point time")
        indices = [i for i, (lo, hi) in enumerate(spans) if lo <= frame < hi]
        if len(indices) != 1:
            try:
                shown = str(frame)
            except ValueError:
                shown = None
            where = f" at frame {shown}" if shown is not None else ""
            raise ToolError(f"Point{where} must be inside exactly one selected shot [first,end)")
        groups[indices[0]].append(list(point))
    return groups


@stage("track_pixels")
def _pixels(key, frames, query, all=False, box=None, shots=None, subject=None, at=None, *, concept=False):
    """Tracked pixels of a query in `frames`, bool [N, H, W] (cached by the frames' key, the query and options); with
    shots, tracked in each shot on its own and empty outside them; with subject, the parts of it (_tracked); with at,
    only the instance holding each point, followed from it through the shot holding its time."""
    import numpy as np
    from freedirector.vision import regions
    key = _frame_key(key, frames)
    selection = [len(frames)] + ([shots] if shots else []) + _point_key(at, shots)
    if concept and not at:
        selection.append("exact concept track")
    if subject is not None:
        with stage("hash_subject"):
            selection += ["attached parts" if concept and not at else "parts by frame", _mark(subject)]

    def cached(crop):
        digest = T._digest([key, query, bool(all), crop, *selection], 24)
        return os.path.join(_dir(), f"px_{T._slug(query)}_{digest}.npz")

    # The box clips the result after tracking. Keep one uncut track for all subsequent crops.
    from freedirector.layers.masks import drop_specks
    path = cached(None)
    if os.path.exists(path):
        with stage("read_pixel_cache"):
            px = regions.load_pixels(path)
    elif box is not None and os.path.exists(cached(box)):
        with stage("read_pixel_cache"):
            px = regions.load_pixels(cached(box))
        with stage("clean_pixels"):
            return drop_specks(px)  # pre-existing cropped cache
    else:
        px = _track_pixels(frames, query, all, shots, subject, at, concept=concept)
        with client.atomic_output(T._writable(path)) as temp:
            regions.save_pixels(temp, px)
    with stage("clean_pixels"):
        px = drop_specks(px)
    if box is not None:
        h, w = px.shape[1:]
        inside = np.zeros((h, w), bool)
        inside[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)] = True
        px = px & inside
    return px


def _track_pixels(frames, query, all, shots, subject, at, *, concept=False):
    import numpy as np
    from freedirector.vision import regions

    spans = [regions.frame_span(s, len(frames)) for s in shots or ()]
    windows = spans or [(0, len(frames))]
    groups = _point_groups(at, windows)
    per, opts = T._perception(), regions.options(all=bool(all))
    if at:
        px = np.zeros(frames.shape[:3], bool)
        for (lo, hi), points in zip(windows, groups):
            for point in points:
                index = min(hi-lo-1, max(0, round(point[2] * regions.FPS)-lo))
                px[lo:hi] |= regions.track_masks(per, frames[lo:hi], query, regions.options(near=point), at=index)
    elif shots:
        px = np.zeros(frames.shape[:3], bool)
        for lo, hi in spans:
            if hi > lo:
                px[lo:hi] |= _tracked(per, frames[lo:hi], query, opts, None if subject is None else subject[lo:hi],
                                     concept=concept)
    else:
        px = _tracked(per, frames, query, opts, subject, concept=concept)
    return px


def _whole(key, frames, query, all=False, shots=None, at=None):
    """A subject's whole outline per frame: the tracker's pixels, and with them the detector's own mask of the query
    in each frame where the two agree on the object (they overlap by a third). The tracker follows what it was shown
    on its first frame and can leave out a head or a limb that looks different later; the detector, asked frame by
    frame, boxes the whole animal. With at, the instance at the points (_pixels)."""
    from freedirector.vision import measure, regions
    key = _frame_key(key, frames)
    digest = T._digest([key, query, bool(all), len(frames)] + ([shots] if shots else []) + _point_key(at, shots), 24)
    path = T._writable(os.path.join(_dir(), f"whole_{T._slug(query)}_{digest}.npz"))
    if os.path.exists(path):
        return regions.load_pixels(path)
    px = _pixels(key, frames, query, all, None, shots, at=at).copy()
    per, opts = T._perception(), regions.options(all=bool(all))
    opts.query = query
    with stage("frame_masks"), measure.image_mask_batch():
        for i, f in enumerate(frames):
            if not px[i].any():
                continue
            m, _ = regions.frame_masks(per, f, opts)
            inter, union = (m & px[i]).sum(), (m | px[i]).sum()
            if union and inter / union > 1 / 3:
                px[i] |= m
    with client.atomic_output(path) as temp:
        regions.save_pixels(temp, px)
    return px


def _union(key, frames, queries, all=True, box=None, shots=None, subject=None, at=None, *, report=None, concept=False):
    """Every instance of the queries' tracked pixels, bool [N, H, W] (with subject, the parts of it: _tracked; with
    at, the first query's instance at the points, the others' every instance). For tint, report each part before
    combining the masks."""
    import numpy as np
    out = np.zeros(frames.shape[:3], bool)
    for k, q in enumerate(queries or []):
        px = _pixels(key, frames, q, all, box, shots, subject, at=None if k else at, concept=concept)
        if report is not None:
            report("leave", q, px)
        out |= px
        del px
    return out


def _held(key, frames, queries, subject, shots=None, *, report=None, out=None, concept=False):
    """The protected queries' pixels an edit of `subject` leaves as they are, bool [N, H, W]: each query's off the
    subject, and on it too where the query lies mostly inside the subject's outline and covers less than half of it
    (trousers inside the outline the detector drew round a whole tracksuit for its jacket), with 4 px round it (the
    two outlines part by a pixel or two along its edge, and the paint reaches 2 px past the subject's), not where it
    holds the subject (a person wearing the robe). Judged over the whole clip, so the choice does not flicker.
    For tint, report each effective mask and add it to the parts already in out."""
    import numpy as np
    from freedirector import layers
    if out is None:
        out = np.zeros(subject.shape, bool)
    for q in queries or []:
        px = _pixels(key, frames, q, all=True, shots=shots, concept=concept)[:len(subject)]
        on = np.count_nonzero(px & subject)
        attached = np.count_nonzero(px) < 2 * on < np.count_nonzero(subject)
        px = layers.grow(px, 4) if attached else px & ~subject
        if report is not None:
            report("protect", q, px)
        out |= px
        del px
    return out


# --- instances: each one of the query followed on its own, the ones taken, and what is kept round them -------------

def _detection_path(key, frames, query):
    digest = T._digest([_frame_key(key, frames), query, bool(ENV.LAYER_BOXES_MANY.value)], 24)
    return T._writable(os.path.join(_dir(), f"det_{T._slug(query)}_{digest}.npz"))


def _valid_detections(boxes, scores):
    import numpy as np
    return (scores.ndim == 1 and boxes.shape == (len(scores), 4)
            and boxes.dtype.kind == scores.dtype.kind == "f"
            and np.isfinite(boxes).all() and np.isfinite(scores).all()
            and ((0 <= scores) & (scores <= 1)).all()
            and ((0 <= boxes) & (boxes <= 1)).all()
            and (boxes[:, :2] <= boxes[:, 2:]).all())


# Bound optional staging independently of the detector's own LRU. Large
# requests use the single-query path without holding several clips of boxes.
_GROUP_BYTES = 16 << 20
_GROUP_ROWS = 16384


def _save_detections(path, out):
    import numpy as np
    at = np.concatenate([np.full(len(s), i) for i, (_, s) in enumerate(out)] + [[]]).astype(int)
    with client.atomic_output(path) as temp:
        np.savez_compressed(temp, frame=at, boxes=np.concatenate([b for b, _ in out] + [np.zeros((0, 4))]),
                            scores=np.concatenate([s for _, s in out] + [np.zeros(0)]))


def _detect_together(key, frames, queries):
    """Warm only missing, already required detections. The normal readers recheck their own keys."""
    from collections.abc import Mapping
    import numpy as np
    from PIL import Image
    if not ENV.LAYER_BOXES_MANY.value or len(queries) > 16:
        return
    key = _frame_key(key, frames)
    paths = {q: _detection_path(key, frames, q) for q in queries}
    missing = [q for q, path in paths.items() if not os.path.exists(path)]
    if len(missing) < 2 or len(missing) * len(frames) > _GROUP_ROWS:
        return
    remaining = _GROUP_BYTES
    rows = {q: [] for q in missing}
    try:
        many = getattr(T._perception(), "boxes_many", None)
        if not callable(many):
            return
        for frame in frames:
            found = many(Image.fromarray(frame), missing, threshold=0.3)
            if not isinstance(found, Mapping) or set(found) != set(missing):
                return
            for q in missing:
                b, s = found[q]
                b, s = np.asarray(b), np.asarray(s)
                remaining -= (b.size + s.size) * np.dtype(np.float64).itemsize
                if remaining < 0 or not _valid_detections(b, s):
                    return
                rows[q].append((b.astype(np.float64), s.astype(np.float64)))
    except Exception:
        # An unsupported or incomplete grouped predictor must not turn a failure
        # into an empty protective mask. Retry through the original single calls.
        return
    for q in missing:
        _save_detections(paths[q], rows[q])


def _detections(key, frames, query):
    """The detector's boxes (0..1) and scores of a query in every frame: a list of ([k, 4], [k]) (cached)."""
    from zipfile import BadZipFile
    import zlib
    import numpy as np
    from PIL import Image
    path = _detection_path(key, frames, query)
    if os.path.exists(path):
        try:
            with np.load(path, allow_pickle=False) as z:
                at, b, s = z["frame"], z["boxes"], z["scores"]
            if (at.ndim == 1 and at.dtype.kind in "iu" and s.shape == at.shape
                    and np.all((at >= 0) & (at < len(frames))) and _valid_detections(b, s)):
                return [(b[at == i].reshape(-1, 4), s[at == i]) for i in range(len(frames))]
        except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError, zlib.error):
            pass  # Rebuild an unreadable entry through the single-query path.
    per = T._perception()
    out = []
    for f in frames:
        b, s = per.boxes(Image.fromarray(f), query, threshold=0.3)
        b, s = np.asarray(b, np.float64), np.asarray(s, np.float64)
        if b.shape == (0,):
            b = b.reshape(0, 4)
        if not _valid_detections(b, s):
            raise ToolError("Invalid detector boxes or scores")
        out.append((b, s))
    _save_detections(path, out)
    return out


def _covers(mask, box, w, h):
    """Whether a tracked outline [H, W] is the object of a detector's box (0..1): their boxes overlap by 0.3 of
    their union, or the box holds most of the outline and the outline fills a fair part of the box."""
    from freedirector import layers
    own = layers.box_of(mask)
    if own is None:
        return False
    px = [box[0] * w, box[1] * h, box[2] * w, box[3] * h]
    if layers.box_iou(own, px) >= 0.3:
        return True
    x0, y0, x1, y1 = (int(round(v)) for v in px)
    inside = mask[max(y0, 0):y1, max(x0, 0):x1].sum()
    return inside >= 0.6 * mask.sum() and inside >= 0.2 * max((x1 - x0) * (y1 - y0), 1)


_MOST, _START = 10, 0.35


def _track_path(key, frames, query, box, most=_MOST, start=_START):
    digest = T._digest([_frame_key(key, frames), query, box, most, start, bool(ENV.LAYER_BOXES_MANY.value)], 24)
    path = T._writable(os.path.join(_dir(), f"tracks{TRACKS}_{T._slug(query)}_{digest}.npz"))
    return path, digest


def _tracks(key, frames, query, box=None, most=_MOST, start=_START):
    """Every instance of a query followed on its own, (tracks bool [K, N, H, W], facts per instance), surest first.
    The detector looks at every frame; its boxes, best first, each start the tracker unless an instance already
    followed is that box in that frame (so an object that comes into view late, or one the tracker let go of and
    nobody picked up, is followed from where it is seen), up to `most` instances from boxes scoring `start` or more
    (with `box`, only those whose centre is in it). An instance's frames where its outline is not to be trusted
    (layers.lapses: gone between two sightings, halved, or swollen onto something else) are asked again: the
    detector's box in that frame where the instance should be, outlined by the segmenter; failing that, the frames
    of a short lapse are bridged along its path (layers.bridge), and a long one is left empty and said so. facts:
    score (the detector's scores summed over the frames it is the box in), frames (shown), redetected, bridged and
    lost (frame lists)."""
    import json
    import numpy as np
    from PIL import Image
    from freedirector import layers
    n, h, w = frames.shape[:3]
    key = _frame_key(key, frames)
    path, digest = _track_path(key, frames, query, box, most, start)
    load = lambda z, k: np.unpackbits(z["bits"])[:k * n * h * w].reshape(k, n, h, w).astype(bool)
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as z:
            return load(z, int(z["k"])), json.loads(str(z["facts"]))
    dets = _detections(key, frames, query)
    inside = lambda b: box is None or (box[0] <= (b[0] + b[2]) / 2 <= box[2] and box[1] <= (b[1] + b[3]) / 2 <= box[3])
    dets = [(b[[inside(x) for x in b]].reshape(-1, 4), s[[inside(x) for x in b]]) for b, s in dets]
    raw = T._writable(os.path.join(_dir(), f"rawtracks_{T._slug(query)}_{digest}.npz"))
    if os.path.exists(raw):                                       # the tracker's own outlines, before any repair
        with np.load(raw, allow_pickle=False) as z:
            tracks = list(load(z, int(z["k"])))
    else:
        tracks = _follow(frames, dets, most, start)
        with client.atomic_output(raw) as temp:
            np.savez_compressed(temp, k=len(tracks), bits=np.packbits(np.array(tracks, bool).ravel()))

    def asked(i, t, want, a, b2):
        """The segmenter's outline of the detector's box in frame i that is where the instance should be (`want`),
        not another instance's, and of a likely size; None if there is none."""
        boxes, _ = dets[i]
        px = boxes * np.array([w, h, w, h]) if len(boxes) else boxes
        fit = [layers.box_iou(want, p) for p in px]
        if not fit or max(fit) < 0.25:
            return None
        c = int(np.argmax(fit))
        if any(o is not t and layers.box_of(o[i]) is not None and layers.box_iou(layers.box_of(o[i]), px[c]) > fit[c]
               for o in tracks):
            return None                                           # that box is another instance's
        m = T._perception().masks(Image.fromarray(frames[i]), boxes[c][None])[0]
        areas = [t[x].sum() for x in (a, b2) if x is not None]
        return m if areas and 0.3 * np.mean(areas) <= m.sum() <= 3.0 * np.mean(areas) else None

    facts = []
    for t in tracks:
        redone = []
        # the tracker that lets go for good: the frames after its last sighting (and before its first) asked one by
        # one while the detector's box goes on from where it was
        for step in (1, -1):
            life = np.flatnonzero(t.any((1, 2)))
            i = life[-1] + 1 if step == 1 else life[0] - 1
            while 0 <= i < n and not t[i].any():
                m = asked(i, t, layers.box_of(t[i - step]), i - step, None)
                if m is None:
                    break
                t[i] = m
                redone.append(int(i))
                i += step
        bad = layers.lapses(t)
        for i in np.flatnonzero(bad):
            want, a, b2 = layers.predicted(t, bad, i)
            m = None if want is None else asked(i, t, want, a, b2)
            if m is not None:
                t[i], bad[i] = m, False
                redone.append(int(i))
        bridged_t, bridged = layers.bridge(t, bad)
        t[:] = bridged_t
        lost = bad & ~bridged
        swollen = lost & (t.reshape(n, -1).sum(1) > 0)
        t[swollen] = False                                        # an outline that took something else is no outline
        score = 0.0
        for i, (bx, s) in enumerate(dets):
            hits = [s[j] for j in range(len(s)) if t[i].any() and _covers(t[i], bx[j], w, h)]
            score += max(hits) if hits else 0.0
        facts.append({"score": round(float(score), 2), "frames": int(t.any((1, 2)).sum()), "redetected": sorted(redone),
                      "bridged": np.flatnonzero(bridged).tolist(), "lost": np.flatnonzero(lost).tolist()})
    order = sorted(range(len(tracks)), key=lambda k: -facts[k]["score"])
    tracks = np.stack([tracks[k] for k in order]) if tracks else np.zeros((0, n, h, w), bool)
    facts = [facts[k] for k in order]
    with client.atomic_output(path) as temp:
        np.savez_compressed(temp, k=len(tracks), bits=np.packbits(tracks.ravel()), facts=json.dumps(facts))
    return tracks, facts


def _follow(frames, dets, most, start):
    """The tracker's outlines of every instance, a list of bool [N, H, W]: each detector box (dets: per frame
    (boxes, scores)) scoring `start` or more, best first, starts the tracker unless an instance already followed is
    that box in that frame, up to `most`; an outline that is mostly another's again (the same thing seen from
    another frame) is dropped."""
    import numpy as np
    n, h, w = frames.shape[:3]
    per = T._perception()
    seeds = sorted(((float(s[j]), i, j) for i, (b, s) in enumerate(dets) for j in range(len(s)) if s[j] >= start),
                   reverse=True)
    tracks = []
    for _, i, j in seeds:
        b = dets[i][0][j]
        if len(tracks) >= most or any(_covers(t[i], b, w, h) for t in tracks):
            continue
        t = per.video_masks(frames, i, b[None])
        if not t[i].any():
            continue
        twin = False
        for u in tracks:
            both = t.any((1, 2)) & u.any((1, 2))
            if both.any():
                iou = (t & u)[both].sum((1, 2)) / np.maximum((t | u)[both].sum((1, 2)), 1)
                twin |= bool((iou > 0.5).mean() > 0.5)
        if not twin:
            tracks.append(t)
    return tracks


def _chosen(tracks, pick="all", near=None):
    """The indices of the instances taken: those at the `near` points [x, y, frame] (the outline holding the point
    in that frame, else the nearest outline's centre within a fifth of the frame), else the surest, else all."""
    import numpy as np
    k, n, h, w = tracks.shape
    if not k:
        return []
    if near:
        out = []
        for x, y, f in near:
            f = int(min(max(f, 0), n - 1))
            px, py = int(min(x * w, w - 1)), int(min(y * h, h - 1))
            holds = [i for i in range(k) if tracks[i, f, py, px]]
            if holds:
                out.append(min(holds, key=lambda i: tracks[i, f].sum()))
                continue
            dist = [np.hypot(*(np.argwhere(tracks[i, f]).mean(0) - [py, px])) / max(h, w) if tracks[i, f].any()
                    else np.inf for i in range(k)]
            if min(dist) <= 0.2:
                out.append(int(np.argmin(dist)))
        return sorted(set(out))
    return list(range(k)) if pick == "all" else [0]


@stage("foreground_guard")
def _front(key, frames, queries, subject, real, where):
    """What is kept as it is round the subject: per frame the segmenter's outline of every box the detector finds
    for the queries that is not the subject itself (under half of it on the subject), off the subject's outline
    where it was seen (`real`, not carried over a lapse) and its outermost 4 px, whole pieces within KEPT_REACH px
    of `where` (the subject, with the places where a lost instance should be), bool [N, H, W] (cached). A "person"
    that touches the subject and starts at its feet hangs from them: its reflection in water or a wet floor, which
    goes with it, not a bystander."""
    import numpy as np
    from PIL import Image
    from freedirector import layers
    from freedirector.vision import regions
    n, h, w = subject.shape
    if not queries or not where.any():
        return np.zeros_like(subject, dtype=bool)
    # Distinct instances can have identical area. Both the visible and bridged supports affect protection.
    key = _frame_key(key, frames)
    digest = T._digest([key, sorted(set(queries)), subject.shape, _mark(subject), _mark(real), _mark(where),
                        bool(ENV.LAYER_BOXES_MANY.value)], 24)
    path = T._writable(os.path.join(_dir(), f"front{FRONT}_{digest}.npz"))
    if os.path.exists(path):
        return regions.load_pixels(path)
    per = T._perception()
    ordered = sorted(set(queries))
    if len(ordered) > 1:
        _detect_together(key, frames, ordered)
    found = [_detections(key, frames, q) for q in ordered]
    out = np.zeros((n, h, w), bool)
    from freedirector.vision import measure
    with measure.image_mask_batch():
        for i in range(n):
            if not where[i].any():
                continue
            boxes = np.concatenate([d[i][0] for d in found]).reshape(-1, 4)
            if not len(boxes):
                continue
            zone = layers.grow(where[i], KEPT_REACH)
            x0, y0, x1, y1 = (layers.box_of(zone) / np.array([w, h, w, h])).tolist()
            boxes = boxes[(boxes[:, 2] >= x0) & (boxes[:, 0] <= x1) & (boxes[:, 3] >= y0) & (boxes[:, 1] <= y1)]
            if not len(boxes):
                continue
            rows = np.flatnonzero(subject[i].any(1))
            feet = rows[-1] - 0.1 * (rows[-1] - rows[0]) if len(rows) else h
            near = layers.grow(subject[i], 6)
            for m in per.masks(Image.fromarray(frames[i]), boxes):
                if not (m.any() and (m & subject[i]).sum() < 0.5 * m.sum() and (m & zone).any()):
                    continue
                if (m & near).any() and np.flatnonzero(m.any(1))[0] >= feet:
                    continue                                          # hangs from its feet: its reflection, not a bystander
                out[i] |= m
            out[i] &= ~layers.grow(real[i], 4)
    with client.atomic_output(path) as temp:
        regions.save_pixels(temp, out)
    return out


def _instances(key, frames, query, box=None, also=None, pick="all", near=None, others=True):
    """One shot's subject, each instance followed on its own, and what is kept round it: (subject, front, facts),
    bool [N, H, W] each. The instances of the query taken (_chosen of _tracks), with the instances of `also` that
    ride along with them (layers.riding: near them in most frames that show both; then in each frame where they
    are near, layers.touching; an instance of the query itself that rides along, a bike the detector split from
    its rider, is taken too), and, with `others`, what is kept (_front: the instances of the query and of `also`
    not taken, and every "person"). Where an instance was bridged over a lapse, what is kept wins over the carried
    outline; a lapse that could not be bridged lies behind what is kept (hidden: most of where the instance should
    be is kept) or is uncovered. facts: instances (found), taken, riding, redetected, bridged, hidden and uncovered
    (frame lists)."""
    import numpy as np
    from freedirector import layers
    key = _frame_key(key, frames)
    # A guard may not run at all, or may have a complete mask on disk.
    # Defer guard-only captions until _front has checked both conditions.
    if also and ENV.LAYER_BOXES_MANY.value:
        with stage("instance_detections"):
            pending = [q for q in dict.fromkeys([query, *also])
                       if not os.path.exists(_track_path(key, frames, q, box)[0])]
            if len(pending) > 1:
                _detect_together(key, frames, pending)
    with stage("subject_tracks"):
        tracks, info = _tracks(key, frames, query, box)
    take = _chosen(tracks, pick, near)
    n, h, w = frames.shape[:3]
    subject = tracks[take].any(0) if take else np.zeros((n, h, w), bool)
    rides = []
    if take and len(take) < len(tracks):                          # the detector splits a bike from its rider
        for k in range(len(tracks)):
            if k not in take and layers.riding(tracks[k], subject):
                take.append(k)
                rides.append(query)
        subject = tracks[take].any(0)
    carried = np.zeros(n, bool)
    for k in take:
        carried[info[k]["bridged"]] = True
    for q in also or []:
        with stage("associated_tracks"):
            more, more_info = _tracks(key, frames, q, box)
        for k in range(len(more)):
            if layers.riding(more[k], subject):
                subject |= layers.touching(more[k], subject, reach=16)
                carried[more_info[k]["bridged"]] = True
                rides.append(q)
    real = subject.copy()
    real[carried] = False
    where = subject.copy()                                        # and where a lost instance should be
    for k in take:
        t = tracks[k]
        life = np.flatnonzero(t.any((1, 2)))
        for i in info[k]["lost"]:
            want = layers.predicted(t, ~t.any((1, 2)), i)[0] if len(life) and life[0] < i < life[-1] else None
            if want is not None:
                x0, y0, x1, y1 = (int(round(v)) for v in want)
                where[i, max(y0, 0):y1, max(x0, 0):x1] = True
    front = _front(key, frames, [query] + list(also or []) + ["person"], subject, real, where) \
        if others and subject.any() else np.zeros((n, h, w), bool)
    # a sliver the segmenter let run from a bystander onto the subject (the rim of a wheel passing behind a
    # spectator's arm) is the subject's, not the bystander's: what is kept on the subject's place is only body
    front &= ~layers.thin(front, where)
    subject[carried] &= ~front[carried]
    hidden, uncovered = set(), set()
    for k in take:
        t = tracks[k]
        life = np.flatnonzero(t.any((1, 2)))
        for i in info[k]["lost"]:
            if not len(life) or not life[0] < i < life[-1]:
                continue
            want = layers.predicted(t, ~t.any((1, 2)), i)[0]
            x0, y0, x1, y1 = (int(round(v)) for v in want)
            part = front[i, max(y0, 0):y1, max(x0, 0):x1]
            if part.size and layers.grow(subject[i], 8)[max(y0, 0):y1, max(x0, 0):x1].mean() >= 0.5:
                continue                                          # another instance taken covers the place
            (hidden if part.size and part.mean() >= 0.6 else uncovered).add(int(i))
    facts = {"instances": len(tracks), "taken": len(take), "riding": rides,
             "redetected": sorted({i for k in take for i in info[k]["redetected"]}),
             "bridged": np.flatnonzero(carried).tolist(), "hidden": sorted(hidden), "uncovered": sorted(uncovered)}
    return subject, front, facts


def _picked(key, frames, query, box=None, also=None, pick="all", at=None, others=True, shots=None):
    """The subject of `pick` (_instances), in each shot on its own (the whole clip without `shots`): (subject, front,
    facts), bool [N, H, W] each, nothing outside the shots. The subject's frames where the outline falls to under
    half its size round them take the whole outlines beside them (layers.mended). With `at`, the instances at its
    points [x, y, t] (the seconds read as the frame there): each shot takes those at its own points, and one
    without any takes none. facts: _instances', frames counted in the clip, and the share of the frame kept
    (`kept_share`)."""
    import numpy as np
    from freedirector import layers
    from freedirector.vision import regions
    n = len(frames)
    spans = [regions.frame_span(s, n) for s in shots] if shots else [(0, n)]
    subject, front = np.zeros(frames.shape[:3], bool), np.zeros(frames.shape[:3], bool)
    facts = {"instances": 0, "taken": 0, "riding": [], "redetected": [], "bridged": [], "hidden": [], "uncovered": []}
    for (lo, hi), points in zip(spans, _point_groups(at, spans)):
        near = None
        if at:
            near = [[x, y, round(t * regions.FPS) - lo] for x, y, t in points]
            if not near:
                continue
        if hi <= lo:
            continue
        s, f, got = _instances(key if (lo, hi) == (0, n) else [key, lo, hi], frames[lo:hi], query, box, also, pick,
                               near, others)
        subject[lo:hi], front[lo:hi] = layers.mended(s), f
        for name, v in got.items():
            facts[name] += [i + lo for i in v] if name not in ("instances", "taken", "riding") else v
    return subject, front, {**facts, "kept_share": round(float(front.mean()), 4)}


@stage("latent_mask")
def _latent_cells(px, min_share=0.05, grow=0, *, packed_width=None):
    """Pixel masks [N, H, W] on the take's 16 px latent grid as a mask spec (a latent_file): each latent frame pools
    the video frames it decodes, a cell is in where they cover min_share of it, grown by `grow` cells."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from freedirector.inference import sampler
    from freedirector.codecs import viz
    n, h, w = px.shape
    if packed_width is not None:
        w = packed_width
    cv = sampler.canvas(w, h, n)
    out = torch.zeros(cv.latent_frames, *cv.latent_hw, dtype=torch.bool)
    for f, own in enumerate(viz.latent_frames(n, cv.latent_frames)):
        pixels = px[own]
        if packed_width is not None:
            pixels = np.unpackbits(pixels, axis=-1, count=w)
        out[f] = F.adaptive_avg_pool2d(torch.from_numpy(pixels.any(0)).float()[None, None],
                                       cv.latent_hw)[0, 0] >= min_share
    if grow:
        out = F.max_pool2d(out.float()[:, None], 2 * grow + 1, 1, grow)[:, 0] > 0.5
    return out


def _paint_coverage(painted, cells):
    """Count changed pixels in selected cells on each decoded frame, before compression."""
    import numpy as np
    from freedirector.codecs import viz
    groups = viz.latent_frames(len(painted), len(cells))
    total = selected = frames = 0
    for own, keep in zip(groups, cells.numpy()):
        # A row of one 16 by 16 cell occupies two bytes in the packed draft mask.
        counts = np.bitwise_count(painted[own]).reshape(len(own), len(keep), 16, keep.shape[1], 2)
        pixels = counts.sum((2, 4))
        covered = pixels[:, keep].sum(1)
        total += int(pixels.sum())
        selected += int(covered.sum())
        frames += int((covered > 0).sum())
    return dict(pixels=selected, excluded=total - selected, frames=frames,
                share=round(selected / max(total, 1), 4))


def _to_latent(px, name, min_share=0.05, grow=0):
    import torch
    path = T._writable(os.path.join(_dir(), name + ".pt"))
    with client.atomic_output(path) as tmp:
        torch.save(_latent_cells(px, min_share, grow), tmp)
    return {"latent_file": path}


def _holds_cell(spec):
    """Whether a latent_file mask holds a cell, its file read as the worker reads it (worker._load_grid)."""
    import torch
    return bool(torch.load(spec["latent_file"], weights_only=True).bool().any())


KINDS = {"shadow": (["shadow"], "darker"), "reflection": (["reflection"], "differs"),
         "all": (["shadow", "reflection"], "both")}


def _cast_seen(key, frames, words, subject, feet):
    """The detector's reading of a subject's cast: (pieces, followed, likely), bool [N, H, W] each. The pieces are
    the tracked pixels of the words ("shadow") that are joined to the subject, and every frame asked on its own (the
    tracker keeps the piece it was started on, one leg's reflection of two; the detector outlines whatever of it
    the frame shows). A runner's reflection or a jumper's shadow leaves the body between steps, so the cast is also
    followed as an object of its own: the tracker starts from the joined pieces' box in the frame where they are
    largest and follows that one thing through the clip (`followed`, as the tracker gives it; `likely`: without the
    frames where it comes out more than twice as large, against the subject's size: a tracker that loses a shadow
    takes the ground). The reading is the pieces and what is likely; _cast's `followed` judges the rest."""
    import numpy as np
    from freedirector import layers
    from freedirector.vision import measure, regions
    key = _frame_key(key, frames)
    digest = T._digest([key, words, feet, _mark(subject), len(frames)], 24)
    path = T._writable(os.path.join(_dir(), f"seen3_{digest}.npz"))
    if os.path.exists(path):
        with np.load(path) as z:
            return z["pieces"], z["followed"], z["likely"]
    per = T._perception()
    n, h, w = subject.shape
    seen = layers.joined(_union(key, frames, words), subject, feet=feet)
    own, likely = np.zeros(seen.shape, bool), np.zeros(seen.shape, bool)
    if seen.any():
        k = int(seen.sum((1, 2)).argmax())
        ys, xs = np.nonzero(seen[k])
        box = np.array([[xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]])
        own = per.video_masks(frames, k, box) & ~subject
        size = subject.sum((1, 2)) / max(subject[k].sum(), 1)       # the cast grows and shrinks with the subject
        likely = own.copy()
        likely[own.sum((1, 2)) > 2.0 * seen[k].sum() * np.maximum(size, 0.25)] = False
    opts = regions.options(all=True)
    with stage("frame_masks"), measure.image_mask_batch():
        for word in words:
            opts.query = word
            for i in np.flatnonzero(subject.any((1, 2))):
                m, _ = regions.frame_masks(per, frames[i], opts)
                seen[i] |= layers.joined(m[None], subject[i:i + 1], feet=feet)[0]
    with client.atomic_output(path) as temp:
        np.savez_compressed(temp, pieces=seen, followed=own, likely=likely)
    return seen, own, likely


READINGS = ("followed", "one_way", "own_shade", "steady", "still", "local")
CAST_READING = ("one_way", "own_shade", "still")    # what cast reads by default besides the two readings


def _cast(key, frames, subject, kind="shadow", camera="static", feet=28, kept=None, reading=(), dark=0.8, reach=64,
          vote=0):
    """A subject's cast in `frames` (one shot) by both readings (layers.cast): (cast [N, H, W], the detector's
    reading, the plate's stray share per frame, facts). The detector's reading first (its "shadow" or "reflection":
    the pieces joined to the subject, and the one thing the tracker follows from them), then the plate built without
    the subject and without that reading, and what differs from it at the subject. camera auto: static where no
    corner of the background travels more than STILL_PX px (a still camera, as layer_remove's auto reads one), moving
    otherwise. kept: the look-alikes kept [N, H, W]; neither their pixels nor a piece nearer to them than to the
    subject (their own shadow) is its cast. `reading` names what else is read (READINGS):
    followed: what the tracker followed is judged over the whole clip (layers.stays): a shade that keeps its ground
    while the subject moves on is the scene's (the shade of a house on the road) and goes, with the pieces that lie
    on it; one whose places are shaded only part of the time moves over the ground with the subject and is its cast
    for certain, whatever its size (the long shadow of a low sun); one that cannot be told counts in the frames
    where its size is likely (as without it). one_way: a shadow falls one way, and a dark piece the other way is
    something else (layers.one_way). own_shade: a shadow's pixels whose ground is as dark in the frames where
    neither the subject nor its cast lies on it are the ground's own shade (layers.own_shade). steady: a frame whose
    cast is far larger or smaller than the frames round it takes theirs, moved with the subject (layers.steady_cast).
    still: a subject that stands still all clip long and seems to cast in under a quarter of its frames casts
    nothing (layers.still_cast). local: the plate made locally round the subject where a long pan leaves it beyond
    the reference plate (layers.cast's local). With `vote`, a pixel the frames within `vote` of it hold on the
    ground more than under the subject goes (layers.voted_cast). dark and reach go to layers.cast."""
    import numpy as np
    from freedirector import layers
    words, how = KINDS[kind]
    pieces, own, likely = _cast_seen(key, frames, words, subject, feet)
    seen = pieces | likely
    moving = lambda covered: layers.motion(frames, ~covered, None, "homography", inset=0)
    cam = moving(layers.grow(subject, 14) | layers.grow(seen, 6)) if camera != "static" else None
    if camera == "auto" and layers.travel(cam, frames.shape[2], frames.shape[1]) <= STILL_PX:
        cam = None
    facts, sure = {}, None
    if "followed" in reading and own.any():
        scene, fixed, _ = layers.stays(own, subject, cam)
        if scene:                                                 # the scene's: off, with the pieces lying on it
            seen = pieces & ~layers.touching(pieces, own, reach=1, share=0.5)
            if cam is not None:
                cam = moving(layers.grow(subject, 14) | layers.grow(seen, 6))
        elif fixed is not None and fixed < 0.35:                  # it moves with the subject: its cast for certain
            sure, seen = own, pieces | own
        facts["followed"] = "the scene's" if scene else "the subject's" if sure is not None else "unsure"
    covered = layers.grow(subject, 14) | layers.grow(seen, 6)
    bg, known = layers.plate(frames, covered, cam)
    found, off = layers.cast(frames, subject, bg, known, cam, how, seen=seen, avoid=kept, sure=sure, dark=dark,
                             reach=reach, local="local" in reading)
    if kept is not None:
        found &= ~(kept | layers.theirs(found, subject, kept))
    if kind == "shadow" and "one_way" in reading:              # a shadow falls one way: a dark thing the other is not it
        found = layers.one_way(found, subject)
    if kind == "shadow" and "own_shade" in reading:            # the ground's own shade is as dark without the subject
        before = found.sum()
        found = layers.own_shade(frames, found, subject, cam)
        facts["scene_shade_dropped"] = round(float(1 - found.sum() / max(before, 1)), 3)
    if "steady" in reading:                                    # one reading from frame to frame
        found, flipped = layers.steady_cast(found, subject)
        facts["steadied_frames"] = np.flatnonzero(flipped).tolist()
    if "still" in reading:                                     # a crowd's dark passing a man who stands still
        found, facts["refused"] = layers.still_cast(found, subject)
    if vote:                                                   # and the same ground under it from frame to frame
        found, voted = layers.voted_cast(found, subject, cam, span=vote)
        facts["voted_frames"] = np.flatnonzero(voted > 0.25).tolist()
    return found, seen, off, facts


@tool("cast", "act", """
What a subject casts on the scene, as pixel masks; no model runs. A shadow or a reflection is not an object: the
tracker's pixels of a walker stop at the shoes, so a removal leaves the shadow walking on alone and a recolour leaves
the old colour in the water. Two readings find it. The detector is asked for the word itself ("shadow",
"reflection"): its pieces at the subject are kept (within a third of its height: a runner's reflection leaves the
body between steps) and followed through the clip as one object. The background plate (as layer_remove builds it:
camera static or moving; auto: static for a still camera, as layer_remove's auto reads one, moving otherwise) shows
each place without the subject, and what is darker than the plate (a shadow) or differs from it (a reflection; kind
all: both, and what the subject carries, a racket) and is joined to the subject is its cast. The cast is both
readings together: the detector outlines a soft shadow the plate only half shows, the
plate finds what the detector has no word for (the spray behind a board) and refuses the detector's large mistakes
(a dark wall, the ground: they are in the plate); where the plate knows nothing (the subject stays in one place, or
the camera's motion is not one homography: frames_without_plate) the detector's reading stands alone. With `keep`
(ground's others), the look-alikes there are no subject, and neither they nor what lies nearer to them than to it
(their own shadow) is its cast. With `pick` or `also`, each instance is followed on its own (as in layer_remove:
the surest by default, or `all`, or those at `at`; what rides along with it), and with `others` the instances not
taken and the people beside it are kept apart from it as `keep`'s are (`subject` in the result). Read by
default too: a shadow falls one way, and a dark piece the other way is something else (a cloud, the sky above a
dog); a shadow's pixels whose ground is as dark in the frames where neither the subject nor its cast lies on it
are the ground's own shade (a kerb, the dark under a ramp, a bush; scene_shade_dropped: the share dropped); and a
subject that stands still all clip long and seems to cast in under a quarter of its frames casts nothing (the dark
of a crowd passing a man who stands; `refused`). `reading` names them, and three more for a given clip:
followed (what the tracker followed is judged over the clip: a shade that keeps its ground while the subject moves
on is the scene's and goes, one that moves over the ground with it is its cast whatever its size, the long shadow
of a low sun; `followed` says which), steady (a frame whose cast is far larger or smaller than the frames round it
takes theirs, moved with the subject; steadied_frames) and local (a plate made round the subject where a long pan
leaves it beyond the reference plate). Each of the three caught what the others missed on some clips and took the
ground on another (followed took a beach's lit foreground for a dog's shadow, steady carried a road read in a few
frames into the others, local took plain road beside a car), so they are not read unless named. With `shots`,
each shot is read on its own; without them a clip whose picture cuts is read in pieces between its cuts (as
layer_remove takes it), and `shots` in the result lists them. Give the masks to layer_remove (`cast`: the shadow goes
with the object), to draft_tint (`cast`: a reflection takes the new colour, and the repair's region covers it) and to
composite (`cast`: the edit is taken there too; with the masks of the new subject's cast, from this tool on the edit,
when the shape changed). Returns the masks (npz), the subject's and the cast's cells on the latent grid (`region`, a
mask spec), an overlay to look at (mp4: the subject red, the cast magenta), the cast's share of the frame and size
against the subject, the share of frames with one, the part of it the detector saw (the rest is the plate's alone)
and how far the plate is off (the median share of stray candidates; frames_without_plate: the share of frames where
it was not used).""", dict(
    source={**S.JOB, "description": "the take or imported clip (or an edit of it, for the new subject's cast)"},
    query={"type": "string", "description": "the subject, e.g. \"person\""},
    kind={"type": "string", "enum": list(KINDS), "description": "shadow (default), reflection, or all (both, and "
          "what the subject carries)"},
    camera={"type": "string", "enum": ["static", "moving", "auto"], "description": "default static; auto: static "
            f"where no corner of the background moves more than {STILL_PX:g} px, moving otherwise, per shot"},
    all={"type": "boolean", "description": "every instance of the query (default: the surest; true before "
         "layer_remove, which takes out every instance)"},
    box=BOX,
    feet={"type": "integer", "minimum": 0, "description": "px below the subject where its shadow may start (default "
          "28: under a board, a wheel)"},
    at=AT, keep={**KEEP, "description": "points [x, y, t] on other instances of the query (look-alikes beside the "
                 "subject): their pixels, followed from there, and their own shadow or reflection are never its cast "
                 "(ground's others)"},
    pick={**PICK, "description": PICK["description"] + "; default with `also`: the surest, or with `all` all of "
          "them (without either, the query is tracked as one)"},
    also=ALSO, others=OTHERS,
    reading={"type": "array", "items": {"type": "string", "enum": list(READINGS)}, "description": "what is read "
             f"besides the two readings, in place of the default {list(CAST_READING)}: one_way, own_shade, still, "
             "followed, steady, local (all six: lab/layers-dyn's cast)"},
    dark={"type": "number", "minimum": 0.4, "maximum": 0.97, "description": "how much darker than the plate a "
          "shadow's clear part is (default 0.8; 0.86-0.90 for the soft shadow of a low evening sun or an overcast "
          "sky)"},
    reach={"type": "integer", "minimum": 8, "description": "px a shadow may run from where it touches the subject "
           "(default 64; 160-240 for a long shadow thrown across a road)"},
    vote={"type": "integer", "minimum": 0, "maximum": 6, "description": "frames each side that weigh each cast pixel, "
          "moved with the subject and moved with the ground (default 0: off; 2 for a subject that runs over lumpy "
          "ground): one the ground holds more than the subject is the shade of a ridge or kerb the reading joined to "
          "the cast in some frames, and goes (voted_frames: the frames that lost over a quarter of their cast). Not "
          "for a jump: the shadow keeps to the ground while the feet leave it"},
    shots=SHOTS, out=OUT), required=["source", "query"])
def cast(source, query, kind="shadow", camera="static", all=False, box=None, feet=28, shots=None, at=None, keep=None,
         pick=None, also=None, others=True, reading=None, dark=0.8, reach=64, vote=0, out=None, dry_run=False):
    _check_at_keep(at, keep)
    check_point_timing(TOOLS["cast"].parameters["properties"],
                       dict(source=source, shots=shots, at=at, keep=keep))
    reading = CAST_READING if reading is None else tuple(sorted(set(reading)))
    given = [source, query, kind, camera, all, box, feet] + ([["shots", shots]] if shots else []) + \
        ([["at", at]] if at else []) + ([["keep", keep]] if keep else []) + \
        ([["pick", pick, also, others]] if pick or also else []) + \
        ([["reading", list(reading)]] if reading != CAST_READING else []) + \
        ([["light", dark, reach, vote]] if (dark, reach, vote) != (0.8, 64, 0) else [])
    stem = os.path.join(_dir(), f"cast_{T._slug(source)}_{T._slug(query)}_{T._digest(given, 8)}")
    path = out or stem + ".npz"
    if dry_run:
        return {"dry_run": True, "out": path}
    import numpy as np
    from freedirector.vision import regions
    from freedirector.codecs import viz
    frames, key = _frames(source)
    n = len(frames)
    spans, pieces = [regions.frame_span(s, n) for s in shots] if shots else [(0, n)], None
    cut = [p for lo, hi in spans for p in _pieces(frames, lo, hi)]       # a plate across a cut holds two pictures
    if len(cut) > len(spans):
        shots = pieces = [[round(a / regions.FPS, 4), round(b / regions.FPS, 4)] for a, b in cut]
        spans = cut
    picked = None
    if pick or also:                        # each instance on its own, and the others kept apart from it
        subject, front, picked = _picked(key, frames, query, box, also, pick or ("all" if all else "surest"), at,
                                         others, shots)
    else:
        subject = _pixels(key, frames, query, all, box, shots, at=at)
    kept = _pixels(key, frames, query, True, None, shots, at=keep) if keep else None
    subject, kept = _exclude_kept(subject, kept, source, query, at=at, keep=keep,
                                  extra_kept=front if picked is not None else None)
    found, seen, off, facts = np.zeros_like(subject), np.zeros_like(subject), np.zeros(n, np.float32), {}
    for lo, hi in spans:
        if subject[lo:hi].any():
            found[lo:hi], seen[lo:hi], off[lo:hi], got = _cast([key, lo, hi], frames[lo:hi], subject[lo:hi], kind,
                                                               camera, feet, None if kept is None else kept[lo:hi],
                                                               reading, dark, reach, vote)
            for name, v in got.items():                       # frames counted in the clip, one word per shot
                if name.endswith("_frames"):
                    facts[name] = facts.get(name, []) + [i + lo for i in v]
                else:
                    facts.setdefault(name, []).append(v)
    for name, v in list(facts.items()):
        if not name.endswith("_frames") and len(spans) == 1:
            facts[name] = v[0]
    np.savez_compressed(T._writable(path), cast=found, subject=subject, kind=kind)
    look = frames.copy()
    for m, c in ((found, (255, 0, 255)), (subject, (255, 0, 0))):
        look[m] = (0.45 * look[m] + 0.55 * np.array(c)).astype(np.uint8)
    viz.write_video(path[:-4] + "_overlay.mp4", look, crf=20)
    res = {"masks": path, "frames": n, "overlay": path[:-4] + "_overlay.mp4",
           "region": _to_latent(subject | found, os.path.basename(path)[:-4] + "_region"),
           "cast_share": round(float(found.mean()), 4),
           "cast_vs_subject": round(float(found.sum() / max(subject.sum(), 1)), 3),
           "frames_with_cast": round(float(found.any((1, 2)).mean()), 3),
           "detector_part": round(float((seen & found).sum() / max(found.sum(), 1)), 3),
           "plate_off": round(float(np.median(off)), 4),
           "frames_without_plate": round(float((off >= 0.08).mean()), 3), **facts}
    if pieces:
        res["shots"] = pieces
    if picked is not None:
        res["subject"] = picked
    return res


def _cast_of(path, n, h, w, kind=False):
    """A cast's pixels from the cast tool's masks, [n, h, w] (with kind: and the kind it was asked for)."""
    import zipfile
    import zlib
    import numpy as np
    if not os.path.exists(path):
        raise ToolError(f"cast: no masks at {path}")
    try:
        data = np.load(path)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error) as error:
        raise ToolError(f"cast: cannot read masks at {path}: {error}") from error
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ToolError(f"cast: {path} is not a cast .npz archive")
    try:
        with data as z:
            if "cast" not in z.files:
                raise ToolError(f"cast: {path} has no 'cast' mask array")
            px = z["cast"]
            asked = str(z["kind"]) if "kind" in z.files else "shadow"
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error) as error:
        raise ToolError(f"cast: cannot read masks at {path}: {error}") from error
    if not isinstance(px, np.ndarray):
        raise ToolError(f"cast {path}: expected a NumPy array for 'cast', got {type(px).__name__}")
    if px.ndim != 3:
        raise ToolError(f"cast {path} has shape {px.shape}; expected 3D [frames, {h}, {w}]")
    if px.shape[1:] != (h, w) or len(px) < n:
        raise ToolError(f"cast {path} is {px.shape[2]}x{px.shape[1]}, {len(px)} frames; the clip {w}x{h}, {n}")
    used = px[:n]
    if used.dtype.kind not in "biufc":
        raise ToolError(f"cast {path} has dtype {used.dtype}; expected a Boolean or numeric mask")
    if used.dtype.kind in "fc" and not np.isfinite(used).all():
        raise ToolError(f"cast {path} contains non-finite values in the used frames")
    mask = used.astype(bool, copy=False)
    return (mask, asked) if kind else mask


def check_source_rgb(source_rgb, select):
    if select != "dominant":
        raise ToolError("Give source_rgb for an old hue or select for a surface class. Omit the other.")
    if max(source_rgb) == min(source_rgb):
        raise ToolError("source_rgb needs a hue. For white or silver omit source_rgb and use select=bright.")


def _visible_view(source, shape):
    """Slices for layer measurements. Keep the full working grid for tracking, rendering and compositing."""
    from freedirector.harness.rendering.film import _import_record, _source_box

    n, h, w = shape
    owner = _import_record(source, dry_run=True)
    if owner:
        total = owner["canvas"][2]
        tail = owner.get("tail_frames")
        if tail is None and os.path.isfile(owner["job"]["path"]):
            from freedirector.codecs.clip import import_tail
            tail = import_tail(owner["job"], total)  # Legacy imports only, from packet timestamps.
        n = min(n, total - (tail or 0))
    x, y, right, bottom = _source_box(owner) or (0, 0, w, h)
    return slice(n), slice(y, bottom), slice(x, right)


@tool("draft_tint", "act", """
A tracked pixel draft for an imported clip. No denoising. For a change of hue alone give source_rgb and rgb
(old and new colours in 0..1). This selects the old hue inside the track, keeping neutral highlights and shading.
source_hues reports sampled colours before painting. Inspect the points on the source if the track includes
other surfaces. A frequent colour may belong to a bystander.
If foreground detail splits a surface and the tracker misses small islands of the same pigment, extend_px
can include matching pixels near strong matches. Check nearby objects with that hue. A box only crops a track.
Inspect the draft. With pixel finishing enabled, use composite with edited=draft, original=source and the
returned masks to finish it without tracking again. A raw draft cannot be exported.
For a broader restyle omit source_rgb. The subject's surface (its pixels,
followed by the tracker) is painted in `rgb` with its own shading: each pixel's brightness against the surface's
bright level multiplies the colour, so panels, folds and shadows carry over. select: dominant (the subject's largest
colour class, with those of its hue on a coloured surface: windows, tyres and eyes stay), bright (its bright grey
pixels: a white or silver surface in light), neutral (grey surfaces in light and shade, preserving saturated
details) or all (every tracked pixel); flatten
(0..1) evens out a patterned surface. protect: what stands in front of the subject (walkers before a truck) or lies
inside its outline (trousers inside one drawn round a whole tracksuit for its jacket), left as it is, though not where
it holds the subject (a person wearing it); leave: parts inside its outline that are not it (a face and hands inside a
person's), left too and held by the repair as protect is.
With `shots`, only the shots it is in, each tracked on its own. The draft fixes where everything is and already has
the target's colour, so a repair from a late step completes the change and keeps the pose and shape: import the draft
with the source's canvas and noise_from the source (its own noise; not when the source was imported by inversion,
whose noise draws the old subject back over the draft), repair it from step 4 in `region` (dilate 1; 2
from step 3 or earlier, where a new head needs room past the old outline) with `guard` as the region's protect and the
new phrase steered inside (region_bias +2, 0 outside) on the import's own noise (renoise_seed only for a later try),
then, if enabled, composite the repair into the source (restyle_by_draft combines these calls). Returns the draft (an mp4 of the
canvas's size and frames), the subject's cells and the protected objects' on the latent grid (`region` and `guard`,
mask specs), and the shares of the frame and of the frames the subject covers. Read `guards` for the
visible frame count of each protection mask and `warnings` for empty ones. If protection covers the
entire visible subject, the draft stops before painting. For a registered
reference on the source, painted_region includes cells with at least 5% paint across their frames,
except guard cells. Check transfer for the retained pixel share, frame count and grid overlay.
The draft includes colour outside that selection.""",
      dict(
    source={**S.JOB, "description": "the take or imported clip"},
    query={"type": "string", "description": "the subject, e.g. \"truck\""},
    rgb={**S.RGB, "description": "the new surface's colour, rgb in 0..1 (white for a dalmatian or a zebra, silver for "
         "a robot)"},
    source_rgb=SOURCE_RGB,
    source_near={"type": "boolean", "description": "source_rgb is a colour word's value, not a sampled swatch: where "
                 "its hue selects less than a quarter of the tracked surface, the surface's dominant colour class is "
                 "painted instead (default false)"},
    match_value={"type": "boolean", "description": "With source_rgb, map the sampled shade to rgb while keeping "
                 "shadows and highlights. A cast reflection uses the same curve. Default false keeps the old "
                 "brightness as a multiplier."},
    extend_px={"type": "integer", "minimum": 0, "description": "optional recovery distance in canvas pixels "
               "beyond the track for a split surface. Requires source_rgb. Default 0."},
    select={**SELECT, "description": "which of the subject's pixels are painted (default dominant)"},
    fixed_outline={"type": "boolean", "description": "prefer SAM 3.1 text masks for surfaces without points and "
                   "limit paint to the tracked outline, including any cast (default false)"},
    flatten={"type": "number", "minimum": 0, "maximum": 1, "description": "how far a patterned surface is evened out "
             "(default 0)"},
    protect={**S.QUERIES, "description": "detector queries of what stands in front of the subject"},
    leave=LEAVE,
    guard={"type": "string", "enum": list(GUARDS), "description": "the cells the repair keeps for a protected "
           "object: wide (default: every cell it touches and one more round it, for something that stands in front "
           "and apart, a walker before a truck), touch (the cells it touches), tight (only the cells it mostly "
           "fills, for something that sits on the subject, a rider: the subject is refined right up to it)"},
    all={"type": "boolean", "description": "every instance of the query (default: the surest)"},
    cast={"type": "string", "description": "the subject's reflection (the cast tool's masks, kind reflection): it is "
          "painted too, as far as it has the surface's colour, and `region` covers it"},
    box={**BOX, "description": "normalized [x0,y0,x1,y1] crop of the track. Use at to choose an instance."},
    at=AT, shots=SHOTS, out=OUT), required=["source", "query", "rgb"])
def draft_tint(source, query, rgb, select="dominant", flatten=0.0, protect=None, leave=None, guard="wide", all=False,
               box=None, shots=None, out=None, at=None, cast=None, dry_run=False, source_rgb=None, extend_px=0,
               match_value=False, *, fixed_outline=False, source_near=False):
    given = [source, query, rgb, select, flatten, protect, all, box] + ([leave, shots] if leave or shots else []) + \
        ([at] if at else []) + ([["cast", cast]] if cast else [])
    if fixed_outline:
        if extend_px:
            raise ToolError("Omit extend_px to stay inside the fixed outline.")
        given.append(["fixed_outline", True])
    if source_rgb is not None:
        check_source_rgb(source_rgb, select)
        given.append(["source_rgb", source_rgb] + (["near"] if source_near else []))
    if match_value:
        if source_rgb is None:
            raise ToolError("match_value needs source_rgb sampled on the old surface. Inspect source_hues.")
        given.append(["match_value", True])
    if extend_px:
        if source_rgb is None:
            raise ToolError("extend_px needs source_rgb to identify matching pigment outside the track")
        given.append(["extend_px", extend_px])
    check_point_timing(TOOLS["draft_tint"].parameters["properties"],
                       dict(source=source, shots=shots, at=at))
    path = out or os.path.join(_dir(), f"tint_{T._slug(source)}_{T._slug(query)}_{T._digest(given, 8)}.mp4")
    if dry_run:
        return {"dry_run": True, "out": path}
    import numpy as np
    from freedirector import layers
    from freedirector.codecs import viz
    frames, key = _frames(source)
    with stage("tint_subject"):
        subject = _pixels(key, frames, query, all, box, shots, at=at, concept=fixed_outline)
    view = _visible_view(source, subject.shape)
    visible = subject[view].any((1, 2))
    if not visible.any():
        if not subject.any():
            raise ToolError(f"the detector finds no {query!r} in {source}" + (f" at the points {at}" if at else ""))
        raise ToolError(f"No visible pixels of {query!r} inside the source interval and crop.")
    guards, warnings, touching = [], [], []
    if leave or protect:
        def report(role, name, mask):
            # A foreground guard can sit entirely outside the subject. Count frames showing both.
            seen = mask[view].any((1, 2))
            guards.append(dict(query=name, role=role, frames_seen=int(seen.sum()),
                               frames_on_subject=int((seen & visible).sum())))
            if not seen.any():
                warnings.append(f"The {role} query {name!r} protected no visible pixels. "
                                "The track may be missing or match the subject itself. Inspect it before a retry.")
            elif any((a & b).any() for a, b in zip(mask[view], subject[view])):
                touching.append(repr(name))
    else:
        report = None

    with stage("tint_guards"):
        keep = _union(key, frames, leave, shots=shots, subject=subject, report=report, concept=fixed_outline)
        keep = _held(key, frames, protect, subject, shots, report=report, out=keep, concept=fixed_outline)
        subject = subject & ~keep
    if touching:
        covered = np.flatnonzero(visible & ~subject[view].any((1, 2)))
        if len(covered):
            conflict = f"Protection masks for {', '.join(touching)} cover all visible pixels of {query!r}"
            if len(covered) == visible.sum():
                raise ToolError(f"{conflict}. Narrow the protected parts or separate foreground objects "
                                "from attached details.")
            warnings.append(f"{conflict} on {len(covered)} of {visible.sum()} visible frames. "
                            f"The first gap is at frame {covered[0]}. "
                            "Check occlusions and possible gaps in the edit.")
    with stage("source_hues"):
        hues = layers.source_hues(frames, subject)
    colour = [255 * c for c in rgb]
    surface = subject if fixed_outline or select == "neutral" else layers.grow(subject, 2)
    with stage("paint"):
        if source_rgb is None:
            draft, w = layers.tint(frames, surface, colour, select, flatten, keep, _stage=stage)
        else:
            # subject is already protected. Only growth can cross the guards again.
            pigment = subject if surface is subject else surface & ~keep
            draft, w = layers.tint_hue(frames, pigment, colour, [255 * c for c in source_rgb],
                                       flatten, extend_px=extend_px, keep=keep, box=box, match_value=match_value,
                                       _stage=stage)
            if source_near and (w > .5).sum() < NAMED_LEAST * max(pigment.sum(), 1):
                draft, w = layers.tint(frames, surface, colour, "dominant", flatten, keep, _stage=stage)
                warnings.append(f"the old colour's hue {source_rgb} selects little of {query!r}: its dominant colour "
                                "class painted instead")
            elif not any((frame > .5).any() for frame in w):
                raise ToolError("No clear source_rgb match on this selection. Inspect the track and old hue or use select.")
            del pigment
            if extend_px:
                subject |= (w > .5) & ~surface
    if cast:
        mirror = _cast_of(cast, *frames.shape[:3]) & ~keep
        sample = [255 * c for c in source_rgb] if match_value else None
        draft = layers.tint_cast(frames, draft, subject, mirror, colour, w, flatten, sample=sample)
        np.copyto(draft, frames, where=keep[..., None])
        subject = subject | mirror
    if fixed_outline:
        with stage("restore_outline"):
            _restore_pixels(draft, frames, subject, invert=True)
    if min(colour) >= 250:
        # Measure actual highlight loss on the visible painted subject, not the
        # background, letterbox, working tail or intentionally protected parts.
        total = clipped = 0
        for old, new, weight in zip(frames[view], draft[view], w[view]):
            core = weight > .5
            if not core.any():
                continue
            was_below = old[core].min(-1) < 250
            total += int(was_below.sum())
            clipped += int((was_below & (new[core].min(-1) >= 250)).sum())
        if clipped and 2 * clipped >= total:
            warnings.append(f"{clipped / total:.0%} of the previously non-white paint core is now near white "
                            "(all channels >=250). If texture matters, lower flatten and leave highlight room in rgb. "
                            "For dark grey or black source material try select=neutral with fixed_outline=true.")
    with stage("encode_draft"), client.atomic_output(path) as tmp:
        viz.write_video(tmp, draft, crf=8)
    stem = os.path.basename(path)[:-4]
    # Reuse the painted support, including soft edges and any reflection, before video compression.
    masks = os.path.join(_dir(), f"paint_{T._digest([path, given, 'bits'], 20)}.npz")
    n, height, width = subject.shape
    with stage("store_paint"):
        painted = np.empty((n, height, (width+7)//8), np.uint8)
        for i, (a, b) in enumerate(zip(frames, draft)):
            diff = a != b
            painted[i] = np.packbits(diff[..., 0] | diff[..., 1] | diff[..., 2], axis=-1)
        saved = {"keep_bits": np.packbits(keep, axis=-1)} if keep.any() else {}
        with client.atomic_output(masks) as temp:
            np.savez_compressed(temp, tint_bits=painted, tint_shape=subject.shape, tint_source=source, **saved)
    # re-rendered, a protected object's edge comes back a little larger beside the real one (a second head over a
    # walker's), so by default every cell it touches and one more round it keep the draft's edge, the clip's own
    share, more = GUARDS[guard]
    from freedirector.harness.rendering.placements import _save
    colour_cells = _latent_cells(painted, packed_width=width)
    held = None
    if keep.any():
        blocked = _latent_cells(keep, share, more)
        colour_cells &= ~blocked
        held = dict(latent_file=_save("mask", blocked))
    region = dict(latent_file=_save("mask", colour_cells)) if colour_cells.any() else None
    transfer = dict(_paint_coverage(painted, colour_cells), guard=guard)
    if region:
        overlay = os.path.join(_dir(), f"paint_{T._digest([path, region], 20)}.png")
        with client.atomic_output(overlay) as tmp:
            T._overlay(colour_cells, path, tmp, frames=draft)
        transfer["overlay"] = overlay
    return {"draft": path, "masks": masks, "frames": len(draft), "visible_frames": len(visible),
            "region": _to_latent(subject, stem + "_region"),
            "painted_region": region, "painted_cells": int(colour_cells.sum()), "transfer": transfer,
            "source_hues": hues,
            "frames_with_tint": round(float(painted.any((1, 2)).mean()), 3),
            "guard": held, "guards": guards, "warnings": warnings,
            "subject_share": round(float(subject.mean()), 4),
            "tinted_share": round(sum(np.count_nonzero(frame > .5) for frame in w) / w.size, 4),
            "frames_with_subject": round(float(subject.any((1, 2)).mean()), 3)}


def _restore_pixels(dst, src, masks, *, invert=False):
    """Restore whole RGB pixels, with at most one frame of temporary mask storage."""
    import numpy as np
    for target, original, mask in zip(dst, src, masks):
        if invert:
            mask = ~mask
        # Avoid broadcasting a singleton channel over every RGB triplet.
        for c in range(3):
            np.copyto(target[..., c], original[..., c], where=mask)


def _composite_masks(path, original, shape):
    """Read packed paint or the original boolean masks from a tint or removal."""
    from zipfile import BadZipFile

    import numpy as np

    n, h, w = shape
    try:
        data = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError, BadZipFile) as e:
        raise ToolError("Cannot read masks. Use the saved layer_remove or draft_tint masks file.") from e
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ToolError("Use the .npz masks from layer_remove or draft_tint")
    with data:
        if "tint_source" in data.files and str(data["tint_source"]) != original:
            raise ToolError("Use the draft_tint source job as original for these masks")
        if "cutout_source" in data.files and str(data["cutout_source"]) != original:
            raise ToolError("Use the layer_remove source job as original for these masks")
        if "tint_bits" in data.files:
            if not {"tint_source", "tint_shape"}.issubset(data.files):
                raise ToolError("Incomplete draft_tint masks")
            dims = data["tint_shape"]
            if (dims.shape != (3,) or dims.dtype.kind not in "iu" or dims[0] < n
                    or tuple(dims[1:]) != (h, w)):
                raise ToolError("The saved tint must match the composite grid")

            def read(name):
                bits = data[name]
                if bits.dtype != np.uint8 or bits.shape != (dims[0], h, (w+7)//8):
                    raise ToolError("Invalid packed tint masks")
                return np.unpackbits(bits[:n], axis=-1, count=w).view(bool)

            return read("tint_bits"), read("keep_bits") if "keep_bits" in data.files else None
        if "hole" not in data.files:
            raise ToolError("Use masks from layer_remove or draft_tint")
        selected = data["hole"]
        if selected.ndim != 3 or selected.dtype != bool:
            raise ToolError("Expected a boolean hole mask in frames, height and width")
        selected = selected[:n]
        if selected.shape != shape:
            raise ToolError(f"masks cover {selected.shape}, expected {shape} in frames, height and width")
        kept = data["tint_keep"][:n] if "tint_keep" in data.files else None
        if kept is not None and (kept.shape != shape or kept.dtype != bool):
            raise ToolError("The saved tint protection must match the composite grid")
        return selected, kept


def _one_cut(shots, context):
    if shots and context:
        raise ToolError("context is a longer cut of one shot: give shots or context, not both")


def _pieces(frames, lo, hi):
    """Frames [lo, hi) cut where their picture cuts: at each frame that stands out as a cut and changes the picture's
    layout (find_shots' other_cuts less its flashes), at least a quarter of a second from the ends and from each
    other. To find_shots a clip from outside is one shot whatever it cuts to: its caption has no shot times."""
    from freedirector.codecs import shots
    if hi - lo < 2 * shots.MIN_SHOT:
        return [(lo, hi)]
    d = shots.differences(frames[lo:hi])
    s, (z, flat) = shots.salience(d), shots.layouts(frames[lo:hi])
    cuts = [lo]
    for i in range(shots.MIN_SHOT, hi - lo - shots.MIN_SHOT + 1):
        if lo + i - cuts[-1] >= shots.MIN_SHOT and shots.stands_out(s, d, i) and \
                shots.layout_change(z, flat, i) >= shots.LAYOUT:
            cuts.append(lo + i)
    return list(zip(cuts, cuts[1:] + [hi]))


def _camera(camera, frames, hole, covered, avoid, cam, given_plate=None, *, candidate=None):
    """One shot's camera for layer_remove: (camera, its matrices, what it went by). auto: static when no frame's
    corner travels more than STILL_PX px (no matrices); track when the picture moves by more than half its width
    either way from the middle frame (a plate in the middle frame's place does not hold the ends), or when one plate
    (the median under the homography) is off round more than MISFIT of the hole (soft_plate's reading of the ground
    round each frame's hole: a homography holds for one depth, and near and far things slide past each other); moving
    otherwise, and never track for a shot given a completed plate. track, not flow: the same cameras, each hidden
    place followed along the background's own motion to the frames that show it, so the fill holds still from frame
    to frame. hole: the source's frames' hole, without what moves with the object."""
    from freedirector import layers
    w = frames.shape[2]
    moved = layers.travel(cam, w, frames.shape[1]) if cam is not None else 0.0
    facts = {"camera": camera, "travel_px": round(min(moved, 1e6), 1)}     # 1e6: a corner sent to infinity
    if camera != "auto":
        return camera, cam, facts
    if moved <= STILL_PX:
        mode, cam = "static", None
    elif given_plate:
        mode = "moving"
    elif moved > w / 2:
        mode = "track"
    else:
        bg, known = layers.plate(frames, covered, cam)
        off = layers.soft_plate(hole, frames, bg, known, cam, avoid=avoid, share=0.0)
        facts["misfit_share"] = round(float((off & hole).sum() / max(hole.sum(), 1)), 3)
        mode = "track" if facts["misfit_share"] > MISFIT else "moving"
        if mode == "moving" and candidate is not None:
            candidate.append((bg, known))
    return mode, cam, {**facts, "camera": mode}


def _check_foreground(camera, protect, mode, frames):
    if (mode == "exact" or frames) and not protect:
        raise ToolError("Give the foreground queries in protect for exact protection or donor exclusion")
    if frames and camera != "track":
        raise ToolError("Use camera=track with protect_frames or leave protect_frames out")


def _check_at_keep(at, keep):
    """Reject an exact shared numeric triple between target `at` and excluded look-alike `keep`."""
    if not isinstance(at, (list, tuple)) or not isinstance(keep, (list, tuple)):
        return
    def triples(points):
        return [tuple(p) for p in points if isinstance(p, (list, tuple)) and len(p) == 3
                and all(type(v) is int or (type(v) is float and math.isfinite(v)) for v in p)]
    kept = set(triples(keep))
    shared = [list(p) for p in dict.fromkeys(p for p in triples(at) if p in kept)]
    if shared:
        shown = shared[0] if len(shared) == 1 else shared
        raise ToolError(
            f"Contradictory selection: `at` (target) and `keep` (excluded look-alike) share the exact point "
            f"{shown}. Put target points in `at` and pick a point on a different instance of the query for "
            "`keep` (or omit `keep` if no look-alike needs subtraction)."
        )


def _exclude_kept(subject, explicit_kept, source, query, *, at=None, keep=None, extra_kept=None, limit=None):
    """Subtract explicit `keep` (and optional bystander mask `extra_kept`) and diagnose empty results."""
    combined = explicit_kept
    if extra_kept is not None and extra_kept.any():
        combined = extra_kept if combined is None else (combined | extra_kept)
    out = subject if combined is None else (subject & ~combined)
    view = out if limit is None else out[:limit]
    if view.any():
        return out, combined
    raw = subject if limit is None else subject[:limit]
    if explicit_kept is not None and raw.any():
        exp = explicit_kept if limit is None else explicit_kept[:limit]
        if combined is explicit_kept or not (raw & ~exp).any():
            where = f" (at={at}, keep={keep})" if at else f" (keep={keep})"
            raise ToolError(
                f"the explicit `keep` track for {query!r} in {source} eliminated the entire selected target"
                f"{where}: both tracks likely followed the same instance. Inspect the shot with "
                "locate_part/frames and re-anchor `at` and `keep` on separate instances (or omit `keep` "
                "if no look-alike needs subtraction)."
            )
    raise ToolError(f"the detector finds no {query!r} in {source}" + (f" at the points {at}" if at else ""))


def _foreground_report(observed, target, hole, mode, reach):
    """Measure which foreground pixels entered the hole and locate representative crossings."""
    import numpy as np
    from freedirector import layers

    n, h, w = hole.shape
    seen = observed[:n]
    detected = np.flatnonzero(seen.any((1, 2)))
    report = dict(mode=mode, donor_span=reach, frames_seen=len(detected),
                  overlap_with_hole_px=0, overlap_with_target_px=0)
    # Sample contact even in exact mode, where the hole stops at the foreground.
    def touch(i):
        return seen[i] & (target[i] | layers.grow(hole[i], 1))

    area = np.zeros(n, np.int64)
    for i in detected:
        report["overlap_with_hole_px"] += int((seen[i] & hole[i]).sum())
        report["overlap_with_target_px"] += int((seen[i] & target[i]).sum())
        area[i] = touch(i).sum()
    active = np.flatnonzero(area)
    if len(active):
        picks = {int(chunk[area[chunk].argmax()]) for chunk in np.array_split(active, min(len(active), 6))}
        picks.update((int(active[0]), int(active[-1])))
        y, x = np.nonzero(np.logical_or.reduce([touch(i) for i in picks]))
        pad = max(1, round(.1 * min(w, h)))
        box = [max(0, int(x.min()) - pad) / w, max(0, int(y.min()) - pad) / h,
               min(w, int(x.max()) + 1 + pad) / w, min(h, int(y.max()) + 1 + pad) / h]
        report["crossing"] = dict(indices=sorted(picks), crop=box, layout="compact")
    return report


def _removal_source(source, context, shots, plates):
    """Split at visual cuts unless the caller provided a plate or a longer view of one shot."""
    from freedirector.vision import regions

    meta = {}
    token = _LOAD_META.set(meta)
    try:
        frames, key = _frames(source)
    finally:
        _LOAD_META.reset(token)
    n, h, w = frames.shape[:3]
    pieces = None
    if context:
        from freedirector.harness.rendering.film import _import_record, _source_box
        box_on_canvas = _source_box(_import_record(source))
        more, file = _context(context, w, h, box_on_canvas)
        if len(more) < n:
            raise ToolError(f"context has {len(more)} frames, fewer than the clip's {n}")
        more[:n] = frames
        key = _key([key, context] + ([box_on_canvas] if box_on_canvas else []), file)
        frames, key = more, _frame_key(key, more)
    elif not any(plates):
        spans = [regions.frame_span(s, n) for s in shots] if shots else [(0, n)]
        cut = [p for lo, hi in spans for p in _pieces(frames, lo, hi)]
        if len(cut) > len(spans):
            pieces = [[round(a / regions.FPS, 4), round(b / regions.FPS, 4)] for a, b in cut]
            plates = [None] * len(cut)
    return frames, key, n, pieces, plates, meta


def _removal_selection(source, key, frames, n, shots, query, *, box, at, keep, pick, also, others, protect,
                       protect_mode, movers, cast, shadow):
    """Measure the subject, exclusions and movers once, before considering any draft reuse."""
    import numpy as np
    from freedirector import layers
    from freedirector.layers.masks import drop_specks
    from freedirector.harness.composition.removal import Selection

    h, w = frames.shape[1:3]
    cast_px, cast_kind = _cast_of(cast, n, h, w, kind=True) if cast else (None, None)
    picked = None
    if pick or also:                                               # each instance on its own, the others kept
        obj, others_px, picked = _picked(key, frames, query, box, also, pick or "all", at, others, shots)
        obj, others_px = drop_specks(obj), drop_specks(others_px)
    else:
        obj = _pixels(key, frames, query, True, box, shots, at=at)
    kept = _pixels(key, frames, query, True, None, shots, at=keep) if keep else None
    obj, kept = _exclude_kept(obj, kept, source, query, at=at, keep=keep, limit=n)
    # Keep the silhouette separate from cleanup margins, attached debris, feet and cast.
    cutout = obj
    if picked is not None:
        # a scrap of the subject the detector took for an instance of its own (a wheel's hub at the frame's edge) is
        # the subject's: kept, it would stand alone where the bike was
        scrap = layers.scraps(others_px, obj)
        others_px &= ~scrap
        cutout = obj = (obj | scrap) & ~others_px
        if picked["bridged"]:                                      # room for a rim that comes out of a bridged lapse
            obj = obj.copy()
            br = picked["bridged"]
            obj[br] = layers.grow(obj[br], 8) & ~others_px[br]
    # A foreground mask can include a mixed fringe from the object. Preserve it only by explicit choice.
    front = _union(key, frames, protect, shots=shots) if protect else np.zeros_like(obj)
    observed = front if protect else None
    if protect and protect_mode != "exact":
        front = front & ~layers.grow(obj, 4)
    tracks, warnings = [], []
    for q in movers or []:
        body = _pixels(key, frames, q, False, None, shots)
        if not body.any():
            raise ToolError(f"the detector finds no {q!r} (a mover) in {source}")
        body, same = layers.distinct_mover(body, obj)
        if same.any():
            warnings.append(f"Mover {q!r} matched the removal target on {int(same.sum())} frames "
                            f"(first at {int(same.argmax())}). Ignored those detections. "
                            + ("Check its path across the gap." if body.any() else "No independent track remains."))
            if not body.any():
                continue
        ground = layers.grow(layers.down(body, 22), 3)
        tracks.append((ground, body, same) if same.any() else (ground, None, None))
    thrown = np.zeros(obj.shape, bool)                             # its shadow or reflection
    if cast_px is not None:
        thrown[:n] = cast_px
        thrown &= ~front
        if cast_kind == "reflection":                              # a reflection is not a dimming: nothing to lift
            shadow = "fill"
    spurs = None
    if picked is not None:
        spurs = np.zeros_like(obj)
        front = layers.held(front | others_px, thrown)             # a "person" in the reflection is the reflection
        # a large thing kept in front can bleed onto a thin rim of the subject it hides (a tyre coming out from behind
        # a spectator): opened near the subject, its thin spurs go to the subject and its body stays
        for i in np.flatnonzero(front.reshape(len(front), -1).sum(1) > 5000):
            near = layers.grow(obj[i], 24)
            if (front[i] & near).any():
                opened = layers.grow(layers.grow(front[i], -5), 5)
                spurs[i] = front[i] & near & ~opened & ~obj[i]
                front[i] = (front[i] & ~near) | (opened & near)
        obj = obj | spurs
        if protect_mode == "exact":
            front |= observed  # Automatic look-alike and cast cleanup must respect explicit foreground.
    return Selection(obj, cutout, front, observed, kept, thrown, spurs, tracks, shadow, picked, warnings)


@contextmanager
def _track_phase(name):
    """Disjoint caller-thread intervals within background_track, kept out of stages_s."""
    from time import perf_counter
    from freedirector.harness.timing import overlap
    start = perf_counter()
    try:
        yield
    finally:
        overlap(name, perf_counter() - start)


def _moving_background(mode, frames, cut, off, cam, count, key, observed, *, flow, parts, reach, aligned,
                       steady, protect_frames):
    """Fill a moving hole from neighbouring frames. Fall back to tracks only for distant key donors."""
    import numpy as np
    from freedirector import layers

    if mode == "flow":
        with stage("background_seen"):
            bg, known, _ = layers.seen(frames, cut, off, cam, count)
        return bg, known, False
    if mode == "keys":
        with stage("background_keys"):
            bg, known, distance = layers.keyed(frames, cut, off, out_frames=count, parts=parts)
        if not reach:
            return bg, known, False
        far = cut[:count] & (~known | (distance > reach))
        if not far.any():
            return bg, known, False
    fwd, bwd = _flows(key, frames, flow)
    if protect_frames:
        with stage("foreground_donors"):
            projected = layers.donor_exclusion(observed, fwd, bwd, protect_frames)
            off |= layers.grow(projected, 6)
    with stage("background_track"):
        other, found, _ = layers.track(frames, cut, off, fwd, bwd, out_frames=count, aligned=aligned,
                                      settle=steady if mode == "track" else 0, profile=_track_phase)
    if mode == "track":
        return other, found, True
    for i in np.flatnonzero(far.any((1, 2))):
        a = np.maximum(layers.soft(far[i], 6.0), ~known[i])[..., None]
        bg[i] = a * other[i] + (1 - a) * bg[i]
        known[i] = np.where(far[i], found[i], known[i])
    return bg, known, True


def _save_plate(prefix, bg, known, cut, cam, n):
    """Save a plate and, if needed, a patch covering only unseen pixels used by this shot."""
    import numpy as np
    from PIL import Image
    from freedirector import layers
    from freedirector.codecs import viz

    h, w = known.shape
    needed = np.zeros((h, w), bool)
    for i, frame in enumerate(cut):
        needed |= frame if cam is None else layers.masks._warp(frame, cam[i], (w, h), nearest=True)
    patch = layers.plate_patch(bg, known, needed=needed)
    path = T._writable(prefix + "_plate.png")
    Image.fromarray(patch["start"] if patch else np.clip(bg, 0, 255).astype(np.uint8)).save(path)
    if patch is None:
        return path, None
    video, state = prefix + "_patch.mp4", prefix + "_patch.npz"
    viz.write_video(video, np.repeat(patch["image"][None], n, 0), crf=8)
    np.savez_compressed(state, **{a: np.asarray(v) for a, v in patch.items() if a != "outside"})
    mask = _to_latent(np.repeat(patch["unknown"][None], n, 0), os.path.basename(prefix) + "_patch", grow=1)
    return path, dict(video=video, state=state, mask=mask, share_of_crop=round(float(patch["unknown"].mean()), 4),
                      unknown_px_outside=patch["outside"])


def _remove_shot(draft, masks, frames, span, key, bars, donor_mask, plate, prefix, *, camera, grow, feet,
                 carried, steady, **motion):
    """Fit and fill one shot. Extra context contributes donors but never extends the draft."""
    import numpy as np
    from PIL import Image
    from freedirector import layers
    from freedirector.harness.composition import removal

    n = len(draft.video)
    dest = slice(span.start, min(span.stop, n))
    count = dest.stop - dest.start
    if count <= 0 or not masks.subject[dest].any():
        return None, None, None, None
    original = part = frames[span]
    obj, front, cast = masks.subject[span], masks.front[span], masks.cast[span]
    kept = masks.kept[span] if masks.kept is not None else None
    movers, covered = masks.fit_movers(part, span, bars)
    has_cast = cast.any()
    wide = covered | layers.grow(cast, 6) if has_cast else covered
    with stage("camera_motion"):
        cam = layers.motion(part, ~wide, None, "homography", inset=0) if camera != "static" else None
    with stage("camera_choice"):
        target = layers.grow(layers.down(obj, feet), grow)
        # Only auto -> moving can supply this shot's plate. In that mode the
        # default reach is zero. Explicit carry or cast may change covered or part.
        candidate = [] if not carried and not has_cast else None
        mode, cam, facts = _camera(camera, part, target[:count] & ~bars, covered, wide, cam, plate,
                                   candidate=candidate)
    along = mode in ("track", "keys")
    moving_fill = along or mode == "flow"
    reach = (REACH if moving_fill else 0) if carried is None else carried
    if reach:
        got = removal.carried(part, obj, cam, reach)
        got &= ~(covered & ~layers.grow(obj, 14)) & ~front
        if kept is not None:
            got &= ~kept
        obj = obj | got
        target = layers.grow(layers.down(obj, feet), grow)
        covered |= layers.grow(got, 14)
        draft.used_reach = True
        draft.carried[dest] = got[:count].sum((1, 2))
    cut = target
    if has_cast:
        part, up = masks.lift_shadow(part, span, obj, movers, covered, cam, mode)
        draft.lifted[dest] = up[:count].sum((1, 2))
        remaining = cast & ~up
        covered |= layers.grow(remaining, 6)
        cut |= layers.grow(remaining, max(8, grow) if along else 8)
        if cam is None:
            cut |= layers.grow(up, 3)  # The still plate suppresses flicker from a lifted shadow.
    if along:
        cut = layers.closed(cut & ~front, 10)
    cut &= ~front & ~bars
    if kept is not None:
        cut &= ~kept

    patch = unseen = None
    if moving_fill:
        off = covered | cut | layers.grow(front, 6)
        if mode == "flow":
            off |= donor_mask()[span]
        observed = masks.observed[span] if masks.observed is not None else None
        bg, known, smooth = _moving_background(mode, part, cut, off, cam, count, key, observed, steady=steady, **motion)
        # Per-frame fills only report donors inside the cut. There is no exterior tone ring to fit.
        blend = dict(poisson=False, smooth=smooth)
    else:
        if plate:
            h, w = part.shape[1:3]
            with Image.open(plate) as image:
                bg = np.asarray(image.convert("RGB"), dtype=np.float32)
            if bg.shape[:2] != (h, w):
                raise ToolError(f"plate {plate} is {bg.shape[1]}x{bg.shape[0]}, the clip {w}x{h}")
            known = np.ones((h, w), bool)
        elif candidate:
            bg, known = candidate.pop()
        else:
            with stage("background_plate"):
                bg, known = layers.plate(part, covered, cam)
        unseen = float((~known).mean())
        blend = dict(grain=cam is None)
    with stage("background_blend"):
        # Feather only at the cut's outer rim. Blending at internal gaps in donor coverage
        # leaves the subject on their edges, then inpainting spreads it across the gaps.
        result, missing = layers.remove(part, cut, bg, known, movers, camera=None if moving_fill else cam,
                                        out_frames=count, matte=bars, rim=True, **blend)
    if cam is not None and steady and not along:
        with stage("background_steady"):
            result = layers.steady(result, cut[:count], steady, matte=bars)
    front = front[:count]
    if along and front.any():
        weight = np.where(front, 1.0, layers.soft(front, 0.8) * cut[:count])[..., None]
        result = np.clip(np.round(weight * original[:count] + (1.0 - weight) * result), 0, 255).astype(np.uint8)
    else:
        result[front] = original[:count][front]
    draft.video[dest], draft.hole[dest], draft.unknown[dest] = result, cut[:count], missing
    if not (moving_fill or plate):
        plate, patch = _save_plate(prefix, bg, known, cut[:count], cam, n)
    return plate, patch, facts, unseen


def _working_tail_hold_start(source, load_meta, frames, n, context, explicit_shots, spans):
    """Return the first synthetic tail frame to hold on an eligible direct import, else None."""
    import numpy as np
    from freedirector.codecs import clip

    if context or not explicit_shots or not spans or not isinstance(load_meta, dict):
        return None
    owner = load_meta.get("owner")
    source_input = load_meta.get("source_input")
    loaded_tail = load_meta.get("loaded_tail")
    if not isinstance(owner, dict) or source_input not in ("import_input", "fallback"):
        return None
    job = owner.get("job")
    if (not isinstance(job, dict) or job.get("id") != source or job.get("kind") != "import"
            or any(job.get(k) is not None for k in ("noise_from", "audio_from", "source"))):
        return None
    path = job.get("path")
    if not isinstance(path, str) or not path or "\x00" in path:
        return None
    video = client.video(source)
    if os.path.exists(video) and os.path.realpath(path) == os.path.realpath(video):
        return None
    canvas = owner.get("canvas")
    if (not isinstance(canvas, (list, tuple)) or len(canvas) != 3
            or not all(type(v) is int and v > 0 for v in canvas) or canvas[2] != n):
        return None
    if (not isinstance(frames, np.ndarray) or frames.ndim != 4 or len(frames) != n
            or (frames.shape[2], frames.shape[1]) != (canvas[0], canvas[1])):
        return None
    start_s = job.get("start_s", 0.0)
    if type(start_s) not in (int, float) or not math.isfinite(start_s) or start_s < 0:
        return None
    span_s = job.get("span_s")
    if span_s is not None and (type(span_s) not in (int, float) or not math.isfinite(span_s)):
        return None
    tail = owner.get("tail_frames")
    if type(tail) is not int or not (0 < tail < n):
        return None
    vis = n - tail
    if clip.tail_frames((vis - 1) / clip.FPS, 0.0, n, span_s) != tail:
        return None
    if source_input == "import_input":
        if type(loaded_tail) is not int or loaded_tail != tail:
            return None
    elif loaded_tail is not None or os.path.exists(path):
        return None
    if not any(0 <= lo < hi == vis for lo, hi in spans) or any(lo >= vis or hi > vis for lo, hi in spans):
        return None
    last = frames[vis - 1]
    if not all(np.array_equal(frames[i], last) for i in range(vis, n)):
        return None
    return vis


def _apply_working_tail_hold(draft, frames, hold_from):
    """Hold the edited last visible frame across an unprocessed synthetic suffix."""
    import numpy as np

    if hold_from is None or frames is None:
        return
    n = len(draft.video)
    last_idx = hold_from - 1
    if not (0 <= last_idx < hold_from < n) or len(frames) < n:
        return
    if not (draft.hole[last_idx].any() or draft.lifted[last_idx]):
        return
    if (draft.hole[hold_from:n].any() or draft.unknown[hold_from:n].any()
            or draft.carried[hold_from:n].any() or draft.lifted[hold_from:n].any()):
        return
    edited = draft.video[last_idx]
    original = frames[last_idx]
    if np.array_equal(edited, original):
        return
    if not all(np.array_equal(draft.video[i], original) for i in range(hold_from, n)):
        return
    draft.video[hold_from:n] = edited


def _save_removal(source, path, stem, draft, masks, bars, spans, results, shots, pieces,
                  protect_mode, protect_frames, cast, *, frames=None, hold_from=None):
    """Keep the output schema and the exportable mask archive together."""
    import numpy as np
    from freedirector.codecs import viz

    n = len(draft.video)
    hole, unknown = draft.hole, draft.unknown
    plates, patches, chosen, missing = zip(*results)
    unseen = [v for v in missing if v is not None]
    warnings = list(masks.warnings)
    _apply_working_tail_hold(draft, frames, hold_from)
    with stage("encode_draft"):
        viz.write_video(T._writable(path), draft.video, crf=8)
        held = masks.front[:n] | bars
        if masks.kept is not None:
            held |= masks.kept[:n]
        intervals = [(lo, min(hi, n)) for lo, hi in spans if lo < min(hi, n)]
        with client.atomic_output(stem + "_masks.npz") as temp:
            np.savez_compressed(temp, hole=hole, unknown=unknown, cutout_source=source, cutout_spans=intervals,
                                cutout_bits=np.packbits(masks.cutout[:n] & hole, axis=-1),
                                hold_bits=np.packbits(held, axis=-1))
    drawn = unknown.sum() / max(hole.sum(), 1)
    res = {"draft": path, "frames": n, "hole_share": round(float(hole.mean()), 4),
           "unknown_share": round(float(unknown.mean()), 5), "behind_seen": round(float(1 - drawn), 4),
           **({"plate_unknown_share": round(sum(unseen) / len(unseen), 4)} if unseen else {}), "movers": len(masks.movers),
           "layer_frames": len(masks.subject), "masks": stem + "_masks.npz", "cutout": True,
           "region": _to_latent(hole, os.path.basename(stem) + "_region"),
           "plate": list(plates) if shots else plates[0],
           "carried_share": draft.share(draft.carried) if draft.used_reach else None,
           "lifted_share": draft.share(draft.lifted) if cast else None,
           **({"subject": masks.picked} if masks.picked else {})}
    if masks.observed is not None:
        res["foreground"] = _foreground_report(masks.observed, masks.subject, hole, protect_mode, protect_frames)
        if not res["foreground"]["frames_seen"]:
            warnings.append("No foreground detected in the output span. Check protect on the crossing frames.")
    for fact in ("camera", "travel_px", "misfit_share"):          # what camera auto went by
        said = [c.get(fact) if c else None for c in chosen]
        if any(v is not None for v in said):
            res[fact] = said if shots else said[0]
    if shots:
        res["patch"] = list(patches)
    elif patches[0]:
        res["patch"] = patches[0]
    if pieces:
        res["shots"] = pieces
    missed = unknown & ~held
    if missed.any():                                       # what no frame showed, for a repair of the draft to draw
        region = _to_latent(missed, os.path.basename(stem) + "_unknown")
        if _holds_cell(region):                            # stray pixels in no cell: a repair redraws nothing
            np.savez_compressed(stem + "_unknown.npz", hole=missed, tint_keep=held)
            res["unknown_region"], res["unknown_masks"] = region, stem + "_unknown.npz"
    if drawn >= 0.01:
        warnings.append(f"estimated {drawn:.0%} of the hole has no matched background fill under this camera method "
                        "(a coverage estimate, not visual proof that no frame shows it): filled by blur here, or "
                        "drawn in remove_by_layers; inspect the draft, compare another camera mode, or retouch "
                        "where clean same-shot pixels exist")
    if warnings:
        res["warnings"] = warnings
    return res


@tool("layer_remove", "act", """
An object taken out of a clip by the clip's own layers, written as an mp4; no model runs. The background plate is the
median over the frames in which neither the object nor a mover covers each place (camera static, or moving: the
background's homography from frame to frame); each of `movers` (rigid things passing behind the object: a truck, a
car) is followed by its own motion, and the part the object hides comes from the nearest frame that shows it, so its
lettering and details are the clip's own. The fill takes the frame's tone: what the frame just round the hole differs
by from the background there, carried smoothly across it. What no frame shows (a mover, then the object, covers it)
is unknown. It stays a blur in the draft and, where it holds a latent cell (a few stray pixels hold none), comes back
as `unknown_region` (a mask spec) and `unknown_masks` (npz, composite's masks), for the model to draw beside what the
clip shows: import the draft with the source's canvas, repair `unknown_region` from step 1 with hold clean under a
prompt that says what the place shows, and composite the repair into the import with those masks (remove_by_layers
makes these calls in one). A plate's largest unseen patch also comes back as a still clip at twice the scale (`patch`),
to repair and put into the plate (plate_complete) for a call with that `plate`. One plate holds for a still camera and a gentle move. camera flow is for a camera that
pans, follows the object or travels (the picture moves by more than half its width either way from the middle frame,
or near and far things slide past each other): there is no plate; each frame's hole is filled from the nearest
frames that show what is behind it, each brought on by the dense flow around the hole, and by the flow between two
frames that both show that background where it stands at another depth than its surroundings.
Camera modes track and keys also handle moving cameras without a plate. Track completes background motion
from the dense flow round it (`flow`) and follows each hidden place along it, so what lands there lands where it
belongs and holds still from frame to frame; keys reads no dense flow but fits the camera's path to points of the
background followed across the whole clip and blends the same few key frames into every frame (`parts`: a path for
each part of the scene round the hole; `reach`: places only a far key frame shows go track's way). Their hole takes
the cast grown as far as the object, and its notches closed.
camera auto chooses per shot and says why (`camera`, `travel_px`: how far a corner moved; `misfit_share`: the share
of the hole round which one plate was off, when it tried one). `carried`: what moves with the object though the
tracker's outline leaves it out (a bag, a racket, the board under a rider, the shadow at its feet) is taken out with
it, within that many px of it: the pixels that differ from the background the frames show there once the object has
moved clear. Left in, such a thing floats where the object was, and under camera flow each frame the fill came from
brings its own copy. With `cast` (the cast tool's masks) the object's shadow or reflection goes too, kept out of the
plate: filled like the object or, a shadow, lifted in place (`shadow`). Every instance of the query is taken, or with `at` only the one holding each point (ground's
points: the bystander on the right, not the others). With `pick` or `also` each instance is followed on its own, and
the one taken (`pick` surest, or at `at`'s points: the one car meant, not the cars behind it), with what rides
along with it (`also`), leaves the others and every person beside it as they are (`others`; `subject` in the
result). With `shots`, each shot is taken on its own (its own plate,
movers and camera; a plate and a patch per shot, null where it needs none) and frames outside them stay. Without
`plate`, a shot (or the clip) whose picture cuts is taken in pieces between its cuts, as shots, and `shots` in the
result lists them: give them again with the completed plates. It assumes rigid movers. A letterboxed clip's bars are
no picture: nothing is filled from them, and the hole never takes them. Returns the draft, the hole's and the unknown
pixels' shares of the frames, the estimated share of the hole matched by this camera method (`behind_seen`: a
coverage estimate, not visual correctness or proof a spot was never visible; the rest is blurred or drawn), the
share found to move with the object (`carried_share`), with `cast` the share of
the frame lifted in place (`lifted_share`), the masks (npz with hole, unknown, and the tracked cutout for composite's
place option), the hole's cells on
the latent grid (`region`, a mask spec), `unknown_region` and `unknown_masks` where this method leaves an unfilled
area, by a plate
the plate (png) and, with an unknown patch, the patch's clip, mask and state, the camera of each shot with how far it moved, and
`warnings` with any estimated share of the hole left unmatched under this camera method.""", dict(
    source={**S.JOB, "description": "the take or imported clip"},
    query={"type": "string", "description": "what to take out, e.g. \"person\" (every instance)"},
    movers={**S.QUERIES, "description": "rigid objects passing behind the target. Use protect for foreground "
            "occluders. Check warnings for tracks that switch to the removal target."},
    box=BOX, at=AT, keep=KEEP,
    camera=CAMERA,
    context=CONTEXT,
    plate={"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": ["string", "null"]}}],
           "description": "a completed plate (png, plate_complete's) used instead of the clip's own; with shots, one "
                          "per shot (null: the shot's own)"},
    grow={"type": "integer", "minimum": 6, "description": "px the object's outline is grown by (default 12; at least "
          "6, so that the frame's tone read just outside the hole, and the soft edge on its outer 3 px or so, miss "
          "the object's fringe)"},
    feet={"type": "integer", "minimum": 0, "description": "px it is extended downwards: feet, the shadow (default 28; "
          "0 for a hat or anything else that casts no shadow below it)"},
    carried=CARRIED, protect=PROTECT, protect_mode=PROTECT_MODE, protect_frames=PROTECT_FRAMES, steady=STEADY,
    cast={"type": "string", "description": "the object's shadow or reflection (the cast tool's masks): taken out "
          "with it, and kept out of the plate"},
    shadow=SHADOW, shots=SHOTS,
    **REMOVAL_SUBJECT, **REMOVAL_MOTION,
    out=OUT), required=["source", "query"])
def layer_remove(source, query, movers=None, box=None, camera="static", context=None, plate=None, grow=12, feet=28,
                 shots=None, out=None, at=None, keep=None, carried=None, protect=None, steady=3, cast=None,
                 shadow="auto", pick=None, also=None, others=True, flow="dis", parts=False, reach=0, aligned=False,
                 dry_run=False, *, protect_mode="margin", protect_frames=0):
    settings = locals().copy()
    _check_foreground(camera, protect, protect_mode, protect_frames)
    _check_at_keep(at, keep)
    check_point_timing(TOOLS["layer_remove"].parameters["properties"],
                       dict(source=source, shots=shots, at=at, keep=keep, context=context))
    given = [source, query, movers, box, camera, context, plate, grow, feet] + (["distinct movers"] if movers else []) + \
        ([shots] if shots else []) + \
        ([at] if at else []) + ([["keep", keep]] if keep else []) + \
        ([["carried", carried]] if carried is not None else []) + ([["protect", protect]] if protect else []) + \
        ([["protect_mode", protect_mode]] if protect_mode == "exact" else []) + \
        ([["protect_frames", protect_frames]] if protect_frames else []) + \
        ([["steady", steady]] if steady != 3 else []) + ([["cast", cast, shadow]] if cast else []) + \
        ([["pick", pick, also, others]] if pick or also else []) + \
        ([["flow", flow, parts, reach, aligned]] if camera in ("track", "keys") else [])
    stem = os.path.join(_dir(), f"remove_{T._slug(source)}_{T._slug(query)}_{T._digest(given, 8)}")
    path = out or stem + ".mp4"
    _one_cut(shots, context)
    if camera in ("flow", "track", "keys") and any(plate if isinstance(plate, list) else [plate]):
        raise ToolError(f"camera {camera} fills each frame from its neighbours and has no plate to complete: leave "
                        "`plate` out, and repair the draft's `unknown_region` for what no frame shows")
    plates = plate if isinstance(plate, list) else [plate] * (len(shots) if shots and plate is None else 1)
    if len(plates) != len(shots or [None]):
        raise ToolError(f"plate: one per shot, {len(shots)} (null where the shot's own does)" if shots else
                        "plate: one png (a list goes with shots, one per shot)")
    if dry_run:
        return {"dry_run": True, "out": path}
    from freedirector import layers
    from freedirector.vision import regions
    from freedirector.harness.composition import removal

    explicit_shots = bool(shots)
    frames, key, n, pieces, plates, meta = _removal_source(source, context, shots, plates)
    shots = pieces or shots
    bars = layers.matte(frames[:n])
    masks = _removal_selection(source, key, frames, n, shots, query, box=box, at=at, keep=keep, pick=pick,
                               also=also, others=others, protect=protect, protect_mode=protect_mode,
                               movers=movers, cast=cast, shadow=shadow)
    # Only a flow fill needs every instance excluded, even if selection used a point or box.
    donors = None

    def donor_mask():
        nonlocal donors
        if not (at or keep or box is not None):
            return masks.subject
        if donors is None:
            donors = _pixels(key, frames, query, True, None, shots)
        return donors

    spans = [regions.frame_span(s, n) for s in shots] if shots else [(0, len(frames))]
    hold_from = _working_tail_hold_start(source, meta, frames, n, context, explicit_shots, spans)
    stamp = None
    if not out and not any(plates):
        settings["host_flows"] = ENV.FLOW_CACHE_MIB.value > 0
        stamp = masks.fingerprint([settings, stem, n, key, shots, hold_from], frames, bars)
        reused = removal.lookup(stamp, donor_mask)
        if reused is not None:
            return reused
    draft = removal.Draft(frames[:n])
    results = []
    for k, ((lo, hi), given_plate) in enumerate(zip(spans, plates)):
        fkey = key if (lo, hi) == (0, len(frames)) else [key, lo, hi]
        results.append(_remove_shot(
            draft, masks, frames, slice(lo, hi), fkey, bars, donor_mask, given_plate, f"{stem}_s{k}" if shots else stem,
            camera=camera, grow=grow, feet=feet, carried=carried, steady=steady, flow=flow, parts=parts,
            reach=reach, aligned=aligned, protect_frames=protect_frames))
    result = _save_removal(source, path, stem, draft, masks, bars, spans, results, shots, pieces,
                           protect_mode, protect_frames, cast, frames=frames, hold_from=hold_from)
    if stamp is not None:
        removal.remember(stamp, result, donors)
    return result


@tool("plate_complete", "act", """
The model's drawing of a plate's never-seen patch put into the plate. `drawn` is the repair of layer_remove's patch
clip, a still clip, so the median of its frames is the drawing. Returns the completed plate (png) for layer_remove's
`plate`, and how much the drawing flickers between frames and how busy it is (mean chroma and edge strength on the
patch): a calm, plain drawing invents less.""", dict(
    state={"type": "string", "description": "layer_remove's patch state (npz)"},
    drawn={**S.VIDEO, "description": "the repair of the patch clip"},
    out=OUT), required=["state", "drawn"])
def plate_complete(state, drawn, out=None, dry_run=False):
    path = out or os.path.join(_dir(), f"plate_{T._slug(drawn)}_{T._digest([state, drawn], 8)}.png")
    if dry_run:
        return {"dry_run": True, "out": path}
    import numpy as np
    from PIL import Image
    from freedirector import layers
    from freedirector.codecs import viz
    with np.load(state) as z:
        patch = {k: z[k] for k in z.files}
    patch["box"] = tuple(int(v) for v in patch["box"])
    drawing, flicker, busy = layers.drawing(viz.read_video(T._existing_video(drawn, False)), patch["unknown"])
    Image.fromarray(layers.plate_done(patch, drawing)).save(T._writable(path))
    return {"plate": path, "flicker": round(flicker, 3), "busy": round(busy, 2)}


SUBJECT = {"type": "object", "description": "one of several edits set in at once: its words and how it is set in",
           "properties": {
               "take": {**S.QUERIES, "description": "detector queries of the subject in the original"},
               "take_edit": {**S.QUERIES, "description": "detector queries of the new subject in the edit"},
               "at": {**AT, "description": "points on the subject (it stays where it was): its first take query and "
                      "its take_edit queries are the instance at them"},
               "leave": {**LEAVE, "description": LEAVE["description"] + ", unless another subject takes them"},
               "select": {**SELECT, "description": "which of the old subject's pixels are taken, as draft_tint's "
                          "select: all (default), dominant (its largest colour class, with those of its hue on a "
                          "coloured surface, and what they enclose) or "
                          "bright (its bright grey pixels and what they enclose); both also drop the shade along its "
                          "outline (a white robe in shade kept about a third), so a garment is taken all, its skin and "
                          "hair left by name; the new subject's outline is taken whole"},
               "paste": {"type": "string", "enum": ["blend", "gradient"], "description": "blend (default: the edit's "
                         "pixels with a soft edge of 1-2 px) or gradient (pasted in the gradient domain: the edit's "
                         "texture with the original's tone at its edge, for a new object larger than the old one where "
                         "the edit re-rendered its surroundings lighter or darker and a soft edge shows the old "
                         "outline)"},
               "fill": {**S.VIDEO, "description": "the old subject's pixels the new one leaves (farther than `grow` px "
                        "from it) come from this video instead of the edit: layer_remove's draft of the old subject, "
                        "the clip's own background behind it"},
               "cast": {**S.QUERIES, "description": "cast masks (the cast tool's npz files): the old subject's shadow "
                        "or reflection in the original and, when the shape changed, the new one's in the edit; the "
                        "edit is taken on them too"}},
           "additionalProperties": False}


def _layer_grid(video, shape, label):
    """Read a complete, time-aligned layer. Allocate one movie even for long inputs."""
    import numpy as np
    from freedirector.film import _decoded

    frames, height, width, _ = shape
    result = np.empty(shape, dtype=np.uint8)
    try:
        for i, frame in enumerate(_decoded(video, (width, height, frames))):
            result[i] = frame.to_ndarray(format="rgb24")
    except (ValueError, OSError, IndexError) as e:
        raise ToolError(f"{label} must match the original job's full 24 fps grid. {e}") from e
    return result


def _same_output(dst, src):
    """Whether dst and src name the same file (direct path, symlink, or hard link)."""
    real_dst, real_src = os.path.realpath(dst), os.path.realpath(src)
    if real_dst == real_src:
        return True
    for a, b in ((dst, src), (real_dst, real_src)):
        try:
            if os.path.samefile(a, b):
                return True
        except OSError:
            pass
    return False


def _saved_mask_donor(video, shape, *, keep_tail=False):
    """Read a saved-mask composite donor in one pass, verifying the consumed original working grid
    (geometry, exact 24 fps starts, full coverage, right edge). When keep_tail=True (fresh take_edit
    tracking is also present), retain trailing frames for tracking after verifying the consumed prefix."""
    from fractions import Fraction
    import av
    import numpy as np

    n, height, width, _ = shape
    fps = T.FPS
    if not keep_tail:
        rgb = np.empty(shape, dtype=np.uint8)
        try:
            with av.open(video) as c:
                stream = c.streams.video[0]
                count = 0
                for index, frame in enumerate(c.decode(stream)):
                    if frame.pts is None or frame.pts * frame.time_base * fps != index:
                        raise ValueError(f"unaligned presentation time at frame {index}")
                    if index == n:
                        return rgb
                    if (frame.width, frame.height) != (width, height):
                        raise ValueError(f"wrong frame size at frame {index}")
                    rgb[index] = frame.to_ndarray(format="rgb24")
                    count += 1
                if count < n:
                    raise ValueError(f"only {count} of {n} frames")
                if stream.duration is None or stream.start_time is None:
                    raise ValueError("missing presentation end")
                end = (stream.duration + stream.start_time) * stream.time_base
                if abs(end - Fraction(n, fps)) > Fraction(1, 1000):
                    raise ValueError(f"wrong presentation end {end}")
        except (ValueError, OSError, IndexError) as e:
            raise ToolError(f"edited must cover the original {fps} fps grid: {e}") from e
        return rgb
    frames = []
    try:
        with av.open(video) as c:
            stream = c.streams.video[0]
            for index, frame in enumerate(c.decode(stream)):
                if index <= n and (frame.pts is None or frame.pts * frame.time_base * fps != index):
                    raise ValueError(f"unaligned presentation time at frame {index}")
                if (frame.width, frame.height) != (width, height):
                    raise ValueError(f"wrong frame size at frame {index}")
                frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) < n:
                raise ValueError(f"only {len(frames)} of {n} frames")
            if len(frames) == n:
                if stream.duration is None or stream.start_time is None:
                    raise ValueError("missing presentation end")
                end = (stream.duration + stream.start_time) * stream.time_base
                if abs(end - Fraction(n, fps)) > Fraction(1, 1000):
                    raise ValueError(f"wrong presentation end {end}")
    except (ValueError, OSError, IndexError) as e:
        raise ToolError(f"edited must cover the original {fps} fps grid: {e}") from e
    return np.stack(frames)


PLACE = {"type": "object", "additionalProperties": False,
         "description": "Move a cutout using layer_remove masks and edited=clean plate. To copy without erasing, "
                        "use one take query, edited=original and first/end in a single shot. Omit masks for a copy.",
         "properties": {
             "mirror": {"type": "boolean", "description": "Reflect the cutout across the frame before scale and shift."},
             "path": {"type": "array", "minItems": 1, "items": {"type": "array", "minItems": 3, "maxItems": 3,
                       "items": {"type": "number"}}, "description": "Increasing [frame, dx, dy] keys on the job. "
                       "Right and down positive, fractions of the canvas. Interpolate and hold at both ends."},
             "scale": {"type": "number", "description": "Positive size multiplier about the pivot (default 1)"},
             "pivot": {**S.PAIR, "items": {"type": "number", "minimum": 0, "maximum": 1},
                       "description": "[x,y] on each tracked box. Default centre, [.5,1] for the foot."},
             "smooth": {"type": "integer", "minimum": 0, "description": "Pivot smoothing radius in frames (default 0)"},
             "first": {"type": "integer", "minimum": 0, "description": "First job frame, with end"},
             "end": {"type": "integer", "minimum": 1, "description": "Exclusive end. Omit both for one whole shot."}}}


def _place(original, base, plate, masks, place, keep, key, tracking, take):
    import numpy as np
    from freedirector.layers import cutouts

    try:
        if take:
            settings = place
            if settings["end"] > len(base):
                raise ToolError("Keep a copy inside the original job")
            window = [[settings["first"]/T.FPS, settings["end"]/T.FPS]]
            subject = _union(key, tracking, take, all=False, shots=window)
            hole = np.zeros_like(subject)
            hold = np.zeros_like(subject)
        else:
            hole, subject, hold, settings = cutouts.load(masks, original, base.shape[:3], place)
        first, end = settings["first"], settings["end"]
        if keep:
            hold |= _union(key, tracking, keep, shots=[[first/24, end/24]])
        subject &= ~hold
        with stage("place_subject"):
            return cutouts.apply(base, plate, hole, subject, hold, **settings)
    except ValueError as e:
        raise ToolError(str(e)) from e


@tool("composite", "act", """
Edits set into the original at pixel precision, for a clip the model did not generate: each edit's pixels on its
subject (its pixels followed by the tracker in the original, `take`, and its whole outline in the edit, `take_edit`: the
tracker's pixels with the detector's mask of each frame, grown a few px). By default `keep` tracks the original,
allows a subject inside its wearer and cleans 2 px of mixed edge colour. For a foreground on an accepted layer
use `keep_source=base_video` to preserve all its tracked pixels through the final blend. Several edits
of one pass go in `subjects` (take and take_edit are one more), each with the parts inside its outline to leave as they
are (`leave`: a face, hands), the old subject's colour classes to take (`select`: its main class and what that
encloses), and for a new object larger or smaller than the old one a gradient-domain `paste` and a `fill` of
the place it leaves from layer_remove's draft, and its shadow or reflection to take with it (`cast`: the cast tool's
masks of the old one and, when the shape changed, of the new one in the edit; the top-level `cast` goes with `take`
and `take_edit`). Whatever the edit re-rendered around a subject is trimmed away: redrawn
water or grass only looks like the clip's, and any of it left in shows as a shimmer round the subject. Something of
the old subject outside its outline (a bell, a leash) goes in `take` by name; `reach` takes strong changes joined to a
subject without naming them, inside what the edit re-rendered (its region and margin, and every earlier pass's of its
chain back to `original`), at the price of that shimmer. `shots` limits tracking, including keep. Saved masks keep
their own timing. Use export_video on the silent mp4 for delivery. Reports old/new outline IoU, effective keep
coverage before growth and base pixels changed again before encoding (any RGB channel above the reported delta).""",
      dict(
    edited={**S.VIDEO, "description": "the edit: a finished branch or repair, or an mp4"},
    original={**S.JOB, "description": "the take or imported clip it started from"},
    base_video={**S.VIDEO, "description": "optional earlier layer on the original job's full 24 fps grid. "
                "Blend this edit onto that layer. Keep original as the job ID for take, leave, timeline and sound. "
                "The new selection replaces earlier work where they overlap. With masks, edge cleanup on "
                "the saved layer stays inside its support."},
    take={**S.QUERIES, "description": "detector queries of the subject in the original"},
    take_edit={**S.QUERIES, "description": "detector queries of the new subject in the edit"},
    keep={**S.QUERIES, "description": "detector queries of what stands in front of the subjects"},
    keep_source={"type": "string", "enum": ["original", "base_video"],
                 "description": "Track keep on original (default) or base_video for exact protection even at overlaps."},
    subjects={"type": "array", "items": SUBJECT, "minItems": 1, "description": "the edits set in at once, each its "
              "own subject (with take or take_edit, one more)"},
    all={"type": "boolean", "description": "every instance of the take queries (default: the surest)"},
    masks={"type": "string", "description": "layer_remove or draft_tint masks (npz). Take the edit on the hole "
           "or painted support without detecting the subject again. For place, use the full layer_remove masks."},
    cast={**SUBJECT["properties"]["cast"], "description": SUBJECT["properties"]["cast"]["description"] + " (the "
          "subject of take and take_edit)"},
    grow={"type": "integer", "minimum": 0, "description": "px each subject's outline is grown by (default 4). "
          "Omit for place, which uses the exact saved outline."},
    reach={"type": "integer", "minimum": 0, "description": "px beyond the outline in which a strong change joined to "
           "a subject is also taken (default 0: none)"},
    relief_px={"type": "integer", "minimum": 0, "maximum": 32,
               "description": "Optional width in pixels of lost dark seams on an aligned material edit (0: off). "
               "Use tracks.take and optionally tracks.keep. Compare to the plain composite: dark patterns and "
               "reflections can return too. Not for replacements, motion changes or new geometry."},
    shots=SHOTS, out=OUT, place=PLACE, tracks=compositing.TRACKS), required=["edited", "original"])
@stage("composite_outer")
def composite(edited, original, take=None, take_edit=None, keep=None, subjects=None, all=False, masks=None, grow=None,
              reach=0, shots=None, out=None, cast=None, dry_run=False, *, base_video=None, place=None,
              keep_source="original", tracks=None, relief_px=0):
    if not client.ID.fullmatch(original):
        raise ToolError("original must be the source job ID. To continue a pixel edit, pass the previous "
                        "layer as base_video and the next draft as edited.")
    on_base = keep_source == "base_video"
    if on_base and not (base_video and keep):
        raise ToolError("keep_source=base_video needs base_video and keep queries")
    if relief_px and (not tracks or not tracks.get("take") or tracks.get("take_edit") or keep or base_video):
        raise ToolError("relief_px needs the original outline in tracks.take, optionally tracks.keep, "
                        "without take_edit, keep queries or base_video.")
    subs = ([{"take": take, "take_edit": take_edit, "cast": cast}] if take or take_edit else []) + list(subjects or [])
    if tracks is not None:
        if not (tracks.get("take") or tracks.get("take_edit")):
            raise ToolError("Give tracks.take or tracks.take_edit from make_mask tracked_pixels")
        if subs or masks or place or shots or all or reach or cast or (keep and tracks.get("keep")):
            raise ToolError("Use measured tracks instead of fresh subjects or saved draft masks. "
                            "They include timing. Choose a keep query or tracks.keep.")
    if place is not None:
        from freedirector.layers import cutouts
        copying = (take and len(take) == 1 and not (masks or take_edit or subjects or base_video)
                   and edited == original and "first" in place and "end" in place)
        if not (copying or (masks and not subs)) or cast or all or shots or grow or reach:
            raise ToolError("For place give original, edited=clean plate, layer_remove masks and optional keep or "
                            "base_video. To copy give one take query, edited=original, place.first/end and no masks.")
        try:
            cutouts.validate(place)
        except ValueError as e:
            raise ToolError(str(e)) from e
    if grow is None:
        grow = 0 if place is not None else 4
    for k, s in enumerate(subs):
        if not (s.get("take") or s.get("take_edit")):
            raise ToolError(f"subjects[{k}]: give take, take_edit or both")
    if not (subs or masks or tracks):
        raise ToolError("composite needs where to take the edit: take, take_edit, subjects, tracks or masks")
    if cast and not (take or take_edit):
        raise ToolError("cast goes with take or take_edit; a subject's goes in its entry of subjects")
    check_point_timing(TOOLS["composite"].parameters["properties"],
                       dict(original=original, edited=edited, shots=shots, subjects=subs))
    given = [edited, original, take, take_edit, keep, all, masks, grow, reach]
    given += [subjects, shots] if subjects or shots else []
    given += [["cast", cast]] if cast else []
    if base_video is not None:
        given.append(["base_video", base_video])
    if on_base:
        given.append(["keep_source", keep_source])
    if place is not None:
        given.append(["place", place])
    if tracks:
        given.append(["tracks", tracks])
    if relief_px:
        given.append(["relief_px", relief_px])
    path = out or os.path.join(_dir(), f"composite_{T._slug(edited)}_{T._digest(given, 8)}.mp4")
    info = {"keep_source": keep_source} if keep else {}
    if dry_run:
        return {"dry_run": True, "out": path, **info}
    import numpy as np
    from freedirector import layers
    from freedirector.codecs import viz
    with stage("composite_inputs"):
        original_video = os.path.join(client.job_dir(original), "video.mp4")
        original_resolved = client.video(original)
        original_paths = (original_video,) if original_resolved == original_video else (original_video, original_resolved)
        if masks and not (base_video is not None or place is not None or tracks):
            managed = list(original_paths)
            if client.ID.fullmatch(edited):
                edited_video = client.video(edited)
                if edited_video != edited and edited_video not in managed:
                    managed.append(edited_video)
            if any(_same_output(path, m) for m in managed):
                raise ToolError("Choose an output distinct from managed job videos")
    orig, key = _frames(original)
    with stage("decode_donor"):
        video = T._existing_video(edited, False)
        previous = T._existing_video(base_video, False) if base_video is not None else None
        if previous or place is not None or tracks:
            inputs = dict.fromkeys(
                x for x in (previous, video, *original_paths, masks, *compositing.track_paths(tracks or {})) if x
            )
            if any(_same_output(path, x) for x in inputs):
                raise ToolError("Choose an output distinct from base_video, edited, original and masks")
            ed = orig if place and take else _layer_grid(video, orig.shape, "edited")
        elif masks:
            w_exp, h_exp, n_exp = T._canvas(original)
            if orig.shape != (n_exp, h_exp, w_exp, 3):
                got = f"{orig.shape[2]}x{orig.shape[1]}, {orig.shape[0]} frames" if orig.ndim == 4 else f"shape {orig.shape}"
                raise ToolError(
                    f"original {original} must cover its recorded {w_exp}x{h_exp}, {n_exp}-frame working grid (got {got})"
                )
            ed = _saved_mask_donor(video, (n_exp, h_exp, w_exp, 3), keep_tail=any(s.get("take_edit") for s in subs))
        else:
            ed = viz.read_video(video)
        base = _layer_grid(previous, orig.shape, "base_video") if previous else orig
    if previous:
        info["base_video"] = base_video
    keep_key = _key(os.path.realpath(previous), previous) if on_base else key
    if place is not None:
        frames, report = _place(original, base, ed, masks, place, keep, keep_key, base if on_base else orig, take)
        if base_video:
            info["base_overlap"] = compositing.base_overlap(orig, base, frames)
        with stage("encode_composite"), client.atomic_output(path) as temp:
            viz.write_video(temp, frames, crf=12)
        return dict(video=path, frames=len(frames), placement=report, **info)
    n, h, w = min(len(orig), len(ed)), orig.shape[1], orig.shape[2]
    none = np.zeros((n, h, w), bool)
    olds, news, parts, casts = [], [], [], []
    for s in subs:
        took = _union(key, orig, s.get("take"), all, shots=shots, at=s.get("at"))
        part = _union(key, orig, s.get("leave"), shots=shots, subject=took)[:n]
        old = took[:n] & ~part
        if s.get("select", "all") != "all" and old.any():
            old &= layers.filled(layers.body_weights(orig[:n], old, s["select"]) > 0.5)
        new = none.copy()
        for q in s.get("take_edit") or []:
            new |= _whole(_key(video, video), ed, q, all, shots, at=s.get("at"))[:n]
        thrown = none.copy()
        for file in s.get("cast") or []:
            thrown |= _cast_of(file, n, h, w)
        olds.append(old)
        news.append(new)
        parts.append(part)
        casts.append(thrown & ~part)
    if on_base:
        front = _union(keep_key, base, keep, shots=shots)
    else:
        front = _held(key, orig, keep, np.any(olds or [none], 0), shots) if keep else none
    # An exact guard can only subtract. Passing it to taken would also extend the
    # selection across the gap between two outlines, even at grow=0.
    edge = none if on_base else front
    target = none.copy() if keep and subs else None
    rendered = _rendered(edited, original, n, h, w) if subs else None
    picks = []                                            # each subject's pixels from the edit and from its fill
    for s, old, new, part, thrown in zip(subs, olds, news, parts, casts):
        hold = edge | part
        subject = old | new | thrown
        if keep:
            target |= subject & ~part
        with stage("grow_masks"):
            region = layers.taken(orig[:n], ed[:n], subject, hold if hold.any() else None, grow,
                                  rendered=rendered, reach=reach)
        if on_base:
            region &= ~front
        filler = none
        if s.get("fill"):
            # The new outline and explicit cast both come from the edit. Reuse the subject buffer.
            filler = subject
            for i in range(n):
                filler[i] = region[i] & ~layers.grow(new[i] | thrown[i], grow)
            region[filler] = False
        picks.append((region, filler))
    hole, tint_keep, support = none, None, None
    if masks or tracks:
        with stage("read_masks"):
            if tracks:
                selected, measured = compositing.read_tracks(tracks, none.shape)
                info.update(measured)
            else:
                selected, tint_keep = _composite_masks(masks, original, none.shape)
        with stage("grow_masks"):
            hole = layers.taken(orig[:n], ed[:n], selected, edge if edge.any() else None, grow)
            if on_base:
                hole &= ~front
            if tint_keep is not None:
                hole[tint_keep] = False
            if keep or tracks or base_video is not None:
                support = selected if tint_keep is None else selected & ~tint_keep
            if target is not None:
                target |= support
            del selected
    if keep:
        info["keep_coverage"] = compositing.keep_coverage(front, support if target is None else target)
        del target
    with stage("combine_masks"):
        # A fresh draft usually contains the unedited original outside its saved support.
        # Growth still controls edge strength inside it. Keep earlier work on the other side.
        strict = bool(tracks) or base_video is not None and support is not None
        saved_hole = hole & support if strict else hole
        # Single masks can be shared read-only. Stacking even a single mask copies the whole clip.
        used = np.any([saved_hole] + [e for e, _ in picks], 0) if picks else saved_hole
        hold = front | (np.any(parts, 0) & ~used) if parts else front  # left by one subject and taken by none
        hold = hold if hold.any() else None
        subjects_to_blend = [e for (e, _), s in zip(picks, subs) if s.get("paste", "blend") == "blend"]
        blended = np.any([hole] + subjects_to_blend, 0) if subjects_to_blend else hole
        limit = None
        if strict:
            # used excludes the foreground. Despill can still clean its mixed edge
            # inside the saved support. A tint's explicit guards always stay untouched.
            limit = np.any([support, *subjects_to_blend], 0) if subjects_to_blend else support
        base = base[:n]
    with stage("blend"):
        frames = layers.blend(base, ed[:n], blended, keep=hold, spill=not on_base, limit=limit)
    if relief_px:
        compositing.restore_relief(orig, frames, saved_hole, relief_px)
        info["relief_px"] = relief_px
    for (_, filler), s in zip(picks, subs):
        if s.get("fill"):
            with stage("decode_donor"):
                fill = viz.read_video(T._existing_video(s["fill"], False))
            if len(fill) < n or fill.shape[1:3] != (h, w):
                raise ToolError(f"fill {s['fill']} is {len(fill)} frames of {fill.shape[2]}x{fill.shape[1]}, the "
                                f"composite {n} of {w}x{h}")
            # Every selected edit wins over every fill, including the fill's feather.
            # Blend one frame at a time to avoid copying the entire composite per fill.
            filler[used] = False
            for i in np.flatnonzero(filler.any((1, 2))):
                one = slice(i, i + 1)
                with stage("blend"):
                    frames[one] = layers.blend(frames[one], fill[one], filler[one], spill=False,
                                               keep=None if hold is None else hold[one], limit=~used[one])
            del fill
    for (edit, _), s in zip(picks, subs):
        if s.get("paste") == "gradient":                  # last: its edge takes the tone of what is round it now
            for i in np.flatnonzero(edit.any((1, 2))):
                frames[i] = layers.paste(ed[i], frames[i], edit[i], margin=4)
    with stage("restore_guards"):
        if on_base and hold is not None:
            # A gradient solver can fall back to a soft paste across the boundary.
            _restore_pixels(frames, base, hold)
        if tint_keep is not None:
            # The paint mask's own foreground remains exact through edge feathering. An explicitly
            # selected second subject can still cover it.
            saved = tint_keep & ~used if picks else tint_keep
            _restore_pixels(frames, base, saved)
    if base_video:
        with stage("composite_stats"):
            info["base_overlap"] = compositing.base_overlap(orig, base, frames)
    with stage("composite_output"):
        output = T._writable(path)
    with stage("encode_composite"):
        viz.write_video(output, frames, crf=12)
    with stage("composite_stats"):
        res = {"video": path, "frames": n, "edit_share": round(float(used.mean()), 4),
               "rendered_share": round(float(rendered.mean()), 4) if rendered is not None else None,
               "kept_share": round(float(front.mean()), 4)}
        fillers = [f for _, f in picks if f is not none]
        if fillers:
            filled = np.any(fillers, 0) if len(fillers) > 1 else fillers[0]
            if filled.any():
                res["filled_share"] = round(float(filled.mean()), 4)
        view = _visible_view(original, (n, h, w)) if olds else None
        fits = [compositing.overlap(old[view], new[view]) for old, new in zip(olds, news)]
        res.update(fits[0] if fits else {})
        res.update(info)
        if len(subs) > 1:
            res["subjects"] = [{"take": s.get("take"), "take_edit": s.get("take_edit"),
                                "edit_share": round(float(e.mean()), 4), **fit}
                               for s, (e, _), fit in zip(subs, picks, fits)]
    return res


def _rendered(edited, original, n, h, w):
    """The pixels [n, h, w] an edit re-rendered: a branch's, repair's or latent edit's region and margin, with every
    earlier pass's of its chain back to `original`, as finish_edit reads them; None for an mp4 or a job without a
    region."""
    from freedirector.vision import seams
    rec = None if client.video(edited) == edited else T._finished(edited)
    if rec is None or not (rec["job"]["kind"] == "latent_edit" or finished._regions_of(rec["job"])):
        return None
    region, band, _ = finished._chain_parts(rec, original)
    weight = region if band is None else (region + band).clamp(0, 1)
    return seams.to_pixels(weight, n, h, w).numpy()


# ---- the chains -------------------------------------------------------------------------------------------------


@tool("layer_retouch", "act", """
A removal draft refined by patches, for what a look at it still shows (a ghost of the object's outline, a line
that does not run on through the fill, a flat or smeared patch, something the fill covered that the clip shows); no
model runs. Each patch is a polygon in screen pixels keyed over frames (`keys`: [frame, x1, y1, x2, y2, x3, y3,
...], the same vertices in the same order in every key, the first three not on one line; between two keys the
vertices move on straight lines, from the first key's frame to the last's inclusive) whose pixels are replaced by a
donor's, with a soft edge (`feather`). The donor is the original clip (default: it restores what the fill wrongly
covered) or the draft (`draft`), in the same frame or a fixed `frame` (a frame that shows the place clean), or a
completed plate png (`plate`: plate_complete's), at the polygon's place moved by `offset` (a clone of texture
beside it), or warped onto it from donor `points`: three (where the first three vertices' content lies in the
donor: carries a view across a camera move) or four (corners of a plane seen at another angle). `texture` takes
only the donor's detail finer than that blur and keeps the draft's colour; `sharp`, `bias`, `highlights` and
`opacity` match the patch to its surroundings; `shutter` ([dx, dy, zoom]: the travel during the exposure, the keyed
pose in its middle) smears it as a long exposure would. Patches apply in order. With masks, the patch and its
feather stay inside the measured pixels. For a spatial clone use a patch larger than the hole and match_tone
to adapt the donor to the surrounding draft. Check for copied objects. A patch that flickers, jumps at its
first or last frame or shows an edge is worse than none: look at consecutive frames. Returns the refined draft.""", dict(
    source=S.JOB,
    draft={**S.VIDEO, "description": "the removal draft to refine (the same length and size as the source)"},
    masks={"type": "string", "minLength": 1, "description": "optional layer_remove masks or unknown_masks, or draft_tint masks. "
           "Clip every write to these pixels. Feather fades inward at the mask edge."},
    match_tone={"type": "boolean", "description": "with masks, match the donor to the surrounding draft. "
                "Cover clean pixels just beyond the hole with the patch for this measurement."},
    patches={"type": "array", "minItems": 1, "items": {"type": "object", "required": ["keys"],
             "additionalProperties": False, "properties": {
                 "keys": {"type": "array", "minItems": 1, "items": {"type": "array", "minItems": 7,
                          "items": {"type": "number"}}, "description": "[frame, x1, y1, x2, y2, x3, y3, ...] per key"},
                 "offset": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                            "description": "[dx, dy] px added to where the donor is read"},
                 "points": {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 8,
                            "description": "donor points of the first three (affine) or four (perspective) vertices"},
                 "frame": {"type": "integer", "minimum": 0, "description": "donor frame (default: each frame its own)"},
                 "plate": {"type": "string", "description": "a completed plate png as the donor"},
                 "draft": {"type": "boolean", "description": "read the draft instead of the original"},
                 "feather": {"type": "number", "minimum": 0, "maximum": 100, "description": "edge sigma, px (default 2)"},
                 "opacity": {"type": "number", "minimum": 0, "maximum": 1},
                 "texture": {"type": "number", "minimum": 0, "maximum": 100,
                             "description": "take only the donor's detail finer than this blur sigma"},
                 "shutter": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                             "description": "[dx, dy, zoom]: travel during the exposure"},
                 "highlights": {"type": "number", "minimum": 0, "maximum": 1,
                                "description": "share taken off what lies above mid-grey"},
                 "sharp": {"type": "number", "minimum": -1, "maximum": 3, "description": "unsharp amount"},
                 "bias": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                          "description": "RGB levels added"}}}},
    out=OUT), required=["source", "draft", "patches"])
def layer_retouch(source, draft, patches, out=None, dry_run=False, *, masks=None, match_tone=False):
    if match_tone and not masks:
        raise ToolError("match_tone needs masks to identify the surrounding background")
    given = [source, draft, patches] + ([masks, match_tone] if masks else [])
    path = out or os.path.join(_dir(), f"retouch_{T._slug(source)}_{T._digest(given, 8)}.mp4")
    if dry_run:
        from PIL import Image
        from freedirector.layers.retouching import inspect_patches

        rec = client.record(source) if isinstance(source, str) and client.ID.fullmatch(source) else None
        canvas = rec.get("canvas") if isinstance(rec, dict) else None
        shape = None
        vis_interval = None
        if isinstance(canvas, (list, tuple)) and len(canvas) == 3 and all(isinstance(v, int) and v > 0 for v in canvas):
            w, h, n = canvas
            shape = (n, h, w)
            vis_end = _visible_view(source, shape)[0].stop
            vis_interval = (0, int(vis_end))
        plate_shapes = {}
        for name in {p["plate"] for p in patches if isinstance(p, dict) and isinstance(p.get("plate"), str)}:
            try:
                with Image.open(name) as im:
                    pw, ph = im.size
                plate_shapes[name] = (ph, pw)
            except (OSError, ValueError) as e:
                raise ToolError(f"layer_retouch: cannot read plate {name!r}: {e}") from e
        try:
            patch_reports = inspect_patches(
                patches, shape, visible_interval=vis_interval, plate_shapes=plate_shapes or None,
            )
        except ValueError as e:
            raise ToolError(f"layer_retouch: {e}") from e
        preview = {
            "dry_run": True,
            "out": path,
            "geometry_available": shape is not None,
            "bounds_meaning": (
                "proposed_polygon_bounds_px reports proposed polygon support only, not actual changed pixels "
                "(masks, protection, feathering, shutter, and opacity alter effective writes)."
            ),
            "constraints": {
                "has_limit_masks": bool(isinstance(masks, str) and os.path.isfile(masks)),
                "match_tone": bool(match_tone),
            },
            "patches": patch_reports,
        }
        if shape is not None:
            preview["canvas"] = {"width": shape[2], "height": shape[1], "frames": shape[0]}
            preview["visible_interval"] = list(vis_interval)
            vlo, vhi = vis_interval
            if vlo < vhi:
                preview["visible_first"] = vlo
                preview["visible_last"] = vhi - 1
                preview["visible_frame_count"] = vhi - vlo
            else:
                preview["visible_frame_count"] = 0
        else:
            preview["note"] = "Source canvas grid unavailable; frame-upper-bound and visible-interval checks were skipped."
        return preview
    import numpy as np
    from PIL import Image
    from freedirector import layers
    from freedirector.codecs import viz
    frames, _ = _frames(source)
    plates = {}
    for name in {p["plate"] for p in patches if "plate" in p}:
        with Image.open(name) as im:
            plates[name] = np.asarray(im.convert("RGB"))
    limit, misses, stats = None, set(), {}
    try:
        if masks:
            limit, keep = _composite_masks(masks, source, frames.shape[:3])
            if keep is not None:
                limit = limit & ~keep
        result = layers.retouch(frames, viz.read_video(T._existing_video(draft, False)), patches, plates,
                                limit=limit, match_tone=match_tone, misses=misses, stats=stats)
    except ValueError as e:
        raise ToolError(f"layer_retouch: {e}") from e
    viz.write_video(T._writable(path), result, crf=8)
    report = {"draft": path, "frames": len(result), "applied": stats}
    if misses:
        report["warnings"] = [f"Insufficient rim for tone matching in {len(misses)} frames starting at "
                              f"{min(misses)}. Inspect the uncorrected patch or widen the polygon."]
    return report


def _shot_points(at, shots):
    if not shots:
        return [[list(p) for p in at or ()]]
    return _point_groups(at, [(_frame_index(a, "Shot time"), _frame_index(b, "Shot time")) for a, b in shots])


def check_point_timing(props, args, folder=None):
    """Verify pin ownership against selected shots and known working canvas lengths."""
    shots = args.get("shots")

    def verify(label, pts, clock):
        if not pts:
            return
        try:
            if shots:
                _shot_points(pts, shots)
            if clock is not None:
                _point_groups(pts, [(0, clock)])
        except ToolError as err:
            suffix = f"; working frames [0,{clock})" if clock is not None else ""
            raise ToolError(f"{label}: {err}{suffix}") from err

    for field in ("at", "keep"):
        if field in args and args[field] is not None and props.get(field, {}).get("items") is S.POINT:
            ctx = args.get("context")
            count = (ctx["frames"] if isinstance(ctx, dict) and type(ctx.get("frames")) is int
                     else T.working_frames(args.get("source"), folder))
            verify(field, args[field], count)
    for i, sub in enumerate(args.get("subjects") or ()):
        if not isinstance(sub, dict) or not sub.get("at"):
            continue
        for side, key in (("take", "original"), ("take_edit", "edited")):
            if sub.get(side):
                verify(f"subjects[{i}].at", sub["at"], T.working_frames(args.get(key), folder))
