# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Shot-local observations and measured motion using existing harness tools."""
import math

from freedirector.vision import maskspec
from freedirector.harness import ToolError
from . import bind


TRACK = {"track_subject", "foreground_guard"}
GROUND = {"locate_part", "cross_shot_identity"}
KEYS = TRACK | GROUND | {"motion_envelope", "move_tracked"}


def tracking(values, first, end):
    """Use the detector's native point/instance semantics. A guard is a measured mask too."""
    if {"track", "grid", "within"} & values.keys():
        raise ToolError("Omit track, grid and within. This recipe tracks on the latent grid over the selected "
                        "shot or first/end. Use raw make_mask for other detector settings.")
    if "at" in values or ("pick" in values and values["pick"] not in ("leftmost", "rightmost", "largest")):
        raise ToolError("Use near=[x,y,job seconds] for one point from locate_part. "
                        "Here pick selects leftmost, rightmost or largest.")
    if type(values.get("fill", False)) is not bool:
        raise ToolError("Tracking fill is true or false. Set fill=auto, knn or plate on the move instead.")
    bind.only(values, ("query", "near", "pick", "all", "fill", "dilate", "min_share", "protect", "exclude", "minus",
                       "hue", "min_chroma"))
    hue = values.get("hue")
    if "hue" in values and (not isinstance(hue, list) or len(hue) != 2 or
                            not all(_finite(v) and 0 <= v <= 360 for v in hue)):
        raise ToolError("Use hue=[lo,hi] in CIE Lab degrees 0..360. Descending bounds cross zero.")
    if "min_chroma" in values and (not hue or not _finite(values["min_chroma"]) or values["min_chroma"] < 0):
        raise ToolError("Use nonnegative CIE Lab min_chroma with hue (default 10).")
    if "min_share" in values and (not _finite(values["min_share"]) or not 0 < values["min_share"] <= 1):
        raise ToolError("min_share must be a positive fraction up to 1")
    if sum(bool(values.get(k)) for k in ("near", "pick", "all")) > 1:
        raise ToolError("Select one instance with near or pick, or explicitly request all")
    if not isinstance(values.get("query"), str) or not values["query"].strip():
        raise ToolError("Give a visible subject query")
    window = [first/24, end/24]
    point = values.get("near")
    if "near" in values:
        if (not isinstance(point, list) or len(point) != 3 or not all(_finite(v) for v in point)
                or not all(0 <= x <= 1 for x in point[:2]) or not 0 <= point[2] < end/24
                or not first <= round(point[2]*24) < end):
            raise ToolError(f"Use near=[x,y,job seconds] with x,y in [0,1] and a frame in [{first},{end}). "
                            "Divide the job frame by 24.")
        if values.get("exclude"):
            raise ToolError("near selects a box directly and skips exclude. Use protect for objects to keep.")
    detector = dict(values, within=window, grid="latent", track=True)
    return dict(detector=detector, time=window, feather=0)


def _finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def _key(key, kind):
    if isinstance(key, dict) and set(key) == {"ref"}:
        key = key["ref"]
    if not isinstance(key, str) or not key:
        sender = {"track": "track_subject", "guard": "foreground_guard", "envelope": "motion_envelope"}[kind]
        raise ToolError(f"Give {kind} from {sender} measured with dry_run=false on this version.")
    return key


def _read(handles, key, kind):
    item = handles.read(_key(key, kind))
    if item["tool"] != "make_mask" or item["kind"] != kind:
        raise ToolError(f"Use the {kind} handle from this session")
    return item["value"]


def measurement(handles, values):
    """Bind a feature comparison to the measured reference and optionally its commanded path."""
    if "tracked_pixels" in values or "track" in values and "envelope" in values:
        raise ToolError("Choose one track or envelope. It supplies the measured reference pixels.")
    area = _read(handles, values.pop("envelope"), "envelope") if "envelope" in values else {}
    track = _read(handles, area.get("track") or values.pop("track", None), "track")
    if values.setdefault("ref", track["source"]) != track["source"]:
        raise ToolError(f"Use ref={track['source']} for this track or measure a new track on the intended parent.")
    values["tracked_pixels"] = handles.track_pixels(track)
    if "path" in area and not any(k in values for k in ("at", "shot", "first", "end")):
        values["at"] = [f for f, _, _ in area["path"]]
    return track["first"], track["end"], area.get("path")


def _base(mask):
    return {k: v for k, v in mask.items() if k not in ("protect", "feather")}


def _check_parent(args, track):
    source = track["source"]
    if args.get("source", source) != source:
        raise ToolError(f"The track belongs to {source} in [{track['first']},{track['end']}). "
                        f"For {args['source']} repeat track_subject, any foreground_guard and motion_envelope "
                        "on that version. Check the path and overlay before moving.")


def check_path(path, first, end):
    from freedirector.layers import cutouts
    try:
        cutouts.check_path(path, first, end)
    except ValueError as e:
        raise ToolError(f"{e}. Use job frames in [{first},{end}).") from e


def envelope(handles, args):
    """Interpolate matching mask shifts. The harness takes [dy,dx] and the agent writes [dx,dy]."""
    if "mask" in args and "track" not in args:
        if not isinstance(args["mask"], dict) or set(args["mask"]) != {"ref"}:
            raise ToolError("Give track from track_subject or a single tracked latent make_mask.")
        args = dict(args)
        args["track"] = args.pop("mask")
    bind.only(args, ("track", "path", "guard", "local", "source", "scale"))
    if type(args.get("local", False)) is not bool:
        raise ToolError("local must be true or false")
    key = _key(args.get("track"), "track")
    track = _read(handles, key, "track")
    _check_parent(args, track)
    scale = args.get("scale", 1)
    if not maskspec.valid_scale(scale):
        raise ToolError("Use a positive scale factor for the tracked subject")
    first, end = track["first"], track["end"]
    path = args.get("path", [[first, 0., 0.]] if scale != 1 else None)
    check_path(path, first, end)
    h, w = track["grid"][-2:]
    shifts = {(0, 0)}
    x = y = 0
    for _, dx, dy in path:
        u, v = round(dx*w), round(dy*h)
        # Dilation by one token covers two latent cells on each side.
        n = max(1, math.ceil(max(abs(u-x), abs(v-y))/3))
        shifts.update((round(y+(v-y)*i/n), round(x+(u-x)*i/n)) for i in range(1, n+1))
        x, y = u, v
    if len(shifts) == 1 and scale == 1:
        raise ToolError(f"The displacement rounds to zero on the {w} by {h} grid. "
                        "Check the path or use a finer movement method.")
    subject = _base(track["mask"])
    resize = dict(scale=scale) if scale != 1 else {}
    if args.get("local", bool(resize)):
        shifted = dict(subject, shift_path=[[frame/24, dy, dx] for frame, dx, dy in path], **resize)
        mask = dict(union=[subject, shifted], time=[first/24, end/24], feather=1)
    else:
        union = [dict(subject, shift=[y/h, x/w]) for y, x in sorted(shifts)]
        if resize:
            union.append(dict(subject, shift_path=[[frame/24, dy, dx] for frame, dx, dy in path], **resize))
        mask = dict(union=union, time=[first/24, end/24], feather=1, dilate=1)
    guards = [track["mask"]["protect"]] if track["mask"].get("protect") else []
    if "guard" in args:
        guard = _read(handles, args["guard"], "guard")
        if guard["source"] != track["source"] or guard["first"] > first or guard["end"] < end:
            raise ToolError(f"The guard must cover [{first},{end}) on {track['source']}. "
                            f"Got [{guard['first']},{guard['end']}) on {guard['source']}.")
        guards.append(_base(guard["mask"]))
    if guards:
        mask["protect"] = guards[0] if len(guards) == 1 else dict(union=guards)
    return dict(source=track["source"], mask=mask), dict(track=key, path=path, time=mask["time"], **resize)


def move(handles, values):
    """Use the measured sweep for writes and its original track for the single move."""
    from freedirector.harness.tools import FILLS
    args = dict(values)
    name = bind.branch_name(args)
    bind.only(args, ("source", "envelope", "prompt", "fill", "start", "start_reason", "region_bias", "reweight",
                     "keep_audio", "from_visible"))
    area = _read(handles, args.pop("envelope", None), "envelope")
    track = _read(handles, area["track"], "track")
    _check_parent(area, track)
    _check_parent(args, track)
    start = args.setdefault("start", 2)
    if type(start) is not int or not 1 <= start <= 7:
        raise ToolError("A move needs a stored start from 1 to 7. Step 0 has no subject signal.")
    fill = args.pop("fill", "auto")
    if fill not in FILLS["move"]:
        raise ToolError("Use fill=auto, knn or plate for the exposed background.")
    path = area["path"]
    op = dict(type="move", mask=_base(track["mask"]), fill=fill,
              dx=[[frame/24, dx] for frame, dx, _ in path], dy=[[frame/24, dy] for frame, _, dy in path])
    if "scale" in area:
        op.update(scale=area["scale"], from_visible=True)
        args.setdefault("keep_audio", True)
    if "from_visible" in args:
        op["from_visible"] = args.pop("from_visible")
    return dict(args, source=track["source"], mask=area["mask"], time=area["time"], state_ops=[op], **name)


def lift(handles, values):
    """Keep explicit branch operations separate from the measured contact correction."""
    if "envelope" not in values:
        if not values.get("source") or not (values.get("state_ops") or values.get("edits")):
            raise ToolError("Give envelope from motion_envelope with the contact path, "
                            "or supply source and custom branch state_ops or edits.")
        return dict(values)
    args = move(handles, values)
    if args["start"] != 2:
        reason = ("Redraw the pose and exposed surface around the changed contact." if args["start"] == 1
                  else "Preserve the pose while adjusting the contact gap.")
        args.setdefault("start_reason", reason)
    return args
