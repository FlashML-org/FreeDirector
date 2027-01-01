"""The mask spec's grammar, shared by the worker, which evaluates masks, and the harness, which checks
them before it queues a job (no torch here)."""
import math

BASES = ("attention", "kmeans", "box", "shape", "file", "latent_file", "detector", "union", "intersect", "minus")
MODIFIERS = ("time", "shift", "shift_path", "scale", "trail", "flip", "retime", "bbox", "dilate", "temporal", "invert")
REGION = ("feather", "protect")             # shape a re-rendered region: only at the top of its spec
KEYS = BASES + MODIFIERS + REGION


def valid_scale(value):
    """Keep both size and inverse size in the normal float32 range for the affine grid."""
    return type(value) in (int, float) and 2.0**-126 <= value <= 2.0**126


def _shape(value, where):
    if not isinstance(value, dict) or set(value) - {"kind", "box", "degrees", "inner"}:
        return [f"{where}: give kind, box and optional degrees and inner"]
    out = []
    if value.get("kind") not in ("ellipse", "rectangle"):
        out.append(f"{where}.kind: choose ellipse or rectangle")
    box = value.get("box")
    if (not isinstance(box, list) or len(box) != 4 or not all(type(v) in (int, float) for v in box)
            or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
        out.append(f"{where}.box: give [left, top, right, bottom] in 0..1 before rotation")
    angle, inner = value.get("degrees", 0), value.get("inner", 0)
    if type(angle) not in (int, float) or not -360 <= angle <= 360:
        out.append(f"{where}.degrees: give clockwise rotation in -360..360")
    if type(inner) not in (int, float) or not 0 <= inner < 1:
        out.append(f"{where}.inner: give the inner size fraction in [0, 1)")
    return out


def problems(spec, top=True, where="mask"):
    """What is wrong with a mask spec's form, as messages ([] if nothing): each mask is an object with
    exactly one base and only known keys, feather and protect only at the top."""
    if not isinstance(spec, dict):
        return [f"{where}: a mask is an object, not {type(spec).__name__}"]
    out = []
    for key in spec:
        if key in REGION and not top:
            out.append(f"{where}: {key!r} goes at the top of a region's spec, not inside a mask")
        elif key not in KEYS:
            out.append(f"{where}: unknown key {key!r} (known: {', '.join(KEYS)})")
    bases = [k for k in BASES if k in spec]
    if len(bases) != 1:
        out.append(f"{where}: needs exactly one of {', '.join(BASES)}" +
                   (f"; has {', '.join(bases)}" if bases else ' (the whole frame is {"box": [0, 0, 1, 1]})'))
    if "box" in spec:
        box = spec["box"]
        if (not isinstance(box, list) or len(box) != 4
                or not all(type(v) in (int, float) for v in box)
                or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
            out.append(f"{where}.box: give [left, top, right, bottom] in 0..1")
    if "shape" in spec:
        out += _shape(spec["shape"], f"{where}.shape")
    if "scale" in spec and not valid_scale(spec["scale"]):
        out.append(f"{where}.scale: give a positive size factor with a finite float32 inverse")
    if "shift_path" in spec:
        path = spec["shift_path"]
        if "shift" in spec:
            out.append(f"{where}: choose shift or shift_path")
        if (not isinstance(path, list) or not path
                or not all(isinstance(p, list) and len(p) == 3
                           and all(type(x) in (int, float) and math.isfinite(x) for x in p)
                           and p[0] >= 0 and max(abs(p[1]), abs(p[2])) <= 1 for p in path)
                or any(p[0] >= q[0] for p, q in zip(path, path[1:]))):
            out.append(f"{where}.shift_path: give increasing [seconds,dy,dx] with shifts in [-1,1]")
    parts = []
    for key in ("union", "intersect"):
        if key in spec:
            if isinstance(spec[key], list) and spec[key]:
                parts += [(f"{where}.{key}[{i}]", s) for i, s in enumerate(spec[key])]
            else:
                out.append(f"{where}.{key}: a non-empty list of masks")
    if "minus" in spec:
        if isinstance(spec["minus"], list) and len(spec["minus"]) == 2:
            parts += [(f"{where}.minus[{i}]", s) for i, s in enumerate(spec["minus"])]
        else:
            out.append(f"{where}.minus: [a, b], two masks")
    if top and "protect" in spec:
        parts.append((f"{where}.protect", spec["protect"]))
    if isinstance(spec.get("kmeans"), dict) and "overlap" in spec["kmeans"]:
        parts.append((f"{where}.kmeans.overlap", spec["kmeans"]["overlap"]))
    for path, part in parts:
        out += problems(part, False, path)
    return out


def check(spec):
    """Raise ValueError naming every problem of a mask spec."""
    found = problems(spec)
    if found:
        raise ValueError("bad mask spec: " + "; ".join(found))
    return spec
