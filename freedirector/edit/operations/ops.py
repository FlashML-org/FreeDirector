# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The latent operations: what an edit does to a take's noisy state and to the prompt's pull, one value each. Every
action is a recipe of them (freedirector/harness/rendering/kinds.py builds it; Edit.latent shows it): remove is a Fill of its object
and a push of its words, move a Shift with a pull and a push, mirror a Flip and a Refine, count a Renoise of every
instance, duplicate a Copy of one instance, replace a Renoise of the room round the object with its outline painted, a
pull and a Lock. compose()
renders passes built from them: what no recipe makes, or a recipe changed in one place.

A Pass is one region re-rendered from one denoising step (entry): the operations on the state entering that step,
the steering from it on, a refine and a lock. It compiles to the harness's branch edit (Pass.edit) and a branch edit
decompiles into its Pass (Pass.of), exactly: an action's edit and the Pass Edit.latent shows are the same edit."""
from dataclasses import dataclass, replace

from freedirector.edit.region import Region
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import span

FILLS = {"auto": "auto", "plate": "plate", "knn": "knn", "hold": "knn_hold"}      # the API's names: the worker's


def _spec(region):
    """A region's mask spec: a Region's, a Box's or [x0, y0, x1, y1]'s, or a spec given as it is."""
    if isinstance(region, Region):
        return region.spec
    return region if isinstance(region, dict) else Region.box(region).spec


def _seed(seed):
    if seed != "take" and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise EditError(f"seed {seed!r}: \"take\" (the take's own noise) or a whole number (a new draw)")
    return seed


def _fill(method):
    if method not in FILLS:
        raise EditError(f"fill {method!r}: one of {', '.join(FILLS)}")
    return FILLS[method]


def _rgb(rgb):
    if len(rgb) != 3 or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in rgb):
        raise EditError(f"rgb {list(rgb)}: three numbers in 0..1")
    return list(rgb)


@dataclass(frozen=True)
class Fill:
    """The region takes the background at the entry step: "plate" puts the take's own background there and holds
    it (only its border re-rendered), "knn" copies nearby background in and re-renders it, "hold" copies it in and
    holds it, "auto" the plate when the camera is still and the take shows the place. A removal's operation; exclude:
    cells the kNN never copies from (a new object beside the hole and what is left of the old one)."""
    region: object
    method: str = "auto"
    seed: object = "take"
    exclude: object = None

    def raw(self):
        out = {"type": "remove", "fill": _fill(self.method), "seed": _seed(self.seed), "mask": _spec(self.region)}
        return {**out, "exclude": _spec(self.exclude)} if self.exclude is not None else out


@dataclass(frozen=True)
class Shift:
    """The region's cells, signal and noise, moved dx of the frame's width at the entry step (+ right); the cells it
    leaves take the background (fill, as Fill's). A move's operation."""
    region: object
    dx: float
    fill: str = "auto"
    seed: object = "take"

    def raw(self):
        if not -1 < self.dx < 1:
            raise EditError(f"dx {self.dx}: a fraction of the frame's width, between -1 and 1")
        return {"type": "move", "dx": self.dx, "fill": _fill(self.fill), "seed": _seed(self.seed),
                "mask": _spec(self.region)}


@dataclass(frozen=True)
class Flip:
    """The region's cells, signal and noise, mirrored about the frame's vertical centre at the entry step; the cells
    it leaves take the background (fill, as Fill's). A mirror's operation."""
    region: object
    fill: str = "auto"
    seed: object = "take"

    def raw(self):
        return {"type": "mirror", "fill": _fill(self.fill), "seed": _seed(self.seed), "mask": _spec(self.region)}


@dataclass(frozen=True)
class Renoise:
    """Fresh noise in the region at the entry step (seed "take", the take's own, or a number, a new draw): the model
    draws again what the region holds. With paint (an rgb in 0..1) the old object's outline (default the region) is
    painted that flat colour first, so what is drawn takes its outline, pose and size and none of its look. A
    count's and a replacement's operation."""
    region: object
    seed: object = "take"
    paint: tuple = None
    outline: object = None

    def raw(self):
        op = {"type": "renoise", "seed": _seed(self.seed), "mask": _spec(self.region)}
        if self.paint is not None:
            op.update(fill_rgb=_rgb(self.paint), blur_mask=_spec(self.region if self.outline is None else self.outline))
        elif self.outline is not None:
            raise EditError("renoise: an outline is painted with paint (an rgb); give paint, or no outline")
        return op


@dataclass(frozen=True)
class Copy:
    """The region's cells, signal and noise, copied dx of the frame's width (+ right) into a new place at the entry
    step, the region kept as it is: one more of what it holds. A duplicate's operation."""
    region: object
    dx: float

    def raw(self):
        if not -1 < self.dx < 1:
            raise EditError(f"dx {self.dx}: a fraction of the frame's width, between -1 and 1")
        return {"type": "duplicate", "dx": self.dx, "mask": _spec(self.region)}


@dataclass(frozen=True)
class Steer:
    """The prompt's words pulled into the region (strength above 0; 3 a firm pull) or pushed out of it (below 0; -2 a
    firm push), from the entry step on; region: where (default the pass's region); outside: the strength outside it
    (default none, the rest of the frame as the prompt has it)."""
    words: str
    strength: float
    region: object = None
    outside: float = None

    def raw(self):
        if not isinstance(self.words, str) or not self.words.strip():
            raise EditError("steer: give the prompt's words, as the prompt says them")
        if not self.strength:
            raise EditError(f"steer {self.words!r}: a strength above 0 pulls, below 0 pushes; 0 does nothing")
        out = {"phrase": self.words, "inside": self.strength}
        out.update({"region": _spec(self.region)} if self.region is not None else {})
        out.update({"outside": self.outside} if self.outside is not None else {})
        return out


def pull(words, strength=3.0, region=None, outside=0.0):
    """Steer the prompt's words into a region: a new object's words, where a subject now is.

    Args:
        words: the words, as the prompt says them.
        strength: above 0; 3 a firm pull, 4 a stronger one.
        region: where (default the pass's region).
        outside: the strength outside the region (0: nowhere else).

    Returns:
        Steer, for a Pass's steer.
    """
    return Steer(words, strength, region, outside)


def push(words, strength=-2.0, region=None):
    """Steer the prompt's words out of a region: what leaves it.

    Args:
        words: the words, as the prompt says them.
        strength: below 0; -2 a firm push, -4 and -6 stronger ones.
        region: where (default the pass's region).

    Returns:
        Steer, for a Pass's steer.
    """
    return Steer(words, strength, region)


@dataclass(frozen=True)
class Refine:
    """At step `at`, the region cut to the object found again in the sharper prediction (its query, inside `region`),
    grown `dilate` cells, a `margin` band re-rendered round it. A mirror's last operation."""
    query: str
    region: object
    at: int = 3
    dilate: int = 1
    margin: int = 1

    def raw(self):
        return {"at": self.at, "dilate": self.dilate, "margin": self.margin, "query": self.query,
                "with": _spec(self.region)}


@dataclass(frozen=True)
class Lock:
    """From step `start` on, the region's coarse picture (a (2 blur + 1)^2 latent-cell mean) stays what it was then:
    only detail is drawn on. A replacement's hold on its painted colour."""
    start: int = 3
    blur: int = 2

    def raw(self):
        return {"from": self.start, "blur": self.blur}


STATE_OPS = (Fill, Shift, Flip, Renoise, Copy)


@dataclass(frozen=True)
class Pass:
    """One region re-rendered from one step: ops on the state entering it (Fill, Shift, Flip, Renoise, Copy), steer
    from it on (pull, push), a refine and a lock. region: a Region, a Box or [x0, y0, x1, y1]; when: its seconds (a Shot or
    [t0, t1]); entry: the step (1 redraws what is in the region, 2 moves what is already there, 3-4 keep the take's
    layout); feather: cells of the region's soft edge. changed() gives the same pass with fields changed (a steer
    Pass.of read may be None: add to it with (p.steer or ()) + (push(...),))."""
    region: object
    when: object
    ops: tuple = ()
    steer: tuple = ()
    entry: int = 1
    feather: int = 1
    refine: Refine = None
    lock: Lock = None

    def changed(self, **fields):
        return replace(self, **fields)

    def edit(self, name="pass"):
        """The harness's branch edit of this pass."""
        if not self.ops and not self.steer:
            raise EditError("a pass needs an operation (Fill, Shift, Flip, Renoise, Copy) or a steer (pull, push)")
        if not (isinstance(self.entry, int) and 0 <= self.entry <= 7):
            raise EditError(f"entry {self.entry!r}: the step it enters at, 0-7 (1 redraws the most)")
        wrong = [type(op).__name__ for op in self.ops if not isinstance(op, STATE_OPS)]
        if wrong:
            raise EditError(f"ops are Fill, Shift, Flip, Renoise or Copy, not {', '.join(wrong)} (a steer goes in "
                            "steer)")
        mask = _spec(self.region)
        edit = {"name": name, "start": self.entry, "time": span(self.when),
                "mask": {**mask, "feather": self.feather} if self.feather is not None else mask,
                "state_ops": [op.raw() for op in self.ops]}
        edit.update({"region_bias": [s.raw() for s in self.steer]} if self.steer is not None else {})
        edit.update({"refine": self.refine.raw()} if self.refine else {})
        edit.update({"lock": self.lock.raw()} if self.lock else {})
        return edit

    @classmethod
    def of(cls, edit):
        """The Pass of a branch edit (an action's, Edit.latent, or one a run recorded) that compiles back to the same
        edit; one with a part no operation here makes is refused, never read with that part dropped (tool() takes
        it as it is). Its steer is None when the edit has no region_bias (() when it has an empty one)."""
        missing = [k for k in ("start", "time", "mask") if k not in edit]
        if missing:
            raise EditError(f"the edit has no {', '.join(missing)}: a branch edit names its step, seconds and region")
        bias, r, lock = edit.get("region_bias"), edit.get("refine"), edit.get("lock")
        odd = sorted(set(edit) - {"name", "start", "time", "mask", "state_ops", "region_bias", "refine", "lock"})
        odd += [f"region_bias {b}" for b in bias or ()
                if not (isinstance(b, dict) and {"phrase", "inside"} <= set(b) <= {"phrase", "inside", "region",
                                                                                  "outside"})]
        if r is not None and not (isinstance(r, dict) and set(r) == {"at", "dilate", "margin", "query", "with"}):
            odd.append(f"refine {r}")
        if lock is not None and not (isinstance(lock, dict) and set(lock) == {"from", "blur"}):
            odd.append(f"lock {lock}")
        if odd:
            raise EditError(f"the edit has {', '.join(odd)}, which no operation here makes (tool() takes it)")
        mask = dict(edit["mask"])
        feather = mask.pop("feather", None)
        return cls(region=Region(mask), when=list(edit["time"]), ops=tuple(_op(o) for o in edit.get("state_ops", [])),
                   steer=tuple(Steer(b["phrase"], b["inside"], Region(b["region"]) if "region" in b else None,
                                     b.get("outside")) for b in bias) if bias is not None else None,
                   entry=edit["start"], feather=feather,
                   refine=Refine(r["query"], Region(r["with"]), r["at"], r["dilate"], r["margin"]) if r else None,
                   lock=Lock(lock["from"], lock["blur"]) if lock else None)


def _op(raw):
    """The operation of a raw state op."""
    kind, fields = raw.get("type"), {"remove": {"fill", "exclude"}, "mirror": {"fill"}, "move": {"fill", "dx"},
                                     "renoise": {"fill_rgb", "blur_mask"}, "duplicate": {"dx"}}
    extra = sorted(set(raw) - {"type", "mask"} - ({"seed"} if kind != "duplicate" else set()) - fields.get(kind, set()))
    if kind not in fields or extra:
        raise EditError(f"the state op {kind}{' with ' + ', '.join(extra) if extra else ''}: no operation here makes it "
                        "(tool() takes it)")
    if "mask" not in raw or (kind in ("move", "duplicate") and "dx" not in raw):
        raise EditError(f"the state op {kind} has no {'mask' if 'mask' not in raw else 'dx'}")
    region, seed, fill = Region(raw["mask"]), raw.get("seed", 0), raw.get("fill", "auto")    # the worker's defaults
    if kind == "duplicate":
        return Copy(region, raw["dx"])
    method = {worker: name for name, worker in FILLS.items()}.get(fill, fill)
    if kind == "remove":
        return Fill(region, method, seed, Region(raw["exclude"]) if "exclude" in raw else None)
    if kind == "mirror":
        return Flip(region, method, seed)
    if kind == "move":
        return Shift(region, raw["dx"], method, seed)
    paint = raw.get("fill_rgb")
    return Renoise(region, seed, tuple(paint) if paint else None,
                   Region(raw["blur_mask"]) if "blur_mask" in raw else None)
