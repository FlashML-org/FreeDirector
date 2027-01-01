# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Shot-local removal operations and reuse of measured inputs.

Draft entries hold only small reports and digests. A new process always computes
the draft. A changed frame, track, control or output invalidates reuse. Optionally
retain the latest dense flow pair separately under a host memory budget.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
from typing import TYPE_CHECKING

from freedirector.harness.timing import stage

if TYPE_CHECKING:
    import numpy as np


_recent = OrderedDict()
_last_flow = None
_carried = OrderedDict()
_CARRIED_BYTES = 32 << 20
_lock = threading.Lock()


@stage("removal_inputs")
def key(options, arrays):
    """Hash decoded pixels and resolved masks in order, including shapes and absent fields."""
    import numpy as np
    h = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for a in arrays:
        if a is None:
            h.update(b"none")
        else:
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.digest()


def host_flows(frames, model, budget, device=None):
    """Reuse pixel-identical inputs without writing or quantizing the flow."""
    from freedirector import layers
    global _last_flow
    stamp = key(model, [frames])
    with _lock:
        if _last_flow is not None:
            if _last_flow[0] == stamp and _last_flow[1] <= budget:
                with stage("reuse_flow"):
                    return _last_flow[2]
            _last_flow = None
    with stage("estimate_flow"):
        pair = layers.flows(frames, model) if device is None else layers.flows(frames, model, device=device)
    size = sum(x.nbytes for x in pair)
    if size <= budget:
        for x in pair:
            x.setflags(write=False)
        with _lock:
            _last_flow = stamp, size, pair
    return pair


def carried(frames, subject, camera, reach):
    """Reuse motion evidence across different fills and foregrounds. Callers refine the result in place."""
    import numpy as np
    from freedirector import layers

    stamp = key(reach, [frames, subject, camera])
    with _lock:
        bits = _carried.get(stamp)
        if bits is not None:
            _carried.move_to_end(stamp)
    if bits is not None:
        with stage("reuse_carried"):
            return np.unpackbits(bits, count=subject.size).reshape(subject.shape).view(bool)
    with stage("carried_motion"):
        found = layers.moving_with(frames, subject, camera, reach)
    if (found.size + 7) // 8 <= _CARRIED_BYTES:
        bits = np.packbits(found)
        with _lock:
            _carried[stamp] = bits
            _carried.move_to_end(stamp)
            while len(_carried) > 32 or sum(b.nbytes for b in _carried.values()) > _CARRIED_BYTES:
                _carried.popitem(last=False)
    return found


def _files(result):
    paths = [result["draft"], result["masks"], result["region"]["latent_file"]]
    if "unknown_region" in result:
        paths.extend((result["unknown_masks"], result["unknown_region"]["latent_file"]))
    plates, patches = result.get("plate"), result.get("patch")
    for plate in plates if isinstance(plates, list) else [plates]:
        if plate:
            paths.append(plate)
    for patch in patches if isinstance(patches, list) else [patches]:
        if patch:
            paths.extend((patch["video"], patch["state"], patch["mask"]["latent_file"]))
    digests = []
    try:
        for path in map(Path, paths):
            if not path.is_absolute() or path.is_symlink() or not path.is_file():
                return None
            with path.open("rb") as f:
                digests.append(hashlib.file_digest(f, "sha256").digest())
    except OSError:
        return None
    return digests


def lookup(stamp, donor_mask=None):
    """Resolve the wider donor exclusion only when the saved camera used it."""
    with _lock:
        entry = _recent.get(stamp)
    if entry:
        result, digests, excluded = entry
        with stage("check_draft"):
            valid = _files(result) == digests
            if valid and excluded is not None:
                valid = donor_mask is not None and key(None, [donor_mask()]) == excluded
        if valid:
            with stage("reuse_draft"):
                return deepcopy(result)


def remember(stamp, result, donor_mask=None):
    digests = _files(result)
    if digests:
        excluded = key(None, [donor_mask]) if donor_mask is not None else None
        with _lock:
            _recent[stamp] = deepcopy(result), digests, excluded
            _recent.move_to_end(stamp)
            if len(_recent) > 16:
                _recent.popitem(last=False)


@dataclass
class Selection:
    """One set of measured masks on the full source grid, including any extra context."""
    subject: np.ndarray
    cutout: np.ndarray       # Silhouette before growing the cleanup margins.
    front: np.ndarray
    observed: np.ndarray | None
    kept: np.ndarray | None
    cast: np.ndarray
    spurs: np.ndarray | None
    movers: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]  # Body with ground, visible track, gaps.
    shadow: str
    picked: dict | None
    warnings: list[str]

    def fingerprint(self, settings, frames, bars):
        arrays = [frames, bars, self.subject, self.front, self.observed, self.kept, self.cast, self.spurs]
        if self.cutout is not self.subject:
            arrays.append(self.cutout)
        for mover in self.movers:
            arrays.extend(mover)
        return key([settings, self.picked, self.shadow, self.warnings], arrays)

    def fit_movers(self, frames, span, bars):
        """Exclude other moving objects and the protected foreground from camera and plate fitting."""
        from freedirector import layers

        core = self.subject[span]
        if self.spurs is not None:
            core = core & ~self.spurs[span]
        covered = layers.grow(core, 14) | bars | self.front[span]
        if self.kept is not None:
            covered |= self.kept[span]
        fitted = []
        for body, visible, gaps in self.movers:
            layer = body[span]
            if not layer.any():
                continue
            with stage("mover_motion"):
                path = layers.motion(frames, layer, core)
            if gaps is not None and gaps[span].any():
                # At gaps, carry only the object. Displaced ground can cross surfaces.
                path = layers.anchor_mover(path, visible[span], core)
                layer = layers.grow(visible[span], 1)
            with stage("mover_fit"):
                fitted.append(layers.mover(frames, layer, core, path))
            covered |= layers.grow(layer, 8)
        return fitted, covered

    def lift_shadow(self, frames, span, subject, fitted, covered, cam, mode):
        """Estimate light from the unshadowed ground before building the final plate."""
        import numpy as np
        from freedirector import layers

        cast = self.cast[span]
        if self.shadow == "fill" or (self.shadow == "auto" and mode == "flow"):
            return frames, np.zeros_like(cast)
        along = mode in ("track", "keys")
        ground = (None, None) if mode == "flow" else layers.plate(
            frames, covered | layers.grow(cast, 6), cam, share=0.05 if along else 0.0)
        solid = layers.grow(subject, 3)
        for mover in fitted:
            solid |= mover["loose"]
        if along:
            solid |= self.front[span]
            for body, _, _ in self.movers:
                solid |= body[span]
        beside = cast if self.shadow == "lift" else layers.soft_plate(cast, frames, *ground, cam, avoid=solid)
        frames, up = layers.lift(frames, beside, *ground, cam, avoid=solid)
        return frames, up & cast


class Draft:
    """Store delivery pixels and count carried and lifted pixels per frame."""

    def __init__(self, frames):
        import numpy as np

        self.video = frames.copy()
        self.hole = np.zeros(frames.shape[:3], bool)
        self.unknown = np.zeros_like(self.hole)
        self.carried = np.zeros(len(frames), np.int64)
        self.lifted = np.zeros(len(frames), np.int64)
        self.used_reach = False

    def share(self, counts):
        return round(float(counts.sum() / self.hole.size), 4)
