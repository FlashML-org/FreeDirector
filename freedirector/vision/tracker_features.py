"""Optional reuse of SAM 3.1 image features between independent point or box tracks.

The multiplex tracker computes a visual pyramid before it applies clicks, propagation
memory or prior masks. Keep only that pyramid, on the host, for exact clips. Each
call still starts a new predictor session and tracks every requested instance.
"""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import threading

import numpy as np
import torch


_BRANCHES = ("interactive", "sam2_backbone_out")


class TrackerFeatures:
    def __init__(self, budget):
        self.budget = budget
        self.lock = threading.Lock()
        self.clear()

    def clear(self):
        self.key = None
        self.previous = OrderedDict()
        self.used = self.active_bytes = 0
        self.rows = {}
        self.positions = {}

    def _select(self, key):
        """Switch shots without interleaving their positional encodings or tracking state."""
        if self.key == key:
            return
        if self.rows:
            self.previous[self.key] = self.rows, self.positions, self.active_bytes
        self.key = key
        self.rows, self.positions, self.active_bytes = self.previous.pop(key, ({}, {}, 0))

    def _reserve(self, size):
        if self.active_bytes + size > self.budget:
            return False
        while self.used + size > self.budget:
            self.used -= self.previous.popitem(last=False)[1][2]
        return True

    @contextmanager
    def tracking(self, predictor, frames):
        model = getattr(predictor, "model", None)
        # Private adapter for the SAM 3.1 multiplex point interface. Leave other predictors alone.
        if (not self.budget or
                type(model).__name__ != "Sam3MultiplexTrackingWithInteractivity" or
                getattr(model, "world_size", None) != 1 or getattr(model, "training", True) or
                not callable(getattr(model, "_prepare_backbone_feats", None))):
            yield
            return
        with self.lock:
            key = (id(model), frames.shape, frames.dtype, hashlib.sha256(np.ascontiguousarray(frames).data).digest(),
                   torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                   torch.is_autocast_enabled(), torch.get_autocast_dtype("cuda"))
            self._select(key)
            original = model._prepare_backbone_feats
            local = "_prepare_backbone_feats" in vars(model)
            live_positions = {}
            enabled = True

            def prepare(inference_state, frame_idx, reverse):
                nonlocal enabled
                state = inference_state
                if (not enabled or state.get("num_frames") != len(frames) or
                        "per_frame_geometric_prompt" not in state or
                        state["per_frame_geometric_prompt"][frame_idx] is not None):
                    return original(state, frame_idx, reverse)
                batch = state["input_batch"]
                tag = frame_idx, tuple(batch.find_text_batch)
                cache = state["feature_cache"]
                if tag in self.rows:
                    try:
                        features = self._restore(tag, live_positions)
                    except (MemoryError, torch.cuda.OutOfMemoryError):
                        enabled = False
                        live_positions.clear()
                        self.clear()
                    else:
                        cache[frame_idx] = batch.img_batch.tensors[frame_idx], features
                        cache.pop(frame_idx + 1 if reverse else frame_idx - 1, None)
                        return
                original(state, frame_idx, reverse)
                try:
                    enabled = enabled and self._store(tag, cache[frame_idx][1], live_positions, len(frames))
                except (MemoryError, torch.cuda.OutOfMemoryError):
                    self.clear()
                    enabled = False
                if not enabled:
                    self.used -= self.active_bytes
                    self.active_bytes = 0
                    self.rows, self.positions = {}, {}
                    live_positions.clear()

            model._prepare_backbone_feats = prepare
            try:
                yield
            finally:
                if local:
                    model._prepare_backbone_feats = original
                else:
                    del model._prepare_backbone_feats

    def _store(self, tag, features, live, frame_count):
        """Skip unfamiliar layouts or varying positions instead of guessing their dependencies."""
        if set(features) != set(_BRANCHES):
            return False
        parts = {}
        row_bytes = position_bytes = 0
        for name, branch in features.items():
            if (set(branch) != {"vision_features", "vision_mask", "vision_pos_enc", "backbone_fpn"} or
                    branch["vision_mask"] is not None):
                return False
            levels, positions = branch["backbone_fpn"], branch["vision_pos_enc"]
            if (not levels or len(positions) != len(levels) or
                    any(getattr(v, "mask", False) is not None for v in levels) or
                    branch["vision_features"] is not levels[-1].tensors or
                    not all(torch.is_tensor(x) for x in positions)):
                return False
            maps = [v.tensors for v in levels]
            row_bytes += sum(x.nbytes for x in maps)
            if name not in self.positions:
                position_bytes += sum(x.nbytes for x in positions)
            parts[name] = (maps, type(levels[0]), positions)

        # Every frame of a fixed-resolution clip uses the same pyramid shape.
        # Decline an oversized clip before transferring any of its tensors.
        remaining = frame_count if not self.rows else 1
        if not self._reserve(position_bytes + remaining * row_bytes):
            return False
        row = {}
        for name, (maps, nested, positions) in parts.items():
            device = maps[0].device
            if name not in self.positions:
                self.positions[name] = [x.detach().to("cpu", copy=True) for x in positions]
                live[name] = [x.detach().clone() for x in positions]
            elif name not in live:
                live[name] = [x.to(device, copy=True) for x in self.positions[name]]
            if (len(positions) != len(live[name]) or
                    any(not torch.equal(a, b) for a, b in zip(positions, live[name]))):
                return False
            row[name] = (device, nested, [x.detach().to("cpu", copy=True) for x in maps])
        self.used += position_bytes + row_bytes
        self.active_bytes += position_bytes + row_bytes
        self.rows[tag] = row
        return True

    def _restore(self, tag, live):
        features = {}
        for name, (device, nested, maps) in self.rows[tag].items():
            if name not in live:
                live[name] = [x.to(device, copy=True) for x in self.positions[name]]
            levels = [nested(x.to(device, copy=True), None) for x in maps]
            features[name] = dict(vision_features=levels[-1].tensors, vision_mask=None, backbone_fpn=levels,
                                  vision_pos_enc=[x.clone() for x in live[name]])
        return features
