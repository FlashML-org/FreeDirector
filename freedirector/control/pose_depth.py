"""Relative inverse depth for a single shot. The checkpoint is local and opt-in."""

import os
from pathlib import Path

import cv2
import numpy as np


def estimate(frames, indices):
    model = os.environ.get("FREEDIRECTOR_DEPTH_ONNX")
    if not model or not Path(model).is_file():
        raise ValueError(
            "Pass a relative inverse-depth .npy or set FREEDIRECTOR_DEPTH_ONNX to a local Depth Anything V2 ONNX model."
        )
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError("Install onnxruntime for ONNX depth inference or pass a .npy depth map.") from exc

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(6, os.cpu_count() or 1)
    try:
        session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
        (inp,) = session.get_inputs()
        maps = []
        for index in indices:
            rgb = cv2.resize(frames[index], (504, 294), interpolation=cv2.INTER_CUBIC)
            image = (rgb / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            batch = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
            result = session.run(None, {inp.name: batch})[0]
            maps.append(np.squeeze(result))
        return np.stack(maps)
    except Exception as exc:  # ONNX Runtime has different backend-specific exception types.
        raise ValueError(f"Expected a Depth Anything V2 RGB model accepting [1,3,294,504]: {exc}") from exc


def depths(frames, depth, anchors):
    """Interpolate one shot's normalized inverse depth on the RGB frame clock."""
    n, h, w, _ = frames.shape
    if isinstance(depth, (str, os.PathLike)):
        if Path(depth).suffix != ".npy":
            raise ValueError("depth must be a .npy file of relative inverse depth, nearer values larger")
        depth = np.load(depth, mmap_mode="r", allow_pickle=False)
    a = np.asarray(depth)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or len(a) not in (1, n, len(anchors)) or min(a.shape[1:]) < 2 or a.dtype.kind not in "fui":
        raise ValueError(f"Expected relative inverse depth [h,w], [{len(anchors)},h,w] or [{n},h,w]")
    stamps = anchors if len(a) == len(anchors) else range(len(a))
    last = None
    last_index = 0
    for i, (sample, index) in enumerate(zip(a, stamps)):
        d = sample.astype(np.float32)
        if not np.isfinite(d).all() or d.min() < 0 or d.max() <= 0:
            raise ValueError(f"Depth sample {i} must be nonnegative, finite and have positive support")
        near = np.percentile(d, 99)
        if near <= 0:
            raise ValueError(f"Too few valid depth values at sample {i}")
        # Keep the near plane at about one unit. This is a relative, uncalibrated scene.
        d = np.clip(d / np.float32(near), 0, 1.15)
        d = cv2.bilateralFilter(cv2.resize(d, (w, h)), 9, 0.035, 4)
        if last is not None:
            for j in range(last_index + 1, index):
                t = (j - last_index) / (index - last_index)
                yield cv2.addWeighted(last, 1 - t, d, t, 0.0)
        yield d
        last, last_index = d, index
    for _ in range(last_index + 1, n):
        yield last
