# Repose a subject in a generated shot

Use `rotate_subject` on an original VDN-H3 `generate` job with its saved states. The camera stays fixed. Start with a small turn and an isolated, clearly visible object. Depth estimates describe visible surfaces. A large turn can expose hidden surfaces, distort thin parts or change markings.

## Supply depth

Projection runs on the CPU using OpenCV, included in the standard installation.

Pass `depth` as the path to a NumPy `.npy` array of **relative inverse depth**. Larger values are closer. Use one map per video frame `[N,h,w]` for motion. Maps at H3 latent times `[T,h,w]` are interpolated between samples. Use a single `[h,w]` map only for static geometry. Align each map to the whole frame, including any padding. Values must be finite and nonnegative, with positive support.

Alternatively, install `onnxruntime` in the harness environment and set `FREEDIRECTOR_DEPTH_ONNX` to a local Depth Anything V2 ONNX model accepting normalized RGB at `[1,3,294,504]`. The harness samples depth on the H3 time grid when `depth` is omitted. It downloads no weights. Use precomputed arrays for other estimators or to reuse depth across previews.

## Turn one subject

Use a track that isolates the object in every frame. A subject pointing screen right can turn toward the camera with positive yaw. Try negative yaw for one pointing left. Positive pitch tips the front downward.

```python
from freedirector.harness import call

subject = {
    "source": "studio_take", "depth": "studio.npy", "yaw": 8,
    "mask": {"detector": {"query": "camera", "track": True}},
}
preview = call("rotate_subject", subject)
print(preview["sheet"], preview["coverage"])
```

To reuse a checked mask, pass `mask={"file": path}` with a `make_mask` tracked-pixel `.npz` or a boolean or uint8 `.npy` array of shape `[N,H,W]`. A static `mask={"box": [left,top,right,bottom]}` rotates **everything** in the normalized rectangle. Avoid it for moving objects or irregular silhouettes.

Check the projected outline, contact points and identifying marks. If the visible evidence supports the turn, request a latent branch explicitly.

```python
result = call("rotate_subject", {**subject, "mode": "branch"})
print(result["job"])
```

Branch mode starts at step 4 of 8 and costs 4 NFE on a fresh render. The worker encodes the projected frames and moves the stored residuals with the visible surfaces. Confidence controls how strongly the model follows those surfaces. For a subject turn, the worker restores the source trajectory outside the editable latent region at each step. Decoding can still affect neighboring pixels. The source prompt and audio are reused by default. An optional full target `prompt` can update the direction while keeping the original action. A newly revealed side may look plausible and still be wrong.

## Agent calls

Look up `edit_recipe(query="repose")` and select `object_pose`. The default dry run checks the arguments. Set `dry_run=false` to inspect the projection at 0 NFE.

```json
{"recipe":"object_pose","args":{"source":"studio_take","mask":{"file":"track.npz"},"depth":"studio.npy","yaw":8},"dry_run":false}
```

Inspect the silhouette, the contact surface and small details. Amber marks gaps farther than two pixels from a known surface. If the turn looks plausible, pass the returned `run_call` to `tool_call` and review the rendered video in motion. A saved track and depth map avoid repeating estimation. If the turn exposes an unknown side or breaks the outline, reduce the angle or retain the original. A separate local retouch may be needed on newly visible surfaces.
