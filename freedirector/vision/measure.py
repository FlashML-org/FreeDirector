# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Perception for QC and control: Grounding DINO boxes for text queries, SAM 3.1 masks inside
them (and its video tracker, which follows them through a take; FREEDIRECTOR_SEGMENTER=sam2.1 takes SAM 2.1's
masks and tracker instead), CIE Lab colour and CIEDE2000 differences on masks, and the camera's
push-in from how the boxes of static objects grow. Boxes are (x0, y0, x1, y1) in 0..1 of the frame."""
from collections import OrderedDict
import contextlib
from contextvars import ContextVar
import gc
import hashlib
from itertools import chain
import math
import os
import weakref

import numpy as np
import torch
from PIL import Image

from freedirector.runtime import paths
from freedirector.runtime.env import ENV

DINO = "IDEA-Research/grounding-dino-base"
SAM = "facebook/sam2.1-hiera-large"
_image_sessions = ContextVar("sam3_image_sessions", default=None)


@contextlib.contextmanager
def image_mask_batch():
    """Amortize SAM's process-wide garbage collection across isolated image prompts.

    Each session still closes immediately, releasing its state and GPU tensors.
    The predictor collects cyclic garbage every 16 images. Collect a partial
    batch on exit, including on exceptions. Full video sessions are unchanged.
    """
    if _image_sessions.get() is not None:
        yield
        return
    token = _image_sessions.set(0)
    try:
        yield
    finally:
        pending = _image_sessions.get()
        _image_sessions.reset(token)
        if pending:
            gc.collect()


def _nms(boxes, scores, iou=0.5):
    order, keep = np.argsort(-scores), []
    while len(order):
        i = order[0]
        keep.append(i)
        x0 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        y0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        x1 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        y1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        over = inter / np.maximum(area(boxes[i]) + area(boxes[order[1:]]) - inter, 1e-9)
        order = order[1:][over < iou]
    return np.array(keep, dtype=int)


class Sam3:
    """SAM 3.1 (github.com/facebookresearch/sam3) on the detector's boxes: its multiplex predictor
    (sam3.1_multiplex.pt, loaded from paths.SAM3 by load() or on first use) follows them through a take, and
    gives one frame's masks as a take of that one frame (SAM 3.1 has no image model of its own)."""

    MASK_BYTES = 64 << 20
    POINT_BYTES = 32 << 20
    POINT_TRACKS = 8

    def __init__(self, device):
        from freedirector.vision.tracker_features import TrackerFeatures
        self.device = device
        self.features = TrackerFeatures(max(0, ENV.TRACKER_CACHE_MIB.value) << 20)
        self._images = OrderedDict()
        self._bytes = 0
        self._point_tracks = OrderedDict()
        self._point_owner = None

    def load(self):
        """Build the multiplex predictor, once: it stays for every later call. Imported inside the scope: on a
        GPU the import itself switches TF32 on."""
        if not hasattr(self, "video"):
            with self._scope():
                from sam3.model_builder import build_sam3_multiplex_video_predictor
                self.video = build_sam3_multiplex_video_predictor(
                    checkpoint_path=os.path.join(paths.SAM3, "sam3.1_multiplex.pt"), use_fa3=False)

    @contextlib.contextmanager
    def _scope(self):
        """SAM 3 runs on the current device in bfloat16 autocast, and its modules switch TF32 and that
        autocast on for the whole process: kept to SAM 3's calls, so the detector's boxes don't change."""
        tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        try:
            with torch.cuda.device(self.device), torch.autocast("cuda", dtype=torch.bfloat16):
                yield
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32

    def masks(self, image, px):
        """Masks [n, H, W] (bool) for boxes [n, 4] in pixels, one box at a time."""
        w, h = image.size
        frame = np.asarray(image.convert("RGB"))[None]
        self.load()
        # Single-box image sessions have no cross-prompt state. Reuse the exact
        # response even when the caller changes the final pool, grid or guard.
        model = getattr(self.video, "model", None)
        reuse = (not getattr(model, "training", True) and not torch.is_autocast_enabled()
                 and (w*h + 7)//8 <= self.MASK_BYTES)
        if reuse:
            settings = (id(model), w, h, hashlib.sha256(frame.data).digest(),
                        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        results = []
        for x0, y0, x1, y1 in px:
            prompt = (x0 / w, y0 / h, x1 / w, y1 / h)
            if reuse:
                key = (settings, prompt)
                if key in self._images:
                    self._images.move_to_end(key)
                    results.append(np.unpackbits(self._images[key], count=w*h).reshape(h, w).view(bool))
                    continue
            mask = self.video_masks(frame, 0, [list(prompt)])[0]
            if reuse:
                packed = np.packbits(mask)
                while self._images and (self._bytes + packed.nbytes > self.MASK_BYTES or len(self._images) >= 2048):
                    self._bytes -= self._images.popitem(last=False)[1].nbytes
                self._images[key] = packed
                self._bytes += packed.nbytes
            results.append(mask)
        return np.stack(results)

    @contextlib.contextmanager
    def _session(self, frames):
        self.load()
        with self._scope():
            session = self.video.handle_request({
                "type": "start_session", "resource_path": [Image.fromarray(f) for f in frames],
                "offload_video_to_cpu": True})["session_id"]
            try:
                yield session
            finally:
                close = {"type": "close_session", "session_id": session}
                pending = _image_sessions.get()
                if pending is not None and len(frames) == 1:
                    pending = (pending + 1) % 16
                    _image_sessions.set(pending)
                    if pending:
                        close["run_gc_collect"] = False
                self.video.handle_request(close)

    @torch.no_grad()
    def text_masks(self, frames, query, *, all=False):
        """SAM 3.1 concept masks, tracking the same instance across frames.

        A box can describe the whole owner of a small part. Ask for the part directly.
        Score an instance by its accumulated confidence, keeping masks packed while
        more than one candidate is alive. Never pick a different winner per frame.
        """
        n, h, w = frames.shape[:3]
        out = np.zeros((n, h, w), bool)
        tracks, scores = {}, {}
        with self._session(frames) as session:
            self.video.handle_request(dict(type="add_prompt", session_id=session, frame_index=0, text=query))
            for row in self.video.handle_stream_request(dict(type="propagate_in_video", session_id=session,
                                                             start_frame_index=0, propagation_direction="forward")):
                i, result = row["frame_index"], row["outputs"]
                masks = result["out_binary_masks"]
                if all:
                    out[i] = masks.any(0)
                    continue
                for k, score, mask in zip(result["out_obj_ids"], result["out_probs"], masks):
                    tracks.setdefault(k, {})[i] = np.packbits(mask)
                    scores[k] = scores.get(k, 0.) + float(score)
        if scores:
            for i, bits in tracks[max(scores, key=scores.get)].items():
                out[i] = np.unpackbits(bits, count=h*w).reshape(h, w)
        return out

    def _point_key(self, frames, frame_idx, boxes, points):
        """verify.outlines follows the same source again for every candidate. Only
        reuse that single-box + click request, under the harness's serial, fixed
        eval predictor. Box-only region tracks have their own cache.
        """
        if (points is None or torch.is_grad_enabled() or torch.is_autocast_enabled()
                or torch.is_autocast_enabled("cpu") or type(frames) is not np.ndarray
                or frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[3] != 3
                or not frames.flags.c_contiguous or type(frame_idx) is not int or not 0 <= frame_idx < len(frames)
                or (frames.size // 3 + 7) // 8 > self.POINT_BYTES or self.POINT_TRACKS < 1
                or len(boxes) != 1 or len(points) != 1 or len(boxes[0]) != 4 or len(points[0]) != 2):
            return None
        prompt = tuple(map(float, (*boxes[0], *points[0])))
        if not all(0 <= v <= 1 for v in prompt):
            return None
        self.load()
        model = getattr(self.video, "model", None)
        if (not isinstance(model, torch.nn.Module) or getattr(model, "world_size", None) != 1
                or any(m.training for m in model.modules())):
            return None
        # Don't retain a replaced predictor or accept a reused object address.
        # A normal in-place weight update or device/dtype move also invalidates the set.
        try:
            owner = weakref.ref(self.video), weakref.ref(model)
            weights = tuple((weakref.ref(t), t._version, t.device, t.dtype)
                            for t in chain(model.parameters(), model.buffers()))
        except (RuntimeError, TypeError):  # unversioned inference tensors, non-weakref predictors
            return None
        previous = self._point_owner
        if (previous is None or previous[0]() is not self.video or previous[1]() is not model
                or len(previous[2]) != len(weights)
                or any(a[0]() is not b[0]() or a[1:] != b[1:] for a, b in zip(previous[2], weights))):
            self._point_tracks.clear()
            self._point_owner = (*owner, weights)
        cudnn = torch.backends.cudnn
        return (self.device, frames.shape, hashlib.sha256(frames.data).digest(), frame_idx, prompt,
                torch.get_default_dtype(), torch.is_inference_mode_enabled(), torch.get_float32_matmul_precision(),
                torch.backends.cuda.matmul.allow_tf32, cudnn.allow_tf32, cudnn.deterministic, cudnn.benchmark)

    def video_masks(self, frames, frame_idx, boxes, points=None):
        """The objects in `boxes` (0..1) at frame `frame_idx`, each with its point on it (points: (x, y) 0..1 per
        box) if given, followed forwards and backwards through `frames` [N, H, W, 3]; bool [N, H, W], the union of
        the objects."""
        try:
            key = self._point_key(frames, frame_idx, boxes, points)
            if key is not None and key in self._point_tracks:
                self._point_tracks.move_to_end(key)
                bits = np.unpackbits(self._point_tracks[key], count=frames.size // 3)
                return bits.reshape(frames.shape[:3]).view(bool)
            if key is not None:
                seen = np.zeros(len(frames), bool)
        except MemoryError:
            key = None
        out = np.zeros(frames.shape[:3], dtype=bool)
        with self._session(frames) as session, self.features.tracking(self.video, frames):
            # an object's box goes in as its two corners (point labels 2 and 3), its point as a click on it (1):
            # "bounding_boxes" would be a concept prompt to SAM 3's detector
            for k, b in enumerate(boxes, 1):
                on = [] if points is None else [[float(points[k - 1][0]), float(points[k - 1][1])]]
                self.video.handle_request({
                    "type": "add_prompt", "session_id": session, "frame_index": frame_idx, "obj_id": k,
                    "points": [[float(b[0]), float(b[1])], [float(b[2]), float(b[3])]] + on,
                    "point_labels": [2, 3] + [1] * len(on)})
            # after a forward pass from the last frame SAM 3.1 looks up the earlier frames instead of
            # tracking them, so from there it goes backwards first
            last = frame_idx == len(frames) - 1
            for direction in ("backward", "forward") if last else ("forward", "backward"):
                for r in self.video.handle_stream_request({
                        "type": "propagate_in_video", "session_id": session, "start_frame_index": frame_idx,
                        "propagation_direction": direction}):
                    i = r["frame_index"]
                    mask = r["outputs"]["out_binary_masks"].any(0)
                    out[i] = mask
                    if key is not None:
                        if mask.shape != out.shape[1:] or not 0 <= i < len(frames):
                            key = None
                        else:
                            seen[i] = True
        # Only publish after both directions and close_session succeed. Keep no
        # session, evidence or scores; agreement and motion are always recomputed.
        if key is not None and seen.all() and out[frame_idx].any():
            try:
                packed = np.packbits(out)
            except MemoryError:
                return out
            tracks = self._point_tracks
            while (len(tracks) >= self.POINT_TRACKS or
                   sum(a.nbytes for a in tracks.values()) + packed.nbytes > self.POINT_BYTES):
                tracks.popitem(last=False)
            tracks[key] = packed
        return out


class _FrameEncoder(torch.nn.Module):
    """Share only DINO's image encoder across independent captions on one input.

    Its output precedes text fusion. The caller gets a fresh list each time and
    the feature maps are released when this group leaves the current context.
    """
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self._frame = ContextVar("dino_frame", default=None)

    @contextlib.contextmanager
    def reuse(self, pixels, mask):
        token = self._frame.set([pixels, mask, None])
        try:
            yield
        finally:
            self._frame.reset(token)

    def forward(self, pixel_values, pixel_mask):
        frame = self._frame.get()
        if frame is None or frame[0] is not pixel_values or frame[1] is not pixel_mask:
            return self.encoder(pixel_values, pixel_mask)
        if frame[2] is None:
            frame[2] = self.encoder(pixel_values, pixel_mask)
        return list(frame[2])


class Perception:
    def __init__(self, device="cuda:0", segmenter=None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.device = device
        self.dp = AutoProcessor.from_pretrained(DINO)
        self.dm = AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(device).eval()
        backbone = getattr(getattr(self.dm, "model", None), "backbone", None)
        encoder = getattr(backbone, "conv_encoder", None)
        self._vision = None
        if type(encoder).__name__ == "GroundingDinoConvEncoder":
            self._vision = backbone.conv_encoder = _FrameEncoder(encoder).eval()
        self._detections = OrderedDict()
        self.sam3 = Sam3(device) if (segmenter or ENV.SEGMENTER.value) == "sam3" else None
        if self.sam3 is None:
            from transformers import Sam2Model, Sam2Processor
            self.sp = Sam2Processor.from_pretrained(SAM)
            self.sm = Sam2Model.from_pretrained(SAM).to(device).eval()

    @torch.no_grad()
    def boxes(self, image, query, threshold=0.35, text_threshold=0.25):
        """Boxes [n, 4] in 0..1 and scores [n] for one text query, after NMS."""
        return self.boxes_many(image, [query], threshold, text_threshold)[query]

    @torch.no_grad()
    def boxes_many(self, image, queries, threshold=0.35, text_threshold=0.25):
        """Independent detections keyed by query. Never combine the text or run NMS across queries."""
        # Film reviews revisit the same parent frames on every pass. The model instance owns
        # its results. Retain no pixels and only reuse an exact RGB match under the same settings.
        if image.mode != "RGB" or self.dm.training or torch.is_autocast_enabled():
            return {q: self._infer_boxes(image, q, threshold, text_threshold) for q in queries}
        settings = (threshold, text_threshold, image.size, hashlib.sha256(image.tobytes()).digest(),
                    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        cache = self._detections
        results = dict.fromkeys(queries)
        missing = []
        for q in results:
            key = (q, *settings)
            hit = cache.pop(key, None)
            if hit is None:
                missing.append(q)
            else:
                cache[key] = hit
                results[q] = hit[0].copy(), hit[1].copy()
        for q, (boxes, scores) in self._infer_many(image, missing, threshold, text_threshold):
            results[q] = boxes, scores
            cache[(q, *settings)] = boxes.copy(), scores.copy()
            if len(cache) > 8192:
                cache.popitem(last=False)
        return results

    def _infer_many(self, image, queries, threshold, text_threshold):
        if len(queries) < 2 or self._vision is None:
            for q in queries:
                yield q, self._infer_boxes(image, q, threshold, text_threshold)
            return
        pixels = self.dp(images=image, return_tensors="pt").to(self.device)
        with self._vision.reuse(pixels["pixel_values"], pixels["pixel_mask"]):
            for q in queries:
                text = self.dp(text=q.lower().rstrip(".") + ".", return_tensors="pt").to(self.device)
                yield q, self._predict({**pixels, **text}, image.size, threshold, text_threshold)

    def _infer_boxes(self, image, query, threshold, text_threshold):
        inputs = self.dp(images=image, text=query.lower().rstrip(".") + ".", return_tensors="pt").to(self.device)
        return self._predict(inputs, image.size, threshold, text_threshold)

    def _predict(self, inputs, size, threshold, text_threshold):
        out = self.dm(**inputs)
        res = self.dp.post_process_grounded_object_detection(
            out, inputs["input_ids"], threshold=threshold, text_threshold=text_threshold,
            target_sizes=[size[::-1]])[0]
        b, s = res["boxes"].float().cpu().numpy(), res["scores"].float().cpu().numpy()
        if len(b) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        keep = _nms(b, s)
        w, h = size
        return np.clip(b[keep] / np.array([w, h, w, h]), 0, 1), s[keep]

    @torch.no_grad()
    def masks(self, image, boxes):
        """SAM 2.1 (or SAM 3.1) masks [n, H, W] (bool) for boxes in 0..1."""
        w, h = image.size
        if len(boxes) == 0:
            return np.zeros((0, h, w), dtype=bool)
        px = [[float(b[0] * w), float(b[1] * h), float(b[2] * w), float(b[3] * h)] for b in boxes]
        if self.sam3:
            return self.sam3.masks(image, px)
        inputs = self.sp(images=image, input_boxes=[px], return_tensors="pt").to(self.device)
        out = self.sm(**inputs, multimask_output=False)
        m = self.sp.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
        return (m[:, 0] > 0.5).numpy()

    @torch.no_grad()
    def video_masks(self, frames, frame_idx, boxes, points=None):
        """SAM 2.1's (or SAM 3.1's) video tracker: the objects in `boxes` (0..1) at frame `frame_idx`, each
        with its point on it (points: (x, y) 0..1 per box) if given, followed forwards and backwards through
        `frames` [N, H, W, 3]; bool [N, H, W], the union of the objects."""
        n, h, w = frames.shape[:3]
        out = np.zeros((n, h, w), dtype=bool)
        if len(boxes) == 0:
            return out
        if self.sam3:
            return self.sam3.video_masks(frames, frame_idx, boxes, points)
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        if not hasattr(self, "vm"):
            self.vp = Sam2VideoProcessor.from_pretrained(SAM)
            self.vm = Sam2VideoModel.from_pretrained(SAM).to(self.device).eval()
        session = self.vp.init_video_session(video=list(frames), inference_device=self.device,
                                             video_storage_device="cpu")
        px = [[[float(b[0] * w), float(b[1] * h), float(b[2] * w), float(b[3] * h)] for b in boxes]]
        on = {} if points is None else {"input_points": [[[[float(x * w), float(y * h)]] for x, y in points]],
                                        "input_labels": [[[1] for _ in points]]}
        self.vp.add_inputs_to_inference_session(inference_session=session, frame_idx=frame_idx,
                                                obj_ids=list(range(1, len(boxes) + 1)), input_boxes=px, **on)
        self.vm(inference_session=session, frame_idx=frame_idx)
        for reverse in (False, True):
            for o in self.vm.propagate_in_video_iterator(session, start_frame_idx=frame_idx, reverse=reverse):
                m = self.vp.post_process_masks([o.pred_masks], original_sizes=[[h, w]], binarize=True)[0]
                out[o.frame_idx] = m.reshape(len(boxes), -1, h, w)[:, 0].any(0).cpu().numpy()
        return out


def srgb_to_lab(rgb):
    """uint8 [..., 3] sRGB -> CIE Lab (D65) float [..., 3]."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def delta_e2000(lab1, lab2):
    """CIEDE2000 colour difference of two Lab triples."""
    (l1, a1, b1), (l2, a2, b2) = lab1, lab2
    cm = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = 0.5 * (1 - math.sqrt(cm ** 7 / (cm ** 7 + 25 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p, h2p = math.degrees(math.atan2(b1, a1p)) % 360, math.degrees(math.atan2(b2, a2p)) % 360
    dlp, dcp = l2 - l1, c2p - c1p
    dhp = 0.0 if c1p * c2p == 0 else (h2p - h1p + 180) % 360 - 180
    dhp_big = 2 * math.sqrt(c1p * c2p) * math.sin(math.radians(dhp / 2))
    lpm, cpm = (l1 + l2) / 2, (c1p + c2p) / 2
    if c1p * c2p == 0:
        hpm = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hpm = (h1p + h2p) / 2
    else:
        hpm = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    t = (1 - 0.17 * math.cos(math.radians(hpm - 30)) + 0.24 * math.cos(math.radians(2 * hpm))
         + 0.32 * math.cos(math.radians(3 * hpm + 6)) - 0.20 * math.cos(math.radians(4 * hpm - 63)))
    dtheta = 30 * math.exp(-((hpm - 275) / 25) ** 2)
    rc = 2 * math.sqrt(cpm ** 7 / (cpm ** 7 + 25 ** 7))
    sl = 1 + 0.015 * (lpm - 50) ** 2 / math.sqrt(20 + (lpm - 50) ** 2)
    sc, sh = 1 + 0.045 * cpm, 1 + 0.015 * cpm * t
    rt = -math.sin(math.radians(2 * dtheta)) * rc
    return math.sqrt((dlp / sl) ** 2 + (dcp / sc) ** 2 + (dhp_big / sh) ** 2 + rt * (dcp / sc) * (dhp_big / sh))


def mask_lab(rgb, mask, min_chroma=0.0):
    """Median Lab of the masked pixels (optionally only those with chroma >= min_chroma) and the share kept."""
    lab = srgb_to_lab(rgb[mask])
    if len(lab) == 0:
        return None, 0.0
    keep = np.hypot(lab[:, 1], lab[:, 2]) >= min_chroma
    if not keep.any():
        return None, 0.0
    return np.median(lab[keep], 0), float(keep.mean())


def global_zoom(frames, step=12, grid=np.arange(0.96, 1.0601, 0.0025)):
    """Camera zoom over a clip by registration: for frames `step` apart, the magnification s that
    best maps the earlier grey frame onto the later one (normalised cross-correlation on the
    central 70%), multiplied along the clip. Object boxes are a poor proxy: edges crop them."""
    import torch.nn.functional as F
    gray = [torch.from_numpy(f[::4, ::4].astype(np.float32).mean(2)) for f in frames[::step]]
    total = 1.0
    for a, b in zip(gray, gray[1:]):
        h, w = a.shape
        crop = lambda x: x[int(0.15 * h):int(0.85 * h), int(0.15 * w):int(0.85 * w)]
        tb = crop(b).flatten()
        tb = (tb - tb.mean()) / tb.std().clamp_min(1e-6)
        best, best_s = -2.0, 1.0
        for s in grid:
            theta = torch.tensor([[[1 / s, 0, 0], [0, 1 / s, 0]]], dtype=torch.float32)
            g = F.affine_grid(theta, (1, 1, h, w), align_corners=False)
            za = crop(F.grid_sample(a[None, None], g, align_corners=False)[0, 0]).flatten()
            za = (za - za.mean()) / za.std().clamp_min(1e-6)
            ncc = float((za * tb).mean())
            if ncc > best:
                best, best_s = ncc, float(s)
        total *= best_s
    return total - 1


def push_in(series):
    """Camera push-in from static objects: series {name: [(t, box) ...]} -> median over objects of
    (box height at the end / at the start) - 1, using the first and last two detections."""
    ratios = []
    for track in series.values():
        if len(track) < 4:
            continue
        hs = [b[3] - b[1] for _, b in sorted(track)]
        start, end = np.median(hs[:2]), np.median(hs[-2:])
        if start > 0:
            ratios.append(end / start - 1)
    return float(np.median(ratios)) if ratios else None
