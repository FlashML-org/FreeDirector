# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Conservative working-tail hold on layer_remove drafts: synthetic CPU validation."""
from collections import OrderedDict
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from freedirector.codecs import clip
from freedirector import layers
from freedirector.codecs import viz
from freedirector.harness import ToolError, call, client
from freedirector.harness.composition import layertools, removal
from freedirector.harness import tools

CV2 = importlib.util.find_spec("cv2") is not None
H, W = 64, 128
N_SHORT, TAIL_SHORT = 22, 3          # 17*1 + 5; vis=19, frame 18 shares latent group 6 with [19, 20, 21]
N_LONG, TAIL_LONG = 39, 4            # 17*2 + 5; vis=35


class ColorStandIn:
    """Deterministic perception stand-in reading target masks from synthetic RGB channels."""

    LEVELS = {
        "person": (180, 220),
        "dog": (230, 256),
        "post": (40, 75),
    }

    def __init__(self):
        self.query = None
        self.calls = 0

    def _mask(self, image, query):
        arr = np.asarray(image)
        if query == "guard":
            return arr[..., 1] >= 210
        lo, hi = self.LEVELS.get(query, (0, 0))
        red = arr[..., 0]
        return (red >= lo) & (red < hi)

    def boxes(self, image, query, threshold=0.35):
        self.query = query
        self.calls += 1
        arr = np.asarray(image)
        h, w = arr.shape[:2]
        m = self._mask(arr, query)
        if not m.any():
            return np.zeros((0, 4)), np.zeros(0)
        ys, xs = np.nonzero(m)
        return np.array([[xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]]), np.ones(1)

    def masks(self, image, boxes):
        return np.stack([self._mask(image, self.query)] * len(boxes))

    def video_masks(self, frames, start, boxes):
        return np.stack([self._mask(f, self.query) for f in frames])


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def _bg_frames(n, h=H, w=W, base=100):
    """Smooth spatial gradient background so fills and cuts are distinct and deterministic."""
    grad_x = np.linspace(0, 24, w, dtype=np.uint8)
    grad_y = np.linspace(0, 16, h, dtype=np.uint8)[:, None]
    frame = np.empty((h, w, 3), dtype=np.uint8)
    frame[..., 0] = base + grad_x // 2
    frame[..., 1] = (base - 10) + grad_y
    frame[..., 2] = (base + 5) + grad_x // 3
    return np.repeat(frame[None], n, axis=0)


def _moving_person_clip(vis, h=H, w=W, *, present_from=0, present_until=None, x_start=18, x_step=3):
    """Synthetic visible clip with a bright person moving horizontally so the background plate is fully seen."""
    frames = _bg_frames(vis, h=h, w=w)
    stop = vis if present_until is None else present_until
    for i in range(present_from, stop):
        x0 = min(w - 16, x_start + i * x_step)
        frames[i, 20:44, x0:x0 + 10] = (200, 90, 90)
    return frames


def _static_person_clip(vis, h=H, w=W):
    """Synthetic visible clip where the person never moves, producing an unseen hole (unknown_region)."""
    frames = _bg_frames(vis, h=h, w=w)
    frames[:, 20:44, 52:68] = (200, 90, 90)
    return frames


def _hold_frames(visible, total):
    tail = total - len(visible)
    if tail <= 0:
        return visible[:total].copy()
    return np.concatenate([visible, np.repeat(visible[-1:], tail, axis=0)], axis=0)


@unittest.skipUnless(CV2, "layer_remove requires OpenCV")
class RemovalWorkingTailTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.per = ColorStandIn()
        patches = [
            mock.patch.object(client, name, os.path.join(self.root, name.lower()))
            for name in ("JOBS", "QUEUE", "OUT")
        ] + [
            mock.patch.object(tools, "_perception", lambda: self.per),
            mock.patch.object(removal, "_recent", OrderedDict()),
            mock.patch.object(removal, "_last_flow", None),
            mock.patch.object(removal, "_carried", OrderedDict()),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _write_clip(self, name, frames, *, crf=0):
        path = os.path.join(self.root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        viz.write_video(path, frames, crf=crf)
        return path

    def _make_direct_import(self, job_id, visible_frames, total_frames, *, pad=False,
                            canvas_wh=None, start_s=0.0, span_s=None, extra_record=None,
                            extra_job=None, drop_tail_key=False, crf=0, src_path=None):
        if src_path is None:
            src_path = self._write_clip(f"src_{job_id}.mp4", visible_frames, crf=crf)
        w, h = canvas_wh or (visible_frames.shape[2], visible_frames.shape[1])
        record = {
            "job": {"id": job_id, "kind": "import", "path": src_path, "start_s": start_s, **(extra_job or {})},
            "canvas": [w, h, total_frames],
        }
        if span_s is not None:
            record["job"]["span_s"] = span_s
        if pad:
            record["job"]["pad"] = True
        loaded = clip.load(src_path, start_s, total_frames, span_s, w, h,
                           canvas=True, pad=pad, record=record).numpy()
        if extra_record:
            record.update(extra_record)
        if drop_tail_key:
            record.pop("tail_frames", None)
        jdir = client.job_dir(job_id)
        os.makedirs(jdir, exist_ok=True)
        viz.write_video(client.video(job_id), loaded, crf=0)
        rec_path = os.path.join(jdir, "record.json")
        with open(rec_path, "w") as fh:
            json.dump(record, fh)
        return src_path, rec_path, loaded

    def _make_unheld_control(self, ctrl_id, src_path, visible_frames, total_frames, *,
                             pad=False, canvas_wh=None, start_s=0.0, span_s=None, parent_id="root"):
        """Create an ineligible derived import over the EXACT same src_path so _frames decodes bit-identical pixels."""
        return self._make_direct_import(
            ctrl_id, visible_frames, total_frames, pad=pad, canvas_wh=canvas_wh,
            start_s=start_s, span_s=span_s, extra_job={"noise_from": parent_id}, src_path=src_path,
        )

    def _make_job(self, job_id, frames, *, kind="generate", job_fields=None, record_fields=None):
        jdir = client.job_dir(job_id)
        os.makedirs(jdir, exist_ok=True)
        viz.write_video(client.video(job_id), frames, crf=0)
        decoded = viz.read_video(client.video(job_id))
        h, w = decoded.shape[1:3]
        record = {
            "job": {"id": job_id, "kind": kind, **(job_fields or {})},
            "canvas": [w, h, len(decoded)],
            **(record_fields or {}),
        }
        rec_path = os.path.join(jdir, "record.json")
        with open(rec_path, "w") as fh:
            json.dump(record, fh)
        return rec_path, decoded

    def _run_remove_capturing_precodec(self, args):
        """Run real layer_remove (including real H.264 encode) while capturing exact pre-codec draft pixels."""
        real_write = viz.write_video
        captured = {}

        def spy_write(path, frames, *a, **kw):
            captured[path] = np.asarray(frames).copy()
            return real_write(path, frames, *a, **kw)

        with mock.patch.object(viz, "write_video", side_effect=spy_write):
            res = call("layer_remove", args)
        self.assertIn(res["draft"], captured)
        return res, captured[res["draft"]]

    def _assert_same_support_and_receipts(self, a, b, *, same_source=False):
        scalar_keys = (
            "frames", "hole_share", "unknown_share", "behind_seen", "plate_unknown_share",
            "movers", "layer_frames", "cutout", "carried_share", "lifted_share",
            "camera", "travel_px", "misfit_share", "warnings", "shots", "foreground", "subject",
        )
        for k in scalar_keys:
            self.assertEqual(a.get(k), b.get(k), f"receipt mismatch for {k!r}")
        if same_source:
            self.assertEqual(a["draft"], b["draft"])
            self.assertEqual(a["masks"], b["masks"])
            self.assertEqual(a["region"], b["region"])
        with np.load(a["masks"]) as ma, np.load(b["masks"]) as mb:
            self.assertEqual(sorted(ma.files), sorted(mb.files))
            for k in ("hole", "unknown", "cutout_spans", "cutout_bits", "hold_bits"):
                np.testing.assert_array_equal(ma[k], mb[k], err_msg=f"masks.npz mismatch for {k!r}")
        ra = torch.load(a["region"]["latent_file"], weights_only=True)
        rb = torch.load(b["region"]["latent_file"], weights_only=True)
        self.assertTrue(torch.equal(ra, rb), "region latent grid changed")
        self.assertEqual("unknown_region" in a, "unknown_region" in b)
        if "unknown_region" in a:
            ua = torch.load(a["unknown_region"]["latent_file"], weights_only=True)
            ub = torch.load(b["unknown_region"]["latent_file"], weights_only=True)
            self.assertTrue(torch.equal(ua, ub), "unknown_region latent grid changed")
            with np.load(a["unknown_masks"]) as uma, np.load(b["unknown_masks"]) as umb:
                self.assertEqual(sorted(uma.files), sorted(umb.files))
                for k in uma.files:
                    np.testing.assert_array_equal(uma[k], umb[k], err_msg=f"unknown_masks mismatch for {k!r}")

    def test_positive_direct_import_holds_edited_last_frame_with_exact_visible_equality_and_real_codec(self):
        """Core reproduction & positive proof: direct import with held tail, explicit shot ending at visible end."""
        vis = N_SHORT - TAIL_SHORT
        # Confirm the shared latent time group: frame 18 (last real frame) shares group 6 with padding [19, 20, 21].
        self.assertEqual(viz.latent_frames(N_SHORT, 7)[6], [18, 19, 20, 21])

        visible = _moving_person_clip(vis)
        src_path, rec_path, loaded = self._make_direct_import("imp_pos", visible, N_SHORT)
        _, _, ctrl_loaded = self._make_unheld_control("ctrl_pos", src_path, visible, N_SHORT, parent_id="imp_pos")
        np.testing.assert_array_equal(loaded, ctrl_loaded)

        hashes_before = {
            "src": _sha256(src_path),
            "video": _sha256(client.video("imp_pos")),
            "record": _sha256(rec_path),
        }
        last_person_x = min(W - 16, 18 + (vis - 1) * 3)
        obj_box = (slice(22, 42), slice(last_person_x + 1, last_person_x + 9))

        args_imp = {"source": "imp_pos", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]}
        args_ctrl = {**args_imp, "source": "ctrl_pos"}

        res_ctrl, pre_ctrl = self._run_remove_capturing_precodec(args_ctrl)

        with mock.patch.object(clip, "load", wraps=clip.load) as spy_load, \
                mock.patch.object(clip, "import_tail", side_effect=AssertionError("unexpected import_tail")), \
                mock.patch.object(viz, "read_video", side_effect=AssertionError("unexpected fallback decode")):
            res_imp, pre_imp = self._run_remove_capturing_precodec(args_imp)
            self.assertEqual(spy_load.call_count, 1)

        # Control reproduces the contradictory hidden tail: frame 18 edited, suffix [19, 22) still original object.
        self.assertLess(int(pre_ctrl[vis - 1][obj_box][..., 0].max()), 130)
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre_ctrl[t], loaded[vis - 1])
            self.assertGreaterEqual(int(pre_ctrl[t][obj_box][..., 0].min()), 180)

        # Positive result: visible pre-codec pixels are bit-identical; suffix holds edited frame vis - 1.
        np.testing.assert_array_equal(pre_imp[:vis], pre_ctrl[:vis])
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre_imp[t], pre_imp[vis - 1])
            self.assertLess(int(pre_imp[t][obj_box][..., 0].max()), 130)

        # Masks, latent region, cutout_spans, and receipts are completely unchanged.
        self._assert_same_support_and_receipts(res_imp, res_ctrl)
        with np.load(res_imp["masks"]) as m:
            self.assertFalse(m["hole"][vis:].any())
            self.assertFalse(m["unknown"][vis:].any())
            self.assertEqual(m["cutout_spans"].tolist(), [[0, vis]])

        # Real H.264 encode/decode check, accounting for crf=8 yuv420p compression separately from pre-codec equality.
        dec_imp = viz.read_video(res_imp["draft"])
        dec_ctrl = viz.read_video(res_ctrl["draft"])
        self.assertEqual(dec_imp.shape, (N_SHORT, H, W, 3))
        self.assertLess(float(dec_imp[vis:, 22:42, last_person_x + 1:last_person_x + 9, 0].mean()), 130.0)
        self.assertGreater(float(dec_ctrl[vis:, 22:42, last_person_x + 1:last_person_x + 9, 0].mean()), 180.0)
        tail_codec_diff = int(np.max(np.abs(dec_imp[vis:].astype(int) - dec_imp[vis - 1].astype(int))))
        visible_codec_diff = int(np.max(np.abs(dec_imp[:vis].astype(int) - dec_ctrl[:vis].astype(int))))
        self.assertLessEqual(tail_codec_diff, 4)
        self.assertLessEqual(visible_codec_diff, 8)

        # Source files and record remain strictly immutable.
        self.assertEqual(_sha256(src_path), hashes_before["src"])
        self.assertEqual(_sha256(client.video("imp_pos")), hashes_before["video"])
        self.assertEqual(_sha256(rec_path), hashes_before["record"])

    def test_positive_unseen_hole_preserves_unknown_region_and_removes_object_from_held_tail(self):
        """Static target (remove_by_layers repair input path): unseen region/masks stay identical, tail holds blur."""
        vis = N_SHORT - TAIL_SHORT
        visible = _static_person_clip(vis)
        src_path, _, _ = self._make_direct_import("imp_unseen", visible, N_SHORT)
        self._make_unheld_control("ctrl_unseen", src_path, visible, N_SHORT, parent_id="imp_unseen")

        args_imp = {"source": "imp_unseen", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]}
        res_ctrl, pre_ctrl = self._run_remove_capturing_precodec({**args_imp, "source": "ctrl_unseen"})
        res_imp, pre_imp = self._run_remove_capturing_precodec(args_imp)

        self.assertEqual(res_imp["behind_seen"], 0.0)
        self.assertIn("unknown_region", res_imp)
        self.assertIn("unknown_masks", res_imp)
        np.testing.assert_array_equal(pre_imp[:vis], pre_ctrl[:vis])
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre_imp[t], pre_imp[vis - 1])
            self.assertLess(int(pre_imp[t, 24:40, 54:66, 0].max()), 150)
            self.assertGreaterEqual(int(pre_ctrl[t, 24:40, 54:66, 0].min()), 180)
        self._assert_same_support_and_receipts(res_imp, res_ctrl)
        with np.load(res_imp["unknown_masks"]) as um:
            self.assertFalse(um["hole"][vis:].any())

        # Real decode confirms the old object is absent in the held suffix.
        dec_imp = viz.read_video(res_imp["draft"])
        self.assertLess(float(dec_imp[vis:, 24:40, 54:66, 0].mean()), 150.0)

    def test_positive_padded_spatial_import_and_nonzero_start_and_explicit_out_and_plate(self):
        """Spatially padded direct import (pad=True), nonzero start_s, explicit out, and completed plate all work."""
        vis = N_SHORT - TAIL_SHORT
        lead = 6
        native_h, native_w = 50, 86
        canvas_wh = (96, 64)
        visible = _moving_person_clip(lead + vis, h=native_h, w=native_w, x_start=6, x_step=2)
        src_path, rec_path, _ = self._make_direct_import(
            "imp_pad", visible, N_SHORT, pad=True, canvas_wh=canvas_wh, start_s=lead / 24,
        )
        self._make_unheld_control(
            "ctrl_pad", src_path, visible, N_SHORT, pad=True, canvas_wh=canvas_wh,
            start_s=lead / 24, parent_id="imp_pad",
        )
        hashes_before = (_sha256(src_path), _sha256(client.video("imp_pad")), _sha256(rec_path))

        out_path = os.path.join(self.root, "custom_out.mp4")
        args = {"source": "imp_pad", "query": "person", "grow": 6, "feet": 0,
                "shots": [[0, vis / 24]], "out": out_path}
        res_ctrl, pre_ctrl = self._run_remove_capturing_precodec(
            {**args, "source": "ctrl_pad", "out": os.path.join(self.root, "ctrl_out.mp4")})
        res_imp, pre_imp = self._run_remove_capturing_precodec(args)

        self.assertEqual(res_imp["draft"], out_path)
        np.testing.assert_array_equal(pre_imp[:vis], pre_ctrl[:vis])
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre_imp[t], pre_imp[vis - 1])
        self._assert_same_support_and_receipts(res_imp, res_ctrl)

        # Explicit completed plate PNG on the same eligible direct import also holds the edited last frame.
        plate_path = res_imp["plate"][0]
        res_plated, pre_plated = self._run_remove_capturing_precodec({
            "source": "imp_pad", "query": "person", "grow": 6, "feet": 0,
            "shots": [[0, vis / 24]], "plate": [plate_path],
        })
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre_plated[t], pre_plated[vis - 1])
        self.assertEqual(res_plated["plate"], [plate_path])
        self.assertEqual((_sha256(src_path), _sha256(client.video("imp_pad")), _sha256(rec_path)), hashes_before)

    def test_positive_multishot_with_gap_and_interior_visual_cut_split(self):
        """Multi-shot ending at visible end keeps gaps intact; interior cuts never copy across shots."""
        vis = N_LONG - TAIL_LONG
        # 1) Two explicit shots with an unselected gap [10, 14), second shot ending at vis=35.
        visible = _moving_person_clip(vis, x_start=6, x_step=2)
        src_path, _, loaded = self._make_direct_import("imp_multi", visible, N_LONG)
        self._make_unheld_control("ctrl_multi", src_path, visible, N_LONG, parent_id="imp_multi")
        shots = [[0, 10 / 24], [14 / 24, vis / 24]]
        res_ctrl, pre_ctrl = self._run_remove_capturing_precodec(
            {"source": "ctrl_multi", "query": "person", "grow": 6, "feet": 0, "shots": shots})
        res_imp, pre_imp = self._run_remove_capturing_precodec(
            {"source": "imp_multi", "query": "person", "grow": 6, "feet": 0, "shots": shots})

        np.testing.assert_array_equal(pre_imp[:vis], pre_ctrl[:vis])
        np.testing.assert_array_equal(pre_imp[10:14], loaded[10:14])
        for t in range(vis, N_LONG):
            np.testing.assert_array_equal(pre_imp[t], pre_imp[vis - 1])
        self._assert_same_support_and_receipts(res_imp, res_ctrl)

        # 2) Single shot [0, vis) with a hard interior visual cut at frame 18 (auto-split into pieces).
        cut_shot0 = _bg_frames(18, base=40)
        cut_shot1 = _bg_frames(vis - 18, base=120)
        cut_shot1[..., 1] = 150
        cut_shot1[..., 2] = 60
        for i in range(vis - 18):
            x0 = 16 + i * 4
            cut_shot1[i, 20:44, x0:x0 + 10] = (200, 90, 90)
        cut_vis = np.concatenate([cut_shot0, cut_shot1], axis=0)
        self._make_direct_import("imp_cut", cut_vis, N_LONG)
        res_cut, pre_cut = self._run_remove_capturing_precodec(
            {"source": "imp_cut", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
        self.assertIn("shots", res_cut)
        self.assertEqual(len(res_cut["shots"]), 2)
        for t in range(vis, N_LONG):
            np.testing.assert_array_equal(pre_cut[t], pre_cut[vis - 1])
            self.assertGreater(float(pre_cut[t, ..., 1].mean()), 130.0)  # shot 1's green bg, not shot 0's

        # 3) Same interior cut, but object ONLY in shot 0 (absent from shot 1 / frame vis - 1): must NOT hold.
        cut_only0 = np.concatenate([_moving_person_clip(18, x_start=10, x_step=4),
                                    _bg_frames(vis - 18, base=120)], axis=0)
        _, _, loaded_only0 = self._make_direct_import("imp_cut0", cut_only0, N_LONG)
        _, pre_only0 = self._run_remove_capturing_precodec(
            {"source": "imp_cut0", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
        np.testing.assert_array_equal(pre_only0[vis:], loaded_only0[vis:])

    def test_positive_moved_home_fallback_single_decode_and_shadow_lift_last_frame(self):
        """Moved-home direct import (missing external path) and shadow-lift-only last frame both hold safely."""
        vis = N_SHORT - TAIL_SHORT
        visible = _moving_person_clip(vis)
        held_raw = _hold_frames(visible, N_SHORT)
        missing_src = os.path.join(self.root, "moved_elsewhere", "clip.mp4")
        _, held = self._make_job(
            "imp_moved", held_raw, kind="import",
            job_fields={"path": missing_src, "start_s": 0.0},
            record_fields={"tail_frames": TAIL_SHORT},
        )
        # Confirm lossless crf=0 fallback preserves exact held suffix equality.
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(held[t], held[vis - 1])

        args = {"source": "imp_moved", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]}
        with mock.patch.object(clip, "load", side_effect=AssertionError("unexpected clip.load")), \
                mock.patch.object(clip, "import_tail", side_effect=AssertionError("unexpected import_tail")), \
                mock.patch.object(viz, "read_video", wraps=viz.read_video) as spy_read:
            _, pre_moved = self._run_remove_capturing_precodec(args)
            self.assertEqual(spy_read.call_count, 1)
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre_moved[t], pre_moved[vis - 1])
        self.assertFalse(np.array_equal(pre_moved[vis], held[vis]))

        # End-to-end shadow-lift-only involvement on the last visible frame (camera=moving, shadow=lift,
        # subject absent on vis - 1 so hole[vis - 1] is empty while cast shadow on vis - 1 is lifted).
        lift_vis = _moving_person_clip(vis, present_until=vis - 2)
        lift_vis[vis - 1, 36:48, 72:92] = (lift_vis[vis - 1, 36:48, 72:92].astype(int) // 2).astype(np.uint8)
        src_lift, _, loaded_lift = self._make_direct_import("imp_lift", lift_vis, N_SHORT)
        self._make_unheld_control("ctrl_lift", src_lift, lift_vis, N_SHORT, parent_id="imp_lift")
        cast_mask = np.zeros((N_SHORT, H, W), dtype=bool)
        cast_mask[vis - 1, 36:48, 72:92] = True
        cast_path = os.path.join(self.root, "shadow_cast.npz")
        np.savez_compressed(cast_path, cast=cast_mask, kind="shadow")
        lift_args = {
            "source": "imp_lift", "query": "person", "camera": "moving", "steady": 0,
            "grow": 6, "feet": 0, "cast": cast_path, "shadow": "lift", "shots": [[0, vis / 24]],
        }
        res_lift_ctrl, pre_lift_ctrl = self._run_remove_capturing_precodec({**lift_args, "source": "ctrl_lift"})
        res_lift, pre_lift = self._run_remove_capturing_precodec(lift_args)
        with np.load(res_lift["masks"]) as m:
            self.assertFalse(m["hole"][vis - 1].any())
        self.assertGreater(res_lift["lifted_share"], 0.0)
        self.assertFalse(np.array_equal(pre_lift[vis - 1], loaded_lift[vis - 1]))
        np.testing.assert_array_equal(pre_lift[:vis], pre_lift_ctrl[:vis])
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre_lift[t], pre_lift[vis - 1])
            np.testing.assert_array_equal(pre_lift_ctrl[t], loaded_lift[vis - 1])
        self._assert_same_support_and_receipts(res_lift, res_lift_ctrl)

    def test_negative_non_imports_derived_jobs_and_context_stay_unchanged(self):
        """Non-imports, derived jobs (branch, repair, noise_from, audio_from) and context never hold the tail."""
        vis = N_SHORT - TAIL_SHORT
        visible = _moving_person_clip(vis)
        src_path, _, loaded = self._make_direct_import("imp_root", visible, N_SHORT)

        cases = [
            ("gen_plain", "generate", {}, {}),
            ("gen_bogus_tail", "generate", {}, {"tail_frames": TAIL_SHORT}),
            ("branch_child", "branch", {"source": "imp_root"}, {}),
            ("repair_child", "repair", {"source": "imp_root"}, {}),
            ("imp_noise_zero", "import", {"path": src_path, "noise_from": "imp_root"}, {"tail_frames": 0}),
            ("imp_noise_tail", "import", {"path": src_path, "noise_from": "imp_root"},
             {"tail_frames": TAIL_SHORT}),
            ("imp_audio_tail", "import", {"path": src_path, "audio_from": "imp_root"},
             {"tail_frames": TAIL_SHORT}),
        ]
        for jid, kind, jfields, rfields in cases:
            with self.subTest(case=jid):
                _, decoded = self._make_job(jid, loaded, kind=kind, job_fields=jfields, record_fields=rfields)
                expected_in = loaded if jfields.get("path") == src_path else decoded
                _, pre = self._run_remove_capturing_precodec(
                    {"source": jid, "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
                np.testing.assert_array_equal(pre[vis:], expected_in[vis:])

        # Context run on an otherwise eligible direct import stays unchanged (full canvas processed).
        ctx_clip = self._write_clip("ctx_long.mp4", _hold_frames(visible, N_SHORT + 6))
        _, pre_ctx = self._run_remove_capturing_precodec({
            "source": "imp_root", "query": "person", "grow": 6, "feet": 0,
            "context": {"path": ctx_clip, "frames": N_SHORT + 6},
        })
        self.assertEqual(len(pre_ctx), N_SHORT)
        # Verify helper explicitly rejects context even when explicit_shots and spans look eligible.
        load_meta = {"owner": client.record("imp_root"), "source_input": "import_input", "loaded_tail": TAIL_SHORT}
        self.assertIsNone(layertools._working_tail_hold_start(
            "imp_root", load_meta, loaded, N_SHORT,
            {"path": ctx_clip, "frames": N_SHORT + 6}, True, [(0, vis)],
        ))

    def test_negative_missing_and_invalid_metadata_and_mismatched_input_stay_unchanged(self):
        """Missing/invalid tail_frames, non-native grids/speeds, load-meta mismatches, and unheld inputs stay unchanged."""
        vis = N_SHORT - TAIL_SHORT
        visible = _moving_person_clip(vis)
        held_raw = _hold_frames(visible, N_SHORT)
        missing_src = os.path.join(self.root, "absent", "clip.mp4")

        # Missing tail_frames WITH source clip present on disk (legacy/stripped record): fail closed.
        _, _, loaded_missing = self._make_direct_import("imp_missing_src_on_disk", visible, N_SHORT, drop_tail_key=True)
        _, pre = self._run_remove_capturing_precodec(
            {"source": "imp_missing_src_on_disk", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
        np.testing.assert_array_equal(pre[vis:], loaded_missing[vis:])

        # Missing tail_frames with missing source file, explicit None, no tail (0), and invalid types/values.
        bad_records = [
            ("missing_key", {}),
            ("none_tail", {"tail_frames": None}),
            ("zero_tail", {"tail_frames": 0}),
            ("bool_true", {"tail_frames": True}),
            ("bool_false", {"tail_frames": False}),
            ("negative", {"tail_frames": -1}),
            ("float_tail", {"tail_frames": 3.0}),
            ("str_tail", {"tail_frames": "3"}),
            ("chunk_tail", {"tail_frames": clip.CHUNK}),
            ("full_tail", {"tail_frames": N_SHORT}),
            ("over_tail", {"tail_frames": N_SHORT + 5}),
        ]
        for label, rfields in bad_records:
            with self.subTest(label=label):
                jid = f"imp_bad_{label}"
                _, dec = self._make_job(
                    jid, held_raw, kind="import",
                    job_fields={"path": missing_src, "start_s": 0.0},
                    record_fields=rfields,
                )
                _, pre = self._run_remove_capturing_precodec(
                    {"source": jid, "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
                np.testing.assert_array_equal(pre[vis:], dec[vis:])

        # Missing job path, directory path, and self-referential video.mp4 path all fail closed.
        _, dec_nopath = self._make_job("imp_no_path", held_raw, kind="import", job_fields={"start_s": 0.0},
                                       record_fields={"tail_frames": TAIL_SHORT})
        _, pre = self._run_remove_capturing_precodec(
            {"source": "imp_no_path", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
        np.testing.assert_array_equal(pre[vis:], dec_nopath[vis:])

        existing_dir = os.path.join(self.root, "not_a_file_dir")
        os.makedirs(existing_dir, exist_ok=True)
        _, dec_dir = self._make_job("imp_dir_path", held_raw, kind="import",
                                    job_fields={"path": existing_dir, "start_s": 0.0},
                                    record_fields={"tail_frames": TAIL_SHORT})
        _, pre = self._run_remove_capturing_precodec(
            {"source": "imp_dir_path", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
        np.testing.assert_array_equal(pre[vis:], dec_dir[vis:])

        _, dec_self = self._make_job("imp_self_video", held_raw, kind="import",
                                     job_fields={"path": client.video("imp_self_video"), "start_s": 0.0},
                                     record_fields={"tail_frames": TAIL_SHORT})
        _, pre = self._run_remove_capturing_precodec(
            {"source": "imp_self_video", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
        np.testing.assert_array_equal(pre[vis:], dec_self[vis:])

        # Non-native canvas length (24 != 17k + 5).
        held_24 = _hold_frames(_moving_person_clip(21), 24)
        _, dec_24 = self._make_job("imp_nonnative_n", held_24, kind="import",
                                   job_fields={"path": missing_src, "start_s": 0.0},
                                   record_fields={"tail_frames": 3})
        _, pre = self._run_remove_capturing_precodec(
            {"source": "imp_nonnative_n", "query": "person", "grow": 6, "feet": 0, "shots": [[0, 21 / 24]]})
        np.testing.assert_array_equal(pre[21:], dec_24[21:])

        # Non-native span_s speed.
        _, dec_speed = self._make_job("imp_nonnative_speed", held_raw, kind="import",
                                      job_fields={"path": missing_src, "start_s": 0.0, "span_s": 2.0},
                                      record_fields={"tail_frames": TAIL_SHORT})
        _, pre = self._run_remove_capturing_precodec(
            {"source": "imp_nonnative_speed", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
        np.testing.assert_array_equal(pre[vis:], dec_speed[vis:])

        # Contradictory source file on disk: file actually has all N_SHORT frames (loaded_tail=0 != recorded 3),
        # even though its final frames are visually static.
        full_static_src = self._write_clip("full_static.mp4", held_raw, crf=0)
        full_static_dec = viz.read_video(full_static_src)
        self._make_job("imp_full_src_contradict", held_raw, kind="import",
                       job_fields={"path": full_static_src, "start_s": 0.0},
                       record_fields={"tail_frames": TAIL_SHORT})
        _, pre = self._run_remove_capturing_precodec(
            {"source": "imp_full_src_contradict", "query": "person", "grow": 6, "feet": 0,
             "shots": [[0, vis / 24]]})
        np.testing.assert_array_equal(pre[vis:], full_static_dec[vis:])

        # Contradictory nonzero loaded_tail: source file has 20 frames (loaded_tail=2 != recorded 3) or
        # 18 frames (loaded_tail=4 != recorded 3), both with static suffix from frame 18 onward.
        for label, actual_vis in (("shorter_tail", vis + 1), ("longer_tail", vis - 1)):
            with self.subTest(loaded_tail_mismatch=label):
                clip_frames = _hold_frames(visible[:min(actual_vis, vis)], actual_vis)
                mismatch_src = self._write_clip(f"mismatch_{label}.mp4", clip_frames, crf=0)
                loaded_m = clip.load(mismatch_src, 0.0, N_SHORT, None, W, H, canvas=True).numpy()
                jid = f"imp_mismatch_{label}"
                self._make_job(jid, loaded_m, kind="import",
                               job_fields={"path": mismatch_src, "start_s": 0.0},
                               record_fields={"tail_frames": TAIL_SHORT})
                _, pre = self._run_remove_capturing_precodec(
                    {"source": jid, "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
                np.testing.assert_array_equal(pre[vis:], loaded_m[vis:])

        # Missing or malformed load metadata from _frames fails closed without guessing from record.json.
        src_valid, _, loaded_valid = self._make_direct_import("imp_meta_guard", visible, N_SHORT)
        owner_valid = client.record("imp_meta_guard")
        for bad_meta in (
            None,
            {},
            {"owner": owner_valid, "source_input": "import_input", "loaded_tail": None},
            {"owner": owner_valid, "source_input": "import_input", "loaded_tail": True},
            {"owner": owner_valid, "source_input": "source_video", "loaded_tail": TAIL_SHORT},
            {"owner": owner_valid, "source_input": "unavailable", "loaded_tail": None},
            {"owner": owner_valid, "source_input": "fallback", "loaded_tail": None},  # path still exists on disk
        ):
            self.assertIsNone(layertools._working_tail_hold_start(
                "imp_meta_guard", bad_meta, loaded_valid, N_SHORT, None, True, [(0, vis)],
            ))
        self.assertTrue(os.path.isfile(src_valid))

        # Contradictory working pixels: fallback video.mp4 claims tail_frames=3, but frame vis differs from vis - 1.
        unheld = held_raw.copy()
        unheld[vis, 4:12, 4:12, 0] = 20
        _, dec_unheld = self._make_job("imp_unheld_px", unheld, kind="import",
                                       job_fields={"path": missing_src, "start_s": 0.0},
                                       record_fields={"tail_frames": TAIL_SHORT})
        self.assertFalse(np.array_equal(dec_unheld[vis], dec_unheld[vis - 1]))
        _, pre = self._run_remove_capturing_precodec(
            {"source": "imp_unheld_px", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
        np.testing.assert_array_equal(pre[vis:], dec_unheld[vis:])

    def test_negative_full_canvas_earlier_subspans_processed_suffix_and_noops_stay_unchanged(self):
        """Full canvas, earlier subspans, suffix-overlapping shots, and last-frame no-ops remain unchanged."""
        vis = N_SHORT - TAIL_SHORT
        visible = _moving_person_clip(vis)
        src_path, _, loaded = self._make_direct_import("imp_spans", visible, N_SHORT)
        self._make_unheld_control("ctrl_spans", src_path, visible, N_SHORT, parent_id="imp_spans")

        def run_pair(shots):
            base = {"query": "person", "grow": 6, "feet": 0}
            if shots is not None:
                base["shots"] = shots
            r_imp, p_imp = self._run_remove_capturing_precodec({**base, "source": "imp_spans"})
            r_ctrl, p_ctrl = self._run_remove_capturing_precodec({**base, "source": "ctrl_spans"})
            return r_imp, p_imp, r_ctrl, p_ctrl

        # Full canvas (implicit and explicit): suffix is already processed by removal; matches control bit-for-bit.
        for shots in (None, [[0, N_SHORT / 24]]):
            with self.subTest(full_canvas=shots):
                r_imp, p_imp, r_ctrl, p_ctrl = run_pair(shots)
                np.testing.assert_array_equal(p_imp, p_ctrl)
                self._assert_same_support_and_receipts(r_imp, r_ctrl)

        # Earlier subspans (ending before vis): never copy into real frames or across gaps into the tail.
        for shots in ([[0, (vis - 1) / 24]], [[0, 10 / 24]], [[2 / 24, 12 / 24]]):
            with self.subTest(earlier=shots):
                _, p_imp, _, p_ctrl = run_pair(shots)
                np.testing.assert_array_equal(p_imp, p_ctrl)
                np.testing.assert_array_equal(p_imp[vis - 1:], loaded[vis - 1:])

        # Intervals entering or overlapping the suffix: never overwrite an already processed suffix or cross gaps.
        for shots in (
            [[0, (vis + 1) / 24]],
            [[0, vis / 24], [vis / 24, N_SHORT / 24]],
            [[0, vis / 24], [(vis + 1) / 24, N_SHORT / 24]],
        ):
            with self.subTest(processed_suffix=shots):
                _, p_imp, _, p_ctrl = run_pair(shots)
                np.testing.assert_array_equal(p_imp, p_ctrl)

        # Ordinary no-op 1: target leaves before the last visible frame (present on [0, 12) only).
        early_only = _moving_person_clip(vis, present_until=12)
        _, _, loaded_early = self._make_direct_import("imp_early_only", early_only, N_SHORT)
        _, pre_early = self._run_remove_capturing_precodec(
            {"source": "imp_early_only", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]})
        np.testing.assert_array_equal(pre_early[vis - 1:], loaded_early[vis - 1:])

        # Ordinary no-op 2: two shots where target is only in the earlier shot, absent in the shot ending at vis.
        _, pre_early_shot = self._run_remove_capturing_precodec(
            {"source": "imp_early_only", "query": "person", "grow": 6, "feet": 0,
             "shots": [[0, 10 / 24], [12 / 24, vis / 24]]})
        np.testing.assert_array_equal(pre_early_shot[12:], loaded_early[12:])

        # Ordinary no-op 3: target completely absent from the shot raises the existing ToolError unchanged.
        clean = _bg_frames(vis)
        self._make_direct_import("imp_clean", clean, N_SHORT)
        with self.assertRaisesRegex(ToolError, "finds no 'person'"):
            call("layer_remove", {"source": "imp_clean", "query": "person", "grow": 6, "feet": 0,
                                  "shots": [[0, vis / 24]]})

        # Ordinary no-op 4: target on last visible frame is fully covered by exact foreground protection.
        guarded = _moving_person_clip(vis)
        guarded[vis - 1, :, :, 1] = 240
        _, _, loaded_guarded = self._make_direct_import("imp_guarded", guarded, N_SHORT)
        res_g, pre_g = self._run_remove_capturing_precodec({
            "source": "imp_guarded", "query": "person", "grow": 6, "feet": 0,
            "protect": ["guard"], "protect_mode": "exact", "shots": [[0, vis / 24]],
        })
        with np.load(res_g["masks"]) as m:
            self.assertFalse(m["hole"][vis - 1].any())
        np.testing.assert_array_equal(pre_g[vis - 1:], loaded_guarded[vis - 1:])

    def test_cache_correctness_under_identical_key_with_changing_eligibility(self):
        """Draft cache separates eligible vs ineligible calls even when source id, video mtime, pixels, and args match."""
        vis = N_SHORT - TAIL_SHORT
        visible = _moving_person_clip(vis)
        held_raw = _hold_frames(visible, N_SHORT)
        missing_src = os.path.join(self.root, "moved", "cache_src.mp4")
        rec_path, held = self._make_job(
            "imp_cache", held_raw, kind="import",
            job_fields={"path": missing_src, "start_s": 0.0},
            record_fields={"tail_frames": 0},
        )
        args = {"source": "imp_cache", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]}

        def set_record(kind="import", tail=0, extra_job=None):
            job = {"id": "imp_cache", "kind": kind, "path": missing_src, "start_s": 0.0, **(extra_job or {})}
            rec = {"job": job, "canvas": [W, H, N_SHORT]}
            if tail is not None:
                rec["tail_frames"] = tail
            with open(rec_path, "w") as fh:
                json.dump(rec, fh)

        # 1) Ineligible (tail_frames=0): computes and caches un-held draft.
        res1, pre1 = self._run_remove_capturing_precodec(args)
        np.testing.assert_array_equal(pre1[vis:], held[vis:])

        # 2) Flip ONLY record.json to tail_frames=3 (same video file, mtime, frames, key, shots, stem, masks).
        set_record(tail=TAIL_SHORT)
        with mock.patch.object(layers, "remove", wraps=layers.remove) as spy_remove:
            res2, pre2 = self._run_remove_capturing_precodec(args)
            self.assertEqual(spy_remove.call_count, 1)
        self.assertEqual(res2["draft"], res1["draft"])
        np.testing.assert_array_equal(pre2[:vis], pre1[:vis])
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre2[t], pre2[vis - 1])
        self.assertFalse(np.array_equal(pre2[vis], held[vis]))

        # 3) Repeat eligible call: must HIT cache (zero recompute, identical result).
        with mock.patch.object(layers, "remove", side_effect=AssertionError("expected cache hit")):
            res3 = call("layer_remove", args)
        self.assertEqual(res3, res2)

        # 4) Flip record.json back to tail_frames=0: must MISS stale entry (overwritten file digest differs) & recompute.
        set_record(tail=0)
        with mock.patch.object(layers, "remove", wraps=layers.remove) as spy_remove:
            res4, pre4 = self._run_remove_capturing_precodec(args)
            self.assertEqual(spy_remove.call_count, 1)
        np.testing.assert_array_equal(pre4[vis:], held[vis:])

        # 5) Flip to eligible, then change tail_frames from 3 to 2 (vis=20 != 19): must MISS and produce un-held draft.
        set_record(tail=TAIL_SHORT)
        _, pre5 = self._run_remove_capturing_precodec(args)
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre5[t], pre5[vis - 1])

        set_record(tail=TAIL_SHORT - 1)
        with mock.patch.object(layers, "remove", wraps=layers.remove) as spy_remove:
            _, pre6 = self._run_remove_capturing_precodec(args)
            self.assertEqual(spy_remove.call_count, 1)
        np.testing.assert_array_equal(pre6[vis:], held[vis:])

        # 6) Flip to eligible, then change only job lineage (noise_from) under identical key: must MISS & stay un-held.
        set_record(tail=TAIL_SHORT)
        self._run_remove_capturing_precodec(args)
        set_record(tail=TAIL_SHORT, extra_job={"noise_from": "other_root"})
        with mock.patch.object(layers, "remove", wraps=layers.remove) as spy_remove:
            _, pre7 = self._run_remove_capturing_precodec(args)
            self.assertEqual(spy_remove.call_count, 1)
        np.testing.assert_array_equal(pre7[vis:], held[vis:])

    def test_cache_correctness_when_loaded_tail_flips_under_identical_key_and_pixels(self):
        """Draft cache separates loaded_tail=3 vs loaded_tail=0 even when path, mtime, pixels, and record match."""
        vis = N_SHORT - TAIL_SHORT
        visible = _moving_person_clip(vis)
        src_path, _, loaded_short = self._make_direct_import("imp_swap_cache", visible, N_SHORT)
        st = os.stat(src_path)
        fixed_times = (st.st_atime_ns, st.st_mtime_ns)
        args = {"source": "imp_swap_cache", "query": "person", "grow": 6, "feet": 0, "shots": [[0, vis / 24]]}

        # 1) Eligible short clip (19 frames -> loaded_tail=3 == recorded 3): caches held draft.
        res1, pre1 = self._run_remove_capturing_precodec(args)
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre1[t], pre1[vis - 1])

        # 2) Swap src_path in place with a 22-frame static-tail clip having bit-identical decoded pixels & same mtime.
        static_full = self._write_clip("swap_full.mp4", _hold_frames(visible, N_SHORT), crf=0)
        os.replace(static_full, src_path)
        os.utime(src_path, ns=fixed_times)
        loaded_full = clip.load(src_path, 0.0, N_SHORT, None, W, H, canvas=True).numpy()
        np.testing.assert_array_equal(loaded_full, loaded_short)

        with mock.patch.object(layers, "remove", wraps=layers.remove) as spy_remove:
            res2, pre2 = self._run_remove_capturing_precodec(args)
            self.assertEqual(spy_remove.call_count, 1)
        self.assertEqual(res2["draft"], res1["draft"])
        np.testing.assert_array_equal(pre2[:vis], pre1[:vis])
        np.testing.assert_array_equal(pre2[vis:], loaded_short[vis:])

        # 3) Repeat full-clip call: must HIT cache for ineligible entry.
        with mock.patch.object(layers, "remove", side_effect=AssertionError("expected cache hit")):
            res3 = call("layer_remove", args)
        self.assertEqual(res3, res2)

        # 4) Swap src_path back to the 19-frame short clip with identical mtime & pixels: must MISS stale entry & hold.
        short_again = self._write_clip("swap_short.mp4", visible, crf=0)
        os.replace(short_again, src_path)
        os.utime(src_path, ns=fixed_times)
        with mock.patch.object(layers, "remove", wraps=layers.remove) as spy_remove:
            _, pre4 = self._run_remove_capturing_precodec(args)
            self.assertEqual(spy_remove.call_count, 1)
        for t in range(vis, N_SHORT):
            np.testing.assert_array_equal(pre4[t], pre4[vis - 1])


if __name__ == "__main__":
    unittest.main()
