# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Complete visible pixel/temporal observations, exact identity, padding, and bounded scans."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import cv2
import numpy as np

from freedirector.runtime import servers
from freedirector.codecs import viz
from freedirector.harness.composition import chains
from freedirector.harness.verification import observations, verify
from freedirector.video_agent.session import takes


def _write_ffv1(path, frames, rate=24, pts_offset=0, pts_step=1):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=rate)
        stream.width = frames.shape[2]
        stream.height = frames.shape[1]
        stream.pix_fmt = "bgr0"
        for i, arr in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = pts_offset + i * pts_step
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class TestPixelAndTemporalObservations(unittest.TestCase):
    def _run_looked(self, tmpdir, before, after, masks, view=None):
        vis = view if view is not None else (slice(0, len(before)), slice(0, before.shape[1]), slice(0, before.shape[2]))
        with (
            patch.object(chains.L, "_frames", return_value=(before, "key")),
            patch.object(chains.L, "_visible_view", return_value=vis),
            patch.object(chains.L, "_dir", return_value=tmpdir),
            patch.object(chains.T, "_writable", side_effect=lambda p: p),
            patch.object(viz, "read_video", return_value=after),
            patch.object(servers, "encoders", return_value=[]),
        ):
            return chains.looked("source", "edit.mp4", masks, "recolor", "subject", "gray")

    def test_six_known_edits_and_exact_identity(self):
        before = np.zeros((48, 112, 160, 3), dtype=np.uint8)
        mask = np.zeros(before.shape[:3], dtype=bool)
        mask[:, 35:75, 52:102] = True

        cases = [
            ("brief", slice(0, 5), 245, (35, 75, 52, 102), "inside", 10000),
            ("subthreshold", slice(None), 25, (35, 75, 52, 102), "inside", 96000),
            ("one-pixel-final", slice(47, 48), 45, (70, 71, 81, 82), "inside", 1),
            ("inner-rim", slice(None), 70, (35, 75, 102, 105), "rim_0_6", 5760),
            ("outer-band", slice(None), 70, (35, 75, 112, 115), "near_6_40", 5760),
            ("far", slice(None), 70, (35, 75, 155, 158), "far", 5760),
            ("identity", slice(None), 0, (35, 75, 52, 102), "inside", 0),
        ]

        with tempfile.TemporaryDirectory() as d:
            for name, sl, amount, (y0, y1, x0, x1), region, expected_px in cases:
                with self.subTest(case=name):
                    after = before.copy()
                    after[sl, y0:y1, x0:x1] = amount
                    result = self._run_looked(d, before, after, [mask])
                    stats = result["observations"]

                    # JSON-safe and compact (no frame arrays in model-facing dict).
                    encoded = json.dumps(stats)
                    self.assertNotIn("by_frame", stats)
                    self.assertTrue(stats["complete"])
                    self.assertEqual(stats["status"], "complete")
                    self.assertEqual(stats["frames"], 48)
                    self.assertEqual(stats["expected"], 48)
                    self.assertEqual(stats["coordinate_space"], "full_canvas_px")
                    self.assertEqual(stats["unequal_pixels"], expected_px)

                    expected_strong = expected_px if amount > verify.CHANGED else 0
                    self.assertEqual(stats["strong_pixels"], expected_strong)
                    self.assertEqual(sum(stats["strong_by_region"].values()), stats["strong_pixels"])
                    self.assertEqual(stats["strong_by_region"][region], expected_strong)
                    self.assertEqual(bool(result.get("no_change")), expected_px == 0)

                    # Complement of no_change MUST NEVER become a semantic pass (met stays None without encoder).
                    if expected_px == 0:
                        self.assertIs(result["met"], False)
                    else:
                        self.assertIsNone(result["met"])

                    # Full per-frame receipt exists locally and partitions strong pixels exactly.
                    receipt_path = stats.get("receipt")
                    self.assertTrue(receipt_path and os.path.isfile(receipt_path))
                    receipt = json.loads(Path(receipt_path).read_text())
                    self.assertEqual(len(receipt["by_frame"]), 48)
                    self.assertEqual(sum(r["unequal_pixels"] for r in receipt["by_frame"]), expected_px)
                    self.assertEqual(sum(r["strong_pixels"] for r in receipt["by_frame"]), expected_strong)
                    for row in receipt["by_frame"]:
                        self.assertEqual(
                            row["inside"] + row["rim_0_6"] + row["near_6_40"] + row["far"],
                            row["strong_pixels"],
                        )

                    if name == "brief":
                        self.assertEqual(stats["first_strong"], 0)
                        self.assertEqual(stats["last_strong"], 4)
                        self.assertEqual(stats["peak"]["frame"], 0)
                        self.assertEqual(stats["peak"]["box"], [52, 35, 102, 75])
                        self.assertEqual(stats["transitions"][0]["pair"], [4, 5])
                    elif name == "one-pixel-final":
                        self.assertEqual(stats["first_strong"], 47)
                        self.assertEqual(stats["last_strong"], 47)
                        self.assertEqual(stats["peak"], {"frame": 47, "pixels": 1, "box": [81, 70, 82, 71]})
                    elif name == "subthreshold":
                        self.assertIsNone(stats["first_strong"])
                        self.assertIsNone(stats["last_strong"])
                        self.assertEqual(stats["peak"], {"frame": None, "pixels": 0})
                    elif name == "identity":
                        formatted = takes.look(result)
                        self.assertEqual(formatted["change"], "Identical decoded RGB across the full visible canvas.")
                        self.assertEqual(formatted["complete_scan"]["scope"], "complete_visible")
                        self.assertEqual(formatted["complete_scan"]["unequal_pixels"], 0)
                    self.assertTrue(encoded)

    def test_exact_rim_and_band_boundaries_partition_all_pixels(self):
        before = np.zeros((2, 120, 180, 3), dtype=np.uint8)
        after = before.copy()
        mask = np.zeros((2, 120, 180), dtype=bool)
        mask[:, 50:60, 50:60] = True  # x in [50, 59], y in [50, 59]

        # Place 1 strong pixel at Chebyshev distance 0, 1, 6, 7, 40, and 41 on frame 1.
        after[1, 55, 55] = 100   # dist 0 -> inside
        after[1, 55, 60] = 100   # dist 1 -> rim_0_6
        after[1, 55, 65] = 100   # dist 6 -> rim_0_6
        after[1, 55, 66] = 100   # dist 7 -> near_6_40
        after[1, 55, 99] = 100   # dist 40 -> near_6_40
        after[1, 55, 100] = 100  # dist 41 -> far

        stats = observations.measure(before, after, mask, expected=2, threshold=verify.CHANGED)
        self.assertTrue(stats["complete"])
        self.assertEqual(stats["unequal_pixels"], 6)
        self.assertEqual(stats["strong_pixels"], 6)
        self.assertEqual(
            stats["strong_by_region"],
            {"inside": 1, "rim_0_6": 2, "near_6_40": 2, "far": 1},
        )
        self.assertEqual(sum(stats["strong_by_region"].values()), stats["strong_pixels"])

    def test_empty_mask_vs_missing_mask(self):
        before = np.zeros((6, 48, 64, 3), dtype=np.uint8)
        after = before.copy()
        empty_mask = np.zeros((6, 48, 64), dtype=bool)

        # Aligned all-empty mask with identical frames still verifies full visible canvas equality.
        with tempfile.TemporaryDirectory() as d:
            res_eq = self._run_looked(d, before, after, [empty_mask])
            self.assertTrue(res_eq["observations"]["complete"])
            self.assertEqual(res_eq["observations"]["mask_frames"], 0)
            self.assertTrue(res_eq.get("no_change"))

            # With a strong edit and empty mask, all strong pixels partition cleanly into `far`.
            after_chg = before.copy()
            after_chg[2, 10:15, 20:25] = 200
            res_chg = self._run_looked(d, before, after_chg, [empty_mask])
            self.assertTrue(res_chg["observations"]["complete"])
            self.assertFalse(res_chg.get("no_change"))
            self.assertEqual(res_chg["observations"]["strong_pixels"], 25)
            self.assertEqual(res_chg["observations"]["strong_by_region"],
                             {"inside": 0, "rim_0_6": 0, "near_6_40": 0, "far": 25})

            # Missing masks list (`[]`) is unavailable and MUST NEVER claim no_change.
            res_missing = self._run_looked(d, before, after, [])
            self.assertFalse(res_missing["observations"]["complete"])
            self.assertEqual(res_missing["observations"]["status"], "unavailable")
            self.assertFalse(res_missing.get("no_change"))
            self.assertIsNone(res_missing["met"])

    def test_partial_coverage_tail_padding_spatial_source_box_and_nonzero_origin(self):
        # Full grid 160x112 with horizontal+vertical source_box [12, 10, 148, 102],
        # nonzero time start t0=4, visible end t1=16 (12 visible frames), plus 4 tail padding frames.
        full_n, full_h, full_w = 20, 112, 160
        before = np.zeros((full_n, full_h, full_w, 3), dtype=np.uint8)
        mask = np.zeros((full_n, full_h, full_w), dtype=bool)
        mask[:, 40:60, 50:80] = True
        view = (slice(4, 16), slice(10, 102), slice(12, 148))

        with tempfile.TemporaryDirectory() as d:
            # 1. Partial/short after video MUST be incomplete and NEVER no_change.
            res_short = self._run_looked(d, before, before[:15], [mask], view=view)
            self.assertFalse(res_short["observations"]["complete"])
            self.assertEqual(res_short["observations"]["status"], "incomplete")
            self.assertEqual(res_short["observations"]["frames"], 11)
            self.assertEqual(res_short["observations"]["expected"], 12)
            self.assertFalse(res_short.get("no_change"))
            self.assertIsNone(res_short["met"])

            # 2. Edits ONLY in pre-roll [0..3], tail padding [16..19], left/right/top/bottom border padding
            #    MUST be excluded -> complete exact identity on visible canvas!
            after_pad_only = before.copy()
            after_pad_only[:4] = 255          # pre-roll
            after_pad_only[16:] = 255         # tail padding
            after_pad_only[:, :10, :] = 255   # top padding
            after_pad_only[:, 102:, :] = 255  # bottom padding
            after_pad_only[:, :, :12] = 255   # left padding
            after_pad_only[:, :, 148:] = 255  # right padding
            res_pad = self._run_looked(d, before, after_pad_only, [mask], view=view)
            self.assertTrue(res_pad["observations"]["complete"])
            self.assertEqual(res_pad["observations"]["unequal_pixels"], 0)
            self.assertEqual(res_pad["observations"]["visible_box"], [12, 10, 148, 102])
            self.assertEqual(res_pad["observations"]["visible_interval"], [4, 16])
            self.assertTrue(res_pad.get("no_change"))

            # 3. Real edit inside visible box at full-grid frames 7..9, full-grid box [50, 40, 80, 60]
            #    MUST report exact full-grid frame indices and full-canvas pixel coordinates!
            after_vis = after_pad_only.copy()
            after_vis[7:10, 40:60, 50:80] = 210
            res_vis = self._run_looked(d, before, after_vis, [mask], view=view)
            obs = res_vis["observations"]
            self.assertTrue(obs["complete"])
            self.assertFalse(res_vis.get("no_change"))
            self.assertEqual(obs["first_strong"], 7)
            self.assertEqual(obs["last_strong"], 9)
            self.assertEqual(obs["peak"]["frame"], 7)
            self.assertEqual(obs["peak"]["box"], [50, 40, 80, 60])
            self.assertEqual(obs["strong_by_region"]["inside"], 3 * 20 * 30)
            pairs = sorted(ev["pair"] for ev in obs["transitions"])
            self.assertEqual(pairs, [[6, 7], [9, 10]])
            for ev in obs["transitions"]:
                bx0, by0, bx1, by1 = ev["box"]
                # Box must preserve full-canvas origin offset (well inside [12..148, 10..102], covering [50..80, 40..60]).
                self.assertGreaterEqual(bx0, 12)
                self.assertGreaterEqual(by0, 10)
                self.assertLessEqual(bx0, 52)
                self.assertLessEqual(by0, 42)
                self.assertGreaterEqual(bx1, 78)
                self.assertGreaterEqual(by1, 58)

            # 4. Cropped export (136x92 instead of 160x112 full grid) MUST NOT compare against full grid!
            cropped = before[:, 10:102, 12:148].copy()
            res_crop = self._run_looked(d, before, cropped, [mask], view=view)
            self.assertFalse(res_crop["observations"]["complete"])
            self.assertEqual(res_crop["observations"]["status"], "unavailable")
            self.assertEqual(res_crop["observations"]["reason"], "shape_mismatch")
            self.assertFalse(res_crop.get("no_change"))

    def test_signed_residual_subtraction_and_shared_source_motion_cancellation(self):
        # Source has strong moving bar across frames; edited shares identical source motion.
        n, h, w = 16, 96, 128
        before = np.full((n, h, w, 3), 128, dtype=np.uint8)
        for t in range(n):
            before[t, 20:60, 10 + t * 4:30 + t * 4] = 220
        mask = np.zeros((n, h, w), dtype=bool)
        mask[:, 20:60, 20:100] = True

        # Identical motion shared by both -> residuals are 0 everywhere -> zero transitions, exact identity.
        same = observations.measure(before, before.copy(), mask, expected=n, threshold=verify.CHANGED)
        self.assertTrue(same["complete"])
        self.assertEqual(same["unequal_pixels"], 0)
        self.assertEqual(same["transitions"], [])

        # Signed flip: residual is +100 on frames 0..7 and -100 on frames 8..15 at [40..72, 60..96].
        # Unsigned abs(b-a) would be constant 100 on every frame (zero diff across 7->8!),
        # whereas signed subtraction (b - a) sees a 200-level jump at pair [7, 8].
        flipped = before.copy()
        flipped[:8, 40:72, 60:96] = np.clip(before[:8, 40:72, 60:96].astype(np.int16) + 100, 0, 255).astype(np.uint8)
        flipped[8:, 40:72, 60:96] = np.clip(before[8:, 40:72, 60:96].astype(np.int16) - 100, 0, 255).astype(np.uint8)
        signed = observations.measure(before, flipped, mask, expected=n, threshold=verify.CHANGED)
        self.assertTrue(signed["complete"])
        self.assertTrue(signed["transitions"])
        self.assertEqual(signed["transitions"][0]["pair"], [7, 8])
        self.assertGreater(signed["transitions"][0]["mean"], 150)

    def test_temporal_bounded_scan_invariants_and_rejections(self):
        # Non-divisible-by-4 canvas (235x143) with shared moving source object and localized edits.
        w, h, n = 235, 143, 30
        a = np.zeros((n, h, w, 3), dtype=np.uint8)
        for i in range(n):
            a[i, 15:50, 12 + i:32 + i] = 150
        b = a.copy()
        b[:4, 51:90, 122:145] = 255
        b[15:18, 103:, 190:] = 195  # touches bottom-right edge (w=235, h=143)
        b[-1] = 255

        threads_before = cv2.getNumThreads()
        with tempfile.TemporaryDirectory() as d:
            fa, fb = Path(d) / "a.avi", Path(d) / "b.avi"
            _write_ffv1(fa, a, rate=24)
            _write_ffv1(fb, b, rate=24)
            canvas = [w, h, n]

            # Sub-interval [6, 22) finds only [14, 15] and [17, 18] with exact half-open edge [w, h].
            ev = observations.temporal(str(fa), str(fb), canvas, 6, 22)
            self.assertEqual(len(ev), 2)
            self.assertEqual(sorted(item["pair"] for item in ev), [[14, 15], [17, 18]])
            self.assertTrue(all(item["box"][2:] == [w, h] for item in ev))

            # Clean sub-interval [4, 15) has zero transitions (shared source motion cancels).
            self.assertEqual(observations.temporal(str(fa), str(fb), canvas, 4, 15), [])
            # Identical video has zero transitions.
            self.assertEqual(observations.temporal(str(fa), str(fa), canvas, 0, n), [])

            # Spatial visible_box excludes border padding and preserves full-canvas origin offsets.
            b_pad = a.copy()
            b_pad[10:14, :, :12] = 255       # left border padding only
            b_pad[10:14, 80:110, 80:120] = 200  # inside visible box [12, 8, 223, 135]
            fb_pad = Path(d) / "b_pad.avi"
            _write_ffv1(fb_pad, b_pad, rate=24)
            ev_pad = observations.temporal(str(fa), str(fb_pad), canvas, 6, 20, visible_box=[12, 8, 223, 135])
            self.assertEqual(sorted(item["pair"] for item in ev_pad), [[9, 10], [13, 14]])
            for item in ev_pad:
                self.assertGreaterEqual(item["box"][0], 12)
                self.assertGreaterEqual(item["box"][1], 8)
                self.assertLessEqual(item["box"][2], 223)
                self.assertLessEqual(item["box"][3], 135)

            # Negative cases: short read, mismatched resolution, cropped export, wrong rate,
            # nonzero PTS offset, VFR / bad timestamps, >96 frames, invalid visible_box.
            self.assertEqual(observations.temporal(str(fa), str(fb), [w, h, n + 1], 0, n + 1), [])
            self.assertEqual(observations.temporal(str(fa), str(fb), [w - 1, h, n], 0, n), [])
            self.assertEqual(observations.temporal(str(fa), str(fa), [w, h, 100], 0, 100), [])
            self.assertEqual(observations.temporal(str(fa), str(fb), canvas, 0, n, visible_box=[10, 10, 10, 20]), [])

            fb_crop = Path(d) / "b_crop.avi"
            _write_ffv1(fb_crop, b[:, :, 12:224], rate=24)
            self.assertEqual(observations.temporal(str(fa), str(fb_crop), canvas, 0, n), [])

            fb_25 = Path(d) / "b_25.avi"
            _write_ffv1(fb_25, b, rate=25)
            self.assertEqual(observations.temporal(str(fa), str(fb_25), canvas, 0, n), [])

            fb_shift = Path(d) / "b_shift.avi"
            _write_ffv1(fb_shift, b, rate=24, pts_offset=24)
            self.assertEqual(observations.temporal(str(fa), str(fb_shift), canvas, 0, n), [])

            fb_step = Path(d) / "b_step.avi"
            _write_ffv1(fb_step, b, rate=24, pts_step=2)
            self.assertEqual(observations.temporal(str(fa), str(fb_step), canvas, 0, n), [])

            # Also verify H.264 mp4 produced by viz.write_video works seamlessly.
            ma, mb = Path(d) / "a.mp4", Path(d) / "b.mp4"
            a_even = np.zeros((16, 64, 96, 3), dtype=np.uint8)
            b_even = a_even.copy()
            b_even[5:9, 20:44, 30:66] = 220
            viz.write_video(str(ma), a_even, fps=24, crf=8)
            viz.write_video(str(mb), b_even, fps=24, crf=8)
            ev_mp4 = observations.temporal(str(ma), str(mb), [96, 64, 16], 2, 14)
            self.assertEqual(sorted(item["pair"] for item in ev_mp4), [[4, 5], [8, 9]])

        self.assertEqual(cv2.getNumThreads(), threads_before)

    def test_malformed_evidence_fails_safely(self):
        a = np.zeros((4, 32, 48, 3), dtype=np.uint8)
        m = np.zeros((4, 32, 48), dtype=bool)

        bad_calls = [
            (None, a, m, 4, 30),
            (a, a[..., :2], m, 4, 30),                 # 2 channels
            (a.astype(np.float32), a, m, 4, 30),       # wrong dtype
            (a, np.zeros((4, 32, 40, 3), np.uint8), m, 4, 30),  # shape mismatch
            (a, a, np.full((4, 32, 48), 2, np.uint8), 4, 30),   # non-binary mask
            (a, a, m[:, :16, :], 4, 30),               # mask spatial mismatch
            (a, a, m, True, 30),                       # bool expected
            (a, a, m, 0, 30),                          # zero expected
            (a, a, m, 4, -1),                          # negative threshold
        ]
        for args in bad_calls:
            res = observations.measure(*args)
            self.assertFalse(res["complete"], msg=f"Expected incomplete for {args[3:]}")
            self.assertEqual(res["status"], "unavailable")

        # Mid-sequence frame mismatch stops cleanly and reports incomplete (never equal).
        mixed_after = [a[0], a[1], np.zeros((16, 48, 3), dtype=np.uint8), a[3]]
        res_mid = observations.measure(a, mixed_after, m, 4, 30)
        self.assertFalse(res_mid["complete"])
        self.assertEqual(res_mid["status"], "incomplete")
        self.assertEqual(res_mid["reason"], "frame_mismatch")
        self.assertEqual(res_mid["frames"], 2)

        # Unknown correspondence for padded import missing source_box returns None.
        fake_owner = {"job": {"id": "imp1", "kind": "import", "pad": True}, "canvas": [864, 480, 48]}
        with patch("freedirector.harness.rendering.film._import_record", return_value=fake_owner):
            self.assertIsNone(observations.visible_box_of("imp1", [864, 480, 48]))

    def test_takes_look_distinguishes_sampled_and_complete_without_overclaiming(self):
        legacy = takes.look({"no_change": True, "changed_inside": 0.0, "changed_beside": 0.0,
                             "mask_share": 0.1, "p": {"damage": 0.8}})
        self.assertEqual(legacy["change"], "No strong change found in sampled areas. Verify visually.")
        self.assertIn("6–40 px", legacy["tracked_outline"])
        self.assertIn("sample medians", legacy["tracked_outline"])
        self.assertIn("6–40 px", legacy["outline_note"])
        self.assertNotIn("0% outside", legacy["outline_note"])

        incomplete = takes.look({"observations": {"status": "incomplete", "complete": False,
                                                  "frames": 10, "expected": 12, "reason": "partial_frame_coverage"}})
        self.assertEqual(incomplete["complete_scan"]["scope"], "incomplete_or_unavailable")
        self.assertEqual(incomplete["complete_scan"]["reason"], "partial_frame_coverage")

    def test_looked_unknown_visible_correspondence_fails_safely(self):
        before = np.zeros((4, 32, 48, 3), dtype=np.uint8)
        mask = np.zeros((4, 32, 48), dtype=bool)
        mask[:, 8:20, 8:20] = True
        with tempfile.TemporaryDirectory() as d:
            with (
                patch.object(chains.L, "_frames", return_value=(before, "key")),
                patch.object(chains.L, "_visible_view", side_effect=chains.ToolError("missing source_box")),
                patch.object(chains.L, "_dir", return_value=d),
                patch.object(chains.T, "_writable", side_effect=lambda p: p),
                patch.object(viz, "read_video", return_value=before.copy()),
                patch.object(servers, "encoders", return_value=[]),
            ):
                res = chains.looked("source", "edit.mp4", [mask], "recolor", "subject", "gray")
        self.assertFalse(res["observations"]["complete"])
        self.assertEqual(res["observations"]["reason"], "unknown_visible_correspondence")
        self.assertFalse(res.get("no_change"))
        self.assertIsNone(res["met"])

    def test_looked_rejects_malformed_raw_masks_before_union(self):
        before = np.zeros((4, 32, 48, 3), dtype=np.uint8)
        after = before.copy()
        valid = np.zeros((4, 32, 48), dtype=bool)
        bad_masks = [
            ("nan", np.full((4, 32, 48), np.nan, dtype=np.float32)),
            ("negative", np.full((4, 32, 48), -1, dtype=np.int16)),
            ("fractional", np.full((4, 32, 48), 0.5, dtype=np.float32)),
            ("nonbinary_int", np.full((4, 32, 48), 2, dtype=np.uint8)),
        ]
        with tempfile.TemporaryDirectory() as d:
            for label, bad in bad_masks:
                with self.subTest(kind=label):
                    res = self._run_looked(d, before, after, [valid, bad])
                    self.assertFalse(res["observations"]["complete"])
                    self.assertEqual(res["observations"]["status"], "unavailable")
                    self.assertEqual(res["observations"]["reason"], "non_binary_mask")
                    self.assertFalse(res.get("no_change"))
                    self.assertIsNone(res["met"])

            # Real uint8 0/1 mask producer stays supported and certifies exact identity.
            ok_u8 = np.zeros((4, 32, 48), dtype=np.uint8)
            ok_u8[:, 4:10, 4:10] = 1
            res_ok = self._run_looked(d, before, after, [ok_u8])
            self.assertTrue(res_ok["observations"]["complete"])
            self.assertTrue(res_ok.get("no_change"))

    def test_provenance_exact_reuse_and_invalidation(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.mp4"
            vid = Path(d) / "vid.mp4"
            src.write_bytes(b"A" * 4096)
            vid.write_bytes(b"B" * 4096)
            prov = observations.build_provenance("j1", str(src), str(vid))
            obs = {
                "complete": True,
                "canvas": [160, 112],
                "visible_box": [12, 0, 148, 112],
                "visible_interval": [0, 16],
                "provenance": prov,
            }
            kwargs = dict(source="j1", source_video=str(src), video=str(vid),
                          canvas=[160, 112, 16], visible_box=[12, 0, 148, 112], interval=[0, 16])
            self.assertTrue(observations.provenance_matches(obs, **kwargs))

            # Changing interval, box, or source invalidates reuse immediately.
            self.assertFalse(observations.provenance_matches(obs, **{**kwargs, "interval": [0, 15]}))
            self.assertFalse(observations.provenance_matches(obs, **{**kwargs, "visible_box": [0, 0, 160, 112]}))
            self.assertFalse(observations.provenance_matches(obs, **{**kwargs, "source": "j2"}))

            # Mutating draft bytes (even preserving size and timestamps!) invalidates reuse.
            st = os.stat(vid)
            vid.write_bytes(b"B" * 2048 + b"X" + b"B" * 2047)
            os.utime(vid, ns=(st.st_atime_ns, st.st_mtime_ns))
            self.assertFalse(observations.provenance_matches(obs, **kwargs))

    def test_import_source_input_binding_transitions_fallback_and_fail_closed(self):
        """Provenance binds the actual import original read by _frames, invalidates on change/deletion/reappearance,
        distinguishes fallback from import_input, preserves archival/non-import reuse, keeps private paths out of
        provenance and compact prompts, and leaves review._source_video on the full-grid copy."""
        from freedirector.harness import client
        from freedirector.video_agent.workflow import review

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            jobs_dir, out_dir = root / "jobs", root / "out"
            jdir = jobs_dir / "imp_src"
            jdir.mkdir(parents=True)
            out_dir.mkdir()
            orig = root / "private_user_clip.mp4"
            cand = root / "candidate.mp4"
            src_copy = jdir / "video.mp4"

            # Distinct pixel content: orig=40, src_copy=120, cand=40 -> _frames reads orig (strong_pixels=0).
            viz.write_video(str(orig), np.full((4, 64, 64, 3), 40, np.uint8), crf=0)
            viz.write_video(str(src_copy), np.full((4, 64, 64, 3), 120, np.uint8), crf=0)
            viz.write_video(str(cand), np.full((4, 64, 64, 3), 40, np.uint8), crf=0)
            rec_path = jdir / "record.json"
            rec_path.write_text(json.dumps({
                "job": {"id": "imp_src", "kind": "import", "path": str(orig), "start_s": 0.0, "span_s": 4 / 24},
                "canvas": [64, 64, 4], "status": "done",
            }))

            mask = np.zeros((4, 64, 64), bool)
            mask[:, 16:48, 16:48] = True
            kw = dict(source="imp_src", source_video=str(src_copy), video=str(cand),
                      canvas=(64, 64), visible_box=(0, 0, 64, 64), interval=(0, 4))

            with patch.object(client, "JOBS", str(jobs_dir)), \
                 patch.object(client, "OUT", str(out_dir)), \
                 patch.object(servers, "encoders", return_value=()):
                # 1. Original available & distinct: binds import_input, stable reuse, no private path emitted.
                look1 = chains.looked("imp_src", str(cand), [mask], "remove", "box")
                obs1 = look1["observations"]
                self.assertEqual(obs1["strong_pixels"], 0)
                self.assertEqual(obs1["provenance"]["source_input"], "import_input")
                self.assertIn("path_sha256", obs1["provenance"]["source_input_stamp"])
                self.assertNotIn("path", obs1["provenance"]["source_input_stamp"])
                self.assertNotIn(str(orig), json.dumps(obs1["provenance"]))
                self.assertNotIn(str(orig), json.dumps(takes.look(look1)))
                self.assertTrue(observations.provenance_matches(obs1, **kw))

                # review._source_video remains the full-grid copy (never unpadded original); take_transitions reuses.
                self.assertEqual(review._source_video("imp_src"), str(src_copy))
                fake_box = type("Box", (), {})()
                _, mode = review.take_transitions(fake_box, {"look": look1}, "imp_src", str(cand), [0, 4], allow_scan=False)
                self.assertEqual(mode, "reused")

                # 2. Replacing original invalidates both provenance_matches and take_transitions reuse.
                viz.write_video(str(orig), np.full((4, 64, 64, 3), 200, np.uint8), crf=0)
                self.assertFalse(observations.provenance_matches(obs1, **kw))
                _, mode_stale = review.take_transitions(
                    fake_box, {"look": look1}, "imp_src", str(cand), [0, 4], allow_scan=False)
                self.assertEqual(mode_stale, "none")
                obs2 = chains.looked("imp_src", str(cand), [mask], "remove", "box")["observations"]
                self.assertGreater(obs2["strong_pixels"], 0)
                self.assertTrue(observations.provenance_matches(obs2, **kw))

                # 3. Deleting original transitions import_input -> fallback and invalidates obs2;
                # fallback measurement then reuses stably while original stays absent.
                orig.unlink()
                self.assertFalse(observations.provenance_matches(obs2, **kw))
                obs_fb = chains.looked("imp_src", str(cand), [mask], "remove", "box")["observations"]
                self.assertEqual(obs_fb["provenance"]["source_input"], "fallback")
                self.assertNotIn("source_input_stamp", obs_fb["provenance"])
                self.assertGreater(obs_fb["strong_pixels"], 0)
                self.assertTrue(observations.provenance_matches(obs_fb, **kw))

                # 4. Reappearing original transitions fallback -> import_input and invalidates obs_fb.
                viz.write_video(str(orig), np.full((4, 64, 64, 3), 40, np.uint8), crf=0)
                self.assertFalse(observations.provenance_matches(obs_fb, **kw))

                # 5. Working video or source copy change still invalidates exact stamps.
                obs_live = chains.looked("imp_src", str(cand), [mask], "remove", "box")["observations"]
                self.assertTrue(observations.provenance_matches(obs_live, **kw))
                viz.write_video(str(src_copy), np.full((4, 64, 64, 3), 130, np.uint8), crf=0)
                self.assertFalse(observations.provenance_matches(obs_live, **kw))

                # 6. Legacy (missing source_input) and incomplete/contradictory bindings fail closed.
                obs_live = chains.looked("imp_src", str(cand), [mask], "remove", "box")["observations"]
                legacy = {**obs_live, "provenance": {k: v for k, v in obs_live["provenance"].items()
                                                     if k in ("source", "video_stamp", "source_stamp")}}
                self.assertFalse(observations.provenance_matches(legacy, **kw))
                incomplete = {**obs_live, "provenance": {**obs_live["provenance"], "source_input_stamp": None}}
                self.assertFalse(observations.provenance_matches(incomplete, **kw))
                raw_path_smuggled = {
                    **obs_live,
                    "provenance": {**obs_live["provenance"],
                                   "source_input_stamp": {**obs_live["provenance"]["source_input_stamp"], "path": str(orig)}},
                }
                self.assertFalse(observations.provenance_matches(raw_path_smuggled, **kw))

                # 7. Archival / non-import and same-realpath import reuse stably as source_video.
                gen_dir = jobs_dir / "gen_src"
                gen_dir.mkdir()
                gen_vid = gen_dir / "video.mp4"
                viz.write_video(str(gen_vid), np.full((4, 64, 64, 3), 40, np.uint8), crf=0)
                (gen_dir / "record.json").write_text(json.dumps({
                    "job": {"id": "gen_src", "kind": "generate"}, "canvas": [64, 64, 4], "status": "done",
                }))
                obs_gen = chains.looked("gen_src", str(cand), [mask], "remove", "box")["observations"]
                self.assertEqual(obs_gen["provenance"]["source_input"], "source_video")
                self.assertNotIn("source_input_stamp", obs_gen["provenance"])
                gen_kw = {**kw, "source": "gen_src", "source_video": str(gen_vid)}
                self.assertTrue(observations.provenance_matches(obs_gen, **gen_kw))
                extra_stamp = {**obs_gen, "provenance": {**obs_gen["provenance"], "source_input_stamp": {"size": 1}}}
                self.assertFalse(observations.provenance_matches(extra_stamp, **gen_kw))

                same_dir = jobs_dir / "same_imp"
                same_dir.mkdir()
                same_vid = same_dir / "video.mp4"
                viz.write_video(str(same_vid), np.full((4, 64, 64, 3), 40, np.uint8), crf=0)
                (same_dir / "record.json").write_text(json.dumps({
                    "job": {"id": "same_imp", "kind": "import", "path": str(same_vid)},
                    "canvas": [64, 64, 4], "status": "done",
                }))
                obs_same = chains.looked("same_imp", str(cand), [mask], "remove", "box")["observations"]
                self.assertEqual(obs_same["provenance"]["source_input"], "source_video")
                self.assertTrue(observations.provenance_matches(
                    obs_same, **{**kw, "source": "same_imp", "source_video": str(same_vid)}))

                # 8. Actor-supplied path is never followed; corrupt or mismatched record fails closed.
                self.assertEqual(observations.resolve_source_input(str(orig)), ("source_video", None))
                rec_path.write_text("{bad json")
                self.assertEqual(observations.resolve_source_input("imp_src", str(src_copy)), ("unavailable", None))
                self.assertFalse(observations.provenance_matches(obs_live, **kw))
                rec_path.write_text(json.dumps({"job": {"id": "other_id", "kind": "import", "path": str(orig)}}))
                self.assertEqual(observations.resolve_source_input("imp_src", str(src_copy)), ("unavailable", None))
                self.assertFalse(observations.provenance_matches(obs_live, **kw))


if __name__ == "__main__":
    unittest.main()
