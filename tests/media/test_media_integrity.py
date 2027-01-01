# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Media integrity regression tests (Section 7):
- saved-mask composite overwrite protection and single-decode donor timing/geometry validation;
- check_seams and finish_edit working-grid validation with zero writes on refusal;
- zero-threshold counting for cut, halo, margin, excess, and finish_edit.

    python -m unittest tests.media.test_media_integrity
"""
from fractions import Fraction
import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

import av
import numpy as np
import torch

from freedirector.vision import seams
from freedirector.codecs import viz
from freedirector.harness import ToolError, call, client
import freedirector.harness.composition.layertools as LT

H, W, N, LAT = 128, 192, 22, 7


def _write_mp4(path, frames, *, fps=24, time_base=Fraction(1, 24000), start_pts=0, last_duration=None):
    """Write an MP4 with explicit frame rate, optional start offset, or extended final frame duration."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n, h, w, _ = frames.shape
    step = int(Fraction(1, fps) / time_base)
    with av.open(path, "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.time_base = time_base
        stream.options = {"crf": "0", "preset": "ultrafast"}
        for i, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = start_pts + i * step
            frame.time_base = time_base
            for pkt in stream.encode(frame):
                if last_duration is not None and i == n - 1:
                    pkt.duration = int(last_duration / time_base)
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    if last_duration is not None:
        # Remux with an explicit final packet duration so container stream.duration reflects it cleanly.
        tmp = path + ".remux.mp4"
        with av.open(path) as inp, av.open(tmp, "w") as out:
            in_s = inp.streams.video[0]
            out_s = out.add_stream_from_template(in_s)
            packets = list(inp.demux(in_s))
            data = [p for p in packets if p.dts is not None]
            for idx, pkt in enumerate(data):
                pkt.stream = out_s
                if idx == len(data) - 1:
                    pkt.duration = int(last_duration / pkt.time_base)
                out.mux(pkt)
        os.replace(tmp, path)
    return path


def _flat(level=100, *, n=N, h=H, w=W):
    return np.full((n, h, w, 3), level, dtype=np.uint8)


class _HarnessTempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.jobs = os.path.join(self.root, "jobs")
        self.out = os.path.join(self.root, "harness")
        os.makedirs(self.jobs, exist_ok=True)
        os.makedirs(self.out, exist_ok=True)
        self.p_jobs = mock.patch.object(client, "JOBS", self.jobs)
        self.p_out = mock.patch.object(client, "OUT", self.out)
        self.p_jobs.start()
        self.p_out.start()

    def tearDown(self):
        self.p_out.stop()
        self.p_jobs.stop()
        self.tmp.cleanup()

    def make_job(self, name, frames, rec=None, *, mp4_kw=None):
        folder = os.path.join(self.jobs, name)
        os.makedirs(folder, exist_ok=True)
        vpath = os.path.join(folder, "video.mp4")
        if mp4_kw:
            _write_mp4(vpath, frames, **mp4_kw)
        else:
            viz.write_video(vpath, frames, crf=0)
        n, h, w = frames.shape[:3]
        record = rec if rec is not None else {
            "job": {"id": name, "kind": "import", "path": vpath},
            "canvas": [w, h, n],
        }
        with open(os.path.join(folder, "record.json"), "w") as f:
            json.dump(record, f)
        return vpath


class TestSavedMaskComposite(_HarnessTempCase):
    def setUp(self):
        super().setUp()
        self.h, self.w, self.n = 64, 96, 22
        self.orig = _flat(60, n=self.n, h=self.h, w=self.w)
        self.orig_video = self.make_job("orig", self.orig)
        self.donor = _flat(60, n=self.n, h=self.h, w=self.w)
        self.donor[:, 16:48, 24:72] = 210
        self.donor_path = os.path.join(self.root, "donor.mp4")
        viz.write_video(self.donor_path, self.donor, crf=0)
        self.mask_path = os.path.join(self.root, "saved.npz")
        sel = np.zeros((self.n, self.h, self.w), dtype=bool)
        sel[:, 16:48, 24:72] = True
        np.savez_compressed(self.mask_path, hole=sel)

    def _read_bytes(self, path):
        with open(path, "rb") as f:
            return f.read()

    def _harness_files(self):
        found = set()
        for dirpath, _, filenames in os.walk(self.out):
            for fn in filenames:
                found.add(os.path.relpath(os.path.join(dirpath, fn), self.out))
        return found

    def test_refuses_overwriting_managed_original_and_managed_edited(self):
        before_orig = self._read_bytes(self.orig_video)
        orig_sym = os.path.join(self.root, "orig_sym.mp4")
        os.symlink(self.orig_video, orig_sym)
        orig_hard = os.path.join(self.root, "orig_hard.mp4")
        os.link(self.orig_video, orig_hard)
        for label, target in (("direct", self.orig_video), ("symlink", orig_sym), ("hardlink", orig_hard)):
            with self.subTest(original_alias=label):
                with mock.patch.object(LT, "_whole", side_effect=AssertionError("must not track")):
                    with self.assertRaises(ToolError):
                        call("composite", {
                            "original": "orig",
                            "edited": self.donor_path,
                            "masks": self.mask_path,
                            "out": target,
                        })
                self.assertEqual(self._read_bytes(self.orig_video), before_orig)
                self.assertEqual(self._harness_files(), set())

        ed_video = self.make_job("edjob", self.donor)
        before_ed = self._read_bytes(ed_video)
        ed_sym = os.path.join(self.root, "ed_sym.mp4")
        os.symlink(ed_video, ed_sym)
        ed_hard = os.path.join(self.root, "ed_hard.mp4")
        os.link(ed_video, ed_hard)
        for label, target in (("direct", ed_video), ("symlink", ed_sym), ("hardlink", ed_hard)):
            with self.subTest(edited_alias=label):
                with self.assertRaises(ToolError):
                    call("composite", {
                        "original": "orig",
                        "edited": "edjob",
                        "masks": self.mask_path,
                        "out": target,
                    })
                self.assertEqual(self._read_bytes(ed_video), before_ed)
                self.assertEqual(self._harness_files(), set())

    def test_preserves_distinct_existing_destination_and_external_overwrite(self):
        # Not-yet-created destination
        fresh = os.path.join(self.root, "fresh_out.mp4")
        self.assertFalse(os.path.exists(fresh))
        res_fresh = call("composite", {
            "original": "orig",
            "edited": self.donor_path,
            "masks": self.mask_path,
            "out": fresh,
        })
        self.assertEqual(res_fresh["video"], fresh)
        self.assertEqual(len(viz.read_video(fresh)), self.n)

        # Distinct pre-existing destination
        other = os.path.join(self.root, "existing_out.mp4")
        with open(other, "wb") as f:
            f.write(b"stale")
        res = call("composite", {
            "original": "orig",
            "edited": self.donor_path,
            "masks": self.mask_path,
            "out": other,
        })
        self.assertEqual(res["video"], other)
        self.assertEqual(len(viz.read_video(other)), self.n)

        # All three external edited path forms (bare relative, ./relative, absolute) overwrite with real writes
        ext_dir = os.path.join(self.root, "ext_cwd")
        os.makedirs(ext_dir, exist_ok=True)
        prev_cwd = os.getcwd()
        try:
            os.chdir(ext_dir)
            for label, fname, edited_arg in (
                ("bare_relative", "sample-2.mp4", "sample-2.mp4"),
                ("dot_relative", "sample-dot.mp4", "./sample-dot.mp4"),
                ("absolute", "sample-abs.mp4", os.path.join(ext_dir, "sample-abs.mp4")),
            ):
                with self.subTest(external_form=label):
                    abs_target = os.path.join(ext_dir, fname)
                    viz.write_video(abs_target, self.donor, crf=0)
                    before_bytes = self._read_bytes(abs_target)
                    res_ext = call("composite", {
                        "original": "orig",
                        "edited": edited_arg,
                        "masks": self.mask_path,
                        "out": abs_target,
                    })
                    self.assertEqual(res_ext["video"], abs_target)
                    written = viz.read_video(abs_target)
                    self.assertEqual(written.shape, (self.n, self.h, self.w, 3))
                    self.assertNotEqual(self._read_bytes(abs_target), before_bytes)
        finally:
            os.chdir(prev_cwd)

    def test_rejects_truncated_managed_original_and_preserves_longer_original_and_import_tail(self):
        full_n = 56
        short_n = 54
        full_mask_path = os.path.join(self.root, "saved56.npz")
        sel56 = np.zeros((full_n, self.h, self.w), dtype=bool)
        sel56[:, 16:48, 24:72] = True
        np.savez_compressed(full_mask_path, hole=sel56, cutout_source="trunc_orig")

        # Truncated managed original: recorded canvas says 56 frames, video.mp4 only has 54
        self.make_job(
            "trunc_orig",
            _flat(60, n=short_n, h=self.h, w=self.w),
            rec={"job": {"id": "trunc_orig", "kind": "generate", "prompt": "scene"},
                 "canvas": [self.w, self.h, full_n]},
        )
        full_donor = _flat(60, n=full_n, h=self.h, w=self.w)
        full_donor[:, 16:48, 24:72] = 210
        full_donor_path = _write_mp4(os.path.join(self.root, "donor56.mp4"), full_donor, fps=24)
        short_donor_path = _write_mp4(os.path.join(self.root, "donor54.mp4"), full_donor[:short_n], fps=24)

        for label, dpath, subjects in (
            ("full_donor", full_donor_path, None),
            ("short_donor", short_donor_path, None),
            ("mixed_short_take_edit", short_donor_path, [{"take_edit": ["prop"], "at": [[0.5, 0.5, 10 / 24]]}]),
        ):
            with self.subTest(truncated=label):
                out = os.path.join(self.root, f"trunc_out_{label}.mp4")
                payload = {
                    "original": "trunc_orig",
                    "edited": dpath,
                    "masks": full_mask_path,
                    "out": out,
                }
                if subjects is not None:
                    payload["subjects"] = subjects
                with mock.patch.object(LT, "_whole", side_effect=AssertionError("must not track truncated original")):
                    with self.assertRaises(ToolError):
                        call("composite", payload)
                self.assertFalse(os.path.exists(out))
                self.assertEqual(self._harness_files(), set())

        # Usable longer managed original (60-frame video.mp4 on 56-frame record) still succeeds and writes 56 frames
        long_mask_path = os.path.join(self.root, "saved56_long.npz")
        np.savez_compressed(long_mask_path, hole=sel56, cutout_source="long_orig")
        self.make_job(
            "long_orig",
            _flat(60, n=full_n + 4, h=self.h, w=self.w),
            rec={"job": {"id": "long_orig", "kind": "generate", "prompt": "scene"},
                 "canvas": [self.w, self.h, full_n]},
        )
        out_long = os.path.join(self.root, "long_orig_out.mp4")
        res_long = call("composite", {
            "original": "long_orig", "edited": full_donor_path, "masks": long_mask_path, "out": out_long,
        })
        self.assertEqual(res_long["frames"], full_n)
        self.assertEqual(len(viz.read_video(out_long)), full_n)

        # Legitimate import with tail (54-frame source clip imported onto 56-frame working canvas) still succeeds
        src_clip = _write_mp4(os.path.join(self.root, "tail_src.mp4"), _flat(60, n=short_n, h=self.h, w=self.w), fps=24)
        tail_mask_path = os.path.join(self.root, "saved56_tail.npz")
        np.savez_compressed(tail_mask_path, hole=sel56, cutout_source="tail_imp")
        self.make_job(
            "tail_imp",
            _flat(60, n=full_n, h=self.h, w=self.w),
            rec={"job": {"id": "tail_imp", "kind": "import", "path": src_clip},
                 "canvas": [self.w, self.h, full_n], "tail_frames": 2},
        )
        out_tail = os.path.join(self.root, "tail_imp_out.mp4")
        res_tail = call("composite", {
            "original": "tail_imp", "edited": full_donor_path, "masks": tail_mask_path, "out": out_tail,
        })
        self.assertEqual(res_tail["frames"], full_n)
        self.assertEqual(len(viz.read_video(out_tail)), full_n)

    def test_rejects_bad_saved_mask_donors_before_tracking_cache_or_write(self):
        cases = {
            "short": (_flat(90, n=self.n - 1, h=self.h, w=self.w), {}),
            "wrong_size": (_flat(90, n=self.n, h=self.h, w=self.w + 32), {}),
            "slow_12fps": (_flat(90, n=self.n, h=self.h, w=self.w), {"fps": 12}),
            "fast_30fps": (_flat(90, n=self.n, h=self.h, w=self.w), {"fps": 30}),
            "late_start": (_flat(90, n=self.n, h=self.h, w=self.w), {"start_pts": 1000}),
            "extended_last": (_flat(90, n=self.n, h=self.h, w=self.w), {"last_duration": Fraction(3, 24)}),
        }
        for name, (arr, kw) in cases.items():
            with self.subTest(case=name):
                bad = _write_mp4(os.path.join(self.root, f"bad_{name}.mp4"), arr, **kw)
                out = os.path.join(self.root, f"out_{name}.mp4")
                with mock.patch.object(LT, "_whole", side_effect=AssertionError("must not track")):
                    with self.assertRaises(ToolError):
                        call("composite", {
                            "original": "orig",
                            "edited": bad,
                            "masks": self.mask_path,
                            "out": out,
                        })
                self.assertFalse(os.path.exists(out))
                self.assertEqual(self._harness_files(), set())

    def test_accepts_legal_longer_donor_for_saved_mask_only(self):
        longer = _flat(60, n=self.n + 4, h=self.h, w=self.w)
        longer[:, 16:48, 24:72] = 200
        long_path = _write_mp4(os.path.join(self.root, "longer.mp4"), longer, fps=24)
        out = os.path.join(self.root, "longer_out.mp4")
        opens = []
        real_open = av.open

        def count_open(path, *a, **kw):
            if os.path.realpath(str(path)) == os.path.realpath(long_path):
                opens.append(path)
            return real_open(path, *a, **kw)

        with mock.patch.object(av, "open", side_effect=count_open):
            res = call("composite", {
                "original": "orig",
                "edited": long_path,
                "masks": self.mask_path,
                "out": out,
            })
        self.assertEqual(len(opens), 1)
        self.assertEqual(res["frames"], self.n)
        out_frames = viz.read_video(out)
        self.assertEqual(out_frames.shape, (self.n, self.h, self.w, 3))
        self.assertGreater(float(out_frames[:, 24:40, 36:60].mean()), 150.0)

    def test_mixed_masks_and_take_edit_preserves_full_longer_donor_and_refuses_retimed(self):
        from freedirector.vision import regions

        longer = _flat(60, n=self.n + 4, h=self.h, w=self.w)
        longer[:, 16:48, 24:72] = 200
        long_path = _write_mp4(os.path.join(self.root, "longer_te.mp4"), longer, fps=24)
        observed = []

        def fake_track_masks(per, frames, query, opts, at=0):
            observed.append((len(frames), at))
            m = np.zeros(frames.shape[:3], dtype=bool)
            m[:, 8:20, 8:20] = True
            return m

        def fake_frame_masks(per, frame, opts):
            return np.zeros(frame.shape[:2], dtype=bool), []

        out = os.path.join(self.root, "mixed_ok.mp4")
        opens = []
        real_open = av.open

        def count_open(path, *a, **kw):
            if os.path.realpath(str(path)) == os.path.realpath(long_path):
                opens.append(path)
            return real_open(path, *a, **kw)

        late_pin = [[0.5, 0.5, (self.n + 3) / 24]]
        with mock.patch.object(LT.T, "_perception", return_value=object()), \
             mock.patch.object(regions, "track_masks", side_effect=fake_track_masks), \
             mock.patch.object(regions, "frame_masks", side_effect=fake_frame_masks), \
             mock.patch.object(av, "open", side_effect=count_open):
            res = call("composite", {
                "original": "orig",
                "edited": long_path,
                "masks": self.mask_path,
                "subjects": [{"take_edit": ["prop"], "at": late_pin}],
                "out": out,
            })
        self.assertEqual(res["frames"], self.n)
        self.assertEqual(observed, [(self.n + 4, self.n + 3)])
        # Single decode of the longer donor.
        self.assertEqual(len(opens), 1)

        # Retimed 26-frame donor must fail BEFORE _whole / tracker or cache/output writes.
        slow_long = _write_mp4(os.path.join(self.root, "slow_long.mp4"), longer, fps=12)
        out_bad = os.path.join(self.root, "mixed_bad.mp4")
        before_files = self._harness_files()
        with mock.patch.object(LT.T, "_perception", side_effect=AssertionError("must not track retimed donor")), \
             mock.patch.object(regions, "track_masks", side_effect=AssertionError("must not track retimed donor")):
            with self.assertRaises(ToolError):
                call("composite", {
                    "original": "orig",
                    "edited": slow_long,
                    "masks": self.mask_path,
                    "subjects": [{"take_edit": ["prop"], "at": late_pin}],
                    "out": out_bad,
                })
        self.assertFalse(os.path.exists(out_bad))
        self.assertEqual(self._harness_files(), before_files)

    def test_missing_dir_detour_hardlink_collision_refused_before_side_effects(self):
        ed_video = self.make_job("ed_managed", self.donor)
        dest = os.path.join(self.root, "detour_dest")
        existing = os.path.join(dest, "existing")
        os.makedirs(existing, exist_ok=True)
        alias_orig = os.path.join(dest, "alias_orig.mp4")
        alias_ed = os.path.join(dest, "alias_ed.mp4")
        sym_hl = os.path.join(dest, "sym_hl.mp4")
        os.link(self.orig_video, alias_orig)
        os.link(ed_video, alias_ed)
        os.symlink(alias_orig, sym_hl)

        orig_bytes = self._read_bytes(self.orig_video)
        ed_bytes = self._read_bytes(ed_video)
        newpart = os.path.join(dest, "newpart")
        deep = os.path.join(dest, "deep_a", "deep_b")

        # Direct _same_output checks (pure read-only)
        self.assertTrue(LT._same_output(os.path.join(newpart, "..", "alias_orig.mp4"), self.orig_video))
        self.assertTrue(LT._same_output(os.path.join(existing, "..", "alias_orig.mp4"), self.orig_video))
        self.assertTrue(LT._same_output(os.path.join(deep, "..", "..", "alias_ed.mp4"), ed_video))
        self.assertTrue(LT._same_output(os.path.join(newpart, "..", "sym_hl.mp4"), self.orig_video))
        self.assertFalse(LT._same_output(os.path.join(newpart, "..", "distinct.mp4"), self.orig_video))
        self.assertFalse(os.path.exists(newpart))
        self.assertFalse(os.path.exists(os.path.join(dest, "deep_a")))

        # End-to-end composite refusals before decode, tracking, cache, directory creation, or write
        before_files = self._harness_files()
        for label, edited_arg, out_path, missing_dir in (
            ("missing_dir_orig", self.donor_path, os.path.join(newpart, "..", "alias_orig.mp4"), newpart),
            ("existing_dir_orig", self.donor_path, os.path.join(existing, "..", "alias_orig.mp4"), None),
            ("missing_dir_sym_hl_orig", self.donor_path, os.path.join(newpart, "..", "sym_hl.mp4"), newpart),
            ("missing_dir_managed_edited", "ed_managed", os.path.join(deep, "..", "..", "alias_ed.mp4"),
             os.path.join(dest, "deep_a")),
            ("existing_dir_managed_edited", "ed_managed", os.path.join(existing, "..", "alias_ed.mp4"), None),
        ):
            with self.subTest(collision=label):
                with mock.patch.object(av, "open", side_effect=AssertionError("must not decode on collision")), \
                     mock.patch.object(LT, "_whole", side_effect=AssertionError("must not track on collision")):
                    with self.assertRaises(ToolError):
                        call("composite", {
                            "original": "orig",
                            "edited": edited_arg,
                            "masks": self.mask_path,
                            "out": out_path,
                        })
                if missing_dir is not None:
                    self.assertFalse(os.path.exists(missing_dir))
                self.assertEqual(self._read_bytes(self.orig_video), orig_bytes)
                self.assertEqual(self._read_bytes(ed_video), ed_bytes)
                self.assertEqual(self._harness_files(), before_files)

        # Positive neighbor: missing-dir detour to a distinct file succeeds and leaves managed videos intact
        ok_out = os.path.join(dest, "okpart", "..", "distinct_out.mp4")
        res = call("composite", {
            "original": "orig",
            "edited": "ed_managed",
            "masks": self.mask_path,
            "out": ok_out,
        })
        self.assertEqual(res["frames"], self.n)
        self.assertEqual(len(viz.read_video(os.path.join(dest, "distinct_out.mp4"))), self.n)
        self.assertEqual(self._read_bytes(self.orig_video), orig_bytes)
        self.assertEqual(self._read_bytes(ed_video), ed_bytes)

    def test_mp4_suffixed_original_job_id_protected_in_both_composite_guards(self):
        import_src = os.path.join(self.root, "import_source.mp4")
        viz.write_video(import_src, self.orig, crf=0)
        base_video = os.path.join(self.root, "prior_base.mp4")
        base_frames = self.orig.copy()
        base_frames[:, 0:8, 0:12] = 140
        viz.write_video(base_video, base_frames, crf=0)

        sel = np.zeros((self.n, self.h, self.w), dtype=bool)
        sel[:, 16:48, 24:72] = True
        track_path = os.path.join(self.root, "measured_track.npz")
        np.savez_compressed(
            track_path,
            bits=np.packbits(sel, axis=-1),
            shape=np.array(sel.shape, dtype=np.int64),
        )

        # Ensure no bare external file matching the .mp4-suffixed job ID exists in cwd
        self.assertFalse(os.path.exists("cove.mp4"))

        for jid in ("cove.mp4", "cove.v2"):
            rec = {
                "job": {"id": jid, "kind": "import", "path": import_src, "prompt": "plain scene"},
                "canvas": [self.w, self.h, self.n],
            }
            orig_video = self.make_job(jid, self.orig, rec=rec)
            orig_stat = os.stat(orig_video)
            orig_id = (orig_stat.st_dev, orig_stat.st_ino)
            orig_bytes = self._read_bytes(orig_video)

            alias_dir = os.path.join(self.root, f"aliases_{jid}")
            os.makedirs(alias_dir, exist_ok=True)
            hard_alias = os.path.join(alias_dir, "hard.mp4")
            sym_alias = os.path.join(alias_dir, "sym.mp4")
            os.link(orig_video, hard_alias)
            os.symlink(orig_video, sym_alias)
            missing_dir = os.path.join(alias_dir, "absent")
            detour_hard = os.path.join(missing_dir, "..", "hard.mp4")

            modes = (
                ("saved", {"original": jid, "edited": self.donor_path, "masks": self.mask_path}),
                ("base", {"original": jid, "edited": self.donor_path, "masks": self.mask_path,
                          "base_video": base_video}),
                ("tracks", {"original": jid, "edited": self.donor_path, "tracks": {"take": track_path}}),
            )

            # Dry run remains allowed
            dry = call("composite", {**modes[0][1], "out": orig_video}, dry_run=True)
            self.assertTrue(dry["dry_run"])

            for mode_name, base_args in modes:
                for kind, target in (
                    ("direct", orig_video),
                    ("hard", hard_alias),
                    ("symlink", sym_alias),
                    ("detour", detour_hard),
                ):
                    with self.subTest(job=jid, mode=mode_name, collision=kind):
                        opens = []
                        real_open = av.open

                        def counting_open(*a, **kw):
                            opens.append(a[0] if a else None)
                            return real_open(*a, **kw)

                        with mock.patch.object(av, "open", side_effect=counting_open):
                            with self.assertRaises(ToolError):
                                call("composite", {**base_args, "out": target})
                        if mode_name == "saved":
                            self.assertEqual(opens, [])
                        self.assertFalse(os.path.exists(missing_dir))
                        st = os.stat(orig_video)
                        self.assertEqual((st.st_dev, st.st_ino), orig_id)
                        self.assertEqual(self._read_bytes(orig_video), orig_bytes)

                with self.subTest(job=jid, mode=mode_name, control="distinct"):
                    distinct = os.path.join(alias_dir, f"distinct_{mode_name}.mp4")
                    res = call("composite", {**base_args, "out": distinct})
                    self.assertEqual(res["frames"], self.n)
                    written = viz.read_video(distinct)
                    self.assertEqual(written.shape, (self.n, self.h, self.w, 3))
                    self.assertGreater(float(written[:, 24:40, 36:60].mean()), 150.0)
                    st = os.stat(orig_video)
                    self.assertEqual((st.st_dev, st.st_ino), orig_id)
                    self.assertEqual(self._read_bytes(orig_video), orig_bytes)

        # Bare external edited overwrite still works with a .mp4-suffixed original job ID
        ext_cwd = os.path.join(self.root, "bare_ext_cwd")
        os.makedirs(ext_cwd, exist_ok=True)
        cove_video = os.path.join(client.job_dir("cove.mp4"), "video.mp4")
        cove_bytes = self._read_bytes(cove_video)
        prev_cwd = os.getcwd()
        try:
            os.chdir(ext_cwd)
            ext_target = os.path.join(ext_cwd, "ext_donor.mp4")
            viz.write_video(ext_target, self.donor, crf=0)
            before_ext = self._read_bytes(ext_target)
            res = call("composite", {
                "original": "cove.mp4",
                "edited": "ext_donor.mp4",
                "masks": self.mask_path,
                "out": ext_target,
            })
            self.assertEqual(res["frames"], self.n)
            self.assertNotEqual(self._read_bytes(ext_target), before_ext)
            self.assertEqual(self._read_bytes(cove_video), cove_bytes)
        finally:
            os.chdir(prev_cwd)

    def test_mp4_suffixed_original_protects_actual_import_and_managed_copy(self):
        scratch_cwd = os.path.join(self.root, "coincident_cwd")
        os.makedirs(scratch_cwd, exist_ok=True)
        jid = "harbor-07.mp4"
        import_src = os.path.join(scratch_cwd, jid)
        viz.write_video(import_src, self.orig, crf=0)
        import_bytes = self._read_bytes(import_src)
        import_sha = hashlib.sha256(import_bytes).hexdigest()
        import_stat = os.stat(import_src)
        import_id = (import_stat.st_dev, import_stat.st_ino)

        dry_imp = call("import_video", {
            "path": import_src,
            "prompt": "plain scene",
            "id": jid,
            "width": self.w,
            "height": self.h,
            "frames": self.n,
            "input_sha256": import_sha,
        }, dry_run=True)
        rec = {"job": dry_imp["submit"], "canvas": [self.w, self.h, self.n]}
        managed_video = self.make_job(jid, self.orig, rec=rec)
        self.assertFalse(os.path.samefile(import_src, managed_video))
        managed_bytes = self._read_bytes(managed_video)
        managed_stat = os.stat(managed_video)
        managed_id = (managed_stat.st_dev, managed_stat.st_ino)

        base_video = os.path.join(self.root, "coincident_base.mp4")
        base_frames = self.orig.copy()
        base_frames[:, 0:8, 0:12] = 140
        viz.write_video(base_video, base_frames, crf=0)

        sel = np.zeros((self.n, self.h, self.w), dtype=bool)
        sel[:, 16:48, 24:72] = True
        track_path = os.path.join(self.root, "coincident_track.npz")
        np.savez_compressed(
            track_path,
            bits=np.packbits(sel, axis=-1),
            shape=np.array(sel.shape, dtype=np.int64),
        )

        import_hard = os.path.join(scratch_cwd, "import_hard.mp4")
        import_sym = os.path.join(scratch_cwd, "import_sym.mp4")
        os.link(import_src, import_hard)
        os.symlink(import_src, import_sym)
        absent_imp = os.path.join(scratch_cwd, "absent_imp")
        import_detour = os.path.join(absent_imp, "..", "import_hard.mp4")

        managed_hard = os.path.join(scratch_cwd, "managed_hard.mp4")
        os.link(managed_video, managed_hard)
        absent_mgr = os.path.join(scratch_cwd, "absent_mgr")
        managed_detour = os.path.join(absent_mgr, "..", "managed_hard.mp4")

        modes = (
            ("saved", {"original": jid, "edited": self.donor_path, "masks": self.mask_path}),
            ("base", {"original": jid, "edited": self.donor_path, "masks": self.mask_path,
                      "base_video": base_video}),
            ("tracks", {"original": jid, "edited": self.donor_path, "tracks": {"take": track_path}}),
        )

        def assert_both_intact():
            st_imp = os.stat(import_src)
            self.assertEqual((st_imp.st_dev, st_imp.st_ino), import_id)
            cur_imp = self._read_bytes(import_src)
            self.assertEqual(cur_imp, import_bytes)
            self.assertEqual(hashlib.sha256(cur_imp).hexdigest(), rec["job"]["input_sha256"])
            st_mgr = os.stat(managed_video)
            self.assertEqual((st_mgr.st_dev, st_mgr.st_ino), managed_id)
            self.assertEqual(self._read_bytes(managed_video), managed_bytes)

        prev_cwd = os.getcwd()
        try:
            os.chdir(scratch_cwd)

            # Dry runs remain allowed for both original identities
            for target in (import_src, managed_video):
                self.assertTrue(call("composite", {**modes[0][1], "out": target}, dry_run=True)["dry_run"])

            for mode_name, base_args in modes:
                for label, target, missing_dir in (
                    ("import_direct", import_src, None),
                    ("import_relative", jid, None),
                    ("import_dot_relative", os.path.join(".", jid), None),
                    ("import_hard", import_hard, None),
                    ("import_symlink", import_sym, None),
                    ("import_detour", import_detour, absent_imp),
                    ("managed_direct", managed_video, None),
                    ("managed_hard", managed_hard, None),
                    ("managed_detour", managed_detour, absent_mgr),
                ):
                    with self.subTest(mode=mode_name, collision=label):
                        opens = []
                        real_open = av.open

                        def counting_open(*a, **kw):
                            opens.append(a[0] if a else None)
                            return real_open(*a, **kw)

                        with mock.patch.object(av, "open", side_effect=counting_open):
                            with self.assertRaises(ToolError):
                                call("composite", {**base_args, "out": target})
                        if mode_name == "saved":
                            self.assertEqual(opens, [])
                        if missing_dir is not None:
                            self.assertFalse(os.path.exists(missing_dir))
                        assert_both_intact()

                with self.subTest(mode=mode_name, control="distinct"):
                    distinct = os.path.join(scratch_cwd, f"distinct_{mode_name}.mp4")
                    res = call("composite", {**base_args, "out": distinct})
                    self.assertEqual(res["frames"], self.n)
                    written = viz.read_video(distinct)
                    self.assertEqual(written.shape, (self.n, self.h, self.w, 3))
                    self.assertGreater(float(written[:, 24:40, 36:60].mean()), 150.0)
                    assert_both_intact()

            # Permitted external edited overwrites remain allowed on saved-mask mode
            for edited_arg in ("donor_ext.mp4", os.path.join(scratch_cwd, "donor_ext.mp4")):
                with self.subTest(external_edited_overwrite=edited_arg):
                    ext_target = os.path.join(scratch_cwd, "donor_ext.mp4")
                    viz.write_video(ext_target, self.donor, crf=0)
                    before_ext = self._read_bytes(ext_target)
                    res = call("composite", {
                        "original": jid,
                        "edited": edited_arg,
                        "masks": self.mask_path,
                        "out": ext_target,
                    })
                    self.assertEqual(res["frames"], self.n)
                    self.assertNotEqual(self._read_bytes(ext_target), before_ext)
                    assert_both_intact()

            # Normal job ID does not check identical original spellings twice
            seen = []
            real_same = LT._same_output

            def spy_same(dst, src):
                seen.append(src)
                return real_same(dst, src)

            normal_out = os.path.join(scratch_cwd, "normal_distinct.mp4")
            with mock.patch.object(LT, "_same_output", side_effect=spy_same):
                res = call("composite", {
                    "original": "orig",
                    "edited": self.donor_path,
                    "masks": self.mask_path,
                    "out": normal_out,
                })
            self.assertEqual(res["frames"], self.n)
            self.assertEqual(seen, [self.orig_video])
        finally:
            os.chdir(prev_cwd)


class TestSeamAndFinishGrid(_HarnessTempCase):
    def setUp(self):
        super().setUp()
        self.box = {"box": [64 / W, 32 / H, 128 / W, 96 / H], "feather": 1}
        self.src_frames = _flat(100)
        self.make_job("src", self.src_frames)
        self.good_edit = _flat(100)
        self.good_edit[:, 32:96, 64:128] = 220
        self.make_repair("rep", self.good_edit)

    def make_repair(self, name, frames, source="src", *, canvas=None, mp4_kw=None):
        rec = {"job": {"id": name, "kind": "repair", "source": source, "start": 5, "mask": dict(self.box)}}
        if canvas is not None:
            rec["canvas"] = list(canvas)
        return self.make_job(name, frames, rec=rec, mp4_kw=mp4_kw)

    def _harness_files(self):
        found = set()
        for dirpath, _, filenames in os.walk(self.out):
            for fn in filenames:
                found.add(os.path.relpath(os.path.join(dirpath, fn), self.out))
        return found

    def test_check_seams_and_finish_edit_refuse_bad_known_jobs_with_zero_writes(self):
        bad_cases = {
            "short": (_flat(120, n=N - 1), {}),
            "long": (_flat(120, n=N + 1), {}),
            "slow": (_flat(120, n=N), {"fps": 12}),
            "fast": (_flat(120, n=N), {"fps": 30}),
            "extended_last": (_flat(120, n=N), {"last_duration": Fraction(3, 24)}),
            "wrong_size": (_flat(120, n=N, h=H, w=W + 32), {}),
        }
        for name, (arr, kw) in bad_cases.items():
            with self.subTest(bad_edited=name):
                self.make_repair(f"bad_ed_{name}", arr, mp4_kw=kw)
                with self.assertRaises(ToolError):
                    call("check_seams", {"edited": f"bad_ed_{name}"})
                self.assertEqual(self._harness_files(), set())
                with mock.patch("freedirector.harness.tools._resolve", side_effect=AssertionError("must not resolve")):
                    with self.assertRaises(ToolError):
                        call("finish_edit", {"edited": f"bad_ed_{name}", "query": "box"})
                self.assertEqual(self._harness_files(), set())

        for name, (arr, kw) in list(bad_cases.items())[:4]:
            with self.subTest(bad_original_job=name):
                self.make_job(f"bad_orig_{name}", arr,
                              rec={"job": {"id": f"bad_orig_{name}", "kind": "import"}, "canvas": [W, H, N]},
                              mp4_kw=kw)
                with self.assertRaises(ToolError):
                    call("check_seams", {"edited": "rep", "original": f"bad_orig_{name}"})
                self.assertEqual(self._harness_files(), set())
                with self.assertRaises(ToolError):
                    call("finish_edit", {"edited": "rep", "original": f"bad_orig_{name}"})
                self.assertEqual(self._harness_files(), set())

    def test_external_original_allows_valid_longer_prefix_and_rejects_bad_external(self):
        ext_long = _write_mp4(os.path.join(self.root, "ext_long.mp4"), _flat(100, n=N + 4), fps=24)
        seams_res = call("check_seams", {"edited": "rep", "original": ext_long})
        self.assertGreater(seams_res["seam_cells"], 0)
        fin_res = call("finish_edit", {"edited": "rep", "original": ext_long})
        self.assertEqual(len(viz.read_video(fin_res["video"])), N)

        for label, arr, kw in [
            ("ext_short", _flat(100, n=N - 1), {}),
            ("ext_slow", _flat(100, n=N + 4), {"fps": 12}),
        ]:
            with self.subTest(case=label):
                bad_ext = _write_mp4(os.path.join(self.root, f"{label}.mp4"), arr, **kw)
                with self.assertRaises(ToolError):
                    call("check_seams", {"edited": "rep", "original": bad_ext})
                with self.assertRaises(ToolError):
                    call("finish_edit", {"edited": "rep", "original": bad_ext})

    def test_compare_common_prefix_remains_intact(self):
        longer = _write_mp4(os.path.join(self.root, "cmp_long.mp4"), _flat(100, n=N + 4), fps=24)
        res = call("compare", {"original": "rep", "edited": longer})
        self.assertIn("edited_vs_original", res)


class TestZeroThreshold(_HarnessTempCase):
    def setUp(self):
        super().setUp()
        self.box = {"box": [32 / W, 32 / H, 64 / W, 64 / H], "feather": 1}
        self.base = _flat(40)
        self.make_job("src", self.base)

        # Identical edit (zero difference everywhere).
        self.make_job("equal", self.base, rec={
            "job": {"id": "equal", "kind": "repair", "source": "src", "start": 5, "mask": dict(self.box)},
        })
        # Strong single-cell cut at token cell (1, 1) -> 8 surrounding edge cells have positive cut.
        strong = _flat(40)
        strong[:, 32:64, 32:64] = 245
        self.make_job("strong", strong, rec={
            "job": {"id": "strong", "kind": "repair", "source": "src", "start": 5, "mask": dict(self.box)},
        })
        # Halo-only edit: region slightly lighter with new subject strictly inside the rim.
        halo = _flat(100)
        self.make_job("hsrc", halo)
        halo_ed = _flat(100)
        halo_ed[:, 32:96, 64:128] = 115
        halo_ed[:, 44:84, 76:116] = 220
        self.make_job("halo", halo_ed, rec={
            "job": {"id": "halo", "kind": "repair", "source": "hsrc", "start": 5,
                    "mask": {"box": [64 / W, 32 / H, 128 / W, 96 / H], "feather": 1}},
        })

    def test_hits_margin_and_excess_at_zero_and_positive_thresholds(self):
        score = torch.tensor([[float("nan"), float("inf"), -2.0, 0.0, 0.5, 5.0]])
        edited = torch.tensor([[False, False, False, False, False, False]])
        prev = torch.tensor([[True, False, False, False, False, False]])

        self.assertEqual(seams.hits(score, 0).tolist(), [[False, False, False, False, True, True]])
        self.assertEqual(seams.hits(score, 5.0).tolist(), [[False, False, False, False, False, True]])
        self.assertEqual(seams.margin(score, edited, 0, previous=prev).tolist(),
                         [[True, False, False, False, True, True]])
        self.assertAlmostEqual(seams.excess(score, 0), 5.5, places=5)
        self.assertAlmostEqual(seams.excess(score, 5.0), 0.0, places=5)
        self.assertAlmostEqual(seams.excess(score, 4.0), 1.0, places=5)

    def test_check_seams_zero_threshold_equal_strong_and_halo(self):
        eq = call("check_seams", {"edited": "equal", "threshold": 0})
        self.assertEqual(eq["threshold"], 0)
        self.assertEqual(eq["seam_cells"], 0)
        self.assertEqual(eq["halo_cells"], 0)
        self.assertEqual(eq["seam_excess"], 0.0)
        self.assertIsNone(eq["margin"])

        st = call("check_seams", {"edited": "strong", "threshold": 0})
        self.assertEqual(st["threshold"], 0)
        self.assertGreater(st["seam_cells"], 0)
        self.assertLessEqual(st["seam_cells"], st["edge_cells"])
        self.assertLessEqual(st["seam_cells"] + st["halo_cells"], st["edge_cells"])
        self.assertIsNotNone(st["margin"])
        m = torch.load(st["margin"]["mask"]["file"], weights_only=True)
        want = torch.zeros_like(m)
        want[:, :3, :3] = True
        want[:, 1, 1] = False
        self.assertTrue(torch.equal(m, want))
        self.assertEqual(int(m.sum()), st["seam_cells"])

        ha = call("check_seams", {"edited": "halo", "threshold": 0})
        self.assertEqual(ha["threshold"], 0)
        self.assertEqual(ha["seam_cells"], 0)
        self.assertGreater(ha["halo_cells"], 0)
        self.assertLessEqual(ha["halo_cells"], ha["edge_cells"])
        self.assertIsNone(ha["margin"])

    def test_finish_edit_zero_threshold_counts_only_measured_positive_cuts(self):
        eq = call("finish_edit", {"edited": "equal", "threshold": 0})
        self.assertEqual(eq["seam_cells"], 0)
        self.assertEqual(eq["seam_excess"], 0.0)

        st0 = call("finish_edit", {"edited": "strong", "threshold": 0})
        self.assertLessEqual(st0["seam_cells"], st0["edge_cells"])

        st5 = call("finish_edit", {"edited": "strong", "threshold": 5.0})
        self.assertLessEqual(st5["seam_cells"], st5["edge_cells"])


if __name__ == "__main__":
    unittest.main()
