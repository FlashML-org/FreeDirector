# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Regression tests for Section 6 mask validation:
- recursive resolved zero-feather placement mask validation (plain box 0..1 ordered, core/protect/restore/ops)
- known feature slice, sweep_mask length/radii/active positions & null group preservation
- check_pass preview mirroring validate_material without heavyweight imports or invented lengths
- worker._load_grid rejecting nonfinite floating/complex grids before bool conversion
- layertools._cast_of validating consumed [:n] only with legacy numeric support and single read

    python -m unittest tests.vision.test_mask_validation
"""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from freedirector.vision import maskspec
from freedirector import worker
from freedirector.harness import ToolError, call, client
from freedirector.harness.composition import layertools
from freedirector.harness import registry, schema as S


class MaskAndPlacementValidation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for target, attr, sub in (
            (client, "OUT", "out"),
            (client, "JOBS", "jobs"),
            (client, "QUEUE", "queue"),
            (worker, "JOBS", "jobs"),
        ):
            patch = mock.patch.object(target, attr, str(self.root / sub))
            patch.start()
            self.addCleanup(patch.stop)

        self.canvas = [128, 64, 22]          # 22 frames -> 7 latent slices, 4x8 latent grid
        self._write_record("src", self.canvas)
        self._write_record("edited", self.canvas)
        self._write_record("prior", self.canvas)

        self.box = [0.25, 0.25, 0.75, 0.75]
        self.full = {"box": [0, 0, 1, 1]}
        self.track = [[40, 24, 0.0]] * 22
        self.poses = [{"dst_frame": 1, "src_frame": 1, "center": [40, 24], "donor_center": [40, 24]}]
        self.op = {
            "type": "reference", "donor": "src", "src_frame": 0, "dst_frame": 1,
            "mask": self.full, "donor_mask": self.full, "count": 1, "gain": 1.0,
        }

    def _write_record(self, job_id, canvas):
        folder = Path(client.JOBS) / job_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "record.json").write_text(json.dumps({
            "id": job_id, "canvas": list(canvas), "job": {"id": job_id, "kind": "import"},
        }))

    def test_plain_box_edges_in_maskspec_and_schema(self):
        # Positive controls: full, tiny valid box, rotated shape, union + protect.
        for valid in (
            self.full,
            {"box": [0.02, 0.15, 0.021, 0.151]},
            {"shape": {"box": self.box, "kind": "rectangle", "degrees": 23, "inner": 0.1}},
            {"union": [{"box": self.box}, {"box": [0, 0, 1, 0.1]}], "protect": {"box": [0, 0, 0.1, 0.1]}},
        ):
            with self.subTest(valid=valid):
                self.assertEqual(maskspec.problems(valid), [])
                self.assertEqual(registry.validate(valid, S.MASK), [])

        # Negative controls: negative slice stop, partial negative, over 1, inverted, collapsed, NaN, bool.
        for bad in (
            {"box": [-0.8, 0, -0.45, 1]},
            {"box": [-0.1, 0.2, 0.6, 0.7]},
            {"box": [0, 0, 1.1, 1]},
            {"box": [0.075, 0.1, 0.065, 0.9]},
            {"box": [0.1, 0, 0.1, 1]},
            {"box": [0, float("nan"), 0.5, 1]},
            {"box": [False, 0, 1, 1]},
            {"box": [0, 0, 1, 1], "protect": {"box": [-0.8, 0, -0.45, 1]}},
            {"union": [{"box": self.box}, {"box": [0.2, 0.1, 0.2, 0.7]}]},
        ):
            with self.subTest(bad=bad):
                self.assertTrue(maskspec.problems(bad))

    def test_guarded_region_validates_candidate_and_core_recursively_in_preview_and_live(self):
        # Positive controls on known and unknown (future) sources.
        for spec in (
            self.full,
            {"box": [0.02, 0.15, 0.021, 0.151]},
            {"shape": {"box": self.box, "kind": "rectangle", "degrees": 23, "inner": 0.1}},
            {"union": [{"box": self.box}, {"box": [0, 0, 1, 0.1]}], "protect": {"box": [0, 0, 0.1, 0.1]}},
        ):
            call("guarded_region", {"source": "src", "candidate": spec, "core": {"box": self.box}}, dry_run=True)
            out = call("guarded_region", {"source": "src", "candidate": spec, "core": {"box": self.box}})
            self.assertGreater(out["cells"], 0)
        call("guarded_region", {"source": "future", "candidate": self.full}, dry_run=True)

        # Negative controls refused on dry_run=True AND dry_run=False.
        bad_candidates = [
            {"box": [-0.8, 0, -0.45, 1]},
            {"box": [0.075, 0.1, 0.065, 0.9]},
            {"box": [0.1, 0, 0.1, 1]},
            {"box": [0, 0, 1.1, 1]},
            {"box": [-0.1, 0.2, 0.6, 0.7]},
            {**self.full, "protect": {"box": [-0.8, 0, -0.45, 1]}},
            {"union": [{"box": self.box}, {"box": [0.2, 0.1, 0.2, 0.7]}]},
            {"union": [{"box": self.box, "dilate": -1}]},
            {"union": [{"box": self.box, "scale": 0}]},
            {**self.full, "scale": 2**-130},
            {**self.full, "shift_path": [[1, 0, 0], [0.1, 0.1, 0]]},
            {**self.full, "shape": {"box": self.box, "kind": "ellipse"}},
            {"shape": {"box": [1, 0.2, 0.5, 0.7], "kind": "ellipse"}},
            {**self.full, "feather": 1},
            {"detector": {"query": "face"}},
            {**self.full, "protect": {"detector": {"query": "hand"}}},
        ]
        for spec in bad_candidates:
            for dry in (True, False):
                with self.subTest(spec=spec, dry=dry), self.assertRaises(ToolError):
                    call("guarded_region", {"source": "src", "candidate": spec}, dry_run=dry)

        for dry in (True, False):
            with self.subTest(bad="core", dry=dry), self.assertRaises(ToolError):
                call("guarded_region", {"source": "src", "candidate": self.full,
                                        "core": {"box": [0.2, 0.1, 0.1, 0.5]}}, dry_run=dry)

    def test_warp_entry_and_feature_entry_validate_masks_restore_ops_and_slices(self):
        expr_base = {
            "source": "src", "donor": "src", "start": 6, "mask": self.full,
            "poses": self.poses, "mix": 0.5, "lift": 4.0, "radius": 16.0,
        }
        feat_base = {
            "source": "src", "start": 6, "mask": self.full, "state_ops": [self.op],
        }
        # Positive previews (and Preview model is never touched).
        with mock.patch("freedirector.control.latent_tools.Preview", side_effect=AssertionError("Preview imported in dry_run")):
            call("warp_entry", expr_base, dry_run=True)
            call("feature_entry", feat_base, dry_run=True)
            call("feature_entry", {**feat_base, "source": "future",
                                   "state_ops": [{**self.op, "donor": "future", "dst_frame": 99}]}, dry_run=True)

        bad_masks = [
            {**self.full, "scale": 2**-130},
            {"intersect": [{"box": self.box, "scale": -1}]},
            {"box": [-0.8, 0, -0.45, 1]},
            {**self.full, "feather": 1},
        ]
        for bad in bad_masks:
            for name, base in (("warp_entry", expr_base), ("feature_entry", feat_base)):
                with self.subTest(tool=name, bad=bad), self.assertRaises(ToolError):
                    call(name, {**base, "mask": bad}, dry_run=True)

        # Bad restore mask and restore without parent.
        for name, base in (("warp_entry", expr_base), ("feature_entry", feat_base)):
            with self.assertRaises(ToolError):
                call(name, {**base, "parent": "prior", "restore": {"box": [0.1, 0.1, 0.1, 0.9]}}, dry_run=True)
            with self.assertRaisesRegex(ToolError, "restore requires a parent"):
                call(name, {**base, "restore": self.full}, dry_run=True)

        # Bad op masks and out-of-range known slices on feature_entry.
        for op_patch in (
            {"donor_mask": {"box": [0, 0, 1, 1.1]}},
            {"mask": {**self.full, "scale": 2**-130}},
            {"dst_frame": 7},
            {"src_frame": 7},
        ):
            with self.subTest(op_patch=op_patch), self.assertRaises(ToolError):
                call("feature_entry", {**feat_base, "state_ops": [{**self.op, **op_patch}]}, dry_run=True)

    def test_sweep_mask_checks_length_radii_active_positions_and_preserves_null_groups(self):
        base = {"source": "src", "track": list(self.track), "radii": [12, 6]}
        # Positive controls: valid track, null group (even with out-of-bounds sibling in the same null group), future source.
        call("sweep_mask", base, dry_run=True)
        null_group_track = list(self.track)
        null_group_track[1] = None
        null_group_track[2] = [999, 999, 0.0]     # frames [1,2,3,4] form one latent group -> held by null
        call("sweep_mask", {**base, "track": null_group_track}, dry_run=True)
        out = call("sweep_mask", {**base, "track": null_group_track})
        self.assertGreater(out["cells"], 0)
        call("sweep_mask", {**base, "source": "future"}, dry_run=True)

        # Negative controls: radii, core_radii, length, active coordinates (on dry_run=True AND False).
        for patch in (
            {"radii": [1, -1]},
            {"radii": [0, 5]},
            {"radii": [float("inf"), 5]},
            {"core_radii": [0, 10]},
            {"source": "future", "radii": [1, -1]},
            {"track": self.track[:-1]},
            {"track": [[128, 10, 0.0]] + self.track[1:]},
            {"track": [[-1, 10, 0.0]] + self.track[1:]},
            {"track": [[10, 64, 0.0]] + self.track[1:]},
            {"track": [[10, 10, float("nan")]] + self.track[1:]},
        ):
            with self.subTest(patch=patch), self.assertRaises(ToolError):
                call("sweep_mask", {**base, **patch}, dry_run=True)

    def test_inherited_canvas_in_sweep_mask_and_feature_entry_previews(self):
        # 56-frame 128x96 parent (17 latent slices: 0..16) -> latent_edit child without direct canvas
        self._write_record("parent56", [128, 96, 56])
        child_dir = Path(client.JOBS) / "child56"
        child_dir.mkdir(parents=True, exist_ok=True)
        (child_dir / "record.json").write_text(json.dumps({
            "id": "child56", "job": {"id": "child56", "kind": "latent_edit", "source": "parent56"},
        }))
        # Child with truly missing ancestor must stay deferred on preview
        orphan_dir = Path(client.JOBS) / "orphan_child"
        orphan_dir.mkdir(parents=True, exist_ok=True)
        (orphan_dir / "record.json").write_text(json.dumps({
            "id": "orphan_child", "job": {"id": "orphan_child", "kind": "latent_edit", "source": "missing_parent"},
        }))

        track56 = [[64, 48, 0.0]] * 56
        # Valid controls on inherited child: full 56 items, last valid pixel (127, 95), null-held group
        valid_last = [[127, 95, 0.0]] + track56[1:]
        call("sweep_mask", {"source": "child56", "track": valid_last, "radii": [12, 6]}, dry_run=True)
        null_group = list(track56)
        null_group[1] = None
        null_group[2] = [999, 999, 0.0]
        call("sweep_mask", {"source": "child56", "track": null_group, "radii": [12, 6]}, dry_run=True)
        # Orphan (missing ancestor) stays deferred
        call("sweep_mask", {"source": "orphan_child", "track": track56[:-1], "radii": [12, 6]}, dry_run=True)

        # Invalid controls on inherited child (55 items, active y=96, active x=128) rejected on preview
        for bad_track in (
            track56[:-1],
            [[64, 96, 0.0]] + track56[1:],
            [[128, 48, 0.0]] + track56[1:],
        ):
            with self.subTest(bad_track_len=len(bad_track), first=bad_track[0]), self.assertRaises(ToolError):
                call("sweep_mask", {"source": "child56", "track": bad_track, "radii": [12, 6]}, dry_run=True)

        # feature_entry: 56 frames -> 17 slices (0..16). Last valid index 16 succeeds; 17 fails on child56.
        op_child = {**self.op, "donor": "child56"}
        with mock.patch("freedirector.control.latent_tools.Preview", side_effect=AssertionError("Preview imported in dry_run")):
            call("feature_entry", {
                "source": "child56", "start": 6, "mask": self.full,
                "state_ops": [{**op_child, "src_frame": 16, "dst_frame": 16}],
            }, dry_run=True)
            for bad_slice in ({"src_frame": 17}, {"dst_frame": 17}):
                with self.subTest(bad_slice=bad_slice), self.assertRaises(ToolError):
                    call("feature_entry", {
                        "source": "child56", "start": 6, "mask": self.full,
                        "state_ops": [{**op_child, **bad_slice}],
                    }, dry_run=True)
            # Missing ancestor stays deferred
            call("feature_entry", {
                "source": "orphan_child", "start": 6, "mask": self.full,
                "state_ops": [{**self.op, "donor": "orphan_child", "src_frame": 17, "dst_frame": 17}],
            }, dry_run=True)

    def test_check_pass_preview_mirrors_validate_material_without_heavy_import(self):
        hold = {"name": "ink", "reference": "src"}
        valid = {**hold, "box": self.box}
        track = {**hold, "first": 1, "end": 4, "boxes": [self.box] * 3}

        # Block freedirector.film.criteria import during dry_run to verify no heavyweight preview import.
        with mock.patch.dict(sys.modules, {"freedirector.film.criteria": None}):
            # Positive controls (known and future sources, tiny valid box preserved).
            for retain in (
                [valid],
                [track],
                [{**hold, "first": 20, "boxes": [self.box] * 2}],
                [{**valid, "first": 21, "end": 22, "fraction": 1}],
                [valid, {**track, "name": "chalk"}],
                [{**valid, "box": [0, 0, 0.0003, 0.0003]}],
            ):
                call("check_pass", {"edited": "edited", "retain": retain, "limbs": []}, dry_run=True)
            call("check_pass", {
                "edited": "future",
                "retain": [{"name": "A", "reference": "future2", "boxes": [[0, 0, 0.5, 1]]}],
            }, dry_run=True)

            # Negative controls.
            for bad_retain in (
                [hold],
                [{**track, "box": self.box}],
                [{**track, "boxes": [self.box] * 2}],
                [{**valid, "end": 23}],
                [{**valid, "first": 3, "end": 2}],
                [{**valid, "first": 2, "end": 2}],
                [valid, track],
                [{**valid, "box": [0.6, 0, 0.2, 1]}],
                [{**track, "boxes": [self.box, [0, 0, 1, 0], self.box]}],
                [{**valid, "fraction": 0}],
            ):
                with self.subTest(bad_retain=bad_retain), self.assertRaises(ToolError):
                    call("check_pass", {"edited": "edited", "retain": bad_retain, "limbs": []}, dry_run=True)

    def test_worker_load_grid_rejects_nonfinite_and_preserves_finite_numeric_grids(self):
        shape = (7, 4, 8)
        for key in ("latent_file", "file"):
            for dtype, value in (
                ("bool", True), ("uint8", 255), ("int32", -1), ("float32", 0.5), ("complex64", 1j),
            ):
                arr = np.zeros(shape, dtype=dtype)
                arr[:, 0, 0] = 1
                arr[-1, -1, -1] = value
                path = self.root / f"ok_{key}_{dtype}.npy"
                np.save(path, arr)
                got = worker._load_grid(str(path), shape, key)
                self.assertEqual(got.dtype, torch.bool)
                self.assertTrue(torch.equal(got, torch.from_numpy(arr != 0)))

            for dtype, bad_val in (
                ("float32", np.nan), ("float64", np.inf), ("float32", -np.inf), ("complex64", 1 + 1j * np.nan),
            ):
                arr = np.zeros(shape, dtype=dtype)
                arr[:, 0, 0] = 1
                arr[-1, -1, -1] = bad_val
                path = self.root / f"bad_{key}_{dtype}.npy"
                np.save(path, arr)
                with self.subTest(key=key, dtype=dtype, bad_val=bad_val), self.assertRaisesRegex(ValueError, "NaN or inf"):
                    worker._load_grid(str(path), shape, key)

    def test_cast_of_validates_consumed_prefix_only_with_single_read(self):
        n, h, w = 5, 8, 10
        # Positive controls: finite numeric legacy types, optional kind, reflection, untouched longer suffix with NaN/Inf.
        for label, dtype, val, extra_suffix, kind_val in (
            ("bool", np.bool_, True, None, "shadow"),
            ("uint8", np.uint8, 255, None, None),
            ("int32_neg", np.int32, -1, None, "reflection"),
            ("float32_frac", np.float32, 0.25, np.nan, "shadow"),
            ("float32_neg", np.float32, -0.5, np.inf, None),
            ("be_float32", np.dtype(">f4"), 0.5, -np.inf, "shadow"),
            ("be_int16", np.dtype(">i2"), -3, None, None),
            ("complex64", np.complex64, 1j, np.nan + 0j, "reflection"),
            ("empty_bool", np.bool_, False, None, None),
        ):
            total = n + (2 if extra_suffix is not None else 0)
            arr = np.zeros((total, h, w), dtype=dtype)
            arr[0, 1, 2] = val
            if extra_suffix is not None:
                arr[n, 0, 0] = extra_suffix
            path = self.root / f"cast_{label}.npz"
            payload = {"cast": arr}
            if kind_val is not None:
                payload["kind"] = np.array(kind_val)
            np.savez(path, **payload)
            with self.subTest(label=label):
                with mock.patch.object(np, "load", wraps=np.load) as loader:
                    got, asked = layertools._cast_of(str(path), n, h, w, kind=True)
                    loader.assert_called_once()
                self.assertEqual(got.dtype, np.bool_)
                self.assertEqual(got.shape, (n, h, w))
                np.testing.assert_array_equal(got, arr[:n] != 0)
                self.assertEqual(asked, kind_val or "shadow")

        # Negative controls: raw bytes entry, text '0', bytes dtype, NaN/Inf in consumed [:n].
        raw_zip = self.root / "raw_member.npz"
        with zipfile.ZipFile(raw_zip, "w") as zf:
            zf.writestr("cast", b"not-an-npy-array")
        with self.assertRaisesRegex(ToolError, "NumPy array"):
            layertools._cast_of(str(raw_zip), n, h, w)

        for label, arr in (
            ("text_zero", np.full((n, h, w), "0", dtype="U1")),
            ("bytes_zero", np.full((n, h, w), b"0", dtype="S1")),
            ("nan_in_used", np.where(np.arange(n)[:, None, None] == n - 1, np.nan, np.zeros((n, h, w), np.float32))),
            ("inf_in_used", np.where(np.arange(n)[:, None, None] == 0, np.inf, np.zeros((n, h, w), np.float64))),
            ("be_nan_used", np.full((n, h, w), np.nan, dtype=">f4")),
            ("complex_nan", np.full((n, h, w), 1 + 1j * np.nan, dtype=np.complex64)),
        ):
            path = self.root / f"bad_cast_{label}.npz"
            np.savez(path, cast=arr)
            with self.subTest(bad=label), self.assertRaises(ToolError):
                layertools._cast_of(str(path), n, h, w)

        # Late creation: dry_run preview of layer_remove must not read a not-yet-existing cast file.
        missing_cast = str(self.root / "created_later.npz")
        preview = call("layer_remove", {
            "source": "src", "query": "cup", "at": [[0.5, 0.5, 0.25]], "cast": missing_cast,
        }, dry_run=True)
        self.assertTrue(preview["dry_run"])

    def test_worker_load_grid_narrow_float_and_precision_compatibility(self):
        latent_shape = (7, 4, 8)
        token_shape = (7, 2, 4)

        # 1. float64 and complex128 precision extremes (must not round through float32/complex64)
        for key, shape in (("latent_file", latent_shape), ("file", token_shape)):
            f64 = torch.zeros(shape, dtype=torch.float64)
            f64[0, 0, 0] = 1e-290
            f64[-1, -1, -1] = 1e300
            p64 = self.root / f"f64_extreme_{key}.pt"
            torch.save(f64, p64)
            got64 = worker._load_grid(str(p64), shape, key)
            self.assertEqual(got64.dtype, torch.bool)
            self.assertTrue(torch.equal(got64, f64 != 0))
            self.assertTrue(bool(got64[0, 0, 0]))
            self.assertTrue(bool(got64[-1, -1, -1]))

            c128 = torch.zeros(shape, dtype=torch.complex128)
            c128[0, 0, 0] = 1e-290j
            c128[-1, -1, -1] = 1e300 + 0j
            pc = self.root / f"c128_extreme_{key}.pt"
            torch.save(c128, pc)
            gotc = worker._load_grid(str(pc), shape, key)
            self.assertEqual(gotc.dtype, torch.bool)
            self.assertTrue(torch.equal(gotc, c128 != 0))
            self.assertTrue(bool(gotc[0, 0, 0]))
            self.assertTrue(bool(gotc[-1, -1, -1]))

            bad_c128 = c128.clone()
            bad_c128[1, 0, 0] = 1.0 + 1j * float("nan")
            pbc = self.root / f"bad_c128_{key}.pt"
            torch.save(bad_c128, pbc)
            with self.assertRaisesRegex(ValueError, "NaN or inf"):
                worker._load_grid(str(pbc), shape, key)

        # 2. Narrow float8 dtypes: finite accepted with exact bool mask, nonfinite refused
        float8_names = ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e5m2")
        available = [(name, getattr(torch, name)) for name in float8_names if hasattr(torch, name)]
        self.assertTrue(available, "expected at least one torch float8 dtype in this runtime")

        for name, dt in available:
            for key, shape in (("latent_file", latent_shape), ("file", token_shape)):
                with self.subTest(dtype=name, key=key):
                    base = torch.zeros(shape, dtype=torch.float32)
                    base[0, 0, 0] = 1.0
                    base[-1, -1, -1] = -0.5
                    t_ok = base.to(dt)
                    p_ok = self.root / f"ok_{name}_{key}.pt"
                    torch.save(t_ok, p_ok)
                    got = worker._load_grid(str(p_ok), shape, key)
                    self.assertEqual(got.dtype, torch.bool)
                    self.assertTrue(torch.equal(got, t_ok.to(torch.float32) != 0))

                    for bad_kind, bad_scalar in (("nan", float("nan")), ("inf", float("inf"))):
                        bad_src = base.clone()
                        bad_src[1, 0, 0] = bad_scalar
                        t_bad = bad_src.to(dt)
                        if bool(torch.isfinite(t_bad.to(torch.float32)).all()):
                            continue
                        p_bad = self.root / f"bad_{name}_{key}_{bad_kind}.pt"
                        torch.save(t_bad, p_bad)
                        with self.assertRaisesRegex(ValueError, "NaN or inf"):
                            worker._load_grid(str(p_bad), shape, key)

        # 3. End-to-end make_mask, guarded_region, and read_attention on float8_e4m3fn (finite vs nonfinite)
        f8 = getattr(torch, "float8_e4m3fn", available[0][1])
        # Seed a finished job record + trajectory map for read_attention
        attn_job = "attn_src"
        attn_dir = Path(client.JOBS) / attn_job
        attn_dir.mkdir(parents=True, exist_ok=True)
        (attn_dir / "record.json").write_text(json.dumps({
            "id": attn_job,
            "status": "done",
            "canvas": list(self.canvas),
            "job": {
                "id": attn_job, "kind": "import",
                "record": [{"name": "cup", "phrase": "cup", "layers": [0]}],
            },
        }))
        torch.save({
            "maps": {"cup": torch.ones((1, 7, 2, 4), dtype=torch.float32)},
            "map_steps": {"cup": [0]},
        }, attn_dir / "traj.pt")

        for key, shape in (("latent_file", latent_shape), ("file", token_shape)):
            ok_arr = torch.zeros(shape, dtype=torch.float32)
            ok_arr[:, 0, 0] = 1.0
            ok_arr[0, -1, -1] = -0.5
            ok_path = self.root / f"e2e_ok_{key}.pt"
            torch.save(ok_arr.to(f8), ok_path)

            bad_arr = ok_arr.clone()
            bad_arr[0, 0, 1] = float("nan")
            bad_path = self.root / f"e2e_bad_{key}.pt"
            torch.save(bad_arr.to(f8), bad_path)

            spec_ok = {key: str(ok_path)}
            spec_bad = {key: str(bad_path)}
            with self.subTest(e2e_key=key):
                mk = call("make_mask", {"source": "src", "mask": spec_ok, "name": f"f8_{key}", "overlay": False})
                saved_grid = torch.load(mk["file_spec"][key], map_location="cpu", weights_only=True)
                self.assertEqual(saved_grid.dtype, torch.bool)
                self.assertTrue(torch.equal(saved_grid, ok_arr != 0))
                gr = call("guarded_region", {"source": "src", "candidate": spec_ok})
                self.assertEqual(gr["cells"], int((ok_arr != 0).sum()) * (1 if key == "latent_file" else 4))
                ra = call("read_attention", {"job": attn_job, "name": "cup", "inside": spec_ok})
                self.assertGreater(ra["inside_share_of_frame"], 0)
                self.assertGreater(ra["per_step"][0]["inside"], 0)

                # Nonfinite float8 grid fails cleanly with zero output files written
                out_root = Path(client.OUT)
                before_out = sorted(out_root.rglob("*")) if out_root.exists() else []
                with self.assertRaisesRegex(ValueError, "NaN or inf"):
                    call("make_mask", {"source": "src", "mask": spec_bad, "name": f"bad_{key}", "overlay": False})
                with self.assertRaisesRegex(ValueError, "NaN or inf"):
                    call("guarded_region", {"source": "src", "candidate": spec_bad})
                with self.assertRaisesRegex(ToolError, "NaN or inf"):
                    call("read_attention", {"job": attn_job, "name": "cup", "inside": spec_bad})
                after_out = sorted(out_root.rglob("*")) if out_root.exists() else []
                self.assertEqual(after_out, before_out)

    def test_worker_load_grid_narrow_e8m0_nan_and_finite_controls(self):
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is None:
            self.skipTest("torch.float8_e8m0fnu is not available in this torch build")

        latent_shape = (7, 4, 8)
        token_shape = (7, 2, 4)

        # Seed finished job record + trajectory map for read_attention
        attn_job = "attn_e8m0"
        attn_dir = Path(client.JOBS) / attn_job
        attn_dir.mkdir(parents=True, exist_ok=True)
        (attn_dir / "record.json").write_text(json.dumps({
            "id": attn_job,
            "status": "done",
            "canvas": list(self.canvas),
            "job": {
                "id": attn_job, "kind": "import",
                "record": [{"name": "cup", "phrase": "cup", "layers": [0]}],
            },
        }))
        torch.save({
            "maps": {"cup": torch.ones((1, 7, 2, 4), dtype=torch.float32)},
            "map_steps": {"cup": [0]},
        }, attn_dir / "traj.pt")

        for key, shape in (("latent_file", latent_shape), ("file", token_shape)):
            # float8_e8m0fnu has no zero and no infinity: 0..254 are finite positive powers of two; 255 (0xff) is NaN.
            raw_ok = torch.full(shape, 127, dtype=torch.uint8)
            raw_ok[0, 0, 0] = 0       # 2^-127 (smallest finite, exact in float32)
            raw_ok[-1, -1, -1] = 254  # 2^127 (largest finite, exact in float32)
            t_ok = raw_ok.view(e8m0)
            ok_path = self.root / f"e8m0_ok_{key}.pt"
            torch.save(t_ok, ok_path)

            raw_nan = raw_ok.clone()
            raw_nan[0, 0, 1] = 255    # single NaN cell
            t_nan = raw_nan.view(e8m0)
            nan_path = self.root / f"e8m0_nan_{key}.pt"
            torch.save(t_nan, nan_path)

            with self.subTest(key=key):
                # Direct _load_grid: single read, finite -> all-true bool, NaN -> ValueError
                with mock.patch.object(torch, "load", wraps=torch.load) as loader:
                    got = worker._load_grid(str(ok_path), shape, key)
                    loader.assert_called_once()
                self.assertEqual(got.dtype, torch.bool)
                self.assertTrue(torch.equal(got, torch.ones(shape, dtype=torch.bool)))

                with mock.patch.object(torch, "load", wraps=torch.load) as loader:
                    with self.assertRaisesRegex(ValueError, "NaN or inf"):
                        worker._load_grid(str(nan_path), shape, key)
                    loader.assert_called_once()

                # Public consumers on finite control: make_mask, guarded_region, read_attention
                spec_ok = {key: str(ok_path)}
                spec_nan = {key: str(nan_path)}

                mk = call("make_mask", {"source": "src", "mask": spec_ok, "name": f"e8m0_{key}", "overlay": False})
                saved_grid = torch.load(mk["file_spec"][key], map_location="cpu", weights_only=True)
                self.assertEqual(saved_grid.dtype, torch.bool)
                self.assertTrue(torch.equal(saved_grid, torch.ones(shape, dtype=torch.bool)))
                self.assertEqual(mk["coverage"]["mean"], 1.0)

                gr = call("guarded_region", {"source": "src", "candidate": spec_ok})
                self.assertEqual(gr["cells"], 7 * 4 * 8)

                ra = call("read_attention", {"job": attn_job, "name": "cup", "inside": spec_ok})
                self.assertEqual(ra["inside_share_of_frame"], 1.0)
                self.assertGreater(ra["per_step"][0]["inside"], 0)

                # Public consumers on NaN control: all refuse cleanly and write zero files
                out_root = Path(client.OUT)
                before_out = sorted(out_root.rglob("*")) if out_root.exists() else []
                with self.assertRaisesRegex(ValueError, "NaN or inf"):
                    call("make_mask", {"source": "src", "mask": spec_nan, "name": f"e8m0_bad_{key}", "overlay": False})
                with self.assertRaisesRegex(ValueError, "NaN or inf"):
                    call("guarded_region", {"source": "src", "candidate": spec_nan})
                with self.assertRaisesRegex(ToolError, "NaN or inf"):
                    call("read_attention", {"job": attn_job, "name": "cup", "inside": spec_nan})
                after_out = sorted(out_root.rglob("*")) if out_root.exists() else []
                self.assertEqual(after_out, before_out)

    def test_make_mask_failed_protect_leaves_no_partial_output_or_inode_replacement(self):
        import hashlib

        latent_shape = (7, 4, 8)
        token_shape = (7, 2, 4)

        def snapshot_masks():
            root = Path(client.OUT) / "masks"
            if not root.exists():
                return {}
            snap = {}
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    st = p.stat()
                    snap[str(p.relative_to(root))] = (
                        st.st_dev, st.st_ino, hashlib.sha256(p.read_bytes()).hexdigest(),
                    )
            return snap

        e8m0 = getattr(torch, "float8_e8m0fnu", None)

        for key, shape in (("file", token_shape), ("latent_file", latent_shape)):
            # Valid protect shield: protect left half of frame (so re_rendered = 0.5 on full box)
            ok_shield = torch.zeros(shape, dtype=torch.float32)
            ok_shield[:, :, :shape[2] // 2] = 1.0
            ok_shield_path = self.root / f"shield_ok_{key}.pt"
            torch.save(ok_shield, ok_shield_path)

            bad_shields = []
            nan_f32 = ok_shield.clone()
            nan_f32[0, 0, 0] = float("nan")
            p_f32 = self.root / f"shield_nan_f32_{key}.pt"
            torch.save(nan_f32, p_f32)
            bad_shields.append(("f32_nan", p_f32))

            inf_c128 = torch.zeros(shape, dtype=torch.complex128)
            inf_c128[0, 0, 0] = complex(1.0, float("-inf"))
            p_c128 = self.root / f"shield_inf_c128_{key}.pt"
            torch.save(inf_c128, p_c128)
            bad_shields.append(("c128_inf", p_c128))

            if e8m0 is not None:
                raw_nan = torch.full(shape, 127, dtype=torch.uint8)
                raw_nan[0, 0, 0] = 255
                p_e8m0 = self.root / f"shield_nan_e8m0_{key}.pt"
                torch.save(raw_nan.view(e8m0), p_e8m0)
                bad_shields.append(("e8m0_nan", p_e8m0))

            # 1. Fresh name + corrupt protect: refuses and writes zero files to OUT/masks
            for kind, bad_path in bad_shields:
                with self.subTest(case="fresh", key=key, kind=kind):
                    before = snapshot_masks()
                    with self.assertRaisesRegex(ValueError, "NaN or inf"):
                        call("make_mask", {
                            "source": "src",
                            "mask": {"box": [0, 0, 1, 1], "protect": {key: str(bad_path)}},
                            "name": f"fresh_{key}_{kind}",
                            "overlay": False,
                        })
                    self.assertEqual(snapshot_masks(), before)

            # 2. Valid neighbor: succeeds with single Masks.rendered evaluation and expected path/coverage/re_rendered
            reuse_name = f"reuse_{key}"
            orig_rendered = worker.Masks.rendered
            rendered_calls = []

            def count_rendered(m_self, *a, **kw):
                rendered_calls.append(1)
                return orig_rendered(m_self, *a, **kw)

            with mock.patch.object(worker.Masks, "rendered", count_rendered):
                ok_res = call("make_mask", {
                    "source": "src",
                    "mask": {"box": [0, 0, 1, 1], "protect": {key: str(ok_shield_path)}},
                    "name": reuse_name,
                    "overlay": False,
                })
            self.assertEqual(len(rendered_calls), 1)

            saved_path = Path(ok_res["file_spec"]["file"])
            self.assertTrue(saved_path.is_file())
            self.assertTrue(saved_path.name.startswith(f"{reuse_name}_"))
            self.assertEqual(ok_res["file_spec"]["protect"], {key: str(ok_shield_path)})
            self.assertEqual(ok_res["coverage"]["mean"], 1.0)
            self.assertEqual(ok_res["re_rendered"], 0.5)
            saved_grid = torch.load(saved_path, map_location="cpu", weights_only=True)
            self.assertEqual(saved_grid.dtype, torch.bool)
            self.assertTrue(bool(saved_grid.all()))

            # 3. Failing call on the exact same name & box must NOT replace inode or bytes of prior .pt
            before_reuse = snapshot_masks()
            self.assertIn(saved_path.name, before_reuse)
            for kind, bad_path in bad_shields:
                with self.subTest(case="same_name", key=key, kind=kind):
                    with self.assertRaisesRegex(ValueError, "NaN or inf"):
                        call("make_mask", {
                            "source": "src",
                            "mask": {"box": [0, 0, 1, 1], "protect": {key: str(bad_path)}},
                            "name": reuse_name,
                            "overlay": False,
                        })
                    self.assertEqual(snapshot_masks(), before_reuse)

        # 4. Valid overlay=True neighbor preserves overlay call and single rendered evaluation
        from freedirector.harness.tools import masks as mask_tools
        ok_shield_tok = self.root / "shield_ok_file.pt"
        orig_rendered = worker.Masks.rendered
        ov_rendered_calls = []

        def count_ov_rendered(m_self, *a, **kw):
            ov_rendered_calls.append(1)
            return orig_rendered(m_self, *a, **kw)

        with mock.patch.object(worker.Masks, "rendered", count_ov_rendered), \
             mock.patch.object(mask_tools, "_overlay", side_effect=lambda m, vid, out: out) as ov_spy:
            ov_res = call("make_mask", {
                "source": "src",
                "mask": {"box": [0, 0, 1, 1], "protect": {"file": str(ok_shield_tok)}},
                "name": "valid_overlay",
                "overlay": True,
            })
            ov_spy.assert_called_once()
        self.assertEqual(len(ov_rendered_calls), 1)
        self.assertEqual(ov_res["re_rendered"], 0.5)
        self.assertEqual(ov_res["overlay"], ov_res["file_spec"]["file"][:-3] + ".png")


if __name__ == "__main__":
    unittest.main()
