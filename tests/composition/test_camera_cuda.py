"""Local camera fitting with a bounded optional CUDA backend."""
import importlib.util
import os
import unittest
from unittest import mock

import numpy as np
import torch

from freedirector.layers import _camera_cuda as cuda
from freedirector.layers import keys
from freedirector.runtime.env import ENV


def scene(n=5, points=80):
    rng = np.random.default_rng(7)
    h, w = 160, 224
    chain = np.tile(np.eye(3), (n, 1, 1))
    chain[:, 0, 2] = np.arange(n) * .4

    def pair(t, s, count):
        p = rng.uniform(8, 144, (count, 2)).astype(np.float32)
        q = p + [(s - t) * .4, .1] + rng.normal(0, .15, p.shape)
        q[::11] += (3, -1)
        return p, q

    near = [pair(i, i + 1, points - i % 4) for i in range(n - 1)]
    far = [(0, n - 1, *pair(0, n - 1, points // 2))]
    tracks = dict(size=(h, w), chain=chain, near=near, far=far)
    hole = np.zeros((n, h, w), bool)
    hole[:, 16:144, 16:208] = True
    return tracks, hole


def fit_cpu(tracks, whole, to_ref, places, sigma, floor):
    pairs = keys._pairs(tracks)
    here = keys._apply(np.linalg.inv(to_ref)[:, None], places).transpose(1, 0, 2)
    return cuda._fit(pairs, [len(p) for _, _, p, _ in pairs], len(pairs) - len(tracks["far"]),
                     tracks["size"], whole, here, sigma, floor, 3, torch.device("cpu"))


class Admission(unittest.TestCase):
    def setUp(self):
        self.tracks, _ = scene(32, 1200)
        chain = self.tracks["chain"]
        self.args = self.tracks, chain, np.linalg.inv(chain), np.zeros((32, 2)), 22., .003

    def test_batch_budget(self):
        gib = 1 << 30
        self.assertEqual(cuda._batch_size(3 * gib, 50, 10000), 0)
        self.assertEqual(cuda._batch_size(8 * gib, 99, 1_840_000), 1)
        self.assertEqual(cuda._batch_size(10 * gib, 99, 1_840_000), 2)
        self.assertEqual(cuda._batch_size(90 * gib, 50, 610_000), 4)

    @mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    def test_skip_before_device_probe(self):
        with mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError):
            for value in ("", "-1", "0,1"):
                with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=value):
                    self.assertIsNone(cuda.local_fits(*self.args))
            self.assertIsNone(cuda.local_fits(*self.args[:3], np.zeros((2, 2)), 22., .003))
            self.assertIsNone(cuda.local_fits(dict(self.tracks, near=[], far=[]), *self.args[1:]))
            self.tracks["near"][0][0][0] = np.nan
            self.assertIsNone(cuda.local_fits(*self.args))

    @mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3")
    @mock.patch.object(torch.version, "cuda", "13.0")
    @mock.patch.object(torch.cuda, "device_count", return_value=1)
    @mock.patch.object(torch.cuda, "is_available", return_value=True)
    def test_device_and_failure_boundaries(self, available, count):
        with mock.patch.object(torch.cuda, "mem_get_info", return_value=(1, 2)) as mem, \
                mock.patch.object(cuda, "_fit") as fit:
            available.return_value = False
            self.assertIsNone(cuda.local_fits(*self.args))
            available.return_value = True
            count.return_value = 2
            self.assertIsNone(cuda.local_fits(*self.args))
            mem.assert_not_called()
            count.return_value = 1
            self.assertIsNone(cuda.local_fits(*self.args))
            mem.assert_called_once_with(0)
            mem.return_value = (16 << 30, 24 << 30)
            p = self.tracks["near"][0][0]
            original = p.copy()
            p[:, 1] = p[:, 0]
            self.assertIsNone(cuda.local_fits(*self.args))
            fit.assert_not_called()
            p[:] = original
            for error in (torch.cuda.OutOfMemoryError(), torch.linalg.LinAlgError(), RuntimeError("CUSOLVER_STATUS_INTERNAL_ERROR")):
                fit.side_effect = error
                self.assertIsNone(cuda.local_fits(*self.args))
            fit.side_effect = RuntimeError("unrelated")
            with self.assertRaisesRegex(RuntimeError, "unrelated"):
                cuda.local_fits(*self.args)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "requires OpenCV")
class LocalPaths(unittest.TestCase):
    def setUp(self):
        self.tracks, self.hole = scene()

    def run_fit(self, enabled, **kwargs):
        with mock.patch.object(ENV.CAMERA_CUDA, "value", enabled):
            return keys.local_paths(None, self.hole, tracks=self.tracks, workers=1, **kwargs)

    def test_default_and_custom_parameters_keep_numpy(self):
        with mock.patch.object(cuda, "local_fits", side_effect=AssertionError):
            self.run_fit(0)
            for args in (dict(cell=.3), dict(near=.15), dict(floor=.01)):
                np.testing.assert_array_equal(self.run_fit(1, **args)["paths"], self.run_fit(0, **args)["paths"])

    def test_ragged_weighted_batches_on_cpu(self):
        expected = self.run_fit(0)
        with mock.patch.object(cuda, "local_fits", side_effect=fit_cpu) as fit, \
                mock.patch.object(keys, "_threads", side_effect=AssertionError):
            result = self.run_fit(1)
        fit.assert_called_once()
        np.testing.assert_array_equal(result["grid"], expected["grid"])
        np.testing.assert_allclose(result["paths"], expected["paths"], rtol=0, atol=1e-8)

    def test_failed_second_batch_discards_first(self):
        expected = self.run_fit(0)
        original = torch.linalg.solve_ex
        for failure in ("status", "nan", "residual"):
            calls = 0

            def solve(mat, rhs):
                nonlocal calls
                calls += 1
                coeff, info = original(mat, rhs)
                if calls == 6:
                    if failure == "status":
                        info[0] = 1
                    else:
                        coeff[0, 0] = float("nan") if failure == "nan" else 100
                return coeff, info

            with mock.patch.object(cuda, "local_fits", side_effect=fit_cpu), \
                    mock.patch.object(torch.linalg, "solve_ex", solve):
                result = self.run_fit(1)
            self.assertGreaterEqual(calls, 6)
            np.testing.assert_array_equal(result["paths"], expected["paths"])

    @unittest.skipUnless(ENV.CAMERA_CUDA.value == 1 and os.environ.get("CUDA_VISIBLE_DEVICES"),
                         "requires explicit camera CUDA allocation")
    def test_cuda_matches_numpy(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            self.skipTest("requires one CUDA device")
        self.tracks, self.hole = scene(32, 1200)
        expected = self.run_fit(0)
        with mock.patch.object(keys, "_threads", side_effect=AssertionError("unexpected CPU fallback")):
            result = self.run_fit(1)
        np.testing.assert_array_equal(result["grid"], expected["grid"])
        np.testing.assert_allclose(result["paths"], expected["paths"], rtol=0, atol=1e-7)
