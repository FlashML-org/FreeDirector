"""Projection and native trajectory contracts without a depth checkpoint or a GPU."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from freedirector.control import pose
from freedirector.inference import pose_branch
from freedirector.inference.sampler import Canvas


class Projection(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(3).integers(0, 256, (5, 64, 96, 3), dtype=np.uint8)
        self.d = np.broadcast_to(np.linspace(0.2, 1.0, 64, dtype=np.float32)[:, None], (64, 96))

        self.subject = np.zeros(self.rgb.shape[:3], dtype=bool)
        self.subject[:, 18:47, 21:67] = True

    def test_identity_and_h3_clock(self):
        guide = pose.project(self.rgb, self.d, subject=self.subject)
        np.testing.assert_array_equal(guide.frames, self.rgb)
        self.assertEqual(guide.grid.shape, (2, 4, 6, 2))
        self.assertTrue(guide.editable.any())
        self.assertTrue((guide.confidence == 1).all())
        np.testing.assert_allclose(guide.grid[0, 0, :, 0], np.arange(6) / 3 - 5 / 6, atol=1e-5)
        self.assertFalse(guide.holes.any())

    def test_rotation_keeps_world_and_exposes_background(self):
        rgb = np.zeros((5, 96, 128, 3), dtype=np.uint8)
        fg = np.zeros(rgb.shape[:3], dtype=bool)
        fg[:, 28:64, 34:90] = True
        rgb[fg] = (217, 131, 20)
        d = np.where(fg, 0.9, 0.1)
        d[:, 28:64, 34:90] = np.linspace(0.5, 1.0, 56)
        g = pose.project(rgb, d, subject=fg, yaw=25)
        self.assertTrue(g.holes.any())
        self.assertTrue(g.editable.any())
        self.assertFalse(g.editable.all())
        np.testing.assert_array_equal(g.frames[:, 0], rgb[:, 0])
        np.testing.assert_array_equal(g.frames[:, -1], rgb[:, -1])

    def test_depth_and_transport_share_the_frame_clock(self):
        # The last four frames form one cell. Only its sampled frame has a depth discontinuity.
        maps = np.ones(self.rgb.shape[:3], dtype=np.float32)
        maps[2, :, :40] = 0.3
        reference = pose.project(self.rgb, maps[2], yaw=5, subject=self.subject)
        moving = pose.project(self.rgb, maps, yaw=5, subject=self.subject)
        np.testing.assert_array_equal(moving.grid[1], reference.grid[1])
        self.assertFalse(np.allclose(moving.grid[0], reference.grid[0]))
        with patch.object(pose, "estimate", return_value=maps[[0, 2]]) as estimate:
            pose.project(self.rgb, None, pitch=-3, subject=self.subject)
        estimate.assert_called_once_with(self.rgb, [0, 2])

    def test_z_buffer_and_coverage(self):
        # Two source points project onto the same pixel. The nearer (second) one wins.
        x = np.array([[0.0, 0.0, 2.0]], np.float32)
        y = np.zeros_like(x)
        z = np.array([[3.0, 1.0, 1.0]], np.float32)
        uv, w = pose._raster(x, y, z, np.array([[0.0, 1.0, 2.0]], np.float32), y, np.ones_like(x, dtype=bool))
        self.assertEqual(float(uv[0, 0, 0]), 1.0)
        self.assertEqual(float(w[0, 1]), 0.0)

    def test_invalid_inputs(self):
        for data in (np.zeros_like(self.d), -self.d, np.full_like(self.d, np.inf), np.zeros((3, 64, 96))):
            with self.subTest(shape=data.shape), self.assertRaises(ValueError):
                pose.project(self.rgb, data, pitch=3.0, subject=self.subject)
        with self.assertRaises(ValueError):
            pose.project(self.rgb, self.d, subject=np.zeros(self.rgb.shape[:-1], bool))
        with patch.dict("os.environ", {"FREEDIRECTOR_DEPTH_ONNX": ""}), self.assertRaisesRegex(ValueError, "ONNX"):
            pose.project(self.rgb, None, yaw=2.0, subject=self.subject)

    def test_guide_io(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "map.npz"
            guide = pose.project(self.rgb, self.d, pitch=-3, subject=self.subject)
            pose.save_guide(guide, path)
            data = pose_branch._read({"file": str(path)}, Canvas(96, 64, 5))
            self.assertEqual(tuple(data["frames"].shape), self.rgb.shape)
            guide.grid[0, 0, 0, 0] = float("nan")
            pose.save_guide(guide, path)
            with self.assertRaisesRegex(ValueError, "grid"):
                pose_branch._read({"file": str(path)}, Canvas(96, 64, 5))


class NativePose(unittest.TestCase):
    def source(self):
        shape = (24, 2, 2, 4)
        seed = torch.Generator().manual_seed(51)
        clean = torch.randn(shape, generator=seed)
        eps = torch.randn(shape, generator=seed)
        states = [{"step": i, "x": torch.lerp(clean, eps, 1 - i / 8)} for i in range(8)]
        return {"seed": 51, "states": states, "video": clean, "eps": eps, "complete": True}

    def test_transport_preserves_normalized_sum_and_rng(self):
        original = self.source()["eps"]
        grid = torch.full((2, 2, 4, 2), -0.99)
        saved = torch.random.get_rng_state()
        op = pose_branch.Transport(grid, torch.ones(grid.shape[:-1], dtype=torch.bool), original, 1)
        new = op(original)
        self.assertTrue(torch.equal(saved, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(new, op(original)))
        self.assertFalse(torch.equal(new[:, :, 0, 0], new[:, :, 0, 1]))
        torch.testing.assert_close(new.sum((2, 3)) / np.sqrt(8), original[:, :, 0, 0], atol=1e-6, rtol=1e-5)

    def test_invalid_combination(self):
        valid = {"kind": "branch", "start": 4, "keep_audio": True}
        src = self.source()
        pose_branch.validate(valid, src, 8)
        for change in ({"kind": "generate"}, {"mask": {}}, {"state_ops": []}, {"start": 6}, {"keep_audio": False}):
            with self.assertRaises(ValueError):
                pose_branch.validate({**valid, **change}, src, 8)

    def test_hold_unknown_and_protection_at_every_step(self):
        src = self.source()
        mask = np.zeros((5, 32, 64), bool)
        mask[:, 4:28, 18:45] = True
        geom = pose.project(np.zeros((5, 32, 64, 3), dtype=np.uint8), np.ones((32, 64)), subject=mask)
        geom.editable[:, :, 0] = False
        geom.confidence[:, :, 1] = 0
        geom.confidence[:, :, 2] = 0.5
        ref = src["video"] + 2
        record = {}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "guide.npz"
            pose.save_guide(geom, path)
            with (
                patch("freedirector.codecs.media.encode_video", return_value=ref),
                patch("freedirector.inference.model.to_transformer"),
            ):
                hook = pose_branch.prepare(None, Canvas(64, 32, 5), {"file": str(path)}, src, record)
        x = hook.entry(4, 0.5)
        torch.testing.assert_close(x[..., 0], src["states"][4]["x"][..., 0])
        torch.testing.assert_close(hook.eps[..., 0], src["eps"][..., 0])
        torch.testing.assert_close(x[..., 1], 0.5 * hook.eps[..., 1])
        for i in range(4, 8):
            ctx = SimpleNamespace(
                step=i, sigma=1 - i / 8, sigma_next=1 - (i + 1) / 8, x=x, x_next=None, x0=torch.zeros_like(x)
            )
            candidate = x * (ctx.sigma_next / ctx.sigma)
            hook(ctx)
            x = ctx.x_next
            original = src["states"][i + 1]["x"] if i < 7 else src["video"]
            torch.testing.assert_close(x[..., 0], original[..., 0])
            torch.testing.assert_close(x[..., 1], candidate[..., 1])
        torch.testing.assert_close(x[..., 2], 0.5 * ref[..., 2])
        torch.testing.assert_close(x[..., 3], ref[..., 3])
        self.assertEqual(record["pose"]["steps"], [5, 6, 7, 8])
