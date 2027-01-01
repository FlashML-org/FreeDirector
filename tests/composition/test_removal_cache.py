# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A prior removal may stand in for an identical preparation only while its artifacts are intact."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from collections import OrderedDict

import numpy as np

from freedirector.harness.composition import removal


class RemovalCache(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(removal, "_recent", OrderedDict()))
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.files = [home / name for name in ("draft", "masks", "region", "unknown", "unknown_region")]
        for f in self.files:
            f.write_bytes(f.name.encode())
        draft, masks, region, unknown, unknown_region = map(str, self.files)
        self.report = dict(draft=draft, masks=masks, region=dict(latent_file=region),
                           unknown_masks=unknown, unknown_region=dict(latent_file=unknown_region))

    def test_flow_ram_budget_respects_pixels_model_dtype_and_full_precision(self):
        from freedirector.harness.composition import layertools
        frames = np.arange(72, dtype=np.uint8).reshape(3, 2, 4, 3)
        shape = (2, 2, 4, 2)
        value = np.float32(.2345678)
        fake_dev = "cuda:3"

        def estimate(images, model, device=None):
            return np.full(shape, value), np.full(shape, -value)

        with patch.object(removal, "_last_flow", None), \
                patch("freedirector.harness.tools._device", return_value=(fake_dev, [], False)) as device_fn, \
                patch("freedirector.layers.flows", side_effect=estimate) as build, \
                patch.object(layertools.ENV.FLOW_CACHE_MIB, "value", 1), \
                patch.object(layertools, "_dir", side_effect=AssertionError("disk access")):
            first = layertools._flows("clip", frames)
            again = layertools._flows("same pixels", np.asfortranarray(frames))
            self.assertEqual(build.call_count, 1)
            device_fn.assert_not_called()
            self.assertEqual(build.call_args.args[1], "dis")
            self.assertEqual(build.call_args.kwargs, {})
            self.assertIs(first, again)
            self.assertFalse(first[0].flags.writeable)
            self.assertEqual(first[0].flat[0], value)
            layertools._flows("clip", frames, "raft")
            layertools._flows("clip", frames+1, "raft")
            layertools._flows("clip", (frames+1).view("i1"), "raft")
            self.assertEqual(build.call_count, 4)
            self.assertEqual(device_fn.call_count, 3)
            for call in build.call_args_list[1:4]:
                self.assertEqual(call.args[1], "raft")
                self.assertEqual(call.kwargs, {"device": fake_dev})
            for _ in range(2):
                removal.host_flows((frames+1).view("i1"), "raft", sum(x.nbytes for x in first)-1)
            self.assertEqual(build.call_count, 6)
            self.assertIsNone(removal._last_flow)

    def test_raft_binds_harness_device_on_ram_and_disk_cache(self):
        from freedirector.harness.composition import layertools
        frames = np.zeros((4, 3, 2, 3), np.uint8)
        shape = (3, 3, 2, 2)
        fake_dev = "cuda:3"

        def estimate(images, model, device=None):
            flow = np.ones(shape, np.float32) * .1234
            return flow, -flow

        root = self.files[0].parent
        with patch.object(removal, "_last_flow", None), \
                patch("freedirector.harness.tools._device", return_value=(fake_dev, [], False)) as device_fn, \
                patch("freedirector.layers.flows", side_effect=estimate) as build:
            with patch.object(layertools.ENV.FLOW_CACHE_MIB, "value", 1), \
                    patch.object(layertools, "_dir", side_effect=AssertionError("disk access")):
                layertools._flows("clip", frames, "dis")
                device_fn.assert_not_called()
                self.assertEqual(build.call_args.args[1], "dis")
                self.assertEqual(build.call_args.kwargs, {})
                layertools._flows("clip", frames, "raft")
                self.assertEqual(device_fn.call_count, 1)
                self.assertEqual(build.call_args.args[1], "raft")
                self.assertEqual(build.call_args.kwargs, {"device": fake_dev})

            device_fn.reset_mock()
            build.reset_mock()

            with patch.object(layertools.ENV.FLOW_CACHE_MIB, "value", 0), \
                    patch.object(layertools, "_dir", return_value=str(root)):
                layertools._flows("clip", frames, "dis")
                device_fn.assert_not_called()
                self.assertEqual(build.call_args.args[1], "dis")
                self.assertEqual(build.call_args.kwargs, {})
                layertools._flows("clip", frames, "raft")
                self.assertEqual(device_fn.call_count, 1)
                self.assertEqual(build.call_args.args[1], "raft")
                self.assertEqual(build.call_args.kwargs, {"device": fake_dev})
                layertools._flows("clip", frames, "raft")
                self.assertEqual(device_fn.call_count, 1)
                self.assertEqual(build.call_count, 2)

    def test_carried_masks_are_private_and_depend_on_exact_camera_pixels_subject_and_reach(self):
        camera = np.repeat(np.eye(3)[None], 3, axis=0)
        subject = np.zeros((3, 2, 7), bool)
        subject[:, 1, 2] = True
        frames = np.zeros((*subject.shape, 3), np.uint8)
        with patch.object(removal, "_carried", OrderedDict()), \
                patch("freedirector.layers.moving_with", side_effect=lambda f, s, c, r: ~s) as measured:
            first = removal.carried(frames, subject, camera, 17)
            first[:] = False
            again = removal.carried(np.asfortranarray(frames), subject, camera, 17)
            np.testing.assert_array_equal(again, ~subject)
            again[:] = False
            np.testing.assert_array_equal(removal.carried(frames, subject, camera, 17), ~subject)
            self.assertEqual(measured.call_count, 1)
            removal.carried(frames, subject, camera, 18)
            removal.carried(frames+1, subject, camera, 17)
            removal.carried(frames, np.roll(subject, 1, axis=2), camera, 17)
            removal.carried(frames, subject, None, 17)
            camera[1, 0, 2] = .000001
            removal.carried(frames, subject, camera, 17)
            self.assertEqual(measured.call_count, 6)

    def test_carried_eviction_uses_packed_size_and_skips_oversized_entries(self):
        with patch.object(removal, "_carried", OrderedDict()), patch.object(removal, "_CARRIED_BYTES", 2), \
                patch("freedirector.layers.moving_with", side_effect=lambda f, s, c, r: ~s) as measured:
            for n, reach in ((16, 1), (16, 1), (17, 1), (17, 1), (16, 1), (16, 2), (16, 1)):
                subject = np.zeros((1, 1, n), bool)
                removal.carried(np.zeros((*subject.shape, 3), np.uint8), subject, None, reach)
            self.assertEqual(measured.call_count, 5)
            self.assertEqual(len(removal._carried), 1)

    def test_half_precision_disk_flow_is_published_only_on_success(self):
        from freedirector.harness.composition import layertools
        frames = np.zeros((4, 3, 2, 3), np.uint8)
        flow = np.ones((3, 3, 2, 2), np.float32) * .1234
        root = self.files[0].parent
        with patch.object(layertools, "_dir", return_value=str(root)), \
                patch.object(layertools.ENV.FLOW_CACHE_MIB, "value", 0), \
                patch("freedirector.layers.flows", return_value=(flow, -flow)) as build:
            with patch("numpy.savez_compressed", side_effect=OSError("full")), self.assertRaises(OSError):
                layertools._flows("clip", frames)
            self.assertEqual(list(root.glob("flows*.npz")), [])
            layertools._flows("clip", frames)
            again = layertools._flows("clip", frames)
            self.assertEqual(build.call_count, 2)
            np.testing.assert_array_equal(again[1], (-flow).astype(np.float16).astype(np.float32))

    def test_resolution_includes_pixel_content_layout_and_controls(self):
        a = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        b = a[..., 0] > 3
        options = dict(parts=True, reach=2)
        key = removal.key(options, [a, b, None])
        self.assertEqual(key, removal.key(dict(reach=2, parts=True), [np.asfortranarray(a), b.copy(), None]))
        self.assertNotEqual(key, removal.key(dict(options, reach=1), [a, b, None]))
        for arrays in ([a + 1, b, None], [a.ravel(), b, None], [a.view("i1"), b, None],
                       [a, ~b, None], [a, None, b], [a, b]):
            self.assertNotEqual(key, removal.key(options, arrays))

    def test_all_outputs_checked_with_content_hash_and_missing_or_redirected_files_rejected(self):
        removal.remember(b"x", self.report)
        for f in self.files:
            with self.subTest(f=f):
                data = f.read_bytes()
                f.write_bytes(data.upper())
                self.assertIsNone(removal.lookup(b"x"))
                f.unlink()
                self.assertIsNone(removal.lookup(b"x"))
                other = f.with_suffix(".other")
                other.write_bytes(data)
                f.symlink_to(other)
                self.assertIsNone(removal.lookup(b"x"))
                f.unlink()
                f.write_bytes(data)
                self.assertEqual(removal.lookup(b"x"), self.report)

    def test_reports_are_private_and_eviction_is_bounded(self):
        for i in range(17):
            removal.remember(i, self.report)
        self.assertIsNone(removal.lookup(0))
        expected = self.report["region"]["latent_file"]
        self.report["region"].clear()
        removal.lookup(16)["region"].clear()
        self.assertEqual(removal.lookup(16)["region"]["latent_file"], expected)

    def test_every_shot_plate_and_patch_is_checked(self):
        extra = [self.files[0].parent / name for name in ("plate.png", "clip.mp4", "state.npz", "grid.pt")]
        for p in extra:
            p.write_bytes(b"original")
        plate, video, state, mask = map(str, extra)
        patch = dict(video=video, state=state, mask=dict(latent_file=mask))
        for multi in (False, True):
            result = dict(self.report, plate=[None, plate] if multi else plate,
                          patch=[None, patch] if multi else patch)
            removal.remember(b"scene", result)
            for p in extra:
                self.assertEqual(removal.lookup(b"scene"), result)
                p.write_bytes(b"changed")
                self.assertIsNone(removal.lookup(b"scene"))
                p.write_bytes(b"original")

    def test_conditional_donor_mask_is_lazy_and_required_when_used(self):
        seen = np.ones((2, 4, 8), dtype=bool)
        removal.remember(b"fixed", self.report)
        self.assertEqual(removal.lookup(b"fixed", lambda: self.fail("no flow needed")), self.report)
        removal.remember(b"pan", self.report, seen)
        self.assertIsNone(removal.lookup(b"pan"))
        self.assertEqual(removal.lookup(b"pan", lambda: seen.copy()), self.report)
        seen[1, 2, 3] = False
        self.assertIsNone(removal.lookup(b"pan", lambda: seen))
