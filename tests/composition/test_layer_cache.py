# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Source changes and precision boundaries in the layer cache."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from freedirector import layers
from freedirector.codecs import viz
from freedirector.harness import client
from freedirector.harness.composition import layertools as lt, removal
from tests.composition.test_layertools import CV2, Jobs, flat


@unittest.skipUnless(CV2, "layer operations need OpenCV")
class LayerCache(Jobs, unittest.TestCase):
    def test_same_name_and_time_in_two_directories(self):
        a, b = [Path(client.OUT, d, "clip.mp4") for d in ("a", "b")]
        for p in (a, b):
            p.parent.mkdir(parents=True)
            p.touch()
            os.utime(p, ns=(123456789, 123456789))
        self.assertNotEqual(lt._key("clip", a), lt._key("clip", b))
        with patch.object(lt.ENV.SEGMENTER, "value", "other"):
            changed = lt._key("clip", a)
        self.assertNotEqual(lt._key("clip", a), changed)

    def test_replaced_video_with_restored_timestamp_invalidates_mask(self):
        frames = flat()
        self.job("clip", frames)
        path = client.video("clip")
        st = os.stat(path)
        before, key = lt._frames("clip")
        selected = np.ones(before.shape[:3], bool)
        with patch.object(lt, "_track_pixels", side_effect=[selected, ~selected]) as track:
            self.assertTrue(lt._pixels(key, before, "boat").all())
            again, hit = lt._frames("clip")
            self.assertTrue(lt._pixels(hit, again, "boat").all())
            self.assertEqual(track.call_count, 1)
            frames[-1] = 0
            frames[-1, :16] = 255
            viz.write_video(path, frames, crf=0)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
            after, miss = lt._frames("clip")
            self.assertFalse(np.array_equal(before, after))
            self.assertFalse(lt._pixels(miss, after, "boat").any())
            self.assertEqual(track.call_count, 2)

    def test_disk_roundtrip_and_opt_in_host_precision(self):
        frames = self.motion()
        with patch.object(lt.ENV.FLOW_CACHE_MIB, "value", 0):
            cold = lt._flows("clip", frames)
            disk = lt._flows("clip", frames)
        with patch.object(removal, "_last_flow", None), patch.object(lt.ENV.FLOW_CACHE_MIB, "value", 1):
            ram = lt._flows("clip", frames)
            hot = lt._flows("clip", frames)
        for full, read, first, hit in zip(cold, disk, ram, hot):
            self.assertEqual(read.dtype, np.float32)
            np.testing.assert_array_equal(read, full.astype(np.float16).astype(np.float32))
            np.testing.assert_array_equal(first, full)
            self.assertIs(first, hit)
            self.assertFalse(hit.flags.writeable)
            self.assertTrue(np.any(hit != read))

    def test_disk_flow_changes_with_pixels_under_same_shot_key(self):
        frames = self.motion()
        with patch.object(lt.ENV.FLOW_CACHE_MIB, "value", 0):
            original = lt._flows("clip", frames)
            frames[1:] = frames[0]
            changed = lt._flows("clip", frames)
            expected = layers.flows(frames)
        self.assertFalse(np.array_equal(original[0], expected[0]))
        for actual, fresh in zip(changed, expected):
            np.testing.assert_array_equal(actual, fresh)

    @staticmethod
    def motion():
        image = np.random.default_rng(173).integers(256, size=(64, 96, 3), dtype=np.uint8)
        return np.stack([np.roll(image, d, 1) for d in (0, 2, 5)])
