# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""FREEDIRECTOR_SEGMENTER: SAM 3.1's masks and tracker in place of SAM 2.1's. The setting's tests need
no model; the SAM 3 tests need a GPU, the sam3 package and $FREEDIRECTOR_HOME/models/sam3, and run on a synthetic
take (a red disc moving right over a pale background).

    python -m unittest tests.vision.test_segmenter
"""
import contextlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image

from freedirector.vision import measure
from freedirector.runtime import paths
from freedirector.runtime.env import ENV
from freedirector.harness import tools

ROOT = str(Path(__file__).resolve().parents[2])
H, W, FRAMES, R = 272, 480, 25, 40


def disc(i):
    """The disc's pixels in frame i: centre 100 + 10 i px from the left, halfway down."""
    y, x = np.mgrid[:H, :W]
    return (y - H // 2) ** 2 + (x - 100 - 10 * i) ** 2 <= R ** 2


def box(i):
    """The disc's box in frame i, in 0..1."""
    cx = 100 + 10 * i
    return np.array([(cx - R) / W, (H // 2 - R) / H, (cx + R + 1) / W, (H // 2 + R + 1) / H])


def take():
    frames = np.full((FRAMES, H, W, 3), (235, 230, 220), np.uint8)
    for i in range(FRAMES):
        frames[i][disc(i)] = (200, 30, 30)
    return frames


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


class Setting(unittest.TestCase):
    def describe(self, value=None):
        """The detector's and the mask's descriptions, as an agent reads them, under FREEDIRECTOR_SEGMENTER=value
        (None: unset, the default)."""
        env = {k: v for k, v in os.environ.items() if k != "FREEDIRECTOR_SEGMENTER"}
        env.update(PYTHONPATH=ROOT, **({"FREEDIRECTOR_SEGMENTER": value} if value else {}))
        code = ("from freedirector.harness import schema; d = schema.DETECTOR; "
                "print(d['description'], d['properties']['track']['description'], schema.MASK['description'])")
        return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)

    def test_the_descriptions_name_the_segmenter_in_use(self):
        sam21, sam3 = self.describe("sam2.1").stdout, self.describe("sam3").stdout
        for text in ("Grounding DINO + SAM 2.1 masks", "with SAM 2.1's video tracker", "SAM 2.1 silhouettes"):
            self.assertIn(text, sam21)
        for text in ("Grounding DINO + SAM 3.1 masks", "with SAM 3.1's video tracker", "SAM 3.1 silhouettes"):
            self.assertIn(text, sam3)
        self.assertNotIn("2.1", sam3)

    def test_sam31_is_the_default(self):
        unset = self.describe()
        self.assertEqual(unset.returncode, 0, unset.stderr)
        self.assertEqual(unset.stdout, self.describe("sam3").stdout)
        self.assertIn("SAM 3.1", unset.stdout)

    def test_another_value_is_refused(self):
        out = self.describe("sam4")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("FREEDIRECTOR_SEGMENTER='sam4': sam2.1 or sam3", out.stderr)

    def test_sam3_masks_are_named_apart_and_sam21s_by_how_masks_are_built(self):
        spec = {"detector": {"query": "dog", "video": "/nowhere/take.mp4", "track": True}}
        named = {}
        for value in ("sam2.1", "sam3"):
            with mock.patch.object(ENV.SEGMENTER, "value", value):
                named[value] = tools._resolve(spec, None, True, [])["file"]
        sam21 = tools._digest(["/nowhere/take.mp4", None, {"query": "dog", "track": True}, tools.MASKS_BUILT])
        self.assertEqual(os.path.basename(named["sam2.1"]), f"dog_{sam21}.pt")
        self.assertNotEqual(named["sam3"], named["sam2.1"])

    def test_sam3_builds_its_predictor_once_on_load(self):
        built = mock.Mock(return_value="predictor")
        builder = types.ModuleType("sam3.model_builder")
        builder.build_sam3_multiplex_video_predictor = built
        with mock.patch.dict(sys.modules, {"sam3": types.ModuleType("sam3"), "sam3.model_builder": builder}), \
                mock.patch.object(measure.Sam3, "_scope", contextlib.nullcontext):
            sam = measure.Sam3("cuda:0")
            sam.load()
            sam.load()
        self.assertEqual((sam.video, built.call_count), ("predictor", 1))

    def test_text_prompt_follows_one_instance_across_gaps_or_takes_all(self):
        frames = np.zeros((3, 2, 5, 3), np.uint8)
        sam = measure.Sam3("cpu")
        sam._scope = contextlib.nullcontext
        sam.video = mock.Mock()
        sam.video.handle_request.return_value = {"session_id": "s"}
        a, b = np.zeros((2, 2, 5), bool)
        a[0, 0] = b[-1, -1] = True

        def row(i, ids, scores, masks):
            return dict(frame_index=i, outputs=dict(out_obj_ids=ids, out_probs=scores,
                        out_binary_masks=np.asarray(masks, bool).reshape(-1, 2, 5)))

        sam.video.handle_stream_request.return_value = [
            row(0, [4, 7], [.6, .9], [a, b]), row(1, [], [], []), row(2, [7, 4], [.2, .9], [b, a])]
        empty = np.zeros_like(a)
        np.testing.assert_array_equal(sam.text_masks(frames, "jacket"), [a, empty, a])
        np.testing.assert_array_equal(sam.text_masks(frames, "jacket", all=True), [a | b, empty, a | b])
        sam.video.handle_request.assert_any_call(dict(type="add_prompt", session_id="s", frame_index=0, text="jacket"))
        sam.video.handle_stream_request.side_effect = RuntimeError("lost stream")
        with self.assertRaisesRegex(RuntimeError, "lost stream"):
            sam.text_masks(frames, "jacket")
        sam.video.handle_request.assert_called_with({"type": "close_session", "session_id": "s"})

    def test_sam_image_cache_uses_exact_boxes_pixels_and_copies_in_caller_order(self):
        sam = measure.Sam3("cuda:0")
        sam.video = types.SimpleNamespace(model=types.SimpleNamespace(training=False))
        pixels = np.zeros((5, 9, 3), np.uint8)
        first, second = [0, 1, 3, 5], [3, 1, 8, 5]
        calls = []

        def masks(frames, at, boxes):
            calls.append(boxes)
            return np.full(frames.shape[:3], boxes[0][0] == 0, bool)

        sam.video_masks = masks
        image = Image.fromarray(pixels)
        both = sam.masks(image, [first, second])
        both[:] = False
        again = sam.masks(image.copy(), [second, first, first])
        self.assertEqual(again.shape, (3, 5, 9))
        self.assertEqual(again.dtype, bool)
        self.assertFalse(again[0].any())
        self.assertTrue(again[1:].all())
        self.assertEqual(len(calls), 2)
        sam.masks(image, [[0, 1, 3 + 1e-9, 5]])
        pixels[-1, -1, -1] = 1
        sam.masks(Image.fromarray(pixels), [first])
        sam.masks(Image.fromarray(pixels.transpose(1, 0, 2)), [first])
        sam.video.model.training = True
        sam.masks(image, [first, first])
        self.assertEqual(len(calls), 7)

    def test_sam_image_cache_limits_bytes_and_retries_failed_prompts(self):
        sam = measure.Sam3("cuda:0")
        sam.video = types.SimpleNamespace(model=types.SimpleNamespace(training=False))
        sam.MASK_BYTES = 4
        image = Image.new("RGB", (4, 4))
        def masks(frames, at, boxes):
            return np.zeros(frames.shape[:3], bool)
        sam.video_masks = mock.Mock(side_effect=masks)
        a, b, c = [[i, 0, i+1, 2] for i in range(3)]
        sam.masks(image, [a, b, a, c, a, b])
        self.assertEqual(sam.video_masks.call_count, 4)
        self.assertEqual(sam._bytes, 4)
        sam.video_masks.side_effect = ValueError("retry")
        with self.assertRaisesRegex(ValueError, "retry"):
            sam.masks(image, [c])
        sam.video_masks.side_effect = masks
        sam.masks(image, [c])
        sam.masks(Image.new("RGB", (10, 10)), [c, c])
        self.assertEqual(sam.video_masks.call_count, 8)
        self.assertEqual(sam._bytes, 4)

    def test_image_prompts_close_every_session_and_collect_partial_batches(self):
        sam = measure.Sam3("cuda:0")
        sam.video = mock.Mock()
        sam.video.handle_request.return_value = {"session_id": "test"}
        sam.video.handle_stream_request.return_value = ()
        pixels = np.zeros((2, 8, 8, 3), np.uint8)

        def close_requests():
            return [call.args[0] for call in sam.video.handle_request.call_args_list
                    if call.args[0]["type"] == "close_session"]

        with mock.patch.object(sam, "_scope", contextlib.nullcontext), \
                mock.patch.object(measure.gc, "collect") as collect:
            sam.video_masks(pixels[:1], 0, [])
            with measure.image_mask_batch(), measure.image_mask_batch():
                for _ in range(17):
                    sam.video_masks(pixels[:1], 0, [])
                sam.video_masks(pixels, 0, [])
            collect.assert_called_once()
            requests = close_requests()
            self.assertEqual(len(requests), 19)
            self.assertEqual([i for i, r in enumerate(requests) if r.get("run_gc_collect", True)], [0, 16, 18])
            sam.video.handle_stream_request.side_effect = ValueError("broken prompt")
            with self.assertRaisesRegex(ValueError, "broken prompt"), measure.image_mask_batch():
                sam.video_masks(pixels[:1], 0, [])
            self.assertEqual(collect.call_count, 2)
            self.assertFalse(close_requests()[-1]["run_gc_collect"])
            sam.video.handle_stream_request.side_effect = None
            sam.video_masks(pixels[:1], 0, [])
            self.assertNotIn("run_gc_collect", close_requests()[-1])


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("sam3")
                     and os.path.exists(os.path.join(paths.SAM3, "sam3.1_multiplex.pt")),
                     "needs a GPU, the sam3 package and its checkpoints")
class WithSam3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32     # before SAM 3 loads
        cls.sam, cls.frames = measure.Sam3("cuda:0"), take()

    def test_a_box_gives_the_object_inside_it(self):
        i = 7
        m = self.sam.masks(Image.fromarray(self.frames[i]), [list(box(i) * [W, H, W, H])])
        self.assertEqual(m.shape, (1, H, W))
        self.assertGreater(iou(m[0], disc(i)), 0.9)
        two = self.sam.masks(Image.fromarray(self.frames[i]), [list(box(i) * [W, H, W, H])] * 2)
        self.assertEqual(two.shape, (2, H, W))

    def test_the_tracker_follows_the_object_from_any_frame(self):
        """From the first, a middle and the last frame: SAM 3.1's own both-ways propagation stops with a
        KeyError when it starts from the last frame."""
        for seed in (0, FRAMES // 2, FRAMES - 1):
            with self.subTest(seed=seed):
                m = self.sam.video_masks(self.frames, seed, [box(seed)])
                self.assertEqual(m.shape, (FRAMES, H, W))
                self.assertGreater(min(iou(m[i], disc(i)) for i in range(FRAMES)), 0.8)

    def test_its_autocast_and_tf32_stay_inside_its_calls(self):
        """SAM 3's modules (their import among them) switch both on for the whole process; the detector runs
        after them unchanged, whichever test loaded SAM 3."""
        self.sam.masks(Image.fromarray(self.frames[0]), [list(box(0) * [W, H, W, H])])
        self.sam.video_masks(self.frames[:5], 0, [box(0)])
        self.assertFalse(torch.is_autocast_enabled("cuda"))
        self.assertEqual((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32), self.tf32)


if __name__ == "__main__":
    unittest.main()
