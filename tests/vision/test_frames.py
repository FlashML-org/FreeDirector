# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The frames tool: a sheet of a video's frames at given seconds, the reference take's row above, a crop cut out of
every frame (no model needed).

    python -m unittest tests.vision.test_frames
"""
import importlib.util
import os
import tempfile
import unittest
from unittest import mock

import av
import numpy as np
from PIL import Image

from freedirector.harness import ToolError, call, client
from freedirector.harness.verification import sheets

H, W, N = 64, 128, 48                         # 2 s at 24 fps


def video(path, level, width=W, rate=24, pts=None):
    """N frames whose left half is `level` and right half its inverse, losslessly, so a crop shows which half."""
    with av.open(path, "w") as c:
        s = c.add_stream("libx264", rate=rate)
        s.height, s.width, s.pix_fmt, s.options = H, width, "yuv444p", {"crf": "0"}
        for i in range(N):
            value = level if level is not None else 4*i
            f = np.full((H, width, 3), value, np.uint8)
            f[:, width // 2:] = 255 - value
            frame = av.VideoFrame.from_ndarray(f, format="rgb24")
            if pts:
                frame.pts = pts[i]
            for packet in s.encode(frame):
                c.mux(packet)
        for packet in s.encode():
            c.mux(packet)
    return path


class Frames(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        patch = mock.patch.object(client, "OUT", os.path.join(tmp.name, "out"))
        patch.start()
        self.addCleanup(patch.stop)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "feature tracking uses OpenCV")
    def test_shift_matches_full_frame_features_even_when_the_sheet_is_cropped(self):
        from freedirector.vision import regions
        rng = np.random.default_rng(16)
        base = rng.integers(0, 256, (128, 256, 3), dtype=np.uint8)
        moving = np.zeros(base.shape[:2], bool)
        moving[25:103, 70:156] = True
        foreground = rng.integers(0, 256, base.shape, dtype=np.uint8)

        def make(tag, dx, dy):
            path = os.path.join(self.tmp, tag + ".mp4")
            shifted = np.roll(moving, (dy, dx), axis=(0, 1))
            rgb = base.copy()
            rgb[shifted] = foreground[moving]
            with av.open(path, "w") as c:
                s = c.add_stream("libx264", rate=24)
                s.height, s.width, s.pix_fmt, s.options = 128, 256, "yuv444p", {"crf": "0"}
                for _ in range(3):
                    for packet in s.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                        c.mux(packet)
                for packet in s.encode():
                    c.mux(packet)
            return path

        file = os.path.join(self.tmp, "pixels.npz")
        regions.save_pixels(file, np.stack((moving, moving, np.zeros_like(moving))))
        args = dict(ref=make("original", 0, 0), video=make("edited", 5, -4), indices=[1, 0, 2],
                    crop=[.25, .1, .7, .9], tracked_pixels=file, scale=.5)
        preview = call("frames", args, dry_run=True)
        self.assertNotIn("displacement", preview)
        result = call("frames", args)
        self.assertEqual(result["sheet"], preview["sheet"])
        measure = result["displacement"]
        self.assertEqual(measure["canvas"], [256, 128])
        a, b, c = measure["samples"]
        self.assertEqual([a["frame"], b["frame"], c["frame"]], [1, 0, 2])
        np.testing.assert_allclose(a["subject"]["median"], [5, -4], atol=.4)
        np.testing.assert_allclose(a["nearby"]["median"], [0, 0], atol=.4)
        self.assertEqual(a["subject"], b["subject"])
        self.assertEqual(c["subject"]["matched"], 0)
        self.assertNotIn("median", c["subject"])
        with self.assertRaisesRegex(ToolError, "Give ref"):
            call("frames", {k: v for k, v in args.items() if k != "ref"}, dry_run=True)
        with self.assertRaisesRegex(ToolError, "bounds"):
            call("frames", dict(args, indices=[3]))
        with self.assertRaisesRegex(ToolError, "pixel grid"):
            call("frames", dict(args, ref=video(os.path.join(self.tmp, "short.mp4"), 0)))
        regions.save_pixels(file, np.ones((1, 128, 256), bool))
        with self.assertRaisesRegex(ToolError, "tracked_pixels grid"):
            call("frames", args)

    def test_indices_on_the_working_clock_sample_each_file_by_timestamp(self):
        a = video(os.path.join(self.tmp, "a.mp4"), None, rate=30)
        b = video(os.path.join(self.tmp, "b.mp4"), None, pts=[i + int(i >= 8)*3 for i in range(N)])
        indices = [12, 4, 9, 4, 99]
        args = dict(video=a, ref=b, layout="grid", indices=indices)
        out = call("frames", args)
        self.assertEqual(out["frames"], dict(video=[15, 5, 11, 5, 47], ref=[9, 4, 7, 4, 47]))
        self.assertEqual(out["times"], [i/24 for i in indices])
        for path, label in ((a, "video"), (b, "ref")):
            for png, index in zip(sheets.frame_files(path, out["times"], 24), out["frames"][label]):
                with Image.open(png) as im:
                    self.assertAlmostEqual(im.getpixel((6, 6))[0], index * 4, delta=2)
        with self.assertRaisesRegex(ToolError, "seconds"):
            call("frames", dict(args, times=[.25]), dry_run=True)
        with self.assertRaisesRegex(ToolError, "12"):
            call("frames", dict(args, indices=list(range(13))))

    def test_a_sheet_of_six_times_by_default_and_the_reference_above(self):
        edit, take = video(os.path.join(self.tmp, "edit.mp4"), 40), video(os.path.join(self.tmp, "take.mp4"), 200)
        res = call("frames", {"video": edit, "ref": take})
        self.assertEqual((res["rows"], len(res["times"])), (["ref", "video"], 6))
        self.assertEqual(res["times"][-1], round((N - 1) / 24, 2))
        sheet = np.asarray(Image.open(res["sheet"]))
        self.assertEqual(sheet.shape[:2], (2 * H // 2 + 4, 6 * W // 2 + 5 * 4))
        self.assertGreater(sheet[5, 5].mean(), 150)                     # the take's row on top
        self.assertLess(sheet[H // 2 + 9, 5].mean(), 100)               # the edit's below it

    def test_a_crop_at_full_size_and_a_time_past_the_end(self):
        edit = video(os.path.join(self.tmp, "edit.mp4"), 40)
        res = call("frames", {"video": edit, "times": [0.5, 30.0], "crop": [0.5, 0, 1, 1]})
        sheet = np.asarray(Image.open(res["sheet"]))
        self.assertEqual(sheet.shape[:2], (H, 2 * W // 2 + 4))
        self.assertGreater(sheet[:, :W // 2].mean(), 150)               # the right half only: 255 - 40
        self.assertEqual(call("frames", {"video": edit}, dry_run=True)["videos"], [edit])

    def test_grid_wraps_in_time_order_and_pairs_reference_rows_at_different_resolutions(self):
        edit = video(os.path.join(self.tmp, "edit.mp4"), None, 2*W)
        take = video(os.path.join(self.tmp, "take.mp4"), 10)
        times = [1.5, 0, 1.5, 3, .25, 1, .5, .75]
        indices = [36, 0, 36, 47, 6, 24, 12, 18]
        opts = dict(video=edit, ref=take, times=times, crop=[.5, 0, 1, 1], scale=2)
        with mock.patch.object(sheets, "MAX_SIDE", 480):
            result = call("frames", dict(opts, layout="grid"))
        self.assertEqual(result["frames"], dict(ref=indices, video=indices))
        self.assertEqual(result["times"], times)
        cols = result["columns"]
        self.assertLess(cols, len(times))
        with Image.open(result["sheet"]) as image:
            self.assertLessEqual(max(image.size), 480)
            lines = 2*((len(times)+cols-1)//cols)
            dx = (image.width+sheets.GAP)//cols
            dy = (image.height+sheets.GAP)//lines
            # The square reference fills its row. A 2:1 edit needs an equal
            # amount of padding above and below to preserve its geometry.
            pad = (21, 22, 25)
            self.assertNotEqual(image.getpixel((dx//2, sheets.LABEL)), pad)
            tile = dy-sheets.LABEL-sheets.GAP
            column = [image.getpixel((dx//2, dy+sheets.LABEL+j)) for j in range(tile)]
            self.assertEqual((column[0], column[-1]), (pad, pad))
            self.assertAlmostEqual(sum(pixel != pad for pixel in column), (dx-sheets.GAP)/2, delta=1)
            for i, frame in enumerate(indices):
                x = (i%cols)*dx + dx//2
                y = 2*(i//cols)*dy + (dy+sheets.LABEL)//2
                self.assertAlmostEqual(image.getpixel((x, y))[0], 245, delta=3)
                self.assertAlmostEqual(image.getpixel((x, y+dy))[0], 255-4*frame, delta=3)
        paths = {call("frames", dict(opts, layout=k), dry_run=True)["sheet"]
                 for k in ("grid", "strip", "compact")}
        self.assertIn(result["sheet"], paths)
        self.assertEqual(len(paths), 3)

    def test_compact_keeps_detail_without_filling_the_entire_viewer(self):
        cols, w, h = sheets._grid(12, 1, 1920, 1080, True)
        self.assertGreater(w, sheets.MAX_SIDE//12)
        self.assertLess(cols, 12)
        self.assertLess(w, sheets._grid(12, 1, 1920, 1080, False)[1])
        self.assertAlmostEqual(w/h, 1920/1080, places=2)
        self.assertEqual(sheets._grid(1, 1, W, H, True), (1, W, H))

    def test_encoder_reuses_single_decode_and_keeps_nearby_frames_distinct(self):
        path = video(os.path.join(self.tmp, "clip.mp4"), None)
        times = [.021, .020, 0, .024, 1.5, 2., 6.]
        expected = sheets.frame_files(path, times, 24, dry_run=True)
        self.assertFalse(any(map(os.path.exists, expected)))
        with mock.patch.object(av, "open", wraps=av.open) as opened:
            files = sheets.frame_files(path, times, 24)
            self.assertEqual(files, expected)
            self.assertEqual(files[0], files[3])
            self.assertNotEqual(files[0], files[1])
            self.assertEqual(sheets.frame_files(path, times[::-1], 24), files[::-1])
            opened.assert_called_once()
        for p, frame in zip(files, [1, 0, 0, 1, 36, 47, 47]):
            with Image.open(p) as image:
                self.assertAlmostEqual(image.getpixel((6, 6))[0], frame*4, delta=2)
        video(path, 112)
        changed, = sheets.frame_files(path, [0], 24)
        self.assertNotIn(changed, files)

    def test_visual_question_crops_both_sides_before_encoding_and_separates_the_cache(self):
        from freedirector import prompts
        from freedirector.runtime import servers
        src = video(os.path.join(self.tmp, "before.mp4"), 12)
        new = video(os.path.join(self.tmp, "after.mp4"), 40)
        query = dict(video=new, against=src, question="Is the first darker?", times=[.2],
                     crop=[0, .25, .5, .75], mode="yes_no")
        preview = call("ask", query, dry_run=True)
        self.assertFalse(os.path.exists(preview["frames"][0]))
        self.assertEqual(preview["image_order"], ["against", "video"])
        with mock.patch.object(servers, "encoders", return_value=[{}]), \
                mock.patch.object(prompts, "judge_many", return_value=[dict(p_yes=.96)]) as judge:
            result = call("ask", query)
        pair, = judge.call_args.args[0]
        self.assertEqual(result["frames"], preview["frames"])
        self.assertEqual(result["crop"], query["crop"])
        self.assertEqual(pair, [result["against"][0], result["frames"][0]])
        for path, expected in zip(pair, (12, 40)):
            with Image.open(path) as image:
                self.assertEqual(image.size, (W//2, H//2))
                self.assertLess(abs(np.asarray(image).mean()-expected), 3)
        self.assertNotEqual(result["frames"], sheets.frame_files(new, [.2], 24))
        self.assertNotEqual(result["frames"], sheets.frame_files(new, [.2], 24, crop=[.5, .25, 1, .75]))
        with self.assertRaisesRegex(ToolError, "positive area"):
            call("ask", dict(query, crop=[.5, .3, .4, .9]), dry_run=True)

    def test_text_questions_can_batch_independent_reference_pairs_and_retain_order(self):
        from freedirector import prompts
        from freedirector.runtime import servers
        src = video(os.path.join(self.tmp, "before.mp4"), 12)
        new = video(os.path.join(self.tmp, "after.mp4"), 40)
        ask = dict(video=new, against=src, times=[.1, .4, 1.2], question="count")
        pool = [dict(answer_batch_size=2), dict(answer_batch_size=4)]
        with mock.patch.object(servers, "encoders", return_value=pool), \
                mock.patch.object(prompts, "ask_batch", return_value=dict(texts=["2", "3 apples"], batch_size=2)) as many, \
                mock.patch.object(prompts, "ask", return_value=dict(text="4")) as single, \
                mock.patch.object(prompts, "judge_many", return_value=[dict(p_yes=p) for p in (.4, .5, .6)]) as group:
            answer = call("ask", dict(ask, timeout=50))
            a, b = answer["against"], answer["frames"]
            self.assertEqual(many.call_args.kwargs["timeout"], 100)
            self.assertEqual(single.call_args.kwargs["timeout"], 50)
            self.assertEqual(many.call_args.args[0], [[a[0], b[0]], [a[1], b[1]]])
            self.assertEqual(single.call_args.args[0], [a[2], b[2]])
            self.assertEqual([r["number"] for r in answer["answers"]], [2, 3, 4])
            self.assertEqual([r["t"] for r in answer["answers"]], ask["times"])
            self.assertEqual(answer["answer_batches"], [dict(first=0, rows=2, batch_size=2)])
            binary = call("ask", dict(ask, mode="yes_no", timeout=4))          # judgements together, whatever the pool
            group.assert_called_once()
            self.assertEqual(group.call_args.args[0], [[x, y] for x, y in zip(a, b)])
            self.assertEqual(group.call_args.kwargs["timeout"], 12)
            self.assertEqual([x["p_yes"] for x in binary["answers"]], [.4, .5, .6])
            call("ask", dict(video=new, times=ask["times"], question="count", together=True))
            self.assertEqual(single.call_args.args[0], b)
            pool.append({})
            self.assertNotIn("answer_batches", call("ask", ask))
            many.assert_called_once()

    def test_empty_crop_is_actionable(self):
        edit = video(os.path.join(self.tmp, "edit.mp4"), 40)
        with self.assertRaisesRegex(ToolError, "one pixel"):
            call("frames", dict(video=edit, crop=[.1, 0, .1001, .4]))


if __name__ == "__main__":
    unittest.main()
