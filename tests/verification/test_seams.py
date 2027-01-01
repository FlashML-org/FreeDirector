# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Seams where an edit meets the held take, a margin exactly where there is one, and the pixel finishing that keeps
only visible changes (freedirector.vision.seams; the check_seams and finish_edit tools on finished jobs). No model or GPU.

    python -m unittest tests.verification.test_seams
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import av
import numpy as np
import torch

from freedirector.vision import regions, seams
from freedirector.codecs import viz
from freedirector.harness import ToolError, call, client

H, W, N, LAT = 128, 192, 22, 7                 # 6 x 4 cells of 32 px; 22 frames are 7 latent frames


def cells(rows, cols, f=LAT):
    g = torch.zeros(f, H // 32, W // 32, dtype=torch.bool)
    g[:, rows, cols] = True
    return g


REGION = cells(slice(1, 3), slice(2, 4))       # x 64-128, y 32-96


def flat(level=100):
    return np.full((N, H, W, 3), level, np.uint8)


def texture(level=100, phase=0):
    """A fine checkerboard around `level`: re-drawn with the other phase, its means over a latent cell stay."""
    y, x = np.mgrid[:H, :W]
    board = np.where((x + y + phase) % 2 == 0, level + 20, level - 20).astype(np.uint8)
    return np.repeat(np.broadcast_to(board[None, ..., None], (N, H, W, 1)), 3, -1).copy()


def seam_cells(a, b, region=REGION):
    """(cuts, halos, step): the cells with a visible step that has new content behind it, those without."""
    step, new, _ = seams.scores(a, b, seams.grid_pixels(region, H, W))
    cut = torch.nan_to_num(seams.cut(step, new), nan=0.0) >= seams.VISIBLE
    return cut, (torch.nan_to_num(step, nan=0.0) >= seams.VISIBLE) & ~cut, step


class Measure(unittest.TestCase):
    def test_delta_e_preserves_channel_norm_near_histogram_edges(self):
        rng = torch.Generator().manual_seed(9)
        x = torch.randn(2, 3, 101, 157, generator=rng) * 40
        # Compare against the reference channel reduction on the same device.
        torch.testing.assert_close(seams._delta_e(x), x.norm(dim=1), rtol=2e-7, atol=0)

    def test_nearest_uses_a_sufficient_distance_type_and_skips_empty_frames(self):
        seed = torch.zeros(1, 47000, dtype=torch.bool)
        seed[0, 0] = True
        near, close = seams.nearest(seed, 2)
        self.assertEqual(near.dtype, torch.int64)
        self.assertEqual(close.sum().item(), 3)
        self.assertFalse(seams.nearest(torch.zeros(8, 8, dtype=torch.bool), 8)[1].any())
        tiny = torch.zeros(9, 12, dtype=torch.bool)
        tiny[3, 6] = True
        self.assertTrue(seams.nearest(tiny, 14)[1].all())

    def test_lab_of_known_colours(self):
        px = torch.tensor([[0, 0, 0], [255, 255, 255], [255, 0, 0]], dtype=torch.float32).T.reshape(1, 3, 1, 3)
        torch.testing.assert_close(seams.lab(px)[0, :, 0].T, torch.tensor(
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [53.24, 80.09, 67.20]]), atol=0.05, rtol=0)

    def test_box_sums_match_a_direct_sum(self):
        x = torch.rand(2, 1, 9, 11)
        direct = torch.nn.functional.avg_pool2d(x, 5, 1, 2, divisor_override=1)
        torch.testing.assert_close(seams.box(x, 2), direct, rtol=1e-5, atol=1e-5)

    def test_nearest_finds_the_closest_seed_pixel(self):
        seed = torch.zeros(40, 50, dtype=torch.bool)
        seed[10:14, 5:30] = True
        seed[30, 44] = True
        near, close = seams.nearest(seed, 20)
        ys, xs = torch.nonzero(seed, as_tuple=True)
        grid = torch.stack(torch.meshgrid(torch.arange(40), torch.arange(50), indexing="ij"))
        best = ((grid[0, ..., None] - ys) ** 2 + (grid[1, ..., None] - xs) ** 2).min(-1).values
        found = (near[0] - grid[0]) ** 2 + (near[1] - grid[1]) ** 2
        self.assertTrue(torch.equal(found, best))
        self.assertTrue(torch.equal(close, best <= 400))

    def test_the_rim_inside_and_the_held_strip_past_the_feather(self):
        inside, outside = seams.strips(seams.to_pixels(REGION, 1, H, W), ring=16)
        ys, xs = np.nonzero(inside[0].numpy())
        self.assertEqual((xs.min(), xs.max(), ys.min(), ys.max()), (64, 127, 32, 95))
        self.assertFalse(inside[0, 40:88, 72:120].any())                 # deeper than half a latent cell
        ys, xs = np.nonzero(outside[0].numpy())
        self.assertEqual((xs.min(), xs.max(), ys.min(), ys.max()), (40, 151, 8, 119))
        self.assertFalse(outside[0, 16:112, 48:144].any())               # the feather: blended, not held

    def test_difference_ignores_redrawn_texture_and_sees_new_light(self):
        a, b = texture(), texture(phase=1)
        b[:, 40:80, 60:100] = 160
        d = seams.differences(a, b)
        self.assertTrue((d[:, 48:72, 68:92] > 20).all())
        self.assertTrue((d[:, :, :40] < 1).all() and (d[:, 100:] < 1).all())

    def test_otsu_splits_two_groups(self):
        values = torch.cat([torch.rand(900) * 4, 30 + torch.rand(100) * 10])
        self.assertTrue(4 <= seams.otsu(values) <= 30)
        self.assertEqual(seams.otsu(torch.zeros(5)), 0.0)


class Scores(unittest.TestCase):
    def test_an_edit_that_changes_nothing_has_no_seam(self):
        cut, halo, step = seam_cells(flat(), flat())
        self.assertTrue((~torch.isnan(step)).any())
        self.assertFalse(cut.any() or halo.any())

    def test_a_subject_cut_at_the_right_edge_is_a_cut_there_only(self):
        b = flat()
        b[:, 40:88, 96:128] = 220                  # reaches the region's right edge (x 128), not its left or top
        cut, _, _ = seam_cells(flat(), b)
        self.assertTrue(cut[:, 1:3, 4].all())      # the held cells just right of the region
        self.assertFalse(cut[:, :, :2].any())      # nothing left of it
        self.assertFalse(cut[:, 3].any())          # nor below

    def test_a_subject_inside_the_edge_is_no_seam(self):
        b = flat()
        b[:, 44:84, 76:116] = 220                  # 12 px inside every edge: the rim is background
        cut, halo, _ = seam_cells(flat(), b)
        self.assertFalse(cut.any() or halo.any())

    def test_background_redrawn_a_little_off_is_a_halo_not_a_cut(self):
        b = flat()
        b[:, 32:96, 64:128] = 115                  # the region's background re-drawn delta E 6 lighter ...
        b[:, 44:84, 76:116] = 220                  # ... around the new subject, which stays inside
        cut, halo, _ = seam_cells(flat(), b)
        self.assertFalse(cut.any())
        self.assertTrue(halo[:, 1:3, 1].all() and halo[:, 1:3, 4].all())

    def test_redrawn_texture_is_no_seam(self):
        a, b = texture(), texture()
        b[:, 32:96, 64:128] = texture(phase=1)[:, 32:96, 64:128]
        cut, halo, _ = seam_cells(a, b)
        self.assertFalse(cut.any() or halo.any())

    def test_new_light_up_to_the_edge_is_a_cut_all_round(self):
        b = flat()
        b[:, 32:96, 64:128] = 140                  # the region lit, the held background not
        cut, _, _ = seam_cells(flat(), b)
        self.assertTrue(cut[:, 1:3, 1].all() and cut[:, 1:3, 4].all())
        self.assertTrue(cut[:, 0, 2:4].all() and cut[:, 3, 2:4].all())

    def test_an_edge_the_take_already_has_is_no_seam(self):
        a = flat()
        a[:, :, 128:] = 200                        # the take's own boundary at the region's right edge
        cut, halo, _ = seam_cells(a, a.copy())
        self.assertFalse(cut.any() or halo.any())
        b = a.copy()
        b[:, 32:96, 64:128] = 60                   # the edit darkens the region: a new step on its left side
        self.assertTrue(seam_cells(a, b)[0][:, 1:3, 1].all())

    def test_a_cut_in_some_frames_is_scored_in_those_latent_frames(self):
        b = flat()
        b[:10, 40:88, 96:128] = 220                # video frames 0-9: latent frames 0-2 and one frame of 3
        cut, _, _ = seam_cells(flat(), b)
        self.assertTrue(cut[:2, 1:3, 4].all())
        self.assertFalse(cut[4:].any())


class Margin(unittest.TestCase):
    def setUp(self):
        self.score = torch.full((LAT, 4, 6), float("nan"))
        self.score[3, 1, 4] = 30.0                 # one seam, right of the region in latent frame 3
        self.score[3, 2, 4] = 2.0                  # an edge cell under the threshold

    def test_exactly_the_seam_cells_in_their_latent_frames(self):
        self.assertEqual(torch.nonzero(seams.margin(self.score, REGION)).tolist(), [[3, 1, 4]])
        self.assertEqual(seams.excess(self.score), 25.0)

    def test_never_inside_the_edited_area_and_joined_to_the_previous_margin(self):
        edited = REGION.clone()
        edited[3, 1, 4] = True                     # the subject's area already covers it
        self.assertFalse(seams.margin(self.score, edited).any())
        band = seams.margin(self.score, REGION, previous=cells(1, 1))
        self.assertEqual(int(band.sum()), LAT + 1)


class Finish(unittest.TestCase):
    def test_the_edit_on_what_is_kept_fading_over_a_latent_cell(self):
        kept = torch.zeros(1, H, W, dtype=torch.bool)
        kept[0, 40:80, 60:100] = True
        weight = seams.alpha(kept)
        self.assertTrue((weight[0, 40:80, 60:100] == 1).all())
        self.assertTrue((weight[0, :, :44] == 0).all() and (weight[0, :, 116:] == 0).all())   # 16 px past it
        row = weight[0, 60, 100:116].numpy()
        self.assertTrue((np.diff(row) <= 0).all() and 0 < row[8] < 1)
        out = seams.finish(flat(10)[:1], flat(250)[:1], weight)
        self.assertEqual((out[0, 60, 80].tolist(), out[0, 60, 0].tolist()), ([250] * 3, [10] * 3))

    def opened(self):
        m = torch.zeros(N, H, W, dtype=torch.bool)
        m[:, 16:112, 32:160] = True                # what the edit re-rendered
        return m

    def test_a_trimmed_edit_keeps_new_content_fades_fainter_and_sets_back_the_rest(self):
        diff = torch.full((N, H, W), 8.0)          # re-drawn: under LOW x the content threshold
        diff[:, 48:80, 64:96] = 50.0               # new content
        diff[:, 48:80, 128:160] = 20.0             # fainter, a shadow
        weight = seams.matte(diff, self.opened(), 30.0)
        self.assertTrue((weight[:, 48:80, 64:96] == 1).all())
        shadow = weight[:, 56:72, 136:152]
        self.assertTrue(((shadow > 0) & (shadow < 1)).all())
        self.assertTrue((weight[:, 16:24, 32:48] == 0).all())                # re-drawn, far from both
        self.assertTrue((weight[:, :, :16] == 0).all())                      # held

    def test_a_trimmed_edit_keeps_a_subject_the_colour_of_the_take_and_holds_each_pixel_a_frame(self):
        diff = torch.zeros(N, H, W)
        diff[10, 48:80, 96:128] = 50.0             # new content in video frame 10 only
        keep = torch.zeros(N, H, W, dtype=torch.bool)
        keep[:, 48:80, 40:64] = True               # a subject the take's own colour, named by its pixels
        weight = seams.matte(diff, self.opened(), 30.0, keep)
        self.assertTrue((weight[9:12, 48:80, 96:128] == 1).all())           # its edge does not flicker
        self.assertTrue((weight[[8, 12], 48:80, 96:128] == 0).all())
        self.assertTrue((weight[:, 48:80, 40:64] == 1).all())
        self.assertTrue((seams.matte(diff, self.opened(), 30.0)[:, 48:80, 40:64] == 0).all())

    def test_a_trimmed_edit_keeps_a_named_subjects_thin_parts(self):
        keep = torch.zeros(N, H, W, dtype=torch.bool)
        keep[:, 40:88, 100:106] = True             # a gripper's finger, 6 px wide: under one latent cell
        weight = seams.matte(torch.zeros(N, H, W), self.opened(), 30.0, keep)
        self.assertTrue((weight[:, 40:88, 100:106] == 1).all())


class LatentTime(unittest.TestCase):
    def test_a_video_frame_maps_to_the_latent_frame_that_decodes_it(self):
        """A 481-frame take is 142 latent frames in VAE chunks of 17 frames: latent 5c decodes frame 17c alone,
        5c + j frames 17c + 4j - 3 .. 17c + 4j (the linear map put frame 373 on latent 110, which decodes frame 374
        only: e19's latents 110-132 changed and its frame 373 did not, so the finish's layer was a frame group off)."""
        lat = seams.latent_of(481, 142)
        self.assertEqual([lat[f] for f in (0, 1, 4, 5, 16, 17, 373, 374, 375, 390, 391, 476, 480)],
                         [0, 1, 1, 2, 4, 5, 109, 110, 111, 114, 115, 140, 141])
        for k in range(142):
            frames = [f for f, l in enumerate(lat) if l == k]
            self.assertEqual(frames, list(range(frames[0], frames[0] + (1 if k % 5 == 0 else 4))))

    def test_a_grid_of_another_frame_count_maps_linearly(self):
        self.assertEqual(seams.latent_of(5, 3), [0, 0, 1, 2, 2])
        self.assertEqual(viz.latent_index(12, 21, 6), 3)


def write_video(path, frames):
    """A lossless mp4 (H.264, crf 0, 4:4:4) of uint8 frames [N, H, W, 3]."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with av.open(path, "w") as c:
        s = c.add_stream("libx264", rate=24)
        s.height, s.width, s.pix_fmt, s.options = H, W, "yuv444p", {"crf": "0"}
        for fr in frames:
            for packet in s.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                c.mux(packet)
        for packet in s.encode():
            c.mux(packet)


class Tools(unittest.TestCase):
    """check_seams and finish_edit on a finished repair of a 6 x 4-cell take."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE", "OUT"):
            patch = mock.patch.object(client, name, os.path.join(tmp.name, name.lower()))
            patch.start()
            self.addCleanup(patch.stop)
        self.box = {"box": [2 / 6, 0.25, 4 / 6, 0.75]}                     # REGION's cells
        self.job("src", flat(), {"job": {"id": "src", "kind": "generate"}, "canvas": [W, H, N]})

    def job(self, name, frames, record):
        write_video(os.path.join(client.JOBS, name, "video.mp4"), frames)
        with open(os.path.join(client.JOBS, name, "record.json"), "w") as f:
            json.dump(record, f)

    def repair(self, name, frames, source="src", **fields):
        self.job(name, frames, {"job": {"id": name, "kind": "repair", "source": source, "start": 5,
                                        "mask": dict(self.box, feather=1), **fields}})

    def band_file(self, band):
        path = os.path.join(client.OUT, "masks", "band.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(band, path)
        return path

    def test_check_seams_proposes_a_margin_only_where_the_subject_is_cut(self):
        b = flat()
        b[:, 40:88, 96:128] = 220
        self.repair("cut", b)
        out = call("check_seams", {"edited": "cut"})
        self.assertGreater(out["seam_cells"], 0)
        band = torch.load(out["margin"]["mask"]["file"])
        self.assertEqual(out["margin"]["weight"], 1)
        self.assertTrue(band[:, 1:3, 4].all() and int(band.sum()) == 2 * LAT)
        self.assertTrue(os.path.exists(out["sheet"]))
        self.repair("clean", flat())
        clean = call("check_seams", {"edited": "clean"})
        self.assertEqual((clean["margin"], clean["seam_excess"]), (None, 0.0))

    def test_a_halo_gets_no_margin(self):
        b = flat()
        b[:, 32:96, 64:128] = 115
        b[:, 44:84, 76:116] = 220
        self.repair("halo", b)
        out = call("check_seams", {"edited": "halo"})
        self.assertEqual((out["seam_cells"], out["margin"]), (0, None))
        self.assertGreater(out["halo_cells"], 0)
        self.assertGreater(out["content_threshold"], 6)

    def test_a_rerun_with_the_margin_is_checked_at_the_margins_edge(self):
        b = flat()
        b[:, 40:88, 96:160] = 220                  # the subject reaches through the margin cell too
        path = self.band_file(cells(slice(1, 3), 4))
        self.repair("rerun", b, margin={"mask": {"file": path}, "weight": 1})
        grown = torch.load(call("check_seams", {"edited": "rerun"})["margin"]["mask"]["file"])
        self.assertTrue(grown[:, 1:3, 4].all() and grown[:, 1:3, 5].all())   # kept, and the next cell out
        self.assertFalse(grown[:, :, :2].any())

    def test_finish_edit_keeps_visible_changes_and_restores_redrawn_texture(self):
        a = texture()
        self.job("tex", a, {"job": {"id": "tex", "kind": "generate"}, "canvas": [W, H, N]})
        b = texture(phase=1)                       # everything the edit re-rendered comes back re-drawn
        b[:, 32:96, 64:128] = 180                  # the new subject in its region
        b[:, 36:52, 132:146] = 200                 # its glow, past the region in the margin
        path = self.band_file(cells(slice(1, 4), slice(4, 6)))
        self.repair("fin", b, source="tex", margin={"mask": {"file": path}, "weight": 1})
        out = call("finish_edit", {"edited": "fin"})
        f = viz.read_video(out["video"]).astype(int)
        self.assertEqual(f.shape, (N, H, W, 3))
        self.assertLessEqual(np.abs(f[:, 40:90, 70:120] - 180).max(), 2)            # the region: the edit
        self.assertLessEqual(np.abs(f[:, 38:50, 134:144] - 200).max(), 2)           # the glow: the edit
        restored = f[:, 100:, 164:]                # re-drawn texture: the take's, through a lossy encoder
        self.assertLess(np.abs(restored - a[:, 100:, 164:]).mean(), 3)
        self.assertGreater(np.abs(restored - b[:, 100:, 164:]).mean(), 30)
        self.assertLess(np.abs(f[:, :, :40] - a[:, :, :40]).mean(), 3)              # held: the take
        self.assertGreater(out["band_set_back"], 0.5)
        self.assertTrue(os.path.exists(out["sheet"]))

    def test_finish_edit_costs_an_edits_detail_no_more_than_composites_encode(self):
        b = flat()
        b[:, 32:96, 64:128] = np.random.default_rng(0).integers(60, 200, (N, 64, 64, 1), dtype=np.uint8)
        self.repair("detail", b)                   # fine detail in the region, the take elsewhere
        out = call("finish_edit", {"edited": "detail"})
        own = os.path.join(client.OUT, "own.mp4")
        viz.write_video(own, b, crf=12)
        inner = (slice(None), slice(40, 88), slice(72, 120))
        cost = [np.abs(viz.read_video(p).astype(int)[inner] - b[inner]).mean() for p in (out["video"], own)]
        self.assertLessEqual(cost[0], 1.05 * cost[1])

    def test_finish_edit_trimmed_sets_the_region_back_too_where_it_only_redrew_it(self):
        a = texture()
        self.job("tex", a, {"job": {"id": "tex", "kind": "generate"}, "canvas": [W, H, N]})
        b = texture(phase=1)                       # the region comes back re-drawn ...
        b[:, 48:80, 80:112] = 180                  # ... around a new subject smaller than it
        box = {"box": [1 / 6, 0, 5 / 6, 1], "feather": 1}                   # x 32-160, every row
        for name in ("whole", "trim"):
            self.repair(name, b, source="tex", mask=box)
        whole, out = call("finish_edit", {"edited": "whole"}), call("finish_edit", {"edited": "trim", "trim": True})
        fw, ft = (viz.read_video(o["video"]).astype(int) for o in (whole, out))
        far = (slice(None), slice(0, 16), slice(32, 48))                     # in the region, away from the subject
        self.assertLess(np.abs(ft[far] - a[far]).mean(), 3)                  # trimmed: the take's
        self.assertGreater(np.abs(fw[far] - a[far]).mean(), 30)              # kept whole: the re-draw
        self.assertLessEqual(np.abs(ft[:, 52:76, 84:108] - 180).max(), 2)    # the subject: the edit
        self.assertGreater(out["region_set_back"], 0.5)
        self.assertNotIn("region_set_back", whole)

    def test_finish_edit_trimmed_keeps_each_tracked_subject_of_a_union(self):
        a = texture()
        self.job("tex", a, {"job": {"id": "tex", "kind": "generate"}, "canvas": [W, H, N]})
        b = texture(phase=1)                       # the region re-drawn, two thin subjects a little off the take
        keep = []
        for k, x in enumerate((60, 120)):
            b[:, 40:88, x:x + 6] = 106
            px = np.zeros((N, H, W), bool)
            px[:, 40:88, x:x + 6] = True
            lat = torch.zeros(LAT, H // 16, W // 16, dtype=torch.bool)
            lat[:, 2:6, 2:10] = True               # its latent cells, x 32-160, y 32-96
            path = os.path.join(client.OUT, "masks", f"subject{k}.pt")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(lat, path)
            regions.save_pixels(path[:-3] + "_px.npz", px)
            keep.append({"latent_file": path})
        self.repair("two", b, source="tex", mask={"box": [1 / 6, 0, 5 / 6, 1], "feather": 1})
        out = call("finish_edit", {"edited": "two", "trim": True, "keep": {"union": keep}})
        fin = viz.read_video(out["video"]).astype(int)
        for x in (60, 120):
            self.assertLess(np.abs(fin[:, 44:84, x + 1:x + 5] - 106).mean(), 3)      # each subject: the edit's
        between = (slice(None), slice(44, 84), slice(86, 100))                     # in their cells, off both
        self.assertLess(np.abs(fin[between] - a[between]).mean(), 3)

    def test_finish_edit_takes_query_or_keep_and_a_dry_run_writes_nothing(self):
        self.repair("r", flat())
        with self.assertRaisesRegex(ToolError, "not both"):
            call("finish_edit", {"edited": "r", "query": "cat", "keep": self.box})
        self.assertTrue(call("finish_edit", {"edited": "r", "keep": self.box}, dry_run=True)["dry_run"])
        tracked = call("finish_edit", {"edited": "r", "query": "robot arm"}, dry_run=True)["notes"][0]["detector"]
        self.assertTrue(tracked["all"] and tracked["track"])          # archive/robot-arms: both arms, not the surest
        self.assertFalse(os.path.exists(os.path.join(client.OUT, "finish")))
        self.assertTrue(call("check_seams", {"edited": "planned"}, dry_run=True)["dry_run"])

    def test_an_edit_list_is_checked_over_every_edits_region(self):
        b = flat()
        b[:, 40:88, 96:128] = 220
        self.repair("cut", b)
        halves = [{"name": name, "start": 1, "mask": {"box": box, "feather": 1}}
                  for name, box in (("left", [2 / 6, 0.25, 3 / 6, 0.75]), ("right", [3 / 6, 0.25, 4 / 6, 0.75]))]
        self.job("list", b, {"job": {"id": "list", "kind": "branch", "source": "src", "start": 1, "edits": halves}})
        one, two = call("check_seams", {"edited": "cut"}), call("check_seams", {"edited": "list"})
        for key in ("seam_cells", "halo_cells", "region_share", "margin_share"):
            self.assertEqual(one[key], two[key], key)
        self.assertGreater(two["seam_cells"], 0)

    def test_a_refined_edit_is_checked_where_its_last_refine_left_it(self):
        edit = {"name": "new", "start": 1, "mask": {"box": [0, 0, 1, 1], "feather": 1},
                "refine": {"at": 3, "query": "cube", "margin": 1}}
        self.job("refined", flat(), {"job": {"id": "refined", "kind": "branch", "source": "src", "start": 1,
                                             "edits": [edit]}, "refines": [{"edit": "new", "step": 3}]})
        keep = REGION.repeat_interleave(2, 1).repeat_interleave(2, 2)       # on the 16 px latent grid
        torch.save(keep, os.path.join(client.JOBS, "refined", "refine_new_s3_region.pt"))
        out = call("check_seams", {"edited": "refined"})
        self.assertEqual(out["region_share"], round(float(REGION.float().mean()), 4))

    def test_finishing_a_chain_keeps_every_passs_region(self):
        """A repair made on another: the first one's region (a small change) is kept with the last one's (a large
        one), not set back for falling under the split the large change sets."""
        a = texture()
        self.job("tex", a, {"job": {"id": "tex", "kind": "generate"}, "canvas": [W, H, N]})
        first = a.copy()
        first[:, 32:96, 64:128] = 120                             # the first repair's region: a small change
        self.repair("first", first, source="tex")
        last = first.copy()
        last[:, 32:96, 0:32] = 250                                # the last repair's: a large one
        self.job("last", last, {"job": {"id": "last", "kind": "repair", "source": "first", "start": 5,
                                        "mask": {"box": [0, 0.25, 1 / 6, 0.75], "feather": 1}}})
        f = viz.read_video(call("finish_edit", {"edited": "last", "original": "tex"})["video"]).astype(int)
        self.assertLessEqual(np.abs(f[:, 40:90, 70:120] - 120).max(), 3)             # the first repair kept
        self.assertLessEqual(np.abs(f[:, 40:90, 4:24] - 250).max(), 3)               # the last repair kept

    def test_a_latent_edit_is_checked_over_its_source_runs_region_and_its_ops(self):
        """A kNN fill after a repair: the chain re-rendered the repair's four cells and the fill's one."""
        b = flat()
        b[:, 40:88, 96:128] = 220
        self.repair("cut", b)
        fill = {"type": "fill", "method": "knn", "mask": {"box": [0, 0, 1 / 6, 0.25]}}
        self.job("filled", b, {"job": {"id": "filled", "kind": "latent_edit", "source": "cut", "ops": [fill]}})
        out = call("check_seams", {"edited": "filled", "original": "src"})
        self.assertEqual(out["region_share"], round(5 / 24, 4))
        self.job("bare", flat(), {"job": {"id": "bare", "kind": "latent_edit", "source": "src", "ops": [fill]}})
        self.assertEqual(call("check_seams", {"edited": "bare"})["region_share"], round(1 / 24, 4))

    def test_a_masks_overlay_shows_its_span_and_its_coverage_says_where(self):
        """A mask in latent frames 3-4 only, on the right third: every frame of its overlay is one where it has
        cells, and its coverage gives its horizontal extent and seconds."""
        from freedirector.harness import tools
        tok = torch.zeros(LAT, H // 32, W // 32, dtype=torch.bool)
        tok[3:5, 1:3, 4:6] = True
        cov = tools._coverage(tok, N)
        times = tools._latent_times(LAT, N)
        self.assertEqual((cov["x_range"], cov["span_s"]), ([round(4 / 6, 3), 1.0], [times[3], times[4]]))
        titles, panel = [], viz.panel
        with mock.patch.object(viz, "panel", lambda img, title, size: titles.append(title) or panel(img, title, size)):
            tools._overlay(tok, os.path.join(client.JOBS, "src", "video.mp4"), os.path.join(client.OUT, "o.png"))
        self.assertTrue(titles)
        self.assertTrue(all(t.endswith(" 4 cells") for t in titles), titles)

    def test_an_edit_without_a_held_part_has_no_seams(self):
        self.job("whole", flat(), {"job": {"id": "whole", "kind": "branch", "source": "src", "start": 1}})
        with self.assertRaisesRegex(ToolError, "no seams"):
            call("check_seams", {"edited": "whole"})


if __name__ == "__main__":
    unittest.main()
