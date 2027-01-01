# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Multi-shot takes: their shots found near the times the prompt lists (freedirector.codecs.shots, find_shots), and edits of some
frames of some shots (time on branch, repair and detect), every other frame held. No model or GPU.

    python -m unittest tests.media.test_shots
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from freedirector.inference import sampler
from freedirector.codecs import shots
from freedirector.harness import ToolError, call, client, tools
from freedirector.worker import Masks

PROMPT = ("integrated_multimodal_description: [Shot 1] A close-up of a birdwatcher (S1).\n\n"
          "[Shot 2] At 00:05.000, the camera cuts to a wide shot of the lake.\n\n"
          "[Shot 3] At 00:10.000, the camera cuts to the bridge, a black crow flies.\n\n"
          "overall_soundscape: Wind.\n\nnon_diegetic_music: None.")


def three_shots(cuts=(118, 243), n=362, size=(32, 64)):
    """Frames [n, h, w, 3]: three flat shots of their own colour that drift a little every frame."""
    rng = np.random.default_rng(0)
    levels = np.select([np.arange(n) < cuts[0], np.arange(n) < cuts[1]], [60, 170], 110)
    drift = np.cumsum(rng.normal(0, 0.4, n))
    frames = np.clip(levels[:, None, None, None] + drift[:, None, None, None]
                     + rng.normal(0, 3, (n, *size, 3)), 0, 255)
    return frames.astype(np.uint8)


def two_layouts(cut=60, flash=(80, 88), n=120, size=(64, 128)):
    """Frames [n, h, w, 3]: a picture bright to the right, cut at frame `cut` to one bright at the bottom, which a
    flash of light brightens over the frames `flash`, its layout kept."""
    h, w = size
    across = np.tile(np.linspace(40, 140, w), (h, 1))
    down = np.tile(np.linspace(40, 140, h)[:, None], (1, w))
    frames = np.stack([across if i < cut else down for i in range(n)])
    frames[flash[0]:flash[1]] += 110
    return np.repeat(frames[..., None], 3, -1).astype(np.uint8)


class Shots(unittest.TestCase):
    def test_a_planned_cut_takes_the_cut_not_a_flash_of_light_beside_it(self):
        """A flash of light changes the picture more than the cut before it, its layout kept: the planned cut is the
        cut (the toy take: its lightning at 4.625 s took the cut at 3.875 s, and its shot 3 ran on over it)."""
        prompt = "[Shot 1] A wall.\n\n[Shot 2] At 00:02.500, the camera cuts to another wall."
        found = shots.shots(two_layouts(), prompt)
        self.assertEqual([s["frames"] for s in found], [[0, 59], [60, 119]])
        self.assertIn(round(80 / 24, 3), [c["t"] for c in found[1]["other_cuts"]])

    def test_the_prompts_shots_and_their_times(self):
        plan = shots.planned(PROMPT)
        self.assertEqual([(k, t) for k, t, _ in plan], [(1, 0.0), (2, 5.0), (3, 10.0)])
        self.assertTrue(plan[2][2].startswith("the camera cuts to the bridge"))
        self.assertNotIn("overall_soundscape", plan[2][2])

    def test_each_cut_is_found_near_its_planned_time(self):
        found = shots.shots(three_shots(), PROMPT)
        self.assertEqual([(s["shot"], s["frames"]) for s in found], [(1, [0, 117]), (2, [118, 242]), (3, [243, 361])])
        self.assertEqual((found[1]["start"], found[2]["end"]), (round(118 / 24, 3), 15.084))   # the take: 15.0833 s
        self.assertGreater(found[1]["cut_salience"], 5)
        self.assertEqual(found[2]["planned"], 10.0)

    def test_a_prompt_without_shot_times_is_one_shot(self):
        self.assertEqual([s["frames"] for s in shots.shots(three_shots(), "a birdwatcher in the rain")], [[0, 361]])

    def test_a_planned_cut_takes_its_own_cut_after_a_stronger_one_its_window_reaches(self):

        prompt = PROMPT.replace("At 00:05.000", "At 00:00.667").replace("At 00:10.000", "At 00:01.583")
        found = shots.shots(three_shots(cuts=(16, 38), n=56), prompt)
        self.assertEqual([(s["frames"], s.get("planned_shots"), s["other_cuts"]) for s in found],
                         [([0, 15], None, []), ([16, 37], None, []), ([38, 55], None, [])])

    def test_a_planned_cut_with_no_cut_near_it_falls_on_the_one_before(self):

        prompt = PROMPT.replace("At 00:10.000", "At 00:09.000")
        found = shots.shots(two_layouts(cut=118, flash=(0, 0), n=362), prompt)
        self.assertEqual([(s["frames"], s.get("planned_shots")) for s in found], [([0, 117], None), ([118, 361], [2, 3])])

    def test_no_planned_cut_falls_within_a_shots_length_of_another(self):
        """Three planned cuts in 1.5 s: the third's window reaches back past the second's cut to a frame 3 after the
        first's, which only the latest cut kept out of a window, and made a 3-frame shot (the audit's 1-4 frame
        slivers); the third falls on the second's cut instead."""
        salient, d = np.zeros(120), np.zeros(120)
        for frame, level in ((40, 8.0), (43, 12.0), (58, 10.0)):
            salient[frame], d[frame] = level, 40.0
        self.assertEqual(shots.cuts(salient, d, [0.0, 0.75, 1.5, 2.2]), [40, 58, 58])

    def test_a_cut_the_plan_missed_is_named_inside_its_shot(self):
        """Three cuts in the frames, two in the prompt: the third shows up as another cut of the shot it falls in."""
        frames = three_shots()
        frames[300:] = np.clip(frames[300:].astype(int) + 70, 0, 255).astype(np.uint8)
        found = shots.shots(frames, PROMPT)
        self.assertEqual([s["frames"] for s in found], [[0, 117], [118, 242], [243, 361]])
        self.assertEqual([c["t"] for c in found[2]["other_cuts"]], [round(300 / 24, 3)])
        self.assertEqual((found[0]["other_cuts"], found[1]["other_cuts"]), ([], []))


class Window(unittest.TestCase):
    def test_nothing_outside_the_window_even_when_the_mask_spreads_over_frames(self):
        cv = sampler.canvas(192, 128, 362)                          # 107 latent frames over 15.1 s
        spread = {"box": [0.25, 0.25, 0.75, 0.75], "temporal": 3, "feather": 1}
        masks = Masks("cpu")
        m = masks.mask(tools._in_time(spread, [5.0, 10.0]), "src", {}, cv)
        secs = torch.linspace(0, cv.frames / 24, cv.grid[0])
        inside = (secs >= 5.0) & (secs <= 10.0)
        self.assertFalse(m[~inside].any())
        self.assertTrue(m[inside].any(-1).any(-1).all())
        self.assertEqual(tools._in_time(spread, [5.0, 10.0])["feather"], 1)
        self.assertIs(tools._in_time(spread, None), spread)

    def test_the_shots_windows_tile_the_take_to_its_last_frame(self):
        cv = sampler.canvas(192, 128, 362)                          # the last latent frame lies at 15.0833 s
        masks = Masks("cpu")
        found = shots.shots(three_shots(), PROMPT)
        cover = [masks.mask({"box": [0, 0, 1, 1], "time": [s["start"], s["end"]]}, "src", {}, cv)[:, 0, 0]
                 for s in found]
        self.assertTrue(torch.stack(cover).any(0).all())          # every latent frame, the last included
        self.assertFalse((torch.stack(cover).sum(0) > 1).any())   # and in one shot only
        rounded = masks.mask({"box": [0, 0, 1, 1], "time": [10.0, round(362 / 24, 3)]}, "src", {}, cv)
        self.assertTrue(rounded[-1].all())                        # a window rounded down to 15.083 s still ends it


class TimedJobs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE", "OUT"):
            patch = mock.patch.object(client, name, os.path.join(tmp.name, name.lower()))
            patch.start()
            self.addCleanup(patch.stop)
        os.makedirs(os.path.join(client.JOBS, "src"))
        with open(os.path.join(client.JOBS, "src", "record.json"), "w") as f:
            json.dump({"job": {"id": "src", "kind": "generate", "prompt": PROMPT, "seed": 1}, "canvas": [192, 128, 362]},
                      f)

    def test_branch_limits_every_mask_it_edits_by(self):
        box = {"box": [0.2, 0.2, 0.6, 0.6]}
        out = call("branch", {"source": "src", "start": 1, "mask": dict(box, feather=1), "time": [10.0, 15.0],
                              "state_ops": [{"type": "renoise", "seed": 3, "mask": box}],
                              "region_bias": [{"phrase": "black crow", "region": box, "inside": 2}],
                              "margin": {"mask": box, "weight": 1}}, dry_run=True)
        job = out["submit"]
        window = {"box": [0, 0, 1, 1], "time": [10.0, 15.0]}
        self.assertEqual(job["mask"], {"intersect": [box, window], "feather": 1})
        self.assertEqual(job["state_ops"][0]["mask"], {"intersect": [box, window]})
        self.assertEqual(job["region_bias"][0]["region"], {"intersect": [box, window]})
        self.assertEqual(job["margin"]["mask"], {"intersect": [box, window]})

    def test_time_needs_a_mask_and_the_hold(self):
        with self.assertRaisesRegex(ToolError, "give a mask"):
            call("branch", {"source": "src", "start": 1, "time": [0.0, 5.0]}, dry_run=True)
        with self.assertRaisesRegex(ToolError, "until"):
            call("branch", {"source": "src", "start": 1, "mask": {"box": [0, 0, 1, 1]}, "until": 6,
                            "time": [0.0, 5.0]}, dry_run=True)

    def test_repair_and_detect_take_a_window(self):
        box = {"box": [0.2, 0.2, 0.6, 0.6]}
        job = call("repair", {"source": "src", "start": 5, "mask": box, "time": [5.0, 10.0]}, dry_run=True)["submit"]
        self.assertEqual(job["mask"]["intersect"][1]["time"], [5.0, 10.0])
        self.assertEqual(call("detect", {"video": "src", "query": "crow", "time": [10.0, 15.0]}, dry_run=True)["time"],
                         [10.0, 15.0])

    def test_find_shots_on_a_finished_take(self):
        from freedirector.codecs import viz
        viz.write_video(os.path.join(client.JOBS, "src", "video.mp4"), three_shots())
        out = call("find_shots", {"job": "src"})
        self.assertEqual([s["frames"] for s in out["shots"]], [[0, 117], [118, 242], [243, 361]])
        self.assertTrue(os.path.exists(out["sheet"]))
        self.assertNotIn("warnings", out)

    def test_two_planned_cuts_on_one_frame_are_named_and_warned_of(self):
        """The take cut once (frame 118) where the prompt plans cuts at 5.0 and 5.6 s, and again later (frame 300):
        the shot at the cut names both planned shots, the later cut (outside the second planned cut's window) is
        another cut inside it, and find_shots warns that the texts after it may sit one shot off."""
        from freedirector.codecs import viz
        prompt = PROMPT.replace("At 00:10.000", "At 00:05.600")
        found = shots.shots(three_shots(cuts=(118, 300)), prompt)
        self.assertEqual([(s["frames"], s.get("planned_shots")) for s in found], [([0, 117], None), ([118, 361], [2, 3])])
        self.assertEqual([c["t"] for c in found[1]["other_cuts"]], [round(300 / 24, 3)])
        with open(os.path.join(client.JOBS, "src", "record.json"), "w") as f:
            json.dump({"job": {"id": "src", "kind": "generate", "prompt": prompt, "seed": 1}, "canvas": [192, 128, 362]},
                      f)
        viz.write_video(os.path.join(client.JOBS, "src", "video.mp4"), three_shots(cuts=(118, 300)))
        [warning] = call("find_shots", {"job": "src"})["warnings"]
        self.assertIn("planned shots [2, 3] fell on one cut at 4.917 s (2 shots found for 3 planned)", warning)


if __name__ == "__main__":
    unittest.main()
