# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Regression tests for visible-interval observation timing in ground()."""
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from freedirector.edit.values import Grounded
from freedirector.harness import client
from freedirector.harness.targeting import grounding
from freedirector.harness import tools
from freedirector.harness.verification import verify
from freedirector.harness.registry import call


def _frames(n=56, size=32):
    return np.zeros((n, size, size, 3), dtype=np.uint8)


def _write_record(root, job_id, job, canvas, **extra):
    folder = os.path.join(root, "jobs", job_id)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "record.json"), "w") as fh:
        json.dump({"job": {"id": job_id, **job}, "canvas": list(canvas), **extra}, fh)


class GroundVisibleTiming(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = self.tmp.name
        for attr, val in (("OUT", self.home), ("JOBS", os.path.join(self.home, "jobs"))):
            p = mock.patch.object(client, attr, val)
            p.start()
            self.addCleanup(p.stop)

    def _run_ground(self, video, find_shots_out, *, shots=None, judge="qwen3-vl", pick=None, observed_capture=None):
        from freedirector import prompts
        from freedirector.runtime import servers
        from freedirector.codecs import viz

        def fake_ground(_per, _judge, _frames_arr, words, shot_list, _png, query=None, group=None, *_rest):
            if observed_capture is not None:
                observed_capture.append([list(s) for s in shot_list])
            return {
                "words": words, "query": query or "person", "context": None, "group": bool(group),
                "shots": [{
                    "shot": list(s), "found": True, "t": round((s[0] + s[1]) / 2, 2),
                    "members": [{"point": [0.5, 0.5, round((s[0] + s[1]) / 2, 3)],
                                 "box": [0.4, 0.4, 0.6, 0.6], "yes": 0.9, "image": "p.png",
                                 "followed": [s[0], s[1]], "confirm": [{"t": s[0], "box": [0.4, 0.4, 0.6, 0.6], "p_yes": 0.9}]}],
                    "chosen_by": "yes", "others": [], "ambiguous": False, "verified": True, "tried": [],
                } for s in shot_list],
            }

        def fake_offered(_per, _frames_arr, words, shot_list, _sheet, query=None, group=None):
            if observed_capture is not None:
                observed_capture.append([list(s) for s in shot_list])
            return {
                "words": words, "query": query or "person", "context": None, "group": bool(group),
                "shots": [{
                    "shot": list(s), "found": True, "t": round((s[0] + s[1]) / 2, 2),
                    "members": [], "chosen_by": "agent", "others": [], "ambiguous": False, "verified": False,
                    "tried": [], "candidates": [{"point": [0.5, 0.5, round((s[0] + s[1]) / 2, 3)],
                                                 "box": [0.4, 0.4, 0.6, 0.6]}], "sheets": ["s.png"],
                } for s in shot_list],
            }

        def fake_picked(_per, _frames_arr, query, points, window, _png):
            if observed_capture is not None:
                observed_capture.append([list(window)])
            return {
                "shot": list(window), "found": True, "t": round(points[0][2], 2),
                "members": [{"point": list(points[0]), "box": [0.4, 0.4, 0.6, 0.6], "image": "p.png",
                             "followed": [window[0], window[1]],
                             "confirm": [{"t": window[0], "box": [0.4, 0.4, 0.6, 0.6], "image": "c.png"}]}],
                "chosen_by": "agent", "others": [], "ambiguous": False, "verified": False,
            }

        args = {"video": video, "words": "the skater"}
        if shots is not None:
            args["shots"] = shots
        if judge != "qwen3-vl":
            args["judge"] = judge
        if pick is not None:
            args["pick"] = pick
        with mock.patch.object(tools, "_existing_video", return_value="v.mp4"), \
                mock.patch.object(tools, "_device", return_value=("cuda:0", [0], False)), \
                mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(tools, "_perception", return_value=None), \
                mock.patch.object(viz, "read_video", return_value=_frames(56)), \
                mock.patch.object(prompts, "judge"), \
                mock.patch.object(tools, "find_shots", return_value={"shots": find_shots_out}), \
                mock.patch.object(grounding, "ground", side_effect=fake_ground), \
                mock.patch.object(grounding, "offered", side_effect=fake_offered), \
                mock.patch.object(grounding, "picked", side_effect=fake_picked):
            return call("ground", args)

    def test_default_ground_clips_observation_to_visible_frames_and_preserves_working_shot(self):
        """A 56-frame import with 16 tail frames observes [0, 40) while keeping shot=[0.0, 2.334] for rendering."""
        _write_record(self.home, "import_skater", {"kind": "import", "path": "/tmp/skater.mp4", "start_s": 0.0},
                      [896, 480, 56], tail_frames=16)
        seen = []
        res = self._run_ground("import_skater", [{"start": 0.0, "end": 2.334}], observed_capture=seen)
        self.assertEqual(seen, [[[0.0, 1.667]]])
        self.assertEqual(res["shots"][0]["shot"], [0.0, 2.334])
        self.assertEqual(res["shots"][0]["observed_shot"], [0.0, 1.667])
        # Verify grounding._samples on the clipped window never touches tail frames [40..55].
        sampled = list(grounding._samples(seen[0][0], 56))
        self.assertEqual(sampled, [20, 10, 30])
        self.assertTrue(all(0 <= idx < 40 for idx in sampled))

    def test_multishot_import_preserves_interior_cuts_and_drops_tail_only_shot(self):
        _write_record(self.home, "imp_cut", {"kind": "import", "path": "/tmp/cut.mp4", "start_s": 1.25},
                      [896, 480, 56], tail_frames=16)
        seen = []
        res = self._run_ground(
            "imp_cut",
            [{"start": 0.0, "end": 0.834}, {"start": 0.833, "end": 2.334}, {"start": 1.75, "end": 2.334}],
            observed_capture=seen,
        )
        self.assertEqual(seen, [[[0.0, 0.834], [0.833, 1.667]]])
        self.assertEqual([s["shot"] for s in res["shots"]], [[0.0, 0.834], [0.833, 2.334]])
        self.assertNotIn("observed_shot", res["shots"][0])
        self.assertEqual(res["shots"][1]["observed_shot"], [0.833, 1.667])

    def test_same_length_descendant_inherits_tail_while_trimmed_child_does_not(self):
        _write_record(self.home, "imp_root", {"kind": "import", "path": "/tmp/src.mp4", "start_s": 0.0},
                      [896, 480, 56], tail_frames=16)
        _write_record(self.home, "imp_take1", {"kind": "import", "path": "/tmp/t1.mp4", "noise_from": "imp_root"},
                      [896, 480, 56], tail_frames=0)
        _write_record(self.home, "branch_1", {"kind": "branch", "source": "imp_root"}, [896, 480, 56])
        _write_record(self.home, "imp_trim", {"kind": "import", "path": "/tmp/trim.mp4", "noise_from": "imp_root",
                                              "start_s": 0.5}, [896, 480, 39], tail_frames=0)
        for job_id, expected in (("imp_take1", [[0.0, 1.667]]), ("branch_1", [[0.0, 1.667]]),
                                 ("imp_trim", [[0.0, 1.625]])):
            seen = []
            full_end = 2.334 if job_id != "imp_trim" else 1.625
            res = self._run_ground(job_id, [{"start": 0.0, "end": full_end}], observed_capture=seen)
            self.assertEqual(seen, [expected], job_id)
            self.assertEqual(res["shots"][0]["shot"], [0.0, full_end], job_id)
        # Parent record remains untouched on disk.
        self.assertEqual(client.record("imp_root")["tail_frames"], 16)

    def test_legacy_import_without_recorded_tail_falls_back_to_import_tail(self):
        dummy_src = os.path.join(self.home, "legacy.mp4")
        with open(dummy_src, "wb") as fh:
            fh.write(b"")
        _write_record(self.home, "imp_old", {"kind": "import", "path": dummy_src, "start_s": 0.5}, [896, 480, 56])
        seen = []
        with mock.patch("freedirector.codecs.clip.import_tail", return_value=8) as mocked_tail:
            res = self._run_ground("imp_old", [{"start": 0.0, "end": 2.334}], observed_capture=seen)
        mocked_tail.assert_called_once()
        self.assertEqual(seen, [[[0.0, 2.0]]])
        self.assertEqual(res["shots"][0]["shot"], [0.0, 2.334])
        self.assertEqual(res["shots"][0]["observed_shot"], [0.0, 2.0])

    def test_explicit_windows_imports_without_tail_generated_and_raw_files_stay_unchanged(self):
        _write_record(self.home, "imp_tail", {"kind": "import", "path": "/tmp/a.mp4", "start_s": 0.0},
                      [896, 480, 56], tail_frames=16)
        _write_record(self.home, "imp_clean", {"kind": "import", "path": "/tmp/b.mp4", "start_s": 0.0},
                      [896, 480, 56], tail_frames=0)
        _write_record(self.home, "gen_1", {"kind": "generate", "prompt": "a dog"}, [896, 480, 56])

        # Explicit shots stay strictly in force even on a tailed import.
        seen = []
        res = self._run_ground("imp_tail", [{"start": 0.0, "end": 2.334}], shots=[[0.25, 2.2]], observed_capture=seen)
        self.assertEqual(seen, [[[0.25, 2.2]]])
        self.assertEqual(res["shots"][0]["shot"], [0.25, 2.2])
        self.assertNotIn("observed_shot", res["shots"][0])

        # Clean import without tail, generated take, and non-job file path remain unchanged.
        for video in ("imp_clean", "gen_1", "/tmp/plain.mp4"):
            seen = []
            res = self._run_ground(video, [{"start": 0.0, "end": 2.334}], observed_capture=seen)
            self.assertEqual(seen, [[[0.0, 2.334]]], video)
            self.assertNotIn("observed_shot", res["shots"][0], video)

    def test_agent_judge_pick_uses_observed_shot_and_preserves_full_working_shot(self):
        _write_record(self.home, "import_skater", {"kind": "import", "path": "/tmp/skater.mp4", "start_s": 0.0},
                      [896, 480, 56], tail_frames=16)
        seen = []
        offer = self._run_ground("import_skater", [{"start": 0.0, "end": 2.334}], judge="agent", observed_capture=seen)
        self.assertEqual(seen, [[[0.0, 1.667]]])
        shot_rec = {**offer["shots"][0], "number": 1}
        g = Grounded("the skater", "person", False, (shot_rec,), (), None, "import_skater")

        followed_windows = []

        def fake_followed(video, words, query, window, points):
            followed_windows.append(list(window))
            return {
                "shot": list(window), "found": True, "t": points[0][2],
                "members": [{"point": list(points[0]), "box": [0.4, 0.4, 0.6, 0.6], "image": "p.png",
                             "followed": [0.0, 1.667], "confirm": [{"t": 0.292, "box": [0.4, 0.4, 0.6, 0.6], "image": "c.png"}]}],
                "chosen_by": "agent", "others": [], "ambiguous": False, "verified": False,
            }

        with mock.patch("freedirector.edit.operations.see.followed", side_effect=fake_followed):
            picked = g.pick(1, shot=1)
        self.assertEqual(followed_windows, [[0.0, 1.667]])
        self.assertEqual(picked.shots[0]["shot"], [0.0, 2.334])
        self.assertEqual(picked.shots[0]["observed_shot"], [0.0, 1.667])


if __name__ == "__main__":
    unittest.main()
