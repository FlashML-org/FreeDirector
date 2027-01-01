# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Inject isolated defects into synthetic test inputs. No model, worker or footage required."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import torch

from freedirector.harness import call, client


def encode(path, frames):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=24)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.options = {"crf": "0"}
        for image in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="gray")))
        out.mux(stream.encode())


@unittest.skipUnless(importlib.util.find_spec("cv2"), "needs the layers extra")
class Review(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for field in ["JOBS", "OUT"]:
            self.enterContext(patch.object(client, field, str(self.path)))
        self._jobs(22, 7, leak=True)
        self.base = np.random.default_rng(4).integers(0, 150, (128, 128), dtype=np.uint8)
        self.before = np.stack([self.base]*22)
        self.before[12:] += 80
        encode(self.path/"parent"/"recon.mp4", self.before)

    def _jobs(self, n, groups, *, leak=False, **mask):
        for name in ["parent", "child"]:
            d = self.path / name
            d.mkdir(exist_ok=True)
            spec = dict(id=name, kind="import")
            if name == "child":
                spec.update(kind="branch", source="parent", start=5,
                            mask=dict(box=[.25, .25, .75, .75], feather=0, **mask))
            (d/"record.json").write_text(json.dumps(dict(job=spec, canvas=[128, 128, n], grid_steps=8)))
            x = torch.zeros(2, groups, 8, 8)
            states = [dict(step=i, x=x.clone()) for i in range(8)]
            if name == "child" and leak:
                states[6]["x"][0, 1, 0, 0] = 1
            torch.save(dict(steps=8, states=states, video=x), d/"traj.pt")

    def test_low_contrast_cut_and_brief_tail_survive_saved_recheck(self):
        from freedirector.film.review import review
        self._jobs(107, 32, time=[0, 102/24])
        frames = np.full((107, 128, 128), 90, np.uint8)
        frames[102:] += 6
        frames[102:, :30] += 24
        encode(self.path/"parent"/"recon.mp4", frames)
        frames[96:102, 32:96, 32:96] += 12
        encode(client.video("child"), frames)
        action = review("child", cuts=[102])
        for result in (action, call("check_pass", dict(edited="child", limbs=[]))):
            self.assertIs(result["met"], True, result["issues"])
            cut, = result["cut_evidence"]
            self.assertEqual((cut["frame"], cut["status"]), (102, "preserved_jump"))
            self.assertFalse(cut["parent_cut"] or cut["observed_cut"])
            self.assertLess(cut["jump_error"], min(cut["jump"]))
            for jump, share in zip(cut["jump"], cut["jump_share"]):
                self.assertAlmostEqual(jump, 11.6, delta=1.)
                self.assertAlmostEqual(share, .24, delta=.01)
            support, = result["temporal_support"]
            self.assertIsNone(support["region"])
            self.assertEqual((support["changed_frames"], support["active_frames"]), (6, 102))
            self.assertEqual(support["changed_spans"], [[96, 101]])
            self.assertEqual(support["median_change"], 0)
            self.assertGreater(support["peak_change"], 10)
            self.assertIn("duration", result["next_step"])

    def test_named_regions_keep_separate_active_windows_and_signal_levels(self):
        from freedirector.film.review import review
        from freedirector.harness.rendering.placements import _save
        self._jobs(22, 7)
        left = torch.zeros(7, 8, 8, dtype=torch.bool)
        right = torch.zeros_like(left)
        left[:, 2:6, 2:4] = True
        right[[1, 6], 2:6, 4:6] = True
        parts = dict(left=dict(kind="guide", mask=_save("mask", left)),
                     right=dict(kind="redraw", mask=_save("mask", right)))
        frames = np.full_like(self.before, 90)
        encode(self.path/"parent"/"recon.mp4", frames)
        frames[:, 32:96, 32:64] += 3
        frames[16:, 32:96, 32:64] += 12
        frames[20:, 32:96, 64:96] += 12
        encode(client.video("child"), frames)
        action = review("child", planned=left | right, parts=parts)
        for result in (action, call("check_pass", dict(edited="child", limbs=[]))):
            self.assertIs(result["met"], True, result["issues"])
            by_name = {s["region"]: s for s in result["temporal_support"]}
            self.assertEqual(by_name["left"]["changed_frames"], 22)
            self.assertEqual(by_name["left"]["half_peak_spans"], [[16, 21]])
            self.assertEqual(by_name["right"]["active_spans"], [[1, 4], [18, 21]])
            self.assertEqual(by_name["right"]["active_frames"], 8)
            self.assertEqual(by_name["right"]["changed_spans"], [[20, 21]])

    def test_flat_and_reversed_jumps_are_inconclusive_only_at_explicit_cuts(self):
        from freedirector.film.review import review
        frames = np.full_like(self.before, 100)
        frames[12:] += 10
        encode(self.path/"parent"/"recon.mp4", frames)
        encode(client.video("child"), 210 - frames)
        result = review("child", planned=torch.ones(7, 8, 8, dtype=torch.bool), cuts=[6, 12])
        self.assertIsNone(result["met"])
        issue, = result["issues"]
        self.assertEqual((issue["kind"], issue["frames"]), ("unverified", [[6, 6], [12, 12]]))
        self.assertEqual([c["status"] for c in result["cut_evidence"]], ["inconclusive"] * 2)
        rows = json.loads(Path(result["report"]).read_text())["frames"]
        self.assertGreater(rows[12]["jump_error"], max(rows[12]["jump"]))

    def test_dropped_low_and_strong_cuts_and_new_cut_still_fail(self):
        from freedirector.film.review import review
        frames = np.full_like(self.before, 80)
        frames[5:] += 11
        frames[12:] += 80
        encode(self.path/"parent"/"recon.mp4", frames)
        frames[:13] = 80
        encode(client.video("child"), frames)
        result = review("child", planned=torch.ones(7, 8, 8, dtype=torch.bool), cuts=[5, 12])
        self.assertIs(result["met"], False)
        issue, = result["issues"]
        self.assertEqual((issue["kind"], issue["frames"]), ("cut", [[5, 5], [12, 13]]))
        self.assertEqual([(r["frame"], r["status"]) for r in result["cut_evidence"]],
                         [(5, "dropped"), (12, "dropped"), (13, "unexpected")])

    def test_localize_every_failed_check_to_the_affected_frames(self):
        frames = self.before.copy()
        frames[4, 32:96, 32:96] += 90
        frames[7, 32:96, 32:96] = 150 - self.base[32:96, 32:96]
        frames[12] = self.base
        encode(client.video("child"), frames)

        def detect(video, queries, threshold):
            self.assertEqual(set(queries), {"hand", "arm", "leg"})
            self.assertEqual(threshold, .35)
            samples = []
            for i in range(22):
                boxes = [[0.,0.,.1,.1,.9]]
                if i in (6, 7) and "child" in video:
                    boxes.append([.3,.3,.5,.5,.9] if i == 6 else [.8,.8,1.,1.,.9])
                samples.append(dict(t=round(i/24, 2), count=len(boxes), boxes=boxes))
            return dict.fromkeys(queries, samples)
        with patch("freedirector.film.review.frame_detections", side_effect=detect) as measure:
            result = call("check_pass", dict(edited="child", box=[.25,.25,.75,.75], reference="parent",
                                             reference_frame=1))
        self.assertEqual(measure.call_count, 2)
        issues = {q["kind"]: q["frames"] for q in result["issues"]}
        self.assertFalse(result["met"])
        self.assertEqual(issues["held"], [[1, 4]])
        self.assertEqual(issues["extra"], [[6, 6]])
        self.assertEqual(issues["cut"], [[12, 13]])
        self.assertEqual(issues["likeness"], [[7, 7]])
        self.assertIn([4, 4], issues["seam"])
        self.assertIn([4, 4], issues["flicker"])
        rows = json.loads(Path(result["report"]).read_text())["frames"]
        self.assertEqual(len(rows), 22)
        self.assertEqual(rows[2]["held_errors"], [dict(step=6, cells=1)])
        self.assertEqual(rows[6]["counts"], {k: [1, 2] for k in ("arm", "leg", "hand")})
        self.assertTrue(all(q["next_step"] for q in result["issues"]))

    def test_whole_angle_counts_the_newly_visible_hand_against_the_donor(self):
        from freedirector.film.review import _anatomy

        def detect(video, queries, threshold):
            counts = {"old": [0, 0, 0], "new": [0, 1, 2], "donor": [1, 1, 0]}[video]
            return dict(hand=[dict(t=i/24, count=n, boxes=[[.2,.2,.5,.5,.9]]*n)
                              for i, n in enumerate(counts)])

        rows = [dict(frame=i, slice=i, issues=[]) for i in range(3)]
        masks = np.ones((3, 8, 8), dtype=bool)
        masks[0] = False
        with (patch("freedirector.film.review.frame_detections", side_effect=detect),
              patch("freedirector.film.review._decode", return_value="donor"),
              patch("freedirector.film.review._finished", return_value=dict(canvas=[128,128,3]))):
            _anatomy(rows, "old", "new", ["hand"], masks, ("reference", 0, 1))
        self.assertEqual([r["issues"] for r in rows], [[], [], ["extra"]])
        self.assertEqual(rows[1]["anatomy_reference"], dict(job="reference", frame=0))

    def test_partial_motion_cannot_hide_drift_or_mark_unrelated_frames_missing(self):
        from freedirector.film.review import review
        from freedirector.film.motion import IncompleteMotion
        encode(client.video("child"), self.before)
        issue = IncompleteMotion({9: "too little texture"}, [
            dict(end_frame=8, targets=[dict(residual=3., new_opposed=False)])])
        motion = dict(first=7, anchors=[[44, 30], [44, 31]])
        with patch("freedirector.film.review.call", side_effect=issue):
            result = review("child", motion=motion)
            merged = call("check_pass", dict(edited="child", limbs=[]))
            mixed = review("child", motion=motion, cuts=[9, 12])
        # A disputed cut on the same frame as a missing probe needs both checks.
        unverified, = [p for p in mixed["issues"] if p["kind"] == "unverified"]
        self.assertNotIn("scope", unverified)
        self.assertEqual(unverified["frames"], [[9, 9]])
        for r in [result, merged]:
            self.assertFalse(r["met"])
            flags = {p["kind"]: p for p in r["issues"]}
            self.assertEqual(flags["unverified"]["frames"], [[9, 9]])
            self.assertEqual(flags["unverified"]["scope"], "motion_pairs")
            self.assertEqual(flags["drift"]["frames"], [[8, 8]])
            self.assertIn("held", flags)

    def test_inconclusive_does_not_pass(self):
        encode(client.video("child"), self.before)
        (self.path/"child"/"traj.pt").unlink()
        with patch("freedirector.film.review.frame_detections", return_value={}):
            result = call("check_pass", dict(edited="child"))
        self.assertIsNone(result["met"])
        self.assertEqual(len(result["missing"]), 2)
        self.assertEqual(result["temporal_support"], [])
        self.assertEqual(result["issues"][0]["frames"], [[0, 21]])
        with self.assertRaisesRegex(ValueError, "cuts"):
            call("check_pass", dict(edited="child", cuts=[22]))

    def test_check_immutable_guide_pair_on_older_worker_and_refuse_any_change(self):
        from freedirector.harness.rendering.placements import _region
        path = self.path / "child" / "record.json"
        rec = json.loads(path.read_text())
        mask = torch.zeros(7,8,8,dtype=torch.bool)
        mask[:,2:6,2:6] = True
        spec = _region(mask,22)["mask"]
        rec["job"].update(mask=spec, state=dict(file="entry.pt"))
        path.write_text(json.dumps(rec))
        encode(client.video("child"), self.before)
        result = call("check_pass", dict(edited="child", limbs=[]))
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["issues"][0]["kind"], "held")
        torch.save(mask, spec["protect"]["latent_file"])
        bad = call("check_pass", dict(edited="child", limbs=[]))
        self.assertIsNone(bad["met"])
        self.assertIn("digest mismatch", bad["missing"][0])
