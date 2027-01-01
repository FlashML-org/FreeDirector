# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A cache hit must preserve every outstanding frame check on the same worker job."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from freedirector.harness import call, client
from tests.film import test_film_patch
from tests.film.test_film_review import encode


class Decisions(unittest.TestCase):
    def setUp(self):
        f = self.f = test_film_patch.Evidence()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.enterContext(patch.object(client, "QUEUE", str(f.path/"queue")))
        frames = np.full((22, 128, 128), 100, np.uint8)
        encode(f.path/"root"/"recon.mp4", frames)
        encode(client.video("left"), frames)
        frames[:, 28:96, 28:96] += 10
        encode(client.video("right"), frames)
        self.rule = [dict(name="cuff", reference="left", box=[.3, .3, .5, .5], tolerance=2)]
        self.action = dict(id="right", source="root", mode="compose", first=0, entry=2,
                           regions=[dict(kind="redraw", name="room", box=[0, 0, 1, 1])],
                           prompt="A warm light", limbs=[])
        self.check = dict(edited="right", limbs=[])

        # Populate an existing worker record, then exercise real submit, wait and cache matching.
        def seed(job, worker):
            _, t = f.write("right", f.z+2, "branch", **{k: v for k, v in job.items() if k not in ("kind", "id")})
            t["states"][:2] = torch.load(f.path/"root"/"traj.pt", weights_only=True)["states"][:2]
            torch.save(t, f.path/"right"/"traj.pt")
            return "cached"

        with patch.object(client, "submit", side_effect=seed):
            self.assertTrue(call("edit_region", self.action)["met"])

    def failed(self, result):
        self.assertIs(result["met"], False)
        self.assertEqual([(i["kind"], i["frames"]) for i in result["issues"]], [("retention", [[0, 21]])])
        self.assertNotIn("Keep the job", result["next_step"])
        rows = json.loads(Path(result["report"]).read_text())["frames"]
        self.assertEqual(len(rows), 22)
        self.assertTrue(all("retention" in row["issues"] for row in rows))

    def test_cached_action_and_recheck_share_decision_without_render(self):
        strict = call("edit_region", dict(self.action, retain=self.rule))
        plain = call("edit_region", self.action)
        public = call("check_pass", self.check)
        self.assertEqual([strict["status"], plain["status"]], ["cached", "cached"])
        self.assertFalse((self.f.path/"queue").exists())
        for result in (strict, plain, public):
            self.failed(result)
        self.assertEqual([r["saved_checks"] for r in (strict, plain, public)], [2, 2, 2])
        self.assertEqual(plain["check_ids"], public["check_ids"])

    def test_cached_replacement_is_explicit_and_targeted(self):
        strict = call("edit_region", dict(self.action, retain=self.rule))
        self.failed(call("edit_region", self.action))
        with self.assertRaisesRegex(ValueError, "supersede"):
            call("edit_region", dict(self.action, supersede="f"*64))
        self.failed(call("check_pass", self.check))
        changed = call("edit_region", dict(self.action, supersede=strict["check_id"]))
        self.assertTrue(changed["met"])
        self.assertEqual(changed["saved_checks"], 1)
        self.assertTrue(call("check_pass", self.check)["met"])
        self.assertFalse((self.f.path/"queue").exists())


    def test_added_checks_repeat_by_default_and_probes_are_explicit(self):
        added = dict(self.check, retain=self.rule)
        result = call("check_pass", added)
        self.failed(result)
        self.failed(call("check_pass", self.check))
        self.failed(call("edit_region", self.action))
        self.assertEqual(result["check_lifetime"], "saved")
        self.assertEqual(call("check_pass", added)["saved_checks"], 2)
        self.assertTrue(call("edit_region", dict(self.action, supersede=result["check_id"]))["met"])
        probe = call("check_pass", dict(added, temporary=True))
        self.failed(probe)
        self.assertEqual(probe["check_lifetime"], "temporary")
        self.assertNotIn("check_id", probe)
        self.assertTrue(call("check_pass", self.check)["met"])

    def test_observations_shared_within_a_recheck_only(self):
        visits = []

        def observe(video, queries, threshold):
            visits.extend((video, q) for q in queries)
            return {q: [dict(t=i / 24, count=0, boxes=[]) for i in range(22)] for q in queries}

        with patch("freedirector.film.review.frame_detections", side_effect=observe):
            call("check_pass", dict(self.check, limbs=["arm"]))
            visits.clear()
            result = call("check_pass", dict(self.check, limbs=["arm", "hand"], temporary=True))
            self.assertEqual(result["saved_checks"], 2)
            self.assertEqual((len(visits), len(set(visits))), (4, 4))
            visits.clear()
            call("check_pass", self.check)
            self.assertEqual(len(visits), 2)

    def test_extra_condition_cannot_promote_an_unreviewed_job(self):
        from freedirector.film.criteria import _folder
        _folder("right").rename(self.f.path/"original_checks")
        raw = call("check_pass", dict(self.check, retain=self.rule))
        self.failed(raw)
        self.assertEqual(raw["scope"], "general only")
        self.assertEqual(raw["check_lifetime"], "temporary")
        again = call("check_pass", self.check)
        self.assertIsNone(again["met"])
        self.assertEqual(again["saved_checks"], 0)
