# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Exercise the motion tool on independent rigid translations and a blank frame."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

from freedirector.harness import call, client


def moving(path, direction, *, frames=4, blank=False):
    texture = np.random.default_rng(7).integers(0, 256, (192, 256), dtype=np.uint8)
    if blank:
        texture.fill(120)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height = 256, 192
        stream.options = {"crf": "0"}
        for i in range(frames):
            image = np.vstack([np.roll(texture[:96], 2 * i, axis=1), np.roll(texture[96:], direction * i, axis=1)])
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="gray")))
        container.mux(stream.encode())


@unittest.skipUnless(importlib.util.find_spec("cv2"), "needs the layers extra")
class Motion(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(client, "JOBS", folder))
        for job in [dict(id="take", kind="import"), dict(id="pass1", kind="branch", source="take")]:
            d = Path(folder, job["id"])
            d.mkdir()
            (d / "record.json").write_text(json.dumps(dict(job=job, canvas=[256, 192, 4])))
        moving(client.video("take"), 2)
        self.recon = Path(folder, "take", "recon.mp4")
        moving(self.recon, 2)
        self.args = dict(edited="pass1", first=1, anchors=[[130, 144], [132, 144]],
                         reference=[0, -96, 30, 18], targets=[[0, 0, 30, 18]], crop=[16, 0, 240, 192])

    def test_missing_pair_keeps_other_measurements_and_public_check_stays_strict(self):
        from freedirector.film import motion as film_motion
        moving(client.video("pass1"), -2)
        original = film_motion._pair

        def partial(*args):
            if args[-1] == 1:
                raise film_motion.SparseProbes("no probes in this pair")
            return original(*args)

        with patch.object(film_motion, "_pair", side_effect=partial):
            with self.assertRaises(film_motion.IncompleteMotion) as problem:
                call("check_relative_motion", self.args)
            # Exhaust the complete streams even after a bad pair.
            moving(client.video("pass1"), 2, frames=3)
            with self.assertRaisesRegex(ValueError, "counts differ"):
                call("check_relative_motion", self.args)
        self.assertEqual(problem.exception.gaps, {2: "no probes in this pair"})
        self.assertEqual([p["end_frame"] for p in problem.exception.pairs], [3])
        self.assertTrue(problem.exception.pairs[0]["targets"][0]["new_opposed"])

    def test_new_reversals_are_relative_to_both_controls(self):
        moving(client.video("pass1"), -2)
        result = call("check_relative_motion", self.args)
        self.assertEqual(result["summary"][0]["new_reversals"], [2, 3])
        self.assertAlmostEqual(result["summary"][0]["p90"], 4, delta=.1)
        self.assertGreaterEqual(min(result["min_valid"]), 6)
        moving(self.recon, -2)
        other = call("check_relative_motion", self.args)
        self.assertEqual(other["summary"][0]["new_reversals"], [])
        self.assertEqual(other["summary"][0]["maximum"], 0.)

    def test_refuse_invalid_tracks_and_verify_the_unmeasured_tail(self):
        moving(client.video("pass1"), 2, frames=3)
        with self.assertRaisesRegex(ValueError, "counts differ"):
            call("check_relative_motion", dict(self.args, first=0, anchors=[[128, 144]]))
        moving(client.video("pass1"), 2)
        for extra, message in [(dict(first=2), "following"), (dict(min_probes=500), "valid probes"),
                               (dict(targets=[[0, 0, 0, 10]]), "radii"),
                               (dict(anchors=[[5, 10]]), "outside crop")]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                call("check_relative_motion", dict(self.args, **extra))
        moving(client.video("take"), 2, blank=True)
        with self.assertRaisesRegex(ValueError, "no textured probes"):
            call("check_relative_motion", self.args)
