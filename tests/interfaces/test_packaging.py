# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Packaging."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import av
import numpy as np
import torch

from freedirector.vision import regions
from freedirector.codecs import viz
from freedirector.harness import call, client, tools

ROOT = str(Path(__file__).resolve().parents[2])
PACKAGE = str(Path(regions.__file__).resolve().parents[1])
H, W, FRAMES = 64, 128, 124                       # token grid [37, 2, 4], latent grid [37, 4, 8]


class Stand_in:
    """Grounding DINO and SAM 2.1 for flat synthetic frames: a "dog" is the pixels near 255, a "person"
    the pixels near 200 (an encoded take blurs them a little); a box is their bounding box, a mask the box."""
    LEVELS = {"dog": (230, 256), "person": (180, 220)}

    def __init__(self):
        self.calls = 0

    def boxes(self, image, query, threshold=0.35):
        self.calls += 1
        lo, hi = self.LEVELS.get(query, (0, 0))
        level = np.asarray(image)[..., 0]
        a = (level >= lo) & (level < hi)
        if not a.any():
            return np.zeros((0, 4)), np.zeros(0)
        ys, xs = np.nonzero(a)
        return np.array([[xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H]]), np.ones(1)

    def masks(self, image, boxes):
        out = np.zeros((len(boxes), H, W), bool)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            out[i, round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)] = True
        return out


def take(person=False):
    """FRAMES frames: the dog in the top row's third token cell, and a person in the cell below-left of it."""
    frames = np.zeros((FRAMES, H, W, 3), np.uint8)
    frames[:, :32, 64:96] = 255
    if person:
        frames[:, 32:, 32:64] = 200
    return frames


def cells(m):
    return [tuple(c) for c in m.nonzero().tolist()]


class Regions(unittest.TestCase):
    def test_the_detector_pools_to_either_grid(self):
        tok, guard = regions.region_masks(Stand_in(), take(), "dog", dilate=0)
        self.assertEqual((tuple(tok.shape), cells(tok[0]), guard.any().item()), ((37, 2, 4), [(0, 2)], False))
        lat, _ = regions.region_masks(Stand_in(), take(), "dog", grid="latent", dilate=0)
        self.assertEqual((tuple(lat.shape), cells(lat[0])), ((37, 4, 8), [(0, 4), (0, 5), (1, 4), (1, 5)]))
        self.assertTrue(all(cells(f) == cells(lat[0]) for f in lat))
        with self.assertRaises(ValueError):
            regions.region_masks(Stand_in(), take(), "dog", grow=1)

    def test_temporal_growth_stays_inside_within(self):
        """A mask's temporal growth ran after its time window was applied and spread the object into the latent
        frames of the shots on either side (a removal's mask reached into the next shot)."""
        within = [1.0, 3.0]
        lat, _ = regions.region_masks(Stand_in(), take(), "dog", grid="latent", dilate=0, temporal=1, within=within)
        inside = torch.tensor(viz.latents_in(*within, FRAMES, lat.shape[0]))
        self.assertTrue(bool(lat[inside].flatten(1).any(1).all()))
        self.assertFalse(bool(lat[~inside].any()))

    def test_dilation_never_reaches_protected_cells(self):
        tok, guard = regions.region_masks(Stand_in(), take(person=True), "dog", protect=["person"], dilate=1)
        self.assertEqual(cells(guard[0]), [(1, 1)])
        self.assertEqual(cells(tok[0]), [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)])


class InProcess(unittest.TestCase):


    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.video = os.path.join(tmp.name, "take.mp4")
        viz.write_video(self.video, take())
        self.per = Stand_in()
        for patch in (mock.patch.object(client, "OUT", tmp.name),
                      mock.patch.object(tools, "_perception", lambda: self.per),
                      mock.patch.object(subprocess, "Popen", side_effect=AssertionError("a subprocess"))):
            patch.start()
            self.addCleanup(patch.stop)

    def test_detector_masks(self):
        notes = []
        spec = tools._resolve({"detector": {"query": "dog", "video": self.video, "grid": "latent", "dilate": 0}},
                              None, False, notes)
        path = spec["latent_file"]
        self.assertEqual(cells(torch.load(path)[0]), [(0, 4), (0, 5), (1, 4), (1, 5)])
        self.assertTrue(os.path.exists(path[:-3] + "_guard.pt") and os.path.exists(path[:-3] + ".png"))
        self.assertTrue(notes[0]["detector"].startswith(f"{path}: latent grid 4x8"))
        self.assertGreater(self.per.calls, 0)
        calls = self.per.calls
        self.assertEqual(tools._resolve({"detector": {"query": "dog", "video": self.video, "grid": "latent",
                                                      "dilate": 0}}, None, False, []), spec)
        self.assertEqual(self.per.calls, calls)                   # the same options find the mask made

    def test_a_mask_built_another_way_is_made_again(self):

        spec = {"detector": {"query": "dog", "video": self.video, "grid": "latent", "dilate": 0}}
        old = tools._resolve(spec, None, False, [])["latent_file"]
        calls = self.per.calls
        with mock.patch.object(tools, "MASKS_BUILT", "each latent frame pooled over five video frames"):
            new = tools._resolve(spec, None, False, [])["latent_file"]
        self.assertNotEqual(new, old)
        self.assertGreater(self.per.calls, calls)

    def test_count_video(self):
        res = call("detect", {"video": self.video, "query": "dog", "count_video": True})
        self.assertEqual(res["summary"]["median_count"], 1)
        self.assertAlmostEqual(res["summary"]["x_median"], 0.625, delta=0.02)
        with av.open(res["count_video"]) as c:
            self.assertEqual(sum(1 for _ in c.decode(video=0)), FRAMES)


class PackageData(unittest.TestCase):
    def test_every_file_the_package_reads_is_installed(self):
        """Check that the wheel includes the guides read by freedirector agent --code."""
        import fnmatch
        import tomllib
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
            setuptools = tomllib.load(f)["tool"]["setuptools"]
        declared = setuptools["package-data"]
        self.assertEqual(setuptools["packages"]["find"]["include"], ["freedirector*"])
        for folder, dirs, files in os.walk(PACKAGE):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            package = os.path.relpath(folder, os.path.dirname(PACKAGE)).replace(os.sep, ".")
            if any(f.endswith(".py") for f in files):
                self.assertIn("__init__.py", files, f"{package} is not a package, so its modules are not installed")
            for name in files:
                if not name.endswith((".py", ".pyc")):
                    with self.subTest(file=f"{package}/{name}"):
                        self.assertTrue(any(fnmatch.fnmatch(name, p) for p in declared.get(package, ())))


class Installed(unittest.TestCase):
    def test_the_tools_run_from_the_package_alone(self):

        with tempfile.TemporaryDirectory() as tmp:
            site = os.path.join(tmp, "site")
            shutil.copytree(PACKAGE, os.path.join(site, "freedirector"),
                            ignore=shutil.ignore_patterns("__pycache__"))
            videos = []
            for name, level in (("original", 100), ("edited", 150), ("plain", 200)):
                videos.append(os.path.join(tmp, f"{name}.mp4"))
                viz.write_video(videos[-1], np.full((24, H, W, 3), level, np.uint8))
            code = ("import json, sys, freedirector; from freedirector.harness import call; o, e, p = sys.argv[1:]; "
                    "print(json.dumps([freedirector.__file__, call('compare', {'original': o, 'edited': e, "
                    "'alternative': p, 'mask': 'none', 'request': 'brighter'})]))")
            env = {**os.environ, "PYTHONPATH": site, "FREEDIRECTOR_HOME": os.path.join(tmp, "freedirector")}  # no fonts there either
            out = subprocess.run([sys.executable, "-c", code, *videos], cwd=tmp, env=env, capture_output=True,
                                 text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr[-3000:])
            where, res = json.loads(out.stdout.strip().splitlines()[-1])
            self.assertTrue(where.startswith(site), where)
            self.assertTrue(res["video"].startswith(os.path.join(tmp, "freedirector", "runs")), res["video"])
            with av.open(res["video"]) as c:
                self.assertEqual(sum(1 for _ in c.decode(video=0)), 24)


if __name__ == "__main__":
    unittest.main()
