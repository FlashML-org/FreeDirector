"""Exercise the checkout examples against the installed registry, without model weights."""

import importlib.util
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from freedirector.harness import ToolError, client
from freedirector.harness.composition import layertools

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def moving_square(path, count, height):
    import av
    import numpy as np

    mask = np.zeros((count, height, 96), dtype=bool)
    with av.open(str(path), "w") as movie:
        stream = movie.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = 96, height, "yuv420p"
        stream.thread_count = 2
        for t in range(count):
            x = 16 + 2 * t
            mask[t, 20:32, x:x+12] = True
            rgb = np.full((height, 96, 3), 128, dtype=np.uint8)
            rgb[mask[t]] = (255, 0, 0)
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        movie.mux(stream.encode())
    return mask


class Examples(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(client, "JOBS", str(self.folder / "jobs")))
        self.enterContext(patch.object(client, "OUT", str(self.folder / "out")))

    def test_generated_examples_expand_to_worker_jobs(self):
        example = runpy.run_path(str(EXAMPLES / "operators.py"))
        ops = dict(remove="remove", mirror="mirror", move="move", count="renoise",
                   duplicate="duplicate", replace="renoise", replace_shape="renoise")
        self.assertEqual(set(example["SCENES"]), set(ops) | {"look", "effect", "relight"})
        for name in example["SCENES"]:
            with self.subTest(name=name):
                result = example["run"](name)
                take, edit = result["take"], result["edit"]
                self.assertTrue(take["dry_run"] and edit["dry_run"])
                self.assertEqual(take["submit"]["kind"], "generate")
                job = edit["submit"]
                self.assertEqual(job["source"], take["job"])
                if name == "relight":
                    self.assertEqual(job["flowedit"]["source_prompt"], take["submit"]["prompt"])
                    self.assertEqual(job["mask"], {"box": [0, 0, 1, 1]})
                    self.assertTrue(job["keep_audio"])
                    continue
                self.assertEqual(job["kinds"][name]["kind"], name)
                self.assertIn("unknown", edit["kinds"][name]["mask"])
                self.assertTrue(job["keep_audio"])
                if name in ops:
                    op = job["edits"][0]["state_ops"][0]
                    self.assertEqual(op["type"], ops[name])
                    self.assertEqual("fill_rgb" in op, name == "replace")
                else:
                    self.assertEqual(job["flowedit"]["source_prompt"], take["submit"]["prompt"])
                    self.assertIn("mask", job)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_instance_validation_and_source_only(self):
        run = runpy.run_path(str(EXAMPLES / "operators.py"))["run"]
        with self.assertRaisesRegex(ToolError, "generated take"):
            run("relight", video=self.folder / "unused.mp4", execute=True)
        self.assertEqual(set(run("move", source_only=True)), {"take"})
        with self.assertRaisesRegex(ToolError, "takes no point"):
            run("count", at=[0.5, 0.5, 0.2])
        with self.assertRaisesRegex(ToolError, "visible time"):
            run("remove", at=[0.5, 0.5, 5])

    def test_import_uses_visible_time_and_exports_on_the_source_clock(self):
        path = self.folder / "marker.mp4"
        moving_square(path, 25, 56)
        result = runpy.run_path(str(EXAMPLES / "operators.py"))["run"]("look", video=path)
        take = result["take"]["submit"]
        self.assertEqual((take["kind"], take["width"], take["height"], take["frames"]), ("import", 96, 64, 39))
        self.assertTrue(take["pad"])
        edit = result["edit"]["submit"]
        self.assertEqual(edit["source"], take["id"])
        self.assertEqual(edit["kinds"]["look"]["entry"]["time"], [0, 25/24])
        self.assertEqual(result["export"]["edited"], edit["id"])
        self.assertTrue(result["export"]["dry_run"])
        self.assertEqual(result["export"]["start"], 0)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "Layer operations need OpenCV")
    def test_one_track_supplies_two_real_placements_and_silent_exports(self):
        import av
        import numpy as np

        job = Path(client.job_dir("square"))
        job.mkdir(parents=True)
        mask = moving_square(job / "video.mp4", 22, 64)
        record = dict(job=dict(id="square", kind="generate"), canvas=[96, 64, 22])
        (job / "record.json").write_text(json.dumps(record))
        run = runpy.run_path(str(EXAMPLES / "reuse.py"))["run"]
        # Supply the exact synthetic track in place of vision inference.
        with patch.object(layertools, "_picked", return_value=(mask, np.zeros_like(mask), {"bridged": []})) as track:
            dry = run("square", "square")
            self.assertTrue(dry["left"]["export"]["dry_run"])
            track.assert_not_called()
            result = run("square", "square", execute=True)
            track.assert_called_once()

        self.assertTrue(Path(result["layer"]["masks"]).is_file())
        centers = []
        for side in ("left", "right"):
            placed = result[side]
            self.assertEqual(placed["composite"]["placement"]["placed_frames"], 22)
            view = placed["export"]["views"]["edited"]
            self.assertIsNone(view["audio"])
            with av.open(view["path"]) as movie:
                frames = list(movie.decode(video=0))
            self.assertEqual(len(frames), 22)
            red = frames[0].to_ndarray(format="rgb24")[:, :, 0] > 200
            self.assertTrue(red.any())
            centers.append(float(np.nonzero(red)[1].mean()))
        self.assertLess(centers[0], 17)
        self.assertGreater(centers[1], 26)
