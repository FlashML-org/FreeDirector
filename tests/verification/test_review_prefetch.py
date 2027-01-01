# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Exercise real synchronization with a stub detector, including aborted worker waits."""
import json
from pathlib import Path
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import patch

from freedirector.runtime.env import ENV
from freedirector.harness import ToolError, call, client, held
from freedirector.harness.verification import prefetch
from freedirector.harness import timing, tools, trace


class Overlap(unittest.TestCase):
    job = dict(id="child", source="parent", kind="branch")

    def setUp(self):
        for item in (patch.object(ENV.REVIEW_PREFETCH, "value", 1),
                     patch("freedirector.film.review._decode", return_value="parent-reconstruction.mp4"),
                     patch.object(tools, "_empty_region", return_value=None),
                     patch.object(tools, "_missing_server", return_value=None),
                     patch.object(client, "record", return_value=None),
                     patch.object(client, "submit", return_value="submitted")):
            item.start()
            self.addCleanup(item.stop)

    def test_wait_stops_detection_and_accounts_for_its_overlap_even_on_failure(self):
        started, joined = Event(), Event()
        def detect(path, queries, threshold, stop):
            if (path, queries, threshold) == ("parent-reconstruction.mp4", ("leg",), .35):
                started.set()
            if stop.wait(timeout=5):
                joined.set()

        def wait(job, timeout):
            self.assertTrue(started.wait(timeout=5))
            raise TimeoutError("worker late")

        with timing.capture(), prefetch.review("parent", ["leg"]), patch.object(
                tools, "frame_detections", detect), patch.object(client, "wait", wait):
            with self.assertRaisesRegex(ToolError, "worker late"):
                tools._submit(self.job, "W", True, 10, False)
            self.assertTrue(joined.is_set())
            self.assertIn("prefetch_join", timing.seconds())
            self.assertIn("parent_detection", timing.parallel())
        self.assertEqual(timing.parallel(), {})

    def test_cache_fill_error_does_not_fail_a_job(self):
        started = Event()
        def fail(*args, **kwargs):
            started.set()
            raise RuntimeError("detector offline")

        with timing.capture(), prefetch.review("parent", ["arm"]), patch.object(tools, "frame_detections", fail):
            with prefetch.waiting(self.job, "submitted"):
                self.assertTrue(started.wait(timeout=5))
            self.assertIn("prefetch_failed", timing.parallel())

    def test_skips_cached_unrelated_and_disabled_work_without_leaking_context(self):
        with patch.object(prefetch, "_warm") as warm:
            for parent, queries, enabled, state in [("parent", ("hand",), 0, "submitted"),
                    ("other", ("arm",), 1, "submitted"), ("parent", ("leg",), 1, "cached"),
                    ("parent", (), 1, "submitted")]:
                with patch.object(ENV.REVIEW_PREFETCH, "value", enabled), prefetch.review(parent, queries):
                    with prefetch.waiting(self.job, state):
                        pass
            with prefetch.waiting(self.job, "submitted"):
                pass
            warm.assert_not_called()

    def test_no_deadlock_if_caller_already_holds_gpu(self):
        with patch.object(tools, "frame_detections") as calls:
            with tools.GPU:
                task = Thread(target=prefetch._warm, args=("parent", ("leg",), Event(), {}))
                task.start()
                task.join(timeout=5)
                self.assertFalse(task.is_alive())
            calls.assert_not_called()

    def test_foreground_takes_priority_after_one_frame_and_reports_admission(self):
        import numpy as np

        begun, queued, acquired, finished = (Event() for _ in range(4))
        stage = timing.stage
        observed = []

        def account(name):
            if name == "gpu_wait":
                queued.set()
            return stage(name)

        def detect(image, queries, threshold):
            observed.append(tools.GPU._is_owned())
            begun.set()
            if not queued.wait(5):
                raise AssertionError("no foreground request")
            return {"arm": (np.zeros((0, 4)), np.zeros(0))}

        def foreground(path):
            with held("detect"), trace(path):
                acquired.set()
                with self.assertRaises(ToolError):
                    call("detect", {})  # exercise tracing a refused call too
                # Remain on the GPU until the background scan yields.
                finished.wait(5)

        elapsed = {}
        with tempfile.TemporaryDirectory() as folder, patch.object(timing, "stage", account), \
                patch.object(tools, "_existing_video", return_value="file"), \
                patch("freedirector.codecs.viz.read_video", return_value=np.zeros((5, 2, 3, 3), np.uint8)), \
                patch.object(tools, "_perception") as model:
            model.return_value.boxes_many.side_effect = detect
            path = str(Path(folder) / "program.json")
            warm = Thread(target=prefetch._warm, args=("parent", ("arm",), Event(), elapsed))
            front = Thread(target=foreground, args=(path,))
            warm.start()
            try:
                self.assertTrue(begun.wait(5))
                front.start()
                self.assertTrue(acquired.wait(5))
                warm.join(timeout=5)
                self.assertFalse(warm.is_alive())
            finally:
                finished.set()
                if front.ident is not None:
                    front.join(timeout=5)
                warm.join(timeout=5)
            self.assertEqual(observed, [True])
            self.assertIn("parent_detection", elapsed)
            self.assertFalse(front.is_alive())
            record, = json.loads(Path(path).read_text())["program"]
            self.assertGreater(record["admission_s"]["gpu_wait"], 0)
            self.assertNotIn("gpu_wait", record["stages_s"])
        self.assertEqual(timing.admission(), {})
