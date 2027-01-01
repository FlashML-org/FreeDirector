"""CPU-only whole-video processing, bounded concurrency and private layer reuse."""
from fractions import Fraction
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import av
import numpy as np

import freedirector as fd
from freedirector.film import processing
from freedirector.film.processing import LayerReplay, postprocess
from tests.media.test_original_sound import clip, signature


def tint(i, rgb):
    rgb[:, :, 0] = i * 7
    return rgb


class Processing(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.src = self.root / "source.mp4"
        self.out = self.root / "finished.mp4"
        clip(self.src)

    def test_editor_orders_parallel_work_and_preserves_aac(self):
        editor = fd.Editor.from_pretrained()
        caller = threading.get_ident()
        seen = []

        def sequential(i, rgb):
            self.assertEqual(threading.get_ident(), caller)
            self.assertEqual(i, len(seen))
            seen.append(i)
            return tint(i, rgb)

        first = editor.postprocess(video=self.src, output=self.out, transform=sequential)
        self.assertEqual(seen, list(range(20)))
        self.assertEqual(first, self.out)
        self.assertTrue(signature(first) == signature(self.src))
        later = threading.Event()

        def independent(i, rgb):
            if i == 0:
                self.assertTrue(later.wait(5))
            if i == 1:
                later.set()
            return tint(i, rgb)

        second = postprocess(self.src, self.root / "parallel.mp4", independent, workers=2)
        self.assertTrue(first.read_bytes() == second.read_bytes())

    def test_gradual_changes_repeat_across_serial_parallel_and_replay(self):
        clip(self.src, base=165, step=1)

        def build(i, rgb):
            return rgb, rgb[:, :, 1] > 140

        def grade(i, rgb, mask):
            rgb[mask, 0] = 210
            return rgb

        def direct(i, rgb):
            return grade(i, *build(i, rgb))

        expected = postprocess(self.src, self.out, direct).read_bytes()
        with LayerReplay(build) as layers:
            for i in range(6):
                kwargs = dict(layers=layers, registration="green-v1") if i % 2 else {}
                actual = postprocess(self.src, self.root / f"grade-{i}.mp4", grade if kwargs else direct,
                                     workers=2, **kwargs)
                self.assertTrue(actual.read_bytes() == expected)

    def test_barriers_drain_previous_work_before_state_changes(self):
        marks = [0, 1, 5, 12, 19]
        seen, state = set(), []
        lock = threading.Lock()
        owner = threading.get_ident()

        def apply(i, rgb, ref):
            with lock:
                if i in marks:
                    self.assertEqual(seen, set(range(i)))
                    self.assertEqual(threading.get_ident(), owner)
                    state.append(i)
                self.assertEqual(state, [m for m in marks if m <= i])
                self.assertNotIn(i, seen)
                seen.add(i)
            self.assertTrue(np.array_equal(rgb, ref))
            return tint(i, rgb)

        postprocess(self.src, self.out, apply, references=[self.src], serial_frames=marks, workers=2)
        self.assertEqual(seen, set(range(20)))

    def test_silent_clip_keeps_native_grid(self):
        clip(self.src, frames=7, samples=0, fps=25)
        postprocess(self.src, self.out, tint, workers=2)
        with av.open(str(self.out)) as movie:
            self.assertFalse(movie.streams.audio)
            times = [f.pts * f.time_base for f in movie.decode(video=0)]
            self.assertEqual(times, [Fraction(i, 25) for i in range(7)])

    def test_bounded_read_ahead_and_close(self):
        pulled = []

        def inputs():
            for i in range(50):
                pulled.append(i)
                yield i

        stream = processing._ordered(inputs(), lambda i, value: value, 2, {2})
        self.assertEqual(next(stream), 0)
        stream.close()
        self.assertEqual(pulled, [0, 1])
        self.assertFalse(any(t.name.startswith("freedirector-frame") for t in threading.enumerate()))

    def test_worker_or_barrier_failure_stops_and_joins(self):
        for fail in (2, 3):
            called = []

            def transform(i, rgb):
                called.append(i)
                if i == fail:
                    raise RuntimeError("interrupted")
                return rgb

            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                postprocess(self.src, self.out, transform, workers=2, serial_frames=[3])
            self.assertLessEqual(max(called), fail)
            self.assertEqual(list(self.root.iterdir()), [self.src])
            self.assertFalse(any(t.name.startswith("freedirector-frame") for t in threading.enumerate()))

    def test_invalid_input_or_failed_delivery_leaves_no_partial_movie(self):
        for settings in (dict(workers=True), dict(workers=0), dict(workers=5),
                         dict(serial_frames=[True]), dict(serial_frames=[20])):
            with self.assertRaises(ValueError):
                postprocess(self.src, self.out, tint, **settings)
        with self.assertRaisesRegex(ValueError, "uint8 RGB"):
            postprocess(self.src, self.out, lambda i, a: a[:, :, 0], workers=2)
        with patch.object(processing.soundtrack, "export", side_effect=ValueError("mux refused")):
            with self.assertRaisesRegex(ValueError, "mux refused"):
                postprocess(self.src, self.out, tint, workers=2)
        self.assertEqual(list(self.root.iterdir()), [self.src])
        self.out.write_bytes(b"do not replace")
        with self.assertRaises(FileExistsError):
            postprocess(self.src, self.out, tint)
        self.assertEqual(self.out.read_bytes(), b"do not replace")

    def test_reference_grid_and_midflight_source_replacement(self):
        view = self.root / "reference.mp4"
        clip(view, frames=19, samples=0)
        with self.assertRaisesRegex(ValueError, "frame grid"):
            postprocess(self.src, self.out, tint, references=[view])
        clip(view, samples=0, delay=True)
        with self.assertRaisesRegex(ValueError, "presentation"):
            postprocess(self.src, self.out, lambda i, rgb, ref: rgb, references=[view])

        def change_source(i, rgb):
            if not i:
                view.replace(self.src)
            return rgb

        with self.assertRaisesRegex(ValueError, "input changed"):
            postprocess(self.src, self.out, change_source)
        self.assertFalse(self.out.exists())


class Reuse(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.src = self.root / "source.mp4"
        self.ref = self.root / "ref.mp4"
        self.calls = []
        clip(self.src)
        clip(self.ref, samples=0)

    def build(self, i, rgb, reference):
        self.calls.append(i)
        return rgb, reference[::2, ::2, 1].astype(np.float32)

    def render(self, session, name, *, version="object-v1", workers=1, fail=None, blue=90):
        def finish(i, rgb, matte):
            if i == fail:
                raise RuntimeError("interrupted")
            rgb[::2, ::2, 1] = matte
            matte.fill(0)
            rgb[:, :, 2] = blue
            return rgb

        return postprocess(self.src, self.root / (name + ".mp4"), finish, workers=workers,
                           layers=session, registration=version, references=[self.ref])

    def test_replay_is_exact_private_and_bound_to_all_inputs(self):
        with LayerReplay(self.build) as layers:
            a = self.render(layers, "a")
            b = self.render(layers, "b", workers=2)
            c = self.render(layers, "c", blue=20)
            self.assertEqual(self.calls, list(range(20)))
            self.assertTrue(a.read_bytes() == b.read_bytes())
            self.assertFalse(a.read_bytes() == c.read_bytes())
            self.render(layers, "version", version="object-v2")
            self.assertEqual(len(self.calls), 40)
            clip(self.ref, samples=0, clock=1000)
            self.render(layers, "reference", version="object-v2")
            self.assertEqual(len(self.calls), 60)
            clip(self.src, samples=40000)
            self.render(layers, "changed-source", version="object-v2")
            self.assertEqual(len(self.calls), 80)
            clip(self.src, frames=12, samples=24000)
            clip(self.ref, frames=12, samples=0)
            self.render(layers, "grid", version="object-v2")
            self.assertEqual(len(self.calls), 92)
        with self.assertRaisesRegex(RuntimeError, "with block"):
            self.render(layers, "outside")
        with layers:
            self.render(layers, "new-session", version="object-v2")
            self.assertEqual(len(self.calls), 104)

    def test_read_only_views_are_isolated_on_capture_and_replay(self):
        def build(i, rgb):
            mask = rgb[:, :, 1]
            mask.flags.writeable = False
            return rgb, mask

        def finish(i, rgb, mask):
            saved = mask.copy()
            rgb[:, :, 1] = 150
            self.assertTrue(np.array_equal(saved, mask))
            mask.fill(0)
            return rgb

        with LayerReplay(build) as layers:
            opts = dict(layers=layers, registration="channel-v1")
            a = postprocess(self.src, self.root / "capture.mp4", finish, **opts)
            b = postprocess(self.src, self.root / "again.mp4", finish, workers=2, **opts)
            self.assertTrue(a.read_bytes() == b.read_bytes())

    def test_interrupted_capture_does_not_commit_and_replay_can_retry(self):
        with LayerReplay(self.build) as layers:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.render(layers, "capture", fail=4)
            self.calls.clear()
            result = self.render(layers, "complete")
            self.assertEqual(self.calls, list(range(20)))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.render(layers, "replay", workers=2, fail=1)
            again = self.render(layers, "recovered", workers=2)
            self.assertTrue(result.read_bytes() == again.read_bytes())
            self.assertEqual(len(self.calls), 20)
            self.assertEqual(set(self.root.iterdir()), {self.src, self.ref, result, again})

    def test_oversize_recomputes_and_non_numeric_arrays_are_rejected(self):
        with LayerReplay(self.build, max_bytes=10000) as layers:
            a = self.render(layers, "a")
            b = self.render(layers, "b")
            self.assertEqual(len(self.calls), 40)
            self.assertTrue(a.read_bytes() == b.read_bytes())
        with LayerReplay(lambda i, *views: (np.full((2, 2), object()),)) as invalid:
            with self.assertRaisesRegex(ValueError, "numeric"):
                self.render(invalid, "bad")
            with self.assertRaisesRegex(ValueError, "registration"):
                self.render(invalid, "unbound", version="")
        self.assertFalse((self.root / "bad.mp4").exists())
