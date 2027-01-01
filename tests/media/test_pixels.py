# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The pixel level without a GPU: a take's or a run's frames read as arrays (by a second, a range, a shot or all), only
from the home's runs and the session's folder; frames written as a clip in the folder only, kept as the session's for
finish; open_video bringing in a clip of the code's or a take's own video. The videos are tiny grey ramps.

    python -m unittest tests.media.test_pixels
"""
import os
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from freedirector import edit
from freedirector.codecs import viz
from freedirector.edit.operations import see
from freedirector.edit.execution import session
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Shot, Take
from freedirector.harness import client


def ramp(path, n=48):
    """A clip of n frames, 64 x 96, whose frame i is grey 5 * i."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    viz.write_video(path, np.stack([np.full((64, 96, 3), 5 * i, np.uint8) for i in range(n)]), crf=8)


def greys(frames):
    return [round(f.mean() / 5) for f in frames]


class InFolder(unittest.TestCase):
    """A session's folder as the working directory, the runs in its home: take1 is a 2 s ramp of two shots."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = os.path.realpath(tmp.name)
        for name, sub in (("JOBS", "jobs"), ("OUT", "harness")):
            patch = mock.patch.object(client, name, os.path.join(self.home, "runs", sub))
            patch.start()
            self.addCleanup(patch.stop)
        self.folder = os.path.join(self.home, "agents", "s1")
        os.makedirs(self.folder)
        cwd = os.getcwd()
        os.chdir(self.folder)
        self.addCleanup(os.chdir, cwd)
        ramp(os.path.join(client.JOBS, "take1", "video.mp4"))
        self.take = Take("take1", "a grey ramp", (Shot(1, 0.0, 1.0), Shot(2, 1.0, 2.0)), 2.0, 96, 64)


class ReadFrames(InFolder):
    def test_a_takes_frames_by_a_second_a_range_a_shot_or_all(self):
        every = edit.read_frames(self.take)
        self.assertEqual((every.shape, every.dtype, greys(every)), ((48, 64, 96, 3), np.uint8, list(range(48))))
        self.assertEqual(greys(edit.read_frames("take1", 0.5)), [12])
        self.assertEqual(greys(edit.read_frames(self.take, [0.25, 0.5])), list(range(6, 12)))
        first, second = (edit.read_frames(self.take, self.take.shot(n)) for n in (1, 2))
        self.assertEqual((greys(first), greys(second)), (list(range(24)), list(range(24, 48))))
        for when in (2.0, [2.0, 3.0]):
            with self.subTest(when=when), self.assertRaisesRegex(EditError, "frames from 0 to 1.958 s"):
                edit.read_frames(self.take, when)

    def test_it_reads_the_homes_runs_and_the_folder_only(self):
        """A layer tool's output (the harness's runs) and a clip of the code's read; any other file is refused, one the
        sandbox leaves to read too (the home's takes, another session's folder)."""
        out, mine, takes, other = (os.path.join(self.home, *p) for p in (
            ("runs", "harness", "finish", "branch_r1_1a2b3c4d.mp4"), ("agents", "s1", "clips", "cut.mp4"),
            ("takes", "web.mp4"), ("agents", "s2", "cut.mp4")))
        for path in (out, mine, takes, other):
            ramp(path, 4)
        self.assertEqual([len(edit.read_frames(p)) for p in (out, mine, "clips/cut.mp4")], [4, 4, 4])
        for path in (takes, other, "../s2/cut.mp4"):
            with self.subTest(path=path), self.assertRaisesRegex(EditError, "reads a take's or a run's video"):
                edit.read_frames(path)
        with self.assertRaisesRegex(EditError, "no video at"):
            edit.read_frames("take2")

    def test_a_link_in_the_folder_is_judged_where_it_leads(self):

        other = os.path.join(self.home, "agents", "s2", "cut.mp4")
        ramp(other, 4)
        os.symlink(other, "link.mp4")
        os.symlink(os.path.dirname(other), "s2")
        for name in ("link.mp4", "s2/cut.mp4"):
            with self.subTest(name=name), self.assertRaisesRegex(EditError, "reads a take's or a run's video"):
                edit.read_frames(name)
        cut = edit.read_frames(self.take, [0.0, 0.5])
        with session.opened():
            for name in ("link", "s2/new"):
                with self.subTest(name=name), self.assertRaisesRegex(EditError, "writes only in your folder"):
                    edit.write_video(cut, name)
        self.assertEqual((len(viz.read_video(other)), os.listdir(os.path.dirname(other))), (4, ["cut.mp4"]))


class WriteVideo(InFolder):
    def test_frames_go_as_a_clip_in_the_folder_only_and_the_session_keeps_it(self):
        cut = np.concatenate([edit.read_frames(self.take, [0.0, 0.5]), edit.read_frames(self.take, [1.0, 1.5])])
        with session.opened() as s:
            path = edit.write_video(cut, "clips/cut")
            still = edit.write_video(list(cut[:2]), "still.mp4")
        self.assertEqual((path, s.made), (os.path.join(self.folder, "clips", "cut.mp4"), [path, still]))
        self.assertEqual(greys(edit.read_frames(path)), list(range(12)) + list(range(24, 36)))
        for name in ("../s2/cut", os.path.join(self.home, "takes", "cut"), os.path.join(client.JOBS, "take1", "v")):
            with self.subTest(name=name), self.assertRaisesRegex(EditError, "writes only in your folder"):
                edit.write_video(cut, name)
        for frames, said in ((cut.astype(float), "float64 [24, 64, 96, 3]"), (cut[0], "uint8 [64, 96, 3]"),
                             (cut[..., :1], "uint8 [24, 64, 96, 1]"), (cut[:0], "uint8 [0, 64, 96, 3]")):
            with self.subTest(said=said), self.assertRaisesRegex(EditError, re.escape(said)):
                edit.write_video(frames, "bad")
        self.assertFalse(os.path.exists(os.path.join(self.folder, "bad.mp4")))

    def test_a_name_that_names_no_clip_is_refused(self):

        cut = edit.read_frames(self.take, [0.0, 0.5])
        with session.opened() as s:
            for name in (123, None, "", ".mp4", "clips/", ".", "clips/..", ".cut"):
                with self.subTest(name=name), self.assertRaisesRegex(EditError, "takes a name for the clip"):
                    edit.write_video(cut, name)
        self.assertEqual((s.made, os.listdir(self.folder)), ([], []))

    def test_open_video_brings_in_a_clip_of_the_codes_or_a_takes_own_video(self):
        sent = []

        def call(name, args=None, dry_run=False):
            sent.append((name, args["path"], args["noise_from"]))
            return {"job": "web1", "dry_run": True}

        with session.opened(), mock.patch.object(see, "call", call):
            clip = edit.write_video(edit.read_frames(self.take, [0.0, 0.5]), "cut")
            for path in (clip, self.take):
                edit.open_video(path, "a grey ramp", frames=5, width=96, height=64, noise_from=self.take)
        self.assertEqual(sent, [("import_video", clip, "take1"),
                                ("import_video", os.path.join(client.JOBS, "take1", "video.mp4"), "take1")])


if __name__ == "__main__":
    unittest.main()
