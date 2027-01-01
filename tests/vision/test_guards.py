# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A branch's guard before it is queued: a mask holding no latent cell is refused when nothing else of the branch
re-renders, a finished video where a take or an edit's job is wanted is refused with the way in, and finish takes only
a finished layer tool's video (no GPU: the masks' grids are mocked).

    python -m unittest tests.vision.test_guards
"""
import os
import tempfile
import unittest
from unittest import mock

from freedirector.harness import ToolError, call, client, jobs, tools

BOX = {"box": [0, 0, 1, 1]}
BRANCH = {"id": "b1", "kind": "branch", "source": "take", "mask": BOX}
EDITS = {"id": "b2", "kind": "branch", "source": "take", "edits": [{"name": "cone", "mask": BOX}]}
FLOWEDIT = {"id": "f1", "kind": "branch", "source": "take", "mask": {"union": [BOX, BOX], "feather": 1}}   # as sent


class EmptyRegions(unittest.TestCase):
    def submit(self, job, stretches, dry_run=False):
        with mock.patch.object(client, "default_worker", return_value="WA"), \
                mock.patch.object(tools, "_stretches", return_value=stretches), \
                mock.patch.object(client, "record", return_value=None), \
                mock.patch.object(tools, "_missing_server", return_value=None), \
                mock.patch.object(client, "submit", return_value="queued") as queued:
            res = tools._submit(job, None, False, 60, dry_run)
        return res, queued.called

    def test_a_branch_whose_mask_holds_no_latent_cell_is_refused(self):
        """Only repair refused an empty region; a branch (a mask, an edit list, or flowedit's
        union) queued one and spent its steps and a decode on a copy of the source. The worker's own grid is read
        exactly (_stretches), as repair's refusal does, so a single cell is no empty region."""
        for job in (BRANCH, EDITS, FLOWEDIT):
            with self.subTest(job=job["id"]), self.assertRaisesRegex(ToolError, "holds no latent cell"):
                self.submit(job, [])
            with self.subTest(job=job["id"]):
                self.assertEqual([self.submit(job, s)[1] for s in ([[0.71, 0.71]], None)], [True, True])

    def test_a_branch_that_re_renders_beyond_its_masks_a_dry_run_and_other_jobs_are_not_guarded(self):
        """A margin, until or state_ops re-renders cells outside the masks; latent_edit's ops
        and repair keep their own rules; a dry run shows the masks' sizes as before, with no refusal."""
        jobs_let = [dict(BRANCH, margin={"grow": 2}), dict(BRANCH, until=5), dict(BRANCH, state_ops=[{"op": "x"}]),
                    {**EDITS, "edits": [{"name": "cone", "mask": BOX, "until": 5}]},
                    {"id": "l1", "kind": "latent_edit", "source": "take", "ops": [{"type": "fill", "mask": BOX}]}]
        for job in jobs_let:
            with self.subTest(job=job):
                self.assertTrue(self.submit(job, [])[1])
        res, queued = self.submit(BRANCH, [], dry_run=True)
        self.assertEqual((queued, res["would"], "warnings" in res), (False, "submit", False))

    def test_a_repairs_dry_run_shows_its_empty_region_instead_of_refusing(self):
        """repair's refusal names dry_run as the way to see the region's size, and its dry run
        raised the refusal too."""
        with mock.patch.object(tools, "_stretches", return_value=[]), \
                mock.patch.object(tools, "_mask_size", return_value={"coverage": 0.0, "re_rendered": 0.0}), \
                mock.patch.object(tools, "_finished", return_value={"job": {"id": "take"}}), \
                mock.patch.object(client, "prompt_of", return_value="a prompt"):
            res = call("repair", {"source": "take", "start": 4, "mask": BOX}, dry_run=True)
            with self.assertRaisesRegex(ToolError, "holds no latent cell"):
                tools.repair("take", 4, BOX, wait=False)
        self.assertEqual((res["would"], res["mask_size"]["coverage"]), ("submit", 0.0))

    def test_a_repair_of_a_finished_video_says_to_import_it_first(self):
        """A finished mp4 (finish_edit's, a layer tool's) keeps no states to re-render: repair called it an unknown
        job; it names the way in, import_video, in a dry run too."""
        for source in ("finish/branch_r1_ab12cd34.mp4", "/runs/r1_removed.mp4"):
            for dry in (False, True):
                with self.subTest(source=source, dry_run=dry), \
                        self.assertRaisesRegex(ToolError, "is a video file, not a take: import_video it first"):
                    call("repair", {"source": source, "start": 5, "mask": BOX}, dry_run=dry)

    def test_clip_suggests_the_smallest_covering_grid_and_checks_known_bounds(self):
        with mock.patch.object(client, "record", return_value={"canvas": [960, 544, 124]}), \
                mock.patch.object(client, "submit", side_effect=AssertionError):
            args = dict(source="take", prompt="An unbroken pan.")
            for selection, expected in [([3, 5], r"\[0,6\]"), ([10, 17], r"\[10,21\]"),
                                        ([12, 16], r"\[10,16\]"), ([35, 35], r"\[35,36\]"),
                                        ([30, 41], r"\[0,36\]"), ([15, 12], "increasing")]:
                with self.assertRaisesRegex(ToolError, expected):
                    call("clip", dict(args, latents=selection), dry_run=True)

    def test_a_branch_a_clip_or_an_import_from_a_finished_video_says_to_import_it_first(self):
        """Branching on a finished mp4 still called it a job of unknown status ("branch from a
        finished generate or branch job"). Branch, flowedit, clip and import_video's noise_from name the way in,
        import_video, as repair does, in a dry run too."""
        mp4 = "/runs/r1_removed.mp4"
        shirt = {"name": "shirt", "kind": "look", "time": [0, 5.0], "query": "grey t-shirt", "phrase": "red t-shirt"}
        with tempfile.TemporaryDirectory() as tmp:
            clip = os.path.join(tmp, "clip.mp4")
            open(clip, "w").close()
            for name, args in (("branch", {"source": mp4, "mask": BOX}),
                               ("flowedit", {"source": mp4, "edits": [shirt], "prompt": "A man in a red t-shirt."}),
                               ("clip", {"source": mp4, "latents": [0, 26], "prompt": "a clip"}),
                               ("import_video", {"path": clip, "prompt": "a clip", "noise_from": mp4})):
                for dry in (False, True):
                    with self.subTest(tool=name, dry_run=dry), \
                            self.assertRaisesRegex(ToolError, "is a video file, not a take: import_video it first"):
                        call(name, args, dry_run=dry)

    def test_a_seams_check_or_a_finish_of_a_finished_video_names_the_job_that_made_it(self):

        for name in ("check_seams", "finish_edit"):
            with self.subTest(tool=name), self.assertRaisesRegex(
                    ToolError, "r1_removed.mp4 is a video file: give the branch or repair that made it"):
                call(name, {"edited": "/runs/r1_removed.mp4"})

    def test_a_dry_run_of_a_seams_check_or_a_finish_refuses_a_video_file_as_the_call_does(self):

        for name in ("check_seams", "finish_edit"):
            with self.subTest(tool=name):
                with self.assertRaisesRegex(ToolError, "r1_removed.mp4 is a video file: give the branch or repair "
                                                       "that made it"):
                    call(name, {"edited": "/runs/r1_removed.mp4"}, dry_run=True)
                with mock.patch.object(client, "record", return_value=None):
                    self.assertEqual(call(name, {"edited": "r9"}, dry_run=True)["edited"], "r9")


class Outputs(unittest.TestCase):
    def test_a_raw_tinted_draft_is_not_a_finished_video(self):
        """OUTPUTS let draft_tint's raw draft (before its repair and composite) be finished."""
        self.assertEqual((jobs.made_files("draft_tint", {"draft": "/x/d.mp4"}),
                          jobs.made_files("restyle_by_draft", {"take": "/x/t.mp4"})), ([], ["/x/t.mp4"]))

    def test_a_removals_finished_take_is_a_video_the_session_made(self):
        """remove_by_repair's take (finish_edit's video of its repair) may be a session's final run."""
        self.assertEqual(jobs.made_files("remove_by_repair", {"take": "/x/r.mp4", "take_job": "r1"}), ["/x/r.mp4"])

    def test_restyle_by_drafts_take_is_listed_once_beside_its_tries(self):
        """Its take is one of its tries' videos, so a call's "made" listed it twice."""
        tries = [{"video": "/x/t1.mp4"}, {"video": "/x/t2.mp4"}]
        self.assertEqual(jobs.made_files("restyle_by_draft", {"take": "/x/t2.mp4", "tries": tries}),
                         ["/x/t2.mp4", "/x/t1.mp4"])


if __name__ == "__main__":
    unittest.main()
