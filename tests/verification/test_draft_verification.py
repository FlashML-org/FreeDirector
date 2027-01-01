# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Post-render checks and seed selection in the raw restyle_by_draft tool."""
import unittest
from unittest.mock import patch

from freedirector.harness import ToolError, call
from freedirector.harness.composition import chains
from freedirector.harness.rendering import raw
from freedirector.harness import tools


class DraftVerification(unittest.TestCase):
    def setUp(self):
        self.args = dict(source="take", query="coat", rgb=[1, .1, .1], prompt="A red coat.",
                         phrase="red coat", id="rd")
        self.draft = dict(draft="draft.mp4", region={"latent_file": "region.pt"}, subject_share=.2)
        self.overlap = dict(overlap=.75, overlap_min=.3, overlap_min_frame=0)
        self.overlaps = {}
        self.detections = {}
        self.enterContext(patch.object(chains, "_inverted", return_value=False))
        self.enterContext(patch.object(tools, "_canvas", return_value=(128, 64, 24)))
        self.enterContext(patch.object(tools, "_resolve"))
        self.enterContext(patch.object(tools, "_stretches", return_value=None))
        self.enterContext(patch.object(chains, "call", side_effect=self.step))
        self.seen = self.enterContext(patch.object(chains, "_seen", wraps=chains._seen))
        self.checked = self.enterContext(patch.object(chains, "_checked", return_value={"met": True}))

    def step(self, name, args):
        if name == "draft_tint":
            return self.draft
        if name in ("import_video", "repair"):
            return {"job": args["id"]}
        if name == "composite":
            video = args["edited"] + ".mp4"
            return dict(video=video, edit_share=.25, **self.overlaps.get(video, self.overlap))
        if name == "detect":
            scores = self.detections.get(args["video"], [.8])
            return {"samples": [{"boxes": [[0, 0, 1, 1, score]] if score else []} for score in scores]}
        self.fail(name)

    def render(self, **options):
        args = dict(self.args, **options)
        plan = call("restyle_by_draft", args, dry_run=True)
        result = call("restyle_by_draft", args)
        self.assertEqual(plan["steps"], [step["tool"] for step in result["calls"]])
        return result

    def test_tint_is_a_pixel_result_without_synthetic_jobs_or_a_fake_overlap(self):
        self.draft["masks"] = "paint.npz"
        self.assertEqual(chains.renders_needed("restyle_by_draft", dict(finish="tint")), 0)
        self.assertFalse(raw.rendering("restyle_by_draft", dict(finish="tint")))
        self.assertTrue(raw.rendering("restyle_by_draft", dict(finish="refine")))
        result = self.render(finish="tint", query="coat", source_rgb=[0., 0., 1.])
        self.assertEqual(chains.made_renders("restyle_by_draft", result), [])
        self.assertIsNone(result["take_job"])
        self.assertIsNone(result["tries"][0]["seed"])
        self.assertNotIn("overlap", result["tries"][0])
        paint, composite, _ = result["calls"]
        self.assertEqual(paint["arguments"]["source_rgb"], [0., 0., 1.])
        self.assertEqual(composite["arguments"]["edited"], "draft.mp4")
        self.assertEqual(composite["arguments"]["masks"], "paint.npz")
        self.checked.assert_called_once()
        with self.assertRaisesRegex(ToolError, "seeds"):
            self.render(finish="tint", seeds=[0, 1])

    def test_fixed_outline_respects_the_supplied_query_and_colour_parameters(self):
        self.draft["masks"] = "paint.npz"
        for finish in ("tint", "refine"):
            for query in ("blue panels on a white cabinet", "the closest skater's yellow jersey",
                          "the red instrument’s body", "the surface of a blue parcel"):
                with self.subTest(finish=finish, query=query):
                    result = self.render(query=query, finish=finish, verify=False)
                    args = result["calls"][0]["arguments"]
                    self.assertEqual(args["query"], query)
                    self.assertNotIn("source_rgb", args)
        for options in (dict(finish="redraw"), dict(finish="tint", select="bright"),
                        dict(finish="refine", source_rgb=[.5, .5, .5])):
            args = {**self.args, "source_rgb": [1, 0, 0], **options}
            with self.assertRaisesRegex(ToolError, "source_rgb"):
                call("restyle_by_draft", args, dry_run=True)

    def test_single_seed_opt_out_keeps_measurements_without_visual_checks(self):
        self.draft.update(guards=[dict(query="hat", role="protect", frames_seen=0, frames_on_subject=0)],
                          warnings=["Check the hat."])
        result = self.render(verify=False)
        self.seen.assert_not_called()
        self.checked.assert_not_called()
        self.assertEqual((result["guards"], result["warnings"]), (self.draft["guards"], self.draft["warnings"]))
        self.assertEqual((result["take"], result["take_job"]), ("rd_k4.mp4", "rd_k4"))
        self.assertEqual(set(result["check"]), {"not_checked"})
        self.assertTrue(result["check"]["not_checked"])
        self.assertEqual(result["tries"], [dict(job="rd_k4", seed=0, video="rd_k4.mp4", edit_share=.25,
                                                check=result["check"], **self.overlap)])

    def test_missing_overlap_and_optional_draft_fields_are_omitted(self):
        self.overlap.clear()
        result = self.render(verify=False, seeds=[7])
        self.assertFalse({"overlap", "overlap_min", "overlap_min_frame"} & result["tries"][0].keys())
        self.assertFalse({"guards", "warnings"} & result.keys())

    def test_multiple_unverified_seeds_rank_by_detection_times_visibility_times_overlap(self):
        # Each of the first three would win if one factor were dropped.
        for seed, overlap, scores in [(1, .9, [.9, None]), (2, .4, [.95]), (3, 1., [.45]), (4, .75, [.9, .8])]:
            video = f"rd_k4_n{seed}.mp4"
            self.overlaps[video] = {"overlap": overlap}
            self.detections[video] = scores
        result = self.render(verify=False, seeds=[1, 2, 3, 4])
        self.assertEqual(self.seen.call_count, 4)
        self.checked.assert_not_called()
        self.assertEqual([(t["score_min"], t["shown"]) for t in result["tries"]],
                         [(.9, .5), (.95, 1.), (.45, 1.), (.8, 1.)])
        self.assertEqual(result["take_job"], "rd_k4_n4")
        for trial in result["tries"]:
            self.assertEqual(set(trial["check"]), {"not_checked"})
        self.assertEqual(result["check"], result["tries"][3]["check"])

    def test_omitted_verify_still_checks_a_single_seed(self):
        self.draft.update(guards=[], warnings=[])
        result = self.render()
        self.seen.assert_called_once()
        self.checked.assert_called_once()
        self.assertEqual((result["guards"], result["warnings"]), ([], []))
        self.assertEqual(result["check"], {"met": True})
        self.assertEqual(result["tries"][0]["score_min"], .8)

    def test_verified_seeds_prefer_a_passing_check(self):
        self.detections["rd_k4_n1.mp4"] = [.4]
        self.checked.side_effect = [{"met": False}, {"met": True}]
        result = self.render(verify=True, seeds=[0, 1])
        self.assertEqual((self.seen.call_count, self.checked.call_count), (2, 2))
        self.assertEqual((result["take_job"], result["check"]), ("rd_k4_n1", {"met": True}))

    def test_verify_requires_a_boolean(self):
        with self.assertRaisesRegex(ToolError, "verify: expected boolean"):
            call("restyle_by_draft", dict(self.args, verify="false"), dry_run=True)
