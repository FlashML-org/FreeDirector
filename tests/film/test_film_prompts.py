# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Prompt pairing changes a named occurrence, including when the words repeat."""
import unittest

from freedirector.harness import ToolError, call


class Pair(unittest.TestCase):
    def setUp(self):
        self.args = dict(shots=[dict(start_s=0, clauses=[dict(name="place", text="In a courtyard."),
                                                       dict(name="bag", text="A grey pouch.")]),
                                 dict(start_s=3.375, clauses=[dict(name="object", text="A grey pouch.")])],
                         replacements={"object": "A glass jar."}, overall_soundscape="Courtyard sounds.",
                         non_diegetic_music="None.", phrases=["glass jar", "grey pouch"], source_phrases=["In a"])

    def test_only_named_clause_changes(self):
        out = call("paired_prompts", self.args)
        self.assertTrue(out["source"].startswith("integrated_multimodal_description: [Shot 1] At 00:00.000, "))
        self.assertIn("[Shot 2] At 00:03.375, A glass jar.", out["target"])
        self.assertEqual(out["source"], out["target"].replace("glass jar", "grey pouch"))
        self.assertTrue(out["target"].endswith("overall_soundscape: Courtyard sounds.\nnon_diegetic_music: None."))

    def test_missing_repeated_overlapping_phrases_and_clause_errors(self):
        for extra in [dict(phrases=["Courtyard"]), dict(phrases=["jarred"]), dict(source_phrases=["grey pouch"]),
                      dict(phrases=["aaa"], replacements={"object": "AAAA"}), dict(replacements={"bogus": "x"}),
                      dict(replacements={"bag": 5}), dict(phrases=[" "])]:
            with self.subTest(extra=extra), self.assertRaises(ToolError):
                call("paired_prompts", dict(self.args, **extra), dry_run=True)
        self.args["shots"][1]["start_s"] = 0.00001
        with self.assertRaisesRegex(ToolError, "increase"):
            call("paired_prompts", self.args)
        self.args["shots"][1]["start_s"] = 2
        self.args["shots"][1]["clauses"][0]["name"] = "bag"
        with self.assertRaisesRegex(ToolError, "unique"):
            call("paired_prompts", self.args)
