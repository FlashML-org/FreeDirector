# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The shared plan accepts literal colours and keeps caller-supplied descriptions."""
import unittest

from freedirector.harness.targeting import subject
from freedirector.harness.targeting.appearance import color_request, surface


class ColorRequest(unittest.TestCase):
    def test_source_colour_never_replaces_the_track_with_an_owner(self):
        self.assertEqual(surface("red sleeve of the black sweater"), ("", "sleeve of the black sweater", [1., 0., 0.]))
        self.assertEqual(surface("red patches on the white vest"), ("", "patches on the white vest", [1., 0., 0.]))
        self.assertEqual(surface("light sky blue rain boots")[1], "rain boots")
        for query in ("blue green vase", "red and white cap", "red jacket's zipper", "blue guitar’s body",
                      "exterior of a blue van"):
            with self.subTest(query=query):
                draft = subject.draft(query, "teal")
                self.assertEqual(draft.options["new_query"], query)
                self.assertNotIn("source_rgb", draft.options)

    def test_only_the_parts_colour_is_replaced_in_an_owned_phrase(self):
        draft = subject.draft("the closest climber's red coat", "teal")
        self.assertEqual(draft.phrase, "the closest climber's teal coat")
        self.assertEqual(draft.options["source_rgb"], [1., 0., 0.])
        self.assertEqual(draft.options["new_query"], "the closest climber's coat")
        self.assertEqual(subject.draft("a blue guitar’s body", "green").phrase, "a blue guitar’s green body")

    def test_exact_css_names_take_precedence_over_shades(self):
        for target, rgb in [
            ("green", (0, 128, 0)),
            ("  Light  Sky Blue ", (135, 206, 250)),
            ("light-sky-blue", (135, 206, 250)),
            ("LightSkyBlue", (135, 206, 250)),
            ("maroon red", (128, 0, 0)),
            ("the navy blue rain jacket", (0, 0, 128)),
            ("a dark green rain jacket", (0, 100, 0)),
            ("her lime-green rain jacket", (50, 205, 50)),
        ]:
            with self.subTest(target=target):
                plan = subject.draft("red rain jacket", target)
                self.assertEqual(plan.change, "recolor")
                self.assertEqual(plan.colour, [v / 255 for v in rgb])
                self.assertEqual(plan.options["source_rgb"], [1., 0., 0.])

    def test_only_color_words_go_to_the_native_color_lookup(self):
        for target, words in [("bright green", "bright green"), ("a BRIGHT-green hat", "bright green"),
                              ("neon sky blue hat", "neon sky blue"), ("scarlet", "scarlet")]:
            with self.subTest(target=target):
                self.assertEqual(subject.draft("blue hat", target).colour, words)

    def test_require_one_color_and_no_change_of_object_or_material(self):
        for target in ("", None, "bright", "striped", "blue leather hat", "red and blue", "black-white",
                       "red blue hat", "green hat with spots", "a blue hat on a table", "yellow stripes",
                       "orange fox", "a bright green frog", "green hard hat", "make it green", "#123456"):
            with self.subTest(target=target):
                self.assertIsNone(color_request("hat", target))
        # A shared last word cannot establish that both names refer to the same kind of object.
        self.assertEqual(subject.draft("red cargo van", "blue van").change, "replace")


class Describe(unittest.TestCase):
    def test_plain_colours_and_materials_keep_multiword_subjects(self):
        for query, target, name in [
            ("the sky blue jacket", "teal", "jacket"),
            ("her dark-red rain boots", "bright green", "rain boots"),
            ("a dark slate gray door", "navy", "door"),
            ("the red traffic light", "light blue", "traffic light"),
            ("white ceramic kitchen serving bowl", "blue", "ceramic kitchen serving bowl"),
        ]:
            with self.subTest(query=query):
                plan = subject.draft(query, target)
                self.assertEqual((plan.phrase, plan.options["new_query"]), (f"{target} {name}", name))

    def test_material_text_is_supplied_verbatim_without_a_pattern_dictionary(self):
        for target in ("striped", "black and white stripes", "a floral pattern", "embroidered design",
                       "metallic coating", "with blue spots", "red with white dots", "a striped shirt",
                       "Shirt with green checks", "tessellated iridescent scales"):
            with self.subTest(target=target):
                plan = subject.draft("his blue shirt", target, "restyle")
                self.assertEqual(plan.options["new_query"], "shirt")
                self.assertEqual(plan.phrase.lower().split().count("shirt"), 1)
                self.assertIn(target, plan.phrase)
                self.assertNotIn("source_rgb", plan.options)
        self.assertEqual(subject.draft("a gray hat", "crosshatched", "restyle").phrase, "crosshatched hat")
        self.assertEqual(subject.draft("the blue polo shirt", "a white polo shirt").phrase, "a white polo shirt")
        plan = subject.draft("coffee mug", "brushed copper mug", "restyle")
        self.assertEqual((plan.phrase, plan.options["new_query"]), ("brushed copper mug", "coffee mug"))

    def test_replace_keeps_the_complete_destination_and_ignores_old_pigment(self):
        for target in ("an orange fox", "a red panda", "an ice cream truck with a bell", "large red and white kite"):
            with self.subTest(target=target):
                plan = subject.draft("the yellow van", target, "replace")
                self.assertEqual((plan.phrase, plan.options["new_query"]), (target, target))
                self.assertNotIn("source_rgb", plan.options)
