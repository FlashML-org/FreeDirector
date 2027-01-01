# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector.harness.targeting.colours and the colour tool: a replacement's main colour from its words (Qwen3-VL stood in for).

    python -m unittest tests.vision.test_colours
"""
import unittest
from unittest import mock

from freedirector.harness import ToolError, call
from freedirector.harness.targeting import colours


class Colour(unittest.TestCase):
    def test_three_numbers_are_the_colour_as_fractions(self):
        self.assertEqual(colours.rgb("166, 230, 46"), [0.651, 0.902, 0.18])
        self.assertEqual(colours.rgb("RGB(166 230 46)."), [0.651, 0.902, 0.18])
        for bad in ("lime green", "166, 230", "300, 20, 20", None):
            self.assertIsNone(colours.rgb(bad))

    def test_the_tool_asks_and_refuses_an_answer_without_a_colour(self):
        from freedirector import prompts
        from freedirector.runtime import servers
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(prompts, "ask", return_value={"text": "166, 230, 46"}) as ask:
            res = call("colour", {"words": "a lime-green plastic toy dinosaur"})
            self.assertEqual(res["rgb"], [0.651, 0.902, 0.18])
            asked = ask.call_args[0][1]
            self.assertIn("surface of a lime-green plastic toy dinosaur measure in a photograph?", asked)
            # What the pure colours of a photograph measure comes first: asked with no measure, blue was 0, 0, 255.
            self.assertIn("a blue one 30, 85, 190", asked)
            ask.return_value = {"text": "It is green."}
            with self.assertRaisesRegex(ToolError, "gives no colour"):
                call("colour", {"words": "a lime-green plastic toy dinosaur"})


if __name__ == "__main__":
    unittest.main()
