# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector.harness.targeting.locating and the locate tool: a place named in words boxed by Qwen3-VL and the least sideways move
that puts a subject in it, checked (no model needed: Qwen3-VL is stood in for).

    python -m unittest tests.vision.test_locating
"""
import unittest

from freedirector.harness import call
from freedirector.harness.targeting import locating

COUPLE = [0.458, 0.604, 0.548, 0.75]


class Place(unittest.TestCase):
    def test_qwen3_vls_box_is_read_off_its_json_in_thousandths(self):
        """Live answer for "the right side of the road" (fenced JSON, 0..1000 of the frame)."""
        live = '```json\n{\n  "bbox_2d": [\n    565,\n    250,\n    998,\n    998\n  ],\n  "label": "the road"\n}\n```'
        self.assertEqual(locating.place_box(live), [0.565, 0.25, 0.998, 0.998])
        self.assertEqual(locating.place_box('[{"bbox_2d": [458, 604, 548, 750]}]'), COUPLE)
        for bad in ("the right half of the road", '{"bbox_2d": [500, 300, 400, 900]}', None):
            self.assertIsNone(locating.place_box(bad))
        self.assertEqual(locating.where("to the right side of the road"), "the right side of the road")

    def test_the_subject_goes_to_the_places_near_edge(self):
        """A side of a road is boxed past the curb (0.565-0.998): its middle would put the couple on the sidewalk;
        its near edge plus half the couple and a margin is the least move (the oracle moved 0.10)."""
        self.assertEqual(locating.shift_into(COUPLE, [0.565, 0.25, 0.998, 0.998]), 0.127)
        self.assertEqual(locating.shift_into(COUPLE, [0.0, 0.0, 0.4, 1.0]), -0.168)          # to a place on the left
        self.assertEqual(locating.shift_into(COUPLE, [0.3, 0.0, 0.8, 1.0]), 0.0)             # in it already
        self.assertIsNone(locating.shift_into(COUPLE, [0.6, 0.0, 0.65, 1.0]))                # narrower than it

    def test_the_moves_asked_run_from_its_centre_inside_to_its_whole_box_inside(self):
        road = [0.565, 0.25, 0.998, 0.998]
        self.assertEqual([round(v, 2) for v in locating.moves(COUPLE, road)], [0.08, 0.1, 0.13])
        self.assertEqual([round(v, 2) for v in locating.moves(COUPLE, [0.0, 0.0, 0.4, 1.0])], [-0.12, -0.15, -0.17])
        self.assertEqual(locating.moves(COUPLE, [0.3, 0.0, 0.8, 1.0]), [0.0])
        self.assertEqual(locating.moves(COUPLE, [0.6, 0.0, 0.65, 1.0]), [])


class Locate(unittest.TestCase):
    def test_the_least_move_qwen3_vl_calls_on_the_place_is_taken(self):

        asked = []
        found = locating.locate(lambda paths, q: asked.append(q) or '{"bbox_2d": [565, 250, 998, 998]}',
                                lambda paths, q: asked.append(q) or 0.9, "frame.png", lambda box: f"moved{box[0]:.3f}.png",
                                COUPLE, "to the right side of the road")
        self.assertEqual((found["dx"], found["moved"], found["verified"], found["image"]),
                         (0.082, [0.54, 0.604, 0.63, 0.75], True, "moved0.540.png"))
        self.assertEqual(asked, ['Output the bounding box of "the right side of the road" in this image as JSON.',
                                 "Is the object inside the green box on the right side of the road? Answer yes or no."])
        late = locating.locate(lambda paths, q: '{"bbox_2d": [565, 250, 998, 998]}',
                               lambda paths, q: 0.9 if paths == ["m0.585.png"] else 0.3, "frame.png",
                               lambda box: f"m{box[0]:.3f}.png", COUPLE, "the right side of the road")
        self.assertEqual((late["dx"], late["verified"], [t["p_yes"] for t in late["tried"]]),
                         (0.127, True, [0.3, 0.3, 0.9]))
        doubted = locating.locate(lambda paths, q: '{"bbox_2d": [565, 250, 998, 998]}', lambda paths, q: 0.2,
                                  "frame.png", lambda box: "m.png", COUPLE, "the right side of the road")
        self.assertFalse(doubted["verified"])
        unboxed = locating.locate(lambda paths, q: "I cannot see a road", lambda paths, q: 0.9, "frame.png",
                                  lambda box: "m.png", COUPLE, "the right side of the road")
        self.assertEqual((unboxed["place"], unboxed["dx"]), (None, None))

    def test_the_tool_checks_its_arguments(self):
        dry = call("locate", {"video": "take", "words": "the sidewalk", "box": COUPLE, "t": 0.9}, dry_run=True)
        self.assertEqual((dry["words"], dry["box"]), ("the sidewalk", COUPLE))
        from freedirector.harness import ToolError
        with self.assertRaises(ToolError):
            call("locate", {"video": "take", "words": "the sidewalk", "box": [0.1, 0.2], "t": 0.9}, dry_run=True)


if __name__ == "__main__":
    unittest.main()
