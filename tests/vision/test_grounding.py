# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector.harness.targeting.grounding and the ground tool: an object named in words found shot by shot (the detector's boxes,
each asked about by Qwen3-VL; the words' place in the frame or a numbered question among several) and checked before
an edit (unsettled ambiguity; the object followed and asked about again). No model needed: the detector and Qwen3-VL
are stood in for.

    python -m unittest tests.vision.test_grounding
"""
import os
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from freedirector.harness import ToolError, call
from freedirector.harness.targeting import grounding
from freedirector.harness import tools

LEFT, MIDDLE, RIGHT = [0.1, 0.4, 0.2, 0.9], [0.4, 0.5, 0.45, 0.7], [0.5, 0.4, 0.6, 0.9]
SHOT = [0.0, 2.0]                                   # frames 0-47


class Boxes:
    """The detector stood in for: boxes per frame index (each fake frame holds its index in its first pixel), for any
    query or only for one."""

    def __init__(self, boxes=(LEFT, RIGHT), only=None, frames_with=range(48)):
        self.found, self.only, self.frames_with = [list(b) for b in boxes], only, set(frames_with)

    def boxes(self, image, query, threshold=0.35):
        i = int(np.asarray(image)[0, 0, 0])
        if (self.only and query != self.only) or i not in self.frames_with:
            return [], []
        return list(self.found), [1.0 - 0.1 * k for k in range(len(self.found))]


def frames(n=48):
    out = np.zeros((n, 8, 8, 3), np.uint8)
    out[:, 0, 0, 0] = np.arange(n)
    return out


def png(frame, box):
    return f"f{int(frame[0, 0, 0])}_x{box[0]}.png"


def judge(yes):
    """Qwen3-VL stood in for: yes(frame index, box's x0) from the drawn image's name; the questions kept."""
    asked = []

    def answer(paths, q):
        asked.append(q)
        i, x = re.match(r"f(\d+)_x([\d.]+)\.png", paths[0]).groups()
        return yes(int(i), float(x))
    answer.asked = asked
    return answer


class Words(unittest.TestCase):
    def test_the_detector_gets_the_head_of_the_words(self):
        cases = {"the hooded runner in front of the parked car": ("hooded runner", False),
                 "the small red leather travel bag by the gate": ("small red leather travel bag", False),
                 "the closest skier's red scarf": ("red scarf", False),
                 "the farthest cup": ("cup", False),
                 "the mug nearest the vase": ("mug", False),
                 "the bystander running on the far left of the frame, nearest the camera": ("bystander running", False),
                 "the running couple": ("person", True), "The dinosaur": ("dinosaur", False),
                 "the two bystanders on the left": ("two bystanders", True),
                 "the old building on the left": ("old building", False), "a man holding a cup": ("man", False),
                 "the bus": ("bus", False), "a giant children's wind-up toy dinosaur of lime-green plastic":
                     ("wind-up toy dinosaur", False),
                 "the young running couple": ("person", True),
                 "the hooded running man": ("hooded running man", False),
                 "a woman holding the umbrella": ("woman", False), "the man running": ("man running", False),
                 "a bronze casting on the table": ("bronze casting", False),
                 "his black wingsuit": ("black wingsuit", False), "the dancer's black jacket": ("black jacket", False),
                 "her gloves": ("gloves", True)}
        for words, want in cases.items():
            with self.subTest(words=words):
                self.assertEqual(grounding.query_of(words), want)
        with self.assertRaises(ValueError):
            grounding.query_of("the")
        self.assertIn("casting", grounding.named("a bronze casting on the table"))

    def test_words_naming_a_thing_someone_has_name_the_thing(self):
        owned = {"his black wingsuit": True, "the dancer's black jacket": True, "her red gloves": True,
                 "the black jacket": False, "the dancer": False, "a man holding his hat": False, "his": False}
        for words, want in owned.items():
            with self.subTest(words=words):
                self.assertEqual(grounding.owned(words), want)

    def test_a_thing_asked_only_in_another_colour_is_recoloured(self):
        """Into asks for the thing the words name only
        in another colour (a shade before it): not in the same one, another material, a pattern or another thing."""
        cases = {("the black jacket", "a bright yellow jacket"): True, ("the dancer's jacket", "a yellow jacket"): True,
                 ("his black wingsuit", "a bright-yellow wingsuit"): True, ("the white robe", "her crimson robe"): True,
                 ("the yellow jacket", "a bright yellow jacket"): False,
                 ("the jacket", "a black leather jacket"): False, ("the black jacket", "a denim jacket"): False,
                 ("the black jacket", "a yellow jacket with red stripes"): False,
                 ("his black wingsuit", "a white space suit"): False, ("the dinosaur", "a toy dinosaur"): False,
                 ("the boxer", "a ninja in a black hood and mask"): False, ("the jacket", "a"): False}
        for (words, into), want in cases.items():
            with self.subTest(words=words, into=into):
                self.assertEqual(grounding.recoloured(words, into), want)

    def test_a_possessive_is_its_apostrophe_not_a_word_s(self):

        cases = {"the dogs' collars": ("collars", True), "the dancer\u2019s black jacket": ("black jacket", True),
                 "the girls' red scarves on the left": ("red scarves", True), "a model s car": ("model s car", False),
                 "the s curve": ("s curve", False)}
        for words, want in cases.items():
            with self.subTest(words=words):
                self.assertEqual((grounding.query_of(words)[0], grounding.owned(words)), want)

    def test_the_words_may_say_what_the_object_wears_or_carries(self):
        cases = {"the fighter in the red jacket": ["jacket"], "the boxer with the red headband": ["headband"],
                 "a man wearing a hat and a scarf, holding a cup": ["hat", "scarf", "cup"],
                 "a young man in a black jacket and black trousers with red stripes": ["jacket", "trousers", "stripes"],
                 "the woman in front of the car": [], "the man in the car": ["car"],
                 "the hooded runner on the left": [], "the running couple": []}
        for words, want in cases.items():
            with self.subTest(words=words):
                self.assertEqual(grounding.worn_words(words), want)

    def test_the_words_place_in_the_frame_is_read_apart_from_the_kind(self):
        cases = {"the second bystander from the left": ("the bystander", {"side": "left", "rank": 1}),
                 "the bystander on the right": ("the bystander", {"side": "right", "rank": 0}),
                 "the hooded runner on the left, in front of the parked car":
                     ("the hooded runner, in front of the parked car", {"side": "left", "rank": 0}),
                 "the bystander nearest the camera on the left":
                     ("the bystander", {"side": "left", "rank": 0, "depth": "near"}),
                 "the leftmost car": ("the car", {"side": "left", "rank": 0}),
                 "the elk in the background": ("the elk", {"depth": "far"}),
                 "the hooded runner in front of the parked car": ("the hooded runner in front of the parked car", {})}
        for words, want in cases.items():
            with self.subTest(words=words):
                self.assertEqual(grounding.spatial(words), want)

    def test_a_place_picks_by_position_and_size(self):
        boxes = [RIGHT, LEFT, MIDDLE]
        self.assertEqual(grounding.by_place(boxes, {"side": "left", "rank": 1}), 2)          # the middle one
        self.assertEqual(grounding.by_place(boxes, {"side": "right", "rank": 0}), 0)
        self.assertEqual(grounding.by_place(boxes, {"side": "left", "rank": 0, "depth": "near"}), 1)  # left, larger
        self.assertEqual(grounding.by_place(boxes, {"depth": "far"}), 2)
        self.assertIsNone(grounding.by_place(boxes, {"side": "left", "rank": 3}))

    def test_a_numbered_answer_names_a_box(self):
        self.assertEqual([grounding.choice(a, 3) for a in ("2", "Box 3.", "0", "none", "7")], [1, 2, None, None, None])
        with tempfile.TemporaryDirectory() as d:
            path = grounding.numbered(np.zeros((64, 64, 3), np.uint8), [LEFT, RIGHT], os.path.join(d, "n", "s.png"))
            pixels = np.asarray(Image.open(path))
        self.assertEqual(tuple(pixels[round(0.4 * 64) + 1, round(0.15 * 64)]), (0, 255, 0))   # the first box's edge

    def test_an_answer_with_no_number_names_every_box_only_when_its_words_do(self):

        self.assertEqual([grounding.choices(a, 3) for a in ("All of them.", "Both", "both of them", "All 0", "None")],
                         [[0, 1, 2], [], [], [], []])
        self.assertEqual([grounding.choices(a, 2) for a in ("Both of them.", "all", "Both: none", "2, 1")],
                         [[0, 1], [0, 1], [], [1, 0]])


class Shot(unittest.TestCase):
    def ground(self, yes, words="the one in the coat", per=None, group=False, ask=None):
        said = judge(yes)
        self.asked = said.asked
        return grounding.ground_shot(per or Boxes(), said, frames(), "runner", words, SHOT, png, group, ask,
                                     (lambda frame, boxes: "sheet.png") if ask else None)

    def test_the_box_it_calls_the_object_is_taken_and_confirmed_along_its_track(self):
        s = self.ground(lambda i, x: 0.9 if x == 0.5 else 0.2)
        [m] = s["members"]
        self.assertEqual((s["found"], s["t"], m["point"], m["box"], s["others"], s["chosen_by"], s["ambiguous"]),
                         (True, 1.0, [0.55, 0.65, 1.0], RIGHT, [], "yes", False))
        self.assertEqual([c["t"] for c in m["confirm"]], [0.375, 1.625])        # nearest a sixth and five sixths in
        self.assertTrue(s["verified"] and all(c["box"] == RIGHT for c in m["confirm"]))
        self.assertEqual(m["followed"], [0.0, 1.875])
        self.assertEqual(grounding.warnings({"words": "x", "query": "runner", "shots": [s]}), [])

    def test_several_boxes_called_it_and_nothing_to_settle_them_is_ambiguous(self):

        s = self.ground(lambda i, x: 0.9 if x == 0.5 else 0.8)
        self.assertEqual((s["members"][0]["box"], s["others"], s["ambiguous"]),
                         (RIGHT, [{"point": [0.15, 0.65, 1.0], "box": LEFT, "p_yes": 0.8}], True))
        [w] = grounding.warnings({"words": "the one in the coat", "query": "runner", "shots": [s]})
        self.assertIn("2 objects are called 'the one in the coat' at 1.0 s: the one taken at [0.55, 0.65] (yes 0.9), "
                      "others at [0.15, 0.65] (yes 0.8)", w)

    def test_a_numbered_question_settles_several_boxes_called_it(self):
        asked = []
        both = lambda i, x: 0.9 if x == 0.5 else 0.8
        s = self.ground(both, ask=lambda paths, q: asked.append(q) or "2")          # the second surest: LEFT
        self.assertEqual((s["members"][0]["box"], s["chosen_by"], s["ambiguous"]), (LEFT, "choice", False))
        self.assertIn("numbered 1 to 2. Which box shows the one in the coat?", asked[0])
        none = self.ground(both, ask=lambda paths, q: "0")
        self.assertEqual((none["members"][0]["box"], none["ambiguous"]), (RIGHT, True))

    def test_a_pick_holding_only_a_part_gives_way_to_the_box_round_it(self):

        whole, part = (0.1, 0.1, 0.4, 0.9), (0.15, 0.1, 0.35, 0.3)
        def ground(is_part, pick="2"):
            asked = []
            def said(paths, q):
                asked.append(q)
                return is_part if q.startswith("Is only a part") else 0.9
            s = grounding.ground_shot(Boxes(boxes=(whole, part)), said, frames(), "clock", "the grandfather clock", SHOT, png,
                                      ask=lambda paths, q: pick, sheet=lambda frame, boxes: "sheet.png")
            return s, asked
        s, asked = ground(0.98)
        self.assertEqual((s["members"][0]["box"], s["others"], s["chosen_by"]), (list(whole), [], "choice"))
        self.assertIn("Is only a part of the grandfather clock inside the green box", asked[2])
        s, _ = ground(0.1)
        self.assertEqual((s["members"][0]["box"], [o["box"] for o in s["others"]]), (list(part), [list(whole)]))
        s, _ = ground(0.98, pick="1")                       # the whole one picked: its part is not one of the others
        self.assertEqual((s["members"][0]["box"], s["others"]), (list(whole), []))
        s, _ = ground(0.1, pick="1")                        # a smaller look-alike in front of it is
        self.assertEqual([o["box"] for o in s["others"]], [list(part)])

    def test_the_words_place_picks_among_the_boxes_called_their_kind(self):

        s = self.ground(lambda i, x: 0.9, "the second runner from the left", per=Boxes((RIGHT, LEFT, MIDDLE)))
        self.assertEqual((s["members"][0]["box"], s["chosen_by"], s["ambiguous"]), (MIDDLE, "place", False))
        self.assertIn("green box the runner?", self.asked[0])
        self.assertFalse(self.ground(lambda i, x: 0.9, "the fourth runner from the left",
                                     per=Boxes((RIGHT, LEFT, MIDDLE)))["found"])

    def test_a_track_that_became_another_object_is_not_verified(self):
        s = self.ground(lambda i, x: 0.9 if x == 0.5 and 20 < i < 30 else 0.1)      # neither later look calls it
        self.assertFalse(s["verified"])
        [w] = grounding.warnings({"words": "the one in the coat", "query": "runner", "shots": [s]})
        self.assertIn("not called 'the one in the coat' at [0.375, 1.625] s", w)

    def test_one_look_at_an_object_passing_behind_something_cannot_veto_two_that_agree(self):

        s = self.ground(lambda i, x: 0.9 if x == 0.5 and i < 30 else 0.1)
        self.assertTrue(s["verified"])
        [w] = grounding.warnings({"words": "the one in the coat", "query": "runner", "shots": [s]})
        self.assertIn("not called 'the one in the coat' at [1.625] s", w)

    def test_words_for_several_take_every_box_called_one_of_them(self):
        y = judge(lambda i, x: 0.9)
        s = grounding.ground_shot(Boxes(), y, frames(), "person", "the runners", SHOT, png, True)
        self.assertEqual(([m["box"] for m in s["members"]], s["others"], s["chosen_by"]), ([LEFT, RIGHT], [], "group"))
        self.assertIn("one of the runners", y.asked[0])

    def test_words_for_several_are_picked_by_one_numbered_question(self):

        asked, y = [], judge(lambda i, x: 0.9)
        s = grounding.ground_shot(Boxes(boxes=(LEFT, MIDDLE, RIGHT)), y, frames(), "person", "the running couple",
                                  SHOT, png, True, lambda paths, q: asked.append(q) or "Boxes 1 and 3.",
                                  lambda frame, boxes: "sheet.png")
        self.assertEqual(([m["box"] for m in s["members"]], s["chosen_by"], s["verified"]), ([LEFT, RIGHT], "group", True))
        self.assertIn("Which boxes show the running couple?", asked[0])
        self.assertTrue(y.asked and all("green box a person?" in q for q in y.asked))
        self.assertEqual(grounding.choices("2, 2, 9, 1", 3), [1, 0])
        self.assertEqual([grounding.choices(a, 2) for a in ("Both of them.", "None at all", "0")], [[0, 1], [], []])
        prose = lambda paths, q: "The boxes show a man and a woman" if "(" in q else "1,2"
        s = grounding.ground_shot(Boxes(boxes=(LEFT, RIGHT)), judge(lambda i, x: 0.9), frames(), "person",
                                  "the arguing couple", SHOT, png, True, prose, lambda frame, boxes: "sheet.png",
                                  context="he throws both hands up and shouts")
        self.assertEqual(([m["box"] for m in s["members"]], s["chosen_by"]), ([LEFT, RIGHT], "group"))
        y = judge(lambda i, x: 0.9)
        grounding.ground_shot(Boxes(boxes=(LEFT, MIDDLE, RIGHT)), y, frames(), "bystanders", "the two bystanders",
                              SHOT, png, True, lambda paths, q: "Boxes 1 and 3.", lambda frame, boxes: "sheet.png")
        self.assertTrue(y.asked and all("green box a bystander?" in q for q in y.asked))

    def test_a_lone_box_it_does_not_call_the_object_sends_it_to_the_next_frame(self):
        """The middle frame's lone box is the other runner (the detector missed the one meant there), a quarter in
        shows none: three quarters in has it."""
        class PerFrame(Boxes):
            def boxes(self, image, query, threshold=0.35):
                i = int(np.asarray(image)[0, 0, 0])
                found = {24: [LEFT]}.get(i, [RIGHT] if i >= 36 else [])
                return found, [1.0] * len(found)
        s = self.ground(lambda i, x: 0.9 if x == 0.5 else 0.2, per=PerFrame())
        self.assertEqual((s["t"], s["members"][0]["point"]), (1.5, [0.55, 0.65, 1.5]))
        self.assertEqual([t["t"] for t in s["tried"]], [1.0, 1.5])

    def test_a_shot_it_is_not_in_is_said_so_with_what_each_frame_showed(self):
        s = self.ground(lambda i, x: 0.2)
        self.assertEqual((s["found"], [t["t"] for t in s["tried"]]), (False, [1.0, 0.5, 1.5]))
        [w] = grounding.warnings({"words": "it", "query": "runner", "shots": [s]})
        self.assertIn("'it' is not found in the shot [0.0, 2.0]", w)
        self.assertIn("boxes and Qwen3-VL's yes per frame", w)
        self.assertFalse(self.ground(lambda i, x: 0.9, per=Boxes(frames_with=()))["found"])

    def test_the_follow_ends_where_the_object_leaves_and_is_never_handed_on(self):

        class Leaving(Boxes):
            def boxes(self, image, query, threshold=0.35):
                i = int(np.asarray(image)[0, 0, 0])
                if i <= 30:
                    return [LEFT], [1.0]
                return ([], []) if i == 33 else ([[0.15, 0.4, 0.25, 0.9]], [1.0])  # gone a sample, then another
        track = grounding.follow(Leaving(), frames(), "runner", [0.15, 0.65, 1.0], SHOT)
        self.assertEqual(max(track), 30)
        class Grown(Boxes):
            def boxes(self, image, query, threshold=0.35):
                i = int(np.asarray(image)[0, 0, 0])
                return ([LEFT] if i <= 27 else [[0.08, 0.2, 0.25, 0.95]]), [1.0]   # the same place, far larger
        self.assertEqual(max(grounding.follow(Grown(), frames(), "runner", [0.15, 0.65, 1.0], SHOT)), 27)

    def test_a_follow_stays_in_its_shots_frames_and_says_their_seconds_as_the_shot_does(self):

        window = [1.583, 1.958]
        track = grounding.follow(Boxes(), frames(), "runner", [0.55, 0.65, 1.708], window)
        self.assertEqual((min(track), max(track)), (38, 44))
        followed, asked = grounding.confirm(Boxes(), lambda path: 0.9, frames(), "runner", [0.55, 0.65, 1.708],
                                            window, png)
        self.assertEqual(followed, [1.583, 1.833])
        self.assertTrue(all(window[0] <= c["t"] < window[1] for c in asked))

    def test_an_object_seen_only_once_is_found_but_not_verified(self):
        s = self.ground(lambda i, x: 0.9 if x == 0.5 else 0.2, per=Boxes(frames_with=[24]))
        self.assertTrue(s["found"] and not s["verified"])
        self.assertEqual(s["members"][0]["confirm"], [])


class Ground(unittest.TestCase):
    def test_qwen3_vls_word_for_the_thing_is_the_detectors_first_query(self):

        words = "the hooded runner in front of the parked car"
        yes = judge(lambda i, x: 0.9 if x == 0.5 else 0.2)
        found = grounding.ground(Boxes(only="person"), yes, frames(), words, [SHOT], png, name=lambda w: "Person.")
        self.assertEqual((found["query"], found["shots"][0]["found"]), ("person", True))
        self.assertEqual(grounding.detector_word("couple"), "person")
        self.assertIsNone(grounding.detector_word("It is most likely a person running in the rain"))
        rambling = grounding.ground(Boxes(only="hooded runner"), yes, frames(), words, [SHOT], png,
                                    name=lambda w: "It is most likely a person running in the rain")
        self.assertEqual(rambling["query"], "hooded runner")
        coat = grounding.ground(Boxes(), yes, frames(), "the yellow raincoat", [SHOT], png, name=lambda w: "raincoat")
        self.assertEqual(coat["query"], "yellow raincoat")
        car = grounding.ground(Boxes(), yes, frames(), "the silver sedan", [SHOT], png, name=lambda w: "car")
        self.assertEqual(car["query"], "car")                      # another word: Qwen3-VL's stays first

    def test_a_thing_someone_has_is_looked_for_before_qwen3_vls_word_for_its_owner(self):

        yes = judge(lambda i, x: 0.9 if x == 0.5 else 0.2)
        suit = grounding.ground(Boxes(), yes, frames(), "his black wingsuit", [SHOT], png, name=lambda w: "person")
        self.assertEqual(suit["query"], "black wingsuit")
        man = grounding.ground(Boxes(only="person"), yes, frames(), "his black wingsuit", [SHOT], png,
                               name=lambda w: "person")
        self.assertEqual((man["query"], man["shots"][0]["found"]), ("person", True))

    def test_a_thing_a_person_wears_is_looked_for_before_qwen3_vls_word_for_its_wearer(self):

        yes = judge(lambda i, x: 0.9 if x == 0.5 else 0.2)
        asked = []
        worn = lambda w: asked.append(w) or (0.9 if "jersey" in w or "coat" in w else 0.1)
        jersey = grounding.ground(Boxes(), yes, frames(), "orange jersey", [SHOT], png, name=lambda w: "person",
                                  worn=worn)
        coat = grounding.ground(Boxes(), yes, frames(), "white coat", [SHOT], png, name=lambda w: "doctor", worn=worn)
        runner = grounding.ground(Boxes(), yes, frames(), "hooded runner", [SHOT], png, name=lambda w: "person",
                                  worn=worn)
        silent = grounding.ground(Boxes(), yes, frames(), "orange jersey", [SHOT], png, name=lambda w: "person")
        car = grounding.ground(Boxes(), yes, frames(), "the silver sedan", [SHOT], png, name=lambda w: "car",
                               worn=worn)
        bus = grounding.ground(Boxes(), yes, frames(), "city bus", [SHOT], png, name=lambda w: "bus", worn=worn)
        self.assertEqual([jersey["query"], coat["query"], runner["query"], silent["query"], car["query"],
                          bus["query"]], ["orange jersey", "white coat", "person", "person", "car", "bus"])
        self.assertEqual(asked, ["orange jersey", "white coat", "hooded runner", "the silver sedan"])

    def test_qwen3_vls_word_is_still_tried_when_the_coloured_head_finds_nothing(self):

        yes = judge(lambda i, x: 0.9 if x == 0.5 else 0.2)
        coat = grounding.ground(Boxes(only="raincoat"), yes, frames(), "the yellow raincoat", [SHOT], png,
                                name=lambda w: "raincoat")
        self.assertEqual((coat["query"], coat["shots"][0]["found"]), ("raincoat", True))

    def test_the_takes_own_words_for_the_object_go_with_every_question(self):

        said, asked_of = judge(lambda i, x: 0.9 if x == 0.5 else 0.2), []
        found = grounding.ground(Boxes(), said, frames(), "the bystander on the right", [SHOT], png,
                                 describe=lambda w: asked_of.append(w) or '"curious bystanders in dark hooded raincoats".')
        self.assertEqual((found["context"], asked_of), ("curious bystanders in dark hooded raincoats",
                                                        ["the bystander"]))       # the place is not in the prompt
        self.assertIn("green box the bystander (curious bystanders in dark hooded raincoats)?", said.asked[0])
        self.assertIn("green box the bystander? Answer", said.asked[-1])          # a confirmation: the kind alone
        street = ('"three curious bystanders in dark raincoats run beside them, one of them stumbling and glancing back '
                  'over his')
        self.assertEqual([grounding.described(a) for a in ("none", "a coat", street, "It is not described anywhere in the "
                                                          "text of the video as far as one can tell from it",
                                                          "a silver four-door sedan parked at the right curb",
                                                          "a silver sedan at the right curb")],
                         [None, "a coat", "three curious bystanders in dark raincoats run beside them", None,
                          "a silver four-door sedan", "a silver sedan"])
        plain = grounding.ground(Boxes(), judge(lambda i, x: 0.9), frames(), "the elk", [SHOT], png,
                                 describe=lambda w: "none")
        self.assertIsNone(plain["context"])

    def test_the_whole_words_are_tried_when_their_head_finds_nothing(self):
        words = "the shiny thing beside the car"
        found = grounding.ground(Boxes(only=words), judge(lambda i, x: 0.9 if x == 0.5 else 0.2), frames(), words,
                                 [SHOT], png)
        self.assertEqual((found["query"], found["shots"][0]["found"]), (words, True))
        given = grounding.ground(Boxes(only="thing"), judge(lambda i, x: 0.9), frames(), words, [SHOT], png,
                                 query="thing")
        self.assertEqual(given["query"], "thing")

    def test_the_tool_returns_every_shots_points_and_whether_all_were_verified(self):
        canned = {"words": "w", "query": "q", "group": False, "shots": [
            {"shot": [0, 1], "found": True, "t": 0.5, "members": [{"point": [0.5, 0.5, 0.5], "confirm": [{"p_yes": 0.9}]}],
             "chosen_by": "yes", "others": [], "ambiguous": False, "verified": True, "tried": []},
            {"shot": [1, 2], "found": False, "tried": []}]}
        from freedirector import prompts
        from freedirector.runtime import servers
        from freedirector.codecs import viz
        with mock.patch.object(tools, "_existing_video", return_value="v.mp4"), \
                mock.patch.object(tools, "_device", return_value=("cuda:0", [0], False)), \
                mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(tools, "_perception", return_value=None), \
                mock.patch.object(viz, "read_video", return_value=frames()), \
                mock.patch.object(prompts, "judge"), \
                mock.patch.object(tools, "find_shots", return_value={"shots": [{"start": 0, "end": 1},
                                                                               {"start": 1, "end": 2}]}), \
                mock.patch.object(grounding, "ground", return_value=canned) as ground:
            res = call("ground", {"video": "take", "words": "w"})
        self.assertEqual(ground.call_args[0][3:5], ("w", [[0, 1], [1, 2]]))         # every shot of the take
        self.assertEqual((res["points"], res["verified"]), ([[0.5, 0.5, 0.5]], True))
        self.assertIn("'w' is not found in the shot [1, 2]", res["warnings"][0])
        dry = call("ground", {"video": "take", "words": "the hooded runner in front of the car"}, dry_run=True)
        self.assertEqual(dry["query"], "hooded runner")
        with self.assertRaises(ToolError):
            call("ground", {"video": "take", "words": "the"}, dry_run=True)

    def test_the_tool_gives_qwen3_vl_room_to_answer_a_numbered_question_with_several_numbers(self):

        from freedirector import prompts
        from freedirector.runtime import servers
        from freedirector.codecs import viz
        from freedirector.harness.verification import verify
        ask = mock.Mock(side_effect=lambda paths, q, **kw: {"text": "1, 3" if "numbered" in q else "person"})
        with mock.patch.object(tools, "_existing_video", return_value="v.mp4"), \
                mock.patch.object(tools, "_device", return_value=("cuda:0", [0], False)), \
                mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(tools, "_perception", return_value=Boxes(boxes=(LEFT, MIDDLE, RIGHT))), \
                mock.patch.object(viz, "read_video", return_value=frames()), \
                mock.patch.object(verify, "drawn", side_effect=lambda frame, box, path: path), \
                mock.patch.object(grounding, "numbered", return_value="sheet.png"), \
                mock.patch.object(tools.client, "prompt_of", return_value="A couple runs past a runner in a coat."), \
                mock.patch.object(prompts, "judge", return_value={"p_yes": 0.9}), \
                mock.patch.object(prompts, "ask", ask):
            couple = call("ground", {"video": "take", "words": "the running couple", "shots": [SHOT]})
            runner = call("ground", {"video": "take", "words": "the runner in the coat", "shots": [SHOT]})
        self.assertEqual(([m["box"] for m in couple["shots"][0]["members"]], runner["shots"][0]["chosen_by"]),
                         ([LEFT, RIGHT], "choice"))
        self.assertEqual([(c.args[1], c.kwargs) for c in ask.call_args_list if "numbered" in c.args[1]],
                         [(grounding.GROUP.format(n=3, words="the running couple"), {"max_new_tokens": 12}),
                          (grounding.CHOICE.format(n=3, words="the runner in the coat"), {"max_new_tokens": 12})])


class ByTheAgent(unittest.TestCase):


    def test_each_shots_boxes_at_three_times_are_offered_on_numbered_sheets_and_qwen3_vl_is_asked_nothing(self):

        class Detector:
            def boxes(self, image, query, threshold=0.35):
                found = {12: [MIDDLE], 6: [RIGHT, LEFT]}.get(int(np.asarray(image)[0, 0, 0]), [])
                return found, [1.0] * len(found)
        drawn = []

        def sheet(frame, boxes, first):
            drawn.append((int(frame[0, 0, 0]), boxes, first))
            return f"sheet{len(drawn)}.png"
        found = grounding.offered(Detector(), frames(), "the runner", [[0.0, 1.0], [1.0, 2.0]], sheet)
        first, second = found["shots"]
        self.assertEqual((found["query"], found["group"], first["found"], second["found"]),
                         ("runner", False, True, False))
        self.assertEqual(([c["box"] for c in first["candidates"]], [c["point"] for c in first["candidates"][:2]]),
                         ([MIDDLE, LEFT, RIGHT], [[0.425, 0.6, 0.5], [0.15, 0.65, 0.25]]))  # each sheet from the left
        self.assertEqual((first["sheets"], drawn, first["tried"], first["t"], first["members"], first["verified"]),
                         (["sheet1.png", "sheet2.png"], [(12, [MIDDLE], 1), (6, [LEFT, RIGHT], 2)],
                          [{"t": 0.5, "boxes": 1}, {"t": 0.25, "boxes": 2}, {"t": 0.75, "boxes": 0}], 0.5, [], False))
        self.assertIn("'the runner' is not found in the shot [1.0, 2.0]", grounding.warnings(found)[0])
        self.assertNotIn("Qwen3-VL", grounding.warnings(found)[0])

    def test_short_shots_never_sample_or_follow_the_next_frame(self):
        clip = frames()
        window = [1/24, 2/24]
        boxes = Boxes(frames_with=[2])
        self.assertFalse(grounding.candidates(boxes, clip, "runner", window, mock.Mock())["found"])
        self.assertFalse(grounding.ground_shot(boxes, mock.Mock(), clip, "runner", "runner", window, png, False)["found"])
        self.assertFalse(grounding.follow(boxes, clip, "runner", [.15, .65, 2/24], window))
        with mock.patch.object(tools, "_existing_video", return_value="v.mp4"):
            args = dict(video="take", words="runner", shots=[window], judge="agent", pick=[[.15, .65, .042]])
            self.assertTrue(call("ground", args, dry_run=True)["dry_run"])
            with self.assertRaisesRegex(ToolError, "not all in one"):
                call("ground", dict(args, pick=[[.15, .65, .083]]), dry_run=True)

    def test_a_picked_box_is_followed_and_drawn_for_the_agent_to_check_itself(self):
        s = grounding.picked(Boxes(), frames(), "runner", [[0.56, 0.66, 1.0]], SHOT, png)
        m = s["members"][0]
        self.assertEqual((s["found"], s["chosen_by"], s["verified"], m["box"], m["point"], m["image"]),
                         (True, "agent", False, RIGHT, [0.55, 0.65, 1.0], "f24_x0.5.png"))
        self.assertEqual(m["confirm"], [{"t": 0.375, "box": RIGHT, "image": "f9_x0.5.png"},
                                        {"t": 1.625, "box": RIGHT, "image": "f39_x0.5.png"}])  # where Qwen3-VL is asked
        self.assertEqual(grounding.warnings({"words": "the runner", "query": "runner", "shots": [s]}), [])
        with self.assertRaisesRegex(ValueError, "no 'runner' box at 1.0 s"):
            grounding.picked(Boxes(frames_with=[]), frames(), "runner", [[0.56, 0.66, 1.0]], SHOT, png)

    def test_the_tool_offers_the_sheets_then_follows_the_pick_and_needs_no_qwen3_vl(self):
        from freedirector import prompts
        from freedirector.runtime import servers
        from freedirector.codecs import viz
        from freedirector.harness.verification import verify
        qwen = mock.Mock(side_effect=AssertionError("Qwen3-VL asked"))
        with mock.patch.object(tools, "_existing_video", return_value="v.mp4"), \
                mock.patch.object(tools, "_device", return_value=("cuda:0", [0], False)), \
                mock.patch.object(servers, "encoders", return_value=[]), \
                mock.patch.object(tools, "_perception", return_value=Boxes(boxes=(RIGHT, LEFT))), \
                mock.patch.object(viz, "read_video", return_value=frames()), \
                mock.patch.object(verify, "drawn", side_effect=lambda frame, box, path: path), \
                mock.patch.object(grounding, "numbered", side_effect=lambda frame, boxes, path, first: path), \
                mock.patch.object(prompts, "judge", qwen), mock.patch.object(prompts, "ask", qwen):
            offer = call("ground", {"video": "take", "words": "the runner", "shots": [SHOT], "judge": "agent"})
            at_cut = call("ground", dict(video="take", words="runner", judge="agent", shots=[[0, 1], [1, 2]],
                                         pick=[[.55, .65, 1.0]]))
            self.assertEqual(at_cut["shots"][0]["shot"], [1, 2])
            first = offer["shots"][0]
            pick = call("ground", {"video": "take", "words": "the runner", "query": offer["query"], "shots": [SHOT],
                                   "judge": "agent", "pick": [first["candidates"][1]["point"]]})
            with self.assertRaisesRegex(ToolError, 'give judge "agent" with it'):
                call("ground", {"video": "take", "words": "the runner", "pick": [[0.55, 0.65, 1.0]]})
            with self.assertRaisesRegex(ToolError, "not all in one of the shots"):
                call("ground", {"video": "take", "words": "the runner", "shots": [[0.0, 1.0], [1.0, 2.0]],
                                "judge": "agent", "pick": [[0.15, 0.65, 0.5], [0.55, 0.65, 1.5]]})
        self.assertEqual(([c["box"] for c in first["candidates"]], len(set(first["sheets"])), offer["points"],
                          offer["verified"]), ([LEFT, RIGHT] * 3, 3, [], False))       # the same boxes, three sheets
        member = pick["shots"][0]["members"][0]
        self.assertEqual((member["box"], [c["t"] for c in member["confirm"]], pick["points"], pick["verified"]),
                         (RIGHT, [0.375, 1.625], [[0.55, 0.65, 1.0]], False))
        shown = [member["image"], *(c["image"] for c in member["confirm"])]
        self.assertEqual(len(set(shown)), 3)                                       # three frames, three files
        qwen.assert_not_called()

    def test_quantified_group_of_objects_preserves_specified_subject_and_honors_overrides(self):
        """'<collective> of <object>' phrases must not map to ('person', True); standalone human groups,
        possessives, relations, singulars, explicit query and group=False all keep working."""
        cases = {
            "a pair of brown boots": ("brown boots", True),
            "a pair of yellow gloves": ("yellow gloves", True),
            "a group of bicycles": ("bicycles", True),
            "a family of swans": ("swans", True),
            "trio of bells": ("bells", True),
            "a team of horses": ("horses", True),
            "group of sheep near the barn": ("sheep", True),
            "pair of scissors": ("scissors", True),
            "his pair of brown boots": ("brown boots", True),
            "a pair of the dancer's red shoes": ("red shoes", True),
            "a crowd of people in raincoats": ("person", True),
            "the running couple": ("person", True),
            "the group in blue": ("person", True),
            "the left boot of the pair": ("left boot", False),
            "a bowl of bananas on the table": ("bowl", False),
            "a group of": ("person", True),
        }
        for words, want in cases.items():
            with self.subTest(words=words):
                self.assertEqual(grounding.query_of(words), want)
        self.assertTrue(grounding.owned("his pair of brown boots"))
        self.assertTrue(grounding.owned("a pair of the dancer's red shoes"))
        self.assertFalse(grounding.owned("a pair of brown boots"))
        self.assertTrue(grounding.recoloured("a pair of brown boots", "bright red boots"))

        # Live dispatch order: coloured quantified noun prefers head before singular NAME, and non-person collective
        # prefers head before NAME='person' (or 'pair'/'group'), while keeping full words for confirmation.
        yes = judge(lambda i, x: 0.9 if x == 0.5 else 0.2)
        asked_worn = []
        worn = lambda w: asked_worn.append(w) or 0.9
        boots = grounding.ground(Boxes(), yes, frames(), "a pair of brown boots", [SHOT], png,
                                 name=lambda w: "boot", worn=worn)
        self.assertEqual((boots["query"], boots["group"], boots["words"]),
                         ("brown boots", True, "a pair of brown boots"))
        self.assertEqual(asked_worn, [])  # singular('boots') == 'boot': same noun, no worn() needed

        bikes = grounding.ground(Boxes(), yes, frames(), "a group of bicycles near the fence", [SHOT], png,
                                 name=lambda w: "group")
        self.assertEqual((bikes["query"], bikes["group"]), ("bicycles", True))

        worn_boots = grounding.ground(Boxes(), yes, frames(), "a pair of brown boots", [SHOT], png,
                                      name=lambda w: "person", worn=worn)
        self.assertEqual((worn_boots["query"], worn_boots["group"]), ("brown boots", True))

        # Explicit query and group=False overrides stay respected.
        over = grounding.ground(Boxes(), yes, frames(), "a pair of brown boots", [SHOT], png,
                                query="boot", group=False, name=lambda w: "person")
        self.assertEqual((over["query"], over["group"]), ("boot", False))

        # Standalone human group still queries 'person' with group=True.
        couple = grounding.ground(Boxes(), yes, frames(), "the running couple", [SHOT], png, name=lambda w: "couple")
        self.assertEqual((couple["query"], couple["group"]), ("person", True))

        # Group confirmation uses singular of the actual subject query, not 'person'.
        asked_q = []
        def rec_judge(paths, q):
            asked_q.append(q)
            return 0.9
        g = grounding.ground(Boxes(), rec_judge, frames(), "a pair of brown boots", [SHOT], png,
                             ask=lambda paths, q: "1, 2", sheet=lambda frame, boxes: "sheet.png")
        self.assertEqual(g["query"], "brown boots")
        self.assertTrue(any("a brown boot" in q for q in asked_q))
        self.assertFalse(any("a person" in q for q in asked_q))


if __name__ == "__main__":
    unittest.main()
