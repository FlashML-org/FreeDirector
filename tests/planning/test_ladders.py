# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""What to change when a take shows a defect (freedirector/harness/rendering/ladders.py): the one table of an edit in words, read by a call's own
takes, an agent and the cards; and the chains' own ladders: each failure a run's check shows picks its ladder's step (a look's
walk too), a step is never repeated nor an option picked, and the cards say each in its order. No model.

    python -m unittest tests.planning.test_ladders
"""
import re
import unittest
from unittest import mock

from freedirector.edit.operations import primitives
from freedirector.harness import guide
from freedirector.harness.rendering import ladders
from freedirector.harness.targeting import subject

CARDS = {"restyle_by_draft": "restyle_by_draft",
         "remove_by_repair": "remove_by_repair", "flowedit": "look", "effect": "effect"}
LOST = {"met": False, "look_met": True, "motion": {"met": False, "kept": 0.5}}
WEAK = {"met": False, "look_met": False, "motion": {"met": True, "kept": 0.95}}
BACK = {"met": False, "gone": False, "seen_share": 1.0, "behind_seen": 0.926}
SHADE = {"met": False, "gone": True, "shadow": {"masks": "s.npz", "cast_left": 0.75}}


def failing(card):
    """A card's If it fails field in one line, its code marks dropped."""
    field = re.search(r"^- \*\*If it fails\*\*(.*?)(?=^- \*\*|\Z)", guide.cards()[card], re.S | re.M).group(1)
    return " ".join(field.replace("`", "").split())


class Steps(unittest.TestCase):
    def test_each_failure_a_check_shows_picks_its_ladders_step(self):
        """The draft's: a later start, an earlier one. The removal's: drawn back where other frames show its place, the clip's
        layers; a shadow left, its masks cast (the layers first when both). FlowEdit's: the look not taken, an earlier entry,
        from entry 1 a higher strength; the look held without the motion, a later entry."""
        for ladder, check, knobs, want in (
                ("restyle_by_draft", LOST, {"start": 4}, ("start", 5)),
                ("restyle_by_draft", WEAK, {"start": 4}, ("start", 3)),
                ("remove_by_repair", BACK, {"start": 1}, ("route", "layers")),
                ("remove_by_repair", SHADE, {"start": 1}, ("cast", "s.npz")),
                ("remove_by_repair", {**BACK, "shadow": SHADE["shadow"]}, {"start": 1}, ("route", "layers")),
                ("flowedit", WEAK, {"strength": 0.625, "entry": 2}, ("entry", 1)),
                ("flowedit", WEAK, {"strength": 0.625, "entry": 1}, ("strength", 1.0)),
                ("flowedit", LOST, {"strength": 0.625, "entry": 1}, ("entry", 2))):
            with self.subTest(ladder=ladder, want=want):
                r, value = ladders.step(ladder, check, knobs)
                self.assertEqual((r.knob, value), want)
                self.assertTrue(r.reading)

    def test_a_ladder_ends_where_its_steps_do_and_never_picks_an_option(self):
        """A draft's start outside 3 to 5, a cast already given, a FlowEdit entry outside 1 to 3 or a strength past 1 (its
        replacement the walk's, not a check's): none. A hole other frames show under the bar (or not measured) and a shadow at
        the bar select nothing."""
        for ladder, check, knobs in (
                ("restyle_by_draft", LOST, {"start": 5}),
                ("restyle_by_draft", WEAK, {"start": 3}),
                ("remove_by_repair", SHADE, {"start": 1, "cast": "shadow"}),
                ("remove_by_repair", {**BACK, "behind_seen": 0.89}, {"start": 1}),
                ("remove_by_repair", {**BACK, "behind_seen": "not measured: no OpenCV"}, {"start": 1}),
                ("remove_by_repair", {"met": True, "gone": True, "shadow": {"masks": "s.npz", "cast_left": 0.5}},
                 {"start": 1}),
                ("flowedit", WEAK, {"strength": 1.0, "entry": 1}),
                ("flowedit", LOST, {"strength": 1.0, "entry": 3})):
            with self.subTest(ladder=ladder, check=check, knobs=knobs):
                self.assertIsNone(ladders.step(ladder, check, knobs))
        self.assertIn("rgb", [r.knob for r in ladders.options("restyle_by_draft")])

    def test_a_looks_walk_takes_its_steps_from_the_table(self):
        """FlowEdit's walk over a look's tries (primitives.look_walk) is the table's: while no look took, its steps
        for a look not taken from the last try, past strength 1 its replacement; once one held without its motion,
        its step for that from the weakest strength that took; the table reordered, the walk follows it."""
        def walk(*tried):
            nxt = primitives.look_walk(list(tried))
            return nxt and (nxt[0], nxt[1], nxt[2].knob)
        weak, lost = (False, True), (True, False)
        self.assertEqual([walk((0.625, 2, *weak)), walk((0.625, 1, *weak)), walk((1.0, 1, *weak)),
                          walk((0.5, 1, *weak), (1.0, 1, *lost)), walk((1.0, 3, *lost))],
                         [(0.625, 1, "entry"), (1.0, 1, "strength"), (primitives.REPLACED, 1, "route"),
                          (1.0, 2, "entry"), None])
        entry, strength, *rest = ladders.LADDERS["flowedit"]
        with mock.patch.dict(ladders.LADDERS, {"flowedit": (strength, entry, *rest)}):
            self.assertEqual(walk((0.625, 2, *weak)), (1.0, 2, "strength"))

    def test_the_removal_bars_are_where_its_failures_start(self):
        seen = lambda share: ladders.FAILURES[ladders.DRAWN_BACK]({"gone": False, "behind_seen": share})
        left = lambda share: ladders.FAILURES[ladders.SHADOW_LEFT]({"shadow": {"cast_left": share}})
        self.assertEqual((seen(ladders.PLATES_SEEN), seen(0.899), left(ladders.CAST_LEFT), left(0.51)),
                         (True, False, False, True))


def seen(**p):
    """A look that found a fault: its answers over those of a good take."""
    return {"met": False, "score": -1.0, "p": {"is_there": 0.9, "old_left": 0.1, **p}}


class Fixes(unittest.TestCase):
    def test_the_rows_are_settings_the_operator_takes_and_name_no_example_value(self):
        from freedirector.video_agent.workflow import subject as operator
        for f in ladders.FIXES:
            for change in f.of:
                with self.subTest(change=change, seen=f.seen):
                    self.assertEqual(operator._settings(change, f.how, {}), f.how)
                    self.assertTrue(f.seen and f.does and "," not in "".join(f.on))
                    self.assertNotIn("rgb", f.how)         # agents tend to copy literal rgb values shown in hints
            self.assertLessEqual(set(f.sign), set(ladders.SIGNS))

    def test_a_take_is_shown_the_rows_of_its_own_way_what_the_look_says_first(self):
        rows = ladders.fixes("replace", {"route": "box"}, seen(added=.8))
        self.assertEqual((rows[0][0].how, rows[0][1]), ({"route": "cells"}, True))
        self.assertTrue(all(not f.on or "box" in f.on for f, _ in rows))
        self.assertFalse(any(said for _, said in ladders.fixes("replace", {}, {"met": True, "p": {"added": .8}})))
        # what a take was made with already is no fix of it
        self.assertNotIn({"select": "all"}, [f.how for f, _ in ladders.fixes("recolor", {"route": "draft", "select": "all"})])

    def test_a_calls_own_takes_go_by_the_rows_never_one_way_twice(self):
        def walk(change, look, how=None, stay=False):
            how, tried, out = how or {}, [how or {}], []
            while (fix := ladders.recover(change, how, look, tried, stay)) and len(out) < 9:
                how = fix[1]
                tried.append(how)
                out.append({k: v for k, v in how.items() if k != "route" or not stay} if stay else how)
            return out
        self.assertEqual(walk("replace", seen(is_there=.1)), [{"route": "box"}, {"route": "over"}])
        self.assertEqual(walk("restyle", seen(old_left=.9)), [{"route": "cells"}, {"route": "box"}])
        self.assertEqual(walk("recolor", seen(old_left=.9), {"route": "draft", "select": "dominant"}),
                         [{"route": "draft", "select": "all"}, {"route": "over"}])
        self.assertEqual(walk("replace", seen(is_there=.1), {"route": "cells"}, stay=True), [{"seed": 2}])
        # a removal follows only what the look says: a blur is drawn, a thing drawn there is left to the eye
        self.assertEqual(walk("remove", {"met": False, "blurred": True, "p": {}}), [{"draw": True, "seed": 2}])
        self.assertEqual(walk("remove", {"met": False, "p": {"new_thing": .9}}), [])

    def test_the_better_take_has_fewer_faults_then_a_clearly_higher_score(self):
        fault, worse = seen(is_there=.1), seen(is_there=.1, old_left=.9)
        held = {"met": True, "score": .1, "p": {}}
        unchecked = {"met": None, "score": 2.0, "p": {}}
        self.assertIs(ladders.better(fault, held), held)
        self.assertIs(ladders.better(unchecked, held), held)
        self.assertIs(ladders.better(held, unchecked), held)
        self.assertIs(ladders.better(fault, unchecked), unchecked)
        self.assertIs(ladders.better(worse, fault), fault)
        self.assertIs(ladders.better(fault, {**worse, "score": 2.0}), fault)
        self.assertIs(ladders.better(fault, close := {**fault, "score": -.9}), fault)
        self.assertIs(ladders.better(fault, clear := {**fault, "score": -.8}), clear)
        self.assertIsNot(close, clear)
        self.assertIn("damage", ladders.problems(seen(damage=.999)))


class Cards(unittest.TestCase):
    def test_the_imported_and_removal_cards_say_every_row(self):
        said = {name: guide.cards()[name] for name in ("imported", "remove_by_layers")}
        for f in ladders.FIXES:
            self.assertIn(f.seen, said["remove_by_layers" if "remove" in f.of else "imported"])
        self.assertFalse([k for k, card in guide.cards().items() if "{fixes" in card])

    def test_each_card_says_its_ladders_steps_in_order_then_its_options(self):
        for ladder, card in CARDS.items():
            with self.subTest(ladder=ladder):
                said, _, options = failing(card).partition("Options")
                at = -1
                for r in ladders.steps(ladder):
                    found = said.find(r.said.replace("`", ""), at + 1)
                    self.assertGreater(found, at, f"{card}: {r.said!r} not after the step before it")
                    at = found
                for r in ladders.options(ladder):
                    self.assertIn(r.said.replace("`", ""), options)
                    self.assertNotIn(r.said.replace("`", ""), said)

    def test_the_removal_card_gives_its_bars(self):
        text = failing("remove_by_repair")
        for bar in (ladders.PLATES_SEEN, ladders.CAST_LEFT):
            self.assertIn(f"{bar:.0%}", text)

    def test_the_imported_card_gives_each_first_try_in_order(self):
        """The imported guide lists the same initial tools, in the same order, as FIRST."""
        field = re.search(r"^- \*\*First tries\*\*(.*?)(?=^- \*\*|\Z)", guide.cards()["imported"], re.S | re.M)
        text, at = " ".join(field.group(1).replace("`", "").split()), -1
        self.assertEqual([call for _, call, _ in ladders.FIRST],
                         ["`restyle_by_draft`", "`restyle_by_repair`", "`restyle_by_repair`", "`flowedit`", "`remove_by_layers`"])
        self.assertIn("finish=" + subject.draft("cloth", "teal").options["finish"], text)
        self.assertEqual([subject.draft(*words).route for words in (("coat", "teal"), ("coat", "denim", "restyle"),
                                                                     ("dog", "wolf"))], ["draft", "over", "cells"])
        for what, call, why in ladders.FIRST:
            found = text.find(f"{what}, {call.replace('`', '')}", at + 1)
            self.assertGreater(found, at, f"{what!r} not said with its call after the first try before it")
            self.assertTrue(why)
            at = found


if __name__ == "__main__":
    unittest.main()
