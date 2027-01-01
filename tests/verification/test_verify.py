# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector.harness.verification.verify and the harness's use of it: the instance an entry's words pick, each kind's check on a
finished run, the old object's words a new prompt keeps; and the refusals of a removal entering late and of a repair
spread over several stretches of time (no model needed: the detector and Qwen3-VL are stood in for).

    python -m unittest tests.verification.test_verify
"""
import json
import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from freedirector.vision import pose, seams
from freedirector.harness import ToolError, call, client
from freedirector.harness.verification import finished
from freedirector.harness.rendering import kinds
from freedirector.harness import tools
from freedirector.harness.verification import verify

PROMPT = ("integrated_multimodal_description: [Shot 1] A model village in a studio. The display includes one giant green "
          "reptilian monster with rough scaly hide, amber eyes and rows of jagged teeth. At 00:00.000, the light "
          "dims. [Shot 2] At 00:05.000, the monster walks in place, its scaly tail swinging. [Shot 3] At "
          "00:10.000, the monster lowers its huge head; hot breath fogs the rain, a stage light glows. "
          "overall_soundscape: long hot breath and a bell.")


class FakePerception:
    """Boxes per frame index, read off the frame's first pixel (each fake frame holds its index there)."""

    def __init__(self, by_frame):
        self.by_frame = by_frame

    def boxes(self, image, query, threshold=0.35):
        found = self.by_frame.get(int(np.asarray(image)[0, 0, 0]), [])
        return [b for b in found], [1.0 - 0.1 * k for k in range(len(found))]


def frames(n):
    out = np.zeros((n, 8, 8, 3), np.uint8)
    out[:, 0, 0, 0] = np.arange(n)
    return out


class OldWords(unittest.TestCase):
    def test_the_old_look_kept_in_the_take_wide_text_and_the_edits_shots(self):
        new = PROMPT.replace("At 00:10.000, the monster lowers its huge head", "At 00:10.000, the toy dinosaur lowers "
                             "its plastic head")
        kept = verify.kept_words(PROMPT, new, "giant green reptilian monster", [10.0, 14.0])
        self.assertIn("amber eyes and rows of jagged teeth", kept)          # take-wide
        self.assertIn("hot breath fogs the rain", kept)                    # in the edit's shot
        self.assertNotIn("its scaly tail swinging", kept)                  # shot 2: before the edit, as it was
        self.assertFalse(any("long hot breath" in k for k in kept))        # the soundscape is sound
        self.assertEqual(verify.kept_words(PROMPT, PROMPT, "monster", [10.0, 14.0]), [])

    def test_a_clause_before_the_object_is_named_is_not_its_look(self):

        take = ("A quiet alley at night. At 00:03.000, the camera tilts up to the rooftop: the gargoyle turns its head "
                "and spreads its cracked stone wings, its red eyes glowing in the dark.")
        new = take.replace("the gargoyle turns its head and spreads its cracked stone wings, its red eyes glowing in the "
                           "dark", "the plush teddy bear turns its head and spreads its soft arms")
        self.assertEqual(verify.kept_words(take, new, "huge grey stone gargoyle", [3.0, 9.0]), [])
        kept = verify.kept_words(take, new.replace("soft arms", "soft arms, its red eyes glowing in the dark"),
                                 "huge grey stone gargoyle", [3.0, 9.0])
        self.assertEqual(kept, ["its red eyes glowing in the dark"])

    def test_a_clause_that_begins_another_item_with_and_is_not_the_objects(self):

        take = ("A young woman wears a knee-length bright red wool coat, black tights, and carries one folded bright "
                "yellow raincoat. Three bystanders in dark hooded raincoats appear, and one large white jet airliner "
                "crosses the sky once.")
        new = take.replace("bright red wool coat", "bright blue wool coat").replace("Three bystanders", "Two bystanders")
        self.assertEqual(verify.kept_words(take, new, "red coat", [0.0, 5.0]), [])
        self.assertEqual(verify.kept_words(take, new, "person in dark hooded raincoat", [0.0, 5.0]), [])
        named_again = new.replace("and one large white", "and one hooded bystander waves at the large white")
        self.assertEqual(verify.kept_words(take.replace("and one large white", "and one hooded bystander waves at "
                                                        "the large white"), named_again,
                                           "person in dark hooded raincoat", [0.0, 5.0]),
                         ["and one hooded bystander waves at the large white jet airliner crosses the sky once"])

    def test_a_query_of_three_words_needs_two_of_them_in_a_sentence(self):
        """A removed hooded runner is not the woman who holds a raincoat: her sentence names one of its words."""
        take = ("A woman in a red coat holds a yellow raincoat over her arm. Two bystanders in dark hooded raincoats run "
                "with them, one glancing back. At 00:05.000, the couple sprints.")
        new = take.replace("the couple sprints", "the couple sprints alone")
        kept = verify.kept_words(take, new, "person in dark hooded raincoat", [5.0, 6.0])
        self.assertIn("Two bystanders in dark hooded raincoats run with them", kept)
        self.assertFalse(any("yellow raincoat" in k for k in kept))

    def test_wait_returns_the_kinds_checks_of_a_branch_by_kind(self):
        """A job queued with wait=false gets the same checks from the wait tool, from the entries its job keeps."""
        rec = {"job": {"id": "p1", "source": "take", "kinds": {"toy": {"kind": "replace", "entry": {"kind": "replace"}}}}}
        with mock.patch.object(client, "status", return_value="done"), \
                mock.patch.object(client, "queued", return_value=[]), \
                mock.patch.object(client, "wait", return_value=rec), \
                mock.patch.object(client, "record", return_value=rec), \
                mock.patch.object(client, "summary", return_value={"job": "p1"}), \
                mock.patch.object(tools, "_kind_checks", return_value={"toy": {"met": False}}) as checks:
            res = call("wait", {"job": "p1"})
            self.assertEqual(res["checks"], {"toy": {"met": False}})
            self.assertEqual(checks.call_args[0][1:], ("take", {"toy": {"entry": {"kind": "replace"}}}))
            rec["job"].pop("kinds")
            self.assertNotIn("checks", call("wait", {"job": "p1"}))

    def test_the_kinds_checks_say_why_at_once_without_a_judge(self):
        """With no encoder server up (Modal's branch runner starts only a worker), the checks' judge waited 30 minutes
        for an answer while the harness held its detector and segmenter on the worker's first GPU."""
        from freedirector import prompts
        from freedirector.runtime import servers
        asked = mock.Mock(side_effect=AssertionError("a judgement was asked for"))
        with mock.patch.object(servers, "encoders", return_value=[]), mock.patch.object(prompts, "judge", asked), \
                mock.patch.object(verify, "checks", side_effect=lambda per, judge, *a, **kw: judge(["f.png"], "a toy?")), \
                mock.patch.object(tools, "_perception", return_value=None), \
                mock.patch.object(client, "video", return_value="v.mp4"), mock.patch("freedirector.codecs.viz.read_video"):
            out = tools._kind_checks({"id": "j"}, "take", {})
        self.assertIn("no encoder server", out["not_checked"])
        asked.assert_not_called()

    def test_the_harness_warns_of_them_for_a_look_change_and_a_removal_only(self):
        new = PROMPT.replace("its huge head", "its plastic head")
        with mock.patch.object(client, "prompt_of", return_value=PROMPT):
            toy = {"kind": "replace", "query": "monster", "time": [10.0, 14.0], "phrase": "toy dinosaur"}
            [w] = tools._old_words("take", new, toy)
            self.assertIn("the old 'monster'", w)
            self.assertIn("hot breath fogs the rain", w)
            self.assertIn("say them of the new look (toy dinosaur)", w)
            self.assertEqual(tools._old_words("take", new, dict(toy, kind="effect")), [])
            self.assertEqual(tools._old_words("take", None, toy), [])


class FinalCheck(unittest.TestCase):


    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.final = os.path.join(self.tmp, "finished.mp4")
        self.records = {"take": {"canvas": [64, 128, 141]}}

    def final_check(self, calls, final, kinds=None, checked=None, spec=None):
        """check_final of `final` in a program of `calls` ((tool, arguments, result)), each run made a job of the take
        (with `kinds`, and `spec`'s fields); `checked` what the checks return. Returns its result and the edits the
        checks were given."""
        program = os.path.join(self.tmp, "program.json")
        with open(program, "w") as fh:
            json.dump({"program": [{"tool": t, "arguments": a, "result": r} for t, a, r in calls]}, fh)
        given = []

        def checks_of(run, take, made, moved=None):
            given.append((run, take, made))
            return checked or {n: {"met": True, "look_met": True, "motion": {"met": None}} for n in made}
        record = lambda job: self.records.get(job, {"job": {"id": job, "source": "take", **({"kinds": kinds}
                                                                                             if kinds else {}),
                                                            **(spec or {})}})
        with mock.patch.object(client, "record", record), mock.patch.object(tools, "_checks_of", checks_of), \
                mock.patch.object(tools, "_existing_video", lambda video, dry_run: video):
            return call("check_final", {"final": final, "program": program}), given

    def test_a_redraw_under_finish_edit_is_checked_against_its_pull_on_its_subject(self):
        redraw = {"source": "take", "edits": [{"prompt": "p", "mask": {"detector": {"query": "person"}},
                                               "region_bias": [{"phrase": "a watercolor painting", "weight": 1.0}]}]}
        calls = [("branch", redraw, {"job": "b1", "status": "done"}),
                 ("finish_edit", {"edited": "b1", "original": "take"}, {"out": self.final}),
                 ("check_seams", {"edited": self.final}, {"edited": self.final, "seam_cells": 0})]    # a read of it
        failed = {"final": {"met": False, "look_met": False, "motion": {"met": True}}}
        res, [(run, take, made)] = self.final_check(calls, self.final, checked=failed)
        self.assertEqual((res["request"], res["job"], res["met"], run, take), ("branch", "b1", False, self.final, "take"))
        entry = {"name": "final", "kind": "replace", "query": "person", "phrase": "a watercolor painting",
                 "time": [0.0, 5.875]}
        replaced = kinds.expand({**entry, "rgb": [0.5, 0.5, 0.5]})[1]["object"]
        self.assertEqual(made, {"final": {"entry": entry, "object": replaced}})

    def test_a_job_as_written_with_no_subject_is_a_look_of_the_whole_frame(self):
        job = {"spec": {"kind": "repair", "source": "take", "region_bias": [{"phrase": "watercolor", "weight": 1}]}}
        res, [(_, _, made)] = self.final_check([("job", job, {"job": "r1", "status": "done"})], "r1")
        self.assertEqual(made, {"final": {"entry": {"name": "final", "kind": "look", "query": finished.FRAME,
                                                    "phrase": "watercolor", "time": [0.0, 5.875]}}})
        self.assertEqual((res["met"], res["checks"]["final"]["motion"]),
                         (True, {"check": "motion", "met": None, "why": "its request names no subject"}))

    def test_a_chains_pass_is_checked_on_its_words_and_an_edit_by_kind_by_its_kinds(self):
        ninja = {"source": "take", "query": "man", "phrase": "legendary ninja", "expect": "a ninja in a black hood"}
        steps = {"jobs": ["rn_p1", "rn_p2"], "steps": [{"job": "rn_p1", "status": "done"},
                                                        {"job": "rn_p2", "status": "done"}]}
        _, [(_, _, made)] = self.final_check([("restyle_by_repair", ninja, steps)], "rn_p2")
        self.assertEqual((made["final"]["entry"]["query"], made["final"]["entry"]["phrase"]),
                         ("man", "a ninja in a black hood"))
        toy = {"kind": "replace", "query": "monster", "phrase": "toy dinosaur", "time": [10.0, 14.0]}
        kinds = {"toy": {"kind": "replace", "entry": toy, "object": {"query": "monster"}}}
        _, [(_, _, made)] = self.final_check([("branch", {"source": "take"}, {"job": "k1", "status": "done"})], "k1",
                                             kinds=kinds)
        self.assertEqual(made, {"toy": {"entry": toy, "object": {"query": "monster"}}})

    def test_a_final_waited_for_apart_is_checked_as_the_call_that_queued_it(self):
        """wait and status report on a job another call made: a final queued without waiting is checked as its own
        call's request, not as the wait's, which names no words."""
        ninja = {"source": "take", "mask": {"detector": {"query": "man"}}, "wait": False,
                 "region_bias": [{"phrase": "a ninja in a black hood", "weight": 1.0}]}
        calls = [("repair", ninja, {"job": "r1", "status": "queued"}),
                 ("wait", {"job": "r1"}, {"status": "done", "job": "r1", "kind": "repair"}),
                 ("status", {"jobs": ["r1"]}, {"jobs": {"r1": {"status": "done", "job": "r1"}}, "servers": []})]
        res, [(_, _, made)] = self.final_check(calls, "r1")
        self.assertEqual((res["request"], res["job"], made["final"]["entry"]["query"],
                          made["final"]["entry"]["phrase"]), ("repair", "r1", "man", "a ninja in a black hood"))

    def test_a_clip_no_call_made_is_checked_against_the_last_request_and_says_what_it_could_not_see(self):

        ninja = {"source": "take", "mask": {"detector": {"query": "man"}},
                 "region_bias": [{"phrase": "a ninja in a black hood", "weight": 1.0}]}
        calls = [("repair", ninja, {"job": "r1", "status": "done"}),
                 ("clip", {"source": "r1", "when": [0.0, 2.0], "prompt": "p"}, {"job": "c1", "status": "done"})]
        wipe = os.path.join(self.tmp, "wipe.mp4")
        res, [(run, take, made)] = self.final_check(calls, wipe)
        self.assertEqual((res["request"], res["job"], res["unseen"], run, take),
                         ("repair", "r1", finished.COMPOSED, wipe, "take"))
        self.assertEqual(made["final"]["entry"]["phrase"], "a ninja in a black hood")
        res, given = self.final_check(calls[1:], wipe)
        self.assertEqual((res["unchecked"], given), ("no call of the session's program made it, and none of its jobs "
                                                     "names words to check it against", []))

    def test_a_final_of_a_session_with_no_program_yet_is_unchecked_and_says_why(self):

        program, wipe = os.path.join(self.tmp, "program.json"), os.path.join(self.tmp, "wipe.mp4")
        self.assertEqual(call("check_final", {"final": wipe, "program": program}),
                         {"final": wipe, "unchecked": "no call of the session's program made it, and none of its jobs "
                                                      "names words to check it against"})
        self.assertEqual(call("check_final", {"final": "r1", "program": program}),
                         {"final": "r1", "unchecked": "no call of the session's program made it"})

    def test_a_flowedit_final_is_checked_with_its_redraw(self):
        """A look of flowedit at a strength above 0 may draw another shape (verify.new_shape): its final's check gets
        the job's strength, as the flowedit tool's own check does."""
        robot = {"kind": "look", "query": "monster", "phrase": "a robot dinosaur", "time": [0.0, 5.875]}
        kinds = {"look": {"kind": "look", "entry": robot, "object": {"query": "monster"}}}
        _, [(_, _, made)] = self.final_check([("flowedit", {"source": "take"}, {"job": "f1", "status": "done"})], "f1",
                                             kinds=kinds, spec={"flowedit": {"seed": 1, "redraw": {"strength": 1.0}}})
        self.assertEqual(made, {"look": {"entry": robot, "object": {"query": "monster"}, "redraw": 1.0}})

    def test_a_final_with_no_words_or_no_call_is_unchecked_and_says_why(self):
        compose = {"source": "take", "edits": [{"prompt": "p", "mask": {"box": [0, 0, 1, 1]}}]}
        res, given = self.final_check([("branch", compose, {"job": "b2", "status": "done"})], "b2")
        self.assertEqual((res["request"], given), ("branch", []))
        self.assertIn("names no words", res["unchecked"])
        res, given = self.final_check([("branch", compose, {"job": "b2", "status": "done"})], "b3")
        self.assertEqual((res, given), ({"final": "b3", "unchecked": "no call of the session's program made it"}, []))

    def test_a_final_whose_take_has_no_record_is_unchecked_and_says_why(self):
        self.records["take"] = None
        redraw = {"source": "take", "edits": [{"prompt": "p", "mask": {"detector": {"query": "person"}},
                                               "region_bias": [{"phrase": "watercolor", "weight": 1.0}]}]}
        res, given = self.final_check([("branch", redraw, {"job": "b1", "status": "done"})], "b1")
        self.assertEqual((res["unchecked"], given), ("no record of its take (take) here to check it against", []))


class Checks(unittest.TestCase):
    def test_a_removal_is_gone_when_its_followed_instance_is_not_seen(self):
        """The take's instance nearest the point, followed through its shot (frames 0, 3, ..., 21) by its centre, past
        a sample the detector misses it in; the run still shows it in frames 0 and 3 only (the shot's start), the
        other runner throughout."""
        take, run = list(frames(24)), list(frames(24))
        take_ids = {id(f) for f in take}
        moving = {i: [[0.1 + 0.005 * i, 0.4, 0.2 + 0.005 * i, 0.9], [0.7, 0.4, 0.8, 0.9]] for i in range(24)}
        moving[15] = moving[15][1:]                                         # the detector misses it once
        kept = {i: [[0.7, 0.4, 0.8, 0.9]] + ([moving[i][0]] if i < 3 else []) for i in range(24)}
        lookup = lambda per, frame, q, threshold=0.35: (moving if id(frame) in take_ids else kept)[int(frame[0, 0, 0])]
        entry = {"kind": "remove", "query": "runner", "time": [0.0, 0.95], "at": [0.17, 0.65, 0.5]}
        with mock.patch.object(verify, "boxes", lookup):
            res = verify.check_remove(None, take, run, entry)
            kept.update({i: [[0.7, 0.4, 0.8, 0.9]] + moving[i][:1] for i in range(24) if i != 15})
            back = verify.check_remove(None, take, run, entry)
        self.assertEqual((res["check"], res["samples"], res["seen_share"], res["met"]), ("gone", 7, 0.143, True))
        self.assertEqual((back["seen_share"], back["met"]), (1.0, False))

    def test_a_removal_drawn_again_beside_its_place_is_not_gone_but_a_neighbour_kept_is(self):

        take, run = list(frames(24)), list(frames(24))
        take_ids = {id(f) for f in take}
        him = {i: [[0.4, 0.4, 0.5, 0.9]] for i in range(24)}
        again = {i: [[0.48, 0.38, 0.58, 0.88]] for i in range(24)}                     # IoU 0.18 with his box
        beside = {i: [[0.52, 0.4, 0.62, 0.9]] for i in range(24)}                      # another runner, kept
        entry = {"kind": "remove", "query": "person", "time": [0.0, 0.95], "at": [0.45, 0.65, 0.5]}
        for shown, kept, want in ((him, again, (1.0, False)), ({i: him[i] + beside[i] for i in range(24)}, beside,
                                                               (0.0, True))):
            lookup = lambda per, frame, q, threshold=0.35: (shown if id(frame) in take_ids else kept)[
                int(frame[0, 0, 0])]
            with self.subTest(beside=kept is beside), mock.patch.object(verify, "boxes", lookup):
                res = verify.check_remove(None, take, run, entry)
                self.assertEqual((res["seen_share"], res["met"]), want)

    def test_a_removal_follows_its_instance_out_of_the_frame_not_onto_the_one_behind(self):

        take, run = list(frames(24)), list(frames(24))
        take_ids = {id(f) for f in take}
        runner = {i: [[max(0.0, 0.2 - 0.02 * i), 0.4, max(0.05, 0.3 - 0.02 * i), 0.9]] for i in range(13)}
        behind = {i: [[0.11, 0.4, 0.21, 0.9]] for i in range(13, 24)}
        moving = {i: runner.get(i, []) + behind.get(i, []) for i in range(24)}
        kept = {i: behind.get(i, []) for i in range(24)}
        lookup = lambda per, frame, q, threshold=0.35: (moving if id(frame) in take_ids else kept)[int(frame[0, 0, 0])]
        with mock.patch.object(verify, "boxes", lookup):
            res = verify.check_remove(None, take, run, {"kind": "remove", "query": "person", "time": [0.0, 0.95],
                                                        "at": [0.25, 0.65, 0.0]})
        self.assertEqual((res["samples"], res["seen_share"], res["met"]), (5, 0.0, True))

    def test_a_look_is_asked_about_where_its_object_is(self):
        """The engine's fire was asked about at 1 of 3 times of its shot: the engine is in view only from ~1.9 s; the
        times go inside the seconds its object's mask covers."""
        entry = {"kind": "effect", "time": [0.0, 4.0], "query": "engine", "phrase": "fire"}
        self.assertEqual(verify.look_times(entry), [1.0, 2.0, 3.0])
        self.assertEqual(verify.look_times(entry, [2.0, 4.5]), [2.5, 3.0, 3.5])
        self.assertEqual(verify.look_times(entry, [5.0, 6.0]), [1.0, 2.0, 3.0])            # no overlap: the time's
        gap = {"time": [0.0, 14.0], "shots": [[0.0, 3.0], [10.0, 14.0]]}
        self.assertEqual((verify.look_times(gap), verify.look_times(gap, [1.0, 12.0])),
                         ([1.75, 10.5, 12.25], [2.0, 10.0, 11.0]))                     # in the shots, never between
        asked = []
        verify.checks(None, lambda paths, q: 0.9, [], [], {"fire": {"entry": entry, "span": [2.0, 4.5]}},
                      lambda t: asked.append(t) or f"{t}.png")
        self.assertEqual(asked, [2.5, 3.0, 3.5])

    def test_a_branch_asks_a_looks_span_of_its_object_and_keeps_the_object_its_record_has(self):

        fire = {"entry": {"kind": "effect", "time": [0.0, 4.0], "query": "airplane", "phrase": "fire"},
                "object": {"detector": {"query": "airplane"}}}
        gone = {"entry": {"kind": "remove", "time": [0.0, 4.0], "query": "person"},
                "object": {"detector": {"query": "person"}}}
        seen = {}
        with mock.patch.object(tools, "make_mask", return_value={"coverage": {"span_s": [1.9, 4.0]}}) as masked, \
                mock.patch.object(client, "video", side_effect=lambda job: f"{job}.mp4"), \
                mock.patch.object(tools, "_perception", return_value=None), \
                mock.patch("freedirector.codecs.viz.read_video", return_value=[]), \
                mock.patch.object(verify, "checks", side_effect=lambda per, judge, take, run, made, *a, **kw: seen.update(made)):
            tools._kind_checks({"id": "b1"}, "src", {"fire": dict(fire), "gone": dict(gone)})
        masked.assert_called_once_with("src", fire["object"], overlay=False)
        self.assertEqual((seen["fire"]["span"], "span" in seen["gone"]), ([1.9, 4.0], False))
        record = {"job": {"id": "b1", "source": "src",
                          "kinds": {"fire": fire, "gone": {"entry": gone["entry"]}, "plain": {"kind": "remove"}}}}
        with mock.patch.object(client, "record", return_value=record), \
                mock.patch.object(tools, "_kind_checks", side_effect=lambda job, source, made: made):
            made = tools.recorded_checks("b1")
        self.assertEqual((sorted(made), made["fire"]["object"], "object" in made["gone"]),
                         (["fire", "gone"], fire["object"], False))

    def test_a_move_is_its_centres_median_shift_against_dx(self):
        take, run = list(frames(48)), list(frames(48))
        take_ids = {id(f) for f in take}
        lookup = lambda per, frame, q, threshold=0.35: ([[0.4, 0.3, 0.5, 0.9]] if id(frame) in take_ids
                                                         else [[0.46, 0.3, 0.56, 0.9]])
        with mock.patch.object(verify, "boxes", lookup):
            ok = verify.check_move(None, take, run, {"kind": "move", "query": "couple", "time": [0, 1.5], "dx": 0.11})
            short = verify.check_move(None, take, run, {"kind": "move", "query": "couple", "time": [0, 1.5],
                                                        "dx": 0.2})
        self.assertEqual((ok["shift"], ok["met"], short["met"]), (0.06, True, False))

    def test_a_move_that_came_back_with_no_shadow_in_its_query_says_to_name_it(self):

        take, run = list(frames(48)), list(frames(48))
        take_ids = {id(f) for f in take}
        entry = {"kind": "move", "query": "man. woman.", "time": [0, 1.5], "dx": 0.12}
        with mock.patch.object(verify, "boxes", lambda per, frame, q, threshold=0.35: [[0.45, 0.3, 0.55, 0.9]]):
            back = verify.check_move(None, take, run, entry)
            shadowed = verify.check_move(None, take, run, dict(entry, query="man. woman. shadow."))
        went_to = lambda per, frame, q, threshold=0.35: [[0.4, 0.3, 0.5, 0.9]] if id(frame) in take_ids else \
            [[0.52, 0.3, 0.62, 0.9]]
        with mock.patch.object(verify, "boxes", went_to):
            went = verify.check_move(None, take, run, entry)
        self.assertEqual((back["met"], back["shift"], shadowed["met"], went["met"]), (False, 0.0, False, True))
        self.assertIn("the query names no shadow", back["warn"])
        self.assertIn("take the next tries", back["warn"])
        self.assertIn('to="the right side of the road", tries=3', back["warn"])     # its phrase, its tries
        self.assertEqual(("warn" in shadowed, "warn" in went), (False, False))

    def test_a_look_holds_at_two_of_three_times_and_a_probe_asks_its_preview(self):
        entry = {"kind": "replace", "query": "monster", "phrase": "a lime-green plastic toy dinosaur",
                 "time": [10.0, 14.0]}
        p = iter([0.9, 0.2, 0.7])
        res = verify.check_look(lambda paths, q: next(p), ["a.png", "b.png", "c.png"], entry)
        self.assertEqual((res["met"], res["p_yes"]), (True, [0.9, 0.2, 0.7]))
        self.assertEqual(res["question"], "Does this frame show a lime-green plastic toy dinosaur? Answer yes or no.")
        self.assertEqual(verify.look_times(entry), [11.0, 12.0, 13.0])
        made = {"toy": {"entry": entry}, "runner": {"entry": {"kind": "remove"}}}
        probe = verify.preview_checks(lambda paths, q: 0.1, {"toy": "s3.png", "runner": "s3r.png"}, made,
                                      lambda path: path)
        self.assertEqual((list(probe), probe["toy"]["met"]), (["toy"], False))

    def test_a_look_is_asked_about_its_objects_part_of_the_frame(self):

        boxes = [(0.5, [0.4, 0.4, 0.6, 0.6]), (1.0, [0.9, 0.1, 1.0, 0.2]), (1.5, None), (2.0, [0.0, 0.0, 1.0, 1.0])]
        self.assertEqual([verify.around(boxes, t) for t in (0.6, 1.1, 1.5, 2.0)],
                         [[0.35, 0.35, 0.65, 0.65], [0.7, 0.0, 1.0, 0.3], None, [0.0, 0.0, 1.0, 1.0]])
        self.assertIsNone(verify.around(None, 1.0))
        entry = {"kind": "look", "query": "jacket", "phrase": "a bright blue jacket", "time": [0.0, 2.0]}
        asked = []
        frame_at = lambda which: lambda t, part=None: asked.append((which, t, part)) or f"{which}{t}.png"
        res = verify.checks(None, lambda paths, q: 0.9, [], [], {"blue": {"entry": entry, "boxes": boxes[:1]}},
                            frame_at("run"), frame_at("take"))["blue"]
        part = [0.35, 0.35, 0.65, 0.65]
        self.assertEqual((res["parts"], asked[:2], asked[3:5]), ([part] * 3, [("run", 0.5, part), ("run", 1.0, part)],
                                                                 [("take", 0.5, part), ("take", 1.0, part)]))
        asked.clear()
        verify.checks(None, lambda paths, q: 0.9, [], [], {"fire": {"entry": dict(entry, kind="effect")}},
                      frame_at("run"))
        self.assertEqual([p for _, _, p in asked], [None] * 3)

    def test_a_look_is_asked_about_in_the_calls_own_words(self):

        from freedirector.harness.rendering import kinds
        look = {"name": "look", "kind": "look", "time": [0.0, 1.25], "query": "yellow raincoat",
                "phrase": "one folded bright blue raincoat", "expect": "a bright blue raincoat"}
        self.assertEqual(verify.question(look), "Does this frame show a bright blue raincoat? Answer yes or no.")
        self.assertIn("has the yellow raincoat become a bright blue raincoat,", verify.pair_question(look))
        self.assertEqual(verify.question(dict(look, expect=None)),
                         "Does this frame show one folded bright blue raincoat? Answer yes or no.")
        toy = dict(name="toy", kind="replace", time=[15.583, 18.8], query="dinosaur", phrase="toy dinosaur",
                   rgb=[0.25, 0.38, 0.05], expect="a toy dinosaur")
        self.assertEqual((kinds.look_problems(look), kinds.problems(toy)), ([], []))
        self.assertIn("kind remove does not use expect, phrase, rgb", kinds.problems(dict(toy, kind="remove")))

    def test_an_entry_checked_whole_has_its_object_for_its_check(self):

        from freedirector.harness.rendering import kinds
        toy = dict(name="toy", kind="replace", time=[15.583, 18.8], query="dinosaur", phrase="toy dinosaur",
                   rgb=[0.25, 0.38, 0.05], protect=["car"])
        self.assertEqual(tools._object_of(toy), {"object": kinds.expand(toy)[1]["object"]})
        self.assertEqual(tools._object_of({"kind": "replace"}), {})

    def test_a_looks_object_boxes_come_from_its_mask_and_its_part_is_cut_from_the_frame(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            cells = torch.zeros(3, 4, 8, dtype=torch.bool)
            cells[0, 1:3, 2:4] = True
            cells[1, 0, 7] = True
            torch.save(cells, os.path.join(d, "m.pt"))
            with mock.patch.object(tools, "_latent_times", return_value=[0.1, 0.4, 0.8]):
                boxes = tools._boxes({"file_spec": {"latent_file": os.path.join(d, "m.pt")}}, 13)
            self.assertEqual(boxes, [(0.1, [0.25, 0.25, 0.5, 0.75]), (0.4, [0.875, 0.0, 1.0, 0.25]), (0.8, None)])
            self.assertIsNone(tools._boxes({"coverage": {}}, 13))
            Image.fromarray(np.zeros((50, 100, 3), np.uint8)).save(os.path.join(d, "f.png"))
            cut = tools._part_png(os.path.join(d, "f.png"), [0.5, 0.0, 1.0, 0.5])
            with Image.open(cut) as im:
                self.assertEqual(im.size, (50, 25))
            self.assertEqual(tools._part_png(os.path.join(d, "f.png"), None), os.path.join(d, "f.png"))

    def test_a_replace_that_drew_more_people_than_the_take_is_warned_of(self):
        """The toy (examples3): two small figures at its feet that the take never had; the look question asks only
        about the toy, so its check met. Warned of, not failed (a humanoid replacing an object would be one too)."""
        entry = {"kind": "replace", "query": "monster", "phrase": "a toy dinosaur", "time": [0.0, 2.0]}
        take, run = frames(48), frames(48)
        run[:, 0, 0, 0] += 100                                         # the run's frames read apart from the take's
        person = [0.1, 0.4, 0.2, 0.9]
        per = FakePerception({12: [person], 112: [person], 24: [person], 124: [person, [0.5, 0.6, 0.55, 0.8]],
                              36: [], 136: []})
        res = verify.checks(per, lambda paths, q: 0.9, take, run, {"toy": {"entry": entry}}, lambda t: f"{t}.png")
        self.assertEqual((res["toy"]["met"], res["toy"]["people_more"]), (True, [1.0]))
        self.assertIn("more people than the take at [1.0] s", res["toy"]["warn"])
        effect = dict(entry, kind="effect", query="engine")
        self.assertNotIn("warn", verify.checks(per, lambda paths, q: 0.9, take, run, {"fire": {"entry": effect}},
                                               lambda t: f"{t}.png")["fire"])

    def test_look_questions_are_asked_together_without_changing_order_or_thresholds(self):
        from freedirector import prompts
        from freedirector.runtime import servers
        runs, takes = ["r1", "r2", "r3"], ["t1", "t2", "t3"]
        entry = dict(kind="replace", query="bird", phrase="a gold bird")
        def judge(paths, q):
            return .99 if len(paths) == 1 or paths[0] == "t1" else .01
        old = verify.check_look(judge, runs, entry, takes)
        def batch(rows, timeout):
            return [dict(p_yes=judge(*r)) for r in rows]
        with mock.patch.object(servers, "encoders", return_value=[{}]), \
                mock.patch.object(prompts, "judge_questions", side_effect=batch) as group:
            current = verify.check_look(None, runs, entry, takes, judge_group=tools._judge_group)
            self.assertEqual(old, current)
            self.assertFalse(current["met"])
            self.assertEqual([len(c.args[0]) for c in group.call_args_list], [6])        # waited for once, not six times
            self.assertEqual(group.call_args_list[0].args[0][3], (["t1", "r1"], old["pair_question"]))
        with mock.patch.object(servers, "encoders", return_value=[]), self.assertRaisesRegex(RuntimeError, "no encoder"):
            tools._judge_group([(["r1"], "q")])

    def test_a_look_beside_the_take_holds_only_where_both_questions_say_yes(self):
        """A green T-rex still a dinosaur says yes to "is this a plastic toy?" alone (session q4g1's probe: 0.82);
        shown after the take's frame and asked whether it became one, its old look gone, it says no."""
        entry = {"kind": "replace", "query": "monster", "phrase": "a lime-green plastic toy dinosaur",
                 "time": [10.0, 14.0]}
        asked = []

        def judge(paths, q):
            asked.append(list(paths))
            return 0.9 if len(paths) == 1 else pair
        runs, takes = ["r1.png", "r2.png", "r3.png"], ["t1.png", "t2.png", "t3.png"]
        pair = 0.1
        half = verify.check_look(judge, runs, entry, takes)
        pair = 0.8
        whole = verify.check_look(judge, runs, entry, takes)
        self.assertEqual((half["met"], half["p_yes"], half["p_pair"]), (False, [0.9] * 3, [0.1] * 3))
        self.assertEqual((whole["met"], whole["p_pair"]), (True, [0.8] * 3))
        self.assertIn(["t1.png", "r1.png"], asked)                          # the take's frame first
        self.assertTrue(half["pair_question"].startswith("The first image is the original, the second the edit."))
        self.assertIn("has the monster become a lime-green plastic toy dinosaur", half["pair_question"])
        probe = verify.preview_checks(judge, {"toy": "s3.png"}, {"toy": {"entry": entry}}, lambda p: "run_" + p,
                                      lambda p: "src_" + p)
        self.assertIn(["src_s3.png", "run_s3.png"], asked)                  # the source's prediction first
        self.assertEqual((probe["toy"]["met"], probe["toy"]["p_pair"]), (True, [0.8]))

    def test_a_copy_left_at_the_old_place_fails_a_move_and_one_of_a_pair_landing_on_the_other_does_not(self):
        """A run box at a take box's place and at no moved place is the subject left behind: a ghost beside the
        moved one fails the move. One of a pair landing where the other stood is at a moved place: not left."""
        take, run = list(frames(48)), list(frames(48))
        take_ids = {id(f) for f in take}
        box = lambda x: [x - 0.05, 0.3, x + 0.05, 0.9]
        seen = lambda a, b: lambda per, frame, q, threshold=0.35: a if id(frame) in take_ids else b
        entry = {"kind": "move", "query": "couple", "time": [0, 1.5], "dx": 0.2}
        with mock.patch.object(verify, "boxes", seen([box(0.4)], [box(0.62), box(0.4)])):
            ghost = verify.check_move(None, take, run, entry)
        with mock.patch.object(verify, "boxes", seen([box(0.3), box(0.42)], [box(0.42), box(0.54)])):
            pair = verify.check_move(None, take, run, dict(entry, dx=0.12))
        with mock.patch.object(verify, "boxes", seen([box(0.3), box(0.4)], [box(0.384), box(0.484)])):
            part = verify.check_move(None, take, run, dict(entry, dx=0.12))     # 70% of dx, the pair 0.1 apart
        self.assertEqual((ghost["shift"], ghost["left_at_old"], ghost["met"]), (0.11, 1.0, False))
        self.assertEqual((pair["shift"], pair["left_at_old"], pair["met"]), (0.12, 0.0, True))
        self.assertEqual((part["shift"], part["left_at_old"], part["met"]), (0.084, 0.0, True))

    def test_a_mirror_needs_each_take_boxs_own_box_at_its_mirrored_centre(self):

        box = lambda x: [x - 0.05, 0.3, x + 0.05, 0.9]

        def scene(green, red, until=48, ghost=None):
            out = []
            for i in range(48):
                f = np.zeros((64, 64, 3), np.uint8)
                f[0, 0, 0] = i
                for x, ch in ((green, 1), (red, 0), (ghost, 2)):
                    if x is not None and (ch != 0 or i < until):
                        f[19:58, int((x - 0.05) * 64):int((x + 0.05) * 64), ch] = 200
                out.append(f)
            return out

        def found(per, frame, q, threshold=0.35):
            out = []
            for ch in (1, 0, 2):
                cols = np.nonzero(frame[30, :, ch] > 100)[0]
                for run in (np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1) if len(cols) else []):
                    out.append(box(round((run[0] + run[-1] + 1) / 2 / 64, 3)))
            return out
        take = scene(0.3, 0.7)
        entry = {"kind": "mirror", "query": "man. woman.", "time": [0, 1.5]}
        with mock.patch.object(verify, "boxes", found):
            res = verify.checks(None, None, take, scene(0.7, 0.3), {"couple": {"entry": entry}}, None)["couple"]
            kept = verify.check_mirror(None, take, take, entry)
            lost = verify.check_mirror(None, take, scene(0.7, 0.3, until=18), entry)
            ghost = verify.check_mirror(None, take, scene(0.7, 0.3, ghost=0.45), entry)
        self.assertEqual((res["check"], res["mirrored_share"], res["samples"], res["met"]), ("mirrored", 1.0, 13, True))
        self.assertNotIn("warn", res)
        self.assertEqual((kept["mirrored_share"], kept["met"]), (0.0, False))
        self.assertEqual((lost["mirrored_share"], lost["met"]), (0.462, False))   # the woman lost from 0.75 s
        self.assertEqual(lost["boxes_off"], {"more": [], "fewer": [0.75, 0.88, 1.0, 1.12, 1.25, 1.38, 1.5]})
        self.assertIn("(a subject lost?)", lost["warn"])
        self.assertEqual((ghost["mirrored_share"], len(ghost["boxes_off"]["more"])), (0.0, 13))
        self.assertIn("a figure drawn where a subject stood", ghost["warn"])

    def test_a_duplicate_needs_one_box_more_at_a_take_boxs_place_moved_dx(self):
        """One more of the object: the take's boxes and one more where a take box moved dx is. The instance moved
        (none more), a copy elsewhere or two copies fail; a sample whose copy would be off the frame is not asked."""
        box = lambda x: [x - 0.05, 0.3, x + 0.05, 0.9]

        def scene(*xs):
            out = []
            for i in range(48):
                f = np.zeros((64, 64, 3), np.uint8)
                f[0, 0, 0] = i
                for x in xs:
                    f[19:58, int((x - 0.05) * 64):int((x + 0.05) * 64), 1] = 200
                out.append(f)
            return out

        def found(per, frame, q, threshold=0.35):
            cols = np.nonzero(frame[30, :, 1] > 100)[0]
            runs = np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1) if len(cols) else []
            people = [box(round((r[0] + r[-1] + 1) / 2 / 64, 3)) for r in runs]
            return people + [[x0, 0.5, x1, 0.6] for x0, _, x1, _ in people] * ("raincoat" in q)   # one each carries
        take, entry = scene(0.3), {"kind": "duplicate", "query": "person", "time": [0, 1.5], "dx": 0.25}
        with mock.patch.object(verify, "boxes", found):
            res = verify.checks(None, None, take, scene(0.3, 0.55), {"copy": {"entry": entry}}, None)["copy"]
            moved = verify.check_copy(None, take, scene(0.55), entry)
            elsewhere = verify.check_copy(None, take, scene(0.3, 0.8), entry)
            two = verify.check_copy(None, take, scene(0.3, 0.55, 0.8), entry)
            off = verify.check_copy(None, scene(0.9), scene(0.9), entry)
            carried = verify.check_copy(None, take, scene(0.3, 0.55), dict(entry, query="person. raincoat."))
            copied = scene(0.3, 0.55)
            gap = verify.check_copy(None, take, [copied[i] if i <= 6 or i >= 30 else take[i] for i in range(48)],
                                    dict(entry, shots=[[0, 0.25], [1.25, 1.5]]))
        self.assertEqual((res["check"], res["copied_share"], res["samples"], res["met"]), ("copied", 1.0, 13, True))
        self.assertEqual([(r["copied_share"], r["met"]) for r in (moved, elsewhere, two)], [(0.0, False)] * 3)
        self.assertEqual((off["samples"], off["copied_share"], off["met"]), (0, None, False))
        self.assertEqual([(r["copied_share"], r["met"]) for r in (carried, gap)], [(1.0, True)] * 2)

    def test_a_removal_that_redrew_its_neighbour_is_warned_of(self):
        """The ring round the removed instance's box (grown by half its size, less a tenth): in the run every pixel
        there changed, as when the car beside the runner was redrawn, so the check warns though the runner is gone."""
        take = [np.zeros((64, 64, 3), np.uint8) for _ in range(24)]
        for i, f in enumerate(take):
            f[0, 0, 0] = i
        run = [f.copy() for f in take]
        take_ids = {id(f) for f in take}
        lookup = lambda per, frame, q, threshold=0.35: [[0.4, 0.4, 0.6, 0.6]] if id(frame) in take_ids else []
        entry = {"kind": "remove", "query": "runner", "time": [0.0, 0.95], "at": [0.5, 0.5, 0.5]}
        with mock.patch.object(verify, "boxes", lookup):
            clean = verify.check_remove(None, take, run, entry)
            for f in run:
                f[8:] = 255
            redrawn = verify.check_remove(None, take, run, entry)
        self.assertEqual((clean["met"], clean["samples"], clean["changed_around"]), (True, 8, 0.0))
        self.assertNotIn("warn", clean)
        self.assertEqual((redrawn["met"], redrawn["changed_around"], redrawn["changed_around_worst"]["share"]),
                         (True, 1.0, 1.0))
        self.assertIn("something beside it was redrawn", redrawn["warn"])


class Tracker(FakePerception):
    """The tracker stood in for: video_masks gives the outline drawn for the video it is given (the take's frames read
    0.. at their first pixel, the run's 100..) and keeps each seed it was given."""

    def __init__(self, take, run):
        super().__init__({})
        self.drawn, self.seeds = {0: take, 100: run}, []

    def video_masks(self, frames, frame_idx, boxes, points=None):
        self.seeds.append((frame_idx, boxes, points))
        first = int(np.asarray(frames)[0, 0, 0, 0])
        lo = first % 100
        return self.drawn[first - lo][lo:lo + len(frames)]


def figure(n, arm="right", shift=0, bulk=0):
    """A standing figure's outline, bool [n, 64, 64]: its body at rows 16-56 and columns 26-38, an arm out to the right
    (or left) at rows 22-26, all shifted by `shift` px across and grown by `bulk` px (a costume's)."""
    m = np.zeros((n, 64, 64), bool)
    m[:, 16:56, 26:38] = True
    if arm == "right":
        m[:, 22:26, 38:62] = True
    else:
        m[:, 22:26, 2:26] = True
    m = np.roll(m, shift, 2)
    if bulk:
        m = seams.grow(torch.as_tensor(m), bulk).numpy()
    return m


def figure_cells(f):
    """The figure's mask cells over f latent frames, bool [f, 4, 4] (16 px each)."""
    cells = torch.zeros(f, 4, 4, dtype=torch.bool)
    cells[:, 1:4, 1:3] = True
    cells[:, 1, 3] = True
    return cells


class Motion(unittest.TestCase):
    ENTRY = {"kind": "look", "query": "man", "phrase": "a man in a red robe", "time": [0.0, 2.0]}

    def setUp(self):
        posed = mock.patch.object(pose, "available", return_value=False)    # outlines only, wherever it runs
        posed.start()
        self.addCleanup(posed.stop)

    def motion(self, run, take=None, entry=None, cells=None, redraw=0):
        take = figure(48) if take is None else take
        self.tracker = Tracker(take, run)
        clips = frames(48)
        runs = clips.copy()
        runs[:, 0, 0, 0] += 100
        return verify.check_motion(self.tracker, clips, runs, entry or self.ENTRY,
                                   figure_cells(13) if cells is None else cells, redraw)

    def test_a_costumes_bulk_keeps_the_motion_and_an_arm_moved_or_a_body_reframed_does_not(self):

        bulk = self.motion(figure(48, bulk=2))
        arm = self.motion(figure(48, arm="left"))
        moved = self.motion(figure(48, shift=-10))
        self.assertEqual((bulk["met"], bulk["kept"], bulk["on"]), (True, 1.0, "the object"))
        self.assertEqual((arm["met"], arm["kept"], moved["met"], moved["kept"]), (False, 0.0, False, 0.0))
        self.assertIn("a later entry (the noise level: 2, then 3) keeps more of the take's motion", arm["adjust"])
        self.assertNotIn("strength", arm["adjust"])
        self.assertNotIn("adjust", bulk)
        self.assertEqual(bulk["frames"], 48)
        self.assertIn(f"the take's by {verify.NEAR:g} of its size, the run's by {verify.BULK:g}", bulk["rule"])

    def test_a_new_shapes_motion_is_read_on_its_box_not_its_outline(self):

        shape = dict(self.ENTRY, kind="replace_shape", phrase="a giant panda")
        block = np.zeros((48, 64, 64), bool)
        block[:, 16:56, 26:62] = True                                        # another shape in the figure's box
        small = np.zeros_like(block)
        small[:, 26:46, 35:53] = True                                        # about half its size, the same centre
        kept = self.motion(block, entry=shape)
        self.assertEqual((kept["met"], kept["kept"], kept["shape"], kept["on"]), (True, 1.0, "new", "the object"))
        self.assertIn(f"centre lies more than {verify.PATH_OFF:g} of its size", kept["rule"])
        self.assertTrue(kinds.followed(kept).startswith("its box followed the take's in 100%"))
        self.assertEqual(self.motion(block)["met"], False)                   # the same run read on its outline
        self.assertEqual(self.motion(np.roll(block, -4, 2), entry=shape)["kept"], 1.0)
        for run in (np.roll(block, -16, 2), small):
            res = self.motion(run, entry=shape)
            self.assertEqual((res["met"], res["kept"]), (False, 0.0))
        gone = block.copy()
        gone[20:30] = False
        lost = self.motion(gone, entry=shape)
        self.assertEqual((lost["kept"], lost["worst"][0][1], lost["met"]), (round(38 / 48, 3), "lost", False))

    def test_a_replace_whose_words_name_another_object_is_read_on_its_box(self):

        robot = {"kind": "replace", "query": "monster", "phrase": "gigantic robot dinosaur of brushed steel",
                 "expect": "a robot dinosaur of brushed steel with glowing blue eyes", "time": [0.0, 2.0]}
        block = np.zeros((48, 64, 64), bool)
        block[:, 16:56, 26:62] = True
        res = self.motion(block, entry=robot)
        self.assertEqual((res["met"], res["kept"], res["shape"]), (True, 1.0, "new"))
        self.assertEqual(self.motion(np.roll(block, -16, 2), entry=robot)["met"], False)
        robe = dict(robot, query="robe", phrase="red-and-white striped robe", expect="a red-and-white striped robe")
        same = self.motion(block, entry=robe)
        self.assertEqual((same["met"], "shape" in same), (False, False))
        new = lambda kind, query, words: verify.new_shape({"kind": kind, "query": query, "phrase": words})
        self.assertEqual([new("replace", "monster", "a robot dinosaur"), new("replace", "the red glove", "gloves"),
                          new("replace", "man", "a wooden mannequin"), new("replace", "man", "a man in a red coat"),
                          new("look", "monster", "a robot dinosaur"), new("replace_shape", "car", "a red car")],
                         [True, False, True, False, False, True])

    def test_a_look_redrawn_under_another_objects_words_is_read_on_its_box(self):

        look = {"kind": "look", "query": "monster", "phrase": "a giant robot dinosaur of brushed steel",
                "time": [0.0, 2.0]}
        block = np.zeros((48, 64, 64), bool)
        block[:, 16:56, 26:62] = True
        redrawn = self.motion(block, entry=look, redraw=1.0)
        self.assertEqual((redrawn["met"], redrawn["shape"]), (True, "new"))
        self.assertEqual(self.motion(block, entry=look)["met"], False)
        plated = self.motion(block, entry=dict(look, phrase="the monster plated in brushed steel"), redraw=1.0)
        self.assertEqual((plated["met"], "shape" in plated), (False, False))
        given = []
        with mock.patch.object(tools, "_checks_of", lambda run, source, made: given.append(made) or {}):
            tools._kind_checks({"id": "fe1", "flowedit": {"seed": 1, "redraw": {"strength": 1.0}}}, "take",
                               {"look": {"entry": look}})
            tools._kind_checks({"id": "fe0", "flowedit": {"seed": 1}}, "take", {"look": {"entry": look}})
        self.assertEqual(given, [{"look": {"entry": look, "redraw": 1.0}}, {"look": {"entry": look}}])

    def test_the_worst_frames_are_named_apart_and_a_short_slip_keeps_the_motion_a_longer_one_does_not(self):

        run = figure(48)
        run[40:44] = figure(4, arm="left")
        res = self.motion(run)
        self.assertEqual((res["met"], res["kept"]), (True, round(44 / 48, 3)))
        t, v = res["worst"][0]
        self.assertTrue(40 / 24 <= t <= 43 / 24 and v > verify.OFF, res["worst"])
        self.assertEqual(len(res["worst"]), verify.WORST)
        self.assertTrue(all(abs(a[0] - b[0]) >= verify.WORST_APART for a in res["worst"] for b in res["worst"]
                            if a is not b))
        run[34:40] = figure(6, arm="left")
        self.assertEqual(self.motion(run)["met"], False)

    def test_a_parts_motion_is_followed_on_the_person_it_is_on(self):

        band = torch.zeros(13, 4, 4, dtype=torch.bool)
        band[:, 1, 1:3] = True                                                # a headband's cells
        person = [0.25, 0.2, 0.75, 1.0]
        tracker = Tracker(figure(48), figure(48))
        tracker.by_frame = {0: [[0.0, 0.0, 0.45, 1.0], person]}             # the first, surer, holds one cell of two
        clips, runs = frames(48), frames(48)
        runs[:, 0, 0, 0] += 100
        res = verify.check_motion(tracker, clips, runs, self.ENTRY, band)
        self.assertEqual((res["met"], res["on"]), (True, "the person"))
        self.assertEqual([s[1] for s in tracker.seeds], [[person], [person]])
        self.assertEqual(tracker.seeds[0][2], tracker.seeds[1][2])
        own = [0.25, 0.25, 0.75, 0.5]
        self.assertEqual(verify.carrier(tracker, clips[0], band[0].numpy(), own), (person, "person"))
        tracker.by_frame = {0: [[0.0, 0.0, 0.2, 0.2]]}
        self.assertEqual(verify.carrier(tracker, clips[0], band[0].numpy(), own), (own, "object"))
        self.assertIn("the object's outline", self.motion(figure(48))["rule"])

    def test_the_take_and_the_run_are_followed_from_one_seed_at_the_entrys_point_or_the_masks_inner_cell(self):

        self.motion(figure(48))
        self.assertEqual(len(self.tracker.seeds), 2)
        self.assertEqual(self.tracker.seeds[0], self.tracker.seeds[1])
        k, boxes, points = self.tracker.seeds[0]
        self.assertEqual((k, boxes), (0, [[0.25, 0.25, 1.0, 1.0]]))
        x, y = points[0]
        self.assertTrue(0.25 <= x < 0.75 and 0.25 <= y < 1.0, points)          # on the figure's cells
        self.motion(figure(48), entry=dict(self.ENTRY, at=[[0.4, 0.6, 1.0]]))
        self.assertEqual(self.tracker.seeds[0][0], 24)
        self.assertEqual(self.tracker.seeds[0][2], [(0.4, 0.6)])
        cells = torch.zeros(8, 8, dtype=torch.bool)
        cells[1:6, 2:7] = True
        self.assertEqual(verify._inner(cells.numpy()), (4.5 / 8, 3.5 / 8))

    def test_an_outline_off_the_objects_mask_a_group_or_no_mask_is_not_measured(self):
        off = np.zeros((48, 64, 64), bool)
        off[:, 0:10, 50:64] = True                                            # the roof, not the dancer
        res = self.motion(figure(48), take=off)
        self.assertIsNone(res["met"])
        self.assertIn("did not hold the object at frames [0]", res["why"])
        self.assertEqual(len(self.tracker.seeds), 1)                          # the run is not followed
        self.assertIsNone(self.motion(figure(48), entry=dict(self.ENTRY, group=True))["met"])
        self.assertIn("no mask", verify.check_motion(Tracker(off, off), frames(48), frames(48), self.ENTRY, None)["why"])
        box = [0.25, 0.25, 1.0, 1.0]
        self.assertEqual(verify.agreement(figure(1)[0], figure_cells(1)[0].numpy(), box), 1.0)
        self.assertLess(verify.agreement(off[0], figure_cells(1)[0].numpy(), box), verify.SEED_AGREES)
        self.assertLess(verify.agreement(np.ones((64, 64), bool), figure_cells(1)[0].numpy(), [0.0, 0.0, 0.25, 0.25]),
                        verify.SEED_AGREES)                                   # the whole roof round a small seed

    def test_what_of_one_outline_lies_past_another(self):
        a = figure(2)
        self.assertEqual(verify.beyond(a, a, 1).tolist(), [0, 0])
        self.assertEqual(verify.beyond(a, np.zeros_like(a), 1).tolist(), [a[0].sum()] * 2)
        bulky = seams.grow(torch.as_tensor(a), 2).numpy()
        self.assertEqual((verify.beyond(a, bulky, 1).tolist(), verify.beyond(bulky, a, 2).tolist()), ([0, 0], [0, 0]))
        self.assertGreater(verify.beyond(bulky, a, 1)[0], 0)
        self.assertEqual(verify.beyond(a, figure(2, arm="left"), 1).tolist(), [4 * 23] * 2)  # the arm, less a px

    def test_a_looks_check_is_met_only_with_its_motion_and_keeps_the_looks_own_verdict(self):
        take, run = frames(48), frames(48)
        run[:, 0, 0, 0] += 100
        tracker = Tracker(figure(48), figure(48, arm="left"))
        made = {"robe": {"entry": self.ENTRY, "cells": figure_cells(13)}}
        res = verify.checks(tracker, lambda paths, q: 0.9, take, run, made, lambda t: f"{t}.png")["robe"]
        self.assertEqual((res["look_met"], res["motion"]["met"], res["met"]), (True, False, False))
        tracker = Tracker(figure(48), figure(48, bulk=1))
        res = verify.checks(tracker, lambda paths, q: 0.9, take, run, made, lambda t: f"{t}.png")["robe"]
        self.assertEqual((res["look_met"], res["motion"]["met"], res["met"]), (True, True, True))
        shape = {"robe": {"entry": dict(self.ENTRY, kind="replace_shape"), "cells": figure_cells(13)}}
        res = verify.checks(tracker, lambda paths, q: 0.9, take, run, shape, lambda t: f"{t}.png")["robe"]
        self.assertEqual((res["look_met"], res["motion"]["shape"], res["motion"]["met"], res["met"]),
                         (True, "new", True, True))
        broken = mock.patch.object(verify, "check_motion", side_effect=RuntimeError("tracker"))
        with broken:
            res = verify.checks(tracker, lambda paths, q: 0.9, take, run, made, lambda t: f"{t}.png")["robe"]
        self.assertEqual((res["met"], res["motion"]["met"]), (True, None))
        self.assertIn("not measured: RuntimeError: tracker", res["motion"]["why"])

    def test_a_composites_motion_is_read_on_the_repair_that_drew_its_pose(self):

        take, run, repair = frames(48), frames(48), frames(48)
        run[:, 0, 0, 0] += 100
        repair[:, 0, 0, 0] += 200
        tracker = Tracker(figure(48), figure(48))
        tracker.drawn[200] = figure(48, arm="left")
        made = {"robe": {"entry": self.ENTRY, "cells": figure_cells(13)}}
        res = verify.checks(tracker, lambda paths, q: 0.9, take, run, made, lambda t: f"{t}.png")["robe"]
        self.assertEqual(res["motion"]["met"], True)
        res = verify.checks(tracker, lambda paths, q: 0.9, take, run, made, lambda t: f"{t}.png", moved=repair)["robe"]
        self.assertEqual((res["look_met"], res["motion"]["met"], res["met"]), (True, False, False))


POSED = {0: (32, 18), 5: (28, 24), 6: (36, 24), 7: (26, 32), 8: (38, 32), 9: (25, 40), 10: (39, 40), 11: (29, 40),
         12: (35, 40), 13: (29, 48), 14: (35, 48), 15: (29, 56), 16: (35, 56)}     # the figure's 13 joints, px


def standing(raised=False, seen=True):
    """RTMW-x's 133 keypoints and scores for figure()'s person: his 13 joints (POSED) confident, or none unseen; raised,
    his right elbow and wrist up (13 and 30 px from where they were: 0.33 and 0.74 of his joints' box diagonal)."""
    k, s = np.zeros((133, 2)), np.zeros(133)
    for j, xy in POSED.items():
        k[j], s[j] = xy, 5.0 if seen else 0.0
    if raised:
        k[8], k[10] = (44, 20), (50, 12)
    return k, s


class Joints(unittest.TestCase):
    """The motion check on a person's joints (freedirector.vision.pose stood in for: standing()'s keypoints read off each frame's
    index, the take's frames 0.., the run's 100..)."""
    PERSON = [0.25, 0.2, 1.0, 1.0]                     # the detector's person box, holding the figure's cells

    def check(self, run, raised=(), unseen=(), posed=True, entry=Motion.ENTRY):
        tracker = Tracker(figure(48), run)
        tracker.by_frame = {0: [self.PERSON]}
        clips, runs = frames(48), frames(48)
        runs[:, 0, 0, 0] += 100
        found = lambda frame, box: standing(int(frame[0, 0, 0]) in raised, int(frame[0, 0, 0]) not in unseen)
        with mock.patch.object(pose, "available", return_value=posed), mock.patch.object(pose, "joints", found):
            return verify.check_motion(tracker, clips, runs, entry, figure_cells(13))

    def test_a_costumes_bulk_moves_no_joint_and_a_raised_arm_moves_two(self):

        bulky = self.check(figure(48, bulk=10))
        self.assertEqual((bulky["met"], bulky["kept"], bulky["on"], bulky["joints"]),
                         (True, 1.0, "the person", {"read": 48, "outline_kept": 0.0}))
        self.assertIn(f"joints (RTMW-x) in the run against the take's where the take shows {verify.JOINTS_READ}",
                      bulky["rule"])
        raised = self.check(figure(48), raised=range(100, 148))
        self.assertEqual((raised["met"], raised["kept"], raised["joints"]), (False, 0.0, {"read": 48, "outline_kept": 1.0}))
        self.assertEqual(raised["worst"][0][1], round(np.hypot(6, 12) / np.hypot(14, 38), 3))   # the elbow, 2nd
        self.assertEqual(len(raised["worst"]), verify.WORST)
        self.assertIn("adjust", raised)
        self.assertTrue(kinds.followed(raised).startswith("its joints followed the take's in 0%"))

    def test_a_new_shape_in_a_persons_place_is_read_on_his_joints(self):

        panda = dict(Motion.ENTRY, kind="replace_shape", phrase="a giant panda standing upright")
        hanging = self.check(figure(48), raised=range(48), entry=panda)
        self.assertEqual((hanging["met"], hanging["kept"], hanging["shape"], hanging["joints"]),
                         (False, 0.0, "new", {"read": 48, "box_kept": 1.0}))
        self.assertIn("elsewhere his box round the tracker's outline", hanging["rule"])
        self.assertEqual(self.check(figure(48), entry=panda)["met"], True)          # his moves, its shape

    def test_joints_are_read_on_the_outlines_frames_and_never_over_no_size(self):

        take, run = frames(4), frames(4)
        run[:, 0, 0, 0] += 100
        a, b = figure(4), figure(4)
        a[3] = False                                      # the take's outline gone in its last frame, the run's there
        with mock.patch.object(pose, "joints", lambda frame, box: standing()):
            joints = verify.joint_scores(take, run, [(0, a, b)])
        self.assertEqual([t for t, _ in joints], [t for t, _ in verify.motion_scores([(0, a, b)])])
        self.assertEqual(len(joints), 3)
        point = lambda frame, box: (np.full((133, 2), 30.0), np.full(133, 5.0))     # every joint at one point
        with mock.patch.object(pose, "joints", point):
            self.assertEqual(verify.joint_scores(take, run, [(0, figure(4), figure(4))]), [])

    def test_a_run_that_loses_his_joints_is_off_and_frames_without_them_read_the_outline(self):
        lost = self.check(figure(48), unseen=range(100, 110))
        self.assertEqual((lost["kept"], lost["worst"][0][1]), (round(38 / 48, 3), "lost"))
        half = self.check(figure(48, bulk=10), unseen=range(24))      # the take's first second: no joints
        self.assertEqual((half["kept"], half["frames"], half["joints"]["read"], half["met"]), (0.5, 48, 24, False))
        bare = self.check(figure(48, bulk=10), posed=False)            # no pose model on this machine
        self.assertEqual((bare["kept"], bare["met"]), (0.0, False))
        self.assertNotIn("joints", bare)
        self.assertTrue(bare["rule"].startswith("the person's outline in the run"))
        self.assertTrue(kinds.followed(bare).startswith("its outline followed"))


class Ask(unittest.TestCase):
    def test_against_shows_the_other_videos_frame_first_at_each_time(self):
        from freedirector import prompts
        from freedirector.runtime import servers
        seen = []
        judge = lambda rows, q, timeout=600: seen.extend(map(list, rows)) or [{"p_yes": 0.25}] * len(rows)
        with mock.patch.object(servers, "encoders", return_value=["e"]), mock.patch.object(prompts, "judge_many", judge), \
                mock.patch.object(tools, "_existing_video", lambda v, dry_run: v + ".mp4"), \
                mock.patch("freedirector.harness.verification.sheets.frame_files", lambda v, ts, fps, dry, crop: [f"{v}@{t}" for t in ts]):
            res = call("ask", {"video": "pass", "against": "take", "question": "has it become a toy?",
                               "times": [1, 2], "mode": "yes_no"})
            with self.assertRaisesRegex(ToolError, "does not go with together"):
                call("ask", {"video": "pass", "against": "take", "question": "q", "together": True})
        self.assertEqual(seen, [["take.mp4@1", "pass.mp4@1"], ["take.mp4@2", "pass.mp4@2"]])
        self.assertEqual(res["image_order"], ["against", "video"])
        self.assertEqual((res["against"], [a["p_yes"] for a in res["answers"]]), (["take.mp4@1", "take.mp4@2"],
                                                                                  [0.25, 0.25]))


class Refusals(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE", "OUT"):
            patch = mock.patch.object(client, name, os.path.join(tmp.name, name.lower()))
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_removal_entering_late_is_warned_of(self):
        """A whole object removed after step 3 comes back: the edit list's and the single edit's removal are warned
        of (shrink fills its sliver late on purpose: tests.test_shrink)."""
        late = {"name": "gone", "start": 5, "mask": {"box": [0, 0, 0.3, 1], "feather": 1},
                "state_ops": [{"type": "remove", "mask": {"box": [0, 0, 0.3, 1]}}]}
        res = call("branch", {"source": "take", "edits": [late]}, dry_run=True)
        self.assertEqual([(w["edit"], w["code"]) for w in res["warnings"]], [("gone", "late_remove")])
        self.assertIn("enters at step 5", res["warnings"][0]["message"])
        single = call("branch", {"source": "take", "start": 4, "start_reason": "late",
                                 "state_ops": [{"type": "remove", "mask": {"box": [0, 0, 0.3, 1]}}]}, dry_run=True)
        self.assertEqual([w["code"] for w in single["warnings"]], ["late_remove"])
        self.assertNotIn("warnings", call("branch", {"source": "take", "edits": [dict(late, start=3)]}, dry_run=True))

    def test_a_resumed_list_that_leaves_out_an_edit_is_refused(self):
        """A pass resumed from a run must list every edit that run made (replayed or given again): one left out
        would start over from the take and drop out of the run unnoticed."""
        made = [{"name": n, "start": 1, "mask": {"box": [0.1 * k, 0, 0.1 * k + 0.1, 1], "feather": 1}}
                for k, n in enumerate(["mirror", "fire", "scooter"])]
        rec = {"job": {"id": "fix3", "source": "take", "edits": made}, "canvas": [1344, 768, 481]}
        new = {"name": "fisherman", "start": 1, "mask": {"box": [0.8, 0, 1, 1], "feather": 1}}
        with mock.patch.object(client, "steps_of", return_value=list(range(8))), \
                mock.patch.object(client, "record", return_value=rec):
            with self.assertRaisesRegex(ToolError, r"leaves out \['mirror', 'fire', 'scooter'\]"):
                call("branch", {"source": "take", "resume_from": "fix3", "start": 1, "edits": [new]}, dry_run=True)
            keep = [{"name": n, "replay": True} for n in ("mirror", "fire", "scooter")]
            res = call("branch", {"source": "take", "resume_from": "fix3", "start": 1, "edits": keep + [new]},
                       dry_run=True)
        self.assertEqual([e["name"] for e in res["submit"]["edits"]], ["mirror", "fire", "scooter", "fisherman"])

    def test_a_repair_over_several_stretches_of_time_is_refused(self):
        with mock.patch.object(tools, "_stretches", return_value=[[4.9, 5.8], [8.1, 9.2]]):
            with self.assertRaisesRegex(ToolError, r"covers \[\[4.9, 5.8\], \[8.1, 9.2\]\] s"):
                call("repair", {"source": "take", "start": 5, "mask": {"box": [0, 0, 1, 1]}}, dry_run=True)
        with mock.patch.object(tools, "_stretches", return_value=[[4.9, 5.8]]):
            self.assertEqual(call("repair", {"source": "take", "start": 5, "mask": {"box": [0, 0, 1, 1]}},
                                  dry_run=True)["would"], "submit")

    def test_stretches_join_frames_less_than_a_second_apart(self):
        grid = torch.zeros(8, 2, 2, dtype=torch.bool)
        grid[[1, 2, 6]] = True
        masks = types.SimpleNamespace(grid_mask=lambda spec, source, src, cv: (grid, None))
        with mock.patch.object(client, "record", return_value={"canvas": [64, 64, 192]}), \
                mock.patch.object(tools, "_masks", return_value=(masks, None, None)), \
                mock.patch.object(tools, "_latent_times", return_value=[0, 1, 1.5, 2, 4, 6, 7, 8]):
            self.assertEqual(tools._stretches({"box": [0, 0, 1, 1]}, "take"), [[1, 1.5], [7, 7]])

    def test_which_becomes_the_kinds_points_and_is_recorded(self):
        entry = {"name": "gone", "kind": "remove", "time": [4.9, 5.8], "query": "hooded person",
                 "which": "the one nearest the car"}
        picked = [{"shot": [4.9, 5.8], "point": [0.1, 0.6, 5.3], "t": 5.3, "boxes": 3, "p_yes": [0.9, 0.1, 0.2]}]
        with mock.patch.object(tools, "_which", return_value=({**entry, "at": [[0.1, 0.6, 5.3]]}, picked)), \
                mock.patch.object(tools, "_object_check", return_value=({}, [])):
            res = call("branch", {"source": "take", "edits": [entry]}, dry_run=True)
        self.assertEqual(res["kinds"]["gone"]["which"], picked)
        self.assertEqual(res["kinds"]["gone"]["object"]["detector"]["near"], [0.1, 0.6, 5.3])
        with self.assertRaisesRegex(ToolError, "give which .* or at .*, not both"):
            call("branch", {"source": "take", "edits": [dict(entry, at=[0.1, 0.6, 5.3])]}, dry_run=True)


class EmptyPlace(unittest.TestCase):
    def test_a_place_is_empty_when_neither_the_object_nor_anything_new_is_seen_at_any_moment(self):

        pairs = [["b0.png", "a0.png"], ["b1.png", "a1.png"]]
        asked = []

        def judged(p):
            def group(rows):
                asked[:] = rows
                return p
            return group
        res = verify.check_place(judged([.01, .02, .1, .9, .2, .1, .8, .9, .6, .2, .3, .7]), "black cat", pairs)
        self.assertEqual((res["met"], res["p"]), (False, dict(still_there=.02, new_thing=.9, swapped=.2, empty=.8,
                                                              blurred=.6, clean=.3)))
        self.assertEqual((asked[0][0], asked[1][0], "Is the black cat, or any part of it" in asked[0][1]),
                         (pairs[0], pairs[1], True))
        self.assertAlmostEqual(res["score"], .3 + .8 - .02 - .9 - .2 - .6)
        empty = [0, 0, .1, .2, 0, 0, .9, .95, 1, 1, 0, 0]
        self.assertTrue(verify.check_place(judged(empty), "cat", pairs)["met"])
        for i, p in ((4, .95), (6, .06)):                   # another in its place; not empty at one moment
            seen = [*empty[:i], p, *empty[i + 1:]]
            self.assertFalse(verify.check_place(judged(seen), "red sneaker", pairs)["met"])
        self.assertIsNone(verify.check_place(judged([]), "cat", [])["met"])
        # a blur: called one and measured so, or called one where the place was only filled from what is round it
        smear = [*empty[:8], .9, 1, 0, 0]
        for sharp, filled, blurred in ((.3, False, True), (1.1, False, False), (1.1, True, True), (None, False, False)):
            res = verify.check_place(judged(smear), "cat", pairs, sharp, filled)
            self.assertEqual((res["blurred"], res["met"]), (blurred, not blurred))
        self.assertFalse(verify.check_place(judged([*empty[:8], .2, .1, 0, 0]), "cat", pairs, .3, True)["blurred"])

    def test_a_new_look_is_asked_of_its_own_words_and_beside_it_only_where_that_was_drawn(self):
        pairs, asked = [("a0", "b0"), ("a1", "b1")], []

        def judged(p):
            def group(rows):
                asked[:] = rows
                self.assertEqual(len(rows), len(p))
                return p
            return group
        fine = [.9, .8, .1, .2, .7, .6, .3, .1]             # is_there, old_left, natural, damage at both moments
        res = verify.check_change(judged(fine), "replace", "the sneaker", "a tan boot.", pairs)
        self.assertEqual((res["met"], res["p"], res["score"]),
                         (True, dict(is_there=.8, old_left=.2, natural=.6, damage=.3), .9))
        self.assertIn('"replace the sneaker with a tan boot". Does the second image show a tan boot where the sneaker '
                      "was? Answer yes or no.", asked[0][1])
        for i, p in ((1, .4), (2, .6)):                     # not there at one moment; a part of the old one left
            self.assertFalse(verify.check_change(judged([*fine[:i], p, *fine[i + 1:]]), "replace", "sneaker", "boot",
                                                 pairs)["met"])
        res = verify.check_change(judged([*fine, .1, .9]), "replace", "teapot", "kettle", pairs, beside=True)
        self.assertEqual((res["met"], res["p"]["added"], asked[-1][1].count("Apart from the kettle")), (False, .9, 1))
        for change, words in (("recolor", '"make the coat red"'), ("restyle", '"turn the coat into a red"')):
            low = verify.check_change(judged([.1, .2, .4, .3, 0, 0, .2, .3]), change, "his coat", "red", pairs, beside=True)
            self.assertEqual((low["met"], low["score"], words in asked[0][1]), (False, -.6, True))
            self.assertTrue(verify.check_change(judged(fine), change, "coat", "red", pairs)["met"])
            # Serious collateral damage (high damage, low naturalness) must never pass.
            damaged = verify.check_change(judged([.99, .99, .03, .04, 0., 0., .999, .99]), change, "T-shirt", "red", pairs)
            self.assertFalse(damaged["met"])
            # Unchanged / no-op edit (is_there=0, low old_left/damage) must never pass.
            unchanged = verify.check_change(judged([0., 0., .4, .3, 0., 0., 0., 0.]), change, "coat", "red", pairs)
            self.assertFalse(unchanged["met"])
        # Replace must also reject serious collateral damage.
        damaged_replace = verify.check_change(judged([.99, .99, .0, .0, .1, .1, .82, .8]), "replace", "cup", "bottle", pairs)
        self.assertFalse(damaged_replace["met"])
        self.assertIsNone(verify.check_change(judged([]), "replace", "cat", "dog", [])["met"])

    def test_a_new_object_goes_where_the_old_one_went(self):

        def moving(x, y=20, h=12, w=20, n=10):
            out = np.zeros((n, 60, 120), bool)
            for i in range(n):
                left = round(x[0] + (x[1] - x[0]) * i / (n - 1))
                out[i, y:y + h, left:left + w] = True
            return out
        old = moving((10, 60))
        self.assertTrue(verify.check_path(old, old)["met"])
        lower = verify.check_path(old, moving((14, 64), y=28, h=20))        # a taller one standing beside its place
        self.assertEqual((lower["met"], lower["kept"], lower["furthest"]), (True, 1., 0.))
        away = verify.check_path(old, moving((10, 100)))
        self.assertEqual((away["met"], away["furthest"] > .5), (False, True))
        gone = moving((10, 60))
        gone[6:] = False
        self.assertEqual((verify.check_path(old, gone)["met"], verify.check_path(gone, old)["met"]), (False, True))
        self.assertIsNone(verify.check_path(np.zeros_like(old), old)["met"])

    def test_beside_reports_tracked_outline_range_and_edit_footprint_across_scales(self):
        """Distinguish tracked outline share from actual edited pixel share at small nested and large scales."""
        h, w = 200, 300
        # Small nested object (~4% tracked outline, varying ~3%..4.5% across frames) with edit confined inside mask
        # vs legitimate large object (~42% tracked outline, clean edit).
        for boxes, expected_lo, expected_hi in (
            ([(60, 100, 90, 160), (60, 100, 96, 175), (60, 100, 100, 181)], 0.025, 0.05),
            ([(20, 30, 180, 186), (20, 30, 180, 190), (20, 30, 180, 192)], 0.40, 0.45),
        ):
            before = np.full((3, h, w, 3), 120, np.uint8)
            after = before.copy()
            where = np.zeros((3, h, w), bool)
            for i, (y0, x0, y1, x1) in enumerate(boxes):
                where[i, y0:y1, x0:x1] = True
                after[i, y0:y1, x0:x1] = (200, 40, 40)
            res = verify.beside(before, after, where, [0, 1, 2])
            self.assertEqual(res["changed_beside"], 0.0)
            self.assertEqual(res["changed_inside"], 1.0)
            self.assertTrue(expected_lo <= res["mask_share"] <= expected_hi, res)
            self.assertLessEqual(res["mask_range"][0], res["mask_share"])
            self.assertGreaterEqual(res["mask_range"][1], res["mask_share"])
            self.assertAlmostEqual(res["edit_share"], res["mask_share"], delta=0.005)
            edge = verify.outline_edge(where[0])
            self.assertTrue(edge.any() and edge.sum() < where[0].sum())


if __name__ == "__main__":
    unittest.main()
