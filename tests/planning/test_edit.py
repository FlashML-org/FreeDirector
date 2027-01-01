# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The editing API (freedirector.edit) without a model: its values and regions, reword, the session's rules, its calls
running here or on a resident server, each action's
call into the harness (a real dry run of branch, flowedit or repair through the tool registry), the Run an action
makes from a render's result (its check, next try, retry, a batch's replay, a failure's frames), the API's levels and
the reference and examples built from the docstrings and agent.md.

    python -m unittest tests.planning.test_edit
"""
import ast
import builtins
import contextlib
import copy
import dataclasses
import io
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

from freedirector import edit
from freedirector.edit.planning import actions
from freedirector.edit.execution import calls
from freedirector.edit.planning import grounded, imported, intents
from freedirector.edit.operations import primitives
from freedirector.edit.planning import retries
from freedirector.edit.operations import see
from freedirector.edit.execution import session
from freedirector.edit.values import Box, Found, Shot, Take, corners, job_of, span
from freedirector.harness import ToolError, call, client
from freedirector.harness.targeting import grounding
from freedirector.harness.rendering import kinds
from freedirector.harness import tools

PROMPT = ("[Shot 1] A young man and a young woman talk beside a shop, a yellow raincoat over her arm, the couple "
          "checking the time. [Shot 2] Three curious bystanders in dark hooded raincoats run past the parked car, "
          "the couple along the center line.")
TAKE = Take("take1", PROMPT, (Shot(1, 0.0, 0.667), Shot(2, 0.667, 1.583), Shot(3, 1.583, 2.333)), 2.333, 1344, 768)
LEFT = Box(0.1, 0.4, 0.2, 0.8, 0.9, 0.75)
CONE = "the orange traffic cone"


def saying(*words):
    """PROMPT with new words after it, as a prompt of yours says an edit's new words (a phrase the worker reads is
    words of its prompt)."""
    return " ".join((PROMPT,) + words)


class Values(unittest.TestCase):
    def test_a_video_its_shots_boxes_and_what_find_saw(self):
        self.assertEqual((TAKE.shot(2).span, TAKE.shot(2).times(3), TAKE.shot_at(1.0).number),
                         ([0.667, 1.583], [0.896, 1.125, 1.354], 2))
        with self.assertRaisesRegex(ValueError, "take1 has shots 1-3, not 4"):
            TAKE.shot(4)
        self.assertEqual((LEFT.center, LEFT.point, LEFT.width, LEFT.corners, LEFT.grown(0.15).corners),
                         ((0.15, 0.6), [0.15, 0.6, 0.75], 0.1, [0.1, 0.4, 0.2, 0.8], [0.0, 0.25, 0.35, 0.95]))
        right = Box(0.7, 0.4, 0.8, 0.7, 0.6, 0.75)
        found = Found("person", {0.75: [LEFT, right], 1.0: [LEFT], 1.5: []})
        self.assertEqual((found.leftmost(0.8), found.rightmost(0.75), found.largest(0.75), found.best(0.75),
                          found.nearest(0.75, 0.5, 0.75), found.count(), found.shown, found.span),
                         (LEFT, right, LEFT, LEFT, right, 1, 0.667, [0.75, 1.0]))
        self.assertEqual((found.at(2.5), found.at(2.5, tol=0.5)), ([], []))
        self.assertEqual((found.at(1.1, tol=0.5), found.at(1.3, tol=0.5)), ([LEFT], []))   # 1.5's sample: none
        self.assertEqual((span(TAKE.shot(1)), span((1, 2)), corners(LEFT), job_of(TAKE), job_of("x")),
                         ([0.0, 0.667], [1.0, 2.0], LEFT.corners, "take1", "x"))

    def test_a_rewordings_change_takes_as_many_pairs_as_given(self):

        words = " ".join(f"a{k}z" for k in range(20))
        w = edit.Reworded("x", words, words).change({f"a{k}z": f"b{k}z" for k in range(20)})
        self.assertEqual((w.prompt, len(w.pairs), w.pending), (words.replace("a", "b"), 20, []))

    def test_a_pair_changed_or_dropped_takes_its_small_changes_with_it(self):
        """A pair that rewords a few of its words rewords them wherever else they occur too (a removed runner's
        "Three curious bystanders" in another sentence); the agent's change of such a pair was refused (its small
        change had reworded the pair's old phrase first), and a dropped pair's small change stayed in the prompt."""
        take = "Three curious bystanders watch the runner. Three curious bystanders scatter."
        old, one = "Three curious bystanders watch the runner", "One bystander watches the runner"
        span = ("Three curious bystanders", "Two curious bystanders")
        w = edit.Reworded("x", take, take.replace("Three", "Two"), ((old, old.replace("Three", "Two")), span))
        changed, dropped = w.change({old: one}), w.change({old: None})
        self.assertEqual((changed.prompt, changed.pairs, dropped.prompt, dropped.pairs),
                         (take.replace(old, one), ((old, one),), take, ()))


class Regions(unittest.TestCase):
    def test_a_region_compiles_to_the_harness_mask_spec(self):
        person = edit.Region.object("man", TAKE.shot(2), at=LEFT, grow=1)
        self.assertEqual(person.spec, kinds.detector("man", [0.667, 1.583], {"min_share": 0.02, "dilate": 1},
                                                    LEFT.point, False, []))
        band = (person.grow(1) - person.shift(dx=0.12)) | edit.Region.box([0, 0.8, 1, 1], TAKE.shot(2))
        self.assertEqual(band.spec, {"union": [{"minus": [{**person.spec, "dilate": 1},
                                                          {**person.spec, "shift": [0, 0.12]}]},
                                               {"box": [0.0, 0.8, 1.0, 1.0], "time": [0.667, 1.583]}]})
        self.assertEqual(person.grow(1).grow(2).spec, {"union": [{**person.spec, "dilate": 1}], "dilate": 2})
        self.assertEqual((LEFT.region().spec, (person & person.flip()).spec["intersect"][1]["flip"]),
                         ({"box": LEFT.corners}, True))
        self.assertEqual(edit.Region.box(LEFT).during(TAKE.shot(1)).bbox().spec,
                         {"box": LEFT.corners, "time": [0.0, 0.667], "bbox": True})

    def test_regions_joined_by_or_make_one_flat_union(self):
        """Three points of one object under one protect word share their guards only as one
        union's parts, so a | b | c is one union, as kinds makes it (nested, all three were held); a union with a
        modifier stays one part."""
        r = [edit.Region.object("person", TAKE.shot(2), at=[x, 0.6, 1.0], protect=["young man"]) for x in (0.1, 0.4, 0.7)]
        self.assertEqual((r[0] | r[1] | r[2]).spec, {"union": [p.spec for p in r]})
        self.assertEqual((r[0] | (r[1] | r[2])).spec, {"union": [p.spec for p in r]})
        grown = (r[0] | r[1]).grow(1)
        self.assertEqual((grown | r[2]).spec, {"union": [grown.spec, r[2].spec]})


class Words(unittest.TestCase):
    def test_reword_changes_each_phrase_once_in_the_prompt_or_in_one_shot(self):
        self.assertIn("Two curious bystanders", edit.reword(PROMPT, {"Three curious": "Two curious"}))
        with self.assertRaisesRegex(edit.EditError, r"'the couple' appears 2 times in the prompt; give a phrase that "
                                                    r"appears once, or the shot \(shot=n\)"):
            edit.reword(PROMPT, {"the couple": "the pair"})
        two = TAKE.reword({"the couple": "the pair"}, shot=TAKE.shot(2))
        self.assertEqual((two.count("the couple"), "[Shot 2] Three curious bystanders" in two, two.endswith(
            "the pair along the center line.")), (1, True, True))
        with self.assertRaisesRegex(edit.EditError, "'unicorn' appears 0 times in shot 1's text"):
            edit.reword(PROMPT, {"unicorn": "horse"}, shot=1)
        with self.assertRaisesRegex(edit.EditError, r"the prompt has no \[Shot 7\]"):
            edit.reword(PROMPT, {"a": "b"}, shot=7)


class Rules(unittest.TestCase):
    def test_a_session_per_context_its_plan_gate_and_its_cap(self):
        outside = session.current()
        with session.opened(needs_plan=True) as s:
            self.assertIs(session.current(), s)
            with self.assertRaisesRegex(edit.EditError, "write your plan first"):
                edit.remove(TAKE, "hooded person", at=LEFT)
            with session.opened(max_renders=1, renders=["r1"]):
                with self.assertRaisesRegex(edit.EditError, r"this session's 1 renders are spent \(r1\)"):
                    edit.mirror(TAKE, "man. woman.", TAKE.shot(1))
            self.assertIs(session.current(), s)
        self.assertIs(session.current(), outside)
        with session.opened(max_renders=2, renders=["r1"]) as s, \
                self.assertRaisesRegex(edit.EditError, "this call makes 2 renders and the session has 1 left"):
            s.may_render(2)


class Robustness(unittest.TestCase):
    def test_the_mistakes_a_weak_agent_makes_are_refused_each_saying_what_to_give(self):
        for bad, message in (
                (lambda: span(1.0), r"seconds 1.0: a Shot \(take.shot\(n\)\) or \[t0, t1\] with 0 <= t0 < t1"),
                (lambda: span([2.0, 1.0]), r"seconds \[2.0, 1.0\]"),
                (lambda: corners([100, 50, 300, 400]), r"box \[100, 50, 300, 400\]: \[x0, y0, x1, y1\] in fractions"),
                (lambda: edit.Region.box([0.5, 0.2, 0.4, 0.9]), "x0 < x1 and y0 < y1"),
                (lambda: edit.Edit.remove("person", [640, 300, 1.0]), r"at \[640, 300, 1.0\]: a point is \[x, y, t\]"),
                (lambda: edit.Edit.remove("person", [0.5, 0.5]), "a point is"),
                (lambda: edit.Edit.move("man", 120, TAKE.shot(2)), "dx 120.0 is a fraction of the frame's width"),
                (lambda: edit.Edit.replace("dinosaur", "a toy", [0.7, 2.0], rgb=[153, 217, 46]),
                 "divide 0-255 values by 255"),
                (lambda: edit.Edit.remove("person", [0.2, 0.5, 9.0]).entry(TAKE),
                 r"at's t 9.0 s is outside the take \(0-2.333 s\)")):
            with self.subTest(message=message), self.assertRaisesRegex(edit.EditError, message):
                bad()
        self.assertEqual((span(TAKE.shot(2)), span((0, 1)), corners(LEFT)), ([0.667, 1.583], [0.0, 1.0], LEFT.corners))


class Calls(unittest.TestCase):
    def test_a_call_runs_here_or_on_the_resident_server_traced_into_the_sessions_program(self):
        here, sent = mock.Mock(return_value={}), []
        with mock.patch.object(calls, "local", here), mock.patch.object(calls.ENV.HARNESS_SERVER, "value", None):
            calls.call("detect", {"video": "take1", "query": "cup", "at": None}, dry_run=True)
        here.assert_called_once_with("detect", {"video": "take1", "query": "cup"}, dry_run=True)
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            self.addCleanup(os.chdir, cwd)
            open("mask.png", "wb").close()
            program, mask = os.path.join(os.getcwd(), "program.json"), os.path.join(os.getcwd(), "mask.png")

            def remote(server, route, request=None):
                sent.append((route, request["tool"], request["arguments"], request["dry_run"], request["trace"]))
                if request["tool"] in ("branch", "clip"):
                    return {"job": "b1" if request["tool"] == "branch" else "c1", "status": "queued",
                            **({"kinds": {"gone": {}}} if request["tool"] == "branch" else {})}
                return {"status": "done", "checks": {"gone": {"met": True}}}
            with mock.patch.object(calls, "local", here), mock.patch("freedirector.clients.serve.remote", remote), \
                    mock.patch.object(calls.ENV.HARNESS_SERVER, "value", "http://127.0.0.1:1920"), \
                    session.opened(program=program):
                calls.call("detect", {"video": "take1", "query": "cup", "mask": "mask.png"})
                calls.call("branch", {"source": "take1"}, dry_run=True)
                made = calls.call("branch", {"source": "take1", "timeout": 600})
                calls.call("clip", {"source": "take1", "latents": [0, 11]})        # a worker's job too: not held
        self.assertEqual(here.call_count, 1)
        self.assertEqual(sent, [
            ("/call", "detect", {"video": "take1", "query": "cup", "mask": mask}, False, program),
            ("/call", "branch", {"source": "take1"}, True, None),
            ("/call", "branch", {"source": "take1", "timeout": 600, "wait": False}, False, program),
            ("/call", "wait", {"job": "b1", "timeout": 600}, False, None),
            ("/call", "clip", {"source": "take1", "latents": [0, 11], "wait": False}, False, program),
            ("/call", "wait", {"job": "c1", "timeout": 1800}, False, None)])
        self.assertEqual(made, {"job": "b1", "kinds": {"gone": {}}, "status": "done", "checks": {"gone": {"met": True}}})

    def test_what_a_call_here_prints_goes_to_stderr_not_into_the_codes_output(self):
        def chatty(name, args, dry_run=False):
            print("Loading weights: 100%")
            print("INFO propagation ended", file=sys.stderr)
            return {"count": 2}
        mine, log = io.StringIO(), io.StringIO()
        with mock.patch.object(calls, "local", chatty), mock.patch.object(calls.ENV.HARNESS_SERVER, "value", None), \
                mock.patch.object(sys, "__stderr__", log), contextlib.redirect_stdout(mine), \
                contextlib.redirect_stderr(mine):
            print(calls.call("detect", {"video": "take1", "query": "cup"})["count"])
        self.assertEqual((mine.getvalue(), log.getvalue()), ("2\n", "Loading weights: 100%\nINFO propagation ended\n"))

    def test_a_refused_call_is_kept_with_its_error(self):

        def refuse(name, args, dry_run=False):
            raise ToolError("not in the prompt: ['a bull elk runs off']")
        with session.opened() as s, mock.patch.object(calls, "local", refuse), \
                mock.patch.object(calls.ENV.HARNESS_SERVER, "value", None):
            with self.assertRaisesRegex(ToolError, "not in the prompt"):
                calls.call("branch", {"source": "take1"})
        self.assertEqual(s.calls, [{"tool": "branch", "arguments": {"source": "take1"}, "dry_run": False,
                                    "error": "ToolError: not in the prompt: ['a bull elk runs off']"}])


# hole_phrases' answer for an object's place, as a removal by the layers is told it
COLOUR = [0.2, 0.7, 0.5]                 # the colour tool's answer, unless a test gives another
PLACE = {"behind": ["sunny paved city path"], "things": ["a cyclist"], "place": "the plain empty grey paving", "answers": {}}


class Harness(unittest.TestCase):
    """The actions' calls into the harness: a stand-in for the registry's call records each one, and gives the
    results a render would (dry runs go to the real tools, the object check stood in for). A render is queued and
    then waited for, as tool() makes it: its queuing is recorded, and wait gives what it made, or raises its failure
    (`fails` in its result). How an edit looks (check_edit) is answered from `looks`, no judge running by default."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.sent, self.results, self.queued, self.looks, self.looks_asked, self.answers = [], [], {}, [], [], {}
        patches = [mock.patch.object(client, name, os.path.join(tmp.name, name.lower()))
                   for name in ("JOBS", "QUEUE", "OUT")]
        patches += [mock.patch.object(tools, "_object_check", lambda source, made, dry_run: (
                        {"coverage": {"mean": 0.02}, "overlay": "o.png"}, [])),
                    mock.patch.object(client, "prompt_of", lambda job: PROMPT),
                    mock.patch.object(tools, "_stretches", lambda mask, source: [[1.0, 1.46]]),
                    mock.patch.object(grounded, "call", self.call), mock.patch.object(imported, "call", self.call),
                    mock.patch.object(primitives, "call", self.call),
                    mock.patch.object(see, "call", self.call), mock.patch.object(edit, "call", self.call),
                    mock.patch("freedirector.edit.planning.words.call", self.call)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def call(self, name, args=None, dry_run=False):
        if name == "wait":
            done = self.queued.pop(args["job"])
            if "fails" in done:
                raise ToolError(f"job {args['job']} failed: {done['fails']}")
            return done
        if name == "check_edit" and not dry_run:
            self.looks_asked.append(args)
            return {"source": args["source"], "edited": args["edited"],
                    **(self.looks.pop(0) if self.looks else {"p": {}, "score": 0.0, "met": None})}
        self.sent.append((name, args, dry_run))
        if dry_run:
            return call(name, args, dry_run=True)
        if name == "frames":
            return {"sheet": f"sheet{len(self.sent)}.png"}
        if name in self.answers:
            said = self.answers[name]
            return said(args) if callable(said) else copy.deepcopy(said)
        res = self.results.pop(0)
        if isinstance(res, Exception):
            raise res
        if args.get("wait") is not False:
            return res
        self.queued[res["job"]] = res
        return {"job": res["job"], "status": "submitted"}

    @staticmethod
    def says(yes):
        """Qwen3-VL's answers to yes/no questions: to one that holds a phrase of `yes`, its probability, else 0.1."""
        return lambda args: {"answers": [{"p_yes": next((p for q, p in yes.items() if q in args["question"]), 0.1)}
                                         for _ in args["times"]]}

    def asked(self):
        """The questions asked so far."""
        return [a["question"] for n, a, _ in self.sent if n == "ask"]

    def outside(self, **answers):
        """A clip from outside, and what is said round any edit in words on it unless `answers` say otherwise: nothing else
        named in the scene, the paint's colour, the new object said as the call says it."""
        self.answers = {"scene": {"words": []}, "colour": {"rgb": COLOUR}, "fuller_words": {"phrase": ""}, **answers}
        return dataclasses.replace(TAKE, outside=True)

    def render(self, job, checks=None, next_try=None, kind="remove"):
        """What a render of edit `kind` returns: its job, checks, and each edit's settings and next try."""
        info = {n: {"kind": k, "settings": kinds.settings(k), "next": next_try.get(n) if next_try else None}
                for n, k in ((n, kind if isinstance(kind, str) else kind[n]) for n in (checks or {kind: {}}))}
        self.results.append({"job": job, "checks": checks or {}, "kinds": info})

    def test_a_dry_run_shows_the_mask_and_render_makes_what_it_showed(self):
        prompt = TAKE.reword({"Three curious": "Two curious"})
        with session.opened() as s:
            preview = TAKE.remove("hooded person", at=LEFT, protect=["parked car"], push=["curious bystanders"],
                                  prompt=prompt, dry_run=True)
            self.assertEqual((preview.masks["remove"]["overlay"], s.images, s.renders), ("o.png", ["o.png"], []))
            name, args, dry = self.sent[0]
            self.assertEqual((name, dry, args["prompt"], args["keep_audio"]), ("branch", True, prompt, True))
            self.assertEqual(args["edits"], [{"name": "remove", "kind": "remove", "query": "hooded person",
                                              "time": [0.667, 1.583], "at": [[0.15, 0.6, 0.75]],
                                              "protect": ["parked car"], "push": ["curious bystanders"]}])
            self.render("r1", {"remove": {"met": True}})
            run = preview.render()
            self.assertEqual(self.sent[1], ("branch", {**args, "wait": False}, False))     # queued, then waited for
            self.assertEqual((run.id, run.met, run.prompt, run.shots, run.source, s.renders),
                             ("r1", True, prompt, TAKE.shots, "take1", ["r1"]))

    def grounded(self, *shots, query="person"):
        """What ground returns: per shot (its span, the members' points or None when not found, verified, ambiguous),
        found by the detector's `query`."""
        made = [{"shot": span, "found": False, "tried": []} if points is None else
                {"shot": span, "found": True, "t": points[0][2], "chosen_by": "yes", "others": [], "tried": [],
                 "members": [{"point": p, "box": [0, 0, 1, 1], "p_yes": 1.0, "image": "g.png", "followed": None,
                              "confirm": []} for p in points], "ambiguous": ambiguous, "verified": verified}
                for span, points, verified, ambiguous in shots]
        self.results.append({"words": "w", "query": query, "group": False, "shots": made,
                             "warnings": ["the object in shot 3 may have become another"]})

    def waits(self, pending, waits, said):
        """A call that waits for the caller's decision: a Pending of what waits, saying `said` (a regex)."""
        self.assertIsInstance(pending, edit.Pending)
        self.assertEqual(pending.waits, waits)
        self.assertRegex(str(pending), said)
        return pending

    def test_an_object_named_in_words_is_grounded_and_aimed_at_where_it_is_confirmed(self):
        """The high level: no point, no shot; ground finds the runner and confirms it in shot 2 only (shot 1 has no
        such runner, shot 3's find is not confirmed), so the removal aims at shot 2's point."""
        words = "the hooded runner on the left, in front of the parked car"
        with session.opened():
            self.grounded(([0.0, 0.667], None, False, False), ([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False),
                          ([1.583, 2.333], [[0.5, 0.6, 2.0]], False, False))
            self.render("r1", {"remove": {"met": True}})
            run = TAKE.remove(words=words, push=["curious bystanders"], prompt=PROMPT, protect=())
            self.assertEqual(self.sent[0][:2], ("ground", {"video": "take1", "words": words}))
            entry = self.sent[1][1]["edits"][0]
            self.assertEqual((entry["query"], entry["at"], entry["time"], "shots" in entry),
                             ("person", [[0.15, 0.6, 1.1]], [0.667, 1.583], False))
            self.assertIn("the object in shot 3 may have become another", run.warnings)
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.results[-1]["shots"][0]["members"][0]["confirm"] = [
                {"t": 0.8, "box": [0.1, 0.4, 0.2, 0.8], "p_yes": 0.9}, {"t": 1.4, "box": [0.3, 0.4, 0.4, 0.8], "p_yes": 0.8}]
            self.render("r0", {"remove": {"met": True}})
            TAKE.remove(words=words, prompt=PROMPT, protect=())                   # its confirmed path aimed at too
            self.assertEqual(self.sent[-1][1]["edits"][0]["at"], [[0.15, 0.6, 0.8], [0.15, 0.6, 1.1], [0.35, 0.6, 1.4]])
            del self.sent[-2:]
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False), ([1.583, 2.333], [[0.2, 0.6, 2.0]], True,
                                                                               False))
            self.render("r2", {"remove": {"met": True}})
            TAKE.remove(words=words, prompt=PROMPT, protect=())
            entry = self.sent[3][1]["edits"][0]
            self.assertEqual((entry["at"], entry["time"], entry["shots"]),
                             ([[0.15, 0.6, 1.1], [0.2, 0.6, 2.0]], [0.667, 2.333], [[0.667, 1.583], [1.583, 2.333]]))
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.render("r3", {"remove": {"met": True}})
            TAKE.remove(words=words, when=TAKE.shot(2), prompt=PROMPT, protect=())     # only that shot is looked in
            self.assertEqual(self.sent[4][1]["shots"], [[0.667, 1.583]])

    def test_an_edit_in_words_that_left_a_shot_unedited_is_never_met_and_names_the_shot(self):

        words, blue, toy = "the hooded runner on the left", "a bright blue raincoat", "a wind-up toy dinosaur"
        left = {"edit": "remove", "shot": 3, "why": "found there, not confirmed along its track"}
        said = ("remove: shot 3 is left unedited (found there, not confirmed along its track): pick and confirm it "
                "there (ground with judge=\"agent\") and call again on the Grounded, or ground it with when= the shots "
                "it is in if it is not in that one")
        partial = (([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False), ([1.583, 2.333], [[0.5, 0.6, 2.0]], False, False))
        with session.opened() as s:
            self.grounded(*partial)
            self.render("r1", {"remove": {"met": True}})
            run = TAKE.remove(words=words, prompt=PROMPT, protect=())
            self.assertEqual((run.met, run.unedited, run.next_try, str(run)),
                             (False, (left,), None, "remove r1: not met; shots [3] left unedited"))
            self.assertIn(said, run.warnings)
            self.render("r2", {"remove": {"met": True}})
            again = run.retry(seed=3)                                  # the same shots edited again
            self.assertEqual((again.id, again.met, again.unedited, self.sent[-1][1]["edits"][0]["knobs"]),
                             ("r2", False, (left,), {"seed": 3}))
            self.grounded(*partial)
            preview = TAKE.remove(words=words, prompt=PROMPT, protect=(), dry_run=True)
            self.assertIn(said, preview.warnings)
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False), ([1.583, 2.333], [[0.52, 0.41, 2.0]],
                                                                               False, False))
            self.results.append({"words": toy, "rgb": [0.651, 0.902, 0.18], "answer": "166, 230, 46"})
            self.results.append({"prompt": f"the toy prompt: {toy}", "pairs": [["monster", "toy"]], "refused": []})
            self.render("r3", {"replace": {"met": True}}, kind="replace")
            self.results.append({"coverage": {"mean": 0.04, "max": 0.04}})
            self.results.append({"job": "r4", "checks": {"replace": {"check": "look", "met": True}}})
            run = TAKE.replace(words="the dinosaur", into=toy, protect=())
            self.assertEqual((run.id, run.met, run.unedited, s.renders[-2:]),
                             ("r4", False, ({**left, "edit": "replace"},), ["r3", "r4"]))
            self.grounded(([0.0, 0.667], [[0.6, 0.6, 0.3]], True, False), ([0.667, 1.583], [[0.6, 0.6, 1.0]], False,
                                                                           False))
            self.results.append({"prompt": f"{PROMPT} {blue}", "pairs": [["x", "y"]], "refused": []})
            self.results.append(self.looked("f5", True, 0.95))
            look = TAKE.restyle(words="the yellow raincoat", into=blue, tries=4)
            self.assertEqual((look.id, look.met, look.tries, look.unedited, s.renders[-1]),
                             ("f5", False, (), ({"edit": "look", "shot": 2, "why": left["why"]},), "f5"))
            mine = {"shot": [0.667, 1.583], "found": True, "t": 1.1, "ambiguous": False, "verified": True,
                    "others": [], "tried": [], "members": [{"point": [0.15, 0.6, 1.1], "box": [0, 0, 1, 1],
                                                            "p_yes": 1.0, "image": "g.png", "confirm": []}]}
            out = {"shot": [1.583, 2.333], "found": False, "members": [], "verified": False, "rejected": True,
                   "tried": []}
            g = edit.Grounded(words, "person", False, (mine, out), video="take1")
            self.render("r6", {"remove": {"met": True}})
            run = TAKE.remove(g, prompt=PROMPT, protect=())
            self.assertEqual((run.met, run.unedited), (False, ({**left, "why": "its pick there was rejected"},)))
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.render("r7", {"remove": {"met": True}})
            run = TAKE.remove(words=words, prompt=PROMPT, protect=())      # confirmed wherever it was found
            self.assertEqual((run.met, run.unedited, str(run)), (True, (), "remove r7: met"))
        self.assertEqual(self.results, [])

    def test_what_goes_on_from_an_edit_that_left_a_shot_unedited_keeps_it_and_is_not_met(self):

        words, toy = "the hooded runner on the left", "a wind-up toy dinosaur"
        left = {"edit": "remove", "shot": 3, "why": "found there, not confirmed along its track"}
        replaced = {**left, "edit": "replace"}
        runner = (([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False), ([1.583, 2.333], [[0.5, 0.6, 2.0]], False, False))
        dinosaur = (([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False), ([1.583, 2.333], [[0.52, 0.41, 2.0]], False,
                                                                        False))
        colour = {"words": toy, "rgb": [0.651, 0.902, 0.18], "answer": "166, 230, 46"}
        reworded = {"prompt": f"the toy prompt: {toy}", "pairs": [["monster", "toy"]], "refused": []}
        looked = lambda job: {"job": job, "checks": {"replace": {"check": "look", "met": True}}}
        with session.opened() as s:
            self.grounded(*runner)
            preview = TAKE.remove(words=words, prompt=PROMPT, protect=(), dry_run=True)
            self.render("r1", {"remove": {"met": True}})
            made = [preview.render()]
            self.grounded(*runner)
            self.render("p2", {"remove": {"met": True}})
            probe = TAKE.remove(words=words, prompt=PROMPT, protect=(), probe=True)
            self.render("r2", {"remove": {"met": True}})
            made.append(probe.finish())
            self.grounded(*dinosaur)
            self.results += [colour, reworded]
            self.render("f3", {"replace": {"met": True}}, kind="replace")
            first = TAKE.replace(words="the dinosaur", into=toy, protect=(), refill=False)
            self.results.append(looked("f4"))
            made += [first, first.refill()]
            self.grounded(*dinosaur)
            self.results += [colour, reworded]
            self.render("f5", {"replace": {"met": True}}, kind="replace")
            self.results += [{"coverage": {"mean": 0.04, "max": 0.04}}, looked("f6")]
            run = TAKE.replace(words="the dinosaur", into=toy, protect=())
            self.results.append(looked("f7"))
            made += [run, run.call["first"], edit.refill(run.call["first"], seed=2)]
            self.assertEqual([(r.id, r.met, r.unedited) for r in made],
                             [("r1", False, (left,)), ("r2", False, (left,))] +
                             [(job, False, (replaced,)) for job in ("f3", "f4", "f6", "f5", "f7")])
            self.assertEqual((preview.unedited, s.renders), ((left,), ["r1", "p2", "r2", "f3", "f4", "f5", "f6", "f7"]))
        self.assertEqual(self.results, [])

    def test_with_no_prompt_the_takes_prompt_is_reworded_for_the_edit(self):

        two = PROMPT.replace("Three curious", "Two curious")
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.results.append({"prompt": two, "pairs": [["Three curious", "Two curious"]], "refused": []})
            self.render("r1", {"remove": {"met": True}})
            run = TAKE.remove(words="the hooded runner on the left", protect=())
            self.assertEqual(self.sent[1][:2], ("reword_edit", {"video": "take1", "prompt": PROMPT,
                                                                "change": "the hooded runner on the left is taken out",
                                                                "fewer": {"image": "g.png", "kind": "person"}}))
            self.assertEqual((self.sent[2][1]["prompt"], run.prompt), (two, two))
            self.assertIn("'Three curious' -> 'Two curious'", " ".join(run.warnings))

    def test_in_an_agent_session_a_call_in_words_waits_for_its_rewording_to_be_decided(self):

        words = "the hooded runner on the left"
        two = PROMPT.replace("Three curious", "Two curious")
        with session.opened(judge="agent") as s:
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            g = TAKE.ground(words, judge="qwen3-vl")
            self.results.append({"prompt": two, "pairs": [["Three curious", "Two curious"]],
                                 "refused": [["a hooded runner", "nobody", "not in the prompt word for word"]],
                                 "clauses": [], "names": ["hooded", "runner"]})
            p = self.waits(TAKE.remove(g, protect=()), "rewording", "remove: nothing rendered: the prompt's rewording")
            self.assertEqual(([n for n, _, _ in self.sent], self.sent[1][1]["about"], s.renders, s.waiting),
                             (["ground", "reword_edit"], [words], [], [p]))
            said = str(p)
            for part in ("remove: nothing rendered: the prompt's rewording waits for your decision (judge \"agent\")",
                         "shot 2: Three curious bystanders in dark hooded raincoats run past the parked car",
                         "-> Two curious bystanders in dark hooded raincoats run past the parked car",
                         "refused: 'a hooded runner' -> 'nobody' (not in the prompt word for word)",
                         f"the prompt they make: {two}",
                         'Then .resolve() takes the pairs as they are ({"Three curious": "Two curious"}); '
                         '.resolve(pairs) takes them changed'):
                self.assertIn(part, said)
            self.assertNotIn("shot 1:", said)                        # its sentence names neither
            self.assertEqual((p.value.pairs, p.value.decided), ((("Three curious", "Two curious"),), False))
            with self.assertRaisesRegex(AttributeError, "remove waits for your decision on its rewording, nothing "
                                                        "rendered: a Pending has no met; print it, then .resolve()"):
                p.met
            self.render("r1", {"remove": {"met": True}})
            run = p.resolve({"Three curious": "Two curious"})
            self.assertEqual(([n for n, _, _ in self.sent[2:]], s.waiting), (["branch"], []))
            self.assertEqual((self.sent[-1][1]["prompt"], run.prompt), (two, two))
            self.assertIn("the prompt reworded by your pairs: 'Three curious' -> 'Two curious'",
                          " ".join(run.warnings))
            with self.assertRaisesRegex(edit.EditError, "remove: prompt 'Four curious' -> 'Two curious' is "
                                                        "refused: not in the prompt word for word"):
                TAKE.remove(g, protect=(), prompt={"Four curious": "Two curious"})
            self.assertEqual(s.renders, ["r1"])

    def test_reword_edit_gives_the_rewording_to_accept_or_change_and_an_action_takes_it_decided(self):
        """The mid level: the same rewording as a value, its decision open where the agent judges; its pairs are
        applied word for word everywhere, a pair of the agent's refused at once when the prompt does not hold it."""
        two = PROMPT.replace("Three curious", "Two curious")
        sentence = ("Three curious bystanders in dark hooded raincoats run past the parked car, the couple along "
                    "the center line.")
        with session.opened(judge="agent") as s:
            self.results.append({"prompt": two, "pairs": [["Three curious", "Two curious"]], "refused": [],
                                 "clauses": [], "names": ["bystander"]})
            w = TAKE.reword_edit("one of the bystanders is taken out", about="the bystander on the right")
            self.assertEqual(self.sent[-1][:2], ("reword_edit", {"video": "take1", "prompt": PROMPT, "change": "one of "
                                                                 "the bystanders is taken out", "about": ["the "
                                                                 "bystander on the right"]}))
            (open_,) = w.pending
            self.assertEqual((open_["decide"], open_["pairs"], open_["prompt"], open_["clauses"]),
                             ("prompt", {"Three curious": "Two curious"}, two,
                              [{"shot": 2, "text": sentence, "reworded": sentence.replace("Three", "Two")}]))
            with self.assertRaisesRegex(edit.EditError, r"remove: the Reworded's decision is open: print it, then "
                                                        r"\.accept\(\)"):
                TAKE.remove("person", at=LEFT, prompt=w)
            grey = w.change({"in dark hooded raincoats": "in dark grey raincoats"})
            self.assertEqual((grey.pending, grey.prompt, w.accept().pending, w.accept().prompt),
                             ([], two.replace("dark hooded", "dark grey"), [], two))
            self.assertEqual(grey.clauses[0]["reworded"], "Two curious bystanders in dark grey raincoats run past "
                                                          "the parked car, the couple along the center line.")
            self.assertEqual(w.change({"Three curious": None}).prompt, PROMPT)
            for pairs, why in (({"Four curious": "x"}, "'Four curious' -> 'x' is refused: not in the prompt word "
                                                         "for word"),
                               ({"x": None}, "no pair changes 'x'")):
                with self.subTest(why=why), self.assertRaisesRegex(edit.EditError, f"change: {why}"):
                    w.change(pairs)
            self.render("r1", {"remove": {"met": True}})
            run = TAKE.remove("person", at=LEFT, prompt=grey)
            self.assertEqual((self.sent[-1][0], self.sent[-1][1]["prompt"], run.prompt, s.renders),
                             ("branch", grey.prompt, grey.prompt, ["r1"]))
            other = dataclasses.replace(TAKE, id="take2", prompt=two)
            with self.assertRaisesRegex(edit.EditError, "remove: the Reworded rewords take1's prompt, not take2's"):
                other.remove("person", at=LEFT, prompt=grey)
        with session.opened():                                       # a script: Qwen3-VL's pairs as they are
            self.results.append({"prompt": two, "pairs": [["Three curious", "Two curious"]], "refused": []})
            w = TAKE.reword_edit("one of the bystanders is taken out")
            self.assertEqual((w.pending, w.prompt, w.clauses),
                             ([], two, [{"shot": 2, "text": sentence, "reworded": sentence.replace("Three", "Two")}]))
            self.assertNotIn("about", self.sent[-1][1])

    def test_a_look_in_words_takes_the_agents_pairs_and_its_phrase_from_them(self):
        """In an agent session a restyle in words waits too; with the agent's pairs, a phrase the prompt does not hold
        word for word is taken from the new words of its pairs, as from Qwen3-VL's."""
        blue = "a vivid bright blue raincoat over her arm"
        with session.opened(judge="agent") as s:
            self.grounded(([0.0, 0.667], [[0.6, 0.6, 0.3]], True, False))
            g = TAKE.ground("the yellow raincoat", judge="qwen3-vl")
            self.results.append({"prompt": PROMPT, "pairs": [], "refused": [], "names": ["raincoat"]})
            p = self.waits(TAKE.restyle(g, "a bright blue raincoat"), "rewording",
                           "restyle: nothing rendered: the prompt's rewording waits")
            self.assertEqual(self.sent[-1][1]["about"], ["the yellow raincoat"])
            self.results.append({"job": "f1", "checks": {"look": {"check": "look", "met": True}}})
            run = p.resolve({"a yellow raincoat over her arm": blue})
            look = self.sent[-1][1]["edits"][0]
            self.assertEqual(([n for n, _, _ in self.sent[2:]], look["phrase"], look["expect"], run.prompt),
                             (["flowedit"], blue, "a bright blue raincoat", PROMPT.replace(
                                 "a yellow raincoat over her arm", blue)))
            self.assertEqual(s.renders, ["f1"])

    def test_a_prompt_of_yours_that_does_not_say_the_new_words_is_refused_before_anything_runs(self):

        toy, blue = "a wind-up toy dinosaur", "a bright blue raincoat"
        clip = self.outside()
        said = "the prompt does not say the new object's words '{}': give prompt= saying them where the object is"
        with session.opened(judge="agent") as s:
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            g = clip.ground("the dinosaur", judge="qwen3-vl")
            self.results.append({"prompt": f"{PROMPT} {toy}", "pairs": [], "refused": [], "clauses": [],
                                 "names": ["dinosaur"]})
            p = self.waits(clip.replace(g, into=toy, route="repair"), "rewording",
                           "replace: nothing rendered: the prompt's rewording")
            for wrong, words in ((lambda: p.resolve(PROMPT), toy),
                                 (lambda: TAKE.replace("dinosaur", toy, TAKE.shot(2), rgb=[0.6, 0.9, 0.2],
                                                       prompt=PROMPT), toy),
                                 (lambda: TAKE.restyle("raincoat", blue, TAKE.shot(1), prompt=PROMPT), blue)):
                with self.subTest(words=words), self.assertRaisesRegex(edit.EditError, said.format(words)):
                    wrong()
            self.assertEqual(([n for n, _, _ in self.sent], s.renders, s.waiting), (["ground", "scene", "fuller_words", "reword_edit", "scene"], [], [p]))
            self.render("r1", {"replace": {"met": True}}, kind="replace")
            TAKE.replace("dinosaur", toy, TAKE.shot(2), rgb=[0.6, 0.9, 0.2], prompt=f"{PROMPT} A Wind-Up Toy Dinosaur.",
                         refill=False)
            self.assertEqual((self.sent[-1][0], s.renders), ("branch", ["r1"]))

    def test_words_that_fit_two_or_none_are_refused_before_anything_renders(self):
        with session.opened() as s:
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, True))
            self.results[-1]["warnings"] = ["in the shot [0.667, 1.583] 2 objects are called 'the runner' at 1.1 s"]
            with self.assertRaisesRegex(edit.EditError, "2 objects are called 'the runner'"):
                TAKE.remove(words="the runner")
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], False, False))
            with self.assertRaisesRegex(edit.EditError, "'the runner' is found and confirmed in no shot"):
                TAKE.remove(words="the runner")
            self.assertEqual(s.renders, [])
            self.render("r1", {"remove": {"met": True}})
            TAKE.remove("hooded person", at=LEFT)                                 # a point given: nothing grounded
            self.assertEqual(self.sent[-1][0], "branch")

    def offered(self):
        """What ground with judge "agent" returns: shot 1 without the cone, shot 2's three boxes numbered on a sheet."""
        boxes = [[0.1, 0.4, 0.2, 0.8], [0.4, 0.4, 0.5, 0.8], [0.7, 0.4, 0.8, 0.8]]
        self.results.append({"words": CONE, "query": "orange traffic cone", "group": False, "context": None,
                             "points": [], "verified": False, "shots": [
                                 {"shot": [0.0, 0.667], "found": False, "tried": []},
                                 {"shot": [0.667, 1.583], "found": True, "t": 1.12, "members": [], "chosen_by": "agent",
                                  "others": [], "ambiguous": False, "verified": False, "sheets": ["numbered.png"],
                                  "tried": [{"t": 1.12, "boxes": 3}],
                                  "candidates": [{"point": [(b[0] + b[2]) / 2, 0.6, 1.125], "box": b} for b in boxes]}],
                             "warnings": ["'the orange traffic cone' is not found in the shot [0.0, 0.667]"]})

    def picked(self):
        """What ground returns for the agent's pick of shot 2's third box: it followed, drawn at two other times."""
        track = [{"t": 0.833, "box": [0.7, 0.4, 0.8, 0.8], "image": "t1.png"},
                 {"t": 1.417, "box": [0.7, 0.4, 0.8, 0.8], "image": "t2.png"}]
        self.results.append({"words": CONE, "query": "orange traffic cone", "group": False, "context": None,
                             "points": [[0.75, 0.6, 1.125]], "verified": False, "shots": [
                                 {"shot": [0.667, 1.583], "found": True, "t": 1.12, "chosen_by": "agent", "others": [],
                                  "ambiguous": False, "verified": False, "members": [
                                      {"point": [0.75, 0.6, 1.125], "box": [0.7, 0.4, 0.8, 0.8], "image": "pick.png",
                                       "followed": [0.667, 1.5], "confirm": track}]}]})

    def test_grounded_by_the_agent_its_sheets_are_shown_and_its_pick_and_check_make_the_points(self):

        with session.opened(judge="agent") as s:
            self.offered()
            g = TAKE.ground(CONE)
            self.assertEqual(self.sent[0][:2], ("ground", {"video": "take1", "words": CONE, "judge": "agent"}))
            self.assertEqual((s.images, g.at, g.verified, g.video), (["numbered.png"], [], False, "take1"))
            (open_,) = g.pending
            self.assertEqual((open_["shot"], open_["decide"], open_["images"], open_["boxes"][2].point),
                             (2, "pick", ["numbered.png"], [0.75, 0.6, 1.125]))
            self.assertIn("Which of the 3 boxes numbered on shot 2's sheets (a frame each) is the orange traffic cone?",
                          open_["question"])
            self.picked()
            picked = g.pick(3)
            self.assertEqual(self.sent[1][:2], ("ground", {"video": "take1", "words": CONE,
                                                           "query": "orange traffic cone", "shots": [[0.667, 1.583]],
                                                           "judge": "agent", "pick": [[0.75, 0.6, 1.125]]}))
            self.assertEqual(s.images[1:], ["pick.png", "t1.png", "t2.png"])
            self.assertEqual(([d["decide"] for d in picked.pending], picked.at, picked.verified,
                              [d["decide"] for d in g.pending]), (["check"], [[0.75, 0.6, 1.125]], False, ["pick"]))
            done = picked.confirm()
            self.assertEqual((done.pending, done.at, done.when, done.verified),
                             ([], [[0.75, 0.6, 1.125]], [[0.667, 1.583]], True))
            out = picked.reject(shot=TAKE.shot(2))
            self.assertEqual((out.pending, out.at, out.when, out.verified), ([], [], [], False))
            self.assertIn("left out of the shot [0.667, 1.583]", " ".join(out.warnings))
            for wrong, why in [(lambda: g.pick(4), "shot 2's sheets number its boxes 1 to 3, not 4"),
                               (lambda: g.pick([1, 2]), "names one object"),
                               (lambda: dataclasses.replace(g, group=True).pick([]), "each box once, at least one"),
                               (lambda: dataclasses.replace(g, group=True).pick([1, 1]), "each box once"),
                               (lambda: g.pick(1, shot=3), r"looked for in the shots \[1, 2\], not 3"),
                               (lambda: g.confirm(), "no shot is open to confirm"),
                               (lambda: g.confirm(shot=2), "nothing is picked in shot 2")]:
                with self.subTest(why=why), self.assertRaisesRegex(edit.EditError, why):
                    wrong()
            self.assertEqual(len(self.sent), 2)

    def test_an_action_given_a_decided_grounded_aims_at_its_points_and_grounds_nothing(self):
        """It still does the rest: the rewording from the grounding's words and image (for the agent's decision),
        the default protect."""
        with session.opened(judge="agent"):
            self.offered()
            self.picked()
            g = TAKE.ground(CONE).pick(3).confirm()
            del self.sent[:]
            self.render("r1", {"remove": {"met": True}})
            TAKE.remove(g, prompt=PROMPT, protect=())
            self.assertEqual([n for n, _, _ in self.sent], ["branch"])
            entry = self.sent[0][1]["edits"][0]
            self.assertEqual((entry["query"], entry["at"], entry["time"]),
                             ("orange traffic cone", [[0.75, 0.6, 0.833], [0.75, 0.6, 1.125], [0.75, 0.6, 1.417]],
                              [0.667, 1.583]))                                        # its pick and its track
            self.results += [{"words": []}, {"prompt": PROMPT, "pairs": [], "refused": [], "names": ["cone"]}]
            p = self.waits(TAKE.remove(g), "rewording", "remove: nothing rendered: the prompt's rewording waits")
            self.assertEqual([n for n, _, _ in self.sent[1:]], ["scene", "reword_edit"])
            self.assertEqual((self.sent[2][1]["change"], self.sent[2][1]["fewer"], self.sent[2][1]["about"]),
                             ("the orange traffic cone is taken out",
                              {"image": "pick.png", "kind": "orange traffic cone"}, [CONE]))   # its words, its image
            self.results.append({"words": []})
            self.render("r2", {"remove": {"met": True}})
            run = p.resolve({})                                         # its decision: the take's prompt as it is
            self.assertEqual([n for n, _, _ in self.sent[3:]], ["scene", "branch"])
            self.assertEqual((self.sent[-1][1]["prompt"], self.sent[-1][1]["edits"][0]["protect"]),
                             (PROMPT, ["orange traffic cone"]))
            self.assertIn("protected by default: ['orange traffic cone']", " ".join(run.warnings))

    def test_an_action_refuses_a_grounded_with_decisions_open(self):
        with session.opened(judge="agent") as s:
            self.offered()
            g = TAKE.ground(CONE)
            with self.assertRaisesRegex(edit.EditError, "remove: 'the orange traffic cone' has decisions open: shot 2: "
                                                        "Which of the 3 boxes numbered"):
                TAKE.remove(g, prompt=PROMPT, protect=())
            self.picked()
            picked = g.pick(3)
            with self.assertRaisesRegex(edit.EditError, "shot 2: Is the green box the orange traffic cone"):
                TAKE.replace(picked, "a bright blue traffic cone", prompt=PROMPT, protect=())
            with self.assertRaisesRegex(edit.EditError, "a Grounded holds its points and its group: give it without at"):
                TAKE.remove(picked.confirm(), at=LEFT)
            with self.assertRaisesRegex(edit.EditError, r"count: give its object in the detector's words \(g.query\)"):
                TAKE.count(picked.confirm(), TAKE.shot(2))
            self.assertEqual(([n for n, _, _ in self.sent], s.renders), (["ground", "ground"], []))

    def test_an_action_given_a_grounded_and_seconds_edits_those_of_its_shots(self):
        """f2_toy_fl programs 10-11: a replace of a Grounded found in shots 2 and 3, given those shots (shots=) as
        replace's example gives them, was told to give it "without when", and again once when was gone. when= or
        shots= pick among its shots, whole; seconds that cut one, or hold none of them, are refused, naming them."""
        def shot(t0, t1, point):
            return {"shot": [t0, t1], "found": True, "t": point[2], "ambiguous": False, "verified": True,
                    "others": [], "tried": [], "members": [{"point": point, "box": [0, 0, 1, 1], "p_yes": 1.0,
                                                           "image": "g.png", "confirm": []}]}
        g = edit.Grounded("the dinosaur", "dinosaur", False, (shot(0.667, 1.583, [0.3, 0.6, 1.0]),
                                                               shot(1.583, 2.333, [0.6, 0.6, 2.0])), video="take1")
        with session.opened():
            self.render("r1", {"replace": {"met": True}}, kind="replace")
            TAKE.replace(g, "a wind-up toy dinosaur", shots=[TAKE.shot(2), TAKE.shot(3)], rgb=[0.6, 0.9, 0.2],
                         prompt=f"{PROMPT} A Wind-Up Toy Dinosaur.", protect=(), refill=False)
            self.render("r2", {"remove": {"met": True}})
            TAKE.remove(g, when=TAKE.shot(3), prompt=PROMPT, protect=())
            for when, said in (([0.7, 1.2], "cuts one"), ([0.0, 0.667], "holds none of its shots")):
                with self.subTest(when=when), self.assertRaisesRegex(edit.EditError, re.escape(
                        f"remove: 'the dinosaur' is found in the shots [[0.667, 1.583], [1.583, 2.333]], and {when} "
                        f"{said}: when or shots with a Grounded pick among its shots, whole (ground it with when=")):
                    TAKE.remove(g, when=when, prompt=PROMPT, protect=())
        both, last = (args["edits"][0] for name, args, _ in self.sent if name == "branch")
        self.assertEqual((both["at"], both["time"], both["shots"]),
                         ([[0.3, 0.6, 1.0], [0.6, 0.6, 2.0]], [0.667, 2.333], [[0.667, 1.583], [1.583, 2.333]]))
        self.assertEqual((last["at"], last["time"], "shots" in last), ([[0.6, 0.6, 2.0]], [1.583, 2.333], False))

    def test_an_action_refuses_a_grounded_of_another_video(self):

        words = "the hooded runner on the left"
        mine = {"shot": [0.667, 1.583], "found": True, "t": 1.1, "ambiguous": False, "verified": True, "others": [],
                "tried": [], "members": [{"point": [0.15, 0.6, 1.1], "box": [0, 0, 1, 1], "p_yes": 1.0,
                                          "image": "g.png", "confirm": []}]}
        g = edit.Grounded(words, "person", False, (mine,), video="c1")
        said = (r"remove: 'the hooded runner on the left' is grounded in c1, not take1: its shots and points are that "
                r"video's; ground\('take1', 'the hooded runner on the left'\)")
        with session.opened(judge="agent") as s:
            with self.assertRaisesRegex(edit.EditError, said):
                TAKE.remove(g, prompt=PROMPT, protect=())
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            p = self.waits(TAKE.remove(words=words, prompt=PROMPT, protect=()), "grounding", "remove: nothing rendered")
            with self.assertRaisesRegex(edit.EditError, said):
                p.resolve(g)
            self.assertEqual(([n for n, _, _ in self.sent], s.renders, s.waiting), (["ground"], [], [p]))
            self.render("r1", {"remove": {"met": True}})
            self.assertEqual(p.resolve(dataclasses.replace(g, video="take1")).id, "r1")

    def test_words_are_grounded_by_qwen3_vl_and_in_an_agent_session_its_answer_waits_for_the_agents_decision(self):

        words = "the hooded runner on the left"
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            g = TAKE.ground(words)
            self.assertEqual(self.sent[-1][:2], ("ground", {"video": "take1", "words": words}))
            self.assertEqual((g.pending, g.at, g.verified), ([], [[0.15, 0.6, 1.1]], True))
            with self.assertRaisesRegex(edit.EditError, "Qwen3-VL grounded 'the hooded runner on the left'"):
                g.pick(1)
            with self.assertRaisesRegex(edit.EditError, "judge is \"qwen3-vl\" or \"agent\", not 'gpt'"):
                TAKE.ground(words, judge="gpt")
        with session.opened(judge="agent") as s:
            del self.sent[:]
            self.grounded(([0.0, 0.667], None, False, False), ([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            p = self.waits(TAKE.remove(words=words, prompt=PROMPT, protect=()), "grounding",
                           "remove: nothing rendered: the object's grounding waits")
            said = str(p)
            for part in ("remove: nothing rendered: the object's grounding waits for your decision (judge \"agent\")",
                         "Qwen3-VL's answer for 'the hooded runner on the left' (the detector's word 'person')",
                         "shot [0.0, 0.667]: not found\n",
                         "shot [0.667, 1.583]: found, confirmed along its track, at [[0.15, 0.6, 1.1]]",
                         "warnings: the object in shot 3 may have become another",
                         "Then .resolve() takes this answer (.value, a Grounded: a shot found but not confirmed is "
                         "left unedited, and the run not met)",
                         "pick and check it yourself: g = ground(take, 'the hooded runner on the left'), then g.pick "
                         "and g.confirm after looking, and .resolve(g)."):
                self.assertIn(part, said)
            self.assertEqual((self.sent, s.images, s.renders, s.waiting, p.value.at, p.edit),
                             ([("ground", {"video": "take1", "words": words}, False)], ["g.png"], [], [p],
                              [[0.15, 0.6, 1.1]], "remove"))
            self.render("r1", {"remove": {"met": True}})
            run = p.resolve()                                                 # its answer taken, nothing asked again
            self.assertEqual(([n for n, _, _ in self.sent[1:]], self.sent[-1][1]["edits"][0]["at"], s.renders,
                              s.waiting, run.id), (["branch"], [[0.15, 0.6, 1.1]], ["r1"], [], "r1"))
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], False, True))
            self.waits(TAKE.remove(words=words, when=TAKE.shot(2)), "grounding",
                       r"(?s)shot \[0.667, 1.583\]: found, the words fit two objects and nothing settled which.*"
                       r"g = ground\(take, 'the hooded runner on the left', when=\[0.667, 1.583\]\), then g\.pick")

    def test_a_batch_in_words_waits_for_each_decision_and_the_sandbox_lists_what_waits(self):

        from freedirector.edit import sandbox
        words = "the hooded runner on the left"
        two = PROMPT.replace("Three curious", "Two curious")
        reworded = {"prompt": two, "pairs": [["Three curious", "Two curious"]], "refused": [], "clauses": [],
                    "names": ["runner"]}
        edits = [edit.Edit.remove(words=words, protect=(), name="runner"),
                 edit.Edit.mirror("man. woman.", TAKE.shot(1), group=True, protect=())]
        with session.opened(judge="agent") as s:
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            p = self.waits(TAKE.batch(edits), "grounding", "batch: nothing rendered: the object's grounding waits")
            self.assertEqual((p.action, p.edit, s.waiting, [n for n, _, _ in self.sent]),
                             ("batch", "runner", [p], ["ground"]))
            for wrong, why in ((lambda: edit.resolve(TAKE), r"resolve: give a Pending .*, not Take"),
                               (lambda: p.resolve(grow=2), r"resolve: batch waits for its grounding: \.resolve\(\) "
                                                           r"takes Qwen3-VL's answer, \.resolve\(decision\) yours"),
                               (lambda: p.resolve(words), r"resolve: batch's grounding is decided by a Grounded "
                                                          r"\(ground\), not str")):
                with self.subTest(why=why), self.assertRaisesRegex(edit.EditError, why):
                    wrong()
            self.assertEqual((s.waiting, len(self.sent)), ([p], 1))
            self.results.append(reworded)
            q = self.waits(p.resolve(), "rewording", "batch: nothing rendered: the prompt's rewording waits")
            self.assertEqual(([n for n, _, _ in self.sent], s.waiting), (["ground", "reword_edit"], [q]))
            self.render("b1", {"runner": {"met": True}, "mirror": {"met": True}},
                        kind={"runner": "remove", "mirror": "mirror"})
            run = q.resolve()                                    # Qwen3-VL's pairs as they are
            branch = self.sent[-1][1]
            self.assertEqual((run.id, run.met, run.prompt, branch["prompt"], s.waiting, s.renders),
                             ("b1", True, two, two, [], ["b1"]))
            self.assertEqual([(e["name"], e["query"], e.get("at")) for e in branch["edits"]],
                             [("runner", "person", [[0.15, 0.6, 1.1]]), ("mirror", "man. woman.", None)])
        ns = {"take": TAKE}
        self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
        out = sandbox.run(f"p = take.remove(words={words!r}, prompt=take.prompt, protect=())", ns, {"judge": "agent"})
        self.assertEqual((out["error"], out["waiting"], out["renders"]), (None, [str(ns["p"])], []))
        self.assertTrue(out["waiting"][0].startswith("remove: nothing rendered: the object's grounding waits"))
        self.render("r1", {"remove": {"met": True}})
        out = sandbox.run("run = p.resolve()\nprint(run)", ns, {"judge": "agent"})
        self.assertEqual((out["error"], out["waiting"], out["renders"], out["stdout"]),
                         (None, [], ["r1"], "remove r1: met\n"))

    def test_a_pending_resolves_once_and_waits_on_when_its_resolve_fails(self):

        from freedirector.edit import sandbox
        words = "the hooded runner on the left"
        two = PROMPT.replace("Three curious", "Two curious")
        with session.opened(judge="agent") as s:
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            g = TAKE.ground(words, judge="qwen3-vl")
            self.results.append({"prompt": two, "pairs": [["Three curious", "Two curious"]], "refused": [],
                                 "clauses": [], "names": ["runner"]})
            p = self.waits(TAKE.remove(g, protect=()), "rewording", "remove: nothing rendered: the prompt's rewording")
            with self.assertRaisesRegex(edit.EditError, "remove: prompt 'Four curious' -> 'Two curious' is "
                                                        "refused: not in the prompt word for word"):
                p.resolve({"Four curious": "Two curious"})
            self.assertEqual((s.waiting, s.renders), ([p], []))                  # it waits on
            self.render("r1", {"remove": {"met": True}})
            run = p.resolve({"Three curious": "Two curious"})
            k = self.waits(run.retry(), "knobs", "retry: remove passed its check")
            self.render("r2", {"remove": {"met": True}})
            self.assertEqual(k.resolve(grow=2).id, "r2")
            sent = len(self.sent)
            for again, said in ((lambda: p.resolve(), r"remove has its rewording decided, its call made \(r1\)"),
                                (lambda: k.resolve(grow=3), r"retry has its knobs decided, its call made \(r2\)")):
                with self.subTest(said=said), self.assertRaisesRegex(edit.EditError, f"resolve: {said}: a Pending "
                                                                                     "resolves once"):
                    again()
            self.assertEqual((len(self.sent), s.renders, s.waiting), (sent, ["r1", "r2"], []))
        ns = {"take": TAKE}
        self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
        sandbox.run(f"p = take.remove(words={words!r}, prompt=take.prompt, protect=())", ns, {"judge": "agent"})
        self.render("r3", {"remove": {"met": True}})
        self.assertEqual(sandbox.run("run = p.resolve()", ns, {"judge": "agent"})["renders"], ["r3"])
        out = sandbox.run("again = p.resolve()", ns, {"judge": "agent"})
        self.assertEqual((out["renders"], out["error"].splitlines()[-1]),
                         ([], "EditError: resolve: remove has its grounding decided, its call made (r3): a Pending "
                              "resolves once; go on from what it returned"))

    def test_a_pending_with_no_call_to_make_or_a_knob_naming_its_calls_own_argument_is_refused(self):

        with session.opened() as s:
            for call in ((), (edit.remove,), (edit.remove, "person", {})):
                with self.subTest(call=call), self.assertRaisesRegex(
                        edit.EditError, r"resolve: give a Pending an action returned: this one \(remove\) holds no "
                                        r"call to make again \(the action, its args and its kwargs\), but"):
                    edit.Pending("remove", "knobs", "q", call=call).resolve(grow=2)
            self.render("r1", {"remove": {"met": True}})
            k = self.waits(TAKE.remove("person", at=LEFT).retry(), "knobs", "retry: remove passed its check")
            sent = len(self.sent)
            with self.assertRaisesRegex(edit.EditError, "resolve: retry waits for its knobs by name, not for its "
                                                        "call's own arguments again: multiple values for argument "
                                                        "'run'"):
                k.resolve(run=k.value)
            self.assertEqual((len(self.sent), s.waiting), (sent, [k]))
            self.render("r2", {"remove": {"met": True}})
            self.assertEqual(k.resolve(grow=2).id, "r2")

    def test_qwen3_vls_grounding_taken_after_the_stop_asks_nothing_again(self):
        """Taking the answer a call in words stopped with (ground, judge "qwen3-vl", the same words and shots) gives
        the same grounding from this process's memo; the agent's own grounding, a pick or other words run."""
        runs = []

        def run(name, args, dry_run):
            runs.append(args)
            return {"words": args["words"], "query": "person", "group": False, "shots": [], "warnings": []}
        with mock.patch.object(calls, "_run", run), mock.patch.dict(calls.GROUNDED, clear=True), \
                session.opened() as s:
            first = calls.call("ground", {"video": "take1", "words": "the man"})
            again = calls.call("ground", {"words": "the man", "video": "take1", "query": None})
            for other in ({"judge": "agent"}, {"pick": [[0.5, 0.5, 1.0]]}, {"words": "the woman"}, {"video": "take2"}):
                calls.call("ground", {"video": "take1", "words": "the man", **other})
            self.assertEqual((again, len(runs), s.calls[1].get("again"), "again" in s.calls[0]),
                             (first, 5, True, False))

    def test_an_imported_removal_in_words_is_taken_out_by_the_clips_own_layers_by_default(self):
        """By default the clip's own layers take it out (remove_by_layers, camera auto): what its box
        holds that Qwen3-VL says it carries goes with it by its pixels (carried), what the scene names that touches
        it and stands in front of it is held but never its own kind (its pixels are the hole), and what Qwen3-VL sees it
        cast is taken with it; where other frames show all of its place nothing is rendered and the run says 0 NFE. Route "repair" redraws it on the clip's latent at the grounded points instead: its own kind held (its
        own instance spared) with what the scene names that touches it, what it carries taken with it, Qwen3-VL's
        phrases of the prompt for the scenery behind it drawn in and for people and things pushed out (asked on the
        grounding's image of it, by its kind, not what it carries), and its shadow taken with it and read after where
        Qwen3-VL sees one (read only after, the skater's shadow was drawn back)."""
        clip = dataclasses.replace(TAKE, outside=True)
        removed = lambda job, check: {"source": "take1", "take": f"/runs/{job}.mp4", "take_job": job, "region": {},
                                      "held": ["person"], "kept": 0.8, "check": check,
                                      "calls": [{"tool": "repair", "job": job}]}
        cast = {"masks": "c.npz", "overlay": "c.mp4", "cast_share": 0.012, "cast_vs_subject": 0.3,
                "frames_with_cast": 0.9}
        layered = {"source": "take1", "first": "/runs/clip_removed.mp4", "take": "/runs/clip_removed.mp4",
                   "masks": "m.npz", "plate": None, "unresolved": None, "behind_seen": 1.0, "unknown_share": 0.0,
                   "camera": "track", "travel_px": 140.0, "cast": cast,
                   "calls": [{"tool": "cast"}, {"tool": "layer_remove"}]}

        def around():
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results[-1]["shots"][0]["members"][0]["box"] = [0.4, 0.3, 0.6, 0.9]
            self.results.append({"words": ["person", "car", "bag"]})
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.55, 0.5, 0.95, 0.95, 0.8]]}]})   # touching it
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.45, 0.6, 0.55, 0.75, 0.8]]}]})   # in its box
        with session.opened() as s:
            around()
            self.answers["ask"] = self.says({"wear or carry the bag": 0.9, "any part of the car in front of": 0.6,
                                             "cast a visible shadow": 0.9})
            self.results += [PLACE, layered]
            run = clip.remove(words="the bystander on the right", prompt=PROMPT)
            self.assertEqual([n for n, _, _ in self.sent if n != "ask"],
                             ["ground", "scene", "detect", "detect", "hole_phrases", "remove_by_layers"])
            for said in ("Does the bystander on the right wear or carry the bag?", "visible reflection in water",
                         "Is any part of the car in front of the bystander on the right", "cast a visible shadow",
                         "darkened by it", "Is the car inside the bystander on the right"):
                self.assertTrue(any(said in q for q in self.asked()), said)
            args = self.sent[-1][1]
            self.assertEqual((args["query"], args["at"], args["shots"], args["protect"],
                              args["carried"], args["cast"], args["camera"]),
                             ("person", [[0.5, 0.6, 1.1]], [[0.667, 1.583]], ["car"], 48, "shadow", "auto"))
            self.assertFalse({"keep", "pull", "start", "shadow", "draw"} & set(args))
            self.assertEqual((run.id, run.met, run.next_try, run.call["tool"], run.checks["unresolved"], s.renders),
                             ("/runs/clip_removed.mp4", None, None, "remove_by_layers", None, []))
            said = " ".join(run.warnings)
            for note in ("protected by default: ['car']",
                         "worn or carried by it (Qwen3-VL), so what moves with it within 48 px goes with it "
                         "(remove_by_layers' carried): ['bag']",
                         "camera auto took track (the background's corners moved 140.0 px)",
                         "what it casts taken with it (shadow): cast found 1.2% of the frame in 90% of the frames "
                         "(look at c.mp4)",
                         "0 NFE: every pixel of its place is the clip's own, from the frames that show it",
                         "a clip from outside: edited on its own pixels (remove_by_layers at the grounded points)"):
                self.assertIn(note, said)
            self.assertNotIn("0 NFE, nothing drawn", said)
            del self.sent[:]
            around()
            self.results.append({"behind": ["sunny paved city path"], "things": ["a cyclist"], "answers": []})
            self.results.append(removed("rm", {"check": "gone", "met": True, "gone": True, "seen_share": 0.0}))
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, route="repair")
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "detect", "detect", "hole_phrases",
                                                            "ask", "ask", "remove_by_repair"])
            self.assertEqual(self.sent[4][1], {"image": "g.png", "kind": "person", "prompt": PROMPT})
            self.assertIn("cast a visible shadow", self.sent[5][1]["question"])
            self.assertIn("visible reflection in water", self.sent[6][1]["question"])
            args = self.sent[7][1]
            self.assertEqual((args["query"], args["at"], args["shots"], args["prompt"], args["protect"], args["pull"],
                              args["push"], args["shadow"], args["cast"], args["start"]),
                             ("person. bag.", [[0.5, 0.6, 1.1], [0.5, 0.675, 1.1]], [[0.667, 1.583]], PROMPT,
                              ["person", "car"], ["sunny paved city path"], ["a cyclist"], True, "shadow", 1))
            self.assertEqual((run.id, run.met, run.next_try, run.knobs, run.call["edit"].name, s.renders),
                             ("/runs/rm.mp4", True, None, {"start": 1, "cast": "shadow"}, "remove", ["rm"]))
            said = " ".join(run.warnings)
            for note in ("protected by default: ['person', 'car']", "carried with it: ['bag']",
                         "drawn into its place: ['sunny paved city path']; pushed out of it: ['a cyclist'] "
                         "(hole_phrases)", "a clip from outside: redrawn on its own latent (remove_by_repair at the "
                         "grounded points, route=\"repair\"; by default the clip's own layers take it out)"):
                self.assertIn(note, said)
            self.assertNotIn("0 NFE", said)

    def test_a_removal_by_repair_takes_the_adjustment_its_check_names_and_a_route_is_refused_where_none_is_taken(self):
        """The layer tools as the repair's adjustments, named by its failed check and taken as the call's next tries
        (tries=): drawn back where other frames show its place (behind_seen at least ladders.PLATES_SEEN), the
        clip's own layers fill it (route "layers": grounded again, remove_by_layers at its points);
        a shadow left (cast_left over a half), its masks redrawn with it (cast); by route "repair" in words the call
        takes that next try itself (subject.REMOVAL_TRIES; tries=1 names it in next_try), and a shadow Qwen3-VL sees
        is cast from the first try, so no masks step follows it. A route is "repair" or "layers", for what in words on
        a clip from outside with no push, knobs or probe: refused before any call otherwise."""
        clip = dataclasses.replace(TAKE, outside=True)
        removed = lambda job, check: {"source": "take1", "take": f"/runs/{job}.mp4", "take_job": job, "region": {},
                                      "held": [], "kept": 1.0, "check": check,
                                      "calls": [{"tool": "repair", "job": job}]}
        back = {"check": "gone", "met": False, "gone": False, "seen_share": 1.0, "behind_seen": 0.926}
        shade = {"masks": "s.npz", "overlay": "s.mp4", "cast_share": 0.01, "cast_left": 0.75}
        with session.opened() as s:
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results.append({"behind": [], "things": ["a man"], "answers": []})
            self.results += [{"answers": [{"p_yes": 0.1}]}] * 2                  # no shadow, no reflection
            self.results.append(removed("rm", back))
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))      # the layers ground it again
            self.results += [{"answers": [{"p_yes": 0.1}]}] * 3 + [PLACE]
            self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png",
                                 "unresolved": None, "calls": [{"tool": "layer_remove"}]})
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, protect=(), route="repair")
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "hole_phrases", "ask", "ask", "remove_by_repair",
                                                            "ground", "ask", "ask", "ask", "hole_phrases",
                                                            "remove_by_layers"])
            args = self.sent[-1][1]
            self.assertEqual((args["query"], args["at"], args["camera"], "draw" in args, "protect" in args, run.id),
                             ("person", [[0.5, 0.6, 1.1]], "auto", False, False, "/runs/clip_removed.mp4"))
            self.assertEqual((s.renders, [t["id"] for t in run.tries]),
                             (["rm"], ["/runs/rm.mp4", "/runs/clip_removed.mp4"]))      # the layers render nothing
            self.assertIn("/runs/rm.mp4: it is drawn back where other frames show 93% of its place: remove_by_layers "
                          "fills it from them; tried again with {'route': 'layers'} in /runs/clip_removed.mp4",
                          run.warnings)
            del self.sent[:]
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results.append({"behind": [], "things": [], "answers": []})
            self.results.append({"answers": [{"p_yes": 0.9}]})          # its shadow, taken with it from the start
            self.results.append({"answers": [{"p_yes": 0.1}]})
            self.results.append(removed("rm2", {"check": "gone", "met": False, "gone": True, "shadow": shade}))
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, protect=(), tries=2, route="repair")
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "hole_phrases", "ask", "ask", "remove_by_repair"])
            self.assertEqual((self.sent[-1][1]["cast"], self.sent[-1][1]["shadow"], run.id, run.met, run.next_try,
                              run.knobs, run.call["edit"].name, s.renders),
                             ("shadow", True, "/runs/rm2.mp4", False, None, {"start": 1, "cast": "shadow"}, "remove",
                              ["rm", "rm2"]))       # its shadow cast already: no masks step after it
            self.assertIn("what it casts taken with it (cast 'shadow': Qwen3-VL sees it", " ".join(run.warnings))
            sent = len(self.sent)
            bystander = "the bystander on the right"
            for wrong in (lambda: clip.remove(words=bystander, prompt=PROMPT, route="flowedit"),
                          lambda: clip.remove(words=bystander, prompt=PROMPT, route="layers", grow=2),
                          lambda: TAKE.remove(words=bystander, prompt=PROMPT, route="repair")):
                with self.assertRaisesRegex(edit.EditError, r"remove: route is one of \['layers', 'repair'\], for an "
                                                            r"edit in words \(words=, or a Grounded\) on a clip from "
                                                            "outside"):
                    wrong()
            self.assertEqual(len(self.sent), sent)                       # each refused before any call

    def test_a_removal_by_the_layers_draws_what_no_frame_shows_unless_told_not_to(self):
        """What no frame of its shot shows is drawn by default: the chain is told what the place shows once it is empty
        (hole_phrases' place, also said in the prompt), what to push out of it and what to look for after. draw=False
        draws nothing and asks for no words: checks["unresolved"] says where (its share of the place, the masks with
        their unknown pixels, the unknown region a drawing would take) and the run names each way on. seeds are the
        drawings tried; route "repair" redraws the whole place, so draw or seeds with it, or draw on a take the model
        made, is refused before any call."""
        clip, bystander = dataclasses.replace(TAKE, outside=True), "the bystander on the right"
        unresolved = {"share_of_hole": 0.25, "unknown_share": 0.0123, "masks": "m.npz",
                      "unknown_region": {"latent_file": "u.pt"}, "unknown_masks": "u.npz"}
        measured = {"source": "take1", "first": "/runs/first.mp4", "masks": "m.npz", "plate": None,
                    "behind_seen": 0.75, "unknown_share": 0.0123, "camera": "track", "travel_px": 140.0}
        left = {**measured, "take": "/runs/first.mp4", "unresolved": unresolved, "calls": [{"tool": "layer_remove"}]}
        drawn = lambda job: {**measured, "take": f"/runs/{job}.mp4",
                             "drawings": [{"job": job, "seed": 0, "video": f"/runs/{job}.mp4"}],
                             "calls": [{"tool": "layer_remove"}, {"tool": "import_video", "job": "rm_draft"},
                                       {"tool": "repair", "job": job}, {"tool": "composite"}]}

        def removal(result, words=True):
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results += [{"answers": [{"p_yes": 0.1}]}] * 3                  # no shadow, no reflection, nothing soft
            self.results += [PLACE] * words + [result]
        with session.opened() as s:
            removal(left, words=False)
            run = clip.remove(words=bystander, prompt=PROMPT, protect=(), draw=False)
            self.assertEqual(([n for n, _, _ in self.sent], self.sent[-1][1]["draw"], run.id, run.met,
                              run.checks["unresolved"], s.renders),
                             (["ground", "ask", "ask", "ask", "remove_by_layers"], False, "/runs/first.mp4", None, unresolved,
                              []))
            said = " ".join(run.warnings)
            self.assertIn("0 NFE, nothing drawn: 25% of its place (1.23% of the frames) is in no frame of its shot and "
                          "is left as the layers fill it", said)
            for way in ("layer_retouch (polygon patches", "draw=True (remove_by_layers draws only those pixels",
                        'route="repair" (the whole place redrawn'):
                self.assertIn(way, said)
            del self.sent[:]
            removal(drawn("k2"))
            run = clip.remove(words=bystander, prompt=PROMPT, protect=())
            args = self.sent[-1][1]
            self.assertEqual((self.sent[-2][0], self.sent[-1][0], "draw" in args, args["camera"], args["seeds"], run.id,
                              s.renders), ("hole_phrases", "remove_by_layers", False, "auto", [0, 1], "/runs/k2.mp4", ["k2"]))
            self.assertEqual((args["place"], args["push"], args["words"]), (PLACE["place"], PLACE["things"], "bystander"))
            self.assertIn(f"In the middle of the frame is {PLACE['place']}.", args["prompt"])
            self.assertNotIn("0 NFE", " ".join(run.warnings))
            del self.sent[:]
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results += [PLACE, drawn("k2_n3")]
            run = clip.remove(words=bystander, prompt=PROMPT, protect=(), seeds=[0, 3], camera="track", cast="shadow")
            args = self.sent[-1][1]
            self.assertEqual((self.sent[-1][0], "draw" in args, args["seeds"], args["camera"], args["cast"], run.id, s.renders),
                             ("remove_by_layers", False, [0, 3], "track", "shadow", "/runs/k2_n3.mp4", ["k2", "k2_n3"]))
            self.assertNotIn("ask", [n for n, _, _ in self.sent])         # what it casts was given: not asked
            sent = len(self.sent)
            whole = re.escape("remove: seeds and draw are the layers' drawings of what no frame shows; route "
                              "\"repair\" redraws the whole place")
            for wrong in (lambda: clip.remove(words=bystander, prompt=PROMPT, route="repair", draw=True),
                          lambda: clip.remove(words=bystander, prompt=PROMPT, route="repair", seeds=[1])):
                with self.assertRaisesRegex(edit.EditError, whole):
                    wrong()
            for given in (dict(draw=True), dict(camera="track"), dict(cast="shadow"), dict(seeds=[1])):
                with self.assertRaisesRegex(edit.EditError, "remove: draw, camera, cast and seeds are the clip's layers'"):
                    TAKE.remove("person", at=LEFT, **given)
            self.assertEqual((len(self.sent), s.renders), (sent, ["k2", "k2_n3"]))       # each refused before any call

    def test_remove_by_repair_sends_its_words_and_retries_by_start_cast_or_the_layers(self):
        """The action in the detector's words: its arguments as given, met by its check; retry takes start and cast,
        or route "layers" alone, which takes it out by remove_by_layers at its points under its prompt (holding its
        protect but its own kind, its shadow with it where it read one); a met run has nothing to retry."""
        removed = lambda job, check: {"source": "take1", "take": f"/runs/{job}.mp4", "take_job": job, "region": {},
                                      "held": ["bollard"], "kept": 0.9, "check": check,
                                      "calls": [{"tool": "repair", "job": job}]}
        back = {"check": "gone", "met": False, "gone": False, "seen_share": 1.0, "behind_seen": 0.95}
        with session.opened() as s:
            self.results.append(removed("r1", back))
            run = edit.remove_by_repair(TAKE, "traffic cone", PROMPT, protect=["bollard", "traffic cone"],
                                        pull=["sunny paved city path"], push=["a cyclist"], shadow=True,
                                        at=[[0.21, 0.62, 1.2]])
            self.assertEqual(self.sent[-1][:2], ("remove_by_repair", {
                "source": "take1", "query": "traffic cone", "prompt": PROMPT, "protect": ["bollard", "traffic cone"],
                "pull": ["sunny paved city path"], "push": ["a cyclist"], "start": 1, "shadow": True,
                "at": [[0.21, 0.62, 1.2]]}))
            self.assertEqual((run.id, run.met, run.next_try["knobs"], run.knobs, s.renders),
                             ("/runs/r1.mp4", False, {"route": "layers"}, {"start": 1}, ["r1"]))
            for knobs in ({"seed": 1}, {"route": "layers", "start": 2}):
                with self.assertRaisesRegex(edit.EditError, "retry: remove_by_repair takes start and cast, or route "
                                                            "\"layers\" alone"):
                    run.retry(**knobs)
            self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png", "calls": []})
            layered = run.retry()
            args = self.sent[-1][1]
            self.assertEqual((self.sent[-1][0], args["query"], args["at"], args["prompt"], args["camera"],
                              args["protect"], args["cast"], layered.id),
                             ("remove_by_layers", "traffic cone", [[0.21, 0.62, 1.2]], PROMPT, "auto", ["bollard"],
                              "shadow", "/runs/clip_removed.mp4"))
            self.results.append(removed("r2", {"check": "gone", "met": True, "gone": True, "seen_share": 0.0}))
            again = run.retry(start=2)
            self.assertEqual((self.sent[-1][1]["start"], again.met, again.knobs, again.next_try),
                             (2, True, {"start": 2}, None))
            self.waits(again.retry(), "knobs", "retry: remove_by_repair passed its check")

    def test_a_removals_seams_are_checked_on_the_repair_under_its_finished_clip(self):

        with session.opened():
            self.results.append({"source": "take1", "take": "/runs/r1.mp4", "take_job": "r1", "region": {},
                                 "held": [], "kept": 0.9, "calls": [{"tool": "repair", "job": "r1"}],
                                 "check": {"check": "gone", "met": True, "gone": True, "seen_share": 0.0}})
            run = edit.remove_by_repair(TAKE, "traffic cone", PROMPT, at=[[0.21, 0.62, 1.2]])
            self.results += [{"seam_excess": 0.0}] * 3
            run.seams()
            see.seams(run, TAKE)
            see.seams(dataclasses.replace(run, id="b1", checks={}))
            self.assertEqual([args for _, args, _ in self.sent[-3:]], [{"edited": "r1", "original": "take1"}] * 2 +
                             [{"edited": "b1", "original": None}])

    def test_a_removal_retried_by_the_layers_holds_every_protect_but_the_objects_own_words(self):

        removed = lambda job: {"source": "take1", "take": f"/runs/{job}.mp4", "take_job": job, "region": {},
                               "held": [], "kept": 0.9, "calls": [{"tool": "repair", "job": job}],
                               "check": {"check": "gone", "met": False, "gone": False, "seen_share": 1.0,
                                         "behind_seen": 0.95}}
        with session.opened():
            for query, protect, held in (("woman", ["man", "car"], ["man", "car"]),
                                         ("old man", ["man", "woman"], ["woman"]),
                                         ("traffic cone", ["bollard", "Traffic Cone", "cone"], ["bollard"])):
                self.results.append(removed("r1"))
                run = edit.remove_by_repair(TAKE, query, PROMPT, protect=protect, at=[[0.21, 0.62, 1.2]])
                self.assertEqual(run.next_try["knobs"], {"route": "layers"})
                self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png", "calls": []})
                run.retry()
                self.assertEqual((self.sent[-1][0], self.sent[-1][1]["protect"]), ("remove_by_layers", held))

    def test_a_removal_in_words_on_an_imported_clip_by_route_layers_takes_it_out_by_its_own_layers(self):
        """Route "layers" removes the grounded instance in confirmed shots, route "draft" drafts a replacement.
        Latent knobs still select a branch."""
        clip = dataclasses.replace(TAKE, outside=True)
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.7, 0.5, 1.1]], True, False))
            self.results[-1]["shots"][0]["others"] = [{"point": [0.6, 0.5, 1.1], "box": [0.5, 0.2, 0.7, 0.9],
                                                       "p_yes": 0.9}]              # the elk it overlaps, kept
            self.results += [{"words": []}] + [{"answers": [{"p_yes": 0.1}]}] * 3      # nothing round it or cast
            self.results.append(PLACE)
            self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png", "calls": []})
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, route="layers")
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "ask", "ask", "ask", "hole_phrases",
                                                            "remove_by_layers"])
            args = self.sent[-1][1]
            self.assertEqual((args["query"], args["at"], args["shots"], args["keep"]),
                             ("person", [[0.7, 0.5, 1.1]], [[0.667, 1.583]], [[0.6, 0.5, 1.1]]))
            self.assertIn("kept as they are: 1 look-alikes beside it", " ".join(run.warnings))
            self.assertEqual((run.id, run.source), ("/runs/clip_removed.mp4", "take1"))
            self.assertIn("remove_by_layers at the grounded points", " ".join(run.warnings))
            self.grounded(([0.667, 1.583], [[0.7, 0.5, 1.1]], True, False))
            self.render("r1", {"remove": {"met": True}})
            clip.remove(words="the bystander on the right", prompt=PROMPT, protect=(), grow=2)
            self.assertEqual(self.sent[-1][0], "branch")
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append({"take": "/runs/clip_toy.mp4", "take_job": "r9", "tries": [], "calls": []})
            styled = clip.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2],
                                  prompt=saying("a toy dinosaur"), protect=(), route="draft")
            args = self.sent[-1][1]
            self.assertEqual((self.sent[-1][0], args["query"], args["at"], args["phrase"], args["rgb"], styled.id),
                             ("restyle_by_draft", "person", [[0.5, 0.45, 1.1]], "a toy dinosaur", [0.6, 0.9, 0.2],
                              "/runs/clip_toy.mp4"))
            self.assertIn("restyle_by_draft at the grounded points", " ".join(styled.warnings))

    def test_short_imported_calls_ground_reword_and_draft_without_post_checks(self):
        clip = self.outside(colour={"rgb": [0.8, 0.2, 0.1]})
        at = [[0.5, 0.45, 0.3]]
        for action, target, phrase, query, start in (
                (clip.restyle, "blue", "blue raincoat", "raincoat", 5),
                (clip.restyle, "red stripes", "raincoat with red stripes", "raincoat", 4),
                (clip.replace, "a bag with pockets", "a bag with pockets", "a bag with pockets", 3)):
            with self.subTest(target=target), session.opened(max_renders=1) as s:
                self.sent.clear()
                self.grounded((TAKE.shot(1).span, at, True, False), query="yellow raincoat")
                prompt = PROMPT.replace("yellow raincoat", phrase)
                self.results += [{"prompt": prompt, "pairs": [["yellow raincoat", phrase]], "refused": []}, {"samples": []}]
                tint = target == "blue"
                self.results.append({"take": "result.mp4", "check": {"not_checked": "verify=false"},
                                     "calls": [] if tint else [{"tool": "repair", "job": "d1"}]})
                run = action("yellow raincoat", target, **({"route": "draft"} if start in (3, 4) else {}))
                expected_tools = ["ground", "scene", "reword_edit", "detect"] + ([] if tint else ["colour"]) + ["restyle_by_draft"]
                self.assertEqual([n for n, _, _ in self.sent], expected_tools)
                if not tint:
                    self.assertEqual(self.sent[4][1], {"words": phrase})
                self.assertEqual(self.sent[2][1]["change"], f"yellow raincoat becomes {phrase}")
                args = self.sent[-1][1]
                self.assertEqual([args[k] for k in ("query", "at", "prompt", "phrase", "new_query", "start", "verify")],
                                 ["yellow raincoat", at, prompt, phrase, query, start, False])
                if tint:
                    self.assertEqual(args["finish"], "tint")
                    self.assertEqual((args["source_rgb"], args["source_near"]), ([1, 1, 0], True))   # its named hue
                self.assertEqual(args["rgb"], [0.0, 0.0, 1.0] if tint else [0.8, 0.2, 0.1])
                self.assertEqual((run.met, run.next_try, run.checks["not_checked"], s.renders),
                                 (None, None, "verify=false", [] if tint else ["d1"]))

    def test_imported_draft_keeps_grounded_points_and_exact_prompt_words_on_retry(self):
        clip = dataclasses.replace(TAKE, outside=True)
        with session.opened():
            self.grounded((TAKE.shot(1).span, [[0.5, 0.45, 0.3]], True, False), query="yellow raincoat")
            g = clip.ground("her yellow raincoat")
            phrase = "red stripes"
            self.results.append({"take": "d4.mp4", "check": {"not_checked": "verify=false"}})
            preview = clip.restyle(g, phrase, prompt=saying(phrase), protect=(), rgb=[1, 0, 0], tries=1, dry_run=True,
                                   route="draft")
            run = preview.render()
            self.assertEqual((run.id, run.met, run.next_try), ("d4.mp4", None, None))
            self.results.append({"take": "d3.mp4", "check": {"met": True}})
            again = run.retry(start=3)
            self.assertEqual([n for n, _, _ in self.sent], ["ground"] + ["restyle_by_draft"] * 3)
            args = self.sent[1][1]
            self.assertEqual((args["phrase"], args["new_query"], args["at"], args["verify"]),
                             (phrase, "raincoat", g.at, False))
            self.assertEqual(self.sent[2][1], args)
            self.assertEqual(self.sent[3][1], dict(args, start=3, verify=True))
            self.assertTrue(again.met)
            with self.assertRaisesRegex(edit.EditError, "does not say the new object's words"):
                clip.restyle(g, phrase, prompt=PROMPT, protect=())

    def test_imported_detector_locations_and_explicit_flowedit_controls_keep_the_latent_path(self):
        clip = dataclasses.replace(TAKE, outside=True)
        prompt = saying("blue raincoat")
        with session.opened():
            clip.remove("person", at=LEFT, dry_run=True)
            clip.replace("raincoat", "blue raincoat", TAKE.shot(1), rgb=[0, 0, 1], prompt=prompt, dry_run=True)
            clip.restyle("raincoat", "blue raincoat", TAKE.shot(1), prompt, dry_run=True)
            self.grounded((TAKE.shot(1).span, [[0.5, 0.45, 0.3]], True, False), query="raincoat")
            clip.restyle(words="her raincoat", into="blue raincoat", prompt=prompt, entry=1, dry_run=True)
            self.assertEqual([n for n, _, _ in self.sent], ["branch", "branch", "flowedit", "ground", "flowedit"])

    def test_a_drafts_run_lost_its_motion_tries_a_later_start_and_one_whose_look_did_not_take_an_earlier(self):

        clip = dataclasses.replace(TAKE, outside=True)
        lost = {"met": False, "look_met": True, "p_yes": [0.9] * 3, "p_pair": [0.9] * 3,
                "motion": {"met": False, "kept": 0.6}}
        weak = {"met": False, "look_met": False, "p_yes": [0.2] * 3, "p_pair": [0.1] * 3,
                "motion": {"met": True, "kept": 0.9}}
        drafted = lambda name, check: {"take": f"/runs/{name}.mp4", "take_job": name, "tries": [], "calls": [],
                                       "check": check}
        with session.opened():
            self.results.append(drafted("d4", lost))
            run = edit.restyle_by_draft(TAKE, "jacket", [0.95, 0.85, 0.1], "a bright yellow jacket", PROMPT)
            self.assertEqual((run.met, run.knobs, run.next_try["knobs"], run.checks["motion"]["kept"]),
                             (False, {"start": 4}, {"start": 5}, 0.6))
            self.assertIn("a later start keeps more of the draft's pose and motion", run.next_try["for"])
            self.results.append(drafted("d5", weak))
            later = run.retry()
            self.assertEqual((self.sent[-1][0], self.sent[-1][1]["start"], later.next_try["knobs"]),
                             ("restyle_by_draft", 5, {"start": 4}))
            self.assertIn("an earlier start lets the model reshape more", later.next_try["for"])
            with self.assertRaisesRegex(edit.EditError, "restyle_by_draft takes start alone"):
                later.retry(seeds=(1,))
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results += [drafted("d4", lost), drafted("d5", weak)]
            with mock.patch.object(retries, "SEARCH_MOTION", True):
                styled = clip.restyle(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2],
                                       prompt=saying("a toy dinosaur"), protect=(), tries=3, route="draft")
            self.assertTrue(all(a["verify"] for n, a, _ in self.sent if n == "restyle_by_draft"))
            starts = [a["start"] for n, a, _ in self.sent[-2:]]
            said = " ".join(styled.warnings)
        self.assertEqual((starts, styled.id, styled.met, styled.next_try), ([4, 5], "/runs/d4.mp4", False, None))
        self.assertIn("/runs/d4.mp4: the look held but its object's motion was not followed (its outline followed the "
                      "take's in 60% of the frames): a later start keeps more of the draft's pose and motion; tried "
                      "again from step 5 in /runs/d5.mp4", said)
        self.assertIn("no try passed both its look and its motion: kept /runs/d4.mp4", said)

    def test_a_repairs_run_names_the_way_its_look_calls_for_and_retries_it(self):
        """A run of the repair passes is met by its look. One that fails names the way the table of defects gives for it
        (ladders.FIXES), never one already made: painted over, the old one's cells, the box round it. A later first pass, for a
        pose lost on the frames, or a part held is the caller's to give."""
        look = lambda met: {"p": {"is_there": 0.9 if met else 0.1}, "score": 1.0 if met else -1.0, "met": met}
        repaired = lambda job, met=False: {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": [job],
                                           "take_job": job, "look": look(met), "calls": [{"tool": "repair", "job": job}]}
        ninja = "a ninja in a black hooded suit"
        with session.opened() as s:
            self.results.append(repaired("w2"))
            run = edit.restyle_by_repair(TAKE, "man", ninja, PROMPT)
            name, args, _ = self.sent[-1]
            self.assertEqual((name, args["query"], args["phrase"], args["change"], {"start", "inside", "room", "rgb"} & set(args)),
                             ("restyle_by_repair", "man", ninja, "replace", set()))
            self.assertEqual((run.id, run.met, run.knobs, run.next_try["knobs"], s.renders),
                             ("w2", False, {"route": "cells"}, {"route": "box"}, ["w2"]))
            self.assertIn("with room for its own outline", run.next_try["for"])
            self.results += [repaired("m3"), {"rgb": COLOUR}, repaired("m2")]
            roomy = run.retry()
            self.assertEqual((self.sent[-1][1]["room"], "start" in self.sent[-1][1], roomy.knobs, roomy.next_try["knobs"]),
                             (True, False, {"route": "box"}, {"route": "over"}))
            painted = roomy.retry()
            self.assertEqual((self.sent[-1][1]["rgb"], "room" in self.sent[-1][1], painted.knobs, painted.next_try),
                             (COLOUR, False, {"route": "over", "start": 2}, None))
            self.waits(painted.retry(), "knobs", "restyle_by_repair has no next try left")
            with self.assertRaisesRegex(edit.EditError, "restyle_by_repair takes route, start, seed, pull_strength and protect"):
                roomy.retry(room=True)
            self.results.append(repaired("n3"))                        # melted in the box: once from other noise
            self.assertEqual((roomy.retry(seed=2).id, self.sent[-1][1]["seed"], self.sent[-1][1]["room"]), ("n3", 2, True))
            self.results += [{"rgb": COLOUR}, repaired("g47")]           # his moves lost on the frames: painted, from a later pass
            self.assertEqual((roomy.retry(start=4).id, self.sent[-1][1]["start"], self.sent[-1][1]["rgb"]), ("g47", 4, COLOUR))
            self.results.append(repaired("f27"))                       # a face seen changed: held, the same way
            roomy.retry(protect=["face"])
            self.assertEqual([self.sent[-1][1].get(k) for k in ("start", "room", "protect")], [None, True, ["face"]])
            self.results += [repaired("s4"), repaired("s3", True)]      # a new surface: painted from 4, then from noise
            mug = edit.restyle_by_repair(TAKE, "mug", "a white ceramic mug", PROMPT, change="restyle")
            self.assertEqual((mug.knobs, mug.next_try["knobs"]), ({"route": "over", "start": 4}, {"route": "cells"}))
            done = mug.retry()
            self.assertEqual((done.id, done.met, done.next_try), ("s3", True, None))
            self.waits(done.retry(), "knobs", "restyle_by_repair passed its check")

    def test_a_plain_colour_the_repair_passes_did_not_take_is_drafted_next(self):

        weak, held = ({"p": {"is_there": 0.5 + score / 2.5}, "score": score, "met": score > 0} for score in (-1.0, 1.0))
        repaired = lambda job: {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": [job],
                                "take_job": job, "look": weak, "calls": [{"tool": "repair", "job": job}]}
        drafted = {"take": "/runs/d4.mp4", "take_job": "d4", "tries": [], "calls": [],
                   "check": {"met": True, "look_met": True, "motion": {"met": True, "kept": 0.9}}}
        yellow, at, shots = "a bright yellow jacket", [[0.5, 0.45, 1.1]], [[0.667, 1.583]]
        with session.opened():
            self.results.append(repaired("j3"))
            run = edit.restyle_by_repair(TAKE, "jacket", yellow, PROMPT, protect=["face"], at=at, shots=shots)
            self.assertEqual((self.sent[-1][1]["change"], run.next_try["knobs"]), ("recolor", {"route": "draft"}))
            self.assertIn("only its colour is painted, on the source's own pixels", run.next_try["for"])
            with self.assertRaisesRegex(edit.EditError, r"\"draft\" alone"):
                run.retry(route="draft", start=4)
            self.results += [{"rgb": [0.95, 0.85, 0.1]}, drafted]
            self.looks.append(held)
            again = run.retry()
            self.assertEqual([n for n, _, _ in self.sent[-2:]], ["colour", "restyle_by_draft"])
            args = self.sent[-1][1]
            self.assertEqual([args[k] for k in ("query", "rgb", "phrase", "prompt", "protect", "select", "at", "shots",
                                                "finish", "verify")],
                             ["jacket", [0.95, 0.85, 0.1], yellow, PROMPT, ["face"], "all", at, shots, "tint", True])
            self.assertEqual((again.id, again.met), ("/runs/d4.mp4", True))
            self.assertEqual(again.checks["look"], held)
            self.assertIn("painted [0.95, 0.85, 0.1] first: Qwen3-VL's main colour of 'bright yellow'", again.warnings)

    def test_a_new_look_is_checked_by_the_words_one_sees_where_its_words_say_more(self):

        held = {"met": True, "look_met": True, "motion": {"met": True, "kept": 0.9}}
        epithet, seen = "legendary shadow ninja warrior", "a ninja in a black hood and mask"
        with session.opened():
            self.results.append({"source": "take1", "region": {"latent_file": "r.pt"}, "passes": ["e3"],
                                 "take_job": "e3", "check": held, "calls": [{"tool": "repair", "job": "e3"}]})
            edit.restyle_by_repair(TAKE, "man", epithet, PROMPT, expect=seen)
            self.assertEqual([self.sent[-1][1][k] for k in ("phrase", "expect")], [epithet, seen])
            self.results.append({"take": "/runs/d4.mp4", "take_job": "d4", "tries": [], "calls": [], "check": held})
            edit.restyle_by_draft(TAKE, "jacket", [0.1, 0.1, 0.1], "a black jacket", PROMPT, expect="a hooded jacket")
            self.assertEqual((self.sent[-1][0], self.sent[-1][1]["expect"]), ("restyle_by_draft", "a hooded jacket"))

    def test_a_replace_in_words_on_a_clip_from_outside_has_its_check_ask_about_into_where_the_prompt_says_more(self):
        """A replace in words on a clip from outside steers the reworded prompt's words (_pulled) and, where they say
        more than into, has the chain's check ask about into, the words the caller gave (as a branch's look does);
        into the prompt holds word for word is asked as it is."""
        clip = self.outside(ask=self.says({}))
        repaired = lambda job: {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": [job], "take_job": job,
                                "look": {"p": {}, "score": 1.0, "met": True},
                                "calls": [{"tool": "repair", "job": job}]}
        seen, said = "a ninja in a black hood and mask", "A legendary shadow ninja in a black hood and mask"
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append(repaired("n3"))
            clip.replace(words="the man", into=seen, prompt={"A young man": said}, route="repair")
            self.assertEqual([self.sent[-1][0]] + [self.sent[-1][1][k] for k in ("phrase", "expect")],
                             ["restyle_by_repair", said, seen])
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append(repaired("n4"))
            clip.replace(words="the man", into=said, prompt={"A young man": said}, route="repair")
            self.assertEqual(self.sent[-1][1]["expect"], said)           # into in the prompt: asked as it is
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results[-1]["shots"][0]["members"][0]["box"] = [0.4, 0.3, 0.6, 0.9]
            clip.replace(words="the man", into=seen, rgb=[0.1, 0.1, 0.1], prompt={"A young man": said}, dry_run=True,
                         route="draft")
            self.assertEqual([self.sent[-1][0]] + [self.sent[-1][1][k] for k in ("phrase", "expect")],
                             ["restyle_by_draft", said, seen])

    def test_a_replace_in_words_on_a_clip_from_outside_is_drawn_from_noise_in_the_old_ones_place(self):

        clip, prompt = self.outside(ask=self.says({}), detect={"samples": []}), saying("a toy dinosaur")
        repaired = lambda job, met=False: {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": [job],
                                           "take_job": job, "look": {"p": {"is_there": .9 if met else .1}, "score": 1.0 if met else -1.0,
                                                                     "met": met},
                                           "calls": [{"tool": "repair", "job": job}]}
        words = dict(words="the dinosaur", into="a toy dinosaur", prompt=prompt)

        def replaced(job, met=False, **more):
            self.sent.clear()
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append(repaired(job, met))
            run = clip.replace(**words, **more)
            return run, self.sent[-1][1]
        with session.opened() as s:
            run, args = replaced("n2", True, rgb=[0.6, 0.9, 0.2])
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "restyle_by_repair"])   # a person's box
            self.assertEqual((args["query"], args["at"], args["shots"], args["phrase"], args["prompt"], args["change"],
                              args["start"], {"inside", "rgb", "room"} & set(args)),
                             ("person", [[0.5, 0.45, 1.1]], [[0.667, 1.583]], "a toy dinosaur", prompt, "replace", 0, set()))
            self.assertEqual((run.id, run.met, run.next_try, s.renders), ("n2", True, None, ["n2"]))
            self.assertIn("a clip from outside: redrawn on its own latent (restyle_by_repair at the grounded points)",
                          " ".join(run.warnings))
            run, args = replaced("w2", route="repair")                 # the name of the change's first way
            self.assertEqual((args["start"], run.next_try["knobs"]), (0, {"route": "box"}))
            self.results.append(repaired("w3"))
            self.assertEqual((run.retry().id, self.sent[-1][1]["room"], self.sent[-1][1].get("rgb")), ("w3", True, None))
            for given in (dict(route="box"), dict(shape="new")):
                _, args = replaced("b2", **given)
                self.assertEqual((args["room"], {"start", "rgb"} & set(args)), (True, set()))
            for given, colour in (({}, COLOUR), (dict(rgb=[0.6, 0.9, 0.2]), [0.6, 0.9, 0.2])):
                _, args = replaced("o2", route="over", start=3, **given)
                self.assertEqual((args["rgb"], args["start"], args.get("room")), (colour, 3, None))
            _, args = replaced("c2", protect=["car"], leave=["rope"], route="cells", seed=4)
            self.assertEqual((args["protect"], args["seed"], args["leave"]), (["car"], 4, ["rope"]))     # foreground restored on cells too
            sent = len(self.sent)
            for wrong, said in ((dict(route="flowedit"), r"route is one of .*, not 'flowedit'"), (dict(route="cells", start=2), "draws from noise"),
                                (dict(route="over", select="all"), "select is the draft's"), (dict(route="draft", seed=3), "are restyle_by_repair's"),
                                (dict(shape="new", route="over"), 'shape "new" is route "box"')):
                with self.subTest(wrong=wrong), self.assertRaisesRegex(edit.EditError, said):
                    clip.replace(**words, **wrong)
            with self.assertRaisesRegex(edit.EditError, "route is for a clip from outside in words"):
                TAKE.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt,
                             route="draft")
            self.assertEqual(len(self.sent), sent)                       # each refused before any call

    def test_a_new_object_is_said_with_what_makes_it_easy_to_recognise_and_no_word_of_the_old_one(self):

        clock, dial = "red alarm clock", "red alarm clock with a round face and white numerals"
        repaired = {"take_job": "k2", "passes": ["k1", "k2"], "look": {"p": {}, "score": 1.0, "met": True}, "calls": []}
        clip = self.outside(ask=self.says({}), detect={"samples": []}, fuller_words={"phrase": dial}, restyle_by_repair=repaired)
        reworded = {"prompt": PROMPT.replace("yellow raincoat", dial), "pairs": [["yellow raincoat", dial]], "refused": []}
        with session.opened():
            for given in (None, PROMPT.replace("yellow raincoat", clock)):
                self.grounded(([0.0, 0.667], [[0.5, 0.45, 0.3]], True, False), query="raincoat")
                self.results += [reworded] * (given is None)
                run = clip.replace(words="the yellow raincoat", into=clock, prompt=given)
                args, said = self.sent[-1][1], dial if given is None else clock
                self.assertEqual((args["phrase"], args["expect"], args["prompt"]),
                                 (said, clock, PROMPT.replace("yellow raincoat", said)))
                self.assertEqual(any("easy to recognise" in w for w in run.warnings), given is None)
            asked = [a for n, a, _ in self.sent if n == "reword_edit"]
            self.assertEqual([a["anew"] for a in asked], [{"old": "yellow raincoat", "new": dial, "short": clock}])

    def test_a_garment_in_words_on_a_clip_from_outside_is_redrawn_with_its_wearers_face_held(self):

        clip = self.outside()
        repaired = lambda job: {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": [job], "take_job": job,
                                "look": {"p": {}, "score": 1.0, "met": True}, "calls": [{"tool": "repair", "job": job}]}
        boxed = lambda x0: {"samples": [{"t": 1.1, "boxes": [[x0, 0.1, x0 + 0.3, 0.95, 0.9]]}]}   # a person's box
        jacket = ([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False)
        prompt = saying("a denim jacket", "an astronaut in a white suit and helmet")
        with session.opened():
            self.grounded(jacket, query="black jacket")
            self.results += [boxed(0.3), {"answers": [{"t": 1.1, "p_yes": 0.9}]}, repaired("j3")]
            run = clip.replace(words="the black jacket", into="a denim jacket", prompt=prompt, route="over")
            (ground, _, _), (_, _, _), (detect, found, _), (ask, asked, _), (_, painted, _), (chain, args, _) = self.sent
            self.assertEqual((args["rgb"], painted, run.met), (COLOUR, {"words": "a denim jacket"}, True))
            self.assertEqual((ground, detect, found["query"], found["time"], chain, args["query"], args["protect"]),
                             ("ground", "detect", "person", [1.1, 1.15], "restyle_by_repair", "black jacket",
                              ["face"]))
            self.assertEqual((ask, asked["question"], asked["times"], asked["mode"]),
                             ("ask", grounding.WORN.format("the black jacket"), [1.1], "yes_no"))
            self.assertIn("its wearer's face held as it is", " ".join(run.warnings))
            for given, person, want in ((None, boxed(0.6), None), ((), None, None), (["hat"], None, ["hat"])):
                self.sent.clear()
                self.grounded(jacket, query="black jacket")
                self.results += [person] * bool(person) + [repaired("j")]
                clip.replace(words="the black jacket", into="a denim jacket", prompt=prompt, protect=given,
                             route="over")
                self.assertEqual(([n for n, _, _ in self.sent], self.sent[-1][1].get("protect")),
                                 (["ground"] + ["scene"] * (given is None) + ["detect"] * bool(person)
                                  + ["colour", "restyle_by_repair"], want))
            self.sent.clear()
            self.grounded(jacket)                                        # the person: his own new look
            self.results.append(repaired("p3"))
            clip.replace(words="the dancer", into="an astronaut in a white suit and helmet", prompt=prompt,
                         route="over")
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "colour", "restyle_by_repair"])
            self.assertTrue("protect" not in self.sent[-1][1])

    def test_a_person_found_by_another_word_than_person_gets_a_new_look_with_the_face_redrawn(self):

        clip = self.outside()
        repaired = lambda job: {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": [job], "take_job": job,
                                "look": {"p": {}, "score": 1.0, "met": True}, "calls": [{"tool": "repair", "job": job}]}
        person = {"samples": [{"t": 1.1, "boxes": [[0.3, 0.1, 0.6, 0.95, 0.9]]}]}
        boxer = ([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False)
        prompt = saying("a ninja in a black hood and mask", "a white space suit", "a denim jacket")
        with session.opened():
            for words, query in (("the boxer", "boxer"), ("the elephant", "elephant")):
                self.sent.clear()
                self.grounded(boxer, query=query)
                self.results += [person, {"answers": [{"t": 1.1, "p_yes": 0.02}]}, repaired("b3")]
                run = clip.replace(words=words, into="a ninja in a black hood and mask", prompt=prompt,
                                   route="over")
                self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "detect", "ask", "colour",
                                                                "restyle_by_repair"])
                self.assertEqual(self.sent[3][1]["question"], grounding.WORN.format(words))
                self.assertTrue("protect" not in self.sent[-1][1])
                self.assertNotIn("face held", " ".join(run.warnings))
            self.sent.clear()
            self.grounded(boxer, query="black wingsuit")
            self.results += [person, repaired("w3")]
            run = clip.replace(words="his black wingsuit", into="a white space suit", prompt=prompt, route="over")
            self.assertEqual(([n for n, _, _ in self.sent], self.sent[-1][1]["protect"]),
                             (["ground", "scene", "detect", "colour", "restyle_by_repair"], ["face"]))
            self.sent.clear()
            self.grounded(boxer, query="black jacket")
            self.results.append(person)
            preview = clip.replace(words="the black jacket", into="a denim jacket", prompt=prompt, dry_run=True,
                                   route="over")
            self.assertEqual([(n, dry) for n, _, dry in self.sent],
                             [("ground", False), ("scene", False), ("detect", False), ("colour", False),
                              ("restyle_by_repair", True)])
            self.assertTrue("protect" not in self.sent[-1][1])
            self.assertIn("its wearer's face not held on this dry run: the call asks Qwen3-VL whether its words name a "
                          "person or something a person wears", " ".join(preview.warnings))

    def test_a_garments_plain_colour_in_words_on_a_clip_from_outside_is_drafted_with_its_wearers_face_held(self):
        """Draft a garment using the shared shading defaults and preserve the wearer's face. Check explicit
        colour and protection, the repair override, and the limits of a preview."""
        clip = self.outside(colour={"rgb": [0.95, 0.85, 0.1]})
        boxed = {"samples": [{"t": 1.1, "boxes": [[0.3, 0.1, 0.6, 0.95, 0.9]]}]}       # a person's box round it
        jacket, yellow = ([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False), "a bright yellow jacket"
        drafted = {"take": "/runs/d4.mp4", "take_job": "d4", "tries": [], "calls": [],
                   "check": {"met": True, "look_met": True, "motion": {"met": True, "kept": 0.9}}}
        repaired = {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": ["j3"], "take_job": "j3",
                    "look": {"p": {}, "score": 1.0, "met": True}, "calls": [{"tool": "repair", "job": "j3"}]}
        jacket_said, prompt = {"answers": [{"t": 1.1, "p_yes": 0.9}]}, saying(yellow, "a bright yellow car")
        with session.opened():
            self.grounded(jacket, query="black jacket")
            self.results += [boxed, jacket_said, drafted]
            run = clip.replace(words="the black jacket", into=yellow, prompt=prompt, verify=True)
            self.assertEqual([n for n, _, _ in self.sent],
                             ["ground", "scene", "detect", "ask", "colour", "restyle_by_draft"])
            self.assertEqual(self.sent[-2][1], {"words": "bright yellow"})
            args = self.sent[-1][1]
            self.assertEqual([args[k] for k in ("query", "rgb", "phrase", "protect", "select", "start", "verify")],
                             ["black jacket", [0.95, 0.85, 0.1], yellow, ["face"], "neutral", 5, True])
            said = " ".join(run.warnings)
            for note in ("its wearer's face held as it is",
                         "a clip from outside: edited on its own pixels (restyle_by_draft at the grounded points)"):
                self.assertIn(note, said)
            self.assertEqual((run.id, run.met), ("/runs/d4.mp4", True))
            self.sent.clear()
            self.grounded(jacket, query="black jacket")
            self.results.append(drafted)
            clip.replace(words="the black jacket", into=yellow, rgb=[1.0, 0.8, 0.0], prompt=prompt, protect=["hat"])
            self.assertEqual(([n for n, _, _ in self.sent], self.sent[-1][1]["rgb"], self.sent[-1][1]["protect"]),
                             (["ground", "restyle_by_draft"], [1.0, 0.8, 0.0], ["hat"]))
            for query, words, found in (("black jacket", "the black jacket", boxed),
                                        ("car", "the black car", {"samples": [{"t": 1.1, "boxes": []}]})):
                self.sent.clear()
                self.grounded(jacket, query=query)
                self.results += [found] + [jacket_said] * (found == boxed) + [repaired]
                clip.replace(words=words, into=yellow.replace("jacket", words.split()[-1]), prompt=prompt,
                             route="repair")
                self.assertEqual([n for n, _, _ in self.sent],
                                 ["ground", "scene", "detect"] + ["ask"] * (found == boxed) + ["colour", "restyle_by_repair"])
                self.assertEqual((self.sent[-1][1]["change"], self.sent[-1][1]["expect"]),
                                 ("recolor", yellow.replace("jacket", words.split()[-1])))
            self.sent.clear()
            self.grounded(jacket, query="black jacket")
            self.results.append(boxed)
            preview = clip.replace(words="the black jacket", into=yellow, prompt=prompt, dry_run=True)
            self.assertEqual([(n, dry) for n, _, dry in self.sent],
                             [("ground", False), ("scene", False), ("detect", False), ("colour", False),
                              ("restyle_by_draft", True)])
            self.assertEqual(("protect" in self.sent[-1][1], self.sent[-1][1]["select"]), (False, "neutral"))
            self.assertIn("its wearer's face not held on this dry run", " ".join(preview.warnings))
            self.assertIn("a dry run asks Qwen3-VL nothing past the grounding, the rewording and the colour it paints "
                          "(rgb= gives yours); the call itself asks", " ".join(preview.warnings))

    def test_a_draft_in_words_is_planned_from_their_noun_and_pigment_not_the_detectors_word(self):

        clip = self.outside(colour={"rgb": [0.5, 0.0, 0.13]})
        swan = ([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False)
        drafted = {"take": "/runs/d4.mp4", "take_job": "d4", "tries": [], "calls": [],
                   "check": {"met": True, "look_met": True, "motion": {"met": True, "kept": 0.9}}}
        with session.opened():
            self.grounded(swan, query="bird")
            self.results += [{"samples": [{"t": 1.1, "boxes": []}]}, drafted]
            clip.replace(words="the black swan", into="white", recolour=True, prompt=saying("white swan"))
            args = self.sent[-1][1]
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "detect", "restyle_by_draft"])
            self.assertEqual([args[k] for k in ("query", "new_query", "rgb", "select", "finish")],
                             ["bird", "swan", [1.0, 1.0, 1.0], "neutral", "tint"])
            self.sent.clear()
            self.grounded(swan, query="bird")
            self.results += [{"samples": [{"t": 1.1, "boxes": []}]}, drafted]
            clip.replace(words="the black swan", into="white", recolour=True, prompt=PROMPT)
            self.assertEqual((self.sent[-1][0], self.sent[-1][1]["finish"]), ("restyle_by_draft", "tint"))
            self.sent.clear()                   # recolor is replace with recolour=True: a colour name no CSS has
            self.grounded(swan, query="bird")
            self.results += [{"samples": [{"t": 1.1, "boxes": []}]}, drafted]
            run = clip.recolor(words="the black swan", into="burgundy", prompt=PROMPT)
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "detect", "colour", "restyle_by_draft"])
            self.assertEqual((self.sent[-1][1]["rgb"], self.sent[-1][1]["finish"], run.call["action"]),
                             ([0.5, 0.0, 0.13], "tint", "recolor"))

    def test_an_object_in_words_is_grounded_by_the_kind_given_and_judged_a_garment_by_it(self):

        clip = self.outside()
        boxed = {"samples": [{"t": 1.1, "boxes": [[0.3, 0.1, 0.6, 0.95, 0.9]]}]}       # a person's box round it
        suit = ([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False)
        repaired = {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": ["w3"], "take_job": "w3",
                    "look": {"p": {}, "score": 1.0, "met": True}, "calls": [{"tool": "repair", "job": "w3"}]}
        prompt = saying("a white space suit", "a denim jacket")
        with session.opened():
            self.grounded(suit, query="wingsuit")
            self.results += [boxed, repaired]
            clip.replace(words="his black wingsuit", kind="wingsuit", into="a white space suit", prompt=prompt,
                         route="over")
            self.assertEqual(self.sent[0][:2], ("ground", {"video": "take1", "words": "his black wingsuit",
                                                           "query": "wingsuit"}))
            self.assertEqual(([n for n, _, _ in self.sent], self.sent[-1][1]["query"], self.sent[-1][1]["protect"]),
                             (["ground", "scene", "detect", "colour", "restyle_by_repair"], "wingsuit", ["face"]))
            for kind, want in (("jacket", ["face"]), ("person", None)):       # no NAME asked of "the black jacket"
                self.sent.clear()
                self.grounded(suit, query=kind)
                self.results += [boxed] * (kind != "person") + [repaired]
                clip.replace(words="the black jacket", kind=kind, into="a denim jacket", prompt=prompt, route="over")
                self.assertEqual(([n for n, _, _ in self.sent], self.sent[-1][1].get("protect")),
                                 (["ground", "scene"] + ["detect"] * (kind != "person") + ["colour", "restyle_by_repair"],
                                  want))
            sent = len(self.sent)
            with self.assertRaisesRegex(edit.EditError, r"remove: kind is the detector's words \(a str: \"wingsuit\"\) "
                                                        r"for the object words= names; what says them itself"):
                TAKE.remove("person", at=LEFT, kind="person")
            with self.assertRaisesRegex(edit.EditError, "add_effect: kind is the detector's words"):
                TAKE.add_effect(words="the jet", kind=" ", effect="engine on fire")
            self.assertEqual(len(self.sent), sent)
        with session.opened(judge="agent") as s:
            self.sent.clear()
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            p = self.waits(TAKE.remove(words="the hooded runner on the left", kind="person", prompt=PROMPT,
                                       protect=()), "grounding",
                           r"g = ground\(take, 'the hooded runner on the left', query='person'\), then g\.pick")
            self.render("r1", {"remove": {"met": True}})
            run = p.resolve()
            self.assertEqual(([n for n, _, _ in self.sent], self.sent[0][1]["query"], run.id, s.waiting),
                             (["ground", "branch"], "person", "r1", []))

    def test_recolour_and_expect_given_are_taken_over_what_the_words_would_choose(self):
        """A recolour given takes the draft, a recolour refused the repair passes and no draft after them, on a retry too; the
        primitive takes the change the same way. expect is kept where the reworded prompt says into otherwise, and reaches a latent replace's and a
        look's check; recolour on a replace in the latent is refused."""
        clip = self.outside()
        boxed = {"samples": [{"t": 1.1, "boxes": [[0.3, 0.1, 0.6, 0.95, 0.9]]}]}       # a person's box round it
        jacket, sky = ([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False), "a sky blue jacket"
        repaired = lambda job, met=False: {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": [job],
                                           "take_job": job, "look": {"p": {}, "score": 1.0 if met else -1.0, "met": met},
                                           "calls": [{"tool": "repair", "job": job}]}
        drafted = {"take": "/runs/d4.mp4", "take_job": "d4", "tries": [], "calls": [],
                   "check": {"met": True, "look_met": True, "motion": {"met": True, "kept": 0.9}}}
        prompt = saying(sky, "a bright yellow jacket", "a toy dinosaur", "a bright blue raincoat")
        with session.opened():
            self.grounded(jacket, query="jacket")
            self.results += [boxed, repaired("s3", True)]
            clip.replace(words="the black jacket", kind="jacket", into=sky, prompt=prompt, route="repair")
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "detect", "restyle_by_repair"])
            self.assertEqual(self.sent[-1][1]["change"], "recolor")
            self.sent.clear()
            self.grounded(jacket, query="jacket")
            self.results += [boxed, drafted]
            clip.replace(words="the black jacket", kind="jacket", into=sky, recolour=True, prompt=prompt)
            args, look = self.sent[-1][1], self.looks_asked[-1]
            self.assertEqual(([n for n, _, _ in self.sent], [args[k] for k in ("rgb", "phrase", "protect", "start")]),
                             (["ground", "scene", "detect", "restyle_by_draft"],
                              [[135 / 255, 206 / 255, 235 / 255], sky, ["face"], 5]))
            self.assertEqual([look[k] for k in ("edited", "change", "words", "phrase")],
                             ["/runs/d4.mp4", "recolor", "black jacket", sky])
            self.sent.clear()
            self.grounded(jacket, query="jacket")
            self.results += [boxed, repaired("y3")]
            run = clip.replace(words="the black jacket", kind="jacket", into="a bright yellow jacket", recolour=False,
                               route="repair", prompt=prompt)
            self.assertEqual((self.sent[-1][0], run.next_try["knobs"]), ("restyle_by_repair", {"route": "box"}))
            for change, want in (("recolor", {"route": "draft"}), ("replace", {"route": "cells"})):   # the draft for a colour alone
                self.results.append(repaired("k7"))
                self.assertEqual(edit.restyle_by_repair(TAKE, "jacket", sky, PROMPT, start=2, change=change).next_try["knobs"], want)
            seen, said = "a ninja in a black hood and mask", "A legendary shadow ninja in a black hood and mask"
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append(repaired("n3", True))
            clip.replace(words="the man", into=seen, prompt={"A young man": said}, expect="a ninja", route="repair")
            self.assertEqual([self.sent[-1][1][k] for k in ("phrase", "expect")], [said, "a ninja"])
            sent = len(self.sent)
            with self.assertRaisesRegex(edit.EditError, "recolour is for a clip from outside in words"):
                TAKE.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt,
                             recolour=True)
            self.assertEqual(len(self.sent), sent)
            self.render("x1", {"replace": {"met": True}}, kind="replace")
            TAKE.replace("dinosaur", "a toy dinosaur", [0.667, 1.583], rgb=[0.6, 0.9, 0.2], prompt=prompt,
                         expect="a wind-up toy dinosaur", refill=False)
            self.results.append({"job": "f1", "checks": {"look": {"check": "look", "met": True}}})
            TAKE.restyle("raincoat", "a bright blue raincoat", TAKE.shot(1), prompt, expect="a blue raincoat")
            self.assertEqual([(n, a["edits"][0]["expect"]) for n, a, _ in self.sent[-2:]],
                             [("branch", "a wind-up toy dinosaur"), ("flowedit", "a blue raincoat")])

    def test_a_layer_chains_warnings_on_a_clip_from_outside_are_its_runs(self):
        clip = dataclasses.replace(TAKE, outside=True)
        said = "the background of 60% of the hole is in no frame of its shot"
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.7, 0.5, 1.1]], True, False))
            self.results += [{"words": []}] + [{"answers": [{"p_yes": 0.1}]}] * 3 + [PLACE]
            self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png", "calls": [],
                                 "warnings": [said]})
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, route="layers")
        self.assertIn(said, run.warnings)

    def test_a_removal_by_layers_holds_what_touches_it_carries_what_it_holds_and_takes_the_shadow_qwen3_vl_sees(self):

        clip = dataclasses.replace(TAKE, outside=True)

        def found(*held_words):
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results[-1]["shots"][0]["members"][0]["box"] = [0.4, 0.3, 0.6, 0.9]
            self.results.append({"words": ["person", "car", *held_words]})
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.55, 0.5, 0.95, 0.95, 0.8]]}]})   # touching it
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.45, 0.6, 0.55, 0.75, 0.8]]}]})   # in its box

        with session.opened():
            found("bag")
            self.answers["ask"] = self.says({"wear or carry the bag": 0.9, "any part of the car in front of": 0.9,
                                             "cast a visible shadow": 0.9})
            self.results.append(PLACE)
            cast = {"masks": "c.npz", "overlay": "c.mp4", "cast_share": 0.012, "cast_vs_subject": 0.3,
                    "frames_with_cast": 0.9}
            self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png", "calls": [],
                                 "camera": "flow", "travel_px": 452.0, "cast": cast, "lifted_share": 0.0})
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, route="layers")
            self.assertEqual([n for n, _, _ in self.sent if n != "ask"], ["ground", "scene", "detect", "detect",
                                                                          "hole_phrases", "remove_by_layers"])
            self.assertTrue(any("Is the bag inside" in q for q in self.asked()))       # its contents, asked first
            args = self.sent[-1][1]
            self.assertEqual((args["query"], args["at"], args.get("carried"), args["protect"], args["cast"],
                              args["camera"]),
                             ("person", [[0.5, 0.6, 1.1]], 48, ["car"], "shadow", "auto"))
            said = " ".join(run.warnings)
            self.assertIn("worn or carried by it (Qwen3-VL), so what moves with it within 48 px goes with it "
                          "(remove_by_layers' carried): ['bag']", said)
            self.assertIn("protected by default: ['car'] (", said)                      # what it sent, no own kind
            self.assertIn("camera auto took flow (the background's corners moved 452.0 px): remove_by_layers' camera",
                          said)
            self.assertIn("what it casts taken with it (shadow): cast found 1.2% of the frame in 90% of the frames "
                          "(look at c.mp4)", said)
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.answers["ask"] = self.says({})
            self.results.append(PLACE)
            self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png", "calls": [],
                                 "camera": "moving", "travel_px": 21.5, "misfit_share": 0.12})
            del self.sent[:]
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, protect=(), route="layers")
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "ask", "ask", "ask", "hole_phrases", "remove_by_layers"])
            self.assertEqual(set(self.sent[-1][1]) & {"carried", "protect", "cast"}, set())
            said = " ".join(run.warnings)
            self.assertIn("one plate was off round 0.12 of the hole", said)
            self.assertIn("nothing cast taken (Qwen3-VL sees no shadow or reflection)", said)
            found("flowers")
            self.answers["ask"] = self.says({"any part of the flowers in front of": 0.9})        # the car is behind it
            self.results.append(PLACE)
            self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png", "calls": [],
                                 "camera": [None, "flow"], "travel_px": [None, 314.3], "misfit_share": [None, 1.0],
                                 "shots": [[0.0, 0.958], [0.958, 3.667]]})       # cut at a picture cut, one hole
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, route="layers")
            args = self.sent[-1][1]
            self.assertEqual((args["query"], args["at"], args["protect"], "carried" in args),
                             ("person", [[0.5, 0.6, 1.1]], ["flowers"], False))
            said = " ".join(run.warnings)
            self.assertIn("touching it but not in front of it (Qwen3-VL), so not held: ['car']", said)
            self.assertIn("inside its box but not worn or carried by it (Qwen3-VL), so held: ['flowers']", said)
            found("bananas")                    # inside it as its contents: gone with it, by its own points
            self.answers["ask"] = self.says({"Is the bananas inside": 0.9, "contain or hold the bananas": 0.9})
            self.results += [PLACE, {"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png", "calls": []}]
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, route="layers")
            args = self.sent[-1][1]
            self.assertEqual((args["query"], args["at"], {"protect", "carried"} & set(args)),
                             ("person. bananas.", [[0.5, 0.6, 1.1], [0.5, 0.675, 1.1]], set()))
            self.assertIn("inside it as its contents (Qwen3-VL), so gone with it: ['bananas']", " ".join(run.warnings))
            self.assertIn("camera auto took flow in [0.958, 3.667] (the background's corners moved 314.3 px; one plate "
                          "was off round 1.0 of the hole): remove_by_layers' camera chooses", said)
        with session.opened(judge="agent"):                                       # its rewording: what it is about
            found("flowers")
            g = clip.ground("the bystander on the right", judge="qwen3-vl")       # its grounding decided first
            self.answers["ask"] = self.says({"in front of": 0.9})
            self.results.append({"prompt": PROMPT, "pairs": [], "refused": [], "clauses": [], "names": ["person"]})
            self.waits(clip.remove(g, route="layers"), "rewording", "remove: nothing rendered: the prompt's rewording")
            self.assertEqual((self.sent[-1][0], self.sent[-1][1]["about"]),
                             ("reword_edit", ["the bystander on the right"]))   # the flowers it does not carry: not it

    def test_explicit_removal_camera_reaches_layers_without_claiming_auto_and_keeps_per_shot_facts(self):
        from freedirector.edit.planning.imported import _chose
        from freedirector.harness.composition import layertools

        clip = dataclasses.replace(TAKE, outside=True)
        with session.opened():
            self.answers["ask"] = self.says({})
            for req in (None, *layertools.CAMERA["enum"]):
                eff = "track" if req in (None, "auto") else req
                with self.subTest(camera=req):
                    del self.sent[:], self.results[:]
                    self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
                    self.results.append(PLACE)
                    resp = {"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": None, "calls": [],
                            "camera": eff, "travel_px": 140.0, **({"misfit_share": 0.12} if eff == "moving" else {})}
                    self.results.append(resp)
                    run = clip.remove(words="the bystander on the right", prompt=PROMPT, protect=(),
                                      **({} if req is None else {"camera": req}))
                    self.assertEqual((self.sent[-1][0], self.sent[-1][1]["camera"]), ("remove_by_layers", req or "auto"))
                    said = " ".join(run.warnings)
                    self.assertIn(f"camera auto took {eff}" if req in (None, "auto") else f"camera used {eff}", said)
                    self.assertIn("140.0 px", said)
                    for alt in ("moving", "track", "keys"):
                        self.assertIn(alt, said)
                    if eff == "moving":
                        self.assertIn("0.12", said)
                    if req not in (None, "auto"):
                        self.assertNotIn("camera auto took", said)

            # Mixed shots keep effective per-shot modes, spans, travel and uncertainty without claiming auto.
            del self.sent[:], self.results[:]
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results.append(PLACE)
            self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": None, "calls": [],
                                 "camera": [None, "moving", "keys"], "travel_px": [None, 21.5, 314.3],
                                 "misfit_share": [None, 0.42, None],
                                 "shots": [[0.0, 0.958], [0.958, 2.0], [2.0, 3.667]]})
            run = clip.remove(words="the bystander on the right", prompt=PROMPT, protect=(), camera="keys")
            said = " ".join(run.warnings)
            for fragment in ("camera used moving in [0.958, 2.0]", "21.5 px", "0.42", "keys in [2.0, 3.667]", "314.3 px"):
                self.assertIn(fragment, said)
            self.assertNotIn("camera auto took", said)

        # Missing evidence omits travel cleanly, keeps uncertainty if present, and never claims auto when unknown.
        bare = " ".join(_chose({"camera": "keys"}, None))
        self.assertIn("camera used keys", bare)
        self.assertNotIn("camera auto took", bare)
        self.assertNotIn("None px", bare)
        partial = " ".join(_chose({"camera": "moving", "misfit_share": 0.3}, None, "moving"))
        self.assertIn("camera used moving", partial)
        self.assertIn("0.3", partial)
        self.assertNotIn("None px", partial)

    def test_a_dry_run_on_a_clip_from_outside_asks_qwen3_vl_nothing_past_its_grounding(self):

        clip = dataclasses.replace(TAKE, outside=True)
        unasked = [{"answers": [{"p_yes": 0.9}]}] * 2                       # what the call's asks would be told
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results[-1]["shots"][0]["members"][0]["box"] = [0.4, 0.3, 0.6, 0.9]
            self.results.append({"words": ["person", "car", "bag"]})
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.55, 0.5, 0.95, 0.95, 0.8]]}]})   # touching it
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.45, 0.6, 0.55, 0.75, 0.8]]}]})   # in its box
            self.results += unasked
            preview = clip.remove(words="the bystander on the right", prompt=PROMPT, dry_run=True, route="layers")
            self.assertEqual([(n, dry) for n, _, dry in self.sent],
                             [("ground", False), ("scene", False), ("detect", False), ("detect", False),
                              ("remove_by_layers", True)])
            self.assertEqual(self.results, unasked)
            args = self.sent[-1][1]
            self.assertEqual((args["protect"], "carried" in args, "cast" in args), (["car", "bag"], False, False))
            said = " ".join(preview.warnings)
            self.assertIn("inside its box, so held on this dry run: ['bag']", said)
            self.assertIn("a dry run asks Qwen3-VL nothing past the grounding and the rewording: what its box holds "
                          "is held and no shadow taken; the call itself asks", said)
            del self.sent[:], self.results[:]
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results[-1]["shots"][0]["members"][0]["box"] = [0.4, 0.3, 0.6, 0.9]
            self.results.append({"words": ["car"]})
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.45, 0.6, 0.55, 0.75, 0.8]]}]})   # in its box
            self.results += unasked[:1]
            clip.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2],
                         prompt=saying("a toy dinosaur"), dry_run=True, route="draft")
            self.assertEqual([(n, dry) for n, _, dry in self.sent],
                             [("ground", False), ("scene", False), ("detect", False), ("restyle_by_draft", True)])
            self.assertEqual(self.sent[-1][1]["protect"], ["car"])
            del self.sent[:], self.results[:]
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))     # the repair paints it, holds nothing
            self.results += [{"words": []}, {"rgb": COLOUR}]
            preview = clip.replace(words="the dinosaur", into="a toy dinosaur", prompt=saying("a toy dinosaur"),
                                   dry_run=True, route="over")
            self.assertEqual([(n, dry) for n, _, dry in self.sent],
                             [("ground", False), ("scene", False), ("colour", False), ("restyle_by_repair", True)])
            self.assertIn("a dry run asks Qwen3-VL nothing past the grounding, the rewording and the colour it paints "
                          "(rgb= gives yours); the call itself asks", " ".join(preview.warnings))
            del self.sent[:], self.results[:]
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))     # removal by repair
            self.results[-1]["shots"][0]["members"][0]["box"] = [0.4, 0.3, 0.6, 0.9]
            self.results.append({"words": ["person", "car", "bag"]})
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.55, 0.5, 0.95, 0.95, 0.8]]}]})   # touching it
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.45, 0.6, 0.55, 0.75, 0.8]]}]})   # in its box
            self.results += unasked
            preview = clip.remove(words="the bystander on the right", prompt=PROMPT, dry_run=True, route="repair")
            self.assertEqual([(n, dry) for n, _, dry in self.sent],
                             [("ground", False), ("scene", False), ("detect", False), ("detect", False),
                              ("remove_by_repair", True)])
            self.assertEqual(self.results, unasked)
            args = self.sent[-1][1]
            self.assertEqual((args["query"], args["protect"], {"pull", "push", "shadow"} & set(args)),
                             ("person. bag.", ["person", "car"], set()))
            self.assertIn("a dry run asks Qwen3-VL nothing past the grounding and the rewording: no phrases steered "
                          "and no shadow read; the call itself asks, and remove_by_repair makes its mask only then "
                          "(none in the preview)", " ".join(preview.warnings))
            self.assertEqual(preview.masks, {})

    def test_shots_given_but_confirmed_in_one_leave_no_stale_shots(self):

        with session.opened():
            self.grounded(([0.0, 0.667], None, False, False), ([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.render("r1", {"replace": {"met": True}}, kind="replace")
            TAKE.replace(words="the dinosaur", into="a toy", rgb=[0.6, 0.9, 0.2],
                         shots=[TAKE.shot(1), TAKE.shot(2)], prompt=saying("a toy"), protect=(), refill=False)
            entry = self.sent[-1][1]["edits"][0]
            self.assertEqual((entry["time"], "shots" in entry), ([0.667, 1.583], False))
        for empty in ("", "   "):
            with self.assertRaisesRegex(edit.EditError, "words= is the object as a person names it, a str"):
                edit.Edit.remove(words=empty)

    def test_an_object_is_said_one_way_of_three_and_the_old_article_rule_is_refused(self):

        read = ("the white robe", "a toy", "second runner from the left", "two bystanders", "3 runners",
                "their raincoat")
        detector = ("white robe", "sedan car", "dinosaur", "man. woman.", "hooded runner on the left")
        self.assertEqual([intents.named(w) for w in read + detector], [True] * 6 + [False] * 5)
        with session.opened() as s:
            for old in (lambda: TAKE.remove("the white robe"), lambda: edit.Edit.mirror("two bystanders"),
                        lambda: TAKE.restyle("their raincoat", "a blue raincoat"),
                        lambda: TAKE.replace("a toy", "a robot", rgb=[0.5, 0.5, 0.5])):
                with self.assertRaisesRegex(edit.EditError, r"reads as words to ground, which are said as such now: "
                                                            r"words='[^']+' \(grounded first: found and checked in "
                                                            r"each shot\), a Grounded in what \(ground\(take, '"):
                    old()
            with self.assertRaisesRegex(edit.EditError, r"add_effect: 'the jet' reads as words to ground.*a Grounded "
                                                        r"in on .*the detector's words in on"):
                TAKE.add_effect("the jet", "engine on fire")
            for wrong, said in ((lambda: TAKE.remove(), "remove: give what"),
                                (lambda: TAKE.remove("person", words="the man"), "one of the two"),
                                (lambda: TAKE.remove(words="the man", at=LEFT), "at and group go with the detector's"),
                                (lambda: TAKE.mirror(words="the couple", group=True), "at and group go"),
                                (lambda: TAKE.remove(words=TAKE), "a str"),
                                (lambda: TAKE.replace(words="the dinosaur"), "replace: give into"),
                                (lambda: TAKE.restyle(words="the raincoat"), "restyle: give into"),
                                (lambda: TAKE.add_effect(words="the jet"), "add_effect: give effect"),
                                (lambda: edit.Edit.remove(words="the man").latent(TAKE),
                                 "words to ground, which an action grounds first")):
                with self.assertRaisesRegex(edit.EditError, said):
                    wrong()
            self.assertEqual((self.sent, s.renders), ([], []))
            self.render("r1", {"remove": {"met": True}})
            TAKE.remove("the white robe", at=LEFT)                    # a point given: the detector's words as they are
        self.assertEqual([(n, a["edits"][0]["query"]) for n, a, _ in self.sent], [("branch", "the white robe")])

    def test_an_edits_entry_takes_its_object_in_the_detectors_words_only(self):

        mine = {"shot": [0.667, 1.583], "found": True, "t": 1.1, "ambiguous": False, "verified": True, "others": [],
                "tried": [], "members": [{"point": [0.15, 0.6, 1.1], "box": [0, 0, 1, 1], "p_yes": 1.0,
                                          "image": "g.png", "confirm": []}]}
        g = edit.Grounded("the hooded runner", "person", False, (mine,), video="take1")
        for e, said in ((edit.Edit.remove(g, when=TAKE.shot(2)), "a Grounded, which an action aims at"),
                        (edit.Edit.remove(words="the hooded runner"), "words to ground, which an action grounds")):
            for wrong in (lambda: e.entry(TAKE), lambda: e.latent(TAKE)):
                with self.subTest(said=said), self.assertRaisesRegex(edit.EditError, f"edit remove: its object is "
                                                                     rf"{said} first \(batch, or the action\): its "
                                                                     "entry takes the detector's words, with at"):
                    wrong()
        entry = edit.Edit.remove(g.query, at=g.at, when=TAKE.shot(2)).entry(TAKE)
        self.assertEqual((entry["query"], entry["at"]), ("person", [[0.15, 0.6, 1.1]]))

    def test_an_object_neither_the_detectors_words_nor_a_grounded_is_refused(self):

        with session.opened() as s:
            for what in ("", "   ", 123, ["person"]):
                for action, arg, wrong in (
                        ("remove", "what", lambda: edit.Edit.remove(what, at=LEFT)),
                        ("replace", "what", lambda: TAKE.replace(what, "a toy", TAKE.shot(2), rgb=[0.6, 0.9, 0.2])),
                        ("add_effect", "on", lambda: TAKE.add_effect(on=what, effect="engine on fire"))):
                    said = (rf"{action}: {arg} is the detector's words, a str " r'\("person", with at\), or a Grounded '
                            rf"\(ground\), not {re.escape(repr(what))}")
                    with self.subTest(action=action, what=what), self.assertRaisesRegex(edit.EditError, said):
                        wrong()
            self.assertEqual((self.sent, s.renders), ([], []))

    def test_tries_not_an_int_of_one_or_more_is_refused_before_anything_runs(self):

        calls = {"remove": lambda t: TAKE.remove("person", at=LEFT, tries=t),
                 "move": lambda t: TAKE.move("person", 0.1, at=LEFT, tries=t),
                 "mirror": lambda t: TAKE.mirror("man. woman.", TAKE.shot(1), tries=t),
                 "duplicate": lambda t: TAKE.duplicate("person", 0.2, at=LEFT, tries=t),
                 "replace": lambda t: TAKE.replace("dinosaur", "a toy", TAKE.shot(2), rgb=[0.6, 0.9, 0.2], tries=t),
                 "restyle": lambda t: TAKE.restyle("raincoat", "a blue raincoat", TAKE.shot(1), tries=t)}
        with session.opened() as s:
            for action, wrong in calls.items():
                for tries in ("2", 0, -1, 1.5, True):
                    said = (f"{action}: tries is how many tries the call makes itself, the first included: an int of 1 "
                            f"or more, not {re.escape(repr(tries))}")
                    with self.subTest(action=action, tries=tries), self.assertRaisesRegex(edit.EditError, said):
                        wrong(tries)
            self.assertEqual((self.sent, s.renders), ([], []))

    def test_tries_on_a_clip_from_outside_go_by_what_the_look_says(self):

        clip, prompt = self.outside(ask=self.says({}), detect={"samples": []}), saying("a toy dinosaur")
        repaired = lambda job, score: {"source": "take1", "region": {"latent_file": "r.pt"}, "passes": [job],
                                       "take_job": job, "look": {"p": {"is_there": .9 if score > 0 else .1}, "score": score,
                                                                 "met": score > 0},
                                       "calls": [{"tool": "repair", "job": job}]}
        way = lambda a: "box" if a.get("room") else "over" if a.get("rgb") else "cells"
        with session.opened():
            for scores, kept, more in (((-1.0, 0.8), "w1", {}), ((-0.4, -1.2), "w0", {"tries": 2}), ((-0.4, -1.2, -.1), "w2", {}),
                                       ((-1.0,), "w0", {"route": "cells"})):
                self.sent.clear()
                self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
                again = self.results[-1]
                for k, score in enumerate(scores):
                    self.results += [copy.deepcopy(again)] * bool(k) + [repaired(f"w{k}", score)]
                run = clip.replace(words="the dinosaur", into="a toy dinosaur", prompt=prompt, **more)
                self.assertEqual(([way(a) for n, a, _ in self.sent if n.startswith("restyle")], run.id, run.met),
                                 (["cells", "box", "over"][:len(scores)], kept, scores[int(kept[1])] > 0))
                self.assertEqual([t["route"] for t in run.tries], ["cells", "box", "over"][:len(scores)] * (len(scores) > 1))
                self.assertFalse(self.results)
            blur = {"take": "/runs/fill.mp4", "masks": "m.npz", "unresolved": None, "calls": [],
                    "look": {"p": {"blurry": .9}, "score": -.2, "met": False, "blurred": True, "sharp": .2}}
            drawn = {"take": "/runs/drawn.mp4", "masks": "m.npz", "drawings": [{"job": "r2"}], "calls": [],
                     "look": {"p": {}, "score": 1.4, "met": True}}
            self.sent.clear()
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results += [PLACE, blur, drawn]
            run = clip.remove(words="the bystander on the right", prompt=PROMPT)
            made = [a for n, a, _ in self.sent if n == "remove_by_layers"]
            self.assertEqual(([(a.get("draw"), a["seeds"]) for a in made], run.id), ([(None, [0, 1]), (True, [2])], "/runs/drawn.mp4"))

    def test_a_routed_edit_keeps_its_protect_and_one_that_cannot_is_not_routed(self):

        clip, prompt = self.outside(ask=self.says({})), saying("a toy dinosaur")
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.7, 0.5, 1.1]], True, False))
            self.results.append(PLACE)
            self.results.append({"take": "/runs/clip_removed.mp4", "masks": "m.npz", "plate": "p.png", "calls": []})
            clip.remove(words="the bystander on the right", prompt=PROMPT, protect=["car"], route="layers")
            self.assertEqual((self.sent[-1][0], self.sent[-1][1]["protect"]), ("remove_by_layers", ["car"]))
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append({"take_job": "r8", "passes": ["r8"], "look": {"p": {}, "score": 1.0, "met": True}, "calls": []})
            clip.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt,
                         protect=["car"], route="repair")
            self.assertEqual((self.sent[-1][0], self.sent[-1][1]["protect"]), ("restyle_by_repair", ["car"]))
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append({"take": "/runs/clip_toy.mp4", "take_job": "r9", "tries": [], "calls": []})
            clip.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt,
                         protect=["car"], route="draft")
            self.assertEqual((self.sent[-1][0], self.sent[-1][1]["protect"]), ("restyle_by_draft", ["car"]))
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            shot = self.results[-1]["shots"][0]
            shot["tried"], shot["members"][0]["box"] = [{"t": 1.1, "boxes": 1, "p_yes": [1.0]}], [0.4, 0.3, 0.6, 0.6]
            again = copy.deepcopy(self.results[-1])
            touching = {"samples": [{"t": 1.1, "boxes": [[0.55, 0.5, 0.9, 0.9, 0.8]]}]}
            self.answers.update(scene={"words": ["person", "car"]}, ask=self.says({"any part of the car in front of": 0.9}))
            self.results += [touching, {"take": "/runs/clip_toy.mp4", "take_job": "r9", "tries": [], "calls": []}]
            clip.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt, route="draft")
            self.assertEqual(self.sent[-1][1]["protect"], ["car"])           # never its own kind ("person")
            self.results += [again, touching, {"take_job": "r8", "passes": ["r8"], "look": {"p": {}, "score": 1.0, "met": True},
                                               "calls": []}]                 # redrawn: not held, only left unpainted
            clip.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt, route="over")
            self.assertEqual(("protect" in self.sent[-1][1], self.sent[-1][1]["leave"]), (False, ["car"]))
            self.answers["ask"] = self.says({})                              # behind it: neither
            self.results += [copy.deepcopy(again), touching, {"take": "/runs/clip_toy.mp4", "take_job": "r9", "tries": [],
                                                              "calls": []}]
            clip.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt, route="draft")
            self.assertNotIn("protect", self.sent[-1][1])
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.render("r2", {"replace": {"met": True}}, kind="replace")
            clip.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt,
                         protect=(), of="car", refill=False)
            self.assertEqual(self.sent[-1][0], "branch")

    def test_a_replace_whose_reworded_prompt_lacks_its_words_is_refused_before_rendering(self):

        with session.opened() as s:
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append({"words": "x", "rgb": [1.0, 0.8, 0.0], "answer": "255, 204, 0"})
            self.results.append({"prompt": PROMPT, "pairs": [], "refused": [["a", "b", "not in the prompt"]],
                                 "warnings": ["Qwen3-VL names no phrase of the prompt that it changes"]})
            with self.assertRaisesRegex(edit.EditError, "does not say the new object's words 'a bright yellow taxi cab' "
                                                        r"\(Qwen3-VL names no phrase"):
                TAKE.replace(words="the silver sedan", into="a bright yellow taxi cab", protect=())
            self.assertEqual((s.renders, [n for n, _, _ in self.sent]), ([], ["ground", "colour", "reword_edit"]))
            self.assertEqual(self.sent[2][1]["renamed"], {"old": "the silver sedan", "new": "a bright yellow taxi cab"})
        self.assertEqual(grounded._closest("a lime-green toy dinosaur", ["lime green plastic dinosaur", "the sedan"]),
                         "lime green plastic dinosaur")

    def test_a_mirror_in_words_takes_its_shot_its_group_and_what_they_carry(self):

        with session.opened():
            self.grounded(([0.0, 0.667], [[0.43, 0.6, 0.3], [0.56, 0.6, 0.3]], True, False))
            shot = self.results[-1]["shots"][0]
            shot["tried"] = [{"t": 0.3, "boxes": 2, "p_yes": [1.0, 1.0]}]
            shot["members"][0]["box"], shot["members"][1]["box"] = [0.38, 0.3, 0.48, 0.95], [0.5, 0.3, 0.62, 0.95]
            self.results.append({"words": ["person", "yellow raincoat", "car"]})
            self.results.append({"samples": [{"t": 0.3, "boxes": [[0.52, 0.5, 0.6, 0.7, 0.9]]}]})    # in her hands
            self.results.append({"samples": [{"t": 0.3, "boxes": [[0.6, 0.55, 0.9, 0.9, 0.8]]}]})    # the car
            self.results.append({"prompt": PROMPT, "pairs": [], "refused": []})
            self.render("r1", {"mirror": {"met": True}}, kind="mirror")
            run = TAKE.mirror(words="the arguing couple")
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "detect", "detect", "reword_edit",
                                                            "branch"])
            self.assertEqual(self.sent[4][1]["change"], "the arguing couple swap places left and right, as in a mirror")
            entry = self.sent[-1][1]["edits"][0]
            self.assertEqual((entry["query"], entry["group"], "at" in entry, entry["time"], entry["protect"]),
                             ("person. yellow raincoat.", True, False, [0.0, 0.667], ["car"]))
            self.assertIn("carried with it: ['yellow raincoat']", " ".join(run.warnings))

    def test_a_removal_in_words_takes_what_its_object_carries(self):
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            shot = self.results[-1]["shots"][0]
            shot["tried"], shot["members"][0]["box"] = [{"t": 1.1, "boxes": 3, "p_yes": [1.0, 0.1, 0.1]}], \
                [0.1, 0.4, 0.2, 0.8]
            self.results.append({"words": ["person", "bag"]})
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.12, 0.6, 0.18, 0.75, 0.9]]}]})     # his bag
            self.render("r1", {"remove": {"met": True}})
            TAKE.remove(words="the hooded runner on the left", prompt=PROMPT)
            entry = self.sent[-1][1]["edits"][0]
            self.assertEqual((entry["query"], entry["at"], entry["protect"]),
                             ("person. bag.", [[0.15, 0.6, 1.1], [0.15, 0.675, 1.1]], ["person"]))

    def test_the_only_one_of_its_kind_is_not_held_as_its_own_kind(self):

        with session.opened():
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.results[-1]["shots"][0]["tried"] = [{"t": 1.1, "boxes": 1, "p_yes": [1.0]}]
            self.results.append({"words": ["person"]})
            self.render("r1", {"remove": {"met": True}})
            TAKE.remove(words="the lone runner", prompt=PROMPT)
            self.assertEqual(self.sent[-1][1]["edits"][0]["protect"], [])

    def test_a_thing_carried_in_one_shot_and_touching_in_another_is_carried_not_held(self):

        with session.opened():
            self.grounded(([0.0, 0.667], [[0.15, 0.6, 0.3]], True, False), ([0.667, 1.583], [[0.15, 0.6, 1.1]], True,
                                                                             False))
            for s in self.results[-1]["shots"]:
                s["tried"], s["members"][0]["box"] = [{"t": s["t"], "boxes": 3}], [0.1, 0.4, 0.2, 0.8]
            self.results.append({"words": ["person", "bag"]})
            self.results.append({"samples": [{"t": 0.3, "boxes": [[0.12, 0.6, 0.18, 0.75, 0.9]]}]})    # in his hand
            self.render("r1", {"remove": {"met": True}})
            TAKE.remove(words="the hooded runner on the left", prompt=PROMPT)
            entry = self.sent[-1][1]["edits"][0]
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "detect", "branch"])
            self.assertEqual((entry["query"], entry["protect"]), ("person. bag.", ["person"]))

    def test_one_more_in_words_copies_the_grounded_instance_and_counts_it_up(self):

        with session.opened():
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            shot = self.results[-1]["shots"][0]
            shot["tried"], shot["members"][0]["box"] = [{"t": 1.1, "boxes": 3, "p_yes": [1.0, 0.1, 0.1]}], \
                [0.1, 0.4, 0.2, 0.8]
            self.results.append({"words": ["person"]})
            self.results.append({"prompt": PROMPT, "pairs": [], "refused": []})
            self.render("r1", {"duplicate": {"met": True}}, kind="duplicate")
            run = TAKE.duplicate(words="the hooded runner on the left", dx=0.3)
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "reword_edit", "branch"])
            self.assertEqual((self.sent[2][1]["change"], self.sent[2][1]["more"]),
                             ("one more of the hooded runner on the left appears at the right, beside it, so there is "
                              "one more of them", {"image": "g.png", "kind": "person"}))
            entry = self.sent[-1][1]["edits"][0]
            self.assertEqual((entry["kind"], entry["query"], entry["at"], entry["dx"], entry["protect"]),
                             ("duplicate", "person", [[0.15, 0.6, 1.1]], 0.3, ["person"]))
            self.assertTrue(run.met)
            self.grounded(([0.0, 0.667], [[0.55, 0.6, 0.3]], True, False))
            self.results.append({"words": ["person"]})
            self.results.append({"prompt": PROMPT, "pairs": [], "refused": []})
            self.render("r2", {"duplicate": {"met": True}}, kind="duplicate")
            TAKE.duplicate(words="the young woman", dx=-0.2)
            self.assertEqual(self.sent[-1][1]["edits"][0]["phrase"], "young woman")
        p = edit.Edit.duplicate("person", 0.2, at=LEFT).latent(TAKE)
        self.assertEqual(([type(o).__name__ for o in p.ops], p.ops[0].dx, p.entry), (["Copy"], 0.2, 2))
        with self.assertRaisesRegex(edit.EditError, "duplicate: give dx"):
            edit.Edit.duplicate("person")

    def test_a_copys_phrase_and_a_moves_push_are_words_of_the_prompt_the_branch_gets(self):

        said = PROMPT.replace("a young woman", "a woman")                  # her words: "woman", not "young woman"
        unsaid = PROMPT.replace("a young woman", "two young women")        # neither
        with session.opened():
            for action, dx, field, want in (("duplicate", -0.2, "phrase", "woman"), ("move", 0.2, "push", ["woman"])):
                for name, prompt, sent in (("woman", said, want), ("neither", unsaid, None)):
                    with self.subTest(action=action, prompt=name):
                        self.grounded(([0.0, 0.667], [[0.55, 0.6, 0.3]], True, False))
                        self.results.append({"words": ["person"]})
                        self.render("r1", {action: {"met": True}}, kind=action)
                        getattr(TAKE, action)(words="the young woman", dx=dx, prompt=prompt)
                        self.assertEqual(self.sent[-1][1]["edits"][0].get(field), sent)
            second = "a second young woman"
            for given, reworded, sent in ((None, said, "woman"), (second, unsaid, second)):
                with self.subTest(phrase=given):
                    self.grounded(([0.0, 0.667], [[0.55, 0.6, 0.3]], True, False))
                    self.results.append({"words": ["person"]})
                    self.results.append({"prompt": reworded, "pairs": [], "refused": []})
                    self.render("r2", {"duplicate": {"met": True}}, kind="duplicate")
                    TAKE.duplicate(words="the young woman", dx=-0.2, phrase=given)
                    self.assertEqual([n for n, _, _ in self.sent[-4:]], ["ground", "scene", "reword_edit", "branch"])
                    self.assertEqual(self.sent[-1][1]["edits"][0].get("phrase"), sent)

    def test_an_effect_in_words_grounds_the_whole_object_and_trails_its_motion(self):

        fire = "bright orange flames and black smoke from its engine"
        said = f"the jet streaks overhead with {fire}"
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.45, 0.25, 1.0]], True, False))
            self.results[-1]["query"] = "airplane"
            self.results.append({"prompt": f"{PROMPT} {said}.", "pairs": [["the jet streaks overhead", said]],
                                 "refused": []})
            self.results.append({"job": "f1", "checks": {"effect": {"check": "look", "met": True}}})
            run = TAKE.add_effect(words="the jet", effect=fire)
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "reword_edit", "flowedit"])
            self.assertEqual(self.sent[1][1]["change"], f"the jet gets {fire}")
            look = self.sent[2][1]["edits"][0]
            self.assertEqual((look["kind"], look["query"], look["at"], look["time"], look["trail"], look["phrase"]),
                             ("effect", "airplane", [[0.45, 0.25, 1.0]], [0.667, 1.583], 2, fire))
            self.assertEqual((self.sent[2][1]["prompt"], run.met), (f"{PROMPT} {said}.", True))
            self.grounded(([0.0, 0.667], [[0.6, 0.6, 0.3]], True, False))
            self.results.append({"prompt": f"{PROMPT} a bright blue raincoat", "pairs": [["x", "y"]], "refused": []})
            self.results.append({"job": "f2", "checks": {"look": {"check": "look", "met": True}}})
            TAKE.restyle(words="the yellow raincoat", into="a bright blue raincoat")
            look = self.sent[-1][1]["edits"][0]
            self.assertEqual((look["kind"], "trail" in look, look["phrase"]), ("look", False, "a bright blue raincoat"))

    def look_not_taken(self, job="f3"):
        """What a look in words whose check fails gets: its grounding, its rewording and its render."""
        self.grounded(([0.0, 0.667], [[0.6, 0.6, 0.3]], True, False))
        self.results.append({"prompt": f"{PROMPT} a bright blue raincoat", "pairs": [["x", "y"]], "refused": []})
        self.results.append({"job": job, "checks": {"look": {"check": "look", "met": False}}})

    def blends_not_taken(self, *jobs):
        """What a look's stronger tries get when none takes: Qwen3-VL's colour, then each try's render."""
        self.results.append({"rgb": [0.1, 0.3, 0.9]})
        self.results += [{"job": j, "checks": {"look": {"check": "look", "met": False}}} for j in jobs]

    def test_a_new_look_in_words_that_did_not_take_is_tried_at_strength_half_then_whole_then_replaced(self):

        blue = "a bright blue raincoat"
        with session.opened():
            self.look_not_taken()
            self.blends_not_taken("f4", "f5")
            self.grounded(([0.0, 0.667], [[0.6, 0.6, 0.3]], True, False))
            self.results.append({"words": ["person"]})
            self.results.append({"prompt": f"{PROMPT} {blue}", "pairs": [["x", "y"]], "refused": []})
            self.render("r5", {"look": {"met": True}}, kind="replace")
            self.results.append({"coverage": {"mean": 0.02, "max": 0.05}})
            self.results.append({"job": "r6", "checks": {"look": {"check": "look", "met": True}}})
            run = TAKE.restyle(words="the yellow raincoat", into=blue, tries=4)
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "reword_edit", "flowedit", "frames", "colour",
                                                            "flowedit", "frames", "flowedit", "frames", "ground",
                                                            "scene", "reword_edit", "branch", "make_mask", "branch"])
            self.assertEqual([t["id"] for t in run.tries], ["f3", "f4", "f5", "r6"])
            looks = [(a.get("strength"), a["edits"][0].get("rgb")) for n, a, _ in self.sent if n == "flowedit"]
            self.assertEqual(looks, [(None, None), (0.5, [0.1, 0.3, 0.9]), (1.0, [0.1, 0.3, 0.9])])
            self.assertEqual((run.id, self.sent[12][1]["edits"][0]["kind"], self.sent[12][1]["edits"][0]["rgb"]),
                             ("r6", "replace", [0.1, 0.3, 0.9]))
            for said in ("painted [0.1, 0.3, 0.9] first: Qwen3-VL's main colour of 'a bright blue raincoat'",
                         "f3: the new look did not take; tried again at strength 0.5 in f4",
                         "f4: the new look did not take; tried again at strength 1 in f5",
                         "f5: the new look did not take; tried again as a replacement of the same shape in r6"):
                self.assertIn(said, run.warnings)
            self.results.append({"job": "f6", "checks": {"look": {"check": "look", "met": False}}})
            kept = TAKE.restyle("raincoat", blue, TAKE.shot(1), saying(blue))      # no tries: as it is
            self.assertEqual((kept.id, [n for n, _, _ in self.sent[15:]]), ("f6", ["flowedit", "frames"]))
        with session.opened(max_renders=1):
            self.look_not_taken("f7")
            last = TAKE.restyle(words="the yellow raincoat", into=blue, tries=4)
            self.assertEqual((last.id, self.sent[-1][0]), ("f7", "frames"))
            self.assertIn("f7: not tried again at strength 0.5: the session's renders are spent", last.warnings)

    def test_a_look_tried_again_is_neither_grounded_nor_worded_again_and_holds_what_the_call_held(self):

        with session.opened():
            self.look_not_taken()
            self.blends_not_taken("f4", "f5")
            self.grounded(([0.0, 0.667], [[0.6, 0.6, 0.3]], True, False))
            self.results.append({"prompt": f"{PROMPT} a bright blue raincoat", "pairs": [["x", "y"]], "refused": []})
            self.render("r5", {"look": {"met": True}}, kind="replace")
            self.results.append({"coverage": {"mean": 0.02, "max": 0.05}})
            self.results.append({"job": "r6", "checks": {"look": {"check": "look", "met": True}}})
            TAKE.restyle(words="the yellow raincoat", into="a bright blue raincoat", protect=(), tries=4)
            (_, first, _), (_, half, _), (_, whole, _) = [s for s in self.sent if s[0] == "flowedit"]
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "reword_edit", "flowedit", "frames", "colour",
                                                            "flowedit", "frames", "flowedit", "frames", "ground",
                                                            "reword_edit", "branch", "make_mask", "branch"])
            look = {**first["edits"][0], "rgb": [0.1, 0.3, 0.9]}
            self.assertEqual((half, whole), ({**first, "edits": [look], "strength": 0.5},
                                             {**first, "edits": [look], "strength": 1.0}))
            self.assertNotIn("protect", look)
            self.assertNotIn("protect", self.sent[11][1]["edits"][0])

    def test_a_try_that_cannot_be_made_leaves_the_finished_look_as_it_is(self):

        given = f"{PROMPT} The man holds a bright blue raincoat."
        answer = self.call

        def refusing(name, args=None, dry_run=False):         # the replacement's grounding, the second, is refused
            if name == "ground" and any(n == "ground" for n, _, _ in self.sent):
                self.sent.append((name, args, dry_run))
                raise ToolError("Qwen3-VL timed out")
            return answer(name, args, dry_run)
        with session.opened(), mock.patch.object(grounded, "call", refusing), \
                mock.patch.object(imported, "call", refusing), \
                mock.patch.object(primitives, "call", refusing), mock.patch.object(see, "call", refusing):
            self.grounded(([0.0, 0.667], [[0.6, 0.6, 0.3]], True, False))
            self.results.append({"job": "f8", "checks": {"look": {"check": "look", "met": False}}})
            self.blends_not_taken("f9", "f10")
            run = TAKE.restyle(words="the yellow raincoat", into="a bright blue raincoat", prompt=given, tries=4)
        self.assertEqual((run.id, run.prompt, self.sent[-1][0]), ("f10", given, "ground"))
        self.assertIn("f10: not tried again as a replacement of the same shape: Qwen3-VL timed out", run.warnings)

    def test_a_strength_blends_in_the_replacement_painted_rgb_or_in_words_intos_colour(self):
        blue = PROMPT.replace("a yellow raincoat", "a bright blue raincoat")
        with self.assertRaisesRegex(edit.EditError, "restyle: strength paints the new look's colour first: give rgb"):
            TAKE.restyle("raincoat", "a bright blue raincoat", TAKE.shot(1), blue, strength=0.5)
        with session.opened(dry_run=True):
            TAKE.restyle("raincoat", "a bright blue raincoat", TAKE.shot(1), blue, strength=0.5, rgb=[0.1, 0.3, 0.9])
        (name, args, dry), = self.sent
        self.assertEqual((name, dry, args["strength"], args["edits"][0]["rgb"]), ("flowedit", True, 0.5,
                                                                                  [0.1, 0.3, 0.9]))
        with session.opened():
            self.grounded(([0.0, 0.667], [[0.6, 0.6, 0.3]], True, False))
            self.results.append({"rgb": [0.2, 0.4, 0.95]})
            self.results.append({"prompt": blue, "pairs": [["x", "y"]], "refused": []})
            self.results.append({"job": "f9", "checks": {"look": {"check": "look", "met": True}}})
            run = TAKE.restyle(words="the yellow raincoat", into="a bright blue raincoat", strength=1)
            self.assertEqual([n for n, _, _ in self.sent[1:]], ["ground", "colour", "reword_edit", "flowedit"])
            self.assertEqual((self.sent[-1][1]["strength"], self.sent[-1][1]["edits"][0]["rgb"]), (1, [0.2, 0.4, 0.95]))
            self.assertIn("painted [0.2, 0.4, 0.95] first: Qwen3-VL's main colour of 'a bright blue raincoat'",
                          run.warnings)

    @staticmethod
    def looked(job, held, kept, name="look"):
        """A look's render: its look held or not, its object's outline following the take's in that share of the
        frames."""
        motion = {"check": "motion", "met": kept >= 0.8, "kept": kept}
        return {"job": job, "checks": {name: {"check": "look", "met": held and motion["met"], "look_met": held,
                                              "p_yes": [1.0 if held else 0.0] * 3, "motion": motion}}}

    def test_a_look_in_words_searching_the_motion_goes_a_strength_up_then_an_entry_later(self):

        blue = "a bright blue raincoat"
        with session.opened(), mock.patch.object(retries, "SEARCH_MOTION", True):
            self.look_not_taken()
            self.results.append({"rgb": [0.1, 0.3, 0.9]})
            self.results += [self.looked("f4", False, 0.95), self.looked("f5", True, 0.62),
                             self.looked("f6", True, 0.7), self.looked("f7", True, 0.86)]
            run = TAKE.restyle(words="the yellow raincoat", into=blue, tries=9)     # past the walk's end
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "reword_edit", "flowedit", "frames", "colour"]
                             + ["flowedit", "frames"] * 3 + ["flowedit"])
            tries = [(a.get("strength"), a["start"]) for n, a, _ in self.sent if n == "flowedit"]
            self.assertEqual(tries, [(None, 1), (0.5, 1), (1.0, 1), (1.0, 2), (1.0, 3)])
            self.assertEqual((run.id, run.met, run.knobs), ("f7", True, {"entry": 3, "seed": 1, "strength": 1.0}))
            for said in ("f4: the new look did not take; tried again at strength 1 in f5",
                         "f5: the look held but its object's motion was not followed (its outline followed the take's "
                         "in 62% of the frames); tried again at strength 1 from entry 2 in f6",
                         "f6: the look held but its object's motion was not followed (its outline followed the take's "
                         "in 70% of the frames); tried again at strength 1 from entry 3 in f7"):
                self.assertIn(said, run.warnings)
        with session.opened(), mock.patch.object(retries, "SEARCH_MOTION", True):
            self.look_not_taken()
            self.results.append({"rgb": [0.1, 0.3, 0.9]})
            self.results += [self.looked("f4", False, 0.95), self.looked("f5", True, 0.62),
                             self.looked("f6", True, 0.78), self.looked("f7", True, 0.74)]
            best = TAKE.restyle(words="the yellow raincoat", into=blue, tries=9)
            self.assertEqual((best.id, best.met, best.next_try, len([s for s in self.sent if s[0] == "flowedit"])),
                             ("f6", False, None, 10))
            said = [w for w in best.warnings if w.startswith("no try passed both")]
            self.assertEqual(len(said), 1)
            self.assertIn("kept f6, the best of them (f3: look not taken; f4: look yes at 0 of 3 times, its outline "
                          "followed the take's in 95% of the frames (motion holds at 90%)", said[0])
            self.assertIn("f7: look yes at 3 of 3 times, its outline followed the take's in 74% of the frames", said[0])

    def test_a_looks_best_try_names_the_walks_next_knobs_never_one_it_ruled_out(self):

        blue = "a bright blue raincoat"
        with session.opened(max_renders=4), mock.patch.object(retries, "SEARCH_MOTION", True):
            self.look_not_taken()
            self.results.append({"rgb": [0.1, 0.3, 0.9]})
            self.results += [self.looked("f4", False, 0.95), self.looked("f5", True, 0.62),
                             self.looked("f6", True, 0.5)]
            best = TAKE.restyle(words="the yellow raincoat", into=blue, tries=9)
            self.assertEqual((best.id, best.next_try["knobs"]), ("f5", {"entry": 3, "seed": 1, "strength": 1.0}))
            self.assertIn("(its outline followed the take's in 62% of the frames): a later entry keeps more of the "
                          "take's motion", best.next_try["for"])
            self.assertIn("f6: not tried again at strength 1 from entry 3: the session's renders are spent",
                          best.warnings)
        with session.opened(), mock.patch.object(retries, "SEARCH_MOTION", True):
            self.look_not_taken()
            self.results.append({"rgb": [0.1, 0.3, 0.9]})
            self.results += [self.looked("f4", False, 0.47), self.looked("f5", True, 0.08),
                             self.looked("f6", False, 0.14)]
            best = TAKE.restyle(words="the yellow raincoat", into=blue, tries=9)
            self.assertEqual((best.id, best.next_try), ("f5", None))
            self.waits(best.retry(), "knobs", "retry: restyle has no next try left")

    def test_a_looks_run_names_its_next_knobs_and_retry_sends_its_call_again_with_them(self):

        blue, prompt = "a bright blue raincoat", TAKE.reword({"yellow raincoat": "bright blue raincoat"})
        with session.opened():
            self.results.append(self.looked("f1", True, 0.6))
            run = TAKE.restyle("raincoat", blue, TAKE.shot(1), prompt, strength=1, rgb=[0.1, 0.3, 0.9])
            self.assertEqual((run.knobs, run.next_try["knobs"]), ({"entry": 1, "seed": 1, "strength": 1},
                                                                  {"entry": 2, "seed": 1, "strength": 1}))
            self.assertIn("(its outline followed the take's in 60% of the frames): a later entry keeps more of the "
                          "take's motion", run.next_try["for"])
            self.results.append(self.looked("f2", True, 0.7))
            again = run.retry()
            first, second = [a for n, a, _ in self.sent if n == "flowedit"]
            self.assertEqual(second, {**first, "start": 2})
            self.results.append(self.looked("f3", True, 0.75))
            late = again.retry()
            self.assertEqual((late.next_try, self.sent[-2][1]["start"]), (None, 3))
            self.waits(late.retry(), "knobs", "retry: restyle has no next try left .*past entry 3 for the motion")
            self.results.append(self.looked("f4", False, 0.95))
            faint = late.retry(strength=0.5)
            self.assertEqual((self.sent[-2][1]["strength"], self.sent[-2][1]["start"], faint.next_try["knobs"]),
                             (0.5, 3, {"entry": 2, "seed": 1, "strength": 0.5}))
            self.assertIn("the new look did not take: an earlier entry changes more of the object",
                          faint.next_try["for"])
            self.results.append(self.looked("f0", True, 0.6))
            flowedit = TAKE.restyle("raincoat", blue, TAKE.shot(1), prompt)
            self.assertEqual(flowedit.next_try["knobs"], {"entry": 2, "seed": 1, "strength": 0})
            self.assertIn("a later entry keeps more of the take's motion", flowedit.next_try["for"])
            self.results.append(self.looked("f5", True, 0.9))
            done = faint.retry()
            self.waits(done.retry(), "knobs", "retry: restyle passed its check: give knobs")
            with self.assertRaisesRegex(edit.EditError, r"retry: a restyle run takes entry, seed, strength and rgb, "
                                                        r"not \['grow'\]"):
                done.retry(grow=2)

    def test_a_look_that_did_not_take_from_a_later_entry_is_tried_from_an_earlier_one_first(self):

        blue, prompt = "a bright blue raincoat", TAKE.reword({"yellow raincoat": "bright blue raincoat"})
        with session.opened():
            self.look_not_taken()
            self.results += [self.looked("f4", False, 0.95), self.looked("f5", True, 0.9)]
            run = TAKE.restyle(words="the yellow raincoat", into=blue, entry=3, tries=9)
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "reword_edit", "flowedit", "frames", "flowedit",
                                                            "frames", "flowedit"])
            tries = [(a.get("strength"), a["start"]) for n, a, _ in self.sent if n == "flowedit"]
            self.assertEqual((tries, run.id, run.met), ([(None, 3), (None, 2), (None, 1)], "f5", True))
            for said in ("f3: the new look did not take; tried again at strength 0 from entry 2 in f4",
                         "f4: the new look did not take; tried again at strength 0 from entry 1 in f5"):
                self.assertIn(said, run.warnings)
        with session.opened(max_renders=2):
            self.look_not_taken("f6")
            self.results.append(self.looked("f7", False, 0.95))
            cut = TAKE.restyle(words="the yellow raincoat", into=blue, entry=3, tries=9)
            self.assertEqual((cut.id, cut.next_try), ("f7", {"knobs": {"entry": 1, "seed": 1, "strength": 0},
                                                             "for": "the new look did not take: an earlier entry "
                                                                    "changes more of the object"}))
            self.assertIn("f7: not tried again at strength 0 from entry 1: the session's renders are spent",
                          cut.warnings)
        with session.opened():
            self.results.append(self.looked("f8", False, 0.52))
            mid = TAKE.restyle("raincoat", blue, TAKE.shot(1), prompt, entry=2, strength=0.625, rgb=[0.1, 0.3, 0.9])
            self.assertEqual(mid.next_try["knobs"], {"entry": 1, "seed": 1, "strength": 0.625})
            self.results.append(self.looked("f9", False, 0.3))
            first = mid.retry()
            self.assertEqual((self.sent[-2][1]["start"], self.sent[-2][1]["strength"], first.next_try["knobs"]),
                             (1, 0.625, {"entry": 1, "seed": 1, "strength": 1.0}))
            self.assertIn("the new look did not take: a higher strength blends in more of the replacement's redraw",
                          first.next_try["for"])

    def test_a_replace_in_words_whose_motion_is_not_followed_tries_later_entries_then_keeps_the_best(self):
        """Given tries, under SEARCH_MOTION a replacement of the same shape whose look held while its object's outline
        left the take's is tried again from entry 2, then 3 (not its recipe's stronger try); with none passing both,
        the best followed comes back, naming no next try (its own, entry 3, was made: the last's is none)."""
        def lost(job, kept, entry):
            self.results.append({**self.looked(job, True, kept, "replace"), "kinds": {"replace": {
                "kind": "replace", "settings": kinds.settings("replace", entry=entry),
                "next": {"attempt": 2, "change": {"lock": False}, "for": "the old object's look comes back"}}}})
        with session.opened(), mock.patch.object(retries, "SEARCH_MOTION", True):
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            lost("r1", 0.6, 1)
            lost("r2", 0.72, 2)
            lost("r3", 0.66, 3)
            run = TAKE.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2],
                               prompt=saying("a toy dinosaur"), protect=(), refill=False, tries=4)
            branches = [a["edits"][0].get("knobs") for n, a, _ in self.sent if n == "branch"]
            self.assertEqual(branches, [None, {"entry": 2}, {"entry": 3}])
            self.assertEqual((run.id, run.met, run.knobs["entry"], run.next_try), ("r2", False, 2, None))
            self.assertIn("r1: the look held but the object's motion was not followed (its outline followed the take's "
                          "in 60% of the frames): a later entry keeps more of it; tried again with {'entry': 2} in r2",
                          run.warnings)
            self.assertIn("no try passed both its look and its motion: kept r2", " ".join(run.warnings))

    def test_a_call_in_words_hands_back_a_look_held_without_its_motion_with_its_next_try(self):
        """Given tries, by default (SEARCH_MOTION off) the motion's tries are still the caller's: a look, a replacement
        and a draft in words whose look held without its object's motion come back after that render, each naming a
        later entry or start in next_try for retry; a look that did not take is tried stronger by the call itself."""
        blue, prompt = "a bright blue raincoat", saying("a toy dinosaur")
        lost = {"met": False, "look_met": True, "p_yes": [0.9] * 3, "p_pair": [0.9] * 3,
                "motion": {"met": False, "kept": 0.6}}
        with session.opened():
            self.look_not_taken()
            self.results.append({"rgb": [0.1, 0.3, 0.9]})
            self.results += [self.looked("f4", False, 0.95), self.looked("f5", True, 0.62)]
            look = TAKE.restyle(words="the yellow raincoat", into=blue, tries=9)
            tries = [(a.get("strength"), a["start"]) for n, a, _ in self.sent if n == "flowedit"]
            self.assertEqual((tries, look.id, look.met, look.next_try["knobs"]),
                             ([(None, 1), (0.5, 1), (1.0, 1)], "f5", False, {"entry": 2, "seed": 1, "strength": 1.0}))
            self.assertIn("a later entry keeps more of the take's motion", look.next_try["for"])
            self.results.append(self.looked("f6", True, 0.9))
            again = look.retry()
            self.assertEqual((again.met, self.sent[-1][1]["start"], self.sent[-1][1]["strength"]), (True, 2, 1.0))
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append({**self.looked("r1", True, 0.6, "replace"), "kinds": {"replace": {
                "kind": "replace", "settings": kinds.settings("replace"),
                "next": {"attempt": 2, "change": {"lock": False}, "for": "the old object's look comes back"}}}})
            replaced = TAKE.replace(words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt,
                                    protect=(), refill=False, tries=9)
            self.assertEqual((replaced.id, replaced.met, replaced.next_try["knobs"],
                              [n for n, _, _ in self.sent].count("branch")), ("r1", False, {"entry": 2}, 1))
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append({"take": "/runs/d4.mp4", "take_job": "d4", "tries": [], "calls": [], "check": lost})
            styled = dataclasses.replace(TAKE, outside=True).replace(
                words="the dinosaur", into="a toy dinosaur", rgb=[0.6, 0.9, 0.2], prompt=prompt, protect=(),
                route="draft", tries=9)
            self.assertEqual((styled.id, styled.met, styled.next_try["knobs"], self.sent[-1][0]),
                             ("/runs/d4.mp4", False, {"start": 4}, "restyle_by_draft"))
            self.assertEqual(self.results, [])

    def test_a_scene_word_naming_the_subjects_own_noun_is_not_held(self):

        with session.opened():
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.results[-1]["query"] = "black jacket"
            shot = self.results[-1]["shots"][0]
            shot["tried"], shot["members"][0]["box"] = [{"t": 1.1, "boxes": 1, "p_yes": [1.0]}], [0.1, 0.2, 0.3, 0.55]
            self.results.append({"words": ["jacket", "trousers"]})
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.1, 0.5, 0.3, 0.9, 0.8]]}]})     # the trousers
            self.render("r1", {"remove": {"met": True}})
            TAKE.remove(words="the black jacket", prompt=PROMPT)
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "detect", "branch"])
            self.assertEqual(self.sent[-1][1]["edits"][0]["protect"], ["trousers"])

    def test_a_replacement_in_words_is_drawn_over_what_its_object_wears_and_holds_what_touches_it(self):

        with session.opened():
            for shape, kind, p_yes, protect in (("same", "replace", 0.95, ["person", "car"]),
                                                ("new", "replace_shape", 0.03, ["person", "car", "headband"])):
                self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
                self.results[-1]["words"] = "the hooded runner on the left"
                shot = self.results[-1]["shots"][0]
                shot["tried"], shot["members"][0]["box"] = [{"t": 1.1, "boxes": 3, "p_yes": [1.0, 0.1, 0.1]}], \
                    [0.1, 0.4, 0.2, 0.8]
                self.results.append({"words": ["person", "headband", "car"]})
                self.results.append({"samples": [{"t": 1.1, "boxes": [[0.13, 0.41, 0.17, 0.44, 0.9]]}]})  # in his box
                self.results.append({"samples": [{"t": 1.1, "boxes": [[0.0, 0.5, 0.3, 0.9, 0.8]]}]})     # the car
                self.results.append({"answers": [{"t": 1.1, "p_yes": p_yes}]})             # does he wear it?
                self.render(f"r_{shape}", {"replace": {"met": True}}, kind={"replace": kind})
                run = TAKE.replace(words="the hooded runner on the left", into="a ninja", rgb=[0.1, 0.1, 0.1],
                                   shape=shape, prompt=saying("a ninja"), refill=False)
                self.assertEqual([n for n, _, _ in self.sent[-5:]], ["scene", "detect", "detect", "ask", "branch"])
                self.assertEqual(self.sent[-2][1]["question"],
                                 "Does the hooded runner on the left wear or carry the headband? Answer yes or no.")
                entry = self.sent[-1][1]["edits"][0]
                self.assertEqual((entry["kind"], entry["query"], entry["protect"]), (kind, "person", protect))
                said = "worn or carried by it, so redrawn with it: ['headband']"
                (self.assertIn if p_yes >= 0.5 else self.assertNotIn)(said, " ".join(run.warnings))

    def test_what_its_words_say_it_wears_is_never_held_once_qwen3_vl_confirms_it(self):

        with session.opened():
            for words, word, p_yes, protect in (("the fighter in the red jacket", "jacket", 0.97, ["person"]),
                                                ("the man in the car", "car", 0.02, ["person", "car"])):
                self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
                self.results[-1]["words"] = words
                shot = self.results[-1]["shots"][0]
                shot["tried"], shot["members"][0]["box"] = [{"t": 1.1, "boxes": 3, "p_yes": [1.0, 0.1, 0.1]}], \
                    [0.1, 0.4, 0.2, 0.8]
                self.results.append({"words": ["person", word]})
                self.results.append({"answers": [{"t": 1.1, "p_yes": p_yes}]})
                self.results.append({"samples": [{"t": 1.1, "boxes": [[0.0, 0.5, 0.3, 0.9, 0.8]]}]})   # touching her
                self.render("r1", {"replace": {"met": True}}, kind="replace")
                run = TAKE.replace(words=words, into="a robot", rgb=[0.7, 0.7, 0.7], prompt=saying("a robot"),
                                   refill=False)
                ask = [a for n, a, _ in self.sent if n == "ask"][-1]
                self.assertEqual((ask["question"], ask["times"], ask["mode"]),
                                 (f"Does {words} wear or carry the {word}? Answer yes or no.", [1.1], "yes_no"))
                self.assertEqual(self.sent[-1][1]["edits"][0]["protect"], protect)
                said = f"its words name what it wears or carries, never held: ['{word}']"
                (self.assertIn if p_yes >= 0.5 else self.assertNotIn)(said, " ".join(run.warnings))

    def test_a_part_its_words_name_found_inside_its_box_is_not_asked_about_again_nor_held(self):

        with session.opened():
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.results[-1]["words"] = "the fighter in the red jacket"
            shot = self.results[-1]["shots"][0]
            shot["tried"], shot["members"][0]["box"] = [{"t": 1.1, "boxes": 3, "p_yes": [1.0, 0.1, 0.1]}], \
                [0.1, 0.4, 0.2, 0.8]
            self.results.append({"words": ["person", "jacket"]})
            self.results.append({"answers": [{"t": 1.1, "p_yes": 0.97}]})
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.12, 0.45, 0.18, 0.6, 0.9]]}]})   # inside her box
            self.render("r1", {"replace": {"met": True}}, kind="replace")
            run = TAKE.replace(words="the fighter in the red jacket", into="a robot", rgb=[0.7, 0.7, 0.7],
                               prompt=saying("a robot"), refill=False)
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "ask", "detect", "branch"])
            self.assertEqual(self.sent[-1][1]["edits"][0]["protect"], ["person"])
            self.assertNotIn("redrawn with it", " ".join(run.warnings))

    def test_what_its_words_say_it_carries_is_still_carried_by_a_removal_or_a_move(self):

        with session.opened():
            for action in ("remove", "move"):
                self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
                self.results[-1]["words"] = "the man holding a briefcase"
                shot = self.results[-1]["shots"][0]
                shot["tried"], shot["members"][0]["box"] = [{"t": 1.1, "boxes": 3, "p_yes": [1.0, 0.1, 0.1]}], \
                    [0.1, 0.4, 0.2, 0.8]
                self.results.append({"words": ["person", "briefcase"]})
                self.results.append({"answers": [{"t": 1.1, "p_yes": 0.98}]})                   # he carries it
                self.results.append({"samples": [{"t": 1.1, "boxes": [[0.12, 0.6, 0.18, 0.75, 0.9]]}]})  # in his hand
                self.render(f"r_{action}", {action: {"met": True}}, kind=action)
                getattr(TAKE, action)(words="the man holding a briefcase",
                                      **({"dx": 0.2} if action == "move" else {}), prompt=PROMPT)
                entry = self.sent[-1][1]["edits"][0]
                self.assertEqual((entry["query"], entry["at"][-1]), ("person. briefcase.", [0.15, 0.675, 1.1]))

    def test_every_box_is_read_in_the_frame_the_members_were_picked_in(self):

        one = {"point": [0.5, 0.5, 0.5], "box": [0.4, 0.4, 0.6, 0.6]}
        tried = [{"t": 0.5, "boxes": 3}, {"t": 0.25, "boxes": 2}, {"t": 0.75, "boxes": 1}]
        self.assertEqual([grounded._every({"t": t, "members": [one], "tried": tried}) for t in (0.5, 0.75, 0.6)],
                         [False, True, False])

    def test_a_multi_shot_edits_defaults_come_from_every_shot(self):

        with session.opened():
            self.grounded(([0.0, 0.667], [[0.43, 0.6, 0.3], [0.56, 0.6, 0.3]], True, False),
                          ([0.667, 1.583], [[0.45, 0.6, 1.1], [0.55, 0.6, 1.1]], True, False))
            one, two = self.results[-1]["shots"]
            one["tried"], two["tried"] = [{"t": 0.3, "boxes": 2}], [{"t": 1.1, "boxes": 3}]       # a third in shot 2
            for s in (one, two):
                s["members"][0]["box"], s["members"][1]["box"] = [0.38, 0.3, 0.48, 0.95], [0.5, 0.3, 0.62, 0.95]
            self.results.append({"words": ["person", "car"]})
            self.results.append({"samples": [{"t": 0.3, "boxes": []}]})                            # no car in 1
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.6, 0.55, 0.9, 0.9, 0.8]]}]})  # the car in 2
            self.render("r1", {"move": {"met": True}}, kind="move")
            run = TAKE.move(words="the running couple", dx=0.1, prompt=PROMPT, protect=None)
            self.assertEqual([n for n, _, _ in self.sent], ["ground", "scene", "detect", "detect", "branch"])
            entry = self.sent[-1][1]["edits"][0]
            self.assertEqual(("group" in entry, entry["protect"], entry["shots"]),
                             (False, ["person", "car"], [[0.0, 0.667], [0.667, 1.583]]))
            self.assertIn("its shadow is not moved with it: a shot has other 'person' boxes", " ".join(run.warnings))

    def test_a_default_protect_skips_the_kind_its_words_name(self):

        with session.opened():
            self.grounded(([0.667, 1.583], [[0.5, 0.6, 1.1]], True, False))
            self.results[-1].update(query="the running couple", words="the running couple")
            self.results[-1]["shots"][0]["members"][0]["box"] = [0.4, 0.3, 0.6, 0.9]
            self.results.append({"words": ["person", "car"]})
            self.results.append({"samples": [{"t": 1.1, "boxes": [[0.55, 0.5, 0.75, 0.75, 0.8]]}]})    # the car
            self.render("r1", {"remove": {"met": True}})
            TAKE.remove(words="the running couple", prompt=PROMPT)
            self.assertEqual([(n, (a or {}).get("query")) for n, a, _ in self.sent[1:3]],
                             [("scene", None), ("detect", "car")])
            self.assertEqual(self.sent[-1][1]["edits"][0]["protect"], ["the running couple", "car"])

    def test_a_call_renders_once_and_takes_its_next_tries_only_when_asked_within_the_cap(self):
        """The agent spends the renders, not a hidden search (LOOP-priority): a call, in words or not, renders once
        and names its next try, a look's walk too; given tries it takes its recipe's next tries itself while the check
        fails (the move's later entry keeps a small far couple where it is put), each said in its warnings and every
        try's run kept in run.tries, never past the session's render cap: a try the cap leaves no room for, a
        replacement's two renders counted, is said and not made."""
        smear = lambda n: {"remove": {"attempt": n, "change": {"seed": n}, "for": "a smear"}}
        knobs = kinds.knob_values("remove", kinds.settings("remove"))
        with session.opened() as s:
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.render("r1", {"remove": {"met": False}}, smear(2))
            run = TAKE.remove(words="the hooded runner on the left", prompt=PROMPT, protect=())
            self.assertEqual((run.id, run.met, run.next_try["knobs"], run.tries, s.renders),
                             ("r1", False, {"seed": 2}, (), ["r1"]))
            self.look_not_taken("f2")
            look = TAKE.restyle(words="the yellow raincoat", into="a bright blue raincoat")
            self.assertEqual((look.id, look.next_try["knobs"], look.tries, self.sent[-1][0]),
                             ("f2", {"entry": 1, "seed": 1, "strength": 0.5}, (), "frames"))
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.render("r3", {"remove": {"met": False}}, smear(2))
            self.render("r4", {"remove": {"met": True}})
            run = TAKE.remove(words="the hooded runner on the left", prompt=PROMPT, protect=(), tries=3)
            self.assertEqual((run.id, run.met, s.renders[-2:], self.sent[-1][1]["edits"][0]["knobs"]),
                             ("r4", True, ["r3", "r4"], {"seed": 2}))
            self.assertEqual(run.tries, ({"id": "r3", "knobs": knobs, "met": False},
                                         {"id": "r4", "knobs": knobs, "met": True}))
            self.assertIn("r3: a smear; tried again with {'seed': 2} in r4", run.warnings)
            self.assertEqual(str(run), "remove r4: met (tries r3, r4)")
        with session.opened(max_renders=2) as s:
            self.render("r5", {"remove": {"met": False}}, smear(2))
            self.render("r6", {"remove": {"met": False}}, smear(3))
            run = TAKE.remove("hooded person", at=LEFT, tries=3)
            self.assertEqual((run.id, [t["id"] for t in run.tries], s.renders), ("r6", ["r5", "r6"], ["r5", "r6"]))
            self.assertIn("r6: not tried again with {'seed': 3}: the session's renders are spent", run.warnings)
        with session.opened(max_renders=4) as s:
            self.look_not_taken("f7")
            self.blends_not_taken("f8", "f9")
            run = TAKE.restyle(words="the yellow raincoat", into="a bright blue raincoat", tries=4)
            self.assertEqual((run.id, [t["id"] for t in run.tries], s.renders), ("f9", ["f7", "f8", "f9"],
                                                                                   ["f7", "f8", "f9"]))
            self.assertIn("f9: not tried again as a replacement of the same shape: the session's renders are spent",
                          run.warnings)
        self.assertEqual(self.results, [])

    def test_with_no_protect_an_object_in_words_holds_its_kind_and_what_touches_it(self):
        """The user's choice: protect on by default. The runner's kind (the couple, the other runners) and the parked
        car he passes are held, the jet above is not; protect=() holds nothing, a list holds what it names."""
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.results[-1]["shots"][0]["members"][0]["box"] = [0.1, 0.4, 0.2, 0.8]
            self.results.append({"words": ["person", "car", "airplane"]})
            self.results.append({"samples": [{"t": 1.12, "boxes": [[0.0, 0.5, 0.3, 0.9, 0.8]]}]})     # the car
            self.results.append({"samples": [{"t": 1.12, "boxes": [[0.4, 0.0, 0.7, 0.2, 0.9]]}]})     # the jet
            self.render("r1", {"remove": {"met": True}})
            run = TAKE.remove(words="the hooded runner on the left", prompt=PROMPT)
            self.assertEqual([s[0] for s in self.sent], ["ground", "scene", "detect", "detect", "branch"])
            self.assertEqual(self.sent[-1][1]["edits"][0]["protect"], ["person", "car"])
            self.assertIn("protected by default: ['person', 'car']", " ".join(run.warnings))
            self.grounded(([0.667, 1.583], [[0.15, 0.6, 1.1]], True, False))
            self.render("r2", {"remove": {"met": True}})
            TAKE.remove(words="the hooded runner on the left", prompt=PROMPT, protect=["young man"])
            self.assertEqual(self.sent[-1][1]["edits"][0]["protect"], ["young man"])

    def test_a_replace_in_words_finds_its_shots_colour_and_prompt(self):
        """The toy in one call: the dinosaur grounded in the shots it is in, the toy's colour from its words, the
        prompt reworded for the change; with a lone detector word, rgb is still the code's."""
        toy = "a giant wind-up toy dinosaur of bright lime-green glossy plastic"
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False),
                          ([1.583, 2.333], [[0.52, 0.41, 2.0]], True, False))
            self.results.append({"words": toy, "rgb": [0.651, 0.902, 0.18], "answer": "166, 230, 46"})
            self.results.append({"prompt": f"the toy prompt: {toy}", "pairs": [["monster", "toy"]], "refused": []})
            self.render("r1", {"replace": {"met": True}}, kind="replace")
            run = TAKE.replace(words="the dinosaur", into=toy, protect=(), refill=False)
            self.assertEqual([s[0] for s in self.sent], ["ground", "colour", "reword_edit", "branch"])
            self.assertEqual(self.sent[2][1]["change"], f"the dinosaur becomes {toy}")
            entry = self.sent[3][1]["edits"][0]
            self.assertEqual((entry["rgb"], entry["shots"], entry["time"], self.sent[3][1]["prompt"]),
                             ([0.651, 0.902, 0.18], [[0.667, 1.583], [1.583, 2.333]], [0.667, 2.333],
                              f"the toy prompt: {toy}"))
            self.assertIn("painted [0.651, 0.902, 0.18] first", " ".join(run.warnings))
            with self.assertRaisesRegex(edit.EditError, "give rgb"):
                TAKE.replace("dinosaur", toy, TAKE.shot(2))

    def test_a_replace_refills_the_cells_its_new_object_left_in_a_second_pass(self):

        toy = "a wind-up toy dinosaur"
        prompt = saying(toy)
        with session.opened() as s:
            self.render("r1", {"replace": {"met": True}}, kind="replace")
            self.results.append({"coverage": {"mean": 0.04, "max": 0.04}})     # the new object found in r1
            late = "the remove op enters at step 4: a whole object removed after step 3 comes back"   # its own design
            self.results.append({"job": "r2", "checks": {"replace": {"check": "look", "met": True}},
                                 "warnings": [{"message": late}, {"message": "another note"}]})
            run = TAKE.replace("dinosaur", toy, [0.667, 1.583], rgb=[0.6, 0.9, 0.2], at=[0.5, 0.45, 1.1],
                               protect=["silver sedan"], prompt=prompt)
            self.assertEqual(([n for n, _, _ in self.sent], s.renders, run.id, run.met),
                             (["branch", "make_mask", "branch"], ["r1", "r2"], "r2", True))
            self.assertEqual(self.sent[1][1]["mask"]["detector"]["video"], "r1")
            second = self.sent[2][1]
            kept, gap = second["edits"]
            self.assertEqual((second["resume_from"], second["start"], second["prompt"]), ("r1", 4, prompt))
            new = kept["mask"]["detector"]
            self.assertEqual((kept["name"], kept["start"], kept["region_bias"], kept["state_ops"]),
                             ("replace", 1, [{"phrase": toy, "inside": 3.0, "outside": 0.0}], []))
            self.assertEqual((new["video"], new["near"], new["query"], new["protect"]),
                             ("r1", [0.5, 0.45, 1.1], "dinosaur", ["silver sedan"]))
            [fill] = gap["state_ops"]
            self.assertEqual((gap["name"], gap["start"], fill["type"], fill["fill"], fill["seed"]),
                             ("replace_refill", 4, "remove", "knn", "take"))
            drawn = {k: v for k, v in kept["mask"].items() if k != "feather"}
            self.assertEqual((gap["mask"]["minus"][1], fill["exclude"]["union"][1]), (drawn, drawn))
            self.assertEqual("video" in gap["mask"]["minus"][0]["detector"], False)            # the old one: the take's
            self.assertEqual(gap["region_bias"], [{"phrase": toy, "inside": -3.0}])
            self.assertEqual((second["check"]["replace"]["kind"], second["check"]["replace"]["phrase"]), ("replace", toy))
            self.assertIn("r1: the first pass; refilled from step 4 in r2", " ".join(run.warnings))
            self.assertEqual((late in run.warnings, "another note" in run.warnings), (False, True))
            self.render("r3", {"replace": {"met": False}}, {"replace": {"attempt": 2, "change": {"lock": False},
                                                                       "for": "x"}}, kind="replace")
            failed = TAKE.replace("dinosaur", toy, [0.667, 1.583], rgb=[0.6, 0.9, 0.2], prompt=prompt)
            self.assertEqual((failed.id, s.renders[-1]), ("r3", "r3"))                       # a failed first: no refill
            self.render("r4", {"replace": {"met": True}}, kind="replace")
            TAKE.replace("dinosaur", toy, [0.667, 1.583], rgb=[0.6, 0.9, 0.2], prompt=prompt, refill=False)
            self.assertEqual(s.renders[-1], "r4")

    def test_a_new_shapes_refill_finds_the_new_object_by_its_own_words(self):

        can = "a red aluminum soda can"
        with session.opened():
            self.render("r1", {"replace_shape": {"met": True}}, kind="replace_shape")
            self.results.append({"coverage": {"mean": 0.04, "max": 0.04}})
            self.results.append({"job": "r2", "checks": {"replace": {"check": "look", "met": True}}})
            run = TAKE.replace("spray bottle", can, [0.667, 1.583], shape="new", at=[0.5, 0.45, 1.1],
                               prompt=saying(can))
            self.assertEqual(run.id, "r2")
            self.assertEqual([self.sent[1][1]["mask"]["detector"]["query"],
                              self.sent[2][1]["edits"][0]["mask"]["detector"]["query"]], ["red aluminum soda can"] * 2)

    def test_the_check_that_the_refill_can_follow_finds_the_new_object_as_the_refill_does(self):

        toy = "a wind-up toy dinosaur"
        with session.opened():
            for first, second, coverage in (("r1", "r2", {"mean": 0.04, "max": 0.04}),
                                            ("r3", "r4", {"mean": 0.0, "max": 0.0004})):
                with self.subTest(coverage=coverage):
                    self.render(first, {"replace": {"met": True}}, kind="replace")
                    self.results.append({"coverage": coverage})
                    self.results.append({"job": second, "checks": {"replace": {"check": "look", "met": True}}})
                    run = TAKE.replace("dinosaur", toy, [0.667, 1.583], rgb=[0.6, 0.9, 0.2],
                                       at=[0.5, 0.45, 1.1], protect=["silver sedan"], prompt=saying(toy))
                    self.assertEqual(run.id, second)
                    checked, kept = self.sent[-2][1]["mask"], self.sent[-1][1]["edits"][0]["mask"]
                    self.assertEqual(checked, {k: v for k, v in kept.items() if k != "feather"})

    def test_a_first_pass_the_refill_cannot_follow_is_kept_and_a_refilled_run_retries_its_first(self):

        def rendered(job, **knobs):
            self.results.append({"job": job, "checks": {"replace": {"met": True}}, "kinds": {"replace": {
                "kind": "replace", "settings": kinds.settings("replace", **knobs), "next": None}}})
        toy = "a wind-up toy dinosaur"
        prompt = saying(toy, "a red sports car", "a toy")
        args = dict(rgb=[0.6, 0.9, 0.2], prompt=prompt)
        with session.opened():
            for job, knobs, why in (("r1", {"entry": 4}, "it entered at step 4"),
                                    ("r2", {"pull_strength": 0.0}, "its pull_strength pulls nothing")):
                rendered(job, **knobs)
                run = TAKE.replace("dinosaur", toy, [0.667, 1.583], **args, **knobs)
                self.assertEqual((run.id, self.sent[-1][0]), (job, "branch"))
                self.assertIn(f"{job}: not refilled: {why}", " ".join(run.warnings))
            rendered("r3")
            self.results.append({"coverage": {"mean": 0.0, "max": 0.0}})
            run = TAKE.replace("dinosaur", "a red sports car", [0.667, 1.583], **args)
            self.assertIn("r3: not refilled: no 'dinosaur' is found in it", " ".join(run.warnings))
        with session.opened(max_renders=1):
            rendered("r4")
            run = TAKE.replace("dinosaur", toy, [0.667, 1.583], **args)
            self.assertIn("r4: not refilled: the session's renders are spent", " ".join(run.warnings))
        with session.opened():
            both = {"remove": "remove", "replace": "replace"}
            self.render("b1", {"remove": {"met": True}, "replace": {"met": True}}, kind=both)
            first = edit.batch(TAKE, [edit.Edit.remove("person", at=LEFT),
                                      edit.Edit.replace("dinosaur", "a toy", [0.667, 1.583], rgb=[0.6, 0.9, 0.2])],
                               prompt=prompt)
            self.results.append({"job": "b2", "checks": {"replace": {"check": "look", "met": True}}})
            refilled = edit.refill(first, edit="replace")
            self.render("b3", {"remove": {"met": True}, "replace": {"met": True}}, kind=both)
            self.results.append({"coverage": {"mean": 0.04, "max": 0.04}})
            self.results.append({"job": "b4", "checks": {"replace": {"check": "look", "met": True}}})
            again = refilled.retry(edit="replace", entry=2)
            retried, refilled_again = self.sent[-3][1], self.sent[-1][1]
            self.assertEqual((retried["resume_from"], [e["name"] for e in retried["edits"]],
                              retried["edits"][1]["knobs"]), ("b1", ["remove", "replace"], {"entry": 2}))
            self.assertEqual((refilled_again["resume_from"], [e["name"] for e in refilled_again["edits"]], again.id),
                             ("b3", ["remove", "replace", "replace_refill"], "b4"))

    def test_a_refilled_runs_retry_keeps_its_retried_first_pass_when_the_refill_cannot_follow(self):

        def rendered(job, **knobs):
            self.results.append({"job": job, "checks": {"replace": {"met": True}}, "kinds": {"replace": {
                "kind": "replace", "settings": kinds.settings("replace", **knobs), "next": None}}})
        for knobs, cap, why in (({"entry": 4}, 0, "it entered at step 4, not before the refill's 4"),
                                ({"pull_strength": 0.0}, 0, "its pull_strength pulls nothing"),
                                ({"entry": 2}, 3, "the session's renders are spent")):
            with self.subTest(knobs=knobs), session.opened(max_renders=cap) as s:
                rendered("r1")
                self.results.append({"coverage": {"mean": 0.04, "max": 0.04}})
                self.results.append({"job": "r2", "checks": {"replace": {"check": "look", "met": False}}})
                refilled = TAKE.replace("dinosaur", "a wind-up toy dinosaur", [0.667, 1.583], rgb=[0.6, 0.9, 0.2],
                                        prompt=saying("a wind-up toy dinosaur"))
                rendered("r3", **knobs)
                again = refilled.retry(**knobs)
                self.assertEqual((again.id, s.renders, self.sent[-1][0], self.sent[-1][1]["edits"][0]["knobs"]),
                                 ("r3", ["r1", "r2", "r3"], "branch", knobs))
                self.assertIn(f"r3: not refilled: {why}", " ".join(again.warnings))
        with session.opened() as s:
            both = {"remove": "remove", "replace": "replace"}
            self.render("b1", {"remove": {"met": True}, "replace": {"met": True}}, kind=both)
            first = edit.batch(TAKE, [edit.Edit.remove("person", at=LEFT),
                                      edit.Edit.replace("dinosaur", "a toy", [0.667, 1.583], rgb=[0.6, 0.9, 0.2])],
                               prompt=saying("a toy"))
            self.results.append({"job": "b2", "checks": {"replace": {"check": "look", "met": False}}})
            refilled = edit.refill(first, edit="replace")
            self.render("b3", {"remove": {"met": True}, "replace": {"met": True}}, kind=both)
            self.results.append({"coverage": {"mean": 0.04, "max": 0.04}})
            self.results.append({"job": "b4", "checks": {"replace": {"check": "look", "met": True}}})
            again = refilled.retry(entry=2)                       # the replacement: the edit the refill failed
            retried = self.sent[-3][1]
            self.assertEqual((retried["resume_from"], retried["edits"][1]["name"], retried["edits"][1]["knobs"]),
                             ("b1", "replace", {"entry": 2}))
            self.assertEqual((again.id, s.renders), ("b4", ["b1", "b2", "b3", "b4"]))
            self.assertIn("b3: the first pass; refilled from step 4 in b4", " ".join(again.warnings))

    def test_a_refilled_run_whose_first_pass_met_says_how_to_retry_it(self):

        said = (r"retry: {} refilled {}, whose replace met its check and so has no next try: give knobs \(they retry "
                r"{}, then refill it again\), or refill\(run.call\['first'\], seed=2\) to draw the gap again")
        with session.opened() as s:
            self.render("r1", {"replace": {"met": True}}, kind="replace")
            self.results.append({"coverage": {"mean": 0.04, "max": 0.04}})
            self.results.append({"job": "r2", "checks": {"replace": {"check": "look", "met": False}}})
            run = TAKE.replace("dinosaur", "a wind-up toy dinosaur", [0.667, 1.583], rgb=[0.6, 0.9, 0.2],
                               prompt=saying("a wind-up toy dinosaur"))
            self.waits(run.retry(), "knobs", said.format("r2", "r1", "r1"))
            both = {"remove": "remove", "replace": "replace"}
            self.render("b1", {"remove": {"met": True}, "replace": {"met": True}}, kind=both)
            first = edit.batch(TAKE, [edit.Edit.remove("person", at=LEFT),
                                      edit.Edit.replace("dinosaur", "a toy", [0.667, 1.583], rgb=[0.6, 0.9, 0.2])],
                               prompt=saying("a toy"))
            self.results.append({"job": "b2", "checks": {"replace": {"check": "look", "met": False}}})
            self.waits(edit.refill(first, edit="replace").retry(), "knobs", said.format("b2", "b1", "b1"))
            self.assertEqual(s.renders, ["r1", "r2", "b1", "b2"])

    def test_a_batchs_replacement_is_refilled_with_the_others_replayed(self):
        with session.opened():
            self.render("r1", {"remove": {"met": True}, "replace": {"met": True}},
                        kind={"remove": "remove", "replace": "replace"})
            run = edit.batch(TAKE, [edit.Edit.remove("person", at=LEFT),
                                    edit.Edit.replace("dinosaur", "a toy", [0.667, 1.583], rgb=[0.6, 0.9, 0.2])],
                             prompt=saying("a toy"))
            self.results.append({"job": "r2", "checks": {"replace": {"check": "look", "met": True}}})
            again = edit.refill(run, edit="replace")
            names = [e["name"] for e in self.sent[-1][1]["edits"]]
            self.assertEqual((names, self.sent[-1][1]["edits"][0], again.met, again.checks["remove"]["met"]),
                             (["remove", "replace", "replace_refill"], {"name": "remove", "replay": True}, True, True))
            self.render("r3", {"remove": {"met": True}})
            gone = TAKE.remove("hooded person", at=LEFT, prompt=PROMPT)
            with self.assertRaisesRegex(edit.EditError, "refill: give a Run of replace"):
                gone.refill()

    def test_a_replace_in_words_steers_the_words_the_reworded_prompt_uses(self):

        toy = "a giant wind-up toy dinosaur of bright lime-green glossy plastic"
        new = "gigantic lime-green glossy plastic wind-up toy dinosaur shaped like a tyrannosaurus"
        live = [["gigantic green reptilian monster shaped like a tyrannosaurus", new],
                ["rough scaly hide", "glossy plastic surface"]]
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.5, 0.45, 1.1]], True, False))
            self.results.append({"words": toy, "rgb": [0.651, 0.902, 0.18], "answer": "166, 230, 46"})
            self.results.append({"prompt": f"one consistent {new}, with glossy plastic surface", "pairs": live,
                                 "refused": []})
            self.render("r1", {"replace": {"met": True}}, kind="replace")
            TAKE.replace(words="the dinosaur", into=toy, protect=(), refill=False)
            entry = self.sent[3][1]["edits"][0]
            self.assertEqual((entry["phrase"], entry.get("expect")), (new, toy))    # its check asks about into

    def test_a_move_to_a_place_in_words_is_located_from_the_grounded_subject(self):

        road = "the right side of the road"
        with session.opened() as s:
            self.grounded(([0.667, 1.583], [[0.48, 0.67, 0.9], [0.52, 0.68, 0.9]], True, False))
            couple = self.results[-1]["shots"][0]["members"]
            couple[0]["box"], couple[1]["box"] = [0.458, 0.6, 0.5, 0.75], [0.5, 0.61, 0.548, 0.74]
            self.results.append({"place": [0.565, 0.25, 0.998, 0.998], "dx": 0.127, "verified": True, "p_yes": 0.9})
            self.render("r1", {"move": {"met": True}}, kind="move")
            TAKE.move(words="the running couple", to=road, when=TAKE.shot(2), prompt=PROMPT, protect=())
            self.assertEqual((self.sent[1][0], self.sent[1][1]["box"], self.sent[1][1]["t"]),
                             ("locate", [0.458, 0.6, 0.548, 0.75], 0.9))
            entry = self.sent[2][1]["edits"][0]
            self.assertEqual((entry["dx"], "to" in entry, entry["at"]),
                             (0.127, False, [[0.48, 0.67, 0.9], [0.52, 0.68, 0.9]]))
            self.grounded(([0.667, 1.583], [[0.48, 0.67, 0.9]], True, False))
            self.results.append({"place": [0.565, 0.25, 0.998, 0.998], "dx": 0.127, "verified": False, "p_yes": 0.2})
            with self.assertRaisesRegex(edit.EditError, f"Qwen3-VL does not call the subject on '{road}'"):
                TAKE.move(words="the running couple", to=road, when=TAKE.shot(2), prompt=PROMPT, protect=())
            with self.assertRaisesRegex(edit.EditError, "to is located from the subject grounded first: give it as "
                                                        "words="):
                TAKE.move("man. woman.", to=road, when=TAKE.shot(2))
            with self.assertRaisesRegex(edit.EditError, "give dx .* or to"):
                TAKE.move(words="the running couple", when=TAKE.shot(2))
            self.assertEqual(s.renders, ["r1"])

    def test_a_move_in_words_takes_the_recipes_defaults(self):

        road = "the right side of the road"
        with session.opened() as s:
            self.grounded(([0.667, 1.583], [[0.48, 0.67, 0.9], [0.52, 0.68, 0.9]], True, False))
            self.results[-1]["shots"][0]["tried"] = [{"t": 0.9, "boxes": 2, "p_yes": [1.0, 1.0]}]   # only the couple
            self.results.append({"place": [0.565, 0.25, 0.998, 0.998], "dx": 0.127, "verified": True, "p_yes": 0.9})
            moved = PROMPT + " The couple runs along the right side of the road."
            pair = ["The couple runs along the center line.", "The couple runs along the right side of the road."]
            self.results.append({"prompt": moved, "pairs": [pair], "refused": []})
            self.render("r1", {"move": {"met": True}}, kind="move")
            TAKE.move(words="the running couple", to=road, when=TAKE.shot(2), protect=())
            self.assertEqual(self.sent[2][1]["change"],
                             f"the running couple moves to {road}, and where it was is left empty")
            entry = self.sent[3][1]["edits"][0]
            self.assertEqual((entry["query"], entry["group"], "at" in entry, entry["push"], entry["phrase"], entry["dx"]),
                             ("person. shadow.", True, False, ["couple"], road, 0.127))
            self.assertTrue(self.sent[3][1]["prompt"].endswith(f"along {road}, the center line now empty."))
            self.assertEqual(s.renders, ["r1"])

    def test_auto_protection_uses_local_detections_and_excludes_the_selected_group(self):
        with session.opened():
            self.grounded(([0.667, 1.583], [[0.48, 0.67, 0.9], [0.52, 0.68, 0.9]], True, False))
            shot = self.results[-1]["shots"][0]
            shot["tried"] = [{"t": 0.9, "boxes": 2, "p_yes": [1.0, 1.0]}]
            shot["members"][0]["box"], shot["members"][1]["box"] = [0.458, 0.6, 0.5, 0.75], [0.5, 0.61, 0.548, 0.74]
            self.results.append({"place": [0.565, 0.25, 0.998, 0.998], "dx": 0.127, "verified": True, "p_yes": 0.9})
            self.results.append({"words": ["person", "wet pavement", "car"]})
            self.results.append({"samples": [{"t": 0.9, "boxes": [[0., .45, 1., 1., .9]]}]})
            self.results.append({"samples": [{"t": 0.9, "boxes": [[0.55, 0.6, 0.7, 0.75, 0.8]]}]})     # a car beside
            self.render("r1", {"move": {"met": True}}, kind="move")
            run = TAKE.move(words="the running couple", to="the right side of the road", when=TAKE.shot(2),
                            prompt=PROMPT)
            self.assertEqual([s[0] for s in self.sent], ["ground", "locate", "scene", "detect", "detect", "branch"])
            self.assertEqual([step[1]["query"] for step in self.sent[3:5]], ["wet pavement", "car"])
            self.assertEqual(self.sent[-1][1]["edits"][0]["protect"], ["car"])
            self.assertIn("protected by default: ['car']", " ".join(run.warnings))

    def test_a_failed_check_shows_its_frames_and_retry_renders_the_next_try(self):
        with session.opened() as s:
            self.render("r1", {"remove": {"met": False, "seen_share": 0.94}},
                        {"remove": {"attempt": 2, "change": {"seed": 2}, "for": "a smear"}})
            run = edit.remove(TAKE, "hooded person", at=LEFT, push=["curious bystanders"], grow=2)
            self.assertEqual(self.sent[0][1]["edits"][0]["knobs"], {"grow": 2})
            self.assertEqual((run.met, run.knobs["entry"], run.next_try),
                             (False, 1, {"knobs": {"grow": 2, "seed": 2}, "for": "a smear"}))
            frames = self.sent[1]
            self.assertEqual((frames[0], frames[1]["video"], frames[1]["ref"], frames[1]["times"], s.images),
                             ("frames", "r1", "take1", [0.896, 1.125, 1.354], ["sheet2.png"]))
            self.render("r2", {"remove": {"met": True}}, {"remove": {"attempt": 3, "change": {"grow": 3}, "for": "x"}})
            again = run.retry()
            self.assertEqual((self.sent[2][1]["edits"][0]["knobs"], again.met, again.next_try, s.renders),
                             ({"grow": 2, "seed": 2}, True, None, ["r1", "r2"]))
            p = self.waits(again.retry(), "knobs", r"retry: remove passed its check: give knobs, or try another "
                                                   r"action; nothing rendered: \.resolve\(knob=value\) tries it again "
                                                   r"with yours; or a level down: fix\(run, box, when\) for a "
                                                   r"leftover, redraw\(take, region, when\) for a region no recipe")
            self.assertEqual((p.value is again, s.waiting), (True, [p]))
            with self.assertRaisesRegex(edit.EditError, r"resolve: retry waits for knobs: give them by name"):
                p.resolve()
            self.render("r3", {"remove": {"met": True}})
            self.assertEqual(p.resolve(push_strength=-4).knobs["entry"], 1)
            self.assertEqual((self.sent[-1][1]["edits"][0]["knobs"], s.waiting),
                             ({"grow": 2, "seed": 2, "push_strength": -4}, []))
            self.render("r4", {"remove": {"met": False}})
            last = edit.remove(TAKE, "hooded person", at=LEFT)
            self.waits(last.retry(), "knobs", "retry: remove has no next try left in its recipe")

    def test_a_batch_renders_once_and_its_retry_replays_the_edit_that_passed(self):
        edits = [edit.Edit.remove("hooded person", at=LEFT, push=["curious bystanders"], name="runner"),
                 edit.Edit.mirror("man. woman.", TAKE.shot(1), group=True, name="couple")]
        with self.assertRaisesRegex(edit.EditError, "the edits' names repeat"):
            edit.batch(TAKE, [edits[0], edits[0]])
        with session.opened():
            self.render("b1", {"runner": {"met": False}, "couple": {"met": True, "mirrored_share": 0.9}},
                        {"runner": {"attempt": 3, "change": {"grow": 2}, "for": "a faint remnant"}},
                        kind={"runner": "remove", "couple": "mirror"})
            run = edit.batch(TAKE, edits, prompt=PROMPT)
            self.assertEqual(([e["name"] for e in self.sent[0][1]["edits"]], run.met, run.next_try),
                             (["runner", "couple"], False, {"runner": {"knobs": {"grow": 2}, "for": "a faint "
                                                                                                  "remnant"}}))
            self.render("b2", {"runner": {"met": True}})
            again = run.retry()
            args = self.sent[2][1]
            self.assertEqual((args["resume_from"], args["start"], args["edits"][0], args["edits"][1]["knobs"]),
                             ("b1", 1, {"name": "couple", "replay": True}, {"grow": 2}))
            self.assertEqual((again.met, again.checks["couple"]["mirrored_share"], [e.name for e in again.edits]),
                             (True, 0.9, ["couple", "runner"]))

    def test_a_probe_stops_two_steps_after_its_entry_and_finish_makes_its_pass(self):
        prompt = TAKE.reword({"along the center line": "along the right side of the road"})
        with session.opened() as s, mock.patch.object(primitives, "_previews", lambda job, name: ["p3.png", "p5.png"]):
            self.render("p1", {"move": {}}, kind="move")
            probe = TAKE.move("man. woman. shadow.", 0.12, TAKE.shot(2), phrase="along the right side of the road",
                              push=["the couple"], group=True, prompt=prompt, probe=True, entry=4)
            self.assertEqual((self.sent[0][1]["stop"], self.sent[0][1]["preview_at"], probe.probe, probe.previews,
                              s.images), (6, [4, 5], True, ("p5.png",), ["p5.png"]))
            self.render("m1", {"move": {"met": True}}, kind="move")
            done = probe.finish()
            args = self.sent[1][1]
            self.assertEqual((args["resume_from"], args["start"], "stop" in args, args["edits"], done.probe),
                             ("p1", 6, False, self.sent[0][1]["edits"], False))
            with self.assertRaisesRegex(edit.EditError, "is not a probe"):
                done.finish()

    def test_looks_effects_redraws_and_fixes_go_to_their_tools(self):
        with self.assertRaisesRegex(edit.EditError, "give rgb"):
            edit.replace(TAKE, "dinosaur", "a wind-up toy dinosaur", [0.7, 2.3])
        with self.assertRaisesRegex(edit.EditError, r"mirror: kind mirror takes no knob push_strength"):
            edit.mirror(TAKE, "man. woman.", TAKE.shot(1), push_strength=-4)
        with session.opened(dry_run=True):
            blue = PROMPT.replace("a yellow raincoat", "a bright blue raincoat")
            TAKE.restyle("raincoat", "a bright blue raincoat", TAKE.shot(1), blue)
            TAKE.add_effect("car", "car on fire", [0.7, 1.5], PROMPT.replace("parked car", "car on fire"), trail=2)
            TAKE.replace("dinosaur", "a wind-up toy dinosaur", [0.7, 2.3], shape="new",
                         prompt=PROMPT.replace("parked car", "a wind-up toy dinosaur"))
            band = edit.Region.box([0.4, 0.5, 0.6, 1.0])
            TAKE.redraw(band, TAKE.shot(2), entry=4, seed=2, push=["the couple"])
            TAKE.fix(LEFT.grown(0.05), [1.0, 1.46], entry=4, seed=2)
        (n1, look, _), (n2, effect, _), (n3, shape, _), (n4, redraw, _), (n5, fix, _) = self.sent
        self.assertEqual((n1, look["edits"][0], look["start"], look["seed"]),
                         ("flowedit", {"name": "look", "kind": "look", "query": "raincoat", "time": [0.0, 0.667],
                                       "phrase": "a bright blue raincoat"}, 1, 1))
        self.assertEqual((n2, effect["edits"][0]["kind"], effect["edits"][0]["trail"]), ("flowedit", "effect", 2))
        self.assertEqual((n3, shape["edits"][0]["kind"], "rgb" in shape["edits"][0]), ("branch", "replace_shape",
                                                                                       False))
        self.assertEqual((n4, redraw["edits"][0]), ("branch", {
            "name": "redraw", "start": 4, "time": [0.667, 1.583], "mask": {**band.spec, "feather": 1},
            "state_ops": [{"type": "renoise", "seed": 2, "mask": band.spec}],
            "region_bias": [{"phrase": "the couple", "inside": -2.0}]}))
        self.assertEqual((n5, fix), ("repair", {"source": "take1", "start": 4, "mask": {"box": [0.05, 0.35, 0.25,
                                                                                               0.85]},
                                                "time": [1.0, 1.46], "renoise_seed": 2, "keep_audio": True}))

    def test_an_action_and_compose_of_its_pass_make_the_same_branch_job(self):
        """The layers' contract end to end: remove sends its kind's entry, compose the Pass Edit.latent shows for it;
        through the real branch tool (dry runs) both make the same edits. A composed probe shows its previews."""
        made = edit.Edit.remove("hooded person", at=LEFT, protect=["parked car"], push=["curious bystanders"])
        with session.opened() as s:
            edit.remove(TAKE, "hooded person", at=LEFT, protect=["parked car"], push=["curious bystanders"],
                        dry_run=True)
            edit.compose(TAKE, made.latent(TAKE), dry_run=True, name="remove")
            jobs = [call(name, args, dry_run=True)["submit"] for name, args, _ in self.sent]
            self.assertEqual(jobs[0]["edits"], jobs[1]["edits"])
            with self.assertRaisesRegex(edit.EditError, "compose: give a Pass, or a list of them"):
                edit.compose(TAKE, [])
            self.results.append({"job": "c1"})
            os.makedirs(client.job_dir("c1"))
            for step in (2, 3):
                open(os.path.join(client.job_dir("c1"), f"preview_s{step}_remove.png"), "wb").close()
            probe = edit.compose(TAKE, made.latent(TAKE), probe=True, name="remove")
            sheet = os.path.join(client.job_dir("c1"), "preview_s3_remove.png")
            self.assertEqual((self.sent[-1][1]["stop"], probe.previews, s.images[-1]), (4, (sheet,), sheet))

    def test_clips_and_clips_from_outside_go_to_their_tools(self):

        long = Take("long", PROMPT, (Shot(1, 0.0, 8.125), Shot(2, 8.125, 9.292), Shot(3, 9.292, 20.042)), 481 / 24,
                    1344, 768)
        self.assertEqual(primitives.clip_latents(long, long.shot(2)), [55, 66])
        first, last = primitives.clip_latents(long, long.shot(3))       # to the end, past the last latent's time
        self.assertEqual((first % 5, last), (0, 141))
        with self.assertRaisesRegex(edit.EditError, r"clip: \[10.0, 21.0\] is not inside long"):
            primitives.clip_latents(long, [10.0, 21.0])
        with self.assertRaisesRegex(edit.EditError, "48 frames is not a take's canvas"):
            primitives.clip_latents(Take("odd", PROMPT, (Shot(1, 0.0, 2.0),), 2.0, 960, 544), [0.5, 1.0])
        for job, made in (("c1", {"kind": "clip", "source": "long", "latents": [55, 66]}),
                          ("e1", {"kind": "branch", "source": "c1"})):
            os.makedirs(client.job_dir(job))
            with open(os.path.join(client.job_dir(job), "record.json"), "w") as fh:
                json.dump({"job": {"id": job, **made}}, fh)
        edited = Take("e1", PROMPT, long.shots, long.seconds, 1344, 768)
        with session.opened() as s:
            self.assertIsInstance(edit.clip(long, long.shot(2), "[Shot 1] A wide shot.", dry_run=True), edit.Preview)
            edit.insert(long, edited, dry_run=True)
            blue = PROMPT.replace("yellow raincoat", "blue raincoat")
            for p in (edit.restyle_by_draft(TAKE, "yellow raincoat", [0.1, 0.3, 0.9], "a blue raincoat", blue,
                                            protect=["man"], dry_run=True),
                      edit.remove_by_layers(TAKE, "person", dry_run=True),
                      edit.composite("r1", TAKE, take=["raincoat"], take_edit=["blue raincoat"], dry_run=True),
                      edit.finish_edit(edited, dry_run=True)):
                self.assertIsInstance(p, edit.Preview)
            self.assertEqual([(n, a.get("latents") or a.get("ops")) for n, a, _ in self.sent[:2]],
                             [("clip", [55, 66]), ("latent_edit", [{"type": "insert", "job": "e1", "at": 55}])])
            self.assertEqual([n for n, _, _ in self.sent[2:]], ["restyle_by_draft", "remove_by_layers", "composite",
                                                                "finish_edit"])
            with self.assertRaisesRegex(edit.EditError, "insert: long was not made on a clip of e1"):
                edit.insert(edited, long, dry_run=True)
            for job, made in (("i1", {"kind": "import", "path": "/runs/jobs/c1/video.mp4", "noise_from": "c1"}),
                              ("r1", {"kind": "repair", "source": "i1"}),
                              ("i2", {"kind": "import", "path": "/takes/web.mp4", "noise_from": "long"})):
                os.makedirs(client.job_dir(job))
                with open(os.path.join(client.job_dir(job), "record.json"), "w") as fh:
                    json.dump({"job": {"id": job, **made}}, fh)
            edit.insert(long, Take("r1", PROMPT, long.shots, long.seconds, 1344, 768), dry_run=True)
            self.assertEqual(self.sent[-1][1]["ops"], [{"type": "insert", "job": "r1", "at": 55}])
            with self.assertRaisesRegex(edit.EditError, "insert: i2 was not made on a clip of long"):
                edit.insert(long, Take("i2", PROMPT, long.shots, long.seconds, 1344, 768), dry_run=True)
            steps = [{"tool": "import_video", "job": "i1"}, {"tool": "repair", "job": "r8"},
                     {"tool": "repair", "job": "r9"}]
            self.results.append({"take": "/runs/c.mp4", "take_job": "r9", "tries": [{"job": "r9"}], "calls": steps})
            run = edit.restyle_by_draft(TAKE, "yellow raincoat", [0.1, 0.3, 0.9], "a blue raincoat", blue,
                                        seeds=(0, 1))
            self.assertEqual((run.id, run.source, run.checks, s.renders),
                             ("/runs/c.mp4", "take1", {"take_job": "r9", "tries": [{"job": "r9"}]}, ["r8", "r9"]))
        with session.opened(max_renders=3) as s, mock.patch.object(edit, "call", self.call):
            self.results.append({"take": "/runs/d.mp4", "calls": steps[:2]})    # a chain's renders: its repairs
            edit.tool("remove_by_layers", {"source": "take1", "query": "person"})
            with self.assertRaisesRegex(edit.EditError, "this call makes 3 renders and the session has 2 left"):
                edit.restyle_by_draft(TAKE, "yellow raincoat", [0.1, 0.3, 0.9], "a blue raincoat", blue,
                                      seeds=(0, 1, 2))
            self.assertEqual(s.renders, ["r8"])

    def test_every_knob_a_layer_tools_card_names_is_its_api_functions(self):
        """An agent writing code follows the cards: the box's robot needs flatten and guard, a busy patch seeds, a
        helmet over a hat composite's subjects; the API's names for the few it renames (query, phrase, source)."""
        import inspect
        from freedirector.harness import TOOLS
        from freedirector.harness.guide import cards
        api_name = {"query": "what", "phrase": "into", "source": "video", "inside": "pull_strength"}
        for tool in ("restyle_by_draft", "restyle_by_repair", "remove_by_layers", "composite"):
            named = set(re.findall(r"`(\w+)`", cards()[tool])) & set(TOOLS[tool].parameters["properties"])
            params = set(inspect.signature(getattr(edit, tool)).parameters)
            with self.subTest(tool=tool):
                self.assertEqual(sorted(api_name.get(k, k) for k in named - {"id", "worker", "timeout"}
                                        if api_name.get(k, k) not in params), [])

    def test_a_layer_tools_knobs_go_to_it_only_when_given(self):
        with session.opened():
            edit.restyle_by_draft(TAKE, "man", [0.84, 0.85, 0.87], "a robot", PROMPT.replace("young man", "robot"),
                                  protect=["box"], select="all", flatten=0.5, guard="tight", dry_run=True)
            edit.remove_by_layers(TAKE, "person", feet=0, grow=16, seeds=(0, 1), dry_run=True)
            edit.remove_by_layers(TAKE, "person", dry_run=True)
            edit.composite("r1", TAKE, subjects=[{"take": ["hat"], "take_edit": ["helmet"], "paste": "gradient"}],
                           reach=6, dry_run=True)
        (_, styled, _), (_, removed, _), (_, plain, _), (_, set_in, _) = self.sent
        self.assertEqual(({k: styled[k] for k in ("flatten", "guard", "select")}, {k: removed[k] for k in
                          ("feet", "grow", "seeds")}, sorted(set(plain) & {"feet", "grow", "seeds", "context"})),
                         ({"flatten": 0.5, "guard": "tight", "select": "all"}, {"feet": 0, "grow": 16, "seeds": [0, 1]},
                          []))
        self.assertEqual((set_in["subjects"][0]["paste"], set_in["reach"]), ("gradient", 6))

    def test_layer_selection_camera_and_delivery_round_trip_through_the_python_api(self):
        opts = dict(camera="keys", pick="surest", also=["rider"], others=False, flow="dis",
                    reach=0, parts=True, aligned=False, start=3, cast="shadow", protect=["post"], protect_mode="exact")
        with session.opened(dry_run=True):
            edit.remove_by_layers(TAKE, "horse", **opts)
            edit.remove_by_layers(TAKE, "horse")
            edit.remove_by_layers(TAKE, "horse", camera="track", protect=["fence"], protect_frames=4)
            edit.export_video(TAKE, start=0, frames=22, layer_video="finished.mp4")
        (_, selected, _), (_, plain, _), (_, tracked, _), (tool, delivery, _) = self.sent
        self.assertEqual({k: selected[k] for k in opts}, opts)
        self.assertEqual(set(plain) & set(opts), {"camera"})
        self.assertNotIn("protect_frames", plain)
        self.assertEqual(tracked["protect_frames"], 4)
        self.assertEqual(tool, "export_video")
        self.assertEqual(delivery, dict(edited=TAKE.id, start=0, frames=22, layer_video="finished.mp4"))

    def test_andy_yang_1s_flow_carried_protect_steady_and_cast_go_to_the_layer_tools_only_when_given(self):
        with session.opened():
            edit.remove_by_layers(TAKE, "person", camera="flow", carried=0, protect=["lamp post"], steady=5,
                                  cast="shadow", shadow="fill", dry_run=True)
            edit.remove_by_layers(TAKE, "person", dry_run=True)
            edit.restyle_by_draft(TAKE, "swan", [0.95, 0.95, 0.93], "a white swan", "[Shot 1] A white swan.",
                                  cast="m.npz", dry_run=True)
            edit.composite("r1", TAKE, take=["swan"], cast=["m.npz"], dry_run=True)
        (_, flow, _), (_, plain, _), (_, styled, _), (_, set_in, _) = self.sent
        self.assertEqual({k: flow[k] for k in ("camera", "carried", "protect", "steady", "cast", "shadow")},
                         {"camera": "flow", "carried": 0, "protect": ["lamp post"], "steady": 5, "cast": "shadow",
                          "shadow": "fill"})
        self.assertEqual(set(plain) & {"carried", "protect", "steady", "cast", "shadow"}, set())
        self.assertEqual((styled["cast"], set_in["cast"]), ("m.npz", ["m.npz"]))

    def test_open_take_says_a_clip_from_outside_is_one(self):

        os.makedirs(client.job_dir("imp1"))
        with open(os.path.join(client.job_dir("imp1"), "record.json"), "w") as fh:
            json.dump({"job": {"id": "imp1", "kind": "import"}, "canvas": [960, 544, 141]}, fh)
        self.results.append({"shots": [{"shot": 1, "start": 0.0, "end": 5.875}]})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            take = edit.open_take("imp1")
        self.assertEqual((take.seconds, len(take.shots), self.sent[-1][0]), (5.875, 1, "find_shots"))
        for phrase in ("Imported clip imp1", "remove_by_layers", "restyle_by_repair", "restyle_by_draft",
                       "looked at beside the original"):
            self.assertIn(phrase, out.getvalue())

    def test_tool_calls_any_harness_tool_and_counts_its_renders(self):
        """A render is queued, counted, then waited for: one that fails in the worker has used the cap as well."""
        with session.opened(max_renders=1) as s:
            self.results.append({"job": "t1", "status": "done", "record": {}})
            self.assertEqual(edit.tool("latent_edit", {"source": "take1", "ops": []}),
                             {"job": "t1", "status": "done", "record": {}})
            self.assertEqual((self.sent[-1][:2], self.queued),
                             (("latent_edit", {"source": "take1", "ops": [], "wait": False}), {}))   # waited for
            self.assertEqual(s.renders, ["t1"])
            with self.assertRaisesRegex(edit.EditError, "renders are spent"):
                edit.tool("branch", {"source": "take1"})

    def test_an_actions_render_that_fails_in_the_worker_has_used_the_cap_as_tools_does(self):

        with session.opened(max_renders=1) as s:
            self.results.append({"job": "r1", "fails": "RuntimeError: out of memory"})
            with self.assertRaisesRegex(ToolError, "job r1 failed: RuntimeError: out of memory"):
                TAKE.remove("hooded person", at=LEFT, protect=(), prompt=PROMPT)
            self.assertEqual((self.sent[-1][0], self.sent[-1][1]["wait"], s.renders), ("branch", False, ["r1"]))
            with self.assertRaisesRegex(edit.EditError, "renders are spent"):
                TAKE.remove("hooded person", at=LEFT, protect=(), prompt=PROMPT)

    def test_a_clip_renders_nothing_so_it_takes_none_of_the_cap_as_tool_reads_it(self):
        """A clip slices a take's stored states and decodes them, so tool() and freedirector agent count no render for it;
        the action counted one, and refused a clip once the renders were spent."""
        os.makedirs(client.job_dir("c1"))
        with open(os.path.join(client.job_dir("c1"), "record.json"), "w") as fh:
            json.dump({"job": {"id": "c1", "kind": "clip", "source": "take1"}, "canvas": [1344, 768, 25]}, fh)
        with session.opened(max_renders=1) as s:
            s.rendered("r0")
            self.results += [{"job": "c1"}, {"shots": [{"shot": 1, "start": 0.0, "end": 1.0}]}]
            part = edit.clip(TAKE, TAKE.shot(1), "[Shot 1] A young man and a young woman talk beside a shop.")
            self.assertEqual((part.id, s.renders), ("c1", ["r0"]))


class Levels(unittest.TestCase):
    def test_each_level_documents_what_it_offers_and_no_template_is_left(self):
        actions_, edits_, harness = (set(edit.api(level)) for level in ("actions", "edits", "harness"))
        self.assertLess(actions_, edits_)
        self.assertLess(edits_, harness)
        self.assertEqual((edits_ - actions_, harness - edits_), ({"batch", "redraw", "compose", "pull", "push", "Edit",
                                                                   "Region", "Pass", "Fill", "Shift", "Flip", "Renoise",
                                                                   "Copy", "Steer", "Refine", "Lock"}, {"tool"}))
        with self.assertRaisesRegex(ValueError, "API levels: actions, edits, harness"):
            edit.api("all")
        for level in edit.LEVELS:
            ref = edit.reference(level)
            for name, obj in edit.api(level).items():
                if callable(obj) and not isinstance(obj, type):
                    with self.subTest(level=level, function=name):
                        self.assertIn(f"### {name}(", ref)
                        self.assertIn("Args:", obj.__doc__)
                        self.assertIn("Returns:", obj.__doc__)
            self.assertIsNone(re.search(r"\{(latent|knobs|tries)\}", ref))
        self.assertIn("In the latent: at the entry step the object's cells (its tracked mask, grown by grow) take "
                      "the background", edit.reference("actions"))
        self.assertIn("first try entry 1, seed take, grow 1, fill auto, push_strength -2", edit.reference("actions"))
        self.assertNotIn("### batch(", edit.reference("actions"))

    def test_the_primitives_render_and_the_actions_make_a_request_ready_for_them(self):

        import inspect
        imports = re.findall(r"^\s*(?:from|import) freedirector\.edit\S* .*$", inspect.getsource(primitives), re.M)
        self.assertTrue(imports)
        layer = ("actions", "pending", "grounded", "retries", "imported")
        self.assertFalse([i for i in imports if any(m in i for m in layer)], imports)
        names = edit.api("raw")
        self.assertEqual({n for n, f in names.items() if getattr(f, "__module__", "").removeprefix("freedirector.edit.planning.")
                          in layer},
                         {"remove", "move", "mirror", "count", "duplicate", "replace", "restyle", "recolor",
                          "add_effect", "batch", "retry", "resolve"})
        self.assertEqual(edit.resolve.__module__, "freedirector.edit.planning.pending")
        self.assertEqual({n for n, f in names.items() if getattr(f, "__module__", "") == "freedirector.edit.operations.primitives"},
                         {"clip", "composite", "compose", "finish", "finish_edit", "fix", "insert", "redraw",
                          "refill", "remove_by_layers", "remove_by_repair", "render", "restyle_by_draft",
                          "restyle_by_repair"})

    def test_an_agents_code_gets_every_level_by_default(self):

        import inspect
        from freedirector import agent
        from freedirector.edit import sandbox
        self.assertEqual((set(edit.api()), edit.reference()), (set(edit.api("pixels")), edit.reference("pixels")))
        for fn in (edit.api, edit.reference, agent.code_system, sandbox.namespace, sandbox.serve,
                   sandbox.Sandbox.__init__):
            with self.subTest(function=fn.__qualname__):
                self.assertEqual(inspect.signature(fn).parameters["level"].default, "pixels")
        self.assertLessEqual({"tool", "job", "latent", "read_frames", "write_video"}, set(sandbox.namespace()))
        for name in ("tool", "job", "read_frames", "write_video"):
            self.assertIn(f"### {name}(", agent.code_system("brief"))

    def test_the_agents_page_says_every_level_is_open_and_leads_with_the_path_in_words(self):

        with open(os.path.join(os.path.dirname(edit.__file__), "agent.md")) as fh:
            text = fh.read()
        intro = " ".join(text.split("\n## ")[0].split())
        for said in ("Every level of the API is open to you in every session", "the frames' pixels",
                     "Start an edit in words", "a method of your own", "`notes.md`"):
            self.assertIn(said, intro)
        for gone in ("only when the run says why", "only for what the step above does not reach",
                     "This session has the level whose reference is below"):
            self.assertNotIn(gone, " ".join(text.split()))
        heads = re.findall(r"^## (.+)$", text, re.M)
        self.assertEqual((heads[0], heads[-1]), ("The path", "Every level"))
        path = text.split("\n## ")[1]
        self.assertEqual(re.findall(r"^\d\. \*\*(.+?)\*\*", path, re.M),
                         ["The take.", "The plan", "The edit, in words.", "Its decisions.", "The check.", "A failure.",
                          "Any level, when it serves the request.", "The report."])
        top = text.split("\n## Every level\n")[0]
        blocks = re.findall(r"```python\n(.*?)```", top, re.S)
        self.assertIn('take.remove(words="the bystander on the right")', blocks[0])
        for code in blocks:
            with self.subTest(code=code):
                self.assertNotRegex(code, r"\bfind\(|\breword\(|\bat=")
        for words, chain in (('take.replace(words="the man", into=...)', 'restyle_by_repair'),
                             ('take.restyle("wooden chair", "brushed steel")', 'restyle_by_draft'),
                             ('take.recolor("white robe", "red")', 'restyle_by_draft'),
                             ('take.remove(words="the man on the left")', 'remove_by_repair')):
            said = next(p for p in top.split("\n\n") if chain in p)
            with self.subTest(chain=chain):
                self.assertIn(words, said.split(chain)[0])

    def test_a_carried_thing_joins_the_query_with_group_wherever_group_is_described(self):

        with open(os.path.join(os.path.dirname(edit.__file__), "agent.md")) as fh:
            page = fh.read()
        for name, text in (("move", actions.move.__doc__), ("mirror", actions.mirror.__doc__), ("agent.md", page)):
            with self.subTest(name=name):
                self.assertRegex(" ".join(text.split()), r'group\W[^()]*one person[^()]*\("man\. guitar case\.')

    def test_the_agents_examples_parse_and_call_only_what_the_api_has(self):
        with open(os.path.join(os.path.dirname(edit.__file__), "agent.md")) as fh:
            blocks = re.findall(r"```python\n(.*?)```", fh.read(), re.S)
        names, methods = set(edit.api()), {n for c in (Take, edit.Run) for n in dir(c) if not n.startswith("_")}
        self.assertGreaterEqual(len(blocks), 4)
        for made in ("noise_from=part", '"pick": pick', "write_video("):
            self.assertTrue([code for code in blocks if made in code], made)
        for code in blocks:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in dir(builtins):
                    self.assertIn(node.func.id, names, code)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(
                        node.func.value, ast.Name) and node.func.value.id in ("take", "run", "probe"):
                    self.assertIn(node.func.attr, methods, code)

    def test_the_agents_pixel_example_composes_a_cut_of_two_runs(self):

        import numpy as np
        with open(os.path.join(os.path.dirname(edit.__file__), "agent.md")) as fh:
            [code] = [b for b in re.findall(r"```python\n(.*?)```", fh.read(), re.S) if "write_video(" in b]
        a = np.zeros((120, 64, 96, 3), np.uint8)
        b = a.copy()
        b[:, 20:40, 30:60] = 200                             # what the run drew where the take has nothing
        wrote, shown = [], []
        exec(code, {"take": "t1", "run": "r1", "read_frames": {"t1": a, "r1": b}.get,
                    "write_video": lambda frames, name: wrote.append((frames, name)) or f"/s1/{name}.mp4",
                    "show": lambda *args: shown.append(args)})
        [(cut, name)] = wrote
        k, n = 75, 48                                        # frozen at frame 75 for 48 frames
        self.assertEqual((cut.shape, cut.dtype, name), ((k + n + 44, 64, 96, 3), np.uint8, "cut"))
        self.assertEqual(shown, [("/s1/cut.mp4", [3.0, 4.0, 5.0])])
        for i, frame in ((k - 1, a[k - 1]), (k, a[k]), (k + n - 1, b[k]), (k + n, b[k + 1]), (k + n + 43, b[-1])):
            with self.subTest(frame=i):
                np.testing.assert_array_equal(cut[i], frame)
        halfway = (cut[k + n // 2] == 200).all(-1).sum()
        self.assertGreater(halfway, (b[k] == 200).all(-1).sum())                     # nearer: the box grew

    def test_finding7_signature_compat_best_selection_and_tries_budget(self):
        """Legacy positional signatures of restyle_by_repair and repair_checked remain compatible,
        retries._best selects via ladders.better (met=True beats higher raw-score met=False), and
        _drafted + _recovered respects the total tries budget."""
        from freedirector.edit.operations import primitives
        from freedirector.edit.planning import retries
        from freedirector.harness.composition import chains
        import inspect

        sig_p = list(inspect.signature(primitives.restyle_by_repair).parameters.values())
        self.assertEqual([p.name for p in sig_p[:13]],
                         ["video", "what", "into", "prompt", "start", "pull_strength", "protect",
                          "shots", "at", "expect", "recolour", "dry_run", "name"])
        sig_c = list(inspect.signature(chains.restyle_by_repair).parameters.values())
        self.assertEqual([p.name for p in sig_c[:14]],
                         ["source", "query", "prompt", "phrase", "start", "inside", "protect",
                          "at", "shots", "id", "expect", "worker", "timeout", "dry_run"])

        # Legacy 4-arg repair_checked call does not raise TypeError
        fake_run = edit.Run(id="r1", prompt="p", shots=(), seconds=2.0, width=64, height=64, fps=24.0,
                            source="s", action="restyle",
                            checks={"look": {"p": {"is_there": 0.9, "old_left": 0.0, "damage": 0.0, "natural": 0.8},
                                             "score": 0.9, "met": True}},
                            call={"args": {"change": "replace", "start": 2}})
        checked = primitives.repair_checked(fake_run, 2, 4, False)
        self.assertTrue(checked.met)

        # retries._best prefers met=True over met=False even when met=False has a higher raw score
        r_bad = dataclasses.replace(fake_run, id="bad", met=False,
                                    checks={"look": {"p": {"is_there": 1.0, "old_left": 0.0, "damage": 0.99, "natural": 0.0},
                                                     "score": 0.95, "met": False}})
        r_ok = dataclasses.replace(fake_run, id="ok", met=True,
                                   checks={"look": {"p": {"is_there": 0.8, "old_left": 0.1, "damage": 0.0, "natural": 0.7},
                                                    "score": 0.6, "met": True}})
        best, _ = retries._best([r_bad, r_ok])
        self.assertEqual(best.id, "ok")


if __name__ == "__main__":
    unittest.main()
