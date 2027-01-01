# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The kinds of edit (freedirector.harness.rendering.kinds) and branch's edits by kind: an attempt changes one knob of the kind's
defaults, each kind builds the edit it describes, and a dry run checks each kind's object mask (no model needed: the
mask is stood in for).

    python -m unittest tests.planning.test_kinds
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import torch

from freedirector.inference import sampler
from freedirector.codecs import viz
from freedirector.harness import ToolError, call, client, tools
from freedirector.harness.rendering import kinds as K
from freedirector.worker import Masks

SHOT = [4.917, 5.834]
TOY = dict(name="toy", kind="replace", time=[15.583, 18.8], query="dinosaur", shots=[[15.583, 17.25], [17.25, 18.75]],
           phrase="toy dinosaur", rgb=[0.25, 0.38, 0.05], protect=["car"])
EXAMPLES = [
    dict(name="mirror", kind="mirror", time=[0, 1.25], query="man. woman.", group=True),
    dict(name="bystander", kind="remove", time=SHOT, query="hooded person", at=[0.14, 0.55, 5.0],
         push=["curious bystanders", "dark hooded raincoats"], protect=["man. woman."]),
    TOY]
FIRE = dict(name="fire", kind="effect", time=[5.833, 6.85], query="airplane", phrase="engine on fire",
            trail=[[0, -0.07], [0, -0.14]])


class Settings(unittest.TestCase):
    def test_knobs_set_by_name_over_an_attempt_and_their_refusals(self):
        """A knob given by name is set over the kind's try; a switch off removes its part, room object drops the box
        round the object, fill hold is the worker's knn_hold; refine and lock follow a later entry; a knob a kind
        does not take, or a value outside its schema, is refused."""
        s = K.settings("move", 2, entry=4, push_strength=-5)
        self.assertEqual((s["start"], s["inside"], s["push"]), (4, 3, -5))
        self.assertNotIn("lock", K.settings("replace", lock=False))
        self.assertEqual(K.settings("replace", room="object")["room"], {"dilate": 1, "temporal": 1})
        self.assertEqual(K.settings("remove", fill="hold")["op"]["fill"], "knn_hold")
        self.assertEqual(K.settings("mirror", entry=4)["refine"]["at"], 4)
        self.assertEqual(K.knob_values("replace", K.settings("replace", room="object", paint=False)),
                         {"entry": 1, "seed": "take", "grow": 1, "room": "object", "pull_strength": 3,
                          "paint": False, "lock": True})
        with self.assertRaisesRegex(ValueError, r"kind mirror takes no knob push_strength \(its knobs: entry, seed, "
                                                r"grow, fill, refine\)"):
            K.settings("mirror", push_strength=-4)
        with self.assertRaisesRegex(ValueError, "entry: 9 is above the maximum 6"):
            K.settings("remove", entry=9)
        with self.assertRaisesRegex(ValueError, "fill hold is remove's"):
            K.settings("move", fill="hold")
        edit, info = K.expand(dict(EXAMPLES[1], knobs={"grow": 2, "push_strength": -4}))
        self.assertEqual((edit["region_bias"][0]["inside"], info["knobs"], info["next"]["change"]),
                         (-4, {"grow": 2, "push_strength": -4}, {"seed": 2}))
        self.assertIn("kind remove takes no knob room", K.problems(dict(EXAMPLES[1], knobs={"room": "box"}))[0])

    def test_the_reference_gives_each_kind_its_latent_knobs_and_tries(self):
        ref = K.reference()
        for kind, recipe in K.KINDS.items():
            with self.subTest(kind=kind):
                self.assertIn(f"## {kind}\n\n{recipe.about}.\n\n**In the latent:** {recipe.latent}.", ref)
                for name in recipe.knobs:
                    self.assertIn(f"| {name} | ", ref)
        self.assertIn("4. push_strength -4: it grows back whole", ref)

    def test_an_attempt_changes_only_its_knob(self):
        first = K.settings("remove")
        self.assertEqual((first["op"]["seed"], first["op"]["fill"], first["mask"]["dilate"], first["push"]),
                         ("take", "auto", 1, -2))
        self.assertEqual(K.settings("remove", 2)["op"]["seed"], 2)
        third = K.settings("remove", 3)
        self.assertEqual((third["op"]["seed"], third["mask"]["dilate"]), ("take", 2))    # the take's noise again
        self.assertEqual(({"lock", "paint"} & set(K.settings("replace", 2)), {"lock", "paint"} & set(K.settings(
            "replace", 3))), ({"paint"}, set()))
        self.assertEqual([(K.settings("move", a)["start"], K.settings("move", a)["inside"]) for a in (1, 2, 3, 4)],
                         [(2, 2), (2, 3), (3, 2), (4, 2)])
        self.assertNotIn("refine", K.settings("mirror", 3))
        with self.assertRaisesRegex(ValueError, "attempts 1-5"):
            K.settings("remove", 6)
        with self.assertRaisesRegex(ValueError, "attempts 1-5"):
            K.settings("move", 6)

    def test_a_move_steers_its_new_places_words_there(self):
        """A move's phrase (the prompt's words for where the subject now runs) is steered into its new place, the
        object's cells shifted by dx; without a phrase its first try (pull_strength 3) changes nothing and is
        skipped."""
        entry = dict(name="run", kind="move", time=[8.15, 9.25], query="man. woman.", group=True, dx=0.11,
                     phrase="along the right side of the road")
        edit, info = K.expand(entry)
        bias = edit["region_bias"][0]
        self.assertEqual((bias["phrase"], bias["inside"]), ("along the right side of the road", 2))
        self.assertEqual(bias["region"], {**info["object"], "shift": [0, 0.11]})
        self.assertEqual(info["next"], {"attempt": 2, "change": {"pull_strength": 3},
                                        "for": "pulled back to the old place"})
        bare = {k: v for k, v in entry.items() if k != "phrase"}
        self.assertEqual(K.expand(bare)[0]["region_bias"], [])
        self.assertEqual(K.expand(bare)[1]["next"], {"attempt": 3, "change": {"entry": 3},
                                                     "for": "pulled back at pull_strength 3"})

    def test_every_kinds_first_try_is_on_the_takes_own_noise(self):

        seeded = [k for k in K.KINDS if k != "duplicate"]
        self.assertEqual({k: K.settings(k)["op"].get("seed") for k in seeded}, {k: "take" for k in seeded})
        self.assertEqual(K.settings("duplicate")["op"], {"type": "duplicate"})

    def test_the_table_gives_every_kind_its_first_try_and_its_tries_in_order_by_knob(self):
        table = K.table()
        for kind in K.KINDS:
            with self.subTest(kind=kind):
                self.assertIn(f"| {kind} | {K.KINDS[kind].about} |", table)
        self.assertIn("| entry 1, seed take, grow 1, fill auto, push_strength -2 | seed 2; grow 2; push_strength -4; "
                      "push_strength -6 |", table)
        self.assertIn("| entry 1, seed take, grow 1, room box, pull_strength 3, paint true, lock true | lock false; "
                      "paint false, lock false; pull_strength 4; seed 2 |", table)
        self.assertNotIn("shrink", table)

    def test_the_looks_table_gives_each_look_its_cells(self):
        self.assertEqual(K.looks_table().splitlines()[2:],
                         [f"| look | {K.LOOKS['look']['about']} | mask (min_share 0.02, dilate 0) |",
                          f"| effect | {K.LOOKS['effect']['about']} | mask (min_share 0.02, dilate 1) |"])


class Expand(unittest.TestCase):
    def test_a_removal_is_the_objects_own_cells_at_its_point(self):
        edit, info = K.expand(EXAMPLES[1])
        obj = info["object"]
        self.assertEqual({k: obj["detector"][k] for k in ("near", "min_share", "dilate", "temporal", "track", "within")},
                         {"near": [0.14, 0.55, 5.0], "min_share": 0.02, "dilate": 1, "temporal": 1, "track": True,
                          "within": SHOT})
        self.assertEqual(edit["state_ops"], [{"type": "remove", "fill": "auto", "seed": "take", "mask": obj}])
        self.assertEqual(edit["region_bias"], [{"phrase": "curious bystanders", "inside": -2},
                                               {"phrase": "dark hooded raincoats", "inside": -2}])
        self.assertEqual((info["attempt"], info["next"]),
                         (1, {"attempt": 2, "change": {"seed": 2}, "for": "the background where it was smeared or "
                                                                          "repeated"}))

    def test_an_attempt_that_changes_nothing_is_skipped_and_refused(self):
        """remove's last tries, push_strength -4 and -6, act on the entry's push words only."""
        bare = {k: v for k, v in EXAMPLES[1].items() if k != "push"}
        self.assertIsNone(K.expand(dict(bare, attempt=3))[1]["next"])
        with self.assertRaisesRegex(ValueError, r"attempt 4 \(push_strength -4\) .* its attempts that change it are "
                                                r"\[2, 3\]"):
            K.expand(dict(bare, attempt=4))
        self.assertEqual(K.expand(dict(EXAMPLES[1], attempt=3))[1]["next"],
                         {"attempt": 4, "change": {"push_strength": -4}, "for": "it grows back whole"})

    def test_a_replacement_without_paint_draws_the_new_object_from_the_prompt_alone(self):
        toy, _ = K.expand(dict(TOY, attempt=3))
        self.assertEqual(({"fill_rgb", "blur_mask"} & set(toy["state_ops"][0]), "lock" in toy), (set(), False))

    def test_a_groups_shot_without_a_point_masks_the_whole_group(self):
        couple = dict(EXAMPLES[0], time=[0, 2.5], shots=[[0, 1.25], [1.25, 2.5]], at=[0.4, 0.5, 0.5])
        leaves = [leaf["detector"] for leaf in K.expand(couple)[1]["object"]["union"]]
        self.assertEqual([(leaf.get("near"), leaf.get("all")) for leaf in leaves],
                         [([0.4, 0.5, 0.5], None), (None, True)])

    def test_a_shot_outside_the_edits_time_is_named(self):
        self.assertEqual(K.problems(dict(TOY, shots=[[15.583, 17.25], [19.0, 20.0]])),
                         ["shots [[19.0, 20.0]] are not inside the edit's time [15.583, 18.8]: each shot is a part "
                          "of it"])

    def test_a_removal_named_by_two_points_tracks_from_each(self):
        """The tracker lost the runner at 5.39 s, so a second point after the gap seeds it again."""
        points = [[0.14, 0.55, 5.0], [0.19, 0.6, 5.6]]
        _, info = K.expand(dict(EXAMPLES[1], at=points))
        self.assertEqual([leaf["detector"]["near"] for leaf in info["object"]["union"]], points)

    def test_a_mirror_a_count_and_a_replacement(self):
        mirror, info = K.expand(EXAMPLES[0])
        obj = info["object"]
        self.assertEqual(mirror["mask"]["union"], [obj, {**obj, "flip": True}])
        self.assertTrue(obj["detector"]["all"])
        self.assertEqual((mirror["start"], mirror["refine"]["query"]), (2, "man. woman."))
        count, info = K.expand({"name": "croissants", "kind": "count", "time": [0, 5.9], "query": "croissant"})
        self.assertEqual((info["object"]["detector"]["all"], info["object"]["detector"]["dilate"]), (True, 2))
        self.assertEqual((count["start"], count["state_ops"]), (1, [{"type": "renoise", "seed": "take",
                                                                    "mask": info["object"]}]))
        toy, info = K.expand(TOY)
        obj = info["object"]
        self.assertEqual(len(obj["union"]), 2)
        rooms = [part["intersect"] for part in toy["mask"]["union"]]           # a box in each shot, kept inside it
        self.assertEqual([box for _, box in rooms], [{"box": [0, 0, 1, 1], "time": w} for w in TOY["shots"]])
        self.assertEqual([room for room, _ in rooms],
                         [{**leaf, "bbox": True, "dilate": 1, "temporal": 1} for leaf in obj["union"]])
        paint = [part["intersect"] for part in toy["state_ops"][0]["blur_mask"]["union"]]   # the outline, per shot
        self.assertEqual((toy["state_ops"][0]["fill_rgb"], [box for _, box in paint]),
                         ([0.25, 0.38, 0.05], [{"box": [0, 0, 1, 1], "time": w} for w in TOY["shots"]]))
        self.assertEqual([cells for cells, _ in paint], [{**leaf, "temporal": 1} for leaf in obj["union"]])
        self.assertEqual((toy["region_bias"][0]["inside"], toy["lock"]), (3, {"from": 3, "blur": 2}))
        self.assertNotIn("shrink", info["settings"])

    def test_a_duplicate_copies_its_instance_and_rerenders_only_the_copys_place(self):
        """One more of an object: the instance's cells copied dx at step 2 (the worker's duplicate keeps the instance
        as it is), only the copy's place re-rendered and its phrase pulled there; it takes no seed (its copy keeps the
        instance's own noise)."""
        entry = dict(name="copy", kind="duplicate", time=SHOT, query="person", at=[0.2, 0.6, 5.2], dx=0.25,
                     phrase="a second hooded runner")
        edit, info = K.expand(entry)
        obj, new = info["object"], {**info["object"], "shift": [0, 0.25]}
        self.assertEqual((edit["start"], edit["mask"]), (2, {**new, "feather": 1}))
        self.assertEqual(edit["state_ops"], [{"type": "duplicate", "dx": 0.25, "mask": obj}])
        self.assertEqual(edit["region_bias"], [{"phrase": "a second hooded runner", "inside": 2, "region": new}])
        self.assertEqual(info["next"]["change"], {"entry": 3})
        self.assertEqual(K.problems(dict(entry, dx=None)), ["kind duplicate needs dx"])
        self.assertIn("kind duplicate takes no knob seed", K.problems(dict(entry, knobs={"seed": 2}))[0])

    def test_a_calls_tries_add_up_so_a_later_try_of_the_same_knob_comes_next(self):

        copy = dict(name="copy", kind="duplicate", time=SHOT, query="person", at=[0.2, 0.6, 5.2], dx=0.25)
        self.assertEqual(K.expand(dict(copy, knobs={"entry": 3}))[1]["next"]["change"], {"entry": 4})
        run = dict(name="run", kind="move", time=[8.15, 9.25], query="man. woman.", group=True, dx=0.11,
                   phrase="along the right side of the road", push=["the couple"])
        self.assertEqual(K.expand(dict(run, knobs={"pull_strength": 3, "entry": 3}))[1]["next"]["change"], {"entry": 4})
        self.assertIsNone(K.expand(dict(copy, knobs={"entry": 4}))[1]["next"])
        self.assertIsNone(K.expand(dict(copy, knobs={"entry": 6}))[1]["next"])
        bare_grow = dict(name="b", kind="remove", time=SHOT, query="person", at=[0.2, 0.6, 5.2], knobs={"grow": 3})
        self.assertEqual(K.expand(bare_grow)[1]["next"]["change"], {"seed": 2})    # other knobs' tries still come
        bare = dict(name="b", kind="remove", time=SHOT, query="person", at=[0.2, 0.6, 5.2])   # no push words
        self.assertIsNone(K.expand(dict(bare, attempt=3))[1]["next"])              # pushes change nothing here

    def test_a_later_try_never_changes_a_knob_the_caller_set_to_its_own_value(self):

        def chain(knobs):
            changes = []
            while len(changes) <= len(K.KINDS["replace"].tries):
                nxt = K.expand(dict(TOY, knobs=knobs))[1]["next"]
                if nxt is None:
                    break
                changes.append(nxt["change"])
                knobs = {**knobs, **nxt["change"]}
            return changes
        self.assertEqual(chain({"lock": True}), [{"pull_strength": 4}, {"seed": 2}])
        self.assertEqual(chain({"paint": True}), [{"lock": False}, {"pull_strength": 4}, {"seed": 2}])
        self.assertEqual(chain({}), [{"lock": False}, {"paint": False, "lock": False}, {"pull_strength": 4},
                                     {"seed": 2}])

    def test_what_a_kind_needs_and_what_it_does_not_use(self):
        self.assertEqual(K.problems({"name": "b", "kind": "remove", "time": SHOT, "query": "person"}),
                         ["kind remove needs at (points on it) or which (it in words)"])
        self.assertEqual(K.problems({"name": "b", "kind": "remove", "time": SHOT, "query": "person",
                                     "which": "the runner nearest the car"}), [])
        self.assertEqual(K.problems({"name": "t", "kind": "replace", "time": SHOT, "query": "jet", "phrase": "toy",
                                     "rgb": [0.5, 0.5, 0.5], "dx": 0.1, "start": 2}),
                         ["kind replace does not use dx, start"])
        self.assertEqual(K.problems({"name": "c", "kind": "count", "time": SHOT, "query": "cup", "at": [0.5, 0.5, 5]}),
                         ["a count re-renders every instance of its query: it takes no point (at)"])
        self.assertIn("names its object in every shot",
                      K.problems(dict(EXAMPLES[1], at=[0.1, 0.5, 5.0], shots=[SHOT, [5.834, 6.9]]))[0])
        self.assertIn("is not one of", K.problems({"kind": "paint"})[0])


class Room(unittest.TestCase):
    """A replacement's room as the worker evaluates it, each shot's detector stood in for by a latent file."""

    def test_the_room_holds_a_part_lost_for_a_frame_and_stops_at_the_cut(self):
        """The T-rex's tail tip: the tracker lost it in one latent frame and had it in the frames beside it, and the
        box of that frame alone left the tip to the take (a green strip joined it to the toy). The room takes the
        boxes beside it, inside the shot: the next shot, its object elsewhere after the cut, gets none of them."""
        cv = sampler.canvas(960, 544, 124)                     # 37 latent frames of 34 x 60 cells
        shots = [[0, 2.5], [2.5, 5.1]]                         # latent frames 0-17 and 18 on
        a, b = (torch.zeros(cv.latent_frames, *cv.latent_hw, dtype=torch.bool) for _ in shots)
        for f, (in_a, in_b) in enumerate(zip(*(viz.latents_in(*w, cv.frames, cv.latent_frames) for w in shots))):
            if in_a:
                a[f, 10:20, 20:30] = True                      # the body
                a[f, 14:16, 12:20] = f != 16                   # its tail, lost in frame 16
            if in_b:
                b[f, 2:8, 44:54] = True
        with tempfile.TemporaryDirectory() as tmp:
            files = {}
            for w, m in zip(shots, (a, b)):
                files[tuple(w)] = os.path.join(tmp, f"shot_{w[0]}.pt")
                torch.save(m, files[tuple(w)])

            def stand_in(spec):
                if isinstance(spec, list):
                    return [stand_in(s) for s in spec]
                if not isinstance(spec, dict):
                    return spec
                if "detector" in spec:
                    return {"latent_file": files[tuple(spec["detector"]["within"])],
                            **{k: v for k, v in spec.items() if k != "detector"}}
                return {k: stand_in(v) for k, v in spec.items() if k != "feather"}

            toy = K.expand(dict(TOY, time=[0, 5.1], shots=shots))[0]
            spec, painted = stand_in(toy["mask"]), stand_in(toy["state_ops"][0]["blur_mask"])
            lat = lambda s: Masks("cpu").lat_mask(s, None, None, cv) > 0
            room, paint = lat(spec), lat(painted)
            alone = lat({"union": [{**part["intersect"][0], "temporal": 0} for part in spec["union"]]})
            unclipped = lat({"union": [part["intersect"][0] for part in spec["union"]]})
        self.assertEqual((bool(room[16, 14, 13]), bool(alone[16, 14, 13])), (True, False))
        self.assertEqual((bool(room[17, 4, 48]), bool(room[18, 15, 25])), (False, False))
        self.assertEqual((bool(unclipped[17, 4, 48]), bool(unclipped[18, 15, 25])), (True, True))
        # the outline is painted over the frames beside it too: the lost tip is painted, inside the shot only
        self.assertEqual((bool(paint[16, 14, 13]), bool(paint[16, 4, 48]), bool(paint[18, 15, 25])), (True, False, False))
        self.assertFalse(bool(paint[16, 5, 25]))                               # the paint stays the object's cells


class Branch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE", "OUT"):
            patch = mock.patch.object(client, name, os.path.join(tmp.name, name.lower()))
            patch.start()
            self.addCleanup(patch.stop)

    def plan(self, edits):
        """branch's dry run of an edit list, each kind's object check stood in for (no take on disk)."""
        checked = []

        def check(source, made, dry_run):
            checked.append(made["entry"]["name"])
            return {"coverage": {"mean": 0.02}, "overlay": "o.png"}, []
        with mock.patch.object(tools, "_object_check", check):
            return call("branch", {"source": "my_take", "edits": edits}, dry_run=True), checked

    def test_the_sample_edits_by_kind_are_built_checked_and_recorded(self):
        res, checked = self.plan(EXAMPLES)
        self.assertNotIn("warnings", res)
        self.assertEqual(checked, ["mirror", "bystander", "toy"])
        self.assertEqual({n: (k["kind"], k["attempt"]) for n, k in res["submit"]["kinds"].items()},
                         {"mirror": ("mirror", 1), "bystander": ("remove", 1), "toy": ("replace", 1)})
        self.assertEqual(res["submit"]["kinds"]["toy"]["object"], K.expand(TOY)[1]["object"])
        self.assertEqual([e["start"] for e in res["submit"]["edits"]], [2, 1, 1])
        self.assertTrue(all("kind" not in e for e in res["submit"]["edits"]))
        self.assertEqual(res["kinds"]["toy"]["next"], {"attempt": 2, "change": {"lock": False},
                                                       "for": "the old object's look comes back"})
        self.assertEqual(res["kinds"]["toy"]["mask"], {"coverage": {"mean": 0.02}, "overlay": "o.png"})

    def test_a_new_look_is_refused_with_where_it_goes(self):
        with self.assertRaisesRegex(ToolError, r"edits\[2\].kind: 'effect' is not one of \['remove', 'mirror', "
                                    r"'move', 'count', 'duplicate', 'replace', 'replace_shape'\]"):
            self.plan(EXAMPLES[:2] + [FIRE])
        self.assertIn("give it to flowedit", K.problems(FIRE)[0])

    def test_an_edit_given_whole_runs_beside_edits_by_kind(self):
        whole = {"name": "sky", "start": 1, "mask": {"box": [0, 0, 1, 0.3], "feather": 1},
                 "region_bias": [{"phrase": "storm clouds", "inside": 3}]}
        res, checked = self.plan([TOY, whole])
        self.assertEqual((checked, res["submit"]["edits"][1]["region_bias"]), (["toy"], whole["region_bias"]))
        self.assertEqual(list(res["submit"]["kinds"]), ["toy"])

    def test_an_edit_given_whole_is_checked_as_the_kind_check_names(self):
        """A replacement's refill is a pass of latent operations: check names the kind it is checked as, the job
        records it (wait checks it from there too), the kinds' checks run on it, and a name no edit has is refused."""
        whole = {"name": "toy", "start": 1, "mask": {"box": [0.3, 0.2, 0.7, 0.9], "feather": 0},
                 "region_bias": [{"phrase": "toy dinosaur", "inside": 3}]}
        entry = {"kind": "replace", "query": "dinosaur", "time": [0.0, 1.0], "phrase": "toy dinosaur"}
        args = {"source": "my_take", "prompt": "a toy dinosaur stomps", "edits": [whole], "check": {"toy": entry}}
        self.assertEqual(call("branch", args, dry_run=True)["submit"]["kinds"], {"toy": {"entry": entry}})
        with self.assertRaisesRegex(ToolError, r"check names \['sky'\], which this list has no edit of: \['toy'\]"):
            call("branch", {**args, "check": {"sky": entry}}, dry_run=True)
        with self.assertRaisesRegex(ToolError, "check names edits of an edit list: give edits"):
            call("branch", {"source": "my_take", "mask": {"box": [0, 0, 1, 1]}, "check": {"toy": entry}},
                 dry_run=True)
        with mock.patch.object(tools, "_check_source_step"), \
                mock.patch.object(tools, "_submit", return_value={"job": "j1", "status": "done"}), \
                mock.patch.object(tools, "_kind_checks", return_value={"toy": {"met": True}}) as checks:
            res = call("branch", args)
        self.assertEqual((res["checks"], checks.call_args[0][2]), ({"toy": {"met": True}}, {"toy": {"entry": entry}}))

    def test_a_look_that_held_without_its_objects_motion_is_tried_next_at_a_later_entry(self):

        lost = {"met": False, "look_met": True, "motion": {"check": "motion", "met": False, "kept": 0.6}}
        self.assertEqual((K.motion_lost(lost), K.motion_lost({**lost, "look_met": False})), (True, False))
        self.assertEqual(K.later_entry(1, lost["motion"])["change"], {"entry": 2})
        self.assertIsNone(K.later_entry(K.LATEST_FOLLOWED, lost["motion"]))
        args = {"source": "my_take", "prompt": "a toy dinosaur stomps", "edits": [TOY]}
        with mock.patch.object(tools, "_object_check", lambda source, made, dry_run: ({"coverage": {}}, [])), \
                mock.patch.object(tools, "_resolve", lambda spec, source, dry_run, notes: spec), \
                mock.patch.object(tools, "_check_source_step"), \
                mock.patch.object(tools, "_submit", side_effect=lambda *a: {"job": "j1", "status": "done"}), \
                mock.patch.object(tools, "_kind_checks", return_value={"toy": lost}):
            first = call("branch", args)
            late = call("branch", {**args, "edits": [dict(TOY, knobs={"entry": 3})]})
            mute = mock.patch.object(tools, "_kind_checks", return_value={"toy": {**lost, "look_met": False}})
            with mute:
                faded = call("branch", args)
        self.assertEqual(first["kinds"]["toy"]["next"]["change"], {"entry": 2})
        self.assertIn("(its outline followed the take's in 60% of the frames): a later entry keeps more of it",
                      first["kinds"]["toy"]["next"]["for"])
        self.assertIsNone(late["kinds"]["toy"]["next"])
        self.assertEqual(faded["kinds"]["toy"]["next"]["change"], {"lock": False})    # a look not taken: its recipe

    def test_a_kind_attempt_and_the_refusals(self):
        res, _ = self.plan([dict(EXAMPLES[1], attempt=2)])
        self.assertEqual((res["kinds"]["bystander"]["settings"]["op"]["seed"], res["kinds"]["bystander"]["next"]),
                         (2, {"attempt": 3, "change": {"grow": 2},                 # the seed knob: other noise
                              "for": "a faint remnant at its old place"}))
        with self.assertRaisesRegex(ToolError, "edit bystander: kind remove needs at"):
            self.plan([{k: v for k, v in EXAMPLES[1].items() if k != "at"}])
        with self.assertRaisesRegex(ToolError, "a replay gives only its name"):
            self.plan([dict(TOY, replay=True)])

    def test_a_kinds_fields_on_an_edit_given_whole_are_refused(self):
        whole = {"name": "w", "start": 1, "mask": {"box": [0, 0, 1, 0.3], "feather": 1}, "phrase": "fire",
                 "query": "jet"}
        with self.assertRaisesRegex(ToolError, r"edit w: \['phrase', 'query'\] are read only with a kind"):
            self.plan([whole])

    def test_the_object_check_comes_after_the_cheap_checks(self):
        checked = []
        with mock.patch.object(tools, "_object_check", lambda source, made, dry_run: checked.append(made) or ({}, [])):
            with self.assertRaisesRegex(ToolError, "stop 1 must come after the start step 1"):
                call("branch", {"source": "my_take", "edits": [TOY], "stop": 1}, dry_run=True)
        self.assertEqual(checked, [])

    def test_a_dry_run_with_no_gpu_leaves_the_object_unchecked(self):
        made = {"entry": EXAMPLES[1], "object": K.expand(EXAMPLES[1])[1]["object"]}

        def build(source, mask):
            raise AssertionError("no mask is built without a GPU")
        with mock.patch.object(tools, "make_mask", build), mock.patch.object(tools, "_device", lambda: None), \
                mock.patch.object(client, "record", lambda job: {"canvas": [1344, 768, 481], "job": {}}):
            mask, warned = tools._object_check("my_take", made, True)
        self.assertEqual((list(mask), warned), (["unknown"], []))

    def test_a_kinds_object_mask_empty_after_a_gap_is_named(self):
        """The runner's tracked mask went empty from 5.39 s, and the held frames showed him again. A 481-frame take
        has 142 latent frames (VAE chunks of 17 frames: the first alone, then 4 each), so latents 38-41 decode frames
        128-131, 132-135, 136 and 137-140: 5.4, 5.56, 5.67 and 5.77 s."""
        cov = {"mean": 0.01, "min": 0.0, "max": 0.03, "x_range": [0.1, 0.2],
               "per_frame": [0.03 if f < 38 else 0.0 for f in range(142)]}
        made = {"entry": EXAMPLES[1], "object": K.expand(EXAMPLES[1])[1]["object"]}
        with mock.patch.object(tools, "make_mask", lambda source, mask: {"coverage": cov, "overlay": "o.png"}), \
                mock.patch.object(client, "record", lambda job: {"canvas": [1344, 768, 481], "job": {}}):
            mask, warned = tools._object_check("my_take", made, False)
            self.assertEqual(mask["coverage"]["x_range"], [0.1, 0.2])
            self.assertNotIn("per_frame", mask["coverage"])
            self.assertEqual(len(warned), 1)
            self.assertIn("empty at [5.4, 5.56, 5.67, 5.77]", warned[0])
            _, warned = tools._object_check("my_take", {**made, "entry": dict(EXAMPLES[1], at=[0.6, 0.55, 5.0])}, False)
            self.assertIn("not at the points [[0.6, 0.55, 5.0]]", warned[-1])
            cov.update(max=0.0, per_frame=[0.0] * 142)
            _, warned = tools._object_check("my_take", made, False)
            self.assertIn("no box of 'hooded person' holds the points", warned[0])

    def test_a_frame_holding_one_cell_is_not_empty(self):
        """A small or distant object holds a cell or two of a 48x84 latent frame."""
        tok = torch.zeros(4, 48, 84, dtype=torch.bool)
        tok[1, 10, 10] = tok[2, 10:12, 10] = True
        self.assertEqual([p > 0 for p in tools._coverage(tok)["per_frame"]], [False, True, True, False])

    def test_a_mask_hollowed_at_its_point_is_named(self):
        """The bystander's mask kept slivers at his edges only (the couple's protect query boxed him too): the cells
        at his point were not in it."""
        cov = {"mean": 0.01, "min": 0.0, "max": 0.03, "x_range": [0.1, 0.25], "per_frame": [0.01] * 142}
        made = {"entry": EXAMPLES[1], "object": K.expand(EXAMPLES[1])[1]["object"]}
        for cols, warns in ((slice(18, 20), True), (slice(8, 14), False)):
            with self.subTest(cols=cols), tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "m_lat.pt")
                m = torch.zeros(142, 48, 84, dtype=torch.bool)
                m[:, 20:30, cols] = True
                torch.save(m, path)
                built = {"coverage": cov, "overlay": "o.png", "file_spec": {"latent_file": path}}
                with mock.patch.object(tools, "make_mask", lambda source, mask: built), \
                        mock.patch.object(client, "record", lambda job: {"canvas": [1344, 768, 481], "job": {}}):
                    _, warned = tools._object_check("my_take", made, False)
                self.assertEqual(any("does not hold its points [[0.14, 0.55, 5.0]]" in w for w in warned), warns)


if __name__ == "__main__":
    unittest.main()
