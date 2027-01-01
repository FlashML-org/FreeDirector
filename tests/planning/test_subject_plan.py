# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The single-subject plan shared by edit_subject (freedirector edit and the file agent) and the Python actions in words on an
imported clip. The same short request runs through both surfaces with synthetic tool results."""
import dataclasses
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from freedirector import agent, edit
from freedirector.edit.execution import calls
from freedirector.edit.planning import grounded, imported
from freedirector.edit.operations import primitives, see
from freedirector.edit.execution import session
from freedirector.harness import client
from freedirector.harness.targeting import subject
from freedirector.video_agent import Video
from tests.planning.test_edit import PROMPT, TAKE
from tests.media.test_film_audio import silent_video
from tests.planning.test_subject_edits import in_words

CLIP = dataclasses.replace(TAKE, outside=True)
COLOUR = [.2, .7, .5]
SHARED = ("phrase", "new_query", "start", "select", "verify", "rgb")
REPAIRED = ("query", "phrase", "start", "room", "change", "rgb", "expect")
CALL = calls.call
PLAN = subject.draft
LOOK = {"p": {}, "score": .9, "met": True}


def planned_action(action, recolour=None):
    """The plan's action for a Python action on an imported clip: replace lets the words decide."""
    if recolour is not None:
        return "recolor" if recolour else action
    return None if action == "replace" else action


class Plan(unittest.TestCase):
    def test_routes_entry_steps_and_colours(self):
        blue, teal = [0., 0., 1.], [0., 128 / 255, 128 / 255]
        for (query, target, action), (change, start, phrase, colour) in {
            ("yellow raincoat", "blue", None): ("recolor", 5, "blue raincoat", blue),
            ("yellow raincoat", "bright green", None): ("recolor", 5, "bright green raincoat", "bright green"),
            ("yellow raincoat", "teal", "restyle"): ("recolor", 5, "teal raincoat", teal),
            ("yellow raincoat", "red stripes", "restyle"): ("restyle", 4, "raincoat with red stripes", None),
            ("bag", "a bag with pockets", None): ("replace", 3, "a bag with pockets", None),
            ("bag", "a blue suitcase", None): ("replace", 3, "a blue suitcase", blue),
            ("bag", "red and blue suitcase", None): ("replace", 3, "red and blue suitcase", None),
            ("bag", "suitcase with blue trim", None): ("replace", 3, "suitcase with blue trim", None),
            ("bag", "blue", "replace"): ("replace", 3, "blue", blue),
            ("bag", "spotted bag", "recolor"): ("recolor", 5, "spotted bag", None),

            ("green tracksuit jacket", "burgundy", "recolor"): ("recolor", 5, "burgundy tracksuit jacket", "burgundy"),
        }.items():
            with self.subTest(query=query, target=target, action=action):
                draft = subject.draft(query, target, action)
                self.assertEqual((draft.change, draft.options["start"], draft.phrase, draft.colour),
                                 (change, start, phrase, colour))
                self.assertFalse(draft.options["verify"])
                self.assertEqual(draft.options.get("finish"), {"recolor": "tint", "replace": "replace"}.get(change))
        self.assertTrue(subject.draft("coat", "blue", verify=True).options["verify"])
        # A replacement paints the dominant surface and places the complete old instance (finish=replace).
        self.assertEqual({k: subject.draft("striped bag", "basket").options[k] for k in ("select", "finish")},
                         {"select": "dominant", "finish": "replace"})
        self.assertEqual(subject.draft("bag", "spots", "restyle").options["select"], "dominant")
        # A named old hue is a colour word's: where it selects little of the surface the draft paints its dominant

        self.assertEqual({k: subject.draft("green tracksuit jacket", "burgundy", "recolor").options.get(k)
                          for k in ("source_rgb", "source_near", "select")},
                         {"source_rgb": [0, 128 / 255, 0], "source_near": True, "select": "dominant"})
        self.assertNotIn("finish", subject.draft("bag", "spots", "restyle").options)
        # Without a named old colour a recolour paints the whole tracked surface.
        self.assertEqual([subject.draft(q, "blue").options["select"] for q in ("grey stone", "silver van", "coat")],
                         ["neutral", "bright", "all"])
        with self.assertRaises(ValueError):
            subject.draft("coat", "blue", "remove")

    def test_removal_settings(self):
        self.assertEqual(subject.removal(), {"camera": "auto"})
        self.assertEqual(subject.removal(("hand",), "keys", "shadow"),
                         {"camera": "keys", "protect": ["hand"], "cast": "shadow"})


class Surfaces(unittest.TestCase):
    """Synthetic sessions for both surfaces, which share one implementation (freedirector/edit/planning/imported.py): edit_subject
    makes its calls through the agent session, the Python action through calls.py. Each records them."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("JOBS", "QUEUE", "OUT"):
            self.enterContext(mock.patch.object(client, name, str(self.root / name.lower())))
        self.enterContext(mock.patch.object(client, "prompt_of", lambda job: PROMPT))
        self.enterContext(mock.patch.dict(calls.GROUNDED, clear=True))
        for module in (grounded, imported, primitives, see, edit):
            self.enterContext(mock.patch.object(module, "call", self.python_call))
        self.enterContext(mock.patch("freedirector.edit.planning.words.call", self.python_call))
        self.planned = self.enterContext(mock.patch.object(subject, "draft", wraps=subject.draft))
        self.sent, self.results, self.steps = [], [], []
        layer = str(self.root / "layer.mp4")
        self.outputs = dict(import_video=dict(job="input", status="done"), colour=dict(rgb=COLOUR),
                            restyle_by_draft=dict(take=layer, take_job="refined", check=dict(not_checked="verify")),
                            remove_by_layers=dict(take=layer, masks=str(self.root / "hole.npz")), check_edit=LOOK,
                            finish_edit=dict(video=layer), export_video=dict(finish_args=dict(final_run="delivered")),
                            **dict(in_words(self.root, layer), fuller_words=lambda args: dict(phrase=args["words"] + " with a hood")))
        video = self.root / "clip.mp4"
        silent_video(video, 24, 22)
        options = SimpleNamespace(video=str(video), dry_run_only=False, reference=[], finish_edit=True)
        self.session = SimpleNamespace(dir=str(self.root), a=options, run_tool=self.agent_call)
        self.video = Video(self.session, agent.fn, agent.harness_tools())

    def agent_call(self, name, args):
        self.steps.append((name, args))
        out = self.outputs[name]
        return dict(out(args) if callable(out) else out)

    def python_call(self, name, args=None, dry_run=False):
        if session.current().runner is not None:          # edit_subject's action: through the agent session
            return CALL(name, args, dry_run)
        self.sent.append((name, args))
        return self.results.pop(0)

    def agent_chain(self, **request):
        """edit_subject's chain and its arguments as an agent calls it, and its dry run's way for the same request."""
        self.steps.clear()
        calls.GROUNDED.clear()
        planned = self.video.call("edit_subject", dict(request, dry_run=True))
        self.steps.clear()
        result = self.video.call("edit_subject", request)
        self.assertEqual((result["finish_args"], planned["way"]), ({"final_run": result["take"]}, result["how"]["route"]))
        return next((name, args) for name, args in self.steps if name.startswith(("restyle_by", "remove_by")))

    def python_chain(self, action, query, target, **options):
        """The Python action on an imported clip, its words grounded and its prompt reworded with the plan's
        phrase, nothing of the subject protected by default."""
        self.sent.clear()
        made = {"shot": TAKE.shot(1).span, "found": True, "t": .3, "chosen_by": "yes", "others": [], "tried": [],
                "members": [{"point": [.5, .45, .3], "box": [0, 0, 1, 1], "p_yes": 1., "image": "g.png",
                             "followed": None, "confirm": []}], "ambiguous": False, "verified": True}
        draft = PLAN(query, target, planned_action(action, options.get("recolour")))
        route = options.get("route") or (subject.way(draft.change)[0] if draft.route != "draft" else draft.route)
        repair, fresh = (route or draft.route) != "draft", (route or draft.route) in ("cells", "box")
        named = [{"phrase": draft.phrase + " with a hood"}] * (repair and (draft.change == "replace" or fresh) and not draft.plain)
        phrase = (named or [{"phrase": draft.phrase}])[0]["phrase"]
        reworded = {"prompt": PROMPT.replace("yellow raincoat", phrase), "pairs": [["yellow raincoat", phrase]], "refused": []}
        chained = {"take_job": "p2", "look": LOOK} if repair else {"take": "result.mp4", "check": {"not_checked": "verify=false"}}
        needs_colour = not fresh and not (draft.change == "recolor" and isinstance(draft.colour, list))
        self.results[:] = [{"words": query, "query": query, "group": False, "shots": [made], "warnings": []}, {"words": []}, *named, reworded, {"samples": []}, *[{"rgb": COLOUR}] * needs_colour, {**chained, "calls": []}, LOOK]
        with session.opened():
            made = getattr(CLIP, action)(query, target, **options)
        self.assertEqual((made.met, made.checks["look"]), (True, LOOK))
        return next(call for call in self.sent if call[0].startswith("restyle_by"))

    def test_both_surfaces_take_the_same_chain_with_the_same_settings(self):
        for target, agent_action, python_action, chain in (
                ("blue", None, "replace", "restyle_by_draft"), ("blue", None, "restyle", "restyle_by_draft"),
                ("bright green", None, "replace", "restyle_by_draft"),
                ("red stripes", "restyle", "restyle", "restyle_by_repair"),
                ("a raincoat with pockets", None, "replace", "restyle_by_repair"),
                ("a blue jacket", None, "replace", "restyle_by_repair")):
            with self.subTest(target=target, python=python_action):
                agent_chain, drafted = self.agent_chain(query="yellow raincoat", target=target,
                                                        **({"action": agent_action} if agent_action else {}))
                python_chain, styled = self.python_chain(python_action, "yellow raincoat", target)
                self.assertEqual((agent_chain, python_chain), (chain, chain))
                keys = SHARED if chain == "restyle_by_draft" else REPAIRED
                self.assertEqual({k: drafted.get(k) for k in keys}, {k: styled.get(k) for k in keys})
                expected_rgb = None if drafted.get("start") == 0 else ([0.0, 0.0, 1.0] if target == "blue" else COLOUR)
                self.assertEqual(drafted.get("rgb"), expected_rgb)      # from noise, nothing is painted
                for key in ("finish", "source_rgb", "seeds"):
                    self.assertEqual(drafted.get(key), styled.get(key))
                self.assertFalse(drafted.get("verify"))

    def test_intentional_differences_stay_with_each_surface(self):
        # edit_subject keeps interior parts (`keep` -> draft `leave`) distinct from separate occluders (`foreground` -> draft `protect`)
        _, drafted = self.agent_chain(query="yellow raincoat", target="blue", keep=["zipper"], foreground=["hand"])
        self.assertEqual((drafted["protect"], drafted["leave"]), (["hand"], ["zipper"]))
        # an explicit edit_subject replacement and Python's recolour=False make a new object of a colour's words too
        for chain, forced in (self.agent_chain(query="yellow raincoat", target="blue", action="replace"),
                              self.python_chain("replace", "yellow raincoat", "blue", recolour=False)):
            self.assertEqual((chain, forced["start"], forced["phrase"], forced.get("rgb")), ("restyle_by_repair", 0, "blue", None))
        # Python grounds the subject at the take's points and holds only what the grounding or the caller names
        _, styled = self.python_chain("restyle", "yellow raincoat", "blue")
        self.assertEqual((styled["at"], styled["shots"], "leave" in styled), ([[.5, .45, .3]], [TAKE.shot(1).span],
                                                                             False))
        self.assertEqual(self.python_chain("restyle", "yellow raincoat", "blue", verify=True)[1]["verify"], True)

    def test_both_surfaces_remove_by_the_clips_own_layers_and_on_its_latent_on_request(self):
        """By default both surfaces take the object out by the clip's own layers (edit_subject's
        dry run names the same chain); route "repair" redraws its place on the clip's latent on either."""
        chain, removed = self.agent_chain(query="bag", action="remove", foreground=["hand"])
        self.assertEqual((chain, {k: removed[k] for k in ("camera", "protect", "at", "place")}, {"draw"} & set(removed)),
                         ("remove_by_layers", {"camera": "auto", "protect": ["hand"], "at": [[.5, .45, .3]],
                                               "place": "the plain empty wooden table"}, set()))
        made = {"shot": TAKE.shot(1).span, "found": True, "t": .3, "chosen_by": "yes", "tried": [],
                "others": [{"point": [.8, .5, .3], "box": [.7, .2, .9, .9], "p_yes": .9}],
                "members": [{"point": [.5, .45, .3], "box": [0, 0, 1, 1], "p_yes": 1., "image": "g.png",
                             "followed": None, "confirm": []}], "ambiguous": False, "verified": True}
        ground = {"words": "bag", "query": "bag", "group": False, "shots": [made], "warnings": []}
        no = {"answers": [{"p_yes": .1}]}                                                 # no shadow or reflection
        place = {"behind": [], "things": [], "place": "the plain empty bench", "answers": {}}
        self.results[:] = [ground, no, no, no, place, {"take": "clean.mp4", "masks": "m.npz", "unresolved": None, "calls": []}]
        with session.opened() as s:
            CLIP.remove(words="the bag", prompt=PROMPT, protect=["hand"])
        name, args = self.sent[-1]
        self.assertEqual((name, args["camera"], args["protect"], args["keep"], args["place"], "pick" in args,
                          s.renders), ("remove_by_layers", "auto", ["hand"], [[.8, .5, .3]], place["place"], False, []))
        self.steps.clear()
        calls.GROUNDED.clear()
        self.video.call("edit_subject", dict(query="bag", action="remove", route="repair", foreground=["hand"]))
        repaired = dict(self.steps)["remove_by_repair"]
        self.assertEqual({k: repaired[k] for k in ("protect", "at", "pull")},
                         {"protect": ["hand"], "at": [[.5, .45, .3]], "pull": ["a wooden table"]})
        self.results[:] = [ground, {"behind": ["a bench"], "things": [], "answers": []}, no, no,
                           {"source": "take1", "take": "/runs/rm.mp4", "take_job": "rm", "region": {}, "held": [],
                            "kept": 1., "check": {"met": True, "gone": True}, "calls": [{"tool": "repair", "job": "rm"}]}]
        with session.opened() as s:
            CLIP.remove(words="the bag", prompt=PROMPT, protect=["hand"], route="repair")
        name, args = self.sent[-1]
        self.assertEqual((name, args["protect"], args["at"], args["pull"], s.renders),
                         ("remove_by_repair", ["hand"], [[.5, .45, .3]], ["a bench"], ["rm"]))


if __name__ == "__main__":
    unittest.main()
