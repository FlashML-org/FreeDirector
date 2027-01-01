# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Exercise every high-level path with real input binding and synthetic tool outputs."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from freedirector import agent, layers
from freedirector.codecs import viz
from freedirector.edit.execution import calls
from freedirector.harness import ToolError, client
from freedirector.harness.verification import observations
from freedirector.harness import registry
from freedirector.video_agent import Video, direct
from freedirector.video_agent.workflow import subject
from tests.media.test_film_audio import silent_video

CAPTION = "A mug stands on a wooden table."
FOUND = dict(shot=[0., 22 / 24], found=True, t=.3, chosen_by="yes", others=[], tried=[], ambiguous=False,
             verified=True, members=[dict(point=[.5, .45, .3], box=[.3, .2, .7, .8], p_yes=1., image="g.png",
                                          followed=None, confirm=[])])


def reworded(args):
    """Qwen3-VL's rewording of the caption for one change: the new words in, the old ones out."""
    old, _, new = args["change"].partition(" becomes ")
    if not new:
        return dict(prompt="A wooden table.", pairs=[[CAPTION, "A wooden table."]], refused=[])
    new = (args.get("anew") or {}).get("new", new)
    return dict(prompt=f"{new} stands on a wooden table.", pairs=[[old, new]], refused=[])


def obs_for(source, video_path, frames=22, canvas=(64, 32)):
    """Build valid complete observations provenance bound to the exact source and candidate video."""
    src_video = client.video(source)
    return {
        "complete": True, "canvas": [canvas[0], canvas[1]],
        "visible_box": [0, 0, canvas[0], canvas[1]], "visible_interval": [0, frames],
        "expected": frames, "frames": frames,
        "provenance": observations.build_provenance(source, src_video, video_path),
    }


def in_words(root, layer, job="input"):
    """The import record and synthetic answers for an edit in words on the imported shot (freedirector/edit/planning/imported.py):
    the caption, the grounding, the rewording and each chain."""
    folder = Path(client.job_dir(job))
    folder.mkdir(parents=True, exist_ok=True)
    src_mp4 = folder / "video.mp4"
    if not src_mp4.is_file():
        clip = Path(root) / "clip.mp4"
        if clip.is_file():
            shutil.copy2(clip, src_mp4)
        else:
            viz.write_video(str(src_mp4), np.full((22, 32, 64, 3), 80, np.uint8))
    (folder / "record.json").write_text(json.dumps(dict(job=dict(id=job, kind="import", prompt=CAPTION, path=str(root / "clip.mp4"),
                                                                 span_s=22 / 24), canvas=[64, 32, 22])))
    return dict(
        ask=dict(answers=[dict(answer=CAPTION, p_yes=.1)]), find_shots=dict(shots=[dict(shot=1, start=0., end=22 / 24)]),
        ground=lambda args: dict(words=args["words"], query=args.get("query") or args["words"], group=False,
                                 warnings=[], shots=[FOUND]),
        scene=dict(words=[]), reword_edit=reworded, detect=dict(samples=[]),
        fuller_words=lambda args: dict(words=args["words"], phrase=f"{args['words']} with a lid"),
        hole_phrases=dict(behind=["a wooden table"], things=[], place="the plain empty wooden table", answers={}),
        restyle_by_repair=dict(source=job, region=dict(latent_file=str(root / "r.pt")), passes=["changed"],
                               take_job="changed", look=dict(p={}, score=.9, met=True),
                               calls=[dict(tool="repair", job="changed")]),
        remove_by_repair=dict(source=job, take=layer, take_job="cleaned", region={}, held=[], kept=1.,
                              check=dict(met=True, gone=True),
                              look=dict(p={}, score=.9, met=True, observations=obs_for(job, layer)),
                              calls=[dict(tool="repair", job="cleaned")]))


class SubjectEdits(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        video = self.root / "clip.mp4"
        silent_video(video, 24, 22)
        self.steps = []
        self.layer = str(self.root / "layer.mp4")
        viz.write_video(self.layer, np.full((22, 32, 64, 3), 90, np.uint8))
        self.enterContext(patch.object(client, "OUT", str(self.root)))
        self.enterContext(patch.object(client, "JOBS", str(self.root / "jobs")))
        self.enterContext(patch.dict(calls.GROUNDED, clear=True))
        self.mask = self.root / "masks" / "outline.npz"
        self.mask.parent.mkdir()
        self.mask.write_bytes(b"tracked")
        words_out = in_words(self.root, self.layer)
        self.outputs = dict(
            import_video=dict(job="input", status="done"),
            make_mask=dict(file_spec=dict(latent_file=str(self.root / "grid.pt")), track_window=[0, 22],
                           coverage=dict(grid=[6, 4, 8], max=.2), tracked_pixels=str(self.mask)),
            branch=dict(status="done", job="changed"), repair=dict(status="done", job="changed"),
            colour=dict(rgb=[.2, .7, .5]),
            check_edit=lambda args: dict(p={}, score=.9, met=True,
                                         observations=obs_for(args["source"], args["edited"])),
            restyle_by_draft=dict(take=self.layer, take_job="refined", check=dict(met=False)),
            remove_by_layers=dict(take=self.layer, masks=str(self.mask),
                                  look=dict(p={}, score=.9, met=True, observations=obs_for("input", self.layer))),
            composite=dict(video=self.layer), finish_edit=dict(video=self.layer), frames=dict(times=[]),
            export_video=dict(finish_args=dict(final_run="delivered")), wait=dict(status="done", job="changed"),
            **words_out)
        opts = SimpleNamespace(video=str(video), dry_run_only=False, reference=[], finish_edit=True)
        self.session = SimpleNamespace(dir=str(self.root), a=opts, run_tool=self.run_tool, images=[])
        self.tools = agent.harness_tools()
        self.video = Video(self.session, agent.fn, self.tools)

    def run_tool(self, name, args):
        self.steps.append((name, args))
        out = self.outputs[name]
        return dict(out(args) if callable(out) else out)

    def test_local_look_cannot_replace_user_settings_or_change_a_color_into_another_edit(self):
        self.outputs["ask"] = dict(answers=[dict(answer='{"action":"remove","target":"other","seeds":[7],'
                                                       '"keep":["zip"],"foreground":["hand", "hand"]}')])
        request = dict(query="gray coat", target="red", keep=["badge"])
        self.assertEqual(direct.assist(self.video, request), dict(foreground=["hand"]))
        (name, args), = self.steps
        self.assertEqual(name, "ask")
        self.assertTrue(args["together"])
        self.assertEqual(len(args["times"]), 3)
        self.assertEqual(request["keep"], ["badge"])

    def test_local_look_can_choose_a_surface_or_a_replacement_without_copying_old_parts(self):
        request = dict(query="towel", target="vertical stripes")
        self.outputs["ask"] = dict(answers=[dict(answer='{"action":"restyle","keep":["design"]}')])
        self.assertEqual(direct.assist(self.video, request), dict(action="restyle"))
        self.outputs["ask"] = dict(answers=[dict(answer='{"action":"remove"}')])
        with self.assertRaisesRegex(ValueError, "usable edit"):
            direct.assist(self.video, request)
        self.assertEqual(direct.assist(self.video, dict(request, action="replace")), {})

    def invoke(self, *, direct=False, **args):
        """The operator as a person calls it (direct: settings flat, the full result), or as an agent does (settings in how)."""
        spec = subject.control(agent.fn, direct=direct)["function"]
        self.assertFalse(registry.misfit("edit_subject", args, spec["parameters"]))
        self.video.direct = direct
        self.addCleanup(setattr, self.video, "direct", False)
        return self.video.call("edit_subject", args)

    def test_all_routes_import_once_and_deliver_only_the_unpadded_interval(self):
        # An edit in words: Qwen3-VL's caption, the import, then freedirector/edit/planning/imported.py's grounding at points,
        # rewording and chain, every call made through this session.
        words = "ask import_video find_shots ground "
        cases = {
            "remove": ({}, words + "scene reword_edit ask ask ask hole_phrases remove_by_layers"),
            "move": (dict(shift=[-.12, .04]), "import_video remove_by_layers composite"),
            "resize": (dict(scale=.85), "import_video remove_by_layers composite"),
            "duplicate": (dict(shift=[.25, 0]), "import_video composite"),
            "mirror": ({}, "import_video remove_by_layers composite"),
            "count": (dict(target="three mugs"), "import_video branch finish_edit"),
            "recolor": (dict(target="teal"), words + "scene reword_edit detect restyle_by_draft check_edit"),
            "restyle": (dict(target="new detail"), words + "scene reword_edit detect colour restyle_by_repair finish_edit check_edit"),
            "replace": (dict(target="new detail"), words + "scene fuller_words reword_edit detect restyle_by_repair finish_edit check_edit"),
        }
        for key in ("expression", "repair", "effect", "pose", "add"):
            chain = "import_video make_mask repair" + (" composite" if key in ("expression", "repair") else " finish_edit")
            cases[key] = dict(target="new detail"), chain
        self.assertEqual(set(cases), set(subject.ACTIONS))
        for action, (values, chain) in cases.items():
            with self.subTest(action=action):
                self.steps.clear()
                calls.GROUNDED.clear()
                (self.root / "takes" / "caption.txt").unlink(missing_ok=True)
                for p in (self.root / "spans").glob("*.json"):
                    p.unlink()
                result = self.invoke(direct=True, query="mug", action=action, **values)
                self.assertEqual(result["finish_args"], {"final_run": "delivered"})
                self.assertEqual([name for name, _ in self.steps], [*chain.split(), "export_video"])
                args = self.steps[-1][1]
                self.assertEqual((args["start"], args["frames"]), (0, 22))
                self.assertEqual(args["layer_video"], self.layer)
                self.assertEqual(args["edited"], "input")       # whose clock and sound it is, a repair finished on it too
                if action in subject.APPEARANCE or action == "remove":
                    self.assertEqual(self.steps[0][1]["question"], subject.CAPTION)
                    self.assertIn(CAPTION, dict(self.steps)["import_video"]["prompt"])
                    chained = dict(self.steps)[result["chain"]]
                    self.assertEqual((chained["at"], chained["shots"]), ([[.5, .45, .3]], [[0., 22 / 24]]))
                if action == "recolor":
                    self.assertEqual(result["chain"], "restyle_by_draft")
                    self.assertEqual(chained["start"], 5)
                    self.assertFalse(chained["verify"])
                    self.assertEqual(chained["seeds"], [0])
                    self.assertEqual(chained["rgb"], [0.0, 128 / 255, 128 / 255])  # exact CSS teal reused directly
                    self.assertIn(chained["phrase"], chained["prompt"])
                    self.assertEqual(result["take_job"], "refined")
                    self.assertFalse(result["check"]["met"])
                if action in ("replace", "restyle"):     # an object from noise in its place, a surface painted and drawn over
                    self.assertEqual((result["chain"], result["way"], chained["change"], chained.get("start"), chained.get("rgb"),
                                      "inside" in chained),
                                     ("restyle_by_repair", *{"replace": ("cells", action, 0, None),
                                                             "restyle": ("over", action, None, [.2, .7, .5])}[action], False))
                    self.assertTrue(result["look"]["met"])
                    self.assertIn(chained["phrase"], chained["prompt"])
                    self.assertEqual((result["take_job"], dict(self.steps)["finish_edit"]["edited"]),
                                     ("changed", "changed"))
                if action == "remove":         # the clip's own layers
                    self.assertEqual((result["chain"], chained["camera"], chained["seeds"], "draw" in chained),
                                     ("remove_by_layers", "auto", [0, 1], False))
                    self.assertIn("0 NFE: every pixel of its place is the clip's own", " ".join(result["warnings"]))
                if action == "repair":
                    self.assertEqual(self.steps[-2][1]["tracks"]["take"], str(self.mask))
                if action == "duplicate":
                    self.assertEqual(self.steps[-2][1]["place"], dict(first=0, end=22, path=[[0, .25, 0]]))
                if action == "mirror":
                    self.assertEqual(self.steps[-2][1]["place"], dict(mirror=True, first=0, end=22))
                    self.assertIn("Uninterrupted background", self.steps[1][1]["prompt"])
        # Route "repair" redraws the removal's place on the import's latent, the scenery's phrases pulled in.
        self.steps.clear()
        calls.GROUNDED.clear()
        self.invoke(query="mug", action="remove", dry_run=True)
        (self.root / "takes" / "caption.txt").write_text(CAPTION)
        self.steps.clear()
        result = self.invoke(direct=True, query="mug", action="remove", route="repair")
        self.assertEqual([name for name, _ in self.steps],            # the shot's caption & span are reused in the session
                         (words.removeprefix("ask import_video ") + "scene reword_edit hole_phrases ask ask remove_by_repair export_video").split())
        chained = dict(self.steps)["remove_by_repair"]
        self.assertEqual((result["chain"], chained["start"], chained["pull"], chained["at"], result["finish_args"]),
                         ("remove_by_repair", 1, ["a wooden table"], [[.5, .45, .3]], {"final_run": "delivered"}))
        self.assertEqual((self.steps[-1][1]["start"], self.steps[-1][1]["frames"]), (0, 22))

    def looks(self, **ways):
        """A repair that draws each way (cells, box, over) with its own job and look."""
        base = self.base = getattr(self, "base", None) or dict(self.outputs["restyle_by_repair"])

        def drawn(args):
            way = "box" if args.get("room") else "cells" if args.get("start") == 0 else "over"
            res = dict(base, take_job=way, passes=[way], calls=[dict(tool="repair", job=way)])
            if args.get("verify") is not False:
                res["look"] = ways[way]
            else:
                res.pop("look", None)
            return res

        def checked(args):
            finished = [a.get("edited") for n, a in self.steps if n == "finish_edit"]
            way = finished[-1] if finished and finished[-1] in ways else next(iter(ways))
            lk = dict(ways[way] or {})
            lk["observations"] = obs_for(args["source"], args["edited"])
            return lk

        self.outputs["restyle_by_repair"] = drawn
        self.outputs["check_edit"] = checked

    def made(self, name="restyle_by_repair"):
        return [a for n, a in self.steps if n == name]

    def test_a_calls_own_takes_follow_what_the_look_says_and_the_best_is_kept(self):
        look = lambda score, **p: dict(p=dict(dict(is_there=.9, old_left=.1, added=.1), **p), score=score, met=score > 0)
        request = dict(query="spray bottle", target="red soda can")

        def ways(direct=True, **more):
            self.steps.clear()
            calls.GROUNDED.clear()
            result = self.invoke(direct=direct, **request, **more)
            return result, ["box" if a.get("room") else "over" if a.get("rgb") else "cells" for a in self.made()]

        # no can in the bottle's own cells: drawn in the box round it, in the same words, nothing painted
        self.looks(cells=look(-.9, is_there=.1), box=look(.7), over=look(-1.))
        result, made = ways()
        first, second = self.made()
        self.assertEqual((made, second.get("rgb"), second["phrase"], second["expect"], second["prompt"]),
                         (["cells", "box"], None, first["phrase"], first["expect"], first["prompt"]))
        self.assertEqual((result["take_job"], result["look"]["score"], dict(self.steps)["finish_edit"]["edited"]), ("box", .7, "box"))
        self.assertEqual([t["route"] for t in result["tries"]], ["cells", "box"])
        # not in the box either: painted over the old one, three takes in all, and the one with the fewest faults is kept
        self.looks(cells=look(-.4, is_there=.1), box=look(-.9, is_there=.1, old_left=.8), over=look(-1.3, is_there=.1, old_left=.8))
        result, made = ways()
        self.assertEqual((made, result["take_job"]), (["cells", "box", "over"], "cells"))
        # the caller's own check does not stop the recovery, a way the caller names is kept to and drawn once more from other noise
        self.assertEqual(ways(verify=True)[1], ["cells", "box", "over"])
        self.assertEqual(ways(tries=1)[1], ["cells"])
        self.assertEqual(ways(route="box")[1], ["box"])
        self.assertEqual((ways(route="cells", tries=3)[1], [a.get("seed") for a in self.made()]), (["cells", "cells"], [None, 2]))
        self.assertEqual(ways(shape="new")[1], ["box"])
        # an agent looks at each take itself: one a call
        result, made = ways(direct=False)
        self.assertEqual((made, result["take"], result["look"]["as asked"]), (["cells"], f"take{len(self.video.takes.names())}", "no (0.10)"))

    def test_a_material_that_does_not_take_is_drawn_from_noise_and_the_better_take_is_kept(self):
        look = lambda score: dict(p=dict(is_there=.1, old_left=.9), score=score, met=score > -.5)
        for second, kept in ((-.2, "cells"), (-1.25, "over")):
            self.steps.clear()
            calls.GROUNDED.clear()
            self.looks(over=look(-1.2), cells=look(second), box=look(-1.3))
            result = self.invoke(direct=True, query="mug", target="plush mug", action="restyle")
            takes = self.made()
            self.assertEqual([(a["change"], a.get("start"), a.get("rgb")) for a in takes[:2]],
                             [("restyle", None, [.2, .7, .5]), ("restyle", 0, None)])
            self.assertEqual((result["take_job"], dict(self.steps)["finish_edit"]["edited"]), (kept, kept))

    def test_an_agent_gets_a_take_its_sheet_and_the_fixes_and_goes_on_from_it(self):
        spec = subject.control(agent.fn)["function"]["parameters"]["properties"]
        self.assertFalse({"verify", "seeds", "route", "tries", "camera", "cast"} & spec.keys())          # in how, by name
        self.looks(cells=dict(p=dict(is_there=.9, old_left=.1, added=.7), score=0., met=False, changed_beside=.2,
                              seen_at=[[2, [0, 0, 40, 30]], [18, [8, 0, 48, 30]]]),
                   box=dict(p=dict(is_there=.9, old_left=.1, added=.1), score=.8, met=True), over=None)
        first = self.invoke(query="spray bottle", target="red soda can")
        self.assertEqual((first["take"], first["how"], first["finish_args"]), ("take1", {"route": "cells"}, {"final_run": "take1"}))
        self.assertEqual((first["look"]["something new beside it"], first["look"]["finds"], first["look"]["changed_just_beside_it"]),
                         ("yes (0.70)", "a fault", "20% of the pixels"))
        self.assertEqual(self.session.images, [first["sheet"]])
        self.assertTrue(Path(first["sheet"]).is_file())
        told = first["fixes"][0]
        self.assertEqual((told["how"], told["look_says_so"]), ({"route": "box"}, True))
        # the same request with that line's settings is a second take; the caption is not asked for again
        self.steps.clear()
        second = self.invoke(query="spray bottle", target="red soda can", how=told["how"])
        self.assertEqual((second["take"], second["how"], self.made()[0]["room"]), ("take2", {"route": "box"}, True))
        self.assertNotIn("ask", [n for n, _ in self.steps[:1]])
        self.assertEqual(second["look"]["finds"], "local check passed (shape/time unverified)")
        self.assertEqual(second["look"]["scope"], {"target": "sampled_passed", "surroundings": "sampled_passed",
                                                   "structure": "unverified", "time": "pixel_scan_only"})
        # a further edit goes on the accepted take: its finished frames on the source's noise, so its clock and sound are the source's
        self.steps.clear()
        third = self.invoke(query="table", target="blue", on="take2")
        opened = dict(self.steps)["import_video"]
        self.assertEqual((third["take"], third["on"], opened["path"], opened["noise_from"]), ("take3", "take2", self.layer, "input"))
        self.assertEqual(opened["prompt"], self.video.takes.read("take2")["prompt"])
        with self.assertRaisesRegex(ToolError, "take1, take2, take3"):
            self.invoke(query="table", target="blue", on="take9")
        # and any other tool takes a take by its name: its video to look at, a job to edit, imported once
        self.steps.clear()
        self.video.call("tool_call", dict(name="frames", args=dict(video="take2", ref="@source", times=[.3]), dry_run=False))
        for _ in range(2):
            self.video.call("tool_call", dict(name="make_mask", args=dict(source="take2", mask=dict(detector=dict(query="table"))),
                                              dry_run=False))
        looked, mask, again = self.steps
        self.assertEqual((looked[1]["video"], looked[1]["ref"]), (self.video.takes.file("take2"), str(self.video.path)))
        self.assertEqual((mask[0], mask[1]["source"], again[0], again[1]["source"]), ("make_mask", "input") * 2)
        with self.assertRaisesRegex(ToolError, 'finish.final_run="take2". delivers it'):
            self.video.call("tool_call", dict(name="export_video", args=dict(edited="take2", start=0, frames=22), dry_run=False))

    def test_settings_are_checked_by_name_and_a_step_need_not_be_delivered(self):
        for how, said in ((dict(draw=True), "draw: not a setting of recolor"), (dict(route="layers"), "route of recolor is one of cells"),
                          (dict(start="late"), "start"), (dict(speed=2), "speed: not a setting")):
            with self.subTest(how=how), self.assertRaisesRegex(ToolError, said):
                self.invoke(query="coat", target="blue", how=how)
        self.assertFalse(self.steps)
        step = self.invoke(query="coat", target="blue", export=False)
        self.assertNotIn("export_video", [n for n, _ in self.steps])
        self.assertNotIn("finish_args", step)
        self.assertNotIn("delivered", {k for k, v in self.video.takes.read("take1").items() if v})

    def test_what_is_held_and_what_stands_in_front_are_different_things(self):
        """keep: the subject's own parts, held where they are. foreground: other things in front, drawn with the rest and set back."""
        self.outputs["composite"] = dict(video=self.layer)
        self.invoke(query="man", target="robot", keep=["face"], foreground=["ladder"])
        drawn, = self.made()
        self.assertEqual((drawn["protect"], drawn["leave"]), (["face"], ["ladder"]))
        front = dict(self.steps)["composite"]
        self.assertEqual((front["take"], front["all"], front["edited"], front["base_video"]), (["ladder"], True, "input", self.layer))
        self.steps.clear()
        self.invoke(query="man", target="bronze statue", action="restyle", foreground=["ladder"])
        self.assertEqual((self.made()[0]["leave"], self.made()[0].get("protect")), (["ladder"], None))

    def test_a_recolour_that_fails_its_look_is_drawn_anew_in_its_colour(self):
        failed = dict(p=dict(is_there=.4, old_left=.6, natural=.3, damage=.2), score=-.9, met=False)
        held = dict(p=dict(is_there=.4, old_left=.6, natural=.3, damage=.2), score=1.1, met=True,
                    observations=obs_for("input", self.layer))
        self.outputs["check_edit"] = lambda args: held if any(n == "finish_edit" for n, _ in self.steps) else failed
        self.outputs["restyle_by_repair"]["look"] = dict(p=held["p"], score=held["score"], met=held["met"])
        result = self.invoke(direct=True, query="black swan", target="white")
        repaired = dict(self.steps)["restyle_by_repair"]
        self.assertEqual((repaired["change"], repaired["phrase"], repaired["expect"], repaired["rgb"]),
                         ("recolor", "white swan", "white", [1.0, 1.0, 1.0]))
        self.assertEqual((result["chain"], result["take_job"], result["look"]), ("restyle_by_repair", "changed", held))
        self.assertEqual(dict(self.steps)["finish_edit"]["edited"], "changed")

    def test_a_rewording_that_leaves_the_new_words_out_does_not_stop_the_edit(self):

        # call was refused. A sentence that says it is added.
        self.outputs["reword_edit"] = lambda args: dict(prompt=CAPTION, pairs=[], refused=[])
        result = self.invoke(direct=True, query="mug", target="teal", action="recolor")
        self.assertEqual((result["finish_args"], result["chain"]), ({"final_run": "delivered"}, "restyle_by_draft"))
        drafted = dict(self.steps)["restyle_by_draft"]
        self.assertEqual(drafted["finish"], "tint")
        self.assertTrue(drafted["prompt"].endswith("The mug is a teal mug."), drafted["prompt"])

    def test_noun_pair_uses_the_same_chain_as_explicit_replacement(self):
        self.invoke(query="stool", target="armchair")
        simple = dict(self.steps)["restyle_by_repair"]
        self.steps.clear()
        calls.GROUNDED.clear()
        self.invoke(query="stool", target="armchair", action="replace")
        self.assertEqual(dict(self.steps)["restyle_by_repair"], simple)
        self.assertEqual((simple["query"], simple["phrase"], simple["expect"]), ("stool", "armchair with a lid", "armchair"))
        self.assertIn("armchair with a lid", simple["prompt"])

    def test_removal_conflict_points_to_context_before_work_starts(self):
        with self.assertRaisesRegex(ToolError, r"Omit target.*context"):
            self.invoke(action="remove", query="basket", target="empty floor")
        self.assertFalse(self.steps)
        self.invoke(action="remove", query="basket", context="empty floor")
        self.assertEqual(self.steps[1][0], "import_video")
        self.assertNotIn("empty floor", self.steps[1][1]["prompt"])              # context never busts import_video cache
        self.assertEqual((self.steps[-2][0], "draw" in self.steps[-2][1]), ("remove_by_layers", False))
        self.assertEqual(self.steps[-2][1]["place"][0], "empty floor")           # context steers remove_by_layers place
        self.assertIn("empty floor", self.steps[-2][1]["prompt"])

    def test_context_reuses_span_and_works_with_on_and_at_source(self):
        """Changing context reuses an existing full-clip span without a second import_video, works on take1,
        and accepts on='@source' as an alias for the original video."""
        first = self.invoke(action="remove", query="basket", context="empty wooden floor")
        self.assertEqual([n for n, _ in self.steps if n == "import_video"], ["import_video"])
        self.steps.clear()
        # Second call with a DIFFERENT context and on="@source" reuses the existing span (0 new imports).
        self.invoke(action="remove", query="basket", on="@source", context="stone patio")
        self.assertEqual([n for n, _ in self.steps if n == "import_video"], [])
        rem = dict(self.steps)["remove_by_layers"]
        self.assertEqual(rem["place"][0], "stone patio")
        self.assertIn("stone patio", rem["prompt"])
        self.steps.clear()
        # Calling with on=take1 also preserves context instead of silently dropping it.
        self.invoke(action="remove", query="basket", on=first["take"], context="green grass")
        rem2 = dict(self.steps)["remove_by_layers"]
        self.assertEqual(rem2["place"][0], "green grass")
        self.assertIn("green grass", rem2["prompt"])

    def test_shade_and_texture_use_subject_for_tracking_and_phrase_for_steering(self):
        self.invoke(query="white jacket", target="bright green")
        self.assertEqual([name for name, _ in self.steps[-3:]], ["restyle_by_draft", "check_edit", "export_video"])
        look = self.steps[-2][1]                    # looked at beside the original, as asked for
        self.assertEqual((look["change"], look["words"], look["phrase"], look["edited"], look["at"]),
                         ("recolor", "white jacket", "bright green", self.layer, [[.5, .45, .3]]))
        entry = self.steps[-3][1]
        self.assertIn("jacket", entry["phrase"])
        self.assertEqual(entry["new_query"], "jacket")
        self.assertEqual(entry["start"], 5)
        self.assertEqual(entry["finish"], "tint")
        self.steps.clear()
        self.invoke(direct=True, query="grey cushion", target="red and white stripes", action="restyle", route="draft")
        entry = self.steps[-3][1]
        self.assertEqual(self.steps[-4], ("colour", {"words": entry["phrase"], "dry_run": False}))
        self.assertEqual(entry["new_query"], "cushion")
        self.assertIn("cushion", entry["phrase"])
        self.assertIn("red and white stripes", entry["phrase"])
        self.assertIn(entry["phrase"], entry["prompt"])

    def test_opt_in_review_and_guard_messages_survive_export(self):
        guard = dict(role="leave", query="zipper", frames_seen=0)
        self.outputs["restyle_by_draft"].update(guards=[guard], warnings=["unseen"])
        result = self.invoke(direct=True, query="coat", target="blue", keep=["zipper"], verify=True, seeds=[0, 7])
        self.assertTrue(self.steps[-3][1]["verify"])
        self.assertEqual(self.steps[-3][1]["seeds"], [0, 7])
        self.assertEqual(self.steps[-3][1]["finish"], "refine")
        self.assertEqual(self.steps[-3][1]["leave"], ["zipper"])
        self.assertNotIn("protect", self.steps[-3][1])
        self.assertEqual(result["guards"], [guard])
        self.assertIn("unseen", result["warnings"])
        for route in ({"route": "layers"}, {}):          # seeds draw what the layers miss, by default too
            self.steps.clear()
            self.invoke(direct=True, query="bag", action="remove", seeds=[1, 2], **route)
            self.assertEqual((self.steps[-2][0], self.steps[-2][1]["seeds"], "draw" in self.steps[-2][1]),
                             ("remove_by_layers", [1, 2], False))
        self.steps.clear()
        result = self.invoke(direct=True, query="bag", action="remove", route="repair", seeds=[1, 2])
        self.assertIn('seeds and draw are the layers\' drawings of what no frame shows; route "repair" redraws the '
                      "whole place", result["error"])
        self.assertEqual([name for name, _ in self.steps], ["find_shots"])   # span reused; nothing grounded

    def test_two_phrases_choose_a_route_without_guessing_an_extra_edit(self):
        for query, target, route in [("red umbrella", "green umbrella", "recolor"), ("van", "van with red spots", "replace"),
                                     ("black shoe", "white", "recolor"), ("basket", "bucket", "replace")]:
            self.steps.clear()
            self.assertEqual(self.invoke(direct=True, query=query, target=target, dry_run=True)["route"], route)
            self.assertEqual(len(self.steps), 1)
            self.assertTrue(self.steps[0][1]["dry_run"])

        plan = self.invoke(direct=True, query="spray bottle", target="red soda can", shape="new", dry_run=True)
        self.assertEqual((plan["route"], plan["way"]), ("replace", "box"))
        for args in (dict(target="red"), dict(target="red", shape="same"),
                     dict(target="striped jacket", action="restyle", shape="same"),
                     dict(target="red soda can", route="draft")):
            with self.assertRaises(ToolError):
                self.invoke(direct=True, query="spray bottle", dry_run=True,
                            **({"shape": "new", **args} if "shape" not in args else args))

    def test_restyle_reports_only_the_selected_outline_even_if_the_look_passed(self):
        def stack(path, frame):
            return dict(tool="composite", arguments=dict(original="input"), video=path,
                        overlap=.56, overlap_min=.22, overlap_min_frame=frame)

        self.outputs["restyle_by_draft"].update(check=dict(met=True),
            calls=[stack("other.mp4", 1), stack(self.layer, 12)])
        result = self.invoke(direct=True, query="vase", target="striped vase", action="restyle", route="draft",
                             keep=["handle"], foreground=["hand"])
        draft = dict(self.steps)["restyle_by_draft"]
        self.assertEqual((draft["protect"], draft["leave"]), (["hand"], ["handle"]))
        self.assertTrue(result["check"]["met"])
        self.assertEqual(result["overlap_min_frame"], 12)
        self.assertIn("outline", result["stack_tip"])
        self.assertEqual(result["inspect_call"]["args"]["indices"], [12])

    def test_placement_preserves_plate_diagnostics_and_export_warnings(self):
        self.outputs["remove_by_layers"].update(camera="keys", unknown_share=.02, warnings=["gap"])
        self.outputs["export_video"].update(warnings=["audio"])
        result = self.invoke(direct=True, query="bag", shift=[.1, 0], camera="keys", foreground=["hand"])
        self.assertEqual(self.steps[1][1]["protect"], ["hand"])
        self.assertEqual(self.steps[1][1]["camera"], "keys")
        self.assertEqual(result["camera"], "keys")
        self.assertEqual(result["unknown_share"], .02)
        self.assertEqual(result["warnings"], ["gap", "audio"])
        self.invoke(direct=True, query="bag", action="remove", route="layers", camera="track", cast="reflection")
        self.assertEqual(self.steps[-2][1]["camera"], "track")
        self.assertEqual(self.steps[-2][1]["cast"], "reflection")
        self.steps.clear()
        self.invoke(query="bag", action="remove", how=dict(cast="shadow"))             # by default, the layers take it
        self.assertEqual((self.steps[-2][0], self.steps[-2][1]["cast"], self.steps[-2][1]["camera"],
                          "draw" in self.steps[-2][1]), ("remove_by_layers", "shadow", "auto", False))
        self.assertNotIn("ask", [name for name, _ in self.steps[4:]])      # a cast given: Qwen3-VL not asked
        self.invoke(direct=True, query="bag", action="remove", route="repair", cast="shadow")
        self.assertEqual((self.steps[-2][0], self.steps[-2][1]["cast"]), ("remove_by_repair", "shadow"))   # redrawn

    def test_what_no_frame_shows_is_delivered_as_the_layers_fill_it_with_its_drawing_prepared(self):
        """With draw false a removal by the clip's layers draws nothing: what no frame of its shot shows is delivered as
        the layers fill it, and edit_subject passes on where that is (unresolved, behind_seen) with a repair_call saved with the
        same inputs and draw=True, the drawing of only those pixels, previewed before any denoising."""
        unresolved = dict(share_of_hole=.25, unknown_share=.0123, masks=str(self.mask),
                          unknown_region=dict(latent_file=str(self.root / "u.pt")), unknown_masks=str(self.mask))
        self.outputs["remove_by_layers"].update(source="input", unresolved=unresolved, behind_seen=.75,
                                                unknown_share=.0123)
        result = self.invoke(direct=True, query="mug", action="remove", draw=False)
        sent = dict(self.steps)["remove_by_layers"]
        self.assertEqual(([name for name, _ in self.steps][-2:], result["chain"], sent["draw"], result["unresolved"],
                          result["behind_seen"]), (["remove_by_layers", "export_video"], "remove_by_layers", False,
                                                   unresolved, .75))
        preview = result["repair_call"]
        self.assertEqual((preview["name"], preview["args"], preview["dry_run"]), ("remove_by_layers", {}, True))
        self.assertEqual(self.video.handles.read(preview["reuse"])["value"],
                         dict({k: v for k, v in sent.items() if k != "dry_run"}, draw=True))
        self.assertIn("No model ran", result["unresolved_tip"])
        self.assertIn("0 NFE, nothing drawn: 25% of its place (1.23% of the frames) is in no frame of its shot",
                      " ".join(result["warnings"]))
        self.outputs["remove_by_layers"]["unresolved"] = None             # every pixel seen: nothing to draw
        result = self.invoke(direct=True, query="mug", action="remove", draw=False)
        self.assertFalse({"repair_call", "unresolved_tip"} & result.keys())

    def test_failed_draft_or_finish_does_not_export_the_input_or_raw_render(self):
        for name, args in [("colour", dict(action="restyle", target="woven pattern", direct=True, route="draft")),
                           ("restyle_by_draft", dict(target="blue")), ("restyle_by_repair", dict(target="bag")),
                           ("remove_by_layers", dict(action="remove")),
                           ("remove_by_repair", dict(action="remove", direct=True, route="repair")),
                           ("finish_edit", dict(action="count", target="three boxes"))]:
            self.steps.clear()
            calls.GROUNDED.clear()
            with patch.dict(self.outputs, {name: dict(error="failed step")}):
                self.assertEqual(self.invoke(query="box", **args)["error"], "failed step")
            self.assertEqual(self.steps[-1][0], name)
            self.assertNotIn("export_video", [key for key, _ in self.steps])

    def test_conflicting_or_missing_arguments_fail_before_import(self):
        for args in [dict(action="resize"), dict(action="move", target="out", shift=[.1, 0]),
                     dict(target="yellow", camera="flow"), dict(action="resize", scale=2, cast="shadow"),
                     dict(action="duplicate"), dict(action="duplicate", shift=[.25, .1]),
                     dict(action="mirror", scale=2), dict(action="mirror", camera="flow", target="two bags"),
                     dict(action="remove", foreground=["Chair"]), dict(target="hat", keep=[" "]),
                     dict(action="remove", verify=True), dict(action="mirror", seeds=[0]),
                     dict(action="remove", target="dog"), dict(action="recolor", target="spotted hat"),
                     dict(action="mirror", shift=[.2, 0]), dict(query=" "), dict(action="replace")]:
            with self.assertRaises((ToolError, ValueError)):
                self.invoke(direct=True, **dict({"query": "chair"}, **args))
        self.assertFalse(self.steps)

    def test_old_pigment_belongs_to_the_subject_before_the_relation(self):
        for query, select in [("black jacket with red trim", "neutral"), ("silver van", "bright"),
                              ("grey stone", "neutral"), ("red cap of a black bottle", "dominant")]:
            self.steps.clear()
            calls.GROUNDED.clear()
            self.invoke(query=query, target="blue")
            tint = dict(self.steps)["restyle_by_draft"]
            self.assertEqual(tint["query"], query)
            self.assertEqual(tint.get("select"), select)

    def test_missing_track_and_failed_repair_never_export(self):
        self.outputs["repair"] = dict(status="failed", error="budget exhausted")
        self.assertEqual(self.invoke(query="mat", target="rug", action="repair")["error"], "budget exhausted")
        self.outputs["make_mask"] = {}
        self.assertIn("outline", self.invoke(query="mat", target="rug", action="repair")["error"])
        self.assertEqual([s[0] for s in self.steps], ["import_video", "make_mask", "repair", "import_video", "make_mask"])

    def test_restricted_sessions_do_not_offer_an_incomplete_shortcut(self):
        for key in subject.REQUIRES:
            tools = [t for t in self.tools if t["function"]["name"] != key]
            session = Video(self.session, agent.fn, tools)
            self.assertNotIn("edit_subject", session.controls)
        self.session.a.finish_edit = False
        self.assertNotIn("edit_subject", Video(self.session, agent.fn, self.tools).controls)

    def test_look_reports_tracked_outline_and_edit_footprint_without_size_threshold(self):
        """Scale-independent reporting: small nested spill flags outline_note; clean large object gets no warning."""
        from freedirector.video_agent.session import takes
        small_spill = takes.look(dict(
            met=False, p=dict(is_there=0.95, old_left=0.02, damage=0.99, natural=0.05),
            changed_inside=0.92, changed_beside=0.0, mask_share=0.0402,
            mask_range=[0.0298, 0.0435], edit_share=0.0385,
        ))
        self.assertIn("4.02% of frame (2.98%-4.35%)", small_spill["tracked_outline"])
        self.assertEqual(small_spill["edited_pixels"], "3.85% of frame")
        self.assertIn("outline_note", small_spill)
        self.assertNotIn("mask_warning", small_spill)

        large_clean = takes.look(dict(
            met=True, p=dict(is_there=0.98, old_left=0.01, damage=0.01, natural=0.95),
            changed_inside=0.94, changed_beside=0.0, mask_share=0.42,
            mask_range=[0.405, 0.432], edit_share=0.408,
        ))
        self.assertIn("42.00% of frame (40.50%-43.20%)", large_clean["tracked_outline"])
        self.assertEqual(large_clean["edited_pixels"], "40.80% of frame")
        self.assertNotIn("outline_note", large_clean)
        self.assertNotIn("mask_warning", large_clean)

        # Contact sheet marks the tracked outline contour in cyan even when 0% changed outside it.
        before = np.full((1, 80, 100, 3), 120, np.uint8)
        after = before.copy()
        outline = np.zeros((80, 100), bool)
        outline[20:50, 30:70] = True
        after[0, outline] = (200, 50, 50)
        sheet_row = takes.marked(before, after, {0: outline})[0]
        cyan = (sheet_row[:, :, 0] == 0) & (sheet_row[:, :, 1] == 220) & (sheet_row[:, :, 2] == 255)
        self.assertTrue(cyan.any())

    def test_effective_draw_and_same_output_artifact_are_reported_without_re_reading_video(self):
        """Fallback draw=False stays visible in how, and repeating the same video artifact reports same_as."""
        self.outputs["remove_by_layers"] = dict(
            take=self.layer, masks="m.npz", drawings=[dict(video="other_draw.mp4", look=dict(met=False))],
            unresolved=dict(share_of_hole=0.3), look=dict(met=False, p=dict(still_there=0.1, empty=0.4)),
        )
        first = self.invoke(action="remove", query="cone")
        self.assertEqual(first["how"], {"route": "layers", "draw": False})
        self.assertNotIn("same_as", first)
        second = self.invoke(action="remove", query="cone", how={"draw": False})
        self.assertEqual(second["same_as"], "take1")
        self.assertIn("take1", second["note"])

    def test_recolor_unrecognized_color_explains_plain_name_or_rgb(self):
        with self.assertRaisesRegex(ToolError, "plain color name.*rgb"):
            self.invoke(action="recolor", query="coat", target="pure frost")

    def test_minimal_recovery_on_existing_import_reuses_files_source_without_reimporting(self):
        """After edit_subject imports once, tint_preview(fixed_outline=True, select='all') + composite + export
        can run on files.source with zero extra import_video calls and all controls reaching draft_tint."""
        first = self.invoke(query="shirt", target="blue")
        source_job = first["files"]["source"]
        imports_before = sum(1 for name, _ in self.steps if name == "import_video")
        self.outputs["draft_tint"] = dict(draft=self.layer, masks="paint.npz", frames_with_tint=1.0,
                                          subject_share=0.014, tinted_share=0.013)
        self.outputs["composite"] = dict(video=self.layer)

        preview = self.video.call("tool_call", dict(
            recipe="tint_preview",
            args=dict(source=source_job, query="shirt", rgb=[0.1, 0.3, 0.8], select="all", fixed_outline=True),
        ))
        self.assertEqual(self.steps[-1][0], "draft_tint")
        self.assertTrue(self.steps[-1][1]["fixed_outline"])
        self.assertEqual(self.steps[-1][1]["select"], "all")

        tinted = self.video.call("tool_call", preview["prepared"])
        self.assertIn("composite_call", tinted)
        comp = self.video.call("tool_call", tinted["composite_call"])
        self.assertEqual(self.steps[-1][0], "composite")
        self.assertEqual(self.steps[-1][1]["original"], source_job)
        self.assertIn("export_call", comp)
        self.video.call("tool_call", comp["export_call"])
        self.assertEqual(self.steps[-1][0], "export_video")
        imports_after = sum(1 for name, _ in self.steps if name == "import_video")
        self.assertEqual(imports_after, imports_before)

    def test_subspan_evidence_uses_bound_delivery_interval_not_preroll(self):
        """_evidence must sample job-relative [first, end) on root & on=take edits (and across reopen),
        excluding both pre-roll (<first) and tail padding (>=end), never double-shifting by source offset."""
        from unittest import mock
        from freedirector.video_agent.workflow import subject
        from freedirector.video_agent.session import takes
        from freedirector.harness.composition import layertools as L

        # 22-frame imported span for last 9 frames of a 48f clip: offset=26, pre-roll [0..13), delivery [13..22)
        spans_dir = self.video.folder / "spans"
        spans_dir.mkdir(parents=True, exist_ok=True)
        (spans_dir / "span_job").with_suffix(".json").write_text(
            json.dumps({"offset": 26, "first": 13, "end": 22, "frames": 22})
        )
        grid = np.zeros((22, 16, 24, 3), np.uint8)
        outline_path = self.video.folder / "outline.npz"
        np.savez(outline_path, frames=np.arange(13, 22), outline=np.ones((9, 16, 24), bool))
        seen = {"seen_at": [(i, [2, 2, 10, 10]) for i in range(13, 22)], "outline": str(outline_path)}

        take1 = self.video.takes.add(on=None, root="span_job", source="span_job", frames=9, action="replace",
                                     query="box", video=self.layer, delivery={}, prompt="p")
        take2 = self.video.takes.add(on="take1", root="span_job", source="open_take1", frames=9, action="replace",
                                     query="box", video=self.layer, delivery={}, prompt="p")
        captured = []

        def fake_sheet(path, rows, close=(), whole=()):
            captured.append((list(rows), list(close), list(whole)))
            return str(path)

        with mock.patch.object(L, "_frames", return_value=(grid,)), \
             mock.patch("freedirector.codecs.viz.read_video", return_value=grid), \
             mock.patch.object(takes, "sheet", side_effect=fake_sheet):
            subject._evidence(self.video, take1, seen)
            subject._evidence(self.video, take2, seen)

        self.assertEqual(len(captured), 2)
        for rows, close, whole in captured:
            self.assertEqual([i for i, _ in close], [13, 16, 18, 21])
            self.assertEqual(whole, [14, 16, 18, 20])
            self.assertTrue(all(13 <= i < 22 for i in whole))
            # Markup row keys must match job-relative close frames inside [13, 22)
            changed_row = [r for name, r in rows if name == subject.CHANGED_ROW][0]
            self.assertEqual(sorted(changed_row.keys()), [13, 16, 18, 21])
        # Second edit (on=take1) includes source, take1, take2, and changed rows
        self.assertEqual([name for name, _ in captured[1][0][:3]], ["source", "take1", "take2"])

        # Tail-padding check: 56-frame grid with delivery [0, 48) must exclude frames >= 48
        (spans_dir / "tail_job.json").write_text(json.dumps({"offset": 0, "first": 0, "end": 48, "frames": 56}))
        grid56 = np.zeros((56, 16, 24, 3), np.uint8)
        take_tail = self.video.takes.add(on=None, root="tail_job", source="tail_job", frames=48, action="replace",
                                         query="box", video=self.layer, delivery={}, prompt="p")
        captured.clear()
        with mock.patch.object(L, "_frames", return_value=(grid56,)), \
             mock.patch("freedirector.codecs.viz.read_video", return_value=grid56), \
             mock.patch.object(takes, "sheet", side_effect=fake_sheet):
            subject._evidence(self.video, take_tail, {"seen_at": [(i, [1, 1, 8, 8]) for i in range(56)]})
        _, close_t, whole_t = captured[0]
        self.assertTrue(all(0 <= i < 48 for i, _ in close_t))
        self.assertTrue(all(0 <= i < 48 for i in whole_t))

    def test_subspan_redraw_prompt_binding_unifies_span_take_and_pinned_prompt(self):
        """_open/_redraw bind target wording cleanly on saved open_span jobs & takes (preserving
        dialogue after \\n\\n, avoiding duplicate sentences on exact match) and fail early before make_mask
        when a genuinely pinned --prompt-file lacks the requested target."""
        from freedirector.video_agent.workflow import subject
        from freedirector.harness.tools import _check_phrases

        spans_dir = self.video.folder / "spans"
        spans_dir.mkdir(parents=True, exist_ok=True)
        base_prompt = "A cyclist grips drop handlebars.\n\noverall_soundscape: Road wind and tires."
        (spans_dir / "span_bike.json").write_text(
            json.dumps({"first": 0, "end": 56, "target": base_prompt})
        )
        # 1. Changed wording across all 5 _REDRAW actions on saved open_span job passes _check_phrases & keeps soundscape
        for act, targ in [
            ("add", "small silver bicycle bell mounted next to the right grip"),
            ("effect", "warm amber rim light along the sleeve"),
            ("pose", "right hand raised slightly from the hood"),
            ("repair", "clean unbroken handlebar tape"),
            ("expression", "focused calm smile"),
        ]:
            opened = subject._open(self.video, "span_bike", False, "handlebar", targ, "", False)
            self.assertIn("\n\noverall_soundscape: Road wind and tires.", opened["prompt"])
            _check_phrases(opened["prompt"], [targ])
            # Exact-match control does not duplicate text
            same = subject._open(self.video, "span_bike", False, "handlebar", "drop handlebars", "", False)
            self.assertEqual(same["prompt"], base_prompt)

        # 2. Take path uses same unified binding & avoids duplicating exact match
        t1 = self.video.takes.add(on=None, root="span_bike", source="span_bike", frames=56, action="add",
                                  query="handlebar", video=self.layer, delivery={}, prompt=base_prompt)
        o_take = subject._open(self.video, t1["take"], False, "handlebar", "silver bicycle bell", "", True)
        _check_phrases(o_take["prompt"], ["silver bicycle bell"])
        o_same = subject._open(self.video, t1["take"], False, "handlebar", "drop handlebars", "", True)
        self.assertEqual(o_same["prompt"], base_prompt)

        # 3. Genuinely pinned --prompt-file refuses mismatched target BEFORE calling make_mask!
        pin_file = self.video.folder / "pinned.txt"
        pin_file.write_text("A cyclist grips black drop handlebars.")
        self.video.session.prompts = {"prompt": str(pin_file)}
        calls_before = len(self.steps)
        with self.assertRaisesRegex(ToolError, "pinned prompt"):
            subject._redraw(self.video, "span_bike", "handlebar", "silver bicycle bell",
                            pin_file.read_text(), "add", None)
        self.assertEqual(len(self.steps), calls_before)  # ZERO make_mask call paid!
        self.video.session.prompts = {}

    def test_said_as_does_not_pick_unrelated_trailing_suffix(self):
        """_said_as must never degrade a target phrase into an unrelated trailing suffix like 'The wall'."""
        from freedirector.edit.planning import imported, intents as etypes

        # Two ambiguous subject names
        e1 = etypes.Edit(kind="replace", request={"phrase": "a shiny copper robot standing near the wall"})
        (out1,) = imported._said_as(e1, "A shiny copper robot faces a clock. The wall remains white.",
                                    "a copper robot standing near the wall")
        self.assertEqual(out1.request["phrase"], "a copper robot standing near the wall")

        e2 = etypes.Edit(kind="replace", request={"phrase": "glossy blue glass bottle that reflects the windows"})
        (out2,) = imported._said_as(e2, "The windows remain unchanged. A new blue glass bottle stays on the counter.",
                                    "blue glass bottle that reflects the windows")
        self.assertEqual(out2.request["phrase"], "blue glass bottle that reflects the windows")

        # Ordinary verbatim match still uses exact caption casing
        e3 = etypes.Edit(kind="replace", request={"phrase": "a glossy red enamel coffee pot"})
        (out3,) = imported._said_as(e3, "A Red Coffee Pot sits on the marble counter.", "red coffee pot")
        self.assertEqual(out3.request["phrase"], "Red Coffee Pot")

    def test_pure_recolor_preserves_target_pigment_without_source_color_contamination(self):
        """pure recolor reuses numeric target colour without sending source colours to colour(),
        passes pigment-only words for non-CSS colours, keeps explicit rgb authoritative, and leaves material
        restyles intact."""
        for query, target, want_rgb in [
            ("pale white flowers", "red", [1.0, 0.0, 0.0]),
            ("blue and yellow balls", "orange", [1.0, 165 / 255, 0.0]),
            ("red and silver laptop", "green", [0.0, 128 / 255, 0.0]),
            ("matte blue van", "black", [0.0, 0.0, 0.0]),
        ]:
            self.steps.clear()
            calls.GROUNDED.clear()
            self.invoke(direct=True, query=query, target=target, action="recolor")
            self.assertNotIn("colour", [n for n, _ in self.steps])
            self.assertEqual(dict(self.steps)["restyle_by_draft"]["rgb"], want_rgb)

        # Non-CSS pigment ("burgundy") on a source with color words asks colour() ONLY for "burgundy"
        self.steps.clear()
        calls.GROUNDED.clear()
        self.invoke(direct=True, query="matte blue van", target="burgundy", action="recolor")
        self.assertEqual(dict(self.steps)["colour"]["words"], "burgundy")

        # Explicit how.rgb remains authoritative even on a named CSS recolor
        self.steps.clear()
        calls.GROUNDED.clear()
        self.invoke(direct=True, query="pale white flowers", target="red", action="recolor", rgb=[0.75, 0.05, 0.1])
        self.assertNotIn("colour", [n for n, _ in self.steps])
        self.assertEqual(dict(self.steps)["restyle_by_draft"]["rgb"], [0.75, 0.05, 0.1])

        # Non-color material restyle still sends full planned phrase to colour()
        self.steps.clear()
        calls.GROUNDED.clear()
        self.invoke(direct=True, query="green toy", target="brushed brass", action="restyle")
        self.assertIn("brushed brass", dict(self.steps)["colour"]["words"])

    def test_keep_and_foreground_roles_stay_distinct_across_draft_and_repair(self):
        """keep (interior subject parts) and foreground (separate occluders) remain distinct
        across both restyle_by_draft (leave=keep, protect=foreground) and restyle_by_repair
        (protect=keep, leave=foreground), whether given together or alone."""
        # Both given -> draft gets protect=["rail"], leave=["logo"]
        self.steps.clear()
        calls.GROUNDED.clear()
        self.invoke(direct=True, query="coat", target="blue", keep=["logo"], foreground=["rail"])
        draft = dict(self.steps)["restyle_by_draft"]
        self.assertEqual((draft.get("protect"), draft.get("leave")), (["rail"], ["logo"]))

        # Both given -> repair gets protect=["logo"], leave=["rail"]
        self.steps.clear()
        calls.GROUNDED.clear()
        self.invoke(direct=True, query="coat", target="blue", route="over", keep=["logo"], foreground=["rail"])
        rep = dict(self.steps)["restyle_by_repair"]
        self.assertEqual((rep.get("protect"), rep.get("leave")), (["logo"], ["rail"]))

        # keep alone -> draft gets leave=["logo"], no protect
        self.steps.clear()
        calls.GROUNDED.clear()
        self.invoke(direct=True, query="coat", target="blue", keep=["logo"])
        draft_k = dict(self.steps)["restyle_by_draft"]
        self.assertEqual((draft_k.get("protect"), draft_k.get("leave")), (None, ["logo"]))

        # foreground alone -> draft gets protect=["rail"], no leave
        self.steps.clear()
        calls.GROUNDED.clear()
        self.invoke(direct=True, query="coat", target="blue", foreground=["rail"])
        draft_f = dict(self.steps)["restyle_by_draft"]
        self.assertEqual((draft_f.get("protect"), draft_f.get("leave")), (["rail"], None))

    def test_file_agent_grounding_error_hides_python_directions_and_reports_detector_scope(self):
        """file-agent edit_subject grounding failures drop Python-only g = ground(...) advice,
        preserve cause, expose attempted detector query and observed scope, and point only to enabled recipes."""
        from freedirector.edit.execution.session import EditError, GroundingError
        from freedirector.video_agent.workflow import subject

        def unconfirmed(args):
            return {
                "video": args["video"], "words": args["words"], "query": args.get("query") or "person", "group": False,
                "shots": [{"shot": [0.0, 2.334], "observed_shot": [0.0, 1.667], "found": True,
                           "members": [], "verified": False, "ambiguous": False}],
                "points": [], "verified": False,
                "warnings": ["'skater' at 0.83 s was not confirmed along its track"],
            }

        orig_ground = self.outputs["ground"]
        self.outputs["ground"] = unconfirmed
        try:
            res = self.invoke(direct=False, query="skater", action="remove")
        finally:
            self.outputs["ground"] = orig_ground

        self.assertIn("error", res)
        self.assertNotIn("g = ground(", res["error"])
        self.assertNotIn("g.pick", res["error"])
        self.assertNotIn("g.confirm", res["error"])
        self.assertIn("was not confirmed along its track", res["error"])
        self.assertEqual(res.get("detector_query"), "person")
        self.assertEqual(res.get("scope"), [[0.0, 1.667]])
        self.assertIn("detector query 'person'", res["error"])
        self.assertIn("locate_part", res["error"])
        self.assertIn("track_subject", res["error"])

        # Direct CLI gets --find advice instead of Python or file-agent tool_call advice.
        err = GroundingError("remove: 'skater' is found and confirmed in no shot: not confirmed",
                             words="skater", query="person", shots=[[0.0, 1.667]],
                             advice="; or pick and check it yourself: g = ground(take, 'skater', judge=\"agent\")")
        self.assertIsInstance(err, EditError)
        self.assertIn("g = ground(take", str(err))  # Python client keeps exact diagnostics
        old_direct = self.video.direct
        try:
            self.video.direct = True
            direct_msg = subject._grounding_error(self.video, err)
        finally:
            self.video.direct = old_direct
        self.assertIn("--find", direct_msg)
        self.assertNotIn("g = ground(", direct_msg)
        self.assertNotIn("tool_call", direct_msg)

        # Disabled recipes are omitted from file-agent guidance.
        orig_cards = self.video.planner.cards
        orig_names = self.video.names
        try:
            self.video.planner.cards = {}
            self.video.names = frozenset()
            minimal_msg = subject._grounding_error(self.video, err)
        finally:
            self.video.planner.cards = orig_cards
            self.video.names = orig_names
        self.assertNotIn("locate_part", minimal_msg)
        self.assertNotIn("track_subject", minimal_msg)
        self.assertNotIn("g = ground(", minimal_msg)
        self.assertIn("how.find", minimal_msg)

    def test_file_interface_guide_description_drops_imperative(self):
        """Video/Take file interfaces drop the imperative 'Read the card of each kind before its first try'
        while keeping guide available on demand and preserving the raw harness TOOLS['guide'] description."""
        from freedirector.harness import TOOLS
        guide_tool = next(t for t in self.video.tools if t["function"]["name"] == "guide")
        desc = guide_tool["function"]["description"]
        self.assertNotIn("before its first try", desc)
        self.assertIn("edit_recipe", desc)
        self.assertIn("Optional", desc)
        self.assertIn("before its first try", TOOLS["guide"].description)

    def test_direct_assist_caps_foreground_and_blocks_subject_self_protection(self):
        """assist caps valid >2 foreground lists cleanly instead of vetoing the edit, excludes the
        subject's own head noun ('kettle' for 'silver kettle', 'bicycle' for 'red bicycle') while preserving
        separate overlapping objects ('towel', 'blue bicycle'), and degrades gracefully on unusable optional fields."""
        # Case 1: 3 foreground names cap to first 2 valid distinct entries instead of raising ValueError.
        self.outputs["ask"] = dict(answers=[dict(answer='{"foreground":["rail","rope","hand"]}')])
        got = direct.assist(self.video, dict(query="boat", action="remove"))
        self.assertEqual(got, dict(foreground=["rail", "rope"]))
        # Prompt concisely states the up-to-two limit and excludes naming the subject itself.
        prompt_sent = self.steps[-1][1]["question"]
        self.assertIn("up to two", prompt_sent)
        self.assertIn("never naming the subject itself", prompt_sent)

        # Case 2: subject head noun dropped, separate occluder and distinct similar object kept.
        self.outputs["ask"] = dict(answers=[dict(answer='{"action":"restyle","foreground":["kettle","towel"]}')])
        self.assertEqual(direct.assist(self.video, dict(query="silver kettle", target="copper finish")),
                         dict(action="restyle", foreground=["towel"]))
        self.outputs["ask"] = dict(answers=[dict(answer='{"foreground":["bicycle","blue bicycle"]}')])
        self.assertEqual(direct.assist(self.video, dict(query="red bicycle", target="yellow")),
                         dict(foreground=["blue bicycle"]))

        # Case 3: unusable optional JSON or non-list foreground when action is known does not abort valid edit.
        self.outputs["ask"] = dict(answers=[dict(answer="not json at all")])
        self.assertEqual(direct.assist(self.video, dict(query="boat", action="remove")), {})
        self.outputs["ask"] = dict(answers=[dict(answer='{"foreground":"rail"}')])
        self.assertEqual(direct.assist(self.video, dict(query="boat", action="remove")), {})
        # Explicit user input errors still raise.
        with self.assertRaises(ValueError):
            direct.assist(self.video, dict(query="boat", target="red", action="remove"))

    def test_edit_subject_exposes_files_job_only_when_latent_render_exists(self):
        """edit_subject exposes files.job alongside files.source for latent renders so pixel_finish
        can reuse the raw job at 0 extra NFE, while omitting files.job on pure 0-NFE pixel layers."""
        # Latent render (restyle_by_repair) returns both files.source and files.job
        res_render = self.invoke(direct=False, query="mug", target="wooden cup", action="restyle")
        self.assertEqual(res_render["files"]["source"], "input")
        self.assertEqual(res_render["files"]["job"], "changed")

        # Pure 0-NFE pixel removal (remove_by_layers without take_job) returns files.source and no files.job
        res_layer = self.invoke(direct=False, query="mug", action="remove")
        self.assertEqual(res_layer["files"]["source"], "input")
        self.assertNotIn("job", res_layer["files"])

    def test_route_settings_preview_parity_seeds_route_and_no_seed_only_fix(self):
        """incompatible route settings fail identically on dry_run preview and execution,
        seeds=[2,3] predicts and reports draft matching restyle_by_draft dispatch, standalone seed-only
        restyle does not fall through to FlowEdit, and fixes omit the unreliable seed-only suggestion."""
        # 1. Mixed-route incompatible settings fail early even on dry_run=True preview.
        for kwargs, needle in (
            (dict(action="recolor", query="coat", target="red", how={"select": "dominant", "route": "over"}), "select"),
            (dict(action="restyle", query="toy", target="brass", how={"start": 5, "route": "cells"}), "start"),
            (dict(action="restyle", query="toy", target="brass", how={"seeds": [2, 3], "route": "over"}), "seeds"),
            (dict(action="recolor", query="coat", target="red", how={"seed": 2, "route": "draft"}), "seed"),
        ):
            for dry in (True, False):
                with self.subTest(kwargs=kwargs, dry=dry):
                    with self.assertRaisesRegex(ToolError, needle):
                        self.invoke(direct=False, dry_run=dry, **kwargs)

        # Clean new-route calls without stale settings preview and dispatch restyle_by_repair cleanly.
        self.assertEqual(
            self.invoke(direct=False, dry_run=True, action="recolor", query="coat", target="red",
                        how={"route": "over"})["way"],
            "over",
        )
        res_cells = self.invoke(direct=False, action="restyle", query="toy", target="brass", how={"route": "cells"})
        self.assertEqual(res_cells["how"]["route"], "cells")
        self.assertIn("restyle_by_repair", [n for n, _ in self.steps])

        # 2. seeds=[2,3] without route predicts and reports draft, matching restyle_by_draft dispatch.
        for act in ("restyle", "replace"):
            with self.subTest(seeds_action=act):
                prev = self.invoke(direct=False, dry_run=True, action=act, query="toy", target="wooden duck",
                                   how={"seeds": [2, 3]})
                self.assertEqual(prev["way"], "draft")
                self.steps.clear()
                res = self.invoke(direct=False, action=act, query="toy", target="wooden duck", how={"seeds": [2, 3]})
                self.assertEqual(res["how"]["route"], "draft")
                self.assertIn("restyle_by_draft", [n for n, _ in self.steps])

        # 3. Compact receipt omits unflagged fixes; full on-demand fixes for cells/box omit standalone
        # seed-only suggestion, and explicit how={'seed': 2} on standalone restyle dispatches
        # restyle_by_repair (matching advertised over) rather than FlowEdit.
        self.assertNotIn("fixes", res_cells)
        cells_fixes = self.video.call("edit_recipe", {"query": "fixes", "on": res_cells["take"]})["fixes"]
        self.assertFalse(any(f.get("how") == {"seed": 2} for f in cells_fixes))
        self.steps.clear()
        res_seed = self.invoke(direct=False, action="restyle", query="toy", target="brass", how={"seed": 2})
        self.assertEqual(res_seed["how"]["route"], "over")
        self.assertIn("restyle_by_repair", [n for n, _ in self.steps])
        self.assertNotIn("flowedit", [n for n, _ in self.steps])

    def test_detector_query_exposed_and_removal_fixes_respect_region_availability(self):
        """successful edit_subject exposes the actual saved detector_query alongside the outline,
        how.find updates it, and removal fixes/drawings honestly reflect unseen-region availability and
        attempted-but-rejected drawings."""
        # 1. Broad multiword query exposes actual saved detector_query; how.find overrides it explicitly.
        res1 = self.invoke(direct=False, action="recolor", query="blue stroller canopy", target="yellow")
        self.assertIn("detector_query", res1)
        self.assertEqual(res1["detector_query"],
                         next(a["query"] for n, a in self.steps if n == "restyle_by_draft"))
        res2 = self.invoke(direct=False, action="recolor", query="blue stroller canopy", target="yellow",
                           how={"find": "canopy"})
        self.assertEqual(res2["detector_query"], "canopy")

        # 2. Removal with no unseen hole region (has_unseen_region=False, behind_seen=1.0, unknown_share=0.0)
        # omits generative draw=True / seed=2 / draw=False fixes while keeping viable fixes.
        self.outputs["remove_by_layers"] = dict(
            take=self.layer, masks="m.npz", behind_seen=1.0, unknown_share=0.0,
            has_unseen_region=False, unresolved=None,
            look=dict(met=False, blurred=True, p=dict(still_there=0.1, empty=0.4),
                      observations=obs_for("input", self.layer)),
        )
        rem_clean = self.invoke(direct=False, action="remove", query="cyclist")
        self.assertLessEqual(len(rem_clean.get("fixes", [])), 1)
        clean_fixes = self.video.call("edit_recipe", {"query": "fixes", "on": rem_clean["take"]})["fixes"]
        self.assertFalse(any((f.get("how") or {}).get("draw") is True for f in clean_fixes))
        self.assertFalse(any((f.get("how") or {}).get("draw") is False for f in clean_fixes))
        self.assertFalse(any(f.get("how") == {"seed": 2} for f in clean_fixes))
        self.assertTrue(any("cast" in (f.get("how") or {}) for f in clean_fixes))
        self.assertNotIn("drawings", rem_clean)

        # 3. Removal with an unseen region and an attempted-but-rejected drawing reports how.draw=False,
        # drawings={'attempted': 1, 'selected': False}, truthful intro, and seed-free prose (not draw=True/seed=2).
        self.outputs["remove_by_layers"] = dict(
            take=self.layer, masks="m.npz", behind_seen=0.7, unknown_share=0.05,
            has_unseen_region=True,
            drawings=[dict(video="other_draw.mp4", look=dict(met=False))],
            unresolved=dict(share_of_hole=0.3, unknown_share=0.05, unknown_region=dict(file="u.npz")),
            look=dict(met=False, blurred=True, p=dict(still_there=0.1, empty=0.4),
                      observations=obs_for("input", self.layer)),
        )
        rem_rej = self.invoke(direct=False, action="remove", query="cyclist")
        self.assertEqual(rem_rej["how"], {"route": "layers", "draw": False})
        self.assertEqual(rem_rej["drawings"], {"attempted": 1, "selected": False})
        self.assertTrue(rem_rej["unresolved_tip"].startswith(
            "A drawing was tried and rejected. This take uses the layer fill."))
        self.assertNotIn("how", rem_rej["fixes"][0])
        self.assertIn("Inspect the unresolved area", rem_rej["fixes"][0]["do"])

    def test_removal_actor_advice_accurate_and_seed_free(self):
        """Actor removal advice (compact, persisted on-demand, static table) is truthful and seed-free across
        clean, never-drawn, rejected-drawing, and selected-drawing takes without mutating raw ladders.FIXES."""
        from freedirector.harness.rendering import ladders

        raw_snapshot = [(r.of, r.on, r.seen, dict(r.how), r.does) for r in ladders.FIXES]
        unres = dict(share_of_hole=0.3, unknown_share=0.05, unknown_region=dict(file="u.npz"))
        blur_ok = dict(met=False, blurred=True, p=dict(still_there=0.1, empty=0.9))
        blur_occ = dict(met=False, blurred=True, p=dict(still_there=0.1, empty=0.4))
        new_obj = dict(met=False, p=dict(new_thing=0.9, still_there=0.1, empty=0.1))

        def assert_no_seeds(rows):
            for row in rows:
                self.assertNotIn("seed", row.get("how") or {})
                self.assertNotIn("new noise", " ".join(str(row.get(k, "")) for k in ("then", "do", "why")))

        cases = [
            # name, extra_result, call_how, look, tip_prefix, compact_how, compact_do, full_draw_how
            ("clean", dict(has_unseen_region=False, unresolved=None), None, blur_ok, None, None, None, None),
            ("never_drawn", dict(has_unseen_region=True, drawings=[], unresolved=unres), {"draw": False}, blur_occ,
             "No model ran.", {"draw": True}, None, {"draw": True}),
            ("rejected", dict(has_unseen_region=True, drawings=[dict(video="d.mp4", look=dict(met=False))],
                              unresolved=unres), None, blur_occ,
             "A drawing was tried and rejected. This take uses the layer fill.", None, "Inspect the unresolved area", None),
            ("selected_new", dict(has_unseen_region=True, unresolved=None,
                                  drawings=[dict(video=self.layer, look=new_obj)]), None, new_obj,
             None, {"draw": False}, None, {"draw": False}),
            ("selected_blur", dict(has_unseen_region=True, unresolved=None,
                                   drawings=[dict(video=self.layer, look=blur_ok)]), None, blur_ok,
             None, None, None, {"draw": False}),
        ]
        for name, extra, call_how, look, tip_prefix, compact_how, compact_do, full_draw_how in cases:
            with self.subTest(case=name):
                self.outputs["remove_by_layers"] = dict(
                    take=self.layer, masks="m.npz", behind_seen=0.7, unknown_share=0.05, **extra,
                    look=dict(look, observations=obs_for("input", self.layer)),
                )
                res = self.invoke(direct=False, action="remove", query="cyclist",
                                  **({"how": call_how} if call_how else {}))
                if tip_prefix:
                    self.assertTrue(res["unresolved_tip"].startswith(tip_prefix))
                    self.assertIn("repair_call", res)
                else:
                    self.assertNotIn("unresolved_tip", res)
                compact = res.get("fixes", [])
                assert_no_seeds(compact)
                if compact_how:
                    self.assertEqual([f.get("how") for f in compact], [compact_how])
                elif compact_do:
                    self.assertEqual(len(compact), 1)
                    self.assertNotIn("how", compact[0])
                    self.assertIn(compact_do, compact[0]["do"])
                else:
                    self.assertEqual(compact, [])
                full = self.video.call("edit_recipe", {"query": "fixes", "on": res["take"]})["fixes"]
                assert_no_seeds(full)
                self.assertEqual([f["how"] for f in full if "draw" in (f.get("how") or {})],
                                 [full_draw_how] if full_draw_how else [])
                self.assertTrue(any((f.get("how") or {}).get("cast") == "shadow" for f in full))
                if name == "rejected":
                    blur_q = self.video.call("edit_recipe", {"query": "blur smear", "on": res["take"]})["fixes"]
                    assert_no_seeds(blur_q)
                    self.assertTrue(any(compact_do in f.get("do", "") for f in blur_q))
                if name == "selected_new":
                    self.assertTrue(any("context" in f.get("do", "") and f.get("look_says_so") for f in full))

        table = self.video.call("edit_recipe", {"query": "fixes"})["fixes"]
        assert_no_seeds(table)
        self.assertTrue(any(r.get("how") == {"draw": True} for r in table))
        self.assertEqual([(r.of, r.on, r.seen, dict(r.how), r.does) for r in ladders.FIXES], raw_snapshot)

    def test_post_finish_foreground_overlay_visibility_and_zero_nfe_recovery(self):
        """post-finish_edit foreground overlays report the actual restored labels
        (distinguishing succeeded from failed overlays, inferred vs explicit, and no-foreground), expose
        files.pre_overlay + pre_overlay_export_call on the exact source clock/interval, register pre_overlay
        in made_files/layer_owner, and allow 0-NFE inspection and delivery."""
        import os
        import shutil
        from freedirector.harness import jobs

        pre_mp4 = str(self.root / "pre_overlay.mp4")
        post_mp4 = str(self.root / "post_overlay.mp4")
        for p in (pre_mp4, post_mp4):
            shutil.copy2(self.layer, p)

        # 0. No foreground overlay: none of foreground_restored, pre_overlay, pre_overlay_export_call appear.
        self.outputs["restyle_by_repair"] = dict(
            take=post_mp4, take_job="job_plain",
            look=dict(met=True, p=dict(is_there=0.9, old_left=0.1)),
        )
        res_none = self.invoke(direct=False, action="replace", query="blue mug", target="green vase")
        self.assertNotIn("foreground_restored", res_none)
        self.assertNotIn("pre_overlay", res_none["files"])
        self.assertNotIn("pre_overlay_export_call", res_none)
        self.assertNotIn("fixes", res_none)
        none_fixes = self.video.call("edit_recipe", {"query": "fixes", "on": res_none["take"]})["fixes"]
        self.assertFalse(any("foreground_restored" in f.get("if", "") for f in none_fixes))

        # 1. Inferred-neighbor overlay inside restyle_by_repair (no explicit foreground arg) on a non-zero
        # sub-interval span exposes foreground_restored, files.pre_overlay, pre_overlay_export_call bound to
        # the exact source clock/interval [4, 18), and made_files tracks pre_overlay.
        span_src = "spanjob01"
        span_dir = Path(client.job_dir(span_src))
        span_dir.mkdir(parents=True, exist_ok=True)
        (span_dir / "record.json").write_text(json.dumps(dict(
            job=dict(id=span_src, kind="import", prompt="A blue mug on a shelf.",
                     path=str(self.root / "clip.mp4"), span_s=14 / 24),
            canvas=[64, 32, 22])))
        (self.video.folder / "spans").mkdir(parents=True, exist_ok=True)
        (self.video.folder / "spans" / f"{span_src}.json").write_text(
            json.dumps(dict(first=4, end=18, target="A blue mug on a shelf.")))
        restyle_ok = dict(
            take=post_mp4, take_job="job_repair1", pre_overlay=pre_mp4,
            restored_front=["mug", "wooden stand"],
            look=dict(met=True, p=dict(is_there=0.9, old_left=0.1)),
        )
        self.assertIn(os.path.abspath(pre_mp4), jobs.made_files("restyle_by_repair", restyle_ok))
        self.outputs["restyle_by_repair"] = restyle_ok
        res_ok = self.invoke(direct=False, on=span_src, action="replace", query="blue mug", target="green vase")
        self.assertEqual(res_ok["foreground_restored"], ["mug", "wooden stand"])
        self.assertEqual(res_ok["files"]["pre_overlay"], pre_mp4)
        self.assertEqual(res_ok["files"]["job"], "job_repair1")
        pre_call = res_ok["pre_overlay_export_call"]
        self.assertEqual(pre_call["name"], "export_video")
        saved = self.video.handles.read(pre_call["reuse"])["value"]
        self.assertEqual(saved["edited"], span_src)
        self.assertEqual(saved["layer_video"], pre_mp4)
        self.assertEqual(saved["start"], 4)
        self.assertEqual(saved["frames"], 14)
        self.assertEqual(self.video.layer_exports[os.path.realpath(pre_mp4)], pre_call["reuse"])
        # B7(b): pre_overlay layer_exports entry MUST be persisted immediately to toolbox_state.json for session resume.
        persisted_state = json.loads((self.video.folder / "toolbox_state.json").read_text())
        self.assertEqual(dict(persisted_state["layer_exports"]).get(os.path.realpath(pre_mp4)), pre_call["reuse"])
        # Foreground restoration alone is not treated as overlay damage on the compact receipt;
        # the full conditional guidance remains accessible on demand via edit_recipe(query='fixes', on=take).
        self.assertNotIn("fixes", res_ok)
        ok_fixes = self.video.call("edit_recipe", {"query": "fixes", "on": res_ok["take"]})["fixes"]
        self.assertTrue(any("foreground_restored" in f.get("if", "") for f in ok_fixes))

        # Inspecting files.pre_overlay and delivering via pre_overlay_export_call runs at 0 extra NFE on [4, 18).
        self.steps.clear()
        exp = self.video.invoke("export_video", {}, reuse=pre_call["reuse"])
        self.assertFalse(exp.get("error"))
        self.assertEqual([n for n, _ in self.steps], ["export_video"])
        self.assertEqual(self.steps[0][1]["layer_video"], pre_mp4)
        self.assertEqual(self.steps[0][1]["edited"], span_src)
        self.assertEqual(self.steps[0][1]["start"], 4)
        self.assertEqual(self.steps[0][1]["frames"], 14)

        # Replaying finish_edit on files.source + files.job also returns an export_call on the exact interval [4, 18).
        self.steps.clear()
        self.outputs["finish_edit"] = dict(video=pre_mp4)
        fin = self.video.invoke("finish_edit", dict(original=span_src, edited=res_ok["files"]["job"]))
        self.assertEqual(fin["video"], pre_mp4)
        self.assertIn("export_call", fin)
        fin_saved = self.video.handles.read(fin["export_call"]["reuse"])["value"]
        self.assertEqual(fin_saved, dict(edited=span_src, layer_video=pre_mp4, start=4, frames=14))

        # 2. Failed/absent overlay omits foreground_restored, files.pre_overlay and pre_overlay_export_call.
        self.outputs["restyle_by_repair"] = dict(
            take=pre_mp4, take_job="job_repair2",
            warnings=["mug not set back in front: no boxes"],
            look=dict(met=True, p=dict(is_there=0.9, old_left=0.1)),
        )
        res_fail = self.invoke(direct=False, action="replace", query="blue mug", target="green vase")
        self.assertNotIn("foreground_restored", res_fail)
        self.assertNotIn("pre_overlay", res_fail["files"])
        self.assertNotIn("pre_overlay_export_call", res_fail)
        self.assertNotIn("fixes", res_fail)
        fail_fixes = self.video.call("edit_recipe", {"query": "fixes", "on": res_fail["take"]})["fixes"]
        self.assertFalse(any("foreground_restored" in f.get("if", "") for f in fail_fixes))

        # 3. Direct subject.py explicit foreground overlay after finish_edit (when restyle_by_repair returned
        # only take_job) distinguishes succeeded vs failed composite.
        self.outputs["restyle_by_repair"] = dict(take_job="job_repair3", look=dict(met=True))
        self.outputs["finish_edit"] = dict(video=pre_mp4)
        self.outputs["composite"] = dict(video=post_mp4)
        res_fg_ok = self.invoke(direct=False, action="replace", query="blue mug",
                                target="green vase", foreground=["person"])
        self.assertEqual(res_fg_ok["foreground_restored"], ["person"])
        self.assertEqual(res_fg_ok["files"]["pre_overlay"], pre_mp4)
        self.assertIn("pre_overlay_export_call", res_fg_ok)

        self.outputs["composite"] = dict(error="no foreground detections")
        res_fg_err = self.invoke(direct=False, action="replace", query="blue mug",
                                 target="green vase", foreground=["person"])
        self.assertNotIn("foreground_restored", res_fg_err)
        self.assertNotIn("pre_overlay", res_fg_err["files"])
        self.assertNotIn("pre_overlay_export_call", res_fg_err)

    def test_edit_subject_remove_camera_binding_and_explicit_warning(self):
        """edit_subject accepts every public camera enum value and preserves auto vs explicit warning semantics."""
        from freedirector.harness.composition import layertools

        self.assertEqual(subject.settings()["camera"]["enum"], layertools.CAMERA["enum"])
        for mode in layertools.CAMERA["enum"]:
            self.assertEqual(subject._settings("remove", {"camera": mode}, {})["camera"], mode)

        for direct, kw, expected_sent, expected_lead in (
            (False, {}, "auto", "camera auto took track"),
            (False, dict(how={"camera": "keys"}), "keys", "camera used keys"),
            (True, dict(camera="flow"), "flow", "camera used flow"),
        ):
            with self.subTest(direct=direct, kw=kw):
                self.steps.clear()
                calls.GROUNDED.clear()
                eff = "track" if expected_sent == "auto" else expected_sent
                self.outputs["remove_by_layers"] = dict(
                    take=self.layer, masks=str(self.mask), plate=None, calls=[],
                    camera=eff, travel_px=140.0, behind_seen=1.0, unknown_share=0.0,
                    has_unseen_region=False, unresolved=None,
                )
                res = self.invoke(direct=direct, query="bag", action="remove", **kw)
                self.assertEqual([a for n, a in self.steps if n == "remove_by_layers"][-1]["camera"], expected_sent)
                if not direct and kw:
                    self.assertEqual(res["how"]["camera"], expected_sent)
                said = " ".join(res.get("warnings", ()))
                self.assertIn(expected_lead, said)
                self.assertIn("140.0 px", said)
                if expected_sent != "auto":
                    self.assertNotIn("camera auto took", said)

    def _seed_span_job(self, job_id, *, first, end, frames=22, w=64, h=32, tail_frames=0):
        jdir = Path(client.job_dir(job_id))
        jdir.mkdir(parents=True, exist_ok=True)
        src_mp4 = jdir / "video.mp4"
        viz.write_video(str(src_mp4), np.full((frames, h, w, 3), 80, np.uint8), fps=24)
        rec = dict(
            job=dict(id=job_id, kind="import", prompt="A blue mug on a shelf.",
                     path=str(src_mp4), span_s=frames / 24),
            canvas=[w, h, frames],
        )
        if tail_frames:
            rec["tail_frames"] = tail_frames
        (jdir / "record.json").write_text(json.dumps(rec))
        (self.video.folder / "spans").mkdir(parents=True, exist_ok=True)
        (self.video.folder / "spans" / f"{job_id}.json").write_text(
            json.dumps(dict(first=first, end=end, target="A blue mug on a shelf.")))
        return str(src_mp4)

    def test_pre_overlay_comparison_positive_chained_short_spans_dedup_and_legacy_labels(self):
        """Interactive image-enabled edit_subject attaches one ('before restore', 'current') sheet on verified
        pre_overlay_export_call (including nonzero spans, noise_from chained takes on a prior take, and short
        spans), preserves call equality & reuse, deduplicates repeated attachments, and preserves source/result."""
        import os
        from freedirector.harness.verification import sheets
        from freedirector.video_agent.workflow import review
        from freedirector.video_agent.recipes import context as recipe_context

        expected_cue = (
            "Compare 'before restore' and 'current' for the requested change and real occluders. "
            "If only 'before restore' works, pass pre_overlay_export_call unchanged to tool_call and "
            "use the returned finish_args after verification. If 'current' works, keep this take. "
            "If neither works, diagnose the remaining problem."
        )
        self.assertEqual(review.PRE_OVERLAY_SELECTION_HELP, expected_cue)

        span_src = "spanpre01"
        src_mp4 = self._seed_span_job(span_src, first=4, end=18, frames=22, tail_frames=4)
        pre_mp4 = str(self.root / "pre_ok.mp4")
        post_mp4 = str(self.root / "post_ok.mp4")
        viz.write_video(pre_mp4, np.full((22, 32, 64, 3), (40, 180, 70), np.uint8), fps=24)
        viz.write_video(post_mp4, np.full((22, 32, 64, 3), (180, 60, 40), np.uint8), fps=24)

        self.outputs["restyle_by_repair"] = dict(
            take=post_mp4, take_job="job_pre1", pre_overlay=pre_mp4,
            restored_front=["mug"], look=dict(met=True, p=dict(is_there=0.9, old_left=0.1)),
        )
        render_calls = []
        orig_render = sheets.render

        def spy_render(paths, times, crop, scale, layout, fps, sheet, tracked_pixels=None, *, row_labels=None):
            render_calls.append(dict(paths=list(paths), times=list(times), crop=crop, layout=layout,
                                     fps=fps, sheet=sheet, row_labels=row_labels))
            return orig_render(paths, times, crop, scale, layout, fps, sheet, tracked_pixels, row_labels=row_labels)

        self.session.images.clear()
        with patch.object(sheets, "render", side_effect=spy_render), \
                patch.object(recipe_context, "validated_calls", wraps=recipe_context.validated_calls) as spy_val:
            res = self.invoke(direct=False, on=span_src, action="replace", query="blue mug", target="green vase")
            self.assertEqual(spy_val.call_count, 1)

        # Source comparison sheet stays first; exactly one paired pre_overlay comparison sheet follows.
        self.assertEqual(len(self.session.images), 2)
        self.assertEqual(self.session.images[0], res["sheet"])
        pre_sheet = self.session.images[1]
        self.assertTrue(os.path.basename(pre_sheet).startswith("pre_overlay_"))
        self.assertTrue(os.path.isfile(pre_sheet))
        self.assertEqual(len(render_calls), 1)
        rc = render_calls[0]
        self.assertEqual(rc["paths"], [pre_mp4, post_mp4])
        self.assertEqual(rc["row_labels"], ("before restore", "current"))
        self.assertIsNone(rc["crop"])
        self.assertEqual([round(t * 24) for t in rc["times"]], [4, 10, 17])

        # Compact receipt links the cue to the unchanged validated pre_overlay_export_call without extra fields.
        self.assertEqual(res.get("selection_help"), expected_cue)
        pre_call = res["pre_overlay_export_call"]
        self.assertEqual(set(pre_call), {"name", "reuse", "args"})
        self.assertEqual(pre_call["name"], "export_video")
        self.assertEqual(pre_call["args"], {})
        saved_take = self.video.takes.read(res["take"])
        self.assertNotIn("selection_help", saved_take.get("result", {}))
        self.assertEqual(saved_take["result"]["pre_overlay_export_call"], pre_call)
        # Recipe lookup (edit_recipe query='fixes') stays unchanged with generic SELECTION_HELP.
        fx = self.video.call("edit_recipe", {"query": "fixes", "on": res["take"]})
        self.assertEqual(fx.get("selection_help"), review.SELECTION_HELP)

        # Passing pre_overlay_export_call unchanged to tool_call executes export_video on exact [4, 18).
        self.steps.clear()
        exp = self.video.call("tool_call", pre_call)
        self.assertFalse(exp.get("error"))
        self.assertEqual([n for n, _ in self.steps], ["export_video"])
        self.assertEqual(self.steps[0][1]["layer_video"], pre_mp4)
        self.assertEqual(self.steps[0][1]["edited"], span_src)
        self.assertEqual((self.steps[0][1]["start"], self.steps[0][1]["frames"]), (4, 14))

        # Second edit on a prior take (on='take1') where source is a noise_from child and real span belongs to root.
        child_src = "childimp01"
        child_dir = Path(client.job_dir(child_src))
        child_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(post_mp4, child_dir / "video.mp4")
        (child_dir / "record.json").write_text(json.dumps(dict(
            job=dict(id=child_src, kind="import", prompt="A green vase on a shelf.",
                     path=post_mp4, noise_from=span_src),
            canvas=[64, 32, 22],
        )))
        pre2_mp4 = str(self.root / "pre_child.mp4")
        post2_mp4 = str(self.root / "post_child.mp4")
        viz.write_video(pre2_mp4, np.full((22, 32, 64, 3), (30, 120, 210), np.uint8), fps=24)
        viz.write_video(post2_mp4, np.full((22, 32, 64, 3), (200, 160, 40), np.uint8), fps=24)
        self.outputs["import_video"] = dict(job=child_src, status="done")
        self.outputs["restyle_by_repair"] = dict(
            take=post2_mp4, take_job="job_pre2", pre_overlay=pre2_mp4,
            restored_front=["hand"], look=dict(met=True, p=dict(is_there=0.9)),
        )
        render_calls.clear()
        self.session.images.clear()
        with patch.object(sheets, "render", side_effect=spy_render):
            res_chain = self.invoke(direct=False, on=res["take"], action="replace",
                                    query="green vase", target="brass lamp")
        self.assertNotIn("error", res_chain, res_chain)
        self.assertEqual(res_chain.get("on"), res["take"])
        self.assertEqual(res_chain["files"]["source"], child_src)
        self.assertEqual(len(self.session.images), 2)
        self.assertEqual(len(render_calls), 1)
        self.assertEqual(render_calls[0]["paths"], [pre2_mp4, post2_mp4])
        self.assertEqual(render_calls[0]["row_labels"], ("before restore", "current"))
        self.assertEqual([round(t * 24) for t in render_calls[0]["times"]], [4, 10, 17])
        self.assertEqual(res_chain.get("selection_help"), expected_cue)
        self.steps.clear()
        exp_chain = self.video.call("tool_call", res_chain["pre_overlay_export_call"])
        self.assertFalse(exp_chain.get("error"))
        self.assertEqual(self.steps[0][1]["edited"], child_src)
        self.assertEqual(self.steps[0][1]["layer_video"], pre2_mp4)
        self.assertEqual((self.steps[0][1]["start"], self.steps[0][1]["frames"]), (4, 14))

        # Repeated attachment across turns (images drained) does NOT re-attach and falls back to generic SELECTION_HELP.
        self.outputs["restyle_by_repair"] = dict(
            take=post_mp4, take_job="job_pre1", pre_overlay=pre_mp4,
            restored_front=["mug"], look=dict(met=True, p=dict(is_there=0.9, old_left=0.1)),
        )
        self.session.images.clear()
        render_calls.clear()
        with patch.object(sheets, "render", side_effect=spy_render):
            res_repeat = self.invoke(direct=False, on=span_src, action="replace", query="blue mug", target="green vase")
        self.assertEqual(render_calls, [])
        self.assertEqual(self.session.images, [res_repeat["sheet"]])
        self.assertEqual(res_repeat.get("selection_help"), review.SELECTION_HELP)
        self.assertNotIn("before restore", res_repeat["selection_help"])

        # Fresh session with pre-existing cached PNG on disk reuses disk cache and attaches once; second call skips.
        fresh_sess = SimpleNamespace(dir=str(self.root), a=self.session.a, run_tool=self.run_tool, images=[])
        fresh_box = Video(fresh_sess, agent.fn, self.tools)
        checked, saved_map, _ = recipe_context.validated_calls(
            fresh_box, source=span_src, video=post_mp4, pre_overlay=pre_mp4, interval=[4, 18],
            job=span_src, pre_overlay_export=pre_call,
        )
        with patch.object(sheets, "render", side_effect=AssertionError("cached sheet must not re-render")):
            cached_path = review._attach_pre_overlay_comparison(
                fresh_box, saved_take, source=span_src, pre_overlay=pre_mp4, video=post_mp4,
                interval=[4, 18], pre_export_call=checked["pre_overlay_export"],
                pre_export_saved=saved_map["pre_overlay_export"],
            )
        self.assertEqual(cached_path, pre_sheet)
        self.assertEqual(fresh_sess.images, [pre_sheet])
        again = review._attach_pre_overlay_comparison(
            fresh_box, saved_take, source=span_src, pre_overlay=pre_mp4, video=post_mp4,
            interval=[4, 18], pre_export_call=checked["pre_overlay_export"],
            pre_export_saved=saved_map["pre_overlay_export"],
        )
        self.assertIsNone(again)
        self.assertEqual(fresh_sess.images, [pre_sheet])

        # Short spans (1, 2, 3 visible frames) deduplicate exact indices with no frames outside the span.
        for tag, lo, hi, want_ids in (("len1", 5, 6, [5]), ("len2", 5, 7, [5, 6]), ("len3", 5, 8, [5, 6, 7])):
            with self.subTest(span=(lo, hi)):
                sid = f"short_{tag}"
                self._seed_span_job(sid, first=lo, end=hi, frames=22)
                p_pre = str(self.root / f"pre_{tag}.mp4")
                p_post = str(self.root / f"post_{tag}.mp4")
                viz.write_video(p_pre, np.full((22, 32, 64, 3), 50, np.uint8), fps=24)
                viz.write_video(p_post, np.full((22, 32, 64, 3), 150, np.uint8), fps=24)
                self.outputs["restyle_by_repair"] = dict(
                    take=p_post, take_job=f"job_{tag}", pre_overlay=p_pre,
                    restored_front=["hand"], look=dict(met=True, p=dict(is_there=0.9)),
                )
                render_calls.clear()
                self.session.images.clear()
                with patch.object(sheets, "render", side_effect=spy_render):
                    r_short = self.invoke(direct=False, on=sid, action="replace", query="mug", target="vase")
                self.assertNotIn("error", r_short, r_short)
                self.assertEqual(len(render_calls), 1)
                self.assertEqual([round(t * 24) for t in render_calls[0]["times"]], want_ids)
                self.assertEqual(render_calls[0]["row_labels"], ("before restore", "current"))
                self.assertEqual(r_short.get("selection_help"), expected_cue)

        # Prior _render_dedup_sheet callers keep unchanged ("source", "result") labels, prefix, and cache identity.
        from freedirector.harness.tools import _digest
        render_calls.clear()
        self.session.images.clear()
        with patch.object(sheets, "render", side_effect=spy_render):
            legacy = review._render_dedup_sheet(
                self.video, prefix="review", tag="source_result", src_video=src_mp4,
                draft=post_mp4, indices=[4, 10, 17], norm_crop=None,
            )
        want_legacy = f"review_{_digest([review._stat_tuple(src_mp4), review._stat_tuple(post_mp4), [4, 10, 17], None, 'source_result'], 16)}.png"
        self.assertEqual(os.path.basename(legacy), want_legacy)
        self.assertNotEqual(legacy, pre_sheet)
        self.assertEqual(len(render_calls), 1)
        self.assertEqual(render_calls[0]["row_labels"], ("source", "result"))

    def test_pre_overlay_comparison_negative_cases_and_graceful_fallback(self):
        """Negative cases at the real receipt and helper boundaries (no images, direct API, same/missing/
        wrong-geometry/timing/wrong-owner/rejected/stale call, non-attaching helper, render failure) skip
        cleanly and never reference an absent image."""
        import os
        from freedirector.harness.verification import sheets
        from freedirector.video_agent.workflow import review
        from freedirector.video_agent.recipes import context as recipe_context

        span_src = "spanneg01"
        self._seed_span_job(span_src, first=4, end=18, frames=22, tail_frames=4)
        finish_dir = self.root / "finish"
        finish_dir.mkdir(exist_ok=True)
        pre_mp4 = str(finish_dir / "pre_neg.mp4")
        post_mp4 = str(finish_dir / "post_neg.mp4")
        viz.write_video(pre_mp4, np.full((22, 32, 64, 3), 60, np.uint8), fps=24)
        viz.write_video(post_mp4, np.full((22, 32, 64, 3), 170, np.uint8), fps=24)

        def setup_overlay(pre_path, post_path):
            self.outputs["restyle_by_repair"] = dict(
                take=post_path, take_job="job_neg", pre_overlay=pre_path,
                restored_front=["hand"], look=dict(met=True, p=dict(is_there=0.9)),
            )

        # 1. keep_images=0: no images attached, generic SELECTION_HELP only.
        setup_overlay(pre_mp4, post_mp4)
        self.session.a.keep_images = 0
        self.session.images.clear()
        with patch.object(sheets, "render", side_effect=AssertionError("keep_images=0 must not render")):
            r_noimg = self.invoke(direct=False, on=span_src, action="replace", query="mug", target="vase")
        self.assertEqual(self.session.images, [])
        self.assertIn("pre_overlay_export_call", r_noimg)
        self.assertEqual(r_noimg.get("selection_help"), review.SELECTION_HELP)
        self.assertNotIn("before restore", r_noimg["selection_help"])
        self.session.a.keep_images = 2

        # 2. Direct API: full result returned unchanged, zero images attached, no selection_help.
        self.session.images.clear()
        with patch.object(sheets, "render", side_effect=AssertionError("direct mode must not render")):
            r_dir = self.invoke(direct=True, on=span_src, action="replace", query="mug", target="vase")
        self.assertEqual(self.session.images, [])
        self.assertNotIn("selection_help", r_dir)

        # 3. Same file (pre_overlay == take video) -> skipped, fallback SELECTION_HELP.
        setup_overlay(post_mp4, post_mp4)
        self.session.images.clear()
        with patch.object(sheets, "render", side_effect=AssertionError("same file must not render")):
            r_same = self.invoke(direct=False, on=span_src, action="replace", query="mug", target="vase")
        self.assertEqual(self.session.images, [r_same["sheet"]])
        self.assertEqual(r_same.get("selection_help"), review.SELECTION_HELP)

        # 4. Missing pre_overlay -> omitted pre_overlay_export_call, no extra image, generic SELECTION_HELP.
        setup_overlay(str(self.root / "does_not_exist.mp4"), post_mp4)
        self.session.images.clear()
        with patch.object(sheets, "render", side_effect=AssertionError("missing pre_overlay must not render")):
            r_miss = self.invoke(direct=False, on=span_src, action="replace", query="mug", target="vase")
        self.assertNotIn("pre_overlay_export_call", r_miss)
        self.assertEqual(self.session.images, [r_miss["sheet"]])
        self.assertEqual(r_miss.get("selection_help"), review.SELECTION_HELP)

        # 5. Wrong geometry (cropped 48x24) and wrong timing (trimmed 14 frames) -> skipped cleanly.
        cropped_mp4 = str(finish_dir / "pre_cropped.mp4")
        trimmed_mp4 = str(finish_dir / "pre_trimmed.mp4")
        viz.write_video(cropped_mp4, np.full((22, 24, 48, 3), 60, np.uint8), fps=24)
        viz.write_video(trimmed_mp4, np.full((14, 32, 64, 3), 60, np.uint8), fps=24)
        for bad_pre in (cropped_mp4, trimmed_mp4):
            setup_overlay(bad_pre, post_mp4)
            self.session.images.clear()
            with patch.object(sheets, "render", side_effect=AssertionError("bad geometry/timing must not render")):
                r_bad = self.invoke(direct=False, on=span_src, action="replace", query="mug", target="vase")
            self.assertEqual(self.session.images, [r_bad["sheet"]])
            self.assertEqual(r_bad.get("selection_help"), review.SELECTION_HELP)

        # 6. Rejected pre_overlay_export_call (wrong owner on pre_overlay) AND wrong owner on current take video.
        prog = self.root / "program.json"
        self.session.program = str(prog)
        self.session.made = {os.path.abspath(pre_mp4), os.path.abspath(post_mp4)}
        setup_overlay(pre_mp4, post_mp4)
        prog.write_text(json.dumps({"version": 1, "program": [
            {"tool": "finish_edit", "arguments": {"original": "other_src"}, "result": {"video": os.path.abspath(pre_mp4)}},
            {"tool": "composite", "arguments": {"original": span_src}, "result": {"video": os.path.abspath(post_mp4)}},
        ]}))
        self.session.images.clear()
        with patch.object(sheets, "render", side_effect=AssertionError("rejected pre_overlay must not render")):
            r_rej = self.invoke(direct=False, on=span_src, action="replace", query="mug", target="vase")
        self.assertNotIn("pre_overlay_export_call", r_rej)
        self.assertEqual(self.session.images, [r_rej["sheet"]])
        self.assertEqual(r_rej.get("selection_help"), review.SELECTION_HELP)

        prog.write_text(json.dumps({"version": 1, "program": [
            {"tool": "finish_edit", "arguments": {"original": span_src}, "result": {"video": os.path.abspath(pre_mp4)}},
            {"tool": "composite", "arguments": {"original": "other_src"}, "result": {"video": os.path.abspath(post_mp4)}},
        ]}))
        self.session.images.clear()
        with patch.object(sheets, "render", side_effect=AssertionError("wrong current take owner must not render")):
            r_owner = self.invoke(direct=False, on=span_src, action="replace", query="mug", target="vase")
        self.assertIn("pre_overlay_export_call", r_owner)
        self.assertEqual(self.session.images, [r_owner["sheet"]])
        self.assertEqual(r_owner.get("selection_help"), review.SELECTION_HELP)
        self.session.program = ""
        self.session.made = None

        # 7. Stale pre_overlay handle at receipt boundary (file drifted after handle save before validated_calls).
        stale_pre = str(finish_dir / "pre_stale.mp4")
        viz.write_video(stale_pre, np.full((22, 32, 64, 3), 65, np.uint8), fps=24)
        setup_overlay(stale_pre, post_mp4)
        orig_evidence = subject._evidence

        def drift_during_evidence(box, take, seen):
            out = orig_evidence(box, take, seen)
            viz.write_video(stale_pre, np.full((22, 32, 64, 3), 95, np.uint8), fps=24)
            return out

        self.session.images.clear()
        with patch.object(subject, "_evidence", side_effect=drift_during_evidence), \
                patch.object(sheets, "render", side_effect=AssertionError("stale handle must not render")):
            r_stale = self.invoke(direct=False, on=span_src, action="replace", query="mug", target="vase")
        self.assertNotIn("pre_overlay_export_call", r_stale)
        self.assertEqual(self.session.images, [r_stale["sheet"]])
        self.assertEqual(r_stale.get("selection_help"), review.SELECTION_HELP)

        # 8. Graceful rendering failure (RuntimeError and av FFmpegError) -> receipt succeeds with generic SELECTION_HELP.
        import av
        setup_overlay(pre_mp4, post_mp4)
        for exc in (RuntimeError("ffmpeg decode failed"), av.error.InvalidDataError(0, "corrupt packet")):
            self.session.images.clear()
            with patch.object(sheets, "render", side_effect=exc):
                r_err = self.invoke(direct=False, on=span_src, action="replace", query="mug", target="vase")
            self.assertNotIn("error", r_err)
            self.assertIn("pre_overlay_export_call", r_err)
            self.assertEqual(self.session.images, [r_err["sheet"]])
            self.assertEqual(r_err.get("selection_help"), review.SELECTION_HELP)
            self.assertNotIn("before restore", r_err["selection_help"])

        # 9. Helper boundaries for checks absent from valid_call: non-attaching return, absent image list,
        # dry_run_only, dry_run call, missing optional pre_overlay/interval, and root tail_frames overflow.
        take_rec = self.video.takes.read(r_err["take"])
        pre_call = r_err["pre_overlay_export_call"]
        checked, saved_map, _ = recipe_context.validated_calls(
            self.video, source=span_src, video=post_mp4, pre_overlay=pre_mp4, interval=[4, 18],
            job=span_src, pre_overlay_export=pre_call,
        )
        base_kw = dict(
            source=span_src, pre_overlay=pre_mp4, video=post_mp4, interval=[4, 18],
            pre_export_call=checked["pre_overlay_export"], pre_export_saved=saved_map["pre_overlay_export"],
        )
        self.session.images.clear()
        with patch.object(review, "_render_dedup_sheet", return_value=str(self.root / "fake_unattached.png")) as mock_r:
            self.assertIsNone(review._attach_pre_overlay_comparison(self.video, take_rec, **base_kw))
            mock_r.assert_called_once()
        self.session.images = None
        self.assertIsNone(review._attach_pre_overlay_comparison(self.video, take_rec, **base_kw))
        self.session.images = []
        self.session.a.dry_run_only = True
        self.assertIsNone(review._attach_pre_overlay_comparison(self.video, take_rec, **base_kw))
        self.session.a.dry_run_only = False
        self.assertIsNone(review._attach_pre_overlay_comparison(
            self.video, take_rec, **{**base_kw, "pre_export_call": {**checked["pre_overlay_export"], "dry_run": True}}))
        self.assertIsNone(review._attach_pre_overlay_comparison(
            self.video, take_rec, **{**base_kw, "pre_overlay": None}))
        self.assertIsNone(review._attach_pre_overlay_comparison(
            self.video, take_rec, **{**base_kw, "interval": None}))
        # Root tail_frames overflow on a noise_from child (child avail=22, root avail=18, matching effective [4, 22)).
        child_neg = "childneg01"
        cdir = Path(client.job_dir(child_neg))
        cdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(post_mp4, cdir / "video.mp4")
        (cdir / "record.json").write_text(json.dumps(dict(
            job=dict(id=child_neg, kind="import", prompt="x", path=post_mp4, noise_from=span_src),
            canvas=[64, 32, 22],
        )))
        tail_eff = {**saved_map["pre_overlay_export"],
                    "effective": dict(edited=child_neg, layer_video=pre_mp4, start=4, frames=18)}
        child_take = dict(take_rec, source=child_neg, root=span_src)
        with patch.object(sheets, "render", side_effect=AssertionError("root tail overflow must not render")):
            self.assertIsNone(review._attach_pre_overlay_comparison(
                self.video, child_take,
                **{**base_kw, "source": child_neg, "interval": [4, 22], "pre_export_saved": tail_eff},
            ))


class NeutralSelection(unittest.TestCase):
    def test_lightening_a_dark_surface_retains_gradation_without_magnifying_small_differences(self):
        frames = np.full((2, 36, 48, 3), 40, np.uint8)
        frames[0] = 36
        out, _ = layers.tint(frames, np.ones(frames.shape[:3], bool), [220]*3, select="neutral")
        dark, light = map(int, out[:, 18, 24, 0])
        self.assertTrue(0 < light - dark < 8)
        self.assertEqual(light, 220)

    def test_colour_accents_and_empty_frames_are_preserved_across_exposure_changes(self):
        frames = np.full((3, 36, 48, 3), 40, np.uint8)
        frames[:, :, 24:] = 115
        frames[:, 8:28, 14:34] = [206, 21, 57]
        mask = np.ones(frames.shape[:3], bool)
        mask[1] = False
        out, w = layers.tint(frames, mask, [220, 220, 220], select="neutral", flatten=.7)
        np.testing.assert_array_equal(out[1], frames[1])
        np.testing.assert_array_equal(out[:, 17, 24], frames[:, 17, 24])
        self.assertTrue((w[0, 3, [4, 40]] == 1).all())
        self.assertTrue(40 < out[0, 3, 4, 0] < out[0, 3, 40, 0])
