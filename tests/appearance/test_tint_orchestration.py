# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Offline edit_subject dispatch, using the real action, take store and final evidence binding."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from freedirector.runtime import servers
from freedirector.edit.execution import calls
from freedirector.harness import client
from freedirector.harness.composition import layertools
from freedirector.harness import tools
from tests.planning import test_subject_edits as fixtures


CAPTION = "[Shot 1] A cyclist in a blue scarf rides past a pole.\n\noverall_soundscape: Street noise."
REQUEST = dict(query="the blue scarf", target="orange", on="input")


class TintOrchestration(unittest.TestCase):
    run_tool = fixtures.SubjectEdits.run_tool
    invoke = fixtures.SubjectEdits.invoke
    made = fixtures.SubjectEdits.made

    def setUp(self):
        fixtures.SubjectEdits.setUp(self)
        self.prompt = self.enterContext(patch.object(client, "prompt_of", return_value=CAPTION))
        self.span = self.video.folder / "spans" / "input.json"
        self.span.parent.mkdir(exist_ok=True)
        self.span.write_text(json.dumps(dict(offset=0, first=0, end=22)))
        self.outputs.update(
            ground=dict(query="scarf", group=False, context="blue scarf", shots=[fixtures.FOUND]),
            restyle_by_draft=dict(take=self.layer, take_job=None, check={"not_checked": "verify=false"}),
            reword_edit=dict(prompt=CAPTION.replace("a blue", "an orange"), pairs=[["blue scarf", "orange scarf"]],
                             refused=[]),
        )

    def edit(self, **changes):
        self.steps.clear()
        calls.GROUNDED.clear()
        return self.invoke(**{**REQUEST, **changes})

    def test_unique_grounded_phrase_saves_one_reword_but_preserves_guards_and_check(self):
        self.outputs.update(
            scene=dict(words=["person", "pole"]),
            detect=lambda a: dict(samples=[dict(boxes=[[0, 0, 1, 1] if a["query"] == "person"
                                                        else [.25, .1, .4, .55]])]),
            ask=lambda a: dict(answers=[dict(p_yes=.9) for _ in a["times"]]),
        )
        first = self.edit()
        steps = list(self.steps)
        self.assertEqual([name for name, _ in steps], [
            "find_shots", "ground", "scene", "detect", "detect", "ask", "detect", "ask",
            "restyle_by_draft", "check_edit", "export_video",
        ])
        draft, = self.made("restyle_by_draft")
        self.assertEqual(draft["protect"], ["pole", "face"])
        self.assertEqual(draft["finish"], "tint")
        self.assertEqual(draft["prompt"], CAPTION.replace("a blue", "an orange"))
        saved = self.video.takes.read(first["take"])
        self.assertEqual(saved["prompt"], draft["prompt"])
        self.assertTrue(saved["look"]["met"])
        check, = self.made("check_edit")
        self.assertEqual((check["edited"], check["phrase"], check["at"]), (self.layer, "orange", draft["at"]))

        # With no quote the same decision must come from reword_edit. All other calls stay identical.
        self.outputs["ground"]["context"] = None
        self.edit()
        self.assertEqual(len(self.made("reword_edit")), 1)
        self.assertEqual([step for step in self.steps if step[0] != "reword_edit"], steps)

    def test_autonomous_tint_skips_the_visual_judge_until_requested(self):
        self.session.a.autonomous = True
        result = self.edit()
        self.assertFalse(self.made("check_edit"))
        self.assertFalse(result["look"])
        self.assertNotIn("sheet", result)
        self.assertNotIn("look", self.video.takes.read(result["take"]))
        self.assertEqual(len(self.made("export_video")), 1)
        self.edit(how=dict(verify=True))
        self.assertTrue(self.made("check_edit"))

    def test_qualified_subject_keeps_confirmation_points_and_delivery_scope(self):
        member = dict(fixtures.FOUND["members"][0], confirm=[dict(t=.6, box=[.2, .2, .6, .8])])
        self.outputs["ground"]["shots"] = [dict(fixtures.FOUND, members=[member])]
        self.span.write_text(json.dumps(dict(offset=14, first=4, end=20)))

        # Exercise the real CPU measurements and provenance, with no detector or semantic judge.
        mask = np.zeros((22, 32, 64), dtype=bool)
        mask[:, 8:24, 16:40] = True
        self.enterContext(patch.object(layertools, "_pixels", return_value=mask))
        self.enterContext(patch.object(servers, "encoders", return_value=[]))
        self.outputs["check_edit"] = lambda a: tools.check_edit(**a)
        query = "the blue scarf worn by the cyclist"
        result = self.edit(query=query)
        self.assertFalse(self.made("reword_edit"))
        check, = self.made("check_edit")
        self.assertEqual(check["interval"], [4, 20])
        self.assertEqual(check["at"], [[.5, .45, .3], [.4, .5, .6]])
        self.assertEqual((check["query"], check["phrase"]), ("scarf", "orange"))
        look = self.video.takes.read(result["take"])["look"]
        self.assertIsNone(look["met"])
        self.assertEqual(look["observations"]["visible_interval"], [4, 20])
        self.assertEqual(look["observations"]["frames"], 16)
        export, = self.made("export_video")
        self.assertEqual((export["start"], export["frames"]), (4, 16))

        # Explicit overrides keep the original path: full-grid observations cannot stand for a subspan.
        self.edit(query=query, how=dict(rgb=self.made("restyle_by_draft")[0]["rgb"]))
        self.assertEqual([c.get("interval") for c in self.made("check_edit")], [None, [4, 20]])

    def test_unbound_observations_are_still_rechecked(self):
        checked = self.outputs["check_edit"]
        self.outputs["check_edit"] = lambda a: (dict(met=True, score=.9, p={}) if len(self.made("check_edit")) == 1
                                                else checked(a))
        result = self.edit()
        self.assertEqual([c["edited"] for c in self.made("check_edit")], [self.layer, self.layer])
        self.assertTrue(self.video.takes.read(result["take"])["look"]["observations"]["complete"])

    def test_ambiguous_or_unconfirmed_grounding_still_stops_before_paint(self):
        for flags in (dict(ambiguous=True), dict(verified=False)):
            with self.subTest(flags=flags):
                self.outputs["ground"]["shots"] = [dict(fixtures.FOUND, **flags)]
                result = self.edit()
                self.assertIn("error", result)
                self.assertEqual(result["detector_query"], "scarf")
                self.assertEqual([name for name, _ in self.steps], ["find_shots", "ground"])

    def test_ambiguous_or_nonvisual_text_uses_original_prompt_analysis(self):
        for prompt in ("A blue scarf and a second scarf.", "Two blue scarves.", "A blue scarf and a blue scarf.",
                       "A blue scarf-shaped pin.", "A red-blue scarf.", "A red and blue scarf.",
                       "A cyclist.\n\noverall_soundscape: A blue scarf."):
            with self.subTest(prompt=prompt):
                self.prompt.return_value = prompt
                self.edit()
                self.assertEqual(len(self.made("reword_edit")), 1)
        self.prompt.return_value = CAPTION
        for changes in (dict(context="blue coat"), dict(group=True), dict(warnings=["uncertain"])):
            with self.subTest(changes=changes), patch.dict(self.outputs["ground"], changes):
                self.edit()
                self.assertEqual(len(self.made("reword_edit")), 1)

    def test_refinements_retries_overrides_and_other_edits_keep_original_route(self):
        for how in (dict(tries=2), dict(verify=True), dict(start=4), dict(seeds=[1]), dict(route="over"),
                    dict(find="fabric"), dict(rgb=[.1, .2, .3])):
            with self.subTest(how=how):
                self.edit(how=how)
                self.assertEqual(len(self.made("reword_edit")), 1)
                chain = "restyle_by_repair" if "route" in how else "restyle_by_draft"
                self.assertEqual(len(self.made(chain)), 1)
                if "start" in how or "seeds" in how:
                    self.assertEqual(self.made(chain)[0]["finish"], "refine")
        for changes in (dict(context="soft light"), dict(keep=["patch"]), dict(foreground=["hand"]),
                        dict(action="restyle", target="wool"), dict(action="replace", target="hat")):
            with self.subTest(changes=changes):
                self.edit(**changes)
                self.assertEqual(len(self.made("reword_edit")), 1)


if __name__ == "__main__":
    unittest.main()
