# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Exercise shorthand against real tool schemas and the same session used by raw calls."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from freedirector import agent
from freedirector.harness import TOOLS, ToolError, call, client, registry
from freedirector.video_agent import Video
from freedirector.video_agent.workflow import layers
from freedirector.video_agent import recipes
from freedirector.video_agent.session import source, survey
from tests.agents.test_video_agent import movie


BOX = [.2, .3, .6, .7]


class Bindings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        path = self.root / "film.mp4"
        movie(path)
        self.run = Mock(return_value={"status": "done", "job": "dock"})
        session = SimpleNamespace(dir=str(self.root), a=SimpleNamespace(video=str(path), reference=[],
                                                                       dry_run_only=False), run_tool=self.run)
        self.video = Video(session, agent.fn, agent.harness_tools())

    def invoke(self, name, /, **params):
        schema = next(t["function"]["parameters"] for t in self.video.tools if t["function"]["name"] == name)
        self.assertFalse(registry.misfit(name, params, schema))
        return self.video.call(name, params)

    def test_recipe_with_native_fields_preserves_inputs_and_previews_writes(self):
        cards = self.invoke("edit_recipe", query="pixel_finish,delivery")["recipes"]
        for key, args in [
            ("pixel_finish", dict(original="parent", base_video="kept.mp4", edited="new.mp4", masks="mask.npz")),
            ("delivery", dict(edited="parent", layer_video="result.mp4", start=0, frames=22)),
        ]:
            tool, template = cards[key]["tool"], cards[key]["tool_call"]
            self.assertEqual(template, dict(recipe=key, args={}, dry_run=True))
            self.invoke("tool_call", recipe=key, args=args)
            self.run.assert_called_with(tool, dict(args, dry_run=True))
            self.invoke("tool_call", name=tool, recipe=key, args=args, dry_run=False)
            self.run.assert_called_with(tool, args)

    def test_isolation_is_an_option_only_after_a_render_with_pixel_delivery_enabled(self):
        args = dict(source="parent")
        result = dict(job="new", status="done")
        option = layers.next_layer
        self.assertNotIn("layer_option", option(self.video, "repair", args, result))
        self.video.session.a.finish_edit = True
        for inactive in (dict(dry_run=True), dict(error="failed"), dict(status="queued")):
            self.assertNotIn("layer_option", option(self.video, "repair", args, {**result, **inactive}))
        hint = option(self.video, "edit_region", args, result)["layer_option"]
        self.assertIn("original=parent, edited=new", hint)
        self.assertIn("If pixel delivery is allowed", hint)
        self.run.assert_not_called()

    def test_recipe_guard_follows_accepted_layer_and_raw_composite_keeps_its_default(self):
        layer = dict(masks="mask.npz", base_video="prior.mp4", keep=["face"])
        raw = dict(layer, original="parent", edited="new.mp4")
        placement = dict(layer, source="parent", plate="new.mp4", first=0, end=22, scale=.9)
        for key, values in (("pixel_finish", raw), ("place_subject", placement)):
            preview = self.invoke("tool_call", recipe=key, args=values)
            prepared = self.video.handles.resolve(**preview["prepared"])
            self.assertEqual(prepared["keep_source"], "base_video")
            self.invoke("tool_call", recipe=key, args=dict(values, keep_source="original"))
            self.assertEqual(self.run.call_args.args[1]["keep_source"], "original")
        self.invoke("tool_call", name="composite", args=raw, dry_run=True)
        self.run.assert_called_with("composite", dict(raw, dry_run=True))

    def test_pixel_finish_tracks_on_the_original_clock_without_retiming_saved_masks(self):
        folder = self.root / "spans"
        folder.mkdir(exist_ok=True)
        cuts = [dict(first=0, end=10), dict(first=10, end=22)]
        (folder / "parent.json").write_text(json.dumps(dict(timeline=cuts)))
        layer = dict(original="parent", edited="new", take_edit=["silk scarf"], keep=["hand"])
        for bounds, shots in [(dict(shot=2), [[10/24, 22/24]]),
                              (dict(first=6, end=16), [[6/24, 10/24], [10/24, 16/24]])]:
            preview = self.invoke("tool_call", recipe="pixel_finish", args=dict(layer, **bounds))
            self.assertEqual(self.video.handles.resolve(**preview["prepared"]), dict(layer, shots=shots))
        for extra in (dict(masks="measured.npz"), dict(cast=["shadow.npz"]),
                      dict(subjects=[dict(take=["bag"], cast=["shadow.npz"])]), dict(shots=[[0, .5]])):
            with self.assertRaises(ToolError):
                self.invoke("tool_call", recipe="pixel_finish", args=dict(layer, shot=1, **extra))
        self.assertEqual(self.run.call_count, 2)

    def test_pixel_finish_reuses_measured_contours_only_on_their_jobs_and_pins_layers(self):
        handles = self.video.handles
        (self.root / "masks").mkdir()
        (self.root / "layers").mkdir()
        base = self.root / "layers" / "accepted.mp4"
        base.write_bytes(b"first")

        def measure(name, source, kind="track", end=22):
            path = self.root / "masks" / (name + ".npz")
            path.write_bytes(b"contour")
            data = dict(source=source, first=4, end=end)
            return handles.save_track(data, dict(tracked_pixels=str(path)), kind), str(path)

        with patch.multiple(client, OUT=str(self.root), JOBS=str(self.root / "jobs")):
            job = Path(client.video("render"))
            job.parent.mkdir(parents=True)
            job.write_bytes(b"original video")
            old, a = measure("old", "parent")
            new, b = measure("new", "render")
            hand, c = measure("hand", "parent", "guard")
            text, d = measure("text", "parent", "guard")
            brief, _ = measure("short", "parent", "guard", 15)
            tracks = dict(take=old, take_edit=dict(ref=new), keep=[hand, text])
            args = dict(tracks=tracks, base_video=str(base))
            preview = self.invoke("tool_call", recipe="pixel_finish", args=args)["prepared"]
            self.assertEqual(handles.resolve(**preview), dict(original="parent", edited="render",
                             base_video=str(base), tracks=dict(take=a, take_edit=b, keep=[c, d])))
            for extra in (dict(original="other"), dict(edited="other"), dict(tracks=dict(tracks, keep=[brief])),
                          dict(tracks=dict(tracks, keep=[new])), dict(tracks=dict(tracks, keep=[])), dict(guard=new),
                          dict(take_edit=["person"]), dict(shot=1), dict(keep=["text"]), dict(keep_source="base_video")):
                with self.assertRaises(ToolError):
                    self.invoke("tool_call", recipe="pixel_finish", args={**args, **extra})
            with self.assertRaisesRegex(ToolError, "previewed jobs"):
                handles.resolve(**dict(preview, args=dict(edited="other")))
            with self.assertRaisesRegex(ToolError, "session track"):
                self.invoke("tool_call", recipe="pixel_finish", args=dict(args, tracks=dict(take_edit=b)))
            job.write_bytes(b"second version")
            with self.assertRaisesRegex(ToolError, "video changed"):
                handles.resolve(**preview)
            with self.assertRaisesRegex(ToolError, "video changed"):
                self.invoke("tool_call", recipe="pixel_finish", args=args)
            job.write_bytes(b"original video")
            Path(d).write_bytes(b"changed")
            with self.assertRaisesRegex(ToolError, "mask file changed"):
                handles.resolve(**preview)
            with self.assertRaisesRegex(ToolError, "tracked_pixels"):
                self.invoke("tool_call", recipe="pixel_finish", args=args)
            base.write_bytes(b"second")
            with self.assertRaisesRegex(ToolError, "layer file"):
                handles.resolve(**preview)
            self.assertEqual(self.run.call_count, 1)

    def test_delivery_fills_only_omitted_bounds_and_reuses_the_preview(self):
        folder = self.root / "spans"
        folder.mkdir(exist_ok=True)
        (folder / "parent.json").write_text(json.dumps(dict(first=5, end=27)))
        layer = dict(edited="parent", layer_video="new.mp4")
        result = self.invoke("tool_call", recipe="delivery", args=layer)
        self.run.assert_called_with("export_video", dict(layer, start=5, frames=22, dry_run=True))
        self.invoke("tool_call", **result["prepared"])
        self.run.assert_called_with("export_video", dict(layer, start=5, frames=22))
        self.invoke("tool_call", recipe="delivery", args=dict(layer, start=0, frames=8))
        self.run.assert_called_with("export_video", dict(layer, start=0, frames=8, dry_run=True))

    def test_reuse_alone_reads_and_empty_args_execute_the_enabled_owner(self):
        from freedirector.video_agent import Toolbox
        values = dict(edited="parent", start=2, frames=11)
        key = self.invoke("tool_call", recipe="delivery", args=values)["prepared"]["reuse"]
        self.run.reset_mock()
        self.assertFalse(self.invoke("tool_call", reuse=key)["executed"])
        with self.assertRaises(ToolError):
            self.invoke("tool_call", name="branch", reuse=key, args={})
        with self.assertRaises(ToolError):
            Toolbox(self.video.session, []).call("tool_call", dict(reuse=key, args={}))
        self.run.assert_not_called()
        self.invoke("tool_call", reuse=key, args={}, dry_run=True)
        self.run.assert_called_once_with("export_video", dict(values, dry_run=True))
        self.invoke("tool_call", reuse=key, args={})
        self.run.assert_called_with("export_video", values)

    def test_pixel_finish_pins_one_subject_without_retargeting_other_layers(self):
        layer = dict(original="parent", edited="new.mp4", base_video="prior.mp4", keep=["post"])
        subject = dict(take=["cloth"], take_edit=["red cloth"], at=[[.5, .25, .8]])
        self.invoke("tool_call", recipe="pixel_finish", args=dict(layer, **subject))
        self.run.assert_called_once_with("composite", dict(layer, subjects=[subject], keep_source="base_video",
                                                          dry_run=True))
        for extra in (dict(subjects=[subject]), dict(all=True), dict(take=[], take_edit=[])):
            with self.assertRaisesRegex(ToolError, "one subject"):
                self.invoke("tool_call", recipe="pixel_finish", args={**layer, **subject, **extra})
        self.assertEqual(self.run.call_count, 1)

    def test_one_lookup_checks_both_routes_against_enabled_tools(self):
        from freedirector.video_agent import Toolbox
        offered = [t for t in agent.harness_tools() if t["function"]["name"] == "frames"]
        box = Toolbox(self.video.session, offered)
        self.assertIn("frames", box.call("edit_recipe", dict(query="frames", raw=True)))
        self.assertNotIn("edit_region", box.call("edit_recipe", dict(query="edit_region", raw=True)))
        for args in (dict(name="edit_region"), dict(recipe="compose_edits"), dict(),
                     dict(recipe="check_story", name="edit_region")):
            with self.subTest(args=args), self.assertRaises(ToolError):
                box.call("tool_call", args)
        self.run.assert_not_called()

    def test_colour_layout_is_an_ordinary_prepared_branch_on_complete_groups(self):
        from freedirector.harness import client
        folder = self.root / "source"
        folder.mkdir()
        (folder / "record.json").write_text(json.dumps(dict(canvas=[320, 192, 73],
                                                           job=dict(kind="generate", id="source"))))
        movie(folder / "video.mp4", 320, 192)
        request = dict(source="source", id="sign_change", first=2, end=34, box=[.1, .1, .9, .9],
                       prompt="The sign has a blue stripe.", phrase="blue stripe",
                       path=[[2, 0, 0], [30, .05, -.05]],
                       layers=[dict(kind="rectangle", box=[.2, .35, .6, .6], degrees=15, rgb=[.1, .2, .7]),
                               dict(kind="ellipse", box=[.55, .25, .8, .7], inner=.5, rgb=[0, .6, .9])])
        with patch.object(client, "JOBS", str(self.root)), patch.object(client, "OUT", str(self.root / "out")):
            self.run.side_effect = lambda name, args: call(name, {k: v for k, v in args.items()
                                                                  if k != "dry_run"}, dry_run=True)
            reply = self.invoke("tool_call", name="branch", recipe="colour_layout", args=request, dry_run=True)
            self.assertEqual(self.run.call_count, 1)
            name, sent = self.run.call_args.args
            self.assertEqual((name, sent["start"], sent["dry_run"], sent["time"]), ("branch", 5, True, [5/24, 34/24]))
            self.assertEqual(sent["id"], "sign_change")
            self.assertEqual(sent["mask"]["shift_path"][-1], [30/24, -.05, .05])
            self.assertEqual([op["type"] for op in sent["state_ops"]], ["renoise", "renoise"])
            self.assertTrue(Path(reply["write_preview"]["sheet"]).is_file())
            self.assertEqual(reply["layout"]["first"], 5)
            self.run.side_effect = None
            self.invoke("tool_call", **reply["prepared"])
            self.assertEqual({"dry_run": False, **self.run.call_args.args[1]}, dict(sent, dry_run=False))

    def test_layout_rejects_empty_or_clipped_shapes_and_ambiguous_steering(self):
        from freedirector.video_agent.recipes import layout
        layer = dict(kind="ellipse", box=[.4, .4, .6, .6], rgb=[0, 0, 1])
        values = dict(source="source", first=0, end=22, layers=[layer], box=[.2, .2, .8, .8],
                      prompt="A blue mark.", phrase="blue mark")
        with patch("freedirector.harness.tools._canvas", return_value=[320, 192, 22]):
            for bad in (dict(box=[.2, .2, .4, .4]), dict(first=2, end=4), dict(start=0), dict(phrase="red"),
                        dict(layers=[dict(layer, rgb=[0, 10, 1])]), dict(layers=[dict(layer, inner=1)]),
                        dict(layers=[dict(layer, box=[.399, .399, .4, .4])]), dict(path=[[31, .2, 0]])):
                with self.subTest(bad=bad), self.assertRaises(ToolError):
                    layout.prepare(self.root, dict(values, **bad))

    def test_staggered_regions_reuse_one_timed_preview_and_measure_overlap_after_guards(self):
        from freedirector.harness import client
        folder = self.root / "source"
        folder.mkdir()
        (folder / "record.json").write_text(json.dumps(dict(canvas=[320, 192, 73],
                                                           job=dict(kind="generate", id="source"))))
        movie(folder / "video.mp4", 320, 192)
        self.run.side_effect = lambda name, args: call(name, {k: v for k, v in args.items()
                                                              if k != "dry_run"}, dry_run=True)
        target = "A green flag beside a blue stripe."
        guide = dict(source="source", first=2, end=34, box=[.55, .1, .9, .9],
                     prompt=target, phrase="blue stripe", id="single",
                     layers=[dict(kind="rectangle", box=[.6, .35, .8, .6], rgb=[.1, .2, .7])])
        with patch.object(client, "JOBS", str(self.root)), patch.object(client, "OUT", str(self.root / "out")):
            preview = self.invoke("tool_call", name="branch", recipe="colour_layout", args=guide, dry_run=True)
            saved = dict(name="sign", reuse=preview["prepared"]["reuse"])
            paint = dict(box=[0, .1, .7, .9], feather=0, protect=dict(box=[.45, 0, 1, 1]))
            key = self.video.handles.save("make_mask", "mask", dict(source="source", mask=paint))
            part = dict(name="flag", start=2, mask=dict(ref=key), phrase="green flag", first=2, end=34)
            request = dict(source="source", edits=[part, saved], prompt=target, id="joint")
            joint = self.invoke("tool_call", name="branch", recipe="staggered_edits", args=request, dry_run=True)
            self.assertEqual(joint["job"], "joint")
            self.assertEqual(joint["submit"]["start"], 2)
            self.assertTrue(joint["submit"]["keep_audio"])
            self.assertEqual([r["start"] for r in joint["render_regions"]], [2, 5])
            self.assertEqual(joint["render_regions"][0]["span"], [5, 34])
            flag, stripe = joint["render_regions"]
            self.assertTrue(0 < flag["peak_frame_share"] <= .45)
            self.assertEqual((flag["state_ops"], stripe["state_ops"]), ([], ["renoise"]))
            self.assertNotIn("shared_cells", joint)
            self.assertTrue(Path(joint["write_preview"]["sheet"]).is_file())
            sent = self.video.handles.resolve(**joint["prepared"])
            one, two = sent["edits"]
            self.assertEqual(one["mask"], paint)
            self.assertEqual(one["region_bias"], [dict(phrase="green flag")])
            original = self.video.handles.resolve(**preview["prepared"])
            for k in ("time", "mask", "state_ops", "region_bias", "start"):
                self.assertEqual(two[k], original[k])
            self.assertNotIn("id", two)
            self.assertEqual(part["mask"], {"ref": key})
            shared = dict(part, mask=dict(box=paint["box"], feather=0))
            request["edits"] = [shared, saved]
            overlap = self.invoke("tool_call", name="branch", recipe="staggered_edits", args=request, dry_run=True)
            self.assertEqual(overlap["shared_cells"]["names"], ["flag", "sign"])
            self.assertGreater(overlap["shared_cells"]["cells"], 0)
            self.assertTrue(Path(overlap["write_preview"]["sheet"]).is_file())
            with patch("freedirector.harness.verification.sheets.support", side_effect=ToolError("Damaged video")):
                partial = self.invoke("tool_call", name="branch", recipe="staggered_edits", args=request, dry_run=True)
            self.assertEqual(partial["shared_cells"], overlap["shared_cells"])
            self.assertEqual(partial["render_regions"], overlap["render_regions"])
            self.assertEqual(partial["preview_warning"], "Damaged video")
            probe = call("branch", dict(sent, stop=4), dry_run=True)
            self.assertEqual([r["pending"] for r in probe["render_regions"]], [False, True])

    def test_staggered_reuse_rejects_foreign_unsupported_and_missing_inputs(self):
        from freedirector.video_agent.recipes import staggered
        mask = dict(box=BOX)
        raw = dict(source="source", time=[0, 1], mask=mask, start=3)
        def prepare(part):
            return staggered.prepare(self.video, dict(source="source", prompt="A new flag.", edits=[part]))
        with patch("freedirector.harness.tools._canvas", return_value=[320, 192, 73]):
            timed = dict(name="flag", mask=mask, start=3)
            self.assertEqual(prepare(dict(timed, time=[.083, 1.417])), prepare(dict(timed, first=2, end=34)))
            for values in (dict(time=[0, 1], first=0), dict(time=[0]), dict(time=[1, 90]),
                           dict(time=[0, .001]), dict(time=[0, "one"]), dict(time=[0, float("nan")])):
                with self.assertRaises(ToolError):
                    prepare(dict(timed, **values))
            for values in [dict(raw, source="other"), dict(raw, extra=dict(seed=7)), dict(raw, stop=5),
                           dict(source="source", mask=mask, start=3)]:
                key = self.video.handles.save("branch", "preview", values)
                with self.assertRaises(ToolError):
                    prepare(dict(name="flag", reuse=key))
            for part in [None, {}, dict(name="flag"), dict(name="flag", reuse="bad", start=3),
                         dict(name="flag", mask=mask, first=0, end=15),
                         dict(name="flag", mask=mask, start=3, first=0, end=15, phrase="absent")]:
                with self.assertRaises(ToolError):
                    prepare(part)
            self.run.assert_not_called()
        self.run.assert_not_called()

    def test_staggered_reuse_rechecks_steering_against_a_changed_prompt(self):
        from freedirector.video_agent.recipes import staggered

        raw = dict(source="source", time=[0, 1], mask=dict(box=BOX), start=3, prompt="A blue stripe.")
        with patch("freedirector.harness.tools._canvas", return_value=[320, 192, 73]):
            for field in ("region_bias", "reweight"):
                settings = dict(phrase="blue stripe", **({"weight": 2} if field == "reweight" else {}))
                key = self.video.handles.save("branch", "preview", dict(raw, **{field: [settings]}))
                args = dict(source="source", edits=[dict(name="stripe", reuse=key)])
                for prompt, reason in [("A blue stripe and a BLUE STRIPE.", "repeated"), ("A sign.", "absent")]:
                    with self.assertRaisesRegex(ToolError, reason):
                        staggered.prepare(self.video, dict(args, prompt=prompt))
                got = staggered.prepare(self.video, dict(args, prompt="One blue stripe on the flag."))
                self.assertEqual(got["edits"][0][field], [settings])
        self.run.assert_not_called()

    def test_empty_preview_returns_the_schema_or_recipe_without_dispatch(self):
        self.assertNotIn("edit_region", self.video.controls)
        for name in ("place_reference", "edit_region", "hold_static"):
            contract = self.invoke("tool_call", name=name)
            self.assertEqual(contract["name"], name)
            self.assertCountEqual(contract["parameters"]["required"], TOOLS[name].parameters["required"])
            self.assertEqual(self.invoke("tool_call", name=name, args={}, dry_run=True), contract)
            self.assertEqual(self.invoke("tool_call", name=name, args={}), contract)
        ask = dict(name="edit_region", recipe="reference_identity")
        card = self.invoke("edit_recipe", query="reference_identity")
        self.assertEqual(self.invoke("tool_call", **ask, args={}, dry_run=True), card)
        self.assertEqual(self.invoke("tool_call", **ask), card)
        with self.assertRaises(ToolError):
            self.invoke("tool_call", **ask, args={}, dry_run=False)
        self.run.assert_not_called()

    def plan(self):
        return self.invoke("open_span", first=2, end=64, context="Sea mist.", scenes=[
            dict(shot=1, view="In profile.", before="A red sail.", after="A white sail.",
                 write=dict(box=BOX, phrase="white sail", protect=[0, 0, .1, .1])),
            dict(shot=2, before="A dark lamp.", after="A glowing lamp.", write=dict(box=BOX))])

    def test_shot_table_and_preview_preserve_clock_protection_and_reuse(self):
        result = self.plan()
        job = json.loads((self.root/"spans"/"dock.json").read_text())
        for prompt in [job["target"], job["arguments"]["prompt"]]:
            self.assertEqual(prompt.count("Sea mist."), 2)
            self.assertIn("In profile.", prompt)
        self.assertNotIn("white sail", job["arguments"]["prompt"])
        self.assertNotIn("red sail", job["target"])
        index = self.invoke("edit_recipe")["index"]
        self.assertIn("compose_edits", index["edit/compose"])
        leaf = self.invoke("edit_recipe", query="compose_edits")["recipes"]["compose_edits"]
        self.assertEqual(leaf["tool"], "edit_region")
        self.assertEqual(leaf["tool_call"], dict(recipe="compose_edits", args={}, dry_run=True))
        template = dict(leaf["tool_call"], args={"source": result["source"]})
        self.assertEqual(template, result["preview"])
        self.assertEqual(self.run.call_count, 1)
        self.run.return_value = dict(resolved=True, mode="compose")
        out = self.invoke("tool_call", **template)
        name, args = self.run.call_args.args
        self.assertEqual((name, args["mode"], args["boundary"], args["dry_run"]),
                         ("edit_region", "compose", "parent", True))
        self.assertEqual(args["prompt"], job["target"])
        self.assertEqual(args["cuts"], [36-result["offset"]])
        a, b = args["regions"]
        self.assertEqual(a["protect"]["box"], [0, 0, .1, .1])
        self.assertEqual((a["first"], a["end"], b["first"], b["end"]),
                         (result["first"], 36-result["offset"], 36-result["offset"], result["end"]))
        self.assertEqual(a["biases"], [{"phrase": "white sail"}])
        self.assertNotIn("biases", b)
        self.assertEqual(out["write_scope"]["regions"], [a["name"], b["name"]])
        self.assertEqual(self.run.call_count, 2)
        self.invoke("tool_call", **out["prepared"])
        self.assertEqual(self.run.call_args.args[1], {k: v for k, v in args.items() if k != "dry_run"})
        self.assertEqual(self.run.call_count, 3)

    def test_registered_differences_bind_the_donor_shot_and_preserve_entry_choices(self):
        plan = self.plan()
        self.video.inherit_target("dock", "detail")
        self.run.return_value = dict(resolved=True, mode="compose")
        guide = dict(job="detail", base="dock", box=BOX, shot=1, weights=[.2, .6, .8, .8, .6, .4, .2])
        args = dict(source="dock", shot=2, box=BOX, guides=[guide])
        for replacement in ({}, dict(entry=2), dict(variant="gentle")):
            self.invoke("tool_call", name="edit_region", recipe="attached_prop", dry_run=True,
                        args=dict(args, **replacement))
            sent = self.run.call_args.args[1]
            self.assertEqual((sent["first"], sent["end"]), (36-plan["offset"], plan["end"]))
            donor, = sent["regions"][0]["guides"]
            self.assertEqual(donor, dict(job="detail", base="dock", box=BOX, weights=guide["weights"],
                                         window=[plan["first"], 36-plan["offset"]]))
            self.assertEqual(sent.get("entry"), replacement.get("entry"))
        self.assertEqual(guide["shot"], 1)
        self.assertNotIn("window", guide)
        self.invoke("tool_call", name="edit_region", recipe="attached_prop", dry_run=True,
                    args=dict(source="dock", shot=2, box=BOX, variant="normal"))
        self.assertEqual(self.run.call_args.args[1]["entry"], 1)
        mixed = [dict(name="detail", box=BOX, guides=[guide]), dict(name="new", box=BOX)]
        self.invoke("tool_call", name="edit_region", recipe="attached_prop", dry_run=True,
                    args=dict(source="dock", shot=2, regions=mixed))
        self.assertEqual(self.run.call_args.args[1]["entry"], 1)
        for invalid in (dict(window=[0, 5]), dict(frames=[0]), dict(shot=3), dict(job="absent")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ToolError, "shot"):
                self.invoke("tool_call", name="edit_region", recipe="carry_across_shots", dry_run=True,
                            args=dict(args, guides=[dict(guide, **invalid)]))

    def test_optional_default_preview_and_single_shot_on_descendant(self):
        p = self.plan()
        self.video.inherit_target("dock", "child")
        self.run.return_value = {"resolved": True}
        for key, tool in [("emitter", "edit_region"), ("eye_performance", "edit_region"),
                          ("mouth_reaction", "place_reference")]:
            self.invoke("tool_call", name=tool, recipe=key, args=dict(source="child", shot=2, box=BOX))
            q = self.run.call_args.args[1]
            self.assertTrue(q["dry_run"])
            self.assertEqual((q["first"], q["end"], q["prompt"]), (36-p["offset"], p["end"], p["target"]))
        self.invoke("tool_call", name="edit_region", recipe="emitter", dry_run=True, args=dict(source="child", shot=2))
        part, = self.run.call_args.args[1]["regions"]
        self.assertEqual(part["box"], BOX)
        self.assertNotIn("biases", part)
        self.invoke("tool_call", name="edit_region", recipe="emitter", dry_run=False,
                    args=dict(source="child", shot=2, box=BOX, variant="gentle"))
        self.assertNotIn("entry", self.run.call_args.args[1])
        self.assertFalse(self.run.call_args.args[1].get("dry_run"))

    def film_grid(self):
        from tests.film.test_film_patch import Evidence
        grid = Evidence()
        self.addCleanup(grid.doCleanups)
        grid.setUp()
        plans = self.root / "spans"
        plans.mkdir(exist_ok=True)
        for job, first in (("root", 1), ("left", 9)):
            (plans / f"{job}.json").write_text(json.dumps(dict(
                target="A bright mark moves.", timeline=[dict(shot=1, first=first, end=first+8)])))

        def preview(name, args):
            self.assertTrue(args["dry_run"])
            return call(name, {k: v for k, v in args.items() if k != "dry_run"}, dry_run=True)

        self.run.side_effect = preview
        return grid

    def test_measured_regions_and_guards_compile_once_and_keep_the_exact_cells(self):
        import torch
        from freedirector.harness.rendering.placements import _save
        grid = self.film_grid()
        masks = self.video.handles
        cells = grid.mask.clone()
        cells[1:3] = True
        track = dict(source="root", first=1, end=9, mask=dict(latent_file=_save("mask", cells), feather=0))
        guard = dict(track, mask=dict(latent_file=_save("mask", grid.mask), feather=0))
        target = masks.save("make_mask", "track", track)
        foreground = masks.save("make_mask", "guard", guard)
        args = dict(source="root", track=target, guard=dict(ref=foreground), phrase="bright mark")
        for key in ("held_prop", "eye_performance", "replace_subject"):
            with self.subTest(key=key):
                result = self.invoke("tool_call", recipe=key, args=args)
                sent = masks.resolve(**result["prepared"])
                part = sent["regions"][0] if key == "held_prop" else sent
                self.assertEqual((sent["first"], sent["end"]), (1, 9))
                self.assertEqual(sent["protect"], guard["mask"])
                self.assertEqual(part["region"], track["mask"])
                self.assertNotIn("follow", part)
                self.assertTrue(torch.equal(torch.load(result["mask"]["latent_file"], weights_only=True),
                                            cells & ~grid.mask))
        self.assertEqual(self.run.call_count, 3)
        self.run.side_effect = None
        self.run.return_value = dict(status="submitted")
        self.run.reset_mock()
        self.invoke("tool_call", **result["prepared"])
        self.run.assert_called_once_with("edit_region", sent)

    def test_film_recipes_compile_on_real_parent_and_donor_groups(self):
        from freedirector.harness import client
        self.film_grid()
        anchors = [dict(frame=1, box=BOX), dict(frame=8, box=BOX)]
        observed = dict(video=client.video("left"), samples=[dict(t=9/24, boxes=[BOX + [.9]])])
        ref = dict(ref=self.video.handles.save("detect", "detail", observed))
        guide = dict(job="left", shot=1, box=ref)
        face = dict(box=BOX, anchors=anchors)
        cases = [
            ("mouth_reaction", 6, dict(face, reference="left", reference_frame=10, reference_box=BOX)),
            ("carry_detail", 5, dict(box=BOX, shift=[.1, 0], reference="left", reference_frame=9, reference_box=ref)),
            ("eye_performance", 4, dict(face, variant="gentle")),
            ("pose_gesture", 6, dict(face, references=[guide, dict(job="right", box=BOX)])),
            ("reference_identity", 4, dict(face, references=[guide], attenuate=dict(box=BOX))),
            ("attached_prop", 1, dict(face, biases=[dict(phrase="bright mark", inside=3)])),
            ("occlusion_reveal", 1, dict(face, protect=[0, 0, .1, .1])),
            ("hinged_link", 5, dict(boxes=[BOX]*8, guides=[dict(guide, sag=[0, 1])])),
            ("fine_detail", 6, dict(face, phrase="bright mark")),
            ("surface_repair", 7, dict(face, offsets=[[1, 0], [2, 0]], radius=16)),
            ("restore_span", 7, dict(box=BOX, donor="left")),
        ]
        for key, step, values in cases:
            with self.subTest(key=key):
                method = self.invoke("edit_recipe", query=key)["recipes"][key]
                request = dict(method["tool_call"], args=dict(source="root", shot=1, **values))
                result = self.invoke("tool_call", **request)
                self.assertTrue(result["resolved"])
                self.assertEqual((result["first"], result["end"], result["start"]), (1, 9, step))
                sent = self.video.handles.resolve(**result["prepared"])
                self.assertEqual(self.run.call_args.args, (method["tool"], dict(sent, dry_run=True)))
                if "references" in values:
                    self.assertEqual(result["references"][0]["groups"], [3, 4])
                if "offsets" in values:
                    self.assertEqual(sent["regions"][0]["kind"], "warp")
        self.assertEqual(self.run.call_count, len(cases))
        self.assertEqual(guide, dict(job="left", shot=1, box=ref))
        self.assertEqual(len(anchors), 2)

    def test_independent_track_intervals_and_crossing_guard(self):
        masks = self.video.handles
        def save(kind, first, end, job="src", feather=0):
            spec = dict(latent_file=f"{kind}-{first}.pt", feather=feather)
            return masks.save("make_mask", kind, dict(source=job, first=first, end=end, mask=spec))

        early, late = save("track", 3, 12), save("track", 15, 25)
        guard = save("guard", 14, 27)
        args = dict(source="src", prompt="A light appears.")
        regions = [dict(track=dict(ref=early)), dict(track=late, guard=guard)]
        self.invoke("tool_call", recipe="occlusion_reveal", args=dict(args, regions=regions))
        sent = self.run.call_args.args[1]
        self.assertEqual((sent["first"], sent["end"]), (3, 25))
        self.assertEqual([(p["first"], p["end"]) for p in sent["regions"]], [(3, 12), (15, 25)])
        self.assertEqual(sent["regions"][1]["protect"], masks.read(guard)["value"]["mask"])
        self.assertEqual(regions[1], dict(track=late, guard=guard))
        self.invoke("tool_call", recipe="carry_detail", args=dict(args, first=15, end=22, guard=guard, box=BOX))
        self.assertEqual(self.run.call_args.args[1]["protect"], sent["regions"][1]["protect"])
        self.run.reset_mock()
        for bad, issue in [
            (dict(track=early, guard=guard), "guard"), (dict(track=early, end=13), "track"),
            (dict(track=guard), "track"), (dict(track=late, region=dict(box=BOX)), "region"),
            (dict(track=late, guard=guard, protect=BOX), "protect"),
            (dict(track=save("track", 3, 12, job="other")), "other"),
            (dict(track=save("track", 3, 12, feather=1)), "feather"),
        ]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ToolError, issue):
                self.invoke("tool_call", recipe="held_prop", args=dict(args, **bad))
        self.run.assert_not_called()

    def test_film_options_report_the_relevant_fix_before_dispatch(self):
        base = dict(source="src", prompt="A mark.", first=2, end=19, box=BOX)
        a = dict(frame=18, box=BOX)
        guide = dict(job="other")
        for key, problem, issue in [
            ("carry_detail", dict(anchors=[a]), "anchors"),
            ("mouth_reaction", dict(shift=[0, 0]), "shift"),
            ("mouth_reaction", dict(anchors=[dict(a, frame=19)]), "ending at frame 18"),
            ("mouth_reaction", dict(reference="../other"), "reference"),
            ("held_prop", dict(anchors=[a, a]), "increasing"),
            ("eye_performance", dict(phrase="absent"), "absent"),
            ("eye_performance", dict(entry=3), "entry"),
            ("pose_gesture", dict(references=[guide]), "two references"),
            ("pose_gesture", dict(references=[guide, dict(guide, weight=.4)]), "weight"),
            ("pose_gesture", dict(references=[dict(guide, window=[10, 8]), guide]), "window"),
            ("reference_identity", dict(donor="other"), "attenuate"),
            ("reference_identity", dict(attenuate=dict(box=BOX), donor="other", references=[guide]), "donor"),
            ("restore_span", {}, "donor"),
            ("restore_span", dict(donor="prev", variant="gentle"), "variant"),
            ("replace_subject", dict(box=None, region=dict(box=BOX), variant="wide"), "box"),
        ]:
            with self.subTest(key=key, problem=problem), self.assertRaisesRegex(ToolError, issue):
                self.invoke("tool_call", recipe=key, args=dict(base, **problem))
        self.run.assert_not_called()

    def test_preserve_local_donor_in_raw_and_recipe_composition(self):
        plan = self.plan()
        self.run.return_value = dict(resolved=True, mode="compose")
        guides = [dict(job="detail", box=[.1, .2, .3, .4], weight=.7)]
        parts = [dict(name="mark", box=BOX, guides=guides, phrase="white sail"),
                 dict(name="rigging", box=[.7, .3, .8, .8])]
        regions = [dict(name="mark", kind="guide", box=BOX, guides=guides, biases=[dict(phrase="white sail")]),
                   dict(parts[1], kind="redraw")]
        raw = dict(source="dock", first=2, end=30, mode="compose", prompt=plan["target"], regions=regions)
        self.invoke("tool_call", name="edit_region", dry_run=True, args=raw)
        name, args = self.run.call_args.args
        self.assertEqual(name, "edit_region")
        self.assertIsNone(registry.misfit(name, {k: v for k, v in args.items() if k != "dry_run"},
                                          TOOLS[name].parameters))
        self.assertEqual(args["regions"], regions)
        for params in (dict(box=BOX, guides=guides), dict(regions=parts)):
            self.invoke("tool_call", name="edit_region", recipe="compose_edits", dry_run=True,
                        args=dict(source="dock", shot=1, **params))
            expanded = self.run.call_args.args[1]["regions"]
            self.assertEqual((expanded[0]["kind"], expanded[0]["guides"]), ("guide", guides))
            if "regions" in params:
                self.assertEqual(expanded, regions)
        self.assertNotIn("kind", parts[0])
        self.run.reset_mock()
        with self.assertRaisesRegex(ToolError, "missing 'kind'"):
            self.invoke("tool_call", name="edit_region", dry_run=True, args=dict(raw, regions=[parts[1]]))
        with self.assertRaisesRegex(ToolError, "donor crop"):
            self.invoke("tool_call", name="edit_region", dry_run=True, args=dict(raw, reference="detail"))
        with self.assertRaisesRegex(ToolError, "entry or variant"):
            self.invoke("tool_call", name="edit_region", dry_run=True, args=dict(raw, entry=2, variant="gentle"))
        for choice in (dict(variant="tight", entry=3), dict(variant="tight")):
            with self.assertRaisesRegex(ToolError, "Omit variant.*box and anchors"):
                self.invoke("tool_call", name="edit_region", dry_run=True, args=dict(raw, **choice))
        for size in ("tight", "wide"):
            with self.assertRaisesRegex(ToolError, "Omit variant.*box and anchors"):
                call("edit_region", dict(source="dock", mode="compose", prompt="A flag.", first=0, end=30,
                                        regions=[dict(name="flag", kind="redraw", box=BOX)], variant=size),
                     dry_run=True)
        for params in (dict(regions=parts, references=guides),
                       dict(regions=[dict(parts[0], kind="redraw")])):
            with self.assertRaisesRegex(ToolError, "donor crop"):
                self.invoke("tool_call", name="edit_region", recipe="compose_edits", dry_run=True,
                            args=dict(source="dock", shot=1, **params))
        self.run.assert_not_called()

    def test_compact_preview_retains_check_and_geometry_and_read_only_details(self):
        p = self.plan()
        part = dict(name="panel", first=2, end=30, targets=[BOX]*40, groups=list(range(40)),
                    counts=[21]*39+[5], mask="path.pt", cells=824)
        self.run.return_value = dict(mode="compose", resolved=True, regions=[part], issues=["edge"])
        result = self.video.call("tool_call", p["preview"])
        self.assertEqual(result["issues"], ["edge"])
        self.assertEqual(result["regions"][0]["min_cells"], 5)
        read = result["read_full_preview"]
        self.assertEqual(self.video.call("tool_call", read)["value"]["regions"][0], part)
        with self.assertRaises(ToolError):
            self.video.call("tool_call", dict(read, args={}))
        self.assertEqual(self.run.call_count, 2)

    def test_layers_use_exclusive_seconds_and_detection_inclusive_seconds(self):
        p = self.plan()
        self.run.return_value = {}
        for key, camera in [("keyframe_fill", "keys"), ("flow_fill", "track"), ("flow_drift", "track")]:
            self.invoke("tool_call", name="layer_remove", recipe=key, dry_run=True,
                        args=dict(source="dock", shot=1, query="mast"))
            q = self.run.call_args.args[1]
            self.assertEqual(q["camera"], camera)
            if key == "flow_drift":
                self.assertTrue(q["aligned"])
            self.assertEqual(q["shots"], [[p["first"]/24, (36-p["offset"])/24]])
            self.assertTrue(q["dry_run"])
        self.invoke("tool_call", name="detect", recipe="shot_subject", dry_run=False,
                    args=dict(video="dock", shot=1, query="mast"))
        self.assertEqual(self.run.call_args.args[1]["time"], [p["first"]/24, (35-p["offset"])/24])

    def test_layer_recipe_accepts_job_frames_and_splits_at_known_cuts(self):
        p = self.plan()
        self.run.return_value = {}
        first, end = p["first"]+1, p["end"]-1
        cut = 36-p["offset"]
        q = dict(source="dock", query="sail", rgb=[1, .2, .1])
        def tint(**extras):
            self.invoke("tool_call", name="draft_tint", recipe="tint_preview", dry_run=True, args=dict(q, **extras))
            return self.run.call_args.args[1]["shots"]
        self.assertEqual(tint(first=first, end=end), [[first/24, cut/24], [cut/24, end/24]])
        self.assertEqual(tint(shot=1, first=first), [[first/24, cut/24]])
        self.run.reset_mock()
        with self.assertRaisesRegex(ToolError, "shot"):
            tint(shot=1, end=end)
        with self.assertRaisesRegex(ToolError, "first/end"):
            tint(first=first)
        for wrong in ([1], [[first, end]], [[0, 0]], [[1, 0]], [[0, float("inf")]], [[float("nan"), 1]]):
            with self.assertRaisesRegex(ToolError, "seconds"):
                self.invoke("tool_call", name="draft_tint", args=dict(q, shots=wrong))
        self.run.assert_not_called()

    def test_layer_checks_use_the_job_grid_even_without_a_saved_import(self):
        folder = self.root / "spans"
        folder.mkdir(exist_ok=True)
        (folder / "dock.json").write_text(json.dumps(dict(end=30)))
        with patch("freedirector.harness.client.record", return_value=dict(canvas=[480, 288, 39])):
            layers.check_shots(self.root, "dock", [[0, 39/24]])
            with self.assertRaisesRegex(ToolError, "39/24"):
                layers.check_shots(self.root, "dock", [[0, 40/24]])

    def test_layer_chains_and_composite_check_shot_units_on_the_original(self):
        self.plan()
        self.run.reset_mock()
        for name in ("remove_by_layers", "remove_by_repair", "restyle_by_draft", "restyle_by_repair", "composite"):
            job = "original" if name == "composite" else "source"
            with self.subTest(name=name), self.assertRaisesRegex(ToolError, "known range"):
                self.invoke("tool_call", name=name, args={job: "dock", "shots": [[0, 96]]})
        self.run.assert_not_called()

    def test_restyle_reports_all_mistakes_and_shot_binding_preserves_point_seconds(self):
        p = self.plan()
        self.run.reset_mock()
        self.run.return_value = {}
        args = dict(source="dock", query="coat", prompt="A pale wool coat.", phrase="pale coat",
                    shots=[[0, 96]], at=[.25, .5])
        with self.assertRaisesRegex(ToolError, r"known range.*at=\[\[x,y,seconds\]\].*phrase"):
            self.invoke("tool_call", name="restyle_by_repair", args=args)
        self.run.assert_not_called()
        point = [[.25, .5, p["first"] / 24]]
        args.pop("shots")
        self.invoke("tool_call", name="restyle_by_repair", recipe="tracked_restyle", dry_run=True,
                    args=dict(args, phrase="pale wool coat", shot=1, at=point))
        bound = self.run.call_args.args[1]
        self.assertEqual(bound["shots"], [[p["first"]/24, (36-p["offset"])/24]])
        self.assertEqual(bound["at"], point)
        self.assertTrue(bound["dry_run"])

    def test_subject_shows_existing_marks_and_preserves_ambiguous_and_missing_detections(self):
        self.plan()
        self.video.session.allowed = {"detect", "view_image"}
        samples = [dict(t=i/24, count=n, boxes=[[.1, .2, .3, .4, .6]]*n)
                   for i, n in enumerate([1, 0, 1, 2, 1, 1, 1, 1, 1, 1, 1])]
        raw = dict(frames="marks.png", samples=samples)
        self.run.reset_mock()
        self.run.side_effect = [raw, dict(shown="marks.png")]
        query = dict(name="detect", recipe="shot_subject", args=dict(video="dock", shot=1, query="mast"))
        out = self.invoke("tool_call", **query, dry_run=False)
        self.assertEqual(out["attached"], 1)
        self.run.assert_called_with("view_image", {"path": "marks.png"})
        self.assertIn("Multiple", out["selection"])
        self.assertIn("Missing", out["selection"])
        self.assertEqual(out["samples"], [samples[i] for i in (0, 1, 2, 3, 4, 6, 8, 10)])
        read = out["read_full_detection"]
        self.assertEqual(self.invoke("tool_call", **read)["value"], raw)
        with self.assertRaises(ToolError):
            self.invoke("tool_call", **read, args={})
        self.assertEqual(self.run.call_count, 2)
        self.video.session.allowed.remove("view_image")
        self.run.side_effect = [raw, dict(dry_run=True), dict(error="unavailable")]
        full = self.invoke("tool_call", **query, full=True, dry_run=False)
        self.assertEqual((full["attached"], full["samples"]), (0, samples))
        self.assertNotIn("read_full_detection", full)
        self.assertEqual(self.invoke("tool_call", **query, dry_run=True), {"dry_run": True})
        self.assertEqual(self.invoke("tool_call", **query, dry_run=False), {"error": "unavailable"})
        self.assertEqual(self.run.call_count, 5)

    def test_refuse_unavailable_keys_and_invalid_or_ambiguous_inputs_before_dispatch(self):
        self.plan()
        self.run.reset_mock()
        for key, overrides in [("emitter", dict(shot=3)), ("emitter", dict(shot=1, phrase="Sea mist.", box=BOX)),
                               ("flow_fill", {}), ("latent_remove", {}), ("emitter", dict(shot=1, end=70)),
                               ("eye_performance", dict(dry_run=False)), ("emitter", dict(shot=1, mode="fix"))]:
            with self.assertRaises(ToolError):
                self.invoke("tool_call", name="edit_region", recipe=key, dry_run=True,
                            args=dict(source="dock", **overrides))
        self.run.assert_not_called()

    def test_native_appearance_changes_only_requested_words_and_keeps_mask_controls(self):
        from freedirector.harness import client
        planner = recipes.Planner(TOOLS, native=True)
        card = planner.cards["latent_appearance"]
        self.assertNotIn(card.key, self.video.planner.cards)
        source = "A tired musician wears a red hat.\nThe red hat blows away. The red boat stays."
        given = dict(source="saved", query="hat", before="red hat", phrase="blue hat", time=[0, 2],
                     protect=["face"], at=[[.1, .4, .7]], strength=.3, rgb=[0, 0, 1])
        with patch.object(client, "prompt_of", return_value=source):
            args = recipes.bind.expand(card, dict(given, replace_all=True), self.root)
            self.assertEqual(args["prompt"], source.replace("red hat", "blue hat"))
            self.assertEqual(args["strength"], .3)
            edit, = args["edits"]
            self.assertEqual(edit["kind"], "look")
            for key in ("phrase", "rgb", "query", "time", "protect", "at"):
                self.assertEqual(edit[key], given[key])
            only = recipes.bind.expand(card, dict(given, before="a red hat", phrase="a blue hat"), self.root)
            self.assertIn("The red hat blows", only["prompt"])
            for bad in ({}, dict(before="red ha"), dict(before="hat!"), dict(replace_all="yes"),
                        dict(phrase="red hat"), dict(prompt="A substitute prompt."), dict(source="../other")):
                with self.assertRaises(ToolError):
                    recipes.bind.expand(card, dict(given, **bad), self.root)
        self.assertNotIn("prompt", given)

    def test_native_preview_can_be_reused_with_the_exact_prompt(self):
        from freedirector.harness import client
        from freedirector.video_agent import Take
        session = SimpleNamespace(dir=str(self.root), a=SimpleNamespace(take="saved", dry_run_only=False),
                                  run_tool=self.run)
        record = dict(job=dict(kind="generate", id="saved", prompt="A red scarf. A brown coat."))
        with patch.object(client, "record", return_value=record):
            take = Take(session, agent.fn, agent.harness_tools())
            args = dict(source="saved", query="scarf", time=[0, 1], before="red scarf", phrase="blue scarf")
            self.run.return_value = dict(dry_run=True)
            leaf = take.call("edit_recipe", {"query": "latent_appearance"})["recipes"]["latent_appearance"]
            self.assertEqual(leaf["tool"], "flowedit")
            self.assertEqual(leaf["tool_call"], dict(recipe="latent_appearance", args={}, dry_run=True))
            result = take.call("tool_call", dict(leaf["tool_call"], args=args))
        self.run.assert_called_once()
        tool, values = self.run.call_args.args
        self.assertEqual(tool, "flowedit")
        self.assertEqual(values["prompt"], "A blue scarf. A brown coat.")
        self.assertTrue(values.pop("dry_run"))
        take.call("tool_call", result["prepared"])
        self.run.assert_called_with("flowedit", values)

    def test_native_uses_clean_trajectory_route_only(self):
        card = recipes.Planner(TOOLS, native=True).cards["latent_remove"]
        args = recipes.bind.expand(card, dict(source="generated", mask={"box": BOX}), self.root)
        self.assertEqual(args["state_ops"], [dict(type="remove", fill="auto", mask={"box": BOX})])
        self.assertNotIn(card.key, self.video.planner.cards)

    def test_common_binding_errors_fail_early_with_actionable_feedback(self):
        # 1. Invalid select color word on tint_preview
        with self.assertRaisesRegex(ToolError, "is not one of.*dominant.*all"):
            self.invoke("tool_call", recipe="tint_preview",
                        args=dict(source="parent", query="coat", rgb=[0.1, 0.2, 0.8], select="red"))
        # 2. Scalar string where composite expects an array of strings
        with self.assertRaisesRegex(ToolError, r"expected array, got str \(wrap in a list: \['old swan'\]\)"):
            self.invoke("tool_call", recipe="pixel_finish",
                        args=dict(original="parent", edited="new.mp4", take="old swan", take_edit=["new swan"]))
        # 3. Combining recipe with reuse points to exact tool_call(reuse=..., args={})
        self.run.return_value = dict(dry_run=True)
        prev = self.invoke("tool_call", recipe="tint_preview",
                           args=dict(source="parent", query="coat", rgb=[0.1, 0.2, 0.8]))
        handle = prev["prepared"]["reuse"]
        with self.assertRaisesRegex(ToolError, f"tool_call\\(reuse={handle!r}, args=\\{{\\}}\\)"):
            self.invoke("tool_call", recipe="tint_preview", reuse=handle, args={})
        # 4. Raw .mp4 path passed to a S.JOB field fails on dry_run preview instead of waiting for execution
        with self.assertRaisesRegex(ToolError, "expects a job ID.*not a video file path"):
            self.invoke("tool_call", recipe="tint_preview",
                        args=dict(source="/tmp/rendered.mp4", query="coat", rgb=[0.1, 0.2, 0.8]))

    def test_survey_is_read_only_and_keeps_candidate_cuts_advisory(self):
        self.run.return_value = {"sheet": "key.png"}
        result = self.invoke("tool_call", name="frames", recipe="shot_survey", dry_run=False, args=dict(shots=[1, 2]))
        self.assertEqual(self.run.call_count, 1)
        first, last = result["shots"]
        self.assertEqual((first["end"], last["first"], last["end"]), (36, 36, 72))
        self.assertNotEqual(last.get("peak"), 36)
        self.assertIn(35, result["sheets"][0]["source_frames"])
        self.assertIn(36, result["sheets"][0]["source_frames"])
        p = source.plan(self.video.path, self.video.info, 2, 69, [dict(first=2, before="A flash.")], "Rain", "None")
        self.assertEqual(len(p["timeline"]), 1)

    def test_endpoints_at_other_frame_rates_and_local_motion(self):
        diff = np.zeros((18, 32))
        diff[5:9, 8:16] = 110
        box = survey.motion_box(diff)
        self.assertAlmostEqual(box[0], .25)
        self.assertIsNone(survey.motion_box(diff+90))
        t = survey.timeline([i/30 for i in range(31)], [0]*15+[12]+[0]*15, [box]*31, [])
        self.assertEqual((t[0]["peak"], t[0]["native"]), (12, [0, 15, 30]))
        self.assertEqual(survey.sample(t, [1])[1:], ([0, 12, 24], [0, .5, 1]))
        self.assertEqual(t[0]["motion_box"], box)
        # Native 30 fps must show the frame already on screen, never the next one.
        t = survey.timeline([i/30 for i in range(31)], [0]*30+[1], [None]*31, [3])
        self.assertEqual(t[1]["native"][0], 3)

    def test_dim_cut_survives_but_a_one_frame_flash_is_not_two_shots(self):
        left = np.zeros((18, 32), dtype=np.float32)
        left[:, :16] = 14
        right = 14-left
        frames = np.stack([left]*8+[left+130]+[left]*10+[right]*8)
        levels = [0.] + np.abs(np.diff(frames, axis=0)).mean(axis=(1,2)).tolist()
        self.assertEqual(survey.candidates([i/24 for i in range(len(frames))], levels, frames), [19])

    def test_shared_black_margins_do_not_hide_a_cut_or_create_one_during_a_flash(self):
        left = np.full((10, 24), 80, np.float32)
        left[:, :12] += 25
        right = left[:, ::-1]
        sequence = np.stack([left]*8 + [left+80] + [left]*10 + [right]*8)
        times = [i/24 for i in range(len(sequence))]
        for pads in [((4, 4), (0, 0)), ((0, 0), (5, 5)), ((0, 0), (0, 0))]:
            frames = np.pad(sequence, ((0, 0), *pads))
            levels = [0.] + np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2)).tolist()
            self.assertEqual(survey.candidates(times, levels, frames), [19])
        with self.assertRaisesRegex(ValueError, "keep first"):
            source.plan(None, dict(frames=27, survey=[dict(first=0, end=27)]), 0, 27,
                        [dict(first=0), dict(first=19, shot=2)], "", "")

    def test_contradictory_at_and_keep_rejected_before_dispatch_in_recipes_and_direct_calls(self):
        p = self.plan()
        self.run.reset_mock()
        self.run.return_value = {"dry_run": True}
        t = p["first"] / 24
        exact = dict(source="dock", query="coat", at=[[0.3, 0.5, t]], keep=[[0.3, 0.5, t]])
        int_float = dict(source="dock", query="coat", at=[[0.3, 0.5, 0]], keep=[[0.3, 0.5, 0.0]])
        multi = dict(source="dock", query="coat",
                     at=[[0.1, 0.2, t], [0.3, 0.5, t]],
                     keep=[[0.8, 0.5, t], [0.3, 0.5, t]])
        # Recipe previews & execution refused before dispatch.
        for key in ("instance_removal", "visible_background", "cast_shadow", "unknown_background"):
            for case in (exact, int_float, multi):
                for dry in (True, False):
                    with self.subTest(recipe=key, dry=dry, at=case["at"]), \
                            self.assertRaisesRegex(ToolError, r"`at`.*`keep`.*different instance"):
                        self.invoke("tool_call", recipe=key, dry_run=dry, args=dict(case, shot=1))
        # Direct raw tool calls refused before dispatch (both dry_run=True and False).
        for tool in ("layer_remove", "cast", "remove_by_layers"):
            for case in (exact, multi):
                for dry in (True, False):
                    with self.subTest(tool=tool, dry=dry), \
                            self.assertRaisesRegex(ToolError, r"`at`.*`keep`"):
                        self.invoke("tool_call", name=tool, dry_run=dry, args=case)
        # Nested dry_run inside args remains rejected as today.
        with self.assertRaisesRegex(ToolError, "outside args"):
            self.invoke("tool_call", recipe="instance_removal",
                        args=dict(source="dock", query="coat", shot=1, dry_run=True))
        self.run.assert_not_called()

        # Legal variants preview cleanly and preserve protection/points untouched:
        # near, same rounded frame with different float t (no quantization), same xy/different t, distinct keep.
        legal = [
            ([[0.3, 0.5, 0.25]], [[0.301, 0.5, 0.25]]),
            ([[0.3, 0.5, 0.25]], [[0.3, 0.5, 0.251]]),
            ([[0.3, 0.5, 0.25]], [[0.3, 0.5, 0.5]]),
            ([[0.3, 0.5, 0.25]], [[0.8, 0.5, 0.25]]),
        ]
        for at, keep in legal:
            with self.subTest(at=at, keep=keep):
                self.invoke("tool_call", recipe="instance_removal", dry_run=True,
                            args=dict(source="dock", query="coat", shot=1, at=at, keep=keep, protect=["post"]))
                sent = self.run.call_args.args[1]
                self.assertEqual((sent["at"], sent["keep"], sent["protect"], sent["dry_run"]),
                                 (at, keep, ["post"], True))

    def test_tint_preview_invalid_pin_creates_no_handle_for_raw_or_recipe(self):
        p = self.plan()
        self.run.reset_mock()
        self.run.return_value = {"dry_run": True, "out": str(self.root / "tint.mp4")}
        handles_file = self.root / "handles.json"
        before_text = handles_file.read_text() if handles_file.is_file() else None

        # Exclusive end & rounding-to-end pins fail on both raw draft_tint and Recipe tint_preview.
        for bad_t in (1.0, 23.6 / 24, 1.5):
            with self.subTest(recipe_t=bad_t), \
                    self.assertRaisesRegex(ToolError, "must be inside exactly one selected shot"):
                self.invoke("tool_call", recipe="tint_preview", dry_run=True,
                            args=dict(source="dock", query="sail", rgb=[1, 0, 0],
                                      first=0, end=24, at=[[0.5, 0.5, bad_t]]))
            with self.subTest(raw_t=bad_t), \
                    self.assertRaisesRegex(ToolError, "must be inside exactly one selected shot"):
                self.invoke("tool_call", name="draft_tint", dry_run=True,
                            args=dict(source="dock", query="sail", rgb=[1, 0, 0],
                                      shots=[[0.0, 1.0]], at=[[0.5, 0.5, bad_t]]))
        self.run.assert_not_called()
        after_text = handles_file.read_text() if handles_file.is_file() else None
        self.assertEqual(before_text, after_text)

        # Valid rounded-inside pin succeeds on both raw and Recipe preview.
        res = self.invoke("tool_call", recipe="tint_preview", dry_run=True,
                          args=dict(source="dock", query="sail", rgb=[1, 0, 0],
                                    first=0, end=24, at=[[0.5, 0.5, 23.4 / 24]]))
        self.assertIn("prepared", res)
        self.run.assert_called_once()

    def test_edit_region_interval_bounds_use_authoritative_canvas_and_preserve_story_preroll_context_tail_and_unresolved(self):
        from unittest.mock import patch
        from freedirector.harness import client

        spans = self.root / "spans"
        spans.mkdir(exist_ok=True)
        # Authoritative open_span file: working canvas is 39 frames; story selected range is [10, 30) with preroll [0, 10),
        # context [30, 35) and tail [35, 39).
        (spans / "span39.json").write_text(json.dumps(dict(
            arguments=dict(frames=39, width=960, height=544),
            target="A red sail.",
            first=10, end=30, offset=0, tail_frames=4,
            timeline=[dict(shot=1, first=10, end=30)],
        )))
        # Inherited/story-only span (NO arguments.frames): story range [10, 30) is NOT the working canvas.
        (spans / "child_story.json").write_text(json.dumps(dict(
            target="A red sail.",
            first=10, end=30,
            timeline=[dict(shot=1, first=10, end=30)],
        )))
        self.run.reset_mock()
        self.run.return_value = dict(resolved=False, source="span39", mode="fix", renders=1, first=0, end=39, limbs=[])

        with patch.object(client, "record", return_value=None):
            # Overruns against authoritative span39 (39f) are refused on raw, compose region, and Recipe paths.
            for label, call_args in [
                ("raw_end_overrun", dict(name="edit_region", dry_run=True, args=dict(
                    source="span39", mode="fix", prompt="A red sail.", first=0, end=40, box=BOX))),
                ("raw_first_at_len", dict(name="edit_region", dry_run=True, args=dict(
                    source="span39", mode="fix", prompt="A red sail.", first=39, box=BOX))),
                ("raw_compose_region_overrun", dict(name="edit_region", dry_run=True, args=dict(
                    source="span39", mode="compose", prompt="A red sail.", first=0, end=39,
                    regions=[dict(name="sail", kind="redraw", box=BOX, first=10, end=40)]))),
                ("recipe_fix_overrun", dict(recipe="eye_performance", dry_run=True, args=dict(
                    source="span39", first=0, end=40, box=BOX))),
                ("recipe_compose_overrun", dict(recipe="compose_edits", dry_run=True, args=dict(
                    source="span39", first=0, end=40, box=BOX))),
                ("recipe_compose_region_overrun", dict(recipe="compose_edits", dry_run=True, args=dict(
                    source="span39", first=0, end=39,
                    regions=[dict(name="sail", box=BOX, first=10, end=40)]))),
            ]:
                with self.subTest(overrun=label), self.assertRaisesRegex(ToolError, "exceeds working canvas length 39"):
                    self.invoke("tool_call", **call_args)
            self.run.assert_not_called()

            # Preroll [0, 10), context [30, 35), tail [35, 39), and endpoint == canvas length (39) are preserved!
            for label, span_args in [
                ("preroll", dict(first=0, end=10)),
                ("context", dict(first=30, end=35)),
                ("tail", dict(first=35, end=39)),
                ("endpoint_eq_len", dict(first=0, end=39)),
            ]:
                with self.subTest(allowed=label):
                    self.invoke("tool_call", name="edit_region", dry_run=True,
                                args=dict(source="span39", mode="fix", prompt="A red sail.", box=BOX, **span_args))
                    self.invoke("tool_call", recipe="compose_edits", dry_run=True,
                                args=dict(source="span39", box=BOX, **span_args))

            # Reuse handle override past 39 is also refused before dispatch.
            ok = self.invoke("tool_call", name="edit_region", dry_run=True,
                             args=dict(source="span39", mode="fix", prompt="A red sail.", first=0, end=22, box=BOX))
            key = ok["prepared"]["reuse"]
            self.run.reset_mock()
            with self.assertRaisesRegex(ToolError, "exceeds working canvas length 39"):
                self.invoke("tool_call", name="edit_region", reuse=key, dry_run=True, args=dict(end=40))
            self.run.assert_not_called()

            # Story-only span (child_story) with no actual job record MUST NOT treat story range [10, 30) as canvas;
            # preserves explicitly unresolved preview even beyond 30.
            self.run.return_value = dict(resolved=False, source="child_story", mode="fix", renders=1,
                                         first=0, end=50, limbs=[])
            res_raw = self.invoke("tool_call", name="edit_region", dry_run=True, args=dict(
                source="child_story", mode="fix", prompt="A red sail.", first=0, end=50, box=BOX))
            self.assertFalse(res_raw["resolved"])
            res_rec = self.invoke("tool_call", recipe="compose_edits", dry_run=True, args=dict(
                source="child_story", first=0, end=50, box=BOX))
            self.assertFalse(res_rec["resolved"])

        # When the actual job record supplies canvas=[960, 544, 39] for child_story, it overrides missing span args:
        # [0, 39) (exceeding story end 30) succeeds, while [0, 40) is refused on raw and Recipe paths.
        self.run.reset_mock()
        with patch.object(client, "record", side_effect=lambda j: dict(canvas=[960, 544, 39]) if j == "child_story" else None):
            with self.assertRaisesRegex(ToolError, "exceeds working canvas length 39"):
                self.invoke("tool_call", name="edit_region", dry_run=True, args=dict(
                    source="child_story", mode="fix", prompt="A red sail.", first=0, end=40, box=BOX))
            with self.assertRaisesRegex(ToolError, "exceeds working canvas length 39"):
                self.invoke("tool_call", recipe="compose_edits", dry_run=True, args=dict(
                    source="child_story", first=0, end=40, box=BOX))
            self.run.assert_not_called()
            self.invoke("tool_call", name="edit_region", dry_run=True, args=dict(
                source="child_story", mode="fix", prompt="A red sail.", first=0, end=39, box=BOX))
            self.invoke("tool_call", recipe="compose_edits", dry_run=True, args=dict(
                source="child_story", first=0, end=39, box=BOX))
            self.assertEqual(self.run.call_count, 2)
