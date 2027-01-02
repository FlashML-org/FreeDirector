# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Integration tests of the video entry point without a provider, diffusion job or external assets."""
import importlib.util
import json
import shutil
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

from freedirector import agent
from freedirector.film import soundtrack
from freedirector.harness import TOOLS
from freedirector.harness.jobs import NATIVE_TRAJECTORY_TOOLS
from freedirector.video_agent import catalog
from freedirector.video_agent.session import source
from freedirector.video_agent.recipes import Planner


class Discovery(unittest.TestCase):
    def setUp(self):
        self.file = Planner(TOOLS, file=True)

    def test_search_ranks_only_session_recipes(self):
        self.assertEqual(self.file.match("怎么用lift_contact处理移动主体")[0].key, "lift_contact")
        self.assertIn("shot_survey", catalog.search(self.file, "keyframes")["frames"])
        imported = Planner(TOOLS, file=False)
        found = catalog.search(imported, "keyframes")
        self.assertNotIn("frames", found)
        self.assertIn("keyframe_fill", found["layer_remove"])
        query = "shot survey check story check shift check clearance"
        found = catalog.search(imported, query)
        for key in ("check_story", "check_shift", "check_clearance"):
            self.assertIn(key, found["frames"])
        self.assertNotIn("shot_survey", found["frames"])
        exact = catalog.search(imported, "hold_static")
        self.assertEqual(exact["hold_static"], catalog.summary("hold_static"))

        unknown = Planner(TOOLS, native=None)
        self.assertFalse(catalog.search(unknown, "keyframes"))
        found = catalog.search(unknown, "remove")
        self.assertEqual(found["layer_remove"], catalog.summary("layer_remove"))

    def test_search_cannot_use_disabled_tools_or_prerequisites(self):
        limited = Planner({"branch", "frames"}, file=True)
        self.assertFalse(catalog.search(limited, "shot_subject"))
        self.assertNotIn("move_tracked", limited.cards)
        self.assertIn("shot_survey", catalog.search(limited, "shot_survey")["frames"])

    def test_file_planning_uses_the_offered_control_even_without_plan_span(self):
        from freedirector.video_agent import controls
        limited = Planner({"import_video"}, file=True, controls=controls(agent.fn))
        card = limited.lookup("story_beats")["recipes"]["story_beats"]
        self.assertEqual(card["direct"]["name"], "open_span")
        self.assertIn("via open_span", limited.hint("retime"))
        take = Planner(TOOLS)
        self.assertIn("via plan_span", take.hint("retime"))
        self.assertNotIn("open_span", json.dumps(take.lookup("story_beats")))
        self.assertNotIn("shot_survey", take.cards)

    def test_mixed_language_discovery_and_take_context(self):
        for query, name in [("把物件擦除并保护旁观者", "layer_remove"), ("清掉残影", "layer_retouch"),
                            ("请跟踪演员的微笑", "place_reference"), ("自生成片段上用 kNN 删除道具", "branch"),
                            ("restore the soundtrack 原声", "export_video")]:
            self.assertIn(name, list(catalog.search(self.file, query))[:3])
        self.assertIn("branch", list(catalog.search(Planner(TOOLS, native=True), "remove"))[:3])
        self.assertNotIn("branch", catalog.search(Planner({"repair"}, native=True), "remove"))

    def test_every_tool_is_listed_once_and_found_by_name(self):
        names = {n for n, tool in TOOLS.items() if tool.fn.__module__.startswith("freedirector.")}
        self.assertCountEqual(sum(catalog.GROUPS.values(), ()), names)
        native = Planner(TOOLS, native=True)
        for name in names:
            for query in (name, f"{name} parameters for a video clip"):
                self.assertEqual(next(iter(catalog.search(native, query))), name)
                if name in NATIVE_TRAJECTORY_TOOLS:
                    self.assertNotIn(name, catalog.search(self.file, query))
                else:
                    self.assertEqual(next(iter(catalog.search(self.file, query))), name)
        subset = {"frames", "branch", "new_tool"}
        self.assertCountEqual(sum(catalog.groups(subset).values(), []), subset)

    def test_layer_index_includes_chains_and_pixel_tools_but_respects_session_visibility(self):
        expected = {"cast", "draft_tint", "layer_remove", "layer_retouch", "plate_complete", "composite",
                    "restyle_by_draft", "restyle_by_repair", "remove_by_repair", "remove_by_layers", "finish_edit"}
        for query in ("layers", "layer control", "图层控制"):
            self.assertEqual(set(catalog.search(self.file, query)), expected)
        enabled = {"restyle_by_repair", "branch", "detect", "edit_region"}
        self.assertEqual(set(catalog.search(Planner(enabled), "layers")), expected & enabled)

    def test_search_explains_distinct_routes(self):
        for query, wanted in [
            ("erase an object under a moving camera", "layer_remove"),
            ("shadow and reflection", "cast"),
            ("ghost edge patch with donor pixels", "layer_retouch"),
            ("keep original pixels outside the mask", "composite"),
            ("background never seen", "remove_by_layers"),
            ("multiple changes in one pass", "edit_region"),
            ("latent state control", "branch"),
            ("change color", "draft_tint"),
            ("write_video with original sound", "export_video"),
        ]:
            with self.subTest(query=query):
                found = catalog.search(self.file, query)
                self.assertIn(wanted, list(found)[:3], list(found))
        self.assertIn("0 NFE", catalog.search(self.file, "layer_remove")["layer_remove"])
        self.assertIn("Hybrid", catalog.search(self.file, "remove")["remove_by_layers"])
        self.assertNotIn("layer_remove", catalog.search(Planner({"branch", "edit_region"}), "layer_remove"))


def movie(path, width=96, height=64):
    with av.open(str(path), "w") as out:
        v = out.add_stream("libx264", rate=24)
        v.width, v.height = width, height
        a = out.add_stream("aac", rate=48000)
        a.layout = "mono"
        for i in range(72):
            im = np.full((height, width, 3), (i if i < 36 else 170+i), np.uint8)
            if (width, height) != (96, 64):
                im[:4, :, 0] = 240
                im[-4:, :, 1] = 240
                im[:, -4:, 2] = 240
            out.mux(v.encode(av.VideoFrame.from_ndarray(im, format="rgb24")))
        out.mux(v.encode())
        samples = np.sin(np.arange(3*48000) * .02).astype("float32")[None]
        audio = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
        audio.sample_rate = 48000
        out.mux(a.encode(audio))
        out.mux(a.encode())


class FileAgent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.asset = self.root / "harbor.mp4"
        self.brief = self.root / "brief.txt"
        self.brief.write_text("Turn on the lantern.")
        self.session = self.root / "session"
        self.session.mkdir()
        movie(self.asset)

    def test_span_covers_every_requested_frame_and_only_rewrites_changed_shot(self):
        video, info = source.stage(self.asset, self.session)
        self.assertIn(36, info["candidate_cuts"])
        p = source.plan(video, info, 4, 47, [
            dict(first=4, before="Boat.", after="Boat with lantern."), dict(first=36, before="Waves.")],
            "Sea", "None")
        self.assertLessEqual(p["offset"], 4)
        self.assertGreaterEqual(p["arguments"]["frames"] + p["offset"], 47)
        self.assertEqual(p["end"] - p["first"], 43)
        self.assertEqual(p["requested_shots"], [1])
        self.assertIn("Waves.", p["target"])
        self.assertIn("lantern", p["target"])
        self.assertNotIn("lantern", p["arguments"]["prompt"])
        self.assertEqual(p["arguments"]["input_sha256"], source.digest(self.asset))
        with self.assertRaises(ValueError):
            source.plan(video, info, 4, 47, [dict(first=3, before="Mist.")], "Sea", "None")
        self.asset.write_bytes(b"different video")
        with self.assertRaises(ValueError):
            source.stage(self.asset, self.session)

    def test_single_scene_can_inherit_the_span_inside_one_candidate_shot(self):
        video, info = source.stage(self.asset, self.session)
        scene = dict(view="At dusk.", before="Dark dock.", after="Lit dock.",
                     write=dict(box=[.2, .3, .5, .6], phrase="Lit dock"))
        for first, end, shot in [(0, 36, 1), (36, 72, 2), (40, 68, 2)]:
            with self.subTest(first=first, end=end):
                expected = source.plan(video, info, first, end, [dict(scene, first=first)], "Sea", "None")
                for part in (scene, dict(scene, first=first, shot=shot)):
                    self.assertEqual(source.plan(video, info, first, end, [part], "Sea", "None"), expected)
        self.assertNotIn("first", scene)
        with self.assertRaisesRegex(ValueError, "single candidate shot"):
            source.plan(video, info, 4, 37, [scene], "Sea", "None")

    def test_scene_first_must_match_the_clipped_source_shot_start(self):
        video, info = source.stage(self.asset, self.session)
        boat = dict(first=9, shot=1, before="Boat.")
        waves = dict(first=36, shot=2, before="Waves.")
        plan = source.plan(video, info, 9, 60, [boat, waves], "Sea", "None")
        self.assertEqual([(s["first"] + plan["offset"], s["end"] + plan["offset"])
                          for s in plan["timeline"]], [(9, 36), (36, 60)])
        for scenes, error in [
            ([dict(boat, first=0), waves], "first=9"),
            ([boat, dict(waves, first=27)], "first=36"),
            ([boat, dict(before="Waves.")], "scene 2"),
            ([boat, boat], "time order"),
        ]:
            with self.subTest(scenes=scenes), self.assertRaisesRegex(ValueError, error):
                source.plan(video, info, 9, 60, scenes, "Sea", "None")
        with self.assertRaisesRegex(ValueError, "outside"):
            source.plan(video, info, 9, 36, [dict(boat, shot=2)], "Sea", "None")

    def test_generated_layer_export_uses_the_recorded_job_sound_without_a_reconstruction(self):
        from types import SimpleNamespace
        from freedirector.codecs import viz
        from freedirector.harness import call, client, ToolError
        from freedirector.video_agent import Take

        folder = self.root / "generated"
        folder.mkdir()
        job = dict(id="generated", kind="generate", frames=72)
        (folder / "record.json").write_text(json.dumps(dict(job=job, canvas=[96, 64, 72])))
        shutil.copyfile(self.asset, folder / "video.mp4")
        layer = str(self.session / "finish.mp4")
        viz.write_video(layer, np.full((72, 64, 96, 3), 200, np.uint8))
        def dispatch(name, args):
            if name == "composite":
                return dict(video=layer, frames=72)
            return call(name, args)
        session = SimpleNamespace(a=SimpleNamespace(take="generated", finish_edit=True, dry_run_only=False),
                                  dir=str(self.session), run_tool=dispatch)
        with patch.object(client, "JOBS", str(self.root)), patch.object(client, "OUT", str(self.root / "out")):
            box = Take(session, agent.fn, agent.harness_tools())
            removal = dict(source="generated", query="sail")
            for field in (dict(unknown_region=dict(latent_file="hole.pt")), dict(patch={"state": "patch.npz"}),
                          dict(patch=[None, dict(state="patch.npz")])):
                with self.subTest(field=field), patch.object(session, "run_tool", return_value=dict(draft=layer, **field)):
                    self.assertNotIn("export_call", box.invoke("layer_remove", removal))
            with patch.object(session, "run_tool", return_value=dict(draft=layer, patch=[None, None])):
                self.assertIn("export_call", box.invoke("layer_remove", removal))
            result = box.invoke("composite", dict(original="generated", edited=layer, take=["sail"]))
            self.assertEqual(result["export_interval"], [0, 72])
            delivery = box.call("tool_call", result["export_call"])
            self.assertEqual(set(delivery["views"]), {"original", "edited"})
            view = delivery["views"]["edited"]
            self.assertEqual(view["video"]["physical_frames"], 72)
            self.assertTrue(view["packets_verified"])
            self.assertTrue(view["audio"])
            self.assertAlmostEqual(viz.read_video(view["path"])[0].mean(), 200, delta=4)
            self.assertEqual(view["audio"]["max_abs_error"], 0)
            self.assertEqual(view["audio"]["packet_hashes_sha256"],
                             delivery["views"]["original"]["audio"]["packet_hashes_sha256"])
            target = self.root / "unverified.mp4"
            with patch.object(soundtrack, "_physical_frames", side_effect=ValueError("bad delivery")), \
                    self.assertRaisesRegex(ValueError, "bad delivery"):
                soundtrack.interval(layer, self.asset, 0, target, 72, 0, 72)
            self.assertFalse(target.exists())
            with self.assertRaises(ToolError):
                call("export_video", dict(edited="generated", start=0))
            session.a.finish_edit = False
            self.assertNotIn("export_call", box.invoke("composite", dict(original="generated", edited=layer,
                                                                        take=["sail"])))

    def test_whole_clip_uses_the_same_tail_in_the_plan_import_layers_and_physical_export(self):
        from freedirector.codecs import clip, viz
        from freedirector.harness import call, client
        from freedirector.harness.composition import layertools

        video, info = source.stage(self.asset, self.session)
        plan = source.plan(video, info, 0, 72, [dict(first=0, before="Harbor.")], "Sea", "None")
        args = plan["arguments"]
        self.assertEqual((args["frames"], plan["tail_frames"], plan["first"], plan["end"]), (73, 1, 0, 72))
        job = dict(args, id="dock", kind="import")
        record = dict(job=job, canvas=[96, 64, 73])
        grid = clip.load(str(video), 0, 73, None, 96, 64, canvas=True, record=record).numpy()
        self.assertEqual(record["tail_frames"], 1)
        np.testing.assert_array_equal(grid[-1], grid[-2])
        folder = self.root / "dock"
        folder.mkdir()
        for name in ("video.mp4", "recon.mp4"):
            viz.write_video(str(folder / name), grid)
        with patch.object(client, "JOBS", str(self.root)), patch.object(client, "OUT", str(self.root / "out")):
            (folder / "record.json").write_text(json.dumps(record))
            np.testing.assert_array_equal(layertools._frames("dock")[0], grid)
            export = dict(edited="dock", layer_video=str(folder / "video.mp4"), start=0)
            with patch.object(clip, "import_tail", side_effect=AssertionError("reopened known source")):
                with self.assertRaisesRegex(ValueError, "72 source frames"):
                    call("export_video", dict(export, frames=73))
            del record["tail_frames"]  # old imports have the same grid and no tail metadata
            (folder / "record.json").write_text(json.dumps(record))
            out = call("export_video", export)
            self.assertEqual(out["frames"], 72)
            for view in out["views"].values():
                self.assertTrue(view["packets_verified"])
                with av.open(view["path"], options={"ignore_editlist": "1"}) as src:
                    self.assertEqual(sum(1 for _ in src.decode(video=0)), 72)
                    self.assertTrue(src.streams.audio)

    def test_unaligned_import_preserves_borders_and_removes_only_working_padding(self):
        from freedirector.codecs import clip, viz
        from freedirector.harness import call, client
        from freedirector.harness.composition import layertools
        movie(self.asset, 86, 50)
        path, info = source.stage(self.asset, self.session)
        plan = source.plan(path, info, 0, 72, [dict(first=0, before="Sea.")], "Rain.", "None")
        submit = call("import_video", plan["arguments"], dry_run=True)["submit"]
        self.assertTrue(submit["pad"])
        self.assertEqual(plan["geometry"]["source_box"], [4, 6, 90, 56])
        self.assertEqual(plan["geometry"]["canvas"], [96, 64])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            call("import_video", dict(plan["arguments"], width=64), dry_run=True)
        submit["id"] = "padded"
        record = dict(job=submit, canvas=[96, 64, 73])
        grid = clip.load(str(path), 0, 73, None, 96, 64, canvas=True, pad=True, record=record).numpy()
        self.assertEqual(record["source_box"], plan["geometry"]["source_box"])
        native = viz.read_video(str(path))
        np.testing.assert_array_equal(grid[:72, 6:56, 4:90], native)
        np.testing.assert_array_equal(np.pad(native, [(0, 0), (6, 8), (4, 6), (0, 0)], mode="edge"), grid[:72])
        folder = self.root / "padded"
        folder.mkdir()
        for name in ("video.mp4", "recon.mp4"):
            viz.write_video(str(folder / name), grid)
        with patch.object(client, "JOBS", str(self.root)), patch.object(client, "OUT", str(self.root / "out")):
            (folder / "record.json").write_text(json.dumps(record))
            np.testing.assert_array_equal(layertools._frames("padded")[0], grid)
            context = dict(path=str(path), frames=72)
            np.testing.assert_array_equal(layertools._context(context, 96, 64, record["source_box"])[0], grid[:72])
            with self.assertRaisesRegex(ValueError, "same native dimensions"):
                layertools._context(context, 96, 64, [6, 6, 90, 56])
            old = {k: v for k, v in record.items() if k != "source_box"}
            (folder / "record.json").write_text(json.dumps(old))
            with self.assertRaisesRegex(ValueError, "source box"):
                layertools._frames("padded")
            (folder / "record.json").write_text(json.dumps(record))
            out = call("export_video", dict(edited="padded", start=0, layer_video=str(folder / "video.mp4")))
            for view in out["views"].values():
                self.assertEqual(view["video"]["source_box"], [4, 6, 90, 56])
                with av.open(view["path"], options={"ignore_editlist": "1"}) as delivery:
                    stream = delivery.streams.video[0]
                    self.assertEqual((stream.width, stream.height, stream.frames), (86, 50, 72))
                    self.assertTrue(delivery.streams.audio)
                    first = next(delivery.decode(video=0)).to_ndarray(format="yuv420p")
                with av.open(str(folder / "video.mp4")) as original:
                    yuv = next(original.decode(video=0)).to_ndarray(format="yuv420p")
                np.testing.assert_array_equal(first[:50], yuv[6:56, 4:90])
                np.testing.assert_array_equal(first[50:].reshape(2, 25, 43),
                                              yuv[64:].reshape(2, 32, 48)[:, 3:28, 2:45])

    def run_cli(self, calls, *flags, mocked=None):
        def provider(args, messages, tools):
            i = sum(m["role"] == "tool" for m in messages)
            if args.keep_images == 0:
                self.assertIsInstance(messages[1]["content"], str)
                self.assertEqual(messages[1]["content"], self.brief.read_text())
                self.assertTrue(all(not agent.pictured(m) for m in messages))
                self.assertNotIn("view_image", [t["function"]["name"] for t in tools])
                self.assertIn("Image input is disabled", messages[0]["content"])
                self.assertIn('tool_call(name="ask")', messages[0]["content"])
                self.assertIn("against first, video second", messages[0]["content"])
                self.assertIn("Reference 1 still", messages[0]["content"])
                if i:
                    self.assertIn("image input disabled", messages[-1]["content"])
            elif not i:
                self.assertEqual(messages[1]["content"][0]["text"], self.brief.read_text())
                self.assertEqual(messages[1]["content"][1]["type"], "image_url")
                self.assertEqual(len(messages[1]["content"]), 2 + flags.count("--reference") +
                                 flags.count("--reference-video"))
                if "--reference-video" in flags:
                    index = flags.count("--reference") + 1
                    self.assertIn(f"Reference {index} video", messages[0]["content"])
                self.assertIn("open_span", messages[0]["content"])
                if self.brief.read_text().startswith("Please reveal"):
                    self.assertIn("occlusion_reveal", messages[0]["content"])
                    self.assertIn("mouth_reaction", messages[0]["content"])
                surface = {t["function"]["name"]: t["function"] for t in tools}
                self.assertFalse({"branch", "place_reference", "edit_region"} & surface.keys())
                self.assertNotIn("tool_search", surface)
                self.assertEqual(set(surface["edit_recipe"]["parameters"]["properties"]), {"query", "raw", "on"})
                params = surface["tool_call"]["parameters"]
                self.assertNotIn("enum", params["properties"]["name"])
                self.assertNotIn("name", params["required"])
                expected = "--finish-edit" in flags and importlib.util.find_spec("cv2") is not None
                self.assertEqual(expected, "layer_remove" in messages[0]["content"])
                self.assertEqual(expected, "composite_call" in messages[0]["content"])
            name, args = calls[i]
            if callable(args):
                args = args(json.loads(next(m["content"] for m in reversed(messages) if m["role"] == "tool")))
            call = dict(id=str(i), type="function", function=dict(name=name, arguments=json.dumps(args)))
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [call]}}]}

        with patch.object(agent, "complete", provider), patch.dict(os.environ, FREEDIRECTOR_HOME=str(self.root)), \
             patch.object(agent, "call_tool_cli", mocked or agent.call_tool_cli):
            agent.main([str(self.session), str(self.brief), "--video", str(self.asset), "--model", "mock",
                        "--base-url", "http://localhost:1122/v1", *flags])
        records = [json.loads(s) for s in (self.session / "transcript.jsonl").read_text().splitlines()]
        return [json.loads(m["content"]) for m in records if m["role"] == "tool"]

    def test_source_frame_inspection_before_import(self):
        def observe(name, args, *unused):
            self.assertEqual(name, "frames")
            self.assertEqual(args["indices"], [0, 8, 13])
            self.assertEqual(args["layout"], "compact")
            self.assertEqual(Path(args["video"]).parent, self.session / "input")
            self.assertEqual(Path(args["video"]).read_bytes(), self.asset.read_bytes())
            return dict(seen=True)
        out = self.run_cli([("frames", dict(video="@source", indices=[0, 8, 13])),
                            ("finish", dict(report="Looked at three source frames."))], mocked=observe)
        self.assertTrue(out[0]["seen"])

    def test_source_shot_detection_before_import_uses_candidate_numbers(self):
        def observe(name, args, *unused):
            self.assertEqual(name, "detect")
            self.assertEqual(Path(args["video"]).parent, self.session / "input")
            if args["query"] == "ship":
                self.assertEqual(args["time"], [3/24, 11/24])
            return dict(seen=args["query"])
        recipe = dict(name="detect", recipe="shot_subject", dry_run=False,
                      args=dict(video="@source", shot=1, first=3, end=12, query="ship"))
        raw = dict(name="detect", args=dict(video="@source", query="harbour"))
        out = self.run_cli([("tool_call", recipe), ("tool_call", raw),
                            ("finish", dict(report="Checked the supplied file."))], mocked=observe)
        self.assertEqual([r.get("seen") for r in out[:2]], ["ship", "harbour"])

    def test_text_only_video_retains_the_brief_and_local_evidence(self):
        from PIL import Image
        ref = self.root / "reference.png"
        Image.new("RGB", (67, 49), "orange").save(ref)
        def local(name, values, *args):
            self.assertEqual(name, "frames")
            return {"sheet": str(ref)}
        out = self.run_cli([("frames", {"video": "take", "times": [0]}),
                            ("finish", {"report": "Kept local evidence."})],
                           "--reference", str(ref), "--keep-images", "0", mocked=local)
        self.assertEqual(out[0]["sheet"], str(ref))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film tools require OpenCV")
    def test_planning_hint_and_recipe_to_real_preview(self):
        self.brief.write_text("Please reveal a puppet and let it smile.")
        def measured(result):
            self.assertEqual(set(result["recipes"]), {"occlusion_reveal", "mouth_reaction"})
            card = result["recipes"]["occlusion_reveal"]
            self.assertIn("regions with shot or first/end", card["inputs"])
            preview = card["tool_call"]
            self.assertEqual(preview, dict(recipe="occlusion_reveal", args={}, dry_run=True))
            preview["args"].update(source="puppet", prompt="A puppet appears.", first=3, end=19,
                                   regions=[dict(name="face", box=[.2, .2, .5, .6])])
            return preview

        results = self.run_cli([
            ("edit_recipe", {"query": "occlusion_reveal, mouth_reaction"}),
            ("tool_call", measured),
            ("finish", {"report": "Preview only."}),
        ])
        self.assertEqual(results[0]["origin"], "imported")
        self.assertEqual(results[1]["mode"], "compose")
        self.assertNotIn("job", results[1])
        self.assertIn("prepared", results[1])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film tools require OpenCV")
    def test_a_failed_default_recipe_preview_is_measured_as_a_preview(self):
        self.run_cli([
            ("tool_call", dict(recipe="compose_edits", args={"source": "missing", "shot": 3})),
            ("tool_call", dict(name="edit_region")),
            ("finish", dict(report="Preview only.")),
        ])
        rows = [json.loads(s) for s in (self.session / "transcript.jsonl").read_text().splitlines()]
        trial, schema, _ = [r for r in rows if r["role"] == "tool"]
        self.assertIn("error", json.loads(trial["content"]))
        self.assertIs(trial["dry_run"], True)
        self.assertEqual(trial["recipe_tool"], "edit_region")
        self.assertNotIn("recipe_tool", schema)
        from freedirector.orchestration.session_timing import summarize
        self.assertEqual(summarize(rows)["tools"]["edit_region/compose_edits/preview"]["calls"], 1)
        self.assertNotIn("dry_run", schema)

    def test_recipe_index_without_opencv_keeps_inspection_and_hides_film(self):
        find = importlib.util.find_spec
        with patch.object(importlib.util, "find_spec", lambda name, *a: None if name == "cv2" else find(name, *a)):
            result = self.run_cli([
                ("edit_recipe", {}),
                ("edit_recipe", {"query": "story_beats"}),
                ("edit_recipe", {"query": "attached_prop"}),
                ("finish", {"report": "Inspection only."}),
            ])
        self.assertEqual(set(result[0]), {"origin", "index"})
        self.assertEqual(result[0]["origin"], "imported")
        index = result[0]["index"]
        self.assertIn("story_beats", index["inspect"])
        for keys in index.values():
            self.assertIsInstance(keys, list)
            self.assertNotIn("attached_prop", keys)
        story = result[1]["recipes"]["story_beats"]
        self.assertEqual(story["direct"], {"name": "open_span", "args": {"dry_run": True}})
        self.assertCountEqual(story["inputs"], ["first", "end", "scenes"])
        self.assertFalse({"tool_call", "preview", "supply"} & story.keys())
        self.assertFalse(result[2]["recipes"])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film tools require OpenCV")
    def test_recipe_recommends_one_call_and_keeps_raw_access(self):
        def measured(reply):
            card = reply["recipes"]["attached_prop"]
            self.assertFalse({"direct", "preview", "supply"} & card.keys())
            self.assertIn("source", card["inputs"])
            self.assertIn("regions with shot or first/end", card["inputs"])
            spec = card["tool_call"]
            self.assertEqual(spec, dict(recipe="attached_prop", args={}, dry_run=True))
            spec["args"].update(source="puppet", prompt="A button hangs from the puppet.", first=3, end=19,
                                regions=[dict(name="button", box=[.2, .2, .5, .6])])
            return spec

        result = self.run_cli([
            ("edit_recipe", {"query": "attached_prop"}),
            ("tool_call", lambda leaf: leaf["recipes"]["attached_prop"]["tool_call"]),
            ("tool_call", measured),
            ("tool_call", {"name": "edit_region"}),
            ("finish", {"report": "Preview only."}),
        ])
        self.assertEqual(result[0], result[1])
        self.assertIn("prompt", result[0]["guidance"]["film"])
        self.assertEqual(result[0]["guidance"]["compose"].count("Choose explicit entry or variant."), 1)
        self.assertEqual(result[2]["mode"], "compose")
        self.assertIn("prepared", result[2])
        self.assertNotIn("job", result[2])
        self.assertEqual(result[3]["name"], "edit_region")
        self.assertIn("regions", result[3]["parameters"]["properties"])
        records = (self.session / "transcript.jsonl").read_text().splitlines()
        self.assertFalse(any("render" in json.loads(line) for line in records))

    def test_nested_dispatch_and_dry_run(self):
        result = self.run_cli([
            ("edit_recipe", {"raw": True, "query": "branch"}),
            ("tool_call", {"name": "branch"}),
            ("tool_call", {"name": "layer_remove"}),
            ("open_span", {"first": 10, "end": 39, "scenes": [
                {"first": 10, "before": "A boat.", "after": "A lit boat."}]}),
            ("tool_call", {"name": "branch", "args": {"source": "demo", "start": 4, "prompt": "A lit boat.",
                 "start_reason": "retain motion", "mask": {"box": [.2, .3, .6, .7]}}}),
            ("tool_call", {"name": "import_video", "args": {"path": "/etc/hosts", "prompt": "A boat."}}),
            ("finish", {"report": "Only a preview."}),
        ], "--dry-run-only")
        self.assertIn("branch", result[0])
        self.assertEqual(result[1]["name"], "branch")
        self.assertIn("error", result[2])
        self.assertTrue(result[3]["dry_run"], result[3])
        self.assertTrue(result[4]["dry_run"], result[4])
        self.assertIn("only in your folder", result[5]["error"])
        self.assertTrue(result[6]["ok"])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film tools require OpenCV")
    def test_tracked_patch_carries_protection_and_scene(self):
        calls = []

        def harness(name, args, *rest, **kwargs):
            calls.append((name, args))
            return {"job": "take01", "status": "done"}

        result = self.run_cli([
            ("open_span", {"first": 5, "end": 25, "scenes": [
                {"first": 5, "before": "Dock.", "after": "Illuminated dock."}]}),
            ("tool_call", dict(name="edit_region", dry_run=True, args=dict(
                mode="fix", source="take01", first=2, end=19, follow=True, box=[.1, .3, .6, .7],
                protect={"box": [.1, .3, .2, .4]}, limbs=[]))),
            ("finish", {"report": "Done."}),
        ], mocked=harness)
        self.assertEqual(result[0]["source"], "take01")
        self.assertEqual(calls[1][0], "edit_region")
        self.assertEqual(calls[1][1]["prompt"], result[0]["target"])
        self.assertIn("Illuminated dock.", calls[1][1]["prompt"])
        self.assertTrue(calls[1][1]["follow"])
        self.assertEqual(calls[1][1]["limbs"], [])
        self.assertEqual(calls[1][1]["protect"]["box"], [.1, .3, .2, .4])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film tools require OpenCV")
    def test_quoted_boxes_are_decoded_without_losing_a_protection_or_turning_text_into_arguments(self):
        calls = []

        def harness(name, args, *rest, **kwargs):
            calls.append((name, args))
            return {"dry_run": True}

        args = dict(mode="compose", source="dock", first=0, end=22, prompt='{"text":"keep this verbatim"}',
                    regions=[dict(name="row", kind="redraw", box="[0.4,0.4,0.6,0.6]")])
        invalid = ('{"box":[0,0,.3,1]}', "null", '{"box":null}', "[0,0,0.3,1]")
        result = self.run_cli([
            *(("tool_call", dict(name="edit_region", dry_run=True, args=dict(args, protect=bad))) for bad in invalid),
            ("tool_call", dict(name="edit_region", dry_run=True, args=dict(args, protect='{"box":[0,0,0.3,1]}'))),
            ("finish", {"report": "Done."}),
        ], mocked=harness)
        for bad, failure in zip(invalid, result):
            with self.subTest(protect=bad):
                self.assertIn("protect", failure["error"])
        self.assertEqual(len(calls), 1)
        name, sent = calls[0]
        self.assertEqual(name, "edit_region")
        self.assertEqual(sent["prompt"], args["prompt"])
        self.assertEqual(sent["protect"], {"box": [0, 0, .3, 1]})
        self.assertEqual(sent["regions"][0]["box"], [.4, .4, .6, .6])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film tools require OpenCV")
    def test_action_displacement_and_mode_errors_do_not_require_multiple_retries(self):
        requests = []
        def harness(name, args, *rest):
            requests.append((name, args))
            return {"resolved": True}

        args = dict(source="known", mode="carry", first=3, end=14, box=[.1, .1, .3, .3], shift=[-.04, .05])
        result = self.run_cli([
            ("tool_call", dict(name="place_reference", dry_run=True, args=dict(args, follow=True, phrase="a sail"))),
            ("tool_call", dict(name="place_reference", dry_run=True, args=dict(
                args, prompt="The sail moves.", box=json.dumps(args["box"])))),
            ("finish", {"report": "Planned."}),
        ], mocked=harness)
        self.assertIn("missing 'prompt'", result[0]["error"])
        for field in ("follow", "phrase"):
            self.assertIn(f"unknown parameter '{field}'", result[0]["error"])
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][0], "place_reference")
        self.assertEqual(requests[0][1]["box"], args["box"])
        self.assertEqual(requests[0][1]["shift"], args["shift"])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film tools require OpenCV")
    def test_default_anatomy_cost_is_visible_and_remains_an_explicit_choice(self):
        seen = []
        def harness(name, args, program, dry, folder):
            seen.append((name, args.get("limbs"), dry))
            return dict(limbs=args.get("limbs", ["hand", "arm", "leg"]))
        preview = dict(source="sail", mode="fix", prompt="A striped sail.", first=0, end=22,
                       box=[.1, .1, .3, .4], follow=True)
        result = self.run_cli([
            ("tool_call", dict(name="edit_region", args=preview, dry_run=True)),
            ("tool_call", lambda r: dict(r["prepared"], args={"limbs": []}, dry_run=True)),
            ("finish", dict(report="Only previewed.")),
        ], mocked=harness)
        self.assertIn("every frame", result[0]["check_cost"])
        self.assertNotIn("check_cost", result[1])
        self.assertEqual(seen, [("edit_region", None, True), ("edit_region", [], True)])

    def test_preview_read_and_override_go_through_the_same_checks(self):
        seen = []

        def harness(name, args, program, dry, folder):
            seen.append((name, args, dry))
            return {"dry_run": dry}

        preview = {"name": "branch", "dry_run": True, "args": dict(source="sail", prompt="New sail.")}
        key = {}

        def read(result):
            key.update(result["prepared"])
            return dict(name="branch", reuse=key["reuse"])

        results = self.run_cli([
            ("tool_call", preview),
            ("tool_call", read),
            ("tool_call", lambda _: dict(key, args=dict(prompt_file="/etc/hosts"))),
            ("tool_call", lambda _: dict(key, args=dict(prompt="Blue sail."))),
            ("finish", dict(report="Inspected.")),
        ], mocked=harness)
        self.assertEqual(results[1]["value"], preview["args"])
        self.assertFalse(results[1]["executed"])
        self.assertEqual(results[1]["run_call"], key)
        self.assertIn("error", results[2])
        self.assertEqual(seen, [("branch", preview["args"], True),
                                ("branch", dict(source="sail", prompt="Blue sail."), False)])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film operations require OpenCV")
    def test_region_conflict_on_a_real_latent_grid_returns_usable_previews(self):
        from tests.film.test_film_patch import Evidence
        evidence = Evidence()
        self.addCleanup(evidence.doCleanups)
        evidence.setUp()
        for job in ("root", "left"):
            shutil.copytree(evidence.path / job, self.root / "runs" / "jobs" / job)
        pieces = {}

        def inspect(result):
            pieces.update(result["part_previews"])
            pieces["plan"] = result["plan"]
            return pieces["shade"]

        results = self.run_cli([
            ("tool_call", dict(name="edit_region", dry_run=True, args=dict(
                source="root", mode="compose", prompt="A lamp and shade.", entry=3, first=0, end=22,
                regions=[dict(name="shade", kind="redraw", box=[.2, .1, .7, .5]),
                         dict(name="lamp", kind="redraw", box=[.3, .4, .5, .9])]))),
            ("tool_call", inspect),
            ("tool_call", lambda _: dict(pieces["lamp"], args={"source": "left"})),
            ("tool_call", lambda _: dict(name="edit_region", reuse=pieces["plan"], dry_run=True,
                                         args={"region_changes": {"lamp": {"box": [.3, .7, .5, .95]}}})),
            ("finish", dict(report="Reviewed both previews.")),
        ], "--dry-run-only")
        self.assertIn("overlap", results[0]["error"])
        for result, job, label in zip(results[1:3], ("root", "left"), ("shade", "lamp")):
            self.assertEqual(result["source"], job)
            self.assertEqual([p["name"] for p in result["regions"]], [label])
        self.assertEqual(results[3]["write_scope"]["regions"], ["shade", "lamp"])
        self.assertEqual(results[3]["write_scope"]["stage"], "preview")
        self.assertEqual(results[3]["write_scope"]["planned_count"], 2)
        self.assertNotEqual(results[3]["write_scope"]["plan"], pieces["plan"])
        self.assertFalse(json.loads((self.session / "outcome.json").read_text())["renders"])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "layer operations require OpenCV")
    def test_session_preview_policy_survives_reuse_for_pixel_actions(self):
        seen = []

        def harness(name, args, program, dry, folder):
            seen.append((name, dry))
            return {"dry_run": dry}

        self.run_cli([
            ("tool_call", dict(name="draft_tint", args={"source": "take"}, dry_run=True)),
            ("tool_call", lambda r: r["prepared"]),
            ("finish", {"report": "Preview."}),
        ], "--dry-run-only", "--finish-edit", mocked=harness)
        self.assertEqual(seen, [("draft_tint", True)] * 2)
        rows = [json.loads(s) for s in (self.session / "transcript.jsonl").read_text().splitlines()]
        self.assertEqual([r.get("dry_run") for r in rows if r.get("name") == "tool_call"], [True, True])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film tools require OpenCV")
    def test_one_pass_then_follow_up_inherits_the_target_and_sees_comparisons(self):
        calls = []

        def harness(name, args, *rest, **kwargs):
            calls.append((name, args))
            jobs = {"import_video": "raw", "edit_region": "combo", "place_reference": "followup"}
            if name == "frames":
                return {"times": args["times"]}
            return dict(job=jobs[name], status="done")

        results = self.run_cli([
            ("open_span", dict(first=4, end=29, scenes=[dict(
                first=4, before="A dock.", after="A red sail, a blue boat.")])),
            ("tool_call", dict(name="edit_region", recipe="compose_edits", dry_run=False, args=dict(
                source="raw", first=0, end=25,
                regions=[dict(name="sail", box=[0, 0, .3, .3], phrase="red sail"),
                         dict(name="boat", box=[.6, .6, 1, 1], phrase="blue boat")]))),
            ("tool_call", dict(name="place_reference", args=dict(
                source="combo", first=5, end=20, mode="warp", warp=dict(lift=.1, radius=.5), box=[.2, .3, .6, .7]))),
            ("finish", {"report": "Checked."}),
        ], mocked=harness)
        self.assertEqual([c[0] for c in calls],
                         ["import_video", "edit_region", "frames", "frames", "place_reference", "frames"])
        self.assertEqual(set(results[1]["comparison"]), {"sail", "boat"})
        self.assertEqual(calls[1][1]["regions"][0]["biases"], [dict(phrase="red sail")])
        self.assertEqual(calls[1][1]["prompt"], results[0]["target"])
        self.assertEqual(calls[1][1]["prompt"], calls[4][1]["prompt"])
        self.assertIn("comparison", results[2])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "layer operations require OpenCV")
    def test_tracked_restyle_reports_saved_steps_and_retains_the_shot_plan(self):
        from freedirector.harness import client
        jobs = self.root / "jobs"
        (jobs / "style").mkdir(parents=True)
        (jobs / "style/record.json").write_text(json.dumps(dict(job=dict(kind="repair", start=5))))

        def harness(name, args, *rest):
            if name == "import_video":
                return dict(job="raw", status="done")
            if name == "restyle_by_repair":
                return dict(source="raw", take_job="style", passes=["rough", "style"])
            if name == "edit_region":
                return dict(prompt=args["prompt"], dry_run=True)
            raise AssertionError(name)

        with patch.object(client, "JOBS", str(jobs)):
            results = self.run_cli([
                ("open_span", dict(first=0, end=72, scenes=[
                    dict(first=0, before="A dock.", after="A red sail and a green lamp."),
                    dict(first=36, before="Waves.")])),
                ("tool_call", dict(name="restyle_by_repair", args=dict(source="raw", query="sail",
                                   prompt="A red sail.", phrase="red sail"), dry_run=False)),
                ("tool_call", dict(name="edit_region", recipe="compose_edits", dry_run=True, args=dict(
                    source="style", shot=1, end=35, entry=6, regions=[dict(name="lamp", box=[.2, .3, .4, .5])]))),
                ("finish", {"report": "Checked."}),
            ], "--finish-edit", mocked=harness)
        self.assertEqual(results[1]["branch_steps"], [5, 6, 7])
        self.assertIn("green lamp", results[2]["prompt"])
        self.assertEqual(json.loads((self.session / "spans/style.json").read_text())["timeline"][1]["first"], 36)
        self.assertFalse((self.session / "spans/rough.json").exists())

    def test_export_has_no_extra_packets(self):
        path = self.root / "result.mp4"
        receipt = soundtrack.interval(self.asset, self.asset, 0., path, 72, 5, 42)
        self.assertEqual(receipt["audio"]["start_sample"], 10000)
        self.assertEqual(receipt["audio"]["samples"], 84000)
        with av.open(str(path), options={"ignore_editlist": "1"}) as movie:
            self.assertEqual(sum(1 for _ in movie.decode(video=0)), 42)
        with self.assertRaises(ValueError):
            soundtrack.interval(self.asset, self.asset, 0., path, 72, 5, 68)

    def test_reference_is_a_stationary_donor(self):
        from PIL import Image
        ref = self.root / "reference.png"
        Image.new("RGB", (67, 49), "orange").save(ref)
        result = self.run_cli([
            ("reference_take", {"index": 1, "prompt": "A lantern."}),
            ("finish", {"report": "Only prepared the reference."}),
        ], "--reference", str(ref), "--dry-run-only")
        self.assertTrue(result[0]["dry_run"], result[0])
        self.assertEqual(result[0]["submit"]["frames"], 22)
        self.assertEqual("guide_tip" in result[0], importlib.util.find_spec("cv2") is not None)
        with av.open(result[0]["submit"]["path"]) as donor:
            self.assertEqual(donor.streams.video[0].frames, 22)

    def test_still_reference_guidance_follows_enabled_recipes_and_import_result(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from PIL import Image
        from freedirector.video_agent import Video

        ref = self.root / "reference.png"
        Image.new("RGB", (64, 64), "orange").save(ref)
        config = SimpleNamespace(video=str(self.asset), reference=[ref], dry_run_only=False)
        tools = agent.harness_tools()

        def take(reply, *enabled):
            send = Mock(return_value=reply)
            session = SimpleNamespace(dir=str(self.session), a=config, run_tool=send)
            offered = [t for t in tools if t["function"]["name"] in ("import_video", *enabled)]
            result = Video(session, agent.fn, offered).call("reference_take", dict(index=1, prompt="A lantern."))
            send.assert_called_once()
            self.assertEqual(send.call_args.args[0], "import_video")
            return result

        imported = dict(job="donor", status="done")
        result = take(imported, "edit_region", "make_mask")
        tip = result["guide_tip"]
        self.assertEqual(result, dict(imported, guide_tip=tip))
        for field in ("reference_identity", "transfer", "attenuate", "references=[{job,box}]", "weight", "sum to 1",
                      "replace", "compose_edits", "guides=[{job,box}]", "foreground_guard"):
            self.assertIn(field, tip)
        self.assertNotIn("foreground_guard", take(imported, "edit_region")["guide_tip"])
        self.assertEqual(take(imported, "make_mask"), imported)
        for failure in (dict(imported, status="failed"), dict(imported, error="import failed"), {}):
            self.assertEqual(take(failure, "edit_region"), failure)

    def test_reference_movie_keeps_its_own_survey_clock_and_import_offset(self):
        from PIL import Image
        ref = self.root / "reference.png"
        Image.new("RGB", (67, 49), "orange").save(ref)
        video = self.root / "other.mp4"
        movie(video)
        args = {"index": 2, "prompt": "A boat leaves.", "first": 45, "end": 72}
        result = self.run_cli([
            ("reference_take", dict(args, index=1)),
            ("reference_take", {"index": 2, "prompt": "A boat."}),
            ("reference_take", dict(args, end=73)),
            ("tool_call", dict(name="frames", recipe="shot_survey", dry_run=False, args=dict(shots=[1], reference=2))),
            ("reference_take", args),
            ("finish", {"report": "Checked a reference."}),
        ], "--reference-video", str(video), "--reference", str(ref), "--dry-run-only")
        self.assertIn("stationary", result[0]["error"])
        for failure in result[1:3]:
            self.assertIn("first and end", failure["error"])
        self.assertEqual(len(result[3]["sheets"]), 1, result[3])
        donor = result[4]["donor"]
        self.assertEqual(donor["index"], 2)
        self.assertIn("window:[first,end]", result[4]["guide_tip"])
        self.assertNotIn("reference_identity", result[4]["guide_tip"])
        self.assertEqual([donor[k]+donor["offset"] for k in ("first", "end")], [45, 72])
        submitted = result[4]["submit"]
        self.assertEqual(submitted["input_sha256"], source.digest(video))
        self.assertIn("video-1", Path(submitted["path"]).parts)
        self.assertEqual(submitted["prompt"], args["prompt"])
        self.assertFalse((self.session / "spans").exists())

    def test_reference_movies_are_bound_in_order_on_resume(self):
        other = self.root / "alternate.mp4"
        movie(other)
        with other.open("ab") as f:
            f.write(b"\0" * 4)
        refs = [self.asset, other]
        clips = source.reference_videos(refs, self.session)
        self.assertEqual([source.digest(c[0]) for c in clips], [source.digest(p) for p in refs])
        self.assertEqual(source.reference_videos(refs, self.session), clips)
        for changed in ([], refs[::-1], refs[:1]):
            with self.assertRaisesRegex(ValueError, "Reference videos differ"):
                source.reference_videos(changed, self.session)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "film tools require OpenCV")
    def test_review_is_one_before_after_sheet_without_another_render(self):
        calls = []

        def harness(name, args, *rest, **kwargs):
            calls.append(name)
            if name == "frames":
                self.assertEqual(args["ref"], "parent")
                self.assertEqual(args["times"], [0, .5, 1])
                self.assertEqual(args["layout"], "compact")
                return {"times": args["times"]}
            return {"job": "edited", "status": "done"}

        result = self.run_cli([
            ("tool_call", dict(name="edit_region", args=dict(
                source="parent", mode="fix", first=0, end=25, follow=True, box=[.1, .3, .6, .7],
                prompt="A red sail."))),
            ("finish", {"report": "Checked."}),
        ], mocked=harness)
        self.assertEqual(calls, ["edit_region", "frames"])
        self.assertIn("comparison", result[0])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "layer operations require OpenCV")
    def test_advice_depends_on_the_result_and_never_submits_another_edit(self):
        calls = []

        def run(name, args, *rest, **kwargs):
            calls.append(name)
            if name == "layer_remove":
                return {"draft": "draft.mp4", "unknown_region": {"file": "hole.pt"}}
            return {"met": False, "issues": [{"kind": "seam"}]}

        result = self.run_cli([
            ("tool_call", dict(name="edit_region", args=dict(
                source="parent", mode="fix", first=0, end=25, follow=True, box=[.1, .3, .6, .7],
                prompt="A red sail."))),
            ("tool_call", {"name": "layer_remove", "args": {"source": "parent", "query": "dog"}}),
            ("finish", {"report": "Inspected."}),
        ], "--finish-edit", mocked=run)
        self.assertEqual(calls, ["edit_region", "layer_remove"])
        self.assertFalse(result[0]["met"])
        self.assertIn("layer_retouch", result[0]["alternatives"])
        self.assertIn("remove_by_layers", result[1]["alternatives"])
        self.assertIn("unknown_background", result[1]["recipe_tips"])
        self.assertNotIn("plate_complete", result[1]["alternatives"])
        self.assertNotIn("export_video", result[1]["alternatives"])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "layer operations require OpenCV")
    def test_video_dry_run_keeps_layer_files_and_exports_unwritten(self):
        out = self.session / "preview.mp4"
        result = self.run_cli([
            ("tool_call", {"name": "layer_retouch", "args": dict(
                source="dock", draft="dock", out=str(out),
                patches=[dict(frame=0, keys=[[0, 8, 8, 64, 8, 64, 55]])])}),
            ("export_video", {"edited": "dock", "start": 0, "frames": 8}),
            ("finish", {"report": "Preview only."}),
        ], "--dry-run-only", "--finish-edit")
        self.assertEqual(result[0].get("out"), str(out), result[0])
        self.assertFalse(out.exists())
        self.assertEqual(result[1].get("frames"), 8, result[1])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "layer operations require OpenCV")
    def test_cached_tint_composite_and_export_handles_pass_the_real_delivery_guard(self):
        from freedirector.codecs import clip, viz
        from freedirector.harness import client
        from freedirector.harness.composition import layertools
        from freedirector.harness import tools

        # Supply a finished import and a single known track. Neither the model
        # nor a detector is needed for the subsequent pixel edits and export.
        take = self.root / "runs/jobs/dock"
        take.mkdir(parents=True)
        job = dict(kind="import", id="dock", path=str(self.asset), start_s=0.)
        rec = dict(job=job, canvas=[96, 64, 73])
        frames = clip.load(str(self.asset), 0, 73, None, 96, 64, canvas=True, record=rec).numpy()
        (take / "record.json").write_text(json.dumps(rec))
        for name in ("video.mp4", "recon.mp4"):
            viz.write_video(str(take / name), frames)
        (self.session / "spans").mkdir()
        (self.session / "spans/dock.json").write_text(json.dumps(dict(first=0, end=72)))
        tracked = np.zeros(frames.shape[:3], bool)
        tracked[38:70, 24:52, 32:76] = True
        with patch.object(client, "OUT", str(self.root / "runs/harness")), \
                patch.object(tools, "_perception", return_value=None), \
                patch.object(layertools, "_tracked", return_value=tracked):
            layertools._pixels(layertools._key("dock", str(self.asset)), frames, "sail")
        saved = {}

        def raw_export(result):
            self.assertIn("composite_call", result)
            saved.update(result["composite_call"])
            return dict(edited="dock", layer_video=result["draft"], start=0, frames=72)

        def finish(result):
            self.assertIn("views", result)
            return dict(report="Recoloured.", final_run=result["views"]["edited"]["path"])

        with patch.object(agent, "RH", str(self.root)), patch("freedirector.harness.program.RUNS", str(self.root / "runs")):
            result = self.run_cli([
                ("tool_call", dict(name="draft_tint", args=dict(source="dock", query="sail",
                                                               rgb=[.1, .2, .8], select="all"))),
                ("export_video", raw_export),
                ("tool_call", lambda r: dict(saved, args={"out": "outputs/finished.mp4"})),
                ("tool_call", lambda r: r["export_call"]),
                ("finish", finish),
            ], "--finish-edit")
        self.assertIn("raw tint", result[1]["error"])
        self.assertEqual(Path(result[2]["video"]), self.session / "outputs" / "finished.mp4")
        self.assertEqual(result[2]["export_interval"], [0, 72])
        self.assertEqual(result[3]["frames"], 72)
        self.assertTrue(result[3]["views"]["edited"]["packets_verified"])
        self.assertTrue(result[4]["ok"])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "layer operations require OpenCV")
    def test_real_layer_retouch_export_and_finish_with_only_the_model_stood_in(self):
        # Stand in for a finished import. Exercise the actual CLI and pixel tools, including their trace.
        take = self.root / "runs/jobs/harbor"
        take.mkdir(parents=True)
        job = dict(kind="import", id="harbor", path=str(self.asset), start_s=0.)
        (take / "record.json").write_text(json.dumps(dict(job=job, canvas=[96, 64, 72])))
        for name in ("video.mp4", "recon.mp4"):
            shutil.copyfile(self.asset, take / name)
        out = str(self.session / "retouched.mp4")
        patch_args = dict(source="harbor", draft=str(take / "video.mp4"), out=out,
                          patches=[dict(frame=31, keys=[[4, 8, 8, 64, 8, 64, 55], [22, 8, 8, 64, 8, 64, 55]])])
        delivery = dict(edited="harbor", layer_video=out, start=5, frames=42)
        with patch.object(agent, "RH", str(self.root)):
            result = self.run_cli([
                ("edit_recipe", {"raw": True, "query": "keyed polygon patch"}),
                ("tool_call", {"name": "layer_retouch", "args": patch_args, "dry_run": True}),
                ("tool_call", lambda r: r["prepared"]),
                ("export_video", dict(delivery, layer_video=str(take / "video.mp4"))),
                ("export_video", dict(delivery, edited="unrelated")),
                ("export_video", delivery),
                ("finish", lambda r: {"report": "Retouched.", "final_run": r["views"]["edited"]["path"]}),
            ], "--finish-edit")
        self.assertIn("layer_retouch", result[0])
        self.assertTrue(result.pop(1)["dry_run"])
        self.assertEqual(result[1].get("draft"), out, result[1])
        self.assertIn("error", result[2])
        self.assertNotIn("edited=", result[2]["error"])
        self.assertIn("edited='harbor'", result[3]["error"])
        self.assertIn("views", result[4], result[4])
        self.assertTrue(result[5]["ok"])
        view = result[4]["views"]["edited"]
        self.assertTrue(view["packets_verified"])
        with av.open(view["path"], options={"ignore_editlist": "1"}) as clip:
            self.assertEqual(len(clip.streams.audio), 1)
            self.assertEqual(sum(1 for _ in clip.decode(video=0)), 42)
        log = [json.loads(l) for l in (self.session/"transcript.jsonl").read_text().splitlines()]
        self.assertIn(view["path"], [p for item in log for p in item.get("made", [])])
        outcome = json.loads((self.session/"outcome.json").read_text())
        self.assertFalse(outcome["renders"])
        self.assertEqual(outcome["final_run"], view["path"])
        self.assertIsNone(outcome["final_check"]["met"])
        self.assertEqual(outcome["final_check"]["checks"]["delivery"], dict(met=True, frames=42))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "layer operations require OpenCV")
    def test_finish_refuses_unexported_working_grid_layer_in_video_session(self):
        """A --video session must deliver a verified export_video view (correct frame count and audio), never an
        unexported working-grid layer file."""
        take = self.root / "runs/jobs/harbor"
        take.mkdir(parents=True)
        job = dict(kind="import", id="harbor", path=str(self.asset), start_s=0.)
        (take / "record.json").write_text(json.dumps(dict(job=job, canvas=[96, 64, 72])))
        for name in ("video.mp4", "recon.mp4"):
            shutil.copyfile(self.asset, take / name)
        out = str(self.session / "retouched.mp4")
        patch_args = dict(source="harbor", draft=str(take / "video.mp4"), out=out,
                          patches=[dict(frame=31, keys=[[4, 8, 8, 64, 8, 64, 55], [22, 8, 8, 64, 8, 64, 55]])])
        delivery = dict(edited="harbor", layer_video=out, start=5, frames=42)
        with patch.object(agent, "RH", str(self.root)):
            result = self.run_cli([
                ("tool_call", {"name": "layer_retouch", "args": patch_args}),
                ("finish", {"report": "Skipped export.", "final_run": out}),
                ("export_video", delivery),
                ("finish", lambda r: {"report": "Exported.", "final_run": r["views"]["edited"]["path"]}),
            ], "--finish-edit")
        self.assertIn("unexported working-grid layer file", result[1]["error"])
        self.assertTrue(result[3]["ok"])
        self.assertTrue(os.path.isfile(result[2].get("sheet", "")))
        outcome = json.loads((self.session / "outcome.json").read_text())
        self.assertEqual(outcome["final_run"], result[2]["views"]["edited"]["path"])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "layer operations require OpenCV")
    def test_finish_validated_delivery_aliases_bound_layers_derived_jobs_and_reopen_provenance(self):
        """same-reply layer alias, bound finished layer, session-spanned derived job,
        and resumed tool_call export_video receipts all deliver cleanly while drafts, unedited imports,
        unfinished layers, and distinct layers vs job exports remain strictly rejected."""
        take = self.root / "runs/jobs/harbor"
        take.mkdir(parents=True)
        job = dict(kind="import", id="harbor", path=str(self.asset), start_s=0.)
        (take / "record.json").write_text(json.dumps(dict(job=job, canvas=[96, 64, 72])))
        for name in ("video.mp4", "recon.mp4"):
            shutil.copyfile(self.asset, take / name)

        # Derived edit job on harbor with a saved session span [5, 47)
        rep = self.root / "runs/jobs/rep_1"
        rep.mkdir(parents=True)
        (rep / "record.json").write_text(json.dumps(dict(job=dict(kind="repair", id="rep_1", source="harbor"), canvas=[96, 64, 72])))
        shutil.copyfile(self.asset, rep / "video.mp4")

        (self.session / "spans").mkdir(parents=True, exist_ok=True)
        (self.session / "spans" / "harbor.json").write_text(json.dumps(dict(first=5, end=47)))

        out = str(self.session / "retouched.mp4")
        patch_args = dict(source="harbor", draft=str(take / "video.mp4"), out=out,
                          patches=[dict(frame=31, keys=[[4, 8, 8, 64, 8, 64, 55], [22, 8, 8, 64, 8, 64, 55]])])
        # 1. Bound finished layer delivered automatically at finish when session owns its span
        with patch.object(agent, "RH", str(self.root)):
            res1 = self.run_cli([
                ("tool_call", {"name": "layer_retouch", "args": patch_args}),
                ("finish", {"report": "Bound finished layer.", "final_run": out}),
                ("finish", lambda r: {"report": "Bound finished layer.", **r["finish_args"]}),
            ], "--finish-edit")
        self.assertEqual(len(res1), 3)
        self.assertIn("export_call", res1[0])
        self.assertFalse(res1[1]["ok"])
        self.assertTrue(res1[1]["pending_review"])
        self.assertEqual(res1[1]["status"], "review_required")
        self.assertTrue(res1[1]["export"]["views"]["edited"]["packets_verified"])
        self.assertEqual(res1[1]["export"]["frames"], 42)
        exp1_vp = os.path.realpath(res1[1]["export"]["views"]["edited"]["path"])
        self.assertEqual(os.path.realpath(res1[1]["final_run"]), exp1_vp)
        self.assertEqual(res1[1]["finish_args"], {"final_run": exp1_vp})
        self.assertNotEqual(exp1_vp, os.path.realpath(out))
        self.assertTrue(res1[2]["ok"])
        self.assertEqual(res1[2]["export_review_status"], "reviewed")
        self.assertEqual(os.path.realpath(res1[2]["final_run"]), exp1_vp)
        self.assertNotIn("export", res1[2])

        # 2. Same-reply export + finish naming the exported layer alias reuses existing export (no second export)
        self.session = self.root / "agents/s_alias"
        (self.session / "spans").mkdir(parents=True, exist_ok=True)
        (self.session / "spans" / "harbor.json").write_text(json.dumps(dict(first=5, end=47)))
        out2 = str(self.session / "retouched2.mp4")
        patch_args2 = dict(patch_args, out=out2)
        with patch.object(agent, "RH", str(self.root)):
            res2 = self.run_cli([
                ("tool_call", {"name": "layer_retouch", "args": patch_args2}),
                ("tool_call", lambda r: r["export_call"]),
                ("finish", {"report": "Same-artifact alias.", "final_run": out2}),
            ], "--finish-edit")
        self.assertTrue(res2[2]["ok"])
        self.assertNotIn("export", res2[2])  # reused already-exported view idempotently!
        self.assertEqual(os.path.realpath(res2[2]["final_run"]),
                         os.path.realpath(res2[1]["views"]["edited"]["path"]))

        # 3. Negative contrasts + Reopen provenance:
        #    - tool_call export_video receipts restore s.exported + s.exported_layers across agent.resumed()
        #    - latent job export does NOT authorize a distinct unexported layer; unedited import is rejected;
        #      raw draft_tint without export_call is rejected; dry_run/handle_read receipts never authorize finish.
        import types
        from freedirector.video_agent import Video
        tr_path = self.session / "transcript.jsonl"
        args_ns = types.SimpleNamespace(
            session=str(self.session), video=str(self.asset), dry_run_only=False, plan_only=False,
            finish_edit=True, prompt_file="", look_prompt_file="", docs=agent.DOCS, max_renders=6,
            api_key_file=None, api_level="edits", reference=[], reference_video=[], keep_images=0,
        )
        s_re = agent.Session(args_ns)
        tools = agent.offered(agent.harness_tools() + agent.own_tools(args_ns.docs), True)
        s_re.video = Video(s_re, agent.fn, tools)
        s_re.allowed = set(s_re.video.controls) | s_re.video.names | {"finish"}
        from freedirector.harness import client
        with patch.object(agent, "RH", str(self.root)), patch.dict(os.environ, FREEDIRECTOR_HOME=str(self.root)), \
             patch.object(client, "JOBS", str(self.root / "runs/jobs")), \
             patch.object(client, "OUT", str(self.root / "runs/harness")):
            agent.resumed(str(tr_path), [], s_re)
            # Reopened session MUST recognize exported view from tool_call(reuse=...) receipt!
            exp_vp = res2[1]["views"]["edited"]["path"]
            self.assertIn(os.path.realpath(exp_vp), s_re.exported)
            self.assertIn((os.path.realpath(exp_vp), "harbor", 5, 42),
                          s_re.exported_layers.get(os.path.realpath(out2), set()))
            self.assertTrue(s_re.run_tool("finish", {"report": "Resumed view.", "final_run": exp_vp})["ok"])
            # implicit layer alias resolves when unique & matches bound span, coalesces identical repeats,
            # refuses single short trim [6] against bound [5..47), refuses multi-bound [42, 6] & [6, 42] in both orders,
            # while explicit finish(trim_6f_view) remains legal (both live and resumed)!
            s_re.done = s_re.final_run = None
            r_alias = s_re.run_tool("finish", {"report": "Resumed unique alias.", "final_run": out2})
            self.assertTrue(r_alias["ok"], r_alias)
            self.assertEqual(os.path.realpath(r_alias["final_run"]), os.path.realpath(exp_vp))
            # Live second export of same layer with shorter 6-frame trim makes implicit alias ambiguous!
            r_trim = s_re.run_tool("export_video", {"edited": "harbor", "layer_video": out2, "start": 5, "frames": 6})
            self.assertNotIn("error", r_trim)
            trim_vp = r_trim["views"]["edited"]["path"]
            s_re.done = s_re.final_run = None
            r_amb = s_re.run_tool("finish", {"report": "Ambiguous live alias.", "final_run": out2})
            self.assertIn("error", r_amb)
            # Explicit selection of the 6-frame trim view remains 100% legal!
            r_exp_trim = s_re.run_tool("finish", {"report": "Explicit 6f view.", "final_run": trim_vp})
            self.assertTrue(r_exp_trim["ok"], r_exp_trim)
            self.assertEqual(os.path.realpath(r_exp_trim["final_run"]), os.path.realpath(trim_vp))

            # Resumed order-independence checks: [42, 6], [6, 42], single [6], and coalesced [42, 42]
            def _replay_alias(lengths):
                tr_p = self.session / f"alias_{'_'.join(map(str, lengths))}.jsonl"
                rows = []
                for idx, nframes in enumerate(lengths):
                    vp_i = exp_vp if nframes == 42 else trim_vp
                    rows.append({
                        "t": f"2024-02-02T09:10:0{idx}+00:00", "role": "tool", "tool_call_id": f"c{idx}",
                        "name": "tool_call", "made": [vp_i],
                        "content": json.dumps({"edited": "harbor", "start": 5, "frames": nframes,
                                               "layer_video": out2,
                                               "views": {"edited": {"path": vp_i, "packets_verified": True}},
                                               "finish_args": {"final_run": vp_i}}),
                    })
                tr_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
                sr = agent.Session(args_ns)
                sr.video = Video(sr, agent.fn, tools)
                sr.allowed = set(sr.video.controls) | sr.video.names | {"finish"}
                agent.resumed(str(tr_p), [], sr)
                sr.made.add(out2)
                return sr

            for seq in ([42, 6], [6, 42], [6]):
                sr = _replay_alias(seq)
                self.assertIn("error", sr.run_tool("finish", {"report": "Bad alias", "final_run": out2}),
                              f"expected refusal for resumed sequence {seq}")
                # Explicit selection of the 6f view MUST still succeed!
                self.assertTrue(sr.run_tool("finish", {"report": "Explicit trim", "final_run": trim_vp})["ok"])
            # Identical repeated receipts coalesce cleanly!
            sr_dup = _replay_alias([42, 42])
            r_dup = sr_dup.run_tool("finish", {"report": "Coalesced repeat", "final_run": out2})
            self.assertTrue(r_dup["ok"], r_dup)
            self.assertEqual(os.path.realpath(r_dup["final_run"]), os.path.realpath(exp_vp))
            # Eligible completed derived job rep_1 with session span [5, 47) delivers cleanly
            s_re.done = s_re.final_run = None
            s_re.jobs.append("rep_1")
            r_job = s_re.run_tool("finish", {"report": "Derived job.", "final_run": "rep_1"})
            self.assertTrue(r_job["ok"], r_job)
            self.assertEqual(r_job["final_run"], "rep_1")
            self.assertEqual(r_job["export"]["frames"], 42)
            # Unedited import job MUST remain rejected even with a session span!
            s_re.done = s_re.final_run = None
            s_re.jobs.append("harbor")
            r_imp = s_re.run_tool("finish", {"report": "Source import.", "final_run": "harbor"})
            self.assertIn("error", r_imp)
            # Distinct unexported raw draft (no export_call) MUST remain rejected even after rep_1 was exported!
            raw_draft = str(self.session / "draft_tint.mp4")
            shutil.copyfile(self.asset, raw_draft)
            s_re.made.add(raw_draft)
            r_draft = s_re.run_tool("finish", {"report": "Raw draft.", "final_run": raw_draft})
            self.assertIn("error", r_draft)
            # Resumed latent tool_call receipt (no made files) restores edited job ID; dry_run/executed=False do not!
            latent_tr = self.session / "latent_tr.jsonl"
            latent_tr.write_text("\n".join(json.dumps(row) for row in [
                {"t": "2024-02-02T09:00:00+00:00", "role": "tool", "tool_call_id": "t1", "name": "tool_call",
                 "content": json.dumps({"edited": "rep_lat", "start": 0, "frames": 42, "dry_run": True,
                                        "views": {"edited": {"path": exp_vp, "packets_verified": True}}})},
                {"t": "2024-02-02T09:00:01+00:00", "role": "tool", "tool_call_id": "t2", "name": "tool_call",
                 "content": json.dumps({"edited": "rep_lat2", "executed": False,
                                        "views": {"edited": {"path": exp_vp, "packets_verified": True}}})},
                {"t": "2024-02-02T09:00:02+00:00", "role": "tool", "tool_call_id": "t3", "name": "tool_call",
                 "content": json.dumps({"edited": "rep_real", "start": 5, "frames": 42,
                                        "views": {"edited": {"path": exp_vp, "packets_verified": True}},
                                        "finish_args": {"final_run": "rep_real"}})},
            ]) + "\n")
            s_lat = agent.Session(args_ns)
            agent.resumed(str(latent_tr), [], s_lat)
            self.assertNotIn("rep_lat", s_lat.exported)
            self.assertNotIn("rep_lat2", s_lat.exported)
            self.assertIn("rep_real", s_lat.exported)

    def test_video_session_hides_open_span_when_import_video_disabled_and_keeps_plan_span(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from freedirector.harness import ToolError, call as harness_call
        from freedirector.video_agent import Video

        calls = []

        def harness(name, args, program, dry, folder):
            calls.append((name, dict(args), dry))
            return harness_call(name, args, dry_run=dry)

        real_offered = agent.offered
        base_session = self.session

        def run_with(names, label, steps):
            self.session = self.root / label
            wanted = set(names) | {"finish"}
            with patch.object(agent, "offered",
                              side_effect=lambda tools, finish_edit: [
                                  t for t in real_offered(tools, finish_edit)
                                  if t["function"]["name"] in wanted]):
                try:
                    return self.run_cli(steps, mocked=harness)
                finally:
                    self.session = base_session

        # With import_video disabled and plan_span disabled: neither open_span nor story_beats.
        out_none = run_with({"frames"}, "session_none", [
            ("edit_recipe", {"query": "inspect"}),
            ("open_span", {"first": 0, "end": 22, "scenes": [{"first": 0, "before": "Dock."}]}),
            ("tool_call", {"recipe": "story_beats", "args": {"path": "@source", "start": 0, "end": 22, "first_edit": 0},
                           "dry_run": True}),
            ("finish", {"report": "Done."}),
        ])
        self.assertNotIn("story_beats", out_none[0]["index"].get("inspect", ()))
        self.assertIn("error", out_none[1])
        self.assertIn("error", out_none[2])
        self.assertEqual(calls, [])

        # With import_video disabled and plan_span enabled: open_span stays hidden; story_beats runs plan_span.
        out_plan = run_with({"frames", "plan_span"}, "session_plan", [
            ("edit_recipe", {"query": "story_beats"}),
            ("open_span", {"first": 0, "end": 22, "scenes": [{"first": 0, "before": "Dock."}]}),
            ("tool_call", {"recipe": "story_beats", "args": {"path": "@source", "start": 0, "end": 22, "first_edit": 0},
                           "dry_run": True}),
            ("finish", {"report": "Done."}),
        ])
        card = out_plan[0]["recipes"]["story_beats"]
        self.assertEqual(card["tool"], "plan_span")
        self.assertNotIn("direct", card)
        self.assertEqual(card["tool_call"], {"recipe": "story_beats", "args": {}})
        self.assertIn("error", out_plan[1])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "plan_span")
        self.assertTrue(calls[0][1]["path"].endswith("source.mp4"))
        self.assertTrue(out_plan[2]["path"].endswith("source.mp4"))
        self.assertEqual((out_plan[2]["search"]["start"], out_plan[2]["search"]["end"]), (0, 22))

        # Direct in-process Video with restricted offered tools also hides open_span and refuses Video.call.
        direct_dir = self.root / "session_direct"
        direct_dir.mkdir()
        cfg = SimpleNamespace(video=str(self.asset), reference=[], reference_video=[], dry_run_only=False)
        send = Mock(side_effect=lambda name, args: harness_call(
            name, {k: v for k, v in args.items() if k != "dry_run"}, dry_run=bool(args.get("dry_run"))))
        sess = SimpleNamespace(dir=str(direct_dir), a=cfg, run_tool=send)
        restricted = [t for t in agent.harness_tools() if t["function"]["name"] in ("frames", "plan_span")]
        video = Video(sess, agent.fn, restricted)
        self.assertNotIn("open_span", video.controls)
        self.assertNotIn("open_span", {t["function"]["name"] for t in video.tools})
        with self.assertRaises(ToolError):
            video.call("open_span", {"first": 0, "end": 22, "scenes": [{"first": 0, "before": "Dock."}]})
        direct_plan = video.call("tool_call", {
            "recipe": "story_beats",
            "args": {"path": "@source", "start": 0, "end": 22, "first_edit": 0},
            "dry_run": True,
        })
        self.assertTrue(direct_plan["path"].endswith("source.mp4"))
        send.assert_called_once()
        self.assertEqual(send.call_args.args[0], "plan_span")
