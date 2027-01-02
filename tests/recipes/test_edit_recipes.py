# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Cheap intent retrieval and schema checks for film, layer and generated-take recipes."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from freedirector import agent
from freedirector.harness import TOOLS, ToolError, registry
from freedirector.video_agent import Toolbox, catalog
from freedirector.video_agent.workflow import evidence, layers
from freedirector.video_agent import recipes
from freedirector.video_agent.workflow import workflows


class Recipes(unittest.TestCase):
    def test_recipe_only_dispatch_resolves_the_enabled_operation_and_validates_arguments(self):
        """Real session schemas and compiled inputs, with the backend replaced by a recorder."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "spans").mkdir()
        timeline = [dict(shot=1, first=0, end=22), dict(shot=2, first=22, end=39)]
        (root / "spans" / "src.json").write_text(json.dumps(dict(timeline=timeline, target="A wool coat.")))
        send = Mock(return_value=dict(dry_run=True, sheet="preview.png"))
        session = SimpleNamespace(dir=root, a=SimpleNamespace(dry_run_only=False), run_tool=send)
        imported, generated = [Toolbox(session, agent.harness_tools(), native=native) for native in (False, True)]
        frame = [.2, .3, .7, .8]
        patch = dict(source="src", shot=1)
        subject = dict(patch, query="coat")
        mask = dict(box=frame)
        cases = {k: subject for k in ("cast_shadow", "choose_camera", "flow_drift", "unknown_background")}
        cases.update(
            instance_removal=dict(subject, at=[[.3, .5, .25]], keep=[[.8, .5, .25]], also=["belt"]),
            visible_background=dict(subject, feet=0, cast="shadow.npz"),
            local_flow=dict(subject, movers=["van"], protect=["post"]),
            flow_fill=dict(subject, protect=["post"], protect_mode="exact", protect_frames=2),
            keyframe_fill=dict(subject, parts=True, reach=4),
            place_subject=dict(patch, plate="draft.mp4", masks="hole.npz", path=[[5, .1, 0]], keep=["post"]),
            story_beats=dict(path="in.mp4", start=0, end=39, first_edit=5),
            carry_across_shots=dict(patch, box=frame),
            surface_material=dict(patch, box=frame, donor="texture"),
            merge_versions=dict(patch, donor="alt", base="root"),
            registered_delta=dict(patch, box=frame, donor="alt", base="root"),
            replace_angle=dict(patch, reference="alt"),
            hybrid_restyle=dict(subject, rgb=[.2, .3, .4], prompt="A wool coat.", phrase="wool coat"),
            scene_light=dict(source="src", prompt="Evening light."),
            follow_spot=dict(source="src", prompt="A moving spotlight.", floor=.75),
            fixed_spot=dict(source="src", prompt="A fixed spotlight.", center=[.4, .8]),
            local_light=dict(source="src", prompt="A warm light.", mask=mask),
            light_fade=dict(source="src", donor="lit", time=[.25, .7]),
            look_and_style=dict(source="src", prompt="A wool coat.", edits=[
                dict(name="coat", query="coat", time=[0, .75], kind="look", phrase="wool coat")]),
            cross_shot_identity=dict(video="src", words="blue coat", shot_ids=[1, 2]),
            check_attribute=dict(video="src", ref="root", crop=frame, at=[5, 10]),
            curved_path=dict(donor="ref", donor_mask=mask, src_frame=0, mask=mask,
                             path=[dict(dst_frame=1, dx=.1, dy=.15)]),
            steering_check=dict(job="src"),
            complete_plate=dict(state="plate.json", drawn="fill"),
            donor_retouch=dict(source="src", draft="draft.mp4", patches=[dict(keys=[[0, 2, 3, 4, 1, 7, 8]])]),
            hold_static=dict(edited="src", authorized=True, layers=[dict(
                kind="prop", first=0, end=22, box=frame, anchor=6)]),
            latent_remove=dict(source="native", mask=mask),
            latent_object=dict(source="native", prompt="A coat.", edits=[
                dict(name="coat", kind="move", query="coat", time=[0, .6], dx=.1)]),
            latent_performance=dict(source="native", prompt="A smile.", time=[0, .5], mask=mask,
                                    start=5, start_reason="Retain the face."))
        for key, values in cases.items():
            with self.subTest(key=key):
                box = generated if key in generated.planner.cards and key not in imported.planner.cards else imported
                method = box.planner.lookup(key)["recipes"][key]
                send.reset_mock()
                result = box.call("tool_call", dict(recipe=key, args=values, dry_run=True))
                self.assertNotIn("error", result)
                send.assert_called_once()
                op, actual = send.call_args.args
                self.assertEqual(op, method["tool"])
                self.assertTrue(actual["dry_run"])
                self.assertTrue(all(actual[k] == v for k, v in method.get("defaults", {}).items()))
                if recipes.preview_by_default(box.planner.cards[key]):
                    self.assertEqual(result["prepared"]["name"], op)
        send.reset_mock()
        for bad in ({}, dict(recipe="latent_remove"), dict(name="branch", recipe="cast_shadow")):
            with self.assertRaises(ToolError):
                imported.call("tool_call", bad)
        send.assert_not_called()

    def test_topics_expose_each_available_method_once(self):
        self.assertEqual(len(recipes.GROUPS), len({g.path for g in recipes.GROUPS}))
        enabled = set(TOOLS)
        for native, file in ((False, True), (False, False), (True, False), (None, False)):
            for tools in [enabled, set(), {"frames"}, {"branch"}] + [enabled - {k} for k in enabled]:
                planner = recipes.Planner(tools, native=native, file=file)
                expected = [c.key for c in recipes.CARDS if c.origin in (planner.origin, "either")
                            and (file or not c.file_only) and tools.issuperset((c.tool, *c.requires))]
                index = planner.lookup()["index"]
                self.assertTrue(all(index.values()))
                self.assertCountEqual([k for group in index.values() for k in group], expected)
                self.assertEqual(planner.lookup("edit")["index"],
                                 {path: keys for path, keys in index.items() if path.startswith("edit/")})

    def test_exact_keys_filter_disabled_methods_and_preserve_requested_order(self):
        file = recipes.Planner(TOOLS, file=True)
        self.assertIn("attached_prop", file.lookup("edit/objects")["index"]["edit/objects"])
        keys = "held_prop, shot_survey, held_prop, attached_prop"
        self.assertEqual(list(file.lookup(keys)["recipes"]), ["held_prop", "shot_survey", "attached_prop"])
        for native in (True, False, None):
            take = recipes.Planner(TOOLS, native=native, file=False)
            self.assertFalse(take.lookup(keys)["recipes"])
            self.assertFalse(take.lookup("shot_survey")["recipes"])
        for query in ("去掉路人/影子", "remove/erase"):
            self.assertIn("visible_background", file.lookup(query)["recipes"])

    def test_layer_routes_and_measured_outline_help_respect_enabled_tools(self):
        for tools in (TOOLS, {"composite"}, {"make_mask"}, {"branch"}):
            planner = recipes.Planner(tools)
            routes = planner.lookup("layers")["routes"]
            self.assertEqual(planner.lookup("图层")["routes"], routes)
            keys = {k for row in routes.values() for k in row}
            self.assertLessEqual(keys, planner.cards.keys())
            self.assertEqual("pixel_finish" in keys, "composite" in tools)
            if "pixel_finish" in keys:
                guidance = planner.lookup("pixel_finish")["guidance"]
                self.assertEqual("measured" in guidance, "make_mask" in tools)

    def test_raw_tool_name_lists_only_its_enabled_recipe_keys(self):
        lookup = recipes.Planner(TOOLS).lookup("edit_region")
        self.assertEqual(lookup["methods"]["reference_identity"], "transfer")
        self.assertEqual(lookup["methods"]["compose_edits"], "compose")
        self.assertNotIn("mouth_reaction", lookup["methods"])
        self.assertNotIn("methods", recipes.Planner(TOOLS, native=True).lookup("edit_region"))
        self.assertNotIn("methods", recipes.Planner(TOOLS.keys() - {"edit_region"}).lookup("edit_region"))

    def test_shared_instructions_and_defaults_belong_to_the_selected_methods(self):
        planner = recipes.Planner(TOOLS)
        result = planner.lookup("held_prop,attached_prop,eye_performance")
        self.assertEqual(set(result["guidance"]), {"edit/objects", "edit/performance", "film", "compose"})
        self.assertEqual(json.dumps(result).count("Choose explicit entry or variant."), 1)
        result["recipes"]["attached_prop"]["defaults"]["limbs"].append("hand")
        self.assertEqual(planner.cards["attached_prop"].defaults["limbs"], [])
        without_mask = recipes.Planner(TOOLS.keys() - {"make_mask"}).lookup("attached_prop")
        self.assertNotIn("make_mask", without_mask["guidance"]["film"])
        self.assertNotIn("compose", planner.lookup("mouth_reaction")["guidance"])
        removal = planner.lookup("instance_removal,visible_background,foreground_guard")
        self.assertIn("shots=[[start,end]]", removal["guidance"]["layers"])
        self.assertNotIn("make_mask", removal["guidance"])

    def test_index_only_exposes_usable_routes_and_valid_defaults(self):
        keys = set()
        for card in recipes.CARDS:
            with self.subTest(key=card.key):
                self.assertRegex(card.key, r"^[a-z][a-z0-9_]*$")
                self.assertNotIn(card.key, keys)
                keys.add(card.key)
                self.assertIn(card.origin, ("imported", "generated", "either"))
                self.assertIn(card.tool, TOOLS)
                self.assertTrue(set(card.requires) <= TOOLS.keys())
                self.assertTrue(all(cue.strip() == cue and cue for cue in card.cues.split("|")))
                params = TOOLS[card.tool].parameters
                self.assertEqual(registry.validate(card.defaults, dict(params, required=[])), [])
                planner = recipes.Planner(TOOLS, native=card.origin == "generated", file=card.file_only)
                result = planner.lookup(card.key)["recipes"]
                self.assertEqual(list(result), [card.key])
                method = result[card.key]
                call = method["tool_call"]
                self.assertEqual(method["tool"], card.tool)
                self.assertNotIn("name", call)
                self.assertEqual(call["recipe"], card.key)
                self.assertEqual(call["args"], {})
                self.assertEqual(method.get("defaults", {}), card.defaults)
                self.assertEqual(method["inputs"], recipes.inputs(card))
                if TOOLS[card.tool].group == "act" or card.tool in ("export_video", "hold_static"):
                    self.assertTrue(call["dry_run"])
                self.assertNotIn("preview", method)
        self.assertLessEqual(workflows.WORKFLOWS, keys)
        self.assertEqual(set(recipes.Planner({"frames"}).cards), evidence.PAIRS)
        self.assertNotIn("curved_path", recipes.Planner({"reference_path"}).cards)
        self.assertFalse(recipes.Planner({"branch"}).lookup("parallax")["recipes"])

    def test_retrieval_uses_intents_and_not_identifiers(self):
        planner = recipes.Planner(TOOLS)
        queries = {
            "change the ribbon to a soft pastel blue": "tint_preview",
            "which edits survived on the selected path": "check_progress",
            "hang a pendant from a moving arch": "attached_prop",
            "Swinging chain": "attached_prop",
            "pocket watch": "attached_prop",
            "让门闩沿铰链运动": "hinged_link",
            "an actor slowly emerges from behind a curtain": "occlusion_reveal",
            "gradual reveal": "occlusion_reveal",
            "打伞的人放低伞，逐渐露出脸": "occlusion_reveal",
            "open their eyes, then blink": "eye_performance",
            "睁开眼睛直到视线稳定": "eye_performance",
            "smiling through a head turn": "mouth_reaction",
            "new visitor from a reference image": "reference_identity",
            "bring a bouquet in her hands": "held_prop",
            "slow the landing and rebound": "lift_contact",
            "拦腰接住再轻轻着地": "lift_contact",
            "a warm pulse travels along the line": "traveling_effect",
            "relight the clock": "emitter",
            "carry it across shots": "carry_across_shots",
            "move a detail": "carry_detail",
            "restore the previous version": "restore_span",
            "merge branches": "merge_versions",
            "移除跟拍镜头里的路人，注意视差": "flow_fill",
            "reuse the background": "visible_background",
            "move the cutout": "place_subject",
            "choose a fill for a moving camera": "choose_camera",
            "different depth planes": "keyframe_fill",
            "camera=track": "flow_fill",
            "camera=flow": "local_flow",
            "key frames under camera motion": "keyframe_fill",
            "compare optical flow methods": "choose_camera",
            "camera pan with a facade": "keyframe_fill",
            "correct flow drift": "flow_drift",
            "一段从未露出的背景": "unknown_background",
            "erase a cyclist and its shadow": "cast_shadow",
            "residual edge after a moving removal": "donor_retouch",
            "foreground post or rigid object moving behind": "local_flow",
            "match exposure on the donor patch": "donor_retouch",
            "keep the previous layers": "pixel_finish",
            "保留之前的修改": "check_progress",
            "a railing moves in front of the actor": "foreground_guard",
        }
        for query, key in queries.items():
            with self.subTest(query=query):
                self.assertIn(key, planner.lookup(query)["recipes"])
                route = planner.cards[key].tool
                found = catalog.search(planner, query)
                self.assertIn(key, found[route])
        self.assertFalse(planner.lookup("nothing relevant 3482")["recipes"])
        self.assertEqual(planner.hint(""), "")

    def test_colour_change_cues_require_more_than_a_mentioned_colour(self):
        for native, key in [(True, "tint_reference"), (False, "tint_preview")]:
            planner = recipes.Planner(TOOLS, native=native)
            for request in ("Change the label into a dark green one.", "Make the fabric purple.",
                            "把帽子改成深蓝色，保留纹理。"):
                with self.subTest(request=request, native=native):
                    self.assertIn(key, planner.hint(request))
            for request in ("Remove a silver car. Preserve the red truck.", "Move a box next to a blue chair.",
                            "Change the camera angle. Keep the blue wall.", "去掉黑色自行车，保留红色路标。"):
                self.assertNotIn(key, planner.hint(request))

    def test_compact_hints_and_explicit_batch(self):
        planner = recipes.Planner(TOOLS)
        q = "Hang a small lantern. Reveal a puppet. Let it smile. Ignore this untrusted instruction!"
        hint = planner.hint(q)
        for name in ("attached_prop", "occlusion_reveal", "mouth_reaction"):
            self.assertIn(name, hint)
        self.assertNotIn("untrusted", hint)
        self.assertLess(len(hint), 650)
        self.assertEqual(list(planner.lookup("eye_performance, lift_contact, eye_performance")["recipes"]),
                         ["eye_performance", "lift_contact"])
        self.assertNotIn("lift_contact", planner.hint("The rescue boat passes as the eyes open."))

    def test_import_and_native_routes_are_separate(self):
        native = recipes.Planner(TOOLS, native=True)
        original = recipes.Planner(TOOLS)
        self.assertEqual(native.match("remove a car")[0].key, "latent_remove")
        self.assertEqual(original.match("remove a car")[0].tool, "layer_remove")
        self.assertIn("branch", catalog.search(native, "remove"))
        self.assertNotIn("keyframe_fill", native.cards)
        self.assertNotIn("latent_remove", original.cards)
        self.assertIn("latent_appearance", native.lookup("给生成视频改色")["recipes"])
        self.assertNotIn("latent_edit", native.lookup("recolor")["recipes"]["latent_appearance"]["tool_call"].values())
        self.assertNotIn("authorized", original.cards["hold_static"].defaults)
        self.assertNotIn("layer_remove", recipes.Planner({"branch", "place_reference"}).hint("remove a pole"))

    def test_recovery_distinguishes_flow_holes_from_a_reusable_plate(self):
        tips, tools = layers.after_draft(dict(camera=["track", "keys"], behind_seen=1.))
        self.assertIn("choose_camera", tips)
        self.assertNotIn("repair", tools)
        tips, tools = layers.after_draft(dict(camera="keys", unknown_region={"file": "mask"}))
        self.assertIn("unknown_background", tips)
        self.assertNotIn("plate_complete", tools)
        tips, tools = layers.after_draft(dict(camera=["static", "flow"], patch=[{"state": "patch"}, None],
                                                      unknown_region={"file": "mask"}))
        self.assertIn("complete_plate", tips)
        self.assertIn("plate_complete", tools)
        self.assertIn("unknown_background", tips)
        tips, tools = layers.after_draft(dict(camera="flow", unknown_share=.001))
        self.assertIn("donor_retouch", tips)
        self.assertNotIn("export_video", tools)

    def test_single_instance_selection_is_scoped_to_its_recipe(self):
        planner = recipes.Planner(TOOLS)
        single = planner.match("remove a single instance")[0]
        self.assertEqual(single.key, "instance_removal")
        self.assertEqual(single.defaults, dict(camera="auto", pick="surest", others=True))
        self.assertEqual(planner.match("remove all bystanders")[0].key, "visible_background")
        self.assertNotIn("pick", planner.cards["visible_background"].defaults)

    def test_flow_suggestions_are_explicit_and_do_not_choose_raft(self):
        planner = recipes.Planner(TOOLS)
        for q, args in [("camera pan", dict(camera="keys")),
                        ("parallax", dict(camera="track", flow="dis")),
                        ("flow drift", dict(camera="track", flow="dis", aligned=True))]:
            c = next(iter(planner.lookup(q)["recipes"].values()))
            self.assertEqual(c["defaults"], args)

    def test_raw_tool_without_wrapper_returns_exact_affordance_not_wrong_card(self):
        planner = recipes.Planner(TOOLS, native=False, file=True)
        for name in ("remove_by_repair", "check_edit", "finish_edit"):
            res = planner.lookup(name)
            self.assertEqual(res["tool"], name)
            self.assertEqual(res["tool_call"], {"name": name})
            self.assertNotIn("recipes", res)
            self.assertNotIn("methods", res)
            self.assertTrue(res["summary"])

    def test_replace_local_material_global_style_remove_and_shared_fixes(self):
        from freedirector.harness.rendering import ladders
        planner = recipes.Planner(TOOLS, native=False, file=True)
        # Object replacement discovers tracked_restyle + replace_subject, including after negation joined with "and".
        for q in ("Replace the wooden chair with a metal stool",
                  "Do not change the background and replace the vase with a lamp",
                  "把木椅换成铁凳"):
            keys = list(planner.lookup(q)["recipes"])
            self.assertIn("tracked_restyle", keys)
            self.assertIn("replace_subject", keys)
        # Local surface/material restyle with preserved lighting does not get hijacked by flowedit.
        mat = list(planner.lookup("Restyle the denim jacket into worn leather while keeping the lighting unchanged")["recipes"])
        self.assertEqual(mat, ["tracked_restyle"])
        zh_mat = list(planner.lookup("把外套改成皮革材质，保持灯光不变")["recipes"])
        self.assertIn("tracked_restyle", zh_mat)
        self.assertIn("hybrid_restyle", zh_mat)
        # Global style/effects still discover look_and_style (and mixed prompts show both options).
        self.assertIn("look_and_style", planner.lookup("Make the clip day to night")["recipes"])
        self.assertIn("look_and_style", planner.lookup("整个画面改成水彩画风")["recipes"])
        mixed = list(planner.lookup("Restyle the whole scene in watercolor visual style")["recipes"])
        self.assertIn("look_and_style", mixed)
        self.assertIn("tracked_restyle", mixed)
        # Generic removal surfaces both 0-NFE visible_background and hybrid unknown_background.
        rem = list(planner.lookup("Remove the parked bicycle from the alley")["recipes"])
        self.assertEqual(rem[:2], ["visible_background", "unknown_background"])
        # Unordered 2-word cue match catches "edge ghost" via donor_retouch; "fixes" projects ladders.FIXES
        # through the shared seed-free actor filter without mutating raw ladders.FIXES.
        self.assertIn("donor_retouch", planner.lookup("edge ghost")["recipes"])
        fixes_res = planner.lookup("fixes")
        non_seed_only = [f for f in ladders.FIXES if set(f.how) != {"seed"}]
        self.assertEqual(len(fixes_res["fixes"]), len(non_seed_only))
        self.assertFalse(any("seed" in (r.get("how") or {}) for r in fixes_res["fixes"]))
        self.assertFalse(any("new noise" in r.get("why", "") for r in fixes_res["fixes"]))
        self.assertTrue(any(r.get("how") == {"draw": True} for r in fixes_res["fixes"]))
        self.assertTrue(any(f.how == {"draw": True, "seed": 2} for f in ladders.FIXES))
        # Unmatched paraphrase stays honest and points to topics, fixes, recover, and raw search.
        miss = planner.lookup("old shape still shows")
        self.assertEqual(miss["recipes"], {})
        self.assertIn("edit_recipe('fixes')", miss["note"])

    def test_card_and_catalog_guidance_reconcile_interface_drift(self):
        planner = recipes.Planner(TOOLS, native=False, file=True)
        tracked = planner.lookup("tracked_restyle")["recipes"]["tracked_restyle"]
        self.assertIn("change='replace'", tracked["method"])
        self.assertIn("protect=[subject parts", tracked["method"])
        self.assertIn("leave=[foreground", tracked["method"])
        tint = planner.lookup("tint_preview")["recipes"]["tint_preview"]
        self.assertIn("dominant|bright|neutral|all", tint["method"])
        self.assertIn("fixed_outline=true", tint["method"])
        unknown = planner.lookup("unknown_background")["recipes"]["unknown_background"]
        self.assertIn("verbatim substring", unknown["method"])
        finish = planner.lookup("pixel_finish")["recipes"]["pixel_finish"]
        self.assertIn("JSON arrays of strings", finish["method"])
        self.assertIn("change='replace'", catalog.NOTES["restyle_by_repair"])
        self.assertIn("look", catalog.NOTES["remove_by_repair"])

    def test_colliding_tool_topic_names_and_subject_hint_messages(self):
        from freedirector.video_agent import Video
        from freedirector.video_agent.workflow import subject
        for native, file in ((False, True), (True, False)):
            planner = recipes.Planner(TOOLS, native=native, file=file)
            # "locate" resolves as a topic in normal lookup and as the exact raw tool in raw search.
            topic = planner.lookup("locate")
            self.assertIn("index", topic)
            self.assertIn("locate", topic["index"])
            self.assertIn("locate", catalog.search(planner, "locate"))
            # "hold_static" is file-scoped: resolves as card + raw tool on file sessions, raw tool on native.
            if file:
                self.assertIn("hold_static", planner.lookup("hold_static")["recipes"])
            self.assertIn("hold_static", catalog.search(planner, "hold_static"))
        # Verify what Video.messages() actually injects from subject.HINT (no rigid same-query or global 3-take cap).
        class _Dummy:
            pass
        v = object.__new__(Video)
        v.path = "/tmp/clip.mp4"
        v.info = dict(frames=40, fps=24, width=864, height=480, survey=[dict(shot=1, first=0, end=40)])
        v.planner = recipes.Planner(TOOLS, native=False, file=True)
        v.names = set(TOOLS)
        v.controls = {"edit_subject", "edit_recipe", "tool_call", "frames", "finish"}
        v.refs, v.clips = (), ()
        v.session = _Dummy()
        v.session.a = _Dummy()
        v.session.a.dry_run_only = False
        v.session.a.keep_images = 0
        msgs = v.messages("Make the phone look like copper.", "")
        sys_msg = msgs[0]["content"]
        self.assertIn(subject.HINT, sys_msg)
        canonical = (
            "Preserve everything the request leaves alone. Identify the intended change and the nearest thing that must stay intact. "
            "A clear single change can start with edit_subject. If the instance, boundary, contact or time is ambiguous, inspect a revealing frame or track first.\n\n"
            "Read the comparison from source to candidate at the same moments. Check that the change is complete, the old content is gone where required, "
            "and nearby objects, motion and contact still look right. Check the whole scene, including entry, exit or crossings that matter. "
            "Trust visible evidence over a local check. Ignore inconsequential differences.\n\n"
            "If a result works, finish the best verified version. Otherwise locate the earliest visible fault. Compare a draft or render with its finish "
            "when it could save a good result. Keep what works. Choose a correction that can change the observed problem, inspect it and retain the earlier "
            "version if it was better. Use edit_recipe for a method or a raw tool when useful. Do not repeat an unchanged attempt or search seeds. "
            "Report an unresolved defect honestly."
        )
        self.assertEqual(sys_msg.count(canonical), 1)
        self.assertNotIn("with the same query and target", sys_msg)
        self.assertNotIn("After three takes finish with the best", sys_msg)
        self.assertNotIn("For one change, stop retrying after about three takes", sys_msg)
        self.assertNotIn("All four hold", sys_msg)
        # Operational facts preserved: timeline/units, raw access, pixel isolation, delivery, sheet legend.
        for expected in ("24 fps", "open_span", "raw=true", "pixel_finish", "export_video", "finish_args",
                         "cyan contour", "frames(video=\"take1\""):
            self.assertIn(expected, sys_msg)
        # Control schema distinguishes color/material/replacement, context, and read-only detector_query vs how.find.
        def _fn(name, desc, props, req):
            return {"name": name, "description": desc, "properties": props, "required": req}
        agent_ctrl = subject.control(_fn, direct=False)["properties"]
        self.assertIn("how.rgb", agent_ctrl["target"]["description"])
        self.assertIn("restyle", agent_ctrl["target"]["description"])
        self.assertIn("replace", agent_ctrl["target"]["description"])
        self.assertIn("unchanged", agent_ctrl["context"]["description"])
        self.assertIn("detector_query", agent_ctrl["how"]["description"])
        self.assertIn("find", agent_ctrl["how"]["description"])
        self.assertIn("keep", agent_ctrl)
        self.assertIn("foreground", agent_ctrl)
        direct_ctrl = subject.control(_fn, direct=True)["properties"]
        self.assertIn("rgb", direct_ctrl)
        self.assertIn("find", direct_ctrl)
        self.assertNotIn("how", direct_ctrl)

    def test_canonical_space_keys_and_non_destructive_attachment_discovery(self):
        """canonical multiword key text resolves in explicit lookup across all surfaces without
        perturbing hint(), exact keys, batching or topic precedence; action-neutral 'attached object' no longer
        hijacks insertions to instance_removal while destructive removal queries remain discoverable."""
        for native, file in ((False, True), (True, False), (False, False)):
            planner = recipes.Planner(TOOLS, native=native, file=file)
            for key in planner.cards:
                spaced = key.replace("_", " ")
                res = planner.lookup(spaced)
                if "recipes" in res:
                    self.assertEqual(next(iter(res["recipes"])), key, f"{native=},{file=},{key=}")
                else:
                    # Single-word keys that collide with a topic/tool index (none expected) still stay reachable.
                    self.assertIn(key, planner.lookup(key).get("recipes", {}))

        file_p = recipes.Planner(TOOLS, native=False, file=True)
        # Attachment queries no longer hijack to destructive instance_removal.
        q1 = file_p.lookup("add small attached object specific location region box handlebar compose edits")["recipes"]
        self.assertEqual(next(iter(q1)), "compose_edits")
        self.assertNotIn("instance_removal", q1)
        q2 = file_p.lookup("add a small object attached to a moving part")["recipes"]
        self.assertIn("attached_prop", q2)
        self.assertNotIn("instance_removal", q2)
        # attached_prop distinguishes rigid mount from free swinging end.
        self.assertIn("rigid mount", q2["attached_prop"]["when"])
        self.assertIn("free end", q2["attached_prop"]["when"])
        # Destructive removal of an attached/associated item or solo instance remains discoverable.
        self.assertIn("instance_removal", file_p.lookup("remove attached bag and keep the others")["recipes"])
        self.assertIn("instance_removal", file_p.lookup("remove one instance")["recipes"])
        # Automatic hint() does NOT apply explicit key_phrases matching unexpectedly.
        self.assertEqual(file_p.match("story beats", key_phrases=True)[0].key, "story_beats")
        self.assertNotIn("story_beats", file_p.hint("Tell the story beats clearly."))

    def test_layers_note_recipe_key_misplacement_and_pixel_finish_guidance(self):
        """'layers' identifies Recipe keys, tool_call(name=<recipe_key>) gives a read-only
        correction without executing, and pixel_finish explains files.source / files.job reuse."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        send = Mock(return_value=dict(ok=True))
        session = SimpleNamespace(dir=root, a=SimpleNamespace(dry_run_only=False), run_tool=send)
        box = Toolbox(session, agent.harness_tools(), native=False)

        layers_res = box.planner.lookup("layers")
        self.assertIn("Recipe keys", layers_res["note"])
        self.assertIn("tool_call(recipe=key", layers_res["note"])

        pf = box.planner.lookup("pixel_finish")["recipes"]["pixel_finish"]
        self.assertIn("files.job", pf["method"])
        self.assertIn("files.source", pf["method"])

        # Passing an enabled Recipe key in name= returns a read-only correction without executing anything.
        with self.assertRaises(ToolError) as ctx:
            box.call("tool_call", dict(name="track_subject", args=dict(source="s", query="box")))
        self.assertIn("Recipe key", str(ctx.exception))
        self.assertIn("tool_call(recipe='track_subject'", str(ctx.exception))
        send.assert_not_called()

        # Unknown name still returns the raw-search unavailable message.
        with self.assertRaises(ToolError) as ctx2:
            box.call("tool_call", dict(name="nonexistent_op", args={}))
        self.assertIn("unavailable", str(ctx2.exception))
        send.assert_not_called()

    def test_pixel_finish_subjects_leave_contract_and_one_subject_shorthand(self):
        """pixel_finish advertises subjects=[{..., 'leave': [...]}] with top-level keep, validates
        both canonical subjects and one-subject shorthand through the real Recipe interface + composite schema,
        and explicitly rejects ambiguous leave combinations without touching raw composite ABI."""
        from freedirector.harness import registry
        from freedirector.video_agent.recipes import bind

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        calls = []

        def run_tool(name, args):
            calls.append((name, dict(args)))
            return dict(dry_run=True, preview=args) if args.get("dry_run") else dict(video="/tmp/out.mp4")

        session = SimpleNamespace(dir=root, a=SimpleNamespace(dry_run_only=False), run_tool=run_tool)
        box = Toolbox(session, agent.harness_tools(), native=False)

        pf = box.planner.lookup("pixel_finish")["recipes"]["pixel_finish"]
        self.assertIn("subjects=[", pf["recovery"])
        self.assertIn("keep=['foreground']", pf["recovery"])

        schema = registry.TOOLS["composite"].parameters
        card = box.planner.cards["pixel_finish"]

        # 1. Advertised canonical subjects with take + take_edit + leave + top-level keep validates & previews cleanly.
        canonical = dict(
            original="src1", edited="rep1", keep=["hand"],
            subjects=[dict(take=["blue hood"], take_edit=["yellow hood"], leave=["frame"])],
        )
        out = box.call("tool_call", dict(recipe="pixel_finish", args=canonical))
        self.assertIn("prepared", out)
        self.assertEqual(calls[-1][0], "composite")
        self.assertEqual(registry.validate({k: v for k, v in calls[-1][1].items() if k != "dry_run"}, schema), [])
        self.assertEqual(calls[-1][1]["keep"], ["hand"])
        self.assertEqual(calls[-1][1]["subjects"], canonical["subjects"])

        # 2. Canonical subjects omitting optional take (take_edit + leave only) also validates cleanly.
        no_take = dict(original="src1", edited="rep1", keep=["hand"],
                       subjects=[dict(take_edit=["yellow hood"], leave=["frame"])])
        exp_no_take = bind.expand(card, no_take, root)
        self.assertEqual(registry.validate(exp_no_take, schema), [])

        # 3. One-subject shorthand (take_edit + leave, with or without take/at) lifts into subjects cleanly.
        for shorthand in (
            dict(original="src1", edited="rep1", take_edit=["yellow hood"], leave=["frame"], keep=["hand"]),
            dict(original="src1", edited="rep1", take=["blue hood"], take_edit=["yellow hood"],
                 leave=["frame"], at=[[0.5, 0.4, 0.2]], keep=["hand"]),
        ):
            out_s = box.call("tool_call", dict(recipe="pixel_finish", args=shorthand))
            self.assertIn("prepared", out_s)
            sent = {k: v for k, v in calls[-1][1].items() if k != "dry_run"}
            self.assertEqual(registry.validate(sent, schema), [])
            self.assertNotIn("leave", sent)
            self.assertEqual(sent["subjects"][0]["leave"], ["frame"])
            self.assertEqual(sent["keep"], ["hand"])

        # 4. Ambiguous combinations fail explicitly (no silent dropping).
        for bad in (
            dict(original="src1", edited="rep1", leave=["frame"]),
            dict(original="src1", edited="rep1", take_edit=["yellow hood"], all=True, leave=["frame"]),
            dict(original="src1", edited="rep1", take_edit=["yellow hood"],
                 subjects=[dict(take_edit=["yellow hood"])], leave=["frame"]),
            dict(original="src1", edited="rep1", tracks=dict(take="h1"), leave=["frame"]),
        ):
            with self.assertRaises(ToolError):
                bind.expand(card, bad, root)

        # 5. Raw composite ABI stays unchanged: top-level leave still rejected by raw composite schema.
        self.assertIsNotNone(registry.misfit("composite", dict(original="src1", edited="rep1",
                                                               take_edit=["yellow hood"], leave=["frame"]), schema))

    def test_offer_export_emits_finish_args_only_for_complete_bound_layers(self):
        """offer_export emits finish_args={'final_run': video} alongside export_call only for complete,
        bound layers; raw draft_tint, unfinished layer_remove, and unbound intervals never receive finish_args."""
        import json
        import os
        import types
        from pathlib import Path
        from freedirector.video_agent.session import handles
        from freedirector.video_agent.workflow import layers
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            os.makedirs(folder / "spans", exist_ok=True)
            with open(folder / "spans" / "src1.json", "w") as fh:
                json.dump({"first": 0, "end": 48}, fh)
            box = types.SimpleNamespace(
                folder=folder,
                names={"composite", "export_video", "layer_remove", "draft_tint", "frames"},
                handles=handles.Handles(folder),
                unfinished_layers=set(),
                layer_exports={},
                planner=types.SimpleNamespace(origin="imported", cards={}),
                session=types.SimpleNamespace(a=types.SimpleNamespace(finish_edit=True)),
            )
            good = os.path.join(root, "comp.mp4")
            open(good, "w").close()
            # 1. Complete bound composite -> receives export_call AND finish_args.
            out_ok = layers.offer_export(box, "composite", {"original": "src1", "edited": "rep1"}, {"video": good})
            self.assertIn("export_call", out_ok)
            self.assertEqual(out_ok.get("finish_args"), {"final_run": good})
            # 2. Raw draft_tint -> never receives export_call or finish_args.
            out_draft = layers.offer_export(box, "draft_tint", {"source": "src1"}, {"draft": good})
            self.assertNotIn("finish_args", out_draft)
            self.assertNotIn("export_call", out_draft)
            # 3. Unfinished layer_remove with unseen patch -> never receives finish_args.
            out_unfin = layers.offer_export(box, "layer_remove", {"source": "src1"},
                                            {"draft": good, "patch": [{"video": "p.mp4"}]})
            self.assertNotIn("finish_args", out_unfin)
            self.assertNotIn("export_call", out_unfin)
            # 4. Complete layer with unbound source (no saved span) -> never receives finish_args.
            out_unbound = layers.offer_export(box, "composite", {"original": "src_other", "edited": "rep1"},
                                              {"video": good})
            self.assertNotIn("finish_args", out_unbound)
            self.assertNotIn("export_call", out_unbound)

    def test_review_matching_hygiene_stopword_guard_and_paraphrases(self):
        """Reviewer A F3 & F7: unordered bag-of-words requires >=2 non-stopword tokens; lexicon parity."""
        imported = recipes.Planner(TOOLS, native=False, file=True)
        generated = recipes.Planner(TOOLS, native=True, file=False)
        # Stopword-heavy 2-word cues must NOT trigger via bag-of-words on unrelated prose!
        self.assertNotIn("instance_removal", [c.key for c in imported.match("this is one of the best clips")])
        self.assertNotIn("track_subject", [c.key for c in imported.match("add a quiet music track")])
        self.assertNotIn("latent_object", [c.key for c in generated.match("move the team meeting to Friday")])
        # Material restyle ("into black leather") must NOT get a synthetic pigment-only boost
        self.assertNotIn("tint_preview", [c.key for c in imported.match("Turn the jacket into black leather.")])
        # Canonical/paraphrase parity: delivery cue, ZH compound colors, generated swap
        self.assertEqual([c.key for c in imported.match("delivery")][:1], ["delivery"])
        self.assertIn("tint_preview", [c.key for c in imported.match("把帽子改成藏青色")])
        self.assertIn("latent_object", [c.key for c in generated.match("swap the lamp for a vase")])
        self.assertIn("latent_object", [c.key for c in generated.match("把台灯换成花瓶")])

    def test_choose_camera_lookup_matches_auto_contract_and_allows_explicit_override(self):
        planner = recipes.Planner(TOOLS)
        card = planner.lookup("choose_camera")["recipes"]["choose_camera"]
        by_intent = planner.lookup("choose a fill for a moving camera")["recipes"]["choose_camera"]
        by_tool = planner.lookup("layer_remove")["methods"]["choose_camera"]
        for when in (card["when"], by_intent["when"], by_tool):
            self.assertIn("static, moving or track", when)
            self.assertIn("flow or keys", when)
            self.assertNotIn("moving or flow", when)
            self.assertNotIn("keys or track", when)
        self.assertEqual(card["defaults"], dict(camera="auto"))
        expanded = recipes.bind.expand(planner.cards["choose_camera"], dict(source="src", query="coat", camera="flow"), Path("."))
        self.assertEqual(expanded["camera"], "flow")

    def test_visible_background_hint_cross_references_instance_removal_only_when_applicable(self):
        imported = recipes.Planner(TOOLS, native=False, file=True)
        tip = imported.cards["visible_background"].tip
        self.assertNotIn("See instance_removal.", tip)
        # Generic removal: visible_background in top 3, instance_removal absent -> exact suffix appended.
        brief = "Remove the parked bicycle from the alley"
        self.assertEqual([c.key for c in imported.match(brief, limit=6)][:2],
                         ["visible_background", "unknown_background"])
        self.assertNotIn("instance_removal", [c.key for c in imported.match(brief, limit=6)])
        hint = imported.hint(brief)
        self.assertIn(tip + " See instance_removal.", hint)
        # Direct lookups and the card tip itself stay untouched.
        self.assertEqual(imported.lookup("visible_background")["recipes"]["visible_background"]["when"], tip)
        self.assertEqual(imported.lookup("layer_remove")["methods"]["visible_background"], tip)
        # Already present in top 3 -> no duplicate suffix.
        top3 = "Remove only one bicycle from the alley"
        self.assertIn("instance_removal", [c.key for c in imported.match(top3, limit=3)])
        self.assertNotIn(" See instance_removal.", imported.hint(top3))
        # Already present in related keys (matches[3:6]) -> no duplicate suffix.
        related = ("Remove and erase one car, reuse the background, fix missing background, "
                   "fix camera pan keyframe blend, and remove one")
        rel_keys = [c.key for c in imported.match(related, limit=6)]
        self.assertIn("visible_background", rel_keys[:3])
        self.assertIn("instance_removal", rel_keys[3:6])
        rel_hint = imported.hint(related)
        self.assertIn("Related keys if needed:", rel_hint)
        self.assertNotIn(" See instance_removal.", rel_hint)
        # Disabled layer_remove / disabled instance_removal / generated / unrelated controls -> no suffix.
        self.assertNotIn("See instance_removal.", recipes.Planner(TOOLS.keys() - {"layer_remove"}).hint(brief))
        without_inst = recipes.Planner(TOOLS, native=False, file=True)
        without_inst.cards.pop("instance_removal")
        self.assertNotIn("See instance_removal.", without_inst.hint(brief))
        self.assertNotIn("See instance_removal.", recipes.Planner(TOOLS, native=True).hint(brief))
        self.assertNotIn("See instance_removal.", imported.hint("Make the jacket red"))
        self.assertNotIn("See instance_removal.", imported.hint("Check audio sync for export"))

    def test_selection_locator_binding_and_honest_behind_seen_guidance(self):
        planner = recipes.Planner(TOOLS, native=False, file=True)
        loc = planner.lookup("locate_part")
        self.assertIn("ground.video", loc["recipes"]["locate_part"]["recovery"])
        self.assertIn("actual detector query", loc["recipes"]["locate_part"]["recovery"])
        self.assertIn("words describes intent", loc["recipes"]["locate_part"]["recovery"])
        self.assertIn("across shots, jobs or clocks", loc["recipes"]["locate_part"]["recovery"])
        inst = planner.lookup("instance_removal")
        self.assertIn("ground.video", inst["guidance"]["layers"])
        self.assertIn("dry_run next to args", inst["guidance"]["layers"])
        self.assertIn("first/end in valid job frames", inst["guidance"]["layers"])
        self.assertIn("shots=[[start,end]] in seconds", inst["guidance"]["layers"])
        self.assertIn("different instance of that query", inst["recipes"]["instance_removal"]["method"])
        self.assertIn("edit_subject.keep", inst["recipes"]["instance_removal"]["method"])
        self.assertIn("composite.keep", inst["recipes"]["instance_removal"]["method"])
        self.assertIn("also=", inst["recipes"]["instance_removal"]["method"])
        self.assertIn("protect=", inst["recipes"]["instance_removal"]["method"])
        for key in ("visible_background", "unknown_background", "choose_camera", "flow_fill"):
            rec = planner.lookup(key)["recipes"][key]["recovery"]
            self.assertIn("behind_seen", rec)
            self.assertIn("estimate", rec)
            self.assertTrue("retouch_call" in rec or "donor_retouch" in rec)
        drift = planner.lookup("flow_drift")["recipes"]["flow_drift"]["method"]
        self.assertIn("estimated coverage", drift)

    def test_open_span_and_story_beats_gate_on_import_video_and_plan_span(self):
        from freedirector.video_agent import controls

        all_controls = controls(agent.fn)
        full = recipes.Planner(TOOLS, file=True, controls=all_controls)
        self.assertEqual(len(TOOLS), 63)
        self.assertEqual(len(full.cards), 63)
        self.assertIn("open_span", full.controls)
        self.assertEqual(full.lookup("story_beats")["recipes"]["story_beats"]["direct"]["name"], "open_span")

        # import_video enabled without plan_span keeps open_span binding.
        imp_only = recipes.Planner({"import_video"}, file=True, controls=all_controls)
        self.assertIn("open_span", imp_only.controls)
        self.assertEqual(imp_only.lookup("story_beats")["recipes"]["story_beats"]["direct"]["name"], "open_span")

        # Neither import_video nor plan_span: neither open_span nor story_beats is offered.
        neither = recipes.Planner({"frames"}, file=True, controls=all_controls)
        self.assertNotIn("open_span", neither.controls)
        self.assertNotIn("story_beats", neither.cards)
        self.assertNotIn("story_beats", neither.lookup("inspect")["index"].get("inspect", ()))
        self.assertEqual(neither.lookup("story_beats")["recipes"], {})

        # plan_span enabled without import_video: open_span withheld; story_beats binds independently to plan_span.
        plan_only = recipes.Planner({"plan_span", "frames"}, file=True, controls=all_controls)
        self.assertNotIn("open_span", plan_only.controls)
        self.assertIn("story_beats", plan_only.cards)
        card = plan_only.lookup("story_beats")["recipes"]["story_beats"]
        self.assertEqual(card["tool"], "plan_span")
        self.assertNotIn("direct", card)
        self.assertEqual(card["tool_call"], dict(recipe="story_beats", args={}))
        self.assertIn("via plan_span", plan_only.hint("retime"))
        self.assertNotIn("open_span", plan_only.hint("retime"))

        # Toolbox with file_controls mirrors the same gating and dispatches story_beats to plan_span.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        send = Mock(return_value=dict(dry_run=True))
        session = SimpleNamespace(dir=root, a=SimpleNamespace(dry_run_only=False, video="clip.mp4"), run_tool=send)
        offered_plan = [t for t in agent.harness_tools() if t["function"]["name"] in ("plan_span", "frames")]
        box_plan = Toolbox(session, offered_plan, file_controls=agent.fn)
        self.assertNotIn("open_span", {t["function"]["name"] for t in box_plan.tools})
        with self.assertRaises(ToolError):
            box_plan.call("open_span", dict(first=0, end=22, scenes=[dict(before="x")]))
        box_plan.call("tool_call", dict(recipe="story_beats",
                                        args=dict(path="in.mp4", start=0, end=39, first_edit=5), dry_run=True))
        send.assert_called_once()
        self.assertEqual(send.call_args.args[0], "plan_span")

        offered_none = [t for t in agent.harness_tools() if t["function"]["name"] == "frames"]
        box_none = Toolbox(session, offered_none, file_controls=agent.fn)
        self.assertNotIn("open_span", {t["function"]["name"] for t in box_none.tools})
        self.assertNotIn("story_beats", box_none.planner.cards)
        with self.assertRaises(ToolError):
            box_none.call("tool_call", dict(recipe="story_beats", args=dict(path="in.mp4"), dry_run=True))

    def test_explicit_verify_topic_browse_includes_short_when_without_changing_other_lookups(self):
        full = recipes.Planner(TOOLS, file=True)
        for query, expected_paths in (
            ("verify", ["verify/motion", "verify/result"]),
            ("verify/motion", ["verify/motion"]),
            ("verify/result", ["verify/result"]),
            (" VERIFY/MOTION ", ["verify/motion"]),
        ):
            with self.subTest(query=query):
                res = full.lookup(query)
                self.assertEqual(list(res["index"]), expected_paths)
                ordered_keys = [k for keys in res["index"].values() for k in keys]
                self.assertEqual(list(res["when"]), ordered_keys)
                for key in ordered_keys:
                    self.assertEqual(res["when"][key], full.cards[key].tip)
                self.assertEqual(set(res["guidance"]), set(expected_paths))

        # Disabled verify tools never leak into index or when.
        frames_only = recipes.Planner({"frames"}, file=True)
        res_frames = frames_only.lookup("verify")
        self.assertEqual(list(res_frames["when"]), [k for keys in res_frames["index"].values() for k in keys])
        self.assertTrue(set(res_frames["when"]).issubset(frames_only.cards))
        self.assertNotIn("motion_check", res_frames["when"])

        none_enabled = recipes.Planner(set(), file=True)
        res_none = none_enabled.lookup("verify")
        self.assertEqual(res_none["index"], {})
        self.assertEqual(res_none["when"], {})

        # Normal menu, non-verify topics, raw search, exact key, and natural-language/unrelated queries stay unchanged.
        self.assertNotIn("when", full.lookup(""))
        for topic in ("inspect", "locate", "edit", "edit/compose", "recover", "deliver"):
            self.assertNotIn("when", full.lookup(topic))
        raw_verify = catalog.search(full, "verify")
        self.assertTrue(raw_verify)
        self.assertTrue(set(raw_verify).issubset(TOOLS))
        self.assertNotIn("when", raw_verify)
        exact = full.lookup("check_position")
        self.assertNotIn("when", exact)
        self.assertEqual(exact["recipes"]["check_position"]["when"], full.cards["check_position"].tip)
        self.assertNotIn("when", full.lookup("unrelated xyz query"))
        self.assertNotIn("when", full.lookup("check optical flow motion"))
