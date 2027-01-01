# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Optional recipes dispatch existing tools, keep source identity and report measured scope."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from freedirector import agent
from freedirector.harness import client, registry, TOOLS, ToolError
from freedirector.video_agent import recipes, Toolbox


class Evidence(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        (self.path/"spans").mkdir()
        for job in ("src", "child"):
            (self.path/"spans"/f"{job}.json").write_text(json.dumps(dict(
                target="A passer-by moves.", timeline=[dict(shot=1, first=3, end=30), dict(shot=2, first=30, end=51)])))
        self.calls = []
        self.session = SimpleNamespace(dir=str(self.path), allowed={"view_image"},
            a=SimpleNamespace(video="input", dry_run_only=False), run_tool=self.run_tool)
        self.box = Toolbox(self.session, agent.harness_tools())

    def run_tool(self, name, args):
        self.calls.append((name, args))
        if name == "view_image":
            return {"shown": args["path"]}
        schema = TOOLS[name].parameters
        self.assertFalse(registry.misfit(name, {k:v for k,v in args.items() if k!="dry_run"}, schema))
        if name == "make_mask" and not args.get("dry_run"):
            guard = {"protect": args["mask"]["protect"]} if "protect" in args["mask"] else {}
            return dict(source=args["source"], file_spec=dict(latent_file=f"{len(self.calls)}.pt", feather=0, **guard),
                        overlay="mask.png", coverage=dict(grid=[17, 32, 64], max=.1))
        if name == "frames":
            return dict(sheet="sheet.png")
        if name == "status":
            return {"jobs": {i: {"status": "failed" if i=="bad" else "done"} for i in args["jobs"]}}
        if name == "ground":
            return {"shots": [{"sheets":["one.png","two.png"], "verified": False}]}
        if name == "branch":
            return dict(status="done", job="new") if not args.get("dry_run") else {"dry_run": True}
        return {"dry_run": True}

    def call(self, key, **args):
        return self.box.call("tool_call", dict(name=self.box.planner.cards[key].tool, recipe=key, args=args))

    def measured_subject(self):
        samples = [dict(t=3/24, count=2, boxes=[[.1, .2, .4, .5, .78], [.6, .3, .9, .6, .67]]),
                   dict(t=13/24, count=0, boxes=[]),
                   dict(t=29/24, count=1, boxes=[[.5, .4, .8, .7, .69]])]
        self.session.run_tool = Mock(return_value=dict(video=client.video("src"), samples=samples))
        result = self.call("shot_subject", video="src", shot=1, query="a pot")
        self.session.run_tool = self.run_tool
        return result["box_ref"]

    def test_sampled_boxes_use_exact_job_frames_after_resolving_shots(self):
        ref = self.measured_subject()
        obj = dict(shot=1, box=dict(ref, rank=2), anchors=[dict(frame=29, box=ref)])
        self.call("mouth_reaction", source="src", **obj)
        self.call("compose_edits", source="src", regions=[obj])
        self.call("compose_edits", source="src", shot=1, box=dict(ref, rank=1))
        tracked, regions, single = [v for _, v in self.calls]
        for expanded in (tracked, regions["regions"][0]):
            self.assertEqual(expanded["first"], 3)
            self.assertEqual(expanded["box"], [.6, .3, .9, .6])
            self.assertEqual(expanded["anchors"], [dict(frame=29, box=[.5, .4, .8, .7])])
        self.assertEqual(single["regions"][0]["box"], [.1, .2, .4, .5])
        self.assertEqual(obj["anchors"][0]["box"], ref)
        self.assertEqual(obj["box"], dict(ref, rank=2))

    def test_recipe_and_raw_film_calls_resolve_the_same_measurement(self):
        ref = self.measured_subject()
        args = dict(box=dict(ref, rank=2), source="src", first=3, end=30)
        self.call("mouth_reaction", **args)
        name, bound = self.calls[-1]
        raw_bound = {k: v for k, v in bound.items() if k != "dry_run"}
        self.box.call("tool_call", dict(name=name, args=dict(raw_bound, **args), dry_run=bound.get("dry_run", False)))
        self.assertEqual(self.calls[-1], (name, bound))
        with self.assertRaisesRegex(ToolError, "this source"):
            self.box.call("tool_call", dict(name=name, args=dict(args, source="child")))
        with self.assertRaisesRegex(ToolError, "nope"):
            self.call("mouth_reaction", **args, nope=True)
        with self.assertRaisesRegex(ToolError, "mode"):
            self.box.call("tool_call", dict(name="edit_region", args=dict(args, mode="wrong")))
        self.assertEqual(len(self.calls), 2)

    def test_sampled_boxes_do_not_guess_identity_or_transfer_to_a_child(self):
        ref = self.measured_subject()
        plan = dict(source="src", shot=1, box=dict(ref, rank=1))
        for extra in [dict(source="child"), dict(first=4), dict(first=13), dict(box=ref),
                      dict(box=dict(ref, grow=1)), dict(anchors=[dict(frame=29, box=dict(ref, rank=2))]),
                      *(dict(box=dict(ref, rank=r)) for r in (0, -1, 3, True, "1", 1.0))]:
            with self.subTest(extra=extra), self.assertRaises(ToolError):
                self.call("mouth_reaction", **dict(plan, **extra))
        self.assertFalse(self.calls)

    def test_only_completed_flowedit_jobs_inherit_the_shot_plan(self):
        self.session.run_tool = Mock(side_effect=[
            dict(job="preview", dry_run=True), dict(job="queued", status="submitted"),
            dict(job="styled", status="cached")])
        for dry in (True, False, False):
            self.box.invoke("flowedit", dict(source="src", dry_run=dry))
        self.assertFalse(recipes.bind.span(self.path, "preview"))
        self.assertFalse(recipes.bind.span(self.path, "queued"))
        self.assertEqual(recipes.bind.span(self.path, "styled"), recipes.bind.span(self.path, "src"))

    def test_clean_plate_to_placement_retains_source_for_delivery(self):
        self.session.a.finish_edit = True
        (self.path/"spans"/"src.json").write_text(json.dumps(dict(
            first=3, end=51, timeline=[dict(shot=1, first=3, end=51)])))
        draft = dict(draft="/background.mp4", masks="/track.npz", cutout=True)
        self.session.run_tool = Mock(side_effect=[draft, dict(video="/result.mp4"), dict(frames=48)])
        cut = self.box.recipe("layer_remove", "visible_background", dict(source="src", query="case"), dry_run=False)
        self.assertIn("place_subject", cut["placement_tip"])
        placed = self.box.recipe("composite", "place_subject", dict(
            source="src", plate=cut["draft"], masks=cut["masks"], scale=.4, base_video="/tint.mp4"), dry_run=False)
        self.session.run_tool.assert_called_with("composite", dict(
            original="src", edited="/background.mp4", masks="/track.npz", base_video="/tint.mp4",
            place=dict(scale=.4, first=3, end=51)))
        self.assertEqual(placed["export_interval"], [3, 51])
        self.box.call("tool_call", placed["export_call"])
        self.session.run_tool.assert_called_with("export_video", dict(
            edited="src", start=3, frames=48, layer_video="/result.mp4"))

    def test_tint_to_composite_to_delivery_is_optional_and_reuses_original_span(self):
        self.session.a.finish_edit = True
        (self.path/"spans"/"src.json").write_text(json.dumps(dict(first=3, end=51, target="A garment.")))
        self.box.inherit_target("src", "new")
        args = dict(source="new", query="panel", rgb=[.2, .6, .3], source_rgb=[0, 0, 1])
        draft = dict(draft="/paint.mp4", masks="/paint.npz", frames_with_tint=.9)
        self.session.run_tool = Mock(side_effect=[draft, dict(video="/blend.mp4"), dict(frames=48)])
        preview = self.box.recipe("draft_tint", "tint_preview", args, dry_run=False)
        self.assertNotIn("export_call", preview)
        self.session.run_tool.assert_called_once_with("draft_tint", args)
        ready = preview["composite_call"]
        self.assertEqual(ready["name"], "composite")
        with self.assertRaises(ToolError):
            self.box.call("tool_call", dict(ready, name="export_video"))
        video = self.box.call("tool_call", ready)
        self.session.run_tool.assert_called_with("composite", dict(
            edited="/paint.mp4", original="new", masks="/paint.npz", grow=2))
        self.assertEqual(video["export_interval"], [3, 51])
        self.assertEqual(video["export_source"], "new")
        self.box.call("tool_call", video["export_call"])
        self.session.run_tool.assert_called_with("export_video", dict(
            edited="new", start=3, frames=48, layer_video="/blend.mp4"))

    def test_recipe_is_a_control_field_and_a_handle_read_does_not_run_an_edit(self):
        with self.assertRaisesRegex(ToolError, "outside args"):
            self.box.call("tool_call", dict(name="detect", args=dict(recipe="shot_subject", shot=1)))
        key = self.box.handles.save("export_video", "layer", dict(edited="src", start=0))
        result = self.box.call("tool_call", dict(name="export_video", reuse=key, dry_run=False))
        self.assertFalse(result["executed"])
        self.assertEqual(result["run_call"], dict(name="export_video", args={}, reuse=key))
        self.assertEqual(self.calls, [])

    def test_tint_reports_closest_pre_encode_paint_only_for_matching_sources(self):
        import numpy as np
        from freedirector.harness import client

        folder = self.path / "layers"
        folder.mkdir()
        self.session.a.finish_edit = True
        def preview(query, bits, job="src", width=8):
            mask = folder / "paint_example.npz"
            np.savez_compressed(mask, tint_shape=[1, 1, width], tint_source=job,
                                tint_bits=np.array([[[bits]]], np.uint8))
            draft = dict(draft="/paint.mp4", masks=str(mask), frames_with_tint=1)
            self.session.run_tool = Mock(return_value=draft)
            return self.box.invoke("draft_tint", dict(query=query, source=job, rgb=[.7, .2, .2]))

        with patch.object(client, "OUT", str(self.path)):
            self.assertNotIn("paint_overlap", preview("fabric", 0b11110000))
            self.assertNotIn("paint_overlap", preview("cloth", 0b11100000, job="child"))
            self.assertNotIn("paint_overlap", preview("cloth", 0b11100000, width=6))
            self.assertEqual(preview("strap", 0b00001111)["paint_overlap"]["changed_pixel_iou"], 0)
            match = preview("cloth", 0b11100000)["paint_overlap"]
            self.assertEqual(match["earlier_query"], "fabric")
            self.assertEqual(match["changed_pixel_iou"], .75)
            self.assertEqual(preview("cloth", 0b11100000)["paint_overlap"]["changed_pixel_iou"], 1)
            self.assertNotIn("paint_overlap", preview("blank", 0))
            self.assertNotIn("paint_overlap", preview("stale", 1, width=9))

    def test_tint_suggests_measured_source_colour_without_selecting_it(self):
        self.session.a.finish_edit = True
        args = dict(source="src", query="panel", rgb=[.7, .2, .2])
        draft = dict(draft="/paint.mp4", masks="/paint.npz", frames_with_tint=.3,
                     source_hues=[dict(rgb=[0, 0, 1], frame=0, xy=[.3, .4], sample_share=.2)])
        self.session.run_tool = Mock(return_value=draft)
        preview = self.box.invoke("draft_tint", args)
        self.assertIn("source_rgb", preview["colour_tip"])
        self.assertNotIn("source_rgb", args)
        neutral = self.box.invoke("draft_tint", dict(args, select="bright"))
        self.assertIn("omit source_rgb", neutral["colour_tip"])
        self.assertNotIn("as source_rgb", neutral["colour_tip"])
        self.assertNotIn("colour_tip", self.box.invoke("draft_tint", dict(args, source_rgb=[0, 0, 1])))

    def test_layer_suggestions_require_permission_available_tools_and_actual_output(self):
        args = dict(source="src", query="fabric", rgb=[.7, .2, .2])
        result = dict(draft="/paint.mp4", masks="/support.npz", frames_with_tint=.3)
        self.session.run_tool = Mock(return_value=result)
        self.assertEqual(self.box.invoke("draft_tint", args), result)
        self.session.a.finish_edit = True
        self.assertNotIn("composite_call", self.box.invoke("draft_tint", dict(args, dry_run=True)))
        self.session.run_tool.return_value = dict(result, frames_with_tint=0)
        self.assertIn("warning", self.box.invoke("draft_tint", args))
        self.session.run_tool.return_value = result
        self.box.names.remove("composite")
        self.assertEqual(self.box.invoke("draft_tint", args), result)
        self.assertNotIn("export_call", self.box.invoke("layer_remove", dict(source="src", query="fabric")))

    def _owned_retouch_fixture(self, source="src"):
        """Real temporary source record, full-grid owned layers, and valid masks for retouch tests."""
        import os, shutil, numpy as np
        from freedirector.codecs import viz
        out_root = self.path / "harness"
        jobs_root = self.path / "jobs"
        layers_dir = out_root / "layers"
        src_dir = jobs_root / source
        layers_dir.mkdir(parents=True, exist_ok=True)
        src_dir.mkdir(parents=True, exist_ok=True)
        src_vid = src_dir / "video.mp4"
        viz.write_video(str(src_vid), np.full((52, 32, 48, 3), 90, dtype=np.uint8), fps=24)
        (src_dir / "record.json").write_text(json.dumps({
            "job": {"id": source, "kind": "import"},
            "canvas": [48, 32, 52],
        }))
        draft = layers_dir / "draft.mp4"
        second = layers_dir / "second.mp4"
        manual = layers_dir / "manual.mp4"
        for p in (draft, second, manual):
            shutil.copyfile(src_vid, p)
        masks = layers_dir / "hole.npz"
        m = np.zeros((52, 32, 48), dtype=bool)
        m[:, 2:20, 2:34] = True
        np.savez_compressed(masks, hole=m, cutout_source=np.asarray(source))
        program = self.path / "program.json"
        program.write_text(json.dumps([
            {"tool": "layer_remove", "args": {"source": source}, "result": {"draft": os.path.abspath(str(draft))}},
            {"tool": "layer_retouch", "args": {"source": source, "draft": os.path.abspath(str(draft))},
             "result": {"draft": os.path.abspath(str(second))}},
            {"tool": "layer_retouch", "args": {"source": source, "draft": os.path.abspath(str(second))},
             "result": {"draft": os.path.abspath(str(manual))}},
        ]))
        self.session.program = str(program)
        self.session.made = {os.path.abspath(str(p)) for p in (draft, second, manual)}
        p_out = patch.object(client, "OUT", str(out_root))
        p_jobs = patch.object(client, "JOBS", str(jobs_root))
        p_out.start()
        p_jobs.start()
        self.addCleanup(p_jobs.stop)
        self.addCleanup(p_out.stop)
        return str(draft), str(second), str(manual), str(masks)

    def test_masked_retouch_chain_and_optional_retry_preserve_raw_access(self):
        self.session.a.finish_edit = True
        draft_path, second_path, manual_path, masks_path = self._owned_retouch_fixture("src")
        selected = dict(source="src", query="walker")
        draft = dict(draft=draft_path, masks=masks_path, unknown_region=dict(latent_file="/h.pt"))
        tool = self.session.run_tool = Mock(return_value=draft)
        proposal = self.box.invoke("layer_remove", selected)["retouch_call"]
        self.assertEqual(tool.call_count, 1)
        with self.assertRaisesRegex(ToolError, "patches"):
            self.box.call("tool_call", proposal)
        patches = [dict(keys=[[2, 1, 4, 30, 2, 16, 15]], frame=18)]
        with self.assertRaisesRegex(ToolError, "together"):
            self.box.call("tool_call", dict(proposal, args=dict(source="child", patches=patches)))
        tool.return_value = dict(dry_run=True)
        preview = self.box.call("tool_call", dict(proposal, args=dict(patches=patches)))
        limited = dict(source="src", draft=draft["draft"], masks=draft["masks"], patches=patches)
        tool.assert_called_with("layer_retouch", dict(limited, dry_run=True))
        self.assertNotIn("retouch_call", preview)
        tool.return_value = dict(draft=second_path)
        next_patch = self.box.call("tool_call", preview["prepared"])["retouch_call"]
        tool.assert_called_with("layer_retouch", limited)
        raw = dict(source="src", draft=second_path, patches=patches, out=manual_path)
        tool.return_value = dict(draft=manual_path)
        response = self.box.invoke("layer_retouch", raw)
        tool.assert_called_with("layer_retouch", raw)
        self.assertNotIn("retouch_call", response)
        tool.return_value = dict(dry_run=True)
        self.box.call("tool_call", response["guarded_retry"])
        tool.assert_called_with("layer_retouch", dict(limited, draft=second_path, dry_run=True))
        self.box.call("tool_call", dict(next_patch, args=dict(patches=patches)))
        tool.assert_called_with("layer_retouch", dict(limited, draft=second_path, dry_run=True))
        for change in (dict(source="child"), dict(draft="/other.mp4")):
            self.assertNotIn("guarded_retry", self.box.invoke("layer_retouch", dict(raw, **change)))

    def test_unseen_background_survives_local_repairs_and_stacking_until_replaced(self):
        self.session.a.finish_edit = True
        draft_path, second_path, manual_path, masks_path = self._owned_retouch_fixture("src")
        (self.path/"spans"/"src.json").write_text(json.dumps(dict(first=3, end=51)))
        draft = dict(draft=draft_path, masks=masks_path)
        tool = self.session.run_tool = Mock(return_value=dict(draft, patch=[None, {"video":"/gap.mp4"}]))
        args = dict(source="src", query="walker")
        offered = self.box.invoke("layer_remove", args)
        self.assertNotIn("export_call", offered)
        patches = [dict(keys=[[2, 1, 4, 30, 2, 16, 15]], frame=18)]
        tool.return_value = dict(dry_run=True)
        preview = self.box.call("tool_call", dict(offered["retouch_call"], args=dict(patches=patches)))
        tool.return_value = dict(draft=second_path)
        second = self.box.call("tool_call", preview["prepared"])
        self.assertNotIn("export_call", second)
        self.assertIn("inspect", second["next_step"].lower())
        tool.return_value = dict(draft=manual_path)
        third = self.box.invoke("layer_retouch", dict(source="src", draft=second["draft"], patches=patches))
        self.assertNotIn("export_call", third)
        tool.return_value = dict(video="/stack.mp4")
        stack = self.box.invoke("composite", dict(original="src", base_video=third["draft"], edited="/a.mp4"))
        self.assertNotIn("export_call", stack)
        tool.return_value = draft
        replaced = self.box.invoke("layer_remove", args)
        self.assertIn("export_call", replaced)
        tool.return_value = dict(draft=second_path)
        self.assertIn("export_call", self.box.call("tool_call", preview["prepared"]))

    def test_removal_take_retouch_requires_unchanged_local_inputs(self):
        from freedirector.harness import client
        self.session.a.finish_edit = True
        layer = self.path / "layers"
        layer.mkdir()
        draft, masks = layer / "take.mp4", layer / "masks.npz"
        self.session.run_tool = Mock(return_value=dict(take=str(draft), masks=str(masks)))
        with patch.object(client, "OUT", str(self.path)):
            for file in (draft, masks):
                draft.write_bytes(b"draft")
                masks.write_bytes(b"selection")
                reply = self.box.invoke("remove_by_layers", dict(source="src", query="cart"))
                key = reply["retouch_call"]["reuse"]
                self.assertEqual(self.box.handles.read(key)["value"]["draft"], str(draft))
                file.write_bytes(b"replaced")
                with self.assertRaisesRegex(ToolError, "draft or removal"):
                    self.box.handles.read(key)
            self.box.names.remove("layer_retouch")
            reply = self.box.invoke("remove_by_layers", dict(source="src", query="cart"))
            self.assertNotIn("retouch_call", reply)

    def test_contact_comparison_uses_real_draft_and_does_not_start_another_tool(self):
        self.session.a.finish_edit = True
        args = dict(source="src", query="cart", camera="track", protect=["person"])
        crossing = dict(indices=[7, 9, 12], crop=[.2, .1, .7, .9])
        stats = dict(crossing=crossing, overlap_with_hole_px=19)
        self.session.run_tool = Mock(return_value=dict(draft="/draft.mp4", foreground=stats))
        first = self.box.invoke("layer_remove", args)
        self.session.run_tool.assert_called_once()
        self.assertEqual(first["crossing_frames"], dict(video="/draft.mp4", ref="src", **crossing))
        self.assertIn("protect_mode", first["crossing_tip"])
        stats["overlap_with_hole_px"] = 0
        self.assertIn("protect_frames", self.box.invoke("layer_remove", args)["crossing_tip"])
        self.box.names.remove("frames")
        self.assertNotIn("crossing_frames", self.box.invoke("layer_remove", args))

    def test_unseen_layer_prepares_repair_without_export_or_mutating_settings(self):
        self.session.a.finish_edit = True
        args = dict(source="src", query="cart", camera="keys", parts=True, reach=16,
                    shots=[[0., 1.]], pick="surest", others=False)
        draft = dict(draft="/draft.mp4", unknown_region=dict(latent_file="/hole.pt"), camera="keys")
        self.session.run_tool = Mock(return_value=draft)
        result = self.box.invoke("layer_remove", args)
        preview = result["repair_call"]
        self.assertNotIn("export_call", result)
        self.assertTrue(preview["dry_run"])
        self.assertEqual(preview["name"], "remove_by_layers")
        self.assertEqual(self.box.handles.read(preview["reuse"])["value"], args)
        self.session.run_tool.assert_called_once()
        for extra in (dict(plate="/donor.png"), dict(out="/custom.mp4")):
            self.assertNotIn("repair_call", self.box.invoke("layer_remove", dict(args, **extra)))
        self.box.names.remove("remove_by_layers")
        self.assertNotIn("repair_call", self.box.invoke("layer_remove", args))

    def test_unfinished_removal_retains_the_draft_and_prepares_only_a_retry(self):
        self.session.a.finish_edit = True
        args = dict(source="src", query="cart", camera="auto", movers=["rider"], at=[[.3, .5, 0]])
        partial = dict(draft="/draft.mp4", source="src", unknown_share=.2)
        failed = dict(error="cannot fill", partial=partial)
        self.session.run_tool = Mock(return_value=failed)
        result = self.box.invoke("remove_by_layers", args)
        self.assertNotIn("export_call", result)
        self.assertEqual(result["partial"], partial)
        self.assertEqual(result["error"], failed["error"])
        preview = result["repair_call"]
        self.assertTrue(preview["dry_run"])
        self.assertEqual(preview["name"], "remove_by_layers")
        self.assertEqual(self.box.handles.read(preview["reuse"])["value"], args)
        self.assertIn("args.prompt", result["next_step"])
        self.session.run_tool.assert_called_once()
        self.assertNotIn("repair_call", self.box.invoke("remove_by_layers", dict(args, prompt="wall")))
        self.session.run_tool.return_value = dict(failed, partial=dict(partial, source="other"))
        self.assertNotIn("repair_call", self.box.invoke("remove_by_layers", args))

    def test_unresolved_pixels_prepare_a_drawing_of_only_those_pixels_beside_the_kept_take(self):
        """remove_by_layers drawing nothing (draw=False) names what no frame shows in unresolved: the take stays, and
        repair_call previews the same call with draw=True, its other inputs unchanged; with nothing unresolved there
        is nothing to draw and no repair_call."""
        self.session.a.finish_edit = True
        args = dict(source="src", query="cart", camera="auto", draw=False, at=[[.3, .5, 0]], shots=[[0., 1.]])
        unresolved = dict(share_of_hole=.25, unknown_share=.01, masks="/m.npz",
                          unknown_region=dict(latent_file="/hole.pt"), unknown_masks="/u.npz")
        layered = dict(source="src", take="/first.mp4", masks="/m.npz", unresolved=unresolved, behind_seen=.75)
        self.session.run_tool = Mock(return_value=layered)
        result = self.box.invoke("remove_by_layers", args)
        preview = result["repair_call"]
        self.assertEqual((preview["name"], preview["args"], preview["dry_run"]), ("remove_by_layers", {}, True))
        self.assertEqual(self.box.handles.read(preview["reuse"])["value"], dict(args, draw=True))
        self.assertEqual((result["take"], result["unresolved"], args["draw"]), ("/first.mp4", unresolved, False))
        self.assertIn("No model ran", result["unresolved_tip"])
        self.session.run_tool.assert_called_once()                     # prepared, not run
        # Empty drawings list preserves the accurate no-drawing message.
        self.session.run_tool.return_value = dict(layered, drawings=[])
        empty_draw = self.box.invoke("remove_by_layers", args)
        self.assertTrue(empty_draw["unresolved_tip"].startswith("No model ran."))
        # Nonempty drawings list replaces the false no-model intro while keeping retouch and preview options.
        self.session.run_tool.return_value = dict(layered, drawings=[dict(video="/draw.mp4", look=dict(met=False))])
        rejected = self.box.invoke("remove_by_layers", args)
        self.assertTrue(rejected["unresolved_tip"].startswith(
            "A drawing was tried and rejected. This take uses the layer fill."))
        self.assertNotIn("No model ran", rejected["unresolved_tip"])
        self.assertIn("retouch_call", rejected["unresolved_tip"])
        self.assertIn("repair_call", rejected["unresolved_tip"])
        self.assertEqual((rejected["repair_call"]["name"], rejected["repair_call"]["dry_run"]),
                         ("remove_by_layers", True))
        for seen in (None, {}):
            self.session.run_tool.return_value = dict(layered, unresolved=seen)
            self.assertFalse({"repair_call", "unresolved_tip"} & self.box.invoke("remove_by_layers", args).keys())

    def test_filter_and_language(self):
        p = self.box.planner
        self.assertIn("track_subject", p.lookup("locate")["index"]["locate"])
        self.assertIn("review_flags", p.lookup("verify")["index"]["verify/result"])
        self.assertIn("check_progress", p.lookup("进度检查")["recipes"])
        self.assertIn("cross_shot_identity", p.lookup("同一人物")["recipes"])
        with self.assertRaises(ToolError):
            self.box.call("tool_call", {"name":"branch","recipe":"check_progress","args":{"source":"x"}})
        self.assertFalse(self.calls)

    def test_compose_displays_the_resolved_plan_once_and_full_can_show_it_again(self):
        seen = []

        def run(name, args):
            if name == "view_image":
                seen.append(args["path"])
                return {"shown": args["path"]}
            return dict(write_preview=dict(sheet="plan.png"), regions=[dict(name="one", counts=[1]*800)])

        self.session.run_tool = run
        params = dict(source="src", mode="compose", first=3, end=30, prompt="A boat.", dry_run=True,
                      regions=[dict(name="one", box=[0,0,.5,.5], kind="redraw")])
        first = self.box.invoke("edit_region", params)
        self.assertTrue(first["write_preview"]["attached"])
        details = self.box.call("tool_call", first["read_full_preview"])["value"]
        self.assertEqual(len(details["regions"][0]["counts"]), 800)
        self.assertFalse(self.box.invoke("edit_region", params)["write_preview"]["attached"])
        full = self.box.invoke("edit_region", params, full=True)
        self.assertTrue(full["write_preview"]["attached"])
        self.assertNotIn("read_full_preview", full)
        self.assertEqual(seen, ["plan.png", "plan.png"])
        self.session.allowed.clear()
        self.assertFalse(self.box.invoke("edit_region", params, full=True)["write_preview"]["attached"])

    def test_shortcut_inputs_are_separate_from_raw_masks_and_time_windows(self):
        hint = self.call("foreground_guard")["recipes"]["foreground_guard"]
        self.assertEqual(hint["inputs"], ["source", "query", "shot or first/end"])
        self.assertEqual(self.box.invoke("make_mask", None)["parameters"]["required"], ["source", "mask"])
        self.assertFalse(self.calls)
        self.call("foreground_guard", source="src", mask=dict(query="coat", shot=2))
        first = self.calls[-2]
        self.call("foreground_guard", source="src", query="coat", shot=2)
        self.assertEqual(first, self.calls[-2])
        with self.assertRaisesRegex(ToolError, "Conflicting"):
            self.call("foreground_guard", source="src", mask=dict(query="coat", shot=2), shot=1)
        with self.assertRaisesRegex(ToolError, "without a recipe"):
            self.call("foreground_guard", source="src", mask=dict(detector=dict(query="coat")))

    def test_choice_and_guard_reused_by_a_preview_and_only_one_explicit_run(self):
        q = self.call("locate_part", video="src", shot=1, words="cap")
        self.assertEqual(q["attached"],2)
        self.assertFalse(q["shots"][0]["verified"])
        self.assertEqual(self.calls[0][1]["judge"], "agent")
        self.assertEqual(self.calls[0][1]["shots"], [[3/24,30/24]])
        q = self.call("track_subject", source="src", shot=1, query="hat", near=[.35,.2,.5], fill=True)
        detect = self.calls[-2][1]["mask"]["detector"]
        self.assertEqual(detect["near"], [.35,.2,.5])
        self.assertNotIn("fill",detect)
        self.assertIn("selection_note",q)
        guard = self.call("foreground_guard", source="src", shot=1, query="hand")
        sweep = self.call("motion_envelope",track=q["track"],guard=guard["guard"],path=[[3,0,0],[21,.25,-.25]])
        area = self.calls[-2][1]["mask"]
        self.assertIn([-.25,.25], [p["shift"] for p in area["union"]])
        self.assertEqual(area["protect"]["latent_file"],guard["file_spec"]["latent_file"])
        self.assertTrue(all("feather" not in s for s in area["union"]))
        preview = self.call("move_tracked",envelope=sweep["envelope"])
        name, args = self.calls[-1]
        self.assertEqual(name,"branch")
        self.assertTrue(args["dry_run"])
        self.assertEqual(args["source"],"src")
        self.assertEqual(args["state_ops"][0]["dy"], [[3/24,0],[21/24,-.25]])
        self.assertEqual(args["state_ops"][0]["mask"]["latent_file"],q["file_spec"]["latent_file"])
        self.assertEqual(args["mask"]["protect"],area["protect"])
        self.box.call("tool_call",preview["prepared"])
        self.assertEqual(sum(name=="branch" and not a.get("dry_run") for name,a in self.calls),1)

    def test_picked_tracks_and_guards_do_not_fill_from_another_instance(self):
        for key in ("track_subject", "foreground_guard"):
            result = self.call(key, source="src", shot=1, query="hat", pick="leftmost", fill=True)
            detector = self.calls[-2][1]["mask"]["detector"]
            self.assertEqual(detector["pick"], "leftmost")
            self.assertNotIn("fill", detector)
            self.assertIn("selection_note", result)
        self.call("track_subject", source="src", shot=1, query="hat", all=True, fill=True)
        self.assertTrue(self.calls[-2][1]["mask"]["detector"]["fill"])

    def test_guard_uses_measured_frames_when_the_job_ends_early(self):
        target = self.call("track_subject", source="src", shot=1, query="hat")["track"]
        self.session.run_tool = Mock(return_value=dict(
            file_spec=dict(latent_file="hand.pt"), track_window=[3, 22], coverage=dict(grid=[7, 8, 8], max=.2)))
        args = dict(source="src", shot=1, query="hand")
        result = self.call("foreground_guard", **args)
        guard = self.box.handles.read(result["guard"])["value"]
        self.assertEqual((guard["first"], guard["end"]), (3, 22))
        with self.assertRaisesRegex(ToolError, "guard must cover"):
            self.call("motion_envelope", track=target, guard=result["guard"], path=[[3, .1, 0]])
        with self.assertRaisesRegex(ToolError, "near"):
            self.call("foreground_guard", **args, near=[.5, .5, 22/24])

    def test_detector_pixels_belong_to_the_source_and_recover_on_a_partial_cache_hit(self):
        from freedirector.vision import regions
        from freedirector.codecs import viz
        from freedirector.harness import tools
        from tests.vision.test_regions import Stand_in, take

        frames = take()[:22]
        n, h, w = frames.shape[:3]
        window = [0, .5]

        def observe(dry=False, **options):
            detector = dict(query="dog", track=True, grid="latent", within=window, **options)
            args = dict(source="src", mask=dict(detector=detector, time=window), overlay=False)
            result = registry.call("make_mask", args, dry_run=dry)
            return self.box.handles.describe("make_mask", args, result)

        with patch.object(client, "JOBS", str(self.path)), patch.object(client, "OUT", str(self.path)), \
             patch.object(tools, "_canvas", return_value=(w, h, n)), \
             patch.object(tools, "_device", return_value=("cpu", None, None)), \
             patch.object(tools, "_perception", return_value=Stand_in()), \
             patch.object(viz, "read_video", return_value=frames) as read:
            for job in ("src", "child"):
                Path(client.job_dir(job)).mkdir()
                Path(client.video(job)).touch()
            other = observe(video="child")
            read.assert_called_once_with(client.video("child"))
            self.assertIn("latent_file", other["file_spec"])
            self.assertTrue({"track", "track_window", "tracked_pixels"}.isdisjoint(other))
            self.assertEqual(self.box.handles.read(other["mask_ref"]["ref"])["kind"], "mask")

            measured = observe()
            pixels = Path(measured["tracked_pixels"])
            self.assertEqual(observe(video=client.video("src"))["track"], measured["track"])
            pixels.unlink()
            observe(dry=True)
            with patch.object(tools, "_device", return_value=None):
                offline = observe()
                self.assertIn("track", offline)
                self.assertNotIn("tracked_pixels", offline)
                self.assertIn("Grid only", offline["notes"][0]["detector"])
            self.assertFalse(pixels.exists())
            self.assertEqual(read.call_count, 2)
            restored = observe()
            self.assertEqual(restored["track_window"], [0, 12])
            self.assertEqual(restored["tracked_pixels"], str(pixels))
            self.assertEqual(regions.load_pixels(pixels).any((1, 2)).tolist(), [True]*12 + [False]*(n-12))
            self.assertEqual(observe()["track"], restored["track"])
            self.assertEqual(read.call_count, 3)

    def test_raw_latent_track_supplies_one_measured_reference_across_motion_and_branch(self):
        spec = dict(latent_file="subject.pt", protect=dict(latent_file="support.pt"))
        raw = dict(file_spec=spec, track_window=[4, 28], coverage=dict(grid=[8, 32, 64], max=.4))
        describe = self.box.handles.describe
        measured = describe("make_mask", dict(source="src"), raw)
        ref = measured["mask_ref"]
        self.assertEqual(ref, dict(ref=measured["track"]))
        self.assertNotIn("track", describe("make_mask", dict(source="src"),
                                          dict(raw, coverage=dict(grid=[8, 32, 64], max=0))))
        path = [[4, 0, 0], [11, .05, -.03]]
        args = dict(source="src", track=ref, path=path)
        dry = self.box.recipe("make_mask", "motion_envelope", args, dry_run=True)
        self.assertIn("dry_run=false", dry["note"])
        self.assertNotIn("envelope", dry)
        for alias in (dict(track=ref), dict(mask=ref), dict(track=measured["track"])):
            sweep = self.call("motion_envelope", path=path, **alias)
            area = self.box.handles.read(sweep["envelope"])["value"]
            self.assertEqual(area["track"], measured["track"])
            self.assertEqual(area["time"], [4/24, 28/24])
            self.assertEqual(area["mask"]["protect"], spec["protect"])
            self.box.call("tool_call", sweep["move_preview"])
            self.assertEqual(self.calls[-1][1]["state_ops"][0]["mask"], dict(latent_file="subject.pt"))
        with self.assertRaisesRegex(ToolError, "belongs to src"):
            self.call("motion_envelope", source="child", track=ref, path=path)
        with self.assertRaisesRegex(ToolError, "track_subject"):
            self.call("motion_envelope", track=dict(ref=ref["ref"], shift=[0, .1]), path=path)
        with self.assertRaisesRegex(ToolError, "Unexpected"):
            self.call("motion_envelope", mask=ref, track=ref, path=path)
        with self.assertRaisesRegex(ToolError, "motion_envelope"):
            self.call("move_tracked", source="src")
        with self.assertRaisesRegex(ToolError, "envelope handle"):
            self.call("move_tracked", source="src", envelope=ref)
        guard = self.call("foreground_guard", source="src", query="hand", shot=1)
        self.assertNotIn("track", guard)
        self.assertEqual(guard["mask_ref"], dict(ref=guard["guard"]))
        with self.assertRaisesRegex(ToolError, "track handle"):
            self.call("motion_envelope", track=guard["mask_ref"], path=path)

    def test_method_templates_follow_the_observation_and_preview_contracts(self):
        box = self.box
        cards = box.call("edit_recipe", dict(query="track_subject,motion_envelope,move_tracked,story_beats"))["recipes"]
        self.assertEqual(cards["story_beats"]["tool"], "plan_span")
        self.assertEqual(cards["move_tracked"]["tool_call"], dict(recipe="move_tracked", args={}, dry_run=True))
        self.assertFalse(self.calls)

        def fill(key, **values):
            return box.call("tool_call", dict(cards[key]["tool_call"], args=values))

        track = fill("track_subject", source="src", shot=1, query="skater")
        sweep = fill("motion_envelope", track=track["track"], path=[[6, 0, .2]])
        ready = fill("move_tracked", envelope=sweep["envelope"])
        self.assertTrue(self.calls[-1][1]["dry_run"])
        with self.assertRaisesRegex(ToolError, "belongs to src"):
            fill("move_tracked", source="child", envelope=sweep["envelope"])
        box.call("tool_call", ready["prepared"])
        self.assertEqual(sum(name == "branch" and not a.get("dry_run") for name, a in self.calls), 1)

    def test_motion_preview_names_its_parent_and_refuses_another_version(self):
        track = self.call("track_subject", source="src", shot=1, query="skater")["track"]
        path = [[6, 0, .2]]
        sweep = self.call("motion_envelope", source="src", track=track, path=path)
        preview = sweep["move_preview"]
        self.assertEqual(preview["args"], dict(source="src", envelope=sweep["envelope"]))
        self.box.call("tool_call", preview)
        self.assertEqual(self.calls[-1][1]["source"], "src")
        self.assertTrue(self.calls[-1][1]["dry_run"])
        count = len(self.calls)
        for key, values in (("motion_envelope", dict(track=track, path=path)),
                            ("move_tracked", dict(envelope=sweep["envelope"])),
                            ("lift_contact", dict(envelope=sweep["envelope"]))):
            with self.assertRaisesRegex(ToolError, r"belongs to src in \[3,30\).*track_subject"):
                self.call(key, source="child", **values)
        self.assertEqual(len(self.calls), count)

    def test_lift_preserves_the_measured_path_guard_and_explicit_custom_branch(self):
        mover = self.call("track_subject", source="src", shot=1, query="dancer")
        guard = self.call("foreground_guard", source="src", shot=1, query="rail")
        path = [[3, 0, 0], [16, .05, -.2], [29, 0, -.03]]
        area = self.call("motion_envelope", track=mover["track"], guard=guard["guard"], path=path)
        self.calls.clear()
        template = self.box.planner.lookup("lift_contact")["recipes"]["lift_contact"]["tool_call"]
        for step in (2, 1, 6):
            options = {} if step == 2 else dict(start=step)
            preview = self.box.call("tool_call", dict(template, args=dict(envelope=area["envelope"], **options)))
            args = self.box.handles.resolve(**preview["prepared"])
            self.assertEqual((args["source"], args["prompt"], args["start"]), ("src", "A passer-by moves.", step))
            self.assertEqual(bool(args.get("start_reason")), step != 2)
            self.assertEqual(args["time"], [3/24, 30/24])
            self.assertEqual(args["mask"], area["file_spec"])
            self.assertEqual(args["mask"]["protect"]["latent_file"], guard["file_spec"]["latent_file"])
            self.assertEqual(args["state_ops"], [dict(type="move", fill="auto",
                mask=dict(latent_file=mover["file_spec"]["latent_file"]),
                dx=[[t/24, x] for t, x, _ in path], dy=[[t/24, y] for t, _, y in path])])
        raw = dict(args, prompt="A different pose.", start_reason="Keep the landing pose.", preview_at=[6])
        self.call("lift_contact", **raw)
        self.assertEqual(self.calls[-1], ("branch", dict(raw, dry_run=True)))
        self.assertEqual(len(self.calls), 4)
        self.assertTrue(all(name == "branch" and a["dry_run"] for name, a in self.calls))

    def test_measured_move_and_two_other_regions_share_one_cpu_branch_preview(self):
        import numpy as np

        job = self.path / "src"
        job.mkdir()
        record = dict(canvas=[320, 192, 56], job=dict(kind="repair", id="src", start=3))
        (job / "record.json").write_text(json.dumps(record))
        cells = np.zeros((17, 12, 20), dtype=bool)
        cells[:, 6:10, 8:12] = True
        np.save(job / "body.npy", cells)
        track = self.box.handles.describe("make_mask", dict(source="src"), dict(
            file_spec=dict(latent_file=str(job / "body.npy"), feather=0), track_window=[3, 29],
            coverage=dict(grid=list(cells.shape), max=.1)))["track"]

        def run(name, args):
            dry = args.pop("dry_run", False)
            if name == "make_mask":
                args["overlay"] = False
            else:
                self.assertEqual(name, "branch")
                self.assertTrue(dry)
            return registry.call(name, args, dry_run=dry)

        self.session.run_tool = Mock(side_effect=run)
        with patch.object(client, "JOBS", str(self.path)), patch.object(client, "OUT", str(self.path)):
            area = self.call("motion_envelope", track=track, path=[[3, 0, 0], [13, 0, -.25]], scale=.8)
            lift = self.call("lift_contact", envelope=area["envelope"], start=6, fill="knn", id="solo")
            detail = dict(name="detail", mask=dict(box=[0, 0, .2, .3]), shot=2, start=4)
            raw = dict(source="src", mask=dict(box=[.8, .6, 1, 1]), time=[30/24, 51/24], start=3,
                       start_reason="Keep the layout while changing texture.")
            saved = self.box.invoke("branch", dict(raw, dry_run=True))["prepared"]
            move = dict(name="lift", envelope=area["envelope"], start=6, fill="knn", phrase="passer-by")
            joint = self.call("staggered_edits", source="src", id="joint", keep_audio=False,
                              edits=[move, detail, dict(name="saved", reuse=saved["reuse"])])
            self.assertEqual([c.args[0] for c in self.session.run_tool.call_args_list],
                             ["make_mask", "branch", "branch", "branch"])
            self.assertEqual([r["span"] for r in joint["render_regions"]], [[5, 26], [30, 51], [30, 51]])
            self.assertEqual(joint["submit"]["start"], 3)
            solo = self.box.handles.resolve(**lift["prepared"])
            combined = self.box.handles.resolve(**joint["prepared"])
            self.assertFalse(combined["keep_audio"])
            region = combined["edits"][0]
            self.assertEqual(region, dict(name="lift", mask=solo["mask"], state_ops=solo["state_ops"],
                                          start=6, time=[5/24, 26/24], region_bias=[dict(phrase="passer-by")]))
            self.assertTrue(region["state_ops"][0]["from_visible"])
            self.assertEqual(region["state_ops"][0]["scale"], .8)
            self.assertEqual(region["state_ops"][0]["fill"], "knn")
            self.assertIn("envelope", move)
            with self.assertRaisesRegex(ToolError, "kept the states"):
                self.call("lift_contact", envelope=area["envelope"], start=1)

    @patch("freedirector.harness.tools._canvas", return_value=[320, 192, 56])
    def test_measured_regions_reject_conflicting_settings_and_unsafe_windows(self, canvas):
        def measure(first, end):
            track = self.call("track_subject", source="src", query="bird", first=first, end=end)["track"]
            return self.call("motion_envelope", track=track, path=[[first, 0, -.2]])["envelope"]

        region = dict(name="flight", envelope=measure(3, 30))
        short, cut = measure(3, 5), measure(20, 38)
        self.calls.clear()
        for bad in (dict(start=0), dict(start=True), dict(start=8), dict(mask={}), dict(state_ops=[]),
                    dict(fill="knn_hold"), dict(path=[[3, 0, .4]]), dict(time=[0, 1]), dict(scale=.5)):
            with self.subTest(bad=bad), self.assertRaises(ToolError):
                self.call("lift_contact", envelope=region["envelope"], **bad)
            with self.subTest(bad=bad), self.assertRaises(ToolError):
                self.call("staggered_edits", source="src", edits=[dict(region, **bad)])
        with self.assertRaisesRegex(ToolError, "belongs to src"):
            self.call("staggered_edits", source="child", edits=[region])
        with self.assertRaisesRegex(ToolError, r"flight on src \[3,5\).*no complete latent group"):
            self.call("staggered_edits", source="src", edits=[dict(region, envelope=short)])
        with self.assertRaisesRegex(ToolError, "cut at frame 30"):
            self.call("staggered_edits", source="src", edits=[dict(region, envelope=cut)])
        for bad in (dict(phrase="missing"), dict(shot=2), dict(source="child"), dict(reuse=region["envelope"])):
            with self.subTest(bad=bad), self.assertRaises(ToolError):
                self.call("staggered_edits", source="src", edits=[dict(region, **bad)])
        with self.assertRaisesRegex(ToolError, "motion_envelope"):
            self.call("lift_contact", source="src")
        self.assertFalse(self.calls)

    def test_tracking_selection_errors_explain_the_job_clock_and_picker(self):
        for bad, hint in [(dict(track=True), "latent grid"), (dict(pick=[[.3, .6, .5]]), "near="),
                          (dict(near=[.3, .6, 12]), r"\[3,30\)"),
                          (dict(fill="auto"), "true or false"), (dict(near=[.3, .6, .5], exclude=["dog"]), "protect")]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ToolError, hint):
                self.call("track_subject", source="src", shot=1, query="cat", **bad)
        self.assertFalse(self.calls)

    def test_paths_are_scoped_and_cannot_use_the_wrong_handle(self):
        with self.assertRaises(ToolError):
            self.call("track_subject",source="src",shot=1,query="dog",near=[.3,.6,4])
        with self.assertRaises(ToolError):
            self.call("track_subject",source="src",shot=1,query="dog",near=[.3,.6,.5],all=True)
        track = self.call("track_subject",source="src",shot=1,query="dog")["track"]
        guard = self.call("foreground_guard",source="child",shot=1,query="post")["guard"]
        with self.assertRaises(ToolError):
            self.call("motion_envelope",track=track,path=[[6,0,.2]],guard=guard)
        for path in ([[30,0,.1]], [[12,0,.1],[4,0,.1]], [[7,0,0]], [[10,3,.5]]):
            with self.assertRaises(ToolError):
                self.call("motion_envelope",track=track,path=path)
        with self.assertRaises(ToolError):
            self.call("move_tracked",envelope=track)
        self.assertFalse(any(n=="branch" for n,_ in self.calls))

    def test_hue_selection_belongs_to_a_measured_track_and_accepts_wrapping(self):
        with self.assertRaisesRegex(ToolError, "track_subject"):
            self.box.invoke("detect", dict(video="src", query="fabric", hue=[330, 40]))
        args = dict(source="src", shot=1, query="fabric")
        self.call("track_subject", **args, hue=[330, 40], min_chroma=8)
        detector = self.calls[-2][1]["mask"]["detector"]
        self.assertEqual((detector["hue"], detector["min_chroma"]), ([330, 40], 8))
        for bad in (dict(hue=[-1, 30]), dict(hue=[False, 300]), dict(hue=[180]),
                    dict(min_chroma=1), dict(hue=[10, 180], min_chroma=-1)):
            with self.assertRaisesRegex(ToolError, "CIE Lab"):
                self.call("track_subject", **args, **bad)

    def test_scale_reserves_both_footprints_and_is_forwarded_to_the_same_move(self):
        q = self.call("track_subject", source="src", shot=1, query="coat", dilate=0)
        for args in (dict(scale=.4), dict(scale=1.4, path=[[3, .12, -.1]], local=False)):
            sweep = self.call("motion_envelope", track=q["track"], **args)
            mask = self.calls[-2][1]["mask"]
            self.assertEqual(mask["union"][-1]["scale"], args["scale"])
            self.assertNotIn("scale", mask["union"][0])
            self.call("move_tracked", envelope=sweep["envelope"])
            sent = self.calls[-1][1]
            op, = sent["state_ops"]
            self.assertTrue(op["from_visible"] and sent["keep_audio"])
            self.assertEqual(op["scale"], args["scale"])
            self.assertEqual(op["dx"][0][1], args.get("path", [[3, 0, 0]])[0][1])
            with self.assertRaisesRegex(ToolError, "scale"):
                self.call("move_tracked", envelope=sweep["envelope"], scale=.5)
        for bad in (0, -2, [], True):
            with self.assertRaisesRegex(ToolError, "scale"):
                self.call("motion_envelope", track=q["track"], scale=bad)

    def test_local_motion_uses_matching_timed_shifts_and_can_move_the_visible_parent(self):
        q = self.call("track_subject", source="src", shot=1, query="coat", dilate=0, min_share=.3)
        detector = self.calls[-2][1]["mask"]["detector"]
        self.assertEqual((detector["dilate"], detector["min_share"]), (0, .3))
        path = [[3, 0, 0], [21, .25, -.25], [28, 0, 0]]
        sweep = self.call("motion_envelope", track=q["track"], path=path, local=True)
        mask = self.calls[-2][1]["mask"]
        self.assertEqual(len(mask["union"]), 2)
        self.assertNotIn("dilate", mask)
        self.assertEqual(mask["union"][1]["shift_path"], [[3/24, 0, 0], [21/24, -.25, .25], [28/24, 0, 0]])
        self.call("move_tracked", envelope=sweep["envelope"], from_visible=True)
        op, = self.calls[-1][1]["state_ops"]
        self.assertTrue(op["from_visible"])
        self.assertEqual(op["dx"], [[t/24, x] for t, x, y in path])
        self.assertEqual(op["dy"], [[t/24, y] for t, x, y in path])
        with self.assertRaisesRegex(ToolError, "local"):
            self.call("motion_envelope", track=q["track"], path=path, local="false")
        with self.assertRaisesRegex(ToolError, "min_share"):
            self.call("track_subject", source="src", shot=1, query="coat", min_share=10)

    def test_film_masks_retain_the_original_grid_without_transcribing_paths(self):
        guard = self.call("foreground_guard",source="src",shot=1,query="post")
        ref = guard["mask_ref"]
        self.assertEqual(ref, {"ref":guard["guard"]})
        part = dict(name="mark",box=[.3,.3,.6,.6],protect=ref)
        preview = self.call("compose_edits",source="src",shot=1,regions=[part])
        self.assertEqual(self.calls[-1][1]["regions"][0]["protect"],guard["file_spec"])
        self.assertEqual(part["protect"],ref)
        self.box.call("tool_call",preview["prepared"])
        self.assertEqual(self.calls[-1][1]["regions"][0]["protect"],guard["file_spec"])
        for field in ("protect","region","attenuate"):
            args = dict(source="src",**{field:ref})
            self.assertEqual(self.box.handles.resolve("edit_region",args)[field],guard["file_spec"])
            self.assertEqual(self.box.handles.resolve("branch",args)[field],ref)
        with self.assertRaisesRegex(ToolError, r"regions\[0\]\.protect .* on src.*this source .*child"):
            self.call("compose_edits",source="child",shot=1,regions=[part])
        with self.assertRaisesRegex(ToolError,"this source"):
            self.call("compose_edits",source="src",shot=1,regions=[dict(part,protect=dict(ref,feather=1))])
        with self.assertRaises(ToolError):
            self.call("compose_edits",source="src",shot=1,regions=[dict(part,protect={"ref":"unknown"})])

    def test_feature_shift_binds_parent_sidecar_path_and_valid_job_frames(self):
        from freedirector.harness import client
        path = self.path / "masks" / "subject_px.npz"
        path.parent.mkdir()
        path.write_bytes(b"observed")
        pixel = str(path)
        with patch.object(client, "OUT", str(self.path)):
            measured = self.box.handles.describe("make_mask", dict(source="src"), dict(
                file_spec=dict(latent_file="measured.pt"), track_window=[4, 30], tracked_pixels=pixel,
                coverage=dict(grid=[14, 32, 64], max=.2)))
            ref = measured["mask_ref"]
            keys = [[4, 0, 0], [13, .03, -.04], [28, 0, 0]]
            area = self.call("motion_envelope", track=ref, path=keys)["envelope"]

            def read(name, args):
                self.assertEqual(name, "frames")
                self.assertEqual(args["ref"], "src")
                self.assertEqual(args["tracked_pixels"], pixel)
                rows = [dict(frame=round(t * 24)) for t in args["times"]]
                return dict(sheet="contact.png", displacement=dict(canvas=[800, 600], samples=rows, note="pixels"))

            self.session.run_tool = Mock(side_effect=read)
            evidence = self.call("check_shift", video="child", envelope=area)
            samples = evidence["displacement"]["samples"]
            self.assertEqual([x["frame"] for x in samples], [4, 13, 28])
            self.assertEqual(samples[1]["requested_px"], [24, -24])
            contact = self.call("check_clearance", video="child", envelope=area)
            self.assertEqual([f for sheet in contact["sheets"] for f in sheet["frames"]],
                             [4, 5, 12, 13, 14, 27, 28, 29])
            direct = self.call("check_shift", video="child", track=ref, at=[8])
            self.assertNotIn("requested_px", direct["displacement"]["samples"][0])
            with self.assertRaisesRegex(ToolError, "ref=src"):
                self.call("check_shift", video="child", track=ref, ref="other", at=[6])
            with self.assertRaisesRegex(ToolError, "inside the measured track"):
                self.call("check_shift", video="child", envelope=area, at=[30])
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ToolError, "changed tracked_pixels"):
                self.call("check_shift", video="child", track=ref, at=[9])
            self.assertEqual(self.box.handles.read(measured["track"])["kind"], "track")

    def test_story_and_contact_frames_never_cross_named_shot(self):
        sheet = self.call("check_clearance", video="child",ref="src",shot=1,at=[3,29])
        self.assertEqual(sheet["sheets"][0]["frames"],[3,4,28,29])
        self.assertEqual(self.calls[-1][1]["times"],[f/24 for f in [3,4,28,29]])
        with self.assertRaises(ToolError):
            self.call("check_clearance",video="child",ref="src",shot=1,at=[30])
        edge = self.call("check_clearance", video="child", ref="src", first=10, end=42, at=[29])
        self.assertEqual(edge["sheets"][0]["frames"], [28, 29])
        result = self.call("check_story",video="child",ref="src",shot_ids=[1,2])
        self.assertEqual(result["sheets"][0]["frames"],[3,16,29,30,40,50])
        with self.assertRaises(ToolError):
            self.call("check_attribute",video="child",ref="src",shot=1)
        self.call("check_preservation",edited="child",parent="src",shot=2)
        self.assertEqual(self.calls[-1][1]["end"],51)
        with patch("freedirector.harness.client.record", return_value={"canvas": [320, 160, 51]}):
            with self.assertRaises(ToolError):
                self.call("check_story",video="child",ref="src",at=[51])

    def test_comparison_reports_local_only_images(self):
        self.session.a.keep_images = 0
        result = self.call("check_story", video="child", ref="src", shot=1)
        self.assertFalse(result["images_attached"])
        self.assertTrue(result["sheets"])
        self.assertIn("disabled", result["note"])

    def test_motion_uses_pixel_ellipses_and_trackable_centers_only(self):
        self.call("motion_check",edited="child",first=10,end=14,reference_box=[10,10,30,30],
                  target_box=[40,80,60,90],travel=[6,-3])
        q = self.calls[-1][1]
        self.assertEqual(q["anchors"],[[20,20],[22,19],[24,18]])
        self.assertEqual(q["targets"],[[30,65,10,5]])
        box=[.2,.25,.4,.5,.9]
        self.session.run_tool=Mock(side_effect=[
            {"samples":[dict(t=.5,boxes=[box]),dict(t=1.,boxes=[box,box])]},
            {"samples":[dict(t=.5,boxes=[[.4,.15,.6,.4,.9]]),dict(t=1.,boxes=[box])]}])
        check=self.call("check_position",video="child",ref="src",shot=1,query="dog")
        self.assertEqual(check["frame_dx_dy"],[[12,.2,-.1]])
        self.assertEqual(check["ambiguous_or_missing"],[24])

    def test_progress_hint_and_history_retry_use_one_explicit_plan_per_candidate(self):
        hint = self.box.planner.hint("audit execution")
        card = self.box.planner.lookup("check_progress")["recipes"]["check_progress"]
        self.assertEqual(card["inputs"], ["source", "plan"])
        self.assertIn('tool_call(recipe="check_progress", args={"source":', hint)
        self.assertIn('"plan"', hint)
        args = dict(source="src", edits=[dict(name="turn", time=[0, 1])])
        plan = self.box.handles.save("branch", "preview", args)
        trace = [dict(tool="branch", arguments=args, result=dict(job="child"))]
        (self.path / "program.json").write_text(json.dumps(trace))
        history = self.box.call("tool_call", dict(recipe="check_progress", args=dict(source="child")))
        self.assertNotIn("on_selected_path", history)
        self.assertNotIn(plan, history["plan_hint"])
        retry, _ = json.JSONDecoder().raw_decode(history["plan_hint"].split("args=")[1])
        self.assertEqual(retry["source"], "child")
        self.assertIn("plan", retry)
        retry["plan"] = plan
        for source, here, elsewhere in [("child", ["turn"], []), ("src", [], ["turn"])]:
            result = self.box.call("tool_call", dict(card["tool_call"], args=dict(retry, source=source)))
            self.assertEqual(result["on_selected_path"], here)
            self.assertEqual(result["only_elsewhere"], elsewhere)
            self.assertEqual(result["no_confirmed_render"], [])
            self.assertEqual(result["visual_status"], "unverified")
        self.assertEqual([name for name, _ in self.calls], ["status"] * 3)

    def test_split_and_progress_distinguish_siblings_and_failed_jobs(self):
        parts=[dict(name=n,first=lo,end=hi,box=[0,0,.2,.2],kind="redraw")
               for n,lo,hi in [("lamp",3,20),("boat",20,40),("flag",40,50)]]
        inputs=dict(mode="compose", source="src", regions=parts, first=3,end=50,prompt="dock")
        h=self.box.handles
        split=h.describe("edit_region",inputs,{"error":"overlap"})
        single=split["part_previews"]["boat"]
        preview=self.box.call("tool_call",single)
        self.assertEqual(self.calls[-1][1]["first"],20)
        self.assertEqual(preview["write_scope"]["planned_count"],3)
        self.assertEqual(preview["write_scope"]["regions"],["boat"])
        self.assertEqual(h.read(preview["prepared"]["reuse"])["plan"],split["plan"])
        trace=[]
        for target,source,index in [("first","src",0),("second","src",1),("bad","second",2)]:
            trace.append(dict(tool="edit_region",arguments=dict(inputs,source=source,regions=[parts[index]]),
                              result=dict(job=target,issues=[dict(kind="seam",frames=[[25,26]])])))
        trace.append(dict(tool="branch",arguments=dict(source="second"),result=dict(job="child",status="submitted")))
        for marker in (dict(dry_run=True), dict(status="failed"), dict(error="failed checks")):
            trace.append(dict(tool="edit_region", arguments=dict(source="bad"), result=dict(job="second", **marker)))
        (self.path/"program.json").write_text(json.dumps({"program":trace}))
        out=self.call("check_progress",source="child",plan=split["plan"])
        self.assertEqual(out["on_selected_path"],["boat"])
        self.assertEqual(out["only_elsewhere"],["lamp"])
        self.assertEqual(out["no_confirmed_render"],["flag"])
        self.assertNotIn("accepted",out)
        with self.assertRaises(ToolError):
            self.call("check_progress",source="unrelated",plan=split["plan"])
        view=self.call("review_flags",video="second",kind="seam")
        self.assertEqual(view["sheets"][0]["frames"],[24,25,26])
        self.assertEqual(self.calls[-1][1]["ref"],"src")
        none=self.call("review_flags",video="second",kind="extra")
        self.assertEqual(none["frames"],[])
