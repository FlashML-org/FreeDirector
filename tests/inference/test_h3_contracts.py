# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""H3 execution contract tests: unambiguous calls, pixel lineage & manual export, retouch preview & donors, resume."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from freedirector import agent
from freedirector.codecs import viz
from freedirector.harness import TOOLS, ToolError, client
from freedirector.harness.composition import layertools
from freedirector.harness.registry import call
from freedirector.layers import retouching
from freedirector.video_agent import Toolbox, Video
from freedirector.video_agent.workflow import layers, subject


def _make_session(sess_dir, video=None, finish_edit=True):
    sess_dir = Path(sess_dir)
    sess_dir.mkdir(parents=True, exist_ok=True)
    a = types.SimpleNamespace(
        session=str(sess_dir),
        video=str(video) if video else None,
        take=None,
        reference=[],
        reference_video=[],
        docs=[],
        finish_edit=finish_edit,
        dry_run_only=False,
        keep_images=0,
        prompt_file=None,
        look_prompt_file=None,
        max_renders=0,
        max_hours=None,
        effort=None,
        code=False,
        plan_only=False,
        tools=None,
    )
    s = agent.Session(a)
    offered = agent.offered(agent.harness_tools() + agent.own_tools([]), finish_edit)
    v = Video(s, agent.fn, offered, direct_edit=False)
    s.video = v
    s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in v.tools}
    s.allowed = None
    return s, v


def _make_video(path, frames, fps=24):
    viz.write_video(str(path), frames, fps=fps, crf=8)
    return str(path)


def _make_sentinel_frames(n=10, h=48, w=64):
    """Asymmetric frame sequence where every (t, y, x) region has a distinct predictable color."""
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        frames[t, :, :, 0] = 20 + t * 18          # red encodes frame index t
        frames[t, :, :, 1] = np.linspace(30, 220, w, dtype=np.uint8)[None, :]  # green encodes x
        frames[t, :, :, 2] = np.linspace(30, 220, h, dtype=np.uint8)[:, None]  # blue encodes y
    return frames


class TestH3aUnambiguousCalls(unittest.TestCase):
    """H3a: mixed recipe+reuse, nested dry_run, mixed color+scene target, stale/mutated/cross-session handles."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="h3a_"))
        self.out_patch = mock.patch.object(client, "OUT", str(self.tmp / "out"))
        self.jobs_patch = mock.patch.object(client, "JOBS", str(self.tmp / "jobs"))
        self.out_patch.start()
        self.jobs_patch.start()
        os.makedirs(os.path.join(client.OUT, "layers"), exist_ok=True)
        os.makedirs(os.path.join(client.OUT, "masks"), exist_ok=True)
        self.src_mp4 = _make_video(self.tmp / "clip.mp4", np.full((12, 32, 48, 3), 80, np.uint8))
        self.session, self.video = _make_session(self.tmp / "sess", self.src_mp4, finish_edit=True)
        self.assertIsInstance(self.video, Video)

    def tearDown(self):
        self.jobs_patch.stop()
        self.out_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _tool_result(self, name, payload):
        return json.loads(self.session.tool_result(name, json.dumps(payload)))

    def test_mixed_recipe_and_reuse_valid_and_invalid_handles_incur_zero_writes(self):
        # Create valid preview, layer, and retouch handles without calling real harness.
        prev_key = self.video.handles.save("draft_tint", "preview", dict(source="job1", query="car", rgb=[0.1, 0.2, 0.8]))
        ret_key = self.video.handles.save("layer_retouch", "retouch", dict(source="job1", draft="/tmp/d.mp4", masks="/tmp/m.npz"))

        with mock.patch.object(self.session, "run_tool", wraps=self.session.run_tool) as spy:
            # Valid preview handle + recipe: returns error with canonical read-only inspection form, zero execution.
            res = self._tool_result("tool_call", dict(recipe="tint_preview", reuse=prev_key, args={}))
            self.assertIn("error", res)
            self.assertIn(f"tool_call(reuse={prev_key!r})", res["error"])
            self.assertIn("draft_tint preview", res["error"])
            self.assertIn(f"tool_call(reuse={prev_key!r}, args={{}})", res["error"])

            # Valid retouch handle + recipe: tells actor read-only form and patch preview form (not empty args execute).
            res_ret = self._tool_result("tool_call", dict(recipe="donor_retouch", reuse=ret_key, args={}))
            self.assertIn("error", res_ret)
            self.assertIn(f"tool_call(reuse={ret_key!r})", res_ret["error"])
            self.assertIn("patches", res_ret["error"])

            # Invalid/foreign handle + recipe: fails closed naming invalid handle, never offers bogus read form.
            res_bad = self._tool_result("tool_call", dict(recipe="tint_preview", reuse="0" * 20, args={}))
            self.assertIn("error", res_bad)
            self.assertIn("Unknown handle", res_bad["error"])
            self.assertNotIn("inspect this", res_bad["error"])

            # Only the outer tool_call dispatch ran; no underlying harness tool ever ran.
            self.assertEqual([c.args[0] for c in spy.call_args_list], ["tool_call", "tool_call", "tool_call"])

        # Canonical read-only inspection works cleanly with zero writes.
        inspected = self._tool_result("tool_call", dict(reuse=prev_key))
        self.assertIs(inspected.get("executed"), False)
        self.assertEqual(inspected["tool"], "draft_tint")
        self.assertEqual(inspected["run_call"], dict(name="draft_tint", reuse=prev_key, args={}))

    def test_nested_dry_run_rejected_unconditionally_across_recipe_raw_and_reuse(self):
        prev_key = self.video.handles.save("draft_tint", "preview", dict(source="job1", query="car", rgb=[0.1, 0.2, 0.8]))
        cases = [
            dict(recipe="tint_preview", args=dict(source="job1", query="car", rgb=[0.1, 0.2, 0.8], dry_run=True)),
            dict(recipe="tint_preview", args=dict(source="job1", query="car", rgb=[0.1, 0.2, 0.8], dry_run=False)),
            dict(name="draft_tint", args=dict(source="job1", query="car", rgb=[0.1, 0.2, 0.8], dry_run=True)),
            dict(name="draft_tint", reuse=prev_key, args=dict(dry_run=True)),
            dict(reuse=prev_key, args=dict(dry_run=False)),
        ]
        with mock.patch.object(self.video, "invoke") as inv:
            for payload in cases:
                res = self._tool_result("tool_call", payload)
                self.assertIn("error", res, msg=f"Expected rejection for {payload}")
                self.assertIn("outside args", res["error"])
            inv.assert_not_called()

    def test_target_mixing_color_with_scene_description_rejected_before_any_edit(self):
        bad_requests = [
            dict(query="yellow raincoat", target="red, keeping the trees and street unchanged", action="recolor"),
            dict(query="yellow raincoat", target="red, keeping the trees and street unchanged"),
            dict(query="yellow raincoat", target="dark blue raincoat while keeping everything else the same"),
            dict(query="white car", target="bright blue car on a wet road", action="recolor", how={"rgb": [0.1, 0.2, 0.8]}),
            dict(query="white car", target="red, keep background unchanged", action="recolor", how={"rgb": [0.8, 0.1, 0.1]}),
            dict(query="red umbrella", target="green umbrella; keep the rainy street unchanged"),
        ]
        with mock.patch.object(subject, "_open") as mock_open:
            for req in bad_requests:
                res = self._tool_result("edit_subject", req)
                self.assertIn("error", res, msg=f"Expected rejection for {req}")
                self.assertIn("context", res["error"])
            mock_open.assert_not_called()

        # Positive contrast: legitimate plain recolor, recolor with short color + rgb, restyle, and replace still plan!
        good_requests = [
            dict(query="yellow raincoat", target="dark blue", action="recolor", dry_run=True),
            dict(query="white car", target="cobalt blue", action="recolor", how={"rgb": [0.1, 0.2, 0.8]}, dry_run=True),
            dict(query="green toy", target="brushed brass", action="restyle", dry_run=True),
            dict(query="van", target="van with red spots", dry_run=True),
            dict(query="bench", target="a red wooden bicycle on the sidewalk", dry_run=True),
        ]
        with mock.patch.object(subject, "_open", return_value={"dry_run": True, "source": None}):
            for req in good_requests:
                res = self._tool_result("edit_subject", req)
                self.assertNotIn("error", res, msg=f"Unexpected rejection for {req}: {res}")

    def test_stale_mutated_cross_session_mismatched_and_empty_patch_handles_fail_closed(self):
        # 1. Layer file mutation invalidates handle before any write.
        layer_file = Path(client.OUT) / "layers" / "draft_a.mp4"
        layer_file.write_bytes(b"v1")
        h_layer = self.video.handles.save("layer_retouch", "retouch", dict(source="j1", draft=str(layer_file), masks=str(layer_file)))
        layer_file.write_bytes(b"v2_mutated")
        res_mut = self._tool_result("tool_call", dict(name="layer_retouch", reuse=h_layer,
                                                      args=dict(patches=[dict(keys=[[0, 1, 1, 10, 1, 10, 10]])]), dry_run=True))
        self.assertIn("error", res_mut)
        self.assertIn("changed", res_mut["error"].lower())

        # 2. Cross-session handle is unknown in a second session.
        layer_file.write_bytes(b"v3")
        h_s1 = self.video.handles.save("draft_tint", "preview", dict(source="j1", query="car", rgb=[0.1, 0.2, 0.8]))
        sess2, _ = _make_session(self.tmp / "sess2", self.src_mp4, finish_edit=True)
        res_cross = json.loads(sess2.tool_result("tool_call", json.dumps(dict(reuse=h_s1, args={}))))
        self.assertIn("Unknown handle", res_cross["error"])

        # 3. Mismatched tool on read AND execute fails closed.
        res_mis_read = self._tool_result("tool_call", dict(name="composite", reuse=h_s1))
        self.assertIn("error", res_mis_read)
        res_mis_exec = self._tool_result("tool_call", dict(name="composite", reuse=h_s1, args={}))
        self.assertIn("error", res_mis_exec)

        # 4. Empty required patch list on retouch handle fails closed before write.
        h_ret = self.video.handles.save("layer_retouch", "retouch", dict(source="j1", draft=str(layer_file), masks=str(layer_file)))
        for bad_args in ({}, {"patches": []}):
            res_empty = self._tool_result("tool_call", dict(name="layer_retouch", reuse=h_ret, args=bad_args, dry_run=True))
            self.assertIn("error", res_empty)
            self.assertIn("patches", res_empty["error"].lower())


class TestH3bLineageAndManualExport(unittest.TestCase):
    """H3b: unresolved layer manual_export_call without finish auto-eligibility, reimported child owners, raw draft refusal."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="h3b_"))
        self.runs_patch = mock.patch.object(agent, "RH", str(self.tmp))
        self.out_patch = mock.patch.object(client, "OUT", str(self.tmp / "runs" / "harness"))
        self.jobs_patch = mock.patch.object(client, "JOBS", str(self.tmp / "runs" / "jobs"))
        self.runs_patch.start()
        self.out_patch.start()
        self.jobs_patch.start()
        os.makedirs(os.path.join(client.OUT, "layers"), exist_ok=True)
        os.makedirs(client.JOBS, exist_ok=True)
        self.src_mp4 = _make_video(self.tmp / "clip.mp4", _make_sentinel_frames(12, 32, 48))
        self.session, self.video = _make_session(self.tmp / "sess", self.src_mp4, finish_edit=True)
        (Path(self.session.dir) / "spans").mkdir(exist_ok=True)

    def tearDown(self):
        self.jobs_patch.stop()
        self.out_patch.stop()
        self.runs_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _register_job(self, job_id, frames=12, first=2, end=10):
        jdir = Path(client.job_dir(job_id))
        jdir.mkdir(parents=True, exist_ok=True)
        _make_video(jdir / "video.mp4", _make_sentinel_frames(frames, 32, 48))
        (jdir / "record.json").write_text(json.dumps({"job": {"id": job_id, "kind": "import", "path": self.src_mp4},
                                                      "canvas": [48, 32, frames], "tail_frames": frames - end}))
        (Path(self.session.dir) / "spans" / f"{job_id}.json").write_text(
            json.dumps({"first": first, "end": end, "target": "scene"}))
        return job_id

    def test_unfinished_layers_offer_manual_export_without_auto_finish_and_retain_through_retouch_and_composite(self):
        src = self._register_job("src1", frames=12, first=2, end=10)
        d1 = _make_video(Path(client.OUT) / "layers" / "rem1.mp4", _make_sentinel_frames(12, 32, 48))
        d2 = _make_video(Path(client.OUT) / "layers" / "ret2.mp4", _make_sentinel_frames(12, 32, 48))
        d3 = _make_video(Path(client.OUT) / "layers" / "comp3.mp4", _make_sentinel_frames(12, 32, 48))
        m1 = str(Path(client.OUT) / "layers" / "hole1.npz")
        np.savez_compressed(m1, hole=np.zeros((12, 32, 48), bool))

        # 1. layer_remove with unknown_region -> unfinished, NO export_call/finish_args, YES manual_export_call.
        with mock.patch.object(self.session, "run_tool", return_value=dict(draft=d1, masks=m1, unknown_region={"latent_file": "/x.pt"})):
            r1 = self.video.invoke("layer_remove", dict(source=src, query="cone"))
        self.assertNotIn("export_call", r1)
        self.assertNotIn("finish_args", r1)
        self.assertIn("manual_export_call", r1)
        self.assertEqual(r1["export_source"], src)
        self.assertEqual(r1["export_interval"], [2, 10])
        self.assertNotIn(os.path.realpath(d1), self.video.layer_exports)
        self.assertIn((src, d1), self.video.unfinished_layers)

        # 2. layer_retouch descending from unfinished draft -> stays unfinished, gets manual_export_call only.
        with mock.patch.object(self.session, "run_tool", return_value=dict(draft=d2, frames=12)):
            r2 = self.video.invoke("layer_retouch", dict(source=src, draft=d1, patches=[dict(keys=[[2, 1, 1, 10, 1, 10, 10]])]))
        self.assertNotIn("export_call", r2)
        self.assertNotIn("finish_args", r2)
        self.assertIn("manual_export_call", r2)
        self.assertEqual(r2["export_source"], src)
        self.assertEqual(r2["export_interval"], [2, 10])
        self.assertIn("manual_export_call", r2["next_step"])
        self.assertNotIn(os.path.realpath(d2), self.video.layer_exports)
        self.assertIn((src, d2), self.video.unfinished_layers)

        # 3. composite descending from unfinished retouch -> stays unfinished, gets manual_export_call only.
        with mock.patch.object(self.session, "run_tool", return_value=dict(video=d3)):
            r3 = self.video.invoke("composite", dict(original=src, edited=d2, masks=m1))
        self.assertNotIn("export_call", r3)
        self.assertNotIn("finish_args", r3)
        self.assertIn("manual_export_call", r3)
        self.assertEqual(r3["export_source"], src)
        self.assertEqual(r3["export_interval"], [2, 10])
        self.assertNotIn(os.path.realpath(d3), self.video.layer_exports)

        # 4. Direct finish on unexported unfinished layer is REFUSED with accurate wording.
        self.session.made.update({os.path.abspath(d1), os.path.abspath(d2), os.path.abspath(d3)})
        fin_bad = json.loads(self.session.tool_result("finish", json.dumps(dict(report="done", final_run=d2))))
        self.assertIn("error", fin_bad)
        self.assertIn("unexported working-grid layer file", fin_bad["error"])
        self.assertIn("manual_export_call", fin_bad["error"])

        # 5. Reimported child owner with distinct visible span gets its own export_source & export_interval.
        child = self._register_job("child2", frames=12, first=1, end=9)
        dc = _make_video(Path(client.OUT) / "layers" / "rem_child.mp4", _make_sentinel_frames(12, 32, 48))
        with mock.patch.object(self.session, "run_tool", return_value=dict(draft=dc, masks=m1, patch=[{"video": "/g.mp4"}])):
            rc = self.video.invoke("layer_remove", dict(source=child, query="cone"))
        self.assertNotIn("export_call", rc)
        self.assertIn("manual_export_call", rc)
        self.assertEqual(rc["export_source"], child)
        self.assertEqual(rc["export_interval"], [1, 9])
        saved = self.video.handles.read(rc["manual_export_call"]["reuse"])["value"]
        self.assertEqual(saved, dict(edited=child, layer_video=dc, start=1, frames=8))

    def test_manual_export_execution_and_wrong_owner_and_raw_draft_refusal(self):
        src = self._register_job("src1", frames=12, first=2, end=10)
        other = self._register_job("other9", frames=12, first=0, end=12)
        d_ret = _make_video(Path(client.OUT) / "layers" / "ret_live.mp4", _make_sentinel_frames(12, 32, 48))
        d_tint = _make_video(Path(client.OUT) / "layers" / "tint_raw.mp4", _make_sentinel_frames(12, 32, 48))
        exported_out = _make_video(Path(client.OUT) / "exported_manual.mp4", _make_sentinel_frames(8, 32, 48))

        # Record real trace entries for layer_remove (unfinished) and draft_tint (raw preview).
        Path(self.session.program).write_text(json.dumps({
            "program": [
                {"tool": "layer_remove", "arguments": {"source": src, "query": "cone"},
                 "result": {"draft": d_ret, "unknown_region": {"latent_file": "/x.pt"}}},
                {"tool": "draft_tint", "arguments": {"source": src, "query": "cone", "rgb": [1, 0, 0]},
                 "result": {"draft": d_tint}},
            ],
            "jobs": [],
        }))
        self.session.made.add(os.path.abspath(d_ret))
        self.session.made.add(os.path.abspath(d_tint))
        self.video.unfinished_layers.add((src, d_ret))

        # Wrong owner refused with zero denoising.
        res_wrong = json.loads(self.session.tool_result(
            "export_video", json.dumps(dict(edited=other, layer_video=d_ret, start=2, frames=8))))
        self.assertIn("error", res_wrong)
        self.assertIn(src, res_wrong["error"])

        # Raw draft_tint path refused by export_video.
        res_raw = json.loads(self.session.tool_result(
            "export_video", json.dumps(dict(edited=src, layer_video=d_tint, start=2, frames=8))))
        self.assertIn("error", res_raw)
        self.assertIn("raw tint", res_raw["error"].lower())

        # Explicit manual_export_call on the verified owner exports and unlocks finish on the exported path.
        manual = layers._manual_export(self.video, "layer_remove", src, d_ret, {"draft": d_ret})["manual_export_call"]
        fake_export = {
            "edited": src, "layer_video": d_ret, "start": 2, "frames": 8,
            "views": {"edited": {"path": exported_out, "packets_verified": True, "video": {"frames": 8}}},
            "finish_args": {"final_run": exported_out},
        }
        with mock.patch.object(agent, "call_tool_cli", return_value=fake_export):
            exp_res = json.loads(self.session.tool_result("tool_call", json.dumps(manual)))
        self.assertNotIn("error", exp_res)
        fin_ok = json.loads(self.session.tool_result("finish", json.dumps(dict(report="verified", final_run=exported_out))))
        self.assertTrue(fin_ok.get("ok"))
        self.assertEqual(os.path.realpath(fin_ok["final_run"]), os.path.realpath(exported_out))


class TestH3cRetouchPreviewAndDonors(unittest.TestCase):
    """H3c: shared _patch_keys validation, metadata-only preview, padding/span exclusion, donor & offset semantics."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="h3c_"))
        self.runs_patch = mock.patch.object(agent, "RH", str(self.tmp))
        self.out_patch = mock.patch.object(client, "OUT", str(self.tmp / "runs" / "harness"))
        self.jobs_patch = mock.patch.object(client, "JOBS", str(self.tmp / "runs" / "jobs"))
        self.runs_patch.start()
        self.out_patch.start()
        self.jobs_patch.start()
        os.makedirs(os.path.join(client.OUT, "layers"), exist_ok=True)
        jdir = Path(client.job_dir("src1"))
        jdir.mkdir(parents=True, exist_ok=True)
        self.src_frames = _make_sentinel_frames(10, 48, 64)
        self.draft_frames = np.full((10, 48, 64, 3), 240, dtype=np.uint8)
        self.src_vid = _make_video(jdir / "video.mp4", self.src_frames)
        self.draft_vid = _make_video(Path(client.OUT) / "layers" / "draft.mp4", self.draft_frames)
        (jdir / "record.json").write_text(json.dumps({
            "job": {"id": "src1", "kind": "import", "path": self.src_vid},
            "canvas": [64, 48, 10],
            "tail_frames": 2,  # visible frames [0, 8), padding [8, 10)
        }))

    def tearDown(self):
        self.jobs_patch.stop()
        self.out_patch.stop()
        self.runs_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_preview_is_metadata_only_zero_decode_and_matches_patch_keys_and_excludes_padding(self):
        patches = [
            # Single-frame edit at frame 2 (must stay [2, 3], never infer an end frame)
            dict(keys=[[2, 8, 6, 28, 6, 28, 22, 8, 22]], offset=[10, 4], feather=0),
            # Held stationary interval crossing into alignment padding [6, 9] -> covered [6, 10], visible [6, 8]
            dict(keys=[[6, 4, 4, 24, 4, 24, 20, 4, 20], [9, 10, 8, 30, 8, 30, 24, 10, 24]],
                 draft=True, frame=1, offset=[5, 5], points=[4, 4, 24, 4, 24, 20], shutter=[2, 0, 0]),
        ]
        args = dict(source="src1", draft=self.draft_vid, patches=patches)
        with mock.patch.object(viz, "read_video", side_effect=AssertionError("dry_run must not decode video")):
            prev = call("layer_retouch", args, dry_run=True)

        self.assertTrue(prev["dry_run"])
        self.assertTrue(prev["geometry_available"])
        self.assertEqual(prev["canvas"], {"width": 64, "height": 48, "frames": 10})
        self.assertEqual(prev["visible_interval"], [0, 8])
        self.assertIn("proposed polygon support", prev["bounds_meaning"].lower())
        self.assertEqual(prev["constraints"], {"has_limit_masks": False, "match_tone": False})
        self.assertEqual(len(prev["patches"]), 2)

        p0, p1 = prev["patches"]
        self.assertEqual(p0["index"], 0)
        self.assertEqual(p0["donor_source"], "source")
        self.assertEqual(p0["donor_timing"], "same_time")
        self.assertEqual(p0["mapping"], "offset")
        self.assertFalse(p0["points_supersede_offset"])
        self.assertEqual(p0["key_count"], 1)
        self.assertEqual(p0["covered_interval"], [2, 3])
        self.assertEqual(p0["visible_interval"], [2, 3])
        self.assertEqual(p0["proposed_polygon_bounds_px"], [8.0, 6.0, 28.0, 22.0])

        self.assertEqual(p1["index"], 1)
        self.assertEqual(p1["donor_source"], "draft")
        self.assertEqual(p1["donor_timing"], "fixed_frame")
        self.assertEqual(p1["donor_frame"], 1)
        self.assertEqual(p1["mapping"], "points_affine")
        self.assertTrue(p1["points_supersede_offset"])
        self.assertEqual(p1["key_count"], 2)
        self.assertEqual(p1["covered_interval"], [6, 10])
        self.assertEqual(p1["visible_interval"], [6, 8])  # alignment padding [8, 10) excluded!
        self.assertEqual(p1["proposed_polygon_bounds_px"], [4.0, 4.0, 30.0, 24.0])
        self.assertTrue(p1["constraints"]["has_shutter"])

    def test_preview_with_missing_canvas_marks_geometry_unavailable_and_still_validates(self):
        patch = dict(keys=[[1, 4, 4, 24, 4, 24, 20]])
        prev = call("layer_retouch", dict(source="unknown_job", draft=self.draft_vid, patches=[patch]), dry_run=True)
        self.assertFalse(prev["geometry_available"])
        self.assertNotIn("canvas", prev)
        self.assertEqual(prev["patches"][0]["covered_interval"], [1, 2])
        # Non-increasing frames still rejected even without canvas grid!
        bad = dict(keys=[[4, 4, 4, 24, 4, 24, 20], [2, 4, 4, 24, 4, 24, 20]])
        with self.assertRaisesRegex(ToolError, "increase"):
            call("layer_retouch", dict(source="unknown_job", draft=self.draft_vid, patches=[bad]), dry_run=True)

    def test_session_subspan_narrows_retouch_preview_visible_interval(self):
        src_mp4 = _make_video(self.tmp / "clip.mp4", self.src_frames)
        sess, _ = _make_session(self.tmp / "sess_span", src_mp4, finish_edit=True)
        (Path(sess.dir) / "spans").mkdir(exist_ok=True)
        (Path(sess.dir) / "spans" / "src1.json").write_text(json.dumps({"first": 3, "end": 7}))
        patch = dict(keys=[[1, 4, 4, 24, 4, 24, 20], [8, 4, 4, 24, 4, 24, 20]])
        with mock.patch.object(agent, "call_tool_cli", side_effect=lambda name, a, prog, dry, cwd: call(name, a, dry_run=dry)):
            prev = json.loads(sess.tool_result(
                "tool_call", json.dumps(dict(name="layer_retouch",
                                             args=dict(source="src1", draft=self.draft_vid, patches=[patch]),
                                             dry_run=True))))
        self.assertEqual(prev["visible_interval"], [3, 7])
        self.assertEqual(prev["patches"][0]["covered_interval"], [1, 9])
        self.assertEqual(prev["patches"][0]["visible_interval"], [3, 7])

    def test_structural_errors_rejected_identically_in_preview_and_execution(self):
        bad_plate = str(self.tmp / "wrong_plate.png")
        Image.fromarray(np.zeros((20, 20, 3), np.uint8)).save(bad_plate)
        cases = [
            (dict(keys=[[3, 4, 4, 20, 4, 20, 20], [3, 4, 4, 20, 4, 20, 20]]), "increase"),
            (dict(keys=[[1, 4, 4, 20, 4, 20, 20], [2, 4, 4, 20, 4, 20, 20, 4, 20]]), "same number"),
            (dict(keys=[[1, 4, 4, 14, 4, 24, 4]]), "triangle"),  # collinear first 3 vertices
            (dict(keys=[[1, 4, 4, 30, 4, 12, 12, 4, 30]], points=[4, 4, 30, 4, 30, 30, 4, 30]), "convex"),
            (dict(keys=[[1, 4, 4, 20, 4, 20, 20]], frame=10), "donor frame"),
            (dict(keys=[[1, 4, 4, 20, 4, 20, 20]], plate=bad_plate, frame=0), "plate replaces"),
            (dict(keys=[[1, 4, 4, 20, 4, 20, 20]], plate=bad_plate), "plate must match"),
            (dict(keys=[[1, 4, 4, 20, 4, 20, 20]], shutter=[1, 2, 2.5]), "shutter"),
        ]
        for bad_patch, pattern in cases:
            args = dict(source="src1", draft=self.draft_vid, patches=[bad_patch])
            with self.assertRaisesRegex(ToolError, pattern, msg=f"dry_run missed {bad_patch}"):
                call("layer_retouch", args, dry_run=True)
            with self.assertRaisesRegex(ToolError, pattern, msg=f"live missed {bad_patch}"):
                call("layer_retouch", args, dry_run=False)

    def test_donor_modes_offset_sign_points_precedence_and_immutable_draft_reads(self):
        # 1. Single-frame edit writes ONLY frame 2 and leaves frame 1 & frame 3 untouched.
        #    Verify exact offset sign: donor = dest + offset = (x+16, y+8).
        poly = [[2, 10, 10, 26, 10, 26, 26, 10, 26]]
        res_off = call("layer_retouch", dict(source="src1", draft=self.draft_vid,
                                             patches=[dict(keys=poly, offset=[16, 8], feather=0)]))
        out_off = viz.read_video(res_off["draft"])
        self.assertEqual(res_off["applied"]["frames"], [2])
        self.assertGreater(res_off["applied"]["pixels"], 0)
        # Destination pixel (x=18, y=18) at t=2 should match source pixel (x=34, y=26) at t=2!
        np.testing.assert_allclose(out_off[2, 18, 18], self.src_frames[2, 26, 34], atol=8)
        # Frame 1 & frame 3 remain unchanged draft (240).
        np.testing.assert_allclose(out_off[1, 18, 18], [240, 240, 240], atol=3)
        np.testing.assert_allclose(out_off[3, 18, 18], [240, 240, 240], atol=3)

        # 2. Fixed donor frame=7 vs same-time source produces distinct frame-encoded red channel.
        res_fix = call("layer_retouch", dict(source="src1", draft=self.draft_vid,
                                             patches=[dict(keys=poly, frame=7, feather=0)]))
        out_fix = viz.read_video(res_fix["draft"])
        np.testing.assert_allclose(out_fix[2, 18, 18], self.src_frames[7, 18, 18], atol=8)
        self.assertGreater(int(out_fix[2, 18, 18, 0]) - int(out_off[2, 18, 18, 0]), 60)

        # 3. Plate PNG donor produces predictable plate pixels.
        plate_path = str(self.tmp / "plate.png")
        plate_img = np.full((48, 64, 3), [12, 210, 44], dtype=np.uint8)
        Image.fromarray(plate_img).save(plate_path)
        res_plate = call("layer_retouch", dict(source="src1", draft=self.draft_vid,
                                               patches=[dict(keys=poly, plate=plate_path, feather=0)]))
        out_plate = viz.read_video(res_plate["draft"])
        np.testing.assert_allclose(out_plate[2, 18, 18], [12, 210, 44], atol=8)

        # 4. points supersedes offset when both supplied.
        res_pts = call("layer_retouch", dict(
            source="src1", draft=self.draft_vid,
            patches=[dict(keys=poly, offset=[0, 0], points=[30, 20, 46, 20, 46, 36], feather=0)],
        ))
        out_pts = viz.read_video(res_pts["draft"])
        np.testing.assert_allclose(out_pts[2, 18, 18], self.src_frames[2, 28, 38], atol=8)

        # 5. Ordered writes accumulate in destination, while a subsequent draft=True patch reads IMMUTABLE input draft.
        #    Patch 0 paints [10..26, 10..26] on frame 2 from source (dark red ~56).
        #    Patch 1 reads draft=True from [10..26, 10..26] and writes onto [30..46, 10..26]: must read 240, NOT 56!
        p_first = dict(keys=[[2, 10, 10, 26, 10, 26, 26, 10, 26]], feather=0)
        p_second = dict(keys=[[2, 30, 10, 46, 10, 46, 26, 30, 26]], draft=True, offset=[-20, 0], feather=0)
        out_seq = retouching.retouch(self.src_frames, self.draft_frames, [p_first, p_second])
        np.testing.assert_allclose(out_seq[2, 18, 18], self.src_frames[2, 18, 18], atol=2)
        np.testing.assert_allclose(out_seq[2, 18, 38], [240, 240, 240], atol=2)


class TestH3dStateContinuityAndResume(unittest.TestCase):
    """H3d: toolbox_state.json, Takes, Handles persistence across Session restart, and prior take selection."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="h3d_"))
        self.runs_patch = mock.patch.object(agent, "RH", str(self.tmp))
        self.out_patch = mock.patch.object(client, "OUT", str(self.tmp / "runs" / "harness"))
        self.jobs_patch = mock.patch.object(client, "JOBS", str(self.tmp / "runs" / "jobs"))
        self.runs_patch.start()
        self.out_patch.start()
        self.jobs_patch.start()
        os.makedirs(os.path.join(client.OUT, "layers"), exist_ok=True)
        self.src_mp4 = _make_video(self.tmp / "clip.mp4", _make_sentinel_frames(8, 32, 48))

    def tearDown(self):
        self.jobs_patch.stop()
        self.out_patch.stop()
        self.runs_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reopened_session_preserves_takes_handles_unfinished_layers_and_earlier_take_selection(self):
        sdir = self.tmp / "sess"
        s1, v1 = _make_session(sdir, self.src_mp4, finish_edit=True)
        v1_file = _make_video(Path(client.OUT) / "layers" / "t1.mp4", _make_sentinel_frames(8, 32, 48))
        v2_file = _make_video(Path(client.OUT) / "layers" / "t2.mp4", _make_sentinel_frames(8, 32, 48))
        d_unfin = _make_video(Path(client.OUT) / "layers" / "unfin.mp4", _make_sentinel_frames(8, 32, 48))

        h1 = v1.handles.save("export_video", "layer", dict(edited="j1", layer_video=v1_file, start=0, frames=8))
        h2 = v1.handles.save("export_video", "layer", dict(edited="j1", layer_video=v2_file, start=0, frames=8))
        t1 = v1.takes.add(on=None, root="j1", source="j1", frames=8, action="recolor", query="coat",
                          target="blue", how={"route": "draft"}, prompt="p", video=v1_file,
                          delivery=dict(name="export_video", reuse=h1, args={}), delivered=v1_file)
        v1.takes.add(on="take1", root="j1", source="j1", frames=8, action="recolor", query="coat",
                     target="green", how={"route": "over"}, prompt="p2", video=v2_file,
                     delivery=dict(name="export_video", reuse=h2, args={}), delivered=v2_file)
        v1.unfinished_layers.add(("j1", d_unfin))
        v1.layer_exports[os.path.realpath(v1_file)] = h1
        v1._save_state()
        # Record verified tool log entries so agent.resume restores made/exported lineage on reopen!
        log_path = sdir / "log.jsonl"
        rec1 = {"edited": "j1", "layer_video": v1_file, "start": 0, "frames": 8,
                "views": {"edited": {"path": v1_file, "packets_verified": True, "video": {"frames": 8}}}}
        rec2 = {"edited": "j1", "layer_video": v2_file, "start": 0, "frames": 8,
                "views": {"edited": {"path": v2_file, "packets_verified": True, "video": {"frames": 8}}}}
        log_path.write_text("\n".join([
            json.dumps({"role": "tool", "name": "export_video", "tool_call_id": "c1", "made": [v1_file], "content": json.dumps(rec1)}),
            json.dumps({"role": "tool", "name": "export_video", "tool_call_id": "c2", "made": [v2_file], "content": json.dumps(rec2)}),
        ]) + "\n")

        # Reopen a fresh Session on the same folder and resume from log.jsonl.
        s2, v2 = _make_session(sdir, self.src_mp4, finish_edit=True)
        agent.resumed(str(log_path), [], s2)
        self.assertEqual(v2.takes.names(), ["take1", "take2"])
        self.assertIn(("j1", d_unfin), v2.unfinished_layers)
        self.assertEqual(v2.handles.read(h1)["value"]["layer_video"], v1_file)
        # Earlier visually accepted take1 remains explicitly selectable even after take2 exists!
        fin = json.loads(s2.tool_result("finish", json.dumps(dict(report="keep take1", final_run=t1["take"]))))
        self.assertTrue(fin.get("ok"), msg=f"Unexpected finish failure: {fin}")
        self.assertEqual(os.path.realpath(fin["final_run"]), os.path.realpath(v1_file))


class TestH3ReviewPass2Regressions(unittest.TestCase):
    """Distinguishing regressions for Reviewer B Pass-2 Defects #1–#4 & #6c."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="h3r2_"))
        self.runs_patch = mock.patch.object(agent, "RH", str(self.tmp))
        self.out_patch = mock.patch.object(client, "OUT", str(self.tmp / "runs" / "harness"))
        self.jobs_patch = mock.patch.object(client, "JOBS", str(self.tmp / "runs" / "jobs"))
        self.runs_patch.start()
        self.out_patch.start()
        self.jobs_patch.start()
        os.makedirs(os.path.join(client.OUT, "layers"), exist_ok=True)
        self.src_mp4 = _make_video(self.tmp / "clip.mp4", _make_sentinel_frames(12, 48, 64))

    def tearDown(self):
        self.jobs_patch.stop()
        self.out_patch.stop()
        self.runs_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_defect1_valid_png_plate_succeeds_in_layer_retouch_dry_run_and_tail_donor_rejected(self):
        from PIL import Image
        from freedirector.harness.composition import layertools

        src = "srcplate01"
        jdir = Path(client.job_dir(src))
        jdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.src_mp4, jdir / "video.mp4")
        (jdir / "record.json").write_text(json.dumps({
            "job": {"id": src, "kind": "import", "path": self.src_mp4, "prompt": "p", "span_s": 0.5},
            "canvas": [64, 48, 12],
            "tail_frames": 2,
        }))
        draft = _make_video(Path(client.OUT) / "layers" / "d.mp4", _make_sentinel_frames(12, 48, 64))
        valid_plate = str(self.tmp / "valid_plate.png")
        Image.fromarray(np.full((48, 64, 3), [12, 210, 44], np.uint8)).save(valid_plate)
        patch_plate = [dict(keys=[[2, 10, 10, 26, 10, 26, 26, 10, 26]], plate=valid_plate, feather=0)]

        # Valid PNG plate matching 64x48 canvas MUST pass dry_run=True!
        prev = layertools.layer_retouch(source=src, draft=draft, patches=patch_plate,
                                        masks=str(self.tmp / "nonexistent.npz"), dry_run=True)
        self.assertTrue(prev["dry_run"])
        self.assertTrue(prev["geometry_available"])
        self.assertEqual(prev["visible_interval"], [0, 10])
        self.assertFalse(prev["constraints"]["has_limit_masks"])
        self.assertEqual(prev["patches"][0]["donor_source"], "plate")

        # Donor frame inside alignment tail padding (frame=11 >= vis_end=10) MUST be rejected!
        with self.assertRaisesRegex(ToolError, "tail padding"):
            layertools.layer_retouch(
                source=src, draft=draft,
                patches=[dict(keys=[[2, 10, 10, 26, 10, 26, 26, 10, 26]], frame=11)],
                dry_run=True,
            )

        # Missing canvas record -> geometry_available=False and _retouch_visible_span must not leak visible_interval
        sdir = self.tmp / "sess_nocanvas"
        sess, box = _make_session(sdir, self.src_mp4, finish_edit=True)
        (sdir / "spans").mkdir(parents=True, exist_ok=True)
        (sdir / "spans" / "nocanvas01.json").write_text(json.dumps({"first": 0, "end": 10}))
        raw_prev = layertools.layer_retouch(source="nocanvas01", draft=draft, patches=patch_plate, dry_run=True)
        self.assertFalse(raw_prev["geometry_available"])
        from freedirector.video_agent.workflow import layers as va_layers
        wrapped = va_layers._retouch_visible_span(box, {"source": "nocanvas01"}, raw_prev)
        self.assertNotIn("visible_interval", wrapped)

    def test_defect2_restyle_color_material_allowed_while_mixed_prose_rejected(self):
        from freedirector.video_agent.workflow import subject

        sdir = self.tmp / "sess_restyle"
        sess, box = _make_session(sdir, self.src_mp4, finish_edit=True)
        opened_calls = []

        def fake_open(*a, **kw):
            opened_calls.append((a, kw))
            return {"dry_run": True, "source": "src1", "prompt": "p", "warnings": []}

        with mock.patch.object(subject, "_open", side_effect=fake_open):
            # Legitimate restyle / auto-restyle "<color>, <material/finish>" MUST NOT be rejected!
            for req in (
                {"query": "car", "target": "red, matte metallic", "action": "restyle", "dry_run": True},
                {"query": "jacket", "target": "black, weathered leather", "action": "restyle", "dry_run": True},
                {"query": "mug", "target": "white, brushed ceramic", "action": "restyle", "dry_run": True},
                {"query": "car", "target": "red, glossy metallic car", "dry_run": True},
            ):
                res = json.loads(sess.tool_result("edit_subject", json.dumps(req)))
                self.assertNotIn("error", res, msg=f"Legitimate restyle falsely rejected: {req} -> {res}")

            opened_before = len(opened_calls)
            # Mixed color + preservation prose with colon / 'and leave' / 'without changing' MUST fail before _open!
            for bad in (
                {"query": "car", "target": "red: keep background unchanged", "dry_run": True},
                {"query": "car", "target": "red and leave the trees alone", "dry_run": True},
                {"query": "car", "target": "red without changing the street", "dry_run": True},
            ):
                res = json.loads(sess.tool_result("edit_subject", json.dumps(bad)))
                self.assertIn("error", res, msg=f"Mixed prose falsely accepted: {bad} -> {res}")
            self.assertEqual(len(opened_calls), opened_before)

    def test_defect3_and_defect4_noncanonical_unfinished_path_and_tail_frames_export_plan(self):
        from freedirector.harness import program as hprog
        from freedirector.video_agent.workflow import layers as va_layers

        src = "tailjob01"
        jdir = Path(client.job_dir(src))
        jdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.src_mp4, jdir / "video.mp4")
        (jdir / "record.json").write_text(json.dumps({
            "job": {"id": src, "kind": "import", "path": self.src_mp4, "prompt": "p", "span_s": 0.5},
            "canvas": [64, 48, 12],
            "tail_frames": 4,  # visible avail = 8
        }))
        sdir = self.tmp / "sess_d34"
        sess, box = _make_session(sdir, self.src_mp4, finish_edit=True)
        (sdir / "spans").mkdir(parents=True, exist_ok=True)

        # Defect #4: span [0, 10) exceeds avail=8 (12 - 4 tail_frames) -> _export_plan MUST return (None, None)
        (sdir / "spans" / f"{src}.json").write_text(json.dumps({"first": 0, "end": 10}))
        unfin_mp4 = _make_video(Path(client.OUT) / "layers" / "unfin_d3.mp4", _make_sentinel_frames(12, 48, 64))
        self.assertEqual(va_layers._export_plan(box, "layer_remove", src, unfin_mp4, {"draft": unfin_mp4}), (None, None))

        # Now set valid span [0, 8) and test Defect #3: non-canonical path ('./') MUST NOT bypass unfinished_layers!
        (sdir / "spans" / f"{src}.json").write_text(json.dumps({"first": 0, "end": 8}))
        ret_mp4 = _make_video(Path(client.OUT) / "layers" / "ret_d3.mp4", _make_sentinel_frames(12, 48, 64))
        out1 = va_layers.offer_export(box, "layer_remove", {"source": src}, {"draft": unfin_mp4, "unknown_region": {"file": "u.npz"}})
        self.assertIn("manual_export_call", out1)
        self.assertNotIn("export_call", out1)
        non_canon = os.path.join(os.path.dirname(unfin_mp4), ".", os.path.basename(unfin_mp4))
        out2 = va_layers.offer_export(box, "layer_retouch", {"source": src, "draft": non_canon}, {"draft": ret_mp4})
        self.assertIn("manual_export_call", out2)
        self.assertNotIn("export_call", out2)
        self.assertNotIn("finish_args", out2)
        self.assertNotIn(os.path.realpath(ret_mp4), box.layer_exports)


def _make_av_video_with_audio(path, frames, *, fps=24, sample_rate=48000):
    """Write a small MP4 with exact video frames and an AAC audio stream for F3 export verification."""
    from fractions import Fraction
    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        vs = c.add_stream("libx264", rate=fps)
        vs.width, vs.height = int(frames.shape[2]), int(frames.shape[1])
        vs.pix_fmt = "yuv420p"
        vs.options = {"crf": "0", "preset": "ultrafast"}
        aus = c.add_stream("aac", rate=sample_rate)
        aus.layout = "mono"
        for i in range(len(frames)):
            vf = av.VideoFrame.from_ndarray(frames[i], format="rgb24")
            vf.pts = i
            for pkt in vs.encode(vf):
                c.mux(pkt)
        for pkt in vs.encode():
            c.mux(pkt)
        total_samples = int(round(sample_rate * len(frames) / fps))
        t = np.arange(total_samples, dtype=np.float32) / sample_rate
        pcm = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        chunk = 1024
        pts = 0
        for off in range(0, len(pcm), chunk):
            seg = pcm[off:off + chunk]
            if len(seg) < chunk:
                seg = np.pad(seg, (0, chunk - len(seg)))
            af = av.AudioFrame.from_ndarray(seg.reshape(1, -1), format="fltp", layout="mono")
            af.sample_rate = sample_rate
            af.pts = pts
            pts += chunk
            for pkt in aus.encode(af):
                c.mux(pkt)
        for pkt in aus.encode():
            c.mux(pkt)
    return str(path)


class TestF3SafeRemovalDraftFallback(unittest.TestCase):
    """F3: Reachable safe 0-NFE draw=false replay for remove_by_layers (raw + high-level, fail closed)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="f3_draft_"))
        self.runs_patch = mock.patch.object(agent, "RH", str(self.tmp))
        self.out_patch = mock.patch.object(client, "OUT", str(self.tmp / "runs" / "harness"))
        self.jobs_patch = mock.patch.object(client, "JOBS", str(self.tmp / "runs" / "jobs"))
        self.runs_patch.start()
        self.out_patch.start()
        self.jobs_patch.start()
        os.makedirs(os.path.join(client.OUT, "layers"), exist_ok=True)
        os.makedirs(client.JOBS, exist_ok=True)
        # Controlled frames: distinct flat shades per frame so H.264 lossless / yuv420p decodes cleanly.
        self.src_frames = np.stack([np.full((48, 64, 3), 30 + i * 8, np.uint8) for i in range(12)], axis=0)
        self.first_frames = np.stack([np.full((48, 64, 3), 80 + i * 6, np.uint8) for i in range(12)], axis=0)
        self.drawn_frames = np.stack([np.full((48, 64, 3), 210 - i * 4, np.uint8) for i in range(12)], axis=0)
        self.clip_mp4 = _make_av_video_with_audio(self.tmp / "clip_audio.mp4", self.src_frames, fps=24)
        self.session, self.video = _make_session(self.tmp / "sess", self.clip_mp4, finish_edit=True)
        (Path(self.session.dir) / "spans").mkdir(exist_ok=True)

    def tearDown(self):
        self.jobs_patch.stop()
        self.out_patch.stop()
        self.runs_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _seed_source(self, job_id="srcf3", *, frames=12, first=2, end=10, register_span=True):
        jdir = Path(client.job_dir(job_id))
        jdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.clip_mp4, jdir / "video.mp4")
        shutil.copy2(self.clip_mp4, jdir / "recon.mp4")
        (jdir / "record.json").write_text(json.dumps({
            "job": {"id": job_id, "kind": "import", "path": self.clip_mp4, "prompt": "A wooden table.", "span_s": 0.5},
            "canvas": [64, 48, frames], "tail_frames": frames - end,
        }))
        if register_span:
            (Path(self.session.dir) / "spans" / f"{job_id}.json").write_text(
                json.dumps({"first": first, "end": end, "target": "A wooden table."}))
        return job_id

    def test_raw_remove_by_layers_draft_replay_equal_frames_zero_nfe_audio_timing_and_finish(self):
        import av
        from freedirector.codecs import viz
        from freedirector.harness.composition import chains

        src = self._seed_source("srcf3", frames=12, first=2, end=10)
        first_mp4 = _make_video(Path(client.OUT) / "layers" / "first_draft.mp4", self.first_frames, fps=24)
        drawn_mp4 = _make_video(Path(client.OUT) / "layers" / "drawn_take.mp4", self.drawn_frames, fps=24)
        masks_npz = str(Path(client.OUT) / "layers" / "hole_f3.npz")
        cast_npz = str(Path(client.OUT) / "layers" / "cast_f3.npz")
        np.savez_compressed(masks_npz, hole=np.ones((12, 48, 64), bool))
        np.savez_compressed(cast_npz, mask=np.zeros((12, 48, 64), bool))

        step_log = []
        def fake_step(steps, name, **kwargs):
            step_log.append((name, dict(kwargs)))
            if name == "layer_remove":
                out = dict(
                    draft=first_mp4, masks=masks_npz, plate=None, unknown_share=0.04,
                    behind_seen=0.65, camera="moving", shots=[[0.0, 0.5]],
                    unknown_region={"latent_file": "/u.pt"}, unknown_masks=masks_npz,
                )
            elif name == "import_video":
                out = dict(job="imp_draft_f3")
            elif name == "composite":
                out = dict(video=drawn_mp4)
            else:
                raise AssertionError(f"unexpected _step: {name}")
            steps.append({"tool": name, "arguments": kwargs, **out})
            return out

        def fake_repaired(steps, *a, **kw):
            step_log.append(("repair", {}))
            steps.append({"tool": "repair", "job": "rep_f3"})
            return "rep_f3"

        from freedirector.harness import call as hcall, trace as htrace

        def _dispatch_tool(name, args, program=None, dry=False, cwd=None):
            if program and not dry:
                with htrace(program):
                    return hcall(name, args, dry_run=dry)
            return hcall(name, args, dry_run=dry)

        call_args = dict(
            source=src, query="cone", prompt="An empty wooden table.",
            camera="moving", protect=["hand"], protect_mode="exact",
            cast=cast_npz, at=[[0.5, 0.5, 0.25]], keep=[[0.1, 0.5, 0.25]],
            shots=[[0.0, 0.5]], grow=12, feet=16, draw=True,
        )
        with mock.patch.object(chains, "_step", side_effect=fake_step), \
                mock.patch.object(chains, "_repaired", side_effect=fake_repaired), \
                mock.patch.object(agent, "call_tool_cli", side_effect=_dispatch_tool):
            r1 = self.video.call("tool_call", {"name": "remove_by_layers", "args": call_args})

            # Drawing selected (take != first): draft_call & draft_tip surfaced with exact settings.
            self.assertEqual(r1["first"], first_mp4)
            self.assertEqual(r1["take"], drawn_mp4)
            self.assertIn("draft_call", r1)
            self.assertIn("draft_tip", r1)
            saved = self.video.handles.read(r1["draft_call"]["reuse"])["value"]
            self.assertIs(saved["draw"], False)
            for k in ("source", "query", "camera", "protect", "protect_mode", "cast", "at", "keep", "shots", "grow", "feet"):
                self.assertEqual(saved[k], call_args[k])

            # Direct finish on raw unregistered `first` pathname MUST BE REFUSED (no path allow-list).
            fin_bad = json.loads(self.session.tool_result("finish", json.dumps(dict(report="bad", final_run=first_mp4))))
            self.assertIn("error", fin_bad)

            # Execute draft_call -> 0 extra NFE, equal decoded frames, honors unresolved, no recursive draft_call.
            step_log.clear()
            r2 = self.video.call("tool_call", r1["draft_call"])
            self.assertEqual([n for n, _ in step_log], ["layer_remove"])  # 0 import_video, 0 repair, 0 composite!
            self.assertEqual(r2["take"], first_mp4)
            self.assertEqual(r2["first"], first_mp4)
            self.assertIsNotNone(r2.get("unresolved"))
            self.assertNotIn("draft_call", r2)  # already selected draft!
            self.assertNotIn("draft_tip", r2)
            self.assertIn("export_call", r2)

            # Run registered export_video (REAL PyAV muxing with audio & [2, 10) interval) and finish.
            r_exp = self.video.call("tool_call", r2["export_call"])
            self.assertNotIn("error", r_exp, r_exp)
            edited_view = r_exp["views"]["edited"]
            self.assertTrue(edited_view["packets_verified"])
            self.assertEqual(edited_view["video"]["physical_frames"], 8)
            self.assertIsNotNone(edited_view.get("audio"))
            exported_path = edited_view["path"]
            with av.open(exported_path) as movie:
                self.assertTrue(movie.streams.audio)
                self.assertEqual(len(list(movie.decode(video=0))), 8)
            # Equal decoded frames against first[2:10].
            dec_first = viz.read_video(first_mp4)[2:10]
            dec_export = viz.read_video(exported_path)
            self.assertEqual(dec_export.shape, dec_first.shape)
            self.assertTrue(np.array_equal(dec_export, dec_first))

            # Finish succeeds on registered exported view.
            fin_ok = json.loads(self.session.tool_result(
                "finish", json.dumps(dict(report="retained 0-NFE draft", final_run=exported_path))))
            self.assertTrue(fin_ok.get("ok"), fin_ok)
            self.assertEqual(os.path.realpath(self.session.final_run), os.path.realpath(exported_path))

    def test_high_level_edit_subject_and_edit_recipe_and_unresolved_retouch_restrictions(self):
        from types import SimpleNamespace
        from freedirector.video_agent.workflow import layers as va_layers, review, subject

        src = self._seed_source("srcf3hl", frames=12, first=2, end=10)
        first_mp4 = _make_video(Path(client.OUT) / "layers" / "hl_first.mp4", self.first_frames, fps=24)
        drawn_mp4 = _make_video(Path(client.OUT) / "layers" / "hl_drawn.mp4", self.drawn_frames, fps=24)
        masks_npz = str(Path(client.OUT) / "layers" / "hl_hole.npz")
        np.savez_compressed(masks_npz, hole=np.ones((12, 48, 64), bool))

        rem_args = dict(source=src, query="cone", camera="auto", protect=["hand"], cast="shadow", shots=[[0.0, 0.5]], draw=True)
        rem_raw = dict(
            source=src, first=first_mp4, take=drawn_mp4, masks=masks_npz,
            unknown_share=0.05, behind_seen=0.6, unresolved=None, drawings=[{"video": drawn_mp4}],
            calls=[{"tool": "layer_remove", "arguments": {"source": src}, "draft": first_mp4}],
        )
        enriched = va_layers.next_layer(self.video, "remove_by_layers", rem_args, rem_raw)
        self.assertIn("draft_call", enriched)

        fake_made = SimpleNamespace(
            id=drawn_mp4, call={"tool": "remove_by_layers", "args": rem_args},
            tries=[], warnings=[], checks=enriched,
        )
        fake_opened = {"source": src, "root": src, "before": None, "frames": 12, "interval": [2, 10],
                       "prompt": "A wooden table.", "warnings": []}
        with mock.patch.object(subject, "_open", return_value=fake_opened), \
                mock.patch.object(subject, "_in_words", return_value=(fake_made, enriched)), \
                mock.patch.object(subject, "deliver", return_value={"views": {"edited": {"path": drawn_mp4, "packets_verified": True}}}):
            hl = subject.run(self.video, query="cone", action="remove")

        # High-level edit_subject surfaces draft_call, draft_tip, and inspect-only files.draft.
        self.assertEqual(hl["draft_call"], enriched["draft_call"])
        self.assertIn("draft_tip", hl)
        self.assertEqual(hl["files"]["draft"], first_mp4)
        self.assertNotIn(os.path.realpath(first_mp4), self.video.layer_exports)

        # edit_recipe(on=take1) exposes retain_draft across fixes, delivery, and unknown_background.
        tname = hl["take"]
        fx = self.video.call("edit_recipe", {"query": "fixes", "on": tname})
        self.assertEqual(fx["prepared_actions"]["retain_draft"]["call"], enriched["draft_call"])
        dl = self.video.call("edit_recipe", {"query": "delivery", "on": tname})
        self.assertEqual(dl["recipes"]["delivery"]["actions"]["retain_draft"]["call"], enriched["draft_call"])
        ub = self.video.call("edit_recipe", {"query": "unknown_background", "on": tname})
        self.assertEqual(ub["recipes"]["unknown_background"]["call"], enriched["draft_call"])

        # Already-selected draft (first == take) MUST NOT surface draft_call or retain_draft.
        already = va_layers.next_layer(self.video, "remove_by_layers", dict(rem_args, draw=False),
                                       dict(rem_raw, take=first_mp4, unresolved={"share_of_hole": 0.4, "unknown_share": 0.05}))
        self.assertNotIn("draft_call", already)
        self.assertNotIn("draft_tip", already)
        # Unresolved retouch restrictions remain: derive_retouch_offer refuses unresolved takes, and bound retouch locks masks.
        self.assertIsNone(review.derive_retouch_offer(self.video, self.video.takes.read(tname), already))
        self.assertIn("retouch_call", already)
        with self.assertRaises(ToolError):
            self.video.handles.resolve("layer_retouch", {"draft": drawn_mp4, "patches": []}, reuse=already["retouch_call"]["reuse"])

    def test_fail_closed_on_stale_forged_foreign_and_tampered_draft_bindings(self):
        from freedirector.video_agent.workflow import layers as va_layers
        from freedirector.video_agent.recipes import context

        src = self._seed_source("srcf3fc", frames=12, first=2, end=10)
        foreign = self._seed_source("foreign99", frames=12, first=0, end=12, register_span=False)
        first_mp4 = _make_video(Path(client.OUT) / "layers" / "fc_first.mp4", self.first_frames, fps=24)
        drawn_mp4 = _make_video(Path(client.OUT) / "layers" / "fc_drawn.mp4", self.drawn_frames, fps=24)
        outside_mp4 = _make_video(self.tmp / "outside_forged.mp4", self.first_frames, fps=24)
        sym_mp4 = Path(client.OUT) / "layers" / "sym_first.mp4"
        os.symlink(first_mp4, sym_mp4)
        rem_args = dict(source=src, query="cone", camera="auto", draw=True)

        # 1. Forged / outside-OUT / symlink / missing-or-inconsistent trace fails closed.
        valid_calls = [{"tool": "layer_remove", "arguments": {"source": src}, "draft": first_mp4}]
        for bad_res in (
            dict(source=src, first=outside_mp4, take=drawn_mp4, calls=[{"tool": "layer_remove", "arguments": {"source": src}, "draft": outside_mp4}]),
            dict(source=src, first=str(sym_mp4), take=drawn_mp4, calls=[{"tool": "layer_remove", "arguments": {"source": src}, "draft": str(sym_mp4)}]),
            dict(source=src, first=str(Path(client.OUT) / "layers" / "missing.mp4"), take=drawn_mp4, calls=valid_calls),
            dict(source=src, first=first_mp4, take=drawn_mp4, calls=[]),
            dict(source=foreign, first=first_mp4, take=drawn_mp4, calls=valid_calls),
            dict(source=src, first=first_mp4, take=drawn_mp4, calls=[{"tool": "layer_remove", "arguments": {}, "draft": first_mp4}]),
            dict(source=src, first=first_mp4, take=drawn_mp4, calls=[{"tool": "layer_remove", "arguments": {"source": foreign}, "draft": first_mp4}]),
        ):
            out = va_layers._draft_replay(self.video, rem_args, bad_res)
            self.assertNotIn("draft_call", out, bad_res)
            self.assertIn("draw=false", out["draft_tip"])

        # 2. Tampered override (flipping draw=True or changing source) fails closed at handles.resolve & context.valid_call.
        good = va_layers._draft_replay(self.video, rem_args, dict(source=src, first=first_mp4, take=drawn_mp4, calls=valid_calls))
        key = good["draft_call"]["reuse"]
        for bad_override in ({"draw": True}, {"source": foreign}, {"camera": "static"}):
            with self.assertRaises(ToolError):
                self.video.call("tool_call", {"name": "remove_by_layers", "reuse": key, "args": bad_override})
            clean, _ = context.valid_call(
                self.video, dict(good["draft_call"], args=bad_override),
                expected_tool="remove_by_layers", expected_kinds=("layer",), source=src, require_draw=False,
            )
            self.assertIsNone(clean)

        # 3. Stale handle ID fails closed on tool_call and edit_recipe (omitted_actions + explicit fallback note).
        stale_call = {"name": "remove_by_layers", "reuse": "0" * 20, "args": {}}
        with self.assertRaises(ToolError):
            self.video.call("tool_call", stale_call)
        t_stale = self.video.takes.add(
            on=None, root=src, source=src, frames=12, action="remove", query="cone",
            how={"route": "layers"}, way="layers", prompt="p", video=drawn_mp4, delivery={},
            result={"first": first_mp4, "draft_call": stale_call},
        )["take"]
        fx_stale = self.video.call("edit_recipe", {"query": "fixes", "on": t_stale})
        self.assertNotIn("retain_draft", fx_stale.get("prepared_actions", {}))
        self.assertIn("draft", fx_stale.get("omitted_actions", {}))
        ub_stale = self.video.call("edit_recipe", {"query": "unknown_background", "on": t_stale})["recipes"]["unknown_background"]
        self.assertIn("draw=false", ub_stale["note"])

        # 4. Foreign source handle fails closed both at context.valid_call and runtime tool_call.
        foreign_key = self.video.handles.save("remove_by_layers", "layer", dict(source=foreign, query="cone", draw=False),
                                              plan={"export_interval": [0, 12]})
        foreign_call = {"name": "remove_by_layers", "reuse": foreign_key, "args": {}}
        clean_f, _ = context.valid_call(
            self.video, foreign_call, expected_tool="remove_by_layers", expected_kinds=("layer",),
            source=src, require_draw=False,
        )
        self.assertIsNone(clean_f)
        with self.assertRaises(ToolError):
            self.video.call("tool_call", foreign_call)

        # 5. mutating or deleting source span after draft_call capture invalidates both context and execution.
        span_file = Path(self.session.dir) / "spans" / f"{src}.json"
        orig_span = span_file.read_text()
        try:
            # Mutated span [2, 10) -> [3, 9) fails closed.
            span_file.write_text(json.dumps({"first": 3, "end": 9, "target": "A wooden table."}))
            clean_m, _ = context.valid_call(
                self.video, good["draft_call"], expected_tool="remove_by_layers", expected_kinds=("layer",),
                source=src, require_draw=False,
            )
            self.assertIsNone(clean_m)
            with self.assertRaises(ToolError):
                self.video.call("tool_call", good["draft_call"])
            # Deleted span fails closed both at dispatch and when attempting new _draft_replay capture.
            span_file.unlink()
            with self.assertRaises(ToolError):
                self.video.call("tool_call", good["draft_call"])
            no_span = va_layers._draft_replay(self.video, rem_args, dict(source=src, first=first_mp4, take=drawn_mp4, calls=valid_calls))
            self.assertNotIn("draft_call", no_span)
            self.assertIn("draw=false", no_span["draft_tip"])
        finally:
            span_file.write_text(orig_span)


if __name__ == "__main__":
    unittest.main()
