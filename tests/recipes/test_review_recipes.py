# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Every family starts from content-named source files and empty job and harness folders."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from freedirector import agent
from freedirector.harness import ToolError, call, client, replay
from freedirector.video_agent import Toolbox


class Recipes(unittest.TestCase):
    def test_offline_dispatch_does_not_create_a_queue(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("JOBS", "OUT", "QUEUE"):
            self.enterContext(patch.object(client, name, str(root / name)))
        from tests.media.test_film_audio import silent_video
        clip = root / "clip.mp4"
        silent_video(clip, 24, 22)
        manifest = root / "plan.json"
        manifest.write_text(json.dumps(dict(program=[
            dict(tool="import_video", arguments=dict(id="source", path=str(clip), frames=22, prompt="A round ball.")),
            dict(tool="branch", arguments=dict(source="source", mask=dict(box=[0., 0., .5, .5]))),
        ])))
        report = replay(str(manifest), dry_run=True)
        self.assertFalse([row for row in report["calls"] if "error" in row])
        self.assertEqual(len(report["calls"]), 2)
        self.assertEqual(set(root.iterdir()), {manifest, clip})

    def test_wrong_donor_refuses_the_whole_replay_before_submission(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        program = folder/"test.json"
        master = folder/"master.mp4"
        master.write_bytes(b"different")
        inputs = {str(master): "0"*64}
        program.write_text(json.dumps(dict(inputs_sha256=inputs, program=[
            dict(tool="import_video", arguments=dict(path=str(master), prompt="Lights"))])))
        with patch("freedirector.harness.program.call") as send:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                replay(str(program))
            master.unlink()
            with self.assertRaisesRegex(ValueError, "missing input"):
                replay(str(program))
            send.assert_not_called()

    def test_verified_replay_refuses_cached_import_for_replaced_master(self):
        import hashlib

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(client, "JOBS", str(folder)))
        self.enterContext(patch.object(client, "QUEUE", str(folder/"queue")))
        master, record = folder/"input.mp4", folder/"cached"/"record.json"
        record.parent.mkdir()
        master.write_bytes(b"first master")
        args = dict(id="cached", path=str(master), prompt="The cafe")
        previous = call("import_video", args, dry_run=True)["submit"]
        record.write_text(json.dumps(dict(job=previous)))
        master.write_bytes(b"second master")
        digest = hashlib.sha256(master.read_bytes()).hexdigest()
        manifest = folder/"program.json"
        manifest.write_text(json.dumps(dict(inputs_sha256={str(master): digest}, program=[
            dict(tool="import_video", arguments=args)])))
        with self.assertRaisesRegex(ValueError, "cached.*SHA-256"):
            replay(str(manifest))
        current = call("import_video", dict(args, input_sha256=digest), dry_run=True)["submit"]
        self.assertNotEqual(current, previous)
        self.assertEqual(current["input_sha256"], digest)
        record.write_text(json.dumps(dict(job=current)))
        self.assertEqual(replay(str(manifest))["calls"][0]["replay"], "cached")
        master.write_bytes(b"third master")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            call("import_video", dict(args, input_sha256=digest))
        self.assertFalse((folder/"queue").exists())


class Review(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(client, "JOBS", str(self.folder)))
        self.states = {"base": dict(status="done", record=dict(canvas=[320, 192, 39]))}
        self.calls = []
        session = SimpleNamespace(dir=str(self.folder), a=SimpleNamespace(dry_run_only=False), run_tool=self.run_tool)
        self.box = Toolbox(session, agent.harness_tools())

    def run_tool(self, name, args):
        self.calls.append((name, args))
        if name == "status":
            return dict(jobs={j: self.states.get(j, dict(status="done")) for j in args["jobs"]})
        if name == "frames":
            ids = [round(t*24) for t in args["times"]] if "times" in args else args["indices"]
            return dict(sheet="sheet.png", frames=dict(video=ids, ref=ids))
        self.assertEqual(name, "branch")
        self.assertTrue(args["dry_run"])
        return dict(dry_run=True)

    def trace(self, *rows):
        (self.folder / "program.json").write_text(json.dumps(dict(program=rows)))

    def progress(self, source, plan):
        return self.box.recipe("status", "check_progress", dict(source=source, plan=plan))

    def test_staggered_plan_matches_resolved_job_intervals_only_on_the_selected_path(self):
        parts = [dict(name=name, first=a, end=b, start=k, mask=dict(box=[0, 0, .4, .4]))
                 for name, a, b, k in [("early", 2, 17, 1), ("middle", 17, 26, 3), ("late", 26, 39, 6)]]
        (self.folder / "base").mkdir()
        (self.folder / "base/record.json").write_text(json.dumps(dict(
            canvas=[320, 192, 39], job=dict(id="base", kind="generate"))))
        out = self.box.recipe("branch", "staggered_edits", dict(source="base", prompt="New scene", edits=parts))
        plan = out["prepared"]["reuse"]
        early, middle, late = self.box.handles.read(plan)["value"]["edits"]

        def branch(job, *edits, source="base", **changes):
            return dict(tool="branch", arguments=dict(source=source, edits=edits, **changes), result=dict(job=job))

        self.trace(branch("base", late, source="older"), branch("one", early),
                   branch("other", middle), branch("wrong", dict(late, time=middle["time"]), source="one"),
                   branch("foreign", late), branch("probe", early, late, stop=4),
                   branch("queued", late), branch("preview", late, dry_run=True),
                   dict(tool="repair", arguments=dict(source="wrong"), result=dict(job="kept")))
        self.states.update(one=dict(status="cached"), foreign=dict(status="done", source="elsewhere"),
                           queued=dict(status="running"))
        result = self.progress("kept", plan)
        self.assertEqual([name for name, _ in self.calls], ["branch", "status"])
        self.assertEqual(result["intervals"], dict(early=[5, 17], middle=[17, 26], late=[26, 39]))
        self.assertEqual(result["on_selected_path"], ["early"])
        self.assertEqual(result["only_elsewhere"], ["middle"])
        self.assertEqual(result["no_confirmed_render"], ["late"])
        self.assertEqual(result["visual_status"], "unverified")
        self.assertEqual(result["parent"], "base")
        self.assertTrue(next(row["probe"] for row in result["history"] if row["job"] == "probe"))
        view = self.box.call("tool_call", result["review_call"])
        self.assertEqual((view["ref"], view["video"]), ("base", "kept"))
        self.assertEqual(view["sheets"][0]["frames"], [17, 21, 25])
        self.assertEqual(self.calls[-1][0], "frames")
        self.assertNotIn("review_call", self.progress("queued", plan))
        parent = self.progress("base", plan)
        self.assertEqual(parent["on_selected_path"], [])
        self.assertEqual(parent["only_elsewhere"], ["early", "middle"])

    def test_partial_worker_record_and_stopped_probe_are_not_full_writes(self):
        parts = [dict(name=n, time=[0, 1], start=k) for n, k in [("a", 1), ("b", 5), ("c", 6)]]
        args = dict(source="base", edits=parts)
        plan = self.box.handles.save("branch", "preview", args)
        self.trace(dict(tool="branch", arguments=args, result=dict(job="one")),
                   dict(tool="branch", arguments=args, result=dict(job="two")))
        self.states.update(one=dict(status="done", record=dict(edits=[parts[0], dict(parts[1], editable_fraction=0)])),
                           two=dict(status="done", kind="explore"))
        result = self.progress("one", plan)
        self.assertEqual(result["on_selected_path"], ["a"])
        self.assertEqual(result["no_confirmed_render"], ["b", "c"])
        self.assertNotIn("review_call", self.progress("two", plan))
        self.states["base"]["status"] = "unknown"
        self.assertNotIn("review_call", self.progress("one", plan))
        with self.assertRaises(ToolError):
            self.progress("one", self.box.handles.save("branch", "preview", dict(source="base", time=[0, 1])))

    def test_compose_inherits_canvas_end_and_follows_the_visible_parent_of_a_plate(self):
        args = dict(source="base", mode="compose", first=5, regions=[dict(name="mark")])
        plan = self.box.handles.save("edit_region", "plan", args)
        self.trace(dict(tool="edit_region", arguments=dict(args, end=39), result=dict(job="edit", met=True)))
        (self.folder / "carrier").mkdir()
        (self.folder / "carrier/record.json").write_text(json.dumps(dict(job=dict(kind="film_plate", source="base"))))
        self.states["edit"] = dict(status="done", source="carrier")
        result = self.progress("edit", plan)
        self.assertEqual(result["on_selected_path"], ["mark"])
        self.assertEqual(result["visual_status"], "unverified")
        self.assertEqual(result["history"][0]["parent"], "base")
        self.assertIn("base", self.calls[0][1]["jobs"])
        self.states["edit"]["source"] = "other"
        with self.assertRaisesRegex(ToolError, "parent"):
            self.progress("edit", plan)

    def test_split_preview_keeps_the_full_plan_and_failed_visual_checks_still_count_as_writes(self):
        args = dict(source="base", mode="compose", first=2, end=16, regions=[dict(name="a"), dict(name="b")])
        split = self.box.handles.describe("edit_region", args, dict(error="overlap"))
        part = split["part_previews"]["a"]["reuse"]
        self.trace(dict(tool="edit_region", arguments=self.box.handles.read(part)["value"],
                        result=dict(job="edit", met=False, issues=[dict(kind="seam")])))
        self.box.names.remove("frames")
        result = self.progress("edit", part)
        self.assertEqual(result["on_selected_path"], ["a"])
        self.assertEqual(result["no_confirmed_render"], ["b"])
        self.assertEqual(result["history"][0]["flags"], ["seam"])
        self.assertNotIn("review_call", result)

    def test_issue_intersects_window_before_adding_context(self):
        self.trace(dict(tool="edit_region", arguments=dict(source="base"), result=dict(
            job="edit", issues=[dict(kind="seam", frames=[[3, 25], [31, 32]]),
                                dict(kind="drift", frames=[[13, 17]])])))

        def review(first, end, **args):
            return self.box.recipe("frames", "review_flags", dict(video="edit", first=first, end=end, **args))

        self.assertEqual(review(10, 20, kind="seam")["sheets"][0]["frames"], [10, 19])
        self.assertEqual(review(10, 20, kind="drift")["sheets"][0]["frames"], [12, 13, 16, 17])
        self.assertEqual(review(26, 31)["frames"], [])
        with self.assertRaisesRegex(ToolError, "parent"):
            review(10, 20, ref="other")
        self.assertEqual(len(self.calls), 2)

    def test_story_event_frames_share_shot_context_and_crop_can_be_checked_at_full_width(self):
        (self.folder / "spans").mkdir()
        (self.folder / "spans/edit.json").write_text(json.dumps(dict(timeline=[
            dict(first=3, end=10), dict(first=10, end=16)])))
        args = dict(video="edit", ref="base", shot_ids=[1, 2], at=[8, 9], crop=[0, 0, .5, .5])
        review = self.box.recipe("frames", "check_story", args)
        self.assertEqual([s["frames"] for s in review["sheets"]], [[3, 6, 8, 9, 10, 12], [15]])
        self.assertEqual(args["at"], [8, 9])
        full = self.box.call("tool_call", review["context_call"])
        self.assertEqual(full["sheets"][0], review["sheets"][0])
        self.assertNotIn("crop", self.calls[-1][1])
        with self.assertRaises(ToolError):
            self.box.recipe("frames", "check_story", dict(args, at=[16]))
        self.assertEqual([name for name, _ in self.calls], ["frames"]*3)

    def test_clamped_decode_cannot_be_labelled_as_the_requested_frame(self):
        reply = dict(sheet="short.png", frames=dict(ref=[8], video=[7]))
        with patch.object(self.box.session, "run_tool", return_value=reply), self.assertRaisesRegex(ToolError, "Decoded"):
            self.box.recipe("frames", "check_story", dict(video="edit", ref="base", at=[8]))
