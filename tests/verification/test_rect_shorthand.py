# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Validated rectangle shorthand on tool_call, inclusive preview spans, self-copy warning, and resume."""
from fractions import Fraction
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np

from freedirector import agent
from freedirector.codecs import viz
from freedirector.harness import TOOLS, ToolError, client
from freedirector.harness.rendering import film
from freedirector.harness.composition import layertools
from freedirector.harness import registry
from freedirector.video_agent import Take, Video
from freedirector.video_agent.workflow import review


def _clip_with_audio(path, *, width=80, height=56, rate=24, frames=20):
    with av.open(str(path), "w") as c:
        vs = c.add_stream("libx264", rate=rate)
        vs.width, vs.height = width, height
        vs.pix_fmt = "yuv420p"
        as_ = c.add_stream("aac", rate=48000)
        as_.layout = "mono"
        for i in range(frames):
            px = np.full((height, width, 3), 95, np.uint8)
            px[14:38, 24:52] = [60, 140, 210]
            vf = av.VideoFrame.from_ndarray(px, format="rgb24")
            for pkt in vs.encode(vf):
                c.mux(pkt)
        for pkt in vs.encode():
            c.mux(pkt)
        total_samples = int(round(48000 * frames / rate))
        pts = 0
        while pts < total_samples:
            chunk = min(1024, total_samples - pts)
            samples = np.zeros((1, chunk), dtype=np.float32)
            af = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
            af.sample_rate = 48000
            af.pts = pts
            af.time_base = Fraction(1, 48000)
            pts += chunk
            for pkt in as_.encode(af):
                c.mux(pkt)
        for pkt in as_.encode():
            c.mux(pkt)


def _fn(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": properties,
                "required": required,
            },
        },
    }


def _make_video_session(root, clip, *, offered_names=None, finish_edit=True, keep_images=4, dry_run_only=False):
    sess_dir = root / "session"
    sess_dir.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(
        video=str(clip), reference=[], reference_video=[],
        finish_edit=finish_edit, keep_images=keep_images, dry_run_only=dry_run_only,
    )
    session = SimpleNamespace(
        dir=str(sess_dir), a=args, images=[], program=str(sess_dir / "program.json"), made=set(),
    )
    names = TOOLS.keys() if offered_names is None else offered_names
    offered = [{"function": {"name": n}} for n in names]
    box = Video(session, _fn, offered)
    box.direct = False
    return session, box


def _write_program(program_path, source, layer_path):
    Path(program_path).write_text(json.dumps([
        {"tool": "finish_edit", "args": {"original": source}, "result": {"video": os.path.abspath(str(layer_path))}},
    ]))


def _write_mask_npz(path, source, n, h, w):
    m = np.zeros((n, h, w), dtype=bool)
    m[:, 16:44, 28:64] = True
    np.savez_compressed(path, hole=m, cutout_source=np.asarray(source))


class RectangleShorthandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="test_m4_")))
        self.out_dir = self.tmp / "runs"
        self.jobs_dir = self.tmp / "jobs"
        self.out_dir.mkdir()
        self.jobs_dir.mkdir()
        self.enterContext(patch.object(client, "OUT", str(self.out_dir)))
        self.enterContext(patch.object(client, "JOBS", str(self.jobs_dir)))

        # Audio-bearing 24 fps 80x56 clip (24 frames, 20 visible + 4 tail padding) with padded source_box [8, 4, 88, 60].
        self.clip = self.tmp / "clip.mp4"
        _clip_with_audio(self.clip, width=80, height=56, rate=24, frames=24)
        self.source = "srcm40001"
        src_dir = Path(client.job_dir(self.source))
        src_dir.mkdir(parents=True)
        self.src_vid = src_dir / "video.mp4"
        frames = np.full((24, 64, 96, 3), 50, dtype=np.uint8)
        frames[:, 4:60, 8:88] = 95
        # Distinct marker inside [32, 18, 60, 42] in source so source-donor restoration is measurable.
        frames[:, 18:42, 32:60] = [60, 140, 210]
        viz.write_video(str(self.src_vid), frames)
        viz.write_video(str(src_dir / "recon.mp4"), frames)
        (src_dir / "record.json").write_text(json.dumps({
            "job": {"id": self.source, "kind": "import", "path": str(self.clip), "pad": True},
            "canvas": [96, 64, 24],
            "tail_frames": 4,
            "source_box": [8, 4, 88, 60],
        }))

        fin_dir = self.out_dir / "finish"
        fin_dir.mkdir(parents=True)
        self.layer = fin_dir / "root_edit.mp4"
        edited = frames.copy()
        # Transient red artifact on frames 6..9 inclusive, clean blue on frames 2..5 and 10..19.
        edited[:, 18:42, 32:60] = [40, 180, 90]
        edited[6:10, 18:42, 32:60] = [230, 30, 30]
        viz.write_video(str(self.layer), edited)

        lay_dir = self.out_dir / "layers"
        lay_dir.mkdir(parents=True)
        self.masks = lay_dir / "masks_m4.npz"
        _write_mask_npz(self.masks, self.source, 24, 64, 96)

        self.delivered = self.tmp / "delivered.mp4"
        viz.write_video(str(self.delivered), edited[2:20, 4:60, 8:88])

    def _seed_take(self, session, box, *, with_masks=False, interval=(2, 20)):
        _write_program(session.program, self.source, self.layer)
        session.made.add(os.path.abspath(str(self.layer)))
        (box.folder / "spans").mkdir(exist_ok=True)
        (box.folder / "spans" / f"{self.source}.json").write_text(json.dumps({
            "first": interval[0], "end": interval[1], "target": "A green cube.",
        }))
        deliv_key = box.handles.save("export_video", "layer", dict(
            edited=self.source, layer_video=str(self.layer),
            start=interval[0], frames=interval[1] - interval[0],
        ))
        deliv_call = dict(name="export_video", reuse=deliv_key, args={})
        ret_inputs = dict(source=self.source, draft=str(self.layer))
        if with_masks:
            ret_inputs["masks"] = str(self.masks)
        ret_key = box.handles.save("layer_retouch", "retouch", ret_inputs)
        ret_call = dict(name="layer_retouch", reuse=ret_key, args={}, dry_run=True)
        res = dict(retouch_call=ret_call, **({"masks": str(self.masks)} if with_masks else {}))
        take = box.takes.add(
            on=None, root=self.source, source=self.source, frames=interval[1] - interval[0],
            action="replace", query="cube", video=str(self.layer),
            delivered=str(self.delivered), delivery=deliv_call, result=res,
        )
        return take["take"], ret_call

    def _attach_real_runner(self, session):
        def run_tool(name, args):
            if name == "layer_retouch":
                out = layertools.layer_retouch(**args)
                if not args.get("dry_run") and isinstance(out, dict) and out.get("draft"):
                    session.made.add(os.path.abspath(out["draft"]))
                    prog = json.loads(Path(session.program).read_text()) if os.path.isfile(session.program) else []
                    prog.append({"tool": "layer_retouch", "args": dict(args), "result": dict(out)})
                    Path(session.program).write_text(json.dumps(prog))
                return out
            if name == "export_video":
                return TOOLS["export_video"].fn(**args)
            raise AssertionError(f"Unexpected tool: {name}")
        session.run_tool = run_tool

    def test_equivalent_raw_and_shorthand_preview_apply_export_and_finish(self):
        """Shorthand and raw calls produce identical prepared handles, apply, verified export with audio, and finish."""
        session, box = _make_video_session(self.tmp / "equiv", self.clip, keep_images=4)
        self._attach_real_runner(session)
        tname, ret_call = self._seed_take(session, box, with_masks=True, interval=(2, 20))

        # 1. Single-frame first == last (one key = one frame) with source donor (same-time).
        rect_one = {"take": tname, "box": [32, 18, 60, 42], "first": 6, "last": 6, "donor": "source"}
        p_short_one = box.call("tool_call", {"rectangle": rect_one})
        raw_one = {"keys": [[6, 32, 18, 60, 18, 60, 42, 32, 42]]}
        p_raw_one = box.call("tool_call", {
            "name": "layer_retouch", "reuse": ret_call["reuse"],
            "args": {"patches": [raw_one]}, "dry_run": True,
        })
        self.assertEqual(p_short_one["prepared"], p_raw_one["prepared"])
        self.assertEqual(p_short_one["out"], p_raw_one["out"])
        self.assertFalse(os.path.exists(p_short_one["out"]))  # preview never writes patch!
        self.assertEqual(p_short_one["visible_interval"], [2, 20])
        self.assertEqual(p_short_one["visible_first"], 2)
        self.assertEqual(p_short_one["visible_last"], 19)
        self.assertEqual(p_short_one["visible_frame_count"], 18)
        row_one = p_short_one["patches"][0]
        self.assertEqual(row_one["key_count"], 1)
        self.assertEqual(row_one["covered_interval"], [6, 7])
        self.assertEqual(row_one["visible_interval"], [6, 7])
        self.assertEqual(row_one["visible_first"], 6)
        self.assertEqual(row_one["visible_last"], 6)
        self.assertEqual(row_one["visible_frame_count"], 1)
        self.assertEqual(row_one["donor_source"], "source")
        self.assertEqual(row_one["donor_timing"], "same_time")
        self.assertEqual(p_short_one["preview_note"], review.VERIFIED_PREVIEW_NOTE)
        self.assertNotIn("warning", p_short_one)
        self.assertEqual(p_short_one["preview_crop"]["label"], "proposed_extent_pre_write_pixels")
        self.assertEqual(len(session.images), 1)  # deduplicated between short & raw identical preview!

        # 2. Multi-frame inclusive span up to last visible frame (19) with fixed draft donor (frame=4).
        rect_span = {"take": tname, "box": [32, 18, 60, 42], "first": 6, "last": 19, "donor": "draft", "frame": 4}
        p_short_span = box.call("tool_call", {"rectangle": rect_span})
        raw_span = {"keys": [[6, 32, 18, 60, 18, 60, 42, 32, 42],
                             [19, 32, 18, 60, 18, 60, 42, 32, 42]],
                    "draft": True, "frame": 4}
        p_raw_span = box.call("tool_call", {
            "name": "layer_retouch", "reuse": ret_call["reuse"],
            "args": {"patches": [raw_span]}, "dry_run": True,
        })
        self.assertEqual(p_short_span["prepared"], p_raw_span["prepared"])
        self.assertTrue(p_short_span["constraints"]["has_limit_masks"])
        row_span = p_short_span["patches"][0]
        self.assertEqual(row_span["key_count"], 2)
        self.assertEqual(row_span["covered_interval"], [6, 20])
        self.assertEqual(row_span["visible_first"], 6)
        self.assertEqual(row_span["visible_last"], 19)
        self.assertEqual(row_span["visible_frame_count"], 14)
        self.assertEqual(row_span["donor_source"], "draft")
        self.assertEqual(row_span["donor_timing"], "fixed_frame")
        self.assertEqual(row_span["donor_frame"], 4)
        self.assertIn("donor_time_s", row_span)
        self.assertIn("destination_times_s", row_span)

        # 3. Execute prepared unchanged -> real pixel write, verified apply note, verified export_video with audio.
        applied = box.call("tool_call", dict(p_short_span["prepared"]))
        self.assertTrue(os.path.isfile(applied["draft"]))
        self.assertEqual(applied["next_step"], review.VERIFIED_APPLY_NOTE)
        self.assertIn("export_call", applied)
        self.assertEqual(applied["finish_args"], {"final_run": applied["draft"]})
        # Check pixel fix: frame 7 inside box now matches clean draft frame 4 (green), not red artifact!
        patched = viz.read_video(applied["draft"])
        self.assertGreater(int(patched[7, 30, 46, 1]), 150)
        self.assertLess(int(patched[7, 30, 46, 0]), 80)

        # Real CPU export_video via returned export_call + real agent.Session finish with verified packet & audio.
        args_ns = SimpleNamespace(
            session=str(session.dir), video=str(self.clip), reference=[], reference_video=[],
            finish_edit=True, keep_images=0, dry_run_only=False, take=None, docs=[],
            max_renders=10, prompt_file=None, look_prompt_file=None,
        )
        real_sess = agent.Session(args_ns)
        real_sess.video = box
        box.session = real_sess
        real_sess.made = set(session.made)
        real_sess.program = session.program
        real_sess.harness = set(TOOLS)
        real_sess.allowed = set(TOOLS) | box.controls | {"finish"}
        real_sess.offered = {
            t["function"]["name"]: t["function"]["parameters"]
            for t in box.tools if "parameters" in t["function"]
        }
        with patch.object(agent, "RH", str(self.tmp)), \
                patch.object(agent, "call_tool_cli", side_effect=lambda name, a, prog, dry, cwd: registry.call(name, a, dry_run=dry)):
            exported = json.loads(real_sess.tool_result("tool_call", json.dumps(applied["export_call"])))
            self.assertNotIn("error", exported, exported)
            edited_view = exported["views"]["edited"]
            self.assertTrue(edited_view["packets_verified"])
            self.assertTrue(os.path.isfile(edited_view["path"]))
            self.assertEqual(exported["finish_args"]["final_run"], edited_view["path"])
            with av.open(edited_view["path"]) as container:
                self.assertGreaterEqual(len(container.streams.audio), 1)
                self.assertEqual(container.streams.video[0].width, 80)
                self.assertEqual(container.streams.video[0].height, 56)
            fin = json.loads(real_sess.tool_result("finish", json.dumps({
                **exported["finish_args"],
                "report": "Patched frames 6-19 from clean draft frame 4; verified packets and audio.",
            })))
            self.assertNotIn("error", fin)
            self.assertEqual(real_sess.final_run, edited_view["path"])

    def test_self_copy_warning_and_no_false_warnings(self):
        """Warn on single untransformed draft self-copy; never warn on transformed, tone-matched, plate, or multi-patch."""
        session, box = _make_video_session(self.tmp / "selfcopy", self.clip, keep_images=0)
        self._attach_real_runner(session)
        _, ret_call = self._seed_take(session, box, with_masks=True, interval=(2, 20))
        poly = [32, 18, 60, 18, 60, 42, 32, 42]

        # Positive 1: single untransformed draft same-time self-copy.
        p1 = box.call("tool_call", {
            "name": "layer_retouch", "reuse": ret_call["reuse"], "dry_run": True,
            "args": {"patches": [{"keys": [[6, *poly], [9, *poly]], "draft": True}]},
        })
        self.assertEqual(p1.get("warning"), review.SELF_COPY_WARNING)

        # Positive 2: single untransformed draft fixed-frame self-copy on single frame [6].
        p2 = box.call("tool_call", {
            "name": "layer_retouch", "reuse": ret_call["reuse"], "dry_run": True,
            "args": {"patches": [{"keys": [[6, *poly]], "draft": True, "frame": 6}]},
        })
        self.assertEqual(p2.get("warning"), review.SELF_COPY_WARNING)

        # Negatives (NO false warnings):
        from PIL import Image
        plate_png = self.tmp / "plate.png"
        Image.fromarray(np.full((64, 96, 3), 120, np.uint8)).save(plate_png)
        negatives = [
            # Source donor (same-time)
            {"patches": [{"keys": [[6, *poly]]}]},
            # Fixed draft frame outside single frame / across span
            {"patches": [{"keys": [[6, *poly], [9, *poly]], "draft": True, "frame": 4}]},
            # Transformed via offset
            {"patches": [{"keys": [[6, *poly]], "draft": True, "offset": [4, 0]}]},
            # Transformed via affine points
            {"patches": [{"keys": [[6, *poly]], "draft": True, "points": [32, 18, 60, 18, 60, 42]}]},
            # Transformed via shutter / bias / sharp / texture
            {"patches": [{"keys": [[6, *poly]], "draft": True, "shutter": [2, 0, 0]}]},
            {"patches": [{"keys": [[6, *poly]], "draft": True, "bias": [5, 0, 0]}]},
            {"patches": [{"keys": [[6, *poly]], "draft": True, "texture": 3}]},
            # Tone-matched
            {"patches": [{"keys": [[6, *poly]], "draft": True}], "match_tone": True},
            # Plate donor
            {"patches": [{"keys": [[6, *poly]], "plate": str(plate_png)}]},
            # Multi-patch / layered
            {"patches": [{"keys": [[6, *poly]], "draft": True}, {"keys": [[7, *poly]]}]},
        ]
        for extra_args in negatives:
            prev = box.call("tool_call", {
                "name": "layer_retouch", "reuse": ret_call["reuse"], "dry_run": True,
                "args": extra_args,
            })
            self.assertNotIn("warning", prev, f"Unexpected self-copy warning for {extra_args}")

        # Unverified geometry (geometry_available=False) must NOT fabricate a warning.
        self.assertFalse(review.identical_donor(
            {"patches": [{"keys": [[6, *poly]], "draft": True}]},
            {"geometry_available": False, "patches": [{"donor_source": "draft", "donor_timing": "same_time"}]},
        ))

    def test_stale_offer_blocks_application_after_shorthand_preview(self):
        session, box = _make_video_session(self.tmp / "stale", self.clip, keep_images=0)
        self._attach_real_runner(session)
        tname, _ = self._seed_take(session, box, with_masks=True, interval=(2, 20))

        prev = box.call("tool_call", {"rectangle": {
            "take": tname, "box": [32, 18, 60, 42], "first": 6, "last": 9, "donor": "source",
        }})
        # Mutate draft bytes after preview -> prepared apply must fail closed!
        orig_bytes = self.layer.read_bytes()
        with open(self.layer, "ab") as fh:
            fh.write(b"\x00")
        with self.assertRaises(ToolError):
            box.call("tool_call", dict(prev["prepared"]))
        # Restoring bytes but deleting the source record must STILL fail closed!
        self.layer.write_bytes(orig_bytes)
        (Path(client.JOBS) / self.source / "record.json").unlink()
        with self.assertRaises(ToolError):
            box.call("tool_call", dict(prev["prepared"]))

    def test_fully_absent_legacy_retouch_handle_stays_invalid(self):
        """Missing source + missing draft + no layer_sha256 must fail closed for both retouch & preview handles."""
        session, box = _make_video_session(self.tmp / "absent", self.clip, keep_images=0)
        self._attach_real_runner(session)
        patches = [dict(keys=[[6, 32, 18, 60, 18, 60, 42, 32, 42]], frame=4, draft=True)]
        ghost_draft = str(self.tmp / "missing_draft.mp4")
        ret_key = box.handles.save("layer_retouch", "retouch", {"source": "nosuch01", "draft": ghost_draft})
        prev_key = box.handles.save("layer_retouch", "preview", {
            "source": "nosuch01", "draft": ghost_draft, "patches": patches,
        })
        self.assertNotIn("layer_sha256", box.handles.read(ret_key))
        self.assertNotIn("layer_sha256", box.handles.read(prev_key))
        with self.assertRaises(ToolError):
            box.call("tool_call", {"name": "layer_retouch", "reuse": ret_key, "args": {"patches": patches}, "dry_run": True})
        with self.assertRaises(ToolError):
            box.call("tool_call", {"name": "layer_retouch", "reuse": prev_key, "args": {}})

    def test_real_masked_layer_remove_retouch_call_preview_and_reuse(self):
        """Real masked layer_remove -> explicit retouch_call -> dry_run preview -> prepared reuse keeps inputs intact."""
        session, box = _make_video_session(self.tmp / "masked_remove", self.clip, keep_images=0)
        parent_bytes = self.layer.read_bytes()
        masks_bytes = self.masks.read_bytes()

        def _runner(name, args):
            if name == "layer_remove":
                out = {"draft": str(self.layer), "masks": str(self.masks)}
                session.made.add(os.path.abspath(str(self.layer)))
                prog = json.loads(Path(session.program).read_text()) if Path(session.program).is_file() else []
                prog.append({"tool": "layer_remove", "args": dict(args), "result": dict(out)})
                Path(session.program).write_text(json.dumps(prog))
                return out
            if name == "layer_retouch":
                out = layertools.layer_retouch(**args)
                if not args.get("dry_run") and isinstance(out.get("draft"), str):
                    session.made.add(os.path.abspath(out["draft"]))
                    prog = json.loads(Path(session.program).read_text()) if Path(session.program).is_file() else []
                    prog.append({"tool": "layer_retouch", "args": dict(args), "result": dict(out)})
                    Path(session.program).write_text(json.dumps(prog))
                return out
            raise AssertionError(f"unexpected tool {name}")

        session.run_tool = _runner
        removed = box.invoke("layer_remove", {"source": self.source, "query": "cube"})
        ret_call = removed["retouch_call"]
        self.assertEqual(ret_call["name"], "layer_retouch")
        self.assertTrue(ret_call["dry_run"])
        patches = [dict(keys=[
            [6, 32, 18, 60, 18, 60, 42, 32, 42],
            [9, 32, 18, 60, 18, 60, 42, 32, 42],
        ], frame=4, draft=True)]
        preview = box.call("tool_call", dict(ret_call, args={"patches": patches}))
        self.assertTrue(preview["dry_run"])
        self.assertIn("prepared", preview)
        applied = box.call("tool_call", dict(preview["prepared"]))
        self.assertTrue(os.path.isfile(applied["draft"]))
        self.assertNotEqual(os.path.realpath(applied["draft"]), os.path.realpath(str(self.layer)))
        # Parent layer and source masks remain untouched.
        self.assertEqual(self.layer.read_bytes(), parent_bytes)
        self.assertEqual(self.masks.read_bytes(), masks_bytes)

    def test_strict_schema_and_runtime_validation_errors(self):
        session, box = _make_video_session(self.tmp / "strict", self.clip, keep_images=0)
        self._attach_real_runner(session)
        tname, ret_call = self._seed_take(session, box, with_masks=False, interval=(2, 20))
        tc_schema = next(t["function"]["parameters"] for t in box.tools if t["function"]["name"] == "tool_call")

        valid = {"take": tname, "box": [32, 18, 60, 42], "first": 6, "last": 9, "donor": "source"}
        self.assertIsNone(registry.misfit("tool_call", {"rectangle": valid}, tc_schema))

        # 1. Mixed top-level fields with rectangle -> strictly rejected at runtime.
        for mixed in (
            {"rectangle": valid, "recipe": "donor_retouch"},
            {"rectangle": valid, "name": "layer_retouch"},
            {"rectangle": valid, "reuse": ret_call["reuse"]},
            {"rectangle": valid, "args": {}},
            {"rectangle": valid, "dry_run": True},
            {"rectangle": valid, "dry_run": False},
            {"rectangle": valid, "full": True},
            {"rectangle": valid, "extra": 1},
        ):
            with self.assertRaises(ToolError, msg=f"Should reject mixed {mixed}"):
                box.call("tool_call", mixed)

        # 2. Schema-level & runtime rejections (missing take, unknown keys, bools, wrong donor, bad box length).
        schema_bad = [
            {**valid, "extra": 1},
            {"box": [32, 18, 60, 42], "first": 6, "last": 9, "donor": "source"},  # missing take
            {**valid, "first": True},
            {**valid, "last": False},
            {**valid, "box": [False, 18, 60, 42]},
            {**valid, "box": [32, 18, 60]},
            {**valid, "donor": "plate"},
            {**valid, "donor": "draft", "frame": True},
        ]
        for bad in schema_bad:
            self.assertIsNotNone(registry.misfit("tool_call", {"rectangle": bad}, tc_schema), f"Schema should reject {bad}")
            with self.assertRaises(ToolError, msg=f"Runtime should reject {bad}"):
                box.call("tool_call", {"rectangle": bad})

        # 3. Runtime semantic bounds/donor rejections (NO silent clipping!).
        runtime_bad = [
            {**valid, "take": "take99"},
            {**valid, "take": "latest"},
            {**valid, "box": [32, 18, 32, 42]},       # empty width
            {**valid, "box": [32, 42, 60, 18]},       # inverted height
            {**valid, "box": [0, 18, 60, 42]},        # left < source_box.x0 (8) — padding!
            {**valid, "box": [32, 0, 60, 42]},        # top < source_box.y0 (4) — padding!
            {**valid, "box": [32, 18, 96, 42]},       # right > source_box.x1 (88) — padding!
            {**valid, "box": [32, 18, 60, 64]},       # bottom > source_box.y1 (60) — padding!
            {**valid, "first": 1, "last": 6},         # before visible start (2)
            {**valid, "first": 6, "last": 20},        # == half-open end (20)
            {**valid, "first": 9, "last": 6},         # first > last
            {**valid, "frame": 4},                    # source donor with frame
            {**valid, "donor": "draft"},              # draft donor without frame
            {**valid, "donor": "draft", "frame": 1},  # draft frame before visible start
            {**valid, "donor": "draft", "frame": 20}, # draft frame at/after visible end
            {**valid, "donor": "draft", "frame": 6},  # draft frame on faulty interval start
            {**valid, "donor": "draft", "frame": 8},  # draft frame inside faulty interval
            {**valid, "donor": "draft", "frame": 9},  # draft frame on faulty interval end
        ]
        for bad in runtime_bad:
            with self.assertRaises(ToolError, msg=f"Should reject {bad}"):
                box.call("tool_call", {"rectangle": bad})

        # 4. Take with no offer or hidden override on offer -> rejected.
        t2 = box.takes.add(
            on=None, root=self.source, source=self.source, frames=18,
            action="replace", query="cube", video=str(self.layer), result={},
        )["take"]
        with self.assertRaises(ToolError):
            box.call("tool_call", {"rectangle": {**valid, "take": t2}})

    def test_tool_discovery_gates_rectangle_and_resume_reuses_binding(self):
        """rectangle is advertised only when Video + finish_edit + layer_retouch; survives session resume; raw works."""
        # 1. Video with finish_edit=True & layer_retouch -> advertised.
        s_on, b_on = _make_video_session(self.tmp / "disc_on", self.clip, finish_edit=True)
        tc_on = next(t["function"]["parameters"] for t in b_on.tools if t["function"]["name"] == "tool_call")
        self.assertIn("rectangle", tc_on["properties"])

        # 2. Video with finish_edit=False -> NOT advertised & rejected at runtime.
        _, b_off = _make_video_session(self.tmp / "disc_off", self.clip, finish_edit=False)
        tc_off = next(t["function"]["parameters"] for t in b_off.tools if t["function"]["name"] == "tool_call")
        self.assertNotIn("rectangle", tc_off["properties"])
        self.assertIsNotNone(registry.misfit("tool_call", {"rectangle": {"take": "take1"}}, tc_off))
        with self.assertRaises(ToolError):
            b_off.call("tool_call", {"rectangle": {"take": "take1", "box": [8, 4, 40, 32],
                                                   "first": 2, "last": 4, "donor": "source"}})

        # 3. Video without layer_retouch offered -> NOT advertised & rejected at runtime.
        _, b_noret = _make_video_session(
            self.tmp / "disc_noret", self.clip,
            offered_names=[n for n in TOOLS if n != "layer_retouch"], finish_edit=True,
        )
        tc_noret = next(t["function"]["parameters"] for t in b_noret.tools if t["function"]["name"] == "tool_call")
        self.assertNotIn("rectangle", tc_noret["properties"])

        # 4. Take session -> NOT advertised & rejected at runtime.
        take_dir = self.tmp / "take_sess"
        take_dir.mkdir()
        t_sess = SimpleNamespace(dir=str(take_dir), a=SimpleNamespace(take=self.source, finish_edit=True), images=[])
        take_box = Take(t_sess, _fn, [{"function": {"name": n}} for n in TOOLS])
        tc_take = next(t["function"]["parameters"] for t in take_box.tools if t["function"]["name"] == "tool_call")
        self.assertNotIn("rectangle", tc_take["properties"])
        with self.assertRaises(ToolError):
            take_box.call("tool_call", {"rectangle": {"take": "take1", "box": [8, 4, 40, 32],
                                                      "first": 2, "last": 4, "donor": "source"}})

        # 5. Session resume: create take in session 1 -> preview via rectangle in resumed session 2 -> apply in session 3.
        self._attach_real_runner(s_on)
        tname, _ = self._seed_take(s_on, b_on, with_masks=True, interval=(2, 20))
        b_on._save_state()

        # Resumed session 2 (brand-new Video instance pointing at the same session folder).
        s_res2 = SimpleNamespace(
            dir=s_on.dir, a=s_on.a, images=[], program=s_on.program, made=set(s_on.made),
        )
        self._attach_real_runner(s_res2)
        b_res2 = Video(s_res2, _fn, [{"function": {"name": n}} for n in TOOLS])
        b_res2.direct = False
        prev2 = b_res2.call("tool_call", {"rectangle": {
            "take": tname, "box": [32, 18, 60, 42], "first": 6, "last": 9, "donor": "source",
        }})
        self.assertIn("prepared", prev2)

        # Resumed session 3 applies the prepared call cleanly.
        s_res3 = SimpleNamespace(
            dir=s_on.dir, a=s_on.a, images=[], program=s_on.program, made=set(s_on.made),
        )
        self._attach_real_runner(s_res3)
        b_res3 = Video(s_res3, _fn, [{"function": {"name": n}} for n in TOOLS])
        b_res3.direct = False
        applied3 = b_res3.call("tool_call", dict(prev2["prepared"]))
        self.assertTrue(os.path.isfile(applied3["draft"]))
        self.assertIn("export_call", applied3)

        # 6. Safe raw expert layer_retouch path (free polygon + offset) still works unmodified.
        raw_expert = b_res3.call("tool_call", {
            "name": "layer_retouch",
            "args": {
                "source": self.source, "draft": str(self.layer),
                "patches": [{"keys": [[6, 32, 18, 60, 18, 46, 42]], "offset": [2, 0]}],
            },
            "dry_run": True,
        })
        self.assertTrue(raw_expert["dry_run"])
        self.assertEqual(raw_expert["patches"][0]["donor_source"], "source")
        self.assertNotIn("warning", raw_expert)


if __name__ == "__main__":
    unittest.main()
