# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Tests for generated-Take reimport audio-preservation check at the public finish boundary."""
import argparse
import hashlib
import json
import os
import tempfile
import time
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

from freedirector import agent
from freedirector.harness.rendering import cinema
from freedirector.harness import client
from freedirector.video_agent import Take, Video


def _write_mp4(path, frames, *, fps=24, audio_freqs=None, sample_rate=48000, layout="stereo",
               audio_pts_shift=0, mutate_packet_idx=None):
    """Encode synthetic RGB uint8 (T, H, W, 3) frames and optional deterministic AAC into an MP4."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(frames.shape[1]), int(frames.shape[2])
    n = int(frames.shape[0])
    channels = 1 if layout == "mono" else 2
    options = {"movie_timescale": str(int(sample_rate)), "movflags": "+faststart", "use_editlist": "1"}
    tmp_path = p if (audio_pts_shift == 0 and mutate_packet_idx is None) else p.with_suffix(".pre.mp4")
    with av.open(str(tmp_path), mode="w", format="mp4", options=options) as container:
        vs = container.add_stream("libx264", rate=fps)
        vs.width = w
        vs.height = h
        vs.pix_fmt = "yuv420p"
        vs.options = {"crf": "18", "preset": "ultrafast"}
        aus = None
        if audio_freqs is not None:
            aus = container.add_stream("aac", rate=sample_rate)
            aus.layout = layout
            aus.bit_rate = 128000
        for arr in frames:
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr, dtype=np.uint8), format="rgb24")
            for pkt in vs.encode(vf):
                container.mux(pkt)
        for pkt in vs.encode():
            container.mux(pkt)
        if aus is not None:
            total_samples = int(round(n / fps * sample_rate))
            t = np.arange(total_samples, dtype=np.float64) / sample_rate
            freqs = tuple(audio_freqs)
            pcm = np.zeros((channels, total_samples), dtype=np.float32)
            for ch in range(channels):
                f = freqs[ch % len(freqs)]
                pcm[ch] = 0.35 * np.sin(2.0 * np.pi * f * t).astype(np.float32)
            frame_sz = aus.codec_context.frame_size or 1024
            pts = 0
            for off in range(0, total_samples, frame_sz):
                chunk = pcm[:, off:off + frame_sz]
                if chunk.shape[1] < frame_sz:
                    chunk = np.pad(chunk, ((0, 0), (0, frame_sz - chunk.shape[1])))
                af = av.AudioFrame.from_ndarray(np.ascontiguousarray(chunk, dtype=np.float32),
                                                format="fltp", layout=layout)
                af.sample_rate = sample_rate
                af.pts = pts
                pts += chunk.shape[1]
                for pkt in aus.encode(af):
                    container.mux(pkt)
            for pkt in aus.encode():
                container.mux(pkt)
    if tmp_path != p:
        with av.open(str(tmp_path), mode="r") as inp, av.open(str(p), mode="w", format="mp4", options=options) as out:
            vi = inp.streams.video[0]
            ai = inp.streams.audio[0]
            vo = out.add_stream_from_template(vi)
            ao = out.add_stream_from_template(ai)
            for pkt in inp.demux(vi):
                if not pkt.size:
                    continue
                pkt.stream = vo
                out.mux(pkt)
            inp.seek(0)
            idx = 0
            for pkt in inp.demux(ai):
                if not pkt.size:
                    continue
                if audio_pts_shift:
                    pkt.pts += audio_pts_shift
                    pkt.dts += audio_pts_shift
                if mutate_packet_idx is not None and idx == mutate_packet_idx:
                    raw = bytearray(bytes(pkt))
                    raw[-1] ^= 0x01
                    new_pkt = av.Packet(bytes(raw))
                    new_pkt.pts = pkt.pts
                    new_pkt.dts = pkt.dts
                    new_pkt.duration = pkt.duration
                    new_pkt.time_base = pkt.time_base
                    new_pkt.stream = ao
                    out.mux(new_pkt)
                else:
                    pkt.stream = ao
                    out.mux(pkt)
                idx += 1
        tmp_path.unlink()
    return str(p)


def _mux_exact_audio_copy(video_only_mp4, audio_source_mp4, output_mp4):
    """Copy exact timed audio packets and stream template from audio_source_mp4 onto video_only_mp4."""
    out_p = Path(output_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video_only_mp4), mode="r") as vin, av.open(str(audio_source_mp4), mode="r") as ain:
        vi = vin.streams.video[0]
        ai = ain.streams.audio[0]
        options = {"movie_timescale": str(ai.rate), "movflags": "+faststart", "use_editlist": "1"}
        with av.open(str(out_p), mode="w", format="mp4", options=options) as out:
            vo = out.add_stream_from_template(vi)
            ao = out.add_stream_from_template(ai)
            for pkt in vin.demux(vi):
                if not pkt.size:
                    continue
                pkt.stream = vo
                out.mux(pkt)
            for pkt in ain.demux(ai):
                if not pkt.size:
                    continue
                pkt.stream = ao
                out.mux(pkt)
    return str(out_p)


def _decode_audio_pcm(path):
    chunks = []
    with av.open(str(path), mode="r") as c:
        for f in c.decode(audio=0):
            chunks.append(f.to_ndarray().astype(np.float64))
    return np.concatenate(chunks, axis=1)


def _make_frames(n=12, h=64, w=96, *, mode="orig"):
    out = np.zeros((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        out[i, :, :, 0] = 32
        out[i, :, :, 1] = 68 + i * 6
        out[i, :, :, 2] = 112
        if mode == "orig":
            out[i, 16:48, 20:76] = (48, 138, 196)
        elif mode == "edited":
            out[i, 16:48, 20:76] = (232, 62, 48)
        elif mode == "alt":
            out[i, 16:48, 20:76] = (54, 210, 84)
    return out


def _make_job(jobs_dir, job_id, frames, *, kind="generate", source=None, fps=24, audio_freqs=None,
              sample_rate=48000, layout="stereo", audio_source_mp4=None, extra_job=None,
              audio_pts_shift=0, mutate_packet_idx=None):
    jdir = Path(jobs_dir) / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    vpath = jdir / "video.mp4"
    if audio_source_mp4 is not None:
        v_only = jdir / "_v_only.mp4"
        _write_mp4(v_only, frames, fps=fps, audio_freqs=None)
        _mux_exact_audio_copy(v_only, audio_source_mp4, vpath)
        v_only.unlink()
    else:
        _write_mp4(vpath, frames, fps=fps, audio_freqs=audio_freqs, sample_rate=sample_rate,
                   layout=layout, audio_pts_shift=audio_pts_shift, mutate_packet_idx=mutate_packet_idx)
    job = {"id": job_id, "kind": kind}
    if source is not None:
        job["source"] = source
    if extra_job:
        job.update(extra_job)
    rec = {
        "job": job,
        "canvas": [int(frames.shape[2]), int(frames.shape[1]), int(frames.shape[0])],
    }
    (jdir / "record.json").write_text(json.dumps(rec))
    return str(vpath)


def _record_program_composite(program_path, source_job, layer_path):
    rec = {
        "tool": "composite",
        "arguments": {"original": source_job},
        "result": {"video": str(layer_path)},
    }
    Path(program_path).write_text(json.dumps({"program": [rec]}))


def _take_session(sess_dir, take_id, *, finish_edit=True, review_before_finish=True,
                  keep_images=None, dry_run_only=False, video_arg=None, jobs=(), made=()):
    ns = argparse.Namespace(
        session=sess_dir, take=take_id, video=video_arg, reference=[], reference_video=[],
        finish_edit=finish_edit, dry_run_only=dry_run_only, keep_images=keep_images,
        code=False, plan_only=False, tools=None,
        prompt_file=None, look_prompt_file=None, max_renders=0, max_turns=0,
        hours=None, check_timeout=30, docs=[],
    )
    s = agent.Session(ns)
    Path(sess_dir).mkdir(parents=True, exist_ok=True)
    fn = lambda name, desc, props, req=(): {
        "type": "function",
        "function": {"name": name, "description": desc,
                     "parameters": {"type": "object", "properties": props, "required": list(req)}},
    }
    base_tools = agent.harness_tools() + [
        fn("finish", "finish", {"report": {"type": "string"}, "final_run": {"type": "string"}}, ["report"]),
        fn("view_image", "view", {"path": {"type": "string"}}, ["path"]),
    ]
    if video_arg is not None:
        s.video = Video(s, fn, base_tools)
    elif take_id is not None:
        s.video = Take(s, fn, base_tools)
    s.allowed = {
        "branch", "repair", "clip", "recanvas", "generate", "job", "latent_edit", "flowedit",
        "export_video", "finish", "view_image", "frames", "tool_call", "edit_recipe",
    }
    s.review_before_finish = review_before_finish
    s.jobs = list(jobs)
    s.made = set(made)
    return s


def _chat_reply(tool_calls):
    return {
        "choices": [{
            "message": {"role": "assistant", "content": None, "tool_calls": tool_calls},
            "finish_reason": "tool_calls",
        }],
        "usage": {"cost": 0.0},
    }


def _call_item(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class GeneratedReimportAudioTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.rh = self.root / "rh"
        self.jobs_dir = self.rh / "runs" / "jobs"
        self.out_dir = self.rh / "runs" / "harness"
        self.sess_dir = self.root / "session"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sess_dir.mkdir(parents=True, exist_ok=True)
        self._patches = [
            patch.object(agent, "RH", str(self.rh)),
            patch.object(client, "JOBS", str(self.jobs_dir)),
            patch.object(client, "OUT", str(self.out_dir)),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _setup_reimport_fixture(self, *, orig_freqs=(440.0, 660.0), cand_freqs=(990.0, 1320.0),
                                keep_audio=True, sample_rate=48000, cand_rate=48000,
                                cand_layout="stereo", exact_copy=False,
                                audio_pts_shift=0, mutate_packet_idx=None):
        orig_frames = _make_frames(12, mode="orig")
        edit_frames = _make_frames(12, mode="edited")
        gen0_mp4 = _make_job(self.jobs_dir, "gen0", orig_frames, kind="generate",
                             audio_freqs=orig_freqs, sample_rate=sample_rate)
        layer_silent = _write_mp4(self.sess_dir / "working_silent.mp4", edit_frames, audio_freqs=None)
        _make_job(
            self.jobs_dir, "imp1", edit_frames, kind="import", audio_freqs=None,
            extra_job={"path": layer_silent, "noise_from": "gen0", "audio_from": "gen0", "start_s": 0},
        )
        b1_mp4 = _make_job(
            self.jobs_dir, "b1", edit_frames, kind="branch", source="imp1",
            audio_freqs=None if exact_copy else cand_freqs,
            sample_rate=cand_rate, layout=cand_layout,
            audio_source_mp4=gen0_mp4 if exact_copy else None,
            extra_job={"keep_audio": keep_audio},
            audio_pts_shift=audio_pts_shift,
            mutate_packet_idx=mutate_packet_idx,
        )
        return gen0_mp4, layer_silent, b1_mp4

    def test_same_length_different_aac_rejected_even_after_visual_review_and_duplicate_or_last_turn(self):
        gen0_mp4, _, b1_mp4 = self._setup_reimport_fixture()
        # Confirm fixture reproduces the exact failure geometry: same codec, sample clock, channels,
        # and duration, while actual decoded audio is uncorrelated.
        with av.open(gen0_mp4) as c0, av.open(b1_mp4) as c1:
            a0, a1 = c0.streams.audio[0], c1.streams.audio[0]
            self.assertEqual(a0.codec_context.name, "aac")
            self.assertEqual(a1.codec_context.name, "aac")
            self.assertEqual(a0.rate, a1.rate)
            self.assertEqual(a0.time_base, a1.time_base)
            self.assertEqual(a0.channels, a1.channels)
            self.assertEqual(a0.duration * a0.time_base, a1.duration * a1.time_base)
        w0, w1 = _decode_audio_pcm(gen0_mp4).reshape(-1), _decode_audio_pcm(b1_mp4).reshape(-1)
        m = min(len(w0), len(w1))
        corr = float(np.corrcoef(w0[:m], w1[:m])[0, 1])
        self.assertLess(abs(corr), 0.05)

        s = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        self.assertEqual(s.video.planner.origin, "generated")
        self.assertTrue(s._generated_take_review())

        # Single finish call is rejected with actionable guidance and does not queue review sheets.
        res1 = s.run_tool("finish", {"report": "try b1", "final_run": "b1"})
        self.assertIn("error", res1)
        self.assertIn("audio preservation", res1["error"])
        self.assertIn("gen0", res1["error"])
        self.assertIn("export_video", res1["error"])
        self.assertIn("not an authorized layer_video", res1["error"])
        self.assertIsNone(s.done)
        self.assertIsNone(s.final_run)
        self.assertEqual(s.images, [])

        # Duplicate finish calls in the same tool_turn both fail closed.
        with s.tool_turn():
            dup1 = json.loads(s.tool_result("finish", json.dumps({"report": "dup1", "final_run": "b1"})))
            dup2 = json.loads(s.tool_result("finish", json.dumps({"report": "dup2", "final_run": "b1"})))
        self.assertIn("error", dup1)
        self.assertIn("error", dup2)
        self.assertIsNone(s.done)
        self.assertIsNone(s.final_run)

        # Forced final turn (last_turn=True, finish-only tool list, expired deadline) STILL refuses.
        s.allowed = {"finish"}
        s.deadline = time.time() - 10.0
        with s.tool_turn(last_turn=True):
            forced = json.loads(s.tool_result("finish", json.dumps({"report": "forced", "final_run": "b1"})))
        self.assertIn("error", forced)
        self.assertIsNone(s.done)
        self.assertIsNone(s.final_run)

        # Resumed transcript where b1 ALREADY received a delivered visual review sheet STILL refuses.
        sheet_path = self.sess_dir / "prior_sheet.png"
        Image.new("RGB", (64, 32), (100, 120, 140)).save(sheet_path)
        sheet_sha = hashlib.sha256(sheet_path.read_bytes()).hexdigest()
        b1_sha = hashlib.sha256(Path(b1_mp4).read_bytes()).hexdigest()
        transcript = self.sess_dir / "transcript.jsonl"
        now = "2024-01-01T22:00:00+00:00"
        recs = [
            {"t": now, "role": "assistant", "turn": 0, "tool_calls": [
                _call_item("c0", "finish", {"report": "try", "final_run": "b1"})
            ]},
            {"t": now, "role": "tool", "name": "finish", "tool_call_id": "c0", "renders": ["b1"],
             "content": json.dumps({
                 "pending_review": True,
                 "export_review": {
                     "review_kind": "direct_render",
                     "canonical_final_run": "b1",
                     "candidate": b1_mp4,
                     "candidate_sha256": b1_sha,
                     "sheet": str(sheet_path),
                     "sheet_sha256": sheet_sha,
                     "sheet_status": "pending_image_delivery",
                 },
             })},
            {"t": now, "role": "user", "images": [str(sheet_path)]},
        ]
        transcript.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        s_resumed = _take_session(str(self.sess_dir), "gen0", jobs=[])
        agent.resumed(str(transcript), [], s_resumed)
        self.assertIn("b1", s_resumed.jobs)
        # Confirm visual review was recorded as delivered on resume, yet audio gate still blocks finish.
        self.assertTrue(s_resumed._review_state()["shown"])
        after_resume = s_resumed.run_tool("finish", {"report": "confirm after resume", "final_run": "b1"})
        self.assertIn("error", after_resume)
        self.assertIn("audio preservation", after_resume["error"])
        self.assertIsNone(s_resumed.done)
        self.assertIsNone(s_resumed.final_run)

    def test_preservation_request_survives_changed_record_and_restart(self):
        self._setup_reimport_fixture()
        args = {"source": "imp1", "prompt": "p", "keep_audio": True}
        live = _take_session(str(self.sess_dir), "gen0")
        reply = {"job": "b1", "status": "done"}
        with patch.object(agent, "call_tool_cli", return_value=reply):
            live.tool_result("branch", json.dumps(args))
        self.assertEqual(live.jobs, ["b1"])
        path = self.jobs_dir / "b1" / "record.json"
        original = json.loads(path.read_text())
        transcript = self.sess_dir / "resume.jsonl"
        sessions = {"live": live}
        for mode, name, values, renders in (
            ("direct", "branch", args, {"render": "b1"}),
            ("wrapped", "tool_call", {"name": "branch", "args": args}, {"renders": ["b1"]}),
            ("raw", "job", {"spec": json.dumps(dict(args, kind="branch"))}, {"render": "b1"}),
            ("prepared", "tool_call", {"reuse": "preview1", "args": {}},
             {"render": "b1", "audio_requests": {"b1": "imp1"}}),
        ):
            rows = [
                {"role": "assistant", "tool_calls": [_call_item("c", name, values)]},
                {"role": "tool", "name": name, "tool_call_id": "c", "content": json.dumps(reply), **renders},
            ]
            transcript.write_text("".join(json.dumps(r) + "\n" for r in rows))
            sessions[mode] = _take_session(str(self.sess_dir), "gen0")
            agent.resumed(str(transcript), [], sessions[mode])
        for change in ({"keep_audio": False}, {"source": "gen0"}, None):
            if change is None:
                path.unlink()
            else:
                path.write_text(json.dumps(dict(original, job={**original["job"], **change})))
            for name, session in sessions.items():
                with self.subTest(change=change, mode=name):
                    for _ in range(2):
                        with session.tool_turn():
                            result = session.run_tool("finish", {"report": "confirm", "final_run": "b1"})
                        self.assertIn("audio preservation", result.get("error", ""))
                        self.assertIn("export_video", result["error"])
                        self.assertIsNone(session.done)
                        self.assertIsNone(session.final_run)
                        self.assertFalse(session.images)

    def test_resumed_audio_intent_is_bound_to_call_and_turn(self):
        self._setup_reimport_fixture(keep_audio=False)
        session = _take_session(str(self.sess_dir), "gen0")
        transcript = self.sess_dir / "resume.jsonl"
        args = {"source": "imp1", "prompt": "p", "keep_audio": True}
        rows = [
            {"role": "assistant", "tool_calls": [_call_item("c", "branch", args)]},
            {"role": "tool", "name": "branch", "tool_call_id": "c", "content": "{}"},
            {"role": "assistant", "tool_calls": [_call_item("c", "branch", dict(args, keep_audio=False)),
                                                _call_item("d", "branch", args)]},
            {"role": "tool", "name": "branch", "tool_call_id": "c", "render": "b1", "content": "{}"},
            {"role": "tool", "name": "branch", "tool_call_id": "d", "content": "{}"},
        ]
        transcript.write_text("".join(json.dumps(r) + "\n" for r in rows))
        agent.resumed(str(transcript), [], session)
        with patch.object(agent, "_confined_audio_signature", side_effect=AssertionError):
            result = session.run_tool("finish", {"report": "changed sound", "final_run": "b1"})
        self.assertTrue(result.get("pending_review"))

    def test_missing_audio_track_and_silent_mismatch_and_silent_pair(self):
        # 1. Original has stereo AAC, reimported candidate is missing audio stream -> rejected.
        self._setup_reimport_fixture(orig_freqs=(440.0, 660.0), cand_freqs=None)
        s1 = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r1 = s1.run_tool("finish", {"report": "missing track", "final_run": "b1"})
        self.assertIn("error", r1)
        self.assertIn("missing the audio stream", r1["error"])
        self.assertIsNone(s1.done)

        # 2. Original is silent, candidate unexpectedly carries an audio stream -> rejected.
        self._setup_reimport_fixture(orig_freqs=None, cand_freqs=(440.0, 660.0))
        s2 = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r2 = s2.run_tool("finish", {"report": "unexpected audio", "final_run": "b1"})
        self.assertIn("error", r2)
        self.assertIn("silent", r2["error"])
        self.assertIsNone(s2.done)

        # 3. Both original and candidate are silent -> passes audio check and completes visual review.
        self._setup_reimport_fixture(orig_freqs=None, cand_freqs=None)
        s3 = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        with s3.tool_turn():
            hold = json.loads(s3.tool_result("finish", json.dumps({"report": "silent pair", "final_run": "b1"})))
        self.assertTrue(hold.get("pending_review"))
        self.assertIsNone(s3.done)
        msg = s3.image_message()
        self.assertTrue(agent.pictured(msg))
        with s3.tool_turn():
            ok = json.loads(s3.tool_result("finish", json.dumps({"report": "silent pair confirmed", "final_run": "b1"})))
        self.assertTrue(ok.get("ok"))
        self.assertEqual(ok.get("final_run"), "b1")
        self.assertEqual(ok.get("export_review_status"), "reviewed")
        self.assertEqual(s3.final_run, "b1")

    def test_preserved_packet_copy_passes_and_subtle_packet_or_clock_or_tamper_mismatches_fail(self):
        # 1. Exact stream-copied AAC packets pass audio verification and complete visual review.
        gen0_mp4, _, b1_mp4 = self._setup_reimport_fixture(exact_copy=True)
        s = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        with s.tool_turn():
            hold = json.loads(s.tool_result("finish", json.dumps({"report": "exact copy", "final_run": "b1"})))
        self.assertTrue(hold.get("pending_review"))
        self.assertTrue(agent.pictured(s.image_message()))
        with s.tool_turn():
            ok = json.loads(s.tool_result("finish", json.dumps({"report": "exact copy ok", "final_run": "b1"})))
        self.assertTrue(ok.get("ok"))
        self.assertEqual(ok.get("final_run"), "b1")
        self.assertEqual(ok.get("export_review_status"), "reviewed")

        # 2. Different sample rate / clock (44.1 kHz vs 48 kHz) rejected.
        self._setup_reimport_fixture(orig_freqs=(440.0, 660.0), cand_freqs=(440.0, 660.0),
                                     sample_rate=48000, cand_rate=44100)
        s_rate = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r_rate = s_rate.run_tool("finish", {"report": "rate mismatch", "final_run": "b1"})
        self.assertIn("error", r_rate)
        self.assertIn("codec parameters, sample clock", r_rate["error"])

        # 3. Different channel layout (mono vs stereo) rejected.
        self._setup_reimport_fixture(orig_freqs=(440.0, 440.0), cand_freqs=(440.0,), cand_layout="mono")
        s_ch = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r_ch = s_ch.run_tool("finish", {"report": "channel mismatch", "final_run": "b1"})
        self.assertIn("error", r_ch)
        self.assertIn("codec parameters, sample clock", r_ch["error"])

        # 4. Shifted packet PTS/DTS on otherwise identical audio rejected (header or packet timestamps differ).
        self._setup_reimport_fixture(orig_freqs=(440.0, 660.0), cand_freqs=(440.0, 660.0), audio_pts_shift=1024)
        s_pts = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r_pts = s_pts.run_tool("finish", {"report": "pts shift", "final_run": "b1"})
        self.assertIn("error", r_pts)
        self.assertNotIn("missing the audio stream", r_pts["error"])
        self.assertTrue(
            "timed audio packets" in r_pts["error"] or "stream timing" in r_pts["error"],
            msg=r_pts["error"],
        )

        # 5. Single mutated audio packet byte (identical header/timing/codec/length) rejected.
        self._setup_reimport_fixture(orig_freqs=(440.0, 660.0), cand_freqs=(440.0, 660.0), mutate_packet_idx=2)
        s_mut = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r_mut = s_mut.run_tool("finish", {"report": "mutated pkt", "final_run": "b1"})
        self.assertIn("error", r_mut)
        self.assertIn("timed audio packets", r_mut["error"])

        # 6. Tampered candidate replaced in-place on disk after branch was recorded is rejected by render_digests.
        gen0_mp4, _, b1_mp4 = self._setup_reimport_fixture(orig_freqs=(440.0, 660.0), cand_freqs=(990.0, 1320.0))
        s_tamp = _take_session(str(self.sess_dir), "gen0", jobs=[])
        with patch.object(agent, "call_tool_cli", return_value={"job": "b1", "status": "ok"}):
            s_tamp.run_tool("branch", {"source": "imp1", "prompt": "edit", "keep_audio": True})
        self.assertIn("b1", s_tamp.jobs)
        # Remux b1/video.mp4 in-place to copy gen0's audio after rendering.
        remuxed = self.sess_dir / "remuxed_b1.mp4"
        _mux_exact_audio_copy(b1_mp4, gen0_mp4, remuxed)
        os.replace(remuxed, b1_mp4)
        r_tamp = s_tamp.run_tool("finish", {"report": "tampered", "final_run": "b1"})
        self.assertIn("error", r_tamp)
        self.assertIn("modified or replaced", r_tamp["error"])

        # 7. Missing candidate record.json after branch(keep_audio=True) still fails closed.
        self._setup_reimport_fixture(orig_freqs=(440.0, 660.0), cand_freqs=(990.0, 1320.0))
        s_norec = _take_session(str(self.sess_dir), "gen0", jobs=[])
        with patch.object(agent, "call_tool_cli", return_value={"job": "b1", "status": "ok"}):
            s_norec.run_tool("branch", {"source": "imp1", "prompt": "edit", "keep_audio": True})
        (self.jobs_dir / "b1" / "record.json").unlink()
        r_norec = s_norec.run_tool("finish", {"report": "missing rec", "final_run": "b1"})
        self.assertIn("error", r_norec)
        self.assertIn("record unavailable", r_norec["error"])

        # 8. Symlinked original take video.mp4 fails closed.
        gen0_mp4, _, _ = self._setup_reimport_fixture(exact_copy=True)
        real_copy = self.root / "outside_gen0.mp4"
        os.replace(gen0_mp4, real_copy)
        os.symlink(real_copy, gen0_mp4)
        s_sym = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r_sym = s_sym.run_tool("finish", {"report": "symlink orig", "final_run": "b1"})
        self.assertIn("error", r_sym)
        self.assertIn("symlink", r_sym["error"])
        os.unlink(gen0_mp4)

        # 9. Candidate with two audio streams (even if stream 0 copies original) fails closed.
        gen0_mp4, _, b1_mp4 = self._setup_reimport_fixture(exact_copy=True)
        dual_mp4 = self.sess_dir / "dual_audio.mp4"
        with av.open(b1_mp4, "r") as inp, av.open(str(dual_mp4), "w", format="mp4") as out:
            vi = inp.streams.video[0]
            ai = inp.streams.audio[0]
            vo = out.add_stream_from_template(vi)
            ao0 = out.add_stream_from_template(ai)
            ao1 = out.add_stream_from_template(ai)
            for p in inp.demux(vi):
                if p.size:
                    p.stream = vo
                    out.mux(p)
            inp.seek(0)
            ap = [(bytes(p), p.pts, p.dts, p.duration, p.time_base) for p in inp.demux(ai) if p.size]
            for raw_b, pts, dts, dur, tb in ap:
                for dst in (ao0, ao1):
                    npkt = av.Packet(raw_b)
                    npkt.pts, npkt.dts, npkt.duration, npkt.time_base = pts, dts, dur, tb
                    npkt.stream = dst
                    out.mux(npkt)
        os.replace(dual_mp4, b1_mp4)
        s_dual = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r_dual = s_dual.run_tool("finish", {"report": "dual audio", "final_run": "b1"})
        self.assertIn("error", r_dual)
        self.assertIn("at most one audio stream", r_dual["error"])

        # 10. Truncated / corrupt candidate MP4 fails closed.
        gen0_mp4, _, b1_mp4 = self._setup_reimport_fixture(exact_copy=True)
        Path(b1_mp4).write_bytes(b"not a valid mp4 container")
        s_bad = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r_bad = s_bad.run_tool("finish", {"report": "corrupt", "final_run": "b1"})
        self.assertIn("error", r_bad)
        self.assertIn("cannot inspect audio stream", r_bad["error"])

    def test_nested_lineage_ancestors_and_ambiguous_or_broken_sources(self):
        orig_frames = _make_frames(12, mode="orig")
        edit_frames = _make_frames(12, mode="edited")
        alt_frames = _make_frames(12, mode="alt")
        gen0_mp4 = _make_job(self.jobs_dir, "gen0", orig_frames, kind="generate", audio_freqs=(440.0, 660.0))
        layer_silent = _write_mp4(self.sess_dir / "layer_s.mp4", edit_frames, audio_freqs=None)
        _make_job(self.jobs_dir, "imp1", edit_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "noise_from": "gen0", "audio_from": "gen0", "start_s": 0})
        _make_job(self.jobs_dir, "b1", edit_frames, kind="branch", source="imp1",
                  audio_freqs=(990.0, 1320.0), extra_job={"keep_audio": True})
        # Nested reimport: gen0 -> imp1 -> b1(keep_audio) -> imp2 -> b2_bad(keep_audio) / b2_good(exact copy)
        _make_job(self.jobs_dir, "imp2", alt_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "noise_from": "b1", "audio_from": "b1", "start_s": 0})
        _make_job(self.jobs_dir, "b2_bad", alt_frames, kind="branch", source="imp2",
                  audio_freqs=(880.0, 1100.0), extra_job={"keep_audio": True})
        _make_job(self.jobs_dir, "b2_good", alt_frames, kind="branch", source="imp2",
                  audio_source_mp4=gen0_mp4, extra_job={"keep_audio": True})
        # Multi-hop repair, latent_edit, and flowedit downstream of imp1.
        _make_job(self.jobs_dir, "r1", alt_frames, kind="repair", source="b1",
                  audio_freqs=(990.0, 1320.0), extra_job={"keep_audio": True})
        _make_job(self.jobs_dir, "le1", alt_frames, kind="latent_edit", source="imp1",
                  audio_freqs=(990.0, 1320.0))
        _make_job(self.jobs_dir, "fe1", alt_frames, kind="branch", source="imp1",
                  audio_freqs=(990.0, 1320.0), extra_job={"flowedit": {"target": "x"}})
        # noise_from-only and audio_from-only imports.
        _make_job(self.jobs_dir, "imp_nf", edit_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "noise_from": "gen0", "start_s": 0})
        _make_job(self.jobs_dir, "b_nf", edit_frames, kind="branch", source="imp_nf",
                  audio_freqs=(990.0, 1320.0), extra_job={"keep_audio": True})
        _make_job(self.jobs_dir, "imp_af", edit_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "audio_from": "gen0", "start_s": 0})
        _make_job(self.jobs_dir, "b_af", edit_frames, kind="branch", source="imp_af",
                  audio_freqs=(990.0, 1320.0), extra_job={"keep_audio": True})

        # Intermediate ancestor b0 intentionally generated new audio B (keep_audio=False);
        # reimport downstream of b0 must match b0's audio B, not gen0's audio A.
        b0_mp4 = _make_job(self.jobs_dir, "b0", edit_frames, kind="branch", source="gen0",
                           audio_freqs=(300.0, 500.0), extra_job={"keep_audio": False})
        _make_job(self.jobs_dir, "imp_b0", alt_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "noise_from": "b0", "audio_from": "b0", "start_s": 0})
        _make_job(self.jobs_dir, "b_b0_has_gen0", alt_frames, kind="branch", source="imp_b0",
                  audio_source_mp4=gen0_mp4, extra_job={"keep_audio": True})
        _make_job(self.jobs_dir, "b_b0_exact", alt_frames, kind="branch", source="imp_b0",
                  audio_source_mp4=b0_mp4, extra_job={"keep_audio": True})

        # Ambiguous / missing / trimmed / foreign / symlinked ancestor cases.
        _make_job(self.jobs_dir, "imp_conflict", edit_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "noise_from": "gen0", "audio_from": "b0", "start_s": 0})
        _make_job(self.jobs_dir, "b_conflict", edit_frames, kind="branch", source="imp_conflict",
                  audio_source_mp4=gen0_mp4, extra_job={"keep_audio": True})
        _make_job(self.jobs_dir, "imp_nosrc", edit_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "start_s": 0})
        _make_job(self.jobs_dir, "b_nosrc", edit_frames, kind="branch", source="imp_nosrc",
                  audio_source_mp4=gen0_mp4, extra_job={"keep_audio": True})
        _make_job(self.jobs_dir, "imp_offset", edit_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "noise_from": "gen0", "audio_from": "gen0", "start_s": 0.25})
        _make_job(self.jobs_dir, "b_offset", edit_frames, kind="branch", source="imp_offset",
                  audio_source_mp4=gen0_mp4, extra_job={"keep_audio": True})
        _make_job(self.jobs_dir, "imp_span", edit_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "noise_from": "gen0", "audio_from": "gen0",
                             "start_s": 0, "span_s": 0.5})
        _make_job(self.jobs_dir, "b_span", edit_frames, kind="branch", source="imp_span",
                  audio_source_mp4=gen0_mp4, extra_job={"keep_audio": True})
        _make_job(self.jobs_dir, "foreign_secret_take", orig_frames, kind="generate", audio_freqs=(440.0, 660.0))
        _make_job(self.jobs_dir, "imp_foreign", edit_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "noise_from": "foreign_secret_take",
                             "audio_from": "foreign_secret_take", "start_s": 0})
        _make_job(self.jobs_dir, "b_foreign", edit_frames, kind="branch", source="imp_foreign",
                  audio_source_mp4=gen0_mp4, extra_job={"keep_audio": True})

        all_jobs = [
            "b0", "b1", "b2_bad", "b2_good", "r1", "le1", "fe1", "b_nf", "b_af",
            "b_b0_has_gen0", "b_b0_exact", "b_conflict", "b_nosrc", "b_offset", "b_span", "b_foreign",
        ]
        s = _take_session(str(self.sess_dir), "gen0", jobs=all_jobs)

        for bad_job in ("b2_bad", "r1", "le1", "fe1", "b_nf", "b_af", "b_b0_has_gen0",
                        "b_conflict", "b_nosrc", "b_offset", "b_span"):
            res = s.run_tool("finish", {"report": f"try {bad_job}", "final_run": bad_job})
            self.assertIn("error", res, msg=f"expected rejection for {bad_job}")
            self.assertIsNone(s.done)

        res_foreign = s.run_tool("finish", {"report": "try foreign", "final_run": "b_foreign"})
        self.assertIn("error", res_foreign)
        self.assertNotIn("foreign_secret_take", res_foreign["error"])

        # Nested exact packet copy from gen0 passes audio check and completes visual review.
        with s.tool_turn():
            hold = json.loads(s.tool_result("finish", json.dumps({"report": "b2 good", "final_run": "b2_good"})))
        self.assertTrue(hold.get("pending_review"))
        self.assertTrue(agent.pictured(s.image_message()))
        with s.tool_turn():
            ok = json.loads(s.tool_result("finish", json.dumps({"report": "b2 good ok", "final_run": "b2_good"})))
        self.assertTrue(ok.get("ok"))
        self.assertEqual(ok.get("final_run"), "b2_good")

        # Exact packet copy from relevant audio-changing ancestor b0 passes audio check.
        s_b0 = _take_session(str(self.sess_dir), "gen0", jobs=["b0", "b_b0_exact"])
        with s_b0.tool_turn():
            hold_b0 = json.loads(s_b0.tool_result("finish", json.dumps({"report": "b0 exact", "final_run": "b_b0_exact"})))
        self.assertTrue(hold_b0.get("pending_review"))

        # Latent export_video(edited="b_nosrc", start=0, frames=12) path alias cannot bypass audio check.
        # Ensure recon.mp4 exists for imp_nosrc and tail_frames=0 so real cinema.export_video runs cleanly.
        imp_nosrc_dir = self.jobs_dir / "imp_nosrc"
        _write_mp4(imp_nosrc_dir / "recon.mp4", edit_frames, audio_freqs=None)
        imp_nosrc_rec = json.loads((imp_nosrc_dir / "record.json").read_text())
        imp_nosrc_rec["tail_frames"] = 0
        (imp_nosrc_dir / "record.json").write_text(json.dumps(imp_nosrc_rec))
        s_alias = _take_session(str(self.sess_dir), "gen0", jobs=["b_nosrc"])
        with patch.object(agent, "call_tool_cli", side_effect=lambda name, args, *a, **kw: cinema.export_video(**args)):
            exp_latent = s_alias.run_tool("export_video", {"edited": "b_nosrc", "start": 0, "frames": 12})
        self.assertNotIn("error", exp_latent)
        latent_path = exp_latent["views"]["edited"]["path"]
        # Deliver its sheet so visual review alone would not stop it.
        if s_alias.images:
            s_alias.image_message()
        res_alias = s_alias.run_tool("finish", {"report": "alias bypass", "final_run": latent_path})
        self.assertIn("error", res_alias)
        self.assertIn("audio preservation", res_alias["error"])
        self.assertIsNone(s_alias.done)

        # Symlinked ancestor record.json fails closed.
        rec_p = self.jobs_dir / "imp1" / "record.json"
        outside_rec = self.root / "outside_imp1_record.json"
        os.replace(rec_p, outside_rec)
        os.symlink(outside_rec, rec_p)
        s_symrec = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        r_symrec = s_symrec.run_tool("finish", {"report": "sym anc", "final_run": "b1"})
        self.assertIn("error", r_symrec)
        self.assertIn("symlink", r_symrec["error"])

    def _pixel_export(self, session, owner, start, count):
        layer = _write_mp4(self.sess_dir / f"composite_{owner}.mp4", _make_frames(12, mode="edited"))
        session.made.add(layer)
        _record_program_composite(session.program, owner, layer)
        with patch.object(agent, "call_tool_cli", side_effect=lambda name, args, *a, **kw: cinema.export_video(**args)):
            export = session.run_tool("export_video", dict(edited=owner, layer_video=layer, start=start, frames=count))
        self.assertTrue(export["views"]["edited"]["packets_verified"])
        self.assertTrue(agent.pictured(session.image_message()))
        return export

    def test_pixel_export_must_not_inherit_wrong_reimport_audio(self):
        original, _, branch = self._setup_reimport_fixture()
        session = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        for first, count in ((0, 12), (3, 6)):
            with self.subTest(first=first):
                export = self._pixel_export(session, "b1", first, count)
                if first == 0:
                    def hashes(path):
                        with av.open(path) as media:
                            return [hashlib.sha256(bytes(p)).digest() for p in media.demux(audio=0) if p.size]
                    actual = hashes(export["finish_args"]["final_run"])
                    self.assertEqual(actual, hashes(branch))
                    self.assertNotEqual(actual, hashes(original))
                for _ in range(2):
                    with session.tool_turn():
                        result = session.run_tool("finish", dict(report="confirm", **export["finish_args"]))
                    self.assertIn("timed audio packets", result.get("error", ""))
                    self.assertIn("export_video", result["error"])
                    self.assertIsNone(session.done)
                    self.assertIsNone(session.final_run)
        # The editor can rebuild on the correct original in the same conversation.
        recovered = self._pixel_export(session, "gen0", 0, 12)
        done = session.run_tool("finish", dict(report="original audio", **recovered["finish_args"]))
        self.assertTrue(done["ok"])
        self.assertEqual(done["export_review_status"], "reviewed")

    def test_pixel_export_valid_audio_cuts_and_opt_out(self):
        for options in ({"exact_copy": True}, {"exact_copy": True, "sample_rate": 44100},
                        {"orig_freqs": None, "cand_freqs": None}, {"keep_audio": False}):
            self._setup_reimport_fixture(**options)
            for first, count in ((0, 12), (3, 6), (1, 11)):
                with self.subTest(options=options, first=first):
                    session = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
                    export = self._pixel_export(session, "b1", first, count)
                    result = session.run_tool("finish", dict(report="confirm", **export["finish_args"]))
                    self.assertTrue(result.get("ok"), result)
                    self.assertEqual(result["export_review_status"], "reviewed")

    def test_pixel_export_requires_session_owner_and_intact_origin(self):
        self._setup_reimport_fixture(exact_copy=True)
        session = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        export = self._pixel_export(session, "b1", 0, 12)
        session.jobs.clear()
        for case in ("unknown owner", "missing record"):
            if case == "missing record":
                session.jobs.append("b1")
                (self.jobs_dir / "b1" / "record.json").unlink()
            result = session.run_tool("finish", dict(report="confirm", **export["finish_args"]))
            self.assertIn("audio preservation", result.get("error", ""), case)
            self.assertIsNone(session.done)

    def test_resumed_pixel_export_checks_selected_file_not_current_parent_video(self):
        original, _, branch = self._setup_reimport_fixture()
        session = _take_session(str(self.sess_dir), "gen0", jobs=["b1"])
        export = self._pixel_export(session, "b1", 3, 6)
        # Correcting the working file after the export does not fix the delivered MP4.
        Path(branch).write_bytes(Path(original).read_bytes())
        rows = [
            {"role": "tool", "name": "branch", "tool_call_id": "b", "render": "b1", "content": "{}"},
            {"role": "tool", "name": "tool_call", "tool_call_id": "e", "content": json.dumps(export),
             "made": [export["finish_args"]["final_run"]]},
            {"role": "user", "images": [export["export_review"]["sheet"]]},
        ]
        transcript = self.sess_dir / "resume.jsonl"
        transcript.write_text("".join(json.dumps(row) + "\n" for row in rows))
        restored = _take_session(str(self.sess_dir), "gen0")
        agent.resumed(str(transcript), [], restored)
        result = restored.run_tool("finish", dict(report="confirm", **export["finish_args"]))
        self.assertIn("timed audio packets", result.get("error", ""))
        self.assertIsNone(restored.done)

    def test_same_session_recovery_earlier_verified_pixel_export_and_raw_video_rejected_as_layer(self):
        gen0_mp4, _, b1_mp4 = self._setup_reimport_fixture()
        edit_frames = _make_frames(12, mode="edited")
        comp_mp4 = _write_mp4(self.sess_dir / "comp_on_gen0.mp4", edit_frames, audio_freqs=None)
        s = _take_session(str(self.sess_dir), "gen0", jobs=["b1"], made=[comp_mp4])
        _record_program_composite(s.program, "gen0", comp_mp4)

        # Earlier verified pixel export_video made from original take gen0 (real soundtrack.interval).
        with patch.object(agent, "call_tool_cli", side_effect=lambda name, args, *a, **kw: cinema.export_video(**args)):
            exp = s.run_tool("export_video", {"edited": "gen0", "layer_video": comp_mp4, "start": 0, "frames": 12})
        self.assertNotIn("error", exp)
        self.assertTrue(exp["views"]["edited"]["packets_verified"])
        exp_mp4 = exp["finish_args"]["final_run"]
        # Clear any queued images to prove the pixel export must still complete its own visual review.
        s.images.clear()

        # 1. Wrong-audio direct reimported render b1 is rejected, keeping session open.
        rej = s.run_tool("finish", {"report": "try b1", "final_run": "b1"})
        self.assertIn("error", rej)
        self.assertIsNone(s.done)
        self.assertIsNone(s.final_run)

        # 2. A raw job's video.mp4 is rejected as layer_video for export_video.
        bad_layer = s.run_tool("export_video", {"edited": "gen0", "layer_video": b1_mp4, "start": 0, "frames": 12})
        self.assertIn("error", bad_layer)

        # 3. Explicit selection of the verified pixel export completes its own visual review and closes cleanly.
        with s.tool_turn():
            hold = json.loads(s.tool_result("finish", json.dumps({"report": "use verified export", "final_run": exp_mp4})))
        self.assertTrue(hold.get("pending_review"))
        self.assertIsNone(s.done)
        self.assertTrue(agent.pictured(s.image_message()))
        with s.tool_turn():
            done = json.loads(s.tool_result("finish", json.dumps({"report": "verified export ok", "final_run": exp_mp4})))
        self.assertTrue(done.get("ok"))
        self.assertEqual(done.get("final_run"), exp_mp4)
        self.assertEqual(done.get("export_review_status"), "reviewed")
        self.assertEqual(s.final_run, exp_mp4)

        # Verify the delivered pixel export actually preserves exact timed audio packets from gen0.
        self.assertEqual(exp["views"]["edited"]["audio"]["max_abs_error"], 0.0)
        sig_orig, err_orig = agent._confined_audio_signature(gen0_mp4)
        sig_exp, err_exp = agent._confined_audio_signature(exp_mp4)
        self.assertIsNone(err_orig)
        self.assertIsNone(err_exp)
        self.assertEqual(sig_orig[0], "audio")
        self.assertEqual(sig_exp[0], "audio")
        # Identical codec parameters, sample clock, layout, extradata, start_time, and packet payloads/timestamps
        # (soundtrack.interval trims the final AAC frame duration to exact 0.5s video duration).
        self.assertEqual(sig_orig[1][:-1], sig_exp[1][:-1])
        self.assertEqual(sig_exp[1][-1], Fraction(1, 2))
        self.assertEqual(
            [(pts, dts, sha, disc) for pts, dts, _dur, sha, disc in sig_orig[2]],
            [(pts, dts, sha, disc) for pts, dts, _dur, sha, disc in sig_exp[2]],
        )

    def test_same_session_recovery_create_export_after_rejection_via_agent_main(self):
        from freedirector.harness import program

        gen0_mp4, _, _ = self._setup_reimport_fixture()
        edit_frames = _make_frames(12, mode="edited")
        comp_mp4 = _write_mp4(self.sess_dir / "comp_after_reject.mp4", edit_frames, audio_freqs=None)
        brief_path = self.root / "brief.txt"
        brief_path.write_text("Edit the subject while keeping the original soundtrack.\n")

        def fake_tool(name, args, prog_path, dry, folder, timeout=7200):
            if name == "branch":
                res = {"job": "b1", "status": "ok"}
            elif name == "composite":
                res = {"video": comp_mp4}
            elif name == "export_video":
                res = cinema.export_video(**args)
            elif name == "check_final":
                return {"request": "export_video", "met": True, "checks": {}}
            else:
                raise AssertionError(f"unexpected freedirector tool call: {name}")
            if not dry and prog_path:
                with program.trace(prog_path):
                    for rec in program.recorders():
                        rec.call(name, args, program.now(), program.now(), result=res)
            return res

        exp_holder = {}
        turn_counter = {"n": 0}
        plan_args = {
            "steps": [{"step": "branch and export preserving original audio", "status": "done", "result": "done"}],
        }

        def fake_complete(step_args, messages, tools):
            t = turn_counter["n"]
            turn_counter["n"] += 1
            if t == 0:
                return _chat_reply([
                    _call_item("c0p", "plan", plan_args),
                    _call_item("c0b", "tool_call", {
                        "name": "branch",
                        "args": {"source": "imp1", "prompt": "edit subject", "keep_audio": True, "start": 0},
                        "dry_run": False,
                    }),
                    _call_item("c0f", "finish", {
                        "report": "try reimported render", "final_run": "b1",
                    }),
                ])
            if t == 1:
                # Confirm the previous turn returned the actionable audio preservation error.
                last_tool = [m for m in messages if m["role"] == "tool"][-1]
                payload = json.loads(last_tool["content"])
                self.assertIn("error", payload)
                self.assertIn("audio preservation", payload["error"])
                # Create a finished composite on original take gen0 and export via authorized export_video.
                return _chat_reply([
                    _call_item("c1c", "tool_call", {
                        "name": "composite",
                        "args": {"original": "gen0", "edited": "b1", "take": ["prop"]},
                        "dry_run": False,
                    }),
                    _call_item("c1e", "tool_call", {
                        "name": "export_video",
                        "args": {"edited": "gen0", "layer_video": comp_mp4, "start": 0, "frames": 12},
                        "dry_run": False,
                    }),
                ])
            if t == 2:
                # Review sheet from export_video was delivered via image_message(); explicitly finish with it.
                self.assertTrue(agent.pictured(messages[-1]))
                last_tool = [m for m in messages if m["role"] == "tool"][-1]
                payload = json.loads(last_tool["content"])
                exp_mp4 = payload["finish_args"]["final_run"]
                exp_holder["path"] = exp_mp4
                return _chat_reply([_call_item("c2f", "finish", {
                    "report": "recovered with verified pixel export", "final_run": exp_mp4,
                })])
            raise AssertionError(f"unexpected model turn {t}")

        argv = [
            str(self.sess_dir), str(brief_path), "--take", "gen0", "--finish-edit",
            "--max-turns", "6", "--model", "stub-model", "--base-url", "http://127.0.0.1:1",
        ]
        with (patch.object(agent, "call_tool_cli", side_effect=fake_tool),
              patch.object(agent, "complete", side_effect=fake_complete)):
            agent.main(argv)

        rows = (self.sess_dir / "transcript.jsonl").read_text().splitlines()
        saved = [r["audio_requests"] for r in map(json.loads, rows) if "audio_requests" in r]
        self.assertEqual(saved, [{"b1": "imp1"}])
        outcome = json.loads((self.sess_dir / "outcome.json").read_text())
        self.assertEqual(outcome["ended"], "finish")
        self.assertEqual(outcome["final_run"], exp_holder["path"])
        sig_orig, err_orig = agent._confined_audio_signature(gen0_mp4)
        sig_exp, err_exp = agent._confined_audio_signature(exp_holder["path"])
        self.assertIsNone(err_orig)
        self.assertIsNone(err_exp)
        self.assertEqual(sig_orig[1][:-1], sig_exp[1][:-1])
        self.assertEqual(sig_exp[1][-1], Fraction(1, 2))
        self.assertEqual(
            [(pts, dts, sha, disc) for pts, dts, _dur, sha, disc in sig_orig[2]],
            [(pts, dts, sha, disc) for pts, dts, _dur, sha, disc in sig_exp[2]],
        )

    def test_controls_ordinary_direct_branch_zero_extra_audio_io_intentional_change_optout_and_file_session(self):
        orig_frames = _make_frames(12, mode="orig")
        edit_frames = _make_frames(12, mode="edited")
        _make_job(self.jobs_dir, "gen0", orig_frames, kind="generate", audio_freqs=(440.0, 660.0))
        # 1. Ordinary generated direct branch (NO import ancestor) with keep_audio=True:
        # must do ZERO audio inspection I/O and confirm normally after visual review.
        _make_job(self.jobs_dir, "b_direct", edit_frames, kind="branch", source="gen0",
                  audio_freqs=(990.0, 1320.0), extra_job={"keep_audio": True})
        s_direct = _take_session(str(self.sess_dir), "gen0", jobs=["b_direct"])
        with patch.object(agent, "_confined_audio_signature", wraps=agent._confined_audio_signature) as spy_sig:
            with s_direct.tool_turn():
                hold = json.loads(s_direct.tool_result("finish", json.dumps({"report": "direct", "final_run": "b_direct"})))
            self.assertTrue(hold.get("pending_review"))
            self.assertTrue(agent.pictured(s_direct.image_message()))
            with s_direct.tool_turn():
                ok = json.loads(s_direct.tool_result("finish", json.dumps({"report": "direct ok", "final_run": "b_direct"})))
            self.assertTrue(ok.get("ok"))
            self.assertEqual(ok.get("export_review_status"), "reviewed")
            self.assertEqual(spy_sig.call_count, 0)

        # 2. Intentional audio change downstream of import (keep_audio=False):
        # not blocked and zero audio inspection I/O.
        layer_silent = _write_mp4(self.sess_dir / "working_intent.mp4", edit_frames, audio_freqs=None)
        _make_job(self.jobs_dir, "imp_i", edit_frames, kind="import", audio_freqs=None,
                  extra_job={"path": layer_silent, "noise_from": "gen0", "audio_from": "gen0", "start_s": 0})
        _make_job(self.jobs_dir, "b_new_audio", edit_frames, kind="branch", source="imp_i",
                  audio_freqs=(990.0, 1320.0), extra_job={"keep_audio": False})
        s_intent = _take_session(str(self.sess_dir), "gen0", jobs=["b_new_audio"])
        with patch.object(agent, "_confined_audio_signature", wraps=agent._confined_audio_signature) as spy_sig:
            with s_intent.tool_turn():
                hold = json.loads(s_intent.tool_result("finish", json.dumps({"report": "new audio", "final_run": "b_new_audio"})))
            self.assertTrue(hold.get("pending_review"))
            self.assertTrue(agent.pictured(s_intent.image_message()))
            with s_intent.tool_turn():
                ok = json.loads(s_intent.tool_result("finish", json.dumps({"report": "new audio ok", "final_run": "b_new_audio"})))
            self.assertTrue(ok.get("ok"))
            self.assertEqual(spy_sig.call_count, 0)

        # 3. Historical opt-out (review_before_finish=False and keep_images=0): unchanged.
        _make_job(self.jobs_dir, "b_opt", edit_frames, kind="branch", source="imp_i",
                  audio_freqs=(990.0, 1320.0), extra_job={"keep_audio": True})
        s_opt1 = _take_session(str(self.sess_dir), "gen0", finish_edit=False,
                               review_before_finish=False, jobs=["b_opt"])
        r_opt1 = s_opt1.run_tool("finish", {"report": "opt out", "final_run": "b_opt"})
        self.assertTrue(r_opt1.get("ok"))
        self.assertEqual(s_opt1.final_run, "b_opt")

        s_opt2 = _take_session(str(self.sess_dir), "gen0", finish_edit=True,
                               review_before_finish=False, keep_images=0, jobs=["b_opt"])
        r_opt2 = s_opt2.run_tool("finish", {"report": "keep_images 0", "final_run": "b_opt"})
        self.assertTrue(r_opt2.get("ok"))
        self.assertEqual(s_opt2.final_run, "b_opt")

        # 4. File session (--video, Video planner) is unaffected (_generated_take_review is False).
        src_video = _write_mp4(self.root / "input_clip.mp4", orig_frames, audio_freqs=(440.0, 660.0))
        s_file = _take_session(str(self.sess_dir), None, finish_edit=True,
                               review_before_finish=True, video_arg=src_video, jobs=["b_opt"])
        self.assertFalse(s_file._generated_take_review())


if __name__ == "__main__":
    unittest.main()
