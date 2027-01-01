# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Focused integration tests for generated Take delivery, raw-layer recovery,
pre-finish visual review, wrong-path recovery hints, and consolidated I/O bounds.
"""
import contextlib
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np

from freedirector import agent
from freedirector.harness import ToolError, client, program, registry
from freedirector.video_agent import Take, Video
from freedirector.video_agent.session import takes


W, H, N = 96, 64, 12
RATE = 48000


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_mp4(path, color, *, frames=N, with_audio=False, tail_revert_color=None):
    """Encode a compact lossless 24 fps MP4 with optional 48 kHz mono AAC audio."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", options={"movie_timescale": str(math.lcm(RATE if with_audio else 24, 48))}) as out:
        v = out.add_stream("libx264", rate=24)
        v.time_base = v.codec_context.time_base = Fraction(1, 48)
        v.width, v.height, v.pix_fmt = W, H, "yuv420p"
        v.options = {"preset": "ultrafast", "crf": "0"}
        if with_audio:
            a = out.add_stream("aac", rate=RATE)
            a.layout = "mono"
        for i in range(frames):
            c = tail_revert_color if (tail_revert_color is not None and i == frames - 1) else color
            img = np.full((H, W, 3), c, dtype=np.uint8)
            img[0:4, 0:4] = (i * 19) % 255
            vf = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
            vf.pts = 2 * i
            vf.time_base = Fraction(1, 48)
            for pkt in v.encode(vf):
                out.mux(pkt)
        for pkt in v.encode():
            out.mux(pkt)
        if with_audio:
            total_samples = round(Fraction(frames * RATE, 24))
            t = np.arange(total_samples) / RATE
            wave = (np.sin(2 * math.pi * 440.0 * t) * 0.25).astype("float32")[None, :]
            for i in range(0, total_samples, 1024):
                af = av.AudioFrame.from_ndarray(wave[:, i:i + 1024], format="fltp", layout="mono")
                af.pts = i
                af.time_base = Fraction(1, RATE)
                af.sample_rate = RATE
                for pkt in a.encode(af):
                    out.mux(pkt)
            for pkt in a.encode():
                out.mux(pkt)
    return str(path)


class GeneratedTakeDeliveryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runs = self.root / "runs"
        self.jobs_dir = self.runs / "jobs"
        self.out = self.runs / "harness"
        self.layers_dir = self.out / "layers"
        self.layers_dir.mkdir(parents=True)
        self.jobs_dir.mkdir(parents=True)

        self.gen_id = "gen01"
        self.branch_id = "br01"
        self.other_id = "other02"
        self.imp_id = "imp01"
        self.src_clip = _write_mp4(self.root / "external.mp4", (40, 80, 120), with_audio=True)

        self.gen_vid = self._make_job(
            self.gen_id, dict(id=self.gen_id, kind="generate", frames=N), (50, 95, 145), with_audio=True,
        )
        self.branch_vid = self._make_job(
            self.branch_id, dict(id=self.branch_id, kind="branch", source=self.gen_id, start=2),
            (215, 70, 55), with_audio=True, tail_revert_color=(50, 95, 145),
        )
        self.other_vid = self._make_job(
            self.other_id, dict(id=self.other_id, kind="generate", frames=N), (130, 70, 50), with_audio=True,
        )
        self._make_job(
            self.imp_id,
            dict(id=self.imp_id, kind="import", path=self.src_clip, start_s=0.0, span_s=N / 24),
            (40, 80, 120), with_audio=True, recon=True,
        )

        self.enterContext(patch.object(agent, "RH", str(self.root)))
        self.enterContext(patch.object(client, "OUT", str(self.out)))
        self.enterContext(patch.object(client, "JOBS", str(self.jobs_dir)))

    def _make_job(self, job_id, job_spec, color, *, with_audio=True, recon=False, tail_revert_color=None):
        jdir = self.jobs_dir / job_id
        jdir.mkdir(parents=True, exist_ok=True)
        video = _write_mp4(jdir / "video.mp4", color, with_audio=with_audio, tail_revert_color=tail_revert_color)
        if recon:
            shutil.copyfile(video, jdir / "recon.mp4")
        rec = dict(job=job_spec, canvas=[W, H, N])
        if job_spec.get("kind") == "import":
            rec["tail_frames"] = 0
        (jdir / "record.json").write_text(json.dumps(rec))
        return video

    def _make_layer(self, name, color, *, tail_revert_color=None):
        return _write_mp4(self.layers_dir / name, color, with_audio=False, tail_revert_color=tail_revert_color)

    def _session(self, name, *, take=None, video=None, finish_edit=True, review_before_finish=True,
                 keep_images=None, dry_run_only=False, plan_only=False, with_box=True):
        sess_dir = self.root / "sessions" / name
        sess_dir.mkdir(parents=True, exist_ok=True)
        args = SimpleNamespace(
            session=str(sess_dir),
            take=take or "",
            video=video,
            reference=[],
            reference_video=[],
            finish_edit=finish_edit,
            prompt_file="",
            look_prompt_file="",
            docs=list(agent.DOCS),
            dry_run_only=dry_run_only,
            plan_only=plan_only,
            code=False,
            tools="",
            max_renders=0,
            keep_images=keep_images,
        )
        s = agent.Session(args)
        tools = agent.offered(agent.harness_tools() + agent.own_tools(args.docs), args.finish_edit)
        if with_box:
            if video:
                s.video = Video(s, agent.fn, tools)
                tools = s.video.tools
            elif take:
                s.video = Take(s, agent.fn, tools)
                tools = s.video.tools
        if keep_images == 0:
            tools = [t for t in tools if t["function"]["name"] != "view_image"]
        s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        s.allowed = set(s.offered)
        if s.video:
            s.allowed.update(s.video.names)
        s.review_before_finish = review_before_finish
        return s

    def _dispatch(self, handlers=None):
        handlers = handlers or {}

        def fake_tool(name, args, prog_path, dry, folder):
            if name in handlers:
                res = handlers[name](args, dry)
            elif name in ("export_video", "frames"):
                old_cwd = os.getcwd()
                try:
                    os.chdir(folder)
                    res = registry._run(name, dict(args), dry_run=dry)
                except ToolError as err:
                    res = registry.error_payload(err)
                finally:
                    os.chdir(old_cwd)
            else:
                raise AssertionError(f"unexpected tool dispatch: {name}")
            if not dry and prog_path:
                with program.trace(prog_path):
                    for rec in program.recorders():
                        if isinstance(res, dict) and "error" in res:
                            rec.call(name, args, program.now(), program.now(), error=res["error"])
                        else:
                            rec.call(name, args, program.now(), program.now(), result=res)
            return res

        return patch.object(agent, "call_tool_cli", side_effect=fake_tool)

    def _call(self, s, name, args):
        return json.loads(s.tool_result(name, json.dumps(args)))

    def _produce_composite(self, s, original, edited, comp_path):
        with self._dispatch({
            "composite": lambda args, dry: dict(video=comp_path, frames=N),
        }):
            res = self._call(s, "tool_call", dict(
                name="composite",
                args=dict(original=original, edited=edited, take=["prop"]),
                dry_run=False,
            ))
        self.assertNotIn("error", res)
        return res

    def _wrong_export(self, owner, start, end, subdir="wrong_digest_dir"):
        return str(self.out / "exports" / owner / f"{start}-{end}" / subdir / "edited.mp4")

    def _handles_snapshot(self, s):
        hdir = Path(s.dir) / "handles"
        return sorted(p.name for p in hdir.iterdir()) if hdir.is_dir() else []

    def test_raw_composite_layer_rejected_then_corrected_export_reviewed_and_finished(self):
        s = self._session("comp_recover", take=self.gen_id, finish_edit=True, review_before_finish=True)
        self.assertTrue(s._generated_take_review())
        s.jobs.append(self.branch_id)
        comp_path = self._make_layer("composite_gen01_raw.mp4", (215, 70, 55), tail_revert_color=(50, 95, 145))
        comp_res = self._produce_composite(s, self.gen_id, self.branch_id, comp_path)
        self.assertIn(comp_path, s.made)
        handles_before = self._handles_snapshot(s)

        # 1. Attempting to finish with the silent raw composite MP4 returns a recoverable error (0 digest reads).
        with patch.object(agent, "_open_regular_sha256", side_effect=AssertionError("raw layer reject must not hash")), \
             patch.object(agent, "_file_sha256", side_effect=AssertionError("raw layer reject must not hash")):
            err = self._call(s, "finish", dict(report="Premature raw composite.", final_run=comp_path))
        self.assertIn("error", err)
        self.assertNotIn("ok", err)
        self.assertNotIn("pending_review", err)
        self.assertNotIn("export_recovery", err)
        self.assertNotIn("export_call", err)
        self.assertNotIn("reuse", err)
        self.assertIn("export_video", err["error"])
        self.assertIn(f"edited={self.gen_id!r}", err["error"])
        self.assertIn("inspect", err["error"].lower())
        self.assertIn("verified edited MP4", err["error"])
        self.assertIsNone(s.done)
        self.assertIsNone(s.final_run)
        self.assertEqual(s.images, [])
        self.assertEqual(self._handles_snapshot(s), handles_before)

        # 2. Even on a forced final turn, a silent intermediate is NEVER promoted.
        with s.tool_turn(last_turn=True):
            err_last = self._call(s, "finish", dict(report="Last turn raw.", final_run=comp_path))
        self.assertIn("error", err_last)
        self.assertIsNone(s.done)
        self.assertIsNone(s.final_run)

        # 3. Corrected export via export_video preserves audio and hashes edited.mp4 only ONCE.
        real_reg = agent._regular_file_sha256
        real_file = agent._file_sha256
        reg_calls, file_calls = [], []

        def spy_reg(p):
            reg_calls.append(os.path.realpath(p))
            return real_reg(p)

        def spy_file(p):
            file_calls.append(os.path.realpath(p))
            return real_file(p)

        with self._dispatch(), \
             patch.object(agent, "_regular_file_sha256", side_effect=spy_reg), \
             patch.object(agent, "_file_sha256", side_effect=spy_file):
            with s.tool_turn():
                exp = self._call(s, "tool_call", dict(
                    name="export_video",
                    args=dict(edited=self.gen_id, layer_video=comp_path, start=0, frames=N),
                ))
                self.assertNotIn("error", exp, exp)
                exp_mp4 = exp["views"]["edited"]["path"]
                self.assertTrue(exp["views"]["edited"]["packets_verified"])
                self.assertIsInstance(exp["views"]["edited"]["audio"], dict)
                self.assertEqual(exp["finish_args"], {"final_run": exp_mp4})
                er = exp["export_review"]
                self.assertEqual(er["sheet_status"], "pending_image_delivery")
                self.assertEqual(er["frame_indices"], takes.review_frames(N))
                self.assertIn(N - 2, er["frame_indices"])
                self.assertIn(N - 1, er["frame_indices"])
                self.assertEqual(er["candidate_sha256"], _sha256(exp_mp4))
                self.assertEqual(er["sheet_sha256"], _sha256(er["sheet"]))
                # Exactly 1 digest read of edited.mp4 + 1 digest read of sheet.jpg; 0 _file_sha256 calls.
                self.assertEqual(reg_calls, [os.path.realpath(exp_mp4), os.path.realpath(er["sheet"])])
                self.assertEqual(file_calls, [])

                # 4. Even after exporting, raw silent comp_path is STILL refused (never promoted/aliased).
                still_raw = self._call(s, "finish", dict(report="Still raw.", final_run=comp_path))
                self.assertIn("error", still_raw)
                self.assertIsNone(s.done)

                # 5. Same-reply duplicate finish on verified exp_mp4 BOTH hold before image_message().
                h1 = self._call(s, "finish", dict(report="Same reply 1.", **exp["finish_args"]))
                h2 = self._call(s, "finish", dict(report="Same reply 2.", **exp["finish_args"]))
                self.assertTrue(h1["pending_review"])
                self.assertTrue(h2["pending_review"])
                self.assertIsNone(s.done)

        # 6. Next turn delivers the bound review sheet image; explicit finish confirms with 1 MP4 hash.
        self.assertEqual(len(s.images), 1)
        img_msg = s.image_message()
        self.assertTrue(agent.pictured(img_msg))
        self.assertEqual(s.images, [])

        reg_calls.clear()
        file_calls.clear()
        with patch.object(agent, "_regular_file_sha256", side_effect=spy_reg), \
             patch.object(agent, "_file_sha256", side_effect=spy_file):
            ok = self._call(s, "finish", dict(report="Verified edited MP4.", **exp["finish_args"]))
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["final_run"], exp_mp4)
        self.assertEqual(ok["export_review_status"], "reviewed")
        self.assertEqual(s.final_run, exp_mp4)
        self.assertEqual(reg_calls, [os.path.realpath(exp_mp4)])
        self.assertEqual(file_calls, [])

        # Also verify registered export_call reuse handle works identically on a fresh session.
        s2 = self._session("comp_reuse", take=self.gen_id, finish_edit=True, review_before_finish=True)
        s2.jobs.append(self.branch_id)
        comp2 = self._make_layer("composite_gen01_reuse.mp4", (90, 200, 120))
        res2 = self._produce_composite(s2, self.gen_id, self.branch_id, comp2)
        self.assertIn("export_call", res2)
        self.assertIn("error", self._call(s2, "finish", dict(report="Raw.", final_run=comp2)))
        with self._dispatch():
            exp2 = self._call(s2, "tool_call", res2["export_call"])
        self.assertNotIn("error", exp2)
        exp2_mp4 = exp2["finish_args"]["final_run"]
        self.assertTrue(agent.pictured(s2.image_message()))
        ok2 = self._call(s2, "finish", dict(report="Exported via handle.", final_run=exp2_mp4))
        self.assertTrue(ok2["ok"])
        self.assertEqual(ok2["final_run"], exp2_mp4)
        self.assertEqual(ok2["export_review_status"], "reviewed")

    def test_raw_layer_without_authorized_source_does_not_invent_source_or_handle(self):
        # 1. Untraced raw layer in s.made (no program.json).
        s1 = self._session("untraced", take=self.gen_id, finish_edit=True, review_before_finish=True)
        untraced = self._make_layer("composite_untraced.mp4", (120, 140, 160))
        s1.made.add(untraced)
        err1 = self._call(s1, "finish", dict(report="Untraced.", final_run=untraced))
        self.assertIn("error", err1)
        self.assertIn("export_video", err1["error"])
        self.assertNotIn(self.gen_id, err1["error"])
        self.assertEqual(self._handles_snapshot(s1), [])
        self.assertIsNone(s1.done)

        # 2. Corrupt program.json fails closed without inventing source or crashing.
        s2 = self._session("corrupt_prog", take=self.gen_id, finish_edit=True, review_before_finish=True)
        comp2 = self._make_layer("composite_gen01_corrupt.mp4", (120, 140, 160))
        self._produce_composite(s2, self.gen_id, self.branch_id, comp2)
        handles2 = self._handles_snapshot(s2)
        Path(s2.program).write_text("{corrupt")
        with contextlib.redirect_stderr(io.StringIO()):
            err2 = self._call(s2, "finish", dict(report="Corrupt.", final_run=comp2))
        self.assertIn("error", err2)
        self.assertIn("export_video", err2["error"])
        self.assertNotIn(f"edited={self.gen_id!r}", err2["error"])
        self.assertEqual(self._handles_snapshot(s2), handles2)

        # 3. Unauthorized foreign owner (other02) is neither echoed nor replaced with gen01.
        s3 = self._session("foreign_owner", take=self.gen_id, finish_edit=True, review_before_finish=True)
        comp3 = self._make_layer("composite_other02_raw.mp4", (120, 140, 160))
        self._produce_composite(s3, self.other_id, self.branch_id, comp3)
        err3 = self._call(s3, "finish", dict(report="Foreign.", final_run=comp3))
        self.assertIn("error", err3)
        self.assertNotIn(f"edited={self.other_id!r}", err3["error"])
        self.assertNotIn(f"edited={self.gen_id!r}", err3["error"])
        self.assertIsNone(s3.done)

        # 4. Symlink-replaced raw composite MP4 does not trust owner.
        s4 = self._session("sym_raw", take=self.gen_id, finish_edit=True, review_before_finish=True)
        comp4 = self._make_layer("composite_gen01_sym.mp4", (120, 140, 160))
        self._produce_composite(s4, self.gen_id, self.branch_id, comp4)
        backup = str(self.root / "sym_backup.mp4")
        shutil.move(comp4, backup)
        os.symlink(backup, comp4)
        err4 = self._call(s4, "finish", dict(report="Symlink raw.", final_run=comp4))
        self.assertIn("error", err4)
        self.assertNotIn(f"edited={self.gen_id!r}", err4["error"])
        self.assertIsNone(s4.done)

        # 5. Raw layer_remove MP4 is also caught and guided to export_video.
        s5 = self._session("raw_remove", take=self.gen_id, finish_edit=True, review_before_finish=True)
        rem_path = self._make_layer("remove_gen01_raw.mp4", (150, 90, 60))
        with self._dispatch({
            "layer_remove": lambda args, dry: dict(
                draft=rem_path, masks=str(self.layers_dir / "m.npz"), plate=None,
                unknown_share=0.0, behind_seen=1.0, camera="static",
            ),
        }):
            self._call(s5, "tool_call", dict(name="layer_remove", args=dict(source=self.gen_id, query="prop")))
        err5 = self._call(s5, "finish", dict(report="Raw remove.", final_run=rem_path))
        self.assertIn("error", err5)
        self.assertIn(f"edited={self.gen_id!r}", err5["error"])
        self.assertIsNone(s5.done)

    def test_wrong_path_recovery_with_prefinish_review_and_changed_candidates(self):
        s = self._session("wrong_and_changed", take=self.gen_id, finish_edit=True, review_before_finish=True)
        s.jobs.append(self.branch_id)
        comp1 = self._make_layer("composite_gen01_v1.mp4", (190, 80, 170))
        self._produce_composite(s, self.gen_id, self.branch_id, comp1)
        wrong = self._wrong_export(self.gen_id, 0, N, "hallucinated_dir")

        # Before export, wrong path never hints.
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="r", final_run=wrong)))

        # Export v1 and test wrong-path recovery BEFORE image_message() (same reply).
        with self._dispatch():
            with s.tool_turn():
                e1 = self._call(s, "tool_call", dict(
                    name="export_video", args=dict(edited=self.gen_id, layer_video=comp1, start=0, frames=N),
                ))
                p1 = e1["views"]["edited"]["path"]
                with patch("av.open", side_effect=AssertionError("recovery hint must not decode")):
                    fr_bad = self._call(s, "frames", dict(video=wrong, indices=[0, 5]))
                    fin_bad = self._call(s, "finish", dict(report="Wrong path.", final_run=wrong))
                self.assertEqual(fr_bad["export_recovery"]["edited_path"], p1)
                self.assertEqual(fin_bad["export_recovery"]["finish_args"], {"final_run": p1})
                self.assertIsNone(s.done)

                # Following the hint in the same reply STILL holds for pre-finish review.
                h_same = self._call(s, "finish", dict(report="Follow hint early.", **fin_bad["export_recovery"]["finish_args"]))
                self.assertTrue(h_same["pending_review"])
                self.assertIsNone(s.done)

        # Deliver v1's sheet -> v1 is now reviewed.
        self.assertTrue(agent.pictured(s.image_message()))

        # Export a changed candidate v2 on the same (gen01, 0, N):
        # 1) v2 cannot borrow v1's review (must hold fresh);
        # 2) wrong-path recovery now refuses hint (ambiguous: two exports on same owner+interval).
        comp2 = self._make_layer("composite_gen01_v2.mp4", (40, 195, 195))
        self._produce_composite(s, self.gen_id, self.branch_id, comp2)
        with self._dispatch():
            e2 = self._call(s, "tool_call", dict(
                name="export_video", args=dict(edited=self.gen_id, layer_video=comp2, start=0, frames=N),
            ))
            p2 = e2["views"]["edited"]["path"]
            self.assertNotEqual(p1, p2)
            self.assertNotIn("export_recovery", self._call(s, "frames", dict(video=wrong, indices=[0])))
            self.assertNotIn("export_recovery", self._call(s, "finish", dict(report="Ambig.", final_run=wrong)))
            h_v2 = self._call(s, "finish", dict(report="Borrow v1?", final_run=p2))
            self.assertTrue(h_v2["pending_review"])
            self.assertIsNone(s.done)

        # Deliver v2's sheet, then tamper v2 on disk -> finish MUST reject!
        self.assertTrue(agent.pictured(s.image_message()))
        _write_mp4(p2, (240, 240, 10), with_audio=True)
        err_tamper = self._call(s, "finish", dict(report="Tampered v2.", final_run=p2))
        self.assertIn("error", err_tamper)
        self.assertIn("modified", err_tamper["error"])
        self.assertIsNone(s.done)

        # Re-selecting intact earlier reviewed v1 succeeds immediately (zero re-export).
        ok_v1 = self._call(s, "finish", dict(report="Reselect intact v1.", final_run=p1))
        self.assertTrue(ok_v1["ok"])
        self.assertEqual(ok_v1["final_run"], p1)
        self.assertEqual(ok_v1["export_review_status"], "reviewed")

        # Parent digest dir replaced by symlink pointing to identical bytes -> rejected on finish AND no hint!
        s_sym = self._session("parent_sym", take=self.gen_id, finish_edit=True, review_before_finish=True)
        c_sym = self._make_layer("composite_gen01_psym.mp4", (80, 120, 210))
        self._produce_composite(s_sym, self.gen_id, self.branch_id, c_sym)
        with self._dispatch():
            p_sym = Path(self._call(s_sym, "tool_call", dict(
                name="export_video", args=dict(edited=self.gen_id, layer_video=c_sym, start=0, frames=N),
            ))["views"]["edited"]["path"])
        self.assertTrue(agent.pictured(s_sym.image_message()))
        backup_dir = self.root / "psym_dir_backup"
        shutil.move(str(p_sym.parent), str(backup_dir))
        os.symlink(backup_dir, p_sym.parent)
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_sym, "finish", dict(report="Wrong.", final_run=wrong)))
            err_psym = self._call(s_sym, "finish", dict(report="Parent symlink.", final_run=str(p_sym)))
        self.assertIn("error", err_psym)
        self.assertIn("symlink", err_psym["error"])
        self.assertIsNone(s_sym.done)

        # Unverified overwrite (packets_verified=False) invalidates both review eligibility and recovery hint.
        s_unv = self._session("unver_overwrite", take=self.gen_id, finish_edit=True, review_before_finish=True)
        c_unv = self._make_layer("composite_gen01_unv.mp4", (150, 180, 60))
        self._produce_composite(s_unv, self.gen_id, self.branch_id, c_unv)
        with self._dispatch():
            p_unv = self._call(s_unv, "tool_call", dict(
                name="export_video", args=dict(edited=self.gen_id, layer_video=c_unv, start=0, frames=N),
            ))["views"]["edited"]["path"]
        self.assertTrue(agent.pictured(s_unv.image_message()))
        with self._dispatch({
            "export_video": lambda args, dry: dict(
                edited=self.gen_id, start=0, frames=N, layer_video=c_unv,
                views=dict(edited=dict(path=p_unv, packets_verified=False)),
            ),
        }):
            self._call(s_unv, "tool_call", dict(
                name="export_video", args=dict(edited=self.gen_id, layer_video=c_unv, start=0, frames=N),
            ))
        with self._dispatch():
            self.assertNotIn("export_recovery", self._call(s_unv, "frames", dict(video=wrong, indices=[0])))
            err_unv = self._call(s_unv, "finish", dict(report="After unverified.", final_run=p_unv))
        self.assertIn("error", err_unv)
        self.assertIsNone(s_unv.done)

    def test_direct_render_missing_media_and_consolidated_io_bounds(self):
        s = self._session("direct_io", take=self.gen_id, finish_edit=True, review_before_finish=True)
        real_open_sha = agent._open_regular_sha256
        hashed_paths = []

        def spy_open(path, *, expected_real=None, need_sha=True):
            if need_sha:
                hashed_paths.append(os.path.realpath(path))
            return real_open_sha(path, expected_real=expected_real, need_sha=need_sha)

        with patch.object(agent, "_open_regular_sha256", side_effect=spy_open):
            self._call(s, "plan", dict(steps=[dict(step="branch red box", status="done", result="done")]))
            with self._dispatch({"branch": lambda args, dry: dict(job=self.branch_id, status="done")}):
                br1 = self._call(s, "tool_call", dict(
                    name="branch", args=dict(source=self.gen_id, prompt="red box"), dry_run=False,
                ))
                self.assertNotIn("error", br1, br1)
                # Repeated cached render does NOT re-hash an already-pinned job digest.
                br2 = self._call(s, "tool_call", dict(
                    name="branch", args=dict(source=self.gen_id, prompt="red box"), dry_run=False,
                ))
                self.assertNotIn("error", br2, br2)
            self.assertEqual(hashed_paths, [os.path.realpath(self.branch_vid)])

            # First direct-render hold: 1 hash of br01, 0 hashes of source gen01, 1 hash of sheet (not 2!).
            hashed_paths.clear()
            with s.tool_turn():
                h1 = self._call(s, "finish", dict(report="Try 1.", final_run=self.branch_id))
                self.assertTrue(h1["pending_review"])
                er = h1["export_review"]
                self.assertEqual(er["review_kind"], "direct_render")
                self.assertIn(N - 2, er["frame_indices"])
                self.assertIn(N - 1, er["frame_indices"])
                self.assertEqual(hashed_paths, [os.path.realpath(self.branch_vid), os.path.realpath(er["sheet"])])
                self.assertNotIn(os.path.realpath(self.gen_vid), hashed_paths)

                # Same-reply duplicate finish also holds cleanly.
                h2 = self._call(s, "finish", dict(report="Try 2.", final_run=self.branch_id))
                self.assertTrue(h2["pending_review"])
                self.assertIsNone(s.done)

            # Next turn delivers sheet -> confirm finish hashes ONLY br01 (0 hashes of gen01 or sheet).
            self.assertTrue(agent.pictured(s.image_message()))
            hashed_paths.clear()
            ok = self._call(s, "finish", dict(report="Confirmed direct.", final_run=self.branch_id))
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["final_run"], self.branch_id)
            self.assertEqual(ok["export_review_status"], "reviewed")
            self.assertNotIn("export", ok)
            self.assertEqual(hashed_paths, [os.path.realpath(self.branch_vid)])

        # Missing direct job media is rejected on normal turn AND forced final turn (no borrowing).
        s_miss = self._session("direct_miss", take=self.gen_id, finish_edit=True, review_before_finish=True)
        miss_vid = self._make_job(
            "br_miss", dict(id="br_miss", kind="branch", source=self.gen_id, start=2), (200, 50, 50),
        )
        s_miss.jobs.append("br_miss")
        os.unlink(miss_vid)
        err_m1 = self._call(s_miss, "finish", dict(report="Missing.", final_run="br_miss"))
        self.assertIn("error", err_m1)
        self.assertIn("missing", err_m1["error"])
        with s_miss.tool_turn(last_turn=True):
            err_m2 = self._call(s_miss, "finish", dict(report="Missing last.", final_run="br_miss"))
        self.assertIn("error", err_m2)
        self.assertIsNone(s_miss.done)

    def test_cli_main_end_to_end_raw_composite_to_corrected_export_and_wrong_path_recovery(self):
        brief = self.root / "brief.txt"
        brief.write_text("Composite the edited prop cleanly with original audio.")
        sess_dir = self.root / "cli_gen_delivery"
        comp_path = self._make_layer("composite_gen01_cli.mp4", (215, 70, 55), tail_revert_color=(50, 95, 145))
        wrong_path = self._wrong_export(self.gen_id, 0, N, "wrong_cli_dir")
        done_plan = {"steps": [{"step": "composite and export with original audio", "status": "done", "result": "done"}]}
        state = {"exp_mp4": None}
        seen_msgs = []

        def mk_reply(calls):
            return {"choices": [{"message": {
                "role": "assistant",
                "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                    for cid, name, args in calls
                ],
            }}]}

        def fake_tool(name, args, prog_path, dry, folder):
            if name == "composite":
                res = dict(video=comp_path, frames=N)
            elif name == "export_video":
                old_cwd = os.getcwd()
                try:
                    os.chdir(folder)
                    res = registry._run(name, dict(args), dry_run=dry)
                finally:
                    os.chdir(old_cwd)
                state["exp_mp4"] = res["views"]["edited"]["path"]
            else:
                raise AssertionError(f"unexpected tool: {name}")
            if not dry and prog_path:
                with program.trace(prog_path):
                    for rec in program.recorders():
                        rec.call(name, args, program.now(), program.now(), result=res)
            return res

        turn = {"i": 0}

        def provider(args, messages, tools):
            seen_msgs.append(list(messages))
            i = turn["i"]
            turn["i"] += 1
            if i == 0:
                return mk_reply([
                    ("c0", "plan", done_plan),
                    ("c1", "tool_call", dict(name="composite", args=dict(original=self.gen_id, edited=self.branch_id, take=["prop"]), dry_run=False)),
                    ("c2", "finish", dict(report="premature raw", final_run=comp_path)),
                ])
            if i == 1:
                return mk_reply([
                    ("c3", "tool_call", dict(name="export_video", args=dict(edited=self.gen_id, layer_video=comp_path, start=0, frames=N), dry_run=False)),
                    ("c4", "finish", dict(report="wrong path", final_run=wrong_path)),
                ])
            if i == 2:
                # Explicitly pass the recovered verified edited MP4 on the later turn (after image_message).
                return mk_reply([
                    ("c5", "finish", dict(report="verified edited delivery", final_run=state["exp_mp4"])),
                ])
            raise AssertionError(f"unexpected turn {i}")

        with patch.object(agent, "complete", side_effect=provider), \
             patch.object(agent, "call_tool_cli", side_effect=fake_tool), \
             patch.object(agent.Session, "final_check", return_value={"checked": True}):
            agent.main([
                str(sess_dir), str(brief), "--take", self.gen_id, "--finish-edit",
                "--max-turns", "5", "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        recs = [json.loads(line) for line in (sess_dir / "transcript.jsonl").read_text().splitlines() if line.strip()]
        tools = [json.loads(r["content"]) for r in recs if r.get("role") == "tool"]
        # Turn 0: raw composite rejected with recoverable export_video guidance.
        self.assertIn("error", tools[2])
        self.assertIn("export_video", tools[2]["error"])
        self.assertIn(f"edited={self.gen_id!r}", tools[2]["error"])
        # Turn 1: export_video succeeded with audio + review; wrong-path finish offered read-only hint.
        self.assertTrue(tools[3]["views"]["edited"]["packets_verified"])
        self.assertIsInstance(tools[3]["views"]["edited"]["audio"], dict)
        self.assertIn("export_review", tools[3])
        self.assertEqual(tools[4]["export_recovery"]["edited_path"], state["exp_mp4"])
        # Turn 2: model saw attached review sheet image and explicitly finished the verified edited MP4.
        self.assertTrue(agent.pictured(seen_msgs[2][-1]))
        self.assertTrue(tools[5]["ok"])
        self.assertEqual(tools[5]["final_run"], state["exp_mp4"])
        self.assertEqual(tools[5]["export_review_status"], "reviewed")
        outcome = json.loads((sess_dir / "outcome.json").read_text())
        self.assertEqual(outcome["ended"], "finish")
        self.assertEqual(outcome["final_run"], state["exp_mp4"])

    def test_unaffected_legacy_non_opted_in_planning_and_file_editing_paths(self):
        # 1. Non-opted-in generated Take (review_before_finish=False): raw composite stays legacy-compatible.
        s_optout = self._session("gen_optout", take=self.gen_id, finish_edit=True, review_before_finish=False)
        comp_opt = self._make_layer("composite_gen01_optout.mp4", (110, 160, 210))
        self._produce_composite(s_optout, self.gen_id, self.branch_id, comp_opt)
        fin_opt = self._call(s_optout, "finish", dict(report="Legacy opt-out.", final_run=comp_opt))
        self.assertTrue(fin_opt["ok"])
        self.assertEqual(fin_opt["final_run"], comp_opt)
        self.assertIsNone(s_optout._review)

        # 2. keep_images=0 disables review on generated Take.
        s_noimg = self._session("gen_noimg", take=self.gen_id, finish_edit=True, review_before_finish=True, keep_images=0)
        self.assertFalse(s_noimg._review_enabled())
        comp_ni = self._make_layer("composite_gen01_noimg.mp4", (110, 160, 210))
        self._produce_composite(s_noimg, self.gen_id, self.branch_id, comp_ni)
        fin_ni = self._call(s_noimg, "finish", dict(report="No images.", final_run=comp_ni))
        self.assertTrue(fin_ni["ok"])
        self.assertIsNone(s_noimg._review)

        # 3. Planning-only, dry-run-only, render-only, imported Take, and legacy Take (no Take box): disabled.
        for label, kw in (
            ("plan", dict(take=self.gen_id, finish_edit=True, plan_only=True)),
            ("dry", dict(take=self.gen_id, finish_edit=True, dry_run_only=True)),
            ("render_only", dict(take=self.gen_id, finish_edit=False)),
            ("imported", dict(take=self.imp_id, finish_edit=True)),
            ("legacy_nobox", dict(take=self.gen_id, finish_edit=True, with_box=False)),
        ):
            s_off = self._session(f"off_{label}", review_before_finish=True, **kw)
            self.assertFalse(s_off._review_enabled(), msg=label)
            self.assertFalse(s_off._native_take_finish_edit(), msg=label)

        # 4. File editing (--video --finish-edit with review_before_finish=True) preserves auto-delivery + review,
        #    and never emits native Take export_recovery hints.
        s_vid = self._session("file_vid_review", video=self.src_clip, finish_edit=True, review_before_finish=True)
        self.assertTrue(s_vid._review_enabled())
        self.assertFalse(s_vid._generated_take_review())
        self.assertFalse(s_vid._native_take_finish_edit())
        (Path(s_vid.dir) / "spans").mkdir(exist_ok=True)
        (Path(s_vid.dir) / "spans" / f"{self.imp_id}.json").write_text(json.dumps(dict(first=0, end=N)))
        comp_vid = self._make_layer("composite_imp01_vid.mp4", (180, 120, 60))
        with self._dispatch({"composite": lambda args, dry: dict(video=comp_vid, frames=N)}):
            res_vid = self._call(s_vid, "tool_call", dict(
                name="composite", args=dict(original=self.imp_id, edited=self.branch_id, take=["prop"]), dry_run=False,
            ))
        self.assertIn("export_call", res_vid)
        with self._dispatch():
            # File editing mode auto-delivers bound layer at finish and holds for review on the exported MP4.
            hold_vid = self._call(s_vid, "finish", dict(report="Auto deliver.", final_run=comp_vid))
            self.assertTrue(hold_vid["pending_review"])
            delivered_vid = hold_vid["final_run"]
            self.assertNotEqual(os.path.realpath(delivered_vid), os.path.realpath(comp_vid))
            self.assertTrue(agent.pictured(s_vid.image_message()))
            wrong_imp = self._wrong_export(self.imp_id, 0, N, "wrong_imp_dir")
            self.assertNotIn("export_recovery", self._call(s_vid, "frames", dict(video=wrong_imp, indices=[0])))
            ok_vid = self._call(s_vid, "finish", dict(report="Confirmed file video.", final_run=delivered_vid))
        self.assertTrue(ok_vid["ok"])
        self.assertEqual(ok_vid["final_run"], delivered_vid)
        self.assertEqual(ok_vid["export_review_status"], "reviewed")


if __name__ == "__main__":
    unittest.main()
