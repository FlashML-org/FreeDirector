# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Focused positive and denial delivery tests across compact finish-edit sessions."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from freedirector import agent
from freedirector.harness import TOOLS, ToolError, client, program
from freedirector.harness.jobs import unregistered_role
from freedirector.video_agent import Video
from freedirector.video_agent.workflow import review, subject
from tests.media.test_film_audio import silent_video


class DeliveryClarityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runs = self.root / "runs"
        self.out = self.runs / "harness"
        self.layers_dir = self.out / "layers"
        self.layers_dir.mkdir(parents=True)
        self.clip = self.root / "clip.mp4"
        silent_video(self.clip, 24, 12)
        self.src, self.other = "src01", "other02"
        for job_id in (self.src, self.other):
            jdir = self.runs / "jobs" / job_id
            jdir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.clip, jdir / "video.mp4")
            shutil.copyfile(self.clip, jdir / "recon.mp4")
            (jdir / "record.json").write_text(json.dumps(dict(
                job=dict(id=job_id, kind="import", path=str(self.clip), start_s=0.0),
                canvas=[64, 32, 12], tail_frames=0,
            )))
        self.mask = self.layers_dir / "hole_src01.npz"
        np.savez_compressed(self.mask, mask=np.ones((12, 32, 64), np.uint8))

        self.sess_dir = self.root / "sess"
        self.sess_dir.mkdir(parents=True, exist_ok=True)
        self.args = SimpleNamespace(
            session=str(self.sess_dir), video=str(self.clip), reference=[], finish_edit=True,
            prompt_file=None, look_prompt_file=None, docs=[], dry_run_only=False, max_renders=0, keep_images=0,
        )
        self.enterContext(patch.object(agent, "RH", str(self.root)))
        self.enterContext(patch.object(client, "OUT", str(self.out)))
        self.enterContext(patch.object(client, "JOBS", str(self.runs / "jobs")))
        self.s = agent.Session(self.args)
        self.video = Video(self.s, agent.fn, agent.harness_tools())
        self.s.video = self.video
        self.s.allowed = None
        spans = self.sess_dir / "spans"
        spans.mkdir(parents=True, exist_ok=True)
        for job_id in (self.src, self.other):
            (spans / f"{job_id}.json").write_text(json.dumps(dict(first=2, end=10)))

    def _layer(self, name, *, delay_frame=None):
        path = self.layers_dir / name
        silent_video(path, 24, 12, delay_frame=delay_frame)
        return str(path)

    def _dispatch(self, handlers):
        def fake_tool(name, args, prog_path, dry, folder):
            if name == "export_video":
                try:
                    res = TOOLS["export_video"].fn(**args, dry_run=dry)
                except ToolError as err:
                    res = {"error": str(err)}
            else:
                res = handlers[name](args, dry)
            if not dry and prog_path:
                with program.trace(prog_path):
                    for rec in program.recorders():
                        if isinstance(res, dict) and "error" in res:
                            rec.call(name, args, program.now(), program.now(), error=res["error"])
                        else:
                            rec.call(name, args, program.now(), program.now(), result=res)
            return res

        return patch.object(agent, "call_tool_cli", side_effect=fake_tool)

    def _call(self, name, args):
        return json.loads(self.s.tool_result(name, json.dumps(args)))

    def test_standalone_draft_manual_export_and_wrong_job(self):
        draft = self._layer("remove_src01_obj_aaaa1111.mp4")
        lr = lambda args, dry: dict(
            draft=draft, masks=str(self.mask), plate=None, unknown_share=0.05, behind_seen=0.65,
            camera="moving", unknown_region=dict(latent_file="/u.pt"), unknown_masks=str(self.mask),
        )
        with self._dispatch({"layer_remove": lr}):
            rec = self._call("tool_call", dict(name="layer_remove", args=dict(source=self.src, query="object"), dry_run=False))
            self.assertIn("manual_export_call", rec)
            self.assertNotIn("export_call", rec)
            self.assertNotIn("finish_args", rec)
            self.assertIn("repair_call", rec["next_step"])
            self.assertIn("manual_export_call", rec["next_step"])

            direct = self._call("finish", dict(report="Direct.", final_run=draft))
            self.assertIn("unexported working-grid layer file", direct["error"])
            self.assertIn("manual_export_call", direct["error"])

            wrong = self._call("export_video", dict(edited=self.other, layer_video=draft, start=2, frames=8))
            self.assertIn(f"edited={self.src!r}", wrong["error"])
            self.assertIn("manual_export_call", wrong["error"])

            exp = self._call("tool_call", rec["manual_export_call"])
            view = exp["views"]["edited"]
            self.assertTrue(view["packets_verified"])
            self.assertEqual(exp["finish_args"], {"final_run": view["path"]})
            self.assertEqual(exp["next_step"], review.VERIFIED_EXPORT_NOTE)

            dup = self._call("export_video", dict(edited=self.src, layer_video=view["path"], start=2, frames=8))
            self.assertIn("Already an exported delivery", dup["error"])

            done = self._call("finish", dict(report="Verified draft.", **exp["finish_args"]))
            self.assertTrue(done["ok"])
            self.assertEqual(done["final_run"], view["path"])

    def test_chain_first_vs_take_nodraw_both_orders_compaction_and_made_file(self):
        first_p = self._layer("remove_src01_obj_bbbb2222.mp4")
        take_p = self._layer("composite_src01_cccc3333.mp4")
        ren_first = self._layer("remove_rep01_obj_99990000.mp4")
        ren_take = self._layer("composite_rep01_88880000.mp4")
        legit_ren = self._layer("branch_rep01_legit.mp4")

        def on_rbl(args, dry):
            if args["source"] == "rep01":
                return dict(
                    source="rep01", first=ren_first, take=ren_take, masks=str(self.mask),
                    plate=None, unknown_share=0.05, unresolved=None, behind_seen=0.65,
                    shots=[[0.0, 0.5]], camera="moving", has_unseen_region=True,
                    calls=[dict(tool="layer_remove", arguments=dict(source="rep01", query="object"), draft=ren_first)],
                )
            if args.get("draw") is False:
                return dict(
                    source=self.src, first=first_p, take=first_p, masks=str(self.mask),
                    plate=None, unknown_share=0.05, unresolved=None, behind_seen=0.65,
                    shots=[[0.0, 0.5]], camera="moving", has_unseen_region=True,
                    calls=[dict(tool="layer_remove", arguments=dict(source=self.src, query="object"), draft=first_p)],
                )
            bulky = [dict(tool="repair", arguments=dict(source=self.src, pad="x" * 900), job=f"r{i}") for i in range(4)]
            return dict(
                source=self.src, first=first_p, take=take_p, masks=str(self.mask),
                plate=None, unknown_share=0.05, unresolved=None, behind_seen=0.65,
                shots=[[0.0, 0.5]], camera="moving", has_unseen_region=True,
                drawings=[dict(job="rep01", seed=0, video=take_p)],
                calls=[dict(tool="layer_remove", arguments=dict(source=self.src, query="object"), draft=first_p), *bulky],
            )

        with self._dispatch({"remove_by_layers": on_rbl}):
            drawn = self._call("tool_call", dict(
                name="remove_by_layers", args=dict(source=self.src, query="object", prompt="clean wall"), dry_run=False,
            ))
            self.assertEqual(drawn["finish_args"], {"final_run": take_p})
            self.assertIn("no direct delivery action", drawn["draft_tip"])
            self.assertNotIn("Inspect the draft first. Run composite_call", drawn.get("stack_tip", ""))

            cut = agent.compacted(
                [{"role": "tool", "tool_call_id": "c1", "content": json.dumps(drawn)}], keep_recent=0, old_text=1500,
            )[0]["content"]
            for key in ("finish_args", "export_call", "draft_call", "draft_tip"):
                self.assertIn(key, cut)

            for fn, cargs in (("export_video", dict(edited=self.src, layer_video=first_p, start=2, frames=8)),
                              ("finish", dict(report="First.", final_run=first_p))):
                err = self._call(fn, cargs)["error"]
                self.assertIn("remove_by_layers.first", err)
                self.assertIn("draw=false", err)
                self.assertNotIn(take_p, err)

            # Permissive vs restrictive made_file: genuine render-named layer preserved; traced unregistered first denied.
            self.s.jobs.append("rep01")
            self._call("tool_call", dict(
                name="remove_by_layers", args=dict(source="rep01", query="object", prompt="clean wall"), dry_run=False,
            ))
            self.assertTrue(self.s.made_file(legit_ren))
            self.assertFalse(self.s.made_file(ren_first))
            self.assertIn("remove_by_layers.first", self._call("finish", dict(report="R.", final_run=ren_first))["error"])

            # No-draw replay (first == take) authorizes first_p; a later drawn run keeps it valid (both orders).
            nodraw = self._call("tool_call", drawn["draft_call"])
            self.assertNotIn("draft_tip", nodraw)
            self.assertEqual(nodraw["finish_args"], {"final_run": first_p})
            self._call("tool_call", dict(
                name="remove_by_layers", args=dict(source=self.src, query="object", prompt="clean wall"), dry_run=False,
            ))
            self.assertIsNone(unregistered_role(first_p, self.s.program))
            exp = self._call("tool_call", nodraw["export_call"])
            self.assertTrue(exp["views"]["edited"]["packets_verified"])
            done = self._call("finish", dict(report="0-NFE.", final_run=first_p))
            self.assertTrue(done["ok"])
            self.assertEqual(done["final_run"], exp["views"]["edited"]["path"])

    def test_registered_take_delivery_and_edit_subject_receipt(self):
        first_p = self._layer("remove_src01_obj_es1.mp4")
        take_p = self._layer("composite_src01_es1.mp4")
        tint_p = self._layer("tint_src01_es2.mp4")
        restyle_p = self._layer("composite_src01_es2.mp4")

        handlers = {
            "remove_by_layers": lambda args, dry: dict(
                source=self.src, first=first_p, take=take_p, masks=str(self.mask),
                plate=None, unknown_share=0.05, unresolved=None, behind_seen=0.65,
                shots=[[0.0, 0.5]], camera="moving", has_unseen_region=True,
                drawings=[dict(job="rep01", seed=0, video=take_p)],
                calls=[dict(tool="layer_remove", arguments=dict(source=self.src, query="object"), draft=first_p)],
            ),
            "restyle_by_draft": lambda args, dry: dict(
                source=self.src, draft=tint_p, take=restyle_p, tries=[dict(video=restyle_p)], check=dict(met=True),
                calls=[
                    dict(tool="draft_tint", arguments=dict(source=self.src, query="object"), draft=tint_p),
                    dict(tool="composite", arguments=dict(original=self.src), video=restyle_p,
                         overlap=0.56, overlap_min=0.22, overlap_min_frame=5),
                ],
            ),
            "check_edit": lambda args, dry: dict(met=True),
        }
        mk = lambda tool, checks=None: SimpleNamespace(
            id=None, call=dict(tool=tool, args=dict(source=self.src, query="object")),
            checks=checks or {}, tries=[], warnings=[],
        )
        with self._dispatch(handlers), \
                patch.object(subject, "_open", return_value=dict(
                    source=self.src, root=self.src, before=None, frames=12, prompt="clean", warnings=[],
                )), \
                patch.object(subject, "_evidence", return_value=dict(sheet=str(self.sess_dir / "s.jpg"))):
            with patch.object(subject, "_in_words", side_effect=lambda box, *a, **kw: (
                mk("remove_by_layers"), box.bound("remove_by_layers", dict(source=self.src, query="object", prompt="clean"), False)
            )):
                es1 = self._call("edit_subject", dict(query="object", action="remove", how=dict(route="layers", draw=True)))
                es_unexp = self._call("edit_subject", dict(
                    query="object", action="remove", how=dict(route="layers", draw=True), export=False,
                ))
            self.assertEqual(es1["finish_args"], {"final_run": "take1"})
            self.assertNotIn("stack_tip", es1)
            self.assertIn("already delivered", es1["note"])
            self.assertIn("files.draft", es1["draft_tip"])
            self.assertNotIn("finish_args", es_unexp)
            self.assertNotIn("finish_args belongs to", es_unexp["draft_tip"])

            with patch.object(subject, "_in_words", side_effect=lambda box, *a, **kw: (
                mk("restyle_by_draft", {"look": {"met": True}}),
                box.bound("restyle_by_draft", dict(source=self.src, query="object", rgb=[0.2, 0.3, 0.8],
                                                   prompt="striped object", phrase="striped object"), False),
            )):
                es3 = self._call("edit_subject", dict(query="object", target="striped object", action="restyle", how=dict(route="draft")))
            self.assertIn("outline", es3["stack_tip"])
            self.assertIn("intermediate preview with no delivery action", es3["draft_tip"])

            t1 = self.video.takes.read("take1")
            self.assertIn("take1 needs no export_video", self._call("export_video", dict(edited="take1", start=2, frames=8))["error"])
            self.assertIn("Already an exported delivery", self._call("export_video", dict(
                edited=self.src, layer_video=t1["delivered"], start=2, frames=8,
            ))["error"])
            done = self._call("finish", dict(report="Take1.", final_run="take1"))
            self.assertTrue(done["ok"])
            self.assertEqual(done["final_run"], t1["delivered"])

    def test_denial_classes_dry_run_stale_corrupt_and_no_output(self):
        clean_p = self._layer("remove_src01_clean.mp4")
        tint_p = self._layer("tint_src01_obj.mp4")
        rs_tint = self._layer("tint_src01_rs.mp4")
        rs_take = self._layer("composite_src01_rs.mp4")
        foreign_in = self._layer("foreign_unregistered.mp4")
        outside_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        foreign_out = outside_dir / "external.mp4"
        shutil.copyfile(self.clip, foreign_out)
        planned_out = str(self.layers_dir / "planned_never_created.mp4")

        handlers = {
            "layer_remove": lambda args, dry: dict(dry_run=True, out=planned_out) if dry else dict(
                draft=clean_p, masks=str(self.mask), plate=None, unknown_share=0.0, behind_seen=1.0, camera="static",
            ),
            "draft_tint": lambda args, dry: dict(draft=tint_p, masks=str(self.mask), frames_with_tint=12, source_hues=[]),
            "restyle_by_draft": lambda args, dry: dict(source=self.src, draft=rs_tint, take=rs_take, tries=[dict(video=rs_take)], calls=[]),
        }
        with self._dispatch(handlers):
            rec = self._call("tool_call", dict(name="layer_remove", args=dict(source=self.src, query="object"), dry_run=False))
            exp = self._call("tool_call", rec["export_call"])
            t_res = self._call("tool_call", dict(
                name="draft_tint", args=dict(source=self.src, query="object", rgb=[0.2, 0.3, 0.8]), dry_run=False,
            ))
            self.assertIn("no delivery action", t_res["stack_tip"])
            self._call("tool_call", dict(
                name="restyle_by_draft",
                args=dict(source=self.src, query="object", rgb=[0.2, 0.3, 0.8], prompt="blue object", phrase="blue object"),
                dry_run=False,
            ))

            # Dry-run delivery clarity.
            dry_del = self._call("tool_call", dict(recipe="delivery", args=dict(edited=self.src, layer_video=clean_p)))
            self.assertTrue(dry_del["dry_run"])
            self.assertIn("Nothing was exported or delivered", dry_del["preview_note"])
            self.assertNotIn("finish_args", dry_del)
            dry_dir = self._call("export_video", dict(edited=self.src, layer_video=clean_p, start=2, frames=8, dry_run=True))
            self.assertTrue(dry_dir["dry_run"])
            self.assertNotIn("finish_args", dry_dir)
            mask_key = self.video.handles.save("make_mask", "mask", dict(source=self.src, mask=dict(file=str(self.mask))))

            # Table-driven denial checks across raw source, views, intermediates, handles, wrong job, foreign paths.
            denials = [
                ("finish", dict(report="r", final_run="@source"), "untouched original source"),
                ("finish", dict(report="r", final_run=str(self.video.path)), "untouched original source"),
                ("finish", dict(report="r", final_run=str(self.clip)), "untouched original source"),
                ("finish", dict(report="r", final_run=exp["views"]["original"]["path"]), "comparison view"),
                ("finish", dict(report="r", final_run=exp["views"]["recon"]["path"]), "comparison view"),
                ("finish", dict(report="r", final_run=tint_p), "raw tint"),
                ("export_video", dict(edited=self.src, layer_video=tint_p, start=2, frames=8), "raw tint"),
                ("finish", dict(report="r", final_run=rs_tint), "raw tint"),
                ("finish", dict(report="r", final_run=dry_del["prepared"]["reuse"]), "dry-run preview handle"),
                ("finish", dict(report="r", final_run=rec["export_call"]["reuse"]), "unexecuted handle"),
                ("finish", dict(report="r", final_run=mask_key), "unexecuted handle"),
                ("finish", dict(report="r", final_run=planned_out), "none of this session's renders"),
                ("export_video", dict(edited=self.other, layer_video=clean_p, start=2, frames=8), f"edited={self.src!r}"),
                ("export_video", dict(edited=self.src, layer_video=foreign_in, start=2, frames=8), "finished layer file"),
                ("finish", dict(report="r", final_run=foreign_in), "none of this session's renders"),
                ("export_video", dict(edited=self.src, layer_video=str(foreign_out), start=2, frames=8), "not "),
                ("finish", dict(report="r", final_run=str(foreign_out)), "none of this session's renders"),
            ]
            for fn, cargs, needle in denials:
                with self.subTest(fn=fn, cargs=cargs):
                    res = self._call(fn, cargs)
                    self.assertIn("error", res)
                    self.assertNotIn("ok", res)
                    self.assertIn(needle, res["error"])
                    if str(cargs.get("final_run") or cargs.get("layer_video")) in (foreign_in, str(foreign_out)):
                        self.assertNotIn(clean_p, res["error"])

            # Stale binding rejected on both handle execution and finish.
            stale_p = self._layer("remove_src01_stale.mp4")
            with self._dispatch({"layer_remove": lambda args, dry: dict(
                draft=stale_p, masks=str(self.mask), plate=None, unknown_share=0.0, behind_seen=1.0, camera="static",
            )}):
                s_rec = self._call("tool_call", dict(name="layer_remove", args=dict(source=self.src, query="object"), dry_run=False))
                silent_video(Path(stale_p), 24, 12, delay_frame=5)
                self.assertIn("changed", self._call("tool_call", s_rec["export_call"])["error"].lower())
                self.assertIn("could not be delivered", self._call("finish", dict(report="Stale.", final_run=stale_p))["error"])

            # Corrupt program.json fails closed; honest no-output finish succeeds.
            Path(self.s.program).write_text("{corrupt")
            self.assertIn("none of this session's renders", self._call("finish", dict(report="r", final_run=foreign_in))["error"])
            none_done = self._call("finish", dict(report="No acceptable edit."))
            self.assertTrue(none_done["ok"])
            self.assertIsNone(none_done["final_run"])


if __name__ == "__main__":
    unittest.main()
