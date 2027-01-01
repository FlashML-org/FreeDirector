# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Regression tests for conservative required-check verdicts in check_final.

    python -m unittest tests.verification.test_final_required_checks
"""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from freedirector import agent
from freedirector.codecs import viz
from freedirector.harness import call, client
from freedirector.harness.verification import finished
from freedirector.harness import jobs, tools


class _StubPerception:
    """Minimal detector stub returning deterministic boxes by mean frame brightness and query."""

    def __init__(self, take_boxes, run_boxes, split=130.0):
        self.take_boxes = take_boxes
        self.run_boxes = run_boxes
        self.split = split

    def boxes(self, image, query, threshold=0.35):
        arr = np.asarray(image)
        table = self.run_boxes if float(arr.mean()) >= self.split else self.take_boxes
        found = table.get(query, [])
        if not found:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        return np.asarray(found, dtype=np.float32), np.full((len(found),), 0.95, dtype=np.float32)


class FinalRequiredChecks(unittest.TestCase):
    """Public check_final coverage for unmeasured/count entries, dominance, and intact adjacent paths."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for attr, sub in (("JOBS", "jobs"), ("QUEUE", "queue"), ("OUT", "out")):
            p = mock.patch.object(client, attr, str(self.root / sub))
            p.start()
            self.addCleanup(p.stop)
        self.n, self.h, self.w = 12, 32, 64
        self.take_frames = np.full((self.n, self.h, self.w, 3), 80, dtype=np.uint8)
        self.run_frames = np.full((self.n, self.h, self.w, 3), 200, dtype=np.uint8)
        self._write_job("take_src", self.take_frames, {"id": "take_src", "kind": "import", "prompt": "A wooden table."})

    def _write_job(self, job_id, frames, job_spec):
        folder = Path(client.JOBS) / job_id
        folder.mkdir(parents=True, exist_ok=True)
        video = str(folder / "video.mp4")
        viz.write_video(video, frames, fps=24)
        n, h, w = frames.shape[:3]
        (folder / "record.json").write_text(json.dumps({"job": job_spec, "canvas": [w, h, n]}))
        return video

    def _plan_branch_spec(self, job_id, edits, *, prompt="Three cups and a moved tray on the table.", check=None):
        args = {"source": "take_src", "prompt": prompt, "edits": edits, **({"check": check} if check else {})}
        with mock.patch.object(tools, "_device", return_value=None):
            spec = call("branch", args, dry_run=True)["submit"]
        spec["id"] = job_id
        return args, spec

    def _write_program(self, entries, name="program.json"):
        path = str(self.root / name)
        Path(path).write_text(json.dumps({"program": entries}))
        return path

    def test_count_only_branch_on_unchanged_pixels_is_unknown_with_name_and_reason(self):
        entry = {"name": "cups", "kind": "count", "time": [0.0, 0.5], "query": "cup"}
        args, spec = self._plan_branch_spec("b_count", [entry], prompt="Three cups on the table.")
        # Identical unchanged pixels between take and completed branch (and finished mp4).
        self._write_job("b_count", self.take_frames, spec)
        fin_mp4 = str(self.root / "finished_count.mp4")
        viz.write_video(fin_mp4, self.take_frames, fps=24)
        prog = self._write_program([
            {"tool": "branch", "arguments": args, "result": {"job": "b_count", "status": "done"}},
            {"tool": "finish_edit", "arguments": {"original": "take_src", "edited": "b_count"},
             "result": {"video": fin_mp4}},
        ])
        per = _StubPerception({"cup": [[0.2, 0.3, 0.35, 0.7]]}, {"cup": [[0.2, 0.3, 0.35, 0.7]]})

        with mock.patch.object(tools, "_perception", return_value=per):
            by_job = call("check_final", {"final": "b_count", "program": prog})
            by_finish = call("check_final", {"final": fin_mp4, "program": prog})

        for res in (by_job, by_finish):
            self.assertIsNone(res["met"])
            self.assertIn("cups", res["checks"])
            self.assertEqual(res["checks"]["cups"]["check"], "count")
            self.assertIsNone(res["checks"]["cups"]["met"])
            self.assertTrue(isinstance(res["checks"]["cups"].get("why"), str) and res["checks"]["cups"]["why"])
            self.assertIn("cups no verdict", agent.checked_line(res))
            json.dumps(res, allow_nan=False)

    def test_mixed_count_with_positive_move_is_unknown_and_keeps_move_measurement(self):
        edits = [
            {"name": "cups", "kind": "count", "time": [0.0, 0.5], "query": "cup"},
            {"name": "tray", "kind": "move", "time": [0.0, 0.5], "query": "tray", "dx": 0.2, "phrase": "moved tray"},
        ]
        args, spec = self._plan_branch_spec("b_mix_ok", edits)
        self._write_job("b_mix_ok", self.run_frames, spec)
        prog = self._write_program([
            {"tool": "branch", "arguments": args, "result": {"job": "b_mix_ok", "status": "done"}},
        ])
        per = _StubPerception(
            {"tray": [[0.2, 0.4, 0.3, 0.8]]},
            {"tray": [[0.4, 0.4, 0.5, 0.8]]},
        )
        with mock.patch.object(tools, "_perception", return_value=per):
            res = call("check_final", {"final": "b_mix_ok", "program": prog})

        self.assertIsNone(res["met"])
        self.assertEqual(set(res["checks"]), {"cups", "tray"})
        self.assertIs(res["checks"]["tray"]["met"], True)
        self.assertEqual(res["checks"]["tray"]["check"], "moved")
        self.assertGreater(res["checks"]["tray"]["samples"], 0)
        self.assertIsNone(res["checks"]["cups"]["met"])
        self.assertTrue(res["checks"]["cups"].get("why"))

    def test_mixed_count_with_failed_move_is_false(self):
        edits = [
            {"name": "cups", "kind": "count", "time": [0.0, 0.5], "query": "cup"},
            {"name": "tray", "kind": "move", "time": [0.0, 0.5], "query": "tray", "dx": 0.2, "phrase": "moved tray"},
        ]
        args, spec = self._plan_branch_spec("b_mix_fail", edits)
        self._write_job("b_mix_fail", self.run_frames, spec)
        prog = self._write_program([
            {"tool": "branch", "arguments": args, "result": {"job": "b_mix_fail", "status": "done"}},
        ])
        # Unmoved tray -> real verify.check_move returns met=False.
        per = _StubPerception(
            {"tray": [[0.2, 0.4, 0.3, 0.8]]},
            {"tray": [[0.2, 0.4, 0.3, 0.8]]},
        )
        with mock.patch.object(tools, "_perception", return_value=per):
            res = call("check_final", {"final": "b_mix_fail", "program": prog})

        self.assertIs(res["met"], False)
        self.assertIs(res["checks"]["tray"]["met"], False)
        self.assertIsNone(res["checks"]["cups"]["met"])
        self.assertTrue(res["checks"]["cups"].get("why"))

    def test_mixed_count_with_unknown_supported_check_is_unknown(self):
        edits = [
            {"name": "cups", "kind": "count", "time": [0.0, 0.5], "query": "cup"},
            {"name": "lamp", "kind": "remove", "time": [0.0, 0.5], "query": "lamp", "at": [0.75, 0.5, 0.2]},
        ]
        args, spec = self._plan_branch_spec("b_mix_unk", edits, prompt="Three cups on the table.")
        self._write_job("b_mix_unk", self.run_frames, spec)
        prog = self._write_program([
            {"tool": "branch", "arguments": args, "result": {"job": "b_mix_unk", "status": "done"}},
        ])
        stub_checks = {"lamp": {"check": "gone", "met": None, "not_checked": "tracker skipped"}}
        with mock.patch.object(tools, "_checks_of", return_value=stub_checks):
            res = call("check_final", {"final": "b_mix_unk", "program": prog})

        self.assertIsNone(res["met"])
        self.assertEqual(res["checks"]["lamp"], stub_checks["lamp"])
        self.assertIsNone(res["checks"]["cups"]["met"])
        self.assertTrue(res["checks"]["cups"].get("why"))

    def test_all_supported_kinds_positive_returns_true(self):
        edits = [
            {"name": "tray", "kind": "move", "time": [0.0, 0.5], "query": "tray", "dx": 0.2, "phrase": "moved tray"},
            {"name": "lamp", "kind": "remove", "time": [0.0, 0.5], "query": "lamp", "at": [0.75, 0.5, 0.2]},
        ]
        args, spec = self._plan_branch_spec("b_all_ok", edits, prompt="A moved tray on the table.")
        self._write_job("b_all_ok", self.run_frames, spec)
        prog = self._write_program([
            {"tool": "branch", "arguments": args, "result": {"job": "b_all_ok", "status": "done"}},
        ])
        per = _StubPerception(
            {"tray": [[0.2, 0.4, 0.3, 0.8]], "lamp": [[0.7, 0.3, 0.8, 0.7]]},
            {"tray": [[0.4, 0.4, 0.5, 0.8]], "lamp": []},
        )
        with mock.patch.object(tools, "_perception", return_value=per):
            res = call("check_final", {"final": "b_all_ok", "program": prog})

        self.assertIs(res["met"], True)
        self.assertEqual(set(res["checks"]), {"tray", "lamp"})
        self.assertIs(res["checks"]["tray"]["met"], True)
        self.assertIs(res["checks"]["lamp"]["met"], True)

    def test_missing_empty_misplaced_extra_and_malformed_evidence(self):
        edits = [
            {"name": "tray", "kind": "move", "time": [0.0, 0.5], "query": "tray", "dx": 0.2, "phrase": "moved tray"},
            {"name": "lamp", "kind": "remove", "time": [0.0, 0.5], "query": "lamp", "at": [0.75, 0.5, 0.2]},
        ]
        args, spec = self._plan_branch_spec("b_ev", edits, prompt="A moved tray on the table.")
        self._write_job("b_ev", self.run_frames, spec)
        prog = self._write_program([
            {"tool": "branch", "arguments": args, "result": {"job": "b_ev", "status": "done"}},
        ])

        cases = [
            ("empty_dict", {}, None, {"tray", "lamp"}),
            ("missing_one_required", {"tray": {"check": "moved", "met": True}}, None, {"tray", "lamp"}),
            ("misplaced_positive", {"wrong_a": {"check": "moved", "met": True},
                                    "wrong_b": {"check": "gone", "met": True}},
             None, {"tray", "lamp", "wrong_a", "wrong_b"}),
            ("unrelated_extra_with_one_missing", {"tray": {"check": "moved", "met": True},
                                                  "extra": {"check": "look", "met": True}},
             None, {"tray", "lamp", "extra"}),
            ("extra_false_dominates", {"tray": {"check": "moved", "met": True},
                                       "lamp": {"check": "gone", "met": True},
                                       "extra": {"check": "look", "met": False}},
             False, {"tray", "lamp", "extra"}),
            ("extra_unknown_prevents_true", {"tray": {"check": "moved", "met": True},
                                             "lamp": {"check": "gone", "met": True},
                                             "extra": {"check": "look", "met": None}},
             None, {"tray", "lamp", "extra"}),
            ("non_dict_checks", None, None, {"tray", "lamp"}),
            ("non_dict_entry_value", {"tray": True, "lamp": {"check": "gone", "met": True}},
             None, {"tray", "lamp"}),
            ("missing_met_key", {"tray": {"check": "moved", "samples": 3},
                                 "lamp": {"check": "gone", "met": True}},
             None, {"tray", "lamp"}),
            ("truthy_int_met_rejected", {"tray": {"check": "moved", "met": 1},
                                         "lamp": {"check": "gone", "met": True}},
             None, {"tray", "lamp"}),
            ("truthy_str_met_rejected", {"tray": {"check": "moved", "met": "yes"},
                                         "lamp": {"check": "gone", "met": True}},
             None, {"tray", "lamp"}),
            ("falsy_int_met_not_true", {"tray": {"check": "moved", "met": 0},
                                        "lamp": {"check": "gone", "met": True}},
             None, {"tray", "lamp"}),
            ("non_dict_extra_entry", {"tray": {"check": "moved", "met": True},
                                      "lamp": {"check": "gone", "met": True},
                                      "not_checked": "encoder unavailable"},
             None, {"tray", "lamp", "not_checked"}),
        ]
        for label, payload, exp_met, exp_keys in cases:
            with self.subTest(case=label), mock.patch.object(tools, "_checks_of", return_value=payload):
                res = call("check_final", {"final": "b_ev", "program": prog})
            self.assertIs(res["met"], exp_met)
            self.assertEqual(set(res["checks"]), exp_keys)
            for key, item in res["checks"].items():
                self.assertIsInstance(item, dict, f"{label}:{key} must be a dict")
                self.assertIn(item.get("met"), (True, False, None))
            agent.checked_line(res)

        # Direct empty required set never yields True even with extra positive checks.
        for extra in ({}, {"unrelated": {"check": "look", "met": True}}):
            met, checks = finished._finalize_kind_checks({}, extra)
            self.assertIsNone(met)
            self.assertEqual(set(checks), set(extra))

    def test_genuine_measurements_not_clobbered_and_shared_objects_not_mutated(self):
        edits = [
            {"name": "cups", "kind": "count", "time": [0.0, 0.5], "query": "cup"},
            {"name": "tray", "kind": "move", "time": [0.0, 0.5], "query": "tray", "dx": 0.2, "phrase": "moved tray"},
        ]
        args, spec = self._plan_branch_spec("b_guard", edits)
        self._write_job("b_guard", self.run_frames, spec)
        prog = self._write_program([
            {"tool": "branch", "arguments": args, "result": {"job": "b_guard", "status": "done"}},
        ])

        # 1. Genuine measurement for a count entry is preserved without clobbering.
        shared_genuine = {
            "cups": {"check": "count", "met": True, "observed": 3},
            "tray": {"check": "moved", "met": True, "shift": 0.2},
        }
        snap_genuine = copy.deepcopy(shared_genuine)
        with mock.patch.object(tools, "_checks_of", return_value=shared_genuine):
            res_genuine = call("check_final", {"final": "b_guard", "program": prog})
        self.assertIs(res_genuine["met"], True)
        self.assertEqual(res_genuine["checks"]["cups"], {"check": "count", "met": True, "observed": 3})
        self.assertEqual(shared_genuine, snap_genuine)

        # 2. Partial shared dict returned by _checks_of is never mutated in place, even when missing entries are added
        #    and even if _checks_of mutates `made`.
        shared_partial = {"tray": {"check": "moved", "met": True, "shift": 0.2}}
        snap_partial = copy.deepcopy(shared_partial)
        shared_record = {"job": copy.deepcopy(spec), "canvas": [self.w, self.h, self.n]}
        snap_record = copy.deepcopy(shared_record)

        def mutating_checks(run, source, made, moved=None):
            made.clear()
            return shared_partial

        orig_record = client.record
        rec_fn = lambda j: shared_record if j == "b_guard" else orig_record(j)
        with mock.patch.object(client, "record", side_effect=rec_fn), \
                mock.patch.object(tools, "_checks_of", side_effect=mutating_checks):
            res_partial = call("check_final", {"final": "b_guard", "program": prog})

        self.assertIsNone(res_partial["met"])
        self.assertIn("cups", res_partial["checks"])
        self.assertEqual(shared_partial, snap_partial)
        self.assertEqual(shared_record, snap_record)

        # 3. FRAME whole-frame look attaches motion without mutating shared nested check dict, and survives missing key.
        job_req = {"spec": {"kind": "repair", "source": "take_src",
                            "region_bias": [{"phrase": "ink wash", "weight": 1.0}]}}
        self._write_job("r_frame", self.run_frames, {"id": "r_frame", **job_req["spec"]})
        prog_frame = self._write_program([
            {"tool": "job", "arguments": job_req, "result": {"job": "r_frame", "status": "done"}},
        ], name="program_frame.json")
        shared_frame = {"final": {"check": "look", "met": True}}
        snap_frame = copy.deepcopy(shared_frame)
        with mock.patch.object(tools, "_checks_of", return_value=shared_frame):
            res_frame = call("check_final", {"final": "r_frame", "program": prog_frame})
        self.assertIs(res_frame["met"], True)
        self.assertEqual(res_frame["checks"]["final"]["motion"],
                         {"check": "motion", "met": None, "why": "its request names no subject"})
        self.assertEqual(shared_frame, snap_frame)

        with mock.patch.object(tools, "_checks_of", return_value={}):
            res_frame_missing = call("check_final", {"final": "r_frame", "program": prog_frame})
        self.assertIsNone(res_frame_missing["met"])
        self.assertIsNone(res_frame_missing["checks"]["final"]["met"])

    def test_checked_only_branch_paths_intact(self):
        whole_cups = {"name": "cups", "start": 1, "mask": {"box": [0.1, 0.1, 0.9, 0.9], "feather": 0}}
        count_check = {"kind": "count", "query": "cup", "time": [0.0, 0.5]}
        args_c, spec_c = self._plan_branch_spec("b_chk_count", [whole_cups],
                                                prompt="Three cups.", check={"cups": count_check})
        self._write_job("b_chk_count", self.take_frames, spec_c)
        prog_c = self._write_program([
            {"tool": "branch", "arguments": args_c, "result": {"job": "b_chk_count", "status": "done"}},
        ], name="prog_chk_count.json")

        whole_tray = {"name": "tray", "start": 1, "mask": {"box": [0.1, 0.1, 0.9, 0.9], "feather": 0}}
        move_check = {"kind": "move", "query": "tray", "time": [0.0, 0.5], "dx": 0.2}
        args_m, spec_m = self._plan_branch_spec("b_chk_move", [whole_tray],
                                                prompt="A moved tray.", check={"tray": move_check})
        self._write_job("b_chk_move", self.run_frames, spec_m)
        prog_m = self._write_program([
            {"tool": "branch", "arguments": args_m, "result": {"job": "b_chk_move", "status": "done"}},
        ], name="prog_chk_move.json")

        per = _StubPerception({"tray": [[0.2, 0.4, 0.3, 0.8]]}, {"tray": [[0.4, 0.4, 0.5, 0.8]]})
        with mock.patch.object(tools, "_perception", return_value=per):
            res_c = call("check_final", {"final": "b_chk_count", "program": prog_c})
            res_m = call("check_final", {"final": "b_chk_move", "program": prog_m})

        self.assertIsNone(res_c["met"])
        self.assertIsNone(res_c["checks"]["cups"]["met"])
        self.assertIs(res_m["met"], True)
        self.assertIs(res_m["checks"]["tray"]["met"], True)

    def test_dry_run_unchecked_legacy_composed_export_video_and_animation_paths_intact(self):
        entry = {"name": "cups", "kind": "count", "time": [0.0, 0.5], "query": "cup"}
        args, spec = self._plan_branch_spec("b_paths", [entry], prompt="Three cups.")
        self._write_job("b_paths", self.take_frames, spec)
        prog = self._write_program([
            {"tool": "branch", "arguments": args, "result": {"job": "b_paths", "status": "done"}},
        ], name="prog_paths.json")

        # 1. dry_run=True returns entries without running _checks_of.
        with mock.patch.object(tools, "_checks_of", side_effect=AssertionError("must not measure on dry_run")):
            dry = call("check_final", {"final": "b_paths", "program": prog}, dry_run=True)
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["entries"], [entry])

        # 2. Composed clip built after a count branch stays conservative and keeps unseen=COMPOSED.
        composed_mp4 = str(self.root / "composed.mp4")
        viz.write_video(composed_mp4, self.take_frames, fps=24)
        per = _StubPerception({}, {})
        with mock.patch.object(tools, "_perception", return_value=per):
            comp = call("check_final", {"final": composed_mp4, "program": prog})
        self.assertIsNone(comp["met"])
        self.assertEqual(comp["unseen"], finished.COMPOSED)
        self.assertIsNone(comp["checks"]["cups"]["met"])

        # 3. Unchecked and legacy (kinds without "entry", request without words) remain unchecked.
        self._write_job("b_legacy", self.take_frames, {
            "id": "b_legacy", "kind": "branch", "source": "take_src",
            "kinds": {"plain": {"kind": "remove"}},
        })
        prog_legacy = self._write_program([
            {"tool": "branch", "arguments": {"source": "take_src", "edits": [{"prompt": "p", "mask": {"box": [0, 0, 1, 1]}}]},
             "result": {"job": "b_legacy", "status": "done"}},
        ], name="prog_legacy.json")
        leg = call("check_final", {"final": "b_legacy", "program": prog_legacy})
        self.assertIn("unchecked", leg)

        # 4. export_video(layer_video=...) stays intact and never infers quality from delivery.
        layer_mp4 = str(self.root / "layer.mp4")
        export_mp4 = str(self.root / "export.mp4")
        prog_export_none = self._write_program([
            {"tool": "finish_edit", "arguments": {"original": "take_src", "edited": "b_paths"},
             "result": {"video": layer_mp4}},
            {"tool": "export_video", "arguments": {"edited": "take_src", "layer_video": layer_mp4, "start": 0, "frames": 12},
             "result": {"edited": "take_src", "layer_video": layer_mp4, "frames": 12,
                        "views": {"edited": {"path": export_mp4, "packets_verified": True}}}},
        ], name="prog_export_none.json")
        exp_none = call("check_final", {"final": export_mp4, "program": prog_export_none})
        self.assertIsNone(exp_none["met"])
        self.assertEqual(exp_none["request"], "export_video")
        self.assertTrue(exp_none["checks"]["delivery"]["met"])
        self.assertEqual(exp_none["unseen"], "the visual edit and story")

        prog_export_ok = self._write_program([
            {"tool": "restyle_by_repair", "arguments": {"source": "take_src", "query": "cup"},
             "result": {"take": layer_mp4, "look": {"check": "change", "met": True}}},
            {"tool": "export_video", "arguments": {"edited": "take_src", "layer_video": layer_mp4, "start": 0, "frames": 12},
             "result": {"edited": "take_src", "layer_video": layer_mp4, "frames": 12,
                        "views": {"edited": {"path": export_mp4, "packets_verified": True}}}},
        ], name="prog_export_ok.json")
        exp_ok = call("check_final", {"final": export_mp4, "program": prog_export_ok})
        self.assertIs(exp_ok["met"], True)
        self.assertEqual(exp_ok["producer"], "restyle_by_repair")

        # 5. Animation hold path stays intact.
        anim_mp4 = os.path.join(client.OUT, "animation", "hold.mp4")
        proof = {"worker_job": "anim_j1", "met": True}
        with mock.patch.object(jobs, "display_proof", return_value=proof) as dp:
            anim = call("check_final", {"final": anim_mp4, "program": prog})
        dp.assert_called_once_with(anim_mp4, prog)
        self.assertEqual((anim["request"], anim["job"], anim["met"]), ("hold_static", "anim_j1", True))


if __name__ == "__main__":
    unittest.main()
