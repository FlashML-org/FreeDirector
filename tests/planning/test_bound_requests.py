# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import freedirector.harness  # noqa: F401 - register tools
from freedirector import agent, video_agent
from freedirector.harness import ToolError, call, client
from freedirector.harness.rendering import raw
from freedirector.harness import tools
from freedirector.video_agent.session import source as video_source


def _file_session(folder):
    clip = Path(folder) / "fixture.mp4"
    clip.write_bytes(b"identity-only")
    s = agent.Session(types.SimpleNamespace(
        session=str(folder),
        video=str(clip),
        docs=[],
        reference=[],
        reference_video=[],
        keep_images=0,
        prompt_file=None,
        look_prompt_file=None,
        max_renders=0,
        finish_edit=True,
        dry_run_only=False,
    ))
    offer = agent.offered(agent.harness_tools() + agent.own_tools([]), True)
    info = dict(width=128, height=96, frames=22, fps=24, survey=[dict(shot=1, first=0, end=22, keys=[0, 21])])
    with mock.patch.object(video_source, "stage", return_value=(clip, info)):
        s.video = video_agent.Video(s, agent.fn, offer)
    s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in s.video.tools}
    return s


class BoundRequestPinningAndResolution(unittest.TestCase):
    def _env(self, tmp):
        root = Path(tmp)
        home = root / "home"
        out = home / "runs" / "harness"
        (out / "masks").mkdir(parents=True)
        (out / "layers").mkdir(parents=True)
        (out / "finish").mkdir(parents=True)
        sess_dir = root / "sess"
        sess_dir.mkdir()
        return home, out, sess_dir

    def test_quoted_and_aliased_masks_pin_dispatch_and_stop_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            mask_path = out / "masks" / "m1.pt"
            mask_path.write_bytes(b"AAAA")
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)):
                s = _file_session(sess_dir)
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    sent.append((name, dict(args), dry))
                    return {"dry_run": dry, "job": "branch_01", "status": "done"}

                for alias in ("$RH/runs/harness/masks/m1.pt", "/RH/runs/harness/masks/m1.pt",
                              "RH/runs/harness/masks/m1.pt"):
                    mask_path.write_bytes(b"AAAA")
                    raw_mask = json.dumps({"latent_file": alias})
                    sent.clear()
                    with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                        prep = json.loads(s.tool_result("tool_call", json.dumps({
                            "name": "branch",
                            "args": {"source": "job_01", "start": 3, "mask": raw_mask, "prompt": "p"},
                            "dry_run": True,
                        })))
                        self.assertIn("prepared", prep, prep)
                        key = prep["prepared"]["reuse"]
                        # Dispatch saw effective expanded path; saved handle retained original wire string
                        self.assertEqual(sent[0][1]["mask"], {"latent_file": str(mask_path)})
                        saved = s.video.handles.read(key)
                        self.assertEqual(saved["value"]["mask"], raw_mask)
                        self.assertIn(str(mask_path), saved.get("mask_sha256", {}))

                        # Unchanged read-only and reuse succeed
                        sent.clear()
                        ro = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key})))
                        self.assertIs(ro["executed"], False)
                        self.assertEqual(sent, [])

                        ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                        self.assertNotIn("error", ok)
                        self.assertEqual(sent[0][1]["mask"], {"latent_file": str(mask_path)})

                        # Replace with same-size different bytes -> stop read, re-preview, sync and async reuse
                        mask_path.write_bytes(b"BBBB")
                        sent.clear()
                        for req in (
                            {"reuse": key},
                            {"reuse": key, "args": {}, "dry_run": True},
                            {"reuse": key, "args": {}},
                            {"reuse": key, "args": {"wait": False}},
                        ):
                            bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                            self.assertIn("error", bad)
                            self.assertEqual(sent, [])

                        # Delete pinned file -> also stops read and async reuse
                        mask_path.unlink()
                        for req in ({"reuse": key}, {"reuse": key, "args": {"wait": False}}):
                            bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                            self.assertIn("error", bad)
                            self.assertEqual(sent, [])

    def test_nested_quoted_state_ops_and_union_masks_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            mask_path = out / "masks" / "nested.pt"
            mask_path.write_bytes(b"1111")
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)):
                s = _file_session(sess_dir)
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    sent.append((name, dict(args), dry))
                    return {"dry_run": dry, "job": "branch_02", "status": "done"}

                ops_wire = json.dumps([{"type": "remove", "mask": {
                    "union": [{"latent_file": "$RH/runs/harness/masks/nested.pt"}, {"box": [0, 0, 1, 1]}]
                }}])
                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    prep = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "branch",
                        "args": {"source": "job_01", "start": 2, "mask": {"box": [0, 0, 1, 1]},
                                 "state_ops": ops_wire, "prompt": "p"},
                        "dry_run": True,
                    })))
                    key = prep["prepared"]["reuse"]
                    self.assertEqual(sent[0][1]["state_ops"][0]["mask"]["union"][0]["latent_file"], str(mask_path))
                    self.assertEqual(s.video.handles.read(key)["value"]["state_ops"], ops_wire)

                    mask_path.write_bytes(b"2222")
                    sent.clear()
                    bad = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                    self.assertIn("error", bad)
                    self.assertEqual(sent, [])

    def test_waiting_mask_check_and_deferred_unpinned_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            missing = out / "masks" / "later.pt"
            raw_mask = json.dumps({"latent_file": "$RH/runs/harness/masks/later.pt"})
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)):
                s = _file_session(sess_dir)
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    sent.append((name, dict(args), dry))
                    return {"dry_run": dry, "job": "repair_01", "status": "done"}

                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    # Fresh waiting call with quoted missing mask refuses before dispatch
                    bad = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "repair",
                        "args": {"source": "job_01", "start": 2, "mask": raw_mask, "prompt": "p"},
                    })))
                    self.assertIn("Missing mask file", bad["error"])
                    self.assertEqual(sent, [])

                    # Fresh async (wait=False) call is preserved
                    ok_async = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "repair",
                        "args": {"source": "job_01", "start": 2, "mask": raw_mask, "prompt": "p", "wait": False},
                    })))
                    self.assertNotIn("error", ok_async)
                    self.assertEqual(sent[0][1]["mask"], {"latent_file": str(missing)})

                    # Preview while file is absent records no pin (deferred file, no retroactive pin)
                    sent.clear()
                    prep = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "repair",
                        "args": {"source": "job_01", "start": 2, "mask": raw_mask, "prompt": "p"},
                        "dry_run": True,
                    })))
                    key = prep["prepared"]["reuse"]
                    self.assertNotIn("mask_sha256", s.video.handles.read(key))

                    # Waiting reuse still refuses while missing
                    sent.clear()
                    bad_wait = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                    self.assertIn("Missing mask file", bad_wait["error"])
                    self.assertEqual(sent, [])

                    # Once deferred file arrives, waiting reuse runs
                    missing.write_bytes(b"READY")
                    ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                    self.assertNotIn("error", ok)
                    self.assertEqual(len(sent), 1)

                    # Outside path inside quoted mask stays blocked
                    sent.clear()
                    ext = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "repair",
                        "args": {"source": "job_01", "start": 2,
                                 "mask": json.dumps({"latent_file": "/etc/passwd"}), "prompt": "p"},
                        "dry_run": True,
                    })))
                    self.assertIn("error", ext)
                    self.assertEqual(sent, [])

    def test_quoted_reference_resolution_owner_checks_and_literal_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            mask_path = out / "masks" / "owned.pt"
            mask_path.write_bytes(b"MASK")
            track_path = out / "masks" / "trk.npz"
            track_path.write_bytes(b"TRK1")
            layer_path = out / "layers" / "draft.mp4"
            layer_path.write_bytes(b"LAY1")
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)):
                s = _file_session(sess_dir)
                mask_key = s.video.handles.save("make_mask", "mask", {
                    "source": "job_01", "mask": {"latent_file": str(mask_path)},
                })
                ops_key = s.video.handles.save("reference_path", "state_ops", [
                    {"type": "reference", "donor": "job_d", "mask": {"box": [0, 0, 1, 1]}, "gain": 1.0},
                ])
                track_key = s.video.handles.save_track(
                    {"source": "job_01", "mask": {"latent_file": str(mask_path)}, "first": 0, "end": 22},
                    {"tracked_pixels": str(track_path)},
                )
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    sent.append((name, dict(args), dry))
                    return {"dry_run": dry, "job": "ok_01", "status": "done"}

                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    # Quoted mask_ref resolves on owner and keeps unrelated quoted margin intact
                    margin_wire = '{"grow": 1}'
                    prep = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "branch",
                        "args": {"source": "job_01", "start": 2,
                                 "mask": json.dumps({"ref": mask_key}),
                                 "state_ops": json.dumps({"ref": ops_key, "gain": 0.5}),
                                 "margin": margin_wire, "prompt": "p"},
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", prep, prep)
                    key = prep["prepared"]["reuse"]
                    saved = s.video.handles.read(key)["value"]
                    self.assertEqual(saved["mask"], {"latent_file": str(mask_path)})
                    self.assertEqual(saved["state_ops"][0]["gain"], 0.5)
                    self.assertEqual(saved["margin"], margin_wire)

                    # Cross-owner quoted mask_ref refused before dispatch
                    sent.clear()
                    bad_owner = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "branch",
                        "args": {"source": "job_other", "start": 2,
                                 "mask": json.dumps({"ref": mask_key}), "prompt": "p"},
                        "dry_run": True,
                    })))
                    self.assertIn("error", bad_owner)
                    self.assertEqual(sent, [])

                    # Quoted tracks ref resolves under owner check
                    sent.clear()
                    comp_ref = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "job_01", "edited": "job_02",
                                 "tracks": json.dumps({"take": {"ref": track_key}})},
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", comp_ref, comp_ref)
                    self.assertEqual(sent[0][1]["tracks"], {"take": str(track_path)})

                    # Raw aliased quoted tracks preserves literal lock & pins expanded path
                    tracks_wire = '  {"take": "$RH/runs/harness/masks/trk.npz"}  '
                    sent.clear()
                    comp_raw = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "job_01", "edited": "$RH/runs/harness/layers/draft.mp4",
                                 "tracks": tracks_wire},
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", comp_raw, comp_raw)
                    ckey = comp_raw["prepared"]["reuse"]
                    self.assertEqual(sent[0][1]["tracks"], {"take": str(track_path)})
                    self.assertEqual(sent[0][1]["edited"], str(layer_path))
                    self.assertEqual(s.video.handles.read(ckey)["value"]["tracks"], tracks_wire)

                    # Identical literal replay succeeds; altered representation refused by literal lock
                    sent.clear()
                    ok_lit = json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": ckey, "args": {"tracks": tracks_wire},
                    })))
                    self.assertNotIn("error", ok_lit)
                    self.assertEqual(len(sent), 1)

                    sent.clear()
                    bad_lit = json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": ckey, "args": {"tracks": {"take": "$RH/runs/harness/masks/trk.npz"}},
                    })))
                    self.assertIn("error", bad_lit)
                    self.assertEqual(sent, [])

                    # Mutating pinned layer or track file blocks reuse
                    layer_path.write_bytes(b"LAY2")
                    bad_layer = json.loads(s.tool_result("tool_call", json.dumps({"reuse": ckey, "args": {}})))
                    self.assertIn("error", bad_layer)
                    self.assertEqual(sent, [])
                    layer_path.write_bytes(b"LAY1")
                    track_path.write_bytes(b"TRK2")
                    bad_trk = json.loads(s.tool_result("tool_call", json.dumps({"reuse": ckey, "args": {}})))
                    self.assertIn("error", bad_trk)
                    self.assertEqual(sent, [])

    def test_composite_subject_fill_and_edit_region_protect_pixels_pin_and_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            fill_path = out / "layers" / "fill_draft.mp4"
            mask_path = out / "masks" / "guard.npz"
            ext_fill = sess_dir / "ext_fill.mp4"
            ext_mask = sess_dir / "ext_guard.npz"
            deferred_fill = out / "layers" / "deferred_fill.mp4"
            deferred_mask = out / "masks" / "deferred_guard.npz"
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)), \
                 mock.patch.object(client, "record", return_value=None):
                s = _file_session(sess_dir)
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    sent.append((name, dict(args), dry))
                    return {"dry_run": dry, "job": "ok_01", "status": "done"}

                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    # 1. composite subjects[].fill: absolute, $RH alias, and quoted container
                    for label, subjects_wire in (
                        ("abs", [{"take": ["cup"], "fill": str(fill_path)}]),
                        ("alias", [{"take": ["cup"], "fill": "$RH/runs/harness/layers/fill_draft.mp4"}]),
                        ("quoted", json.dumps([{"take": ["cup"], "fill": "$RH/runs/harness/layers/fill_draft.mp4"}])),
                    ):
                        with self.subTest(composite_fill=label):
                            fill_path.write_bytes(b"FILL1")
                            sent.clear()
                            prep = json.loads(s.tool_result("tool_call", json.dumps({
                                "name": "composite",
                                "args": {"original": "job_01", "edited": "job_02", "subjects": subjects_wire},
                                "dry_run": True,
                            })))
                            self.assertIn("prepared", prep, prep)
                            key = prep["prepared"]["reuse"]
                            self.assertEqual(sent[0][1]["subjects"][0]["fill"], str(fill_path))
                            saved = s.video.handles.read(key)
                            self.assertEqual(saved["value"]["subjects"], subjects_wire)
                            self.assertIn(str(fill_path), saved.get("layer_sha256", {}))

                            # Unchanged read-only and reuse succeed
                            sent.clear()
                            ro = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key})))
                            self.assertIs(ro["executed"], False)
                            self.assertEqual(sent, [])
                            ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                            self.assertNotIn("error", ok, ok)
                            self.assertEqual(sent[0][1]["subjects"][0]["fill"], str(fill_path))

                            # Changed bytes stop read and execution
                            fill_path.write_bytes(b"FILL2")
                            sent.clear()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                            # Deleted file stops read and execution
                            fill_path.unlink()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                    # 2. edit_region compose regions[].protect_pixels: absolute, $RH alias, and quoted container
                    part_base = {"name": "face", "kind": "redraw", "box": [0.1, 0.1, 0.5, 0.5]}
                    for label, regions_wire in (
                        ("abs", [{**part_base, "protect_pixels": str(mask_path)}]),
                        ("alias", [{**part_base, "protect_pixels": "$RH/runs/harness/masks/guard.npz"}]),
                        ("quoted", json.dumps([{**part_base, "protect_pixels": "$RH/runs/harness/masks/guard.npz"}])),
                    ):
                        with self.subTest(patch_protect=label):
                            mask_path.write_bytes(b"MASK1")
                            sent.clear()
                            prep = json.loads(s.tool_result("tool_call", json.dumps({
                                "name": "edit_region",
                                "args": {"source": "job_01", "mode": "compose", "prompt": "a harbor",
                                         "first": 0, "end": 17, "regions": regions_wire},
                                "dry_run": True,
                            })))
                            self.assertIn("prepared", prep, prep)
                            key = prep["prepared"]["reuse"]
                            self.assertEqual(sent[0][1]["regions"][0]["protect_pixels"], str(mask_path))
                            saved = s.video.handles.read(key)
                            self.assertIn(str(mask_path), saved.get("mask_sha256", {}))

                            # Unchanged read-only and reuse succeed
                            sent.clear()
                            ro = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key})))
                            self.assertIs(ro["executed"], False)
                            self.assertEqual(sent, [])
                            ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                            self.assertNotIn("error", ok, ok)
                            self.assertEqual(sent[0][1]["regions"][0]["protect_pixels"], str(mask_path))

                            # Changed bytes stop read and execution
                            mask_path.write_bytes(b"MASK2")
                            sent.clear()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                            # Deleted file stops read and execution
                            mask_path.unlink()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                    # 3. External files, deferred inputs, old records, and non-file shadow="fill" stay intact
                    ext_fill.write_bytes(b"EXT1")
                    ext_mask.write_bytes(b"EXTM1")
                    sent.clear()
                    ext_comp = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "job_01", "edited": "job_02",
                                 "subjects": [{"take": ["cup"], "fill": str(ext_fill)}]},
                        "dry_run": True,
                    })))
                    ext_ckey = ext_comp["prepared"]["reuse"]
                    self.assertNotIn("layer_sha256", s.video.handles.read(ext_ckey))
                    ext_fill.write_bytes(b"EXT2")
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": ext_ckey, "args": {},
                    }))))

                    ext_patch = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "edit_region",
                        "args": {"source": "job_01", "mode": "compose", "prompt": "a harbor",
                                 "first": 0, "end": 17,
                                 "regions": [{**part_base, "protect_pixels": str(ext_mask)}]},
                        "dry_run": True,
                    })))
                    ext_pkey = ext_patch["prepared"]["reuse"]
                    self.assertNotIn("mask_sha256", s.video.handles.read(ext_pkey))
                    ext_mask.write_bytes(b"EXTM2")
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": ext_pkey, "args": {},
                    }))))

                    # Deferred inputs (missing at preview, created before reuse) are not retroactively blocked
                    ed_path = out / "layers" / "ed.mp4"
                    ed_path.write_bytes(b"ED1")
                    def_comp = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "job_01", "edited": str(ed_path),
                                 "subjects": [{"take": ["cup"], "fill": str(deferred_fill)}]},
                        "dry_run": True,
                    })))
                    def_ckey = def_comp["prepared"]["reuse"]
                    self.assertNotIn(str(deferred_fill), s.video.handles.read(def_ckey).get("layer_sha256", {}))
                    deferred_fill.write_bytes(b"LATER")
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": def_ckey, "args": {},
                    }))))

                    def_patch = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "edit_region",
                        "args": {"source": "job_01", "mode": "compose", "prompt": "a harbor",
                                 "first": 0, "end": 17,
                                 "regions": [{**part_base, "protect_pixels": str(deferred_mask)}]},
                        "dry_run": True,
                    })))
                    def_pkey = def_patch["prepared"]["reuse"]
                    self.assertNotIn("mask_sha256", s.video.handles.read(def_pkey))
                    deferred_mask.write_bytes(b"LATER_MASK")
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": def_pkey, "args": {},
                    }))))

                    # Old record that pinned edited without pinning subjects[].fill still reads cleanly
                    import hashlib
                    s.video.handles.directory.mkdir(exist_ok=True)
                    ed_sha = s.video.handles.read(def_ckey)["layer_sha256"][str(ed_path)]
                    old_data = json.dumps({
                        "tool": "composite", "kind": "preview",
                        "value": {"original": "job_01", "edited": str(ed_path),
                                  "subjects": [{"take": ["cup"], "fill": str(deferred_fill)}]},
                        "layer_sha256": {str(ed_path): ed_sha},
                    }, allow_nan=False).encode()
                    old_key = hashlib.sha256(old_data).hexdigest()[:20]
                    (s.video.handles.directory / f"{old_key}.json").write_bytes(old_data)
                    self.assertEqual(s.video.handles.read(old_key)["tool"], "composite")

                    # Non-file shadow="fill" on layer_remove is untouched
                    sent.clear()
                    lr = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "layer_remove",
                        "args": {"source": "job_01", "query": "cup", "shadow": "fill"},
                        "dry_run": True,
                    })))
                    self.assertNotIn("error", lr, lr)
                    self.assertEqual(sent[0][1]["shadow"], "fill")

    def test_layer_retouch_managed_draft_and_mask_aliases_reuse_with_checks(self):
        import numpy as np
        from freedirector.codecs import viz
        from freedirector.video_agent.workflow import review

        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            draft_path = out / "layers" / "retouch_draft.mp4"
            viz.write_video(str(draft_path), np.zeros((4, 96, 128, 3), dtype=np.uint8), crf=0)
            mask_path = out / "layers" / "retouch_mask.npz"
            np.savez_compressed(mask_path, hole=np.ones((4, 96, 128), dtype=bool), cutout_source="job_01")
            bad_owner_mask = out / "layers" / "other_mask.npz"
            np.savez_compressed(bad_owner_mask, hole=np.ones((4, 96, 128), dtype=bool), cutout_source="job_other")
            sym_draft = out / "layers" / "sym_draft.mp4"
            sym_draft.symlink_to(draft_path)
            wrong_grid = out / "layers" / "wrong_grid.mp4"
            viz.write_video(str(wrong_grid), np.zeros((4, 64, 64, 3), dtype=np.uint8), crf=0)

            rec = {"id": "job_01", "canvas": [128, 96, 4], "job": {"id": "job_01", "kind": "import"}}
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)), \
                 mock.patch.object(client, "record", side_effect=lambda j: rec if j == "job_01" else None):
                s = _file_session(sess_dir)
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    sent.append((name, dict(args), dry))
                    return {"dry_run": dry, "draft": str(draft_path), "frames": 4, "applied": []}

                base_ops = [{"frames": [0, 4], "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]]}]
                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    # Preview with $RH aliases for both draft and masks, then unchanged reuse succeeds
                    prep = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "layer_retouch",
                        "args": {
                            "source": "job_01",
                            "draft": "$RH/runs/harness/layers/retouch_draft.mp4",
                            "masks": "$RH/runs/harness/layers/retouch_mask.npz",
                            "patches": base_ops,
                        },
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", prep, prep)
                    key = prep["prepared"]["reuse"]
                    self.assertEqual(sent[0][1]["draft"], str(draft_path))
                    self.assertEqual(sent[0][1]["masks"], str(mask_path))

                    sent.clear()
                    ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                    self.assertNotIn("error", ok, ok)
                    self.assertEqual(len(sent), 1)
                    self.assertEqual(sent[0][1]["draft"], str(draft_path))
                    self.assertEqual(sent[0][1]["masks"], str(mask_path))

                    # Existing checks stay active on aliases: symlink, wrong grid, wrong mask owner, wrong owner
                    for label, override in (
                        ("symlink", {"draft": "$RH/runs/harness/layers/sym_draft.mp4"}),
                        ("wrong_grid", {"draft": "$RH/runs/harness/layers/wrong_grid.mp4"}),
                        ("wrong_mask_owner", {"masks": "$RH/runs/harness/layers/other_mask.npz"}),
                    ):
                        with self.subTest(bad_alias=label):
                            sent.clear()
                            bad = json.loads(s.tool_result("tool_call", json.dumps({
                                "reuse": key, "args": override,
                            })))
                            self.assertIn("error", bad)
                            self.assertEqual(sent, [])

                    with mock.patch.object(review, "owner_ok", return_value=False):
                        sent.clear()
                        bad_own = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                        self.assertIn("error", bad_own)
                        self.assertEqual(sent, [])

    def test_composite_cast_bindings_expand_pin_and_stop_stale_reuse(self):
        import hashlib
        import numpy as np
        from freedirector.harness.composition import layertools
        from freedirector.harness import registry

        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            n, h, w = 8, 32, 48
            primary = out / "layers" / "cast_primary.npz"
            secondary = out / "layers" / "cast_secondary.npz"
            ext_cast = sess_dir / "ext_cast.npz"
            deferred_cast = out / "layers" / "cast_deferred.npz"
            fill_path = out / "layers" / "cast_fill.mp4"
            pixels = np.zeros((n, h, w), dtype=bool)
            pixels[:, 4:12, 8:20] = True
            np.savez_compressed(secondary, cast=np.roll(pixels, 3, axis=2))
            np.savez_compressed(ext_cast, cast=pixels)

            alias = "$RH/runs/harness/layers/cast_primary.npz"
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)), \
                 mock.patch.object(client, "record", return_value=None):
                s = _file_session(sess_dir)
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    view = registry.decode_containers(args, registry.TOOLS[name].parameters)
                    sent.append((name, view, dry))
                    if dry:
                        return call(name, args, dry_run=True)
                    return {"dry_run": False, "video": str(out / "layers" / "comp.mp4")}

                variants = (
                    ("top_abs", {"take": ["lantern"], "cast": [str(primary)]}, [str(primary)], False),
                    ("top_alias", {"take": ["lantern"], "cast": [alias]}, [str(primary)], False),
                    ("top_slash_rh", {"take": ["lantern"], "cast": ["/RH/runs/harness/layers/cast_primary.npz"]},
                     [str(primary)], False),
                    ("top_bare_rh", {"take": ["lantern"], "cast": ["RH/runs/harness/layers/cast_primary.npz"]},
                     [str(primary)], False),
                    ("top_encoded_alias", {"take": ["lantern"], "cast": json.dumps([alias])}, [str(primary)], False),
                    ("nested_abs", {"subjects": [{"take": ["lantern"], "cast": [str(primary)]}]}, [str(primary)], False),
                    ("nested_alias", {"subjects": [{"take": ["lantern"], "cast": [alias]}]}, [str(primary)], False),
                    ("nested_encoded_alias",
                     {"subjects": [{"take": ["lantern"], "cast": json.dumps([alias])}]}, [str(primary)], False),
                    ("quoted_alias",
                     {"subjects": json.dumps([{"take": ["lantern"], "cast": [alias]}])}, [str(primary)], False),
                    ("quoted_mixed",
                     {"subjects": json.dumps([{"take": ["lantern"], "cast": [alias], "fill": str(fill_path)}])},
                     [str(primary)], True),
                    ("quoted_multi_alias",
                     {"subjects": json.dumps([{"take": ["lantern"], "cast": [str(secondary), alias]}])},
                     [str(secondary), str(primary)], False),
                )
                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    for label, extra, expected_cast, has_fill in variants:
                        with self.subTest(variant=label):
                            np.savez_compressed(primary, cast=pixels)
                            self.assertTrue(np.array_equal(layertools._cast_of(str(primary), n, h, w), pixels))
                            if has_fill:
                                fill_path.write_bytes(b"FILL_A")
                            args = {"original": "dusk", "edited": "bright", **extra}
                            sent.clear()
                            prep = json.loads(s.tool_result("tool_call", json.dumps({
                                "name": "composite", "args": args, "dry_run": True,
                            })))
                            self.assertIn("prepared", prep, prep)
                            self.assertEqual(len(sent), 1)
                            key = prep["prepared"]["reuse"]
                            dispatched = sent[0][1]
                            got_cast = dispatched["cast"] if "cast" in extra else dispatched["subjects"][0]["cast"]
                            self.assertEqual(got_cast, expected_cast)
                            saved = s.video.handles.read(key)
                            for k, v in args.items():
                                self.assertEqual(saved["value"][k], v)
                            pinned = saved.get("layer_sha256", {})
                            for p in expected_cast:
                                self.assertIn(p, pinned)
                            if has_fill:
                                self.assertIn(str(fill_path), pinned)

                            # Read-only reuse does not dispatch; unchanged execution dispatches expanded paths
                            sent.clear()
                            ro = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key})))
                            self.assertIs(ro["executed"], False)
                            self.assertEqual(sent, [])

                            ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                            self.assertNotIn("error", ok, ok)
                            self.assertEqual(len(sent), 1)
                            dispatched = sent[0][1]
                            got_cast = dispatched["cast"] if "cast" in extra else dispatched["subjects"][0]["cast"]
                            self.assertEqual(got_cast, expected_cast)

                            # Changing primary (the 2nd mask in quoted_multi_alias) stops read and execution
                            np.savez_compressed(primary, cast=np.roll(pixels, 7, axis=2))
                            self.assertFalse(np.array_equal(layertools._cast_of(str(primary), n, h, w), pixels))
                            sent.clear()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                            # Deleting primary stops read and execution
                            primary.unlink()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                    # External cast file stays unpinned; deferred cast is not retroactively pinned
                    sent.clear()
                    ext_prep = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "dusk", "edited": "bright",
                                 "subjects": [{"take": ["lantern"], "cast": [str(ext_cast)]}]},
                        "dry_run": True,
                    })))
                    ext_key = ext_prep["prepared"]["reuse"]
                    self.assertNotIn("layer_sha256", s.video.handles.read(ext_key))
                    np.savez_compressed(ext_cast, cast=np.roll(pixels, 2, axis=2))
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": ext_key, "args": {},
                    }))))

                    def_prep = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "dusk", "edited": "bright",
                                 "subjects": [{"take": ["lantern"], "cast": [str(deferred_cast)]}]},
                        "dry_run": True,
                    })))
                    def_key = def_prep["prepared"]["reuse"]
                    self.assertNotIn("layer_sha256", s.video.handles.read(def_key))
                    np.savez_compressed(deferred_cast, cast=pixels)
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": def_key, "args": {},
                    }))))

                    # Legacy unpinned handle still reads cleanly (no migration)
                    s.video.handles.directory.mkdir(exist_ok=True)
                    legacy_data = json.dumps({
                        "tool": "composite", "kind": "preview",
                        "value": {"original": "dusk", "edited": "bright",
                                  "subjects": [{"take": ["lantern"], "cast": [str(deferred_cast)]}]},
                    }, allow_nan=False).encode()
                    legacy_key = hashlib.sha256(legacy_data).hexdigest()[:20]
                    (s.video.handles.directory / f"{legacy_key}.json").write_bytes(legacy_data)
                    self.assertEqual(s.video.handles.read(legacy_key)["tool"], "composite")

                    # Invalid cast types and outside paths fail via ordinary checks before dispatch
                    for bad_args in (
                        {"original": "dusk", "edited": "bright", "subjects": [{"take": ["lantern"], "cast": 123}]},
                        {"original": "dusk", "edited": "bright", "subjects": [{"take": ["lantern"], "cast": "[bad"}]},
                        {"original": "dusk", "edited": "bright", "take": ["lantern"], "cast": json.dumps(["/etc/passwd"])},
                    ):
                        sent.clear()
                        bad = json.loads(s.tool_result("tool_call", json.dumps({
                            "name": "composite", "args": bad_args, "dry_run": True,
                        })))
                        self.assertIn("error", bad)
                        self.assertEqual(sent, [])

                    # Unrelated tool's cast string (layer_remove cast="shadow") is untouched
                    sent.clear()
                    lr = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "layer_remove",
                        "args": {"source": "dusk", "query": "lantern", "cast": "shadow"},
                        "dry_run": True,
                    })))
                    self.assertNotIn("error", lr, lr)
                    self.assertEqual(sent[0][1]["cast"], "shadow")

    def test_pixel_finish_forbids_cast_with_interval_across_typed_and_quoted_subjects(self):
        import numpy as np
        from freedirector.harness.composition import layertools
        from freedirector.harness import registry

        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            n, h, w = 22, 32, 48
            shade = out / "layers" / "shade.npz"
            bits = np.zeros((n, h, w), dtype=bool)
            bits[:, 4:10, 6:18] = True
            np.savez_compressed(shade, cast=bits)
            self.assertTrue(np.array_equal(layertools._cast_of(str(shade), n, h, w), bits))

            spans = sess_dir / "spans"
            spans.mkdir(exist_ok=True)
            (spans / "porch.json").write_text(json.dumps({
                "first": 0, "end": n, "target": "One boot on a rug.",
                "timeline": [{"shot": 1, "first": 0, "end": n}],
            }))
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)), \
                 mock.patch.object(client, "record", return_value=None):
                s = _file_session(sess_dir)
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    view = registry.decode_containers(args, registry.TOOLS[name].parameters)
                    sent.append((name, view, dry))
                    if dry:
                        return call(name, args, dry_run=True)
                    return {"dry_run": False}

                handles_dir = s.video.handles.directory
                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    for encoded in (False, True):
                        pack = json.dumps if encoded else (lambda v: v)
                        for with_cast in (False, True):
                            sub = {"take": ["boot"]}
                            if with_cast:
                                sub["cast"] = [str(shade)]
                            for interval_args in ({"first": 3, "end": 18}, {"shot": 1}):
                                for dry in (True, False):
                                    with self.subTest(encoded=encoded, with_cast=with_cast,
                                                      interval=interval_args, dry=dry):
                                        before = sorted(handles_dir.glob("*.json")) if handles_dir.is_dir() else []
                                        sent.clear()
                                        res = json.loads(s.tool_result("tool_call", json.dumps({
                                            "recipe": "pixel_finish",
                                            "args": {"original": "porch", "edited": "fresh",
                                                     **interval_args, "subjects": pack([sub])},
                                            "dry_run": dry,
                                        })))
                                        if with_cast:
                                            self.assertIn("error", res, res)
                                            self.assertIn("Saved masks and cast already have timing", res["error"])
                                            self.assertNotIn("prepared", res)
                                            self.assertEqual(sent, [])
                                            after = sorted(handles_dir.glob("*.json")) if handles_dir.is_dir() else []
                                            self.assertEqual(after, before)
                                        else:
                                            self.assertNotIn("error", res, res)
                                            self.assertEqual(len(sent), 1)

                        # Untimed saved cast remains valid for both typed and quoted subjects
                        sent.clear()
                        ok_untimed = json.loads(s.tool_result("tool_call", json.dumps({
                            "recipe": "pixel_finish",
                            "args": {"original": "porch", "edited": "fresh",
                                     "subjects": pack([{"take": ["boot"], "cast": [str(shade)]}])},
                            "dry_run": True,
                        })))
                        self.assertNotIn("error", ok_untimed, ok_untimed)
                        self.assertEqual(len(sent), 1)

                    # Nested quoted cast inside typed subjects with interval is also refused
                    sent.clear()
                    nested_bad = json.loads(s.tool_result("tool_call", json.dumps({
                        "recipe": "pixel_finish",
                        "args": {"original": "porch", "edited": "fresh", "first": 3, "end": 18,
                                 "subjects": [{"take": ["boot"], "cast": json.dumps([str(shade)])}]},
                        "dry_run": True,
                    })))
                    self.assertIn("error", nested_bad)
                    self.assertIn("Saved masks and cast already have timing", nested_bad["error"])
                    self.assertEqual(sent, [])

                    # Raw composite retains no new timing restriction when cast + shots are combined
                    sent.clear()
                    raw_ok = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "porch", "edited": "fresh", "shots": [[3 / 24, 18 / 24]],
                                 "subjects": json.dumps([{"take": ["boot"], "cast": [str(shade)]}])},
                        "dry_run": True,
                    })))
                    self.assertNotIn("error", raw_ok, raw_ok)
                    self.assertEqual(len(sent), 1)

                    # Legacy typed-only top-level cast on direct pixel_finish stays strict
                    sent.clear()
                    bad_top = json.loads(s.tool_result("tool_call", json.dumps({
                        "recipe": "pixel_finish",
                        "args": {"original": "porch", "edited": "fresh", "take": ["boot"],
                                 "cast": json.dumps([str(shade)])},
                        "dry_run": True,
                    })))
                    self.assertIn("error", bad_top)
                    self.assertIn("$.cast", bad_top["error"])
                    self.assertEqual(sent, [])

    def test_composite_quoted_subjects_fill_take_reference_pins_and_stops_stale(self):
        from freedirector.harness import registry

        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            saved_mp4 = out / "layers" / "soil.mp4"
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)), \
                 mock.patch.object(client, "record", return_value=None):
                s = _file_session(sess_dir)
                saved_mp4.write_bytes(b"SOIL_V1")
                take = s.video.takes.add(
                    source="porch", root="porch", frames=22, video=str(saved_mp4),
                    action="remove", query="boot", prompt="One boot on a rug.",
                )["take"]
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    view = registry.decode_containers(args, registry.TOOLS[name].parameters)
                    sent.append((name, view, dry))
                    if dry:
                        return call(name, args, dry_run=True)
                    return {"dry_run": False}

                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    for encoded in (False, True):
                        pack = json.dumps if encoded else (lambda v: v)
                        with self.subTest(encoded=encoded):
                            saved_mp4.write_bytes(b"SOIL_V1")
                            sent.clear()
                            prep = json.loads(s.tool_result("tool_call", json.dumps({
                                "name": "composite",
                                "args": {"original": "porch", "edited": "fresh",
                                         "subjects": pack([{"take": ["boot"], "fill": take}])},
                                "dry_run": True,
                            })))
                            self.assertIn("prepared", prep, prep)
                            self.assertEqual(sent[0][1]["subjects"][0]["fill"], str(saved_mp4))
                            self.assertNotIn("opened", s.video.takes.read(take))
                            key = prep["prepared"]["reuse"]
                            view = s.video.handles.read(key)
                            self.assertIn(str(saved_mp4), view.get("layer_sha256", {}))

                            # Read-only reuse and unchanged execution
                            sent.clear()
                            ro = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key})))
                            self.assertIs(ro["executed"], False)
                            self.assertEqual(sent, [])
                            ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                            self.assertNotIn("error", ok, ok)
                            self.assertEqual(sent[0][1]["subjects"][0]["fill"], str(saved_mp4))

                            # Mutated bytes stop read and execution
                            saved_mp4.write_bytes(b"SOIL_V2")
                            sent.clear()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                            # Deleted bytes stop read and execution
                            saved_mp4.unlink()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                    # Unknown symbol stays literal and unpinned; non-reference alias keeps exact wire string
                    saved_mp4.write_bytes(b"SOIL_V1")
                    unk_wire = json.dumps([{"take": ["boot"], "fill": "take99"}])
                    unk = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "porch", "edited": "fresh", "subjects": unk_wire},
                        "dry_run": True,
                    })))
                    unk_saved = s.video.handles.read(unk["prepared"]["reuse"])
                    self.assertEqual(unk_saved["value"]["subjects"], unk_wire)
                    self.assertNotIn("layer_sha256", unk_saved)

                    alias_wire = '  [{"take":["boot"],"fill":"$RH/runs/harness/layers/soil.mp4"}]  '
                    al = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "porch", "edited": "fresh", "subjects": alias_wire},
                        "dry_run": True,
                    })))
                    al_saved = s.video.handles.read(al["prepared"]["reuse"])
                    self.assertEqual(al_saved["value"]["subjects"], alias_wire)
                    self.assertIn(str(saved_mp4), al_saved.get("layer_sha256", {}))

    def test_composite_take_reference_projection_preserves_wire_and_queries(self):
        import numpy as np
        from freedirector.harness import registry

        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            take_mp4 = out / "layers" / "moss.mp4"
            cast_npz = out / "layers" / "reed.npz"
            track_npz = out / "masks" / "lock_trk.npz"
            bits = np.zeros((22, 32, 48), dtype=bool)
            bits[:, 4:10, 6:14] = True
            np.savez_compressed(cast_npz, cast=bits)
            track_npz.write_bytes(b"TRK_LOCK")

            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)), \
                 mock.patch.object(client, "record", return_value=None):
                s = _file_session(sess_dir)
                take_mp4.write_bytes(b"MOSS_V1")
                delivered_mp4 = out / "finish" / "moss_delivered.mp4"
                delivered_mp4.write_bytes(b"DELIV_V1")
                take = s.video.takes.add(
                    source="bank", root="bank", frames=22, video=str(take_mp4), delivered=str(delivered_mp4),
                    action="remove", query="fern", prompt="A mossy stone bank.",
                )["take"]
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    decoded = registry._decoded(name, {k: v for k, v in args.items() if v is not None})
                    sent.append((name, dict(args), decoded, dry))
                    if dry:
                        return call(name, args, dry_run=True)
                    return {"dry_run": False, "video": str(out / "layers" / "out.mp4")}

                cast_alias = "$RH/runs/harness/layers/reed.npz"
                fill_alias = "$RH/runs/harness/layers/moss.mp4"

                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    # 1. Typed list, sibling subject with quoted query (plain, CODE, RH/runs) vs direct/alias controls
                    for query in ("cedar", "CODE", "RH/runs"):
                        q_wire = json.dumps([query])
                        for kind, fill_val in (("take", take), ("direct", str(take_mp4)), ("alias", fill_alias)):
                            with self.subTest(sibling_query=query, kind=kind):
                                take_mp4.write_bytes(b"MOSS_V1")
                                sent.clear()
                                prep = json.loads(s.tool_result("tool_call", json.dumps({
                                    "name": "composite",
                                    "args": {
                                        "original": "bank", "edited": "bay",
                                        "subjects": [
                                            {"take": q_wire},
                                            {"take": ["fern"], "fill": fill_val},
                                        ],
                                    },
                                    "dry_run": True,
                                })))
                                self.assertIn("prepared", prep, prep)
                                self.assertEqual(len(sent), 1)
                                self.assertEqual(sent[0][2]["subjects"][0]["take"], [query])
                                self.assertEqual(sent[0][2]["subjects"][1]["fill"], str(take_mp4))
                                key = prep["prepared"]["reuse"]
                                saved = s.video.handles.read(key)
                                self.assertEqual(saved["value"]["subjects"][0]["take"], q_wire)
                                self.assertIn(str(take_mp4), saved.get("layer_sha256", {}))
                                self.assertNotIn("opened", s.video.takes.read(take))

                    # 2. Typed list, sibling subject with quoted take + quoted cast alias, reuse & stale stop
                    take_mp4.write_bytes(b"MOSS_V1")
                    np.savez_compressed(cast_npz, cast=bits)
                    sent.clear()
                    prep = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {
                            "original": "bank", "edited": "bay",
                            "subjects": [
                                {"take": '["cedar"]', "cast": json.dumps([cast_alias])},
                                {"take": ["fern"], "fill": take},
                            ],
                        },
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", prep, prep)
                    key = prep["prepared"]["reuse"]
                    self.assertEqual(sent[0][2]["subjects"], [
                        {"take": ["cedar"], "cast": [str(cast_npz)]},
                        {"take": ["fern"], "fill": str(take_mp4)},
                    ])
                    ro = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key})))
                    self.assertIs(ro["executed"], False)
                    self.assertEqual(ro["value"]["subjects"][0], {"take": '["cedar"]', "cast": json.dumps([cast_alias])})
                    self.assertEqual(ro["value"]["subjects"][1], {"take": ["fern"], "fill": str(take_mp4)})
                    self.assertIn(str(cast_npz), ro.get("layer_sha256", {}))
                    self.assertIn(str(take_mp4), ro.get("layer_sha256", {}))

                    sent.clear()
                    ok_run = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                    self.assertNotIn("error", ok_run, ok_run)
                    self.assertEqual(sent[0][2]["subjects"], [
                        {"take": ["cedar"], "cast": [str(cast_npz)]},
                        {"take": ["fern"], "fill": str(take_mp4)},
                    ])

                    take_mp4.write_bytes(b"MOSS_V2")
                    sent.clear()
                    for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                        self.assertIn("error", json.loads(s.tool_result("tool_call", json.dumps(req))))
                        self.assertEqual(sent, [])
                    take_mp4.write_bytes(b"MOSS_V1")
                    np.savez_compressed(cast_npz, cast=np.roll(bits, 2, axis=2))
                    for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                        self.assertIn("error", json.loads(s.tool_result("tool_call", json.dumps(req))))
                        self.assertEqual(sent, [])
                    np.savez_compressed(cast_npz, cast=bits)

                    # 3. Same subject with quoted take + quoted cast + fill=take1
                    for query in ("CODE", "RH/runs"):
                        with self.subTest(same_subject=query):
                            sent.clear()
                            res = json.loads(s.tool_result("tool_call", json.dumps({
                                "name": "composite",
                                "args": {
                                    "original": "bank", "edited": "bay",
                                    "subjects": [{
                                        "take": json.dumps([query]),
                                        "cast": json.dumps([cast_alias]),
                                        "fill": take,
                                    }],
                                },
                                "dry_run": True,
                            })))
                            self.assertIn("prepared", res, res)
                            self.assertEqual(sent[0][2]["subjects"], [{
                                "take": [query], "cast": [str(cast_npz)], "fill": str(take_mp4),
                            }])
                            saved = s.video.handles.read(res["prepared"]["reuse"])
                            self.assertEqual(saved["value"]["subjects"][0]["take"], json.dumps([query]))
                            self.assertEqual(saved["value"]["subjects"][0]["cast"], json.dumps([cast_alias]))
                            self.assertEqual(saved["value"]["subjects"][0]["fill"], str(take_mp4))
                            self.assertIn(str(take_mp4), saved.get("layer_sha256", {}))
                            self.assertIn(str(cast_npz), saved.get("layer_sha256", {}))

                    # 4. Encoded items inside typed list (sibling and same subject)
                    enc_item0 = '{"take": ["CODE"]}'
                    enc_item1 = json.dumps({"take": ["RH/runs"], "cast": [cast_alias], "fill": take})
                    sent.clear()
                    enc_item_res = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "bank", "edited": "bay", "subjects": [enc_item0, enc_item1]},
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", enc_item_res, enc_item_res)
                    self.assertEqual(sent[0][2]["subjects"], [
                        {"take": ["CODE"]},
                        {"take": ["RH/runs"], "cast": [str(cast_npz)], "fill": str(take_mp4)},
                    ])
                    ekey = enc_item_res["prepared"]["reuse"]
                    esaved = s.video.handles.read(ekey)
                    self.assertEqual(esaved["value"]["subjects"][0], enc_item0)
                    self.assertIsInstance(esaved["value"]["subjects"][1], str)
                    self.assertIn(str(take_mp4), esaved.get("layer_sha256", {}))
                    self.assertIn(str(cast_npz), esaved.get("layer_sha256", {}))
                    sent.clear()
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": ekey, "args": {},
                    }))))
                    self.assertEqual(sent[0][2]["subjects"][0]["take"], ["CODE"])
                    self.assertEqual(sent[0][2]["subjects"][1]["take"], ["RH/runs"])

                    # 5. Encoded outer list (normal inner fields and doubly-quoted inner fields)
                    for label, enc_list in (
                        ("outer_plain", json.dumps([
                            {"take": ["CODE"]},
                            {"take": ["RH/runs"], "cast": [cast_alias], "fill": take},
                        ])),
                        ("outer_doubly_quoted", json.dumps([
                            {"take": '["CODE"]', "cast": json.dumps([cast_alias])},
                            {"take": ["RH/runs"], "fill": take},
                        ])),
                    ):
                        with self.subTest(encoded_outer=label):
                            sent.clear()
                            res = json.loads(s.tool_result("tool_call", json.dumps({
                                "name": "composite",
                                "args": {"original": "bank", "edited": "bay", "subjects": enc_list},
                                "dry_run": True,
                            })))
                            self.assertIn("prepared", res, res)
                            self.assertEqual(sent[0][2]["subjects"][0]["take"], ["CODE"])
                            self.assertEqual(sent[0][2]["subjects"][1]["take"], ["RH/runs"])
                            self.assertEqual(sent[0][2]["subjects"][1]["fill"], str(take_mp4))
                            okey = res["prepared"]["reuse"]
                            osaved = s.video.handles.read(okey)
                            self.assertIsInstance(osaved["value"]["subjects"], str)
                            if label == "outer_doubly_quoted":
                                parsed = json.loads(osaved["value"]["subjects"])
                                self.assertEqual(parsed[0]["take"], '["CODE"]')
                                self.assertEqual(parsed[0]["cast"], json.dumps([cast_alias]))
                            self.assertIn(str(take_mp4), osaved.get("layer_sha256", {}))
                            self.assertIn(str(cast_npz), osaved.get("layer_sha256", {}))
                            sent.clear()
                            self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                                "reuse": okey, "args": {},
                            }))))
                            self.assertEqual(sent[0][2]["subjects"][0]["take"], ["CODE"])
                            self.assertEqual(sent[0][2]["subjects"][1]["take"], ["RH/runs"])

                    # 6. Controls: unknown symbol, non-reference field, global expansion of typed CODE, literal lock
                    sent.clear()
                    unk_subs = [{"take": '["CODE"]'}, {"take": ["fern"], "fill": "take99"}]
                    unk_res = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "bank", "edited": "bay", "subjects": unk_subs},
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", unk_res, unk_res)
                    self.assertEqual(s.video.handles.read(unk_res["prepared"]["reuse"])["value"]["subjects"], unk_subs)

                    sent.clear()
                    nonref = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "bank", "edited": "bay", "subjects": [{"take": [take]}]},
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", nonref, nonref)
                    self.assertEqual(sent[0][2]["subjects"], [{"take": [take]}])

                    sent.clear()
                    typed_code = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "bank", "edited": "bay", "subjects": [{"take": ["CODE"]}]},
                        "dry_run": True,
                    })))
                    self.assertIn("error", typed_code)
                    self.assertEqual(sent, [])

                    tracks_wire = '  {"take": "$RH/runs/harness/masks/lock_trk.npz"}  '
                    sent.clear()
                    lock_res = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "bank", "edited": take, "tracks": tracks_wire},
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", lock_res, lock_res)
                    lkey = lock_res["prepared"]["reuse"]
                    self.assertEqual(sent[0][2]["edited"], str(take_mp4))
                    self.assertEqual(sent[0][2]["tracks"], {"take": str(track_npz)})
                    sent.clear()
                    ok_lock = json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": lkey, "args": {"tracks": tracks_wire},
                    })))
                    self.assertNotIn("error", ok_lock, ok_lock)
                    self.assertEqual(len(sent), 1)
                    sent.clear()
                    bad_lock = json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": lkey, "args": {"tracks": {"take": "$RH/runs/harness/masks/lock_trk.npz"}},
                    })))
                    self.assertIn("error", bad_lock)
                    self.assertEqual(sent, [])

    def test_ordinary_in_root_directory_detours_pin_and_stop_stale_reuse(self):
        import hashlib
        import numpy as np
        from PIL import Image
        from freedirector.codecs import viz
        from freedirector.harness.composition import layertools
        from freedirector.harness import registry

        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            n, h, w = 22, 64, 96
            (out / "layers" / "inset").mkdir()
            (out / "masks" / "inset").mkdir()
            (out / "guides" / "inset").mkdir(parents=True)

            draft_path = out / "layers" / "ground_d.mp4"
            viz.write_video(str(draft_path), np.zeros((n, h, w, 3), dtype=np.uint8), crf=0)
            cast_path = out / "layers" / "mist.npz"
            plate_path = out / "layers" / "grid.png"
            mask_path = out / "masks" / "rim.npz"
            guide_ok = out / "guides" / "mask_01.pt"
            guide_other = out / "guides" / "other_01.pt"
            import torch
            torch.save(torch.ones((7, 2, 3), dtype=torch.bool), guide_ok)
            torch.save(torch.ones((7, 2, 3), dtype=torch.bool), guide_other)

            bits = np.zeros((n, h, w), dtype=bool)
            bits[:, 8:20, 10:26] = True
            rec = {"id": "bank", "canvas": [w, h, n],
                   "job": {"id": "bank", "kind": "import", "path": str(draft_path)}}

            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)), \
                 mock.patch.object(client, "record", side_effect=lambda j: rec if j == "bank" else None):
                s = _file_session(sess_dir)
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    view = registry.decode_containers(args, registry.TOOLS[name].parameters)
                    sent.append((name, view, dry))
                    if dry:
                        return call(name, args, dry_run=True)
                    return {"dry_run": False, "draft": str(draft_path), "frames": n, "applied": []}

                keys = [[6, 16, 31, 26, 12, 48, 27]]
                base_layer = {"kind": "prop", "anchor": 8, "box": [0.2, 0.2, 0.65, 0.8], "first": 3, "end": 20}

                cases = [
                    (
                        "cast_parent_detour", "composite", "layer_sha256", cast_path,
                        lambda: np.savez_compressed(cast_path, cast=bits),
                        lambda: np.savez_compressed(cast_path, cast=np.roll(bits, 4, axis=2)),
                        lambda w_path: {"original": "bank", "edited": "bay", "take": ["shell"],
                                        "cast": json.dumps([w_path])},
                        lambda view: view["cast"][0],
                        "$RH/runs/harness/layers/../layers/mist.npz",
                        str(out / "layers" / ".." / "layers" / "mist.npz"),
                    ),
                    (
                        "cast_inset_detour", "composite", "layer_sha256", cast_path,
                        lambda: np.savez_compressed(cast_path, cast=bits),
                        lambda: np.savez_compressed(cast_path, cast=np.roll(bits, 4, axis=2)),
                        lambda w_path: {"original": "bank", "edited": "bay",
                                        "subjects": [{"take": ["shell"], "cast": [w_path]}]},
                        lambda view: view["subjects"][0]["cast"][0],
                        str(out / "layers" / "inset" / ".." / "mist.npz"),
                        str(out / "layers" / "inset" / ".." / "mist.npz"),
                    ),
                    (
                        "plate_parent_detour", "layer_retouch", "layer_sha256", plate_path,
                        lambda: Image.new("RGB", (w, h), (10, 12, 17)).save(plate_path),
                        lambda: Image.new("RGB", (w, h), (72, 64, 52)).save(plate_path),
                        lambda w_path: {"source": "bank", "draft": str(draft_path),
                                        "patches": [{"keys": keys, "plate": w_path}]},
                        lambda view: view["patches"][0]["plate"],
                        "/RH/runs/harness/layers/../layers/grid.png",
                        str(out / "layers" / ".." / "layers" / "grid.png"),
                    ),
                    (
                        "plate_inset_detour", "layer_retouch", "layer_sha256", plate_path,
                        lambda: Image.new("RGB", (w, h), (10, 12, 17)).save(plate_path),
                        lambda: Image.new("RGB", (w, h), (72, 64, 52)).save(plate_path),
                        lambda w_path: {"source": "bank", "draft": str(draft_path),
                                        "patches": json.dumps([{"keys": keys, "plate": w_path}])},
                        lambda view: view["patches"][0]["plate"],
                        "$RH/runs/harness/layers/inset/../grid.png",
                        str(out / "layers" / "inset" / ".." / "grid.png"),
                    ),
                    (
                        "hold_contour_parent_detour", "hold_static", "mask_sha256", mask_path,
                        lambda: np.savez(mask_path, bits=np.packbits(bits, axis=-1), shape=bits.shape),
                        lambda: np.savez(mask_path, bits=np.packbits(np.roll(bits, 3, axis=2), axis=-1), shape=bits.shape),
                        lambda w_path: {"edited": "bank", "authorized": True,
                                        "layers": [{**base_layer, "contour": w_path}]},
                        lambda view: view["layers"][0]["contour"],
                        "RH/runs/harness/masks/../masks/rim.npz",
                        str(out / "masks" / ".." / "masks" / "rim.npz"),
                    ),
                    (
                        "hold_contour_inset_detour", "hold_static", "mask_sha256", mask_path,
                        lambda: np.savez(mask_path, bits=np.packbits(bits, axis=-1), shape=bits.shape),
                        lambda: np.savez(mask_path, bits=np.packbits(np.roll(bits, 3, axis=2), axis=-1), shape=bits.shape),
                        lambda w_path: {"edited": "bank", "authorized": True,
                                        "layers": json.dumps([{**base_layer, "contour": w_path}])},
                        lambda view: view["layers"][0]["contour"],
                        "$RH/runs/harness/masks/inset/../rim.npz",
                        str(out / "masks" / "inset" / ".." / "rim.npz"),
                    ),
                    (
                        "hold_protect_parent_detour", "hold_static", "mask_sha256", mask_path,
                        lambda: np.savez(mask_path, bits=np.packbits(bits, axis=-1), shape=bits.shape),
                        lambda: np.savez(mask_path, bits=np.packbits(np.roll(bits, 3, axis=2), axis=-1), shape=bits.shape),
                        lambda w_path: {"edited": "bank", "authorized": True,
                                        "layers": [{**base_layer, "protect_pixels": w_path}]},
                        lambda view: view["layers"][0]["protect_pixels"],
                        "$RH/runs/harness/masks/../masks/rim.npz",
                        str(out / "masks" / ".." / "masks" / "rim.npz"),
                    ),
                    (
                        "hold_protect_inset_detour", "hold_static", "mask_sha256", mask_path,
                        lambda: np.savez(mask_path, bits=np.packbits(bits, axis=-1), shape=bits.shape),
                        lambda: np.savez(mask_path, bits=np.packbits(np.roll(bits, 3, axis=2), axis=-1), shape=bits.shape),
                        lambda w_path: {"edited": "bank", "authorized": True,
                                        "layers": [{**base_layer, "protect_pixels": w_path}]},
                        lambda view: view["layers"][0]["protect_pixels"],
                        str(out / "masks" / "inset" / ".." / "rim.npz"),
                        str(out / "masks" / "inset" / ".." / "rim.npz"),
                    ),
                ]

                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    for label, tool_name, pin_key, real_file, write_v1, write_v2, mk_args, get_path, wire_p, exp_p in cases:
                        with self.subTest(detour=label):
                            write_v1()
                            if tool_name == "composite":
                                self.assertTrue(np.array_equal(layertools._cast_of(exp_p, n, h, w), bits))
                            req_args = mk_args(wire_p)
                            sent.clear()
                            prep = json.loads(s.tool_result("tool_call", json.dumps({
                                "name": tool_name, "args": req_args, "dry_run": True,
                            })))
                            self.assertIn("prepared", prep, prep)
                            self.assertEqual(get_path(sent[0][1]), exp_p)
                            key = prep["prepared"]["reuse"]
                            saved = s.video.handles.read(key)
                            self.assertEqual(saved["value"], req_args)
                            self.assertIn(exp_p, saved.get(pin_key, {}))

                            # Normal unchanged read-only and executing reuse
                            sent.clear()
                            ro = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key})))
                            self.assertIs(ro["executed"], False)
                            self.assertEqual(sent, [])
                            ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                            self.assertNotIn("error", ok, ok)
                            self.assertEqual(get_path(sent[0][1]), exp_p)

                            # Replaced bytes stop both read and execution before dispatch
                            write_v2()
                            sent.clear()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                            # Deleted file stops both read and execution before dispatch
                            real_file.unlink()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                    # Deleting the intermediate inset directory also breaks an inset-detour pin
                    np.savez_compressed(cast_path, cast=bits)
                    inset_p = str(out / "layers" / "inset" / ".." / "mist.npz")
                    prep_ins = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "composite",
                        "args": {"original": "bank", "edited": "bay", "take": ["shell"], "cast": [inset_p]},
                        "dry_run": True,
                    })))
                    ins_key = prep_ins["prepared"]["reuse"]
                    (out / "layers" / "inset").rmdir()
                    sent.clear()
                    for req in ({"reuse": ins_key}, {"reuse": ins_key, "args": {}}):
                        self.assertIn("error", json.loads(s.tool_result("tool_call", json.dumps(req))))
                        self.assertEqual(sent, [])
                    (out / "layers" / "inset").mkdir()

                    # Guides mask_*.pt detour pins, non-matching guide name does not
                    g_ok_detour = str(out / "guides" / "inset" / ".." / "mask_01.pt")
                    g_no_detour = str(out / "guides" / "inset" / ".." / "other_01.pt")
                    prep_g1 = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "repair",
                        "args": {"source": "bank", "start": 2, "mask": {"file": g_ok_detour}, "prompt": "p"},
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", prep_g1, prep_g1)
                    self.assertIn(g_ok_detour, s.video.handles.read(prep_g1["prepared"]["reuse"]).get("mask_sha256", {}))
                    prep_g2 = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "repair",
                        "args": {"source": "bank", "start": 2, "mask": {"file": g_no_detour}, "prompt": "p"},
                        "dry_run": True,
                    })))
                    self.assertIn("prepared", prep_g2, prep_g2)
                    self.assertNotIn("mask_sha256", s.video.handles.read(prep_g2["prepared"]["reuse"]))

                    # Negative neighbors: external, subdir, missing intermediate, symlink leaf, symlink detours
                    ext_cast = sess_dir / "ext_detour.npz"
                    np.savez_compressed(ext_cast, cast=bits)
                    sub_cast = out / "layers" / "inset" / "sub.npz"
                    np.savez_compressed(sub_cast, cast=bits)
                    sym_leaf = out / "layers" / "sym_mist.npz"
                    sym_leaf.symlink_to(cast_path)
                    sym_inset = out / "layers" / "sym_inset"
                    sym_inset.symlink_to(out / "layers" / "inset")
                    sym_layers_in = out / "sym_layers"
                    sym_layers_in.symlink_to(out / "layers")
                    sym_layers_out = sess_dir / "sym_layers"
                    sym_layers_out.symlink_to(out / "layers")

                    unpinned_neighbors = (
                        ("external", str(ext_cast)),
                        ("subdir", str(sub_cast)),
                        ("missing_component", str(out / "layers" / "missing_dir" / ".." / "mist.npz")),
                        ("symlink_leaf", str(sym_leaf)),
                        ("symlink_leaf_detour", str(out / "layers" / "inset" / ".." / "sym_mist.npz")),
                        ("symlink_inset_detour", str(sym_inset / ".." / "mist.npz")),
                        ("symlink_in_out", str(sym_layers_in / "mist.npz")),
                        ("symlink_outside_root", str(sym_layers_out / "mist.npz")),
                    )
                    for nlabel, npath in unpinned_neighbors:
                        with self.subTest(unpinned_neighbor=nlabel):
                            res = json.loads(s.tool_result("tool_call", json.dumps({
                                "name": "composite",
                                "args": {"original": "bank", "edited": "bay", "take": ["shell"], "cast": [npath]},
                                "dry_run": True,
                            })))
                            self.assertIn("prepared", res, res)
                            saved = s.video.handles.read(res["prepared"]["reuse"])
                            self.assertNotIn("layer_sha256", saved)

                    # Old unpinned handle with detour path still reads cleanly without migration
                    detour_cast = str(out / "layers" / ".." / "layers" / "mist.npz")
                    old_data = json.dumps({
                        "tool": "composite", "kind": "preview",
                        "value": {"original": "bank", "edited": "bay", "take": ["shell"], "cast": [detour_cast]},
                    }, allow_nan=False).encode()
                    old_key = hashlib.sha256(old_data).hexdigest()[:20]
                    (s.video.handles.directory / f"{old_key}.json").write_bytes(old_data)
                    self.assertEqual(s.video.handles.read(old_key)["tool"], "composite")

    def test_layer_retouch_plate_and_hold_static_masks_expand_pin_and_stop_stale(self):
        import numpy as np
        from PIL import Image
        from freedirector.codecs import viz
        from freedirector.harness import registry

        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            n, h, w = 22, 64, 96
            draft_path = out / "layers" / "ground.mp4"
            viz.write_video(str(draft_path), np.zeros((n, h, w, 3), dtype=np.uint8), crf=0)
            plate_path = out / "layers" / "chalk.png"
            ext_plate = sess_dir / "ext_plate.png"
            Image.new("RGB", (w, h), (20, 30, 40)).save(ext_plate)

            mask_path = out / "masks" / "leaf.npz"
            ext_mask = sess_dir / "ext_leaf.npz"
            deferred_mask = out / "masks" / "deferred_leaf.npz"
            bits = np.zeros((n, h, w), dtype=bool)
            bits[:, 10:20, 12:30] = True
            np.savez(ext_mask, bits=np.packbits(bits, axis=-1), shape=bits.shape)

            rec = {"id": "porch", "canvas": [w, h, n],
                   "job": {"id": "porch", "kind": "import", "path": str(draft_path)}}
            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)), \
                 mock.patch.object(client, "record", side_effect=lambda j: rec if j == "porch" else None):
                s = _file_session(sess_dir)
                sent = []

                def fake_tool(name, args, program, dry, cwd):
                    view = registry.decode_containers(args, registry.TOOLS[name].parameters)
                    sent.append((name, view, dry))
                    if dry:
                        return call(name, args, dry_run=True)
                    return {"dry_run": False, "draft": str(draft_path), "frames": n, "applied": []}

                with mock.patch.object(agent, "call_tool_cli", side_effect=fake_tool):
                    # 1. layer_retouch patches[].plate: abs, $RH alias, and quoted patches with $RH alias
                    plate_alias = "$RH/runs/harness/layers/chalk.png"
                    keys = [[6, 16, 31, 26, 12, 48, 27]]
                    for label, patches_wire in (
                        ("abs", [{"keys": keys, "plate": str(plate_path)}]),
                        ("alias", [{"keys": keys, "plate": plate_alias}]),
                        ("quoted_alias", json.dumps([{"keys": keys, "plate": plate_alias}])),
                    ):
                        with self.subTest(retouch_plate=label):
                            Image.new("RGB", (w, h), (10, 12, 17)).save(plate_path)
                            sent.clear()
                            prep = json.loads(s.tool_result("tool_call", json.dumps({
                                "name": "layer_retouch",
                                "args": {"source": "porch", "draft": str(draft_path), "patches": patches_wire},
                                "dry_run": True,
                            })))
                            self.assertIn("prepared", prep, prep)
                            self.assertEqual(sent[0][1]["patches"][0]["plate"], str(plate_path))
                            key = prep["prepared"]["reuse"]
                            saved = s.video.handles.read(key)
                            self.assertEqual(saved["value"]["patches"], patches_wire)
                            self.assertIn(str(plate_path), saved.get("layer_sha256", {}))

                            sent.clear()
                            ro = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key})))
                            self.assertIs(ro["executed"], False)
                            self.assertEqual(sent, [])
                            ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                            self.assertNotIn("error", ok, ok)
                            self.assertEqual(sent[0][1]["patches"][0]["plate"], str(plate_path))

                            # Mutate and delete managed plate PNG -> stop read and execution
                            Image.new("RGB", (w, h), (68, 74, 54)).save(plate_path)
                            sent.clear()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                            plate_path.unlink()
                            for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                self.assertIn("error", bad)
                                self.assertEqual(sent, [])

                    # External plate stays unpinned; outside plate path in quoted patches stays blocked
                    ext_p = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "layer_retouch",
                        "args": {"source": "porch", "draft": str(draft_path),
                                 "patches": [{"keys": keys, "plate": str(ext_plate)}]},
                        "dry_run": True,
                    })))
                    ext_pkey = ext_p["prepared"]["reuse"]
                    self.assertNotIn(str(ext_plate), s.video.handles.read(ext_pkey).get("layer_sha256", {}))
                    Image.new("RGB", (w, h), (90, 91, 92)).save(ext_plate)
                    self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                        "reuse": ext_pkey, "args": {},
                    }))))

                    sent.clear()
                    bad_plate_out = json.loads(s.tool_result("tool_call", json.dumps({
                        "name": "layer_retouch",
                        "args": {"source": "porch", "draft": str(draft_path),
                                 "patches": json.dumps([{"keys": keys, "plate": "/etc/passwd"}])},
                        "dry_run": True,
                    })))
                    self.assertIn("error", bad_plate_out)
                    self.assertEqual(sent, [])

                    # 2. hold_static layers[].protect_pixels and layers[].contour (binding only)
                    mask_alias = "$RH/runs/harness/masks/leaf.npz"
                    base_layer = {"kind": "prop", "anchor": 8, "box": [0.2, 0.2, 0.65, 0.8], "first": 3, "end": 20}
                    for field in ("protect_pixels", "contour"):
                        for label, layers_wire in (
                            ("abs", [{**base_layer, field: str(mask_path)}]),
                            ("alias", [{**base_layer, field: mask_alias}]),
                            ("quoted_alias", json.dumps([{**base_layer, field: mask_alias}])),
                        ):
                            with self.subTest(hold_static=field, variant=label):
                                np.savez(mask_path, bits=np.packbits(bits, axis=-1), shape=bits.shape)
                                sent.clear()
                                prep = json.loads(s.tool_result("tool_call", json.dumps({
                                    "name": "hold_static",
                                    "args": {"edited": "porch", "authorized": True, "layers": layers_wire},
                                    "dry_run": True,
                                })))
                                self.assertIn("prepared", prep, prep)
                                self.assertEqual(sent[0][1]["layers"][0][field], str(mask_path))
                                key = prep["prepared"]["reuse"]
                                saved = s.video.handles.read(key)
                                self.assertEqual(saved["value"]["layers"], layers_wire)
                                self.assertIn(str(mask_path), saved.get("mask_sha256", {}))

                                sent.clear()
                                ro = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key})))
                                self.assertIs(ro["executed"], False)
                                self.assertEqual(sent, [])
                                ok = json.loads(s.tool_result("tool_call", json.dumps({"reuse": key, "args": {}})))
                                self.assertNotIn("error", ok, ok)
                                self.assertEqual(sent[0][1]["layers"][0][field], str(mask_path))

                                # Mutate and delete managed packed mask -> stop read and execution
                                np.savez(mask_path, bits=np.packbits(np.roll(bits, 3, axis=2), axis=-1),
                                         shape=bits.shape)
                                sent.clear()
                                for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                    bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                    self.assertIn("error", bad)
                                    self.assertEqual(sent, [])

                                mask_path.unlink()
                                for req in ({"reuse": key}, {"reuse": key, "args": {}}):
                                    bad = json.loads(s.tool_result("tool_call", json.dumps(req)))
                                    self.assertIn("error", bad)
                                    self.assertEqual(sent, [])

                        # External and deferred hold_static mask neighbors remain unpinned; outside path blocked
                        ext_h = json.loads(s.tool_result("tool_call", json.dumps({
                            "name": "hold_static",
                            "args": {"edited": "porch", "authorized": True,
                                     "layers": [{**base_layer, field: str(ext_mask)}]},
                            "dry_run": True,
                        })))
                        ext_hkey = ext_h["prepared"]["reuse"]
                        self.assertNotIn("mask_sha256", s.video.handles.read(ext_hkey))
                        np.savez(ext_mask, bits=np.packbits(np.roll(bits, 1, axis=2), axis=-1), shape=bits.shape)
                        self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                            "reuse": ext_hkey, "args": {},
                        }))))

                        def_h = json.loads(s.tool_result("tool_call", json.dumps({
                            "name": "hold_static",
                            "args": {"edited": "porch", "authorized": True,
                                     "layers": [{**base_layer, field: str(deferred_mask)}]},
                            "dry_run": True,
                        })))
                        def_hkey = def_h["prepared"]["reuse"]
                        self.assertNotIn("mask_sha256", s.video.handles.read(def_hkey))
                        np.savez(deferred_mask, bits=np.packbits(bits, axis=-1), shape=bits.shape)
                        self.assertNotIn("error", json.loads(s.tool_result("tool_call", json.dumps({
                            "reuse": def_hkey, "args": {},
                        }))))
                        deferred_mask.unlink()

                        sent.clear()
                        bad_hold_out = json.loads(s.tool_result("tool_call", json.dumps({
                            "name": "hold_static",
                            "args": {"edited": "porch", "authorized": True,
                                     "layers": json.dumps([{**base_layer, field: "/etc/passwd"}])},
                            "dry_run": True,
                        })))
                        self.assertIn("error", bad_hold_out)
                        self.assertEqual(sent, [])

    def test_minimal_toolbox_session_without_expand_reuses_layer_retouch_safely(self):
        import numpy as np
        from freedirector.codecs import viz
        from freedirector.video_agent import Toolbox
        from freedirector.video_agent.workflow import review

        with tempfile.TemporaryDirectory() as tmp:
            home, out, sess_dir = self._env(tmp)
            n, h, w = 22, 64, 96
            draft_path = out / "layers" / "draft_min.mp4"
            wrong_grid = out / "layers" / "wrong_min.mp4"
            mask_path = out / "layers" / "mask_min.npz"
            viz.write_video(str(draft_path), np.zeros((n, h, w, 3), dtype=np.uint8), crf=0)
            viz.write_video(str(wrong_grid), np.zeros((n, 32, 48, 3), dtype=np.uint8), crf=0)
            bits = np.zeros((n, h, w), dtype=bool)
            bits[:, 4:12, 4:12] = True
            np.savez(mask_path, bits=np.packbits(bits, axis=-1), shape=bits.shape)

            rec = {"id": "porch", "canvas": [w, h, n],
                   "job": {"id": "porch", "kind": "import", "path": str(draft_path)}}
            sent = []

            def run_tool(name, args):
                sent.append((name, dict(args)))
                return {"dry_run": bool(args.get("dry_run")), "draft": args.get("draft")}

            minimal_session = types.SimpleNamespace(
                dir=str(sess_dir),
                a=types.SimpleNamespace(dry_run_only=False, finish_edit=True),
                run_tool=run_tool,
            )
            self.assertFalse(hasattr(minimal_session, "expand"))
            box = Toolbox(minimal_session, agent.harness_tools())
            patches = [{"keys": [[6, 16, 31, 26, 12, 48, 27]], "donor": 0}]

            with mock.patch.object(agent, "RH", str(home)), \
                 mock.patch.object(client, "OUT", str(out)), \
                 mock.patch.object(client, "record", side_effect=lambda j: rec if j == "porch" else None), \
                 mock.patch.object(review, "owner_ok", return_value=True):
                for label, draft_wire, mask_wire in (
                    ("abs", str(draft_path), str(mask_path)),
                    ("alias", "$RH/runs/harness/layers/draft_min.mp4", "$RH/runs/harness/layers/mask_min.npz"),
                ):
                    with self.subTest(case=label):
                        key = box.handles.save("layer_retouch", "retouch", {
                            "source": "porch", "draft": draft_wire, "masks": mask_wire,
                        })
                        sent.clear()
                        res = box.call("tool_call", {"reuse": key, "args": {"patches": patches}})
                        self.assertNotIn("error", res, res)
                        self.assertEqual(len(sent), 1)
                        self.assertEqual(sent[0][0], "layer_retouch")

                # Grid mismatch and ownership failure are still rejected before dispatch
                bad_grid_key = box.handles.save("layer_retouch", "retouch", {
                    "source": "porch", "draft": "$RH/runs/harness/layers/wrong_min.mp4",
                    "masks": "$RH/runs/harness/layers/mask_min.npz",
                })
                sent.clear()
                with self.assertRaises(ToolError):
                    box.call("tool_call", {"reuse": bad_grid_key, "args": {"patches": patches}})
                self.assertEqual(sent, [])

                good_key = box.handles.save("layer_retouch", "retouch", {
                    "source": "porch", "draft": "$RH/runs/harness/layers/draft_min.mp4",
                    "masks": "$RH/runs/harness/layers/mask_min.npz",
                })
                with mock.patch.object(review, "owner_ok", return_value=False):
                    sent.clear()
                    with self.assertRaises(ToolError):
                        box.call("tool_call", {"reuse": good_key, "args": {"patches": patches}})
                    self.assertEqual(sent, [])

    def test_relative_managed_output_root_pins_direct_and_detour_tracks(self):
        import hashlib
        import os
        from freedirector.video_agent import Toolbox

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            rel_out = root / "rel_harness"
            abs_out = root / "abs_harness"
            sess_dir = root / "sess"
            for d in (
                rel_out / "masks" / "inset",
                abs_out / "masks" / "inset",
                root / "masks",
                root / "other" / "masks",
                sess_dir / "spans",
            ):
                d.mkdir(parents=True)

            (sess_dir / "spans" / "src.json").write_text(json.dumps({
                "target": "A wooden boat.",
                "timeline": [{"shot": 1, "first": 0, "end": 22}],
            }))
            (sess_dir / "spans" / "child.json").write_text(json.dumps({
                "target": "A wooden boat.",
                "timeline": [{"shot": 1, "first": 0, "end": 22}],
            }))

            v1 = b"measured-track-bytes-v1"
            v2 = b"measured-track-bytes-v2"
            d1 = hashlib.sha256(v1).hexdigest()

            sent = []

            def fake_run_tool(name, args):
                sent.append((name, dict(args)))
                return {"sheet": "sheet.png", "dry_run": args.get("dry_run", False)}

            fake_sess = types.SimpleNamespace(
                dir=str(sess_dir),
                allowed=None,
                a=types.SimpleNamespace(video="input.mp4", dry_run_only=False, keep_images=0),
                run_tool=fake_run_tool,
            )
            box = Toolbox(fake_sess, agent.harness_tools())
            records = {
                "src": {"job": {"id": "src", "kind": "import"}, "canvas": [128, 96, 22]},
                "child": {"job": {"id": "child", "kind": "branch", "source": "src"}, "canvas": [128, 96, 22]},
            }

            prev_cwd = os.getcwd()
            try:
                os.chdir(root)
                cwd_before = os.getcwd()

                positive_cases = (
                    ("rel_direct", "rel_harness", rel_out / "masks" / "direct.npz", "rel_harness/masks/direct.npz"),
                    ("rel_dot", "rel_harness", rel_out / "masks" / "dot.npz", "./rel_harness/masks/dot.npz"),
                    ("rel_inset_detour", "rel_harness", rel_out / "masks" / "detour.npz",
                     "rel_harness/masks/inset/../detour.npz"),
                    ("rel_parent_detour", "rel_harness", rel_out / "masks" / "pdetour.npz",
                     "rel_harness/masks/../masks/pdetour.npz"),
                    ("abs_direct", str(abs_out), abs_out / "masks" / "adirect.npz",
                     str(abs_out / "masks" / "adirect.npz")),
                    ("abs_detour", str(abs_out), abs_out / "masks" / "adetour.npz",
                     str(abs_out / "masks" / "inset" / ".." / "adetour.npz")),
                )

                for label, out_root, real_file, wire_path in positive_cases:
                    with self.subTest(positive=label), \
                         mock.patch.object(client, "OUT", out_root), \
                         mock.patch.object(client, "record", side_effect=lambda j: records.get(j)):
                        real_file.write_bytes(v1)
                        key = box.handles.save_track(
                            {"source": "src", "first": 0, "end": 22, "mask": {"box": [0.1, 0.1, 0.5, 0.5]}},
                            {"tracked_pixels": wire_path},
                        )
                        saved = box.handles.read(key)["value"]
                        self.assertEqual(saved.get("tracked_pixels"), wire_path)
                        self.assertEqual(saved.get("pixel_sha256"), d1)
                        self.assertEqual(box.handles.track_pixels(saved), wire_path)

                        # Unchanged bytes allow check_shift preview and dispatch original path string
                        sent.clear()
                        res = box.call("tool_call", {
                            "recipe": "check_shift",
                            "dry_run": True,
                            "args": {"video": "child", "ref": "src", "track": key, "at": [4, 12]},
                        })
                        self.assertEqual(len(sent), 1, res)
                        self.assertEqual(sent[0][0], "frames")
                        self.assertEqual(sent[0][1]["tracked_pixels"], wire_path)

                        # Changed bytes refuse before dispatch
                        real_file.write_bytes(v2)
                        sent.clear()
                        with self.assertRaisesRegex(ToolError, "tracked_pixels"):
                            box.handles.track_pixels(saved)
                        with self.assertRaisesRegex(ToolError, "tracked_pixels"):
                            box.call("tool_call", {
                                "recipe": "check_shift",
                                "dry_run": True,
                                "args": {"video": "child", "ref": "src", "track": key, "at": [4, 12]},
                            })
                        self.assertEqual(sent, [])

                        # Restored bytes allow lookup and preview again
                        real_file.write_bytes(v1)
                        self.assertEqual(box.handles.track_pixels(saved), wire_path)
                        sent.clear()
                        box.call("tool_call", {
                            "recipe": "check_shift",
                            "dry_run": True,
                            "args": {"video": "child", "ref": "src", "track": key, "at": [4, 12]},
                        })
                        self.assertEqual(len(sent), 1)
                        self.assertEqual(sent[0][1]["tracked_pixels"], wire_path)

                        # Missing file refuses before dispatch
                        real_file.unlink()
                        sent.clear()
                        with self.assertRaisesRegex(ToolError, "tracked_pixels"):
                            box.handles.track_pixels(saved)
                        with self.assertRaisesRegex(ToolError, "tracked_pixels"):
                            box.call("tool_call", {
                                "recipe": "check_shift",
                                "dry_run": True,
                                "args": {"video": "child", "ref": "src", "track": key, "at": [4, 12]},
                            })
                        self.assertEqual(sent, [])

                # Negative neighbors under relative root + absolute-root relative-path rejection
                base_file = rel_out / "masks" / "base.npz"
                base_file.write_bytes(v1)
                (root / "unrelated.npz").write_bytes(v1)
                (root / "masks" / "cwd_mask.npz").write_bytes(v1)
                (root / "other" / "masks" / "other.npz").write_bytes(v1)
                (rel_out / "masks" / "inset" / "sub.npz").write_bytes(v1)
                (abs_out / "masks" / "abs_only.npz").write_bytes(v1)
                (rel_out / "masks" / "sym_leaf.npz").symlink_to(base_file)
                (rel_out / "masks" / "sym_inset").symlink_to(rel_out / "masks" / "inset")
                (root / "sym_harness").symlink_to(rel_out)

                negative_cases = (
                    ("unrelated_cwd_file", "rel_harness", "unrelated.npz"),
                    ("unrelated_cwd_masks", "rel_harness", "masks/cwd_mask.npz"),
                    ("unrelated_other_masks", "rel_harness", "other/masks/other.npz"),
                    ("subdir_inside_masks", "rel_harness", "rel_harness/masks/inset/sub.npz"),
                    ("missing_component", "rel_harness", "rel_harness/masks/missing/../base.npz"),
                    ("symlink_leaf", "rel_harness", "rel_harness/masks/sym_leaf.npz"),
                    ("symlink_detour", "rel_harness", "rel_harness/masks/sym_inset/../base.npz"),
                    ("symlink_root_alias", "rel_harness", "sym_harness/masks/base.npz"),
                    ("abs_root_rejects_rel_path", str(abs_out), "abs_harness/masks/abs_only.npz"),
                )
                for label, out_root, wire_path in negative_cases:
                    with self.subTest(negative=label), \
                         mock.patch.object(client, "OUT", out_root), \
                         mock.patch.object(client, "record", side_effect=lambda j: records.get(j)):
                        key = box.handles.save_track(
                            {"source": "src", "first": 0, "end": 22, "mask": {"box": [0.1, 0.1, 0.5, 0.5]}},
                            {"tracked_pixels": wire_path},
                        )
                        saved = box.handles.read(key)["value"]
                        self.assertNotIn("tracked_pixels", saved)
                        self.assertNotIn("pixel_sha256", saved)
                        sent.clear()
                        with self.assertRaisesRegex(ToolError, "tracked_pixels"):
                            box.call("tool_call", {
                                "recipe": "check_shift",
                                "dry_run": True,
                                "args": {"video": "child", "ref": "src", "track": key, "at": [4, 12]},
                            })
                        self.assertEqual(sent, [])

                self.assertEqual(os.getcwd(), cwd_before)
            finally:
                os.chdir(prev_cwd)


class RawImportAudioParentAndFloweditStrength(unittest.TestCase):
    def test_job_import_checks_audio_from_parent_before_submit(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.mp4"
            clip.write_bytes(b"video-bytes")
            base_spec = {"kind": "import", "path": str(clip), "prompt": "a scene", "frames": 22}

            with mock.patch.object(client, "record", side_effect=lambda j: {"job": {"id": j}} if j == "known_01" else None), \
                 mock.patch.object(client, "status", return_value="unknown"), \
                 mock.patch.object(tools, "_submit", side_effect=AssertionError("must not submit")) as sub:
                # Missing audio_from on non-dry import refused before submit
                with self.assertRaisesRegex(ToolError, r"audio_from missing_01 is unknown"):
                    call("job", {"spec": {**base_spec, "audio_from": "missing_01"}}, dry_run=False)
                # Invalid audio_from type or id refused even on dry_run
                with self.assertRaisesRegex(ToolError, r"audio_from"):
                    call("job", {"spec": {**base_spec, "audio_from": 123}}, dry_run=True)
                with self.assertRaisesRegex(ToolError, r"audio_from"):
                    call("job", {"spec": {**base_spec, "audio_from": "bad/id"}}, dry_run=True)
                self.assertEqual(sub.call_count, 0)

            # Valid neighbors: audio_from=None (dry and non-dry, preserving wire null), omission,
            # dry_run preview with missing parent, known parent, nested & non-import metadata
            with mock.patch.object(client, "record", side_effect=lambda j: {"job": {"id": j}} if j == "known_01" else None), \
                 mock.patch.object(tools, "_submit", return_value={"status": "done", "job": "imp_01"}) as sub:
                for dry in (True, False):
                    checked_null, _ = raw.checked({**base_spec, "audio_from": None}, dry_run=dry)
                    self.assertIn("audio_from", checked_null)
                    self.assertIsNone(checked_null["audio_from"])
                    checked_omit, _ = raw.checked(dict(base_spec), dry_run=dry)
                    self.assertNotIn("audio_from", checked_omit)
                raw.checked({**base_spec, "audio_from": "missing_01"}, dry_run=True)
                call("job", {"spec": {**base_spec, "audio_from": None}}, dry_run=False)
                call("job", {"spec": dict(base_spec)}, dry_run=False)
                call("job", {"spec": {**base_spec, "audio_from": "known_01"}}, dry_run=False)
                call("job", {"spec": {**base_spec, "meta": {"audio_from": "arbitrary/metadata"}}}, dry_run=False)
                call("job", {"spec": {"kind": "generate", "prompt": "a scene", "audio_from": "not/a/job"}}, dry_run=False)
                self.assertEqual(sub.call_count, 5)

    def test_flowedit_checks_strength_before_mask_or_detector_side_effects(self):
        look = {"name": "l1", "kind": "look", "query": "cup", "phrase": "red cup", "time": [0, 1]}
        effect = {"name": "e1", "kind": "effect", "query": "cup", "phrase": "glowing cup", "time": [0, 1],
                  "rgb": [1, 0, 0]}

        with mock.patch.object(tools, "_check_source_step", return_value=None), \
             mock.patch.object(tools, "_which", side_effect=AssertionError("must not call _which")), \
             mock.patch.object(tools, "_object_check", side_effect=AssertionError("must not run detector/overlay")), \
             mock.patch.object(tools, "_resolve", side_effect=AssertionError("must not write mask")), \
             mock.patch.object(tools, "_submit", side_effect=AssertionError("must not submit")):
            with self.assertRaisesRegex(ToolError, r"strength.*rgb"):
                call("flowedit", {"source": "job_01", "edits": [look], "prompt": "a red cup", "strength": 0.5})
            with self.assertRaisesRegex(ToolError, r"strength.*effect"):
                call("flowedit", {"source": "job_01", "edits": [effect], "prompt": "a glowing cup", "strength": 0.5})

        # Valid neighbors: strength=0 without rgb, and strength=0.5 with rgb both proceed to object check & submit
        for edits, strength in (([look], 0), ([{**look, "rgb": [1, 0, 0]}], 0.5)):
            with mock.patch.object(tools, "_check_source_step", return_value=None), \
                 mock.patch.object(tools, "_object_check", return_value=({"box": [0, 0, 1, 1]}, [])) as obj_chk, \
                 mock.patch.object(tools, "_old_words", return_value=[]), \
                 mock.patch.object(tools, "_resolve", return_value={"box": [0, 0, 1, 1]}), \
                 mock.patch.object(tools, "_submit", return_value={"dry_run": True, "job": "b1", "submit": {}}), \
                 mock.patch.object(tools, "_mask_size", return_value={"coverage": 0.1}):
                res = call("flowedit", {"source": "job_01", "edits": edits, "prompt": "a red cup",
                                        "strength": strength}, dry_run=True)
                self.assertEqual(res["job"], "b1")
                self.assertEqual(obj_chk.call_count, 1)


if __name__ == "__main__":
    unittest.main()
