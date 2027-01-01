# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Tests for `freedirector setup`, chat config resolution, and model path registration (no GPU or network needed).

    python -m unittest tests.runtime.test_setup
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

from freedirector import cli
from freedirector.runtime import doctor, env, paths, setup


class SetupTests(unittest.TestCase):
    def test_build_plan_default_sam3_sam21_and_pose_only(self):
        sam3 = setup.build_plan(segmenter="sam3")
        self.assertEqual(
            [s["id"] for s in sam3["steps"]],
            [
                "flashlib",
                "vdn-code",
                "vdn-diffusers",
                "vdn-weights",
                "text-encoder",
                "preview-decoder",
                "detector",
                "sam3-code",
                "sam3-site",
                "sam3-weights",
            ],
        )

        sam21 = setup.build_plan(segmenter="sam2.1", pose=True, skip_packages=True)
        self.assertEqual(
            [s["id"] for s in sam21["steps"]],
            [
                "vdn-code",
                "vdn-weights",
                "text-encoder",
                "preview-decoder",
                "detector",
                "sam21-weights",
                "pose",
            ],
        )

        code_only = setup.build_plan(segmenter="sam2.1", skip_weights=True)
        self.assertEqual([s["id"] for s in code_only["steps"]], ["flashlib", "vdn-code", "vdn-diffusers"])

        pose_only = setup.build_plan(segmenter="sam3", pose_only=True)
        self.assertEqual([s["id"] for s in pose_only["steps"]], ["pose"])
        self.assertTrue(pose_only["pose_only"])

    def test_cli_setup_dry_run_and_flag_validation(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["setup", "--dry-run", "--json", "--segmenter", "sam2.1"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["segmenter"], "sam2.1")
        self.assertIn("sam21-weights", [s["id"] for s in payload["steps"]])
        self.assertIn("setup", cli.HELP)

        # --json without --dry-run is rejected with argparse exit code 2.
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            setup.main(["--json"])
        self.assertEqual(stop.exception.code, 2)

        # --pose-only with --skip-weights is rejected.
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            setup.main(["--pose-only", "--skip-weights"])
        self.assertEqual(stop.exception.code, 2)

    def test_download_verified_checks_sha256(self):
        payload = b"preview-decoder-bytes"
        good_sha = hashlib.sha256(payload).hexdigest()

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.close()

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "file.bin"
            with mock.patch.object(setup.urllib.request, "urlopen", lambda url, timeout=120: FakeResponse(payload)):
                setup._download_verified("https://example.invalid/file.bin", dest, good_sha)
            self.assertEqual(dest.read_bytes(), payload)

            # Already verified file is skipped without re-downloading.
            with mock.patch.object(setup.urllib.request, "urlopen", side_effect=AssertionError("unexpected fetch")):
                setup._download_verified("https://example.invalid/file.bin", dest, good_sha)

            # Corrupted download fails cleanly without writing destination.
            bad_dest = Path(tmp) / "bad.bin"
            with mock.patch.object(setup.urllib.request, "urlopen", lambda url, timeout=120: FakeResponse(payload)):
                with self.assertRaises(setup.SetupError):
                    setup._download_verified("https://example.invalid/bad.bin", bad_dest, "0" * 64)
            self.assertFalse(bad_dest.exists())

    def test_custom_vdn_override_refuses_wrong_destination_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            vdn = Path(tmp) / "vdn"
            custom_h3 = Path(tmp) / "mounted-h3"
            with mock.patch.object(paths, "VDN", str(vdn)), \
                    mock.patch.object(paths, "H3_BASE", str(custom_h3)), \
                    mock.patch.object(paths, "CKPT_8STEP", str(vdn / "ckpts" / "stage-dmd-step-250")):
                with self.assertRaises(setup.SetupError) as err:
                    setup._validate_vdn_targets(h3_ok=False, ckpt_ok=True)
                self.assertIn("FREEDIRECTOR_H3_BASE", str(err.exception))

    def test_execute_runs_verify_in_fresh_subprocess_and_skips_partial_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            pose_dir = Path(tmp) / "pose"
            pose_dir.mkdir()
            (pose_dir / "end2end.onnx").write_bytes(b"onnx")
            plan = {
                "home": tmp,
                "models": tmp,
                "segmenter": "sam2.1",
                "pose": True,
                "pose_only": True,
                "skip_packages": True,
                "skip_weights": False,
                "steps": [{"id": "pose", "title": "pose", "target": str(pose_dir / "end2end.onnx")}],
            }
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append((cmd, kwargs.get("env", {})))
                return mock.Mock(returncode=0)

            with mock.patch.object(paths, "POSE", str(pose_dir)), \
                    mock.patch.object(setup.subprocess, "run", side_effect=fake_run), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = setup.execute(plan, verify=True)
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], [sys.executable, "-m", "freedirector.cli", "doctor"])
            self.assertEqual(calls[0][1]["FREEDIRECTOR_SEGMENTER"], "sam2.1")
            self.assertEqual(calls[0][1]["FREEDIRECTOR_HOME"], tmp)

            # Partial setup modes (--pose-only, --skip-packages, --skip-weights) skip full doctor verification.
            for argv in (["--pose-only"], ["--skip-packages"], ["--skip-weights"]):
                with mock.patch.object(setup, "execute", return_value=0) as fake_exec:
                    self.assertEqual(setup.main(argv), 0)
                self.assertFalse(fake_exec.call_args.kwargs["verify"])

    def test_sam3_site_ready_requires_pinned_metadata_and_module_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            # Empty directories alone must NOT pass.
            for _, _, mod_name in setup.SAM3_SITE_SPECS:
                (site / mod_name).mkdir(exist_ok=True)
            self.assertFalse(setup._sam3_site_ready(site))

            # Module __init__.py files without pinned dist-info metadata must NOT pass.
            for _, _, mod_name in setup.SAM3_SITE_SPECS:
                (site / mod_name / "__init__.py").write_text("", encoding="utf-8")
            self.assertFalse(setup._sam3_site_ready(site))

            # Wrong version in dist-info must NOT pass.
            for dist_name, ver, _ in setup.SAM3_SITE_SPECS:
                dist_info = site / f"{dist_name}-0.0.0.dist-info"
                dist_info.mkdir()
                (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: 0.0.0\n",
                                                    encoding="utf-8")
            self.assertFalse(setup._sam3_site_ready(site))

            # Exact pinned versions + real module files pass.
            for dist_name, ver, _ in setup.SAM3_SITE_SPECS:
                old = site / f"{dist_name}-0.0.0.dist-info"
                for child in old.iterdir():
                    child.unlink()
                old.rmdir()
                dist_info = site / f"{dist_name}-{ver}.dist-info"
                dist_info.mkdir()
                (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {ver}\n",
                                                    encoding="utf-8")
            self.assertTrue(setup._sam3_site_ready(site))

    def test_sam3_package_and_checkpoint_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "sam3"
            (pkg / "model").mkdir(parents=True)
            for fname in ("sam3_base_predictor.py", "sam3_multiplex_tracking.py"):
                (pkg / "model" / fname).write_text("# FreeDirector compatibility for SAM 3.1\n", encoding="utf-8")
            # Missing model_builder.py must fail even when patches exist.
            self.assertFalse(doctor.sam3_package_ready(pkg))
            (pkg / "model_builder.py").write_text("def other(): pass\n", encoding="utf-8")
            self.assertFalse(doctor.sam3_package_ready(pkg))
            (pkg / "model_builder.py").write_text("def build_sam3_multiplex_video_predictor(): pass\n",
                                                  encoding="utf-8")
            self.assertTrue(doctor.sam3_package_ready(pkg))

            # Empty ZIP archive must fail checkpoint validation.
            empty_zip = Path(tmp) / "empty.pt"
            with zipfile.ZipFile(empty_zip, "w"):
                pass
            self.assertFalse(doctor.sam3_checkpoint_ready(empty_zip, min_bytes=1))

            # PyTorch-structured zip with data.pkl + data/ tensor storage passes.
            valid_pt = Path(tmp) / "sam3.1_multiplex.pt"
            with zipfile.ZipFile(valid_pt, "w") as zf:
                zf.writestr("archive/data.pkl", b"pickle")
                zf.writestr("archive/data/0", b"weights")
            self.assertTrue(doctor.sam3_checkpoint_ready(valid_pt, min_bytes=1))
            self.assertFalse(doctor.sam3_checkpoint_ready(valid_pt))  # fails real 100 MiB floor

    def test_install_sam3_site_guards_unmanaged_dirs_and_rolls_back_on_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            unmanaged = Path(tmp) / "unmanaged"
            (unmanaged / "bin").mkdir(parents=True)
            (unmanaged / "bin" / "user-script").write_text("#!/bin/sh\n", encoding="utf-8")
            with self.assertRaises(setup.SetupError):
                setup._install_sam3_site(unmanaged)
            self.assertTrue((unmanaged / "bin" / "user-script").is_file())

            managed = Path(tmp) / "sam3-site"
            managed.mkdir()
            (managed / setup.SAM3_SITE_MARKER).write_text("managed\n", encoding="utf-8")
            (managed / "timm").mkdir()

            def populate_staged(cmd, **kwargs):
                staged = Path(cmd[cmd.index("--target") + 1])
                for dist_name, ver, mod_name in setup.SAM3_SITE_SPECS:
                    (staged / mod_name).mkdir(exist_ok=True)
                    (staged / mod_name / "__init__.py").write_text("", encoding="utf-8")
                    di = staged / f"{dist_name}-{ver}.dist-info"
                    di.mkdir()
                    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {ver}\n",
                                                 encoding="utf-8")

            real_replace = os.replace
            calls = []

            def interrupt_on_second_replace(src, dst):
                calls.append((src, dst))
                if len(calls) == 2:
                    raise KeyboardInterrupt("simulated interrupt")
                return real_replace(src, dst)

            with mock.patch.object(setup, "_pip_install_cmd", return_value=["pip", "install"]), \
                    mock.patch.object(setup, "_run", side_effect=populate_staged), \
                    mock.patch.object(setup.os, "replace", side_effect=interrupt_on_second_replace):
                with self.assertRaises(KeyboardInterrupt):
                    setup._install_sam3_site(managed)
            # Original managed directory must be restored intact after interrupted swap.
            self.assertTrue((managed / setup.SAM3_SITE_MARKER).is_file())
            self.assertTrue((managed / "timm").is_dir())

    def test_register_sys_path_places_vdn_and_sam3_code_ahead_of_site_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            vdn = Path(tmp) / "vdn"
            sam3_code = Path(tmp) / "sam3-code"
            sam3_site = Path(tmp) / "sam3-site"
            (vdn / "src").mkdir(parents=True)
            (sam3_code / "sam3").mkdir(parents=True)
            sam3_site.mkdir(parents=True)

            # Even if sam3_code was already later in sys.path, register_sys_path promotes it ahead of site-packages.
            fake_path = ["/usr/lib/site-packages", str(sam3_code)]
            with mock.patch.object(paths, "VDN", str(vdn)), \
                    mock.patch.object(paths, "SAM3_CODE", str(sam3_code)), \
                    mock.patch.object(paths, "SAM3_SITE", str(sam3_site)), \
                    mock.patch.object(sys, "path", fake_path):
                paths.register_sys_path()
                paths.register_sys_path()  # idempotent

            self.assertEqual(fake_path, [str(vdn), str(sam3_code), "/usr/lib/site-packages", str(sam3_site)])

    def test_parse_diffusers_base_commit_accepts_upstream_header_and_bare_sha(self):
        self.assertEqual(
            setup._parse_diffusers_base_commit("upstream base: 3a2f35d (huggingface/diffusers main, 2026-08-12)\n"),
            "3a2f35d",
        )
        self.assertEqual(setup._parse_diffusers_base_commit("  # comment\n3a2f35d1234\n"), "3a2f35d1234")
        with self.assertRaises(setup.SetupError):
            setup._parse_diffusers_base_commit("not a commit header")

    def test_resolve_chat_config_matches_host_and_preserves_explicit_empty_key(self):
        base = {
            "FREEDIRECTOR_CHAT_BASE_URL": "https://proxy.example/v1/",
            "FREEDIRECTOR_CHAT_MODEL": "m-env",
            "FREEDIRECTOR_CHAT_API_KEY_ENV": "PROXY_KEY",
        }
        with mock.patch.dict(os.environ, base, clear=True):
            self.assertEqual(env.resolve_chat_config(), ("m-env", "https://proxy.example/v1/", "PROXY_KEY"))
            self.assertEqual(
                env.resolve_chat_config(base_url="https://proxy.example/v1"),
                ("m-env", "https://proxy.example/v1", "PROXY_KEY"),
            )
            self.assertEqual(
                env.resolve_chat_config(base_url="http://127.0.0.1:8000/v1"),
                ("m-env", "http://127.0.0.1:8000/v1", None),
            )
            self.assertEqual(
                env.resolve_chat_config(api_key_env=""),
                ("m-env", "https://proxy.example/v1/", ""),
            )


if __name__ == "__main__":
    unittest.main()
