# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector doctor's checks and report: the model pieces' files, PyPI's triton over triton-rocm, the text form
(no GPU needed).

    python -m unittest tests.runtime.test_doctor
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from freedirector.runtime import doctor


class Checks(unittest.TestCase):
    def test_hidden_gpus_do_not_trigger_probes_or_create_a_home(self):
        torch = mock.Mock()
        torch.cuda.is_available.side_effect = AssertionError("GPU probe")
        with tempfile.TemporaryDirectory() as root:
            home = Path(root) / "new" / "home"
            report = doctor.Report()
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), \
                    mock.patch.dict(sys.modules, {"torch": torch}), \
                    mock.patch.object(doctor.paths, "HOME", str(home)):
                doctor.check_home(report)
                self.assertIsNone(doctor.check_gpus(report))
            self.assertFalse(home.parent.exists())
            self.assertFalse(report.ok)
            checks = {c["check"]: c for c in report.checks}
            self.assertTrue(checks["FREEDIRECTOR_HOME"]["ok"])
            self.assertFalse(checks["GPUs"]["ok"])

    def test_missing_shards(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "transformer"
            model.mkdir()
            index = model / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"a": "1.safetensors", "b": "2.safetensors"}}))
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), ["transformer weights"])
            (model / "1.safetensors").touch()
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), ["transformer weights"])
            (model / "1.safetensors").write_bytes(b"x")
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), ["transformer shards"])
            (model / "2.safetensors").touch()
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), ["transformer shards"])
            (model / "2.safetensors").write_bytes(b"x")
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), [])
            index.write_text("{")
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), [f"readable {index.name}"])

    def test_unindexed_mixed_empty_weights_fail(self):
        with tempfile.TemporaryDirectory() as root:
            adapters = Path(root) / "adapters"
            adapters.mkdir()
            (adapters / "a.safetensors").write_bytes(b"x")
            (adapters / "b.safetensors").touch()
            self.assertEqual(doctor._missing_weights(root, ["adapters"]), ["adapters weights"])
            (adapters / "b.safetensors").write_bytes(b"y")
            self.assertEqual(doctor._missing_weights(root, ["adapters"]), [])
            nested = adapters / "nested"
            nested.mkdir()
            (nested / "c.safetensors").touch()
            self.assertEqual(doctor._missing_weights(root, ["adapters"]), ["adapters weights"])

    def test_nested_index_shards(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "transformer"
            sub = model / "sub"
            sub.mkdir(parents=True)
            index = sub / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"a": "1.safetensors", "b": "2.safetensors"}}))
            (sub / "1.safetensors").write_bytes(b"x")
            # A file at the component root does not satisfy a shard relative to sub/.
            (model / "2.safetensors").write_bytes(b"x")
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), ["transformer shards"])
            (sub / "2.safetensors").touch()
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), ["transformer shards"])
            (sub / "2.safetensors").write_bytes(b"x")
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), [])
            (model / "stray.safetensors").touch()
            self.assertEqual(doctor._missing_weights(root, ["transformer"]), ["transformer weights"])

    def test_zero_byte_required_file_fails_has_and_piece(self):
        with tempfile.TemporaryDirectory() as d:
            needed = ("frame_preview_decoder.py", "frame_preview_decoder.safetensors")
            (Path(d) / "frame_preview_decoder.py").write_bytes(b"# decoder\n")
            (Path(d) / "frame_preview_decoder.safetensors").touch()
            self.assertEqual(doctor._has(d, *needed), ["frame_preview_decoder.safetensors"])
            r = doctor.Report()
            self.assertFalse(doctor._piece(r, "preview decoder", "FREEDIRECTOR_PREVIEW_DECODER", d,
                                           needed, "the preview decoder"))
            self.assertIn("missing frame_preview_decoder.safetensors", r.checks[0]["detail"])
            (Path(d) / "frame_preview_decoder.safetensors").write_bytes(b"weights")
            self.assertEqual(doctor._has(d, *needed), [])
            r = doctor.Report()
            self.assertTrue(doctor._piece(r, "preview decoder", "FREEDIRECTOR_PREVIEW_DECODER", d,
                                          needed, "the preview decoder"))

    def test_piece(self):
        with tempfile.TemporaryDirectory() as d:
            r = doctor.Report()
            self.assertFalse(doctor._piece(r, "text encoder", "FREEDIRECTOR_TEXT_ENCODER", d,
                                           ("processor/", "text_encoder/config.json"), "the encoder"))
            self.assertIn("missing processor/, text_encoder/config.json", r.checks[0]["detail"])
            self.assertIn("set FREEDIRECTOR_TEXT_ENCODER", r.checks[0]["fix"])
            os.makedirs(os.path.join(d, "processor"))
            os.makedirs(os.path.join(d, "text_encoder"))
            with open(os.path.join(d, "text_encoder", "config.json"), "wb") as f:
                f.write(b"\0" * (3 << 20))
            r = doctor.Report()
            self.assertTrue(doctor._piece(r, "text encoder", "FREEDIRECTOR_TEXT_ENCODER", d,
                                          ("processor/", "text_encoder/config.json"), "the encoder"))
            self.assertEqual(r.checks[0]["detail"], f"{d} (3.0 MiB)")
            self.assertNotIn("fix", r.checks[0])
            r = doctor.Report()
            doctor._piece(r, "x", "FREEDIRECTOR_X", os.path.join(d, "absent"), ("a",), "x")
            self.assertIn("missing the directory", r.checks[0]["detail"])

    def test_the_segmenter_in_use_is_checked(self):
        checks = {}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(doctor.paths, "SAM3", d):
            for value in ("sam3", "sam2.1"):
                with mock.patch.object(doctor.ENV.SEGMENTER, "value", value):
                    r = doctor.Report()
                    doctor.check_models(r)
                checks[value] = {c["check"]: c for c in r.checks}
        sam31 = checks["sam3"]["SAM 3.1"]
        self.assertFalse(sam31["ok"])
        self.assertIn("sam3.1_multiplex.pt", sam31["detail"])
        self.assertIn("FREEDIRECTOR_SEGMENTER=sam2.1", sam31["fix"])
        self.assertNotIn(doctor.SAM21, checks["sam3"])
        self.assertNotIn("SAM 3.1", checks["sam2.1"])
        if doctor.DETECTOR in checks["sam2.1"]:                  # listed when huggingface_hub is installed
            self.assertIn(doctor.SAM21, checks["sam2.1"])

    def test_triton_over_triton_rocm(self):
        versions = {"triton": "3.9.0", "triton-rocm": "3.7.1"}
        with mock.patch.object(doctor, "_version", versions.get):
            r = doctor.Report()
            doctor.check_triton(r)
        self.assertFalse(r.ok)
        self.assertIn("--no-deps", r.checks[0]["fix"])
        self.assertIn("triton-rocm==3.7.1", r.checks[0]["fix"])
        for alone in ({"triton-rocm": "3.7.1"}, {"triton": "3.9.0"}):
            with mock.patch.object(doctor, "_version", alone.get):
                r = doctor.Report()
                doctor.check_triton(r)
            self.assertEqual(r.checks, [])

    def test_text(self):
        report = {"freedirector": "0.1.0", "ok": False, "running": [], "up_would_start": None,
                  "checks": [{"check": "python", "ok": True, "required": True, "detail": "3.12.3"},
                             {"check": "font", "ok": False, "required": False, "detail": "Pillow's own font"},
                             {"check": "flashlib", "ok": False, "required": True, "detail": "not installed",
                              "fix": "pip install --no-deps flashlib==0.4.0"}],
                  "settings": {"FREEDIRECTOR_HOME": {"value": "/x", "from": "FREEDIRECTOR_HOME"},
                               "FREEDIRECTOR_GPUS": {"value": "every visible GPU", "from": "default"}}}
        text = doctor._text(report)
        self.assertIn("  warn  font: Pillow's own font", text)
        self.assertIn("  FAIL  flashlib: not installed\n        fix: pip install --no-deps flashlib==0.4.0", text)
        self.assertIn("FREEDIRECTOR_HOME = /x   (from FREEDIRECTOR_HOME)", text)
        self.assertIn("FREEDIRECTOR_GPUS = every visible GPU\n", text)
        self.assertTrue(text.endswith("Some required checks fail: see the fixes above."))


if __name__ == "__main__":
    unittest.main()
