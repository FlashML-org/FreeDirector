# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Tests for including the original generated take strip in selection.fresh."""
import base64
import copy
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from freedirector import agent
from freedirector.orchestration import selection
from freedirector.orchestration.check_limit import CheckBudget
from freedirector.harness import client
from freedirector.video_agent.session import takes
from tests.verification.test_generated_take_review import _make_job, _take_session, _write_mp4
from tests.verification.test_prefinish_review import _make_session, _solid_frames


def _decode_data_url(url):
    prefix = "data:image/jpeg;base64,"
    if not url.startswith(prefix):
        raise AssertionError(f"unexpected data URL prefix: {url[:40]!r}")
    raw = base64.b64decode(url[len(prefix):])
    with Image.open(BytesIO(raw)) as img:
        return img.convert("RGB")


def _sample_panels(img):
    panels = img.width // 288
    return [img.getpixel((288 * i + 144, 81)) for i in range(panels)]


def _multi_frame_source(n=8, h=64, w=96):
    """Distinct solid frame colors at review_frames(8) == [0, 3, 6, 7]."""
    arr = np.full((n, h, w, 3), 120, dtype=np.uint8)
    arr[0] = (30, 50, 220)    # blue
    arr[3] = (30, 210, 210)   # cyan
    arr[6] = (220, 210, 30)   # yellow
    arr[7] = (210, 40, 210)   # magenta
    return arr


def _tree_snapshot(root):
    return sorted(
        (str(p.relative_to(root)), p.stat().st_size if p.is_file() else -1)
        for p in Path(root).rglob("*")
        if not p.is_symlink()
    )


class SelectionSourceTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.jobs_dir = self.root / "runs" / "jobs"
        self.out_dir = self.root / "runs" / "harness"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for p in (
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(self.root)),
            patch.object(agent, "RH", str(self.root)),
            patch.object(client, "JOBS", str(self.jobs_dir)),
            patch.object(client, "OUT", str(self.out_dir)),
        ):
            p.start()
            self.addCleanup(p.stop)

        self.src_frames = _multi_frame_source(8)
        self.red_frames = _solid_frames(8, (220, 40, 40))
        self.green_frames = _solid_frames(8, (40, 210, 50))
        self.orange_frames = _solid_frames(8, (230, 140, 20))

        self.gen_vid = _make_job(self.jobs_dir, "gen0", self.src_frames, kind="generate")
        self.b1_vid = _make_job(self.jobs_dir, "b1", self.red_frames, kind="branch", source="gen0")
        self.b2_vid = _make_job(self.jobs_dir, "b2", self.green_frames, kind="branch", source="gen0")
        self.b3_vid = _make_job(self.jobs_dir, "b3", self.orange_frames, kind="branch", source="gen0")
        self.imp_vid = _make_job(self.jobs_dir, "imp0", self.src_frames, kind="import")

    def _checks_for(self, *targets):
        checks = CheckBudget()
        checks.candidates = list(targets)
        return checks

    def _opening(self, brief="Make the scene green."):
        return [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": brief},
        ]

    def test_generated_take_includes_single_labelled_source_before_multiple_options_with_distinct_pixels(self):
        sess_dir = self.root / "sess_multi"
        s = _take_session(str(sess_dir), "gen0", jobs=["b1", "b2", "b3"])
        self.assertEqual(s.video.planner.origin, "generated")
        checks = self._checks_for("b1", "b2", "b3")
        checks.evidence["b1"] = (False, 0.25)
        checks.evidence["b2"] = (True, 0.91)

        opening = self._opening("Match the requested color edit.")
        opening_before = copy.deepcopy(opening)
        candidates_before = list(checks.candidates)
        evidence_before = dict(checks.evidence)
        jobs_before = list(s.jobs)
        made_before = set(s.made)
        exported_before = set(s.exported)
        images_before = list(s.images)
        allowed_before = set(s.allowed)
        offered_before = dict(s.offered)
        files_before = _tree_snapshot(self.root)

        messages = selection.fresh(opening, s, checks, "inspection_budget")

        # No mutation of inputs, state, permissions, or filesystem.
        self.assertEqual(opening, opening_before)
        self.assertEqual(checks.candidates, candidates_before)
        self.assertEqual(checks.evidence, evidence_before)
        self.assertEqual(s.jobs, jobs_before)
        self.assertEqual(s.made, made_before)
        self.assertEqual(s.exported, exported_before)
        self.assertEqual(s.images, images_before)
        self.assertEqual(s.allowed, allowed_before)
        self.assertEqual(s.offered, offered_before)
        self.assertEqual(_tree_snapshot(self.root), files_before)
        self.assertFalse(checks.accepts("finish", {"final_run": "gen0", "report": "source"}))

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0], opening[0])
        parts = messages[1]["content"]
        self.assertIsInstance(parts, list)

        # Existing opening and selection-only prompt text stay intact.
        self.assertEqual(parts[0], {"type": "text", "text": "Match the requested color edit."})
        self.assertEqual(parts[1], {
            "type": "text",
            "text": (
                "Selection only (inspection_budget). No more editing. Compare the options below with the "
                "original request and source, including motion, background continuity, edges, contacts and "
                "the ending. Checks are local evidence only. Even if all options have defects, call finish "
                "with the best listed final_run exactly as given (one finish per reply), and confirm after "
                "an export comparison if asked. Report remaining defects. Do not invent another path."
            ),
        })

        # Exactly one labelled source image strip placed before all candidate entries.
        image_indices = [i for i, p in enumerate(parts) if p.get("type") == "image_url"]
        option_indices = [
            i for i, p in enumerate(parts)
            if p.get("type") == "text" and p["text"].startswith('{"final_run"')
        ]
        self.assertEqual(len(image_indices), 4)
        self.assertEqual(len(option_indices), 3)
        self.assertEqual(
            [json.loads(parts[i]["text"])["final_run"] for i in option_indices],
            ["b1", "b2", "b3"],
        )

        # Source label and image immediately precede the first candidate.
        source_label_idx, source_img_idx = 2, 3
        self.assertEqual(image_indices[0], source_img_idx)
        self.assertLess(source_img_idx, option_indices[0])
        self.assertEqual(option_indices[0], 4)
        label = parts[source_label_idx]
        self.assertEqual(label["type"], "text")
        self.assertIn("original", label["text"].lower())
        self.assertIn("source", label["text"].lower())
        self.assertNotIn("final_run", label["text"])
        self.assertFalse(label["text"].startswith("{"))

        # Verify actual distinct source and candidate pixels, sampling, and sizing.
        expected_cols = len(takes.review_frames(8))
        self.assertEqual(expected_cols, 4)

        src_img = _decode_data_url(parts[source_img_idx]["image_url"]["url"])
        self.assertEqual(src_img.size, (288 * expected_cols, 162))
        p0, p1, p2, p3 = _sample_panels(src_img)
        # Frame 0: blue, frame 3: cyan, frame 6: yellow, frame 7: magenta.
        self.assertGreater(p0[2], p0[0] + 100)
        self.assertGreater(p0[2], p0[1] + 100)
        self.assertGreater(p1[1], p1[0] + 100)
        self.assertGreater(p1[2], p1[0] + 100)
        self.assertGreater(p2[0], p2[2] + 100)
        self.assertGreater(p2[1], p2[2] + 100)
        self.assertGreater(p3[0], p3[1] + 100)
        self.assertGreater(p3[2], p3[1] + 100)

        # Candidate strips share the same sizing and show their own distinct pixels.
        cand_imgs = {}
        for opt_idx in option_indices:
            info = json.loads(parts[opt_idx]["text"])
            self.assertTrue(info["preview"])
            img = _decode_data_url(parts[opt_idx + 1]["image_url"]["url"])
            self.assertEqual(img.size, src_img.size)
            cand_imgs[info["final_run"]] = _sample_panels(img)[0]

        red, green, orange = cand_imgs["b1"], cand_imgs["b2"], cand_imgs["b3"]
        self.assertGreater(red[0], red[1] + 100)
        self.assertGreater(red[0], red[2] + 100)
        self.assertGreater(green[1], green[0] + 100)
        self.assertGreater(green[1], green[2] + 100)
        self.assertGreater(orange[0], 180)
        self.assertGreater(orange[1], 90)
        self.assertLess(orange[2], 70)
        # Source panel 0 (blue) is distinct from all candidate colors.
        self.assertNotEqual(p0, red)
        self.assertNotEqual(p0, green)
        self.assertNotEqual(p0, orange)

    def test_generated_take_cli_rollover_exposes_source_before_options(self):
        folder = self.root / "cli_gen"
        brief = self.root / "brief.txt"
        brief.write_text("Turn the clip green relative to the blue source.")
        calls = []
        selection_parts = []

        def fake_tool(name, args, *unused):
            self.assertEqual(name, "branch")
            job_id = "b1" if args.get("prompt") == "red" else "b2"
            return {"job": job_id, "kind": "branch", "status": "done", "files": ["video.mp4", "record.json"]}

        def tool(action, **values):
            return {
                "id": f"{len(calls)}_{action}",
                "type": "function",
                "function": {"name": action, "arguments": json.dumps(values)},
            }

        done_plan = {"steps": [{"step": "render options", "status": "done", "result": "b1, b2"}]}

        def provider(args, messages, tools):
            idx = len(calls)
            if idx == 0:
                self.assertEqual(len(messages), 2)
                parts = messages[1]["content"]
                self.assertIsInstance(parts, list)
                texts = [p["text"] for p in parts if p.get("type") == "text"]
                self.assertTrue(any("Turn the clip green relative to the blue source." in t for t in texts))
                imgs = [p for p in parts if p.get("type") == "image_url"]
                self.assertEqual(len(imgs), 1)
                src_p0 = _sample_panels(_decode_data_url(imgs[0]["image_url"]["url"]))[0]
                self.assertGreater(src_p0[2], src_p0[0] + 100)
                self.assertGreater(src_p0[2], src_p0[1])
                batch = [
                    tool("plan", **done_plan),
                    tool("tool_call", name="branch", args={"source": "gen0", "prompt": "red"}),
                ]
            elif idx == 1:
                batch = [tool("tool_call", name="branch", args={"source": "gen0", "prompt": "green"})]
            elif idx == 2:
                batch = [tool("tool_call", name="frames", args={"video": "b1"})]
                calls.append(batch)
                return {"choices": [{"finish_reason": "length",
                                     "message": {"role": "assistant", "tool_calls": batch}}]}
            elif idx == 3:
                self.assertEqual([t["function"]["name"] for t in tools], ["finish"])
                self.assertEqual(len(messages), 2)
                parts = messages[1]["content"]
                selection_parts.extend(parts)
                img_idx = [i for i, p in enumerate(parts) if p.get("type") == "image_url"]
                opt_idx = [i for i, p in enumerate(parts) if p.get("type") == "text"
                           and p["text"].startswith('{"final_run"')]
                self.assertEqual(len(img_idx), 3)
                self.assertEqual([json.loads(parts[i]["text"])["final_run"] for i in opt_idx], ["b1", "b2"])
                self.assertLess(img_idx[0], opt_idx[0])
                src_p0 = _sample_panels(_decode_data_url(parts[img_idx[0]]["image_url"]["url"]))[0]
                self.assertGreater(src_p0[2], src_p0[0] + 100)
                greens = {}
                for oi in opt_idx:
                    target = json.loads(parts[oi]["text"])["final_run"]
                    greens[target] = _sample_panels(_decode_data_url(parts[oi + 1]["image_url"]["url"]))[0][1]
                self.assertGreater(greens["b2"], greens["b1"])
                batch = [tool("finish", final_run=max(greens, key=greens.get), report="Selected green edit")]
            else:
                batch = [tool("finish", final_run="b2", report="Confirmed green edit")]
            calls.append(batch)
            return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

        with (
            patch.object(agent, "complete", side_effect=provider),
            patch.object(agent, "call_tool_cli", side_effect=fake_tool),
            patch.object(agent.Session, "final_check", return_value={"checked": True}),
        ):
            agent.main([
                str(folder), str(brief), "--take", "gen0", "--finish-edit",
                "--max-turns", "6", "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        self.assertTrue(selection_parts)
        outcome = json.loads((folder / "outcome.json").read_text())
        self.assertEqual(outcome["final_run"], "b2")
        self.assertEqual(outcome["renders"], ["b1", "b2"])

    def test_does_not_duplicate_existing_source_overview(self):
        sess_dir = self.root / "sess_existing_overview"
        s = _take_session(str(sess_dir), "gen0", jobs=["b1", "b2"])
        checks = self._checks_for("b1", "b2")
        existing_url = "data:image/jpeg;base64,EXISTINGOVERVIEW"
        opening = [
            {"role": "system", "content": "system prompt"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Brief text"},
                    {"type": "image_url", "image_url": {"url": existing_url}},
                ],
            },
        ]

        messages = selection.fresh(opening, s, checks, "inspection_budget")
        parts = messages[1]["content"]
        urls = [p["image_url"]["url"] for p in parts if p.get("type") == "image_url"]
        self.assertEqual(len(urls), 3)
        self.assertEqual(urls[0], existing_url)
        # No added source label between the selection text and first candidate.
        text_parts = [p["text"] for p in parts if p.get("type") == "text"]
        self.assertEqual(len(text_parts), 4)
        self.assertTrue(text_parts[2].startswith('{"final_run": "b1"'))
        self.assertTrue(text_parts[3].startswith('{"final_run": "b2"'))

    def test_unsafe_missing_broken_and_linked_source_do_not_break_candidate_previews(self):
        outside_mp4 = _write_mp4(self.root / "outside.mp4", _solid_frames(8, (20, 20, 240)))
        outside_dir = self.root / "outside_job"
        outside_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.gen_vid, outside_dir / "video.mp4")

        cases = (
            "missing_video",
            "missing_dir",
            "broken_mp4",
            "empty_mp4",
            "symlink_video",
            "symlink_job_dir",
            "traversal_take",
            "dir_as_video",
        )
        for case in cases:
            with self.subTest(case=case):
                # Restore a fresh gen0 job before creating the session so origin == "generated".
                gen_dir = self.jobs_dir / "gen0"
                if gen_dir.is_symlink():
                    gen_dir.unlink()
                elif gen_dir.exists():
                    shutil.rmtree(gen_dir)
                _make_job(self.jobs_dir, "gen0", self.src_frames, kind="generate")
                link_dir = self.jobs_dir / "gen_link"
                if link_dir.is_symlink() or link_dir.exists():
                    link_dir.unlink()

                s = _take_session(str(self.root / f"sess_{case}"), "gen0", jobs=["b1", "b2"])
                self.assertEqual(s.video.planner.origin, "generated")
                checks = self._checks_for("b1", "b2")
                video_path = gen_dir / "video.mp4"

                if case == "missing_video":
                    video_path.unlink()
                elif case == "missing_dir":
                    shutil.rmtree(gen_dir)
                elif case == "broken_mp4":
                    video_path.write_bytes(b"corrupt non-mp4 bytes")
                elif case == "empty_mp4":
                    video_path.write_bytes(b"")
                elif case == "symlink_video":
                    video_path.unlink()
                    os.symlink(outside_mp4, video_path)
                elif case == "symlink_job_dir":
                    os.symlink(outside_dir, link_dir)
                    s.a.take = "gen_link"
                elif case == "traversal_take":
                    s.a.take = "../outside_job"
                elif case == "dir_as_video":
                    video_path.unlink()
                    video_path.mkdir()

                messages = selection.fresh(self._opening("Edit."), s, checks, "inspection_budget")
                parts = messages[1]["content"]
                # No source label or image inserted; first candidate immediately follows selection text.
                self.assertEqual(parts[0]["text"], "Edit.")
                self.assertTrue(parts[1]["text"].startswith("Selection only (inspection_budget)."))
                self.assertTrue(parts[2]["text"].startswith('{"final_run": "b1"'))

                # Both valid candidates still render with distinct red and green pixels.
                image_parts = [p for p in parts if p.get("type") == "image_url"]
                self.assertEqual(len(image_parts), 2)
                b1_rgb = _sample_panels(_decode_data_url(parts[3]["image_url"]["url"]))[0]
                b2_rgb = _sample_panels(_decode_data_url(parts[5]["image_url"]["url"]))[0]
                self.assertGreater(b1_rgb[0], b1_rgb[1] + 100)
                self.assertGreater(b2_rgb[1], b2_rgb[0] + 100)

    def test_negative_controls_unchanged(self):
        # 1. Disabled images (--keep-images 0): no images and no source label.
        with self.subTest(control="disabled_images"):
            s = _take_session(str(self.root / "sess_noimg"), "gen0", keep_images=0, jobs=["b1", "b2"])
            checks = self._checks_for("b1", "b2")
            messages = selection.fresh(self._opening("Brief."), s, checks, "inspection_budget")
            parts = messages[1]["content"]
            self.assertFalse(any(p.get("type") == "image_url" for p in parts))
            self.assertEqual(len(parts), 4)
            self.assertEqual(parts[0]["text"], "Brief.")
            self.assertTrue(parts[1]["text"].startswith("Selection only (inspection_budget)."))
            self.assertEqual(json.loads(parts[2]["text"]), {"final_run": "b1", "local_check": None, "preview": False})
            self.assertEqual(json.loads(parts[3]["text"]), {"final_run": "b2", "local_check": None, "preview": False})

        # 2. No-candidate restart: text-only restart message, no source image or label.
        with self.subTest(control="no_candidates"):
            s = _take_session(str(self.root / "sess_empty"), "gen0", jobs=[])
            checks = CheckBudget()
            messages = selection.fresh(self._opening("Brief."), s, checks, "length")
            self.assertEqual(len(messages), 2)
            self.assertIsInstance(messages[1]["content"], str)
            self.assertIn("Brief.", messages[1]["content"])
            self.assertIn("Fresh editing session. There is no deliverable edit yet.", messages[1]["content"])
            self.assertNotIn("Original source", messages[1]["content"])

        # 3. File session (--video): unchanged with overview and even with text-only opening.
        with self.subTest(control="file_session"):
            src_file = _write_mp4(self.root / "file_src.mp4", self.src_frames)
            out_file = _write_mp4(self.root / "file_out.mp4", self.green_frames)
            s = _make_session(self.root / "sess_file", src_file, review_before_finish=True, made=[out_file])
            s.exported.add(out_file)
            checks = self._checks_for(out_file)

            messages_text = selection.fresh(self._opening("Brief."), s, checks, "inspection_budget")
            parts_text = messages_text[1]["content"]
            self.assertEqual(len([p for p in parts_text if p.get("type") == "image_url"]), 1)
            self.assertTrue(parts_text[2]["text"].startswith('{"final_run"'))

            overview_url = "data:image/jpeg;base64,FILEOVERVIEW"
            opening_img = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [
                    {"type": "text", "text": "Brief."},
                    {"type": "image_url", "image_url": {"url": overview_url}},
                ]},
            ]
            messages_img = selection.fresh(opening_img, s, checks, "inspection_budget")
            urls = [p["image_url"]["url"] for p in messages_img[1]["content"] if p.get("type") == "image_url"]
            self.assertEqual(len(urls), 2)
            self.assertEqual(urls[0], overview_url)

        # 4. Imported take (--take imp0): origin is imported, not generated.
        with self.subTest(control="imported_take"):
            s = _take_session(str(self.root / "sess_imp"), "imp0", jobs=["b1"])
            self.assertEqual(s.video.planner.origin, "imported")
            checks = self._checks_for("b1")
            messages = selection.fresh(self._opening("Brief."), s, checks, "inspection_budget")
            parts = messages[1]["content"]
            self.assertEqual(len([p for p in parts if p.get("type") == "image_url"]), 1)
            self.assertTrue(parts[2]["text"].startswith('{"final_run": "b1"'))

        # 5. Direct mode on generated take: no added source strip.
        with self.subTest(control="direct_mode"):
            s = _take_session(str(self.root / "sess_direct"), "gen0", direct=True, jobs=["b1"])
            checks = self._checks_for("b1")
            messages = selection.fresh(self._opening("Brief."), s, checks, "inspection_budget")
            parts = messages[1]["content"]
            self.assertEqual(len([p for p in parts if p.get("type") == "image_url"]), 1)
            self.assertTrue(parts[2]["text"].startswith('{"final_run": "b1"'))


if __name__ == "__main__":
    unittest.main()
