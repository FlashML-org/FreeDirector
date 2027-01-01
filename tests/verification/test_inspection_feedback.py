# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Focused regressions for inspection feedback, duplicate-sheet suppression, and scoped wording."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from freedirector import agent
from freedirector.orchestration.check_limit import CheckBudget
from freedirector.harness.composition import chains
from freedirector.harness import registry, specs
from freedirector.harness.verification import verify
from freedirector.video_agent.workflow import subject
from tests.verification.test_prefinish_review import _make_session, _solid_frames, _verified_export_receipt, _write_mp4


def _save_rgb(path, color, size=(32, 32)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return str(path)


def _save_jpeg(path, color, size=(32, 32)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG", quality=92)
    return str(path)


class CheckBudgetRepeatNudgeTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.s = _make_session(self.root / "sess", self.root / "src.mp4", review_before_finish=True)
        self.addCleanup(self.s.close)
        self.s.jobs = ["c1", "c2"]
        self.limit = CheckBudget()
        self.inspect = [("view_image", None, {"shown": "x.png"})]

    def test_post_candidate_repeat_nudge_fires_once_per_streak_and_resets(self):
        img_a = _save_rgb(self.root / "a.png", (20, 120, 200))
        img_b = _save_rgb(self.root / "b.png", (200, 120, 20))
        self.limit.after(self.s, [("tool_call", "repair", dict(job="c1", status="done"))])

        # Streak 1 on identical image bytes: nudge only at 2nd repeat; distinct near-limit at 4th.
        notes = []
        for _ in range(CheckBudget.REPEATS):
            self.s.images = [img_a]
            notes.append(self.limit.after(self.s, [("view_image", None, {"shown": img_a})]))
        self.assertEqual(notes[0], None)
        self.assertEqual(notes[1], None)
        self.assertEqual(notes[2], CheckBudget.REPEAT_NOTE)
        self.assertNotIn("limit", notes[2])
        self.assertEqual(notes[3], None)
        self.assertIn("limit", notes[4])
        self.assertIsNone(self.limit.reason)

        # New view breaks streak and resets both repeat nudge and near-limit warning.
        self.s.images = [img_b]
        self.assertIsNone(self.limit.after(self.s, [("view_image", None, {"shown": img_b})]))
        self.assertEqual(self.limit.repeats, 0)

        # Streak 2 on img_b fires REPEAT_NOTE again (no global one-shot flag).
        self.s.images = [img_b]
        self.assertIsNone(self.limit.after(self.s, [("view_image", None, {"shown": img_b})]))
        self.s.images = [img_b]
        self.assertEqual(self.limit.after(self.s, [("view_image", None, {"shown": img_b})]), CheckBudget.REPEAT_NOTE)

        # New candidate resets streak and repeat nudge as well.
        self.s.images = []
        self.assertIsNone(self.limit.after(self.s, [("tool_call", "repair", dict(job="c2", status="done"))]))
        self.assertEqual((self.limit.consecutive, self.limit.repeats), (0, 0))
        for expected in (None, None, CheckBudget.REPEAT_NOTE):
            self.s.images = [img_a]
            self.assertEqual(self.limit.after(self.s, [("view_image", None, {"shown": img_a})]), expected)

    def test_explicit_stale_on_non_inspection_textual_help_nudges_warns_and_stops(self):
        self.limit.after(self.s, [("tool_call", "repair", dict(job="c1", status="done"))])
        help_batch = [("edit_recipe", None, {"topics": ["recolor"]})]

        self.assertIsNone(self.limit.after(self.s, help_batch, stale=0))
        self.assertIsNone(self.limit.after(self.s, help_batch, stale=1))
        nudge = self.limit.after(self.s, help_batch, stale=2)
        self.assertEqual(nudge, CheckBudget.REPEAT_NOTE)
        self.assertNotIn("limit", nudge)
        self.assertIsNone(self.limit.after(self.s, help_batch, stale=3))
        warn = self.limit.after(self.s, help_batch, stale=4)
        self.assertIn("limit", warn)
        self.assertIsNone(self.limit.reason)

        # Progress (stale=0) resets the streak so a second textual-help streak nudges again.
        self.assertIsNone(self.limit.after(self.s, help_batch, stale=0))
        self.assertIsNone(self.limit.after(self.s, help_batch, stale=1))
        self.assertEqual(self.limit.after(self.s, help_batch, stale=2), CheckBudget.REPEAT_NOTE)

        # Hard stop at stale == REPEATS.
        self.assertIsNone(self.limit.after(self.s, help_batch, stale=CheckBudget.REPEATS))
        self.assertEqual(self.limit.reason, "repeated_observations")
        self.assertEqual(self.limit.checks, 0)

    def test_no_candidate_repeat_feedback_never_implies_finish_or_creates_limit(self):
        img_a = _save_rgb(self.root / "src_a.png", (10, 90, 30))
        img_b = _save_rgb(self.root / "src_b.png", (90, 10, 30))

        # Image repeats before any candidate exists.
        self.s.images = [img_a]
        self.assertIsNone(self.limit.after(self.s, [("frames", None, {"sheet": img_a})]))
        self.s.images = [img_a]
        self.assertIsNone(self.limit.after(self.s, [("frames", None, {"sheet": img_a})]))
        self.s.images = [img_a]
        note = self.limit.after(self.s, [("frames", None, {"sheet": img_a})])
        self.assertEqual(note, CheckBudget.NO_CANDIDATE_REPEAT_NOTE)
        self.assertNotIn("finish", note.lower())
        self.assertIn("no new evidence", note.lower())

        # Further repeats do NOT trigger a limit or mutate post-candidate counters.
        for _ in range(CheckBudget.REPEATS + 2):
            self.s.images = [img_a]
            self.assertIsNone(self.limit.after(self.s, [("frames", None, {"sheet": img_a})]))
        self.assertEqual((self.limit.checks, self.limit.consecutive, self.limit.repeats), (0, 0, 0))
        self.assertIsNone(self.limit.reason)

        # New view resets pre-candidate repeat streak so a second streak nudges again.
        self.s.images = [img_b]
        self.assertIsNone(self.limit.after(self.s, [("frames", None, {"sheet": img_b})]))
        self.s.images = [img_b]
        self.assertIsNone(self.limit.after(self.s, [("frames", None, {"sheet": img_b})]))
        self.s.images = [img_b]
        self.assertEqual(self.limit.after(self.s, [("frames", None, {"sheet": img_b})]),
                         CheckBudget.NO_CANDIDATE_REPEAT_NOTE)

        # Explicit stale on non-inspection help before any candidate behaves the same way.
        limit2 = CheckBudget()
        help_batch = [("edit_recipe", None, {"topics": []})]
        self.assertIsNone(limit2.after(self.s, help_batch, stale=1))
        self.assertEqual(limit2.after(self.s, help_batch, stale=2), CheckBudget.NO_CANDIDATE_REPEAT_NOTE)
        self.assertIsNone(limit2.after(self.s, help_batch, stale=CheckBudget.REPEATS))
        self.assertIsNone(limit2.reason)
        self.assertEqual((limit2.checks, limit2.consecutive, limit2.repeats), (0, 0, 0))


class InspectionFeedbackSuppressionTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.s = _make_session(self.root / "sess", self.root / "src.mp4", review_before_finish=True)
        self.addCleanup(self.s.close)
        self.s.a.keep_images = None
        self.s.a.keep_recent = None
        self.fb = agent.InspectionFeedback()
        self.messages = [{"role": "user", "content": "opening"}]

    def _turn(self, name, result, images, *, invoked=None, note=None, drop_images=False):
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": "t", "type": "function",
                              "function": {"name": name, "arguments": "{}"}}]})
        self.messages.append({"role": "tool", "tool_call_id": "t", "content": json.dumps(result)})
        self.s.images = list(images)
        return self.fb.deliver(self.s, self.messages, [(name, invoked, result)],
                               note=note, drop_images=drop_images)

    def _batch_turn(self, batch, images, *, note=None, drop_images=False):
        calls = [
            {"id": f"t{i}", "type": "function", "function": {"name": name, "arguments": "{}"}}
            for i, (name, _, _) in enumerate(batch)
        ]
        self.messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        for i, (_, _, result) in enumerate(batch):
            self.messages.append({"role": "tool", "tool_call_id": f"t{i}", "content": json.dumps(result)})
        self.s.images = list(images)
        return self.fb.deliver(self.s, self.messages, batch, note=note, drop_images=drop_images)

    @staticmethod
    def _image_urls(message):
        content = message.get("content")
        if not isinstance(content, list):
            return []
        return [
            (part.get("image_url") or {}).get("url")
            for part in content
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]

    def test_consecutive_identical_bytes_suppressed_different_pixels_kept(self):
        p1 = _save_rgb(self.root / "sheet1.png", (30, 140, 210))
        p2 = _save_rgb(self.root / "sheet2.png", (30, 140, 210))  # Different filename, identical pixels.

        # First view is always attached.
        d1 = self._turn("frames", {"sheet": p1, "indices": [0, 4]}, [p1])
        self.assertEqual(d1["images"], [p1])
        self.assertIsNone(d1["suppressed"])
        self.assertTrue(agent.pictured(self.messages[-1]))

        # Consecutive repeat with identical bytes (even under a different filename) is suppressed.
        d2 = self._turn("frames", {"sheet": p2, "indices": [0, 4]}, [p2], note="Check note.")
        self.assertIsNone(d2["images"])
        self.assertEqual(d2["suppressed"], [p2])
        self.assertFalse(agent.pictured(self.messages[-1]))
        content = self.messages[-1]["content"]
        self.assertIn("Check note.", content)
        self.assertIn(p2, content)
        self.assertIn("earlier view", content)
        self.assertNotIn("reopen", content.replace("instead of reopening", ""))
        self.assertEqual(self.s.images, [])
        self.assertEqual(self.s._image_cache, {})

        # Overwriting the same filename with changed pixels MUST NOT suppress.
        _save_rgb(p2, (210, 40, 30))
        d3 = self._turn("frames", {"sheet": p2, "indices": [1, 5]}, [p2], note="Updated view.")
        self.assertEqual(d3["images"], [p2])
        self.assertIsNone(d3["suppressed"])
        self.assertTrue(agent.pictured(self.messages[-1]))
        self.assertIn("Updated view.", str(self.messages[-1]["content"]))

        # Alternating A -> B -> A keeps A because the series was broken by B.
        d4 = self._turn("view_image", {"shown": p1}, [p1])
        self.assertEqual(d4["images"], [p1])
        self.assertIsNone(d4["suppressed"])
        self.assertTrue(agent.pictured(self.messages[-1]))

    def test_never_suppresses_mixed_siblings_multi_errors_trimming_review_edit_or_rollover(self):
        p1 = _save_rgb(self.root / "s1.png", (50, 180, 90))
        p2 = _save_rgb(self.root / "s2.png", (180, 50, 90))

        # Establish last_jpeg on p1.
        d0 = self._turn("view_image", {"shown": p1}, [p1])
        self.assertEqual(d0["images"], [p1])

        # 1. Mixed batch with non-inspection sibling never suppresses and resets streak.
        self.s.images = [p1]
        dmix = self.fb.deliver(
            self.s, self.messages,
            [("view_image", None, {"shown": p1}), ("edit_recipe", None, {"topics": []})],
        )
        self.assertEqual(dmix["images"], [p1])
        self.assertIsNone(dmix["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)

        # Next pure view_image after non-inspection attaches and re-establishes streak.
        d1 = self._turn("view_image", {"shown": p1}, [p1])
        self.assertEqual(d1["images"], [p1])

        # 2. Multi-image turn never suppresses and resets streak.
        dmulti = self._turn("frames", {"sheet": p1}, [p1, p2])
        self.assertEqual(dmulti["images"], [p1, p2])
        self.assertIsNone(self.fb.last_jpeg)

        # 3. Partial and single-file load errors never suppress and reset streak.
        self._turn("view_image", {"shown": p1}, [p1])
        missing = str(self.root / "missing.png")
        derr = self._turn("view_image", {"shown": p1}, [p1, missing])
        self.assertEqual(derr["images"], [p1, missing])
        self.assertIsNone(self.fb.last_jpeg)
        self._turn("view_image", {"shown": p1}, [p1])
        derr_one = self._turn("view_image", {"shown": missing}, [missing])
        self.assertEqual(derr_one["images"], [missing])
        self.assertIsNone(self.fb.last_jpeg)

        # 4. History trimming / compaction disables suppression.
        self._turn("view_image", {"shown": p1}, [p1])
        self.assertIsNotNone(self.fb.last_jpeg)
        self.s.a.keep_images = 1
        dtrim = self._turn("view_image", {"shown": p1}, [p1])
        self.assertEqual(dtrim["images"], [p1])
        self.assertIsNone(dtrim["suppressed"])
        self.s.a.keep_images = None
        self._turn("view_image", {"shown": p1}, [p1])
        self.assertIsNotNone(self.fb.last_jpeg)
        self.s.a.keep_recent = 4
        dcomp = self._turn("view_image", {"shown": p1}, [p1])
        self.assertEqual(dcomp["images"], [p1])
        self.assertIsNone(dcomp["suppressed"])
        self.s.a.keep_recent = None

        # 5. Selecting / confirmation turn never suppresses.
        self._turn("view_image", {"shown": p1}, [p1])
        self.s.selecting = True
        dsel = self._turn("view_image", {"shown": p1}, [p1])
        self.assertEqual(dsel["images"], [p1])
        self.assertIsNone(dsel["suppressed"])
        self.s.selecting = False

        # 6. Unshown bound review sheet never suppresses and records delivery proof.
        self._turn("view_image", {"shown": p1}, [p1])
        state = self.s._review_state()
        rkey = ("/cand.mp4", "sha_cand")
        sheet_sha = agent._regular_file_sha256(p1)
        state["candidates"][rkey] = {"sheet": p1, "sheet_sha256": sheet_sha, "sheet_status": "attached"}
        self.s._bind_review_sheet(state, p1, rkey, sheet_sha)
        state["shown"].discard(rkey)
        drev = self._turn("view_image", {"shown": p1}, [p1])
        self.assertEqual(drev["images"], [p1])
        self.assertIn(rkey, state["shown"])

        # 7. Edit / rollover reset ensures the next view attaches.
        self._turn("view_image", {"shown": p1}, [p1])
        self.fb.reset()
        dpost = self._turn("view_image", {"shown": p1}, [p1])
        self.assertEqual(dpost["images"], [p1])

        # 8. drop_images clears both queues and resets feedback without attaching.
        self.s._image_cache[p1] = ("data:image/jpeg;base64,abc", None)
        ddrop = self._turn("view_image", {"shown": p1}, [p1], note="Dropping", drop_images=True)
        self.assertIsNone(ddrop["images"])
        self.assertEqual(self.s.images, [])
        self.assertEqual(self.s._image_cache, {})
        self.assertIsNone(self.fb.last_jpeg)
        self.assertIn("Dropping", self.messages[-1]["content"])

    def test_multi_image_batch_attached_once_then_consecutive_repeats_suppressed(self):
        src_a = _save_jpeg(self.root / "src_a.jpg", (25, 110, 210))
        edit_a = _save_jpeg(self.root / "edit_a.jpg", (210, 80, 30))
        src_b = _save_jpeg(self.root / "src_b.jpg", (25, 110, 210))  # Different filenames, same pixels.
        edit_b = _save_jpeg(self.root / "edit_b.jpg", (210, 80, 30))

        pair_a = [("frames", None, {"sheet": src_a}), ("frames", None, {"sheet": edit_a})]
        d1 = self._batch_turn(pair_a, [src_a, edit_a])
        self.assertEqual(d1["images"], [src_a, edit_a])
        self.assertIsNone(d1["suppressed"])
        self.assertTrue(agent.pictured(self.messages[-1]))
        urls1 = self._image_urls(self.messages[-1])
        self.assertEqual(len(urls1), 2)
        self.assertNotEqual(urls1[0], urls1[1])
        self.assertEqual(self.fb.last_jpeg, tuple(urls1))

        # Consecutive identical repeat suppresses with plural notice naming both paths in order.
        d2 = self._batch_turn(pair_a, [src_a, edit_a], note="Repeat pair.")
        self.assertIsNone(d2["images"])
        self.assertEqual(d2["suppressed"], [src_a, edit_a])
        self.assertFalse(agent.pictured(self.messages[-1]))
        content = self.messages[-1]["content"]
        self.assertIn("Repeat pair.", content)
        self.assertIn("Same images already shown", content)
        self.assertIn(f"{src_a}, {edit_a}", content)
        self.assertIn("earlier view", content)
        self.assertIn("reopening them", content)
        self.assertNotIn("reopen", content.replace("instead of reopening", ""))
        self.assertEqual(self.s.images, [])
        self.assertEqual(self.s._image_cache, {})

        # Further consecutive repeats via raw tool_call(invoked="frames") and new filenames suppress too.
        pair_raw = [("tool_call", "frames", {"sheet": src_b}), ("tool_call", "frames", {"sheet": edit_b})]
        for _ in range(3):
            rep = self._batch_turn(pair_raw, [src_b, edit_b])
            self.assertIsNone(rep["images"])
            self.assertEqual(rep["suppressed"], [src_b, edit_b])
            self.assertFalse(agent.pictured(self.messages[-1]))
            self.assertIn(f"{src_b}, {edit_b}", self.messages[-1]["content"])

        total_imgs = sum(len(self._image_urls(m)) for m in self.messages if agent.pictured(m))
        self.assertEqual(total_imgs, 2)

    def test_multi_image_batch_change_reorder_or_missing_history_resends_both(self):
        p1 = _save_jpeg(self.root / "p1.jpg", (25, 110, 210))
        p2 = _save_jpeg(self.root / "p2.jpg", (210, 80, 30))
        p3 = _save_jpeg(self.root / "p3.jpg", (40, 190, 70))

        pair12 = [("frames", None, {"sheet": p1}), ("frames", None, {"sheet": p2})]
        d1 = self._batch_turn(pair12, [p1, p2])
        self.assertEqual(d1["images"], [p1, p2])
        self.assertEqual(len(self._image_urls(self.messages[-1])), 2)

        # Baseline repeat suppresses.
        self.assertEqual(self._batch_turn(pair12, [p1, p2])["suppressed"], [p1, p2])

        # Changing the second image resends BOTH (never suppresses p1 individually).
        pair13 = [("frames", None, {"sheet": p1}), ("frames", None, {"sheet": p3})]
        d_chg = self._batch_turn(pair13, [p1, p3])
        self.assertEqual(d_chg["images"], [p1, p3])
        self.assertIsNone(d_chg["suppressed"])
        self.assertEqual(len(self._image_urls(self.messages[-1])), 2)

        # Overwriting the second image's pixels in place also resends BOTH.
        _save_jpeg(p3, (220, 210, 40))
        d_ovw = self._batch_turn(pair13, [p1, p3])
        self.assertEqual(d_ovw["images"], [p1, p3])
        self.assertIsNone(d_ovw["suppressed"])
        self.assertEqual(len(self._image_urls(self.messages[-1])), 2)

        # Reordering the same pair resends BOTH.
        pair31 = [("frames", None, {"sheet": p3}), ("frames", None, {"sheet": p1})]
        d_ord = self._batch_turn(pair31, [p3, p1])
        self.assertEqual(d_ord["images"], [p3, p1])
        self.assertIsNone(d_ord["suppressed"])
        self.assertEqual(len(self._image_urls(self.messages[-1])), 2)

        # Repeating new order suppresses; switching back to old order resends both (no global dedup).
        self.assertEqual(self._batch_turn(pair31, [p3, p1])["suppressed"], [p3, p1])
        d_back = self._batch_turn(pair13, [p1, p3])
        self.assertEqual(d_back["images"], [p1, p3])
        self.assertIsNone(d_back["suppressed"])
        self.assertEqual(len(self._image_urls(self.messages[-1])), 2)

        # Single-image subset of the prior pair attaches in full rather than suppressing.
        d_one = self._turn("view_image", {"shown": p1}, [p1])
        self.assertEqual(d_one["images"], [p1])
        self.assertIsNone(d_one["suppressed"])

        # Omitting history evidence (one URL or the whole image message) resends BOTH.
        h1 = _save_jpeg(self.root / "h1.jpg", (90, 30, 180))
        h2 = _save_jpeg(self.root / "h2.jpg", (30, 180, 160))
        pair_h = [("frames", None, {"sheet": h1}), ("frames", None, {"sheet": h2})]
        dh1 = self._batch_turn(pair_h, [h1, h2])
        self.assertEqual(dh1["images"], [h1, h2])
        self.messages[-1] = {
            "role": "user",
            "content": [self.messages[-1]["content"][0], self.messages[-1]["content"][1]],
        }
        dh2 = self._batch_turn(pair_h, [h1, h2])
        self.assertEqual(dh2["images"], [h1, h2])
        self.assertIsNone(dh2["suppressed"])
        self.assertEqual(len(self._image_urls(self.messages[-1])), 2)

        self.messages = [{"role": "user", "content": "opening"}]
        dh3 = self._batch_turn(pair_h, [h1, h2])
        self.assertEqual(dh3["images"], [h1, h2])
        self.assertIsNone(dh3["suppressed"])
        self.assertEqual(len(self._image_urls(self.messages[-1])), 2)

    def test_multi_image_batch_never_suppresses_non_inspection_errors_review_or_mismatch(self):
        p1 = _save_jpeg(self.root / "m1.jpg", (25, 110, 210))
        p2 = _save_jpeg(self.root / "m2.jpg", (210, 80, 30))
        pair = [("frames", None, {"sheet": p1}), ("frames", None, {"sheet": p2})]

        # 1. Mixed batch with non-inspection sibling never suppresses and resets last_jpeg.
        self._batch_turn(pair, [p1, p2])
        self.assertIsNotNone(self.fb.last_jpeg)
        dmix = self._batch_turn(pair + [("edit_recipe", None, {"topics": []})], [p1, p2])
        self.assertEqual(dmix["images"], [p1, p2])
        self.assertIsNone(dmix["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)

        self._batch_turn(pair, [p1, p2])
        draw_mix = self._batch_turn(
            [("tool_call", "frames", {"sheet": p1}), ("tool_call", "repair", {"sheet": p2})],
            [p1, p2],
        )
        self.assertEqual(draw_mix["images"], [p1, p2])
        self.assertIsNone(draw_mix["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)

        # 2. Tool error result never suppresses and resets last_jpeg.
        self._batch_turn(pair, [p1, p2])
        dtool_err = self._batch_turn(
            [("frames", None, {"sheet": p1}), ("frames", None, {"sheet": p2, "error": "failed"})],
            [p1, p2],
        )
        self.assertEqual(dtool_err["images"], [p1, p2])
        self.assertIsNone(dtool_err["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)

        # 3. Partial load errors (missing or corrupt image) and extra parts never suppress.
        self._batch_turn(pair, [p1, p2])
        missing = str(self.root / "missing.jpg")
        miss_batch = [("frames", None, {"sheet": p1}), ("frames", None, {"sheet": missing})]
        dmiss1 = self._batch_turn(miss_batch, [p1, missing])
        self.assertEqual(dmiss1["images"], [p1, missing])
        self.assertIsNone(dmiss1["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)
        dmiss2 = self._batch_turn(miss_batch, [p1, missing])
        self.assertEqual(dmiss2["images"], [p1, missing])
        self.assertIsNone(dmiss2["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)

        corrupt = self.root / "corrupt.jpg"
        corrupt.write_bytes(b"not-a-valid-jpeg")
        corrupt_batch = [("frames", None, {"sheet": p1}), ("frames", None, {"sheet": str(corrupt)})]
        self._batch_turn(pair, [p1, p2])
        dcor = self._batch_turn(corrupt_batch, [p1, str(corrupt)])
        self.assertEqual(dcor["images"], [p1, str(corrupt)])
        self.assertIsNone(dcor["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)

        self._batch_turn(pair, [p1, p2])
        real_msg = self.messages[-1]
        self.assertIsNotNone(agent._clean_jpegs(real_msg, 2))
        extra_msg = {"role": "user", "content": [*real_msg["content"], {"type": "text", "text": "extra"}]}
        self.assertIsNone(agent._clean_jpegs(extra_msg, 2))
        self.assertIsNone(agent._clean_jpegs(real_msg, 1))
        self.assertIsNone(agent._clean_jpegs(real_msg, 3))

        # 4. Unshown bound review sheet on the second path passes through and records proof.
        self.assertIsNotNone(self.fb.last_jpeg)
        state = self.s._review_state()
        rkey = ("/cand2.mp4", "sha_cand2")
        sheet_sha = agent._regular_file_sha256(p2)
        state["candidates"][rkey] = {"sheet": p2, "sheet_sha256": sheet_sha, "sheet_status": "attached"}
        self.s._bind_review_sheet(state, p2, rkey, sheet_sha)
        state["shown"].discard(rkey)
        drev = self._batch_turn(pair, [p1, p2])
        self.assertEqual(drev["images"], [p1, p2])
        self.assertIsNone(drev["suppressed"])
        self.assertIn(rkey, state["shown"])
        self.assertIsNone(self.fb.last_jpeg)

        # 5. Single tool emitting multiple images or queued-vs-result order mismatch is excluded.
        self._batch_turn(pair, [p1, p2])
        dsingle_multi = self._batch_turn([("tool_call", "frames", {"sheet": p1})], [p1, p2])
        self.assertEqual(dsingle_multi["images"], [p1, p2])
        self.assertIsNone(dsingle_multi["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)

        self._batch_turn(pair, [p1, p2])
        dorder_mismatch = self._batch_turn(pair, [p2, p1])
        self.assertEqual(dorder_mismatch["images"], [p2, p1])
        self.assertIsNone(dorder_mismatch["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)

        # 6. Trimming, confirmation (selecting), and reset pass through in full.
        self._batch_turn(pair, [p1, p2])
        self.s.a.keep_images = 2
        dtrim = self._batch_turn(pair, [p1, p2])
        self.assertEqual(dtrim["images"], [p1, p2])
        self.assertIsNone(dtrim["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)
        self.s.a.keep_images = None

        self._batch_turn(pair, [p1, p2])
        self.s.selecting = True
        dsel = self._batch_turn(pair, [p1, p2])
        self.assertEqual(dsel["images"], [p1, p2])
        self.assertIsNone(dsel["suppressed"])
        self.assertIsNone(self.fb.last_jpeg)
        self.s.selecting = False

        self._batch_turn(pair, [p1, p2])
        self.fb.reset()
        self.assertIsNone(self.fb.last_jpeg)
        dreset = self._batch_turn(pair, [p1, p2])
        self.assertEqual(dreset["images"], [p1, p2])
        self.assertIsNone(dreset["suppressed"])

    def test_cli_duplicate_suppression_preserves_notes_and_resumes_repeat_accounting(self):
        folder = self.root / "cli_dup"
        brief = self.root / "brief.txt"
        brief.write_text("Turn the gray surface green.")
        runs = self.root / "runs"
        source = _write_mp4(runs / "source.mp4", _solid_frames(6, (50, 50, 50)))
        layer = _write_mp4(runs / "layer0.mp4", _solid_frames(6, (40, 180, 40)))
        out = _write_mp4(runs / "out0.mp4", _solid_frames(6, (40, 180, 40)))
        receipt = _verified_export_receipt(source, out, edited="src", layer_video=layer)
        edited_path = receipt["views"]["edited"]["path"]
        seen_image_counts = []
        seen_last_messages = []
        calls = []

        def fake_tool(name, args, program, *unused):
            if name == "layer_retouch":
                res = dict(draft=args["out"], source="src")
                data = json.loads(Path(program).read_text()) if Path(program).exists() else dict(program=[])
                data["program"].append(dict(tool=name, arguments=args, result=res))
                Path(program).write_text(json.dumps(data))
                return res
            return receipt

        def provider(args, messages, tools):
            idx = len(calls)
            img_parts = sum(
                1 for m in messages if agent.pictured(m)
                for p in m["content"] if p.get("type") == "image_url"
            )
            seen_image_counts.append(img_parts)
            seen_last_messages.append(messages[-1])

            def mk(action, **values):
                return dict(id=f"{idx}_{action}", type="function",
                            function=dict(name=action, arguments=json.dumps(values)))

            if idx == 0:
                retouch = dict(source="src", draft=source, out=layer,
                               patches=[dict(frame=2, keys=[[0, 4, 4, 40, 4, 40, 40], [4, 4, 4, 40, 4, 40, 40]])])
                batch = [mk("tool_call", name="layer_retouch", args=retouch),
                         mk("export_video", edited="src", layer_video=layer, start=0, frames=6)]
            elif idx <= 3:
                sheet = next(json.loads(m["content"]) for m in messages if m["role"] == "tool"
                             and m["tool_call_id"] == "0_export_video")["sheet"]
                batch = [mk("view_image", path=sheet)]
            else:
                batch = [mk("finish", final_run=edited_path, report="Verified green surface")]
            calls.append(batch)
            return {"choices": [{"message": {"role": "assistant", "tool_calls": batch}}]}

        with (
            patch.object(agent, "complete", side_effect=provider),
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(self.root)),
            patch.object(agent, "RH", str(self.root)),
            patch.object(agent, "call_tool_cli", fake_tool),
            patch.object(agent.Session, "final_check", return_value={"checked": True}),
        ):
            agent.main([
                str(folder), str(brief), "--video", source, "--finish-edit",
                "--max-turns", "10", "--model", "mock", "--base-url", "http://localhost:1122/v1",
            ])

        # Turn 0: source sheet (1). Turn 1: +export sheet (2). Turn 2: +first view_image (3).
        # Turn 3 & 4: duplicate view_image suppressed, image count stays at 3!
        self.assertEqual(seen_image_counts[:5], [1, 2, 3, 3, 3])
        # Turn 4 received BOTH CheckBudget.REPEAT_NOTE and the duplicate-sheet text.
        self.assertIn(CheckBudget.REPEAT_NOTE, str(seen_last_messages[4]["content"]))
        self.assertIn("Same image already shown", str(seen_last_messages[4]["content"]))

        # Verify resumed() restores CheckBudget repeat accounting from suppressed_images transcript rows.
        transcript = folder / "transcript.jsonl"
        rows = [json.loads(line) for line in transcript.read_text().splitlines() if line.strip()]
        self.assertTrue(any("suppressed_images" in r for r in rows if r["role"] == "user"))
        # Replay up to before the final finish turn to verify repeats == 2.
        prefix = self.root / "prefix.jsonl"
        cut = next(i for i, r in enumerate(rows) if r["role"] == "assistant" and r.get("turn") == 4)
        prefix.write_text("".join(json.dumps(r) + "\n" for r in rows[:cut]))
        with (
            patch.dict(os.environ, FREEDIRECTOR_HOME=str(self.root)),
            patch.object(agent, "RH", str(self.root)),
        ):
            rs = _make_session(self.root / "resume_sess", source, review_before_finish=True)
            self.addCleanup(rs.close)
            rchecks = CheckBudget()
            agent.resumed(prefix, [{"role": "user", "content": "opening"}], rs, rchecks)
        self.assertEqual(rchecks.repeats, 2)


class ChainsVerifyAndWordingTest(unittest.TestCase):
    def test_scope_repaired_warnings_scopes_draft_coverage_and_preserves_other_warnings(self):
        draft_warn = (
            "estimated 65% of the hole has no matched background fill under this camera method "
            "(a coverage estimate, not visual proof that no frame shows it): filled by blur here, or "
            "drawn in remove_by_layers; inspect the draft, compare another camera mode, or retouch "
            "where clean same-shot pixels exist"
        )
        other_warn = "camera travel exceeded threshold"
        original = [draft_warn, other_warn]

        scoped = chains._scope_repaired_warnings(original)
        # Original nested list is NOT mutated in place.
        self.assertEqual(original[0], draft_warn)
        self.assertEqual(scoped[1], other_warn)
        self.assertIn("estimated 65% of the hole has no matched background fill", scoped[0])
        self.assertIn("Pre-repair", scoped[0])
        self.assertIn("first", scoped[0])
        self.assertIn("not a current unfilled hole", scoped[0])
        self.assertIn("Generated repair was applied", scoped[0])
        self.assertIn("not a claim of visual success", scoped[0])

    def test_check_place_rule_wording_and_math(self):
        pairs = [("a0", "b0"), ("a1", "b1")]
        # still_there, new_thing, swapped, empty, blurred, clean (2 moments each)
        smear = [0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.9, 0.95, 0.85, 0.8, 0.1, 0.1]
        judge = lambda rows: smear

        # Generated fill (filled=False): blur requires BOTH p >= 0.5 AND local sharpness < 0.5.
        sharp_ok = verify.check_place(judge, "cat", pairs, sharp=0.8, filled=False)
        sharp_low = verify.check_place(judge, "cat", pairs, sharp=0.3, filled=False)
        self.assertFalse(sharp_ok["blurred"])
        self.assertTrue(sharp_ok["met"])
        self.assertTrue(sharp_low["blurred"])
        self.assertFalse(sharp_low["met"])
        self.assertIn("local check only (not final quality approval)", sharp_ok["rule"])
        self.assertIn("both p >= 0.5 and local sharpness < 0.5", sharp_ok["rule"])

        # Draft fill (filled=True): blur requires p >= 0.5 alone even if sharp >= 0.5.
        filled_res = verify.check_place(judge, "cat", pairs, sharp=0.8, filled=True)
        self.assertTrue(filled_res["blurred"])
        self.assertFalse(filled_res["met"])
        self.assertIn("local check only (not final quality approval)", filled_res["rule"])
        self.assertIn("p >= 0.5 alone for filled=True", filled_res["rule"])

    def test_wording_finish_tool_playbook_and_subject_hint(self):
        tools = agent.own_tools([])
        finish = next(t for t in tools if t["function"]["name"] == "finish")
        self.assertNotIn("none if nothing made is kept", finish["function"]["description"])
        self.assertIn("omit final_run only when no edited result is required", finish["function"]["description"])

        req_tools = agent._with_finish_desc(tools, required=True)
        req_finish = next(t for t in req_tools if t["function"]["name"] == "finish")
        self.assertEqual(req_finish["function"]["description"], agent.FINISH_DESC_REQUIRED)
        self.assertNotIn("omit final_run", req_finish["function"]["description"])

        opt_tools = agent._with_finish_desc(tools, required=False)
        opt_finish = next(t for t in opt_tools if t["function"]["name"] == "finish")
        self.assertEqual(opt_finish["function"]["description"], agent.FINISH_DESC_OPTIONAL)

        playbook = (Path(subject.__file__).parents[1] / "playbook.md").read_text()
        self.assertIn("without re-exporting", playbook)
        self.assertIn("different view, time or crop", playbook)
        self.assertIn("without re-exporting", subject.HINT)
        self.assertIn("local check (not visual approval)", subject.HINT)
        self.assertIn("Only if continuing on an accepted take", subject.HINT)

    def test_frames_spec_documents_scale_bounds_and_preserves_schema(self):
        plain = next(s for s in specs() if s["name"] == "frames")
        openai = next(s["function"] for s in specs("openai", named=True) if s["function"]["name"] == "frames")
        for spec in (plain, openai):
            desc = spec["description"]
            self.assertIn("0.05 to 2 inclusive (maximum 2)", desc)
            self.assertIn("tighter fractional crop, not a larger scale", desc)
            self.assertIn("indices (24 fps grid)", desc)
            self.assertIn("A grid wraps long sheets", desc)

            scale = spec["parameters"]["properties"]["scale"]
            self.assertEqual(scale["type"], "number")
            self.assertEqual(scale["minimum"], 0.05)
            self.assertEqual(scale["maximum"], 2)
            self.assertIn("default 1 with a crop, else 0.5", scale["description"])
            self.assertIn("0.05 to 2 inclusive (maximum 2)", scale["description"])
            self.assertIn("tighter fractional crop, not a larger scale", scale["description"])

        scale_schema = plain["parameters"]["properties"]["scale"]
        self.assertEqual(registry.validate(0.05, scale_schema), [])
        self.assertEqual(registry.validate(2, scale_schema), [])
        self.assertTrue(registry.validate(2.5, scale_schema))
        self.assertTrue(registry.validate(0.04, scale_schema))


if __name__ == "__main__":
    unittest.main()
