# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Focused synthetic tests for recoverable input and image presentation failures in freedirector.agent.

    python -m unittest tests.delivery.test_image_recovery
"""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import types
import unittest
from unittest import mock
import zlib

import numpy as np
from PIL import Image

from freedirector import agent
from freedirector.video_agent import Video

LOCAL = "http://localhost:8000/v1"


def _img_bytes(fmt="PNG", size=(16, 16), color=(200, 40, 20), **save_kw):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt, **save_kw)
    return buf.getvalue()


def _bomb_png_bytes(width=20000, height=20000):
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")


def _decode_url(url):
    assert url.startswith("data:image/jpeg;base64,"), url[:40]
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as im:
        return im.convert("RGB")


def _turn(*calls):
    msg = {"role": "assistant", "content": ""}
    if calls:
        msg["tool_calls"] = [
            {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(calls)
        ]
    return {"choices": [{"message": msg, "finish_reason": "tool_calls" if calls else "stop"}]}


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = self._tmp.name
        self.folder = os.path.join(self.home, "agents", "sess")
        os.makedirs(self.folder, exist_ok=True)
        os.makedirs(os.path.join(self.home, "runs", "jobs", "take1"), exist_ok=True)
        Path(self.home, "runs", "jobs", "take1", "record.json").write_text("{}")
        self.request = os.path.join(self.home, "request.md")
        Path(self.request).write_text("Inspect the mask overlay and report.\n")
        patch = mock.patch.object(agent, "RH", self.home)
        patch.start()
        self.addCleanup(patch.stop)

    def _session(self, **overrides):
        cfg = dict(session=self.folder, dry_run_only=False, prompt_file="", look_prompt_file="",
                   docs=agent.DOCS, keep_images=None)
        cfg.update(overrides)
        return agent.Session(types.SimpleNamespace(**cfg))

    def _write(self, name, data):
        p = os.path.join(self.folder, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        Path(p).write_bytes(data)
        return p

    def _png(self, name, color=(200, 40, 20), size=(16, 16)):
        return self._write(name, _img_bytes("PNG", size=size, color=color))

    def _npz(self, name="mask.npz"):
        p = os.path.join(self.folder, name)
        np.savez(p, mask=np.zeros((4, 4), dtype=np.uint8))
        return p

    def _video(self, refs):
        s = self._session()
        v = object.__new__(Video)
        v.session, v.folder, v.refs, v.clips = s, Path(self.folder), refs, []
        v.path = Path(self.folder) / "input" / "source.mp4"
        v.info = {"width": 64, "height": 64, "frames": 24, "fps": 24, "audio": False, "survey": []}
        v.names, v.controls, v.planner = set(), set(), types.SimpleNamespace(hint=lambda _: "")
        return s, v

    def _run_main(self, responder, *options, tool_stub=None, folder=None):
        folder = folder or self.folder
        os.makedirs(folder, exist_ok=True)
        sent = []

        def complete(a, messages, tools):
            snap = json.loads(json.dumps(messages))
            sent.append((snap, [t["function"]["name"] for t in tools]))
            return responder(len(sent) - 1, snap, tools)

        fake_tool = tool_stub or (lambda name, *_: {"unchecked": "stub"} if name == "check_final" else {"ok": True})
        with mock.patch.object(agent, "complete", complete), mock.patch.object(agent, "call_tool_cli", fake_tool), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                agent.main([folder, self.request, "--model", "stub-model", "--base-url", LOCAL,
                            "--take", "take1", *options])
            except SystemExit as e:
                if str(e) != "stopped":
                    raise
                return sent, None, []
        outcome = json.loads(Path(folder, "outcome.json").read_text())
        transcript = [json.loads(line) for line in Path(folder, "transcript.jsonl").read_text().splitlines() if line]
        return sent, outcome, transcript


class ViewImageValidation(_Base):
    def test_rejects_non_image_empty_renamed_truncated_corrupt_and_bomb(self):
        s = self._session()
        self._npz("mask.npz")
        self._write("not_an_image.jpg", b"plain text disguised as jpeg")
        self._write("empty.png", b"")
        buf = io.BytesIO()
        Image.fromarray(np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3), "RGB").save(buf, format="PNG")
        png = buf.getvalue()
        bad_idat = bytearray(png)
        bad_idat[png.index(b"IDAT") + 12] ^= 0xFF
        self._write("trunc.png", png[: len(png) // 2])
        self._write("corrupt.png", bytes(bad_idat))
        jpg = _img_bytes("JPEG", size=(32, 32), color=(30, 120, 210), quality=90)
        self._write("trunc.jpg", jpg[: len(jpg) // 2])
        self._write("bomb.png", _bomb_png_bytes())

        for rel in ("mask.npz", "not_an_image.jpg", "empty.png", "trunc.png", "corrupt.png", "trunc.jpg", "bomb.png"):
            with self.subTest(path=rel):
                res = json.loads(s.tool_result("view_image", json.dumps({"path": rel})))
                self.assertIn("error", res)
                self.assertNotIn("shown", res)
                self.assertIn(rel, res["error"])
                self.assertEqual(s.images, [])

    def test_valid_and_renamed_pngs_preserve_encoded_bytes_and_order(self):
        s = self._session()
        raw = _img_bytes("PNG", size=(20, 12), color=(10, 220, 30))
        normal, renamed, no_ext = (self._write(n, raw) for n in ("valid.png", "payload.bin", "opaque"))
        ref = Image.open(io.BytesIO(raw)).convert("RGB")
        ref.thumbnail((agent.MAX_IMAGE, agent.MAX_IMAGE))
        buf = io.BytesIO()
        ref.save(buf, "JPEG", quality=92)
        expected_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

        for rel, full in (("valid.png", normal), ("payload.bin", renamed), ("opaque", no_ext)):
            self.assertEqual(s.run_tool("view_image", {"path": rel}), {"shown": full})
        msg = s.image_message()
        self.assertEqual((s.images, [p["type"] for p in msg["content"]]), ([], ["text", "image_url", "image_url", "image_url"]))
        self.assertEqual(msg["content"][0]["text"], f"The images from your last tool calls, in order: {normal}, {renamed}, {no_ext}")
        self.assertTrue(all(p["image_url"]["url"] == expected_url for p in msg["content"][1:]))
        self.assertEqual(_decode_url(msg["content"][2]["image_url"]["url"]).size, (20, 12))

    def test_missing_dir_outside_invalid_unreadable_and_disabled(self):
        s = self._session()
        self.assertIn("file not found", s.run_tool("view_image", {"path": "missing.png"})["error"])
        os.makedirs(os.path.join(self.folder, "subdir"), exist_ok=True)
        self.assertIn("directory", s.run_tool("view_image", {"path": "subdir"})["error"])
        outside = os.path.join(self.home, "programs", "secret.png")
        os.makedirs(os.path.dirname(outside), exist_ok=True)
        Image.new("RGB", (8, 8), "blue").save(outside)
        self.assertEqual(s.run_tool("view_image", {"path": outside}),
                         {"error": "only image files in your folder, $RH/takes and $RH/runs can be shown"})
        for bad in ("", "bad\x00.png", None, 123):
            self.assertIn("error", s.run_tool("view_image", {"path": bad}))
        if os.geteuid() != 0:
            locked = self._png("locked.png")
            os.chmod(locked, 0)
            self.addCleanup(lambda: os.path.exists(locked) and os.chmod(locked, 0o600))
            self.assertIn("permission denied", s.run_tool("view_image", {"path": "locked.png"})["error"])
        self.assertEqual(s.images, [])

        disabled = self._session(keep_images=0)
        good = self._png("good.png")
        missing = os.path.join(self.folder, "missing.npz")
        with mock.patch.object(Image, "open", side_effect=AssertionError("must not open when disabled")):
            self.assertIn("disabled", disabled.run_tool("view_image", {"path": "good.png"})["error"])
            disabled.images = [good, missing, good]
            msg = disabled.image_message()
        self.assertEqual((disabled.images, agent.pictured(msg)), ([], False))
        self.assertEqual(msg["content"], f"Local images saved, image input disabled. {good}, {missing}")

    def test_per_turn_cache_and_mixed_explicit_order(self):
        s = self._session()
        a = self._png("a.png", color=(250, 10, 10))
        b = self._png("b.png", color=(10, 10, 250))
        bad = self._npz("bad.npz")

        with mock.patch.object(Image, "open", wraps=Image.open) as opened:
            self.assertEqual(s.run_tool("view_image", {"path": "a.png"}), {"shown": a})
            self.assertIn("error", s.run_tool("view_image", {"path": "bad.npz"}))
            self.assertEqual(s.run_tool("view_image", {"path": "b.png"}), {"shown": b})
            self.assertEqual(s.run_tool("view_image", {"path": "a.png"}), {"shown": a})
            msg = s.image_message()
            self.assertEqual(([c.args[0] for c in opened.call_args_list], s._image_cache), ([a, bad, b], {}))
            # Next turn re-opens fresh (cache is per-turn only) and supports invalid before valid.
            self.assertIn("error", s.run_tool("view_image", {"path": "bad.npz"}))
            self.assertEqual(s.run_tool("view_image", {"path": "b.png"}), {"shown": b})
            msg2 = s.image_message()
            self.assertEqual([c.args[0] for c in opened.call_args_list], [a, bad, b, bad, b])

        self.assertEqual(msg["content"][0]["text"], f"The images from your last tool calls, in order: {a}, {b}")
        self.assertGreater(_decode_url(msg["content"][1]["image_url"]["url"]).getpixel((8, 8))[0], 150)
        self.assertGreater(_decode_url(msg["content"][2]["image_url"]["url"]).getpixel((8, 8))[2], 150)
        self.assertEqual(msg2["content"][0]["text"], f"The images from your last tool calls, in order: {b}")

        # Corrupting or removing a queued file between view_image and image_message invalidates the cache.
        self.assertEqual(s.run_tool("view_image", {"path": "a.png"}), {"shown": a})
        Path(a).write_bytes(b"corrupted-after-queue")
        self.assertIn("not a recognized image format", s.image_message()["content"])
        self.assertEqual(s.run_tool("view_image", {"path": "b.png"}), {"shown": b})
        os.unlink(b)
        self.assertIn("file not found", s.image_message()["content"])
        self.assertEqual(s.images, [])


class LateIsolationAndVideoBrief(_Base):
    def test_late_mixed_all_bad_bad_frames_and_fresh_turn_recovery(self):
        s = self._session()
        first = self._png("first.png", color=(240, 20, 20))
        second = self._png("second.png", color=(20, 240, 20))
        corrupt = self._write("corrupt.png", b"not png bytes")
        missing = os.path.join(self.folder, "vanished.png")
        subdir = os.path.join(self.folder, "as_dir")
        os.makedirs(subdir, exist_ok=True)

        # Mixed late failures keep valid siblings in order with accurate 1-to-1 header & failure note.
        s.images = [corrupt, first, missing, second, first, corrupt]
        msg = s.image_message()
        parts = msg["content"]
        self.assertEqual((s.images, [p["type"] for p in parts]), ([], ["text", "image_url", "image_url", "text"]))
        self.assertEqual(parts[0]["text"], f"The images from your last tool calls, in order: {first}, {second}")
        self.assertGreater(_decode_url(parts[1]["image_url"]["url"]).getpixel((8, 8))[0], 150)
        self.assertGreater(_decode_url(parts[2]["image_url"]["url"]).getpixel((8, 8))[1], 150)
        self.assertEqual((parts[3]["text"].count(corrupt), parts[3]["text"].count(missing)), (1, 1))
        self.assertIn("not a recognized image format", parts[3]["text"])
        self.assertIn("file not found", parts[3]["text"])
        compacted = agent.compacted([{"role": "system", "content": "s"}, msg], keep_images=0)
        self.assertTrue(first in compacted[1]["content"] and corrupt in compacted[1]["content"])

        # All-bad batch produces readable text, clears pending state, and never poisons the next turn.
        s.images = [corrupt, missing, subdir, corrupt]
        bad_msg = s.image_message()
        self.assertEqual((s.images, agent.pictured(bad_msg)), ([], False))
        self.assertIsInstance(bad_msg["content"], str)
        self.assertEqual(bad_msg["content"].count(corrupt), 1)
        self.assertTrue(missing in bad_msg["content"] and "directory" in bad_msg["content"])

        # Bad frames sheet values are queued and reported, never silently dropped.
        for bad_sheet in (123, ["bad"], "", "bad\x00.png"):
            with self.subTest(sheet=bad_sheet), mock.patch.object(agent, "call_tool_cli", return_value={"sheet": bad_sheet}):
                s.run_tool("frames", {"video": "take1", "times": [0.0]})
                reported = s.image_message()
                self.assertEqual(s.images, [])
                self.assertIn("invalid image path", reported["content"])

        fresh = self._png("fresh.png", color=(15, 30, 240))
        self.assertEqual(s.run_tool("view_image", {"path": "fresh.png"}), {"shown": fresh})
        self.assertEqual(s.image_message()["content"][0]["text"], f"The images from your last tool calls, in order: {fresh}")

    def test_video_messages_brief_valid_mixed_and_all_bad(self):
        overview = self._png("overview.jpg", color=(230, 30, 30))
        ref1 = self._png("ref-1.png", color=(30, 230, 30))
        ref2 = self._png("ref-2.png", color=(30, 30, 230))

        s, v = self._video([Path(ref1), Path(ref2)])
        ok = v.messages("Edit the jacket.", "")[1]["content"]
        self.assertEqual(([p["type"] for p in ok], ok[0]["text"], s.images),
                         (["text", "image_url", "image_url", "image_url"], "Edit the jacket.", []))

        Path(ref1).write_bytes(b"corrupt ref")
        s, v = self._video([Path(ref1), Path(ref2)])
        mixed = v.messages("Edit the jacket.", "")[1]["content"]
        self.assertEqual([p["type"] for p in mixed], ["text", "image_url", "image_url", "text"])
        self.assertTrue(mixed[0]["text"].startswith("Edit the jacket.") and overview in mixed[0]["text"]
                        and ref2 in mixed[0]["text"] and ref1 not in mixed[0]["text"])
        self.assertTrue(ref1 in mixed[3]["text"] and "not a recognized image format" in mixed[3]["text"])

        os.unlink(overview)
        s, v = self._video([])
        all_bad = v.messages("Edit the jacket.", "")[1]["content"]
        self.assertTrue(isinstance(all_bad, str) and "Edit the jacket." in all_bad and "file not found" in all_bad)
        self.assertEqual(s.images, [])

    def test_control_and_fatal_exceptions_propagate(self):
        s = self._session()
        good = self._png("ok.png")
        for exc in (MemoryError("oom"), KeyboardInterrupt(), AssertionError("invariant")):
            with self.subTest(exc=type(exc).__name__):
                with mock.patch.object(Image, "open", side_effect=exc):
                    with self.assertRaises(type(exc)):
                        s.run_tool("view_image", {"path": "ok.png"})
                s.images = [good]
                with mock.patch.object(Image, "open", side_effect=exc):
                    with self.assertRaises(type(exc)):
                        s.image_message()
                self.assertEqual((s.images, s._image_cache), ([], {}))


class SessionLoopResumeAndToolResult(_Base):
    def test_main_scripted_correction_for_view_image_and_auto_queued_frames(self):
        npz = self._npz("mask.npz")
        self._write("archive.jpg", Path(npz).read_bytes())
        valid_bin = self._write("overlay.bin", _img_bytes("PNG", size=(24, 16), color=(50, 180, 220)))

        def responder(idx, messages, _):
            if idx == 0:
                return _turn(("view_image", {"path": "mask.npz"}), ("view_image", {"path": "archive.jpg"}))
            if idx == 1:
                errs = [json.loads(m["content"])["error"] for m in messages if m["role"] == "tool"]
                self.assertEqual(len(errs), 2)
                self.assertTrue("mask.npz" in errs[0] and "archive.jpg" in errs[1])
                self.assertFalse(any(agent.pictured(m) for m in messages))
                return _turn(("view_image", {"path": "overlay.bin"}))
            self.assertTrue(agent.pictured(messages[-1]) and valid_bin in messages[-1]["content"][0]["text"])
            return _turn(("finish", {"report": "Corrected to overlay.bin."}))

        sent, outcome, transcript = self._run_main(responder, "--max-turns", "5")
        self.assertEqual((len(sent), outcome["ended"]), (3, "finish"))
        self.assertEqual([r["images"] for r in transcript if r["role"] == "user" and "images" in r], [[valid_bin]])

        # Auto-queued corrupt frames sheet recovers in the same session.
        f2 = os.path.join(self.home, "agents", "frames")
        bad_sheet = self._write("bad_sheet.png", b"corrupt sheet")
        good_sheet = self._png("good_sheet.png", color=(180, 90, 20))
        frames_stub = lambda name, args, *_: (
            {"sheet": bad_sheet if args.get("times") == [0.0] else good_sheet} if name == "frames" else {"ok": True}
        )

        def frames_responder(idx, messages, _):
            if idx == 0:
                return _turn(("frames", {"video": "take1", "times": [0.0]}))
            if idx == 1:
                self.assertTrue(isinstance(messages[-1]["content"], str) and bad_sheet in messages[-1]["content"])
                return _turn(("frames", {"video": "take1", "times": [1.0]}))
            self.assertTrue(agent.pictured(messages[-1]) and good_sheet in messages[-1]["content"][0]["text"])
            return _turn(("finish", {"report": "Recovered after corrupt frames sheet."}))

        sent2, outcome2, _ = self._run_main(frames_responder, "--max-turns", "5", tool_stub=frames_stub, folder=f2)
        self.assertEqual((len(sent2), outcome2["ended"]), (3, "finish"))

        # --keep-images 0 omits view_image and skips decode even with a corrupt auto-queued sheet.
        f3 = os.path.join(self.home, "agents", "disabled")
        def text_only(idx, messages, tools):
            self.assertNotIn("view_image", [t["function"]["name"] for t in tools])
            if idx == 0:
                return _turn(("frames", {"video": "take1", "times": [0.0]}))
            self.assertTrue("image input disabled" in messages[-1]["content"] and bad_sheet in messages[-1]["content"])
            return _turn(("finish", {"report": "Text-only."}))

        with mock.patch.object(Image, "open", side_effect=AssertionError("must not decode")):
            sent3, outcome3, _ = self._run_main(text_only, "--keep-images", "0", "--max-turns", "4",
                                                tool_stub=frames_stub, folder=f3)
        self.assertEqual((len(sent3), outcome3["ended"]), (2, "finish"))

    def test_resumed_replay_and_main_resume_budget(self):
        good = self._png("good.png", color=(40, 120, 200))
        corrupt = self._write("corrupt.png", b"corrupted")
        missing = os.path.join(self.folder, "gone.png")
        subdir = os.path.join(self.folder, "dir_entry")
        os.makedirs(subdir, exist_ok=True)

        recs = [{"t": "2024-01-01T00:00:00+00:00", "role": "start", "model": "m"}]
        for turn, imgs in enumerate([[good, missing], [good, corrupt, missing], [corrupt, subdir], [missing]]):
            t = f"2024-01-01T00:00:0{turn + 1}+00:00"
            recs += [
                {"t": t, "role": "assistant", "content": "", "turn": turn,
                 "tool_calls": [{"id": f"c{turn}", "type": "function", "function": {"name": "frames", "arguments": "{}"}}]},
                {"t": t, "role": "tool", "name": "frames", "tool_call_id": f"c{turn}", "content": "{}"},
                {"t": t, "role": "user", "images": imgs},
            ]
        tr = os.path.join(self.folder, "transcript.jsonl")
        Path(tr).write_text("\n".join(json.dumps(r) for r in recs) + "\n")

        s = self._session()
        msgs, _, next_turn, _ = agent.resumed(tr, [{"role": "system", "content": "s"}], s)
        users = [m for m in msgs if m["role"] == "user"]
        self.assertEqual((s.images, next_turn, len(users)), ([], 4, 4))
        # Missing mixed with good is reported (not silently dropped); all-missing preserves existing wording.
        self.assertEqual([p["type"] for p in users[0]["content"]], ["text", "image_url", "text"])
        self.assertTrue(missing in users[0]["content"][2]["text"] and "file not found" in users[0]["content"][2]["text"])
        self.assertTrue(corrupt in users[1]["content"][2]["text"] and missing in users[1]["content"][2]["text"])
        self.assertTrue(isinstance(users[2]["content"], str) and corrupt in users[2]["content"] and subdir in users[2]["content"])
        self.assertEqual(users[3]["content"], "The images from your last tool calls: (no longer on disk)")

        # End-to-end stop + resume with --keep-images 1: all-bad turn does not burn the image slot.
        rf = os.path.join(self.home, "agents", "resume_main")
        os.makedirs(rf, exist_ok=True)
        g1 = Path(rf, "t0.png")
        g2 = Path(rf, "t2.png")
        bad = Path(rf, "t1_bad.png")
        g1.write_bytes(_img_bytes("PNG", color=(220, 40, 40)))
        g2.write_bytes(_img_bytes("PNG", color=(40, 220, 40)))
        bad.write_bytes(b"not an image")
        bad_stub = lambda name, *_: {"sheet": str(bad)} if name == "frames" else {"ok": True}

        def part1(idx, *_):
            if idx == 0:
                return _turn(("view_image", {"path": "t0.png"}))
            if idx == 1:
                return _turn(("frames", {"video": "take1", "times": [0.0]}))
            raise SystemExit("stopped")

        _, stopped, _ = self._run_main(part1, "--keep-images", "1", tool_stub=bad_stub, folder=rf)
        self.assertIsNone(stopped)

        def part2(idx, messages, tools):
            if idx == 0:
                body, _ = agent.request(
                    types.SimpleNamespace(model="stub-model", base_url=LOCAL, effort="max", extra_body={}, key="",
                                          keep_recent=None, keep_images=1), messages, tools)
                pictured = [m for m in body["messages"] if agent.pictured(m)]
                self.assertEqual(len(pictured), 1)
                self.assertIn(str(g1), pictured[0]["content"][0]["text"])
                self.assertIn(str(bad), messages[-1]["content"])
                return _turn(("view_image", {"path": "t2.png"}))
            self.assertTrue(agent.pictured(messages[-1]) and str(g2) in messages[-1]["content"][0]["text"])
            return _turn(("finish", {"report": "Resumed and finished."}))

        sent, outcome, _ = self._run_main(part2, "--keep-images", "1", "--max-turns", "6", folder=rf)
        self.assertEqual((len(sent), outcome["ended"]), (2, "finish"))

    def test_tool_result_converts_neighbor_errors_to_error_payloads(self):
        s = self._session()
        s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in agent.own_tools(agent.DOCS)}
        self._npz("weights.npz")
        for rel in ("weights.npz", "bad\x00.txt"):
            self.assertIn("error", json.loads(s.tool_result("read_file", json.dumps({"path": rel}))))
        if os.geteuid() != 0:
            locked = self._write("locked.txt", b"hello")
            os.chmod(locked, 0)
            self.addCleanup(lambda: os.path.exists(locked) and os.chmod(locked, 0o600))
            self.assertIn("error", json.loads(s.tool_result("read_file", json.dumps({"path": "locked.txt"}))))
        for raw in ("{not json", "[]", "123", '{"path": 42}', '{"wrong": "a.png"}'):
            self.assertIn("error", json.loads(s.tool_result("view_image", raw)), raw)
            self.assertEqual(s.images, [])
        self.assertIn("error", json.loads(s.tool_result("write_file", json.dumps({"name": ".", "content": "x"}))))


if __name__ == "__main__":
    unittest.main()
