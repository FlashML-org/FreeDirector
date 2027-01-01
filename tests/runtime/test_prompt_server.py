# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Two encoder servers on one cache directory answer every request once, and a stopped server's
claims go back in the queue (a stub encoder, no GPU).

    python -m unittest tests.runtime.test_prompt_server
"""
import collections
import contextlib
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import torch

from freedirector import prompts


class BinaryJudge(unittest.TestCase):
    def test_only_projects_answer_position_preserving_option_order(self):
        encoder = prompts.Encoder.__new__(prompts.Encoder)
        encoder.processor, encoder.model, encoder.device = mock.Mock(), mock.Mock(), "cpu"
        ids = torch.arange(256).view(1, -1)
        encoder.processor.apply_chat_template.return_value.to.return_value = dict(input_ids=ids)
        encoder.processor.tokenizer.convert_tokens_to_ids.side_effect = {"Left": 1, "Right": 3}.__getitem__
        encoder.model.return_value.logits = torch.tensor([[[4., 2., -4., 1.]]])
        p = encoder.yes_probability([], "Which side?", ("Right", "Left"))
        self.assertAlmostEqual(p, torch.sigmoid(torch.tensor(-1.)).item())
        encoder.model.assert_called_once_with(input_ids=ids, logits_to_keep=1, use_cache=False)


class StubEncoder:
    """Counts what it is asked; each answer takes a moment, so both servers list the same requests."""

    def __init__(self):
        self.calls, self.lock = collections.Counter(), threading.Lock()

    def count(self, kind, text):
        with self.lock:
            self.calls[kind, text] += 1
        time.sleep(0.02)

    def encode(self, prompt):
        self.count("encode", prompt)
        return {"prompt": prompt, "prompt_embeds": torch.zeros(2, 3)}

    def yes_probability(self, images, question, options):
        self.count("judge", question)
        return 0.25

    def answer(self, images, question, max_new_tokens):
        self.count("ask", question)
        return "three"

    def answer_batch(self, rows, question, max_new_tokens):
        self.count("batch", question)
        return dict(texts=[os.path.basename(row[0]) for row in rows], batch_size=len(rows))


def shared_cache(test):
    cache = tempfile.TemporaryDirectory()
    test.addCleanup(cache.cleanup)
    for name, value in (("PROMPT_CACHE", cache.name), ("JUDGE_DIR", os.path.join(cache.name, "judge"))):
        patch = mock.patch.object(prompts, name, value)
        patch.start()
        test.addCleanup(patch.stop)
    return cache


class TwoServers(unittest.TestCase):
    def test_binary_groups_leave_the_remaining_questions_for_peers(self):
        shared_cache(self)
        os.makedirs(prompts.JUDGE_DIR)
        for budget in (0, 1):
            for i in (1, 2, 3):
                prompts._publish(os.path.join(prompts.JUDGE_DIR, f"{budget}{i}.json"),
                                 '{"question":"ready?", "images":[]}')
            first, peer = StubEncoder(), StubEncoder()
            first.model, first.device, first.answer_cache_gib = object(), "cuda:0", budget

            def answer(*args):
                prompts.serve_pending(peer, answer_batch_size=3)
                return .2

            first.yes_probability = mock.Mock(side_effect=answer)
            with mock.patch.object(prompts, "_answer_weights", return_value=contextlib.nullcontext()) as load:
                prompts.serve_pending(first, answer_batch_size=3)
            self.assertEqual(load.call_count, int(bool(budget)))
            self.assertEqual(first.yes_probability.call_count, 1)
            self.assertEqual(peer.calls["judge", "ready?"], 2)

    def test_a_binary_claim_recovered_by_a_peer_does_not_stop_the_server(self):
        shared_cache(self)
        os.makedirs(prompts.JUDGE_DIR)
        prompts._publish(os.path.join(prompts.JUDGE_DIR, "a.json"), '{"question":"q", "images":[]}')
        name, claimed = next(prompts._claimed(prompts.JUDGE_DIR, ".json"))
        with mock.patch.object(prompts, "STALE_CLAIM_S", -5):
            prompts._recover(prompts.JUDGE_DIR)
        encoder = StubEncoder()
        prompts._judgement(encoder, name, claimed)
        self.assertFalse(encoder.calls)
        prompts.serve_pending(encoder)
        self.assertEqual(encoder.calls["judge", "q"], 1)

    def test_independent_binary_questions_share_a_transfer_and_keep_the_single_row_cache(self):
        cache = shared_cache(self)
        rows = [[os.path.join(cache.name, str(i))] for i in (1, 2)]
        for path, in rows:
            open(path, "wb").close()
        stub = StubEncoder()
        stub.model, stub.device, stub.answer_cache_gib = object(), "cuda:0", 1
        stub.yes_probability = mock.Mock(side_effect=lambda files, q, o: int(os.path.basename(files[0])) / 10)
        publish = prompts._publish
        def serve(path, value):
            publish(path, value)
            if path.endswith(".json") and sum(p.endswith(".json") for p in os.listdir(prompts.JUDGE_DIR)) == 2:
                prompts.serve_pending(stub, answer_batch_size=2)
        with mock.patch.object(prompts, "_publish", side_effect=serve), \
                mock.patch.object(prompts, "_answer_weights", return_value=contextlib.nullcontext()) as load:
            result = prompts.judge_many([*rows, rows[0]], "ready?", timeout=1)
            self.assertEqual([x["p_yes"] for x in result], [.1, .2, .1])
            self.assertEqual(prompts.judge(rows[1], "ready?", timeout=1), result[1])
            self.assertEqual(prompts.judge_many(rows[::-1], "ready?", timeout=1), result[1::-1])
            self.assertEqual(prompts.judge_questions([(r, "ready?") for r in rows], timeout=1), result[:2])
            load.assert_called_once_with(stub.model, stub.device, 1)
        self.assertEqual(stub.yes_probability.call_count, 2)

    def test_a_traced_call_tells_the_encoders_work_from_the_wait_for_it(self):
        """A look's questions are all published before the first is waited for, a repeated or answered one costs nothing, and
        the call's record holds the wait as a stage and the encoder's own seconds beside it."""
        from freedirector.harness import timing
        shared_cache(self)
        waiting = []
        def answers(pause):
            names = [n for n in os.listdir(prompts.JUDGE_DIR) if n.endswith((".json", ".ask"))]
            waiting.append(len(names))
            for name in names:
                prompts._publish(prompts._answer(name), '{"p_yes": 0.5, "text": "two", "seconds": 0.25}')
                os.remove(os.path.join(prompts.JUDGE_DIR, name))
        with mock.patch.object(prompts.time, "sleep", side_effect=answers), timing.capture():
            for _ in range(2):
                self.assertEqual(len(prompts.judge_questions([([], "a?"), ([], "b?"), ([], "a?")])), 3)
                self.assertEqual(prompts.ask([], "how many?")["text"], "two")
            self.assertEqual((waiting, set(timing.seconds())), ([2, 1], {"encoder_binary", "encoder_text"}))
            self.assertEqual(timing.parallel(), {"encoder_binary_work": 0.5, "encoder_text_work": 0.25})
        self.assertFalse(prompts.serve_pending(StubEncoder()))              # nothing waits: the server looks less often

    def test_binary_group_fallback_skips_already_completed_rows(self):
        shared_cache(self)
        os.makedirs(prompts.JUDGE_DIR)
        for i in (1, 2):
            prompts._publish(os.path.join(prompts.JUDGE_DIR, f"{i}.json"), '{"question":"ready?", "images":[]}')
        stub = StubEncoder()
        stub.model, stub.device, stub.answer_cache_gib = object(), "cuda:0", 1
        stub.yes_probability = mock.Mock(side_effect=[.2, torch.cuda.OutOfMemoryError(), .4])
        with mock.patch.object(prompts, "_answer_weights", return_value=contextlib.nullcontext()):
            prompts.serve_pending(stub, answer_batch_size=2)
        self.assertEqual(sorted(os.listdir(prompts.JUDGE_DIR)), ["1.answer", "2.answer"])
        self.assertEqual(stub.yes_probability.call_count, 3)

    def test_batch_cache_keeps_order_and_stays_independent_of_serial_answers(self):
        cache = shared_cache(self)
        rows = [[os.path.join(cache.name, key)] for key in ("left", "right")]
        for path, in rows:
            open(path, "wb").close()
        stub = StubEncoder()
        # The synchronous consumer claims just-published requests before the next poll.
        publish = prompts._publish
        def serve(path, value):
            publish(path, value)
            if path.endswith((".ask", ".batch")):
                prompts.serve_pending(stub, answer_batch_size=2)
        with mock.patch.object(prompts, "_publish", side_effect=serve):
            for _ in range(2):
                self.assertEqual(prompts.ask(rows[0], "read", 50)["text"], "three")
                self.assertEqual(prompts.ask_batch(rows, "read", 50)["texts"], ["left", "right"])
                self.assertEqual(prompts.ask_batch(rows[::-1], "read", 50)["texts"], ["right", "left"])
            smaller = prompts.ask_batch(rows + rows[:1], "read", 50)
            self.assertEqual(smaller["batch_size"], 1)
            self.assertEqual(smaller["texts"], ["three"] * 3)
            self.assertEqual(smaller["fallback"], "encoder batch limit")
        self.assertEqual(stub.calls, {("ask", "read"): 4, ("batch", "read"): 2})

    def test_batch_failure_falls_back_without_losing_a_pair_or_changing_the_limit(self):
        enc = object.__new__(prompts.Encoder)
        rows = [["a", "b"], ["c", "d"]]
        for ex in (ValueError("sizes"), torch.cuda.OutOfMemoryError()):
            enc._generate = mock.Mock(side_effect=[ex, ["red"], ["blue"]])
            with mock.patch.object(torch.cuda, "empty_cache"):
                result = enc.answer_batch(rows, "colour", 30)
            self.assertEqual(result["texts"], ["red", "blue"])
            self.assertEqual(result["batch_size"], 1)
            self.assertIn("fallback", result)
            self.assertEqual(enc._generate.call_args_list,
                             [mock.call(r, "colour", 30) for r in (rows, rows[:1], rows[1:])])

    def test_every_request_is_answered_once(self):
        cache = shared_cache(self)
        image = os.path.join(cache.name, "frame.png")
        open(image, "wb").close()
        stub, stop, crashes = StubEncoder(), threading.Event(), []

        def server():
            try:
                while not stop.is_set():
                    prompts.serve_pending(stub)
                    time.sleep(0.001)
            except Exception as e:
                crashes.append(e)

        servers = [threading.Thread(target=server) for _ in range(2)]
        for s in servers:
            s.start()
        requests = ([lambda i=i: prompts.load(f"prompt {i}", timeout=30)["prompt"] for i in range(20)]
                    + [lambda i=i: prompts.judge([image], f"judge {i}", timeout=30)["p_yes"] for i in range(10)]
                    + [lambda i=i: prompts.ask([image], f"ask {i}", timeout=30)["text"] for i in range(10)])
        try:
            with ThreadPoolExecutor(8) as pool:
                answers = list(pool.map(lambda request: request(), requests))
        finally:
            stop.set()
            for s in servers:
                s.join()

        self.assertEqual(crashes, [])
        self.assertEqual(answers, [f"prompt {i}" for i in range(20)] + [0.25] * 10 + ["three"] * 10)
        self.assertEqual(len(stub.calls), 40)
        self.assertEqual(set(stub.calls.values()), {1})
        left = [f for _, _, files in os.walk(cache.name) for f in files
                if f.endswith((".txt", ".json", ".ask", ".claimed", ".tmp"))]
        self.assertEqual(left, [])


class StaleClaims(unittest.TestCase):
    """A server stopped while answering left its claim behind, and the request's client timed out."""

    def setUp(self):
        shared_cache(self)
        self.requests = os.path.join(prompts.PROMPT_CACHE, "requests")
        os.makedirs(self.requests)
        self.stub = StubEncoder()

    def claim(self, prompt, age, timed=True):
        """A claim on `prompt`'s request by a server that is gone, made `age` seconds ago."""
        request = os.path.join(self.requests, prompts.prompt_key(prompt) + ".txt")
        with open(request, "w") as f:
            f.write(prompt)
        made = time.time() - age
        claimed = f"{request}.gone-1-1" + (f".{made:.0f}" if timed else "") + ".claimed"
        os.rename(request, claimed)
        os.utime(claimed, (made, made))
        return claimed

    def test_a_stale_claim_is_answered(self):
        claimed = self.claim("stale", prompts.STALE_CLAIM_S + 60)
        prompts.serve_pending(self.stub)
        self.assertEqual(self.stub.calls, {("encode", "stale"): 1})
        self.assertTrue(os.path.exists(prompts.cache_path("stale")))
        self.assertEqual(os.listdir(self.requests), [])
        self.assertFalse(os.path.exists(claimed))

    def test_an_older_servers_claim_counts_from_its_mtime(self):
        self.claim("old", prompts.STALE_CLAIM_S + 60, timed=False)
        prompts.serve_pending(self.stub)
        self.assertEqual(self.stub.calls, {("encode", "old"): 1})

    def test_a_recent_claim_is_left_to_its_server(self):
        claimed = self.claim("busy", 5)
        prompts.serve_pending(self.stub)
        self.assertEqual(self.stub.calls, {})
        self.assertTrue(os.path.exists(claimed))

    def test_a_stale_claim_with_an_answer_is_removed(self):
        claimed = self.claim("done", prompts.STALE_CLAIM_S + 60)
        torch.save({"prompt": "done"}, prompts.cache_path("done"))
        prompts.serve_pending(self.stub)
        self.assertEqual(self.stub.calls, {})
        self.assertEqual(os.listdir(self.requests), [])


class EncoderPlacement(unittest.TestCase):
    def test_answer_memory_requires_explicit_single_gpu_cap(self):
        with mock.patch.object(torch.cuda, "device_count", return_value=2):
            with self.assertRaisesRegex(ValueError, "answer_cache_gib"):
                prompts.Encoder(max_memory_gib=23, answer_cache_gib=46)
        for allowance in [-1, 1]:
            with self.assertRaisesRegex(ValueError, "answer_cache_gib"):
                prompts.Encoder(devices=[torch.device("cuda", 0)], answer_cache_gib=allowance)

    def test_one_answer_releases_materialized_weights_even_on_error(self):
        from accelerate import cpu_offload
        model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Linear(8, 1)).eval()
        x = torch.ones(1, 3)
        expected = model(x).detach()
        cpu_offload(model, execution_device=torch.device("cpu"))

        def restored():
            self.assertTrue(all(p.is_meta for p in model.parameters()))
            self.assertTrue(all(m._hf_hook.offload for m in model))
            torch.testing.assert_close(model(x), expected, rtol=0, atol=0)

        restored()
        with (mock.patch.object(torch.cuda, "mem_get_info", return_value=(10 << 30, 12 << 30)) as memory,
              mock.patch.object(torch.cuda, "empty_cache")):
            with prompts._answer_weights(model, "cpu", 0):
                restored()
            memory.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                with prompts._answer_weights(model, "cpu", 1):
                    for _ in range(2):
                        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
                        self.assertFalse(any(p.is_meta for p in model.parameters()))
                    raise RuntimeError("generation failed")
            restored()
            memory.return_value = (1 << 30, 12 << 30)
            with prompts._answer_weights(model, "cpu", 1):
                restored()

    def test_partial_load_failure_goes_back_to_streaming(self):
        from accelerate import cpu_offload
        from accelerate.utils import modeling
        model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 4))
        cpu_offload(model, execution_device=torch.device("cpu"))
        first = modeling.align_module_device(model[0])
        with (mock.patch.object(torch.cuda, "mem_get_info", return_value=(10 << 30, 12 << 30)),
              mock.patch.object(torch.cuda, "empty_cache"),
              mock.patch.object(modeling, "align_module_device", side_effect=[first, torch.cuda.OutOfMemoryError()])):
            with prompts._answer_weights(model, "cpu", 1):
                self.assertTrue(all(p.is_meta for p in model.parameters()))
                self.assertTrue(all(m._hf_hook.offload for m in model))

    def test_a_capped_encoder_keeps_what_does_not_fit_in_host_memory(self):

        seen = []
        model = mock.MagicMock()
        model.from_pretrained.side_effect = lambda root, **kw: seen.append(kw["max_memory"]) or mock.MagicMock()
        stub = types.ModuleType("transformers")
        stub.Qwen3VLForConditionalGeneration, stub.Qwen3VLProcessor = model, mock.MagicMock()
        with mock.patch.dict(sys.modules, {"transformers": stub}), \
                mock.patch.object(prompts.torch.cuda, "device_count", return_value=1), \
                mock.patch.object(prompts, "_room_gib", return_value=90):
            prompts.Encoder(max_memory_gib=38)
            prompts.Encoder()
        capped, whole = seen
        self.assertEqual((capped.get(0), capped.get("cpu"), whole), ("38GiB", "128GiB", {0: "90GiB"}))

    def test_a_cap_under_one_gib_is_refused_and_inputs_go_to_the_gpu_when_the_embeddings_are_offloaded(self):
        """--max-memory-gib 0 ran uncapped (0 read as no cap); and under about 4 GiB the
        embeddings go to host memory too, their weight on the meta device, which the encoder took for its inputs'
        device (the first request failed: a meta tensor cannot be copied out). Over two GPUs accelerate
        may run them on the second (the first too small for any layer), as its hook says."""
        loaded = mock.MagicMock()
        loaded.model.language_model.embed_tokens.weight.device = torch.device("meta")
        loaded.model.language_model.embed_tokens._hf_hook = None
        model = mock.MagicMock()
        model.from_pretrained.return_value = loaded
        stub = types.ModuleType("transformers")
        stub.Qwen3VLForConditionalGeneration, stub.Qwen3VLProcessor = model, mock.MagicMock()
        with mock.patch.dict(sys.modules, {"transformers": stub}), \
                mock.patch.object(prompts.torch.cuda, "device_count", return_value=1):
            with self.assertRaises(ValueError):
                prompts.Encoder(max_memory_gib=0)
            encoder = prompts.Encoder(max_memory_gib=3)
        self.assertEqual(encoder.device, torch.device("cuda", 0))
        loaded.model.language_model.embed_tokens._hf_hook = types.SimpleNamespace(execution_device=1)
        with mock.patch.dict(sys.modules, {"transformers": stub}), \
                mock.patch.object(prompts.torch.cuda, "device_count", return_value=2):
            self.assertEqual(prompts.Encoder(max_memory_gib=1).device, torch.device("cuda", 1))


if __name__ == "__main__":
    unittest.main()
