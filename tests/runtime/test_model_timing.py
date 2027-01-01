# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Telemetry must not change the provider history or dispatch a partial response."""
import io
import http.client
import json
from types import SimpleNamespace
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from freedirector import agent
from freedirector.orchestration import model_timing as timing


def stream(*packets):
    body = ": ping\r\n\r\n" + "".join(f"data: {json.dumps(p)}\r\n\r\n" for p in packets)
    response = io.BytesIO((body + "data: [DONE]\r\n\r\n").encode())
    response.headers = {"Content-Type": "text/event-stream; charset=utf-8"}
    return response


def chunk(finish=None, **fields):
    return {"provider": "test", "choices": [{"delta": fields, "finish_reason": finish}]}


class Timing(unittest.TestCase):
    def test_actual_handlers_distinguish_connect_write_and_response_without_changing_the_body(self):
        clock = [0.]
        written = bytearray()
        body = dict(messages=[], model="requested", stream=True)
        payload = json.dumps(body).encode()

        class Socket:
            def sendall(self, data):
                written.extend(data)
                clock[0] += 2. if data == payload else .5

            def makefile(self, mode):
                clock[0] += 4.
                return io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n" +
                                  stream(chunk("stop", content="ok")).getvalue())

            def close(self):
                pass

        def connect(connection):
            clock[0] += 1.
            connection.sock = Socket()

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), agent.NoRedirect,
                                             timing.HTTPClock, timing.HTTPSClock)
        for scheme, cls in (("http", http.client.HTTPConnection), ("https", http.client.HTTPSConnection)):
            written.clear()
            with self.subTest(scheme=scheme), patch.object(agent, "OPENER", opener), \
                    patch.object(cls, "connect", connect), patch.object(timing.time, "perf_counter", lambda: clock[0]), \
                    patch.object(agent, "request", return_value=(body, {})):
                reply = agent.complete(SimpleNamespace(base_url=scheme + "://example.invalid"), [], [])
            self.assertEqual(written.split(b"\r\n\r\n", 1)[1], payload)
            meta = reply["_timing"]
            self.assertEqual([meta[k] for k in ("connect_s", "write_s", "response_wait_s")], [1., 2.5, 4.])
            self.assertEqual((meta["headers_s"], meta["ttft_s"]), (7.5, 7.5))
            self.assertIsNone(meta["prefill_s"])
            self.assertEqual(reply["choices"][0]["message"]["content"], "ok")

    def test_only_explicit_valid_prefill_durations_are_measured(self):
        for raw, expected in [({"prompt_ms": None, "prefill_ms": 9}, .009), ({"prompt_ms": 0}, 0.),
                              ({"prompt_ms": False}, None), ({"prompt_ms": -10}, None),
                              ({"prefill_ms": float("nan")}, None)]:
            metrics = timing.metrics({"messages": []}, {"timings": raw}, 10., 8.)
            self.assertEqual(metrics["prefill_s"], expected)

    def test_parallel_calls_and_late_usage(self):
        a = dict(index=0, id="a", type="function", function=dict(name="frames", arguments='{"vi'))
        b = dict(index=1, id="b", type="function", function=dict(name="guide", arguments='{'))
        detail = dict(index=0, type="reasoning.text", text="one")
        r = stream(chunk(role="assistant", content=""), chunk(reasoning_details=[detail]),
                   chunk(reasoning_details=[dict(detail, text=" two")], tool_calls=[a, b]),
                   chunk("tool_calls", tool_calls=[dict(index=1, function=dict(arguments="}")),
                                                  dict(index=0, function=dict(arguments='deo":"a"}'))]),
                   dict(choices=[], usage=dict(prompt_tokens=101, prompt_tokens_details=dict(cached_tokens=70),
                                               completion_tokens=81, completion_tokens_details=dict(reasoning_tokens=37))))
        with patch.object(timing.time, "perf_counter", side_effect=[10.5, 11., 12.5, 13.]):
            result = timing.read(r, {"messages": [{"content": [{"type": "image_url"}]}]}, 10., 1)
        m = agent.reply(result["choices"][0]["message"])
        self.assertEqual(m["reasoning_details"], [dict(detail, text="one two")])
        self.assertEqual([json.loads(t["function"]["arguments"]) for t in m["tool_calls"]], [{"video": "a"}, {}])
        self.assertEqual(result["provider"], "test")
        meta = result["_timing"]
        self.assertEqual((meta["ttft_s"], meta["output_tok_s"], meta["uncached_tokens"]), (.5, 40., 31))
        self.assertEqual((meta["images"], meta["reasoning_tokens"], meta["request_s"]), (1, 37, 3.))
        self.assertEqual(meta["channels"], {
            "reasoning": dict(first_s=.5, last_s=1., span_s=.5),
            "tool": dict(first_s=1., last_s=2.5, span_s=1.5)})
        self.assertEqual(meta["tail_s"], .5)
        self.assertIsNone(meta["prefill_s"])
        self.assertNotIn("_timing", m)

    def test_overlapping_channels_and_metadata_do_not_change_history(self):
        first = dict(chunk(role="assistant"), id="gen-1", model="served")
        r = stream(first, chunk(reasoning_content="some", content="hi"),
                   chunk(reasoning_content=" more"), chunk("stop", content="!"),
                   dict(choices=[], usage={"completion_tokens": 4}))
        with patch.object(timing.time, "perf_counter", side_effect=[8., 9., 10., 10.25]):
            result = timing.read(r, {"messages": []}, 6., 1)
        meta = result["_timing"]
        self.assertEqual((meta["generation_id"], meta["served_model"]), ("gen-1", "served"))
        self.assertEqual(meta["channels"]["reasoning"]["span_s"], 1.)
        self.assertEqual(meta["channels"]["content"]["span_s"], 2.)
        self.assertEqual(meta["output_window_s"], 2.)
        self.assertNotIn("tool", meta["channels"])
        self.assertEqual(agent.reply(result["choices"][0]["message"]),
                         {"role": "assistant", "content": "hi!", "reasoning_content": "some more"})

    def test_timing_separates_preparation_and_failed_attempts_from_http(self):
        args = SimpleNamespace(base_url="https://example.invalid")
        body = {"messages": [], "model": "requested"}
        error = urllib.error.HTTPError("unused", 429, "retry", {}, io.BytesIO())
        reply = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}],"id":"gen-2"}')
        with patch.object(agent, "request", return_value=(body, {})), \
                patch.object(agent.OPENER, "open", side_effect=[error, reply]), \
                patch.object(timing.time, "sleep"), \
                patch.object(timing.time, "perf_counter", side_effect=[0., .3, .3, 31., 31.8, 33.]):
            meta = agent.complete(args, [], [])["_timing"]
        self.assertEqual(meta["request_bytes"], len(json.dumps(body).encode()))
        self.assertEqual((meta["prepare_s"], meta["retry_s"], meta["headers_s"]), (.3, 30.7, .8))
        self.assertEqual((meta["request_s"], meta["attempts"], meta["generation_id"]), (2., 2, "gen-2"))
        self.assertEqual(meta["channels"], {})

    def test_json_nonstream_and_provider_prefill(self):
        response = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}],"timings":{"prompt_ms":32}}')
        meta = timing.read(response, {"messages": []}, 0, 2)["_timing"]
        self.assertEqual((meta["prefill_s"], meta["attempts"]), (.032, 2))
        for k in ("ttft_s", "output_tok_s", "uncached_tokens", "tail_s", "served_model"):
            self.assertIsNone(meta[k])

    def test_incomplete_or_errored_stream_cannot_dispatch(self):
        bad = dict(index=0, id="t", function=dict(name="branch", arguments="{}"))
        for events in [[chunk(tool_calls=[bad])], [chunk("length", tool_calls=[bad])],
                       [chunk("stop", content="a"), {"error": {"code": 500}}]]:
            with self.assertRaises(timing.StreamError):
                timing.assemble(stream(*events), 0.)

    def test_burst_is_not_reported_as_a_decode_rate(self):
        meta = timing.metrics({"messages": []}, {"usage": {"completion_tokens": 30}}, 3., 2.99, 2.991)
        self.assertEqual(meta["request_tok_s"], 10.)
        self.assertIsNone(meta["output_tok_s"])
