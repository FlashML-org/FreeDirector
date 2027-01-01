"""Transport timings for the agent. Keep the provider reply format identical for tool dispatch."""
import http.client
import json
import math
import time
import urllib.request


class _RequestClock:
    """Observe a fresh urllib connection without inspecting any headers, payload or socket data."""
    _connected = None

    def connect(self):
        started = time.perf_counter()
        super().connect()
        self._connected = time.perf_counter()
        self._connection_s = self._connected - started

    def getresponse(self):
        # urllib calls this just after request() returns. The kernel may still have bytes to send.
        sent = time.perf_counter()
        response = super().getresponse()
        if self._connected is not None:
            response._request_clock = dict(connect_s=round(self._connection_s, 4),
                                           write_s=round(sent-self._connected, 4),
                                           response_wait_s=round(time.perf_counter()-sent, 4))
            self._connected = None
        return response


class _HTTP(_RequestClock, http.client.HTTPConnection):
    pass


class _HTTPS(_RequestClock, http.client.HTTPSConnection):
    pass


class HTTPClock(urllib.request.HTTPHandler):
    def do_open(self, http_class, req, **kwargs):
        return super().do_open(_HTTP, req, **kwargs)


class HTTPSClock(urllib.request.HTTPSHandler):
    def do_open(self, http_class, req, **kwargs):
        # Preserve urllib's TLS context, proxy tunnelling and certificate checks.
        return super().do_open(_HTTPS, req, **kwargs)


class StreamError(ValueError):
    """A partial response must never become an executable tool call."""


def _events(response):
    data = []
    for line in response:
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            yield "\n".join(data)
            data.clear()
    if data:
        yield "\n".join(data)


def _fragment(item, fragment, fields):
    for key, value in fragment.items():
        if value is None or key == "index":
            continue
        if key in fields:
            item[key] = item.get(key, "") + value
        elif key in item and value != item[key]:
            raise StreamError(f"Conflicting streamed {key}")
        else:
            item[key] = value


def _outputs(delta):
    """One packet can contain several kinds of output. Ignore role-only and empty deltas."""
    if any(delta.get(k) for k in ("reasoning", "reasoning_content", "reasoning_details")):
        yield "reasoning"
    if delta.get("content"):
        yield "content"
    if any(c.get("function", {}).get(k) for c in delta.get("tool_calls") or []
           for k in ("name", "arguments")):
        yield "tool"


def assemble(response, started, *, windows=None):
    """Join interleaved OpenAI tool deltas. Observe the first actual output, including reasoning."""
    first = last = finish = None
    envelope, calls, details = {}, {}, {}
    message = {"role": "assistant", "content": ""}
    for data in _events(response):
        if data.strip() == "[DONE]":
            break
        packet = json.loads(data)
        if packet.get("error"):
            raise StreamError("Provider returned an error during streaming")
        for key in ("id", "model", "provider", "usage", "timings"):
            if packet.get(key) is not None:
                envelope[key] = packet[key]
        for choice in packet.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            if choice.get("error"):
                raise StreamError("Provider rejected the streaming completion")
            delta = choice.get("delta") or {}
            kinds = tuple(_outputs(delta))
            if kinds:
                last = time.perf_counter() - started
                if first is None:
                    first = last
                if windows is not None:
                    for kind in kinds:
                        windows.setdefault(kind, [last, last])[1] = last
            for key in ("content", "reasoning", "reasoning_content"):
                if delta.get(key):
                    message[key] = message.get(key, "") + delta[key]
            for index, detail in enumerate(delta.get("reasoning_details") or []):
                slot = detail.get("index", index)
                saved = details.setdefault(slot, {"index": slot} if "index" in detail else {})
                _fragment(saved, detail, ("text", "summary", "data"))
            for index, part in enumerate(delta.get("tool_calls") or []):
                target = calls.setdefault(part.get("index", index), {"function": {}})
                _fragment(target, {k: part.get(k) for k in ("id", "type")}, ())
                _fragment(target["function"], part.get("function") or {}, ("name", "arguments"))
            finish = choice.get("finish_reason") or finish
    if not finish or finish == "error" or (calls and finish not in ("stop", "tool_calls")):
        raise StreamError("Stream ended without a completed response")
    if calls:
        message["tool_calls"] = [calls[k] for k in sorted(calls)]
        for call in message["tool_calls"]:
            if not call.get("id") or not call["function"].get("name"):
                raise StreamError("Incomplete tool call")
    if details:
        message["reasoning_details"] = [details[k] for k in sorted(details)]
    envelope["choices"] = [dict(message=message, finish_reason=finish)]
    return envelope, first, last


def metrics(body, reply, elapsed, first=None, last=None, *, attempts=1, windows=None):
    """TTFT includes upload, network and queuing. Never infer model prefill from it."""
    usage = reply.get("usage") or {}
    native = reply.get("timings") or {}
    prompt = usage.get("prompt_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    output = usage.get("completion_tokens")
    prefill_ms = next((v for v in (native.get("prompt_ms"), native.get("prefill_ms"))
                       if type(v) in (int, float) and v >= 0 and math.isfinite(v)), None)
    images = sum(part.get("type") == "image_url" for m in body["messages"]
                 if isinstance(m.get("content"), list) for part in m["content"] if isinstance(part, dict))
    window = last-first if first is not None and last is not None else None
    # Several tokens may arrive in one network read. Short bursts have no meaningful rate.
    measurable = window is not None and window >= .1 and output and output > 1
    # First and last arrivals can overlap across channels. Never sum them as compute times.
    channels = {k: dict(first_s=round(a, 4), last_s=round(b, 4), span_s=round(b-a, 4))
                for k, (a, b) in (windows or {}).items()}
    return dict(request_s=round(elapsed, 4), attempts=attempts, images=images,
                generation_id=reply.get("id"), served_model=reply.get("model"),
                channels=channels, tail_s=round(elapsed-last, 4) if last is not None else None,
                prompt_tokens=prompt, cached_tokens=cached,
                uncached_tokens=prompt-cached if prompt is not None and cached is not None else None,
                output_tokens=output, reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                ttft_s=round(first, 4) if first is not None else None,
                prefill_s=prefill_ms/1000 if prefill_ms is not None else None,
                output_window_s=round(window, 4) if window is not None else None,
                request_tok_s=round(output/elapsed, 2) if output and elapsed > 0 else None,
                output_tok_s=round((output-1)/window, 2) if measurable else None)


def read(response, body, started, attempts):
    mime = getattr(response, "headers", {}).get("Content-Type", "")
    windows = {}
    if "text/event-stream" in mime.lower():
        reply, first, last = assemble(response, started, windows=windows)
    else:
        reply, first, last = json.load(response), None, None
    if reply.get("choices"):
        reply["_timing"] = metrics(body, reply, time.perf_counter()-started, first, last, attempts=attempts,
                                   windows=windows)
    return reply
