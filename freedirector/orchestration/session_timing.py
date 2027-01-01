"""Offline profile of completed calls. No media, credentials or running server required."""
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics


def _stats(values):
    xs = [v for v in values if isinstance(v, (float, int)) and math.isfinite(v)]
    if not xs:
        return {"samples": 0, "total": None, "median": None, "max": None}
    return dict(samples=len(xs), total=round(sum(xs), 8), median=round(statistics.median(xs), 6), max=max(xs))


def _object(raw):
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _route(call, prepared):
    fn = call.get("function") or {}
    name = fn.get("name")
    args = _object(fn.get("arguments"))
    preview = args.get("dry_run") is True
    if name == "tool_call":
        name = args.get("name") or "recipe"
        preview |= _object(args.get("args")).get("dry_run") is True
        if args.get("recipe"):
            return f"{name}/{args['recipe']}", preview
        key = args.get("reuse")
        owner, origin = prepared.get(key, (None, None)) if isinstance(key, str) else (None, None)
        name = args.get("name") or owner or ("reuse" if key else "unknown")
        if "args" not in args:
            return f"{name}/{'reuse' if 'reuse' in args else 'schema'}", False
        if name == owner:
            name = origin
    return str(name) if name else None, preview


def summarize(records):
    """Group results by the operation the agent requested, including recipe shortcuts.

    Call ids need only be unique in one completion. A restart can leave calls unanswered.
    Model costs include all reported replies, even if a turn was later abandoned.
    """
    series, tools = defaultdict(list), defaultdict(list)
    first_outputs = defaultdict(list)
    pending, routes, prepared = {}, set(), {}
    replies = batches = unanswered = 0
    ended = model = None
    for row in records:
        if not isinstance(row, dict) or "role" not in row:
            raise ValueError("Expected transcript.jsonl with a role on each row")
        role = row["role"]
        if role in ("start", "assistant"):
            unanswered += len(pending)
            pending = {}
        if role == "start":
            model = row.get("model")
            ended = None
        elif role == "assistant":
            replies += 1
            t, usage = row.get("timing") or {}, row.get("usage") or {}
            routes.add((t.get("served_model") or model, row.get("provider")))
            series["model_s"].append(row.get("model_s"))
            series["cost_usd"].append(usage.get("cost"))
            for key in ("prepare_s", "retry_s", "request_s", "request_bytes", "headers_s", "connect_s",
                        "write_s", "response_wait_s", "ttft_s",
                        "prefill_s", "output_window_s", "tail_s", "images", "uncached_tokens"):
                series[key].append(t.get(key))
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            bucket = ("unknown" if type(cached) is not int or cached < 0 else
                      "some_cached" if cached else "none_cached")
            first_outputs[bucket].append(t.get("ttft_s"))
            for kind in ("reasoning", "content", "tool"):
                window = (t.get("channels") or {}).get(kind, {})
                series[kind + "_span_s"].append(window.get("span_s"))
            for key, group in (("prompt_tokens", None), ("completion_tokens", None),
                               ("cached_tokens", "prompt_tokens_details"),
                               ("reasoning_tokens", "completion_tokens_details")):
                series[key].append(((usage.get(group) or {}) if group else usage).get(key))
            calls = row.get("tool_calls") or []
            batches += len(calls) > 1
            pending = {c["id"]: _route(c, prepared) for c in calls}
        elif role == "tool":
            name, preview = pending.pop(row.get("tool_call_id"), (None, False))
            op = name or row.get("name", "unknown")
            result = _object(row.get("content"))
            # A preview may be revised several times before the actual timed render.
            # A handle identifies compiled inputs, so identical raw/recipe plans can collide.
            handle = _object(result.get("prepared"))
            tool, key = handle.get("name"), handle.get("reuse")
            resolved = row.get("recipe_tool") or tool
            if isinstance(resolved, str) and op.startswith("recipe/"):
                op = resolved + op[len("recipe"):]
            if isinstance(tool, str) and isinstance(key, str):
                if prepared.setdefault(key, (tool, op)) != (tool, op):
                    prepared[key] = (tool, tool)
            # Recipe defaults and --dry-run-only can request a preview even when the
            # original message did not. An explicit result takes precedence.
            if (row.get("name") == "tool_call" and not op.endswith("/schema")
                    and ("parameters" in result and "name" in result or "recipes" in result and "origin" in result)):
                op += "/schema"
            elif (row.get("dry_run") is True or
                  result.get("dry_run", preview or (result.get("prepared") and not result.get("job"))) is True):
                op += "/preview"
            elapsed = row.get("tool_s")
            series["tool_s"].append(elapsed)
            tools[op].append((elapsed, bool(result.get("error") or result.get("status") == "failed")))
        elif role == "user" and "images" in row:
            series["image_s"].append(row.get("image_s"))
        elif role == "end":
            ended = row.get("ended")
            series["final_check_s"].append(row.get("final_check_s"))
    return dict(ended=ended, replies=replies, multi_call_turns=batches,
                unanswered_calls=unanswered+len(pending),
                routes=[dict(model=m, provider=p) for m, p in sorted(routes, key=str)],
                metrics={k: _stats(v) for k, v in series.items()},
                ttft_s_by_cache={key: dict(replies=len(v), **_stats(v)) for key, v in first_outputs.items()},
                tools={k: dict(calls=len(v), errors=sum(error for _, error in v),
                               seconds=_stats(duration for duration, _ in v)) for k, v in tools.items()})


def worker_summary(jobs_dir, ledger):
    """Read unique queued jobs only. Durations can overlap client calls and each other."""
    root = Path(jobs_dir).resolve()
    if not root.is_dir():
        raise ValueError("Expected a jobs directory containing JOB/record.json")
    seen = set()
    unavailable = duplicates = 0
    groups = defaultdict(list)
    keys = ("wall_s", "nfe", "encode_s", "denoise_s", "decode_s", "prediction_decode_s", "step_decode_s")
    for entry in ledger:
        job = entry.get("job") if isinstance(entry, dict) else None
        if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", job):
            unavailable += 1
            continue
        if job in seen:
            duplicates += 1
            continue
        seen.add(job)
        try:
            path = (root / job / "record.json").resolve(strict=True)
            if path != root / job / "record.json" or not path.is_file():
                raise ValueError("Expected a local job record")
            rec = _object(path.read_text(encoding="utf-8"))
            spec = _object(rec.get("job"))
            kind = spec.get("kind")
            if (spec.get("id") != job or not isinstance(kind, str) or
                    entry.get("kind", kind) != kind):
                raise ValueError("Worker and program disagree")
        except (OSError, ValueError, RuntimeError):
            unavailable += 1
            continue
        values = {k: rec.get(k) for k in keys if k != "step_decode_s"}
        steps = [v for k, v in rec.items() if re.fullmatch(r"decode_s_step\d+", k)]
        if steps and all(type(x) in (int, float) and math.isfinite(x) for x in steps):
            values["step_decode_s"] = sum(steps)
        groups[kind].append(values)

    def aggregate(rows):
        return dict(jobs=len(rows), metrics={k: _stats(row.get(k) for row in rows) for k in keys})

    return dict(**aggregate([row for group in groups.values() for row in group]),
                unavailable=unavailable, duplicates=duplicates,
                by_kind={kind: aggregate(rows) for kind, rows in groups.items()})


def report(session, jobs_dir=None):
    path = Path(session)
    if path.is_dir():
        path /= "transcript.jsonl"
    with path.open(encoding="utf-8") as f:
        summary = summarize(json.loads(line) for line in f if line.strip())
    program = path.with_name("program.json")
    if jobs_dir is not None:
        summary["worker_warning"] = "Worker timings need a program.json with a jobs ledger beside transcript.jsonl."
    if path.name == "transcript.jsonl" and program.is_file():
        # A trace covers live harness calls. Previews and agent-side work are
        # timed by the transcript only, so the populations differ.
        try:
            data = json.loads(program.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary["program_warning"] = "Cannot read program.json. Showing transcript timings only."
            return summary
        calls = data.get("program", []) if isinstance(data, dict) else data
        if jobs_dir is not None and isinstance(data, dict) and isinstance(data.get("jobs"), list):
            summary["worker"] = worker_summary(jobs_dir, data["jobs"])
            del summary["worker_warning"]
        for field in ("stages_s", "overlap_s", "admission_s"):
            series = defaultdict(lambda: defaultdict(list))
            for item in calls if isinstance(calls, list) else ():
                if not isinstance(item, dict) or not isinstance(item.get(field), dict):
                    continue
                for name, value in item[field].items():
                    series[str(item.get("tool", "unknown"))][name].append(value)
            if series:
                summary["harness_" + field] = {
                    k: {n: _stats(v) for n, v in names.items()} for k, names in series.items()}
    return summary
