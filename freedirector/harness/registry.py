# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The tool registry. Every tool has a name, a description written for an agent and a JSON-schema
`parameters` object; `specs(fmt)` gives them in the shapes OpenAI and Anthropic function calling
and MCP expect, and `call(name, args)` checks the arguments against the schema before running the
tool. Tools are plain functions of keyword arguments that return JSON-serialisable dicts."""
import datetime
import difflib
import json
import re
import sys
import threading
from dataclasses import dataclass
from typing import Callable

from . import timing

GROUPS = {"observe": "Observe", "mask": "Masks", "act": "Act", "verify": "Verify", "jobs": "Jobs"}
FORMATS = ("plain", "openai", "anthropic", "mcp")


class ToolError(ValueError):
    """A request the tool cannot run as given. Preserve measured conflicts for replanning."""

    def __init__(self, *args, conflicts=None, partial=None):
        super().__init__(*args)
        self.conflicts = conflicts
        self.partial = partial


def error_payload(error):
    """Keep the same recovery data on the local and resident harness routes."""
    out = {"error": f"{type(error).__name__}: {error}"}
    if isinstance(error, ToolError) and error.conflicts:
        out["conflicts"] = error.conflicts
    if isinstance(error, ToolError) and error.partial:
        out["partial"] = error.partial
    return out


@dataclass(frozen=True)
class Tool:
    name: str
    group: str
    description: str
    parameters: dict
    fn: Callable

    def spec(self, fmt="plain"):
        if fmt == "plain":
            return {"name": self.name, "group": self.group, "description": self.description,
                    "parameters": self.parameters}
        if fmt == "openai":
            return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                     "parameters": self.parameters}}
        if fmt == "anthropic":
            return {"name": self.name, "description": self.description, "input_schema": self.parameters}
        if fmt == "mcp":
            return {"name": self.name, "description": self.description, "inputSchema": self.parameters}
        raise ValueError(f"unknown spec format {fmt!r}; formats: {', '.join(FORMATS)}")


TOOLS = {}
SHARED = {}
_RECORDING = threading.local()      # .recorders: each with call(tool, arguments, started_at, ended_at, result= or
                                    # error=) for a call and job(job) for a job a call queued
_RUNNING = threading.local()        # .depth: the tools running in this thread (a call inside one is its step)


def recorders():
    """The recorders of the traces open in this thread, its session's: freedirector serve runs two sessions' calls in two threads
    at once, and each session's program holds its own calls only."""
    if not hasattr(_RECORDING, "recorders"):
        _RECORDING.recorders = []
    return _RECORDING.recorders


def now():
    """The wall clock in ISO 8601 with the local time zone, to the millisecond."""
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def shared(title, schema):
    """A reusable schema, shown once by its JSON Schema title in the generated reference."""
    SHARED[title] = schema = {"title": title, **schema}
    return schema


def tool(name, group, description, properties, required=()):
    """Register the decorated function as tool `name`; `properties` are its parameters' schemas."""
    if group not in GROUPS:
        raise ValueError(group)
    parameters = {"type": "object", "properties": properties, "required": list(required),
                  "additionalProperties": False}

    def register(fn):
        if name in TOOLS:
            raise ValueError(f"Tool {name!r} is already registered")
        TOOLS[name] = Tool(name, group, " ".join(description.split()), parameters, fn)
        return fn
    return register


def specs(fmt="plain", named=False):
    """Every tool's spec in `fmt`; with named, each shared type inside a tool's parameters is given by its name only,
    its schema once in types() (for an agent whose system prompt carries them: about half the tokens, nothing cut)."""
    out = [t.spec(fmt) for t in TOOLS.values()]
    if named:
        key = {"openai": "parameters", "anthropic": "input_schema", "mcp": "inputSchema", "plain": "parameters"}[fmt]
        for s in out:
            box = s["function"] if fmt == "openai" else s
            box[key] = by_name(box[key])
    return out


def by_name(schema, top=True):
    """`schema` with every shared type below its top replaced by its name, its own description kept."""
    if isinstance(schema, list):
        return [by_name(v, False) for v in schema]
    if not isinstance(schema, dict):
        return schema
    if not top and "title" in schema:
        own, common = schema.get("description", ""), SHARED[schema["title"]].get("description", "")
        own = "" if own == common else own[:-len(common)].rstrip(": ") if common and own.endswith(common) else own
        ref = f"{'an' if schema['title'][0] in 'aeiou' else 'a'} {schema['title']} (its schema in the system prompt's types)"
        kind = {"type": schema["type"]} if "type" in schema else {}
        return {**kind, "description": f"{own}: {ref}" if own else ref}
    return {k: by_name(v, False) if isinstance(v, (dict, list)) else v for k, v in schema.items()}


def types():
    """Every shared type's schema once, each shared type inside it by name: the reference specs(named=True) needs."""
    return "\n".join(f"{title}: {json.dumps(by_name(s), separators=(',', ':'))}" for title, s in SHARED.items())


def call(name, args=None, dry_run=False):
    """Run tool `name` on `args` (a dict; null values count as absent). With dry_run nothing is
    queued or computed: the tool returns the job it would submit or the steps it would run. A call that
    is not a dry run and does more than read the jobs (status, wait) goes to every program trace open in
    this thread with its result, or with its error if it raised. A call made inside another tool (a chain's
    step) is that tool's part and is not traced on its own: the chain is, once, and a replay re-issues it once."""
    args = _decoded(name, {k: v for k, v in (args or {}).items() if v is not None})
    reads_jobs = name in TOOLS and TOOLS[name].group == "jobs"
    if dry_run or not recorders() or reads_jobs or getattr(_RUNNING, "depth", 0):
        return _run(name, args, dry_run)
    given, started = json.loads(json.dumps(args, default=repr)), now()
    with timing.capture():
        try:
            with timing.stage("other"):
                out = _run(name, args, False)
        except Exception as e:
            _record(name, given, started, error=describe(e))
            raise
        _record(name, given, started, result=out)
    return out


def _decoded(name, args):
    """The arguments with each one the schema wants as an array or object, sent as its JSON text (some models send
    them so), decoded; any other left as given for validate to judge."""
    if name not in TOOLS:
        return args
    return decode_containers(args, TOOLS[name].parameters)


def decode_containers(value, schema):
    """Some providers quote a JSON array or object inside a tool call. Only unpack containers
    in typed fields that cannot take text. Leave malformed values for normal schema validation.
    """
    options = schema.get("anyOf", [schema])
    if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        types = set()
        for option in options:
            kind = option.get("type")
            types.update(kind if isinstance(kind, list) else [kind])
        if None not in types and "string" not in types and types & {"array", "object"}:
            try:
                value = json.loads(value)
            except ValueError:
                return value
    if isinstance(value, (list, dict)):
        kind = "array" if isinstance(value, list) else "object"
        candidates = [s for s in options if s.get("type") == kind]
        if len(candidates) == 1:
            option = candidates[0]
            if kind == "array" and "items" in option:
                return [decode_containers(v, option["items"]) for v in value]
            if kind == "object" and "properties" in option:
                props = option["properties"]
                return {k: decode_containers(v, props[k]) if k in props else v for k, v in value.items()}
    return value


def _run(name, args, dry_run):
    if name not in TOOLS:
        raise ToolError(f"unknown tool {name!r}; tools: {', '.join(TOOLS)}")
    t = TOOLS[name]
    refused = misfit(name, args, t.parameters)
    if refused:
        raise ToolError(refused)
    _RUNNING.depth = getattr(_RUNNING, "depth", 0) + 1
    try:
        return t.fn(**args, dry_run=dry_run)
    finally:
        _RUNNING.depth -= 1


def _record(name, given, started, **outcome):
    """The call in each of this thread's traces. A trace that fails to record it says so on stderr and leaves the
    call's own result or error as it is (a failed write had replaced a call's error with its own)."""
    ended = now()
    for record in recorders():
        try:
            record.call(name, given, started, ended, **outcome)
        except Exception as e:  # noqa: BLE001 (a trace that cannot write leaves the call's outcome as it is)
            print(f"a program trace failed to record {name}: {describe(e)}", file=sys.stderr, flush=True)


def record_job(job):
    """A job a call in this thread has just queued (tools._submit, a chain's steps too) in each of this thread's
    traces, at once: a call cut short (its code stopped, its process ended) still leaves its jobs in its program."""
    for record in recorders():
        try:
            record.job(job)
        except Exception as e:  # noqa: BLE001 (the job is queued whatever its trace writes)
            print(f"a program trace failed to record job {job['id']}: {describe(e)}", file=sys.stderr, flush=True)


def describe(e):
    """An error as programs record it: a tool's own message as it is, any other with its type."""
    return str(e) if isinstance(e, ToolError) else f"{type(e).__name__}: {e}"


def misfit(name, args, parameters):
    """Why `args` are not a call of tool `name` with these parameters, or None: each argument wrong, missing or unknown
    (with the one meant when one is close), then the tool's form."""
    errors = validate(args, parameters)
    return f"{name}: {'; '.join(errors)}. Its form: {form(name, parameters)}" if errors else None


def form(name, parameters):
    """A tool's call as it is written: the arguments it needs, then those it may take."""
    need = list(parameters.get("required", []))
    return f"{name}(" + ", ".join(need + [f"{k}=..." for k in parameters.get("properties", {}) if k not in need]) + ")"


def _is(value, kind):
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, {"object": dict, "array": list, "string": str, "boolean": bool,
                              "null": type(None)}[kind])


def validate(value, schema, path="$", *, _parent=None):
    """Errors of `value` against the schema subset the tools use: type, enum, properties,
    required, additionalProperties, items, minItems, maxItems, minimum, maximum,
    exclusiveMinimum, exclusiveMaximum, minLength, pattern and anyOf."""
    if "anyOf" in schema:
        if all(validate(value, s, path) for s in schema["anyOf"]):
            return [f"{path}: matches none of the allowed forms"]
        return []
    kind = schema.get("type")
    if kind is not None:
        kinds = kind if isinstance(kind, list) else [kind]
        if not any(_is(value, k) for k in kinds):
            hint = (f" (wrap in a list: [{value!r}])"
                    if "array" in kinds and isinstance(value, str) and (schema.get("items") or {}).get("type") == "string"
                    else "")
            return [f"{path}: expected {' or '.join(kinds)}, got {type(value).__name__}{hint}"]
    errors = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        errors += [f"{path}: missing {key!r}" for key in schema.get("required", []) if key not in value]
        for key, v in value.items():
            if key in props:
                errors += validate(v, props[key], f"{path}.{key}", _parent=(path, props))
            elif extra is False:
                if _parent and key in _parent[1]:
                    errors.append(f"{path}: unknown parameter {key!r} (use {_parent[0]}.{key} alongside "
                                  f"{path} instead)")
                    continue
                meant = difflib.get_close_matches(key, props, 1, 0.5)
                errors.append(f"{path}: unknown parameter {key!r} (" + (f"did you mean {meant[0]!r}? " if meant else "")
                              + f"allowed: {', '.join(props)})")
            elif isinstance(extra, dict):
                errors += validate(v, extra, f"{path}.{key}", _parent=(path, props))
    if isinstance(value, list):
        for i, v in enumerate(value):
            errors += validate(v, schema.get("items", {}), f"{path}[{i}]")
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: needs at least {schema['minItems']} items")
        if len(value) > schema.get("maxItems", len(value)):
            errors.append(f"{path}: takes at most {schema['maxItems']} items")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: length {len(value)} is below minLength {schema['minLength']}")
        if "pattern" in schema:
            pat = schema["pattern"]
            # JSON Schema `$` is end-of-string without matching before a trailing newline.
            py_pat = (pat[:-1] + r"\Z") if (pat.endswith("$") and (len(pat) - 1 - len(pat[:-1].rstrip("\\"))) % 2 == 0) else pat
            if not re.search(py_pat, value):
                errors.append(f"{path}: {value!r} does not match pattern {pat!r}")
    if _is(value, "number"):
        if "minimum" in schema and not (value >= schema["minimum"]):
            errors.append(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and not (value <= schema["maximum"]):
            errors.append(f"{path}: {value} is above the maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and not (value > schema["exclusiveMinimum"]):
            errors.append(f"{path}: {value} must be greater than {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and not (value < schema["exclusiveMaximum"]):
            errors.append(f"{path}: {value} must be less than {schema['exclusiveMaximum']}")
    return errors


def markdown():
    """Render each tool and its parameters by group, followed by shared types."""
    out = ["# Tools", "",
           "Generated from the registry (`freedirector tools --format markdown`); the same specs are served as JSON",
           "with `freedirector tools [--format openai|anthropic|mcp]`, by `freedirector serve` (GET /tools) and by `freedirector mcp`.",
           "Run `freedirector call --help` for argument syntax, tracing and dry runs.", ""]
    for group, title in GROUPS.items():
        out += [f"## {title}", ""]
        for t in (t for t in TOOLS.values() if t.group == group):
            out += [f"### `{t.name}`", "", t.description, ""] + _table(t.parameters)
    out += ["## Shared types", "", "Schemas several parameters use; in the JSON specs each parameter carries its "
            "own copy.", ""]
    for title, s in SHARED.items():
        out += [f"### {title}", "", _flat(s["description"]), ""] + (_table(s) if "properties" in s else [])
    return "\n".join(out)


def _flat(text):
    return " ".join(text.split())


def _table(schema):
    rows = ["| parameter | type | description |", "|---|---|---|"]
    for key, s in schema["properties"].items():
        req = " (required)" if key in schema.get("required", ()) else ""
        desc = _flat(s.get("description", ""))
        common = _flat(SHARED[s["title"]]["description"]) if "title" in s else ""
        if common and desc.endswith(common):
            desc = desc[:-len(common)].rstrip(": ")
        desc = desc.replace("|", "\\|")
        rows.append(f"| `{key}`{req} | {_type(s)} | {desc} |")
    return rows + [""]


def _type(schema):
    if "title" in schema:
        return f"[{schema['title']}](#{schema['title'].replace(' ', '-')})"
    if "anyOf" in schema:
        return " or ".join(_type(s) for s in schema["anyOf"])
    kind = schema.get("type", "any")
    if "enum" in schema:
        return " \\| ".join(f"`{v}`" for v in schema["enum"])
    if kind == "array":
        return f"array of {_type(schema.get('items', {}))}"
    return kind if isinstance(kind, str) else " or ".join(kind)
