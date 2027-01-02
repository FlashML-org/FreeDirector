# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""`freedirector agent`: an editing agent of any chat model with function calling behind an OpenAI-compatible endpoint
(OpenRouter, a vLLM or SGLang server of your own, a provider's chat-completions API). The model drives the harness
through function calls, with no shell. Its tools are the harness's own (each run through `freedirector call` in its own process,
so its models are freed when it returns; every real call traced into the session's program, a render submitted and
then waited for; a frames sheet shown to it at once), a viewer for the images the tools write, reading the docs and the
jobs' records, writing files in its folder, and its plan. By default a session offering plan requires it before a
render and refuses finish with open steps. With --autonomous the editor chooses its workflow. A call names files only
in its folder, the takes and the runs. The ordinary --take and --video sessions discover schemas through
edit_recipe and tool_call. Explicit tool lists keep the selected schemas. With --take, the brief is the user's request alone, sent as their
message, and the session's own part of the
system prompt (the take, the folder, the notes, how to finish) is the runner's, and with --max-renders a render past
the cap is refused (a new take from noise as well). Images reach the model as image parts of a user message after
the tool results. Every message is appended to <folder>/transcript.jsonl with its time and token counts, the real
calls to <folder>/program.json, the final report to <folder>/report.md and how the session ended (its final run, its
renders, its cost) to <folder>/outcome.json; run again on the same folder, a session goes on where it stopped.

    freedirector agent <folder> <brief.md> [--model NAME] [--base-url URL] [--api-key-file PATH | --api-key-env VAR]
        [--take JOB] [--max-renders N] [--plan-only | --autonomous] [--code [--api-level pixels]]
        [--effort max] [--extra-body JSON] [--max-tokens N] [--max-cost USD] [--max-turns N] [--max-hours H]
        [--max-nudges N] [--keep-recent N] [--keep-images N]
        [--tools find_shots,frames,...] [--finish-edit] [--dry-run-only] [--docs README.md,docs]
        [--prompt-file <the edit's prompt, fixed for the session>] [--look-prompt-file <flowedit's, fixed>]

The servers run (`freedirector up`); with several workers, FREEDIRECTOR_WORKER names the session's. On OpenRouter, the default
endpoint, the key is --api-key-file's or $OPENROUTER_API_KEY, the effort goes in OpenRouter's reasoning field (max: the
model's highest listed) and the costs OpenRouter reports are counted. Elsewhere a key is sent only when one is named,
an effort other than max goes as reasoning_effort, and --extra-body adds the server's own fields (vLLM's
chat_template_kwargs, OpenRouter's provider, say). A session has no limit but those given: max_tokens goes only with
--max-tokens, and the session runs until the model calls finish unless --max-cost (the costs reported, USD),
--max-turns, --max-hours or --max-nudges (turns in a row with no tool call, each answered with a nudge) ends it, each
counted on when it goes on; --max-hours bounds its final check too (the hours' last tenth, five minutes at most, is
kept for it, and as much before it offers only finish). Every turn sends the whole history as it was said: each
message whole, the reasoning the provider returned (once) and every image message with its images, unless
--keep-recent compacts the older messages or --keep-images sends images in the latest image messages only
(0 sends text and local paths only)."""
import argparse
import base64
import contextlib
import datetime
import errno
import hashlib
import http.client
import importlib.util
import io
import itertools
import json
import os
import re
import stat
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

from freedirector.orchestration import model_timing
from freedirector.runtime import paths
from freedirector.orchestration.check_limit import CheckBudget
from freedirector.runtime.env import ENV, path_env, resolve_chat_config, setting
from freedirector.orchestration.effort import Effort
from freedirector.harness import AUTONOMOUS, TOOLS, ToolError
from freedirector.harness.composition import chains
from freedirector.harness import instructions
from freedirector.harness.composition import layertools
from freedirector.harness.rendering import raw
from freedirector.harness import registry, specs
from freedirector.harness.jobs import (
    OUTPUTS, RENDERS, WAITED, display_proof, editor_args, film_report, layer_owner, made_files, unregistered_role,
    queues_job, wait_args, waited,
)
from freedirector.harness.verification.sheets import MAX_SIDE as MAX_IMAGE

RH = paths.HOME
_INIT_HOME = RH
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # the folder holding this freedirector
CODE = setting("CODE") or ROOT
OPENROUTER = "https://openrouter.ai/api/v1"
RENDERING = set(RENDERS) | set(chains.CHAINS) | {"job"}     # a tool that renders (job: a kind that denoises)
QUEUED = {name for name, t in TOOLS.items() if "wait" in t.parameters["properties"]} | set(chains.CHAINS)
MAX_TEXT = 30000
BLOCK = 20                 # messages the cut between full and cut-short history moves at a time
NUDGE = "Continue with your tools, or call finish with your report if you are done."
RESERVE = 300                       # the most kept at the end of --max-hours for the final run's check, and as much
                                    # before it for a last turn offering only finish (Session.reserve)
TIME_UP = ("Time is up: finish is the only tool left. Call it now with your report and the final run, one of this "
           "session's renders ({renders}), or none if nothing made is kept.")
FIXED = ("\n## The prompts\n\nThis session's prompts are fixed (step 3 of the order is done): {pinned}. Every render "
         "runs under them, whatever the call gives; read them with read_file and write no other. A warning about their "
         "words (old_words) is not yours to fix.\n")
PINNED = {"prompt": "generate, branch, repair, relight, pose branches, place_reference and edit_region render under `{path}`, the take's prompt with the requested changes "
                    "written in",
          "look": "flowedit's prompt is `{path}`, with the looks' words written in (its source's words are the "
                  "source job's own prompt)"}
PINS = {"generate": "prompt", "branch": "prompt", "repair": "prompt", "place_reference": "prompt", "edit_region": "prompt",
        "relight": "prompt", "flowedit": "look", "rotate_subject": "prompt"}
SESSION = """
## This session

The take to edit is `{take}` (its prompt: `job.prompt` in $RH/runs/jobs/{take}/record.json); the user's request is
their message. Write your plan with `plan` before your first render and keep it current. Your folder is `{folder}`
(write_file names are relative to it): keep `notes.md` there, adding after each render its job id, what it changed
and its checks' numbers, before the next call.{cap} After closing all plan steps, call finish with the final run's job id and
your report: each edit, how it was made (its kind and attempt), what your checks measured on the final run, and what
is left.
"""
OPEN_SESSION = """
The take to edit is `{take}`. Your folder is `{folder}`. The user's request is their message.{cap}
Call finish with your report and the chosen final_run from this session. A plan and notes are optional.
"""
OPEN_TOOLS = """
Use edit_recipe(query, raw=true) to find low-level tools. tool_call(name=tool) shows a schema;
add args to run. Recipe edits preview by default; tool_call(recipe=key, args=inputs, dry_run=false)
can run directly. Put dry_run beside args, never inside. Pass returned finish_args with your report.
"""
TAKE_TOOLS = """
Use edit_recipe(query) to choose a method, then tool_call(recipe=key, args=inputs). Recipe edits preview by default.
For low-level operations use edit_recipe(query, raw=true), then tool_call(name=tool) for its schema.
Preview with tool_call(name=tool, dry_run=true, args={...}); never put dry_run inside args.
Prefer the simplest fitting recipe. Reuse prepared arguments. For generated footage start with the
saved trajectory. Use branch and state_ops for object edits, including remove with fill=auto
(a stable visible background plate or kNN plus redraw). Keep original sound and protect other regions.
On imported footage consider same-shot layer controls where available. Inspect overlap and residuals
on a comparison before delivery, even if the reported background coverage is complete.
"""
CAP = (" This session has {n} renders (each generate, branch, flowedit, repair and latent_edit, a probe too); one more "
       "is refused.")
PLAN_ONLY = """
## This session

The take to edit is `{take}` (its prompt: `job.prompt` in $RH/runs/jobs/{take}/record.json); the user's request is
their message. This session only plans, and nothing in it is rendered: read and look at what you need, write your
plan with `plan` (every step you will take, each with its tool, what it must show and the number that passes it),
then call finish with a short report of what you found. Your folder is `{folder}`.
"""
PLAN = """Your plan for the user's request: every step you will take, in order, the whole list again at each call.
Write it once you have read the request, the take's prompt and shots and the cards of the kinds you will use (guide),
before any render (a render is refused until a plan exists), and keep it current as results come in. Each step is
one action with its tool and what it must show, the order of an edit in your instructions made concrete for this
request: each shot's window (find_shots, frames at its cuts); each object over its shot, what it carries and what
stands beside it (detect, the boxes on the sheet); the edit's prompt (the words that change, write_file); each
edit's kind, fields and first try from its card, and its mask (a dry run: the overlay at the shot's start, middle and
end); the probe and what its previews must show; the pass; each edit's check (the job's checks, detect on the pass)
and the number that passes it; the card's next try for each failure; \
the looks; preparing the report. Do not list finish as a step. Close the plan with results before calling finish. \
One step in_progress at
a time; a step done, failed or skipped says in its result what you measured or saw, or why; a failed check adds the
steps of its next try. In a session that can render, finish is refused while a step is pending or in progress."""
PYTHON = ("Run Python in this session's sandbox, where the editing API of your instructions is (open_take, find, show, "
          "ask, reword, the actions and the values they list): its variables stay from one call to the next. It "
          "imports only math, statistics, json, "
          "re, collections, itertools, functools and numpy, and writes files only in your folder. Returns what the "
          "code printed, its error, the calls it left waiting for your decision (each says what to decide and how "
          "to go on: .resolve()), the renders it made and the clips it wrote; the frames it showed come after.")
CODE_SESSION = """
## This session

The take to edit is `{take}`: `take = open_take("{take}")`. The user's request is their message. Every level of the
editing API above is yours: start in words, and use any level, or a method of your own that combines them, whenever
the request needs it. Write your plan with `plan` before your first render and keep it current. Your folder is
`{folder}`: keep `notes.md` there (open() in your code), each render's job id, what it changed and its check, and a
method of your own as you made it.{cap} When you are done, call finish with the final run (a render's job id, or a
clip you wrote) and your report: each edit, the action and knobs (or the method) that made it, what your checks
measured on the final run, and what is left.
"""
CODE_CAP = " This session has {n} renders (each action's render, a probe, a retry and a fix too); one more is refused."
NO_LANDLOCK = ("this machine has no Landlock ABI >= 4, so sandboxed --code execution cannot confine generated Python "
               "to this session (filesystem and TCP confinement): run --code on Linux 6.7+ with Landlock ABI >= 4 "
               "enabled")
CODE_DRY = (" This session renders nothing: every action is a dry run and returns a Preview (its masks and warnings, "
            "not a Run). Write each edit as you would render it, its prompt too, read its preview, then finish with "
            "your report of the edits you made.")
MARKS = {"pending": " ", "in_progress": ">", "done": "x", "failed": "!", "skipped": "-"}
CLOSED = ("done", "failed", "skipped")
STEP = {"type": "object", "additionalProperties": False, "required": ["step", "status"], "properties": {
    "step": {"type": "string", "description": "one action: what you do, with which tool, and what it must show"},
    "status": {"type": "string", "enum": list(MARKS)},
    "result": {"type": "string", "description": "a step done, failed or skipped: what you measured or saw, or why"}}}


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def fn(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": required, "additionalProperties": False}}}


S = {"type": "string"}
DOCS = ("README.md", "docs")
if not setting("CODE") and not os.path.isfile(os.path.join(ROOT, "pyproject.toml")):
    # In a wheel, expose just the bundled guides under the package root.
    CODE = os.path.dirname(os.path.abspath(__file__))
    DOCS = ("edit/agent.md", "harness/agent.md", "harness/guide.md", "video_agent/playbook.md", "video_agent/layers.md")


FINISH_DESC_OPTIONAL = (
    "End the session with your final report and the final run: the job id of one of this "
    "session's renders, a take (take1), or the path of a finished video one of its enabled layer tools or its "
    "code wrote; omit final_run only when no edited result is required."
)
FINISH_DESC_REQUIRED = (
    "End the session with your final report and final_run: the job id of one of this "
    "session's renders, a take (take1), or the path of a finished video one of its enabled layer tools or its "
    "code wrote. Select the best available edited result with final_run even if defects remain."
)


def _with_finish_desc(tools, *, required):
    desc = FINISH_DESC_REQUIRED if required else FINISH_DESC_OPTIONAL
    return [
        {**t, "function": {**t["function"], "description": desc}}
        if t["function"]["name"] == "finish" else t
        for t in tools
    ]


def own_tools(docs, *, autonomous=False):
    """The session's own tools beside the harness's, read_file naming the docs it may read."""
    named = ", ".join(f"$CODE/{d}" for d in docs)
    return [
        fn("view_image", "Show an image a tool wrote (a mask overlay, a zoom sheet, a preview, a seam sheet), by its "
           "path.", {"path": S}, ["path"]),
        fn("read_file", f"Read a text file: the docs ({named}), a job's record ($RH/runs/jobs/<id>/record.json, with "
           "its prompt), a prompt file ($RH/takes/<name>.txt) or a file in your folder.", {"path": S}, ["path"]),
        fn("write_file", "Write a text file in your folder (notes.md, result.json, prompts/<name>.txt), replacing it.",
           {"name": S, "content": S}, ["name", "content"]),
        fn("plan", ("Optional scratch plan. Replace the list; one step in progress at most. "
                    "Give a result for closed steps. Open steps do not block finish." if autonomous else PLAN),
           {"steps": {"type": "array", "items": STEP, "minItems": 1}}, ["steps"]),
        fn("finish", FINISH_DESC_OPTIONAL,
           {"report": S, "final_run": S}, ["report"]),
    ]


FINISHING = tuple(k for k in OUTPUTS if k != "restyle_by_repair")  # The same pixel producers that finish accepts.


def offered(tools, finish_edit):
    """Offer finished pixel outputs only with --finish-edit, and the layer
    tools and relative motion check only where OpenCV is installed. A session editing a take (--take) is offered
    generate too: a new take is the agent's to choose, and counts."""
    hidden = set() if finish_edit else set(FINISHING)
    if importlib.util.find_spec("cv2") is None:
        hidden |= set(layertools.NEEDS_OPENCV) | {"rotate_subject", "check_relative_motion", "place_reference", "edit_region", "check_pass", "hold_static", "check_hold"}
    return [t for t in tools if t["function"]["name"] not in hidden]


def _file_sha256(path):
    try:
        with open(path, "rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    except OSError:
        return None


def _valid_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _regular_file_sha256(path):
    """Return SHA-256 hex digest of a non-symlink regular file, or None."""
    _, sha, err = _open_regular_sha256(path)
    return sha if err is None else None


def _sheet_path_keys(path):
    """Normalized lookup keys for a review sheet path without chasing a replaced leaf symlink."""
    if not isinstance(path, str) or not path or "\x00" in path:
        return ()
    abs_p = os.path.abspath(path)
    parent_real = os.path.join(os.path.realpath(os.path.dirname(abs_p)), os.path.basename(abs_p))
    keys = [abs_p]
    if parent_real != abs_p:
        keys.append(parent_real)
    if not os.path.islink(abs_p):
        real_p = os.path.realpath(abs_p)
        if real_p not in keys:
            keys.append(real_p)
    return tuple(keys)


def _video_packet_sha256(path):
    try:
        import av
        from freedirector.film.soundtrack import _packets, _stamp, _track
        with av.open(str(path)) as c:
            s = _track(c, "video")
            actual = [_stamp(p) for p in _packets(c, s)]
        return hashlib.sha256(b"".join(bytes.fromhex(row[-1]) for row in actual)).hexdigest()
    except Exception:
        return None


_SAME_TIMELINE_KINDS = frozenset({
    "branch", "repair", "flowedit", "latent_edit", "harmonize", "film_plate", "explore",
})
_DIRECT_RENDER_GUIDANCE = (
    "This direct session render has not been run through export_video (no packet/audio export "
    "verification was performed). Inspect the attached comparison sheet beside the source take: "
    "check the actual request, neighboring regions/objects, and frame-to-frame continuity "
    "(including the adjacent final frames). Repair or reselect an earlier candidate only for a "
    "concrete defect; otherwise confirm finish with the canonical job ID."
)
_DIRECT_RENDER_UNAVAILABLE_GUIDANCE = (
    "This direct session render has not been run through export_video (no packet/audio export "
    "verification was performed), and the automatic comparison sheet is unavailable (do not treat "
    "this as visual confirmation). Inspect the candidate render with frames/ask if needed, repair "
    "or reselect for a concrete defect, or confirm finish with the canonical job ID if you are "
    "satisfied with this candidate."
)
_DIRECT_RENDER_LAYER_CHECK = {
    "status": "unknown",
    "met": None,
    "scope": "metadata_only",
    "reason": "no metadata-only layer check for direct session render; inspect the candidate sheet",
}


def _valid_canvas(value):
    return (isinstance(value, (list, tuple)) and len(value) == 3
            and all(type(v) is int and v > 0 for v in value))


def _open_regular_sha256(path, *, expected_real=None, need_sha=True):
    """Open a non-symlink regular file without following symlinks and return (real_path, sha256|None, error)."""
    if not isinstance(path, str) or not path or "\x00" in path:
        return None, None, "invalid file path"
    try:
        lst = os.lstat(path)
    except OSError as err:
        if err.errno == errno.ENOENT:
            return None, None, "file is missing on disk"
        return None, None, f"cannot stat file: {err.strerror or err}"
    if stat.S_ISLNK(lst.st_mode):
        return None, None, "path is a symlink"
    if not stat.S_ISREG(lst.st_mode):
        return None, None, "path is not a regular file"
    real_p = os.path.realpath(path)
    if expected_real is not None and real_p != expected_real:
        return None, None, "path resolves outside its confined location"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as err:
        if err.errno == errno.ELOOP:
            return None, None, "path is a symlink"
        if err.errno == errno.ENOENT:
            return None, None, "file is missing on disk"
        return None, None, f"cannot open file: {err.strerror or err}"
    try:
        with os.fdopen(fd, "rb") as fh:
            fst = os.fstat(fh.fileno())
            if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
                return None, None, "file changed while opening"
            sha = hashlib.file_digest(fh, "sha256").hexdigest() if need_sha else None
    except OSError as err:
        return None, None, f"cannot read file: {err.strerror or err}"
    if os.path.islink(path) or os.path.realpath(path) != real_p:
        return None, None, "path changed while reading"
    return real_p, sha, None


def _video_rate(path):
    """Return positive container average frame rate without decoding frames, or None if unavailable."""
    if not isinstance(path, str) or not path or os.path.islink(path) or not os.path.isfile(path):
        return None
    try:
        import av
        with av.open(path) as container:
            if not container.streams.video:
                return None
            rate = container.streams.video[0].average_rate
            return rate if rate is not None and rate > 0 else None
    except Exception:
        return None


def _requests_audio_preservation(spec):
    """Whether a job spec requests or inherently preserves its source's soundtrack."""
    if not isinstance(spec, dict):
        return False
    if bool(spec.get("keep_audio")):
        return True
    kind = spec.get("kind")
    return (
        kind in ("latent_edit", "flowedit", "film_plate", "relight", "rotate_subject")
        or (kind == "branch" and "flowedit" in spec)
    )


def _confined_audio_signature(path, *, expected_real=None, export_span=None):
    """Extract exact timed audio packet evidence from a confined regular non-symlink media file.

    For a layer export, project the original onto the export's (first, count) frame interval.
    Always read the selected file as-is, including its actual presentation clock.
    Returns (signature, None) on success or (None, error_reason) on failure.
    Signature is ("silent",) when no audio stream exists, or ("audio", header, packets) where:
      - header binds codec parameters, sample clock, channel layout, extradata, and stream timing;
      - packets binds every packet's exact (pts_s, dts_s, duration_s, payload_sha256, is_discard).
    """
    if not isinstance(path, str) or not path or "\x00" in path:
        return None, "invalid media path"
    try:
        lst = os.lstat(path)
    except OSError as err:
        if err.errno == errno.ENOENT:
            return None, "media file is missing on disk"
        return None, f"cannot stat media file: {err.strerror or err}"
    if stat.S_ISLNK(lst.st_mode):
        return None, "media path is a symlink"
    if not stat.S_ISREG(lst.st_mode):
        return None, "media path is not a regular file"
    real_p = os.path.realpath(path)
    if expected_real is not None and real_p != expected_real:
        return None, "media path resolves outside its confined location"
    from fractions import Fraction
    import av
    from freedirector.film.soundtrack import _native_audio_end, _stamp

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as err:
        if err.errno == errno.ELOOP:
            return None, "media path is a symlink"
        if err.errno == errno.ENOENT:
            return None, "media file is missing on disk"
        return None, f"cannot open media file: {err.strerror or err}"
    with os.fdopen(fd, "rb") as fh:
        fst = os.fstat(fh.fileno())
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
            return None, "media file changed while opening"
        try:
            with av.open(fh, mode="r") as container:
                audio_streams = list(container.streams.audio)
                if not audio_streams:
                    sig = ("silent",)
                elif len(audio_streams) != 1:
                    return None, f"expected at most one audio stream, found {len(audio_streams)}"
                else:
                    s = audio_streams[0]
                    cc = s.codec_context
                    codec_name = cc.name if cc is not None else None
                    if not (isinstance(codec_name, str) and codec_name):
                        return None, "missing audio codec name"
                    rate = s.rate
                    if not (type(rate) is int and rate > 0):
                        return None, "missing audio sample rate"
                    cc_rate = cc.sample_rate if cc is not None else None
                    if cc_rate is not None and cc_rate != rate:
                        return None, "inconsistent audio sample rate"
                    tb = s.time_base
                    if tb is None or tb <= 0:
                        return None, "missing audio stream clock"
                    if codec_name == "aac" and tb != Fraction(1, rate):
                        return None, f"AAC audio time base {tb} is not sample clock 1/{rate}"
                    channels = s.channels
                    if not (type(channels) is int and channels > 0):
                        return None, "missing audio channel count"
                    cc_channels = cc.channels if cc is not None else None
                    if cc_channels is not None and cc_channels != channels:
                        return None, "inconsistent audio channel count"
                    if s.start_time is None or s.duration is None or s.duration <= 0:
                        return None, "missing audio stream timing"
                    start, duration = s.start_time * tb, s.duration * tb
                    if export_span is not None:
                        # soundtrack.interval uses a 24 Hz job grid and one AAC packet of decoder overlap.
                        first, count = export_span
                        if codec_name != "aac" or not cc.frame_size:
                            return None, "expected AAC source for a pixel export"
                        offset, length = Fraction(first, 24), Fraction(count, 24)
                        lo = round(offset * rate)
                        hi = _native_audio_end(container, s, offset, length, lo, lo + round(length * rate))
                        start, duration = Fraction(0), (hi - lo) * tb
                    layout = cc.layout.name if getattr(cc, "layout", None) is not None else None
                    fmt = cc.format.name if getattr(cc, "format", None) is not None else None
                    extradata = bytes(cc.extradata) if getattr(cc, "extradata", None) else b""
                    header = (
                        codec_name,
                        cc.codec_tag,
                        cc.profile,
                        rate,
                        tb,
                        channels,
                        layout,
                        fmt,
                        cc.frame_size,
                        extradata,
                        start,
                        duration,
                    )
                    packets = []
                    for p in container.demux(s):
                        if not p.size:
                            continue
                        if (p.pts is None or p.dts is None or p.duration is None or p.duration <= 0
                                or p.time_base is None or p.time_base <= 0):
                            return None, "audio packet lacks timestamp, positive duration, or clock"
                        if p.is_corrupt:
                            return None, "corrupt audio packet"
                        if p.time_base != tb:
                            return None, "audio packet clock differs from stream clock"
                        if export_span is None:
                            packets.append((*_stamp(p), bool(p.is_discard)))
                        elif p.pts + p.duration > lo - cc.frame_size and p.pts < hi:
                            # Shift PTS and DTS together. Only the last packet may be shortened.
                            packets.append(((p.pts - lo) * tb, (p.dts - lo) * tb,
                                            min(p.duration, hi - p.pts) * tb, _stamp(p)[3],
                                            p.pts + p.duration <= lo))
                    if not packets:
                        return None, "audio stream contains no packets"
                    sig = ("audio", header, tuple(packets))
        except Exception as err:  # noqa: BLE001
            return None, f"cannot inspect audio stream ({type(err).__name__}: {err})"
    try:
        after = os.lstat(path)
    except OSError:
        return None, "media path changed while reading"
    if (stat.S_ISLNK(after.st_mode) or not stat.S_ISREG(after.st_mode)
            or (after.st_dev, after.st_ino) != (lst.st_dev, lst.st_ino)
            or os.path.realpath(path) != real_p):
        return None, "media path changed while reading"
    return sig, None


def harness_tools():
    """The harness's tools with each shared type by name (its schema once in the system prompt: system()); the
    harness checks every call against the full schema."""
    out = []
    for s in specs("openai", named=True):
        f = json.loads(json.dumps(s["function"]))
        f["parameters"].setdefault("properties", {})["dry_run"] = {
            "type": "boolean", "description": "check the call and show what it would do, rendering and recording "
            "nothing (an edit list's kinds get their object masks built and checked)"}
        out.append({"type": "function", "function": f})
    return out


def system(brief, *, autonomous=False):
    """The system prompt: the harness's instructions with the shared types the tools name, and the session's brief
    (with --take, the runner's part: SESSION)."""
    return f"{instructions(types=True, autonomous=autonomous)}\n{brief}"


def code_tools(tools):
    """A session that edits by writing code: the python tool, with plan, guide and finish beside it."""
    kept = [t for t in tools if t["function"]["name"] in ("guide", "plan", "finish")]
    return [fn("python", PYTHON, {"code": {**S, "description": "the code to run"}}, ["code"])] + kept


def code_system(brief, level="pixels", *, autonomous=False):
    """The system prompt of a session that writes code: how to work (freedirector/edit/agent.md), the editing API of its
    level in full (from its docstrings) and the session's brief."""
    from freedirector import edit
    if autonomous:
        return f"{AUTONOMOUS}\n\n{edit.reference(level)}\n{brief}"
    with open(os.path.join(os.path.dirname(os.path.abspath(edit.__file__)), "agent.md")) as fh:
        return f"{fh.read()}\n\n{edit.reference(level)}\n{brief}"


def expand_path(path):
    """$RH and $CODE in a path, also written without the $ (RH/..., /RH/...), as some models write them."""
    for var, value in (("RH", RH), ("CODE", CODE)):
        for prefix in (f"${var}", f"/{var}", var):
            if path == prefix or path.startswith(prefix + "/"):
                return value + path[len(prefix):]
    return path


def effective_files(name, wire, *, expand_top=False):
    """Expand managed path aliases inside schema-declared file-bearing containers on a temporary view.
    Leaves arbitrary text fields, open metadata and non-file wire values untouched."""
    if name not in TOOLS or not isinstance(wire, dict):
        return wire
    from freedirector.harness import tools

    view = registry.decode_containers(wire, TOOLS[name].parameters)

    def project(value, is_path=False):
        if isinstance(value, dict):
            return {k: project(v, is_path or k in ("file", "latent_file")) for k, v in value.items()}
        if isinstance(value, list):
            return [project(v, is_path) for v in value]
        if is_path and isinstance(value, str):
            return expand_path(value)
        return value

    result = dict(wire)
    for field, value in view.items():
        if (name == "composite" and field == "tracks") or (name == "rotate_subject" and field == "depth"):
            result[field] = project(value, True)
        elif name == "composite" and field == "cast" and isinstance(value, list) and any(
                isinstance(item, str) for item in value):
            result[field] = [expand_path(item) if isinstance(item, str) else item for item in value]
        elif name == "composite" and field == "subjects" and isinstance(value, list) and any(
                isinstance(item, dict) and (
                    isinstance(item.get("fill"), str)
                    or (isinstance(item.get("cast"), list) and any(isinstance(c, str) for c in item["cast"]))
                ) for item in value):
            result[field] = [
                {
                    **item,
                    **({"fill": expand_path(item["fill"])} if isinstance(item.get("fill"), str) else {}),
                    **({"cast": [expand_path(c) if isinstance(c, str) else c for c in item["cast"]]}
                       if isinstance(item.get("cast"), list) and any(isinstance(c, str) for c in item["cast"]) else {}),
                }
                if isinstance(item, dict) else item
                for item in value
            ]
        elif name == "layer_retouch" and field == "patches" and isinstance(value, list) and any(
                isinstance(item, dict) and isinstance(item.get("plate"), str) for item in value):
            result[field] = [
                {**item, "plate": expand_path(item["plate"])}
                if isinstance(item, dict) and isinstance(item.get("plate"), str) else item
                for item in value
            ]
        elif name == "hold_static" and field == "layers" and isinstance(value, list) and any(
                isinstance(item, dict) and (
                    isinstance(item.get("protect_pixels"), str) or isinstance(item.get("contour"), str)
                ) for item in value):
            result[field] = [
                {
                    **item,
                    **{k: expand_path(item[k]) for k in ("protect_pixels", "contour")
                       if isinstance(item.get(k), str)},
                }
                if isinstance(item, dict) else item
                for item in value
            ]
        elif name == "edit_region" and field == "regions" and isinstance(value, list) and (
                tools._files(value) or any(
                    isinstance(item, dict) and isinstance(item.get("protect_pixels"), str) for item in value)):
            result[field] = [
                {**project(item), "protect_pixels": expand_path(item["protect_pixels"])}
                if isinstance(item, dict) and isinstance(item.get("protect_pixels"), str) else project(item)
                for item in value
            ]
        elif tools._files(value):
            result[field] = project(value)
        elif expand_top and isinstance(value, str):
            result[field] = expand_path(value)
    return result


def inside(path, roots):
    """Whether `path` lies under one of `roots`, after normalizing `..` but without resolving symlinks."""
    p = os.path.abspath(path)
    return any(p == r or p.startswith(r + os.sep) for r in map(os.path.abspath, roots))


def named_roots(folder):
    """The folders a harness call and view_image may name: the session's folder, the takes and the runs; the rest of
    the machine lies outside them."""
    return [folder, os.path.join(RH, "takes"), os.path.join(RH, "runs")]


def present(value):
    """`value` with each null left out, at any depth."""
    if isinstance(value, dict):
        return {k: present(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [present(v) for v in value]
    return value


def strings(value):
    """Every string in a call's arguments, at any depth, those inside an object or array sent as JSON text too (the
    harness decodes such text before the tool reads it: freedirector.harness.registry)."""
    if isinstance(value, str):
        yield value
        if value.lstrip()[:1] in ("{", "["):
            try:
                inner = json.loads(value)
            except ValueError:
                return
            if isinstance(inner, (dict, list)):
                yield from strings(inner)
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


def outside(args, folder):
    """The strings in a harness call's arguments that, read as paths from the session's folder (the harness's working
    directory), leave named_roots; words, queries and job names stay inside the folder."""
    return [s for s in strings(args)
            if not inside(os.path.join(folder, os.path.expanduser(s)), named_roots(folder))]


def unconfined_server():
    """Why code may not run against the harness server FREEDIRECTOR_HARNESS_SERVER names: none, or one that does not
    answer, is not confined to the home (freedirector serve --confine), or requires FREEDIRECTOR_API_KEY."""
    if not ENV.HARNESS_SERVER.value:
        return None
    from freedirector.clients.serve import remote
    try:
        health = remote(ENV.HARNESS_SERVER.value, "/health", timeout=10)
    except ToolError as e:
        return f"the harness server does not answer: {e}"
    if not isinstance(health, dict) or not health.get("confined"):
        return (f"the harness server {ENV.HARNESS_SERVER.value} is not confined to the home (freedirector "
                "serve --confine): code could reach files outside it through the server")
    requires_auth = bool(health["auth"]) if "auth" in health else bool(ENV.API_KEY.value)
    if requires_auth:
        return (f"the harness server {ENV.HARNESS_SERVER.value} requires FREEDIRECTOR_API_KEY, which the --code "
                "sandbox strips from its environment: run --code without FREEDIRECTOR_HARNESS_SERVER or against a "
                "local unauthenticated confined server")
    return None


def _code_refused():
    """Why sandboxed --code execution may not run on this machine or against this harness server, or None."""
    if refused := unconfined_server():
        return refused
    from freedirector.edit import landlock
    abi = landlock.abi()
    min_abi = getattr(landlock, "MIN_ABI", 4)
    if not isinstance(abi, int) or isinstance(abi, bool) or abi < min_abi:
        return NO_LANDLOCK
    return None


def script(args, timeout, stdin=None, cwd=None):
    """Python on `args` in its own process working in `cwd`, on this freedirector wherever that is: its JSON reply.
    With -P, so no module the agent wrote in `cwd` (its folder) is imported in place of one of ours."""
    path = os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH")) if p)
    env = dict(os.environ)
    env.update(path_env(os.environ))
    env["PYTHONPATH"] = path
    r = subprocess.run([sys.executable, "-P", *args], input=stdin, capture_output=True, text=True, timeout=timeout,
                       cwd=cwd, env=env)
    out = r.stdout
    try:
        return json.loads(out[out.index("{"):])
    except ValueError:
        return {"error": (r.stderr or out)[-3000:]} if r.returncode else {"output": out[-MAX_TEXT:]}


def call_tool_cli(name, args, program, dry, folder, timeout=7200):
    """Send a call from the session directory. A resident harness accepts the CLI's request directly.
    Local calls still run in their own process. A separate wait releases the server's GPU lock."""
    server = ENV.HARNESS_SERVER.value

    def send(tool, values, *, trace=None, preview=False, no_wait=False):
        if server:
            from freedirector.cli import call_request
            from freedirector.clients.serve import remote

            try:
                body = call_request(tool, values, dry_run=preview, trace=trace, no_wait=no_wait, cwd=folder)
                return remote(server, "/call", body, timeout=timeout)
            except (ToolError, ValueError, RuntimeError, OSError, http.client.HTTPException) as error:
                return registry.error_payload(error)
        mode = ["--dry-run"] if preview else ["--trace", trace] if trace else []
        return script(["-m", "freedirector.cli", "call", tool, "-", *mode, *(["--no-wait"] if no_wait else [])],
                      timeout, stdin=json.dumps(values), cwd=folder)

    split = queues_job(name, args) and not dry and args.get("wait", True) is not False
    res = send(name, args, trace=None if dry else program, preview=dry, no_wait=split)
    if split and "error" not in res and res.get("job"):
        t_wait = time.monotonic()
        done = send("wait", wait_args(res["job"], args, 5400))
        if program:
            try:
                from freedirector.harness.program import attach_wait
                attach_wait(program, res["job"], time.monotonic() - t_wait, done)
            except OSError:
                pass
        res = waited(res, done)                                          # shrink's cells and overlays kept
    return res


def checked_line(check):
    """What the report ends with: the harness's own check of the final run (Session.final_check)."""
    if check and "unchecked" in check:
        return f"\nThe harness's check of the final run: unchecked ({check['unchecked']}).\n"
    if not check or "checks" not in check:                                     # no final run, or a dry run
        return ""
    word = {True: "met", False: "not met", None: "no verdict"}
    parts = "; ".join(f"{name} {word[c.get('met')]}" + (f" (look {word[c['look_met']]}, motion "
                                                        f"{word[c['motion'].get('met')]})" if "look_met" in c else "")
                      for name, c in check["checks"].items())
    unseen = f"; it could not see {check['unseen']}" if check.get("unseen") else ""
    return f"\nThe harness's check of the final run ({check['request']}): {word[check['met']]}: {parts}{unseen}.\n"


def _image_error(err):
    from PIL import UnidentifiedImageError

    for cls, msg in (
        (UnidentifiedImageError, "not a recognized image format"),
        (FileNotFoundError, "file not found"),
        (PermissionError, "permission denied"),
        (IsADirectoryError, "path is a directory, not an image file"),
    ):
        if isinstance(err, cls):
            return msg
    if isinstance(err, OSError) and err.strerror and err.filename:
        return err.strerror.lower()
    return str(err).strip() or type(err).__name__


def _image_error_note(failed):
    fmt = lambda p: p if isinstance(p, str) and p else repr(p)
    return "Could not load images: " + "; ".join(f"{fmt(p)} ({reason})" for p, reason in failed) + "."


def _load_image_url(path, cache, *, store=False, expected_sha256=None):
    """Validate and JPEG-encode one image path, reusing per-turn `cache` while stat (and optional digest) match."""
    from PIL import Image

    if not isinstance(path, str) or not path or "\x00" in path:
        return None, "invalid image path"
    if expected_sha256 is not None:
        if not _valid_sha256(expected_sha256):
            cache.pop(path, None)
            return None, ("export review sheet lacks a verified byte digest; do not treat it as visual "
                          "confirmation (inspect the delivered MP4 with frames/ask or re-export)")
        if os.path.islink(path):
            cache.pop(path, None)
            return None, ("export review sheet was replaced by a symlink on disk; do not treat it as visual "
                          "confirmation (inspect the delivered MP4 with frames/ask or re-export)")
    stat_sig = lambda s: (s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    try:
        st = os.stat(path)
    except OSError as e:
        cache.pop(path, None)
        return None, _image_error(e)
    if stat.S_ISDIR(st.st_mode):
        cache.pop(path, None)
        return None, "path is a directory, not an image file"
    if not stat.S_ISREG(st.st_mode):
        cache.pop(path, None)
        return None, "not a regular image file"
    sig = stat_sig(st)
    cached = cache.get(path)
    if cached is not None and cached[0] == sig:
        cached_sha = cached[2] if len(cached) >= 3 else None
        if expected_sha256 is None or cached_sha == expected_sha256:
            return cached[1], None
    actual_sha = None
    try:
        if expected_sha256 is not None:
            with open(path, "rb") as fh:
                fst = os.fstat(fh.fileno())
                if not stat.S_ISREG(fst.st_mode):
                    cache.pop(path, None)
                    return None, "not a regular image file"
                sig = stat_sig(fst)
                raw_bytes = fh.read()
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != expected_sha256:
                cache.pop(path, None)
                return None, ("export review sheet changed on disk since export; do not treat it as visual "
                              "confirmation (inspect the delivered MP4 with frames/ask or re-export)")
            src = io.BytesIO(raw_bytes)
        else:
            src = path
        with Image.open(src) as raw:
            im = raw.convert("RGB")
        im.thumbnail((MAX_IMAGE, MAX_IMAGE))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        after = stat_sig(os.stat(path)) if store else None
    except (OSError, Image.DecompressionBombError, ValueError, EOFError, SyntaxError, zlib.error, struct.error) as e:
        cache.pop(path, None)
        return None, _image_error(e)
    if store:
        if after == sig and (expected_sha256 is None or not os.path.islink(path)):
            cache[path] = (after, url, actual_sha)
        else:
            cache.pop(path, None)
    return url, None


def _branch_probe_note(name, args, res, dry=False):
    """Brief feedback for a successful finished prediction-only branch probe."""
    if name != "branch" or dry or not isinstance(res, dict) or res.get("error") or res.get("dry_run"):
        return None
    if res.get("status") not in ("done", "cached"):
        return None
    job = res.get("job")
    if not isinstance(job, str) or not job.strip():
        return None
    if not CheckBudget._prediction_only(res):
        return None
    args = args if isinstance(args, dict) else {}
    edits = args.get("edits")
    stop = args.get("stop")
    base = (
        f"Probe {job} wrote prediction.mp4 only (a preview, not a finished video): "
        f"use view_image on a returned preview sheet if available, not frames({job}). "
    )
    if isinstance(edits, list) and edits and isinstance(stop, int) and not isinstance(stop, bool) and stop > 0:
        return (
            base
            + f"To finish a promising probe, call branch with its edits using resume_from={job}, "
            f"start={stop}, omit stop, and preserve original audio if requested."
        )
    return (
        base
        + "Make a completed edit without stop to produce a finished video.mp4, "
        "preserving original audio if requested."
    )


class Session:
    def __init__(self, a):
        self.a, self.dir, self.images = a, os.path.abspath(a.session), []
        self._image_cache = {}
        self.video = None
        self.harness = {t["function"]["name"] for t in harness_tools()}
        self.allowed = None
        self.offered = {}                         # each offered tool's parameters, by its name
        self.done = self.final_run = None
        self.jobs = []                            # the session's renders, in order
        self.made = set()                         # the videos it made (a layer tool's output, a clip its code wrote)
        self.exported = set()                     # verified export_video deliveries (real paths and exported job IDs)
        self.exported_layers = {}                 # realpath(layer_video) -> realpath(verified exported view)
        self.exported_renders = {}                # realpath(verified edited view) -> ((job, start, frames, preroll, v_frames), pkt_sha, file_sha) | None
        self.native_pixel_exports = {}            # (owner, start, frames) -> {realpath(edited): rec | None}
        self.review_before_finish = False         # per-session opt-in for pre-finish export visual review
        self._review = None
        self._last_turn = False
        self._in_turn = False
        plan = os.path.join(self.dir, "plan.json")
        self.plan = None
        if os.path.isfile(plan):                  # a session going on where it stopped
            with open(plan) as fh:
                self.plan = json.load(fh)
        self.program = os.path.join(self.dir, "program.json")
        self.prompts = {which: os.path.abspath(self.expand(path)) for which, path in
                        (("prompt", a.prompt_file), ("look", a.look_prompt_file)) if path}
        self.docs = list(a.docs)
        self.sandbox = None                       # the code's process, started by its first python call
        hours = getattr(a, "max_hours", None)                              # --max-hours (none: no end)
        self.reserve = self.end = self.deadline = None
        if hours is not None:
            seconds = hours * 3600
            self.reserve = min(RESERVE, seconds / 10)                      # and at most a tenth of the hours
            self.end = time.time() + seconds                               # its final check ended by then
            self.deadline = self.end - (1 if self.autonomous else 2) * self.reserve  # then only finish

    @property
    def autonomous(self):
        return bool(getattr(getattr(self, "a", None), "autonomous", False))

    def needs_plan(self):
        return not self.autonomous and self.plan is None and "plan" in (self.allowed or ())

    def run_code(self, code):
        """Run the agent's code in the session's sandbox under the session's rules: what it printed, its error, the
        calls it left waiting for the agent's decision, the renders it made (counted as the session's) and the clips
        it wrote (finish takes them); the frames it showed are shown next. Its model sees images, so ground leaves the
        pick and its check to it (judge "agent") unless the code says otherwise."""
        from freedirector.edit import landlock, sandbox
        if self.sandbox is None:
            refused = _code_refused()
            if refused:
                return {"error": refused}
            self.sandbox = sandbox.Sandbox(
                self.dir, os.path.join(self.dir, ".scratch"), self.a.api_level,
                drop_env=(getattr(self.a, "api_key_env", None),),
            )
        rules = {"needs_plan": self.needs_plan(), "autonomous": self.autonomous, "max_renders": self.a.max_renders,
                 "renders": list(self.jobs), "dry_run": self.a.dry_run_only or self.a.plan_only, "judge": "agent"}
        out = self.sandbox.run(code, rules, timeout=None if self.deadline is None else
                               max(60.0, self.deadline - time.time()))
        if not isinstance(out, dict):
            self.close()
            return {"error": NO_LANDLOCK}
        if out.get("transport_error"):
            self.close()
            made = self.queued_renders()
            return {"error": out.get("error") or "the sandbox stopped unexpectedly",
                    **({"renders": made} if made else {})}
        applied = out.get("landlock")
        if not isinstance(applied, int) or isinstance(applied, bool) or applied < getattr(landlock, "MIN_ABI", 4):
            self.close()
            return {"error": NO_LANDLOCK}
        made = [j for j in out["renders"] if j not in self.jobs]
        self.jobs += made
        made += self.queued_renders()
        self.made.update(f for c in out.get("calls") or () for f in c.get("made", ()))
        self.made.update(out.get("made") or ())
        self.images += [p for p in out["images"] if os.path.isfile(p)]
        if out.get("calls"):
            os.makedirs(self.dir, mode=0o700, exist_ok=True)
            with open(os.path.join(self.dir, "calls.jsonl"), "a") as fh:
                for c in out["calls"]:
                    fh.write(json.dumps({"time": now(), **c}) + "\n")
        return {**{k: out[k] for k in ("stdout", "error", "waiting", "notes") if out.get(k)},
                **({"renders": made} if made else {}), **({"wrote": out["made"]} if out.get("made") else {}),
                **({"shown": out["images"]} if out["images"] else {})}

    def queued_renders(self):
        """The renders the session's program queued (its jobs) that its job list lacks, added to it: those of a chain
        its code's stop cut short, of a run of code that was ended, of a chain a resident server went on with."""
        from freedirector.harness.program import queued
        new = [j["job"] for j in queued(self.program) if j["kind"] in raw.RENDER_KINDS and j["job"] not in self.jobs]
        new = list(dict.fromkeys(new))
        self.jobs += new
        return new

    def close(self):
        if self.sandbox is not None:
            self.sandbox.close()
            self.sandbox = None

    def final_check(self):
        """The harness's check of the final run (check_final), whatever the report claims of it, in what is left of
        the session's hours (its reserve is kept for it), or with no --max-hours in the call's own time (freedirector); None
        with no final run. A final the harness could not check is unchecked, and says why."""
        if not self.final_run:
            return None
        if self.autonomous:
            return {"unchecked": "automatic check_final disabled (--autonomous)"}
        left = None if self.end is None else self.end - time.time()
        if left is not None and left <= 0:
            return {"unchecked": "no time was left of the session's hours (--max-hours) for check_final"}
        args = {"final": self.final_run, "program": self.program, **({"take": self.a.take} if self.a.take else {})}
        try:
            res = call_tool_cli("check_final", args, self.program, self.a.dry_run_only, self.dir,
                     **({} if left is None else {"timeout": left}))
        except subprocess.TimeoutExpired as e:
            return {"unchecked": f"check_final took longer than its {e.timeout:.0f} s" if left is None else
                    f"check_final took longer than the {left:.0f} s left of the session's hours (--max-hours)"}
        return {"unchecked": f"check_final failed: {res['error']}"} if "error" in res else res

    def expand(self, path):
        """$RH and $CODE in a path, also written without the $ (RH/..., /RH/...), as some models write them."""
        return expand_path(path)

    def expanded(self, value):
        """expand() on every string of a call's arguments, at any depth."""
        if isinstance(value, str):
            return self.expand(value)
        if isinstance(value, dict):
            return {k: self.expanded(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.expanded(v) for v in value]
        return value

    def harness_refusal(self, name, args, dry):
        """Apply session pins to args and check the render policy before starting any dependent work."""
        if name == "rotate_subject" and not queues_job(name, args):
            return None
        refused = self.fixed(name, args) if name in PINS else self.raw_refused() if name == "job" else None
        if refused:
            return refused
        if dry or not raw.rendering(name, args):
            return None
        if self.needs_plan():
            return ("write your plan first (plan): the steps you will take for the request, each with "
                    "its tool and what it must show")
        max_renders = getattr(self.a, "max_renders", 0)
        if not max_renders:
            return None
        need = chains.renders_needed(name, args)
        left = max_renders - len(self.jobs)
        if left <= 0:
            return (f"this session's {max_renders} renders are spent ({', '.join(self.jobs)}): "
                    "call finish with your report")
        if need > left:
            return (f"{name} renders once per seed ({need} here) and this session has {left} left: give "
                    "fewer seeds")
        return None

    def _timing_error(self, name, args):
        """Validate knowable timing contradictions (and chain seeds) before dispatch."""
        if name not in TOOLS:
            return None
        schema = TOOLS[name].parameters
        props = schema["properties"]
        if props.get("shots") is layertools.SHOTS:
            view = registry.decode_containers(args, schema)
            raw_subs = view.get("subjects") if "subjects" in props else None
            bad_subs = raw_subs is not None and (
                not isinstance(raw_subs, list) or any(not isinstance(s, dict) for s in raw_subs)
            )
            has_sub_pins = isinstance(raw_subs, list) and any(
                isinstance(s, dict) and s.get("at") is not None for s in raw_subs
            )
            has_timing = (
                view.get("shots") is not None
                or (props.get("at", {}).get("items") is layertools.S.POINT and view.get("at") is not None)
                or (props.get("keep", {}).get("items") is layertools.S.POINT and view.get("keep") is not None)
                or bad_subs
                or has_sub_pins
            )
            if has_timing:
                checked = {k: v for k, v in view.items() if k not in ("dry_run", "worker") and v is not None}
                errors = registry.validate(checked, dict(schema, required=[]))
                if errors:
                    return f"{name}: {'; '.join(errors)}. Its form: {registry.form(name, schema)}"
                try:
                    from freedirector.video_agent.workflow import layers as va_layers
                    va_layers.check_shots(self.dir, va_layers.shot_owner(name, view), view.get("shots"))
                    layertools.check_point_timing(props, view, folder=self.dir)
                except ToolError as error:
                    return str(error)
            elif name in chains.CHAINS and "seeds" in props and view.get("seeds") is not None:
                errors = registry.validate(view["seeds"], props["seeds"], "$.seeds")
                if errors:
                    return f"{name}: {'; '.join(errors)}. Its form: {registry.form(name, schema)}"
        elif name in ("place_reference", "edit_region"):
            view = registry.decode_containers(args, schema)
            checked = {k: v for k, v in view.items() if k not in ("dry_run", "worker") and v is not None}
            errors = registry.validate(checked, dict(schema, required=[]))
            if errors:
                return f"{name}: {'; '.join(errors)}. Its form: {registry.form(name, schema)}"
            if "first" in checked:
                try:
                    from freedirector.harness.rendering.cinema import check_film_timing
                    check_film_timing(name, checked, folder=self.dir)
                except ToolError as error:
                    return str(error)
        return None

    def _layer_reimport(self, args):
        """A same-grid working layer is not a new master (even if it carries generated audio)."""
        if (not getattr(self.a, "video", None) or not getattr(self.video, "path", None)
                or args.get("noise_from") or args.get("audio_from") or args.get("start_s", 0) != 0
                or args.get("span_s") is not None or not isinstance(args.get("path"), str)):
            return args
        path = os.path.abspath(os.path.join(self.dir, args["path"]))
        if path not in self.made or os.path.islink(path):
            return args
        from freedirector.harness.rendering.film import _import_record
        owner = layer_owner(path, self.program)
        if not owner:
            return args
        master = _import_record(owner)
        if not master or os.path.realpath(master["job"]["path"]) != os.path.realpath(self.video.path):
            return args
        w, h, n = master["canvas"]
        frames = args.get("frames", 141)
        if (type(frames) is not int or frames < 6 or frames not in (n, n - master.get("tail_frames", 0))
                or not n - 17 < frames <= n or (args.get("width", 960), args.get("height", 544)) != (w, h)):
            return args
        import av
        with av.open(path) as movie:
            if not movie.streams.video:
                return args
            stream = movie.streams.video[0]
            if (stream.width, stream.height, stream.frames, stream.average_rate, stream.start_time) != (w, h, n, 24, 0):
                return args
        return dict(args, audio_from=owner)

    def run_tool(self, name, args):
        if self.allowed is not None and name not in self.allowed:
            return {"error": f"{name} is not a tool of this step; its tools: {sorted(self.allowed)}"}
        if name == "python":
            return self.run_code(args["code"])
        if self.video and name in self.video.controls:
            return self.video.call(name, present(args))
        if name in self.harness:
            if name == "frames" and self.video:
                args.setdefault("layout", "compact")
            video_write = self.video and (TOOLS[name].group == "act" or name in {
                "hold_static", "export_video", "export_audio", "check_pass"})
            dry = bool(args.pop("dry_run", False)) or bool(self.a.dry_run_only and (name in QUEUED or video_write))
            if dry:
                self.tool_preview = True
            args.pop("worker", None)
            if name == "job" and raw.spec_of(args) is not None:
                args["spec"] = raw.spec_of(args)              # a spec sent as JSON text, its paths expanded too
            args = self.expanded(args)
            if name != "job" and name in TOOLS:
                args = effective_files(name, args)
            named = outside(args, self.dir)
            if named:
                return {"error": f"a call names files only in your folder, $RH/takes and $RH/runs, not {named[0]}"}
            refused = self.harness_refusal(name, args, dry)
            if refused:
                return {"error": refused}
            timing_err = self._timing_error(name, args)
            if timing_err:
                return {"error": timing_err}
            if self.video and name in ("branch", "repair", "relight") and not dry and args.get("wait", True):
                from freedirector.harness import client, tools
                root = os.path.join(client.OUT, "masks")
                for path in tools._files(args):
                    if isinstance(path, str) and inside(path, [root]) and not os.path.isfile(path):
                        return {"error": f"Missing mask file {path!r}. Copy mask_ref from make_mask on this source "
                                "or check the exact file_spec before submitting."}
            if getattr(self.video, "takes", None):
                from freedirector.video_agent.workflow import subject
                opened = subject.opened(self.video, name, args, dry=dry)
                if opened != args:
                    args = opened
                    named = outside(args, self.dir)
                    if named:
                        return {"error": f"a call names files only in your folder, $RH/takes and $RH/runs, not {named[0]}"}
                    timing_err = self._timing_error(name, args)
                    if timing_err:
                        return {"error": timing_err}
            if name == "import_video":
                args = self._layer_reimport(args)
            if name == "export_video" and args.get("layer_video") is not None:
                if not isinstance(args["layer_video"], str):
                    return {"error": "layer_video takes the path of one finished mp4"}
                raw_layer = args["layer_video"]
                path = os.path.abspath(os.path.join(self.dir, raw_layer))
                owner = layer_owner(path, self.program) if self.a.finish_edit and path in self.made else None
                if not owner:
                    return {"error": self._reject_reason(raw_layer, path, tool="export_video") or
                            "Use a finished layer file from this session and the matching source job. "
                            "For composite give the original job. A raw tint is a preview."}
                if owner != args.get("edited"):
                    real_path = os.path.realpath(path)
                    is_unfinished = self.video is not None and any(
                        src == owner and isinstance(d, str) and os.path.realpath(d) == real_path
                        for src, d in getattr(self.video, "unfinished_layers", ())
                    )
                    action = "manual_export_call" if is_unfinished else "export_call"
                    return {"error": f"This layer uses the timeline and sound of {owner!r}. "
                            f"Use edited={owner!r} with this layer_video or reuse its {action} unchanged."}
                args["layer_video"] = path
            render = raw.rendering(name, args) and not dry
            if self.autonomous and not dry:
                args = editor_args(name, args)
            res = call_tool_cli(name, args, self.program, dry, self.dir)
            if not dry:
                files = made_files(name, res)
                self.made.update(files)
                if name == "export_video" and not res.get("error"):
                    # The exported view goes to the user. Keep the render id for
                    # final checks unless this is a verified pixel delivery.
                    final = (files[0] if files else None) if args.get("layer_video") else args.get("edited")
                    if final and (files or final in self.jobs):
                        res = dict(res, finish_args={"final_run": final})
                    edited_view = (res.get("views") or {}).get("edited")
                    verified_export = bool(
                        isinstance(edited_view, dict) and edited_view.get("packets_verified") is True
                        and res.get("finish_args")
                    )
                    if verified_export:
                        from freedirector.video_agent.workflow import review
                        res = dict(res, next_step=review.VERIFIED_EXPORT_NOTE)
                    self._record_export(res, files, require_verified=False)
                    review_on = self._review_enabled() and verified_export
                    cand_sha = real_edited = None
                    if review_on:
                        edited_p = edited_view.get("path")
                        if isinstance(edited_p, str) and edited_p:
                            real_edited = os.path.realpath(edited_p)
                            cand_sha, _ = self._review_state()["recorded_digests"].get(real_edited, (None, None))
                    if self.autonomous and cand_sha:
                        # Preserve the exact delivery across a restart without making a comparison sheet.
                        res = dict(res, export_review=dict(candidate=real_edited, candidate_sha256=cand_sha,
                                                           canonical_final_run=final, sheet_status="not_requested"))
                    if (self.video is not None and not self.autonomous
                            and (review_on or not getattr(self.video, "_in_subject", False))
                            and not getattr(self.video, "direct", False)
                            and getattr(self.a, "keep_images", None) != 0):
                        self._last_export_sheet_meta = None
                        self._last_export_sheet_error = None
                        self._export_cand_sha = (real_edited, cand_sha) if (real_edited and cand_sha) else None
                        try:
                            ref_err = self._export_reference_error(res, args=args) if review_on else None
                            if ref_err:
                                sheet_path = None
                                self._last_export_sheet_error = ref_err
                            else:
                                sheet_path = self._export_sheet(res)
                        except Exception as err:  # noqa: BLE001 (delivery must not fail if preview sheet cannot render)
                            sheet_path = None
                            self._last_export_sheet_error = f"{type(err).__name__}: {err}"
                        finally:
                            self._export_cand_sha = None
                        if review_on:
                            res = self._attach_export_review(
                                res,
                                sheet_path=sheet_path,
                                sheet_meta=self._last_export_sheet_meta,
                                sheet_error=self._last_export_sheet_error,
                                candidate_sha256=cand_sha,
                            )
                            bound_sheet = (res.get("export_review") or {}).get("sheet")
                            if isinstance(bound_sheet, str) and bound_sheet:
                                self._queue_review_sheet(bound_sheet)
                                res = dict(res, sheet=bound_sheet)
                        elif sheet_path:
                            self.images.append(sheet_path)
                            res = dict(res, sheet=sheet_path)
            if render:
                made_jobs = chains.made_renders(name, res)
                for job in made_jobs:    # a failed render counts; a cached one once
                    if job not in self.jobs:
                        self.jobs.append(job)
                if (made_jobs and self._generated_take_review()
                        and not res.get("error") and res.get("status") != "failed"):
                    self._record_generated_renders(name, args, made_jobs)
                if note := _branch_probe_note(name, args, res, dry=dry):
                    res = dict(res, probe_note=note)
            if name == "rotate_subject" and not dry and res.get("sheet"):
                self.images.append(res["sheet"])
            if name == "frames" and not dry and isinstance(res, dict):
                if res.get("sheet") is not None:
                    self.images.append(res["sheet"])          # a frame sheet is for the model's eyes: shown at once
                elif isinstance(res.get("error"), str):
                    res = self._attach_frames_export_recovery(args, res)
            return res
        if name == "view_image":
            if getattr(self.a, "keep_images", None) == 0:
                return {"error": "image input is disabled (--keep-images 0)"}
            raw_path = args.get("path")
            if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
                return {"error": "view_image requires a valid file path string"}
            p = os.path.abspath(os.path.join(self.dir, self.expand(raw_path)))
            if not inside(p, named_roots(self.dir)):
                return {"error": "only image files in your folder, $RH/takes and $RH/runs can be shown"}
            expected_sha = self._expected_review_sheet_sha(p)
            _, err = _load_image_url(p, self._image_cache, store=True, expected_sha256=expected_sha)
            if err is not None:
                return {"error": f"cannot show {p}: {err}. Provide a valid readable image file (e.g. PNG or JPEG)."}
            self.images.append(p)
            return {"shown": p}
        if name == "read_file":
            p = os.path.abspath(os.path.join(self.dir, self.expand(args["path"])))
            jobs = inside(p, [os.path.join(RH, "runs", "jobs")]) and p.endswith((".json", ".md", ".txt"))
            prompts = inside(p, [os.path.join(RH, "takes")]) and p.endswith(".txt")
            if not jobs and not prompts and not film_report(p, self.program) and not inside(p, [os.path.join(CODE, d) for d in self.docs] + [self.dir]):
                named = ", ".join(f"$CODE/{d}" for d in self.docs)
                return {"error": f"readable: {named}, your folder, the jobs' text records "
                                 "($RH/runs/jobs/<id>/record.json) and the prompt files ($RH/takes/*.txt)"}
            if not os.path.isfile(p):
                return {"error": f"no file {p}: a relative name is from your folder; a job's record is "
                                 "$RH/runs/jobs/<id>/record.json"}
            with open(p) as fh:
                return {"path": p, "text": fh.read()[:MAX_TEXT * 4]}
        if name == "write_file":
            p = os.path.abspath(os.path.join(self.dir, args["name"]))
            if not inside(p, [self.dir]):
                return {"error": "write only inside your folder"}
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as fh:
                fh.write(args["content"])
            return {"written": p, "bytes": len(args["content"])}
        if name == "plan":
            return self.set_plan(args["steps"])
        if name == "finish":
            left = [s["step"] for s in self.plan or [] if s["status"] not in CLOSED]
            if left and not self.autonomous and self.can_render() and not getattr(self, "selecting", False):
                return {"error": f"your plan has {len(left)} open steps (the first: {left[0]}): close each as done, "
                                 "failed or skipped, with its result, then finish"}
            from freedirector.video_agent.workflow import subject
            from freedirector.video_agent.session import takes
            final = args.get("final_run") or None
            if not final and getattr(self, "require_delivery", False):
                return {"error": "Select an edited result with final_run, even if it has remaining defects."}
            from_take = False
            take_name = None
            export_receipt = None
            selected_mp4 = None
            raw_delivery_path = None
            resolved_sha = None
            if final and takes.NAME.fullmatch(final) and hasattr(self.video, "takes"):
                take_name = final
                take = self.video.takes.read(final)
                if not take.get("delivered"):
                    sent = subject.deliver(self.video, take)
                    if sent.get("error"):
                        return {"error": f"{final} could not be delivered: {sent['error']}"}
                    export_receipt = sent
                final = self.video.takes.file(final)
                from_take = True
            needs_export = bool(getattr(self.a, "video", None) and self.video is not None and self.a.finish_edit
                                and "export_video" in getattr(self.video, "names", ()))
            if final and final not in self.jobs:
                path = os.path.abspath(os.path.join(self.dir, self.expand(final)))
                mapped = self._resolve_exported_render(path)
                if mapped:
                    raw_delivery_path = path
                    selected_mp4 = os.path.realpath(path)
                    entry = self.exported_renders.get(selected_mp4)
                    if entry is not None and not os.path.islink(path):
                        resolved_sha = entry[2]
                    final = mapped
            if final and final not in self.jobs:
                path = os.path.abspath(os.path.join(self.dir, self.expand(final)))
                if not self.made_file(path):
                    reason = self._reject_reason(final, path, tool="finish")
                    err = reason or (
                        f"final_run {final} is none of this session's renders: {self.jobs} (nor a video "
                        "it made: a layer tool's output, a clip its code wrote). "
                        "For a latent export_video use the edited job ID. See finish_args on the export.")
                    hint = None if reason else self._native_export_recovery_hint(final)
                    return {"error": err, **({"export_recovery": hint} if hint is not None else {})}
                if needs_export and not from_take and not self._is_exported(path):
                    delivered, export_receipt, err = self._deliver_at_finish(path, is_job=False)
                    if err:
                        return {"error": f"final_run {final} could not be delivered: {err}"}
                    if not delivered:
                        return {"error": f"final_run {final} is an unexported working-grid layer file (wrong frame count, "
                                         "padding, or audio). Export it with export_video (use its export_call, or "
                                         "manual_export_call after visually inspecting an unfinished layer) and pass "
                                         "that delivered path or take name to finish."}
                    path = delivered
                final = path
                raw_delivery_path = path
                selected_mp4 = os.path.realpath(path)
            elif final and needs_export and not from_take and final not in self.exported:
                delivered, export_receipt, err = self._deliver_at_finish(final, is_job=True)
                if err:
                    return {"error": f"final_run {final} could not be delivered: {err}"}
                if not delivered:
                    return {"error": f"final_run {final} is an unexported working-grid render. Run export_video on it first "
                                     "(trimming padding and binding source audio), then pass its finish_args."}
                final = delivered
                vp = ((export_receipt or {}).get("views") or {}).get("edited", {}).get("path")
                if isinstance(vp, str) and vp:
                    raw_delivery_path = vp
                    selected_mp4 = os.path.realpath(vp)
            review_status = None
            if final and self._review_enabled():
                direct_render = False
                live_sha = None
                gen_take_review = self._generated_take_review()
                if not selected_mp4 and final in self.jobs:
                    if gen_take_review:
                        direct_render = True
                        raw_delivery_path, selected_mp4, live_sha, jerr = self._confined_job_video(final)
                        if jerr is not None:
                            return {"error": f"final_run {final} cannot be verified on disk ({jerr}); "
                                             "finish with an intact session render or re-render before finishing."}
                        state = self._review_state()
                        rec_render = state["render_digests"].get(final)
                        if rec_render is not None:
                            rec_path, rec_sha = rec_render
                            if rec_path != selected_mp4 or (rec_sha is not None and rec_sha != live_sha):
                                return {"error": f"final_run {final} was modified or replaced on disk after rendering; "
                                                 "re-render or inspect a valid session render before finishing."}
                        else:
                            state["render_digests"][final] = (selected_mp4, live_sha)
                        audio_err = self._reimport_audio_preservation_error(
                            final, raw_delivery_path, selected_mp4,
                        )
                        if audio_err:
                            return {"error": audio_err}
                    else:
                        rec = self._review_state()["job_exports"].get(final)
                        if rec is not None:
                            raw_delivery_path = rec[0]
                            selected_mp4 = rec[0]
                if selected_mp4 and not direct_render:
                    tamper_err, live_sha = self._verify_delivery_integrity(
                        final, selected_mp4, raw_path=raw_delivery_path, live_sha=resolved_sha,
                    )
                    if tamper_err:
                        return {"error": tamper_err}
                    if gen_take_review:
                        layer_err = self._generated_take_unverified_file_error(
                            final, selected_mp4, raw_path=raw_delivery_path,
                        )
                        if layer_err:
                            return {"error": layer_err}
                        if final in self.jobs:
                            audio_err = self._reimport_audio_preservation_error(
                                final, raw_delivery_path, selected_mp4,
                            )
                            if audio_err:
                                return {"error": audio_err}
                            job_raw, job_real, _, job_verr = self._confined_job_video(final, need_sha=False)
                            if job_verr is not None:
                                return {"error": f"final_run {final} cannot be verified on disk ({job_verr}); "
                                                 "finish with an intact session render or re-render before finishing."}
                            if job_real != selected_mp4:
                                audio_err = self._reimport_audio_preservation_error(
                                    final, job_raw, job_real,
                                )
                                if audio_err:
                                    return {"error": audio_err}
                hold, review_status = self._check_finish_review(
                    final=final,
                    selected_mp4=selected_mp4,
                    take_name=take_name,
                    export_receipt=export_receipt,
                    live_sha=live_sha,
                    direct_render=direct_render,
                )
                if hold is not None:
                    return hold
            # The file evaluator can prove lineage before (not just after) the
            # irreversible commit. A rejected candidate leaves the others open.
            guard = getattr(self, "delivery_guard", None)
            if guard and (problem := guard(final, selected_mp4)):
                return {"error": problem, "invalid_delivery": True}
            # Keep the exact verified export even when final_run names its worker job.
            self.delivery = selected_mp4 if selected_mp4 in self.exported else None
            self.done, self.final_run = args["report"], final
            extra = {"export": export_receipt} if (export_receipt is not None and not from_take) else {}
            if review_status:
                extra["export_review_status"] = review_status
            return {"ok": True, "final_run": final, **extra, **({} if final else {"note": "no final run is recorded"})}
        return {"error": f"unknown tool {name}"}

    def _record_export(self, data, made=(), *, require_verified=True, live=True):
        """Record verified export_video receipts (live or resumed) without losing layer bounds."""
        if not (isinstance(data, dict) and not data.get("error") and not data.get("dry_run")
                and data.get("executed") is not False and "recipes" not in data and "parameters" not in data):
            return False
        views = data.get("views") or {}
        edited_view = views.get("edited")
        vp = edited_view.get("path") if isinstance(edited_view, dict) else None
        verified = (isinstance(edited_view, dict) and edited_view.get("packets_verified") is True
                    and bool(data.get("edited")))
        if require_verified and not verified:
            if isinstance(vp, str):
                real_vp = os.path.realpath(vp)
                self.exported_renders.pop(real_vp, None)
                self._invalidate_native_pixel_export(real_vp)
                self._invalidate_review_export(real_vp)
            return False
        self.exported.update(os.path.realpath(m) for m in (made or ()) if isinstance(m, str))
        if isinstance(vp, str):
            vp_is_link = os.path.islink(vp)
            real_vp = os.path.realpath(vp)
            if not verified:
                self._invalidate_native_pixel_export(real_vp)
                self._invalidate_review_export(real_vp)
            self.exported.add(real_vp)
            lv = data.get("layer_video")
            is_layer = isinstance(lv, str) and bool(lv)
            review_enabled = self._review_enabled()
            native_take = is_layer and verified and self._native_take_finish_edit()
            v_info = edited_view.get("video") if isinstance(edited_view.get("video"), dict) else {}
            pkt_sha = v_info.get("packet_hashes_sha256")
            pkt_sha = pkt_sha if isinstance(pkt_sha, str) and pkt_sha else None
            native_render_ok = False
            if not is_layer:
                other_views = {os.path.realpath(v["path"]) for k, v in views.items()
                               if k != "edited" and isinstance(v, dict) and isinstance(v.get("path"), str)}
                fr_name = (data.get("finish_args") or {}).get("final_run")
                native_render_ok = bool(
                    verified and data.get("edited") in self.jobs and real_vp not in other_views
                    and fr_name in (None, data["edited"])
                )
            native_pixel_meta = (
                self._classify_native_pixel_export(data, views, vp, real_vp, lv) if native_take else None
            )
            native_pixel_ok = bool(native_pixel_meta and native_pixel_meta[0])
            file_sha = None
            if live and verified and not vp_is_link:
                if native_pixel_ok:
                    file_sha = _regular_file_sha256(os.path.abspath(vp))
                elif (review_enabled or native_render_ok) and os.path.isfile(real_vp):
                    file_sha = _file_sha256(real_vp)
            if verified and review_enabled:
                state = self._review_state()
                if live and vp_is_link:
                    state["symlink_exports"].update(_sheet_path_keys(vp))
                    state["symlink_exports"].add(real_vp)
                rec_file_sha = file_sha
                prev_dig = state["recorded_digests"].get(real_vp)
                if rec_file_sha is None and isinstance(prev_dig, tuple):
                    rec_file_sha = prev_dig[0]
                state["recorded_digests"][real_vp] = (rec_file_sha, pkt_sha)
                state["export_receipts"][real_vp] = data
                if not is_layer and not self._generated_take_review() and data.get("edited") in self.jobs:
                    state["job_exports"][data["edited"]] = (real_vp, rec_file_sha or pkt_sha or "")
            if is_layer:
                self.exported_renders.pop(real_vp, None)
                src = str(data.get("edited") or "")
                start, frames = data.get("start"), data.get("frames")
                rec = (real_vp, src, start if isinstance(start, int) else None,
                       frames if isinstance(frames, int) else None)
                self.exported_layers.setdefault(os.path.realpath(lv), set()).add(rec)
                if native_pixel_meta is not None:
                    self._record_native_pixel_export(native_pixel_meta, live=live, file_sha=file_sha)
            elif native_render_ok:
                start = data.get("start") if isinstance(data.get("start"), int) else None
                frames = data.get("frames") if isinstance(data.get("frames"), int) else None
                preroll = data.get("preroll") if isinstance(data.get("preroll"), int) else None
                v_frames = v_info.get("frames") if isinstance(v_info.get("frames"), int) else None
                ident = (data["edited"], start, frames, preroll, v_frames)
                prev = self.exported_renders.get(real_vp, False)
                if prev is False:
                    self.exported_renders[real_vp] = (ident, pkt_sha, file_sha)
                elif prev is None or prev[0] != ident or (prev[2] and file_sha and prev[2] != file_sha):
                    self.exported_renders[real_vp] = None
                elif prev[1] is None and pkt_sha is not None:
                    self.exported_renders[real_vp] = (ident, pkt_sha, prev[2] or file_sha)
            else:
                self.exported_renders.pop(real_vp, None)
        fr = (data.get("finish_args") or {}).get("final_run")
        if isinstance(fr, str):
            self.exported.add(os.path.realpath(fr) if os.path.isabs(fr) else fr)
        if data.get("edited") and not data.get("layer_video"):
            self.exported.add(data["edited"])
        return True

    def _is_generated_take_finish_session(self):
        """Whether this session is a non-direct generated native Take with pixel --finish-edit enabled."""
        a = getattr(self, "a", None)
        if a is None or getattr(a, "video", None):
            return False
        take_id = getattr(a, "take", None)
        if not (isinstance(take_id, str) and take_id):
            return False
        if (not getattr(a, "finish_edit", False) or getattr(a, "dry_run_only", False)
                or getattr(a, "plan_only", False) or getattr(a, "code", False) or getattr(a, "tools", None)):
            return False
        box = getattr(self, "video", None)
        if box is None or getattr(box, "direct", False):
            return False
        from freedirector.video_agent import Take
        if not isinstance(box, Take):
            return False
        return getattr(getattr(box, "planner", None), "origin", None) == "generated"

    def _native_take_finish_edit(self):
        """Whether this session is a generated native Take with pixel finish editing and export_video enabled."""
        return self._is_generated_take_finish_session() and "export_video" in getattr(self.video, "names", ())

    def _native_pixel_exports(self):
        store = getattr(self, "native_pixel_exports", None)
        if not isinstance(store, dict):
            store = {}
            self.native_pixel_exports = store
        return store

    def _invalidate_native_pixel_export(self, real_vp):
        store = getattr(self, "native_pixel_exports", None)
        if not isinstance(store, dict):
            return
        for bucket in store.values():
            if real_vp in bucket:
                bucket[real_vp] = None

    def _invalidate_review_export(self, real_vp):
        state = getattr(self, "_review", None)
        if not isinstance(state, dict):
            return
        state["recorded_digests"].pop(real_vp, None)
        state["by_path"].pop(real_vp, None)
        state["export_receipts"].pop(real_vp, None)

    def _parse_exports_edited_path(self, raw_path, *, allow_existing=False, require_subdir=False):
        """Parse an edited.mp4 path strictly under client.OUT/exports/<owner>/<start>-<end>[/<dir>]/edited.mp4."""
        if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
            return None
        expanded = self.expand(raw_path)
        if expanded.endswith(os.sep) or (os.altsep and expanded.endswith(os.altsep)):
            return None
        abs_p = os.path.abspath(os.path.join(self.dir, expanded))
        if not allow_existing and (os.path.lexists(abs_p) or os.path.exists(abs_p)):
            return None
        from freedirector.harness import client
        exports_abs = os.path.abspath(os.path.join(client.OUT, "exports"))
        if os.path.islink(exports_abs):
            return None
        exports_real = os.path.realpath(exports_abs)
        if inside(abs_p, [exports_abs]):
            matched_root = exports_abs
        elif exports_real != exports_abs and inside(abs_p, [exports_real]):
            matched_root = exports_real
        else:
            return None
        if abs_p == matched_root or not inside(os.path.realpath(abs_p), [exports_real]):
            return None
        rel = os.path.relpath(abs_p, matched_root)
        parts = rel.split(os.sep)
        valid_lens = (4,) if require_subdir else (3, 4)
        if len(parts) not in valid_lens or parts[-1] != "edited.mp4":
            return None
        owner = parts[0]
        if not client.ID.fullmatch(owner):
            return None
        lo_s, sep, hi_s = parts[1].partition("-")
        if not sep or not (lo_s.isascii() and lo_s.isdigit() and hi_s.isascii() and hi_s.isdigit()):
            return None
        start, end = int(lo_s), int(hi_s)
        if f"{start}-{end}" != parts[1] or not (0 <= start < end):
            return None
        cur = matched_root
        for part in parts:
            cur = os.path.join(cur, part)
            if os.path.islink(cur):
                return None
        return abs_p, owner, start, end - start

    def _classify_native_pixel_export(self, data, views, vp, real_vp, lv):
        """Return (native_pixel_ok, owner, start, frames, abs_vp, real_vp, abs_lv, fr_name) or None."""
        from freedirector.harness import client
        owner = data.get("edited")
        start, frames = data.get("start"), data.get("frames")
        if not (isinstance(owner, str) and client.ID.fullmatch(owner)
                and type(start) is int and type(frames) is int and start >= 0 and frames > 0):
            return None
        abs_vp = os.path.abspath(vp)
        abs_lv = os.path.abspath(lv)
        other_views = {os.path.realpath(v["path"]) for k, v in views.items()
                       if k != "edited" and isinstance(v, dict) and isinstance(v.get("path"), str)}
        fr_name = (data.get("finish_args") or {}).get("final_run")
        parsed = self._parse_exports_edited_path(abs_vp, allow_existing=True, require_subdir=True)
        owner_ok = owner == self.a.take or owner in self.jobs
        native_pixel_ok = bool(
            owner_ok
            and not isinstance(views.get("recon"), dict)
            and real_vp not in other_views
            and parsed == (abs_vp, owner, start, frames)
            and isinstance(fr_name, str) and os.path.abspath(fr_name) == abs_vp and os.path.realpath(fr_name) == real_vp
        )
        return native_pixel_ok, owner, start, frames, abs_vp, real_vp, abs_lv, fr_name

    def _record_native_pixel_export(self, meta, *, live, file_sha=None):
        """Record a verified current-session pixel export_video with immutable byte identity for native Take."""
        native_pixel_ok, owner, start, frames, abs_vp, real_vp, abs_lv, fr_name = meta
        store = self._native_pixel_exports()
        bucket = store.setdefault((owner, start, frames), {})
        if not live:
            if native_pixel_ok:
                bucket.setdefault(real_vp, {
                    "live": False,
                    "path": abs_vp,
                    "real_path": real_vp,
                    "final_run": fr_name,
                    "owner": owner,
                    "start": start,
                    "frames": frames,
                    "layer_video": abs_lv,
                    "sha256": None,
                })
            else:
                bucket[real_vp] = None
            return
        if not (native_pixel_ok and _valid_sha256(file_sha)):
            bucket[real_vp] = None
            return
        new_rec = {
            "live": True,
            "path": abs_vp,
            "real_path": real_vp,
            "final_run": fr_name,
            "owner": owner,
            "start": start,
            "frames": frames,
            "layer_video": abs_lv,
            "sha256": file_sha,
        }
        prev = bucket.get(real_vp, False)
        if prev is False:
            bucket[real_vp] = new_rec
        elif prev is None:
            pass
        elif not prev.get("live") and prev.get("layer_video") == abs_lv and prev.get("path") == abs_vp:
            bucket[real_vp] = new_rec
        elif prev.get("sha256") == file_sha and prev.get("layer_video") == abs_lv and prev.get("path") == abs_vp:
            bucket[real_vp] = new_rec
        else:
            bucket[real_vp] = None

    def _native_export_recovery_hint(self, raw_path):
        """Return a read-only recovery hint when a nonexistent exports edited path matches one live verified export."""
        if not self._native_take_finish_edit():
            return None
        parsed = self._parse_exports_edited_path(raw_path, allow_existing=False, require_subdir=False)
        if parsed is None:
            return None
        req_abs, req_owner, req_start, req_frames = parsed
        if req_owner != self.a.take and req_owner not in self.jobs:
            return None
        store = getattr(self, "native_pixel_exports", None)
        bucket = store.get((req_owner, req_start, req_frames)) if isinstance(store, dict) else None
        if not isinstance(bucket, dict) or len(bucket) != 1:
            return None
        rec = next(iter(bucket.values()))
        if not isinstance(rec, dict) or not rec.get("live"):
            return None
        cand_path = rec.get("path")
        cand_real = rec.get("real_path")
        cand_final = rec.get("final_run")
        cand_layer = rec.get("layer_video")
        cand_sha = rec.get("sha256")
        if not (all(isinstance(v, str) and v for v in (cand_path, cand_real, cand_final, cand_layer))
                and _valid_sha256(cand_sha)):
            return None
        if req_abs == cand_path or os.path.realpath(req_abs) == cand_real:
            return None
        if cand_real not in self.exported or not self.made_file(cand_path):
            return None
        if cand_layer not in self.made and os.path.realpath(cand_layer) not in {os.path.realpath(m) for m in self.made}:
            return None
        if self._parse_exports_edited_path(cand_path, allow_existing=True, require_subdir=True) != (
                cand_path, req_owner, req_start, req_frames):
            return None
        if os.path.realpath(cand_path) != cand_real:
            return None
        try:
            if layer_owner(cand_layer, self.program) != req_owner:
                return None
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if unregistered_role(cand_path, self.program) not in (None, "exported_delivery"):
            return None
        if _regular_file_sha256(cand_path) != cand_sha:
            return None
        return {
            "edited_path": cand_path,
            "finish_args": {"final_run": cand_final},
            "owner": req_owner,
            "interval": [req_start, req_start + req_frames],
            "note": (
                "Read-only hint: the requested path does not exist and was not substituted. "
                "One current-session verified pixel export_video matches this owner and interval; "
                "pass edited_path to a new frames call to inspect it, or pass finish_args.final_run "
                "explicitly to finish if you choose it."
            ),
        }

    def _attach_frames_export_recovery(self, args, res):
        """Attach a read-only recovery hint when frames failed on a missing exported edited file."""
        if not self._native_take_finish_edit():
            return res
        raw_video = args.get("video")
        if not isinstance(raw_video, str) or not raw_video or "\x00" in raw_video:
            return res
        abs_video = os.path.abspath(os.path.join(self.dir, raw_video))
        raw_ref = args.get("ref")
        if isinstance(raw_ref, str) and raw_ref:
            if raw_ref == raw_video or os.path.abspath(os.path.join(self.dir, raw_ref)) == abs_video:
                return res
        err = res.get("error")
        if err not in (f"no video at {raw_video}", f"ToolError: no video at {raw_video}",
                       f"no video at {abs_video}", f"ToolError: no video at {abs_video}"):
            return res
        hint = self._native_export_recovery_hint(raw_video)
        return dict(res, export_recovery=hint) if hint is not None else res

    def _generated_take_unverified_file_error(self, final, selected_mp4, *, raw_path=None):
        """Reject unexported raw layer or unverified files on generated Take sessions with review enabled."""
        state = self._review_state()
        real_mp4 = os.path.realpath(selected_mp4)
        if real_mp4 in state["recorded_digests"] or real_mp4 in state["by_path"]:
            # A verified pixel export copied audio from its layer owner, which may itself
            # be a reimported render. Check the selected MP4, not today's working video.
            receipt = state["export_receipts"].get(real_mp4, {})
            owner = receipt.get("edited")
            if receipt.get("layer_video") and owner != self.a.take:
                if owner not in self.jobs:
                    return ("Cannot establish audio preservation for this layer's owner. Use export_video "
                            "on a composite owned by the original take or a render from this session.")
                return self._reimport_audio_preservation_error(
                    owner, raw_path, real_mp4, export_span=(receipt.get("start"), receipt.get("frames")),
                )
            return None
        from freedirector.harness import client
        if inside(real_mp4, [os.path.join(client.OUT, "animation")]):
            return None
        abs_raw = os.path.abspath(raw_path) if isinstance(raw_path, str) and raw_path else None
        owner = None
        if abs_raw and not os.path.islink(abs_raw) and abs_raw in self.made:
            try:
                cand_owner = layer_owner(abs_raw, self.program)
            except (OSError, ValueError, KeyError, TypeError):
                cand_owner = None
            if (isinstance(cand_owner, str) and client.ID.fullmatch(cand_owner)
                    and (cand_owner == self.a.take or cand_owner in self.jobs)):
                owner = cand_owner
        if owner:
            return (
                f"final_run {final} is an unexported raw layer video (no export_video verification or proof of "
                "audio preservation; cannot finish with a silent intermediate). Export this layer with its "
                f"authorized original audio source via export_video (edited={owner!r}, layer_video={abs_raw!r}), "
                "inspect the verified edited MP4, and explicitly call finish with that verified edited MP4."
            )
        return (
            f"final_run {final} is not a verified export_video delivery (no packet/audio export verification "
            "or proof of audio preservation; cannot finish with a silent intermediate). Export an authorized "
            "session layer with its authorized original audio source via export_video, inspect the verified "
            "edited MP4, and explicitly call finish with that verified edited MP4."
        )

    def _expected_render_span(self, job_id):
        """Return (first, frames) when the session has a recorded delivery span for `job_id`, else None."""
        if self.video is None or not getattr(self.video, "folder", None):
            return None
        from freedirector.video_agent.recipes.bind import span
        plan = span(self.video.folder, job_id)
        if not plan:
            from freedirector.harness.rendering.film import _import_record
            try:
                owner = _import_record(job_id)
            except ToolError:
                owner = None
            if owner and isinstance(owner.get("job"), dict) and owner["job"].get("id"):
                plan = span(self.video.folder, owner["job"]["id"])
        if (isinstance(plan, dict) and isinstance(plan.get("first"), int)
                and isinstance(plan.get("end"), int) and plan["end"] > plan["first"]):
            return plan["first"], plan["end"] - plan["first"]
        return None

    def _resolve_exported_render(self, path):
        """Normalize an exact verified native export_video views.edited.path back to its canonical session job ID.
        Rejects missing, replaced, displaced/ambiguous, unverified, original/recon, unrelated, or wrong-interval paths."""
        real = os.path.realpath(path)
        entry = self.exported_renders.get(real)
        if entry is None:
            return None
        (mapped, start, frames, preroll, v_frames), pkt_sha, file_sha = entry
        if mapped not in self.jobs or not os.path.isfile(path):
            return None
        if file_sha is not None and _file_sha256(path) != file_sha:
            return None
        if pkt_sha is not None and _video_packet_sha256(path) != pkt_sha:
            return None
        expected = self._expected_render_span(mapped)
        if expected is not None:
            if start is not None and frames is not None:
                if (start, frames) != expected:
                    return None
            elif preroll is not None and v_frames is not None:
                if (preroll, v_frames) != expected:
                    return None
            else:
                return None
        return mapped

    def _bound_layer_delivery(self, target, real, recs=()):
        """Return expected (source, start, frames) for `target` when bound via layer_exports or a session span."""
        from freedirector.video_agent.recipes.bind import span
        handle_key = getattr(self.video, "layer_exports", {}).get(real)
        if handle_key:
            try:
                saved = self.video.handles.read(handle_key)
            except ToolError:
                saved = None
            inputs = saved.get("value") if isinstance(saved, dict) else None
            if (isinstance(saved, dict) and saved.get("tool") == "export_video" and isinstance(inputs, dict)
                    and os.path.realpath(str(inputs.get("layer_video", ""))) == real):
                return inputs.get("edited"), inputs.get("start"), inputs.get("frames")
        src = layer_owner(target, self.program)
        if not src and recs:
            srcs = {r[1] for r in recs if r[1]}
            src = next(iter(srcs)) if len(srcs) == 1 else None
        if src:
            plan = span(self.video.folder, src)
            if (isinstance(plan, dict) and isinstance(plan.get("first"), int)
                    and isinstance(plan.get("end"), int) and plan["end"] > plan["first"]):
                return src, plan["first"], plan["end"] - plan["first"]
        return None

    def _deliver_at_finish(self, target, *, is_job):
        """Narrow validated delivery at finish for:
        1. an exact unambiguous already-exported layer alias matching the bound source and interval when available
           (coalescing identical repeated receipts; never last-writer-wins across differing bounds),
        2. an eligible finished raw layer with a unique pre-bound session export_call (never drafts/unfinished), or
        3. an eligible completed derived edit job with an exact session-owned delivery span (never imports)."""
        if self.video is None or self.a.dry_run_only:
            return None, None, None
        if not is_job:
            real = os.path.realpath(target)
            # 1. Unambiguous same-artifact already-exported alias (0 extra work; explicit exported views stay legal)
            recs = {r for r in self.exported_layers.get(real, ())
                    if os.path.isfile(r[0]) and r[0] in self.exported}
            if recs:
                identities = {(r[1], r[2], r[3]) for r in recs}
                views = {r[0] for r in recs}
                if len(identities) > 1 or len(views) > 1:
                    return None, None, (f"layer {os.path.basename(target)} was exported more than once with different "
                                        "bounds or views; pass the exact exported view path from export_video to finish")
                vp, src, start, frames = next(iter(recs))
                if not src or start is None or frames is None:
                    return None, None, (f"exported view for {os.path.basename(target)} lacks explicit source and "
                                        "interval bounds; pass the exact exported view path to finish")
                expected = self._bound_layer_delivery(target, real, recs)
                if expected is not None and (src, start, frames) != expected:
                    exp_src, exp_start, exp_frames = expected
                    return None, None, (f"exported view for {os.path.basename(target)} covers {src}[{start}..{start + frames}), "
                                        f"not the bound delivery {exp_src}[{exp_start}..{exp_start + exp_frames}); "
                                        "pass the exact exported view path to finish if that trim is intended")
                return vp, None, None
            # 2. Eligible finished layer with unique pre-bound export_call (never draft_tint / unfinished_layers)
            unfinished = {os.path.realpath(d) for _, d in getattr(self.video, "unfinished_layers", ()) if isinstance(d, str)}
            if real in unfinished:
                return None, None, None
            handle_key = getattr(self.video, "layer_exports", {}).get(real)
            if not handle_key:
                return None, None, None
            try:
                saved = self.video.handles.read(handle_key)
            except ToolError as err:
                return None, None, str(err)
            inputs = saved.get("value") if isinstance(saved, dict) else None
            if (saved.get("tool") != "export_video" or not isinstance(inputs, dict)
                    or os.path.realpath(str(inputs.get("layer_video", ""))) != real
                    or layer_owner(target, self.program) != inputs.get("edited")):
                return None, None, None
            exp = self.run_tool("export_video", dict(inputs))
            if exp.get("error"):
                return None, None, exp["error"]
            vp = (exp.get("views") or {}).get("edited", {}).get("path")
            if isinstance(vp, str) and os.path.isfile(vp):
                return os.path.realpath(vp), exp, None
            return None, None, "export_video did not return a verified edited view"

        # 3. Completed derived edit job with an exact session-owned delivery span (never unedited import)
        from freedirector.harness import client
        from freedirector.harness.rendering.film import _import_record
        from freedirector.video_agent.recipes.bind import span
        rec = client.record(target)
        if not rec or (rec.get("job") or {}).get("kind") == "import":
            return None, None, None
        try:
            owner = _import_record(target)
            if owner is None:
                return None, None, None
        except ToolError:
            return None, None, None
        plan = span(self.video.folder, target) or span(self.video.folder, owner["job"]["id"])
        if not isinstance(plan, dict) or "first" not in plan or "end" not in plan:
            return None, None, None
        first, end = plan["first"], plan["end"]
        if not (isinstance(first, int) and isinstance(end, int) and end > first):
            return None, None, None
        exp = self.run_tool("export_video", {"edited": target, "start": first, "frames": end - first})
        if exp.get("error"):
            return None, None, exp["error"]
        if target in self.exported:
            return target, exp, None
        return None, None, "export_video did not verify the selected render"

    def _is_exported(self, path):
        """Whether `path` (absolute) is a verified delivery (export_video view, delivered take, or hold_static)."""
        real = os.path.realpath(path)
        if real in self.exported or path in self.exported:
            return True
        from freedirector.harness import client
        if inside(real, [os.path.join(client.OUT, "animation")]):
            return True
        if self.video is not None and hasattr(self.video, "takes"):
            for name in self.video.takes.names():
                delivered = self.video.takes.read(name).get("delivered")
                if delivered and os.path.realpath(delivered) == real:
                    return True
        return False

    @contextlib.contextmanager
    def tool_turn(self, last_turn=None):
        """Scope one model reply's tool calls so same-reply finish holds share a turn boundary."""
        prev_in_turn = getattr(self, "_in_turn", False)
        prev_last_turn = getattr(self, "_last_turn", False)
        if last_turn is not None:
            self._last_turn = bool(last_turn)
        if not prev_in_turn:
            state = getattr(self, "_review", None)
            if isinstance(state, dict):
                state["reply_held"].clear()
        self._in_turn = True
        try:
            yield self
        finally:
            self._in_turn = prev_in_turn
            if not prev_in_turn:
                state = getattr(self, "_review", None)
                if isinstance(state, dict):
                    state["reply_held"].clear()
            if last_turn is not None:
                self._last_turn = prev_last_turn

    def _review_state(self):
        """Lazily initialize per-session pre-finish review tracking (safe on Session.__new__)."""
        state = getattr(self, "_review", None)
        if not isinstance(state, dict):
            state = {
                "candidates": {},          # key -> candidate metadata dict
                "by_path": {},             # real_mp4 -> latest export key
                "job_exports": {},         # job_id -> latest (real_mp4, digest) for --video exports
                "recorded_digests": {},    # real_mp4 -> (file_sha | None, pkt_sha | None)
                "render_digests": {},      # job_id -> (real_mp4, file_sha) for generated-take direct renders
                "render_sources": {},      # job_id -> (kind, source_job_id | None)
                "audio_requests": {},      # preservation requested: job_id -> explicit source id or None
                "symlink_exports": set(),  # normalized path keys for exports observed as symlinks
                "export_receipts": {},     # real_mp4 -> latest verified export_video receipt dict
                "sheet_to_keys": {},       # norm_sheet_path -> list[key]
                "sheet_digests": {},       # norm_sheet_path -> expected sheet sha256 ("" if unbound)
                "shown": set(),            # set[key] encoded by image_message()
                "unavailable_held": set(), # set[key] held once when sheet could not render
                "unavailable_failed": set(),  # set[key] whose sheet failed to load in image_message()
                "reply_held": set(),       # set[key] held during current tool_turn() reply
            }
            self._review = state
        return state

    def _generated_take_review(self):
        """Whether pre-finish visual review is active for a generated Take session with --finish-edit."""
        return (bool(getattr(self, "review_before_finish", False))
                and (getattr(getattr(self, "a", None), "keep_images", None) != 0 or self.autonomous)
                and self._is_generated_take_finish_session())

    def _review_enabled(self):
        """Track delivery integrity even when the editor handles visual review independently."""
        if not getattr(self, "review_before_finish", False):
            return False
        a = getattr(self, "a", None)
        if a is None:
            return False
        if getattr(a, "video", None):
            if getattr(a, "dry_run_only", False) or (getattr(a, "keep_images", None) == 0 and not self.autonomous):
                return False
            if getattr(self, "video", None) is None or getattr(self.video, "direct", False):
                return False
            return True
        return self._generated_take_review()

    def _jobs_root(self):
        from freedirector.harness import client
        init_jobs = os.path.join(_INIT_HOME, "runs", "jobs")
        if os.path.abspath(client.JOBS) != os.path.abspath(init_jobs):
            return client.JOBS
        if os.path.abspath(RH) != os.path.abspath(_INIT_HOME):
            return os.path.join(RH, "runs", "jobs")
        return client.JOBS

    def _confined_job_dir(self, job_id):
        from freedirector.harness import client
        if not (isinstance(job_id, str) and client.ID.fullmatch(job_id)):
            return None, None, "invalid job ID"
        root_real = os.path.realpath(self._jobs_root())
        raw_dir = os.path.join(root_real, job_id)
        try:
            lst = os.lstat(raw_dir)
        except OSError as err:
            if err.errno == errno.ENOENT:
                return None, None, "job directory is missing on disk"
            return None, None, f"cannot stat job directory: {err.strerror or err}"
        if stat.S_ISLNK(lst.st_mode):
            return None, None, "job directory is a symlink"
        if not stat.S_ISDIR(lst.st_mode):
            return None, None, "job path is not a directory"
        real_dir = os.path.realpath(raw_dir)
        expected_dir = os.path.join(root_real, job_id)
        if real_dir != expected_dir:
            return None, None, "job directory resolves outside jobs root"
        return raw_dir, real_dir, None

    def _confined_job_video(self, job_id, *, need_sha=True):
        raw_dir, real_dir, err = self._confined_job_dir(job_id)
        if err is not None:
            return None, None, None, err
        raw_vid = os.path.join(raw_dir, "video.mp4")
        expected_real = os.path.join(real_dir, "video.mp4")
        real_vid, sha, verr = _open_regular_sha256(raw_vid, expected_real=expected_real, need_sha=need_sha)
        if verr is not None:
            return raw_vid, None, None, f"video.mp4 {verr}"
        return raw_vid, real_vid, sha, None

    def _confined_job_record(self, job_id):
        raw_dir, real_dir, err = self._confined_job_dir(job_id)
        if err is not None:
            return None, err
        raw_rec = os.path.join(raw_dir, "record.json")
        expected_real = os.path.join(real_dir, "record.json")
        try:
            lst = os.lstat(raw_rec)
        except OSError as oerr:
            if oerr.errno == errno.ENOENT:
                return None, "missing"
            return None, f"cannot stat record.json: {oerr.strerror or oerr}"
        if stat.S_ISLNK(lst.st_mode):
            return None, "record.json is a symlink"
        if not stat.S_ISREG(lst.st_mode):
            return None, "record.json is not a regular file"
        if os.path.realpath(raw_rec) != expected_real:
            return None, "record.json resolves outside job directory"
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(raw_rec, flags)
        except OSError as oerr:
            return None, f"cannot open record.json: {oerr.strerror or oerr}"
        try:
            with os.fdopen(fd, "rb") as fh:
                fst = os.fstat(fh.fileno())
                if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
                    return None, "record.json changed while opening"
                raw_bytes = fh.read(1024 * 1024 + 1)
        except OSError as oerr:
            return None, f"cannot read record.json: {oerr.strerror or oerr}"
        if len(raw_bytes) > 1024 * 1024:
            return None, "record.json exceeds size limit"
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None, "record.json is malformed"
        if not isinstance(data, dict):
            return None, "record.json is not a JSON object"
        return data, None

    def _record_generated_renders(self, name, args, made_jobs, *, live=True):
        state = self._review_state()
        raw_spec = (raw.spec_of(args) or {}) if name == "job" else args
        kind = raw_spec.get("kind") if (name == "job" and isinstance(raw_spec.get("kind"), str)) else name
        source = raw_spec.get("source") if isinstance(raw_spec.get("source"), str) else None
        keep_audio = _requests_audio_preservation({**raw_spec, "kind": kind})
        for job in made_jobs:
            if not isinstance(job, str) or not job:
                continue
            if keep_audio:
                # A chain can produce several jobs with different immediate parents.
                state["audio_requests"].setdefault(job, source if name in WAITED else None)
            if not live:
                continue  # Replaying intent cannot attest to today's file or its lineage.
            if job not in state["render_sources"]:
                state["render_sources"][job] = (kind, source)
            if job not in state["render_digests"]:
                _, real_vid, sha, err = self._confined_job_video(job)
                if err is None and real_vid and sha:
                    state["render_digests"][job] = (real_vid, sha)

    def _restore_audio_requests(self, row, function, jobs):
        """Recover resolved render intent, or the matching explicit call in older transcripts."""
        saved = row.get("audio_requests")
        if isinstance(saved, dict):
            requests = self._review_state()["audio_requests"]
            for job in jobs:
                if isinstance(job, str) and job in saved and (saved[job] is None or isinstance(saved[job], str)):
                    requests.setdefault(job, saved[job])
            return
        if not isinstance(function, dict) or row.get("dry_run"):
            return
        name = function.get("name")
        try:
            args = json.loads(function.get("arguments"))
            if name == "tool_call" and isinstance(args, dict):
                name, args = args.get("name"), args.get("args")
                if isinstance(args, str):
                    args = json.loads(args)
        except (TypeError, ValueError):
            return
        if isinstance(args, dict) and (name in RENDERS or name == "job"):
            self._record_generated_renders(name, args, jobs, live=False)

    def _reimport_audio_error(self, job_id, detail, *, origin_job=None):
        take_id = getattr(getattr(self, "a", None), "take", None)
        has_take = isinstance(take_id, str) and bool(take_id)
        if origin_job and origin_job != take_id:
            source_desc = f"source job {origin_job!r}"
        elif has_take:
            source_desc = f"original take {take_id!r}"
        else:
            source_desc = "the original take"
        target_take = f"original take {take_id!r}" if has_take else "the original take"
        return (
            f"final_run {job_id} requests audio preservation downstream of an import, "
            f"but audio preservation could not be verified against {source_desc} ({detail}). "
            f"Do not confirm a reimported render or derived layer without verified audio preservation. "
            f"Inspect and explicitly select a verified pixel export_video made from {target_take}, "
            f"or create a finished composite on {target_take} and export it with its existing "
            f"authorized export_video action (a raw job's video.mp4 is not an authorized layer_video), "
            f"then inspect and explicitly call finish with that verified edited MP4."
        )

    def _reimport_audio_preservation_error(self, job_id, candidate_raw_path, candidate_real_path, *, export_span=None):
        """Verify timed audio on a generated-Take render or its pixel export downstream of an import."""
        from freedirector.harness import client

        take_id = getattr(getattr(self, "a", None), "take", None)
        state = self._review_state()
        requests = state["audio_requests"]
        rec, rerr = self._confined_job_record(job_id)
        if rerr is not None:
            if job_id in requests or export_span is not None:
                return self._reimport_audio_error(
                    job_id, f"candidate {job_id!r} record unavailable ({rerr})",
                )
            return None
        spec = rec.get("job")
        if not isinstance(spec, dict) or ("id" in spec and spec["id"] != job_id):
            if job_id in requests or export_span is not None:
                return self._reimport_audio_error(
                    job_id, f"candidate {job_id!r} record metadata is invalid",
                )
            return None
        root_kind = spec.get("kind")
        preserve = _requests_audio_preservation(spec)
        expected_source = requests.get(job_id)
        source_changed = expected_source is not None and spec.get("source") != expected_source
        if job_id in requests and (not preserve or source_changed):
            return self._reimport_audio_error(job_id, "record disagrees with the requested audio source or policy")
        if not (preserve or (root_kind == "import" and bool(spec.get("audio_from")))):
            return None

        allowed_origins = ({take_id} if isinstance(take_id, str) and take_id else set()) | set(self.jobs)
        saw_import = False
        timeline_broken = None
        origin_job = None
        seen = set()
        cur = job_id
        for _ in range(32):
            if cur in seen:
                return self._reimport_audio_error(job_id, f"cyclic lineage at {cur!r}")
            seen.add(cur)
            if cur != job_id:
                rec, rerr = self._confined_job_record(cur)
                if rerr is not None:
                    return self._reimport_audio_error(job_id, f"ancestor {cur!r} record unavailable ({rerr})")
                spec = rec.get("job")
                if not isinstance(spec, dict) or ("id" in spec and spec["id"] != cur):
                    return self._reimport_audio_error(job_id, f"ancestor {cur!r} record metadata is invalid")
            kind = spec.get("kind")
            if cur != job_id and cur == take_id and kind != "import":
                origin_job = cur
                break
            if kind == "import":
                saw_import = True
                start_s = spec.get("start_s")
                span_s = spec.get("span_s")
                if (start_s is not None and (isinstance(start_s, bool)
                                             or not isinstance(start_s, (int, float))
                                             or start_s != 0)):
                    return self._reimport_audio_error(
                        job_id, f"import ancestor {cur!r} offsets the timeline (start_s={start_s!r})",
                    )
                if span_s is not None:
                    return self._reimport_audio_error(
                        job_id, f"import ancestor {cur!r} trims the timeline (span_s={span_s!r})",
                    )
                nf = spec.get("noise_from")
                af = spec.get("audio_from")
                if nf is not None and not (isinstance(nf, str) and client.ID.fullmatch(nf)):
                    return self._reimport_audio_error(job_id, f"import ancestor {cur!r} has invalid noise_from")
                if af is not None and not (isinstance(af, str) and client.ID.fullmatch(af)):
                    return self._reimport_audio_error(job_id, f"import ancestor {cur!r} has invalid audio_from")
                if nf is None and af is None:
                    return self._reimport_audio_error(
                        job_id, f"import ancestor {cur!r} has no verifiable original take source",
                    )
                if nf is not None and af is not None and nf != af:
                    return self._reimport_audio_error(
                        job_id, f"import ancestor {cur!r} has conflicting noise_from and audio_from sources",
                    )
                cur = nf or af
                continue
            if kind == "generate" and not spec.get("source"):
                if cur == job_id:
                    return None
                origin_job = cur
                break
            if cur == job_id or _requests_audio_preservation(spec) or kind == "clip":
                if kind not in _SAME_TIMELINE_KINDS and kind != "generate" and timeline_broken is None:
                    timeline_broken = f"ancestor {cur!r} ({kind!r}) does not preserve the full timeline"
                parent = spec.get("source")
                if not (isinstance(parent, str) and client.ID.fullmatch(parent)):
                    return self._reimport_audio_error(job_id, f"ancestor {cur!r} has no verifiable source job")
                cur = parent
                continue
            origin_job = cur
            break
        else:
            return self._reimport_audio_error(job_id, "lineage exceeds maximum depth")

        if not saw_import:
            return None
        if timeline_broken is not None:
            return self._reimport_audio_error(job_id, timeline_broken)
        if not origin_job or origin_job not in allowed_origins:
            return self._reimport_audio_error(job_id, "reimport audio source is outside this session")

        orig_raw, orig_real, _, orig_verr = self._confined_job_video(origin_job, need_sha=False)
        if orig_verr is not None:
            return self._reimport_audio_error(
                job_id, f"original {origin_job!r} {orig_verr}", origin_job=origin_job,
            )
        if export_span is not None:
            first, count = export_span
            if type(first) is not int or first < 0 or type(count) is not int or count <= 0:
                return self._reimport_audio_error(job_id, "missing or invalid layer export interval")
        orig_sig, orig_aerr = _confined_audio_signature(orig_raw, expected_real=orig_real, export_span=export_span)
        if orig_aerr is not None:
            return self._reimport_audio_error(
                job_id, f"cannot verify audio on {origin_job!r}: {orig_aerr}", origin_job=origin_job,
            )
        cand_sig, cand_aerr = _confined_audio_signature(candidate_raw_path, expected_real=candidate_real_path)
        if cand_aerr is not None:
            return self._reimport_audio_error(
                job_id, f"cannot verify audio on {job_id!r}: {cand_aerr}", origin_job=origin_job,
            )
        if orig_sig == ("silent",) and cand_sig == ("silent",):
            return None
        if orig_sig == ("silent",):
            return self._reimport_audio_error(
                job_id, f"{origin_job!r} is silent (no audio stream) but {job_id!r} contains an audio stream",
                origin_job=origin_job,
            )
        if cand_sig == ("silent",):
            return self._reimport_audio_error(
                job_id, f"{job_id!r} is missing the audio stream from {origin_job!r}",
                origin_job=origin_job,
            )
        _, orig_hdr, orig_pkts = orig_sig
        _, cand_hdr, cand_pkts = cand_sig
        if orig_hdr != cand_hdr:
            return self._reimport_audio_error(
                job_id,
                f"audio codec parameters, sample clock, or stream timing on {job_id!r} differ from {origin_job!r}",
                origin_job=origin_job,
            )
        if orig_pkts != cand_pkts:
            return self._reimport_audio_error(
                job_id,
                f"timed audio packets on {job_id!r} differ from {origin_job!r} (same codec/length is not preservation)",
                origin_job=origin_job,
            )
        return None

    def _direct_render_reference(self, job_id):
        """Return (source_video_real_path, None) only when job_id is a same-timeline descendant of a.take."""
        take_id = getattr(getattr(self, "a", None), "take", None)
        if not (isinstance(take_id, str) and take_id):
            return None, "session has no active generated take"
        if job_id == take_id:
            return None, f"candidate {job_id} is the untouched source take itself"
        _, src_real, _, src_verr = self._confined_job_video(take_id, need_sha=False)
        if src_verr is not None:
            return None, f"source take {take_id} {src_verr}"
        take_rec, take_rerr = self._confined_job_record(take_id)
        if take_rerr is not None:
            return None, f"source take {take_id} record unavailable ({take_rerr})"
        take_spec = take_rec.get("job")
        if not isinstance(take_spec, dict):
            return None, f"source take {take_id} record lacks job metadata"
        if "id" in take_spec and take_spec["id"] != take_id:
            return None, f"source take {take_id} record id mismatch"
        if take_spec.get("kind") == "import" and not (take_spec.get("noise_from") or take_spec.get("audio_from")):
            return None, f"source take {take_id} is an imported clip, not a generated take"
        take_canvas = take_rec.get("canvas") if _valid_canvas(take_rec.get("canvas")) else None
        state = self._review_state()
        seen = set()
        cur = job_id
        for _ in range(32):
            if cur in seen:
                return None, f"cyclic lineage for render {job_id}"
            seen.add(cur)
            rec, rerr = self._confined_job_record(cur)
            if rerr is None:
                spec = rec.get("job")
                if not isinstance(spec, dict):
                    return None, f"render {cur} record lacks job metadata"
                if "id" in spec and spec["id"] != cur:
                    return None, f"render {cur} record id mismatch"
                canvas = rec.get("canvas")
                if take_canvas is not None and canvas is not None:
                    if not _valid_canvas(canvas) or list(canvas) != list(take_canvas):
                        return None, (f"render {cur} canvas {canvas!r} does not match "
                                      f"source take {take_id} canvas {take_canvas!r}")
                kind = spec.get("kind")
                if kind in _SAME_TIMELINE_KINDS:
                    parent = spec.get("source")
                elif kind == "import" and (spec.get("noise_from") or spec.get("audio_from")):
                    if spec.get("start_s") not in (None, 0, 0.0) or spec.get("span_s") is not None:
                        return None, f"render {cur} trimmed timeline differs from source take {take_id}"
                    parent = spec.get("noise_from") or spec.get("audio_from")
                else:
                    return None, f"render {cur} kind {kind!r} does not preserve the source take timeline"
            elif rerr == "missing" and cur in state["render_sources"]:
                kind, parent = state["render_sources"][cur]
                if kind not in _SAME_TIMELINE_KINDS:
                    return None, f"render {cur} kind {kind!r} does not preserve the source take timeline"
            else:
                return None, f"render {cur} lineage cannot be verified ({rerr})"
            if not (isinstance(parent, str) and parent):
                return None, f"render {cur} has no verifiable source take"
            if parent == take_id:
                return src_real, None
            cur = parent
        return None, f"render {job_id} lineage exceeds maximum depth"

    def _export_reference_error(self, res, args=None):
        """Validate export_video reference/receipt consistency before rendering a review sheet."""
        if not isinstance(res, dict):
            return "missing export_video receipt"
        views = res.get("views") if isinstance(res.get("views"), dict) else {}
        orig_view = views.get("original") if isinstance(views.get("original"), dict) else {}
        edited_view = views.get("edited") if isinstance(views.get("edited"), dict) else {}
        orig = orig_view.get("path")
        edited = edited_view.get("path")
        if not (isinstance(orig, str) and orig and isinstance(edited, str) and edited):
            return "missing original or edited view file"
        if os.path.islink(orig) or os.path.islink(edited):
            return "export review view path is a symlink"
        if not (os.path.isfile(orig) and os.path.isfile(edited)):
            return "missing original or edited view file"
        if orig_view.get("packets_verified") is False:
            return "original view packet verification failed"
        real_orig = os.path.realpath(orig)
        real_edited = os.path.realpath(edited)
        if real_orig == real_edited:
            return "original and edited views resolve to the same file"
        if isinstance(args, dict):
            req_edited = args.get("edited")
            if isinstance(req_edited, str) and req_edited and res.get("edited") != req_edited:
                return "export_video receipt edited job does not match request"
            req_lv = args.get("layer_video")
            if isinstance(req_lv, str) and req_lv:
                res_lv = res.get("layer_video")
                if not isinstance(res_lv, str) or os.path.realpath(res_lv) != os.path.realpath(req_lv):
                    return "export_video receipt layer_video does not match request"
            for field in ("start", "frames"):
                req_val = args.get(field)
                if type(req_val) is int and res.get(field) not in (None, req_val):
                    return f"export_video receipt {field} does not match request"
        if self._generated_take_review():
            jobs_real = os.path.realpath(self._jobs_root())
            if inside(real_edited, [jobs_real]):
                return "exported delivery resolves inside jobs directory"
            res_edited = res.get("edited")
            take_id = getattr(self.a, "take", None)
            allowed_sources = {take_id} | set(self.jobs)
            if not (isinstance(res_edited, str) and res_edited in allowed_sources):
                return f"export_video reference {res_edited!r} is unrelated to this generated take session"
            if res_edited != take_id:
                _, ref_err = self._direct_render_reference(res_edited)
                if ref_err is not None:
                    return f"export_video reference {res_edited} does not match generated take {take_id}: {ref_err}"
            else:
                take_rec, take_rerr = self._confined_job_record(take_id)
                if take_rerr is not None:
                    return f"source take {take_id} record unavailable ({take_rerr})"
                spec = take_rec.get("job") if isinstance(take_rec, dict) else None
                if (not isinstance(spec, dict)
                        or (spec.get("kind") == "import"
                            and not (spec.get("noise_from") or spec.get("audio_from")))):
                    return f"source take {take_id} is not a generated take"
            if inside(real_orig, [jobs_real]):
                rel = os.path.relpath(real_orig, jobs_real)
                parts = rel.split(os.sep)
                if len(parts) < 2 or parts[0] != res_edited:
                    return f"original view points to a different job than {res_edited}"
        return None

    def _can_hold_finish(self):
        """Whether `finish` may still hold for a review turn (False on last-chance forced stops)."""
        if not self._review_enabled():
            return False
        if getattr(self, "allowed", None) == {"finish"}:
            return False
        if getattr(self, "_last_turn", False):
            return False
        deadline = getattr(self, "deadline", None)
        if deadline is not None and time.time() > deadline:
            return False
        return True

    def _is_queued_in_images(self, sheet_path):
        target_keys = set(_sheet_path_keys(sheet_path))
        if not target_keys:
            return False
        return any(isinstance(p, str) and bool(target_keys.intersection(_sheet_path_keys(p)))
                   for p in getattr(self, "images", ()))

    def _queue_review_sheet(self, sheet_path):
        if isinstance(sheet_path, str) and sheet_path and not self._is_queued_in_images(sheet_path):
            self.images.append(sheet_path)

    def _bind_review_sheet(self, state, sheet_path, key, sheet_sha):
        """Bind a review sheet path to its exact expected bytes (or empty sentinel if unbound)."""
        digest = sheet_sha if _valid_sha256(sheet_sha) else ""
        for k in _sheet_path_keys(sheet_path):
            keys = state["sheet_to_keys"].setdefault(k, [])
            if key not in keys:
                keys.append(key)
            state["sheet_digests"][k] = digest

    def _expected_review_sheet_sha(self, path):
        """Return expected SHA-256 digest for a registered review sheet path (or '' if unbound), else None."""
        if not self._review_enabled():
            return None
        state = getattr(self, "_review", None)
        if not isinstance(state, dict):
            return None
        digests = state.get("sheet_digests")
        if not isinstance(digests, dict) or not digests:
            return None
        for k in _sheet_path_keys(path):
            if k in digests:
                return digests[k]
        return None

    def _review_sheet_intact(self, sheet_path, expected_sha256):
        return (isinstance(sheet_path, str) and bool(sheet_path)
                and _valid_sha256(expected_sha256)
                and _regular_file_sha256(sheet_path) == expected_sha256)

    def _attach_export_review(self, res, *, sheet_path=None, sheet_meta=None, sheet_error=None,
                              candidate_sha256=None, direct_render=False):
        """Record candidate review metadata and attach compact `export_review` to a verified delivery or direct render."""
        views = res.get("views") if isinstance(res, dict) and isinstance(res.get("views"), dict) else {}
        edited_view = views.get("edited") if isinstance(views.get("edited"), dict) else {}
        edited = edited_view.get("path")
        if not (isinstance(edited, str) and edited and os.path.isfile(edited)):
            return res
        real_edited = os.path.realpath(edited)
        sha = candidate_sha256 if _valid_sha256(candidate_sha256) else _file_sha256(real_edited)
        if not sha:
            return res
        canonical = ((res.get("finish_args") or {}).get("final_run")
                     or (real_edited if res.get("layer_video") else res.get("edited") or real_edited))
        state = self._review_state()
        key = ("direct_render", canonical, real_edited, sha) if direct_render else (real_edited, sha)
        meta = (sheet_meta if isinstance(sheet_meta, dict)
                and sheet_meta.get("edited") == real_edited and sheet_meta.get("sha256") == sha else None)
        already_shown = key in state["shown"]
        has_sheet = isinstance(sheet_path, str) and bool(sheet_path)
        sheet_sha = None
        if has_sheet:
            if isinstance(meta, dict) and meta.get("path") == sheet_path and _valid_sha256(meta.get("sheet_sha256")):
                sheet_sha = meta["sheet_sha256"]
            else:
                sheet_sha = _regular_file_sha256(sheet_path)
            if not sheet_sha:
                has_sheet = False
                sheet_path = None
                sheet_error = sheet_error or "review sheet could not be bound to a readable regular file"
        status = "shown" if already_shown else ("pending_image_delivery" if has_sheet else "unavailable")
        err_msg = None if has_sheet else (sheet_error or "review sheet could not be rendered")
        from freedirector.video_agent.workflow import review
        review_info = review.build_export_review(
            self.program,
            res,
            edited_path=real_edited,
            candidate_sha256=sha,
            canonical_final_run=canonical,
            sheet_path=sheet_path if has_sheet else None,
            sheet_meta=meta,
            sheet_error=err_msg,
            sheet_status=status,
        )
        if direct_render:
            review_info["review_kind"] = "direct_render"
            review_info["layer_check"] = dict(_DIRECT_RENDER_LAYER_CHECK)
            review_info["guidance"] = (
                _DIRECT_RENDER_GUIDANCE if (has_sheet and status != "unavailable")
                else _DIRECT_RENDER_UNAVAILABLE_GUIDANCE
            )
            if "frame_index_base" in review_info:
                review_info["frame_index_base"] = "candidate_video_0_based"
        if has_sheet and sheet_sha:
            review_info["sheet_sha256"] = sheet_sha
        state["candidates"][key] = {
            "path": real_edited,
            "sha256": sha,
            "canonical": canonical,
            "direct_render": bool(direct_render),
            "sheet": sheet_path if has_sheet else None,
            "sheet_sha256": sheet_sha if has_sheet else None,
            "sheet_status": status,
            "sheet_error": err_msg,
            "review": review_info,
        }
        if not direct_render:
            state["by_path"][real_edited] = key
            if not res.get("layer_video") and not self._generated_take_review() and res.get("edited") in self.jobs:
                state["job_exports"][res["edited"]] = (real_edited, sha)
        if has_sheet:
            self._bind_review_sheet(state, sheet_path, key, sheet_sha)
        return dict(res, export_review=review_info)

    def _record_resumed_review(self, data, *, from_finish=False):
        """Rebuild review candidate/sheet mappings from a resumed transcript tool result."""
        if not self._review_enabled() or not isinstance(data, dict):
            return
        er = data.get("export_review")
        if not isinstance(er, dict):
            return
        cand_path = er.get("candidate")
        sha = er.get("candidate_sha256")
        if not (isinstance(cand_path, str) and cand_path and isinstance(sha, str) and sha):
            return
        real_mp4 = os.path.realpath(cand_path)
        canonical = er.get("canonical_final_run") or real_mp4
        sheet = er.get("sheet") if isinstance(er.get("sheet"), str) and er.get("sheet") else None
        raw_sheet_sha = er.get("sheet_sha256")
        sheet_sha = raw_sheet_sha if _valid_sha256(raw_sheet_sha) else None
        status = er.get("sheet_status") or ("pending_image_delivery" if sheet else "unavailable")
        is_direct = bool(
            self._generated_take_review()
            and (er.get("review_kind") == "direct_render"
                 or (from_finish and not isinstance(data.get("export"), dict)
                     and isinstance(canonical, str) and canonical in self.jobs))
        )
        state = self._review_state()
        key = ("direct_render", canonical, real_mp4, sha) if is_direct else (real_mp4, sha)
        state["candidates"][key] = {
            "path": real_mp4,
            "sha256": sha,
            "canonical": canonical,
            "direct_render": is_direct,
            "sheet": sheet,
            "sheet_sha256": sheet_sha if sheet else None,
            "sheet_status": status,
            "sheet_error": er.get("sheet_error"),
            "review": dict(er),
        }
        if is_direct:
            if isinstance(canonical, str) and canonical:
                state["render_digests"][canonical] = (real_mp4, sha)
        else:
            state["by_path"][real_mp4] = key
            prev_dig = state["recorded_digests"].get(real_mp4)
            pkt_sha = prev_dig[1] if isinstance(prev_dig, tuple) else None
            state["recorded_digests"][real_mp4] = (sha, pkt_sha)
            if not self._generated_take_review() and isinstance(canonical, str) and canonical in self.jobs:
                state["job_exports"][canonical] = (real_mp4, sha)
        if sheet:
            self._bind_review_sheet(state, sheet, key, sheet_sha)
        if from_finish and data.get("pending_review") is True and status == "unavailable":
            state["unavailable_held"].add(key)

    def _record_review_image_delivery(self, loaded, failed, *, verified_shas=None):
        """Record review delivery ONLY when image_message() verified and encoded the exact bound sheet bytes."""
        if not self._review_enabled():
            return
        state = getattr(self, "_review", None)
        if not isinstance(state, dict):
            return
        sheet_map = state.get("sheet_to_keys") or {}
        verified = verified_shas if isinstance(verified_shas, dict) else {}

        def keys_for(path):
            out = []
            for k in _sheet_path_keys(path):
                for key in sheet_map.get(k, ()):
                    if key not in out:
                        out.append(key)
            return out

        def mark_unavailable(key, err_text):
            if key in state["shown"]:
                return
            state["unavailable_failed"].add(key)
            state["reply_held"].discard(key)
            cand = state["candidates"].get(key)
            if isinstance(cand, dict):
                is_direct = bool(cand.get("direct_render"))
                cand["sheet"] = None
                cand["sheet_status"] = "unavailable"
                cand["sheet_error"] = err_text
                if isinstance(cand.get("review"), dict):
                    from freedirector.video_agent.workflow import review
                    rev = dict(
                        cand["review"],
                        sheet=None,
                        sheet_status="unavailable",
                        sheet_error=err_text,
                        guidance=(_DIRECT_RENDER_UNAVAILABLE_GUIDANCE if is_direct
                                  else review.EXPORT_REVIEW_UNAVAILABLE_GUIDANCE),
                    )
                    for field in ("sheet_sha256", "frame_indices", "frame_index_base", "previous_export",
                                  "delivered_frames", "rows", "job_frame_indices"):
                        rev.pop(field, None)
                    cand["review"] = rev

        for path, _ in loaded:
            if not isinstance(path, str):
                continue
            got_sha = verified.get(path)
            for key in keys_for(path):
                cand = state["candidates"].get(key)
                want_sha = cand.get("sheet_sha256") if isinstance(cand, dict) else None
                if _valid_sha256(want_sha) and got_sha == want_sha:
                    state["shown"].add(key)
                    state["unavailable_failed"].discard(key)
                    state["unavailable_held"].discard(key)
                    state["reply_held"].discard(key)
                    if isinstance(cand, dict):
                        cand["sheet_status"] = "shown"
                        if isinstance(cand.get("review"), dict):
                            cand["review"] = dict(cand["review"], sheet_status="shown")
                else:
                    mark_unavailable(key, "review sheet bytes did not match the recorded sheet")
        for path, err in failed:
            if not isinstance(path, str):
                continue
            for key in keys_for(path):
                mark_unavailable(key, str(err))

    def _verify_delivery_integrity(self, final, selected_mp4, *, raw_path=None, live_sha=None):
        """Reject exported delivery files removed, symlink-swapped, or modified on disk; return (error, live_sha)."""
        if not self._review_enabled():
            return None, None
        state = getattr(self, "_review", None)
        if not isinstance(state, dict):
            return None, None
        digests = state.get("recorded_digests") or {}
        sym_exports = state.get("symlink_exports") or set()
        real_mp4 = os.path.realpath(selected_mp4)
        if real_mp4 in sym_exports or (raw_path and any(k in sym_exports for k in _sheet_path_keys(raw_path))):
            return (f"final_run {final} was exported through a symlink on disk; "
                    "re-export to a regular file from a session-owned layer or render before finishing."), None
        rec = digests.get(real_mp4)
        if raw_path and os.path.islink(raw_path):
            if any(k in digests for k in _sheet_path_keys(raw_path)) or real_mp4 in digests:
                return (f"final_run {final} was replaced by a symlink on disk after export_video; "
                        "re-export from a session-owned layer or render before finishing."), None
        if rec is None:
            if raw_path and any(k in digests and k != real_mp4 for k in _sheet_path_keys(raw_path)):
                return (f"final_run {final} was replaced by a symlink on disk after export_video; "
                        "re-export from a session-owned layer or render before finishing."), None
            return None, None
        if os.path.islink(real_mp4) or not os.path.isfile(real_mp4):
            return (f"final_run {final} is missing on disk after export_video; "
                    "re-export from a session-owned layer or render before finishing."), None
        if not inside(real_mp4, named_roots(self.dir)):
            return f"final_run {final} resolves outside session roots.", None
        rec_file_sha, rec_pkt_sha = rec
        if rec_file_sha is not None:
            if live_sha is not None:
                actual_sha = live_sha
            elif self._generated_take_review():
                actual_sha = _regular_file_sha256(raw_path or real_mp4)
            else:
                actual_sha = _file_sha256(real_mp4)
            if actual_sha != rec_file_sha:
                return (f"final_run {final} was modified or replaced on disk after export_video; "
                        "re-export from a session-owned layer or render and inspect the new delivery before finishing."), None
            return None, actual_sha
        elif rec_pkt_sha is not None:
            if _video_packet_sha256(real_mp4) != rec_pkt_sha:
                return (f"final_run {final} video packets changed on disk after export_video; "
                        "re-export from a session-owned layer or render and inspect the new delivery before finishing."), None
        return None, live_sha

    def _check_delivery_integrity(self, final, selected_mp4, *, raw_path=None):
        """Reject exported delivery files that were removed, symlink-swapped, or modified on disk after export_video."""
        return self._verify_delivery_integrity(final, selected_mp4, raw_path=raw_path)[0]

    def _check_finish_review(self, *, final, selected_mp4, take_name=None, export_receipt=None, live_sha=None,
                             direct_render=False, direct_source=None, direct_ref_error=None):
        """Hold `finish` before setting done/final_run until the exact selected delivery has had a review turn."""
        if not isinstance(selected_mp4, str) or not selected_mp4:
            return None, None
        state = self._review_state()
        real_mp4 = os.path.realpath(selected_mp4)
        if (not direct_render
                and real_mp4 not in state["by_path"] and real_mp4 not in state["recorded_digests"]
                and not isinstance(export_receipt, dict)):
            return None, None
        live_sha = live_sha if _valid_sha256(live_sha) else _file_sha256(real_mp4)
        if not live_sha:
            return None, None
        key = ("direct_render", final, real_mp4, live_sha) if direct_render else (real_mp4, live_sha)

        if key in state["shown"]:
            return None, "reviewed"
        if self.autonomous:
            return None, "optional_unreviewed"
        if key in state["unavailable_failed"] and key not in state["reply_held"]:
            return None, "sheet_unavailable"
        if key in state["unavailable_held"] and key not in state["reply_held"]:
            return None, "sheet_unavailable"
        if not self._can_hold_finish():
            return None, "forced_stop_unreviewed"

        cand = state["candidates"].get(key)
        just_rendered_sheet = False
        if cand is None:
            if direct_render:
                if direct_source is None and direct_ref_error is None:
                    direct_source, direct_ref_error = self._direct_render_reference(final)
                direct_res = {
                    "views": {
                        "original": {"path": direct_source},
                        "edited": {"path": real_mp4},
                    },
                    "edited": final,
                    "finish_args": {"final_run": final},
                }
                self._last_export_sheet_meta = None
                self._last_export_sheet_error = None
                if direct_ref_error is not None or not direct_source:
                    sheet_path = None
                    self._last_export_sheet_error = direct_ref_error or "source take reference unavailable"
                else:
                    self._export_cand_sha = (real_mp4, live_sha)
                    try:
                        sheet_path = self._export_sheet(direct_res, direct_render=True)
                    except Exception as err:  # noqa: BLE001
                        sheet_path = None
                        self._last_export_sheet_error = f"{type(err).__name__}: {err}"
                    finally:
                        self._export_cand_sha = None
                enriched = self._attach_export_review(
                    direct_res,
                    sheet_path=sheet_path,
                    sheet_meta=self._last_export_sheet_meta,
                    sheet_error=self._last_export_sheet_error,
                    candidate_sha256=live_sha,
                    direct_render=True,
                )
                bound_sheet = (enriched.get("export_review") or {}).get("sheet")
                if isinstance(bound_sheet, str) and bound_sheet:
                    self._queue_review_sheet(bound_sheet)
                    just_rendered_sheet = True
                cand = state["candidates"].get(key)
            else:
                receipt = export_receipt if isinstance(export_receipt, dict) else state["export_receipts"].get(real_mp4)
                if isinstance(receipt, dict):
                    self._last_export_sheet_meta = None
                    self._last_export_sheet_error = None
                    self._export_cand_sha = (real_mp4, live_sha)
                    try:
                        ref_err = self._export_reference_error(receipt)
                        if ref_err:
                            sheet_path = None
                            self._last_export_sheet_error = ref_err
                        else:
                            sheet_path = self._export_sheet(receipt)
                    except Exception as err:  # noqa: BLE001
                        sheet_path = None
                        self._last_export_sheet_error = f"{type(err).__name__}: {err}"
                    finally:
                        self._export_cand_sha = None
                    enriched = self._attach_export_review(
                        receipt,
                        sheet_path=sheet_path,
                        sheet_meta=self._last_export_sheet_meta,
                        sheet_error=self._last_export_sheet_error,
                        candidate_sha256=live_sha,
                    )
                    bound_sheet = (enriched.get("export_review") or {}).get("sheet")
                    if isinstance(bound_sheet, str) and bound_sheet:
                        self._queue_review_sheet(bound_sheet)
                        just_rendered_sheet = True
                    if export_receipt is not None:
                        export_receipt = enriched
                    cand = state["candidates"].get(key)
            if cand is None:
                from freedirector.video_agent.workflow import review
                fallback_err = (direct_ref_error or "direct render review sheet was not recorded for this candidate"
                                if direct_render else "export review sheet was not recorded for this delivery")
                review_info = review.build_export_review(
                    self.program,
                    {} if direct_render else (receipt or {}),
                    edited_path=real_mp4,
                    candidate_sha256=live_sha,
                    canonical_final_run=final,
                    sheet_path=None,
                    sheet_error=fallback_err,
                    sheet_status="unavailable",
                )
                if direct_render:
                    review_info["review_kind"] = "direct_render"
                    review_info["layer_check"] = dict(_DIRECT_RENDER_LAYER_CHECK)
                    review_info["guidance"] = _DIRECT_RENDER_UNAVAILABLE_GUIDANCE
                cand = {
                    "path": real_mp4,
                    "sha256": live_sha,
                    "canonical": final,
                    "direct_render": bool(direct_render),
                    "sheet": None,
                    "sheet_sha256": None,
                    "sheet_status": "unavailable",
                    "sheet_error": review_info.get("sheet_error"),
                    "review": review_info,
                }
                state["candidates"][key] = cand
                if not direct_render:
                    state["by_path"][real_mp4] = key

        is_direct = bool(direct_render or cand.get("direct_render"))
        sheet_path = cand.get("sheet")
        sheet_sha = cand.get("sheet_sha256")
        review_info = dict(cand["review"]) if isinstance(cand.get("review"), dict) else {}
        review_info["canonical_final_run"] = final
        queued = self._is_queued_in_images(sheet_path)
        sheet_ok = just_rendered_sheet or self._review_sheet_intact(sheet_path, sheet_sha)
        if sheet_ok:
            self._queue_review_sheet(sheet_path)
            if is_direct:
                next_step = (
                    "Inspect the attached direct render review sheet comparing the source take and "
                    "candidate render on your next turn. Repair or reselect an earlier candidate only "
                    "for a concrete defect; otherwise call finish again with the returned finish_args "
                    "and your report to confirm."
                )
            else:
                next_step = (
                    "Inspect the attached delivered MP4 review sheet beside the original on your next turn. "
                    "Repair or reselect an earlier candidate only for a concrete defect; otherwise call finish "
                    "again with the returned finish_args and your report to confirm."
                )
        else:
            from freedirector.video_agent.workflow import review
            if isinstance(sheet_path, str) and sheet_path:
                if os.path.islink(sheet_path):
                    err = "review sheet was replaced by a symlink on disk"
                elif not os.path.isfile(sheet_path):
                    err = "review sheet file is missing on disk"
                elif not _valid_sha256(sheet_sha):
                    err = "review sheet lacks a verified byte digest"
                else:
                    err = "review sheet changed on disk since creation"
                review_info.update(
                    sheet=None,
                    sheet_status="unavailable",
                    sheet_error=err,
                    guidance=(_DIRECT_RENDER_UNAVAILABLE_GUIDANCE if is_direct
                              else review.EXPORT_REVIEW_UNAVAILABLE_GUIDANCE),
                )
                for field in ("sheet_sha256", "frame_indices", "frame_index_base", "previous_export",
                              "delivered_frames", "rows", "job_frame_indices"):
                    review_info.pop(field, None)
                if not queued:
                    cand["sheet"] = None
                    cand["sheet_status"] = "unavailable"
                    cand["sheet_error"] = err
                    cand["review"] = dict(review_info)
            if not queued:
                state["unavailable_held"].add(key)
                if getattr(self, "_in_turn", False):
                    state["reply_held"].add(key)
            if is_direct:
                next_step = (
                    "The automatic direct render review sheet is unavailable (do not treat this as visual "
                    "confirmation). Inspect the candidate render with frames/ask if needed, repair or "
                    "reselect for a concrete defect, or call finish again with the returned finish_args "
                    "and your report to confirm."
                )
            else:
                next_step = (
                    "The automatic export review sheet is unavailable (do not treat this as visual confirmation). "
                    "Inspect the delivered MP4 with frames/ask if needed, repair or reselect for a concrete defect, "
                    "or call finish again with the returned finish_args and your report to confirm."
                )
        hold = {
            "ok": False,
            "pending_review": True,
            "status": "review_required",
            "final_run": final,
            "finish_args": {"final_run": take_name or final},
            "export_review": review_info,
            **({"export": export_receipt} if (export_receipt is not None and not is_direct) else {}),
            "next_step": next_step,
        }
        return hold, None

    def _previous_export(self, reference, current):
        """One already shown, still selectable MP4 of exactly this source interval, never a verdict."""
        state = self._review_state()
        prior = state.get("last_export_samples")
        if not prior or prior["reference"] != reference:
            return None
        path, digest = key = prior["key"]
        if (path == current or key not in state["shown"] or state["by_path"].get(path) != key
                or _regular_file_sha256(path) != digest):
            return None
        candidate = state["candidates"].get(key)
        if candidate and candidate["canonical"]:
            return prior["frames"], {"final_run": candidate["canonical"], "sha256": digest}

    def _export_sheet(self, res, *, direct_render=False):
        """Render a compact visual contact sheet (source/original vs candidate/exported + diff crop)."""
        views = res.get("views") or {}
        orig = (views.get("original") or {}).get("path")
        edited = (views.get("edited") or {}).get("path")
        review_mode = self._review_enabled()
        if not (isinstance(orig, str) and isinstance(edited, str) and os.path.isfile(orig) and os.path.isfile(edited)):
            self._last_export_sheet_error = "missing original or edited view file"
            return None
        if review_mode:
            if os.path.islink(orig) or os.path.islink(edited):
                self._last_export_sheet_error = "review view path is a symlink"
                return None
            if os.path.realpath(orig) == os.path.realpath(edited):
                self._last_export_sheet_error = "original and edited views resolve to the same file"
                return None
            rate_before, rate_after = _video_rate(orig), _video_rate(edited)
            if rate_before is not None and rate_after is not None and rate_before != rate_after:
                self._last_export_sheet_error = (
                    f"mismatched frame rates between reference and candidate ({rate_before} vs {rate_after})"
                )
                return None
        try:
            import hashlib
            import numpy as np
            from freedirector.codecs import viz
            from freedirector.video_agent.session import takes

            before, after = viz.read_video(orig), viz.read_video(edited)
            if review_mode:
                if len(before) == 0 or len(after) == 0:
                    self._last_export_sheet_error = "empty video in reference or candidate view"
                    return None
                if len(before) != len(after):
                    self._last_export_sheet_error = (
                        f"mismatched frame count between reference and candidate ({len(before)} vs {len(after)})"
                    )
                    return None
                if before.shape[1:] != after.shape[1:]:
                    self._last_export_sheet_error = "mismatched dimensions between reference and candidate views"
                    return None
                if not direct_render and not res.get("preroll"):
                    exp_frames = res.get("frames")
                    if type(exp_frames) is int and len(after) != exp_frames:
                        self._last_export_sheet_error = (
                            f"exported video frame count ({len(after)}) does not match receipt frames ({exp_frames})"
                        )
                        return None
                    v_info = (views.get("edited") or {}).get("video")
                    v_frames = v_info.get("frames") if isinstance(v_info, dict) else None
                    if type(v_frames) is int and len(after) != v_frames:
                        self._last_export_sheet_error = (
                            f"exported video frame count ({len(after)}) does not match video metadata ({v_frames})"
                        )
                        return None
                n = len(after)
            else:
                n = min(len(before), len(after))
                if n == 0 or before.shape[1:] != after.shape[1:]:
                    self._last_export_sheet_error = "empty video or mismatched dimensions between original and edited views"
                    return None
            whole = takes.review_frames(n) if review_mode else takes.spread(n)
            real_edited = os.path.realpath(edited)
            reference = previous = None
            # A sparse copy of one export is enough for the next comparison. Do not
            # retain whole decoded movies, read a prior session, or decode a third MP4.
            if (review_mode and not direct_render and rate_before is not None and rate_before == rate_after
                    and len(whole) * after[0].nbytes <= 16 << 20):
                original_view = views["original"]
                info = original_view.get("video")
                source_sha = info.get("packet_hashes_sha256") if isinstance(info, dict) else None
                # Use the verified video stream identity, not audio or container metadata.
                # Legacy receipts may lack it: then compare the decoded RGB we already hold.
                if original_view.get("packets_verified") is not True or not _valid_sha256(source_sha):
                    source_sha = hashlib.sha256(np.ascontiguousarray(before).data).digest()
                reference = (source_sha, res.get("start"), res.get("preroll"), rate_before, after.shape)
                previous = self._previous_export(reference, real_edited)
            close, outlines = [], {}
            for i in whole:
                # Only the frames shown need a difference mask. Include a prior
                # edit's extent even when the current edit lost that feature.
                src = before[i].astype(np.int16)
                magnitude = np.abs(after[i] - src).max(-1)
                diff = magnitude >= 18
                if previous:
                    np.maximum(magnitude, np.abs(previous[0][i] - src).max(-1), out=magnitude)
                extent = magnitude >= 18 if previous else diff
                if extent.any():
                    close.append((i, takes.review_box(extent, magnitude if review_mode else None)))
                    outlines[i] = diff
            rows = [("source", before), ("candidate", after)] if direct_render else [("original", before), ("exported", after)]
            if previous and close:
                rows.insert(1, ("previous", previous[0]))
            if close:
                rows.append(("changed", takes.marked(before, after, outlines)))
            tag = hashlib.sha256(real_edited.encode()).hexdigest()[:12]
            folder = os.path.join(self.dir, "takes")
            os.makedirs(folder, exist_ok=True)
            if review_mode:
                pending = getattr(self, "_export_cand_sha", None)
                sha = (pending[1] if isinstance(pending, tuple) and len(pending) == 2
                       and pending[0] == real_edited and pending[1]
                       else (_file_sha256(real_edited) or ""))
                prefix = "render" if direct_render else "export"
                name = f"{prefix}_{tag}_{sha[:12]}.jpg" if sha else f"{prefix}_{tag}.jpg"
                out_path = takes.sheet(os.path.join(folder, name), rows, close, whole, label_frames=True)
                sheet_sha = _regular_file_sha256(out_path)
                if not sheet_sha:
                    self._last_export_sheet_error = "rendered review sheet is missing or unreadable"
                    return None
                if reference and sha:
                    self._review_state()["last_export_samples"] = {
                        "key": (real_edited, sha), "reference": reference,
                        "frames": {i: after[i].copy() for i in whole},
                    }
                self._last_export_sheet_meta = {
                    "path": out_path,
                    "sheet_sha256": sheet_sha,
                    "edited": real_edited,
                    "sha256": sha,
                    "frames": list(whole),
                    "total_frames": int(len(after)),
                    "rows": [row_name for row_name, _ in rows],
                    **({"previous_export": previous[1]} if previous and close else {}),
                }
                return out_path
            return takes.sheet(os.path.join(folder, f"export_{tag}.jpg"), rows, close, whole)
        except Exception as err:  # noqa: BLE001 (delivery must not fail if preview sheet cannot render)
            self._last_export_sheet_error = f"{type(err).__name__}: {err}"
            return None

    def _reject_reason(self, raw_value, path, *, tool):
        """Read-only explanation for a known non-deliverable input after ownership guards reject it."""
        prefix = f"final_run {raw_value}" if tool == "finish" else "This path"
        real = os.path.realpath(path) if isinstance(path, str) and path else None
        sources = [str(c) for c in (getattr(self.video, "path", None), getattr(self.a, "video", None))
                   if isinstance(c, (str, os.PathLike)) and str(c)]
        if raw_value == "@source" or (real and any(os.path.realpath(c) == real for c in sources)):
            return f"{prefix} is the untouched original source, not an edited result; it has no delivery action."
        handles = getattr(self.video, "handles", None)
        if handles is not None and isinstance(raw_value, str) and len(raw_value) == 20:
            try:
                saved = handles._load(raw_value)
            except (ToolError, OSError, ValueError):
                saved = None
            if isinstance(saved, dict) and isinstance(saved.get("tool"), str):
                label = "dry-run preview" if saved.get("kind") == "preview" else "unexecuted"
                return f"{prefix} is a saved {label} handle for {saved['tool']}, not a delivered result."
        role = unregistered_role(path, self.program)
        if role == "exported_delivery" and tool == "export_video":
            return "Already an exported delivery from export_video; no second export_video is needed. Use its finish_args."
        if role == "remove_by_layers_first":
            return (f"{prefix} is an intermediate remove_by_layers.first preview (not the chain's registered take) "
                    "with no direct delivery action; use the chain's draft_call (remove_by_layers with draw=false) "
                    "to produce a deliverable 0-NFE take.")
        if role == "draft_tint":
            return f"{prefix} is a raw tint intermediate preview with no direct delivery action."
        if role == "export_view":
            return f"{prefix} is a source/reconstruction comparison view, not an edited delivery. Use finish_args."
        return None

    def made_file(self, path):
        """Whether the file at `path` (absolute) is one the session made: a video one of its calls returned
        (remove_by_layers names its output after the take) or its code wrote (write_video), or one in its folder or
        the runs that a layer tool named after one of its renders. Paths are judged
        where their links lead: the code's process and a tool's name their files from the folder's real path."""
        real, stem = os.path.realpath(path), f"_{os.path.splitext(os.path.basename(path))[0]}_"
        roots = [os.path.realpath(r) for r in (self.dir, os.path.join(RH, "runs"))]
        from freedirector.harness import client
        if inside(real, [os.path.join(client.OUT, "animation")]):
            if path not in self.made:
                return False
            try:
                display_proof(path, self.program, self.jobs)
                return True
            except (OSError, ValueError, KeyError, ToolError):
                return False
        if not os.path.isfile(path):
            return False
        if real in {os.path.realpath(m) for m in self.made}:
            return True
        if unregistered_role(path, self.program) is not None:
            return False
        return inside(real, roots) and any(f"_{job}_" in stem for job in self.jobs)

    def can_render(self):
        """Whether the session is offered a render tool: a plan it cannot carry out (a session that only plans, a
        planning session) may stay open at finish."""
        return self.allowed is None or bool(self.allowed & RENDERING)

    def set_plan(self, steps):
        """The plan replaced whole, kept as plan.json and plan.md (a checklist to read): at most one step in progress,
        and every step done, failed or skipped with its result."""
        if sum(s["status"] == "in_progress" for s in steps) > 1:
            return {"error": "one step in_progress at a time"}
        unsaid = [k + 1 for k, s in enumerate(steps) if s["status"] in CLOSED and not (s.get("result") or "").strip()]
        if unsaid:
            return {"error": f"steps {unsaid} are closed without a result: say what you measured or saw, or why"}
        self.plan = steps
        with open(os.path.join(self.dir, "plan.json"), "w") as fh:
            json.dump(steps, fh, indent=1)
        with open(os.path.join(self.dir, "plan.md"), "w") as fh:
            fh.writelines(f"- [{MARKS[s['status']]}] {s['step']}" + (f" ({s['result']})" if s.get("result") else "")
                          + "\n" for s in steps)
        left = [s["step"] for s in steps if s["status"] not in CLOSED]
        res = {"saved": "plan.md", "steps": len(steps), "open": len(left), **({"next": left[0]} if left else {})}
        if len(left) == 1 and not self.autonomous and getattr(self.a, "finish_edit", False) and self.can_render():
            res["before_finish"] = (
                "Close the remaining open step with its result using plan before calling finish; "
                "if it is a report step, mark it done once the report is ready."
            )
        return res

    def raw_refused(self):
        """Why a worker job as written is not this session's: its prompts are fixed (a job's prompt is not checked
        against them). A job from noise in a session editing a take is the agent's to choose, as in code."""
        if self.prompts:
            return "this session's prompts are fixed and a job as written could render under another: use the tools"
        return None

    def fixed(self, name, args):
        """In a session with fixed prompts, a render runs under them: a new take, a branch or a repair under the
        edit's prompt (a repair's default is its source's, the take's own when it repairs the take), a flowedit under
        the looks' prompt; the call's prompt set to it, or the refusal of another."""
        fixed = self.prompts.get(PINS[name])
        if fixed is None:
            return None
        with open(fixed) as fh:
            text = fh.read().strip()
        given = args.pop("prompt", None)
        path = args.pop("prompt_file", None)
        if path:
            path, given = os.path.join(self.dir, path), ""
            if os.path.isfile(path):
                with open(path) as fh:
                    given = fh.read()
        if given is not None and given.strip() != text:
            return f"this session's prompt is fixed: {fixed}, which every render uses; give no other prompt"
        if name in ("generate", "repair", "place_reference", "edit_region", "relight", "rotate_subject"):
            args["prompt"] = text
        else:
            args["prompt_file"] = fixed
        return None

    def misfit(self, name, args):
        """Why a call of one of the session's own tools does not fit the tool as offered (registry.misfit: an argument
        wrong, missing or unknown, never dropped, and the tool's form; a null counts as absent), or None. The harness
        checks its tools' calls itself."""
        if name in self.harness or name not in self.offered:
            return None
        refused = registry.misfit(name, present(args), self.offered[name])
        return {"error": refused} if refused else None

    def tool_result(self, name, raw, *, finish_only=False):
        """A call's result as the model reads it and the transcript keeps it: whole, a long one (a doc's detailed
        schemas, say) too; only --keep-recent cuts the older ones it sends (compacted)."""
        self.tool_preview = False
        self.recipe_tool = None
        self.invoked_tool = None
        if self.autonomous and self.done is not None:
            return json.dumps({"error": "This session already finished."})
        if finish_only and name != "finish":
            return json.dumps({"error": "Time is up: only finish is available."})
        try:
            args = json.loads(raw or "{}")
            if not isinstance(args, dict):
                raise ToolError("Give tool arguments as a JSON object")
            if self.video and name in self.video.controls and name in self.offered:
                args = registry.decode_containers(args, self.offered[name])
            res = self.misfit(name, args) or self.run_tool(name, args)
        except ToolError as e:
            res = {"error": f"ToolError: {e}"}
        except (ValueError, KeyError, OSError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as e:
            res = registry.error_payload(e)
        return json.dumps(res, separators=(",", ":")) if getattr(self.a, "video", None) else json.dumps(res)

    def image_message(self, brief=None):
        """The images the last calls showed, as one user message (an image shown twice in it, once).
        Isolates per-item load/decode failures, clears pending state and keeps valid siblings in order."""
        shown, seen = [], set()
        for p in self.images:
            if isinstance(p, str):
                if p in seen:
                    continue
                seen.add(p)
            elif p in shown:
                continue
            shown.append(p)
        cache = getattr(self, "_image_cache", {})
        self.images = []
        self._image_cache = {}
        if getattr(self.a, "keep_images", None) == 0:
            note = "Local images saved, image input disabled. " + ", ".join(map(str, shown))
            return {"role": "user", "content": f"{brief}\n\n{note}" if brief else note}
        loaded, failed, loaded_shas = [], [], {}
        for p in shown:
            expected_sha = self._expected_review_sheet_sha(p)
            url, err = _load_image_url(p, cache, expected_sha256=expected_sha)
            if err is not None:
                failed.append((p, err))
            else:
                loaded.append((p, url))
                if expected_sha is not None:
                    loaded_shas[p] = expected_sha
        self._record_review_image_delivery(loaded, failed, verified_shas=loaded_shas)
        note = _image_error_note(failed) if failed else None
        if not loaded and note:
            return {"role": "user", "content": f"{brief}\n\n{note}" if brief else note}
        if brief is None:
            header = "The images from your last tool calls, in order: " + ", ".join(p for p, _ in loaded)
        elif failed:
            order = "Attached images, in order: " + ", ".join(p for p, _ in loaded)
            header = f"{brief}\n\n{order}" if brief else order
        else:
            header = brief
        parts = [{"type": "text", "text": header}]
        for _, url in loaded:
            parts.append({"type": "image_url", "image_url": {"url": url}})
        if note:
            parts.append({"type": "text", "text": note})
        return {"role": "user", "content": parts}


def on_openrouter(url):
    p = urllib.parse.urlparse(url)
    return p.scheme == "https" and p.hostname == "openrouter.ai"


def endpoint(url):
    """--base-url without its trailing slash: an http(s) URL with no user or password in it (the URL is logged)."""
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise SystemExit(f"--base-url: not an http(s) URL: {url}")
    if p.username is not None or p.password is not None or p.query or p.fragment:
        raise SystemExit("--base-url: give the key with --api-key-file or --api-key-env, not in the URL")
    return url.rstrip("/")


def api_key(a):
    """The endpoint's key: --api-key-file's content, else the named variable's value ($OPENROUTER_API_KEY on
    OpenRouter); none for an endpoint named without one, so no key goes where it was not meant to. A key named but
    empty, or holding a line break, stops the session."""
    if a.api_key_file:
        with open(os.path.expanduser(a.api_key_file)) as fh:
            key, named = fh.read().strip(), "--api-key-file"
    elif a.api_key_env:
        key, named = os.environ.get(a.api_key_env, ""), f"${a.api_key_env}"
    elif a.api_key_env is None and on_openrouter(a.base_url):
        key, named = os.environ.get("OPENROUTER_API_KEY", ""), ""
    else:
        return ""
    if named and not key:
        raise SystemExit(f"{named} holds no key")
    if "\n" in key or "\r" in key:
        raise SystemExit(f"{named or '$OPENROUTER_API_KEY'}: the key holds a line break")
    return key


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is an error: the request and its key go to the endpoint given, nowhere else."""

    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect, model_timing.HTTPClock, model_timing.HTTPSClock)


def top_effort(url, model):
    """The model's highest reasoning effort among those OpenRouter lists for it."""
    with OPENER.open(f"{url}/models", timeout=120) as r:
        listed = {m["id"]: m for m in json.load(r)["data"]}
    efforts = ((listed.get(model) or {}).get("reasoning") or {}).get("supported_efforts") or []
    for effort in ("max", "xhigh", "high"):
        if effort in efforts:
            return effort
    raise SystemExit(f"{model}: OpenRouter lists no high reasoning effort ({efforts})")


REASONING = ("reasoning_details", "reasoning_content", "reasoning")      # a reply's reasoning, as providers name it


def reply(message):
    """A model's reply as the history keeps it and sends it back: its text, its tool calls and its reasoning as the
    provider returned it, once (OpenRouter returns its text twice, as reasoning and in reasoning_details): its
    reasoning_details where it gives them (the text and any signature), else its reasoning text under its own name."""
    entry = {"role": "assistant", "content": message.get("content") or ""}
    said = next((k for k in REASONING if message.get(k)), None)
    if said:
        entry[said] = message[said]
    if message.get("tool_calls"):
        entry["tool_calls"] = [{"id": c["id"], "type": "function", "function": c["function"]}
                               for c in message["tool_calls"]]
    return entry


def pictured(message):
    """Whether `message` is an image message: the user's, with images in it."""
    return message["role"] == "user" and isinstance(message.get("content"), list) and any(
        part.get("type") == "image_url" for part in message["content"])


def idle(messages):
    """How many of the model's last turns in a row called no tool (each answered with a nudge): --max-nudges counts
    on from them when a session goes on."""
    n = 0
    for m in reversed(messages):
        if m["role"] == "tool" or m["role"] == "assistant" and m.get("tool_calls"):
            break
        n += m["role"] == "assistant"
    return n


def append_user(messages, message):
    """Append a user message, merging adjacent user messages so strict chat templates never see consecutive user turns."""
    if messages and messages[-1].get("role") == "user":
        prev, curr = messages[-1].get("content"), message.get("content")
        if isinstance(prev, str) and isinstance(curr, str):
            if prev != curr:
                messages[-1] = {"role": "user", "content": prev + "\n\n" + curr}
            return
        if isinstance(prev, list) and isinstance(curr, str) and prev and prev[0].get("type") == "text":
            merged = [dict(prev[0], text=prev[0]["text"] + "\n\n" + curr), *prev[1:]]
            messages[-1] = {"role": "user", "content": merged}
            return
        to_parts = lambda c: list(c) if isinstance(c, list) else ([{"type": "text", "text": c}] if c else [])
        messages[-1] = {"role": "user", "content": to_parts(prev) + to_parts(curr)}
        return
    messages.append(message)


def _pure_image_inspection(batch):
    """True only when every call in the turn is a successful frames or view_image inspection."""
    if not batch:
        return False
    for name, invoked, result in batch:
        if not isinstance(result, dict):
            return False
        action = invoked if name == "tool_call" else name
        if action not in ("frames", "view_image"):
            return False
        if (result.get("error") or result.get("dry_run") or result.get("partial")
                or result.get("executed") is False or result.get("pending_review")
                or result.get("export_review") or result.get("export_recovery")
                or result.get("finish_args")):
            return False
        key = "shown" if action == "view_image" else "sheet"
        if not isinstance(result.get(key), str) or not result[key]:
            return False
    return True


def _pure_image_inspection_paths(batch):
    """Return distinct ordered result paths when every call in `batch` is a pure frames/view_image inspection."""
    if not _pure_image_inspection(batch):
        return None
    paths = []
    for name, invoked, result in batch:
        action = invoked if name == "tool_call" else name
        paths.append(result["shown" if action == "view_image" else "sheet"])
    return list(dict.fromkeys(paths))


_JPEG_DATA_URL_PREFIX = "data:image/jpeg;base64,"


def _clean_jpegs(message, expected):
    """Return the ordered tuple of `expected` JPEG data URLs if `message` is a clean image message with no load errors."""
    if not isinstance(message, dict) or expected < 1:
        return None
    content = message.get("content")
    if not isinstance(content, list) or len(content) != expected + 1:
        return None
    if not all(isinstance(part, dict) for part in content):
        return None
    if content[0].get("type") != "text" or not isinstance(content[0].get("text"), str):
        return None
    urls = []
    for part in content[1:]:
        if part.get("type") != "image_url":
            return None
        img = part.get("image_url")
        url = img.get("url") if isinstance(img, dict) else None
        if (not isinstance(url, str) or not url.startswith(_JPEG_DATA_URL_PREFIX)
                or len(url) <= len(_JPEG_DATA_URL_PREFIX)):
            return None
        urls.append(url)
    return tuple(urls)


def _jpegs_visible_in_history(messages, urls):
    """True iff every encoded JPEG data URL in `urls` is already present in the current conversation history."""
    needed = set(urls)
    if not needed:
        return False
    for msg in reversed(messages):
        if pictured(msg):
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img = part.get("image_url")
                    url = img.get("url") if isinstance(img, dict) else None
                    if url in needed:
                        needed.discard(url)
                        if not needed:
                            return True
    return False


class InspectionFeedback:
    """Shared per-conversation duplicate-sheet suppression for consecutive pure frames/view_image loops.

    Never persisted across restarts/rollovers. Compares the full ordered tuple of actual encoded JPEG data
    URLs (never filenames) for single-image turns and pure multi-image batches whose queued paths match the
    calls' distinct result paths, and only suppresses when history is untrimmed, every URL is still visible,
    and no edit or intervening work occurred.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_jpeg = None

    def deliver(self, session, messages, batch, *, note=None, drop_images=False):
        """Append optional `note` and any queued images (suppressing consecutive identical pure inspection batches).

        Always preserves Session.image_message() proof delivery bookkeeping and cache clearing, and never
        suppresses individual images from a changed, reordered, mixed, errored, or unshown-review batch.
        """
        out = {"note": note, "images": None, "image_s": 0.0, "suppressed": None, "suppressed_text": None}
        if note:
            append_user(messages, {"role": "user", "content": note})
        if not session.images:
            self.reset()
            return out
        if drop_images:
            session.images.clear()
            if hasattr(session, "_image_cache"):
                session._image_cache.clear()
            self.reset()
            return out
        shown = list(session.images)
        all_str = all(isinstance(p, str) for p in shown)
        unique_paths = list(dict.fromkeys(shown)) if all_str else []
        untrimmed = (
            getattr(session.a, "keep_images", None) is None
            and not getattr(session.a, "keep_recent", None)
        )
        pure_paths = _pure_image_inspection_paths(batch)
        pure = (
            untrimmed
            and not getattr(session, "selecting", False)
            and all_str
            and pure_paths is not None
            and (len(unique_paths) == 1 or unique_paths == pure_paths)
        )
        unshown_review = False
        if pure:
            state = getattr(session, "_review", None)
            if isinstance(state, dict):
                sheet_map = state.get("sheet_to_keys") or {}
                shown_keys = state.get("shown") or set()
                for path in unique_paths:
                    if any(
                        rkey not in shown_keys
                        for k in _sheet_path_keys(path)
                        for rkey in sheet_map.get(k, ())
                    ):
                        unshown_review = True
                        break
        before_images = time.perf_counter()
        img_msg = session.image_message()
        out["image_s"] = round(time.perf_counter() - before_images, 4)
        urls = _clean_jpegs(img_msg, len(unique_paths)) if pure and not unshown_review else None
        if urls is not None and urls == self.last_jpeg and _jpegs_visible_in_history(messages, urls):
            if len(unique_paths) == 1:
                dup_text = (
                    f"Same image already shown in the earlier view above (unchanged pixels: {unique_paths[0]}); "
                    "not re-attached. Refer to that earlier view instead of reopening it."
                )
            else:
                dup_text = (
                    f"Same images already shown in the earlier view above "
                    f"(unchanged pixels: {', '.join(unique_paths)}); "
                    "not re-attached. Refer to that earlier view instead of reopening them."
                )
            append_user(messages, {"role": "user", "content": dup_text})
            out["suppressed"] = shown
            out["suppressed_text"] = dup_text
            return out
        append_user(messages, img_msg)
        out["images"] = shown
        self.last_jpeg = urls
        return out


def resumed(path, messages, s, checks=None):
    """A session's history rebuilt from its transcript after it stopped (a restart, a preempted container): every
    turn, tool result, nudge and image message in order, the renders made (s.jobs), the cost spent and the hours run.
    A last turn whose tool calls did not all get their results is dropped, so the model is asked again. Returns
    (messages, spent, next turn, seconds run)."""
    spent, turn, first, last = 0.0, 0, None, None
    functions = {}
    opening, batch = list(messages), []

    def settle():
        if checks is not None and batch:
            checks.after(s, batch)
            batch.clear()

    with open(path) as fh:
        recs = [json.loads(line) for line in fh if line.strip()]
    for r in recs:
        first, last = first or r.get("t"), r.get("t") or last
        if r["role"] in ("assistant", "aside", "rollover"):
            settle()
        if r["role"] == "rollover":
            messages, functions = list(opening), {}
            if checks is not None:
                checks.reason = r["reason"] if r.get("selecting") else None
        if r["role"] == "assistant":
            msg = reply(r)
            functions = {call["id"]: call["function"] for call in msg.get("tool_calls", ())}
            if r.get("model"):
                msg["_model"] = r["model"]
            messages.append(msg)
            spent += (r.get("usage") or {}).get("cost") or 0.0
            turn = r.get("turn", turn) + 1
        elif r["role"] == "aside":
            spent += (r.get("usage") or {}).get("cost") or 0.0
            if checks is not None and r.get("finish_reason") == "length":
                turn = r["turn"] + 1
                checks.reason = "length"
        elif r["role"] in ("tool", "policy"):
            if r["role"] == "tool":
                messages.append({"role": "tool", "tool_call_id": r["tool_call_id"], "content": r["content"]})
            jobs = r.get("renders") or ([r["render"]] if r.get("render") else [])
            s.jobs += jobs
            if jobs and s._generated_take_review():
                s._restore_audio_requests(r, functions.get(r["tool_call_id"]), jobs)
                for job, binding in (r.get("render_digests") or {}).items():
                    if (job in jobs and isinstance(binding, list) and len(binding) == 2
                            and isinstance(binding[0], str) and _valid_sha256(binding[1])):
                        s._review_state()["render_digests"][job] = tuple(binding)
            s.made.update(r.get("made") or ())
            try:
                data = json.loads(r["content"])
            except (TypeError, ValueError):
                data = {}
            if r.get("name") in ("export_video", "tool_call", "edit_subject", "finish"):
                if r.get("name") == "finish":
                    if isinstance(data, dict) and isinstance(data.get("export"), dict):
                        s._record_export(data["export"], r.get("made") or (), require_verified=True, live=False)
                        s._record_resumed_review(data["export"])
                    if isinstance(data, dict) and isinstance(data.get("export_review"), dict):
                        s._record_resumed_review(data, from_finish=True)
                elif r.get("name") == "edit_subject":
                    if isinstance(data, dict) and isinstance(data.get("export_review"), dict):
                        s._record_resumed_review(data)
                else:
                    s._record_export(data, r.get("made") or (), require_verified=(r.get("name") != "export_video"),
                                     live=False)
                    if isinstance(data, dict):
                        s._record_resumed_review(data)
            if checks is not None and r["role"] == "tool":
                batch.append((r.get("name"), r.get("invoked"), data))
        elif r["role"] == "user" and "images" in r:
            raw_images = r["images"] if isinstance(r["images"], list) else []
            if all(isinstance(p, str) and p and "\x00" not in p and not os.path.exists(p) for p in raw_images):
                s.images = []
                append_user(messages, {"role": "user", "content": "The images from your last tool calls: (no longer on disk)"})
            else:
                s.images = list(raw_images)
                settle()  # Count repeated observations before image_message drains the queue.
                append_user(messages, s.image_message())
        elif r["role"] == "user":
            if isinstance(r.get("suppressed_images"), list):
                s.images = list(r["suppressed_images"])
                settle()
                s.images = []
            append_user(messages, {"role": "user", "content": r["content"]})
    settle()
    calls = [m for m in messages if m["role"] == "assistant"]
    if calls and calls[-1].get("tool_calls"):
        asked = {c["id"] for c in calls[-1]["tool_calls"]}
        answered = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
        if not asked <= answered:
            cut = max(i for i, m in enumerate(messages) if m is calls[-1])
            messages = messages[:cut]
    stamp = lambda t: datetime.datetime.fromisoformat(t).timestamp()
    run = stamp(last) - stamp(first) if first and last else 0.0
    return messages, spent, turn, run


def compacted(messages, keep_recent=None, keep_images=None, old_text=1500):
    """The history sent to the model: by default all of it as it was said, every message whole, the reasoning the
    provider returned and every image message with its images. With keep_recent (none or 0: no cut), the brief and at
    least the last `keep_recent` messages in full; older tool results cut to `old_text` characters and older
    reasoning dropped. The cut moves BLOCK messages at a time, so the history's start stays the same between moves
    and the provider's prompt cache holds (Kimi K3.1 Pro: $0.25 a 125K-token turn missed, $0.03 cached). With
    keep_images (0 too), images only in the last `keep_images` image messages, the others named by their paths. No
    message is dropped, so every tool call keeps its result; the transcript keeps everything."""
    if not keep_recent and keep_images is None:
        return messages
    shown = [i for i, m in enumerate(messages) if pictured(m)]
    hidden = set(shown) - set(shown if keep_images is None else shown[-keep_images:] if keep_images else [])
    cut = (len(messages) - keep_recent) // BLOCK * BLOCK if keep_recent else 0
    out = []
    for i, m in enumerate(messages):
        if i in hidden:
            text = "\n".join(p["text"] for p in m["content"] if p.get("type") == "text")
            note = " (image input disabled)" if keep_images == 0 else " (shown earlier, use view_image to reopen)"
            m = {"role": m["role"], "content": text + note}
        elif 1 < i < cut and m["role"] == "tool" and len(m["content"]) > old_text:
            m = dict(m, content=m["content"][:old_text] + " ... [an older result, cut here; the session's transcript "
                                                          "keeps it whole]")
        elif 1 < i < cut and m["role"] == "assistant":
            m = {k: v for k, v in m.items() if k not in REASONING}
        out.append(m)
    return out


def _strip_foreign_reasoning(messages, model):
    """Strip reasoning fields from assistant messages produced by a different model, and drop internal _model tags."""
    if not any("_model" in m for m in messages):
        return messages
    out = []
    for m in messages:
        origin = m.get("_model")
        foreign = m.get("role") == "assistant" and origin is not None and origin != model
        if foreign or "_model" in m:
            drop = (set(REASONING) | {"_model"}) if foreign else {"_model"}
            m = {k: v for k, v in m.items() if k not in drop}
        out.append(m)
    return out


def request(a, messages, tools):
    """One turn's chat-completions body and headers: the history (compacted only as --keep-recent and --keep-images
    say, with foreign-model reasoning stripped), max_tokens only when given (--max-tokens), optional temperature/top_p,
    OpenRouter's reasoning and usage fields on OpenRouter only, an effort other than max as reasoning_effort elsewhere,
    then the server's own fields (--extra-body, where null values clear a key)."""
    history = _strip_foreign_reasoning(messages, a.model)
    body = {"model": a.model, "messages": compacted(history, getattr(a, "keep_recent", None),
                                                    getattr(a, "keep_images", None)),
            "tools": tools, "tool_choice": "auto"}
    if getattr(a, "temperature", None) is not None:
        body["temperature"] = a.temperature
    if getattr(a, "top_p", None) is not None:
        body["top_p"] = a.top_p
    if getattr(a, "max_tokens", None) is not None:
        body["max_tokens"] = a.max_tokens
    if on_openrouter(a.base_url):
        body.update(reasoning={"effort": a.effort}, usage={"include": True})
    elif a.effort not in ("max", None, ""):
        body["reasoning_effort"] = a.effort
    if getattr(a, "stream_timing", False):
        body.update(stream=True, stream_options={"include_usage": True})
    for k, v in (a.extra_body or {}).items():
        if v is None:
            body.pop(k, None)
        else:
            body[k] = v
    if body.get("stream") is False and "stream_options" not in (a.extra_body or {}):
        body.pop("stream_options", None)
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {a.key}"} if a.key else {})}
    return body, headers


_SAFE_NONSECRET_KEYS = frozenset({
    "MAX_TOKENS", "MAX_COMPLETION_TOKENS", "MAX_OUTPUT_TOKENS", "MAX_PROMPT_TOKENS",
    "MIN_TOKENS", "TOKEN_BUDGET", "NUM_TOKENS", "STOP_TOKEN_IDS",
})
_SECRET_KEY_TOKENS = frozenset({
    "KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD",
    "CREDENTIAL", "CREDENTIALS", "AUTHORIZATION", "AUTH", "COOKIE", "BEARER",
})
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)[^\s\"',;]+")
_API_KEY_RE = re.compile(r"\b(sk-[A-Za-z0-9._-]{8,}|hf_[A-Za-z0-9]{8,})")
_JSON_SECRET_KV_RE = re.compile(r'("((?:\\.|[^"\\\r\n]){1,128})"\s*:\s*")((?:\\.|[^"\\])*)("|$)')
_ESCAPED_JSON_SECRET_KV_RE = re.compile(
    r'(\\"((?:\\\\|\\[^"\\\r\n]|[^"\\\r\n]){1,128})\\"\s*:\s*\\")((?:\\\\\\"|\\\\|\\[^"\\]|[^"\\])*)(\\"|$)'
)


def _is_secret_key(k):
    if not isinstance(k, str):
        return False
    upper = k.upper()
    if upper in _SAFE_NONSECRET_KEYS:
        return False
    return any(word in _SECRET_KEY_TOKENS for word in re.split(r"[^A-Z0-9]+", upper) if word)


def _secret_values(obj, *, _under_secret=False):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_secret_values(v, _under_secret=_under_secret or _is_secret_key(k)))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.extend(_secret_values(item, _under_secret=_under_secret))
    elif _under_secret and isinstance(obj, str):
        val = obj.strip()
        if val:
            m = re.fullmatch(r"(?i)(?:Bearer|Basic|Token)\s+(\S+)", val)
            if m:
                found.append(m.group(1))
            else:
                found.append(obj)
                if val != obj:
                    found.append(val)
    return found


def _parse_json_maybe(value):
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            return json.loads(value)
        except ValueError:
            return value
    if isinstance(value, list):
        return [_parse_json_maybe(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_parse_json_maybe(item) for item in value)
    return value


def _session_secrets(a):
    raw = []
    key = getattr(a, "key", "")
    if isinstance(key, str) and key.strip():
        raw.append(key)
    raw.extend(_secret_values(_parse_json_maybe(getattr(a, "extra_body", None))))
    raw.extend(_secret_values(_parse_json_maybe(getattr(a, "escalate", None))))
    return tuple(dict.fromkeys(s for s in raw if isinstance(s, str) and s.strip()))


def _redact_json_kv(match):
    if _is_secret_key(match.group(2)):
        return f"{match.group(1)}[REDACTED]{match.group(4)}"
    return match.group(0)


def _redact(text, secrets=()):
    text = text if isinstance(text, str) else str(text)
    text = _JSON_SECRET_KV_RE.sub(_redact_json_kv, text)
    text = _ESCAPED_JSON_SECRET_KV_RE.sub(_redact_json_kv, text)
    if isinstance(secrets, str):
        items = (secrets,) if secrets else ()
    else:
        items = tuple(s for s in (secrets or ()) if isinstance(s, str) and s)
    for secret in sorted(set(items), key=len, reverse=True):
        if not secret.strip():
            continue
        if len(secret) >= 4:
            text = text.replace(secret, "[REDACTED]")
        else:
            text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(secret)}(?![A-Za-z0-9])", "[REDACTED]", text)
    text = _BEARER_RE.sub(r"\1[REDACTED]", text)
    return _API_KEY_RE.sub("[REDACTED]", text)


def _redact_obj(obj, secrets=()):
    if isinstance(obj, dict):
        return {
            k: ("[REDACTED]" if _is_secret_key(k) else _redact_obj(v, secrets))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_redact_obj(v, secrets) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_redact_obj(v, secrets) for v in obj)
    if isinstance(obj, str):
        return _redact(obj, secrets)
    return obj


class Refused(Exception):
    """The endpoint refused a model call for good (a provider's content check, a bad request, retries spent): what
    it said. The session ends on it."""


def complete(a, messages, tools):
    preparing = time.perf_counter()
    secrets = _session_secrets(a)
    body, headers = request(a, messages, tools)
    req = urllib.request.Request(f"{a.base_url}/chat/completions", data=json.dumps(body).encode(), headers=headers)
    prepared = time.perf_counter()
    for attempt in range(6):
        try:
            started = time.perf_counter()
            with OPENER.open(req, timeout=3600) as r:
                headers_s = time.perf_counter() - started
                resp = model_timing.read(r, body, started, attempt + 1)
                if "_timing" in resp:
                    resp["_timing"].update(getattr(r, "_request_clock", {}))
                    resp["_timing"].update(request_bytes=len(req.data), prepare_s=round(prepared-preparing, 4),
                                           retry_s=round(started-prepared, 4) if attempt else 0.,
                                           headers_s=round(headers_s, 4))
                return resp
        except (model_timing.StreamError, json.JSONDecodeError) as e:
            raise Refused(_redact(f"Invalid provider reply: {e}", secrets)) from None
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or attempt == 5:     # refused for good: say what the server said
                raw_bytes = e.read(65536) or b""
                raw = raw_bytes.decode(errors="replace") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
                body_text = _redact(raw, secrets)[:2000]
                raise Refused(f"HTTP {e.code}: {body_text}") from None
            print(f"{now()} model call failed (HTTP {e.code}); retrying", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 5:
                if isinstance(e, urllib.error.URLError):
                    raise urllib.error.URLError(_redact(str(e.reason), secrets)) from None
                raise type(e)(_redact(str(e), secrets)) from None
            print(f"{now()} model call failed ({_redact(str(e), secrets)}); retrying", flush=True)
        time.sleep(30 * (attempt + 1))


def main(argv=None):
    run(argv)


def run(argv=None):
    """Run a session and return only the chosen, verified video export, if any."""
    with contextlib.ExitStack() as resources:
        return _run_session(argv, resources)


def _run_session(argv, resources):
    p = argparse.ArgumentParser(prog="freedirector agent", description="An editing agent of any OpenAI-compatible chat model "
                                "with function calling, working from a brief in a folder of its own.")
    p.add_argument("session", help="the session's folder: its notes, prompts, program, transcript and report")
    p.add_argument("brief", help="a markdown file: the take, the request, the budget, the report wanted; with --take, "
                   "the user's request alone")
    p.add_argument("--take", default="", help="the job to edit: the brief is then the user's message, and the session's "
                   "folder, notes and report are the runner's to say")
    p.add_argument("--video", help="use a local video, its frame overview, and on-demand FreeDirector tools")
    p.add_argument("--reference", action="append", default=[], help="a user-supplied reference image for "
                   "--video, repeat in priority order")
    p.add_argument("--reference-video", action="append", default=[], help="a user-supplied reference clip for "
                   "--video, repeat in priority order after the images")
    p.add_argument("--max-renders", type=int, default=0, help="refuse a render (generate, branch, flowedit, repair, "
                   "latent_edit) past this many (0: no cap)")
    workflow = p.add_mutually_exclusive_group()
    workflow.add_argument("--plan-only", action="store_true", help="with --take: a session that only looks and writes "
                          "its plan (no tool that queues a job is offered), then finishes with its steps open")
    workflow.add_argument("--autonomous", action="store_true", help="let the editor decide when to plan, review, "
                          "retry and finish; keep delivery checks and explicit budgets")
    p.add_argument("--model", default=None, help="the endpoint's name of the model, e.g. qwen/qwen4-35b-a3b "
                   "(default $FREEDIRECTOR_CHAT_MODEL)")
    p.add_argument("--base-url", default=None, help="the OpenAI-compatible endpoint (default "
                   "$FREEDIRECTOR_CHAT_BASE_URL, else OpenRouter; a server of your own: http://localhost:8000/v1)")
    keys = p.add_mutually_exclusive_group()
    keys.add_argument("--api-key-file", default="", help="a file holding the endpoint's key")
    keys.add_argument("--api-key-env", default=None, help="the variable holding the endpoint's key (default "
                      "$FREEDIRECTOR_CHAT_API_KEY_ENV when using the configured base URL, else OPENROUTER_API_KEY on "
                      "OpenRouter, none elsewhere)")
    p.add_argument("--effort", default="max", help="the reasoning effort: max is the highest OpenRouter lists for "
                   "the model, and the server's own default elsewhere; another value is sent as it is")
    p.add_argument("--escalate", action="append", default=[], help="a step up from --effort, taken when the session's "
                   "own record says an edit is not settled (freedirector/orchestration/effort.py): an effort, or a JSON object with effort "
                   "and optional model and extra_body; repeat for more steps (default none)")
    p.add_argument("--extra-body", default="", help="JSON fields added to every request, for the server's own "
                   "options (e.g. '{\"chat_template_kwargs\": {\"enable_thinking\": true}}')")
    p.add_argument("--stream-timing", action=argparse.BooleanOptionalAction, default=None,
                   help="measure time to first output via streaming (default on OpenRouter, off elsewhere)")
    opt_float = lambda v: None if str(v).strip().lower() in ("none", "null", "off", "") else float(v)
    p.add_argument("--temperature", type=opt_float, default=1.0, help="sampling temperature, or 'none' to omit")
    p.add_argument("--top-p", type=opt_float, default=0.95, help="nucleus sampling top_p, or 'none' to omit")
    p.add_argument("--max-tokens", type=int, default=None, help="the most tokens a reply may take, sent only when "
                   "given (default: none sent, the endpoint's own)")
    p.add_argument("--max-cost", type=float, default=None, help="end the session once the costs the endpoint reports "
                   "pass this (USD; OpenRouter reports them); default no limit")
    p.add_argument("--max-turns", type=int, default=None, help="end the session after this many model turns, "
                   "counted on when it goes on; default no limit")
    p.add_argument("--max-hours", type=float, default=None, help="end the session after this many hours, counted on "
                   "when it goes on, its final check within them; default no limit")
    p.add_argument("--max-nudges", type=int, default=None, help="end the session when the model calls no tool after "
                   "this many nudges in a row; default no limit")
    p.add_argument("--keep-recent", type=int, default=None, help="compact the history: messages sent in full at least "
                   "(up to BLOCK - 1 more); older tool results are cut and older reasoning dropped (default, or 0: "
                   "send the whole history)")
    p.add_argument("--keep-images", type=int, default=None, help="send images in this many latest image messages "
                   "only, the others named by their paths (0: none); default all")
    p.add_argument("--tools", default="", help="comma-separated tool names, for a session of one step: only these "
                   "are offered and run (finish always); default all")
    p.add_argument("--finish-edit", action="store_true",
                   help="allow pixel finishing with " + ", ".join(FINISHING))
    p.add_argument("--code", action="store_true", help="the agent edits by writing Python against the editing API "
                   "(freedirector.edit) in a sandbox: one python tool, with plan, guide and finish")
    p.add_argument("--api-level", default="pixels", choices=("actions", "edits", "harness", "raw", "pixels"),
                   help="with --code, the API the code sees: every level by default (pixels: with read_frames() and "
                        "write_video(), frames as arrays and clips written in the session's folder, under all the "
                        "others); a level above limits it, for a test: actions (the recipes alone), edits "
                        "(with Edit, batch, Region and redraw), harness (with tool(), any harness tool) or raw (with "
                        "job(), a worker job as written, the stored latents and attention as arrays, masks and states "
                        "handed back as files)")
    p.add_argument("--dry-run-only", action="store_true", help="every call that queues a worker job (a tool taking "
                   "wait, or a chain of them) is a dry run: a session of a step that only looks and plans, with no "
                   "worker. With --video also preview pixel actions, pass checks and delivery")
    p.add_argument("--prompt-file", default="", help="the edit's prompt, fixed: every generate, branch, repair, place_reference and edit_region "
                   "renders under it and the agent writes no other (a test of the edits alone, under a prompt known to "
                   "work)")
    p.add_argument("--look-prompt-file", default="", help="flowedit's prompt, fixed the same way (the looks' words "
                   "written in)")
    p.add_argument("--docs", default=",".join(DOCS), help="the docs the model may read, comma-separated paths in the "
                   "documentation root (default: bundled guides in an installation, README.md and docs in a checkout)")
    a = p.parse_args(argv)
    resolved_model, resolved_url, resolved_key_env = resolve_chat_config(
        model=a.model,
        base_url=a.base_url,
        api_key_env=a.api_key_env,
        default_base_url=OPENROUTER,
    )
    a.model = resolved_model
    if not a.model:
        p.error("the following arguments are required: --model (or set FREEDIRECTOR_CHAT_MODEL)")
    a.base_url = resolved_url
    if not a.api_key_file:
        a.api_key_env = resolved_key_env
    if a.reference and not a.video:
        p.error("--reference requires --video")
    if a.reference_video and not a.video:
        p.error("--reference-video requires --video")
    if a.video:
        if a.take or a.code or a.tools or a.plan_only:
            p.error("--video uses the compact tool interface. Omit --take, --code, --tools and --plan-only")
        if not os.path.isfile(a.video):
            p.error("--video needs an existing file")
        if any(not os.path.isfile(p) for p in a.reference_video):
            p.error("--reference-video needs an existing file")
    if any(n is not None and n < 0 for n in (a.keep_recent, a.keep_images)):
        raise SystemExit("--keep-recent and --keep-images: 0 or more")
    a.docs = [d.strip().rstrip("/") for d in a.docs.split(",") if d.strip()]
    if any(os.path.isabs(d) or ".." in d.split("/") or os.path.normpath(d) == "." for d in a.docs):
        raise SystemExit("--docs: paths inside the repository, relative to it, not the repository itself")
    a.base_url = endpoint(a.base_url)
    try:
        a.extra_body = json.loads(a.extra_body) if a.extra_body else {}
    except ValueError as e:
        raise SystemExit(f"--extra-body: not JSON ({e})")
    if a.stream_timing is None:
        a.stream_timing = on_openrouter(a.base_url)
    if not isinstance(a.extra_body, dict) or {"model", "messages", "tools"} & set(a.extra_body):
        raise SystemExit("--extra-body: a JSON object of the server's own fields (not model, messages or tools)")
    a.key = api_key(a)
    if a.take and not os.path.isfile(os.path.join(RH, "runs", "jobs", a.take, "record.json")):
        raise SystemExit(f"--take: no job {a.take} in {RH}/runs/jobs")
    if a.plan_only and not a.take:
        raise SystemExit("--plan-only plans the edit of a take: give --take")
    if a.code and not a.take:
        raise SystemExit("--code edits a take: give --take")
    if a.code and (a.prompt_file or a.look_prompt_file):
        raise SystemExit("--code: the code passes its prompts to the actions; --prompt-file is for tool calls")
    if a.code:
        if refused := _code_refused():
            raise SystemExit(refused)
    if on_openrouter(a.base_url):
        if not a.key:
            raise SystemExit("OpenRouter needs a key: --api-key-file, or $OPENROUTER_API_KEY")
        if a.effort == "max":
            a.effort = top_effort(a.base_url, a.model)
    transcript = os.path.join(os.path.abspath(a.session), "transcript.jsonl")
    if os.path.exists(transcript):
        with open(transcript) as fh:
            if any('"role": "end"' in line for line in fh):
                raise SystemExit(f"{a.session} holds a session that has ended: give a new folder")
    s = resources.enter_context(contextlib.closing(Session(a)))
    tools = offered(harness_tools() + own_tools(a.docs, autonomous=a.autonomous), a.finish_edit)
    if a.plan_only:                              # nothing that queues a job: no wait, and no worker either (make_mask)
        tools = [t for t in tools if t["function"]["name"] not in QUEUED
                 and "worker" not in t["function"]["parameters"].get("properties", {})]
    if a.tools:
        wanted = set(a.tools.split(",")) | {"finish"}
        unknown = wanted - {t["function"]["name"] for t in tools}
        if unknown:
            raise SystemExit(f"--tools: no tools named {sorted(unknown)}")
        tools = [t for t in tools if t["function"]["name"] in wanted]
    if a.code:
        tools = code_tools(tools)
    os.makedirs(s.dir, mode=0o700, exist_ok=True)
    track_delivery = not a.dry_run_only and (a.keep_images != 0 or a.autonomous)
    if a.video:
        from freedirector.video_agent import Video
        s.video = Video(s, fn, tools)
        tools = s.video.tools
        s.review_before_finish = track_delivery
    elif a.take and not (a.code or a.plan_only or a.tools):
        from freedirector.video_agent import Take
        s.video = Take(s, fn, tools)
        tools = s.video.tools
        s.review_before_finish = bool(
            a.finish_edit and track_delivery
            and getattr(getattr(s.video, "planner", None), "origin", None) == "generated"
        )
    if a.keep_images == 0:
        tools = [t for t in tools if t["function"]["name"] != "view_image"]
    s.offered = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    s.allowed = set(s.offered)
    if s.video:
        s.allowed.update(s.video.names)
    path = os.path.join(s.dir, "transcript.jsonl")
    with open(a.brief) as fh:
        given = fh.read()
    pinned = "; ".join(PINNED[which].format(path=path) for which, path in (
        ("prompt", a.prompt_file), ("look", a.look_prompt_file)) if path)
    fixed = FIXED.format(pinned=pinned) if pinned else ""
    if a.video:
        messages = s.video.messages(given.strip(), fixed)
    elif a.code:
        cap = CODE_DRY if a.dry_run_only else CODE_CAP.format(n=a.max_renders) if a.max_renders else ""
        brief = (OPEN_SESSION if a.autonomous else CODE_SESSION).format(take=a.take, folder=s.dir, cap=cap)
        if a.autonomous:
            brief += f'Use open_take("{a.take}") in the python sandbox. A clip written there can be final_run.'
        messages = [{"role": "system", "content": code_system(brief, a.api_level, autonomous=a.autonomous)},
                    {"role": "user", "content": given.strip()}]
    elif a.plan_only:
        brief = PLAN_ONLY.format(take=a.take, folder=s.dir) + fixed
        messages = [{"role": "system", "content": system(brief)}, {"role": "user", "content": given.strip()}]
    elif a.take:
        cap = CAP.format(n=a.max_renders) if a.max_renders else ""
        brief = (OPEN_SESSION if a.autonomous else SESSION).format(take=a.take, folder=s.dir, cap=cap) + fixed
        if s.video:
            brief += (OPEN_TOOLS if a.autonomous else TAKE_TOOLS) + s.video.planner.hint(given)
            if s.video.planner.origin == "generated":
                brief += ("\nFor this generated take set keep_audio=true on branch or repair to retain "
                          "the source audio. Finish with the chosen render's job ID.")
                if a.finish_edit and "export_video" in s.video.names:
                    brief += " A pixel finish needs export_video with layer_video for sound. Use its export_call."
            if "latent_appearance" in s.video.planner.cards:
                brief += ('\nFor a single look, tool_call(recipe="latent_appearance", '
                          'args={source, query, time, before, phrase}) previews an exact substitution '
                          'in the stored prompt. Copy before literally. Check pose and motion as well as colour.')
        messages = [{"role": "system", "content": system(brief, autonomous=a.autonomous)},
                    {"role": "user", "content": given.strip()}]
        from freedirector.orchestration.selection import with_source_overview
        messages = with_source_overview(messages, s)
    else:
        messages = [{"role": "system", "content": system(given + fixed, autonomous=a.autonomous)},
                    {"role": "user", "content": f"Begin. The time is {now()}."}]
    if a.autonomous and a.dry_run_only and not (a.video or a.code):
        messages[0]["content"] += "\nDry run only. Worker jobs will not run."
    if a.autonomous and "check_final" in s.allowed and not a.dry_run_only:
        messages[0]["content"] += f"\nOptional check_final takes program={s.program!r}. It won't run automatically."
    if a.keep_images == 0:
        note = ("Image input is disabled. You receive text and local paths only. "
                "Treat sheets and previews as unseen. Report uncertain visual details honestly.")
        if "ask" in s.allowed:
            route = 'tool_call(name="ask")' if s.video else "ask"
            note += (f" Use {route} for local visual evidence. Give video, question and times in seconds. "
                     "Use mode=text for descriptions or mode=yes_no for binary checks. Use together=true "
                     "for one answer about motion. For pairs omit together and ask about against first, "
                     "video second. Optional crop=[left,top,right,bottom] in 0..1 applies to both. "
                     "Separate text answers can take substantial time per frame.")
            if getattr(s.video, "path", None):
                note += ' Use video="@source" before import. A frames sheet alone gives you no visual evidence.'
        messages[0]["content"] += "\n" + note
    opening = list(messages)
    checks = CheckBudget()
    spent, first, ran = 0.0, 0, 0.0
    resolve_top = (lambda m: top_effort(a.base_url, m)) if on_openrouter(a.base_url) else None
    effort = Effort(a, state_path=os.path.join(s.dir, "effort_state.json") if a.escalate else None,
                    resolve_top=resolve_top)
    if os.path.exists(path):
        messages, spent, first, ran = resumed(path, messages, s, checks if s.video and a.finish_edit else None)
        if a.autonomous:
            checks.reason = None  # Keep the prior session's candidates, not an old selection-only policy.
    log = resources.enter_context(open(path, "a"))

    def write(rec):
        log.write(json.dumps({"t": now(), **rec}) + "\n")
        log.flush()

    secrets = _session_secrets(a)
    mode = {"autonomous": True} if a.autonomous else {}
    write({"role": "start", **mode, "model": a.model, "base_url": a.base_url, "effort": a.effort,
           **({"escalate": _redact_obj(effort.steps[1:], secrets)} if a.escalate else {}),
           "sampling": {"temperature": a.temperature, "top_p": a.top_p}, "extra_body": _redact_obj(a.extra_body, secrets),
           "docs": a.docs, "tools": [t["function"]["name"] for t in tools],
           **({"resumed_at_turn": first} if first else {})})
    t0, nudges, ended, reason = time.time() - ran, idle(messages), "turn limit", None
    if s.end is not None:
        s.end -= ran
        s.deadline -= ran
    if first and not (s.deadline is not None and time.time() > s.deadline):
        note = (f"The session was restarted at {now()} after its container stopped; your history is as it was. "
                "Continue where you left off; notes.md has your record.")
        append_user(messages, {"role": "user", "content": note})
        write({"role": "user", "content": note})
    last = [t for t in tools if t["function"]["name"] == "finish"]
    delivery_mode = bool(s.video is not None and a.finish_edit and s._review_enabled())
    bounded = a.max_hours is not None or a.max_turns is not None or a.max_cost is not None
    s.selecting = False
    s.require_delivery = bool(checks.candidates) or (delivery_mode and bounded)
    preferred = None
    feedback = InspectionFeedback()

    def auto_finish(args, reason):
        started = time.perf_counter()
        before = set(s.made)
        text = s.tool_result("finish", json.dumps(args))
        write({"role": "policy", "name": "finish", "reason": reason, "args": args, "content": text,
               "made": sorted(s.made - before), "tool_s": round(time.perf_counter() - started, 4)})
        return json.loads(text)

    for turn in itertools.count(first) if a.max_turns is None else range(first, a.max_turns):
        late = s.deadline is not None and time.time() > s.deadline
        if a.autonomous and late and time.time() >= s.end:
            ended = "time limit"
            break
        if not a.autonomous and checks.candidates and not checks.reason and (late or a.max_turns == turn + 1):
            checks.reason = "time_reserve" if late else "turn_reserve"
        if checks.reason and not s.selecting:
            from freedirector.orchestration.selection import fresh
            messages = fresh(opening, s, checks, checks.reason)
            feedback.reset()
            # Restrict the model's tools, not the internal permissions that
            # finish needs to export an existing layer on its original clock.
            s.selecting = bool(checks.candidates)
            write({"role": "rollover", "turn": turn, "selecting": s.selecting,
                   "reason": checks.reason, "candidates": list(checks.candidates)})
            if s.selecting:
                tools = last
            else:
                checks.reset()
                nudges = 0
        if late and tools is not last:                          # time is up: a last turn, to finish
            tools = last
            if not a.autonomous:
                s.allowed = {"finish"}
            s.require_delivery = bool(a.autonomous and checks.candidates)
            feedback.reset()
            note = TIME_UP.format(renders=", ".join(s.jobs) or "none")
            append_user(messages, {"role": "user", "content": note})
            write({"role": "user", "content": note})
        elif late and time.time() > s.deadline + s.reserve:
            ended = "time limit"
            break
        if a.max_cost is not None and spent > a.max_cost:
            ended = "budget limit"
            break
        if s.video is not None and not s.selecting and not late and turn and a.max_turns is not None:
            # A bounded edit can need separate calls to composite, inspect, export and finish.
            # Keep the same tools and limits. Leave the decision to the editor.
            left = a.max_turns - turn
            if left in (4, 1):
                note = ("Session budget update. Four replies remain including this one. Allow time to check, "
                        "deliver and finish. Report gaps if only part of the request is achievable." if left == 4
                        else "Session budget update. This is the last reply. Call finish with the result you "
                             "actually kept and report any gaps.")
                append_user(messages, {"role": "user", "content": note})
                write({"role": "user", "content": note})
        if not s.selecting and not late and (a.max_cost is None or spent <= a.max_cost):
            if pre := effort.pre_doubt(s, messages):
                renders = f", and {a.max_renders - len(s.jobs)} renders are left" if a.max_renders else ""
                note = effort.up(s, pre, renders)
                feedback.reset()
                append_user(messages, {"role": "user", "content": note})
                write({"role": "user", "content": note, "escalated": list(pre), "level": effort.level})
        turn_tools = _with_finish_desc(tools, required=bool(s.require_delivery))
        try:
            while True:
                step_args = effort.args()
                started = time.perf_counter()
                resp = complete(step_args, messages, turn_tools)
                spent += (resp.get("usage") or {}).get("cost") or 0.0
                truncated = (s.video is not None and a.finish_edit and s._review_enabled()
                             and resp["choices"][0].get("finish_reason") == "length")
                if truncated:
                    write({"role": "aside", "turn": turn, "finish_reason": "length",
                           "usage": resp.get("usage"), "model": step_args.model})
                    if a.autonomous:
                        note = "Reply truncated; no calls ran. Continue with a shorter reply."
                        append_user(messages, {"role": "user", "content": note})
                        write({"role": "user", "content": note})
                    else:
                        checks.reason = "length"
                    break
                entry = reply(resp["choices"][0]["message"])
                calls = entry.get("tool_calls") or []
                said = {**entry, "turn": turn, **(effort.said() if a.escalate else {}),
                        "model": step_args.model,
                        "model_s": round(time.perf_counter() - started, 4), "usage": resp.get("usage"),
                        "timing": resp.get("_timing"),
                        "provider": resp.get("provider"), "finish_reason": resp["choices"][0].get("finish_reason")}
                can_escalate = not s.selecting and not late and (a.max_cost is None or spent <= a.max_cost)
                found = effort.doubt(s, messages, calls) if can_escalate else None
                if not found:
                    break
                write({**said, "role": "aside", "escalated": list(found)})
                renders = f", and {a.max_renders - len(s.jobs)} renders are left" if a.max_renders else ""
                note = effort.up(s, found, renders)
                feedback.reset()
                append_user(messages, {"role": "user", "content": note})
                write({"role": "user", "content": note, "escalated": list(found), "level": effort.level})
        except Refused as e:
            ended, reason = "model call refused", _redact(str(e), secrets)
            break
        if truncated:
            if a.autonomous:
                nudges += 1
                if a.max_nudges is not None and nudges > a.max_nudges:
                    ended = "no tool calls"
                    break
            if s.selecting:
                break
            continue
        if s.selecting:
            selection_call = calls[0]["function"] if len(calls) == 1 else {}
            try:
                choice = json.loads(selection_call.get("arguments", "null"))
            except (ValueError, TypeError):
                choice = None
            if not checks.accepts(selection_call.get("name"), choice):
                write({"role": "aside", "turn": turn, "invalid_selection": True, "usage": resp.get("usage")})
                break
        messages.append({**entry, "_model": step_args.model})
        write(said)
        if not calls:
            nudges += 1
            feedback.reset()
            if a.max_nudges is not None and nudges > a.max_nudges:
                ended = "no tool calls"
                break
            append_user(messages, {"role": "user", "content": NUDGE})
            write({"role": "user", "content": NUDGE})
            continue
        nudges, results, exec_meta = 0, [], []
        last_turn = bool(
            (s.selecting and len(checks.finalists) >= 2)
            or (a.max_turns is not None and (a.max_turns - turn) <= 1)
            or (a.max_cost is not None and spent > a.max_cost)
        )
        with s.tool_turn(last_turn=last_turn):
            for c in calls:
                began, made, had = time.perf_counter(), len(s.jobs), set(s.made)
                # Internal exports are still available to finish during the time reserve.
                text = s.tool_result(c["function"]["name"], c["function"].get("arguments"),
                                     finish_only=late and a.autonomous)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
                results.append(text)
                exec_meta.append({"invoked": s.invoked_tool, "preview": bool(s.tool_preview)})
                if delivery_mode and not s.require_delivery and s.done is None and not late:
                    data = json.loads(text)
                    if isinstance(data, dict) and checks._candidate(s, c["function"]["name"], data):
                        s.require_delivery = True
                new, wrote = s.jobs[made:], sorted(s.made - had)
                requests = (s._review or {}).get("audio_requests", {})
                audio = {job: requests[job] for job in new if job in requests}
                digests = (s._review or {}).get("render_digests", {})
                bound = {job: digests[job] for job in new if a.autonomous and job in digests}
                write({"role": "tool", "name": c["function"]["name"], "tool_call_id": c["id"], "content": text,
                       **({"invoked": s.invoked_tool} if s.invoked_tool else {}),
                       **({"audio_requests": audio} if audio else {}),
                       **({"render_digests": bound} if bound else {}),
                       **({"recipe_tool": s.recipe_tool} if s.recipe_tool else {}),
                       **({"dry_run": True} if s.tool_preview else {}),
                       "tool_s": round(time.perf_counter() - began, 4), **({"render": new[-1]} if new else {}),
                       **({"renders": new} if len(new) > 1 else {}), **({"made": wrote} if wrote else {})})
        effort.settle(calls, results, s=s, meta=exec_meta)
        batch = [(c["function"]["name"], meta["invoked"], json.loads(text))
                 for c, meta, text in zip(calls, exec_meta, results)]
        note = None
        if s.video is not None and s.done is None:
            note = checks.after(s, batch)
            if checks.candidates:
                s.require_delivery = True
            if s.selecting:
                result = batch[0][2]
                note = checks.review_choice(choice["final_run"], result)
                if not note:
                    break
                preferred = choice["final_run"]
        no_more_turns = (
            (a.max_turns is not None and turn + 1 >= a.max_turns)
            or (a.max_cost is not None and spent > a.max_cost)
            or (bool(checks.candidates) and s.deadline is not None and time.time() > s.deadline + s.reserve)
        )
        drop_images = bool(s.done is None and no_more_turns)
        delivered = feedback.deliver(s, messages, batch, note=note, drop_images=drop_images)
        if delivered["note"]:
            write({"role": "user", "content": delivered["note"]})
        if delivered["images"] is not None:
            write({"role": "user", "images": delivered["images"], "image_s": delivered["image_s"]})
        elif delivered["suppressed"] is not None:
            write({"role": "user", "content": delivered["suppressed_text"],
                   "suppressed_images": delivered["suppressed"]})
        if s.done is not None:
            ended = "time limit" if tools is last and not s.selecting else "finish"
            break
    if not a.autonomous and s.done is None and checks.candidates:
        if not checks.reason and ended in ("turn limit", "budget limit"):
            checks.reason = "turn_limit" if ended == "turn limit" else "budget_limit"
        if checks.reason:
            s.selecting = True
            if checks.fallback(s, auto_finish, checks.reason, preferred):
                ended, reason = "finish", None
    s.close()
    s.queued_renders()
    why = {"reason": reason} if reason else {}

    def outcome(checked):
        """report.md and outcome.json, with the final run's check; the session's hours so far."""
        with open(os.path.join(s.dir, "report.md"), "w") as fh:
            fh.write((s.done or f"(no report: the session ended: {ended}" + (f", {reason}" if reason else "") + ")\n")
                     + checked_line(checked))
        hours = round((time.time() - t0) / 3600, 3)
        with open(os.path.join(s.dir, "outcome.json"), "w") as fh:
            json.dump({"ended": ended, **why, **mode, "final_run": s.final_run, **({"final_check": checked} if checked else {}),
                       "renders": s.jobs, "hours": hours, "cost_usd": round(spent, 4)}, fh, indent=1)
        return hours
    if s.final_run:                                      # written before the check too: a stop during it keeps them
        outcome({"unchecked": "the session stopped before its final check ended"})
    checking = time.perf_counter()
    checked = s.final_check()
    check_s = time.perf_counter() - checking
    hours = outcome(checked)
    write({"role": "end", "ended": ended, **why, "final_run": s.final_run, "hours": hours,
           "final_check_s": round(check_s, 4), "cost_usd": round(spent, 4)})
    print(f"{now()} session ended: {ended}, final run {s.final_run or 'none'} (${spent:.3f})", flush=True)
    if reason:
        raise SystemExit(f"{ended}: {reason}")
    return getattr(s, "delivery", None) if ended == "finish" else None


if __name__ == "__main__":
    main()
