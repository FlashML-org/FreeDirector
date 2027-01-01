# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The freedirector command line loads each command on demand.

Harness commands (edit, call, tools, replay, status) print JSON and only JSON on stdout
(anything a tool or a library prints goes to stderr); an error is {"error": ...} with exit status 1."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import textwrap

HELP = """usage: freedirector <command> [args]

Set up and check:
  setup       Download and configure VDN-H3, patched Diffusers, FlashLib, weights and segmenter
  doctor      Check Python, torch, the GPUs, every model piece and the settings
  up          Start the encoder and the workers on this machine's GPUs (background processes)
  status      What runs: the servers, their GPUs and jobs, the queues
  down        Stop what `freedirector up` started
  selftest    A short end-to-end check (requires running servers); exit status 0 if it passes

Use the harness:
  edit        Edit a video with --instruction and --output, or pass JSON (freedirector edit --list)
  call        Run one tool:   freedirector call <tool> ['<json>' | @args.json | - | key=value ...]
  recipes     Browse available methods by origin, topic, key or request\n  tools       One named tool or all tool specs (--format plain|openai|anthropic|mcp|markdown)
  replay      Re-issue a program's tool calls (a file written with --trace)

Serve agents:
  serve       The harness as an HTTP API that keeps its models loaded (FastAPI)
  mcp         The tools as an MCP server on stdin/stdout
  launch      Start a coding agent (claude, codex) with the tools over MCP
  agent       An editing agent of any OpenAI-compatible model (OpenRouter, your own server) from a brief
  timing      Summarize an agent transcript locally, including model, tool and image costs

Use "freedirector <command> --help" for a command's options, "freedirector --version" for the version."""

PATH_SUFFIXES = (".mp4", ".pt", ".npy", ".npz", ".json", ".png")


def _run_setup(argv):
    from freedirector.runtime.setup import main
    return main(argv)


def _run_doctor(argv):
    from freedirector.runtime.doctor import main
    return main(argv)


def _run_selftest(argv):
    from freedirector.runtime.selftest import main
    return main(argv)


def _run_serve(argv):
    from freedirector.clients.serve import main
    return main(argv)


def _run_mcp(argv):
    from freedirector.clients.mcp import main
    return main(argv)


def _run_launch(argv):
    from freedirector.clients.launch import main
    return main(argv)


def _run_agent(argv):
    from freedirector.agent import main
    return main(argv)


def _run_edit(argv):
    from freedirector.video_agent.direct import main
    return main(argv)


def _run_recipes(argv):
    from .video_agent.recipes import browse
    p = argparse.ArgumentParser(prog="freedirector recipes", description="Look up methods without executing them.")
    p.add_argument("query", nargs="?", default="", help="topic, key, tool name or intent")
    p.add_argument("--origin", choices=["generated", "imported", "file"], default="file")
    p.add_argument("--raw", action="store_true", help="search low-level operations")
    p.add_argument("--finish-edit", action="store_true", help="include pixel finishing tools")
    a = p.parse_args(argv)
    return _json_out(lambda: browse(a.query, origin=a.origin, raw=a.raw, finish_edit=a.finish_edit))


def _run_timing(argv):
    from freedirector.orchestration.session_timing import report
    p = argparse.ArgumentParser(prog="freedirector timing", description="Summarize recorded agent timings without a model.")
    p.add_argument("session", help="session directory or transcript.jsonl")
    p.add_argument("--jobs-dir", help="read worker timings from the session's runs/jobs directory")
    a = p.parse_args(argv)
    return _json_out(lambda: report(a.session, jobs_dir=a.jobs_dir))


# ---- up, status, down ---------------------------------------------------------------------------

def _run_up(argv):
    from freedirector.runtime import up
    from freedirector.runtime.env import ENV
    p = argparse.ArgumentParser(prog="freedirector up", description="Start the encoder and the workers as background "
                                "processes on this machine's GPUs. One selected 96 GiB class CUDA GPU uses "
                                "streaming for small VDN shots. Check free memory with --dry-run first. "
                                "Logs go to $FREEDIRECTOR_HOME/logs/.")
    p.add_argument("--gpu", default=ENV.GPUS.value, help="the GPUs to use, indices or IDs as freedirector doctor lists them "
                   "(default $FREEDIRECTOR_GPUS, else every visible GPU)")
    p.add_argument("--workers", type=int, default=ENV.WORKERS.value, help="workers to start (default as many as fit)")
    p.add_argument("--worker-gpus", type=int, choices=(1, 2), default=ENV.WORKER_GPUS.value,
                   help="GPUs per worker (default 1 if one GPU holds the generator, else 2)")
    p.add_argument("--encoder-gpus", type=int, choices=(0, 1, 2), default=ENV.ENCODER_GPUS.value,
                   help="GPUs of the encoder; 0 starts none (cached prompts only, and no ask)")
    p.add_argument("--split", type=int, default=ENV.SPLIT.value,
                   help="on two GPUs per worker, the transformer blocks (of 50) on the first (default 25)")
    p.add_argument("--timeout", type=float, default=1200, help="seconds to wait for the servers to load")
    p.add_argument("--foreground", action="store_true", help="stay in the foreground until the servers stop "
                   "(stop them with Ctrl-C or SIGTERM); the form for a Slurm job step")
    p.add_argument("--dry-run", action="store_true", help="print the layout, start nothing")
    a = p.parse_args(argv)
    run = lambda: up.up(a.gpu, a.workers, a.worker_gpus, a.encoder_gpus, a.split, a.foreground and not a.dry_run,
                        a.timeout, a.dry_run)
    errors = (up.UpError, RuntimeError, ValueError, OSError)
    if a.foreground and not a.dry_run:          # it prints the servers once ready, then supervises them
        try:
            run()
        except errors as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"}, indent=1), flush=True)
            return 1
        return 0
    return _json_out(run, errors=errors)


def _run_status(argv):
    from freedirector.runtime import up
    p = argparse.ArgumentParser(prog="freedirector status", description="What runs: freedirector up's servers, every worker and "
                                "encoder of this FREEDIRECTOR_HOME, and the jobs waiting in each queue.")
    p.parse_args(argv)
    return _json_out(up.status)


def _run_down(argv):
    from freedirector.runtime import up
    p = argparse.ArgumentParser(prog="freedirector down", description="Stop the servers freedirector up started (SIGTERM; a stop "
                                "file for a server on another host), SIGKILL after --timeout.")
    p.add_argument("--all", action="store_true", help="also every other live server of this FREEDIRECTOR_HOME")
    p.add_argument("--timeout", type=float, default=60)
    a = p.parse_args(argv)
    return _json_out(lambda: up.down(a.all, a.timeout))


# ---- the harness --------------------------------------------------------------------------------

def read_args(items, stdin=None):
    """A command's arguments: one JSON object, @file (a JSON file), - (JSON on stdin) or key=value
    pairs whose values are read as JSON where they parse."""
    from freedirector.harness import ToolError
    items = list(items or [])
    if len(items) == 1 and items[0] == "-":
        text = (stdin or sys.stdin).read()
    elif len(items) == 1 and items[0].startswith("@"):
        with open(items[0][1:]) as f:
            text = f.read()
    elif len(items) == 1 and items[0].lstrip().startswith("{"):
        text = items[0]
    else:
        out = {}
        for item in items:
            key, sep, value = item.partition("=")
            if not sep:
                raise ToolError(f"expected key=value, a JSON object, @file or -; got {item!r}")
            try:
                out[key] = json.loads(value)
            except json.JSONDecodeError:
                out[key] = value
        return out
    try:
        args = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError as e:
        raise ToolError(f"the arguments are not JSON: {e}") from None
    if not isinstance(args, dict):
        raise ToolError("the arguments must be a JSON object")
    return args


def absolute_paths(value, cwd=None):
    """Resolve explicit prompt filenames and existing media paths against the caller's directory.
    A missing prompt must never resolve to a different file at the server."""
    cwd = cwd or os.getcwd()
    if isinstance(value, dict):
        return {k: os.path.join(cwd, v) if k in ("prompt_file", "source_prompt_file") and isinstance(v, str) and v
                else absolute_paths(v, cwd) for k, v in value.items()}
    if isinstance(value, list):
        return [absolute_paths(v, cwd) for v in value]
    if (isinstance(value, str) and value.endswith(PATH_SUFFIXES) and not os.path.isabs(value)
            and os.path.exists(os.path.join(cwd, value))):
        return os.path.normpath(os.path.join(cwd, value))
    return value


def call_request(name, args, *, dry_run=False, trace=None, no_wait=False, cwd=None):
    """Construct the same server request for the CLI and an agent working in a session folder."""
    cwd = os.path.abspath(cwd or os.getcwd())
    values = absolute_paths(args, cwd)
    # The file usually does not exist yet. A remote tool, its trace and the caller's
    # delivery checks must agree on the same directory even for a bare filename.
    if isinstance(values.get("out"), str) and values["out"]:
        values["out"] = os.path.join(cwd, values["out"])
    if no_wait:
        values["wait"] = False
    return dict(tool=name, arguments=values, dry_run=dry_run,
                trace=os.path.abspath(os.path.join(cwd, trace)) if trace else None)


@contextlib.contextmanager
def json_stdout():
    """Inside the block, everything written to stdout (fd 1, by Python or by child processes) goes to
    stderr; yields the real stdout for the JSON."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    out = os.fdopen(saved, "w")
    try:
        yield out
    finally:
        sys.stdout.flush()
        out.flush()
        os.dup2(saved, 1)
        out.close()


def _json_out(fn, errors=None):
    from freedirector.harness.registry import ToolError, error_payload
    errors = errors or (ToolError, ValueError, RuntimeError, TimeoutError, OSError)
    with json_stdout() as out:
        try:
            result = fn()
            status = 0
        except errors as e:
            result, status = error_payload(e), 1
        if result is not None:
            out.write(json.dumps(result, indent=1) + "\n")
    return status


def _server_arg(p):
    from freedirector.runtime.env import ENV
    p.add_argument("--server", nargs="?", const=ENV.SERVER.value, metavar="URL",
                   help=f"run it on a freedirector serve server instead of in this process (default URL {ENV.SERVER.value})")


def _harness(argv):
    """call, tools, replay."""
    from freedirector.harness.registry import FORMATS
    p = argparse.ArgumentParser(prog="freedirector", description="The harness's commands.")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("call", help="run one tool")
    c.add_argument("tool")
    c.add_argument("args", nargs="*", help="a JSON object, @file, - (stdin) or key=value pairs (values as JSON)")
    c.add_argument("--no-wait", action="store_true", help="queue the job and return (follow it with the status "
                   "and wait tools)")
    c.add_argument("--worker", help="the worker queue for new jobs (default $FREEDIRECTOR_WORKER)")
    mode = c.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report the jobs it would queue, what it would compute "
                      "or render, and the masks' sizes; render and record nothing (a branch's kinds get their "
                      "object masks built and checked on the harness's GPU)")
    mode.add_argument("--trace", metavar="PROGRAM", help="append the calls and their results to this program file "
                      "(relative to this directory)")
    _server_arg(c)
    t = sub.add_parser("tools", help="the tool specs")
    t.add_argument("name", nargs="?", help="show only this tool")
    t.add_argument("--format", default="plain", choices=[*FORMATS, "markdown"])
    y = sub.add_parser("replay", help="re-issue a program's tool calls in order")
    y.add_argument("program")
    y.add_argument("--dry-run", action="store_true", help="report what would be cached or submitted, run nothing")
    y.add_argument("--worker", help="queue new jobs on this worker instead of the recorded one")
    y.add_argument("--timeout", type=float, default=3600, help="seconds to wait for each job it submits")
    _server_arg(y)
    a = p.parse_args(argv)
    if a.cmd == "tools" and a.format == "markdown":
        if a.name:
            p.error("Choose JSON format for single-tool schemas")
        print(tools_markdown())
        return 0
    return _json_out(lambda: run_command(a))


def run_command(a):
    """A parsed harness command's result, in this process or on --server."""
    from freedirector.harness import call, replay, specs, trace
    if a.cmd == "tools":
        if getattr(a, "name", None):
            from .harness import TOOLS, ToolError
            if a.name not in TOOLS:
                raise ToolError(f"Unknown tool {a.name!r}. Run freedirector tools to list available names.")
            return TOOLS[a.name].spec(a.format)
        return specs(a.format)
    request = {}
    if a.cmd == "call":
        request = call_request(a.tool, read_args(a.args), dry_run=a.dry_run, trace=a.trace, no_wait=a.no_wait)
        args = request["arguments"]
        if a.worker:
            args["worker"] = a.worker
    elif a.cmd == "replay":
        request = {"program": os.path.abspath(a.program), "dry_run": a.dry_run, "worker": a.worker,
                   "timeout": a.timeout}
    if getattr(a, "server", None):
        from freedirector.clients.serve import remote
        return remote(a.server, "/" + a.cmd, request)
    with trace(request["trace"]) if request.get("trace") else contextlib.nullcontext():
        if a.cmd == "call":
            return call(request["tool"], request["arguments"], dry_run=request["dry_run"])
        return replay(request["program"], dry_run=request["dry_run"], worker=request["worker"],
                      timeout=request["timeout"])


def tools_markdown():
    """freedirector tools --format markdown: the tools by group, the shared types, the kinds of edit and the program format."""
    from freedirector.harness.rendering import kinds
    from freedirector.harness import program
    from freedirector.harness.registry import markdown
    doc = kinds.__doc__.split("\n\n")
    out = [markdown(), "## Kinds of edit", "", " ".join(doc[0].split()), "", " ".join(doc[2].split()), "",
           kinds.table(), "", "## Looks (flowedit)", "", kinds.looks_table(), "", "## Programs", ""]
    for para in program.__doc__.split("\n\n"):
        out += (["```", textwrap.dedent(para).strip("\n"), "```", ""] if para.startswith("    ")
                else [" ".join(para.split()), ""])
    return "\n".join(out)


COMMANDS = {
    "setup": _run_setup,
    "doctor": _run_doctor,
    "up": _run_up,
    "status": _run_status,
    "down": _run_down,
    "selftest": _run_selftest,
    "edit": _run_edit,
    "call": _harness,
    "tools": _harness,
    "recipes": _run_recipes,
    "replay": _harness,
    "serve": _run_serve,
    "mcp": _run_mcp,
    "launch": _run_launch,
    "agent": _run_agent,
    "timing": _run_timing,
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(HELP, file=sys.stderr)
        return 2
    if args[0] in ("-h", "--help"):
        print(HELP)
        return 0
    if args[0] in ("-V", "--version"):
        from freedirector import __version__
        print(f"freedirector {__version__}")
        return 0
    runner = COMMANDS.get(args[0])
    if runner is None:
        print(f"unknown freedirector command: {args[0]}\n\n{HELP}", file=sys.stderr)
        return 2
    return runner(args if runner is _harness else args[1:])


if __name__ == "__main__":
    sys.exit(main())
