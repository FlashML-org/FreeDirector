# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The editing API's calls into the harness. With FREEDIRECTOR_HARNESS_SERVER set they go to that freedirector serve server, whose
detector, segmenter and preview decoder stay loaded on its GPU from call to call and from session to session, each
call traced there into the session's program; a render, a clip or an import is queued there and then waited for, so
other sessions' calls use the GPU while a worker does it. Else they run in this process (the models loaded once, on
first use, and kept), what they print (their libraries' logs and progress bars) sent to stderr, out of what the
caller's code prints. Either way each is checked against its tool's schema."""
import contextlib
import json
import os
import sys

from freedirector.edit.execution import session
from freedirector.runtime.env import ENV
from freedirector.harness import call as local
from freedirector.harness.jobs import made_files, queues_job, wait_args, waited

GROUNDED = {}        # Qwen3-VL's groundings and a clip's scene words asked in this process, by their call (JSON text)


def call(name, args=None, dry_run=False):
    """Run harness tool `name` on `args` (None values left out) on the resident server, or here; the call is kept in
    the session's calls, a refused or failed one with its error, one that made videos with them. A grounding by
    Qwen3-VL (ground with no judge or pick) and a clip's scene words, once made in this process, are given again, nothing
    asked again: a call in words waits with its grounding for the agent's decision (judge "agent"), and taking it grounds
    the same; an edit made another way starts from both."""
    args = {k: v for k, v in (args or {}).items() if v is not None}
    kept = {"tool": name, "arguments": args, "dry_run": dry_run}
    session.current().calls.append(kept)
    memo = json.dumps([name, args], sort_keys=True) if name in ("ground", "scene") and not dry_run and \
        not {"judge", "pick"} & set(args) else None
    if memo in GROUNDED:
        kept["again"] = True
        return json.loads(GROUNDED[memo])
    try:
        res = _run(name, args, dry_run)
    except Exception as e:
        kept["error"] = f"{type(e).__name__}: {e}"
        raise
    if memo:
        GROUNDED[memo] = json.dumps(res)
    made = [] if dry_run else made_files(name, res)
    if made:
        kept["made"] = made
    return res


def _run(name, args, dry_run):
    runner = session.current().runner
    if runner is not None:
        return runner(name, args, dry_run)
    server = ENV.HARNESS_SERVER.value
    if not server:
        with contextlib.redirect_stdout(sys.__stderr__), contextlib.redirect_stderr(sys.__stderr__):
            return local(name, args, dry_run=dry_run)
    if dry_run or not queues_job(name, args) or args.get("wait") is False:
        return _remote(server, name, args, dry_run, traced=True)
    queued = _remote(server, name, {**args, "wait": False}, dry_run, traced=True)
    done = _remote(server, "wait", wait_args(queued["job"], args, 1800), dry_run, traced=False)
    return waited(queued, done)


def _remote(server, name, args, dry_run, traced):
    from freedirector.cli import call_request
    from freedirector.clients.serve import remote
    program = session.current().program if traced and not dry_run else None
    return remote(server, "/call", call_request(name, args, dry_run=dry_run, trace=program, cwd=os.getcwd()))
