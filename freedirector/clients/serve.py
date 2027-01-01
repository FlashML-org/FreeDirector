# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""`freedirector serve`: the harness as an HTTP API in one resident process, so the detector and the segmenter
load once, before it serves (or on first use with --lazy), and stay loaded between calls (the workers
and the encoder are separate processes, `freedirector up`). FastAPI and uvicorn; with an API key every route but /health needs
`Authorization: Bearer <key>`.

    GET  /health                       {"ok": true, "freedirector": version}
    GET  /tools?format=plain|openai|anthropic|mcp
    GET  /status                       what `freedirector status` prints
    POST /call    {"tool", "arguments", "dry_run", "trace"}
    POST /replay  {"program", "dry_run", "worker", "timeout"}

A call returns the tool's JSON; a refused one returns HTTP 400 with {"error": ...}. Paths in arguments
are read on the server's machine: `freedirector call --server` sends them absolute. Tools that use the GPU run one
at a time (freedirector.harness.held); status does not wait for them, nor does wait until its job is done and its checks
run, nor a layer chain while a worker renders its steps."""
import argparse
import contextlib
import json
import os
import secrets
import time
import urllib.error
import urllib.request

from freedirector import __version__
from freedirector.runtime.env import ENV

def strays(request):
    """The strings of a call's arguments and trace that, read as paths from the server's working directory (the home,
    when confined) with their links followed, leave the home: what a confined server refuses. Words, queries and job
    ids stay inside, as freedirector agent's path rule reads them; a link in the home that leads out of it does not."""
    from freedirector.runtime import paths
    from freedirector.agent import inside, strings
    home = os.path.realpath(paths.HOME)
    parts = [request.get("arguments"), request.get("trace")]
    return [s for s in strings([p for p in parts if p is not None])
            if not inside(os.path.realpath(os.path.expanduser(s)), [home])]


def run(kind, request, confine=False):
    """A /call or /replay request's result (freedirector.harness errors propagate); confined, a call naming a path outside
    the home is refused, and so is every replay (its program's calls are not checked one by one)."""
    from freedirector.runtime import paths
    from freedirector.harness import ToolError, call, held, replay, trace
    from freedirector.harness.tools import GPU
    if confine and kind == "replay":
        raise ToolError(f"this server is confined to {paths.HOME} (freedirector serve --confine): it replays no program; call "
                        "its tools one by one")
    out = strays(request) if confine else []
    if out:
        raise ToolError(f"this server is confined to {paths.HOME} (freedirector serve --confine): {out[:3]} lie outside it")
    if kind == "replay":
        with GPU:
            return replay(request["program"], dry_run=request.get("dry_run", False), worker=request.get("worker"),
                          timeout=request.get("timeout", 3600))
    with held(request.get("tool")), trace(request["trace"]) if request.get("trace") else contextlib.nullcontext():
        return call(request["tool"], request.get("arguments") or {}, dry_run=request.get("dry_run", False))


def app(api_key=None, confine=False):
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse

    from freedirector.runtime import up
    from freedirector.harness import ToolError, registry, specs

    def auth(request: Request):
        if api_key and not secrets.compare_digest(request.headers.get("authorization", ""), f"Bearer {api_key}"):
            raise HTTPException(status_code=401, detail="missing or wrong API key")

    api = FastAPI(title="FreeDirector", version=__version__)
    errors = (ToolError, ValueError, RuntimeError, TimeoutError, OSError)

    @api.get("/health")
    def health():
        return {"ok": True, "freedirector": __version__, "confined": confine, "auth": bool(api_key)}

    @api.get("/tools", dependencies=[Depends(auth)])
    def tools(format: str = "plain"):
        return specs(format)

    @api.get("/status", dependencies=[Depends(auth)])
    def status():
        return up.status()

    def handler(kind):
        def route(body: dict):
            try:
                return run(kind, body, confine)
            except KeyError as e:
                return JSONResponse({"error": f"missing field {e}"}, status_code=400)
            except errors as e:
                return JSONResponse(registry.error_payload(e), status_code=400)
        return route

    for kind in ("call", "replay"):
        api.post(f"/{kind}", dependencies=[Depends(auth)])(handler(kind))
    return api


def remote(server, route, request=None, timeout=None):
    """POST `request` (or GET without one) to a freedirector serve server; its JSON, or ToolError with its error."""
    from freedirector.harness import ToolError
    data = None if request is None else json.dumps(request).encode()
    headers = {"Content-Type": "application/json"}
    if ENV.API_KEY.value:
        headers["Authorization"] = f"Bearer {ENV.API_KEY.value}"
    req = urllib.request.Request(server.rstrip("/") + route, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            reply = json.loads(body)
        except json.JSONDecodeError:
            reply = None
        if not isinstance(reply, dict):
            reply = {}
        message = reply.get("error") or reply.get("detail") or body
        raise ToolError(f"{server}{route}: HTTP {e.code}: {message}",
                        conflicts=reply.get("conflicts"), partial=reply.get("partial")) from None
    except urllib.error.URLError as e:
        raise ToolError(f"{server}: no freedirector serve server answers ({e.reason}); start one with freedirector serve") from None


def main(argv=None):
    p = argparse.ArgumentParser(prog="freedirector serve", description="Serve the harness over HTTP; its models stay loaded "
                                "between calls (the workers and the encoder are freedirector up's).")
    p.add_argument("--host", default="127.0.0.1", help="the address to listen on (default 127.0.0.1: this machine "
                   "only; 0.0.0.0 for every interface, then use an API key)")
    p.add_argument("--port", type=int, default=1920)
    p.add_argument("--api-key", default=ENV.API_KEY.value, help="require this key (default $FREEDIRECTOR_API_KEY)")
    p.add_argument("--lazy", action="store_true", help="load the detector and the segmenter on the first call that "
                   "needs them, not before serving")
    p.add_argument("--confine", action="store_true", help="refuse a call that names a path outside FREEDIRECTOR_HOME (its "
                   "links followed) and every replay, and work from the home: the server sandboxed code calls (freedirector "
                   "agent --code), which then reaches nothing outside the home through it")
    a = p.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        print("freedirector serve needs fastapi and uvicorn: pip install fastapi uvicorn", flush=True)
        return 1
    if a.confine:
        from freedirector.runtime import paths
        os.chdir(paths.HOME)            # a relative path opens where strays reads it
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.api_key:
        print(f"warning: listening on {a.host} without an API key", flush=True)
    if not a.lazy:
        load()
    uvicorn.run(app(a.api_key, a.confine), host=a.host, port=a.port, log_level="warning")
    return 0


def load():
    """The detector and the segmenter loaded onto the harness's GPU before serving, so no call waits for them (on
    first use instead when this process sees no GPU)."""
    from freedirector.harness import ToolError, tools
    start = time.time()
    try:
        tools.load_models()
    except ToolError as e:
        print(f"the models load on first use: {e}", flush=True)
        return
    print(f"detector and segmenter loaded in {time.time() - start:.0f} s", flush=True)
