# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""`freedirector mcp`: FreeDirector's tools as an MCP server on stdin/stdout (JSON-RPC 2.0, one message per line),
for agents that speak MCP (`freedirector launch` wires one up), with the agent's instructions (freedirector/harness/agent.md).
Every tool takes an extra `dry_run`. The tools run in this process (its detector stays loaded), or with --server on a
`freedirector serve` server that several agents share. Anything a tool prints goes to stderr: stdout carries the
protocol only. A long call sends progress notifications when the client asks for them."""
import argparse
import json
import os
import sys
import threading
import time

from freedirector import __version__

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DRY_RUN = {"type": "boolean", "description": "report what it would queue, compute or render, masks' sizes included; "
           "render and record nothing (an edit list's kinds get their object masks built and checked on the "
           "harness's GPU)"}


def tool_list():
    from freedirector.harness import specs
    out = []
    for s in specs("mcp", named=True):
        schema = dict(s["inputSchema"], properties={**s["inputSchema"]["properties"], "dry_run": DRY_RUN})
        out.append(dict(s, inputSchema=schema))
    return out


class Server:
    def __init__(self, out, server=None, instructions=True, *, autonomous=False):
        self.out, self.server, self.instructions = out, server, instructions
        self.autonomous = autonomous
        self.write_lock = threading.Lock()

    def send(self, message):
        with self.write_lock:
            self.out.write(json.dumps(message) + "\n")
            self.out.flush()

    def reply(self, mid, result=None, error=None):
        self.send({"jsonrpc": "2.0", "id": mid, **({"error": error} if error else {"result": result})})

    def handle(self, msg):
        method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if mid is None:                                   # a notification: initialized, cancelled, ...
            return
        if method == "initialize":
            from freedirector.harness import instructions
            asked = params.get("protocolVersion")
            self.reply(mid, {"protocolVersion": asked if asked in VERSIONS else VERSIONS[0],
                             "capabilities": {"tools": {"listChanged": False}},
                             "serverInfo": {"name": "freedirector", "version": __version__},
                             **({"instructions": instructions(types=True, autonomous=self.autonomous)}
                                if self.instructions else {})})
        elif method == "ping":
            self.reply(mid, {})
        elif method == "tools/list":
            self.reply(mid, {"tools": tool_list()})
        elif method == "tools/call":
            threading.Thread(target=self.call, args=(mid, params), daemon=True).start()
        else:
            self.reply(mid, error={"code": -32601, "message": f"method not found: {method}"})

    def call(self, mid, params):
        from freedirector.cli import call_request
        name, args = params.get("name"), dict(params.get("arguments") or {})
        dry_run = bool(args.pop("dry_run", False))
        token = (params.get("_meta") or {}).get("progressToken")
        done = threading.Event()
        if token is not None:
            threading.Thread(target=self.progress, args=(token, name, done), daemon=True).start()
        try:
            normalized = call_request(name, args, dry_run=dry_run)["arguments"]
            result, failed = self.run(name, normalized, dry_run), False
        except Exception as e:  # noqa: BLE001  (every failure goes back to the agent as a tool error)
            result, failed = {"error": f"{type(e).__name__}: {e}"}, True
        finally:
            done.set()
        self.reply(mid, {"content": [{"type": "text", "text": json.dumps(result, indent=1)}], "isError": failed})

    def run(self, name, args, dry_run):
        from freedirector.harness import call, held
        from freedirector.harness.jobs import editor_args
        if self.autonomous and not dry_run:
            args = editor_args(name, args)
        if self.server:
            from freedirector.clients.serve import remote
            return remote(self.server, "/call", {"tool": name, "arguments": args, "dry_run": dry_run})
        with held(name):
            return call(name, args, dry_run=dry_run)

    def progress(self, token, name, done, every=10):
        started = time.time()
        while not done.wait(every):
            elapsed = round(time.time() - started)
            self.send({"jsonrpc": "2.0", "method": "notifications/progress",
                       "params": {"progressToken": token, "progress": elapsed, "message": f"{name}: {elapsed} s"}})

    def serve(self, lines):
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as e:
                self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {e}"}})
                continue
            for m in msg if isinstance(msg, list) else [msg]:
                self.handle(m)


def main(argv=None):
    from freedirector.runtime.env import ENV
    p = argparse.ArgumentParser(prog="freedirector mcp", description="Serve the tools over MCP on stdin/stdout.")
    p.add_argument("--autonomous", action="store_true", help="let the editor choose its workflow and checks")
    p.add_argument("--server", nargs="?", const=ENV.SERVER.value, metavar="URL",
                   help=f"run the tools on a freedirector serve server (default URL {ENV.SERVER.value}) instead of here")
    p.add_argument("--no-instructions", action="store_true", help="leave the instructions out of the initialize "
                   "reply, for an agent whose system prompt has them (freedirector launch claude)")
    a = p.parse_args(argv)
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)                                     # what tools and libraries print goes to stderr
    Server(out, a.server, not a.no_instructions, autonomous=a.autonomous).serve(sys.stdin)
    return 0
