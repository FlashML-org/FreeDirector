# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""`freedirector launch`: start a coding agent with FreeDirector's tools over MCP (`freedirector mcp`), in this terminal.

    freedirector launch [--autonomous] [--server URL] claude [-- <claude's own arguments>]
    freedirector launch [--autonomous] [--server URL] codex  [-- <codex's own arguments>]
    freedirector launch --print                  the MCP server entry, for any other agent's configuration

The agent starts `freedirector mcp` itself, with this environment's FREEDIRECTOR_* settings and the variables the
model pieces need passed on explicitly (some agents give MCP servers a reduced environment), and with
tool timeouts raised to an hour, since jobs take minutes. FREEDIRECTOR_API_KEY is not written into the
agent's configuration: with `--server` and a key, use an agent that passes its environment on to MCP
servers (Claude Code does)."""
import argparse
import json
import os
import shutil
import sys

PASS_ON = ("HF_HOME", "HF_HUB_OFFLINE", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
           "PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
           "MIOPEN_USER_DB_PATH", "FLYDSL_RUNTIME_CACHE_DIR")
TOOL_TIMEOUT_S = 3600
AGENTS = ("claude", "codex")


def entry(server=None, instructions=True, *, autonomous=False):
    """The MCP server entry: the command that starts `freedirector mcp` and its environment. The API key stays out
    of it (it would show in the agent's command line); freedirector mcp reads it from the environment it inherits.
    Without `instructions`, freedirector mcp leaves them out of its initialize reply (the agent's system prompt has them)."""
    from freedirector.runtime.env import ENV, setting_name
    # Pass only named runtime settings; never expose credentials.
    names = {setting_name(k) for k, v in ENV.items() if not v.secret}
    names.add(setting_name("CODE"))
    env = {k: v for k, v in os.environ.items() if k in names or k in PASS_ON}
    args = (["-m", "freedirector.cli", "mcp"] + (["--server", server] if server else [])
            + (["--autonomous"] if autonomous else [])
            + ([] if instructions else ["--no-instructions"]))
    return {"command": sys.executable, "args": args, "env": env}


def _toml(value):
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(k)} = {_toml(v)}" for k, v in value.items()) + "}"
    return json.dumps(value)


def command(agent, server=None, extra=(), *, autonomous=False):
    """(argv, environment) that start `agent` with the tools."""
    from freedirector.harness import instructions
    e = entry(server, instructions=agent != "claude", autonomous=autonomous)
    env = dict(os.environ)
    if agent == "claude":
        config = json.dumps({"mcpServers": {"freedirector": {"type": "stdio", **e}}})
        env.setdefault("MCP_TOOL_TIMEOUT", str(TOOL_TIMEOUT_S * 1000))
        prompt = instructions(types=True, autonomous=autonomous)
        return ["claude", "--mcp-config", config, "--append-system-prompt", prompt, *extra], env
    if agent == "codex":
        sets = {"command": e["command"], "args": e["args"], "env": e["env"], "tool_timeout_sec": TOOL_TIMEOUT_S}
        argv = ["codex"]
        for key, value in sets.items():
            argv += ["-c", f"mcp_servers.freedirector.{key}={_toml(value)}"]
        return [*argv, *extra], env
    raise ValueError(f"unknown agent {agent!r}; agents: {', '.join(AGENTS)} (or freedirector launch --print)")


def main(argv=None):
    from freedirector.runtime.env import ENV
    p = argparse.ArgumentParser(prog="freedirector launch", description="Start a coding agent with FreeDirector's tools over MCP.")
    p.add_argument("agent", nargs="?", choices=AGENTS)
    p.add_argument("--autonomous", action="store_true", help="let the editor choose its workflow and checks")
    p.add_argument("--server", nargs="?", const=ENV.SERVER.value, metavar="URL",
                   help=f"the tools run on a freedirector serve server (default URL {ENV.SERVER.value}) instead of in freedirector mcp")
    p.add_argument("--print", action="store_true", help="print the MCP server entry (and the agent's command line, "
                   "if an agent is named) instead of starting anything")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="after --: the agent's own arguments")
    a = p.parse_args(argv)
    extra = a.extra[1:] if a.extra[:1] == ["--"] else a.extra
    if a.print or not a.agent:
        out = {"mcpServers": {"freedirector": entry(a.server, autonomous=a.autonomous)}}
        if a.agent:
            out["command"] = command(a.agent, a.server, extra, autonomous=a.autonomous)[0]
        print(json.dumps(out, indent=1))
        return 0
    if not shutil.which(a.agent):
        print(f"{a.agent} is not installed or not on PATH; install it, or add the entry from freedirector launch --print to "
              "your agent's MCP configuration", file=sys.stderr)
        return 1
    argv, env = command(a.agent, a.server, extra, autonomous=a.autonomous)
    os.execvpe(argv[0], argv, env)
