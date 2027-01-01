# FreeDirector for Agents

Give the agent a goal, a constraint, and a way to check the result. The
[built-in runner](../freedirector/agent.py) uses the same
[tool registry](../freedirector/harness/registry.py) for all three workflows
below. You can also connect [Claude Code, Codex, or any MCP client](#codex-and-mcp).

| Starting point | Agent input | Where to look |
| --- | --- | --- |
| [Generate, then edit](#generate-then-edit) | `create.md`, then `move.md` with the selected job ID | `first/outcome.json`, then `moved/outcome.json` |
| [Control a new shot](#controlled-generation) | `layout.md` with measurable constraints | `layout/report.md` and `layout/outcome.json` |
| [Edit a clip](#edit-a-clip) | Local `coat.mp4` and a text instruction | `coat-session/report.md` and `edited.mp4` |

## Before you start

1. Follow [Installation and Model Setup](installation.md) on Linux with Python 3.12.
2. [Start the servers](installation.md#3-check-and-start-the-servers) and confirm
   the worker and encoder are ready with `freedirector status`. Use the same
   environment and `FREEDIRECTOR_HOME` in your client shell.

## Configure the provider

The built-in agent needs a vision model with tool calling exposed over an
OpenAI-compatible endpoint. FreeDirector appends `/chat/completions` to the
base URL.

```bash
export FREEDIRECTOR_CHAT_BASE_URL="https://openrouter.ai/api/v1"   # or http://localhost:8000/v1
export FREEDIRECTOR_CHAT_MODEL="your-vision-model"
export FREEDIRECTOR_CHAT_API_KEY_ENV="OPENROUTER_API_KEY"
export OPENROUTER_API_KEY="your-api-key"
```

`FREEDIRECTOR_CHAT_API_KEY_ENV` holds the **name** of the environment variable
containing your API key (not the key itself). Leave it unset for an
unauthenticated local server. The HTTP tool server uses a separate
[API key](clients.md#http).

Both `freedirector agent` and `freedirector edit --instruction` read these
three `FREEDIRECTOR_CHAT_*` variables automatically. You can override them per
command with `--base-url`, `--model`, and `--api-key-env` (and `freedirector
agent` also supports `--api-key-file`). Note that sampled video frames and
prompts are sent to the configured chat endpoint; use a local endpoint (such as
vLLM) for private footage. On OpenRouter, `freedirector agent` defaults to
`--effort max` (sending the model's highest OpenRouter reasoning effort); on
other endpoints `--effort max` defers to the server's default, and another
explicit `--effort` value is forwarded as given.

## Working directory

Run sessions from a dedicated working directory outside the source checkout:

```bash
mkdir -p "$HOME/freedirector-demo"
cd "$HOME/freedirector-demo"
```

Each `freedirector agent SESSION BRIEF` reads a Markdown brief and writes its
artifacts to `SESSION/`. Use a fresh session name for each request; an
interrupted session can be resumed in its existing directory, while a session
with an end record is closed.

- **Session files** live under `SESSION/`: `report.md` summarizes the agent's
  findings, `outcome.json` records `ended`, `renders`, and `final_run`,
  `transcript.jsonl` stores the full conversation, and `program.json` stores
  traced tool calls.
- **Generated jobs** live under `$FREEDIRECTOR_HOME/runs/jobs/<job-id>/`
  (default home `~/freedirector`). When `outcome.json` has `ended == "finish"`
  and a job ID in `final_run`, play that job's `video.mp4`. Keep `record.json`
  and `traj.pt` alongside it for downstream trajectory edits.

## Generate then edit

First, write `create.md` and run a session without `--take` or `--video`. The
agent calls `generate`, inspects frames, and selects a take:

```bash
cat > create.md <<'EOF'
Generate a 56-frame shot at 768 x 448 of one red kite against a clear sky.
Use a fixed camera. Check the first, middle and last frames for extra kites.
If needed, try again. Report any defects and finish with the chosen job ID.
EOF

freedirector agent first create.md --max-turns 12 --max-renders 2
```

Then pass the selected job ID from `first/outcome.json` via `--take` so the
agent branches directly from the saved latent trajectory:

```bash
cat > move.md <<'EOF'
Move the kite left by about 15% of the frame width. Keep the camera and sound.
Check the kite's position at the start, middle and end. Look for a second
outline at the old position. Refine the edit if needed and report any drift.
EOF

TAKE=$(python - <<'PY'
import json
with open("first/outcome.json") as f:
    result = json.load(f)
if result["ended"] == "finish" and result["final_run"] in result["renders"]:
    print(result["final_run"])
PY
)
jobs="${FREEDIRECTOR_HOME:-$HOME/freedirector}/runs/jobs"
if test -n "$TAKE" && test -s "$jobs/$TAKE/traj.pt"; then
  freedirector agent moved move.md --take "$TAKE" \
    --max-turns 24 --max-renders 3
else
  echo "Check the selected job and its saved trajectory before continuing."
fi
```

Check `moved/report.md` for measured displacement and remaining artifacts, and
compare the video in `moved/outcome.json` against `first/outcome.json`.

## Controlled generation

Start a session without an input video and include measurable layout goals in
the brief. The agent generates a draft, inspects it with `frames` and `detect`,
and uses localized `branch` edits to fix count or placement errors in the same
session:

```bash
cat > layout.md <<'EOF'
Generate a fixed-camera shot of two red kites in a clear sky, 56 frames
at 768 x 448. Keep one kite in each half of the frame. At frames 0, 28
and 55, count the kites and report each center as a fraction of the width.
Correct a missing kite or a misplaced one if possible. Recheck the shot,
finish with the best job ID and list any frames that missed the target.
EOF

freedirector agent layout layout.md --max-turns 30 --max-renders 4
```

Read `layout/report.md` alongside the selected video in `layout/outcome.json`.
If layout still drifts, follow up with another session using `--take`.

## Edit a clip

Place a local video clip at `coat.mp4` in your working directory. The
`freedirector edit` command invokes [Editor.edit](../freedirector/editor.py)
with `--video` and `--finish-edit`, preserving the original clip's timing and
soundtrack:

```bash
freedirector edit coat.mp4 \
  --instruction "Turn the coat blue. Keep the buttons silver and check them as the wearer moves." \
  --session coat-session --output edited.mp4 \
  --max-turns 20 --max-renders 3 --max-hours 1
```

The agent receives `coat-session/overview.jpg` (a sampled frame grid), inspects
relevant spans, imports them with `open_span`, tracks the subject, compares
candidate edits, and exports the verified result to `edited.mp4`.

The equivalent request in Python (`from_pretrained` binds to the running
servers without downloading weights):

```python
import freedirector as fd

editor = fd.Editor.from_pretrained("vdn-h3")
result = editor.edit(
    video="coat.mp4",
    instruction="Turn the coat blue. Keep the buttons silver and check them as the wearer moves.",
    max_turns=20,
    max_renders=3,
    max_hours=1,
)
print(result.session, result.outcome["ended"])
print(result.save("edited-python.mp4"))
```

Guided sessions include structured planning and review. Pass `--autonomous`
(or `autonomous=True`) to let the agent decide when to plan, check, and retry
within the explicit budgets (`max_renders=0` disables the render cap;
`--max-cost` uses provider-reported USD spend).

### Work from a brief

For longer local-clip edits, write a `brief.md` file and invoke `freedirector agent` directly:

```bash
freedirector agent brief-session brief.md --video coat.mp4 --finish-edit \
  --max-turns 20 --max-renders 3
```

Read `brief-session/report.md` and `brief-session/outcome.json` for the final
export path. Optional `--code` mode runs sandboxed Python against a `--take`
under Linux Landlock confinement (Linux 6.7+, Landlock ABI >= 4; refused where
unavailable), and `--dry-run-only` runs the chat model to preview planned tool
calls without queuing worker jobs.

### Session tools

Example agent tool calls against a generated take named `synthetic`:

```text
edit_recipe(query="remove circle")
tool_call(name="branch")
tool_call(recipe="latent_remove", args={"source":"synthetic","mask":{"detector":{"query":"circle"}}})
```

To inspect a saved binding, send `tool_call` with only the `reuse` value from
`prepared`, verify the source and mask, and then pass the full `prepared` object
to `tool_call` (with `dry_run=true` to preview again). In file-edit (`--video`)
sessions, use `edit_recipe(query="fixes", on="take1")` for take-specific
recovery guidance, or pass `raw=true` to search low-level tools.

## Codex and MCP

External coding agents use their own model and credentials and talk to
FreeDirector over stdio MCP — no `FREEDIRECTOR_CHAT_*` settings are needed.
From your activated environment, inspect the generated MCP config and launch
Claude Code or Codex:

```bash
freedirector launch --print
freedirector launch codex    # or: freedirector launch claude
```

For example, ask the agent to *"Use FreeDirector to preview a 39-frame video of
a red kite over grass. Show the proposed job without submitting it."* For any
other MCP client, copy the `mcpServers` entry printed by `--print` or configure
`freedirector mcp` directly as a stdio server.

To smoke-test the MCP connection without weights or running workers, call
`tools/call` with:

```json
{"name":"generate","arguments":{"prompt":"A red kite floats over grass.","frames":39,"dry_run":true}}
```

Confirm `result.isError` is `false` and parse `result.content[0].text` as JSON
to inspect the proposed `submit` payload. For real edits, pass an accessible
input path, an output path, and explicit verification criteria (see
[Tool Reference](tools.md#review-and-deliver)).

Use `freedirector launch --autonomous codex` to let a launched client choose
its own review loop, `freedirector recipes` for CLI method lookup, and
[Trace and replay](clients.md#discovery-previews-and-replay) for re-running
saved tool calls.

## Runtime guides

The package bundles its own agent instructions for
[file edits](../freedirector/video_agent/playbook.md),
[layer operations](../freedirector/video_agent/layers.md),
[tool calls](../freedirector/harness/agent.md),
[tool guidance](../freedirector/harness/guide.md), and
[sandboxed Python](../freedirector/edit/agent.md).
For repository development and PR guidelines, see [Contributing](../CONTRIBUTING.md).
