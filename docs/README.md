# FreeDirector Documentation

| I want to… | Start here |
| --- | --- |
| Install & download models | [Installation and Model Setup](installation.md) · [Single-device placement](installation.md#single-device-placement) |
| Direct a new shot | [Generate then edit](AGENTS.md#generate-then-edit) · [Controlled generation](AGENTS.md#controlled-generation) |
| Edit existing footage | [Built-in agent](AGENTS.md#edit-a-clip) · [Codex and MCP](AGENTS.md#codex-and-mcp) |
| Choose an edit | [Operator examples](operators.md) · [Tool selection](tools.md) · [Relight](relight.md) · [Turn a subject](repose.md) |
| Write a client | [Python](clients.md#python) · [CPU finishing](clients.md#ordered-cpu-finishing) · [HTTP](clients.md#http) |
| Inspect a run | [Trace and replay](clients.md#discovery-previews-and-replay) · [Troubleshooting](architecture.md#state-memory-and-recovery) |
| Understand execution | [Architecture](architecture.md) · [Experimental multi-GPU worker](single-request.md) |
| Change FreeDirector | [Contributing](../CONTRIBUTING.md) · [Add a tool and a recipe](extending.md) |

## Repository layout

- [`freedirector/`](../freedirector) — Python package, CLI (`setup`, `doctor`, `up`, `edit`, `agent`, `mcp`, `serve`), and bundled runtime guides. See the [module map](architecture.md#where-the-code-lives).
- [`constraints/`](../constraints) — Verified known-good dependency pins (e.g., `cu130.txt`).
- [`examples/`](../examples) — Runnable scripts; start with a [CPU export](../examples/finish.py) or [preview an operator](operators.md#preview-an-edit).
- [`scripts/`](../scripts) — Standalone [SAM 3.1 patch helper](installation.md#choose-a-segmenter) (`configure_sam3.py`).
- [`tests/`](../tests) — Regression and unit tests organized by feature.
- [`assets/`](../assets) — FreeDirector wordmarks for light and dark themes.
