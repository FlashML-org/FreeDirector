# Add a tool and a recipe

This example converts a half-open frame interval into seconds on the 24 fps job clock. The tool owns the calculation. The recipe helps an editor find it in English or Chinese and supplies a call template. Both take the same inputs.

Use a development checkout with the dependencies in [Installation](installation.md). Install the checkout in editable mode with `python -m pip install -e . --no-deps` after setting up those dependencies. Start a fresh process after changing registration code.

## Register a tool

Create `freedirector/harness/tools/clock.py`.

```python
from ..registry import ToolError, tool
from . import FPS


@tool(
    "frame_window", "observe",
    "Convert a job's [first, end) frame interval to seconds.",
    {
        "first": {"type": "integer", "minimum": 0, "maximum": 2147483647},
        "end": {"type": "integer", "minimum": 1, "maximum": 2147483647},
    },
    required=("first", "end"),
)
def frame_window(first, end, dry_run=False):
    if end <= first:
        raise ToolError("end must be greater than first")
    return {"frames": end - first, "seconds": [first / FPS, end / FPS],
            "dry_run": dry_run}
```

Append `from .clock import frame_window` at the end of `freedirector/harness/tools/__init__.py`. Importing the module runs the decorator once. In `freedirector/video_agent/catalog.py`, add `"frame_window"` once to the `"Source and timeline"` tuple in `GROUPS`. That tuple controls where the name appears in the raw browser. CLI, HTTP, MCP and Python read the schema and implementation from the registry.

Use a unique name and a group from `harness/registry.py`. The registry checks individual fields. Raise `ToolError` for constraints between fields. This observation is pure arithmetic, so a dry run can return the calculation. In a tool that writes or queues work, return the proposed operation before any side effect. Keep model imports inside the functions that need them.

## Add a topic and a card

Create `freedirector/video_agent/recipes/topics/clock.py`.

```python
from ..card import Group, Recipe


CLOCK = Group(
    path="inspect/clock",
    purpose="Convert job frames to seconds.",
    constraint="Use the job clock after import.",
    cards=(
        Recipe(
            key="interval_seconds",
            tool="frame_window",
            cues="frame interval|frames to seconds|帧转秒|帧区间",
            tip="Use when a tool expects times in seconds.",
            method="Give the first included frame and the first excluded frame.",
            recovery="For an inclusive last frame, set end to last + 1.",
        ),
    ),
)
```

In `freedirector/video_agent/recipes/topics/__init__.py`, add `from .clock import CLOCK` with the other imports. Insert `CLOCK` directly after `INSPECT` in the existing `GROUPS` tuple. The index derives the card list and topic map from that tuple.

This card inherits the required fields and works on both generated and imported takes. For a narrower method use `origin="imported"`, `origin="generated"`, `file_only=True` or `requires=("another_tool",)` with real tool names. Use `defaults` for fixed arguments. Only add logic to `recipes/bind.py` if the shorthand needs translation into ordinary arguments.

## Verify discovery and dispatch

Create `tests/interfaces/test_clock.py`.

```python
import tempfile
import unittest
from types import SimpleNamespace

from freedirector import agent
from freedirector.harness import ToolError, call, specs
from freedirector.video_agent import Toolbox, recipes


class ClockTest(unittest.TestCase):
    def test_clock(self):
        names = [spec["name"] for spec in specs()]
        self.assertEqual(names.count("frame_window"), 1)
        self.assertNotIn("interval_seconds", recipes.Planner({"frames"}).cards)
        folder = self.enterContext(tempfile.TemporaryDirectory())
        calls = []

        def dispatch(name, args):
            calls.append(name)
            dry = args.pop("dry_run", False)
            return call(name, args, dry_run=dry)

        session = SimpleNamespace(dir=folder, a=SimpleNamespace(dry_run_only=False),
                                  run_tool=dispatch)
        box = Toolbox(session, agent.harness_tools())
        for query in ("frames to seconds", "帧转秒", "interval_seconds"):
            found = box.call("edit_recipe", {"query": query})
            card = found["recipes"]["interval_seconds"]
            self.assertEqual(card["tool"], "frame_window")
        self.assertEqual(calls, [])
        request = dict(card["tool_call"], args={"first": 12, "end": 36})
        result = box.call("tool_call", request)
        self.assertEqual(calls, ["frame_window"])
        self.assertEqual(result["seconds"], [0.5, 1.5])
        with self.assertRaises(ToolError):
            call("frame_window", {"first": 12, "end": 12})
```

Run from the repository root.

```sh
python -m unittest discover -s tests -p test_clock.py -v
freedirector tools frame_window
freedirector recipes frame_window --raw
freedirector recipes inspect/clock --origin generated
freedirector recipes 帧转秒 --origin imported
freedirector call frame_window first=12 end=36 --dry-run
```

The last command reports 24 frames and the interval `[0.5, 1.5]`. The two recipe searches only return advice. In the test, `tool_call` explicitly runs the observation. Recipes for actions preview by default. Set `dry_run=False` alongside `args` to execute an edit, or submit the returned `prepared` call unchanged after reviewing it.

When keeping this extension, update the inventory assertions in `tests/interfaces/test_program.py` and `tests/recipes/test_edit_recipes.py` from 61 to 62 tools. The new card also raises the file session count in `tests/recipes/test_edit_recipes.py` from 63 to 64. Run both tests and `tests/agents/test_video_agent.py` to check catalog membership and session filtering.
