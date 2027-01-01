# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""An agent harness for the edit worker: tools an agent calls to observe a take (generate,
read_attention, preview_steps, analyze_latent, detect, ask), to build masks (make_mask), to act on
the denoising (branch, latent_edit, repair), to verify an edit (compare) and to follow queued
jobs (status, wait); `instructions()` is the agent's system prompt (agent.md, with the kinds of edit
and their defaults).

    from freedirector.harness import call, specs
    specs("openai")                       # the tools as function-calling specs (also anthropic, mcp)
    call("detect", {"video": "my_take", "query": "croissant"})

    freedirector tools | call <tool> '<json>' [--dry-run] | replay <program.json>

An edit is a program of these calls: `trace` records one as it runs and `replay` re-issues it
(freedirector/harness/program.py). Importing the harness loads no model and not torch; the tools import
what they need when called."""
import contextlib
import os

from freedirector.harness import tools as _tools  # noqa: F401  (registers the tools)
from freedirector.harness.verification import finished as _finished  # noqa: F401,I001  (then the tools on finished renders)
from freedirector.harness import guide as _guide  # noqa: F401,I001  (then guide, the kinds' and the tools' use cards)
from freedirector.harness.rendering import raw as _raw  # noqa: F401,I001  (then job, a worker job as written: the bottom level)
from freedirector.harness.rendering import film as _film  # noqa: F401,I001  (film import and verification)
from freedirector.harness.rendering import placements as _placements  # noqa: F401,I001  (film branch inputs)
from freedirector.harness.rendering import cinema as _cinema  # noqa: F401,I001  (checked film actions)
from freedirector.harness.verification.containment import effective_region
from freedirector.harness.composition import layertools as _layertools  # noqa: F401,I001  (then the layer tools)
from freedirector.harness.composition import chains as _chains  # noqa: F401,I001  (then the chains that run them)
from freedirector.harness import jobs as _jobs  # noqa: F401,I001  (then status and wait, so they list last)
from freedirector.harness.program import replay, trace
from freedirector.harness.registry import TOOLS, ToolError, call, specs

__all__ = ["TOOLS", "ToolError", "call", "specs", "trace", "replay", "instructions", "held", "effective_region"]
UNHELD = ("status", "wait", "generate", "clip", "import_video", *_chains.CHAINS)


def held(name):
    """The lock a call of tool `name` holds while it runs where calls run at once (freedirector serve's threads, freedirector mcp's): the
    harness's GPU (tools.GPU) for every tool but status, wait (its checks take it), generate, clip and import_video (a
    worker's job, nothing on the GPU here) and the layer chains (each step that runs here takes it; a step waiting on
    a worker's job leaves it to the other calls)."""
    from . import timing
    return contextlib.nullcontext() if name in UNHELD else timing.admitted(_tools.GPU)


AUTONOMOUS = """## Autonomous editing

Choose the editing method, order of operations and amount of visual review yourself. Plans, recipes,
probes, dry runs, checklists, local scores and retry suggestions are references, not prerequisites.
Tool input contracts, permissions, explicit limits and the user's requirements still apply.
Keep the source timing, sound and unrelated detail unless asked otherwise. Never invent references
or use a display hold without explicit permission. Prefer a continuous diffusion pass per natural shot
over arbitrary time chunks. Reuse matching imports, masks and saved states; a tracked pixel edit may
be enough. For raw branch, flowedit, wait and single restyle calls, request optional visual checks
with verify=true. Checked film tools include their own diagnostics. Inspect frames or crops that
resolve real uncertainty. Stop when the best result is ready. Report what changed, what you
actually verified, and any remaining defects or uncertainty.
Successful export is not visual approval."""


def instructions(types=False, *, autonomous=False):
    """The agent's system prompt: agent.md with the kinds' and the looks' tables filled in from their defaults
    (rendering/kinds.py); with types, then the shared types each once, for tool specs that only name them
    (specs(named=True))."""
    from freedirector.harness.rendering.kinds import looks_table, table
    from freedirector.harness.registry import types as shared
    if autonomous:
        text = AUTONOMOUS + "\nUse guide for methods and examples as needed.\n"
    else:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent.md")) as f:
            text = f.read().replace("{kinds}", table()).replace("{looks}", looks_table())
    return text + f"\n\n## Types\n\nThe schemas the tools' parameters name:\n\n{shared()}\n" if types else text
