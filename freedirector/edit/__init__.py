# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The editing API: what an agent's code (or a person's script) calls to look at a take and edit it.

    take = open_take("source_take")
    runner = take.find("person", take.shot(2)).nearest(0.146, 0.555, 0.71)
    prompt = take.prompt
    for n in (1, 2):                  # each shot whose text counts them
        prompt = reword(prompt, {"Three curious bystanders": "Two curious bystanders"}, shot=n)
    run = take.remove("person", at=runner, protect=["sedan car", "young man", "young woman"],
                      push=["curious bystanders in dark hooded raincoats"], prompt=prompt)
    if run.next_try:
        run = run.retry()             # the recipe's next try (its knobs and the failure they answer: run.next_try)
    show(run, [0.8, 1.2], ref=take, crop=runner.grown(0.1))

Start with open_take and the read-only inspection functions in operations/see.py.
The planning package resolves requests, prompts, pending decisions and retries.
The operations package implements the underlying edits and render chains.
The execution package dispatches calls and tracks the session. The public API
returns immutable objects from values.py, including Run and Pending.

The API comes in levels (api(level)), each holding the one
above it: actions, the high-level recipes alone; edits, with Edit values for batch, Region and redraw for what a recipe
leaves to the code, and the latent operations rendered with compose; harness, with tool() for any harness tool by
its JSON arguments; raw, with job() for a worker job as the worker reads it, the stored latents and attention as
arrays, and masks and states handed back as files; pixels, with read_frames() for a take's or a run's frames as
arrays and write_video() for frames of yours as a clip in your folder (open_video brings it in, finish takes it as the
final run). An agent's code gets every level by default (pixels, which holds them all); a level above limits it, for a
test. reference(level) documents a level from its docstrings."""
import inspect

from freedirector.edit.execution import session
from freedirector.edit.planning.actions import (add_effect, batch, count, duplicate, mirror, move, recolor, remove, replace, restyle,
                                 retry)
from freedirector.edit.operations.film import check_hold, hold_static, audit_latents, check_pass, check_continuity, place_reference, export_video, edit_region
from freedirector.edit.planning.intents import Edit
from freedirector.edit.operations.ops import Copy, Fill, Flip, Lock, Pass, Refine, Renoise, Shift, Steer, pull, push
from freedirector.edit.planning.pending import resolve
from freedirector.edit.operations.pixels import read_frames, write_video
from freedirector.edit.operations.primitives import (clip, composite, compose, finish, finish_edit, fix, insert, redraw, refill,
                                    remove_by_layers, remove_by_repair, render, restyle_by_draft, restyle_by_repair)
from freedirector.edit.operations.raw import attention_map, job, job_format, latent, mask_file, state_file, trajectory
from freedirector.edit.region import Region
from freedirector.edit.operations.see import ask, compare, find, ground, open_take, open_video, seams, show
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Box, Found, Grounded, Pending, Preview, Reworded, Run, Shot, Take
from freedirector.edit.planning.words import reword, reword_edit
from freedirector.edit.execution.calls import call
from freedirector.harness.composition import chains
from freedirector.harness.rendering import raw as harness_raw
from freedirector.harness.jobs import WAITED, editor_args, wait_args, waited


def tool(name, args=None, dry_run=False):
    """Call one of the harness's tools by name with its JSON arguments (freedirector tools --format markdown): the level under the actions.

    Args:
        name: the tool ("branch", "make_mask", "latent_edit", "job", ...).
        args: its arguments, as its schema gives them.
        dry_run: check the call and show what it would do, rendering nothing.

    Returns:
        The tool's result (a dict). A render counts against the session's cap once it is queued, failed or not, as
        each action's render does (they are made through this call).

    Example:
        >>> tool("make_mask", {"source": take.id, "mask": Region.object("dinosaur", take.shot(2)).spec})
    """
    s = session.current()
    args, dry = args or {}, dry_run or s.dry_run
    if s.autonomous and not dry:
        args = editor_args(name, args)
    if name == "job" and harness_raw.spec_of(args) is not None:
        args = {**args, "spec": harness_raw.absolute(harness_raw.spec_of(args))}     # a relative file: your folder's
    renders = harness_raw.rendering(name, args) and not dry
    if renders:
        s.may_render(chains.renders_needed(name, args))
    if renders and name in WAITED and args.get("wait") is not False:
        queued = call(name, {**args, "wait": False})
        s.rendered(queued["job"])
        return waited(queued, call("wait", wait_args(queued["job"], args, 1800)))
    res = call(name, args, dry_run=dry)
    for made in chains.made_renders(name, res) if renders else ():
        s.rendered(made)
    return res


ACTIONS = {
    "Edit and verify an imported take": (place_reference, edit_region, audit_latents, check_pass, check_continuity, export_video, hold_static, check_hold),
    "Looking": (open_take, open_video, find, ground, show, ask, compare, seams),
    "Words": (reword, reword_edit),
    "Editing": (remove, move, mirror, count, duplicate, replace, refill, restyle, recolor, add_effect, fix, retry,
                resolve, finish, render),
    "Clips, and clips from outside": (clip, insert, restyle_by_repair, restyle_by_draft, remove_by_repair,
                                      remove_by_layers, composite, finish_edit),
}
EDITS = {"Edits, batches and regions": (batch, redraw), "Latent operations": (compose, pull, push)}
HARNESS = {"The harness": (tool,)}
RAW = {"The worker's jobs and the stored latents": (job, trajectory, latent, attention_map, mask_file, state_file)}
PIXELS = {"Pixels: frames as arrays, clips of your own": (read_frames, write_video)}
VALUES = (Take, Run, Shot, Box, Found, Grounded, Reworded, Preview, Pending)
OPERATIONS = (Edit, Region, Pass, Fill, Shift, Flip, Renoise, Copy, Steer, Refine, Lock)
LEVELS = {"actions": (ACTIONS, VALUES),
          "edits": ({**ACTIONS, **EDITS}, VALUES + OPERATIONS),
          "harness": ({**ACTIONS, **EDITS, **HARNESS}, VALUES + OPERATIONS),
          "raw": ({**ACTIONS, **EDITS, **HARNESS, **RAW}, VALUES + OPERATIONS),
          "pixels": ({**ACTIONS, **EDITS, **HARNESS, **RAW, **PIXELS}, VALUES + OPERATIONS)}


def api(level="pixels"):
    """The names an agent's code sees at `level` (actions, edits, harness, raw or pixels): each function and value
    class."""
    if level not in LEVELS:
        raise ValueError(f"API levels: {', '.join(LEVELS)}")
    groups, values = LEVELS[level]
    return {f.__name__: f for fs in groups.values() for f in fs} | {c.__name__: c for c in values} | \
        {"EditError": EditError}


def reference(level="pixels"):
    """The API of `level` as markdown: each function's signature and docstring by group (the raw level's with the
    worker's job format), then the values."""
    groups, values = LEVELS[level]
    out = ["# The editing API", "", __doc__.split("\n\n")[0], ""]
    for group, functions in groups.items():
        out += [f"## {group}", ""]
        for f in functions:
            out += [f"### {f.__name__}{inspect.signature(f)}", "", inspect.getdoc(f), ""]
        if group in RAW:
            out += ["### The worker's job format", "", job_format(), ""]
    out += ["## Values", ""]
    for c in values:
        out += [f"### {c.__name__}", "", inspect.getdoc(c), ""]
    return "\n".join(out)
