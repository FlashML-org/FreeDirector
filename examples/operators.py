"""Preview one structured edit, or run it explicitly on a generated or filmed shot."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from freedirector import film
from freedirector.harness import ToolError, call
from freedirector.harness.rendering import kinds


class Scene(NamedTuple):
    view: str
    before: str
    after: str
    entry: dict


# Each pair changes just one clause. Adapt the descriptions and points to your own shot.
SCENES = {
    "remove": Scene(
        "A fixed camera faces a stone wall in soft afternoon light.",
        "A blue backpack rests against the wall in the center.",
        "Only the bare wall and paving stones are visible.",
        dict(query="backpack", at=[0.5, 0.6, 0.5]),
    ),
    "mirror": Scene(
        "A wide, stationary view of a quiet lake at sunrise.",
        "A sailboat on the left sails to the right.",
        "A sailboat on the right sails to the left.",
        dict(query="sailboat"),
    ),
    "move": Scene(
        "A locked camera frames a woman holding an umbrella on an empty street in light rain.",
        "She stands in the center of the frame.",
        "She stands on the left of the frame.",
        dict(query="woman. umbrella.", group=True, dx=-0.18, phrase="on the left"),
    ),
    "count": Scene(
        "A close overhead view of a pale wooden board.",
        "Five red apples sit in a row.",
        "Four red apples sit in a row.",
        dict(query="apple"),
    ),
    "duplicate": Scene(
        "A wide view of a clear sky above a grassy hill.",
        "One red kite hovers just left of center.",
        "Two red kites hover side by side.",
        dict(query="kite", dx=0.24, phrase="two red kites"),
    ),
    "look": Scene(
        "A cyclist waits at a crossing and turns to the right. The camera is still.",
        "The cyclist wears a yellow coat.",
        "The cyclist wears a bright red coat.",
        dict(query="coat", phrase="bright red coat"),
    ),
    "effect": Scene(
        "A fixed camera watches a model train cross a bridge from left to right.",
        "Its chimney is visible against the sky.",
        "Its chimney emits a plume of white steam against the sky.",
        dict(query="chimney", phrase="a plume of white steam", trail=2),
    ),
    "relight": Scene(
        "A low camera tracks a dog sprinting along wet sand, waves breaking behind it.",
        "Soft grey daylight illuminates the beach.",
        "The setting sun outlines the fur in gold and reflects in the wet sand.",
        dict(mode="scene"),
    ),
    "replace": Scene(
        "A fixed close-up of a sunlit kitchen counter.",
        "A porcelain cup stands near the window.",
        "A blue glass stands near the window.",
        dict(query="cup", phrase="blue glass", rgb=[0.2, 0.45, 0.8]),
    ),
    "replace_shape": Scene(
        "A steady coastal view with waves breaking below a grassy cliff.",
        "A white lighthouse stands on the cliff.",
        "A wooden windmill stands on the cliff.",
        dict(query="lighthouse", phrase="wooden windmill"),
    ),
}


def prepare(scene, video, seed):
    """Return a registry call, the edited prompt and the visible duration on the 24 Hz clock."""
    if video is None:
        pair = film.paired_prompts(
            [dict(start_s=0, clauses=[dict(name="view", text=scene.view),
                                      dict(name="subject", text=scene.before)])],
            {"subject": scene.after}, "Quiet ambient sound.", "None",
        )
        args = dict(prompt=pair["source"], frames=56, seed=seed)
        return "generate", args, pair["target"], args["frames"] / 24

    from freedirector.video_agent.session import source

    path = Path(video).resolve(strict=True)
    with TemporaryDirectory() as folder:
        info = source.overview(path, Path(folder) / "overview.jpg")
    info["sha256"] = source.digest(path)
    # One continuous shot, including its last real frame. Let the planner handle padding.
    shots = [dict(view=scene.view, before=scene.before, after=scene.after)]
    span = source.plan(path, info, 0, info["frames"], shots, "Original ambience.", "None")
    return "import_video", dict(span["arguments"], seed=seed), span["target"], info["frames"] / 24


def run(kind, *, video=None, seed=0, at=None, source_only=False, execute=False):
    if kind == "relight" and video is not None:
        raise ToolError("Relight needs a generated take. Omit --video to use the generated example.")
    scene = SCENES[kind]
    tool, args, target, seconds = prepare(scene, video, seed)
    if source_only:
        return {"take": call(tool, args, dry_run=not execute)}

    edit = dict(name=kind, kind=kind, time=[0, seconds], **scene.entry)
    if at is not None:
        edit["at"] = list(at)
    if "at" in edit:
        x, y, t = edit["at"]
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= t < seconds):
            raise ToolError("Pick a point on the job canvas at a visible time in the shot.")
    if kind != "relight":
        problems = kinds.look_problems if kind in kinds.LOOKS else kinds.problems
        if errors := problems(edit):
            raise ToolError(" ".join(errors))

    take = call(tool, args, dry_run=not execute)
    result = {"take": take}
    request = dict(source=take["job"], prompt=target)
    if kind == "relight":
        action = "relight"
        request.update(scene.entry, source_prompt=args["prompt"])
    elif kind in kinds.LOOKS:
        action = "flowedit"
        request.update(edits=[edit], source_prompt=args["prompt"])
    else:
        action = "branch"
        request.update(edits=[edit], keep_audio=True)
    result["edit"] = call(action, request, dry_run=not execute)
    if video is not None:
        result["export"] = call("export_video", dict(edited=result["edit"]["job"], start=0), dry_run=not execute)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=SCENES)
    parser.add_argument("--video", type=Path, help="Your single-shot clip. Omit to generate the source.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--at", nargs=3, type=float, metavar=("X", "Y", "SECONDS"),
                        help="Select one instance by a point on the job canvas (x and y in 0..1).")
    parser.add_argument("--source-only", action="store_true", help="Stop after the source take.")
    parser.add_argument("--execute", action="store_true", help="Submit jobs. The default is a CPU dry run.")
    args = parser.parse_args()
    if not args.execute:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
