# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Bind an appearance change on a generated take to its own stored prompt."""
import re

from freedirector.harness import ToolError, client, schema


def appearance(supplied):
    """Bind one explicit appearance change to the native prompt, keeping all other words intact."""
    args = dict(supplied)
    if {"edits", "prompt", "source_prompt", "prompt_file", "source_prompt_file"} & args.keys():
        raise ToolError("For edits or a complete prompt call flowedit without a recipe.")
    source = args.get("source")
    if not isinstance(source, str) or not client.ID.fullmatch(source):
        raise ToolError("Give the generated source job")
    target = replace_words(source, args.pop("before", None), args.get("phrase"), args.pop("replace_all", False))
    entry = {k: args.pop(k) for k in schema.LOOK_EDIT["properties"] if k in args}
    entry.setdefault("name", "appearance")
    entry.setdefault("kind", "look")
    if sum(bool(entry.get(k)) for k in ("at", "which", "group")) > 1:
        raise ToolError("Use measured at points, which, or group=true for every instance.")
    if "at" in entry:
        from freedirector.harness.rendering import kinds
        from freedirector.harness.composition import layertools
        from freedirector.harness import registry
        if errors := registry.validate(entry, schema.LOOK_EDIT):
            raise ToolError(" ".join(errors))
        # FlowEdit matches both endpoints and falls back to the best box on any unpinned shot.
        points = kinds.points_of(entry["at"])
        shots = entry.get("shots") or [entry["time"]]
        if (any(not (0 <= x <= 1 and 0 <= y <= 1) or sum(a <= t <= b for a, b in shots) != 1
                for x, y, t in points) or not all(layertools._shot_points(points, shots))):
            raise ToolError("Pin one instance inside each shot, away from cuts, with at=[[x,y,seconds]] and x,y in 0..1.")
    return dict(args, prompt=target, edits=[entry])


def replace_words(source, before, phrase, replace_all):
    if not all(isinstance(s, str) and s.strip() for s in (before, phrase)) or before == phrase:
        raise ToolError("Give before as the exact old words and phrase as their replacement.")
    if type(replace_all) is not bool:
        raise ToolError("Use a boolean for replace_all")
    prompt = client.prompt_of(source)
    if not prompt:
        raise ToolError("No stored source prompt. Give the complete prompt to the underlying tool.")
    # Match literal words. For punctuation at an endpoint, the punctuation itself sets the boundary.
    left = r"(?<!\w)" if re.match(r"\w", before[0]) else ""
    right = r"(?!\w)" if re.match(r"\w", before[-1]) else ""
    target, count = re.subn(left + re.escape(before) + right, lambda _: phrase, prompt)
    if not count:
        raise ToolError("Copy before exactly from the source prompt, including capitalization.")
    if count > 1 and not replace_all:
        raise ToolError(f"before occurs {count} times. Give more context or set replace_all=true for every occurrence.")
    return target
