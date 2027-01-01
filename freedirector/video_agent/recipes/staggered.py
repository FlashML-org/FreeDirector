# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Compose ordinary regional branch inputs, including previously measured single edits."""
from freedirector.film import phrase_problem, unique_phrase
from freedirector.harness import ToolError

from . import bind, locate


_FIELDS = ("start", "mask", "state_ops", "region_bias", "reweight", "time")


def _measured(handles, key, source, prompt, label):
    saved = handles.read(key)
    if saved["tool"] != "branch" or saved["kind"] != "preview":
        raise ToolError("Copy prepared.reuse from a single branch preview")
    values = saved["value"]
    if values.get("source") != source:
        raise ToolError("Rebuild each preview on the same parent job")
    unsupported = set(values) - set(_FIELDS) - {"source", "prompt", "start_reason", "id", "keep_audio"}
    if unsupported or "time" not in values:
        raise ToolError("Use a timed, single-region branch preview with a mask and start. "
                        "Use raw branch for other fields" + (": " + ", ".join(sorted(unsupported)) if unsupported else "."))
    if prompt != values.get("prompt"):
        for field in ("region_bias", "reweight"):
            for item in values.get(field) or []:
                phrase = item["phrase"]
                if not unique_phrase(prompt, phrase):
                    raise ToolError(phrase_problem(prompt, phrase, f"{label} {field}"))
    return values


def prepare(box, values):
    """Combine previews, measured moves and explicit regions in a single branch."""
    from freedirector.harness import registry
    from freedirector.harness.tools import TIME, _canvas

    args = dict(values)
    name = bind.branch_name(args)
    bind.only(args, ("source", "edits", "prompt", "keep_audio"))
    source = args.get("source")
    plan = bind.span(box.folder, source)
    prompt = args.get("prompt", plan.get("target"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ToolError("Give the resulting prompt shared by all regions")
    parts = args.get("edits")
    if not isinstance(parts, list) or not parts:
        raise ToolError("Give edits as a list of named regions")
    n = _canvas(source)[2]
    timeline = plan.get("timeline", [])
    edits = []
    for i, part in enumerate(parts):
        if not isinstance(part, dict) or not isinstance(part.get("name"), str) or not part["name"].strip():
            raise ToolError(f"Give edits[{i}] a distinct name")
        entry = dict(part)
        label = entry.pop("name")
        if "reuse" in entry:
            bind.only(entry, ("reuse",))
            entry = _measured(box.handles, entry["reuse"], source, prompt, label)
        else:
            if "phrase" in entry:
                phrase = entry.pop("phrase")
                if "region_bias" in entry or not isinstance(phrase, str):
                    raise ToolError(f"{label} needs either a phrase or region_bias")
                if not unique_phrase(prompt, phrase):
                    raise ToolError(phrase_problem(prompt, phrase, label))
                entry["region_bias"] = [dict(phrase=phrase)]
            if "envelope" in entry:
                bind.only(entry, ("envelope", "start", "fill", "from_visible", "region_bias", "reweight"))
                entry = locate.move(box.handles, dict(entry, source=source))
                first, end = (round(t*24) for t in entry["time"])
                for row in timeline:
                    if first < row["first"] < end:
                        raise ToolError(f"{label} crosses a cut at frame {row['first']}. Measure one envelope per shot.")
            else:
                if "time" in entry:
                    seconds = entry.pop("time")
                    if ({"shot", "first", "end"} & entry.keys() or registry.validate(seconds, TIME)
                            or not all(0 <= t <= (n + .5)/24 for t in seconds)):
                        raise ToolError(f"{label} needs time=[start,end] in job seconds or shot or first/end in frames.")
                    entry["first"], entry["end"] = (round(t*24) for t in seconds)
                bind.only(entry, ("start", "mask", "state_ops", "region_bias", "reweight", "shot", "first", "end"))
                first, end = bind.window(entry, timeline)
            try:
                lo, hi = bind.whole_groups(source, n, first, end)
            except ToolError as error:
                raise ToolError(f"{label} on {source} [{first},{end}). {error}") from error
            entry["time"] = [lo/24, hi/24]
        if not {"start", "mask"} <= entry.keys():
            raise ToolError(f"{label} needs its own start and mask")
        edits.append(dict(name=label, **{k: entry[k] for k in _FIELDS if k in entry}))
    return dict(name, source=source, prompt=prompt, keep_audio=args.get("keep_audio", True), edits=edits)
