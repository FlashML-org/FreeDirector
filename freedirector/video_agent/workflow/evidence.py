# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Evidence workflows: small aligned before/after views and the session trace. The agent judges intent, never a
metric alone, and a preview never counts as a write."""
import json

from freedirector.harness import ToolError, client
from freedirector.video_agent.session import survey
from freedirector.video_agent.recipes import locate
from freedirector.video_agent.recipes.bind import span, window


_LOOK = {
    "check_story": "Compare event order, first visible change and final state. Check earlier edits at each cut.",
    "check_clearance": "Follow both contours before, at and after contact. Mark occluded frames as uncertain.",
    "check_attribute": "Compare the requested detail through the turn or occlusion and at the last clear frame.",
    "check_shift": "Compare the same feature and its surroundings through the move. Check attachment visually.",
    "review_flags": "Compare each warning with the parent. Confirm a visible defect before planning a repair.",
}
PAIRS = set(_LOOK)


def positions(before, after):
    """Do not compute an apparent displacement by switching subjects when detections are ambiguous."""
    old, new = [{round(s["t"]*24): s["boxes"] for s in result["samples"]} for result in (before, after)]
    motion, unsure = [], []
    for frame in sorted(old.keys() | new.keys()):
        if len(old.get(frame, [])) != 1 or len(new.get(frame, [])) != 1:
            unsure.append(frame)
            continue
        a, b = old[frame][0], new[frame][0]
        motion.append([frame, *[round((b[i]+b[i+2]-a[i]-a[i+2])/2, 4) for i in (0, 1)]])
    return dict(frame_dx_dy=motion, ambiguous_or_missing=unsure, visual_status="unverified",
                note="Box centers only. Verify identity and visible contact separately.")


def probes(values, first, end):
    """Convert two canvas-pixel rectangles to ellipses on one shared linear anchor path."""
    def ellipse(box):
        if not isinstance(box, list) or len(box) != 4 or not all(type(x) in (int, float) for x in box):
            raise ToolError("Give reference_box and target_box in canvas pixels, not job IDs")
        l, t, r, b = box
        if not (0 <= l < r and 0 <= t < b and min(r-l, b-t) > 1):
            raise ToolError("Use visible rectangles in canvas pixels")
        return (l+r)/2, (t+b)/2, (r-l)/2, (b-t)/2

    x, y, w, h = ellipse(values.pop("reference_box", None))
    u, v, a, b = ellipse(values.pop("target_box", None))
    travel = values.pop("travel", [0, 0])
    if (end-first < 2 or not isinstance(travel, list) or len(travel) != 2
            or not all(type(i) in (int, float) for i in travel)
            or {"anchors", "reference", "targets"} & values.keys()):
        raise ToolError("Give two or more frames, pixel boxes and optional travel=[dx,dy] in pixels")
    anchors = [[x+travel[0]*i/(end-first-1), y+travel[1]*i/(end-first-1)] for i in range(end-first-1)]
    return dict(values, first=first, reference=[0, 0, w, h], targets=[[u-x, v-y, a, b]], anchors=anchors)


def flagged(folder, job, kind, first=None, end=None):
    """Intersect inclusive warnings with the job window before adding context."""
    for row in reversed(calls(folder)):
        result = row.get("result") or {}
        if result.get("job") == job and row.get("tool") in ("place_reference", "edit_region"):
            points = set()
            for issue in result.get("issues") or []:
                if kind and issue.get("kind") != kind:
                    continue
                for start, last in issue.get("frames") or []:
                    if first is not None:
                        start, last = max(first, start), min(end-1, last)
                    if start <= last:
                        points.update((max(first or 0, start-1), start, last))
                        if issue.get("scope") == "motion_pairs" or issue.get("kind") == "drift":
                            points.add(max(first or 0, last-1))
            return row["arguments"]["source"], sorted(points)
    raise ToolError("No recorded pass checks for this job. Compare explicit frames instead.")


def _points(box, key, video, values):
    """Select job frames before requesting any images."""
    table = span(box.folder, video).get("timeline", [])
    ids = values.pop("shot_ids", None)
    if ids is not None and (key != "check_story" or {"shot", "first", "end"} & values.keys()):
        raise ToolError("For check_story choose shot_ids or a single shot/window, with optional at")
    first, end = window(values, table, optional=True)
    points = values.pop("at", [])
    if not isinstance(points, list) or any(type(f) is not int or f < 0 for f in points):
        raise ToolError("at is a list of job frames")
    if key == "review_flags":
        if points:
            raise ToolError("Use shot or first/end to filter the recorded issues")
        ref, points = flagged(box.folder, video, values.pop("kind", None), first, end)
        if values.setdefault("ref", ref) != ref:
            raise ToolError(f"The recorded parent is {ref}. Use check_story for another comparison.")
        if not points:
            return []
    elif ids is not None:
        if not isinstance(ids, list) or not ids:
            raise ToolError("Supply job shot_ids")
        shots = [survey.get(table, i) for i in ids]
        if any(not any(s["first"] <= f < s["end"] for s in shots) for f in points):
            raise ToolError("Keep at inside the selected shots")
        points = points + [f for s in shots for f in _samples(s["first"], s["end"])]
    elif key == "check_clearance":
        if not points or first is None:
            raise ToolError("Give at=[contact frames] and shot or first/end")
        if any(not first <= f < end for f in points):
            raise ToolError("Contact frames must be in the selected interval")
        cuts = {s["first"] for s in table[1:]}
        points = [i for f in points for i in (f-1, f, f+1)
                  if first <= i < end and (i == f or max(i, f) not in cuts)]
    elif not points and first is not None:
        points = _samples(first, end)
    if not points or not values.get("ref") or {"times", "indices"} & values.keys():
        raise ToolError("Give ref and job frames with at, shot_ids, shot or first/end")
    if first is not None and any(not first <= f < end for f in points):
        raise ToolError("Requested frame outside selected shot")
    if key == "check_attribute" and not values.get("crop"):
        raise ToolError("Give a close crop around the requested detail")
    return sorted(set(points))


def _samples(first, end):
    return [first, (first+end-1)//2, end-1]


def inspect(box, key, values, dry_run):
    video = values.get("video")
    measured = None
    if key in ("check_shift", "check_clearance") and ("track" in values or "envelope" in values):
        measured = locate.measurement(box.handles, values)
        if key == "check_clearance" and not {"first", "end", "shot"} & values.keys():
            values.update(first=measured[0], end=measured[1])
    if key == "check_shift" and not values.get("tracked_pixels"):
        raise ToolError("Give a measured track and at, or an envelope from motion_envelope.")
    points = _points(box, key, video, values)
    if not points:
        return dict(frames=[], visual_status="unverified", images_attached=False,
                    note="No matching recorded flag. Use check_story at the event frames.")
    if measured and not (measured[0] <= points[0] and points[-1] < measured[1]):
        raise ToolError(f"Use frames inside the measured track [{measured[0]},{measured[1]}).")
    # frames() normally clamps an overrun to the last frame. That would mislabel evidence.
    ref = values["ref"]
    for job in (video, ref):
        if not isinstance(job, str) or not client.ID.fullmatch(job) or job.endswith(".mp4"):
            raise ToolError("Use two job IDs on the same timeline. Use frames directly for external files.")
        canvas = (client.record(job) or {}).get("canvas")
        if canvas and points[-1] >= canvas[2]:
            raise ToolError(f"Frame {points[-1]} is outside {job}")
    sheets, shifts, metric = [], [], {}
    for i in range(0, len(points), 6):
        picked = points[i:i+6]
        args = dict(values, times=[f/24 for f in picked])
        args.setdefault("layout", "compact")
        result = box.bound("frames", args, dry_run)
        if result.get("error"):
            return result
        decoded = result.get("frames")
        if decoded is not None and any(decoded.get(row) != picked for row in ("ref", "video")):
            raise ToolError("Decoded frames differ from the requested job frames. Check both timelines.")
        sheets.append(dict(frames=picked, sheet=result["sheet"]))
        if result.get("displacement"):
            metric = result["displacement"]
            shifts.extend(metric["samples"])
    attached = not dry_run and getattr(box.session.a, "keep_images", None) != 0
    evidence = dict(video=video, ref=ref, visual_status="unverified")
    if values.get("crop"):
        evidence["context_call"] = dict(recipe="check_story",
                                        args=dict(video=video, ref=ref, at=sheets[0]["frames"]))
    if shifts:
        evidence["displacement"] = dict(metric, samples=shifts)
        if measured and measured[2]:
            import numpy as np
            frames, dx, dy = zip(*measured[2])
            for sample in shifts:
                sample["requested_px"] = [round(float(np.interp(sample["frame"], frames, d) * length), 2)
                                          for d, length in zip((dx, dy), metric["canvas"])]
            evidence["path_note"] = ("requested_px interpolates the supplied path in job frames. "
                                     "It is not evidence that this edit ran that path.")
    return dict(sheets=sheets, rows=["ref", "video"], images_attached=attached, **evidence,
                note="Dry run only." if dry_run else _LOOK[key] if attached else
                "Image input disabled. The local sheets have not been seen.")


_DONE = ("done", "cached")
_JOBS = {"edit_region", "place_reference", "branch", "repair", "latent_edit", "flowedit", "import_video",
         "relight", "rotate_subject"}


def calls(folder):
    path = folder / "program.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    rows = data if isinstance(data, list) else data.get("program", [])
    executed = []
    for row in rows:
        result = row.get("result") or {}
        if (row.get("error") or row.get("failed") or row.get("dry_run") or (row.get("arguments") or {}).get("dry_run")
                or not isinstance(result, dict) or result.get("dry_run") or result.get("error")
                or result.get("status") in ("failed", "cancelled", "canceled")):
            continue
        executed.append(row)
    return executed


def _parts(tool, args):
    if tool == "branch":
        return args.get("edits") or []
    if tool == "edit_region" and args.get("mode") == "compose":
        return args.get("regions") or []
    return []


def _intervals(tool, args, length):
    """Compare requested bounds on the job clock. A mask's occupied span can be smaller."""
    intervals = {}
    for part in _parts(tool, args):
        name = part.get("name")
        if tool == "branch":
            time = part.get("time")
            if (not isinstance(time, list) or len(time) != 2 or part.get("replay")
                    or any(type(t) not in (int, float) for t in time)):
                continue
            first, end = (round(t*24) for t in time)
        else:
            first = part.get("first", args.get("first"))
            end = part.get("end", args.get("end"))
            end = length if end is None else end
        if (isinstance(name, str) and name.strip() and type(first) is int and type(end) is int
                and 0 <= first < end):
            intervals[name] = [first, end]
    return intervals


def _expected(handles, plan):
    if plan is None:
        return None, {}
    saved = handles.read(plan)
    tool = saved["tool"]
    if saved.get("plan"):
        original = handles.read(saved["plan"])
        if len(_parts(tool, saved["value"])) < len(_parts(tool, original["value"])):
            saved = original
    args = saved["value"]
    if (saved["kind"] not in ("preview", "plan") or not _parts(tool, args)
            or not client.ID.fullmatch(args.get("source") or "")):
        raise ToolError("Use the full edit_region compose plan or staggered_edits branch preview's reuse ID")
    return tool, args


def _suggest(box, report, missing):
    """One visual check, without resubmitting a pass or rebasing measured masks."""
    source, parent = report["source"], report["parent"]
    if report["current_state"] not in _DONE or report["parent_state"] not in _DONE:
        report["next_step"] = "Check the selected job and plan parent status before comparing or retrying."
        return
    if report["probe"]:
        report["next_step"] = "This stopped probe has only a prediction. Check a finished branch for final writes."
        return
    name = missing[0] if missing else next(iter(report["intervals"]))
    first, end = report["intervals"][name]
    if name in report["only_elsewhere"]:
        action = "The matching write is on another path. Verify the kept job before retrying."
    elif missing:
        action = "If absent, preview just this part on the kept job and recheck its masks and entry."
    else:
        action = "Check onset, final state and preservation across the planned intervals."
    report["next_step"] = f"Inspect {name} in [{first},{end}) on {source}. {action}"
    if "frames" in box.names:
        if source == parent:
            at = sorted({first, (first+end-1)//2, end-1})
            report["review_call"] = dict(name="frames", args=dict(video=source, indices=at))
        else:
            report["review_call"] = dict(recipe="check_story",
                                         args=dict(video=source, ref=parent, first=first, end=end))


def check_progress(box, source, plan=None, dry_run=False):
    """Read the session trace, confirm job states with status and follow the selected parent only."""
    if not isinstance(source, str) or not client.ID.fullmatch(source):
        raise ToolError("Give the selected job as source")
    tool, preview = _expected(box.handles, plan)
    root = preview.get("source")
    traced = {}
    for row in calls(box.folder):
        job = (row.get("result") or {}).get("job")
        if row.get("tool") in _JOBS and isinstance(job, str) and client.ID.fullmatch(job):
            traced[job] = row
    jobs = list(dict.fromkeys([source, root or source, *traced]))
    result = box.invoke("status", dict(jobs=jobs, dry_run=dry_run))
    if result.get("error"):
        return result
    states = result["jobs"]

    def state(job):
        return states.get(job, {}).get("status", "unknown")

    def probe(job):
        row = traced.get(job, {})
        return (row.get("arguments", {}).get("stop") is not None
                or states.get(job, {}).get("kind", row.get("result", {}).get("kind")) == "explore")

    def parent(job):
        # A film pass can render against a non-rendered plate between it and the visible parent.
        args = traced.get(job, {}).get("arguments", {})
        owner = states.get(job, {}).get("source", args.get("source"))
        if owner and owner not in states and client.ID.fullmatch(owner):
            spec = (client.record(owner) or {}).get("job", {})
            if spec.get("kind") == "film_plate":
                return spec["source"]
        return owner

    def ancestry(cursor):
        path = set()
        while cursor and cursor not in path:
            path.add(cursor)
            if cursor == root:
                break
            cursor = parent(cursor)
        return path

    chain = ancestry(source)
    if root and root not in chain:
        raise ToolError("The selected job has no recorded link to that plan's parent. Check source and plan.")
    canvas = (states.get(root or source, {}).get("record") or {}).get("canvas")
    length = canvas[2] if canvas else None
    expected = _intervals(tool, preview, length)
    if len(expected) != len(_parts(tool, preview)):
        raise ToolError("Use distinct named intervals with first/end or timed branch edits in the full preview.")
    here, elsewhere, history = set(), set(), []
    for job, row in traced.items():
        selected = job in chain
        if job == root or (not selected and row["tool"] != tool):
            continue
        args, output = row["arguments"], row["result"]
        record = states.get(job, {}).get("record") or output.get("record") or {}
        sections = _intervals(row["tool"], args, length)
        # Intersect with actual worker or film records when they report a narrower scope.
        parts = record.get("edits") if row["tool"] == "branch" else (output.get("settings") or {}).get("regions")
        if parts is not None and sections:
            active = {p["name"] for p in parts if p.get("editable_fraction", 1) and p.get("cells", 1)}
            sections = {n: span for n, span in sections.items() if n in active}
        matches = {n for n, span in sections.items() if row["tool"] == tool and expected.get(n) == span}
        if not selected and (not matches or root not in ancestry(job)):
            continue
        owner = parent(job)
        stopped = probe(job)
        if state(job) in _DONE and not stopped and args.get("source") == owner:
            (here if selected else elsewhere).update(matches)
        flags = list(dict.fromkeys(i["kind"] for i in output.get("issues") or [] if "kind" in i))
        history.append(dict(job=job, parent=owner, selected=selected, state=state(job), tool=row["tool"],
                            regions=list(sections), intervals=sections, flags=flags, nfe=record.get("nfe"),
                            probe=stopped))
    report = dict(source=source, current_state=state(source), probe=probe(source), history=history,
                  visual_status="unverified")
    if expected:
        report.update(parent=root, parent_state=state(root), planned=len(expected), intervals=expected,
                      note="Match completed writes by tool, name and [first,end) job frames. "
                           "only_elsewhere matched solely on other paths. no_confirmed_render matched "
                           "nowhere in the trace. Probes and unnamed repairs cannot confirm a write.",
                      on_selected_path=[n for n in expected if n in here],
                      only_elsewhere=[n for n in expected if n in elsewhere - here],
                      no_confirmed_render=[n for n in expected if n not in here | elsewhere])
        _suggest(box, report, [n for n in expected if n not in here])
    else:
        report["note"] = "History only. Planned writes were not checked."
        report["plan_hint"] = (
            f'Retry tool_call(recipe="check_progress", args={{"source":"{source}", "plan":"<saved plan ID>"}}). '
            "Use the same full preview prepared.reuse or split write_scope.plan for each candidate job.")
    return report
