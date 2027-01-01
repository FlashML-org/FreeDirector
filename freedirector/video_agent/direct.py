# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Run the video session's edit_subject control once, without a chat model."""
import argparse
from contextlib import closing
import json
import os
import sys

from freedirector import cli
from freedirector.harness import registry
from freedirector.harness.targeting.subject import draft
from freedirector.harness.tools import FPS


def assist(box, request):
    """One local look for a short human request. Only fill missing operator settings."""
    from freedirector.harness.targeting import grounding

    query = request["query"].strip()
    target = request.get("target", "").strip()
    action = request.get("action")
    if not query or (action == "remove" and target) or (action != "remove" and not target):
        raise ValueError("Give a visible query and a target, or a query and action=remove.")
    if action not in (None, "recolor", "replace", "restyle", "remove"):
        raise ValueError("Local assistance supports appearance edits and removal.")
    change = action if action == "remove" else draft(query, target, action).change
    choose = action is None and change == "replace"
    task = ('Set "action" to "restyle" for a pattern, texture or material on the same object, '
            'or "replace" for a different object. ' if choose else f'The action is {change}. ')
    if change == "recolor":
        task += ('The editor already selects the original color and preserves texture. '
                 'Only if a different material inside the object could be stained, give "keep" '
                 'as up to two short visual names of those parts. Include all of the intended surface in the edit. ')
    question = (f'Video frames in order. Edit {json.dumps(query)}. Desired result: {json.dumps(target or "remove")}. '
                + task + 'If a separate object visibly overlaps the subject in front, give "foreground" as a list '
                'of up to two short object names to retain, never naming the subject itself. Omit nearby objects '
                'and background. Use simple segmentation nouns without text or numbers. Omit unnecessary fields. '
                'Return only a JSON object, {} if none.')
    last = box.info["frames"] - 1
    times = sorted({round(last * t) / FPS for t in (.1, .5, .9)})
    result = box.bound("ask", dict(video=str(box.path), times=times, question=question,
                                   together=True, max_new_tokens=96), False, full=True)
    if result.get("error"):
        raise ValueError(result["error"])
    text = result["answers"][0]["answer"].strip().removeprefix("```json").removesuffix("```").strip()
    try:
        plan = json.loads(text)
    except ValueError:
        if choose:
            raise ValueError("Local vision did not return a usable edit decision.") from None
        return {}
    if not isinstance(plan, dict) or (choose and plan.get("action") not in ("restyle", "replace")):
        if choose:
            raise ValueError("Local vision did not return a usable edit decision.")
        return {}
    additions = {"action": plan["action"]} if choose else {}
    try:
        head = grounding.query_of(query)[0].casefold()
    except ValueError:
        head = query.casefold()
    subject_terms = {query.casefold(), head, head.split()[-1]}
    seen = set(subject_terms) | {s.casefold() for k in ("keep", "foreground") for s in request.get(k, [])}
    for key in ("keep", "foreground"):
        if key in request or (key == "keep" and change != "recolor"):
            continue
        names = plan.get(key)
        if not isinstance(names, list):
            continue
        picked = []
        for name in names:
            if not isinstance(name, str) or not name.strip():
                continue
            clean = name.strip()
            low = clean.casefold()
            if low in seen:
                continue
            picked.append(clean)
            seen.add(low)
            if len(picked) == 2:
                break
        if picked:
            additions[key] = picked
    return additions


def run(a):
    from freedirector import agent
    from . import Video

    raw = sys.stdin.read() if a.json == "-" else a.json
    request = json.loads(raw)
    if not isinstance(request, dict):
        raise ValueError("Give edit_subject arguments as a JSON object")
    if a.max_renders < 0:
        raise ValueError("--max-renders must be nonnegative")
    if not os.path.isfile(a.video):
        raise ValueError(f"Expected a video file at {a.video}")
    if getattr(a, "output", None) and (request.get("dry_run") or request.get("export") is False):
        raise ValueError("--output needs a real export")
    os.makedirs(a.session, mode=0o700, exist_ok=False)
    with closing(agent.Session(a)) as session:
        tools = agent.offered(agent.harness_tools() + agent.own_tools(a.docs), a.finish_edit)
        session.video = Video(session, agent.fn, tools, direct_edit=True)
        if "edit_subject" not in session.video.controls:
            raise ValueError("edit_subject needs a single shot and the OpenCV layer tools")
        session.offered = {t["function"]["name"]: t["function"]["parameters"] for t in session.video.tools}
        session.allowed = set(session.offered) | session.video.names
        additions = None
        if getattr(a, "assist", False) and not (a.dry_run_only or request.get("dry_run")):
            problem = registry.misfit("edit_subject", request, session.offered["edit_subject"])
            if problem:
                raise ValueError(problem)
            additions = assist(session.video, request)
            raw = json.dumps({**request, **additions})
        result = json.loads(session.tool_result("edit_subject", raw))
        if additions is not None:
            result["assistance"] = additions
        session.queued_renders()
        return dict(result, session=session.dir, renders=session.jobs)


def main(argv):
    if argv == ["--list"]:
        from freedirector.video_agent.workflow import subject
        print(json.dumps(subject.ACTIONS, indent=2))
        return 0

    p = argparse.ArgumentParser(prog="freedirector edit", formatter_class=argparse.RawDescriptionHelpFormatter,
                                description="Edit one subject in a local video. Run freedirector edit --list to see the actions.",
                                epilog="""Examples
  freedirector edit clip.mp4 '{"query":"coat","target":"blue coat"}' --session preview --dry-run
  freedirector edit clip.mp4 '{"query":"bag","action":"remove"}' --session removal""")
    p.add_argument("video", metavar="VIDEO", help="source video file")
    p.add_argument("json", nargs="?", metavar="JSON", help="edit_subject arguments as a JSON object, or - for stdin")
    p.add_argument("--instruction", help="language request for the configured chat endpoint")
    p.add_argument("--output", help="new .mp4 file for a completed edit")
    p.add_argument("--session", type=os.path.abspath, metavar="NEW_DIR", help="new session directory")
    p.add_argument("--dry-run", dest="dry_run_only", action="store_true", help="preview a structured edit")
    p.add_argument("--assist", action="store_true", help="ask local vision once about the operation and occlusion")
    p.add_argument("--max-renders", type=int, default=0, metavar="N", help="render limit (default 0, no cap)")
    chat = p.add_argument_group("instruction options")
    chat.add_argument("--model", help="chat model name (FREEDIRECTOR_CHAT_MODEL)")
    chat.add_argument("--base-url", help="OpenAI-compatible endpoint (FREEDIRECTOR_CHAT_BASE_URL)")
    chat.add_argument("--api-key-env", help="name of the provider key variable")
    chat.add_argument("--autonomous", action="store_true", help="let the editor choose when to plan and check")
    chat.add_argument("--max-turns", type=int)
    chat.add_argument("--max-hours", type=float)
    chat.add_argument("--max-cost", type=float)
    p.set_defaults(finish_edit=True, reference=[], reference_video=[], prompt_file="", look_prompt_file="", docs=[])
    a = p.parse_args(argv)
    if (a.instruction is None) == (a.json is None):
        p.error("Choose either JSON or --instruction")
    if a.instruction is not None:
        if a.dry_run_only or a.assist:
            p.error("--dry-run and --assist apply to JSON edits. Use freedirector agent --dry-run-only for agent previews.")
        if not a.output:
            p.error("--instruction requires --output")
    elif a.autonomous or any(v is not None for v in
                            (a.model, a.base_url, a.api_key_env, a.max_hours, a.max_cost, a.max_turns)):
        p.error("Chat options require --instruction")
    elif not a.session and not a.output:
        p.error("Give --session or --output")
    if a.dry_run_only and a.output:
        p.error("Use a new --session with --dry-run and omit --output")
    with cli.json_stdout() as out:
        try:
            result = execute(a)
        except (ValueError, OSError, RuntimeError, TimeoutError, IndexError, ImportError) as error:
            result = registry.error_payload(error)
        print(json.dumps(result, indent=2), file=out)
    return int("error" in result or result.get("status") == "failed")


def execute(a):
    from ..editor import Editor, _output, _session, exported
    if a.output:
        _output(a.output)
    if a.instruction is not None:
        editor = Editor.from_pretrained(model=a.model, base_url=a.base_url, api_key_env=a.api_key_env)
        edit = editor.edit(video=a.video, instruction=a.instruction, session=a.session, autonomous=a.autonomous,
                           max_renders=a.max_renders, max_turns=a.max_turns, max_cost=a.max_cost, max_hours=a.max_hours)
        return dict(edit.outcome, session=str(edit.session), output=str(edit.save(a.output)))
    if not a.session:
        a.session = str(_session(None) / "direct")
    result = run(a)
    if a.output and not result.get("error") and result.get("status") != "failed":
        result["output"] = str(exported(result).save(a.output))
    return result
