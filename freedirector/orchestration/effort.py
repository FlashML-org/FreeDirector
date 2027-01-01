# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Adaptive reasoning effort and model escalation across agent turns.

A session starts at --effort. Each --escalate names the next step up: another effort, or a JSON
object with effort, optional model, and optional extra_body. Consecutive tool errors are caught
before making a wasted model call (pre_doubt); repeated retries of the same edit (parent, query),
empty no-tool replies, or finish calls attempting to deliver a faulted take are caught before
execution (doubt). State persists across --resume in effort_state.json, and settles cleanly on
either edit_subject progress, raw recovery tools, or finish."""
import argparse
import json
import os
from pathlib import Path

AGAIN = 2       # takes of the same (parent, query) edit after which another is reconsidered
ERRORS = 2      # consecutive failed tool calls before escalating proactively
NOTE = ("Think this step over before you act: {why}.\n{takes}Every take stays usable by its name{left}. "
        "Compare them with the source and say for yourself what is wrong in the best one. Then take one step "
        "that addresses exactly that: a fix not tried yet, another tool or recipe, or finish with the best take "
        "and name what is left. Do not repeat a call that failed.")

_RAW_RECOVERY = {
    "export_video", "remove_by_layers", "remove_by_repair", "restyle_by_draft",
    "restyle_by_repair", "composite", "layer_retouch", "repair", "branch",
}


def steps(a, resolve_top=None):
    """Build and validate the session's effort ladder: --effort first, then each --escalate."""
    base_extra = dict(getattr(a, "extra_body", None) or {})
    out = [dict(effort=a.effort, model=a.model, extra_body=base_extra)]
    for idx, given in enumerate(getattr(a, "escalate", None) or [], 1):
        try:
            step = json.loads(given) if isinstance(given, str) and given.lstrip().startswith("{") else (
                dict(given) if isinstance(given, dict) else dict(effort=given))
        except ValueError as err:
            raise SystemExit(f"--escalate: invalid JSON ({err})") from None
        if not isinstance(step, dict) or set(step) - {"effort", "model", "extra_body"} or not step.get("effort"):
            raise SystemExit("--escalate: an effort, or a JSON object with effort and optional model and extra_body")
        if "extra_body" in step and not isinstance(step["extra_body"], dict):
            raise SystemExit("--escalate: extra_body must be a JSON object")
        model = step.get("model") or a.model
        eff = step["effort"]
        if eff == "max" and resolve_top is not None:
            eff = resolve_top(model)
        same_model = model == a.model
        if "extra_body" in step:
            extra = {**base_extra, **step["extra_body"]} if same_model else dict(step["extra_body"])
        else:
            extra = dict(base_extra) if same_model else {}
        norm = dict(effort=eff, model=model, extra_body=extra)
        if norm == out[-1]:
            raise SystemExit(f"--escalate: step {idx} is identical to the previous step")
        out.append(norm)
    return out


def _json(text):
    try:
        out = json.loads(text or "{}")
    except (TypeError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def _str(value):
    return value.strip() if isinstance(value, str) else ""


def _norm_parent(on):
    from freedirector.harness import client
    from freedirector.video_agent.session import takes
    if not isinstance(on, str):
        return None
    on = on.strip()
    if not on or on == "@source":
        return None
    if takes.NAME.fullmatch(on) or client.ID.fullmatch(on):
        return on
    return None


def _take_matches_parent(take, parent):
    from freedirector.video_agent.session import takes
    t_on = take.get("on")
    if parent is None:
        return t_on is None
    if takes.NAME.fullmatch(parent):
        return t_on == parent
    return t_on is None and take.get("source") == parent


def _edit_key(args):
    parent = _norm_parent(args.get("on"))
    query = _str(args.get("query")).casefold()
    return f"again {parent or '@source'}::{query}"


def _malformed_edit_args(args):
    for key in ("query", "on", "action"):
        val = args.get(key)
        if val is not None and not isinstance(val, str):
            return True
    return False


def _matches_take(take, final_run):
    if not isinstance(final_run, str) or not final_run:
        return False
    if final_run in (take.get("take"), take.get("job"), take.get("take_job"), take.get("source")):
        return True
    try:
        target = os.path.realpath(final_run)
    except OSError:
        return False
    for key in ("delivered", "video"):
        val = take.get(key)
        if isinstance(val, str) and val and os.path.realpath(val) == target:
            return True
    return False


class Effort:
    def __init__(self, a, state_path=None, resolve_top=None):
        self.a = a
        self.steps = steps(a, resolve_top=resolve_top)
        self.level = 0
        self.open = None
        self.raised = []
        self.state_path = Path(state_path) if state_path else None
        self._load()

    def _load(self):
        if not self.state_path or not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            return
        if isinstance(data, dict):
            lvl = data.get("level", 0)
            if isinstance(lvl, int) and 0 <= lvl < len(self.steps):
                self.level = lvl
            self.open = data.get("open")
            raw_raised = data.get("raised") or []
            self.raised = [tuple(item) for item in raw_raised if isinstance(item, list) and len(item) == 2]

    def save(self):
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"level": self.level, "open": self.open,
                                       "raised": [list(item) for item in self.raised]}))
            os.replace(tmp, self.state_path)
        except OSError:
            pass

    def args(self):
        """Request arguments for the active step without leaking base extra_body across models."""
        step = self.steps[self.level]
        other = step["model"] != self.a.model
        return argparse.Namespace(**{
            **vars(self.a),
            "effort": step["effort"],
            "model": step["model"],
            "extra_body": dict(step["extra_body"]),
            "other_model": other,
        })

    def said(self):
        """Audit metadata recorded on each assistant turn."""
        step = self.steps[self.level]
        return {"effort": step["effort"], "model": step["model"], "level": self.level}

    def _tail_errors(self, messages):
        failed = 0
        for m in reversed(messages):
            if m["role"] == "tool":
                if not _json(m.get("content")).get("error"):
                    break
                failed += 1
            elif m["role"] == "user":
                content = m.get("content")
                if isinstance(content, str) and "Think this step over before you act:" in content:
                    break
                if isinstance(content, list) and any(
                        isinstance(p, dict) and "Think this step over before you act:" in (p.get("text") or "")
                        for p in content):
                    break
        return failed

    def pre_doubt(self, s, messages):
        """Check before calling the model whether consecutive errors already warrant escalating."""
        if self.level + 1 >= len(self.steps):
            return None
        failed = self._tail_errors(messages)
        if failed >= ERRORS:
            found = ("errors", f"the last {failed} calls failed")
            if (found[0], self.level) not in self.raised:
                return found
        return None

    def doubt(self, s, messages, calls):
        """(key, reason) for a reply about to run `calls`, or None. Raised at most once per (key, level)."""
        if self.level + 1 >= len(self.steps):
            return None
        takes = getattr(getattr(s, "video", None), "takes", None)
        made = [takes.read(n) for n in takes.names()] if takes else []
        found = None
        if not calls:
            found = ("no call", "your last reply called no tool")
        for call in calls:
            name, args = call["function"]["name"], _json(call["function"].get("arguments"))
            if name == "edit_subject":
                if _malformed_edit_args(args):
                    continue
                parent = _norm_parent(args.get("on"))
                query = _str(args.get("query")).casefold()
                action = args.get("action")
                same = []
                for t in made:
                    if not _take_matches_parent(t, parent):
                        continue
                    t_query = _str(t.get("query")).casefold()
                    if t_query and query:
                        if t_query == query:
                            same.append(t)
                    elif action in (None, t.get("action")):
                        same.append(t)
                if len(same) >= AGAIN:
                    found = (_edit_key(args),
                             f"{len(same)} takes of this edit ({_str(args.get('query')) or action or 'subject'}) were made "
                             "and you are about to make another")
            elif name == "finish":
                final = args.get("final_run")
                last = next((t for t in made if _matches_take(t, final)), None)
                if last:
                    look = last.get("look") or {}
                    if look.get("met") is False:
                        found = ("finish " + last["take"],
                                 f"you are about to deliver {last['take']}, and the local check found a fault in it")
        return found if found and (found[0], self.level) not in self.raised else None

    def up(self, s, found, left=""):
        """Advance one step and return the structured reconsideration prompt."""
        self.raised.append((found[0], self.level))
        self.level, self.open = self.level + 1, found[0]
        self.save()
        takes = getattr(getattr(s, "video", None), "takes", None)
        rows = ""
        for name in takes.names() if takes else ():
            t = takes.read(name)
            look = t.get("look") or {}
            how = {k: v for k, v in (t.get("how") or {}).items() if k != "tries"}
            verdict = ("local check passed (shape/time unverified)" if look.get("met") is True else
                       "a fault" if look.get("met") is False else "not asked")
            if look.get("caution"):
                verdict += f" ({look['caution']})"
            rows += (f"- {name}: {t['action']}"
                     f"{' ' + t['query'] if t.get('query') else ''}"
                     f"{' on ' + t['on'] if t.get('on') else ''}, "
                     f"{t.get('way') or 'default way'}"
                     f"{', how ' + json.dumps(how) if how else ''}; local check: {verdict}\n")
        return NOTE.format(why=found[1], takes=rows, left=left)

    def _executed_tool(self, name, args, res, info):
        """Actual executed harness/operator name, or None for read-only schema/handle/card lookups."""
        if info is not None:
            return info.get("invoked") if name == "tool_call" else name
        if name != "tool_call":
            return name
        if args.get("args") is None or res.get("executed") is False:
            return None
        return args.get("name") if isinstance(args.get("name"), str) and args["name"] else None

    def _is_preview(self, name, args, res, info):
        if info is not None and info.get("preview"):
            return True
        if res.get("dry_run") is True or res.get("executed") is False or args.get("dry_run") is True:
            return True
        nested = args.get("args")
        if name == "tool_call" and isinstance(nested, dict) and nested.get("dry_run") is True:
            return True
        if name == "tool_call" and args.get("recipe") and args.get("dry_run") is not False and "prepared" in res:
            return True
        return False

    def _take_met(self, res, s):
        """Internal take evidence (takes/<take>.json look.met) instead of actor-facing look.finds text."""
        takes = getattr(getattr(s, "video", None), "takes", None)
        take_name = res.get("take")
        if takes is not None and isinstance(take_name, str) and take_name in takes.names():
            saved = takes.read(take_name)
            return (saved.get("look") or {}).get("met") is True
        if s is None:
            return (res.get("look") or {}).get("met") is True
        return False

    def settle(self, calls, results, s=None, meta=None):
        """Return to level 0 once the open escalation condition is resolved by progress, executed recovery, or finish."""
        if not self.level:
            return
        infos = meta if meta is not None else [None] * len(calls)
        for call, text, info in zip(calls, results, infos):
            name, args = call["function"]["name"], _json(call["function"].get("arguments"))
            res = _json(text)
            if res.get("error"):
                continue
            if self.open in ("errors", "no call") or name == "finish":
                self.level, self.open = 0, None
                self.save()
                return
            if isinstance(self.open, str) and self.open.startswith(("again ", "finish ")):
                if self._is_preview(name, args, res, info):
                    continue
                actual = self._executed_tool(name, args, res, info)
                if actual == "edit_subject":
                    if _malformed_edit_args(args):
                        continue
                    if _edit_key(args) != self.open or self._take_met(res, s):
                        self.level, self.open = 0, None
                        self.save()
                        return
                elif actual in _RAW_RECOVERY:
                    self.level, self.open = 0, None
                    self.save()
                    return
