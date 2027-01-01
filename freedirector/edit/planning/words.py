# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The edit's prompt: the take's own prompt with only the edited words changed, by your pairs (reword) or by Qwen3-VL's
read beside the prompt's sentences about the edited subject (reword_edit)."""
import re

from freedirector.edit.execution import session
from freedirector.edit.execution.calls import call
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Grounded, Reworded, Shot, Video

SHOT_MARK = re.compile(r"\[Shot (\d+)\]")


def _shot_text(text, number):
    """(start, end) of shot `number`'s text in the prompt: from its [Shot n] mark to the next mark or the end."""
    marks = list(SHOT_MARK.finditer(text))
    for i, m in enumerate(marks):
        if int(m.group(1)) == number:
            return m.start(), marks[i + 1].start() if i + 1 < len(marks) else len(text)
    raise EditError(f"reword: the prompt has no [Shot {number}]")


def reword(text, changes, shot=None):
    """The prompt with only the edited words changed: each old phrase replaced by its new one.

    Args:
        text: the take's prompt (take.prompt).
        changes: {old phrase: new phrase}; each old phrase must appear exactly once (in the shot's text, with shot),
            and the new one may be "" to cut it.
        shot: a Shot or its number: change only that shot's text ([Shot n] to the next shot), where a phrase that
            the prompt says in several shots appears once.

    Returns:
        The new prompt, every other word kept.

    Example:
        >>> prompt = reword(take.prompt, {"Three curious bystanders": "Two curious bystanders"}, shot=2)
        >>> prompt = reword(prompt, {"Three curious bystanders": "Two curious bystanders"}, shot=1)   # said twice
        >>> prompt = reword(take.prompt, {"along the center line": "along the right side of the road"}, shot=2)
    """
    lo, hi = _shot_text(text, shot.number if isinstance(shot, Shot) else shot) if shot is not None else (0, len(text))
    part = text[lo:hi]
    where = f"shot {shot.number if isinstance(shot, Shot) else shot}'s text" if shot is not None else "the prompt"
    for old in changes:
        n = part.count(old)
        if n != 1:
            raise EditError(f"reword: {old!r} appears {n} times in {where}; give a phrase that appears once"
                            + ("" if shot is not None or n == 0 else ", or the shot (shot=n)"))
    for old, new in changes.items():
        part = part.replace(old, new)
    return text[:lo] + part + text[hi:]


def reword_edit(video, change, about=None, judge=None):
    """The take's prompt reworded for an edit in words, to read before anything renders: Qwen3-VL names the phrases
    that must change and their replacements (a pair kept only when its old phrase is words of the prompt, and changed
    wherever it occurs, its small changes too), and beside them come the prompt's sentences that name the edited
    subject or what it wears or carries, as the take says them and as the pairs reword them. Qwen3-VL misses clauses
    it does not connect to the edit: with
    judge="agent" you read them and decide.

    Args:
        video: a Take, a Run or a job id: its prompt is reworded.
        change: the edit in words ("the chef in the white apron becomes a giant teddy bear").
        about: the edited subject: its words or a Grounded, or a list of them, then what it wears or carries
            (["the chef in the white apron", "ladle"]); its sentences are found by those words and by the take's own
            words for it, asked of Qwen3-VL (default none: only the sentences a pair changes).
        judge: who decides the rewording: "qwen3-vl" (its pairs as they are), or "agent" (you, by reading the
            clauses). Default the session's: "agent" where a model writes the code, else "qwen3-vl".

    Returns:
        Reworded: .prompt, .pairs, .refused, .clauses; print() shows them; with judge="agent" .pending, .accept()
        and .change({old: new}). An action in words takes a decided one as prompt=.

    Example:
        >>> w = reword_edit(take, "the chef in the white apron becomes a giant teddy bear", about="the chef in the "
        ...                 "white apron")
        >>> print(w)                    # a clause, as the pairs reword it: "A giant teddy bear wears a white apron"
        >>> w = w.change({"wears a white apron and a tall hat": "has soft brown fur"})
        >>> run = replace(take, words="the chef in the white apron", into="a giant teddy bear", shape="new", prompt=w)
    """
    judge = judge or session.current().judge or "qwen3-vl"
    if judge not in ("qwen3-vl", "agent"):
        raise EditError(f"reword_edit: judge is \"qwen3-vl\" or \"agent\", not {judge!r}")
    if not isinstance(video, Video):
        from freedirector.edit.operations.see import open_take
        video = open_take(video)
    things = about if isinstance(about, (list, tuple)) else [about] if about else []
    about = [t.words if isinstance(t, Grounded) else t for t in things]
    res = call("reword_edit", {"video": video.id, "prompt": video.prompt, "change": change,
                               **({"about": about} if about else {})})
    return Reworded(change, video.prompt, res["prompt"], tuple(map(tuple, res["pairs"])),
                    tuple(map(tuple, res["refused"])), tuple(res.get("names", ())), judge == "qwen3-vl", video.id)
