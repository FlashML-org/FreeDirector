# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A call's own tries. Asked for more than one (tries=), an action takes its recipe's next tries while its check
fails, within the session's render cap, and keeps the best when none passes both its look and its motion."""
import dataclasses

from freedirector.edit.execution import session
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Run
from freedirector.harness import ToolError
from freedirector.harness.rendering import kinds, ladders
from freedirector.harness.verification import verify


SEARCH_MOTION = False   # whether a call's own tries (tries=) go on past a look held without its object's motion: off,
                        # that try is the caller's


def _tries(action, tries):
    """Refused unless tries, how many tries a call makes itself (the first included), is an int of 1 or more."""
    if isinstance(tries, bool) or not isinstance(tries, int) or tries < 1:
        raise EditError(f"{action}: tries is how many tries the call makes itself, the first included: an int of 1 "
                        f"or more, not {tries!r}")


def _tried(run, notes, tries):
    """A call's own tries, asked for by tries above 1: its recipe's next tries taken (retry) while its check fails, up
    to `tries` runs in all and never past the session's render cap, each said in the run's warnings after the first
    render's notes. A new look that did not take goes on to its recipe's stronger tries; one that took
    without its object's motion comes back with its next try (a later entry) for the caller, the motion check a
    verifier; when none passes
    both, the best of them comes back (_best), said with each try's numbers, with the last's next try (the best's own
    may be one already made). A try that cannot be made leaves the last run, said why."""
    from freedirector.edit.planning.actions import retry     # not at the top: retry renders again through these tries
    tried, runs = [], [run]
    while (run.met is False and run.next_try and len(runs) < tries
           and (SEARCH_MOTION or not kinds.motion_lost(run.checks))):
        how = f"with {run.next_try['knobs']}"
        if not _room(1):
            tried.append(f"{run.id}: not tried again {how}: the session's renders are spent")
            break
        try:
            again = retry(run)
        except (ToolError, EditError) as err:
            tried.append(f"{run.id}: not tried again {how}: {err}")
            break
        tried.append(f"{run.id}: {run.next_try['for']}; tried again {how} in {again.id}")
        run = again
        runs.append(run)
    if run.met is False and len(runs) > 1 and any({"motion", "look"} & set(r.checks) for r in runs):
        best, said = _best(runs)
        run = dataclasses.replace(best, next_try=run.next_try)
        tried.append(said)
    return _kept(run, runs, notes + tuple(tried))


def _left(most):
    """How many of `most` renders the session's cap leaves room for."""
    s = session.current()
    return min(most, max(s.max_renders - len(s.renders), 0)) if s.max_renders else most


def _room(renders):
    """Whether the session's render cap leaves room for a try that makes this many renders."""
    return _left(renders) == renders


def _kept(run, runs, said):
    """The run a call's own tries kept, its warnings saying them (said) and, when they made more than one, every run
    they made in run.tries."""
    made = {"tries": tuple({"id": r.id, "knobs": dict(r.knobs), "met": r.met} for r in runs)} if len(runs) > 1 else {}
    return dataclasses.replace(run, warnings=tuple(dict.fromkeys(tuple(run.warnings) + tuple(said))), **made)


def _yes(check):
    """At how many of a look check's times both questions (the frame alone, beside the take's) said yes, of how many."""
    p, q = check.get("p_yes") or [], check.get("p_pair") or check.get("p_yes") or []
    return sum(a >= verify.LOOK_P and b >= verify.LOOK_P for a, b in zip(p, q)), len(p)


def _numbers(run):
    """A run's look and motion in words: "f4: look yes at 2 of 3 times, its outline followed the take's in 71% of the
    frames (motion holds at 90%)"."""
    c = run.checks or {}
    if c.get("look"):
        return f"{run.id}: its look scores {c['look']['score']} ({c['look']['p']})"
    both, n = _yes(c)
    look = (f"look yes at {both} of {n} times" if n else
            "look held" if c.get("look_met", c.get("met")) else "look not taken")
    motion = c.get("motion") or {}
    kept = (f", {kinds.followed(motion)} (motion holds at {verify.KEPT_AT_LEAST:.0%})" if "kept" in motion else
            f", motion {motion['why']}" if motion.get("why") else "")
    return f"{run.id}: {look}{kept}"


def _best(runs):
    """When no try passed both its look and its motion: for runs checked by check_change (checks['look']), select via
    ladders.better (respecting met, fewest defects, then clear score advantage); otherwise pick the run whose look held
    with its object's motion best followed, or closest look then motion."""
    if any((r.checks or {}).get("look") for r in runs):
        best = runs[0]
        for r in runs[1:]:
            if ladders.better((best.checks or {}).get("look") or {}, (r.checks or {}).get("look") or {}) is not ((best.checks or {}).get("look") or {}):
                best = r
        return best, (f"no try passed both its look and its motion: kept {best.id}, the best of them ("
                      + "; ".join(_numbers(r) for r in runs) + ")")

    def score(run):
        c = run.checks or {}
        both = _yes(c)[0]
        kept = (c.get("motion") or {}).get("kept") or 0
        held = bool(c.get("look_met", c.get("met")))
        return (held, kept, both) if held else (held, both, kept)
    best = max(reversed(runs), key=score)                  # on a tie the later, stronger try
    return best, (f"no try passed both its look and its motion: kept {best.id}, the best of them ("
                  + "; ".join(_numbers(r) for r in runs) + ")")


def _drafted(run, tries):
    """A restyle_by_draft in words, given tries above 1: tried again at its next start (retry) while its check fails
    (its motion lost only with SEARCH_MOTION), never at a start tried before, up to `tries` runs in all and never past
    the session's render cap; the first passing both its look and its motion is kept, else the best of them (_best)
    with the last's next start if none tried it, each try said in its warnings and kept in run.tries."""
    from freedirector.edit.planning.actions import retry     # not at the top: retry renders again through these tries
    tried, runs = [], [run]
    while (isinstance(run, Run) and run.met is False and run.next_try and len(runs) < tries
           and (SEARCH_MOTION or not kinds.motion_lost(run.checks))):
        start = run.next_try["knobs"]["start"]
        if start in [r.knobs["start"] for r in runs]:
            break
        if not _room(1):
            tried.append(f"{run.id}: not tried again from step {start}: the session's renders are spent")
            break
        try:
            again = retry(run)
        except (ToolError, EditError) as err:
            tried.append(f"{run.id}: not tried again from step {start}: {err}")
            break
        tried.append(f"{run.id}: {run.next_try['for']}; tried again from step {start} in {again.id}")
        run = again
        runs.append(run)
    if len(runs) > 1 and run.met is False:
        best, said = _best(runs)
        left = run.next_try and run.next_try["knobs"]["start"] not in [r.knobs["start"] for r in runs]
        run = dataclasses.replace(best, next_try=run.next_try if left else None)
        tried.append(said)
    return _kept(run, runs, tried)
