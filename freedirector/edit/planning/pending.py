# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Calls that wait for the caller's decision. Where the caller decides (the grounding and the rewording of an edit
in words where it judges, the knobs of a retry with no next try), an action returns a Pending instead of a Run,
listed in the session's waiting calls; resolve goes on with the decision. Inside another action's call such a stop
is that call's EditError, a try it cannot make."""
import contextvars
import dataclasses
import functools
import inspect

from freedirector.edit.execution import session
from freedirector.edit.operations.primitives import partial
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Grounded, Pending


class _Waits(EditError):
    """A stop for the caller's decision (waits: "grounding", "rewording" or "knobs"), with what it waits on."""
    def __init__(self, waits, question, value, edit=None):
        super().__init__(question)
        self.waits, self.value, self.edit = waits, value, edit


_LEFT = contextvars.ContextVar("freedirector_action_left", default=None)   # inside an action's call: the shots its edits
                                                                       # in words left unedited (_aimed)


def _waits(action):
    """An action whose stop for the caller's decision returns a Pending, listed in the session's waiting calls; inside
    another action's call (a look's walk, a refill's retry) the stop is that call's EditError, a try it cannot make.
    The Run it returns is not met when its edits in words left shots unedited (partial); the calls inside it (its own
    tries, a refill, a look's walk) go by their checks."""
    @functools.wraps(action)
    def call(*args, **kwargs):
        if _LEFT.get() is not None:
            return action(*args, **kwargs)
        left = []
        token = _LEFT.set(left)
        try:
            out = action(*args, **kwargs)
        except _Waits as w:
            pending = Pending(action.__name__, w.waits, str(w), w.value, w.edit, (call, args, kwargs))
            session.current().waiting.append(pending)
            return pending
        finally:
            _LEFT.reset(token)
        return partial(out, left)
    return call


def resolve(pending, decision=None, **knobs):
    """Go on with a call that waits for your decision (a Pending): the call made again with it.

    Args:
        pending: the Pending a call returned.
        decision: its grounding's, a Grounded of the call's video with no decision open (default Qwen3-VL's answer,
            pending.value), aimed at in place of the words (its shots and points the Grounded's); its rewording's, the
            prompt: pairs {old: new}, a decided Reworded or a str (default Qwen3-VL's pairs as they are).
        knobs: a retry's, the knobs to try again with.

    Returns:
        What the call returns: a Run, a Preview, or the next Pending (its grounding decided, its rewording waits). A
        Pending resolves once, in a later session too; one whose call fails waits on for another decision.

    Example:
        >>> p = take.remove(words="the bystander on the right")
        >>> print(p)                         # Qwen3-VL's answer shot by shot, its finds shown after this code
        >>> p = p.resolve()                  # that answer taken: the prompt's rewording waits next
        >>> print(p)                         # the sentences about the bystander as its pairs reword them
        >>> run = p.resolve({"Three curious bystanders": "Two curious bystanders"})
    """
    if not isinstance(pending, Pending):
        raise EditError(f"resolve: give a Pending (a call that waits for your decision), not {type(pending).__name__}")
    if pending.resolved:
        made = getattr(pending.resolved[0], "id", None) or f"a {type(pending.resolved[0]).__name__}"
        raise EditError(f"resolve: {pending.action} has its {pending.waits} decided, its call made ({made}): a "
                        "Pending resolves once; go on from what it returned")
    call = pending.call
    if not (isinstance(call, tuple) and len(call) == 3 and callable(call[0]) and isinstance(call[1], tuple)
            and isinstance(call[2], dict)):
        raise EditError(f"resolve: give a Pending an action returned: this one ({pending.action}) holds no call to "
                        f"make again (the action, its args and its kwargs), but {call!r}")
    fn, args, kwargs = call
    if pending.waits == "knobs":
        if decision is not None or not knobs:
            raise EditError(f"resolve: {pending.action} waits for knobs: give them by name (.resolve(grow=2))")
        kwargs = {**kwargs, **knobs}
        try:
            inspect.signature(fn).bind(*args, **kwargs)
        except TypeError as e:
            raise EditError(f"resolve: {pending.action} waits for its knobs by name, not for its call's own "
                            f"arguments again: {e}") from None
    else:
        if knobs:
            raise EditError(f"resolve: {pending.action} waits for its {pending.waits}: .resolve() takes Qwen3-VL's "
                            "answer, .resolve(decision) yours, no knobs")
        signature = inspect.signature(fn)
        params, bound = signature.parameters, signature.bind(*args, **kwargs)
        given = bound.arguments
        if pending.waits == "rewording":
            given["prompt"] = pending.value.accept() if decision is None else decision
        else:
            g = pending.value if decision is None else decision
            if not isinstance(g, Grounded):
                raise EditError(f"resolve: {pending.action}'s grounding is decided by a Grounded (ground), not "
                                f"{type(g).__name__}")
            if "edits" in params:
                given["edits"] = [_given(e, g) if e.name == pending.edit else e for e in given["edits"]]
            else:
                given.update({k: None for k in ("words", "kind", "when", "shots") if k in params})
                given["on" if "on" in params else "what"] = g
        args, kwargs = bound.args, bound.kwargs
    out = fn(*args, **kwargs)
    pending.resolved.append(out)
    s = session.current()
    s.waiting[:] = [p for p in s.waiting if p is not pending]
    return out


def _given(edit, g):
    """A batch's edit in words given its object grounded: the Grounded in place of its words and seconds."""
    kept = {k: v for k, v in edit.request.items() if k not in ("words", "shots")}
    return dataclasses.replace(edit, request={**kept, "query": g, "time": None})


def _no_try(run, said):
    """A retry given no knobs of a run with no next try (passed, or its recipe's tries made): it waits for yours, and
    names the level below for what its recipe does not reach."""
    return _Waits("knobs", f"retry: {said}; nothing rendered: .resolve(knob=value) tries it again with yours; or a "
                  "level down: fix(run, box, when) for a leftover, redraw(take, region, when) for a region no recipe "
                  "makes", run)
