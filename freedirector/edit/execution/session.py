# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""What a session watches while an agent's code runs: its rules (a render cap, a plan before the first render, dry
runs only, who judges what ground finds), the renders the code made, the images it showed, the clips it wrote and the
calls it left waiting for its decision. The executor opens a session around each run of code
(`with opened(...) as s:`) and reads it back; a person's script outside one gets a session of its own with no rules.
The current session lives in a context variable, so tests and nested runs never share one."""
import contextlib
import contextvars
from dataclasses import dataclass, field


class EditError(Exception):
    """A request the editing API refuses, with what to do instead."""


class GroundingError(EditError):
    """Grounding failed to pick or confirm the target; carries structured cause separately from Python-only advice."""

    def __init__(self, cause, *, words, query, shots=(), ambiguous=False, advice=""):
        self.cause = cause
        self.words = words
        self.query = query
        self.shots = tuple(shots)
        self.ambiguous = ambiguous
        self.advice = advice
        super().__init__(cause + advice)


@dataclass
class Session:
    max_renders: int = 0            # 0: no cap
    needs_plan: bool = False        # a render waits for the plan (freedirector agent's plan tool)
    dry_run: bool = False           # every render is a dry run (a session with no worker, a planning session)
    program: str = None             # the program a resident server traces the calls into (calls.py)
    runner: object = None           # runs each harness call instead of calls.py: runner(name, args, dry_run) -> result
    judge: str = None               # who picks what ground finds, unless the code says: "agent" (its model), Qwen3-VL
    renders: list = field(default_factory=list)
    images: list = field(default_factory=list)
    made: list = field(default_factory=list)      # the clips the code wrote (write_video): a final run finish takes
    calls: list = field(default_factory=list)     # every harness call the code made, dry runs too
    waiting: list = field(default_factory=list)   # the calls left waiting for the code's decision (Pending values)
    defer_look: bool = field(default=False, kw_only=True)  # internal: edit_subject defers restyle_by_repair look until finish_edit
    autonomous: bool = field(default=False, kw_only=True)  # the editor chooses visual checks

    def may_render(self, n=1):
        """Refuse a render the rules do not allow: before the plan, or past the cap (n: the renders it makes)."""
        if self.dry_run:
            return
        if self.needs_plan:
            raise EditError("write your plan first (the plan tool): the steps you will take, each with what it must "
                            "show, then render")
        left = self.max_renders - len(self.renders)
        if self.max_renders and n > left:
            raise EditError(f"this session's {self.max_renders} renders are spent ({', '.join(self.renders)}): "
                            "report with finish" if left <= 0 else
                            f"this call makes {n} renders and the session has {left} left")

    def rendered(self, job):
        if job and job not in self.renders:
            self.renders.append(job)

    def show(self, path):
        self.images.append(path)


_current = contextvars.ContextVar("freedirector_session", default=None)


def current():
    """The session of this context: the one opened round it, else one of its own with no rules."""
    s = _current.get()
    if s is None:
        s = Session()
        _current.set(s)
    return s


@contextlib.contextmanager
def opened(**rules):
    """A session with these rules (Session's fields) for the block, then the one before it again."""
    s = Session(**rules)
    token = _current.set(s)
    try:
        yield s
    finally:
        _current.reset(token)
