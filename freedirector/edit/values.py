# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The values the editing API hands an agent's code, all immutable: a video (a take or a run, one interface), its
shots, the boxes find saw, and a run's record of how it was made. Positions are fractions of the frame (x from the
left, y from the top) and times are seconds. A value's methods call the API's function of the same name with the
value first, so code may write take.find(...) or find(take, ...)."""
import json
from dataclasses import dataclass, field, replace

from freedirector.edit.execution.session import EditError

PICK = ("Which of the {k} boxes numbered on shot {n}'s sheets (a frame each) is {words}? .pick(its number, shot={n}) "
        "(a list of numbers for words naming several), or .reject(shot={n}) if none is")
CHECK = ("Is the green box {words} on each of these frames of shot {n}, where it was picked and along its track? "
         ".confirm(shot={n}); if not, .reject(shot={n}) or .pick(another number, shot={n})")
DECIDE = ("Does each clause, as the pairs reword it, say the edited subject as the edit makes it (its look, what it "
          "wears or carries, its number, its place) and nothing of what it was? .accept() if so; else .change({old: "
          "new}) changes, adds or drops pairs (each old phrase words of the prompt, changed wherever it occurs; \"\" "
          "cuts the words, None drops a pair), or give the action your own prompt as a str")


@dataclass(frozen=True)
class Shot:
    """One shot of a video: its number (1 is the first), its first and last second, and the prompt's text for it."""
    number: int
    start: float
    end: float
    text: str = ""

    @property
    def span(self):
        """[start, end], the form an action's `when` takes."""
        return [self.start, self.end]

    def contains(self, t):
        return self.start <= t <= self.end

    def times(self, n=3):
        """n times spread inside the shot: for 3, a quarter, a half and three quarters into it."""
        return [round(self.start + (self.end - self.start) * k / (n + 1), 3) for k in range(1, n + 1)]


@dataclass(frozen=True)
class Video:
    """What a take and a run share: the job id, the prompt it was made under, its shots, length, size and frame
    rate. The methods are the API's functions with this video first."""
    id: str
    prompt: str
    shots: tuple
    seconds: float
    width: int
    height: int
    fps: int = 24

    def shot(self, number):
        """Shot `number` (1 is the first)."""
        for s in self.shots:
            if s.number == number:
                return s
        raise ValueError(f"{self.id} has shots 1-{len(self.shots)}, not {number}")

    def shot_at(self, t):
        """The shot holding second t."""
        return min(self.shots, key=lambda s: 0 if s.contains(t) else min(abs(t - s.start), abs(t - s.end)))

    def find(self, query, when=None, **options):
        from freedirector.edit.operations.see import find
        return find(self, query, when, **options)

    def ground(self, words, when=None, **options):
        from freedirector.edit.operations.see import ground
        return ground(self, words, when, **options)

    def show(self, times=None, **options):
        from freedirector.edit.operations.see import show
        return show(self, times, **options)

    def ask(self, question, **options):
        from freedirector.edit.operations.see import ask
        return ask(self, question, **options)

    def reword(self, changes, shot=None):
        from freedirector.edit.planning.words import reword
        return reword(self.prompt, changes, shot=shot)

    def reword_edit(self, change, about=None, **options):
        from freedirector.edit.planning.words import reword_edit
        return reword_edit(self, change, about, **options)

    def remove(self, what=None, at=None, **options):
        from freedirector.edit.planning.actions import remove
        return remove(self, what, at, **options)

    def move(self, what=None, dx=None, when=None, **options):
        from freedirector.edit.planning.actions import move
        return move(self, what, dx, when, **options)

    def mirror(self, what=None, when=None, **options):
        from freedirector.edit.planning.actions import mirror
        return mirror(self, what, when, **options)

    def count(self, what, when, **options):
        from freedirector.edit.planning.actions import count
        return count(self, what, when, **options)

    def duplicate(self, what=None, dx=None, when=None, **options):
        from freedirector.edit.planning.actions import duplicate
        return duplicate(self, what, dx, when, **options)

    def replace(self, what=None, into=None, when=None, **options):
        from freedirector.edit.planning.actions import replace
        return replace(self, what, into, when, **options)

    def restyle(self, what=None, into=None, when=None, prompt=None, **options):
        from freedirector.edit.planning.actions import restyle
        return restyle(self, what, into, when, prompt, **options)

    def recolor(self, what=None, into=None, when=None, **options):
        from freedirector.edit.planning.actions import recolor
        return recolor(self, what, into, when, **options)

    def add_effect(self, on=None, effect=None, when=None, prompt=None, **options):
        from freedirector.edit.planning.actions import add_effect
        return add_effect(self, on, effect, when, prompt, **options)

    def redraw(self, region, when, **options):
        from freedirector.edit.operations.primitives import redraw
        return redraw(self, region, when, **options)

    def fix(self, region, when, **options):
        from freedirector.edit.operations.primitives import fix
        return fix(self, region, when, **options)

    def batch(self, edits, **options):
        from freedirector.edit.planning.actions import batch
        return batch(self, edits, **options)


@dataclass(frozen=True)
class Take(Video):
    """A take or an imported clip, as it is (outside: a clip from outside, open_video's: an action in words takes it
    out by the clip's own layers)."""
    outside: bool = False


@dataclass(frozen=True)
class Grounded:
    """An object named in words, found in a video shot by shot and checked before anything is edited (ground): the
    words, the detector's word used, whether they name several, and per shot the tool's record (found; each member's
    point, box, Qwen3-VL's yes and its confirmations along its track; the other boxes also called it; verified), with
    the warnings for what stays uncertain. An action takes it as what, in place of words=: take.remove(g) aims at
    its points (with when= or shots=, in those of its shots only, whole). Grounded by you (judge="agent"), a shot
    waits for you: g.pending lists each open decision (its shot's number, "pick" or "check", the question, the images
    to look at, a pick's numbered boxes); g.pick(number or Box, shot=n) picks the object among the shot's numbered
    boxes (a list for several) and shows its track's frames; g.confirm(shot=n) says those frames show it,
    g.reject(shot=n) leaves the shot out (unedited: the edit's run not met). Each returns a new Grounded, and an
    action refuses one with decisions open."""
    words: str
    query: str
    group: bool
    shots: tuple
    warnings: tuple = ()
    context: str = None                 # the take's own words for the object, when its prompt says them
    video: str = None                   # the job it was grounded in

    @property
    def at(self):
        """The points of every shot it is found in, one per member: what an action's `at` takes."""
        return [m["point"] for s in self.shots if s["found"] for m in s["members"]]

    @property
    def when(self):
        """The shots [t0, t1] it is found in."""
        return [s["shot"] for s in self.shots if s["found"]]

    @property
    def verified(self):
        """Found, and confirmed along its track in every shot it is found in."""
        return bool(self.when) and all(s["verified"] for s in self.shots if s["found"])

    @property
    def ambiguous(self):
        """In some shot the words fit more than one box and neither their place nor Qwen3-VL's choice settled it."""
        return any(s["ambiguous"] for s in self.shots if s["found"])

    @property
    def pending(self):
        """The decisions still yours (judge "agent"), one per shot: {"shot": its number, "decide": "pick" (a box
        among the numbered ones) or "check" (the pick along its track), "question", "images" (the numbered sheets, or
        the pick and its track's frames), "boxes" (a pick's: Box values in the sheets' order)}; empty when every
        shot is decided."""
        out = []
        for s in self.shots:
            if "candidates" not in s or not s["found"] or s["verified"]:
                continue
            n = s["number"]
            if s["members"]:
                track = [p for m in s["members"] for p in [m["image"], *(c["image"] for c in m["confirm"])]]
                out.append({"shot": n, "decide": "check", "question": CHECK.format(words=self.words, n=n),
                            "images": track})
            else:
                out.append({"shot": n, "decide": "pick", "question": PICK.format(k=len(s["candidates"]), n=n,
                                                                                 words=self.words),
                            "images": list(s["sheets"]), "boxes": tuple(Box(*c["box"], None, c["point"][2])
                                                                   for c in s["candidates"])})
        return out

    def pick(self, box, shot=None):
        """Pick the object yourself in a shot (judge "agent"): the box you chose, followed through the shot; its
        track's frames are shown (the box drawn where you picked it and at two other times) to confirm or reject.

        Args:
            box: its number on the shot's sheets (from the left, sheet after sheet), a Box seen in that shot (one of
                pending's boxes, or find's), or a list of them for words naming several.
            shot: the shot's number or Shot (default the one shot with a pick open).

        Returns:
            Grounded, that shot's check open.

        Example:
            >>> g = take.ground("the orange traffic cone", judge="agent")      # each shot's boxes, numbered
            >>> g = g.pick(2, shot=1)                                          # its track's frames, shown
        """
        from freedirector.edit.execution import session
        from freedirector.edit.operations.see import followed
        s = self._open(shot, "pick")
        chosen = list(box) if isinstance(box, (list, tuple)) else [box]
        if len(chosen) != 1 and not self.group:
            raise EditError(f"pick: {self.words!r} names one object, so pick one box (several: ground with group=True)")
        points = [self._point(s, b) for b in chosen]
        if not points or len({tuple(p) for p in points}) < len(points):
            raise EditError(f"pick: give each box once, at least one, not {box!r}")
        picked = followed(self.video, self.words, self.query, s.get("observed_shot") or s["shot"], points)
        if "observed_shot" in s:
            picked = {**picked, "shot": s["shot"], "observed_shot": s["observed_shot"]}
        for m in picked["members"]:
            for path in [m["image"], *(c["image"] for c in m["confirm"])]:
                session.current().show(path)
        return self._with(s, {**{k: v for k, v in s.items() if k != "rejected"}, **picked})

    def confirm(self, shot=None):
        """Say the picked box is the object in each of its track's frames (judge "agent"): the shot is decided, its
        points an action's.

        Args:
            shot: the shot's number or Shot (default the one shot with a check open).

        Returns:
            Grounded, that shot verified.
        """
        s = self._open(shot, "confirm")
        return self._with(s, {**s, "verified": True})

    def reject(self, shot=None):
        """Say the object is not in a shot as offered (judge "agent"): none of its numbered boxes is it, or its pick's
        track became another object. The shot is left out of the edit, whose run is then not met (run.unedited names
        it); pick in it again to choose another box, or ground with when= the shots it is in.

        Args:
            shot: the shot's number or Shot (default the one shot with a decision open).

        Returns:
            Grounded, that shot left out.
        """
        s = self._open(shot, "reject")
        return self._with(s, {**s, "found": False, "members": [], "verified": False, "rejected": True})

    def _open(self, shot, verb):
        """The record of the shot `verb` decides: `shot`'s (a number or a Shot), else the one shot open to it."""
        mine = [s for s in self.shots if "number" in s]
        if not mine:
            raise EditError(f"{verb}: Qwen3-VL grounded {self.words!r}: ground it with judge=\"agent\" to pick and "
                            "check it yourself")
        if shot is None:
            open_ = [d["shot"] for d in self.pending if verb == "reject" or d["decide"] == {"pick": "pick",
                                                                                              "confirm": "check"}[verb]]
            if len(open_) != 1:
                raise EditError(f"{verb}: say which shot (shot=n): " +
                                (f"shots {open_} are open" if open_ else f"no shot is open to {verb}"))
            shot = open_[0]
        n = shot.number if isinstance(shot, Shot) else shot
        s = next((s for s in mine if s["number"] == n), None)
        if s is None:
            raise EditError(f"{verb}: {self.words!r} was looked for in the shots {[s['number'] for s in mine]}, "
                            f"not {n}")
        if verb == "confirm" and not s["members"]:
            raise EditError(f"confirm: nothing is picked in shot {n}: pick first")
        return s

    def _point(self, record, box):
        """The point [x, y, t] of a box picked in a shot's record: its number on the sheets, or a Box in the shot."""
        n, k = record["number"], len(record.get("candidates", ()))
        if isinstance(box, Box):
            if not record["shot"][0] <= box.t <= record["shot"][1]:
                raise EditError(f"pick: the box seen at {box.t} s is not in shot {n} {record['shot']}")
            return box.point
        if isinstance(box, bool) or not isinstance(box, int) or not 1 <= box <= k:
            raise EditError(f"pick: shot {n}'s sheets number its boxes 1 to {k}, not {box!r}" if k else
                            f"pick: shot {n} has no numbered boxes: give a Box seen in it")
        return record["candidates"][box - 1]["point"]

    def _with(self, record, new):
        """This Grounded with a shot's record replaced by `new`, its warnings said again."""
        from freedirector.harness.targeting import grounding
        shots = tuple(new if s is record else s for s in self.shots)
        return replace(self, shots=shots, warnings=tuple(grounding.warnings({"words": self.words, "query": self.query,
                                                                            "shots": shots})))

    def show(self):
        """Show each object found, drawn on its frame, and the images of each decision still yours (pending): you
        see them after this code runs."""
        from freedirector.edit.execution import session
        found = [m["image"] for s in self.shots if s["found"] for m in s["members"]]
        for path in dict.fromkeys(found + [p for d in self.pending for p in d["images"]]):
            session.current().show(path)


@dataclass(frozen=True)
class Reworded:
    """A take's prompt reworded for an edit in words (reword_edit): the edit, the prompt it rewords (source) and the
    one it makes (prompt), the pairs [old, new] that make it (Qwen3-VL's, then yours), each old phrase words of the
    prompt and changed wherever it occurs, the pairs refused with why, and the clauses: the source's sentences that
    name the edited subject or what it wears or carries, or hold a pair's old phrase, each as the take says it and as
    the pairs reword it. print() shows them. Reworded by you (judge "agent"), it waits for your decision: .pending
    holds it, .accept() keeps the pairs, .change({old: new}) changes, adds or drops some; each returns a new Reworded.
    An action in words takes a decided one as prompt= and refuses one with its decision open."""
    edit: str                           # the edit in words
    source: str
    prompt: str
    pairs: tuple = ()
    refused: tuple = ()
    names: tuple = ()                   # the words its clauses are found by
    decided: bool = False
    video: str = None                   # the job whose prompt it rewords

    @property
    def clauses(self):
        """The source's sentences about the subject: [{"shot", "text", "reworded" (where the pairs change it)}]."""
        from freedirector.harness.targeting import rewording
        return rewording.clauses(self.source, self.names, self.pairs)

    @property
    def pending(self):
        """The decision still yours (judge "agent"): [{"decide": "prompt", "question", "clauses", "pairs",
        "refused", "prompt"}]; empty once accepted or changed."""
        if self.decided:
            return []
        return [{"decide": "prompt", "question": DECIDE, "clauses": self.clauses, "pairs": dict(self.pairs),
                 "refused": [list(r) for r in self.refused], "prompt": self.prompt}]

    def accept(self):
        """Keep the pairs as they are.

        Returns:
            Reworded, decided.
        """
        return replace(self, decided=True)

    def change(self, pairs):
        """Change, add or drop pairs: the pairs kept, then yours in order, applied to the source, each old phrase
        words of the prompt as the pairs before it leave it, changed wherever it occurs; as many as you give. A pair
        changed or dropped takes with it the small changes it made elsewhere ("Three curious bystanders" ->
        "Two curious bystanders" of "Three curious bystanders watch" -> "Two curious bystanders watch").

        Args:
            pairs: {old: new}: a pair of the same old phrase replaced (in another case, when it is the only such pair
                and, for a change, not words of the prompt as written), others added; new "" cuts the words, None
                drops the pair, a small change included.

        Returns:
            Reworded, decided, its prompt, clauses and refused pairs as the pairs now make them; refused when a pair
            of yours is not words of the prompt.

        Example:
            >>> w = w.change({"wears a white apron and a tall hat": "has soft brown fur", "the chef's ladle": None})
        """
        from freedirector.harness.targeting import rewording
        olds = [old for old, _ in self.pairs]

        def own(old, new):          # two pairs may differ only in case ("The woman", "the woman"): exact keys first
            same = [o for o in olds if o.lower() == old.lower()]
            if old in olds or len(same) != 1 or same[0] in pairs or (new is not None and old in self.source):
                return old
            return same[0]

        mine = {own(old, new): new for old, new in dict(pairs).items()}
        missing = [old for old, new in mine.items() if new is None and old not in olds]
        if missing:
            raise EditError(f"change: no pair changes {missing[0]!r} (its pairs change {olds})")
        gone = set(mine) | {s[0] for old, new in self.pairs if old in mine for s in rewording.spans(old, new)}
        kept = [[old, new] for old, new in self.pairs if old not in gone]
        new, applied, refused = rewording.apply(self.source, kept + [[o, n] for o, n in mine.items() if n is not None],
                                                most=None, skip=[old for old, new in mine.items() if new is None])
        yours = [r for r in refused if r[0].lower() in {old.lower() for old in mine}]
        if yours:
            raise EditError("change: " + "; ".join(f"{o!r} -> {n!r} is refused: {why}" for o, n, why in yours) +
                            " (each old phrase words of the prompt as the pairs before it leave it)")
        return replace(self, prompt=new, pairs=tuple(tuple(p) for p in applied),
                       refused=tuple(tuple(r) for r in refused), decided=True)

    def __str__(self):
        out = [f"the prompt reworded for {self.edit!r}" + ("" if self.decided else " (your decision is open)") + ":"]
        if self.clauses:
            out.append("  its sentences that name the subject or what it wears or carries "
                       "(-> as the pairs reword them):")
        for c in self.clauses:
            out.append(f"    shot {c['shot']}: {c['text']}" if c["shot"] else f"    {c['text']}")
            out += [f"      -> {c['reworded']}"] if "reworded" in c else []
        out.append(f"  pairs: {json.dumps(dict(self.pairs), ensure_ascii=False)}")
        out += [f"  refused: {old!r} -> {new!r} ({why})" for old, new, why in self.refused]
        out.append(f"  the prompt they make: {self.prompt}")
        return "\n".join(out)


@dataclass(frozen=True)
class Run(Video):
    """A render an action made: a video (the prompt it rendered under, its source's shots) with how it was made and
    what its check said. met is True or False (None: no check); checks has the numbers, per edit for a batch;
    next_try holds the knobs to try next and the failure they answer; tries, when the call made its own (tries=),
    each try's run in order (a replacement's first passes, refilled after the last); unedited, the shots an edit in
    words left as they were though its object was found there (not confirmed along its track, or its pick
    rejected), and the run is then not met, whatever its check says; a probe (stopped at a middle step) has its
    previews, and finish() makes its pass. retry() renders it again with the next try's knobs, or yours."""
    source: str = ""
    action: str = ""
    knobs: dict = field(default_factory=dict)
    met: object = None
    checks: dict = field(default_factory=dict)
    next_try: object = None
    warnings: tuple = ()
    probe: bool = False
    previews: tuple = ()
    edits: tuple = ()                                            # the edits it rendered (Edit values)
    tries: tuple = ()               # each try's run, when the call made its own tries: {"id", "knobs", "met"}
    unedited: tuple = ()            # the shots its edits in words left as they were: {"edit", "shot", "why"}
    call: dict = field(default_factory=dict, repr=False, compare=False)    # how it was made, for finish and retry

    def __str__(self):
        said = {True: "met", False: "not met", None: "no check"}[self.met]
        tried = f" (tries {', '.join(t['id'] for t in self.tries)})" if self.tries else ""
        left = f"; shots {sorted({u['shot'] for u in self.unedited})} left unedited" if self.unedited else ""
        return f"{self.action} {self.id}: {said}{tried}{left}" + (f"; next try {self.next_try}" if self.met is False
                                                                  and self.next_try else "")

    def retry(self, **knobs):
        from freedirector.edit.planning.actions import retry
        return retry(self, **knobs)

    def refill(self, **options):
        from freedirector.edit.operations.primitives import refill
        return refill(self, **options)

    def finish(self):
        from freedirector.edit.operations.primitives import finish
        return finish(self)

    def seams(self):
        from freedirector.edit.operations.see import seams
        return seams(self, self.source)

    def compare(self, original=None):
        from freedirector.edit.operations.see import compare
        return compare(original or self.source, self)


@dataclass(frozen=True)
class Preview:
    """What an edit would do, nothing rendered (an action with dry_run=True, which no render cap counts): each
    edit's mask ({"coverage": its share of the frame, "overlay": its picture, shown}), the harness's warnings, the
    shots its edits in words would leave unedited (its render's run is not met), and render() to make it as
    previewed."""
    action: str
    source: str
    masks: dict
    warnings: tuple = ()
    unedited: tuple = ()
    call: dict = field(default_factory=dict, repr=False, compare=False)

    settings: dict = field(default_factory=dict)

    def render(self):
        from freedirector.edit.operations.primitives import render
        return render(self)


@dataclass(frozen=True)
class Pending:
    """A call that waits for your decision, nothing rendered: what waits (waits: "grounding", "rewording" or
    "knobs"), what it says (print it: the evidence, what to decide and how to go on), what it waits on (value:
    Qwen3-VL's Grounded or Reworded, or the run a retry has no next try for) and the edit whose object it is (edit).
    Where you judge (judge "agent", the default where a model writes the code) an action in words returns one for its
    object's grounding, then one for the prompt's rewording; retry returns one for a run with no next try, given no
    knobs. Your code goes on, and its answer lists the calls left waiting. resolve() makes the call again with your
    decision: .resolve() takes Qwen3-VL's answer as it is, .resolve(g) your Grounded (picked and confirmed),
    .resolve(prompt) your rewording (pairs {old: new}, a decided Reworded or a str), .resolve(grow=2) the knobs to try
    again with; it returns what the call returns (a Run, a Preview, or the next Pending). It resolves once: a resolve
    whose call fails leaves it waiting for another decision."""
    action: str
    waits: str                          # "grounding", "rewording" or "knobs"
    question: str
    value: object = None
    edit: str = None
    call: tuple = field(default=(), repr=False, compare=False)     # (the action, its args, its kwargs), for resolve
    resolved: list = field(default_factory=list, init=False, repr=False, compare=False)   # what its call returned

    def __str__(self):
        return self.question

    def __getattr__(self, name):        # a Run's field asked of it
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(f"{self.action} waits for your decision on its {self.waits}, nothing rendered: a Pending "
                             f"has no {name}; print it, then .resolve()")

    def resolve(self, decision=None, **knobs):
        from freedirector.edit.planning.pending import resolve
        return resolve(self, decision, **knobs)


@dataclass(frozen=True)
class Box:
    """An object find saw in one frame: its corners (x0, y0 the top left, x1, y1 the bottom right), its score and
    the second it was seen at."""
    x0: float
    y0: float
    x1: float
    y1: float
    score: float
    t: float

    @property
    def center(self):
        return (round((self.x0 + self.x1) / 2, 4), round((self.y0 + self.y1) / 2, 4))

    @property
    def point(self):
        """[x, y, t]: a point on the object at its time, the form an action's `at` takes."""
        return [*self.center, self.t]

    @property
    def width(self):
        return round(self.x1 - self.x0, 4)

    @property
    def height(self):
        return round(self.y1 - self.y0, 4)

    @property
    def corners(self):
        """[x0, y0, x1, y1], the form a crop takes."""
        return [self.x0, self.y0, self.x1, self.y1]

    def grown(self, by):
        """The box grown by `by` (a fraction of the frame) on every side, kept inside the frame."""
        return Box(round(max(0.0, self.x0 - by), 4), round(max(0.0, self.y0 - by), 4),
                   round(min(1.0, self.x1 + by), 4), round(min(1.0, self.y1 + by), 4), self.score, self.t)

    def region(self, when=None):
        """The box as a Region (for fix and redraw), over `when` (a Shot or [t0, t1])."""
        from freedirector.edit.region import Region
        return Region.box(self, when)


def _numbers(values, n):
    return (isinstance(values, (list, tuple)) and len(values) == n
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values))


def span(when):
    """[t0, t1] of a Shot or of a pair of seconds (None stays None)."""
    if when is None:
        return None
    if isinstance(when, Shot):
        return when.span
    if not (_numbers(when, 2) and 0 <= when[0] < when[1]):
        raise EditError(f"seconds {when!r}: a Shot (take.shot(n)) or [t0, t1] with 0 <= t0 < t1")
    return [float(when[0]), float(when[1])]


def corners(box):
    """[x0, y0, x1, y1] of a Box or of the four numbers."""
    if isinstance(box, Box):
        return box.corners
    if not (_numbers(box, 4) and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise EditError(f"box {box!r}: [x0, y0, x1, y1] in fractions of the frame (0..1), x0 < x1 and y0 < y1, or a "
                        "Box from find")
    return [float(v) for v in box]


def job_of(video):
    """The job id of a video or an id."""
    return video.id if isinstance(video, Video) else video


@dataclass(frozen=True)
class Found:
    """What find saw of a query: the boxes at each sampled second, best score first."""
    query: str
    boxes: dict

    @property
    def times(self):
        return sorted(self.boxes)

    @property
    def shown(self):
        """The share of the samples with at least one box."""
        return round(sum(1 for b in self.boxes.values() if b) / len(self.boxes), 3) if self.boxes else 0.0

    @property
    def span(self):
        """[first, last] second a box was seen at, or None."""
        seen = [t for t in self.times if self.boxes[t]]
        return [seen[0], seen[-1]] if seen else None

    def at(self, t, tol=None):
        """The boxes at the sampled second nearest t; with tol, none when that sample is more than tol seconds away
        (the object may have gone)."""
        if not self.boxes:
            return []
        nearest = min(self.boxes, key=lambda s: abs(s - t))
        return [] if tol is not None and abs(nearest - t) > tol else self.boxes[nearest]

    def count(self):
        """The usual number of boxes: the median over the samples."""
        counts = sorted(len(b) for b in self.boxes.values())
        return counts[len(counts) // 2] if counts else 0

    def leftmost(self, t, tol=None):
        return min(self.at(t, tol), key=lambda b: b.center[0], default=None)

    def rightmost(self, t, tol=None):
        return max(self.at(t, tol), key=lambda b: b.center[0], default=None)

    def largest(self, t, tol=None):
        return max(self.at(t, tol), key=lambda b: b.width * b.height, default=None)

    def best(self, t, tol=None):
        return max(self.at(t, tol), key=lambda b: b.score, default=None)

    def nearest(self, x, y, t, tol=None):
        """The box at t whose centre is nearest (x, y)."""
        return min(self.at(t, tol), key=lambda b: (b.center[0] - x) ** 2 + (b.center[1] - y) ** 2, default=None)
