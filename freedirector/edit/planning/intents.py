# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""An edit as a value, before anything is rendered: its kind, the request in the take's terms (the object's query,
a point on it, its seconds, the words drawn in or pushed out), its knobs by name and its name in the run's checks.
The actions make one Edit and render it at once; batch renders several in one pass, and a retry replays the ones
that passed. Edit.entry is the harness's edit-list entry (freedirector/harness/rendering/kinds.py builds the rest from it), and
Edit.latent the Pass of latent operations it builds."""
from dataclasses import dataclass, field, replace

from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Box, Grounded, Video, span
from freedirector.harness.rendering import kinds


def points(at):
    """An edit's `at` as points [x, y, t]: from a Box, a point, or a list of either."""
    if at is None:
        return None
    items = at if isinstance(at, (list, tuple)) and at and isinstance(at[0], (Box, list, tuple)) else [at]
    out = []
    for b in items:
        if isinstance(b, Box):
            out.append(b.point)
        elif _point(b):
            out.append([float(v) for v in b])
        else:
            raise EditError(f"at {b!r}: a point is [x, y, t], x and y fractions of the frame (0..1), t in seconds; a "
                            "Box from find gives one")
    return out


def _point(p):
    return (isinstance(p, (list, tuple)) and len(p) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p)
            and 0 <= p[0] <= 1 and 0 <= p[1] <= 1 and p[2] >= 0)


LEADS = {"the", "a", "an", "this", "that", "these", "those", "both", "his", "her", "its", "their", "one", "two", "three",
         "four", "five", "first", "second", "third", "fourth", "fifth", "last"}     # how words naming an object begin


def named(what):
    """Whether words read as a person names an object: they begin with an article, a determiner, a number or an
    ordinal ("the dinosaur", "the second runner from the left", "two bystanders"), where a bare noun phrase ("white
    robe", "dinosaur") or several ("man. woman.") are the detector's. An action once grounded such words behind the
    caller's back; now it is told (object_of)."""
    words = what.lower().split()
    return "." not in what and bool(words) and (words[0] in LEADS or words[0].isdigit())


def object_of(action, what, words, at=None, group=False, arg="what", kind=None):
    """An aimed edit's object, said one way of three: what (`arg`: add_effect's on), the detector's words ("person",
    with at; a lone one alone: "dinosaur") or a Grounded (ground: its shots and points); or words, the object as a
    person names it, grounded first, by kind where you give it (the detector's words for it, taken as they are; else
    the grounding's guess from the words). Returns (query, words) for its request, the query kind with words; refused
    when both or neither are given, words come with at or group, kind without words, or the detector's words read as
    words to ground (named): the call says the three ways."""
    if (what is None) == (words is None):
        raise EditError(f"{action}: give {arg} (the detector's words, or a Grounded) or words= (the object as a person "
                        "names it, grounded first), one of the two")
    if kind is not None and (words is None or not isinstance(kind, str) or not kind.strip()):
        raise EditError(f"{action}: kind is the detector's words (a str: \"wingsuit\") for the object words= names; "
                        f"{arg} says them itself, or a Grounded holds them")
    if words is not None:
        if not isinstance(words, str) or not words.strip():
            raise EditError(f"{action}: words= is the object as a person names it, a str (a Grounded goes in {arg})")
        if at is not None or group:
            raise EditError(f"{action}: words= finds its object by grounding: at and group go with the detector's "
                            f"words in {arg}")
        return kind, words
    if not isinstance(what, Grounded) and (not isinstance(what, str) or not what.strip()):
        raise EditError(f"{action}: {arg} is the detector's words, a str (\"person\", with at), or a Grounded "
                        f"(ground), not {what!r}")
    if isinstance(what, str) and at is None and not group and named(what):
        raise EditError(f"{action}: {what!r} reads as words to ground, which are said as such now: "
                        f"words={what!r} (grounded first: found and checked in each shot), a Grounded in {arg} "
                        f"(ground(take, {what!r})), or the detector's words in {arg} (\"person\", with at)")
    return what, None


def request(query, when, at=None, shots=None, protect=(), group=False, of=None, **fields):
    """An edit's request in the harness's fields: the query, its seconds, and what else is given."""
    out = {"query": query, "time": span(when)}
    out.update({"at": points(at)} if at is not None else {})
    out.update({"shots": [span(s) for s in shots]} if shots else {})
    out.update({"protect": list(protect)} if protect else {"protect": None} if protect is None else {})
    out.update({"group": True} if group else {})
    out.update({"of": of} if of else {})
    out.update({k: v for k, v in fields.items() if v not in (None, (), [])})
    return out


@dataclass(frozen=True)
class Edit:
    """One edit of a kind, not yet rendered. Make it with Edit.remove, Edit.move, Edit.mirror, Edit.count,
    Edit.duplicate or Edit.replace (their arguments are the actions'); with_knobs gives the same edit with other knobs, and
    latent(take) the Pass of latent operations it renders (to read, or to change and render with compose)."""
    kind: str
    request: dict
    knobs: dict = field(default_factory=dict)
    name: str = ""

    def with_knobs(self, **knobs):
        return replace(self, knobs={**self.knobs, **knobs})

    def entry(self, video=None):
        """The edit-list entry, its object in the detector's words: its seconds from the shot of its first point when
        it gives none."""
        if self.request.get("words") is not None or isinstance(self.request["query"], Grounded):
            given = ("words to ground, which an action grounds" if self.request.get("words") is not None else
                     "a Grounded, which an action aims at")
            raise EditError(f"edit {self.name}: its object is {given} first (batch, or the action): its entry takes "
                            "the detector's words, with at")
        request = dict(self.request)
        pts = request.get("at") or []
        late = [p[2] for p in pts if isinstance(video, Video) and p[2] > video.seconds + 0.05]
        if late:
            raise EditError(f"edit {self.name}: at's t {late[0]} s is outside the take (0-{video.seconds} s)")
        if request["time"] is None:
            if not (pts and isinstance(video, Video)):
                raise EditError(f"edit {self.name}: give when, the shot (take.shot(n)) or [t0, t1] it is in")
            request["time"] = video.shot_at(pts[0][2]).span
        return {"name": self.name, "kind": self.kind, **{k: v for k, v in request.items() if v is not None},
                **({"knobs": dict(self.knobs)} if self.knobs else {})}

    def latent(self, video=None):
        """The Pass this edit renders (freedirector/edit/operations/ops.py): its recipe's latent operations on its object's region,
        to read, or to change in one place and render with compose."""
        from freedirector.edit.operations.ops import Pass
        try:
            edit = kinds.expand(self.entry(video))[0]
        except ValueError as e:
            raise EditError(f"edit {self.name}: {e}") from None
        return Pass.of(edit)

    @staticmethod
    def remove(what=None, at=None, when=None, protect=None, push=(), name="remove", words=None, kind=None, **knobs):
        query, words = object_of("remove", what, words, at, kind=kind)
        return Edit("remove", request(query, when, at=at, protect=protect, push=list(push), words=words), knobs, name)

    @staticmethod
    def move(what=None, dx=None, when=None, phrase=None, push=(), group=False, at=None, protect=None, name="move",
             to=None, words=None, kind=None, **knobs):
        query, words = object_of("move", what, words, at, group, kind=kind)
        if (dx is None) == (to is None):
            raise EditError("move: give dx (a fraction of the frame's width) or to (the place in words), one of the two")
        if dx is not None and not -1 < float(dx) < 1:
            raise EditError(f"move: dx {float(dx)} is a fraction of the frame's width (-1..1), the target's x less the "
                            "subject's box centre; not pixels")
        return Edit("move", request(query, when, at=at, protect=protect, group=group, phrase=phrase, push=list(push),
                                     dx=None if dx is None else float(dx), to=to, words=words), knobs, name)

    @staticmethod
    def mirror(what=None, when=None, group=False, at=None, protect=None, name="mirror", words=None, kind=None,
               **knobs):
        query, words = object_of("mirror", what, words, at, group, kind=kind)
        return Edit("mirror", request(query, when, at=at, protect=protect, group=group, words=words), knobs, name)

    @staticmethod
    def count(what, when, protect=(), name="count", **knobs):
        return Edit("count", request(what, when, protect=protect), knobs, name)

    @staticmethod
    def duplicate(what=None, dx=None, when=None, phrase=None, at=None, protect=None, name="duplicate", to=None,
                  words=None, kind=None, **knobs):
        query, words = object_of("duplicate", what, words, at, kind=kind)
        if (dx is None) == (to is None):
            raise EditError("duplicate: give dx (the copy's place from the instance's, a fraction of the frame's width) "
                            "or to (the place in words), one of the two")
        if dx is not None and not -1 < float(dx) < 1:
            raise EditError(f"duplicate: dx {float(dx)} is a fraction of the frame's width (-1..1); not pixels")
        return Edit("duplicate", request(query, when, at=at, protect=protect, phrase=phrase,
                                          dx=None if dx is None else float(dx), to=to, words=words), knobs, name)

    @staticmethod
    def replace(what=None, into=None, when=None, rgb=None, shape="same", shots=None, at=None, protect=None, of=None,
                name="replace", words=None, kind=None, expect=None, **knobs):
        query, words = object_of("replace", what, words, at, kind=kind)
        if not into:
            raise EditError("replace: give into, the new object in the prompt's words")
        if shape not in ("same", "new"):
            raise EditError('replace: shape is "same" or "new"')
        if shape == "same" and rgb is None and words is None and not isinstance(query, Grounded):
            raise EditError("replace: give rgb, the new object's main colour, or shape \"new\" for a new shape (with "
                            "the object as words= or a Grounded, its colour comes from into's words)")
        if rgb is not None and not (len(rgb) == 3 and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in rgb)):
            raise EditError(f"replace: rgb {list(rgb)} is three numbers in 0..1 (divide 0-255 values by 255)")
        return Edit("replace" if shape == "same" else "replace_shape",
                    request(query, when, at=at, shots=shots, protect=protect, of=of, phrase=into,
                             rgb=list(rgb) if shape == "same" and rgb is not None else None, words=words,
                             expect=expect), knobs, name)
