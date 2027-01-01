# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""An edit given in words, made ready before it renders: its object grounded and checked in each shot (ground), the
edit aimed at the points where it is confirmed, what it touches held and what it carries or wears taken along by
default, and the take's prompt reworded for it (reword_edit). Where the caller judges, the grounding and the
rewording wait for its decision (pending.py)."""
import dataclasses
import json
import re

from freedirector.edit.execution import session
from freedirector.edit.execution.calls import call
from freedirector.edit.planning.pending import _LEFT, _Waits
from freedirector.edit.execution.session import EditError, GroundingError
from freedirector.edit.values import Grounded, Reworded
from freedirector.harness.targeting import grounding
from freedirector.harness.composition import layertools
from freedirector.harness.targeting import protecting, rewording
from freedirector.harness.verification import verify
from freedirector.harness.targeting.locating import where


AIMED = ("remove", "move", "mirror", "duplicate", "replace", "replace_shape", "look", "effect")   # act on one object
CARRY = ("remove", "move", "mirror", "duplicate")    # kinds whose object takes what it carries or wears with it
REDRAWN = ("replace", "replace_shape")     # kinds whose new object is drawn over what the old one carries or wears
NEW_WORDS = ("replace", "replace_shape", "look", "effect")     # kinds whose phrase must be words of the prompt

CHANGES = {"remove": "{words} is taken out", "replace": "{words} becomes {phrase}",
           "replace_shape": "{words} becomes {phrase}",
           "move": "{words} moves to {place}, and where it was is left empty",
           "mirror": "{words} swap places left and right, as in a mirror",
           "duplicate": "one more of {words} appears at {place}, beside it, so there is one more of them",
           "look": "{words} becomes {phrase}", "effect": "{words} gets {phrase}"}   # an edit in words, for the rewording


def _among(action, g, spans):
    """The Grounded `g` kept to the shots of it an edit's seconds name (`spans`: its shots, else its when), each shot
    whole inside one of them; refused when one cuts a shot it is found in, or holds none of its shots."""
    frames = lambda w: (round(w[0] * verify.FPS), round(w[1] * verify.FPS))
    named = set()
    for w in spans:
        lo, hi = frames(w)
        inside = {i for i, s in enumerate(g.shots) if lo <= frames(s["shot"])[0] and frames(s["shot"])[1] <= hi}
        cut = [s for i, s in enumerate(g.shots) if i not in inside and s["found"]
               and frames(s["shot"])[0] < hi and lo < frames(s["shot"])[1]]
        if cut or not inside:
            raise EditError(f"{action}: {g.words!r} is found in the shots {g.when}, and {list(w)} "
                            f"{'cuts one' if cut else 'holds none of its shots'}: when or shots with a Grounded pick "
                            "among its shots, whole (ground it with when= for other seconds)")
        named |= inside
    return dataclasses.replace(g, shots=tuple(s for i, s in enumerate(g.shots) if i in named))


def _unjudged(action, g, when, kind=None):
    """What a call in words says when its grounding waits for the model writing the code (the session's judge
    "agent"): Qwen3-VL's answer shot by shot, and the two ways on: take that answer, or pick and check it yourself
    (by the call's kind, where it gave one)."""
    def said(s):
        if not s["found"]:
            return f"shot {s['shot']}: not found"
        how = ("the words fit two objects and nothing settled which" if s["ambiguous"] else
               "confirmed along its track" if s["verified"] else "not confirmed along its track")
        return f"shot {s['shot']}: found, {how}, at {[m['point'] for m in s['members']]}"
    words = repr(g.words) + (f", when={json.dumps(when)}" if when else "") + (f", query={kind!r}" if kind else "")
    return (f"{action}: nothing rendered: the object's grounding waits for your decision (judge \"agent\").\n"
            f"Qwen3-VL's answer for {g.words!r} (the detector's word {g.query!r}), each find drawn on its frame, shown "
            "after this code:\n" + "\n".join(f"  {said(s)}" for s in g.shots) +
            (f"\n  warnings: {'; '.join(g.warnings)}" if g.warnings else "") +
            "\nLook at the frames: is it the object meant, in every shot it should be in? Then .resolve() takes this "
            "answer (.value, a Grounded: a shot found but not confirmed is left unedited, and the run not met); or "
            f"pick and check it yourself: g = ground(take, {words}), then g.pick and g.confirm after looking, and "
            ".resolve(g).")


def _aimed(action, video, edits, grounded=None, layered=False, asks=True, paint=True, goes=False, redrawn=False):
    """Each edit that gives its object as words to ground (words=) or grounded (a Grounded of this video with no
    decision open, its shots and points the edit's): the object found and checked (ground, by Qwen3-VL: the one
    call's own; by the call's kind, the detector's words, where it gave one, else by the grounding's guess from the
    words) and the edit aimed at its points in the shots it is confirmed in, the shots it was found in but not
    confirmed (or its pick rejected) recorded as left unedited for the call's run (partial: not met); refused when
    the words fit two objects and nothing settled which, or it is confirmed in no shot. Where the model writing the
    code judges (the session's judge "agent"), words are not aimed at on Qwen3-VL's say: the call waits, nothing
    rendered, with Qwen3-VL's answer (its finds shown) for the agent to take or to pick itself (a Pending), as its
    rewording waits for the agent's decision (_reworded). Returns the edits, what the groundings left uncertain, and
    each grounded edit in words for the prompt's rewording (CHANGES), with the words a move pushes out or a copy
    pulls in by default, taken once the prompt is final (_defaulted); `grounded` (a list) gets each edit's name and
    its confirmed shots' records.
    layered: an edit on the clip's own pixels, its hole theirs: what is inside its box goes with it only where
    Qwen3-VL says it wears or carries it, and then by its pixels (carried: what moves with it), not followed by its
    words; it is held otherwise; its own kind is not held (its look-alikes are kept by their points), and what only
    touches it is held where Qwen3-VL sees it in front of it. goes: the object itself goes (a removal always; another
    object in its place), and its contents with it (_contents). redrawn: all its box is redrawn, so what the box holds
    is kept only where it stands in front. asks False (a dry run of a layered edit): Qwen3-VL is not asked whether it
    wears or carries anything, so what its box holds is held. A replacement with no rgb gets Qwen3-VL's colour of its
    new words unless `paint` is False (imported clips choose their paint after grounding)."""
    from freedirector.edit.operations.see import ground
    out, notes, changes = [], [], []
    for e in edits:
        r = e.request
        if not _high(e):
            if isinstance(r["query"], Grounded):
                raise EditError(f"{action}: give its object in the detector's words (g.query), not a Grounded")
            if r.get("to"):
                raise EditError(f"{action}: to is located from the subject grounded first: give it as "
                                "words=\"the running couple\" or a Grounded, or give dx")
            out.append(e)
            continue
        g, yourself = r["words"] if r.get("words") is not None else r["query"], ""
        if isinstance(g, Grounded):
            if g.video and g.video != video.id:
                raise EditError(f"{action}: {g.words!r} is grounded in {g.video}, not {video.id}: its shots and points "
                                f"are that video's; ground({video.id!r}, {g.words!r})")
            given = [k for k in ("at", "group") if r.get(k)]
            if given:
                raise EditError(f"{action}: a Grounded holds its points and its group: give it without "
                                f"{', '.join(given)}")
            if r.get("shots") or r.get("time"):
                g = _among(action, g, r.get("shots") or [r["time"]])
            if g.pending:
                raise EditError(f"{action}: {g.words!r} has decisions open: " +
                                "; ".join(f"shot {d['shot']}: {d['question']}" for d in g.pending))
        else:                                            # words, by the call's kind (r["query"]) where it gave one
            kind = r["query"]
            g = ground(video, g, r.get("shots") or r.get("time"), query=kind, judge="qwen3-vl")
            if session.current().judge == "agent":
                g.show()
                raise _Waits("grounding", _unjudged(action, g, r.get("shots") or r.get("time"), kind), g, e.name)
            yourself = (f"; or pick and check it yourself: g = ground(take, {g.words!r}" +
                        (f", query={kind!r}" if kind else "") + ", judge=\"agent\"), then g.pick and g.confirm after "
                        "looking, and the action on g")
        scope = [s.get("observed_shot") or s["shot"] for s in g.shots]
        if g.ambiguous:
            cause = f"{action}: " + "; ".join(w for w in g.warnings if "objects are called" in w)
            raise GroundingError(cause, words=g.words, query=g.query, shots=scope, ambiguous=True, advice=yourself)
        shots = [s for s in g.shots if s["found"] and s["verified"]]
        if not shots:
            cause = f"{action}: {g.words!r} is found and confirmed in no shot: " + "; ".join(g.warnings)
            raise GroundingError(cause, words=g.words, query=g.query, shots=scope, ambiguous=False, advice=yourself)
        _LEFT.get().extend({"edit": e.name, "shot": video.shot_at(sum(s["shot"]) / 2).number,
                            "why": "its pick there was rejected" if s.get("rejected") else
                            "found there, not confirmed along its track"}
                           for s in g.shots if s.get("rejected") or s["found"] and not s["verified"])
        if grounded is not None:
            grounded.append((e.name, shots))
        found = [s["shot"] for s in shots]
        aimed = {"query": g.query, "at": [p for s in shots for p in _path(s)],
                 "time": [found[0][0], found[-1][1]], "shots": found if len(found) > 1 else None}
        if r.get("to"):
            aimed["dx"] = _located(action, video, r["to"], shots[0])
        if e.kind == "replace" and not r.get("rgb") and paint:
            aimed["rgb"] = call("colour", {"words": r["phrase"]})["rgb"]
            notes.append(f"painted {aimed['rgb']} first: Qwen3-VL's main colour of {r['phrase']!r}")
        place = where(r["to"]) if r.get("to") else f"the {'right' if (aimed.get('dx') or r.get('dx')) > 0 else 'left'}" \
            if e.kind in ("move", "duplicate") else None
        words = None
        if e.kind == "move":
            moved, why, words = _moved(g, shots, r)
            aimed.update(moved)
            notes += why
        if e.kind == "duplicate" and not r.get("phrase"):    # the copy drawn as the prompt says the object
            head = grounding.query_of(g.words)[0]
            words = [g.context, head, head.split()[-1]]
        if e.kind == "mirror" and all(_every(s) for s in shots):
            aimed.update(group=True, at=None)
        about = [g.words]                                # the subject and what it wears or carries, for the clauses
        if r.get("protect", ()) is None:
            near, held, own_parts = _around(video, g, shots, own=not (layered or aimed.get("group")
                                                                       or all(_every(s) for s in shots)), asks=asks)
            if layered and asks and (goes or e.kind == "remove"):
                inside = _contents(video, g, [n for n in near if n[1]] + held)
                if inside:
                    names = [w for w, _, _ in inside]
                    aimed.update(_carrying(aimed, inside))
                    notes.append(f"inside it as its contents (Qwen3-VL), so gone with it: {names} (protect=[...] to hold "
                                 "them instead)")
                    near, held = ([x for x in of if x[0] not in names] for of in (near, held))
                    about += [w for w in names if w not in about]
            protect = [w for w, _, _ in near]
            if redrawn:
                protect, held = list(dict.fromkeys(protect + [w for w, _, _ in held])), []
            if own_parts:
                notes.append(f"its words name what it wears or carries, never held: {own_parts}")
            wears = lambda w, t: w in own_parts or (asks and _wears(video, g, t, w))  # its own parts: asked once
            if held and e.kind in CARRY and layered:   # a hole in the clip's own pixels: what it does not carry stays
                yes = {w for w, _, t in held if wears(w, t)}  #
                left = [w for w in dict.fromkeys(w for w, _, _ in held) if w not in yes]
                if left:
                    notes.append(f"inside its box but not worn or carried by it (Qwen3-VL), so held: {left}" if asks
                                 else f"inside its box, so held on this dry run: {left}")
                protect = protect + [w for w in left if w not in protect]
                held = [h for h in held if h[0] in yes]
            if layered and asks and protect:
                # A neighbour held behind it hides its place in every other frame, and what its track takes of the object
                # stays unpainted.
                front = _in_front(video, g, shots, protect)
                behind = [w for w in protect if w not in front]
                if behind:
                    notes.append(f"touching it but not in front of it (Qwen3-VL), so not held: {behind}")
                protect = front
            about += [w for w in dict.fromkeys(own_parts + [w for w, _, _ in held]) if w not in about]
            if held and e.kind in CARRY and layered:   # by its pixels, not its words: a look-alike's is not followed
                aimed["carried"] = layertools.REACH      #
                notes.append(f"worn or carried by it (Qwen3-VL), so what moves with it within {layertools.REACH} px "
                             f"goes with it (remove_by_layers' carried): {list(dict.fromkeys(w for w, _, _ in held))} "
                             "(protect=[...] to hold them instead)")
            elif held and e.kind in CARRY:
                aimed.update(_carrying(aimed, held))
                notes.append(f"carried with it: {list(dict.fromkeys(w for w, _, _ in held))} (protect=[...] to "
                             "hold them instead)")
            if held and e.kind in REDRAWN:     # what is inside its box is held unless Qwen3-VL says it wears it
                worn = {w for w, _, t in held if wears(w, t)}  #
                said = list(dict.fromkeys(w for w, _, _ in held if w in worn and w not in own_parts))
                if said:
                    notes.append(f"worn or carried by it, so redrawn with it: {said} (protect=[...] to hold them "
                                 "instead)")
                held = [h for h in held if h[0] not in worn]
            aimed["protect"] = protect + [w for w, _, _ in held if e.kind not in CARRY and w not in protect]
            notes.append(f"protected by default: {aimed['protect']} (protect=[...] holds others, protect=() none)")
        out.append(dataclasses.replace(e, request={k: v for k, v in {**r, **aimed}.items()
                                                   if k not in ("to", "words") and v is not None}))
        notes += g.warnings
        if e.kind in CHANGES:
            change = {"change": CHANGES[e.kind].format(words=g.words, phrase=r.get("phrase"), place=place),
                      "edit": e.name, "about": about,
                      **({"place": place} if r.get("to") and not r.get("phrase") else {}),
                      **({"words": words} if words else {})}
            if e.kind in ("remove", "duplicate"):        # the prompt's count of it, from its image, one down or up
                change["fewer" if e.kind == "remove" else "more"] = {"image": shots[0]["members"][0]["image"],
                                                                     "kind": g.query}
            if e.kind == "move":                         # and its old place said to be empty
                change["empty"] = True
            if e.kind in ("replace", "replace_shape") and r.get("phrase"):    # no word left for the old object
                change["renamed"] = {"old": g.words, "new": r["phrase"]}
            changes.append(change)
    return out, tuple(notes), changes


def _around(video, g, shots, own=True, asks=True):
    """What is round an object named in words where it was found in each of its confirmed shots
    (freedirector.harness.targeting.protecting): (what touches it, [(word, box, t)]: its own kind (no box), its other instances
    (with own=False, omit its own kind), and each kind the take's
    prompt names (scene) whose box touches it locally
    in some shot, excluding the words' own kind; what it carries or wears, [(word, box, t)]; and the kinds its words
    say it wears or carries that Qwen3-VL confirms where it was found, never held;
    asks False: Qwen3-VL is not asked, so none)."""
    near, held = [(g.query, None, None)] if own else [], []
    kind = grounding.query_of(g.words)[0]
    nouns = {g.query.split()[-1], kind.split()[-1]}      # "jacket" is the black jacket's own kind
    scene = [w for w in call("scene", {"video": video.id})["words"]
             if w not in (g.query, kind) and w not in nouns]
    named = set(grounding.worn_words(g.words))
    own_parts = [w for w in scene if w.split()[-1] in named and asks and _wears(video, g, shots[0]["t"], w)]
    for shot in shots:
        target, t = [m["box"] for m in shot["members"]], shot["t"]
        for word in scene:
            if word in {w for w, _, _ in near + held}:   # carried in one shot: never held in another
                continue
            found = call("detect", {"video": video.id, "query": word, "every": 1, "threshold": 0.3,
                                    "time": [t, round(t + 0.05, 3)]})
            boxes = [b for s in found["samples"] for b in s["boxes"]]
            box = protecting.carried(target, boxes)
            if box:              # its own named part is still carried with it
                held.append((word, box, t))
            elif word not in own_parts and (box := protecting.touching(target, boxes)):
                near.append((word, box, t))
    return near, held, own_parts


def _in_front(video, g, shots, words):
    """Which of `words` stand in front of the object and hide a part of it, by Qwen3-VL's yes at three moments of its
    shots: what an edit of its pixels must keep."""
    times = [t for s in shots for a, b in [s["shot"]] for t in (round(a + 0.04, 3), s["t"], round(max(a, b - 0.08), 3))]
    said = {w: call("ask", {"video": video.id, "question": protecting.FRONT.format(words=protecting.the(g.words), word=w), "times": times,
                            "mode": "yes_no"})["answers"] for w in words}
    return [w for w, rows in said.items() if sum(a["p_yes"] for a in rows) >= protecting.FRONT_P * len(rows)]


def _contents(video, g, things):
    """Those of `things` [(word, box, t)] Qwen3-VL says are the object's contents where they were found: a basket's
    bananas, which stand out of its box, a bus's people. They go where it goes."""
    said = lambda q, w, t: call("ask", {"video": video.id, "question": q.format(words=protecting.the(g.words), word=w),
                                        "times": [t], "mode": "yes_no"})["answers"][0]["p_yes"]
    return [(w, b, t) for w, b, t in things if all(said(q, w, t) >= grounding.PICK_P for q in protecting.CONTENTS)]


def _wears(video, g, t, word):
    """Whether Qwen3-VL says the object wears or carries `word` at time t, where it was found ("the man in the car"
    does not wear the car, nor a giant toy dinosaur the car its box holds)."""
    ask = {"video": video.id, "question": f"Does {g.words} wear or carry the {word}? Answer yes or no.",
           "times": [t], "mode": "yes_no"}
    return call("ask", ask)["answers"][0]["p_yes"] >= grounding.PICK_P


def _every(shot):
    """Whether the grounded members are every box the detector found where they were picked: in the frame tried at
    the shot's time. None tried there: not every."""
    there = [x for x in shot["tried"] if abs(x["t"] - shot["t"]) < 0.5 / verify.FPS]
    return bool(there) and there[-1]["boxes"] == len(shot["members"])


def _carrying(aimed, held):
    """An edit's subject with what it carries or wears (the raincoat she holds goes where she goes): their words added
    to the query, and with no group their points (each box's centre where it was found, in its shot) to its points."""
    words = " ".join(f"{w}." for w in dict.fromkeys(w for w, _, _ in held))
    if aimed.get("group"):
        return {"query": f"{aimed['query'].rstrip('.')}. {words}"}
    spots = [[round((b[0] + b[2]) / 2, 3), round((b[1] + b[3]) / 2, 3), t] for _, b, t in held]
    return {"query": f"{aimed['query'].rstrip('.')}. {words}", "at": aimed["at"] + spots}


def _said(prompt, candidates):
    """The first of `candidates` the prompt says (any case), as the prompt writes it; None if it says none."""
    for c in filter(None, candidates):
        at = prompt.lower().find(c.lower())
        if at >= 0:
            return prompt[at:at + len(c)]
    return None


def _moved(g, shots, request):
    """A grounded move's defaults, as the move recipe (and the oracle that met) has them: its shadows moved with it
    (every box of its word and of shadows, a group) when its members are every box the detector found in each of its
    shots, else said; and, with no push given, the words for it pushed out of its old place, as the final prompt says
    them (_defaulted). Returns (request changes, notes, those words' candidates or None)."""
    changes, notes = {}, []
    if all(_every(s) for s in shots):
        changes.update(query=f"{g.query}. shadow.", group=True, at=None)
    else:
        notes.append(f"its shadow is not moved with it: a shot has other {g.query!r} boxes than it (give what with "
                     "its shadow, and at, for the shadow to go too)")
    bare = re.sub(r"^(?:the|a|an)\s+", "", g.words, flags=re.I)
    return changes, notes, None if request.get("push") else [g.context, bare, bare.split()[-1]]


def _defaulted(edits, changes, prompt):
    """Each grounded move's push words and copy's phrase the call left unset: the first of their candidates (_aimed)
    the final prompt says (the caller's, or the reworded one), as it writes it; none when it says none of them, since
    the branch refuses words its prompt does not hold."""
    words = {c["edit"]: c["words"] for c in changes if c.get("words")}
    out = []
    for e in edits:
        said = _said(prompt, words.get(e.name, ()))
        if said and e.kind == "move" and not e.request.get("push"):
            e = dataclasses.replace(e, request={**e.request, "push": [said]})
        elif said and e.kind == "duplicate" and not e.request.get("phrase"):    # a place the prompt says comes first
            e = dataclasses.replace(e, request={**e.request, "phrase": said})
        out.append(e)
    return out


def _pulled(edits, changes, prompt, applied):
    """Each edit's phrase as the reworded prompt says it: a move's place, when the prompt now says it and the move has
    no phrase; a replacement's new object, when the prompt does not hold into word for word, the new words of the
    pair applied for it that share the most with into; into kept as what its check asks about (expect, unless the call gave its
    own)."""
    places = {c["edit"]: c["place"] for c in changes if c.get("place")}
    out = []
    for e in edits:
        said = _said(prompt, [places.get(e.name)]) if e.name in places else None
        phrase, expect = e.request.get("phrase"), None
        if e.kind in NEW_WORDS and phrase and phrase not in prompt:
            said = _closest(phrase, [new for _, new in applied.get(e.name, ()) if new in prompt])
            expect = e.request.get("expect") or (phrase if said and said != phrase else None)
        out.append(dataclasses.replace(e, request={**e.request, "phrase": said, **({"expect": expect} if expect else {})})
                   if said else e)
    return out


def _closest(words, candidates):
    """The candidate sharing the most words with `words` (a hyphen splits words: "lime-green" is "lime green") when it
    shares at least half of them, else None."""
    want = set(re.findall(r"[a-z0-9]+", words.lower())) - {"a", "an", "the", "of", "with", "and"}
    shared = lambda c: len(want & set(re.findall(r"[a-z0-9]+", c.lower())))
    best = max(candidates, key=shared, default=None)
    return best if best and 2 * shared(best) >= len(want) else None


def _unsaid(action, edits, prompt, notes):
    """Refused before a render: an edit whose new words (a replacement's object, a look, an effect) the prompt, yours
    or reworded, does not hold, its case aside as the worker reads it (it refuses a phrase that is not words of its
    prompt), with what the rewording said."""
    for e in edits:
        phrase = e.request.get("phrase")
        if e.kind in NEW_WORDS and phrase and prompt and phrase.lower() not in prompt.lower():
            said = "; ".join(n for n in notes if "reworded" in n or "names no phrase" in n)
            raise EditError(f"{action}: the prompt does not say the new object's words {phrase!r}" +
                            (f" ({said})" if said else "") + ": give prompt= saying them where the object is")


def _high(edit):
    """Whether an edit is in words, the high level's: its object words to ground (words=) or grounded (a Grounded)."""
    r = edit.request
    return edit.kind in AIMED and (r.get("words") is not None or isinstance(r["query"], Grounded))


def _words(edit):
    """The words naming an edit's object: its words to ground, a Grounded's words, or the detector's."""
    r = edit.request
    return r["words"] if r.get("words") is not None else getattr(r["query"], "words", r["query"])


def _path(shot):
    """A confirmed shot's points on its object, in time: each member's, and its box's centre where its track was asked
    about again and still called it (more of its path for the tracker: one point at 2.25 s left the street's runner
    seen in 25.7% of the samples, the oracle's nine along his path met)."""
    out = []
    for m in shot["members"]:
        out.append(m["point"])
        out += [[round((c["box"][0] + c["box"][2]) / 2, 3), round((c["box"][1] + c["box"][3]) / 2, 3), c["t"]]
                for c in m["confirm"]]
    return sorted(out, key=lambda p: p[2])


def _reworded(action, video, changes, given=None, waits=True):
    """The take's prompt reworded for each edit given in words, what the rewording changed (notes), and the pairs
    applied for each edit by its name: Qwen3-VL's (reword_edit), or with `given` yours (pairs {old: new}, or a
    decided Reworded). Where the model writing the code judges (the session's judge "agent"), Qwen3-VL's wait for its
    decision before anything renders (a Pending), with what to decide: the prompt's sentences about each subject as
    the take says them and as the pairs reword them, the pairs, the refused ones and the prompt they make; waits False: a later
    step of a call whose first already rendered, taken as Qwen3-VL gives it."""
    if given is not None:
        w = _decision(action, video, given)
        said = "; ".join(f"{o!r} -> {n!r}" for o, n in w.pairs)
        notes = (f"the prompt reworded by your pairs: {said}",) if said else ()
        return w.prompt, notes, {c["edit"]: list(w.pairs) for c in changes}
    agent = waits and session.current().judge == "agent"
    prompt, notes, applied, names, refused = video.prompt, [], {}, [], []
    for change in changes:
        res = call("reword_edit", {"video": video.id, "prompt": prompt, "change": change["change"],
                                   **{k: change[k] for k in ("fewer", "more", "renamed", "cut", "anew") if change.get(k)},
                                   **({"about": change["about"]} if agent else {})})
        prompt, said = rewording.emptied(res["prompt"], res["pairs"]) if change.get("empty") else (res["prompt"], None)
        applied[change["edit"]] = made = res["pairs"] + ([said] if said else [])
        names, refused = names + res.get("names", []), refused + res["refused"]
        if made:
            notes.append(f"the prompt reworded for {change['change']!r}: "
                         + "; ".join(f"{o!r} -> {n!r}" for o, n in made))
        notes += res.get("warnings", [])
    if agent:
        pairs = tuple(tuple(p) for c in changes for p in applied[c["edit"]])
        w = Reworded("; ".join(c["change"] for c in changes), video.prompt, prompt, pairs, tuple(map(tuple, refused)),
                     tuple(dict.fromkeys(names)), video=video.id)
        raise _Waits("rewording", _waiting(action, w), w)
    return prompt, tuple(notes), applied


def _waiting(action, reworded):
    """What a call in words says when its rewording waits for the model writing the code: the rewording, and how to
    go on with the decision."""
    pairs = json.dumps(dict(reworded.pairs), ensure_ascii=False)
    return (f"{action}: nothing rendered: the prompt's rewording waits for your decision (judge \"agent\").\n"
            f"{reworded}\nRead each sentence as the pairs reword it: does it say the subject as the edit makes it, and "
            f"nothing of what it was? Then .resolve() takes the pairs as they are ({pairs}); .resolve(pairs) takes "
            "them changed, added to or dropped from (each old phrase words of the prompt, changed wherever it occurs; "
            "\"\" cuts it), .resolve(\"...\") your own prompt.")


def _decision(action, video, given):
    """Your rewording of the video's prompt: a decided Reworded of it, or pairs {old: new} applied as Qwen3-VL's are
    (each old phrase words of the prompt, changed wherever it occurs; "" cuts it)."""
    if isinstance(given, dict):
        try:
            return Reworded("your pairs", video.prompt, video.prompt, video=video.id).change(given)
        except EditError as e:
            raise EditError(f"{action}: prompt {str(e).removeprefix('change: ')}") from None
    if not isinstance(given, Reworded):
        raise EditError(f"{action}: prompt is a str, pairs {{old: new}} or a decided Reworded (reword_edit), not "
                        f"{type(given).__name__}")
    if given.pending:
        raise EditError(f"{action}: the Reworded's decision is open: print it, then .accept() or .change({{old: new}})")
    if given.source != video.prompt:
        raise EditError(f"{action}: the Reworded rewords {given.video}'s prompt, not {video.id}'s: "
                        f"reword_edit({video.id!r}, ...)")
    return given


def _located(action, video, words, shot):
    """The sideways move that puts the object grounded in `shot` (its members' boxes together) in the place `words`
    names (locate); refused when the place has no box, is narrower than the object, holds it already, or Qwen3-VL
    does not call the moved object on it."""
    boxes = [m["box"] for m in shot["members"]]
    box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    res = call("locate", {"video": video.id, "words": words, "box": box, "t": shot["t"]})
    if not res.get("dx"):
        why = ("Qwen3-VL gives no box for it" if res.get("place") is None else "the subject is in it already"
               if res.get("dx") == 0 else "it is narrower than the subject")
        raise EditError(f"{action}: to {words!r}: {why}; give dx, or name the place otherwise")
    if not res["verified"]:
        raise EditError(f"{action}: moved by {res['dx']}, Qwen3-VL does not call the subject on {words!r} (yes "
                        f"{res['p_yes']}): give dx, or name the place otherwise")
    return res["dx"]


def _implicit_words(what, words, at, when, shots=None):
    """An imported clip's short call names the object in words. Explicit locations keep detector syntax."""
    if isinstance(what, str) and words is None and at is None and when is None and shots is None:
        return None, what
    return what, words
