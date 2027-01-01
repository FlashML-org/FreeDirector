# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Apply checked phrase replacements from Qwen3-VL to the take's description.

Match old phrases in the original prompt. Propagate repeated edits to other
occurrences so that counts and attributes remain consistent. Return the subject's
clauses before and after rewriting for review of any unchanged details."""
import difflib
import os
import re

ASK = ('Here is the description a video was made from: "{prompt}"\n\nThe video is edited: {change}. Which phrases of '
       'the description must change so that it describes the edited video? Answer with a JSON list of ["old", "new"] '
       'pairs only: each old copied exactly from the description (a few words), each new its replacement.')
OUT = (' It is taken out: each new leaves out its words and what it does, each sentence still whole and saying only '
       'what stays, and never says that it is absent (no "no", "not", "without", "gone", "missing" or "removed").')
ABOUT = ('A video is described so: "{prompt}"\n\nThe {words} in the green box of this image is taken out of the video. '
         'Does this sentence of the description mention it, by any name, or say what it is, what it wears, carries or '
         'does, or where it is, even as "he", "she" or "it": "{sentence}"? Answer yes or no.')
MENTIONED = ('A video is described so: "{prompt}"\n\nIs the {words} (the one in the green box of this image) mentioned '
             'anywhere in this sentence of the description, under any name or as "he", "him", "she", "her" or "it": '
             '"{sentence}"? Answer yes or no.')
ABOUT_P = 0.3        # Drop a sentence if either question reaches this threshold.
NEGATION = {"no", "not", "without", "none", "nobody", "nothing", "gone", "missing", "removed", "absent", "lacking"}
BEHIND = ('Here is the description a video was made from: "{prompt}"\n\nThe {kind} in the green box in this image is '
          'taken out of the video and its place redrawn. Which phrases of the description name what its place shows '
          'without it: the ground, floor, road, water, wall or sky right behind it, never another object or a '
          'neighbour? Answer with a JSON list of phrases only, each copied exactly from the description (a few '
          'words).')
THINGS = ('Here is the description a video was made from: "{prompt}"\n\nWhich phrases of it name people, animals or '
          'movable things (a person, a car, a ball, a cup), never the ground, grass, fields, plants, trees, water, '
          'roads, walls, fences, buildings, mountains or the sky? Answer with a JSON list of phrases only, each copied '
          'exactly from the description (a few words).')
BEHIND_ONE = ('The {kind} in the green box in this image is taken out of the video and its place redrawn. Is '
              '"{phrase}" what its place shows right behind it: the ground, floor, road, water, wall or sky it covers, '
              'not another object or a neighbour beside it? Answer yes or no.')
RESTS = ('Look at the {kind} in the green box. What does it rest, stand, lie or move on: the ground, floor, table, seat, cloth '
         'or water under it? If it is in the air, what is behind it? Answer with one noun phrase of 2 to 6 words with '
         'the colour and material, like "a grey asphalt road". Never name the {kind}.')
RESTS_SAID = ('Here is the description a video was made from: "{prompt}"\n\nWhat does the {kind} rest, stand, lie, sit or move on, in '
              'the words of the description? Answer with the phrase for that surface or place only, copied exactly from the '
              'description, or "none" if it does not say.')
GOES_ON = ('Look at the {kind} in the green box. What is right behind it, so that the {kind} hides a part of it and its '
           'other parts are seen round the {kind}? Answer with at most three short noun phrases, each the whole '
           'person, thing or scenery with its colour, separated by commas, the nearest first. Never name the {kind} or '
           'what it rests on. If only the same surface goes on behind it, answer "nothing".')
GOES_ON_ONE = ('Look at the {kind} in the green box. Is "{phrase}" seen right round it, going on behind it, farther from '
               'the camera than the {kind}? Answer yes or no.')
UNDER_ONE = ('Look at the {kind} in the green box. Is "{phrase}" what it rests, stands, lies or moves on, or does it go on '
             'right behind it? Answer yes or no.')
FULLER = ('Which two or three visible parts make a {0} easy to recognise at a glance? Write one noun phrase that starts with "a {0}" '
          'and adds them, such as "a wooden chair with four turned legs and a slatted back". Colour and material only as in '
          '"{0}". At most 16 words. Answer with the phrase only.')
FULLER_MOST = 24     # words of its answer at most, else the words themselves
ANEW = ('A video is described so: "{prompt}"\n\n{change} Rewrite the description for the edited video. Leave out every word that '
        'says how the {old} looked ({looks}) and say how {short} looks instead. Keep all the rest word for word: the place, the other '
        'things, the camera and the light. Answer with the description only.')
TAKES_ITS_PLACE = ('In the edited video {new} takes the place of the {old}: nothing of the {old} is left. {Short} is where the {old} was '
                   'and moves with it.', 'its shape, size, material, surface, parts, pattern, colour')
HAS_BECOME = ('In the edited video the {old} has become {new}: its place, size, pose and movement are the same, its material, surface and '
              'colour are new.', 'its material, surface, texture, pattern, colour')
RECORDING = {"camera", "scene", "shot", "frame", "view", "video"}     # words for the picture, never a thing in it
HOLE_MOST = 4        # phrases kept of each answer
PHRASE = ('Here is the description a video was made from: "{prompt}"\n\nWhich phrase of it names the {kind} inside the '
          'green box in this image? Answer with that phrase only, copied exactly from the description.')
ONE = ('Write the phrase "{phrase}" for one of them instead: change only its number word to "one", its plural nouns to '
       'the singular, and add "a" where English needs it. Answer with the phrase only.')
COUNTS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
IRREGULAR = {"men": "man", "women": "woman", "people": "person", "children": "child", "feet": "foot",
             "teeth": "tooth", "mice": "mouse", "geese": "goose"}
PLURAL = {one: many for many, one in IRREGULAR.items()}
RELATION = {"of", "in", "on", "at", "with", "near", "by", "from", "under", "over", "behind", "beside", "along",
            "across", "who", "that", "which"}      # the words after a count's noun that end it
ENDS = RELATION - {"of"} | {"to", "toward", "towards", "into", "onto", "while", "as", "and"}   # and a place's
MOST = 16            # pairs kept at most
CONTEXT = 2          # words after a changed span that make its phrase to change elsewhere
EMPTIED = 6          # words of an old place at most, said to be empty after a move
MARK = re.compile(r"\[Shot (\d+)\]|\b[a-z]+(?:_[a-z]+)+:")       # a shot's text begins, or a section (its sound)
SENTENCE = re.compile(r"(?<=[.!?])\s+")
TIME = re.compile(r"^At \d+:\d+(?:\.\d+)?,\s*")                   # a shot's time before its first sentence


def quoted(answer, prompt):
    """Qwen3-VL's answer to PHRASE as the prompt's own phrase (as the prompt writes it), else None."""
    phrase = (answer or "").strip().strip('".').strip()
    at = prompt.lower().find(phrase.lower()) if len(phrase.split()) >= 2 else -1
    return prompt[at:at + len(phrase)] if at >= 0 else None


def fewer(phrase):
    """Decrease a stated count, returning None if none is present.
    For two objects try one_of first, then singularize the first plural noun before a relation."""
    m = re.search(r"\b(" + "|".join(COUNTS[1:]) + r")\b", phrase, re.I)
    if not m:
        return None
    word, k = m.group(1), COUNTS.index(m.group(1).lower())
    less = COUNTS[k - 1].capitalize() if word[0].isupper() else COUNTS[k - 1]
    rest = phrase[m.end():].split(" ")
    for n, w in enumerate(rest[:5] if k == 1 else ()):     # one of two left: its noun says one
        core = w.strip(",.;:")
        if core.lower() in RELATION:
            break
        if singular(core):
            rest[n] = w.replace(core, singular(core), 1)
            break
    return phrase[:m.start()] + less + " ".join(rest)


def singular(word):
    """A plural noun's singular ("bottles" -> "bottle", "boxes" -> "box", "puppies" -> "puppy", "women" -> "woman"),
    else None: the word does not look plural ("glass", "curious", "bus")."""
    w = word.lower()
    if w in IRREGULAR:
        return word[:1] + IRREGULAR[w][1:]
    if len(w) <= 3 or not w.endswith("s") or w.endswith(("ss", "us", "is")):
        return None
    if w.endswith("ies"):
        return word[:-3] + "y"
    return word[:-2] if w.endswith(("xes", "ches", "shes", "sses", "zes")) else word[:-1]


def from_two(phrase):
    """Whether the phrase's count (its first number word) is two: one of two left needs its nouns made singular."""
    m = re.search(r"\b(" + "|".join(COUNTS[1:]) + r")\b", phrase, re.I)
    return bool(m) and m.group(1).lower() == "two"


def one_of(phrase, answer):
    """Qwen3-VL's answer to ONE as the phrase for one of them, when it is the phrase word for word but its number
    word made one, plurals made singular (singular's own, as "men" -> "man", or a word sharing all but its last two
    letters with the plural) and "a" added; else None. Its first letter takes the phrase's case."""
    new = (answer or "").strip().strip('".').strip()
    a, b = phrase.split(), new.split()
    i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i].lower().strip(",.;:"), b[j].lower().strip(",.;:")
        common, one = len(os.path.commonprefix([x, y])), singular(x)
        if x == y or (x == "two" and y == "one") or one == y or (one and common >= max(3, min(len(x), len(y)) - 2)):
            i, j = i + 1, j + 1
        elif y in ("a", "an"):
            j += 1
        else:
            return None
    if i < len(a) or j < len(b) or not re.search(r"\bone\b", new, re.I):
        return None
    return (new[:1].upper() if phrase[:1].isupper() else new[:1].lower()) + new[1:]


def more(phrase):
    """The phrase with its count one more ("Two hooded runners" -> "Three hooded runners"), else None: no count in it,
    or one (the plural a lone "a runner" takes is left to Qwen3-VL's pairs)."""
    m = re.search(r"\b(" + "|".join(COUNTS[1:-1]) + r")\b", phrase, re.I)
    if not m:
        return None
    word, k = m.group(1), COUNTS.index(m.group(1).lower())
    up = COUNTS[k + 1].capitalize() if word[0].isupper() else COUNTS[k + 1]
    return phrase[:m.start()] + up + phrase[m.end():]


def pairs(answer):
    """Every ["old", "new"] pair in Qwen3-VL's answer (a truncated last pair is dropped)."""
    found = re.findall(r'\[\s*"((?:[^"\\]|\\.)*)"\s*,\s*"((?:[^"\\]|\\.)*)"\s*\]', answer or "")
    return [[old.replace('\\"', '"'), new.replace('\\"', '"')] for old, new in found]


def phrases(answer, prompt):
    """Qwen3-VL's answer to BEHIND or THINGS as the prompt's own phrases (quoted: in it word for word, two words or
    more), in order, at most HOLE_MOST."""
    out = []
    for said in re.findall(r'"((?:[^"\\]|\\.)*)"', answer or ""):
        phrase = quoted(said, prompt)
        if phrase and phrase not in out:
            out.append(phrase)
    return out[:HOLE_MOST]


def bare(words):
    """A noun phrase with no article before it."""
    return re.sub(r"^(?:an?|the)\s+", "", words.strip(), flags=re.I)


def fuller(words, answer):
    """Qwen3-VL's answer to FULLER as the phrase to say `words` with ("red alarm clock" with its dial, its casing), its article
    theirs; `words` where the answer does not begin with them or runs on."""
    said = bare((answer or "").strip().strip('".').strip())
    if not said.lower().startswith(bare(words).lower()) or len(said.split()) > FULLER_MOST:
        return words
    return words[:len(words.strip()) - len(bare(words))] + bare(words) + said[len(bare(words)):]


def an(words):
    """A noun phrase with its article ("orange basketball" -> "an orange basketball"), as it is where it has one."""
    said = words.strip()
    return said if bare(said) != said else f"{'an' if said[:1].lower() in 'aeiou' else 'a'} {said}"


def saying(prompt, sentence):
    """The prompt with a sentence more, said in its picture before its sound."""
    head, cut, rest = prompt.partition("\n\n")
    return f"{head.rstrip()} {sentence[:1].upper()}{sentence[1:].rstrip('.')}.{cut}{rest}"


def said_anew(prompt, old, new, short, ask, same=False):
    """The prompt with the picture of each shot that shows the `old` object written anew for the `new` one (`short`, its own plain
    words), and the sentences that changed as pairs; (prompt, []) where an answer is not such a picture. ask answers a question.
    An answer holds when it names the new object, no longer names the old one (unless the new words do), keeps most of what the
    shot said of other things, and is about as long. same: it is the old object with a new surface."""
    noun = lambda words: bare(words).split(" with ")[0].split(" of ")[0].split()[-1].strip(".,").lower()
    says = lambda text, word: any(re.search(rf"\b{re.escape(f)}\b", text, re.I) for f in forms(word))
    change, looks = HAS_BECOME if same else TAKES_ITS_PLACE
    change = change.format(old=bare(old), new=an(new), Short=f"The {bare(short)}")
    pairs = []
    for shot in dict.fromkeys(k for k, _ in pictured(prompt)):
        said = [TIME.sub("", s) for k, s in pictured(prompt) if k == shot]
        text = " ".join(said)
        if not says(text, noun(old)) and not any(w in text.lower() for w in (bare(old).lower(),)):
            continue
        answer = " ".join(ask(ANEW.format(prompt=text, change=change, looks=looks, old=bare(old), short=an(short))).split()).strip('"')
        told = [s for s in SENTENCE.split(answer) if s]
        others = [s for s in said if not says(s, noun(old))]
        kept = sum(s in told for s in others)
        if (not says(answer, noun(short)) or not same and says(answer, noun(old)) and not says(short, noun(old))
                or 2 * kept < len(others) or not 0.5 < len(answer) / len(text) < 1.7):
            return prompt, []
        pairs += ([[a, b] for a, b in zip(said, told) if a != b] if len(said) == len(told) else [[text, answer]])
    out = prompt
    for a, b in pairs:
        if a not in out:            # the shot's text runs over lines: said as one, it is not in the prompt
            return prompt, []
        out = out.replace(a, b, 1)
    return out, pairs


def not_of(things, place):
    """Exclude nouns already named by the prompt for the empty place."""
    says = lambda t: any(re.search(rf"\b{re.escape(f)}\b", place or "", re.I) for f in forms(t.split()[-1]))
    return [t for t in things if not says(t)]


def empty_place(rests, behind, own):
    """Describe the empty support surface and confirmed background, excluding the object's own words.
    Return None if the surface could not be identified."""
    strip = lambda text: re.sub(r"^(?:a|an|the)\s+", "", (text or "").strip().strip('".').strip(), flags=re.I)
    said = lambda text: any(re.search(rf"\b{re.escape(f)}\b", text, re.I) for w in own for f in forms(w))
    rests = strip(rests)
    behind = [b for b in map(strip, behind) if b and not said(b) and b.split()[-1].lower() not in rests.lower().split()]
    if not rests or len(rests.split()) > 10 or said(rests):
        return None
    listed = ", ".join(behind[:-1]) + " and " + behind[-1] if len(behind) > 1 else "".join(behind)
    return f"the plain empty {rests}" + (f", with {listed} continuing behind it" if behind else "")


def placed(prompt, box, phrase, shot=1):
    """The prompt with a sentence saying what an emptied place shows, last in its shot's text (a prompt without shots:
    before its sound): "On the left of the frame is the plain empty ...". box: where it was."""
    x = (box[0] + box[2]) / 2
    side = "On the left" if x < 0.36 else "On the right" if x > 0.64 else "In the middle"
    marks, inside = list(MARK.finditer(prompt)), False
    end = len(prompt)
    for m in marks:
        if inside:
            end = m.start()
            break
        inside = m.group(1) == str(shot)
    else:
        if not inside:
            end = next((m.start() for m in marks if m.group(1) is None and m.start()), len(prompt))
    head, tail = prompt[:end].rstrip(), prompt[len(prompt[:end].rstrip()):]
    return f"{head}{'' if head.endswith(('.', '!', '?')) or not head else '.'} {side} of the frame is {phrase}.{tail}"


def negations(text):
    """The words of the text that say something is absent ("no", "without", "isn't", ...)."""
    return {w for w in re.findall(r"[a-z']+", text.lower()) if w in NEGATION or w.endswith("n't")}


def echoed(proposed, prompt):
    """Strip complete sentences already present elsewhere in the prompt.
    Only sentences of at least four words count. An empty replacement deletes the old phrase."""
    out = []
    for old, new in proposed:
        rest = prompt.replace(old, " ") if old else prompt
        said = [s for s in SENTENCE.split(new.strip()) if s]
        kept = [s for s in said if not (s[-1] in ".!?" and len(s.split()) >= 4 and s in rest)]
        out.append([old, " ".join(kept)] if len(kept) < len(said) else [old, new])
    return out


def taking_out(proposed):
    """Keep removal pairs that introduce no new negation and do not lengthen the text.
    Return the accepted pairs and the reason each remaining pair was rejected."""
    kept, refused = [], []
    for old, new in proposed:
        added = negations(new) - negations(old)
        if added:
            refused.append([old, new, f"a removal says no absence: {sorted(added)[0]!r} added"])
        elif len(new.split()) > len(old.split()):
            refused.append([old, new, "longer than its old phrase: a removal only takes words out"])
        else:
            kept.append([old, new])
    return kept, refused


def spans(old, new):
    """The small changes inside a pair: each changed run of old's words with the next CONTEXT words, and the same in
    new ("Three curious bystanders" -> "Two curious bystanders"); none when the pair rewrites most of its words."""
    a, b = old.split(), new.split()
    blocks = difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
    changed = [op for op in blocks if op[0] != "equal"]
    if not changed or sum(i2 - i1 for _, i1, i2, _, _ in changed) > len(a) / 2:
        return []
    out = []
    for _, i1, i2, j1, j2 in changed:
        tail = a[i2:i2 + CONTEXT]
        if i2 > i1 and tail and b[j2:j2 + CONTEXT] == tail:
            out.append([" ".join(a[i1:i2] + tail), " ".join(b[j1:j2] + tail)])
    return out


def emptied(prompt, kept):
    """Mark a moved object's former position as empty unless a kept pair already does so.
    Extract the location from the changed words up to the next relation, stripping
    an initial preposition. Return the prompt and the extra replacement pair, if any."""
    if any("empty" in new.lower() for _, new in kept):
        return prompt, None
    for old, new in kept:
        a, b = ([w.strip(",.;:") for w in s.split()] for s in (old, new))     # "curb," is "curb": words added
        ops = [op for op in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if op[0] == "replace"]
        if not ops or new not in prompt:
            continue
        i1, i2 = ops[0][1], ops[-1][2]
        while i2 < len(a) and a[i2].lower() not in ENDS:
            i2 += 1
        words = a[i1 - 1 if i1 and a[i1 - 1].lower() in ("the", "a", "an") else i1:i2]
        while words and words[0].lower() in ENDS | {"of"}:
            words = words[1:]
        if not words or len(words) > EMPTIED:
            continue
        place = " ".join(words)
        core = new.rstrip(",.;")
        said = f"{core}, {place} now empty{new[len(core):]}"
        return prompt.replace(new, said, 1), [new, said]
    return prompt, None


def cased(old, new, prompt):
    """Match the original phrase's capitalization, preserving acronyms in the replacement."""
    at = prompt.lower().find(old.lower()) if old not in prompt else -1
    if at < 0:
        return old, new
    old, word = prompt[at:at + len(old)], (new.split() or [""])[0]
    if old[:1].isupper():
        return old, new[:1].upper() + new[1:]
    return old, new if word[1:] != word[1:].lower() else new[:1].lower() + new[1:]


def apply(prompt, proposed, most=MOST, skip=()):
    """Apply up to most matching pairs across the original prompt and propagate small edits.
    Skip pairs explicitly dropped by the caller. Never rewrite text inserted by an earlier
    pair. Return the new prompt, applied pairs and reasons for rejections."""
    kept, refused, out, skipped, put = [], [], prompt, set(skip), []

    def place(old, new):
        put.append(new)
        return out.replace(old, f"\0{len(put) - 1}\0")
    for old, new in proposed:
        old, new = cased(old, new, out)
        if most and len(kept) == most:
            refused.append([old, new, f"more than {most} pairs"])
        elif old == new or not old.strip():
            refused.append([old, new, "changes nothing"])
        elif old not in out:
            refused.append([old, new, "not in the prompt word for word"])
        else:
            out = place(old, new)
            kept.append([old, new])
    for old, new in [s for pair in kept for s in spans(*pair)]:
        if old in out and old not in skipped:
            out = place(old, new)
            kept.append([old, new])
    return re.sub("\0([0-9]+)\0", lambda m: put[int(m.group(1))], out), kept, refused


def cut_naming(prompt, phrase):
    """Remove sentences still naming the object and return the prompt and applied pairs.
    Preserve shot timestamps and avoid leaving a shot without a description."""
    said = sentences(prompt)
    cut = [[TIME.sub("", s), ""] for _, s in said if phrase in s]
    new, kept, _ = apply(prompt, cut, most=None)
    left = {shot for shot, s in sentences(new) if len(TIME.sub("", s).split()) > 3}
    if {shot for shot, s in said if phrase in s} - left:
        return prompt, []
    return re.sub(r"[ \t]{2,}", " ", new), kept


def pictured(prompt):
    """The prompt's sentences of its picture, not of its sound: [[shot, sentence], ...] as sentences gives them."""
    said = sentences(prompt)
    if any(shot for shot, _ in said):
        return [[shot, s] for shot, s in said if shot]
    return sentences(prompt[:next((m.start() for m in MARK.finditer(prompt) if m.start()), len(prompt))])


def cut_about(prompt, about):
    """The prompt without the sentences `about` (a removal's object: pictured's, said to concern it), the pairs that
    cut them, and the shots they are all of, left as they are. Cut whole rather than reworded: "a white speaker sits
    centered on a gray surface", reworded, still centered the frame on something, and with "minimalism and modern
    design" after it another product was drawn there."""
    said = pictured(prompt)
    left = {shot for shot, s in said if s not in about and len(TIME.sub("", s).split()) > 3}
    whole = {shot for shot, s in said if s in about} - left
    cut = [[TIME.sub("", s), ""] for shot, s in said if s in about and shot not in whole]
    new, kept, _ = apply(prompt, cut, most=None)
    return re.sub(r"[ \t]+(?=\n|$)", "", re.sub(r"[ \t]{2,}", " ", new)), kept, whole


def renamed(prompt, noun, name):
    """Rename remaining singular occurrences of the original noun and adjust articles.
    Return the prompt and pairs. Leave names containing the original noun unchanged."""
    if not noun or not name or re.search(rf"\b{re.escape(noun)}\b", name, re.I):
        return prompt, []
    pairs = []
    for m in re.finditer(rf"\b(?:(an?|An?)\s+)?{re.escape(noun)}\b", prompt, re.I):
        old = m.group(0)
        new = name[:1].upper() + name[1:] if old[:1].isupper() and not m.group(1) else name
        if m.group(1):
            article = "an" if name[:1].lower() in "aeiou" else "a"
            new = f"{article.capitalize() if m.group(1)[0].isupper() else article} {name}"
        if [old, new] not in pairs:
            pairs.append([old, new])
    out = prompt
    for old, new in sorted(pairs, key=lambda p: -len(p[0])):       # "a speaker" before a bare "speaker"
        out = re.sub(rf"\b{re.escape(old)}\b", new, out)
    return out, pairs


def sentences(prompt):
    """The prompt's sentences, each with the number of the shot whose text holds it ([Shot n] to the next mark; None
    before the first shot and in a section after them, as its sound): [[shot, sentence], ...]."""
    out, shot, at = [], None, 0
    for m in [*MARK.finditer(prompt), None]:
        text = prompt[at:m.start() if m else len(prompt)].strip()
        out += [[shot, s] for s in SENTENCE.split(text) if s]
        if m:
            shot, at = int(m.group(1)) if m.group(1) else None, m.end()
    return out


def forms(word):
    """The forms a prompt may say a noun in: as given, singular and plural ("fighter": fighter, fighters; "women":
    women, woman; "puppy": puppy, puppies)."""
    one = singular(word) or word
    many = PLURAL.get(one) or (one[:-1] + "ies" if re.search(r"[^aeiou]y$", one) else
                               one + ("es" if one.endswith(("s", "x", "ch", "sh")) else "s"))
    return {word, one, many}


def clauses(prompt, names, pairs=()):
    """The prompt's sentences about an edit's subject, to read beside its pairs: each that says one of `names` (in any
    of its forms, a whole word in any case) or holds a pair's old phrase, with its shot's number and, where the pairs
    change it, as they reword it: [{"shot", "text", "reworded"}, ...] in the prompt's order."""
    said = sorted({f for name in names for f in forms(name)}, key=len, reverse=True)
    named = re.compile(r"\b(?:" + "|".join(map(re.escape, said)) + r")\b", re.I) if said else None
    out = []
    for shot, text in sentences(prompt):
        if named and named.search(text) or any(old in text for old, _ in pairs):
            new = text
            for old, to in pairs:
                new = new.replace(old, to)
            out.append({"shot": shot, "text": text, **({"reworded": new} if new != text else {})})
    return out
