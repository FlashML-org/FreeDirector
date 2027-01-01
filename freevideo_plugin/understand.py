"""What a sentence about one marked place asks for: which of the project's recipes, and the video in words as it should be afterwards.

FreeVideo's own prompt model on this computer reads the sentence (QUESTION, asked before the node runs). Where it gives no usable
answer the words alone decide (kind_of), and what they do not decide is said to the person, not guessed."""

import re

KINDS = ('remove', 'move', 'duplicate', 'count', 'mirror', 'replace', 'look', 'effect')
QUESTION = '''You read what a person says about ONE marked place in a video and answer with JSON only. If a picture is given, it is one frame of the video. Red lines with a black edge mark the thing: one line around it, or small circles on it. What is marked is always the whole thing the circles are on, the whole animal and not its wing or its eyes. The lines are not part of the video, never mention them.
Keys, in this order:
"thing": the marked thing as short English words
"kind": one of
 "remove" - the marked thing shall be gone
 "move" - the same thing shall stand somewhere else
 "duplicate" - the thing stays and one more like it shall appear at the place the person dragged to
 "count" - there shall be another number of these things (two, three, only one)
 "mirror" - turned left to right, facing the other way
 "replace" - a different object, animal or person shall be there instead
 "look" - the same thing keeps its shape, only its colour or material changes
 "effect" - fire, smoke, steam, light or glow is added to it
 "unclear" - it does not say what to change, or it asks for changes to two different things
"scene": always filled in. Two or three plain English sentences that describe the whole video as if the marked thing had never been in it, also when it is only moved: the place, everything else that is there, the light. Speak of the camera only if the words of the video now do. Say what is seen where the thing stands now, such as the bare floor or the wall behind it. Never name the marked thing or anything it wears, holds or does. Never write no, without, empty of, missing, gone or removed.
"new": for replace the new object, for look and effect what changes, as short English words; otherwise ""
"line": for replace one plain English sentence that begins with the new object as it looks and says where it is and what it does, such as "A small brown dog sits on the sofa."; if the marked thing is said to move, the new object moves the same way; it speaks of nothing that was there before; otherwise ""
"colour": the main colour of the new object as #rrggbb, or ""
"toward": "left", "right", "up" or "down" when the person names that direction; otherwise ""
"after": for remove "". For the others two or three plain English sentences that describe the whole video as it looks AFTER the change: same place, light and camera, the changed thing in full, with the words of "new" in it. The old look or old object is not named.
English only.'''

# Asked by itself about the same picture: as one more key of QUESTION it was never filled in, and the other answers changed.
BEHIND = '''You are shown one frame of a video. Red lines with a black edge mark one thing: one line around it, or small circles on it. Answer with JSON only, one key:
"behind": what the picture shows right behind that whole thing, just beside its outline: one thing only, as two to five plain English words, such as "tall green grass" or "white panelled wall". Never the marked thing or a part of it, never the lines.'''


WHAT = 'What is right behind the marked thing?'


def question(words, now='', dragged=False):
    """What is asked beside the picture: the video's own words and the person's sentence as it stands."""
    return '\n'.join(
        filter(
            None,
            [
                'The video now: ' + (now.strip() or 'see the picture'),
                'The person says: ' + words,
                'The person dragged it to another place.' if dragged else 'The person did not drag anything.',
            ],
        )
    )


WORDS = [  # the first that is found decides
    (
        'mirror',
        r'左右(翻|对调|反|调换|颠倒)|镜像|水平翻|\bmirror|\bflip|other way (round|around)|faces? the other way|swap sides',
    ),
    (
        'duplicate',
        r'复制|再(放|来|加|添)一?[个只辆条张把份]?|多(放|加)一|一样的|\banother\b|\bduplicate|\bcop(y|ies)\b|one more',
    ),
    (
        'remove',
        r'去掉|去除|删|拿走|移除|不要|消失|抹掉|擦掉|什么都没有|\bremove|\bdelete|\berase|get rid of|disappear|take (it |this |that |them )?(away|out)|\bvanish',
    ),
    (
        'effect',
        r'烧|着火|火焰|冒烟|烟雾?|发光|光晕|闪光|冒出?(蒸|热)?气|爆炸|\bfire|\bflame|\bburn|\bsmok|\bglow|\bsteam|\bsparks?\b|\bexplo|\blights? up',
    ),
    (
        'move',
        r'移到|移动|挪|往.{0,3}(左|右|上|下)|搬到|\bmove|\bshift|\bslide|\bnudge|\bput\b.*\b(here|there|left|right)\b',
    ),
    (
        'replace',
        r'换成.{0,8}[个只辆条张把盏位头棵](?!.{0,3}色(的|$))|换成.{0,8}[个只辆条张把盏位头棵].{0,3}色的.|\breplace|\bswap\b.*\bfor\b|\binto (a|an|the|some)\b|改成(一|机|别)|变成一',
    ),
    (
        'count',
        r'(变成|要有|有|改成)[两二三四五六七八九十]|只(留|剩)一|\b(two|three|four|five|six|seven|eight|nine|ten)\b',
    ),
    (
        'look',
        r'色|金的?|银的?|木头?的|皮的|哑光|材质|透明|做的|\bmade of\b|\bcolou?r|\b(red|blue|green|yellow|black|white|gold(en)?|silver|orange|purple|pink|brown|grey|gray|wood(en)?|metal(lic)?|glass|leather|matte|shiny)\b',
    ),
    ('replace', r'换成|变成'),
]


def kind_of(words, dragged=False):
    """The recipe the words alone name, or None. A thing that was dragged is moved, or there is one more of it."""
    words = words.strip().lower()
    found = [name for name, form in WORDS if re.search(form, words)]
    if dragged:
        return 'duplicate' if 'duplicate' in found else 'move'
    return found[0] if found else None


SPOKEN_OF = r"\b(gone|removed?|missing|absent|absence|no longer|not present|without|once (stood|was|sat)|used to|empty (space|spot|area) where|(space|spot|area|place) where)\b"
COLOURS = set(
    'red blue green yellow orange purple pink brown black white grey gray gold golden silver navy teal beige cream turquoise crimson scarlet violet deep dark light bright pale matte glossy colour color coloured colored and'.split()
)
PEOPLE = 'man men woman women person people boy girl figure him her he she'.split()


PLACED = r'\b(?:stands?|standing|sits?|sitting|lies|lying|rests?|is|are|walks?|walking|runs?|flies|flying|drives?|hangs?|moves?)\b[^.]*?\b(?:on|in|across|along|over|through|down|against|at|under)\b\s+(?:front of\s+|the (?:cent(?:er|re)|middle) of\s+)?((?:a|an|the|some|two|several)\b.*)$'

ASIDE = r'(?:the|a) (?:far |upper |lower |very )?(?:left|right|top|bottom|middle|cent(?:er|re)|foreground|background|distance|side|corner|edge|frame|picture|video)\b'


def unnamed(scene, thing):
    """The place without the thing: of a sentence that still speaks of it only where it stands is kept, "A chair stands on a
    wooden floor" is a wooden floor; one that speaks of its being gone is left out whole."""
    names = [word for word in re.findall('[a-z]{3,}', thing.lower()) if word not in ('the', 'and', 'with')]
    if set(names) & set(PEOPLE):
        names += PEOPLE
    form = SPOKEN_OF + ''.join(r'|\b%s(s|es)?\b' % re.escape(re.sub('(?<=[a-z]{3})s$', '', word)) for word in names)
    kept = []
    for one in re.split(r'(?<=[.!?])\s+', scene.strip()):
        place = (
            re.search(PLACED, one, re.IGNORECASE)
            if re.search(form, one, re.IGNORECASE) and not re.search(SPOKEN_OF, one, re.IGNORECASE)
            else None
        )
        one = 'There is ' + place.group(1) if place and not re.match(ASIDE, place.group(1), re.IGNORECASE) else one
        if one and not re.search(form, one, re.IGNORECASE):
            kept.append(one)
    return ' '.join(kept)


def alone(line):
    """The new thing's sentence by itself: the first one, without the half that says what stood there before."""
    first = re.split(r'(?<=[.!?])\s+', line.strip())[0]
    kept = re.split(
        r',?\s*\b(?:(?:positioned|placed|standing|sitting|located|exactly|right|just)\s+)*(?:where|replac(?:ing|es?)|in place of|instead of|in the (?:place|spot) (?:of|where))\b',
        first,
        flags=re.IGNORECASE,
    )[0].rstrip(' .,!')
    return kept + '.' if len(kept.split()) > 2 else ''


# The model likes to put a boat on water, whatever is there.
WATER = r'\b(?:water|waves?|sea|ocean|lake|river|pond|stream|harbou?r|canal)\b'
INSIDE = r'\b(?:grass|field|meadow|reeds?|bush(?:es)?|flowers?|leaves|crops?|snow|sand|water|sea|river|lake|pond|sky|clouds?|fog|mist|smoke)\b'


def put(line, new, behind):
    """The new thing's sentence, or a plain one that puts it where the old thing is when the model's puts it on water that is
    not seen there: asked for a boat on water where there is a meadow, the video shows neither."""
    behind = re.sub(r'^(?:the|a|an)\s+', '', behind.strip(' .').lower())
    if (
        not behind
        or len(behind.split()) > 8
        or not new
        or re.search(WATER, behind)
        or not re.search(
            r'\b(?:on|in|across|over|through|along)\s+(?:the\s+|a\s+)?(?:[a-z]+\s+)?' + WATER, line, re.IGNORECASE
        )
    ):
        return line
    return '%s %s the %s.' % (lies(new), 'in' if re.search(INSIDE, behind) else 'in front of', behind)


def there(new):
    new = re.sub(r'^(?:A|An|The|Some|One|Two|Three|Four|Five|Several|Many)\b', lambda word: word.group().lower(), new)
    many = re.match(r'(a|an|the|some|one|two|three|four|five|several|many)\b', new.lower()) or new.lower().endswith('s')
    return 'There is %s%s' % ('' if many else 'an ' if new[0].lower() in 'aeiou' else 'a ', new)


def lies(new):
    """Of a boat on land: told only that there is one, it hangs in the air where the bird was."""
    one = re.sub(r'^There is ', '', there(new))
    many = re.match(r'(two|three|four|five|several|many|some)\b', one.lower()) or not re.match(
        r'(a|an|the|one)\b', one.lower()
    )
    return '%s%s %s' % (one[0].upper(), one[1:], 'lie' if many else 'lies')


WORN = r'\b(?:shirts?|t-shirts?|blouses?|jackets?|coats?|sweaters?|hoodies?|jumpers?|vests?|suits?|dress(?:es)?|skirts?|trousers|pants|jeans|shorts|hats?|caps?|scar(?:f|ves)|gloves?|shoes?|boots?|glasses|uniforms?|kimonos?)$'


def worn(new, scene):
    """Clothes are on somebody: "There is a white shirt." hangs one in the air."""
    who = re.search(r'\b(?:man|woman|boy|girl|child)\b', scene, re.IGNORECASE)
    return 'The %s wears %s.' % (who.group().lower() if who else 'person', re.sub('^There (?:is|are) ', '', there(new)))


DOES = r'\s+(?:is|are|has|have|stands?|sits?|lies?|floats?|hangs?|rests?|walks?|runs?|flies|fly|moves?|drives?|grows?|parks?|faces?|appears?)\b'


def thing_only(new):
    """ "A large yellow dog stands in the yard." said where only the thing was asked for: the dog."""
    return re.split(DOES, new.strip().rstrip('.'), maxsplit=1)[0].rstrip(' ,')


def someone(words):
    return re.search(
        r'人|男|女|孩|他|她|\b(?:person|people|man|men|woman|women|boy|girl|guy|lady|kid|child|him|her|he|she)\b',
        words,
        re.IGNORECASE,
    )


def as_written(thing, text):
    """The words for the thing as they stand in the text, else its last word there, else ''."""
    for words in (thing.strip(), (thing.split() or [''])[-1]):
        found = re.search(r'\b%s\b' % re.escape(words), text, re.IGNORECASE) if words else None
        if found:
            return found.group()
    return ''


def understood(words, dragged, answer):
    """{kind, thing, scene, new, colour, toward, after}: the model's answer where it holds together, else what the words alone say."""
    if isinstance(answer, (list, tuple)):  # QUESTION and BEHIND, each answered or None
        first, second = (list(answer) + [None, None])[:2]
        answer = (
            dict(first, behind=second.get('behind', ''))
            if isinstance(first, dict) and isinstance(second, dict)
            else first
        )
    said = (
        {key: value.strip() for key, value in answer.items() if isinstance(value, str)}
        if isinstance(answer, dict)
        else {}
    )
    kind = said.get('kind')
    if kind == 'unclear':  # a side alone is enough for a move, but not beside a second wish
        one = [name for name, form in WORDS if re.search(form, words.lower())] == ['move'] and any(
            re.search(form, words.lower()) for form in SIDES.values()
        )
        kind = 'move' if dragged or one else None
    elif kind not in KINDS or dragged and kind not in ('move', 'duplicate'):
        said, kind = {}, kind_of(words, dragged)
    named = set(re.findall('[a-z]+', said.get('new', '').lower()))
    if kind == 'replace' and named and named <= COLOURS:
        kind = 'look'  # only its colour is another one
    if kind == 'duplicate' and not dragged:  # nobody said where the second one goes: the model finds the place
        kind = 'count'
    lower = words.lower()
    toward = (
        said.get('toward')
        if said.get('toward') in SIDES
        else next((side for side, form in SIDES.items() if re.search(form, lower)), None)
    )
    colour = said.get('colour', '')
    thing, new, after = said.get('thing', ''), thing_only(said.get('new', '')), said.get('after', '')
    if kind == 'replace' and thing and new and thing.lower().split()[-1] == new.lower().split()[-1] and someone(words):
        thing = 'person'  # it took what shall come for what is there, and would leave the person standing
    scene = unnamed(said.get('scene', ''), thing)
    if (
        kind == 'replace' and scene and new
    ):  # what is new, then the place; not `after`, which likes to say what it was before
        line = alone(said.get('line', ''))
        place = unnamed(scene, new.split()[-1])  # said once: said twice there may be two of them
        what = new.lower().split()[-1]
        before = (
            thing.split()[-1] if thing and thing.lower().split()[-1] != what else ''
        )  # a black cat for a white one is still a cat
        if not line or line != unnamed(line, before) or not re.search(r'\b%s' % re.escape(what), line, re.IGNORECASE):
            line = worn(new, said.get('scene', '')) if re.search(WORN, new, re.IGNORECASE) else there(new) + '.'
        after = ('%s %s' % (put(line, new, said.get('behind', '')), place)).strip()
    elif not after and scene and new:  # it named the change and left the whole out
        after = '%s The %s: %s.' % (scene, thing or 'thing', new)
    return dict(
        kind=kind,
        thing=thing,
        scene=scene,
        new=new,
        toward=toward,
        behind=re.sub(r'\s+', ' ', said.get('behind', '')).strip(' .'),
        colour=colour if re.fullmatch('#[0-9a-fA-F]{6}', colour) else '',
        after=after,
    )


SIDES = {
    'left': r'左|\bleft\b',
    'right': r'右|\bright\b',
    'up': r'往上|向上|上面|高一点|\bup\b|\bhigher\b',
    'down': r'往下|向下|下面|低一点|\bdown\b|\blower\b',
}


def aside(mask, toward):
    """(dx, dy) in shares of the picture for a move that only names a side: to a quarter of the way from that edge, by its own size at
    least; None where there is no room for it."""
    import numpy as np

    across = toward in ('left', 'right')
    seen = np.flatnonzero(mask.any(axis=(0, 1) if across else (0, 2)))
    if not len(seen):
        return None
    size, sign = mask.shape[2 if across else 1], -1 if toward in ('left', 'up') else 1
    low, high = seen[0] / size, (seen[-1] + 1) / size
    way = max(high - low, (low + high) / 2 - 0.25 if sign < 0 else 0.75 - (low + high) / 2)
    way = min(way, low if sign < 0 else 1 - high)
    if way < 0.6 * (high - low):
        return None
    return (sign * way, 0.0) if across else (0.0, sign * way)
