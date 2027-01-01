"""The edits of FreeDirector as one FreeVideo function: mark a place, say what to change.

A sentence is read by understand.py, which names one of the project's recipes; freedirector_layer.py carries that one over. A person
sees none of the recipes. WAYS is what a script or an assistant can ask for by name: edit(..., kind='mirror')."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def t(en, zh):
    return {'en': en, 'zh': zh}


INPUTS = [
    {'name': 'clip', 'type': 'video', 'label': t('Video', '视频')},
    {'name': 'where', 'type': 'move', 'of': 'clip', 'stay': True, 'label': t('Place', '哪里')},
    {
        'name': 'say',
        'type': 'text',
        'lines': 2,
        'main': True,
        'label': t('What to change', '要怎么改'),
        'placeholder': t('What to change, such as "make the teapot golden"', '要怎么改，例如“把茶壶改成金色的”'),
    },
    # the person's own agent, where one is linked: it finds what is not marked, and looks at what was made
    {'name': 'agent', 'type': 'agent', 'label': 'Agent'},
    {'name': 'span', 'type': 'range', 'of': 'clip', 'optional': True, 'label': t('Part of the video', '哪一段')},
    {
        'name': 'seed',
        'type': 'number',
        'default': 1,
        'min': 0,
        'max': 2147483647,
        'step': 1,
        'label': t('Seed', '种子'),
    },
]
NEEDS = ['words', 'was', 'each']

# What a person asks for -> the project's recipes for it in its own order, the next one for every "Try another way":
# (recipe, its try, what of FreeVideo's it needs).
WAYS = {
    # remove_by_layers and restyle_by_repair are its recipes for a clip it did not generate itself, the others are those for one it did
    'remove': [('remove_by_layers', 1, ['words']), ('remove', 1, []), ('remove', 2, []), ('remove', 3, [])],
    'move': [('move', attempt, ['words']) for attempt in (1, 2, 3, 4, 5)],
    'duplicate': [('duplicate', 1, ['words']), ('duplicate', 2, ['words']), ('duplicate', 3, ['words'])],
    'count': [('count', 1, []), ('count', 2, []), ('count', 3, [])],
    # its tries 1 and 2 look for the subject again half-way, which FreeVideo has no detector for
    'mirror': [('mirror', 3, [])],
    'replace': [
        ('restyle_by_repair', 1, ['words']),
        ('replace_shape', 1, ['words']),
        ('replace', 1, ['words', 'each']),
        ('replace_shape', 2, ['words']),
        ('replace', 2, ['words', 'each']),
    ],
    'look': [('look', 1, ['was']), ('replace', 1, ['words', 'each'])],
    'effect': [('effect', 1, ['was'])],
}
STEERED = {('move', 2), ('move', 5)}  # they only change how firmly the words for the thing are drawn in or out
WRONG = {
    'nothing_selected': t('Nothing is selected. Choose an object in the video.', '还没有选中东西，请在视频里选一样。'),
    'too_small': t(
        'The selected object is too small to edit. Choose more of it.', '选中的东西太小，改不了。请多选一些。'
    ),
    'other_length': t(
        'The selection and the video differ in length. Select it again.', '选区和视频长度不一样，请重新选。'
    ),
    'odd_size': t('This video size cannot be edited.', '这个尺寸的视频改不了。'),
}
EMPTY = t('Say what to change first', '请先写要怎么改')
UNCLEAR = t(
    'It is not clear what to change. Be more specific, such as "move the cup to the left".',
    '没看明白要怎么改。请写得具体一些，例如“把杯子移到左边”。',
)
NO_ROOM = t('There is no room on that side. Drag it to its new place.', '那一侧放不下，请把它拖到新位置。')
SAME = 'One natural, continuous shot. The place, its light, its colours and its style stay as they are.'


def scene(own, asked, phrase, written=''):
    """(the words to draw with, the words for the video as it is). A move keeps the video's own words; so does what came
    without a description, but never for a removal: they name what is to go. What the person wrote of the whole picture is taken as
    it stands: what is new is then marked in it where it is named so, else its first sentence is."""
    own = (own or '').strip()
    if written:
        at = written.lower().find(phrase.lower()) if phrase else -1
        return (
            written,
            ''
            if not phrase
            else written[at : at + len(phrase)]
            if at >= 0
            else re.split(r'(?<=[.!?。！？])\s*', written.strip())[0],
            own or SAME,
        )
    said = (
        (own if asked['kind'] == 'move' else '')
        or asked['scene' if asked['kind'] == 'remove' else 'after']
        or (SAME if asked['kind'] == 'remove' or phrase else own or SAME)
    )
    if (
        phrase and asked['kind'] == 'replace'
    ):  # what is new is said first, then the place: said last, or alone, it is often not drawn
        parts = re.split(r'(?<=[.!?])\s+', said)
        first = next((one for one in parts if phrase.lower() in one.lower()), None)
        said = ' '.join([first or phrase[0].upper() + phrase[1:] + '.'] + [one for one in parts if one != first])
        at = said.lower().index(phrase.lower())
        phrase = said[at : at + len(phrase)]  # as it stands there: the model looks for it in the words
    elif (
        phrase and phrase not in said
    ):  # a new look is drawn as the difference of two texts: their order stays the same
        said = said.rstrip('.') + '. ' + phrase[0].upper() + phrase[1:] + '.'
        phrase = phrase if phrase in said else phrase[0].upper() + phrase[1:]
    return said, phrase, own or SAME


def edit(given, context, kind=None):
    import freedirector_layer as layer
    import understand

    where, say = given['where'], (given.get('say') or '').strip()
    moved = isinstance(where, dict) and bool(where.get('dx') or where.get('dy'))
    if not (say or moved or kind):
        raise context.refuse(EMPTY, at='say')
    asked = understand.understood(say, moved, getattr(context, 'answer', None))
    asked['kind'] = kind or asked['kind']
    if not asked['kind']:
        raise context.refuse(UNCLEAR, at='say')
    span = given.get('span') or {}
    first = span.get('first') or 0
    seed = 1 if given.get('seed') is None else int(given['seed'])
    clip = context.video.open(given['clip'], first=first, count=span.get('count'), seed=seed)
    mask, entry, dy = where['from'] if isinstance(where, dict) else where, {}, 0.0
    phrase = ''
    if asked['kind'] in ('replace', 'look', 'effect'):
        phrase = asked['new'].strip().rstrip('.') or say.rstrip('.。')
    written = getattr(context, 'described', None) or ''
    prompt, phrase, was = scene(getattr(clip, 'prompt', None), asked, phrase, written)
    thing = understand.as_written(asked['thing'], prompt) if asked['kind'] in ('move', 'duplicate') else ''
    ways = [way for way in WAYS[asked['kind']] if thing or way[:2] not in STEERED]
    recipe, attempt, needs = ways[int(getattr(context, 'again', 0) or 0) % len(ways)]
    made = None
    try:
        if recipe == 'remove_by_layers' and asked['behind']:
            prompt, behind = layer.emptied(prompt, clip, mask, asked['behind'], first)
            entry['pull'] = [behind]
        if asked['kind'] in ('move', 'duplicate'):
            if thing:  # drawn in at its new place and out of its old one
                entry['phrase'] = thing
                if asked['kind'] == 'move':
                    entry['push'] = [thing]
            way = None
            if moved:
                way = where['dx'], where['dy']
            elif asked['toward']:
                way = layer.aside(clip, mask, asked['toward'], first)
            if way is None:
                raise context.refuse(NO_ROOM if asked['toward'] else UNCLEAR, at='where' if asked['toward'] else 'say')
            # whole cells: the project moves the picture and its noise by the same number of them
            height, width = clip.signal.shape[1:3]
            entry['dx'] = round(way[0] * width / clip.grid.width) / width
            dy = round(way[1] * height / clip.grid.height) / height
            if not entry['dx'] and not dy:
                raise context.refuse(NO_ROOM, at='where')
        if phrase:
            entry['phrase'] = phrase
        if recipe == 'replace':
            colour = asked['colour'] or '#808080'
            entry['rgb'] = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        made = layer.Edit(
            clip,
            mask,
            recipe,
            attempt=attempt,
            dy=dy,
            film=given['clip'],
            first=first,
            **entry,
        )
        out = made.run(context.video, prompt, was=was if 'was' in needs else None, can=needs)
    except layer.Cannot as error:
        if error.code in WRONG:
            raise context.refuse(WRONG[error.code], at='where' if error.at == 'where' else error.at) from None
        raise
    finally:
        if made:
            made.close()
    return {'video': out.save('video')}


def ask(given):
    """What FreeVideo's prompt model on this computer is asked before the run: what the sentence wants, and what is behind the thing."""
    import understand

    where, say = given.get('where') or {}, str(given.get('say') or '').strip()
    moved = bool(where.get('dx') or where.get('dy')) if isinstance(where, dict) else False
    if not where or not (say or moved):
        return None
    return [
        {
            'system': understand.QUESTION,
            'text': understand.question(say, now=str(given.get('clip') or ''), dragged=moved),
            'pictures': ['where'],
        },
        {'system': understand.BEHIND, 'text': understand.WHAT, 'pictures': ['where']},
    ]


def look(given, answer):
    """What the person's own agent is asked of the video that was made, in the project's words (check_place and check_change of
    freedirector/harness/verification/verify.py); None for a kind the project has no such questions for."""
    import freedirector_original as original
    import understand

    where = given.get('where') or {}
    moved = bool(where.get('dx') or where.get('dy')) if isinstance(where, dict) else False
    asked = understand.understood(str(given.get('say') or '').strip(), moved, answer)
    bare = lambda said: re.sub(
        r'^(?:the|a|an|his|her|their|its|my|your|our)\s+', '', said.strip().strip('.'), flags=re.I
    )
    kind, words = asked['kind'], dict(w=bare(asked['thing']), t=bare(asked['new']))
    verify = original.load().verify
    if kind not in ('remove', 'replace', 'look') or not words['w'] or kind != 'remove' and not words['t']:
        return None
    if kind == 'remove':
        questions, told = (
            verify.PLACE,
            'The first image is the original, the second the same picture with the {w} removed.',
        )
        must = ('still_there', 'new_thing', 'swapped', 'empty')
    else:
        if kind == 'look':
            kind = 'recolor' if set(words['t'].lower().split()) <= understand.COLOURS else 'restyle'
        questions, must = verify.CHANGE[kind], ('is_there', 'old_left', 'damage')
        told = (
            'The first image is the original, the second the edited one. The request was "' + verify.ASKED[kind] + '".'
        )
    return {
        'told': told.format(**words),
        'questions': [
            {'text': text.format(**words), 'good': 'yes' if sign > 0 else 'no', 'must': name in must}
            for name, (sign, text) in questions.items()
        ],
        'at': [1 / 6, 1 / 2, 5 / 6],
    }


def register(api):
    api.node(
        'modify',
        label=t('Edit video', '视频编辑'),
        kind='video-edit',
        video_model=NEEDS,
        inputs=INPUTS,
        ask=ask,
        again=True,
        look=look,
        described='after',
        outputs=[{'name': 'video', 'type': 'video', 'label': t('Video', '视频')}],
        run=edit,
    )
