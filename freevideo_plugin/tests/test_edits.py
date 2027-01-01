"""python -m unittest discover freevideo_plugin/tests: no graphics card, no model."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import engine  # noqa: E402
import fake  # noqa: E402
import freedirector_layer as layer  # noqa: E402
import understand  # noqa: E402

PROMPT = 'A red ball lies on the grass in the sun.'


def engine_modules():
    return layer.original.load()


def selected(clip, x=400, moving=0):
    """An upright object of 120 x 200 pixels, going `moving` pixels to the right over the clip."""
    mask = np.zeros((clip.grid.frames, clip.grid.height, clip.grid.width), bool)
    for i in range(len(mask)):
        left = x + round(moving * i / len(mask))
        mask[i, 200:400, left : left + 120] = True
    return mask


def cells(area):
    return round(float(area.mean()), 4)


class Edits(unittest.TestCase):
    def draw(
        self,
        kind=None,
        moving=0,
        still=True,
        where=None,
        clip=None,
        say='x',
        answer=None,
        again=0,
        described=None,
        **given,
    ):
        clip = clip or fake.Clip(still=still)
        self.signal, self.noise = clip.signal.copy(), clip.noise.copy()
        video, context = fake.Video(clip), None
        context = fake.Context(video)
        context.answer, context.again = (
            answer
            or (
                dict(
                    kind=kind, after=PROMPT, scene=PROMPT, new='red' if kind == 'look' else 'red ball', colour='#c03028'
                )
                if kind
                else None
            ),
            again,
        )
        context.described = described
        self.video, self.pictures = (
            video,
            np.random.default_rng(0).integers(0, 255, (clip.grid.frames, 544, 960, 3), np.uint8),
        )
        pictures, layer.pictures = layer.pictures, lambda *a, **k: self.pictures
        where = selected(clip, moving=moving) if where is None else where
        if not isinstance(where, dict):
            where = {'from': where, 'to': where, 'dx': 0, 'dy': 0}  # marked and not dragged, as the page sends it
        try:
            out = self.node['run'](dict(dict(clip='clip.mp4', where=where, say=say), **given), context)
        finally:
            layer.pictures = pictures
        self.assertEqual(out, {'video': 'video.mp4'})
        self.clip, self.asked, self.made = clip, video.made.asked, video.made
        outside = ~self.asked['area']
        np.testing.assert_array_equal(clip.signal[outside], self.signal[outside])
        np.testing.assert_array_equal(clip.noise[outside], self.noise[outside])
        return self.asked

    @classmethod
    def setUpClass(cls):
        api = fake.Api()
        engine.register(api)
        cls.nodes, cls.node = api.nodes, api.nodes['modify']

    def test_one_function_with_a_place_and_a_sentence(self):
        self.assertEqual(list(self.nodes), ['modify'])
        self.assertEqual([row['name'] for row in self.node['inputs']], ['clip', 'where', 'say', 'agent', 'span'])
        for words in self.node['inputs'][2]['placeholder'].values():
            self.assertLessEqual(len(words), 30)  # FreeVideo cuts a longer one

    def film(self, travel, pan=0):
        """A dark box with a shadow below it crosses a room: (pictures, masks, the room)."""
        room = (np.random.default_rng(3).integers(60, 220, (16, 31, 3)).astype(np.uint8)).repeat(16, 0).repeat(16, 1)
        frames, masks = np.repeat(room[None, :, :480], 39, 0), np.zeros((39, 256, 480), bool)
        for i, (frame, mask) in enumerate(zip(frames, masks)):
            left = 40 + travel * i // 38
            frame[:] = np.roll(room, -pan * i, 1)[:, :480]
            frame[200:216, left : left + 90] = frame[200:216, left : left + 90] * 0.6
            frame[80:200, left : left + 80] = 20
            mask[80:200, left : left + 80] = True
        return frames, masks, room[:, :480]

    def test_the_model_is_asked_what_is_wanted_and_what_is_behind(self):
        said = self.node['ask'](dict(clip='A man walks.', where=dict(dx=0, dy=0), say='去掉他', again=0))
        self.assertEqual([one['pictures'] for one in said], [['where'], ['where']])
        self.assertIn('去掉他', said[0]['text'])
        self.assertIn('A man walks.', said[0]['text'])
        self.assertIn('did not drag', said[0]['text'])
        self.assertLess(sum(len(one['system'].encode()) for one in said), 8192)
        for one in said:
            self.assertIn('Red lines with a black edge', one['system'])  # as FreeVideo draws them around a selection
        self.assertIn('dragged it', self.node['ask'](dict(clip='', where=dict(dx=0.2, dy=0), say=''))[0]['text'])
        for nothing in (dict(clip='', where=dict(dx=0, dy=0), say=' '), dict(clip='', where=None, say='去掉')):
            self.assertIsNone(self.node['ask'](nothing))
        self.assertTrue(self.node['again'])

    def test_what_the_person_wrote_of_the_whole_picture_is_drawn_as_it_stands(self):
        written = 'A yard at dusk; a Red Ball lies there.  Rain falls'
        for kind in engine.WAYS:
            for again in range(len(engine.WAYS[kind])):
                for words in (written, 'A yard at dusk.'):
                    if kind in ('move', 'duplicate'):
                        continue
                    with self.subTest(kind=kind, again=again, words=words):
                        self.assertEqual(self.draw(kind, again=again, described=words)['prompt'], words)

    def test_an_answer_that_takes_the_new_for_the_old_or_says_a_whole_sentence(self):
        said = understand.understood(
            '把这个人换成一只大黄狗',
            False,
            dict(
                kind='replace',
                thing='dog',
                new="A large yellow dog stands in the yard, facing the door.",
                line='A large yellow dog stands in the yard.',
                scene='A man in a dark coat walks across a sunlit yard. The walls are old.',
            ),
        )
        self.assertEqual((said['thing'], said['new']), ('person', 'A large yellow dog'))
        self.assertTrue(said['after'].startswith('A large yellow dog stands in the yard. '), said['after'])
        self.assertNotRegex(said['after'], r'\bman\b|coat|There is A')
        self.assertEqual(
            understand.understood(
                '把猫变成黑猫', False, dict(kind='replace', thing='cat', new='black cat', scene='A room. A green wall.')
            )['thing'],
            'cat',
        )
        for new in ('small red boat', 'a house with a red door', 'dark blue denim', 'two standing lamps'):
            self.assertEqual(understand.thing_only(new), new)

    def test_the_sentence_of_the_new_thing_is_kept_or_said_plainly(self):
        for words, thing, new, line, scene, first in (
            (
                '换成一辆白色的面包车',
                'car',
                'A white van',
                'A white van is parked on the left side of the street, replacing the red car. It faces the same way.',
                'A red car is parked on a street. The houses are of brick.',
                'A white van is parked on the left side of the street. ',
            ),
            (
                '换成一辆白色的面包车',
                'car',
                'A white van',
                'The red car is now a white van.',
                'The houses are of brick.',
                'There is a white van. ',
            ),
            (
                '把猫变成黑猫',
                'cat',
                'A black cat',
                'A black cat walks along the floor.',
                'A white cat walks along a floor. The wall is green.',
                'A black cat walks along the floor. ',
            ),
            (
                '换成一件白衬衫',
                'shirt',
                'a white shirt',
                'A woman stands in a park.',
                'A woman stands in a park. She is wearing a red shirt.',
                'The woman wears a white shirt. ',
            ),
        ):
            with self.subTest(words=words, line=line):
                said = understand.understood(
                    words, False, dict(kind='replace', thing=thing, new=new, line=line, scene=scene)
                )
                self.assertTrue(said['after'].startswith(first), said['after'])
                self.assertNotIn('red', said['after'])

    def test_remove_draws_the_empty_place_over_its_background_as_the_project_does_for_a_clip_from_outside(self):
        answer = dict(kind='remove', thing='red ball', scene='Green grass lies in the sun.', behind='tall wet reeds')
        asked = self.draw(answer=answer)
        self.assertAlmostEqual(asked['start'], 0.98824, 4)
        (word,) = asked['words']
        self.assertIn('tall wet reeds', word['text'])
        self.assertEqual(
            asked['prompt'], 'Green grass lies in the sun. In the middle of the frame is %s.' % word['text']
        )
        self.assertAlmostEqual(word['strength'], np.exp(2), 3)
        self.assertTrue(word['area'][:, 14:24, 26:31].all())
        self.assertGreater(
            np.abs(self.clip.signal - self.signal)[:, 14:24, 26:31].mean(), 0.1
        )  # nothing of it is left below
        self.assertFalse(self.draw('remove')['words'])  # nobody said what is behind it

    def test_a_moved_things_words_go_along(self):
        clip = fake.Clip()
        clip.prompt = 'A shiny red ball lies on the grass.'
        where = {'from': selected(clip), 'to': None, 'dx': 320, 'dy': 0}
        answer = dict(kind='move', thing='red ball', scene='Grass.', after='')
        words = self.draw(answer=answer, clip=clip, where=where)['words']
        self.assertEqual({word['text'] for word in words}, {'red ball'})
        drawn_in, out = (next(w['area'] for w in words if (w['strength'] > 1) is more) for more in (True, False))
        self.assertTrue(drawn_in[:, 14:24, 46:51].all())
        self.assertTrue(out[:, 14:24, 27:30].all())
        self.assertFalse((drawn_in & out).any())
        firmer = self.draw(answer=answer, clip=clip, where=where, again=1)['words']  # its second try: a firmer pull
        self.assertGreater(max(w['strength'] for w in firmer), max(w['strength'] for w in words))
        self.assertAlmostEqual(
            self.draw('move', where=where, again=1)['start'], layer.level(3), 4
        )  # no words: its third

    def test_remove_behind_a_still_camera_takes_the_clips_own_background(self):
        asked = self.draw('remove', moving=400, again=1)
        self.assertAlmostEqual(asked['start'], 0.98824, 4)
        held = asked['area'] & (asked['redraw'] == 0)
        self.assertGreater(held.sum(), 0)  # shown at another time: put there, not drawn
        self.assertLess(
            np.abs(self.clip.signal[held] - self.signal.mean(0, keepdims=True).repeat(12, 0)[held]).max(), 0.1
        )
        np.testing.assert_allclose(self.clip.noise[held], self.noise[held], atol=1e-5)

    def test_remove_where_nothing_was_ever_seen_copies_from_nearby(self):
        asked = self.draw('remove', still=False, again=1)
        self.assertGreater(np.abs(self.clip.signal - self.signal)[asked['area']].mean(), 0.1)

    def test_move_takes_the_picture_and_its_noise_along(self):
        clip = fake.Clip()
        asked = self.draw('move', again=0, where={'from': selected(clip), 'to': None, 'dx': 320, 'dy': 0})
        self.assertAlmostEqual(asked['start'], 0.97297, 4)
        old, new = (slice(None), slice(14, 24), slice(26, 31)), (slice(None), slice(14, 24), slice(46, 51))
        np.testing.assert_allclose(self.clip.noise[new], self.noise[old], atol=1e-3)
        np.testing.assert_allclose(self.clip.signal[new], self.signal[old], atol=0.05)
        self.assertGreater(np.abs(self.clip.signal[old] - self.signal[old]).mean(), 0.1)

    def test_move_goes_up_and_down_too(self):
        clip = fake.Clip()
        self.draw('move', again=0, where={'from': selected(clip), 'to': None, 'dx': 160, 'dy': -96})
        old, new = (slice(None), slice(14, 24), slice(26, 31)), (slice(None), slice(8, 18), slice(36, 41))
        np.testing.assert_allclose(self.clip.noise[new], self.noise[old], atol=1e-3)

    def test_count_changes_nothing_but_the_noise_and_only_on_a_second_try(self):
        self.draw('count')
        np.testing.assert_allclose(self.clip.noise, self.noise, atol=1e-3)
        self.draw('count', again=1)
        np.testing.assert_allclose(self.clip.signal, self.signal, atol=0.05)
        self.assertGreater(np.abs(self.clip.noise - self.noise)[self.asked['area']].mean(), 0.5)

    def test_another_keeps_the_first(self):
        clip = fake.Clip()
        asked = self.draw('duplicate', again=0, where={'from': selected(clip), 'to': None, 'dx': 320, 'dy': 0})
        self.assertFalse(asked['area'][:, 14:24, 26:31].any())
        np.testing.assert_allclose(self.clip.noise[:, 14:24, 46:51], self.noise[:, 14:24, 26:31], atol=1e-3)

    def test_swap_sides(self):
        self.draw('mirror')
        np.testing.assert_allclose(self.clip.noise[:, 14:24, 29:34], self.noise[:, 14:24, 26:31][:, :, ::-1], atol=1e-3)

    def test_replace_draws_the_new_thing_from_noise_in_the_place_of_the_old_one(self):
        asked = self.draw('replace')
        self.assertEqual((asked['start'], asked['each']), (1, None))
        (word,) = asked['words']
        self.assertEqual(word['text'], 'red ball')
        self.assertAlmostEqual(word['strength'], np.exp(2), 3)
        self.assertTrue(word['area'][:, 14:24, 26:31].all())
        np.testing.assert_array_equal(self.clip.signal, self.signal)

    def test_replace_gives_the_new_thing_room_and_the_next_way_keeps_its_place(self):
        asked = self.draw('replace', again=1)
        self.assertIsNone(asked['each'])
        self.assertEqual([w['text'] for w in asked['words']], ['red ball'])
        asked = self.draw('replace', again=2)  # its outline kept, its colours painted in and locked
        self.assertAlmostEqual(asked['words'][0]['strength'], np.exp(3), 3)
        later = {round(after, 3): (inside, outside) for after, inside, outside in self.made.seen}
        self.assertEqual(
            [inside > 0 for inside, _ in later.values()], [False, False, False, True, True, True]
        )  # steps 1-3 as they are, held from 4 on
        self.assertEqual({outside for _, outside in later.values()}, {0.0})

    def test_a_new_look_asks_twice_and_leaves_the_state_alone(self):
        for kind in ('look', 'effect'):
            clip = fake.Clip()
            clip.prompt = 'A green ball lies on the grass in the sun.'
            asked = self.draw(kind, clip=clip)
            self.assertEqual((asked['was'], asked['prompt']), (clip.prompt, PROMPT))
            np.testing.assert_array_equal(self.clip.signal, self.signal)

    def test_every_way_of_every_kind(self):
        clip = fake.Clip()
        self.assertEqual(
            {way[0] for ways in engine.WAYS.values() for way in ways},
            {'remove', 'move', 'duplicate', 'count', 'mirror', 'replace', 'replace_shape', 'look', 'effect'}
            | {'remove_by_layers', 'restyle_by_repair'},
        )
        for kind, ways in engine.WAYS.items():
            for again in range(len(ways) + 1):
                where = (
                    {'from': selected(clip), 'to': None, 'dx': 320, 'dy': 0} if kind in ('move', 'duplicate') else None
                )
                with self.subTest(kind=kind, again=again):
                    self.draw(kind, again=again, where=where)
                    self.assertEqual(self.video.seed, 1 + again)  # asked for once more, it is drawn from another seed

    def test_what_a_person_is_told(self):
        clip = fake.Clip()
        for given, words in (
            (dict(where=np.zeros((39, 544, 960), bool)), 'Nothing is selected'),
            (dict(where=selected(clip)[:30]), 'differ in length'),
        ):
            with self.assertRaisesRegex(fake.Refusal, words):
                self.draw('remove', **given)
        with self.assertRaisesRegex(fake.Refusal, 'what to change first'):
            self.draw(say=' ')
        for given in (
            dict(say='nicer please'),
            dict(say='nicer please', answer=dict(kind='unclear')),
            dict(say='move it'),
        ):
            with self.assertRaisesRegex(fake.Refusal, 'not clear'):
                self.draw(**given)
        with self.assertRaisesRegex(fake.Refusal, 'no room'):
            self.draw(say='move it left', where=selected(clip, x=20))

    def test_a_side_named_in_words_is_as_good_as_a_drag(self):
        self.draw(say='把它移到右边', again=0)
        old, new = (slice(None), slice(14, 24), slice(26, 31)), (slice(None), slice(14, 24), slice(42, 47))
        np.testing.assert_allclose(self.clip.noise[new], self.noise[old], atol=1e-3)

    def test_a_drag_needs_no_words(self):
        clip = fake.Clip()
        self.draw(say='', again=0, where={'from': selected(clip), 'to': None, 'dx': 320, 'dy': 0})
        np.testing.assert_allclose(self.clip.noise[:, 14:24, 46:51], self.noise[:, 14:24, 26:31], atol=1e-3)

    def test_without_an_answer_the_words_decide(self):
        """The video's own words stand in for the description, but never for a removal: they name the thing."""
        clip = fake.Clip()
        clip.prompt = 'A blue vase on a table.'
        self.assertEqual(self.draw(say='去掉它', clip=clip)['prompt'], engine.SAME)
        self.assertEqual(self.draw(say='变成两个', clip=clip)['prompt'], clip.prompt)
        asked = self.draw(say='replace it with a bear', clip=clip)
        self.assertTrue(asked['prompt'].startswith('Replace it with a bear.'))

    def test_the_place_without_the_thing_never_names_it(self):
        for thing, scene, kept in (
            (
                'lighthouse',
                'A shore at sunset. A small house sits beside the empty space where the lighthouse once stood. The camera is still.',
                'A shore at sunset. The camera is still.',
            ),
            (
                'man',
                'A kitchen with a window. A man sits at a table. The man is now gone, leaving only the table. A lamp lights the room.',
                'A kitchen with a window. There is a table. A lamp lights the room.',
            ),
            ('crates', 'A wet roof at night. A stack of wooden crates is on the right.', 'A wet roof at night.'),
            (
                'chair',
                'A wooden chair stands on a light wooden floor in a room with white walls. The camera looks at the chair.',
                'There is a light wooden floor in a room with white walls.',
            ),
            ('bus', 'A busy street. Rain falls.', 'A busy street. Rain falls.'),
            (
                'glass of water',
                'A table by a window. It is empty, with nothing on it.',
                'A table by a window. It is empty, with nothing on it.',
            ),
            ('wolf', 'The wolf is no longer present.', ''),
        ):
            with self.subTest(thing=thing):
                self.assertEqual(understand.unnamed(scene, thing), kept)
        self.assertEqual(
            self.draw('remove', answer=dict(kind='remove', thing='vase', scene='A bare table. The vase is gone.'))[
                'prompt'
            ],
            'A bare table.',
        )
        self.assertEqual(
            self.draw('remove', answer=dict(kind='remove', thing='vase', scene='The vase is gone.'))['prompt'],
            engine.SAME,
        )

    def test_another_colour_is_a_new_look_not_another_thing(self):
        for new, kind in (
            ('deep blue', 'look'),
            ('red', 'look'),
            ('red ball', 'replace'),
            ('goldfish', 'replace'),
            ('', 'replace'),
        ):
            self.assertEqual(
                understand.understood('x', False, dict(kind='replace', thing='coat', new=new))['kind'], kind, new
            )

    def test_what_is_new_is_said_first_but_a_new_look_keeps_the_order(self):
        after = 'A green meadow in the sun. A red Ball lies on it. The camera is still.'
        asked = self.draw('replace', again=0, answer=dict(kind='replace', thing='dog', new='red ball', after=after))
        self.assertEqual(asked['prompt'], 'A red Ball lies on it. A green meadow in the sun. The camera is still.')
        self.assertEqual([w['text'] for w in asked['words']], ['red Ball'])
        asked = self.draw('replace', answer=dict(kind='replace', thing='dog', new='red ball', after='A green meadow.'))
        self.assertEqual(asked['prompt'], 'Red ball. A green meadow.')
        asked = self.draw(
            'look', answer=dict(kind='look', thing='ball', new='red ball', after=after.replace('Ball', 'ball'))
        )
        self.assertEqual(asked['prompt'], after.replace('Ball', 'ball'))

    def test_a_change_named_without_the_whole(self):
        asked = self.draw(
            answer=dict(
                kind='replace',
                thing='can',
                scene='A bright kitchen. A can stands there.',
                new='orange juice',
                after=None,
            )
        )
        self.assertEqual(asked['prompt'], 'There is an orange juice. A bright kitchen.')

    def test_the_new_thing_is_said_in_a_line_of_its_own(self):
        scene = 'A sunny room with a wooden floor. A cat sits by the window. Light falls on the wall.'
        for line, scene_, wanted in (
            (
                'A small cat sits on the floor.',
                scene,
                'A small cat sits on the floor. A sunny room with a wooden floor. Light falls on the wall.',
            ),
            (
                'The dog is replaced by a cat.',
                scene,
                'There is a small cat. A sunny room with a wooden floor. Light falls on the wall.',
            ),
            (
                'A small cat sits on the floor.',
                'A dog lies in a room. Light falls on the wall.',
                'A small cat sits on the floor. There is a room. Light falls on the wall.',
            ),
        ):
            said = understand.understood(
                '换成一只小猫',
                False,
                dict(
                    kind='replace',
                    thing='dog',
                    new='small cat',
                    line=line,
                    scene=scene_,
                    after='The dog is now a small cat.',
                ),
            )
            self.assertEqual(said['after'], wanted)

    def test_what_a_sentence_in_two_languages_means(self):
        for words, kind, toward in (
            ('往左边挪一点', 'move', 'left'),
            ('slide it to the right a bit', 'move', 'right'),
            ('去掉椅子，再往左挪', None, 'left'),
            ('好看一点', None, None),
        ):
            said = understand.understood(words, False, dict(kind='unclear'))
            self.assertEqual((said['kind'], said['toward']), (kind, toward), words)
        for line, behind, starts in (
            (
                'A small red boat floats gently on the water, facing the viewer.',
                'green grass field',
                'A small red boat lies in the green grass field.',
            ),
            ('A small red boat floats gently on the calm water.', 'calm river', 'A small red boat floats'),
            ('A stone windmill stands on the rocky shore, facing the sea.', 'white house', 'A stone windmill stands'),
            ('A small red boat floats on the water.', '', 'A small red boat floats'),
        ):
            new = 'stone windmill' if 'windmill' in line else 'small red boat'
            self.assertTrue(
                understand.understood(
                    '换成',
                    False,
                    dict(
                        kind='replace',
                        thing='bird',
                        new=new,
                        line=line,
                        scene='A wide field under a clear sky.',
                        behind=behind,
                    ),
                )['after'].startswith(starts),
                line,
            )
        boat = dict(
            kind='replace',
            thing='bird',
            new='small red boat',
            line='A small red boat floats on the water.',
            scene='A wide field under a clear sky.',
        )
        self.assertEqual(
            [understand.lies(new) for new in ('two red boats', 'an old canoe', 'ducks')],
            ['Two red boats lie', 'An old canoe lies', 'Ducks lie'],
        )
        for answer, starts in (
            ((boat, dict(behind='tall grass')), 'A small red boat lies in the tall grass.'),
            ([boat, None], 'A small red boat floats'),
            ([boat, dict(behind=3)], 'A small red boat floats'),
        ):
            self.assertTrue(understand.understood('换成', False, answer)['after'].startswith(starts))
        self.assertEqual(
            understand.understood('去掉这只鸟', False, [None, dict(behind='tall grass')])['kind'], 'remove'
        )
        self.assertEqual(
            understand.understood('换成一只柴犬', False, dict(kind='replace', thing='cat', new='柴犬'))['kind'],
            'replace',
        )

    def test_answers_that_do_not_hold_together(self):
        clip = fake.Clip()
        there = {'from': selected(clip), 'to': None, 'dx': 320, 'dy': 0}
        for answer in ('remove', dict(kind='sing'), dict(kind=['remove']), dict(kind='remove', after=7), {}):
            with self.subTest(answer=answer):
                self.assertEqual(self.draw(say='remove it', answer=answer)['prompt'], engine.SAME)
        self.draw(
            say='here', again=0, where=there, answer=dict(kind='remove')
        )  # it was dragged: a move, whatever is said of it
        np.testing.assert_allclose(self.clip.noise[:, 14:24, 46:51], self.noise[:, 14:24, 26:31], atol=1e-3)

    def test_drawn_in_another_size_and_longer_than_the_video(self):
        for shown in ((30, 1088, 1920), (39, 360, 640)):
            clip = fake.Clip(shown=shown)
            where = np.zeros(shown, bool)
            where[:, shown[1] * 14 // 34 : shown[1] * 24 // 34, shown[2] * 26 // 60 : shown[2] * 31 // 60] = True
            before = clip.noise.copy()
            self.draw('move', again=0, clip=clip, where={'from': where, 'to': None, 'dx': shown[2] // 3, 'dy': 0})
            np.testing.assert_allclose(clip.noise[:, 14:24, 46:51], before[:, 14:24, 26:31], atol=1e-3)


class Said(unittest.TestCase):
    def test_what_is_new_is_said_without_what_was_there(self):
        for line, wanted in (
            (
                'A stone windmill stands on the shore. It is positioned where the lighthouse was.',
                'A stone windmill stands on the shore.',
            ),
            (
                'A small red boat floats on the water, positioned where the bird was.',
                'A small red boat floats on the water.',
            ),
            ('A dog sits on the sofa.', 'A dog sits on the sofa.'),
            ('Where it was.', ''),
            ('', ''),
        ):
            self.assertEqual(understand.alone(line), wanted)


class Films(unittest.TestCase):
    def test_a_film_is_read_at_24_a_second_from_any_frame_on(self):
        import av
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            for rate in (24, 30):
                path = folder + '/film-%d.mkv' % rate
                with av.open(path, 'w') as file:
                    stream = file.add_stream('ffv1', rate=rate)
                    stream.width, stream.height, stream.pix_fmt = 64, 32, 'gray'
                    for i in range(rate * 2):
                        for packet in stream.encode(
                            av.VideoFrame.from_ndarray(np.full((32, 64), i * 2, np.uint8), format='gray')
                        ):
                            file.mux(packet)
                    for packet in stream.encode():
                        file.mux(packet)
                got = layer.pictures(path, 22, 12, 'gray')[:, 0, 0] // 2
                self.assertEqual(got.tolist(), [int((12 + i + 0.01) / 24 * rate) for i in range(22)])
                self.assertEqual(len(layer.pictures(path, 48, 0, 'gray')), 48)
                with self.assertRaises(layer.Cannot):
                    layer.pictures(path, 90, 0, 'gray')


class Looked(unittest.TestCase):
    def test_what_is_asked_of_a_finished_video_is_the_projects_own(self):
        verify = engine_modules().verify
        asked = lambda **answer: engine.look(dict(say='x', where={}), dict(dict(scene='', new='', colour=''), **answer))
        gone = asked(kind='remove', thing='the green chair')
        self.assertEqual(
            [q['text'] for q in gone['questions']], [q.format(w='green chair') for _, q in verify.PLACE.values()]
        )
        self.assertEqual([q['good'] for q in gone['questions']], ['no', 'no', 'no', 'yes', 'no', 'yes'])
        self.assertEqual([q['must'] for q in gone['questions']], [True] * 4 + [False] * 2)
        for new, change in (('golden', 'recolor'), ('wooden', 'restyle')):
            look = asked(kind='look', thing='teapot', new=new)
            self.assertIn(verify.ASKED[change].format(w='teapot', t=new), look['told'])
        self.assertEqual(len(asked(kind='replace', thing='teapot', new='a brown bear')['questions']), 4)
        for kind in ('move', 'duplicate', 'effect', 'count', 'mirror'):
            self.assertIsNone(asked(kind=kind, thing='teapot', new='steam'), kind)
        self.assertIsNone(engine.look(dict(say='remove it', where={}), None))  # nobody said what it is


class Apart(unittest.TestCase):
    def test_the_repository_is_the_plugin(self):
        root = HERE.parent.parent
        about = json.loads((root / 'plugin.json').read_text(encoding='utf-8'))
        names = [about['engine']['entry'], about['icon']]
        for row in about['workflows']:
            names += [row['file'], row['picture']] + [one['file'] for one in row['media'].values()]
        for name in names:
            self.assertTrue((root / name).is_file(), name)

    def test_only_its_own_copy_of_the_project_is_imported(self):
        root = HERE.parent.parent
        code = (
            'import os, sys; import freedirector_original as o; before = sys.path[:]; p = o.load(); '
            'assert sys.path == before, sys.path; assert os.environ["FREEDIRECTOR_HOME"] == sys.argv[1]; '
            'print("\\n".join(m.__file__ for n, m in sys.modules.items() '
            'if n.startswith("freedirector.") and getattr(m, "__file__", None)))'
        )
        with tempfile.TemporaryDirectory() as home:  # another FreeDirector on this computer, with its models
            (Path(home) / 'models' / 'vdn-minimax-h3' / 'src').mkdir(parents=True)
            (Path(home) / 'models' / 'sam3-site').mkdir()
            done = subprocess.run(
                [sys.executable, '-c', code, home],
                capture_output=True,
                text=True,
                env=dict(os.environ, PYTHONPATH=str(HERE.parent), FREEDIRECTOR_HOME=home),
            )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(done.stdout)
        for name in done.stdout.splitlines():
            self.assertTrue(Path(name).resolve().is_relative_to(root), name)

    def test_the_levels_are_those_of_the_projects_scheduler(self):
        self.assertEqual(
            [round(layer.level(k), 5) for k in range(9)],
            [1.0, 0.98824, 0.97297, 0.95238, 0.92308, 0.87805, 0.8, 0.63158, 0.0],
        )


if __name__ == '__main__':
    unittest.main()
