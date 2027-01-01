# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Rewording."""
import json
import unittest
from unittest import mock

from freedirector import edit
from freedirector.harness import ToolError, call, client
from freedirector.harness.targeting import rewording

SUBJECT = "Three curious bystanders in dark hooded raincoats"
CLAUSE = SUBJECT + " jog around a fountain and wave to a friend in a red jacket."
PROMPT = f"[Shot 1] {CLAUSE} [Shot 2] At 00:00.667, {SUBJECT} pass a tree."
PAIRS = json.dumps([[CLAUSE, CLAUSE.replace("Three", "Two")], ["an absent phrase", "another phrase"]])


class Fuller(unittest.TestCase):
    def test_a_new_thing_is_said_with_its_visible_parts_and_only_when_the_answer_begins_with_it(self):
        self.assertEqual(rewording.bare("a red alarm clock"), "red alarm clock")
        self.assertEqual(rewording.bare("The clock"), "clock")
        full = "a red alarm clock with a round white dial and two bells on top"
        self.assertEqual(rewording.fuller("red alarm clock", f'"{full}."'), full[2:])     # the words' own article: none
        self.assertEqual(rewording.fuller("a red alarm clock", full), full)
        for answer in ("a bedside clock with a dial", None, "a red alarm clock " + "and a bell " * rewording.FULLER_MOST):
            self.assertEqual(rewording.fuller("a red alarm clock", answer), "a red alarm clock")

    def test_what_the_empty_place_shows_is_never_pushed_out_of_it(self):

        things = ["a wooden-framed window", "two leafy plants", "a grey cat"]
        self.assertEqual(rewording.not_of(things, "the plain empty wooden window frame, with a plant continuing behind it"),
                         ["a grey cat"])
        self.assertEqual(rewording.not_of(things, None), things)


class Pairs(unittest.TestCase):
    def test_every_pair_is_read_and_a_truncated_last_one_dropped(self):
        self.assertEqual(len(rewording.pairs(PAIRS)), 2)
        cut = '[["rough scaly hide", "glossy plastic surface"], ["the monster\'s shadow sweeps across them"'
        self.assertEqual(rewording.pairs(cut), [["rough scaly hide", "glossy plastic surface"]])
        self.assertEqual(rewording.pairs('[["a \\"quoted\\" word", "b"]]'), [['a "quoted" word', "b"]])

    def test_a_moves_old_place_is_said_to_be_empty_when_no_pair_says_so(self):

        old = "the couple runs straight toward the camera along the center line"
        new = "the couple runs straight toward the camera along the right side of the road"
        camera = ["toward the silver sedan at the right curb", "toward the silver sedan at the right curb, now "
                  "running along the right side of the road"]
        prompt = f"[Shot 2] At 00:00.667, {new}. The camera tilts down {camera[1]}."
        out, said = rewording.emptied(prompt, [camera, [old, new]])
        self.assertEqual(said, [new, f"{new}, the center line now empty"])
        self.assertIn("along the right side of the road, the center line now empty. The camera", out)
        self.assertEqual(rewording.emptied(prompt, [[old, new + ", the center line empty behind them"]]),
                         (prompt, None))
        self.assertEqual(rewording.emptied(prompt, [camera]), (prompt, None))
        for old, new, place in (("in the middle of the street toward the camera",
                                 "on the right side of the street toward the camera", "the middle of the street"),
                                ("standing near the left curb", "standing near the right curb", "the left curb")):
            with self.subTest(old=old):
                self.assertEqual(rewording.emptied(f"They run {new}.", [[old, new]])[1], [new, f"{new}, {place} now empty"])

    def test_a_pairs_small_changes_keep_the_words_after_them(self):
        old, new = rewording.pairs(PAIRS)[0]
        self.assertEqual(rewording.spans(old, new), [["Three curious bystanders", "Two curious bystanders"]])
        self.assertEqual(rewording.spans("rough scaly hide", "glossy plastic surface"), [])     # most words rewritten


class Apply(unittest.TestCase):
    def test_a_count_reworded_in_one_clause_is_reworded_everywhere(self):

        new, applied, refused = rewording.apply(PROMPT, rewording.pairs(PAIRS))
        self.assertNotIn("Three", new)
        self.assertEqual(new.count("Two curious bystanders"), 2)
        self.assertEqual(applied[-1], ["Three curious bystanders", "Two curious bystanders"])
        self.assertEqual([r[2] for r in refused], ["not in the prompt word for word"])

    def test_a_pairs_old_phrase_is_found_in_any_case_and_its_new_one_takes_the_prompts(self):

        prompt = "Two leads run. A silver four-door sedan parked at the right curb remains. No crowds."
        pair = ["a silver four-door sedan parked at the right curb", "a bright yellow taxi cab parked at the right curb"]
        new, applied, refused = rewording.apply(prompt, [pair])
        self.assertEqual(new, "Two leads run. A bright yellow taxi cab parked at the right curb remains. No crowds.")
        self.assertEqual((applied, refused), ([[pair[0].capitalize(), pair[1].capitalize()]], []))
        self.assertEqual(rewording.apply(prompt, [["a red bus", "a blue bus"]])[2],
                         [["a red bus", "a blue bus", "not in the prompt word for word"]])
        here = "There is a silver taxi here."
        self.assertEqual([rewording.cased("A silver taxi", new, here) for new in ("BMW sedan", "A red cab")],
                         [("a silver taxi", "BMW sedan"), ("a silver taxi", "a red cab")])

    def test_a_later_pair_never_rewrites_the_words_an_earlier_pair_put_in(self):

        prompt = "A woman in a cream-colored, chunky-knit sweater with cable details smiles. The sweater is soft."
        pairs = [["cream-colored, chunky-knit sweater with cable details", "blue and white striped sweater"],
                 ["sweater", "blue"]]
        new, applied, refused = rewording.apply(prompt, pairs)
        self.assertEqual(new, "A woman in a blue and white striped sweater smiles. The blue is soft.")
        self.assertEqual((applied, refused), (pairs, []))

    def test_pairs_that_change_nothing_or_too_many_are_refused(self):
        many = [[f"a{k}z", f"b{k}z"] for k in range(rewording.MOST + 1)]
        new, applied, refused = rewording.apply(" ".join(f"a{k}z" for k in range(20)), many + [["a19z", "a19z"]])
        self.assertEqual((len(applied), [r[2] for r in refused]),
                         (rewording.MOST, [f"more than {rewording.MOST} pairs"] * 2))
        self.assertEqual(rewording.apply("a b", [["a", "a"]])[2], [["a", "a", "changes nothing"]])

    def test_the_count_of_the_removed_ones_goes_down_from_the_phrase_its_image_names(self):

        self.assertEqual(rewording.quoted('"three curious bystanders in dark hooded raincoats".', PROMPT),
                         "Three curious bystanders in dark hooded raincoats")
        self.assertIsNone(rewording.quoted("a hooded runner", PROMPT))
        self.assertEqual([rewording.fewer(p) for p in ("Three curious bystanders in dark hooded raincoats",
                                                      "two runners in red", "a parked sedan")],
                         ["Two curious bystanders in dark hooded raincoats", "one runner in red", None])
        from freedirector import prompts
        from freedirector.runtime import servers
        answers = [{"text": '"three curious bystanders in dark hooded raincoats"'}, {"text": "[]"}]
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value=PROMPT), \
                mock.patch.object(prompts, "ask", side_effect=lambda images, q, **k: answers.pop(0)) as ask:
            res = call("reword_edit", {"video": "take", "change": "the hooded runner in front of the parked car is taken "
                                       "out", "fewer": {"image": "g.png", "kind": "person"}})
        self.assertEqual(ask.call_args_list[0][0][0], ["g.png"])                  # the image goes with the question
        self.assertEqual((res["prompt"].count("Two curious bystanders"), "Three" in res["prompt"]), (2, False))

    def test_a_removal_takes_its_words_out_and_never_says_it_is_absent(self):
        """The call in words reworded the caption to "no orange traffic cone on the left of the path",
        which keeps the cone's words for the model that redraws its place. A removal's pairs only take words out; a
        phrase for it still in the prompt is warned of."""
        bike = "A rider passes black bollards and an orange traffic cone on the left of the path."
        no = ["an orange traffic cone on the left of the path", "no orange traffic cone on the left of the path"]
        cut = ["passes black bollards and an orange traffic cone on the left of the path", "passes black bollards"]
        added = ["black bollards", "black bollards and the bare path where it stood"]
        isnt = ["an orange traffic cone", "a cone that isn't there"]
        self.assertEqual(rewording.taking_out([no, cut, added, isnt]), ([cut], [
            no + ["a removal says no absence: 'no' added"],
            added + ["longer than its old phrase: a removal only takes words out"],
            isnt + ["a removal says no absence: \"isn't\" added"]]))
        from freedirector import prompts
        from freedirector.runtime import servers
        for said, want in (([no, cut], "A rider passes black bollards."), ([no], bike)):
            answers = [{"text": '"an orange traffic cone"'}, {"text": json.dumps(said)}]
            with self.subTest(said=len(said)), mock.patch.object(servers, "encoders", return_value=["EA"]), \
                    mock.patch.object(client, "prompt_of", return_value=bike), \
                    mock.patch.object(prompts, "ask", side_effect=lambda images, q, **k: answers.pop(0)) as ask:
                res = call("reword_edit", {"video": "take", "change": "the orange traffic cone is taken out",
                                           "fewer": {"image": "g.png", "kind": "orange traffic cone"}})
                self.assertTrue(ask.call_args_list[1][0][1].endswith(rewording.OUT))
                self.assertEqual((res["prompt"], res["refused"][0][:2]), (want, no))
                still = [w for w in res.get("warnings", []) if w.startswith("the prompt still names")]
                self.assertEqual(still, [] if len(said) == 2 else
                                 ["the prompt still names what is taken out: 'an orange traffic cone' (a pair of "
                                  "your own cuts it)"])

    def test_a_new_phrase_is_read_without_the_sentences_the_prompt_already_says(self):

        from freedirector import prompts
        from freedirector.runtime import servers
        ball = ("A white and blue soccer ball rolls from right to left across a grassy garden, passing behind a "
                "concrete post and near a mossy tree trunk.")
        moves = "The ball moves smoothly, slowing as it approaches the left edge of the frame."
        rest = ("The garden is enclosed by a green wire mesh fence, with leafy green plants and shrubs behind it. A pale "
                "yellow wall is visible in the background. The camera remains static, capturing the scene in natural, "
                "soft daylight.")
        garden = "A grassy garden is shown, with a concrete post and a mossy tree trunk visible."
        caption, camera = f"{ball} {rest} {moves}", rest.split(". ")[-1]
        said = [[ball, f"{garden} {rest}"], [moves, camera]]
        self.assertEqual(rewording.echoed(said + [["a green wire mesh fence", "a pale yellow wall"]], caption),
                         [[ball, garden], [moves, ""], ["a green wire mesh fence", "a pale yellow wall"]])
        answers = [{"text": '"A white and blue soccer ball"'}, {"text": json.dumps(said)}]
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value=caption), \
                mock.patch.object(prompts, "ask", side_effect=lambda images, q, **k: answers.pop(0)):
            res = call("reword_edit", {"video": "take", "change": "soccer ball is taken out",
                                       "fewer": {"image": "g.png", "kind": "soccer ball"}})
        self.assertEqual(res["prompt"].strip(), f"{garden} {rest}")
        self.assertEqual((res.get("refused", []), res.get("warnings", [])), ([], []))

    def test_a_replacements_old_object_left_in_the_prompt_is_said_as_the_new_one(self):

        speaker = ("A red alarm clock sits on a gray surface. The speaker remains still, framing the speaker and "
                   "letters. A speaker's shadow falls left; two speakers would be others.")
        new, pairs = rewording.renamed(speaker, "speaker", "red alarm clock")
        self.assertEqual(new, "A red alarm clock sits on a gray surface. The red alarm clock remains still, framing "
                              "the red alarm clock and letters. A red alarm clock's shadow falls left; two speakers "
                              "would be others.")
        self.assertEqual(pairs, [["speaker", "red alarm clock"], ["A speaker", "A red alarm clock"]])
        self.assertEqual(rewording.renamed("A cup and a cup.", "cup", "orange basketball")[0],
                         "An orange basketball and an orange basketball.")
        for noun, name in (("bottle", "blue water bottle"), ("mug", "brushed copper mug"), ("", "x")):
            self.assertEqual(rewording.renamed("A white bottle and a mug.", noun, name), ("A white bottle and a mug.", []))
        from freedirector import prompts
        from freedirector.runtime import servers
        answers = [{"text": json.dumps([["a white paper cup", "a blue water bottle"]])}]
        squirrel = "A squirrel sits beside a white paper cup. The camera is static, focusing on the squirrel and cup."
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value=squirrel), \
                mock.patch.object(prompts, "ask", side_effect=lambda images, q, **k: answers.pop(0)):
            res = call("reword_edit", {"video": "take", "change": "white paper cup becomes blue water bottle",
                                       "renamed": {"old": "white paper cup", "new": "blue water bottle"}})
        self.assertEqual(res["prompt"], "A squirrel sits beside a blue water bottle. The camera is static, focusing on "
                                        "the squirrel and blue water bottle.")
        self.assertIn("the prompt still named the old object", res["warnings"][0])

    def test_a_removals_object_still_named_has_its_sentences_cut(self):

        from freedirector import prompts
        from freedirector.runtime import servers
        him = "A skateboarder with long dark hair, wearing a black tank top and blue shorts"
        caption = (f"[Shot 1] At 00:00.000, {him}, rides down a curved ramp, gaining speed. Others stand or sit along "
                   "the rim, watching or waiting. The ocean and sandy beach stretch in the background under a clear "
                   "sky.\n\noverall_soundscape: Original scene sound")
        answers = [{"text": json.dumps(him)}, {"text": "[]"}]
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value=caption), \
                mock.patch.object(prompts, "ask", side_effect=lambda images, q, **k: answers.pop(0)):
            res = call("reword_edit", {"video": "take", "change": "skateboarder in the bowl is taken out",
                                       "fewer": {"image": "g.png", "kind": "person"}})
        self.assertEqual(res["prompt"], "[Shot 1] At 00:00.000, Others stand or sit along the rim, watching or "
                                        "waiting. The ocean and sandy beach stretch in the background under a clear "
                                        "sky.\n\noverall_soundscape: Original scene sound")
        self.assertIn(f"the prompt still named what is taken out: {him!r}, so its sentences are cut", res["warnings"][1])

    def test_a_holes_phrases_are_the_prompts_own_and_its_things_never_the_scenery(self):
        prompt = ("A man walks across red desert sand toward the camera; behind him a film crew works among cameras "
                  "and lights, red sandstone cliffs under a clear sky.")
        said = '["red desert sand", "Red sandstone cliffs", "a sunny beach", "sky"]'
        self.assertEqual(rewording.phrases(said, prompt), ["red desert sand", "red sandstone cliffs"])
        self.assertEqual(rewording.phrases("none", prompt), [])
        from freedirector import prompts
        from freedirector.runtime import servers
        answers = [{"text": said}, {"text": '["A man", "a film crew works among cameras and lights", '
                                            '"red desert sand toward the camera"]'}]
        checked = [[{"p_yes": 0.93}, {"p_yes": 0.71}], [{"p_yes": 0.93}, {"p_yes": 0.12}]]
        both = ["A man", "a film crew works among cameras and lights"]
        for verdicts, behind_kept, under, pushed in zip(
                checked, (["red desert sand", "red sandstone cliffs"], ["red desert sand"]), ((.0, .1), (.0, .8)),
                (both, both[:1])):
            answers = [{"text": said}, {"text": '["A man", "a film crew works among cameras and lights", '
                                                '"red desert sand toward the camera"]'},
                       {"text": "Red desert sand."}, {"text": "a red sandstone cliff, a person in a coat"},
                       {"text": "none"}]
            with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                    mock.patch.object(prompts, "ask", side_effect=lambda images, q, **k: answers.pop(0)) as ask, \
                    mock.patch.object(prompts, "judge_questions",
                                      side_effect=[verdicts, [{"p_yes": p} for p in under], [{"p_yes": .9}] * 2]) as judged:
                res = call("hole_phrases", {"image": "g.png", "kind": "person", "prompt": prompt})
            (behind, _), (things, _), (rests, _), (goes_on, _), (rests_said, _) = ask.call_args_list
            self.assertEqual((rests[0], goes_on[0], rests_said[0]), (["g.png"], ["g.png"], []))  # image vs text asks
            self.assertEqual(res["place"], "the plain empty Red desert sand" + (
                ", with red sandstone cliff continuing behind it"))              # never the object's own word
            self.assertEqual(res["places"], [res["place"]])
            self.assertEqual((behind[0], things[0]), (["g.png"], []))           # the scenery asked of its image
            self.assertIn("movable things", things[1])      # meadows and a fence pushed out, a man drawn in
            self.assertIn("never the ground, grass, fields, plants, trees, water, roads, walls, fences", things[1])
            rows = list(judged.call_args_list[0][0][0])  # each phrase named behind it checked on its image
            self.assertEqual([(images, '"red sandstone cliffs" what its place shows' in q) for images, q in rows],
                             [(["g.png"], False), (["g.png"], True)])
            self.assertEqual((res["behind"], res["things"]), (behind_kept, pushed))
            asked = judged.call_args_list[1][0][0]
            self.assertEqual([(images, "go on right behind it" in q) for images, q in asked],   # place, were pushed
                             [(["g.png"], True)] * 2)                                           # out of it too
        with mock.patch.object(servers, "encoders", return_value=[]):
            with self.assertRaisesRegex(ToolError, "hole_phrases asks the encoder server's Qwen3-VL"):
                call("hole_phrases", {"image": "g.png", "kind": "person", "prompt": prompt})

    def test_a_removals_sentences_about_its_object_are_cut_whole(self):
        """"a white speaker sits centered on a gray surface", reworded, still centered the frame on something
        ("minimalism and modern design"), and another product was drawn. Each sentence is asked twice on the boxed
        image, and cut when either answer says it mentions the object; none of a shot's when it would say nothing else."""
        from freedirector import prompts
        from freedirector.runtime import servers
        said = ["A white speaker sits centered on a gray surface.", "Behind it, white letters stand against a wall.",
                "The scene is softly lit.", "The camera frames the speaker, emphasizing modern design."]
        prompt = f"integrated_multimodal_description: [Shot 1] At 00:00.000, {' '.join(said)}\n\noverall_soundscape: Quiet."
        boxed = {"image": "g.png", "kind": "speaker"}
        change = {"video": "take", "change": "the white speaker is taken out", "fewer": boxed, "cut": "white speaker"}
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value=prompt), \
                mock.patch.object(prompts, "ask", side_effect=AssertionError("no pair is asked for")), \
                mock.patch.object(prompts, "judge_questions", return_value=[
                    {"p_yes": p} for p in (1, .05, 0, .9, 1, 1, .1, .2)]) as judged:
            res = call("reword_edit", change)
        self.assertEqual(res["prompt"], "integrated_multimodal_description: [Shot 1] At 00:00.000, The scene is softly lit."
                         "\n\noverall_soundscape: Quiet.")
        self.assertEqual(res["pairs"], [[said[i], ""] for i in (0, 1, 3)])
        rows = judged.call_args[0][0]
        self.assertEqual((len(rows), {tuple(images) for images, _ in rows}), (8, {("g.png",)}))    # the sound is not asked
        self.assertIn('"The scene is softly lit."', rows[2][1])
        with self.assertRaisesRegex(ToolError, "give fewer with it"), \
                mock.patch.object(servers, "encoders", return_value=["EA"]):
            call("reword_edit", {k: v for k, v in change.items() if k != "fewer"})
        two = "[Shot 1] At 00:00.000, A cat sleeps. [Shot 2] At 00:02.000, A dog runs. The grass is green."
        self.assertEqual(rewording.cut_about(two, {"At 00:02.000, A dog runs."}),
                         ("[Shot 1] At 00:00.000, A cat sleeps. [Shot 2] At 00:02.000, The grass is green.",
                          [["A dog runs.", ""]], set()))
        whole = rewording.cut_about(two, {"At 00:00.000, A cat sleeps."})
        self.assertEqual((whole[0], whole[1], len(whole[2])), (two, [], 1))         # a shot of nothing else: as it is

    def test_an_emptied_place_is_said_whole_and_last_in_its_shot(self):

        say = rewording.empty_place
        self.assertEqual(say("a yellow fabric cushion", ["the white windowsill", "a glass window"], ["cat"]),
                         "the plain empty yellow fabric cushion, with white windowsill and glass window continuing behind it")
        self.assertEqual(say("A grey road.", ["road", "the black cat's bed"], ["cat"]), "the plain empty grey road")
        self.assertIsNone(say("the cat's cushion", [], ["cat"]))
        one = "integrated_multimodal_description: [Shot 1] At 00:00.000, A cat.\n\noverall_soundscape: Quiet."
        self.assertEqual(rewording.placed(one, [.1, .2, .3, .4], "X"),
                         "integrated_multimodal_description: [Shot 1] At 00:00.000, A cat. On the left of the frame is X."
                         "\n\noverall_soundscape: Quiet.")
        two = "[Shot 1] At 00:00.000, One. [Shot 2] At 00:02.000, Two"
        self.assertEqual(rewording.placed(two, [.7, .2, .9, .4], "X", 1),
                         "[Shot 1] At 00:00.000, One. On the right of the frame is X. [Shot 2] At 00:02.000, Two")
        self.assertEqual(rewording.placed("A cat", [.4, .2, .6, .4], "X"), "A cat. In the middle of the frame is X.")

    def test_one_of_two_left_takes_qwen3_vls_singular_when_it_changes_only_the_number(self):

        self.assertEqual([rewording.fewer(p) for p in ("two glass bottles", "two curious dogs", "two boxes",
                                                      "two dresses", "two puppies", "two people", "two of the dogs")],
                         ["one glass bottle", "one curious dog", "one box", "one dress", "one puppy", "one person",
                          "one of the dogs"])
        phrase = "Two curious bystanders in dark hooded raincoats"
        self.assertEqual(rewording.one_of(phrase, '"one curious bystander in a dark hooded raincoat"'),
                         "One curious bystander in a dark hooded raincoat")
        for wrong in ("One scared bystander in a dark hooded raincoat", phrase, "One curious bystander",
                      "One person in a dark raincoat"):
            with self.subTest(wrong=wrong):
                self.assertIsNone(rewording.one_of(phrase, wrong))
        self.assertEqual([rewording.one_of(p, said) for p, said in (("two men in dark coats", "one man in a dark coat"),
                                                                   ("two people", "one person"),
                                                                   ("two flies", "one fly"))],
                         ["one man in a dark coat", "one person", "one fly"])
        from freedirector import prompts
        from freedirector.runtime import servers
        two = f"[Shot 1] {phrase} flee down the avenue."
        for said, want in (("One curious bystander in a dark hooded raincoat", "One curious bystander in a dark "
                            "hooded raincoat flee"), ("One scared bystander in a raincoat", "One curious bystander "
                                                      "in dark hooded raincoats flee")):
            answers = [{"text": f'"{phrase.lower()}"'}, {"text": said}, {"text": "[]"}]
            with self.subTest(said=said), mock.patch.object(servers, "encoders", return_value=["EA"]), \
                    mock.patch.object(client, "prompt_of", return_value=two), \
                    mock.patch.object(prompts, "ask", side_effect=lambda images, q, **k: answers.pop(0)) as ask:
                res = call("reword_edit", {"video": "take", "change": "one bystander is taken out",
                                           "fewer": {"image": "g.png", "kind": "person"}})
                self.assertIn(want, res["prompt"])
                self.assertEqual(ask.call_args_list[1][0], ([], rewording.ONE.format(phrase=phrase)))

    def test_the_count_of_a_duplicated_one_goes_up_from_the_phrase_its_image_names(self):
        """One more (a duplicate): as a removal's count down, the phrase its image names one up everywhere; a count of
        one ("a parked sedan") is left to Qwen3-VL's pairs (its plural is not a regex's to write)."""
        self.assertEqual([rewording.more(p) for p in ("Two hooded runners in red", "nine cats", "ten cats",
                                                      "a parked sedan", "one dog")],
                         ["Three hooded runners in red", "ten cats", None, None, None])
        from freedirector import prompts
        from freedirector.runtime import servers
        answers = [{"text": '"three curious bystanders in dark hooded raincoats"'}, {"text": "[]"}]
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value=PROMPT), \
                mock.patch.object(prompts, "ask", side_effect=lambda images, q, **k: answers.pop(0)):
            res = call("reword_edit", {"video": "take", "change": "one more of the hooded runner appears at the right",
                                       "more": {"image": "g.png", "kind": "person"}})
        self.assertEqual((res["prompt"].count("Four curious bystanders"), "Three" in res["prompt"]), (2, False))

    def test_the_tool_rewords_the_takes_prompt_and_says_what_it_changed(self):
        from freedirector import prompts
        from freedirector.runtime import servers
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value=PROMPT), \
                mock.patch.object(prompts, "ask", return_value={"text": PAIRS}) as ask:
            res = call("reword_edit", {"video": "take", "change": "the hooded runner on the left is taken out"})
            self.assertIn("The video is edited: the hooded runner on the left is taken out.", ask.call_args[0][1])
            self.assertEqual((res["prompt"].count("Two curious bystanders"), len(res["pairs"]), len(res["refused"])),
                             (2, 2, 1))
            ask.return_value = {"text": "[]"}
            self.assertIn("names no phrase", call("reword_edit", {"video": "take", "change": "x"})["warnings"][0])


PIER = ("integrated_multimodal_description: [Shot 1] Exactly two adult fighters duel on one narrow harbor loading "
        "pier. A short-haired woman wears a soaked burgundy jacket, black trousers and boots and carries one short "
        "wooden baton. A man in a dark blue work jacket and gray trousers carries one longer wooden baton. A mooring "
        "bollard, stacked crates and an old cargo winch remain fixed landmarks.\n\n[Shot 2] At 00:01.500, the camera "
        "cuts ankle-low and races beside splashing boots. She sweeps his planted leg with her baton.\n\n"
        "overall_soundscape: Rain hisses on the deck; batons crack.")          # the pier take's, cut short
WEARS = ("A short-haired woman wears a soaked burgundy jacket, black trousers and boots and carries one short wooden "
         "baton.")


class Clauses(unittest.TestCase):


    def test_the_words_that_find_its_sentences_are_its_head_and_what_it_wears_or_carries(self):
        from freedirector.harness.targeting import grounding
        self.assertEqual([grounding.named(w) for w in ("the fighter in the red jacket", "the running couple",
                                                       "the hooded runner on the left, in front of the parked car",
                                                       "the second bystander from the left")],
                         [["fighter", "jacket"], ["couple"], ["hooded", "runner"], ["bystander"]])
        self.assertEqual(grounding.named("a short-haired woman wears a soaked burgundy jacket", whole=True),
                         ["short-haired", "woman", "soaked", "burgundy", "jacket"])
        self.assertEqual([sorted(rewording.forms(w)) for w in ("fighter", "women", "puppy", "box")],
                         [["fighter", "fighters"], ["woman", "women"], ["puppies", "puppy"], ["box", "boxes"]])

    def test_each_sentence_comes_with_its_shot_and_the_sentences_about_it_as_the_pairs_reword_them(self):
        said = rewording.sentences(PIER)
        self.assertEqual([shot for shot, _ in said], [1, 1, 1, 1, 2, 2, None])          # a section has no shot
        self.assertEqual(said[4][1], "At 00:01.500, the camera cuts ankle-low and races beside splashing boots.")
        robot = [["wears a soaked burgundy jacket", "has a brushed silver steel body"]]
        self.assertEqual(rewording.clauses(PIER, ["fighter", "jacket"], robot), [
            {"shot": 1, "text": "Exactly two adult fighters duel on one narrow harbor loading pier."},
            {"shot": 1, "text": WEARS, "reworded": WEARS.replace(*robot[0])},
            {"shot": 1, "text": "A man in a dark blue work jacket and gray trousers carries one longer wooden baton."}])
        feet = [["splashing boots", "splashing steel feet"]]
        self.assertEqual([(c["shot"], c.get("reworded")) for c in rewording.clauses(PIER, ["fighter"], feet)],
                         [(1, None), (2, "At 00:01.500, the camera cuts ankle-low and races beside splashing steel "
                                         "feet.")])                    # a sentence a pair changes, naming none
        self.assertEqual([c["text"] for c in rewording.clauses(PIER, ["women"])], [WEARS])
        self.assertEqual(rewording.clauses(PIER, []), [])

    def test_with_about_the_tool_gives_the_sentences_about_the_subject_by_its_words_and_the_takes(self):
        from freedirector import prompts
        from freedirector.runtime import servers
        answers = [{"text": '[["A short-haired woman", "A silver robot"]]'},
                   {"text": '"A short-haired woman wears a soaked burgundy jacket, black trousers and boots"'}]
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value=PIER), \
                mock.patch.object(prompts, "ask", side_effect=lambda images, q, **k: answers.pop(0)) as ask:
            res = call("reword_edit", {"video": "take", "change": "the fighter in the burgundy jacket becomes a silver "
                                       "robot", "about": ["the fighter in the burgundy jacket", "short wooden baton"]})
        self.assertIn('How does it describe "the fighter in the burgundy jacket"?', ask.call_args_list[1][0][1])
        self.assertEqual(res["names"], ["fighter", "jacket", "short-haired", "woman", "soaked", "burgundy",
                                        "baton"])
        self.assertEqual([(c["shot"], c["text"][:24]) for c in res["clauses"]],
                         [(1, "Exactly two adult fighte"), (1, "A short-haired woman wea"),
                          (1, "A man in a dark blue wor"), (2, "She sweeps his planted l"),
                          (None, "Rain hisses on the deck;")])
        self.assertEqual(res["clauses"][1]["reworded"], WEARS.replace("A short-haired woman", "A silver robot"))
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value=PIER), \
                mock.patch.object(prompts, "ask", return_value={"text": "[]"}) as ask:
            res = call("reword_edit", {"video": "take", "change": "the fighter in the burgundy jacket becomes a silver "
                                       "robot"})
        self.assertEqual((ask.call_count, "clauses" in res, "names" in res), (1, False, False))


class Change(unittest.TestCase):
    TAKE = "Three curious bystanders watch the runner. Three curious bystanders scatter."
    OLD = "Three curious bystanders watch the runner"

    def reworded(self, refused=()):
        span = ("Three curious bystanders", "Two curious bystanders")
        return edit.Reworded("x", self.TAKE, self.TAKE.replace("Three", "Two"),
                             ((self.OLD, self.OLD.replace("Three", "Two")), span), refused)

    def test_a_dropped_small_change_stays_dropped(self):
        """change({span: None}) left the small change out of the pairs kept, and apply carried it
        again from its pair, so the other sentence still said "Two"."""
        w = self.reworded().change({"Three curious bystanders": None})
        self.assertEqual(w.prompt, "Two curious bystanders watch the runner. Three curious bystanders scatter.")

    def test_the_agents_keys_match_the_pairs_in_any_case_and_its_refusals_are_its_own(self):
        """A key in another case than its pair's ("three curious ...") was not that pair
        (dropping it raised), and a changed rewording kept Qwen3-VL's refused pairs, no longer what made it."""
        w = self.reworded(refused=(("a jet", "two jets", "not in the prompt word for word"),))
        dropped = w.change({"three curious bystanders watch the runner": None})
        self.assertEqual((dropped.prompt, dropped.pairs, dropped.refused), (self.TAKE, (), ()))

    def test_pairs_that_differ_only_in_case_keep_their_own_keys(self):
        """The pairs may hold "The woman" and "the woman" (replace is exact), and folding every
        key by case merged them: an exact key changed or dropped the other pair, and two keys became one."""
        take = "The woman runs. Behind her the woman's shadow runs."
        both = edit.Reworded("x", take, take.replace("The woman", "The robot").replace("the woman", "the robot"),
                             (("The woman", "The robot"), ("the woman", "the robot")))
        changed, dropped = both.change({"The woman": "The silver robot"}), both.change({"The woman": None})
        one = edit.Reworded("x", take, take.replace("The woman", "A robot"), (("The woman", "A robot"),))
        two = one.change({"The woman": "A silver robot", "the woman": "the silver robot"})
        self.assertEqual((changed.prompt, dropped.prompt, two.prompt),
                         ("The silver robot runs. Behind her the robot's shadow runs.",
                          "The woman runs. Behind her the robot's shadow runs.",
                          "A silver robot runs. Behind her the silver robot's shadow runs."))


if __name__ == "__main__":
    unittest.main()
