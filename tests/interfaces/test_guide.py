# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The use cards (freedirector/harness/guide.md through the guide tool): a card for every kind and look with its fields and
for the layer chains and composite with their headings, every topic named in the tool's description, and the attempts
each card names the kind's own (the names the cards use: test_instructions). No model.

    python -m unittest tests.interfaces.test_guide
"""
import re
import unittest

from freedirector.harness import TOOLS, call
from freedirector.harness.composition import chains
from freedirector.harness.rendering import kinds
from freedirector.harness import guide as G
from freedirector.harness.registry import ToolError

FIELDS = ("**For**", "**Acts on**", "**First try**", "**Check**", "**If it fails**")
TOOL_FIELDS = ("**When**", "**First try**", "**Check**", "**If it fails**", "**Traps**")


class Cards(unittest.TestCase):
    def test_every_kind_and_look_has_a_card_with_its_fields(self):
        cards = G.cards()
        for kind in list(kinds.KINDS) + list(kinds.LOOKS):
            with self.subTest(kind=kind):
                self.assertIn(kind, cards)
                for field in FIELDS:
                    self.assertIn(field, cards[kind])
        self.assertEqual(list(cards), list(G.TOPICS))
        self.assertEqual(TOOLS["guide"].parameters["properties"]["topic"]["enum"], list(G.TOPICS))

    def test_the_layer_chains_and_composite_have_cards_with_their_headings(self):
        cards = G.cards()
        for name in list(chains.CHAINS) + ["composite"]:
            with self.subTest(tool=name):
                self.assertIn(name, TOOLS)
                for field in TOOL_FIELDS:
                    self.assertIn(field, cards[name])

    def test_the_topic_description_names_every_topic(self):
        said = TOOLS["guide"].parameters["properties"]["topic"]["description"]
        for topic in G.TOPICS:
            with self.subTest(topic=topic):
                self.assertRegex(said, rf"\b{topic}\b")

    def test_a_card_names_only_its_kinds_attempts_and_its_last_one(self):
        cards = G.cards()
        for kind, k in kinds.KINDS.items():
            with self.subTest(kind=kind):
                named = {int(n) for n in re.findall(r"attempts? (\d)", cards[kind])}
                named |= {int(n) for pair in re.findall(r"attempts (\d) and (\d)", cards[kind]) for n in pair}
                last = len(k.tries) + 1
                self.assertLessEqual(named, set(range(1, last + 1)))
                self.assertIn(last, named)

class Tool(unittest.TestCase):
    def test_no_topic_lists_them_and_a_topic_gives_its_card(self):
        listed = call("guide", {})["topics"]
        self.assertEqual(list(listed), list(G.TOPICS))
        self.assertTrue(listed["move"].startswith("A subject or a group shifted sideways"))
        card = call("guide", {"topic": "move"})
        self.assertEqual(card["topic"], "move")
        self.assertIn("**Entry** step 2 by default", card["card"])
        with self.assertRaises(ToolError):
            call("guide", {"topic": "teleport"})


if __name__ == "__main__":
    unittest.main()
