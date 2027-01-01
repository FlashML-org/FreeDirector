# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector.harness.targeting.protecting and the scene tool: what an edit of an object named in words holds by default (Qwen3-VL
stood in for).

    python -m unittest tests.verification.test_protecting
"""
import unittest
from unittest import mock

from freedirector.harness import call, client
from freedirector.harness.targeting import protecting

RUNNER = [0.1, 0.4, 0.2, 0.8]


class Protecting(unittest.TestCase):
    def test_the_takes_kinds_are_read_as_detector_words(self):
        self.assertEqual(protecting.scene_words("person, car, fire hydrant, airplane, monster."),
                         ["person", "car", "fire hydrant", "airplane", "monster"])
        self.assertEqual(protecting.scene_words("person, person, a red car that is parked here, dog"), ["person", "dog"])
        self.assertEqual(len(protecting.scene_words(", ".join(f"thing{k}" for k in "abcdefghij"))), protecting.MOST)

    def test_scene_wide_box_does_not_hide_a_separate_neighbour(self):
        scene = [0., 0., 1., 1., .92]
        self.assertFalse(protecting.touching([RUNNER], [scene]))
        self.assertFalse(protecting.touching([[0., .2, .1, .45]], [scene]))
        self.assertTrue(protecting.touching([RUNNER], [scene, [.18, .3, .35, .7]]))

    def test_what_a_member_carries_lies_inside_its_box_and_is_smaller(self):
        woman = [0.5, 0.3, 0.62, 0.95]
        self.assertEqual(protecting.carried([woman], [[0.52, 0.5, 0.6, 0.7, 0.9]]), [0.52, 0.5, 0.6, 0.7])  # raincoat
        self.assertIsNone(protecting.carried([woman], [[0.3, 0.4, 0.9, 0.9]]))         # the car behind her: larger
        self.assertIsNone(protecting.carried([woman], [[0.55, 0.0, 0.58, 0.99]]))      # a lamp post taller than her
        self.assertIsNone(protecting.carried([woman], [[0.505, 0.31, 0.615, 0.94]]))   # her own box

    def test_a_box_touches_the_object_when_it_reaches_its_grown_box(self):
        self.assertTrue(protecting.touching([RUNNER], [[0.0, 0.5, 0.3, 0.9, 0.8]]))            # the car he passes
        self.assertFalse(protecting.touching([RUNNER], [[0.4, 0.0, 0.7, 0.2]]))                # the jet above
        self.assertFalse(protecting.touching([RUNNER], [[0.11, 0.41, 0.2, 0.8]]))              # the runner himself
        self.assertTrue(protecting.touching([RUNNER], [[0.21, 0.4, 0.3, 0.8]]))                # beside, in reach

    def test_the_scene_tool_asks_of_the_takes_prompt(self):
        from freedirector import prompts
        from freedirector.runtime import servers
        with mock.patch.object(servers, "encoders", return_value=["EA"]), \
                mock.patch.object(client, "prompt_of", return_value="A rainy avenue, a parked sedan, a jet."), \
                mock.patch.object(prompts, "ask", return_value={"text": "car, airplane"}) as ask:
            self.assertEqual(call("scene", {"video": "take"})["words"], ["car", "airplane"])
        self.assertIn("A rainy avenue, a parked sedan, a jet.", ask.call_args[0][1])


if __name__ == "__main__":
    unittest.main()
