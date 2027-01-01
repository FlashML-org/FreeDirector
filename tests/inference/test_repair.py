# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The repair tool's refusals before it renders (no GPU: the mask's grid is mocked).

    python -m unittest tests.inference.test_repair
"""
import unittest
from unittest import mock

from freedirector.harness import ToolError, call, client, tools


class Refusals(unittest.TestCase):
    def test_a_repair_whose_region_holds_no_latent_cell_is_refused(self):

        with mock.patch.object(tools, "_stretches", return_value=[]), \
                mock.patch.object(tools, "_finished", return_value={"job": {"id": "take"}}), \
                mock.patch.object(client, "prompt_of", return_value="a prompt"):
            with self.assertRaisesRegex(ToolError, "holds no latent cell"):
                tools.repair("take", 4, {"box": [0.28, 0.22, 0.62, 0.9]}, wait=False)
        with mock.patch.object(tools, "_stretches", return_value=[[4.67, 4.67]]):
            self.assertEqual(call("repair", {"source": "take", "start": 4, "mask": {"box": [0, 0, 1, 1]}},
                                  dry_run=True)["would"], "submit")


if __name__ == "__main__":
    unittest.main()
