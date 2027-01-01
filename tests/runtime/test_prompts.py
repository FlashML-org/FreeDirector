# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Prompts."""
import os
import tempfile
import unittest

from freedirector.harness import ToolError, tools
from freedirector.harness.registry import TOOLS

BOX = {"box": [0.4, 0.3, 0.6, 0.7]}
REAL = "A man runs.\n\n[Shot 2] At 00:00.667, two bystanders run with him."
ESCAPED = REAL.replace("\n", "\\n")


class Prompts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.real, self.escaped = (os.path.join(tmp.name, f"{n}.txt") for n in ("real", "escaped"))
        for path, text in ((self.real, REAL), (self.escaped, ESCAPED)):
            with open(path, "w") as fh:
                fh.write(text + "\n")

    def test_a_prompt_file_is_read_as_written(self):
        self.assertEqual(tools._given_text(None, self.real, "prompt"), REAL)

    def test_line_breaks_written_as_backslash_n_are_refused_in_place_and_in_a_file(self):
        with self.assertRaisesRegex(ToolError, r"^prompt holds a line break written as the two characters \\n"):
            tools.branch("src", prompt=ESCAPED)
        with self.assertRaisesRegex(ToolError, r"^prompt_file holds a line break"):
            tools.branch("src", prompt_file=self.escaped)
        with self.assertRaisesRegex(ToolError, r"^source_prompt_file holds a line break"):
            tools._given_text(None, self.escaped, "source_prompt")

    def test_repair_takes_its_prompt_from_a_file_as_branch_does(self):
        self.assertIn("prompt_file", TOOLS["repair"].parameters["properties"])
        with self.assertRaisesRegex(ToolError, "give prompt or prompt_file, not both"):
            tools.repair("src", 5, BOX, prompt="a man runs", prompt_file=self.real)
        with self.assertRaisesRegex(ToolError, "^prompt_file holds a line break"):
            tools.repair("src", 5, BOX, prompt_file=self.escaped)


if __name__ == "__main__":
    unittest.main()
