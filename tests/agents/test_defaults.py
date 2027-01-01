# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""branch's defaults: the start step by edit type, and a take's seed from its root job (no model or GPU).

    python -m unittest tests.agents.test_defaults
"""
import tempfile
import unittest
from unittest import mock

from freedirector.harness import ToolError, call, client

BOX = {"box": [0.2, 0.2, 0.6, 0.8]}


class StartByEdit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE"):
            patch = mock.patch.object(client, name, tmp.name)
            patch.start()
            self.addCleanup(patch.stop)

    def branch(self, **args):
        return call("branch", {"source": "take", **args}, dry_run=True)["submit"]

    def test_edits_of_what_is_in_a_region_start_at_step_1(self):
        for ops in (None, [{"type": "renoise", "mask": BOX, "seed": 1}], [{"type": "remove", "mask": BOX}]):
            with self.subTest(ops=ops):
                self.assertEqual(self.branch(state_ops=ops, mask=BOX)["start"], 1)

    def test_moving_or_mirroring_a_subject_starts_at_step_2(self):
        for op in ({"type": "move", "mask": BOX, "dx": 0.1}, {"type": "mirror", "mask": BOX},
                   {"type": "retime", "mask": BOX}, {"type": "transform", "mask": BOX, "dx": 0.1}):
            with self.subTest(op=op["type"]):
                self.assertEqual(self.branch(state_ops=[op])["start"], 2)

    def test_another_start_needs_a_reason(self):
        mirror = [{"type": "mirror", "mask": BOX}]
        with self.assertRaisesRegex(ToolError, "start_reason"):
            self.branch(start=3, state_ops=mirror)
        self.assertEqual(self.branch(start=3, state_ops=mirror, start_reason="keep the pose")["start"], 3)
        self.assertEqual(self.branch(start=2, state_ops=mirror)["start"], 2)
        self.assertNotIn("start_reason", self.branch(start=3, state_ops=mirror, start_reason="keep the pose"))

    def test_the_selftest_branch_gives_its_reason(self):
        """freedirector selftest re-renders from step 4 with a renoise op, whose default is step 1."""
        from freedirector.runtime import selftest
        self.assertEqual(self.branch(**selftest.BRANCH)["start"], 4)


class Seed(unittest.TestCase):
    def test_a_take_keeps_its_root_job_s_seed(self):
        records = {"tuna_fix": {"job": {"kind": "branch", "source": "tuna", "seed": 7}},
                   "tuna": {"job": {"kind": "generate", "seed": 2}}}
        with mock.patch.object(client, "record", records.get):
            self.assertEqual((client.seed_of("tuna_fix"), client.seed_of("tuna"), client.seed_of("nope")),
                             (2, 2, None))


if __name__ == "__main__":
    unittest.main()
