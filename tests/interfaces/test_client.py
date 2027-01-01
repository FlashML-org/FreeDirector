# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The harness's side of the worker queue: submit, the same-spec check, wait and the worker's
error.json (no model or GPU needed).

    python -m unittest tests.interfaces.test_client
"""
import json
import os
import tempfile
import unittest
from unittest import mock

from freedirector.harness import client

JOB = {"id": "j", "kind": "generate", "prompt": "a dog on a lawn", "seed": 0}


class Queue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("JOBS", "QUEUE"):
            patch = mock.patch.object(client, name, os.path.join(tmp.name, name.lower()))
            patch.start()
            self.addCleanup(patch.stop)

    def worker_takes(self, job, record=None, error=None):
        """What a worker leaves: the job's directory, its record or error.json, the file in done/."""
        d = client.job_dir(job["id"])
        os.makedirs(d, exist_ok=True)
        for name, obj in (("record.json", record), ("error.json", error)):
            if obj is not None:
                with open(os.path.join(d, name), "w") as f:
                    json.dump(obj, f)
        for path in client.queued(job["id"]):
            done = os.path.join(os.path.dirname(path), "done")
            os.makedirs(done, exist_ok=True)
            os.replace(path, os.path.join(done, os.path.basename(path)))

    def test_submit_and_the_same_spec(self):
        self.assertEqual(client.submit(JOB, "A"), "submitted")
        self.assertEqual(client.status("j"), "queued")
        self.assertEqual(client.submit(dict(JOB), "B"), "queued")              # waiting on A already
        self.assertEqual(client.queued("j"), [os.path.join(client.QUEUE, "A", "j.json")])
        with self.assertRaisesRegex(ValueError, "already queued with another spec"):
            client.submit({**JOB, "seed": 1}, "A")
        self.worker_takes(JOB, record={"job": JOB})
        self.assertEqual(client.status("j"), "done")
        self.assertEqual(client.submit(JOB, "A"), "cached")
        with self.assertRaisesRegex(ValueError, "already exists with another spec"):
            client.submit({**JOB, "seed": 1}, "A")
        with self.assertRaisesRegex(ValueError, "job id"):
            client.submit({**JOB, "id": "../j"}, "A")

    def test_wait_returns_the_record(self):
        client.submit(JOB, "A")
        self.worker_takes(JOB, record={"job": JOB, "wall_s": 1.0})
        self.assertEqual(client.wait("j", timeout=1, poll=0.01)["wall_s"], 1.0)

    def test_fast_completion_without_extra_heartbeat_scans(self):
        client.submit(JOB, "A")
        clock = 0.

        def advance(seconds):
            nonlocal clock
            clock += seconds
            if clock >= 0.6:
                self.worker_takes(JOB, record={"job": JOB})

        with mock.patch.object(client, "time") as time, mock.patch.object(client.servers, "workers") as live:
            time.monotonic.side_effect = time.time.side_effect = lambda: clock
            time.sleep.side_effect = advance
            self.assertEqual(client.wait("j"), {"job": JOB})
            self.assertEqual(clock, 0.75)
            live.assert_called_once_with("A")

    def test_wait_reads_error_json(self):
        client.submit(JOB, "A")
        tb = "Traceback (most recent call last):\n  File \"worker.py\", line 1\nValueError: unknown job kind 'x'\n"
        self.worker_takes(JOB, error={"job": JOB, "worker": "A", "error": "ValueError: unknown job kind 'x'",
                                      "traceback": tb})
        self.assertEqual(client.status("j"), "failed")
        with self.assertRaisesRegex(client.JobFailed, r"(?s)failed on worker A: ValueError: unknown job kind 'x'"
                                                      r".*File \"worker.py\""):
            client.wait("j", timeout=1, poll=0.01)

    def test_a_new_try_starts_afresh(self):
        client.submit(JOB, "A")
        self.worker_takes(JOB, error={"job": JOB, "worker": "A", "error": "RuntimeError: out of memory",
                                      "traceback": ""})
        self.assertEqual(client.submit(JOB, "A"), "submitted")
        self.assertIsNone(client.error("j"))
        self.assertNotEqual(client.status("j"), "failed")
        with self.assertRaises(TimeoutError):
            client.wait("j", timeout=0.05, poll=0.01)

    def test_a_job_no_live_worker_serves_fails_after_a_while_not_at_its_timeout(self):

        client.submit(JOB, "A")
        with mock.patch.object(client, "UNSERVED", 0.05), mock.patch.object(client.servers, "workers", lambda q: []):
            with self.assertRaisesRegex(client.JobFailed, "queued on A, where no worker has run"):
                client.wait("j", timeout=30, poll=0.01)
        with mock.patch.object(client, "UNSERVED", 0.05), \
                mock.patch.object(client.servers, "workers", lambda q: [{"name": q}] if q == "A" else []):
            with self.assertRaises(TimeoutError):
                client.wait("j", timeout=0.2, poll=0.01)

    def test_a_file_that_left_without_either(self):
        client.submit(JOB, "A")
        self.worker_takes(JOB)
        self.assertEqual(client.status("j"), "failed")
        with self.assertRaisesRegex(client.JobFailed, "neither a record nor an error.json"):
            client.wait("j", timeout=1, poll=0.01)
        with self.assertRaisesRegex(ValueError, "neither queued nor finished"):
            client.wait("other", timeout=1, poll=0.01)


if __name__ == "__main__":
    unittest.main()
