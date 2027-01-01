# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The worker's job handling without the model: a failed job writes error.json and leaves nothing
behind for the next job, records are written whole, and edits.Blend finds the source's states by
step number.

    python -m unittest tests.inference.test_worker
"""
import contextlib
import io
import json
import os
import pickle
import tempfile
import types
import unittest
import warnings
from unittest import mock

import numpy as np
import torch

from freedirector.inference import attention, edits
from freedirector import prompts
from freedirector.inference import sampler
from freedirector import worker
from freedirector.harness import client
from freedirector.worker import Masks, Worker

CV = sampler.canvas(960, 544, 124)
BOX = {"box": [0.2, 0.2, 0.6, 0.8]}
RAN = []


def ran():
    RAN.append(True)


class Ran:
    def __reduce__(self):
        return ran, ()


class Jobs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        for module, name in ((worker, "JOBS"), (client, "JOBS"), (client, "QUEUE")):
            patch = mock.patch.object(module, name, os.path.join(tmp.name, name.lower()))
            patch.start()
            self.addCleanup(patch.stop)
        self.worker = Worker.__new__(Worker)                    # no model: the jobs below fail before it
        Masks.__init__(self.worker, "cpu")
        self.worker.name, self.worker.gen = "T", None
        f, (h, w) = CV.latent_frames, CV.latent_hw
        self.src = dict(geometry=(960, 544, 124), seed=0, prompt="a dog on a lawn", stop=None,
                        states=[dict(step=s, x=torch.zeros(sampler.CHANNELS, f, h, w).half(), xa=torch.zeros(8, 32))
                                for s in range(8)],
                        eps=torch.randn(sampler.CHANNELS, f, h, w), eps_audio=torch.zeros(8, 32),
                        video=torch.zeros(sampler.CHANNELS, f, h, w), audio=torch.zeros(8, 32))
        self.worker.traj_cache = {"take": self.src}

    def test_a_failed_job_writes_error_json(self):
        job = {"id": "j1", "kind": "nope"}
        client.submit(job, "T")
        queue = os.path.join(client.QUEUE, "T")
        os.makedirs(os.path.join(queue, "done"))
        with contextlib.redirect_stdout(io.StringIO()) as log:
            worker.run_queued(self.worker, os.path.join(queue, "j1.json"), os.path.join(queue, "done"))
        self.assertIn("j1: FAILED", log.getvalue())
        err = client.error("j1")
        self.assertEqual(err["error"], "ValueError: unknown job kind 'nope'")
        self.assertIn("Traceback", err["traceback"])
        self.assertEqual((err["worker"], err["job"]), ("T", job))
        self.assertTrue(os.path.exists(os.path.join(queue, "done", "j1.json")))
        with self.assertRaisesRegex(client.JobFailed, "unknown job kind 'nope'"):
            client.wait("j1", timeout=1, poll=0.01)

    def test_a_broken_gpu_stops_the_worker_once_its_job_left_the_queue(self):

        queue = os.path.join(client.QUEUE, "T")
        os.makedirs(os.path.join(queue, "done"))
        for job_id, message, stops in (("j1", "CUDA error: device-side assert triggered", True),
                                       ("j2", "CUDA out of memory. Tried to allocate 2.00 GiB", False)):
            client.submit({"id": job_id, "kind": "branch", "source": "take"}, "T")
            queued, freed = os.path.join(queue, f"{job_id}.json"), []

            def run(job, message=message):
                raise RuntimeError(message)

            def empty_cache(queued=queued, freed=freed, stops=stops):
                if stops:
                    raise RuntimeError("CUDA error: device-side assert triggered")
                freed.append(os.path.exists(queued))
            with mock.patch.object(self.worker, "run", run), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(worker.torch.cuda, "empty_cache", empty_cache):
                if stops:
                    with self.assertRaisesRegex(SystemExit, "the GPU's context is broken by job j1"):
                        worker.run_queued(self.worker, os.path.join(queue, f"{job_id}.json"),
                                          os.path.join(queue, "done"))
                else:
                    worker.run_queued(self.worker, os.path.join(queue, f"{job_id}.json"), os.path.join(queue, "done"))
            self.assertTrue(os.path.exists(os.path.join(queue, "done", f"{job_id}.json")))
            self.assertFalse(os.path.exists(os.path.join(queue, f"{job_id}.json")))
            self.assertIn(message, client.error(job_id)["error"])
            self.assertEqual(freed, [] if stops else [False])

    def test_the_worker_keeps_large_cached_blocks_whole_from_its_start_unless_the_operator_set_its_allocator(self):

        settings = torch._C._accelerator_getAllocatorSettings
        self.addCleanup(torch._C._accelerator_setAllocatorSettings, settings())
        state = mock.Mock(**{"stop_requested.return_value": True})
        for given, kept in (("", f"max_split_size_mb:{worker.UNSPLIT_MB}"),
                            ("garbage_collection_threshold:0.6", "garbage_collection_threshold:0.6")):
            torch._C._accelerator_setAllocatorSettings(given)
            seen = []
            loaded = lambda *args: seen.append(settings()) or mock.Mock(**{"peaks.return_value": {}})
            with self.subTest(given=given), warnings.catch_warnings(record=True) as said, \
                    mock.patch.object(worker, "devices", lambda *args: [types.SimpleNamespace(index=0)]), \
                    mock.patch("freedirector.runtime.gpu_select.inventory", return_value=([{"id": "G0"}], None)), \
                    mock.patch("freedirector.runtime.servers.State", return_value=state), mock.patch.object(worker, "Worker", loaded), \
                    mock.patch.object(worker, "QUEUE", os.path.join(self.tmp, "queue")), \
                    contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("always")
                worker.serve("T")
                old = [str(w.message) for w in said if issubclass(w.category, (DeprecationWarning, FutureWarning))]
                self.assertEqual((seen, old), ([kept], []))

    def test_nothing_carries_over_from_a_failed_job(self):
        """The first job's attention records and the noise its state op made stayed on the worker:
        the second job's in-loop reframe got that noise instead of its source's."""
        seen = {}

        def sample(*args, **kwargs):
            seen.setdefault("records", []).append(len(attention.CONTROL.records))
            raise RuntimeError("out of memory")

        def reframe(at, eps, *args):
            seen["reframe_eps"] = eps

        first = {"id": "j1", "kind": "branch", "source": "take", "start": 2, "record": ["dog"],
                 "state_ops": [{"type": "renoise", "mask": BOX, "seed": 3}]}
        second = {"id": "j2", "kind": "branch", "source": "take", "start": 2,
                  "reframe_at": {"at": 4, "end_scale": 1.2}}
        with mock.patch.object(prompts, "load"), mock.patch.object(prompts, "token_rows", return_value=[0, 1]), \
                mock.patch.object(sampler, "sample", side_effect=sample), \
                mock.patch("freedirector.control.direct.ReframeAt", side_effect=reframe):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self.worker.run(first)
            self.assertEqual(seen["records"], [1])
            self.assertEqual((attention.CONTROL.records, attention.CONTROL.edits), ([], []))
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self.worker.run(second)
        self.assertIs(seen["reframe_eps"], self.src["eps"])

    def test_a_state_handed_back_as_a_file_is_where_a_job_starts(self):

        f, (h, w) = CV.latent_frames, CV.latent_hw
        state = torch.randn(sampler.CHANNELS, f, h, w)
        files = {"be.npy": state.numpy().astype(">f4"), "half.pt": state.half(), "wrong.npy": state[:, 1:].numpy(),
                 "int.pt": state.int(), "nan.npy": state.numpy().copy(), "dict.pt": {"x": state},
                 "objects.npy": np.array([{"x": 1}], dtype=object)}
        files["nan.npy"][0, 0, 0, 0] = np.nan
        for name, value in files.items():
            path = os.path.join(self.tmp, name)
            np.save(path, value) if name.endswith(".npy") else torch.save(value, path)
        seen = []

        def sample(gen, enc, cv, seed, start, stop, x, xa, hook, held=None):
            seen.append((start, x))
            raise RuntimeError("sampled")
        with mock.patch.object(prompts, "load"), mock.patch.object(sampler, "sample", side_effect=sample):
            for job in ({"kind": "branch", "start": 3, "state": {"file": os.path.join(self.tmp, "be.npy")}},
                        {"kind": "repair", "start": 5, "mask": BOX,
                         "state": {"file": os.path.join(self.tmp, "half.pt")}}):
                with self.assertRaisesRegex(RuntimeError, "sampled"):
                    self.worker.run({"id": job["kind"], "source": "take", **job})
            self.assertEqual([s for s, _ in seen], [3, 5])
            torch.testing.assert_close(seen[0][1], state)
            torch.testing.assert_close(seen[1][1], state.half().float())
            c = sampler.CHANNELS
            for name, error in (("wrong.npy", rf"has shape \[{c}, {f - 1}, {h}, {w}\], not \[{c}, {f}, {h}, {w}\]"),
                                ("int.pt", "holds torch.int32, not floats"), ("nan.npy", "holds NaN or inf"),
                                ("dict.pt", "holds a dict, not one array"),
                                ("objects.npy", "not an array the worker reads as data"),
                                ("none.npy", "no such file")):
                with self.subTest(file=name), self.assertRaisesRegex(ValueError, error):
                    self.worker.run({"id": "b", "kind": "branch", "source": "take", "start": 3,
                                     "state": {"file": os.path.join(self.tmp, name)}})
            for job in ({"kind": "harmonize", "source": "take"}, {"kind": "generate"},
                        {"kind": "branch", "source": "take", "flowedit": {}}):
                with self.subTest(job=job), self.assertRaisesRegex(ValueError, "state is the state a job starts"):
                    self.worker.run({"id": "s", **job, "state": {"file": os.path.join(self.tmp, "be.npy")}})
        self.assertEqual(len(seen), 2)

    def test_array_files_are_read_as_data_never_as_code(self):
        """A mask's or a state's file is the agent's: torch.load's pickles would run what the file names (a text
        pickle written byte by byte is enough), so the worker reads one array, weights only."""
        evil = os.path.join(self.tmp, "evil.pt")
        torch.save(Ran(), evil)
        with open(os.path.join(self.tmp, "text.pt"), "w") as fh:
            fh.write(f"c{__name__}\nran\n(tR.")
        for path in (evil, os.path.join(self.tmp, "text.pt")):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "not an array the worker reads as data"):
                worker.load_array(path, "state")
        self.assertEqual(RAN, [])
        mask = np.zeros((32, 34, 60), bool)
        mask[:, 10:20, 20:30] = True
        np.save(os.path.join(self.tmp, "m.npy"), mask)
        m = worker._load_grid(os.path.join(self.tmp, "m.npy"), (32, 34, 60), "latent_file")
        self.assertEqual((m.dtype, int(m.sum())), (torch.bool, 3200))
        with self.assertRaisesRegex(ValueError, "is it a mask for 'file'"):
            worker._load_grid(os.path.join(self.tmp, "m.npy"), (32, 17, 30), "latent_file")

    def test_a_stored_trajectory_is_read_as_data_never_as_code(self):

        planted = worker.job_dir("planted")
        os.makedirs(planted)
        torch.save({**self.src, "video": Ran()}, os.path.join(planted, "traj.pt"))
        with self.assertRaises(pickle.UnpicklingError):
            worker.load_traj("planted")
        self.assertEqual(RAN, [])
        torch.save(self.src, os.path.join(planted, "traj.pt"))
        self.assertEqual(worker.load_traj("planted")["geometry"], (960, 544, 124))

    def test_records_are_written_whole(self):
        out = os.path.join(self.tmp, "out")
        os.makedirs(out)
        self.worker._finish_record({"a": 1}, out, 0.0)

        def broken(obj, fh, **kwargs):
            fh.write('{"a": ')
            raise OSError("disk full")

        with mock.patch.object(json, "dump", side_effect=broken), self.assertRaises(OSError):
            self.worker._finish_record({"a": 2}, out, 0.0)
        with open(os.path.join(out, "record.json")) as f:
            self.assertEqual(json.load(f)["a"], 1)
        self.assertEqual(os.listdir(out), ["record.json"])

    def test_a_repair_holding_its_surroundings_clean_shows_the_model_the_cells_it_does_not_draw(self):
        """hold "clean" hands the sampler the source's clean latents and every cell outside the repair's region; by
        default the held cells stay at the source's noised states and the sampler is told nothing."""
        seen = []

        def sample(gen, enc, cv, seed, start, stop, x, xa, hook, held=None):
            seen.append(held)
            raise RuntimeError("sampled")
        with mock.patch.object(prompts, "load"), mock.patch.object(sampler, "sample", side_effect=sample):
            for more in ({}, {"hold": "noised"}, {"hold": "clean"}):
                with self.assertRaisesRegex(RuntimeError, "sampled"):
                    self.worker.run({"id": "r", "kind": "repair", "source": "take", "start": 1, "mask": BOX, **more})
        self.assertEqual(seen[:2], [None, None])
        clean, cells = seen[2]
        self.assertIs(clean, self.src["video"])
        self.assertEqual(tuple(cells.shape), CV.grid)
        f, h, w = CV.grid
        self.assertFalse(cells[:, h // 2, w // 2 - 2].any())           # inside the box: drawn
        self.assertTrue(cells[:, 0].all() and cells[:, :, -1].all())   # far from it: held


class HeldClean(unittest.TestCase):
    """sampler.sample's held cells, with a transformer that records what it is shown."""

    def sample(self, held):
        cv, shown = sampler.canvas(64, 64, 22), []

        def transformer(hidden_states, audio_hidden_states, timestep, timestep_indices, video_indices, **kwargs):
            shown.append((hidden_states[0].clone(), timestep[timestep_indices][video_indices]))
            return torch.ones_like(hidden_states), torch.zeros_like(audio_hidden_states)
        f, (h, w) = cv.latent_frames, cv.latent_hw
        clean = torch.full((sampler.CHANNELS, f, h, w), 5.0)
        cells = torch.zeros(cv.grid, dtype=torch.bool)
        cells[:, :, 0] = True
        gen = types.SimpleNamespace(device="cpu", steps=8, transformer=transformer)
        prompt = {"text_token_tags": torch.ones(4, dtype=torch.long), "prompt_embeds": torch.zeros(4, 8)}
        contexts = []
        n = cells.numel()
        # Stand in only for the backend sequence layout and CUDA synchronization.
        layout = dict(position_ids=torch.arange(n), token_tags=torch.zeros(n),
                      video_indices=torch.arange(n), audio_indices=torch.arange(0),
                      text_indices=torch.arange(0), seq=None)
        with mock.patch.object(sampler.Layouts, "get", return_value=layout), \
                mock.patch.object(sampler, "set_layout"), mock.patch.object(torch.cuda, "synchronize"):
            res = sampler.sample(gen, lambda i: prompt, cv, 0, start=1, stop=4, x=torch.zeros_like(clean),
                                 hook=contexts.append, held=(clean, cells) if held else None)
        return cv, clean, cells, shown, contexts, res

    def test_the_model_sees_the_held_cells_almost_clean_at_every_step(self):
        cv, clean, cells, shown, contexts, res = self.sample(held=True)
        still = cells.flatten()
        rows = sampler.to_rows(sampler.HELD_T * clean + (1 - sampler.HELD_T) * res.eps)
        self.assertEqual(len(shown), 3)
        for (seen, times), ctx in zip(shown, contexts):
            torch.testing.assert_close(seen[still], rows[still])
            self.assertTrue((times[still] == sampler.HELD_T).all())
            torch.testing.assert_close(seen[~still], sampler.to_rows(ctx.x)[~still])       # drawn: the step's state
            self.assertEqual(len(times[~still].unique()), 1)
            self.assertLess(float(times[~still][0]), sampler.HELD_T)
            pixels = sampler.to_rows(ctx.x0)
            self.assertTrue((pixels[still] == 5).all())                                    # its prediction is the clip
            self.assertFalse((pixels[~still] == 5).any())

    def test_without_held_cells_every_row_is_at_the_step(self):
        _, _, _, shown, contexts, _ = self.sample(held=False)
        for (seen, times), ctx in zip(shown, contexts):
            torch.testing.assert_close(seen, sampler.to_rows(ctx.x))
            self.assertEqual(len(times.unique()), 1)


class BlendBySteps(unittest.TestCase):
    """edits.Blend took the source's states by position, wrong for a trajectory missing a step."""

    def hold(self, steps, step, stop=None):
        src = types.SimpleNamespace(states=[dict(step=s, x=torch.full((1, 1, 2, 2), float(s))) for s in steps],
                                    video=torch.full((1, 1, 2, 2), 99.0), stop=stop)
        ctx = types.SimpleNamespace(step=step, sigma=0.5, sigma_next=0.4, x=torch.zeros(1, 1, 2, 2),
                                    x0=torch.zeros(1, 1, 2, 2), x_next=None)
        edits.Blend(src, torch.zeros(1, 2, 2))(ctx)            # nothing editable: the source's next state
        return float(ctx.x_next.flatten()[0])

    def test_states_by_step(self):
        sparse = [0, 1, 2, 3, 5, 6, 7]
        self.assertEqual(self.hold(sparse, 2), 3.0)
        self.assertEqual(self.hold(sparse, 4), 5.0)
        self.assertEqual(self.hold(sparse, 7), 99.0)                # the finished take's video
        self.assertEqual(self.hold([2, 3, 4, 5, 6, 7], 3), 4.0)
        self.assertEqual(self.hold([0, 1, 2, 3], 3, stop=4), 99.0)  # an explore job's video enters its stop
        with self.assertRaisesRegex(ValueError, "no state entering step 4"):
            self.hold(sparse, 3)


if __name__ == "__main__":
    unittest.main()
