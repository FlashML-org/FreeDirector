# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Import jobs on a real worker with tiny CPU stand-ins for the clip and the VAE."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

import torch

from freedirector.codecs import clip
from freedirector.inference import import_reuse
from freedirector.codecs import media
from freedirector import prompts
from freedirector.inference import sampler
from freedirector import worker


class VAE:
    dtype = torch.float32
    training = False


def encode(gen, px):
    t, h, w, _ = px.shape
    cv = sampler.canvas(w, h, t)
    n = sampler.CHANNELS * cv.latent_frames * (h // 16) * (w // 16)
    # Non-half-exact values; a one-byte change at the very end affects the signal.
    return (torch.arange(n) / 37 + int(px[-1, -1, -1, -1])).view(sampler.CHANNELS, cv.latent_frames, *cv.latent_hw)


def decode(gen, z):
    _, f, h, w = z.shape
    t = 17 * (f // 5) + 5
    rgb = torch.arange(3 * t * h * w * 256, dtype=torch.uint8) + int(z[0, 0, 0, 0])
    return rgb.view(3, t, h * 16, w * 16).permute(1, 2, 3, 0)


class ImportJobs(unittest.TestCase):
    def setUp(self):
        self.jobs = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(mock.patch.object(worker, "JOBS", str(self.jobs)))
        self.w = worker.Worker.__new__(worker.Worker)
        worker.Masks.__init__(self.w, "cpu")
        self.w.name = "T"
        self.w.gen = SimpleNamespace(devices=[], vae_device="cpu", vae=VAE())
        self.w.preview = SimpleNamespace(frames=mock.Mock(side_effect=lambda z: z))
        self.px = torch.arange(22 * 32 * 64 * 3, dtype=torch.uint8)
        self.saved = {}

        def load(path, start, frames, span, width, height, *, canvas, record, pad):
            self.assertTrue(canvas)
            record["tail_frames"] = 2 if pad else 0
            if pad:
                record["source_box"] = [2, 0, width - 2, height]
            return self.px.view(frames, height, width, 3).clone()

        def save(frames, path, *, snapshot_limit=0):
            self.saved[Path(path).parent.name, Path(path).name] = frames

        self.load = self.enterContext(mock.patch.object(clip, "load", side_effect=load))
        self.encode = self.enterContext(mock.patch.object(media, "encode_video", side_effect=encode))
        self.decode = self.enterContext(mock.patch.object(media, "decode_video", side_effect=decode))
        self.real_save = media.save_mp4
        self.save = self.enterContext(mock.patch.object(media, "save_mp4", side_effect=save))
        self.sheet = self.enterContext(mock.patch.object(media, "contact_sheet"))
        self.enterContext(mock.patch.object(worker.lt, "strip"))

    def submit(self, name, **options):
        job = dict(kind="import", id=name, path="one", prompt="first", frames=22, width=64, height=32, seed=3)
        job.update(options)
        rec = self.w.run(job)
        self.assertEqual(json.loads((self.jobs / name / "record.json").read_text()), rec)
        self.assertEqual(rec["job"], job)
        return rec, self.w.traj(name)

    def calls(self, count):
        self.assertEqual((self.encode.call_count, self.decode.call_count), (count, count))

    def test_full_resolution_psnr_matches_strided_byte_reference(self):
        import math
        x = self.px.view(3, 22, 32, 64).permute(1, 2, 3, 0)
        self.assertFalse(x.is_contiguous())
        for y in (x.contiguous(), 255 - x, x.roll(3, 1), torch.full_like(x, 255)):
            mse = (x.double() - y.double()).square().mean().item()
            self.assertAlmostEqual(worker._psnr(x, y), 10 * math.log10(255**2 / max(mse, 1e-10)), places=10)

    def test_hit_publishes_original_bytes_even_after_first_job_is_modified(self):
        self.save.side_effect = self.real_save
        a, _ = self.submit("a")
        self.assertFalse(a["import_mp4_reused"])
        names = ("video.mp4", "recon.mp4")
        original = [(self.jobs / "a" / name).read_bytes() for name in names]
        (self.jobs / "a/video.mp4").write_bytes(b"overwritten")
        (self.jobs / "a/recon.mp4").unlink()
        b, take = self.submit("b", seed=91, prompt="other")
        self.assertTrue(b["import_mp4_reused"])
        self.assertEqual((take["seed"], take["prompt"]), (91, "other"))
        self.assertEqual(b["recon_psnr_db"], a["recon_psnr_db"])
        self.assertEqual([(self.jobs / "b" / name).read_bytes() for name in names], original)
        self.assertEqual(self.save.call_count, 2)
        self.px[-1] ^= 1
        c, _ = self.submit("c")
        self.assertFalse(c["import_mp4_reused"])
        self.assertEqual(self.save.call_count, 4)
        self.calls(2)

    def test_media_snapshot_requires_two_files_and_is_evicted_with_its_latent(self):
        self.save.side_effect = self.real_save
        size = self.px.nbytes + encode(None, self.px.view(22, 32, 64, 3)).nbytes
        cache = self.w._import_reuse = import_reuse.ImportReuse(size + 1)
        self.submit("a")
        b, _ = self.submit("b")
        self.assertEqual(b["vae_reuse"], "hit")
        self.assertFalse(b["import_mp4_reused"])
        self.assertEqual(cache._bytes, size)
        cache.budget = size * 2 - 1
        self.submit("c")
        previous, = cache._mp4
        self.assertGreater(cache._bytes, size)
        self.px[-1] ^= 1
        self.submit("d")
        self.assertNotIn(previous, cache._mp4)
        self.assertEqual(set(cache._mp4), set(cache._pairs))
        self.assertEqual(cache._bytes, size + sum(p.stat().st_size for p in (self.jobs / "d").glob("*.mp4")))

    def test_only_the_round_trip_is_reused(self):
        a, first = self.submit("a")
        expected = worker.load_traj("a")
        recon = self.saved["a", "recon.mp4"].clone()
        first["video"].zero_()
        first["audio"].fill_(1)
        self.saved["a", "recon.mp4"].zero_()
        b, second = self.submit("b", prompt="new caption", path="another", pad=True, start_s=2, seed=8,
                                audio_from="sound")
        self.assertEqual((a["vae_reuse"], b["vae_reuse"]), ("miss", "hit"))
        self.assertGreaterEqual(b["clip_load_s"], 0)
        self.assertEqual((b["tail_frames"], b["source_box"]), (2, [2, 0, 62, 32]))
        self.assertNotIn("source_box", a)
        self.assertEqual(b["recon_psnr_db"], a["recon_psnr_db"])
        self.assertEqual((second["prompt"], second["seed"]), ("new caption", 8))
        self.assertTrue(torch.equal(second["video"], expected["video"]))
        self.assertTrue(torch.equal(self.saved["b", "video.mp4"].flatten(), self.px))
        self.assertTrue(torch.equal(self.saved["b", "recon.mp4"], recon))
        eps, eps_audio = sampler.seed_noise(sampler.canvas(64, 32, 22), 8, "cpu")
        self.assertTrue(torch.equal(second["eps"], eps))
        self.assertTrue(torch.equal(second["eps_audio"], eps_audio))
        self.assertFalse(second["audio"].any())
        for state in second["states"]:
            self.assertTrue(torch.equal(state["x"], sampler.noised(expected["video"], eps, state["sigma"]).half()))

        second["video"].zero_()
        self.saved["b", "recon.mp4"].zero_()
        self.submit("c")
        self.assertEqual((self.jobs / "a/traj.pt").read_bytes(), (self.jobs / "c/traj.pt").read_bytes())
        self.assertTrue(torch.equal(self.saved["c", "recon.mp4"], recon))
        self.assertEqual([c.kwargs["title"] for c in self.sheet.call_args_list], ["a", "b", "c"])
        self.assertEqual((self.load.call_count, self.w.preview.frames.call_count), (3, 3))
        self.calls(1)

    def test_noise_from_is_checked_and_copied_even_on_a_hit(self):
        _, ref = self.submit("ref")
        _, take = self.submit("draft", noise_from="ref", seed=91)
        for key in ("eps", "eps_audio"):
            self.assertTrue(torch.equal(take[key], ref[key]))
            self.assertNotEqual(take[key].data_ptr(), ref[key].data_ptr())
        self.w.traj_cache["bad"] = dict(eps=torch.zeros(1))
        with mock.patch.object(self.w._import_reuse, "decode") as decode_hit:
            with self.assertRaisesRegex(ValueError, "noise_from bad"):
                self.submit("wrong", noise_from="bad")
            decode_hit.assert_not_called()
        self.calls(1)

    def test_inversion_still_uses_each_jobs_conditioning(self):
        def invert(enc, cv, z, audio, eps_audio, sig, asig, iters):
            return [], torch.full_like(z, iters), {"caption": enc, "iters": iters}

        with mock.patch.object(prompts, "load", side_effect=lambda prompt: prompt), \
                mock.patch.object(self.w, "invert", side_effect=invert) as solve:
            for i in (1, 2):
                rec, traj = self.submit(str(i), prompt=f"caption {i}", noise="invert", invert_iters=i)
                self.assertEqual(rec["inversion"], {"caption": f"caption {i}", "iters": i})
                self.assertTrue((traj["eps"] == i).all())
            self.assertEqual(solve.call_count, 2)
        self.calls(1)

    def test_changed_tail_and_reshaped_bytes_miss(self):
        _, first = self.submit("a")
        self.px[-1] -= 1
        _, second = self.submit("b")
        self.assertFalse(torch.equal(first["video"], second["video"]))
        self.submit("portrait", width=32, height=64)
        self.calls(3)

    def test_model_precision_and_worker_scope(self):
        self.submit("a")
        self.w.gen.vae.dtype = torch.float16
        self.submit("b")
        old = weakref.ref(self.w.gen.vae)
        self.w.gen.vae = VAE()
        self.assertIsNone(old())
        self.submit("c")
        with torch.autocast("cpu"):
            self.submit("d")
        self.w.model = "different"
        self.submit("e")
        fresh = worker.Worker.__new__(worker.Worker)
        worker.Masks.__init__(fresh, "cpu")
        fresh.name, fresh.model, fresh.gen, fresh.preview = "U", self.w.model, self.w.gen, self.w.preview
        self.w = fresh
        self.submit("f")
        self.calls(6)

    def test_failed_decode_does_not_publish_a_partial_entry(self):
        self.decode.side_effect = RuntimeError("decode failed")
        with self.assertRaisesRegex(RuntimeError, "decode failed"):
            self.submit("failed")
        self.decode.side_effect = decode
        self.submit("retry")
        self.calls(2)

    def test_budget_evicts_least_recent_and_skips_oversize_before_hashing(self):
        size = self.px.nbytes + encode(None, self.px.view(22, 32, 64, 3)).nbytes
        cache = self.w._import_reuse = import_reuse.ImportReuse(2 * size)
        for i, value in enumerate([1, 2, 1, 3, 1, 2]):
            self.px[-1] = value
            self.submit(str(i))
        self.calls(4)
        self.assertEqual(cache._bytes, 2 * size)
        self.assertTrue(all(t.device.type == "cpu" and not t.requires_grad
                            for pair in cache._pairs.values() for t in pair))
        self.w._import_reuse = import_reuse.ImportReuse(self.px.nbytes - 1)
        with mock.patch.object(import_reuse.hashlib, "sha256", side_effect=AssertionError("oversized")):
            self.assertEqual(self.submit("big")[0]["vae_reuse"], "bypass")
            self.submit("repeat")
        self.calls(6)


if __name__ == "__main__":
    unittest.main()
