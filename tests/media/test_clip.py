# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A clip of a stored take as a take of its own (Worker.clip_take): every state cut to the clip's latent frames, the
seed noise with them, the soundtrack's latents over the same seconds; a clip that does not start a VAE chunk or does
not hold 5n + 2 latent frames is refused (no model or GPU needed: the decoder is stubbed).

    python -m unittest tests.media.test_clip
"""
import os
import tempfile
import types
import unittest
from unittest import mock

import torch

from freedirector.codecs import media
from freedirector.inference import sampler
from freedirector.worker import Worker

CV = sampler.canvas(960, 544, 124)                      # 37 latent frames


def take():
    g = torch.Generator().manual_seed(0)
    f, (h, w), a = CV.latent_frames, CV.latent_hw, CV.audio_latents * sampler.AUDIO_CHANNELS
    v = lambda: torch.randn(24, f, h, w, generator=g)
    s = lambda: torch.randn(a, 32, generator=g)
    return {"states": [dict(step=k, sigma=1 - k / 8, x=v(), x0=v(), xa=s(), x0a=s()) for k in range(3)],
            "video": v(), "audio": s(), "eps": v(), "eps_audio": s(), "seed": 3, "prompt": "the take",
            "geometry": (CV.width, CV.height, CV.frames), "steps": 8}


class ClipTake(unittest.TestCase):
    def clip(self, src, latents):
        out = tempfile.mkdtemp()
        stub = types.SimpleNamespace(dev="cpu", gen=None, traj_cache={}, _finish_record=lambda r, o, s: r)
        with mock.patch.object(media, "decode_video", return_value=torch.zeros(1, 4, 4, 3, dtype=torch.uint8)), \
                mock.patch.object(media, "decode_audio", return_value=(torch.zeros(1, 8), 16000)), \
                mock.patch.object(media, "save_mp4"), mock.patch.object(media, "contact_sheet"):
            Worker.clip_take(stub, {"id": "c", "source": "take", "latents": latents, "prompt": "the clip"}, src, CV,
                             out, {}, 0.0)
        return torch.load(os.path.join(out, "traj.pt"), weights_only=False)

    def test_a_clip_holds_its_frames_of_every_state_and_its_seconds_of_sound(self):
        src = take()
        traj = self.clip(src, [5, 16])                  # 12 latent frames: 2 chunks + 2, video frames 17-55
        part = sampler.canvas(CV.width, CV.height, 39)
        self.assertEqual(traj["geometry"], (CV.width, CV.height, 39))
        for mine, theirs in zip(traj["states"], src["states"]):
            self.assertTrue(torch.equal(mine["x"], theirs["x"][:, 5:17]))
            self.assertTrue(torch.equal(mine["x0"], theirs["x0"][:, 5:17]))
        self.assertTrue(torch.equal(traj["eps"], src["eps"][:, 5:17]))
        self.assertTrue(torch.equal(traj["video"], src["video"][:, 5:17]))
        a0, n, full = round(17 / 24 * 40), part.audio_latents, CV.audio_latents
        want = torch.cat([src["audio"][a0:a0 + n], src["audio"][full + a0:full + a0 + n]])
        self.assertTrue(torch.equal(traj["audio"], want))
        self.assertEqual(traj["clip_of"], {"source": "take", "latents": [5, 16], "frames": [17, 55],
                                           "audio": [a0, a0 + n]})
        self.assertEqual(traj["prompt"], "the clip")

    def test_a_clip_off_the_vae_chunks_is_refused(self):
        for latents in ([6, 17], [5, 15]):
            with self.subTest(latents=latents), self.assertRaisesRegex(ValueError, "5n \\+ 2"):
                self.clip(take(), latents)


if __name__ == "__main__":
    unittest.main()
