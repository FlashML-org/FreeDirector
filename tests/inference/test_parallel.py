"""Optional resident multi-GPU worker. CPU contracts and CUDA peer equivalence."""
import unittest
from unittest.mock import patch
import torch

from freedirector.inference import parallel


class Layout(unittest.TestCase):
    def setUp(self):
        self.base = [torch.device("cuda:0"), torch.device("cuda:1")]
        self.gpus = [dict(id=f"GPU-0000000{i}-aaaa", index=i) for i in range(6)]

    def test_opt_in(self):
        self.assertEqual(parallel.helpers(None, self.base, self.gpus), [])
        choices = parallel.helpers("GPU-00000005,GPU-00000002", self.base, self.gpus, parallel_ff=True)
        self.assertEqual(choices, [torch.device("cuda:5"), torch.device("cuda:2")])

    def test_invalid_or_shared(self):
        for spec in ("", "2", "2,2", "0,3", "1,3", "2,6", "GPU-00000002,GPU-00000002-aaaa"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parallel.helpers(spec, self.base, self.gpus)
        for options in (dict(stream=True), dict(stage=1)):
            with self.assertRaises(ValueError):
                parallel.helpers("2,3", self.base, self.gpus, **options)
        with self.assertRaises(ValueError):
            parallel.helpers(None, self.base, self.gpus, parallel_ff=True)

    def test_rows(self):
        for shape in ((7301, 7), (1, 5231, 8), (2, 91, 4)):
            calls = []
            def f(t):
                calls.append(t.size(-2))
                return t.square() + t
            x = torch.randn(shape)
            y = parallel._rows(x, f, [("cpu", f)] * 3)
            self.assertEqual(sum(calls), x.size(-2))
            self.assertEqual(len(calls), 4 if x.size(-2) >= 4096 else 1)
            self.assertTrue(torch.equal(y, x.square() + x))

    def test_clip_loop_keeps_order_padding_and_overlap(self):
        class Codec(torch.nn.Module):
            def _encode_clip(self, x):
                return x * 2

            def _decode_clip(self, x):
                return x + 1

            def _encode(self, x):
                padded = torch.cat([x, x[:, :, -1:]], 2)
                return torch.cat([self._encode_clip(v) for v in padded.split(4, 2)], 2)[:, :, :-1]

            def _decode(self, z):
                return self._decode_clip(z[:, :, :-1]) + self._decode_clip(z[:, :, 1:])

        original = Codec().eval()
        calls = []
        def run(instance, window):
            calls.append(instance.method)
            return getattr(original, instance.method)(window)
        x = torch.arange(11).reshape(1, 1, -1)
        with patch.object(torch.cuda, "Stream", return_value=None), patch.object(parallel._Windows, "__call__", run):
            view = parallel._codec(original, ["cpu", "cpu"])
            for method in ("_encode", "_decode"):
                self.assertTrue(torch.equal(getattr(view, method)(x), getattr(original, method)(x)))
            self.assertEqual(calls, ["_encode_clip"] * 3 + ["_decode_clip"] * 2)
            view.parallel_enabled = False
            self.assertTrue(torch.equal(view._encode(x), original._encode(x)))
            self.assertEqual(len(calls), 5)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "two GPUs required")
    def test_peer_stream_lifetime(self):
        devices = [torch.device("cuda", i) for i in range(2)]
        replicas = [(d, torch.nn.Identity()) for d in devices]
        streams = [torch.cuda.Stream(device=devices[0]) for _ in devices]
        with torch.cuda.stream(torch.cuda.Stream(device=devices[0])):
            x = torch.randn(1, 3, 27, 24, 24, device=devices[0])
            work = parallel._Windows(replicas, streams, "forward")
            actual = torch.cat([work(part) for part in x.split(5, dim=2)], dim=2)
            self.assertTrue(torch.equal(actual, x))
