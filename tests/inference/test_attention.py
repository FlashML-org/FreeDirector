# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""freedirector.inference.attention: the cached window groups, and the controlled window softmax against VDN's float64
reference, and the controlled full attention of MiniMax-H3 as released against a float64 one (the softmax
tests need a GPU: the flash kernel with log-sum-exp runs on CUDA / ROCm only).

    python -m unittest tests.inference.test_attention
"""
import types
import unittest
from unittest import mock

import torch

from freedirector.inference import attention, edits
if not torch.cuda.is_available():
    raise unittest.SkipTest("Window attention requires the VDN runtime and a visible GPU")

from src.models.sequence_layout import SequenceLayout
from src.models.softmax_attention.window import window_bounds, window_softmax_reference

DEV = "cuda" if torch.cuda.is_available() else None
TEXT, FRAMES, TOKENS, AUDIO, HEADS, DIM = 12, 4, 16, 6, 4, 64
VIDEO = FRAMES * TOKENS
LAYOUT = SequenceLayout(seq_len=TEXT + VIDEO + AUDIO, video_start=TEXT, num_frames=FRAMES,
                        tokens_per_frame=TOKENS, text_start=0, text_len=TEXT)
BOUNDS = window_bounds(FRAMES, 0, 1)        # frames 1 and 2 in window groups, the anchors 0 and 3 dense
SCALE = DIM ** -0.5
ATTN = types.SimpleNamespace(anchor_frames="both", layer_index=0)
PHRASE = [3, 4]                             # the phrase's text rows


def reference(q, k, v, query_bias):
    """VDN's float64 window softmax with `query_bias` [VIDEO] added to each video query's logits on the
    phrase (one more q / k column carries it), and the phrase's attention per video query, averaged
    over heads (a last v column)."""
    q, k, v = (x.double().cpu() for x in (q, k, v))
    qx, kx, vx = (torch.zeros(LAYOUT.seq_len, HEADS, 2, dtype=torch.float64) for _ in range(3))
    qx[TEXT:TEXT + VIDEO, :, 0] = query_bias.double()[:, None]
    kx[PHRASE, :, 0] = 1 / SCALE
    vx[PHRASE, :, 1] = 1
    out = window_softmax_reference(torch.cat([q, qx], -1), torch.cat([k, kx], -1), torch.cat([v, vx], -1),
                                   LAYOUT, BOUNDS, SCALE, "both")
    return out[..., :DIM], out[TEXT:TEXT + VIDEO, :, DIM + 1].mean(1)


def dense_reference(q, k, v, query_bias):
    """The float64 full softmax, every query over every key, with `query_bias` and the phrase's attention as in
    reference()."""
    q, k, v = (x.double().cpu() for x in (q, k, v))
    s = torch.einsum("qhd,khd->hqk", q, k) * SCALE
    s[:, TEXT:TEXT + VIDEO, PHRASE] += query_bias.double()[None, :, None]
    p = s.softmax(-1)
    return torch.einsum("hqk,khd->qhd", p, v), p[:, TEXT:TEXT + VIDEO, PHRASE].sum(-1).mean(0)


class RegionBias(unittest.TestCase):
    def test_a_region_bias_without_outside_steers_only_the_region(self):
        """outside defaulted to -4: a call that left it out also pushed the phrase out of the rest of the
        frame (to 1/55 of its weight)."""
        region = torch.zeros(FRAMES, 2, 2, dtype=torch.bool)
        region[:, 0, 0] = True
        b = edits.region_bias(PHRASE, region)
        self.assertEqual(sorted(set(b.query_bias.tolist())), [0.0, 2.0])


@unittest.skipIf(DEV is None, "needs a GPU")
class WindowSoftmax(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        q, k, v = (torch.randn(LAYOUT.seq_len, HEADS, DIM, generator=g).mul(2) for _ in range(3))
        k[PHRASE[0]] = q[TEXT + 5]              # the phrase holds nearly all the attention of a query in an
        k[PHRASE[1]] = q[TEXT + TOKENS + 5]     # anchor frame (the dense group) and of one in a window group
        self.q, self.k, self.v = (x.to(DEV, torch.bfloat16) for x in (q, k, v))

    def tearDown(self):
        attention.CONTROL.clear()

    def run_softmax(self, *edits, records=()):
        attention.CONTROL.clear()
        attention.CONTROL.step = 1
        attention.CONTROL.edits, attention.CONTROL.records = list(edits), list(records)
        out = attention.controlled_window_softmax(ATTN, self.q, self.k, self.v, LAYOUT, BOUNDS, SCALE, True)
        self.assertEqual(out.dtype, self.q.dtype)
        return out

    def assert_matches(self, out, query_bias):
        want = reference(self.q, self.k, self.v, query_bias)[0]
        self.assertTrue(bool(torch.isfinite(out).all()))
        torch.testing.assert_close(out.double().cpu(), want, atol=2e-2, rtol=2e-2)

    def test_zero_bias_keeps_the_output(self):
        """A zero bias reproduces the unmodulated output: a scalar 0, and every query a region's negative
        bias leaves at 0."""
        plain = self.run_softmax()
        self.assert_matches(plain, torch.zeros(VIDEO))
        torch.testing.assert_close(self.run_softmax(attention.Bias(PHRASE, 0.0)).float(), plain.float(),
                                   atol=2e-2, rtol=2e-2)
        region = torch.zeros(VIDEO, dtype=torch.bool)
        region[TOKENS:2 * TOKENS] = True
        out = self.run_softmax(attention.Bias(PHRASE, torch.where(region, -30.0, 0.0).to(DEV)))
        kept = torch.ones(LAYOUT.seq_len, dtype=torch.bool)
        kept[TEXT:TEXT + VIDEO] = ~region
        torch.testing.assert_close(out[kept.to(DEV)].float(), plain[kept.to(DEV)].float(), atol=2e-2, rtol=2e-2)
        self.assertGreater((out.float() - plain.float()).abs().max().item(), 0.5)

    def test_strong_suppression_matches_float64(self):
        """The phrase pushed down by 30 nats where it holds nearly all of a query's attention gives the
        float64 softmax (a correction of the unbiased output would divide by a sum that rounds to 0 there)."""
        self.assert_matches(self.run_softmax(attention.Bias(PHRASE, -30.0)), torch.full((VIDEO,), -30.0))

    def test_moderate_suppression_matches_float64(self):
        """And at -4, where such a correction amplified the bf16 output's rounding up to e^4."""
        self.assert_matches(self.run_softmax(attention.Bias(PHRASE, -4.0)), torch.full((VIDEO,), -4.0))

    def test_positive_bias_matches_float64(self):
        self.assert_matches(self.run_softmax(attention.Bias(PHRASE, 1.4)), torch.full((VIDEO,), 1.4))

    def test_records_read_the_edited_attention(self):
        """A record reads the attention after the edits (-30, and +1.4: a reweight x4)."""
        for value in (-30.0, 1.4):
            record = attention.Record("phrase", PHRASE)
            self.run_softmax(attention.Bias(PHRASE, value), records=[record])
            want = reference(self.q, self.k, self.v, torch.full((VIDEO,), value))[1]
            torch.testing.assert_close(record.sums[1].double().cpu(), want, atol=2e-3, rtol=2e-2)


@unittest.skipIf(DEV is None, "needs a GPU")
class DenseSoftmax(unittest.TestCase):
    """MiniMax-H3 as released: the same control on its full attention, DENSE_CHUNK query rows at a time."""

    setUp, tearDown = WindowSoftmax.setUp, WindowSoftmax.tearDown

    def run_softmax(self, *edits, records=()):
        attention.CONTROL.clear()
        attention.CONTROL.step, attention.CONTROL.layout = 1, LAYOUT
        attention.CONTROL.edits, attention.CONTROL.records = list(edits), list(records)
        with mock.patch.object(attention, "DENSE_CHUNK", 16):         # six chunks, the first across the text's end
            return attention.controlled_dense_softmax(self.q, self.k, self.v, 0, SCALE)

    def test_matches_float64(self):
        """At biases 0, +1.4, -4 and -30, with the phrase's attention recorded."""
        for value in (0.0, 1.4, -4.0, -30.0):
            with self.subTest(bias=value):
                record = attention.Record("phrase", PHRASE)
                out = self.run_softmax(attention.Bias(PHRASE, value), records=[record])
                want, read = dense_reference(self.q, self.k, self.v, torch.full((VIDEO,), value))
                self.assertEqual(out.dtype, self.q.dtype)
                torch.testing.assert_close(out.double().cpu(), want, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(record.sums[1].double().cpu(), read, atol=2e-3, rtol=2e-2)
                self.assertEqual(record.counts[1], 1)

    def test_the_processor_is_the_stock_one_around_the_softmax(self):
        """With nothing active the stock processor runs; with a zero bias the controlled path, its own projections,
        norms and rotary, gives the same output."""
        from diffusers.models.transformers.transformer_minimax_h3 import (MiniMaxH3Attention,
                                                                          MiniMaxH3RotaryPosEmbed)
        torch.manual_seed(0)
        attn = MiniMaxH3Attention(HEADS * DIM, HEADS, DIM).to(DEV, torch.bfloat16)
        hidden = torch.randn(1, LAYOUT.seq_len, HEADS * DIM, device=DEV, dtype=torch.bfloat16)
        rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=8).to(DEV)(torch.randint(0, 9, (LAYOUT.seq_len, 3), device=DEV))
        want = attn(hidden, rope)
        attention.install_dense(types.SimpleNamespace(transformer_blocks=[types.SimpleNamespace(attn=attn)]))
        attention.CONTROL.step, attention.CONTROL.layout = 1, LAYOUT
        self.assertTrue(torch.equal(attn(hidden, rope), want))
        attention.CONTROL.edits = [attention.Bias(PHRASE, 0.0)]
        torch.testing.assert_close(attn(hidden, rope).float(), want.float(), atol=2e-2, rtol=2e-2)


class WindowGroups(unittest.TestCase):
    def test_group_slices_follow_their_plan(self):
        """A plan's window groups are its own, also once an earlier plan is freed and a new plan can
        take its address (they were cached by id(plan) alone)."""
        def plan(cu_q, cu_k):
            return types.SimpleNamespace(cu_q=torch.tensor(cu_q), cu_k=torch.tensor(cu_k))

        old = plan([0, 2, 4], [0, 3, 6])
        attention._group_slices(old)
        del old
        new = [plan([0, 5], [0, 7]) for _ in range(100)]
        for p in new:
            self.assertEqual(attention._group_slices(p), [(0, 5, 0, 7)])


if __name__ == "__main__":
    unittest.main()
