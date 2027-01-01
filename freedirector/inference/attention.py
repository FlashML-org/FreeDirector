# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The hybrid model's window softmax with read and write access to video -> text attention.

HybridAttention's softmax branch is exact attention over a per-query key set: video queries
see the global rows (text, audio) plus the video frames of their chunk window; global
queries and the two anchor frames see everything. We compute it as VDN's decomposed plan
does (dense groups), with plain SDPA instead of FA4, so it runs on ROCm.

When an edit or a recording is active for the current (step, layer), a group's softmax is split
by its keys and merged back exactly by the two parts' log-sum-exps:

    o_m, lse_m   the flash kernel over the group's keys that are not text (video, audio)
    s_j + b_j    the text logits in fp32, an additive bias b on the video queries' rows
    lse_t, o_t   the text part's own softmax: logsumexp(s + b), softmax(s + b) @ v
    lse          = logaddexp(lse_m, lse_t)
    o            = exp(lse_m - lse) * o_m + exp(lse_t - lse) * o_t

which is the softmax over the same keys with the text logits shifted by b, no other key
touched, for a bias of any sign and size (nothing is divided by a sum that can round to 0).
The text part is small (the prompt's rows), so a steered step costs about what a recorded one
does. Its matmuls run in TF32: the bf16 inputs fit TF32 exactly, and the probabilities' 10-bit
rounding before the value matmul is below the bf16 output's.

Recordings accumulate the attention after the edits, exp(s_j + b_j - lse), summed over a set of
text rows and averaged over heads, per video query: the spatio-temporal attention map of a
phrase.

MiniMax-H3 as released (FREEDIRECTOR_MODEL=h3-base) has full attention instead: every query sees every
row. Its stock processor runs as it is; at the steps and layers the edits or recordings list, the
same group computation runs over all keys, DENSE_CHUNK query rows at a time.
"""
import contextlib
import types
from collections import defaultdict

import torch
import torch.nn.functional as F

from freedirector.runtime import paths  # noqa: F401  (first: it puts VDN-H3's src on sys.path)


class Record:
    """Attention mass of video queries on `rows` (prompt token indices), per step, summed
    over the selected layers and averaged over heads."""

    def __init__(self, name, rows, steps=None, layers=None):
        self.name, self.rows = name, list(rows)
        self.steps = None if steps is None else set(steps)
        self.layers = None if layers is None else set(layers)
        self.sums = {}
        self.counts = defaultdict(int)

    def applies(self, step, layer):
        return ((self.steps is None or step in self.steps)
                and (self.layers is None or layer in self.layers))

    def add(self, step, video_index, mass, num_video_rows):
        """Accumulated on the device the attention runs on (a copy to the CPU per call stalled every group)."""
        buf = self.sums.get(step)
        if buf is None:
            buf = self.sums[step] = torch.zeros(num_video_rows, dtype=torch.float32, device=mass.device)
        buf.index_add_(0, video_index.to(buf.device), mass.float().to(buf.device))

    def map(self, step=None):
        """[num_video_rows] mean map over layers, on the CPU; `step=None` averages the recorded steps."""
        steps = sorted(self.sums) if step is None else [step]
        total = sum(self.sums[s].cpu() / max(self.counts[s], 1) for s in steps)
        return total / len(steps)


class Bias:
    """Additive logit bias on text `rows` for video queries: `query_bias` [num_video_rows]
    (or a scalar) is added to every listed row's logit. log(w) reweights a phrase; a
    positive value inside a region and a negative one outside steers where it is read."""

    def __init__(self, rows, query_bias, steps=None, layers=None):
        self.rows = list(rows)
        self.query_bias = query_bias
        self.steps = None if steps is None else set(steps)
        self.layers = None if layers is None else set(layers)

    def applies(self, step, layer):
        return ((self.steps is None or step in self.steps)
                and (self.layers is None or layer in self.layers))


class Controller:
    def __init__(self):
        self.step = -1
        self.edits = []
        self.records = []
        self.layout = None        # the packed sequence's layout for the full-attention model (sampler.sample)

    def clear(self):
        self.step, self.edits, self.records = -1, [], []

    def active(self, layer):
        edits = [e for e in self.edits if e.applies(self.step, layer)]
        records = [r for r in self.records if r.applies(self.step, layer)]
        return edits, records


CONTROL = Controller()
_SLICES = {}


def _group_slices(plan):
    """The plan's window groups (q_lo, q_hi, k_lo, k_hi), by id(plan). VDN's plan cache evicts and a
    new plan can take a freed plan's id, so each entry holds its plan alive (the last 8 entries)."""
    key = id(plan)
    if key not in _SLICES:
        cu_q, cu_k = plan.cu_q.tolist(), plan.cu_k.tolist()
        _SLICES[key] = (plan, list(zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:])))
        while len(_SLICES) > 8:
            _SLICES.pop(next(iter(_SLICES)))
    return _SLICES[key][1]


def _flash_lse(q, k, v, scale):
    out = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False, scale=scale)
    return out[0], out[1]


@contextlib.contextmanager
def _tf32():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _text_bias(edits, video_index, num_text, device):
    """The logit bias the edits add on the text keys of video queries `video_index`: [Ls, Lt]."""
    bias = torch.zeros(len(video_index), num_text, device=device, dtype=torch.float32)
    for edit in edits:
        qb = edit.query_bias
        if isinstance(qb, torch.Tensor):
            qb = qb.to(device)[video_index][:, None]
        bias[:, edit.rows] += qb
    return bias


def _media(kv_rows, key, value, layout):
    """A group's keys and values without the text rows: [1, H, Lm, d] each."""
    text_start, text_end = layout.text_range
    rows = kv_rows[(kv_rows < text_start) | (kv_rows >= text_end)]
    return key[rows].transpose(0, 1).unsqueeze(0), value[rows].transpose(0, 1).unsqueeze(0)


def _merged(q, q_rows, media, key, value, layout, edits, records, scale):
    """The softmax of query rows `q_rows` (q [1, H, Lq, d]) over their group's keys, which are `media` (the
    group's keys and values that are not text, from _media) and every text row, with the edits' biases on the
    video queries' text logits and the records taken: [1, H, Lq, d] in fp32 (see the module's docstring).
    key, value: the whole sequence's [T, H, d]."""
    o_m, lse_m = _flash_lse(q, *media, scale)
    text_start, text_end = layout.text_range
    with _tf32():
        s = torch.matmul(q[0].float(), key[text_start:text_end].float().permute(1, 2, 0)).mul_(scale)  # [H, Lq, Lt]
    video_start = layout.video_start
    num_video = layout.num_frames * layout.tokens_per_frame
    sel = ((q_rows >= video_start) & (q_rows < video_start + num_video)).nonzero().squeeze(1)
    video_index = q_rows[sel] - video_start
    whole = len(sel) == len(q_rows)
    if edits and len(sel):
        bias = _text_bias(edits, video_index, text_end - text_start, s.device)
        if whole:
            s += bias
        else:
            s[:, sel] += bias
    lse_t = torch.logsumexp(s, -1)                                             # [H, Lq]
    p = s.sub_(lse_t[..., None]).exp_()                                        # the text part's own softmax
    with _tf32():
        o_t = torch.matmul(p, value[text_start:text_end].float().transpose(0, 1))
    lse = torch.logaddexp(lse_m[0], lse_t)
    share = torch.exp(lse_t - lse)                                             # the text rows' share of each query
    o = torch.exp(lse_m[0] - lse)[..., None] * o_m[0].float() + share[..., None] * o_t
    if len(sel):
        for record in records:
            mass = p[:, :, record.rows].sum(-1) * share
            record.add(CONTROL.step, video_index, (mass if whole else mass[:, sel]).mean(0), num_video)
    return o[None]


def controlled_window_softmax(self, query, key, value, layout, bounds, scale, inference):
    """Drop-in for HybridAttention._window_softmax. query/key/value: [T, H, d]."""
    from src.models.softmax_attention.decomposed import _plan
    plan = _plan(layout, bounds, self.anchor_frames, query.device)
    edits, records = CONTROL.active(self.layer_index)
    controlled = bool(edits or records)
    key = key.contiguous()
    value = value.contiguous()
    out = torch.empty_like(query)

    def attend(q_rows, kv_rows=None):
        """kv_rows None: every row (the dense group), read in place."""
        q = query[q_rows].transpose(0, 1).unsqueeze(0)
        if controlled:
            rows = torch.arange(key.shape[0], device=key.device) if kv_rows is None else kv_rows
            o = _merged(q, q_rows, _media(rows, key, value, layout), key, value, layout, edits, records, scale)
        elif kv_rows is None:
            o = F.scaled_dot_product_attention(q, key.transpose(0, 1).unsqueeze(0),
                                               value.transpose(0, 1).unsqueeze(0), scale=scale)
        else:
            o = F.scaled_dot_product_attention(q, key[kv_rows].transpose(0, 1).unsqueeze(0),
                                               value[kv_rows].transpose(0, 1).unsqueeze(0), scale=scale)
        return o[0].transpose(0, 1).to(query.dtype)

    if len(plan.dense_q):
        out[plan.dense_q] = attend(plan.dense_q)
    if plan.has_windows:
        for q_lo, q_hi, k_lo, k_hi in _group_slices(plan):
            out[plan.win_q[q_lo:q_hi]] = attend(plan.win_q[q_lo:q_hi], plan.kv_gather[k_lo:k_hi])
    if records:
        for record in records:
            record.counts[CONTROL.step] += 1
    return out


def install(transformer):
    from src.models.hybrid_transform import iter_hybrids
    for index, attn in enumerate(iter_hybrids(transformer)):
        attn.layer_index = index
        attn._window_softmax = types.MethodType(controlled_window_softmax, attn)


DENSE_CHUNK = 4096        # query rows per group of the controlled full attention (its fp32 text logits: [H, 4096, Lt])


def controlled_dense_softmax(query, key, value, layer, scale):
    """Full attention over the packed sequence with the current step's edits and records of `layer`, in groups
    of DENSE_CHUNK query rows over every key (exact: each query's softmax is its own). query/key/value: [T, H, d]."""
    edits, records = CONTROL.active(layer)
    key, value = key.contiguous(), value.contiguous()
    every_row = torch.arange(key.shape[0], device=key.device)
    media = _media(every_row, key, value, CONTROL.layout)
    out = torch.empty_like(query)
    for lo in range(0, query.shape[0], DENSE_CHUNK):
        rows = every_row[lo:lo + DENSE_CHUNK]
        q = query[rows].transpose(0, 1).unsqueeze(0)
        o = _merged(q, rows, media, key, value, CONTROL.layout, edits, records, scale)
        out[rows] = o[0].transpose(0, 1).to(query.dtype)
    for record in records:
        record.counts[CONTROL.step] += 1
    return out


class DenseProcessor:
    """MiniMax-H3's own attention processor (diffusers' MiniMaxH3AttnProcessor) with the controlled softmax at
    the steps and layers an edit or a recording lists; every other call is the stock processor's. Around the
    softmax it mirrors the stock processor (projections, per-head norms, rotary), as VDN's FlexFA4Processor does."""

    def __init__(self, stock, layer_index):
        self.stock, self.layer_index = stock, layer_index

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        edits, records = CONTROL.active(self.layer_index)
        if attention_mask is not None or not (edits or records):
            return self.stock(attn, hidden_states, rotary_emb, attention_mask)
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
        query = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1)))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        if rotary_emb is not None:
            query, key = _apply_rotary_emb(query, *rotary_emb), _apply_rotary_emb(key, *rotary_emb)
        out = controlled_dense_softmax(query[0], key[0], value[0], self.layer_index, attn.head_dim ** -0.5)
        out = attn.to_out[0](out[None].flatten(2, 3).type_as(query))
        return attn.to_out[1](out)


def install_dense(transformer):
    """The controllable softmax on the released H3's full attention (freedirector.inference.model with FREEDIRECTOR_MODEL=h3-base)."""
    for index, block in enumerate(transformer.transformer_blocks):
        block.attn.set_processor(DenseProcessor(block.attn.processor, index))
