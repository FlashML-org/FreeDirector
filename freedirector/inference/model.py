# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""VDN-H3 8-step generator (the model FreeVideo runs), assembled the way VDN's
build_inference_model does, in bf16, with the window softmax replaced by the controllable
one in freedirector.inference.attention. With FREEDIRECTOR_MODEL=h3-base, MiniMax-H3 as released instead: the same
transformer with its full attention (freedirector.inference.attention.install_dense) and no distillation, sampled
in its own 50 steps (FREEDIRECTOR_STEPS).

With two devices, split the transformer at a block boundary and move hidden states
between them. With one device, staging swaps a tail of transformer blocks with the
decoders for encoding and decoding. Denoising still needs the full transformer.

Streaming instead brings each block over from pinned host memory only for its
forward pass. FREEDIRECTOR_STREAM_RESIDENT_MIB keeps a prefix of whole blocks resident
within a weight budget. It does not cap memory for activations or decoders.
"""
import time

import torch

from freedirector.inference import attention
from freedirector.runtime.env import ENV
from freedirector.runtime.paths import CKPT_8STEP, H3_BASE

STEPS = {"vdn": 8, "h3-base": 50}     # the distillation's rungs; the model card's sampler


def _to(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, tuple):
        return tuple(_to(v, device) for v in value)
    if isinstance(value, list):
        return [_to(v, device) for v in value]
    return value


def place_blocks(transformer, devices, split):
    """Everything except transformer_blocks[split:] on devices[0]; those on devices[-1].
    Every block gets temb / adaln indices / rope from the transformer's loop, so each block
    on the second device moves its inputs; the copies are made once per forward."""
    first, last = devices[0], devices[-1]
    for name, child in transformer.named_children():
        if name != "transformer_blocks":
            child.to(first)
    blocks = transformer.transformer_blocks
    for index, block in enumerate(blocks):
        block.to(first if index < split else last)
    if first == last or split >= len(blocks):
        return
    moved = {}

    def to_last(value):
        if isinstance(value, torch.Tensor):
            if value.device == torch.device(last):
                return value
            if id(value) not in moved:
                moved[id(value)] = (value, value.to(last, non_blocking=True))
            return moved[id(value)][1]
        if isinstance(value, (tuple, list)):
            return type(value)(to_last(v) for v in value)
        return value

    def into_last(module, args, kwargs):
        if module is blocks[split]:
            moved.clear()
        return to_last(args), {k: to_last(v) for k, v in kwargs.items()}

    def back_to_first(module, args, output):
        moved.clear()
        return _to(output, first)

    for block in blocks[split:]:
        block.register_forward_pre_hook(into_last, with_kwargs=True)
    blocks[-1].register_forward_hook(back_to_first)


def stage_blocks(gen, transformer, n):
    """A one-GPU generator's last n blocks made to swap with its decoders: their weights copied once to pinned host
    memory, and every forward first brings them back (to_transformer). Returns the GiB pinned."""
    gen.staged = [(t, t.data.detach().cpu().pin_memory()) for block in transformer.transformer_blocks[-n:]
                  for t in list(block.parameters()) + list(block.buffers())]
    transformer.register_forward_pre_hook(lambda module, args: to_transformer(gen))
    return sum(p.numel() * p.element_size() for _, p in gen.staged) / 2 ** 30


def _resident_prefix(sizes, budget_bytes):
    """Count and payload bytes of the largest in-order prefix fitting `budget_bytes`."""
    if budget_bytes <= 0:
        return 0, 0
    count = used = 0
    for size in sizes:
        if used + size > budget_bytes:
            break
        used += size
        count += 1
    return count, used


def stream_blocks(transformer, device, resident_mib=0, log=None):
    """Every block's weights moved to pinned host memory, each block's brought to `device` just before its forward and
    given back after it, also when the forward raises. With `resident_mib` > 0, the largest fitting in-order prefix of
    whole blocks stays resident on `device` with no pinned duplicate or hooks. Returns the GiB pinned. A tensor two
    blocks share is refused before any block is moved: a streamed block's give-back would empty it under another."""
    if isinstance(resident_mib, bool) or not isinstance(resident_mib, int) or resident_mib < 0:
        raise ValueError(f"FREEDIRECTOR_STREAM_RESIDENT_MIB must be >= 0, got {resident_mib!r}")
    blocks = [list(block.parameters()) + list(block.buffers()) for block in transformer.transformer_blocks]
    ids = [id(t) for tensors in blocks for t in tensors]
    if len(ids) != len(set(ids)):                  # refused before any block is moved
        raise ValueError("stream_blocks: a block shares a weight with an earlier block")
    sizes = [sum(t.numel() * t.element_size() for t in tensors) for tensors in blocks]
    resident, resident_bytes = _resident_prefix(sizes, resident_mib << 20)
    tail = blocks[resident:]
    del blocks
    for block in transformer.transformer_blocks[:resident]:
        block.to(device)
    pinned = 0
    for block, tensors in zip(transformer.transformer_blocks[resident:], tail):
        held = [(t, t.data.detach().cpu().pin_memory()) for t in tensors]
        _release(held, device)
        block.register_forward_pre_hook(lambda module, args, held=held: _bring(held, device))
        block.register_forward_hook(lambda module, args, output, held=held: _release(held, device), always_call=True)
        pinned += sum(host.numel() * host.element_size() for _, host in held)
    if resident_mib and log is not None:
        log(f"stream residency: {resident}/{len(sizes)} blocks on {device} "
            f"({resident_bytes / 2 ** 20:.1f} MiB / {resident_mib} MiB budget, "
            f"{pinned / 2 ** 20:.1f} MiB / {pinned / 2 ** 30:.2f} GiB pinned)", flush=True)
    return pinned / 2 ** 30


def _bring(held, device):
    for tensor, host in held:
        tensor.data = host.to(device, non_blocking=True)


def _release(held, device):
    for tensor, _ in held:
        tensor.data = torch.empty(0, dtype=tensor.dtype, device=device)


def to_decoders(gen):
    """Before an encode or a decode on a staged generator: its last blocks leave the GPU and the decoders come in.
    Nothing happens on a generator that is not staged or whose decoders are there already."""
    if not getattr(gen, "staged", None) or gen.decoders_on_gpu:
        return
    for tensor, _ in gen.staged:
        tensor.data = torch.empty(0, dtype=tensor.dtype, device=gen.device)
    torch.cuda.empty_cache()
    gen.vae.to(gen.vae_device)
    gen.audio_vae.to(gen.vae_device)
    gen.decoders_on_gpu = True


def to_transformer(gen):
    """Before a forward on a staged generator: the decoders leave the GPU and its last blocks come back."""
    if not gen.staged or not gen.decoders_on_gpu:
        return
    gen.vae.to("cpu")
    gen.audio_vae.to("cpu")
    torch.cuda.empty_cache()
    for tensor, pinned in gen.staged:
        tensor.data = pinned.to(gen.device, non_blocking=True)
    gen.decoders_on_gpu = False


def distill(transformer):
    """VDN-H3's 8-step checkpoint on the base transformer: the hybrid attention with its linear branch, the
    LoRA adapters merged, and the controllable window softmax."""
    from src.checkpoints import load_checkpoint
    from src.inference.utils.lora import merge_lora_state
    from src.models.factory import load_model_weights
    from src.models.hybrid_transform import apply_hybrid_attention_transform, iter_hybrids

    artifact = load_checkpoint(CKPT_8STEP)
    apply_hybrid_attention_transform(transformer, artifact.model_spec["transforms"][0]["config"])
    branch = {k: v for k, v in artifact.weights.items() if "lora_" not in k}
    lora = {k: v for k, v in artifact.weights.items() if "lora_" in k}
    loaded = load_model_weights(transformer, branch)
    merged = merge_lora_state(transformer, lora)
    transformer.eval().requires_grad_(False)
    for attn in iter_hybrids(transformer):
        for p in attn.parameters():
            if p.dtype == torch.float32:
                p.data = p.data.to(torch.bfloat16)
    attention.install(transformer)
    return f"VDN-H3, {loaded} branch tensors, {merged} LoRA pairs"


class Generator:
    def __init__(self, devices=("cuda:0", "cuda:1"), split=25, vae_device=None, log=print, model=None, steps=None,
                 stage=0, stream=False):
        from diffusers import (AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio,
                               MiniMaxH3Transformer3DModel)

        started = time.time()
        self.model = model or ENV.MODEL.value
        self.steps = steps or (ENV.STEPS.value if self.model == "h3-base" else None) or STEPS[self.model]
        if self.model == "vdn" and self.steps != STEPS["vdn"]:
            raise ValueError(f"VDN-H3 is distilled for {STEPS['vdn']} steps, not {self.steps}")
        self.devices = tuple(devices)
        self.device = self.devices[0]
        if stream and (len(self.devices) > 1 or stage):
            raise ValueError("stream is for a worker on one GPU, in place of stage")
        resident_mib = ENV.STREAM_RESIDENT_MIB.value
        if isinstance(resident_mib, bool) or not isinstance(resident_mib, int) or resident_mib < 0:
            raise ValueError(f"FREEDIRECTOR_STREAM_RESIDENT_MIB must be >= 0, got {resident_mib!r}")
        if resident_mib and not stream:
            raise ValueError("FREEDIRECTOR_STREAM_RESIDENT_MIB requires single-device --stream mode")
        transformer = MiniMaxH3Transformer3DModel.from_pretrained(
            H3_BASE, subfolder="transformer", torch_dtype=torch.bfloat16)
        if self.model == "vdn":
            what = distill(transformer)
        else:
            transformer.eval().requires_grad_(False)
            attention.install_dense(transformer)
            what = "MiniMax-H3 as released (full attention)"
        if stream:
            for name, child in transformer.named_children():
                if name != "transformer_blocks":
                    child.to(self.device)
            pinned = (stream_blocks(transformer, self.device, resident_mib=resident_mib, log=log)
                      if resident_mib else stream_blocks(transformer, self.device))
            where = f"streamed from pinned host memory ({pinned:.1f} GiB) to {self.device}"
        else:
            place_blocks(transformer, self.devices,
                         split if len(self.devices) > 1 else len(transformer.transformer_blocks))
            where = f"on {self.devices} (split {split})"
        self.transformer = transformer
        log(f"transformer: {what}, {self.steps} steps, {where} in {time.time() - started:.0f}s", flush=True)

        self.vae_device = vae_device or self.devices[-1]
        staged = stage > 0 and len(self.devices) == 1
        home = "cpu" if staged else self.vae_device
        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(H3_BASE, subfolder="vae").to(home).eval()
        self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(H3_BASE, subfolder="audio_vae").to(home).eval()
        self.staged, self.decoders_on_gpu = [], False
        if staged:
            pinned = stage_blocks(self, transformer, stage)
            log(f"staged: the decoders wait on the CPU, the last {stage} blocks swap with them ({pinned:.1f} GiB "
                "pinned)", flush=True)
        log(f"decoders on {home}; ready in {time.time() - started:.0f}s", flush=True)
