"""Experimental single-request parallelism for a resident H3 worker. Disabled by default.

Keep attention, sampling, VAE padding, posterior sampling and cross-fades on
their original paths. Only independent FFN rows and native codec windows move.
"""
import copy

import torch


def helpers(spec, primary, inventory, *, stage=0, stream=False, parallel_ff=False):
    """Resolve additional cards once, before allocating any models."""
    from freedirector.runtime import gpu_select
    entries = gpu_select.parse_gpu_spec(spec)
    if not entries:
        if spec is not None or parallel_ff:
            raise ValueError("supply --parallel-gpus with at least two dedicated GPUs")
        return []
    indices = gpu_select.resolve(entries, inventory)
    if len(set(indices)) != len(indices) or len(indices) < 2:
        raise ValueError("parallel GPUs must be at least two distinct devices")
    if stage or stream:
        raise ValueError("parallel GPUs require resident weights (no stage or stream)")
    if set(indices).intersection(d.index for d in primary):
        raise ValueError("parallel GPUs must be separate from the transformer devices")
    return [torch.device("cuda", i) for i in indices]


def _rows(x, local, replicas):
    """Shard only the token axis. No reduction, no all-gather of attention keys."""
    if x.ndim < 2 or x.size(-2) < 1024 * (len(replicas) + 1):
        return local(x)
    pieces = x.chunk(len(replicas) + 1, dim=-2)
    # Issue the outward copies before waiting for any peer's output.
    peers = [(ff, part.to(device, non_blocking=True)) for part, (device, ff) in zip(pieces[:-1], replicas)]
    results = [ff(part) for ff, part in peers]
    tail = local(pieces[-1])
    return torch.cat([y.to(x.device, non_blocking=True) for y in results] + [tail], dim=-2)


class _RowParallel(torch.nn.Module):
    def __init__(self, local, devices):
        super().__init__()
        self.local = local
        self.copies = torch.nn.ModuleList(copy.deepcopy(local).to(d) for d in devices)
        self.devices = devices
        self.enabled = True

    def forward(self, x):
        if not self.enabled:
            return self.local(x)
        return _rows(x, self.local, list(zip(self.devices, self.copies)))


class _Windows:
    """One invocation of the stock H3 window loop, including any tail padding.

    The first slice sees the padded tensor ready on the caller's stream. Each
    peer gets its own copy stream on that device, so later windows don't have
    to wait for earlier results to be blended. The output is handed back to
    the caller's stream in original order. No global device barrier per clip.
    """
    def __init__(self, replicas, streams, method):
        self.replicas, self.streams, self.method = replicas, streams, method
        self.index = 0
        self.storage = None

    def __call__(self, window):
        current = torch.cuda.current_stream(window.device)
        if self.storage is None:
            self.storage = window.untyped_storage()
            self.ready = current.record_event()
        if window.untyped_storage().data_ptr() != self.storage.data_ptr():
            # A different codec implementation may prepare slices separately.
            self.ready = current.record_event()
        i = self.index % len(self.replicas)
        self.index += 1
        device, module = self.replicas[i]
        stream = self.streams[i]
        stream.wait_event(self.ready)
        window.record_stream(stream)
        with torch.cuda.stream(stream):
            part = window.to(device, non_blocking=True)
            with torch.cuda.device(device):
                result = getattr(module, self.method)(part)
            out = result.to(window.device, non_blocking=True)
        current.wait_stream(stream)
        out.record_stream(current)
        return out


def _codec(vae, devices):
    """Share the wrapper's eval weights with replica zero. The actual network
    windows are evaluated on separate devices. Do not reimplement the codec."""
    for name in ("_encode", "_decode", "_encode_clip", "_decode_clip"):
        if not callable(getattr(vae, name, None)):
            raise ValueError("parallel GPUs need an H3 VAE with native clip methods")
    replicas = [(devices[0], vae)] + [(d, copy.deepcopy(vae).to(d)) for d in devices[1:]]
    streams = [torch.cuda.Stream(device=devices[0]) for _ in devices]
    view = copy.copy(vae)

    def dispatch(method, x):
        if not view.parallel_enabled or x.size(2) == 1:
            return getattr(vae, method)(x)
        # A per-call view leaves the registered modules and other callers intact.
        call = copy.copy(vae)
        setattr(call, method + "_clip", _Windows(replicas, streams, method + "_clip"))
        return getattr(call, method)(x)

    view.parallel_enabled = True
    view._encode = lambda x: dispatch("_encode", x)
    view._decode = lambda z: dispatch("_decode", z)
    return view


def enable(gen, devices, *, parallel_ff=False):
    """Install once on an exclusively owned inference generator before use."""
    if gen.model != "vdn" or gen.staged or gen.transformer.training or gen.vae.training:
        raise ValueError("use a resident VDN-H3 generator in eval mode")
    for src in (*gen.devices, devices[0]):
        for dst in devices:
            if src != dst and not torch.cuda.can_device_access_peer(src, dst):
                raise ValueError(f"parallel GPUs need peer access between {src} and {dst}")
    gen.vae_device = devices[0]
    gen.vae = _codec(gen.vae.to(devices[0]), devices)
    gen.audio_vae.to(devices[0])
    if parallel_ff:
        for block in gen.transformer.transformer_blocks:
            block.ff = _RowParallel(block.ff, devices).eval()
    gen.devices = (*gen.devices, *devices)
    for d in devices:
        torch.cuda.synchronize(d)
