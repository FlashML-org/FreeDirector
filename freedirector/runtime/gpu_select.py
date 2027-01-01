# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Which GPUs a FreeDirector process uses, with explicit device selection: `--gpu` takes a
comma-separated list of indices or of IDs, as `freedirector doctor` lists them, and a server binds the devices it
is given when it starts; no process changes its own CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES. `freedirector up`
starts each server with only its own GPUs visible (child_env), as Slurm and torchrun do.

Indices are torch's device order in the calling process. On ROCm that is HIP's order, the one
HIP_VISIBLE_DEVICES uses; rocm-smi and amd-smi number the cards by PCI bus instead, which can give a different order. On CUDA it is CUDA's order (fastest first
unless CUDA_DEVICE_ORDER=PCI_BUS_ID, nvidia-smi's order). `freedirector doctor` prints each GPU's PCI address to
match the two. IDs name one GPU whatever the order: its UUID as nvidia-smi -L prints it (GPU-...) or, on
ROCm, its unique ID as rocm-smi --showuniqueid prints it (0x...); a unique prefix of at least 8
characters is enough. Parsing needs only the standard library; inventory() needs torch."""
import json
import os
import string
import sys


def parse_gpu_spec(value):
    """The entries of a --gpu value ("0,1", "GPU-...,GPU-..." or "0x...,0x..."), or None if empty."""
    if value is None or not str(value).strip():
        return None
    entries = [e.strip() for e in str(value).split(",")]
    if not all(entries):
        raise ValueError(f"--gpu {value!r}: an empty entry")
    digits = [e.isdigit() for e in entries]
    if any(digits) and not all(digits):
        raise ValueError(f"--gpu {value!r}: give all indices or all IDs, not both")
    if len({e.lower() for e in entries}) != len(entries):
        raise ValueError(f"--gpu {value!r}: a GPU is listed twice")
    return entries


def gpu_id(uuid, rocm):
    """A GPU's ID from torch's uuid: nvidia-smi's GPU-<uuid>; on ROCm torch's uuid spells rocm-smi's
    unique ID in ASCII hex ('33653764-...' is 0x3e7d...)."""
    uuid = str(uuid or "")
    if rocm:
        try:
            text = bytes.fromhex(uuid.replace("-", "")).decode("ascii")
        except (ValueError, UnicodeDecodeError):
            return uuid
        return "0x" + text.lower() if text and all(c in string.hexdigits for c in text) else uuid
    return uuid if not uuid or uuid.startswith("GPU-") else "GPU-" + uuid


def inventory():
    """The GPUs this process sees, [{index, name, memory_gib, id, pci}], and whether torch is ROCm's
    (this initialises the GPU runtime)."""
    import torch
    rocm = bool(torch.version.hip)
    gpus = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        pci = (f"{getattr(p, 'pci_domain_id', 0):04x}:{p.pci_bus_id:02x}:{getattr(p, 'pci_device_id', 0):02x}.0"
               if hasattr(p, "pci_bus_id") else None)
        gpus.append({"index": i, "name": p.name, "memory_gib": round(p.total_memory / 2 ** 30, 1),
                     "id": gpu_id(getattr(p, "uuid", ""), rocm), "pci": pci})
    return gpus, rocm


def resolve(entries, gpus):
    """The indices of `entries` (parse_gpu_spec) among `gpus` (inventory()); all of them if None."""
    if entries is None:
        return [g["index"] for g in gpus]
    if entries[0].isdigit():
        indices = [int(e) for e in entries]
        for i in indices:
            if i >= len(gpus):
                raise ValueError(f"GPU {i}: this process sees {len(gpus)} GPU(s) (freedirector doctor lists them)")
    else:
        indices = []
        for e in entries:
            key = e.lower()
            hits = [g["index"] for g in gpus
                    if g["id"].lower() == key or (len(key) >= 8 and g["id"].lower().startswith(key))]
            if len(hits) != 1:
                raise ValueError(f"GPU {e!r} matches {len(hits)} of this process's GPUs (freedirector doctor lists their IDs)")
            indices.append(hits[0])
    if len(set(indices)) != len(indices):
        raise ValueError(f"--gpu {','.join(entries)!r}: a GPU is listed twice")
    return indices


def bind(spec, count=None):
    """The torch devices of a --gpu value (None: the first `count` GPUs, or all), the first one made
    the current device."""
    import torch
    gpus, _ = inventory()
    if not gpus:
        raise RuntimeError("no GPU is visible to torch (torch.cuda.device_count() is 0)")
    entries = parse_gpu_spec(spec)
    indices = resolve(entries, gpus)
    if entries is None and count:
        if len(indices) < count:
            raise RuntimeError(f"needs {count} GPUs, this process sees {len(indices)}")
        indices = indices[:count]
    torch.cuda.set_device(indices[0])
    return [torch.device("cuda", i) for i in indices]


def child_env(indices, gpus, rocm, env=None):
    """The environment of a child process that sees only `indices` of this process's GPUs (and numbers
    them 0, 1, ... in that order)."""
    env = dict(os.environ if env is None else env)
    if rocm:
        mine = env.get("HIP_VISIBLE_DEVICES") or env.get("CUDA_VISIBLE_DEVICES")
        base = [s.strip() for s in mine.split(",")] if mine else None
        env["HIP_VISIBLE_DEVICES"] = ",".join(base[i] if base else str(i) for i in indices)
        env.pop("CUDA_VISIBLE_DEVICES", None)          # HIP reads it too; one setting only
    elif all(gpus[i]["id"].startswith("GPU-") for i in indices):
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus[i]["id"] for i in indices)
    else:
        mine = env.get("CUDA_VISIBLE_DEVICES")
        base = [s.strip() for s in mine.split(",")] if mine else None
        env["CUDA_VISIBLE_DEVICES"] = ",".join(base[i] if base else str(i) for i in indices)
    return env


def probe_free(gpus, rocm, spec):
    """Probe only the selected streaming candidate. Never open contexts on its neighbours."""
    chosen = resolve(parse_gpu_spec(spec), gpus)
    if not rocm and len(chosen) == 1 and 94 <= gpus[chosen[0]]["memory_gib"] < 97:
        import torch
        i = chosen[0]
        gpus[i]["free_gib"] = torch.cuda.mem_get_info(i)[0] // 2**30


if __name__ == "__main__":       # what `freedirector up` reads without initialising the GPU runtime itself
    gpus, rocm = inventory()
    try:
        probe_free(gpus, rocm, sys.argv[1] if len(sys.argv) > 1 else None)
    except (ValueError, RuntimeError) as e:
        raise SystemExit(str(e)) from None
    print(json.dumps({"rocm": rocm, "gpus": gpus}))
