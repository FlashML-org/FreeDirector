# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""`freedirector doctor`: what this machine has for FreeDirector and what is missing, each with its fix: Python and
the packages, torch and the GPUs, every model piece (the FREEDIRECTOR_* settings), the detector's models in
the Hugging Face cache, and the layout `freedirector up` would start. Read only: it starts no server and downloads
nothing. Exit status 0 when nothing required is missing."""
import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path
import zipfile

from freedirector import __version__
from freedirector.runtime import paths
from freedirector.runtime.env import ENV

DETECTOR, SAM21 = "IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-large"
HF_REQUIRED_FILES = {
    DETECTOR: (
        "config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
    ),
    SAM21: (
        "config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
    ),
}
SAM3_SUPPORT_MODULES = ("pkg_resources", "timm", "iopath", "ftfy", "wcwidth", "portalocker", "pycocotools")
SAM3_PATCH_MARKER = "FreeDirector compatibility for SAM 3.1"
SAM3_MIN_CKPT_BYTES = 100 * 1024 * 1024  # real sam3.1_multiplex.pt is >3 GiB


def sam3_package_ready(pkg_root: Path) -> bool:
    """Verify a `sam3` package root has its multiplex builder entry point and FreeDirector patches."""
    builder = pkg_root / "model_builder.py"
    if not builder.is_file():
        return False
    if "build_sam3_multiplex_video_predictor" not in builder.read_text(encoding="utf-8", errors="ignore"):
        return False
    for fname in ("sam3_base_predictor.py", "sam3_multiplex_tracking.py"):
        f = pkg_root / "model" / fname
        if not f.is_file() or SAM3_PATCH_MARKER not in f.read_text(encoding="utf-8", errors="ignore"):
            return False
    return True


def sam3_checkpoint_ready(ckpt: str | Path, *, min_bytes: int = SAM3_MIN_CKPT_BYTES) -> bool:
    """Verify `sam3.1_multiplex.pt` is a plausibly sized PyTorch zip archive with data.pkl + tensor data."""
    path = Path(ckpt)
    try:
        if not path.is_file() or path.stat().st_size < min_bytes:
            return False
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
    except (OSError, zipfile.BadZipFile):
        return False
    has_pkl = any(n == "data.pkl" or n.endswith("/data.pkl") for n in names)
    has_tensors = any(n.startswith("data/") or "/data/" in n for n in names)
    return has_pkl and has_tensors
PACKAGES = [  # (distribution, module, required)
    ("transformers", "transformers", True), ("accelerate", "accelerate", True), ("av", "av", True),
    ("numpy", "numpy", True), ("pillow", "PIL", True), ("opencv-python-headless", "cv2", True),
    ("safetensors", "safetensors", True), ("huggingface_hub", "huggingface_hub", True),
    ("einops", "einops", True), ("PyYAML", "yaml", True),
    ("torchvision", "torchvision", True), ("peft", "peft", True),
    ("omegaconf", "omegaconf", True), ("tqdm", "tqdm", True),
    ("fastapi", "fastapi", False), ("uvicorn", "uvicorn", False)]
MODEL_DOCS = "docs/installation.md"
UNSET = {"LOGS": paths.LOGS, "VDN": paths.VDN, "H3_BASE": paths.H3_BASE, "CKPT": paths.CKPT_8STEP,
         "TEXT_ENCODER": paths.TEXT_ENCODER_ROOT, "PREVIEW_DECODER": paths.PREVIEW_DECODER,
         "GPUS": "every visible GPU", "WORKERS": "as many as fit", "WORKER_GPUS": "chosen by freedirector up",
         "ENCODER_GPUS": "chosen by freedirector up", "HARNESS_GPU": "chosen by freedirector up", "API_KEY": "not set"}


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name, ok, detail, fix=None, required=True):
        self.checks.append({"check": name, "ok": bool(ok), "required": required, "detail": detail,
                            **({"fix": fix} if fix and not ok else {})})
        return ok

    @property
    def ok(self):
        return all(c["ok"] for c in self.checks if c["required"])


def _version(dist):
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _has(directory, *names):
    """The names missing from `directory` (a name ending in / is a subdirectory; files must be non-empty)."""
    return [
        n for n in names
        if not (os.path.isdir(os.path.join(directory, n)) if n.endswith("/") else _nonempty(Path(directory) / n))
    ]


def _size(directory):
    total = 0
    for root, _, files in os.walk(directory):
        total += sum(os.path.getsize(p) for p in (os.path.join(root, f) for f in files) if os.path.exists(p))
    return f"{total / 2 ** 30:.1f} GiB" if total >= 2 ** 30 else f"{total / 2 ** 20:.1f} MiB"


def _nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _missing_weights(directory, folders):
    """Check for non-empty safetensors payloads and complete indexed downloads without opening weights."""
    missing = []
    for folder in folders:
        component = Path(directory) / folder
        safetensors = list(component.rglob("*.safetensors"))
        if not any(_nonempty(f) for f in safetensors):
            missing.append(f"{folder} weights")
            continue
        indexed = set()
        bad_shards = False
        for index in sorted(component.rglob("*.safetensors.index.json")):
            try:
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                shard_paths = [index.parent / shard for shard in shards]
                indexed.update(os.path.normpath(p) for p in shard_paths)
                if not shard_paths or any(not _nonempty(p) for p in shard_paths):
                    bad_shards = True
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                missing.append(f"readable {index.name}")
        if bad_shards:
            missing.append(f"{folder} shards")
        if any(not _nonempty(f) for f in safetensors if os.path.normpath(f) not in indexed):
            missing.append(f"{folder} weights")
    return missing


def _piece(r, name, setting, directory, needed, what, weights=()):
    missing = _has(directory, *needed) if os.path.isdir(directory) else ["the directory"]
    if not missing:
        missing.extend(_missing_weights(directory, weights))
    fix = f"run `freedirector setup`, or put {what} at {directory}, or set {setting} ({MODEL_DOCS})"
    detail = f"{directory}" + (f" ({_size(directory)})" if not missing else f": missing {', '.join(missing)}")
    return r.add(name, not missing, detail, fix)


def check_python(r):
    ok = sys.version_info[:2] == (3, 12)
    r.add("python", ok, sys.version.split()[0], "use Python 3.12 (VDN-H3 supports 3.12 only)")


def _hidden():
    return any(os.environ.get(key) in ("", "-1") for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"))


def check_packages(r):
    for dist, module, required in PACKAGES:
        version = _version(dist)
        ok = version is not None and importlib.util.find_spec(module) is not None
        r.add(dist, ok, version or "not installed", "pip install -e . (in the FreeDirector checkout)" if required
              else "pip install fastapi uvicorn (needed by freedirector serve only)", required=required)
    version = _version("flashlib")
    r.add("flashlib", version == "0.4.0", version or "not installed",
          "pip install --no-deps flashlib==0.4.0 (without --no-deps its `triton` requirement replaces ROCm's)")
    check_triton(r)
    if _hidden():
        # Importing a GPU backend can initialize its runtime despite a CPU-only request.
        for package, feature, label in (
            ("diffusers", "modular_pipelines/minimax_h3/modular_pipeline.py", "diffusers"),
            ("src", "models/hybrid_transform.py", "VDN-H3 code"),
        ):
            spec = importlib.util.find_spec(package)
            roots = spec.submodule_search_locations if spec else ()
            found = next((str(path) for path in roots or () if (Path(path) / feature).is_file()), None)
            r.add(label, bool(found), f"{found} (files only)" if found else f"missing {feature}", MODEL_DOCS)
        return
    try:
        from diffusers import (AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio,  # noqa: F401
                               MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel)
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MINIMAX_H3_AUDIO_CHANNELS  # noqa: F401
        ok, detail = True, f"{_version('diffusers')} with the MiniMax H3 classes"
    except Exception as e:  # Lazy imports can also fail with a RuntimeError.
        ok, detail = False, f"{_version('diffusers') or 'not installed'}: {e}"
    r.add("diffusers", ok, detail,
          f"run `freedirector setup` (or build patched diffusers via {paths.VDN}/scripts/setup_diffusers.sh; {MODEL_DOCS})")
    try:
        importlib.import_module("src.models.hybrid_transform")
        ok, detail = True, os.path.dirname(list(importlib.import_module("src").__path__)[0])
    except Exception as e:  # noqa: BLE001  (any import failure of VDN-H3's code is the finding)
        ok, detail = False, f"{type(e).__name__}: {e}"
    r.add("VDN-H3 code", ok, detail,
          f"run `freedirector setup` or clone OpenVDN/vdn-minimax-h3 at {paths.VDN} (or set FREEDIRECTOR_VDN; {MODEL_DOCS})")


def check_triton(r):
    """PyPI's triton (NVIDIA) installed beside triton-rocm writes over the same files."""
    pypi, rocm = _version("triton"), _version("triton-rocm")
    if pypi and rocm:
        r.add("triton", False, f"triton {pypi} and triton-rocm {rocm} share the same module path",
              f"use a fresh environment with the matching ROCm build (triton-rocm=={rocm}). "
              f"Install FlashLib with --no-deps. See {MODEL_DOCS}")


def check_gpus(r):
    if _hidden():
        version = _version("torch")
        r.add("torch", bool(version), version or "not installed", MODEL_DOCS)
        r.add("GPUs", False, "GPU visibility disabled", "use a GPU allocation to check rendering readiness")
        return None
    try:
        import torch
        from freedirector.runtime import gpu_select
    except (ImportError, OSError, RuntimeError) as e:
        r.add("torch", False, str(e), MODEL_DOCS)
        return None
    backend = f"ROCm {torch.version.hip}" if torch.version.hip else (
        f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU")
    r.add("torch", True, f"{torch.__version__} ({backend})")
    if not torch.cuda.is_available():
        r.add("GPUs", False, "torch sees no GPU", "check the driver, and that HIP_VISIBLE_DEVICES or "
              "CUDA_VISIBLE_DEVICES does not hide every GPU")
        return None
    gpus, rocm = gpu_select.inventory()
    try:
        gpu_select.probe_free(gpus, rocm, ENV.GPUS.value)
    except (ValueError, RuntimeError) as e:
        r.add("GPU placement", False, str(e), "check FREEDIRECTOR_GPUS and device access", required=False)
    for g in gpus:
        r.add(f"GPU {g['index']}", True, f"{g['name']}, {g['memory_gib']} GiB, id {g['id']}, pci {g['pci']}")
    return gpus


def check_models(r):
    _piece(r, "H3 base weights", "FREEDIRECTOR_H3_BASE", paths.H3_BASE,
           ("transformer/config.json", "vae/config.json", "audio_vae/config.json"), "MiniMax H3's base weights",
           weights=("transformer", "vae", "audio_vae"))
    if ENV.MODEL.value == "vdn":                  # h3-base runs the base weights alone
        _piece(r, "8-step checkpoint", "FREEDIRECTOR_CKPT", paths.CKPT_8STEP,
               ("model_spec.json", "adapters/", "linear_branch/"), "VDN-H3's 8-step checkpoint",
               weights=("adapters", "linear_branch"))
    _piece(r, "text encoder", "FREEDIRECTOR_TEXT_ENCODER", paths.TEXT_ENCODER_ROOT,
           ("processor/", "text_encoder/config.json", "tokenizer/"), "MiniMax H3's text encoder",
           weights=("text_encoder",))
    _piece(r, "preview decoder", "FREEDIRECTOR_PREVIEW_DECODER", paths.PREVIEW_DECODER,
           ("frame_preview_decoder.py", "frame_preview_decoder.safetensors"), "the preview decoder")
    if ENV.SEGMENTER.value == "sam3":
        ckpt = os.path.join(paths.SAM3, "sam3.1_multiplex.pt")
        sam3_spec = importlib.util.find_spec("sam3")
        missing = []
        if sam3_spec is None:
            missing.append("the sam3 package")
        else:
            roots = sam3_spec.submodule_search_locations or ()
            if not any(sam3_package_ready(Path(p)) for p in roots):
                missing.append("patched sam3 package with model_builder.py (run `freedirector setup --segmenter sam3`)")
        if not sam3_checkpoint_ready(ckpt):
            missing.append(ckpt)
        for pkg in SAM3_SUPPORT_MODULES:
            pkg_spec = importlib.util.find_spec(pkg)
            if pkg_spec is None or pkg_spec.origin is None:
                missing.append(pkg)
        r.add("SAM 3.1", not missing, ckpt if not missing else f"missing {' and '.join(missing)}",
              'run `freedirector setup --segmenter sam3` (see docs/installation.md) or set FREEDIRECTOR_SEGMENTER=sam2.1')
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return
    for repo in (DETECTOR, SAM21) if ENV.SEGMENTER.value == "sam2.1" else (DETECTOR,):
        req = HF_REQUIRED_FILES[repo]
        found = [try_to_load_from_cache(repo, f) for f in req]
        ok = all(isinstance(f, str) and os.path.isfile(f) and os.path.getsize(f) > 0 for f in found)
        r.add(repo, ok, os.path.dirname(found[0]) if ok else "not in the Hugging Face cache "
              f"({os.environ.get('HF_HOME', '~/.cache/huggingface')})",
              f"hf download {repo} (on a machine with internet; set HF_HOME to share the cache)")


def check_home(r):
    home = paths.HOME
    # Check the nearest existing parent without creating a home or writing a test file.
    parent = Path(home)
    while not parent.exists() and parent.parent != parent:
        parent = parent.parent
    ok = parent.is_dir() and os.access(parent, os.W_OK | os.X_OK)
    r.add("FREEDIRECTOR_HOME", ok, home, "set FREEDIRECTOR_HOME to a writable directory (runs and logs go there)")
    font = os.path.join(paths.FONTS, "DejaVuSans.ttf")
    r.add("font", os.path.exists(font), font if os.path.exists(font) else "Pillow's own font (small labels)",
          f"copy DejaVuSans.ttf to {paths.FONTS}", required=False)


def layout(gpus):
    """What `freedirector up` would start on these GPUs with the current settings, or why it cannot."""
    from freedirector.runtime import gpu_select, up
    try:
        chosen = [gpus[i] for i in gpu_select.resolve(gpu_select.parse_gpu_spec(ENV.GPUS.value), gpus)]
        p = up.plan(chosen, ENV.WORKERS.value, ENV.WORKER_GPUS.value, ENV.ENCODER_GPUS.value)
    except (ValueError, up.UpError) as e:
        return {"error": str(e)}
    return {"servers": [f"{s['role']} {s['name']} on GPU {','.join(map(str, s['gpus']))}" for s in p["servers"]],
            "harness_gpu": p["harness"], "need_gib": p["need_gib"],
            **({"streaming": p["streaming"]} if "streaming" in p else {})}


def run():
    r = Report()
    check_python(r)
    check_home(r)
    gpus = check_gpus(r)
    check_packages(r)
    check_models(r)
    from freedirector.runtime import servers
    return {"freedirector": __version__, "ok": r.ok, "checks": r.checks,
            "settings": {f"FREEDIRECTOR_{k}": {"value": UNSET.get(k) if v.value is None else v.shown(), "from": v.source}
                         for k, v in ENV.items()},
            "up_would_start": layout(gpus) if gpus else None,
            "running": [f"{s['role']} {s['name']} ({s['state']}) on {s['host']}" for s in servers.servers() if s["alive"]]}


def _text(report):
    lines = [f"FreeDirector {report['freedirector']}: freedirector doctor", ""]
    for c in report["checks"]:
        mark = "ok  " if c["ok"] else ("FAIL" if c["required"] else "warn")
        lines.append(f"  {mark}  {c['check']}: {c['detail']}")
        if "fix" in c:
            lines.append(f"        fix: {c['fix']}")
    lines += ["", "Settings (FREEDIRECTOR_*; the ones not set show their defaults):"]
    for name, s in report["settings"].items():
        lines.append(f"  {name} = {s['value']}" + (f"   (from {s['from']})" if s["from"] != "default" else ""))
    up_plan = report["up_would_start"]
    if up_plan:
        lines += ["", "freedirector up would start:"] + ([f"  {up_plan['error']}"] if "error" in up_plan else
                                               [f"  {s}" for s in up_plan["servers"]]
                                               + [f"  the harness's models on GPU {up_plan['harness_gpu']}"])
        if "streaming" in up_plan:
            lines.append(f"  Streamed worker, {up_plan['streaming']['resident_mib']} MiB resident block budget. "
                         + up_plan["streaming"]["note"])
    lines += ["", "Running: " + (", ".join(report["running"]) or "nothing"), ""]
    if not report["ok"]:
        lines.append("Some required checks fail: see the fixes above.")
    elif up_plan and "error" in up_plan:
        lines.append("All required checks pass (automatic `freedirector up` cannot place servers on this GPU layout; see above).")
    else:
        lines.append("All required checks pass.")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="freedirector doctor", description=__doc__.split("\n\n")[0])
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    a = p.parse_args(argv)
    report = run()
    print(json.dumps(report, indent=1) if a.json else _text(report))
    return 0 if report["ok"] else 1
