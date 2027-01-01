# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""`freedirector setup`: idempotent one-command setup for VDN-H3, patched Diffusers, FlashLib,
model weights, the FreeVideo preview decoder, and the segmenter (SAM 3.1 or SAM 2.1).

Uses only the Python standard library (plus `huggingface_hub` when downloading weights) so it can
run and preview `--dry-run` plans before any heavy dependencies are installed."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

from freedirector.runtime import doctor, paths
from freedirector.runtime.env import ENV

VDN_REPO = "https://github.com/OpenVDN/vdn-minimax-h3.git"
VDN_COMMIT = "30b6b38"
VDN_HF_REPO = "OpenVDN/vdn-minimax-h3"
VDN_REQUIRED_FILES = (
    "src/models/hybrid_transform.py",
    "src/models/factory.py",
    "src/models/sequence_layout.py",
    "src/models/softmax_attention/decomposed.py",
    "src/checkpoints/__init__.py",
    "src/inference/utils/lora.py",
    "diffusers_patches/BASE.txt",
)

MINIMAX_HF_REPO = "MiniMaxAI/MiniMax-H3"
MINIMAX_HF_INCLUDES = ("processor/*", "text_encoder/*", "tokenizer/*", "LICENSE")

DIFFUSERS_REPO = "https://github.com/huggingface/diffusers.git"
DIFFUSERS_REQUIRED_SYMBOLS = (
    ("modular_pipelines/minimax_h3/modular_pipeline.py", "MINIMAX_H3_AUDIO_CHANNELS"),
    ("modular_pipelines/minimax_h3/before_denoise.py", "MiniMaxH3PrepareLayoutStep"),
    ("modular_pipelines/minimax_h3/encoders.py", "encode_vae_condition"),
    ("models/transformers/transformer_minimax_h3.py", "MiniMaxH3Transformer3DModel"),
)
FLASHLIB_VERSION = "0.4.0"

PREVIEW_TAG = "v0.8.2"
PREVIEW_BASE_URL = f"https://raw.githubusercontent.com/FlashML-org/FreeVideo/{PREVIEW_TAG}/freevideo_engine"
PREVIEW_FILES = {
    "frame_preview_decoder.py": "5763416011b2c68818767f7abbf513e0e0c9a5ea7ce930bc80d5531024832c6e",
    "frame_preview_decoder.safetensors": "bb02c288d6a41c4f951cab17c99b7a8771c29eb149ef473e94ddb85758d9be74",
}

DETECTOR_HF_REPO = doctor.DETECTOR
SAM21_HF_REPO = doctor.SAM21

SAM3_REPO = "https://github.com/facebookresearch/sam3.git"
SAM3_COMMIT = "31cb7e6"
SAM3_REQUIRED_FILES = (
    "sam3/model_builder.py",
    "sam3/model/sam3_base_predictor.py",
    "sam3/model/sam3_multiplex_tracking.py",
)
SAM3_HF_REPO = "facebook/sam3.1"
SAM3_WEIGHT = "sam3.1_multiplex.pt"
SAM3_SITE_SPECS = (
    ("setuptools", "78.1.0", "pkg_resources"),
    ("timm", "1.0.31", "timm"),
    ("iopath", "0.1.10", "iopath"),
    ("ftfy", "6.1.1", "ftfy"),
    ("wcwidth", "0.9.6", "wcwidth"),
    ("portalocker", "4.4.2", "portalocker"),
    ("pycocotools", "2.0.11", "pycocotools"),
)
SAM3_SITE_PACKAGES = tuple(f"{dist}=={ver}" for dist, ver, _ in SAM3_SITE_SPECS)
SAM3_SITE_MARKER = ".freedirector-sam3-site"

POSE_ARCHIVE_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
    "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
)


class SetupError(RuntimeError):
    """Raised when a setup step fails with an actionable message."""


def _run(cmd, *, cwd=None, env=None):
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env)
    if proc.returncode != 0:
        raise SetupError(f"Command failed (exit {proc.returncode}): {' '.join(str(c) for c in cmd)}")


def _git_output(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def _pip_install_cmd():
    """Return the package installer prefix for the active Python interpreter (pip or uv)."""
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install"]
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", sys.executable]
    raise SetupError("Neither pip nor uv is available for the active Python interpreter.")


def _installed_version(dist):
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_verified(url: str, dest: Path, expected_sha256: str | None = None):
    """Download `url` atomically to `dest`, optionally verifying its SHA-256 digest."""
    if dest.is_file() and expected_sha256 and _sha256_file(dest) == expected_sha256:
        print(f"  ok   {dest} (verified)", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  get  {url} -> {dest}", flush=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        tmp = Path(stage) / dest.name
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        if expected_sha256:
            actual = _sha256_file(tmp)
            if actual != expected_sha256:
                raise SetupError(
                    f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
                )
        os.replace(tmp, dest)


def _hf_cached(repo_id: str, required_files=None) -> bool:
    """Return True if all required files for `repo_id` are present and non-empty in the local HF cache."""
    files = required_files if required_files is not None else doctor.HF_REQUIRED_FILES.get(repo_id, ())
    if not files:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    for name in files:
        found = try_to_load_from_cache(repo_id, name)
        if not (isinstance(found, str) and os.path.isfile(found) and os.path.getsize(found) > 0):
            return False
    return True


def _is_hf_auth_error(exc: Exception) -> bool:
    """Return True when `exc` represents a gated/unauthorized Hugging Face response (401/403)."""
    cls_name = type(exc).__name__
    if cls_name in ("GatedRepoError", "RepositoryNotFoundError", "LocalTokenNotFoundError"):
        return True
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status in (401, 403):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("401", "403", "gated", "unauthorized", "access to model"))


def _preflight_sam3_access() -> bool:
    """Verify Hugging Face access to `facebook/sam3.1` before downloading ~140 GB of base weights.

    Returns True when access was verified, or False if `huggingface_hub` is not installed yet.
    """
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url
    except ImportError:
        return False
    try:
        get_hf_file_metadata(hf_hub_url(SAM3_HF_REPO, SAM3_WEIGHT))
    except Exception as exc:
        if _is_hf_auth_error(exc):
            raise SetupError(
                f"Cannot access gated repository {SAM3_HF_REPO} ({exc}).\n"
                f"Request access at https://huggingface.co/{SAM3_HF_REPO} and run `hf auth login`, "
                "or re-run with `freedirector setup --segmenter sam2.1` and `export FREEDIRECTOR_SEGMENTER=sam2.1`."
            ) from None
        raise SetupError(f"Could not reach Hugging Face for {SAM3_HF_REPO}/{SAM3_WEIGHT}: {exc}") from None
    return True


def _hf_snapshot(repo_id: str, *, local_dir: str | None = None, allow_patterns=None):
    """Download a Hugging Face repository via huggingface_hub or the `hf` CLI."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        hf = shutil.which("hf")
        if not hf:
            raise SetupError(
                "huggingface_hub is not installed. Install FreeDirector first "
                "(`uv sync --python 3.12 --extra cuda` or `pip install -e .`)."
            )
        cmd = [hf, "download", repo_id]
        if local_dir:
            cmd += ["--local-dir", str(local_dir)]
        for pat in allow_patterns or ():
            cmd += ["--include", pat]
        _run(cmd)
        return
    print(f"  hf   {repo_id}" + (f" -> {local_dir}" if local_dir else " (HF cache)"), flush=True)
    kwargs = {}
    if local_dir:
        kwargs["local_dir"] = str(local_dir)
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    try:
        snapshot_download(repo_id=repo_id, **kwargs)
    except Exception as exc:
        raise SetupError(f"Failed to download {repo_id}: {exc}") from None


def _hf_file(repo_id: str, filename: str, *, local_dir: str):
    """Download a single file from a Hugging Face repository."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        hf = shutil.which("hf")
        if not hf:
            raise SetupError("huggingface_hub is not installed.")
        _run([hf, "download", repo_id, filename, "--local-dir", str(local_dir)])
        return
    print(f"  hf   {repo_id}/{filename} -> {local_dir}", flush=True)
    hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir))


def _ensure_git_checkout(repo_url: str, dest: Path, commit: str, *, markers: tuple[str, ...]):
    """Atomically clone `repo_url` into `dest` at `commit`, or verify an existing checkout."""
    has_files = all((dest / m).is_file() for m in markers)
    if (dest / ".git").exists():
        head = _git_output(dest, "rev-parse", "HEAD").decode().strip()
        try:
            expected = _git_output(dest, "rev-parse", f"{commit}^{{commit}}").decode().strip()
        except subprocess.CalledProcessError:
            expected = None
        if head != expected or not has_files:
            raise SetupError(
                f"{dest} is at git commit {head[:12]} (expected {commit}) or missing required files. "
                f"Check out {commit} or remove {dest} and re-run `freedirector setup`."
            )
        print(f"  ok   {dest} ({commit})", flush=True)
        return
    if has_files:
        print(f"  ok   {dest}", flush=True)
        return
    if dest.exists() and any(dest.iterdir()):
        missing = [m for m in markers if not (dest / m).is_file()]
        raise SetupError(
            f"{dest} already exists but is missing required file(s): {', '.join(missing)}. "
            "Move or remove it, or point the corresponding FREEDIRECTOR_* setting at a clean path."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.rmdir()
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-setup.") as stage:
        staged = Path(stage) / dest.name
        _run(["git", "clone", repo_url, staged])
        _run(["git", "-C", staged, "checkout", "--detach", commit])
        missing = [m for m in markers if not (staged / m).is_file()]
        if missing:
            raise SetupError(f"Cloned {repo_url} at {commit}, but missing required file(s): {', '.join(missing)}")
        os.replace(staged, dest)


def _piece_complete(directory: str, needed, weights=()) -> bool:
    return (
        os.path.isdir(directory)
        and not doctor._has(directory, *needed)
        and not doctor._missing_weights(directory, weights)
    )


def _diffusers_root_patched(root: Path) -> bool:
    for rel, symbol in DIFFUSERS_REQUIRED_SYMBOLS:
        f = root / rel
        if not f.is_file():
            return False
        if symbol not in f.read_text(encoding="utf-8", errors="ignore"):
            return False
    return True


def _diffusers_ready() -> bool:
    spec = importlib.util.find_spec("diffusers")
    roots = spec.submodule_search_locations if spec else ()
    return any(_diffusers_root_patched(Path(p)) for p in roots or ())


def _parse_diffusers_base_commit(text: str) -> str:
    """Extract the pinned Diffusers commit SHA from VDN's diffusers_patches/BASE.txt."""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^(?:upstream\s+base\s*:\s*)?([0-9a-fA-F]{7,40})(?:\b|$)", line, re.IGNORECASE)
        if match:
            return match.group(1)
    raise SetupError(f"Could not parse Diffusers base commit SHA from BASE.txt: {text.strip()!r}")


def _install_vdn_diffusers(vdn_dir: Path):
    """Clone huggingface/diffusers at VDN's BASE commit, apply its patches, and install editable."""
    if _diffusers_ready():
        print("  ok   patched diffusers (MiniMax H3 modular pipeline already installed)", flush=True)
        return
    patches_dir = vdn_dir / "diffusers_patches"
    diffusers_dir = vdn_dir / "diffusers"
    if not _diffusers_root_patched(diffusers_dir / "src" / "diffusers"):
        if diffusers_dir.exists():
            raise SetupError(
                f"{diffusers_dir} exists but is missing the MiniMax H3 patches. "
                f"Remove {diffusers_dir} and re-run `freedirector setup`."
            )
        base_file = patches_dir / "BASE.txt"
        if not base_file.is_file():
            raise SetupError(f"Expected {base_file} inside VDN-H3 checkout at {vdn_dir}")
        base_commit = _parse_diffusers_base_commit(base_file.read_text(encoding="utf-8"))
        patches = sorted(patches_dir.glob("*.patch"))
        if not patches:
            raise SetupError(f"No patch files found in {patches_dir}")
        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": os.environ.get("GIT_AUTHOR_NAME", "FreeDirector"),
            "GIT_AUTHOR_EMAIL": os.environ.get("GIT_AUTHOR_EMAIL", "setup@freedirector.local"),
            "GIT_COMMITTER_NAME": os.environ.get("GIT_COMMITTER_NAME", "FreeDirector"),
            "GIT_COMMITTER_EMAIL": os.environ.get("GIT_COMMITTER_EMAIL", "setup@freedirector.local"),
        }
        with tempfile.TemporaryDirectory(dir=vdn_dir, prefix=".diffusers-setup.") as stage:
            staged = Path(stage) / "diffusers"
            _run(["git", "clone", "--filter=blob:none", DIFFUSERS_REPO, staged])
            _run(["git", "-C", staged, "checkout", "--detach", base_commit])
            _run(["git", "-C", staged, "am", "--quiet", *patches], env=git_env)
            os.replace(staged, diffusers_dir)
    _run([*_pip_install_cmd(), "-e", diffusers_dir])


# ---- SAM 3.1 compatibility patches (matches scripts/configure_sam3.py) --------------------------

def _sam3_filter_arguments(lines):
    # Some predictor flags are unavailable on the multiplex implementation.
    # See https://github.com/facebookresearch/sam3/pull/543
    if "self.model.init_state(**init_kwargs)" not in lines[156]:
        raise SetupError("Unexpected SAM 3 predictor call layout")
    lines[156:156] = [
        "        # FreeDirector compatibility for SAM 3.1\n",
        "        import inspect\n",
        "        supported = inspect.signature(self.model.init_state).parameters\n",
        "        init_kwargs = {k: init_kwargs[k] for k in supported if k in init_kwargs}\n",
    ]


def _sam3_keep_refinements(lines):
    # A tracked frame can have refined masks even when there is no cached output.
    if "def _build_sam2_output(" not in lines[1240] or "cached_outputs =" not in lines[1246]:
        raise SetupError("Unexpected SAM 3 tracking output layout")
    lines[1243:1247] = [
        "        # FreeDirector compatibility for SAM 3.1\n",
        '        cached_outputs = inference_state["cached_frame_outputs"].get(frame_idx, {})\n',
    ]


def patch_sam3_checkout(root: Path, *, apply: bool = True) -> list[tuple[Path, str]]:
    """Verify and patch a SAM 3 checkout at SAM3_COMMIT for SAM 3.1 multiplex tracking (idempotent).

    Validates all target files before writing any of them so a failed check never leaves a
    half-patched tree.
    """
    root = root.resolve(strict=True)
    if _git_output(root, "rev-parse", "HEAD") != _git_output(root, "rev-parse", f"{SAM3_COMMIT}^{{commit}}"):
        raise SetupError(f"Expected SAM 3 revision {SAM3_COMMIT} at {root}")
    specs = (
        ("sam3_base_predictor.py", "33ccf8c", _sam3_filter_arguments),
        ("sam3_multiplex_tracking.py", "1b6ce7d", _sam3_keep_refinements),
    )
    planned: list[tuple[Path, str, str | None]] = []
    for name, blob_prefix, transform in specs:
        relative = f"sam3/model/{name}"
        path = root / relative
        blob = _git_output(root, "rev-parse", f"{SAM3_COMMIT}:{relative}").decode().strip()
        if not blob.startswith(blob_prefix):
            raise SetupError(f"{relative} has an unexpected upstream revision")
        source = _git_output(root, "cat-file", "blob", blob)
        lines = source.decode("utf-8").splitlines(keepends=True)
        transform(lines)
        updated = "".join(lines)
        ast.parse(updated, filename=name)
        if path.resolve() != path:
            raise SetupError(f"Refusing to patch symlink at {path}")
        current = path.read_bytes()
        if current == updated.encode("utf-8"):
            planned.append((path, "already patched", None))
            continue
        if current != source:
            raise SetupError(f"Expected an unmodified or FreeDirector-patched file at {path}")
        planned.append((path, "patched" if apply else "checked", updated if apply else None))
    results: list[tuple[Path, str]] = []
    for path, status, content in planned:
        if content is not None:
            path.write_text(content, encoding="utf-8")
        results.append((path, status))
    return results


def _sam3_site_ready(sam3_site: Path) -> bool:
    """Verify every pinned SAM 3.1 support distribution and its importable module files exist."""
    if not sam3_site.is_dir():
        return False
    installed = {
        (dist.metadata["Name"] or "").lower().replace("_", "-"): dist.version
        for dist in importlib.metadata.distributions(path=[str(sam3_site)])
        if dist.metadata and dist.metadata["Name"]
    }
    for dist_name, expected_ver, mod_name in SAM3_SITE_SPECS:
        if installed.get(dist_name.lower()) != expected_ver:
            return False
        if not ((sam3_site / mod_name / "__init__.py").is_file() or (sam3_site / f"{mod_name}.py").is_file()):
            return False
    return True


def _sam3_site_managed(sam3_site: Path) -> bool:
    """Return True only if `sam3_site` is empty or explicitly marked as managed by FreeDirector."""
    if not sam3_site.is_dir():
        return False
    if (sam3_site / SAM3_SITE_MARKER).is_file():
        return True
    return not any(sam3_site.iterdir())


def _install_sam3_site(sam3_site: Path):
    """Install SAM 3.1 support wheels into a staged directory and swap with a recoverable backup."""
    if _sam3_site_ready(sam3_site):
        print(f"  ok   {sam3_site} (verified)", flush=True)
        return
    if sam3_site.exists() and not _sam3_site_managed(sam3_site):
        raise SetupError(
            f"{sam3_site} contains unrecognized files not managed by FreeDirector. "
            f"Move or remove {sam3_site} manually before re-running `freedirector setup`."
        )
    sam3_site.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sam3_site.parent, prefix=".sam3-site-setup.") as stage:
        staged = Path(stage) / "sam3-site"
        staged.mkdir()
        _run([*_pip_install_cmd(), "--no-deps", "--target", staged, *SAM3_SITE_PACKAGES])
        if not _sam3_site_ready(staged):
            raise SetupError(f"Installed SAM 3.1 support wheels into {staged}, but verification failed")
        (staged / SAM3_SITE_MARKER).write_text("managed by freedirector setup\n", encoding="utf-8")
        # Keep any backup outside TemporaryDirectory so an interruption never deletes it automatically.
        backup = sam3_site.parent / f".{sam3_site.name}.backup.{os.getpid()}"
        moved_old = False
        if sam3_site.exists():
            if backup.exists():
                raise SetupError(f"Previous backup directory exists at {backup}; inspect or remove it first.")
            os.replace(sam3_site, backup)
            moved_old = True
        try:
            os.replace(staged, sam3_site)
        except BaseException:
            if moved_old and backup.exists() and not sam3_site.exists():
                os.replace(backup, sam3_site)
            raise
        if moved_old and backup.exists():
            shutil.rmtree(backup)


def _sam3_checkpoint_ready(ckpt: Path) -> bool:
    return doctor.sam3_checkpoint_ready(ckpt)


def _install_pose_weights(pose_dir: Path):
    dest = pose_dir / "end2end.onnx"
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"  ok   {dest}", flush=True)
        return
    pose_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=pose_dir) as stage:
        archive = Path(stage) / "rtmw.zip"
        _download_verified(POSE_ARCHIVE_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            member = next((m for m in zf.namelist() if m.endswith("end2end.onnx")), None)
            if not member:
                raise SetupError(f"end2end.onnx not found in {POSE_ARCHIVE_URL}")
            extracted = Path(stage) / "end2end.onnx"
            with zf.open(member) as src, extracted.open("wb") as out:
                shutil.copyfileobj(src, out)
            os.replace(extracted, dest)
    print(f"  ok   {dest}", flush=True)


# ---- Plan & execution ---------------------------------------------------------------------------

def build_plan(*, segmenter: str, pose: bool = False, pose_only: bool = False,
               skip_packages: bool = False, skip_weights: bool = False) -> dict:
    """Build a structured, deterministic description of all steps `freedirector setup` will execute."""
    if segmenter not in ("sam3", "sam2.1"):
        raise ValueError("segmenter must be 'sam3' or 'sam2.1'")
    steps = []
    if pose_only:
        steps.append({
            "id": "pose",
            "title": "Download optional RTMW-x 384x288 ONNX pose model",
            "target": os.path.join(paths.POSE, "end2end.onnx"),
        })
        return {
            "home": paths.HOME,
            "models": paths.MODELS,
            "segmenter": segmenter,
            "pose": True,
            "pose_only": True,
            "skip_packages": True,
            "skip_weights": False,
            "steps": steps,
        }
    if not skip_packages:
        steps.append({
            "id": "flashlib",
            "title": f"Install FlashLib {FLASHLIB_VERSION} (--no-deps, CUDA & ROCm safe)",
            "target": f"flashlib=={FLASHLIB_VERSION}",
        })
    steps.append({
        "id": "vdn-code",
        "title": f"Clone OpenVDN/vdn-minimax-h3 at {VDN_COMMIT}",
        "target": paths.VDN,
    })
    if not skip_packages:
        steps.append({
            "id": "vdn-diffusers",
            "title": "Build and install VDN-H3 patched Diffusers",
            "target": paths.VDN_DIFFUSERS,
        })
    if not skip_weights:
        vdn_targets = paths.H3_BASE if ENV.MODEL.value != "vdn" else f"{paths.H3_BASE} & {paths.CKPT_8STEP}"
        steps.append({
            "id": "vdn-weights",
            "title": f"Download {VDN_HF_REPO} checkpoints (~70 GB)",
            "target": vdn_targets,
        })
        steps.append({
            "id": "text-encoder",
            "title": f"Download {MINIMAX_HF_REPO} text encoder (~70 GB)",
            "target": paths.TEXT_ENCODER_ROOT,
        })
        steps.append({
            "id": "preview-decoder",
            "title": f"Download FreeVideo {PREVIEW_TAG} preview decoder (~4 MB, SHA-256 verified)",
            "target": paths.PREVIEW_DECODER,
        })
        steps.append({
            "id": "detector",
            "title": f"Download {DETECTOR_HF_REPO} into Hugging Face cache",
            "target": os.environ.get("HF_HOME", "~/.cache/huggingface"),
        })
    if segmenter == "sam3":
        steps.append({
            "id": "sam3-code",
            "title": f"Clone and patch facebookresearch/sam3 at {SAM3_COMMIT}",
            "target": paths.SAM3_CODE,
        })
        if not skip_packages:
            steps.append({
                "id": "sam3-site",
                "title": "Install isolated SAM 3.1 support wheels",
                "target": paths.SAM3_SITE,
            })
        if not skip_weights:
            steps.append({
                "id": "sam3-weights",
                "title": f"Download {SAM3_HF_REPO} ({SAM3_WEIGHT}, requires Meta HF access)",
                "target": os.path.join(paths.SAM3, SAM3_WEIGHT),
            })
    elif not skip_weights:
        steps.append({
            "id": "sam21-weights",
            "title": f"Download {SAM21_HF_REPO} into Hugging Face cache (open weights)",
            "target": os.environ.get("HF_HOME", "~/.cache/huggingface"),
        })
    if pose and not skip_weights:
        steps.append({
            "id": "pose",
            "title": "Download optional RTMW-x 384x288 ONNX pose model",
            "target": os.path.join(paths.POSE, "end2end.onnx"),
        })
    return {
        "home": paths.HOME,
        "models": paths.MODELS,
        "segmenter": segmenter,
        "pose": pose,
        "pose_only": False,
        "skip_packages": skip_packages,
        "skip_weights": skip_weights,
        "steps": steps,
    }


def _format_plan(plan: dict) -> str:
    lines = [
        f"FreeDirector setup plan (FREEDIRECTOR_HOME = {plan['home']})",
        f"  Segmenter: {plan['segmenter']}   Models dir: {plan['models']}",
        "",
    ]
    for i, step in enumerate(plan["steps"], 1):
        lines.append(f"  {i}. {step['title']}")
        lines.append(f"     -> {step['target']}")
    if plan["segmenter"] == "sam3" and not plan["skip_weights"] and not plan.get("pose_only"):
        lines += [
            "",
            "Note: SAM 3.1 (facebook/sam3.1) requires Hugging Face login (`hf auth login`) and accepted",
            "model terms. Pass `--segmenter sam2.1` (and set FREEDIRECTOR_SEGMENTER=sam2.1) for open weights.",
        ]
    return "\n".join(lines)


def _validate_vdn_targets(*, h3_ok: bool, ckpt_ok: bool):
    """Refuse to download VDN checkpoints to the default directory if custom overrides point elsewhere."""
    default_h3 = os.path.abspath(os.path.join(paths.VDN, "ckpts", "h3-base"))
    default_ckpt = os.path.abspath(os.path.join(paths.VDN, "ckpts", "stage-dmd-step-250"))
    if not h3_ok and os.path.abspath(paths.H3_BASE) != default_h3:
        raise SetupError(
            f"FREEDIRECTOR_H3_BASE is set to a custom path ({paths.H3_BASE}) that is missing or incomplete. "
            f"Provision weights there or unset FREEDIRECTOR_H3_BASE to download to {default_h3}."
        )
    if not ckpt_ok and os.path.abspath(paths.CKPT_8STEP) != default_ckpt:
        raise SetupError(
            f"FREEDIRECTOR_CKPT is set to a custom path ({paths.CKPT_8STEP}) that is missing or incomplete. "
            f"Provision weights there or unset FREEDIRECTOR_CKPT to download to {default_ckpt}."
        )


def execute(plan: dict, *, verify: bool = True) -> int:
    """Execute a setup plan created by `build_plan`."""
    Path(plan["models"]).mkdir(parents=True, exist_ok=True)
    step_ids = {s["id"] for s in plan["steps"]}

    # Fail fast on gated SAM 3.1 authorization before downloading ~140 GB of base weights.
    if "sam3-weights" in step_ids:
        sam3_ckpt = Path(paths.SAM3) / SAM3_WEIGHT
        if not _sam3_checkpoint_ready(sam3_ckpt):
            print("\n[preflight] Checking Hugging Face access to facebook/sam3.1...", flush=True)
            if _preflight_sam3_access():
                print("  ok   facebook/sam3.1 accessible", flush=True)
            else:
                print("  skip preflight (huggingface_hub not installed; will verify during download)", flush=True)

    if "flashlib" in step_ids:
        print("\n[flashlib] Checking FlashLib...", flush=True)
        if _installed_version("flashlib") == FLASHLIB_VERSION:
            print(f"  ok   flashlib=={FLASHLIB_VERSION}", flush=True)
        else:
            _run([*_pip_install_cmd(), "--no-deps", f"flashlib=={FLASHLIB_VERSION}"])

    if "vdn-code" in step_ids:
        print("\n[vdn-code] Setting up OpenVDN/vdn-minimax-h3...", flush=True)
        _ensure_git_checkout(VDN_REPO, Path(paths.VDN), VDN_COMMIT, markers=VDN_REQUIRED_FILES)

    if "vdn-diffusers" in step_ids:
        print("\n[vdn-diffusers] Installing VDN-H3 patched Diffusers...", flush=True)
        _install_vdn_diffusers(Path(paths.VDN))

    if "vdn-weights" in step_ids:
        print("\n[vdn-weights] Downloading VDN-H3 checkpoints...", flush=True)
        h3_ok = _piece_complete(
            paths.H3_BASE,
            ("transformer/config.json", "vae/config.json", "audio_vae/config.json"),
            ("transformer", "vae", "audio_vae"),
        )
        ckpt_ok = ENV.MODEL.value != "vdn" or _piece_complete(
            paths.CKPT_8STEP,
            ("model_spec.json", "adapters/", "linear_branch/"),
            ("adapters", "linear_branch"),
        )
        if h3_ok and ckpt_ok:
            print(f"  ok   {paths.H3_BASE} & {paths.CKPT_8STEP}", flush=True)
        else:
            _validate_vdn_targets(h3_ok=h3_ok, ckpt_ok=ckpt_ok)
            includes = ["modular_model_index.json", "LICENSE"]
            if not h3_ok:
                includes.append("h3-base/*")
            if not ckpt_ok:
                includes.append("stage-dmd-step-250/*")
            _hf_snapshot(VDN_HF_REPO, local_dir=os.path.join(paths.VDN, "ckpts"), allow_patterns=includes)

    if "text-encoder" in step_ids:
        print("\n[text-encoder] Downloading MiniMax-H3 text encoder...", flush=True)
        if _piece_complete(
            paths.TEXT_ENCODER_ROOT,
            ("processor/", "text_encoder/config.json", "tokenizer/"),
            ("text_encoder",),
        ):
            print(f"  ok   {paths.TEXT_ENCODER_ROOT}", flush=True)
        else:
            _hf_snapshot(MINIMAX_HF_REPO, local_dir=paths.TEXT_ENCODER_ROOT, allow_patterns=MINIMAX_HF_INCLUDES)

    if "preview-decoder" in step_ids:
        print("\n[preview-decoder] Downloading FreeVideo preview decoder...", flush=True)
        preview_dir = Path(paths.PREVIEW_DECODER)
        for name, sha in PREVIEW_FILES.items():
            _download_verified(f"{PREVIEW_BASE_URL}/{name}", preview_dir / name, sha)

    if "detector" in step_ids:
        print("\n[detector] Downloading Grounding DINO Base...", flush=True)
        if _hf_cached(DETECTOR_HF_REPO):
            print(f"  ok   {DETECTOR_HF_REPO} (HF cache)", flush=True)
        else:
            _hf_snapshot(DETECTOR_HF_REPO)

    if "sam3-code" in step_ids:
        print("\n[sam3-code] Setting up SAM 3.1 code...", flush=True)
        sam3_code = Path(paths.SAM3_CODE)
        _ensure_git_checkout(SAM3_REPO, sam3_code, SAM3_COMMIT, markers=SAM3_REQUIRED_FILES)
        if (sam3_code / ".git").exists():
            for path, status in patch_sam3_checkout(sam3_code, apply=True):
                print(f"  {status:15s} {path}", flush=True)
            if not doctor.sam3_package_ready(sam3_code / "sam3"):
                raise SetupError(
                    f"{sam3_code} is missing required SAM 3.1 multiplex builder or FreeDirector patches."
                )
        else:
            if not doctor.sam3_package_ready(sam3_code / "sam3"):
                raise SetupError(
                    f"{sam3_code} is not a git checkout and is missing required SAM 3.1 builder or patches."
                )
            print(f"  already patched {sam3_code} (pre-populated)", flush=True)

    if "sam3-site" in step_ids:
        print("\n[sam3-site] Installing isolated SAM 3.1 support wheels...", flush=True)
        _install_sam3_site(Path(paths.SAM3_SITE))

    if "sam3-weights" in step_ids:
        print("\n[sam3-weights] Downloading SAM 3.1 checkpoint...", flush=True)
        sam3_ckpt = Path(paths.SAM3) / SAM3_WEIGHT
        if _sam3_checkpoint_ready(sam3_ckpt):
            print(f"  ok   {sam3_ckpt}", flush=True)
        else:
            Path(paths.SAM3).mkdir(parents=True, exist_ok=True)
            try:
                _hf_file(SAM3_HF_REPO, SAM3_WEIGHT, local_dir=paths.SAM3)
            except Exception as exc:
                if _is_hf_auth_error(exc):
                    raise SetupError(
                        f"Could not download {SAM3_HF_REPO}/{SAM3_WEIGHT}: {exc}\n"
                        f"Request access at https://huggingface.co/{SAM3_HF_REPO} and run `hf auth login`, "
                        "or re-run with `freedirector setup --segmenter sam2.1` and "
                        "`export FREEDIRECTOR_SEGMENTER=sam2.1`."
                    ) from None
                raise SetupError(f"Could not download {SAM3_HF_REPO}/{SAM3_WEIGHT}: {exc}") from None
            if not _sam3_checkpoint_ready(sam3_ckpt):
                raise SetupError(f"Downloaded {sam3_ckpt}, but the checkpoint appears incomplete or unreadable.")

    if "sam21-weights" in step_ids:
        print("\n[sam21-weights] Downloading SAM 2.1 Hiera Large...", flush=True)
        if _hf_cached(SAM21_HF_REPO):
            print(f"  ok   {SAM21_HF_REPO} (HF cache)", flush=True)
        else:
            _hf_snapshot(SAM21_HF_REPO)

    if "pose" in step_ids:
        print("\n[pose] Downloading RTMW-x ONNX pose model...", flush=True)
        _install_pose_weights(Path(paths.POSE))

    paths.register_sys_path()

    if not plan.get("pose_only") and plan["segmenter"] != ENV.SEGMENTER.value:
        print(
            f"\nNote: export FREEDIRECTOR_SEGMENTER={plan['segmenter']} in your shell "
            "before running `freedirector up` or `freedirector doctor`.",
            flush=True,
        )

    if verify:
        # Run doctor in a fresh interpreter so newly installed editable .pth files (e.g. patched diffusers)
        # are processed by site.py before checking imports.
        print("\n[verify] Running freedirector doctor...", flush=True)
        env = {
            **os.environ,
            "FREEDIRECTOR_HOME": plan["home"],
            "FREEDIRECTOR_SEGMENTER": plan["segmenter"],
        }
        proc = subprocess.run([sys.executable, "-m", "freedirector.cli", "doctor"], env=env)
        return proc.returncode
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="freedirector setup",
        description="Download and configure FreeDirector models, patched Diffusers, FlashLib, and segmenter.",
    )
    p.add_argument(
        "--segmenter",
        choices=("sam3", "sam2.1"),
        default=ENV.SEGMENTER.value,
        help="segmenter backend to install (default $FREEDIRECTOR_SEGMENTER, else sam3)",
    )
    p.add_argument("--pose", action="store_true", help="also download the optional RTMW-x CPU pose model")
    p.add_argument("--pose-only", action="store_true", help="download only the optional RTMW-x CPU pose model")
    p.add_argument("--skip-packages", action="store_true", help="skip pip/uv installs (flashlib, diffusers, sam3-site)")
    p.add_argument("--skip-weights", action="store_true", help="skip downloading Hugging Face and preview weights")
    p.add_argument("--no-verify", action="store_true", help="do not run `freedirector doctor` after setup")
    p.add_argument("--dry-run", action="store_true", help="print the setup plan without downloading or installing")
    p.add_argument("--json", action="store_true", help="with --dry-run, print the plan as JSON")
    a = p.parse_args(argv)

    if a.json and not a.dry_run:
        p.error("--json requires --dry-run")
    if a.pose_only and a.skip_weights:
        p.error("--pose-only cannot be combined with --skip-weights")

    plan = build_plan(
        segmenter=a.segmenter,
        pose=a.pose,
        pose_only=a.pose_only,
        skip_packages=a.skip_packages,
        skip_weights=a.skip_weights,
    )
    if a.dry_run:
        print(json.dumps(plan, indent=1) if a.json else _format_plan(plan))
        return 0
    partial = a.pose_only or a.skip_packages or a.skip_weights
    verify = not a.no_verify and not partial
    try:
        return execute(plan, verify=verify)
    except (SetupError, subprocess.SubprocessError, OSError, urllib.error.URLError, zipfile.BadZipFile) as exc:
        print(f"setup error: {exc}", file=sys.stderr)
        return 1
