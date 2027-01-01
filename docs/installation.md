# Installation and Model Setup

FreeDirector targets **Linux (x86-64)** and **Python 3.12** (`>=3.12,<3.13`)
with CUDA 13.0 (NVIDIA driver ≥ 580) or AMD ROCm 7.2.

## Requirements

| Configuration | Hardware | Notes |
| --- | --- | --- |
| **Multi-GPU / high-VRAM (`freedirector up`)** | 3+ × 80 GiB H100, 4 × 64 GiB MI210, or 1 × 192 GiB MI300X | Fully resident BF16 weights with zero host offloading (`2 × 80 GiB H100` works with `--encoder-gpus 0` for cached prompts) |
| **Single 96 GiB-class CUDA GPU (`freedirector up`)** | 1 × 96 GiB-class GPU (94 to < 97 GiB reported, ≥ 92 GiB free VRAM) + > 156 GiB available host RAM | Automatic single-device streaming for worker A and encoder E while reserving 8 GiB VRAM for detector/segmenter calls; see [Single-device placement](#single-device-placement) |
| **Single 80 GiB CUDA GPU (manual host streaming)** | 1 × 80 GiB H100 + ~160+ GiB host RAM | Foreground encoder (`--max-memory-gib 16`) + streamed worker (`--stream`, `FREEDIRECTOR_STREAM_RESIDENT_MIB=4096`); see [Single-device placement](#single-device-placement) |
| **Storage** | ~150 GB free across `$FREEDIRECTOR_HOME` (default `~/freedirector`) and `$HF_HOME` (default `~/.cache/huggingface`) | ~140 GB for H3 base, VDN adapters, text encoder, preview decoder, Grounding DINO, and segmenter + room for outputs |

---

## 1. Install FreeDirector

### Option A: `uv` (Recommended, Linux + CUDA 13.0)

`pyproject.toml` configures the PyTorch CUDA 13.0 index via `[tool.uv.sources]`,
so one command creates a Python 3.12 environment and installs FreeDirector with
CUDA kernels (`flashlib==0.4.0`):

```bash
git clone https://github.com/FlashML-org/FreeDirector.git
cd FreeDirector
uv sync --python 3.12 --extra cuda
source .venv/bin/activate
```

> **Note:** If you run `uv sync` again after `freedirector setup`, `uv` may
> replace the editable patched `diffusers` install from VDN-H3 with the PyPI
> wheel. Re-run `freedirector setup --skip-weights` (or `uv pip install -e "${FREEDIRECTOR_HOME:-$HOME/freedirector}/models/vdn-minimax-h3/diffusers"`) to restore it.

### Option B: `pip` (CUDA 13.0)

Install the matching [PyTorch build](https://pytorch.org/get-started/previous-versions/)
for your CUDA driver first, then install FreeDirector using the verified
constraints file (`constraints/cu130.txt`):

```bash
git clone https://github.com/FlashML-org/FreeDirector.git
cd FreeDirector
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.13.0 torchvision==0.28.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[cuda]" -c constraints/cu130.txt
```

### Option C: AMD ROCm

Install your matching ROCm PyTorch / Torchvision wheels first, then install
FreeDirector **without** the `cuda` extra and install `flashlib` with `--no-deps`
so PyPI's NVIDIA `triton` wheel does not overwrite `triton-rocm`:

```bash
git clone https://github.com/FlashML-org/FreeDirector.git
cd FreeDirector
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.13.0 torchvision==0.28.0 \
  --index-url https://download.pytorch.org/whl/rocm7.2
python -m pip install -e .
python -m pip install --no-deps flashlib==0.4.0
```

### Verify codecs

Ensure your PyAV build includes H.264 and AAC encoders:

```bash
python -c 'import av; print(av.Codec("libx264", "w"), av.Codec("aac", "w"))'
```

---

## 2. Download Models & Runtime Dependencies

### Automatic setup (Recommended)

`freedirector setup` installs VDN-H3, builds and installs its patched Diffusers
fork, verifies FlashLib (`--no-deps`), downloads the weights and FreeVideo
preview decoder (SHA-256 verified), sets up the segmenter, and runs
`freedirector doctor` in a fresh Python process. It is idempotent and skips any
component already in place.

```bash
# Optionally choose a custom data/model home (default: ~/freedirector)
export FREEDIRECTOR_HOME="$HOME/freedirector"

# Preview all steps and target paths without changing anything
freedirector setup --dry-run

# Run setup with SAM 3.1 (default; requires `hf auth login` and access to facebook/sam3.1)
freedirector setup

# Or run setup with SAM 2.1 (fully open weights, no gated Hugging Face access required)
freedirector setup --segmenter sam2.1
export FREEDIRECTOR_SEGMENTER=sam2.1
```

Useful flags:
- `--pose` — also downloads the optional RTMW-x CPU pose model (`end2end.onnx`) during full setup.
- `--pose-only` — downloads **only** the optional RTMW-x CPU pose model (`end2end.onnx`) without modifying packages or other weights.
- `--skip-weights` — skips downloading weights; clones/patches model code and installs Python packages only (useful when weights are mounted elsewhere; skips automatic `doctor` verification).
- `--skip-packages` — skips `pip`/`uv` package installs (`flashlib`, patched `diffusers`, `sam3-site`); still clones/verifies model code and downloads weights (skips automatic `doctor` verification).
- `--no-verify` — skips running `freedirector doctor` after a full setup.
- `--dry-run --json` — prints the planned steps as machine-readable JSON.

### Manual setup

If you prefer to provision each component individually, set `FREEDIRECTOR_HOME`
first (default `~/freedirector`). If you created the environment with `uv`, you
can substitute `uv pip` for `python -m pip` in the commands below:

```bash
export FREEDIRECTOR_HOME="${FREEDIRECTOR_HOME:-$HOME/freedirector}"
M="$FREEDIRECTOR_HOME/models"
mkdir -p "$M"
```

#### VDN-H3, patched Diffusers, and weights

VDN-H3 provides the 8-step video generator and applies patches on top of
upstream `huggingface/diffusers` via its `scripts/setup_diffusers.sh` script:

```bash
export FREEDIRECTOR_VDN="$M/vdn-minimax-h3"
git clone https://github.com/OpenVDN/vdn-minimax-h3.git "$FREEDIRECTOR_VDN"
git -C "$FREEDIRECTOR_VDN" checkout --detach 30b6b38

# Build and install the patched Diffusers checkout (use PIP="uv pip" with uv)
(cd "$FREEDIRECTOR_VDN" && \
  GIT_COMMITTER_NAME=FreeDirector GIT_COMMITTER_EMAIL=setup@freedirector.local \
  PIP="python -m pip" bash scripts/setup_diffusers.sh "$FREEDIRECTOR_VDN/diffusers")

# Safe on both CUDA and ROCm
python -m pip install --no-deps flashlib==0.4.0

# Download VDN-H3 checkpoints and MiniMax-H3 text encoder (~140 GB total)
hf download OpenVDN/vdn-minimax-h3 --local-dir "$FREEDIRECTOR_VDN/ckpts" \
  --include 'h3-base/*' --include 'stage-dmd-step-250/*' \
  --include modular_model_index.json --include LICENSE
hf download MiniMaxAI/MiniMax-H3 --local-dir "$M/MiniMax-H3" \
  --include 'processor/*' --include 'text_encoder/*' --include 'tokenizer/*' --include LICENSE
```

#### FreeVideo preview decoder & Grounding DINO

Download the two preview decoder files (~4 MB) directly from
[FreeVideo](https://github.com/FlashML-org/FreeVideo) (`freedirector setup`
verifies their pinned SHA-256 digests automatically) and cache Grounding DINO
in `$HF_HOME`:

```bash
mkdir -p "$M/preview-decoder"
curl -fL "https://raw.githubusercontent.com/FlashML-org/FreeVideo/v0.8.2/freevideo_engine/frame_preview_decoder.py" \
  -o "$M/preview-decoder/frame_preview_decoder.py"
curl -fL "https://raw.githubusercontent.com/FlashML-org/FreeVideo/v0.8.2/freevideo_engine/frame_preview_decoder.safetensors" \
  -o "$M/preview-decoder/frame_preview_decoder.safetensors"

# Optional: verify pinned SHA-256 digests for manual downloads
(cd "$M/preview-decoder" && sha256sum -c <<'EOF'
5763416011b2c68818767f7abbf513e0e0c9a5ea7ce930bc80d5531024832c6e  frame_preview_decoder.py
bb02c288d6a41c4f951cab17c99b7a8771c29eb149ef473e94ddb85758d9be74  frame_preview_decoder.safetensors
EOF
)

hf download IDEA-Research/grounding-dino-base
```

#### Choose a segmenter

**SAM 3.1 (default):** Request access at
[huggingface.co/facebook/sam3.1](https://huggingface.co/facebook/sam3.1) and
sign in with `hf auth login`. Run the patch helper from the FreeDirector
repository root:

```bash
git clone https://github.com/facebookresearch/sam3.git "$M/sam3-code"
git -C "$M/sam3-code" checkout --detach 31cb7e6
python scripts/configure_sam3.py "$M/sam3-code" --apply
python -m pip install --no-deps --target "$M/sam3-site" \
  setuptools==78.1.0 timm==1.0.31 iopath==0.1.10 ftfy==6.1.1 \
  wcwidth==0.9.6 portalocker==4.4.2 pycocotools==2.0.11
hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir "$M/sam3"
```

FreeDirector automatically adds `$FREEDIRECTOR_HOME/models/sam3-code` (ahead of
site-packages) and `$FREEDIRECTOR_HOME/models/sam3-site` (appended after
site-packages) to `sys.path` at runtime — no manual `PYTHONPATH` export is
required. The isolated `sam3-site` directory keeps SAM's support dependencies
separate from NumPy 2.

**SAM 2.1 (open-weight alternative):** Skip the SAM 3.1 steps above and use
SAM 2.1 for box masks and video tracking (note: SAM 3.1 concept prompting
requires the default backend):

```bash
hf download facebook/sam2.1-hiera-large
export FREEDIRECTOR_SEGMENTER=sam2.1
```

---

## 3. Check and Start the Servers

Keep the same environment variables (`FREEDIRECTOR_HOME`, `FREEDIRECTOR_GPUS`,
`FREEDIRECTOR_SEGMENTER`, etc.) in every shell running the CLI, servers, or
agents. For offline Hugging Face operation once weights are cached, set
`export HF_HUB_OFFLINE=1`.

```bash
freedirector doctor
freedirector up --dry-run
```

If the proposed GPU layout fits your assigned devices, start the persistent
encoder and worker servers:

```bash
freedirector up
freedirector status
```

Optional end-to-end verification (requires running servers):

```bash
freedirector selftest
```

Stop the servers started by `freedirector up` when finished:

```bash
freedirector down
```

---

## Environment Variables & Model Layout

Set environment variables **before** importing `freedirector`. Defaults live
under `$FREEDIRECTOR_HOME` (`~/freedirector`) in `models/`, `logs/`, `run/`,
and `runs/`. Override any path individually to share read-only weights across
deployments:

| Variable | Default path (under `$FREEDIRECTOR_HOME/models` unless noted) | Expected contents |
| --- | --- | --- |
| `FREEDIRECTOR_HOME` | `~/freedirector` | Root directory for models, runs, queues, and logs |
| `FREEDIRECTOR_VDN` | `vdn-minimax-h3` | OpenVDN checkout (`src/` and `diffusers/`) |
| `FREEDIRECTOR_H3_BASE` | `$FREEDIRECTOR_VDN/ckpts/h3-base` | `transformer/`, `vae/`, `audio_vae/` shards |
| `FREEDIRECTOR_CKPT` | `$FREEDIRECTOR_VDN/ckpts/stage-dmd-step-250` | `model_spec.json`, `adapters/`, `linear_branch/` |
| `FREEDIRECTOR_TEXT_ENCODER` | `MiniMax-H3` | `processor/`, `text_encoder/`, `tokenizer/` |
| `FREEDIRECTOR_PREVIEW_DECODER` | `preview-decoder` | `frame_preview_decoder.py`, `frame_preview_decoder.safetensors` |
| `FREEDIRECTOR_SEGMENTER` | `sam3` | `sam3` (SAM 3.1) or `sam2.1` (SAM 2.1 Hiera Large) |
| `FREEDIRECTOR_MODEL` | `vdn` | `vdn` (8-step VDN-H3) or `h3-base` (base MiniMax-H3) |
| `FREEDIRECTOR_GPUS` | all visible GPUs | Comma-separated logical GPU indices or IDs |

Run `freedirector doctor` at any time to print every registered runtime
`FREEDIRECTOR_*` setting and its source (chat provider variables
`FREEDIRECTOR_CHAT_*` are read directly by `freedirector agent`, `freedirector
edit --instruction`, and `fd.Editor`).

---

## Single-Device Placement

### Automatic single-GPU `freedirector up` (96 GiB class)

With **one selected 96 GiB-class CUDA GPU** (94 to under 97 GiB reported),
`freedirector up` automatically streams VDN-H3 transformer blocks for short
shots (such as 56 frames at 768×448). If multiple GPUs are visible, select one
explicitly with `--gpu` or `FREEDIRECTOR_GPUS` (for example,
`FREEDIRECTOR_GPUS=0 freedirector up --dry-run`) and leave
`FREEDIRECTOR_HARNESS_GPU`, `FREEDIRECTOR_STAGE`, `FREEDIRECTOR_STREAM`, and
`FREEDIRECTOR_STREAM_RESIDENT_MIB` unset for automatic placement.

The default single-device plan checks for at least **92 GiB free VRAM** and
**> 156 GiB available host RAM** before launch:
- **62 GiB** for worker A (including `40960 MiB` resident transformer blocks)
- **16 GiB** for encoder E weights + **6 GiB** workspace (`--encoder-gpus 0` omits E for cached prompts only)
- **8 GiB** reserved for on-demand detector and segmenter runs

Use one editing process at a time and keep review prefetch and CUDA camera
fitting off on a single GPU. For manual foreground placement on one GPU, run
each role in its own terminal:

```bash
python -m freedirector.prompts serve --name E --gpu 0 --max-memory-gib 16
python -m freedirector.worker A --gpu 0 --stream
```

Wait for both roles to appear ready in `freedirector status`. Stop foreground
processes with `Ctrl-C`. As an alternative to streaming, `--stage N` swaps the
last `N` transformer blocks with the decoders (requires the full transformer to
fit during denoising; choose either staging or streaming).

### Single 80 GiB GPU (manual host streaming)

On a single 80 GiB CUDA GPU (such as 1 × H100 with ~160+ GiB host RAM),
`freedirector up` does not auto-place both roles because its default auto-stream
plan expects ≥ 92 GiB free VRAM. Start the encoder and streamed worker in the
foreground with a smaller resident block budget:

```bash
# Terminal 1: VRAM-capped prompt encoder (remaining layers stay in host RAM)
python -m freedirector.prompts serve --name E --gpu 0 --max-memory-gib 16 --answer-cache-gib 0

# Terminal 2: host-streaming worker (4 GiB resident transformer blocks on GPU; use 0 to minimize VRAM further)
FREEDIRECTOR_STREAM=1 FREEDIRECTOR_STREAM_RESIDENT_MIB=4096 \
  python -m freedirector.worker A --gpu 0 --stream
```

Wait for both roles to report ready in `freedirector status`. Lowering
`FREEDIRECTOR_STREAM_RESIDENT_MIB` and `--max-memory-gib` reduces GPU VRAM by
keeping unquantized BF16 transformer blocks and Qwen3-VL encoder layers in host
RAM (not disk), so ample host memory (~160+ GiB) is still required.

### Experimental parallel worker

The [manual multi-GPU worker](single-request.md) can distribute native VAE
windows and feed-forward work for a single shot. These options are off by
default, require resident weights, and are not enabled by `freedirector up`.

---

## Optional Components

### Pose & optical flow

- **Pose (CPU):** Install `onnxruntime` and `rtmlib` without pulling a duplicate GUI OpenCV wheel beside `opencv-python-headless`:

  ```bash
  python -m pip install onnxruntime==1.32.0
  python -m pip install --no-deps rtmlib==0.0.16
  freedirector setup --pose-only
  ```

  (Alternatively, `pip install -e ".[pose]"` installs both packages directly, or extract `end2end.onnx` from the [OpenMMLab archive](https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip) to `$FREEDIRECTOR_HOME/models/rtmw-x-384/end2end.onnx`.) Motion checks fall back to outlines when pose weights are absent.

- **Optical flow:** DIS optical flow runs on CPU via OpenCV. Optional RAFT uses Torchvision's [RAFT Large weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html) and downloads them on first use. To pre-populate `TORCH_HOME` for offline runs:

  ```bash
  python -c 'from torchvision.models.optical_flow import Raft_Large_Weights as R; R.DEFAULT.get_state_dict(check_hash=True)'
  ```

### Optional CUDA camera fitting

For moving backgrounds, `layer_remove` with `camera="keys"` and `parts=true`
defaults to CPU. To batch large local fits on a dedicated CUDA device (at least
4 GiB free, not shared with an inference worker), narrow `CUDA_VISIBLE_DEVICES`
to that single device and set the following before starting the process that
runs the layer tools:

```bash
export CUDA_VISIBLE_DEVICES=0    # replace 0 with the dedicated GPU index
export FREEDIRECTOR_CAMERA_CUDA=1
```

Global paths, grid tracking, small jobs, and clips outside 32–160 frames remain
on CPU, and any device OOM or numerical failure automatically falls back to CPU.

### Linux thread stacks

On Linux x86-64, `ulimit -s unlimited` can cause glibc to allocate small (2 MiB)
stacks for worker threads, which can crash threaded OpenBLAS calls inside layer
operations. Before starting Python or servers, ensure a finite soft stack limit
of at least `8192` KiB:

```bash
stack_kib=$(ulimit -s)
if [ "$stack_kib" = unlimited ] || [ "$stack_kib" -lt 8192 ]; then
  ulimit -S -s 8192 || exit 1
fi
```

Embedded Python callers can also configure new thread stacks before spawning
thread pools:

```python
import threading

threading.stack_size(max(threading.stack_size(), 8 * 1024 * 1024))
```
