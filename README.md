<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/freedirector-logo-dark.svg">
    <img alt="FreeDirector" src="assets/freedirector-logo-light.svg" width="65%">
  </picture>

  <p>
    | <a href="https://freedirector-ai.github.io/"><b>Homepage</b></a>
    | <a href="https://freedirector-ai.github.io/essay.html"><b>Essay</b></a>
    | <a href="docs/installation.md"><b>Installation</b></a>
    | <a href="docs/AGENTS.md"><b>Agent Guide</b></a>
    | <a href="docs/README.md"><b>Docs</b></a>
    | <a href="#use-with-freevideo"><b>FreeVideo Engine</b></a> |
  </p>

  <p>
    <a href="https://jerryfeng2003.github.io/">Tianrui&nbsp;Feng</a><sup>1</sup>,
    <a href="https://andy-yang-1.github.io/">Shuo&nbsp;Yang</a><sup>2</sup>,
    <a href="https://haochengxi.github.io/">Haocheng&nbsp;Xi</a><sup>2</sup>,
    <a href="https://bowenxue.me/">Bowen&nbsp;Xue</a><sup>2</sup>,
    <a href="https://people.eecs.berkeley.edu/~istoica/">Ion&nbsp;Stoica</a><sup>2</sup>,
    <a href="https://www.cs.utexas.edu/~akella/">Aditya&nbsp;Akella</a><sup>1</sup>,
    <a href="https://www.chenfengx.com/">Chenfeng&nbsp;Xu</a><sup>1</sup><br>
    <sup>1</sup> UT Austin &nbsp;&middot;&nbsp; <sup>2</sup> UC Berkeley
  </p>
</div>

FreeDirector is an agentic video generation and editing system built on [FreeVideo](https://github.com/FlashML-org/FreeVideo) and latent trajectory control. An AI agent inspects frames, tracks subjects, edits only the target region, and verifies the result while keeping the rest of the shot and audio intact.

https://github.com/user-attachments/assets/921512f0-ff7c-4ee8-bc80-736dd35dc9d0

## About

- **Native FreeVideo plugin & engine** — Built on [FreeVideo](https://github.com/FlashML-org/FreeVideo). Install this repository directly as a FreeVideo plugin (v0.9.2+, Windows & Linux) to run FreeDirector's edits on consumer GPUs (as little as 8 GB VRAM / 16 GB RAM), or run the standalone engine on Linux with host-memory streaming and offloading.
- **Localized latent editing** — Remove, move, mirror, duplicate, replace, or restyle subjects on generated takes or local `.mp4` clips while holding untouched regions and camera motion steady.
- **Built-in inspection and verification** — Combines detection (Grounding DINO), segmentation and tracking (SAM 3.1 / SAM 2.1), frame sheets, and PSNR/seam checks so agents can verify and refine edits iteratively.
- **Flexible agent integration** — Connect Claude Code, Codex, or any MCP client to FreeDirector directly (`freedirector launch`) or via an Agent card on the FreeVideo canvas, or run any OpenAI-compatible vision model with `freedirector edit` / `freedirector agent`.

## News

- **2027-01-01** · **Initial open-source release of FreeDirector & FreeVideo plugin.** We released the full FreeDirector codebase ([Homepage](https://freedirector-ai.github.io/) · [Essay](https://freedirector-ai.github.io/essay.html)) along with a native [FreeVideo](https://github.com/FlashML-org/FreeVideo) plugin (`v0.9.2+`), enabling FreeDirector's video edits directly inside FreeVideo on Windows and Linux — with optional AI agent integration on the canvas.

## Getting Started

You can use FreeDirector in two ways: **inside FreeVideo** (the easiest path on Windows and Linux, running on consumer GPUs via FreeVideo's engine), or as the **standalone engine** on Linux for the full autonomous agentic pipeline (Grounding DINO, SAM 3.1 / SAM 2.1, generated-take state reuse, CLI, Python SDK, and MCP server).

### Use with FreeVideo

Runs FreeDirector's edit recipes directly inside [FreeVideo](https://github.com/FlashML-org/FreeVideo) (`v0.9.2+`) on **Windows or Linux** — no separate Python environment or extra model weights required:

1. Install FreeVideo (`>= 0.9.2`) for [Windows or Linux](https://github.com/FlashML-org/FreeVideo#getting-started).
2. Open **Plugins** in FreeVideo, press **Install** at the top right, paste `https://github.com/FlashML-org/FreeDirector`, and press **Install**.
3. Open **Canvas**. Under **Workflows** on the left, click **Edit video** below FreeDirector, put in your own video, mark what to change (or connect your own Agent card to locate the subject and review the result), and press **Generate**.

See [FreeDirector in FreeVideo](freevideo_plugin/README.md) ([中文](freevideo_plugin/README.zh.md)) for usage details and differences from the standalone engine, and [FreeVideo Plugins](https://github.com/FlashML-org/FreeVideo-plugins) for the FreeVideo plugin ecosystem and plugin guides.

### Standalone Engine (Linux, CLI & MCP)

Requires **Linux (x86-64)**, **Python 3.12**, **CUDA 13.0** (driver ≥ 580) or **AMD ROCm 7.2**, and ~150 GB free disk for model weights. Because FreeDirector builds on [FreeVideo](https://github.com/FlashML-org/FreeVideo) with host-memory streaming and offloading, it does not require large multi-GPU clusters or high-VRAM datacenter GPUs. See [Installation](docs/installation.md) for setup, streaming/offloading options, and `pip`/ROCm instructions.

#### Install & Setup

```bash
git clone https://github.com/FlashML-org/FreeDirector.git && cd FreeDirector
uv sync --python 3.12 --extra cuda
source .venv/bin/activate

# Install runtime dependencies and download model weights (uses SAM 3.1 by default)
freedirector setup
# or without gated facebook/sam3.1 access:
# freedirector setup --segmenter sam2.1 && export FREEDIRECTOR_SEGMENTER=sam2.1
freedirector doctor
```

Start the background encoder and worker servers:

```bash
freedirector up
freedirector status
```

#### Edit a Video

Configure an OpenAI-compatible vision model endpoint (or skip this section and use Claude Code / Codex over MCP below):

```bash
export FREEDIRECTOR_CHAT_BASE_URL="https://openrouter.ai/api/v1"
export FREEDIRECTOR_CHAT_MODEL="your-vision-model"
export FREEDIRECTOR_CHAT_API_KEY_ENV="OPENROUTER_API_KEY"  # env var holding your key
export OPENROUTER_API_KEY="your-api-key"

freedirector edit input.mp4 \
  --instruction "Turn the coat blue and keep the buttons silver." \
  --output edited.mp4
```

#### Claude Code / Codex (MCP)

```bash
freedirector launch claude   # or: freedirector launch codex
```

For more details:

- [FreeDirector in FreeVideo](freevideo_plugin/README.md) ([中文](freevideo_plugin/README.zh.md))
- [Installation and GPU placement](docs/installation.md)
- [Agent workflows](docs/AGENTS.md)
- [Edit operators](docs/operators.md) · [Relight a generated shot](docs/relight.md) · [Turn a subject](docs/repose.md)
- [Python SDK, HTTP server, and replay](docs/clients.md)
- [Architecture](docs/architecture.md)

## Citation

```bibtex
@misc{freedirector2027,
  title={FreeDirector: Precise and Efficient Video Editing with Latent Control Systems},
  author={Feng, Tianrui and Yang, Shuo and Xi, Haocheng and Xue, Bowen and Stoica, Ion and Akella, Aditya and Xu, Chenfeng},
  year={2027},
  url={https://freedirector-ai.github.io/}
}
```

## Acknowledgment

FreeDirector builds on [OpenVDN / VDN-H3](https://github.com/OpenVDN/vdn-minimax-h3), [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [FreeVideo](https://github.com/FlashML-org/FreeVideo), [FlashLib](https://pypi.org/project/flashlib/0.4.0/), [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base), and [SAM 3.1 / SAM 2.1](https://github.com/facebookresearch/sam3).

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party code and model weight licenses.
