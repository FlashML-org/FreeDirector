# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Read FREEDIRECTOR_* settings at import. Empty variables keep their defaults.
Paths are resolved in freedirector.runtime.paths and device placement in freedirector up.
Use freedirector doctor to see each setting and its source.
"""
from __future__ import annotations

import os
from functools import partial
from typing import Callable, Generic, TypeVar


ENV_PREFIX = "FREEDIRECTOR_"


def setting_name(suffix: str) -> str:
    """Return the canonical FREEDIRECTOR_* environment variable name."""
    return ENV_PREFIX + suffix


def setting(suffix: str) -> str | None:
    return os.getenv(setting_name(suffix))


def resolve_chat_config(*, model: str | None = None, base_url: str | None = None,
                        api_key_env: str | None = None, default_base_url: str = "") -> tuple[str, str, str | None]:
    """Resolve chat endpoint settings consistently across CLI and Python entry points.

    Inherits `FREEDIRECTOR_CHAT_API_KEY_ENV` only when the effective base URL matches
    `FREEDIRECTOR_CHAT_BASE_URL` (normalized), preventing credentials from being sent to
    an unrelated endpoint when `base_url` is overridden. Explicit empty strings for
    `api_key_env` disable key inheritance.
    """
    env_url = (setting("CHAT_BASE_URL") or "").strip()
    resolved_model = model if model is not None else (setting("CHAT_MODEL") or "")
    resolved_url = base_url if base_url is not None else (env_url or default_base_url)
    if api_key_env is not None:
        resolved_key_env = api_key_env
    else:
        same_target = bool(env_url) and resolved_url.strip().rstrip("/") == env_url.rstrip("/")
        resolved_key_env = (setting("CHAT_API_KEY_ENV") or None) if same_target else None
    return resolved_model, resolved_url, resolved_key_env


class BaseEnv:
    def _init(self, name: str) -> None:
        raise NotImplementedError


T = TypeVar("T")


class EnvVar(BaseEnv, Generic[T]):
    def __init__(self, default_value: T, fn: Callable[[str], T], doc: str = "",
                 secret: bool = False):
        self.value = default_value
        self.fn = fn
        self.doc = doc
        self.secret = secret
        self.name = ""
        self.source = "default"

    def _init(self, name: str) -> None:
        self.name = name
        value = os.getenv(name)
        if value:
            try:
                self.value = self.fn(value)
            except ValueError as e:
                raise ValueError(f"{name}={value!r}: {e}") from None
            self.source = name

    def shown(self):
        """The value as reports print it (a secret only as set or unset)."""
        if self.secret:
            return "(set)" if self.value else None
        return self.value

    def __bool__(self):
        return bool(self.value)

    def __str__(self):
        return str(self.value)


def _path(value: str) -> str:
    return os.path.abspath(os.path.expanduser(value))


def _segmenter(value: str) -> str:
    if value not in ("sam2.1", "sam3"):
        raise ValueError("sam2.1 or sam3")
    return value


def _model(value: str) -> str:
    if value not in ("vdn", "h3-base"):
        raise ValueError("vdn or h3-base")
    return value


def _nonneg_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise ValueError("must be >= 0")
    return n


EnvInt = partial(EnvVar[int], fn=int)
EnvStr = partial(EnvVar[str], fn=str)
EnvPath = partial(EnvVar[str], fn=_path)


class EnvClassSingleton:
    _instance: EnvClassSingleton | None = None

    # where runs, logs and (by default) the model pieces live
    HOME = EnvPath(_path("~/freedirector"), doc="runs/, logs/, run/ and, by default, models/")
    LOGS = EnvPath(None, doc="the workers' and the encoder's logs (default $FREEDIRECTOR_HOME/logs)")
    # the generator: VDN-H3, or MiniMax-H3 as released
    MODEL = EnvVar("vdn", fn=_model, doc="the generator: vdn (VDN-H3, the 8-step distillation) or h3-base (MiniMax-H3 "
                                         "as released: full attention, guidance-distilled, its 50-step sampler)")
    STEPS = EnvInt(None, doc="h3-base's denoising steps (default 50, the model card's); vdn runs its 8")
    # Model locations are documented in docs/installation.md.
    VDN = EnvPath(None, doc="VDN-H3's code, the repository with src/ (default $FREEDIRECTOR_HOME/models/vdn-minimax-h3)")
    H3_BASE = EnvPath(None, doc="the MiniMax H3 base weights: transformer/, vae/, audio_vae/ "
                                "(default $FREEDIRECTOR_VDN/ckpts/h3-base)")
    CKPT = EnvPath(None, doc="VDN-H3's 8-step checkpoint (default $FREEDIRECTOR_VDN/ckpts/stage-dmd-step-250)")
    TEXT_ENCODER = EnvPath(None, doc="MiniMax H3's Qwen3-VL text encoder: processor/, text_encoder/, tokenizer/ "
                                     "(default $FREEDIRECTOR_HOME/models/MiniMax-H3)")
    PREVIEW_DECODER = EnvPath(None, doc="FreeVideo's preview decoder: the directory with frame_preview_decoder.py "
                                        "and its .safetensors (default $FREEDIRECTOR_HOME/models/preview-decoder)")
    # the GPU layout of `freedirector up` (indices or IDs as `freedirector doctor` lists them)
    GPUS = EnvStr(None, doc="the GPUs freedirector up may use, comma-separated (default every visible GPU)")
    WORKERS = EnvInt(None, doc="workers freedirector up starts (default as many as the GPUs hold)")
    WORKER_GPUS = EnvInt(None, doc="GPUs per worker, 1 or 2 (default 1 if one GPU holds the generator, else 2)")
    SPLIT = EnvInt(25, doc="with two GPUs per worker, the transformer blocks (of 50) on the first")
    STAGE = EnvInt(0, doc="number of transformer blocks to swap with the decoders on one GPU (0 disables)")
    STREAM = EnvInt(0, doc="1 streams transformer weights from pinned host memory for each forward on one GPU")
    STREAM_RESIDENT_MIB = EnvVar(
        0, fn=_nonneg_int,
        doc="with single-device --stream, explicit extra weight payload budget in MiB for the largest in-order prefix "
            "of whole transformer blocks kept resident on the GPU (0 streams every block; not a total VRAM bound: "
            "leave headroom for decoders, activations, allocator and shared GPU use)")
    ENCODER_GPUS = EnvInt(None, doc="GPUs of the encoder, 0 for none (default 1 if one GPU holds it, else 2)")
    HARNESS_GPU = EnvStr(None, doc="the GPU of the harness's own models: detector, segmenter, preview decoder "
                                   "(default the one freedirector up set aside, else the first)")
    SEGMENTER = EnvVar("sam3", fn=_segmenter,
                       doc="the detector masks' segmenter: sam3 (SAM 3.1's masks and tracker; the sam3 package and "
                           "$FREEDIRECTOR_HOME/models/sam3), or sam2.1")
    TRACKER_CACHE_MIB = EnvInt(0, doc="host MiB per SAM 3.1 predictor for image features of recent clips (0 disables)")
    LAYER_BOXES_MANY = EnvInt(1, doc="share image encoding for independent layer detections on one frame (0 disables)")
    FLOW_CACHE_MIB = EnvInt(0, doc="host MiB for the last full-precision removal flow pair (0 uses disk)")
    CAMERA_CUDA = EnvInt(0, doc="1 to batch local camera fits on one explicitly visible CUDA GPU (0 uses CPU)")
    FIT_CUDA = EnvInt(0, doc="iterative feature fits on CPU (0), GPU with CPU fallback (1), or GPU only (2)")
    REVIEW_PREFETCH = EnvInt(0, doc="1 to warm parent detections during film renders on a free harness GPU")
    # the harness
    WORKER = EnvStr("A", doc="the worker queue jobs go to when a call names none")
    SERVER = EnvStr("http://127.0.0.1:1920", doc="the freedirector serve address freedirector mcp --server and freedirector launch use")
    HARNESS_SERVER = EnvStr(None, doc="a freedirector serve address every harness call of freedirector agent and of the editing API goes "
                            "to, its detector, segmenter and preview decoder kept loaded on its GPU from call to call "
                            "(default none: each call loads them in its own process)")
    API_KEY = EnvStr(None, doc="freedirector serve's API key (freedirector mcp and freedirector launch send it)", secret=True)

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        for attr_name, attr_value in self.items():
            attr_value._init(f"{ENV_PREFIX}{attr_name}")

    def items(self):
        """(name, EnvVar) of every setting, in declaration order."""
        return [(k, v) for k, v in vars(type(self)).items() if isinstance(v, BaseEnv)]


ENV = EnvClassSingleton()
_IMPORT_HOME = os.environ.get("HOME")


def _expand_path(raw: str, home: str | None = None) -> str:
    if home and (raw == "~" or raw.startswith(("~/", f"~{os.sep}"))):
        expanded = (home.rstrip(os.sep) + raw[1:]) if len(raw) > 1 else home
    else:
        expanded = os.path.expanduser(raw)
    return os.path.abspath(expanded)


def path_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """Resolved absolute paths for FREEDIRECTOR_HOME and any set path settings, safe across chdir or HOME overrides."""
    src = os.environ if environ is None else environ
    base_home = src.get("HOME")
    out = {}
    for _, var in ENV.items():
        if var.fn is not _path:
            continue
        raw = src.get(var.name)
        if raw:
            out[var.name] = _expand_path(raw, base_home if environ is not None else None)
        elif var is ENV.HOME:
            if environ is None:
                if base_home == _IMPORT_HOME or not base_home:
                    out[var.name] = var.value
                else:
                    out[var.name] = os.path.abspath(os.path.join(base_home, "freedirector"))
            else:
                out[var.name] = (os.path.abspath(os.path.join(base_home, "freedirector"))
                                 if base_home else var.value)
    return out
