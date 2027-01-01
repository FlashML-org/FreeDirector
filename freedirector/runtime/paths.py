# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Where FreeDirector reads the model pieces and writes its runs: freedirector.runtime.env's settings with their defaults.

VDN-H3's package is named `src`, so its repository goes first on sys.path (a pip install of it works
too; then the directory may be absent). SAM 3.1's checkout and isolated support packages under
`$FREEDIRECTOR_HOME/models/sam3-{code,site}` are also added to sys.path automatically when present."""
import contextlib
import importlib
import os
import sys
import tempfile

from freedirector.runtime.env import ENV

HOME = ENV.HOME.value
RUNS = os.path.join(HOME, "runs")
PROMPT_CACHE = os.path.join(RUNS, "prompt_cache")
SERVERS = os.path.join(RUNS, "servers")         # each running worker's and encoder's state (freedirector.runtime.servers)
RUN = os.path.join(HOME, "run")                 # what `freedirector up` started (up.json)
LOGS = ENV.LOGS.value or os.path.join(HOME, "logs")
MODELS = os.path.join(HOME, "models")
FONTS = os.path.join(HOME, "fonts")

VDN = ENV.VDN.value or os.path.join(MODELS, "vdn-minimax-h3")
VDN_DIFFUSERS = os.path.join(VDN, "diffusers")
H3_BASE = ENV.H3_BASE.value or os.path.join(VDN, "ckpts", "h3-base")
CKPT_8STEP = ENV.CKPT.value or os.path.join(VDN, "ckpts", "stage-dmd-step-250")
TEXT_ENCODER_ROOT = ENV.TEXT_ENCODER.value or os.path.join(MODELS, "MiniMax-H3")
PREVIEW_DECODER = ENV.PREVIEW_DECODER.value or os.path.join(MODELS, "preview-decoder")
SAM3 = os.path.join(MODELS, "sam3")             # sam3.1_multiplex.pt (FREEDIRECTOR_SEGMENTER=sam3)
SAM3_CODE = os.path.join(MODELS, "sam3-code")   # facebookresearch/sam3 checkout
SAM3_SITE = os.path.join(MODELS, "sam3-site")   # isolated SAM 3.1 support wheels (pkg_resources, timm, ...)
POSE = os.path.join(MODELS, "rtmw-x-384")       # RTMW-x's end2end.onnx (docs/installation.md)


def register_sys_path():
    """Add local model code checkouts under FREEDIRECTOR_HOME to sys.path when present.

    Both VDN (`src`) and the patched SAM 3.1 checkout (`sam3`) are placed ahead of
    site-packages (and promoted if already present later in `sys.path`) so the configured
    revisions take precedence over unrelated installs. `sam3-site` is appended so the
    active environment's core packages (e.g. NumPy 2) win.
    """
    changed = False
    desired_front = [
        d for d, sub in ((VDN, "src"), (SAM3_CODE, "sam3"))
        if os.path.isdir(os.path.join(d, sub))
    ]
    if desired_front and sys.path[:len(desired_front)] != desired_front:
        for d in desired_front:
            while d in sys.path:
                sys.path.remove(d)
        sys.path[:0] = desired_front
        changed = True
    if os.path.isdir(SAM3_SITE) and SAM3_SITE not in sys.path:
        sys.path.append(SAM3_SITE)
        changed = True
    if changed:
        importlib.invalidate_caches()


register_sys_path()


@contextlib.contextmanager
def atomic_output(path):
    """Publish an artifact only after its writer has closed the complete file."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as stage:
        temp = os.path.join(stage, os.path.basename(path))
        yield temp
        os.replace(temp, path)
