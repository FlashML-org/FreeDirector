"""FreeDirector's own edit code, imported as it is.

Nothing of it is copied or changed here. The recipes come from freedirector/harness/rendering/kinds.py, the arithmetic from
inference/edits.py, control/analysis.py and worker.py. Two packages are named without running what they load at their start:
`freedirector` opens its editor and `freedirector.harness` all of its tools, and neither is used. The generator is never opened:
FreeVideo has its own model in that place."""

import functools
import importlib
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMED = {'freedirector': '.', 'freedirector.harness': 'harness'}
MODULES = dict(
    sampler='inference.sampler',
    edits='inference.edits',
    analysis='control.analysis',
    viz='codecs.viz',
    regions='vision.regions',
    kinds='harness.rendering.kinds',
    rewording='harness.targeting.rewording',
    worker='worker',
    verify='harness.verification.verify',
)


def _nearest(q, candidates, k):
    """FlashLib's nearest neighbours, where it is not installed: exact, in plain torch, a part of the queries at a time."""
    import torch

    parts = [torch.cdist(part.float(), candidates.float()).topk(k, dim=1, largest=False) for part in q.split(1024)]
    return torch.cat([p.values for p in parts]), torch.cat([p.indices for p in parts])


def _ridge(x, y, alpha=1e-2):
    """FlashLib's ridge regression, where it is not installed."""
    import torch

    x, y = x.double(), y.double()
    return torch.linalg.solve(x.T @ x + alpha * torch.eye(x.shape[1], dtype=x.dtype, device=x.device), x.T @ y).float()


def _named(name, **has):
    module = types.ModuleType(name)
    module.__dict__.update(has)
    sys.modules[name] = module
    return module


@functools.lru_cache(maxsize=1)
def load():
    """FreeDirector's modules by their own names (MODULES), and `Worker`: its edit methods without a generator."""
    source = HERE.parent / 'freedirector'
    try:
        import flashlib  # noqa: F401
    except ImportError:
        _named('flashlib', flash_knn_dispatch=_nearest, flash_ridge_regression=_ridge)
    for name, folder in NAMED.items():
        _named(name, __path__=[str(source / folder)])
    sys.modules['freedirector'].harness = sys.modules['freedirector.harness']
    # A FreeDirector installed on this computer keeps its models elsewhere and puts their code first on sys.path: none of it is wanted here.
    before = os.environ.get('FREEDIRECTOR_HOME')
    os.environ['FREEDIRECTOR_HOME'] = str(HERE / 'none')
    try:
        found = {name: importlib.import_module('freedirector.' + where) for name, where in MODULES.items()}
    finally:
        if before is None:
            del os.environ['FREEDIRECTOR_HOME']
        else:
            os.environ['FREEDIRECTOR_HOME'] = before
    worker = found['worker']
    worker.prompts = types.SimpleNamespace(
        token_rows=lambda said, phrase: [phrase]
    )  # FreeVideo steers by the words themselves

    class Worker(worker.Worker):
        def __init__(self, preview):
            worker.Masks.__init__(self, 'cpu')
            self.preview = preview

        def steps_for(self, steps):
            return steps

    return types.SimpleNamespace(Worker=Worker, **found)
