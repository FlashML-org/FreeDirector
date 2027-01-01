# Contributing to FreeDirector

## Report a problem

Describe what you expected and what happened. Include the revision or
`freedirector --version`, Python version, operating system, and the shortest
command or script that reproduces the issue. For a render, include the model
revision, device, clip dimensions, frame rate, and the first affected frame.

A useful reproduction can be as small as a single request with its JSON
response. Use a synthetic clip when possible and redact credentials or private
paths from logs.

## Run a quick check

From a clean checkout on Linux with Python 3.12, run the fast unit and CLI
smoke checks (no model weights, chat provider, or GPU required):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export FREEDIRECTOR_HOME="$(mktemp -d)"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
python -m pip install --no-deps .

freedirector --version
(cd /tmp && python -c 'import freedirector as fd; assert isinstance(fd.Editor.from_pretrained(), fd.Editor)')
freedirector setup --dry-run
freedirector tools branch
freedirector recipes --origin generated latent_remove | python -c 'import json, sys; assert json.load(sys.stdin)["recipes"]["latent_remove"]["tool"] == "branch"'
freedirector edit --list
freedirector call generate '{"prompt":"A kite in the sky.","frames":39}' --dry-run
python -m unittest \
  tests.interfaces.test_guide \
  tests.interfaces.test_instructions \
  tests.interfaces.test_program \
  tests.runtime.test_gpu_select \
  tests.runtime.test_doctor \
  tests.runtime.test_settings \
  tests.runtime.test_setup
git diff --check
```

The dry-run preview returns a `submit` object without queuing a job. For a bug
fix, add a regression test in the matching module under [`tests/`](tests). For
adding a new tool, see [Extending FreeDirector](docs/extending.md).

For the full CPU test suite, install the runtime dependencies per
[Installation and Model Setup](docs/installation.md) (including VDN-H3's
patched Diffusers and PyAV with H.264/AAC), leave
`FREEDIRECTOR_NATIVE_FILM_VIDEO` unset, and run:

```bash
python -m unittest discover -s tests -v
```

## Open a pull request

Explain the user-visible change, link any related issue, and list the checks
you ran. Update affected docs and examples, preserve third-party notices, and
keep checkpoints, videos, logs, and build artifacts out of the diff.

For packaging changes, verify with `python -m build` (included in the `dev`
extra): check that the sdist includes docs, constraints, scripts, logos,
examples, and tests, and that installing the wheel outside the checkout works
for the CLI, bundled runtime guides, and license files.
