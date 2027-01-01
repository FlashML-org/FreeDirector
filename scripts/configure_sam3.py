"""Adapt an unmodified SAM 3 checkout for the SAM 3.1 multiplex predictor.

Run only in your dedicated model directory, as described in installation.md.
This script ships no SAM implementation. The edited files retain Meta's SAM License.
"""
import argparse
import ast
from pathlib import Path
import subprocess


REVISION = "31cb7e6"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def prepare(root, name, blob_prefix, transform):
    relative = "sam3/model/" + name
    path = root / relative
    blob = git(root, "rev-parse", f"{REVISION}:{relative}").decode().strip()
    if not blob.startswith(blob_prefix):
        raise SystemExit(f"{relative} has an unexpected upstream revision")
    source = git(root, "cat-file", "blob", blob)
    lines = source.decode().splitlines(keepends=True)
    transform(lines)
    updated = "".join(lines)
    ast.parse(updated, filename=name)
    if path.resolve() != path:
        raise SystemExit(f"Expected a regular file at {path}")
    current = path.read_bytes()
    if current == updated.encode("utf-8"):
        return path, None
    if current != source:
        raise SystemExit(f"Expected an unmodified file at {path}")
    return path, updated


def filter_arguments(lines):
    # Some predictor flags are unavailable on the multiplex implementation.
    # See https://github.com/facebookresearch/sam3/pull/543
    if "self.model.init_state(**init_kwargs)" not in lines[156]:
        raise SystemExit("Unexpected predictor call")
    lines[156:156] = [
        "        # FreeDirector compatibility for SAM 3.1\n",
        "        import inspect\n",
        "        supported = inspect.signature(self.model.init_state).parameters\n",
        "        init_kwargs = {k: init_kwargs[k] for k in supported if k in init_kwargs}\n",
    ]


def keep_refinements(lines):
    # A tracked frame can have refined masks even when there is no cached output.
    if "def _build_sam2_output(" not in lines[1240] or "cached_outputs =" not in lines[1246]:
        raise SystemExit("Unexpected tracking output layout")
    lines[1243:1247] = [
        "        # FreeDirector compatibility for SAM 3.1\n",
        '        cached_outputs = inference_state["cached_frame_outputs"].get(frame_idx, {})\n',
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="root of a fresh, dedicated SAM 3 clone")
    parser.add_argument("--apply", action="store_true", help="write both changes after checking the files")
    args = parser.parse_args()
    root = args.checkout.resolve(strict=True)
    if git(root, "rev-parse", "HEAD") != git(root, "rev-parse", f"{REVISION}^{{commit}}"):
        raise SystemExit(f"Expected SAM 3 revision {REVISION}")
    updates = [
        prepare(root, "sam3_base_predictor.py", "33ccf8c", filter_arguments),
        prepare(root, "sam3_multiplex_tracking.py", "1b6ce7d", keep_refinements),
    ]
    for path, content in updates:
        if content is None:
            print("Already configured", path)
            continue
        if args.apply:
            path.write_text(content, encoding="utf-8")
        print("Updated" if args.apply else "Checked", path)


if __name__ == "__main__":
    main()
