"""One-call front end for the same file sessions used by the command line."""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import tempfile
from types import SimpleNamespace


def _source(video):
    path = Path(video).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected a local video file")
    return path


def _session(session):
    if session is None:
        from freedirector.runtime.paths import RUNS
        root = Path(RUNS) / "sessions"
        root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(dir=root))
    folder = Path(session).expanduser().absolute()
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    return folder


def _output(output):
    target = Path(output).expanduser().absolute()
    if target.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 destination")
    if os.path.lexists(target):
        raise FileExistsError(f"Choose a new output path. Already exists: {target}")
    return target


def _budget(renders):
    if type(renders) is not int or renders < 0:
        raise ValueError("max_renders must be a nonnegative integer")


@dataclass(frozen=True)
class EditResult:
    """An exported video and its session evidence. Visual checks may be absent."""
    path: Path
    session: Path
    outcome: dict
    sha256: str

    @classmethod
    def _delivered(cls, path, session, outcome):
        from .agent import _regular_file_sha256
        import av
        digest = _regular_file_sha256(path) if path else None
        if not digest:
            raise RuntimeError(f"No intact video was delivered. See {session}")
        with av.open(str(path)) as movie:
            if not movie.streams.video or next(movie.decode(video=0), None) is None:
                raise RuntimeError("The delivery contains no decodable video")
        return cls(Path(path), Path(session), outcome, digest)

    def save(self, output):
        """Publish the exact verified export once. Preserve its timing and audio."""
        target = _output(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            temp = Path(staging) / target.name
            with os.fdopen(os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as src:
                if not stat.S_ISREG(os.fstat(src.fileno()).st_mode):
                    raise RuntimeError("The delivery must be a regular file")
                with temp.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            with temp.open("rb") as copied:
                if hashlib.file_digest(copied, "sha256").hexdigest() != self.sha256:
                    raise RuntimeError("The exported file changed after the edit")
            # A concurrent writer wins without losing their data.
            os.link(temp, target)
        return target


class Editor:
    """Bind to the configured persistent VDN-H3 runtime without loading weights."""

    def __init__(self, *, model=None, base_url=None, api_key_env=None):
        from freedirector.runtime.env import resolve_chat_config
        self.model, self.base_url, self.api_key_env = resolve_chat_config(
            model=model, base_url=base_url, api_key_env=api_key_env,
        )

    @classmethod
    def from_pretrained(cls, backend="vdn-h3", **options):
        from freedirector.runtime.env import ENV
        if backend != "vdn-h3" or ENV.MODEL.value != "vdn":
            raise ValueError("Editor requires vdn-h3 and FREEDIRECTOR_MODEL=vdn")
        return cls(**options)

    def edit(self, *, video, instruction, session=None, autonomous=False, max_renders=0,
             max_turns=None, max_hours=None, max_cost=None):
        """Run a new video agent session with an explicitly configured chat endpoint."""
        from . import agent
        source = _source(video)
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Give a nonempty instruction")
        if not (self.base_url and self.model):
            raise ValueError("Set FREEDIRECTOR_CHAT_BASE_URL and FREEDIRECTOR_CHAT_MODEL or pass base_url and model")
        _budget(max_renders)
        args = ["--video", str(source), "--finish-edit", "--model", self.model,
                "--base-url", self.base_url, "--max-renders", str(max_renders)]
        if self.api_key_env is not None:
            args += ["--api-key-env", self.api_key_env]
        if autonomous:
            args.append("--autonomous")
        for flag, n in (("--max-turns", max_turns), ("--max-hours", max_hours), ("--max-cost", max_cost)):
            if n is not None:
                if type(n) not in (int, float) or not math.isfinite(n) or n <= 0 or (
                        flag == "--max-turns" and type(n) is not int):
                    raise ValueError(f"Invalid {flag} budget")
                args.extend([flag, str(n)])
        folder = _session(session)
        brief = folder / "brief.md"
        brief.write_text(instruction, encoding="utf-8")
        try:
            path = agent.run([str(folder), str(brief), *args])
        except SystemExit as exc:
            raise RuntimeError(f"Agent stopped ({exc}). See {folder}") from None
        outcome = json.loads((folder / "outcome.json").read_text())
        if outcome["ended"] != "finish" or not outcome.get("final_run") or not path:
            raise RuntimeError(f"No finished export ({outcome['ended']}). See {folder}")
        return EditResult._delivered(path, folder, outcome)

    def postprocess(self, *, video, output, transform, workers=1, serial_frames=(), references=(),
                    layers=None, registration=None):
        """Apply a trusted RGB transform on the CPU and save a new MP4 with the source soundtrack."""
        from .film.processing import postprocess
        return postprocess(video, output, transform, workers=workers, serial_frames=serial_frames,
                           references=references, layers=layers, registration=registration)

    def direct(self, *, video, request, session=None, dry_run=False, max_renders=0, assist=False):
        """Run edit_subject without a chat endpoint. A preview returns the plan dictionary."""
        from .video_agent import direct
        source = _source(video)
        _budget(max_renders)
        if not isinstance(request, dict):
            raise ValueError("Give edit_subject arguments as a JSON object")
        if request.get("export") is False and not dry_run:
            raise ValueError("A single edit needs export=true")
        if session is None:
            session = _session(None) / "direct"
        args = SimpleNamespace(video=str(source), json=json.dumps(request), session=str(Path(session).absolute()),
                               dry_run_only=dry_run, assist=assist, max_renders=max_renders, finish_edit=True,
                               reference=[], reference_video=[], prompt_file="", look_prompt_file="", docs=[])
        result = direct.run(args)
        if result.get("error") or result.get("status") == "failed":
            raise RuntimeError(str(result.get("error") or result))
        if dry_run or result.get("dry_run"):
            return result
        return exported(result)


def exported(result):
    """Only the muxed, verified view can leave the session."""
    view = result.get("views", {}).get("edited", {})
    if view.get("packets_verified") is not True:
        raise RuntimeError("The edit did not return a verified export")
    return EditResult._delivered(view.get("path"), result["session"], result)
