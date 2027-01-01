# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""The pixel level, under the raw one: a take's or a run's frames as arrays (read_frames), and frames of yours written
as a clip in your folder (write_video), which open_video brings in to edit (with noise_from a take of its canvas) and
finish takes as the session's final run. Nothing here renders and nothing checks what you make: look at it (show)."""
import os

import numpy as np

from freedirector.codecs import viz
from freedirector.edit.execution import session
from freedirector.edit.execution.session import EditError
from freedirector.edit.values import Video, span
from freedirector.harness import client

FPS = 24


def _inside(path, roots):
    """Whether `path` is inside one of `roots`, each judged where its links lead (as Landlock judges them): a link left
    in the folder is the file it names."""
    real = os.path.realpath(path)
    return any(real.startswith(os.path.realpath(r) + os.sep) for r in roots)


def read_frames(video, when=None):
    """A take's or a run's frames as an array: a frame to measure, or the pieces of a cut of your own (write_video).

    Args:
        video: a Take, a Run, a job id, or a video file in the home's runs (a layer tool's output) or in your folder
            (write_video's).
        when: a Shot or [t0, t1] (its frames: t0's on to t1's, t1's left out, so two shots side by side read whole), a
            second (its one frame), or None (every frame). Frame i is at i / 24 s.

    Returns:
        A numpy uint8 array [frames, height, width, 3], RGB.

    Example:
        >>> still = read_frames(run, 3.125)[0]                  # the frame at 3.125 s: [height, width, 3]
        >>> cut = read_frames(take, [0.0, 2.0])                  # its first 48 frames
    """
    name = video.id if isinstance(video, Video) else video
    if not isinstance(name, str):
        raise EditError(f"read_frames reads a Take, a Run, a job id or a video's path, not {name!r}")
    path = os.path.abspath(client.video(name))
    if not _inside(path, (client.JOBS, client.OUT, os.getcwd())):
        raise EditError(f"read_frames reads a take's or a run's video, a layer tool's output or a video in your "
                        f"folder, not {name}")
    if not os.path.isfile(path):
        raise EditError(f"no video at {path}: give a finished take or run, or a video file that is there")
    frames = viz.read_video(path)
    n = len(frames)
    if when is None:
        return frames
    if isinstance(when, (int, float, np.number)) and not isinstance(when, bool):
        i = round(when * FPS)
        if not 0 <= i < n:
            raise EditError(f"second {when}: {name} has frames from 0 to {(n - 1) / FPS:.3f} s")
        return frames[i:i + 1]
    t0, t1 = span(when)
    i0, i1 = round(t0 * FPS), min(round(t1 * FPS), n)
    if i0 >= i1:
        raise EditError(f"seconds {[t0, t1]}: {name} has frames from 0 to {(n - 1) / FPS:.3f} s")
    return frames[i0:i1]


def write_video(frames, name):
    """Write frames of yours as a clip in your folder, at 24 frames a second: a cut composed from finished runs, a
    frame held still or a pixel fix. open_video brings it in to edit; finish takes its path as the final run.

    Args:
        frames: uint8 RGB frames, an array [frames, height, width, 3] or a list of [height, width, 3] arrays
            (np.clip(x, 0, 255).astype(np.uint8) for frames you computed in floats).
        name: its name in your folder ("cut", or "clips/cut"; .mp4 is added; not starting with a dot).

    Returns:
        str: the clip's path, for open_video (frames: 17n + 5 of them, width and height multiples of 32) or finish.

    Example:
        >>> path = write_video(np.concatenate([read_frames(take, [0.0, 2.0]), read_frames(run, [2.0, 4.0])]), "cut")
    """
    stem = os.path.basename(name.removesuffix(".mp4")) if isinstance(name, str) else ""
    if not stem or stem.startswith("."):
        raise EditError(f"write_video takes a name for the clip (\"cut\", or \"clips/cut\": not empty, not starting "
                        f"with a dot), not {name!r}")
    path = os.path.abspath(name if name.endswith(".mp4") else f"{name}.mp4")
    if not _inside(path, (os.getcwd(),)):
        raise EditError(f"write_video writes only in your folder: {name!r} leaves it; give a name in it (\"cut\")")
    a = np.asarray(frames)
    if a.dtype != np.uint8 or a.ndim != 4 or a.shape[-1] != 3 or not len(a):
        raise EditError(f"write_video takes uint8 RGB frames [frames, height, width, 3], not {a.dtype} "
                        f"{list(a.shape)}: np.clip(x, 0, 255).astype(np.uint8) for frames computed in floats")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    viz.write_video(path, a, fps=FPS, crf=8)
    session.current().made.append(path)
    return path
