"""Ordered CPU finishing for complete, registered shots. Only trusted Python callbacks run here."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
import hashlib
import os
from pathlib import Path
import tempfile
from threading import Lock

import av
import numpy as np

from . import _decoded, soundtrack


def _ordered(rows, transform, workers, barriers):
    """At most one outstanding frame per lane. Drain before publishing reference state."""
    if workers == 1:
        for i, row in enumerate(rows):
            yield transform(i, row)
        return
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="freedirector-frame")
    try:
        for i, row in enumerate(rows):
            if i in barriers or any(f.done() and f.exception() is not None for f in pending):
                while pending:
                    yield pending.popleft().result()
                yield transform(i, row)
            else:
                pending.append(pool.submit(transform, i, row))
                if len(pending) == workers:
                    yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()
        # A running callback owns its frame until it returns. Join before closing any inputs.
        pool.shutdown(wait=True, cancel_futures=True)


class LayerReplay:
    """One private, bounded set of registered, independent layers for revisions of a shot.

    Use as a context manager. build(i, rgb, *references) must return a tuple of plain numeric
    arrays and have no side effects. Change registration whenever its settings or version change.
    If the layers exceed max_bytes the edit continues without caching.
    """

    def __init__(self, build, *, max_bytes=128 << 20):
        if not callable(build) or type(max_bytes) is not int or not 0 < max_bytes <= 512 << 20:
            raise ValueError("give a layer builder and a byte limit up to 512 MiB")
        self._build = build
        self._limit = max_bytes
        self._busy = Lock()
        self._active = False
        self._key = self._data = None

    def __enter__(self):
        if self._active:
            raise RuntimeError("already in a layer session")
        self._active = True
        return self

    def __exit__(self, *exc):
        with self._busy:
            self._active = False
            self._key = self._data = None

    @contextmanager
    def _use(self, key):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("layer session in use")
        try:
            if not self._active:
                raise RuntimeError("use LayerReplay in a with block")
            if key == self._key:
                def read(i, row):
                    return tuple(np.frombuffer(buf, dtype).reshape(shape).copy()
                                 for dtype, shape, buf in self._data[i])
                yield read, True
                return

            self._key = self._data = None
            pending = {}
            remaining = self._limit
            lock = Lock()

            def capture(i, row):
                nonlocal remaining
                planes = self._build(i, *row)
                if (type(planes) is not tuple or not planes or
                        any(type(a) is not np.ndarray or a.dtype.kind not in "buif"
                            or a.ndim not in (2, 3) or not a.size for a in planes)):
                    raise ValueError("return a tuple of numeric image or mask arrays")
                with lock:
                    if remaining >= 0:
                        # Reserve space for per-frame and per-plane bookkeeping as well as pixels.
                        remaining -= 256 + sum(256 + a.nbytes for a in planes)
                        if remaining < 0:
                            pending.clear()
                        else:
                            pending[i] = tuple((a.dtype, a.shape, a.tobytes()) for a in planes)
                # Give the finish independent writable arrays on both paths, even
                # when a mask was a read-only view into another returned plane.
                return tuple(a.copy(order="C") for a in planes)

            yield capture, False
            # Commit only after the verified output has been published.
            if remaining >= 0:
                self._key, self._data = key, pending
        finally:
            self._busy.release()


def _grid(path):
    with av.open(str(path)) as movie:
        stream = soundtrack._track(movie, "video")
        w, h, n, rate = stream.width, stream.height, stream.frames, stream.average_rate
        if (len(movie.streams.video) != 1 or not n or not rate or rate <= 0 or stream.start_time
                or w % 2 or h % 2):
            raise ValueError("expected one zero-based constant-rate video with even dimensions")
        return (w, h, n), rate


def _digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").digest()


def _frames(inputs, canvas, rate):
    with ExitStack() as stack:
        streams = [stack.enter_context(closing(_decoded(str(p), canvas, rate))) for p in inputs]
        for row in zip(*streams, strict=True):
            yield tuple(f.to_ndarray(format="rgb24", threads=1) for f in row)


def _encode(path, frames, canvas, rate):
    w, h, n = canvas
    with av.open(str(path), "w", options={"movie_timescale": str(rate.numerator)}) as movie:
        video = movie.add_stream("libx264", rate=rate)
        video.width, video.height, video.pix_fmt = w, h, "yuv420p"
        # A fixed quantizer avoids lookahead rate-control differences on repeated grades.
        video.options = {"qp": "13", "threads": "1", "preset": "fast"}
        count = 0
        for rgb in frames:
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (h, w, 3):
                raise ValueError(f"frame {count} must be uint8 RGB with shape {(h, w, 3)}")
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            frame = frame.reformat(format="yuv420p", threads=1)
            frame.pts, frame.time_base = count, 1 / rate
            movie.mux(video.encode(frame))
            count += 1
        if count != n:
            raise ValueError("frame count changed")
        movie.mux(video.encode())


def postprocess(video, output, transform, *, workers=1, serial_frames=(), references=(),
                layers=None, registration=None):
    """Finish a complete shot on the CPU. Return the path of a new, verified MP4.

    transform(i, rgb, *references) runs in presentation order by default. With layers it receives
    transform(i, *planes) instead. Only request multiple workers for independent operations.
    Each serial frame runs alone on the calling thread, after all its predecessors.
    """
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("choose one to four CPU workers")
    if not callable(transform):
        raise TypeError("expected a frame transform")
    if layers is not None:
        if not isinstance(layers, LayerReplay) or type(registration) is not str or not registration.strip():
            raise ValueError("give a layer session and a nonempty registration version")
    elif registration is not None:
        raise ValueError("registration requires a layer session")
    dest = Path(output).expanduser().absolute()
    if dest.suffix.lower() != ".mp4":
        raise ValueError("choose an MP4 destination")
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    if isinstance(references, (str, bytes, os.PathLike)):
        raise TypeError("pass reference paths as a sequence")
    inputs = tuple(Path(p).expanduser().absolute() for p in (video, *references))
    original = tuple(map(soundtrack._identity, inputs))
    canvas, rate = _grid(inputs[0])
    if any(_grid(p) != (canvas, rate) for p in inputs[1:]):
        raise ValueError("references must match the source frame grid")
    n = canvas[2]
    marks = tuple(serial_frames)
    if any(type(i) is not int or not 0 <= i < n for i in marks):
        raise ValueError("serial frames must be valid zero-based frame indices")
    barriers = frozenset(marks)
    session = nullcontext((None, False))
    if layers is not None:
        key = tuple(map(_digest, inputs)), canvas, rate, registration, barriers
        session = layers._use(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with session as (prepare, hit), tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        def apply(i, row):
            return transform(i, *(prepare(i, row) if prepare else row))

        picture = Path(folder) / "video.mp4"
        rows = nullcontext(range(n)) if hit else closing(_frames(inputs, canvas, rate))
        with rows as source, closing(_ordered(source, apply, workers, barriers)) as frames:
            _encode(picture, frames, canvas, rate)
        if soundtrack.has_soundtrack(inputs[0]):
            output_file = Path(folder) / "finished.mp4"
            report = soundtrack.export(picture, inputs[0], 0, output_file, import_grid=(n, rate), gaps="preserve")
            if "decoded_samples" not in report["audio"]:
                raise ValueError("postprocessing needs a complete zero-based original AAC track")
        else:
            output_file = picture
        # Decode the entire result, including the last picture, before making it visible.
        for _ in _decoded(str(output_file), canvas, rate):
            pass
        if tuple(map(soundtrack._identity, inputs)) != original:
            raise ValueError("input changed during processing")
        os.link(output_file, dest)
    return dest
