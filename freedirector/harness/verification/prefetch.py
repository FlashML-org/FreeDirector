# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Warm the ordinary frame cache while a film job is on the worker."""
from contextlib import contextmanager
from contextvars import ContextVar
import threading
from time import perf_counter

from freedirector.runtime.env import ENV
from freedirector.harness import timing


_parent = ContextVar("film_parent", default=None)


class DeviceLock:
    """A reentrant model lock. Speculative users yield to queued foreground work."""

    def __init__(self):
        self._lock = threading.RLock()
        self._gate = threading.Lock()
        self._waiting = 0

    def acquire(self, blocking=True):
        if not blocking:
            with self._gate:
                return self._waiting == 0 and self._lock.acquire(False)
        if self._lock.acquire(False):
            return True
        with self._gate:
            self._waiting += 1
        try:
            with timing.stage("gpu_wait"):
                return self._lock.acquire()
        finally:
            with self._gate:
                self._waiting -= 1

    def release(self):
        self._lock.release()

    def _is_owned(self):
        return self._lock._is_owned()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


@contextmanager
def review(source, queries):
    """Limit the hint to a single checked render in the current request."""
    token = _parent.set((source, tuple(queries)) if queries and ENV.REVIEW_PREFETCH.value == 1 else None)
    try:
        yield
    finally:
        _parent.reset(token)


def _warm(source, queries, stop, elapsed):
    from freedirector.harness import tools
    if stop.is_set() or not tools.GPU.acquire(blocking=False):
        return
    # Only probe here. Decode off the GPU lock and borrow it one frame at a time.
    tools.GPU.release()
    started = perf_counter()
    try:
        from freedirector.film.review import _decode
        tools.frame_detections(_decode(source), queries, threshold=.35, stop=stop)
    except Exception:  # An optional cache fill must never decide whether the actual check passes.
        elapsed["prefetch_failed"] = perf_counter()-started
    else:
        elapsed["parent_detection"] = perf_counter()-started


@contextmanager
def waiting(job, state):
    """Start only after submission. Stop on success, timeout or error and never outlive the request."""
    hint = _parent.get()
    if (hint is None or state == "cached" or job.get("kind") not in ("repair", "branch")
            or job.get("source") != hint[0]):
        yield
        return
    stop, elapsed = threading.Event(), {}
    task = threading.Thread(target=_warm, args=(*hint, stop, elapsed), name="film-parent")
    try:
        task.start()
    except RuntimeError:
        yield
        return
    try:
        yield
    finally:
        stop.set()
        with timing.stage("prefetch_join"):
            task.join()
        for key, value in elapsed.items():
            timing.overlap(key, value)
