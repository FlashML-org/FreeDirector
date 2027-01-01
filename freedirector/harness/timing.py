"""Exclusive stage durations for one traced harness call, kept out of the tool response."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter


_active = ContextVar("harness_timing", default=None)
_parallel = ContextVar("harness_overlap", default=None)
_admission = ContextVar("harness_admission", default=None)


@contextmanager
def admitted(lock):
    """Record a server's lock wait before the outer call and its trace begin."""
    if lock.acquire(blocking=False):
        try:
            yield
        finally:
            lock.release()
        return
    start = perf_counter()
    with lock:
        token = _admission.set(perf_counter() - start)
        try:
            yield
        finally:
            _admission.reset(token)


def admission():
    elapsed = _admission.get()
    return {} if elapsed is None else {"gpu_wait": round(elapsed, 6)}


@contextmanager
def capture():
    """A fresh counter per outer call. Nested calls share the caller's counter."""
    token = _active.set(defaultdict(float))
    other = _parallel.set(defaultdict(float))
    try:
        yield
    finally:
        _parallel.reset(other)
        _active.reset(token)


@contextmanager
def stage(name):
    """Subtract time already attributed to nested stages, including on failure."""
    counters = _active.get()
    if counters is None:
        yield
        return
    accounted = sum(counters.values())
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        counters[name] += max(0., elapsed - (sum(counters.values()) - accounted))


def seconds():
    return {name: round(seconds, 6) for name, seconds in (_active.get() or {}).items()}


def overlap(name, seconds):
    """Time already counted inside a foreground stage. Record on the caller's thread."""
    counters = _parallel.get()
    if counters is not None:
        counters[name] += seconds


def parallel():
    return {name: round(seconds, 6) for name, seconds in (_parallel.get() or {}).items()}
