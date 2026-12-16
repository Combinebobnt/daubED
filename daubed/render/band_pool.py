"""The thread pool a large truecolour recomposite runs its bands on.

numpy releases the GIL for the array work a band does, so bands composited on
several threads finish in a fraction of the serial wall clock while each one
computes exactly what it would alone: every band writes its own disjoint row
slice of the output, and nothing reads or writes shared state while they run.

The pool is **persistent and shared**, unlike `ops/kernel.py`'s per-call pool.
An operation runs once, so paying thread start-up per call is free there; a
recomposite runs per opacity tick and per undo press, so the same start-up
would be paid every time. One module-level pool serves every
`DocumentCompositor`, created lazily on the first banded composite and rebuilt
only if the resolved worker count changes. `run_bands` blocks until every band
is done, so a caller sees exactly the serial path's contract, with one
difference: a worker does not inherit the caller's `np.errstate`, which is
per-context, so an errstate around `composite()` does not reach pooled bands.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from typing import TypeVar

from daubed import perf_trace

T = TypeVar("T")

# The cap, resolved against the cores this process may use. On an eight-layer
# 5000x5000 stack's 1.6 Mpx undo rect, 4 workers was within 3% of the best of
# 2/4/6/8 (8): on that rect the composite is bandwidth-bound and stops scaling.
_MAX_WORKERS = 4

_pool: ThreadPoolExecutor | None = None
_pool_workers = 0
_pool_lock = threading.Lock()


def workers() -> int:
    """The worker count bands run on: `_MAX_WORKERS`, or fewer on a machine
    (or a cgroup / taskset) with fewer cores than that."""
    # Same affinity read as ops/kernel.py's `_default_workers`, against its own cap.
    try:
        available = len(os.sched_getaffinity(0))  # respects cgroup / taskset
    except AttributeError:  # not Linux
        available = os.cpu_count() or 1
    return max(1, min(_MAX_WORKERS, available))


def _get_pool(count: int) -> ThreadPoolExecutor:
    global _pool, _pool_workers
    with _pool_lock:
        if _pool is None or _pool_workers != count:
            if _pool is not None:
                _pool.shutdown(wait=False)
            _pool = ThreadPoolExecutor(max_workers=count, thread_name_prefix="daubed-band")
            _pool_workers = count
        return _pool


def run_bands(fn: Callable[[T], None], bands: Sequence[T]) -> None:
    """Call `fn(band)` for every band and return once all have run.

    Inline when there is one band or one worker; otherwise on the shared pool.
    The exception of the first failing band, in band order, is re-raised here
    after every band has finished, so no worker is still writing when the
    caller sees it.
    """
    count = workers()
    inline = len(bands) <= 1 or count == 1
    # `timer` is None unless recording: the timed path is chosen here, once per run.
    with perf_trace.pool_timer("render", 1 if inline else count) as timer:
        if inline:
            call = fn if timer is None else timer.wrap(fn)
            for band in bands:
                call(band)
            return
        pool = _get_pool(count)
        submit = pool.submit if timer is None else timer.submitter(pool)
        futures = []
        try:
            for band in bands:
                futures.append(submit(fn, band))
        finally:
            # Even when a submit fails, nothing returns while a band still writes.
            wait(futures)
    for future in futures:
        if future.exception() is not None:
            raise future.exception()
