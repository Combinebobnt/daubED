"""The thread pool a banded resample runs on: Resize Image's three paths, the
nearest gather a moved piece shares with them, and a moved piece's rotated
interpolating render, which a release of a turned piece under a smooth
filter runs. The wand's colour match (`core/colour_match.py`) bands a large
truecolour layer through it too.

A resample works in bands of destination rows. Every band writes its own
disjoint row slice of one preallocated output and only reads its inputs, and
numpy releases the GIL for the array work, so several bands run at once and
each computes exactly what it would alone.

**Workers never report progress.** The `Progress` a resize reports to is a
dialog, as a slow release of a moved piece's may be: its `report` sets the
bar and pumps the event loop, which must happen
on the GUI thread, and it is also the only place `Cancelled` is raised. So
`run_bands` takes the report as a separate `on_done` callback and calls it
itself, on the calling thread, walking the bands in order and waiting for
each. Reports therefore carry the same values in the same order as the serial
loop. They do arrive in bursts: the caller blocks on the first band while
later ones finish, then reports those back to back.

**A pool per call, never the compositor's shared one.** `core/` imports
nothing from `render/`, and sharing would freeze the window besides: a report
pumps events, a paint event recomposites through `render/band_pool.py`'s pool,
and with every remaining resize band queued ahead of it that repaint would
wait for the whole resize. A resize runs once, so thread start-up per call
costs nothing that matters, as for `ops/kernel.py`'s tiles. A moved piece
gathers on every frame of a drag, where it does cost: measured 0.1 ms for an
empty four-band run, against a gather of several times that.

**A cancel token does not reach a worker.** `core/progress.py`'s
`cancel_scope` lives in a `ContextVar`, which does not follow work into a
pool thread, so a band that wants one must be handed the token. Nothing on
the resize or moved-piece paths reads one: their only cancel is `on_done`
raising. Nor does a worker inherit the caller's `np.errstate`, which is
per-context too, and none of their bands relies on one.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from daubed import perf_trace

# The cap, resolved against the cores this process may use.
_MAX_WORKERS = 4


def workers() -> int:
    """The worker count bands run on: `_MAX_WORKERS`, or fewer on a machine
    (or a cgroup / taskset) with fewer cores than that."""
    # Same affinity read as render/band_pool.py's `workers`, against its own cap.
    try:
        available = len(os.sched_getaffinity(0))  # respects cgroup / taskset
    except AttributeError:  # not Linux
        available = os.cpu_count() or 1
    return max(1, min(_MAX_WORKERS, available))


def run_bands(
    fn: Callable[[int, int], None],
    bands: Sequence[tuple[int, int]],
    on_done: Callable[[int, int], None],
    limit: int | None = None,
) -> None:
    """Call `fn(top, bottom)` for every band, and `on_done(top, bottom)` after
    each on the calling thread, in band order.

    Inline when there is one band or one worker, as `fn` then `on_done` per
    band. Otherwise every band goes to a pool of `workers()` threads built for
    this call, and the caller waits for each in turn before its `on_done`.
    `limit` lowers the threads below `workers()`, for a caller whose bands
    each hold too much to run that many at once.

    An exception stops the run: a band's own, re-raised here when its turn
    comes (so the first failing band in band order wins), or one `on_done`
    raises, which is how a cancel arrives. Bands not yet started never start,
    and the ones running finish before it propagates, so no worker is still
    writing when the caller sees it.
    """
    count = workers()
    inline = len(bands) <= 1 or count == 1
    if not inline and limit is not None:
        count = max(1, min(count, limit))
    # `timer` is None unless recording: the timed path is chosen here, once per
    # run. `on_done` is timed apart: it runs here, between bands, not on a worker.
    with perf_trace.pool_timer("bands", 1 if inline else count) as timer:
        if timer is not None:
            on_done = timer.on_done(on_done)
        if inline:
            call = fn if timer is None else timer.wrap(fn)
            for top, bottom in bands:
                call(top, bottom)
                on_done(top, bottom)
            return
        pool = ThreadPoolExecutor(max_workers=count, thread_name_prefix="daubed-bands")
        submit = pool.submit if timer is None else timer.submitter(pool)
        try:
            futures = [submit(fn, top, bottom) for top, bottom in bands]
            for future, (top, bottom) in zip(futures, bands):
                future.result()
                on_done(top, bottom)
        finally:
            # On the way out of an exception this drops the queued bands and
            # waits for the running ones; after a full run there is nothing left.
            pool.shutdown(wait=True, cancel_futures=True)
