"""The resize band pool: which thread runs what, in what order, and how a run
stops.

`run_bands` is checked here against stub bands that only wait and record, so
each property is about the pool itself. That the resamplers give the same
bytes on it as off it is `test_transform.py`'s and `test_rotsprite.py`'s
subject.

**Every pooled test pins `bands.workers` itself**, not the cap behind it:
`workers()` also reads the process's CPU affinity, so on a one-core runner the
cap alone would leave every case on the inline path, passing for no reason.
"""

from __future__ import annotations

import threading

import pytest

from daubed.core import bands
from daubed.core.progress import Cancelled


@pytest.fixture
def pool_of(monkeypatch):
    """Set the worker count for this test, whatever the CPU affinity."""
    return lambda count: monkeypatch.setattr(bands, "workers", lambda: count)


def _rows(count: int, height: int = 1) -> list[tuple[int, int]]:
    return [(index * height, (index + 1) * height) for index in range(count)]


def _ignore(top: int, bottom: int) -> None:
    return None


def test_the_suite_caps_the_pool_at_two_workers():
    """`conftest.py` lowers the shipped cap, as it does the other two pools'."""
    assert bands._MAX_WORKERS == 2 and bands.workers() <= 2


def test_the_worker_count_is_the_cap_or_the_cores_allowed(monkeypatch):
    monkeypatch.setattr(bands.os, "sched_getaffinity", lambda pid: set(range(3)), raising=False)
    monkeypatch.setattr(bands, "_MAX_WORKERS", 8)
    assert bands.workers() == 3
    monkeypatch.setattr(bands, "_MAX_WORKERS", 2)
    assert bands.workers() == 2
    monkeypatch.setattr(bands, "_MAX_WORKERS", 0)
    assert bands.workers() == 1


# Control: taking the inline branch whatever the worker count left both
# bands waiting on one thread, and the barrier timed out.
def test_two_bands_run_at_the_same_time(pool_of):
    """Each band waits for the other to arrive, which only two threads can
    do: run one after the other, the first waits alone until the timeout."""
    pool_of(2)
    barrier = threading.Barrier(2, timeout=5)

    bands.run_bands(lambda top, bottom: barrier.wait(), _rows(2), _ignore)

    assert not barrier.broken


# Control: calling `on_done` from the worker, straight after its band,
# reported from pool threads and in completion order.
def test_every_report_is_made_by_the_caller_in_band_order(pool_of):
    """Band 0 does not finish until band 1 has, so the bands complete out of
    order, and the reports still come in band order with the serial values."""
    rows = _rows(8, height=3)
    later_done = threading.Event()
    finished = []

    def band(top, bottom):
        if top == 0 and bands.workers() > 1:
            assert later_done.wait(5)
        finished.append(top)
        if top == 3:
            later_done.set()

    def run():
        seen = []
        bands.run_bands(
            band, rows, lambda top, bottom: seen.append((threading.get_ident(), top, bottom))
        )
        return seen

    pool_of(2)
    pooled = run()
    assert finished.index(3) < finished.index(0), finished
    pool_of(1)
    serial = run()

    here = threading.get_ident()
    assert serial == [(here, top, bottom) for top, bottom in rows]
    assert pooled == serial


# Control: without `cancel_futures=True` the shutdown waited for the queue
# instead of dropping it, and all 20 bands started once the timer fired.
def test_a_cancel_drops_the_queued_bands_and_waits_for_the_running_ones(pool_of):
    """Every band but the first is held at a gate, so the two workers are
    both busy and 17 bands still queued when the first report cancels. The
    gate opens from a timer started before the raise: `run_bands` only
    returns once the held bands finish, so nothing after it could open it."""
    pool_of(2)
    gate = threading.Event()
    started, finished = [], []

    def band(top, bottom):
        started.append(top)
        if top:
            gate.wait(5)
        finished.append(top)

    def cancel(top, bottom):
        threading.Timer(0.2, gate.set).start()
        raise Cancelled

    with pytest.raises(Cancelled):
        bands.run_bands(band, _rows(20), cancel)
    ran, done = sorted(started), sorted(finished)

    assert 0 in ran and len(ran) <= bands.workers() + 1, ran
    assert done == ran


# Control: raising the first failure to finish (`as_completed`) raised
# band 4's.
def test_the_first_failing_band_in_band_order_is_the_one_raised(pool_of):
    """Band 4 fails first by the clock and band 3 only after it, while band
    5 is still running. Band 3's is raised, and not before band 5 is done."""
    pool_of(4)
    later_failed = threading.Event()
    slow_started = threading.Event()
    release = threading.Event()
    started, finished, reported = [], [], []

    def band(top, bottom):
        started.append(top)
        try:
            if top == 3:
                assert later_failed.wait(5) and slow_started.wait(5)
                # Long enough for band 4's failure to be recorded first.
                threading.Timer(0.2, release.set).start()
                threading.Event().wait(0.05)
                raise RuntimeError("band 3")
            if top == 4:
                later_failed.set()
                raise RuntimeError("band 4")
            if top == 5:
                slow_started.set()
                release.wait(5)
        finally:
            finished.append(top)

    with pytest.raises(RuntimeError, match="band 3"):
        bands.run_bands(band, _rows(8), lambda top, bottom: reported.append(top))
    ran, done = sorted(started), sorted(finished)

    assert reported == [0, 1, 2]
    assert {3, 4, 5} <= set(ran)
    assert done == ran


# Control: building the pool before the inline check hit the stub in both
# cases.
@pytest.mark.parametrize(
    "count, rows",
    [(1, _rows(3)), (4, _rows(1)), (4, [])],
    ids=["one-worker", "one-band", "no-band"],
)
def test_one_band_or_one_worker_runs_inline_with_no_pool(monkeypatch, pool_of, count, rows):
    def refuse(*args, **kwargs):
        raise AssertionError("an inline run built a thread pool")

    monkeypatch.setattr(bands, "ThreadPoolExecutor", refuse)
    pool_of(count)
    calls = []

    bands.run_bands(
        lambda top, bottom: calls.append(("band", top, threading.get_ident())),
        rows,
        lambda top, bottom: calls.append(("done", top, threading.get_ident())),
    )

    here = threading.get_ident()
    assert calls == [(step, top, here) for top, _bottom in rows for step in ("band", "done")]


def test_a_failing_band_stops_an_inline_run_before_its_report(pool_of):
    pool_of(1)
    reported = []

    def band(top, bottom):
        if top == 1:
            raise RuntimeError("band 1")

    with pytest.raises(RuntimeError, match="band 1"):
        bands.run_bands(band, _rows(3), lambda top, bottom: reported.append(top))

    assert reported == [0]


# Control: ignoring `limit` built every pool at the full four threads.
def test_a_limit_lowers_the_threads_but_never_below_one(monkeypatch, pool_of):
    built = []
    real = bands.ThreadPoolExecutor

    def counted(*args, **kwargs):
        built.append(kwargs["max_workers"])
        return real(*args, **kwargs)

    monkeypatch.setattr(bands, "ThreadPoolExecutor", counted)
    pool_of(4)
    for limit in (None, 2, 9, 0):
        reported = []
        bands.run_bands(_ignore, _rows(3), lambda top, bottom: reported.append(top), limit)
        assert reported == [0, 1, 2]
    assert built == [4, 2, 4, 1]
