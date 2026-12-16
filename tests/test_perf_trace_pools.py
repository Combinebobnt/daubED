"""The perf trace's pool and preview hooks.

Each of the three pools (the recomposite band pool, the tiled kernel's and
the resize bands') times its bands only while recording and reports once per
run. Busy and wait figures come from a fake clock and an executor that runs
each band at submit on the calling thread, because real worker timings under
several test processes at once would flake. The preview tests drive a real
canvas: the synchronous executor through an operation dialog, and the
threaded one for what lands on the build thread.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future

import numpy as np
import pytest
from PyQt5.QtGui import QImage, QPainter
from PyQt5.QtWidgets import QDialog

from daubed import perf_trace
from daubed.core import bands as core_bands
from daubed.core.document import Document
from daubed.core.edges import EdgeBehaviour
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import IntOption
from daubed.core.preview import WindowPreview
from daubed.ops import MENU_EFFECTS
from daubed.ops import kernel as kernel_module
from daubed.ops.base import Operation
from daubed.render import band_pool
from daubed.ui import preview_worker
from daubed.ui.canvas_widget import CanvasWidget

#: The bound on every wait for another thread, in seconds.
WAIT = 5.0


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def now(self) -> float:
        return self.t

    def advance(self, ms: float) -> None:
        self.t += ms / 1000


@pytest.fixture(autouse=True)
def fresh_trace(monkeypatch):
    perf_trace.reset()
    monkeypatch.setattr(perf_trace, "_idle_scheduler", None)
    monkeypatch.setattr(perf_trace, "_platform_text", lambda: "")
    yield
    perf_trace.enable(False)


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(perf_trace, "_now", fake.now)
    perf_trace.enable(True)
    return fake


def _lines() -> list[str]:
    return [line.split("] ", 1)[-1] if line.startswith("[") else line
            for line in perf_trace.text().splitlines()]


class _AtSubmitExecutor:
    """Runs each band inside `submit`, on the calling thread, after advancing
    the fake clock by that band's queue wait, so every figure is exact."""

    def __init__(self, clock: _Clock, waits=()) -> None:
        self.clock = clock
        self.waits = list(waits)

    def submit(self, fn, *args) -> Future:
        future: Future = Future()
        if self.waits:
            self.clock.advance(self.waits.pop(0))
        try:
            future.set_result(fn(*args))
        except BaseException as error:  # noqa: BLE001, carried by the future
            future.set_exception(error)
        return future

    def shutdown(self, wait=True, cancel_futures=False) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


# --- the three pools, each run by band index -----------------------------------


def _render_pool(fn, n: int, workers: int, monkeypatch) -> None:
    monkeypatch.setattr(band_pool, "workers", lambda: workers)
    band_pool.run_bands(fn, list(range(n)))


def _bands_pool(fn, n: int, workers: int, monkeypatch) -> None:
    monkeypatch.setattr(core_bands, "workers", lambda: workers)
    core_bands.run_bands(lambda top, _bottom: fn(top), [(i, i + 1) for i in range(n)],
                         lambda _top, _bottom: None)


def _kernel_pool(fn, n: int, workers: int, monkeypatch) -> None:
    def kernel(window, rect):
        fn(rect.x)
        return window.copy()

    run = kernel_module.tiled(kernel, radius=0, edge=EdgeBehaviour.CLAMP, tile=1, workers=workers)
    run(np.zeros((1, n, 4), dtype=np.uint8), Rect(0, 0, n, 1))


POOLS = {"render": _render_pool, "bands": _bands_pool, "kernel": _kernel_pool}


@pytest.mark.parametrize("name", list(POOLS))
def test_a_pooled_run_inside_an_op_lands_on_its_line(name, clock, monkeypatch):
    seen = []
    with perf_trace.op("apply-x"):
        POOLS[name](seen.append, 4, 2, monkeypatch)
    perf_trace.flush_pending_op()
    assert sorted(seen) == [0, 1, 2, 3]
    # The clock stands still, so a pooled run reads 0% busy over zero wall.
    assert _lines() == [
        f"perf op apply-x: 0ms | untimed 0.0 | then paint none | "
        f"pool {name}: 1 runs, 4 bands, busy 0%, wait 0.0 max"
    ]


@pytest.mark.parametrize("name", list(POOLS))
def test_a_run_on_one_worker_reports_inline(name, clock, monkeypatch):
    seen = []
    with perf_trace.op("apply-x"):
        POOLS[name](seen.append, 4, 1, monkeypatch)
    perf_trace.flush_pending_op()
    assert seen == [0, 1, 2, 3]
    assert _lines()[0].endswith(f"| pool {name}: 1 runs, 4 bands, inline")


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("name", list(POOLS))
def test_a_raising_band_rethrows_its_own_exception_and_leaves_nothing_open(
    name, workers, clock, monkeypatch
):
    error = ValueError("band 2 failed")

    def band(index):
        if index == 2:
            raise error

    with perf_trace.op("apply-x"):
        with perf_trace.phase("run"):
            with pytest.raises(ValueError) as raised:
                POOLS[name](band, 4, workers, monkeypatch)
    assert raised.value is error
    assert perf_trace._open_phases == [] and perf_trace._op_stack == []
    perf_trace.flush_pending_op()
    assert f"pool {name}: 1 runs" in _lines()[0]


@pytest.mark.parametrize("name", list(POOLS))
def test_recording_off_runs_every_band_and_reports_nothing(name, monkeypatch):
    seen = []
    POOLS[name](seen.append, 4, 2, monkeypatch)
    assert sorted(seen) == [0, 1, 2, 3]
    assert not perf_trace._raw and perf_trace.text() == ""


def test_busy_is_the_bands_time_over_wall_times_workers_and_wait_the_longest_queue(
    clock, monkeypatch
):
    """Four 10 ms bands on two workers, the last two queued 10 ms each: wall
    60, busy 40 of 120, so 33%; wall as busy would read 50%."""
    executor = _AtSubmitExecutor(clock, waits=[0, 0, 10, 10])
    monkeypatch.setattr(band_pool, "workers", lambda: 2)
    monkeypatch.setattr(band_pool, "_get_pool", lambda _count: executor)
    band_pool.run_bands(lambda _band: clock.advance(10), [0, 1, 2, 3])
    perf_trace.flush_idle(force=True)
    assert _lines() == ["perf view: pool render: 1 runs, 4 bands, busy 33%, wait 10.0 max"]


def test_on_done_is_reported_apart_and_left_out_of_busy(clock, monkeypatch):
    """Two 10 ms bands, then a 5 ms progress report after each: wall 30,
    busy 20 of 60, so 33%, where counting the reports would read 50%."""
    monkeypatch.setattr(core_bands, "workers", lambda: 2)
    monkeypatch.setattr(
        core_bands, "ThreadPoolExecutor", lambda **_kwargs: _AtSubmitExecutor(clock)
    )
    core_bands.run_bands(lambda _top, _bottom: clock.advance(10), [(0, 1), (1, 2)],
                         lambda _top, _bottom: clock.advance(5))
    perf_trace.flush_idle(force=True)
    assert _lines() == [
        "perf view: pool bands: 1 runs, 2 bands, busy 33%, wait 0.0 max, on_done 10.0"
    ]


def test_a_tile_submitted_after_a_report_waits_from_its_own_submit(clock, monkeypatch):
    """The kernel's progress path submits a tile only as one finishes, after a
    5 ms report; counting every wait from the first submit would read 30."""

    class _Progress:
        def report(self, _done, _total, _note="") -> None:
            clock.advance(5)

    def kernel(window, _rect):
        clock.advance(10)
        return window.copy()

    monkeypatch.setattr(
        kernel_module, "ThreadPoolExecutor", lambda **_kwargs: _AtSubmitExecutor(clock)
    )
    run = kernel_module.tiled(kernel, radius=0, edge=EdgeBehaviour.CLAMP, tile=1, workers=2,
                              progress=_Progress())
    run(np.zeros((1, 4, 4), dtype=np.uint8), Rect(0, 0, 4, 1))
    perf_trace.flush_idle(force=True)
    assert _lines() == [
        "perf view: pool kernel: 1 runs, 4 bands, busy 33%, wait 0.0 max, on_done 20.0"
    ]


# --- preview sessions ------------------------------------------------------------


def _rgba_document(w: int = 32, h: int = 32) -> Document:
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[..., 0] = np.arange(w, dtype=np.uint8)[None, :] * 4
    pixels[..., 3] = 255
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L")]
    )


def _flat_render(value: int):
    def render(rect: Rect) -> np.ndarray:
        out = np.empty((rect.h, rect.w, 4), dtype=np.uint8)
        out[...] = (value, value, value, 255)
        return out

    return render


def _spec(document: Document, render) -> WindowPreview:
    return WindowPreview(layer_uid=document.layers[0].uid, render=render)


class _PreviewedOperation(Operation):
    name = "previewed_op"
    title = "Previewed"
    menu = MENU_EFFECTS
    status_tip = "Previews three values, then is cancelled."
    dialog = "previewed_op"

    def options_schema(self):
        return (IntOption("amount", "Amount", 0, 10, 0),)

    def apply(self, document, values):
        raise AssertionError("a cancelled dialog applies nothing")


def test_a_dialog_session_writes_its_preview_line_with_the_join_on_close(
    window, clock, monkeypatch
):
    """Three value changes, each painted, under the synchronous executor; the
    executor's join at the clear takes 7 ms on the fake clock."""
    from daubed.ui import custom_dialogs

    class _JoiningExecutor(preview_worker.SynchronousPreviewExecutor):
        def cancel_and_join(self) -> None:
            clock.advance(7)

    doc = _rgba_document()
    window._document = doc
    window.canvas.set_document(doc)
    window.canvas.set_preview_executor(_JoiningExecutor())
    window._operations["previewed_op"] = _PreviewedOperation()

    def paint() -> None:
        image = QImage(window.canvas.viewport().size(), QImage.Format_ARGB32_Premultiplied)
        image.fill(0)
        painter = QPainter(image)
        window.canvas.viewport().render(painter)
        painter.end()

    class _ThreeValueDialog:
        def __init__(self, operation, document=None, parent=None, *, preview=None):
            self.preview = preview

        def exec_(self) -> int:
            for value in (40, 80, 120):
                self.preview(_spec(doc, _flat_render(value)))
                paint()
            return QDialog.Rejected

    monkeypatch.setitem(custom_dialogs.CUSTOM_DIALOGS, "previewed_op", _ThreeValueDialog)
    window.run_operation("previewed_op")
    perf_trace.flush_pending_op()

    previews = [line for line in _lines() if line.startswith("perf preview")]
    assert previews == [
        "perf preview previewed-op: 3 requests, 0 superseded, 0 cancelled, "
        "build 0.0ms mean (max 0.0), shown 0.0ms mean after request (max 0.0), "
        "gui 0.0ms mean, join on close 7.0ms"
    ]


def test_a_document_switch_ends_an_open_preview_session(window, clock):
    """The canvas clears the preview itself on a document switch, never
    through the window, so the session must end there or the next one
    inherits its requests."""
    doc = _rgba_document()
    window.canvas.set_document(doc)
    perf_trace.preview_requested(preview_worker.PERF_KEY)
    window.canvas.set_document(_rgba_document())
    perf_trace.preview_requested(preview_worker.PERF_KEY)
    perf_trace.preview_session_end("next")

    previews = [line for line in _lines() if line.startswith("perf preview")]
    assert [line.split(",")[0] for line in previews] == [
        "perf preview preview: 1 requests",
        "perf preview next: 1 requests",
    ]


def test_unticking_record_drops_an_open_preview_session(clock):
    perf_trace.preview_requested(preview_worker.PERF_KEY)
    perf_trace.enable(False)
    perf_trace.enable(True)
    perf_trace.preview_requested(preview_worker.PERF_KEY)
    perf_trace.preview_session_end("after")

    previews = [line for line in _lines() if line.startswith("perf preview")]
    assert [line.split(",")[0] for line in previews] == ["perf preview after: 1 requests"]


def _wait_until(qapp, condition, timeout: float = WAIT) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    qapp.processEvents()
    return condition()


@pytest.fixture
def recording():
    perf_trace.enable(True)
    yield
    perf_trace.enable(False)


def test_a_kernel_run_on_the_build_thread_lands_on_the_preview_line_not_the_open_op(
    qapp, recording
):
    """The first build holds the worker while two more requests for the same
    spec arrive: the second waits in the pending slot and the third replaces
    it before it starts. An op is open while the builds run their kernels."""
    doc = _rgba_document()
    # Never shown, so no paint adds a request of its own.
    canvas = CanvasWidget()
    canvas.set_document(doc)
    executor = preview_worker.ThreadedPreviewExecutor()
    canvas.set_preview_executor(executor)
    item = canvas._item
    started = threading.Event()
    release = threading.Event()
    threads: list = []
    tiles = kernel_module.tiled(
        lambda window, _rect: window.copy(), radius=0, edge=EdgeBehaviour.CLAMP, tile=8,
        workers=2,
    )
    flat = _flat_render(90)

    def render(rect: Rect) -> np.ndarray:
        threads.append(threading.current_thread())
        started.set()
        assert release.wait(WAIT), "the held build was never released"
        return tiles(flat(rect), rect)

    try:
        canvas.set_preview(_spec(doc, render))
        item._preview_image(Rect(0, 0, 32, 32))
        assert started.wait(WAIT), "the worker never took the first request"
        item._preview_image(Rect(0, 0, 8, 8))
        item._preview_image(Rect(8, 8, 8, 8))
        with perf_trace.op("zoom"):
            release.set()
            deadline = time.monotonic() + WAIT
            while executor.busy and time.monotonic() < deadline:
                time.sleep(0.002)
            assert not executor.busy, "the builds never finished"
        assert _wait_until(qapp, lambda: item._preview_key is not None)
        perf_trace.flush_pending_op()
        perf_trace.preview_session_end("threaded")
    finally:
        release.set()
        canvas.set_preview(None)
        canvas.deleteLater()

    assert threads and all(t is not threading.main_thread() for t in threads)
    op_line, preview_line = _lines()
    assert op_line.startswith("perf op zoom:") and "pool" not in op_line
    assert preview_line.startswith("perf preview threaded: 3 requests, 1 superseded, 0 cancelled")
    assert "| pool kernel: 2 runs" in preview_line
