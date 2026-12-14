"""The background preview worker: cancellation, staleness, and the join.

Most of the suite runs previews through the synchronous executor
(`conftest.py`), so this file is where the threaded path and the hand-off
between the two threads are pinned. Every wait on a real thread here is
bounded: a hung worker has to fail its test, never hang the run.

Controls, each reverted by hand and watched going red:

- stale result: drop the generation comparison in `_preview_built`;
- join before apply: make `ThreadedPreviewExecutor.cancel_and_join` return
  without waiting;
- cancel between tiles: drop the token check at the top of `tiled`'s
  `_run_tile`;
- a delivery keeps its own callback: emit a lambda reading the worker loop's
  names at call time instead of binding them when it is made.
"""

from __future__ import annotations

import threading
import time
import weakref

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.inpaint import inpaint
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import IntOption
from daubed.core.preview import WindowPreview, preview_for
from daubed.core.progress import (
    Cancelled,
    CancelToken,
    cancel_scope,
    check_cancelled,
    current_cancel_token,
)
from daubed.core.selection import Selection
from daubed.ops import MENU_EFFECTS
from daubed.ops.base import Operation
from daubed.ops.blur import BlurOperation
from daubed.ops.clouds import CloudsOperation
from daubed.ops.crystallize import CrystallizeOperation
from daubed.ops.kernel import EdgeBehaviour, tiled
from daubed.ops.noise import AddNoiseOperation
from daubed.render.compositor import document_fingerprint
from daubed.ui import preview_worker, prompts
from daubed.ui.canvas_widget import CanvasWidget
from daubed.ui.main_window import PREVIEW_RENDERING_MESSAGE, MainWindow
from tests.qt_teardown import dispose

#: The bound on every wait for another thread, in seconds.
WAIT = 5.0


def _wait_until(qapp, condition, timeout: float = WAIT) -> bool:
    """Pump the event loop until `condition()` or the deadline."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    qapp.processEvents()
    return condition()


def _rgba_document(w: int = 64, h: int = 48) -> Document:
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L")]
    )


def _constant_render(document: Document, value: int):
    """A `render` answering one flat colour everywhere, so a buffer's origin
    is readable from any one of its pixels."""

    def render(rect: Rect) -> np.ndarray:
        out = np.empty((rect.h, rect.w, 4), dtype=np.uint8)
        out[...] = (value, value, value, 255)
        return out

    return render


def _spec(document: Document, render) -> WindowPreview:
    return WindowPreview(layer_uid=document.layers[0].uid, render=render)


class ManualExecutor:
    """Runs a build and delivers its result only when told, in either order."""

    def __init__(self) -> None:
        self.jobs: list[dict] = []

    def submit(self, build, token, on_done) -> None:
        self.jobs.append({"build": build, "token": token, "on_done": on_done})

    def run(self, index: int) -> None:
        job = self.jobs[index]
        job["outcome"] = preview_worker._run(job["build"], job["token"])

    def deliver(self, index: int) -> None:
        job = self.jobs[index]
        job["on_done"](*job["outcome"])

    def cancel_and_join(self) -> None:
        return None


@pytest.fixture
def canvas(qapp):
    widget = CanvasWidget()
    widget.resize(320, 240)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.set_preview(None)
    widget.hide()
    widget.deleteLater()


def _whole(document: Document) -> Rect:
    return Rect(0, 0, document.size.w, document.size.h)


def _buffer_value(canvas) -> int | None:
    """Red of the built buffer's first pixel, or None with no buffer."""
    buffer = canvas._item._preview_buffer
    if buffer is None:
        return None
    return int((buffer.array[0, 0] >> 16) & 0xFF)


# ----------------------------------------------------------------------
# The cancel token
# ----------------------------------------------------------------------


def test_check_cancelled_is_a_no_op_outside_any_scope():
    assert current_cancel_token() is None
    check_cancelled()


def test_idle_worker_does_not_keep_cancelled_job_buffers(qapp):
    worker = preview_worker.ThreadedPreviewExecutor()
    token = CancelToken()
    buffers = []
    delivered = []

    def build(captured=np.empty((32, 32, 4), np.uint8)):
        buffers.append(weakref.ref(captured))
        staged = np.empty((16, 16, 4), np.float32)
        buffers.append(weakref.ref(staged))
        token.cancel()
        check_cancelled()

    worker.submit(build, token, lambda result, error: delivered.append((result, error)))
    del build
    assert _wait_until(qapp, lambda: delivered and not worker.busy)
    result, error = delivered[0]
    assert result is None and isinstance(error, Cancelled)
    assert all(buf() is None for buf in buffers)


def test_a_cancelled_scope_raises_and_the_scope_does_not_outlive_its_block():
    token = CancelToken()
    token.cancel()
    with cancel_scope(token):
        with pytest.raises(Cancelled):
            check_cancelled()
    assert current_cancel_token() is None
    check_cancelled()


def test_a_scope_on_one_thread_is_invisible_on_another():
    """The GUI thread applying for real must never see a worker's token."""
    token = CancelToken()
    token.cancel()
    seen = []
    with cancel_scope(token):
        other = threading.Thread(target=lambda: seen.append(current_cancel_token()))
        other.start()
        other.join(WAIT)
    assert seen == [None]


# ----------------------------------------------------------------------
# Cancellation stops `tiled` between tiles
# ----------------------------------------------------------------------


def _cancelling_kernel(token: CancelToken, calls: list):
    def kernel(window: np.ndarray, rect: Rect) -> np.ndarray:
        calls.append(rect)
        token.cancel()
        return window.copy()

    return kernel


def test_cancellation_stops_tiled_between_tiles():
    token = CancelToken()
    calls: list = []
    wrapped = tiled(
        _cancelling_kernel(token, calls), radius=1, edge=EdgeBehaviour.CLAMP, tile=8, workers=1
    )
    array = np.zeros((32, 32, 4), dtype=np.uint8)
    with cancel_scope(token), pytest.raises(Cancelled):
        wrapped(array, Rect(0, 0, 32, 32))
    assert len(calls) == 1, "sixteen tiles, and only the first may run"


def test_cancellation_reaches_tiles_running_on_the_pool():
    """The token is read on the caller's thread and handed to the pool: a
    `ContextVar` lookup inside a pool worker would answer None."""
    token = CancelToken()
    calls: list = []
    wrapped = tiled(
        _cancelling_kernel(token, calls), radius=1, edge=EdgeBehaviour.CLAMP, tile=4, workers=4
    )
    array = np.zeros((64, 64, 4), dtype=np.uint8)
    with cancel_scope(token), pytest.raises(Cancelled):
        wrapped(array, Rect(0, 0, 64, 64))
    assert len(calls) < 256
    assert len(calls) <= 4 * 2


def test_tiled_without_a_scope_runs_every_tile():
    calls: list = []
    kernel = _cancelling_kernel(CancelToken(), calls)
    wrapped = tiled(kernel, radius=1, edge=EdgeBehaviour.CLAMP, tile=8, workers=1)
    wrapped(np.zeros((32, 32, 4), dtype=np.uint8), Rect(0, 0, 32, 32))
    assert len(calls) == 16


def test_inpaint_stops_at_the_next_fill_step_once_cancelled():
    token = CancelToken()
    reports: list = []

    class _CancelOnThird:
        def report(self, done, total, note=""):
            reports.append(done)
            if len(reports) == 3:
                token.cancel()

    pixels = np.zeros((24, 24, 4), dtype=np.uint8)
    pixels[..., 0] = np.arange(24, dtype=np.uint8)[None, :] * 10
    pixels[..., 3] = 255
    hole = np.zeros((24, 24), dtype=bool)
    hole[8:16, 8:16] = True
    with cancel_scope(token), pytest.raises(Cancelled):
        inpaint(pixels, hole, ~hole, patch_size=3, progress=_CancelOnThird())
    assert len(reports) == 3


# ----------------------------------------------------------------------
# Staleness and the in-flight picture (hand-driven executor)
# ----------------------------------------------------------------------


def test_a_stale_generation_result_is_never_blitted(canvas):
    """A build that finished before its spec was replaced, delivered after."""
    doc = _rgba_document()
    canvas.set_document(doc)
    executor = ManualExecutor()
    canvas.set_preview_executor(executor)
    item = canvas._item

    canvas.set_preview(_spec(doc, _constant_render(doc, 10)))
    item._preview_image(_whole(doc))
    executor.run(0)
    canvas.set_preview(_spec(doc, _constant_render(doc, 200)))
    item._preview_image(_whole(doc))
    executor.deliver(0)

    assert _buffer_value(canvas) is None
    assert item._preview_key is None

    executor.run(1)
    executor.deliver(1)
    assert _buffer_value(canvas) == 200


def test_the_previous_buffer_is_blitted_while_a_rebuild_is_in_flight(canvas, qapp):
    doc = _rgba_document()
    canvas.set_document(doc)
    executor = ManualExecutor()
    canvas.set_preview_executor(executor)
    item = canvas._item
    rendering: list[bool] = []
    canvas.preview_rendering_changed.connect(rendering.append)

    canvas.set_preview(_spec(doc, _constant_render(doc, 10)))
    assert item._preview_image(_whole(doc)) is None, "nothing built yet"
    executor.run(0)
    executor.deliver(0)
    first = item._preview_buffer

    canvas.set_preview(_spec(doc, _constant_render(doc, 200)))
    shown = item._preview_image(_whole(doc))
    assert shown is not None and item._preview_buffer is first
    assert rendering == [True, False, True]

    executor.run(1)
    executor.deliver(1)
    assert _buffer_value(canvas) == 200
    assert rendering == [True, False, True, False]


def test_a_rect_change_leaves_a_same_spec_build_running(canvas):
    """A Smart Fill spec fills once and crops, so a scroll must not restart it."""
    doc = _rgba_document()
    canvas.set_document(doc)
    executor = ManualExecutor()
    canvas.set_preview_executor(executor)
    item = canvas._item

    canvas.set_preview(_spec(doc, _constant_render(doc, 10)))
    item._preview_image(Rect(0, 0, 8, 8))
    item._preview_image(Rect(8, 8, 8, 8))
    assert not executor.jobs[0]["token"].cancelled

    canvas.set_preview(_spec(doc, _constant_render(doc, 20)))
    assert executor.jobs[0]["token"].cancelled
    assert executor.jobs[1]["token"].cancelled


def test_an_older_window_is_drawn_where_it_was_built_over_the_plain_image(canvas, qapp):
    """While the whole-document rebuild is in flight, the left-half buffer
    stays at its own place and the right half shows the unedited image."""
    from PyQt5.QtGui import QColor, QImage, QPainter

    from daubed.render.viewport import ACTUAL_SIZE_INDEX

    doc = _rgba_document()
    canvas.set_document(doc)
    canvas.set_zoom_index(ACTUAL_SIZE_INDEX)
    qapp.processEvents()

    def render():
        image = QImage(canvas.viewport().size(), QImage.Format_ARGB32_Premultiplied)
        image.fill(0)
        painter = QPainter(image)
        canvas.viewport().render(painter)
        painter.end()
        return image

    plain = render()
    executor = ManualExecutor()
    canvas.set_preview_executor(executor)
    canvas.set_preview(_spec(doc, _constant_render(doc, 90)))
    canvas._item._preview_image(Rect(0, 0, 32, 48))
    executor.run(0)
    executor.deliver(0)

    image = render()
    assert canvas._item._preview_inflight_key is not None, "the paint asked for the whole rect"
    left = canvas.mapFromScene(10.5, 20.5)
    right = canvas.mapFromScene(50.5, 20.5)
    assert QColor(image.pixel(left)).getRgb()[:3] == (90, 90, 90)
    assert QColor(plain.pixel(left)).getRgb()[:3] != (90, 90, 90)
    assert image.pixel(right) == plain.pixel(right)


# ----------------------------------------------------------------------
# A real thread
# ----------------------------------------------------------------------


def test_a_threaded_build_lands_on_the_gui_thread_and_repaints(canvas, qapp):
    doc = _rgba_document()
    canvas.set_document(doc)
    canvas.set_preview_executor(preview_worker.ThreadedPreviewExecutor())
    item = canvas._item
    threads: list = []
    render = _constant_render(doc, 90)

    def recording(rect):
        threads.append(threading.current_thread())
        return render(rect)

    canvas.set_preview(_spec(doc, recording))
    item._preview_image(_whole(doc))
    assert _wait_until(qapp, lambda: item._preview_key is not None)
    assert threads and all(t is not threading.main_thread() for t in threads)
    assert _buffer_value(canvas) == 90
    assert item._preview_inflight_key is None


def test_a_threaded_blur_preview_touches_nothing(canvas, qapp):
    doc = _rgba_document(96, 80)
    doc.selection = Selection.from_rect(Rect(10, 10, 50, 40))
    before_fingerprint = document_fingerprint(doc)
    before_pixels = doc.layers[0].pixels.copy()
    before_revisions = [layer.revision for layer in doc.layers]
    canvas.set_document(doc)
    canvas.set_preview_executor(preview_worker.ThreadedPreviewExecutor())
    item = canvas._item

    canvas.set_preview(preview_for(BlurOperation(), {"radius": 4}, doc))
    item._preview_image(_whole(doc))
    assert _wait_until(qapp, lambda: item._preview_key is not None)
    canvas.set_preview(None)

    assert document_fingerprint(doc) == before_fingerprint
    assert np.array_equal(doc.layers[0].pixels, before_pixels)
    assert [layer.revision for layer in doc.layers] == before_revisions
    assert doc.history.undo_items() == ()


class _HeldRender:
    """A `render` that holds the worker until its token is cancelled or it is
    released, then records when it actually returns."""

    def __init__(self, events: list, *, linger: float = 0.2) -> None:
        self.events = events
        self.linger = linger
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, rect: Rect) -> np.ndarray:
        self.started.set()
        deadline = time.monotonic() + WAIT
        while time.monotonic() < deadline:
            try:
                check_cancelled()
            except Cancelled:
                # Still reading the layer for a moment after the cancel lands.
                time.sleep(self.linger)
                self.events.append("render exited")
                raise
            if self.release.is_set():
                self.events.append("render finished")
                return np.zeros((rect.h, rect.w, 4), dtype=np.uint8)
            time.sleep(0.002)
        self.events.append("render timed out")
        raise AssertionError("the held render was never cancelled")


class _HeldOperation(Operation):
    name = "held"
    title = "Held"
    menu = MENU_EFFECTS
    status_tip = "Holds a preview worker mid-render."
    dialog = "held"

    def __init__(self) -> None:
        super().__init__()
        self.events: list = []

    def options_schema(self):
        return (IntOption("amount", "Amount", 0, 10, 0),)

    def apply(self, document, values):
        self.events.append("apply")
        return False


@pytest.fixture
def window(qapp, prompt):
    win = MainWindow()
    yield win
    win.canvas.set_preview(None)
    prompt.answer = prompts.Decision.DISCARD
    win.close()
    dispose(qapp, win)


def test_clearing_the_preview_joins_the_worker_before_apply_runs(window, qapp, monkeypatch):
    from daubed.ui import custom_dialogs

    doc = _rgba_document()
    window._document = doc
    window.canvas.set_document(doc)
    window.canvas.set_preview_executor(preview_worker.ThreadedPreviewExecutor())
    operation = _HeldOperation()
    window._operations["held"] = operation
    held = _HeldRender(operation.events)

    class _HoldingDialog:
        def __init__(self, operation, document=None, parent=None, *, preview=None):
            self.preview = preview

        def exec_(self) -> int:
            self.preview(_spec(doc, held))
            window.canvas._item._preview_image(_whole(doc))
            assert held.started.wait(WAIT), "the worker never picked the build up"
            return QDialog.Accepted

        def values(self) -> dict:
            return {"amount": 1}

    monkeypatch.setitem(custom_dialogs.CUSTOM_DIALOGS, "held", _HoldingDialog)

    window.run_operation("held")

    assert operation.events == ["render exited", "apply"]


def test_the_status_bar_says_so_while_a_preview_renders(window, qapp):
    doc = _rgba_document()
    window._document = doc
    window.canvas.set_document(doc)
    window.canvas.set_preview_executor(preview_worker.ThreadedPreviewExecutor())
    events: list = []
    held = _HeldRender(events)
    item = window.canvas._item

    window.canvas.set_preview(_spec(doc, held))
    item._preview_image(_whole(doc))
    assert window.status_message == PREVIEW_RENDERING_MESSAGE
    assert held.started.wait(WAIT)

    held.release.set()
    assert _wait_until(qapp, lambda: item._preview_key is not None)
    assert events == ["render finished"]
    assert window.status_message == ""


def test_a_delivery_queued_behind_the_next_request_keeps_its_own_callback(qapp):
    """The worker takes request B while A's delivery still waits in the
    event queue; A's result must reach A's callback, not B's."""
    executor = preview_worker.ThreadedPreviewExecutor()
    delivered: list = []
    held = threading.Event()
    b_started = threading.Event()

    def build_b():
        b_started.set()
        assert held.wait(WAIT), "build B was never released"
        return "b"

    executor.submit(lambda: "a", CancelToken(), lambda r, e: delivered.append(("A", r, e)))
    deadline = time.monotonic() + WAIT
    while executor.busy and time.monotonic() < deadline:
        time.sleep(0.002)
    assert not executor.busy, "build A never finished"
    executor.submit(build_b, CancelToken(), lambda r, e: delivered.append(("B", r, e)))
    assert b_started.wait(WAIT), "the worker never took request B"
    assert delivered == [], "nothing is delivered until the GUI thread runs events"

    qapp.processEvents()
    assert delivered == [("A", "a", None)]

    held.set()
    assert _wait_until(qapp, lambda: len(delivered) == 2)
    assert delivered == [("A", "a", None), ("B", "b", None)]


# ----------------------------------------------------------------------
# The message "Rendering preview" covered comes back when the build lands
# Control: reverted by clearing the bar on landing instead of restoring;
# the permanent and the timed cases go red.
# ----------------------------------------------------------------------


@pytest.fixture
def status_clock(monkeypatch):
    from daubed.ui import main_window

    now = [100.0]
    monkeypatch.setattr(main_window, "_status_clock", lambda: now[0])
    return now


@pytest.fixture
def shown(window, monkeypatch):
    """Every `(text, timeout)` the window hands the bar from here on."""
    calls: list = []
    original = window._show_status_message

    def recording(text, timeout=0):
        calls.append((text, timeout))
        original(text, timeout)

    monkeypatch.setattr(window, "_show_status_message", recording)
    return calls


def test_a_permanent_message_comes_back_permanently(window, status_clock, shown):
    window._show_status_message("Opened sprite.png")
    window._on_preview_rendering(True)
    assert window.status_message == PREVIEW_RENDERING_MESSAGE
    status_clock[0] += 30.0
    window._on_preview_rendering(False)
    assert window.status_message == "Opened sprite.png"
    assert shown[-1] == ("Opened sprite.png", 0)


def test_a_timed_message_comes_back_with_the_time_it_had_left(window, status_clock, shown):
    window._show_status_message("Saved sprite.png", 4000)
    status_clock[0] += 1.0
    window._on_preview_rendering(True)
    status_clock[0] += 1.5
    window._on_preview_rendering(False)
    assert window.status_message == "Saved sprite.png"
    assert shown[-1] == ("Saved sprite.png", 1500)


def test_a_message_that_expired_while_covered_stays_gone(window, status_clock, shown):
    window._show_status_message("Saved sprite.png", 4000)
    window._on_preview_rendering(True)
    status_clock[0] += 5.0
    window._on_preview_rendering(False)
    assert window.status_message == ""
    assert shown[-1] == (PREVIEW_RENDERING_MESSAGE, 0)


def test_a_message_shown_during_the_build_is_left_alone(window, status_clock):
    window._show_status_message("Opened sprite.png")
    window._on_preview_rendering(True)
    window._show_status_message("Copied 12x8 pixels", 4000)
    window._on_preview_rendering(False)
    assert window.status_message == "Copied 12x8 pixels"


def test_a_stepped_render_still_stops_between_tiles():
    token = CancelToken()
    calls: list = []

    def kernel(window: np.ndarray, rect: Rect, step: int) -> np.ndarray:
        calls.append(rect)
        token.cancel()
        return window.copy()

    wrapped = tiled(kernel, radius=0, edge=EdgeBehaviour.CLAMP, tile=8, workers=1)
    array = np.zeros((32, 32, 4), dtype=np.uint8)
    with cancel_scope(token), pytest.raises(Cancelled):
        wrapped(array, Rect(0, 0, 320, 320), 10)
    assert calls == [Rect(0, 0, 80, 80)]


@pytest.mark.parametrize("operation", [AddNoiseOperation, CloudsOperation, CrystallizeOperation])
def test_a_stepped_operation_preview_can_be_cancelled(operation):
    """A worker's cancellation token reaches the operation's stepped renderer."""
    document = _rgba_document()
    token = CancelToken()
    token.cancel()
    render = preview_for(operation(), {}, document).render
    with cancel_scope(token), pytest.raises(Cancelled):
        render(_whole(document), step=2)
