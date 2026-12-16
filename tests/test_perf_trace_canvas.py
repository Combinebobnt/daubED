"""The perf trace's canvas, compositor and stroke-tool hooks, through a real
`CanvasWidget` offscreen.

Every press is released (or its stroke cancelled), and recording is turned
on only once the setup has painted, so the first composite of a fresh
document is not what a test reads unless it asks for it.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QFocusEvent, QImage, QMouseEvent, QPainter

from daubed import perf_trace
from daubed.core.document import Document
from daubed.core.document_set import DocumentSet, OpenDocument
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.render.compositor import PERF_OWN, DocumentCompositor
from daubed.tools.base import Tool, ToolContext
from daubed.tools.brush import BrushTool
from daubed.ui.canvas_widget import CanvasWidget
from daubed.ui.document_strip import DocumentStrip

VIEWPORT = (400, 300)


def _doc(w: int = 64, h: int = 48) -> Document:
    entries = np.array([[0, 0, 0, 0], [255, 0, 0, 255], [0, 0, 255, 255]], dtype=np.uint8)
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((h, w), 1, dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=3),
    )


@pytest.fixture(autouse=True)
def quiet_trace(monkeypatch):
    perf_trace.reset()
    monkeypatch.setattr(perf_trace, "_idle_scheduler", None)
    monkeypatch.setattr(perf_trace, "_platform_text", lambda: "")
    yield
    perf_trace.enable(False)


@pytest.fixture
def canvas(qapp):
    widget = CanvasWidget()
    widget.resize(*VIEWPORT)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.hide()
    widget.deleteLater()


def _open(canvas, doc: Document, tool=None) -> None:
    canvas.set_document(doc)
    canvas.set_context_factory(
        lambda: ToolContext(document=doc, palette_index=2, invalidate=canvas.invalidate)
    )
    canvas.set_tool(tool if tool is not None else BrushTool())


def _render(canvas) -> None:
    """One whole viewport paint, through `CanvasWidget.paintEvent`."""
    image = QImage(
        canvas.viewport().width(), canvas.viewport().height(),
        QImage.Format_ARGB32_Premultiplied,
    )
    image.fill(0)
    painter = QPainter(image)
    canvas.viewport().render(painter)
    painter.end()


def _send(canvas, kind, pos: QPoint, button=Qt.NoButton, buttons=Qt.NoButton) -> None:
    event = QMouseEvent(kind, QPointF(pos), button, buttons, Qt.NoModifier)
    {
        QEvent.MouseButtonPress: canvas.mousePressEvent,
        QEvent.MouseMove: canvas.mouseMoveEvent,
        QEvent.MouseButtonRelease: canvas.mouseReleaseEvent,
    }[kind](event)


def _at(canvas, x: float, y: float) -> QPoint:
    return canvas.mapFromScene(QPointF(x + 0.5, y + 0.5))


def _press_and_move(canvas, moves: int) -> None:
    _send(canvas, QEvent.MouseButtonPress, _at(canvas, 10, 10), Qt.LeftButton, Qt.LeftButton)
    for step in range(1, moves + 1):
        _send(canvas, QEvent.MouseMove, _at(canvas, 10 + 2 * step, 10), buttons=Qt.LeftButton)


def _release(canvas, moves: int) -> None:
    _send(canvas, QEvent.MouseButtonRelease, _at(canvas, 10 + 2 * moves, 10), Qt.LeftButton)


def _entries(prefix: str) -> list[str]:
    return [text for _stamp, text in perf_trace.entries() if text.startswith(prefix)]


def _drag(canvas, moves: int = 5) -> None:
    _press_and_move(canvas, moves)
    _release(canvas, moves)


# ----------------------------------------------------------------------
# drags
# ----------------------------------------------------------------------


def test_a_brush_drag_writes_one_drag_line_with_a_step_per_move(canvas):
    _open(canvas, _doc())
    perf_trace.enable(True)
    _drag(canvas, 5)
    (line,) = _entries("perf drag")
    head, phases = line.splitlines()[:2]
    assert head.startswith("perf drag brush: 5 steps"), head
    assert ", brush " in head
    names = phases.removeprefix("  | ").split()[::2]
    assert "tool" in names
    # Stamps and the invalidate are splits of the tool phase, not phases.
    assert "tool.stamp" in names and "tool.invalidate" in names
    assert "invalidate" not in names
    assert "input: moves 5" in line


@pytest.mark.parametrize("ending", ["cancel", "focus loss"])
def test_a_drag_ended_without_a_release_still_writes_its_line(canvas, ending):
    _open(canvas, _doc())
    perf_trace.enable(True)
    _press_and_move(canvas, 2)
    if ending == "cancel":
        assert canvas.cancel_stroke()
    else:
        canvas.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    (line,) = _entries("perf drag")
    assert line.startswith("perf drag brush: 2 steps"), line
    # No drag left open: a following op is a line of its own, not a phase.
    canvas.zoom_in()
    perf_trace.flush_pending_op()
    assert len(_entries("perf op zoom")) == 1
    assert len(_entries("perf drag")) == 1


@pytest.mark.parametrize("for_step_back", [False, True])
def test_a_cancels_tool_work_is_on_the_drag_line(canvas, for_step_back):
    """The brush's cancel puts its pixels back and invalidates them: that is
    the stroke's work, so the drag ends after it, not before."""
    _open(canvas, _doc())
    perf_trace.enable(True)
    _press_and_move(canvas, 2)
    assert canvas.cancel_stroke(for_step_back=for_step_back)
    (line,) = _entries("perf drag")
    ends = [part for part in line.splitlines() if part.startswith("  | end:")]
    assert len(ends) == 1, line
    names = ends[0].removeprefix("  | end: ").split()[::2]
    assert "tool" in names and "tool.invalidate" in names, line
    assert not perf_trace._drag_active


def test_recording_off_leaves_the_ring_empty_after_the_same_drag(canvas):
    _open(canvas, _doc())
    _drag(canvas, 5)
    _render(canvas)
    canvas.zoom_in()
    perf_trace.flush_pending_op()
    assert perf_trace.entries() == []


# ----------------------------------------------------------------------
# repaints
# ----------------------------------------------------------------------


def _view_line() -> str:
    perf_trace.flush_idle(force=True)
    (line,) = _entries("perf view")
    return line


def test_a_paint_at_one_to_one_splits_into_composite_and_blit(canvas):
    _open(canvas, _doc())
    canvas.zoom_actual()
    _render(canvas)
    perf_trace.enable(True)
    _render(canvas)
    line = _view_line()
    assert "repaint: 1 calls" in line
    assert "viewport paint: 1 events" in line
    for name in ("checkerboard", "composite", "blit", "selection", "overlays"):
        assert f"; {name} " in line or f"[{name} " in line, (name, line)
    assert "minified" not in line


def test_a_paint_below_one_to_one_nests_the_composite_in_minified(canvas):
    _open(canvas, _doc(1024, 1024))
    assert canvas.scale < 1.0
    _render(canvas)
    perf_trace.enable(True)
    _render(canvas)
    paint = perf_trace._paint
    assert "minified.composite" in paint.phases
    assert "composite" not in paint.phases
    # Only the outermost phases count toward `other`, so it stays non-negative
    # without the clamp: the nested composite is not counted twice.
    assert paint.top_ms <= sum(paint.repaints)
    assert "minified.composite" in _view_line()


def test_each_repaint_counts_under_its_cause(canvas):
    _open(canvas, _doc())
    _render(canvas)
    perf_trace.enable(True)
    canvas.invalidate(Rect(0, 0, 2, 2))
    _render(canvas)
    canvas._step_ants()
    _render(canvas)
    _render(canvas)
    assert "cause ants 1, edit 1, other 1" in _view_line()


# ----------------------------------------------------------------------
# composites
# ----------------------------------------------------------------------


class _OnePixelTool(Tool):
    """Writes one pixel per press, acknowledging the layer before or after
    the touch."""

    name = "one-pixel"

    def __init__(self, acknowledge_first: bool) -> None:
        super().__init__()
        self.acknowledge_first = acknowledge_first

    def on_press(self, ctx, x, y, modifiers=0) -> None:
        layer = ctx.document.layers[0]
        layer.pixels[y, x] = 2
        rect = Rect(x, y, 1, 1)
        if self.acknowledge_first:
            ctx.invalidate(rect, layer)
            layer.touch()
        else:
            layer.touch()
            ctx.invalidate(rect, layer)


def _click_and_paint(canvas) -> None:
    pos = _at(canvas, 5, 5)
    _send(canvas, QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
    _send(canvas, QEvent.MouseButtonRelease, pos, Qt.LeftButton)
    _render(canvas)


@pytest.mark.parametrize(
    ("acknowledge_first", "kind"),
    [(False, "narrow 1 (1x1)"), (True, "full-unacknowledged 1 (64x48)")],
)
def test_the_composite_says_whether_the_narrow_rect_held(canvas, acknowledge_first, kind):
    _open(canvas, _doc(), _OnePixelTool(acknowledge_first))
    _render(canvas)
    perf_trace.enable(True)
    _click_and_paint(canvas)
    assert f"composite: {kind}" in _view_line()


def test_a_whole_canvas_invalidate_after_an_edit_is_full_not_unacknowledged(canvas):
    """An undo's shape: pixels change with no acknowledgement, so the
    fingerprint fallback fires, but what was asked for was already the whole
    document."""
    doc = _doc()
    _open(canvas, doc)
    _render(canvas)
    perf_trace.enable(True)
    layer = doc.layers[0]
    layer.pixels[5, 5] = 2
    layer.touch()
    canvas.invalidate()
    _render(canvas)
    line = _view_line()
    assert "composite: full 1 (64x48)" in line
    assert "unacknowledged" not in line


def test_the_first_composite_of_a_document_is_full_initial(canvas):
    perf_trace.enable(True)
    _open(canvas, _doc())
    _render(canvas)
    assert "composite: full-initial 1 (64x48)" in _view_line()


def test_the_strips_composite_of_the_canvas_compositor_reports_as_strip(qapp):
    document = _doc()
    compositor = DocumentCompositor(document)
    compositor.perf_owner = PERF_OWN
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    strip = DocumentStrip()
    perf_trace.enable(True)
    strip.refresh(docset, compositor, False)
    assert compositor.perf_owner == PERF_OWN
    assert "composite: strip 1 (64x48)" in _view_line()
    strip.deleteLater()


def test_an_opacity_tick_through_the_split_cache_reports_split(qapp, monkeypatch):
    from daubed.core.history import commands
    from daubed.render import compositor as module

    # Bands of 4 rows and no single-call shortcut, so a small canvas splits.
    monkeypatch.setattr(module, "BAND_PIXELS", 4 * 48)
    monkeypatch.setattr(module, "SINGLE_CALL_BANDS", 1)
    rng = np.random.default_rng(3)
    layers = []
    for index in range(3):
        px = rng.integers(0, 256, size=(40, 48, 4), dtype=np.uint8)
        px[:, :, 3] = 255 if index == 0 else np.maximum(px[:, :, 3], 20)
        layers.append(Layer(pixels=px))
    doc = Document(size=Size(48, 40), kind=PixelKind.RGBA8, layers=layers)
    compositor = DocumentCompositor(doc)
    compositor.perf_owner = PERF_OWN
    compositor.composite()
    perf_trace.enable(True)
    for opacity in (0.8, 0.6):
        assert commands.set_layer_field(doc, 1, "opacity", opacity)
        compositor.invalidate(field_change=doc.layers[1])
        compositor.composite()
    assert compositor.split_cache_nbytes > 0
    assert "composite: split 2 (0.00 Mpx, 20 bands)" in _view_line()


def test_an_untagged_compositor_reports_nothing(qapp):
    perf_trace.enable(True)
    DocumentCompositor(_doc()).composite()
    perf_trace.flush_idle(force=True)
    assert perf_trace.entries() == []


# ----------------------------------------------------------------------
# ops own the paint that shows them
# ----------------------------------------------------------------------


def test_a_zoom_prints_the_paint_that_follows_it(canvas):
    _open(canvas, _doc())
    _render(canvas)
    perf_trace.enable(True)
    canvas.zoom_in()
    _render(canvas)
    perf_trace.flush_pending_op()
    (line,) = _entries("perf op zoom")
    assert "then paint" in line
    assert "then paint none" not in line
    assert _entries("perf view") == []
