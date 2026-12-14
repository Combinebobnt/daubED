"""The canvas's optional image-pixel rulers: the space they take, where their
ticks land against what the viewport paints, when they repaint, and the
hovered-pixel marker. The tick maths alone is `test_ruler_ticks.py`'s."""

from __future__ import annotations

import pytest
from PyQt5.QtCore import QEvent, QObject, QPoint, QPointF, QRect, Qt
from PyQt5.QtGui import QPalette
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed.core.geometry import Size
from daubed.render.viewport import FRACTIONAL_STEPS, PIXEL_ASPECT_TALL, ZOOM_STEPS
from daubed.ui.canvas_rulers import MINOR_TICK_LENGTH, ruler_thickness
from daubed.ui.canvas_widget import PIXEL_GRID_MIN_SCALE, CanvasWidget
from tests.test_canvas_widget import (
    _footprint_canvas,
    _uninstall,
    make_doc,
    render_to_image,
    tile_both,
)

VIEWPORT = (480, 360)


@pytest.fixture
def canvas(qapp):
    widget = CanvasWidget()
    widget.resize(*VIEWPORT)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.hide()
    widget.deleteLater()


class PaintCounter(QObject):
    """Counts the paint events a widget is actually delivered, which is what a
    repaint trigger is for: `grab()` always paints fresh, so it cannot tell a
    ruler that was asked to repaint from one that was not."""

    def __init__(self, widget) -> None:
        super().__init__()
        self.count = 0
        widget.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt's name
        if event.type() == QEvent.Paint:
            self.count += 1
        return False


def _settled_counter(widget, qapp) -> PaintCounter:
    """A counter started after any paint already queued has landed: one from
    showing the rulers can arrive an event-loop pass late, and would otherwise
    be counted as the repaint under test."""
    counter = PaintCounter(widget)
    qapp.processEvents()
    counter.count = 0
    return counter


def _set_scale(canvas, qapp, scale: float) -> None:
    canvas._ladder.set_index(ZOOM_STEPS.index(scale))
    canvas._apply_scale()
    qapp.processEvents()


def _rgb(widget, role) -> int:
    return widget.palette().color(role).rgb()


def _major_row(ruler) -> int:
    """A depth that crosses major ticks only: below every label, above the
    minor ticks and the inner edge."""
    depth = ruler.height() if ruler.orientation == Qt.Horizontal else ruler.width()
    return depth - MINOR_TICK_LENGTH - 2


def _along(image, orientation, depth: int) -> list[int]:
    """One line of `image`'s pixels, across the ruler's length at `depth`."""
    if orientation == Qt.Horizontal:
        return [image.pixel(x, depth) & 0xFFFFFF for x in range(image.width())]
    return [image.pixel(depth, y) & 0xFFFFFF for y in range(image.height())]


def _major_ticks(ruler) -> list[int]:
    """Where a major tick's ink lands along `ruler`, in its own pixels."""
    line = _along(ruler.grab().toImage(), ruler.orientation, _major_row(ruler))
    ink = _rgb(ruler, QPalette.WindowText) & 0xFFFFFF
    return [i for i, value in enumerate(line) if value == ink]


# ----------------------------------------------------------------------
# Space
# ----------------------------------------------------------------------


def test_rulers_start_hidden_and_cost_no_space(canvas):
    """Disabled costs nothing: the viewport is the whole view less the
    scrollbars, as it was before rulers existed."""
    assert canvas.rulers_enabled is False
    margins = canvas.viewportMargins()
    assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (0, 0, 0, 0)
    full = canvas.rect().adjusted(
        0, 0, -canvas.verticalScrollBar().width(), -canvas.horizontalScrollBar().height()
    )
    assert canvas.viewport().geometry() == full
    assert not canvas._ruler_h.isVisible() and not canvas._ruler_v.isVisible()


def test_enabling_takes_one_thickness_from_the_top_and_left_and_disabling_returns_it(
    canvas, qapp
):
    canvas.set_document(make_doc())
    before = canvas.viewport().geometry()
    canvas.set_rulers_enabled(True)
    qapp.processEvents()
    depth = ruler_thickness(canvas.font())
    margins = canvas.viewportMargins()
    assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (
        depth, depth, 0, 0
    )
    port = canvas.viewport().geometry()
    assert port == before.adjusted(depth, depth, 0, 0)
    assert canvas._ruler_h.geometry() == QRect(port.left(), 0, port.width(), depth)
    assert canvas._ruler_v.geometry() == QRect(0, port.top(), depth, port.height())
    assert canvas._ruler_h.isVisible() and canvas._ruler_v.isVisible()

    canvas.set_rulers_enabled(False)
    qapp.processEvents()
    margins = canvas.viewportMargins()
    assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (0, 0, 0, 0)
    assert canvas.viewport().geometry() == before
    assert not canvas._ruler_h.isVisible() and not canvas._ruler_v.isVisible()


def test_a_font_change_resizes_the_rulers_with_it(canvas, qapp):
    """A theme can change the widget font, and the ruler's depth is the
    font's height plus padding."""
    canvas.set_document(make_doc())
    canvas.set_rulers_enabled(True)
    qapp.processEvents()
    before = canvas.viewportMargins().top()
    font = canvas.font()
    font.setPointSizeF(font.pointSizeF() * 2)
    canvas.setFont(font)
    qapp.processEvents()
    depth = ruler_thickness(canvas.font())
    assert depth > before
    assert (canvas.viewportMargins().left(), canvas.viewportMargins().top()) == (depth, depth)
    assert canvas._ruler_h.height() == depth and canvas._ruler_v.width() == depth


def test_toggling_keeps_the_zoom_and_only_clamps_the_scroll(canvas, qapp):
    """Never a refit or a recentre: the scroll moves only as far as the new
    range forces it to."""
    canvas.set_document(make_doc(w=400, h=300))
    canvas.set_zoom_index(canvas.zoom_index + 3)
    hbar, vbar = canvas.horizontalScrollBar(), canvas.verticalScrollBar()
    hbar.setValue(hbar.minimum() + 37)
    vbar.setValue(vbar.maximum() - 11)
    qapp.processEvents()
    for enabled in (True, False, True):
        index = canvas.zoom_index
        h_before, v_before = hbar.value(), vbar.value()
        canvas.set_rulers_enabled(enabled)
        qapp.processEvents()
        assert canvas.zoom_index == index
        assert hbar.value() == max(hbar.minimum(), min(h_before, hbar.maximum()))
        assert vbar.value() == max(vbar.minimum(), min(v_before, vbar.maximum()))


# ----------------------------------------------------------------------
# Alignment
# ----------------------------------------------------------------------


def _grid_lines(canvas, qapp, orientation) -> set[int]:
    """Where the pixel grid's ink lands across the viewport, one line through
    the middle of a pixel cell so no grid line along it is in the way."""
    canvas.set_grid_enabled(False)
    qapp.processEvents()
    plain = render_to_image(canvas)
    canvas.set_grid_enabled(True)
    qapp.processEvents()
    ruled = render_to_image(canvas)
    across = canvas._ruler_v if orientation == Qt.Horizontal else canvas._ruler_h
    middle = (canvas.viewport().height() if orientation == Qt.Horizontal
              else canvas.viewport().width()) // 2
    # The centre of whichever image pixel straddles the middle of the view.
    pixel = int((middle - across.position_of(0)) // canvas.scale)
    cell = int(across.position_of(pixel) + canvas.scale / 2)
    return {
        i
        for i, (a, b) in enumerate(
            zip(_along(plain, orientation, cell), _along(ruled, orientation, cell))
        )
        if a != b
    }


def _image_span(ruler, extent: int) -> range:
    return range(int(ruler.position_of(0)) + 1, int(ruler.position_of(extent)) - 1)


@pytest.mark.parametrize(
    "scale", [s for s in ZOOM_STEPS if s >= PIXEL_GRID_MIN_SCALE and s == int(s)]
)
def test_every_major_tick_lands_on_its_pixel_grid_line(canvas, qapp, scale):
    """At every step the grid draws at, both rulers, at two pan positions one
    an odd number of pixels from the other."""
    canvas.set_document(make_doc(w=400, h=300))
    canvas.set_rulers_enabled(True)
    _set_scale(canvas, qapp, scale)
    canvas.centerOn(200.0, 150.0)
    hbar, vbar = canvas.horizontalScrollBar(), canvas.verticalScrollBar()
    for nudge in (0, 3):
        hbar.setValue(hbar.value() + nudge)
        vbar.setValue(vbar.value() + nudge)
        qapp.processEvents()
        for ruler, extent in ((canvas._ruler_h, 400), (canvas._ruler_v, 300)):
            grid = _grid_lines(canvas, qapp, ruler.orientation)
            span = _image_span(ruler, extent)
            ticks = [t for t in _major_ticks(ruler) if t in span]
            assert ticks, (scale, nudge, ruler.orientation)
            assert set(ticks) <= grid, (scale, nudge, ruler.orientation, ticks, sorted(grid))


#: Where the drawn-boundary check runs: every step from 1:1 up where image
#: pixels do not map onto whole screen pixels, plus 1:1 itself, exactly; and
#: 2/3 within a device pixel, since below 1:1 the image is drawn through a
#: scaled-down copy and its one-pixel stripes do not resolve exactly there.
DRAWN_BOUNDARY_TOLERANCE = {
    **{scale: 0 for scale in FRACTIONAL_STEPS if scale >= 1.0},
    1.0: 0,
    2 / 3: 1,
}


def drawn_boundary_misses(canvas, scale: float) -> tuple[float, int, list]:
    """Along a striped image under nearest-neighbour at `scale`, every major
    tick on the top ruler against the nearest column where the stripe colour
    changes, in device pixels. Returns `(dpr, ticks measured, [(tick column,
    distance to the nearest change)])`.

    Shared with the dpr 2 run, which calls it in a child process, so it builds
    everything it needs on `canvas` and touches no fixture.
    """
    app = QApplication.instance()
    canvas.set_zoom_interpolation("nearest")
    canvas.set_document(make_doc(w=400, h=40, stripe=True, axis="v"))
    canvas.set_rulers_enabled(True)
    canvas._ladder.set_index(ZOOM_STEPS.index(scale))
    canvas._apply_scale()
    canvas.centerOn(200.0, 20.0)
    hbar = canvas.horizontalScrollBar()
    # An odd nudge, so the boundaries do not all sit on even columns.
    hbar.setValue(hbar.value() + 3)
    app.processEvents()
    port = canvas.viewport().grab().toImage()
    dpr = port.devicePixelRatio()
    row = int(canvas.viewportTransform().map(QPointF(0.0, 20.0)).y() * dpr)
    line = [port.pixel(x, row) & 0xFFFFFF for x in range(port.width())]
    changes = [x for x in range(1, len(line)) if line[x] != line[x - 1]]
    ruler = canvas._ruler_h
    image = ruler.grab().toImage()
    depth = int(_major_row(ruler) * dpr)
    ink = _rgb(ruler, QPalette.WindowText) & 0xFFFFFF
    inked = {x for x in range(image.width()) if image.pixel(x, depth) & 0xFFFFFF == ink}
    ticks = [x for x in sorted(inked) if x - 1 not in inked and changes[0] < x < changes[-1]]
    misses = []
    for tick in ticks:
        distance = min(abs(tick - change) for change in changes)
        if distance:
            misses.append((tick, distance))
    return dpr, len(ticks), misses


@pytest.mark.parametrize("scale", sorted(DRAWN_BOUNDARY_TOLERANCE))
def test_major_ticks_land_on_the_drawn_pixel_boundaries(canvas, qapp, scale):
    """The image is placed by rounding each boundary half-up to a device
    pixel, so the ticks must round the same way, not take the float column
    or `mapFromScene`'s whole logical pixel."""
    dpr, measured, misses = drawn_boundary_misses(canvas, scale)
    assert dpr == 1.0
    assert measured
    tolerance = DRAWN_BOUNDARY_TOLERANCE[scale]
    assert [miss for miss in misses if miss[1] > tolerance] == []


#: Run in a child process, since devicePixelRatio is fixed for the life of
#: the suite's own `QApplication`.
DPR2_SOURCE = """
import json, sys
from PyQt5.QtWidgets import QApplication
app = QApplication(sys.argv[:1])
from daubed.ui.canvas_widget import CanvasWidget
from tests.test_canvas_rulers import VIEWPORT, drawn_boundary_misses
canvas = CanvasWidget()
canvas.resize(*VIEWPORT)
canvas.show()
app.processEvents()
print(json.dumps([drawn_boundary_misses(canvas, float(s)) for s in sys.argv[1:]]))
"""


def test_major_ticks_land_on_the_drawn_pixel_boundaries_at_dpr_2(tmp_path):
    """The same check at devicePixelRatio 2, where a whole logical pixel is
    two device pixels and `mapFromScene`'s rounding misses by one."""
    import json
    import os
    import subprocess
    from pathlib import Path

    from tests import isolated_child

    # Not 2/3: at dpr 2 the scaled-down copy aliases one-pixel stripes into
    # four-device-pixel bands, so its colour changes stop marking boundaries.
    scales = [scale for scale in sorted(DRAWN_BOUNDARY_TOLERANCE) if scale >= 1.0]
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        QT_SCALE_FACTOR="2",
        XDG_CONFIG_HOME=str(tmp_path / "config"),
        DAUBED_CRASH_DIR=str(tmp_path / "crashes"),
        DAUBED_TEST_FILE_OPEN_QUEUE="",
    )
    done = subprocess.run(
        isolated_child.python_argv(env, "-c", DPR2_SOURCE, *(repr(s) for s in scales)),
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    failed = {}
    for scale, (dpr, measured, misses) in zip(scales, json.loads(done.stdout)):
        assert dpr == 2.0
        assert measured, scale
        wide = [miss for miss in misses if miss[1] > DRAWN_BOUNDARY_TOLERANCE[scale]]
        if wide:
            failed[scale] = wide
    assert failed == {}


# ----------------------------------------------------------------------
# Repaints
# ----------------------------------------------------------------------


def test_a_pan_repaints_the_rulers_with_their_ticks_moved(canvas, qapp):
    canvas.set_document(make_doc(w=400, h=300))
    canvas.set_rulers_enabled(True)
    _set_scale(canvas, qapp, 8.0)
    canvas.centerOn(200.0, 150.0)
    qapp.processEvents()
    length = canvas._ruler_h.width()
    before = {t - 13 for t in _major_ticks(canvas._ruler_h) if 13 <= t}
    counter = _settled_counter(canvas._ruler_h, qapp)
    hbar = canvas.horizontalScrollBar()
    hbar.setValue(hbar.value() + 13)
    qapp.processEvents()
    assert counter.count >= 1
    after = {t for t in _major_ticks(canvas._ruler_h) if t < length - 13}
    assert after and after == {t for t in before if t < length - 13}


def test_the_left_ruler_follows_the_tall_view(canvas, qapp):
    """At 4x tall an image row is 4.8 device pixels, so row 100's tick sits
    480 below the image's top edge, worked out here by hand from the scroll
    rather than read back through the view's own mapping."""
    canvas.set_document(make_doc(w=400, h=300))
    canvas.set_rulers_enabled(True)
    canvas.set_pixel_aspect(PIXEL_ASPECT_TALL)
    _set_scale(canvas, qapp, 4.0)
    canvas.centerOn(200.0, 100.0)
    qapp.processEvents()
    # With no anchor indent, scene y=0 sits at minus the scroll value.
    top = -canvas.verticalScrollBar().value()
    expected = top + 480
    assert 0 <= expected < canvas._ruler_v.height()
    ticks = _major_ticks(canvas._ruler_v)
    assert expected in ticks
    # 480 is also row 120 of a square 4x view, a major tick there too, so the
    # square view's row 100 (400 down, no boundary when tall) has to be absent.
    assert top + 400 not in ticks


def test_switching_documents_repaints_the_in_image_span(canvas, qapp):
    big, small = make_doc(w=200, h=150), make_doc(w=40, h=30)
    canvas.set_document(big)
    canvas.set_rulers_enabled(True)
    qapp.processEvents()
    counter = _settled_counter(canvas._ruler_h, qapp)
    canvas.set_document(small)
    qapp.processEvents()
    assert counter.count >= 1
    _assert_base_span(canvas._ruler_h, 40)


def test_closing_the_document_leaves_empty_rulers(canvas, qapp):
    """Empty bands rather than hidden rulers, so opening the next image does
    not shift the viewport."""
    canvas.set_document(make_doc())
    canvas.set_rulers_enabled(True)
    qapp.processEvents()
    port = canvas.viewport().geometry()
    counter = _settled_counter(canvas._ruler_h, qapp)
    canvas.set_document(None)
    qapp.processEvents()
    assert counter.count >= 1
    assert canvas.viewport().geometry() == port
    assert _major_ticks(canvas._ruler_h) == []
    line = _along(canvas._ruler_h.grab().toImage(), Qt.Horizontal, 2)
    assert set(line) == {_rgb(canvas._ruler_h, QPalette.Window) & 0xFFFFFF}


def _assert_base_span(ruler, extent: int) -> None:
    """The in-image shade covers exactly the image's span along `ruler`."""
    line = _along(ruler.grab().toImage(), ruler.orientation, 2)
    base = _rgb(ruler, QPalette.Base) & 0xFFFFFF
    window = _rgb(ruler, QPalette.Window) & 0xFFFFFF
    start, end = ruler.position_of(0), ruler.position_of(extent)
    inside = [line[i] for i in range(len(line)) if start + 1 < i < end - 1]
    outside = [line[i] for i in range(len(line)) if i < start - 1 or i > end + 1]
    assert inside and base in inside
    assert window not in inside
    assert base not in outside


def test_a_crop_moves_the_in_image_span_without_any_other_event(canvas, qapp):
    """`sync_document_size`, the path a crop or its undo takes."""
    from daubed.core.geom_ops import cropped
    from daubed.core.geometry import Rect
    from daubed.core.history.commands import apply_geometry

    doc = make_doc(w=200, h=150)
    canvas.set_document(doc)
    canvas.set_rulers_enabled(True)
    qapp.processEvents()
    counter = _settled_counter(canvas._ruler_h, qapp)
    apply_geometry(doc, cropped(doc, Rect(10, 10, 50, 40)), description="Crop")
    assert doc.size == Size(50, 40)
    canvas.sync_document_size()
    qapp.processEvents()
    assert counter.count >= 1
    _assert_base_span(canvas._ruler_h, 50)


def test_tile_copies_count_through_the_ruler_and_shade_only_the_image(
    canvas, qapp
):
    canvas.set_document(make_doc(w=64, h=48))
    canvas.set_rulers_enabled(True)
    tile_both(canvas)
    qapp.processEvents()
    ruler = canvas._ruler_h
    assert ruler.position_of(-64) >= 0, "the left copy must be in view"
    _assert_base_span(ruler, 64)
    left_of_image = [t for t in _major_ticks(ruler) if t < ruler.position_of(0) - 1]
    assert left_of_image, "ticks over the left copy"


# ----------------------------------------------------------------------
# Hover
# ----------------------------------------------------------------------


def test_the_hover_marker_follows_the_pointer_and_clears_off_the_viewport(
    canvas, qapp
):
    """Onto pixel (5, 7), then up onto the top ruler: moving there stays
    inside the view, so only the viewport's own leave can clear the marker,
    the brush outline and the readout."""
    _footprint_canvas(canvas, size=3)
    canvas.set_rulers_enabled(True)
    _set_scale(canvas, qapp, 16.0)
    canvas.centerOn(8.0, 8.0)
    qapp.processEvents()
    seen = []
    canvas.cursor_position_changed.connect(lambda x, y, i: seen.append((x, y, i)))
    QTest.mouseMove(canvas.viewport(), canvas.mapFromScene(QPointF(5.5, 7.5)))
    qapp.processEvents()
    assert (canvas._ruler_h.hover, canvas._ruler_v.hover) == (5, 7)
    assert seen[-1] == (5, 7, True)
    assert canvas._footprint_item.isVisible()
    highlight = _rgb(canvas._ruler_h, QPalette.Highlight) & 0xFFFFFF
    line = _along(canvas._ruler_h.grab().toImage(), Qt.Horizontal, 2)
    assert line[int(canvas._ruler_h.position_of(5.5))] == highlight
    line = _along(canvas._ruler_v.grab().toImage(), Qt.Vertical, 2)
    assert line[int(canvas._ruler_v.position_of(7.5))] == highlight

    QTest.mouseMove(canvas._ruler_h, QPoint(40, canvas._ruler_h.height() // 2))
    qapp.processEvents()
    assert (canvas._ruler_h.hover, canvas._ruler_v.hover) == (None, None)
    assert seen[-1] == (0, 0, False)
    assert not canvas._footprint_item.isVisible()
    line = _along(canvas._ruler_h.grab().toImage(), Qt.Horizontal, 2)
    assert highlight not in line
    _uninstall(canvas)


def test_a_press_on_a_ruler_starts_no_stroke(canvas, qapp):
    from tests.test_canvas_widget import FakeNonTickingTool, _tool_canvas

    class Recording(FakeNonTickingTool):
        pressed = 0

        def on_press(self, ctx, x, y, modifiers=0):
            self.pressed += 1

    tool = Recording()
    _tool_canvas(canvas, tool)
    canvas.set_rulers_enabled(True)
    qapp.processEvents()
    for ruler in (canvas._ruler_h, canvas._ruler_v, canvas._ruler_corner):
        centre = ruler.rect().center()
        QTest.mousePress(ruler, Qt.LeftButton, Qt.NoModifier, centre)
        QTest.mouseRelease(ruler, Qt.LeftButton, Qt.NoModifier, centre)
    qapp.processEvents()
    assert tool.pressed == 0
    assert not canvas.stroke_in_progress
    _uninstall(canvas)


# ----------------------------------------------------------------------
# Theme
# ----------------------------------------------------------------------


def test_the_rulers_paint_from_each_built_in_themes_palette(canvas, qapp):
    """`.rgb()`, never `QColor ==`: a role Qt derives compares unequal to the
    same colour set from a hex string."""
    from daubed.ui import themes
    from daubed.ui.theme import apply_palette

    canvas.set_document(make_doc(w=64, h=48))
    canvas.set_rulers_enabled(True)
    qapp.processEvents()
    ruler = canvas._ruler_h
    wrong = []
    try:
        for theme in themes.THEMES:
            apply_palette(qapp, theme.name)
            qapp.processEvents()
            line = _along(ruler.grab().toImage(), Qt.Horizontal, 2)
            outside = line[int(ruler.position_of(0)) - 3]
            inside = line[int(ruler.position_of(32.5))]
            window = _rgb(ruler, QPalette.Window) & 0xFFFFFF
            base = _rgb(ruler, QPalette.Base) & 0xFFFFFF
            if (outside, inside) != (window, base):
                wrong.append(theme.name)
    finally:
        apply_palette(qapp, "system")
        qapp.processEvents()
    assert wrong == []


def test_a_theme_switch_repaints_the_rulers_without_a_pointer_move(canvas, qapp):
    from daubed.ui.theme import apply_palette

    canvas.set_document(make_doc(w=64, h=48))
    canvas.set_rulers_enabled(True)
    qapp.processEvents()
    counter = _settled_counter(canvas._ruler_h, qapp)
    try:
        apply_palette(qapp, "dark")
        qapp.processEvents()
        assert counter.count >= 1
    finally:
        apply_palette(qapp, "system")
        qapp.processEvents()


# ----------------------------------------------------------------------
# Step series
# ----------------------------------------------------------------------


def _major_gaps_in_scene(canvas, qapp, mode: str | None) -> tuple[list[int], int]:
    """The top ruler's major ticks at 1:1 as scene coordinates, and their gap,
    after switching to `mode` (None keeps the current one)."""
    if mode is not None:
        canvas.set_ruler_steps(mode)
    qapp.processEvents()
    ruler = canvas._ruler_h
    origin = ruler.position_of(0)
    scene = [round(t - origin) for t in _major_ticks(ruler)]
    assert len(scene) >= 2, (mode, scene)
    gaps = {b - a for a, b in zip(scene, scene[1:])}
    assert len(gaps) == 1, (mode, scene)
    return scene, gaps.pop()


def test_powers_of_two_put_the_major_ticks_on_power_of_two_multiples(canvas, qapp):
    canvas.set_document(make_doc(w=256, h=256))
    canvas.set_rulers_enabled(True)
    _set_scale(canvas, qapp, 1.0)

    scene, gap = _major_gaps_in_scene(canvas, qapp, "binary")
    assert gap & (gap - 1) == 0, gap
    assert all(b % gap == 0 for b in scene), scene
    assert canvas._ruler_v.series is canvas._ruler_h.series

    decimal_scene, decimal_gap = _major_gaps_in_scene(canvas, qapp, "decimal")
    while decimal_gap % 10 == 0:
        decimal_gap //= 10
    assert decimal_gap in (1, 2, 5)
    assert decimal_scene != scene


def test_ruler_steps_set_while_hidden_show_once_the_rulers_do(canvas, qapp):
    from daubed.render.ruler_ticks import BINARY

    canvas.set_document(make_doc(w=256, h=256))
    canvas.set_ruler_steps("binary")
    assert canvas.ruler_steps == "binary"
    canvas.set_rulers_enabled(True)
    _set_scale(canvas, qapp, 1.0)
    assert canvas._ruler_h.series is BINARY
    _, gap = _major_gaps_in_scene(canvas, qapp, None)
    assert gap & (gap - 1) == 0


def test_an_unknown_ruler_steps_mode_is_refused(canvas):
    with pytest.raises(ValueError):
        canvas.set_ruler_steps("hexadecimal")
    assert canvas.ruler_steps == "decimal"
