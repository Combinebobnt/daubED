"""The canvas: painting, coordinates, zoom anchoring, input handling.

Everything here runs offscreen. That proves structure, wiring and arithmetic;
it proves nothing about appearance, which stays a human judgement.

The alignment test is the one that catches the defect most likely to read as
"looks wrong" (uneven pixel cells at integer zoom), and it is written in
device pixels so it still means something under a devicePixelRatio above 1.
"""

import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt
from PyQt5.QtGui import (
    QColor,
    QFocusEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QRegion,
    QWheelEvent,
    qAlpha,
    qBlue,
    qRed,
)

from daubed.core.document import Document
from daubed.core.geometry import (
    CENTRED,
    NO_SYMMETRY,
    LatticeAnchor,
    MirrorAxes,
    Point,
    Rect,
    Size,
    Symmetry,
)
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection, pack_mask
from daubed.render import ants as ants_module
from daubed.render.ants import (
    reduce_any,
    reduce_max,
    run_rect_path,
    trace_local,
    trace_selection,
)
from daubed.render.viewport import (
    ACTUAL_SIZE_INDEX,
    FRACTIONAL_STEPS,
    PIXEL_ASPECT_SQUARE,
    PIXEL_ASPECT_TALL,
    ZOOM_STEPS,
)
from daubed.tools.base import MOD_ALT, MOD_CONSTRAIN, MOD_CTRL, MOD_DRAGGED, MOD_SHIFT, Tool
from daubed.ui import canvas_widget as canvas_widget_module
from daubed.ui.canvas_widget import (
    CHECKER_DARK,
    CHECKER_LIGHT,
    CHECKER_SIZE,
    EXTENT_OUTLINE_MARGIN,
    SCROLL_HORIZONTAL,
    SCROLL_VERTICAL,
    SELECTION_ANT_DASH,
    SELECTION_OVERLAY_MARGIN,
    SELECTION_PREVIEW_SHADE_ALPHA,
    SELECTION_SHADE_ALPHA,
    SELECTION_SHADE_COLOUR,
    TOOL_SIZE,
    WHEEL_SLOTS,
    ZOOM,
    CanvasWidget,
    bindings_from_slots,
    checker_pixmap,
    tool_modifiers,
    wheel_action,
)

VIEWPORT = (400, 300)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


def make_doc(w=64, h=48, stripe=False, axis="v") -> Document:
    """An indexed document.

    With `stripe`, alternating fully-opaque red/blue bars: vertical for
    axis="v", horizontal for axis="h". Both are needed: a cell that is N wide
    and N+1 tall passes a horizontal scan trivially, which is exactly how the
    uneven-pixel defect reached a human.

    Opaque on purpose. A transparent test image puts the checkerboard in the
    middle of the measurement, and its cells then get counted as image pixels.
    """
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 0, 255, 255]], dtype=np.uint8
    )
    palette = Palette(entries=entries, trns_length=3)
    if stripe and axis == "v":
        pixels = np.tile((np.arange(w, dtype=np.uint8) % 2) + 1, (h, 1))
    elif stripe:
        pixels = np.tile((np.arange(h, dtype=np.uint8) % 2) + 1, (w, 1)).T
    else:
        pixels = np.full((h, w), 1, dtype=np.uint8)
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ascontiguousarray(pixels, dtype=np.uint8))],
        palette=palette,
    )


@pytest.fixture
def canvas(qapp):
    widget = CanvasWidget()
    widget.resize(*VIEWPORT)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.hide()
    widget.deleteLater()


# ----------------------------------------------------------------------
# Document lifecycle
# ----------------------------------------------------------------------


def test_empty_canvas_has_no_document_and_paints_without_crashing(canvas, qapp):
    assert canvas.document is None
    assert canvas.image_size == Size(0, 0)
    canvas.viewport().repaint()
    qapp.processEvents()


def test_set_document_adopts_its_size(canvas):
    doc = make_doc()
    canvas.set_document(doc)
    assert canvas.document is doc
    assert canvas.image_size == Size(64, 48)


def test_set_document_none_clears_without_clearing_the_scene(canvas):
    """scene().clear() deletes C++ objects while Python handles survive, and
    touching one afterwards segfaults rather than raising. The item must be
    the same object across a document change."""
    canvas.set_document(make_doc())
    item = canvas._item
    canvas.set_document(None)
    assert canvas._item is item
    assert canvas.document is None
    assert canvas.image_size == Size(0, 0)


def test_opening_a_document_fits_it_to_the_window(canvas):
    """A 5000px canvas opened at 1:1 shows the user its top-left corner and
    nothing else, which looks like a broken load."""
    canvas.set_document(make_doc(w=2000, h=2000))
    assert 2000 * canvas.scale <= VIEWPORT[1]


def test_actual_size_true_opens_at_actual_size_instead_of_fit(canvas):
    """The Actual Size preference: `actual_size=True` seeds the ladder at
    `ACTUAL_SIZE_INDEX` rather than the largest fitting step."""
    canvas.set_document(make_doc(w=64, h=64), actual_size=True)
    assert canvas.zoom_index == ACTUAL_SIZE_INDEX


def test_actual_size_defaults_false_and_still_fits(canvas):
    canvas.set_document(make_doc(w=2000, h=2000))
    assert canvas.zoom_index != ACTUAL_SIZE_INDEX


# ----------------------------------------------------------------------
# Coordinates
# ----------------------------------------------------------------------


def test_image_position_uses_floor_not_truncation(canvas):
    """int() truncates toward zero, mapping both -0.5 and +0.5 to 0. The
    overscroll margin makes negative image coordinates genuinely reachable, so
    this is a displayed case, not a theoretical one."""
    canvas.set_document(make_doc())
    canvas._ladder.set_index(ACTUAL_SIZE_INDEX)
    canvas._apply_scale()

    # Drive the real mapping by placing the origin at a known viewport point.
    canvas.centerOn(0.0, 0.0)
    centre = QPoint(canvas.viewport().width() // 2, canvas.viewport().height() // 2)

    x, y, inside = canvas.image_position(centre)
    assert (x, y) == (0, 0) and inside

    # One device pixel left of scene x=0 is scene x=-1..0, which floors to -1.
    x, y, inside = canvas.image_position(centre - QPoint(1, 1))
    assert (x, y) == (-1, -1)
    assert not inside


def test_image_position_reports_inside_correctly_at_the_edges(canvas):
    canvas.set_document(make_doc(w=64, h=48))
    canvas._ladder.set_index(ACTUAL_SIZE_INDEX)
    canvas._apply_scale()
    canvas.centerOn(0.0, 0.0)
    centre = QPoint(canvas.viewport().width() // 2, canvas.viewport().height() // 2)

    assert canvas.image_position(centre)[2] is True
    assert canvas.image_position(centre + QPoint(63, 47))[2] is True
    assert canvas.image_position(centre + QPoint(64, 47))[2] is False
    assert canvas.image_position(centre + QPoint(63, 48))[2] is False


# ----------------------------------------------------------------------
# Zoom
# ----------------------------------------------------------------------


def test_zoom_in_and_out_walk_the_ladder(canvas):
    canvas.set_document(make_doc())
    canvas._ladder.set_index(ACTUAL_SIZE_INDEX)
    canvas._apply_scale()
    canvas.zoom_in()
    assert canvas.scale == 1.25  # the ladder's next step, since 125/150/175
    canvas.zoom_out()
    assert canvas.scale == 1.0


def test_zoom_actual_returns_to_one_to_one(canvas):
    canvas.set_document(make_doc())
    canvas.zoom_actual()
    assert canvas.scale == 1.0


def test_zoom_clamps_at_both_ends_rather_than_wrapping(canvas):
    canvas.set_document(make_doc())
    for _ in range(len(ZOOM_STEPS) + 5):
        canvas.zoom_in()
    assert canvas.scale == ZOOM_STEPS[-1]
    for _ in range(len(ZOOM_STEPS) + 5):
        canvas.zoom_out()
    assert canvas.scale == ZOOM_STEPS[0]


def test_zoom_changed_is_emitted_only_when_the_scale_moves(canvas):
    canvas.set_document(make_doc())
    seen = []
    canvas.zoom_changed.connect(seen.append)
    canvas.zoom_in()
    assert seen == [canvas.scale]

    canvas._ladder.set_index(len(ZOOM_STEPS) - 1)
    canvas._apply_scale()
    seen.clear()
    canvas.zoom_in()  # already at the top: nothing moved, nothing emitted
    assert seen == []


def test_the_view_transform_always_matches_the_ladder(canvas):
    """The ladder index is the single source of truth. If the transform can
    drift from it the view can sit between two steps, which is exactly the
    fractional-scale state the ladder exists to prevent."""
    canvas.set_document(make_doc())
    for index in range(len(ZOOM_STEPS)):
        canvas._ladder.set_index(index)
        canvas._apply_scale()
        assert canvas.transform().m11() == pytest.approx(ZOOM_STEPS[index])
        assert canvas.transform().m22() == pytest.approx(ZOOM_STEPS[index])


def test_the_scene_rect_is_always_integer(canvas):
    """A fractional scene rect puts a fractional translation into the view
    transform, which at 700% makes some pixel cells 7 device pixels and some 8:
    visibly uneven ruling."""
    canvas.set_document(make_doc())
    for index in range(len(ZOOM_STEPS)):
        canvas._ladder.set_index(index)
        canvas._apply_scale()
        rect = canvas.scene().sceneRect()
        for value in (rect.x(), rect.y(), rect.width(), rect.height()):
            assert value == int(value), f"{rect} is not integer at {ZOOM_STEPS[index]}"


# ----------------------------------------------------------------------
# Anchoring: the step 1 spike, encoded as a test
# ----------------------------------------------------------------------


@pytest.mark.parametrize("index", range(len(ZOOM_STEPS)))
def test_zoom_preserves_the_image_point_under_the_anchor(canvas, index):
    """The anchoring guarantee, asserted at every ladder step.

    **Precondition: the anchor point must be on the image.** The overscroll
    margin is ceil(viewport/scale), so it shrinks as you zoom in; a point out
    in the blank margin can be outside the scene rect at the next step and is
    then genuinely unreachable. That is the formula's scope, not a defect:
    it guarantees any *image* pixel under any viewport position. Asserting
    merely that the scrollbars are live is too weak a precondition and admits
    rows that err by tens of device pixels, measured at 30 to 43 px when
    the anchor sat in the blank margin rather than on the image.

    Tolerance is half a device pixel: scrollbar values are integers, so below
    1:1 one unit is several image pixels and the landing point quantises.
    """
    doc = make_doc(w=256, h=256)
    canvas.set_document(doc)
    canvas._ladder.set_index(max(0, index - 1))
    canvas._apply_scale()
    canvas.center_on_image()

    # Pick an anchor that is genuinely over the image at *this* step rather
    # than a fixed viewport point: at 1/16 a 256px image is 16px on screen, so
    # any fixed point is off it and the test would skip exactly where the
    # arithmetic is least forgiving. Offset from the image centre by a
    # deliberately unround amount so the anchor is never the centre itself.
    centre_vp = canvas.mapFromScene(doc.size.w / 2.0, doc.size.h / 2.0)
    on_image = canvas.mapFromScene(doc.size.w * 0.37, doc.size.h * 0.61)
    anchor = on_image if on_image != centre_vp else centre_vp + QPoint(3, 5)

    before = canvas.mapToScene(anchor)
    assert 0 <= before.x() < doc.size.w and 0 <= before.y() < doc.size.h, (
        "the test must anchor on the image (see the docstring)"
    )

    canvas._zoom_to(index, anchor)
    after = canvas.mapToScene(anchor)

    scale = ZOOM_STEPS[canvas.zoom_index]
    error_device = max(abs(after.x() - before.x()), abs(after.y() - before.y())) * scale
    # Half a device pixel is the quantisation bound, and several steps land
    # exactly on it, so the comparison needs a float-noise epsilon or it
    # fails at 0.5000000000001. The epsilon is for representation error only;
    # anything above half a pixel is a real regression.
    assert error_device <= 0.5 + 1e-9, f"anchor drifted {error_device:.6f} device px"


# ----------------------------------------------------------------------
# Pixel aspect: the transform
# ----------------------------------------------------------------------


def _at_scale(canvas, scale: float, aspect=PIXEL_ASPECT_SQUARE) -> None:
    canvas._ladder.set_index(ZOOM_STEPS.index(scale))
    canvas.set_pixel_aspect(aspect)
    canvas._apply_scale()


def test_the_pixel_aspect_starts_square(canvas):
    assert canvas.pixel_aspect == PIXEL_ASPECT_SQUARE


def test_a_tall_view_maps_an_image_pixel_six_fifths_taller_than_wide(canvas):
    canvas.set_document(make_doc(w=64, h=48))
    _at_scale(canvas, 5.0, PIXEL_ASPECT_TALL)
    canvas.centerOn(20.0, 20.0)
    origin = canvas.mapFromScene(QPointF(0.0, 0.0))
    point = canvas.mapFromScene(QPointF(10.0, 10.0))
    assert (point - origin) == QPoint(50, 60)
    assert canvas.image_position(point)[:2] == (10, 10)
    # Zoom is still the horizontal scale.
    assert canvas.scale == 5.0
    assert canvas.transform().m22() == pytest.approx(6.0)


def test_toggling_the_aspect_keeps_the_centre_and_returns_the_scroll(canvas):
    doc = make_doc(w=256, h=256)
    canvas.set_document(doc)
    _at_scale(canvas, 5.0)
    canvas.centerOn(101.3, 77.6)
    hbar, vbar = canvas.horizontalScrollBar(), canvas.verticalScrollBar()
    start = (hbar.value(), vbar.value())
    centre = canvas._viewport_centre()
    before = canvas.mapToScene(centre)
    zooms, aspects = [], []
    canvas.zoom_changed.connect(zooms.append)
    canvas.pixel_aspect_changed.connect(aspects.append)

    canvas.set_pixel_aspect(PIXEL_ASPECT_TALL)
    during = canvas.mapToScene(centre)
    assert abs(during.x() - before.x()) < 1.0
    assert abs(during.y() - before.y()) < 1.0

    canvas.set_pixel_aspect(PIXEL_ASPECT_SQUARE)
    assert (hbar.value(), vbar.value()) == start
    assert zooms == []
    assert aspects == [PIXEL_ASPECT_TALL, PIXEL_ASPECT_SQUARE]


def test_setting_the_same_aspect_again_emits_nothing(canvas):
    canvas.set_document(make_doc())
    seen = []
    canvas.pixel_aspect_changed.connect(seen.append)
    canvas.set_pixel_aspect(PIXEL_ASPECT_SQUARE)
    assert seen == []


def test_a_non_positive_aspect_is_refused(canvas):
    with pytest.raises(ValueError, match="positive"):
        canvas.set_pixel_aspect(Fraction(0))


def test_fit_lands_a_step_lower_when_the_tall_view_would_spill(canvas, qapp):
    """320x200 in a 1600x1100 viewport: 5x square (1600x1000), but tall 5x is
    1200 high, so fit takes 4x (1280x960)."""
    canvas.resize(
        1600 + canvas.verticalScrollBar().sizeHint().width(),
        1100 + canvas.horizontalScrollBar().sizeHint().height(),
    )
    qapp.processEvents()
    assert (canvas.viewport().width(), canvas.viewport().height()) == (1600, 1100)
    canvas.set_document(make_doc(w=320, h=200))
    canvas.set_pixel_aspect(PIXEL_ASPECT_TALL)
    canvas.zoom_fit()
    assert canvas.scale == 4.0
    canvas.set_pixel_aspect(PIXEL_ASPECT_SQUARE)
    canvas.zoom_fit()
    assert canvas.scale == 5.0


def test_opening_a_document_fits_its_displayed_size(canvas, qapp):
    canvas.resize(
        1600 + canvas.verticalScrollBar().sizeHint().width(),
        1100 + canvas.horizontalScrollBar().sizeHint().height(),
    )
    qapp.processEvents()
    canvas.set_pixel_aspect(PIXEL_ASPECT_TALL)
    canvas.set_document(make_doc(w=320, h=200))
    assert canvas.scale == 4.0


def test_a_zoom_box_fits_its_stretched_height(canvas):
    """A 40x40 box in a viewport under 300 high: square it fits at 7x (280
    high), but tall that is 336 high, so the box lands lower."""
    canvas.set_document(make_doc(w=256, h=256))
    viewport = canvas._viewport_size()
    steps = {}
    for aspect in (PIXEL_ASPECT_SQUARE, PIXEL_ASPECT_TALL):
        _at_scale(canvas, 1.0, aspect)
        canvas.centerOn(128.0, 128.0)
        start = canvas.mapFromScene(QPointF(100.0, 100.0))
        end = canvas.mapFromScene(QPointF(140.0, 140.0))
        canvas._zoom_origin = start
        canvas._grow_zoom_box(end)
        canvas._finish_zoom_box(end)
        steps[aspect] = canvas.scale
        shown_h = 40 * canvas.scale * float(aspect)
        assert shown_h <= viewport.h
        bigger = ZOOM_STEPS[canvas.zoom_index + 1]
        assert 40 * bigger > viewport.w or 40 * bigger * float(aspect) > viewport.h
    assert steps[PIXEL_ASPECT_TALL] < steps[PIXEL_ASPECT_SQUARE]


def test_the_overscroll_margin_follows_the_aspect(canvas):
    doc = make_doc(w=64, h=48)
    canvas.set_document(doc)
    _at_scale(canvas, 4.0, PIXEL_ASPECT_TALL)
    rect = canvas.scene().sceneRect()
    viewport = canvas._viewport_size()
    assert -rect.top() == math.ceil(viewport.h / 4.8)
    assert -rect.left() == math.ceil(viewport.w / 4.0)


def test_a_pencil_press_lands_in_the_row_drawn_under_it(canvas):
    """The hand-computed position, not one from `mapFromScene`: at 5x tall,
    image row 7 is device rows 42 to 47 below the image's top edge, and the
    same 44 rows down at 5x square is inside row 8."""
    from daubed.tools.base import ToolContext
    from daubed.tools.pencil import PencilTool

    landed = {}
    for aspect in (PIXEL_ASPECT_TALL, PIXEL_ASPECT_SQUARE):
        doc = make_doc(w=64, h=48)
        canvas.set_document(doc)
        canvas.set_context_factory(lambda doc=doc: ToolContext(document=doc, palette_index=2))
        tool = PencilTool()
        canvas.set_tool(tool)
        assert tool.option("size") == 1
        _at_scale(canvas, 5.0, aspect)
        canvas.centerOn(32.0, 24.0)
        # With no anchor indent, scene (0, 0) sits at minus the scroll values.
        left = -canvas.horizontalScrollBar().value()
        top = -canvas.verticalScrollBar().value()
        pos = QPoint(left + 5 * 10 + 2, top + 44)
        send_mouse(canvas, QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
        send_mouse(canvas, QEvent.MouseButtonRelease, pos, Qt.LeftButton)
        changed = np.argwhere(doc.layers[0].pixels == 2)
        assert len(changed) == 1, changed
        landed[aspect] = tuple(int(v) for v in changed[0])
    assert landed[PIXEL_ASPECT_TALL] == (7, 10)
    assert landed[PIXEL_ASPECT_SQUARE] in ((8, 10), (9, 10))


def test_the_tall_view_saves_what_the_square_view_saves(canvas):
    """A pin, not a control: the view never reaches the document."""
    from daubed.core.document import save_flatten

    doc = make_doc(w=64, h=48, stripe=True, axis="h")
    canvas.set_document(doc)
    square = save_flatten(doc).copy()
    _at_scale(canvas, 4.0, PIXEL_ASPECT_TALL)
    render_to_image(canvas)
    assert save_flatten(doc).tobytes() == square.tobytes()


#: A 160x200 mode's pixel on a 4:3 screen, 5/3 as wide as it is tall.
PIXEL_ASPECT_WIDE = Fraction(3, 5)


def test_a_wide_view_stretches_across_and_keeps_the_zoom_down(canvas):
    """The zoom names the pixel's short side: at 3x and 3/5 an image pixel is
    5 device pixels wide and 3 tall."""
    canvas.set_document(make_doc(w=64, h=48))
    _at_scale(canvas, 3.0, PIXEL_ASPECT_WIDE)
    canvas.centerOn(20.0, 20.0)
    origin = canvas.mapFromScene(QPointF(0.0, 0.0))
    point = canvas.mapFromScene(QPointF(10.0, 10.0))
    assert (point - origin) == QPoint(50, 30)
    assert canvas.image_position(point)[:2] == (10, 10)
    assert canvas.scale == 3.0


def test_fit_takes_a_wide_view_by_its_stretched_width(canvas, qapp):
    """320x100 at 3/5 is 534 wide at 100%, so 3x (1602) spills past 1590 and
    fit takes 2.5x; square it fits at 4x. 1590, not 1600, keeps the test off
    the boundary where the rounded-up width costs a step."""
    canvas.resize(
        1590 + canvas.verticalScrollBar().sizeHint().width(),
        1100 + canvas.horizontalScrollBar().sizeHint().height(),
    )
    qapp.processEvents()
    assert (canvas.viewport().width(), canvas.viewport().height()) == (1590, 1100)
    canvas.set_document(make_doc(w=320, h=100))
    canvas.set_pixel_aspect(PIXEL_ASPECT_WIDE)
    canvas.zoom_fit()
    assert canvas.scale == 2.5
    canvas.set_pixel_aspect(PIXEL_ASPECT_SQUARE)
    canvas.zoom_fit()
    assert canvas.scale == 4.0


def test_the_horizontal_overscroll_margin_follows_a_wide_aspect(canvas):
    canvas.set_document(make_doc(w=64, h=48))
    _at_scale(canvas, 3.0, PIXEL_ASPECT_WIDE)
    rect = canvas.scene().sceneRect()
    viewport = canvas._viewport_size()
    assert -rect.left() == math.ceil(viewport.w / 5.0)
    assert -rect.top() == math.ceil(viewport.h / 3.0)


def test_a_wide_view_under_one_to_one_takes_the_minified_paint(canvas, qapp, monkeypatch):
    """At 75% and 3/5 columns are 1.25 device pixels and rows 0.75. The paint
    is a minified one, and the scale handed to the overlays is no bigger than
    either axis scale, so an overlay sized `N / scale` is at least N device
    pixels both ways."""
    from daubed.ui.canvas_widget import CanvasItem

    canvas.set_document(_aspect_checker(64, 48))
    _at_scale(canvas, 0.75, PIXEL_ASPECT_WIDE)
    canvas.centerOn(32.0, 24.0)
    qapp.processEvents()
    minified, scales = [], []
    real_minified, real_selection = CanvasItem._paint_minified, CanvasItem._paint_selection

    def paint_minified(self, *args, **kwargs):
        minified.append(True)
        return real_minified(self, *args, **kwargs)

    def paint_selection(self, painter, exposed, scale):
        scales.append(scale)
        return real_selection(self, painter, exposed, scale)

    monkeypatch.setattr(CanvasItem, "_paint_minified", paint_minified)
    monkeypatch.setattr(CanvasItem, "_paint_selection", paint_selection)
    render_to_image(canvas)
    monkeypatch.undo()
    assert minified
    transform = canvas.transform()
    assert transform.m11() == pytest.approx(1.25)
    assert transform.m22() == pytest.approx(0.75)
    assert scales
    for scale in scales:
        assert scale <= min(transform.m11(), transform.m22()) + 1e-9


# ----------------------------------------------------------------------
# Alignment: the uneven-cell class
# ----------------------------------------------------------------------


def render_to_image(canvas, dpr: float = 1.0) -> QImage:
    """Render the view into an offscreen image at `dpr` device pixels per
    logical pixel."""
    width = int(canvas.viewport().width() * dpr)
    height = int(canvas.viewport().height() * dpr)
    image = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(dpr)
    image.fill(0)
    painter = QPainter(image)
    canvas.viewport().render(painter)
    painter.end()
    return image


def run_lengths(values):
    runs, current, count = [], values[0], 1
    for value in values[1:]:
        if value == current:
            count += 1
        else:
            runs.append((current, count))
            current, count = value, 1
    runs.append((current, count))
    return runs


#: Combinations where Qt's own image blitter, not our transform, loses a pixel.
#:
#: Qt scales images with 16.16 fixed-point arithmetic. At 48x on a dpr-2 device
#: that is 96 device pixels per image pixel, a source step of 1/96 which 16.16
#: cannot represent exactly, and ~2400 destination pixels for the error to
#: accumulate over, enough to tip exactly one cell boundary by one pixel.
#: Measured: runs come back [51, 96, 96, 96, 96, 96, 96, 97, 48], with the view
#: transform's translation confirmed integral, so the drift is downstream of us.
#: The same step at dpr 1 has half the destination pixels and passes.
#:
#: xfail rather than a narrowed assertion, deliberately: this records a real
#: defect and will report XPASS the day it is fixed or Qt changes, whereas
#: loosening the tolerance would quietly cover the whole uneven-cell class this
#: test exists to catch. Not strict, because it depends on Qt's blitter and
#: should not fail the suite on a different Qt build.
BLITTER_DRIFT_CASES = {(48.0, 2.0, "v")}


@pytest.mark.parametrize(
    "scale_index",
    [
        i
        for i, s in enumerate(ZOOM_STEPS)
        if s >= 1.0 and s not in FRACTIONAL_STEPS
    ],
)
@pytest.mark.parametrize("dpr", [1.0, 2.0])
@pytest.mark.parametrize("axis", ["v", "h"])
def test_pixel_cells_are_evenly_sized_at_integer_zoom(
    canvas, qapp, request, scale_index, dpr, axis
):
    """Scan a rendered line across a 1px stripe pattern and assert every
    interior run is exactly N device pixels.

    This is the headless catch for the defect most likely to read as "looks
    wrong": a fractional translation in the view transform makes some cells N
    device pixels and some N+1, visible as uneven ruling long before anyone can
    name the cause.

    **Both axes, and every step at or above 1:1 except `FRACTIONAL_STEPS`.**
    The first version of this test scanned one horizontal line at four zoom
    levels, which a cell that is N wide and N+1 tall passes trivially, and an
    uneven-pixel report did reach a human while this test was green. It was
    the test that was too narrow, not the geometry that was wrong; the image
    cells turned out to be exactly even and the culprit was the checkerboard.
    The wider sweep is what keeps that conclusion honest rather than lucky.
    `FRACTIONAL_STEPS` is excluded on purpose, not narrowly missed: under the
    default `zoom_interpolation` setting those three are smoothed rather than
    replicated into whole device-pixel cells, so "every interior run is
    exactly N device pixels" is not a property they have to hold.

    Uses a 25x20 image, odd width deliberately, since an
    odd extent is what puts a half pixel into a centring calculation.

    The grid is switched off: it draws a line on every cell boundary, which is
    exactly what this measures the width of.
    """
    scale = ZOOM_STEPS[scale_index]
    if (scale, dpr, axis) in BLITTER_DRIFT_CASES:
        request.node.add_marker(
            pytest.mark.xfail(
                reason="Qt 16.16 fixed-point blitter drift; see "
                "BLITTER_DRIFT_CASES",
                strict=False,
            )
        )
    canvas.set_document(make_doc(w=25, h=20, stripe=True, axis=axis))
    canvas.set_grid_enabled(False)
    canvas._ladder.set_index(scale_index)
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()

    image = render_to_image(canvas, dpr)
    if axis == "v":
        row = image.height() // 2
        values = [image.pixel(x, row) for x in range(image.width())]
    else:
        col = image.width() // 2
        values = [image.pixel(col, y) for y in range(image.height())]
    runs = run_lengths(values)

    expected = int(round(scale * dpr))
    # Keep only pure stripe colours: that drops the backdrop outside the image
    # and the extent outline's frame around it.
    stripes = [
        (value, length)
        for value, length in runs
        if (value & 0xFFFFFF) in (0xFF0000, 0x0000FF)
    ]
    # ...then drop the outermost stripe run at each end: where the image is
    # wider than the viewport, the viewport's edge cuts those two short. The
    # extent outline does not, being a frame just outside the image.
    # At the top of the ladder a 25x20 image is far wider than the viewport, so
    # only a handful of cells are on screen at all. Require enough runs to have
    # an interior, not a fixed count: the guard exists to catch a blank
    # render, and demanding five cells would fail at 64x where there are three.
    assert len(stripes) >= 3, "no stripe runs found: the image did not render"
    interior = stripes[1:-1]
    bad = [length for _, length in interior if length != expected]
    assert not bad, (
        f"at {scale}x dpr {dpr} axis {axis} expected every cell {expected} "
        f"device px, got run lengths {sorted(set(bad))}"
    )


# ----------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# Checkerboard: both defects found in the first hands-on look
# ----------------------------------------------------------------------


def make_thin_line_doc(w=256, h=256, spacing=7):
    """Opaque black with 1px white rules every `spacing` pixels.

    `spacing` is deliberately coprime with the zoom denominators tested, so a
    sampling renderer cannot get the right answer by landing on every rule (or
    missing every rule) through sheer resonance.
    """
    entries = np.array(
        [[0, 0, 0, 255], [255, 255, 255, 255]], dtype=np.uint8
    )
    pixels = np.zeros((h, w), dtype=np.uint8)
    pixels[::spacing, :] = 1
    pixels[:, ::spacing] = 1
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=Palette(entries=entries),
    )


@pytest.mark.parametrize("scale", [s for s in ZOOM_STEPS if s < 1.0])
def test_thin_features_survive_being_zoomed_out(canvas, qapp, scale):
    """Minification must preserve detail, not sample it away.

    Handing `drawImage` a minifying transform with `SmoothPixmapTransform` on
    looks right and is wrong: that hint is bilinear, and bilinear reads a fixed
    small neighbourhood however far you minify, so features thinner than the
    sample spacing fall between the taps and vanish. On a 5000x5000 test image
    the 1px rules were *completely* gone by 25% zoom: a scanline held two
    distinct colours.

    The property asserted here is **energy preservation**: an area-weighted
    reduction keeps the mean brightness of what it reduces, and a renderer that
    drops features does not. That is what makes this catch the bug rather than
    merely observing that something was drawn.
    """
    doc = make_thin_line_doc()
    canvas.set_document(doc)
    canvas.set_grid_enabled(False)
    canvas._ladder.set_nearest(scale)
    assert canvas.scale == scale
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()

    rendered = render_to_image(canvas)
    arr = np.frombuffer(
        rendered.bits().asstring(rendered.byteCount()), np.uint32
    ).reshape(rendered.height(), rendered.bytesPerLine() // 4)[:, : rendered.width()]

    # Sample well inside the image so the backdrop and the extent outline are
    # not in the measurement.
    size = doc.size
    inset = 2
    top_left = canvas.mapFromScene(QPointF(size.w * 0.2, size.h * 0.2))
    bottom_right = canvas.mapFromScene(QPointF(size.w * 0.8, size.h * 0.8))
    x0, x1 = sorted((top_left.x(), bottom_right.x()))
    y0, y1 = sorted((top_left.y(), bottom_right.y()))
    x0, y0 = max(0, x0 + inset), max(0, y0 + inset)
    x1, y1 = min(arr.shape[1], x1 - inset), min(arr.shape[0], y1 - inset)
    if x1 - x0 < 2 or y1 - y0 < 2:
        pytest.skip(f"image is under 2 device px across at {scale}")

    patch = arr[y0:y1, x0:x1]
    rendered_mean = float(((patch >> 16) & 0xFF).mean())

    # The same region of the source, as a fraction of white.
    source_mean = 255.0 * float(
        (doc.layers[0].pixels[
            int(size.h * 0.2):int(size.h * 0.8),
            int(size.w * 0.2):int(size.w * 0.8),
        ] == 1).mean()
    )

    assert rendered_mean == pytest.approx(source_mean, abs=0.35 * source_mean), (
        f"at {scale} the rendered mean brightness is {rendered_mean:.1f} but the "
        f"source region averages {source_mean:.1f}: detail is being sampled "
        f"away rather than averaged"
    )


def test_at_or_above_one_to_one_no_smoothing_is_applied(canvas, qapp):
    """The other half of the rule: minification averages, magnification must
    stay strictly nearest-neighbour. A single blurred edge at 800% would defeat
    the point of the whole ladder.

    **Pinned to System explicitly**: the colour count below is coupled to
    the backdrop and extent-outline colours a theme controls, so which theme
    is active has to be stated rather than inherited from whatever the
    session happened to leave active.
    """
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "system")
    doc = make_doc(w=25, h=20, stripe=True, axis="v")
    canvas.set_document(doc)
    canvas.set_grid_enabled(False)
    canvas._ladder.set_nearest(8.0)
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()

    rendered = render_to_image(canvas)
    row = rendered.height() // 2
    colours = {
        rendered.pixel(x, row) & 0xFFFFFF for x in range(rendered.width())
    }
    # Only the two stripe colours, the backdrop and the blended outline pixel:
    # any interpolation would introduce a spread of intermediate reds/blues.
    assert len(colours) <= 5, f"magnification introduced blending: {colours}"


def test_at_or_above_one_to_one_no_smoothing_is_applied_under_dark(canvas, qapp):
    """The Dark twin of the test above, added because it was measured to
    give the same bound (5 colours), not assumed to. A theme swaps the
    backdrop and extent-outline colours, so a regression that broke
    smoothing avoidance only under Dark's darker backdrop would pass the
    System version alone."""
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "dark")
    doc = make_doc(w=25, h=20, stripe=True, axis="v")
    canvas.set_document(doc)
    canvas.set_grid_enabled(False)
    canvas._ladder.set_nearest(8.0)
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()

    rendered = render_to_image(canvas)
    row = rendered.height() // 2
    colours = {
        rendered.pixel(x, row) & 0xFFFFFF for x in range(rendered.width())
    }
    assert len(colours) <= 5, f"magnification introduced blending: {colours}"


# ----------------------------------------------------------------------
# Zoom interpolation setting
# ----------------------------------------------------------------------


def test_zoom_interpolation_defaults_to_auto(canvas):
    assert canvas.zoom_interpolation == "auto"


def test_set_zoom_interpolation_is_forwarded_to_the_item(canvas):
    canvas.set_zoom_interpolation("nearest")
    assert canvas.zoom_interpolation == "nearest"


#: `make_doc(stripe=True)`'s two opaque stripe colours, RGB with alpha
#: stripped, the same masking the colour-set measurements below use. A pixel
#: sampling one of these unmixed is nearest-neighbour; every other value in
#: this row is some blend, so **neither** surviving is a stronger, geometry-
#: independent signal than a raw colour count, which a periodic pattern's
#: exact device-pixel phase can put anywhere near a chosen threshold.
STRIPE_RED = 0xFF0000
STRIPE_BLUE = 0x0000FF


def test_auto_mode_smooths_at_a_fractional_step_above_one_to_one(canvas, qapp):
    """The point of the whole feature: under the default "auto" mode, a
    fractional step (125%/150%/175%) blends the way `smooth_zoom` never used
    to be able to, the direct counterpart of the always-crisp integer-step
    test above."""
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "system")
    doc = make_doc(w=25, h=20, stripe=True, axis="v")
    canvas.set_document(doc)
    canvas.set_grid_enabled(False)
    assert canvas.zoom_interpolation == "auto"
    canvas._ladder.set_nearest(1.5)
    assert canvas.scale == 1.5
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()

    rendered = render_to_image(canvas)
    row = rendered.height() // 2
    # The image's interior: its outermost device column on each side has no
    # neighbour to blend with, so bilinear leaves those two the stripe's own.
    extent = _centre_device_rect(canvas)
    colours = {
        rendered.pixel(x, row) & 0xFFFFFF
        for x in range(int(extent.left()) + 1, int(extent.right()) - 1)
    }
    assert colours, "the scan missed the image"
    assert STRIPE_RED not in colours and STRIPE_BLUE not in colours, (
        f"auto mode left an unmixed stripe colour at a fractional step: {colours}"
    )


def test_nearest_mode_stays_crisp_at_a_fractional_step_above_one_to_one(canvas, qapp):
    """The "nearest" setting overrides `FRACTIONAL_STEPS`, accepting the
    uneven ruling those steps produce rather than smoothing over it."""
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "system")
    doc = make_doc(w=25, h=20, stripe=True, axis="v")
    canvas.set_document(doc)
    canvas.set_grid_enabled(False)
    canvas.set_zoom_interpolation("nearest")
    canvas._ladder.set_nearest(1.5)
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()

    rendered = render_to_image(canvas)
    row = rendered.height() // 2
    colours = {
        rendered.pixel(x, row) & 0xFFFFFF for x in range(rendered.width())
    }
    assert STRIPE_RED in colours or STRIPE_BLUE in colours, (
        f"nearest mode left no unmixed stripe colour at a fractional step: {colours}"
    )


def test_smooth_mode_blends_even_at_an_integer_step(canvas, qapp):
    """The "smooth" setting overrides the default nearest-neighbour at an
    *integer* step too, the opposite of
    `test_at_or_above_one_to_one_no_smoothing_is_applied`: offering it as an
    explicit choice means honouring it everywhere, not only where the ladder
    would already have picked it."""
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "system")
    doc = make_doc(w=25, h=20, stripe=True, axis="v")
    canvas.set_document(doc)
    canvas.set_grid_enabled(False)
    canvas.set_zoom_interpolation("smooth")
    canvas._ladder.set_nearest(8.0)
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()

    rendered = render_to_image(canvas)
    row = rendered.height() // 2
    colours = {
        rendered.pixel(x, row) & 0xFFFFFF for x in range(rendered.width())
    }
    assert len(colours) > 5, f"smooth mode stayed crisp at an integer step: {colours}"


def test_nearest_mode_changes_minification_from_the_smooth_default(canvas, qapp):
    """Forcing "nearest" swaps the below-1:1 path from the area-weighted
    reduction `_paint_minified` otherwise always used to point sampling
    (`Qt.FastTransformation`); the two must not render identically on a
    pattern fine enough for the difference to show; a setting that changed
    nothing would be decorative."""
    doc = make_thin_line_doc()
    canvas.set_document(doc)
    canvas.set_grid_enabled(False)
    canvas._ladder.set_nearest(1 / 16)
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()
    smoothed = render_to_image(canvas)

    canvas.set_zoom_interpolation("nearest")
    qapp.processEvents()
    nearest = render_to_image(canvas)

    assert smoothed.convertToFormat(
        QImage.Format_RGB32
    ) != nearest.convertToFormat(QImage.Format_RGB32)


def test_the_checker_cell_is_fixed_in_device_pixels_at_every_zoom():
    """The checkerboard is pinned to the screen, not to the image.

    An earlier version snapped the cell to a whole number of image pixels so it
    could never be clipped into fragments. That removed the fragments and made
    things worse: a checkerboard sharing the image's scale and grid reads as
    part of the image, because nothing distinguishes it any more. Screen-fixed
    is the deliberate choice; what makes it unmistakable is that it stays put
    while the image slides over it.
    """
    assert CHECKER_SIZE == 8
    pixmap = checker_pixmap()
    assert pixmap.width() == CHECKER_SIZE * 2
    assert pixmap.height() == CHECKER_SIZE * 2


def test_thechecker_pixmap_differs_between_themes_and_is_stable_within_one(qapp):
    from PyQt5.QtGui import QImage

    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "system")
    light_a = checker_pixmap().toImage().convertToFormat(QImage.Format_RGB888)
    light_b = checker_pixmap().toImage().convertToFormat(QImage.Format_RGB888)
    assert light_a == light_b

    apply_palette(qapp, "dark")
    dark = checker_pixmap().toImage().convertToFormat(QImage.Format_RGB888)
    assert dark != light_a

    # And switching back to System reads the same cached tile again, not a
    # freshly-built one that merely looks the same, the whole point of
    # keying by value rather than clearing on switch.
    apply_palette(qapp, "system")
    assert checker_pixmap().toImage().convertToFormat(QImage.Format_RGB888) == light_a


def test_a_theme_re_imported_under_its_own_name_shows_its_new_checker(qapp):
    """Keyed by name, the old tile comes back with no error."""
    from dataclasses import replace

    from PyQt5.QtGui import QColor, QImage

    from daubed.ui import themes
    from daubed.ui.theme import apply_palette

    name = f"{themes.USER_PREFIX}same"
    first = themes.Theme(name, "Same", themes.DARK_CANVAS, themes.DARK.palette)
    themes.set_user_themes([first])
    apply_palette(qapp, name)
    before = checker_pixmap().toImage().convertToFormat(QImage.Format_RGB888)

    canvas = replace(themes.DARK_CANVAS, checker_light=QColor("#123456"))
    themes.set_user_themes([replace(first, canvas=canvas)])
    assert checker_pixmap().toImage().convertToFormat(QImage.Format_RGB888) != before


def test_apply_theme_colours_changes_and_restores_the_backdrop(canvas, qapp):
    from daubed.ui.theme import apply_palette

    system_colour = canvas.backgroundBrush().color()
    apply_palette(qapp, "dark")
    canvas.apply_theme_colours()
    assert canvas.backgroundBrush().color() != system_colour

    apply_palette(qapp, "system")
    canvas.apply_theme_colours()
    assert canvas.backgroundBrush().color() == system_colour


def test_a_live_palette_change_repaints_the_canvas_backdrop(canvas, qapp):
    """The real event-delivery path, not a direct call: `app.setPalette()`
    is verified (on this build) to deliver `QEvent.PaletteChange` to a
    `QGraphicsView.changeEvent`, so `apply_palette` alone, with no explicit
    push from anything, has to be enough to move the backdrop."""
    from daubed.ui.theme import apply_palette

    system_colour = canvas.backgroundBrush().color()
    apply_palette(qapp, "dark")
    qapp.processEvents()
    assert canvas.backgroundBrush().color() != system_colour


def test_the_checkerboard_stays_put_on_screen_while_the_image_moves(canvas, qapp):
    """The property that makes it distinguishable from image content.

    Scroll, and the checker colour at a fixed *viewport* position must not
    change, while the image pixel under that position does. That difference in
    motion is the whole point: no image content behaves that way.
    """
    doc = make_doc(w=64, h=48)
    doc.layers[0].pixels[:] = 0  # index 0 is fully transparent
    canvas.set_document(doc)
    canvas.set_grid_enabled(False)
    canvas._ladder.set_nearest(4.0)
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()

    probe = QPoint(canvas.viewport().width() // 2, canvas.viewport().height() // 2)

    def checker_at_probe():
        return render_to_image(canvas).pixel(probe.x(), probe.y())

    first = checker_at_probe()
    image_pixel_before = canvas.image_position(probe)[:2]
    for delta in (CHECKER_SIZE * 2, CHECKER_SIZE * 4):
        bar = canvas.horizontalScrollBar()
        bar.setValue(bar.value() + delta)
        qapp.processEvents()
        assert checker_at_probe() == first, (
            "the checkerboard moved with the image; it must stay pinned to the "
            "viewport so it reads as background"
        )
    assert canvas.image_position(probe)[:2] != image_pixel_before, (
        "the image did not actually move, so this proves nothing"
    )


def test_the_checkerboard_is_low_contrast_enough_to_read_as_background(qapp):
    """A stray clipped fragment must not read as a pixel. Screen-fixed cells do
    get clipped at transparent/opaque boundaries (that is accepted), so the
    contrast carries the burden of keeping them background."""
    light = CHECKER_LIGHT.lightness()
    dark = CHECKER_DARK.lightness()
    assert 0 < light - dark <= 32, (
        f"checker contrast is {light - dark}; too high reads as content, "
        "too low is invisible"
    )


def test_the_view_repaints_fully_rather_than_blitting(canvas):
    """The belt to the checkerboard-anchoring fix's braces: with
    FullViewportUpdate no blit can smear anything, whatever a future painted layer forgets."""
    from PyQt5.QtWidgets import QGraphicsView

    assert canvas.viewportUpdateMode() == QGraphicsView.FullViewportUpdate


def test_wheel_bindings_are_the_document_editor_convention():
    assert wheel_action(Qt.NoModifier) == SCROLL_VERTICAL
    assert wheel_action(Qt.ControlModifier) == ZOOM
    assert wheel_action(Qt.ShiftModifier) == SCROLL_HORIZONTAL
    assert wheel_action(Qt.AltModifier) == TOOL_SIZE


def test_an_unknown_modifier_combination_scrolls_rather_than_zooms():
    """An accidental zoom is disorienting and takes work to undo; an
    accidental scroll reverses itself."""
    assert wheel_action(Qt.ControlModifier | Qt.AltModifier) == SCROLL_VERTICAL
    assert wheel_action(Qt.MetaModifier) == SCROLL_VERTICAL
    assert wheel_action(Qt.ControlModifier | Qt.ShiftModifier) == SCROLL_VERTICAL


def send_wheel(canvas, dx, dy, modifiers=Qt.NoModifier, pos=QPoint(137, 91)):
    event = QWheelEvent(
        QPointF(pos),
        QPointF(canvas.mapToGlobal(pos)),
        QPoint(0, 0),
        QPoint(dx, dy),
        Qt.NoButton,
        modifiers,
        Qt.NoScrollPhase,
        False,
    )
    canvas.wheelEvent(event)
    return event


def test_ctrl_wheel_zooms(canvas):
    canvas.set_document(make_doc())
    canvas.zoom_actual()
    send_wheel(canvas, 0, 120, Qt.ControlModifier)
    assert canvas.scale == 1.25  # the ladder's next step, since 125/150/175
    send_wheel(canvas, 0, -120, Qt.ControlModifier)
    assert canvas.scale == 1.0


def test_plain_wheel_scrolls_vertically_and_does_not_zoom(canvas):
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    before_scale = canvas.scale
    before = canvas.verticalScrollBar().value()
    send_wheel(canvas, 0, -120)
    assert canvas.scale == before_scale
    assert canvas.verticalScrollBar().value() != before


def test_shift_wheel_scrolls_horizontally(canvas):
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    before = canvas.horizontalScrollBar().value()
    send_wheel(canvas, 0, -120, Qt.ShiftModifier)
    assert canvas.horizontalScrollBar().value() != before


def test_a_horizontal_trackpad_tilt_does_not_zoom_out(canvas):
    """angleDelta().y() == 0 with a non-zero x() is a sideways swipe. An
    earlier prototype treated it as zoom-out, so a sideways gesture
    zooms, baffling in use."""
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    before = canvas.scale
    send_wheel(canvas, 120, 0, Qt.ControlModifier)
    assert canvas.scale == before


def test_a_horizontal_tilt_still_scrolls_sideways(canvas):
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    before = canvas.horizontalScrollBar().value()
    send_wheel(canvas, -120, 0, Qt.ShiftModifier)
    assert canvas.horizontalScrollBar().value() != before


PLAIN_ZOOMS = {"plain": ZOOM, "ctrl": ZOOM, "shift": SCROLL_HORIZONTAL, "alt": ZOOM}


def test_a_canvas_starts_on_the_default_wheel_bindings(canvas):
    assert canvas.wheel_bindings == {
        slot: wheel_action(modifier)
        for slot, modifier in zip(
            WHEEL_SLOTS,
            (Qt.NoModifier, Qt.ControlModifier, Qt.ShiftModifier, Qt.AltModifier),
            strict=True,
        )
    }


def test_rebinding_the_plain_wheel_to_zoom_makes_the_wheel_zoom(canvas):
    """Every other wheel test passes against the module default, so only this
    one sees whether `wheelEvent` reads the canvas's own bindings."""
    canvas.set_document(make_doc())
    canvas.zoom_actual()
    canvas.set_wheel_bindings(PLAIN_ZOOMS)
    assert canvas.wheel_bindings == PLAIN_ZOOMS
    send_wheel(canvas, 0, 120)
    assert canvas.scale == 1.25


def test_rebinding_one_canvas_leaves_another_scrolling(canvas, qapp):
    other = CanvasWidget()
    other.resize(*VIEWPORT)
    other.show()
    qapp.processEvents()
    try:
        canvas.set_wheel_bindings(PLAIN_ZOOMS)
        other.set_document(make_doc(w=512, h=512))
        other.zoom_actual()
        before_scale = other.scale
        before = other.verticalScrollBar().value()
        send_wheel(other, 0, -120)
        assert other.scale == before_scale
        assert other.verticalScrollBar().value() != before
    finally:
        other.hide()
        other.deleteLater()


def test_an_unlisted_combination_scrolls_whatever_the_slots_hold():
    """Chaining the fallback to a slot it contains would make a Ctrl+Alt+wheel
    slip zoom."""
    bindings = bindings_from_slots(PLAIN_ZOOMS)
    assert wheel_action(Qt.NoModifier, bindings) == ZOOM
    assert wheel_action(Qt.AltModifier, bindings) == ZOOM
    assert wheel_action(Qt.ControlModifier | Qt.AltModifier, bindings) == SCROLL_VERTICAL


def recording_size_handler(canvas, result=True):
    """Install a tool-size handler on `canvas` that records each call's steps."""
    calls = []

    def handler(steps):
        calls.append(steps)
        return result

    canvas.set_tool_size_handler(handler)
    return calls


@pytest.mark.parametrize(
    ("dx", "dy", "steps"),
    [(120, 0, 1), (-120, 0, -1), (0, 120, 1), (0, -120, -1)],
    ids=["xcb-up", "xcb-down", "unswapped-up", "unswapped-down"],
)
def test_alt_wheel_resizes_the_tool_on_whichever_axis_carries_the_notch(
    canvas, dx, dy, steps
):
    """Qt's xcb plugin moves an Alt+wheel notch onto the horizontal axis;
    other platforms leave it vertical. Both must read the same way."""
    calls = recording_size_handler(canvas)
    event = send_wheel(canvas, dx, dy, Qt.AltModifier)
    assert calls == [steps]
    assert event.isAccepted()


def test_the_larger_axis_picks_the_direction_of_an_alt_notch(canvas):
    """A trackpad's jitter on the minor axis must not flip the step."""
    calls = recording_size_handler(canvas)
    send_wheel(canvas, 120, -8, Qt.AltModifier)
    send_wheel(canvas, 6, -120, Qt.AltModifier)
    assert calls == [1, -1]


def test_a_tool_size_notch_is_consumed_even_when_nothing_changes(canvas):
    """At a bound, or with a tool that has no size, the handler changes
    nothing; letting the notch through would scroll something instead."""
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    calls = recording_size_handler(canvas, result=False)
    bars = (canvas.horizontalScrollBar(), canvas.verticalScrollBar())
    before = tuple(bar.value() for bar in bars)
    event = send_wheel(canvas, -120, 0, Qt.AltModifier)
    assert calls == [-1]
    assert event.isAccepted()
    assert tuple(bar.value() for bar in bars) == before
    assert canvas.scale == 1.0


def test_a_tool_size_notch_with_no_handler_is_left_alone(canvas):
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    bars = (canvas.horizontalScrollBar(), canvas.verticalScrollBar())
    before = tuple(bar.value() for bar in bars)
    event = send_wheel(canvas, 120, 0, Qt.AltModifier)
    assert not event.isAccepted()
    assert tuple(bar.value() for bar in bars) == before


def test_tool_size_bound_to_the_plain_wheel_reads_the_vertical_axis(canvas):
    """Without Alt the notch is vertical, and a sideways tilt is ignored, the
    same guard zoom has."""
    canvas.set_wheel_bindings({**canvas.wheel_bindings, "plain": TOOL_SIZE})
    calls = recording_size_handler(canvas)
    send_wheel(canvas, 0, 120)
    tilt = send_wheel(canvas, 120, 0)
    assert calls == [1]
    assert not tilt.isAccepted()


def test_alt_bound_to_zoom_zooms_on_the_swapped_axis(canvas):
    canvas.set_document(make_doc())
    canvas.zoom_actual()
    canvas.set_wheel_bindings({**canvas.wheel_bindings, "alt": ZOOM})
    send_wheel(canvas, 120, 0, Qt.AltModifier)
    assert canvas.scale == 1.25


def send_mouse(canvas, kind, pos, button=Qt.NoButton, buttons=Qt.NoButton):
    event = QMouseEvent(kind, QPointF(pos), button, buttons, Qt.NoModifier)
    handler = {
        QEvent.MouseButtonPress: canvas.mousePressEvent,
        QEvent.MouseMove: canvas.mouseMoveEvent,
        QEvent.MouseButtonRelease: canvas.mouseReleaseEvent,
    }[kind]
    handler(event)
    return event


def test_middle_drag_pans(canvas):
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    before = (
        canvas.horizontalScrollBar().value(),
        canvas.verticalScrollBar().value(),
    )
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(200, 150), Qt.MiddleButton)
    assert canvas._panning
    send_mouse(
        canvas, QEvent.MouseMove, QPoint(170, 130), Qt.NoButton, Qt.MiddleButton
    )
    after = (
        canvas.horizontalScrollBar().value(),
        canvas.verticalScrollBar().value(),
    )
    assert after != before
    send_mouse(canvas, QEvent.MouseButtonRelease, QPoint(170, 130), Qt.MiddleButton)
    assert not canvas._panning


def test_a_second_button_pressed_mid_pan_is_swallowed(canvas):
    """Starting a tool stroke underneath a pan places a stroke the user never
    intended."""
    canvas.set_document(make_doc())
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(200, 150), Qt.MiddleButton)
    event = send_mouse(
        canvas, QEvent.MouseButtonPress, QPoint(200, 150), Qt.LeftButton,
        Qt.MiddleButton,
    )
    assert event.isAccepted()
    assert canvas._panning  # still the middle-button pan, unchanged


def test_leave_event_closes_an_open_pan(canvas):
    """A drag that ends outside the widget never delivers a release, and a pan
    left on would grab every later mouse move."""
    canvas.set_document(make_doc())
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(200, 150), Qt.MiddleButton)
    assert canvas._panning
    canvas.leaveEvent(QEvent(QEvent.Leave))
    assert not canvas._panning


def test_mouse_move_emits_the_cursor_readout(canvas):
    canvas.set_document(make_doc())
    canvas.zoom_actual()
    canvas.centerOn(0.0, 0.0)
    seen = []
    canvas.cursor_position_changed.connect(lambda x, y, i: seen.append((x, y, i)))
    centre = QPoint(canvas.viewport().width() // 2, canvas.viewport().height() // 2)
    send_mouse(canvas, QEvent.MouseMove, centre)
    assert seen == [(0, 0, True)]


def test_leaving_reports_the_cursor_as_outside(canvas):
    canvas.set_document(make_doc())
    seen = []
    canvas.cursor_position_changed.connect(lambda x, y, i: seen.append(i))
    canvas.leaveEvent(QEvent(QEvent.Leave))
    assert seen == [False]


def test_a_wheel_scroll_under_a_still_pointer_moves_the_cursor_readout(canvas):
    """A scroll moves the image under a pointer that has not moved, so the
    readout has to follow it rather than wait for the next mouse move."""
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    point = QPoint(137, 91)
    send_mouse(canvas, QEvent.MouseMove, point)
    seen = []
    canvas.cursor_position_changed.connect(lambda x, y, i: seen.append((x, y, i)))
    before = canvas.image_position(point)
    send_wheel(canvas, 0, -120, pos=point)
    after = canvas.image_position(point)
    assert after[1] != before[1]
    assert seen and seen[-1] == after


def test_a_centre_anchored_zoom_moves_the_cursor_readout_off_centre(canvas):
    """Zoom In from the keyboard or a menu anchors on the viewport centre, so
    an off-centre pointer ends up over another pixel without moving."""
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    point = QPoint(40, 30)
    send_mouse(canvas, QEvent.MouseMove, point)
    seen = []
    canvas.cursor_position_changed.connect(lambda x, y, i: seen.append((x, y, i)))
    before = canvas.image_position(point)
    canvas.zoom_in()
    after = canvas.image_position(point)
    assert after != before
    assert seen and seen[-1] == after


def test_no_readout_follows_a_scroll_once_the_pointer_has_left(canvas):
    """With no hover point there is nothing under the pointer to describe."""
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    send_mouse(canvas, QEvent.MouseMove, QPoint(137, 91))
    canvas.leaveEvent(QEvent(QEvent.Leave))
    seen = []
    canvas.cursor_position_changed.connect(lambda x, y, i: seen.append((x, y, i)))
    send_wheel(canvas, 0, -120)
    canvas.zoom_in()
    assert seen == []


# ----------------------------------------------------------------------
# Resize
# ----------------------------------------------------------------------


def test_resizing_recomputes_the_overscroll_margin(canvas, qapp):
    """The margin is defined in viewport terms, so a window resize changes it.
    Without a resizeEvent the margin is stale and content drifts against the
    scrollbars as the window changes size."""
    canvas.set_document(make_doc())
    canvas.zoom_actual()
    before = canvas.scene().sceneRect()
    canvas.resize(800, 600)
    qapp.processEvents()
    assert canvas.scene().sceneRect() != before
    assert canvas.scene().sceneRect().width() > before.width()


# ----------------------------------------------------------------------
# Document size sync (whole-image geometry)
# ----------------------------------------------------------------------


def test_sync_document_size_rebuilds_the_scene_rect_when_the_size_shrinks(
    canvas, qapp
):
    """What a crop, a canvas resize, a resize, a rotate, or an undo of any of
    them leaves for the canvas to react to: the document's own `size` moves
    under a compositor `sync_document_size` never rebuilds on its own."""
    doc = make_doc(w=200, h=150)
    canvas.set_document(doc)
    canvas.set_zoom_index(canvas.zoom_index + 2)
    scale_before = canvas.scale
    scene_before = canvas.scene().sceneRect()

    doc.size = Size(50, 40)
    canvas.sync_document_size()

    assert canvas.scale == scale_before, "the zoom level itself must not move"
    scene_after = canvas.scene().sceneRect()
    assert scene_after != scene_before
    assert scene_after.width() < scene_before.width()
    assert scene_after.height() < scene_before.height()


def test_sync_document_size_does_nothing_when_the_size_is_unchanged(canvas, qapp):
    """Most calls: `_after_history_change` runs after every edit, most of
    which never touch size. A rebuild on every one of them would jitter the
    overscroll margin and nudge the scroll position for no reason."""
    doc = make_doc(w=200, h=150)
    canvas.set_document(doc)
    canvas.set_zoom_index(canvas.zoom_index + 1)
    qapp.processEvents()
    hbar, vbar = canvas.horizontalScrollBar(), canvas.verticalScrollBar()
    hbar.setValue(hbar.maximum())
    vbar.setValue(vbar.maximum())
    scene_before = canvas.scene().sceneRect()
    h_before, v_before = hbar.value(), vbar.value()

    canvas.sync_document_size()

    assert canvas.scene().sceneRect() == scene_before
    assert hbar.value() == h_before
    assert vbar.value() == v_before


def test_sync_document_size_leaves_the_scroll_within_the_new_range(canvas, qapp):
    doc = make_doc(w=400, h=300)
    canvas.set_document(doc)
    canvas.zoom_actual()
    hbar, vbar = canvas.horizontalScrollBar(), canvas.verticalScrollBar()
    hbar.setValue(hbar.maximum())
    vbar.setValue(vbar.maximum())

    doc.size = Size(20, 15)
    canvas.sync_document_size()

    assert hbar.value() <= hbar.maximum()
    assert vbar.value() <= vbar.maximum()


def test_sync_document_size_with_no_document_does_not_raise(canvas):
    canvas.sync_document_size()
    assert canvas.document is None


def test_sync_document_size_updates_image_size_without_a_paint(canvas, qapp):
    """`CanvasItem.boundingRect()` reads `image_size`, which otherwise only
    reallocates lazily inside `composite()` at paint time. Left lazy, a crop
    or resize would sit invisible until something unrelated (zooming) forced
    a full repaint, since Qt's own `update()` is scheduled against the item's
    *current* (still stale) bounding rect. This asserts the eager half
    directly, with no `paintEvent` anywhere in the test, which is the only
    way to tell "fixed" from "happens to work because the test also paints"."""
    doc = make_doc(w=200, h=150)
    canvas.set_document(doc)
    assert canvas.image_size == Size(200, 150)

    doc.size = Size(50, 40)
    canvas.sync_document_size()

    assert canvas.image_size == Size(50, 40)


# ----------------------------------------------------------------------
# Grid
# ----------------------------------------------------------------------


def test_grid_is_off_by_default_and_toggles(canvas):
    assert canvas.grid_enabled is False
    canvas.set_grid_enabled(True)
    assert canvas.grid_enabled is True
    canvas.set_grid_enabled(False)
    assert canvas.grid_enabled is False


def test_the_grid_changes_rendered_output_only_above_the_threshold(canvas, qapp):
    """PIXEL_GRID_MIN_SCALE is a real threshold, not a decoration: below it the
    grid must not be drawn at all, or it would swallow the image."""
    from daubed.ui.canvas_widget import PIXEL_GRID_MIN_SCALE

    canvas.set_document(make_doc(w=64, h=48, stripe=True))
    below = max(i for i, s in enumerate(ZOOM_STEPS) if s < PIXEL_GRID_MIN_SCALE)
    above = min(i for i, s in enumerate(ZOOM_STEPS) if s >= PIXEL_GRID_MIN_SCALE)

    def render_at(index, grid):
        canvas.set_grid_enabled(grid)
        canvas._ladder.set_index(index)
        canvas._apply_scale()
        canvas.center_on_image()
        qapp.processEvents()
        return render_to_image(canvas)

    assert render_at(below, True) == render_at(below, False)
    assert render_at(above, True) != render_at(above, False)


# ----------------------------------------------------------------------
# The hard cases, on the real widget
# ----------------------------------------------------------------------


def test_the_hard_cases_render_through_the_widget(canvas, qapp):
    """The end of the display path, on the generated hard-case files."""
    from daubed.io import png_doc
    from tests import hard_cases

    paths = hard_cases.paths()
    assert len(paths) >= hard_cases.MIN_FILES
    for path in paths:
        doc = png_doc.load(path)
        canvas.set_document(doc)
        qapp.processEvents()
        image = render_to_image(canvas)
        assert not image.isNull()
        assert canvas.image_size == doc.size
        assert isinstance(doc.offsets, (Point, type(None)))


# ----------------------------------------------------------------------
# The selection overlay
#
# The property this section exists for is the one the bounding rect controls:
# an outline is drawn *on* the selection boundary, so half its hairline falls
# outside the image extent, and an item is clipped to its own bounding rect.
# Before the margin, every selection touching an image edge silently lost that
# half.
# ----------------------------------------------------------------------


def test_a_canvas_with_no_selection_shows_none(qapp):
    """Not the same as a selection of nothing: see the model."""
    assert CanvasWidget().selection is None


def test_setting_a_selection_grows_the_item_bounding_rect(canvas):
    """Qt's contract: an item does not paint outside the rect it declares, and
    a selection outline lands one device pixel past the last image pixel.

    **Not a defect being fixed**: see SELECTION_OVERLAY_MARGIN. Reverting
    this growth was measured to change nothing on screen under any viewport
    update mode, which is why the contract is asserted directly below rather
    than inferred from a render."""
    canvas.set_document(make_doc())
    before = canvas._item.boundingRect()

    canvas.set_selection(Selection.from_rect(Rect(0, 0, 10, 10)))
    after = canvas._item.boundingRect()

    assert after.width() == before.width() + 2 * SELECTION_OVERLAY_MARGIN
    assert after.height() == before.height() + 2 * SELECTION_OVERLAY_MARGIN
    assert after.left() == before.left() - SELECTION_OVERLAY_MARGIN


def test_clearing_the_selection_returns_the_bounding_rect_to_the_image(canvas):
    canvas.set_document(make_doc())
    plain = canvas._item.boundingRect()
    canvas.set_selection(Selection.from_rect(Rect(0, 0, 10, 10)))
    canvas.set_selection(None)
    assert canvas._item.boundingRect() == plain


def test_a_preview_grows_the_bounding_rect_too(canvas):
    """A band being dragged reaches the image edge just as often as a
    committed selection does, and usually sooner."""
    canvas.set_document(make_doc())
    before = canvas._item.boundingRect()
    canvas.set_selection_preview(Selection.from_rect(Rect(0, 0, 10, 10)))
    assert canvas._item.boundingRect().width() > before.width()


def test_an_edge_touching_selection_paints_outside_the_image_extent(canvas, qapp):
    """Where the outline actually lands, measured rather than reasoned about.

    A selection covering the whole 16x16 image draws its left edge *on* the
    first image column and its right edge one column past the last, so the
    ink is at both the image's own left edge and one pixel outside its right.
    That asymmetry is Qt drawing a rect's boundary lines at the coordinates
    given, and it is why the item declares a margin at all.

    The selection is drawn past `paint()`'s document-half early return rather
    than inside it, which is why a band on the image boundary still gets its
    outer half-hairline."""
    canvas.set_document(make_doc(w=16, h=16))
    canvas.zoom_actual()
    canvas.center_on_image()
    # The wash is turned off so this measures the *outline* and nothing else.
    # With it on, every column inside the selection changes too and the scan
    # below stops being able to say where the boundary landed.
    canvas.set_shade_colour(None)
    qapp.processEvents()

    origin = canvas.mapFromScene(QPointF(0.0, 0.0))
    row = origin.y() + 8
    plain = render_to_image(canvas)
    canvas.set_selection(Selection.from_rect(Rect(0, 0, 16, 16)))
    qapp.processEvents()
    with_ants = render_to_image(canvas)

    changed = [
        x
        for x in range(plain.width())
        if plain.pixel(x, row) != with_ants.pixel(x, row)
    ]
    assert changed == [origin.x(), origin.x() + 16]


def test_the_item_never_paints_outside_its_own_bounding_rect(canvas):
    """Qt's contract, asserted directly because no render can show it.

    Painting outside the declared rect is not permitted, and the consequence
    is stale pixels in whatever region was not repainted: a defect that
    appears when the viewport update mode changes rather than when this code
    does. The extent outline frames the image from just outside and is always
    drawn, so its reach has to fit with nothing selected. A selection outline
    is stroked on the boundary and reaches as far, so the same extreme has to
    fit with one; with the ring on, the ring itself is what has to fit, and it
    is nine times the area the rect reported a moment earlier."""
    canvas.set_document(make_doc(w=16, h=16))

    painted = QRectF(0.0, 0.0, 16.0, 16.0)
    # One device pixel of hairline either side, at the coarsest zoom the ladder
    # offers: the worst case the constant is sized for.
    slack = 1.0 / ZOOM_STEPS[0]
    reach = painted.adjusted(-slack, -slack, slack, slack)
    assert canvas._item.boundingRect().contains(reach)

    canvas.set_selection(Selection.from_rect(Rect(0, 0, 16, 16)))
    assert canvas._item.boundingRect().contains(reach)

    tile_both(canvas)
    tiled = QRectF(-16.0, -16.0, 48.0, 48.0)
    assert canvas._item.boundingRect().contains(
        tiled.adjusted(-slack, -slack, slack, slack)
    )

    # The mirror knobs, with nothing selected: the usual state, and the one
    # an early return for "no overlay" would skip. Their reach is read from
    # the geometry the paint uses, at the coarsest zoom, plus the backing
    # pen and a hairline, never from the margin constant itself.
    canvas.set_tiling_enabled(False)
    canvas.set_selection(None)
    canvas.set_symmetry(Symmetry(horizontal=True, vertical=True))
    pen = (canvas_widget_module.MIRROR_KNOB_PEN_PX / 2.0 + 1.0) / ZOOM_STEPS[0]
    knobs = canvas._item._mirror_knobs(ZOOM_STEPS[0])
    assert len(knobs) == 4
    for _axis, _end, rect in knobs:
        assert canvas._item.boundingRect().contains(rect.adjusted(-pen, -pen, pen, pen))

    # Sprite Check marks, nothing else on: at 1/32 a corner pixel's box is
    # 9 device pixels across, far past the image, the selected one's pen wider.
    canvas.set_symmetry(NO_SYMMETRY)
    corners = [Rect(0, 0, 1, 1), Rect(15, 15, 1, 1), Rect(0, 15, 1, 1)]
    canvas.set_check_marks(corners, corners[0])
    coarsest = ZOOM_STEPS[0]
    boxes, current = canvas._item._check_mark_boxes(coarsest)
    assert len(boxes) == 3 and current is not None
    assert current.width() * coarsest == pytest.approx(canvas_widget_module.CHECK_MARK_MIN_PX)
    pen = (canvas_widget_module.CHECK_MARK_CURRENT_PEN_PX / 2.0 + 1.0) / coarsest
    for box in [*boxes, current]:
        assert canvas._item.boundingRect().contains(box.adjusted(-pen, -pen, pen, pen))
    canvas.set_check_marks(())
    assert canvas._item.boundingRect().contains(reach)
    assert not canvas._item.boundingRect().contains(boxes[0])


def test_the_ants_only_run_while_something_is_selected(canvas):
    """Every tick repaints the whole viewport, so a timer left running is a
    repaint eight times a second on an idle editor with a document open."""
    canvas.set_document(make_doc())
    assert not canvas.ants_running

    canvas.set_selection(Selection.from_rect(Rect(1, 1, 4, 4)))
    assert canvas.ants_running

    canvas.set_selection(None)
    assert not canvas.ants_running


def test_an_empty_selection_does_not_start_the_ants(canvas):
    canvas.set_document(make_doc())
    canvas.set_selection(Selection.from_rect(Rect(2, 2, 0, 0)))
    assert not canvas.ants_running


def test_a_preview_alone_does_not_start_the_ants(canvas):
    """An uncommitted band is drawn plain: two animated outlines during a drag
    would be hard to tell apart, and a band should read as provisional."""
    canvas.set_document(make_doc())
    canvas.set_selection_preview(Selection.from_rect(Rect(1, 1, 4, 4)))
    assert not canvas.ants_running


def test_the_ant_phase_wraps_at_the_pattern_period(canvas):
    canvas.set_document(make_doc())
    canvas.set_selection(Selection.from_rect(Rect(1, 1, 4, 4)))
    for _ in range(SELECTION_ANT_DASH * 2):
        canvas._step_ants()
    assert canvas._ant_phase == 0


def test_stepping_the_ants_changes_what_is_drawn(canvas, qapp):
    """Otherwise the timer would be running for nothing: a phase stored but
    never reaching the pen looks identical to a working animation in every
    test that does not render."""
    canvas.set_document(make_doc(w=16, h=16))
    canvas.zoom_actual()
    canvas.center_on_image()
    canvas.set_selection(Selection.from_rect(Rect(2, 2, 12, 12)))
    qapp.processEvents()
    first = render_to_image(canvas)

    canvas._step_ants()
    canvas._step_ants()
    qapp.processEvents()
    second = render_to_image(canvas)

    assert first != second


def test_changing_document_drops_the_previous_selection(canvas):
    """The overlay belongs to the document that was open, and the incoming one
    need not even contain those coordinates."""
    canvas.set_document(make_doc())
    canvas.set_selection(Selection.from_rect(Rect(1, 1, 40, 40)))
    canvas.set_selection_preview(Selection.from_rect(Rect(1, 1, 4, 4)))

    canvas.set_document(make_doc(w=8, h=8))
    assert canvas.selection is None
    assert canvas.selection_preview is None
    assert not canvas.ants_running


def test_a_new_document_carrying_a_selection_shows_it(canvas):
    doc = make_doc()
    doc.selection = Selection.from_rect(Rect(1, 1, 4, 4))
    canvas.set_document(doc)
    assert canvas.selection == doc.selection
    assert canvas.ants_running


def test_closing_the_document_stops_the_ants(canvas):
    canvas.set_document(make_doc())
    canvas.set_selection(Selection.from_rect(Rect(1, 1, 4, 4)))
    canvas.set_document(None)
    assert not canvas.ants_running


# ----------------------------------------------------------------------
# The tool-tick timer (`Tool.tick_interval_ms`/`on_tick`): a spray can's seam
# ----------------------------------------------------------------------


class FakeTickingTool(Tool):
    """A minimal ticking tool: the seam under test, not a real dab."""

    name = "fake-ticking"
    tick_interval_ms = 5
    wants_secondary_drag = True

    def __init__(self) -> None:
        self.ticks: list[tuple[int, int, int]] = []

    def on_tick(self, ctx, x, y, modifiers=0) -> None:
        self.ticks.append((x, y, modifiers))


class FakeNonTickingTool(Tool):
    name = "fake-non-ticking"


def _tool_canvas(canvas, tool):
    from daubed.tools.base import ToolContext

    doc = make_doc()
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    canvas.set_tool(tool)
    return canvas


def test_a_ticking_tool_starts_the_timer_on_press(canvas):
    tool = FakeTickingTool()
    _tool_canvas(canvas, tool)
    assert not canvas.tick_running
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton)
    assert canvas.tick_running


def test_a_non_ticking_tool_never_starts_the_timer(canvas):
    _tool_canvas(canvas, FakeNonTickingTool())
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton)
    assert not canvas.tick_running


def test_releasing_stops_the_tick_timer(canvas):
    _tool_canvas(canvas, FakeTickingTool())
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton)
    assert canvas.tick_running
    send_mouse(canvas, QEvent.MouseButtonRelease, QPoint(5, 5), Qt.LeftButton)
    assert not canvas.tick_running


def test_escape_mid_tick_stops_the_timer(canvas):
    _tool_canvas(canvas, FakeTickingTool())
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton)
    assert canvas.tick_running
    canvas.keyPressEvent(
        QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    )
    assert not canvas.tick_running


def test_escape_mid_spray_discards_every_pixel_the_ticks_laid(canvas):
    """The real Spray rather than the fake: a held stroke that has already
    painted over several ticks is put back whole, and records nothing."""
    from daubed.tools.base import ToolContext
    from daubed.tools.spray import SprayTool

    doc = make_doc()
    before = doc.layers[0].pixels.copy()
    tool = SprayTool()
    tool.set_option("flow", 60)
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    canvas.set_tool(tool)
    canvas.zoom_actual()
    at = canvas.mapFromScene(QPointF(20.5, 20.5))

    send_mouse(canvas, QEvent.MouseButtonPress, at, Qt.LeftButton, Qt.LeftButton)
    for _ in range(5):
        canvas._step_tool_tick()
    assert not np.array_equal(doc.layers[0].pixels, before), "nothing was sprayed"

    canvas.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    send_mouse(canvas, QEvent.MouseButtonRelease, at, Qt.LeftButton)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert not canvas.tick_running


def _gradient_first_drag(canvas):
    """A real Gradient pressed and dragged on the canvas, one tick fired, the
    button still held. Returns (doc, tool, before, at)."""
    from daubed.tools.base import ToolContext
    from daubed.tools.gradient import GradientTool

    doc = make_doc()
    before = doc.layers[0].pixels.copy()
    tool = GradientTool()
    canvas.set_document(doc)
    canvas.set_context_factory(
        lambda: ToolContext(document=doc, palette_index=2, secondary_index=0)
    )
    canvas.set_tool(tool)
    canvas.zoom_actual()

    def at(x, y):
        return canvas.mapFromScene(QPointF(x + 0.5, y + 0.5))

    send_mouse(canvas, QEvent.MouseButtonPress, at(2, 2), Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseMove, at(40, 2), Qt.NoButton, Qt.LeftButton)
    canvas._step_tool_tick()
    assert not np.array_equal(doc.layers[0].pixels, before), "the first drag painted nothing"
    return doc, tool, before, at


def test_escape_mid_first_gradient_drag_restores_what_the_ticks_painted(canvas):
    doc, tool, before, at = _gradient_first_drag(canvas)

    canvas.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    send_mouse(canvas, QEvent.MouseButtonRelease, at(40, 2), Qt.LeftButton)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert not canvas.tool_is_live
    assert not canvas.tick_running


def test_focus_out_mid_first_gradient_drag_keeps_it_live_and_whole(canvas):
    """The first drag is live from the press, so losing focus leaves its
    ticked pixels and its `original` alone; the release still lands, and
    Escape afterwards still puts the layer back exactly."""
    doc, tool, before, at = _gradient_first_drag(canvas)
    painted = doc.layers[0].pixels.copy()

    canvas.focusOutEvent(QFocusEvent(QFocusEvent.FocusOut))

    assert canvas.tool_is_live
    np.testing.assert_array_equal(doc.layers[0].pixels, painted)
    send_mouse(canvas, QEvent.MouseButtonRelease, at(40, 2), Qt.LeftButton)
    np.testing.assert_array_equal(doc.layers[0].pixels, painted)
    assert canvas.tool_is_live
    assert not doc.history.can_undo

    canvas.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_focus_out_mid_tick_stops_the_timer(canvas):
    _tool_canvas(canvas, FakeTickingTool())
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton)
    assert canvas.tick_running
    canvas.focusOutEvent(QFocusEvent(QFocusEvent.FocusOut))
    assert not canvas.tick_running


def test_switching_tools_mid_tick_stops_the_timer(canvas):
    _tool_canvas(canvas, FakeTickingTool())
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton)
    assert canvas.tick_running
    canvas.set_tool(FakeNonTickingTool())
    assert not canvas.tick_running


def test_swapping_the_document_mid_tick_stops_the_timer(canvas):
    _tool_canvas(canvas, FakeTickingTool())
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton)
    assert canvas.tick_running
    canvas.set_document(None)
    assert not canvas.tick_running


def test_calling_the_tick_handler_delivers_the_last_moved_to_position(canvas):
    """The tick reads canvas state seeded at press and updated on move, not a
    fresh event: there is no event driving it."""
    tool = FakeTickingTool()
    _tool_canvas(canvas, tool)
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton)
    send_mouse(
        canvas, QEvent.MouseMove, QPoint(20, 15), Qt.NoButton, Qt.LeftButton
    )
    canvas._step_tool_tick()
    assert tool.ticks[-1][:2] == canvas.image_position(QPoint(20, 15))[:2]


def test_a_right_button_stroke_still_ticks_with_the_secondary_flag(canvas):
    from daubed.tools.base import MOD_SECONDARY

    tool = FakeTickingTool()
    _tool_canvas(canvas, tool)
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.RightButton)
    canvas._step_tool_tick()
    assert tool.ticks[-1][2] & MOD_SECONDARY


def test_a_tick_during_a_pan_paints_nothing_but_the_timer_keeps_running(canvas):
    tool = FakeTickingTool()
    _tool_canvas(canvas, tool)
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton)
    before = len(tool.ticks)

    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(9, 9), Qt.MiddleButton)
    assert canvas._panning
    canvas._step_tool_tick()
    assert len(tool.ticks) == before
    assert canvas.tick_running

    canvas._end_pan()
    canvas._step_tool_tick()
    assert len(tool.ticks) == before + 1


def test_the_first_tick_after_a_pan_lands_at_the_pointer(canvas):
    """Middle-drag mid-spray, then let go of the middle button with the left
    still held. Moves during the pan do not update the tick position, and a
    drag past the end of the scroll range moves the pointer while the image
    stays put, so the next tick has to be re-aimed from where the pointer is
    rather than land on the point the pan started from."""
    tool = FakeTickingTool()
    _tool_canvas(canvas, tool)
    canvas.zoom_actual()
    canvas.center_on_image()
    # Far past the overscroll margin, so the scroll bars stop and the pointer
    # carries on over the image.
    start, end = QPoint(200, 150), QPoint(3200, 2150)
    send_mouse(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    started_at = canvas.image_position(start)[:2]
    send_mouse(
        canvas,
        QEvent.MouseButtonPress,
        start,
        Qt.MiddleButton,
        Qt.LeftButton | Qt.MiddleButton,
    )
    send_mouse(
        canvas, QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton | Qt.MiddleButton
    )
    send_mouse(canvas, QEvent.MouseButtonRelease, end, Qt.MiddleButton, Qt.LeftButton)
    assert not canvas._panning
    under_pointer = canvas.image_position(end)[:2]
    assert under_pointer != started_at, "the pan must have run out of scroll"

    canvas._step_tool_tick()

    assert tool.ticks[-1][:2] == under_pointer
    send_mouse(canvas, QEvent.MouseButtonRelease, end, Qt.LeftButton)


# ----------------------------------------------------------------------
# Escape: two operations behind one key
# ----------------------------------------------------------------------


def test_escape_with_no_stroke_asks_to_deselect(canvas):
    """A request rather than an action: clearing a selection is a recorded
    document edit and the canvas does not own the document."""
    canvas.set_document(make_doc())
    asked = []
    canvas.deselect_requested.connect(lambda: asked.append(True))

    canvas.keyPressEvent(
        QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    )
    assert asked == [True]


def test_escape_mid_stroke_cancels_the_stroke_and_does_not_deselect(canvas):
    """Merging the two would make an interrupted drag throw away the selection
    the user made before it."""
    canvas.set_document(make_doc())
    canvas._stroking = True
    asked, finished = [], []
    canvas.deselect_requested.connect(lambda: asked.append(True))
    canvas.stroke_finished.connect(lambda: finished.append(True))

    canvas.keyPressEvent(
        QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    )
    assert finished == [True]
    assert asked == []


def test_losing_focus_does_not_ask_to_deselect(canvas):
    """Focus loss cancels a stroke; it must not destroy a committed selection,
    or alt-tabbing away would clear the screen."""
    canvas.set_document(make_doc())
    canvas.set_selection(Selection.from_rect(Rect(1, 1, 4, 4)))
    asked = []
    canvas.deselect_requested.connect(lambda: asked.append(True))

    canvas.focusOutEvent(QFocusEvent(QFocusEvent.FocusOut))
    assert asked == []
    assert canvas.selection is not None


# ----------------------------------------------------------------------
# A live tool: the commit paths
#
# **The one thing every path here has to get right is that `_stroking` is the
# wrong flag to ask.** `mouseReleaseEvent` clears it *before* calling
# `on_release`, so the state where a piece is floating after a drag is exactly
# the state where `_stroking` is false: a guard reading it alone returns
# early at precisely the moment there is most to lose.
# ----------------------------------------------------------------------


class FakeLiveTool:
    """A tool holding something, with no pixels involved.

    Deliberately not a `MoveTool`: what is under test is the canvas's commit
    dispatch, and a real tool would make a failure ambiguous between the two.
    """

    name = "fake"
    title = "Fake"

    def __init__(self) -> None:
        self.holding = False
        self.log: list[str] = []

    @property
    def is_live(self) -> bool:
        return self.holding

    @property
    def has_uncommitted_change(self) -> bool:
        """Matches `Tool.has_uncommitted_change`'s own default of `is_live`,
        since this is not a `Tool` subclass and does not inherit it. None of
        the fakes below need `MoveBoundsTool`'s live-at-rest split."""
        return self.holding

    #: `Tool`'s default, restated for the same reason: none of these fakes
    #: ever waits on a dialog.
    is_awaiting_input = False

    def on_press(self, ctx, x, y, modifiers=0) -> None:
        self.holding = True
        self.log.append("press")

    def on_move(self, ctx, x, y, modifiers=0) -> None:
        self.log.append("move")

    def on_release(self, ctx, x, y, modifiers=0) -> None:
        self.log.append("release")

    def nudge(self, ctx, dx, dy) -> bool:
        if not self.holding:
            return False
        self.log.append(f"nudge{dx},{dy}")
        return True

    def undo_step(self, ctx) -> bool:
        """No in-flight step to reverse: matches `Tool.undo_step`'s own
        always-False default, since this is not a `Tool` subclass and does
        not inherit it. `FakeSteppableTool` overrides this for the case
        where a tool has something to step back through."""
        return False

    def redo_step(self, ctx) -> bool:
        """`undo_step`'s always-False twin, for the same reason: this is not a
        `Tool` subclass, so it inherits no default and has to state one."""
        return False

    def can_redo_step(self, ctx) -> bool:
        return False

    def commit(self, ctx) -> None:
        self.holding = False
        self.log.append("commit")

    def on_cancel(self, ctx) -> None:
        self.holding = False
        self.log.append("cancel")

    def discard_for_step_back(self, ctx) -> None:
        """Logged *separately from* `on_cancel` rather than delegating to it,
        which is the whole point of the fake: a test asserting Escape did not
        become redoable needs the two entry points to be distinguishable in
        the log. It still ends the same way, because a discard is a discard."""
        self.holding = False
        self.log.append("discard_for_step_back")

    def forget_step_history(self) -> None:
        """**Silent, unlike the discard above.** This tool holds no step for a
        Redo, so there is nothing here to forget and logging would record a
        non-event, one that lands after every commit, since a tool switch
        does both. `FakeSteppableTool`, which does hold one, logs it."""


class FakeNudgeLiftsTool(FakeLiveTool):
    """A tool that can start its own gesture straight from an arrow key,
    matching `MoveTool`/`MoveBoundsTool`'s nudge-before-anything-is-held
    behaviour, unlike `FakeLiveTool`, whose `nudge` declines until a press
    has already made it live."""

    def nudge(self, ctx, dx, dy) -> bool:
        self.holding = True
        self.log.append(f"nudge{dx},{dy}")
        return True


@pytest.fixture
def live(canvas):
    """A canvas with a live tool that has already taken something on."""
    from daubed.tools.base import ToolContext

    doc = make_doc()
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    tool = FakeLiveTool()
    canvas.set_tool(tool)
    tool.on_press(None, 0, 0)
    return canvas, tool


class FakeSteppableTool(FakeLiveTool):
    """A live tool with exactly one `undo_step` before it needs cancelling:
    `FakeLiveTool` itself deliberately has none, inheriting the base class's
    always-False default, so it alone cannot exercise the "step back first"
    half of `step_back_or_cancel`."""

    def __init__(self) -> None:
        super().__init__()
        self._steps_left = 1
        self._steps_back = 0

    def undo_step(self, ctx) -> bool:
        if self._steps_left <= 0:
            return False
        self._steps_left -= 1
        self._steps_back += 1
        self.log.append("step_back")
        return True

    def redo_step(self, ctx) -> bool:
        if self._steps_back <= 0:
            return False
        self._steps_back -= 1
        self._steps_left += 1
        self.log.append("step_forward")
        return True

    def can_redo_step(self, ctx) -> bool:
        return self._steps_back > 0

    def forget_step_history(self) -> None:
        self._steps_back = 0
        self.log.append("forget")


def test_a_tool_holding_nothing_is_not_live(canvas):
    canvas.set_tool(FakeLiveTool())
    assert canvas.tool_is_live is False


def test_the_canvas_knows_a_tool_is_live_after_the_pointer_is_up(live):
    canvas, tool = live
    canvas._stroking = False  # what mouseReleaseEvent leaves behind
    assert canvas.tool_is_live is True


def test_a_stroke_is_in_progress_only_while_the_button_is_down(canvas, qapp):
    """True through a real drag and false the moment it is released, even
    though the tool is now live: the opposite of `tool_is_live` at exactly the
    point a pending shape waits to be landed."""
    from daubed.tools.base import ToolContext

    class HeldOnRelease(Tool):
        name = "held-on-release"
        title = "Held"

        def __init__(self) -> None:
            super().__init__()
            self.held = False

        @property
        def is_live(self) -> bool:
            return self.held

        def on_release(self, ctx, x, y, modifiers=0) -> None:
            self.held = True

    doc = make_doc(w=16, h=16)
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    canvas.set_tool(HeldOnRelease())
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    assert canvas.stroke_in_progress is False

    def at(x, y):
        return QPointF(canvas.mapFromScene(QPointF(x, y)))

    canvas.mousePressEvent(
        QMouseEvent(QEvent.MouseButtonPress, at(2, 2), Qt.LeftButton, Qt.LeftButton,
                    Qt.NoModifier)
    )
    try:
        assert canvas.stroke_in_progress is True
        canvas.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, at(6, 6), Qt.NoButton, Qt.LeftButton,
                        Qt.NoModifier)
        )
        assert canvas.stroke_in_progress is True
        assert canvas.tool_is_live is False
    finally:
        canvas.mouseReleaseEvent(
            QMouseEvent(QEvent.MouseButtonRelease, at(6, 6), Qt.LeftButton,
                        Qt.NoButton, Qt.NoModifier)
        )
    assert canvas.stroke_in_progress is False
    assert canvas.tool_is_live is True


@pytest.mark.parametrize("live_from_press", [True, False])
def test_a_move_with_the_stroke_button_up_ends_the_stroke_as_its_release(
    canvas, qapp, live_from_press
):
    """A release that went to another window never reaches the canvas. The
    first move without the button is that release: the tool hears one
    `on_release` and no `on_move`, so a bare hover cannot go on drawing. A live
    tool gets there through a focus loss, which leaves its stroke open."""
    from daubed.tools.base import ToolContext

    class Logging(Tool):
        name = "logging"
        title = "Logging"

        def __init__(self) -> None:
            super().__init__()
            self.log: list[str] = []

        @property
        def is_live(self) -> bool:
            return live_from_press and "press" in self.log

        def on_press(self, ctx, x, y, modifiers=0) -> None:
            self.log.append("press")

        def on_move(self, ctx, x, y, modifiers=0) -> None:
            self.log.append("move")

        def on_release(self, ctx, x, y, modifiers=0) -> None:
            self.log.append("release")

    doc = make_doc(w=16, h=16)
    tool = Logging()
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    canvas.set_tool(tool)
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    finished = []
    canvas.stroke_finished.connect(lambda: finished.append(True))

    def at(x, y):
        return QPointF(canvas.mapFromScene(QPointF(x, y)))

    left = Qt.LeftButton
    canvas.mousePressEvent(
        QMouseEvent(QEvent.MouseButtonPress, at(2, 2), left, left, Qt.NoModifier)
    )
    try:
        if live_from_press:
            canvas.focusOutEvent(QFocusEvent(QFocusEvent.FocusOut))
        assert canvas.stroke_in_progress is True
        assert tool.log == ["press"]

        for _ in range(2):
            canvas.mouseMoveEvent(
                QMouseEvent(QEvent.MouseMove, at(6, 6), Qt.NoButton, Qt.NoButton,
                            Qt.NoModifier)
            )

        assert tool.log == ["press", "release"]
        assert canvas.stroke_in_progress is False
        assert finished == [True]
    finally:
        canvas.mouseReleaseEvent(
            QMouseEvent(QEvent.MouseButtonRelease, at(6, 6), left, Qt.NoButton,
                        Qt.NoModifier)
        )
    assert tool.log == ["press", "release"], "the late release was a second one"


def test_losing_focus_leaves_a_live_tool_untouched(live):
    """**Reversed from an earlier draft, on the user's instruction.** A live
    tool used to commit on focus loss; the Paint.NET model this now follows
    resolves a floating piece only on an explicit action, and alt-tabbing away
    and back is not one of those: the piece has nothing to lose by sitting
    exactly as it was until the user returns to it."""
    canvas, tool = live
    canvas._stroking = False

    before = list(tool.log)
    canvas.focusOutEvent(QFocusEvent(QFocusEvent.FocusOut))

    assert tool.log == before, "neither committed nor cancelled: untouched"
    assert tool.holding is True


def test_losing_focus_still_cancels_an_ordinary_stroke(live):
    """The other half of the same branch: a rubber band mid-drag has nothing
    to lose, and cancelling it is what keeps a half-stroke out of history."""
    canvas, tool = live
    tool.holding = False
    canvas._stroking = True

    canvas.focusOutEvent(QFocusEvent(QFocusEvent.FocusOut))

    assert tool.log[-1] == "cancel"


def test_step_back_or_cancel_steps_back_before_cancelling(canvas):
    from daubed.tools.base import ToolContext

    doc = make_doc()
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    tool = FakeSteppableTool()
    canvas.set_tool(tool)
    tool.on_press(None, 0, 0)

    assert canvas.step_back_or_cancel() is True

    assert tool.log[-1] == "step_back"
    assert canvas.tool_is_live is True, "a step back must not also cancel"


def test_step_back_or_cancel_falls_through_once_nothing_is_left_to_step_back(
    canvas,
):
    from daubed.tools.base import ToolContext

    doc = make_doc()
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    tool = FakeSteppableTool()
    canvas.set_tool(tool)
    tool.on_press(None, 0, 0)
    canvas.step_back_or_cancel()  # consumes the tool's one step

    assert canvas.step_back_or_cancel() is True

    assert tool.log[-1] == "discard_for_step_back"
    assert canvas.tool_is_live is False


def test_step_back_or_cancel_cancels_immediately_with_no_step_available(live):
    """`FakeLiveTool` has no `undo_step` override, so it exercises the tool
    that was live before this feature existed: one press, straight to the
    discard."""
    canvas, tool = live
    canvas._stroking = False

    assert canvas.step_back_or_cancel() is True

    assert tool.log[-1] == "discard_for_step_back"
    assert canvas.tool_is_live is False


def test_step_back_or_cancel_with_nothing_live_does_nothing(canvas):
    assert canvas.step_back_or_cancel() is False


def _steppable(canvas):
    """A canvas driving a `FakeSteppableTool`, pressed so it is holding."""
    from daubed.tools.base import ToolContext

    doc = make_doc()
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    tool = FakeSteppableTool()
    canvas.set_tool(tool)
    tool.on_press(None, 0, 0)
    return tool


def test_step_forward_returns_what_the_tool_says_and_reaches_it(canvas):
    tool = _steppable(canvas)
    canvas.step_back_or_cancel()

    assert canvas.step_forward() is True

    assert tool.log[-1] == "step_forward"


def test_step_forward_declines_when_the_tool_has_nothing_to_put_back(canvas):
    tool = _steppable(canvas)

    assert canvas.step_forward() is False

    assert "step_forward" not in tool.log


def test_step_forward_with_no_tool_at_all_does_nothing(canvas):
    assert canvas.step_forward() is False


def test_the_canvas_reports_whether_the_tool_can_step_forward(canvas):
    _steppable(canvas)
    assert canvas.tool_can_step_forward is False

    canvas.step_back_or_cancel()

    assert canvas.tool_can_step_forward is True


def test_tool_can_step_forward_is_false_with_nothing_open(canvas):
    """The state the window refreshes its Undo/Redo items in on File > Close:
    the context factory answers None, and asking the tool anyway would be an
    exception in a menu refresh rather than a greyed item."""
    canvas.set_tool(FakeSteppableTool())
    canvas.set_context_factory(lambda: None)

    assert canvas.tool_can_step_forward is False


def test_a_step_back_discard_is_recorded_but_escape_is_not(canvas):
    """**The positive control on the whole split.** `undo_step` was separated
    from `on_cancel` precisely so Escape and a tool switch could not gain a
    gentler press; recording a redo inside `on_cancel` would have handed them
    a redoable discard instead, which is the same mistake pointed the other
    way. So the two entry points must stay distinguishable at the canvas."""
    tool = _steppable(canvas)
    canvas.step_back_or_cancel()  # consumes the one step, still live

    canvas.step_back_or_cancel()  # the discard
    assert tool.log[-1] == "discard_for_step_back"

    tool.on_press(None, 0, 0)
    canvas.cancel_stroke()  # what Escape and a tool switch reach
    assert tool.log[-1] == "cancel"


def test_switching_tools_leaves_the_outgoing_ones_step_alone(canvas):
    tool = _steppable(canvas)
    canvas.step_back_or_cancel()

    canvas.set_tool(FakeLiveTool())

    assert "forget" not in tool.log
    assert tool.can_redo_step(None) is True


def test_swapping_the_document_tells_the_tool_to_forget(canvas):
    tool = _steppable(canvas)
    canvas.step_back_or_cancel()

    canvas.set_document(make_doc())

    assert "forget" in tool.log
    assert tool.can_redo_step(None) is False


def test_return_is_no_longer_handled_directly_by_the_canvas(live):
    """Enter moved to a real, rebindable `QAction` (`edit-commit` in
    `command_registry.py`). See `test_main_window.py` for the command's own
    logic and `test_settings_dialog.py` for real keyboard delivery to it. The
    canvas's own `keyPressEvent` must not also intercept Return, or a single
    keypress would reach the tool twice: once through the action, once
    through this override."""
    canvas, tool = live
    canvas._stroking = False

    canvas.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Return, Qt.NoModifier))

    assert "commit" not in tool.log


def test_escape_cancels_a_live_tool_outright(live):
    """The user's explicit "get rid of this", and the one place a live tool is
    cancelled rather than committed."""
    canvas, tool = live
    canvas._stroking = False
    asked = []
    canvas.deselect_requested.connect(lambda: asked.append(True))

    canvas.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))

    assert tool.log[-1] == "cancel"
    assert asked == [], "it cancelled rather than falling through to deselect"


def test_switching_tools_commits_what_the_old_one_held(live):
    canvas, tool = live
    canvas._stroking = False

    canvas.set_tool(FakeLiveTool())

    assert tool.log[-1] == "commit"


def test_the_arrow_keys_nudge_a_live_tool(live):
    canvas, tool = live
    canvas._stroking = False

    for key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
        canvas.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, key, Qt.NoModifier))

    assert tool.log[-4:] == ["nudge-1,0", "nudge1,0", "nudge0,-1", "nudge0,1"]


def test_ctrl_arrow_nudges_ten_image_pixels_at_a_time(live):
    """A fixed image-pixel count, not a screen-pixel one: a drag's own reach
    already depends on the zoom, so the fast nudge is what stays useful at
    every step of the ladder without retuning."""
    canvas, tool = live
    canvas._stroking = False

    canvas.keyPressEvent(
        QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Right, Qt.ControlModifier)
    )

    assert tool.log[-1] == "nudge10,0"


def test_the_arrow_keys_are_left_alone_when_nothing_is_live(live):
    """They belong to the view's scrolling the rest of the time, so a canvas
    that swallowed them unconditionally would break panning by keyboard."""
    canvas, tool = live
    tool.holding = False
    before = list(tool.log)

    canvas.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Left, Qt.NoModifier))

    assert tool.log == before


def test_an_arrow_key_reaches_nudge_even_when_the_tool_is_not_yet_live(canvas):
    """**The control for dropping the canvas's own `tool_is_live` gate.**
    Without it, an arrow key over a tool that has not yet lifted or adopted
    anything never reaches `nudge` at all, no matter what `nudge` itself
    would do, which is exactly the state `MoveTool`/`MoveBoundsTool` are in
    the moment before their first press."""
    from daubed.tools.base import ToolContext

    doc = make_doc()
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    tool = FakeNudgeLiftsTool()
    canvas.set_tool(tool)
    assert canvas.tool_is_live is False

    canvas.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Left, Qt.NoModifier))

    assert tool.log == ["nudge-1,0"]
    assert canvas.tool_is_live is True


def test_an_arrow_key_with_the_pencil_active_still_scrolls(canvas):
    """**The control that dropping the `tool_is_live` gate did not break
    fallthrough for every tool that is never live.** `Tool.nudge`'s own
    default answers False, so a pencil stroke in progress must still leave
    the arrow keys to the view rather than the canvas swallowing them on the
    strength of the return value alone."""
    from daubed.tools.base import ToolContext
    from daubed.tools.pencil import PencilTool

    doc = make_doc(w=512, h=512)
    canvas.set_document(doc)
    canvas.zoom_actual()
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    canvas.set_tool(PencilTool())
    before = canvas.verticalScrollBar().value()

    canvas.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Down, Qt.NoModifier))

    assert canvas.tool_is_live is False
    assert canvas.verticalScrollBar().value() != before


def test_committing_with_nothing_live_is_a_no_op(live):
    canvas, tool = live
    tool.holding = False
    before = list(tool.log)

    canvas.commit_tool()

    assert tool.log == before


def test_a_floating_piece_grows_the_items_bounding_rect(canvas):
    """A piece dragged past the edge can be arbitrarily far out, which the
    fixed overlay margin cannot cover, and the symptom of getting this wrong
    is trails in the margin, which reads as a rendering defect."""
    import numpy as np

    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point as GeomPoint
    from daubed.core.layer import PixelKind as Kind

    canvas.set_document(make_doc())
    item = canvas._item
    before = item.boundingRect()

    canvas.set_floating_block(
        PixelBlock(
            pixels=np.zeros((4, 4, 4), dtype=np.uint8),
            kind=Kind.RGBA8,
            origin=GeomPoint(400, 400),
        )
    )

    assert item.boundingRect().contains(before)
    assert item.boundingRect().right() >= 404


def test_a_floating_piece_partly_off_canvas_clips_to_the_visible_portion(canvas):
    """**Live clipping, matching what `clipboard.stamp` will keep at commit.**
    Drawing the unclipped rect while the piece is still moving would show
    pixels the commit is about to discard: the drag and the drop
    disagreeing about where the edge is. A deterministic geometry check
    rather than a rendered one: the decision is a pure function of two rects,
    and asserting it directly is exact where counting ink in a screenshot
    would only be suggestive.
    """
    from PyQt5.QtCore import QRectF

    from daubed.core.geometry import Size as CoreSize

    canvas.set_document(make_doc(w=10, h=10))
    item = canvas._item

    full = QRectF(6.0, 6.0, 8.0, 8.0)  # spans (6,6)-(14,14); doc is 10x10
    regions = item._visible_floating_regions(full, CoreSize(10, 10))

    assert regions is not None
    visible, source = regions
    assert (visible.x(), visible.y(), visible.width(), visible.height()) == (
        6.0,
        6.0,
        4.0,
        4.0,
    )
    assert (source.x(), source.y(), source.width(), source.height()) == (
        0.0,
        0.0,
        4.0,
        4.0,
    )


def test_a_floating_piece_entirely_off_canvas_draws_nothing(canvas):
    from PyQt5.QtCore import QRectF

    from daubed.core.geometry import Size as CoreSize

    canvas.set_document(make_doc(w=10, h=10))
    item = canvas._item

    full = QRectF(20.0, 20.0, 4.0, 4.0)

    assert item._visible_floating_regions(full, CoreSize(10, 10)) is None


def test_a_floating_piece_suppresses_the_committed_ants(canvas):
    """The seam `_paint_selection` actually reads, checked directly rather
    than through a render diff that a coincidentally-overlapping piece could
    pass for the wrong reason."""
    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point as GeomPoint
    from daubed.core.layer import PixelKind as Kind

    canvas.set_document(make_doc())
    item = canvas._item
    canvas.set_selection(Selection.from_rect(Rect(2, 2, 6, 6)))
    assert item._shows_committed_selection is True

    canvas.set_floating_block(
        PixelBlock(
            pixels=np.zeros((2, 2, 4), dtype=np.uint8),
            kind=Kind.RGBA8,
            origin=GeomPoint(30, 30),
        )
    )
    canvas.set_selection_preview(Selection.from_rect(Rect(30, 30, 2, 2)))
    assert item._shows_committed_selection is False, (
        "stale: the piece is nowhere near where the ants would be drawn"
    )

    canvas.set_floating_block(None)
    canvas.set_selection_preview(None)
    assert item._shows_committed_selection is True


def test_a_floating_block_with_no_band_leaves_the_committed_ants_running(canvas):
    """Shapes, Line and Text preview as a floating block with no band of their
    own, so nothing else on screen says where the selection is. Dropping the
    ants for the whole drag left them reading True, False, True, with the timer
    repainting for nothing in the False stretch."""
    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point as GeomPoint
    from daubed.core.layer import PixelKind as Kind

    canvas.set_document(make_doc())
    item = canvas._item
    canvas.set_selection(Selection.from_rect(Rect(2, 2, 6, 6)))

    canvas.set_floating_block(
        PixelBlock(
            pixels=np.zeros((2, 2, 4), dtype=np.uint8),
            kind=Kind.RGBA8,
            origin=GeomPoint(3, 3),
        )
    )

    assert item._shows_committed_selection is True
    assert canvas.ants_running is True


def bounds_frame(x: float, y: float, w: float, h: float):
    """A handle frame over the given rect, built the way the tool builds one."""
    from daubed.core.transform import AffineTransform

    return AffineTransform().applied_to_rect(Rect(int(x), int(y), int(w), int(h)))


def test_a_bounds_frame_suppresses_the_committed_ants(canvas):
    """The double-band case, and not the same state as a floating piece: this
    tool holds no pixels at all, so gating on the block alone would leave the
    crawling ants at the region's old place and the still band at its new one.

    Gated on the frame rather than on "any preview exists", which is the
    tempting generalisation and would break the rect tool's combine modes:
    those depend on seeing the committed selection and the rubber band at once,
    since that pairing is how the user aims an add or a subtract."""
    canvas.set_document(make_doc())
    item = canvas._item
    canvas.set_selection(Selection.from_rect(Rect(2, 2, 6, 6)))
    assert item._shows_committed_selection is True

    canvas.set_transform_frame(bounds_frame(2, 2, 6, 6))
    assert item._shows_committed_selection is False

    canvas.set_transform_frame(None)
    assert item._shows_committed_selection is True


def test_a_rubber_band_still_shows_alongside_the_committed_selection(canvas):
    """The regression the change above must not cause: aiming a combine mode
    means seeing both at once."""
    canvas.set_document(make_doc())
    canvas.set_selection(Selection.from_rect(Rect(2, 2, 6, 6)))
    canvas.set_selection_preview(Selection.from_rect(Rect(4, 4, 6, 6)))
    assert canvas._item._shows_committed_selection is True


@pytest.mark.parametrize("preview", [None, Selection.from_rect(Rect(10, 10, 4, 4))])
def test_replace_preview_hides_only_committed_ink_and_stops_ants(canvas, qapp, preview):
    """Revert: ignore the preview's hide_existing flag in painting or the timer."""
    canvas.set_document(make_doc(w=16, h=16))
    canvas.zoom_actual()
    canvas.set_selection_preview(preview)
    qapp.processEvents()
    preview_only = render_to_image(canvas)
    original = Selection.from_rect(Rect(0, 0, 6, 6))
    canvas.set_selection(original)
    assert canvas.ants_running

    canvas.set_selection_preview(preview, hide_existing=True)

    assert canvas.selection is original
    assert canvas.selection_preview is preview
    assert not canvas._item._shows_committed_selection
    assert not canvas.ants_running
    qapp.processEvents()
    assert render_to_image(canvas) == preview_only

    canvas.set_selection_preview(None)
    assert canvas._item._shows_committed_selection
    assert canvas.ants_running
    qapp.processEvents()
    assert render_to_image(canvas) != preview_only


def test_replace_preview_visibility_alone_invalidates_overlay_geometry(canvas, monkeypatch):
    """Revert: early-return on equal bands, or omit geometry invalidation."""
    canvas.set_document(make_doc(w=16, h=16))
    canvas.set_selection(Selection.from_rect(Rect(0, 0, 6, 6)))
    item = canvas._item
    before = item.boundingRect()
    calls = []
    real_prepare = item.prepareGeometryChange

    def prepare():
        calls.append(item.boundingRect())
        real_prepare()

    monkeypatch.setattr(item, "prepareGeometryChange", prepare)
    canvas.set_selection_preview(None, hide_existing=True)
    assert calls == [before]
    assert item.boundingRect().width() < before.width()
    hidden = item.boundingRect()
    canvas.set_selection_preview(None)
    assert calls == [before, hidden]
    assert item.boundingRect() == before


def test_document_switch_clears_replace_preview_suppression(canvas):
    canvas.set_document(make_doc())
    canvas.set_selection(Selection.from_rect(Rect(0, 0, 6, 6)))
    canvas.set_selection_preview(None, hide_existing=True)
    canvas.set_document(make_doc())
    canvas.set_selection(Selection.from_rect(Rect(1, 1, 3, 3)))
    assert canvas.selection_preview is None
    assert canvas._item._shows_committed_selection
    assert canvas.ants_running


def test_a_bounds_frame_stops_the_ant_timer(canvas):
    """Nothing on screen is animating while a frame is up (the committed ants
    are suppressed and the band that replaces them is deliberately still), so a
    timer left running repaints the whole viewport several times a second for no
    visible change."""
    canvas.set_document(make_doc())
    canvas.set_selection(Selection.from_rect(Rect(2, 2, 6, 6)))
    assert canvas.ants_running is True

    canvas.set_transform_frame(bounds_frame(2, 2, 6, 6))
    assert canvas.ants_running is False

    canvas.set_transform_frame(None)
    assert canvas.ants_running is True


def test_an_off_canvas_bounds_frame_grows_the_item_bounding_rect(canvas):
    """The frame is deliberately not clipped to the document, so that dragging
    a region out and back within one gesture loses nothing, which means its
    rect can move arbitrarily far and the constant overlay margin cannot cover
    it. Painting outside the declared rect leaves stale ink in the margin."""
    canvas.set_document(make_doc(w=16, h=16))
    canvas.set_transform_frame(bounds_frame(-40, -30, 6, 6))
    grown = canvas._item.boundingRect()
    assert grown.left() <= -40.0
    assert grown.top() <= -30.0


def test_the_bounds_frame_never_paints_outside_the_bounding_rect(canvas):
    """The same contract `test_the_item_never_paints_outside_its_own_bounding_
    rect` holds the selection to, for the one overlay that does not use a
    hairline. Three things reach past the quad and the widest of them is what
    has to fit: the backing pen, three device pixels wide; a resize handle
    centred on a corner, sticking out half its own side plus its outline; and
    the rotation grip, a whole stalk beyond the top edge. The margin is applied
    on all four sides because a rotated or flipped frame can put that stalk on
    any of them."""
    from daubed.core.transform import ROTATION_GRIP_PX, ROTATION_STALK_PX
    from daubed.ui.canvas_widget import TRANSFORM_FRAME_PEN_PX, TRANSFORM_HANDLE_PX

    canvas.set_document(make_doc(w=16, h=16))
    canvas.set_transform_frame(bounds_frame(0, 0, 16, 16))

    painted = QRectF(0.0, 0.0, 16.0, 16.0)
    reach_px = max(
        TRANSFORM_FRAME_PEN_PX / 2.0,
        TRANSFORM_HANDLE_PX / 2.0 + 1.0,
        ROTATION_STALK_PX + ROTATION_GRIP_PX / 2.0 + 1.0,
    )
    slack = reach_px / ZOOM_STEPS[0]
    assert canvas._item.boundingRect().contains(
        painted.adjusted(-slack, -slack, slack, slack)
    )


def test_the_bounds_frame_is_actually_drawn(canvas, qapp):
    """Ink, not just state. The frame suppresses the marching ants, so a frame
    that was stored and never painted would read as the selection going inert
    the moment the tool is picked."""
    canvas.set_document(make_doc(w=16, h=16))
    canvas.zoom_actual()
    canvas.center_on_image()
    canvas.set_shade_colour(None)
    qapp.processEvents()
    plain = render_to_image(canvas)

    canvas.set_transform_frame(bounds_frame(2, 2, 8, 8))
    qapp.processEvents()
    framed = render_to_image(canvas)

    changed = sum(
        1
        for x in range(plain.width())
        for y in range(plain.height())
        if plain.pixel(x, y) != framed.pixel(x, y)
    )
    assert changed > 0


def test_the_canvas_translates_a_tool_cursor_name_into_a_qt_shape(canvas):
    """The Qt half of the seam. `tools/` is Qt-free, so a tool names what the
    pointer means and this mapping is the only place that knows what a
    `CursorShape` is, and an unknown name has to resolve to the ordinary
    pointer rather than raise, since the hover path runs on every mouse-move."""
    from daubed.tools.base import Tool, ToolContext
    from daubed.ui.canvas_widget import TOOL_CURSORS

    class Named(Tool):
        """A real `Tool` subclass, not a bare stub: the canvas asks
        `is_live` from `focusOutEvent`, and a duck that lacks it raises inside
        a Qt virtual method, which aborts the interpreter rather than failing
        the test."""

        def __init__(self, name):
            super().__init__()
            self._name = name

        def cursor_at(self, ctx, x, y):
            return self._name

    document = make_doc()
    canvas.set_document(document)
    context = ToolContext(document=document)

    canvas._tool = Named("resize-nwse")
    canvas._apply_tool_cursor(context, 1, 1)
    assert canvas._tool_cursor == TOOL_CURSORS["resize-nwse"]

    canvas._tool = Named("no-such-cursor")
    canvas._apply_tool_cursor(context, 1, 1)
    assert canvas._tool_cursor is None

    canvas._tool = Named(None)
    canvas._apply_tool_cursor(context, 1, 1)
    assert canvas._tool_cursor is None

    # Put the stub back rather than leaving it installed for teardown. It is
    # harmless today, but a tool this fixture never installed is exactly the
    # kind of leak a different test order exercises differently.
    canvas._tool = None


def test_the_right_button_reaches_only_a_tool_that_asked_for_it(canvas):
    """The button means two unrelated things (rotate what a frame is
    holding, or paint the secondary value), so there is nothing coherent to
    hand a tool that has not said which it wants. The four selections are the
    ones still outside, and a right-drag there does nothing at all."""
    from daubed.tools.base import MOD_SECONDARY, Tool, ToolContext

    class Recording(Tool):
        def __init__(self, wants):
            super().__init__()
            self.wants_secondary_drag = wants
            self.presses = []

        def on_press(self, ctx, x, y, modifiers=0):
            self.presses.append(modifiers)

    document = make_doc()
    canvas.set_document(document)
    # A bare canvas has no factory (only the window installs one), and
    # `mousePressEvent` will not dispatch without a context.
    canvas.set_context_factory(lambda: ToolContext(document=document))

    indifferent = Recording(False)
    canvas._tool = indifferent
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(120, 100), Qt.RightButton)
    assert indifferent.presses == [], "a tool that did not ask was handed the button"
    assert not canvas._stroking

    willing = Recording(True)
    canvas._tool = willing
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(120, 100), Qt.RightButton)
    assert willing.presses == [MOD_SECONDARY]

    # And the flag survives the whole stroke, not just the press: a move event
    # reports the buttons *held* and a release the one let go, so neither can
    # be asked which button opened the stroke.
    send_mouse(
        canvas, QEvent.MouseMove, QPoint(130, 110), Qt.NoButton, Qt.RightButton
    )
    send_mouse(canvas, QEvent.MouseButtonRelease, QPoint(130, 110), Qt.RightButton)
    assert not canvas._stroking
    assert canvas._stroke_button == Qt.NoButton
    canvas._tool = None


def test_the_left_button_is_not_marked_as_secondary(canvas):
    from daubed.tools.base import MOD_SECONDARY, Tool, ToolContext

    class Recording(Tool):
        wants_secondary_drag = True

        def __init__(self):
            super().__init__()
            self.presses = []

        def on_press(self, ctx, x, y, modifiers=0):
            self.presses.append(modifiers)

    document = make_doc()
    canvas.set_document(document)
    canvas.set_context_factory(lambda: ToolContext(document=document))
    tool = Recording()
    canvas._tool = tool
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(120, 100), Qt.LeftButton)
    assert tool.presses == [0]
    assert not (tool.presses[0] & MOD_SECONDARY)
    canvas._tool = None


def test_the_two_diagonal_resize_cursors_are_not_the_wrong_way_round():
    """The one way every diagonal cursor could be silently and consistently
    wrong, and the reason the mapping is worth a test of its own.

    `SizeFDiagCursor` and `SizeBDiagCursor` are named for Qt's *forward* and
    *backward* diagonals rather than for any compass direction, so swapping
    them produces cursors that look entirely plausible and point the wrong way
    at every corner, on a rotated frame especially, where nothing else would
    look obviously amiss.

    Settled against Qt's own use of the same naming elsewhere rather than from
    memory: `FDiagPattern` and `BDiagPattern` were rendered and read, and draw
    "\\" and "/" respectively. So the "\\" corners (top-left and
    bottom-right, which the tool calls `nwse`) take the F one.
    """
    from daubed.ui.canvas_widget import TOOL_CURSORS

    assert TOOL_CURSORS["resize-nwse"] == Qt.SizeFDiagCursor
    assert TOOL_CURSORS["resize-nesw"] == Qt.SizeBDiagCursor


def test_a_copying_tool_with_no_source_gets_the_forbidden_pointer():
    """`CloneTool.cursor_at`'s answer has a shape here; unmapped, it would
    silently show the ordinary pointer instead."""
    from daubed.tools.clone import NO_SOURCE_CURSOR
    from daubed.ui.canvas_widget import TOOL_CURSORS

    assert TOOL_CURSORS[NO_SOURCE_CURSOR] == Qt.ForbiddenCursor


def test_the_text_tools_typing_box_gets_the_i_beam():
    from daubed.tools.text import TEXT_CURSOR
    from daubed.ui.canvas_widget import TOOL_CURSORS

    assert TOOL_CURSORS[TEXT_CURSOR] == Qt.IBeamCursor


def test_a_pan_is_not_robbed_of_its_cursor_by_the_hover_path(canvas):
    """An unconditional `unsetCursor` per mouse-move would take the closed hand
    away the instant a pan produced its first move."""
    canvas.set_document(make_doc())
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(200, 150), Qt.MiddleButton)
    assert canvas._panning
    canvas._tool_cursor = Qt.SizeAllCursor

    send_mouse(canvas, QEvent.MouseMove, QPoint(170, 130), Qt.NoButton, Qt.MiddleButton)
    assert canvas._tool_cursor == Qt.SizeAllCursor

    # And the pan giving the cursor back re-asks the tool rather than assuming
    # whatever it had said last is still applied.
    send_mouse(canvas, QEvent.MouseButtonRelease, QPoint(170, 130), Qt.MiddleButton)
    assert canvas._tool_cursor is None


def test_clearing_the_bounds_frame_returns_the_bounding_rect_to_the_image(canvas):
    canvas.set_document(make_doc())
    plain = canvas._item.boundingRect()
    canvas.set_transform_frame(bounds_frame(-40, -30, 6, 6))
    canvas.set_transform_frame(None)
    assert canvas._item.boundingRect() == plain


def test_a_floating_piece_suppresses_the_preview_wash_but_not_its_outline(canvas):
    """The wash says which side of the line is selected: a question a
    floating piece answers by itself, since the pixels the user is placing are
    the ones that moved. Over a piece it only tints the thing being judged.

    Asserted on the seam rather than on rendered ink: a wash is a few alpha
    levels over arbitrary artwork, so a render diff would be measuring the
    picture as much as the overlay."""
    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point as GeomPoint
    from daubed.core.layer import PixelKind as Kind

    canvas.set_document(make_doc())
    item = canvas._item
    canvas.set_selection_preview(Selection.from_rect(Rect(2, 2, 4, 4)))
    assert item._preview_follows_a_floating_piece is False

    canvas.set_floating_block(
        PixelBlock(
            pixels=np.zeros((4, 4, 4), dtype=np.uint8),
            kind=Kind.RGBA8,
            origin=GeomPoint(2, 2),
        )
    )
    assert item._preview_follows_a_floating_piece is True

    # The outline is not what was suppressed: the band still has to say
    # where the piece is, it just stops filling it in.
    assert item._shade_for(None) is None
    preview_paths = item._selection_path(
        canvas.selection_preview, canvas.selection_preview.bounds
    )
    assert not preview_paths.isEmpty()

    canvas.set_floating_block(None)
    assert item._preview_follows_a_floating_piece is False


def test_paint_selection_animates_the_floating_piece_and_not_a_plain_drag(
    canvas, monkeypatch
):
    """Pins the wiring `_preview_follows_a_floating_piece` alone does not:
    that `_paint_selection` actually threads `animated=` and `shade_alpha=`
    through to `_paint_band` correctly for both states, not just that the
    property computes the right boolean."""
    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point as GeomPoint
    from daubed.core.layer import PixelKind as Kind

    canvas.set_document(make_doc())
    item = canvas._item
    calls = []
    monkeypatch.setattr(
        canvas_widget_module.CanvasItem,
        "_paint_band",
        lambda self, painter, selection, *, shade_alpha, animated, exposed, scale: (
            calls.append((shade_alpha, animated))
        ),
    )

    canvas.set_selection_preview(Selection.from_rect(Rect(2, 2, 4, 4)))
    item._paint_selection(painter=None, exposed=QRectF(), scale=1.0)
    assert calls[-1] == (canvas_widget_module.SELECTION_PREVIEW_SHADE_ALPHA, False)

    canvas.set_floating_block(
        PixelBlock(
            pixels=np.zeros((4, 4, 4), dtype=np.uint8),
            kind=Kind.RGBA8,
            origin=GeomPoint(2, 2),
        )
    )
    calls.clear()
    item._paint_selection(painter=None, exposed=QRectF(), scale=1.0)
    assert calls[-1] == (None, True)


def test_a_floating_piece_with_nothing_selected_first_still_animates(canvas):
    """A fresh Paste with nothing selected beforehand leaves the committed
    selection at `None` for as long as the piece floats. `_sync_ant_timer`'s
    original trigger, driven only by that selection, would never start the
    timer for this case, and marching ants that ask to crawl but never move
    are worse than a still band that never claimed to."""
    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point as GeomPoint
    from daubed.core.layer import PixelKind as Kind

    canvas.set_document(make_doc())
    canvas.set_selection(None)
    assert canvas.ants_running is False

    canvas.set_floating_block(
        PixelBlock(
            pixels=np.zeros((4, 4, 4), dtype=np.uint8),
            kind=Kind.RGBA8,
            origin=GeomPoint(2, 2),
        )
    )
    assert canvas.ants_running is True

    canvas.set_floating_block(None)
    assert canvas.ants_running is False


def test_a_document_swap_drops_the_floating_piece_and_the_crosshair(canvas):
    import numpy as np

    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point as GeomPoint
    from daubed.core.layer import PixelKind as Kind

    canvas.set_document(make_doc())
    canvas.set_floating_block(
        PixelBlock(
            pixels=np.zeros((2, 2, 4), dtype=np.uint8),
            kind=Kind.RGBA8,
            origin=GeomPoint(0, 0),
        )
    )
    canvas.set_offset_marker(GeomPoint(3, 3))

    canvas.set_document(make_doc(w=8, h=8))

    assert canvas.floating_block is None
    assert canvas.offset_marker is None


def test_the_floating_piece_actually_reaches_the_screen(canvas, qapp):
    """**A state assertion cannot show this.** Every test above proves the
    block got to the item; only rendering proves the item drew it, and a
    floating piece that is held correctly and painted nowhere looks exactly
    like a tool that did not pick anything up.
    """
    import numpy as np

    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point as GeomPoint
    from daubed.core.layer import PixelKind as Kind

    canvas.set_document(make_doc())
    canvas.zoom_actual()
    qapp.processEvents()
    before = render_to_image(canvas)

    pixels = np.zeros((6, 6, 4), dtype=np.uint8)
    pixels[...] = (255, 0, 255, 255)  # magenta: in no fixture and in no chrome
    canvas.set_floating_block(
        PixelBlock(pixels=pixels, kind=Kind.RGBA8, origin=GeomPoint(2, 2))
    )
    qapp.processEvents()
    after = render_to_image(canvas)

    assert after != before
    magenta = sum(
        after.pixelColor(x, y).getRgb()[:3] == (255, 0, 255)
        for y in range(after.height())
        for x in range(after.width())
    )
    assert magenta >= 30, f"the piece drew {magenta} of its 36 pixels"


# ----------------------------------------------------------------------
# The floating piece's converted window
# ----------------------------------------------------------------------

#: Larger than the 400x300 viewport at 1:1, so the converted window is
#: genuinely smaller than the block, and still only 5 MB of RGBA.
BIG_PIECE = Size(1200, 1000)


def _coded_rgba(size: Size) -> np.ndarray:
    """Opaque RGBA in which every pixel names its own block column and row.

    Mod 251 rather than 256, so a buffer mapped one 256-pixel tile out of
    place cannot alias back onto the right colours.
    """
    ys, xs = np.mgrid[0 : size.h, 0 : size.w]
    pixels = np.empty((size.h, size.w, 4), dtype=np.uint8)
    pixels[..., 0] = xs % 251
    pixels[..., 1] = ys % 251
    pixels[..., 2] = (xs // 251) * 16 + ys // 251
    pixels[..., 3] = 255
    return pixels


def _big_piece(origin=(0, 0)):
    from daubed.core.clipboard import PixelBlock

    return PixelBlock(
        pixels=_coded_rgba(BIG_PIECE), kind=PixelKind.RGBA8, origin=Point(*origin)
    )


def _count_conversions(monkeypatch) -> list:
    """Every RGBA floating conversion from here on, by wrapping the converter."""
    calls = []
    real = canvas_widget_module.pack_premultiplied

    def counting(rgba):
        calls.append(rgba.shape)
        return real(rgba)

    monkeypatch.setattr(canvas_widget_module, "pack_premultiplied", counting)
    return calls


def _paint_item(item, exposed: QRectF, size: Size = BIG_PIECE) -> QImage:
    """One `paint()` of the item at 1:1 with a chosen exposed rect, the way
    an ant tick over part of the view delivers it."""
    from PyQt5.QtWidgets import QStyleOptionGraphicsItem

    image = QImage(size.w, size.h, QImage.Format_ARGB32_Premultiplied)
    image.fill(0)
    option = QStyleOptionGraphicsItem()
    option.exposedRect = exposed
    painter = QPainter(image)
    item.paint(painter, option)
    painter.end()
    return image


def _contains(outer: Rect, inner: Rect) -> bool:
    return outer.intersect(inner) == inner


def test_the_floating_window_at_one_to_one_is_the_screen_not_the_block():
    """The conversion seam, asserted without rendering: a 5000x5000 piece seen
    1:1 through a 986x786 viewport converts about that much, not 25M pixels.
    """
    from daubed.ui.canvas_widget import CanvasItem

    exposed = QRectF(2011.0, 2111.0, 986.0, 786.0)
    for origin in ((0, 0), (-300, 40)):
        block = Rect(origin[0], origin[1], 5000, 5000)
        window, step = CanvasItem._floating_window(
            block, exposed, Size(5000, 5000), 1.0
        )
        assert step == 1
        assert window.area < 2 * 986 * 786, window
        # Block-local, covering every exposed pixel, and none off the document.
        assert _contains(window, Rect(2011, 2111, 986, 786).translated(*(-v for v in origin)))
        assert _contains(
            block.intersect(Rect(0, 0, 5000, 5000)).translated(*(-v for v in origin)),
            window,
        )


def test_the_floating_window_is_quantised_in_the_blocks_own_frame():
    """A Move nudges the block under a still view. On a document-aligned tile
    grid the block-local window then shifts a pixel per mouse-move and never
    fits the cached one; on the block's own grid it stays put for most of a
    tile, which is what lets a drag convert once.
    """
    from daubed.ui.canvas_widget import CanvasItem

    exposed = QRectF(2011.0, 2111.0, 986.0, 786.0)
    first = CanvasItem._floating_window(
        Rect(0, 0, 5000, 5000), exposed, Size(5000, 5000), 1.0
    )
    for nudge in range(1, 12):
        assert (
            CanvasItem._floating_window(
                Rect(nudge, nudge, 5000, 5000), exposed, Size(5000, 5000), 1.0
            )
            == first
        ), nudge


def test_the_floating_buffer_is_the_window_not_the_block(canvas, qapp):
    canvas.set_document(make_doc(w=BIG_PIECE.w, h=BIG_PIECE.h))
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    canvas.set_floating_block(_big_piece())
    qapp.processEvents()
    render_to_image(canvas)

    item = canvas._item
    covered = item._floating_source[3]
    assert item._floating_buffer.size == covered.size
    assert covered.w < BIG_PIECE.w and covered.h < BIG_PIECE.h, covered
    shown = canvas.mapToScene(canvas.viewport().rect()).boundingRect()
    assert _contains(
        covered,
        Rect(
            math.floor(shown.left()),
            math.floor(shown.top()),
            math.ceil(shown.width()),
            math.ceil(shown.height()),
        ),
    )


@pytest.mark.parametrize("kind", [PixelKind.RGBA8, PixelKind.INDEX8])
def test_the_floating_buffer_matches_a_whole_block_numpy_reference(canvas, kind):
    """The slow obviously-correct way: convert the whole block, zero outside
    the mask, *then* cut the window out. The fix slices first, so a mask read
    from the wrong place, or not at all, shows here.

    Every cell outside the lasso converts to something opaque, so a dropped
    mask cannot pass by the leaked pixels happening to be transparent; the
    indexed palette puts its transparent entry at 5, not 0, for the same
    reason.
    """
    from daubed.core.clipboard import PixelBlock
    from daubed.render.buffers import pack_premultiplied

    rng = np.random.default_rng(7)
    height, width = 300, 400
    ys, xs = np.mgrid[0:height, 0:width]
    lasso = (xs - 200) ** 2 + (ys - 150) ** 2 < 140**2
    palette = None
    if kind is PixelKind.INDEX8:
        entries = rng.integers(0, 256, (256, 4), dtype=np.uint8)
        entries[:, 3] = 255
        entries[5, 3] = 0
        entries[10:20, 3] = 90
        palette = Palette(entries=entries, trns_length=256)
        pixels = rng.integers(0, 256, (height, width), dtype=np.uint8)
        pixels[~lasso] = 9
        reference = palette.lut_premul[pixels]
    else:
        pixels = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
        pixels[~lasso, 3] = 255
        reference = pack_premultiplied(pixels)
    reference[~lasso] = 0

    canvas.set_document(make_doc())
    canvas.set_floating_block(
        PixelBlock(
            pixels=pixels, kind=kind, origin=Point(3, 4), palette=palette, mask=lasso
        )
    )
    window = Rect(37, 21, 300, 200)
    expected = reference[window.slices()]
    assert (expected == 0).any() and (expected != 0).any()

    _image, covered, step = canvas._item._floating_image(window, 1)

    assert (covered, step) == (window, 1)
    np.testing.assert_array_equal(canvas._item._floating_buffer.array, expected)


def _feathered_piece(coverage_seed: int, pixels=None):
    """A truecolour piece carrying a feathered coverage with a zero hole, and
    the float64 reference of how it should show: alpha times coverage."""
    from daubed.core.clipboard import PixelBlock
    from daubed.render.buffers import pack_premultiplied

    rng = np.random.default_rng(11)
    height, width = 120, 160
    if pixels is None:
        pixels = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
        pixels[..., 3] = np.where(rng.random((height, width)) < 0.5, 255, 200)
    cover_rng = np.random.default_rng(coverage_seed)
    coverage = cover_rng.integers(1, 256, (height, width), dtype=np.uint8)
    coverage[40:60, 50:90] = 0
    block = PixelBlock(
        pixels=pixels,
        kind=PixelKind.RGBA8,
        origin=Point(3, 4),
        mask=coverage > 0,
        coverage=coverage,
    )
    faded = pixels.copy()
    faded[..., 3] = np.rint(pixels[..., 3] * (coverage / 255.0)).astype(np.uint8)
    return block, pack_premultiplied(faded)


@pytest.mark.parametrize("step", [1, 2])
def test_a_feathered_floating_piece_shows_its_alpha_scaled_by_coverage(canvas, step):
    """A Move of a feathered piece previews its soft edge, not a hard one."""
    block, reference = _feathered_piece(coverage_seed=1)
    before = block.pixels.copy()
    canvas.set_document(make_doc())
    canvas.set_floating_block(block)

    _image, covered, got_step = canvas._item._floating_image(Rect(10, 8, 100, 80), step)

    assert got_step == step
    expected = reference[covered.y : covered.bottom : step, covered.x : covered.right : step]
    np.testing.assert_array_equal(canvas._item._floating_buffer.array, expected)
    assert np.array_equal(block.pixels, before), "the shown block is untouched"


def test_a_change_of_coverage_alone_is_not_served_from_the_floating_cache(
    canvas, monkeypatch
):
    """Two feathered pieces over the same `pixels` and `mask` arrays, differing
    only in coverage: the second must be converted, not served stale."""
    from daubed.core.clipboard import PixelBlock

    first, _ = _feathered_piece(coverage_seed=1)
    _, reference = _feathered_piece(coverage_seed=2, pixels=first.pixels)
    second_coverage = np.random.default_rng(2).integers(
        1, 256, first.coverage.shape, dtype=np.uint8
    )
    second_coverage[40:60, 50:90] = 0
    second = PixelBlock(
        pixels=first.pixels,
        kind=first.kind,
        origin=first.origin,
        mask=first.mask,
        coverage=second_coverage,
    )
    window = Rect(10, 8, 100, 80)
    canvas.set_document(make_doc())
    conversions = _count_conversions(monkeypatch)

    canvas.set_floating_block(first)
    canvas._item._floating_image(window, 1)
    canvas.set_floating_block(second)
    canvas._item._floating_image(window, 1)

    assert len(conversions) == 2
    np.testing.assert_array_equal(
        canvas._item._floating_buffer.array, reference[window.slices()]
    )


def test_a_change_of_palette_alone_is_not_served_from_the_floating_cache(canvas):
    """Two indexed pieces over the same `pixels` and `mask` arrays, differing
    only in palette: what a Move shows after a palette entry is recoloured
    under it. An indexed piece converts through its palette's LUT, so the
    second must be converted, not served in the old colours."""
    from daubed.core.clipboard import PixelBlock

    pixels = np.random.default_rng(5).integers(1, 3, (60, 80), dtype=np.uint8)
    palette = make_doc().palette
    recoloured = palette.with_entry(1, (9, 9, 9, 255))
    first = PixelBlock(
        pixels=pixels, kind=PixelKind.INDEX8, origin=Point(3, 4), palette=palette
    )
    second = PixelBlock(
        pixels=pixels, kind=PixelKind.INDEX8, origin=Point(3, 4), palette=recoloured
    )
    window = Rect(10, 8, 40, 30)
    canvas.set_document(make_doc())

    canvas.set_floating_block(first)
    canvas._item._floating_image(window, 1)
    stale = canvas._item._floating_buffer
    canvas.set_floating_block(second)
    canvas._item._floating_image(window, 1)

    assert canvas._item._floating_buffer is not stale, "the second was converted"
    np.testing.assert_array_equal(
        canvas._item._floating_buffer.array,
        recoloured.lut_premul[pixels[window.slices()]],
    )


def test_an_ant_tick_over_a_sub_rect_reuses_the_converted_window(
    canvas, qapp, monkeypatch
):
    """The ants repaint every 125 ms while a piece floats. A tick exposing
    part of the view asks for a smaller window than the last full paint, and
    that must be served from the buffer already built.
    """
    from daubed.ui.canvas_widget import CanvasItem

    canvas.set_document(make_doc(w=BIG_PIECE.w, h=BIG_PIECE.h))
    item = canvas._item
    block = _big_piece()
    item.set_floating_block(block)
    conversions = _count_conversions(monkeypatch)
    full = QRectF(200.0, 200.0, 600.0, 500.0)
    part = QRectF(300.0, 300.0, 100.0, 100.0)
    # Two different windows, so the second paint is containment, not equality.
    assert CanvasItem._floating_window(
        block.rect, part, BIG_PIECE, 1.0
    ) != CanvasItem._floating_window(block.rect, full, BIG_PIECE, 1.0)

    _paint_item(item, full)
    _paint_item(item, part)

    assert len(conversions) == 1, conversions


def test_a_sub_rect_paint_from_a_larger_buffer_draws_the_right_pixels(canvas):
    """The buffer a reused cache hands back covers more than was asked for,
    so the blit has to be placed from what it covers, not from the request.
    """
    canvas.set_document(make_doc(w=BIG_PIECE.w, h=BIG_PIECE.h))
    item = canvas._item
    block = _big_piece(origin=(7, 5))
    item.set_floating_block(block)
    _paint_item(item, QRectF(200.0, 200.0, 600.0, 500.0))
    image = _paint_item(item, QRectF(300.0, 300.0, 100.0, 100.0))

    wrong = [
        (x, y)
        for y in range(300, 400, 7)
        for x in range(300, 400, 7)
        if image.pixelColor(x, y).getRgb()[:3]
        != tuple(int(v) for v in block.pixels[y - 5, x - 7, :3])
    ]
    assert not wrong, wrong[:5]


def test_a_reused_buffer_moved_past_the_edge_is_still_clipped_to_the_document(
    canvas, monkeypatch
):
    """A cached buffer was clipped to the document where the block was when
    it was built. Nudged right, the same buffer reaches past the edge, and
    the live clip is the only thing keeping those pixels off screen."""
    canvas.set_document(make_doc(w=BIG_PIECE.w, h=BIG_PIECE.h))
    item = canvas._item
    block = _big_piece()
    conversions = _count_conversions(monkeypatch)
    exposed = QRectF(900.0, 700.0, 400.0, 400.0)
    past = Size(BIG_PIECE.w + 100, BIG_PIECE.h + 100)
    item.set_floating_block(block)
    _paint_item(item, exposed, past)
    item.set_floating_block(block.moved_to(Point(20, 20)))
    image = _paint_item(item, exposed, past)

    assert len(conversions) == 1, "the second paint must reuse the first buffer"
    assert qAlpha(image.pixel(BIG_PIECE.w + 10, 900)) == 0
    assert qAlpha(image.pixel(900, BIG_PIECE.h + 10)) == 0
    assert qAlpha(image.pixel(BIG_PIECE.w - 10, 900)) == 255


def _nudge_big_piece(canvas, qapp, monkeypatch, nudges: int):
    """Lift a piece larger than the view at 1:1, then move it a pixel at a time
    over the same `pixels` array, rendering each step, as a Move drag does.
    Returns the block, the conversions and the last frame."""
    canvas.set_document(make_doc(w=BIG_PIECE.w, h=BIG_PIECE.h))
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    block = _big_piece()
    conversions = _count_conversions(monkeypatch)
    shown = canvas.mapToScene(canvas.viewport().rect()).boundingRect()
    frame = None
    for nudge in range(nudges + 1):
        canvas.set_floating_block(block.moved_to(Point(nudge, nudge)))
        qapp.processEvents()
        frame = render_to_image(canvas)
    # The view itself must not have moved, or this measures a pan.
    assert canvas.mapToScene(canvas.viewport().rect()).boundingRect() == shown
    return block, conversions, frame


def test_nudging_a_large_piece_at_one_to_one_converts_it_once(
    canvas, qapp, monkeypatch
):
    """Twelve one-pixel moves, more than the window's 8-pixel margin could
    absorb on its own, so only the tile quantum keeps the cache valid."""
    _block, conversions, _frame = _nudge_big_piece(canvas, qapp, monkeypatch, 12)
    assert len(conversions) == 1, conversions


def test_a_nudged_piece_draws_its_own_pixels_at_its_new_place(
    canvas, qapp, monkeypatch
):
    """The buffer was built with the block at the origin; after twelve moves
    it has to land twelve pixels over, not where it was converted."""
    nudges = 12
    block, _conversions, frame = _nudge_big_piece(canvas, qapp, monkeypatch, nudges)
    shown = canvas.mapToScene(canvas.viewport().rect()).boundingRect()
    wrong = []
    for y in range(math.ceil(shown.top()) + 2, math.floor(shown.bottom()) - 2, 13):
        for x in range(math.ceil(shown.left()) + 2, math.floor(shown.right()) - 2, 13):
            # The corner, not the centre: `mapFromScene` rounds, so x + 0.5
            # lands on the next device pixel at 1:1.
            device = canvas.mapFromScene(QPointF(x, y))
            got = frame.pixelColor(device).getRgb()[:3]
            want = tuple(int(v) for v in block.pixels[y - nudges, x - nudges, :3])
            if got != want:
                wrong.append(((x, y), got, want))
    assert not wrong, wrong[:5]


def _floating_mismatches(canvas, frame, block, spacing: int = 11) -> tuple[int, list]:
    """Sample the frame on a grid of device pixels and compare each with the
    block pixel under it, wherever the block covers the document."""
    doc = canvas.document
    checked, wrong = 0, []
    for y in range(1, frame.height() - 1, spacing):
        for x in range(1, frame.width() - 1, spacing):
            scene = canvas.mapToScene(QPoint(x, y))
            doc_x, doc_y = math.floor(scene.x() + 0.01), math.floor(scene.y() + 0.01)
            local_x, local_y = doc_x - block.origin.x, doc_y - block.origin.y
            if not (0 <= doc_x < doc.size.w and 0 <= doc_y < doc.size.h):
                continue
            if not (0 <= local_x < block.pixels.shape[1] and 0 <= local_y < block.pixels.shape[0]):
                continue
            checked += 1
            got = frame.pixelColor(x, y).getRgb()[:3]
            want = tuple(int(v) for v in block.pixels[local_y, local_x, :3])
            if got != want:
                wrong.append(((x, y), got, want))
    return checked, wrong


def test_a_piece_dragged_across_tile_lines_at_one_to_one_leaves_no_stale_strip(
    canvas, qapp, monkeypatch
):
    """Long moves over one `pixels` array cross the window's tile lines, where
    the cache rebuilds; every frame still shows the piece's own pixels.
    Revert: reuse the cached buffer without checking it covers the window."""
    canvas.set_document(make_doc(w=BIG_PIECE.w, h=BIG_PIECE.h))
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    block = _big_piece()
    conversions = _count_conversions(monkeypatch)
    for offset in range(0, 400, 57):
        moved = block.moved_to(Point(offset, offset // 2))
        canvas.set_floating_block(moved)
        qapp.processEvents()
        checked, wrong = _floating_mismatches(canvas, render_to_image(canvas), moved)
        assert checked > 500, offset
        assert not wrong, (offset, len(wrong), wrong[:5])
    assert len(conversions) > 1, "the drag never crossed a tile line"


def test_a_floating_piece_at_four_hundred_percent_survives_a_pan(canvas, qapp):
    """A pan at 400% exposes document the cached window never covered; each
    frame must show the piece there, not a missing or stale strip. Revert:
    reuse the cached buffer without checking it covers the window."""
    canvas.set_document(make_doc(w=BIG_PIECE.w, h=BIG_PIECE.h))
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    canvas.center_on_image()
    qapp.processEvents()
    block = _big_piece(origin=(7, 5))
    canvas.set_floating_block(block)
    qapp.processEvents()
    horizontal, vertical = canvas.horizontalScrollBar(), canvas.verticalScrollBar()
    corners = set()
    for dx, dy in ((0, 0), (1500, 0), (0, 1300), (-2600, -700), (900, -1200)):
        horizontal.setValue(horizontal.value() + dx)
        vertical.setValue(vertical.value() + dy)
        qapp.processEvents()
        corners.add((horizontal.value(), vertical.value()))
        checked, wrong = _floating_mismatches(canvas, render_to_image(canvas), block)
        assert checked > 500, (dx, dy)
        assert not wrong, ((dx, dy), len(wrong), wrong[:5])
    assert len(corners) == 5, "a pan hit the scroll limit and moved nothing"


# Below 1:1: the stride


def test_the_floating_step_below_one_to_one_is_the_zoom_out_factor():
    """At fit zoom the exposed rect is the whole document, so only a stride
    bounds the conversion: 1/8 keeps one pixel in 64."""
    from daubed.ui.canvas_widget import CanvasItem

    block = Rect(0, 0, 5000, 5000)
    whole = QRectF(-600.0, -100.0, 6200.0, 5200.0)
    window, step = CanvasItem._floating_window(block, whole, Size(5000, 5000), 0.125)
    assert step >= 4
    assert step == 8
    assert window == block
    # Every ladder rung. Each `1 / rung` is exact in floating point, 1/3 included.
    for scale in ZOOM_STEPS:
        _window, step = CanvasItem._floating_window(block, whole, Size(5000, 5000), scale)
        assert step == max(1, math.floor(round(1 / scale, 6))), scale


def test_the_stepped_floating_window_is_quantised_in_the_blocks_own_frame():
    """The 1:1 test's claim at 1/4, where the exposed rect is still smaller
    than a 5000x5000 block: the window stays put under a nudge and the step
    does not change with the origin."""
    from daubed.ui.canvas_widget import CanvasItem

    exposed = QRectF(611.0, 1011.0, 3944.0, 3144.0)
    first = CanvasItem._floating_window(
        Rect(0, 0, 5000, 5000), exposed, Size(5000, 5000), 0.25
    )
    assert first[1] == 4
    assert first[0].area < 5000 * 5000
    for nudge in range(1, 12):
        assert (
            CanvasItem._floating_window(
                Rect(nudge, nudge, 5000, 5000), exposed, Size(5000, 5000), 0.25
            )
            == first
        ), nudge


def test_the_floating_buffer_at_fit_zoom_is_the_stepped_window(canvas, qapp):
    canvas.set_document(make_doc(w=BIG_PIECE.w, h=BIG_PIECE.h))
    canvas.zoom_fit()
    qapp.processEvents()
    assert canvas.scale <= 0.25
    canvas.set_floating_block(_big_piece())
    qapp.processEvents()
    render_to_image(canvas)

    item = canvas._item
    step = item._floating_source[2]
    covered = item._floating_source[3]
    assert step == math.floor(1 / canvas.scale)
    assert covered.w % step == 0 and covered.h % step == 0
    assert item._floating_buffer.size == Size(covered.w // step, covered.h // step)
    assert item._floating_buffer.size.w * item._floating_buffer.size.h * 10 < (
        BIG_PIECE.w * BIG_PIECE.h
    )


def _grid_samples(start: int, stop: int, origin: int, step: int) -> np.ndarray:
    """Block-local indices of the document-grid cells covering `start..stop`,
    the leading cell clamped onto the block: the slow way, one cell at a time."""
    first = math.floor((origin + start) / step) * step
    last = math.ceil((origin + stop) / step) * step
    return np.array([max(0, doc - origin) for doc in range(first, last, step)])


@pytest.mark.parametrize("kind", [PixelKind.RGBA8, PixelKind.INDEX8])
@pytest.mark.parametrize("window", [Rect(0, 0, 400, 300), Rect(37, 21, 300, 200)])
def test_the_stepped_floating_buffer_matches_a_whole_block_numpy_reference(
    canvas, kind, window
):
    """The 1:1 reference test at step 3, with the block's origin off the
    document grid on both axes, so the samples are not the block's `::3`.
    The whole-block window also has a partly covered leading cell."""
    from daubed.core.clipboard import PixelBlock
    from daubed.render.buffers import pack_premultiplied

    rng = np.random.default_rng(11)
    height, width = 300, 400
    ys, xs = np.mgrid[0:height, 0:width]
    lasso = (xs - 200) ** 2 + (ys - 150) ** 2 < 140**2
    palette = None
    if kind is PixelKind.INDEX8:
        entries = rng.integers(0, 256, (256, 4), dtype=np.uint8)
        entries[:, 3] = 255
        entries[5, 3] = 0
        entries[10:20, 3] = 90
        palette = Palette(entries=entries, trns_length=256)
        pixels = rng.integers(0, 256, (height, width), dtype=np.uint8)
        pixels[~lasso] = 9
        reference = palette.lut_premul[pixels]
    else:
        pixels = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
        pixels[~lasso, 3] = 255
        reference = pack_premultiplied(pixels)
    reference[~lasso] = 0
    origin = Point(4, 8)
    step = 3

    canvas.set_document(make_doc())
    canvas.set_floating_block(
        PixelBlock(pixels=pixels, kind=kind, origin=origin, palette=palette, mask=lasso)
    )
    rows = _grid_samples(window.y, window.bottom, origin.y, step)
    columns = _grid_samples(window.x, window.right, origin.x, step)
    expected = reference[np.ix_(rows, columns)]
    assert (expected == 0).any() and (expected != 0).any()

    _image, covered, got_step = canvas._item._floating_image(window, step)

    assert got_step == step
    assert (covered.w // step, covered.h // step) == (len(columns), len(rows))
    np.testing.assert_array_equal(canvas._item._floating_buffer.array, expected)


def _narrow_coded_piece(origin: Point):
    """A coded block narrower and shorter than 251, so a red or green value
    is the block-local column or row itself."""
    from daubed.core.clipboard import PixelBlock

    return PixelBlock(
        pixels=_coded_rgba(Size(240, 200)), kind=PixelKind.RGBA8, origin=origin
    )


def _sampled_document_columns(canvas, origin: Point, step: int) -> list[int]:
    canvas.set_floating_block(_narrow_coded_piece(origin))
    canvas._item._floating_image(Rect(0, 0, 240, 200), step)
    red = (canvas._item._floating_buffer.array[0] >> 16) & 0xFF
    # The first cell can start before the block and sample column 0 instead.
    return [int(column) + origin.x for column in red[1:]]


def test_the_stepped_samples_sit_on_the_document_grid(canvas):
    """Moving a block's origin by one at step 3 must keep sampling document
    columns that are multiples of 3. A block-local stride would sample
    1, 4, 7... here and shimmer as a Shapes drag moves the origin."""
    canvas.set_document(make_doc())
    for x in (0, 1, 2, 5):
        columns = _sampled_document_columns(canvas, Point(x, 0), 3)
        assert len(columns) > 70, x
        off_grid = [column for column in columns if column % 3]
        assert not off_grid, (x, off_grid[:5])


def test_a_stepped_piece_reconverts_on_a_phase_change_and_reuses_otherwise(
    canvas, monkeypatch
):
    """Moving by a multiple of the step keeps the same document pixels under
    the samples, so the cache serves it; moving by one does not. The last
    request is an interior window the cached cells already contain, so only
    the phase in the key can tell it apart."""
    canvas.set_document(make_doc())
    conversions = _count_conversions(monkeypatch)
    block = _narrow_coded_piece(Point(0, 0))
    whole = Rect(0, 0, 240, 200)
    inside = Rect(30, 30, 60, 60)
    item = canvas._item
    for origin, window, expected_conversions in (
        ((0, 0), whole, 1),
        ((3, 6), whole, 1),
        ((3, 6), inside, 1),
        ((4, 6), inside, 2),
    ):
        item.set_floating_block(block.moved_to(Point(*origin)))
        item._floating_image(window, 3)
        assert len(conversions) == expected_conversions, (origin, window)
        red = (item._floating_buffer.array[0] >> 16) & 0xFF
        assert not [int(c) + origin[0] for c in red[1:] if (int(c) + origin[0]) % 3]


def test_the_floating_piece_reaches_the_screen_below_one_to_one(canvas, qapp):
    """The 1:1 screen test at 1/4, with the piece straddling the document's
    right edge: each buffer pixel has to be drawn over a whole 4x4 cell, and
    none past the edge. The document is 801 wide, off the step grid, so the
    last cell runs a device pixel past it and only the clip trims it."""
    from daubed.core.clipboard import PixelBlock

    width = 801
    canvas.set_document(make_doc(w=width, h=600))
    canvas.set_zoom_index(ZOOM_STEPS.index(0.25))
    canvas.center_on_image()
    qapp.processEvents()
    assert canvas.scale == 0.25

    pixels = np.zeros((40, 40, 4), dtype=np.uint8)
    pixels[...] = (255, 0, 255, 255)
    canvas.set_floating_block(
        PixelBlock(pixels=pixels, kind=PixelKind.RGBA8, origin=Point(781, 21))
    )
    qapp.processEvents()
    frame = render_to_image(canvas)
    assert canvas._item._floating_source[2] == 4

    magenta = [
        (x, y)
        for y in range(frame.height())
        for x in range(frame.width())
        if frame.pixelColor(x, y).getRgb()[:3] == (255, 0, 255)
    ]
    # 20x40 document pixels on the document is 5x10 on screen, give or take
    # a row or column of rounding.
    assert 40 <= len(magenta) <= 60, len(magenta)
    past = [
        (x, y)
        for x, y in magenta
        if canvas.mapToScene(QPoint(x, y)).x() + 0.5 / canvas.scale >= width
    ]
    assert not past, past[:5]


def test_a_stepped_piece_draws_the_document_grid_samples_on_screen(canvas, qapp):
    """Every device pixel of a coded piece at 1/4, placed off the step grid,
    shows the block pixel at the corner of the document cell under it: the
    buffer, its placement and the blit's source mapping, all at once."""
    canvas.set_document(make_doc(w=BIG_PIECE.w, h=BIG_PIECE.h))
    canvas.set_zoom_index(ZOOM_STEPS.index(0.25))
    canvas.center_on_image()
    qapp.processEvents()
    block = _big_piece(origin=(7, 5))
    canvas.set_floating_block(block)
    qapp.processEvents()
    frame = render_to_image(canvas)
    assert canvas._item._floating_source[2] == 4

    wrong = []
    checked = 0
    for y in range(frame.height()):
        for x in range(frame.width()):
            scene = canvas.mapToScene(QPoint(x, y))
            doc_x, doc_y = scene.x() + 2.0, scene.y() + 2.0
            if not (7 <= doc_x < BIG_PIECE.w and 5 <= doc_y < BIG_PIECE.h):
                continue
            column = max(0, math.floor(doc_x / 4) * 4 - 7)
            row = max(0, math.floor(doc_y / 4) * 4 - 5)
            checked += 1
            got = frame.pixelColor(x, y).getRgb()[:3]
            want = tuple(int(v) for v in block.pixels[row, column, :3])
            if got != want:
                wrong.append(((x, y), got, want))
    assert checked > 10000
    assert not wrong, (len(wrong), wrong[:5])


def test_the_crosshair_actually_reaches_the_screen(canvas, qapp):
    from daubed.core.geometry import Point as GeomPoint

    canvas.set_document(make_doc())
    canvas.zoom_actual()
    qapp.processEvents()
    before = render_to_image(canvas)

    canvas.set_offset_marker(GeomPoint(4, 4))
    qapp.processEvents()

    assert render_to_image(canvas) != before


def test_the_crosshair_stays_the_same_size_on_screen_across_the_zoom_ladder(
    canvas, qapp
):
    """Drawn with a cosmetic pen in device pixels, for the reason the ants'
    dashes are: a mark measured in image pixels is a speck at 1/32 and fills
    the viewport at 64x."""
    from daubed.core.geometry import Point as GeomPoint

    doc = make_doc()
    canvas.set_document(doc)
    # **The document's centre, not a corner.** At 8x a 64x48 image is 512x384
    # device pixels against a smaller viewport, so a crosshair near the origin
    # is scrolled out of frame and the arm measures short, which reads
    # exactly like the defect this test is looking for. Found by measuring:
    # the first draft put it at (8, 8) and reported 19 px against 11.
    at = GeomPoint(doc.size.w // 2, doc.size.h // 2)

    def arm_width_at(scale: float) -> int:
        """The crosshair's horizontal reach, isolated by differencing.

        Counting ink of a given colour cannot do it: the document and the
        chrome put plenty of their own on screen, and how much of it is in
        frame changes with the zoom, which is a property of the fixture
        rather than of the crosshair. Rendering with the marker and without it
        and taking the difference leaves exactly the pixels the crosshair is
        responsible for.
        """
        canvas.set_zoom_index(ZOOM_STEPS.index(scale))
        canvas.center_on_image()
        canvas.set_offset_marker(None)
        qapp.processEvents()
        without = render_to_image(canvas)
        canvas.set_offset_marker(at)
        qapp.processEvents()
        with_it = render_to_image(canvas)

        rows = [
            sum(
                1
                for x in range(with_it.width())
                if with_it.pixel(x, y) != without.pixel(x, y)
            )
            for y in range(with_it.height())
        ]
        return max(rows)

    at_1to1, at_8x = arm_width_at(1.0), arm_width_at(8.0)

    assert at_1to1 > 0, "the crosshair drew nothing at 1:1"
    assert at_1to1 == at_8x, (
        f"the arm is {at_1to1} device px at 1:1 and {at_8x} at 8x"
    )


def test_the_offset_preview_wins_over_the_documents_own(canvas):
    from daubed.core.geometry import Point as GeomPoint

    canvas.set_document(make_doc())
    canvas.set_offset_marker(GeomPoint(2, 2))
    canvas.set_offset_preview(GeomPoint(9, 9))

    assert canvas._item._shown_offset == GeomPoint(9, 9)

    canvas.set_offset_preview(None)
    assert canvas._item._shown_offset == GeomPoint(2, 2)


def test_no_marker_means_no_crosshair_even_mid_drag(canvas):
    """The crosshair is shown only while the offsets tool is selected, so a
    stale preview must not resurrect it."""
    from daubed.core.geometry import Point as GeomPoint

    canvas.set_document(make_doc())
    canvas.set_offset_preview(GeomPoint(9, 9))

    assert canvas._item._shown_offset is None


# ----------------------------------------------------------------------
# The clone-source ring
# ----------------------------------------------------------------------


def test_the_clone_source_ring_actually_reaches_the_screen(canvas, qapp):
    from daubed.core.geometry import Point as GeomPoint

    canvas.set_document(make_doc())
    canvas.zoom_actual()
    qapp.processEvents()
    before = render_to_image(canvas)

    canvas.set_clone_source(GeomPoint(4, 4))
    qapp.processEvents()

    assert render_to_image(canvas) != before


def test_the_clone_source_ring_stays_the_same_size_on_screen_across_the_zoom_ladder(
    canvas, qapp
):
    """Measured as the extent of what the ring changes, rendered with and
    without it, for the reason the crosshair's test differences its arm."""
    from daubed.core.geometry import Point as GeomPoint

    doc = make_doc()
    canvas.set_document(doc)
    # The document's centre, so the ring stays in frame at 8x.
    at = GeomPoint(doc.size.w // 2, doc.size.h // 2)

    def extent_at(scale: float) -> tuple[int, int]:
        canvas.set_zoom_index(ZOOM_STEPS.index(scale))
        canvas.center_on_image()
        canvas.set_clone_source(None)
        qapp.processEvents()
        without = render_to_image(canvas)
        canvas.set_clone_source(at)
        qapp.processEvents()
        with_it = render_to_image(canvas)

        changed = [
            (x, y)
            for y in range(with_it.height())
            for x in range(with_it.width())
            if with_it.pixel(x, y) != without.pixel(x, y)
        ]
        if not changed:
            return (0, 0)
        xs = [x for x, _ in changed]
        ys = [y for _, y in changed]
        return (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)

    at_1to1, at_8x = extent_at(1.0), extent_at(8.0)

    assert at_1to1[0] > 0, "the ring drew nothing at 1:1"
    assert at_1to1 == at_8x, f"the ring spans {at_1to1} device px at 1:1 and {at_8x} at 8x"


def test_the_clone_source_ring_is_not_the_offset_crosshair(canvas, qapp):
    """Both can be up at once, so the two marks must not draw the same ink."""
    from daubed.core.geometry import Point as GeomPoint

    canvas.set_document(make_doc())
    canvas.zoom_actual()
    qapp.processEvents()
    blank = render_to_image(canvas)
    at = GeomPoint(32, 24)
    canvas.set_offset_marker(at)
    qapp.processEvents()
    crosshair = render_to_image(canvas)
    canvas.set_offset_marker(None)
    canvas.set_clone_source(at)
    qapp.processEvents()
    ring = render_to_image(canvas)

    assert ring != blank, "the ring drew nothing"
    assert ring != crosshair


def test_a_document_swap_drops_the_clone_source(canvas):
    from daubed.core.geometry import Point as GeomPoint

    canvas.set_document(make_doc())
    canvas.set_clone_source(GeomPoint(3, 3))

    canvas.set_document(make_doc(w=8, h=8))

    assert canvas.clone_source is None


def test_an_off_canvas_clone_source_grows_the_item_bounding_rect(canvas):
    """A sampling point is not clamped to the image, so the constant overlay
    margin cannot cover it; the point's own rect has to join the union."""
    from daubed.core.geometry import Point as GeomPoint

    canvas.set_document(make_doc(w=16, h=16))
    canvas.set_clone_source(GeomPoint(-40, -30))
    grown = canvas._item.boundingRect()
    assert grown.left() <= -40.0
    assert grown.top() <= -30.0


def test_the_clone_source_ring_never_paints_outside_the_bounding_rect(canvas):
    """Qt's contract, for a mark reaching its radius plus half its backing pen
    past the point, at the coarsest zoom the ladder offers."""
    from daubed.core.geometry import Point as GeomPoint
    from daubed.ui.canvas_widget import CLONE_SOURCE_RADIUS

    canvas.set_document(make_doc(w=16, h=16))
    canvas.set_clone_source(GeomPoint(0, 0))

    slack = (CLONE_SOURCE_RADIUS + 1.5) / ZOOM_STEPS[0]
    assert canvas._item.boundingRect().contains(QRectF(-slack, -slack, 2 * slack, 2 * slack))


def test_the_offset_crosshair_never_paints_outside_the_bounding_rect(canvas):
    """Qt's contract, for a cross whose arms reach `OFFSET_CROSSHAIR_REACH`
    plus half its backing pen past the origin, at the coarsest zoom the ladder
    offers. Drawn arms, not the constant: 9.5 device pixels is roughly 304 scene
    units at 1/32, and the selection margin was one device pixel of that."""
    from daubed.core.geometry import Point as GeomPoint
    from daubed.ui.canvas_widget import OFFSET_CROSSHAIR_REACH

    canvas.set_document(make_doc(w=16, h=16))
    canvas.set_offset_marker(GeomPoint(0, 0))

    slack = (OFFSET_CROSSHAIR_REACH + 1.5) / ZOOM_STEPS[0]
    assert canvas._item.boundingRect().contains(QRectF(-slack, -slack, 2 * slack, 2 * slack))


def test_clearing_the_clone_source_returns_the_bounding_rect_to_the_image(canvas):
    from daubed.core.geometry import Point as GeomPoint

    canvas.set_document(make_doc(w=16, h=16))
    plain = canvas._item.boundingRect()
    canvas.set_clone_source(GeomPoint(3, 3))
    canvas.set_clone_source(None)
    assert canvas._item.boundingRect() == plain


# ----------------------------------------------------------------------
# Handles: a tool's in-progress control points and leash lines
# ----------------------------------------------------------------------


def test_set_handles_round_trips_and_clears(canvas):
    """The plumbing alone: what an overlay setter's test looks like here,
    following `set_clone_source`'s own round trip above."""
    from daubed.tools.base import Handles

    canvas.set_document(make_doc(w=16, h=16))
    handles = Handles(points=((1, 1), (5, 5)), leashes=(((1, 1), (5, 5)),))

    canvas.set_handles(handles)
    assert canvas.handles == handles

    canvas.set_handles(None)
    assert canvas.handles is None


def test_an_off_canvas_handle_grows_the_item_bounding_rect(canvas):
    """A handle point is not clamped to the image, the same fact the clone
    source's own test above pins, so its rect has to join the union too."""
    from daubed.tools.base import Handles

    canvas.set_document(make_doc(w=16, h=16))
    canvas.set_handles(Handles(points=((-40, -30),), leashes=()))

    grown = canvas._item.boundingRect()
    assert grown.left() <= -40.0
    assert grown.top() <= -30.0


def test_show_handles_reaches_the_canvas_through_a_tool(canvas, qapp):
    """End to end through a tool's own call, following
    `test_a_press_reaches_the_tool_with_translated_modifiers`'s template: a
    hand-built `ToolContext` proves the callback's shape reaches the canvas
    when a tool actually calls it, not just that the setter works directly."""
    from daubed.tools.base import Handles, ToolContext

    class HandleTool(Tool):
        name = "handle-spy"

        def on_press(self, ctx, x, y, modifiers=0):
            ctx.show_handles(
                Handles(points=((1, 1), (5, 5)), leashes=(((1, 1), (5, 5)),))
            )

    class ClearingTool(Tool):
        name = "handle-clear"

        def on_press(self, ctx, x, y, modifiers=0):
            ctx.show_handles(None)

    doc = make_doc(w=16, h=16)
    canvas.set_document(doc)
    canvas.set_context_factory(
        lambda: ToolContext(document=doc, show_handles=canvas.set_handles)
    )
    canvas.set_tool(HandleTool())
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    position = canvas.mapFromScene(QPointF(4.0, 4.0))
    press = QMouseEvent(
        QEvent.MouseButtonPress, QPointF(position), Qt.LeftButton, Qt.LeftButton,
        Qt.NoModifier,
    )
    canvas.mousePressEvent(press)

    assert canvas.handles is not None
    assert canvas.handles.points == ((1, 1), (5, 5))

    canvas.set_tool(ClearingTool())
    canvas.mousePressEvent(press)
    assert canvas.handles is None


def test_a_handle_is_the_same_size_on_screen_at_every_zoom(canvas, qapp):
    """The Gradient's and Line's endpoints are sized in device pixels, so
    zooming in to grab one does not grow it. Revert: drop the division by
    the scale from `_paint_handles`'s half size."""
    from daubed.tools.base import Handles
    from daubed.ui.canvas_widget import TRANSFORM_HANDLE_PX

    canvas.set_document(make_doc(w=32, h=32))
    sizes = {}
    for zoom in (1.0, 4.0, 16.0):
        canvas.set_zoom_index(ZOOM_STEPS.index(zoom))
        canvas.center_on_image()
        canvas.set_handles(None)
        qapp.processEvents()
        plain = render_to_image(canvas)
        canvas.set_handles(Handles(points=((16, 16),), leashes=()))
        qapp.processEvents()
        left, top, right, bottom = _ink_bounds(plain, render_to_image(canvas))
        sizes[zoom] = (right - left + 1, bottom - top + 1)
    widths = [w for w, _ in sizes.values()]
    heights = [h for _, h in sizes.values()]
    assert max(widths) - min(widths) <= 1, sizes
    assert max(heights) - min(heights) <= 1, sizes
    assert abs(sizes[1.0][0] - TRANSFORM_HANDLE_PX) <= 1, sizes


def test_a_control_far_from_every_point_is_painted_and_grows_the_bounding_rect(canvas, qapp):
    """A Bezier handle is a control, not a point, and a leash ends on it, so
    the item's rect grows by it too: past `HANDLES_MARGIN` from the only point
    and off the image, nothing else covers it. Control: drop the growth by
    `controls` from `boundingRect`, and the rect assertion fails; the paint
    assertions hold either way, since the view repaints its whole viewport
    and the item is not clipped to its rect."""
    from daubed.tools.base import Handles
    from daubed.ui.canvas_widget import HANDLES_MARGIN

    canvas.set_document(make_doc(w=16, h=16))
    canvas.zoom_actual()
    canvas.center_on_image()
    point, control = (100, 8), (-120, 8)
    assert point[0] - control[0] > HANDLES_MARGIN
    canvas.set_handles(Handles(points=(point,), leashes=()))
    qapp.processEvents()
    plain = render_to_image(canvas)
    canvas.set_handles(Handles(points=(point,), leashes=((point, control),), controls=(control,)))
    qapp.processEvents()

    grown = canvas._item.boundingRect()
    assert grown.left() <= control[0] - HANDLES_MARGIN
    shown = render_to_image(canvas)
    # On the leash, just short of the circle.
    at = canvas.mapFromScene(QPointF(float(control[0]) + 6.0, float(control[1])))
    changed = [
        plain.pixel(at.x(), at.y() + dy) != shown.pixel(at.x(), at.y() + dy) for dy in (-1, 0, 1)
    ]
    assert any(changed), "the leash stopped short of the control"
    centre = canvas.mapFromScene(QPointF(float(control[0]), float(control[1])))
    assert plain.pixel(centre) != shown.pixel(centre), "the control's circle is missing"


def test_a_corner_is_a_diamond_and_a_plain_point_a_square(canvas, qapp):
    """Straight nodes reach the canvas as `corners` and draw as diamonds: the
    square's corner pixel is left alone. Control: draw corners as squares."""
    from daubed.tools.base import Handles

    canvas.set_document(make_doc(w=32, h=32))
    canvas.zoom_actual()
    canvas.center_on_image()
    canvas.set_handles(None)
    qapp.processEvents()
    plain = render_to_image(canvas)
    centre = canvas.mapFromScene(QPointF(16.0, 16.0))
    corner = QPoint(centre.x() + 3, centre.y() + 3)
    drawn = {}
    for name, handles in (
        ("square", Handles(points=((16, 16),), leashes=())),
        ("diamond", Handles(points=((16, 16),), leashes=(), corners=((16, 16),))),
    ):
        canvas.set_handles(handles)
        qapp.processEvents()
        shown = render_to_image(canvas)
        drawn[name] = tuple(shown.pixel(at) != plain.pixel(at) for at in (centre, corner))
    assert drawn == {"square": (True, True), "diamond": (True, False)}


# ----------------------------------------------------------------------
# The selection wash
#
# Hands-on found the outline alone was not enough: the committed selection read
# fine, but the band during a drag was "nearly unnoticeable". A wash over the
# interior says which side of the line is selected, which an outline can only
# imply.
# ----------------------------------------------------------------------


def selection_interior_changed(canvas, qapp, *, preview=False) -> bool:
    """Whether showing a selection changes pixels *inside* it, away from the
    outline, which is the wash and nothing else."""
    canvas.set_document(make_doc(w=16, h=16))
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    origin = canvas.mapFromScene(QPointF(0.0, 0.0))
    before = render_to_image(canvas)

    selection = Selection.from_rect(Rect(2, 2, 12, 12))
    if preview:
        canvas.set_selection_preview(selection)
    else:
        canvas.set_selection(selection)
    qapp.processEvents()
    after = render_to_image(canvas)

    # Well inside the selection, nowhere near either edge.
    x, y = origin.x() + 8, origin.y() + 8
    return before.pixel(x, y) != after.pixel(x, y)


def test_a_committed_selection_washes_its_interior(canvas, qapp):
    assert selection_interior_changed(canvas, qapp)


def test_a_drag_band_washes_its_interior_too(canvas, qapp):
    """The half that was actually reported as invisible. A band drawn more
    faintly than the committed selection was the first attempt; what separates
    them now is motion, not weight."""
    assert selection_interior_changed(canvas, qapp, preview=True)


def test_the_wash_can_be_switched_off(canvas, qapp):
    canvas.set_shade_colour(None)
    assert not selection_interior_changed(canvas, qapp)


def test_the_wash_is_on_by_default(canvas):
    """A canvas with no settings behind it still shades: most of this suite,
    and the honest state for a window nobody asked to persist."""
    assert CanvasWidget().shade_colour is not None


def test_an_unusable_shade_colour_degrades_to_no_wash(canvas, qapp):
    """The settings layer stores the string without validating it, on purpose:
    it has no business knowing what a colour is. This is where a hand-edited
    one stops."""
    canvas.set_shade_colour("not a colour")
    assert canvas.shade_colour is None
    assert not selection_interior_changed(canvas, qapp)


def test_the_wash_colour_is_a_hue_rather_than_a_finished_colour(canvas, qapp):
    """The committed selection and the band use it at two different alphas, so
    a user picking a colour picks a hue: passing one with its own alpha must
    not make one of the two washes disappear."""
    canvas.set_shade_colour(QColor(0, 128, 255, 3))
    assert selection_interior_changed(canvas, qapp)
    assert selection_interior_changed(canvas, qapp, preview=True)


# ----------------------------------------------------------------------
# Ants around a mask
# ----------------------------------------------------------------------


def l_shaped_selection() -> Selection:
    """An 8x8 block with its bottom-right quadrant missing.

    The smallest shape whose bounding box is a lie in a way a test can see: a
    box-based outline and a traced one differ in the missing quadrant and
    agree everywhere else.
    """
    mask = np.ones((8, 8), dtype=bool)
    mask[4:, 4:] = False
    return Selection(bounds=Rect(0, 0, 8, 8), packed=pack_mask(mask))


def path_points(path) -> set:
    """Every vertex the path visits, as (x, y) floats."""
    return {
        (path.elementAt(i).x, path.elementAt(i).y)
        for i in range(path.elementCount())
    }


def path_cells(path, size=12) -> set:
    """Which cell centres the path encloses, by rendering it."""
    image = QImage(size, size, QImage.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    painter.fillPath(path, QColor(255, 0, 0, 255))
    painter.end()
    return {
        (x, y)
        for y in range(size)
        for x in range(size)
        if qAlpha(image.pixel(x, y)) > 0
    }


def test_the_outline_traces_the_mask_boundary_rather_than_the_bounding_box():
    """The reason `_selection_rect` became `_selection_path`. The bounding box
    was exact while only rectangles existed; for a lasso it draws a line
    through the middle of unselected space."""
    outline = trace_selection(l_shaped_selection())
    box = trace_selection(Selection.from_rect(Rect(0, 0, 8, 8)))
    assert outline.boundingRect() == box.boundingRect(), "same extent"
    assert outline.elementCount() > box.elementCount(), "more edges than a box"
    # The inner corner is a vertex of the traced boundary and of nothing in a
    # box. Asserted on the path's own points rather than with `intersects`,
    # which answers about the enclosed *area* and so is true of the box here
    # for a reason that has nothing to do with where its edges run.
    assert (4.0, 4.0) in path_points(outline)
    assert (4.0, 4.0) not in path_points(box)


def test_the_wash_covers_the_selected_cells_and_not_the_bounding_box():
    """**The outline and the wash need different paths, and this is why.**
    A path of disconnected boundary segments strokes correctly and encloses no
    area at all, so filling it paints nothing (measured, and silently): the
    ants still look right while the wash has vanished.
    """
    filled = path_cells(run_rect_path(l_shaped_selection()))
    expected = {(x, y) for y in range(8) for x in range(8) if not (x >= 4 and y >= 4)}
    assert filled == expected


def test_the_reference_fill_of_a_rectangle_is_the_whole_rectangle():
    """A rect strokes and fills alike, so the tracer adds it as a rectangle and
    the reference agrees cell for cell."""
    reference = run_rect_path(Selection.from_rect(Rect(1, 1, 5, 4)))
    assert path_cells(reference) == {
        (x, y) for y in range(1, 5) for x in range(1, 6)
    }


def test_a_mask_with_a_hole_traces_the_hole_too():
    """Even-odd shapes are reachable (a self-crossing lasso makes one), and
    a tracer that only walked the outer contour would leave the hole untold."""
    mask = np.ones((6, 6), dtype=bool)
    mask[2:4, 2:4] = False
    selection = Selection(bounds=Rect(0, 0, 6, 6), packed=pack_mask(mask))
    assert (2, 2) not in path_cells(run_rect_path(selection))
    assert (2.0, 2.0) in path_points(trace_selection(selection))


def test_two_selections_each_keep_their_own_cached_path(canvas):
    """A committed selection and a preview over it both paint in one pass, so
    a one-slot cache would thrash between them and cache nothing.

    Both use the same window in that pass, which is why two slots still
    suffice now that the window joined the key. Two masks, since a plain
    rectangle is never cached at all."""
    canvas.set_document(make_doc(w=16, h=16))
    committed = _dithered_selection(16, 16)
    preview = l_shaped_selection()
    item = canvas._item
    window = Rect(0, 0, 16, 16)

    first = item._selection_path(committed, window)
    second = item._selection_path(preview, window)
    assert item._selection_path(committed, window) is first
    assert item._selection_path(preview, window) is second


def test_the_path_cache_is_keyed_on_identity_then_on_equal_masks(canvas, monkeypatch):
    """The band cache's contract, in the order it is consulted.

    - **Identity first, and nothing else on a hit.** The mask arrays are
      frozen, so identity is sound and free; a still band's paint compares no
      bytes and hashes nothing, which is what the key was designed around.
    - **Equal content only on an identity miss, and only at the same size,
      window and step.** Move hands the canvas fresh equal arrays every move.
    - **Plain rectangles bypass it**: four lines each, and caching them
      would spend a slot a traced mask needs.
    """
    canvas.set_document(make_doc(w=16, h=16))
    item = canvas._item
    window = Rect(0, 0, 8, 8)
    one = l_shaped_selection()
    twin = Selection(bounds=Rect(4, 4, 8, 8), packed=one.packed.copy())
    assert twin.packed is not one.packed
    rect = Selection.from_rect(Rect(0, 0, 6, 6))
    same_rect = Selection.from_rect(Rect(0, 0, 6, 6))
    compared = []
    real_equal = np.array_equal

    def counting_equal(a, b, *args, **kwargs):
        compared.append((a.shape, b.shape))
        return real_equal(a, b, *args, **kwargs)

    def no_hashing(self):
        raise AssertionError("a band lookup must never hash a selection")

    monkeypatch.setattr(canvas_widget_module.np, "array_equal", counting_equal)
    monkeypatch.setattr(Selection, "__hash__", no_hashing)

    first = item._selection_path(one, window)
    assert item._selection_path(one, window) is first
    assert compared == [], "an identity hit compares nothing"

    assert item._selection_path(twin, window) is first
    assert len(compared) == 1, "an identity miss compares once"

    compared.clear()
    item._selection_path(twin, Rect(0, 0, 4, 4))
    assert compared == [], "another window is a miss without comparing"

    assert item._selection_path(rect, window) is not item._selection_path(
        same_rect, window
    )
    assert all(entry.packed is not None for entry in item._band_cache)


def test_the_path_cache_is_keyed_on_the_window_too(canvas):
    """The path is no longer a property of the selection alone. Without the
    window in the key a pan would keep handing back a path traced for where
    the view used to be, and the ants would stop at an invisible line.

    The window is relative to the selection's bounds, which sit at the
    document origin here, so the two frames coincide."""
    canvas.set_document(make_doc(w=64, h=64))
    item = canvas._item
    selection = Selection(
        bounds=Rect(0, 0, 64, 64), packed=pack_mask(np.ones((64, 64), dtype=bool))
    )
    near = item._selection_path(selection, Rect(0, 0, 32, 32))
    far = item._selection_path(selection, Rect(32, 32, 32, 32))
    assert near is not far
    # And the same window comes back to the same object.
    assert item._selection_path(selection, Rect(32, 32, 32, 32)) is far


def test_a_document_swap_releases_the_band_cache_and_the_wash_buffer(canvas, qapp):
    """Neither was ever invalidated, so the item held up to two masks for as
    long as it lived. A 5000x5000 mask is 25 MB of that, and the wash buffer
    is the same leak one step larger because it is pixels rather than bits.

    The band cache now also holds each band's reduced raster and a feather's
    reduced coverage, so what a stale entry pins is more than a path."""
    canvas.set_document(make_doc(w=40, h=40))
    canvas.zoom_actual()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas.set_selection(_feathered_blob())
    qapp.processEvents()
    render_to_image(canvas)
    entry = canvas._item._band_cache[0]
    assert entry.trace.padded is not None and entry.levels is not None
    assert canvas._item._wash_buffer is not None

    canvas.set_document(None)
    assert canvas._item._band_cache == []
    assert canvas._item._wash_buffer is None


# ----------------------------------------------------------------------
# The modifier translation seam
# ----------------------------------------------------------------------


SHIFT, CTRL, ALT = Qt.ShiftModifier, Qt.ControlModifier, Qt.AltModifier


@pytest.mark.parametrize(
    "qt_modifiers, constrain, expected",
    [
        (Qt.NoModifier, SHIFT, 0),
        (SHIFT, SHIFT, MOD_SHIFT | MOD_CONSTRAIN),
        (CTRL, SHIFT, MOD_CTRL),
        (ALT, SHIFT, MOD_ALT),
        (CTRL | ALT, SHIFT, MOD_CTRL | MOD_ALT),
        (CTRL | SHIFT, SHIFT, MOD_CTRL | MOD_SHIFT | MOD_CONSTRAIN),
        # One Qt modifier the tools have no flag for, so it translates to
        # nothing rather than to whatever its bit happens to collide with.
        (Qt.MetaModifier, SHIFT, 0),
        # Rebound, the key adds the constraint and keeps its own flag.
        (SHIFT, CTRL, MOD_SHIFT),
        (CTRL, CTRL, MOD_CTRL | MOD_CONSTRAIN),
        (ALT, ALT, MOD_ALT | MOD_CONSTRAIN),
        (CTRL | SHIFT, ALT, MOD_CTRL | MOD_SHIFT),
    ],
)
def test_qt_modifiers_translate_to_the_tool_protocols_own_flags(
    qt_modifiers, constrain, expected
):
    """**The values deliberately do not match Qt's**, so that `daubed.tools`
    cannot depend on Qt's numbering by accident. That makes this translation
    necessary, and this test is what says it is right: a tool reading a raw
    Qt modifier would appear to work until Qt renumbered.
    """
    assert tool_modifiers(qt_modifiers, int(constrain)) == expected


def test_the_tool_flags_are_not_qts_own_numbering():
    """The premise of the seam, pinned: if these ever coincided, every test
    above would pass with the translation deleted."""
    assert (int(Qt.ControlModifier), int(Qt.AltModifier)) != (MOD_CTRL, MOD_ALT)


def test_a_press_reaches_the_tool_with_translated_modifiers(canvas, qapp):
    """End to end through the dispatch site, since the translation being
    correct and being *called* are different claims."""
    seen = []

    class Spy(Tool):
        name = "spy"

        def on_press(self, ctx, x, y, modifiers=0):
            seen.append(modifiers)

    from daubed.tools.base import ToolContext

    doc = make_doc(w=16, h=16)
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    canvas.set_tool(Spy())
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    position = canvas.mapFromScene(QPointF(4.0, 4.0))
    press = QMouseEvent(
        QEvent.MouseButtonPress,
        QPointF(position),
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.ControlModifier,
    )
    canvas.mousePressEvent(press)
    assert seen == [MOD_CTRL]


class KeySpy(Tool):
    """Records each event's modifiers, and where a key change found the pointer."""

    name = "key-spy"

    def __init__(self, answers_key_changes=True):
        super().__init__()
        self.events = []
        self._answers = answers_key_changes

    def on_press(self, ctx, x, y, modifiers=0):
        self.events.append(("press", (x, y), modifiers))

    def on_move(self, ctx, x, y, modifiers=0):
        self.events.append(("move", (x, y), modifiers))

    def on_release(self, ctx, x, y, modifiers=0):
        self.events.append(("release", (x, y), modifiers))

    def on_modifiers_changed(self, ctx, x, y, modifiers=0):
        if self._answers:
            self.events.append(("keys", (x, y), modifiers, (ctx.pointer.x, ctx.pointer.y)))
        else:
            super().on_modifiers_changed(ctx, x, y, modifiers)


def send_key(canvas, kind, key, before=Qt.NoModifier, autorep=False):
    """`before` is the modifier state an X11 key event reports: the one from
    before its own press or release."""
    event = QKeyEvent(kind, key, before, "", autorep)
    (canvas.keyPressEvent if kind == QEvent.KeyPress else canvas.keyReleaseEvent)(event)


def _key_drag(canvas, qapp, tool):
    """A left drag held at a point past the drag distance; returns that point."""
    _, origin = _single_pixel_canvas(canvas, qapp, tool)
    held = origin + QPoint(64, 0)
    send_mouse(canvas, QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseMove, held, buttons=Qt.LeftButton)
    return held


def test_the_constrain_key_mid_drag_re_dispatches_with_the_pointer_still(canvas, qapp):
    """Control: drop the canvas's key re-dispatch; no "keys" event arrives."""
    tool = KeySpy()
    held = _key_drag(canvas, qapp, tool)
    x, y = tool.events[-1][1]
    pointer = canvas.mapToScene(held)

    send_key(canvas, QEvent.KeyPress, Qt.Key_Shift)
    send_key(canvas, QEvent.KeyRelease, Qt.Key_Shift, Qt.ShiftModifier)
    send_mouse(canvas, QEvent.MouseButtonRelease, held, Qt.LeftButton)

    assert tool.events[2:] == [
        ("keys", (x, y), MOD_SHIFT | MOD_CONSTRAIN | MOD_DRAGGED, (pointer.x(), pointer.y())),
        ("keys", (x, y), MOD_DRAGGED, (pointer.x(), pointer.y())),
        ("release", (x, y), MOD_DRAGGED),
    ]


def test_a_constrain_key_after_a_mid_drag_pan_finds_the_pointer_where_it_is(canvas, qapp):
    """Moves during a pan skip the tick position, so the pan's end re-aims it.
    A rotate snap reads `ctx.pointer`, which must agree with `x, y`."""
    tool = KeySpy()
    held = _key_drag(canvas, qapp, tool)
    both = Qt.LeftButton | Qt.MiddleButton
    send_mouse(canvas, QEvent.MouseButtonPress, held, Qt.MiddleButton, both)
    moved = held + QPoint(10, 6)
    send_mouse(canvas, QEvent.MouseMove, moved, buttons=both)
    send_mouse(canvas, QEvent.MouseButtonRelease, moved, Qt.MiddleButton, Qt.LeftButton)
    assert not canvas._panning

    send_key(canvas, QEvent.KeyPress, Qt.Key_Shift)
    kind, (x, y), _flags, pointer = tool.events[-1]
    scene = canvas.mapToScene(moved)
    assert kind == "keys"
    assert (x, y) == canvas.image_position(moved)[:2]
    assert pointer == (scene.x(), scene.y())
    send_key(canvas, QEvent.KeyRelease, Qt.Key_Shift, Qt.ShiftModifier)
    send_mouse(canvas, QEvent.MouseButtonRelease, moved, Qt.LeftButton)


@pytest.mark.parametrize(
    "slot, key, before, expected",
    [
        ("ctrl", Qt.Key_Shift, Qt.NoModifier, MOD_SHIFT),
        ("ctrl", Qt.Key_Control, Qt.NoModifier, MOD_CTRL | MOD_CONSTRAIN),
        ("alt", Qt.Key_Alt, Qt.ShiftModifier, MOD_SHIFT | MOD_ALT | MOD_CONSTRAIN),
    ],
)
def test_the_constrain_flag_follows_the_binding(canvas, qapp, slot, key, before, expected):
    tool = KeySpy()
    canvas.set_constrain_modifier(slot)
    _key_drag(canvas, qapp, tool)
    send_key(canvas, QEvent.KeyPress, key, before)
    assert tool.events[-1][2] == expected | MOD_DRAGGED
    send_mouse(canvas, QEvent.MouseButtonRelease, QPoint(), Qt.LeftButton)


def test_an_unknown_constrain_binding_is_refused(canvas):
    with pytest.raises(ValueError):
        canvas.set_constrain_modifier("meta")
    assert canvas.constrain_modifier == "shift"


def test_key_changes_outside_a_drag_or_on_auto_repeat_dispatch_nothing(canvas, qapp, monkeypatch):
    tool = KeySpy()
    _, origin = _single_pixel_canvas(canvas, qapp, tool)
    send_key(canvas, QEvent.KeyPress, Qt.Key_Shift)
    assert tool.events == [], "no stroke"

    held = _key_drag(canvas, qapp, tool)
    count = len(tool.events)
    send_key(canvas, QEvent.KeyPress, Qt.Key_Shift, Qt.NoModifier, autorep=True)
    send_key(canvas, QEvent.KeyPress, Qt.Key_A)
    assert len(tool.events) == count, "auto-repeat and a plain key"

    monkeypatch.setattr(canvas, "_panning", True)
    send_key(canvas, QEvent.KeyPress, Qt.Key_Shift)
    assert len(tool.events) == count, "panning"
    monkeypatch.setattr(canvas, "_panning", False)
    send_mouse(canvas, QEvent.MouseButtonRelease, held, Qt.LeftButton)


def test_a_tool_that_does_not_opt_in_hears_nothing_of_a_key_change(canvas, qapp):
    """The default hook is a no-op, so a brush gets no second dab."""
    tool = KeySpy(answers_key_changes=False)
    held = _key_drag(canvas, qapp, tool)
    count = len(tool.events)
    send_key(canvas, QEvent.KeyPress, Qt.Key_Shift)
    assert len(tool.events) == count
    send_mouse(canvas, QEvent.MouseButtonRelease, held, Qt.LeftButton)


def test_an_alt_constrain_press_mid_drag_calls_the_alt_tap_guard_only_when_alt_is_bound(
    canvas, qapp, monkeypatch
):
    taken = []
    monkeypatch.setattr(canvas._alt_tap_guard, "notch_taken", lambda: taken.append(1))
    tool = KeySpy()
    held = _key_drag(canvas, qapp, tool)
    send_key(canvas, QEvent.KeyPress, Qt.Key_Alt)
    assert taken == [], "Alt is not the Constrain key under the default"

    canvas.set_constrain_modifier("alt")
    send_key(canvas, QEvent.KeyRelease, Qt.Key_Alt, Qt.AltModifier)
    send_key(canvas, QEvent.KeyPress, Qt.Key_Alt)
    send_key(canvas, QEvent.KeyRelease, Qt.Key_Alt, Qt.AltModifier)
    assert taken == [1]
    assert canvas._stroking
    send_mouse(canvas, QEvent.MouseButtonRelease, held, Qt.LeftButton)
    assert tool.events[-1][0] == "release"


class TravelSpy(FakeTickingTool):
    def __init__(self):
        super().__init__()
        self.events = []

    def on_press(self, ctx, x, y, modifiers=0):
        self.events.append(("press", modifiers))

    def on_move(self, ctx, x, y, modifiers=0):
        self.events.append(("move", modifiers))

    def on_release(self, ctx, x, y, modifiers=0):
        self.events.append(("release", modifiers))


def _single_pixel_canvas(canvas, qapp, tool):
    from daubed.tools.base import ToolContext

    doc = make_doc(w=16, h=16)
    canvas.set_document(doc)
    canvas.set_context_factory(
        lambda: ToolContext(document=doc, show_selection_preview=canvas.set_selection_preview)
    )
    canvas.set_tool(tool)
    canvas.set_zoom_index(ZOOM_STEPS.index(64.0))
    canvas.centerOn(7.5, 6.5)
    qapp.processEvents()
    return doc, canvas.mapFromScene(QPointF(7.125, 6.125))


def test_pointer_travel_is_latched_at_the_desktop_drag_distance(canvas, qapp, monkeypatch):
    """Control: stop _stroke_modifiers from adding MOD_DRAGGED."""
    monkeypatch.setattr(canvas_widget_module.QApplication, "startDragDistance", lambda: 10)
    tool = TravelSpy()
    _, origin = _single_pixel_canvas(canvas, qapp, tool)
    send_mouse(canvas, QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseMove, origin + QPoint(5, 4), buttons=Qt.LeftButton)
    assert tool.events == [("press", 0), ("move", 0)]
    canvas._step_tool_tick()
    assert tool.ticks[-1][2] == 0

    # A diagonal checks Manhattan distance, and equality must count as dragged.
    send_mouse(canvas, QEvent.MouseMove, origin + QPoint(5, 5), buttons=Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseMove, origin, buttons=Qt.LeftButton)
    canvas._step_tool_tick()
    assert tool.ticks[-1][2] == MOD_DRAGGED
    send_mouse(canvas, QEvent.MouseButtonRelease, origin, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseButtonRelease, origin, Qt.LeftButton)
    assert tool.events == [
        ("press", 0), ("move", 0), ("move", MOD_DRAGGED),
        ("move", MOD_DRAGGED), ("release", MOD_DRAGGED),
        ("press", 0), ("release", 0),
    ]


@pytest.mark.parametrize("travel, expected", [(0, 0), (9, 0), (10, MOD_DRAGGED)])
def test_release_without_a_move_still_measures_screen_travel(
    canvas, qapp, monkeypatch, travel, expected
):
    monkeypatch.setattr(canvas_widget_module.QApplication, "startDragDistance", lambda: 10)
    tool = TravelSpy()
    _, origin = _single_pixel_canvas(canvas, qapp, tool)
    send_mouse(canvas, QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseButtonRelease, origin + QPoint(travel, 0), Qt.LeftButton)
    assert tool.events == [("press", 0), ("release", expected)]


def test_screen_travel_reads_the_current_desktop_drag_distance(canvas, qapp, monkeypatch):
    tool = TravelSpy()
    _, origin = _single_pixel_canvas(canvas, qapp, tool)
    monkeypatch.setattr(canvas_widget_module.QApplication, "startDragDistance", lambda: 20)
    send_mouse(canvas, QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseMove, origin + QPoint(12, 0), buttons=Qt.LeftButton)
    assert tool.events[-1] == ("move", 0)
    monkeypatch.setattr(canvas_widget_module.QApplication, "startDragDistance", lambda: 10)
    send_mouse(canvas, QEvent.MouseMove, origin + QPoint(12, 0), buttons=Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseButtonRelease, origin, Qt.LeftButton)
    assert tool.events[-2:] == [("move", MOD_DRAGGED), ("release", MOD_DRAGGED)]


@pytest.mark.parametrize("move", [False, True])
def test_screen_drag_within_one_image_pixel_selects_it_then_a_click_clears(
    canvas, qapp, monkeypatch, move
):
    """Control: stop _stroke_modifiers from adding MOD_DRAGGED."""
    from daubed.tools.select import RectSelectTool

    monkeypatch.setattr(canvas_widget_module.QApplication, "startDragDistance", lambda: 10)
    doc, origin = _single_pixel_canvas(canvas, qapp, RectSelectTool())
    end = origin + QPoint(12, 0)
    assert canvas.image_position(origin)[:2] == canvas.image_position(end)[:2] == (7, 6)
    send_mouse(canvas, QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton)
    if move:
        send_mouse(canvas, QEvent.MouseMove, end, buttons=Qt.LeftButton)
        assert canvas.selection_preview == Selection.from_rect(Rect(7, 6, 1, 1))
        assert doc.selection is None
    send_mouse(canvas, QEvent.MouseButtonRelease, end, Qt.LeftButton)
    pixel = Selection.from_rect(Rect(7, 6, 1, 1))
    assert doc.selection == pixel
    assert canvas.selection_preview is None
    assert len(doc.history.undo_items()) == 1
    send_mouse(canvas, QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseButtonRelease, origin, Qt.LeftButton)
    assert doc.selection is None
    assert doc.history.undo_description == "Deselect"
    doc.history.undo(doc)
    assert doc.selection == pixel


def _islands_on_canvas(canvas, qapp, tool, kind="indexed"):
    """The Fill tests' islands document on the canvas with `tool`, and a
    function sending one mouse event at an image point (its corner, which a
    view point maps back into)."""
    from daubed.tools.base import ToolContext
    from tests.test_fill_tool import ISLAND_PAINT, PAINT_COLOR, islands_doc

    doc = islands_doc(kind)
    canvas.set_document(doc)
    canvas.set_context_factory(
        lambda: ToolContext(document=doc, palette_index=ISLAND_PAINT, primary_color=PAINT_COLOR)
    )
    canvas.set_tool(tool)
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def send(kind_of_event, point, modifiers=Qt.NoModifier):
        at = QPointF(canvas.mapFromScene(QPointF(*point)))
        if kind_of_event == "press":
            event = QMouseEvent(
                QEvent.MouseButtonPress, at, Qt.LeftButton, Qt.LeftButton, modifiers
            )
            canvas.mousePressEvent(event)
        elif kind_of_event == "move":
            event = QMouseEvent(QEvent.MouseMove, at, Qt.NoButton, Qt.LeftButton, modifiers)
            canvas.mouseMoveEvent(event)
        else:
            event = QMouseEvent(
                QEvent.MouseButtonRelease, at, Qt.LeftButton, Qt.NoButton, modifiers
            )
            canvas.mouseReleaseEvent(event)

    return doc, send


def test_a_real_shift_press_reaches_the_fill_and_a_later_plain_one_stays_local(canvas, qapp):
    """Shift held for the press and let go for the release: A and B fill.
    The next press, unmodified, fills only the island it lands on."""
    from daubed.tools.fill import FillTool
    from tests.test_fill_tool import ISLAND_PAINT, SLOT_A, SLOT_B, SLOT_D, island_cells

    tool = FillTool()
    doc, send = _islands_on_canvas(canvas, qapp, tool)
    send("press", (3, 3), Qt.ShiftModifier)
    send("release", (3, 3))
    painted = doc.layers[0].pixels == ISLAND_PAINT
    np.testing.assert_array_equal(painted, island_cells(SLOT_A, SLOT_B))

    send("press", (3, 8))
    send("release", (3, 8))
    painted = doc.layers[0].pixels == ISLAND_PAINT
    np.testing.assert_array_equal(painted, island_cells(SLOT_A, SLOT_B, SLOT_D))


def test_ctrl_and_shift_on_a_real_wand_press_add_every_match(canvas, qapp):
    """Both modifiers arrive: the click adds (Ctrl) the global match (Shift)
    to a base holding neither island."""
    from daubed.tools.select import WandSelectTool
    from tests.test_fill_tool import ISLANDS_SIZE, SLOT_A, SLOT_B, island_cells

    doc, send = _islands_on_canvas(canvas, qapp, WandSelectTool())
    base = Rect(7, 0, 5, ISLANDS_SIZE.h)
    doc.selection = Selection.from_rect(base)
    send("press", (3, 3), Qt.ControlModifier | Qt.ShiftModifier)
    send("release", (3, 3))
    np.testing.assert_array_equal(
        doc.selection.to_mask(doc.size), island_cells(base, SLOT_A, SLOT_B)
    )


def test_a_real_shift_started_recolour_drag_reaches_the_second_island(canvas, qapp):
    """Flood on Contiguous; Shift for the press only, the drag and release
    plain: the dab crossing B recolours it, and C, also crossed, stays."""
    from daubed.tools.recolour import RecolourTool
    from daubed.tools.select import MATCH_CONTIGUOUS
    from tests.test_fill_tool import ISLAND_NEAR, ISLAND_PAINT

    tool = RecolourTool()
    tool.set_option("flood", MATCH_CONTIGUOUS)
    doc, send = _islands_on_canvas(canvas, qapp, tool)
    send("press", (3, 3), Qt.ShiftModifier)
    for x in range(4, 16):
        send("move", (x, 3))
    for y in range(4, 9):
        send("move", (15, y))
    send("release", (15, 8))
    pixels = doc.layers[0].pixels
    assert pixels[8, 15] == ISLAND_PAINT
    assert pixels[3, 15] == ISLAND_NEAR
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize("step", [1.0, 64.0])
def test_a_pointer_event_hands_the_tool_the_exact_position(canvas, qapp, step):
    """The floored `x, y` and the fraction they came from, on press, move,
    release and the hover cursor path alike. At 64x a viewport pixel is 1/64 of
    an image pixel, so an integer-only context cannot pass this."""
    from daubed.tools.base import ToolContext

    seen = {}

    class Spy(Tool):
        name = "spy"

        def on_press(self, ctx, x, y, modifiers=0):
            seen["press"] = ctx.pointer

        def on_move(self, ctx, x, y, modifiers=0):
            seen["move"] = ctx.pointer

        def on_release(self, ctx, x, y, modifiers=0):
            seen["release"] = ctx.pointer

        def cursor_at(self, ctx, x, y):
            seen["cursor"] = ctx.pointer
            return None

    doc = make_doc(w=16, h=16)
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))
    canvas.set_tool(Spy())
    canvas.set_zoom_index(ZOOM_STEPS.index(step))
    canvas.centerOn(8.0, 8.0)
    qapp.processEvents()

    position = canvas.mapFromScene(QPointF(4.0, 4.0)) + QPoint(10, 10)
    expected = canvas.mapToScene(position)

    def event(kind, buttons=Qt.LeftButton):
        return QMouseEvent(
            kind, QPointF(position), Qt.LeftButton, buttons, Qt.NoModifier
        )

    canvas.mousePressEvent(event(QEvent.MouseButtonPress))
    canvas.mouseMoveEvent(event(QEvent.MouseMove))
    canvas.mouseReleaseEvent(event(QEvent.MouseButtonRelease, Qt.NoButton))

    assert set(seen) == {"press", "move", "release", "cursor"}
    for name, pointer in seen.items():
        assert (pointer.x, pointer.y) == (expected.x(), expected.y()), name
    if step > 1.0:
        assert seen["press"].x != math.floor(seen["press"].x), (
            "a fractional position is the point of the field"
        )


def test_a_context_built_without_a_pointer_event_has_no_pointer(canvas):
    """Paste starts a tool's work with no event, through the same factory."""
    from daubed.tools.base import ToolContext

    doc = make_doc()
    canvas.set_document(doc)
    canvas.set_context_factory(lambda: ToolContext(document=doc))

    assert canvas.tool_context().pointer is None


# ----------------------------------------------------------------------
# The raster wash, against the filled path it replaced
# ----------------------------------------------------------------------


def _dithered_selection(w=32, h=32) -> Selection:
    """Every other cell. The realistic bad case, not an exotic one: a run-rect
    fill path on this shape is one rectangle per cell, and dithering is
    ordinary in real sprite art."""
    mask = np.zeros((h, w), dtype=bool)
    mask[::2, ::2] = True
    mask[1::2, 1::2] = True
    return Selection(bounds=Rect(0, 0, w, h), packed=pack_mask(mask))


def _render_with_path_wash(canvas, qapp, monkeypatch):
    """The same view, with the wash painted the old way.

    `_run_rect_path` filled through `fillPath` is the slow,
    obviously-correct reference the raster is checked against, kept for exactly
    this.
    """

    def path_wash(self, painter, selection, shade, exposed, scale):
        painter.fillPath(run_rect_path(selection), shade)

    monkeypatch.setattr(
        canvas_widget_module.CanvasItem, "_paint_wash", path_wash
    )
    canvas.viewport().update()
    qapp.processEvents()
    return render_to_image(canvas)


def _differing_pixels(first: QImage, second: QImage) -> int:
    assert first.size() == second.size()
    return sum(
        1
        for y in range(first.height())
        for x in range(first.width())
        if first.pixel(x, y) != second.pixel(x, y)
    )


@pytest.mark.parametrize("scale_index_shift", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "alpha", [SELECTION_SHADE_ALPHA, SELECTION_PREVIEW_SHADE_ALPHA]
)
def test_the_raster_wash_is_the_filled_path_it_replaced(
    canvas, qapp, monkeypatch, scale_index_shift, alpha
):
    """Byte-identical at integer scales, which is what makes replacing a
    420 ms-per-repaint `fillPath` with a 1.3 ms raster a checkable change
    rather than merely a faster one.

    **Both alpha strengths**, because premultiplying is exactly the kind of
    arithmetic that agrees at one value and disagrees at another: the committed
    wash and the preview wash are the two the program actually serves.
    """
    canvas.set_document(make_doc(w=32, h=32))
    canvas.zoom_actual()
    for _ in range(scale_index_shift):
        canvas.zoom_in()
    canvas.center_on_image()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas._item._shade_colour.setAlpha(alpha)
    canvas.set_selection(_dithered_selection())
    qapp.processEvents()

    raster = render_to_image(canvas)
    reference = _render_with_path_wash(canvas, qapp, monkeypatch)
    assert _differing_pixels(raster, reference) == 0


def test_the_wash_still_follows_the_mask_and_not_the_bounding_box(canvas, qapp):
    """What the old `fillPath`-of-run-rects test asserted about the path, now
    asserted about what actually reaches the screen.

    The defect it guards has not changed: `fillRect` on the bounding box would
    tint a region the ants say is not selected. Only the mechanism has.
    """
    canvas.set_document(make_doc(w=16, h=16))
    canvas.zoom_actual()
    canvas.center_on_image()
    canvas.set_shade_colour(None)
    qapp.processEvents()
    plain = render_to_image(canvas)

    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas.set_selection(l_shaped_selection())
    qapp.processEvents()
    washed = render_to_image(canvas)

    origin = canvas.mapFromScene(QPointF(0.0, 0.0))

    def tinted(cell_x, cell_y):
        x = origin.x() + cell_x
        y = origin.y() + cell_y
        return plain.pixel(x, y) != washed.pixel(x, y)

    # Inside the L: tinted. In the missing quadrant: not.
    assert tinted(1, 1) and tinted(6, 1) and tinted(1, 6)
    assert not tinted(6, 6)


def test_the_wash_of_a_rectangle_takes_the_single_fill_rect_path(canvas, qapp):
    """A rect selection asks `Selection.window` a question it answers with a
    comparison rather than an array, so the common case allocates no buffer at
    all. Pinned because the saving is invisible in the render."""
    canvas.set_document(make_doc(w=16, h=16))
    canvas.zoom_actual()
    canvas.center_on_image()
    canvas.set_selection(Selection.from_rect(Rect(2, 2, 6, 6)))
    qapp.processEvents()
    render_to_image(canvas)
    assert canvas._item._wash_buffer is None


def test_the_raster_wash_is_still_the_filled_path_when_scrolled(
    canvas, qapp, monkeypatch
):
    """The clipping case, which the centred equivalence cases cannot reach.

    The wash is now built only for the cells inside `exposedRect`, so a view
    scrolled so that part of the selection is off screen is where a window that
    is off by a cell, or that indexes the mask relative to the wrong origin,
    would show.

    **It does not cover the floor-versus-truncate case**, checked rather than
    assumed: reverting `cell_window` to `int()` leaves this green, because the
    exposed rect here is entirely positive and the two agree there. The
    negative side is reachable only through the overscroll margin, where
    nothing of the selection is on screen to compare. That case is asserted
    directly on the helper instead, and that assertion does go red.
    """
    canvas.set_document(make_doc(w=64, h=64))
    canvas.zoom_actual()
    for _ in range(2):
        canvas.zoom_in()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas.set_selection(_dithered_selection(64, 64))
    canvas.horizontalScrollBar().setValue(
        canvas.horizontalScrollBar().maximum() // 2
    )
    canvas.verticalScrollBar().setValue(canvas.verticalScrollBar().maximum() // 3)
    qapp.processEvents()

    raster = render_to_image(canvas)
    reference = _render_with_path_wash(canvas, qapp, monkeypatch)
    assert _differing_pixels(raster, reference) == 0


# ----------------------------------------------------------------------
# The windowed outline
# ----------------------------------------------------------------------


def test_a_window_inside_a_solid_mask_traces_no_boundary_at_all():
    """The clip seam must not become an edge, and this is the assertion that
    says so.

    The boundary of a *window* is not a boundary of the *selection*. Padding
    the window with False, which is what tracing an isolated slice amounts to,
    draws a box around the visible area: a line of ants across the middle of a
    region that is entirely selected. Reading the window one cell oversized out
    of the mask gives the outermost cells their real neighbours instead.
    """
    selection = Selection(
        bounds=Rect(0, 0, 64, 64), packed=pack_mask(np.ones((64, 64), dtype=bool))
    )
    inner = trace_selection(selection, Rect(16, 16, 16, 16))
    assert inner.isEmpty()

    # The document edge, by contrast, genuinely is a boundary.
    corner = trace_selection(selection, Rect(0, 0, 16, 16))
    assert not corner.isEmpty()


def test_a_windowed_trace_agrees_with_the_full_trace_where_they_overlap():
    """Clipping changes how much is traced, never what is traced."""
    selection = l_shaped_selection()
    full = trace_selection(selection)
    windowed = trace_selection(selection, Rect(0, 0, 8, 8))
    assert path_points(windowed) == path_points(full)


def test_the_rendered_outline_is_the_same_whether_it_is_clipped_or_not(
    canvas, qapp, monkeypatch
):
    """End to end, on a document big enough that the window genuinely clips.

    The margin puts every seam a full dash period off screen, so a clipped
    trace and an unclipped one have to reach the screen identically. Checked
    rather than assumed: setting the margin and the tile to nothing turns this
    red with about twenty thousand differing pixels.

    **It does not cover the false-seam case**, also checked: zero-padding the
    traced window instead of reading its neighbours out of the mask leaves this
    green, because the spurious edges land in the very margin this asserts is
    off screen. That one is caught by
    `test_a_window_inside_a_solid_mask_traces_no_boundary_at_all`, which does
    go red.
    """
    canvas.set_document(make_doc(w=640, h=640))
    canvas.zoom_actual()
    canvas.set_shade_colour(None)
    canvas.set_selection(_dithered_selection(640, 640))
    canvas.horizontalScrollBar().setValue(
        canvas.horizontalScrollBar().maximum() // 2
    )
    canvas.verticalScrollBar().setValue(canvas.verticalScrollBar().maximum() // 2)
    qapp.processEvents()
    # The window really is narrower than the selection, or this proves nothing.
    clipped = render_to_image(canvas)
    cached = canvas._item._band_cache[0]
    assert cached.window.w < 640 or cached.window.h < 640
    assert cached.step == 1, "at 1:1 nothing is reduced"

    monkeypatch.setattr(
        canvas_widget_module,
        "trace_local",
        lambda selection, window, reduction: trace_local(selection, None, reduction),
    )
    canvas._item._band_cache = []
    canvas.viewport().update()
    qapp.processEvents()
    unclipped = render_to_image(canvas)
    assert _differing_pixels(clipped, unclipped) == 0


# ----------------------------------------------------------------------
# Below 1:1, where clipping cannot help
# ----------------------------------------------------------------------


def test_the_reduction_collapses_a_block_if_any_cell_in_it_is_set():
    flags = np.zeros((4, 4), dtype=bool)
    flags[0, 0] = True
    flags[3, 3] = True
    reduced = reduce_any(flags, 2)
    assert reduced.shape == (2, 2)
    assert reduced[0, 0] and reduced[1, 1]
    assert not reduced[0, 1] and not reduced[1, 0]


def test_the_reduction_is_the_identity_at_one():
    flags = np.array([[True, False], [False, True]])
    assert reduce_any(flags, 1) is flags


@pytest.mark.parametrize("step", [1, 2, 3, 8])
def test_a_max_reduced_coverage_crosses_half_exactly_where_the_ants_do(step):
    """The identity a feathered selection's wash rests on: a block whose
    largest coverage is at least 128 is a block holding a cell at 50%, so the
    wash (from `reduce_max`) and the ants (from `reduce_any` of the 50% shape)
    cannot disagree about which blocks are selected."""
    rng = np.random.default_rng(20260923 + step)
    coverage = rng.integers(0, 256, size=(24 * step, 24 * step), dtype=np.uint8)
    # Mostly low, so blocks land on both sides of 50% at every step.
    coverage = (coverage // 3).astype(np.uint8)
    coverage[rng.random(coverage.shape) < 0.02] = 200
    assert np.array_equal(
        reduce_any(coverage >= 128, step), reduce_max(coverage, step) >= 128
    )
    reduced = reduce_max(coverage, step)
    assert reduced.any() and not (reduced >= 128).all()


def _feathered_blob(radius: int = 4) -> Selection:
    """An L-shaped selection feathered, so its 50% edge has corners in both
    directions, on a document large enough that no edge touches it."""
    from daubed.ops.feather import feather_selection

    mask = np.ones((16, 16), dtype=bool)
    mask[8:, 8:] = False
    return feather_selection(
        Selection.from_mask(Rect(8, 8, 16, 16), mask), radius, Rect(0, 0, 40, 40)
    )


def _segments(path) -> list:
    """A traced path's edges as sorted (start, end) pairs: the tracer emits
    one moveTo and one lineTo per run."""
    points = [
        (path.elementAt(i).x, path.elementAt(i).y) for i in range(path.elementCount())
    ]
    return sorted(zip(points[::2], points[1::2]))


def test_the_ants_of_a_feathered_selection_trace_its_50_percent_shape():
    """No tracer change: the ants read `packed`, which a feather keeps as
    `coverage >= 128`, so they sit on the edge the user feathered rather than
    out at the faintest tail."""
    feathered = _feathered_blob()
    assert feathered.coverage is not None
    half = Selection.from_mask(feathered.bounds, feathered.coverage >= 128)
    assert half.bounds != feathered.bounds, "the tail must reach past the 50% edge"
    traced = _segments(trace_selection(feathered))
    assert traced
    assert traced == _segments(trace_selection(half))


def _wash_levels(canvas, qapp, selection):
    """The wash buffer's alpha bytes, painted at 1:1 with the whole
    selection exposed, so the buffer's cells are the selection's bounds."""
    canvas.set_document(make_doc(w=40, h=40))
    canvas.zoom_actual()
    canvas.center_on_image()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas.set_selection(selection)
    qapp.processEvents()
    render_to_image(canvas)
    buffer = canvas._item._wash_buffer
    assert buffer is not None, "a feathered selection must paint a raster wash"
    bounds = selection.bounds
    assert (buffer.size.w, buffer.size.h) == (bounds.w, bounds.h)
    return (buffer.array >> 24).astype(np.int64)


def test_a_feathered_wash_fades_with_the_coverage(canvas, qapp):
    """A cell at a quarter coverage washes at a quarter of the interior's
    alpha. The boolean wash paints it not at all, being under 50%."""
    coverage = np.full((6, 6), 255, dtype=np.uint8)
    coverage[0, :] = 64
    selection = Selection.from_coverage(Rect(10, 10, 6, 6), coverage)
    assert selection.coverage is not None
    levels = _wash_levels(canvas, qapp, selection)
    interior = levels[3, 3]
    assert interior > 0
    assert abs(levels[0, 3] - round(interior * 64 / 255)) <= 1


def test_a_feathered_rectangle_washes_at_its_coverage_rather_than_solid(canvas, qapp):
    """All at or above 50%, so `packed` is None and the ants are its bounds,
    but it is still not the plain rectangle a single `fillRect` would wash."""
    coverage = np.full((4, 4), 255, dtype=np.uint8)
    coverage[:, 0] = 200
    selection = Selection.from_coverage(Rect(10, 10, 4, 4), coverage)
    assert selection.packed is None and selection.coverage is not None
    levels = _wash_levels(canvas, qapp, selection)
    assert abs(levels[1, 0] - round(levels[1, 2] * 200 / 255)) <= 1


def test_a_reduced_trace_lands_on_the_reduced_grid_not_between_it():
    """Emitted coordinates are multiplied back up, so the ants sit on document
    pixels rather than on fractions of one."""
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    selection = Selection(bounds=Rect(0, 0, 32, 32), packed=pack_mask(mask))
    reduced = trace_selection(selection, Rect(0, 0, 32, 32), reduction=4)
    points = path_points(reduced)
    assert points
    assert all(x % 4 == 0 and y % 4 == 0 for x, y in points)


def test_the_wash_buffer_is_reduced_below_one_to_one(canvas, qapp):
    """What bounds the memory: at zoom-to-fit the whole document is exposed, so
    an unreduced buffer for a 5000x5000 selection is 100 MB of uint32 per
    repaint."""
    canvas.set_document(make_doc(w=256, h=256))
    canvas.set_zoom_index(ZOOM_STEPS.index(0.25))
    canvas.center_on_image()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas.set_selection(_dithered_selection(256, 256))
    qapp.processEvents()
    render_to_image(canvas)

    item = canvas._item
    reduction = item._band_cache[0].step
    assert reduction > 1, "below 1:1 the trace must actually be reduced"
    assert item._wash_buffer is not None
    assert item._wash_buffer.size.w < 256


def test_the_wash_and_the_ants_reduce_on_the_same_grid(canvas, qapp):
    """Wash and outline agree *by construction*: the wash buffer is the
    interior of the very reduced mask the outline was traced from, one cached
    array, not a second reduction that has to be kept on the same grid and the
    same step. Let the two drift and the wash tints a block the ants exclude,
    which is the single failure this wash design exists to prevent.

    On a document much larger than the view, so the outline's window (grown by
    a dash period and rounded to its tile) is not the exposed rect: a wash
    reducing its own exposed window would come out a different shape. And one
    entry for the selection, so a wash that asked for its own trace at another
    step cannot pass by reading back its own entry.
    """
    rng = np.random.default_rng(20260928)
    mask = rng.random((1600, 1600)) < 0.2
    selection = Selection(bounds=Rect(0, 0, 1600, 1600), packed=pack_mask(mask))
    canvas.set_document(make_doc(w=1600, h=1600))
    canvas.set_zoom_index(ZOOM_STEPS.index(0.5))
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas.set_selection(selection)
    canvas._item._band_cache = []
    qapp.processEvents()
    render_to_image(canvas)

    bands = [e for e in canvas._item._band_cache if e.packed is selection.packed]
    assert len(bands) == 1
    band = bands[0]
    assert band.step > 1, "below 1:1 there must be a reduction"
    assert band.window.w < 1600, "the window must actually clip"
    interior = band.trace.padded[1:-1, 1:-1]
    assert interior.any() and not interior.all()
    washed = (canvas._item._wash_buffer.array >> 24) != 0
    assert washed.shape == interior.shape
    assert np.array_equal(washed, interior)


def _counting_reductions(monkeypatch) -> dict:
    """Count every block reduction, the tracer's and the painter's alike."""
    calls = {"any": 0, "max": 0}
    real_any, real_max = ants_module.reduce_any, ants_module.reduce_max

    def counting_any(flags, step):
        calls["any"] += 1
        return real_any(flags, step)

    def counting_max(values, step):
        calls["max"] += 1
        return real_max(values, step)

    for module in (ants_module, canvas_widget_module):
        monkeypatch.setattr(module, "reduce_any", counting_any, raising=False)
        monkeypatch.setattr(module, "reduce_max", counting_max, raising=False)
    return calls


@pytest.mark.parametrize("feathered", [False, True], ids=["hard", "feathered"])
def test_a_still_band_reduces_its_mask_once_however_often_it_repaints(
    canvas, qapp, monkeypatch, feathered
):
    """The ant timer repaints every 125 ms with nothing moving. Rebuilding the
    wash's reduction on each of those put a still 5000x5000 feather at fit
    over the tick on its own (about 35 ms a repaint, times four for slower
    hardware), so both reductions are cached with the trace and a still band
    pays for them once."""
    calls = _counting_reductions(monkeypatch)
    canvas.set_document(make_doc(w=256, h=256))
    canvas.set_zoom_index(ZOOM_STEPS.index(0.25))
    canvas.center_on_image()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas.set_selection(_feathered_blob() if feathered else _dithered_selection(256, 256))
    qapp.processEvents()
    for _ in range(4):
        render_to_image(canvas)
    assert canvas._item._wash_buffer is not None, "the wash must have painted"
    assert canvas._item._band_cache[0].step > 1
    assert calls == {"any": 1, "max": 1 if feathered else 0}


def _noise_selection(bounds: Rect, seed: int, density: float = 0.3) -> Selection:
    """A hard mask with no structure, so any re-phasing of the reduction
    blocks changes which blocks come out set."""
    rng = np.random.default_rng(seed)
    mask = rng.random((bounds.h, bounds.w)) < density
    return Selection(bounds=bounds, packed=pack_mask(mask))


def test_a_translated_band_reuses_its_trace_on_the_selections_own_grid(
    canvas, qapp, monkeypatch
):
    """What the bounds tool hands the canvas on every mouse-move of a drag: a
    new `Selection` sharing the mask arrays, here moved by 3 at a reduction of
    4. On a reduction grid fixed to the document that re-phases every block,
    so each move was a fresh trace; on the selection's own grid the moved
    shape reduces identically and the trace runs once.

    **Both halves are needed.** The count alone would pass for a cache that
    handed back the first move's path for a shape that should now reduce
    differently, so each move's cached path is also checked against tracing
    that moved selection afresh.
    """
    traces = []
    real_trace = canvas_widget_module.trace_local

    def counting_trace(selection, window, reduction):
        traces.append(reduction)
        return real_trace(selection, window, reduction)

    monkeypatch.setattr(canvas_widget_module, "trace_local", counting_trace)
    canvas.set_document(make_doc(w=256, h=256))
    canvas.set_zoom_index(ZOOM_STEPS.index(0.25))
    canvas.center_on_image()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    base = _noise_selection(Rect(16, 20, 160, 150), seed=20260928, density=0.05)
    moves = [base.translated(3 * k, 0) for k in range(5)]
    for selection in moves:
        canvas.set_selection(selection)
        qapp.processEvents()
        render_to_image(canvas)

    assert traces == [4]
    band = canvas._item._band_cache[0]
    for selection in moves:
        x, y = selection.bounds.x, selection.bounds.y
        fresh = trace_selection(selection, band.window.translated(x, y), band.step)
        assert _segments(band.trace.path.translated(float(x), float(y))) == _segments(
            fresh
        )


def _counting_traces(monkeypatch) -> list:
    traces = []
    real_trace = canvas_widget_module.trace_local

    def counting_trace(selection, window, reduction):
        traces.append(selection)
        return real_trace(selection, window, reduction)

    monkeypatch.setattr(canvas_widget_module, "trace_local", counting_trace)
    return traces


def _fresh_arrays(selection: Selection, dx: int) -> Selection:
    """What Move's `selection_for` builds each mouse-move: the same content
    moved, in arrays of its own."""
    return Selection(
        bounds=selection.bounds.translated(dx, 0),
        packed=selection.packed.copy(),
    )


def test_a_band_rebuilt_from_equal_arrays_every_move_traces_once(
    canvas, qapp, monkeypatch
):
    """Move's drag: a fresh `Selection` with fresh arrays of equal content on
    every mouse-move, so identity never matches. The mask is compared by
    content instead (about 0.14 ms at 5000x5000, against a trace of about
    20 ms at fit), and a floating piece's band draws no wash, so the trace is
    the whole per-move cost this saves."""
    traces = _counting_traces(monkeypatch)
    canvas.set_document(make_doc(w=256, h=256))
    canvas.set_zoom_index(ZOOM_STEPS.index(0.25))
    canvas.center_on_image()
    canvas.set_pixels_in_hand(True)
    base = _noise_selection(Rect(16, 20, 160, 150), seed=20260930, density=0.05)
    moves = [_fresh_arrays(base, 3 * k) for k in range(5)]
    for selection in moves:
        canvas.set_selection_preview(selection)
        qapp.processEvents()
        render_to_image(canvas)
    canvas.set_pixels_in_hand(False)

    assert len(traces) == 1
    band = canvas._item._band_cache[0]
    last = moves[-1]
    assert band.packed is last.packed, "the hit is recorded under the new arrays"
    x, y = last.bounds.x, last.bounds.y
    fresh = trace_selection(last, band.window.translated(x, y), band.step)
    assert _segments(band.trace.path.translated(float(x), float(y))) == _segments(fresh)


def test_a_band_of_the_same_size_but_different_content_is_traced_afresh(
    canvas, qapp, monkeypatch
):
    """The equality fallback's correctness: matching size, window and step
    are what make a comparison worth doing, never a reason to skip it."""
    traces = _counting_traces(monkeypatch)
    canvas.set_document(make_doc(w=256, h=256))
    canvas.set_zoom_index(ZOOM_STEPS.index(0.25))
    canvas.center_on_image()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    first = _noise_selection(Rect(16, 20, 160, 150), seed=1, density=0.05)
    second = _noise_selection(Rect(16, 20, 160, 150), seed=2, density=0.05)
    for selection in (first, second):
        canvas.set_selection(selection)
        qapp.processEvents()
        render_to_image(canvas)

    assert traces == [first, second]
    band = canvas._item._band_cache[0]
    assert band.packed is second.packed
    x, y = second.bounds.x, second.bounds.y
    fresh = trace_selection(second, band.window.translated(x, y), band.step)
    assert _segments(band.trace.path.translated(float(x), float(y))) == _segments(fresh)


def test_equal_masks_share_a_trace_but_not_a_feathers_wash(canvas, qapp):
    """Two feathers with the same 50% shape trace the same ants, so the
    second reuses the first's trace, but they are different feathers: a tail
    at a quarter coverage in one and at 40% in the other must wash at its own
    strength, not at the one the cache met first."""
    faint = np.full((6, 6), 255, dtype=np.uint8)
    faint[0, :] = 64
    stronger = faint.copy()
    stronger[0, :] = 100
    first = Selection.from_coverage(Rect(10, 10, 6, 6), faint)
    second = Selection.from_coverage(Rect(10, 10, 6, 6), stronger)
    assert np.array_equal(first.packed, second.packed)
    assert first.packed is not second.packed

    _wash_levels(canvas, qapp, first)
    canvas.set_selection(second)
    qapp.processEvents()
    render_to_image(canvas)
    band, earlier = canvas._item._band_cache
    assert band.coverage is second.coverage
    assert band.trace is earlier.trace, "the trace was shared"
    levels = (canvas._item._wash_buffer.array >> 24).astype(np.int64)
    interior = levels[3, 3]
    assert abs(levels[0, 3] - round(interior * 100 / 255)) <= 1


def test_an_off_grid_selections_wash_is_the_raster_its_ants_were_traced_from(
    canvas, qapp
):
    """At `bounds.x = 3` and a reduction of 4 the selection's grid and the
    document's disagree by three cells, which is the case where a wash reduced
    on the document grid would tint blocks the locally traced ants do not
    enclose. The reduced mask is checked against an independent reduction of
    the selection's own cells, padded out to whole blocks from its corner, and
    the wash buffer against that mask."""
    canvas.set_document(make_doc(w=256, h=256))
    canvas.set_zoom_index(ZOOM_STEPS.index(0.25))
    canvas.center_on_image()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    selection = _noise_selection(Rect(3, 5, 150, 141), seed=20260929, density=0.03)
    canvas.set_selection(selection)
    qapp.processEvents()
    render_to_image(canvas)

    band = canvas._item._band_cache[0]
    assert band.step == 4
    bounds = selection.bounds
    cells = np.zeros((-(-bounds.h // 4) * 4, -(-bounds.w // 4) * 4), dtype=bool)
    cells[: bounds.h, : bounds.w] = selection.window(bounds)
    expected = reduce_any(cells, 4)
    assert expected.any() and not expected.all()
    interior = band.trace.padded[1:-1, 1:-1]
    assert np.array_equal(interior, expected)
    washed = (canvas._item._wash_buffer.array >> 24) != 0
    assert np.array_equal(washed, interior)


@pytest.mark.parametrize("zoom", [0.25, 8.0, "fit"])
def test_a_feathered_selections_ants_enclose_exactly_the_blocks_washed_at_half(
    canvas, qapp, zoom
):
    """Off the document's grid (bounds at 3, 5) so a wash levelled on another
    grid than the ants' would disagree. At every zoom the blocks the ants
    enclose are the blocks whose wash level is at least half, and the wash
    carries on fading past them."""
    from daubed.ops.feather import feather_selection

    side = 600 if zoom == "fit" else 256
    canvas.set_document(make_doc(w=side, h=side))
    if zoom == "fit":
        canvas.zoom_fit()
    else:
        canvas.set_zoom_index(ZOOM_STEPS.index(zoom))
    canvas.center_on_image()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    hard = _noise_selection(Rect(3, 5, side // 2, side // 2 - 7), seed=20260930, density=0.6)
    selection = feather_selection(hard, 2, Rect(0, 0, side, side))
    assert selection.coverage is not None
    canvas.set_selection(selection)
    qapp.processEvents()
    render_to_image(canvas)

    (band,) = [e for e in canvas._item._band_cache if e.coverage is selection.coverage]
    assert (band.step > 1) == (zoom != 8.0)
    interior = band.trace.padded[1:-1, 1:-1]
    assert interior.any() and not interior.all()
    assert np.array_equal(band.levels >= 128, interior)
    alpha = (canvas._item._wash_buffer.array >> 24).astype(np.int64)
    assert alpha.shape == interior.shape
    assert (alpha[interior] > 0).all()
    assert ((alpha > 0) & ~interior).any(), "the wash must fade on past the ants"
    assert not (alpha[band.levels == 0] > 0).any()
    by_level = alpha.ravel()[np.argsort(band.levels.ravel(), kind="stable")]
    assert (np.diff(by_level) >= 0).all(), "a fainter level washed more strongly"
    if band.step > 1:
        bounds, region = selection.bounds, band.trace.region
        step = band.step
        assert region.x % step == 0 and region.y % step == 0
        cells = np.zeros((-(-region.h // step) * step, -(-region.w // step) * step), bool)
        cells[: region.h, : region.w] = selection.window(region.translated(bounds.x, bounds.y))
        assert np.array_equal(interior, reduce_any(cells, step))


def test_at_one_to_one_a_traced_selection_is_its_origin_trace_moved():
    """At a reduction of 1 there are no blocks, so the selection's own grid
    and the document's are the same one and tracing locally must change
    nothing: the path of a mask at (5, 3) is the path of the same mask at the
    origin, moved by (5, 3), point for point, clipped or not. This is what
    keeps the local grid from reaching the zooms sprite work lives at."""
    packed = l_shaped_selection().packed
    at_origin = Selection(bounds=Rect(0, 0, 8, 8), packed=packed)
    moved = Selection(bounds=Rect(5, 3, 8, 8), packed=packed)

    def shifted(path):
        return sorted(
            ((x0 + 5, y0 + 3), (x1 + 5, y1 + 3)) for (x0, y0), (x1, y1) in _segments(path)
        )

    assert _segments(trace_selection(moved)) == shifted(trace_selection(at_origin))
    assert _segments(trace_selection(moved, Rect(5, 3, 5, 8))) == shifted(
        trace_selection(at_origin, Rect(0, 0, 5, 8))
    )


def _ink_bounds(before: QImage, after: QImage) -> tuple[int, int, int, int]:
    """The device-pixel bounding box of every pixel that changed."""
    xs, ys = [], []
    for y in range(before.height()):
        for x in range(before.width()):
            if before.pixel(x, y) != after.pixel(x, y):
                xs.append(x)
                ys.append(y)
    assert xs, "nothing was drawn"
    return min(xs), min(ys), max(xs), max(ys)


def test_the_ants_are_drawn_at_the_selection_not_at_its_own_origin(canvas, qapp):
    """The outline is cached in the selection's own frame and stroked through
    a translate to its bounds' corner. A band missing that translate draws a
    correct shape in the wrong place, which no path-level test can see."""
    canvas.set_document(make_doc(w=32, h=32))
    canvas.zoom_actual()
    canvas.zoom_in()
    canvas.center_on_image()
    canvas.set_shade_colour(None)
    qapp.processEvents()
    plain = render_to_image(canvas)
    canvas.set_selection(
        Selection(bounds=Rect(13, 9, 8, 8), packed=l_shaped_selection().packed)
    )
    qapp.processEvents()
    left, top, right, bottom = _ink_bounds(plain, render_to_image(canvas))
    corner = canvas.mapFromScene(QPointF(13.0, 9.0))
    far = canvas.mapFromScene(QPointF(21.0, 17.0))
    assert abs(left - corner.x()) <= 1 and abs(top - corner.y()) <= 1
    assert abs(right - far.x()) <= 1 and abs(bottom - far.y()) <= 1


@pytest.mark.parametrize("zoom_ins", [0, 2])
def test_an_offset_selections_raster_wash_is_the_filled_path_it_replaced(
    canvas, qapp, monkeypatch, zoom_ins
):
    """The equivalence cases above all sit at the document origin, where the
    selection's frame and the scene coincide. The wash is drawn in the
    selection's frame through a translate of its own, so it needs a case
    where that translate is not zero."""
    canvas.set_document(make_doc(w=48, h=48))
    canvas.zoom_actual()
    for _ in range(zoom_ins):
        canvas.zoom_in()
    canvas.center_on_image()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    mask = _dithered_selection(20, 16)
    canvas.set_selection(Selection(bounds=Rect(7, 5, 20, 16), packed=mask.packed))
    qapp.processEvents()

    raster = render_to_image(canvas)
    reference = _render_with_path_wash(canvas, qapp, monkeypatch)
    assert _differing_pixels(raster, reference) == 0


def test_a_sprite_work_zoom_is_never_reduced(canvas, qapp):
    """Sprite work lives at 400-800%. The reduction must be incapable of
    reaching it, which is asserted here through the widget as well as on the
    pure helper, because it is the wiring that decides which scale is asked
    about."""
    canvas.set_document(make_doc(w=64, h=64))
    canvas.zoom_actual()
    for _ in range(3):
        canvas.zoom_in()
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas.set_selection(_dithered_selection(64, 64))
    qapp.processEvents()
    render_to_image(canvas)
    assert canvas._item._band_cache[0].step == 1


# ----------------------------------------------------------------------
# Ring of tile copies
# ----------------------------------------------------------------------


def make_bands(w=129, h=64) -> Document:
    """Left half a distinct red, right half a distinct blue.

    Halves rather than single columns: below 1:1 the reduction is
    area-weighted, so a one-column band never reaches a device pixel
    undiluted and the seam it was meant to mark comes back a blend.
    """
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 0, 255, 255]], dtype=np.uint8
    )
    palette = Palette(entries=entries, trns_length=3)
    columns = np.where(np.arange(w) < w // 2, 1, 2).astype(np.uint8)
    pixels = np.tile(columns, (h, 1))
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ascontiguousarray(pixels, dtype=np.uint8))],
        palette=palette,
    )


def tile_both(canvas):
    """Tiling mode Both on `canvas`: the full 3x3 ring, drawn because the show
    switch starts on. The mode lives in the symmetry's two tile flags."""
    canvas.set_symmetry(
        dataclasses.replace(canvas.symmetry, tile_horizontal=True, tile_vertical=True)
    )


def _park_at(canvas, qapp, index):
    """Sit at ladder step `index`, centred, with a repaint's worth of events
    drained. A ring that grows re-fits on the way in, so the step has to be
    chosen after it rather than before."""
    canvas._ladder.set_index(index)
    canvas._apply_scale()
    canvas.center_on_image()
    qapp.processEvents()


def _centre_device_rect(canvas):
    """The centre copy's own device rect, as the view currently maps it."""
    size = canvas.image_size
    top_left = canvas.mapFromScene(QPointF(0.0, 0.0))
    bottom_right = canvas.mapFromScene(QPointF(float(size.w), float(size.h)))
    return QRectF(
        top_left.x(),
        top_left.y(),
        bottom_right.x() - top_left.x(),
        bottom_right.y() - top_left.y(),
    )


def test_the_show_switch_starts_on_with_no_ring_until_a_mode_is_set(canvas):
    """The switch only shows or hides the copies a tiling mode lays out, so
    it starts on and still draws nothing until a mode is set."""
    assert canvas.tiling_enabled
    assert canvas.ring_axes == (False, False)
    canvas.set_document(make_doc())
    assert canvas.ring_axes == (False, False)
    assert not canvas._item.ring_shown
    tile_both(canvas)
    assert canvas.ring_axes == canvas._item.ring_axes == (True, True)
    canvas.set_tiling_enabled(False)
    assert not canvas.tiling_enabled
    assert not canvas._item.tiling_enabled
    assert canvas.ring_axes == (False, False)


def test_the_bounding_rect_covers_the_ring_only_while_tiling_is_on(canvas):
    canvas.set_document(make_doc(w=16, h=16))
    # Either way with the extent outline's margin on top: it is always drawn.
    margin = EXTENT_OUTLINE_MARGIN
    assert canvas._item.boundingRect() == QRectF(0.0, 0.0, 16.0, 16.0).adjusted(
        -margin, -margin, margin, margin
    )
    tile_both(canvas)
    assert canvas._item.boundingRect() == QRectF(-16.0, -16.0, 48.0, 48.0).adjusted(
        -margin, -margin, margin, margin
    )


def _ring_rect_for(canvas, tile_horizontal, tile_vertical):
    """The item's bounding rect under that tiling mode, less the extent
    outline's margin, which is always drawn."""
    canvas.set_symmetry(
        Symmetry(tile_horizontal=tile_horizontal, tile_vertical=tile_vertical)
    )
    margin = EXTENT_OUTLINE_MARGIN
    return canvas._item.boundingRect().adjusted(margin, margin, -margin, -margin)


def test_a_horizontal_ring_is_a_row_of_three_copies(canvas):
    canvas.set_document(make_doc(w=16, h=12))
    assert _ring_rect_for(canvas, True, False) == QRectF(-16.0, 0.0, 48.0, 12.0)


def test_a_vertical_ring_is_a_column_of_three_copies(canvas):
    canvas.set_document(make_doc(w=16, h=12))
    assert _ring_rect_for(canvas, False, True) == QRectF(0.0, -12.0, 16.0, 36.0)


def test_with_the_show_switch_off_a_tiling_mode_covers_the_image_alone(canvas):
    canvas.set_document(make_doc(w=16, h=12))
    canvas.set_tiling_enabled(False)
    assert _ring_rect_for(canvas, True, True) == QRectF(0.0, 0.0, 16.0, 12.0)


def test_tiling_draws_the_document_at_all_nine_origins(canvas, qapp):
    """Every cell of the 3x3 carries image ink, and the eight ghosts carry the
    same ink as the centre: a dimmed ghost is a worse seam comparison, which
    is the whole point of the mode."""
    canvas.set_document(make_doc(w=32, h=32, stripe=True))
    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(2.0))
    image = render_to_image(canvas)

    centre = _centre_device_rect(canvas)
    samples = {}
    for row in (-1, 0, 1):
        for column in (-1, 0, 1):
            x = int(centre.x() + (column + 0.5) * centre.width())
            y = int(centre.y() + (row + 0.5) * centre.height())
            samples[(column, row)] = image.pixel(x, y)
    assert len(samples) == 9
    assert set(samples.values()) == {samples[(0, 0)]}


def test_an_edit_at_the_right_edge_repaints_the_west_ghost_in_the_same_update(
    canvas, qapp
):
    """Guard: the scene change a narrow edit reports covers every copy of it,
    and the next render shows the edit on the west ghost as on the centre.
    The view repaints its whole viewport on any change, which is what keeps a
    ghost from lagging the centre."""
    doc = make_doc(w=16, h=16)
    canvas.set_document(doc)
    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(4.0))
    render_to_image(canvas)
    qapp.processEvents()
    changed = []
    canvas.scene().changed.connect(changed.extend)

    layer = doc.layers[0]
    layer.pixels[4:8, 13:16] = 2
    layer.touch()
    canvas.invalidate(Rect(13, 4, 3, 4), layer)
    qapp.processEvents()

    scheduled = QRectF()
    for region in changed:
        scheduled = scheduled.united(region)
    for column in (-1, 0, 1):
        assert scheduled.contains(QRectF(13.0 + 16 * column, 4.0, 3.0, 4.0)), scheduled
    image = render_to_image(canvas)
    centre = _centre_device_rect(canvas)
    at = QPointF(14.5 * 4, 5.5 * 4)
    shown = image.pixel(int(centre.x() + at.x()), int(centre.y() + at.y()))
    west = image.pixel(int(centre.x() - centre.width() + at.x()), int(centre.y() + at.y()))
    assert qBlue(shown) > qRed(shown) and west == shown


#: Zoom step and document width pairs where a wrong-by-one seam is *visible*.
#:
#: Both halves are measured rather than picked for convenience, because most
#: combinations hide the defect completely.
#:
#: Below 1:1 the exposure is 1/2 with a width congruent to 5 or 7 modulo 8.
#: The step alone decides nothing: at 1/3 and 2/5 the overscroll margin makes
#: the mapped left edge and the mapped width share a fractional part exactly,
#: and the seam arithmetic is then correct however the tiles are rounded, at
#: every width there is. Measured over widths 100 to 169 at seven sub-1:1
#: steps, blitting each tile from its own rounded mapping fails 32 cases and
#: none of them are at 1/3 or 2/5.
#:
#: Above 1:1 the exposure is any width that is not a clean multiple, at a
#: fractional step, which is the `drawImage` path rather than the reduced-blit
#: one.
SEAM_CASES = [
    (1 / 2, 101),
    (1 / 2, 111),
    (1 / 2, 119),
    (1 / 2, 127),
    (1.25, 127),
    (1.25, 129),
    (1.25, 131),
    (1.75, 127),
    (1.75, 129),
    (1.75, 131),
]


@pytest.mark.parametrize(("scale", "width"), SEAM_CASES)
def test_a_ghost_meets_the_centre_copy_with_no_gap_and_no_duplicate(
    canvas, qapp, scale, width
):
    """The wrong-by-one class, pinned to zooms where the rounding can actually
    go wrong. See `SEAM_CASES` for how those were chosen.

    Two assertions, one per direction. The device pixel immediately left of
    the centre copy's left edge must be the west ghost's blue right half: a
    one-pixel gap puts the backdrop there instead. The pixel at that edge
    must be the centre's own red left half: a duplicated column puts the
    ghost's blue over it, since the ghosts are drawn after the centre.
    """
    canvas.set_document(make_bands(width, 64))
    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(scale))
    image = render_to_image(canvas)

    centre = _centre_device_rect(canvas)
    row = int(centre.y() + centre.height() / 2)
    left = int(round(centre.x()))

    ghost = image.pixel(left - 1, row)
    assert qBlue(ghost) > qRed(ghost), (
        f"gap at the west seam: {QColor(ghost).name()} at x={left - 1}"
    )
    edge = image.pixel(left, row)
    assert qRed(edge) > qBlue(edge), (
        f"duplicated column at the west seam: {QColor(edge).name()} at x={left}"
    )


def test_the_pixel_grid_and_extent_outline_stay_on_the_centre_copy(canvas, qapp):
    """Every overlay marks the one editable copy. Comparing two renders rather
    than hunting for the grid's colour: the difference between grid off and
    grid on *is* the grid's ink, wherever it landed."""
    canvas.set_document(make_doc(w=16, h=16))
    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(4.0))
    plain = render_to_image(canvas)

    canvas.set_grid_enabled(True)
    qapp.processEvents()
    ruled = render_to_image(canvas)

    centre = _centre_device_rect(canvas)
    strays = [
        (x, y)
        for y in range(plain.height())
        for x in range(plain.width())
        if plain.pixel(x, y) != ruled.pixel(x, y)
        and not centre.adjusted(-1.0, -1.0, 1.0, 1.0).contains(x, y)
    ]
    assert strays == []


@pytest.mark.parametrize("overlay", ["ants", "move-frame", "offset-crosshair"])
def test_the_ants_move_frame_and_offset_crosshair_stay_off_the_ghosts(
    canvas, qapp, overlay
):
    """The same two-render comparison as the grid's, for the other overlays
    that mark the one editable copy: every ghost's interior is unchanged."""
    canvas.set_document(make_doc(w=16, h=16))
    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(4.0))
    plain = render_to_image(canvas)

    if overlay == "ants":
        canvas.set_selection(Selection.from_rect(Rect(4, 4, 8, 8)))
    elif overlay == "move-frame":
        canvas.set_transform_frame(bounds_frame(4, 4, 8, 8))
    else:
        canvas.set_offset_marker(Point(8, 8))
    qapp.processEvents()
    marked = render_to_image(canvas)

    centre = _centre_device_rect(canvas)
    changed_in_centre = False
    strays = []
    for row in (-1, 0, 1):
        for column in (-1, 0, 1):
            cell = centre.translated(column * centre.width(), row * centre.height())
            inner = cell.adjusted(4.0, 4.0, -4.0, -4.0).toRect()
            differs = [
                (x, y)
                for y in range(max(inner.top(), 0), min(inner.bottom(), plain.height() - 1) + 1)
                for x in range(max(inner.left(), 0), min(inner.right(), plain.width() - 1) + 1)
                if plain.pixel(x, y) != marked.pixel(x, y)
            ]
            if (row, column) == (0, 0):
                changed_in_centre = bool(differs)
            else:
                strays += differs
    assert changed_in_centre, "the overlay must show on the centre copy"
    assert strays == []


def _without_and_with_the_extent_outline(canvas, monkeypatch, dpr=1.0):
    """Two renders as `(h, w)` ARGB arrays: the outline suppressed, then drawn.
    Their difference *is* the outline's ink, wherever it landed."""
    drawn = _argb(render_to_image(canvas, dpr))
    with monkeypatch.context() as patch:
        patch.setattr(
            canvas_widget_module.CanvasItem,
            "_paint_extent_outline",
            lambda *args: None,
        )
        bare = _argb(render_to_image(canvas, dpr))
    return bare, drawn


def _ring_around(shape, top, left, bottom, right):
    """A mask of the one-pixel frame just outside the inclusive box given."""
    ring = np.zeros(shape, dtype=bool)
    ring[top - 1 : bottom + 2, left - 1 : right + 2] = True
    ring[top : bottom + 1, left : right + 1] = False
    return ring


#: What the always-on scroll bars take out of `VIEWPORT`, generously: their
#: extent is the style's (14 px under Fusion) and is not known at collection.
SCROLL_BAR_ALLOWANCE = 32


def _extent_outline_cases():
    """Every document, dpr and ladder step whose image fits the viewport with
    a pixel of backdrop to spare all round. Filtered here rather than skipped,
    so a step that cannot be measured leaves no skip behind."""
    cases = []
    for w, h in ((16, 16), (25, 20)):
        for index, scale in enumerate(ZOOM_STEPS):
            if (
                math.ceil(w * scale) + 2 <= VIEWPORT[0] - SCROLL_BAR_ALLOWANCE
                and math.ceil(h * scale) + 2 <= VIEWPORT[1] - SCROLL_BAR_ALLOWANCE
            ):
                for dpr in (1.0, 1.25, 1.5, 2.0):
                    cases.append(
                        pytest.param(
                            w, h, dpr, index, id=f"{w}x{h}-dpr{dpr:g}-at{scale:.4g}"
                        )
                    )
    return cases


@pytest.mark.parametrize(("w", "h", "dpr", "index"), _extent_outline_cases())
def test_the_extent_outline_never_lands_on_an_image_pixel(
    canvas, qapp, monkeypatch, w, h, dpr, index
):
    """The outline is a one-device-pixel frame just outside what the paint
    filled: no image pixel is tinted by it, and it hugs that fill's box.

    A pixel editor that darkens the image's own first row and column at 1:1 is
    hiding real pixels. Measured before the frame moved out: the left and top
    lines sat on the image's column 0 and row 0 at every step and both dprs,
    and the right and bottom ones on its last column and row wherever the
    scaled size is fractional (25 px wide at 150% covers 38 device columns and
    the line was on the 38th).

    Two renders compared rather than a colour hunted for, and the filled area
    read from the render too: below 1:1 the image is a rounded proxy that can
    be a device pixel wider or narrower than the checkerboard under it, so
    neither rect is derivable here without repeating the arithmetic under
    test. Tiling stays off, or the filled area would be all nine copies.

    **The fill is a solid rectangle but for one far-corner pixel at three of
    these steps**, where one of the proxy and the checkerboard is the wider
    and the other the taller. Measured on 25x20 at dpr 2: a 34x26 proxy over
    a 33x27 checkerboard at 2/3, and a corner short likewise at 1/3 and 1/16.
    The frame goes round the box of the two, so that one pixel inside its
    corner stays backdrop.
    """
    canvas.set_document(make_doc(w=w, h=h))
    canvas.set_grid_enabled(False)
    _park_at(canvas, qapp, index)
    bare, drawn = _without_and_with_the_extent_outline(canvas, monkeypatch, dpr)

    # The backdrop is read from the render, so a leaked theme cannot bias it.
    content = bare != bare[0, 0]
    rows = np.flatnonzero(content.any(axis=1))
    columns = np.flatnonzero(content.any(axis=0))
    top, bottom, left, right = rows[0], rows[-1], columns[0], columns[-1]
    # Solid, or below 1:1 short of it by the far-corner pixel alone (see the
    # docstring): at or above 1:1 there is no proxy to disagree.
    unfilled = np.argwhere(~content[top : bottom + 1, left : right + 1]).tolist()
    notched = [[bottom - top, right - left]] if ZOOM_STEPS[index] < 1.0 else []
    assert unfilled in ([], notched), (
        f"what the paint filled is not a rectangle: bare at {unfilled[:4]}"
    )
    assert top >= 1 and left >= 1, "no room for the frame: the case list is wrong"
    assert bottom + 2 <= content.shape[0] and right + 2 <= content.shape[1], (
        "no room for the frame: the case list is wrong"
    )

    inked = bare != drawn
    on_image = np.argwhere(inked & content) - (top, left)
    assert on_image.size == 0, (
        f"the outline tints {len(on_image)} image pixels, first at (row, column) "
        f"{on_image[:4].tolist()} of a fill {bottom - top + 1} rows by "
        f"{right - left + 1} columns"
    )
    ring = _ring_around(content.shape, top, left, bottom, right)
    assert np.array_equal(inked, ring), (
        f"{int((ring & ~inked).sum())} frame pixels are bare and "
        f"{int((inked & ~ring).sum())} are inked away from the frame"
    )


@pytest.mark.parametrize("dpr", [1.0, 2.0])
@pytest.mark.parametrize(
    "corner", [(0, 0), (1, 0), (0, 1), (1, 1)], ids=["nw", "ne", "sw", "se"]
)
def test_the_extent_outline_turns_each_corner_once_when_the_image_overflows_the_view(
    canvas, qapp, monkeypatch, corner, dpr
):
    """An image larger than the viewport gets the same frame as one that fits:
    one pixel wide, each corner inked exactly once.

    The cases above all fit the viewport, where a stroked rect happened to
    come out right. Measured on a 360x480 image at 800%, stroked: the top-left
    corner pixel was blended twice (37 where the frame is 60 over a backdrop
    of 96) and the bottom-right one was not drawn at all."""
    side = 100
    canvas.set_document(make_doc(w=side, h=side))
    canvas.set_grid_enabled(False)
    _park_at(canvas, qapp, ZOOM_STEPS.index(8.0))
    canvas.centerOn(QPointF(corner[0] * side, corner[1] * side))
    qapp.processEvents()
    bare, drawn = _without_and_with_the_extent_outline(canvas, monkeypatch, dpr)

    image = _centre_device_rect(canvas)
    left, top = round(image.left() * dpr), round(image.top() * dpr)
    right, bottom = round(image.right() * dpr), round(image.bottom() * dpr)
    rows, columns = np.indices(bare.shape)
    inside = (rows >= top) & (rows < bottom) & (columns >= left) & (columns < right)
    reach = (
        (rows >= top - 1) & (rows <= bottom) & (columns >= left - 1) & (columns <= right)
    )
    ring = reach & ~inside
    corner_row = bottom if corner[1] else top - 1
    corner_column = right if corner[0] else left - 1
    assert 0 < corner_row < bare.shape[0] - 1, "the corner is not in view"
    assert 0 < corner_column < bare.shape[1] - 1, "the corner is not in view"

    inked = bare != drawn
    assert np.array_equal(inked, ring), (
        f"{int((ring & ~inked).sum())} frame pixels are bare and "
        f"{int((inked & ~ring).sum())} are inked away from the frame"
    )
    assert len(np.unique(drawn[ring])) == 1, "the frame is not one even tone"


@pytest.mark.parametrize("dpr", [1.0, 2.0])
@pytest.mark.parametrize("side", [1, 16])
def test_the_extent_outline_stays_inside_the_bounding_rect_at_the_smallest_zoom(
    canvas, qapp, monkeypatch, side, dpr
):
    """The frame's ink, mapped back to the scene, is inside `boundingRect`.

    The smallest step is the worst case twice over. A device pixel is 32
    scene units there, and the proxy is never narrower than one logical
    pixel, so a 1 px image is drawn 32 units wide and the frame sits one
    pixel further still: 63 units past the image's own edge at dpr 1."""
    canvas.set_document(make_doc(w=side, h=side))
    canvas.set_grid_enabled(False)
    _park_at(canvas, qapp, 0)
    bare, drawn = _without_and_with_the_extent_outline(canvas, monkeypatch, dpr)

    rows, columns = np.nonzero(bare != drawn)
    assert rows.size, "the frame was not drawn at all"
    to_scene = canvas.viewportTransform().inverted()[0]
    inked = QRectF(
        to_scene.map(QPointF(columns.min() / dpr, rows.min() / dpr)),
        to_scene.map(QPointF((columns.max() + 1) / dpr, (rows.max() + 1) / dpr)),
    )
    assert canvas._item.boundingRect().contains(inked), (
        f"the frame reaches {inked.right() - side:g} scene units past the image"
    )


def test_the_extent_outline_is_not_drawn_around_a_ghost(canvas, qapp, monkeypatch):
    """The outline marks the true image extent, so it frames the centre copy
    alone, from just outside, and no ghost has a frame of its own.

    The untiled pin's two-render comparison rather than a match against the
    outline's colour: the frame lands on the ghosts' edge pixels here, so
    what shows is a blend and no literal value to test for exists. The whole
    difference has to be the one ring around the centre copy, which is bare
    of it inside and has nothing around any other copy.
    """
    canvas.set_document(make_doc(w=16, h=16))
    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(8.0))
    bare, drawn = _without_and_with_the_extent_outline(canvas, monkeypatch)

    centre = _centre_device_rect(canvas).toRect()
    ring = _ring_around(
        bare.shape, centre.top(), centre.left(), centre.bottom(), centre.right()
    )
    inked = bare != drawn
    assert np.array_equal(inked, ring), (
        f"{int((ring & ~inked).sum())} frame pixels are bare and "
        f"{int((inked & ~ring).sum())} are inked away from the frame"
    )


def test_the_extent_outline_frames_the_centre_copy_alone_when_tiled_below_one_to_one(
    canvas, qapp, monkeypatch
):
    """Below 1:1 the copies step by the reduced image, so that is the centre
    copy's whole extent and the frame goes round it and nothing more.

    A 25x20 image at 50% is reduced to 12x10 and the ghosts sit 12 apart,
    while the rect the checkerboard would fill untiled is 13 wide. Framing
    the two together put the right-hand line a column into the east ghost."""
    canvas.set_document(make_doc(w=25, h=20))
    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(0.5))
    bare, drawn = _without_and_with_the_extent_outline(canvas, monkeypatch)

    origin = canvas.mapFromScene(QPointF(0.0, 0.0))
    left, top = origin.x(), origin.y()
    ring = _ring_around(bare.shape, top, left, top + 10 - 1, left + 12 - 1)
    inked = bare != drawn
    assert np.array_equal(inked, ring), (
        f"{int((ring & ~inked).sum())} frame pixels are bare and "
        f"{int((inked & ~ring).sum())} are inked away from the frame"
    )


def test_the_reduction_runs_once_per_paint_however_many_ghosts_show(
    canvas, qapp, monkeypatch
):
    """The reduction is the expensive step (2.5 ms on a 5000x5000 image), so
    nine of them per paint would be a 22 ms frame on a large document. Counted
    rather than timed: a timing assertion here would be flaky and would not
    name the defect."""
    calls = []
    original = QImage.scaled

    def counting(self, *args, **kwargs):
        calls.append(args)
        return original(self, *args, **kwargs)

    canvas.set_document(make_doc(w=128, h=128))
    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(1 / 2))
    whole_ring = QRectF(-128.0, -128.0, 384.0, 384.0)
    assert len(canvas._item._visible_origins(canvas.image_size, whole_ring)) == 9

    monkeypatch.setattr(QImage, "scaled", counting)
    render_to_image(canvas)
    assert len(calls) == 1


def test_an_off_screen_ghost_is_never_blitted(canvas, qapp):
    """What keeps the cost proportional to visible area rather than fixed at
    nine copies: at 400-800% a single copy fills the viewport."""
    canvas.set_document(make_doc(w=128, h=128))
    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(8.0))
    exposed = canvas.mapToScene(canvas.viewport().rect()).boundingRect()
    visible = canvas._item._visible_origins(canvas.image_size, exposed)
    assert (0, 0) in visible
    assert len(visible) < 9


def test_tiling_off_leaves_a_single_copy(canvas, qapp):
    canvas.set_document(make_doc(w=32, h=32))
    _park_at(canvas, qapp, ZOOM_STEPS.index(2.0))
    exposed = canvas.mapToScene(canvas.viewport().rect()).boundingRect()
    assert canvas._item._visible_origins(canvas.image_size, exposed) == [(0, 0)]


# ----------------------------------------------------------------------
# Ring of tile copies: scroll range and fit
# ----------------------------------------------------------------------


def test_the_scene_rect_is_integer_with_the_ring_on(canvas):
    """The ring is a whole number of documents, so every term stays integer:
    a fractional scene rect puts a fractional translation into the view
    transform and rules the pixel cells unevenly."""
    canvas.set_document(make_doc())
    tile_both(canvas)
    for index in range(len(ZOOM_STEPS)):
        canvas._ladder.set_index(index)
        canvas._apply_scale()
        rect = canvas.scene().sceneRect()
        for value in (rect.x(), rect.y(), rect.width(), rect.height()):
            assert value == int(value), f"{rect} is not integer at {ZOOM_STEPS[index]}"


def test_the_ring_is_reachable_by_scrolling(canvas, qapp):
    """A scene rect left at the plain image size would paint the ghosts and
    then refuse to scroll to them."""
    doc = make_doc(w=128, h=128)
    canvas.set_document(doc)
    _park_at(canvas, qapp, ZOOM_STEPS.index(1.0))
    hbar = canvas.horizontalScrollBar()
    plain = hbar.maximum() - hbar.minimum()

    tile_both(canvas)
    _park_at(canvas, qapp, ZOOM_STEPS.index(1.0))
    tiled = hbar.maximum() - hbar.minimum()

    assert tiled - plain == pytest.approx(2 * 128, abs=2)


def test_fitting_with_the_ring_on_lands_below_the_untiled_fit(canvas, qapp):
    """Fit frames what is displayed, and what is displayed is three documents
    across. Keeping the untiled zoom would leave the whole ring off screen,
    which reads as the ring being clipped rather than as a missing call."""
    canvas.set_document(make_doc(w=64, h=64))
    canvas.zoom_fit()
    plain_index = canvas.zoom_index

    tile_both(canvas)
    qapp.processEvents()
    assert canvas.zoom_index < plain_index
    assert canvas.image_size.w * 3 * canvas.scale <= canvas.viewport().width()


def test_fitting_a_tall_image_with_the_ring_on_fits_the_ring_s_height_too(canvas, qapp):
    """A tall document makes height the side that binds, which the square
    fixture above cannot tell apart from width."""
    canvas.set_document(make_doc(w=8, h=64))
    tile_both(canvas)
    qapp.processEvents()

    viewport = canvas.viewport()
    assert canvas.image_size.h * 3 * canvas.scale <= viewport.height()
    assert canvas.image_size.w * 3 * canvas.scale <= viewport.width()


def test_the_toggle_reaches_the_scene_rect_and_the_zoom(canvas, qapp):
    """The item's own repaint would leave both stale and the ghosts would
    still paint, so every other tiling test can pass with this wiring missing.

    The asymmetry is deliberate: enabling re-fits, disabling only recomputes
    the scene rect, so turning the mode off does not throw away the zoom you
    were working at. Driven by the show switch under mode Both; the tests
    above reach the same wiring through the mode."""
    canvas.set_document(make_doc(w=64, h=64))
    canvas.set_tiling_enabled(False)
    tile_both(canvas)
    canvas.zoom_fit()
    before_rect = canvas.scene().sceneRect()
    before_index = canvas.zoom_index

    canvas.set_tiling_enabled(True)
    qapp.processEvents()
    assert canvas.scene().sceneRect().width() > before_rect.width()
    assert canvas.zoom_index < before_index
    enabled_index = canvas.zoom_index

    canvas.set_tiling_enabled(False)
    qapp.processEvents()
    assert canvas.zoom_index == enabled_index
    assert canvas.scene().sceneRect().width() == pytest.approx(
        64 + 2 * math.ceil(canvas.viewport().width() / canvas.scale)
    )


def test_enabling_tiling_without_a_document_is_harmless(canvas, qapp):
    """The toggle is not in `_update_document_actions`, so it stays live with
    nothing open."""
    tile_both(canvas)
    assert canvas.ring_axes == (True, True)
    canvas.viewport().repaint()
    qapp.processEvents()


# ----------------------------------------------------------------------
# Operation preview overlay
# ----------------------------------------------------------------------


def _invert_transform():
    from daubed.ops.palette_space import lut_transform

    return lut_transform(np.tile(np.arange(255, -1, -1, dtype=np.uint8), (3, 1)))


def _preview_spec(doc, *, selection=None):
    from daubed.core.preview import TransformPreview

    return TransformPreview(
        layer_uid=doc.layers[doc.active_index].uid,
        transform=_invert_transform(),
        selection=selection,
    )


def test_a_canvas_starts_with_no_preview(canvas):
    canvas.set_document(make_doc())
    assert canvas.preview is None


def test_setting_and_clearing_a_preview_round_trips(canvas):
    canvas.set_document(make_doc())
    spec = _preview_spec(canvas._item._compositor.document)
    canvas.set_preview(spec)
    assert canvas.preview is spec
    canvas.set_preview(None)
    assert canvas.preview is None


def test_a_preview_round_trip_does_not_move_the_fingerprint(canvas, qapp):
    """The whole seam's control. A preview that moved the fingerprint would
    leave `document_strip`'s thumbnail cache showing a document that was
    never edited, and would mean the compositor's buffer had stopped being a
    truthful picture of what is in the model."""
    from daubed.render.compositor import document_fingerprint

    doc = make_doc(stripe=True)
    canvas.set_document(doc)
    render_to_image(canvas)

    before = document_fingerprint(doc)
    before_undo = len(doc.history.undo_items())
    before_palette = np.array(doc.palette.entries, copy=True)
    before_pixels = np.array(doc.layers[0].pixels, copy=True)

    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    render_to_image(canvas)

    assert document_fingerprint(doc) == before
    assert len(doc.history.undo_items()) == before_undo
    assert np.array_equal(doc.palette.entries, before_palette)
    assert np.array_equal(doc.layers[0].pixels, before_pixels)

    canvas.set_preview(None)
    qapp.processEvents()
    assert document_fingerprint(doc) == before


def test_a_rendered_preview_matches_the_render_after_applying_for_real(canvas, qapp):
    """Preview equals apply, proved on the pixels the canvas actually paints
    rather than on the arrays behind them."""
    from daubed.ops.palette_space import apply_rgb_transform

    doc = make_doc(stripe=True)
    canvas.set_document(doc)
    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    previewed = render_to_image(canvas)

    applied = make_doc(stripe=True)
    apply_rgb_transform(applied, _invert_transform(), description="Invert")
    canvas.set_preview(None)
    canvas.set_document(applied)
    qapp.processEvents()
    committed = render_to_image(canvas)

    assert previewed == committed


def test_clearing_a_preview_returns_the_canvas_to_the_unedited_image(canvas, qapp):
    doc = make_doc(stripe=True)
    canvas.set_document(doc)
    qapp.processEvents()
    before = render_to_image(canvas)

    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    during = render_to_image(canvas)
    assert during != before

    canvas.set_preview(None)
    qapp.processEvents()
    assert render_to_image(canvas) == before


def test_switching_documents_drops_the_preview(canvas):
    """The overlay belongs to the document that was open, the same reasoning
    the three clears beside it already carry."""
    doc = make_doc()
    canvas.set_document(doc)
    canvas.set_preview(_preview_spec(doc))
    canvas.set_document(make_doc())
    assert canvas.preview is None


def test_a_repeat_paint_with_nothing_changed_reuses_the_built_preview(canvas, qapp):
    """The ants timer repaints the whole viewport eight times a second and
    keeps firing inside a modal `exec_()`, so a rebuild per paint would be a
    rebuild per tick with nothing moved."""
    doc = make_doc(stripe=True)
    canvas.set_document(doc)
    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    render_to_image(canvas)
    first = canvas._item._preview_buffer
    render_to_image(canvas)
    assert canvas._item._preview_buffer is first


def test_a_new_spec_rebuilds_the_preview(canvas, qapp):
    """Through `set_preview`'s own invalidation rather than through the cache
    key: the two are separate mechanisms and the key alone is tested below."""
    doc = make_doc(stripe=True)
    canvas.set_document(doc)
    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    render_to_image(canvas)
    first = canvas._item._preview_buffer

    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    render_to_image(canvas)
    assert canvas._item._preview_buffer is not first


def test_a_moved_exposed_rect_rebuilds_the_preview(canvas, qapp):
    """The part of the cache key `set_preview` cannot cover. Scrolling changes
    which window is on screen without touching the spec, so a key that named
    only the spec would keep blitting the window the view has left behind."""
    doc = make_doc(w=2000, h=2000, stripe=True)
    canvas.set_document(doc)
    canvas.set_zoom_index(ACTUAL_SIZE_INDEX)
    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    render_to_image(canvas)
    first_key = canvas._item._preview_key
    assert first_key is not None

    bar = canvas.horizontalScrollBar()
    bar.setValue(bar.value() + 200)
    qapp.processEvents()
    render_to_image(canvas)

    assert canvas._item._preview_key != first_key


def test_the_exposed_rect_snaps_outwards_to_whole_pixels(canvas):
    from PyQt5.QtCore import QRectF

    item = canvas._item
    rect = item._exposed_document_rect(QRectF(1.4, 2.6, 3.2, 1.1), Size(64, 48))
    assert (rect.x, rect.y) == (1, 2)
    # Right edge 4.6 -> 5, bottom edge 3.7 -> 4.
    assert (rect.x + rect.w, rect.y + rect.h) == (5, 4)


def test_an_exposed_rect_off_the_image_previews_nothing(canvas):
    from PyQt5.QtCore import QRectF

    item = canvas._item
    assert item._exposed_document_rect(QRectF(-20.0, -20.0, 5.0, 5.0), Size(64, 48)) is None


def test_a_preview_below_one_to_one_still_changes_the_render(canvas, qapp):
    """The minified path is a separate branch: below 1:1 the exposed rect is
    the whole document, so the preview hangs off `_paint_minified`'s
    reduction instead of the exposed-rect blit."""
    doc = make_doc(w=2000, h=2000, stripe=True)
    canvas.set_document(doc)
    canvas.zoom_fit()
    qapp.processEvents()
    assert ZOOM_STEPS[canvas.zoom_index] < 1.0, "the test needs a minifying zoom"

    before = render_to_image(canvas)
    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    during = render_to_image(canvas)
    assert during != before

    canvas.set_preview(None)
    qapp.processEvents()
    assert render_to_image(canvas) == before


def test_a_minified_preview_is_built_at_proxy_size_not_document_size(canvas, qapp):
    """Bounded by displayed pixels, never by document pixels: the whole point
    of subsampling the layers before flattening."""
    doc = make_doc(w=2000, h=2000, stripe=True)
    canvas.set_document(doc)
    canvas.zoom_fit()
    qapp.processEvents()
    canvas.set_preview(_preview_spec(doc))
    render_to_image(canvas)

    built = canvas._item._preview_buffer
    assert built is not None
    assert built.size.w < doc.size.w
    assert built.size.h < doc.size.h


def test_clearing_a_preview_drops_its_buffer(canvas, qapp):
    """Otherwise the stale buffer is what a later slow rebuild would blit,
    showing the previous document's preview over the current one."""
    doc = make_doc(stripe=True)
    canvas.set_document(doc)
    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    render_to_image(canvas)
    assert canvas._item._preview_buffer is not None

    canvas.set_preview(None)
    assert canvas._item._preview_buffer is None


def _rgba_stripe_doc(w=64, h=48):
    """Two visible RGBA layers, so the canvas preview goes through
    `previewed_window` and the real blend rather than the indexed palette
    path `make_doc` exercises."""
    from daubed.core.layer import BlendMode

    top = np.zeros((h, w, 4), dtype=np.uint8)
    top[:, :, 0] = np.tile((np.arange(w, dtype=np.uint8) % 2) * 200, (h, 1))
    top[:, :, 2] = 80
    top[:, :, 3] = 160
    bottom = np.zeros((h, w, 4), dtype=np.uint8)
    bottom[:, :, 1] = 200
    bottom[:, :, 3] = 255
    return Document(
        size=Size(w, h),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=bottom, name="L0", blend_mode=BlendMode.NORMAL),
            Layer(pixels=top, name="L1", blend_mode=BlendMode.NORMAL),
        ],
        active_index=1,
    )


def test_a_truecolour_preview_render_matches_the_render_after_applying(canvas, qapp):
    """The truecolour canvas path end to end: `previewed_window` packed here
    against `composite()` packed by the compositor. `test_preview.py` proves
    the composite halves agree; this is what proves the two premultiply
    routes agree too."""
    from daubed.ops.palette_space import apply_rgb_transform

    doc = _rgba_stripe_doc()
    canvas.set_document(doc)
    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    previewed = render_to_image(canvas)

    applied = _rgba_stripe_doc()
    apply_rgb_transform(applied, _invert_transform(), description="Invert")
    canvas.set_preview(None)
    canvas.set_document(applied)
    qapp.processEvents()
    committed = render_to_image(canvas)

    assert previewed == committed


def test_a_curves_alpha_mode_preview_renders_what_applying_produces(canvas, qapp):
    """Alpha mode previews through the alpha hook, not the colour one, so it
    needs its own proof that the canvas shows the committed transparency."""
    from daubed.core.preview import preview_for
    from daubed.core.tone_curve import ALPHA_MODE, default_curves
    from daubed.ops.curves import CurvesOperation
    from tests.display_oracle import assert_display_close

    def argb(image):
        bits = image.constBits()
        bits.setsize(image.sizeInBytes())
        return np.frombuffer(bits, np.uint32).reshape(image.height(), -1).copy()

    channels = default_curves()
    channels["alpha"] = ((0, 0), (128, 32), (255, 255))
    values = {"curve": {"mode": ALPHA_MODE, "style": "line", "channels": channels}}
    doc = _rgba_stripe_doc()
    canvas.set_document(doc)
    qapp.processEvents()
    before = render_to_image(canvas)
    canvas.set_preview(preview_for(CurvesOperation(), values, doc))
    qapp.processEvents()
    previewed = render_to_image(canvas)
    assert previewed != before

    applied = _rgba_stripe_doc()
    assert CurvesOperation().apply(applied, values)
    canvas.set_preview(None)
    canvas.set_document(applied)
    qapp.processEvents()
    assert_display_close(argb(previewed), argb(render_to_image(canvas)))


def _two_layer_indexed_doc(*, active_index: int, w=64, h=48):
    """Blue underneath, a top layer red on its left half and transparent on
    its right, so the composite needs both layers wherever it is read."""
    doc = make_doc(w=w, h=h)
    bottom = np.full((h, w), 2, dtype=np.uint8)
    top = np.zeros((h, w), dtype=np.uint8)
    top[:, : w // 2] = 1
    doc.layers = [Layer(pixels=bottom, name="L0"), Layer(pixels=top, name="L1")]
    doc.active_index = active_index
    return doc


@pytest.mark.parametrize("active_index", [0, 1])
def test_an_indexed_preview_composites_every_layer(canvas, qapp, active_index):
    """A palette edit reaches every layer, so the preview has to flatten the
    whole stack through the previewed palette, not gather the active layer's
    indices alone. Checked through Levels, the path the canvas really serves."""
    from daubed.core.preview import preview_for
    from daubed.ops.levels import LevelsOperation

    values = {"rgb_out_black": 255, "rgb_out_white": 0}
    doc = _two_layer_indexed_doc(active_index=active_index)
    canvas.set_document(doc)
    canvas.set_preview(preview_for(LevelsOperation(), values, doc))
    qapp.processEvents()
    previewed = render_to_image(canvas)

    applied = _two_layer_indexed_doc(active_index=active_index)
    assert LevelsOperation().apply(applied, values)
    canvas.set_preview(None)
    canvas.set_document(applied)
    qapp.processEvents()
    assert previewed == render_to_image(canvas)


@pytest.mark.parametrize("kind", ["truecolour", "indexed"])
def test_a_window_preview_render_matches_the_render_after_applying(canvas, qapp, kind):
    from ops_fixtures import FakeShiftOperation

    from daubed.core.preview import WindowPreview, preview_for

    def make():
        if kind == "truecolour":
            doc = _rgba_stripe_doc()
        else:
            doc = _two_layer_indexed_doc(active_index=1)
        doc.selection = Selection.from_rect(Rect(10, 5, 30, 20))
        return doc

    values = {"dx": 3}
    doc = make()
    canvas.set_document(doc)
    qapp.processEvents()
    before = render_to_image(canvas)
    spec = preview_for(FakeShiftOperation(), values, doc)
    assert isinstance(spec, WindowPreview)
    canvas.set_preview(spec)
    qapp.processEvents()
    previewed = render_to_image(canvas)
    assert previewed != before

    applied = make()
    assert FakeShiftOperation().apply(applied, values)
    canvas.set_preview(None)
    canvas.set_document(applied)
    qapp.processEvents()
    assert previewed == render_to_image(canvas)


def test_a_minified_window_preview_renders_the_full_document_once(canvas, qapp):
    """Below 1:1 a spatial render must not be fed stepped input, so the
    whole document is rendered at full resolution and then sampled. Cached on
    the spec alone, so a zoom change within the minified range reuses it."""
    from daubed.core.preview import WindowPreview

    doc = make_doc(w=2000, h=2000, stripe=True)
    canvas.set_document(doc)
    canvas.zoom_fit()
    qapp.processEvents()
    assert ZOOM_STEPS[canvas.zoom_index] < 1.0, "the test needs a minifying zoom"

    asked = []

    def render(rect):
        asked.append(rect)
        return 3 - doc.layers[0].pixels[rect.slices()]

    canvas.set_preview(WindowPreview(layer_uid=doc.layers[0].uid, render=render))
    render_to_image(canvas)
    first_step_key = canvas._item._preview_key
    assert asked == [Rect(0, 0, 2000, 2000)]

    canvas.set_zoom_index(canvas.zoom_index - 1)
    qapp.processEvents()
    render_to_image(canvas)
    assert canvas._item._preview_key != first_step_key
    assert asked == [Rect(0, 0, 2000, 2000)]

    built = canvas._item._preview_buffer
    assert built.size.w < doc.size.w


def test_minified_surface_blur_samples_the_full_resolution_edit(canvas, qapp):
    from daubed.core.preview import WindowPreview, preview_for
    from daubed.core.progress import NULL_PROGRESS
    from daubed.ops.surface_blur import SurfaceBlurOperation
    from daubed.render.buffers import pack_premultiplied

    w, h = 96, 80
    rng = np.random.default_rng(362)
    pixels = rng.integers(80, 97, (h, w, 4), dtype=np.uint8)
    pixels[:, w // 2:, :3] += 120
    pixels[..., 3] = 255
    doc = Document(Size(w, h), PixelKind.RGBA8, [Layer(pixels.copy(), "Grain")])
    operation = SurfaceBlurOperation()
    spec = preview_for(operation, {}, doc)
    assert isinstance(spec, WindowPreview) and not spec.pointwise

    canvas.set_document(doc)
    canvas.set_zoom_index(ZOOM_STEPS.index(0.5))
    canvas.set_preview(spec)
    qapp.processEvents()
    render_to_image(canvas)
    painted, (rect, step, frame) = _painted_preview(canvas)
    assert (rect, step, frame) == (doc.rect, 2, None)

    applied = Document(doc.size, doc.kind, [Layer(pixels.copy(), "Grain")])
    assert operation.apply(applied, {}, NULL_PROGRESS)
    expected = pack_premultiplied(applied.active_layer.pixels[::step, ::step])
    assert not np.array_equal(expected, pack_premultiplied(pixels[::step, ::step]))
    np.testing.assert_array_equal(painted, expected)


def _three_layer_blur_view(canvas, qapp, *, active_index):
    """A minified view of three differing truecolour layers, and a Blur
    previewed over the bottom and top ones whose parts log each render as
    `(uid, rect)`."""
    from daubed.core.preview import LayersPreview, preview_for
    from daubed.ops.blur import BlurOperation

    rng = np.random.default_rng(29)
    layers = []
    for index in range(3):
        pixels = rng.integers(0, 256, size=(1200, 1200, 4), dtype=np.uint8)
        pixels[:, :, 3] = 255 if index == 0 else 180
        layers.append(Layer(pixels=pixels, name=f"L{index}"))
    doc = Document(size=Size(1200, 1200), kind=PixelKind.RGBA8, layers=layers)
    doc.active_index = active_index
    canvas.set_document(doc)
    canvas.zoom_fit()
    qapp.processEvents()
    assert ZOOM_STEPS[canvas.zoom_index] < 1.0, "the test needs a minifying zoom"

    spec = preview_for(BlurOperation(), {"radius": 2}, doc, layers=[0, 2])
    assert isinstance(spec, LayersPreview) and not spec.pointwise
    asked = []

    def logged(part):
        def render(rect):
            asked.append((part.layer_uid, rect))
            return part.render(rect)

        return dataclasses.replace(part, render=render)

    logging = LayersPreview(tuple(logged(part) for part in spec.parts))
    return doc, spec, logging, asked


def _painted_preview(canvas):
    """The built preview buffer's pixels, and the `(rect, step, frame)` they
    were built over."""
    item = canvas._item
    return np.array(item._preview_buffer.array, copy=True), item._preview_buffer_window


def test_a_minified_layers_preview_renders_each_part_once_and_paints_the_composite(
    canvas, qapp
):
    """Below 1:1 every member's spatial render runs once at full size and is
    cropped from then on, and what is painted is `previewed_window` of the
    whole spec at that step: every member blurred, the layer between them not."""
    from daubed.core.preview import previewed_window
    from daubed.render.buffers import pack_premultiplied

    doc, spec, logging, asked = _three_layer_blur_view(canvas, qapp, active_index=1)
    whole = Rect(0, 0, 1200, 1200)
    bottom, top = doc.layers[0].uid, doc.layers[2].uid

    canvas.set_preview(logging)
    render_to_image(canvas)
    assert asked == [(bottom, whole), (top, whole)]
    painted, (rect, step, frame) = _painted_preview(canvas)
    assert step > 1 and frame is None
    expected = pack_premultiplied(previewed_window(doc, spec, rect, step=step))
    assert np.array_equal(painted, expected)

    first_key = canvas._item._preview_key
    canvas.set_zoom_index(canvas.zoom_index - 1)
    qapp.processEvents()
    render_to_image(canvas)
    assert canvas._item._preview_key != first_key
    assert asked == [(bottom, whole), (top, whole)]


@pytest.mark.parametrize("active_index", [2, 1], ids=["member", "non_member"])
def test_a_minified_layers_preview_under_frame_view_renders_only_the_frame(
    canvas, qapp, active_index
):
    """Frame View shows one layer, so only that member's part is rendered;
    a frame that is not a member renders nothing and shows the layer as is."""
    from daubed.core.preview import previewed_window
    from daubed.render.buffers import pack_premultiplied

    doc, spec, logging, asked = _three_layer_blur_view(canvas, qapp, active_index=active_index)
    shown = doc.layers[active_index].uid
    canvas.set_frame_view_enabled(True)
    qapp.processEvents()

    canvas.set_preview(logging)
    render_to_image(canvas)
    if active_index == 2:
        assert asked == [(shown, Rect(0, 0, 1200, 1200))]
    else:
        assert asked == []
    painted, (rect, step, frame) = _painted_preview(canvas)
    assert step > 1 and frame == shown
    expected = pack_premultiplied(previewed_window(doc, spec, rect, step=step, frame=shown))
    assert np.array_equal(painted, expected)


def _flipped(pixels):
    """The two stripe indices swapped, or truecolour inverted with its alpha
    kept: a picture that differs from the original either way."""
    if pixels.ndim == 2:
        return 3 - pixels
    out = 255 - pixels
    out[..., 3] = pixels[..., 3]
    return out


@pytest.mark.parametrize(
    "make",
    [lambda w, h: make_doc(w=w, h=h, stripe=True), _rgba_stripe_doc],
    ids=["indexed", "truecolour"],
)
def test_a_minified_pointwise_preview_samples_first_and_paints_the_same(canvas, qapp, make):
    """A pointwise render is asked for the step itself, so no full render
    happens and none is cached, and the picture is the one the full render
    gives, byte for byte. The same spec held through a zoom to 1:1 is asked
    for what is exposed, unstepped."""
    from daubed.core.preview import WindowPreview

    doc = make(2000, 2000)
    canvas.set_document(doc)
    canvas.zoom_fit()
    qapp.processEvents()
    assert ZOOM_STEPS[canvas.zoom_index] < 1.0, "the test needs a minifying zoom"
    unedited = render_to_image(canvas)

    whole = Rect(0, 0, 2000, 2000)
    asked = []

    def render(rect, step=None):
        asked.append((rect, step))
        return _flipped(doc.layers[doc.active_index].pixels[rect.slices()])[
            :: step or 1, :: step or 1
        ]

    uid = doc.layers[doc.active_index].uid
    canvas.set_preview(WindowPreview(layer_uid=uid, render=render))
    full = render_to_image(canvas)
    assert asked == [(whole, None)]

    del asked[:]
    canvas.set_preview(WindowPreview(layer_uid=uid, render=render, pointwise=True))
    stepped = render_to_image(canvas)
    assert len(asked) == 1 and asked[0][0] == whole and asked[0][1] > 1
    assert canvas._item._preview_full is None
    assert stepped == full and stepped != unedited

    del asked[:]
    canvas.set_zoom_index(ZOOM_STEPS.index(1.0))
    qapp.processEvents()
    render_to_image(canvas)
    assert asked and all(step is None and rect != whole for rect, step in asked)


def test_a_truecolour_preview_actually_changes_the_render(canvas, qapp):
    """So the comparison above cannot pass by both sides being unpreviewed."""
    doc = _rgba_stripe_doc()
    canvas.set_document(doc)
    qapp.processEvents()
    before = render_to_image(canvas)

    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    assert render_to_image(canvas) != before


def _straddle_a_tiling_seam(canvas, qapp, doc):
    """Scroll so the viewport shows part of the centre copy and part of a
    ghost, with neither one wholly on screen.

    That is the only arrangement the tiling defect shows up in, and it needs
    a document *larger* than the viewport: with a small one the whole ring
    fits, the centre is entirely exposed, and a window narrowed to its
    exposed area is the whole image anyway.
    """
    tile_both(canvas)
    canvas.set_zoom_index(ACTUAL_SIZE_INDEX)
    qapp.processEvents()
    bar = canvas.horizontalScrollBar()
    bar.setValue((bar.minimum() + bar.maximum()) // 2 + doc.size.w // 2)
    qapp.processEvents()


def test_a_tiled_preview_covers_the_ghosts_too(canvas, qapp):
    """Each copy is one translated blit, so a preview window narrowed to the
    centre's own exposed area leaves the part of a ghost that falls outside
    it with no blit at all, showing bare checkerboard.

    Asserted against the applied document rather than against "the render
    changed": blanking a ghost to checkerboard changes it too, so a
    difference test passes on exactly the defect it was written for.
    """
    from daubed.ops.palette_space import apply_rgb_transform

    doc = make_doc(w=360, h=340, stripe=True)
    canvas.set_document(doc)
    _straddle_a_tiling_seam(canvas, qapp, doc)
    scrolled_to = canvas.horizontalScrollBar().value()

    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    previewed = render_to_image(canvas)

    applied = make_doc(w=360, h=340, stripe=True)
    apply_rgb_transform(applied, _invert_transform(), description="Invert")
    canvas.set_preview(None)
    canvas.set_document(applied)
    _straddle_a_tiling_seam(canvas, qapp, applied)
    canvas.horizontalScrollBar().setValue(scrolled_to)
    qapp.processEvents()

    assert previewed == render_to_image(canvas)


def test_a_tiled_preview_is_built_over_the_whole_image(canvas, qapp):
    """The fix itself, asserted directly rather than inferred from pixels."""
    doc = make_doc(w=360, h=340, stripe=True)
    canvas.set_document(doc)
    _straddle_a_tiling_seam(canvas, qapp, doc)
    canvas.set_preview(_preview_spec(doc))
    qapp.processEvents()
    render_to_image(canvas)

    built = canvas._item._preview_buffer
    assert built is not None
    assert (built.size.w, built.size.h) == (doc.size.w, doc.size.h)


def test_a_deferred_repaint_after_teardown_does_not_raise(canvas, qapp):
    """A `QGraphicsItem` is not a `QObject`, so a timer holding its bound
    method outlives it. The item's own guard is what stops that firing into a
    deleted C++ object when a window closes inside the wait."""
    doc = make_doc()
    canvas.set_document(doc)
    item = canvas._item
    canvas.scene().removeItem(item)
    item._update_if_alive()  # must not raise


# ----------------------------------------------------------------------
# Brush footprint preview
# ----------------------------------------------------------------------


def _footprint_canvas(canvas, tool=None, size=7, symmetry=NO_SYMMETRY, document=None):
    """A canvas at 100% with a Brush (or `tool`) installed and a context factory,
    which a bare canvas lacks and without which no tool is ever asked anything.

    The canvas and the factory share one document, since the mirror twins are
    placed against the context's document size, and the factory reads the
    canvas's live symmetry the way the window's does.
    """
    from daubed.tools.base import ToolContext
    from daubed.tools.brush import BrushTool

    if document is None:
        document = make_doc()
    canvas.set_document(document)
    canvas.zoom_actual()
    canvas.set_context_factory(
        lambda: ToolContext(document=document, symmetry=canvas.symmetry)
    )
    canvas.set_symmetry(symmetry)
    if tool is None:
        tool = BrushTool()
        tool.set_option("size", size)
    canvas.set_tool(tool)
    return tool


# Shared with the mirror axes section below.
H_AXIS = Symmetry(horizontal=True)
V_AXIS = Symmetry(vertical=True)
BOTH_AXES = Symmetry(horizontal=True, vertical=True)


def _ghosts(canvas):
    """Scene positions of the visible mirror-twin outlines, sorted."""
    return sorted(
        (ghost.pos().x(), ghost.pos().y())
        for ghost in canvas._footprint_ghosts
        if ghost.isVisible()
    )


def _hover(canvas, x, y):
    """Move the pointer onto the centre of image pixel (x, y)."""
    pos = canvas.mapFromScene(QPointF(x + 0.5, y + 0.5))
    # mapFromScene rounds, so at 100% the centre can land a pixel over.
    got_x, got_y, _ = canvas.image_position(pos)
    pos -= QPoint(got_x - x, got_y - y)
    assert canvas.image_position(pos)[:2] == (x, y)
    send_mouse(canvas, QEvent.MouseMove, pos)
    return pos


def _uninstall(canvas):
    # Same habit as the cursor tests: never leave a test's tool for teardown.
    canvas._tool = None


def test_hovering_a_sized_tool_shows_its_footprint_centred_on_the_pointer(canvas):
    from daubed.tools.stroke import disc_mask

    _footprint_canvas(canvas, size=7)
    _hover(canvas, 20, 15)
    item = canvas._footprint_item
    assert item.isVisible()
    assert (item.pos().x(), item.pos().y()) == (17.0, 12.0)
    assert item.path.boundingRect() == QRectF(0, 0, 7, 7)
    assert item._key == (disc_mask(3).shape, disc_mask(3).tobytes())
    _uninstall(canvas)


@pytest.mark.parametrize("symmetry", [NO_SYMMETRY, H_AXIS])
def test_a_tool_without_a_footprint_shows_no_outline(canvas, symmetry):
    from daubed.tools.fill import FillTool

    _footprint_canvas(canvas, tool=FillTool(), symmetry=symmetry)
    _hover(canvas, 20, 15)
    assert not canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    _uninstall(canvas)


@pytest.mark.parametrize("symmetry", [NO_SYMMETRY, H_AXIS])
def test_leaving_the_view_hides_the_footprint(canvas, symmetry):
    _footprint_canvas(canvas, symmetry=symmetry)
    _hover(canvas, 20, 15)
    assert bool(_ghosts(canvas)) == symmetry.active
    canvas.leaveEvent(QEvent(QEvent.Leave))
    assert not canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    _uninstall(canvas)


@pytest.mark.parametrize("symmetry", [NO_SYMMETRY, H_AXIS])
def test_a_pan_hides_the_footprint(canvas, symmetry):
    _footprint_canvas(canvas, symmetry=symmetry)
    pos = _hover(canvas, 20, 15)
    assert bool(_ghosts(canvas)) == symmetry.active
    send_mouse(canvas, QEvent.MouseButtonPress, pos, Qt.MiddleButton)
    assert not canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    send_mouse(canvas, QEvent.MouseMove, pos + QPoint(5, 5), Qt.NoButton, Qt.MiddleButton)
    assert not canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    send_mouse(canvas, QEvent.MouseButtonRelease, pos + QPoint(5, 5), Qt.MiddleButton)
    _uninstall(canvas)


def test_a_refresh_after_a_pan_uses_the_pointer_where_the_pan_left_it(canvas):
    tool = _footprint_canvas(canvas, size=7)
    pos = _hover(canvas, 20, 15)
    send_mouse(canvas, QEvent.MouseButtonPress, pos, Qt.MiddleButton)
    moved = pos + QPoint(7, 4)
    send_mouse(canvas, QEvent.MouseMove, moved, Qt.NoButton, Qt.MiddleButton)
    send_mouse(canvas, QEvent.MouseButtonRelease, moved, Qt.MiddleButton)

    tool.set_option("size", 9)
    canvas.refresh_tool_footprint()
    x, y, _ = canvas.image_position(moved)
    item = canvas._footprint_item
    assert item.isVisible()
    assert (item.pos().x(), item.pos().y()) == (x - 4.0, y - 4.0)
    _uninstall(canvas)


def test_a_tool_switch_re_asks_the_incoming_tool_at_the_same_pointer(canvas):
    from daubed.tools.fill import FillTool
    from daubed.tools.pencil import PencilTool

    _footprint_canvas(canvas)
    canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
    _hover(canvas, 20, 15)
    canvas.set_tool(FillTool())
    assert not canvas._footprint_item.isVisible()

    pencil = PencilTool()
    pencil.set_option("size", 9)
    assert pencil.option("size") == 1
    canvas.set_tool(pencil)
    item = canvas._footprint_item
    assert item.isVisible()
    assert (item.pos().x(), item.pos().y()) == (20.0, 15.0)
    assert item.path.boundingRect() == QRectF(0, 0, 1, 1)
    _uninstall(canvas)


@pytest.mark.parametrize("symmetry", [NO_SYMMETRY, H_AXIS])
def test_turning_the_preview_off_hides_the_outline_and_the_crosshair(canvas, symmetry):
    _footprint_canvas(canvas, symmetry=symmetry)
    _hover(canvas, 20, 15)
    assert canvas._tool_cursor == Qt.CrossCursor
    assert bool(_ghosts(canvas)) == symmetry.active

    canvas.set_footprint_preview(False)
    assert not canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    assert canvas._tool_cursor is None
    _hover(canvas, 21, 15)
    assert not canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []

    canvas.set_footprint_preview(True)
    assert canvas._footprint_item.isVisible()
    assert bool(_ghosts(canvas)) == symmetry.active
    assert canvas._tool_cursor == Qt.CrossCursor
    _uninstall(canvas)


def test_an_option_change_resizes_the_outline_without_a_move(canvas):
    tool = _footprint_canvas(canvas, size=7)
    _hover(canvas, 20, 15)
    tool.set_option("size", 13)
    canvas.refresh_tool_footprint()
    item = canvas._footprint_item
    assert item.path.boundingRect() == QRectF(0, 0, 13, 13)
    assert (item.pos().x(), item.pos().y()) == (14.0, 9.0)
    _uninstall(canvas)


def test_the_outline_still_shows_over_the_backdrop_outside_the_image(canvas):
    """A dab near the edge paints partially, so its outline is still wanted."""
    _footprint_canvas(canvas)
    pos = _hover(canvas, -4, 10)
    assert canvas.image_position(pos)[2] is False
    assert canvas._footprint_item.isVisible()
    assert canvas._footprint_item.pos().x() == -7.0
    _uninstall(canvas)


@pytest.mark.parametrize("symmetry", [NO_SYMMETRY, H_AXIS])
def test_a_footprint_too_small_on_screen_is_suppressed(canvas, symmetry):
    """Under the threshold the crosshair already covers it, and the crosshair
    stays, since it is not tied to the outline's size."""
    from daubed.tools.pencil import PencilTool

    pencil = PencilTool()
    pencil.set_option("size", 1)
    _footprint_canvas(canvas, tool=pencil, symmetry=symmetry)
    _hover(canvas, 20, 15)
    assert canvas.scale == 1.0
    assert not canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    assert canvas._tool_cursor == Qt.CrossCursor

    # The threshold is 6 device px; zooming changes it without a mouse move.
    assert canvas_widget_module.FOOTPRINT_MIN_DEVICE_PX == 6
    canvas.set_zoom_index(ZOOM_STEPS.index(5.0))
    assert not canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    canvas.set_zoom_index(ZOOM_STEPS.index(6.0))
    assert canvas._footprint_item.isVisible()
    assert bool(_ghosts(canvas)) == symmetry.active
    _uninstall(canvas)


def test_the_footprint_threshold_counts_device_pixels_at_ratio_2(canvas, monkeypatch):
    """At devicePixelRatio 2 a one-pixel footprint reaches 6 device px at 3x,
    not 6x. A real HiDPI screen stays a human check; this pins the sum."""
    from daubed.tools.pencil import PencilTool

    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: 2.0)
    pencil = PencilTool()
    pencil.set_option("size", 1)
    _footprint_canvas(canvas, tool=pencil)
    canvas.set_zoom_index(ZOOM_STEPS.index(2.5))
    _hover(canvas, 20, 15)
    assert not canvas._footprint_item.isVisible()
    canvas.set_zoom_index(ZOOM_STEPS.index(3.0))
    assert canvas._footprint_item.isVisible()
    _uninstall(canvas)


def test_a_scroll_under_a_still_pointer_moves_the_outline_with_it(canvas):
    """A wheel scroll moves the image, not the pointer, so the outline has to
    follow the pixel now underneath rather than stay where it was drawn."""
    _footprint_canvas(canvas)
    # Big enough to scroll at 100%. The factory's small document is harmless:
    # with symmetry off, a footprint never reads the document.
    canvas.set_document(make_doc(w=512, h=512))
    canvas.zoom_actual()
    pos = _hover(canvas, 100, 100)
    before = canvas._footprint_item.pos()
    bar = canvas.horizontalScrollBar()
    bar.setValue(bar.value() + 10)
    x, _, _ = canvas.image_position(pos)
    assert x == 110
    assert canvas._footprint_item.pos().x() == before.x() + 10
    _uninstall(canvas)


def test_a_sized_tool_gets_the_crosshair_pointer(canvas):
    _footprint_canvas(canvas)
    _hover(canvas, 20, 15)
    assert canvas._tool_cursor == Qt.CrossCursor
    _uninstall(canvas)


def test_cursor_at_still_wins_over_the_crosshair(canvas):
    """The Clone Stamp with no source says so through its pointer, and a
    crosshair over that would hide the only sign of why nothing paints."""
    from daubed.tools.clone import CloneTool

    _footprint_canvas(canvas, tool=CloneTool())
    _hover(canvas, 20, 15)
    assert canvas._tool_cursor == Qt.ForbiddenCursor
    assert canvas._footprint_item.isVisible()
    _uninstall(canvas)


#: Lines moved to x = 25.5 and y = 18.5 on the 64x48 footprint document.
MOVED_FOOTPRINT_AXES = MirrorAxes(51, 37, Size(64, 48))


@pytest.mark.parametrize(
    "symmetry, expected",
    [
        (H_AXIS, [(40.0, 12.0)]),
        (V_AXIS, [(17.0, 29.0)]),
        (BOTH_AXES, [(17.0, 29.0), (40.0, 12.0), (40.0, 29.0)]),
        (dataclasses.replace(H_AXIS, axes=MOVED_FOOTPRINT_AXES), [(27.0, 12.0)]),
        (dataclasses.replace(V_AXIS, axes=MOVED_FOOTPRINT_AXES), [(17.0, 18.0)]),
        (
            dataclasses.replace(BOTH_AXES, axes=MOVED_FOOTPRINT_AXES),
            [(17.0, 18.0), (27.0, 12.0), (27.0, 18.0)],
        ),
    ],
    ids=["horizontal", "vertical", "both", "moved-h", "moved-v", "moved-both"],
)
def test_mirror_painting_shows_the_outline_at_every_twin(canvas, symmetry, expected):
    """On 64x48 the twin of x=20 is 43 and of y=15 is 32, and about lines
    moved to x = 25.5 and y = 18.5 they are 30 and 21; size 7 puts each
    outline's corner three pixels up and left of its centre."""
    _footprint_canvas(canvas, size=7, symmetry=symmetry)
    _hover(canvas, 20, 15)
    primary = canvas._footprint_item
    assert primary.isVisible()
    assert (primary.pos().x(), primary.pos().y()) == (17.0, 12.0)
    assert _ghosts(canvas) == expected
    for ghost in canvas._footprint_ghosts:
        if ghost.isVisible():
            assert ghost._key == primary._key
    _uninstall(canvas)


def _picker_canvas(canvas, document):
    """`_footprint_canvas` with the Picker, its factory also carrying the ring
    flag and recording picks the way the window's does. Returns the picks."""
    from daubed.tools.base import ToolContext
    from daubed.tools.eyedropper import EyedropperTool

    picks: list[object] = []
    _footprint_canvas(canvas, tool=EyedropperTool(), document=document)
    canvas.set_context_factory(
        lambda: ToolContext(
            document=document,
            symmetry=canvas.symmetry,
            ring_axes=canvas.ring_axes,
            pick_value=lambda value, secondary=False: picks.append(value),
        )
    )
    return picks


def test_the_picker_outlines_the_one_pixel_it_samples_when_zoomed_in(canvas):
    _picker_canvas(canvas, make_doc(w=16, h=12))
    canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
    _hover(canvas, 5, 4)
    item = canvas._footprint_item
    assert item.isVisible()
    assert (item.pos().x(), item.pos().y()) == (5.0, 4.0)
    assert item.path.boundingRect() == QRectF(0, 0, 1, 1)
    assert canvas._tool_cursor == Qt.CrossCursor
    _uninstall(canvas)


def test_the_picker_outline_hides_below_the_zoom_a_one_pixel_pencil_hides_at(canvas):
    """The Picker's mask is `disc_mask(0)`'s shape, so under the one minimum
    the two tools show and hide at the same zoom steps."""
    from daubed.tools.base import ToolContext
    from daubed.tools.eyedropper import EyedropperTool
    from daubed.tools.pencil import PencilTool
    from daubed.tools.stroke import disc_mask

    document = make_doc(w=16, h=12)
    picker_mask = EyedropperTool().footprint(ToolContext(document=document))
    assert np.array_equal(picker_mask, disc_mask(0))
    minimum = canvas_widget_module.FOOTPRINT_MIN_DEVICE_PX / canvas.devicePixelRatioF()
    below = max(step for step in ZOOM_STEPS if step < minimum)
    reached = min(step for step in ZOOM_STEPS if step >= minimum)

    pencil = PencilTool()
    pencil.set_option("size", 1)
    shown = {}
    for tool in (EyedropperTool(), pencil):
        _footprint_canvas(canvas, tool=tool, document=document)
        for step in (below, reached):
            canvas.set_zoom_index(ZOOM_STEPS.index(step))
            _hover(canvas, 5, 4)
            shown[tool.name, step] = canvas._footprint_item.isVisible()
    assert shown == {
        ("eyedropper", below): False,
        ("eyedropper", reached): True,
        ("pencil", below): False,
        ("pencil", reached): True,
    }
    _uninstall(canvas)


@pytest.mark.parametrize(
    "symmetry",
    [
        H_AXIS,
        BOTH_AXES,
        Symmetry(
            tile_horizontal=True,
            tile_vertical=True,
            interval_horizontal=8,
            interval_vertical=4,
        ),
    ],
    ids=["mirror-h", "mirror-both", "tiled-interval"],
)
def test_the_picker_outline_shows_no_mirror_or_tile_copies(canvas, symmetry):
    """A pick reads one pixel and never mirrors or tiles, so a copy outline
    would promise a second pick that never happens. A one-pixel Pencil under
    the same symmetry first, as the premise that this hover places copies."""
    from daubed.tools.eyedropper import EyedropperTool
    from daubed.tools.pencil import PencilTool

    pencil = PencilTool()
    pencil.set_option("size", 1)
    _footprint_canvas(canvas, tool=pencil, symmetry=symmetry, document=make_doc(w=16, h=12))
    canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
    _hover(canvas, 2, 3)
    assert _ghosts(canvas), "the premise: a tool that mirrors shows copies here"

    canvas.set_tool(EyedropperTool())
    assert canvas._footprint_item.isVisible()
    assert (canvas._footprint_item.pos().x(), canvas._footprint_item.pos().y()) == (2.0, 3.0)
    assert _ghosts(canvas) == []
    _uninstall(canvas)


def test_over_the_tile_copies_the_picker_outline_marks_the_pixel_it_picks(canvas):
    """The ring draws image pixel `(x mod w, y mod h)` at scene pixel `(x, y)`
    and a press there picks it, so the outline at the pointer sits on the
    very pixel the pick lands on. Index 2 there, 1 everywhere else."""
    document = make_doc(w=8, h=6)
    document.active_layer.pixels[2, 7] = 2
    picks = _picker_canvas(canvas, document)
    tile_both(canvas)
    canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
    canvas.center_on_image()

    pos = _hover(canvas, -1, 2)
    assert canvas.viewport().rect().contains(pos), "the premise: the ring is on screen"
    item = canvas._footprint_item
    assert item.isVisible()
    assert (item.pos().x(), item.pos().y()) == (-1.0, 2.0)
    send_mouse(canvas, QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseButtonRelease, pos, Qt.LeftButton)
    assert picks == [2]
    _uninstall(canvas)


def test_a_ctrl_click_on_a_tile_copy_sets_the_clone_source_on_the_image(canvas):
    """Scene pixel (-1, 2) on an 8x6 image shows image pixel (7, 2), so a real
    Ctrl+press there puts the source marker on (7, 2), not out on the ring."""
    from daubed.core.geometry import Point as GeomPoint
    from daubed.tools.base import ToolContext
    from daubed.tools.clone import CloneTool

    document = make_doc(w=8, h=6)
    _footprint_canvas(canvas, tool=CloneTool(), document=document)
    canvas.set_context_factory(
        lambda: ToolContext(
            document=document,
            symmetry=canvas.symmetry,
            ring_axes=canvas.ring_axes,
            show_clone_source=canvas.set_clone_source,
        )
    )
    tile_both(canvas)
    canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
    canvas.center_on_image()

    pos = _hover(canvas, -1, 2)
    assert canvas.viewport().rect().contains(pos), "the premise: the ring is on screen"
    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.MouseButtonPress, QPointF(pos), Qt.LeftButton, Qt.LeftButton,
            Qt.ControlModifier,
        )
    )
    canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.MouseButtonRelease, QPointF(pos), Qt.LeftButton, Qt.NoButton,
            Qt.ControlModifier,
        )
    )
    assert canvas.clone_source == GeomPoint(7, 2)
    _uninstall(canvas)


def test_a_plain_hover_reaches_the_tool_and_moves_the_clone_source(canvas):
    """A move with no button held is not a stroke, yet the Clone Stamp's
    marker has to follow it at the offset the last stroke fixed: (6, 2)."""
    from daubed.core.geometry import Point as GeomPoint
    from daubed.tools.base import MOD_CTRL, ToolContext
    from daubed.tools.clone import CloneTool

    document = make_doc()
    tool = _footprint_canvas(canvas, tool=CloneTool(), document=document)
    canvas.set_context_factory(
        lambda: ToolContext(document=document, show_clone_source=canvas.set_clone_source)
    )
    context = canvas.tool_context()
    tool.on_press(context, 4, 6, MOD_CTRL)
    tool.on_release(context, 4, 6, MOD_CTRL)
    tool.on_press(context, 10, 8)
    tool.on_release(context, 11, 9)
    assert canvas.clone_source == GeomPoint(5, 7), "the premise: a stroke ran"

    _hover(canvas, 20, 15)
    assert not canvas._stroking
    assert canvas.clone_source == GeomPoint(14, 13)
    _uninstall(canvas)


def test_scrolling_under_a_still_pointer_moves_the_clone_source(canvas):
    """A scroll puts another pixel under a pointer that never moved, so the
    marker follows it with no mouse move at all."""
    from daubed.core.geometry import Point as GeomPoint
    from daubed.tools.base import MOD_CTRL, ToolContext
    from daubed.tools.clone import CloneTool

    document = make_doc()
    tool = _footprint_canvas(canvas, tool=CloneTool(), document=document)
    canvas.set_context_factory(
        lambda: ToolContext(document=document, show_clone_source=canvas.set_clone_source)
    )
    context = canvas.tool_context()
    tool.on_press(context, 4, 6, MOD_CTRL)
    tool.on_release(context, 4, 6, MOD_CTRL)
    tool.on_press(context, 10, 8)
    tool.on_release(context, 10, 8)
    pos = _hover(canvas, 20, 15)

    hbar = canvas.horizontalScrollBar()
    hbar.setValue(hbar.value() + 5)
    x, y, _ = canvas.image_position(pos)
    assert (x, y) != (20, 15), "the premise: the scroll moved the image"
    assert canvas.clone_source == GeomPoint(x - 6, y - 2)
    _uninstall(canvas)


@pytest.mark.parametrize("name, size", [("pencil", 1), ("brush", 7), ("brush", 4)])
def test_the_outlines_cover_exactly_what_a_mirrored_press_paints(canvas, name, size):
    """Fixed Pencil and adjustable Brush: odd and even outlines use the same
    anchor and parity mirror the press paints with."""
    from daubed.tools.base import ToolContext
    from daubed.tools.brush import BrushTool
    from daubed.tools.pencil import PencilTool

    tool = PencilTool() if name == "pencil" else BrushTool()
    tool.set_option("size", size)
    if name == "brush":
        tool.set_option("hardness", 100)
    document = make_doc()
    _footprint_canvas(canvas, tool=tool, symmetry=BOTH_AXES, document=document)
    # Under 6 device pixels across the outline hides, so a small one zooms in.
    canvas.set_zoom_index(ZOOM_STEPS.index(8.0 if size == 1 else 4.0 if size < 6 else 1.0))
    # The document is filled with index 1, so the stroke paints 2 to show up.
    canvas.set_context_factory(
        lambda: ToolContext(document=document, symmetry=canvas.symmetry, palette_index=2)
    )
    before = document.layers[0].pixels.copy()
    pos = _hover(canvas, 5, 7)

    outlined = np.zeros(before.shape, dtype=bool)
    for item in (canvas._footprint_item, *canvas._footprint_ghosts):
        if not item.isVisible():
            continue
        shape, cells = item._key
        mask = np.frombuffer(cells, dtype=bool).reshape(shape)
        left, top = int(item.pos().x()), int(item.pos().y())
        outlined[top : top + shape[0], left : left + shape[1]] |= mask
    assert len(_ghosts(canvas)) == 3

    send_mouse(canvas, QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseButtonRelease, pos, Qt.LeftButton)
    changed = document.layers[0].pixels != before
    assert changed.any()
    np.testing.assert_array_equal(changed, outlined)
    _uninstall(canvas)


#: An L of odd side and one of even side, each with the ghost positions on
#: 64x48 for a hover at (20, 15): the 3x3 sits at (19, 14) and the 4x4 at
#: (18, 13), and each twin is the pixel mirror of that box.
ASYMMETRIC_FOOTPRINTS = {
    "odd": (
        np.array([[1, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=bool),
        ((42.0, 14.0), (19.0, 31.0), (42.0, 31.0)),
    ),
    "even": (
        np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]], dtype=bool),
        ((42.0, 13.0), (18.0, 31.0), (42.0, 31.0)),
    ),
}


# Control for the even leg: drop `even` in `_refresh_footprint` (each twin
# one pixel off, red).
@pytest.mark.parametrize("parity", sorted(ASYMMETRIC_FOOTPRINTS))
def test_a_twin_outline_is_the_mirror_image_of_an_asymmetric_footprint(canvas, parity):
    """`Tool.footprint` promises a square, not a symmetric one, and every
    real tip is symmetric, so only an asymmetric mask checks that the flip
    plus the parity position is the exact mirror, odd side or even."""
    from daubed.tools.base import Tool

    mask, (h_twin, v_twin, both_twin) = ASYMMETRIC_FOOTPRINTS[parity]

    class LShapedTool(Tool):
        def footprint(self, ctx):
            return mask

    def key(array):
        return (array.shape, array.tobytes())

    _footprint_canvas(canvas, tool=LShapedTool(), symmetry=H_AXIS)
    # Three pixels wide needs at least 2x to clear the 6 device px threshold.
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    _hover(canvas, 20, 15)
    assert canvas._footprint_item._key == key(mask)
    (ghost,) = [g for g in canvas._footprint_ghosts if g.isVisible()]
    assert ghost._key == key(np.flip(mask, axis=1))
    assert (ghost.pos().x(), ghost.pos().y()) == h_twin

    canvas.set_symmetry(BOTH_AXES)
    by_position = {
        (g.pos().x(), g.pos().y()): g._key
        for g in canvas._footprint_ghosts
        if g.isVisible()
    }
    assert by_position == {
        h_twin: key(np.flip(mask, axis=1)),
        v_twin: key(np.flip(mask, axis=0)),
        both_twin: key(np.flip(mask, (0, 1))),
    }
    _uninstall(canvas)


def test_an_even_square_outline_and_its_twin_are_exact_mirrors(canvas):
    """A size-2 Square Brush on 64x48: the outline's left is `x - 1`, with the
    pointer on its right column, and its twin's left is `x2 - x - 1`, the
    pixel mirror of the outline's two columns. Control: drop `even` in
    `_refresh_footprint` (the twin one pixel left, red)."""
    from daubed.tools.brush import BrushTool
    from daubed.tools.stroke import TIP_SQUARE

    brush = BrushTool()
    brush.set_option("size", 2)
    brush.set_option("tip", TIP_SQUARE)
    _footprint_canvas(canvas, tool=brush, symmetry=H_AXIS)
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    _hover(canvas, 20, 15)
    item = canvas._footprint_item
    assert item.isVisible()
    assert (item.pos().x(), item.pos().y()) == (19.0, 14.0)
    assert item.path.boundingRect() == QRectF(0, 0, 2, 2)
    assert _ghosts(canvas) == [(64 - 20 - 1.0, 14.0)]
    _uninstall(canvas)


def test_a_mirror_toggle_places_the_twins_without_a_mouse_move(canvas):
    _footprint_canvas(canvas, size=7)
    _hover(canvas, 20, 15)
    assert _ghosts(canvas) == []
    canvas.set_symmetry(H_AXIS)
    assert _ghosts(canvas) == [(40.0, 12.0)]
    canvas.set_symmetry(NO_SYMMETRY)
    assert _ghosts(canvas) == []
    _uninstall(canvas)


def test_a_dab_on_the_centre_column_of_an_odd_width_has_no_twin_outline(canvas):
    """The centre column mirrors onto itself and a press there paints once."""
    _footprint_canvas(canvas, size=7, symmetry=H_AXIS, document=make_doc(w=63))
    _hover(canvas, 31, 15)
    assert canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    _hover(canvas, 30, 15)
    assert _ghosts(canvas) == [(29.0, 12.0)]
    _uninstall(canvas)


def test_a_zoom_rescales_every_twin_outline_margin(canvas):
    _footprint_canvas(canvas, symmetry=BOTH_AXES)
    _hover(canvas, 20, 15)
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    primary = canvas._footprint_item
    assert primary._margin == (canvas_widget_module.FOOTPRINT_DARK_PEN_PX / 2.0 + 1.0) / 4.0
    assert [g._margin for g in canvas._footprint_ghosts] == [primary._margin] * 3

    # Tiling near a corner grows the pool past the three mirroring needs, and
    # an outline born after the zoom must not keep the 100% margin.
    canvas.set_symmetry(ALL_FOUR)
    _hover(canvas, 1, 2)
    assert len(canvas._footprint_ghosts) > 3
    assert {g._margin for g in canvas._footprint_ghosts} == {primary._margin}
    _uninstall(canvas)


ALL_FOUR = Symmetry(horizontal=True, vertical=True, tile_horizontal=True, tile_vertical=True)


def _outlined_pixels(canvas, shape):
    """The image pixels inside any visible outline, clipped to the image."""
    height, width = shape
    outlined = np.zeros(shape, dtype=bool)
    for item in (canvas._footprint_item, *canvas._footprint_ghosts):
        if not item.isVisible():
            continue
        mask_shape, cells = item._key
        mask = np.frombuffer(cells, dtype=bool).reshape(mask_shape)
        left, top = int(item.pos().x()), int(item.pos().y())
        for (row, col), on in np.ndenumerate(mask):
            if on and 0 <= top + row < height and 0 <= left + col < width:
                outlined[top + row, left + col] = True
    return outlined


@pytest.mark.parametrize(
    "symmetry",
    [Symmetry(tile_horizontal=True, tile_vertical=True), ALL_FOUR],
    ids=["tiled", "tiled-and-mirrored"],
)
def test_the_outlines_cover_exactly_what_a_tiled_press_paints(canvas, symmetry):
    """Near a corner every copy straddles an edge, so the wrapped outlines on
    the far sides are what a pool fixed at three would leave out."""
    from daubed.tools.base import ToolContext
    from daubed.tools.brush import BrushTool

    brush = BrushTool()
    brush.set_option("size", 7)
    brush.set_option("hardness", 100)
    document = make_doc()
    _footprint_canvas(canvas, tool=brush, symmetry=symmetry, document=document)
    canvas.set_context_factory(
        lambda: ToolContext(document=document, symmetry=canvas.symmetry, palette_index=2)
    )
    before = document.layers[0].pixels.copy()
    pos = _hover(canvas, 1, 2)
    outlined = _outlined_pixels(canvas, before.shape)
    assert len(_ghosts(canvas)) == (15 if symmetry.horizontal else 3)

    send_mouse(canvas, QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseButtonRelease, pos, Qt.LeftButton)
    changed = document.layers[0].pixels != before
    assert changed[0, 63] and changed[47, 1], "the dab wraps to the far sides"
    np.testing.assert_array_equal(changed, outlined)
    _uninstall(canvas)


def test_a_hover_off_the_image_shows_where_the_wrapped_dab_lands(canvas):
    """A press on a Horizontal tile copy paints the real tile, so the outline
    has to say where before the press."""
    _footprint_canvas(canvas, size=7, symmetry=Symmetry(tile_horizontal=True))
    _hover(canvas, 64 + 20, 15)
    assert (canvas._footprint_item.pos().x(), canvas._footprint_item.pos().y()) == (81.0, 12.0)
    assert _ghosts(canvas) == [(17.0, 12.0)]
    _uninstall(canvas)


def test_a_tool_that_mirrors_without_tiling_outlines_its_mirror_images_only(canvas):
    """Liquify's press lands at each mirror image and at no tile copy, where a
    Brush at the same pixel shows fifteen outlines."""
    from daubed.tools.liquify import LiquifyTool

    tool = LiquifyTool()
    tool.set_option("size", 7)
    assert not tool.footprint_follows_tiling
    _footprint_canvas(canvas, tool=tool, symmetry=ALL_FOUR)
    _hover(canvas, 1, 2)
    assert (canvas._footprint_item.pos().x(), canvas._footprint_item.pos().y()) == (-2.0, -1.0)
    assert _ghosts(canvas) == [(-2.0, 42.0), (59.0, -1.0), (59.0, 42.0)]

    canvas.set_symmetry(Symmetry(tile_horizontal=True, tile_vertical=True))
    _hover(canvas, 3, 2)
    assert canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    _uninstall(canvas)


def test_over_the_copy_limit_only_the_primary_outline_shows(canvas):
    """A press there refuses and paints nothing, and a 4x4 image tiled both
    ways at size 65 would otherwise build over a thousand outlines."""
    from daubed.core.geometry import MAX_SYMMETRY_COPIES

    document = make_doc(w=4, h=4)
    _footprint_canvas(canvas, size=65, symmetry=ALL_FOUR, document=document)
    assert ALL_FOUR.copy_bound(document.size, 32) > MAX_SYMMETRY_COPIES
    _hover(canvas, 1, 1)
    assert canvas._footprint_item.isVisible()
    assert _ghosts(canvas) == []
    _uninstall(canvas)


# Control: drop the `MAX_FOOTPRINT_GHOSTS` cap.
def test_a_small_interval_shows_only_the_outlines_nearest_the_pointer(canvas):
    """Interval 5 on 64x64 at size 7 makes about two hundred copies, under
    the copy limit, so a press paints them all; the hover shows the nearest
    `MAX_FOOTPRINT_GHOSTS`, each at its copy."""
    from daubed.core.geometry import symmetry_copies
    from daubed.ui.canvas_widget import MAX_FOOTPRINT_GHOSTS

    document = make_doc(w=64, h=64)
    lattice = Symmetry(
        tile_horizontal=True, tile_vertical=True, interval_horizontal=5, interval_vertical=5
    )
    _footprint_canvas(canvas, size=7, symmetry=lattice, document=document)
    copies = symmetry_copies(32, 30, document.size, lattice, 3)[1:]
    assert len(copies) > MAX_FOOTPRINT_GHOSTS
    _hover(canvas, 32, 30)
    shown = _ghosts(canvas)
    assert len(shown) == MAX_FOOTPRINT_GHOSTS
    distance = sorted((c.x - 32) ** 2 + (c.y - 30) ** 2 for c in copies)
    farthest = distance[MAX_FOOTPRINT_GHOSTS - 1]
    for gx, gy in shown:
        assert (gx + 3 - 32) ** 2 + (gy + 3 - 30) ** 2 <= farthest
    _uninstall(canvas)


def test_a_run_of_3_across_shows_exactly_its_two_copies(canvas):
    """The hover shares `symmetry_copies` with the press, so a run of 3 at
    interval 20 on 128x64 shows the two outlines the press paints, right of
    the pointer, and none of the copies the unlimited lattice adds."""
    document = make_doc(w=128, h=64)
    run = Symmetry(tile_horizontal=True, interval_horizontal=20, count_horizontal=3)
    _footprint_canvas(canvas, size=7, symmetry=run, document=document)
    _hover(canvas, 30, 20)
    assert _ghosts(canvas) == [(47.0, 17.0), (67.0, 17.0)]
    _uninstall(canvas)


# ----------------------------------------------------------------------
# Tool icon pointer
# ----------------------------------------------------------------------


def _badge(icon, canvas):
    return ("icon", icon, canvas.devicePixelRatioF())


def test_a_sized_tool_with_an_icon_gets_the_badge_pointer(canvas):
    """The badge carries its own crosshair, so it takes the plain one's place."""
    _footprint_canvas(canvas)
    canvas.set_tool_icon("tool-brush")
    _hover(canvas, 20, 15)
    assert canvas._tool_cursor == _badge("tool-brush", canvas)
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor
    assert canvas._footprint_item.isVisible(), "the outline still shows around it"
    _uninstall(canvas)


def test_a_tool_with_no_footprint_gets_the_badge_pointer_too(canvas):
    from daubed.tools.fill import FillTool

    _footprint_canvas(canvas, tool=FillTool())
    canvas.set_tool_icon("tool-fill")
    _hover(canvas, 20, 15)
    assert canvas._tool_cursor == _badge("tool-fill", canvas)
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor
    _uninstall(canvas)


def test_cursor_at_still_wins_over_the_badge(canvas):
    """A handle's pointer, and the Clone Stamp's forbidden one, are answers
    about this spot; the badge only says which tool is in hand."""
    from daubed.tools.clone import CloneTool

    _footprint_canvas(canvas, tool=CloneTool())
    canvas.set_tool_icon("tool-clone")
    _hover(canvas, 20, 15)
    assert canvas._tool_cursor == Qt.ForbiddenCursor
    assert canvas.viewport().cursor().shape() == Qt.ForbiddenCursor
    _uninstall(canvas)


def test_turning_the_icon_pointer_off_falls_back_to_the_old_pointers(canvas):
    """The crosshair for a sized tool with its outline on, the arrow for the
    rest, and the badge back when turned on again, all without a mouse move."""
    from daubed.tools.fill import FillTool

    _footprint_canvas(canvas)
    canvas.set_tool_icon("tool-brush")
    _hover(canvas, 20, 15)
    assert canvas._tool_cursor == _badge("tool-brush", canvas)

    canvas.set_tool_icon_cursor(False)
    assert canvas.tool_icon_cursor is False
    assert canvas._tool_cursor == Qt.CrossCursor
    assert canvas.viewport().cursor().shape() == Qt.CrossCursor

    canvas.set_tool(FillTool())
    canvas.set_tool_icon("tool-fill")
    assert canvas._tool_cursor is None
    assert canvas.viewport().cursor().shape() == Qt.ArrowCursor

    canvas.set_tool_icon_cursor(True)
    assert canvas._tool_cursor == _badge("tool-fill", canvas)
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor
    _uninstall(canvas)


def test_a_tool_with_no_icon_behaves_as_if_the_pointer_were_off(canvas):
    """An addon tool has no icon to show, so it keeps the pointers it had."""
    _footprint_canvas(canvas)
    canvas.set_tool_icon("tool-brush")
    _hover(canvas, 20, 15)
    canvas.set_tool_icon(None)
    assert canvas.tool_icon_cursor is True
    assert canvas._tool_cursor == Qt.CrossCursor
    _uninstall(canvas)


def test_a_pan_shows_the_closed_hand_and_the_badge_returns_after(canvas):
    _footprint_canvas(canvas)
    canvas.set_tool_icon("tool-brush")
    pos = _hover(canvas, 20, 15)
    assert canvas._tool_cursor == _badge("tool-brush", canvas)

    send_mouse(canvas, QEvent.MouseButtonPress, pos, Qt.MiddleButton)
    assert canvas.viewport().cursor().shape() == Qt.ClosedHandCursor
    send_mouse(canvas, QEvent.MouseMove, pos + QPoint(5, 5), Qt.NoButton, Qt.MiddleButton)
    assert canvas.viewport().cursor().shape() == Qt.ClosedHandCursor
    send_mouse(canvas, QEvent.MouseButtonRelease, pos + QPoint(5, 5), Qt.MiddleButton)

    send_mouse(canvas, QEvent.MouseMove, pos + QPoint(6, 5))
    assert canvas._tool_cursor == _badge("tool-brush", canvas)
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor
    _uninstall(canvas)


def test_a_change_of_device_pixel_ratio_rebuilds_the_badge(canvas, monkeypatch):
    """Moving the window to a screen with another ratio must not keep a badge
    built for the old one, which is why the ratio is part of what is tracked."""
    _footprint_canvas(canvas)
    canvas.set_tool_icon("tool-brush")
    _hover(canvas, 20, 15)
    assert canvas._tool_cursor == ("icon", "tool-brush", 1.0)

    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: 2.0)
    canvas.refresh_tool_footprint()
    assert canvas._tool_cursor == ("icon", "tool-brush", 2.0)
    assert canvas.viewport().cursor().pixmap().devicePixelRatio() == 2.0
    _uninstall(canvas)


def test_no_badge_without_a_document(canvas):
    """With nothing open no tool can act, so the pointer should not claim one
    will; the same rule the brush outline follows."""
    from daubed.tools.fill import FillTool

    canvas.set_tool(FillTool())
    canvas.set_tool_icon("tool-fill")
    send_mouse(canvas, QEvent.MouseMove, QPoint(100, 100))
    assert canvas._tool_cursor is None
    _uninstall(canvas)


def _boundary_edge_count(mask):
    padded = np.pad(mask, 1)
    horizontal = padded[:-1, 1:-1] != padded[1:, 1:-1]
    vertical = padded[1:-1, :-1] != padded[1:-1, 1:]
    return int(horizontal.sum() + vertical.sum())


def _path_length(path):
    total = 0.0
    previous = None
    for i in range(path.elementCount()):
        element = path.elementAt(i)
        if element.isLineTo() and previous is not None:
            total += abs(element.x - previous[0]) + abs(element.y - previous[1])
        previous = (element.x, element.y)
    return total


def test_the_single_pixel_footprint_path_is_a_unit_square():
    path = canvas_widget_module.footprint_path(np.ones((1, 1), dtype=bool))
    assert path.boundingRect() == QRectF(0, 0, 1, 1)
    assert _path_length(path) == 4.0


@pytest.mark.parametrize("radius", [1, 2, 5, 32])
def test_the_footprint_path_traces_exactly_the_disc_boundary(radius):
    """Bounds equal to the mask extent, and total length equal to the number
    of unit cell edges on the boundary: no interior edge, none missing."""
    from daubed.tools.stroke import disc_mask

    mask = disc_mask(radius)
    path = canvas_widget_module.footprint_path(mask)
    side = 2 * radius + 1
    assert path.boundingRect() == QRectF(0, 0, side, side)
    assert _path_length(path) == _boundary_edge_count(mask)


# ----------------------------------------------------------------------
# Mirror painting axes
# ----------------------------------------------------------------------


def _argb(image: QImage) -> np.ndarray:
    """`image` as a `(h, w)` array of 0xAARRGGBB words, copied out."""
    image = image.convertToFormat(QImage.Format_ARGB32)
    bits = image.constBits()
    bits.setsize(image.byteCount())
    words = np.frombuffer(bits, dtype=np.uint32).reshape(
        image.height(), image.bytesPerLine() // 4
    )
    return words[:, : image.width()].copy()


def _render(canvas, qapp) -> np.ndarray:
    qapp.processEvents()
    return _argb(render_to_image(canvas))


def _device_span(canvas, scene_from: float, scene_to: float, axis: str) -> range:
    """The device pixels between two scene coordinates on one axis."""
    if axis == "x":
        start = canvas.mapFromScene(QPointF(scene_from, 0.0)).x()
        stop = canvas.mapFromScene(QPointF(scene_to, 0.0)).x()
    else:
        start = canvas.mapFromScene(QPointF(0.0, scene_from)).y()
        stop = canvas.mapFromScene(QPointF(0.0, scene_to)).y()
    return range(start, stop)


def _shown_at(canvas, qapp, doc, scale: float = 4.0) -> None:
    canvas.set_document(doc)
    canvas.set_zoom_index(ZOOM_STEPS.index(scale))
    canvas.center_on_image()
    qapp.processEvents()


#: How far a knob's ink may reach past its rect, in device pixels: half the
#: backing pen, rounded up, plus a hairline.
KNOB_INK_REACH = math.ceil(canvas_widget_module.MIRROR_KNOB_PEN_PX / 2.0) + 1


def _knob_device_rects(canvas, grow: int = 0) -> list[QRect]:
    """Each shown knob's rect from `_mirror_knobs`, in device pixels, grown
    by `grow` on every side."""
    rects = []
    for _axis, _end, rect in canvas._item._mirror_knobs(canvas.scale):
        device = canvas.mapFromScene(rect).boundingRect()
        rects.append(device.adjusted(-grow, -grow, grow, grow))
    return rects


def _mark(mask: np.ndarray, rect: QRect) -> None:
    """Set `rect` (device pixels, inclusive) in `mask`, clipped to it."""
    top, left = max(0, rect.top()), max(0, rect.left())
    mask[top : max(top, rect.bottom() + 1), left : max(left, rect.right() + 1)] = True


def _assert_knobs_drawn(canvas, changed, drawn) -> None:
    """Every knob on screen is drawn: its centre in the light fill, and some
    of its rim dark. Compared through `.rgb()`, never `QColor ==`."""
    light = canvas_widget_module.SELECTION_ANT_LIGHT.rgb() & 0xFFFFFF
    dark = canvas_widget_module.SELECTION_ANT_DARK.rgb() & 0xFFFFFF
    height, width = changed.shape
    shown = 0
    for rect in _knob_device_rects(canvas):
        centre = rect.center()
        if not (0 <= centre.x() < width and 0 <= centre.y() < height):
            continue
        shown += 1
        assert drawn[centre.y(), centre.x()] & 0xFFFFFF == light, rect
        rim = np.zeros_like(changed)
        _mark(rim, rect.adjusted(-KNOB_INK_REACH, -KNOB_INK_REACH, KNOB_INK_REACH, KNOB_INK_REACH))
        assert ((drawn & 0xFFFFFF) == dark)[rim & changed].any(), rect
    assert shown, "the premise: a knob is on screen"


def _assert_axis_band(canvas, changed, drawn, symmetry, size) -> None:
    """Nothing changes off the drawn lines and their knobs; each line is three
    device pixels wide, dark, light, dark, along the whole image and no
    further, with its light line at `x2 / 2` (`y2 / 2`) of `axes.lines`; and
    each knob inks inside its own rect from `_mirror_knobs`, grown by the
    backing pen, and is drawn. Call it with `symmetry` shown on `canvas`,
    whose knob rects it reads.

    Read against `drawn` rather than `changed` along the length: over a
    selection outline an axis pixel can land on one already ant-coloured."""
    light = canvas_widget_module.SELECTION_ANT_LIGHT.rgb() & 0xFFFFFF
    dark = canvas_widget_module.SELECTION_ANT_DARK.rgb() & 0xFFFFFF
    cols = _device_span(canvas, 0.0, float(size.w), "x")
    rows = _device_span(canvas, 0.0, float(size.h), "y")
    allowed = np.zeros_like(changed)
    for rect in _knob_device_rects(canvas, KNOB_INK_REACH):
        _mark(allowed, rect)
    x2, y2 = symmetry.axes.lines(size)
    bands = {}
    for on, axis, centre in (
        (symmetry.horizontal, "x", x2 / 2.0),
        (symmetry.vertical, "y", y2 / 2.0),
    ):
        if not on:
            continue
        # The image's first row (column) is clear of the other axis.
        band = np.flatnonzero(changed[rows.start] if axis == "x" else changed[:, cols.start])
        assert len(band) == 3 and band[-1] - band[0] == 2, band
        centre_device = (
            canvas.mapFromScene(QPointF(centre, 0.0)).x()
            if axis == "x"
            else canvas.mapFromScene(QPointF(0.0, centre)).y()
        )
        assert abs(band[1] - centre_device) <= 1, (band[1], centre_device)
        bands[axis] = band
        if axis == "x":
            allowed[rows.start : rows.stop, band[0] : band[-1] + 1] = True
        else:
            allowed[band[0] : band[-1] + 1, cols.start : cols.stop] = True
    assert not (changed & ~allowed).any(), "ink off the lines and their knobs"
    for axis, band in bands.items():
        other = bands.get("y" if axis == "x" else "x")
        for i in rows if axis == "x" else cols:
            if other is not None and other[0] <= i <= other[-1]:
                continue  # the crossing
            pixels = drawn[i, band] if axis == "x" else drawn[band, i]
            assert list(pixels & 0xFFFFFF) == [dark, light, dark], (axis, i)
    _assert_knobs_drawn(canvas, changed, drawn)


@pytest.mark.parametrize(
    "symmetry", [H_AXIS, V_AXIS, BOTH_AXES], ids=["h", "v", "both"]
)
@pytest.mark.parametrize("size", [Size(64, 48), Size(41, 31)], ids=["even", "odd"])
def test_a_mirror_axis_is_drawn_on_the_centre_line_across_the_image_only(
    canvas, qapp, symmetry, size
):
    doc = make_doc(w=size.w, h=size.h)
    _shown_at(canvas, qapp, doc)
    blank = _render(canvas, qapp)

    canvas.set_symmetry(symmetry)
    drawn = _render(canvas, qapp)
    _assert_axis_band(canvas, drawn != blank, drawn, symmetry, size)

    canvas.set_symmetry(NO_SYMMETRY)
    assert np.array_equal(_render(canvas, qapp), blank), "a stale axis was left"


def test_an_odd_width_axis_runs_through_the_middle_of_the_centre_column(canvas, qapp):
    """The centre column mirrors onto itself, so the line marks it rather
    than an edge beside it."""
    doc = make_doc(w=41, h=31)
    _shown_at(canvas, qapp, doc, scale=8.0)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(H_AXIS)
    drawn = _render(canvas, qapp)
    rows = _device_span(canvas, 0.0, 31.0, "y")
    band = np.flatnonzero((drawn != blank)[rows.start : rows.stop].any(axis=0))
    column = _device_span(canvas, 20.0, 21.0, "x")
    assert set(band) <= set(column)
    assert column.start < band[0] and band[-1] < column.stop - 1


def _masked_selection() -> Selection:
    """A holed mask, so the selection band takes the masked path and caches
    its trace and reduced raster."""
    mask = np.zeros((48, 64), dtype=bool)
    mask[6:40, 4:60] = True
    mask[14:30, 20:44] = False
    return Selection(bounds=Rect(0, 0, 64, 48), packed=pack_mask(mask))


@pytest.mark.parametrize(
    "symmetry", [H_AXIS, V_AXIS, BOTH_AXES], ids=["h", "v", "both"]
)
def test_toggling_an_axis_over_a_cached_selection_band_repaints_exactly(
    canvas, qapp, symmetry
):
    """With the band cache holding the selection's trace, turning an axis on
    changes exactly the axis pixels and turning it off restores the frame
    byte for byte, without the cached band being rebuilt either way."""
    doc = make_doc()
    _shown_at(canvas, qapp, doc)
    canvas.set_shade_colour(QColor(SELECTION_SHADE_COLOUR))
    canvas.set_selection(_masked_selection())
    canvas._ant_timer.stop()  # a marching phase would differ between frames
    blank = _render(canvas, qapp)
    cached = list(canvas._item._band_cache)
    assert cached, "the premise: the band cache is populated"

    canvas.set_symmetry(symmetry)
    drawn = _render(canvas, qapp)
    _assert_axis_band(canvas, drawn != blank, drawn, symmetry, doc.size)
    assert canvas._item._band_cache == cached

    canvas.set_symmetry(NO_SYMMETRY)
    assert np.array_equal(_render(canvas, qapp), blank), "a stale axis was left"
    assert canvas._item._band_cache == cached

    canvas.set_symmetry(symmetry)
    assert np.array_equal(_render(canvas, qapp), drawn), "the axis did not come back"


def test_a_document_switch_moves_a_shown_axis_to_the_new_centre(canvas, qapp):
    """The setting belongs to the window, so it survives the switch, and the
    line follows the new document's size rather than staying where the old
    one's centre was. A switch also drops the band cache; the axis must not
    depend on anything that did."""
    first = make_doc(w=64, h=48)
    _shown_at(canvas, qapp, first)
    canvas.set_selection(_masked_selection())
    canvas.set_symmetry(BOTH_AXES)
    _render(canvas, qapp)

    second = make_doc(w=41, h=31)
    _shown_at(canvas, qapp, second)
    assert canvas.symmetry == BOTH_AXES
    drawn = _render(canvas, qapp)
    canvas.set_symmetry(NO_SYMMETRY)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(BOTH_AXES)
    _assert_axis_band(canvas, drawn != blank, drawn, BOTH_AXES, second.size)

    _shown_at(canvas, qapp, first)
    back = _render(canvas, qapp)
    canvas.set_symmetry(NO_SYMMETRY)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(BOTH_AXES)
    _assert_axis_band(canvas, back != blank, back, BOTH_AXES, first.size)


#: Both lines moved on a 64x48 image, to x = 20.5 and y = 15.
MOVED_64x48 = Symmetry(True, True, axes=MirrorAxes(41, 30, Size(64, 48)))


# Control: the overlay drawing at `image_rect.center()` rather than at
# `axes.lines`: red.
def test_a_moved_line_is_drawn_where_it_was_placed_and_centred_at_another_size(canvas, qapp):
    """A moved line and its knobs sit at `x2 / 2` and `y2 / 2`. The same axes
    over a 41x31 document draw at its centre: a moved line belongs to the
    size it was placed at."""
    first = make_doc(w=64, h=48)
    _shown_at(canvas, qapp, first)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(MOVED_64x48)
    drawn = _render(canvas, qapp)
    _assert_axis_band(canvas, drawn != blank, drawn, MOVED_64x48, first.size)

    second = make_doc(w=41, h=31)
    _shown_at(canvas, qapp, second)
    drawn = _render(canvas, qapp)
    canvas.set_symmetry(NO_SYMMETRY)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(MOVED_64x48)
    _assert_axis_band(canvas, drawn != blank, drawn, BOTH_AXES, second.size)


def _knob_centre(canvas, axis: str, end: str) -> QPoint:
    """The viewport position of the centre of one knob."""
    for knob_axis, knob_end, rect in canvas._item._mirror_knobs(canvas.scale):
        if (knob_axis, knob_end) == (axis, end):
            return canvas.mapFromScene(rect.center())
    raise AssertionError(f"no {axis}/{end} knob shown")


def _held_move(canvas, pos: QPoint) -> None:
    """A move with the left button held, sent to the viewport as a real event.
    `QTest.mouseMove` moves the offscreen cursor instead, which delivers
    nothing to the view here."""
    from PyQt5.QtWidgets import QApplication

    event = QMouseEvent(QEvent.MouseMove, QPointF(pos), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(canvas.viewport(), event)


def test_a_knob_clears_a_whole_image_frames_handles_and_rotation_grip():
    """A centred knob sits just where a Move frame's top handle and rotation
    grip take presses: its inner edge must be further out than the grip's
    reach, read from the frame's own constants rather than restated."""
    from daubed.core.transform import ROTATION_STALK_PX
    from daubed.tools.frame import HANDLE_RADIUS_PX

    gap = canvas_widget_module.MIRROR_KNOB_GAP_PX
    assert gap >= ROTATION_STALK_PX + HANDLE_RADIUS_PX + 2


# Control: the knob checked after the tool dispatch never takes the press,
# so the line stays put: red.
def test_a_knob_drag_moves_its_line_by_half_pixels_and_paints_nothing(canvas, qapp):
    """Real events through the viewport, every press released (`QTest` for
    the press and release, `_held_move` between). At 4x a 10-device-pixel drag
    is 2.5 image pixels, five half pixels, from wherever the press landed on
    the knob; the document is untouched and no history item exists, and each
    move is reported. A press on the top knob of the vertical line, then the
    left knob of the horizontal one."""
    from PyQt5.QtTest import QTest

    from daubed.tools.pencil import PencilTool

    pencil = PencilTool()
    pencil.set_option("size", 1)
    document = make_doc()
    _footprint_canvas(canvas, tool=pencil, symmetry=BOTH_AXES, document=document)
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    canvas.center_on_image()
    qapp.processEvents()
    before = document.layers[0].pixels.copy()
    reported = []
    canvas.mirror_axes_moved.connect(lambda axes, axis: reported.append((axes, axis)))
    viewport = canvas.viewport()

    start = _knob_centre(canvas, "x", "top")
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
    _held_move(canvas, start + QPoint(10, 0))
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, start + QPoint(10, 0))
    assert canvas.symmetry.axes.lines(document.size) == (64 + 5, 48)
    assert reported[-1] == (canvas.symmetry.axes, "x")

    start = _knob_centre(canvas, "y", "left")
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
    _held_move(canvas, start + QPoint(0, -10))
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, start + QPoint(0, -10))
    assert canvas.symmetry.axes.lines(document.size) == (69, 48 - 5)
    assert reported[-1] == (canvas.symmetry.axes, "y")
    assert canvas.symmetry.horizontal and canvas.symmetry.vertical

    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert not document.history.can_undo
    _uninstall(canvas)


# Control: send `_AltTapGuard.disarm`'s move to the viewport instead: red, the
# buttonless move ending the drag.
def test_alt_wheel_during_a_knob_drag_leaves_the_drag_running(canvas, qapp):
    from PyQt5.QtTest import QTest

    document = make_doc()
    _footprint_canvas(canvas, symmetry=BOTH_AXES, document=document)
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    canvas.center_on_image()
    qapp.processEvents()
    calls = recording_size_handler(canvas)
    viewport = canvas.viewport()

    start = _knob_centre(canvas, "x", "top")
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
    try:
        event = send_wheel(canvas, 120, 0, Qt.AltModifier, pos=start)
        assert event.isAccepted() and calls == [1], "the premise: the notch was taken"
        _held_move(canvas, start + QPoint(10, 0))
    finally:
        QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, start + QPoint(10, 0))
    assert canvas.symmetry.axes.lines(document.size) == (64 + 5, 48)
    _uninstall(canvas)


# Control: send `_AltTapGuard.disarm`'s move to the viewport instead: red.
def test_alt_wheel_mid_stroke_feeds_the_tool_no_extra_move(canvas):
    from daubed.tools.base import Tool

    class Recording(Tool):
        def __init__(self):
            super().__init__()
            self.moves = []

        def on_move(self, ctx, x, y, modifiers=0):
            self.moves.append((x, y))

    _footprint_canvas(canvas, tool=Recording())
    tool = canvas.tool
    calls = recording_size_handler(canvas)
    send_mouse(canvas, QEvent.MouseButtonPress, QPoint(120, 100), Qt.LeftButton)
    try:
        send_mouse(canvas, QEvent.MouseMove, QPoint(130, 110), Qt.NoButton, Qt.LeftButton)
        assert canvas._stroking and len(tool.moves) == 1, "the premise: a stroke is held"
        event = send_wheel(canvas, 120, 0, Qt.AltModifier)
        assert event.isAccepted() and calls == [1], "the premise: the notch was taken"
        assert len(tool.moves) == 1
    finally:
        send_mouse(canvas, QEvent.MouseButtonRelease, QPoint(130, 110), Qt.LeftButton)
        _uninstall(canvas)


# Control: Python's `round` in `_drag_mirror_line`, which sends halves to
# even: red, with pixel-edge steps three device pixels wide and pixel-centre
# ones one.
def test_every_half_pixel_step_of_a_knob_drag_is_equally_wide(canvas, qapp):
    """At 4x a half pixel is two device pixels, so a line through a pixel's
    middle is as easy to land as one on its edge, in either direction. Every
    step strictly inside a 0..15 device-pixel sweep takes exactly two."""
    from collections import Counter

    from PyQt5.QtTest import QTest

    document = make_doc()
    _footprint_canvas(canvas, symmetry=H_AXIS, document=document)
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    canvas.center_on_image()
    qapp.processEvents()
    viewport = canvas.viewport()
    centre = document.size.w
    for sign in (1, -1):
        steps = []
        for travel in range(16):
            canvas.set_symmetry(H_AXIS)
            start = _knob_centre(canvas, "x", "top")
            finish = start + QPoint(sign * travel, 0)
            QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
            _held_move(canvas, finish)
            QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, finish)
            steps.append(canvas.symmetry.axes.lines(document.size)[0] - centre)
        counts = Counter(steps)
        inner = sorted(counts)[1:-1]
        assert inner and all(counts[step] == 2 for step in inner), (sign, steps)
    _uninstall(canvas)


# Control: `_mirror_knob_at` without its `_stroking` check: red, the pointer
# turns to the resize arrow mid-stroke.
def test_a_stroke_dragged_over_a_knob_keeps_its_own_pointer(canvas, qapp):
    """A held stroke cannot grab a knob, so passing over one changes nothing
    about the pointer or the line."""
    from PyQt5.QtTest import QTest

    document = make_doc()
    _footprint_canvas(canvas, size=7, symmetry=H_AXIS, document=document)
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    canvas.center_on_image()
    qapp.processEvents()
    viewport = canvas.viewport()
    inside = canvas.mapFromScene(QPointF(20.5, 15.5))
    knob = _knob_centre(canvas, "x", "top")
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, inside)
    _held_move(canvas, knob)
    mid_stroke = canvas._tool_cursor
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, knob)
    assert mid_stroke != Qt.SizeHorCursor
    assert canvas.symmetry.axes == CENTRED
    _uninstall(canvas)


def test_escape_mid_drag_puts_the_line_back_and_deselects_nothing(canvas, qapp):
    """Escape ends a knob drag by restoring where it started, reported, ahead
    of the deselect the same key asks for with nothing in progress."""
    from PyQt5.QtTest import QTest

    document = make_doc()
    _footprint_canvas(canvas, symmetry=MOVED_64x48, document=document)
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    canvas.center_on_image()
    qapp.processEvents()
    deselects = []
    canvas.deselect_requested.connect(lambda: deselects.append(1))
    reported = []
    canvas.mirror_axes_moved.connect(lambda axes, axis: reported.append((axes, axis)))
    viewport = canvas.viewport()
    start = _knob_centre(canvas, "x", "bottom")
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
    _held_move(canvas, start + QPoint(-12, 0))
    assert canvas.symmetry.axes.lines(document.size) == (41 - 6, 30)
    QTest.keyClick(canvas, Qt.Key_Escape)
    assert canvas.symmetry == MOVED_64x48
    assert reported[-1] == (MOVED_64x48.axes, "x")
    assert deselects == []
    _held_move(canvas, start + QPoint(-30, 0))
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, start + QPoint(-30, 0))
    assert canvas.symmetry == MOVED_64x48, "the drag ended at the Escape"
    _uninstall(canvas)


def test_hovering_a_knob_shows_the_drag_pointer_and_hides_the_outline(canvas, qapp):
    """Over a knob a press moves the line rather than painting, so the brush
    outline hides and the pointer says which way the line goes."""
    document = make_doc()
    _footprint_canvas(canvas, size=7, symmetry=BOTH_AXES, document=document)
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    canvas.center_on_image()
    qapp.processEvents()
    send_mouse(canvas, QEvent.MouseMove, _knob_centre(canvas, "x", "top"))
    assert canvas._tool_cursor == Qt.SizeHorCursor
    assert not canvas._footprint_item.isVisible()
    send_mouse(canvas, QEvent.MouseMove, _knob_centre(canvas, "y", "right"))
    assert canvas._tool_cursor == Qt.SizeVerCursor
    _hover(canvas, 20, 15)
    assert canvas._tool_cursor == Qt.CrossCursor
    assert canvas._footprint_item.isVisible()
    _uninstall(canvas)


# Control: `set_document` leaving `_mirror_drag` set lets the next move drag
# the incoming document's line: red.
def test_a_document_swap_mid_drag_ends_it(canvas, qapp):
    """Later moves, button still held, leave the lines alone and report
    nothing."""
    first = make_doc()
    _footprint_canvas(canvas, symmetry=BOTH_AXES, document=first)
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    canvas.center_on_image()
    qapp.processEvents()
    start = _knob_centre(canvas, "x", "top")
    send_mouse(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    reported = []
    canvas.mirror_axes_moved.connect(lambda axes, axis: reported.append((axes, axis)))
    canvas.set_document(make_doc(w=41, h=31))
    send_mouse(canvas, QEvent.MouseMove, start + QPoint(20, 0), Qt.NoButton, Qt.LeftButton)
    send_mouse(canvas, QEvent.MouseButtonRelease, start + QPoint(20, 0), Qt.LeftButton)
    assert reported == []
    assert canvas.symmetry.axes == CENTRED
    _uninstall(canvas)


@pytest.mark.parametrize("symmetry", [H_AXIS, V_AXIS], ids=["h", "v"])
def test_toggling_an_axis_schedules_a_repaint_of_the_whole_image(canvas, qapp, symmetry):
    """What puts the change on screen in a live window, which a forced render
    cannot show: without a scheduled repaint the old frame, axis and all,
    stays up. Both ways round, so a stale axis is covered as well as a
    missing one."""
    doc = make_doc()
    _shown_at(canvas, qapp, doc)
    regions: list = []
    canvas.scene().changed.connect(regions.extend)
    image = QRectF(0.0, 0.0, float(doc.size.w), float(doc.size.h))
    for shown in (symmetry, NO_SYMMETRY):
        regions.clear()
        canvas.set_symmetry(shown)
        qapp.processEvents()
        assert any(region.contains(image) for region in regions), shown


def test_the_axes_never_ink_outside_a_tiny_image(canvas, qapp):
    """At 1:1 a two-pixel image is narrower than a line's dark pen; the clip
    to the image keeps line ink inside it, and knob ink stays inside the knob
    rects, so nothing lands anywhere else."""
    doc = make_doc(w=2, h=2)
    _shown_at(canvas, qapp, doc, scale=1.0)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(BOTH_AXES)
    drawn = _render(canvas, qapp)
    changed = drawn != blank
    cols = _device_span(canvas, 0.0, 2.0, "x")
    rows = _device_span(canvas, 0.0, 2.0, "y")
    inside = np.zeros_like(changed)
    inside[rows.start : rows.stop, cols.start : cols.stop] = True
    knobs = np.zeros_like(changed)
    for rect in _knob_device_rects(canvas, KNOB_INK_REACH):
        _mark(knobs, rect)
    assert (changed & inside).any(), "the lines are drawn"
    assert not (changed & ~(inside | knobs)).any()
    _assert_knobs_drawn(canvas, changed, drawn)


def test_the_knobs_grow_the_item_bounding_rect_while_a_mirror_toggle_is_on(
    canvas, qapp, monkeypatch
):
    """The knobs sit outside the image, so either mirror toggle grows the rect
    by their reach at the coarsest zoom, announced before it changes; tiling
    alone has no knob, and a moved line stays inside the same margin."""
    canvas.set_document(make_doc())
    # The copies a tile mode shows grow the rect for their own reason, not a knob's.
    canvas.set_tiling_enabled(False)
    item = canvas._item
    before = item.boundingRect()
    announced = []
    original = item.prepareGeometryChange
    monkeypatch.setattr(
        item, "prepareGeometryChange", lambda: (announced.append(1), original())
    )

    canvas.set_symmetry(Symmetry(tile_horizontal=True, tile_vertical=True))
    assert item.boundingRect() == before and not announced
    canvas.set_symmetry(BOTH_AXES)
    assert announced
    coarsest = ZOOM_STEPS[0]
    reach = KNOB_INK_REACH / coarsest
    for _axis, _end, rect in item._mirror_knobs(coarsest):
        grown = rect.adjusted(-reach, -reach, reach, reach)
        assert item.boundingRect().contains(grown) and not before.contains(grown)

    announced.clear()
    canvas.set_symmetry(dataclasses.replace(BOTH_AXES, axes=MirrorAxes(1, 95, Size(64, 48))))
    assert not announced
    for _axis, _end, rect in item._mirror_knobs(coarsest):
        assert item.boundingRect().contains(rect.adjusted(-reach, -reach, reach, reach))
    canvas.set_symmetry(NO_SYMMETRY)
    assert announced
    assert item.boundingRect() == before


# ----------------------------------------------------------------------
# Tiling lattice lines
# ----------------------------------------------------------------------


def _lattice(px=None, py=None, shift=0) -> Symmetry:
    return Symmetry(
        tile_horizontal=px is not None,
        tile_vertical=py is not None,
        interval_horizontal=px,
        interval_vertical=py,
        shift=shift,
    )


def _lattice_shown_at(canvas, qapp, doc, scale: float = 4.0) -> None:
    """`_shown_at` with the tile copies hidden: these tests are about the
    lines on the image, and a ring would add ghost ink and refit the zoom."""
    canvas.set_tiling_enabled(False)
    _shown_at(canvas, qapp, doc, scale)


def _line_centres(changed_row: np.ndarray, drawn_row: np.ndarray) -> list[int]:
    """The device columns of each three-pixel dark/light/dark band in a row,
    by its light middle. Asserts the row holds nothing but such bands."""
    light = canvas_widget_module.SELECTION_ANT_LIGHT.rgb() & 0xFFFFFF
    dark = canvas_widget_module.SELECTION_ANT_DARK.rgb() & 0xFFFFFF
    columns = np.flatnonzero(changed_row)
    assert len(columns) % 3 == 0, columns
    centres = []
    for start in range(0, len(columns), 3):
        band = columns[start : start + 3]
        assert band[-1] - band[0] == 2, band
        assert list(drawn_row[band] & 0xFFFFFF) == [dark, light, dark], band
        centres.append(int(band[1]))
    return centres


def _device_x(canvas, x: float) -> int:
    return canvas.mapFromScene(QPointF(x, 0.0)).x()


# Control: a lattice painter that draws no columns, or draws the image edges.
def test_the_tiling_lattice_draws_its_interior_lines_on_the_image_only(canvas, qapp):
    """Interval 16 on 64x64: lines at 16, 32 and 48 both ways, none on the
    image edges (the extent outline's place, so a row and a column each
    count three) and no ink off the image."""
    doc = make_doc(w=64, h=64)
    _lattice_shown_at(canvas, qapp, doc)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(_lattice(16, 16))
    drawn = _render(canvas, qapp)
    changed = drawn != blank

    row = canvas.mapFromScene(QPointF(0.0, 8.0)).y()
    centres = _line_centres(changed[row], drawn[row])
    assert len(centres) == 3
    for centre, x in zip(centres, (16, 32, 48)):
        assert abs(centre - _device_x(canvas, x)) <= 1, (centre, x)
    column = _device_x(canvas, 8.0)
    assert len(_line_centres(changed[:, column], drawn[:, column])) == 3

    cols = _device_span(canvas, 0.0, 64.0, "x")
    rows = _device_span(canvas, 0.0, 64.0, "y")
    inside = np.zeros_like(changed)
    inside[rows.start : rows.stop, cols.start : cols.stop] = True
    assert not (changed & ~inside).any(), "ink off the image"

    canvas.set_symmetry(NO_SYMMETRY)
    assert np.array_equal(_render(canvas, qapp), blank), "a stale lattice was left"


# Control: `_paint_tiling_lattice` ignoring `lattice_enabled` draws them: red.
def test_a_disabled_lattice_draws_no_lines_and_reenabling_draws_them_again(canvas, qapp):
    """No Overpainting's switch: display only, the symmetry left alone."""
    doc = make_doc(w=64, h=64)
    _lattice_shown_at(canvas, qapp, doc)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(_lattice(16, 16))
    drawn = _render(canvas, qapp)
    assert not np.array_equal(drawn, blank), "the premise"
    canvas.set_lattice_enabled(False)
    assert canvas.lattice_enabled is False
    assert np.array_equal(_render(canvas, qapp), blank)
    assert canvas.symmetry == _lattice(16, 16)
    canvas.set_lattice_enabled(True)
    assert np.array_equal(_render(canvas, qapp), drawn)


# Control: `_paint_tiling_lattice` ignoring `counts` draws the limited
# axis's lines too: red.
def test_a_limited_axis_draws_no_lattice_lines(canvas, qapp):
    """Interval 16 on 64x64 with Copies across 3: no column lines, the
    three row lines unshifted (the shift is ignored with one axis limited);
    with both limited and a shift, nothing at all."""
    doc = make_doc(w=64, h=64)
    _lattice_shown_at(canvas, qapp, doc)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(_lattice(16, 16))
    both = _render(canvas, qapp)
    canvas.set_symmetry(dataclasses.replace(_lattice(16, 16), count_horizontal=3))
    drawn = _render(canvas, qapp)
    changed = drawn != blank
    row = canvas.mapFromScene(QPointF(0.0, 8.0)).y()
    assert not changed[row].any(), "column lines on the limited axis"
    column = _device_x(canvas, 8.0)
    assert len(_line_centres(changed[:, column], drawn[:, column])) == 3
    assert np.array_equal(drawn[:, column], both[:, column])
    sheared = _lattice(16, 16, shift=4)
    canvas.set_symmetry(dataclasses.replace(sheared, count_horizontal=3))
    assert np.array_equal(_render(canvas, qapp), drawn), "the shift was not ignored"
    canvas.set_symmetry(dataclasses.replace(sheared, count_horizontal=3, count_vertical=2))
    assert np.array_equal(_render(canvas, qapp), blank)


def test_the_tiling_lattice_draws_nothing_at_the_image_size(canvas, qapp):
    """Part 1's wrap: the lattice lines are the image edges, so none show."""
    doc = make_doc(w=64, h=64)
    _lattice_shown_at(canvas, qapp, doc)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(Symmetry(tile_horizontal=True, tile_vertical=True))
    assert np.array_equal(_render(canvas, qapp), blank)


# Control: drop the `LATTICE_MIN_DEVICE_PX` test.
def test_the_tiling_lattice_hides_below_eight_device_pixels(canvas, qapp):
    """At 400% an interval of 1 is 4 device pixels apart, hidden; 2 is 8,
    drawn. Per axis: the hidden one does not take the other with it."""
    doc = make_doc(w=64, h=64)
    _lattice_shown_at(canvas, qapp, doc)
    blank = _render(canvas, qapp)
    for hidden in (_lattice(1, None), _lattice(None, 1)):
        canvas.set_symmetry(hidden)
        assert np.array_equal(_render(canvas, qapp), blank), hidden
    canvas.set_symmetry(_lattice(2, None))
    assert (_render(canvas, qapp) != blank).any()
    canvas.set_symmetry(_lattice(1, 16))
    drawn = _render(canvas, qapp)
    column = _device_x(canvas, 8.0)
    assert len(_line_centres((drawn != blank)[:, column], drawn[:, column])) == 3
    row = canvas.mapFromScene(QPointF(0.0, 8.0)).y()
    assert not (drawn != blank)[row].any()


# Control: the vertical segments ignoring the shift.
def test_a_shifted_lattice_steps_each_row_bands_lines_by_the_shift(canvas, qapp):
    """Interval 16x8, shift 8 on 64x32: brickwork. Row band 0 has its joints
    at 16, 32 and 48, band 1 at 8, 24, 40 and 56, band 2 at 16 again."""
    doc = make_doc(w=64, h=32)
    _lattice_shown_at(canvas, qapp, doc)
    blank = _render(canvas, qapp)
    canvas.set_symmetry(_lattice(16, 8, shift=8))
    drawn = _render(canvas, qapp)
    changed = drawn != blank
    for scene_y, joints in ((4.0, (16, 32, 48)), (12.0, (8, 24, 40, 56)), (20.0, (16, 32, 48))):
        row = canvas.mapFromScene(QPointF(0.0, scene_y)).y()
        centres = _line_centres(changed[row], drawn[row])
        expected = [_device_x(canvas, x) for x in joints]
        assert len(centres) == len(expected), scene_y
        assert all(abs(c - e) <= 1 for c, e in zip(centres, expected)), scene_y


def _anchored(symmetry: Symmetry, x: int, y: int, size: Size) -> Symmetry:
    return dataclasses.replace(symmetry, anchor=LatticeAnchor.placed(x, y, size))


def _joints_at(canvas, changed, drawn, scene_y: float) -> list[int]:
    row = canvas.mapFromScene(QPointF(0.0, scene_y)).y()
    return _line_centres(changed[row], drawn[row])


def _assert_joints(canvas, centres, joints, where):
    expected = [_device_x(canvas, x) for x in joints]
    assert len(centres) == len(expected), (where, centres, expected)
    assert all(abs(c - e) <= 1 for c, e in zip(centres, expected)), (where, centres, expected)


# Control: the painter ignoring the anchor (`ax, ay = 0, 0`), red.
def test_an_anchored_lattice_moves_its_lines_by_the_anchor(canvas, qapp):
    """Interval 16 on 64x64 anchored at (5, 3): columns at 5, 21, 37 and 53,
    rows at 3, 19, 35 and 51, four each where the origin drew three."""
    size = Size(64, 64)
    _lattice_shown_at(canvas, qapp, make_doc(w=64, h=64))
    blank = _render(canvas, qapp)
    canvas.set_symmetry(_anchored(_lattice(16, 16), 5, 3, size))
    drawn = _render(canvas, qapp)
    changed = drawn != blank
    _assert_joints(canvas, _joints_at(canvas, changed, drawn, 10.0), (5, 21, 37, 53), "row")
    column = _device_x(canvas, 12.0)
    centres = _line_centres(changed[:, column], drawn[:, column])
    expected = [canvas.mapFromScene(QPointF(0.0, y)).y() for y in (3, 19, 35, 51)]
    assert len(centres) == 4
    assert all(abs(c - e) <= 1 for c, e in zip(centres, expected)), centres


# Control: keeping the old row condition (`py < size.h`), red: no row seam.
def test_at_the_image_size_an_anchor_draws_its_one_seam_line_per_tiled_axis(canvas, qapp):
    """The default interval with a moved anchor: the cells now wrap at x = 5
    and y = 3, so exactly those two lines show. The origin still draws none
    (`test_the_tiling_lattice_draws_nothing_at_the_image_size`), and an
    untiled axis ignores its anchor."""
    size = Size(64, 64)
    _lattice_shown_at(canvas, qapp, make_doc(w=64, h=64))
    blank = _render(canvas, qapp)
    wrap = Symmetry(tile_horizontal=True, tile_vertical=True)
    canvas.set_symmetry(_anchored(wrap, 5, 3, size))
    drawn = _render(canvas, qapp)
    changed = drawn != blank
    _assert_joints(canvas, _joints_at(canvas, changed, drawn, 20.0), (5,), "row")
    column = _device_x(canvas, 20.0)
    centres = _line_centres(changed[:, column], drawn[:, column])
    assert len(centres) == 1, centres
    assert abs(centres[0] - canvas.mapFromScene(QPointF(0.0, 3.0)).y()) <= 1, centres
    canvas.set_symmetry(_anchored(Symmetry(tile_horizontal=True), 5, 3, size))
    drawn = _render(canvas, qapp)
    changed = drawn != blank
    assert not changed[:, column].any(), "an untiled axis drew its anchor's row"
    _assert_joints(canvas, _joints_at(canvas, changed, drawn, 20.0), (5,), "row")


# Control: starting the bands at `j = 0` (`range(max(0, ...), ...)`), red on
# the top band.
def test_an_anchored_shifted_lattice_steps_the_band_above_the_anchor_row_back(canvas, qapp):
    """Interval 16x8, shift 8 on 64x32 anchored at (5, 3): the band above the
    anchor row is band -1, stepped by -8 from column 5, so joints 13, 29, 45
    and 61; band 0 has 5, 21, 37 and 53; band 1 is stepped forward to 13
    again."""
    size = Size(64, 32)
    _lattice_shown_at(canvas, qapp, make_doc(w=64, h=32))
    blank = _render(canvas, qapp)
    canvas.set_symmetry(_anchored(_lattice(16, 8, shift=8), 5, 3, size))
    drawn = _render(canvas, qapp)
    changed = drawn != blank
    stepped, anchored = (13, 29, 45, 61), (5, 21, 37, 53)
    for scene_y, joints in ((1.0, stepped), (7.0, anchored), (15.0, stepped)):
        _assert_joints(canvas, _joints_at(canvas, changed, drawn, scene_y), joints, scene_y)


# Control: hiding the columns with the rows when the row interval is the
# image height, or hiding them at the image width with a shift.
@pytest.mark.parametrize(
    "px, py, bands",
    [
        (16, None, {4.0: (16, 32, 48)}),
        (None, 16, {8.0: (), 24.0: (8,), 40.0: (16,), 56.0: (24,)}),
    ],
    ids=["rows-at-height", "columns-at-width"],
)
def test_a_shift_with_one_interval_at_the_image_size_still_draws_its_joints(
    canvas, qapp, px, py, bands
):
    """Shift 8 on 64x64 with one interval left at the image size: the copies
    still step (`symmetry_copies`), so the lines must."""
    doc = make_doc(w=64, h=64)
    _lattice_shown_at(canvas, qapp, doc)
    blank = _render(canvas, qapp)
    lattice = Symmetry(
        tile_horizontal=True,
        tile_vertical=True,
        interval_horizontal=px,
        interval_vertical=py,
        shift=8,
    )
    canvas.set_symmetry(lattice)
    drawn = _render(canvas, qapp)
    changed = drawn != blank
    for scene_y, joints in bands.items():
        row = canvas.mapFromScene(QPointF(0.0, scene_y)).y()
        centres = _line_centres(changed[row], drawn[row])
        expected = [_device_x(canvas, x) for x in joints]
        assert len(centres) == len(expected), scene_y
        assert all(abs(c - e) <= 1 for c, e in zip(centres, expected)), scene_y


# Control: pick the lines from `exposedRect` without growing it.
def test_a_partial_repaint_just_past_a_lattice_line_keeps_its_dark_edge(canvas, qapp):
    """At 100% the dark pen reaches a device pixel beyond the line, so a
    region starting there must still draw the line under its clip."""
    doc = make_doc(w=64, h=64)
    _lattice_shown_at(canvas, qapp, doc, scale=1.0)
    canvas.set_symmetry(_lattice(16, None))
    full = _render(canvas, qapp)
    viewport = canvas.viewport()
    region = QRect(_device_x(canvas, 16.0) + 1, 0, 20, viewport.height())
    image = QImage(viewport.width(), viewport.height(), QImage.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    viewport.render(painter, region.topLeft(), QRegion(region))
    painter.end()
    part = _argb(image)[:, region.left() : region.right() + 1]
    assert np.array_equal(part, full[:, region.left() : region.right() + 1])


def test_a_lattice_follows_a_document_switch(canvas, qapp):
    """The setting is the window's: on a 32-wide image interval 16 is one
    line, where on the 64-wide one it was three."""
    _lattice_shown_at(canvas, qapp, make_doc(w=64, h=64))
    canvas.set_symmetry(_lattice(16, None))
    _render(canvas, qapp)
    _lattice_shown_at(canvas, qapp, make_doc(w=32, h=32))
    drawn = _render(canvas, qapp)
    canvas.set_symmetry(NO_SYMMETRY)
    blank = _render(canvas, qapp)
    row = canvas.mapFromScene(QPointF(0.0, 8.0)).y()
    assert len(_line_centres((drawn != blank)[row], drawn[row])) == 1


MIRROR_DRAG_VIEWPORT = (700, 560)


def _mirror_drag_doc() -> Document:
    """Three truecolour layers, wide and tall enough that a dab near one
    corner and its three twins are too far apart to recomposite as one rect."""
    rng = np.random.default_rng(82)
    layers = []
    for index in range(3):
        px = rng.integers(0, 256, size=(512, 512, 4), dtype=np.uint8)
        if index == 0:
            px[:, :, 3] = 255
        layers.append(Layer(pixels=px, name=f"L{index}"))
    doc = Document(size=Size(512, 512), kind=PixelKind.RGBA8, layers=layers)
    doc.active_index = 2
    return doc


def _mirror_drag_view(widget, qapp, doc, frame_view: bool) -> None:
    widget.resize(*MIRROR_DRAG_VIEWPORT)
    _shown_at(widget, qapp, doc, scale=1.0)
    widget.set_symmetry(BOTH_AXES)
    widget.set_frame_view_enabled(frame_view)
    widget.set_footprint_preview(False)


# Control: `composite()` skipping the last of several rects (`dirty[:-1]`)
# is red on the rendered picture with Frame View off, on the buffer with it on.
@pytest.mark.parametrize("frame_view", [False, True], ids=["composite", "frame_view"])
def test_a_mirrored_brush_drag_shows_what_a_fresh_canvas_shows(canvas, qapp, frame_view):
    """End to end through the real canvas: four invalidates per event, each
    acknowledged to the compositor and to the frame cache, a paint between
    events, and at the end the same picture a canvas built afterwards draws.
    The compositor recomposites four small rects per event, not the image."""
    from daubed.render.compositor import DocumentCompositor
    from daubed.tools.base import ToolContext
    from daubed.tools.brush import BrushTool

    doc = _mirror_drag_doc()
    _mirror_drag_view(canvas, qapp, doc, frame_view)
    canvas.set_context_factory(
        lambda: ToolContext(
            document=doc,
            invalidate=canvas.invalidate,
            primary_color=(250, 240, 20, 255),
            symmetry=canvas.symmetry,
        )
    )
    tool = BrushTool()
    tool.set_option("size", 9)
    canvas.set_tool(tool)
    before = _render(canvas, qapp)

    compositor = canvas.compositor
    compositor.composite()
    rects: list[Rect] = []
    real = compositor._composite_rect

    def recording(rect):
        rects.append(rect)
        real(rect)

    compositor._composite_rect = recording

    def at(x, y):
        pos = canvas.mapFromScene(QPointF(x + 0.5, y + 0.5))
        got_x, got_y, _ = canvas.image_position(pos)
        pos -= QPoint(got_x - x, got_y - y)
        assert canvas.image_position(pos)[:2] == (x, y)
        return pos

    # Ten pixels a move on both axes: too large a rect to merge with a twin's.
    # Painted after every event, as a live window does between mouse-moves.
    path =[(12, 10), (22, 19), (33, 29), (25, 40), (36, 50)]
    per_event = []
    send_mouse(canvas, QEvent.MouseButtonPress, at(*path[0]), Qt.LeftButton, Qt.LeftButton)
    _render(canvas, qapp)
    compositor.composite()
    for x, y in path[1:]:
        rects.clear()
        send_mouse(canvas, QEvent.MouseMove, at(x, y), Qt.NoButton, Qt.LeftButton)
        _render(canvas, qapp)
        compositor.composite()
        per_event.append(list(rects))
    send_mouse(canvas, QEvent.MouseButtonRelease, at(*path[-1]), Qt.LeftButton)
    canvas._tool = None
    assert len(doc.history.undo_items()) == 1

    # The pixels first: a stale twin is the failure that matters.
    shown = _render(canvas, qapp)
    assert (shown != before).any(), "the stroke painted nothing visible"
    fresh = CanvasWidget()
    fresh.show()
    try:
        _mirror_drag_view(fresh, qapp, doc, frame_view)
        np.testing.assert_array_equal(shown, _render(fresh, qapp))
    finally:
        fresh.hide()
        fresh.deleteLater()
    fresh_compositor = DocumentCompositor(doc)
    fresh_compositor.composite()
    compositor.composite()
    np.testing.assert_array_equal(
        compositor._buffer.array, fresh_compositor._buffer.array
    )

    for event_rects in per_event:
        assert len(event_rects) == 4, "one rect per copy, none merged"
        assert sum(rect.area for rect in event_rects) * 50 < doc.rect.area


# Control: reverted by making `_release_split_cache` do nothing; the cache
# then stays resident after the idle timeout, red.
def test_the_split_cache_is_released_once_the_canvas_goes_idle(canvas, monkeypatch):
    from daubed.core.history import commands
    from daubed.render import compositor as compositor_module

    monkeypatch.setattr(compositor_module, "BAND_PIXELS", 4 * 48)
    monkeypatch.setattr(compositor_module, "SINGLE_CALL_BANDS", 1)
    rng = np.random.default_rng(8)
    layers = []
    for index in range(3):
        px = rng.integers(0, 256, size=(40, 48, 4), dtype=np.uint8)
        px[:, :, 3] = 255 if index == 0 else np.maximum(px[:, :, 3], 20)
        layers.append(Layer(pixels=px, name=f"L{index}"))
    doc = Document(size=Size(48, 40), kind=PixelKind.RGBA8, layers=layers)
    canvas.set_document(doc)
    compositor = canvas.compositor
    compositor.composite()
    timer = canvas._split_release_timer
    assert timer.isSingleShot() and not timer.isActive()

    assert commands.set_layer_field(doc, 1, "opacity", 0.5)
    canvas.invalidate(field_change=doc.layers[1])
    compositor.composite()
    assert compositor.split_cache_nbytes > 0
    assert timer.isActive()
    assert timer.interval() == canvas_widget_module.SPLIT_CACHE_IDLE_MS

    timer.timeout.emit()
    assert compositor.split_cache_nbytes == 0

    assert commands.set_layer_field(doc, 1, "opacity", 0.4)
    canvas.invalidate(field_change=doc.layers[1])
    compositor.composite()
    assert timer.isActive()
    canvas.set_document(None)
    assert not timer.isActive()


# ----------------------------------------------------------------------
# Display remap: a palette view drawn through the indices, never an edit
# ----------------------------------------------------------------------

#: Not 0, so a remap that confused the transparent index with 0 shows.
REMAP_TRANSPARENT = 5


def _remap_doc(kind=PixelKind.INDEX8, palette=None, size=Size(24, 18)) -> Document:
    """Two layers over a 256-entry palette whose transparent index is 5,
    with holes in the top layer so the stack really flattens."""
    rng = np.random.default_rng(12)
    if kind is PixelKind.RGBA8:
        layers = [
            Layer(pixels=rng.integers(0, 256, (size.h, size.w, 4), dtype=np.uint8))
        ]
        return Document(size=size, kind=kind, layers=layers)
    if palette is None:
        entries = rng.integers(0, 256, (256, 4), dtype=np.uint8)
        entries[:, 3] = 255
        entries[REMAP_TRANSPARENT] = (40, 80, 120, 0)
        palette = Palette(entries=entries, trns_length=256)
    bottom = rng.integers(0, 12, (size.h, size.w), dtype=np.uint8)
    top = rng.integers(0, 12, (size.h, size.w), dtype=np.uint8)
    top[::2, ::3] = REMAP_TRANSPARENT
    return Document(
        size=size,
        kind=kind,
        layers=[Layer(pixels=bottom), Layer(pixels=top)],
        palette=palette,
    )


def _as_displayed(doc: Document, remap) -> Document:
    """The oracle: `doc`'s own pixels over the palette the remap shows."""
    from daubed.core.palette_view import display_palette

    return Document(
        size=doc.size,
        kind=doc.kind,
        layers=[Layer(pixels=layer.pixels.copy()) for layer in doc.layers],
        palette=display_palette(doc.palette, remap),
    )


def _a_remap(seed=4) -> np.ndarray:
    """Random, plus an opaque index sent onto the transparent one and the
    transparent one sent onto an opaque index."""
    remap = np.random.default_rng(seed).integers(0, 256, 256, dtype=np.uint8)
    remap[2] = REMAP_TRANSPARENT
    remap[REMAP_TRANSPARENT] = 3
    return remap


def _paint_remapped(item, size: Size, scale: float = 1.0) -> np.ndarray:
    from PyQt5.QtWidgets import QStyleOptionGraphicsItem

    image = QImage(
        max(1, round(size.w * scale)),
        max(1, round(size.h * scale)),
        QImage.Format_ARGB32_Premultiplied,
    )
    image.fill(0)
    option = QStyleOptionGraphicsItem()
    option.exposedRect = QRectF(0.0, 0.0, float(size.w), float(size.h))
    painter = QPainter(image)
    painter.scale(scale, scale)
    item.paint(painter, option)
    painter.end()
    return _argb(image)


def _item(doc):
    from daubed.render.compositor import DocumentCompositor
    from daubed.ui.canvas_widget import CanvasItem

    return CanvasItem(DocumentCompositor(doc))


@pytest.mark.parametrize("scale", [1.0, 3.0, 0.5])
def test_a_remapped_canvas_draws_the_document_as_its_display_palette(qapp, scale):
    """At, above and below 1:1 (the minified path reduces a different
    image), the canvas under a remap is the same document drawn over the
    palette the remap shows, including the holes keeping their coverage."""
    doc = _remap_doc()
    remap = _a_remap()
    item = _item(doc)
    item.set_display_remap(remap)
    got = _paint_remapped(item, doc.size, scale)
    want = _paint_remapped(_item(_as_displayed(doc, remap)), doc.size, scale)
    np.testing.assert_array_equal(got, want)


def test_a_remapped_composite_keeps_each_original_indexs_coverage(qapp):
    """Straight at the gathered buffer: alpha is the flattened index's own,
    whatever index the remap sends it to."""
    from daubed.core.document import save_flatten

    doc = _remap_doc()
    item = _item(doc)
    item.set_display_remap(_a_remap())
    _image, covered, _stamp = item._display_composite(doc.rect)
    assert covered == doc.rect
    flat = save_flatten(doc)
    alpha = item._display_buffer.array >> 24
    np.testing.assert_array_equal(alpha, doc.palette.lut_straight[flat, 3])
    assert (flat == 2).any() and (flat == REMAP_TRANSPARENT).any()


def test_no_remap_and_the_identity_remap_draw_what_the_canvas_always_did(qapp):
    """Guard: with no remap the paint path is the old one, and the identity
    draws the same pixels through the new one."""
    from daubed.core.palette_view import IDENTITY

    doc = _remap_doc()
    item = _item(doc)
    before = _paint_remapped(item, doc.size, 2.0)
    item.set_display_remap(IDENTITY)
    np.testing.assert_array_equal(_paint_remapped(item, doc.size, 2.0), before)
    item.set_display_remap(None)
    np.testing.assert_array_equal(_paint_remapped(item, doc.size, 2.0), before)
    assert item._display_buffer is None, "clearing it frees the buffer"


def test_a_truecolour_document_draws_unchanged_under_a_remap(qapp):
    doc = _remap_doc(PixelKind.RGBA8)
    item = _item(doc)
    before = _paint_remapped(item, doc.size)
    item.set_display_remap(_a_remap())
    np.testing.assert_array_equal(_paint_remapped(item, doc.size), before)


def test_setting_a_remap_recomposites_nothing_and_records_nothing(canvas, qapp):
    """A view, not an edit: the compositor stays clean and its fingerprint
    and the document's revision, history and pixels do not move, on the
    first remap or on a change of it."""
    from daubed.render.compositor import document_fingerprint

    doc = _remap_doc()
    canvas.set_document(doc)
    render_to_image(canvas)
    compositor = canvas.compositor
    fingerprint = document_fingerprint(doc)
    revision = doc.revision
    history = len(doc.history.undo_items())
    pixels = [layer.pixels.copy() for layer in doc.layers]

    for remap in (_a_remap(1), _a_remap(2), None):
        canvas.set_display_remap(remap)
        assert compositor.dirty_rect is None
        render_to_image(canvas)
        assert compositor.fingerprint == fingerprint == document_fingerprint(doc)
    assert doc.revision == revision
    assert len(doc.history.undo_items()) == history
    for layer, before in zip(doc.layers, pixels):
        np.testing.assert_array_equal(layer.pixels, before)


def test_a_new_remap_regathers(qapp):
    """A new light row or cycle phase: the remap bytes are in the key."""
    doc = _remap_doc()
    item = _item(doc)
    item.set_display_remap(_a_remap(1))
    _paint_remapped(item, doc.size)
    item.set_display_remap(_a_remap(2))
    want = _paint_remapped(_item(_as_displayed(doc, _a_remap(2))), doc.size)
    np.testing.assert_array_equal(_paint_remapped(item, doc.size), want)


def test_an_acknowledged_stroke_reaches_the_remapped_canvas(qapp):
    doc = _remap_doc()
    item = _item(doc)
    remap = _a_remap()
    item.set_display_remap(remap)
    _paint_remapped(item, doc.size)
    layer = doc.layers[1]
    layer.pixels[4:7, 5:9] = 9
    layer.touch()
    item._compositor.invalidate(Rect(5, 4, 4, 3), accounts_for=layer)
    want = _paint_remapped(_item(_as_displayed(doc, remap)), doc.size)
    np.testing.assert_array_equal(_paint_remapped(item, doc.size), want)


def test_a_plain_invalidate_reaches_the_remapped_canvas(qapp):
    """A rect recomposited with no revision moved leaves the fingerprint
    alone, which is why the buffer keys on the compositor's serial."""
    doc = _remap_doc()
    item = _item(doc)
    remap = _a_remap()
    item.set_display_remap(remap)
    _paint_remapped(item, doc.size)
    doc.layers[1].pixels[4:7, 5:9] = 9
    item._compositor.invalidate(Rect(5, 4, 4, 3))
    want = _paint_remapped(_item(_as_displayed(doc, remap)), doc.size)
    np.testing.assert_array_equal(_paint_remapped(item, doc.size), want)


def test_a_repeat_paint_reuses_the_remapped_buffer(qapp):
    doc = _remap_doc()
    item = _item(doc)
    item.set_display_remap(_a_remap())
    _paint_remapped(item, doc.size)
    first = item._display_buffer
    key = item._display_key
    _paint_remapped(item, doc.size)
    assert item._display_buffer is first and item._display_key == key


def test_a_tiled_remapped_canvas_remaps_the_ghosts_too(canvas, qapp):
    doc = _remap_doc()
    remap = _a_remap()
    canvas.set_document(_as_displayed(doc, remap))
    tile_both(canvas)
    want = _argb(render_to_image(canvas))
    canvas.set_tiling_enabled(False)
    canvas.set_document(doc)
    canvas.set_tiling_enabled(True)
    canvas.set_display_remap(remap)
    got = _argb(render_to_image(canvas))
    np.testing.assert_array_equal(got, want)
    canvas.set_tiling_enabled(False)
    assert not np.array_equal(_argb(render_to_image(canvas)), got), "ghosts on screen"


def test_switching_documents_clears_the_remap(canvas):
    canvas.set_document(_remap_doc())
    canvas.set_display_remap(_a_remap())
    canvas.set_document(_remap_doc())
    assert canvas.display_remap is None


def test_a_floating_piece_is_drawn_through_the_remap(canvas):
    """The floating cache keys on the remap's bytes as well as the arrays:
    the same piece under a new light row or cycle phase is converted again."""
    from daubed.core.clipboard import PixelBlock
    from daubed.core.palette_view import display_lut

    doc = _remap_doc()
    canvas.set_document(doc)
    pixels = np.random.default_rng(5).integers(0, 12, (30, 40), dtype=np.uint8)
    block = PixelBlock(
        pixels=pixels, kind=PixelKind.INDEX8, origin=Point(3, 4), palette=doc.palette
    )
    window = Rect(2, 3, 20, 15)
    canvas.set_floating_block(block)
    canvas._item._floating_image(window, 1)
    for remap in (_a_remap(1), _a_remap(2)):
        canvas.set_display_remap(remap)
        canvas._item._floating_image(window, 1)
        covered = canvas._item._floating_source[3]
        np.testing.assert_array_equal(
            canvas._item._floating_buffer.array,
            display_lut(doc.palette, remap)[pixels[covered.slices()]],
        )


def test_an_indexed_preview_is_drawn_through_the_remap(canvas, qapp):
    """An open effect dialog must not show unlit colours beside a lit canvas:
    the remap's bytes are in the preview's key and its LUT."""
    from daubed.core.palette_view import display_lut
    from daubed.core.preview import previewed_indices

    doc = _remap_doc()
    canvas.set_document(doc)
    spec = _preview_spec(doc)
    canvas.set_preview(spec)
    render_to_image(canvas)
    for remap in (_a_remap(1), _a_remap(2)):
        canvas.set_display_remap(remap)
        qapp.processEvents()
        render_to_image(canvas)
        rect, step, _frame = canvas._item._preview_buffer_window
        indices, palette = previewed_indices(doc, spec, rect, step=step)
        np.testing.assert_array_equal(
            canvas._item._preview_buffer.array, display_lut(palette, remap)[indices]
        )


@pytest.mark.parametrize("steps_in", [0, 2])
def test_a_remapped_canvas_larger_than_the_view_gathers_only_its_window(
    canvas, qapp, steps_in
):
    """At or above 1:1 on a document larger than the viewport, the gather is
    the exposed window, blitted at its own offset: the same pixels as the
    oracle, from a buffer smaller than the document."""
    doc = _remap_doc(size=Size(800, 600))
    remap = _a_remap()

    def show(document):
        canvas.set_document(document)
        canvas._ladder.set_index(ACTUAL_SIZE_INDEX + steps_in)
        canvas._apply_scale()
        canvas.centerOn(430.0, 270.0)
        qapp.processEvents()

    show(_as_displayed(doc, remap))
    want = _argb(render_to_image(canvas))
    show(doc)
    canvas.set_display_remap(remap)
    got = _argb(render_to_image(canvas))
    np.testing.assert_array_equal(got, want)
    covered = canvas._item._display_key[3]
    assert covered != doc.rect and covered.x > 0 and covered.y > 0


def test_a_window_inside_the_cached_one_reuses_its_buffer(qapp):
    doc = _remap_doc()
    item = _item(doc)
    item.set_display_remap(_a_remap())
    item._display_composite(doc.rect)
    first = item._display_buffer
    _image, covered, _stamp = item._display_composite(Rect(3, 2, 10, 8))
    assert item._display_buffer is first and covered == doc.rect


# ----------------------------------------------------------------------
# Pixel aspect: drawing rows
# ----------------------------------------------------------------------

#: The four cell colours of `_aspect_checker`: even columns alternate A and C
#: down, odd columns B and D, so neighbours differ along both axes.
ASPECT_A, ASPECT_B, ASPECT_C, ASPECT_D = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
)
ASPECT_TRANSPARENT = 5


def _aspect_checker(w=160, h=120) -> Document:
    """An opaque four-colour checker, one image pixel per cell, over a
    palette whose transparent index is 5 rather than 0."""
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    for index, colour in enumerate((ASPECT_A, ASPECT_B, ASPECT_C, ASPECT_D)):
        entries[index, :3] = colour
    entries[ASPECT_TRANSPARENT] = (10, 20, 30, 0)
    palette = Palette(entries=entries, trns_length=256)
    xs = np.arange(w, dtype=np.uint8) % 2
    ys = (np.arange(h, dtype=np.uint8) % 2) * 2
    pixels = (ys[:, None] + xs[None, :]).astype(np.uint8)
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ascontiguousarray(pixels))],
        palette=palette,
    )


def _rgb_planes(words: np.ndarray) -> np.ndarray:
    """`(h, w, 3)` int channels from 0xAARRGGBB words."""
    return np.stack(
        [(words >> 16) & 0xFF, (words >> 8) & 0xFF, words & 0xFF], axis=-1
    ).astype(np.int32)


def _show_tall(
    canvas, qapp, scale, mode="auto", doc=None, centre=(80.0, 60.0), aspect=PIXEL_ASPECT_TALL
):
    doc = _aspect_checker() if doc is None else doc
    canvas.set_document(doc)
    canvas.set_zoom_interpolation(mode)
    _at_scale(canvas, scale, aspect)
    canvas.centerOn(*centre)
    qapp.processEvents()
    return doc


def _show_wide(canvas, qapp, scale, mode="auto", doc=None, centre=(80.0, 60.0)):
    return _show_tall(canvas, qapp, scale, mode, doc, centre, aspect=PIXEL_ASPECT_WIDE)


def _on_a_column_segment(rgb: np.ndarray) -> np.ndarray:
    """Per pixel: on the A-C blend (an even column) or the B-D blend (an odd
    one), within rounding. A mix across a column join is on neither."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    t = SHARP_ROWS_TOLERANCE
    on_ac = (np.abs(g) <= t) & (np.abs(r + b - 255) <= BLEND_SUM_TOLERANCE)
    on_bd = (np.abs(g - 255) <= t) & (np.abs(b) <= t)
    return on_ac | on_bd


def _on_a_row_segment(rgb: np.ndarray) -> np.ndarray:
    """Per pixel: on the A-B blend (an even row) or the C-D blend (an odd
    one), within rounding. A mix across a row join is on neither."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    t = SHARP_ROWS_TOLERANCE
    on_ab = (np.abs(b) <= t) & (np.abs(r + g - 255) <= BLEND_SUM_TOLERANCE)
    on_cd = (np.abs(r - g) <= 2 * t) & (np.abs(r + b - 255) <= BLEND_SUM_TOLERANCE)
    return on_ab | on_cd


def _pure(rgb: np.ndarray, tolerance: int = 0) -> np.ndarray:
    """Per pixel: one of the four cell colours, within `tolerance` levels."""
    pure = np.zeros(rgb.shape[:2], dtype=bool)
    for colour in (ASPECT_A, ASPECT_B, ASPECT_C, ASPECT_D):
        pure |= (np.abs(rgb - np.array(colour)) <= tolerance).all(axis=-1)
    return pure


#: Qt's bilinear path, while it shrinks rows, weighs the next column by 1/256
#: at each column join (measured), so a sharp-rows pixel can be a level off.
SHARP_ROWS_TOLERANCE = 1

#: A blended join row's two channels are each rounded down by Qt's 8-bit
#: weights, on top of that level: measured 252 for 255 across r + b, so the
#: sum of two blended channels gets three levels where one channel gets one.
BLEND_SUM_TOLERANCE = 3


def _image_window(canvas, dpr, doc):
    """Device rows and columns the image covers, inset by one each side."""
    top_left = canvas.mapFromScene(QPointF(0.0, 0.0))
    bottom_right = canvas.mapFromScene(QPointF(float(doc.size.w), float(doc.size.h)))
    height = int(canvas.viewport().height() * dpr)
    width = int(canvas.viewport().width() * dpr)
    y0 = max(0, int(top_left.y() * dpr) + 1)
    y1 = min(height, int(bottom_right.y() * dpr) - 1)
    x0 = max(0, int(top_left.x() * dpr) + 1)
    x1 = min(width, int(bottom_right.x() * dpr) - 1)
    return slice(y0, y1), slice(x0, x1)


def _column_runs(pure_column, rgb_column):
    """`(kind, colour, length)` runs down one device column: "pure" with the
    cell colour it is nearest, or "blend"."""
    cells = np.array([ASPECT_A, ASPECT_B, ASPECT_C, ASPECT_D])
    runs = []
    for is_pure, colour in zip(pure_column, rgb_column):
        kind = "pure" if is_pure else "blend"
        key = int(np.abs(cells - colour).sum(axis=1).argmin()) if is_pure else None
        if runs and runs[-1][0] == kind and runs[-1][1] == key:
            runs[-1][2] += 1
        else:
            runs.append([kind, key, 1])
    return runs


def _assert_rows_are_sharp(rgb, columns, tolerance=0):
    """Every image row shows at least one device row of its own colour, and
    each join holds at most one blended device row."""
    pure = _pure(rgb, tolerance)
    for x in columns:
        runs = _column_runs(pure[:, x], rgb[:, x])
        for kind, _colour, length in runs:
            if kind == "blend":
                assert length <= 1, (x, runs[:8], rgb[:8, x].tolist())
        pures = [colour for kind, colour, _length in runs if kind == "pure"]
        assert all(a != b for a, b in zip(pures, pures[1:])), (x, runs)


@pytest.mark.parametrize("dpr", [1.0, 2.0])
def test_sharp_rows_never_mix_the_two_colours_of_one_row(canvas, qapp, dpr):
    doc = _show_tall(canvas, qapp, 4.0)
    rgb = _rgb_planes(_argb(render_to_image(canvas, dpr)))
    rows, cols = _image_window(canvas, dpr, doc)
    window = rgb[rows, cols]
    assert window.size
    bad = ~_on_a_column_segment(window)
    assert not bad.any(), window[bad][:5]
    # Something did blend, or this is the Nearest path by accident.
    assert (~_pure(window, SHARP_ROWS_TOLERANCE)).any()


@pytest.mark.parametrize("scale", [3.0, 4.0])
def test_sharp_rows_blend_at_most_one_device_row_per_join(canvas, qapp, scale):
    doc = _show_tall(canvas, qapp, scale)
    rgb = _rgb_planes(_argb(render_to_image(canvas)))
    rows, cols = _image_window(canvas, 1.0, doc)
    window = rgb[rows, cols]
    _assert_rows_are_sharp(window, range(window.shape[1]), SHARP_ROWS_TOLERANCE)


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_below_three_device_rows_auto_draws_the_hard_rows_nearest_does(canvas, qapp, scale):
    doc = _show_tall(canvas, qapp, scale, mode="nearest")
    nearest = _argb(render_to_image(canvas))
    _show_tall(canvas, qapp, scale, mode="auto")
    auto = _argb(render_to_image(canvas))
    assert auto.tobytes() == nearest.tobytes()
    rgb = _rgb_planes(auto)
    rows, cols = _image_window(canvas, 1.0, doc)
    window = rgb[rows, cols]
    assert _pure(window).all()
    _assert_rows_are_sharp(window, range(0, window.shape[1], 5))


def test_whole_device_rows_take_the_plain_blit(canvas, qapp):
    """5x tall is 6 device rows per image row: nothing to blend."""
    _show_tall(canvas, qapp, 5.0, mode="nearest")
    nearest = _argb(render_to_image(canvas))
    _show_tall(canvas, qapp, 5.0, mode="auto")
    assert _argb(render_to_image(canvas)).tobytes() == nearest.tobytes()


def test_nearest_draws_only_source_colours(canvas, qapp):
    doc = _show_tall(canvas, qapp, 4.0, mode="nearest")
    rgb = _rgb_planes(_argb(render_to_image(canvas)))
    rows, cols = _image_window(canvas, 1.0, doc)
    assert _pure(rgb[rows, cols]).all()


def _straddling_scroll(canvas) -> None:
    """Scroll so the viewport's top device row straddles a row join: join
    `k` is at device `4.8 * k`, so a top at `4.8 * k - 0.5` rounded down is
    the device row holding it."""
    vbar = canvas.verticalScrollBar()
    top = canvas.mapToScene(QPoint(0, 0)).y()
    k = math.ceil(top) + 2
    vbar.setValue(vbar.value() + math.floor(k * 4.8) - math.floor(top * 4.8))


@pytest.mark.parametrize("remapped", [False, True])
def test_sharp_rows_hold_still_under_a_pan(canvas, qapp, remapped):
    _show_tall(canvas, qapp, 4.0)
    if remapped:
        remap = np.arange(256, dtype=np.uint8)
        remap[0], remap[3] = 3, 0
        canvas.set_display_remap(remap)
    _straddling_scroll(canvas)
    qapp.processEvents()
    first = _argb(render_to_image(canvas))
    vbar = canvas.verticalScrollBar()
    vbar.setValue(vbar.value() + 3)
    qapp.processEvents()
    second = _argb(render_to_image(canvas))
    # Device row y of the second render is row y + 3 of the first.
    np.testing.assert_array_equal(second[:-3], first[3:])
    if remapped:
        covered = canvas._item._display_key[3]
        assert covered != canvas.document.rect


def test_fractional_columns_blend_at_most_one_device_column_per_join(canvas, qapp):
    """At a devicePixelRatio of 1.25 a 3x column is 3.75 device pixels wide.
    The columns are enlarged by whole numbers too, so, like the rows, each
    image column keeps device columns of its own colour and only the one
    device column straddling a join is blended."""
    doc = _show_tall(canvas, qapp, 3.0)
    rgb = _rgb_planes(_argb(render_to_image(canvas, 1.25)))
    rows, cols = _image_window(canvas, 1.25, doc)
    window = rgb[rows, cols]
    # Along each device row inside an image row; a row-join row is blended
    # throughout and says nothing about the columns.
    inside = [y for y in range(window.shape[0]) if _pure(window[y : y + 1], 1).any()]
    assert len(inside) > window.shape[0] // 2
    _assert_rows_are_sharp(window.transpose(1, 0, 2), inside, SHARP_ROWS_TOLERANCE)


@pytest.mark.parametrize("start", range(4))
def test_resampled_columns_hold_still_under_a_pan(canvas, qapp, start):
    """At a devicePixelRatio of 1.25 a 3x column is 3.75 device pixels, so
    the columns are enlarged by whole numbers and shrunk on screen like the
    rows. A pan of 4 logical pixels is exactly 5 device pixels, so every
    device column the two renders share must agree, from several starting
    phases of the viewport edge against the columns."""
    _show_tall(canvas, qapp, 3.0)
    hbar = canvas.horizontalScrollBar()
    hbar.setValue(hbar.value() + start)
    qapp.processEvents()
    first = _argb(render_to_image(canvas, 1.25))
    hbar.setValue(hbar.value() + 4)
    qapp.processEvents()
    second = _argb(render_to_image(canvas, 1.25))
    np.testing.assert_array_equal(second[:, :-5], first[:, 5:])


@pytest.mark.parametrize(
    "scale, dpr, size", [(32.0, 1.0, (320, 200)), (3.0, 1.25, (800, 500))]
)
def test_sharp_rows_enlarge_only_what_is_on_screen(canvas, qapp, monkeypatch, scale, dpr, size):
    """At 32x a 320x200 composite enlarged whole is over 70 million pixels;
    cut to the viewport first it is about its device area.

    "About" is at most 4/3 of it: rows are enlarged by `ceil` of their device
    height, at most 4 for 3.6 (10/9), and columns by `ceil` of their device
    width, which is at least 2.5 wherever sharp rows run (rows of 3 at a 1.2
    aspect), so at most 3 for 2.5 (6/5); 10/9 times 6/5 is 4/3. The second
    case is the fractional one across, 3.75 device columns at dpr 1.25."""
    canvas.resize(
        1600 + canvas.verticalScrollBar().sizeHint().width(),
        1200 + canvas.horizontalScrollBar().sizeHint().height(),
    )
    qapp.processEvents()
    w, h = size
    _show_tall(canvas, qapp, scale, doc=_aspect_checker(w, h), centre=(w / 2, h / 2))
    largest = []
    real_scaled, real_copy = QImage.scaled, QImage.copy

    def scaled(self, *args):
        out = real_scaled(self, *args)
        largest.append(out.width() * out.height())
        return out

    def copy(self, *args):
        out = real_copy(self, *args)
        largest.append(out.width() * out.height())
        return out

    monkeypatch.setattr(QImage, "scaled", scaled)
    monkeypatch.setattr(QImage, "copy", copy)
    # A paint the show already ran would otherwise be reused, not rebuilt.
    canvas._item._sharp_rows_cache = {}
    render_to_image(canvas, dpr)
    monkeypatch.undo()
    assert largest, "the sharp rows path did not run"
    assert max(largest) <= (1600 * dpr) * (1200 * dpr) * 4 / 3


def _count_scaled(monkeypatch) -> list:
    calls = []
    real = QImage.scaled

    def scaled(self, *args):
        calls.append(args)
        return real(self, *args)

    monkeypatch.setattr(QImage, "scaled", scaled)
    return calls


@pytest.mark.parametrize("remapped", [False, True])
def test_a_repaint_with_nothing_changed_reuses_the_enlargement(
    canvas, qapp, monkeypatch, remapped
):
    _show_tall(canvas, qapp, 4.0)
    if remapped:
        canvas.set_display_remap(np.arange(256, dtype=np.uint8))
    first = _argb(render_to_image(canvas))
    calls = _count_scaled(monkeypatch)
    second = _argb(render_to_image(canvas))
    assert calls == []
    assert second.tobytes() == first.tobytes()


def test_turning_the_tall_view_off_lets_the_kept_enlargement_go(canvas, qapp):
    _show_tall(canvas, qapp, 4.0)
    render_to_image(canvas)
    assert canvas._item._sharp_rows_cache
    canvas.set_pixel_aspect(PIXEL_ASPECT_SQUARE)
    assert canvas._item._sharp_rows_cache == {}


def test_a_plain_composite_paint_lets_the_kept_enlargement_go(canvas, qapp):
    """Still tall, but at a zoom whose rows are whole: the composite takes the
    plain path, so the last enlargement would never be reused."""
    _show_tall(canvas, qapp, 4.0)
    render_to_image(canvas)
    assert canvas._item._sharp_rows_cache
    canvas._ladder.set_index(ZOOM_STEPS.index(5.0))
    canvas._apply_scale()
    render_to_image(canvas)
    assert canvas._item._sharp_rows_cache == {}


@pytest.mark.parametrize("remapped", [False, True])
def test_an_edit_after_a_paint_shows_through_the_kept_enlargement(canvas, qapp, remapped):
    """The kept enlargement is keyed on what the pixels are, so a stroke's
    pixels show on the next paint rather than the cached ones."""
    doc = _show_tall(canvas, qapp, 4.0)
    if remapped:
        canvas.set_display_remap(np.arange(256, dtype=np.uint8))
    render_to_image(canvas)
    layer = doc.layers[0]
    layer.pixels[58:62, 78:82] = 3
    layer.touch()
    canvas.invalidate(Rect(78, 58, 4, 4), layer)
    qapp.processEvents()
    got = _argb(render_to_image(canvas))
    canvas._item._sharp_rows_cache = {}
    want = _argb(render_to_image(canvas))
    assert got.tobytes() == want.tobytes()
    centre = canvas.mapFromScene(QPointF(80.0, 60.0))
    assert _rgb_planes(got)[centre.y(), centre.x()].tolist() == list(ASPECT_D)


class _RecordingPainter:
    """Stands in for a QPainter at `_blit`: records the hint and each draw."""

    def __init__(self, scale: float, dpr: float) -> None:
        from PyQt5.QtGui import QTransform

        self._device = QTransform.fromScale(scale * dpr, scale * dpr)
        self.hint = None
        self.draws = []

    def deviceTransform(self):  # noqa: N802 - Qt's name
        return self._device

    def setRenderHint(self, hint, on=True):  # noqa: N802 - Qt's name
        if hint == QPainter.SmoothPixmapTransform:
            self.hint = bool(on)

    def drawImage(self, dest, image, source):  # noqa: N802 - Qt's name
        self.draws.append((QRectF(dest), self.hint))


@pytest.mark.parametrize(
    "scale, dpr, mode",
    [
        (scale, 1.0, mode)
        for scale in (1.0, 4.0, 1.5)
        for mode in ("auto", "nearest", "smooth")
    ]
    + [(3.0, 1.25, "auto")],
)
def test_the_square_view_is_one_plain_draw_per_origin(qapp, monkeypatch, scale, dpr, mode):
    doc = _aspect_checker(16, 12)
    item = _item(doc)
    item.set_zoom_interpolation(mode)
    smooth = item._wants_smooth(scale)
    calls = []
    monkeypatch.setattr(QImage, "scaled", lambda self, *a: calls.append(a))
    painter = _RecordingPainter(scale, dpr)
    image = QImage(16, 12, QImage.Format_ARGB32_Premultiplied)
    rect = QRectF(0.0, 0.0, 16.0, 12.0)
    origins = [(0, 0), (16, 0), (0, 12)]
    item._blit(painter, image, rect, rect, origins, QRectF(-50, -50, 200, 200), smooth)
    assert [dest for dest, _hint in painter.draws] == [
        rect.translated(x, y) for x, y in origins
    ]
    assert all(hint == smooth for _dest, hint in painter.draws)
    assert calls == []


def test_the_pixel_grid_lines_sit_on_the_joins(canvas, qapp):
    doc = _show_tall(canvas, qapp, 4.0)
    canvas.set_grid_enabled(False)
    qapp.processEvents()
    plain = _rgb_planes(_argb(render_to_image(canvas)))
    canvas.set_grid_enabled(True)
    qapp.processEvents()
    ruled = _rgb_planes(_argb(render_to_image(canvas)))
    rows, cols = _image_window(canvas, 1.0, doc)
    # A column through the middle of an image column, clear of the vertical lines.
    left = canvas.mapFromScene(QPointF(41.0, 0.0)).x()
    x = left + 2
    pure = _pure(plain, SHARP_ROWS_TOLERANCE)
    changed = [
        y for y in range(rows.start, rows.stop) if (plain[y, x] != ruled[y, x]).any()
    ]
    assert changed
    for y in changed:
        # A blended row, or the first device row of the next image row.
        joins = (not pure[y, x]) or (plain[y - 1, x] != plain[y, x]).any()
        assert joins, (y, plain[y - 2 : y + 2, x].tolist())


# ----------------------------------------------------------------------
# Pixel aspect: drawing wide pixels' columns
# ----------------------------------------------------------------------


def test_below_three_device_columns_auto_draws_the_hard_columns_nearest_does(canvas, qapp):
    """100% at 3/5 is 1.67 device columns per image column: a pin, since under
    the threshold both the long-side gate and a rows-only one draw hard."""
    doc = _show_wide(canvas, qapp, 1.0, mode="nearest")
    nearest = _argb(render_to_image(canvas))
    _show_wide(canvas, qapp, 1.0, mode="auto")
    auto = _argb(render_to_image(canvas))
    assert auto.tobytes() == nearest.tobytes()
    rgb = _rgb_planes(auto)
    rows, cols = _image_window(canvas, 1.0, doc)
    window = rgb[rows, cols]
    assert _pure(window).all()
    # Along device rows: every image column shows a device column of its own.
    _assert_rows_are_sharp(window.transpose(1, 0, 2), range(0, window.shape[0], 3))


def test_whole_device_columns_take_the_plain_blit(canvas, qapp):
    """300% at 3/5 is 5 device columns per image column: nothing to blend."""
    _show_wide(canvas, qapp, 3.0, mode="nearest")
    nearest = _argb(render_to_image(canvas))
    _show_wide(canvas, qapp, 3.0, mode="auto")
    assert _argb(render_to_image(canvas)).tobytes() == nearest.tobytes()


@pytest.mark.parametrize("dpr", [1.0, 2.0])
def test_sharp_columns_blend_only_the_device_column_at_each_join(canvas, qapp, dpr):
    """400% at 3/5 is 6.67 device columns per image column (13.33 at dpr 2)
    and 4 whole device rows."""
    doc = _show_wide(canvas, qapp, 4.0)
    rgb = _rgb_planes(_argb(render_to_image(canvas, dpr)))
    rows, cols = _image_window(canvas, dpr, doc)
    window = rgb[rows, cols]
    assert window.size
    # No device pixel mixes the two colours of one image column.
    bad = ~_on_a_row_segment(window)
    assert not bad.any(), window[bad][:5]
    # Along every device row: at most one blended device column per join, and
    # every image column keeps a pure one.
    _assert_rows_are_sharp(
        window.transpose(1, 0, 2), range(window.shape[0]), SHARP_ROWS_TOLERANCE
    )
    # Something did blend, or this is the Nearest path by accident.
    assert (~_pure(window, SHARP_ROWS_TOLERANCE)).any()


@pytest.mark.parametrize("aspect", [Fraction(3), Fraction(1, 3)])
def test_a_short_side_under_two_and_a_half_device_pixels_takes_the_plain_blit(
    canvas, qapp, aspect
):
    """100% at dpr 1.25 and 3 (or 1/3): the long side is 3.75 device pixels,
    enough for sharp rows, but the short side is 1.25, which enlarging to 2
    and shrinking would blend across whole image pixels. Auto draws Nearest."""
    _show_tall(canvas, qapp, 1.0, mode="nearest", aspect=aspect)
    nearest = _argb(render_to_image(canvas, 1.25))
    _show_tall(canvas, qapp, 1.0, mode="auto", aspect=aspect)
    assert _argb(render_to_image(canvas, 1.25)).tobytes() == nearest.tobytes()


def test_a_pencil_press_lands_in_the_column_drawn_under_it(canvas):
    """The hand-computed position: at 400% and 3/5 image column 7 is device
    columns 47 to 53 right of the image's left edge, and the same 50 columns
    at 400% square is inside column 12."""
    from daubed.tools.base import ToolContext
    from daubed.tools.pencil import PencilTool

    landed = {}
    for aspect in (PIXEL_ASPECT_WIDE, PIXEL_ASPECT_SQUARE):
        doc = make_doc(w=64, h=48)
        canvas.set_document(doc)
        canvas.set_context_factory(lambda doc=doc: ToolContext(document=doc, palette_index=2))
        tool = PencilTool()
        canvas.set_tool(tool)
        assert tool.option("size") == 1
        _at_scale(canvas, 4.0, aspect)
        canvas.centerOn(32.0, 24.0)
        # With no anchor indent, scene (0, 0) sits at minus the scroll values.
        left = -canvas.horizontalScrollBar().value()
        top = -canvas.verticalScrollBar().value()
        pos = QPoint(left + 50, top + 4 * 10 + 2)
        send_mouse(canvas, QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
        send_mouse(canvas, QEvent.MouseButtonRelease, pos, Qt.LeftButton)
        changed = np.argwhere(doc.layers[0].pixels == 2)
        assert len(changed) == 1, changed
        landed[aspect] = tuple(int(v) for v in changed[0])
    assert landed[PIXEL_ASPECT_WIDE] == (10, 7)
    assert landed[PIXEL_ASPECT_SQUARE] == (10, 12)


def test_the_pixel_grid_lines_sit_on_the_column_joins(canvas, qapp):
    doc = _show_wide(canvas, qapp, 4.0)
    canvas.set_grid_enabled(False)
    qapp.processEvents()
    plain = _rgb_planes(_argb(render_to_image(canvas)))
    canvas.set_grid_enabled(True)
    qapp.processEvents()
    ruled = _rgb_planes(_argb(render_to_image(canvas)))
    rows, cols = _image_window(canvas, 1.0, doc)
    # A device row through the middle of an image row, clear of the horizontal lines.
    top = canvas.mapFromScene(QPointF(0.0, 41.0)).y()
    y = top + 2
    pure = _pure(plain, SHARP_ROWS_TOLERANCE)
    changed = [
        x for x in range(cols.start, cols.stop) if (plain[y, x] != ruled[y, x]).any()
    ]
    assert changed
    for x in changed:
        # A blended column, or the first device column of the next image column.
        joins = (not pure[y, x]) or (plain[y, x - 1] != plain[y, x]).any()
        assert joins, (x, plain[y, x - 2 : x + 2].tolist())
