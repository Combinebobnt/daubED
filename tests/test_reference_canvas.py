"""The reference image on the canvas: under or over the document, paint only."""

import numpy as np
import pytest
from PyQt5.QtCore import QPointF
from PyQt5.QtGui import QImage

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.reference import ReferencePlacement, ReferenceSize
from daubed.render.viewport import ZOOM_STEPS
from daubed.ui.canvas_widget import CanvasReference, CanvasWidget
from tests.test_canvas_widget import render_to_image

GREEN = (0, 200, 0)
RED = (200, 20, 20)


def _indexed_half_transparent(side: int) -> Document:
    """Left half the transparent index (5, not 0), right half opaque red."""
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0] = (*RED, 255)
    entries[5] = (0, 0, 0, 0)
    pixels = np.full((side, side), 5, dtype=np.uint8)
    pixels[:, side // 2:] = 0
    return Document(Size(side, side), PixelKind.INDEX8, [Layer(pixels, "Sprite")],
                    palette=Palette(entries=entries, trns_length=6))


def _green_reference() -> tuple[QImage, np.ndarray]:
    buffer = np.zeros((16, 16, 4), dtype=np.uint8)
    buffer[...] = (*GREEN, 255)
    image = QImage(buffer.data, 16, 16, 64, QImage.Format_RGBA8888)
    return image, buffer


@pytest.fixture
def canvas(qapp):
    widget = CanvasWidget()
    widget.resize(400, 300)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.hide()
    widget.deleteLater()


def _show(canvas, qapp, doc, scale):
    canvas.set_document(doc)
    canvas.set_zoom_index(ZOOM_STEPS.index(scale))
    canvas.center_on_image()
    qapp.processEvents()


def _rgb_at(canvas, qapp, x: float, y: float) -> tuple[int, int, int]:
    qapp.processEvents()
    image = render_to_image(canvas)
    point = canvas.mapFromScene(QPointF(x, y))
    colour = image.pixelColor(point.x(), point.y())
    return colour.red(), colour.green(), colour.blue()


def _reference(image, placement, opacity=1.0):
    return CanvasReference(image, placement, opacity, ReferenceSize.FIT)


@pytest.mark.parametrize("scale,side", [(4.0, 8), (0.5, 160)])
def test_under_shows_through_transparent_pixels_only(canvas, qapp, scale, side):
    _show(canvas, qapp, _indexed_half_transparent(side), scale)
    image, _buffer = _green_reference()
    canvas.set_reference(_reference(image, ReferencePlacement.UNDER))
    quarter = side / 4
    assert _rgb_at(canvas, qapp, quarter, side / 2) == GREEN
    assert _rgb_at(canvas, qapp, 3 * quarter, side / 2) == RED


def test_over_covers_an_opaque_pixel(canvas, qapp):
    _show(canvas, qapp, _indexed_half_transparent(8), 4.0)
    image, _buffer = _green_reference()
    canvas.set_reference(_reference(image, ReferencePlacement.OVER))
    assert _rgb_at(canvas, qapp, 6.5, 4.5) == GREEN


def test_under_is_clipped_to_the_document(canvas, qapp):
    _show(canvas, qapp, _indexed_half_transparent(8), 4.0)
    before = render_to_image(canvas)
    image, _buffer = _green_reference()
    canvas.set_reference(CanvasReference(
        image, ReferencePlacement.UNDER, 1.0, ReferenceSize.ACTUAL, (-4.0, -4.0)))
    point = canvas.mapFromScene(QPointF(-1.5, -1.5))
    after = render_to_image(canvas)
    assert after.pixel(point) == before.pixel(point)


@pytest.mark.parametrize("reference_args", [
    (ReferencePlacement.OFF, 1.0),
    (ReferencePlacement.UNDER, 0.0),
    (ReferencePlacement.OVER, 0.0),
])
def test_off_and_opacity_zero_render_as_no_reference(canvas, qapp, reference_args):
    _show(canvas, qapp, _indexed_half_transparent(8), 4.0)
    qapp.processEvents()
    plain = render_to_image(canvas)
    image, _buffer = _green_reference()
    canvas.set_reference(_reference(image, *reference_args))
    qapp.processEvents()
    assert render_to_image(canvas) == plain


def test_fit_follows_a_document_of_another_size(canvas, qapp):
    image, _buffer = _green_reference()
    canvas.set_reference(_reference(image, ReferencePlacement.UNDER))
    _show(canvas, qapp, _indexed_half_transparent(8), 4.0)
    assert _rgb_at(canvas, qapp, 0.5, 0.5) == GREEN
    _show(canvas, qapp, _indexed_half_transparent(16), 4.0)
    assert _rgb_at(canvas, qapp, 0.5, 15.5) == GREEN
