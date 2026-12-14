"""Cut, Copy and Paste under a feathered selection, through the window.

The model half is `test_feather_clipboard_move.py`; this file checks the
window wires it through, and that the system clipboard receives the soft
edge. Truecolour documents only, because `Document.validate` rejects
coverage on an indexed one.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PyQt5.QtGui import QImage

from daubed.core.clipboard import PixelBlock
from daubed.core.geometry import Point
from daubed.core.history import commands
from daubed.core.layer import PixelKind
from daubed.core.selection import Selection
from daubed.core.selection_json import mask_to_polygon_json, polygon_json_to_mask
from daubed.io import png_doc
from daubed.ui.main_window import block_to_image
from tests.test_feather_clipboard_move import (
    FEATHER,
    SIZE,
    assert_lerped,
    feather_coverage,
    feathered_selection,
    make_doc,
)


@pytest.fixture
def truecolour_png(tmp_path):
    path = tmp_path / "truecolour.png"
    png_doc.save(make_doc(), path)
    return path


def _alphas(image: QImage) -> np.ndarray:
    rgba = image.convertToFormat(QImage.Format_RGBA8888)
    out = np.empty((rgba.height(), rgba.width()), dtype=np.uint8)
    for y in range(rgba.height()):
        for x in range(rgba.width()):
            out[y, x] = rgba.pixelColor(x, y).alpha()
    return out


def test_a_feathered_copy_reaches_the_system_clipboard_with_scaled_alpha(qapp):
    """Exporting the unscaled pixels turns this red."""
    coverage = feather_coverage()
    pixels = np.zeros((FEATHER.h, FEATHER.w, 4), dtype=np.uint8)
    pixels[..., :3] = (40, 160, 90)
    pixels[..., 3] = 255
    pixels[0, :, 3] = 200
    block = PixelBlock(
        pixels=pixels,
        kind=PixelKind.RGBA8,
        origin=Point(0, 0),
        mask=coverage > 0,
        coverage=coverage,
    )

    alphas = _alphas(block_to_image(block))

    expected = np.rint(pixels[..., 3] * (coverage / 255.0))
    np.testing.assert_allclose(alphas, expected, atol=1.0)
    assert (alphas[coverage < 255] < 255).all()


def test_a_hard_copy_still_exports_its_own_alpha(qapp):
    pixels = np.full((3, 4, 4), 255, dtype=np.uint8)
    pixels[1, 2, 3] = 90
    block = PixelBlock(pixels=pixels, kind=PixelKind.RGBA8, origin=Point(0, 0))
    np.testing.assert_array_equal(_alphas(block_to_image(block)), pixels[..., 3])


def test_cut_then_paste_under_a_feather_blends_both_ways(window, truecolour_png):
    window.load_path(truecolour_png)
    document = window.document
    assert commands.set_selection(document, feathered_selection())
    window._after_selection_change()
    before = document.layers[0].pixels.copy()
    coverage = feather_coverage()

    assert window.cut() is True

    cut = document.layers[0].pixels.copy()
    region = FEATHER.slices()
    expected = np.rint(before[region][..., 3] * (1.0 - coverage / 255.0))
    np.testing.assert_allclose(cut[region][..., 3], expected, atol=1.0)
    held = window._clipboard.block
    assert held is not None
    np.testing.assert_array_equal(held.coverage, coverage)

    assert window.paste() is True
    # The native copy returns to its source, retaining the feather's coverage.
    assert window.canvas.floating_block.origin == FEATHER.top_left
    window.canvas.commit_tool()

    after = document.layers[0].pixels
    assert_lerped(after[region], cut[region], before[region], coverage)
    assert document.selection is not None
    assert document.selection.bounds == FEATHER
    np.testing.assert_array_equal(document.selection.coverage, coverage)

    window.undo()
    window.undo()
    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_copy_selection_of_a_feather_carries_its_half_shape(
    window, truecolour_png, qapp
):
    """The polygon list cannot carry a feather, so the shape is the 50% one
    the ants trace. Feeding `coverage > 0` turns this red."""
    window.load_path(truecolour_png)
    assert commands.set_selection(window.document, feathered_selection())
    half = feather_coverage() >= 128
    assert not half.all(), "the fixture's tail must lie outside its 50% shape"

    assert window.copy_selection() is True

    data = json.loads(qapp.clipboard().text())
    assert data == mask_to_polygon_json(half, FEATHER)
    bounds, mask = polygon_json_to_mask(data, SIZE)
    assert Selection.from_mask(bounds, mask) == Selection.from_mask(FEATHER, half)
