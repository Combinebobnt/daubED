"""The status bar's colour swatch.

**The test that decides the design is `a=0` against `a=255`.** Painting the
stored RGB flat would render those two identically, and a swatch that shows
the colour of a fully transparent pixel as a solid block is worse than no
swatch: the numeric readout beside it is already honest, so the picture would
be the only thing lying.
"""

from __future__ import annotations

import pytest
from PyQt5.QtGui import QImage

from daubed.ui.canvas_widget import CHECKER_SIZE
from daubed.ui.colour_swatch import SWATCH_SIZE, ColourSwatch

#: Two interior points one checker cell apart, so a bare checkerboard shows a
#: different colour at each and a solid fill shows the same at both. Kept off
#: the border, which is painted on the swatch's outermost ring.
#:
#: Derived from `CHECKER_SIZE` rather than from `checker_pixmap()`, which
#: cannot be called at import time: it builds a QPixmap, and there is no
#: QApplication yet while this module is being collected.
LIGHT_CELL = (3, 3)
DARK_CELL = (3 + CHECKER_SIZE, 3)


@pytest.fixture
def swatch(qapp):
    widget = ColourSwatch()
    yield widget
    widget.deleteLater()


def rendered(widget) -> QImage:
    image = QImage(widget.size(), QImage.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


def pixel(image, point):
    return image.pixel(*point)


def test_a_transparent_colour_and_an_opaque_one_do_not_look_the_same(swatch):
    """The whole reason this widget composites rather than fills."""
    swatch.set_colour((255, 0, 0, 0))
    transparent = rendered(swatch)
    swatch.set_colour((255, 0, 0, 255))
    opaque = rendered(swatch)
    assert transparent != opaque


def test_a_fully_transparent_pixel_reads_as_bare_checkerboard(swatch):
    """Not "a red with nothing in it": nothing of the stored RGB shows."""
    swatch.set_colour((255, 0, 0, 0))
    image = rendered(swatch)
    # Two cells one step apart differ, which is what a checkerboard is and
    # what no flat fill can be.
    assert pixel(image, LIGHT_CELL) != pixel(image, DARK_CELL)
    for point in (LIGHT_CELL, DARK_CELL):
        red, green, blue = (
            (pixel(image, point) >> shift) & 0xFF for shift in (16, 8, 0)
        )
        assert red == green == blue, "a checker cell is grey, not tinted red"


def test_a_fully_opaque_pixel_hides_the_checkerboard_entirely(swatch):
    """The other end of the same scale, and the positive control for the test
    above: if the checkerboard showed through an opaque colour the swatch
    would misreport every ordinary pixel in the program."""
    swatch.set_colour((255, 0, 0, 255))
    image = rendered(swatch)
    assert pixel(image, LIGHT_CELL) == pixel(image, DARK_CELL)
    assert pixel(image, LIGHT_CELL) & 0xFFFFFF == 0xFF0000


def test_a_half_transparent_pixel_lands_between_the_two(swatch):
    """The case the decision was actually about: a partly transparent red has
    to read as a pale red over checks, not as either extreme."""
    swatch.set_colour((255, 0, 0, 128))
    half = rendered(swatch)
    swatch.set_colour((255, 0, 0, 0))
    clear = rendered(swatch)
    swatch.set_colour((255, 0, 0, 255))
    solid = rendered(swatch)
    assert half != clear
    assert half != solid
    # Still visibly red, and still visibly checked.
    red, _green, blue = ((pixel(half, LIGHT_CELL) >> s) & 0xFF for s in (16, 8, 0))
    assert red > blue
    assert pixel(half, LIGHT_CELL) != pixel(half, DARK_CELL)


def test_nothing_sampled_paints_nothing(swatch):
    """Blank rather than a default colour, matching the position and colour
    labels beside it: those blank together so a stale reading can never sit
    next to a live one, and a swatch showing black at rest would be exactly
    such a reading."""
    swatch.set_colour((255, 0, 0, 255))
    coloured = rendered(swatch)
    swatch.set_colour(None)
    image = rendered(swatch)
    assert image != coloured
    # Uniform: no checkerboard, no fill and no border, which is what "paints
    # nothing" looks like once `render` has drawn the widget background under
    # it. Asserted over the interior rather than the whole rect so the claim
    # is about what the swatch drew, not about what Qt drew behind it.
    interior = {
        image.pixel(x, y)
        for x in range(2, SWATCH_SIZE - 2)
        for y in range(2, SWATCH_SIZE - 2)
    }
    assert len(interior) == 1


def test_the_swatch_is_square_and_spends_only_its_stated_width(swatch):
    """It is spending width in the tightest part of the window, so the size is
    pinned rather than left to a layout."""
    assert swatch.width() == SWATCH_SIZE
    assert swatch.height() == SWATCH_SIZE
    assert swatch.minimumSize() == swatch.maximumSize()
