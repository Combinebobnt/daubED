"""Pencil, hard-stroke reference, hard Brush and Clone under a feather.

Each blends its hard write by the selection's coverage: halfway at 128, the
unselected result at 255, untouched outside. The adjustable strokes retain
spacing 1 with a size above 1, so overlapping dabs hit every partial pixel
several times and re-lerping the live layer would saturate to hard. Real
Pencil remains covered at its fixed size 1.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.tools.base import MOD_CTRL, ToolContext
from daubed.tools.brush import BrushTool
from daubed.tools.clone import CloneTool
from daubed.tools.pencil import PencilTool
from tests.hard_stroke_reference import HardStrokeReference
from tests.ops_fixtures import (
    assert_blended_through,
    half_feathered_selection,
    opaque_rgba_doc,
)

PAINT = (250, 5, 130, 255)
W, H = 24, 16
SELECTION = Rect(3, 2, 10, 8)

#: Crosses the 128 half, the 255 half and the 64 bottom row, and leaves them.
PATH = [(1, 4), (14, 4), (14, 9), (1, 9)]


def context_for(doc) -> ToolContext:
    return ToolContext(
        document=doc, invalidate=lambda rect, layer=None: None, primary_color=PAINT
    )


def stroke(tool, ctx, points, *, press_modifiers=0) -> None:
    tool.on_press(ctx, *points[0], press_modifiers)
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])


def pencil() -> PencilTool:
    return PencilTool()


def hard_stroke(size: int = 5) -> HardStrokeReference:
    tool = HardStrokeReference()
    tool.set_option("size", size)
    tool.set_option("spacing", 1)
    return tool


def hard_brush(size: int = 5) -> BrushTool:
    tool = BrushTool()
    tool.set_option("size", size)
    tool.set_option("hardness", 100)
    tool.set_option("antialias", False)
    tool.set_option("spacing", 1)
    return tool


def clone_stroke(doc, anchor=(8, 6), press=(4, 4)) -> None:
    """Ctrl+click the source, then paint a loop over the selection."""
    tool = CloneTool()
    tool.set_option("size", 5)
    tool.set_option("spacing", 1)
    ctx = context_for(doc)
    tool.on_press(ctx, *anchor, MOD_CTRL)
    tool.on_release(ctx, *anchor)
    # Source = destination + (4, 2): on the image for every dab below.
    stroke(tool, ctx, [press, (12, 4), (12, 9), (4, 9)])


def painted(make_tool, *, feathered: bool, w: int = W, h: int = H, sel=SELECTION):
    doc = opaque_rgba_doc(w=w, h=h)
    before = doc.layers[0].pixels.copy()
    selection = half_feathered_selection(sel)
    if feathered:
        doc.selection = selection
    stroke(make_tool(), context_for(doc), PATH)
    return doc, before, selection


# ----------------------------------------------------------------------
# The write blends by coverage
# ----------------------------------------------------------------------


@pytest.mark.parametrize("make_tool", [pencil, hard_stroke], ids=["pencil", "hard-reference"])
def test_a_hard_stroke_under_a_feather_blends_by_coverage(make_tool):
    """Revert: send a feathered selection through `clip_window` and
    `region[window] = value`, which writes the 128 half at full strength and
    drops the 64 row."""
    full_doc, before, _ = painted(make_tool, feathered=False)
    doc, before_f, selection = painted(make_tool, feathered=True)
    np.testing.assert_array_equal(before, before_f)
    assert_blended_through(doc.layers[0].pixels, before, full_doc.layers[0].pixels, selection)


def test_pencil_single_dot_at_a_half_covered_pixel_lands_at_the_midpoint():
    """Size 1, one press in the 128 half: the midpoint colour. A dot in the
    255 half is the unfeathered write byte for byte."""
    doc = opaque_rgba_doc(w=W, h=H)
    doc.selection = half_feathered_selection(SELECTION)
    before = doc.layers[0].pixels.copy()
    ctx = context_for(doc)
    stroke(pencil(), ctx, [(4, 4)])
    stroke(pencil(), ctx, [(10, 4)])

    expected = np.rint(
        before[4, 4].astype(np.float64) + (np.asarray(PAINT) - before[4, 4]) * (128 / 255)
    )
    np.testing.assert_allclose(doc.layers[0].pixels[4, 4], expected, atol=1.0)
    assert np.abs(before[4, 4].astype(int) - PAINT).max() > 2
    np.testing.assert_array_equal(doc.layers[0].pixels[4, 10], PAINT)


@pytest.mark.parametrize("size", [1, 5])
def test_hard_brush_under_a_feather_blends_like_the_hard_write(size):
    """The hard write at both sizes: Pencil at 1, overlapping dabs at 5."""
    full_doc, before, _ = painted(lambda: hard_brush(size), feathered=False)
    doc, _, selection = painted(lambda: hard_brush(size), feathered=True)
    assert_blended_through(doc.layers[0].pixels, before, full_doc.layers[0].pixels, selection)
    reference = pencil if size == 1 else lambda: hard_stroke(size)
    reference_doc, _, _ = painted(reference, feathered=True)
    np.testing.assert_array_equal(doc.layers[0].pixels, reference_doc.layers[0].pixels)


def test_clone_under_a_feather_blends_by_coverage():
    """Revert: send a feathered selection through `clip_window` and
    `region[window] = before[window]`."""
    full_doc = opaque_rgba_doc(w=W, h=H)
    before = full_doc.layers[0].pixels.copy()
    clone_stroke(full_doc)

    doc = opaque_rgba_doc(w=W, h=H)
    selection = half_feathered_selection(SELECTION)
    doc.selection = selection
    clone_stroke(doc)

    assert not np.array_equal(full_doc.layers[0].pixels, before)
    assert_blended_through(doc.layers[0].pixels, before, full_doc.layers[0].pixels, selection)


# ----------------------------------------------------------------------
# Undo restores the whole blend, including the tail below 50%
# ----------------------------------------------------------------------


def _assert_undo_restores_the_tail(doc, before, selection) -> None:
    after = doc.layers[0].pixels
    tail = selection.filled_coverage_window(Rect(0, 0, doc.size.w, doc.size.h))
    tail = (tail > 0) & (tail < 128)
    changed = np.any(after != before, axis=-1)
    assert (changed & tail).any(), "the stroke never reached the faint tail"
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("make_tool", [pencil, hard_stroke], ids=["pencil", "hard-reference"])
def test_undo_of_a_feathered_hard_stroke_restores_the_faint_tail(make_tool):
    doc, before, selection = painted(make_tool, feathered=True)
    assert len(doc.history.undo_items()) == 1
    _assert_undo_restores_the_tail(doc, before, selection)


def test_undo_of_a_feathered_clone_stroke_restores_the_faint_tail():
    doc = opaque_rgba_doc(w=W, h=H)
    before = doc.layers[0].pixels.copy()
    selection = half_feathered_selection(SELECTION)
    doc.selection = selection
    clone_stroke(doc)
    assert len(doc.history.undo_items()) == 1
    _assert_undo_restores_the_tail(doc, before, selection)


@pytest.mark.parametrize("make_tool", [pencil, hard_stroke], ids=["pencil", "hard-reference"])
def test_undo_of_a_feathered_stroke_on_a_tiled_layer_restores_the_faint_tail(make_tool):
    """Above the clone gate the history is a per-tile diff. The selection
    straddles the 1024 tile boundary, with its 64 row alone on the far side."""
    sel = Rect(1016, 1000, 10, 25)
    doc = opaque_rgba_doc(w=2100, h=2100)
    before = doc.layers[0].pixels.copy()
    selection = half_feathered_selection(sel)
    doc.selection = selection
    stroke(make_tool(), context_for(doc), [(1014, 1010), (1027, 1010), (1027, 1024), (1014, 1024)])
    items = doc.history.undo_items()
    assert len(items) == 1 and isinstance(items[0], PixelDiffItem)
    _assert_undo_restores_the_tail(doc, before, selection)
