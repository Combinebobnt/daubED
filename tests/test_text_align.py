"""Align anchors the Text tool's block at the click, and Line spacing goes
negative."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import text_render
from daubed.core.text_render import BUILTIN_FACE
from daubed.tools.text import TextTool
from tests.test_text_tool import context_for, make_indexed_doc, make_rgba_doc, place

ANCHOR = (40, 10)
TEXTS = {"one": "HOH", "two": "HOH\nH", "three": "H\nHOHOH\nHO"}


def _tool(align: str, **options) -> TextTool:
    tool = TextTool()
    tool.set_option("size", 12)
    tool.set_option("align", align)
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def _ink_columns(block) -> tuple[int, int]:
    """First and one-past-last inked document column of a preview block."""
    columns = np.flatnonzero(block.mask.any(axis=0))
    return block.origin.x + columns[0], block.origin.x + columns[-1] + 1


def test_a_left_placement_is_where_it_always_was():
    """Left adds nothing: the block's top-left is the click plus the render's
    own offset, as before Align moved anything."""
    for text in TEXTS.values():
        ctx, *_ = context_for(make_indexed_doc())
        tool = _tool("left")
        place(tool, ctx, *ANCHOR, text=text)
        _coverage, offset = text_render.render(text, BUILTIN_FACE, 12)
        origin = tool._origin()
        assert (origin.x, origin.y) == (ANCHOR[0] + offset.x, ANCHOR[1] + offset.y)


@pytest.mark.parametrize("key", TEXTS)
@pytest.mark.parametrize("align", ["centre", "right"])
def test_centre_and_right_put_the_widest_lines_centre_or_right_edge_at_the_click(align, key):
    """Measured on the ink: "H" and "O" are near-symmetric in the built-in
    face, so the ink's centre or right edge is the advance's within a pixel.
    Revert: drop the shift in `_glyph` (red: the block starts at the click)."""
    ctx, _, preview, _ = context_for(make_indexed_doc())
    tool = _tool(align)
    place(tool, ctx, *ANCHOR, text=TEXTS[key])
    left, right = _ink_columns(preview.last)
    if align == "centre":
        assert abs((left + right) / 2 - ANCHOR[0]) <= 1
    else:
        assert abs(right - ANCHOR[0]) <= 1


@pytest.mark.parametrize("styled", [False, True], ids=["plain", "outlined"])
@pytest.mark.parametrize("make_doc", [make_indexed_doc, make_rgba_doc], ids=["indexed", "rgba"])
@pytest.mark.parametrize("align", ["centre", "right"])
def test_landed_centre_and_right_text_is_the_preview_block(align, make_doc, styled):
    """Every inked pixel of the preview lands exactly there, and nothing
    lands outside it. Revert: apply the shift in `_origin` alone (red: the
    commit lands at the unshifted place)."""
    doc = make_doc()
    ctx, _, preview, _ = context_for(doc)
    ctx.secondary_color = (0, 0, 255, 255)
    tool = _tool(align, blend="overwrite") if doc.palette is None else _tool(align)
    if styled:
        tool.set_option("outline", True)
    before = doc.layers[0].pixels.copy()
    place(tool, ctx, *ANCHOR, text=TEXTS["two"])
    block = preview.last
    tool.commit(ctx)
    after = doc.layers[0].pixels
    changed = (after != before) if after.ndim == 2 else (after != before).any(axis=2)
    expected = np.zeros(changed.shape, dtype=bool)
    height, width = block.mask.shape
    y, x = block.origin.y, block.origin.x
    expected[y : y + height, x : x + width] = block.mask
    assert changed.any()
    assert not (changed & ~expected).any()
    window = after[y : y + height, x : x + width]
    assert np.array_equal(window[block.mask], block.pixels[block.mask])


def test_changing_align_on_floating_text_keeps_the_click_and_reflows_around_it():
    ctx, _, preview, _ = context_for(make_indexed_doc())
    tool = _tool("left")
    place(tool, ctx, *ANCHOR, text="HOH")
    left_edge, _ = _ink_columns(preview.last)
    tool.set_option("align", "right")
    tool.options_changed(ctx)
    _, right_edge = _ink_columns(preview.last)
    assert tool._anchor == ANCHOR
    assert abs(left_edge - ANCHOR[0]) <= 1
    assert abs(right_edge - ANCHOR[0]) <= 1


def test_spaced_centred_lines_centre_on_each_other():
    """Lines align by their spaced advances, not Pillow's unspaced widths.
    Revert: align by `getlength` alone (red: the short line sits off by
    half the spacing it lacks)."""
    laid_out = text_render.layout("HHHHHH\nH", BUILTIN_FACE, 12, align="centre", letter_spacing=6)
    centres = [line.box.x + line.box.w / 2 for line in laid_out.lines]
    assert abs(centres[0] - centres[1]) <= 1


def test_line_spacing_goes_to_minus_16_and_clamps_below():
    tool = TextTool()
    tool.set_option("line_spacing", -40)
    assert tool.option("line_spacing") == -16
    tight, _ = text_render.render("H\nH", BUILTIN_FACE, 24, line_spacing=-16)
    loose, _ = text_render.render("H\nH", BUILTIN_FACE, 24, line_spacing=0)
    assert 0 < tight.shape[0] < loose.shape[0]
    laid_out = text_render.layout("H\nH", BUILTIN_FACE, 24, line_spacing=-16)
    assert np.array_equal(laid_out.coverage, tight)
