"""The Text tool's vertical gradient fill: the ramp, its paint, and landing it.

Most tests replace `text_render.layout` with a hand-built layout whose lines
are solid over their whole metric boxes, so the first and last box rows both
carry ink and every expected pixel follows from the ramp alone. The indexed
fixture holds 256 entries with the transparent index at 5, not 0, so a blank
written as index 0 would show.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import text_render
from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.text_render import TextLayout, TextLine
from daubed.ops.morphology import dilate_mask_cross
from daubed.tools import text_style
from daubed.tools.text import TextTool
from daubed.tools.text_style import ramp_positions, ramp_values
from tests.test_text_tool import (
    BACKGROUND_INDEX,
    SIZE,
    TRANSPARENT_INDEX,
    context_for,
    make_rgba_doc,
    place,
)

RAMP_TOP = 176
RAMP_END = 191
OUTLINE_INDEX = 3
TOP_COLOUR = (200, 10, 40, 255)
END_COLOUR = (10, 240, 100, 255)
ANCHOR = (10, 5)
#: The stand-in layout's line box: 8 rows, 10 columns, lines stacked edge to edge.
BOX_H, BOX_W = 8, 10


def _expected_rows(box_h: int = BOX_H) -> np.ndarray:
    """Each box row's ramp position: 0 at the top row, 255 at the last."""
    return np.rint(np.arange(box_h) / (box_h - 1) * 255.0).astype(np.uint8)


def _solid_layout(text: str, *args, **kwargs) -> TextLayout:
    """A layout whose lines fill their own boxes exactly, stacked downward."""
    lines = []
    count = len(text.split("\n"))
    for index in range(count):
        box = Rect(0, index * BOX_H, BOX_W, BOX_H)
        lines.append(TextLine(box=box, ink=box, coverage=np.ones((BOX_H, BOX_W), np.float32)))
    coverage = np.ones((BOX_H * count, BOX_W), dtype=np.float32)
    return TextLayout(coverage, Point(0, 0), tuple(lines))


@pytest.fixture
def solid_layout(monkeypatch):
    monkeypatch.setattr(text_render, "layout", _solid_layout)


def make_ramp_doc() -> Document:
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(256)
    entries[:, 1] = 255 - np.arange(256)
    entries[:, 3] = 255
    entries[TRANSPARENT_INDEX, 3] = 0
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w), BACKGROUND_INDEX, dtype=np.uint8), name="L0"
    )
    palette = Palette(entries=entries, trns_length=256)
    return Document(size=SIZE, kind=PixelKind.INDEX8, layers=[layer], palette=palette)


def _gradient_tool(**options) -> TextTool:
    tool = TextTool()
    tool.set_option("fill", text_style.FILL_VERTICAL)
    tool.set_option("fill_end_index", RAMP_END)
    tool.set_option("fill_end_colour", END_COLOUR)
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def _landed(tool, doc, text="Hi\nHi", symmetry=None):
    ctx, _recorder, _preview, _requests = context_for(doc)
    ctx.palette_index = RAMP_TOP
    ctx.primary_color = TOP_COLOUR
    ctx.secondary_index = OUTLINE_INDEX
    if symmetry is not None:
        ctx.symmetry = symmetry
    place(tool, ctx, *ANCHOR, text=text)
    tool.commit(ctx)
    return doc.layers[0].pixels


# ----------------------------------------------------------------------
# The ramp
# ----------------------------------------------------------------------


def test_each_line_ramps_over_its_own_box_from_the_top_colour_to_the_end():
    """Per line, not per block: both lines start at 0. Revert: ramp over the
    block's rows instead of each box's (red)."""
    positions = ramp_positions(_solid_layout("a\nb"))
    expected = _expected_rows()
    for line in range(2):
        rows = positions[line * BOX_H : (line + 1) * BOX_H]
        np.testing.assert_array_equal(rows, np.repeat(expected[:, None], BOX_W, axis=1))
    assert positions[0, 0] == 0 and positions[BOX_H, 0] == 0
    assert positions[BOX_H - 1, 0] == 255 and positions[-1, 0] == 255


def test_a_real_layout_ramps_each_line_over_its_metric_box():
    laid_out = text_render.layout("Hg\nHg", text_render.BUILTIN_FACE, 16)
    positions = ramp_positions(laid_out)
    for line in laid_out.lines:
        box = line.box
        for row in range(line.ink.y, line.ink.bottom):
            inked = line.coverage[row - line.ink.y] > 0
            if not inked.any():
                continue
            along = min(1.0, max(0.0, (row - box.y) / (box.h - 1)))
            columns = np.flatnonzero(inked) + line.ink.x
            assert (positions[row, columns] == round(along * 255)).all(), row
    assert not positions[laid_out.coverage == 0].any()


def test_overlapping_boxes_follow_the_line_with_more_coverage_ties_to_the_lower():
    """Revert: hand ties to the upper line (red)."""
    upper = np.zeros((10, 3), dtype=np.float32)
    lower = np.zeros((10, 3), dtype=np.float32)
    # Overlap rows 6..9 (the lower box starts at 6): column 0 upper wins,
    # column 1 lower wins, column 2 a tie.
    upper[6:, 0], lower[:4, 0] = 1.0, 0.5
    upper[6:, 1], lower[:4, 1] = 0.3, 0.8
    upper[6:, 2], lower[:4, 2] = 0.5, 0.5
    lines = (
        TextLine(box=Rect(0, 0, 3, 10), ink=Rect(0, 0, 3, 10), coverage=upper),
        TextLine(box=Rect(0, 6, 3, 10), ink=Rect(0, 6, 3, 10), coverage=lower),
    )
    block = np.zeros((16, 3), dtype=np.float32)
    block[:10] = upper
    block[6:] = np.maximum(block[6:], lower)
    positions = ramp_positions(TextLayout(block, Point(0, 0), lines))
    upper_rows = _expected_rows(10)[6:]
    lower_rows = _expected_rows(10)[:4]
    np.testing.assert_array_equal(positions[6:10, 0], upper_rows)
    np.testing.assert_array_equal(positions[6:10, 1], lower_rows)
    np.testing.assert_array_equal(positions[6:10, 2], lower_rows)


def test_ramp_values_run_from_the_start_to_the_end_either_way():
    ends = np.array([0, 255], dtype=np.uint8)
    np.testing.assert_array_equal(ramp_values(176, 191, ends), [176, 191])
    np.testing.assert_array_equal(ramp_values(191, 176, ends), [191, 176])
    colours = ramp_values(TOP_COLOUR, END_COLOUR, ends)
    assert tuple(colours[0]) == TOP_COLOUR and tuple(colours[1]) == END_COLOUR
    half = ramp_values((0, 0, 0, 0), (255, 255, 255, 255), np.array([128], dtype=np.uint8))
    assert tuple(half[0]) == (128, 128, 128, 128)


# ----------------------------------------------------------------------
# Options
# ----------------------------------------------------------------------


def test_the_fill_group_is_a_combo_in_the_strip_with_its_end_behind_a_plain_opener():
    from daubed.ui.toolbars import strip_items

    items = {option.name: popup for option, popup in strip_items(TextTool().options_schema())}
    popup = items["fill"]
    assert tuple(member.name for member in popup) == ("fill_end_colour", "fill_end_index")
    labels = {o.name: o.label for o in TextTool().options_schema()}
    assert [labels[n] for n in ("fill", "fill_end_colour", "fill_end_index")] == [
        "Fill",
        "End colour",
        "End index",
    ]
    tool = TextTool()
    assert tool.option("fill") == text_style.FILL_SOLID
    assert tool.option("fill_end_colour") == (0, 0, 0, 255)
    assert tool.option("fill_end_index") == 0


def test_the_end_pair_greys_whichever_half_the_image_does_not_use():
    tool = TextTool()
    indexed, rgba = make_ramp_doc(), make_rgba_doc()
    assert not tool.option_state("fill_end_colour", indexed).enabled
    assert tool.option_state("fill_end_index", indexed).enabled
    assert tool.option_state("fill_end_colour", rgba).enabled
    assert not tool.option_state("fill_end_index", rgba).enabled


def test_the_end_colour_survives_a_settings_round_trip(tmp_path):
    from PyQt5.QtCore import QSettings

    from daubed.tools.defaults import migrate_overrides, prune_to_overrides
    from daubed.ui.settings import WindowSettings

    path = tmp_path / "daubED.ini"
    written = WindowSettings(QSettings(str(path), QSettings.IniFormat))
    written.tool_defaults = prune_to_overrides(
        {"text": {"fill": "vertical", "fill_end_colour": (9, 8, 7, 200), "fill_end_index": 0}}
    )
    assert written.flush() is True
    read, _changed = migrate_overrides(
        WindowSettings(QSettings(str(path), QSettings.IniFormat)).tool_defaults
    )
    assert read == {"text": {"fill": "vertical", "fill_end_colour": [9, 8, 7, 200]}}
    tool = TextTool()
    for name, value in read["text"].items():
        tool.set_option(name, value)
    assert tool.option("fill_end_colour") == (9, 8, 7, 200)
    assert prune_to_overrides({"text": {"fill_end_colour": [0, 0, 0, 255]}}) == {}


# ----------------------------------------------------------------------
# Landing it
# ----------------------------------------------------------------------


def test_an_indexed_gradient_writes_only_the_range_and_reaches_both_ends(solid_layout):
    """Revert: write the fill's flat index instead of the ramp (red)."""
    doc = make_ramp_doc()
    pixels = _landed(_gradient_tool(), doc)
    changed = pixels != BACKGROUND_INDEX
    written = pixels[changed]
    assert ((written >= RAMP_TOP) & (written <= RAMP_END)).all()
    assert RAMP_TOP in written and RAMP_END in written
    expected = ramp_values(RAMP_TOP, RAMP_END, _expected_rows())
    for line in range(2):
        top = ANCHOR[1] + line * BOX_H
        block = pixels[top : top + BOX_H, ANCHOR[0] : ANCHOR[0] + BOX_W]
        np.testing.assert_array_equal(block, np.repeat(expected[:, None], BOX_W, axis=1))
    assert not (pixels == TRANSPARENT_INDEX).any() and not (pixels == 0).any()


def test_a_reversed_index_range_ramps_downward(solid_layout):
    doc = make_ramp_doc()
    tool = _gradient_tool(fill_end_index=RAMP_TOP)
    ctx, _recorder, _preview, _requests = context_for(doc)
    ctx.palette_index = RAMP_END
    place(tool, ctx, *ANCHOR, text="Hi")
    tool.commit(ctx)
    column = doc.layers[0].pixels[ANCHOR[1] : ANCHOR[1] + BOX_H, ANCHOR[0]]
    assert column[0] == RAMP_END and column[-1] == RAMP_TOP
    assert (np.diff(column.astype(int)) <= 0).all()


def test_an_indexed_ramp_through_a_clear_entry_leaves_those_pixels_alone(solid_layout):
    """Primary 5 (the transparent entry, not 0) ramping to 7: the rows that
    round to 5 are not written, in the commit or the preview, as a truecolour
    ramp composites alpha 0 to nothing. Revert: write every ramp pixel (red)."""
    doc = make_ramp_doc()
    ctx, _recorder, _preview, _requests = context_for(doc)
    ctx.palette_index = TRANSPARENT_INDEX
    tool = _gradient_tool(fill_end_index=7)
    place(tool, ctx, *ANCHOR, text="Hi")
    shown = tool._shown_block(ctx)
    expected = ramp_values(TRANSPARENT_INDEX, 7, _expected_rows())
    clear_rows = expected == TRANSPARENT_INDEX
    assert clear_rows.any() and not clear_rows.all()
    assert not shown.mask[:BOX_H][clear_rows].any()
    assert shown.mask[:BOX_H][~clear_rows].all()
    tool.commit(ctx)
    pixels = doc.layers[0].pixels
    assert not (pixels == TRANSPARENT_INDEX).any()
    block = pixels[ANCHOR[1] : ANCHOR[1] + BOX_H, ANCHOR[0] : ANCHOR[0] + BOX_W]
    assert (block[clear_rows] == BACKGROUND_INDEX).all()
    np.testing.assert_array_equal(
        block[~clear_rows], np.repeat(expected[~clear_rows][:, None], BOX_W, axis=1)
    )


def test_a_real_font_gradient_stays_in_the_range_and_bands():
    doc = make_ramp_doc()
    pixels = _landed(_gradient_tool(size=32), doc, text="Hg\nyH")
    written = pixels[pixels != BACKGROUND_INDEX]
    assert ((written >= RAMP_TOP) & (written <= RAMP_END)).all()
    assert len(np.unique(written)) >= 4


def test_a_truecolour_gradient_lerps_each_row(solid_layout):
    doc = make_rgba_doc()
    pixels = _landed(_gradient_tool(), doc)
    expected = ramp_values(TOP_COLOUR, END_COLOUR, _expected_rows())
    for line in range(2):
        top = ANCHOR[1] + line * BOX_H
        column = pixels[top : top + BOX_H, ANCHOR[0] + 3]
        np.testing.assert_array_equal(column, expected)


def test_the_floating_preview_shows_the_gradient(solid_layout):
    doc = make_ramp_doc()
    ctx, _recorder, _preview, _requests = context_for(doc)
    ctx.palette_index = RAMP_TOP
    tool = _gradient_tool()
    place(tool, ctx, *ANCHOR, text="Hi")
    block = tool._shown_block(ctx)
    expected = ramp_values(RAMP_TOP, RAMP_END, _expected_rows())
    np.testing.assert_array_equal(block.pixels[:, 0], expected)


def test_switching_the_fill_on_floating_text_restyles_it_at_once(solid_layout):
    """Truecolour preview. Revert: leave the fill out of the glyph cache key (red)."""
    doc = make_rgba_doc()
    ctx, _recorder, _preview, _requests = context_for(doc)
    ctx.primary_color = TOP_COLOUR
    tool = TextTool()
    tool.set_option("fill_end_colour", END_COLOUR)
    place(tool, ctx, *ANCHOR, text="Hi")
    assert tool._styled is None
    tool.set_option("fill", text_style.FILL_VERTICAL)
    tool.options_changed(ctx)
    block = tool._shown_block(ctx)
    expected = ramp_values(TOP_COLOUR, END_COLOUR, _expected_rows())
    np.testing.assert_array_equal(block.pixels[:BOX_H, 0], expected)
    tool.set_option("fill", text_style.FILL_SOLID)
    tool.options_changed(ctx)
    assert tool._styled is None
    assert (tool._shown_block(ctx).pixels[..., :3] == TOP_COLOUR[:3]).all()


def test_a_gradient_alone_is_styled_unless_both_ends_are_clear(solid_layout):
    doc = make_ramp_doc()
    ctx, _recorder, _preview, _requests = context_for(doc)
    ctx.palette_index = RAMP_TOP
    tool = _gradient_tool()
    place(tool, ctx, *ANCHOR, text="Hi")
    assert tool._styled is not None and not tool._styled.hollow
    ctx.palette_index = TRANSPARENT_INDEX
    tool.options_changed(ctx)
    assert tool._styled is not None and not tool._styled.hollow
    tool.set_option("fill_end_index", TRANSPARENT_INDEX)
    tool.options_changed(ctx)
    assert tool._styled is None


def test_solid_with_no_style_lands_the_unstyled_commit_byte_for_byte(monkeypatch):
    """Solid never takes the layout. Revert: always lay out (red)."""

    def refuse(*args, **kwargs):
        raise AssertionError("a solid fill laid the text out per line")

    reference = make_ramp_doc()
    _landed(TextTool(), reference)
    monkeypatch.setattr(text_render, "layout", refuse)
    doc = make_ramp_doc()
    tool = TextTool()
    tool.set_option("fill_end_index", RAMP_END)
    tool.set_option("fill_end_colour", END_COLOUR)
    pixels = _landed(tool, doc)
    np.testing.assert_array_equal(pixels, reference.layers[0].pixels)
    assert tool._styled is None


def test_a_gradient_leaves_the_outline_as_it_was():
    solid = make_ramp_doc()
    _landed(_gradient_tool(fill=text_style.FILL_SOLID, outline=True), solid)
    graded = make_ramp_doc()
    pixels = _landed(_gradient_tool(outline=True), graded)
    np.testing.assert_array_equal(pixels == OUTLINE_INDEX, solid.layers[0].pixels == OUTLINE_INDEX)
    fill = (pixels >= RAMP_TOP) & (pixels <= RAMP_END)
    np.testing.assert_array_equal(pixels == OUTLINE_INDEX, dilate_mask_cross(fill, 1) & ~fill)
    assert len(np.unique(pixels[fill])) > 1


def test_a_vertical_mirror_flips_the_ramp_and_a_horizontal_one_keeps_it(solid_layout):
    expected = ramp_values(RAMP_TOP, RAMP_END, _expected_rows())
    flipped_doc = make_ramp_doc()
    pixels = _landed(_gradient_tool(), flipped_doc, text="Hi", symmetry=Symmetry(vertical=True))
    np.testing.assert_array_equal(pixels, np.flip(pixels, axis=0))
    twin_top = SIZE.h - ANCHOR[1] - BOX_H
    twin = pixels[twin_top : twin_top + BOX_H, ANCHOR[0]]
    np.testing.assert_array_equal(twin, expected[::-1])

    kept_doc = make_ramp_doc()
    pixels = _landed(_gradient_tool(), kept_doc, text="Hi", symmetry=Symmetry(horizontal=True))
    np.testing.assert_array_equal(pixels, np.flip(pixels, axis=1))
    twin = pixels[ANCHOR[1] : ANCHOR[1] + BOX_H, SIZE.w - 1 - ANCHOR[0]]
    np.testing.assert_array_equal(twin, expected)
