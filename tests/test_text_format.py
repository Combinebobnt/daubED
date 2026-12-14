"""Text formatting: letter spacing, underline and strikethrough.

`core/text_render.layout` draws line by line at `multiline_text`'s own
positions; the gate below holds that route pixel for pixel equal to the one
`multiline_text` call it replaces, so formatting off can never move a glyph.
The tool tests land real renders on an indexed fixture whose transparent
index is 5, not 0, so a blank written as index 0 would show.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from daubed.core import text_render
from daubed.core.text_render import BUILTIN_FACE, FontFace, layout, render
from daubed.ops.morphology import dilate_mask_cross
from daubed.tools.base import BoolOption
from daubed.tools.text import TextTool
from tests.test_text_tool import (
    BACKGROUND_INDEX,
    PAINT_INDEX,
    TRANSPARENT_INDEX,
    context_for,
    make_indexed_doc,
    place,
)

OUTLINE_INDEX = 3
ANCHOR = (10, 12)
THREE_LINES = "I\nWWWWWW\nfjord AV"


def _second_face() -> FontFace | None:
    """A real installed face with an italic overhang and kerning if there is
    one (DejaVu Serif Italic), else any font file, else None."""
    first = None
    for directory in ("/usr/share/fonts", "/usr/local/share/fonts"):
        if not os.path.isdir(directory):
            continue
        for root, _dirs, filenames in os.walk(directory):
            for name in sorted(filenames):
                if name == "DejaVuSerif-Italic.ttf":
                    return FontFace("DejaVu Serif", "Italic", os.path.join(root, name))
                if first is None and name.lower().endswith((".ttf", ".otf")):
                    first = FontFace("Installed", "Regular", os.path.join(root, name))
    return first


#: Filtered at collection, never skipped: a machine with no font files runs
#: the gate on the built-in face alone.
_FACES = [pytest.param(BUILTIN_FACE, id="builtin")] + [
    pytest.param(face, id="installed") for face in (_second_face(),) if face is not None
]


# ----------------------------------------------------------------------
# The gate: the per-line layout is multiline_text, unformatted
# ----------------------------------------------------------------------


@pytest.mark.parametrize("face", _FACES)
@pytest.mark.parametrize("align", ["left", "centre", "right"])
@pytest.mark.parametrize("rendering", ["hard", "sharp", "smooth"])
@pytest.mark.parametrize("size", [16, 23])
def test_the_per_line_layout_matches_multiline_text_pixel_for_pixel(face, align, rendering, size):
    """Centre puts lines at half-pixel origins, so the subpixel start each
    draw takes is exercised too. Revert: round the centre offset (red)."""
    options = dict(rendering=rendering, line_spacing=2, align=align)
    expected, expected_offset = render(THREE_LINES, face, size, **options)
    forced, forced_offset = render(THREE_LINES, face, size, _per_line=True, **options)
    laid_out = layout(THREE_LINES, face, size, **options)
    assert forced_offset == expected_offset
    np.testing.assert_array_equal(forced, expected)
    assert laid_out.offset == expected_offset
    np.testing.assert_array_equal(laid_out.coverage, expected)


def test_formatting_off_takes_the_single_multiline_text_call(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the layout ran with formatting off")

    monkeypatch.setattr(text_render, "layout", refuse)
    coverage, _offset = render("Hi\nthere", BUILTIN_FACE, 16)
    assert coverage.any()


# ----------------------------------------------------------------------
# Letter spacing
# ----------------------------------------------------------------------


def _line_extents(laid_out) -> list[tuple[int, int]]:
    """Each line's leftmost and rightmost inked column, in block pixels."""
    extents = []
    for line in laid_out.lines:
        columns = np.flatnonzero(line.coverage.any(axis=0))
        extents.append((line.ink.x + columns.min(), line.ink.x + columns.max()))
    return extents


@pytest.mark.parametrize("spacing", [1, 3, 7, -2])
def test_letter_spacing_widens_each_line_by_one_step_per_gap(spacing):
    """Revert: drop `i * letter_spacing` from the character positions (red)."""
    text = "HIM\nHHHHH\nTEXT"
    plain = _line_extents(layout(text, BUILTIN_FACE, 16))
    spaced = _line_extents(layout(text, BUILTIN_FACE, 16, letter_spacing=spacing))
    for line, (before, after) in zip(text.split("\n"), zip(plain, spaced)):
        assert after[0] == before[0], line
        assert (after[1] - after[0]) - (before[1] - before[0]) == (len(line) - 1) * spacing, line


def test_letter_spacing_reaches_the_block_render_returns():
    plain, _ = render("HIM", BUILTIN_FACE, 16)
    spaced, _ = render("HIM", BUILTIN_FACE, 16, letter_spacing=5)
    assert spaced.shape[1] == plain.shape[1] + 10


# ----------------------------------------------------------------------
# Underline and strikethrough
# ----------------------------------------------------------------------


def _added_rows(text: str, **formatting) -> tuple[set[int], int]:
    """Rows (relative to the first line's pen top) a rule adds ink on, and
    the font's ascent: the first line's baseline row in the same frame."""
    plain, plain_offset = render(text, BUILTIN_FACE, 16)
    ruled, ruled_offset = render(text, BUILTIN_FACE, 16, **formatting)
    top = min(plain_offset.y, ruled_offset.y)
    height = max(plain_offset.y + plain.shape[0], ruled_offset.y + ruled.shape[0]) - top
    width = max(plain.shape[1], ruled.shape[1])
    canvases = []
    for coverage, offset in ((plain, plain_offset), (ruled, ruled_offset)):
        canvas = np.zeros((height, width), dtype=np.float32)
        y = offset.y - top
        canvas[y : y + coverage.shape[0], : coverage.shape[1]] = coverage
        canvases.append(canvas)
    added = np.flatnonzero((canvases[1] > canvases[0]).any(axis=1))
    ascent, _descent = text_render._load_font(BUILTIN_FACE, 16).getmetrics()
    return {int(row) + top for row in added}, ascent


def _step() -> int:
    return text_render._load_font(BUILTIN_FACE, 16).getbbox("A", "L")[3]


def test_underline_rows_sit_below_each_baseline():
    """Revert: put the underline above the baseline (red)."""
    rows, ascent = _added_rows("HI\nHIM", underline=True)
    descent = text_render._load_font(BUILTIN_FACE, 16).getmetrics()[1]
    thickness = max(1, round(16 / 14))
    expected = set()
    for line in range(2):
        baseline = line * _step() + ascent
        start = baseline + max(1, descent // 2)
        assert start >= baseline
        expected |= set(range(start, start + thickness))
    assert rows == expected


def test_strikethrough_rows_sit_above_each_baseline():
    """Revert: put the strike below the baseline (red)."""
    rows, ascent = _added_rows("HI\nHIM", strikethrough=True)
    thickness = max(1, round(16 / 14))
    for line in range(2):
        baseline = line * _step() + ascent
        start = baseline - round(0.3 * 16)
        half = _step() // 2
        mine = {row for row in rows if baseline - half <= row < baseline + half}
        assert mine and mine <= set(range(start, start + thickness))
        assert max(mine) < baseline


def test_an_underline_spans_the_line_advance_and_an_empty_line_draws_none():
    laid_out = layout("HIM\n\nHI", BUILTIN_FACE, 16, underline=True)
    for line in laid_out.lines:
        bottom_rows = line.coverage[-1:]
        if line.box.w == 0:
            assert not line.coverage.any()
            continue
        columns = np.flatnonzero(bottom_rows.any(axis=0)) + line.ink.x
        assert columns.min() == line.box.x and columns.max() == line.box.right - 1


# ----------------------------------------------------------------------
# Per-line boxes, for a per-line fill
# ----------------------------------------------------------------------


def test_each_line_box_is_its_metric_box_and_the_lines_rebuild_the_block():
    text = "HIM\nHHHHH\nTEXT"
    laid_out = layout(text, BUILTIN_FACE, 16, line_spacing=6, align="right", underline=True)
    font = text_render._load_font(BUILTIN_FACE, 16)
    ascent, descent = font.getmetrics()
    rebuilt = np.zeros_like(laid_out.coverage)
    for index, line in enumerate(laid_out.lines):
        assert line.box.y == index * (_step() + 6) - laid_out.offset.y
        assert line.box.h == ascent + descent
        assert line.box.right == laid_out.coverage.shape[1]
        ink = line.ink
        rebuilt[ink.y : ink.bottom, ink.x : ink.right] = np.maximum(
            rebuilt[ink.y : ink.bottom, ink.x : ink.right], line.coverage
        )
    np.testing.assert_array_equal(rebuilt, laid_out.coverage)


# ----------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------


def test_the_format_group_shows_underline_and_a_plain_opener_for_the_rest():
    from daubed.ui.toolbars import strip_items

    items = {option.name: popup for option, popup in strip_items(TextTool().options_schema())}
    popup = items["underline"]
    assert tuple(member.name for member in popup) == ("letter_spacing", "strikethrough")
    assert not isinstance(popup[0], BoolOption)
    labels = {o.name: o.label for o in TextTool().options_schema()}
    assert [labels[name] for name in ("underline", "letter_spacing", "strikethrough")] == [
        "Underline",
        "Letter spacing",
        "Strikethrough",
    ]
    tool = TextTool()
    assert tool.option("underline") is False
    assert tool.option("strikethrough") is False
    assert tool.option("letter_spacing") == 0
    spacing = next(o for o in tool.options_schema() if o.name == "letter_spacing")
    assert (spacing.minimum, spacing.maximum, spacing.suffix) == (-16, 64, " px")


@pytest.mark.parametrize(
    ("name", "value"), [("letter_spacing", 4), ("underline", True), ("strikethrough", True)]
)
def test_each_formatting_option_renders_the_floating_text_again(monkeypatch, name, value):
    """Revert: leave the option out of the glyph-render cache key (red)."""
    calls = []
    real = text_render.render

    def counting(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(text_render, "render", counting)
    doc = make_indexed_doc()
    ctx, _recorder, _preview, _requests = context_for(doc)
    tool = TextTool()
    place(tool, ctx, *ANCHOR, text="Hi")
    before = tool._coverage
    tool.set_option(name, value)
    tool.options_changed(ctx)
    assert len(calls) == 2
    assert calls[-1][name] == value
    assert not np.array_equal(tool._coverage, before)


def test_the_outline_rings_the_underline():
    """Indexed, hard, width 1 Round: the ring is the 4-neighbour ring of the
    glyphs and the underline together. Revert: drop `underline` from the
    tool's render call (red)."""
    doc = make_indexed_doc()
    ctx, _recorder, _preview, _requests = context_for(doc)
    ctx.secondary_index = OUTLINE_INDEX
    tool = TextTool()
    tool.set_option("outline", True)
    tool.set_option("underline", True)
    place(tool, ctx, *ANCHOR, text="Hi")
    tool.commit(ctx)
    pixels = doc.layers[0].pixels

    fill = pixels == PAINT_INDEX
    ring = dilate_mask_cross(fill, 1) & ~fill
    np.testing.assert_array_equal(pixels == OUTLINE_INDEX, ring)
    assert not (pixels == TRANSPARENT_INDEX).any() and not (pixels == 0).any()
    assert (pixels[~(fill | ring)] == BACKGROUND_INDEX).all()

    # The underline is the fill's lowest rows, spanning the line, ringed below.
    rows = np.flatnonzero(fill.any(axis=1))
    bottom = rows.max()
    columns = np.flatnonzero(fill[bottom])
    advance = text_render._load_font(BUILTIN_FACE, 16).getlength("Hi", "L")
    assert len(columns) == columns.max() - columns.min() + 1 >= int(advance)
    assert (pixels[bottom + 1, columns] == OUTLINE_INDEX).all()
