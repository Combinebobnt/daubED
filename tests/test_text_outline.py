"""The Text tool's outline: options, the styled preview and the styled commit.

The glyph render is replaced by a fixed hand-built coverage, so every
expected pixel follows from the styling alone and no font is involved; the
replacement also counts renders, which is how the fill cache is checked. The
indexed fixture's transparent index is 5, not 0, so a blank written as index
0 would show.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import text_render
from daubed.core.geometry import Point, Rect
from daubed.core.selection import Selection
from daubed.core.stamp import composite_over
from daubed.ops.morphology import dilate_mask, dilate_mask_cross
from daubed.tools import text_style
from daubed.tools.base import BoolOption
from daubed.tools.text import HOLLOW_HINT, TYPING_HINT, TextTool
from tests.test_text_tool import (
    BACKGROUND_INDEX,
    H_ONLY,
    PAINT_COLOR,
    PAINT_INDEX,
    SIZE,
    TRANSPARENT_INDEX,
    context_for,
    make_indexed_doc,
    make_rgba_doc,
    place,
)

OUTLINE_INDEX = 3
OUTLINE_COLOR = (20, 40, 220, 255)
ANCHOR = (20, 15)

#: An L with a notch: a reflex corner, a lone arm, and diagonal neighbours to miss.
GLYPH = np.zeros((7, 6), dtype=np.float32)
GLYPH[0:6, 1:3] = 1.0
GLYPH[4:6, 3:5] = 1.0
GLYPH[2, 4] = 1.0


class _Calls(list):
    """One entry per render, plus the coverage the next render returns."""

    coverage = GLYPH


@pytest.fixture(autouse=True)
def renders(monkeypatch):
    """`text_render.render` replaced by a fixed coverage at offset (0, 0)."""
    calls = _Calls()

    def fake_render(text, face, size, **kwargs):
        calls.append(text)
        return calls.coverage.copy(), Point(0, 0)

    monkeypatch.setattr(text_render, "render", fake_render)
    return calls


@pytest.fixture
def square(renders):
    """`GLYPH` swapped for a hard 10x10 square."""
    renders.coverage = np.ones((10, 10), dtype=np.float32)
    return renders


def _context(doc):
    ctx, recorder, preview, requests = context_for(doc)
    ctx.secondary_index = OUTLINE_INDEX
    ctx.secondary_color = OUTLINE_COLOR
    return ctx, recorder, preview


def _outlined(**options) -> TextTool:
    tool = TextTool()
    tool.set_option("outline", True)
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def _glyph_mask(coverage=GLYPH) -> np.ndarray:
    """Where the glyph's ink sits on the document."""
    mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    h, w = coverage.shape
    mask[ANCHOR[1] : ANCHOR[1] + h, ANCHOR[0] : ANCHOR[0] + w] = coverage > 0
    return mask


def _landed(tool, doc, ctx=None):
    ctx = ctx or _context(doc)[0]
    place(tool, ctx, *ANCHOR)
    tool.commit(ctx)
    return doc.layers[0].pixels


# ----------------------------------------------------------------------
# The options
# ----------------------------------------------------------------------


def test_the_outline_group_is_a_switch_in_the_strip_and_the_rest_behind_a_plain_opener():
    from daubed.ui.toolbars import strip_items

    items = {option.name: popup for option, popup in strip_items(TextTool().options_schema())}
    popup = items["outline"]
    assert tuple(member.name for member in popup) == (
        "outline_width",
        "outline_position",
        "outline_corners",
    )
    # The button is a switch only when the popup leads with a BoolOption.
    assert not isinstance(popup[0], BoolOption)
    tool = TextTool()
    assert tool.option("outline") is False
    assert tool.option("outline_width") == 1
    assert tool.option("outline_position") == text_style.POSITION_OUTSIDE
    assert tool.option("outline_corners") == text_style.CORNERS_ROUND


# ----------------------------------------------------------------------
# Indexed geometry
# ----------------------------------------------------------------------


def test_a_round_one_pixel_outline_writes_the_secondary_index_on_the_four_neighbour_ring():
    """Revert: send Round to the square dilation (red)."""
    doc = make_indexed_doc()
    pixels = _landed(_outlined(outline_corners=text_style.CORNERS_ROUND), doc)
    glyph = _glyph_mask()
    ring = dilate_mask_cross(glyph, 1) & ~glyph
    np.testing.assert_array_equal(pixels == OUTLINE_INDEX, ring)
    assert (pixels[~(glyph | ring)] == BACKGROUND_INDEX).all()
    assert not (pixels == TRANSPARENT_INDEX).any() and not (pixels == 0).any()


def test_a_square_one_pixel_outline_adds_the_diagonals():
    """Revert: send Square to the disc (red)."""
    doc = make_indexed_doc()
    pixels = _landed(_outlined(outline_corners=text_style.CORNERS_SQUARE), doc)
    glyph = _glyph_mask()
    ring = dilate_mask(glyph, width=3, height=3) & ~glyph
    assert (ring & ~dilate_mask_cross(glyph, 1)).any()
    np.testing.assert_array_equal(pixels == OUTLINE_INDEX, ring)


@pytest.mark.parametrize("corners", [text_style.CORNERS_ROUND, text_style.CORNERS_SQUARE])
def test_the_glyph_keeps_the_fill_index_over_its_outline(corners):
    """The outline is drawn under the glyph. Revert: land the fill pass
    before the outline (red)."""
    doc = make_indexed_doc()
    pixels = _landed(_outlined(outline_corners=corners, outline_width=2), doc)
    glyph = _glyph_mask()
    assert (pixels[glyph] == PAINT_INDEX).all()
    assert (pixels == OUTLINE_INDEX).any()


@pytest.mark.parametrize(
    "position,outward,inward",
    [
        (text_style.POSITION_INSIDE, 0, 3),
        (text_style.POSITION_CENTRE, 2, 1),
        (text_style.POSITION_OUTSIDE, 3, 0),
    ],
)
def test_outline_band_widths_on_a_hard_square(square, position, outward, inward):
    doc = make_indexed_doc()
    tool = _outlined(
        outline_width=3, outline_position=position, outline_corners=text_style.CORNERS_SQUARE
    )
    pixels = _landed(tool, doc)
    x, y = ANCHOR
    expected = np.full((SIZE.h, SIZE.w), BACKGROUND_INDEX, dtype=np.uint8)
    expected[y - outward : y + 10 + outward, x - outward : x + 10 + outward] = OUTLINE_INDEX
    expected[y + inward : y + 10 - inward, x + inward : x + 10 - inward] = PAINT_INDEX
    np.testing.assert_array_equal(pixels, expected)


# ----------------------------------------------------------------------
# Hollow text
# ----------------------------------------------------------------------


def _random_rgba_doc():
    rng = np.random.default_rng(17)
    doc = make_rgba_doc()
    doc.layers[0].pixels[:] = rng.integers(0, 256, (SIZE.h, SIZE.w, 4), dtype=np.uint8)
    return doc


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_hollow_text_leaves_the_glyph_interior_untouched(kind):
    """A transparent fill draws the outline alone, around letters that keep
    the layer's own pixels. Revert: skip the knockout (red)."""
    if kind == "indexed":
        doc = make_indexed_doc()
        ctx = _context(doc)[0]
        ctx.palette_index = TRANSPARENT_INDEX
        outline_value = OUTLINE_INDEX
    else:
        doc = _random_rgba_doc()
        ctx = _context(doc)[0]
        ctx.primary_color = (1, 2, 3, 0)
        outline_value = OUTLINE_COLOR
    before = doc.layers[0].pixels.copy()
    hints = []
    ctx.show_hint = hints.append
    tool = _outlined(blend="overwrite")
    place(tool, ctx, *ANCHOR)
    assert hints[-1] == HOLLOW_HINT
    tool.commit(ctx)

    pixels = doc.layers[0].pixels
    glyph = _glyph_mask()
    np.testing.assert_array_equal(pixels[glyph], before[glyph])
    ring = dilate_mask_cross(glyph, 1) & ~glyph
    assert (pixels[ring] == np.asarray(outline_value, dtype=np.uint8)).all()
    assert len(doc.history.undo_items()) == 1


# ----------------------------------------------------------------------
# Truecolour landing
# ----------------------------------------------------------------------


def test_truecolour_overwrite_lands_the_stacked_colour_verbatim():
    doc = _random_rgba_doc()
    ctx = _context(doc)[0]
    ctx.primary_color = (200, 100, 0, 128)
    pixels = _landed(_outlined(blend="overwrite"), doc, ctx)
    glyph = _glyph_mask()
    ring = dilate_mask_cross(glyph, 1) & ~glyph
    full = np.full((1, 1), 255, dtype=np.uint8)
    stacked = text_style.stack((full, full), (OUTLINE_COLOR, ctx.primary_color)).colour()[0, 0]
    assert stacked[3] == 255
    assert (pixels[glyph] == stacked).all()
    assert (pixels[ring] == np.asarray(OUTLINE_COLOR, dtype=np.uint8)).all()


def test_a_normal_landing_composites_the_stack_over_the_layer():
    doc = _random_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx = _context(doc)[0]
    pixels = _landed(_outlined(), doc, ctx)
    glyph = _glyph_mask()
    ring = dilate_mask_cross(glyph, 1) & ~glyph
    want = composite_over(before[ring][None], OUTLINE_COLOR, np.ones((1, ring.sum())))[0]
    np.testing.assert_array_equal(pixels[ring], want)
    assert (pixels[glyph] == np.asarray(PAINT_COLOR, dtype=np.uint8)).all()


def test_a_feathered_selection_scales_styled_text_once():
    """Glyph pixels are covered by the outline under the fill; at a half
    feather they land half, not the 0.75 per-pass scaling would give."""
    doc = make_rgba_doc()
    doc.layers[0].pixels[:] = 0
    doc.selection = Selection.from_coverage(
        Rect(0, 0, SIZE.w, SIZE.h), np.full((SIZE.h, SIZE.w), 128, dtype=np.uint8)
    )
    pixels = _landed(_outlined(), doc)
    glyph = _glyph_mask()
    assert (pixels[glyph][:, 3] == 128).all()
    assert (pixels[glyph][:, :3] == PAINT_COLOR[:3]).all()


# ----------------------------------------------------------------------
# Live re-render, mirror, history
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_secondary_change_restyles_without_rendering_the_glyphs_again(renders, kind):
    doc = make_indexed_doc() if kind == "indexed" else make_rgba_doc()
    ctx, _, preview = _context(doc)
    hints = []
    ctx.show_hint = hints.append
    tool = _outlined()
    place(tool, ctx, *ANCHOR)
    assert len(renders) == 1
    first = preview.last

    if kind == "indexed":
        ctx.secondary_index = 6
        new_value = 6
    else:
        ctx.secondary_color = (0, 250, 0, 255)
        new_value = (0, 250, 0, 255)
    tool.options_changed(ctx)
    tool.set_option("outline_width", 2)
    tool.options_changed(ctx)

    assert len(renders) == 1
    shown = preview.last
    assert shown is not first
    assert shown.rect != first.rect
    same = shown.pixels == np.asarray(new_value, dtype=np.uint8)
    if kind == "rgba":
        same = same.all(axis=2)
    assert (shown.mask & same).any()
    assert hints[-1] == TYPING_HINT


def test_a_wording_change_does_render_again(renders):
    doc = make_indexed_doc()
    ctx = _context(doc)[0]
    tool = _outlined()
    place(tool, ctx, *ANCHOR)
    tool.set_option("size", 20)
    tool.options_changed(ctx)
    assert len(renders) == 2


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_mirrored_outline_is_the_mirror_image(kind):
    doc = make_indexed_doc() if kind == "indexed" else make_rgba_doc()
    ctx = _context(doc)[0]
    ctx.symmetry = H_ONLY
    pixels = _landed(_outlined(outline_width=2), doc, ctx)
    np.testing.assert_array_equal(pixels, np.flip(pixels, axis=1))
    outline = np.asarray(OUTLINE_INDEX if kind == "indexed" else OUTLINE_COLOR, dtype=np.uint8)
    hits = pixels == outline if kind == "indexed" else (pixels == outline).all(axis=2)
    assert hits[:, : SIZE.w // 2].any() and hits[:, SIZE.w // 2 :].any()
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_styled_commit_is_one_history_item_and_undoes_exactly(kind):
    doc = make_indexed_doc() if kind == "indexed" else _random_rgba_doc()
    before = doc.layers[0].pixels.copy()
    pixels = _landed(_outlined(outline_width=3), doc).copy()
    (item,) = doc.history.undo_items()
    assert doc.history.undo_description == "Text"
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_clear_outline_lands_exactly_the_unstyled_text(kind):
    results = []
    for outline in (False, True):
        doc = make_indexed_doc() if kind == "indexed" else _random_rgba_doc()
        ctx = _context(doc)[0]
        ctx.secondary_index = TRANSPARENT_INDEX
        ctx.secondary_color = (9, 9, 9, 0)
        tool = TextTool()
        tool.set_option("outline", outline)
        results.append(_landed(tool, doc, ctx).copy())
    np.testing.assert_array_equal(results[0], results[1])


def test_the_hit_test_covers_the_whole_styled_block():
    doc = make_indexed_doc()
    ctx = _context(doc)[0]
    tool = _outlined(outline_width=3)
    place(tool, ctx, *ANCHOR)
    # The leftmost ink is column 1; three pixels past it is the outline, so the block.
    assert tool._hits_block(ctx, ANCHOR[0] - 2, ANCHOR[1] + 2)
    assert not tool._hits_block(ctx, ANCHOR[0] - 3, ANCHOR[1] + 2)
    # Unstyled, the same press is off the glyph's own box.
    tool.set_option("outline", False)
    tool.options_changed(ctx)
    assert not tool._hits_block(ctx, ANCHOR[0] - 2, ANCHOR[1] + 2)


def test_the_preview_shows_what_an_indexed_commit_lands():
    doc = make_indexed_doc()
    ctx, _, preview = _context(doc)
    tool = _outlined(outline_width=2)
    place(tool, ctx, *ANCHOR)
    shown = preview.last
    tool.commit(ctx)
    landed = doc.layers[0].pixels[shown.rect.slices()]
    np.testing.assert_array_equal(shown.pixels[shown.mask], landed[shown.mask])
    assert (landed[~shown.mask] == BACKGROUND_INDEX).all()


def test_a_styled_layer_mode_preview_composites_against_the_layer():
    doc = _random_rgba_doc()
    doc.layers[0].pixels[..., 3] = 255
    ctx, _, preview = _context(doc)
    tool = _outlined(blend="multiply")
    place(tool, ctx, *ANCHOR)
    shown = preview.last
    tool.commit(ctx)
    landed = doc.layers[0].pixels[shown.rect.slices()]
    np.testing.assert_array_equal(shown.pixels[shown.mask], landed[shown.mask])
    assert not (landed[shown.mask] == np.asarray(OUTLINE_COLOR, dtype=np.uint8)).all()


def test_the_real_strip_shows_the_outline_switch_and_a_plain_opener(qapp):
    """Built offscreen: the Outline checkbox heads the group in the strip
    itself, and its popup button reads "…" and is no switch, since the
    popup leads with Width rather than a BoolOption."""
    from daubed.ui.toolbars import ToolOptionsStrip

    strip = ToolOptionsStrip()
    try:
        tool = TextTool()
        strip.set_tool(tool)
        button = strip.group_buttons["outline"]
        assert button.text() == "…"
        assert not button.isCheckable()
        assert strip.fields["outline"].window() is not button.menu()
        for name in ("outline_width", "outline_position", "outline_corners"):
            assert strip.fields[name].window() is button.menu(), name

        strip.fields["outline"].setChecked(True)
        strip.fields["outline_width"].setValue(4)
        assert tool.option("outline") is True
        assert tool.option("outline_width") == 4
    finally:
        strip.deleteLater()


@pytest.mark.parametrize("blend", ["normal", "multiply", "overwrite"])
def test_hollow_truecolour_text_keeps_the_interior_in_every_blend(blend):
    doc = _random_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx = _context(doc)[0]
    ctx.primary_color = (1, 2, 3, 0)
    pixels = _landed(_outlined(blend=blend), doc, ctx)
    glyph = _glyph_mask()
    np.testing.assert_array_equal(pixels[glyph], before[glyph])
    ring = dilate_mask_cross(glyph, 1) & ~glyph
    assert (pixels[ring] != before[ring]).any()
