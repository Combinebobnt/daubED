"""The Text tool's drop shadow and outer glow: options, greying, storage and
what lands.

Shares the outline tests' fixed glyph (a fake render, so every expected pixel
follows from the styling alone) and their indexed fixture, whose transparent
index is 5 rather than 0.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import text_render
from daubed.core.geometry import Point
from daubed.ops.morphology import _shifted, dilate_mask_cross
from daubed.tools import text_style
from daubed.tools.base import BoolOption
from daubed.tools.text import (
    STYLE_COLOUR_UNAVAILABLE_REASON,
    STYLE_INDEX_UNAVAILABLE_REASON,
    TextTool,
)
from tests.test_text_outline import (
    ANCHOR,
    GLYPH,
    OUTLINE_INDEX,
    _context,
    _glyph_mask,
    _landed,
)
from tests.test_text_tool import (
    BACKGROUND_INDEX,
    H_ONLY,
    PAINT_INDEX,
    SIZE,
    TRANSPARENT_INDEX,
    make_indexed_doc,
    make_rgba_doc,
    place,
)

SHADOW_INDEX = 2
GLOW_INDEX = 4
SHADOW_COLOUR = (5, 6, 7, 255)


@pytest.fixture(autouse=True)
def renders(monkeypatch):
    """`text_render.render` replaced by `GLYPH` at offset (0, 0)."""
    calls = []

    def fake_render(text, face, size, **kwargs):
        calls.append(text)
        return GLYPH.copy(), Point(0, 0)

    monkeypatch.setattr(text_render, "render", fake_render)
    return calls


def _styled(**options) -> TextTool:
    tool = TextTool()
    tool.set_option("shadow_index", SHADOW_INDEX)
    tool.set_option("glow_index", GLOW_INDEX)
    tool.set_option("shadow_colour", SHADOW_COLOUR)
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def _random_rgba_doc():
    doc = make_rgba_doc()
    rng = np.random.default_rng(23)
    doc.layers[0].pixels[:] = rng.integers(0, 256, (SIZE.h, SIZE.w, 4), dtype=np.uint8)
    return doc


# ----------------------------------------------------------------------
# The options
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "group,members",
    [
        (
            "shadow",
            (
                "shadow_x",
                "shadow_y",
                "shadow_blur",
                "shadow_opacity",
                "shadow_colour",
                "shadow_index",
            ),
        ),
        ("glow", ("glow_spread", "glow_radius", "glow_opacity", "glow_colour", "glow_index")),
    ],
)
def test_each_style_is_a_switch_in_the_strip_with_the_rest_behind_a_plain_opener(group, members):
    from daubed.ui.toolbars import strip_items

    items = {option.name: popup for option, popup in strip_items(TextTool().options_schema())}
    assert isinstance(next(o for o in TextTool().options_schema() if o.name == group), BoolOption)
    assert tuple(member.name for member in items[group]) == members
    assert not isinstance(items[group][0], BoolOption)


def test_the_style_defaults():
    tool = TextTool()
    expected = {
        "shadow": False,
        "shadow_x": 2,
        "shadow_y": 2,
        "shadow_blur": 0,
        "shadow_opacity": 100,
        "shadow_colour": (0, 0, 0, 255),
        "shadow_index": 0,
        "glow": False,
        "glow_spread": 1,
        "glow_radius": 4,
        "glow_opacity": 100,
        "glow_colour": (255, 255, 255, 255),
        "glow_index": 0,
    }
    assert {name: tool.option(name) for name in expected} == expected


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_each_pair_greys_the_half_that_does_not_apply(kind):
    doc = make_indexed_doc() if kind == "indexed" else make_rgba_doc()
    tool = _styled()
    greyed, live = (
        (("shadow_colour", "glow_colour"), ("shadow_index", "glow_index"))
        if kind == "indexed"
        else (("shadow_index", "glow_index"), ("shadow_colour", "glow_colour"))
    )
    reason = (
        STYLE_COLOUR_UNAVAILABLE_REASON if kind == "indexed" else STYLE_INDEX_UNAVAILABLE_REASON
    )
    for name in greyed:
        state = tool.option_state(name, doc)
        assert not state.enabled and state.reason == reason, name
        assert state.value == tool.option(name), name
    for name in live:
        assert tool.option_state(name, doc).enabled, name
    for name in greyed + live:
        assert tool.option_state(name, None).enabled, name


def test_a_shadow_colour_and_glow_index_round_trip_through_the_store(tmp_path, qapp):
    """Through the real `WindowSettings` file, pruned as the window writes it,
    and back onto a fresh tool the way the window restores one."""
    from PyQt5.QtCore import QSettings

    from daubed.tools.defaults import owned_options, prune_to_overrides
    from daubed.ui.settings import WindowSettings

    ini = tmp_path / "daubED.ini"
    written = WindowSettings(QSettings(str(ini), QSettings.IniFormat))
    written.tool_defaults = prune_to_overrides(
        {"text": {"shadow_colour": (10, 20, 30, 128), "glow_index": 9, "glow_colour": (255,) * 4}}
    )
    assert written.flush() is True

    stored = WindowSettings(QSettings(str(ini), QSettings.IniFormat)).tool_defaults["text"]
    assert set(stored) == {"shadow_colour", "glow_index"}, "a colour at its default is pruned"
    tool = TextTool()
    owned = {option.name for option in owned_options("text")}
    for name, value in stored.items():
        assert name in owned
        tool.set_option(name, value)
    assert tool.option("shadow_colour") == (10, 20, 30, 128)
    assert tool.option("glow_index") == 9


# ----------------------------------------------------------------------
# The shadow
# ----------------------------------------------------------------------


def test_the_shadow_moves_by_x_right_and_y_down():
    """Revert: flip the sign of Y (red)."""
    doc = make_indexed_doc()
    pixels = _landed(_styled(shadow=True, shadow_x=3, shadow_y=-2), doc)
    glyph = _glyph_mask()
    shadow = _shifted(glyph, -2, 3) & ~glyph
    np.testing.assert_array_equal(pixels == SHADOW_INDEX, shadow)
    assert (pixels[glyph] == PAINT_INDEX).all()


def test_an_indexed_hard_shadow_writes_its_index_on_every_pixel():
    doc = make_indexed_doc()
    pixels = _landed(_styled(shadow=True, shadow_x=4, shadow_y=4, shadow_blur=0), doc)
    glyph = _glyph_mask()
    shadow = _shifted(glyph, 4, 4) & ~glyph
    assert shadow.sum() > 10
    assert (pixels[shadow] == SHADOW_INDEX).all()
    assert (pixels[~(glyph | shadow)] == BACKGROUND_INDEX).all()


def test_the_shadow_lands_under_the_fill_and_the_outline():
    """Revert: stack the shadow above the outline and the fill (red)."""
    doc = make_indexed_doc()
    tool = _styled(outline=True, shadow=True, shadow_x=1, shadow_y=1)
    pixels = _landed(tool, doc)
    glyph = _glyph_mask()
    ring = dilate_mask_cross(glyph, 1) & ~glyph
    shadow = _shifted(glyph | ring, 1, 1)
    assert (shadow & glyph).any() and (shadow & ring).any()
    assert (pixels[glyph] == PAINT_INDEX).all()
    assert (pixels[ring] == OUTLINE_INDEX).all()
    np.testing.assert_array_equal(pixels == SHADOW_INDEX, shadow & ~(glyph | ring))


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_transparent_shadow_leaves_the_text_unstyled(kind):
    results = []
    for shadow in (False, True):
        doc = make_indexed_doc() if kind == "indexed" else _random_rgba_doc()
        ctx = _context(doc)[0]
        tool = _styled(shadow=shadow, shadow_index=TRANSPARENT_INDEX, shadow_colour=(9, 9, 9, 0))
        place(tool, ctx, *ANCHOR)
        assert tool._styled is None
        tool.commit(ctx)
        results.append(doc.layers[0].pixels.copy())
    np.testing.assert_array_equal(results[0], results[1])


def test_a_mirror_reverses_the_shadows_x_offset():
    doc = make_indexed_doc()
    ctx = _context(doc)[0]
    ctx.symmetry = H_ONLY
    pixels = _landed(_styled(shadow=True, shadow_x=3, shadow_y=0), doc, ctx)
    np.testing.assert_array_equal(pixels, np.flip(pixels, axis=1))
    glyph = _glyph_mask()
    primary = _shifted(glyph, 0, 3) & ~glyph
    np.testing.assert_array_equal(
        (pixels == SHADOW_INDEX)[:, : SIZE.w // 2], primary[:, : SIZE.w // 2]
    )
    # The copy's shadow sits left of the copy's glyph.
    mirrored = np.flip(glyph, axis=1)
    np.testing.assert_array_equal(
        (pixels == SHADOW_INDEX)[:, SIZE.w // 2 :],
        (_shifted(mirrored, 0, -3) & ~mirrored)[:, SIZE.w // 2 :],
    )


def _knocked_out(doc):
    """Hollow hard text whose only style, a shadow straight under it, the
    letters knock out entirely: styled, with no pass left to land."""
    ctx = _context(doc)[0]
    ctx.palette_index = TRANSPARENT_INDEX
    tool = _styled(shadow=True, shadow_x=0, shadow_y=0, shadow_blur=0)
    place(tool, ctx, *ANCHOR)
    assert tool.is_live and tool._styled is not None and not tool._styled.passes
    return tool, ctx


def test_text_with_every_pass_knocked_out_still_hit_tests_its_glyph_box():
    """Revert: hit-test the empty styled block (red)."""
    tool, ctx = _knocked_out(make_indexed_doc())
    h, w = GLYPH.shape
    assert tool._hits_block(ctx, ANCHOR[0] + 1, ANCHOR[1] + 1)
    assert tool._hits_block(ctx, ANCHOR[0] + w - 1, ANCHOR[1] + h - 1)
    assert not tool._hits_block(ctx, ANCHOR[0] + w, ANCHOR[1])
    assert tool.stop_typing(ctx) is True  # placed: a press in the box drags it
    tool.on_press(ctx, ANCHOR[0] + 1, ANCHOR[1] + 1)
    tool.on_move(ctx, ANCHOR[0] + 4, ANCHOR[1] + 3)
    tool.on_release(ctx, ANCHOR[0] + 4, ANCHOR[1] + 3)
    assert tool._anchor == (ANCHOR[0] + 3, ANCHOR[1] + 2)
    assert tool._block(ctx).rect == tool._block_rect() and not tool._block(ctx).mask.any()


def test_text_with_every_pass_knocked_out_says_it_places_nothing():
    """Revert: drop the empty-stack branch of the hint (red)."""
    from daubed.tools.text import TRANSPARENT_NO_INK_HINT

    doc = make_indexed_doc()
    tool, ctx = _knocked_out(doc)
    tool.stop_typing(ctx)
    assert tool._hint(ctx) == TRANSPARENT_NO_INK_HINT
    before = doc.layers[0].pixels.copy()
    tool.commit(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.undo_items()


def test_the_styled_block_holds_the_stack_not_the_layer_mode_composite():
    """`_block`, as for unstyled text, is the source; only the shown block
    composites a layer mode. Revert: composite in `_block` too (red)."""
    doc = make_rgba_doc()
    ctx = _context(doc)[0]
    tool = _styled(outline=True, blend="multiply")
    place(tool, ctx, *ANCHOR)
    block = tool._block(ctx)
    shown = tool._shown_block(ctx)
    stacked = text_style.stack(
        list(tool._styled.coverages()), [p.paint.value for p in tool._styled.passes]
    )
    np.testing.assert_array_equal(block.pixels, stacked.source())
    assert not np.array_equal(shown.pixels[shown.mask], block.pixels[block.mask])


def test_the_hit_test_reaches_into_the_shadow():
    """Pressing inside the shadow, clear of the glyph and its outline, hits
    the block. Revert: hit-test the glyph's own box (red)."""
    doc = make_indexed_doc()
    ctx = _context(doc)[0]
    tool = _styled(outline=True, shadow=True, shadow_x=6, shadow_y=0)
    place(tool, ctx, *ANCHOR)
    # Row 3: glyph columns 1..2, its outline 0..3, the shadow of that 6..9.
    x, y = ANCHOR[0] + 8, ANCHOR[1] + 3
    tool.commit(ctx)
    assert doc.layers[0].pixels[y, x] == SHADOW_INDEX
    doc.history.undo(doc)
    place(tool, ctx, *ANCHOR)
    assert tool._hits_block(ctx, x, y)
    assert not tool._hits_block(ctx, ANCHOR[0] + 13, y)


# ----------------------------------------------------------------------
# The glow
# ----------------------------------------------------------------------


def test_an_indexed_glow_stipples_its_soft_ring():
    doc = make_indexed_doc()
    pixels = _landed(_styled(glow=True, glow_spread=0, glow_radius=4), doc)
    glyph = _glyph_mask()
    ring = dilate_mask_cross(glyph, 4) & ~glyph
    hits = (pixels == GLOW_INDEX) & ring
    assert 0 < hits.sum() < ring.sum()
    assert (pixels[glyph] == PAINT_INDEX).all()
    assert not ((pixels == GLOW_INDEX) & glyph).any()


def test_a_truecolour_glow_softens_with_distance():
    doc = make_rgba_doc()
    doc.layers[0].pixels[:] = 0
    ctx = _context(doc)[0]
    pixels = _landed(_styled(glow=True, glow_spread=0, glow_radius=4), doc, ctx)
    row = ANCHOR[1] + 2
    left = ANCHOR[0] + 1
    halo = [pixels[row, left - step] for step in (1, 2, 3)]
    assert halo[0][3] > halo[1][3] > halo[2][3] > 0
    for pixel in halo:
        assert (pixel[:3] == (255, 255, 255)).all()


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_every_style_at_once_is_one_history_item_that_undoes_exactly(kind):
    doc = make_indexed_doc() if kind == "indexed" else _random_rgba_doc()
    before = doc.layers[0].pixels.copy()
    tool = _styled(outline=True, shadow=True, shadow_blur=2, glow=True)
    pixels = _landed(tool, doc).copy()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)


def test_a_stored_index_past_a_short_palette_is_clamped_to_its_last_entry():
    """The fixture palette has 8 entries; an index picked on a longer one
    must not land a pixel outside it."""
    doc = make_indexed_doc()
    assert len(doc.palette) == 8
    pixels = _landed(_styled(shadow=True, shadow_index=200, shadow_x=4, shadow_y=4), doc)
    glyph = _glyph_mask()
    shadow = _shifted(glyph, 4, 4) & ~glyph
    assert (pixels[shadow] == 7).all()
    assert pixels.max() < 8


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_the_real_strip_puts_shadow_and_glow_behind_plain_openers(qapp, kind):
    """Built offscreen: each head checkbox sits in the strip, its "…" button
    is no switch, and the colour half that does not apply is greyed."""
    from daubed.ui.toolbars import ToolOptionsStrip

    doc = make_indexed_doc() if kind == "indexed" else make_rgba_doc()
    strip = ToolOptionsStrip()
    try:
        tool = TextTool()
        strip.set_document(doc)
        strip.set_tool(tool)
        for group in ("shadow", "glow"):
            button = strip.group_buttons[group]
            assert button.text() == "…" and not button.isCheckable(), group
            assert strip.fields[group].window() is not button.menu(), group
            assert strip.fields[f"{group}_colour"].window() is button.menu(), group
            colour_live = kind == "rgba"
            assert strip.fields[f"{group}_colour"].isEnabled() is colour_live, group
            assert strip.fields[f"{group}_index"].isEnabled() is not colour_live, group
        strip.fields["shadow"].setChecked(True)
        strip.fields["glow_radius"].setValue(9)
        assert tool.option("shadow") is True and tool.option("glow_radius") == 9
    finally:
        strip.deleteLater()
