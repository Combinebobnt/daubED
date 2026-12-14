"""The flood fill.

**The fixture this file is really built around has two fully-transparent
palette indices.** Every other indexed fixture in the suite has exactly one,
at index 0, which is the same blind spot that once let an index-0 bug ship
green, and with one transparent index the premultiplied matching rule is
indistinguishable from plain equality. Real sprite sets hold files with
two, so this is a real case rather than a contrived one, and it is the
only thing in the suite that tests the decision at all.
"""

from __future__ import annotations

import dataclasses
import itertools
import time

import numpy as np
import pytest

from daubed.core.colour_match import tolerance_to_limit
from daubed.core.document import Document
from daubed.core.geometry import (
    MAX_FILL_SEEDS,
    MAX_SYMMETRY_COPIES,
    NO_SYMMETRY,
    MirrorAxes,
    Rect,
    Size,
    Symmetry,
    bounding_rect_of_mask,
    mirror_flips,
    mirror_rect,
)
from daubed.core.history import commands
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.history.scratch import CLONE_THRESHOLD_BYTES
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through, composite_blend
from daubed.tools.base import MOD_SECONDARY, MOD_SHIFT, OptionState, ToolContext
from daubed.tools.fill import (
    ALPHA_MODE_OPTION,
    ALPHA_MODE_PREMULTIPLIED,
    ALPHA_MODE_STRAIGHT,
    CHANNEL_LIMIT_OPTIONS,
    FILL_REMEDY,
    FILL_WRITES_NOTE,
    HUE_TOLERANCE_OPTION,
    MATCH_CONTIGUOUS,
    MATCH_GLOBAL,
    PER_CHANNEL_OPTION,
    TOLERANCE_OPTION,
    FillTool,
    flood_region,
    matching_pixels,
    matching_value,
    writes_anything,
)
from daubed.tools.paint_options import blend_option
from daubed.tools.select import WandSelectTool
from daubed.tools.stroke import copy_limit_refusal
from tests.test_tools import (
    MIRROR_SIZES,
    SYMMETRIES,
    changed_cells,
    mirror_faults,
    near_half,
)
from tests.test_tools import PAINT_INDEX as TOOLS_PAINT_INDEX
from tests.test_tools import SECONDARY_INDEX as TOOLS_SECONDARY_INDEX
from tests.test_tools import TRANSPARENT_INDEX as TOOLS_TRANSPARENT_INDEX
from tests.test_tools import context_for as tools_context_for
from tests.test_tools import make_palette as tools_palette

SIZE = Size(10, 8)

#: Two fully transparent indices with *different* colour channels, which is
#: what makes them distinguishable under one rule and identical under the
#: other. Neither is 0, so a numpy-blank layer cannot stand in for either.
CLEAR_A = 2
CLEAR_B = 3
BACKGROUND = 1
PAINT = 7
PAINT_COLOR = (12, 200, 90, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)


def make_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17 + 3, 255 - i * 11, i * 5 + 1, 255)
    entries[CLEAR_A, 3] = 0
    entries[CLEAR_B, 3] = 0
    return Palette(entries=entries, trns_length=8)


def make_indexed_doc() -> Document:
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.full((SIZE.h, SIZE.w), BACKGROUND, dtype=np.uint8))
        ],
        palette=make_palette(),
    )


def make_rgba_doc() -> Document:
    return Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(
                pixels=np.full((SIZE.h, SIZE.w, 4), BACKGROUND_COLOR, dtype=np.uint8)
            )
        ],
    )


class Recorder:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


def context_for(doc: Document):
    recorder = Recorder()
    ctx = ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=PAINT,
        primary_color=PAINT_COLOR,
    )
    return ctx, recorder


def filled_mask(doc: Document) -> np.ndarray:
    pixels = doc.layers[0].pixels
    if doc.kind is PixelKind.INDEX8:
        return pixels == PAINT
    return (pixels == np.array(PAINT_COLOR, dtype=np.uint8)).all(axis=2)


DOC_MAKERS = {"indexed": make_indexed_doc, "rgba": make_rgba_doc}


# ----------------------------------------------------------------------
# The fixture is not hollow
# ----------------------------------------------------------------------


def test_the_two_transparent_indices_differ_in_their_colour_channels():
    """If they did not, the two matching rules would be indistinguishable and
    this whole file would be testing nothing about the decision."""
    palette = make_palette()
    assert not palette.opaque_lut[CLEAR_A]
    assert not palette.opaque_lut[CLEAR_B]
    assert not np.array_equal(palette.entries[CLEAR_A], palette.entries[CLEAR_B])


def test_the_paint_value_differs_from_everything_it_could_hide_behind():
    assert PAINT not in (0, BACKGROUND, CLEAR_A, CLEAR_B)
    assert PAINT_COLOR != BACKGROUND_COLOR


# ----------------------------------------------------------------------
# The premultiplied rule: the decision behind the default
# ----------------------------------------------------------------------


def test_a_fill_crosses_the_boundary_between_two_transparent_indices():
    """The decision, seen: two indices that are both invisible are the same
    region as far as a fill is concerned, so filling a sprite's empty surround
    does not stop dead at a boundary nobody can see."""
    doc = make_indexed_doc()
    doc.layers[0].pixels[:, :5] = CLEAR_A
    doc.layers[0].pixels[:, 5:] = CLEAR_B
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    assert filled_mask(doc).all()


def test_a_transparent_pixel_does_not_match_an_opaque_one():
    """The rule is about alpha, not about ignoring colour altogether."""
    doc = make_indexed_doc()
    doc.layers[0].pixels[:, :5] = CLEAR_A
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[:, :5].all()
    assert not filled[:, 5:].any()


def test_an_opaque_fill_does_not_leak_into_transparent_pixels():
    """The converse, and the one that would corrupt a sprite: an opaque region
    must not spill through the transparent surround it happens to abut."""
    doc = make_indexed_doc()
    doc.layers[0].pixels[:, 5:] = CLEAR_A
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[:, :5].all()
    assert not filled[:, 5:].any()


def test_transparent_rgba_pixels_match_regardless_of_their_colour_channels():
    """The same rule on the truecolour side, where a transparent pixel can
    carry any RGB at all."""
    doc = make_rgba_doc()
    doc.layers[0].pixels[:, :5] = (255, 255, 255, 0)
    doc.layers[0].pixels[:, 5:] = (0, 0, 0, 0)
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    assert filled_mask(doc).all()


# ----------------------------------------------------------------------
# The alpha_mode option: the discriminating case, both ways
# ----------------------------------------------------------------------


def test_the_default_alpha_mode_is_premultiplied():
    """Every test above presses with a fresh `FillTool()` and never touches
    the option, so the default has to be the one they are all actually
    exercising."""
    assert FillTool().option(ALPHA_MODE_OPTION) == ALPHA_MODE_PREMULTIPLIED


def test_straight_mode_stops_dead_at_the_boundary_between_two_transparent_indices():
    """The mirror of `test_a_fill_crosses_the_boundary_between_two_transparent_indices`,
    same fixture, opposite mode, opposite answer. This is a real case: real
    sprite sets hold files carrying two zero-alpha palette indices,
    and premultiplied against straight is exactly what decides whether a fill
    started on one side reaches the other."""
    doc = make_indexed_doc()
    doc.layers[0].pixels[:, :5] = CLEAR_A
    doc.layers[0].pixels[:, 5:] = CLEAR_B
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT)

    tool.on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[:, :5].all()
    assert not filled[:, 5:].any()


def test_straight_mode_compares_indices_not_looked_up_palette_colour():
    """Straight does not make an indexed fill start comparing palette *RGB*:
    it stays index equality, the same relation the opaque case already uses,
    with only the transparent-pixel widening turned off. So two indices that
    happen to carry identical palette entries still do not match each other
    under Straight, only under Premultiplied's widening (and only then
    because both are transparent, not because their colours agree): at
    tolerance 0 the relation is index equality, and `alpha_mode` must not
    smuggle a palette-colour comparison in sideways.
    """
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17 + 3, 255 - i * 11, i * 5 + 1, 255)
    # CLEAR_B's whole entry equals CLEAR_A's: the two indices are now literal
    # duplicates including alpha, yet still different indices.
    entries[CLEAR_A, 3] = 0
    entries[CLEAR_B] = entries[CLEAR_A]
    palette = Palette(entries=entries, trns_length=8)
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((SIZE.h, SIZE.w), BACKGROUND, dtype=np.uint8))],
        palette=palette,
    )
    doc.layers[0].pixels[:, :5] = CLEAR_A
    doc.layers[0].pixels[:, 5:] = CLEAR_B
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT)

    tool.on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[:, :5].all()
    assert not filled[:, 5:].any()


def test_straight_mode_does_not_match_transparent_rgba_pixels_of_different_colour():
    """The truecolour side of the same discriminating case."""
    doc = make_rgba_doc()
    doc.layers[0].pixels[:, :5] = (255, 255, 255, 0)
    doc.layers[0].pixels[:, 5:] = (0, 0, 0, 0)
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT)

    tool.on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[:, :5].all()
    assert not filled[:, 5:].any()


# ----------------------------------------------------------------------
# Contiguity
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_fill_stops_at_a_wall_and_does_not_reach_the_far_side(kind):
    doc = DOC_MAKERS[kind]()
    wall = 4 if kind == "indexed" else (9, 9, 9, 255)
    doc.layers[0].pixels[:, 5] = wall
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[:, :5].all()
    assert not filled[:, 5:].any()


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_fill_reaches_round_a_wall_that_does_not_span_the_document(kind):
    """4-connected and genuinely contiguous, not a bounding-box shortcut."""
    doc = DOC_MAKERS[kind]()
    wall = 4 if kind == "indexed" else (9, 9, 9, 255)
    doc.layers[0].pixels[: SIZE.h - 1, 5] = wall
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[0, SIZE.w - 1]  # round the bottom of the wall and back up


def test_a_fill_is_four_connected_not_eight():
    """Diagonally touching regions are separate. Worth pinning: an 8-connected
    fill leaks through a 1px diagonal seam, which on a sprite reads as the fill
    escaping the outline."""
    doc = make_indexed_doc()
    pixels = doc.layers[0].pixels
    pixels[:] = 4
    pixels[1, 1] = BACKGROUND
    pixels[2, 2] = BACKGROUND
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[1, 1]
    assert not filled[2, 2]


# ----------------------------------------------------------------------
# Shift at the press: every matching pixel, connected or not
# ----------------------------------------------------------------------
#
# Shared with the wand's and the window's Shift tests. 3x3 islands on a grey
# background: A and B hold one colour and touch nothing alike, C sits 20
# steps off it in red (10 % joins it, 0 % and 1 % do not), D is a far green.
# E and F are empty slots a test may fill. The transparent index is 5.

ISLANDS_SIZE = Size(20, 12)
ISLAND_BACK = 1
ISLAND = 2
ISLAND_NEAR = 3
ISLAND_OTHER = 4
ISLAND_CLEAR = 5
ISLAND_DUP = 6
ISLAND_CLEAR_B = 7
ISLAND_PAINT = 8
ISLAND_NEW = 9
SLOT_A = Rect(2, 2, 3, 3)
SLOT_B = Rect(14, 7, 3, 3)
SLOT_C = Rect(14, 2, 3, 3)
SLOT_D = Rect(2, 7, 3, 3)
SLOT_E = Rect(8, 2, 3, 3)
SLOT_F = Rect(8, 7, 3, 3)
ISLAND_PRESS = (3, 3)
#: Joins C to A and B, and nothing else.
ISLAND_NEAR_PERCENT = 10


def islands_palette() -> Palette:
    entries = np.zeros((10, 4), dtype=np.uint8)
    entries[:] = (200, 200, 200, 255)
    entries[ISLAND] = (100, 20, 20, 255)
    entries[ISLAND_NEAR] = (120, 20, 20, 255)
    entries[ISLAND_OTHER] = (20, 100, 20, 255)
    entries[ISLAND_CLEAR] = (0, 0, 0, 0)
    entries[ISLAND_DUP] = entries[ISLAND]
    entries[ISLAND_CLEAR_B] = (60, 70, 80, 0)
    entries[ISLAND_PAINT] = PAINT_COLOR
    entries[ISLAND_NEW] = (5, 6, 7, 255)
    return Palette(entries=entries, trns_length=10)


def islands_doc(kind: str, extra=(), layers: int = 1) -> Document:
    """The four islands, plus each `(rect, index)` in `extra`."""
    indices = np.full((ISLANDS_SIZE.h, ISLANDS_SIZE.w), ISLAND_BACK, dtype=np.uint8)
    layout = [(SLOT_A, ISLAND), (SLOT_B, ISLAND), (SLOT_C, ISLAND_NEAR), (SLOT_D, ISLAND_OTHER)]
    for rect, index in (*layout, *extra):
        indices[rect.slices()] = index
    palette = islands_palette()
    if kind == "indexed":
        return Document(
            size=ISLANDS_SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=indices.copy(), name=f"L{i}") for i in range(layers)],
            palette=palette,
        )
    return Document(
        size=ISLANDS_SIZE,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=palette.entries[indices].copy(), name=f"L{i}") for i in range(layers)
        ],
    )


def island_cells(*rects) -> np.ndarray:
    out = np.zeros((ISLANDS_SIZE.h, ISLANDS_SIZE.w), dtype=bool)
    for rect in rects:
        out[rect.slices()] = True
    return out


def island_value(kind: str, index: int):
    return index if kind == "indexed" else tuple(int(c) for c in islands_palette().entries[index])


def islands_ctx(doc: Document, **fields):
    recorder = Recorder()
    ctx = ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=ISLAND_PAINT,
        primary_color=PAINT_COLOR,
    )
    for name, value in fields.items():
        setattr(ctx, name, value)
    return ctx, recorder


def island_filled(before: np.ndarray, region: np.ndarray, kind: str, index=ISLAND_PAINT):
    """`before` with `region` holding `index`'s value: exactly what a hard fill writes."""
    after = before.copy()
    after[region] = island_value(kind, index)
    return after


def test_the_islands_fixture_is_not_hollow():
    """A and B match and are apart; C is 20 steps off them and D far; the
    transparent index is not 0."""
    for kind in sorted(DOC_MAKERS):
        doc = islands_doc(kind)
        assert flood_region(matching_pixels(doc.layers[0], 3, 3, doc.palette), 3, 3).sum() == 9
        assert matching_pixels(doc.layers[0], 3, 3, doc.palette).sum() == 18
    entries = islands_palette().entries
    assert int(np.abs(entries[ISLAND].astype(int) - entries[ISLAND_NEAR]).max()) == 20
    assert entries[ISLAND_CLEAR, 3] == 0 and ISLAND_CLEAR != 0


# Control: dropping the Shift condition from on_press filled A alone; red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_shift_fills_every_matching_island_where_a_plain_click_fills_its_own(kind):
    """Plain: A only. Shift: A and B, never C or D, the chosen value exactly,
    one history item that undo clears and redo restores."""
    for modifiers, region in ((0, island_cells(SLOT_A)), (MOD_SHIFT, island_cells(SLOT_A, SLOT_B))):
        doc = islands_doc(kind)
        before = doc.layers[0].pixels.copy()
        ctx, _ = islands_ctx(doc)
        FillTool().on_press(ctx, *ISLAND_PRESS, modifiers)
        after = doc.layers[0].pixels.copy()
        np.testing.assert_array_equal(after, island_filled(before, region, kind))
        assert len(doc.history.undo_items()) == 1
        assert doc.history.undo_description == "Fill"
        doc.history.undo(doc)
        np.testing.assert_array_equal(doc.layers[0].pixels, before)
        doc.history.redo(doc)
        np.testing.assert_array_equal(doc.layers[0].pixels, after)


# Control: ignoring the stored Match in `_rerun_inputs` filled A alone under
# Global; red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_match_global_fills_every_matching_island_with_or_without_shift(kind):
    """Match defaults to Contiguous; on Global a plain press takes A and B as
    a Shift press does, and Shift on top changes nothing (it only widens)."""
    assert FillTool().option("match") == MATCH_CONTIGUOUS
    for modifiers in (0, MOD_SHIFT):
        doc = islands_doc(kind)
        before = doc.layers[0].pixels.copy()
        ctx, _ = islands_ctx(doc)
        tool = FillTool()
        tool.set_option("match", MATCH_GLOBAL)
        tool.on_press(ctx, *ISLAND_PRESS, modifiers)
        _assert_pixels(doc, island_filled(before, island_cells(SLOT_A, SLOT_B), kind))
        assert len(doc.history.undo_items()) == 1


# Control: leaving Match out of `_rerun_inputs` made both re-tunes decline;
# taking the keyboard's Shift instead of the press's let the Shift fill narrow.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_match_edit_re_tunes_the_fill_but_never_narrows_a_shift_fill(kind):
    """A plain fill of A widens to A and B on Global and back to A on
    Contiguous, in one undo step. A Shift fill stays A and B whatever Match
    is set to after it, and such an edit declines without touching anything."""
    doc = islands_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = islands_ctx(doc)
    tool = FillTool()
    tool.on_press(ctx, *ISLAND_PRESS, 0)
    tool.on_release(ctx, *ISLAND_PRESS, 0)
    for match, region in (
        (MATCH_GLOBAL, island_cells(SLOT_A, SLOT_B)),
        (MATCH_CONTIGUOUS, island_cells(SLOT_A)),
    ):
        tool.set_option("match", match)
        assert tool.rerun_last(ctx) is True, match
        _assert_pixels(doc, island_filled(before, region, kind))
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    _assert_pixels(doc, before)

    doc = islands_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = islands_ctx(doc)
    tool = FillTool()
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    tool.on_release(ctx, *ISLAND_PRESS, 0)
    revision = doc.layers[0].revision
    for match in (MATCH_GLOBAL, MATCH_CONTIGUOUS):
        tool.set_option("match", match)
        assert tool.rerun_last(ctx) is False, match
    _assert_pixels(doc, island_filled(before, island_cells(SLOT_A, SLOT_B), kind))
    assert doc.layers[0].revision == revision


# Control: testing the press's Shift alone in the seed guard refused; red.
def test_match_global_is_not_held_to_the_seed_limit(monkeypatch):
    from daubed.tools import fill as fill_module

    over = SHIFT_SYMMETRIES["over the limit"]
    monkeypatch.setattr(fill_module, "MAX_FILL_SEEDS", over.copy_bound(ISLANDS_SIZE, 0) - 1)
    doc = islands_doc("indexed")
    before = doc.layers[0].pixels.copy()
    messages = []
    ctx, _ = islands_ctx(doc, symmetry=over, show_status=messages.append)
    tool = FillTool()
    tool.set_option("match", MATCH_GLOBAL)
    tool.on_press(ctx, *ISLAND_PRESS)
    assert messages == []
    _assert_pixels(doc, island_filled(before, island_cells(SLOT_A, SLOT_B), "indexed"))


# Control: dropping the seed guard from `rerun_last` seeded every copy; red.
def test_a_re_tune_back_to_contiguous_past_the_seed_limit_refuses(monkeypatch):
    """A Global press past the (lowered) limit, then Match to Contiguous: the
    re-tune declines with the press's refusal, floods nothing and leaves the
    global fill as it was."""
    from daubed.tools import fill as fill_module

    over = SHIFT_SYMMETRIES["over the limit"]
    bound = over.copy_bound(ISLANDS_SIZE, 0)
    monkeypatch.setattr(fill_module, "MAX_FILL_SEEDS", bound - 1)
    doc = islands_doc("indexed")
    before = doc.layers[0].pixels.copy()
    messages = []
    ctx, _ = islands_ctx(doc, symmetry=over, show_status=messages.append)
    tool = FillTool()
    tool.set_option("match", MATCH_GLOBAL)
    tool.on_press(ctx, *ISLAND_PRESS)
    tool.on_release(ctx, *ISLAND_PRESS, 0)
    filled = island_filled(before, island_cells(SLOT_A, SLOT_B), "indexed")
    _assert_pixels(doc, filled)

    floods = _counting(monkeypatch, "flood_from_seeds")
    tool.set_option("match", MATCH_CONTIGUOUS)
    assert tool.rerun_last(ctx) is False
    assert floods == []
    assert messages == [copy_limit_refusal(bound, bound - 1, "a fill", FILL_REMEDY)]
    _assert_pixels(doc, filled)
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_secondary_shift_fill_writes_the_secondary_value_over_every_match(kind):
    doc = islands_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = islands_ctx(
        doc, secondary_index=ISLAND_NEW, secondary_color=island_value("rgba", ISLAND_NEW)
    )
    FillTool().on_press(ctx, *ISLAND_PRESS, MOD_SHIFT | MOD_SECONDARY)
    _assert_pixels(
        doc, island_filled(before, island_cells(SLOT_A, SLOT_B), kind, ISLAND_NEW)
    )


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_shift_fill_stays_inside_the_selection_and_may_start_outside_it(kind):
    """The selection ends two columns into B and C: a Shift press in A or in
    B's unselected column fills A and B's selected part alone. Over a
    selection holding no match it records and redraws nothing."""
    selected = Rect(0, 0, 16, ISLANDS_SIZE.h)
    expected_cells = island_cells(SLOT_A, SLOT_B) & island_cells(selected)
    for press in (ISLAND_PRESS, (16, 8)):
        doc = islands_doc(kind)
        doc.selection = Selection.from_rect(selected)
        before = doc.layers[0].pixels.copy()
        ctx, _ = islands_ctx(doc)
        FillTool().on_press(ctx, *press, MOD_SHIFT)
        np.testing.assert_array_equal(
            doc.layers[0].pixels, island_filled(before, expected_cells, kind)
        )
        assert len(doc.history.undo_items()) == 1

    doc = islands_doc(kind)
    doc.selection = Selection.from_rect(Rect(6, 0, 6, ISLANDS_SIZE.h))
    before = doc.layers[0].pixels.copy()
    ctx, recorder = islands_ctx(doc)
    FillTool().on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert recorder.calls == []
    assert doc.layers[0].revision == 0


def test_shift_is_read_at_the_press_alone_and_no_fill_option_records_it():
    """Shift let go before the release keeps the press global; the next plain
    press is local again; Shift arriving after a plain press changes nothing.
    The stored options are the same throughout, Match staying Contiguous."""
    tool = FillTool()
    stored = tool.options
    assert stored["match"] == MATCH_CONTIGUOUS

    doc = islands_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = islands_ctx(doc)
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    tool.on_release(ctx, *ISLAND_PRESS, 0)
    np.testing.assert_array_equal(
        doc.layers[0].pixels, island_filled(before, island_cells(SLOT_A, SLOT_B), "indexed")
    )

    for later in (0, MOD_SHIFT):
        doc = islands_doc("indexed")
        before = doc.layers[0].pixels.copy()
        ctx, _ = islands_ctx(doc)
        tool.on_press(ctx, *ISLAND_PRESS, 0)
        tool.on_move(ctx, 4, 4, later)
        tool.on_release(ctx, 4, 4, later)
        np.testing.assert_array_equal(
            doc.layers[0].pixels, island_filled(before, island_cells(SLOT_A), "indexed")
        )
    assert tool.options == stored


def _shift_matches(tool_name: str, kind: str, press, extra=(), **options) -> np.ndarray:
    """What a Shift press at `press` takes: the Fill's changed cells, or the
    wand's selected ones, after `options`."""
    doc = islands_doc(kind, extra)
    before = doc.layers[0].pixels.copy()
    ctx, _ = islands_ctx(doc)
    tool = FillTool() if tool_name == "fill" else WandSelectTool()
    for name, value in options.items():
        tool.set_option(name, value)
    tool.on_press(ctx, *press, MOD_SHIFT)
    tool.on_release(ctx, *press, MOD_SHIFT)
    if tool_name == "wand":
        if doc.selection is None:
            return np.zeros((ISLANDS_SIZE.h, ISLANDS_SIZE.w), dtype=bool)
        return doc.selection.to_mask(doc.size)
    after = doc.layers[0].pixels
    changed = changed_cells(before, after)
    # The chosen value itself, never a recoloured or requantised match.
    assert (after[changed] == np.asarray(island_value(kind, ISLAND_PAINT))).all()
    return changed


@pytest.mark.parametrize("tool_name", ["fill", "wand"])
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_shift_keeps_the_matching_rules_and_only_drops_connectivity(kind, tool_name):
    """A duplicate-colour index in E stays apart at 0 % on an indexed image
    and joins at 1 %, where C does not; 10 % joins C and never D or the grey;
    Per channel by hue joins the red C and no grey or green. Two different
    transparent values in E and F join under Premultiplied and not Straight."""
    dup = ((SLOT_E, ISLAND_DUP),)
    a_b = island_cells(SLOT_A, SLOT_B)
    e = island_cells(SLOT_E)
    c = island_cells(SLOT_C)
    failures = []

    def check(label, got, expected):
        if not np.array_equal(got, expected):
            failures.append(label)

    at_zero = a_b | e if kind == "rgba" else a_b  # a truecolour duplicate is the colour
    check("dup at 0", _shift_matches(tool_name, kind, ISLAND_PRESS, dup), at_zero)
    check("dup at 1", _shift_matches(tool_name, kind, ISLAND_PRESS, dup, tolerance=1), a_b | e)
    check(
        "near at 10",
        _shift_matches(tool_name, kind, ISLAND_PRESS, tolerance=ISLAND_NEAR_PERCENT),
        a_b | c,
    )
    check(
        "per channel hue",
        _shift_matches(tool_name, kind, ISLAND_PRESS, per_channel=True),
        a_b | c,
    )
    clears = ((SLOT_E, ISLAND_CLEAR), (SLOT_F, ISLAND_CLEAR_B))
    check(
        "premultiplied",
        _shift_matches(tool_name, kind, (9, 3), clears),
        e | island_cells(SLOT_F),
    )
    check(
        "straight",
        _shift_matches(tool_name, kind, (9, 3), clears, alpha_mode=ALPHA_MODE_STRAIGHT),
        e,
    )
    assert not failures, failures


# Control: invalidating before the touch named the revision before it; red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_shift_fill_and_its_narrowing_re_tune_invalidate_every_changed_cell(kind):
    """At 10 % the press fills A, B and C; back at 0 % the re-tune puts C
    back. Each time the invalidated rects cover every changed cell and name
    the touched layer at its final revision."""
    doc = islands_doc(kind)
    before = doc.layers[0].pixels.copy()
    seen = []
    ctx, _ = islands_ctx(
        doc, invalidate=lambda rect, layer: seen.append((rect, layer, layer.revision))
    )
    tool = FillTool()
    tool.set_option(TOLERANCE_OPTION, ISLAND_NEAR_PERCENT)
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    layer = doc.layers[0]
    changed = changed_cells(before, layer.pixels)
    np.testing.assert_array_equal(changed, island_cells(SLOT_A, SLOT_B, SLOT_C))
    covered = _rects_mask([rect for rect, _, _ in seen], doc.size)
    assert (covered | ~changed).all()
    assert all(named is layer and rev == layer.revision for _, named, rev in seen)

    seen.clear()
    filled = layer.pixels.copy()
    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is True
    np.testing.assert_array_equal(
        layer.pixels, island_filled(before, island_cells(SLOT_A, SLOT_B), kind)
    )
    covered = _rects_mask([rect for rect, _, _ in seen], doc.size)
    assert (covered | ~changed_cells(filled, layer.pixels)).all()
    assert all(named is layer and rev == layer.revision for _, named, rev in seen)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(layer.pixels, before)


# ----------------------------------------------------------------------
# The selection bounds it
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_fill_cannot_escape_the_selection(kind):
    doc = DOC_MAKERS[kind]()
    doc.selection = Selection.from_rect(Rect(2, 2, 4, 3))
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 3, 3)
    filled = filled_mask(doc)
    assert filled[2:5, 2:6].all()
    assert filled.sum() == 12


def test_a_fill_seeded_outside_the_selection_does_nothing():
    doc = make_indexed_doc()
    doc.selection = Selection.from_rect(Rect(2, 2, 4, 3))
    ctx, recorder = context_for(doc)

    FillTool().on_press(ctx, 8, 7)
    assert not filled_mask(doc).any()
    assert not doc.history.can_undo
    assert recorder.calls == []


def test_a_selection_can_split_one_region_into_two():
    """The selection bounds the *search*, not just the result: a fill inside
    the left half must not reappear on the right."""
    doc = make_indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 4, SIZE.h))
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[:, :4].all()
    assert not filled[:, 4:].any()


# ----------------------------------------------------------------------
# Refusals, and what is not recorded
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_filling_a_region_with_what_it_already_holds_records_nothing(kind):
    """An undo step that does nothing when taken is worse than no step.

    Both kinds, because they are different comparisons: an indexed layer
    compares one uint8 per pixel, and a truecolour one compares a whole quad
    against a broadcast row. Covering only the indexed side would leave the
    branch that actually needs the broadcasting untested."""
    doc = DOC_MAKERS[kind]()
    ctx, recorder = context_for(doc)
    ctx.palette_index = BACKGROUND
    ctx.primary_color = BACKGROUND_COLOR

    FillTool().on_press(ctx, 1, 1)
    assert not doc.history.can_undo
    assert recorder.calls == []
    assert doc.layers[0].revision == 0


def test_a_locked_layer_refuses_the_fill():
    doc = make_indexed_doc()
    doc.layers[0].locked = True
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    FillTool().on_press(ctx, 1, 1)
    assert not filled_mask(doc).any()
    assert not doc.history.can_undo
    assert messages == [f"{doc.layers[0].name} is locked."]


def test_a_hidden_layer_refuses_the_fill():
    doc = make_indexed_doc()
    doc.layers[0].visible = False
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    FillTool().on_press(ctx, 1, 1)
    assert not filled_mask(doc).any()
    assert not doc.history.can_undo
    assert messages == [f"{doc.layers[0].name} is hidden."]


def test_a_press_in_the_overscroll_margin_does_nothing():
    """Negative coordinates are an ordinary gesture, not an error, but there
    is no pixel there to seed from."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, -3, -2)
    assert not filled_mask(doc).any()


# ----------------------------------------------------------------------
# Tolerance: the wand's group, deciding membership only
# ----------------------------------------------------------------------


def test_the_fill_carries_the_wands_tolerance_group_with_its_own_verb():
    """One declaration, so the two cannot drift: every field of the group is
    the wand's but the Tolerance tip, which names the fill and says what it
    writes. Match then Alpha mode come first, the wand's order, and Blend,
    which the wand lacks, comes last. Match is the wand's but for its tip."""
    fill = FillTool().options_schema()
    wand = {option.name: option for option in WandSelectTool().options_schema()}
    assert [option.name for option in fill] == [
        "match", ALPHA_MODE_OPTION, TOLERANCE_OPTION, PER_CHANNEL_OPTION,
        *CHANNEL_LIMIT_OPTIONS, "blend",
    ]
    match, theirs = fill[0], wand["match"]
    assert (match.label, match.choices, match.default) == (
        theirs.label, theirs.choices, theirs.default
    )
    assert "fills" in match.tip and match.tip != theirs.tip
    for option in fill[2:-1]:
        theirs = wand[option.name]
        assert type(option) is type(theirs), option.name
        assert (option.label, option.default, option.group) == (
            theirs.label, theirs.default, theirs.group
        ), option.name
        assert option.is_built, option.name
        if option.name == TOLERANCE_OPTION:
            assert option.slider and theirs.slider
            assert "filled" in option.tip and "selected" not in option.tip
            assert option.tip.endswith(FILL_WRITES_NOTE)
        else:
            assert option.tip == theirs.tip, option.name


#: An opaque index whose entry `_tolerant_palette` makes a literal duplicate
#: of `BACKGROUND`'s.
DUPLICATE = 6


def _tolerant_palette() -> Palette:
    """`make_palette` plus a literal opaque duplicate of `BACKGROUND` at
    `DUPLICATE`, and `CLEAR_A` given `BACKGROUND`'s colour channels: a
    transparent index duplicating an opaque colour, away from index 0."""
    entries = make_palette().entries.copy()
    entries[DUPLICATE] = entries[BACKGROUND]
    entries[CLEAR_A, :3] = entries[BACKGROUND, :3]
    return Palette(entries=entries, trns_length=8)

#: Values a randomised layer is drawn from: duplicates, near-duplicates and
#: two transparent values of different colour on each side.
RANDOM_INDICES = (BACKGROUND, CLEAR_A, CLEAR_B, 4, DUPLICATE)
RANDOM_COLOURS = (
    BACKGROUND_COLOR,
    (200, 30, 31, 255),
    (255, 255, 255, 0),
    (0, 0, 0, 0),
    (9, 9, 9, 255),
)


def _random_doc(rng, kind: str) -> Document:
    size = Size(7, 5)
    if kind == "indexed":
        pixels = rng.choice(np.array(RANDOM_INDICES, dtype=np.uint8), size=(size.h, size.w))
        layer = Layer(pixels=pixels)
        return Document(
            size=size, kind=PixelKind.INDEX8, layers=[layer], palette=_tolerant_palette()
        )
    colours = np.array(RANDOM_COLOURS, dtype=np.uint8)
    pixels = colours[rng.integers(0, len(colours), size=(size.h, size.w))]
    return Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


@pytest.mark.parametrize("per_channel", [False, True], ids=["combined", "per-channel"])
def test_tolerance_zero_is_the_exact_fill(per_channel):
    """Both kinds, both alpha modes, random layers and seeds, against the fill
    computed with no spec at all; per-channel with every limit 0 is exact too.
    The layers carry literal duplicates, which a colour metric at 0 would join."""
    rng = np.random.default_rng(178)
    failures = []
    for kind, mode, trial in itertools.product(
        sorted(DOC_MAKERS), (ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT), range(40)
    ):
        doc = _random_doc(rng, kind)
        layer = doc.layers[0]
        x, y = int(rng.integers(0, doc.size.w)), int(rng.integers(0, doc.size.h))
        reachable = matching_pixels(layer, x, y, doc.palette, alpha_mode=mode)
        expected = layer.pixels.copy()
        ctx, _ = context_for(doc)
        expected[flood_region(reachable, x, y)] = ctx.value_for(0)

        tool = FillTool()
        tool.set_option(ALPHA_MODE_OPTION, mode)
        if per_channel:
            tool.set_option(PER_CHANNEL_OPTION, True)
            for name in CHANNEL_LIMIT_OPTIONS:
                tool.set_option(name, 0)
        assert tool.match_spec().is_exact
        tool.on_press(ctx, x, y)
        if not np.array_equal(layer.pixels, expected):
            failures.append(f"{kind}/{mode}/{trial} at ({x}, {y})")
    assert not failures, "\n".join(failures)


#: Percentages whose step limits run from the smallest to most of the range.
BOUNDARY_PERCENTS = (1, 10, 33, 75)
BOUNDARY_SEED = (250, 250, 250, 255)


@pytest.mark.parametrize("channel", range(4), ids=["red", "green", "blue", "alpha"])
@pytest.mark.parametrize("percent", BOUNDARY_PERCENTS)
def test_a_truecolour_fill_takes_the_limit_and_stops_one_step_past_it(percent, channel):
    """Column 4 differs from the seed by exactly `tolerance_to_limit` in one
    channel, column 5 by one step more, and spans the image, so nothing past
    it is reachable. Everything filled is the paint colour, not the seed's
    and not a blend. Revert: drop the spec from the press."""
    limit = tolerance_to_limit(percent)
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[...] = BOUNDARY_SEED
    pixels[:, 4, channel] = BOUNDARY_SEED[channel] - limit
    pixels[:, 5, channel] = BOUNDARY_SEED[channel] - limit - 1
    doc = Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    before = pixels.copy()
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.set_option(TOLERANCE_OPTION, percent)

    tool.on_press(ctx, 1, 1)
    after = doc.layers[0].pixels
    changed = (after != before).any(axis=2)
    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[:, :5] = True
    np.testing.assert_array_equal(changed, expected)
    assert (after[changed] == np.array(PAINT_COLOR, dtype=np.uint8)).all()


def test_an_indexed_fill_joins_a_duplicate_entry_and_writes_only_the_paint_index():
    """Columns 3-4 hold a literal duplicate of the background's entry, column 5
    a transparent index with the background's colour channels (not index 0),
    spanning the image. At 0 the duplicate stays apart; at 1 % it fills; the
    transparent duplicate stays out below 100 % even under Straight, since it
    differs by 255 in alpha. Revert: drop the spec from the press."""

    def run(percent, mode=ALPHA_MODE_PREMULTIPLIED):
        doc = Document(
            size=SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=np.full((SIZE.h, SIZE.w), BACKGROUND, dtype=np.uint8))],
            palette=_tolerant_palette(),
        )
        doc.layers[0].pixels[:, 3:5] = DUPLICATE
        doc.layers[0].pixels[:, 5] = CLEAR_A
        before = doc.layers[0].pixels.copy()
        ctx, _ = context_for(doc)
        tool = FillTool()
        tool.set_option(TOLERANCE_OPTION, percent)
        tool.set_option(ALPHA_MODE_OPTION, mode)
        tool.on_press(ctx, 1, 1)
        after = doc.layers[0].pixels
        changed = after != before
        assert (after[changed] == PAINT).all(), "a fill writes the chosen index only"
        return doc, before, {int(x) for x in np.flatnonzero(changed.any(axis=0))}

    _, _, columns = run(0)
    assert columns == {0, 1, 2}
    doc, before, columns = run(1)
    assert columns == {0, 1, 2, 3, 4}
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    for mode in (ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT):
        _, _, columns = run(99, mode)
        assert columns == {0, 1, 2, 3, 4}, mode


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_at_full_tolerance_only_straight_floods_into_transparent_pixels(kind):
    """Premultiplied keeps an opaque seed out of every fully transparent
    pixel at any tolerance, 100 % included, so the transparent column is a
    wall; under Straight, 100 % floods everything reachable."""
    doc = DOC_MAKERS[kind]()
    clear = CLEAR_A if kind == "indexed" else (255, 255, 255, 0)
    doc.layers[0].pixels[:, 5] = clear
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.set_option(TOLERANCE_OPTION, 100)

    tool.on_press(ctx, 1, 1)
    filled = filled_mask(doc)
    assert filled[:, :5].all()
    assert not filled[:, 5:].any()

    doc = DOC_MAKERS[kind]()
    doc.layers[0].pixels[:, 5] = clear
    ctx, _ = context_for(doc)
    tool.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT)
    tool.on_press(ctx, 1, 1)
    assert filled_mask(doc).all()


def test_a_per_channel_fill_by_hue_takes_the_ramp_and_no_grey():
    """At the per-channel defaults (Hue 10 %) a fill on a red ramp takes the
    ramp's connected run, every shade of it, and stops at the greys, so the
    red past them is out of reach. Revert: drop the spec from the press."""
    row = [(40 * (i + 1), 10 * i, 10 * i, 255) for i in range(6)]
    row += [(v, v, v, 255) for v in (30, 90, 160, 230)]
    row += [(200, 0, 0, 255)] * 2
    pixels = np.array([row, row], dtype=np.uint8)
    doc = Document(size=Size(12, 2), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.set_option(PER_CHANNEL_OPTION, True)

    tool.on_press(ctx, 2, 0)
    filled = filled_mask(doc)
    assert filled[:, :6].all()
    assert not filled[:, 6:].any()


def test_tolerance_and_the_limits_stay_live_whichever_way_per_channel_is_set():
    """As on the wand: the half Per channel leaves unread shows its stored
    value, live, so it can be set before switching."""
    tool = FillTool()
    tool.set_option(TOLERANCE_OPTION, 30)
    tool.set_option(HUE_TOLERANCE_OPTION, 25)
    for per_channel in (False, True):
        tool.set_option(PER_CHANNEL_OPTION, per_channel)
        assert tool.option_state(TOLERANCE_OPTION) == OptionState(True, 30)
        assert tool.option_state(HUE_TOLERANCE_OPTION) == OptionState(True, 25)
        for name in CHANNEL_LIMIT_OPTIONS:
            assert tool.option_state(name).enabled is True, name
        assert tool.option_state(ALPHA_MODE_OPTION).enabled is True


def test_the_fills_tolerance_values_are_its_own_and_not_the_wands():
    """Ordinary per-tool options: one tool's stored value never reaches the
    other, unlike the selection tools' shared combine mode."""
    fill, wand = FillTool(), WandSelectTool()
    fill.set_option(HUE_TOLERANCE_OPTION, 30)
    wand.set_option(TOLERANCE_OPTION, 20)
    wand.set_option(PER_CHANNEL_OPTION, True)
    assert wand.option(HUE_TOLERANCE_OPTION) == 10
    assert fill.option(TOLERANCE_OPTION) == 0
    assert fill.option(PER_CHANNEL_OPTION) is False
    assert fill.match_spec().is_exact


# ----------------------------------------------------------------------
# History and invalidation
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_fill_is_one_undo_step_that_restores_the_pixels(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Fill"

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_the_invalidated_rect_covers_exactly_what_changed():
    """Narrow enough to be worth quoting, and quoting the layer so the
    compositor keeps it rather than recompositing the document."""
    doc = make_indexed_doc()
    doc.selection = Selection.from_rect(Rect(2, 2, 4, 3))
    ctx, recorder = context_for(doc)

    FillTool().on_press(ctx, 3, 3)
    (rect, layer), = recorder.calls
    assert rect == Rect(2, 2, 4, 3)
    assert layer is doc.layers[0]


def test_the_layer_is_touched_before_it_is_acknowledged():
    """The compositor records the revision it is handed, so acknowledging
    before the touch names a revision the layer has already moved past, and
    the fallback is a silent full recomposite rather than an error."""
    doc = make_indexed_doc()
    seen = []
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer: seen.append(layer.revision),
        palette_index=PAINT,
    )
    before = doc.layers[0].revision

    FillTool().on_press(ctx, 1, 1)
    assert seen == [before + 1]


# ----------------------------------------------------------------------
# flood_region on its own
# ----------------------------------------------------------------------


def test_flood_region_returns_none_for_an_unreachable_seed():
    reachable = np.zeros((4, 4), dtype=bool)
    assert flood_region(reachable, 1, 1) is None


def test_flood_region_returns_none_for_a_seed_off_the_grid():
    reachable = np.ones((4, 4), dtype=bool)
    assert flood_region(reachable, -1, 1) is None
    assert flood_region(reachable, 1, 9) is None


def test_flood_region_finds_only_the_component_containing_the_seed():
    reachable = np.zeros((5, 5), dtype=bool)
    reachable[0:2, 0:2] = True
    reachable[3:5, 3:5] = True
    region = flood_region(reachable, 0, 0)
    assert region[0:2, 0:2].all()
    assert not region[3:5, 3:5].any()


def test_flood_region_handles_a_spiral_that_defeats_a_single_pass():
    """A shape a naive row-by-row sweep gets wrong: the fill has to come back
    up rows it has already visited."""
    reachable = np.zeros((7, 7), dtype=bool)
    reachable[0, :] = True
    reachable[:, 6] = True
    reachable[6, :] = True
    reachable[2:7, 0] = True
    region = flood_region(reachable, 0, 0)
    np.testing.assert_array_equal(region, reachable)


def torus_component(reachable, x, y, wrap_x, wrap_y):
    """The slow, obviously correct reference: a plain 4-neighbour search, a
    wrapped axis taken modulo its size."""
    height, width = reachable.shape
    if not reachable[y, x]:
        return None
    seen = np.zeros_like(reachable)
    seen[y, x] = True
    queue = [(x, y)]
    while queue:
        cx, cy = queue.pop()
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            nx = nx % width if wrap_x else nx
            ny = ny % height if wrap_y else ny
            if 0 <= nx < width and 0 <= ny < height and reachable[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                queue.append((nx, ny))
    return seen


# Control: dropping the run's requeue at the other end of its row reddens the
# wrap_x cases; dropping the vertical neighbours' modulo, the wrap_y ones.
@pytest.mark.parametrize(
    "wrap_x,wrap_y",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["planar", "wrap-x", "wrap-y", "torus"],
)
def test_flood_region_is_the_torus_search_on_every_seed(wrap_x, wrap_y):
    """Random grids down to one pixel wide, every seed: the span fill equals
    the reference search with the wrapped axes glued. Unwrapped that is the
    planar search, so the defaults stay the fill they always were."""
    rng = np.random.default_rng(87)
    failures = []
    crossed = 0
    for _ in range(40):
        height, width = (int(n) for n in rng.integers(1, 8, size=2))
        grid = rng.random((height, width)) < 0.55
        for y in range(height):
            for x in range(width):
                got = flood_region(grid, x, y, wrap_x=wrap_x, wrap_y=wrap_y)
                want = torus_component(grid, x, y, wrap_x, wrap_y)
                if (got is None) != (want is None) or (
                    got is not None and not np.array_equal(got, want)
                ):
                    failures.append((grid.astype(int).tolist(), x, y))
                planar = torus_component(grid, x, y, False, False)
                if want is not None and not np.array_equal(want, planar):
                    crossed += 1
    assert not failures, failures[:3]
    if wrap_x or wrap_y:
        assert crossed, "no grid had a region crossing a glued edge"


def per_region_flood(reachable, seeds, wrap_x, wrap_y):
    """The slow reference `flood_from_seeds` replaced: a fresh layer-sized
    region per seed, ORed into the union, its rect found by a rescan."""
    height, width = reachable.shape
    union, rects = None, []
    for sx, sy in seeds:
        if not (0 <= sx < width and 0 <= sy < height):
            continue
        if union is not None and union[sy, sx]:
            continue
        region = flood_region(reachable, sx, sy, wrap_x=wrap_x, wrap_y=wrap_y)
        if region is None:
            continue
        union = region if union is None else union | region
        rects.append(bounding_rect_of_mask(region))
    return None if union is None else (union, tuple(rects))


def _counting_arrays(monkeypatch) -> list:
    """Record the shape of every array `np.zeros_like` or `np.zeros` makes,
    still making it."""
    shapes = []
    for name in ("zeros_like", "zeros"):
        real = getattr(np, name)

        def counting(*args, _real=real, **kwargs):
            out = _real(*args, **kwargs)
            shapes.append(out.shape)
            return out

        monkeypatch.setattr(np, name, counting)
    return shapes


# Control: `flood_from_seeds` calling `flood_region` without `filled=` (one
# fresh array per region again) reddens the allocation count.
@pytest.mark.parametrize(
    "wrap_x,wrap_y",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["planar", "wrap-x", "wrap-y", "torus"],
)
def test_flood_from_seeds_shares_one_array_and_matches_the_per_region_loop(
    monkeypatch, wrap_x, wrap_y
):
    """Random grids and seed lists, seeds off the grid, unreachable and
    repeated among them: the union and every rect equal the per-region
    loop's, and a whole call allocates one layer-sized array however many
    regions it floods."""
    from daubed.tools.fill import flood_from_seeds

    rng = np.random.default_rng(168)
    shapes = _counting_arrays(monkeypatch)
    failures = []
    many = 0
    for _ in range(60):
        height, width = (int(n) for n in rng.integers(1, 12, size=2))
        grid = rng.random((height, width)) < 0.5
        seeds = [
            (int(x), int(y))
            for x, y in zip(
                rng.integers(-2, width + 2, size=8), rng.integers(-2, height + 2, size=8)
            )
        ]
        want = per_region_flood(grid, seeds, wrap_x, wrap_y)
        shapes.clear()
        got = flood_from_seeds(grid, seeds, wrap_x=wrap_x, wrap_y=wrap_y)
        count = shapes.count(grid.shape)
        if (got is None) != (want is None):
            failures.append((grid.astype(int).tolist(), seeds, "None differs"))
            continue
        if got is None:
            continue
        if not np.array_equal(got[0], want[0]) or got[1] != want[1]:
            failures.append((grid.astype(int).tolist(), seeds, got[1], want[1]))
        if count != 1:
            failures.append((grid.shape, len(want[1]), f"{count} layer-sized arrays"))
        many += len(want[1]) > 1
    assert not failures, failures[:3]
    assert many, "no case flooded more than one region"


# ----------------------------------------------------------------------
# The pixel-diff tier: fill always records a PixelDiffItem, never a snapshot
# ----------------------------------------------------------------------


def test_a_fill_pushes_a_pixel_diff_item_not_a_snapshot():
    """A fill already knows its exact changed-pixel set, so it always reaches
    for the diff tier: it has no size gate the way the stroke tools do."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_undo_then_redo_restores_pixels_byte_for_byte(kind):
    doc = DOC_MAKERS[kind]()
    original = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    filled = doc.layers[0].pixels.copy()
    assert not np.array_equal(filled, original)  # the fixture actually changed

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)

    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, filled)


def _make_l_shaped_reachable_indexed_doc() -> Document:
    """A document whose fill region is an L shape: the region's bounding box
    contains pixels the fill never touches, so this is the fixture that
    exercises the `packed` mask path rather than the `packed=None` shortcut."""
    doc = make_indexed_doc()
    pixels = doc.layers[0].pixels
    pixels[:] = 4  # a wall everywhere, then carve out an L
    pixels[0:6, 0:2] = BACKGROUND
    pixels[4:6, 0:6] = BACKGROUND
    return doc


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_non_rectangular_region_round_trips_through_undo_redo(kind):
    if kind == "indexed":
        doc = _make_l_shaped_reachable_indexed_doc()
        wall_value = 4
    else:
        doc = make_rgba_doc()
        pixels = doc.layers[0].pixels
        wall = (9, 9, 9, 255)
        pixels[:] = wall
        pixels[0:6, 0:2] = BACKGROUND_COLOR
        pixels[4:6, 0:6] = BACKGROUND_COLOR
        wall_value = np.array(wall, dtype=np.uint8)
    original = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 1, 1)
    filled_pixels = doc.layers[0].pixels.copy()
    filled = filled_mask(doc)
    rect = bounding_rect_of_mask(filled)
    sub = filled[rect.slices()]
    # The bounding box premise: some in-box pixels are outside the L, so a
    # solid-rectangle fill would never reach this branch at all.
    assert not sub.all()

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)

    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, filled_pixels)
    # The undo above already re-checks every pixel including the untouched
    # ones, so this is independent content, not the same comparison narrowed:
    # the wall pixels inside the bounding box but outside the L still carry
    # the wall's own value, specifically, rather than merely "whatever undo
    # put there".
    outside = rect.slices()
    untouched = ~filled[outside]
    np.testing.assert_array_equal(
        doc.layers[0].pixels[outside][untouched],
        np.broadcast_to(wall_value, doc.layers[0].pixels[outside][untouched].shape),
    )


def test_a_large_canvas_fill_produces_a_diff_item_not_proportional_to_the_layer():
    """`CLONE_THRESHOLD_BYTES` gates the stroke tools' scratch tier, not
    fill's: fill has no tier split. This is only a scale check, confirming the
    diff-based path never quietly clones the whole layer somewhere."""
    size = Size(2048, 2048)
    layer = Layer(pixels=np.full((size.h, size.w), BACKGROUND, dtype=np.uint8))
    doc = Document(size=size, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette())
    assert doc.layers[0].pixels.nbytes >= CLONE_THRESHOLD_BYTES

    # A small walled-off pocket so the filled region itself stays tiny even
    # though the canvas is huge.
    doc.layers[0].pixels[10:14, 10:14] = 4
    doc.layers[0].pixels[11:13, 11:13] = BACKGROUND
    ctx, _ = context_for(doc)

    FillTool().on_press(ctx, 11, 11)
    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem)
    # Tied to the pocket's own size, not an arbitrary fraction of the canvas:
    # a diff that quietly grew to cover thousands of pixels would still pass
    # a canvas-relative threshold this loose.
    region_pixels = int(filled_mask(doc).sum())
    assert region_pixels == 4
    assert item.nbytes <= region_pixels


def test_the_full_layer_index_versus_cropped_index_agree_on_pixels_and_order():
    """The equivalence the `on_press` capture relies on: boolean-indexing the
    whole layer with `region` and boolean-indexing a `rect`-cropped window
    with `region`'s own crop must read the same pixels in the same order."""
    doc = _make_l_shaped_reachable_indexed_doc()
    layer = doc.layers[0]

    reachable_mask = matching_pixels(layer, 1, 1, doc.palette)
    region = flood_region(reachable_mask, 1, 1)
    assert region is not None

    rect = bounding_rect_of_mask(region)
    sub_region = region[rect.slices()]

    whole_layer_form = layer.pixels[region]
    cropped_form = layer.pixels[rect.slices()][sub_region]
    np.testing.assert_array_equal(whole_layer_form, cropped_form)


# ----------------------------------------------------------------------
# matching_value: the relation over a bare value, with no coordinates
# ----------------------------------------------------------------------

#: The transparent index sits at 5, not 0, so a blank layer cannot pass for it.
VALUE_CLEAR = 5
#: A second zero-alpha index with different colour channels: without it the
#: two alpha modes give the same answer on an indexed layer.
VALUE_CLEAR_OTHER = 6
#: Opaque, and literal RGBA duplicates of each other, yet different indices.
VALUE_DUP_A = 2
VALUE_DUP_B = 3
#: Opaque, carrying VALUE_CLEAR's exact RGB: the shape of a real palette whose
#: transparent entry duplicates a visible colour.
VALUE_CLEAR_TWIN = 7


def make_value_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 29 + 7, 250 - i * 13, i * 11 + 2, 255)
    entries[VALUE_DUP_B] = entries[VALUE_DUP_A]
    entries[VALUE_CLEAR, 3] = 0
    entries[VALUE_CLEAR_OTHER, 3] = 0
    entries[VALUE_CLEAR_TWIN, :3] = entries[VALUE_CLEAR, :3]
    return Palette(entries=entries, trns_length=8)


def make_value_indexed_layer() -> Layer:
    """Every palette index 0..7 laid out as its own column, twice over."""
    return Layer(pixels=np.tile(np.arange(8, dtype=np.uint8), (3, 2)))


def test_the_value_fixture_is_not_hollow():
    palette = make_value_palette()
    assert not palette.opaque_lut[VALUE_CLEAR]
    assert not palette.opaque_lut[VALUE_CLEAR_OTHER]
    assert palette.opaque_lut[0]
    assert palette.opaque_lut[VALUE_CLEAR_TWIN]
    assert not np.array_equal(
        palette.entries[VALUE_CLEAR], palette.entries[VALUE_CLEAR_OTHER]
    )
    assert np.array_equal(palette.entries[VALUE_DUP_A], palette.entries[VALUE_DUP_B])
    assert np.array_equal(
        palette.entries[VALUE_CLEAR, :3], palette.entries[VALUE_CLEAR_TWIN, :3]
    )


def test_matching_value_premultiplied_widens_a_transparent_index_to_every_clear_one():
    layer = make_value_indexed_layer()
    got = matching_value(
        layer, VALUE_CLEAR, make_value_palette(), alpha_mode=ALPHA_MODE_PREMULTIPLIED
    )
    np.testing.assert_array_equal(
        got, np.isin(layer.pixels, (VALUE_CLEAR, VALUE_CLEAR_OTHER))
    )


def test_matching_value_straight_matches_only_the_transparent_index_itself():
    layer = make_value_indexed_layer()
    got = matching_value(
        layer, VALUE_CLEAR, make_value_palette(), alpha_mode=ALPHA_MODE_STRAIGHT
    )
    np.testing.assert_array_equal(got, layer.pixels == VALUE_CLEAR)


@pytest.mark.parametrize("mode", [ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT])
def test_matching_value_compares_indices_not_palette_colour(mode):
    """An opaque seed matches its own index only: not its RGBA duplicate, and
    not the transparent index that shares its RGB, in either mode."""
    layer = make_value_indexed_layer()
    palette = make_value_palette()
    np.testing.assert_array_equal(
        matching_value(layer, VALUE_DUP_A, palette, alpha_mode=mode),
        layer.pixels == VALUE_DUP_A,
    )
    np.testing.assert_array_equal(
        matching_value(layer, VALUE_CLEAR_TWIN, palette, alpha_mode=mode),
        layer.pixels == VALUE_CLEAR_TWIN,
    )


VALUE_RGBA_CLEAR = (40, 50, 60, 0)
VALUE_RGBA_CLEAR_OTHER = (200, 10, 90, 0)
VALUE_RGBA_OPAQUE = (40, 50, 60, 255)
#: Shares every channel but blue with VALUE_RGBA_OPAQUE.
VALUE_RGBA_NEAR = (40, 50, 61, 255)


def make_value_rgba_layer() -> Layer:
    pixels = np.zeros((3, 8, 4), dtype=np.uint8)
    pixels[:, 0:2] = VALUE_RGBA_CLEAR
    pixels[:, 2:4] = VALUE_RGBA_CLEAR_OTHER
    pixels[:, 4:6] = VALUE_RGBA_OPAQUE
    pixels[:, 6:8] = VALUE_RGBA_NEAR
    return Layer(pixels=pixels)


def test_matching_value_on_truecolour_takes_a_plain_tuple():
    layer = make_value_rgba_layer()
    expected = np.zeros((3, 8), dtype=bool)
    expected[:, 4:6] = True
    for mode in (ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT):
        np.testing.assert_array_equal(
            matching_value(layer, VALUE_RGBA_OPAQUE, None, alpha_mode=mode), expected
        )


def test_matching_value_on_truecolour_discriminates_the_two_alpha_modes():
    layer = make_value_rgba_layer()
    premultiplied = matching_value(
        layer, VALUE_RGBA_CLEAR, None, alpha_mode=ALPHA_MODE_PREMULTIPLIED
    )
    straight = matching_value(
        layer, VALUE_RGBA_CLEAR, None, alpha_mode=ALPHA_MODE_STRAIGHT
    )
    expected_premultiplied = np.zeros((3, 8), dtype=bool)
    expected_premultiplied[:, 0:4] = True
    expected_straight = np.zeros((3, 8), dtype=bool)
    expected_straight[:, 0:2] = True
    np.testing.assert_array_equal(premultiplied, expected_premultiplied)
    np.testing.assert_array_equal(straight, expected_straight)


@pytest.mark.parametrize("mode", [ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT])
@pytest.mark.parametrize("which", ["indexed", "rgba"])
def test_matching_pixels_is_matching_value_at_the_pixel_it_reads(mode, which):
    if which == "indexed":
        layer, palette = make_value_indexed_layer(), make_value_palette()
    else:
        layer, palette = make_value_rgba_layer(), None
    height, width = layer.pixels.shape[:2]
    for y in range(height):
        for x in range(width):
            np.testing.assert_array_equal(
                matching_pixels(layer, x, y, palette, alpha_mode=mode),
                matching_value(layer, layer.pixels[y, x], palette, alpha_mode=mode),
            )


# ----------------------------------------------------------------------
# writes_anything
# ----------------------------------------------------------------------


def test_writes_anything_on_an_indexed_layer():
    layer = make_value_indexed_layer()
    region = layer.pixels == VALUE_DUP_A
    assert not writes_anything(layer, region, VALUE_DUP_A)
    # Same colour, different index: still a write.
    assert writes_anything(layer, region, VALUE_DUP_B)


def test_writes_anything_on_a_truecolour_layer():
    layer = make_value_rgba_layer()
    region = np.zeros((3, 8), dtype=bool)
    region[:, 4:6] = True
    assert not writes_anything(layer, region, VALUE_RGBA_OPAQUE)
    assert writes_anything(layer, region, VALUE_RGBA_NEAR)
    # One differing pixel inside the region is enough.
    region[0, 6] = True
    assert writes_anything(layer, region, VALUE_RGBA_OPAQUE)


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

#: The quarter box, drawn in the top-left and folded onto every quadrant: an
#: outline over rows 0-2 and columns 0-3, its interior two pixels on row 1,
#: all inside the near half at either mirror size.
BOX_OUTLINE = Rect(0, 0, 4, 3)
BOX_INTERIOR = Rect(1, 1, 2, 1)
#: Where the press lands: inside the top-left box's interior.
PRESS = (1, 1)
OUTSIDE_INDEX = 1
INTERIOR_INDEX = 2
OTHER_INDEX = 4


def boxed_doc(kind: str, size: Size, *, other=()) -> Document:
    """`test_tools`' palette (transparent index 5) on a document holding the
    box and its mirror image in every quadrant, its own mirror across both
    lines. Each flip pair in `other` gets an interior of another value."""
    quarter = np.full((size.h, size.w), OUTSIDE_INDEX, dtype=np.uint8)
    quarter[BOX_OUTLINE.slices()] = TOOLS_SECONDARY_INDEX
    quarter[BOX_INTERIOR.slices()] = INTERIOR_INDEX
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    indices = quarter[np.minimum(yy, size.h - 1 - yy), np.minimum(xx, size.w - 1 - xx)]
    for flip_h, flip_v in other:
        twin = mirror_rect(BOX_INTERIOR, size, NO_SYMMETRY, flip_h, flip_v)
        indices[twin.slices()] = OTHER_INDEX
    palette = tools_palette()
    if kind == "indexed":
        layer = Layer(pixels=indices, name="L0")
        return Document(size=size, kind=PixelKind.INDEX8, layers=[layer], palette=palette)
    layer = Layer(pixels=palette.entries[indices].copy(), name="L0")
    return Document(size=size, kind=PixelKind.RGBA8, layers=[layer])


def interiors(size: Size, flips) -> np.ndarray:
    """The box interiors at each `(flip_h, flip_v)` in `flips`."""
    out = np.zeros((size.h, size.w), dtype=bool)
    for flip_h, flip_v in flips:
        out[mirror_rect(BOX_INTERIOR, size, NO_SYMMETRY, flip_h, flip_v).slices()] = True
    return out


def mirrored_fill(doc: Document, symmetry, **ctx_fields):
    ctx, recorder = tools_context_for(doc)
    ctx.symmetry = symmetry
    for name, value in ctx_fields.items():
        setattr(ctx, name, value)
    FillTool().on_press(ctx, *PRESS)
    return recorder


def test_a_mirrored_fill_fills_every_twin_as_one_undo_item():
    """Each kind, size and mirror, reported together: a press in the top-left
    box fills it and each of its mirror images and nothing else; the result
    is its own mirror; the primary's half is what the fill alone does; one
    undo clears every copy and one redo restores them. Revert: flood from the
    primary seed only."""
    failures = []
    for kind, size_name, mirror in itertools.product(
        sorted(DOC_MAKERS), sorted(MIRROR_SIZES), sorted(SYMMETRIES)
    ):
        size, symmetry = MIRROR_SIZES[size_name], SYMMETRIES[mirror]
        plain = boxed_doc(kind, size)
        before = plain.layers[0].pixels.copy()
        mirrored_fill(plain, NO_SYMMETRY)
        alone = plain.layers[0].pixels

        doc = boxed_doc(kind, size)
        mirrored_fill(doc, symmetry)
        result = doc.layers[0].pixels.copy()

        faults = mirror_faults(result, symmetry)
        if not mirror_faults(alone, symmetry):
            faults.append("the fill alone is already symmetric: a hollow case")
        near = near_half(size, symmetry)
        if not np.array_equal(result[near], alone[near]):
            faults.append("the primary differs from the fill alone")
        expected = interiors(size, mirror_flips(symmetry))
        if not np.array_equal(changed_cells(before, result), expected):
            faults.append("filled something other than every twin interior")
        if len(doc.history.undo_items()) != 1:
            faults.append(f"{len(doc.history.undo_items())} history items")
        doc.history.undo(doc)
        if not np.array_equal(doc.layers[0].pixels, before):
            faults.append("undo left something behind")
        doc.history.redo(doc)
        if not np.array_equal(doc.layers[0].pixels, result):
            faults.append("redo did not restore every copy")
        if faults:
            failures.append(f"{kind}/{size_name}/{mirror}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


def test_a_twin_box_of_another_value_is_left_alone():
    """The twins flood the clicked pixel's value: the first mirror image's
    interior holds another value, so it stays as it was while the rest fill."""
    failures = []
    for kind, size_name, mirror in itertools.product(
        sorted(DOC_MAKERS), sorted(MIRROR_SIZES), sorted(SYMMETRIES)
    ):
        size, symmetry = MIRROR_SIZES[size_name], SYMMETRIES[mirror]
        flips = mirror_flips(symmetry)
        odd = flips[1]
        doc = boxed_doc(kind, size, other=(odd,))
        before = doc.layers[0].pixels.copy()
        mirrored_fill(doc, symmetry)
        expected = interiors(size, [flip for flip in flips if flip != odd])
        if not np.array_equal(changed_cells(before, doc.layers[0].pixels), expected):
            failures.append(f"{kind}/{size_name}/{mirror}")
    assert not failures, "\n".join(failures)


def _near_twin_doc(kind: str, size: Size, odd) -> Document:
    """`boxed_doc` with the `odd` twin's interior one blue step from the
    clicked interior's colour: a palette entry of its own on an indexed
    document, its pixels on a truecolour one. The outline is 17 steps away."""
    doc = boxed_doc(kind, size, other=(odd,))
    if kind == "indexed":
        entries = doc.palette.entries.copy()
        entries[OTHER_INDEX] = entries[INTERIOR_INDEX]
        entries[OTHER_INDEX, 2] += 1
        doc.palette = Palette(entries=entries, trns_length=len(entries))
        return doc
    pixels = doc.layers[0].pixels
    twin = mirror_rect(BOX_INTERIOR, size, NO_SYMMETRY, *odd)
    near = pixels[BOX_INTERIOR.y, BOX_INTERIOR.x].copy()
    near[2] += 1
    pixels[twin.slices()] = near
    return doc


def test_a_twin_on_a_near_colour_fills_at_tolerance_and_not_at_zero():
    """The twins match on the clicked pixel's value through the same spec, so
    a twin one step off fills at 1 % and is left alone at 0, while the
    outline between stays a wall. Revert: drop the spec from the press."""
    failures = []
    for kind, size_name, mirror, percent in itertools.product(
        sorted(DOC_MAKERS), sorted(MIRROR_SIZES), sorted(SYMMETRIES), (0, 1)
    ):
        size, symmetry = MIRROR_SIZES[size_name], SYMMETRIES[mirror]
        flips = mirror_flips(symmetry)
        odd = flips[1]
        doc = _near_twin_doc(kind, size, odd)
        before = doc.layers[0].pixels.copy()
        ctx, _ = tools_context_for(doc)
        ctx.symmetry = symmetry
        tool = FillTool()
        tool.set_option(TOLERANCE_OPTION, percent)
        tool.on_press(ctx, *PRESS)
        kept = flips if percent else [flip for flip in flips if flip != odd]
        if not np.array_equal(changed_cells(before, doc.layers[0].pixels), interiors(size, kept)):
            failures.append(f"{kind}/{size_name}/{mirror}/{percent} %")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("size_name", sorted(MIRROR_SIZES))
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_press_outside_the_selection_still_fills_a_twin_inside_it(kind, size_name):
    """The selection is not mirrored: over the right half only, a press in the
    left box fills the right box and leaves the left one alone."""
    size = MIRROR_SIZES[size_name]
    doc = boxed_doc(kind, size)
    doc.selection = Selection.from_rect(Rect(size.w - size.w // 2, 0, size.w // 2, size.h))
    before = doc.layers[0].pixels.copy()
    mirrored_fill(doc, SYMMETRIES["h"])
    expected = interiors(size, [(True, False)])
    np.testing.assert_array_equal(changed_cells(before, doc.layers[0].pixels), expected)
    assert len(doc.history.undo_items()) == 1


#: The fill's two write paths: hard, and blended through a feathered selection.
FILL_PATHS = {"indexed-hard": "indexed", "rgba-hard": "rgba", "rgba-feathered": "rgba"}


@pytest.mark.parametrize("mirror", sorted(SYMMETRIES))
@pytest.mark.parametrize("path", sorted(FILL_PATHS))
def test_each_filled_twin_is_invalidated_on_its_own_after_the_touch(path, mirror):
    """One rect per twin region, none spanning the gap between them, each
    naming the revision the touch made. Revert: invalidate the union's
    bounding rect."""
    size, symmetry = MIRROR_SIZES["even"], SYMMETRIES[mirror]
    doc = boxed_doc(FILL_PATHS[path], size)
    if path.endswith("feathered"):
        coverage = np.full((size.h, size.w), 200, dtype=np.uint8)
        doc.selection = Selection.from_coverage(doc.rect, coverage)
        assert doc.selection.coverage is not None
    seen = []
    revision = doc.layers[0].revision
    mirrored_fill(
        doc, symmetry, invalidate=lambda rect, layer: seen.append((rect, layer, layer.revision))
    )
    expected = [
        mirror_rect(BOX_INTERIOR, size, NO_SYMMETRY, flip_h, flip_v)
        for flip_h, flip_v in mirror_flips(symmetry)
    ]
    assert [rect for rect, _, _ in seen] == expected
    assert all(layer is doc.layers[0] for _, layer, _ in seen)
    assert all(seen_revision == revision + 1 for _, _, seen_revision in seen)


# ----------------------------------------------------------------------
# Tiling: every copy of the press, across the glued edges
# ----------------------------------------------------------------------

TILE_H = Symmetry(tile_horizontal=True)
#: The band's row, and its two pieces: three columns at each end of the row.
BAND_ROW = 3
BAND_PIECES = (slice(0, 3), slice(-3, None))


def seam_doc(kind: str, width: int = 16) -> Document:
    """`test_tools`' palette (transparent index 5) on walls of the secondary
    index, broken only by one row's two end pieces of the interior index:
    planar, two regions; glued left to right, one across the seam."""
    indices = np.full((8, width), TOOLS_SECONDARY_INDEX, dtype=np.uint8)
    for piece in BAND_PIECES:
        indices[BAND_ROW, piece] = INTERIOR_INDEX
    palette = tools_palette()
    if kind == "indexed":
        layer = Layer(pixels=indices, name="L0")
        return Document(size=Size(width, 8), kind=PixelKind.INDEX8, layers=[layer], palette=palette)
    layer = Layer(pixels=palette.entries[indices].copy(), name="L0")
    return Document(size=Size(width, 8), kind=PixelKind.RGBA8, layers=[layer])


def band_cells(width: int, pieces) -> np.ndarray:
    out = np.zeros((8, width), dtype=bool)
    for piece in pieces:
        out[BAND_ROW, piece] = True
    return out


# Controls: flooding with no wrap flags leaves the left piece; seeding from
# `mirror_positions` or dropping the wrapped value pixel fills nothing from
# the off-image press; wrapping on the tile flag rather than `glued` crosses
# the unglued edge. Each red.
def test_a_tiled_fill_crosses_only_a_glued_edge_and_wraps_an_off_image_press():
    """Each kind, reported together. With wrap a press in the right piece
    fills both as one region, one invalidated rect, and one undo item that
    undo clears and redo restores; a press at x = -3 matches the pixel at
    W - 3 and fills the same. At interval 24 on width 64 (unglued) the same
    off-image press fills nothing and one in the right piece stays there."""
    failures = []
    for kind in sorted(DOC_MAKERS):
        both = band_cells(16, BAND_PIECES)
        for press in ((14, BAND_ROW), (-3, BAND_ROW)):
            label = f"{kind}/wrap/x={press[0]}"
            doc = seam_doc(kind)
            before = doc.layers[0].pixels.copy()
            ctx, recorder = tools_context_for(doc)
            ctx.symmetry = TILE_H
            FillTool().on_press(ctx, *press)
            result = doc.layers[0].pixels.copy()
            if not np.array_equal(changed_cells(before, result), both):
                failures.append(f"{label}: did not fill both pieces and only them")
            if len(recorder.calls) != 1:
                failures.append(f"{label}: {len(recorder.calls)} rects, not one region")
            if len(doc.history.undo_items()) != 1:
                failures.append(f"{label}: {len(doc.history.undo_items())} history items")
            doc.history.undo(doc)
            if not np.array_equal(doc.layers[0].pixels, before):
                failures.append(f"{label}: undo left something behind")
            doc.history.redo(doc)
            if not np.array_equal(doc.layers[0].pixels, result):
                failures.append(f"{label}: redo did not restore both pieces")

        unglued = Symmetry(tile_horizontal=True, interval_horizontal=24)
        assert unglued.glued(Size(64, 8)) == (False, False)
        for press, expected in (((-3, BAND_ROW), ()), ((62, BAND_ROW), BAND_PIECES[1:])):
            doc = seam_doc(kind, 64)
            before = doc.layers[0].pixels.copy()
            ctx, _ = tools_context_for(doc)
            ctx.symmetry = unglued
            FillTool().on_press(ctx, *press)
            if not np.array_equal(
                changed_cells(before, doc.layers[0].pixels), band_cells(64, expected)
            ):
                failures.append(f"{kind}/interval 24/x={press[0]}: filled the wrong cells")
    assert not failures, "\n".join(failures)


def boxes_doc(kind: str, size: Size, step: int) -> Document:
    """One `BOX_OUTLINE` box every `step` pixels both ways, on `test_tools`'
    palette over the outside index."""
    indices = np.full((size.h, size.w), OUTSIDE_INDEX, dtype=np.uint8)
    for y in range(0, size.h, step):
        for x in range(0, size.w, step):
            indices[BOX_OUTLINE.translated(x, y).slices()] = TOOLS_SECONDARY_INDEX
            indices[BOX_INTERIOR.translated(x, y).slices()] = INTERIOR_INDEX
    palette = tools_palette()
    if kind == "indexed":
        return Document(
            size=size, kind=PixelKind.INDEX8, layers=[Layer(pixels=indices)], palette=palette
        )
    return Document(
        size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=palette.entries[indices].copy())]
    )


# Control: seeds from `mirror_positions` fill the pressed box alone; red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_one_press_at_interval_16_fills_all_sixteen_boxes_as_one_undo_item(kind):
    """A 64x64 with a box every 16 pixels, both axes at interval 16: the
    press fills every box's interior and nothing else, each its own
    invalidated region, as one undo item that undo clears and redo restores."""
    size = Size(64, 64)
    doc = boxes_doc(kind, size, 16)
    before = doc.layers[0].pixels.copy()
    ctx, recorder = tools_context_for(doc)
    ctx.symmetry = Symmetry(
        tile_horizontal=True, tile_vertical=True, interval_horizontal=16, interval_vertical=16
    )
    FillTool().on_press(ctx, *PRESS)
    result = doc.layers[0].pixels.copy()

    expected = np.zeros((size.h, size.w), dtype=bool)
    for y in range(0, size.h, 16):
        for x in range(0, size.w, 16):
            expected[BOX_INTERIOR.translated(x, y).slices()] = True
    np.testing.assert_array_equal(changed_cells(before, result), expected)
    assert len(recorder.calls) == 16
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, result)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_press_with_runs_fills_only_the_boxes_its_run_reaches(kind):
    """The same boxes with runs of 3 across and 2 down from the box at
    (16, 16): its seeds are its run's copies, so six boxes fill, right and
    down from the press, and a finite axis glues nothing to bring the rest
    in."""
    size = Size(64, 64)
    doc = boxes_doc(kind, size, 16)
    before = doc.layers[0].pixels.copy()
    ctx, _ = tools_context_for(doc)
    ctx.symmetry = Symmetry(
        tile_horizontal=True,
        tile_vertical=True,
        interval_horizontal=16,
        interval_vertical=16,
        count_horizontal=3,
        count_vertical=2,
    )
    FillTool().on_press(ctx, PRESS[0] + 16, PRESS[1] + 16)

    expected = np.zeros((size.h, size.w), dtype=bool)
    for y in (16, 32):
        for x in (16, 32, 48):
            expected[BOX_INTERIOR.translated(x, y).slices()] = True
    np.testing.assert_array_equal(changed_cells(before, doc.layers[0].pixels), expected)


# Control: dropping the guard floods (the fake sees a call) and paints; red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_fill_past_the_seed_limit_refuses_and_says_why(monkeypatch, kind):
    """Interval 1 both ways on 128x128: the status sentence with the bound
    and the Fill's own limit and remedy, no flood, no pixel changed, nothing
    redrawn, no history item. The stroke's sentence is unchanged."""
    floods = _counting(monkeypatch, "flood_region")
    size = Size(128, 128)
    doc = boxes_doc(kind, size, 16)
    before = doc.layers[0].pixels.copy()
    ctx, recorder = tools_context_for(doc)
    messages = []
    ctx.show_status = messages.append
    ctx.symmetry = Symmetry(
        tile_horizontal=True, tile_vertical=True, interval_horizontal=1, interval_vertical=1
    )
    bound = ctx.symmetry.copy_bound(size, 0)
    assert bound > MAX_FILL_SEEDS

    FillTool().on_press(ctx, *PRESS)

    assert messages == [
        f"Up to {bound} copies a fill, limit {MAX_FILL_SEEDS}: "
        "try a wider interval or fewer axes."
    ]
    assert messages == [copy_limit_refusal(bound, MAX_FILL_SEEDS, "a fill", FILL_REMEDY)]
    assert floods == []
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert recorder.calls == []
    assert not doc.history.can_undo
    assert copy_limit_refusal(300) == (
        "Up to 300 copies a dab, limit 256: "
        "try a smaller brush, wider interval or fewer axes."
    )


# Control: `Symmetry.copy_bound` ignoring the counts refuses this press, red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_runs_bring_a_fill_under_the_seed_limit(kind):
    """The same interval 1 both ways on 128x128 with runs of 10 across and
    down: at most 100 seeds, so the press fills, saying nothing."""
    size = Size(128, 128)
    doc = boxes_doc(kind, size, 16)
    before = doc.layers[0].pixels.copy()
    ctx, _ = tools_context_for(doc)
    messages = []
    ctx.show_status = messages.append
    ctx.symmetry = Symmetry(
        tile_horizontal=True,
        tile_vertical=True,
        interval_horizontal=1,
        interval_vertical=1,
        count_horizontal=10,
        count_vertical=10,
    )
    assert ctx.symmetry.copy_bound(size, 0) <= MAX_FILL_SEEDS
    FillTool().on_press(ctx, *PRESS)
    assert messages == []
    assert changed_cells(before, doc.layers[0].pixels).any()


def test_the_brick_flat_fills_under_the_seed_limit():
    """The case the limit exists to allow: interval 16 both ways on a 256x256
    flat, a bound the dab limit would refuse."""
    symmetry = Symmetry(
        tile_horizontal=True, tile_vertical=True, interval_horizontal=16, interval_vertical=16
    )
    bound = symmetry.copy_bound(Size(256, 256), 0)
    assert MAX_SYMMETRY_COPIES < bound <= MAX_FILL_SEEDS


#: Painting toggles a Shift fill must ignore, the last past the seed limit.
SHIFT_SYMMETRIES = {
    "h": SYMMETRIES["h"],
    "v": SYMMETRIES["v"],
    "both": SYMMETRIES["both"],
    "moved": Symmetry(
        horizontal=True, vertical=True, axes=MirrorAxes(9, 5, ISLANDS_SIZE)
    ),
    "wrap": Symmetry(tile_horizontal=True, tile_vertical=True),
    "interval": Symmetry(
        tile_horizontal=True, tile_vertical=True, interval_horizontal=5, interval_vertical=4
    ),
    "brick": Symmetry(
        tile_horizontal=True, tile_vertical=True, interval_horizontal=5,
        interval_vertical=4, shift=2,
    ),
    "over the limit": Symmetry(
        horizontal=True, vertical=True, tile_horizontal=True, tile_vertical=True,
        interval_horizontal=1, interval_vertical=1,
    ),
}


# Controls: sending the Shift fill through the seed guard refused the "over
# the limit" case; routing it through the seeded flood changed the pixels
# under "both", "brick" and "over the limit"; red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_shift_fill_is_the_same_under_every_mirror_and_tiling(kind, monkeypatch):
    """The bytes and one undo item a Shift fill makes with no toggle, under
    each, with no flood search and no refusal, even past the seed limit
    (lowered here, so the small fixture can pass it, and shown to refuse a
    plain press)."""
    from daubed.tools import fill as fill_module

    over = SHIFT_SYMMETRIES["over the limit"]
    monkeypatch.setattr(fill_module, "MAX_FILL_SEEDS", over.copy_bound(ISLANDS_SIZE, 0) - 1)
    doc = islands_doc(kind)
    messages = []
    ctx, _ = islands_ctx(doc, symmetry=over, show_status=messages.append)
    FillTool().on_press(ctx, *ISLAND_PRESS)
    assert messages and not doc.history.can_undo, "the premise: a plain press refuses"

    doc = islands_doc(kind)
    ctx, _ = islands_ctx(doc)
    FillTool().on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    expected = doc.layers[0].pixels.copy()

    floods = _counting(monkeypatch, "flood_from_seeds")
    failures = []
    for name, symmetry in SHIFT_SYMMETRIES.items():
        doc = islands_doc(kind)
        messages = []
        ctx, _ = islands_ctx(doc, symmetry=symmetry, show_status=messages.append)
        FillTool().on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
        if not np.array_equal(doc.layers[0].pixels, expected):
            failures.append(f"{name}: different pixels")
        if len(doc.history.undo_items()) != 1 or messages:
            failures.append(f"{name}: {len(doc.history.undo_items())} items, {messages}")
    assert not failures, "\n".join(failures)
    assert floods == []


def test_a_shift_fill_off_the_image_wraps_only_on_a_glued_axis():
    """Width 20 wraps, so x = -17 takes A's colour and fills as a press at
    x = 3 does; at interval 7 the edge is not glued and the same press does
    nothing at all."""
    doc = islands_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = islands_ctx(doc, symmetry=Symmetry(tile_horizontal=True))
    FillTool().on_press(ctx, ISLAND_PRESS[0] - ISLANDS_SIZE.w, ISLAND_PRESS[1], MOD_SHIFT)
    _assert_pixels(doc, island_filled(before, island_cells(SLOT_A, SLOT_B), "indexed"))

    unglued = Symmetry(tile_horizontal=True, interval_horizontal=7)
    assert unglued.glued(ISLANDS_SIZE) == (False, False)
    doc = islands_doc("indexed")
    ctx, recorder = islands_ctx(doc, symmetry=unglued)
    FillTool().on_press(ctx, ISLAND_PRESS[0] - ISLANDS_SIZE.w, ISLAND_PRESS[1], MOD_SHIFT)
    _assert_pixels(doc, before)
    assert not doc.history.can_undo and recorder.calls == []


# ----------------------------------------------------------------------
# Re-tuning the last fill
# ----------------------------------------------------------------------
#
# The Wand's red ramp: columns 0..5 a red ramp 40 steps apart, then four
# greys. From a seed in column 2, 16 % (41 steps) fills columns 1..3, 32 %
# (82 steps) fills 0..4, and 1 % adds no pixel.

RAMP_SEED = (2, 0)
RAMP_THREE = 16
RAMP_FIVE = 32
RAMP_NO_NEW_PIXEL = 1


def _ramp_doc(layers: int = 1) -> Document:
    row = [(40 * (i + 1), 10 * i, 10 * i, 255) for i in range(6)]
    row += [(v, v, v, 255) for v in (30, 90, 160, 230)]
    pixels = np.array([row, row], dtype=np.uint8)
    return Document(
        size=Size(10, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy()) for _ in range(layers)],
    )


def _filled_ramp(modifiers=0, layers: int = 1):
    """A fill on the ramp at 0 %, and the pixels from before it."""
    doc = _ramp_doc(layers)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.on_press(ctx, *RAMP_SEED, modifiers)
    return tool, doc, ctx, before


def _painted(doc, colour=PAINT_COLOR, layer: int = 0) -> list[int]:
    """The ramp columns holding `colour`, which a fill gives both rows alike."""
    hit = (doc.layers[layer].pixels == np.array(colour, dtype=np.uint8)).all(axis=2)
    assert (hit[0] == hit[1]).all()
    return [int(x) for x in np.flatnonzero(hit[0])]


def _assert_pixels(doc, expected, layer: int = 0) -> None:
    np.testing.assert_array_equal(doc.layers[layer].pixels, expected)


def _counting(monkeypatch, name: str) -> list:
    """Count calls to `daubed.tools.fill.<name>`, still running the real one.
    A counter rather than `monkeypatch.undo`, which would revert the suite's
    autouse patches too."""
    from daubed.tools import fill as fill_module

    real = getattr(fill_module, name)
    calls = []

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(fill_module, name, counting)
    return calls


# Control: forcing `replace = False` in rerun_last pushed a second item; red.
def test_raising_tolerance_after_a_fill_widens_it_in_the_same_undo_step():
    tool, doc, ctx, before = _filled_ramp()
    assert _painted(doc) == [2]

    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.rerun_last(ctx) is True
    assert _painted(doc) == [1, 2, 3]
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Fill"
    doc.history.undo(doc)
    _assert_pixels(doc, before)


# Control: re-running with `global_match=False` narrowed every re-tune to A
# (or E) alone; red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_shift_fills_re_tunes_stay_global_after_shift_is_let_go(kind, monkeypatch):
    """Released without Shift, then Tolerance, Per channel and Alpha mode
    edits: each re-tune takes every match it now finds, and a colour change
    rewrites them all without matching again, in one undo step."""
    doc = islands_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = islands_ctx(doc)
    tool = FillTool()
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    tool.on_release(ctx, *ISLAND_PRESS, 0)
    a_b, a_b_c = island_cells(SLOT_A, SLOT_B), island_cells(SLOT_A, SLOT_B, SLOT_C)

    for name, value, region in (
        (TOLERANCE_OPTION, ISLAND_NEAR_PERCENT, a_b_c),
        (TOLERANCE_OPTION, 0, a_b),
        (PER_CHANNEL_OPTION, True, a_b_c),
    ):
        tool.set_option(name, value)
        assert tool.rerun_last(ctx) is True, name
        _assert_pixels(doc, island_filled(before, region, kind))

    floods = _counting(monkeypatch, "matching_pixels")
    ctx.palette_index = ISLAND_NEW
    ctx.primary_color = island_value("rgba", ISLAND_NEW)
    assert tool.rerun_last(ctx) is True
    _assert_pixels(doc, island_filled(before, a_b_c, kind, ISLAND_NEW))
    assert floods == []
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    _assert_pixels(doc, before)

    doc = islands_doc(kind, ((SLOT_E, ISLAND_CLEAR), (SLOT_F, ISLAND_CLEAR_B)))
    before = doc.layers[0].pixels.copy()
    ctx, _ = islands_ctx(doc)
    tool = FillTool()
    tool.on_press(ctx, 9, 3, MOD_SHIFT)
    tool.on_release(ctx, 9, 3, 0)
    for mode, region in (
        (ALPHA_MODE_STRAIGHT, island_cells(SLOT_E)),
        (ALPHA_MODE_PREMULTIPLIED, island_cells(SLOT_E, SLOT_F)),
    ):
        tool.set_option(ALPHA_MODE_OPTION, mode)
        assert tool.rerun_last(ctx) is True, mode
        _assert_pixels(doc, island_filled(before, region, kind))


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_shift_fill_that_wrote_nothing_widens_and_drops_back_to_nothing(kind):
    """The drawing colour is the islands' own, so the press changes nothing
    and records nothing; 10 % takes C as one item, and 0 % drops it again."""
    doc = islands_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, recorder = islands_ctx(
        doc, palette_index=ISLAND, primary_color=island_value("rgba", ISLAND)
    )
    tool = FillTool()
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    assert not doc.history.can_undo and recorder.calls == []
    assert tool.has_rerun is True

    tool.set_option(TOLERANCE_OPTION, ISLAND_NEAR_PERCENT)
    assert tool.rerun_last(ctx) is True
    _assert_pixels(doc, island_filled(before, island_cells(SLOT_C), kind, ISLAND))
    assert len(doc.history.undo_items()) == 1
    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is True
    assert not doc.history.can_undo
    _assert_pixels(doc, before)


def test_a_shift_fills_re_tune_writes_its_own_layer_and_a_save_splits_the_step():
    """The re-tune samples and writes the layer the press did, globally,
    and after a save it is its own step: one undo to the saved fill, a
    second to before it."""
    doc = islands_doc("indexed", layers=2)
    before = doc.layers[0].pixels.copy()
    other = doc.layers[1].pixels.copy()
    ctx, _ = islands_ctx(doc)
    tool = FillTool()
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    tool.on_release(ctx, *ISLAND_PRESS, 0)
    doc.history.mark_clean()
    saved = doc.layers[0].pixels.copy()
    doc.active_index = 1

    tool.set_option(TOLERANCE_OPTION, ISLAND_NEAR_PERCENT)
    assert tool.rerun_last(ctx) is True
    _assert_pixels(
        doc, island_filled(before, island_cells(SLOT_A, SLOT_B, SLOT_C), "indexed")
    )
    _assert_pixels(doc, other, layer=1)
    assert len(doc.history.undo_items()) == 2
    doc.history.undo(doc)
    assert doc.history.is_clean
    _assert_pixels(doc, saved)
    doc.history.undo(doc)
    _assert_pixels(doc, before)


def test_narrowing_a_fill_puts_back_the_pixels_it_no_longer_covers():
    doc = _ramp_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    tool.on_press(ctx, *RAMP_SEED)
    assert _painted(doc) == [1, 2, 3]

    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is True
    assert _painted(doc) == [2]
    np.testing.assert_array_equal(doc.layers[0].pixels[:, [0, 1, 3, 4]], before[:, [0, 1, 3, 4]])
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    _assert_pixels(doc, before)


# Control: skipping the restore before `_flood` matched on the fill's own
# colour, so the near-paint cell filled and the undo missed it; red.
def test_a_re_tune_matches_on_the_pixels_from_before_the_fill():
    """A is clicked and A' is near it; B beside A already holds the paint
    colour and C beyond B is near that. Matched on the pre-fill pixels the
    re-tune takes A' and leaves B and C. Matched on its own result it would
    run from the paint colour through B into C instead."""
    a, a_near = (100, 0, 0, 255), (110, 0, 0, 255)
    near_paint = (12, 200, 100, 255)
    far = (9, 9, 9, 255)
    pixels = np.array(
        [[a, a, PAINT_COLOR, near_paint], [a_near, a_near, far, far]], dtype=np.uint8
    )
    doc = Document(size=Size(4, 2), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    before = pixels.copy()
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.on_press(ctx, 0, 0)
    percent = 5
    assert 10 <= tolerance_to_limit(percent) < 90

    tool.set_option(TOLERANCE_OPTION, percent)
    assert tool.rerun_last(ctx) is True
    after = doc.layers[0].pixels
    assert (after[:, 0:2] == np.array(PAINT_COLOR, dtype=np.uint8)).all()
    np.testing.assert_array_equal(after[:, 2:], before[:, 2:])
    doc.history.undo(doc)
    _assert_pixels(doc, before)


def test_changing_alpha_mode_after_a_fill_re_runs_it():
    """Across the boundary between two transparent indices under
    Premultiplied, stopped at it under Straight."""
    doc = make_indexed_doc()
    doc.layers[0].pixels[:, :5] = CLEAR_A
    doc.layers[0].pixels[:, 5:] = CLEAR_B
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.on_press(ctx, 1, 1)
    assert filled_mask(doc).all()

    tool.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT)
    assert tool.rerun_last(ctx) is True
    assert filled_mask(doc)[:, :5].all()
    np.testing.assert_array_equal(doc.layers[0].pixels[:, 5:], before[:, 5:])
    assert len(doc.history.undo_items()) == 1


def test_turning_per_channel_on_after_a_fill_takes_the_hue_ramp_and_no_greys():
    tool, doc, ctx, _ = _filled_ramp()
    tool.set_option(PER_CHANNEL_OPTION, True)
    assert tool.rerun_last(ctx) is True
    assert _painted(doc) == list(range(6))


# Control: deleting the `inputs == press.inputs` comparison restored and
# rewrote the fill on each call, so `_write` ran; red.
def test_unchanged_inputs_neither_flood_nor_write(monkeypatch):
    tool, doc, ctx, _ = _filled_ramp()
    floods = _counting(monkeypatch, "matching_pixels")
    writes = _counting(monkeypatch, "_write")
    revision = doc.layers[0].revision

    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is False
    tool.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_PREMULTIPLIED)
    assert tool.rerun_last(ctx) is False
    assert floods == [] and writes == []
    assert doc.layers[0].revision == revision


# Control: putting the raw Tolerance and Hue options into `_rerun_inputs`
# made each ignored edit re-run; red.
def test_an_edit_to_the_half_per_channel_leaves_unread_re_runs_nothing(monkeypatch):
    """Tolerance and the channel limits stay live whichever way Per channel
    is set, so an edit to the unread half reaches `rerun_last`, which must
    find its inputs unchanged and neither flood nor write."""
    for per_channel, ignored in (
        (False, HUE_TOLERANCE_OPTION),
        (True, TOLERANCE_OPTION),
    ):
        tool, doc, ctx, _ = _filled_ramp()
        if per_channel:
            tool.set_option(PER_CHANNEL_OPTION, True)
            assert tool.rerun_last(ctx) is True
        doc.history.mark_clean()
        pixels = doc.layers[0].pixels.copy()
        depth = len(doc.history.undo_items())
        floods = _counting(monkeypatch, "matching_pixels")
        writes = _counting(monkeypatch, "_write")

        tool.set_option(ignored, RAMP_THREE)
        assert tool.rerun_last(ctx) is False, ignored
        assert floods == [] and writes == [], ignored
        _assert_pixels(doc, pixels)
        assert len(doc.history.undo_items()) == depth
        assert doc.history.is_clean


def _walled(kind: str) -> Document:
    """The plain fixture with column 5 another value: a fill from the left
    stops at it."""
    doc = DOC_MAKERS[kind]()
    if kind == "indexed":
        doc.layers[0].pixels[:, 5] = 4
    else:
        doc.layers[0].pixels[:, 5] = (9, 9, 9, 255)
    return doc


#: A second drawing value of each kind, clear of the fixture's own.
NEW_INDEX = 6
NEW_COLOR = (1, 2, 3, 255)


def _set_primary(ctx, kind: str) -> None:
    if kind == "indexed":
        ctx.palette_index = NEW_INDEX
    else:
        ctx.primary_color = NEW_COLOR


def _holds(doc, kind: str, value) -> np.ndarray:
    pixels = doc.layers[0].pixels
    if kind == "indexed":
        return pixels == value
    return (pixels == np.array(value, dtype=np.uint8)).all(axis=2)


# Control: removing the colour-only fast path (always re-flooding) made one
# `matching_pixels` call; red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_colour_change_re_colours_the_same_cells_without_matching_again(
    kind, monkeypatch
):
    doc = _walled(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.on_press(ctx, 1, 1)
    region = filled_mask(doc)
    assert region[:, :5].all() and not region[:, 5:].any()
    floods = _counting(monkeypatch, "matching_pixels")

    _set_primary(ctx, kind)
    assert tool.rerun_last(ctx) is True
    new = NEW_INDEX if kind == "indexed" else NEW_COLOR
    np.testing.assert_array_equal(_holds(doc, kind, new), region)
    np.testing.assert_array_equal(doc.layers[0].pixels[~region], before[~region])
    assert floods == []
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    _assert_pixels(doc, before)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_secondary_fill_follows_the_secondary_colour_and_not_the_primary(kind):
    doc = _walled(kind)
    ctx, _ = context_for(doc)
    ctx.secondary_index = 5
    ctx.secondary_color = (5, 6, 7, 255)
    tool = FillTool()
    tool.on_press(ctx, 1, 1, MOD_SECONDARY)
    secondary = ctx.secondary_index if kind == "indexed" else ctx.secondary_color
    region = _holds(doc, kind, secondary)
    assert region[:, :5].all() and not region[:, 5:].any()
    pixels = doc.layers[0].pixels.copy()

    _set_primary(ctx, kind)
    assert tool.rerun_last(ctx) is False
    _assert_pixels(doc, pixels)

    if kind == "indexed":
        ctx.secondary_index = NEW_INDEX
    else:
        ctx.secondary_color = NEW_COLOR
    assert tool.rerun_last(ctx) is True
    new = NEW_INDEX if kind == "indexed" else NEW_COLOR
    np.testing.assert_array_equal(_holds(doc, kind, new), region)
    assert len(doc.history.undo_items()) == 1


# Control: flooding with `ctx.symmetry` in rerun_last left the twin at its
# pre-fill value; red.
def test_a_re_tune_keeps_the_mirror_setting_of_its_press():
    size = MIRROR_SIZES["even"]
    doc = boxed_doc("indexed", size)
    before = doc.layers[0].pixels.copy()
    ctx, _ = tools_context_for(doc)
    ctx.symmetry = SYMMETRIES["h"]
    tool = FillTool()
    tool.on_press(ctx, *PRESS)
    twins = interiors(size, mirror_flips(ctx.symmetry))
    assert twins.sum() > BOX_INTERIOR.w * BOX_INTERIOR.h
    assert (doc.layers[0].pixels[twins] == TOOLS_PAINT_INDEX).all()

    ctx.symmetry = NO_SYMMETRY
    # A tolerance that changes no region, so the re-run floods, plus a colour
    # change so it writes.
    tool.set_option(TOLERANCE_OPTION, 1)
    ctx.palette_index = NEW_INDEX
    assert tool.rerun_last(ctx) is True
    assert (doc.layers[0].pixels[twins] == NEW_INDEX).all()
    np.testing.assert_array_equal(doc.layers[0].pixels[~twins], before[~twins])


# Control: the re-run seeding through `ctx.symmetry` instead of the latched
# one floods nothing from the off-image press; red.
def test_a_re_tune_of_an_off_image_press_keeps_its_wrapped_value_and_tiling():
    """A press at x = -3 with wrap fills both seam pieces; with tiling
    toggled off, a re-tune still floods both from the latched press and
    matches the pixel it wrapped to, in the same undo step."""
    doc = seam_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = tools_context_for(doc)
    ctx.symmetry = TILE_H
    tool = FillTool()
    tool.on_press(ctx, -3, BAND_ROW)
    both = band_cells(16, BAND_PIECES)
    np.testing.assert_array_equal(changed_cells(before, doc.layers[0].pixels), both)

    ctx.symmetry = NO_SYMMETRY
    tool.set_option(TOLERANCE_OPTION, 1)
    ctx.palette_index = NEW_INDEX
    assert tool.rerun_last(ctx) is True
    assert (doc.layers[0].pixels[both] == NEW_INDEX).all()
    np.testing.assert_array_equal(doc.layers[0].pixels[~both], before[~both])
    assert len(doc.history.undo_items()) == 1


def _undo(tool, doc, ctx):
    doc.history.undo(doc)


def _lock_toggle(tool, doc, ctx):
    commands.set_layer_field(doc, 0, "locked", True)


def _stand_down(tool, doc, ctx):
    tool.stand_down(ctx)


def _swap_and_return(tool, doc, ctx):
    tool.forget_step_history()


def _forget(tool, doc, ctx):
    tool.forget_rerun()


def _edit_then_undo(tool, doc, ctx):
    commands.set_layer_field(doc, 0, "name", "renamed")
    doc.history.undo(doc)


# Control: dropping `not can_redo` from `is_current` re-ran edit-then-undo; red.
@pytest.mark.parametrize(
    "ending",
    [_undo, _lock_toggle, _stand_down, _swap_and_return, _forget, _edit_then_undo],
    ids=lambda ending: ending.__name__.strip("_"),
)
def test_each_way_the_re_tune_window_ends_leaves_the_layer_alone(ending):
    tool, doc, ctx, _ = _filled_ramp()
    ending(tool, doc, ctx)
    pixels = doc.layers[0].pixels.copy()
    items = doc.history.undo_items()
    revision = doc.layers[0].revision

    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.has_rerun is False
    assert tool.rerun_last(ctx) is False
    _assert_pixels(doc, pixels)
    assert doc.history.undo_items() == items
    assert doc.layers[0].revision == revision


@pytest.mark.parametrize(
    "ending",
    [_undo, _lock_toggle, _stand_down, _swap_and_return, _forget, _edit_then_undo],
    ids=lambda ending: ending.__name__.strip("_"),
)
def test_a_shift_fills_window_ends_the_same_ways(ending):
    """Its intent changes nothing about when the window closes."""
    doc = islands_doc("indexed")
    ctx, _ = islands_ctx(doc)
    tool = FillTool()
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    ending(tool, doc, ctx)
    pixels = doc.layers[0].pixels.copy()
    items = doc.history.undo_items()

    tool.set_option(TOLERANCE_OPTION, ISLAND_NEAR_PERCENT)
    assert tool.has_rerun is False
    assert tool.rerun_last(ctx) is False
    _assert_pixels(doc, pixels)
    assert doc.history.undo_items() == items


def test_the_next_plain_press_ends_a_shift_fills_window():
    """A plain press on the background: the re-tune that follows is that
    press's, contiguous, so C keeps its colour."""
    doc = islands_doc("indexed")
    ctx, _ = islands_ctx(doc)
    tool = FillTool()
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    tool.on_press(ctx, 0, 0)
    tool.set_option(TOLERANCE_OPTION, ISLAND_NEAR_PERCENT)
    tool.rerun_last(ctx)
    assert (doc.layers[0].pixels[SLOT_C.slices()] == ISLAND_NEAR).all()


# Control: moving `forget_rerun()` after `check_paint` in on_press let the
# re-run widen the first layer's fill; red.
def test_a_refused_press_ends_the_last_fills_window():
    tool, doc, ctx, _ = _filled_ramp(layers=2)
    doc.layers[1].locked = True  # unrecorded, so only the press can end it
    doc.active_index = 1
    tool.on_press(ctx, *RAMP_SEED)
    assert _painted(doc, layer=1) == []
    pixels = doc.layers[0].pixels.copy()

    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.rerun_last(ctx) is False
    _assert_pixels(doc, pixels)


def test_a_re_tune_writes_the_layer_the_fill_was_made_on():
    tool, doc, ctx, _ = _filled_ramp(layers=2)
    other = doc.layers[1].pixels.copy()
    doc.active_index = 1  # unrecorded
    seen = []
    ctx.invalidate = lambda rect, layer: seen.append(layer)

    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.rerun_last(ctx) is True
    assert _painted(doc) == [1, 2, 3]
    _assert_pixels(doc, other, layer=1)
    assert seen and all(layer is doc.layers[0] for layer in seen)


def test_undo_then_redo_reopens_the_re_tune_window():
    tool, doc, ctx, before = _filled_ramp()
    doc.history.undo(doc)
    doc.history.redo(doc)
    assert tool.has_rerun is True

    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.rerun_last(ctx) is True
    assert _painted(doc) == [1, 2, 3]
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    _assert_pixels(doc, before)


def test_a_fill_that_wrote_nothing_pushes_on_its_first_re_tune_and_drops_on_the_way_back():
    doc = _ramp_doc()
    before = doc.layers[0].pixels.copy()
    own = tuple(int(channel) for channel in before[RAMP_SEED[1], RAMP_SEED[0]])
    ctx, _ = context_for(doc)
    ctx.primary_color = own
    tool = FillTool()
    tool.on_press(ctx, *RAMP_SEED)
    assert not doc.history.can_undo
    assert tool.has_rerun is True

    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.rerun_last(ctx) is True
    assert _painted(doc, own) == [1, 2, 3]
    assert len(doc.history.undo_items()) == 1

    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is True
    assert not doc.history.can_undo
    _assert_pixels(doc, before)


def test_a_re_tune_that_writes_nothing_drops_the_fills_item():
    tool, doc, ctx, before = _filled_ramp()
    ctx.primary_color = tuple(int(channel) for channel in before[0, RAMP_SEED[0]])
    assert tool.rerun_last(ctx) is True
    assert not doc.history.can_undo
    _assert_pixels(doc, before)


# Control: always measuring a push against the pre-fill state (base None)
# made the first undo land on the pre-fill pixels; red.
def test_a_re_tune_after_a_save_is_its_own_step_so_undo_finds_the_saved_pixels():
    tool, doc, ctx, before = _filled_ramp()
    doc.history.mark_clean()
    saved = doc.layers[0].pixels.copy()

    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.rerun_last(ctx) is True
    assert len(doc.history.undo_items()) == 2
    tool.set_option(TOLERANCE_OPTION, RAMP_FIVE)
    assert tool.rerun_last(ctx) is True
    assert _painted(doc) == [0, 1, 2, 3, 4]
    assert len(doc.history.undo_items()) == 2

    doc.history.undo(doc)
    assert doc.history.is_clean
    _assert_pixels(doc, saved)
    doc.history.undo(doc)
    _assert_pixels(doc, before)


# Control: dropping the `mark` reset after a drop let the last re-run replace
# the saved fill's item, so the pre-fill pixels were out of reach; red.
def test_a_re_tune_after_dropping_back_to_the_saved_fill_still_pushes():
    tool, doc, ctx, before = _filled_ramp()
    doc.history.mark_clean()
    saved = doc.layers[0].pixels.copy()
    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.rerun_last(ctx) is True
    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is True
    assert len(doc.history.undo_items()) == 1
    _assert_pixels(doc, saved)

    # The clean pointer goes with the top unchanged, as a rolled-back macro's
    # `discard_redo` can leave it.
    doc.history._go_permanently_dirty()
    assert doc.history.can_replace_top
    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.rerun_last(ctx) is True
    assert len(doc.history.undo_items()) == 2
    doc.history.undo(doc)
    _assert_pixels(doc, saved)
    doc.history.undo(doc)
    _assert_pixels(doc, before)


def test_a_tolerance_step_that_adds_no_pixel_changes_nothing_and_keeps_the_window():
    tool, doc, ctx, _ = _filled_ramp()
    top = doc.history.undo_items()[-1]
    revision = doc.layers[0].revision

    tool.set_option(TOLERANCE_OPTION, RAMP_NO_NEW_PIXEL)
    assert tool.rerun_last(ctx) is False
    assert doc.layers[0].revision == revision
    assert doc.history.undo_items()[-1] is top

    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    assert tool.rerun_last(ctx) is True
    assert _painted(doc) == [1, 2, 3]
    assert len(doc.history.undo_items()) == 1


def _rects_mask(rects, size: Size) -> np.ndarray:
    mask = np.zeros((size.h, size.w), dtype=bool)
    for rect in rects:
        mask[rect.slices()] = True
    return mask


# Control: invalidating before the touch named the revision before it; red.
def test_every_re_tune_invalidate_names_the_layer_at_its_final_revision():
    """Narrowing, so the old result's cells are outside the new one's and
    only invalidating both covers what changed."""
    doc = _ramp_doc()
    seen = []
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer: seen.append((rect, layer, layer.revision)),
        primary_color=PAINT_COLOR,
    )
    tool = FillTool()
    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    tool.on_press(ctx, *RAMP_SEED)
    seen.clear()

    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is True
    layer = doc.layers[0]
    assert seen
    assert all(named is layer and revision == layer.revision for _, named, revision in seen)
    covered = _rects_mask([rect for rect, _, _ in seen], doc.size)
    assert covered[:, 1:4].all()


def test_a_narrowing_re_tune_on_an_indexed_layer_puts_back_the_original_indices():
    """The transparent index is 5, not 0, so a restore that wrote zeros, or
    that confused "transparent" with index 0, shows."""
    row = [1, 2, 2, 3, TOOLS_TRANSPARENT_INDEX, 4, 6, 2]
    pixels = np.array([row, row], dtype=np.uint8)
    doc = Document(
        size=Size(8, 2), kind=PixelKind.INDEX8, layers=[Layer(pixels=pixels)],
        palette=tools_palette(),
    )
    before = pixels.copy()
    ctx, _ = tools_context_for(doc)
    tool = FillTool()
    tool.set_option(TOLERANCE_OPTION, 7)  # 18 steps: one entry either side
    tool.on_press(ctx, 1, 0)
    assert (doc.layers[0].pixels[:, :4] == TOOLS_PAINT_INDEX).all()
    np.testing.assert_array_equal(doc.layers[0].pixels[:, 4:], before[:, 4:])

    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is True
    expected = before.copy()
    expected[:, 1:3] = TOOLS_PAINT_INDEX
    _assert_pixels(doc, expected)
    doc.history.undo(doc)
    _assert_pixels(doc, before)


def test_a_re_tune_that_raises_leaves_the_layer_and_history_as_they_were(monkeypatch):
    tool, doc, ctx, _ = _filled_ramp()
    pixels = doc.layers[0].pixels.copy()
    items = doc.history.undo_items()

    def failing(*args, **kwargs):
        raise RuntimeError("flood failed")

    monkeypatch.setattr(tool, "_flood", failing)
    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    with pytest.raises(RuntimeError, match="flood failed"):
        tool.rerun_last(ctx)
    _assert_pixels(doc, pixels)
    assert doc.history.undo_items() == items


# Control: dropping `patch.put(layer, patch.values)` from the restore left the
# new fill's cells written; red.
def test_a_re_tune_whose_record_raises_after_writing_puts_the_layer_back(monkeypatch):
    from daubed.tools import fill as fill_module

    tool, doc, ctx, _ = _filled_ramp()
    pixels = doc.layers[0].pixels.copy()
    items = doc.history.undo_items()

    def failing(*args, **kwargs):
        raise RuntimeError("record failed")

    monkeypatch.setattr(fill_module.commands, "record_pixel_diff", failing)
    tool.set_option(TOLERANCE_OPTION, RAMP_THREE)
    with pytest.raises(RuntimeError, match="record failed"):
        tool.rerun_last(ctx)
    _assert_pixels(doc, pixels)
    assert doc.history.undo_items() == items


def test_the_press_measures_the_re_tune_cost_and_a_no_op_keeps_it():
    tool, doc, ctx, _ = _filled_ramp()
    cost = tool.rerun_cost_ms
    assert cost > 0
    assert tool.rerun_last(ctx) is False
    assert tool.rerun_cost_ms == cost


# ----------------------------------------------------------------------
# Blend: how the colour is written, Overwrite by default
# ----------------------------------------------------------------------

#: Translucent, so Overwrite (alpha replaced) and Normal (alpha composited)
#: land different bytes; an opaque colour gives the same under both.
TRANSLUCENT = (40, 160, 220, 128)
#: Partly transparent, so a composite over it moves alpha as well as colour.
SHEER_BACKDROP = (200, 30, 30, 100)
WALL = (9, 9, 9, 255)


def _blend_doc(backdrop=SHEER_BACKDROP, size: Size = SIZE) -> Document:
    """A flat truecolour layer with column 7 a wall: a fill from the left
    takes columns 0 to 6."""
    pixels = np.full((size.h, size.w, 4), backdrop, dtype=np.uint8)
    pixels[:, 7] = WALL
    return Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


def _column_ramp(size: Size) -> np.ndarray:
    """A feather rising across the columns, 0 at the left edge to 255 at the
    right, so every weight between lands on some column."""
    row = np.rint(np.linspace(0, 255, size.w)).astype(np.uint8)
    return np.tile(row, (size.h, 1))


def _select(doc: Document, selection: str) -> np.ndarray | None:
    """Put `selection` ("none", "hard" or "feather") on `doc`, returning its
    uint8 coverage over the layer, or None for no selection."""
    if selection == "none":
        return None
    if selection == "hard":
        doc.selection = Selection.from_rect(Rect(2, 1, 4, 5))
        coverage = np.zeros((doc.size.h, doc.size.w), dtype=np.uint8)
        coverage[1:6, 2:6] = 255
        return coverage
    coverage = _column_ramp(doc.size)
    doc.selection = Selection.from_coverage(doc.rect, coverage)
    assert doc.selection.coverage is not None
    return coverage


def _blend_fill(doc: Document, colour, at=(3, 3), **options):
    ctx, _ = context_for(doc)
    ctx.primary_color = colour
    tool = FillTool()
    for name, value in options.items():
        tool.set_option(name, value)
    tool.on_press(ctx, *at)
    return tool, ctx


def test_blend_is_the_shared_option_with_overwrite_as_its_default():
    option = FillTool().find_option("blend")
    shared = blend_option(default="overwrite", strokes=False)
    for field in dataclasses.fields(shared):
        assert getattr(option, field.name) == getattr(shared, field.name), field.name
    assert option.default == "overwrite"
    assert FillTool().option("blend") == "overwrite"


def test_an_unknown_stored_blend_clamps_to_overwrite_not_to_the_first_choice():
    """`ChoiceOption.clamp` falls back to the default, and the Fill's is not
    the first choice (Normal is)."""
    tool = FillTool()
    tool.set_option("blend", "luminosity")
    assert tool.option("blend") == "overwrite"
    assert tool.find_option("blend").choices[0][0] == "normal"


# Control: hard-coding `mode = BlendMode.NORMAL` for `blend_for_layer`; red.
@pytest.mark.parametrize("selection", ["none", "hard", "feather"])
def test_a_default_fill_is_the_overwrite_fill_byte_for_byte(selection):
    """The default, Overwrite stored explicitly and a hand-built expectation
    all agree, with a translucent colour over a partly transparent backdrop."""
    results = []
    for options in ({}, {"blend": "overwrite"}):
        doc = _blend_doc()
        coverage = _select(doc, selection)
        before = doc.layers[0].pixels.copy()
        _blend_fill(doc, TRANSLUCENT, **options)
        results.append(doc.layers[0].pixels.copy())
    region = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    region[:, :7] = True
    expected = before.copy()
    if coverage is None:
        expected[region] = TRANSLUCENT
    else:
        weight = np.where(region, coverage, np.uint8(0))
        candidate = np.empty_like(before)
        candidate[...] = TRANSLUCENT
        expected = blend_through(before, candidate, weight)
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], expected)
    assert not np.array_equal(expected, before)
    # And Normal really is another picture here.
    doc = _blend_doc()
    _select(doc, selection)
    _blend_fill(doc, TRANSLUCENT, blend="normal")
    assert not np.array_equal(doc.layers[0].pixels, expected)


def test_a_clear_colour_at_the_default_still_clears_the_region():
    doc = _blend_doc()
    _blend_fill(doc, (0, 0, 0, 0))
    pixels = doc.layers[0].pixels
    assert (pixels[:, :7] == 0).all()
    assert (pixels[:, 7] == WALL).all()


def test_a_multiply_fill_tints_a_flat_region():
    flat = (200, 100, 60, 255)
    doc = _blend_doc(flat)
    _blend_fill(doc, (128, 128, 255, 255), blend="multiply")
    got = doc.layers[0].pixels[:, :7].astype(np.int16)
    want = np.array([round(200 * 128 / 255), round(100 * 128 / 255), 60, 255])
    assert np.abs(got - want).max() <= 1
    assert (doc.layers[0].pixels[:, 7] == WALL).all()


def test_a_translucent_normal_fill_composites_over_the_region():
    doc = _blend_doc((255, 255, 255, 255))
    _blend_fill(doc, (255, 0, 0, 128), blend="normal")
    got = doc.layers[0].pixels[:, :7].astype(np.int16)
    assert np.abs(got - np.array([255, 127, 127, 255])).max() <= 1


#: Fully transparent, with RGB that a zeroing write would visibly change.
HIDDEN = (9, 9, 9, 0)


# Control: dropping the alpha-0 exclusion and the early return together; red.
def test_a_clear_colour_under_a_blend_writes_nothing_and_overwrite_still_clears():
    for blend in ("normal", "multiply"):
        doc = _blend_doc(HIDDEN)
        doc.layers[0].pixels[:, 7] = HIDDEN  # no wall: the whole layer matches
        before = doc.layers[0].pixels.copy()
        _blend_fill(doc, (0, 0, 0, 0), blend=blend)
        _assert_pixels(doc, before)
        assert len(doc.history.undo_items()) == 0, blend
    doc = _blend_doc(HIDDEN)
    doc.layers[0].pixels[:, 7] = HIDDEN
    _blend_fill(doc, (0, 0, 0, 0), blend="overwrite")
    assert (doc.layers[0].pixels == 0).all()
    assert len(doc.history.undo_items()) == 1


# Control: dropping the alpha-0 exclusion from `changed`; red.
def test_a_feathered_blend_fill_keeps_the_rgb_under_a_pixel_it_leaves_clear():
    """An alpha-1 colour at weight 127 or less rounds alpha to 0 while the
    composite rewrites RGB; such a cell must stay as it was."""
    size = Size(16, 16)
    pixels = np.full((size.h, size.w, 4), HIDDEN, dtype=np.uint8)
    doc = Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    coverage = np.arange(256, dtype=np.uint8).reshape(16, 16)
    doc.selection = Selection.from_coverage(doc.rect, coverage)
    _blend_fill(doc, (200, 40, 40, 1), at=(5, 5), blend="normal")
    after = doc.layers[0].pixels
    faint = (coverage > 0) & (coverage <= 127)
    assert faint.any(), "some region cells must carry a faint weight"
    still_clear = after[:, :, 3] == 0
    assert (still_clear & faint).sum() == faint.sum()
    assert (after[still_clear] == HIDDEN).all()
    assert (after[coverage >= 128] == (200, 40, 40, 1)).all()
    assert len(doc.history.undo_items()) == 1


def test_an_indexed_fill_is_the_same_whichever_blend_is_stored():
    results = []
    for blend in ("normal", "overwrite", "multiply"):
        doc = make_indexed_doc()
        ctx, _ = context_for(doc)
        tool = FillTool()
        tool.set_option("blend", blend)
        tool.on_press(ctx, 1, 1)
        assert tool.option("blend") == blend
        results.append(doc.layers[0].pixels.copy())
    assert all(np.array_equal(results[0], result) for result in results[1:])
    assert (results[0] == PAINT).all()


def test_a_blend_change_after_an_indexed_fill_redraws_nothing():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = FillTool()
    tool.on_press(ctx, 1, 1)
    filled = doc.layers[0].pixels.copy()
    tool.set_option("blend", "multiply")
    assert tool.rerun_last(ctx) is False
    _assert_pixels(doc, filled)
    assert len(doc.history.undo_items()) == 1


TINT_A = (128, 200, 255, 255)
TINT_B = (60, 90, 255, 255)
FLAT = (200, 100, 60, 255)


def _fresh_fill(colour, blend: str) -> np.ndarray:
    doc = _blend_doc(FLAT)
    _blend_fill(doc, colour, blend=blend)
    return doc.layers[0].pixels.copy()


# Control: skipping the restore of the pre-fill pixels before the rewrite; red.
def test_a_colour_change_under_multiply_composites_over_the_original_not_the_fill():
    doc = _blend_doc(FLAT)
    before = doc.layers[0].pixels.copy()
    tool, ctx = _blend_fill(doc, TINT_A, blend="multiply")
    ctx.primary_color = TINT_B
    assert tool.rerun_last(ctx) is True
    _assert_pixels(doc, _fresh_fill(TINT_B, "multiply"))
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    _assert_pixels(doc, before)


def test_a_blend_change_re_tunes_in_place_reusing_the_flood():
    doc = _blend_doc(FLAT)
    before = doc.layers[0].pixels.copy()
    tool, ctx = _blend_fill(doc, TINT_A, blend="multiply")
    flooded = tool._last_fill.flooded
    assert flooded is not None
    tool.set_option("blend", "normal")
    assert tool.rerun_last(ctx) is True
    assert tool._last_fill.flooded is flooded
    _assert_pixels(doc, _fresh_fill(TINT_A, "normal"))
    assert not np.array_equal(doc.layers[0].pixels, _fresh_fill(TINT_A, "multiply"))
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    _assert_pixels(doc, before)


def _gradient_doc(size: Size) -> Document:
    ys, xs = np.mgrid[0 : size.h, 0 : size.w]
    pixels = np.empty((size.h, size.w, 4), dtype=np.uint8)
    pixels[:, :, 0] = (xs * 255 // (size.w - 1)).astype(np.uint8)
    pixels[:, :, 1] = (ys * 255 // (size.h - 1)).astype(np.uint8)
    pixels[:, :, 2] = 160
    pixels[:, :, 3] = 255
    return Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


BAND_SIZE = Size(20, 16)


def _banded_fill(selection: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A Multiply fill of a gradient through a selection narrower than the
    layer, with the before pixels and the selection's coverage as 0..1."""
    doc = _gradient_doc(BAND_SIZE)
    coverage = np.zeros((BAND_SIZE.h, BAND_SIZE.w), dtype=np.uint8)
    if selection == "hard":
        doc.selection = Selection.from_rect(Rect(3, 1, 11, 13))
        coverage[1:14, 3:14] = 255
    else:
        inner = np.arange(1, 11 * 13 + 1, dtype=np.uint16) * 255 // (11 * 13)
        coverage[1:14, 3:14] = inner.reshape(13, 11).astype(np.uint8)
        doc.selection = Selection.from_coverage(doc.rect, coverage)
    before = doc.layers[0].pixels.copy()
    tool, _ = _blend_fill(
        doc, TINT_A, at=(5, 5), blend="multiply", tolerance=100, alpha_mode=ALPHA_MODE_STRAIGHT
    )
    flooded = tool._last_fill.flooded
    assert flooded.rect.w < BAND_SIZE.w, "the window must be a strided view"
    return doc.layers[0].pixels.copy(), before, coverage.astype(np.float32) / 255.0


# Control: scattering each band into the next band's rows; red.
@pytest.mark.parametrize("selection", ["hard", "feather"])
def test_a_banded_blend_fill_is_the_whole_window_composite(selection, monkeypatch):
    from daubed.tools import fill as fill_module

    whole, before, coverage = _banded_fill(selection)
    expected = composite_blend(before, TINT_A, coverage, BlendMode.MULTIPLY)
    np.testing.assert_array_equal(whole, expected)
    monkeypatch.setattr(fill_module, "FILL_COMPOSITE_ROWS", 3)
    banded, _, _ = _banded_fill(selection)
    np.testing.assert_array_equal(banded, whole)
    assert not np.array_equal(whole, before)


# Control: remeasuring the cost on a reflood only; red.
def test_a_blend_re_tune_measures_its_own_cost(monkeypatch):
    from daubed.tools import fill as fill_module

    doc = _blend_doc(FLAT)
    tool, ctx = _blend_fill(doc, TINT_A)
    tool.rerun_cost_ms = -1.0  # a sentinel: only a remeasure can lift it past 50
    real = fill_module.paint_composite

    def slow(*args, **kwargs):
        time.sleep(0.05)
        return real(*args, **kwargs)

    monkeypatch.setattr(fill_module, "paint_composite", slow)
    tool.set_option("blend", "multiply")
    assert tool.rerun_last(ctx) is True
    assert tool.rerun_cost_ms >= 50
