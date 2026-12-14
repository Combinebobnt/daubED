"""The Recolour tool: a hard dab that writes only where the pixel under it
already matches a reference value.

**The indexed fixture puts the transparent index at 5, not 0**, and carries a
second fully transparent index with different colour channels, so a blank
`np.zeros` layer cannot stand in for "transparent" and Premultiplied is
distinguishable from Straight. It also carries a duplicate-RGB pair (indices 2
and 6, both opaque): a tool that compared colours instead of indices would
recolour both, and the swap tests below require it to recolour one.

Hard-dab expectations use the footprint of an independent stroke over the
same gesture, so "exactly the matching pixels under the dab" is checked
without consulting this tool's output. Real Pencil supplies size 1; an
adjustable hard-stroke reference supplies larger dabs.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from stroke_fixtures import (
    PATHS,
    SELECTIONS,
    TIERS,
    PerDabRecolour,
    apply_tier,
    assert_reference_mro,
    gesture,
    make_selection,
    run_pair,
)

from daubed.core.colour_match import tolerance_to_limit
from daubed.core.document import Document
from daubed.core.geometry import MirrorAxes, Rect, Size, Symmetry, symmetry_copies
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.transform import PointF
from daubed.tools.base import MOD_SECONDARY, MOD_SHIFT, ToolContext
from daubed.tools.brush import INDEXED_FORCES_STIPPLE, BrushTool
from daubed.tools.fill import (
    ALPHA_MODE_OPTION,
    ALPHA_MODE_PREMULTIPLIED,
    ALPHA_MODE_SCHEMA,
    ALPHA_MODE_STRAIGHT,
    ALPHA_TOLERANCE_OPTION,
    CHANNEL_LIMIT_OPTIONS,
    FILL_WRITES_NOTE,
    HUE_TOLERANCE_OPTION,
    PER_CHANNEL_OPTION,
    TOLERANCE_OPTION,
    FillTool,
    matching_value,
    tolerance_tip,
)
from daubed.tools.pencil import PencilTool
from daubed.tools.recolour import (
    RECOLOUR_ANTIALIAS_TIP,
    RECOLOUR_WRITES_NOTE,
    SAMPLING_ONCE,
    SAMPLING_SECONDARY,
    SHADING_CHOICES,
    SHADING_FLATTEN,
    SHADING_KEEP,
    SHADING_TIP,
    SHIFT_FROM_AVERAGE,
    SHIFT_FROM_CHOICES,
    SHIFT_FROM_REFERENCE,
    SHIFT_FROM_TIP,
    RecolourTool,
)
from daubed.tools.select import MATCH_CONTIGUOUS, MATCH_GLOBAL, MATCH_TIP, WandSelectTool
from tests.hard_stroke_reference import HardStrokeReference

SIZE = Size(16, 12)

BACKGROUND = 1
DUP_A = 2
SECONDARY = 3
TRANSPARENT = 5
DUP_B = 6
PAINT = 7
CLEAR_B = 9

#: Truecolour stand-ins for the same layout. `NEAR` differs from `REF` by one
#: in one channel, which is the nearest a colour can come without matching.
PAINT_COLOR = (12, 200, 90, 255)
SECONDARY_COLOR = (240, 40, 160, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)
REF_COLOR = (40, 80, 120, 255)
NEAR_COLOR = (40, 80, 121, 255)
CLEAR_A_COLOR = (0, 0, 0, 0)
CLEAR_B_COLOR = (50, 60, 70, 0)

#: Per kind: (paint, secondary, background, reference band, neighbour band,
#: first transparent, second transparent).
VALUES = {
    "indexed": (PAINT, SECONDARY, BACKGROUND, DUP_A, DUP_B, TRANSPARENT, CLEAR_B),
    "rgba": (
        PAINT_COLOR,
        SECONDARY_COLOR,
        BACKGROUND_COLOR,
        REF_COLOR,
        NEAR_COLOR,
        CLEAR_A_COLOR,
        CLEAR_B_COLOR,
    ),
}

#: Rows the layout below uses.
PAINT_ROW = 1
BAND_ROWS = slice(3, 6)
BAND_ROW = 4
CLEAR_ROW = 8
SECONDARY_ROW = 10


def make_palette() -> Palette:
    entries = np.zeros((10, 4), dtype=np.uint8)
    for i in range(10):
        entries[i] = (i * 17 + 3, 255 - i * 11, i * 5 + 1, 255)
    entries[DUP_B] = entries[DUP_A]
    entries[TRANSPARENT, 3] = 0
    entries[CLEAR_B, 3] = 0
    return Palette(entries=entries, trns_length=10)


def make_doc(kind: str, with_secondary: bool = False) -> Document:
    """Background, a row of the paint value, a reference band beside a
    neighbour band, a row of two transparent values, and optionally a row of
    the secondary value."""
    paint, secondary, background, ref, near, clear_a, clear_b = VALUES[kind]
    half = SIZE.w // 2
    if kind == "indexed":
        pixels = np.full((SIZE.h, SIZE.w), background, dtype=np.uint8)
    else:
        pixels = np.full((SIZE.h, SIZE.w, 4), background, dtype=np.uint8)
    pixels[PAINT_ROW] = paint
    pixels[BAND_ROWS, :half] = ref
    pixels[BAND_ROWS, half:] = near
    pixels[CLEAR_ROW, :half] = clear_a
    pixels[CLEAR_ROW, half:] = clear_b
    if with_secondary:
        pixels[SECONDARY_ROW] = secondary
    layer = Layer(pixels=pixels, name="L0")
    if kind == "indexed":
        return Document(
            size=SIZE, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
        )
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[layer])


KINDS = sorted(VALUES)


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[Rect, Layer | None]] = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


def context_for(doc: Document, **overrides) -> tuple[ToolContext, Recorder]:
    recorder = Recorder()
    fields = dict(
        palette_index=PAINT,
        primary_color=PAINT_COLOR,
        secondary_index=SECONDARY,
        secondary_color=SECONDARY_COLOR,
    )
    fields.update(overrides)
    return ToolContext(document=doc, invalidate=recorder, **fields), recorder


def recolour(**options) -> RecolourTool:
    tool = RecolourTool()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def stroke(tool, ctx, points, modifiers=0):
    """Press, move through the rest, release: one whole gesture."""
    first, *rest = points
    tool.on_press(ctx, *first, modifiers)
    for point in rest:
        tool.on_move(ctx, *point, modifiers)
    tool.on_release(ctx, *points[-1], modifiers)


def footprint(points, size=1) -> np.ndarray:
    """The hard dab's reach, independent of Recolour's matching and writes.

    Keep the real Pencil at size 1; only larger dabs need the reference schema.
    """
    doc = make_doc("indexed")
    doc.layers[0].pixels[:] = BACKGROUND
    ctx, _ = context_for(doc)
    reference = PencilTool() if size == 1 else HardStrokeReference()
    reference.set_option("size", size)
    stroke(reference, ctx, points)
    return doc.layers[0].pixels == PAINT


def is_value(pixels: np.ndarray, value) -> np.ndarray:
    if pixels.ndim == 2:
        return pixels == value
    return (pixels == np.asarray(value, dtype=np.uint8)).all(axis=2)


def expected_after(before, reach, matching, value) -> np.ndarray:
    after = before.copy()
    after[reach & matching] = value
    return after


def test_the_fixtures_are_not_hollow():
    palette = make_palette()
    assert TRANSPARENT != 0
    assert palette.opaque_lut[0]
    assert not palette.opaque_lut[TRANSPARENT]
    assert not palette.opaque_lut[CLEAR_B]
    assert not np.array_equal(palette.entries[TRANSPARENT], palette.entries[CLEAR_B])
    # The duplicate pair: identical colour, both opaque, different indices.
    assert np.array_equal(palette.entries[DUP_A], palette.entries[DUP_B])
    assert palette.opaque_lut[DUP_A] and palette.opaque_lut[DUP_B]
    for kind in KINDS:
        values = VALUES[kind]
        assert len({str(v) for v in values}) == len(values), kind


# ----------------------------------------------------------------------
# Schema and class attributes
# ----------------------------------------------------------------------


def test_the_options_are_reference_shading_shift_from_flood_size_tip_hardness_antialias_spacing_alpha_mode_and_tolerance():  # noqa: E501
    """Alpha mode, then the tolerance group, last: the fill's and the wand's
    order, so the strip's fold takes the group first."""
    tool = RecolourTool()
    schema = {option.name: option for option in tool.options_schema()}
    assert list(schema) == [
        "sampling",
        "shading",
        "shift_from",
        "flood",
        "size",
        "tip",
        "hardness",
        "antialias",
        "spacing",
        ALPHA_MODE_OPTION,
        TOLERANCE_OPTION,
        PER_CHANNEL_OPTION,
        *CHANNEL_LIMIT_OPTIONS,
    ]
    assert schema["sampling"].label == "Reference"
    assert schema["sampling"].default == SAMPLING_ONCE
    assert schema["flood"].label == "Flood"
    # Global first and by default: what the tool did before Flood existed.
    assert schema["flood"].choices == (
        (MATCH_GLOBAL, "Global"),
        (MATCH_CONTIGUOUS, "Contiguous"),
    )
    assert schema["flood"].default == MATCH_GLOBAL
    # Its own tip: the wand's speaks of selecting.
    assert schema["flood"].tip and schema["flood"].tip != MATCH_TIP
    assert schema["size"].minimum == 1 and schema["size"].default == 1
    # 100 by default: the clean swap stays the out-of-box behaviour.
    assert schema["hardness"].default == 100
    assert (schema["hardness"].minimum, schema["hardness"].maximum) == (0, 100)
    assert schema["hardness"].slider is True
    assert schema["spacing"].default == 1
    # The last refusing option is built: nothing here is declared and unbuilt.
    assert all(option.is_built for option in schema.values())
    # The shared object, not a copy that could drift in label or tip.
    assert schema[ALPHA_MODE_OPTION] is ALPHA_MODE_SCHEMA
    assert tool.option(ALPHA_MODE_OPTION) == ALPHA_MODE_PREMULTIPLIED


def test_the_hardness_tip_says_100_is_a_hard_edge():
    """Not "a hard disc": a translucent colour blends at 100, so the dab is
    hard-edged without being a solid overwrite."""
    schema = {option.name: option for option in RecolourTool().options_schema()}
    assert schema["hardness"].tip.endswith(" 100 is a hard edge.")


def test_recolour_carries_the_wands_tolerance_group_with_its_own_verb_and_note():
    """One declaration, so the three tools cannot drift: every field of the
    group is the wand's but the Tolerance tip, which names Recolour and ends
    with its note. The wand's and the fill's tips are what they were, so
    Recolour's note (Secondary colour's reference included) reached neither."""
    schema = RecolourTool().options_schema()
    group = schema[[option.name for option in schema].index(TOLERANCE_OPTION) :]
    wand = {option.name: option for option in WandSelectTool().options_schema()}
    fill = {option.name: option for option in FillTool().options_schema()}
    assert [option.name for option in group] == [
        TOLERANCE_OPTION, PER_CHANNEL_OPTION, *CHANNEL_LIMIT_OPTIONS
    ]
    for option in group:
        theirs = wand[option.name]
        assert type(option) is type(theirs), option.name
        assert (option.label, option.default, option.group) == (
            theirs.label, theirs.default, theirs.group
        ), option.name
        if option.name == TOLERANCE_OPTION:
            assert option.slider and theirs.slider
            assert option.tip == f"{tolerance_tip('recoloured')} {RECOLOUR_WRITES_NOTE}"
        else:
            assert option.tip == theirs.tip == fill[option.name].tip, option.name
    assert wand[TOLERANCE_OPTION].tip == tolerance_tip("selected")
    assert fill[TOLERANCE_OPTION].tip == f"{tolerance_tip('filled')} {FILL_WRITES_NOTE}"
    # The shared tip measures from "the one you click"; the note corrects it.
    assert "Secondary colour" in RECOLOUR_WRITES_NOTE


def test_the_class_attributes_the_design_depends_on():
    assert RecolourTool.wants_secondary_drag is True
    assert RecolourTool.history_description == "Recolour"
    # The Brush's coverage buffer and soft `_stamp` are what Hardness rides on.
    assert issubclass(RecolourTool, BrushTool)
    # The panel's written row carries the tip; a shipped class carries none.
    assert RecolourTool.status_tip == ""


# ----------------------------------------------------------------------
# The swap itself
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_stroke_swaps_exactly_the_matching_pixels_under_the_dab(kind):
    """Across the reference band, its neighbour and the background: only the
    reference changes. On the indexed fixture the neighbour is a duplicate
    colour at a different index, so a colour comparison would take it too."""
    paint, _secondary, _background, ref, near, _a, _b = VALUES[kind]
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = [(1, BAND_ROW), (14, BAND_ROW), (14, BAND_ROW + 3)]

    stroke(recolour(size=3), ctx, points)

    reach = footprint(points, size=3)
    assert (reach & is_value(before, near)).any(), "the stroke never crossed the neighbour"
    assert (reach & ~is_value(before, ref)).any()
    expected = expected_after(before, reach, is_value(before, ref), paint)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert not np.array_equal(expected, before)


@pytest.mark.parametrize("kind", KINDS)
def test_a_wide_dab_at_the_default_hardness_is_a_hard_disc_with_no_dither(kind):
    """One size-13 dab, so its rim lands on reference pixels rather than
    inside a later dab's solid core the way a stroke along the band would.
    Every matching pixel of the hard disc takes the paint value whole."""
    paint, _secondary, _background, ref, _near, _a, _b = VALUES[kind]
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    press = [(1, BAND_ROW)]

    stroke(recolour(size=13), ctx, press)

    reach = footprint(press, size=13)
    matching = is_value(before, ref)
    # The disc's outer ring reaches the band, so a soft rim would show there.
    rows, cols = np.nonzero(reach & matching)
    assert np.hypot(cols - 1, rows - BAND_ROW).max() > 5
    expected = expected_after(before, reach, matching, paint)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


@pytest.mark.parametrize("kind", KINDS)
def test_the_right_button_recolours_the_clicked_value_to_the_secondary(kind):
    _paint, secondary, _background, ref, _near, _a, _b = VALUES[kind]
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = [(2, BAND_ROW), (13, BAND_ROW)]

    stroke(recolour(), ctx, points, modifiers=MOD_SECONDARY)

    expected = expected_after(before, footprint(points), is_value(before, ref), secondary)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


# ----------------------------------------------------------------------
# Nothing to change: no pixels written, no history item
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_stroke_wholly_over_non_matching_pixels_writes_nothing_and_records_nothing(kind):
    """The `_clip is None` guard's positive control. The reference is the
    secondary colour and the layer holds none of it, so nothing matches; a
    `None` clip passed through to the base stamp would read as "unclipped"
    and paint the whole dab."""
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, recorder = context_for(doc)

    stroke(
        recolour(sampling=SAMPLING_SECONDARY, size=5),
        ctx,
        [(2, BAND_ROW), (13, BAND_ROW)],
    )

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert recorder.calls == []


@pytest.mark.parametrize("kind", KINDS)
def test_a_press_in_the_overscroll_margin_paints_nothing_even_inside_the_image(kind):
    """Clicked-pixel mode with no pixel under the press has no reference, so
    the stroke stays inert when it crosses into the image."""
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    stroke(recolour(size=3), ctx, [(-4, BAND_ROW), (10, BAND_ROW)])

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


@pytest.mark.parametrize("kind", KINDS)
def test_a_stroke_away_from_the_reference_leaves_pixels_alone(kind):
    """The reference exists elsewhere on the layer, just not under the stroke,
    so the clip is real and simply excludes every dab."""
    doc = make_doc(kind, with_secondary=True)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    stroke(
        recolour(sampling=SAMPLING_SECONDARY, size=3),
        ctx,
        [(2, BAND_ROW), (13, BAND_ROW)],
    )

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


@pytest.mark.parametrize("kind", KINDS)
def test_recolouring_with_the_value_already_there_records_nothing(kind):
    """The no-op guard: the clicked pixel already holds the paint value, so
    the stroke would rewrite every matching pixel with itself."""
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    stroke(recolour(size=3), ctx, [(2, PAINT_ROW), (13, PAINT_ROW)])

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# Secondary-colour mode
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_secondary_mode_left_drag_swaps_the_secondary_for_the_primary(kind):
    paint, secondary, _background, _ref, _near, _a, _b = VALUES[kind]
    doc = make_doc(kind, with_secondary=True)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = [(1, SECONDARY_ROW), (14, SECONDARY_ROW)]

    stroke(recolour(sampling=SAMPLING_SECONDARY, size=3), ctx, points)

    expected = expected_after(
        before, footprint(points, size=3), is_value(before, secondary), paint
    )
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert doc.history.can_undo


@pytest.mark.parametrize("kind", KINDS)
def test_secondary_mode_right_drag_swaps_the_primary_for_the_secondary(kind):
    """Rather than being a no-op: a right-drag paints the secondary, so the
    reference has to be the other one, the primary."""
    paint, secondary, _background, _ref, _near, _a, _b = VALUES[kind]
    doc = make_doc(kind, with_secondary=True)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = [(1, PAINT_ROW), (14, PAINT_ROW)]

    stroke(
        recolour(sampling=SAMPLING_SECONDARY, size=3),
        ctx,
        points,
        modifiers=MOD_SECONDARY,
    )

    expected = expected_after(
        before, footprint(points, size=3), is_value(before, paint), secondary
    )
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert not np.array_equal(expected, before)


# ----------------------------------------------------------------------
# The document's own selection
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_the_selection_clips_the_recolour(kind):
    paint, _secondary, _background, ref, _near, _a, _b = VALUES[kind]
    doc = make_doc(kind)
    doc.selection = Selection.from_rect(Rect(0, 0, 5, SIZE.h))
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = [(1, BAND_ROW), (7, BAND_ROW)]

    stroke(recolour(), ctx, points)

    inside = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    inside[:, :5] = True
    reach = footprint(points)
    # The stroke really crosses the edge onto reference pixels outside it.
    assert (reach & ~inside & is_value(before, ref)).any()
    expected = expected_after(before, reach & inside, is_value(before, ref), paint)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


@pytest.mark.parametrize("kind", KINDS)
def test_a_selection_holding_no_matching_pixel_records_nothing(kind):
    doc = make_doc(kind)
    doc.selection = Selection.from_rect(Rect(0, 9, SIZE.w, 3))
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    stroke(recolour(size=7), ctx, [(2, BAND_ROW), (13, BAND_ROW)])

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# History
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_stroke_is_one_history_item_and_undo_redo_are_exact(kind):
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    stroke(
        recolour(size=3),
        ctx,
        [(1, BAND_ROW), (6, BAND_ROW), (6, BAND_ROW + 1), (1, BAND_ROW + 1)],
    )
    after = doc.layers[0].pixels.copy()
    assert not np.array_equal(after, before)
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Recolour"

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_cancel_restores_every_pixel_and_records_nothing():
    doc = make_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = recolour(size=3)
    tool.on_press(ctx, 1, BAND_ROW)
    tool.on_move(ctx, 6, BAND_ROW)
    assert not np.array_equal(doc.layers[0].pixels, before)

    tool.on_cancel(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# Alpha mode
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_premultiplied_recolours_every_fully_transparent_value(kind):
    """The press lands on the first transparent value; the row also holds a
    second one with different colour channels, which Premultiplied treats as
    the same value."""
    paint, _secondary, _background, _ref, _near, clear_a, clear_b = VALUES[kind]
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = [(1, CLEAR_ROW), (14, CLEAR_ROW)]

    stroke(recolour(), ctx, points)

    clear = is_value(before, clear_a) | is_value(before, clear_b)
    reach = footprint(points)
    assert (reach & is_value(before, clear_b)).any()
    np.testing.assert_array_equal(
        doc.layers[0].pixels, expected_after(before, reach, clear, paint)
    )


@pytest.mark.parametrize("kind", KINDS)
def test_straight_recolours_only_the_clicked_transparent_value(kind):
    paint, _secondary, _background, _ref, _near, clear_a, _b = VALUES[kind]
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = [(1, CLEAR_ROW), (14, CLEAR_ROW)]

    stroke(recolour(**{ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT}), ctx, points)

    np.testing.assert_array_equal(
        doc.layers[0].pixels,
        expected_after(before, footprint(points), is_value(before, clear_a), paint),
    )


def test_premultiplied_with_the_clicked_value_as_paint_still_writes_the_other_one():
    """Why the no-op guard asks the mask rather than comparing the reference
    with the paint value: here the two are equal and pixels still change."""
    doc = make_doc("indexed")
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc, palette_index=TRANSPARENT)
    points = [(1, CLEAR_ROW), (14, CLEAR_ROW)]

    stroke(recolour(), ctx, points)

    reach = footprint(points)
    expected = expected_after(before, reach, before == CLEAR_B, TRANSPARENT)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(doc.history.undo_items()) == 1

    # Straight has nothing to change in the same gesture, and records nothing.
    doc = make_doc("indexed")
    ctx, _ = context_for(doc, palette_index=TRANSPARENT)
    stroke(recolour(**{ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT}), ctx, points)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


@pytest.mark.parametrize("kind", KINDS)
def test_premultiplied_differences_outside_the_selection_record_nothing(kind):
    """The no-op guard asks the match inside the selection. The only matching
    value that differs from the paint lies outside it, so nothing can change."""
    _paint, _secondary, _background, _ref, _near, clear_a, clear_b = VALUES[kind]
    doc = make_doc(kind)
    doc.selection = Selection.from_rect(Rect(0, 0, SIZE.w // 2, SIZE.h))
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc, palette_index=TRANSPARENT, primary_color=CLEAR_A_COLOR)
    # The whole match does differ, so a guard over it alone would let this through.
    assert (is_value(before, clear_b) & ~doc.selection.to_mask(SIZE)).any()

    stroke(recolour(), ctx, [(1, CLEAR_ROW), (6, CLEAR_ROW)])

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


@pytest.mark.parametrize("kind", KINDS)
def test_premultiplied_differences_inside_the_selection_still_record(kind):
    _paint, _secondary, _background, _ref, _near, clear_a, clear_b = VALUES[kind]
    doc = make_doc(kind)
    inside = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    inside[:, SIZE.w // 2 :] = True
    doc.selection = Selection.from_rect(Rect(SIZE.w // 2, 0, SIZE.w // 2, SIZE.h))
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc, palette_index=TRANSPARENT, primary_color=CLEAR_A_COLOR)
    points = [(1, CLEAR_ROW), (14, CLEAR_ROW)]

    stroke(recolour(), ctx, points)

    reach = footprint(points)
    expected = expected_after(before, reach & inside, is_value(before, clear_b), clear_a)
    assert not np.array_equal(expected, before)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(doc.history.undo_items()) == 1


# ----------------------------------------------------------------------
# Flood
# ----------------------------------------------------------------------

#: Two blobs of one value on the band rows, background between them.
BLOB_A = (slice(3, 6), slice(1, 5))
BLOB_B = (slice(3, 6), slice(11, 15))
#: From inside blob A to inside blob B, through the background between.
ACROSS_BLOBS = [(2, BAND_ROW), (12, BAND_ROW)]


def make_two_blobs(kind: str, value) -> Document:
    doc = make_doc(kind)
    pixels = doc.layers[0].pixels
    pixels[BAND_ROWS] = VALUES[kind][2]
    pixels[BLOB_A] = value
    pixels[BLOB_B] = value
    return doc


def blob_masks() -> tuple[np.ndarray, np.ndarray]:
    a = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    b = np.zeros_like(a)
    a[BLOB_A] = True
    b[BLOB_B] = True
    return a, b


@pytest.mark.parametrize("kind", KINDS)
def test_contiguous_recolours_only_the_pressed_blob_and_global_both(kind):
    paint, _secondary, _background, ref, _near, _a, _b = VALUES[kind]
    reach = footprint(ACROSS_BLOBS, size=3)
    a, b = blob_masks()
    # The stroke really reaches the second blob, so leaving it alone is Flood's doing.
    assert (reach & b).any()

    doc = make_two_blobs(kind, ref)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, ACROSS_BLOBS)
    np.testing.assert_array_equal(
        doc.layers[0].pixels, expected_after(before, reach & a, a, paint)
    )
    assert len(doc.history.undo_items()) == 1

    doc = make_two_blobs(kind, ref)
    ctx, _ = context_for(doc)
    stroke(recolour(size=3, flood=MATCH_GLOBAL), ctx, ACROSS_BLOBS)
    np.testing.assert_array_equal(
        doc.layers[0].pixels, expected_after(before, reach, a | b, paint)
    )


@pytest.mark.parametrize("kind", KINDS)
def test_secondary_mode_floods_globally_whatever_is_stored(kind):
    """The press lands on the first blob, so a Contiguous flood that ignored
    the mode would recolour that blob alone."""
    paint, secondary, _background, _ref, _near, _a, _b = VALUES[kind]
    doc = make_two_blobs(kind, secondary)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = recolour(sampling=SAMPLING_SECONDARY, size=3, flood=MATCH_CONTIGUOUS)

    stroke(tool, ctx, ACROSS_BLOBS)

    a, b = blob_masks()
    reach = footprint(ACROSS_BLOBS, size=3)
    np.testing.assert_array_equal(
        doc.layers[0].pixels, expected_after(before, reach, a | b, paint)
    )
    # Derived, not written back: switching the mode back restores Contiguous.
    assert tool.option("flood") == MATCH_CONTIGUOUS


# Controls: dropping the Shift condition from `_begin_stroke` left blob B
# alone; painting the whole clip at the press recoloured blob cells outside
# the dabs; red.
@pytest.mark.parametrize("kind", KINDS)
def test_shift_at_the_press_recolours_both_blobs_on_contiguous_under_the_dabs_alone(kind):
    """Shift held only for the press, then let go for every move and the
    release: both blobs change where the dabs pass, and the blob cells the
    dabs miss stay. One undo step, Flood still reads Contiguous, and the next
    stroke without Shift is contiguous again."""
    paint, _secondary, _background, ref, _near, _a, _b = VALUES[kind]
    reach = footprint(ACROSS_BLOBS, size=3)
    a, b = blob_masks()
    assert ((a | b) & ~reach).any(), "the premise: cells the dabs miss"

    doc = make_two_blobs(kind, ref)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = recolour(size=3, flood=MATCH_CONTIGUOUS)
    first, *rest = ACROSS_BLOBS
    tool.on_press(ctx, *first, MOD_SHIFT)
    for point in rest:
        tool.on_move(ctx, *point, 0)
    tool.on_release(ctx, *ACROSS_BLOBS[-1], 0)
    np.testing.assert_array_equal(
        doc.layers[0].pixels, expected_after(before, reach, a | b, paint)
    )
    assert len(doc.history.undo_items()) == 1
    assert tool.option("flood") == MATCH_CONTIGUOUS
    assert tool.option_state("flood").value == MATCH_CONTIGUOUS
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)

    for later in (0, MOD_SHIFT):
        doc = make_two_blobs(kind, ref)
        ctx, _ = context_for(doc)
        tool.on_press(ctx, *first, 0)
        for point in rest:
            tool.on_move(ctx, *point, later)
        tool.on_release(ctx, *ACROSS_BLOBS[-1], later)
        np.testing.assert_array_equal(
            doc.layers[0].pixels, expected_after(before, reach & a, a, paint)
        )


@pytest.mark.parametrize("kind", KINDS)
def test_a_shift_stroke_started_outside_the_selection_recolours_inside_it(kind):
    """The Contiguous counterpart records nothing; with Shift the press's
    reference still holds, and only the selected blob changes."""
    paint, _secondary, _background, ref, _near, _a, _b = VALUES[kind]
    inside = Rect(SIZE.w // 2, 0, SIZE.w // 2, SIZE.h)
    selected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    selected[inside.slices()] = True
    reach = footprint(ACROSS_BLOBS, size=3)
    a, b = blob_masks()

    doc = make_two_blobs(kind, ref)
    doc.selection = Selection.from_rect(inside)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, ACROSS_BLOBS, MOD_SHIFT)
    np.testing.assert_array_equal(
        doc.layers[0].pixels, expected_after(before, reach & selected, a | b, paint)
    )
    assert (reach & b & selected).any() and not (reach & a & selected).any()


@pytest.mark.parametrize("percent", [0, 1])
@pytest.mark.parametrize("kind", KINDS)
def test_a_shift_contiguous_stroke_is_a_global_one_under_mirror_and_tolerance(kind, percent):
    """Blob B holds the near value, one step off, so it matches at 1 % and
    not at 0. Under a mirror and each tolerance, a Shift stroke on
    Contiguous makes the bytes a plain Global stroke does: the same matcher,
    the same dab copies and limits."""
    _paint, _secondary, _background, ref, near, _a, _b = VALUES[kind]
    results = []
    for flood, modifiers in ((MATCH_GLOBAL, 0), (MATCH_CONTIGUOUS, MOD_SHIFT)):
        doc = make_two_blobs(kind, ref)
        doc.layers[0].pixels[BLOB_B] = near
        before = doc.layers[0].pixels.copy()
        ctx, _ = context_for(doc, symmetry=Symmetry(horizontal=True))
        stroke(
            recolour(size=3, flood=flood, tolerance=percent), ctx, INSIDE_BLOB_A, modifiers
        )
        results.append(doc.layers[0].pixels.copy())
    np.testing.assert_array_equal(results[0], results[1])
    _a_mask, b = blob_masks()
    assert (results[1][b] != before[b]).any() == bool(percent)


@pytest.mark.parametrize("kind", KINDS)
def test_a_contiguous_press_outside_the_selection_records_nothing(kind):
    """The second blob is inside the selection and under the stroke, so a
    Global stroke over the same gesture does paint, and only the flood's seed
    being outside it stops this one."""
    paint, _secondary, _background, ref, _near, _a, _b = VALUES[kind]
    inside = Rect(SIZE.w // 2, 0, SIZE.w // 2, SIZE.h)

    doc = make_two_blobs(kind, ref)
    doc.selection = Selection.from_rect(inside)
    before = doc.layers[0].pixels.copy()
    ctx, recorder = context_for(doc)
    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, ACROSS_BLOBS)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert recorder.calls == []

    doc = make_two_blobs(kind, ref)
    doc.selection = Selection.from_rect(inside)
    ctx, _ = context_for(doc)
    stroke(recolour(size=3, flood=MATCH_GLOBAL), ctx, ACROSS_BLOBS)
    assert not np.array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("kind", KINDS)
def test_contiguous_premultiplied_floods_across_two_transparent_values(kind):
    """The clear row holds two different fully transparent values side by
    side, which Premultiplied counts as one region. A third patch of the
    second value sits apart from it, under the stroke, and must stay."""
    paint, _secondary, _background, _ref, _near, clear_a, clear_b = VALUES[kind]
    doc = make_doc(kind)
    doc.layers[0].pixels[SECONDARY_ROW, 10:14] = clear_b
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    points = [(1, CLEAR_ROW), (14, CLEAR_ROW), (12, SECONDARY_ROW)]

    stroke(recolour(flood=MATCH_CONTIGUOUS), ctx, points)

    region = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    region[CLEAR_ROW] = True
    reach = footprint(points)
    assert (reach & is_value(before, clear_b) & ~region).any()
    assert (reach & is_value(before, clear_b) & region).any()
    np.testing.assert_array_equal(
        doc.layers[0].pixels, expected_after(before, reach, region, paint)
    )


def test_flood_stays_live_showing_the_stored_value_in_secondary_mode():
    """The paint path works as Global there (`effective_flood`); the strip
    shows what is stored, so Contiguous can be set before Reference moves."""
    tool = recolour(flood=MATCH_CONTIGUOUS)
    for sampling in (tool.option("sampling"), SAMPLING_SECONDARY):
        tool.set_option("sampling", sampling)
        for stored in (MATCH_CONTIGUOUS, MATCH_GLOBAL):
            tool.set_option("flood", stored)
            state = tool.option_state("flood")
            assert (state.enabled, state.value, state.reason) == (True, stored, "")
    tool.set_option("flood", MATCH_CONTIGUOUS)
    assert tool.effective_flood() == MATCH_GLOBAL

    # Every other option falls through to the stored value.
    tool.set_option("size", 7)
    state = tool.option_state("size")
    assert (state.enabled, state.value) == (True, 7)


# ----------------------------------------------------------------------
# Hardness
# ----------------------------------------------------------------------

#: Across the boundary between the reference band and its neighbour, so a
#: soft rim lands on matching and non-matching pixels alike.
ACROSS_BOUNDARY = [(6, BAND_ROW), (8, BAND_ROW)]


def brush_stroke(kind, points, primary_color=PAINT_COLOR, **options) -> np.ndarray:
    """The same gesture with the Brush, which paints its soft rim over
    whatever lies under it: the independent oracle for the rim's coverage."""
    doc = make_doc(kind)
    ctx, _ = context_for(doc, primary_color=primary_color)
    brush = BrushTool()
    for name, value in options.items():
        brush.set_option(name, value)
    stroke(brush, ctx, points)
    return doc.layers[0].pixels.copy()


def test_a_soft_rim_blends_matching_pixels_and_leaves_the_rest_byte_identical():
    _paint, _secondary, _background, ref, _near, _a, _b = VALUES["rgba"]
    doc = make_doc("rgba")
    before = doc.layers[0].pixels.copy()
    matching = is_value(before, ref)
    painted = brush_stroke("rgba", ACROSS_BOUNDARY, size=9, hardness=30)
    brushed = (painted != before).any(axis=2)
    # The Brush's rim really does reach past the reference, so keeping out of
    # it is the match mask's doing.
    assert (brushed & ~matching).any()

    ctx, _ = context_for(doc)
    stroke(recolour(size=9, hardness=30), ctx, ACROSS_BOUNDARY)

    after = doc.layers[0].pixels
    expected = np.where(matching[:, :, None], painted, before)
    np.testing.assert_array_equal(after, expected)
    # Partly blended somewhere: neither the reference nor the paint colour.
    blended = matching & ~is_value(after, ref) & ~is_value(after, PAINT_COLOR)
    assert blended.any()


#: Half-transparent paint, which the Brush blends over what lies under it.
TRANSLUCENT = (12, 200, 90, 128)

#: `TRANSLUCENT` over `REF_COLOR` at full coverage.
TRANSLUCENT_OVER_REF = (26, 140, 105, 255)


@pytest.mark.parametrize("hardness", [99, 100])
def test_a_translucent_colour_blends_at_hardness_100_as_the_brush_does(hardness):
    """No jump between 99 and 100: both blend the dab centre, and the matched
    pixels come out exactly as the Brush paints them."""
    _paint, _secondary, _background, ref, _near, _a, _b = VALUES["rgba"]
    doc = make_doc("rgba")
    before = doc.layers[0].pixels.copy()
    matching = is_value(before, ref)
    painted = brush_stroke(
        "rgba", ACROSS_BOUNDARY, primary_color=TRANSLUCENT, size=9, hardness=hardness
    )

    ctx, _ = context_for(doc, primary_color=TRANSLUCENT)
    stroke(recolour(size=9, hardness=hardness), ctx, ACROSS_BOUNDARY)

    after = doc.layers[0].pixels
    x, y = ACROSS_BOUNDARY[0]
    assert tuple(after[y, x]) == TRANSLUCENT_OVER_REF
    expected = np.where(matching[:, :, None], painted, before)
    np.testing.assert_array_equal(after, expected)


def test_a_translucent_colour_at_size_one_still_replaces():
    doc = make_doc("rgba")
    ctx, _ = context_for(doc, primary_color=TRANSLUCENT)
    tool = recolour(hardness=100)
    x, y = ACROSS_BOUNDARY[0]
    tool.on_press(ctx, x, y)
    allocated = tool._coverage is not None
    tool.on_release(ctx, x, y)
    assert tuple(doc.layers[0].pixels[y, x]) == TRANSLUCENT
    assert not allocated


def test_a_translucent_size_one_segment_in_a_buffered_stroke_blends():
    """A stroke that already has a buffer keeps it at size 1, so its size-1
    pixels blend like the rest instead of mixing raw replaces, partial blends
    and full blends by whether a later rim reached them."""
    doc = make_doc("rgba")
    ctx, _ = context_for(doc, primary_color=TRANSLUCENT)
    tool = recolour(size=5, hardness=50)
    tool.on_press(ctx, 0, BAND_ROW)
    tool.on_move(ctx, 2, BAND_ROW)
    tool.set_option("size", 1)
    tool.on_move(ctx, 5, BAND_ROW)
    tool.set_option("size", 5)
    tool.on_move(ctx, 7, BAND_ROW)
    tool.on_release(ctx, 7, BAND_ROW)
    row = doc.layers[0].pixels[BAND_ROW]
    assert [tuple(row[x]) for x in range(3, 6)] == [TRANSLUCENT_OVER_REF] * 3


def test_a_translucent_colour_at_size_two_blends_as_the_brush_does():
    """The replace carve-out stays at size 1, though Hardness greys at 2 as
    well: at size 2 a translucent colour blends over the matched pixels, as
    the Brush's does there. Control: move the carve-out to `<= 2` (it
    replaces, red)."""
    doc = make_doc("rgba")
    ctx, _ = context_for(doc, primary_color=TRANSLUCENT)
    tool = recolour(size=2, hardness=40)
    x, y = ACROSS_BOUNDARY[0]
    tool.on_press(ctx, x, y)
    allocated = tool._coverage is not None
    tool.on_release(ctx, x, y)
    assert allocated
    assert tuple(doc.layers[0].pixels[y, x]) == TRANSLUCENT_OVER_REF


def test_hardness_does_nothing_on_an_indexed_document():
    """A soft rim there would have to stipple, a dithered half-swap. The
    stored value is ignored on the paint path, not just greyed in the UI."""
    results = []
    for hardness in (50, 100):
        doc = make_doc("indexed")
        before = doc.layers[0].pixels.copy()
        ctx, _ = context_for(doc)
        stroke(recolour(size=9, hardness=hardness), ctx, ACROSS_BOUNDARY)
        results.append(doc.layers[0].pixels.copy())
    assert not np.array_equal(results[1], before)
    np.testing.assert_array_equal(results[0], results[1])


def test_hardness_at_size_one_allocates_no_buffer_and_changes_nothing():
    """A 1x1 dab is all centre, so the pixels cannot tell; whether the
    whole-document buffer was allocated is the part that can go wrong."""
    results = []
    for hardness in (50, 100):
        doc = make_doc("rgba")
        ctx, _ = context_for(doc)
        tool = recolour(hardness=hardness)
        tool.on_press(ctx, 1, BAND_ROW)
        assert tool._coverage is None, hardness
        tool.on_move(ctx, 6, BAND_ROW)
        tool.on_release(ctx, 6, BAND_ROW)
        results.append(doc.layers[0].pixels.copy())
    assert not np.array_equal(results[1], make_doc("rgba").layers[0].pixels)
    np.testing.assert_array_equal(results[0], results[1])


def test_a_soft_stroke_that_can_change_nothing_allocates_no_buffer():
    """The paint value is already the reference, so the press finds nothing
    to write and a whole-document buffer would be allocated for nothing."""
    doc = make_doc("rgba")
    ctx, _ = context_for(doc, primary_color=REF_COLOR)
    tool = recolour(size=7, hardness=50)
    tool.on_press(ctx, 1, BAND_ROW)
    assert tool._clip is None
    assert tool._coverage is None
    tool.on_release(ctx, 1, BAND_ROW)
    assert not doc.history.can_undo


def test_a_soft_stroke_is_one_history_item_and_undo_redo_are_exact():
    doc = make_doc("rgba")
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = recolour(size=7, hardness=20)

    tool.on_press(ctx, 1, BAND_ROW)
    assert tool._coverage is not None, "not the soft path at all"
    for point in [(6, BAND_ROW), (6, BAND_ROW + 1), (1, BAND_ROW + 1)]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, 1, BAND_ROW + 1)

    after = doc.layers[0].pixels.copy()
    assert not np.array_equal(after, before)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


@pytest.mark.parametrize("small", [1, 2])
def test_hardness_greys_reading_100_only_on_an_indexed_document_at_every_size(small):
    rgba, indexed = make_doc("rgba"), make_doc("indexed")
    tool = recolour(size=3, hardness=40)
    for document in (rgba, None):
        state = tool.option_state("hardness", document)
        assert (state.enabled, state.value, state.reason) == (True, 40, "")

    state = tool.option_state("hardness", indexed)
    assert (state.enabled, state.value) == (False, 100)
    assert state.reason == INDEXED_FORCES_STIPPLE

    tool.set_option("size", small)
    for document in (rgba, None):
        state = tool.option_state("hardness", document)
        assert (state.enabled, state.value, state.reason) == (True, 40, "")
    # Indexed is the only reason, whatever the size.
    state = tool.option_state("hardness", indexed)
    assert (state.enabled, state.value, state.reason) == (False, 100, INDEXED_FORCES_STIPPLE)

    # Derived, not written back.
    assert tool.option("hardness") == 40


# ----------------------------------------------------------------------
# Anti-alias
# ----------------------------------------------------------------------

#: The centre of `SIZE`, far enough from every edge for a size-5 rim.
CENTRE = (8, 6)

#: A zoomed stroke's scene pointers: fractional, so its dabs sit between pixels.
ZOOMED = [(5.3 + i * 0.4, 4.2 + i * 0.3) for i in range(12)]


def rgba_doc(pixels: np.ndarray) -> Document:
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def flat_doc(colour=REF_COLOR) -> Document:
    """Every pixel matches, so a Recolour stroke is the Brush's stroke."""
    return rgba_doc(np.full((SIZE.h, SIZE.w, 4), colour, dtype=np.uint8))


def split_doc() -> Document:
    """The reference on the left half, its one-off neighbour on the right."""
    pixels = np.full((SIZE.h, SIZE.w, 4), REF_COLOR, dtype=np.uint8)
    pixels[:, SIZE.w // 2 :] = NEAR_COLOR
    return rgba_doc(pixels)


def fine_stroke(tool, ctx, pointers, scale=4.0):
    """A stroke whose every event carries its scene pointer, as the canvas
    sends one, so an anti-aliased dab can sit between pixels."""
    ctx.scale = scale

    def at(point):
        ctx.pointer = PointF(*point)
        return math.floor(point[0]), math.floor(point[1])

    first, *rest = pointers
    tool.on_press(ctx, *at(first))
    for point in rest:
        tool.on_move(ctx, *at(point))
    tool.on_release(ctx, *at(pointers[-1]))


def brush_on(doc, points, *, zoomed=False, symmetry=None, **options) -> np.ndarray:
    """The Brush's version of the same gesture on `doc`, which paints over
    everything: the oracle for the rim's coverage. No Smoothing, as Recolour
    has none."""
    ctx, _ = context_for(doc)
    if symmetry is not None:
        ctx.symmetry = symmetry
    brush = BrushTool()
    brush.set_option("smoothing", 0)
    for name, value in options.items():
        brush.set_option(name, value)
    (fine_stroke if zoomed else stroke)(brush, ctx, points)
    return doc.layers[0].pixels.copy()


def between(pixels, *values) -> np.ndarray:
    """Pixels equal to none of `values`."""
    mask = np.ones(pixels.shape[:2], dtype=bool)
    for value in values:
        mask &= ~is_value(pixels, value)
    return mask


def test_the_antialias_option_is_the_brushes_with_recolours_tip_after_hardness():
    schema = {option.name: option for option in RecolourTool().options_schema()}
    names = list(schema)
    assert names.index("antialias") == names.index("hardness") + 1
    assert schema["antialias"].default is False
    assert schema["antialias"].tip == RECOLOUR_ANTIALIAS_TIP
    assert "indexed" in RECOLOUR_ANTIALIAS_TIP


# Control: drop `_needs_coverage`'s `_antialias()` term; the rim goes hard (red).
def test_a_hard_opaque_antialiased_dab_softens_its_rim_as_the_brushes_does():
    tool = recolour(size=5, hardness=100, antialias=True)
    doc = flat_doc()
    ctx, _ = context_for(doc)
    stroke(tool, ctx, [CENTRE])
    after = doc.layers[0].pixels
    x, y = CENTRE
    assert tuple(after[y, x]) == PAINT_COLOR
    assert between(after, REF_COLOR, PAINT_COLOR).any()
    np.testing.assert_array_equal(
        after, brush_on(flat_doc(), [CENTRE], size=5, hardness=100, antialias=True)
    )

    hard = flat_doc()
    ctx, _ = context_for(hard)
    stroke(recolour(size=5, hardness=100), ctx, [CENTRE])
    assert not between(hard.layers[0].pixels, REF_COLOR, PAINT_COLOR).any()


# Control: the same `_needs_coverage` term dropped; both sizes take the disc write (red).
@pytest.mark.parametrize("size", [1, 2])
def test_an_antialiased_small_recolour_is_soft_as_the_brushes_is(size):
    doc = flat_doc()
    ctx, _ = context_for(doc)
    tool = recolour(size=size, antialias=True, tip="square")
    tool.on_press(ctx, *CENTRE)
    assert tool._coverage is not None
    tool.on_release(ctx, *CENTRE)
    after = doc.layers[0].pixels
    assert between(after, REF_COLOR, PAINT_COLOR).any()
    assert int((~is_value(after, REF_COLOR)).sum()) > size * size


def test_at_size_two_hardness_applies_only_with_antialias():
    results = {}
    for antialias, hardness in itertools.product((False, True), (40, 100)):
        doc = flat_doc()
        ctx, _ = context_for(doc)
        stroke(recolour(size=2, hardness=hardness, antialias=antialias), ctx, [CENTRE])
        results[antialias, hardness] = doc.layers[0].pixels.copy()
    np.testing.assert_array_equal(results[False, 40], results[False, 100])
    assert not np.array_equal(results[True, 40], results[True, 100])


# Zoomed control: drop the `_stamp_fine` override; unmatched pixels change (red).
@pytest.mark.parametrize("zoomed", [False, True])
def test_the_antialiased_rim_lands_only_on_matched_pixels(zoomed):
    before = split_doc().layers[0].pixels.copy()
    matching = is_value(before, REF_COLOR)
    options = dict(size=5, hardness=100, antialias=True)
    points = ZOOMED if zoomed else [(7, 6)]
    painted = brush_on(split_doc(), points, zoomed=zoomed, **options)
    # The Brush's rim really does cross the boundary, so keeping out of it is the match's doing.
    assert ((painted != before).any(axis=2) & ~matching).any()

    doc = split_doc()
    ctx, _ = context_for(doc)
    tool = recolour(**options)
    (fine_stroke if zoomed else stroke)(tool, ctx, points)
    after = doc.layers[0].pixels
    np.testing.assert_array_equal(after, np.where(matching[:, :, None], painted, before))
    assert (between(after, REF_COLOR, PAINT_COLOR) & matching).any()


# Control: drop `_stamp_fine`'s `self._clip is None` branch; the press raises
# in `_accumulate`, whose buffer an early `_begin_stroke` return never allocates.
def test_a_zoomed_antialiased_press_that_matches_nothing_paints_nothing():
    doc = flat_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc, primary_color=REF_COLOR)
    tool = recolour(size=5, antialias=True)
    fine_stroke(tool, ctx, ZOOMED)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


# Control: drop the `_indexed` check from `_antialias`; the stroke goes
# between pixels with no buffer and raises in `_accumulate` (red).
def test_an_indexed_zoomed_stroke_with_antialias_stored_is_the_plain_index_swap():
    results = {}
    for antialias in (False, True):
        doc = make_doc("indexed")
        ctx, _ = context_for(doc)
        pointers = [(2.3, BAND_ROW + 0.4), (6.7, BAND_ROW + 0.2)]
        fine_stroke(recolour(size=3, antialias=antialias), ctx, pointers)
        results[antialias] = doc.layers[0].pixels.copy()
    assert not np.array_equal(results[False], make_doc("indexed").layers[0].pixels)
    np.testing.assert_array_equal(results[True], results[False])

    tool = recolour(antialias=True)
    state = tool.option_state("antialias", make_doc("indexed"))
    assert (state.enabled, state.value, state.reason) == (False, False, INDEXED_FORCES_STIPPLE)
    for document in (make_doc("rgba"), None):
        state = tool.option_state("antialias", document)
        assert (state.enabled, state.value, state.reason) == (True, True, "")
    assert tool.option("antialias") is True


# Control: drop the clear after `super().on_press`; the stale latch narrows `reach()` (red).
def test_a_refused_indexed_press_leaves_the_reach_for_the_stored_antialias():
    doc = make_doc("indexed")
    doc.layers[0].locked = True
    ctx, _ = context_for(doc)
    tool = recolour(size=5, antialias=True)
    expected = tool.reach()
    tool.on_press(ctx, 2, BAND_ROW)
    assert tool._layer is None
    assert tool.reach() == expected > recolour(size=5).reach()
    assert tool._indexed is False


def shaded_flat_doc() -> Document:
    """Rows of the lighter shade, the reference and the darker one, repeated
    down the image, each within `KEEP_TOLERANCE` of the reference."""
    shades = (LIGHT, REF_COLOR, DARK)
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    for row in range(SIZE.h):
        pixels[row] = shades[row % 3]
    return rgba_doc(pixels)


# Control: drop `_needs_coverage`'s early `_antialias()` term, which sits
# before the Keep branch; the rim goes hard (red).
def test_an_antialiased_keep_stroke_shifts_the_core_and_blends_the_rim_towards_its_shift():
    before = shaded_flat_doc().layers[0].pixels.copy()
    target = shifted(before)
    # Along a reference row, so the press's delta is `KEEP_DELTA`.
    there = [(6, 7), (9, 7)]
    passes = {}
    for points in (there, [*there, (6, 7)]):
        doc = shaded_flat_doc()
        tool = keep(size=5, hardness=100, antialias=True)
        passes[len(points)] = keep_stroke(doc, tool, points).copy()
    once = passes[2]
    # Retraced within one stroke, the shift is still taken once, from `before`.
    np.testing.assert_array_equal(passes[3], once)

    changed = (once != before).any(axis=2)
    rim = changed & ~(once == target).all(axis=2)
    assert rim.any()
    np.testing.assert_array_equal(once[6:9, 6:10], target[6:9, 6:10])
    np.testing.assert_array_equal(once[..., 3], before[..., 3])
    # Each rim pixel lies between its own colour and its own shift, channel by channel.
    low = np.minimum(before, target)[rim][:, :3]
    high = np.maximum(before, target)[rim][:, :3]
    assert ((once[rim][:, :3] >= low) & (once[rim][:, :3] <= high)).all()

    hard = keep_stroke(shaded_flat_doc(), keep(size=5, hardness=100), there)
    hard_changed = (hard != before).any(axis=2)
    assert (hard[hard_changed] == target[hard_changed]).all()


def test_a_mirrored_zoomed_antialiased_stroke_recolours_matched_pixels_on_both_sides():
    """Each mirror leg clips through the match too, so the twin on the far
    side changes only matched pixels, exactly as the Brush's twin paints them."""
    pixels = np.full((SIZE.h, SIZE.w, 4), REF_COLOR, dtype=np.uint8)
    pixels[6:] = NEAR_COLOR
    before = pixels.copy()
    matching = is_value(before, REF_COLOR)
    mirror = Symmetry(horizontal=True)
    options = dict(size=3, hardness=100, antialias=True)
    # Wholly left of the mirror line, so the right half changes only through the twin.
    pointers = [(2.3 + i * 0.25, 3.2 + i * 0.3) for i in range(12)]
    painted = brush_on(rgba_doc(pixels.copy()), pointers, zoomed=True, symmetry=mirror, **options)
    assert ((painted != before).any(axis=2) & ~matching).any()

    doc = rgba_doc(pixels.copy())
    ctx, _ = context_for(doc)
    ctx.symmetry = mirror
    fine_stroke(recolour(**options), ctx, pointers)
    after = doc.layers[0].pixels
    np.testing.assert_array_equal(after, np.where(matching[:, :, None], painted, before))
    changed = (after != before).any(axis=2)
    half = SIZE.w // 2
    assert changed[:, :half].any() and changed[:, half:].any()


def test_a_zoomed_antialiased_stroke_is_one_history_item_and_undo_redo_are_exact():
    doc = flat_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    fine_stroke(recolour(size=5, antialias=True), ctx, ZOOMED)
    after = doc.layers[0].pixels.copy()
    assert between(after, REF_COLOR, PAINT_COLOR).any()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


# ----------------------------------------------------------------------
# One write per tile per segment, against the per-dab reference
# ----------------------------------------------------------------------

#: Big enough for a size-11 dab to cross several 16-pixel tiles.
MATRIX_SIZE = Size(48, 40)


def matrix_doc(kind: str, selection: str) -> Document:
    """Blocks of the reference value among its neighbours and both
    transparent values, so the match clip is ragged and a contiguous flood
    stops short of the whole document."""
    rng = np.random.default_rng(17)
    _paint, _secondary, background, ref, near, clear_a, clear_b = VALUES[
        "indexed" if kind == "index8" else "rgba"
    ]
    choices = [ref, ref, near, background, clear_a, clear_b]
    blocks = rng.integers(0, len(choices), (MATRIX_SIZE.h // 3 + 1, MATRIX_SIZE.w // 4 + 1))
    yy, xx = np.mgrid[0 : MATRIX_SIZE.h, 0 : MATRIX_SIZE.w]
    picked = blocks[yy // 3, xx // 4]
    if kind == "index8":
        pixels = np.asarray(choices, dtype=np.uint8)[picked]
        doc = Document(
            size=MATRIX_SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="L0")],
            palette=make_palette(),
        )
    else:
        pixels = np.asarray(choices, dtype=np.uint8)[picked]
        doc = Document(
            size=MATRIX_SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
        )
    # Every path's press lands on the reference, so a contiguous flood has a seed.
    for x, y in ((3, 3), (4, MATRIX_SIZE.h // 2), (0, 1), (4, 10)):
        doc.layers[0].pixels[y, x] = ref
    doc.selection = make_selection(selection, MATRIX_SIZE.w, MATRIX_SIZE.h)
    return doc


def matrix_ctx(doc: Document, recorder) -> ToolContext:
    return ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=PAINT,
        primary_color=PAINT_COLOR,
        secondary_index=SECONDARY,
        secondary_color=SECONDARY_COLOR,
    )


#: Contiguous only without a selection: a press the selection excludes floods
#: nothing, and a cell that paints nothing on both sides proves nothing. The
#: selection's own clip is covered by the Global cells.
RECOLOUR_CELLS = [
    cell
    for cell in itertools.product(
        ("index8", "rgba8"),
        (0, 75, 100),
        (MATCH_GLOBAL, MATCH_CONTIGUOUS),
        SELECTIONS,
        PATHS,
        TIERS,
    )
    if cell[2] == MATCH_GLOBAL or cell[3] == "none"
]


def test_the_recolour_reference_reaches_the_per_dab_body():
    assert_reference_mro(PerDabRecolour, RecolourTool)


@pytest.mark.parametrize("kind,hardness,flood,selection,path,tier", RECOLOUR_CELLS)
def test_the_batched_recolour_matches_the_per_dab_reference(
    monkeypatch, kind, hardness, flood, selection, path, tier
):
    """Recolour inherits the Brush's batched write, through its own match
    clip, so it gets the same matrix. Its indexed cells never reach the
    coverage path and are here to show they are untouched by it."""
    apply_tier(monkeypatch, tier)
    new, ref = RecolourTool(), PerDabRecolour()
    for tool in (new, ref):
        for name, value in dict(size=11, hardness=hardness, flood=flood).items():
            tool.set_option(name, value)
    changed = run_pair(
        lambda: matrix_doc(kind, selection),
        matrix_ctx,
        new,
        ref,
        gesture(path, MATRIX_SIZE.w, MATRIX_SIZE.h),
    )
    assert changed


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------


@pytest.mark.parametrize("twin_matches", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_a_mirrored_dab_recolours_only_where_the_press_reference_matches(
    kind, twin_matches
):
    """The reference is taken once, at the press, and every mirrored dab clips
    against that one match: a twin landing on a different value leaves it
    alone, and one landing on the reference value recolours it."""
    paint, _secondary, _background, ref, near, _a, _b = VALUES[kind]
    doc = make_doc(kind)
    half = SIZE.w // 2
    if twin_matches:
        doc.layers[0].pixels[BAND_ROWS, half:] = ref
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)
    stroke(recolour(), ctx, [(1, BAND_ROW), (3, BAND_ROW)])

    row = doc.layers[0].pixels[BAND_ROW]
    for x in (1, 2, 3):
        assert np.array_equal(row[x], paint)
        twin = row[SIZE.w - 1 - x]
        assert np.array_equal(twin, paint if twin_matches else near)


#: A stroke kept inside blob A, whose size-3 reach never leaves it.
INSIDE_BLOB_A = [(2, BAND_ROW), (3, BAND_ROW)]

#: Like blob A but on rows 2..4, so its top/bottom mirror (rows 7..9) is
#: apart from it: blob A's own mirror rows touch it, and would flood as one.
BLOB_HIGH = (slice(2, 5), slice(1, 5))
INSIDE_BLOB_HIGH = [(2, 3), (3, 3)]


def test_the_two_blobs_are_mirror_images():
    a, b = blob_masks()
    np.testing.assert_array_equal(np.fliplr(a), b)
    reach = footprint(INSIDE_BLOB_A, size=3)
    assert not (reach & ~a).any()


@pytest.mark.parametrize("kind", KINDS)
def test_a_mirrored_contiguous_stroke_floods_from_each_mirrored_seed(kind):
    """The stroke stays in blob A, so blob B changes only through the twin's
    own flood; before mirrored seeds the twin clipped to blob A and painted
    nothing."""
    paint, _secondary, _background, ref, _near, _a, _b = VALUES[kind]
    reach = footprint(INSIDE_BLOB_A, size=3)
    a, b = blob_masks()
    doc = make_two_blobs(kind, ref)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc, symmetry=Symmetry(horizontal=True))

    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, INSIDE_BLOB_A)

    expected = expected_after(before, reach | np.fliplr(reach), a | b, paint)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


@pytest.mark.parametrize("kind", KINDS)
def test_a_mirror_seed_off_the_reference_floods_nothing(kind):
    """The twin's seed lands on the background, so a reference pixel its dab
    reaches stays: it is connected to neither seed's region."""
    paint, _secondary, background, ref, _near, _a, _b = VALUES[kind]
    reach = footprint(INSIDE_BLOB_A, size=3)
    a, _b_mask = blob_masks()
    doc = make_two_blobs(kind, ref)
    pixels = doc.layers[0].pixels
    pixels[BLOB_B] = background
    lone = (BAND_ROW, SIZE.w - 2)
    pixels[lone] = ref
    # Under the twin's dab, and not where its seed is.
    assert np.fliplr(reach)[lone]
    assert lone[1] != SIZE.w - 1 - INSIDE_BLOB_A[0][0]
    before = pixels.copy()
    ctx, _ = context_for(doc, symmetry=Symmetry(horizontal=True))

    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, INSIDE_BLOB_A)

    np.testing.assert_array_equal(
        doc.layers[0].pixels, expected_after(before, reach, a, paint)
    )


# Control: `fill.flood_from_seeds` dropping its off-image check looks the
# twin's seed up past the union's right edge: IndexError, red.
@pytest.mark.parametrize("kind", KINDS)
def test_a_mirror_seed_off_the_image_floods_nothing(kind):
    """The vertical line moved to x = w - 1.5 (`x2 = 2w - 3`): a press at x 1
    has its twin at `2w - 5`, off the right edge, so the contiguous stroke
    recolours exactly what it does with no mirror, as one history item."""
    paint, _secondary, _background, ref, _near, _a, _b = VALUES[kind]
    a, _b_mask = blob_masks()
    moved =Symmetry(horizontal=True, axes=MirrorAxes(2 * SIZE.w - 3, None, SIZE))
    assert symmetry_copies(1, BAND_ROW, SIZE, moved)[1][:2] == (2 * SIZE.w - 5, BAND_ROW)
    results = []
    for symmetry in (moved, Symmetry()):
        doc = make_two_blobs(kind, ref)
        before = doc.layers[0].pixels.copy()
        ctx, _ = context_for(doc, symmetry=symmetry)
        stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, [(1, BAND_ROW)])
        assert len(doc.history.undo_items()) == 1
        results.append(doc.layers[0].pixels.copy())
    reach = footprint([(1, BAND_ROW)], size=3)
    np.testing.assert_array_equal(results[1], expected_after(before, reach, a, paint))
    np.testing.assert_array_equal(results[0], results[1])


@pytest.mark.parametrize(
    "symmetry",
    [Symmetry(vertical=True), Symmetry(horizontal=True, vertical=True)],
    ids=["vertical", "both"],
)
@pytest.mark.parametrize("kind", KINDS)
def test_every_quadrant_twin_floods_from_its_own_seed(kind, symmetry):
    """A blob in each quadrant, each the mirror of the first and apart from
    it; a quadrant the symmetry does not name keeps its blob."""
    paint, _secondary, background, ref, _near, _a, _b = VALUES[kind]
    reach = footprint(INSIDE_BLOB_HIGH, size=3)
    high = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    high[BLOB_HIGH] = True
    assert not (reach & ~high).any()
    blobs = {
        (False, False): high,
        (True, False): np.flip(high, axis=1),
        (False, True): np.flip(high, axis=0),
        (True, True): np.flip(high, (0, 1)),
    }
    doc = make_doc(kind)
    pixels = doc.layers[0].pixels
    pixels[2:10] = background
    for blob in blobs.values():
        pixels[blob] = ref
    before = pixels.copy()
    ctx, _ = context_for(doc, symmetry=symmetry)

    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, INSIDE_BLOB_HIGH)

    expected = before.copy()
    for (flip_h, flip_v), blob in blobs.items():
        if (flip_h and not symmetry.horizontal) or (flip_v and not symmetry.vertical):
            continue
        axes = tuple(axis for axis, flip in ((0, flip_v), (1, flip_h)) if flip)
        twin_reach = np.flip(reach, axes) if axes else reach
        expected[twin_reach & blob] = paint
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


@pytest.mark.parametrize("kind", KINDS)
def test_a_press_outside_the_selection_floods_from_a_mirror_seed_inside_it(kind):
    """The selection is not mirrored, so the twin paints and the original,
    whose seed is outside it, does not."""
    paint, _secondary, _background, ref, _near, _a, _b = VALUES[kind]
    reach = footprint(INSIDE_BLOB_A, size=3)
    _a_mask, b = blob_masks()
    doc = make_two_blobs(kind, ref)
    doc.selection = Selection.from_rect(Rect(SIZE.w // 2, 0, SIZE.w // 2, SIZE.h))
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc, symmetry=Symmetry(horizontal=True))

    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, INSIDE_BLOB_A)

    np.testing.assert_array_equal(
        doc.layers[0].pixels, expected_after(before, np.fliplr(reach), b, paint)
    )
    assert len(doc.history.undo_items()) == 1


def test_one_region_spanning_the_axis_floods_once(monkeypatch):
    """The reference band runs the full width, so the twin's seed is already
    inside the press point's region and is not flooded again."""
    import daubed.tools.fill as fill_module

    calls = []
    real = fill_module.flood_region

    def counting(reachable, x, y, **kwargs):
        calls.append((x, y))
        return real(reachable, x, y, **kwargs)

    # Patched where the seed loop calls it, `fill.flood_from_seeds`.
    monkeypatch.setattr(fill_module, "flood_region", counting)
    paint, _secondary, _background, ref, _near, _a, _b = VALUES["indexed"]
    doc = make_doc("indexed")
    doc.layers[0].pixels[BAND_ROWS] = ref
    ctx, _ = context_for(doc, symmetry=Symmetry(horizontal=True))

    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, INSIDE_BLOB_A)

    assert calls == [INSIDE_BLOB_A[0]]
    row = doc.layers[0].pixels[BAND_ROW]
    assert row[2] == paint and row[SIZE.w - 1 - 2] == paint


# ----------------------------------------------------------------------
# Tiling: the left and right edges glued
# ----------------------------------------------------------------------


# Control: returning early for every press off the image paints nothing, red.
@pytest.mark.parametrize("kind", KINDS)
def test_a_press_off_the_image_on_a_glued_axis_takes_the_wrapped_reference(kind):
    """Clicked pixel, Tile Horizontally, a press three pixels off the left
    edge: the press lands on the lattice at `w - 3`, so the reference is the
    pixel there, the neighbour band's value rather than the band's at column
    0, and the wrapped dab recolours it."""
    paint, _secondary, _background, _ref, near, _a, _b = VALUES[kind]
    doc = make_doc(kind)
    before = doc.layers[0].pixels.copy()
    assert np.array_equal(before[BAND_ROW, SIZE.w - 3], near)
    ctx, _ = context_for(doc, symmetry=Symmetry(tile_horizontal=True))

    stroke(recolour(size=3), ctx, [(-3, BAND_ROW)])

    reach = footprint([(SIZE.w - 3, BAND_ROW)], size=3)
    expected = expected_after(before, reach, is_value(before, near), paint)
    assert not np.array_equal(expected, before)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


# Control: flooding with no wrap flags keeps the region to the side the press
# is on, so the wrapped dabs on the left half recolour nothing: red.
@pytest.mark.parametrize("kind", KINDS)
def test_a_contiguous_region_across_the_seam_recolours_on_both_sides(kind):
    """A band of the reference value three columns each side of the
    left/right edge, cut off from the rest of its rows: pressed on its right
    half and dragged out over the edge, the wrapped dabs recolour the left
    half too, which only a flood across the glued edge reaches."""
    paint, _secondary, background, ref, _near, _a, _b = VALUES[kind]
    doc = make_doc(kind)
    pixels = doc.layers[0].pixels
    pixels[2:7] = background
    pixels[3:6, :3] = ref
    pixels[3:6, -3:] = ref
    before = pixels.copy()
    ctx, _ = context_for(doc, symmetry=Symmetry(tile_horizontal=True))

    stroke(recolour(flood=MATCH_CONTIGUOUS), ctx, [(SIZE.w - 2, BAND_ROW), (SIZE.w + 1, BAND_ROW)])

    expected = before.copy()
    for x in (SIZE.w - 2, SIZE.w - 1, 0, 1):
        expected[BAND_ROW, x] = paint
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(doc.history.undo_items()) == 1


# ----------------------------------------------------------------------
# Tiling at an interval below the image size
# ----------------------------------------------------------------------

#: Wide enough for two intervals, 16 dividing it and 24 not.
WIDE = Size(64, 12)


def make_wide_doc(kind: str, ref_columns) -> Document:
    """Background everywhere but the reference value in `BAND_ROWS` at each
    of `ref_columns`."""
    _paint, _secondary, background, ref, _near, _a, _b = VALUES[kind]
    shape = (WIDE.h, WIDE.w) if kind == "indexed" else (WIDE.h, WIDE.w, 4)
    pixels = np.full(shape, background, dtype=np.uint8)
    for column in ref_columns:
        pixels[BAND_ROWS, column] = ref
    layer = Layer(pixels=pixels, name="L0")
    if kind == "indexed":
        return Document(size=WIDE, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette())
    return Document(size=WIDE, kind=PixelKind.RGBA8, layers=[layer])


def tiled_at(interval: int) -> Symmetry:
    return Symmetry(tile_horizontal=True, interval_horizontal=interval)


# Control: `_flood_from_seeds` flooding only from the press point leaves the
# three other blobs unrecoloured, red.
@pytest.mark.parametrize("kind", KINDS)
def test_at_an_interval_every_seed_on_the_image_floods_its_own_region(kind):
    """Interval 16 on width 64 puts four seeds on the image, one in each of
    four separate blobs of the reference value. Contiguous floods each, so
    the dab's copies recolour all four, not only the pressed one."""
    paint = VALUES[kind][0]
    blobs = [column for start in (4, 20, 36, 52) for column in range(start, start + 4)]
    doc = make_wide_doc(kind, blobs)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc, symmetry=tiled_at(16))

    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, [(5, BAND_ROW), (6, BAND_ROW)])

    expected = before.copy()
    for start in (5, 21, 37, 53):
        for x in (start, start + 1):
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                expected[BAND_ROW + dy, x + dx] = paint
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize("kind", KINDS)
def test_a_run_floods_only_the_blobs_its_copies_reach(kind):
    """The same four blobs with a run of 2 across from the second: its seeds
    are the run's copies, so the second and third blobs recolour and the
    first and fourth stay as they were."""
    paint = VALUES[kind][0]
    blobs = [column for start in (4, 20, 36, 52) for column in range(start, start + 4)]
    doc = make_wide_doc(kind, blobs)
    before = doc.layers[0].pixels.copy()
    run = Symmetry(tile_horizontal=True, interval_horizontal=16, count_horizontal=2)
    ctx, _ = context_for(doc, symmetry=run)

    stroke(recolour(size=3, flood=MATCH_CONTIGUOUS), ctx, [(21, BAND_ROW), (22, BAND_ROW)])

    expected = before.copy()
    for start in (21, 37):
        for x in (start, start + 1):
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                expected[BAND_ROW + dy, x + dx] = paint
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


# Control: `Symmetry.glued` returning the toggle state alone floods across the
# edge at interval 24 too, so column 0 recolours: red.
@pytest.mark.parametrize("interval,glued", [(16, True), (24, False)])
@pytest.mark.parametrize("kind", KINDS)
def test_at_an_interval_the_flood_crosses_the_edge_only_where_it_is_glued(
    kind, interval, glued
):
    """A band of the reference value at columns 62, 63, 0 and 1. Pressed at
    62 and dragged out past the right edge until a copy reaches column 0
    (x = 64 at interval 16, x = 72 at 24). At 16 the edge is glued and the
    flood from 62 reaches 0 and 1 across it; at 24 it is not, and the band's
    left half stays as it was although a copy of the dab lands on it."""
    paint = VALUES[kind][0]
    doc = make_wide_doc(kind, [62, 63, 0, 1])
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc, symmetry=tiled_at(interval))

    end = 65 if glued else 72
    if not glued:
        # The premise the unglued half rests on: a copy of the last dab is at 0.
        copies = symmetry_copies(end, BAND_ROW, doc.size, tiled_at(interval))
        assert any(copy.x == 0 for copy in copies)
    stroke(recolour(flood=MATCH_CONTIGUOUS), ctx, [(62, BAND_ROW), (end, BAND_ROW)])

    expected = before.copy()
    for x in (62, 63, 0, 1) if glued else (62, 63):
        expected[BAND_ROW, x] = paint
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


# ----------------------------------------------------------------------
# Tolerance: the fill's group, deciding membership only
# ----------------------------------------------------------------------


class ExactRecolour(RecolourTool):
    """Recolour as it was before Tolerance: the match taken with no spec."""

    def match_spec(self):
        return None


#: Values a randomised layer is drawn from, per kind: the duplicate pair or a
#: one-step neighbour, both transparent values and the secondary value.
RANDOM_VALUES = {
    "indexed": (BACKGROUND, DUP_A, DUP_B, TRANSPARENT, CLEAR_B, SECONDARY),
    "rgba": (
        BACKGROUND_COLOR,
        REF_COLOR,
        NEAR_COLOR,
        CLEAR_A_COLOR,
        CLEAR_B_COLOR,
        SECONDARY_COLOR,
    ),
}


def random_pixels(rng, kind: str) -> np.ndarray:
    """2x2 blocks of `RANDOM_VALUES`, so a Contiguous flood has regions to
    stop at."""
    picks = rng.integers(0, len(RANDOM_VALUES[kind]), size=(SIZE.h // 2, SIZE.w // 2))
    picks = picks.repeat(2, axis=0).repeat(2, axis=1)
    return np.asarray(RANDOM_VALUES[kind], dtype=np.uint8)[picks]


def doc_over(pixels: np.ndarray) -> Document:
    """A one-layer document over a copy of `pixels`, the transparent-at-5
    palette on the indexed side."""
    layer = Layer(pixels=pixels.copy(), name="L0")
    if pixels.ndim == 2:
        return Document(size=SIZE, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette())
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[layer])


@pytest.mark.parametrize("per_channel", [False, True], ids=["combined", "per-channel"])
def test_tolerance_zero_is_the_recolour_that_compared_exactly(per_channel):
    """Both kinds, both alpha modes, both Flood modes and both Reference modes,
    random layers and strokes, against the same stroke with no spec at all;
    per-channel with every limit 0 is exact too. The layers carry the
    duplicate pair, which a colour metric at 0 would join."""
    rng = np.random.default_rng(185)
    failures = []
    for kind, mode, flood, sampling, trial in itertools.product(
        KINDS,
        (ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT),
        (MATCH_GLOBAL, MATCH_CONTIGUOUS),
        (SAMPLING_ONCE, SAMPLING_SECONDARY),
        range(6),
    ):
        source = random_pixels(rng, kind)
        points = [tuple(int(v) for v in rng.integers(0, (SIZE.w, SIZE.h))) for _ in range(3)]
        options = {
            "size": 2 * int(rng.integers(0, 3)) + 1,
            "flood": flood,
            "sampling": sampling,
            ALPHA_MODE_OPTION: mode,
        }
        modifiers = MOD_SECONDARY if rng.integers(0, 2) else 0
        results = []
        for cls in (RecolourTool, ExactRecolour):
            doc = doc_over(source)
            tool = cls()
            for name, value in options.items():
                tool.set_option(name, value)
            if cls is RecolourTool and per_channel:
                tool.set_option(PER_CHANNEL_OPTION, True)
                for name in CHANNEL_LIMIT_OPTIONS:
                    tool.set_option(name, 0)
            if cls is RecolourTool:
                assert tool.match_spec().is_exact
            ctx, _ = context_for(doc)
            stroke(tool, ctx, points, modifiers)
            results.append((doc.layers[0].pixels.copy(), len(doc.history.undo_items())))
        (ours, our_items), (exact, exact_items) = results
        if not np.array_equal(ours, exact) or our_items != exact_items:
            failures.append(f"{kind}/{mode}/{flood}/{sampling}/{trial} along {points}")
    assert not failures, "\n".join(failures)


def duplicating_palette() -> Palette:
    """`make_palette` with the transparent index (5, not 0) carrying
    `DUP_A`'s colour channels: a transparent entry duplicating an opaque one."""
    entries = make_palette().entries.copy()
    entries[TRANSPARENT, :3] = entries[DUP_A, :3]
    return Palette(entries=entries, trns_length=10)


def test_an_indexed_recolour_joins_a_duplicate_entry_and_writes_only_the_paint_index():
    """The band holds `DUP_A` at columns 0-7, its literal duplicate `DUP_B` at
    8-11 and the transparent duplicate at 12-15. At 0 the duplicate stays
    apart; at 1 % it joins; the transparent one stays out below 100 % in both
    alpha modes, alpha differing by 255, and joins at 100 % under Straight
    only. Revert: drop the spec from `_begin_stroke`."""

    def run(percent, mode=ALPHA_MODE_PREMULTIPLIED):
        pixels = make_doc("indexed").layers[0].pixels.copy()
        pixels[BAND_ROWS, 12:] = TRANSPARENT
        doc = Document(
            size=SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="L0")],
            palette=duplicating_palette(),
        )
        before = pixels.copy()
        ctx, _ = context_for(doc)
        tool = recolour(**{TOLERANCE_OPTION: percent, ALPHA_MODE_OPTION: mode})
        stroke(tool, ctx, [(1, BAND_ROW), (14, BAND_ROW)])
        after = doc.layers[0].pixels
        changed = after != before
        assert (after[changed] == PAINT).all(), "Recolour writes the paint index only"
        assert not changed[BAND_ROW + 1 :].any() and not changed[:BAND_ROW].any()
        return doc, before, {int(x) for x in np.flatnonzero(changed[BAND_ROW])}

    _, _, columns = run(0)
    assert columns == set(range(1, 8))
    doc, before, columns = run(1)
    assert columns == set(range(1, 12))
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    for mode in (ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT):
        _, _, columns = run(99, mode)
        assert columns == set(range(1, 12)), mode
    _, _, columns = run(100, ALPHA_MODE_PREMULTIPLIED)
    assert columns == set(range(1, 12))
    _, _, columns = run(100, ALPHA_MODE_STRAIGHT)
    assert columns == set(range(1, 15))


#: Percentages whose step limits run from the smallest to most of the range.
BOUNDARY_PERCENTS = (1, 10, 33, 75)
BOUNDARY_REFERENCE = (250, 250, 250, 255)
BOUNDARY_STROKE = [(1, BAND_ROW), (9, BAND_ROW)]


@pytest.mark.parametrize("size", [1, 5])
@pytest.mark.parametrize("channel", range(4), ids=["red", "green", "blue", "alpha"])
@pytest.mark.parametrize("percent", BOUNDARY_PERCENTS)
def test_a_truecolour_recolour_takes_the_limit_and_leaves_one_step_past_it(
    percent, channel, size
):
    """Column 4 differs from the reference by exactly `tolerance_to_limit` in
    one channel and column 5 by one step more. A hard dab recolours everything
    it reaches but column 5, and writes the paint colour, not the reference's
    and not a blend. Revert: drop the spec from `_begin_stroke`."""
    limit = tolerance_to_limit(percent)
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[...] = BOUNDARY_REFERENCE
    pixels[:, 4, channel] = BOUNDARY_REFERENCE[channel] - limit
    pixels[:, 5, channel] = BOUNDARY_REFERENCE[channel] - limit - 1
    doc = Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    before = pixels.copy()
    ctx, _ = context_for(doc)

    stroke(recolour(size=size, **{TOLERANCE_OPTION: percent}), ctx, BOUNDARY_STROKE)

    after = doc.layers[0].pixels
    changed = (after != before).any(axis=2)
    reach = footprint(BOUNDARY_STROKE, size=size)
    assert reach[:, 4].any() and reach[:, 5].any()
    expected = reach.copy()
    expected[:, 5] = False
    np.testing.assert_array_equal(changed, expected)
    assert (after[changed] == np.array(PAINT_COLOR, dtype=np.uint8)).all()


#: A blue ramp on the band rows, two steps per column, and a patch of the
#: press's own colour past a background gap.
RAMP_PRESS_X = 6
RAMP_COLUMNS = 12


def ramp_doc() -> Document:
    doc = make_doc("rgba")
    pixels = doc.layers[0].pixels
    pixels[BAND_ROWS] = BACKGROUND_COLOR
    for x in range(RAMP_COLUMNS):
        pixels[BAND_ROWS, x] = (40, 80, 100 + 2 * x, 255)
    pixels[BAND_ROWS, 14:] = pixels[BAND_ROW, RAMP_PRESS_X]
    return doc


def test_a_contiguous_recolour_at_tolerance_stops_where_the_ramp_leaves_the_limit():
    """2 % is a limit of 5 steps, so from the press at column 6 the match is
    columns 4 to 8, though each column is only 2 steps from the next: the
    distance is from the reference, not from the neighbour. Contiguous leaves
    the patch of the press's own colour past the gap, which Global takes.
    Revert: drop the spec from `_begin_stroke`."""
    assert tolerance_to_limit(2) == 5
    points = [(RAMP_PRESS_X, BAND_ROW), (0, BAND_ROW), (SIZE.w - 1, BAND_ROW)]
    reach = footprint(points, size=3)
    run = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    run[BAND_ROWS, 4:9] = True
    patch = np.zeros_like(run)
    patch[BAND_ROWS, 14:] = True
    assert (reach & patch).any()

    for flood, matching in ((MATCH_CONTIGUOUS, run), (MATCH_GLOBAL, run | patch)):
        doc = ramp_doc()
        before = doc.layers[0].pixels.copy()
        ctx, _ = context_for(doc)
        stroke(recolour(size=3, flood=flood, **{TOLERANCE_OPTION: 2}), ctx, points)
        np.testing.assert_array_equal(
            doc.layers[0].pixels, expected_after(before, reach, matching, PAINT_COLOR)
        )


#: Rows holding a colour one step from the secondary and one from the paint
#: value (on the indexed side, literal duplicates at two spare indices).
NEAR_SECONDARY_ROW = 2
NEAR_PAINT_ROW = 6
NEAR_SECONDARY_INDEX = 8
NEAR_PAINT_INDEX = 4
SWATCH_STROKE = [(1, 2), (14, 2), (14, 6), (1, 6)]


def near_swatch_doc(kind: str) -> Document:
    pixels = make_doc(kind).layers[0].pixels.copy()
    if kind == "rgba":
        pixels[NEAR_SECONDARY_ROW] = (240, 40, 161, 255)
        pixels[NEAR_PAINT_ROW] = (12, 200, 91, 255)
        return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    entries = make_palette().entries.copy()
    entries[NEAR_SECONDARY_INDEX] = entries[SECONDARY]
    entries[NEAR_PAINT_INDEX] = entries[PAINT]
    pixels[NEAR_SECONDARY_ROW] = NEAR_SECONDARY_INDEX
    pixels[NEAR_PAINT_ROW] = NEAR_PAINT_INDEX
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=Palette(entries=entries, trns_length=10),
    )


@pytest.mark.parametrize("kind", KINDS)
def test_in_secondary_mode_the_tolerance_is_measured_from_the_colour_not_painted(kind):
    """A left drag paints the primary and measures from the secondary, so the
    near-secondary row joins; a right drag the reverse. At 0 neither near row
    is the reference itself, so neither drag paints. Revert: drop the spec
    from `_begin_stroke`."""
    paint, secondary = VALUES[kind][:2]
    reach = footprint(SWATCH_STROKE)
    for modifiers, row, value in (
        (0, NEAR_SECONDARY_ROW, paint),
        (MOD_SECONDARY, NEAR_PAINT_ROW, secondary),
    ):
        doc = near_swatch_doc(kind)
        before = doc.layers[0].pixels.copy()
        ctx, _ = context_for(doc)
        tool = recolour(sampling=SAMPLING_SECONDARY, **{TOLERANCE_OPTION: 1})
        stroke(tool, ctx, SWATCH_STROKE, modifiers)
        matching = np.zeros((SIZE.h, SIZE.w), dtype=bool)
        matching[row] = True
        np.testing.assert_array_equal(
            doc.layers[0].pixels, expected_after(before, reach, matching, value)
        )

        doc = near_swatch_doc(kind)
        ctx, _ = context_for(doc)
        stroke(recolour(sampling=SAMPLING_SECONDARY), ctx, SWATCH_STROKE, modifiers)
        np.testing.assert_array_equal(doc.layers[0].pixels, before)
        assert not doc.history.can_undo


@pytest.mark.parametrize("kind", KINDS)
def test_at_full_tolerance_only_straight_recolours_transparent_pixels(kind):
    """Pressed on the opaque reference. Premultiplied keeps it out of every
    fully transparent pixel at any tolerance, 100 % included; under Straight,
    100 % recolours everything the stroke passes. Revert: drop the spec from
    `_begin_stroke`."""
    paint = VALUES[kind][0]
    points = [(1, BAND_ROW), (1, CLEAR_ROW), (14, CLEAR_ROW)]
    reach = footprint(points)
    for mode in (ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT):
        doc = make_doc(kind)
        before = doc.layers[0].pixels.copy()
        if kind == "indexed":
            opaque = doc.palette.opaque_lut[before]
        else:
            opaque = before[:, :, 3] > 0
        # The stroke crosses transparent pixels and opaque ones other than the reference.
        assert (reach & ~opaque).any()
        assert (reach & opaque & ~is_value(before, VALUES[kind][3])).any()
        ctx, _ = context_for(doc)
        stroke(recolour(**{TOLERANCE_OPTION: 100, ALPHA_MODE_OPTION: mode}), ctx, points)
        matching = opaque if mode == ALPHA_MODE_PREMULTIPLIED else np.ones_like(opaque)
        np.testing.assert_array_equal(
            doc.layers[0].pixels, expected_after(before, reach, matching, paint)
        )


#: Red shades of one hue, four greys, two more reds past the greys, then the
#: band's blue: a per-channel match by hue at the defaults.
HUE_ROW = (
    [(40 * (i + 1), 10 * i, 10 * i, 255) for i in range(6)]
    + [(v, v, v, 255) for v in (30, 90, 160, 230)]
    + [(200, 0, 0, 255)] * 2
    + [(0, 0, 200, 255)] * 4
)


@pytest.mark.parametrize("flood", [MATCH_GLOBAL, MATCH_CONTIGUOUS])
def test_a_per_channel_recolour_by_hue_takes_every_red_shade_and_no_grey(flood):
    """At the per-channel defaults (Hue 10 %), pressed on a red shade, the
    stroke recolours every shade of the ramp and no grey; Global also takes
    the reds past the greys, which Contiguous cannot reach. Revert: drop the
    spec from `_begin_stroke`."""
    doc = make_doc("rgba")
    doc.layers[0].pixels[BAND_ROW] = np.array(HUE_ROW, dtype=np.uint8)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = recolour(flood=flood, **{PER_CHANNEL_OPTION: True})
    assert tool.option(HUE_TOLERANCE_OPTION) == 10

    stroke(tool, ctx, [(2, BAND_ROW), (0, BAND_ROW), (SIZE.w - 1, BAND_ROW)])

    changed = (doc.layers[0].pixels != before).any(axis=2)
    columns = set(range(6)) | (set() if flood == MATCH_CONTIGUOUS else {10, 11})
    assert {int(x) for x in np.flatnonzero(changed[BAND_ROW])} == columns
    assert not changed[BAND_ROW + 1 :].any() and not changed[:BAND_ROW].any()


def test_the_group_stays_live_and_only_hardness_greys_on_an_indexed_document():
    """The tolerance group and Flood show their stored values whatever Per
    channel and Reference say; Hardness greys on an indexed document only,
    while size 1 keeps Hardness and Tip live. A greyed value is derived, the
    stored one kept."""
    rgba, indexed = make_doc("rgba"), make_doc("indexed")
    tool = recolour(flood=MATCH_CONTIGUOUS, size=7, hardness=40)
    tool.set_option(TOLERANCE_OPTION, 30)
    tool.set_option(HUE_TOLERANCE_OPTION, 25)
    for per_channel in (False, True):
        tool.set_option(PER_CHANNEL_OPTION, per_channel)
        state = tool.option_state(TOLERANCE_OPTION)
        assert (state.enabled, state.value, state.reason) == (True, 30, ""), per_channel
        assert tool.option_state(HUE_TOLERANCE_OPTION).value == 25
    for name in (*CHANNEL_LIMIT_OPTIONS, ALPHA_MODE_OPTION, PER_CHANNEL_OPTION, "spacing"):
        assert tool.option_state(name, rgba).enabled is True, name

    for name in ("flood", "hardness", "tip"):
        assert tool.option_state(name, rgba).enabled is True, name
    assert tool.option_state("hardness", rgba).value == 40
    state = tool.option_state("hardness", indexed)
    assert (state.enabled, state.value, state.reason) == (False, 100, INDEXED_FORCES_STIPPLE)

    tool.set_option("size", 1)
    state = tool.option_state("hardness", rgba)
    assert (state.enabled, state.value, state.reason) == (True, 40, "")
    state = tool.option_state("tip", rgba)
    assert (state.enabled, state.value, state.reason) == (True, tool.option("tip"), "")

    tool.set_option("sampling", SAMPLING_SECONDARY)
    state = tool.option_state("flood", rgba)
    assert (state.enabled, state.value, state.reason) == (True, MATCH_CONTIGUOUS, "")
    assert (tool.option("flood"), tool.option("hardness")) == (MATCH_CONTIGUOUS, 40)


def test_recolours_tolerance_values_are_its_own_not_the_fills_or_the_wands():
    """Ordinary per-tool options: no tool's stored value reaches another,
    unlike the selection tools' shared combine mode."""
    tool, fill, wand = RecolourTool(), FillTool(), WandSelectTool()
    tool.set_option(TOLERANCE_OPTION, 40)
    tool.set_option(PER_CHANNEL_OPTION, True)
    fill.set_option(HUE_TOLERANCE_OPTION, 30)
    wand.set_option(TOLERANCE_OPTION, 20)
    assert (fill.option(TOLERANCE_OPTION), wand.option(TOLERANCE_OPTION)) == (0, 20)
    assert fill.option(PER_CHANNEL_OPTION) is False
    assert wand.option(PER_CHANNEL_OPTION) is False
    assert tool.option(HUE_TOLERANCE_OPTION) == 10
    assert fill.match_spec().is_exact
    assert RecolourTool().match_spec().is_exact


@pytest.mark.parametrize("kind", KINDS)
def test_a_mirror_twin_on_a_near_colour_recolours_at_tolerance_and_not_at_zero(kind):
    """Blob B holds the reference's neighbour (one step off, or the indexed
    duplicate), and the stroke stays in blob A. A Contiguous twin floods it
    at 1 %, matched against the press's one reference, and leaves it at 0.
    Revert: drop the spec from `_begin_stroke`."""
    paint, _secondary, _background, ref, near, _a, _b = VALUES[kind]
    reach = footprint(INSIDE_BLOB_A, size=3)
    a, b = blob_masks()
    for percent, matching in ((0, a), (1, a | b)):
        doc = make_two_blobs(kind, ref)
        doc.layers[0].pixels[BLOB_B] = near
        before = doc.layers[0].pixels.copy()
        ctx, _ = context_for(doc, symmetry=Symmetry(horizontal=True))
        tool = recolour(size=3, flood=MATCH_CONTIGUOUS, **{TOLERANCE_OPTION: percent})
        stroke(tool, ctx, INSIDE_BLOB_A)
        expected = expected_after(before, reach | np.fliplr(reach), matching, paint)
        np.testing.assert_array_equal(doc.layers[0].pixels, expected)


# ----------------------------------------------------------------------
# Shading: Keep
# ----------------------------------------------------------------------

#: A drawing colour whose difference from `REF_COLOR` clips nowhere on the
#: shaded band below, so a pixel shifted twice is visibly not shifted once.
KEEP_PAINT = (50, 150, 100, 255)
KEEP_DELTA = np.array([10, 70, -20], dtype=np.int16)
LIGHT = (60, 100, 140, 255)
DARK = (20, 60, 100, 255)
#: A tolerance wide enough to take the band's three shades and no other colour.
KEEP_TOLERANCE = 30


def shaded_doc() -> Document:
    """The truecolour fixture with its reference band shaded: a lighter row
    above the reference row and a darker one below, on the left half."""
    doc = make_doc("rgba")
    pixels = doc.layers[0].pixels
    pixels[3, : SIZE.w // 2] = LIGHT
    pixels[5, : SIZE.w // 2] = DARK
    return doc


def shaded_band() -> np.ndarray:
    band = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    band[BAND_ROWS, : SIZE.w // 2] = True
    return band


def shifted(pixels: np.ndarray, delta=KEEP_DELTA) -> np.ndarray:
    out = pixels.astype(np.int16)
    out[..., :3] += delta
    return np.clip(out, 0, 255).astype(np.uint8)


def keep(**options) -> RecolourTool:
    options.setdefault("shading", SHADING_KEEP)
    options.setdefault(TOLERANCE_OPTION, KEEP_TOLERANCE)
    return recolour(**options)


def keep_stroke(doc, tool, points, *, primary_color=KEEP_PAINT, modifiers=0):
    ctx, _ = context_for(doc, primary_color=primary_color)
    stroke(tool, ctx, points, modifiers)
    return doc.layers[0].pixels


#: Across the shaded band and back again, the return trip its own `on_move`.
THERE_AND_BACK = [(2, BAND_ROW), (5, BAND_ROW), (2, BAND_ROW)]


def test_the_shading_option_sits_after_reference_and_defaults_to_flatten():
    schema = {option.name: option for option in RecolourTool().options_schema()}
    names = list(schema)
    assert names.index("shading") == names.index("sampling") + 1
    assert schema["shading"].label == "Shading"
    assert schema["shading"].choices == SHADING_CHOICES
    assert schema["shading"].default == SHADING_FLATTEN
    assert schema["shading"].tip == SHADING_TIP


def test_keep_moves_each_matched_pixel_by_the_delta_and_the_clicked_one_onto_paint():
    doc = shaded_doc()
    before = doc.layers[0].pixels.copy()
    points = [(2, BAND_ROW), (5, BAND_ROW)]
    reach = footprint(points, size=3)
    after = keep_stroke(doc, keep(size=3), points)

    moved = reach & shaded_band()
    expected = before.copy()
    expected[moved] = shifted(before[moved])
    np.testing.assert_array_equal(after, expected)
    assert np.array_equal(after[BAND_ROW, 2], KEEP_PAINT)
    # The shading survives: lighter stays lighter, darker stays darker.
    assert np.array_equal(after[3, 3], shifted(np.array(LIGHT, dtype=np.uint8)))


def test_keep_is_not_flatten():
    """Positive control: make `_dab_source` return `value`; this goes red."""
    points = [(2, BAND_ROW), (5, BAND_ROW)]
    flat = keep_stroke(shaded_doc(), keep(size=3, shading=SHADING_FLATTEN), points).copy()
    kept = keep_stroke(shaded_doc(), keep(size=3), points)
    assert not np.array_equal(flat[3, 3], kept[3, 3])
    assert not np.array_equal(flat[5, 3], kept[5, 3])


@pytest.mark.parametrize("size", [1, 3])
def test_a_hard_keep_stroke_crossing_itself_shifts_each_pixel_once(size):
    """Positive control: read the live layer in `_dab_source` instead of
    `_before_window`; the return trip shifts the band a second time."""
    once = keep_stroke(shaded_doc(), keep(size=size), THERE_AND_BACK[:2]).copy()
    there_and_back = keep_stroke(shaded_doc(), keep(size=size), THERE_AND_BACK)
    np.testing.assert_array_equal(there_and_back, once)
    assert not np.array_equal(once, shaded_doc().layers[0].pixels)


def test_a_soft_keep_stroke_crossing_itself_shifts_each_pixel_once():
    """Positive control: make the `_write` override read the live layer
    instead of `before`; the return trip blends a second time."""
    tool = keep(size=5, hardness=50)
    once = keep_stroke(shaded_doc(), tool, THERE_AND_BACK[:2]).copy()
    tool = keep(size=5, hardness=50)
    there_and_back = keep_stroke(shaded_doc(), tool, THERE_AND_BACK)
    np.testing.assert_array_equal(there_and_back, once)
    before = shaded_doc().layers[0].pixels
    changed = (once != before).any(axis=2)
    assert changed.any()
    assert not changed[~shaded_band()].any()
    # Somewhere partly blended: neither the original nor the full shift.
    partial = changed & ~(once == shifted(before)).all(axis=2)
    assert partial.any()
    np.testing.assert_array_equal(once[..., 3], before[..., 3])


def test_a_mirrored_keep_stroke_shifts_each_pixel_once_where_the_twins_overlap():
    doc = shaded_doc()
    pixels = doc.layers[0].pixels
    # The band right across the image, so the twin lands on shaded pixels too.
    pixels[BAND_ROWS] = pixels[BAND_ROWS, :1]
    before = pixels.copy()
    ctx, _ = context_for(doc, primary_color=KEEP_PAINT)
    ctx.symmetry = Symmetry(horizontal=True)
    centre = SIZE.w // 2
    stroke(keep(size=3), ctx, [(centre - 1, BAND_ROW), (centre, BAND_ROW)])
    reach = footprint([(centre - 1, BAND_ROW), (centre, BAND_ROW)], size=3)
    reach |= reach[:, ::-1]
    expected = before.copy()
    expected[reach] = shifted(before[reach])
    np.testing.assert_array_equal(pixels, expected)


def test_a_keep_stroke_on_a_large_layer_reads_the_tile_scratch():
    size = Size(1024, 1024)
    pixels = np.full((size.h, size.w, 4), BACKGROUND_COLOR, dtype=np.uint8)
    pixels[500:503, 500:520] = REF_COLOR
    pixels[500, 500:520] = LIGHT
    doc = Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    before = pixels.copy()
    ctx, _ = context_for(doc, primary_color=KEEP_PAINT)
    tool = keep(size=3)
    tool.on_press(ctx, 505, 501)
    from daubed.core.history.scratch import TileScratch

    assert isinstance(tool._scratch, TileScratch)
    tool.on_move(ctx, 515, 501)
    tool.on_move(ctx, 505, 501)
    tool.on_release(ctx, 505, 501)
    band = np.zeros((size.h, size.w), dtype=bool)
    band[500:503, 500:520] = True
    changed = (pixels != before).any(axis=2)
    assert changed.any() and not changed[~band].any()
    np.testing.assert_array_equal(pixels[changed], shifted(before[changed]))


def test_a_hard_keep_dab_under_a_feathered_selection_blends_the_shift_by_coverage():
    from daubed.core.stamp import blend_through

    doc = shaded_doc()
    selection = make_selection("feather", SIZE.w, SIZE.h)
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    points = [(1, BAND_ROW), (6, BAND_ROW)]
    reach = footprint(points, size=3)
    after = keep_stroke(doc, keep(size=3), points)

    coverage = selection.coverage_window(doc.rect)
    expected = blend_through(before, shifted(before), coverage)
    where = reach & shaded_band() & (coverage > 0)
    want = before.copy()
    want[where] = expected[where]
    np.testing.assert_array_equal(after, want)


def test_a_translucent_paint_under_keep_keeps_alpha_and_allocates_no_buffer():
    paint = (50, 150, 100, 128)
    doc = shaded_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc, primary_color=paint)
    tool = keep(size=3)
    tool.on_press(ctx, 2, BAND_ROW)
    assert tool._coverage is None
    tool.on_release(ctx, 2, BAND_ROW)
    after = doc.layers[0].pixels
    assert np.array_equal(after[BAND_ROW, 2], KEEP_PAINT)
    assert np.array_equal(after[3, 2], shifted(before[3, 2]))

    flat = recolour(size=3)
    ctx, _ = context_for(shaded_doc(), primary_color=paint)
    flat.on_press(ctx, 2, BAND_ROW)
    assert flat._coverage is not None
    flat.on_release(ctx, 2, BAND_ROW)


def test_changing_shading_or_the_drawing_colour_mid_stroke_changes_nothing():
    points = [(2, BAND_ROW), (5, BAND_ROW), (5, 3)]
    expected = keep_stroke(shaded_doc(), keep(size=3), points).copy()

    doc = shaded_doc()
    ctx, _ = context_for(doc, primary_color=KEEP_PAINT)
    tool = keep(size=3)
    tool.on_press(ctx, *points[0])
    tool.on_move(ctx, *points[1])
    tool.set_option("shading", SHADING_FLATTEN)
    ctx.primary_color = (200, 200, 200, 255)
    tool.on_move(ctx, *points[2])
    tool.on_release(ctx, *points[2])
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_keep_with_nothing_to_change_records_nothing():
    doc = shaded_doc()
    before = doc.layers[0].pixels.copy()
    keep_stroke(doc, keep(size=3), [(2, BAND_ROW), (5, BAND_ROW)], primary_color=REF_COLOR)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_a_keep_stroke_is_one_history_item_and_undo_is_exact():
    doc = shaded_doc()
    before = doc.layers[0].pixels.copy()
    after = keep_stroke(doc, keep(size=3), THERE_AND_BACK).copy()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


@pytest.mark.parametrize("right", [False, True])
def test_secondary_reference_under_keep_shifts_by_the_other_colours_difference(right):
    """Left drag: secondary is replaced, delta primary - secondary. Right
    drag paints the secondary, so delta is the reverse. Checked on a lighter
    shade beside the reference, which Flatten would paint flat."""
    doc = make_doc("rgba", with_secondary=True)
    row = PAINT_ROW if right else SECONDARY_ROW
    reference, paint = (PAINT_COLOR, SECONDARY_COLOR) if right else (SECONDARY_COLOR, PAINT_COLOR)
    shade = np.array(reference, dtype=np.int16) + (10, 10, 10, 0)
    doc.layers[0].pixels[row, 2] = shade
    keep_stroke(
        doc,
        keep(sampling=SAMPLING_SECONDARY),
        [(1, row), (3, row)],
        primary_color=PAINT_COLOR,
        modifiers=MOD_SECONDARY if right else 0,
    )
    pixels = doc.layers[0].pixels
    delta = np.array(paint, dtype=np.int16)[:3] - np.array(reference, dtype=np.int16)[:3]
    assert np.array_equal(pixels[row, 2], shifted(shade.astype(np.uint8)[None], delta)[0])
    assert np.array_equal(pixels[row, 3], paint)


@pytest.mark.parametrize("which", ["reference", "paint"])
def test_a_transparent_end_paints_as_flatten(which):
    """An invisible colour has no shading to keep, so Keep would otherwise
    be a silent no-op from a transparent reference. Size 1, where Flatten
    replaces outright rather than blending an alpha-0 colour to nothing."""
    if which == "reference":
        points, paint = [(2, CLEAR_ROW), (5, CLEAR_ROW)], KEEP_PAINT
    else:
        points, paint = [(2, BAND_ROW), (5, BAND_ROW)], (50, 150, 100, 0)
    results = []
    for shading in (SHADING_FLATTEN, SHADING_KEEP):
        doc = shaded_doc()
        results.append(
            keep_stroke(doc, keep(size=1, shading=shading), points, primary_color=paint).copy()
        )
    np.testing.assert_array_equal(results[1], results[0])
    assert not np.array_equal(results[0], shaded_doc().layers[0].pixels)


# Indexed


def keep_palette(transparent_on_shift: bool = False) -> Palette:
    """`make_palette` with a lighter shade of the reference at 0, that
    shade's exact shift at 4, and a duplicate of the paint colour at 8.
    `transparent_on_shift` makes the transparent entry's RGB that shift too."""
    entries = make_palette().entries.copy()
    ref = entries[DUP_A, :3].astype(int)
    paint = entries[PAINT, :3].astype(int)
    delta = paint - ref
    light = np.clip(ref + 10, 0, 255)
    entries[0, :3] = light
    entries[4, :3] = np.clip(light + delta, 0, 255)
    entries[8] = entries[PAINT]
    if transparent_on_shift:
        # An exact hit on the transparent entry, entry 4 one step off: only
        # the alpha rule keeps the shift off the transparent one.
        entries[TRANSPARENT, :3] = entries[4, :3]
        entries[4, 2] = entries[4, 2] + 1 if entries[4, 2] < 255 else 254
    return Palette(entries=entries, trns_length=10)


#: Takes the light shade at index 0 (10 steps away) and not the background.
KEEP_INDEXED_TOLERANCE = 5


def keep_indexed_doc(**palette) -> Document:
    doc = make_doc("indexed")
    doc.palette = keep_palette(**palette)
    doc.layers[0].pixels[3, : SIZE.w // 2] = 0
    return doc


def test_indexed_keep_at_tolerance_zero_is_flatten_byte_for_byte():
    points = [(1, BAND_ROW), (6, BAND_ROW), (6, 3), (1, 3)]
    results = []
    for shading in (SHADING_FLATTEN, SHADING_KEEP):
        doc = keep_indexed_doc()
        ctx, _ = context_for(doc)
        stroke(recolour(size=3, shading=shading), ctx, points)
        results.append(doc.layers[0].pixels.copy())
    np.testing.assert_array_equal(results[1], results[0])
    assert (results[0] == PAINT).any()
    assert not (results[0] == 8).any()


def test_indexed_keep_above_zero_writes_the_tables_indices_and_never_transparent():
    from daubed.core.colour_shift import shift_lut

    # The transparent entry duplicates the light shade's shifted colour.
    doc = keep_indexed_doc(transparent_on_shift=True)
    before = doc.layers[0].pixels.copy()
    points = [(1, BAND_ROW), (6, BAND_ROW), (6, 3), (1, 3)]
    reach = footprint(points, size=3)
    ctx, _ = context_for(doc)
    tool = recolour(size=3, shading=SHADING_KEEP, **{TOLERANCE_OPTION: KEEP_INDEXED_TOLERANCE})
    stroke(tool, ctx, points)
    after = doc.layers[0].pixels
    lut = shift_lut(doc.palette, DUP_A, PAINT)
    changed = after != before
    assert changed.any()
    np.testing.assert_array_equal(after[changed], lut[before[changed]])
    assert (after[3, 1:7][reach[3, 1:7]] == 4).all()
    assert not (after[changed] == TRANSPARENT).any()


def test_indexed_keep_under_a_feathered_selection_writes_its_half_shape_only():
    """Computed from the selection's own 50 % shape, not compared to Flatten:
    both go through `clip_window`, so a defect shared there would hide."""
    doc = keep_indexed_doc()
    selection = make_selection("feather", SIZE.w, SIZE.h)
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    points = [(1, BAND_ROW), (6, BAND_ROW), (6, 3), (1, 3)]
    reach = footprint(points, size=3)
    # Before the stroke: the layer is about to change under it.
    matched = matching_value(
        doc.layers[0], DUP_A, doc.palette, alpha_mode=ALPHA_MODE_PREMULTIPLIED,
        spec=keep(**{TOLERANCE_OPTION: KEEP_INDEXED_TOLERANCE}).match_spec(),
    )
    ctx, _ = context_for(doc)
    tool = recolour(size=3, shading=SHADING_KEEP, **{TOLERANCE_OPTION: KEEP_INDEXED_TOLERANCE})
    stroke(tool, ctx, points)
    half = selection.window(doc.rect)
    want = reach & half & matched
    changed = doc.layers[0].pixels != before
    np.testing.assert_array_equal(changed, want & (keep_lut_of(doc)[before] != before))
    assert changed.any() and (reach & matched & ~half).any()


def keep_lut_of(doc):
    from daubed.core.colour_shift import shift_lut

    return shift_lut(doc.palette, DUP_A, PAINT)


def test_a_keep_press_on_an_index_past_a_short_palette_paints_as_flatten():
    """Such an index reads as transparent to the match; Keep indexing the
    unpadded palette with it raised from the press instead."""
    results = []
    for shading in (SHADING_FLATTEN, SHADING_KEEP):
        doc = keep_indexed_doc()
        doc.layers[0].pixels[BAND_ROW, :4] = 20
        ctx, _ = context_for(doc)
        stroke(recolour(shading=shading), ctx, [(1, BAND_ROW), (2, BAND_ROW)])
        results.append(doc.layers[0].pixels.copy())
    np.testing.assert_array_equal(results[1], results[0])
    assert (results[0][BAND_ROW, 1:3] == PAINT).all()


# ----------------------------------------------------------------------
# Shift from: Matched average
# ----------------------------------------------------------------------

#: A 3x3 band block, light at its centre, in unequal counts: 2 light, 3
#: reference, 4 dark. A size-7 dab centred on it covers the whole block.
BLOCK = (slice(4, 7), slice(2, 5))
BLOCK_CENTRE = (3, 5)
BLOCK_SHADES = np.array(
    [
        [LIGHT, REF_COLOR, DARK],
        [REF_COLOR, LIGHT, DARK],
        [REF_COLOR, DARK, DARK],
    ],
    dtype=np.uint8,
)


def block_doc() -> Document:
    pixels = np.full((SIZE.h, SIZE.w, 4), BACKGROUND_COLOR, dtype=np.uint8)
    pixels[BLOCK] = BLOCK_SHADES
    return rgba_doc(pixels)


def average(**options) -> RecolourTool:
    options.setdefault("shift_from", SHIFT_FROM_AVERAGE)
    return keep(**options)


def matched_by(doc, tool, reference) -> np.ndarray:
    """The tool's match from `reference`, taken from the layer as it is now."""
    return matching_value(
        doc.layers[0], reference, doc.palette,
        alpha_mode=tool.option(ALPHA_MODE_OPTION), spec=tool.match_spec(),
    )


def latched(doc, tool, point, *, modifiers=0, **ctx_fields):
    """Press, read the latched delta and table, release."""
    ctx_fields.setdefault("primary_color", KEEP_PAINT)
    ctx, _ = context_for(doc, **ctx_fields)
    tool.on_press(ctx, *point, modifiers)
    delta = None if tool._delta is None else tool._delta.copy()
    lut = None if tool._lut is None else tool._lut.copy()
    tool.on_release(ctx, *point, modifiers)
    return delta, lut


def hand_delta(rgba: np.ndarray, weights=None) -> np.ndarray:
    """`paint - mean`, rounded half up, computed here rather than by the module."""
    w = rgba[:, 3].astype(np.float64)
    if weights is not None:
        w = w * weights
    mean = (rgba[:, :3] * w[:, None]).sum(axis=0) / w.sum()
    return np.floor(np.array(KEEP_PAINT[:3]) - mean + 0.5).astype(np.int16)


def test_shift_from_sits_after_shading_and_defaults_to_the_reference():
    schema = {option.name: option for option in RecolourTool().options_schema()}
    names = list(schema)
    assert names.index("shift_from") == names.index("shading") + 1
    assert schema["shift_from"].label == "Shift from"
    assert schema["shift_from"].choices == SHIFT_FROM_CHOICES
    assert schema["shift_from"].default == SHIFT_FROM_REFERENCE
    assert schema["shift_from"].tip == SHIFT_FROM_TIP
    assert "Tolerance 0" in SHIFT_FROM_TIP and "afresh" in SHIFT_FROM_TIP


def test_matched_average_lands_the_bands_mean_on_the_paint_colour():
    """Positive control: make `_latch_shading` use the reference under
    `average`; the mean misses the paint colour and this goes red."""
    reach = footprint([BLOCK_CENTRE], size=7)
    band = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    band[BLOCK] = True
    assert (reach & band).sum() == band.sum(), "the dab does not cover the block"

    def mean_after(tool):
        doc = block_doc()
        after = keep_stroke(doc, tool, [BLOCK_CENTRE])
        return after, after[band][:, :3].astype(np.float64).mean(axis=0)

    after, mean = mean_after(average(size=7))
    assert np.abs(mean - np.array(KEEP_PAINT[:3])).max() <= 0.5
    # Not by landing everything on paint: the shading survives.
    assert len({tuple(p) for p in after[band]}) == 3

    after, mean = mean_after(keep(size=7))
    assert np.array_equal(after[BLOCK_CENTRE[1], BLOCK_CENTRE[0]], KEEP_PAINT)
    assert np.abs(mean - np.array(KEEP_PAINT[:3])).max() > 5


def test_indexed_matched_average_writes_the_tables_indices_and_forces_no_index():
    """Positive control: build the table with `shift_lut`; red."""
    from daubed.core.colour_shift import delta_to, shift_lut_by_delta

    doc = keep_indexed_doc()
    before = doc.layers[0].pixels.copy()
    tool = average(size=3, **{TOLERANCE_OPTION: KEEP_INDEXED_TOLERANCE})
    matched = matched_by(doc, tool, 0)
    entries = doc.palette.entries
    shades = entries[before[matched]]
    mean = (shades[:, :3].astype(np.float64) * shades[:, 3:]).sum(axis=0) / shades[:, 3].sum()
    want = shift_lut_by_delta(doc.palette, delta_to(mean, entries[PAINT]), PAINT)
    assert want[0] != PAINT

    points = [(1, 3), (6, 3), (6, BAND_ROW), (1, BAND_ROW)]
    ctx, _ = context_for(doc)
    stroke(tool, ctx, points)
    after = doc.layers[0].pixels
    changed = after != before
    assert changed.any() and (before[changed] == 0).any()
    np.testing.assert_array_equal(after[changed], want[before[changed]])
    reach = footprint(points, size=3)
    np.testing.assert_array_equal(changed, reach & matched & (want[before] != before))


@pytest.mark.parametrize("kind", KINDS)
def test_at_an_exact_match_matched_average_is_the_reference_byte_for_byte(kind):
    def fresh():
        return shaded_doc() if kind == "rgba" else keep_indexed_doc()

    results = []
    for shift_from in (SHIFT_FROM_REFERENCE, SHIFT_FROM_AVERAGE):
        doc = fresh()
        ctx, _ = context_for(doc, primary_color=KEEP_PAINT)
        tool = keep(size=3, shift_from=shift_from, **{TOLERANCE_OPTION: 0})
        stroke(tool, ctx, [(1, BAND_ROW), (6, BAND_ROW), (6, 3), (1, 3)])
        results.append(doc.layers[0].pixels.copy())
    np.testing.assert_array_equal(results[1], results[0])
    assert not np.array_equal(results[0], fresh().layers[0].pixels)


def test_fully_transparent_matches_do_not_vote():
    """Straight, every per-channel limit at 100 %: the alpha-0 row matches
    too. Positive control: drop the alpha factor from the weights; red."""
    doc = block_doc()
    pixels = doc.layers[0].pixels
    pixels[CLEAR_ROW] = (250, 250, 250, 0)
    limits = {name: 100 for name in CHANNEL_LIMIT_OPTIONS}
    tool = average(**{PER_CHANNEL_OPTION: True, ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT}, **limits)
    assert matched_by(doc, tool, pixels[5, 3])[CLEAR_ROW].all()
    visible = pixels[pixels[..., 3] > 0]
    delta, _ = latched(doc, tool, BLOCK_CENTRE)
    np.testing.assert_array_equal(delta, hand_delta(visible))


def two_patch_doc() -> Document:
    """The block on the left, an all-dark patch on the right, apart."""
    doc = block_doc()
    doc.layers[0].pixels[4:7, 10:13] = DARK
    return doc


@pytest.mark.parametrize(
    "flood, modifiers, both",
    [
        (MATCH_GLOBAL, 0, True),
        (MATCH_CONTIGUOUS, 0, False),
        (MATCH_CONTIGUOUS, MOD_SHIFT, True),
    ],
)
def test_matched_follows_flood(flood, modifiers, both):
    """Positive control: take the mean before the flood; Contiguous goes red."""
    doc = two_patch_doc()
    before = doc.layers[0].pixels.copy()
    tool = average(flood=flood)
    region = matched_by(doc, tool, before[BLOCK_CENTRE[1], BLOCK_CENTRE[0]])
    if not both:
        region[:, 8:] = False
    assert region[4:7, 10:13].any() == both
    delta, _ = latched(doc, tool, BLOCK_CENTRE, modifiers=modifiers)
    np.testing.assert_array_equal(delta, hand_delta(before[region]))


def test_a_feathered_selection_weighs_each_match_by_its_coverage():
    doc = block_doc()
    selection = make_selection("feather", SIZE.w, SIZE.h)
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    tool = average()
    coverage = selection.coverage_window(doc.rect)
    region = matched_by(doc, tool, before[5, 3]) & (coverage > 0)
    delta, _ = latched(doc, tool, BLOCK_CENTRE)
    want = hand_delta(before[region], coverage[region].astype(np.float64))
    np.testing.assert_array_equal(delta, want)
    assert not np.array_equal(want, hand_delta(before[region]))


def test_an_indexed_feathered_selection_weighs_each_match_by_its_coverage(monkeypatch):
    """Checked on the delta the table is built from, since this palette is
    too coarse for the weighting to change the table itself. Positive
    control: pass no weights to `indexed_mean_rgb`; red."""
    import daubed.tools.recolour as recolour_module
    from daubed.core.colour_shift import delta_to, shift_lut_by_delta

    deltas = []

    def recording(palette, delta, paint_index):
        deltas.append(np.array(delta))
        return shift_lut_by_delta(palette, delta, paint_index)

    monkeypatch.setattr(recolour_module, "shift_lut_by_delta", recording)
    doc = keep_indexed_doc()
    selection = make_selection("feather", SIZE.w, SIZE.h)
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    tool = average(**{TOLERANCE_OPTION: KEEP_INDEXED_TOLERANCE})
    coverage = selection.coverage_window(doc.rect)
    region = matched_by(doc, tool, 0) & (coverage > 0)
    entries = doc.palette.entries

    def delta(weights):
        shades = entries[before[region]].astype(np.float64)
        w = shades[:, 3] * weights
        mean = (shades[:, :3] * w[:, None]).sum(axis=0) / w.sum()
        return delta_to(mean, entries[PAINT])

    _, lut = latched(doc, tool, (1, 3))
    want = delta(coverage[region].astype(np.float64))
    assert len(deltas) == 1
    np.testing.assert_array_equal(deltas[0], want)
    np.testing.assert_array_equal(lut, shift_lut_by_delta(doc.palette, want, PAINT))
    assert not np.array_equal(want, delta(1.0))


def test_a_secondary_reference_absent_from_the_layer_shifts_by_the_matched_mean():
    doc = block_doc()
    before = doc.layers[0].pixels.copy()
    secondary = (45, 85, 125, 255)
    assert not is_value(before, secondary).any()
    tool = average(sampling=SAMPLING_SECONDARY)
    region = matched_by(doc, tool, np.array(secondary, dtype=np.uint8))
    assert region.any()
    delta, _ = latched(doc, tool, BLOCK_CENTRE, secondary_color=secondary)
    np.testing.assert_array_equal(delta, hand_delta(before[region]))


def test_with_only_invisible_matches_nothing_is_recorded():
    """A visible secondary whose only matches, under Straight with alpha
    reach, are alpha-0 pixels of its RGB: no pixel votes, nothing moves."""
    doc = block_doc()
    pixels = doc.layers[0].pixels
    pixels[CLEAR_ROW] = (90, 90, 90, 0)
    before = pixels.copy()
    limits = {name: 0 for name in CHANNEL_LIMIT_OPTIONS} | {ALPHA_TOLERANCE_OPTION: 100}
    tool = average(**{PER_CHANNEL_OPTION: True, ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT}, **limits)
    tool.set_option("sampling", SAMPLING_SECONDARY)
    secondary = (90, 90, 90, 255)
    region = matched_by(doc, tool, np.array(secondary, dtype=np.uint8))
    assert region.any() and not (before[region][:, 3] > 0).any()
    ctx, _ = context_for(doc, primary_color=KEEP_PAINT, secondary_color=secondary)
    stroke(tool, ctx, [(1, CLEAR_ROW), (8, CLEAR_ROW)])
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_a_second_stroke_measures_only_what_is_left():
    """The accepted per-stroke limit: the second stroke over a Global band
    measures the layer as the first left it, so its shift differs."""
    doc = block_doc()
    pixels = doc.layers[0].pixels
    first, _ = latched(block_doc(), average(), (2, 4))
    keep_stroke(doc, average(), [(2, 4), (2, 6)])
    after_first = pixels.copy()
    region = matched_by(doc, average(), after_first[4, 3])
    delta, _ = latched(doc, average(), (3, 4))
    np.testing.assert_array_equal(delta, hand_delta(after_first[region]))
    assert not np.array_equal(delta, first)


def test_changing_shift_from_mid_stroke_changes_nothing():
    points = [BLOCK_CENTRE, (2, 4), (4, 6)]
    expected = keep_stroke(block_doc(), average(size=3), points).copy()
    doc = block_doc()
    ctx, _ = context_for(doc, primary_color=KEEP_PAINT)
    tool = average(size=3)
    tool.on_press(ctx, *points[0])
    tool.set_option("shift_from", SHIFT_FROM_REFERENCE)
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_a_matched_average_stroke_is_one_history_item_and_undo_is_exact():
    doc = block_doc()
    before = doc.layers[0].pixels.copy()
    after = keep_stroke(doc, average(size=3), [BLOCK_CENTRE, (2, 4)]).copy()
    assert not np.array_equal(after, before)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)
