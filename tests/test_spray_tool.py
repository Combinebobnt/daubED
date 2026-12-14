"""The Spray can: a time-only airbrush. Dwelling builds density; travel does
not paint at all.

Modelled on `test_brush_tool.py`'s fixtures and non-hollow guard. `dwell`
below is that file's `stroke` helper's opposite number: a press, N ticks at
one fixed point, then a release, since `on_move` here records a position and
paints nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection, pack_mask
from daubed.core.stamp import dab_coverage
from daubed.tools.base import MOD_SECONDARY, ToolContext
from daubed.tools.spray import SprayTool

SIZE = Size(48, 40)

PAINT_INDEX = 7
BACKGROUND_INDEX = 1
TRANSPARENT_INDEX = 5
PAINT_COLOR = (12, 200, 90, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)

#: The right button's pair, distinct from everything above for the same reason
#: the primary is: a secondary dab that quietly wrote the primary value would
#: pass if these matched.
SECONDARY_INDEX = 3
SECONDARY_COLOR = (240, 40, 160, 255)


def make_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17, 255 - i * 11, i * 5, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=8)


def make_indexed_doc() -> Document:
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w), BACKGROUND_INDEX, dtype=np.uint8),
        name="L0",
    )
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
    )


def make_rgba_doc(fill=BACKGROUND_COLOR) -> Document:
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w, 4), fill, dtype=np.uint8), name="L0"
    )
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[layer])


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[Rect, Layer | None]] = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


def context_for(doc: Document) -> tuple[ToolContext, Recorder]:
    recorder = Recorder()
    ctx = ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=PAINT_INDEX,
        primary_color=PAINT_COLOR,
        secondary_index=SECONDARY_INDEX,
        secondary_color=SECONDARY_COLOR,
    )
    return ctx, recorder


def spray(**options) -> SprayTool:
    tool = SprayTool()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def dwell(tool, ctx, x, y, ticks, modifiers=0):
    """Press, hold still for `ticks` ticks, release: one whole gesture."""
    tool.on_press(ctx, x, y, modifiers)
    for _ in range(ticks):
        tool.on_tick(ctx, x, y, modifiers)
    tool.on_release(ctx, x, y, modifiers)


def test_the_fixtures_are_not_hollow():
    assert PAINT_INDEX not in (0, BACKGROUND_INDEX, TRANSPARENT_INDEX)
    assert PAINT_COLOR != BACKGROUND_COLOR
    assert SECONDARY_INDEX not in (
        0,
        BACKGROUND_INDEX,
        TRANSPARENT_INDEX,
        PAINT_INDEX,
    )
    assert SECONDARY_COLOR not in (BACKGROUND_COLOR, PAINT_COLOR)


# ----------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------


def test_the_spray_declares_size_tip_hardness_antialias_flow_scatter_and_blend():
    schema = {option.name: option for option in SprayTool().options_schema()}
    assert list(schema) == ["size", "tip", "hardness", "antialias", "flow", "scatter", "blend"]
    assert all(option.is_built for option in schema.values())
    assert schema["size"].minimum == 3
    assert schema["size"].default == 13
    assert schema["tip"].default == "round"
    assert schema["hardness"].default == 40
    assert schema["antialias"].default is False
    assert schema["scatter"].default == "random"
    assert schema["blend"].default == "normal"


# ----------------------------------------------------------------------
# Time-only: on_move never paints
# ----------------------------------------------------------------------


def test_moving_without_ticking_paints_nothing_beyond_the_press_dab():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = spray(size=13, flow=40)
    tool.on_press(ctx, 20, 20)
    after_press = int((doc.layers[0].pixels == PAINT_INDEX).sum())

    tool.on_move(ctx, 25, 18)
    tool.on_move(ctx, 30, 15)
    after_moves = int((doc.layers[0].pixels == PAINT_INDEX).sum())

    tool.on_release(ctx, 30, 15)
    assert after_moves == after_press


# ----------------------------------------------------------------------
# Determinism: the seed is a function of the press point
# ----------------------------------------------------------------------


def test_the_same_press_point_and_tick_count_reproduce_exactly():
    first = make_indexed_doc()
    first_ctx, _ = context_for(first)
    dwell(spray(size=13, flow=20), first_ctx, 20, 20, ticks=10)

    second = make_indexed_doc()
    second_ctx, _ = context_for(second)
    dwell(spray(size=13, flow=20), second_ctx, 20, 20, ticks=10)

    assert np.array_equal(first.layers[0].pixels, second.layers[0].pixels)


def test_a_different_press_point_paints_a_different_pattern():
    first = make_indexed_doc()
    first_ctx, _ = context_for(first)
    dwell(spray(size=13, flow=20), first_ctx, 20, 20, ticks=10)

    second = make_indexed_doc()
    second_ctx, _ = context_for(second)
    dwell(spray(size=13, flow=20), second_ctx, 21, 21, ticks=10)

    assert not np.array_equal(first.layers[0].pixels, second.layers[0].pixels)


# ----------------------------------------------------------------------
# Dwelling builds
# ----------------------------------------------------------------------


def test_dwelling_builds_monotonically_and_strictly_within_ten_ticks():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = spray(size=13)  # default flow
    tool.on_press(ctx, 20, 20)
    counts = [int((doc.layers[0].pixels == PAINT_INDEX).sum())]
    for _ in range(10):
        tool.on_tick(ctx, 20, 20)
        counts.append(int((doc.layers[0].pixels == PAINT_INDEX).sum()))
    tool.on_release(ctx, 20, 20)

    assert counts == sorted(counts)
    assert counts[-1] > counts[0]


def test_a_tick_paints_nothing_outside_the_dab():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    dwell(spray(size=11, flow=30), ctx, 20, 20, ticks=8)
    painted = doc.layers[0].pixels != BACKGROUND_INDEX
    ys, xs = np.nonzero(painted)
    assert ys.size > 0
    assert np.hypot(xs - 20, ys - 20).max() <= 5 + 1e-6


def _changed(doc, blank) -> np.ndarray:
    pixels = doc.layers[0].pixels
    if pixels.ndim == 2:
        return pixels != blank.layers[0].pixels
    return (pixels != blank.layers[0].pixels).any(axis=2)


@pytest.mark.parametrize("scatter", ["random", "bayer"])
@pytest.mark.parametrize("maker", [make_indexed_doc, make_rgba_doc])
def test_a_long_dwell_at_low_flow_reaches_the_outer_ring_and_no_further(
    maker, scatter
):
    """At hardness 40 and flow 5 the smoothstep rim's per-tick increment
    rounds to zero from size 27 up, so without a floor the outer ring never
    paints however long the button is held. With one unit per tick, 255 ticks
    saturate every pixel the kernel reaches, and exactly those."""
    radius, hardness, flow = 16, 40, 5
    kernel = dab_coverage(2 * radius + 1, hardness)
    rounds_to_zero = (kernel > 0) & (np.rint(kernel * (flow / 100.0) * 255.0) == 0)
    assert rounds_to_zero.any()

    doc = maker()
    ctx, _ = context_for(doc)
    tool = spray(size=2 * radius + 1, hardness=hardness, flow=flow, scatter=scatter)
    dwell(tool, ctx, 20, 20, ticks=255)

    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[20 - radius : 20 + radius + 1, 20 - radius : 20 + radius + 1] = kernel > 0
    assert np.array_equal(_changed(doc, maker()), expected)


def test_the_per_tick_floor_does_not_paint_outside_the_selection():
    """`window` is already clipped to the selection where the floor is
    applied, so the floor's own `window > 0` guard keeps it inside too."""
    doc = make_indexed_doc()
    mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    mask[:, :20] = True
    doc.selection = Selection(bounds=Rect(0, 0, SIZE.w, SIZE.h), packed=pack_mask(mask))
    ctx, _ = context_for(doc)
    dwell(spray(size=33, hardness=40, flow=5), ctx, 20, 20, ticks=255)
    pixels = doc.layers[0].pixels
    assert (pixels[:, 20:] == BACKGROUND_INDEX).all()
    assert (pixels[:, :20] == PAINT_INDEX).any()


# ----------------------------------------------------------------------
# Values written
# ----------------------------------------------------------------------


def test_an_indexed_dwell_writes_only_background_and_paint():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    dwell(spray(size=13, flow=40), ctx, 20, 20, ticks=15)
    values = set(np.unique(doc.layers[0].pixels).tolist())
    assert values <= {BACKGROUND_INDEX, PAINT_INDEX}
    assert PAINT_INDEX in values


def test_a_right_button_dwell_writes_the_secondary_value():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    dwell(spray(size=13, flow=40), ctx, 20, 20, ticks=15, modifiers=MOD_SECONDARY)
    painted = doc.layers[0].pixels
    assert (painted == SECONDARY_INDEX).any()
    assert not (painted == PAINT_INDEX).any()


# ----------------------------------------------------------------------
# History, cancel, selection, off-image
# ----------------------------------------------------------------------


def test_a_dwell_is_one_history_item_regardless_of_tick_count():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    dwell(spray(size=13, flow=40), ctx, 20, 20, ticks=30)
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize("maker", [make_indexed_doc, make_rgba_doc])
def test_one_undo_takes_the_whole_dwell_back_and_redo_restores_it(maker):
    """However long the button was held, including the press dab that lands
    before any tick."""
    doc = maker()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    dwell(spray(size=13, flow=40), ctx, 20, 20, ticks=30)
    after = doc.layers[0].pixels.copy()
    assert not np.array_equal(after, before)

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_cancel_restores_every_pixel_of_a_held_stroke():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = spray(size=13, flow=40)
    tool.on_press(ctx, 20, 20)
    for _ in range(20):
        tool.on_tick(ctx, 20, 20)
    tool.on_cancel(ctx)
    assert np.array_equal(doc.layers[0].pixels, before)
    assert not doc.history.undo_items()


def test_a_selection_clips_the_spray():
    doc = make_indexed_doc()
    mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    mask[:, :20] = True
    doc.selection = Selection(bounds=Rect(0, 0, SIZE.w, SIZE.h), packed=pack_mask(mask))
    ctx, _ = context_for(doc)
    dwell(spray(size=17, flow=40), ctx, 20, 20, ticks=20)
    pixels = doc.layers[0].pixels
    assert (pixels[:, 20:] == PAINT_INDEX).sum() == 0
    assert (pixels[:, :20] == PAINT_INDEX).any()


def test_an_off_image_dwell_paints_nothing_and_does_not_widen_invalidation():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, recorder = context_for(doc)
    dwell(spray(size=9, flow=40), ctx, -40, -40, ticks=10)
    assert np.array_equal(doc.layers[0].pixels, before)
    assert recorder.calls == []


# ----------------------------------------------------------------------
# Both scatter modes, both pixel kinds
# ----------------------------------------------------------------------


@pytest.mark.parametrize("scatter", ["random", "bayer"])
@pytest.mark.parametrize("maker", [make_indexed_doc, make_rgba_doc])
def test_both_scatter_modes_paint_on_both_pixel_kinds(maker, scatter):
    doc = maker()
    ctx, _ = context_for(doc)
    dwell(spray(size=13, flow=30, scatter=scatter), ctx, 20, 20, ticks=10)
    if maker is make_indexed_doc:
        assert (doc.layers[0].pixels == PAINT_INDEX).any()
    else:
        alpha = doc.layers[0].pixels[:, :, 3]
        assert (alpha != BACKGROUND_COLOR[3]).any() or (
            doc.layers[0].pixels[:, :, :3] != np.array(BACKGROUND_COLOR[:3])
        ).any()


def test_the_truecolour_path_composites_the_scatter_mask_not_a_ramp():
    """A partially covered dab must leave some pixels fully untouched rather
    than blending everywhere at partial alpha: that is what separates a spray
    from the Brush's smooth edge."""
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    dwell(spray(size=17, hardness=30, flow=8, scatter="bayer"), ctx, 20, 20, ticks=3)
    alpha = doc.layers[0].pixels[:, :, 3]
    assert set(np.unique(alpha).tolist()) <= {0, PAINT_COLOR[3]}
    assert (alpha == PAINT_COLOR[3]).any()
    assert (alpha == 0).any()


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

MIRROR_SYMMETRIES = {
    "h": Symmetry(horizontal=True),
    "v": Symmetry(vertical=True),
    "both": Symmetry(horizontal=True, vertical=True),
}

ODD = Size(47, 39)


def make_odd_indexed_doc() -> Document:
    layer = Layer(
        pixels=np.full((ODD.h, ODD.w), BACKGROUND_INDEX, dtype=np.uint8), name="L0"
    )
    return Document(
        size=ODD, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
    )


def coverage_after_one_tick(symmetry: Symmetry, x: int, y: int) -> np.ndarray:
    doc = make_odd_indexed_doc()
    ctx, _ = context_for(doc)
    ctx.symmetry = symmetry
    tool = spray(size=7)
    tool.on_press(ctx, x, y)
    tool.on_tick(ctx, x, y)
    coverage = tool._coverage.copy()
    tool.on_release(ctx, x, y)
    return coverage


@pytest.mark.parametrize(
    "symmetry, x, y",
    [
        (Symmetry(horizontal=True), ODD.w // 2, 10),
        (Symmetry(vertical=True), 10, ODD.h // 2),
        (Symmetry(horizontal=True, vertical=True), ODD.w // 2, ODD.h // 2),
    ],
)
def test_a_dab_on_the_centre_line_adds_its_flow_once(symmetry, x, y):
    """Coverage adds per stamp, so a dab on the centre line of an odd size,
    which is its own mirror, must not be stamped again as its own twin."""
    assert np.array_equal(
        coverage_after_one_tick(symmetry, x, y),
        coverage_after_one_tick(Symmetry(), x, y),
    )


def test_a_dab_near_the_centre_line_builds_twice_as_fast_where_it_meets_its_twin():
    """Two columns off the axis, size 7: the dab and its twin overlap, and
    coverage there is the sum of both, so the axis column gets double."""
    def coverage(symmetry):
        doc = make_odd_indexed_doc()
        ctx, _ = context_for(doc)
        ctx.symmetry = symmetry
        tool = spray(size=7, flow=10)
        tool.on_press(ctx, ODD.w // 2 - 2, 10)
        tool.on_tick(ctx, ODD.w // 2 - 2, 10)
        result = tool._coverage.astype(np.int64)
        tool.on_release(ctx, ODD.w // 2 - 2, 10)
        return result

    alone = coverage(Symmetry())
    mirrored = coverage(Symmetry(horizontal=True))
    axis = ODD.w // 2

    assert alone.max() < 128  # far from saturating, so the sum is exact
    assert np.array_equal(mirrored, alone + np.flip(alone, axis=1))
    assert alone[:, axis].any()
    assert np.array_equal(mirrored[:, axis], 2 * alone[:, axis])


@pytest.mark.parametrize("symmetry", sorted(MIRROR_SYMMETRIES))
@pytest.mark.parametrize("scatter", ["random", "bayer"])
@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_mirrored_dwell_scatters_as_the_exact_mirror_of_its_twin(
    kind, scatter, symmetry
):
    """Both threshold fields are document-anchored, so each is folded across
    the axis, or the twin of an off-axis dwell scatters differently."""
    doc = make_indexed_doc() if kind == "indexed" else make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = MIRROR_SYMMETRIES[symmetry]
    dwell(spray(size=11, scatter=scatter), ctx, 8, 7, 8)

    pixels = doc.layers[0].pixels
    assert not np.array_equal(pixels, before)
    if ctx.symmetry.horizontal:
        assert np.array_equal(pixels, np.flip(pixels, axis=1))
    if ctx.symmetry.vertical:
        assert np.array_equal(pixels, np.flip(pixels, axis=0))


# ----------------------------------------------------------------------
# Tiling
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_dwell_at_the_right_edge_tiled_builds_coverage_at_column_zero(kind):
    """**Control: dropping the translations leaves column 0 bare.** With Tile
    Horizontally the dab straddling the right edge has its wrapped copy at the
    left one, so the coverage there is what an untiled dwell one pixel off the
    left edge builds, and the right edge's is the untiled dwell's own."""

    def coverage(symmetry, x):
        doc = make_indexed_doc() if kind == "indexed" else make_rgba_doc()
        ctx, _ = context_for(doc)
        ctx.symmetry = symmetry
        tool = spray(size=9, flow=20)
        tool.on_press(ctx, x, 10)
        for _ in range(3):
            tool.on_tick(ctx, x, 10)
        result = tool._coverage.copy()
        tool.on_release(ctx, x, 10)
        return result

    tiled = coverage(Symmetry(tile_horizontal=True), SIZE.w - 1)
    near = coverage(Symmetry(), SIZE.w - 1)
    far = coverage(Symmetry(), -1)
    assert tiled[:, 0].any()
    assert not ((near > 0) & (far > 0)).any(), "the dabs overlap, so they would not sum"
    np.testing.assert_array_equal(tiled, near + far)


# ----------------------------------------------------------------------
# Anti-alias
# ----------------------------------------------------------------------

CLEAR = (0, 0, 0, 0)
BIG = Size(80, 80)


def make_clear_rgba(size: Size = SIZE) -> Document:
    """Transparent, so an opaque Normal colour's written alpha is the speck's
    strength itself."""
    layer = Layer(pixels=np.zeros((size.h, size.w, 4), dtype=np.uint8), name="L0")
    return Document(size=size, kind=PixelKind.RGBA8, layers=[layer])


def alpha_after(doc, tool, x, y, ticks):
    ctx, _ = context_for(doc)
    dwell(tool, ctx, x, y, ticks)
    return doc.layers[0].pixels[:, :, 3].astype(np.int64)


def aa_disc_at(size: Size, side: int, x: int, y: int) -> np.ndarray:
    """The Brush's hardness-100 anti-aliased disc as a document-sized float
    array, anchored where a dab at `(x, y)` puts it."""
    disc = dab_coverage(side, 100, True)
    box = disc.shape[0]
    out = np.zeros((size.h, size.w), dtype=np.float32)
    out[y - box // 2 : y - box // 2 + box, x - box // 2 : x - box // 2 + box] = disc
    return out


def test_anti_alias_gives_a_soft_spray_fractional_specks():
    """Inside the disc's solid core, so the rim's own fraction cannot stand in
    for a speck's."""
    alpha = alpha_after(
        make_clear_rgba(), spray(size=33, hardness=40, flow=20, antialias=True), 20, 20, 3
    )
    core = aa_disc_at(SIZE, 33, 20, 20) == 1.0
    assert ((alpha[core] > 0) & (alpha[core] < 255)).any()
    off = alpha_after(make_clear_rgba(), spray(size=33, hardness=40, flow=20), 20, 20, 3)
    assert set(np.unique(off).tolist()) <= {0, 255}


@pytest.mark.parametrize("flow", [1, 10])
@pytest.mark.parametrize("ticks", [1, 3])
def test_anti_alias_keeps_flow_meaning_what_it_did(flow, ticks):
    """Over the whole footprint, ring included, the mean strength tracks the
    hard spray's painted fraction, and no more than three times as many
    pixels are touched: an untapered band lights a quarter of the footprint
    from the one-unit floor alone."""
    footprint = aa_disc_at(BIG, 65, 40, 40) > 0
    on = alpha_after(
        make_clear_rgba(BIG), spray(size=65, hardness=40, flow=flow, antialias=True), 40, 40, ticks
    )
    off = alpha_after(make_clear_rgba(BIG), spray(size=65, hardness=40, flow=flow), 40, 40, ticks)
    on_mean = on[footprint].mean() / 255.0
    off_mean = (off[footprint] > 0).mean()
    assert abs(on_mean - off_mean) <= 0.1 * off_mean
    assert (on[footprint] > 0).mean() <= 3 * off_mean


@pytest.mark.parametrize("scatter", ["random", "bayer"])
def test_an_anti_aliased_speck_never_fades_as_the_dwell_goes_on(scatter):
    doc = make_clear_rgba()
    ctx, _ = context_for(doc)
    tool = spray(size=21, hardness=40, flow=6, scatter=scatter, antialias=True)
    tool.on_press(ctx, 20, 20)
    previous = doc.layers[0].pixels[:, :, 3].copy()
    for _ in range(40):
        tool.on_tick(ctx, 20, 20)
        current = doc.layers[0].pixels[:, :, 3].copy()
        assert (current >= previous).all()
        previous = current
    tool.on_release(ctx, 20, 20)
    assert ((previous > 0) & (previous < 255)).any()


def test_a_saturated_anti_aliased_dwell_settles_into_the_brushs_soft_rim():
    """The interior is solid and the ring is the Brush's hardness-100
    anti-aliased dab laid once over the same pixels: the ceiling keeps the
    rate kernel's floor from saturating the ring solid."""
    from daubed.tools.brush import BrushTool

    sprayed = alpha_after(
        make_clear_rgba(), spray(size=9, hardness=100, flow=100, antialias=True), 20, 20, 260
    )
    brushed_doc = make_clear_rgba()
    brush = BrushTool()
    for name, value in {"size": 9, "hardness": 100, "antialias": True}.items():
        brush.set_option(name, value)
    ctx, _ = context_for(brushed_doc)
    brush.on_press(ctx, 20, 20)
    brush.on_release(ctx, 20, 20)
    brushed = brushed_doc.layers[0].pixels[:, :, 3].astype(np.int64)

    disc = aa_disc_at(SIZE, 9, 20, 20)
    assert (sprayed[disc == 1.0] == 255).all()
    ring = (disc > 0) & (disc < 1.0)
    assert ring.any()
    assert np.abs(sprayed[ring] - brushed[ring]).max() <= 1
    assert (sprayed[disc == 0] == 0).all()


def test_a_long_soft_anti_aliased_dwell_does_not_grow_a_solid_outer_ring():
    alpha = alpha_after(
        make_clear_rgba(), spray(size=15, hardness=40, flow=1, antialias=True), 20, 20, 300
    )
    disc = aa_disc_at(SIZE, 15, 20, 20)
    assert (alpha[disc == 0] == 0).all()
    outer = (disc > 0) & (disc < 0.5)
    assert outer.any()
    assert (alpha[outer] < 255).all()


def test_an_anti_aliased_indexed_spray_dithers_its_rim():
    """Transparent index 5 under the dab, not 0, so a blank that only works
    when the transparent index is 0 would show."""
    doc = make_indexed_doc()
    doc.layers[0].pixels[:] = TRANSPARENT_INDEX
    ctx, _ = context_for(doc)
    dwell(spray(size=15, hardness=100, flow=100, antialias=True), ctx, 20, 20, ticks=260)
    pixels = doc.layers[0].pixels
    assert set(np.unique(pixels).tolist()) == {TRANSPARENT_INDEX, PAINT_INDEX}
    disc = aa_disc_at(SIZE, 15, 20, 20)
    ring = (disc > 0) & (disc < 1.0)
    assert (pixels[ring] == PAINT_INDEX).any()
    assert (pixels[ring] == TRANSPARENT_INDEX).any()
    assert (pixels[disc == 0] == TRANSPARENT_INDEX).all()


@pytest.mark.parametrize("tip", ["square", "full-round"])
def test_anti_alias_on_a_tip_without_a_rim_still_softens_the_specks(tip):
    tool = spray(size=13, hardness=40, flow=20, tip=tip, antialias=True)
    assert tool._box_side(13) == 13
    alpha = alpha_after(make_clear_rgba(), tool, 20, 20, 3)
    assert ((alpha > 0) & (alpha < 255)).any()


def test_one_undo_takes_back_an_anti_aliased_dwell_ring_included():
    """On a layer big enough for the tiled scratch, with the hard box's left
    edge on a tile seam, so only the ring reaches the tile before it: a box
    that left the ring out never captures that tile."""
    from daubed.core.history.scratch import CLONE_THRESHOLD_BYTES, TILE_SIZE

    big = Size(1024, 1024)
    assert big.w * big.h * 4 >= CLONE_THRESHOLD_BYTES
    doc = make_clear_rgba(big)
    doc.layers[0].pixels[:] = BACKGROUND_COLOR
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    x, y = TILE_SIZE + 4, 60
    dwell(spray(size=9, hardness=100, flow=100, antialias=True), ctx, x, y, ticks=40)
    changed = (doc.layers[0].pixels != before).any(axis=2)
    assert changed[y, TILE_SIZE - 1], "the ring reaches across the seam"
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_an_anti_aliased_spray_holds_a_hard_selection_and_settles_at_a_feather():
    doc = make_clear_rgba()
    mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    mask[:, :20] = True
    doc.selection = Selection(bounds=Rect(0, 0, SIZE.w, SIZE.h), packed=pack_mask(mask))
    alpha = alpha_after(doc, spray(size=15, hardness=40, flow=5, antialias=True), 20, 20, 300)
    assert (alpha[:, 20:] == 0).all()
    assert (alpha[:, :20] > 0).any()

    feather = 77
    doc = make_clear_rgba()
    doc.selection = Selection.from_coverage(
        Rect(0, 0, SIZE.w, SIZE.h), np.full((SIZE.h, SIZE.w), feather, dtype=np.uint8)
    )
    alpha = alpha_after(doc, spray(size=9, hardness=100, flow=100, antialias=True), 20, 20, 260)
    interior = aa_disc_at(SIZE, 9, 20, 20) == 1.0
    assert np.abs(alpha[interior] - feather).max() <= 1


@pytest.mark.parametrize("start", [False, True])
def test_anti_alias_is_latched_for_the_whole_stroke(start):
    """Toggled mid-stroke it waits for the next press, whichever way."""

    def run(toggle: bool) -> np.ndarray:
        doc = make_clear_rgba()
        ctx, _ = context_for(doc)
        tool = spray(size=15, hardness=40, flow=10, antialias=start)
        tool.on_press(ctx, 20, 20)
        for tick in range(12):
            if toggle and tick == 3:
                tool.set_option("antialias", not start)
            tool.on_tick(ctx, 20, 20)
        tool.on_release(ctx, 20, 20)
        return doc.layers[0].pixels.copy()

    np.testing.assert_array_equal(run(toggle=True), run(toggle=False))


def test_an_anti_aliased_dwell_tiled_at_the_edge_wraps_its_ceiling_and_ring():
    """The cap kernel is cut with the rate kernel's own window, so the copy at
    column zero carries the same ceiling and paints the same ring an untiled
    dwell one pixel off the left edge does."""

    def run(symmetry, x):
        doc = make_clear_rgba()
        ctx, _ = context_for(doc)
        ctx.symmetry = symmetry
        tool = spray(size=9, hardness=100, flow=100, antialias=True)
        tool.on_press(ctx, x, 10)
        for _ in range(260):
            tool.on_tick(ctx, x, 10)
        ceiling = tool._ceiling.copy()
        tool.on_release(ctx, x, 10)
        return ceiling, doc.layers[0].pixels[:, :, 3].copy()

    tiled_ceiling, tiled = run(Symmetry(tile_horizontal=True), SIZE.w - 1)
    near_ceiling, near = run(Symmetry(), SIZE.w - 1)
    far_ceiling, far = run(Symmetry(), -1)
    assert not ((near_ceiling > 0) & (far_ceiling > 0)).any()
    assert ((far_ceiling > 0) & (far_ceiling < 255)).any(), "the ring reaches column zero"
    # Each clipped dab's ceiling is the Brush disc's own pixels, so a cut
    # taken from the wrong corner of the cap shows even where every run shares it.
    pad = 8
    wide = Size(SIZE.w + 2 * pad, SIZE.h)
    for ceiling, x in ((near_ceiling, SIZE.w - 1), (far_ceiling, -1)):
        disc = aa_disc_at(wide, 9, x + pad, 10)[:, pad : pad + SIZE.w]
        np.testing.assert_array_equal(ceiling, np.rint(disc * 255.0).astype(np.uint8))
    np.testing.assert_array_equal(tiled_ceiling, np.maximum(near_ceiling, far_ceiling))
    np.testing.assert_array_equal(tiled, np.maximum(near, far))
