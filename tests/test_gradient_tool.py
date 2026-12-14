"""`tools/gradient.py`: the whole pixel path, both document kinds, live until
Finish, built on top of an earlier commit-on-release-only version.

That earlier version's six controls stay as their own tests, named to match:
A is the indexed two-index stipple, B is the document-anchored dither, C is undo
exactness, D is a ragged selection, E is alpha mode, F is the live constraint
plus the no-op guard. **A release now leaves the gradient live rather than
recording it**, so C and F's history assertions are updated to call
`tool.commit(ctx)` explicitly, following the fixture-drives-the-tool-directly
style the rest of this file already uses, rather than expecting `on_release`
alone to record history the way the earlier version did.

Going live adds its own five controls (A-E, a fresh letter sequence rather
than continuing the earlier one's), each named `test_live_control_*`:
A is an option change recomputing a live gradient, B is Escape restoring
exactly, C is the step-back-or-cancel/undo split, D is handles-as-chrome, E
is commit's own no-op-and-idempotency contract. Each was verified by
reverting the fix it guards and watching it go red before restoring; see the
implementing session's report for the transcript, since a static comment here
cannot prove a dynamic revert took place.

Fixture style follows `tests/test_fill_tool.py:56-94`: `SIZE`, a palette
carrying more than one interesting index, `make_palette`/`make_indexed_doc`/
`make_rgba_doc`, `context_for`, a `Recorder` for `invalidate`, a
`HandlesRecorder` for `show_handles` (`tests/test_line_tool.py`'s own idiom),
and a `DOC_MAKERS` dict for parametrising over both document kinds.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import (
    NO_SYMMETRY,
    PatternLattice,
    Point,
    Rect,
    Size,
    Symmetry,
    mirror_fold,
    snap_line_end,
    symmetry_copies,
)
from daubed.core.gradient import (
    REPEAT_NONE,
    REPEAT_WRAPPED,
    SHAPE_CONICAL,
    SHAPE_LINEAR,
    SHAPE_RADIAL,
    apply_repeat,
    lerp_rgba,
    parameter_field,
)
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.stamp import stipple_mask
from daubed.tools.base import MOD_CONSTRAIN, MOD_SECONDARY, ToolContext
from daubed.tools.gradient import (
    ALPHA_MODE_NO_TRANSPARENT_INDEX,
    MODE_ALPHA,
    MODE_COLOUR,
    MODE_OPTION,
    REPEAT_OPTION,
    SHAPE_OPTION,
    GradientTool,
)
from tests.test_tools import (
    MIRROR_SIZES,
    SYMMETRIES,
    make_symmetric_doc,
    mirror_faults,
    near_half,
)
from tests.test_tools import context_for as tools_context_for

SIZE = Size(16, 12)

#: Index 0 is deliberately left unused by any paint value, so a fixture that
#: accidentally painted index 0 (the classic "blank layer" blind spot: a
#: `np.zeros` layer is accidentally correct if the transparent index also
#: happens to be 0) would be caught rather than passing by luck.
BACKGROUND = 1
START_IDX = 2
END_IDX = 3
#: Six indices whose grey level sits strictly between the two endpoint
#: colours in RGB. Control A's fixture requirement: without these, a
#: `nearest_indices`-over-interpolated-RGB revert would still land on only
#: the two endpoint indices and the control would stay green while proving
#: nothing.
BETWEEN_INDICES = (4, 5, 6, 7, 8, 9)
TRANSPARENT_IDX = 10

START_COLOR = (0, 0, 0, 255)
END_COLOR = (255, 255, 255, 255)
BACKGROUND_COLOR = (120, 40, 160, 255)


def make_palette() -> Palette:
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[0] = (5, 5, 5, 255)
    entries[BACKGROUND] = (90, 200, 40, 255)
    entries[START_IDX] = START_COLOR
    entries[END_IDX] = END_COLOR
    for i, idx in enumerate(BETWEEN_INDICES):
        level = 32 * (i + 1)  # 32..192: strictly inside 0..255
        entries[idx] = (level, level, level, 255)
    entries[TRANSPARENT_IDX] = (77, 150, 200, 0)
    for i in range(11, 16):
        entries[i] = ((i * 13) % 250, (i * 7) % 250, (i * 5) % 250, 255)
    return Palette(entries=entries, trns_length=16)


def make_indexed_doc() -> Document:
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((SIZE.h, SIZE.w), BACKGROUND, dtype=np.uint8))],
        palette=make_palette(),
    )


def make_rgba_doc() -> Document:
    return Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=np.full((SIZE.h, SIZE.w, 4), BACKGROUND_COLOR, dtype=np.uint8))
        ],
    )


DOC_MAKERS = {"indexed": make_indexed_doc, "rgba": make_rgba_doc}


class Recorder:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


class HandlesRecorder:
    """Stands in for the canvas's handle-chrome callback, `test_line_tool.py`'s
    own idiom."""

    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, handles) -> None:
        self.calls.append(handles)

    @property
    def last(self):
        return self.calls[-1] if self.calls else None


def context_for(doc: Document):
    recorder = Recorder()
    handles = HandlesRecorder()
    ctx = ToolContext(
        document=doc,
        invalidate=recorder,
        show_handles=handles,
        palette_index=START_IDX,
        primary_color=START_COLOR,
        secondary_index=END_IDX,
        secondary_color=END_COLOR,
    )
    return ctx, recorder, handles


def drag(tool: GradientTool, ctx: ToolContext, x0, y0, x1, y1, modifiers=0) -> None:
    """Press, move and release a plain (non-secondary) gradient drag."""
    tool.on_press(ctx, x0, y0, modifiers)
    tool.on_move(ctx, x1, y1, modifiers)
    tool.on_release(ctx, x1, y1, modifiers)


# ----------------------------------------------------------------------
# The fixtures are not hollow
# ----------------------------------------------------------------------


def test_the_fixtures_are_not_hollow():
    palette = make_palette()
    for idx in (START_IDX, END_IDX):
        assert not np.array_equal(palette.entries[idx], palette.entries[BACKGROUND])
        assert not np.array_equal(palette.entries[idx], palette.entries[0])
        assert not np.array_equal(palette.entries[idx], palette.entries[TRANSPARENT_IDX])
    assert not np.array_equal(palette.entries[START_IDX], palette.entries[END_IDX])
    assert palette.entries[TRANSPARENT_IDX, 3] == 0
    assert palette.transparent_index == TRANSPARENT_IDX
    for idx in BETWEEN_INDICES:
        level = int(palette.entries[idx, 0])
        assert 0 < level < 255
    assert START_COLOR != BACKGROUND_COLOR
    assert END_COLOR != BACKGROUND_COLOR
    assert START_COLOR != END_COLOR


# ----------------------------------------------------------------------
# Control A: indexed stipples between exactly two indices.
# ----------------------------------------------------------------------


def test_control_a_indexed_stipples_between_exactly_two_indices_and_reproduces():
    doc = make_indexed_doc()
    ctx, _, _ = context_for(doc)
    GradientTool_ = GradientTool()
    drag(GradientTool_, ctx, 0, 0, SIZE.w - 1, 0)

    pixels = doc.layers[0].pixels
    used = set(int(v) for v in np.unique(pixels))
    assert used == {START_IDX, END_IDX}, used

    # Proportions track t: the right half is closer to the end point, so it
    # carries a higher share of END_IDX than the left half.
    left_share = float((pixels[:, : SIZE.w // 2] == END_IDX).mean())
    right_share = float((pixels[:, SIZE.w // 2 :] == END_IDX).mean())
    assert right_share > left_share

    # Bit-identical when the same gradient is drawn twice.
    doc2 = make_indexed_doc()
    ctx2, _, _ = context_for(doc2)
    drag(GradientTool(), ctx2, 0, 0, SIZE.w - 1, 0)
    np.testing.assert_array_equal(pixels, doc2.layers[0].pixels)


# ----------------------------------------------------------------------
# Control B: the stipple is document-anchored, not region-anchored.
# ----------------------------------------------------------------------


def test_control_b_stipple_is_document_anchored_not_region_anchored():
    # A selection whose origin is not a multiple of 8, per the control's own
    # gotcha: at (0, 0) the region-anchored and document-anchored phases
    # would coincide and the control would stay green under the revert.
    sel_rect = Rect(3, 5, 10, 6)

    doc_full = make_indexed_doc()
    ctx_full, _, _ = context_for(doc_full)
    drag(GradientTool(), ctx_full, 0, 0, SIZE.w - 1, SIZE.h - 1)

    doc_sel = make_indexed_doc()
    doc_sel.selection = Selection.from_rect(sel_rect)
    ctx_sel, _, _ = context_for(doc_sel)
    drag(GradientTool(), ctx_sel, 0, 0, SIZE.w - 1, SIZE.h - 1)

    np.testing.assert_array_equal(
        doc_sel.layers[0].pixels[sel_rect.slices()],
        doc_full.layers[0].pixels[sel_rect.slices()],
    )


# ----------------------------------------------------------------------
# Control C: undo is exact.
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_control_c_undo_restores_the_region_bit_exactly(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)

    tool = GradientTool()
    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    assert not np.array_equal(doc.layers[0].pixels, before)  # the fixture actually changed
    assert not doc.history.can_undo  # live, not yet committed

    tool.commit(ctx)
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Gradient"

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Control D: the selection binds, on a genuinely ragged mask.
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_control_d_a_ragged_selection_writes_nothing_outside_it(kind):
    doc = DOC_MAKERS[kind]()
    bounds = Rect(2, 2, 8, 8)
    # A ragged (triangular) mask, not a rectangle: the control's own gotcha
    # says a rectangular selection stays green under the "clip on bounds"
    # revert, so this shape has to genuinely differ from its own bounding box.
    ragged = np.zeros((8, 8), dtype=bool)
    for row in range(8):
        ragged[row, : row + 1] = True
    assert not ragged.all()  # confirms the mask is not just its own bounds
    doc.selection = Selection.from_mask(bounds, ragged)
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)

    drag(GradientTool(), ctx, 0, 0, SIZE.w - 1, SIZE.h - 1)

    full_mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    full_mask[bounds.slices()] = ragged
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[~full_mask], before[~full_mask])
    # And something inside the ragged mask actually changed, so this is not
    # a vacuously true check.
    assert not np.array_equal(pixels[full_mask], before[full_mask])


def test_an_indexed_save_after_a_gradient_keeps_the_palette_and_the_untouched_holes(
    tmp_path,
):
    """Read back by Pillow, not by this project's own loader: `PLTE` and `tRNS`
    come back as they went in, and transparent-index pixels the ragged
    selection left out of the gradient are still that index."""
    from PIL import Image

    from daubed.io import png_doc

    doc = make_indexed_doc()
    bounds = Rect(2, 2, 8, 8)
    ragged = np.tril(np.ones((8, 8), dtype=bool))
    doc.layers[0].pixels[bounds.slices()][~ragged] = TRANSPARENT_IDX
    doc.selection = Selection.from_mask(bounds, ragged)
    before = doc.layers[0].pixels.copy()
    entries = doc.palette.entries.copy()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    drag(tool, ctx, 0, 0, SIZE.w - 1, SIZE.h - 1)
    tool.commit(ctx)

    path = tmp_path / "after.png"
    png_doc.save(doc, path)
    with Image.open(path) as image:
        assert image.mode == "P"
        indices = np.array(image)
    # The chunks are walked by hand: Pillow folds a one-zero `tRNS` into an int.
    data, pos, chunks = path.read_bytes(), 8, {}
    while pos < len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        chunks.setdefault(data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length])
        pos += 12 + length
    palette = np.frombuffer(chunks[b"PLTE"], dtype=np.uint8).reshape(-1, 3)
    alphas = np.frombuffer(chunks[b"tRNS"], dtype=np.uint8)

    np.testing.assert_array_equal(palette, entries[:, :3])
    np.testing.assert_array_equal(alphas, entries[: len(alphas), 3])
    assert len(alphas) == doc.palette.trns_length
    outside = np.ones((SIZE.h, SIZE.w), dtype=bool)
    outside[bounds.slices()] = ~ragged
    np.testing.assert_array_equal(indices[outside], before[outside])
    holes = before == TRANSPARENT_IDX
    assert holes.sum() == (~ragged).sum()
    assert (indices[holes] == TRANSPARENT_IDX).all()
    assert set(np.unique(indices[~outside]).tolist()) <= {START_IDX, END_IDX}


# ----------------------------------------------------------------------
# Control E: alpha mode.
# ----------------------------------------------------------------------


def test_control_e_alpha_mode_truecolour_changes_channel_3_only():
    doc = make_rgba_doc()
    doc.layers[0].pixels[: SIZE.h // 2, :] = (10, 20, 30, 255)
    doc.layers[0].pixels[SIZE.h // 2 :, :] = (200, 210, 220, 180)
    original_rgb = doc.layers[0].pixels[:, :, :3].copy()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    tool.set_option(MODE_OPTION, MODE_ALPHA)

    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)

    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[:, :, :3], original_rgb)
    # t == 0 at the start column: alpha is unchanged there.
    np.testing.assert_array_equal(pixels[: SIZE.h // 2, 0, 3], np.full(SIZE.h // 2, 255))
    np.testing.assert_array_equal(
        pixels[SIZE.h // 2 :, 0, 3], np.full(SIZE.h - SIZE.h // 2, 180)
    )
    # t == 1 at the end column: alpha dissolves fully to zero regardless of
    # what it started at.
    np.testing.assert_array_equal(pixels[:, SIZE.w - 1, 3], np.zeros(SIZE.h))


def test_control_e_alpha_mode_indexed_stipples_existing_index_and_transparent():
    doc = make_indexed_doc()
    left_idx, right_idx = 5, 9
    doc.layers[0].pixels[:, : SIZE.w // 2] = left_idx
    doc.layers[0].pixels[:, SIZE.w // 2 :] = right_idx
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    tool.set_option(MODE_OPTION, MODE_ALPHA)

    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)

    pixels = doc.layers[0].pixels
    # t == 0 at the start column: every pixel keeps its own existing index.
    assert set(int(v) for v in np.unique(pixels[:, 0])) == {left_idx}
    # t == 1 at the end column: every pixel dissolves to the transparent index.
    assert set(int(v) for v in np.unique(pixels[:, SIZE.w - 1])) == {TRANSPARENT_IDX}
    used = set(int(v) for v in np.unique(pixels))
    assert used <= {left_idx, right_idx, TRANSPARENT_IDX}


def test_control_e_option_state_disables_alpha_with_no_transparent_index():
    entries = make_palette().entries.copy()
    entries[TRANSPARENT_IDX, 3] = 255  # no index in this palette is transparent now
    palette_no_clear = Palette(entries=entries, trns_length=16)
    assert palette_no_clear.transparent_index is None
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((SIZE.h, SIZE.w), BACKGROUND, dtype=np.uint8))],
        palette=palette_no_clear,
    )
    tool = GradientTool()
    tool.set_option(MODE_OPTION, MODE_ALPHA)

    state = tool.option_state(MODE_OPTION, doc)
    assert state.enabled is False
    assert state.value == MODE_COLOUR
    assert state.reason == ALPHA_MODE_NO_TRANSPARENT_INDEX

    # And the paint path itself falls back to colour mode rather than
    # crashing on a None transparent index, the same "must not silently
    # rewrite a stored preference, but must not use it either" shape
    # `BrushTool.effective_edge` follows.
    ctx, _, _ = context_for(doc)
    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    pixels = doc.layers[0].pixels
    used = set(int(v) for v in np.unique(pixels))
    assert used == {START_IDX, END_IDX}


# ----------------------------------------------------------------------
# Control F: the live constraint, and the no-op guard.
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "pressed, released, snapped",
    [(MOD_CONSTRAIN, 0, False), (0, MOD_CONSTRAIN, True)],
    ids=["let-go-mid-drag", "pressed-mid-drag"],
)
def test_control_f_the_release_decides_the_snap(pressed, released, snapped):
    doc = make_rgba_doc()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()

    tool.on_press(ctx, 0, 0, pressed)
    tool.on_move(ctx, 10, 3, pressed)
    tool.on_release(ctx, 10, 3, released)

    expected_end = snap_line_end((0, 0), 10, 3) if snapped else (10, 3)
    assert snap_line_end((0, 0), 10, 3) != (10, 3), "the drag must discriminate"

    doc_expected = make_rgba_doc()
    ctx_expected, _, _ = context_for(doc_expected)
    drag(GradientTool(), ctx_expected, 0, 0, *expected_end)

    np.testing.assert_array_equal(doc.layers[0].pixels, doc_expected.layers[0].pixels)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_right_drag_swaps_which_end_is_primary_and_which_is_secondary(kind):
    """A plain drag starts in the primary and ends in the secondary; the
    secondary button trades the two ends, still reading both values."""
    starts = {}
    for secondary in (False, True):
        doc = DOC_MAKERS[kind]()
        ctx, _, _ = context_for(doc)
        tool = GradientTool()
        drag(tool, ctx, 0, 0, SIZE.w - 1, 0, MOD_SECONDARY if secondary else 0)
        tool.commit(ctx)
        pixels = doc.layers[0].pixels
        starts[secondary] = (pixels[:, 0].copy(), pixels[:, SIZE.w - 1].copy())

    if kind == "indexed":
        first, last = START_IDX, END_IDX
    else:
        first, last = np.array(START_COLOR), np.array(END_COLOR)
    assert (starts[False][0] == first).all() and (starts[False][1] == last).all()
    assert (starts[True][0] == last).all() and (starts[True][1] == first).all()


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_control_f_a_noop_gradient_over_a_region_already_holding_it_records_nothing_on_commit(
    kind,
):
    """The no-op guard now lives at `commit`, not at the paint-time recompute
    of a live gradient: going live re-touches and re-invalidates the layer regardless
    of whether the ramp changes anything, since `_recompute`'s restore-then-
    rewrite has no reason to special-case that. What must still hold is
    the original invariant: a gradient that changes nothing records no
    history item once it lands."""
    doc = DOC_MAKERS[kind]()
    ctx, recorder, handles = context_for(doc)
    if kind == "indexed":
        doc.layers[0].pixels[:] = START_IDX
        ctx.secondary_index = START_IDX  # start == end, so the ramp is uniform
    else:
        doc.layers[0].pixels[:] = START_COLOR
        ctx.secondary_color = START_COLOR
    before = doc.layers[0].pixels.copy()

    tool = GradientTool()
    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)

    tool.commit(ctx)

    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# Going-live ControlA: an option change recomputes a live gradient.
# ----------------------------------------------------------------------


def test_live_control_a_an_option_change_recomputes_a_live_gradient():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()

    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    assert tool.is_live
    after_linear = doc.layers[0].pixels.copy()
    assert not np.array_equal(after_linear, before)

    # Through the same path the options strip uses (`set_option`), with no
    # further pointer event.
    tool.set_option(SHAPE_OPTION, SHAPE_RADIAL)
    tool.options_changed(ctx)

    after_radial = doc.layers[0].pixels.copy()
    assert not np.array_equal(after_radial, after_linear)

    # The `original` capture is unchanged by any of this, so undo still
    # restores the pre-press state exactly.
    tool.commit(ctx)
    (item,) = doc.history.undo_items()
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_a_repeat_change_recomputes_a_live_gradient_past_its_end():
    """A drag across a third of the width leaves the rest at t > 1, which None
    clamps to the end colour and Wrapped starts over from the start colour."""
    doc = make_rgba_doc()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    drag(tool, ctx, 0, 0, SIZE.w // 3, 0)
    clamped = doc.layers[0].pixels.copy()
    assert (clamped[:, SIZE.w - 1] == END_COLOR).all()

    tool.set_option(REPEAT_OPTION, REPEAT_WRAPPED)
    tool.options_changed(ctx)

    wrapped = doc.layers[0].pixels
    assert not np.array_equal(wrapped[:, SIZE.w // 3 + 1 :], clamped[:, SIZE.w // 3 + 1 :])
    np.testing.assert_array_equal(wrapped[:, : SIZE.w // 3], clamped[:, : SIZE.w // 3])
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# Going-live ControlB: Escape restores exactly.
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_live_control_b_escape_restores_exactly(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _, handles = context_for(doc)
    tool = GradientTool()

    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    start, end = handles.last.points
    # Drag an endpoint after release, so the layer has been mutated in place
    # more than once by the time Escape lands. The tick throttle moved the recompute
    # to `on_tick`, so an explicit tick (mirroring what the canvas's tool
    # timer would fire during the held drag) is what actually repaints here.
    tool.on_press(ctx, *end)
    tool.on_move(ctx, end[0] - 2, end[1] + 1)
    tool.on_tick(ctx, end[0] - 2, end[1] + 1, 0)
    tool.on_release(ctx, end[0] - 2, end[1] + 1)
    assert not np.array_equal(doc.layers[0].pixels, before)  # genuinely mutated

    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert not tool.is_live
    assert handles.last is None


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_gradient_whose_layer_is_refused_after_release_restores_it(how):
    """The live ramp is already in the layer, so a refused Finish has to put
    `original` back as Escape does, not leave it there unrecorded. Set directly
    rather than by command, so the history holds only the tool's."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, handles = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = GradientTool()
    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    assert not np.array_equal(doc.layers[0].pixels, before)  # genuinely mutated
    assert messages == [], "an accepted press says nothing"

    if how == "locked":
        doc.layers[0].locked = True
    else:
        doc.layers[0].visible = False
    tool.commit(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()
    assert not tool.is_live
    assert handles.last is None
    assert messages == [f"Not applied: {doc.layers[0].name} is {how}."]


def refuse(layer: Layer, how: str) -> None:
    if how == "locked":
        layer.locked = True
    else:
        layer.visible = False


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_an_option_change_on_a_refused_layer_leaves_its_pixels_alone(how):
    """The live recompute is a write into the latched layer, so it must not run
    once that layer is locked or hidden; the change says why instead."""
    doc = make_indexed_doc()
    ctx, _, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = GradientTool()
    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    live = doc.layers[0].pixels.copy()

    refuse(doc.layers[0], how)
    tool.set_option(SHAPE_OPTION, SHAPE_RADIAL)
    tool.options_changed(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, live)
    assert messages == [f"{doc.layers[0].name} is {how}."]


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_an_endpoint_press_on_a_refused_layer_starts_no_drag(how):
    doc = make_indexed_doc()
    ctx, _, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = GradientTool()
    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    live = doc.layers[0].pixels.copy()

    refuse(doc.layers[0], how)
    tool.on_press(ctx, SIZE.w - 1, 0)  # on the end handle
    tool.on_move(ctx, 5, SIZE.h - 1)
    tool.on_release(ctx, 5, SIZE.h - 1)

    assert (tool._start, tool._end) == ((0, 0), (SIZE.w - 1, 0))
    np.testing.assert_array_equal(doc.layers[0].pixels, live)
    assert messages == [f"{doc.layers[0].name} is {how}."]


@pytest.mark.parametrize("how", ["locked", "hidden"])
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_change_made_while_refused_is_what_lands_once_the_layer_is_back(kind, how):
    """Lock, change Shape, unlock, Enter: the commit lands the shape now
    chosen, not the linear ramp left in the layer when the lock arrived."""
    doc = DOC_MAKERS[kind]()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    drag(tool, ctx, 2, 3, SIZE.w - 3, SIZE.h - 2)

    refuse(doc.layers[0], how)
    tool.set_option(SHAPE_OPTION, SHAPE_RADIAL)
    tool.options_changed(ctx)
    doc.layers[0].locked = False
    doc.layers[0].visible = True
    tool.commit(ctx)

    expected = DOC_MAKERS[kind]()
    expected_ctx, _, _ = context_for(expected)
    reference = GradientTool()
    reference.set_option(SHAPE_OPTION, SHAPE_RADIAL)
    drag(reference, expected_ctx, 2, 3, SIZE.w - 3, SIZE.h - 2)
    reference.commit(expected_ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, expected.layers[0].pixels)
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_layer_refused_before_the_first_release_is_never_painted(how):
    """The handles still come up so the gradient is visibly live, and Escape
    leaves the layer as it was."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, handles = context_for(doc)
    tool = GradientTool()

    tool.on_press(ctx, 0, 0)
    refuse(doc.layers[0], how)
    tool.on_release(ctx, SIZE.w - 1, 0)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert handles.last is not None
    assert tool.is_live is True

    tool.on_cancel(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_press_on_a_refused_layer_says_why_and_lands_nothing(how):
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    if how == "locked":
        doc.layers[0].locked = True
    else:
        doc.layers[0].visible = False
    ctx, _, handles = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = GradientTool()

    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    tool.commit(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert not tool.is_live
    assert messages == [f"{doc.layers[0].name} is {how}."]


# ----------------------------------------------------------------------
# Going-live ControlC: one Ctrl+Z, one undo.
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_live_control_c_step_back_discards_live_content_without_popping_history(kind):
    """Mirrors `CanvasWidget.step_back_or_cancel`: `tool.undo_step(ctx)` is
    tried first (no override here, so it declines), and only then does
    `tool.discard_for_step_back(ctx)` run (no override here either, so its
    default is `on_cancel`). Verified by reading
    `CanvasWidget.step_back_or_cancel`/`cancel_stroke` directly (see the
    implementing session's report): that is exactly the call chain, so this
    test drives the same two tool-level calls a real step-back would rather
    than needing a `CanvasWidget`."""
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _, handles = context_for(doc)
    tool = GradientTool()

    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    assert tool.is_live
    assert not doc.history.can_undo  # holding content, but nothing recorded yet

    assert tool.undo_step(ctx) is False
    tool.discard_for_step_back(ctx)

    assert not tool.is_live
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo  # the step-back popped no history item
    assert handles.last is None

    # After a fresh gradient commits, `is_live` is False and a further
    # step-back pops exactly the gradient's own item and nothing else.
    tool2 = GradientTool()
    drag(tool2, ctx, 0, 0, SIZE.w - 1, 0)
    tool2.commit(ctx)
    assert not tool2.is_live
    assert len(doc.history.undo_items()) == 1

    assert tool2.undo_step(ctx) is False  # nothing left in the tool to step back
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# Going-live ControlD: handles are chrome, not pixels.
# ----------------------------------------------------------------------


def test_live_control_d_handles_are_chrome_not_pixels():
    doc = make_indexed_doc()
    ctx, _, handles = context_for(doc)
    tool = GradientTool()

    tool.on_press(ctx, 0, 0)
    assert handles.last is None  # nothing shown until the pointer moves
    tool.on_move(ctx, SIZE.w - 1, 0)
    # The initial drag's line follows the pointer as chrome, before any tick.
    assert handles.last.points == ((0, 0), (SIZE.w - 1, 0))

    tool.on_release(ctx, SIZE.w - 1, 0)
    assert handles.last is not None
    assert handles.last.points == (tool._start, tool._end)
    assert handles.last.leashes == ((tool._start, tool._end),)
    # The layer holds only the two endpoint indices the gradient painted: no
    # handle geometry leaked into it.
    used = set(int(v) for v in np.unique(doc.layers[0].pixels))
    assert used <= {START_IDX, END_IDX}

    # Dragging an endpoint keeps updating the chrome, still with no pixel
    # values outside the two endpoints.
    start, end = handles.last.points
    tool.on_press(ctx, *start)
    tool.on_move(ctx, start[0] + 1, start[1])
    assert handles.last.points[0] == (start[0] + 1, start[1])
    used = set(int(v) for v in np.unique(doc.layers[0].pixels))
    assert used <= {START_IDX, END_IDX}

    tool.on_release(ctx, start[0] + 1, start[1])
    tool.commit(ctx)
    assert handles.last is None  # cleared on commit

    doc2 = make_indexed_doc()
    ctx2, _, handles2 = context_for(doc2)
    tool2 = GradientTool()
    drag(tool2, ctx2, 0, 0, SIZE.w - 1, 0)
    assert handles2.last is not None
    tool2.on_cancel(ctx2)
    assert handles2.last is None  # cleared on cancel too


# ----------------------------------------------------------------------
# Going-live ControlE: commit's own no-op-and-idempotency contract.
# ----------------------------------------------------------------------


def test_live_control_e_commit_is_a_noop_with_nothing_outstanding():
    doc = make_rgba_doc()
    ctx, _, handles = context_for(doc)
    tool = GradientTool()

    tool.commit(ctx)  # `base.py:478-486` requires this to be safe

    assert not doc.history.can_undo
    assert handles.calls == []


def test_live_control_e_a_tool_switch_enter_or_deselect_each_land_it_exactly_once():
    """A tool switch, `Enter` and a Deselect all reach the tool through the
    same `CanvasWidget.commit_tool` -> `tool.commit(ctx)` call, whichever
    fires first; a second one landing on an already-committed tool (the
    other two triggers firing on the same keypress, or a user pressing Enter
    twice) must not record a second item."""
    doc = make_rgba_doc()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()

    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    tool.commit(ctx)
    assert len(doc.history.undo_items()) == 1

    tool.commit(ctx)
    assert len(doc.history.undo_items()) == 1


# ----------------------------------------------------------------------
# The tick throttle. Not one of the lettered controls above (the throttle
# is a measurement's fallback, applied here after those were
# written); the control this addition earns is that the expensive
# repaint only happens from `on_tick`, never from `on_move` alone.
# ----------------------------------------------------------------------


def test_tick_throttle_on_move_alone_does_not_write_pixels_only_on_tick_does():
    doc = make_rgba_doc()
    ctx, _, handles = context_for(doc)
    tool = GradientTool()

    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    after_initial = doc.layers[0].pixels.copy()

    start, end = handles.last.points
    tool.on_press(ctx, *end)
    tool.on_move(ctx, end[0] - 2, end[1] + 1, 0)

    # `on_move` alone: the layer stays exactly at the last ticked/committed
    # state, even though the handle has moved.
    np.testing.assert_array_equal(doc.layers[0].pixels, after_initial)
    assert handles.last.points[1] == (end[0] - 2, end[1] + 1)

    tool.on_tick(ctx, end[0] - 2, end[1] + 1, 0)
    assert not np.array_equal(doc.layers[0].pixels, after_initial)
    after_tick = doc.layers[0].pixels.copy()

    tool.on_release(ctx, end[0] - 2, end[1] + 1)

    # Between drags (no drag in progress), a tick is a no-op: matches the
    # canvas's own tool-timer guard, and covers the case even though the
    # timer only actually runs while a button is held.
    tool.on_tick(ctx, end[0] - 2, end[1] + 1, 0)
    np.testing.assert_array_equal(doc.layers[0].pixels, after_tick)


def test_a_drag_shorter_than_one_tick_still_lands_at_release():
    """A drag shorter than `tick_interval_ms` gets zero `on_tick` calls: the
    layer must still repaint at release, or a fast drag-then-commit would
    silently land the pre-drag pixels while the handles already show the new
    position. Verified by comparing a no-tick drag's committed result against
    a ticked drag's, ending at the same endpoint: they must agree exactly."""

    def drag_to_and_commit(*, tick: bool) -> np.ndarray:
        doc = make_rgba_doc()
        ctx, _, handles = context_for(doc)
        tool = GradientTool()
        drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
        _, end = handles.last.points
        target = (end[0] - 2, end[1] + 1)
        tool.on_press(ctx, *end)
        tool.on_move(ctx, *target, 0)
        if tick:
            tool.on_tick(ctx, *target, 0)
        tool.on_release(ctx, *target)
        tool.commit(ctx)
        return doc.layers[0].pixels.copy()

    fast = drag_to_and_commit(tick=False)
    ticked = drag_to_and_commit(tick=True)
    np.testing.assert_array_equal(fast, ticked)


# ----------------------------------------------------------------------
# The initial drag paints on the tick too, so the gradient follows the
# pointer from the press rather than appearing at the first release.
# ----------------------------------------------------------------------


def released_at(kind: str, x0, y0, x1, y1, modifiers=0) -> tuple[np.ndarray, Document]:
    """The layer a plain, unticked drag leaves at its release, and its doc."""
    doc = DOC_MAKERS[kind]()
    ctx, _, _ = context_for(doc)
    drag(GradientTool(), ctx, x0, y0, x1, y1, modifiers)
    return doc.layers[0].pixels.copy(), doc


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_the_initial_drag_paints_on_the_tick_what_its_release_would_land(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()

    tool.on_press(ctx, 1, 2)
    tool.on_move(ctx, SIZE.w - 2, SIZE.h - 3)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)  # on_move alone: chrome only

    tool.on_tick(ctx, SIZE.w - 2, SIZE.h - 3, 0)
    expected, _ = released_at(kind, 1, 2, SIZE.w - 2, SIZE.h - 3)
    assert not np.array_equal(expected, before)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert not doc.history.can_undo  # painted, not yet recorded

    # A second leg of the same drag follows the pointer again.
    tool.on_move(ctx, 3, SIZE.h - 1)
    tool.on_tick(ctx, 3, SIZE.h - 1, 0)
    expected, _ = released_at(kind, 1, 2, 3, SIZE.h - 1)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_ticked_initial_drag_commits_exactly_what_an_unticked_one_does(kind):
    """The commit and its one history item are unchanged by the ticks: same
    pixels, same single item, and its undo restores the pre-press layer."""
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 0, 0)
    for x, y in ((4, 9), (SIZE.w - 1, 2), (SIZE.w - 3, SIZE.h - 1)):
        tool.on_move(ctx, x, y)
        tool.on_tick(ctx, x, y, 0)
    tool.on_release(ctx, SIZE.w - 3, SIZE.h - 1)
    tool.commit(ctx)

    reference = DOC_MAKERS[kind]()
    ref_ctx, _, _ = context_for(reference)
    ref_tool = GradientTool()
    drag(ref_tool, ref_ctx, 0, 0, SIZE.w - 3, SIZE.h - 1)
    ref_tool.commit(ref_ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, reference.layers[0].pixels)
    assert [i.description for i in doc.history.undo_items()] == ["Gradient"]
    assert [i.description for i in reference.history.undo_items()] == ["Gradient"]
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_an_initial_drag_moved_on_after_its_last_tick_lands_at_the_release(kind):
    """The first drag's twin of the shorter-than-one-tick case: a tick at one
    point, then a move with no tick before the release, must still land the
    release point, not the last tick's."""
    doc = DOC_MAKERS[kind]()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, SIZE.w - 1, 0)
    tool.on_tick(ctx, SIZE.w - 1, 0, 0)
    tool.on_move(ctx, 4, SIZE.h - 1)
    tool.on_release(ctx, 4, SIZE.h - 1)
    tool.commit(ctx)

    reference = DOC_MAKERS[kind]()
    ref_ctx, _, _ = context_for(reference)
    ref_tool = GradientTool()
    drag(ref_tool, ref_ctx, 0, 0, 4, SIZE.h - 1)
    ref_tool.commit(ref_ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, reference.layers[0].pixels)
    assert len(doc.history.undo_items()) == 1


def test_a_constrained_initial_drag_paints_the_snapped_line_on_the_tick():
    """The key pressed with the pointer still snaps the handles at once, and
    the next tick paints that."""
    doc = make_rgba_doc()
    ctx, _, handles = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 0, 0, 0)
    tool.on_move(ctx, 10, 3, 0)
    assert handles.last.points == ((0, 0), (10, 3))
    tool.on_modifiers_changed(ctx, 10, 3, MOD_CONSTRAIN)
    snapped = snap_line_end((0, 0), 10, 3)
    assert snapped != (10, 3)
    assert handles.last.points == ((0, 0), snapped)

    tool.on_tick(ctx, 10, 3, MOD_CONSTRAIN)
    expected, _ = released_at("rgba", 0, 0, *snapped)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_the_constrain_key_snaps_and_unsnaps_an_endpoint_drag_with_the_pointer_still():
    """Read live on an endpoint drag too, anchored on the other end."""
    doc = make_rgba_doc()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    tool.on_press(ctx, SIZE.w - 1, 0)  # on the end handle
    tool.on_move(ctx, 10, 3, 0)
    assert tool._end == (10, 3)

    tool.on_modifiers_changed(ctx, 10, 3, MOD_CONSTRAIN)
    snapped = snap_line_end((0, 0), 10, 3)
    assert snapped != (10, 3)
    assert tool._end == snapped
    tool.on_modifiers_changed(ctx, 10, 3, 0)
    assert tool._end == (10, 3)
    tool.on_release(ctx, 10, 3, 0)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_escape_mid_initial_drag_restores_the_ticked_pixels_and_records_nothing(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _, handles = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, SIZE.w - 1, SIZE.h - 1)
    tool.on_tick(ctx, SIZE.w - 1, SIZE.h - 1, 0)
    assert not np.array_equal(doc.layers[0].pixels, before)  # genuinely mutated

    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert not tool.is_live
    assert handles.last is None
    # The release the canvas still delivers afterwards lands nothing either.
    tool.on_release(ctx, SIZE.w - 1, SIZE.h - 1)
    tool.commit(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_refused_commit_mid_initial_drag_restores_the_ticked_pixels(how):
    """Enter mid-drag on a layer locked since the tick: discarded like Escape,
    so the ticked ramp is not left in the layer unrecorded."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, SIZE.w - 1, 0)
    tool.on_tick(ctx, SIZE.w - 1, 0, 0)
    assert not np.array_equal(doc.layers[0].pixels, before)

    refuse(doc.layers[0], how)
    tool.commit(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()
    assert not tool.is_live


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_press_held_still_paints_nothing_and_released_in_place_lands_as_before(kind):
    """No flood of the start colour while the pointer has not moved, and no
    repaint at all: a held press costs no recompute. Released in place it
    still lands the zero-length gradient, the start colour throughout."""
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, recorder, handles = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 5, 5)
    for _ in range(3):
        tool.on_tick(ctx, 5, 5, 0)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert recorder.calls == []
    assert handles.calls == []

    tool.on_release(ctx, 5, 5)
    tool.commit(ctx)
    start = START_IDX if kind == "indexed" else np.array(START_COLOR)
    assert (doc.layers[0].pixels == start).all()
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_moving_back_to_the_press_point_mid_drag_shows_the_zero_length_gradient(kind):
    """Zero length mid-drag paints what a release there would land, never
    anything else, and the drag carries on normally from it."""
    doc = DOC_MAKERS[kind]()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 5, 5)
    tool.on_move(ctx, SIZE.w - 1, 5)
    tool.on_tick(ctx, SIZE.w - 1, 5, 0)
    tool.on_move(ctx, 5, 5)
    tool.on_tick(ctx, 5, 5, 0)

    in_place, _ = released_at(kind, 5, 5, 5, 5)
    np.testing.assert_array_equal(doc.layers[0].pixels, in_place)

    tool.on_move(ctx, 0, SIZE.h - 1)
    tool.on_tick(ctx, 0, SIZE.h - 1, 0)
    tool.on_release(ctx, 0, SIZE.h - 1)
    expected, _ = released_at(kind, 5, 5, 0, SIZE.h - 1)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_a_tick_repeating_the_endpoints_already_shown_repaints_nothing():
    """The throttle's other half: a held-still pointer mid-drag does not pay
    a full recompute on every tick, initial drag or endpoint drag alike."""
    doc = make_rgba_doc()
    ctx, recorder, _ = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, SIZE.w - 1, 0)
    tool.on_tick(ctx, SIZE.w - 1, 0, 0)
    assert len(recorder.calls) == 1
    tool.on_tick(ctx, SIZE.w - 1, 0, 0)
    tool.on_tick(ctx, SIZE.w - 1, 0, 0)
    assert len(recorder.calls) == 1

    tool.on_release(ctx, SIZE.w - 1, 0)  # eager, so one more
    tool.on_press(ctx, SIZE.w - 1, 0)  # grabs the end handle
    tool.on_tick(ctx, SIZE.w - 1, 0, 0)
    assert len(recorder.calls) == 2
    tool.on_move(ctx, SIZE.w - 4, 2)
    tool.on_tick(ctx, SIZE.w - 4, 2, 0)
    tool.on_tick(ctx, SIZE.w - 4, 2, 0)
    assert len(recorder.calls) == 3
    tool.on_release(ctx, SIZE.w - 4, 2)


def test_an_option_change_mid_initial_drag_rerenders_what_is_showing():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _, _ = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 2, 3)
    tool.set_option(SHAPE_OPTION, SHAPE_RADIAL)
    tool.options_changed(ctx)  # nothing showing yet: the release will read it
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    tool.set_option(SHAPE_OPTION, SHAPE_LINEAR)
    tool.on_move(ctx, SIZE.w - 2, SIZE.h - 2)
    tool.on_tick(ctx, SIZE.w - 2, SIZE.h - 2, 0)

    tool.set_option(SHAPE_OPTION, SHAPE_RADIAL)
    tool.options_changed(ctx)

    reference = GradientTool()
    reference.set_option(SHAPE_OPTION, SHAPE_RADIAL)
    expected_doc = make_rgba_doc()
    drag(reference, context_for(expected_doc)[0], 2, 3, SIZE.w - 2, SIZE.h - 2)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected_doc.layers[0].pixels)


# ----------------------------------------------------------------------
# Mirror painting: the field folds toward the start's side
# ----------------------------------------------------------------------

MIRROR_SHAPES = (SHAPE_LINEAR, SHAPE_RADIAL)

#: Endpoints inside the near (top-left) quarter at either mirror size.
NEAR_START, NEAR_END = (1, 1), (3, 2)


def mirrored_point(point, size: Size, symmetry: Symmetry):
    """`point` reflected across each active centre line."""
    x, y = point
    return (
        size.w - 1 - x if symmetry.horizontal else x,
        size.h - 1 - y if symmetry.vertical else y,
    )


def far_half(size: Size, symmetry: Symmetry) -> tuple[slice, slice]:
    """The rows and columns past each active line, an odd extent's centre
    included (the fold maps it onto itself); all of an inactive axis."""
    rows = slice(size.h // 2, None) if symmetry.vertical else slice(None)
    columns = slice(size.w // 2, None) if symmetry.horizontal else slice(None)
    return rows, columns


def mirror_context(doc: Document, symmetry: Symmetry) -> ToolContext:
    ctx, _ = tools_context_for(doc)
    ctx.symmetry = symmetry
    ctx.scale = 32.0  # handles reach under a pixel, so each endpoint is its own
    return ctx


def live_gradient(kind, size, shape, symmetry, start, end):
    """A gradient on `test_tools`' symmetric document, released and live."""
    doc = make_symmetric_doc(kind, size)
    ctx = mirror_context(doc, symmetry)
    tool = GradientTool()
    tool.set_option(SHAPE_OPTION, shape)
    drag(tool, ctx, *start, *end)
    return doc, ctx, tool


def test_a_mirrored_gradient_folds_toward_the_start_and_lands_as_one_undo_item():
    """Linear and radial, both kinds and sizes, H, V and Both, reported
    together. Started on the near side the result is its own mirror and the
    near half is the unmirrored gradient; started on the far side it is its
    own mirror and, on truecolour, the far half is the unmirrored gradient
    byte for byte (an indexed far half re-dithers through the folded
    lookup). One undo clears it and one redo restores it. Revert the field
    fold: red. Revert the stipple's mirror lookup: the indexed cases go red."""
    failures = []
    for kind, size_name, shape, mirror, side in itertools.product(
        sorted(DOC_MAKERS), sorted(MIRROR_SIZES), MIRROR_SHAPES,
        sorted(SYMMETRIES), ("near", "far"),
    ):
        size, symmetry = MIRROR_SIZES[size_name], SYMMETRIES[mirror]
        start, end = NEAR_START, NEAR_END
        if side == "far":
            start, end = mirrored_point(start, size, symmetry), mirrored_point(end, size, symmetry)
        plain, _, _ = live_gradient(kind, size, shape, NO_SYMMETRY, start, end)
        alone = plain.layers[0].pixels

        doc, ctx, tool = live_gradient(kind, size, shape, symmetry, start, end)
        before = make_symmetric_doc(kind, size).layers[0].pixels
        tool.commit(ctx)
        result = doc.layers[0].pixels.copy()

        faults = mirror_faults(result, symmetry)
        if not mirror_faults(alone, symmetry):
            faults.append("the gradient alone is already symmetric: a hollow case")
        if side == "near":
            source = near_half(size, symmetry)
        else:
            source = far_half(size, symmetry) if kind == "rgba" else None
        if source is not None and not np.array_equal(result[source], alone[source]):
            faults.append(f"the {side} half differs from the gradient alone")
        if len(doc.history.undo_items()) != 1:
            faults.append(f"{len(doc.history.undo_items())} history items")
        doc.history.undo(doc)
        if not np.array_equal(doc.layers[0].pixels, before):
            faults.append("undo left something behind")
        doc.history.redo(doc)
        if not np.array_equal(doc.layers[0].pixels, result):
            faults.append("redo did not restore the whole gradient")
        if faults:
            case = f"{kind}/{size_name}/{shape}/{mirror}/{side}"
            failures.append(f"{case}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


def test_dragging_the_start_across_the_line_moves_the_source_side():
    """The side is re-derived at every recompute: dragging the start handle
    to its mirror image leaves the half now holding it showing its own,
    unmirrored ramp, and the whole still its own mirror."""
    failures = []
    for kind, size_name, mirror in itertools.product(
        sorted(DOC_MAKERS), sorted(MIRROR_SIZES), ("h", "both")
    ):
        size, symmetry = MIRROR_SIZES[size_name], SYMMETRIES[mirror]
        crossed = mirrored_point(NEAR_START, size, symmetry)
        doc, ctx, tool = live_gradient(
            kind, size, SHAPE_LINEAR, symmetry, NEAR_START, NEAR_END
        )
        tool.on_press(ctx, *NEAR_START)
        tool.on_move(ctx, *crossed)
        tool.on_release(ctx, *crossed)
        result = doc.layers[0].pixels.copy()
        plain, _, _ = live_gradient(kind, size, SHAPE_LINEAR, NO_SYMMETRY, crossed, NEAR_END)

        faults = mirror_faults(result, symmetry)
        source = far_half(size, symmetry)
        if kind == "rgba" and not np.array_equal(result[source], plain.layers[0].pixels[source]):
            faults.append("the half holding the start is not its own ramp")
        if faults:
            failures.append(f"{kind}/{size_name}/{mirror}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("hook", ["options_changed", "symmetry_changed"])
def test_a_live_gradient_follows_the_mirror_toggles_and_lands_what_it_last_showed(
    kind, hook
):
    """Read from each recompute's context, not latched at press: an option
    change or the toggle itself re-folds the live gradient to exactly what a
    fresh one under the new setting paints, and the commit lands that.
    Revert: latch the symmetry at press, or make `symmetry_changed` a no-op."""
    size = MIRROR_SIZES["even"]
    doc, ctx, tool = live_gradient(
        kind, size, SHAPE_RADIAL, NO_SYMMETRY, NEAR_START, NEAR_END
    )
    before = make_symmetric_doc(kind, size).layers[0].pixels
    for symmetry in (SYMMETRIES["h"], NO_SYMMETRY, SYMMETRIES["both"]):
        ctx.symmetry = symmetry
        getattr(tool, hook)(ctx)
        fresh, _, _ = live_gradient(kind, size, SHAPE_RADIAL, symmetry, NEAR_START, NEAR_END)
        np.testing.assert_array_equal(doc.layers[0].pixels, fresh.layers[0].pixels)
    shown = doc.layers[0].pixels.copy()

    tool.commit(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, shown)
    assert not mirror_faults(shown, SYMMETRIES["both"])
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Tiling: every pixel takes `t` in the domain holding the start
# ----------------------------------------------------------------------


def plain_doc(kind: str, size: Size) -> Document:
    """This file's palette and background at `size`."""
    if kind == "indexed":
        layer = Layer(pixels=np.full((size.h, size.w), BACKGROUND, dtype=np.uint8))
        return Document(size=size, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette())
    layer = Layer(pixels=np.full((size.h, size.w, 4), BACKGROUND_COLOR, dtype=np.uint8))
    return Document(size=size, kind=PixelKind.RGBA8, layers=[layer])


def tiled_gradient(kind, size, shape, symmetry, start, end, *, commit=True):
    """A gradient dragged on `plain_doc` under `symmetry`, committed."""
    doc = plain_doc(kind, size)
    ctx, _, _ = context_for(doc)
    ctx.symmetry = symmetry
    ctx.scale = 32.0
    tool = GradientTool()
    tool.set_option(SHAPE_OPTION, shape)
    drag(tool, ctx, *start, *end)
    if commit:
        tool.commit(ctx)
    return doc


def fold_reference(kind, size, shape, symmetry, start, end) -> np.ndarray:
    """The mirror-only gradient by the fold rule it was first built on, worked
    here from scratch: each mirrored axis folded toward the start's side
    (`far` only strictly past the line), and the indexed dither looked up
    through the mirror lattice."""
    region = Rect(0, 0, size.w, size.h)
    xs, ys = np.arange(size.w), np.arange(size.h)
    if symmetry.horizontal:
        xs = mirror_fold(xs, size.w, far=2 * start[0] > size.w - 1)
    if symmetry.vertical:
        ys = mirror_fold(ys, size.h, far=2 * start[1] > size.h - 1)
    t = parameter_field(shape, region, Point(*start), Point(*end), coords=(xs, ys))
    t = apply_repeat(t, REPEAT_NONE)
    if kind == "rgba":
        return lerp_rgba(START_COLOR, END_COLOR, t)
    pattern = PatternLattice.of(Symmetry(symmetry.horizontal, symmetry.vertical), size)
    return np.where(stipple_mask(t, 0, 0, pattern=pattern), END_IDX, START_IDX).astype(np.uint8)


#: Odd and even, so the centre column is a pixel on one and a pixel edge on
#: the other.
FOLD_SIZES = {"even": Size(16, 12), "odd": Size(15, 11)}
MIRRORS = {
    "h": Symmetry(horizontal=True),
    "v": Symmetry(vertical=True),
    "both": Symmetry(horizontal=True, vertical=True),
}


def fold_starts(size: Size):
    """A start on the near side, on the far side and on the centre column
    and row, each with an end three columns left and two rows down of it."""
    near, far, centre = (2, 2), (size.w - 3, size.h - 3), ((size.w - 1) // 2, (size.h - 1) // 2)
    return {
        side: (start, (start[0] - 3, start[1] + 2))
        for side, start in (("near", near), ("far", far), ("centre", centre))
    }


# Controls: evaluating at endpoints mapped to a fixed side instead of mapping
# the coordinates reddens conical from the far side; breaking the centre
# column's tie toward the reflection (`>=` in `_home_axis`) reddens the
# odd-size centre starts.
def test_a_mirror_only_gradient_is_the_fold_it_always_was():
    """Linear, radial and conical, a start on each side and on the centre,
    both kinds and sizes, H, V and Both, reported together: byte for byte
    the fold reference."""
    failures = []
    for kind, size_name, shape, mirror in itertools.product(
        sorted(DOC_MAKERS), sorted(FOLD_SIZES), (SHAPE_LINEAR, SHAPE_RADIAL, SHAPE_CONICAL),
        sorted(MIRRORS),
    ):
        size, symmetry = FOLD_SIZES[size_name], MIRRORS[mirror]
        for side, (start, end) in fold_starts(size).items():
            got = tiled_gradient(kind, size, shape, symmetry, start, end).layers[0].pixels
            want = fold_reference(kind, size, shape, symmetry, start, end)
            if not np.array_equal(got, want):
                failures.append(f"{kind}/{size_name}/{shape}/{mirror}/{side}")
    assert not failures, "\n".join(failures)


WRAP = Symmetry(tile_horizontal=True, tile_vertical=True)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_at_wrap_an_on_image_start_changes_nothing_and_lands_as_one_undo_item(kind):
    """Wrap with the start on the image is the plain gradient, one history
    item that undo clears and redo restores."""
    for shape in (SHAPE_LINEAR, SHAPE_RADIAL, SHAPE_CONICAL):
        plain = tiled_gradient(kind, SIZE, shape, NO_SYMMETRY, (3, 2), (12, 9))
        doc = tiled_gradient(kind, SIZE, shape, WRAP, (3, 2), (12, 9))
        result = doc.layers[0].pixels.copy()
        np.testing.assert_array_equal(result, plain.layers[0].pixels)
        assert len(doc.history.undo_items()) == 1
        doc.history.undo(doc)
        np.testing.assert_array_equal(doc.layers[0].pixels, plain_doc(kind, SIZE).layers[0].pixels)
        doc.history.redo(doc)
        np.testing.assert_array_equal(doc.layers[0].pixels, result)


# Control: `_recompute` passing the mirror flags alone paints the ramp from
# x = W + 3, a flat end colour: red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_start_on_the_tiling_ring_paints_as_if_started_where_it_wraps(kind):
    """With wrap, a gradient started at x = W + 3 is the plain one with both
    endpoints moved back by W."""
    w = SIZE.w
    ring = tiled_gradient(kind, SIZE, SHAPE_LINEAR, WRAP, (w + 3, 2), (w + 12, 9))
    plain = tiled_gradient(kind, SIZE, SHAPE_LINEAR, NO_SYMMETRY, (3, 2), (12, 9))
    np.testing.assert_array_equal(ring.layers[0].pixels, plain.layers[0].pixels)


def interval(px, py=None, shift=0, **mirror):
    return Symmetry(
        tile_horizontal=True,
        tile_vertical=py is not None,
        interval_horizontal=px,
        interval_vertical=py,
        shift=shift,
        **mirror,
    )


# Control: `_recompute` passing the mirror flags alone paints one ramp across
# the image, so no column repeats: red.
def test_at_interval_16_every_brick_holds_the_same_ramp():
    """Truecolour: at interval 16 on 64x16 every column equals the one 16 to
    its left; with interval 16 both ways and shift 8 on 64x32 the columns
    still repeat every 16 and the row band below is the one above shifted
    along by 8."""
    pixels = tiled_gradient(
        "rgba", Size(64, 16), SHAPE_LINEAR, interval(16), (3, 2), (12, 9)
    ).layers[0].pixels
    assert len(np.unique(pixels[:, :16].reshape(-1, 4), axis=0)) > 2, "a hollow ramp"
    np.testing.assert_array_equal(pixels[:, 16:], pixels[:, :-16])

    pixels = tiled_gradient(
        "rgba", Size(64, 32), SHAPE_RADIAL, interval(16, 16, shift=8), (5, 4), (12, 9)
    ).layers[0].pixels
    np.testing.assert_array_equal(pixels[:, 16:], pixels[:, :-16])
    np.testing.assert_array_equal(pixels[16:, 8:], pixels[:16, :-8])
    assert not np.array_equal(pixels[16:], pixels[:16]), "the shift moved nothing"


# Control: `_recompute` reading `ctx.symmetry` without `_uncounted` loses the
# shift with one axis counted, so the bands stack straight: red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_gradient_ignores_every_count_other_than_1(kind):
    """Interval 16 both ways with shift 8 on 64x32: a count on one axis or
    both paints what no count paints, brick stagger kept, and Copies across
    1 paints what the horizontal tile toggle off paints."""
    size, lattice = Size(64, 32), interval(16, 16, shift=8)

    def paint(symmetry):
        doc = tiled_gradient(kind, size, SHAPE_RADIAL, symmetry, (5, 4), (12, 9))
        return doc.layers[0].pixels

    want = paint(lattice)
    for across, down in ((3, None), (None, 3), (3, 2)):
        got = paint(replace(lattice, count_horizontal=across, count_vertical=down))
        np.testing.assert_array_equal(got, want, err_msg=str((across, down)))
    off = paint(replace(lattice, tile_horizontal=False))
    np.testing.assert_array_equal(paint(replace(lattice, count_horizontal=1)), off)
    assert not np.array_equal(off, want), "the premise: the toggle changes the ramp"


# Control: the dither looked up through the mirror flags alone (the plain
# matrix, period 8) breaks the period-12 repeat: red.
def test_an_indexed_gradient_at_interval_12_repeats_dither_included():
    """Indexed at interval 12 on 48x12: every column equals the one 12 to its
    left, stippled pixels and all, and the stipple is really there."""
    pixels = tiled_gradient(
        "indexed", Size(48, 12), SHAPE_LINEAR, interval(12), (1, 1), (10, 10)
    ).layers[0].pixels
    window = pixels[:, :12]
    assert (window == START_IDX).any() and (window == END_IDX).any()
    mixed_rows = [row for row in window if len(set(row.tolist())) > 1]
    assert mixed_rows, "no row mixes the two indices: a hollow dither"
    np.testing.assert_array_equal(pixels[:, 12:], pixels[:, :-12])


def copy_faults(pixels: np.ndarray, size: Size, symmetry: Symmetry) -> list[str]:
    """Each pixel whose copy (`symmetry_copies` at reach 0) lands on the image
    holding something else."""
    faults = []
    for y in range(size.h):
        for x in range(size.w):
            for copy in symmetry_copies(x, y, size, symmetry):
                if 0 <= copy.x < size.w and 0 <= copy.y < size.h:
                    if not np.array_equal(pixels[copy.y, copy.x], pixels[y, x]):
                        faults.append(f"({x}, {y}) -> ({copy.x}, {copy.y})")
    return faults


# Control: `home` built from the lexicographic lookup on the separable path
# sends column 3 to column 0, a jump beside the start: red.
def test_mirror_and_interval_ramp_continuously_through_the_start_and_agree_on_every_copy():
    """Mirror Horizontally at interval 6 on width 10, linear from x = 4 to
    x = 0: the start's bracket (columns 2 to 4, between the lines at 1.5 and
    4.5) is the plain ramp, one step per column, and every pixel holds what
    each of its copies holds."""
    size = Size(10, 4)
    symmetry = interval(6, horizontal=True)
    pixels = tiled_gradient("rgba", size, SHAPE_LINEAR, symmetry, (4, 1), (0, 1)).layers[0].pixels
    plain = tiled_gradient("rgba", size, SHAPE_LINEAR, NO_SYMMETRY, (4, 1), (0, 1)).layers[0].pixels
    np.testing.assert_array_equal(pixels[:, 2:5], plain[:, 2:5])
    assert len({tuple(plain[0, x]) for x in (2, 3, 4)}) == 3, "a hollow ramp"
    assert not copy_faults(pixels, size, symmetry)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_shift_and_mirror_agree_on_every_copy_and_repeat_every_eight(kind):
    """Mirror Horizontally, interval 16 by 8 with shift 4 on 64x16: every
    pixel holds what each of its copies holds, and the whole repeats every
    gcd(16, 2 * 4) = 8 across. No connected brick is asserted."""
    size = Size(64, 16)
    symmetry = interval(16, 8, shift=4, horizontal=True)
    pixels = tiled_gradient(kind, size, SHAPE_LINEAR, symmetry, (5, 3), (14, 6)).layers[0].pixels
    assert not copy_faults(pixels, size, symmetry)
    np.testing.assert_array_equal(pixels[:, 8:], pixels[:, :-8])
    values = pixels.reshape(size.h * size.w, *pixels.shape[2:])
    assert len(np.unique(values, axis=0)) > 1, "a hollow ramp"
