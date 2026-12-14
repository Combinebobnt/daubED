"""`tools/liquify.py`: one session, one warp.

The oracle throughout is a single `sample_warp` of the pixels from before the
session through the session's final field. Whatever the strokes were, the
layer has to equal that, byte for byte: it is what "warped once, from the
original" means, and a tool that resampled its own output would drift from it
on the second overlapping stroke.

Fixtures carry what the usual ones hide: RGBA noise with invisible pixels
holding RGB, and an indexed palette whose transparent index is 5, not 0.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.history.scratch import CloneScratch, TileScratch
from daubed.core.layer import Layer, PixelKind
from daubed.core.liquify import (
    BLOAT,
    PUCKER,
    PUSH,
    RESTORE,
    TWIRL_LEFT,
    TWIRL_RIGHT,
)
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.transform import PointF
from daubed.core.warp import BILINEAR, NEAREST, SUPERSAMPLE, sample_warp
from daubed.tools.base import ToolContext
from daubed.tools.liquify import (
    EDGE_OPTION,
    HINT,
    MODE_OPTION,
    SAMPLING_OPTION,
    STEPS_DROPPED,
    LiquifyTool,
)

SIDE = 64
TRANSPARENT_IDX = 5
#: The indices the indexed fixture draws from: never 0, never the clear one.
USED_INDICES = (1, 2, 3, 7, 9)


def rgba_doc(side: int = SIDE, layers: int = 1) -> Document:
    rng = np.random.default_rng(11)
    made = []
    for _ in range(layers):
        pixels = rng.integers(0, 256, (side, side, 4), dtype=np.uint8)
        # Mostly opaque, with a scatter of invisible pixels that keep their RGB.
        pixels[..., 3] = np.where(rng.random((side, side)) < 0.1, 0, 255)
        made.append(Layer(pixels=pixels))
    return Document(size=Size(side, side), kind=PixelKind.RGBA8, layers=made)


def indexed_doc(side: int = SIDE, *, clear: bool = True) -> Document:
    entries = np.zeros((16, 4), dtype=np.uint8)
    for i in range(16):
        entries[i] = ((i * 37) % 256, (i * 91) % 256, (i * 53) % 256, 255)
    if clear:
        entries[TRANSPARENT_IDX, 3] = 0
    rng = np.random.default_rng(12)
    pixels = rng.choice(np.array(USED_INDICES, dtype=np.uint8), size=(side, side))
    return Document(
        size=Size(side, side),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=Palette(entries=entries, trns_length=16),
    )


def bilinear_tool() -> LiquifyTool:
    tool = make_tool()
    tool.set_option(SAMPLING_OPTION, BILINEAR)
    return tool


#: (document maker, tool maker), one per pixel path the tool has.
PATHS = {
    "rgba-nearest": (rgba_doc, lambda: make_tool()),
    "rgba-bilinear": (rgba_doc, bilinear_tool),
    "rgba-supersample": (rgba_doc, lambda: make_tool(sampling=SUPERSAMPLE)),
    "indexed": (indexed_doc, lambda: make_tool()),
}
SAMPLING_OF_PATH = {"rgba-bilinear": BILINEAR, "rgba-supersample": SUPERSAMPLE}


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def make_tool(**options) -> LiquifyTool:
    tool = LiquifyTool()
    tool.clock = Clock()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


class Said:
    def __init__(self) -> None:
        self.status: list[str] = []
        self.hints: list[str] = []
        self.rects: list[Rect] = []


def context_for(doc: Document) -> tuple[ToolContext, Said]:
    said = Said()
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer=None: said.rects.append(rect),
        show_status=said.status.append,
        show_hint=said.hints.append,
    )
    return ctx, said


def push(tool: LiquifyTool, ctx: ToolContext, *points) -> None:
    tool.set_option(MODE_OPTION, PUSH)
    tool.on_press(ctx, *points[0])
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])


def hold(tool: LiquifyTool, ctx: ToolContext, mode: str, at, *, ticks=6, dt=0.033) -> None:
    """Press a held mode at `at`, let `ticks` intervals of `dt` pass, release."""
    tool.set_option(MODE_OPTION, mode)
    tool.on_press(ctx, *at)
    for _ in range(ticks):
        tool.clock.now += dt
        tool.on_tick(ctx, *at)
    tool.on_release(ctx, *at)


def three_strokes(tool: LiquifyTool, ctx: ToolContext) -> None:
    """Overlapping strokes of three kinds, so later ones re-render earlier ones."""
    push(tool, ctx, (16, 30), (30, 34), (44, 28))
    hold(tool, ctx, TWIRL_RIGHT, (34, 30))
    hold(tool, ctx, BLOAT, (28, 36))


def warped(before: np.ndarray, session, rect: Rect | None = None) -> np.ndarray:
    """`before` through the session's field in one resample, over `rect`."""
    if rect is None:
        rect = Rect(0, 0, before.shape[1], before.shape[0])
    return sample_warp(
        before,
        rect,
        session.field.mapper(),
        sampling=session.sampling,
        edge=session.edge,
        clear_index=session.clear_index,
    )


def descriptions(doc: Document) -> list[str]:
    return [item.description for item in doc.history.undo_items()]


# ----------------------------------------------------------------------
# The fixtures are not hollow
# ----------------------------------------------------------------------


def test_the_fixtures_can_show_what_the_tests_ask_about():
    doc = rgba_doc()
    hidden = doc.layers[0].pixels[doc.layers[0].pixels[..., 3] == 0]
    assert hidden.size and hidden[:, :3].any(), "no invisible pixel carries RGB"
    indexed = indexed_doc()
    assert indexed.palette.transparent_index == TRANSPARENT_IDX
    assert TRANSPARENT_IDX not in USED_INDICES and 0 not in USED_INDICES
    assert indexed_doc(clear=False).palette.transparent_index is None
    assert isinstance(make_tool().clock, Clock)


# ----------------------------------------------------------------------
# The session oracle
# ----------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(PATHS))
def test_three_overlapping_strokes_are_one_warp_of_the_original(path):
    make_doc, tool_maker = PATHS[path]
    doc, tool = make_doc(), tool_maker()
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    three_strokes(tool, ctx)

    assert tool.is_live
    np.testing.assert_array_equal(doc.layers[0].pixels, warped(before, tool._session))
    assert (doc.layers[0].pixels != before).any(), "the strokes moved nothing"
    assert tool._session.sampling == SAMPLING_OF_PATH.get(path, NEAREST)


def test_the_three_samplings_do_not_land_the_same_bytes():
    """Or one of the oracle's smooth legs would be another run twice."""
    results = []
    for path in ("rgba-nearest", "rgba-bilinear", "rgba-supersample"):
        make_doc, tool_maker = PATHS[path]
        doc, tool = make_doc(), tool_maker()
        three_strokes(tool, context_for(doc)[0])
        results.append(doc.layers[0].pixels.copy())
    for n, result in enumerate(results):
        for other in results[n + 1:]:
            assert (result != other).any()


# ----------------------------------------------------------------------
# One history item, at the commit
# ----------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(PATHS))
def test_a_session_lands_as_one_item_at_the_commit_and_undoes_whole(path):
    make_doc, tool_maker = PATHS[path]
    doc, tool = make_doc(), tool_maker()
    ctx, said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    three_strokes(tool, ctx)
    assert not doc.history.can_undo, "recorded before the commit"
    assert said.hints == [HINT]
    after = doc.layers[0].pixels.copy()

    tool.commit(ctx)

    assert not tool.is_live
    assert descriptions(doc) == ["Liquify"]
    assert said.hints == [HINT, ""]
    np.testing.assert_array_equal(doc.layers[0].pixels, after)
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)
    tool.commit(ctx)
    assert descriptions(doc) == ["Liquify"], "a second commit landed something"


def test_a_session_that_changed_nothing_records_nothing():
    """On a small layer the scratch is a whole clone, which would record
    regardless: a still Push, and strokes all stepped back, both leave the
    history alone."""
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    push(tool, ctx, (30, 30))
    assert tool.is_live and isinstance(tool._session.scratch, CloneScratch)
    tool.commit(ctx)
    assert not doc.history.can_undo

    push(tool, ctx, (16, 30), (40, 30))
    assert (doc.layers[0].pixels != before).any()
    assert tool.undo_step(ctx)
    tool.commit(ctx)
    assert not doc.history.can_undo
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Escape
# ----------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(PATHS))
def test_escape_restores_every_pixel_and_the_next_session_starts_clean(path):
    make_doc, tool_maker = PATHS[path]
    doc, tool = make_doc(), tool_maker()
    ctx, said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    three_strokes(tool, ctx)
    tool.on_cancel(ctx)

    assert not tool.is_live
    assert said.hints[-1] == ""
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert not tool.can_redo_step(ctx), "Escape is not a step back"

    three_strokes(tool, ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, warped(before, tool._session))


# ----------------------------------------------------------------------
# Ctrl+Z while live
# ----------------------------------------------------------------------


def staged(tool: LiquifyTool, ctx: ToolContext, doc: Document) -> list[np.ndarray]:
    """The layer after each of three strokes."""
    stages = []
    push(tool, ctx, (16, 30), (30, 34), (44, 28))
    stages.append(doc.layers[0].pixels.copy())
    hold(tool, ctx, TWIRL_RIGHT, (34, 30))
    stages.append(doc.layers[0].pixels.copy())
    hold(tool, ctx, BLOAT, (28, 36))
    stages.append(doc.layers[0].pixels.copy())
    assert (stages[0] != stages[1]).any() and (stages[1] != stages[2]).any()
    return stages


@pytest.mark.parametrize("path", sorted(PATHS))
def test_ctrl_z_steps_back_one_stroke_and_redo_brings_it_back(path):
    make_doc, tool_maker = PATHS[path]
    doc, tool = make_doc(), tool_maker()
    ctx, _said = context_for(doc)
    stages = staged(tool, ctx, doc)

    assert tool.undo_step(ctx) and tool.undo_step(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, stages[0])
    assert tool.is_live and not doc.history.can_undo

    assert tool.can_redo_step(ctx)
    assert tool.redo_step(ctx) and tool.redo_step(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, stages[2])
    assert not tool.can_redo_step(ctx) and not tool.redo_step(ctx)

    # A new stroke after a step back drops what the step took away.
    assert tool.undo_step(ctx)
    hold(tool, ctx, PUCKER, (40, 40))
    assert not tool.can_redo_step(ctx)


def test_a_step_past_the_budget_changes_nothing_and_says_so():
    """Falling through would discard the whole session, so the press is taken."""
    doc, tool = rgba_doc(), make_tool()
    tool.step_budget = 1
    ctx, said = context_for(doc)
    stages = staged(tool, ctx, doc)
    assert tool._session.steps.dropped

    assert tool.undo_step(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, stages[1])
    assert said.status == []
    assert tool.undo_step(ctx), "an exhausted step back fell through to a discard"
    np.testing.assert_array_equal(doc.layers[0].pixels, stages[1])
    assert said.status == [STEPS_DROPPED]
    assert tool.is_live


def test_ctrl_z_with_the_button_held_steps_that_drag_back_and_ends_it():
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    tool.on_press(ctx, 16, 30)
    tool.on_move(ctx, 40, 30)
    assert (doc.layers[0].pixels != before).any()

    assert tool.undo_step(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    # The button is still down: later moves must not write into the swapped step.
    tool.on_move(ctx, 50, 40)
    tool.on_tick(ctx, 50, 40)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    tool.on_release(ctx, 50, 40)
    assert tool.redo_step(ctx)
    assert (doc.layers[0].pixels != before).any()


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_step_onto_a_refused_layer_is_refused_with_the_reason(how):
    doc, tool = rgba_doc(), make_tool()
    ctx, said = context_for(doc)
    stages = staged(tool, ctx, doc)
    assert tool.undo_step(ctx)
    refuse(doc.layers[0], how)
    reason = ctx.can_paint()[1]
    assert reason

    assert tool.undo_step(ctx), "a refused step fell through to a discard"
    assert tool.redo_step(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, stages[1])
    assert said.status == [reason, reason]


def refuse(layer: Layer, how: str) -> None:
    if how == "locked":
        layer.locked = True
    else:
        layer.visible = False


def test_the_last_step_back_discards_the_session_and_redo_restores_it():
    doc, tool = rgba_doc(), make_tool()
    ctx, said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    push(tool, ctx, (16, 30), (40, 30))
    first = doc.layers[0].pixels.copy()
    hold(tool, ctx, TWIRL_LEFT, (30, 30))
    second = doc.layers[0].pixels.copy()

    assert tool.undo_step(ctx) and tool.undo_step(ctx)
    assert not tool.undo_step(ctx), "nothing is left to step back"
    tool.discard_for_step_back(ctx)
    assert not tool.is_live
    np.testing.assert_array_equal(doc.layers[0].pixels, before)

    assert tool.can_redo_step(ctx)
    assert tool.redo_step(ctx)
    assert tool.is_live and said.hints[-1] == HINT
    np.testing.assert_array_equal(doc.layers[0].pixels, first)
    assert tool.redo_step(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, second)
    tool.commit(ctx)
    assert descriptions(doc) == ["Liquify"]


def test_a_discarded_session_is_not_restored_over_a_later_edit():
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (16, 30), (40, 30))
    assert tool.undo_step(ctx) and not tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    assert tool.can_redo_step(ctx)

    # Recorded edits since, ending on the selection the session began under:
    # the history alone says the kept session no longer describes this image.
    commands.set_selection(doc, Selection.from_rect(Rect(0, 0, 8, 8)))
    assert not tool.can_redo_step(ctx)
    commands.set_selection(doc, None)
    assert doc.selection is None and len(doc.history.undo_items()) == 2
    assert not tool.can_redo_step(ctx) and not tool.redo_step(ctx)
    assert not tool.is_live
    doc.history.undo(doc)
    doc.history.undo(doc)
    assert tool.can_redo_step(ctx), "a refused restore was thrown away"

    tool.forget_step_history()
    assert not tool.can_redo_step(ctx) and not tool.redo_step(ctx)


def test_a_discarded_session_is_not_restored_under_another_sampling():
    """Brought back, it would be live with Nearest strokes under a Bilinear
    setting, and the next option change of any kind would land it."""
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (16, 30), (40, 30))
    assert tool.undo_step(ctx) and not tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    assert tool.can_redo_step(ctx)

    # No session is live, so the change has nothing to land.
    tool.set_option(SAMPLING_OPTION, BILINEAR)
    tool.options_changed(ctx)
    assert not tool.can_redo_step(ctx) and not tool.redo_step(ctx)
    assert not tool.is_live

    tool.set_option(SAMPLING_OPTION, NEAREST)
    assert tool.can_redo_step(ctx), "a refused restore was thrown away"


def test_a_discarded_session_is_not_restored_under_another_edge():
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (16, 30), (40, 30))
    assert tool.undo_step(ctx) and not tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)

    tool.set_option(EDGE_OPTION, "clamp")
    tool.options_changed(ctx)
    assert not tool.can_redo_step(ctx) and not tool.redo_step(ctx)

    tool.set_option(EDGE_OPTION, "transparent")
    assert tool.can_redo_step(ctx), "a refused restore was thrown away"


def moved_clear_index(doc: Document, to: int) -> Palette:
    entries = doc.palette.entries.copy()
    entries[TRANSPARENT_IDX, 3] = 255
    entries[to, 3] = 0
    return Palette(entries=entries, trns_length=16)


def test_a_press_after_the_clear_index_moved_lands_the_session():
    """The session reads off the layer as the old clear index: kept live, its
    next stroke would write an index the palette now shows as a colour."""
    doc, tool = indexed_doc(), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (16, 30), (40, 30))
    first = doc.layers[0].pixels.copy()
    assert tool._session.clear_index == TRANSPARENT_IDX

    assert commands.set_palette(doc, moved_clear_index(doc, 11))
    tool.on_press(ctx, 16, 44)

    assert descriptions(doc)[-1] == "Liquify"
    np.testing.assert_array_equal(doc.layers[0].pixels, first)
    assert tool.is_live and tool._session.clear_index == 11
    tool.on_release(ctx, 16, 44)
    tool.on_cancel(ctx)


def test_a_discarded_session_is_not_restored_under_a_moved_clear_index():
    doc, tool = indexed_doc(), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (16, 30), (40, 30))
    assert tool.undo_step(ctx) and not tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    assert tool.can_redo_step(ctx)
    kept = doc.palette

    # Set on the model, not recorded: the history must not be what refuses.
    doc.palette = moved_clear_index(doc, 11)
    assert not tool.can_redo_step(ctx) and not tool.redo_step(ctx)
    doc.palette = kept
    assert tool.can_redo_step(ctx)


def test_a_refused_press_ends_the_stroke_left_open():
    """The release never arrived and the layer was locked since: the refused
    press must still end that drag, or its later moves would keep writing."""
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    tool.on_press(ctx, 16, 20)
    tool.on_move(ctx, 30, 20)
    held = doc.layers[0].pixels.copy()
    doc.layers[0].locked = True

    tool.on_press(ctx, 30, 20)
    tool.on_move(ctx, 50, 40)

    np.testing.assert_array_equal(doc.layers[0].pixels, held)


def test_redo_waits_for_the_button_to_come_up():
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (16, 30), (40, 30))
    assert tool.undo_step(ctx)

    tool.on_press(ctx, 20, 20)
    assert not tool.can_redo_step(ctx) and not tool.redo_step(ctx)
    tool.on_release(ctx, 20, 20)
    # The press moved nothing, so what was stepped back is still there to redo.
    assert tool.can_redo_step(ctx) and tool.redo_step(ctx)


def test_a_press_before_the_last_release_closes_that_stroke_as_its_own_step():
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    tool.on_press(ctx, 16, 20)
    tool.on_move(ctx, 40, 20)
    first = doc.layers[0].pixels.copy()
    # No release: the next press arrives on a stroke still open.
    tool.on_press(ctx, 16, 44)
    tool.on_move(ctx, 40, 44)
    tool.on_release(ctx, 40, 44)
    assert (doc.layers[0].pixels != first).any()

    assert tool.undo_step(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, first)
    assert tool.undo_step(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# What lands a session before the next stroke
# ----------------------------------------------------------------------


def _another_layer(doc, tool, ctx):
    doc.active_index = 1


def _another_selection(doc, tool, ctx):
    commands.set_selection(doc, Selection.from_rect(Rect(4, 4, 56, 56)))


def _another_sampling(doc, tool, ctx):
    tool.set_option(SAMPLING_OPTION, BILINEAR)
    tool.options_changed(ctx)


def _another_edge(doc, tool, ctx):
    tool.set_option(EDGE_OPTION, "clamp")
    tool.options_changed(ctx)


def _another_edge_unannounced(doc, tool, ctx):
    """No `options_changed`: the next press still has to notice."""
    tool.set_option(EDGE_OPTION, "clamp")


@pytest.mark.parametrize(
    "change",
    [_another_layer, _another_selection, _another_sampling, _another_edge,
     _another_edge_unannounced],
)
def test_a_change_that_strokes_cannot_span_lands_the_session_first(change):
    doc, tool = rgba_doc(layers=2), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (16, 30), (40, 30))
    landed = doc.layers[0].pixels.copy()
    items = len(doc.history.undo_items())

    change(doc, tool, ctx)
    target = doc.active_layer
    start = target.pixels.copy()
    push(tool, ctx, (40, 24), (20, 40))

    new = [item.description for item in doc.history.undo_items()[items:]]
    assert new.count("Liquify") == 1
    assert tool.is_live
    # The next session warps what landed, not the pixels from before the first.
    expected = start.copy()
    support = (
        doc.selection.window(Rect(0, 0, SIDE, SIDE)) if doc.selection is not None else None
    )
    out = warped(start, tool._session)
    if support is None:
        expected = out
    else:
        expected[support] = out[support]
    np.testing.assert_array_equal(target.pixels, expected)
    if target is not doc.layers[0]:
        np.testing.assert_array_equal(doc.layers[0].pixels, landed)


@pytest.mark.parametrize(
    "option, value", [(SAMPLING_OPTION, BILINEAR), (EDGE_OPTION, "clamp")]
)
def test_announcing_a_sampling_or_edge_change_lands_the_session_at_once(option, value):
    """Not at the next press: the window greys Finish from what this leaves."""
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (16, 30), (40, 30))

    tool.set_option(option, value)
    tool.options_changed(ctx)

    assert not tool.is_live
    assert descriptions(doc) == ["Liquify"]


def test_a_colour_or_size_change_does_not_land_the_session():
    doc, tool = rgba_doc(), make_tool()
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    push(tool, ctx, (16, 30), (40, 30))

    tool.set_option("size", 60)
    tool.set_option("strength", 90)
    tool.set_option("hardness", 10)
    tool.options_changed(ctx)
    hold(tool, ctx, PUCKER, (30, 30))

    assert not doc.history.can_undo
    np.testing.assert_array_equal(doc.layers[0].pixels, warped(before, tool._session))


def test_sampling_on_an_indexed_image_is_nearest_and_says_why():
    doc, tool = indexed_doc(), bilinear_tool()
    ctx, _said = context_for(doc)
    state = tool.option_state(SAMPLING_OPTION, doc)
    assert not state.enabled and state.value == NEAREST and state.reason
    assert tool.option_state(SAMPLING_OPTION, rgba_doc()).enabled

    push(tool, ctx, (16, 30), (40, 30))
    assert tool._session.sampling == NEAREST
    # The stored Bilinear is not a change of what an indexed write uses.
    tool.options_changed(ctx)
    assert tool.is_live and not doc.history.can_undo


# ----------------------------------------------------------------------
# Indexed, selection, edges
# ----------------------------------------------------------------------


def test_an_indexed_warp_writes_only_indices_the_image_held_or_the_clear_one():
    doc, tool = indexed_doc(), make_tool()
    ctx, _said = context_for(doc)
    palette_before = doc.palette.entries.copy()

    three_strokes(tool, ctx)
    # A push from past the edge pulls the clear index in.
    push(tool, ctx, (-20, 30), (30, 30))
    tool.commit(ctx)

    written = set(np.unique(doc.layers[0].pixels).tolist())
    assert written <= set(USED_INDICES) | {TRANSPARENT_IDX}
    assert TRANSPARENT_IDX in written, "nothing was read from off the layer"
    np.testing.assert_array_equal(doc.palette.entries, palette_before)


@pytest.mark.parametrize("path", sorted(PATHS))
def test_nothing_outside_a_hard_selection_changes(path):
    make_doc, tool_maker = PATHS[path]
    doc, tool = make_doc(), tool_maker()
    mask = np.zeros((40, 40), dtype=bool)
    mask[np.add.outer(np.arange(40), np.arange(40)) % 3 != 0] = True
    doc.selection = Selection.from_mask(Rect(12, 12, 40, 40), mask)
    inside = doc.selection.window(Rect(0, 0, SIDE, SIDE))
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    three_strokes(tool, ctx)

    after = doc.layers[0].pixels
    np.testing.assert_array_equal(after[~inside], before[~inside])
    assert (after[inside] != before[inside]).any()
    np.testing.assert_array_equal(after[inside], warped(before, tool._session)[inside])


@pytest.mark.parametrize("mode", [BLOAT, PUSH])
def test_a_feathered_selection_scales_the_dab_by_its_coverage(mode):
    """One dab from a zero field is linear in its strength, so a node under
    coverage 128 moves 128/255 as far as the same node unselected."""
    fields = []
    for coverage in (None, 128):
        doc, tool = rgba_doc(), make_tool(size=21, hardness=100, strength=40)
        if coverage is not None:
            soft = np.full((SIDE, SIDE), coverage, dtype=np.uint8)
            soft[:, : SIDE // 2] = 255
            doc.selection = Selection.from_coverage(Rect(0, 0, SIDE, SIDE), soft)
        ctx, _said = context_for(doc)
        tool.set_option(MODE_OPTION, mode)
        tool.on_press(ctx, 32, 32)
        # One pixel of travel is one Push dab at this size.
        tool.on_move(ctx, 33, 32)
        tool.on_release(ctx, 33, 32)
        fields.append(tool._session.field.d.copy())
    full, soft = fields
    left, right = (slice(None), slice(28, 37), slice(22, 31)), (
        slice(None), slice(28, 37), slice(34, 43))
    assert np.abs(full[right]).max() > 0.05
    np.testing.assert_allclose(soft[left], full[left], atol=1e-6)
    np.testing.assert_allclose(soft[right], full[right] * (128 / 255), atol=1e-5)


def test_a_session_wholly_outside_the_selection_records_nothing():
    doc, tool = rgba_doc(), make_tool(size=11)
    doc.selection = Selection.from_rect(Rect(40, 40, 20, 20))
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    push(tool, ctx, (6, 6), (20, 8))
    hold(tool, ctx, BLOAT, (10, 20))
    tool.commit(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_a_push_from_off_the_layer_brings_in_transparency():
    doc, tool = rgba_doc(), make_tool(hardness=100, strength=100)
    doc.layers[0].pixels[..., 3] = 255
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    push(tool, ctx, (-10, 32), (24, 32))

    after = doc.layers[0].pixels
    assert (after[32, :12] == 0).all(), "the pulled-in strip is not clear"
    np.testing.assert_array_equal(after, warped(before, tool._session))


@pytest.mark.parametrize("make_doc", [rgba_doc, indexed_doc], ids=["rgba", "indexed"])
def test_clamp_fills_a_push_from_off_the_layer_with_the_edge_pixels(make_doc):
    doc, tool = make_doc(), make_tool(hardness=100, strength=100, **{EDGE_OPTION: "clamp"})
    pixels = doc.layers[0].pixels
    if pixels.ndim == 3:
        pixels[..., 3] = 255
    ctx, _said = context_for(doc)
    before = pixels.copy()

    push(tool, ctx, (-10, 32), (24, 32))

    after = doc.layers[0].pixels
    assert tool._session.edge.value == "clamp"
    np.testing.assert_array_equal(
        after[32, :12], np.broadcast_to(before[32, 0], after[32, :12].shape)
    )
    np.testing.assert_array_equal(after, warped(before, tool._session))


def test_edge_is_clamp_and_greyed_only_on_a_palette_with_no_clear_index():
    tool = make_tool()
    state = tool.option_state(EDGE_OPTION, indexed_doc(clear=False))
    assert not state.enabled and state.value == "clamp" and state.reason
    assert tool.option_state(EDGE_OPTION, indexed_doc()).enabled
    assert tool.option_state(EDGE_OPTION, rgba_doc()).enabled


def test_an_indexed_palette_with_no_clear_index_repeats_the_edge():
    doc, tool = indexed_doc(clear=False), make_tool(hardness=100, strength=100)
    doc.layers[0].pixels[:, 0] = np.arange(SIDE) % 2 + 1
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    push(tool, ctx, (-10, 32), (24, 32))

    after = doc.layers[0].pixels
    assert set(np.unique(after).tolist()) <= set(USED_INDICES)
    np.testing.assert_array_equal(after[32, :12], np.full(12, before[32, 0]))
    np.testing.assert_array_equal(after, warped(before, tool._session))


@pytest.mark.parametrize("clear", [True, False])
@pytest.mark.parametrize("shift", [(9000.0, 0.0), (-9000.0, 0.0), (0.0, 9000.0), (0.0, -9000.0)])
def test_a_rect_whose_every_read_lands_off_the_layer_is_the_edge_answer(clear, shift):
    """The source crop is clamped onto the layer, never empty: a field this
    far out reads the clear value, or the nearest edge pixel without one."""
    doc, tool = indexed_doc(clear=clear), make_tool()
    ctx, said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    push(tool, ctx, (30, 30))
    field = tool._session.field
    field.d[0], field.d[1] = shift

    hold(tool, ctx, PUCKER, (32, 32), ticks=1)

    rect = said.rects[-1]
    after = doc.layers[0].pixels[rect.slices()]
    assert (after != before[rect.slices()]).any()
    np.testing.assert_array_equal(after, warped(before, tool._session, rect))
    if clear:
        assert (after == TRANSPARENT_IDX).all()
    else:
        edge = -1 if max(shift) > 0 else 0
        column = before[rect.y : rect.bottom, edge][:, None]
        row = before[edge, rect.x : rect.right][None, :]
        np.testing.assert_array_equal(
            after, np.broadcast_to(column if shift[0] else row, after.shape)
        )


# ----------------------------------------------------------------------
# Large layers: a tile scratch, and nodes coarser than pixels
# ----------------------------------------------------------------------


def big_rgba(side: int = 1024) -> Document:
    rng = np.random.default_rng(13)
    pixels = rng.integers(0, 256, (side, side, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    return Document(
        size=Size(side, side), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)]
    )


def test_reads_reach_tiles_no_write_has_touched():
    """An L-shaped drag carries its start along both legs, so the brush at
    the end reads from over 200 px back on both axes: the corner the L cuts
    off, which no write and no earlier read went near."""
    doc, tool = big_rgba(), make_tool(size=65, hardness=100, strength=100)
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    tool.set_option(MODE_OPTION, PUSH)
    tool.on_press(ctx, 300, 300)
    for x in range(320, 561, 20):
        tool.on_move(ctx, x, 300)
    for y in range(320, 561, 20):
        tool.on_move(ctx, 560, y)
    tool.on_release(ctx, 560, 560)

    session = tool._session
    assert isinstance(session.scratch, TileScratch)
    reach = session.field.d[:, 560, 560]
    assert reach[0] < -200 and reach[1] < -200, "the drag did not carry its start"
    region = Rect(200, 200, 460, 460)
    np.testing.assert_array_equal(
        doc.layers[0].pixels[region.slices()], warped(before, session, region)
    )
    outside = np.ones(before.shape[:2], dtype=bool)
    outside[region.slices()] = False
    np.testing.assert_array_equal(doc.layers[0].pixels[outside], before[outside])


def test_strokes_in_opposite_corners_land_as_one_item_on_a_tile_scratch():
    doc, tool = big_rgba(), make_tool()
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    push(tool, ctx, (30, 30), (60, 40))
    push(tool, ctx, (990, 990), (960, 980))
    after = doc.layers[0].pixels.copy()
    assert isinstance(tool._session.scratch, TileScratch)
    tool.commit(ctx)

    assert descriptions(doc) == ["Liquify"]
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_a_still_session_on_a_tile_scratch_records_nothing():
    doc, tool = big_rgba(), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (500, 500))
    hold(tool, ctx, RESTORE, (500, 500))
    tool.commit(ctx)
    assert not doc.history.can_undo


@pytest.mark.parametrize("cell", [2, 4])
def test_supersampling_between_coarse_nodes_meets_the_oracle(monkeypatch, cell):
    """Its quarter-pixel taps read the field a node past the rect's own,
    so the source crop has to allow for that node's displacement too."""
    from daubed.core import liquify as core_liquify

    nodes = SIDE // cell + 1
    monkeypatch.setattr(core_liquify, "MAX_NODES", nodes * nodes)
    doc, tool = rgba_doc(), make_tool(sampling=SUPERSAMPLE, strength=100, hardness=100)
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()

    three_strokes(tool, ctx)
    push(tool, ctx, (4, 10), (60, 14), (6, 50))

    assert tool._session.field.cell == cell
    np.testing.assert_array_equal(doc.layers[0].pixels, warped(before, tool._session))


def test_supersampling_reads_through_the_node_just_outside_the_rect(monkeypatch):
    """A rect grown to start on node 10 at cell 2: the quarter tap left of its
    first pixel centre blends in node 9, whose steep shift reaches past the
    crop that nodes 10 onward alone would need."""
    # Node 10 must move too: an unmoved pixel centre is copied without its
    # taps, and this test then passes with `_render`'s widening taken out.
    from daubed.core import liquify as core_liquify

    monkeypatch.setattr(core_liquify, "MAX_NODES", 33 * 33)
    doc, tool = rgba_doc(), make_tool(sampling=SUPERSAMPLE)
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    push(tool, ctx, (30, 30))
    session = tool._session
    assert session.field.cell == 2
    session.field.d[0, :, :10] = -20.0
    # Moved a little, so the pixel centres on it are not copied as untouched.
    session.field.d[0, :, 10] = -0.5

    # `_render` grows it a pixel each way, to start at x=20 on node 10.
    rect = Rect(21, 8, 12, 12)
    tool._render(ctx, session, [rect])

    grown = rect.expanded(1)
    np.testing.assert_array_equal(
        doc.layers[0].pixels[grown.slices()], warped(before, session, grown)
    )


def test_supersampling_rerenders_the_pixel_on_the_node_beside_a_changed_one(monkeypatch):
    """Pixel 18 sits on node 9 at cell 2, and its right quarter tap blends in
    node 10, so a write to node 10 alone still changes it."""
    from daubed.core import liquify as core_liquify

    monkeypatch.setattr(core_liquify, "MAX_NODES", 33 * 33)
    doc, tool = rgba_doc(), make_tool(sampling=SUPERSAMPLE)
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    push(tool, ctx, (30, 30))
    session = tool._session
    # Moved a little, so pixel 18's centre is not copied as untouched.
    session.field.d[0, :, 9] = -0.5
    tool._render(ctx, session, [Rect(0, 0, SIDE, SIDE)])

    session.field.d[0, :, 10] = -10.0
    tool._render_boxes(ctx, session, [(10, 0, 12, 32)])

    np.testing.assert_array_equal(doc.layers[0].pixels, warped(before, session))


def test_a_layer_with_nodes_coarser_than_pixels_meets_the_oracle_inside_a_selection():
    side = 4200
    rng = np.random.default_rng(14)
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, :3] = rng.integers(0, 256, (16, 3))
    entries[:, 3] = 255
    entries[TRANSPARENT_IDX, 3] = 0
    pixels = rng.choice(np.array(USED_INDICES, dtype=np.uint8), size=(side, side))
    doc = Document(
        size=Size(side, side),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=Palette(entries=entries, trns_length=16),
    )
    # Every edge falls between two nodes and under the brush, where a node
    # inside the selection reaches pixels outside it.
    doc.selection = Selection.from_rect(Rect(2001, 1999, 141, 131))
    tool = make_tool(size=120, strength=100)
    ctx, _said = context_for(doc)
    region = Rect(1900, 1900, 400, 400)
    source = pixels.copy()
    before = source[region.slices()]

    push(tool, ctx, (2050, 2050), (2100, 2080), (2150, 2060))
    hold(tool, ctx, TWIRL_RIGHT, (2100, 2100))
    # The smallest brush is widened to a node, so it still moves something,
    # here between nodes where a half-pixel radius would reach none.
    session = tool._session
    field_before = session.field.d.copy()
    tool.set_option("size", 1)
    hold(tool, ctx, BLOAT, (2062, 2122), ticks=12)
    assert (session.field.d != field_before).any(), "a brush under one node moved nothing"

    assert session.field.cell == 4
    inside = doc.selection.window(region)
    after = doc.layers[0].pixels[region.slices()]
    np.testing.assert_array_equal(after[~inside], before[~inside])
    assert (after[inside] != before[inside]).any()
    full = sample_warp(
        source, region, session.field.mapper(),
        sampling=NEAREST, edge=session.edge, clear_index=session.clear_index,
    )
    np.testing.assert_array_equal(after[inside], full[inside])


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_press_on_a_refused_layer_says_why_and_starts_nothing(how):
    doc, tool = rgba_doc(), make_tool()
    ctx, said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    refuse(doc.layers[0], how)
    reason = ctx.can_paint()[1]

    push(tool, ctx, (16, 30), (40, 30))
    hold(tool, ctx, BLOAT, (30, 30))

    assert not tool.is_live
    assert said.status == [reason, reason] and reason
    assert said.hints == []
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_session_whose_layer_is_refused_since_still_lands_at_the_commit(how):
    """The strokes are in the layer and on screen. Putting them back at the
    commit, as a Gradient is, would lose a whole session to a click on the
    layer's eye, with no history item to bring it back."""
    doc, tool = rgba_doc(), make_tool()
    ctx, said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    push(tool, ctx, (16, 30), (40, 30))
    after = doc.layers[0].pixels.copy()
    refuse(doc.layers[0], how)
    reason = ctx.can_paint()[1]

    # A press while refused is refused, and keeps the session.
    push(tool, ctx, (16, 40), (40, 40))
    assert tool.is_live and said.status == [reason]
    np.testing.assert_array_equal(doc.layers[0].pixels, after)
    tool.commit(ctx)

    assert not tool.is_live
    assert said.status == [reason]
    assert descriptions(doc) == ["Liquify"]
    np.testing.assert_array_equal(doc.layers[0].pixels, after)
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_a_session_whose_layer_is_gone_ends_quietly():
    doc, tool = rgba_doc(layers=2), make_tool()
    ctx, _said = context_for(doc)
    push(tool, ctx, (16, 30), (40, 30))
    del doc.layers[0]
    doc.active_index = 0

    assert tool.undo_step(ctx)
    tool.commit(ctx)
    assert not tool.is_live and not doc.history.can_undo


# ----------------------------------------------------------------------
# Held modes and the clock
# ----------------------------------------------------------------------


def _turn_after_a_second(ticks: int) -> float:
    """Degrees a point 8 px from the centre has turned after one held second."""
    doc, tool = rgba_doc(), make_tool(size=60, hardness=100, strength=20)
    ctx, _said = context_for(doc)
    hold(tool, ctx, TWIRL_RIGHT, (32, 32), ticks=ticks, dt=1.0 / ticks)
    d = tool._session.field.d
    # Node (40, 32) sits 8 px right of the brush centre (32.5, 32.5).
    sx, sy = 8.0 + d[0, 32, 40], d[1, 32, 40]
    return math.degrees(math.atan2(sy, sx))


def test_a_held_twirl_turns_as_far_per_second_in_few_ticks_as_in_many():
    many, few = _turn_after_a_second(30), _turn_after_a_second(8)
    assert abs(many) > 15, "the twirl barely turned"
    assert abs(few - many) < 0.05 * abs(many)


def test_a_stalled_tick_answers_for_a_capped_gap():
    """A ten second stall is not ten seconds of twirl."""
    turns = []
    for stall in (0.25, 10.0):
        doc, tool = rgba_doc(), make_tool(size=60, hardness=100, strength=20)
        ctx, _said = context_for(doc)
        hold(tool, ctx, TWIRL_RIGHT, (32, 32), ticks=1, dt=stall)
        turns.append(tool._session.field.d.copy())
    np.testing.assert_array_equal(turns[0], turns[1])


def test_twirl_left_and_right_turn_opposite_ways():
    signs = []
    for mode in (TWIRL_RIGHT, TWIRL_LEFT):
        doc, tool = rgba_doc(), make_tool(size=60, hardness=100)
        ctx, _said = context_for(doc)
        hold(tool, ctx, mode, (32, 32))
        signs.append(float(tool._session.field.d[1, 32, 40]))
    assert signs[0] * signs[1] < 0


def test_a_push_with_no_movement_and_a_tick_change_nothing():
    doc, tool = rgba_doc(), make_tool()
    ctx, said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    tool.set_option(MODE_OPTION, PUSH)
    tool.on_press(ctx, 30, 30)
    for _ in range(5):
        tool.clock.now += 0.033
        tool.on_tick(ctx, 30, 30)
    tool.on_release(ctx, 30, 30)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not tool._session.field.d.any()
    assert said.rects == []
    assert not tool.undo_step(ctx), "a stroke that moved nothing filed a step"


def test_a_push_sent_as_small_moves_matches_the_same_drag_in_one_jump():
    """A real drag arrives a pixel or two at a time, under one dab's spacing
    at this size: the travel left over has to wait for the next event."""
    fields = []
    for step in (24, 1):
        doc, tool = rgba_doc(), make_tool(size=120, strength=60)
        ctx, _said = context_for(doc)
        push(tool, ctx, *[(x, 30) for x in range(16, 41, step)])
        fields.append(tool._session.field.d.copy())
    jump, crawl = fields
    assert np.abs(jump).max() > 5
    np.testing.assert_allclose(crawl, jump, atol=1e-3)


def test_a_held_mode_dabs_where_the_pointer_went():
    doc, tool = rgba_doc(), make_tool(size=15)
    ctx, _said = context_for(doc)
    tool.set_option(MODE_OPTION, BLOAT)
    tool.on_press(ctx, 12, 12)
    tool.on_move(ctx, 50, 50)
    tool.clock.now += 0.033
    tool.on_tick(ctx, 50, 50)
    tool.on_release(ctx, 50, 50)
    d = tool._session.field.d
    assert np.abs(d[:, 6:19, 6:19]).max() > 0 and np.abs(d[:, 44:57, 44:57]).max() > 0
    assert not d[:, 24:38, 24:38].any(), "a held mode dabbed along the way"


def test_a_tick_aimed_elsewhere_with_no_move_dabs_where_it_is_aimed():
    """A pan mid-stroke scrolls the image under a still pointer: no move is
    sent, and the canvas re-aims the tick. The dab follows the tick."""
    doc, tool = rgba_doc(), make_tool(size=15)
    ctx, _said = context_for(doc)
    tool.set_option(MODE_OPTION, BLOAT)
    tool.on_press(ctx, 12, 12)
    pressed = tool._session.field.d.copy()
    tool.clock.now += 0.033
    tool.on_tick(ctx, 50, 50)
    tool.on_release(ctx, 50, 50)
    d = tool._session.field.d
    np.testing.assert_array_equal(d[:, 6:19, 6:19], pressed[:, 6:19, 6:19])
    assert np.abs(d[:, 44:57, 44:57]).max() > 0, "the tick dabbed where the press was"


def test_a_tick_on_the_pointers_own_pixel_keeps_its_exact_position():
    """The tick carries whole pixels; the pointer's fraction is not lost to it."""
    fields = []
    for ticks in (0, 1):
        doc, tool = rgba_doc(), make_tool(size=21)
        ctx, _said = context_for(doc)
        ctx.scale = 8.0
        ctx.pointer = PointF(30.0, 30.0)
        tool.set_option(MODE_OPTION, BLOAT)
        tool.on_press(ctx, 30, 30)
        ctx.pointer = None
        for _ in range(ticks):
            tool.clock.now += 0.033
            tool.on_tick(ctx, 30, 30)
        assert tool._pointer == (30.0625, 30.0625)
        fields.append(tool._session.field.d.copy())
    assert (fields[0] != fields[1]).any(), "the tick dabbed nothing"

    # The same after a move: the tick that follows it is on the move's pixel.
    ctx.pointer = PointF(40.0, 40.0)
    tool.on_move(ctx, 40, 40)
    ctx.pointer = None
    tool.clock.now += 0.033
    tool.on_tick(ctx, 40, 40)
    assert tool._pointer == (40.0625, 40.0625)


# ----------------------------------------------------------------------
# Restore
# ----------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(PATHS))
def test_restore_over_a_warp_returns_the_bytes_from_before_the_session(path):
    make_doc, tool_maker = PATHS[path]
    doc, tool = make_doc(), tool_maker()
    ctx, _said = context_for(doc)
    before = doc.layers[0].pixels.copy()
    three_strokes(tool, ctx)
    assert (doc.layers[0].pixels != before).any()

    tool.set_option("size", 256)
    tool.set_option("hardness", 100)
    tool.set_option("strength", 100)
    hold(tool, ctx, RESTORE, (32, 32), ticks=40, dt=0.25)

    assert not tool._session.field.d.any(), "restore left a residue in the field"
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    tool.commit(ctx)
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# The cursor outline
# ----------------------------------------------------------------------


def test_the_footprint_is_a_disc_of_the_size():
    tool = make_tool(size=31)
    ctx, _said = context_for(rgba_doc())
    mask = tool.footprint(ctx)
    assert mask.shape == (31, 31) and mask[15, 15] and not mask[0, 0]
    assert LiquifyTool.deselects_on_commit is False


def test_a_fractional_pointer_centres_the_brush_between_pixels():
    """With an exact pointer the dab sits where the pointer is, not on the
    centre of the pixel it was floored to."""
    fields = []
    for pointer in (None, PointF(30.0, 30.0)):
        doc, tool = rgba_doc(), make_tool(size=21)
        ctx, _said = context_for(doc)
        ctx.scale = 8.0
        ctx.pointer = pointer
        tool.set_option(MODE_OPTION, BLOAT)
        tool.on_press(ctx, 30, 30)
        tool.on_release(ctx, 30, 30)
        fields.append(tool._session.field.d.copy())
    assert (fields[0] != fields[1]).any()
