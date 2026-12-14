"""Frame Jitter: `daubed/ops/frame_jitter.py`."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.frames import TOO_FEW_FRAMES_REASON
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history.snapshot import MultiSnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.ops.frame_jitter import (
    NO_TRANSPARENT_INDEX_REASON,
    FrameJitterOperation,
    shifted,
)
from daubed.ops.macro import Macro, MacroStep, replay

W, H = 7, 5

#: Where the transparent index sits, deliberately not 0, and with the same RGB
#: as index 0 so a colour lookup cannot tell the two apart.
TRANSPARENT = 5


def palette_with_transparent_at_5() -> Palette:
    entries = np.full((8, 4), 255, dtype=np.uint8)
    entries[:, :3] = np.arange(8)[:, None] * 30
    entries[TRANSPARENT] = (entries[0, 0], entries[0, 1], entries[0, 2], 0)
    return Palette(entries=entries, trns_length=TRANSPARENT + 1)


def opaque_palette() -> Palette:
    entries = np.full((4, 4), 255, dtype=np.uint8)
    entries[:, :3] = np.arange(4)[:, None] * 60
    return Palette(entries=entries, trns_length=0)


def frames_rgba(count: int, hidden: tuple[int, ...] = ()) -> Document:
    rng = np.random.default_rng(13)
    layers = []
    for index in range(count):
        pixels = rng.integers(1, 256, size=(H, W, 4), dtype=np.uint8)
        layers.append(Layer(pixels=pixels, name=f"F{index}", visible=index not in hidden))
    return Document(size=Size(W, H), kind=PixelKind.RGBA8, layers=layers)


def frames_indexed(count: int, palette: Palette | None = None) -> Document:
    """No pixel holds the transparent index to begin with, so every one found
    after a move is fill."""
    palette = palette if palette is not None else palette_with_transparent_at_5()
    rng = np.random.default_rng(17)
    choices = np.array([i for i in range(len(palette)) if i != TRANSPARENT], dtype=np.uint8)
    layers = [
        Layer(pixels=rng.choice(choices, size=(H, W)).astype(np.uint8), name=f"F{i}")
        for i in range(count)
    ]
    return Document(size=Size(W, H), kind=PixelKind.INDEX8, layers=layers, palette=palette)


def originals(doc: Document) -> list[np.ndarray]:
    return [layer.pixels.copy() for layer in doc.layers]


def reference_shift(pixels: np.ndarray, dx: int, dy: int, fill) -> np.ndarray:
    """One pixel at a time: the source pixel if it is on the canvas, else fill."""
    out = np.empty_like(pixels)
    h, w = pixels.shape[:2]
    for y in range(h):
        for x in range(w):
            sy, sx = y - dy, x - dx
            out[y, x] = pixels[sy, sx] if 0 <= sy < h and 0 <= sx < w else fill
    return out


def run(doc: Document, **values) -> bool:
    return FrameJitterOperation().apply(doc, {"dx": 0, "dy": 1, "every": 2, **values})


def test_the_default_moves_the_odd_frames_down_one_pixel():
    doc = frames_rgba(4)
    before = originals(doc)
    assert run(doc) is True
    for index in (0, 2):
        np.testing.assert_array_equal(doc.layers[index].pixels, before[index])
    for index in (1, 3):
        np.testing.assert_array_equal(
            doc.layers[index].pixels, reference_shift(before[index], 0, 1, (0, 0, 0, 0))
        )
        assert (doc.layers[index].pixels[0] == 0).all()


def test_every_three_moves_the_last_frame_of_each_run_of_three():
    doc = frames_rgba(6)
    before = originals(doc)
    run(doc, every=3, dx=1, dy=0)
    moved = [
        index
        for index in range(6)
        if not np.array_equal(doc.layers[index].pixels, before[index])
    ]
    assert moved == [2, 5]


def test_hidden_layers_are_untouched_and_do_not_count_as_frames():
    """Layer 2 is frame 1 once hidden layer 1 is skipped, so it is the one
    that moves; counting layers instead would move layer 1 and layer 3."""
    doc = frames_rgba(4, hidden=(1,))
    before = originals(doc)
    run(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before[0])
    np.testing.assert_array_equal(doc.layers[1].pixels, before[1])
    np.testing.assert_array_equal(
        doc.layers[2].pixels, reference_shift(before[2], 0, 1, (0, 0, 0, 0))
    )
    np.testing.assert_array_equal(doc.layers[3].pixels, before[3])


@pytest.mark.parametrize(
    ("dx", "dy"), [(0, 1), (0, -1), (2, 0), (-3, 0), (1, -2), (-4, 4)]
)
def test_the_exposed_strip_is_the_transparent_index_when_that_is_5(dx, dy):
    doc = frames_indexed(2)
    before = originals(doc)
    assert run(doc, dx=dx, dy=dy) is True
    np.testing.assert_array_equal(doc.layers[0].pixels, before[0])
    np.testing.assert_array_equal(
        doc.layers[1].pixels, reference_shift(before[1], dx, dy, TRANSPARENT)
    )
    assert (doc.layers[1].pixels == TRANSPARENT).sum() == H * W - (H - abs(dy)) * (W - abs(dx))


def test_edges_clip_rather_than_wrap():
    doc = frames_rgba(2)
    bottom_row = doc.layers[1].pixels[-1].copy()
    run(doc, dy=1)
    assert not (doc.layers[1].pixels[0] == bottom_row).all()
    assert (doc.layers[1].pixels[0] == 0).all()


def test_the_indexed_palette_is_left_alone():
    doc = frames_indexed(2)
    palette = doc.palette
    run(doc, dx=1)
    assert doc.palette is palette


def test_the_sprite_offset_and_the_selection_are_left_alone():
    doc = frames_rgba(2)
    doc.offsets = Point(3, -7)
    selection = Selection.from_rect(Rect(1, 1, 2, 2))
    doc.selection = selection
    before = originals(doc)
    run(doc, dx=-1, dy=1)
    assert doc.offsets == Point(3, -7)
    assert doc.selection == selection
    # The whole layer moved, not only the selected part.
    np.testing.assert_array_equal(
        doc.layers[1].pixels, reference_shift(before[1], -1, 1, (0, 0, 0, 0))
    )


def test_one_undo_restores_every_frame_and_redo_reapplies():
    doc = frames_rgba(5)
    before = originals(doc)
    run(doc, dx=2, dy=-1)
    after = originals(doc)
    assert isinstance(doc.history.undo_items()[-1], MultiSnapshotItem)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    doc.history.redo(doc)
    for layer, done in zip(doc.layers, after):
        np.testing.assert_array_equal(layer.pixels, done)


@pytest.mark.parametrize(
    "values", [{"dx": 0, "dy": 0}, {"every": 8}], ids=["no_offset", "no_frame_due"]
)
def test_a_run_that_moves_nothing_records_nothing(values):
    doc = frames_rgba(4)
    assert run(doc, **values) is False
    assert not doc.history.can_undo


def test_a_locked_frame_it_would_not_move_does_not_refuse():
    """With every 2, position 0 stays put, so its lock is no reason to refuse."""
    doc = frames_rgba(4)
    doc.layers[0].locked = True
    values = {"dx": 0, "dy": 1, "every": 2}
    assert FrameJitterOperation().can_run(doc, values).enabled is True
    assert run(doc) is True


def test_a_locked_frame_it_would_move_refuses_by_name_and_changes_nothing():
    doc = frames_rgba(4)
    doc.layers[1].locked = True
    before = originals(doc)
    values = {"dx": 0, "dy": 1, "every": 2}

    availability = FrameJitterOperation().can_run(doc, values)
    assert availability == type(availability)(False, "F1 is locked.")
    assert run(doc) is False
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    assert not doc.history.can_undo


def test_every_decides_which_locked_frame_matters():
    """The write set follows `every` in the values handed in, not the stored
    options, so a dialog's edit can move it onto a lock."""
    doc = frames_rgba(4)
    doc.layers[2].locked = True
    operation = FrameJitterOperation()
    assert operation.can_run(doc, {"dx": 0, "dy": 1, "every": 2}).enabled is True
    assert operation.can_run(doc, {"dx": 0, "dy": 1, "every": 3}).reason == "F2 is locked."


def test_the_menu_offers_it_over_a_lock_another_every_would_miss():
    """The stored Every reaches the lock, but the dialog could pick one that
    does not, so only the run refuses."""
    doc = frames_rgba(4)
    doc.layers[2].locked = True
    operation = FrameJitterOperation()
    operation.set_option("every", 3)
    assert operation.can_run(doc).reason == "F2 is locked."
    assert operation.can_open(doc).enabled is True


def test_the_menu_still_refuses_what_no_every_can_avoid():
    doc = frames_rgba(1)
    assert FrameJitterOperation().can_open(doc).reason == TOO_FEW_FRAMES_REASON


def test_fewer_than_two_frames_is_refused():
    doc = frames_rgba(3, hidden=(0, 2))
    availability = FrameJitterOperation().availability(doc)
    assert availability.enabled is False
    assert availability.reason == TOO_FEW_FRAMES_REASON
    assert run(doc) is False


def test_a_palette_with_no_transparent_index_is_refused():
    doc = frames_indexed(2, palette=opaque_palette())
    availability = FrameJitterOperation().availability(doc)
    assert availability.enabled is False
    assert availability.reason == NO_TRANSPARENT_INDEX_REASON
    before = originals(doc)
    assert run(doc) is False
    np.testing.assert_array_equal(doc.layers[1].pixels, before[1])


def test_a_move_past_the_whole_canvas_leaves_only_fill():
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    assert (shifted(pixels, 4, 0, 9) == 9).all()
    assert (shifted(pixels, 0, -3, 9) == 9).all()


def test_a_macro_replays_it_exactly():
    by_hand = frames_indexed(4)
    run(by_hand, dx=1, dy=-1, every=2)
    replayed = frames_indexed(4)
    macro = Macro("m", "M", (MacroStep("frame_jitter", {"dx": 1, "dy": -1, "every": 2}),))
    outcome = replay(macro, replayed)
    assert (outcome.applied, outcome.refused_at) == (1, None)
    for mine, theirs in zip(replayed.layers, by_hand.layers):
        np.testing.assert_array_equal(mine.pixels, theirs.pixels)


@pytest.mark.parametrize(
    ("make", "enabled", "tip"),
    [
        (lambda: frames_indexed(2), True, FrameJitterOperation.status_tip),
        (lambda: frames_indexed(2, opaque_palette()), False, NO_TRANSPARENT_INDEX_REASON),
        (lambda: frames_rgba(2, hidden=(0,)), False, TOO_FEW_FRAMES_REASON),
    ],
    ids=["indexed", "no_transparent_index", "one_frame"],
)
def test_the_menu_row_greys_with_the_reason(window, make, enabled, tip):
    window._document = make()
    window._update_document_actions()
    action = window._operation_actions["frame_jitter"]
    assert action.isEnabled() is enabled
    assert action.statusTip() == tip


def test_running_it_from_the_window_is_one_undo_step(window):
    doc = frames_indexed(4)
    window._adopt_document(doc, None, append=True)
    before = originals(doc)
    assert window._apply_operation("frame_jitter", {"dx": 0, "dy": 1, "every": 2})
    window.undo()
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
