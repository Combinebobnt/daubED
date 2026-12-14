"""The Layers menu's per-layer flips, rotates and offset.

A separate file from `test_geometry_menu.py`, which covers the Image menu's
whole-image forms and is already long; its fixtures are reused by import.

What these pin that the core tests cannot: each action reaches its own
handler and moves only the active layer, a live tool lands first, a locked
or hidden layer greys all six with `layer_refusal`'s wording and refuses a
forced call outright, the quarter turns follow the canvas between square and
not, and the Layers panel thumbnail and the canvas both show what the
document holds after a flip, its undo and its redo.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.geom_ops import Anchor
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer, PixelKind, layer_refusal
from daubed.core.selection import Selection
from daubed.ui.main_window import LAYER_GEOMETRY_TIPS, QUARTER_TURN_NEEDS_SQUARE
from tests.test_geometry_menu import _accept_offset, _accept_with, _indexed_document

LAYER_GEOMETRY_IDS = tuple(LAYER_GEOMETRY_TIPS)

#: command id -> (handler, Edit menu description, what it does to the pixels).
#: The expected pixels come from plain numpy, not from `LayerTransform`, so a
#: transform that turned the wrong way would not be checked against itself.
NO_DIALOG_COMMANDS = {
    "layer-flip-h": (
        "flip_layer_horizontal", "Flip Layer Horizontal", lambda p: p[:, ::-1],
    ),
    "layer-flip-v": (
        "flip_layer_vertical", "Flip Layer Vertical", lambda p: p[::-1, :],
    ),
    "layer-rotate-cw": (
        "rotate_layer_clockwise", "Rotate Layer 90 Clockwise",
        lambda p: np.rot90(p, k=-1),
    ),
    "layer-rotate-ccw": (
        "rotate_layer_anticlockwise", "Rotate Layer 90 Anticlockwise",
        lambda p: np.rot90(p, k=1),
    ),
    "layer-rotate-180": (
        "rotate_layer_180", "Rotate Layer 180", lambda p: np.rot90(p, k=2),
    ),
}

ALL_HANDLERS = [handler for handler, _, _ in NO_DIALOG_COMMANDS.values()] + [
    "_offset_layer_command"
]


def _two_layer_document(size: Size = Size(6, 6)) -> Document:
    """Two layers of distinct, asymmetric indices, the bottom one active, so
    "only the active layer moved" is not the same claim as "the top one did"."""
    doc = _indexed_document(size=size)
    rng = np.random.default_rng(176)
    doc.layers[0].pixels[:] = rng.integers(1, 6, size=(size.h, size.w), dtype=np.uint8)
    upper = rng.integers(0, 6, size=(size.h, size.w), dtype=np.uint8)
    doc.layers.append(Layer(pixels=upper, name="L1"))
    doc.active_index = 0
    doc.validate()
    return doc


def _adopt(window, doc: Document) -> Document:
    window._adopt_document(doc, None)
    return doc


def _greyed_with(window, reason: str, ids=LAYER_GEOMETRY_IDS) -> None:
    for command_id in ids:
        action = window._actions[command_id]
        assert not action.isEnabled(), command_id
        assert action.statusTip() == reason, command_id


def _live(window, ids=LAYER_GEOMETRY_IDS) -> None:
    for command_id in ids:
        action = window._actions[command_id]
        assert action.isEnabled(), command_id
        assert action.statusTip() == LAYER_GEOMETRY_TIPS[command_id], command_id


# ----------------------------------------------------------------------
# Each action reaches its own command and moves the active layer alone
# ----------------------------------------------------------------------


@pytest.mark.parametrize("command_id", sorted(NO_DIALOG_COMMANDS))
def test_each_action_transforms_only_the_active_layer(window, command_id):
    """Through the real `QAction`, which is the only seam that catches two
    same-shaped slots wired the wrong way round."""
    _, description, expected = NO_DIALOG_COMMANDS[command_id]
    doc = _adopt(window, _two_layer_document())
    bottom, top = (layer.pixels.copy() for layer in doc.layers)
    layers = list(doc.layers)
    doc.selection = Selection.from_rect(Rect(1, 1, 2, 3))
    doc.offsets = Point(2, 5)

    window._actions[command_id].trigger()

    assert not np.array_equal(expected(bottom), bottom), "the fixture is symmetric"
    np.testing.assert_array_equal(doc.layers[0].pixels, expected(bottom))
    np.testing.assert_array_equal(doc.layers[1].pixels, top)
    assert doc.layers == layers, "a layer was replaced rather than edited"
    assert doc.selection == Selection.from_rect(Rect(1, 1, 2, 3))
    assert doc.offsets == Point(2, 5)
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == description
    assert window._actions["edit-undo"].text() == f"&Undo {description}"

    window._actions["edit-undo"].trigger()
    np.testing.assert_array_equal(doc.layers[0].pixels, bottom)
    np.testing.assert_array_equal(doc.layers[1].pixels, top)


def test_the_offset_action_rolls_only_the_active_layer(window, monkeypatch):
    doc = _adopt(window, _two_layer_document(Size(8, 6)))
    bottom, top = (layer.pixels.copy() for layer in doc.layers)
    _accept_offset(monkeypatch, 3, 2)

    window._actions["layer-offset"].trigger()

    np.testing.assert_array_equal(doc.layers[0].pixels, np.roll(bottom, (2, 3), axis=(0, 1)))
    np.testing.assert_array_equal(doc.layers[1].pixels, top)
    assert doc.size == Size(8, 6)
    assert doc.history.undo_description == "Offset Layer"


def test_the_upper_layer_moves_when_it_is_the_active_one(window):
    doc = _adopt(window, _two_layer_document())
    bottom, top = (layer.pixels.copy() for layer in doc.layers)
    window.layers_panel.list.setCurrentRow(window.layers_panel._row_for(1))
    assert doc.active_index == 1

    window._actions["layer-flip-h"].trigger()

    np.testing.assert_array_equal(doc.layers[0].pixels, bottom)
    np.testing.assert_array_equal(doc.layers[1].pixels, top[:, ::-1])


def test_offset_cancelled_records_nothing(window, monkeypatch):
    from daubed.ui.offset_dialog import OffsetDialog

    doc = _adopt(window, _two_layer_document(Size(8, 6)))
    before = doc.layers[0].pixels.copy()
    monkeypatch.setattr(OffsetDialog, "exec_", lambda self: QDialog.Rejected)

    assert window._offset_layer_command() is False

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


def test_offset_by_a_whole_canvas_records_nothing(window, monkeypatch):
    doc = _adopt(window, _two_layer_document(Size(8, 6)))
    before = doc.layers[0].pixels.copy()
    _accept_offset(monkeypatch, 8, -6)

    assert window._offset_layer_command() is False

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


@pytest.mark.parametrize("handler_name", ALL_HANDLERS)
def test_every_layer_geometry_handler_does_nothing_with_no_document(window, handler_name):
    for command_id in LAYER_GEOMETRY_IDS:
        assert not window._actions[command_id].isEnabled()
        assert window._actions[command_id].statusTip() == LAYER_GEOMETRY_TIPS[command_id]
    assert getattr(window, handler_name)() is False
    assert window.document is None


@pytest.mark.parametrize("handler_name", ALL_HANDLERS)
def test_a_live_tool_lands_before_the_layer_moves(window, monkeypatch, handler_name):
    """Spies on the real `commit_tool` and records what the layer held at
    that moment: the pre-transform pixels, so the commit came first."""
    doc = _adopt(window, _two_layer_document())
    before = doc.layers[0].pixels.copy()
    _accept_offset(monkeypatch, 1, 1)
    seen = []
    original = window.canvas.commit_tool

    def spy():
        seen.append(doc.layers[0].pixels.copy())
        original()

    window.canvas.commit_tool = spy
    assert getattr(window, handler_name)() is True
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], before)
    assert not np.array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Locked and hidden layers: greyed with the reason, and refused outright
# ----------------------------------------------------------------------


@pytest.mark.parametrize("toggle", ["toggle_layer_lock", "toggle_layer_visibility"])
def test_a_locked_or_hidden_layer_greys_all_six_and_refuses_a_forced_call(
    window, monkeypatch, toggle
):
    """Greyed through the menu's own toggle, with `layer_refusal`'s sentence
    as every row's status tip. Then each handler is called anyway, as a stale
    enabled state or a script would: it reports the reason, changes no pixel,
    records nothing and leaves a live tool alone."""
    doc = _adopt(window, _two_layer_document())
    _live(window)
    getattr(window, toggle)()
    layer = doc.active_layer
    reason = layer_refusal(layer)
    assert reason
    _greyed_with(window, reason)

    before = [layer.pixels.copy() for layer in doc.layers]
    depth = len(doc.history.undo_items())
    _accept_offset(monkeypatch, 1, 1)
    commits = []
    window.canvas.commit_tool = lambda: commits.append("commit")
    for handler_name in ALL_HANDLERS:
        window._show_status_message("", 0)
        assert getattr(window, handler_name)() is False, handler_name
        assert window.status_message == reason, handler_name
    for layer, pixels in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert len(doc.history.undo_items()) == depth
    assert commits == []


def test_undoing_the_lock_brings_all_six_back(window):
    _adopt(window, _two_layer_document())
    window.toggle_layer_lock()
    _greyed_with(window, layer_refusal(window.document.active_layer))
    window._actions["edit-undo"].trigger()
    _live(window)


def test_picking_a_locked_layer_in_the_panel_greys_all_six(window):
    """Picking a row edits nothing, so this runs through
    `_after_active_layer_change` rather than `_update_document_actions`."""
    doc = _two_layer_document()
    doc.layers[1].locked = True
    _adopt(window, doc)
    _live(window)

    window.layers_panel.list.setCurrentRow(window.layers_panel._row_for(1))
    assert doc.active_index == 1
    _greyed_with(window, layer_refusal(doc.layers[1]))

    window.layers_panel.list.setCurrentRow(window.layers_panel._row_for(0))
    _live(window)


# ----------------------------------------------------------------------
# Quarter turns follow the canvas between square and not
# ----------------------------------------------------------------------

QUARTER_TURN_IDS = ("layer-rotate-cw", "layer-rotate-ccw")
OTHER_IDS = tuple(i for i in LAYER_GEOMETRY_IDS if i not in QUARTER_TURN_IDS)


def test_the_quarter_turns_grey_on_a_non_square_canvas_and_return_on_a_square_one(
    window, monkeypatch
):
    """The re-grey runs off `_update_document_actions`, which Canvas Size
    reaches through `_after_history_change`; the other four stay live
    throughout."""
    doc = _adopt(window, _two_layer_document(Size(8, 6)))
    _greyed_with(window, QUARTER_TURN_NEEDS_SQUARE, QUARTER_TURN_IDS)
    _live(window, OTHER_IDS)

    _accept_with(monkeypatch, Size(8, 8), Anchor.TOP_LEFT)
    window._actions["image-canvas-size"].trigger()
    assert doc.size == Size(8, 8)
    _live(window)

    window._actions["edit-undo"].trigger()
    assert doc.size == Size(8, 6)
    _greyed_with(window, QUARTER_TURN_NEEDS_SQUARE, QUARTER_TURN_IDS)


@pytest.mark.parametrize("handler_name", ["rotate_layer_clockwise", "rotate_layer_anticlockwise"])
def test_a_forced_quarter_turn_on_a_non_square_canvas_refuses(window, handler_name):
    doc = _adopt(window, _two_layer_document(Size(8, 6)))
    before = doc.layers[0].pixels.copy()

    assert getattr(window, handler_name)() is False

    assert window.status_message == QUARTER_TURN_NEEDS_SQUARE
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


# ----------------------------------------------------------------------
# What the canvas shows
# ----------------------------------------------------------------------


def test_the_layers_panel_thumbnail_follows_a_flip_its_undo_and_its_redo(window):
    """The active row's thumbnail matches a fresh panel's render of the same
    document after each step, and differs from the unflipped picture.

    Revert: drop `layer.touch()` from `Document.transform_layer`. The
    thumbnail cache keys on the layer's revision, so the row keeps showing the
    unflipped layer. Frame View keys on the same revision. Both layers are
    opaque, so the list's base colour (which a themed window and a bare panel
    need not share) shows through neither image.
    """
    from daubed.ui.layers_panel import LayersPanel

    size = Size(16, 16)
    left_red = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    left_red[...] = (20, 40, 200, 255)
    left_red[:, :5] = (230, 30, 30, 255)
    plain = np.full((size.h, size.w, 4), (90, 160, 90, 255), dtype=np.uint8)
    document = Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=left_red, name="Bottom"), Layer(pixels=plain, name="Top")],
    )
    document.active_index = 0
    window._adopt_document(document, None)
    panel = window.layers_panel

    def thumbnail(of_panel):
        of_panel.render_pending()
        item = of_panel.list.item(of_panel._row_for(document.active_index))
        box = of_panel.thumbnail_box
        return item.icon().pixmap(box, box).toImage()

    def fresh():
        reference = LayersPanel(box=panel.thumbnail_box)
        try:
            reference.set_document(document)
            return thumbnail(reference)
        finally:
            reference.deleteLater()

    unflipped = thumbnail(panel)
    assert unflipped == fresh()
    for step, expected in (
        ("layer-flip-h", left_red[:, ::-1]),
        ("edit-undo", left_red),
        ("edit-redo", left_red[:, ::-1]),
    ):
        window._actions[step].trigger()
        np.testing.assert_array_equal(document.layers[0].pixels, expected)
        shown = thumbnail(panel)
        assert shown == fresh(), f"stale thumbnail after {step}"
        assert (shown == unflipped) == (step == "edit-undo"), step


def test_the_canvas_shows_the_flipped_layer_and_its_undo_and_redo(window, qapp):
    """Truecolour, two layers, the top one partly transparent over an
    asymmetric bottom. A smoke test of the whole path: the item claims its
    whole layer as damage, so the canvas redraws in full whatever the layer's
    revision says, and a missing layer touch shows in the thumbnail test above
    rather than here."""
    from tests.display_oracle import assert_display_matches
    from tests.test_canvas_widget import render_to_image

    size = Size(12, 10)
    ys, xs = np.mgrid[0 : size.h, 0 : size.w]
    bottom = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    bottom[..., 0], bottom[..., 1], bottom[..., 2] = xs * 20, ys * 25, 90
    bottom[..., 3] = 255
    top = np.zeros_like(bottom)
    top[2:8, 1:5] = (230, 60, 150, 180)
    document = Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=bottom, name="Bottom"), Layer(pixels=top, name="Top")],
    )
    document.active_index = 1
    window._adopt_document(document, None)
    window.show()
    qapp.processEvents()

    def check_display():
        render_to_image(window.canvas)
        assert_display_matches(window.canvas._item._compositor._buffer.array, document)

    check_display()
    window._actions["layer-flip-h"].trigger()
    np.testing.assert_array_equal(document.layers[1].pixels, top[:, ::-1])
    check_display()
    window._actions["edit-undo"].trigger()
    np.testing.assert_array_equal(document.layers[1].pixels, top)
    check_display()
    window._actions["edit-redo"].trigger()
    np.testing.assert_array_equal(document.layers[1].pixels, top[:, ::-1])
    check_display()
