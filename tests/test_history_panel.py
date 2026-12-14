"""The History dock.

Everything here is about the panel being a *view*: the rows are the stack's
own order, the position is the stack's own position, and a click asks for a
rewind rather than performing one. The test that matters most is the last -
the panel must not be able to move the document by itself, because the window's
undo does four other things a direct stack call would skip.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import Qt

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.history.stack import HistoryStack
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.ui.history_panel import (
    BASE_ROW_EVICTED_TEXT,
    BASE_ROW_TEXT,
    HistoryPanel,
)


@pytest.fixture
def panel(qapp):
    widget = HistoryPanel()
    yield widget
    widget.deleteLater()


def _document(layers: int = 3) -> Document:
    entries = np.array([[0, 0, 0, 0], [255, 0, 0, 255]], dtype=np.uint8)
    return Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.zeros((4, 4), np.uint8), name=f"L{n}")
            for n in range(layers)
        ],
        palette=Palette(entries=entries, trns_length=2),
    )


def _edited(edits: int = 3) -> Document:
    document = _document()
    for _ in range(edits):
        layer = document.active_layer
        commands.set_layer_field(
            document,
            document.active_index,
            "visible",
            not layer.visible,
            description="Layer Visibility",
        )
    return document


def rows(panel) -> list[str]:
    return [panel.list.item(row).text() for row in range(panel.list.count())]


def test_with_no_document_the_list_is_empty_and_says_so(panel):
    assert rows(panel) == []
    assert panel.note.text() == "No image open."


def test_the_base_row_is_the_document_before_any_edit(panel):
    panel.set_document(_document())
    assert rows(panel) == [BASE_ROW_TEXT]
    assert panel.position == 0


def test_the_rows_are_the_stacks_own_order_oldest_first(panel):
    panel.set_document(_edited(3))
    assert rows(panel) == [BASE_ROW_TEXT] + ["Layer Visibility"] * 3
    assert panel.position == 3
    assert panel.list.currentRow() == 3


def test_the_future_is_shown_after_the_present_not_backwards(panel):
    """`redo_items()` is a stack, so its last entry is the step immediately
    after the current position. Printed in stack order the future would read
    backwards, which is worse than not showing it."""
    document = _document()
    for name in ("First", "Second"):
        commands.set_layer_field(
            document, document.active_index, "name", name, description=name
        )
    document.history.undo(document)
    document.history.undo(document)
    panel.set_document(document)

    assert rows(panel) == [BASE_ROW_TEXT, "First", "Second"]
    assert panel.position == 0


def test_an_undone_step_is_dimmed_but_still_selectable(panel):
    """Disabled would be the obvious way to draw the future, and it would make
    the list unable to do the thing it is for: clicking forward into it."""
    document = _edited(2)
    document.history.undo(document)
    panel.set_document(document)

    from PyQt5.QtGui import QPalette

    future = panel.list.item(2)
    assert future.flags() & Qt.ItemIsSelectable
    # Compared against the palette entry itself rather than against an
    # unstyled sibling: a sibling's default brush is black, so the assertion
    # would pass on a theme where disabled text is also black and the future
    # was in fact indistinguishable.
    dimmed = panel.palette().brush(QPalette.Disabled, QPalette.Text).color()
    assert future.foreground().color() == dimmed
    assert panel.list.item(1).foreground().color() != dimmed


def test_a_dimmed_row_follows_a_live_theme_switch(panel, qapp):
    """`setForeground` hands Qt a `QBrush` that gets captured onto the item
    at insert time rather than re-resolved later, so without `changeEvent`
    calling `refresh()`, an already-dimmed row keeps painting its old-theme
    grey after a live switch. This fails without that wiring."""
    from PyQt5.QtGui import QPalette

    from daubed.ui.theme import apply_palette

    document = _edited(2)
    document.history.undo(document)
    panel.set_document(document)

    before = panel.palette().brush(QPalette.Disabled, QPalette.Text).color()
    assert panel.list.item(2).foreground().color() == before

    apply_palette(qapp, "dark")
    qapp.processEvents()

    after = panel.palette().brush(QPalette.Disabled, QPalette.Text).color()
    assert after != before
    assert panel.list.item(2).foreground().color() == after


def test_clicking_a_row_asks_for_a_rewind_rather_than_performing_one(panel):
    document = _edited(3)
    asked = []
    panel.set_document(document)
    panel.rewind_requested.connect(asked.append)

    panel.list.setCurrentRow(1)
    assert asked == [1]
    # The panel did not move the document: that is the window's job.
    assert len(document.history.undo_items()) == 3


def test_refreshing_does_not_look_like_a_click(panel):
    """Repopulating a list selects a row, and without the guard every rebuild
    would ask for a rewind to wherever the document already is."""
    document = _edited(2)
    asked = []
    panel.set_document(document)
    panel.rewind_requested.connect(asked.append)
    panel.refresh()
    panel.refresh()
    assert asked == []


def test_selecting_the_current_position_asks_for_nothing(panel):
    document = _edited(2)
    asked = []
    panel.set_document(document)
    panel.rewind_requested.connect(asked.append)
    panel.list.setCurrentRow(panel.position)
    assert asked == []


# Control: reverted by dropping the `RightButton` swallow in
# `_HistoryList.mousePressEvent`; this goes red.
def test_a_right_press_on_another_row_asks_for_no_rewind(panel, qapp):
    """A right-click is how the context menu opens, and a row it made current
    would undo or redo the document just before Transfer Steps reads it."""
    from PyQt5.QtTest import QTest

    document = _edited(3)
    document.history.undo(document)
    panel.set_document(document)
    panel.resize(240, 320)
    panel.show()
    qapp.processEvents()
    asked = []
    panel.rewind_requested.connect(asked.append)
    items = document.history.undo_items()

    for row in (3, 1):  # an undone row, then an older applied one
        point = panel.list.visualItemRect(panel.list.item(row)).center()
        QTest.mousePress(panel.list.viewport(), Qt.RightButton, Qt.NoModifier, point)
        QTest.mouseRelease(panel.list.viewport(), Qt.RightButton, Qt.NoModifier, point)

    assert asked == []
    assert panel.list.currentRow() == panel.position == 2
    assert document.history.undo_items() == items
    panel.hide()


def test_the_context_menu_offers_transfer_steps_once_an_image_is_open(panel):
    asked = []
    panel.transfer_requested.connect(lambda: asked.append(True))
    assert panel.list.contextMenuPolicy() == Qt.ActionsContextMenu
    assert panel.list.actions() == [panel.transfer_action]
    assert panel.transfer_action.isEnabled() is False

    panel.set_document(_edited(1))
    assert panel.transfer_action.isEnabled() is True
    panel.transfer_action.trigger()
    assert asked == [True]


def test_eviction_is_said_out_loud_rather_than_shown_as_a_shorter_list(panel):
    """A list that quietly lost its oldest rows reads as a bug, and this is
    the only place a user can see that the stack dropped them."""
    document = _document()
    # A real capped stack rather than a poke at a private: `history` is an
    # ordinary field, so a test can hand a document one with a small budget.
    document.history = HistoryStack(max_items=2)
    for name in ("A", "B", "C", "D"):
        commands.set_layer_field(
            document, document.active_index, "name", name, description=name
        )
    assert document.history.evicted

    panel.set_document(document)
    assert rows(panel)[0] == BASE_ROW_EVICTED_TEXT
    assert not panel.list.item(0).flags() & Qt.ItemIsSelectable
    assert panel.list.item(0).toolTip() != ""


def test_save_undo_draw_keeps_an_open_base_row_since_nothing_was_dropped(panel):
    """Permanently dirty, yet every step is still on the stack, so the base
    row can still be rewound to."""
    document = _edited(2)
    document.history.mark_clean()
    document.history.undo(document)
    commands.set_layer_field(
        document, document.active_index, "name", "drawn on", description="Draw"
    )
    assert document.history.permanently_dirty

    panel.set_document(document)
    assert rows(panel)[0] == BASE_ROW_TEXT
    assert panel.list.item(0).flags() & Qt.ItemIsSelectable


def test_eviction_short_of_the_saved_point_still_says_steps_were_dropped(panel):
    """Saved after the first eviction, so the clean pointer survives the next
    one and the document is not permanently dirty, but the opened state is
    already out of reach."""
    document = _document()
    document.history = HistoryStack(max_items=2)
    for name in ("A", "B", "C"):
        commands.set_layer_field(
            document, document.active_index, "name", name, description=name
        )
    document.history.mark_clean()
    commands.set_layer_field(
        document, document.active_index, "name", "D", description="D"
    )
    assert not document.history.permanently_dirty

    panel.set_document(document)
    assert rows(panel)[0] == BASE_ROW_EVICTED_TEXT
    assert not panel.list.item(0).flags() & Qt.ItemIsSelectable


def test_an_opacity_drag_shows_as_one_row_that_follows_it_live(window):
    """The panel rebuilds on every Layers panel change, so a top item replaced
    mid-drag shows its latest self rather than a row per tick, and a drag
    back to the start takes the row away again."""
    document = Document(
        size=Size(4, 4),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.full((4, 4, 4), 200, np.uint8), name="R")],
    )
    window._adopt_document(document, None)
    slider = window.layers_panel.opacity
    history = window.history_panel

    slider.setSliderDown(True)
    for value in range(99, 79, -1):
        slider.setValue(value)
        assert rows(history) == [BASE_ROW_TEXT, "Layer Opacity"]
    slider.setSliderDown(False)
    assert rows(history) == [BASE_ROW_TEXT, "Layer Opacity"]

    slider.setSliderDown(True)
    slider.setValue(50)
    slider.setValue(80)
    slider.setSliderDown(False)
    assert rows(history) == [BASE_ROW_TEXT, "Layer Opacity"]
    assert window._actions["edit-undo"].text().endswith("Layer Opacity")
