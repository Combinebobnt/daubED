"""The Palette panel.

Same discipline as the Layers dock: sequences rather than "the panel exists",
and the awkward real cases (more than one transparent index, a partial-alpha
entry, a document with no palette at all) rather than one tidy one.

This panel is a plain `QWidget`; it shares `ColourDock` with `ColoursPanel`
(see `test_colour_dock.py`), so identity (object name, permanent title) and
floating/re-docking behaviour are pinned there instead of here.
"""

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QImage, QKeyEvent

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_sort import DEFAULT_SORT_MODE, SORT_MODES
from daubed.ui.palette_panel import (
    COLUMNS,
    MIN_SWATCH,
    MIN_VISIBLE_ROWS,
    PALETTE_ORDER_LABELS,
    PalettePanel,
    PaletteStrip,
)


def palette_with(transparent=(0,), partial=(), size=256) -> Palette:
    entries = np.zeros((size, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(size, dtype=np.uint8)
    entries[:, 3] = 255
    for index in transparent:
        entries[index, 3] = 0
    for index in partial:
        entries[index, 3] = 128
    return Palette(entries=entries, trns_length=size)


def indexed_document(palette=None) -> Document:
    return Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((3, 4), dtype=np.uint8))],
        palette=palette if palette is not None else palette_with(),
    )


def rgba_document() -> Document:
    return Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((3, 4, 4), dtype=np.uint8))],
    )


@pytest.fixture
def panel(qapp):
    widget = PalettePanel()
    yield widget
    widget.deleteLater()


# ----------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------


def test_the_load_button_is_inert_until_given_the_window_action(panel):
    assert panel.load_button.text() == "Load..."
    assert panel.load_button.toolButtonStyle() == Qt.ToolButtonTextOnly
    assert panel.load_button.defaultAction() is None
    assert not panel.load_button.isEnabled()


def test_the_recolour_button_is_inert_until_given_the_window_action(panel):
    assert panel.recolour_button.text() == "Recolour..."
    assert panel.recolour_button.toolButtonStyle() == Qt.ToolButtonTextOnly
    assert panel.recolour_button.defaultAction() is None
    assert not panel.recolour_button.isEnabled()


def test_the_strip_shows_the_document_palette(panel):
    document = indexed_document()
    panel.set_document(document)
    assert panel.strip.palette_entries is document.palette
    assert panel.strip.rows() == 256 // COLUMNS


def test_a_short_palette_still_lays_out(panel):
    panel.set_document(indexed_document(palette_with(size=6)))
    assert panel.strip.rows() == 1
    assert "6 colours" in panel.note.text()


def test_a_full_palette_scrolls_rather_than_clips_when_the_dock_is_squeezed(
    panel, qapp
):
    """A dock too short to fit all 16 rows used to just cut the bottom ones
    off, drawn past the widget's own bounds, so nothing (mouse, keyboard, or
    a resize) could ever reach them again. A scrollbar is the fallback; every
    index must stay selectable regardless of how little height the dock has."""
    panel.set_document(indexed_document(palette_with(size=256)))
    panel.resize(160, 600)
    panel.show()
    qapp.processEvents()
    panel.resize(160, 90)
    qapp.processEvents()

    assert panel.strip_scroll.verticalScrollBar().isVisible()
    panel.strip.set_selected(255)
    assert panel.strip.selected_index == 255
    panel.hide()


def test_a_full_palette_needs_no_scrollbar_once_the_dock_has_room(panel, qapp):
    panel.set_document(indexed_document(palette_with(size=256)))
    panel.resize(160, 600)
    panel.show()
    qapp.processEvents()

    assert panel.strip.rows() == COLUMNS
    assert not panel.strip_scroll.verticalScrollBar().isVisible()
    panel.hide()


def test_the_scroll_area_never_shrinks_below_four_rows(panel, qapp):
    """A squeeze-then-regrow of the surrounding window used to leave this
    dock permanently smaller than before: `QMainWindow`'s dock-splitter
    geometry does not hand the space back on its own, so a floor here is what
    actually stops the strip degrading to something too short to be useful."""
    panel.set_document(indexed_document(palette_with(size=256)))
    panel.resize(160, 20)
    panel.show()
    qapp.processEvents()
    assert panel.strip_scroll.height() >= MIN_VISIBLE_ROWS * MIN_SWATCH
    panel.hide()


def test_the_four_row_floor_scales_with_the_actual_swatch_size(panel, qapp):
    """A floor fixed to `MIN_SWATCH` only guarantees four rows at the
    narrowest swatch edge possible: at any wider dock the real swatch is
    bigger than that, so four rows needs more than four `MIN_SWATCH`s."""
    panel.set_document(indexed_document(palette_with(size=256)))
    panel.resize(260, 20)
    panel.show()
    qapp.processEvents()
    edge = panel.strip.swatch_size()
    assert edge > MIN_SWATCH
    assert panel.strip_scroll.minimumHeight() >= MIN_VISIBLE_ROWS * edge
    panel.hide()


def test_every_transparent_index_is_reported_not_just_the_first(panel):
    """Real files carry more than one fully transparent entry, and a reference
    palette this program targets has an entry whose colour duplicates a
    non-transparent one, so transparency cannot be read off the colour."""
    panel.set_document(indexed_document(palette_with(transparent=(0, 247))))
    assert "0" in panel.note.text()
    assert "247" in panel.note.text()


def test_a_palette_with_nothing_transparent_says_so(panel):
    panel.set_document(indexed_document(palette_with(transparent=())))
    assert "none transparent" in panel.note.text()


def test_a_truecolour_document_has_no_palette_rather_than_an_empty_one(panel):
    """Two different empty states, and conflating them would be a lie."""
    panel.set_document(rgba_document())
    assert panel.strip.palette_entries is None
    assert "truecolour" in panel.note.text()


def test_no_document_says_no_document(panel):
    panel.set_document(None)
    assert panel.strip.palette_entries is None
    assert "No image open" in panel.note.text()


# ----------------------------------------------------------------------
# Hit-testing and hover
# ----------------------------------------------------------------------


def test_index_at_maps_position_to_index(qapp):
    strip = PaletteStrip()
    strip.set_palette(palette_with())
    strip.resize(COLUMNS * 10, 16 * 10)
    size = strip.swatch_size()
    assert strip.index_at(0, 0) == 0
    assert strip.index_at(size * 3 + 1, 0) == 3
    assert strip.index_at(1, size * 2 + 1) == COLUMNS * 2
    strip.deleteLater()


def test_index_at_returns_nothing_outside_the_grid(qapp):
    strip = PaletteStrip()
    strip.set_palette(palette_with(size=4))
    strip.resize(COLUMNS * 10, 10)
    size = strip.swatch_size()
    assert strip.index_at(size * 8, 0) == -1  # past the end of a 4-entry palette
    assert strip.index_at(0, size * 40) == -1
    assert strip.index_at(-1, 0) == -1
    strip.deleteLater()


def test_index_at_is_inert_without_a_palette(qapp):
    strip = PaletteStrip()
    assert strip.index_at(0, 0) == -1
    strip.deleteLater()


def test_the_readout_names_the_index_and_the_colour(panel):
    panel.set_document(indexed_document(palette_with(partial=(5,))))
    panel._on_hover(5)
    text = panel.readout.text()
    assert text.startswith("5")
    assert "#05" in text.upper()
    assert "128" in text  # the alpha, which is the point of showing rgba


def test_the_readout_clears_when_the_cursor_leaves(panel):
    panel.set_document(indexed_document())
    panel._on_hover(3)
    assert panel.readout.text()
    panel._on_hover(-1)
    assert panel.readout.text() == ""


# ----------------------------------------------------------------------
# Sequences
# ----------------------------------------------------------------------


def test_reopening_a_document_leaves_no_stale_strip(panel):
    """Indexed, truecolour, close, indexed again: the path where a panel
    keeps showing the previous document's palette."""
    first = indexed_document(palette_with(size=32))
    panel.set_document(first)
    assert panel.strip.rows() == 2

    panel.set_document(rgba_document())
    assert panel.strip.palette_entries is None

    panel.set_document(None)
    assert panel.strip.palette_entries is None

    panel.set_document(first)
    assert panel.strip.palette_entries is first.palette
    assert panel.strip.rows() == 2


def test_a_stale_readout_does_not_survive_a_document_change(panel):
    panel.set_document(indexed_document())
    panel._on_hover(9)
    assert panel.readout.text()
    panel.set_document(rgba_document())
    assert panel.readout.text() == ""


def test_hiding_and_showing_the_panel_keeps_its_contents(panel):
    document = indexed_document()
    panel.set_document(document)
    panel.show()
    panel.hide()
    panel.show()
    assert panel.strip.palette_entries is document.palette


def test_painting_a_palette_with_awkward_alpha_does_not_raise(panel, qapp):
    """The strip draws transparent and partial-alpha entries differently, and
    a paintEvent that raises prints to stderr rather than surfacing."""
    from PyQt5.QtGui import QPixmap

    panel.set_document(
        indexed_document(palette_with(transparent=(0, 247), partial=(1, 2)))
    )
    panel.strip.resize(COLUMNS * 10, 16 * 10)
    pixmap = QPixmap(panel.strip.size())
    panel.strip.render(pixmap)
    assert not pixmap.isNull()


# ----------------------------------------------------------------------
# Layout stability
# ----------------------------------------------------------------------


def test_hovering_a_swatch_does_not_widen_the_panel(panel):
    """Reported from the running program: the dock "self-expanded" when the
    mouse crossed it after being narrowed.

    The readout is empty until the cursor is over a swatch and then gains
    twenty-odd characters, and a label contributes its text width to the
    layout's minimum, so hovering ratcheted the whole dock wider, and it
    never came back.
    """
    panel.set_document(indexed_document())
    before = panel.minimumSizeHint().width()
    for index in (0, 5, 199, 255):
        panel._on_hover(index)
        assert panel.minimumSizeHint().width() == before, (
            f"hovering index {index} widened the panel"
        )


def test_the_strips_size_hint_does_not_depend_on_its_own_width(qapp):
    """The other half of the same defect, and the more insidious one.

    A size hint that reads `self.width()` feeds each layout pass into the next,
    so the widget ratchets outwards every time anything re-lays it out. Height
    genuinely does follow width here. That is what `heightForWidth` is for.
    """
    strip = PaletteStrip()
    strip.set_palette(palette_with())
    hints = []
    for width in (400, 220, 128, 60):
        strip.resize(width, 300)
        hints.append((strip.sizeHint().width(), strip.sizeHint().height()))
    assert len(set(hints)) == 1, f"size hint moved with width: {hints}"

    assert strip.hasHeightForWidth() is True
    assert strip.heightForWidth(320) > strip.heightForWidth(160)
    strip.deleteLater()


# ----------------------------------------------------------------------
# Selection: the pencil's colour source on an indexed document
# ----------------------------------------------------------------------


def test_a_fresh_strip_has_a_selection_because_a_pencil_always_has_a_colour(qapp):
    """Never -1. "No colour selected" is not a state a tool can be in, so the
    selection starts at an index rather than at nothing."""
    strip = PaletteStrip()
    strip.set_palette(palette_with())
    assert strip.selected_index == 0
    strip.deleteLater()


def test_selecting_emits_once_and_only_on_a_change(qapp):
    strip = PaletteStrip()
    strip.set_palette(palette_with())
    seen = []
    strip.selected.connect(seen.append)

    strip.set_selected(7)
    strip.set_selected(7)
    assert seen == [7]
    strip.deleteLater()


def test_an_out_of_range_selection_is_ignored_rather_than_clamped(qapp):
    """Clamping would move the colour under the user's hand and report it as
    theirs. A refused move leaves what they picked where they left it."""
    strip = PaletteStrip()
    strip.set_palette(palette_with())
    strip.set_selected(3)
    strip.set_selected(-1)
    strip.set_selected(9999)
    assert strip.selected_index == 3
    strip.deleteLater()


def test_the_arrow_keys_walk_the_grid_by_one_and_by_a_row(qapp):
    """Two-dimensional on screen, one-dimensional in the model. Someone
    looking at sixteen columns expects Down to move a row, not an entry."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QKeyEvent

    from daubed.ui.palette_panel import COLUMNS

    strip = PaletteStrip()
    strip.set_palette(palette_with())
    strip.set_selected(COLUMNS + 4)

    def press(key):
        strip.keyPressEvent(
            QKeyEvent(QKeyEvent.KeyPress, key, Qt.NoModifier)
        )

    press(Qt.Key_Right)
    assert strip.selected_index == COLUMNS + 5
    press(Qt.Key_Left)
    assert strip.selected_index == COLUMNS + 4
    press(Qt.Key_Up)
    assert strip.selected_index == 4
    press(Qt.Key_Down)
    assert strip.selected_index == COLUMNS + 4
    strip.deleteLater()


def test_return_activates_the_selected_entry(qapp):
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QKeyEvent

    strip = PaletteStrip()
    strip.set_palette(palette_with())
    strip.set_selected(6)
    seen = []
    strip.activated.connect(seen.append)
    strip.keyPressEvent(
        QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Return, Qt.NoModifier)
    )
    assert seen == [6]
    strip.deleteLater()


def test_a_shorter_palette_clamps_the_selection_rather_than_resetting_it(qapp):
    strip = PaletteStrip()
    strip.set_palette(palette_with())
    strip.set_selected(200)
    strip.set_palette(palette_with(size=16))
    assert strip.selected_index == 15
    strip.deleteLater()


# ----------------------------------------------------------------------
# The second entry, which the right button paints with
# ----------------------------------------------------------------------


def _press(strip, index, button, double=False, modifiers=None):
    """One mouse event on the swatch at `index`, through the real handler."""
    from PyQt5.QtCore import QPointF, Qt
    from PyQt5.QtGui import QMouseEvent

    if modifiers is None:
        modifiers = Qt.NoModifier
    size = strip.swatch_size()
    column, row = index % COLUMNS, index // COLUMNS
    where = QPointF(column * size + size // 2, row * size + size // 2)
    kind = (
        QMouseEvent.MouseButtonDblClick if double else QMouseEvent.MouseButtonPress
    )
    event = QMouseEvent(kind, where, button, button, modifiers)
    if double:
        strip.mouseDoubleClickEvent(event)
    else:
        strip.mousePressEvent(event)


def _strip_with(palette=None):
    strip = PaletteStrip()
    strip.set_palette(palette if palette is not None else palette_with())
    strip.resize(COLUMNS * MIN_SWATCH, COLUMNS * MIN_SWATCH)
    return strip


def test_a_right_click_sets_the_second_entry_and_leaves_the_first(qapp):
    """The gesture the whole feature hangs off. Both halves asserted: this
    handler did not look at the button at all before, so a right-click used to
    move the *primary* selection."""
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 4, Qt.LeftButton)
    _press(strip, 11, Qt.RightButton)
    assert strip.selected_index == 4
    assert strip.secondary_index == 11
    strip.deleteLater()


def test_a_left_click_sets_the_first_entry_and_leaves_the_second(qapp):
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 11, Qt.RightButton)
    _press(strip, 4, Qt.LeftButton)
    assert strip.selected_index == 4
    assert strip.secondary_index == 11
    strip.deleteLater()


def test_the_second_entry_emits_once_and_only_on_a_change(qapp):
    strip = _strip_with()
    seen = []
    strip.secondary.connect(seen.append)

    strip.set_secondary(7)
    strip.set_secondary(7)
    assert seen == [7]
    # ...unless forced, which is what the seeded default needs: the number can
    # be unchanged while the palette under it is not.
    strip.set_secondary(7, force=True)
    assert seen == [7, 7]
    strip.deleteLater()


def test_an_out_of_range_second_entry_is_ignored_rather_than_clamped(qapp):
    strip = _strip_with()
    strip.set_secondary(3)
    strip.set_secondary(-1)
    strip.set_secondary(9999)
    assert strip.secondary_index == 3
    strip.deleteLater()


def test_a_shorter_palette_clamps_both_entries(qapp):
    """The clamp existed for one index and had to learn the other; a second
    entry left past the end of a shorter palette is a tool painting with a
    value the document cannot hold."""
    strip = _strip_with()
    strip.set_selected(200)
    strip.set_secondary(190)
    strip.set_palette(palette_with(size=16))
    assert strip.selected_index == 15
    assert strip.secondary_index == 15
    strip.deleteLater()


def test_a_right_double_click_does_not_reach_the_recolour_gesture(qapp):
    """The regression the button check exists for. `activated` means "edit
    this entry", and the command behind it reads the *primary* selection. It
    has to, because Return and the keybind editor reach it with no index. A
    right-double-click sets the second entry on its press, so letting it
    activate would open the editor on the entry the user did not click."""
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 4, Qt.LeftButton)
    seen = []
    strip.activated.connect(seen.append)

    _press(strip, 11, Qt.RightButton)
    _press(strip, 11, Qt.RightButton, double=True)
    assert seen == []
    assert strip.selected_index == 4

    # The left button still activates, so this is a button check rather than
    # the gesture having been turned off.
    _press(strip, 11, Qt.LeftButton, double=True)
    assert seen == [11]
    strip.deleteLater()


def test_the_second_entry_starts_on_the_first_transparent_index(panel):
    """So a right-drag means "back to transparent" before anything is picked,
    which is the sprite edit this program exists for. The fixture's first
    transparent entry is deliberately not 0, or a panel that seeded nothing at
    all would pass."""
    panel.set_document(indexed_document(palette_with(transparent=(6, 9))))
    assert panel.secondary_index == 6


def test_a_palette_with_nothing_transparent_starts_the_second_entry_at_zero(panel):
    panel.set_document(indexed_document(palette_with(transparent=())))
    assert panel.secondary_index == 0


def test_refreshing_the_same_document_leaves_the_second_entry_alone(panel):
    """The shape of a recolour or an undo: the same document, fed again, with
    a new `Palette` object on it. Re-seeding here would yank the entry out
    from under the user on every palette edit they make."""
    document = indexed_document(palette_with(transparent=(6,)))
    panel.set_document(document)
    panel.strip.set_secondary(200)

    document.palette = palette_with(transparent=(6,))
    panel.set_document(document)
    assert panel.secondary_index == 200


def test_converting_to_indexed_seeds_the_second_entry_again(panel):
    """The case a document-identity check alone would miss: the conversion
    mutates the same `Document` rather than making a new one, so "is this a
    different document" answers no on the commonest way an indexed image comes
    into being here."""
    document = indexed_document(palette_with(transparent=(6,)))
    panel.set_document(document)
    panel.strip.set_secondary(200)

    document.palette = None  # what Convert to Truecolour leaves behind
    panel.set_document(document)
    document.palette = palette_with(transparent=(9,))
    panel.set_document(document)
    assert panel.secondary_index == 9


def test_opening_a_second_document_seeds_the_second_entry_again(panel):
    panel.set_document(indexed_document(palette_with(transparent=(6,))))
    panel.strip.set_secondary(200)
    panel.set_document(indexed_document(palette_with(transparent=(9,))))
    assert panel.secondary_index == 9


# ----------------------------------------------------------------------
# Marking a run: what Recolour Entries would touch
# ----------------------------------------------------------------------


def test_a_plain_click_marks_only_the_clicked_swatch(qapp):
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 4, Qt.LeftButton)
    assert strip.marked_indices == (4,)
    strip.deleteLater()


def test_a_shift_click_marks_a_contiguous_run_without_moving_the_anchor(qapp):
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 4, Qt.LeftButton)
    _press(strip, 8, Qt.LeftButton, modifiers=Qt.ShiftModifier)

    assert strip.marked_indices == (4, 5, 6, 7, 8)
    # The pencil's own index is the one that matters: a marking gesture must
    # never move it, whichever direction it is drawn in.
    assert strip.selected_index == 4
    strip.deleteLater()


def test_a_second_shift_click_redraws_the_run_from_the_same_anchor(qapp):
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 8, Qt.LeftButton)
    _press(strip, 4, Qt.LeftButton, modifiers=Qt.ShiftModifier)
    assert strip.marked_indices == (4, 5, 6, 7, 8)
    assert strip.selected_index == 8
    strip.deleteLater()


def test_a_ctrl_click_toggles_one_index_without_moving_the_anchor(qapp):
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 4, Qt.LeftButton)
    _press(strip, 20, Qt.LeftButton, modifiers=Qt.ControlModifier)
    assert strip.marked_indices == (4, 20)
    assert strip.selected_index == 4

    _press(strip, 20, Qt.LeftButton, modifiers=Qt.ControlModifier)
    assert strip.marked_indices == (4,)
    strip.deleteLater()


def test_a_ctrl_click_on_the_anchor_is_a_no_op(qapp):
    """The anchor is always marked; nothing about clicking it with Ctrl held
    is a mistake, it just has nothing to toggle."""
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 4, Qt.LeftButton)
    _press(strip, 4, Qt.LeftButton, modifiers=Qt.ControlModifier)
    assert strip.marked_indices == (4,)
    strip.deleteLater()


def test_a_plain_click_after_a_run_collapses_the_mark(qapp):
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 4, Qt.LeftButton)
    _press(strip, 8, Qt.LeftButton, modifiers=Qt.ShiftModifier)
    _press(strip, 12, Qt.LeftButton)
    assert strip.marked_indices == (12,)
    assert strip.selected_index == 12
    strip.deleteLater()


def test_a_right_click_does_not_disturb_the_marked_run(qapp):
    """The secondary gesture is unrelated to marking, so it must not touch
    it either way."""
    from PyQt5.QtCore import Qt

    strip = _strip_with()
    _press(strip, 4, Qt.LeftButton)
    _press(strip, 8, Qt.LeftButton, modifiers=Qt.ShiftModifier)
    _press(strip, 20, Qt.RightButton)
    assert strip.marked_indices == (4, 5, 6, 7, 8)
    strip.deleteLater()


def test_a_shorter_palette_drops_marked_indices_past_the_end(qapp):
    strip = _strip_with()
    strip.set_selected(4)
    strip._extend_marked_run(20)
    strip.set_palette(palette_with(size=10))
    assert strip.marked_indices == (4, 5, 6, 7, 8, 9)
    strip.deleteLater()


def test_refreshing_the_same_document_leaves_the_marked_run_alone(panel):
    """The same shape as the secondary-entry test above: a recolour or an
    undo hands the panel a new `Palette` object on the same `Document`, and
    that must not clear a run mid-edit."""
    document = indexed_document(palette_with(transparent=(6,)))
    panel.set_document(document)
    panel.strip.set_selected(4)
    panel.strip._extend_marked_run(8)

    document.palette = palette_with(transparent=(6,))
    panel.set_document(document)
    assert panel.strip.marked_indices == (4, 5, 6, 7, 8)


def test_opening_a_different_document_collapses_the_marked_run(panel):
    """A run marked in one document has no honest meaning in another, even
    when every index in it happens to still be in range."""
    panel.set_document(indexed_document(palette_with(transparent=(6,))))
    panel.strip.set_selected(4)
    panel.strip._extend_marked_run(8)

    panel.set_document(indexed_document(palette_with(transparent=(9,))))
    assert panel.strip.marked_indices == (panel.strip.selected_index,)


# ----------------------------------------------------------------------
# Sort modes: the grid is a permutation, the indices never move
# ----------------------------------------------------------------------


def scrambled_palette(size=256) -> Palette:
    """Red is still the index, so a rendered swatch names itself, but green and
    blue carry enough of every key that no mode is the identity.

    `palette_with` cannot do this job: it leaves green and blue at zero, so its
    luma is `0.299 * index` and a luminance sort comes back in file order. A
    permutation test run on it passes without ever permuting anything.
    """
    entries = np.zeros((size, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(size, dtype=np.uint8)
    entries[:, 1] = (np.arange(size, dtype=np.uint32) * 97 % 256).astype(np.uint8)
    entries[:, 2] = (np.arange(size, dtype=np.uint32) * 29 % 256).astype(np.uint8)
    entries[:, 3] = 255
    return Palette(entries=entries, trns_length=size)


def sorted_strip(qapp, mode, palette=None, edge=16):
    """A bare strip in `mode`, sized so every swatch is `edge` pixels.

    Parentless on purpose: the panel keeps its strip inside a scroll area that
    resizes it to the viewport, so a strip taken from a panel does not keep the
    width it was given and the swatch edge is not the one that was asked for.
    """
    palette = palette if palette is not None else scrambled_palette()
    strip = PaletteStrip()
    strip.set_palette(palette)
    strip.set_sort_mode(mode)
    strip.resize(COLUMNS * edge, strip.rows() * edge)
    assert strip.swatch_size() == edge
    return strip


def centre_of(position, edge=16):
    column, row = position % COLUMNS, position // COLUMNS
    return column * edge + edge // 2, row * edge + edge // 2


def rendered(widget) -> QImage:
    image = QImage(widget.size(), QImage.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


@pytest.mark.parametrize("mode", SORT_MODES)
def test_a_swatch_shows_and_reports_the_same_index_in_every_sort_mode(qapp, mode):
    """The whole feature in one assertion: what is painted at a position, what
    the hit-test answers there, and the permutation all name one index.

    The fixture's red channel is the index, so the pixel itself carries the
    number it is supposed to be.
    """
    strip = sorted_strip(qapp, mode)
    image = rendered(strip)
    for position in range(len(strip._order)):
        index = int(strip._order[position])
        x, y = centre_of(position)
        assert image.pixelColor(x, y).red() == index, (
            f"position {position} paints index {image.pixelColor(x, y).red()}, "
            f"not {index}"
        )
        assert strip.index_at(x, y) == index


def test_hit_testing_under_a_sort_mode_returns_the_index_not_the_position(qapp):
    strip = sorted_strip(qapp, "luminance")
    moved = [
        position
        for position in range(len(strip._order))
        if int(strip._order[position]) != position
    ]
    assert moved, (
        "luminance mode left the palette in file order, so this proves nothing"
    )
    for position in moved:
        assert strip.index_at(*centre_of(position)) == int(strip._order[position])


def test_shift_click_under_a_sort_mode_marks_the_visual_run_not_the_index_run(qapp):
    """The run is contiguous in *display position*, not raw index: under a
    mode that scrambles the order, "what's on screen between two clicks" and
    "every index numerically between them" are different sets."""
    from PyQt5.QtCore import Qt

    strip = sorted_strip(qapp, "luminance")
    low, high = 3, 9
    _press(strip, low, Qt.LeftButton)
    _press(strip, high, Qt.LeftButton, modifiers=Qt.ShiftModifier)

    expected = tuple(sorted(int(strip._order[p]) for p in range(low, high + 1)))
    naive_index_range = tuple(range(min(expected), max(expected) + 1))
    assert expected != naive_index_range, (
        "luminance mode left this sub-range in file order, so this proves nothing"
    )
    assert strip.marked_indices == expected
    strip.deleteLater()


@pytest.mark.parametrize("mode", SORT_MODES)
def test_the_mode_does_not_change_the_panels_geometry(panel, mode):
    """A permutation changes no dimension, and the dock's height is nearly
    spent, so a mode that resized anything would be spending it."""
    panel.set_document(indexed_document())
    before = (
        panel.strip.minimumSizeHint(),
        panel.strip.sizeHint(),
        panel.strip.rows(),
        panel.strip.heightForWidth(320),
    )
    panel.strip.set_sort_mode(mode)
    assert (
        panel.strip.minimumSizeHint(),
        panel.strip.sizeHint(),
        panel.strip.rows(),
        panel.strip.heightForWidth(320),
    ) == before


def test_painting_every_sort_mode_with_awkward_alpha_does_not_raise(panel):
    from PyQt5.QtGui import QPixmap

    panel.set_document(
        indexed_document(palette_with(transparent=(0, 247), partial=(1, 2)))
    )
    for mode in SORT_MODES:
        panel.strip.set_sort_mode(mode)
        panel.strip.resize(COLUMNS * 10, 16 * 10)
        pixmap = QPixmap(panel.strip.size())
        panel.strip.render(pixmap)
        assert not pixmap.isNull()


def test_sorting_the_view_never_touches_the_document_palette(panel):
    document = indexed_document()
    original = document.palette
    before = original.entries.tobytes()
    panel.set_document(document)
    for mode in SORT_MODES + SORT_MODES:
        panel.strip.set_sort_mode(mode)
    assert document.palette is original
    assert document.palette.entries.tobytes() == before


def test_panel_set_sort_mode_delegates_to_the_strip(panel):
    panel.set_document(indexed_document())
    panel.set_sort_mode("hue")
    assert panel.strip.sort_mode == "hue"
    assert panel.sort_mode == "hue"


def test_the_note_says_display_only_in_a_sorted_mode_nothing_in_index_mode(panel):
    panel.set_document(indexed_document())
    assert "display only" not in panel.note.text()
    panel.set_sort_mode("hue")
    assert "display only" in panel.note.text()
    assert "hue" in panel.note.text()
    panel.set_sort_mode("index")
    assert "display only" not in panel.note.text()


def test_the_note_names_a_compound_mode_in_words_not_by_its_id(panel):
    panel.set_document(indexed_document())
    panel.set_sort_mode("hue+luminance")
    assert "sorted by hue, then luminance (display only)" in panel.note.text()
    assert "hue+luminance" not in panel.note.text()


def test_changing_the_mode_through_the_panel_refreshes_the_note_immediately(panel):
    """`_refresh_note` is the panel's own call, not something the strip
    triggers - a mode change that only reordered the grid would leave the
    note naming the previous mode."""
    panel.set_document(indexed_document())
    panel.set_sort_mode("luminance")
    assert "luminance" in panel.note.text()


# ----------------------------------------------------------------------
# Sort modes: what must not move with the grid
# ----------------------------------------------------------------------


@pytest.mark.parametrize("mode", SORT_MODES[1:])
def test_changing_the_mode_keeps_the_selection_and_announces_nothing(panel, mode):
    """Only the swatch's screen position moves, so the pencil's colour cannot
    change because the view did."""
    panel.set_document(indexed_document())
    panel.strip.set_selected(37)
    announced = []
    panel.strip.selected.connect(announced.append)
    panel.strip.set_sort_mode(mode)
    assert panel.strip.selected_index == 37
    assert announced == []


def test_changing_the_mode_clears_the_hover(panel):
    panel.set_document(indexed_document())
    panel.strip._hover = 40
    seen = []
    panel.strip.hovered.connect(seen.append)
    panel.strip.set_sort_mode("hue")
    assert panel.strip._hover == -1
    assert seen == [-1]


def test_a_shorter_palette_under_a_sort_mode_clamps_and_reorders(panel):
    panel.set_document(indexed_document())
    panel.strip.set_sort_mode("hue")
    panel.strip.set_selected(200)
    short = palette_with(size=6)
    panel.set_document(indexed_document(short))
    assert len(panel.strip._order) == len(short)
    assert len(panel.strip._place) == len(short)
    assert panel.strip.selected_index == 5


def test_a_longer_palette_under_a_sort_mode_regrows_both_directions(panel):
    """The other half of the shrink case, and the quieter one: `inverse_order`
    sizes `_place` from the order it is handed, so a stale short order would
    build a short `_place` over a full grid rather than raising."""
    panel.set_document(indexed_document(palette_with(size=6)))
    panel.strip.set_sort_mode("hue")
    full = scrambled_palette(256)
    panel.set_document(indexed_document(full))
    assert len(panel.strip._order) == len(full)
    assert len(panel.strip._place) == len(full)
    assert sorted(int(i) for i in panel.strip._order) == list(range(len(full)))


def test_an_unknown_mode_degrades_to_the_default(panel):
    """A hand-edited settings file is the realistic source, and refusing to
    draw the palette is a worse answer than drawing it in file order."""
    panel.set_document(indexed_document())
    panel.strip.set_sort_mode("hue")
    panel.strip.set_sort_mode("frequency")
    assert panel.strip.sort_mode == DEFAULT_SORT_MODE


# ----------------------------------------------------------------------
# Sort modes: the arrows walk the grid, not the file
# ----------------------------------------------------------------------


def press(strip, key):
    strip.keyPressEvent(QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier))


def test_the_arrows_walk_visual_order_under_a_sort_mode(qapp):
    strip = sorted_strip(qapp, "luminance")
    start = int(strip._order[100])
    strip.set_selected(start)
    press(strip, Qt.Key_Right)
    assert strip.selected_index == int(strip._order[101])
    press(strip, Qt.Key_Down)
    assert strip.selected_index == int(strip._order[101 + COLUMNS])
    press(strip, Qt.Key_Left)
    assert strip.selected_index == int(strip._order[100 + COLUMNS])


def test_up_from_the_top_row_is_refused_rather_than_wrapping(qapp):
    """A negative position is legal numpy and returns an index from the far
    end, so an unguarded Up would jump to the bottom of the grid."""
    strip = sorted_strip(qapp, "hue")
    top = int(strip._order[3])
    strip.set_selected(top)
    press(strip, Qt.Key_Up)
    assert strip.selected_index == top


def test_right_from_the_last_position_is_refused(qapp):
    strip = sorted_strip(qapp, "hue")
    last = int(strip._order[len(strip._order) - 1])
    strip.set_selected(last)
    press(strip, Qt.Key_Right)
    assert strip.selected_index == last


def test_right_at_a_row_edge_still_wraps_to_the_next_row(qapp):
    strip = sorted_strip(qapp, "saturation")
    strip.set_selected(int(strip._order[COLUMNS - 1]))
    press(strip, Qt.Key_Right)
    assert strip.selected_index == int(strip._order[COLUMNS])


def test_an_arrow_with_no_palette_does_not_raise(panel):
    """`_place` is empty with no document, and indexing it would raise inside
    a key handler."""
    panel.set_document(None)
    press(panel.strip, Qt.Key_Down)
    assert panel.strip.palette_entries is None


def test_changing_the_mode_asks_for_a_repaint(qapp):
    """A rebuild without a repaint leaves the grid drawn in the old order while
    hit-testing answers in the new one, and nothing raises.

    Asserted against the repaint *request*, not against rendered pixels:
    `render()` paints whether or not one was ever asked for, so a pixel
    comparison here is green with the repaint deleted.
    """
    strip = PaletteStrip()
    strip.set_palette(scrambled_palette())
    asked = []
    strip.update = lambda *args: asked.append(args)
    strip.set_sort_mode("hue")
    assert asked, "set_sort_mode reordered the grid without asking for a repaint"


def test_a_mode_that_is_already_set_asks_for_nothing(qapp):
    strip = PaletteStrip()
    strip.set_palette(scrambled_palette())
    strip.set_sort_mode("hue")
    asked = []
    strip.update = lambda *args: asked.append(args)
    strip.set_sort_mode("hue")
    assert asked == []


# ----------------------------------------------------------------------
# The Sort button: the per-image override
# ----------------------------------------------------------------------


def test_the_sort_buttons_menu_lists_every_mode_with_a_separator_before_the_pairs(
    panel,
):
    everything = panel.sort_button.menu().actions()
    assert [action.isSeparator() for action in everything].index(True) == 4
    labels = [action.text() for action in everything if not action.isSeparator()]
    assert labels == [text for _mode, text in PALETTE_ORDER_LABELS]


def test_every_sort_mode_has_exactly_one_menu_label_in_the_same_order():
    """A mode in `SORT_MODES` with no label appears in neither menu, and a
    label with no mode is refused by `set_sort_mode`, both with nothing red."""
    assert SORT_MODES == tuple(mode for mode, _ in PALETTE_ORDER_LABELS)


def test_the_sort_buttons_menu_mnemonics_are_unique(panel):
    keys = [
        action.text()[action.text().index("&") + 1].lower()
        for action in panel.sort_button.menu().actions()
        if not action.isSeparator()
    ]
    assert len(keys) == len(PALETTE_ORDER_LABELS)
    assert len(set(keys)) == len(keys), keys


def test_the_sort_buttons_menu_ticks_the_mode_the_grid_is_actually_showing(panel):
    panel.set_document(indexed_document())
    panel.strip.set_sort_mode("luminance")
    panel.sort_button.menu().aboutToShow.emit()
    ticked = [
        action.text()
        for action in panel.sort_button.menu().actions()
        if action.isChecked()
    ]
    assert ticked == ["&Luminance"]


def test_choosing_a_mode_from_the_sort_button_applies_but_does_not_persist(panel):
    """`PalettePanel` owns this control and calls only its own
    `set_sort_mode` - there is no settings object anywhere in reach, so a
    version of this that reached for one would fail loudly rather than
    quietly, which is the point of routing through the same method the
    override tests use."""
    panel.set_document(indexed_document())
    action = next(
        a for a in panel.sort_button.menu().actions() if a.text() == "&Hue"
    )
    action.trigger()
    assert panel.sort_mode == "hue"
    assert panel.strip.sort_mode == "hue"


def test_the_sort_button_is_disabled_with_no_palette(panel):
    assert panel.sort_button.isEnabled() is False
    panel.set_document(indexed_document())
    assert panel.sort_button.isEnabled() is True
    panel.set_document(None)
    assert panel.sort_button.isEnabled() is False


def test_the_sort_button_is_disabled_on_a_truecolour_document(panel):
    panel.set_document(indexed_document())
    assert panel.sort_button.isEnabled() is True
    panel.set_document(
        Document(
            size=Size(4, 3),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=np.zeros((3, 4, 4), dtype=np.uint8))],
        )
    )
    assert panel.sort_button.isEnabled() is False


def test_a_right_click_on_the_swatch_grid_still_sets_the_second_entry(panel):
    """The gesture the Sort button was added specifically to avoid touching.
    Regression coverage in addition to `test_a_right_click_sets_the_second_
    entry_and_leaves_the_first` in `PaletteStrip`'s own section: this is the
    same check through the panel, the level a context menu would have
    reached in the superseded design."""
    from PyQt5.QtCore import QPointF
    from PyQt5.QtGui import QMouseEvent

    panel.set_document(indexed_document())
    strip = panel.strip
    strip.resize(COLUMNS * MIN_SWATCH, strip.rows() * MIN_SWATCH)
    size = strip.swatch_size()
    where = QPointF(
        11 % COLUMNS * size + size // 2, 11 // COLUMNS * size + size // 2
    )
    event = QMouseEvent(
        QMouseEvent.MouseButtonPress,
        where,
        Qt.RightButton,
        Qt.RightButton,
        Qt.NoModifier,
    )
    strip.mousePressEvent(event)
    assert strip.secondary_index == 11


def test_every_sort_menu_item_carries_a_status_tip(panel):
    """The Sort popup is outside the menu bar, so the window-wide status tip
    walk never reaches it."""
    actions = [a for a in panel.sort_button.menu().actions() if not a.isSeparator()]
    assert actions
    assert [a.text() for a in actions if not a.statusTip()] == []
