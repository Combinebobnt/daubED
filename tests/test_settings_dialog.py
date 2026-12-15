"""The settings dialog, and the parts of the keybind system only a live window
can answer.

The bare-letter tests here are the reason this file drives real key events
rather than calling slots: whether a focused widget swallows a shortcut is a
fact about Qt's event routing, and nothing about calling `action.trigger()`
would show it.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
from PyQt5 import sip
from PyQt5.QtCore import QEvent, QPoint, Qt
from PyQt5.QtGui import QFontMetrics, QKeySequence, QPalette, QTextDocument
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
)

from daubed import theme_store
from daubed.core.document import Document, PixelKind
from daubed.core.geometry import Size
from daubed.core.layer import Layer
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.tools.brush import BrushTool
from daubed.ui import command_registry, settings_transfer, themes
from daubed.ui.document_strip import (
    DEFAULT_THUMBNAIL_BOX,
    MAX_THUMBNAIL_BOX,
    MIN_THUMBNAIL_BOX,
)
from daubed.ui.layers_panel import DEFAULT_THUMBNAIL_BOX as DEFAULT_LAYER_THUMBNAIL_BOX
from daubed.ui.layers_panel import MAX_THUMBNAIL_BOX as MAX_LAYER_THUMBNAIL_BOX
from daubed.ui.layers_panel import MIN_THUMBNAIL_BOX as MIN_LAYER_THUMBNAIL_BOX
from daubed.ui.main_window import MainWindow
from daubed.ui.settings import WindowSettings
from daubed.ui.settings_dialog import (
    DEFAULT_DIALOG_SIZE,
    MAX_THEME_LINES,
    NO_SETTINGS_STORE,
    NO_WASH_TEXT,
    SettingsDialog,
    SettingsImportDialog,
)
from daubed.ui.theme import apply_theme
from tests.qt_teardown import dispose

BRUSH_SIZE_DEFAULT = BrushTool().option("size")

#: A file name fragment HTML would misread, and its escaped form. Windows file
#: names cannot hold `<b>`, so there it is `&`, which still needs escaping.
if sys.platform == "win32":
    MARKUP_NAME, MARKUP_NAME_ESCAPED = "a&b", "a&amp;b"
else:
    MARKUP_NAME, MARKUP_NAME_ESCAPED = "<b>", "&lt;b&gt;"


def _indexed_document() -> Document:
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.arange(48, dtype=np.uint8).reshape(6, 8) % 3, name="Base")
        ],
        palette=Palette(entries=entries, trns_length=3),
    )


@pytest.fixture
def sample_png(tmp_path):
    path = tmp_path / "sample.png"
    png_doc.save(_indexed_document(), path)
    return path


@pytest.fixture
def window(qapp, tmp_path):
    """Shown and activated, because a `WindowShortcut` needs an active window.

    A hidden window would report every shortcut as never firing, which reads as
    the binding being wrong rather than as the harness not meeting Qt's own
    precondition for one to fire at all.
    """
    from PyQt5.QtCore import QSettings

    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    win = MainWindow(settings=WindowSettings(backend))
    win.show()
    QApplication.setActiveWindow(win)
    QTest.qWaitForWindowExposed(win)
    yield win
    win.close()
    dispose(qapp, win)


@pytest.fixture
def dialog(window):
    dlg = SettingsDialog(window)
    yield dlg
    dlg.close()
    dlg.deleteLater()


# ----------------------------------------------------------------------
# Shell
# ----------------------------------------------------------------------


def test_the_dialog_has_the_decided_tabs(dialog):
    titles = [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())]
    assert titles == ["General", "Appearance", "Theme", "Canvas", "Tools", "Keybinds"]


def tab_index(dialog, title: str) -> int:
    """A tab by name, never by position.

    **The trap this exists for was demonstrated, not reasoned about.** The
    visible-rows test below used to find its tab as `count() - 1`, so adding a
    fourth tab after Keybinds made it measure the *new* tab's viewport and stay
    green, confirmed by appending Tools last on purpose and watching the
    unmodified test pass. "Last" is a fragile way to find a tab, and the next
    one added would hit the same thing.
    """
    titles = [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())]
    assert title in titles, f"no {title!r} tab among {titles}"
    return titles.index(title)


def test_preferences_opens_the_dialog_and_reopening_reuses_it(window):
    window.show_preferences()
    first = window._settings_dialog
    assert first.isVisible()
    first.close()
    window.show_preferences()
    assert window._settings_dialog is first, "reopening should not lose the tab"


#: How many keybind rows the Keybinds tab must actually show.
#:
#: **Re-measured on 2026-08-26, when the Tools tab was added**, per this
#: comment's own closing instruction. Measured directly, on the Keybinds tab,
#: before and after that change: **16 rows in a 449px viewport at a 27px row,
#: identical either side**, so the fourth tab costs this page nothing.
#:
#: **Re-measured again on 2026-08-26, when the General tab gained a scroll
#: area**, per this comment's own closing instruction. Still **16 rows in a
#: 449px viewport**, unchanged, because the dialog's height did not move: it
#: had been opening at 590 all along and now *declares* 590.
#:
#: That is the correction this comment previously recorded from the other
#: side. The 9/10 figures it once carried were low because the dialog did not
#: open at `DEFAULT_DIALOG_SIZE` at all: the General tab's word-wrapped notes
#: gave it a 500px minimum, a tab's minimum floors the dialog's, and the
#: requested 400 was raised to 590 on show. Scrolling General removed that
#: floor, which is why the declared size had to be corrected to 590 in the same
#: change: left at 400 the dialog would finally have obeyed it and this tab
#: would have dropped to **9** rows, still passing the 8 below. A green run
#: through a halved viewport is exactly what this constant is too coarse to
#: catch, so it is not the guard for that: `test_the_dialog_opens_at_the_size
#: _it_declares` is, and it fails the moment declared and actual part company.
#:
#: If the dialog height moves again, re-measure rather than nudging this
#: constant to fit.
#:
#: The first draft of the *original* threshold was 10, against a believed
#: "1 row" before that fix. Both numbers were wrong, and the positive control
#: is what said so, kept as a reminder that this value is worth verifying
#: with a control, not just asserting.
MINIMUM_VISIBLE_ROWS = 8


def test_the_dialog_opens_at_the_size_it_declares(window):
    """The guard that generalises past any one tab.

    A tab whose content outgrows the dialog does not overflow or scroll: it
    raises the dialog's *minimum*, and `resize` to anything smaller is then
    silently ignored. `DEFAULT_DIALOG_SIZE`'s height had been a dead letter for
    exactly that reason: the General tab's word-wrapped notes floored the dialog
    at 590px while it asked for 400, and nothing noticed because nothing looked.

    The same shape as the pin `test_main_window.py` keeps on the main window's
    minimum size, and it fires for whichever tab grows next rather than only
    for the one that grew first.
    """
    dialog = SettingsDialog(window)
    try:
        dialog.show()
        QApplication.processEvents()
        assert dialog.minimumSizeHint().height() <= DEFAULT_DIALOG_SIZE[1], (
            f"the dialog cannot be smaller than "
            f"{dialog.minimumSizeHint().height()}px but declares "
            f"{DEFAULT_DIALOG_SIZE[1]}px, so the size it asks for is ignored"
        )
    finally:
        dialog.close()
        dialog.deleteLater()


#: Each control's tab, written out rather than read from the dialog: a table
#: taken from the page and compared against the page proves nothing.
CONTROL_TABS = {
    "new_image_width_box": "General",
    "new_image_height_box": "General",
    "new_image_white_box": "General",
    "new_image_skip_dialog_box": "General",
    "new_image_open_on_last_box": "General",
    "reopen_activates_existing_box": "General",
    "open_truecolour_box": "General",
    "open_truecolour_native_box": "General",
    "open_tagged_profile_combo": "General",
    "recent_limit_box": "General",
    "doom_transparent_index_box": "General",
    "confirm_discard_box": "General",
    "default_primary_button": "General",
    "default_secondary_button": "General",
    "levels_gamma_combo": "General",
    "export_settings_button": "General",
    "import_settings_button": "General",
    "theme_grid": "Theme",
    "new_theme_button": "Theme",
    "edit_theme_button": "Theme",
    "import_theme_button": "Theme",
    "export_theme_button": "Theme",
    "remove_theme_button": "Theme",
    "tool_icon_size_combo": "Appearance",
    "thumbnail_size_box": "Appearance",
    "layer_thumbnail_size_box": "Appearance",
    "favourite_rows_box": "Appearance",
    "favourite_columns_box": "Appearance",
    "keep_favourites_box": "Appearance",
    "colour_readout_combo": "Appearance",
    "hidpi_combo": "Appearance",
    "open_zoom_mode_combo": "Canvas",
    "zoom_interpolation_combo": "Canvas",
    "brush_outline_box": "Canvas",
    "tool_icon_cursor_box": "Canvas",
    "wash_button": "Canvas",
    "wash_clear_button": "Canvas",
    "onion_before_box": "Canvas",
    "onion_after_box": "Canvas",
    "onion_opacity_box": "Canvas",
    "onion_tint_box": "Canvas",
    "onion_wrap_box": "Canvas",
    "startup_tool_combo": "Tools",
    "tool_size_step_box": "Tools",
    "shift_aspect_combo": "Tools",
    "load_from_toolbar_button": "Tools",
}


def test_every_control_is_on_its_decided_tab(dialog):
    misplaced = [
        f"{name} is not on {title}"
        for name, title in CONTROL_TABS.items()
        if not dialog.tabs.widget(tab_index(dialog, title)).isAncestorOf(
            getattr(dialog, name)
        )
    ]
    assert misplaced == []


#: The longest a note on a preference page may run. Anything longer
#: belongs on a help page: the notes are there to be read beside the control.
NOTE_CHARACTER_CAP = 200


def _page_notes(dialog, title: str) -> list[QLabel]:
    page = dialog.tabs.widget(tab_index(dialog, title))
    return [
        label
        for label in page.findChildren(QLabel)
        if label.wordWrap() and label.text()
    ]


def test_no_preference_note_runs_past_the_cap(dialog):
    document = QTextDocument()
    long_notes = []
    checked = 0
    for title in ("General", "Appearance", "Theme", "Canvas"):
        for label in _page_notes(dialog, title):
            checked += 1
            document.setHtml(label.text())
            plain = document.toPlainText()
            if len(plain) > NOTE_CHARACTER_CAP:
                long_notes.append(f"{title}, {len(plain)}: {plain[:40]!r}")
    assert checked >= 20, "this test has stopped looking at the notes"
    assert long_notes == []


@pytest.mark.parametrize(
    ("title", "minimum_notes"),
    [("General", 9), ("Appearance", 6), ("Theme", 1), ("Canvas", 6), ("Tools", 3)],
)
def test_every_note_has_room_for_all_of_its_text(dialog, title, minimum_notes):
    """The regression test for what the scroll areas fixed.

    A word-wrapped `QLabel` reports a `minimumSizeHint` of roughly one line, so
    a column of them compresses to one line each rather than refusing to fit,
    and the text is then clipped *mid-glyph*, with the tops of letters showing.
    Six of the eight notes on this page rendered that way.

    `heightForWidth` is the check that catches it and `sizeHint` is not: the
    layout was satisfying every widget's stated minimum, so a
    minimum-versus-actual comparison reads as healthy while the text is cut in
    half on screen. Asked of every wrapped label on the page rather than a
    fixed list, so a note added later is covered by having been added.
    """
    dialog.tabs.setCurrentIndex(tab_index(dialog, title))
    dialog.show()
    QApplication.processEvents()

    clipped = []
    checked = 0
    for label in _page_notes(dialog, title):
        checked += 1
        needed = label.heightForWidth(label.width())
        if label.height() < needed:
            clipped.append(
                f"{label.text()[:40]!r} has {label.height()}px of {needed}px"
            )

    assert checked >= minimum_notes, (
        f"only {checked} wrapped notes found; this test has stopped looking at "
        "the page it is named for"
    )
    assert not clipped, f"{len(clipped)} note(s) clipped: {clipped}"


def test_the_keybinds_tab_opens_showing_a_usable_number_of_rows(window):
    """**Not** "the dialog fits inside its default size": that passes on the
    broken build too, where the whole dialog was 533x220.

    What went wrong is the opposite of the main window's defect: a `QScrollArea`
    caps its parent's size hint, so the dialog inherited a height the scroll
    area had already flattened and opened showing three rows of thirty-two. The
    thing worth pinning is therefore how much of the grid the viewport shows,
    measured against a real row's height rather than a pixel count that would
    drift with the font.

    The tab is selected **before** showing only because that is the cheaper of
    two equivalent paths: measured both ways, and switching after the dialog is
    up gives the same viewport, because the dialog keeps the size it was given
    rather than re-fitting itself to the current page.
    """
    dialog = SettingsDialog(window)
    try:
        dialog.tabs.setCurrentIndex(tab_index(dialog, "Keybinds"))
        dialog.show()
        QApplication.processEvents()

        row_height = dialog._keybind_edits["file-open"][0].height()
        assert row_height > 0, "a row must be laid out before it can be counted"
        visible = dialog.keybind_scroll.viewport().height() // row_height

        assert visible >= MINIMUM_VISIBLE_ROWS, (
            f"only {visible} keybind rows fit in a "
            f"{dialog.keybind_scroll.viewport().height()}px viewport"
        )
    finally:
        dialog.close()
        dialog.deleteLater()


def test_the_hidpi_control_is_disabled_and_says_why(dialog):
    """It has had storage since the settings layer was built and nothing
    reads it, so a live control would advertise a preference the program
    does not honour."""
    assert not dialog.hidpi_combo.isEnabled()
    assert dialog.hidpi_combo.toolTip()


@pytest.mark.parametrize(
    ("stored", "shown"), [("on", "on"), ("off", "off"), ("bogus", "auto")]
)
def test_the_hidpi_combo_shows_the_stored_mode(window, stored, shown):
    """The items carry the storage word as data, so the label can read as a
    word; a value this build has no item for falls back to Auto."""
    window._settings.hidpi_mode = stored
    reopened = SettingsDialog(window)
    try:
        assert reopened.hidpi_combo.currentData() == shown
    finally:
        reopened.close()
        reopened.deleteLater()


# ----------------------------------------------------------------------
# Keybind rows
# ----------------------------------------------------------------------


def test_there_is_exactly_one_row_per_command(dialog):
    assert set(dialog._keybind_edits) == {c.id for c in command_registry.commands()}


def test_a_row_starts_at_the_command_s_current_binding(dialog):
    edit = dialog._keybind_edits["file-open"][0]
    assert edit.keySequence() == QKeySequence("Ctrl+O")


def _shown_command_rows(dialog) -> set[str]:
    return {cid for cid, label in dialog._keybind_labels.items() if not label.isHidden()}


def _keybind_section(dialog, title: str):
    return next(s for s in dialog._keybind_sections if s.title == title)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ctrl+o", {"file-open"}),
        ("  OPEN...  ", {"file-open"}),
        ("edit", {c.id for c in command_registry.commands() if c.id.startswith("edit-")}),
    ],
)
def test_the_keybind_filter_matches_name_section_and_key(dialog, text, expected):
    """By key, by a name with stray case and spaces, and by section ("Undo"
    has no "edit" of its own). The whole row hides, not only its name."""
    dialog.keybind_filter_edit.setText(text)
    shown = _shown_command_rows(dialog)
    if text == "edit":
        assert expected <= shown and "file-open" not in shown
    else:
        assert shown == expected
    for edit in dialog._keybind_edits["file-save"]:
        assert edit.isHidden()

    dialog.keybind_filter_edit.clear()
    assert _shown_command_rows(dialog) == set(dialog._keybind_edits)


def test_the_keybind_filter_hides_empty_section_headers(dialog):
    """File's header stays and every other one goes, the wheel's note with
    it, and no divider is left above the first section still shown."""
    dialog.keybind_filter_edit.setText("ctrl+o")

    file_section = _keybind_section(dialog, "File")
    assert not any(widget.isHidden() for widget in file_section.chrome)
    assert file_section.divider.isHidden()
    for section in dialog._keybind_sections:
        if section is not file_section:
            assert all(widget.isHidden() for widget in section.chrome), section.title
    assert dialog.wheel_note.isHidden()

    dialog.keybind_filter_edit.setText("zoom")
    wheel = _keybind_section(dialog, "Mouse wheel")
    assert not wheel.chrome[0].isHidden()
    assert not _keybind_section(dialog, "View").divider.isHidden()


def test_the_keybind_filter_hides_the_column_titles_with_the_last_command(dialog):
    dialog.keybind_filter_edit.setText("no command is called this")
    assert _shown_command_rows(dialog) == set()
    assert all(title.isHidden() for title in dialog._keybind_column_titles)


def test_a_row_the_keybind_filter_hides_still_saves_its_edit(window, dialog):
    """Hiding is display only: an edit landing on a hidden row (a refusal
    putting it back, Reset All) must still reach the window and the store."""
    dialog.keybind_filter_edit.setText("ctrl+o")
    hidden = dialog._keybind_edits["file-save"][0]
    assert hidden.isHidden()

    hidden.setKeySequence(QKeySequence("Ctrl+Alt+F9"))

    assert window._actions["file-save"].shortcut() == QKeySequence("Ctrl+Alt+F9")
    assert window._settings.keybinds["file-save"] == "Ctrl+Alt+F9"


@pytest.mark.parametrize("text", ["edit", "new", "ctrl+shift", "unbound", "lasso", "layers"])
def test_the_keybind_filter_agrees_with_the_shortcuts_window(window, dialog, text):
    """One rule, so the same text leaves the same commands in both."""
    from daubed.ui.shortcuts_window import ShortcutsDialog

    shortcuts = ShortcutsDialog(None, window._keybinds)
    try:
        shortcuts._filter_edit.setText(text)
        in_window = {
            row.id
            for i, section in enumerate(shortcuts._sections)
            for j, row in enumerate(section.rows)
            if not shortcuts._tree.topLevelItem(i).child(j).isHidden()
        }
        dialog.keybind_filter_edit.setText(text)
        assert in_window, f"{text!r} matches nothing, so this compares nothing"
        assert _shown_command_rows(dialog) == in_window
    finally:
        shortcuts.close()
        shortcuts.deleteLater()


def test_the_keybind_filter_is_cleared_when_preferences_reopens(window):
    window.show_preferences()
    first = window._settings_dialog
    first.keybind_filter_edit.setText("ctrl+o")
    assert "file-save" not in _shown_command_rows(first)
    first.close()

    window.show_preferences()
    assert first.keybind_filter_edit.text() == ""
    assert _shown_command_rows(first) == set(first._keybind_edits)
    first.close()


def test_the_keybind_filter_survives_a_rebuild_of_the_tab(dialog):
    """A macro recorded with Preferences open rebuilds the tab; the filter
    box and the narrowing it shows both carry over."""
    dialog.keybind_filter_edit.setText("ctrl+o")
    dialog.rebuild_keybinds_tab()
    assert dialog.keybind_filter_edit.text() == "ctrl+o"
    assert _shown_command_rows(dialog) == {"file-open"}


def test_editing_a_row_rebinds_the_action_and_persists_it(window, dialog):
    dialog._keybind_edits["file-open"][0].setKeySequence(QKeySequence("Ctrl+Shift+O"))

    assert window._actions["file-open"].shortcut() == QKeySequence("Ctrl+Shift+O")
    assert window._settings.keybinds["file-open"] == "Ctrl+Shift+O"


def test_a_key_bound_to_toggle_layer_lock_here_locks_the_layer(
    window, dialog, sample_png
):
    """The command ships unbound, so its row is the only way to reach it by
    key. Revert: skip `_apply_keybind_to` in `apply_keybind` for any id."""
    window.load_path(sample_png)
    layer = window.document.active_layer
    assert window._actions["layer-lock"].shortcut() == QKeySequence()

    dialog._keybind_edits["layer-lock"][0].setKeySequence(QKeySequence("Ctrl+Alt+K"))
    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_K, Qt.ControlModifier | Qt.AltModifier)

    assert layer.locked is True
    assert window.document.history.undo_description == "Lock Layer"
    QTest.keyClick(window.canvas, Qt.Key_K, Qt.ControlModifier | Qt.AltModifier)
    assert layer.locked is False


def test_clearing_a_row_unbinds_the_command_rather_than_restoring_its_default(
    window, dialog
):
    """Unbinding is a choice the user is allowed to make. A Clear that quietly
    put the default back would leave no way to free a sequence at all."""
    dialog._keybind_edits["file-open"][0].clear()

    assert window._actions["file-open"].shortcut() == QKeySequence()
    assert window._keybinds["file-open"] == ("", "")


def test_default_puts_a_cleared_row_back(window, dialog):
    dialog._keybind_edits["file-open"][0].clear()
    dialog._reset_keybind("file-open")

    assert window._actions["file-open"].shortcut() == QKeySequence("Ctrl+O")


def test_a_conflicting_binding_is_refused_and_names_the_holder(
    window, dialog, monkeypatch
):
    """What a live keybind editor needs on top of applying each change at once.

    Qt makes two enabled actions sharing a sequence activate neither, silently,
    so a refusal is what stops the editor producing a program where the key the
    user just set does nothing.
    """
    seen = {}

    def fake_warning(parent, title, text, *args, **kwargs):
        seen["text"] = text
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(fake_warning))

    dialog._keybind_edits["file-save"][0].setKeySequence(QKeySequence("Ctrl+O"))

    assert "Open..." in seen["text"], seen
    # And nothing moved: Save keeps its own key, Open keeps Ctrl+O.
    assert window._actions["file-save"].shortcut() == QKeySequence("Ctrl+S")
    assert window._actions["file-open"].shortcut() == QKeySequence("Ctrl+O")
    assert dialog._keybind_edits["file-save"][0].keySequence() == QKeySequence("Ctrl+S")


TILE_MODE_IDS = ("view-tile-none", "view-tile-h", "view-tile-v", "view-tile-both")


# Controls: `_refresh_cycle_hints`, the accessible name or `_refuse` taking
# `label` rather than `listed_label` shows bare "Horizontal": red. The QLabel's
# first text is not one: `_refresh_cycle_hints` always replaces it.
def test_a_tiling_mode_row_names_its_submenu_and_a_refusal_names_it_too(
    window, dialog, monkeypatch
):
    """"Horizontal" alone means nothing in a list of every command, so the
    row, its key fields, the filter and a clash refusal all say "Tiling:
    Horizontal"; the menu item keeps its own short text."""
    assert [dialog._keybind_labels[cid].text() for cid in TILE_MODE_IDS] == [
        "Tiling: None", "Tiling: Horizontal", "Tiling: Vertical", "Tiling: Both"
    ]
    edit = dialog._keybind_edits["view-tile-h"][0]
    assert edit.accessibleName() == "Tiling: Horizontal primary key"
    assert window._actions["view-tile-h"].text() == "Hori&zontal"

    dialog.keybind_filter_edit.setText("tiling:")
    assert _shown_command_rows(dialog) == set(TILE_MODE_IDS)
    dialog.keybind_filter_edit.clear()

    seen = {}
    monkeypatch.setattr(
        QMessageBox, "warning",
        staticmethod(lambda parent, title, text, *a, **k: seen.setdefault("text", text)),
    )
    edit.setKeySequence(QKeySequence("F9"))
    dialog._keybind_edits["view-grid"][0].setKeySequence(QKeySequence("F9"))
    assert "the primary key for Tiling: Horizontal." in seen["text"], seen


def test_reset_all_returns_every_command_to_its_default(window, dialog, reset_prompt):
    dialog._keybind_edits["file-open"][0].setKeySequence(QKeySequence("Ctrl+Shift+O"))
    dialog._keybind_edits["file-save"][0].clear()
    reset_prompt.answer = True

    dialog.reset_all_keybinds()

    assert window._keybinds == command_registry.defaults()
    assert window._settings.keybinds == {}, "defaults are stored as no overrides"


# ----------------------------------------------------------------------
# Wheel rows
# ----------------------------------------------------------------------


def _stored_wheel_keys(window, tmp_path) -> dict[str, object]:
    """The `input/wheel_*` keys actually on disk, through a fresh `QSettings`
    on the same file, since the window's own object answers from its cache."""
    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import (
        KEY_WHEEL_ALT,
        KEY_WHEEL_CTRL,
        KEY_WHEEL_PLAIN,
        KEY_WHEEL_SHIFT,
    )

    window._settings.backend.sync()
    raw = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    return {
        key: raw.value(key)
        for key in (KEY_WHEEL_PLAIN, KEY_WHEEL_CTRL, KEY_WHEEL_SHIFT, KEY_WHEEL_ALT)
        if raw.contains(key)
    }


def test_the_wheel_combos_start_from_the_stored_value(window, dialog):
    from daubed.ui.settings import DEFAULT_WHEEL_BINDINGS

    for slot, action in DEFAULT_WHEEL_BINDINGS.items():
        assert dialog._wheel_combos[slot].currentData() == action

    window.set_wheel_binding("plain", "zoom")
    window.set_wheel_binding("alt", "scroll-vertical")
    reopened = SettingsDialog(window)
    try:
        assert reopened._wheel_combos["plain"].currentData() == "zoom"
        assert reopened._wheel_combos["ctrl"].currentData() == "zoom"
        assert reopened._wheel_combos["shift"].currentData() == "scroll-horizontal"
        assert reopened._wheel_combos["alt"].currentData() == "scroll-vertical"
    finally:
        reopened.close()
        reopened.deleteLater()


def test_changing_a_wheel_combo_reaches_the_store_and_the_canvas(
    window, dialog, tmp_path
):
    combo = dialog._wheel_combos["plain"]
    combo.setCurrentIndex(combo.findData("zoom"))

    assert window._settings.wheel_bindings["plain"] == "zoom"
    assert window.canvas.wheel_bindings["plain"] == "zoom"
    assert _stored_wheel_keys(window, tmp_path) == {"input/wheel_plain": "zoom"}
    assert window.status_message == "Wheel: Zoom"

    combo.setCurrentIndex(combo.findData("scroll-horizontal"))
    assert window._settings.wheel_bindings["plain"] == "scroll-horizontal"
    assert window.canvas.wheel_bindings["plain"] == "scroll-horizontal"


def test_the_wheel_combos_work_without_a_settings_store(qapp):
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        combo = dialog._wheel_combos["shift"]
        combo.setCurrentIndex(combo.findData("zoom"))
        assert unstored.canvas.wheel_bindings["shift"] == "zoom"
        assert unstored.canvas.wheel_bindings["plain"] == "scroll-vertical"
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_wheel_combos_are_built_from_the_action_list(dialog):
    from daubed.ui.settings import WHEEL_ACTIONS
    from daubed.ui.settings_dialog import WHEEL_ACTION_LABELS, WHEEL_SLOT_LABELS

    assert list(dialog._wheel_combos) == list(WHEEL_SLOT_LABELS)
    assert set(WHEEL_ACTION_LABELS) == set(WHEEL_ACTIONS)
    for combo in dialog._wheel_combos.values():
        assert combo.count() == len(WHEEL_ACTIONS)
        for index, action in enumerate(WHEEL_ACTIONS):
            assert combo.itemData(index) == action
            assert combo.itemText(index) == WHEEL_ACTION_LABELS[action]


def test_the_transfer_module_repeats_the_tab_wheel_labels_exactly():
    """The import summary's copies, kept apart so the transfer module does
    not pull in the dialog's widgets, must still read as the tab does."""
    from daubed.ui import settings_dialog

    assert settings_transfer.WHEEL_SLOT_LABELS == settings_dialog.WHEEL_SLOT_LABELS
    assert settings_transfer.WHEEL_ACTION_LABELS == settings_dialog.WHEEL_ACTION_LABELS


def test_a_wheel_row_default_button_restores_it_and_stores_nothing(
    window, dialog, tmp_path
):
    combo = dialog._wheel_combos["ctrl"]
    combo.setCurrentIndex(combo.findData("scroll-vertical"))
    assert _stored_wheel_keys(window, tmp_path) == {
        "input/wheel_ctrl": "scroll-vertical"
    }

    dialog._reset_wheel_binding("ctrl")

    assert combo.currentData() == "zoom"
    assert window.canvas.wheel_bindings["ctrl"] == "zoom"
    assert _stored_wheel_keys(window, tmp_path) == {}


def test_reset_all_also_restores_the_wheel_rows(window, dialog, tmp_path, reset_prompt):
    from daubed.ui.settings import DEFAULT_WHEEL_BINDINGS

    for slot in DEFAULT_WHEEL_BINDINGS:
        combo = dialog._wheel_combos[slot]
        combo.setCurrentIndex(combo.findData("scroll-horizontal"))
    # A slot already defaulting to it stores nothing: overrides only.
    overridden = [
        slot
        for slot, default in DEFAULT_WHEEL_BINDINGS.items()
        if default != "scroll-horizontal"
    ]
    assert len(_stored_wheel_keys(window, tmp_path)) == len(overridden)
    reset_prompt.answer = True

    dialog.reset_all_keybinds()

    assert window.canvas.wheel_bindings == DEFAULT_WHEEL_BINDINGS
    assert {s: c.currentData() for s, c in dialog._wheel_combos.items()} == (
        DEFAULT_WHEEL_BINDINGS
    )
    assert _stored_wheel_keys(window, tmp_path) == {}
    assert window.status_message == "All key, wheel and modifier bindings reset to defaults"


def _stored_constrain(window, tmp_path):
    """The Constrain key on disk, or None when only the default applies."""
    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_CONSTRAIN_MODIFIER

    window._settings.backend.sync()
    raw = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    return raw.value(KEY_CONSTRAIN_MODIFIER) if raw.contains(KEY_CONSTRAIN_MODIFIER) else None


def test_the_constrain_row_rebinds_the_canvas_and_stores_only_a_diff(
    window, dialog, tmp_path
):
    from daubed.ui.settings import CONSTRAIN_MODIFIERS

    combo = dialog.constrain_combo
    assert [combo.itemData(i) for i in range(combo.count())] == list(CONSTRAIN_MODIFIERS)
    assert combo.currentData() == "shift"

    combo.setCurrentIndex(combo.findData("alt"))
    assert window.canvas.constrain_modifier == "alt"
    assert _stored_constrain(window, tmp_path) == "alt"
    assert window.status_message == "Constrain: Alt"

    combo.setCurrentIndex(combo.findData("shift"))
    assert window.canvas.constrain_modifier == "shift"
    assert _stored_constrain(window, tmp_path) is None


def test_the_constrain_row_default_button_and_reset_all_restore_shift(
    window, dialog, tmp_path, reset_prompt
):
    combo = dialog.constrain_combo
    combo.setCurrentIndex(combo.findData("ctrl"))
    dialog._reset_constrain()
    assert combo.currentData() == "shift"
    assert _stored_constrain(window, tmp_path) is None

    combo.setCurrentIndex(combo.findData("ctrl"))
    reset_prompt.answer = True
    dialog.reset_all_keybinds()
    assert window.canvas.constrain_modifier == "shift"
    assert combo.currentData() == "shift"
    assert _stored_constrain(window, tmp_path) is None


def test_the_constrain_row_starts_from_the_window_and_survives_a_rebuild(window, dialog):
    window.set_constrain_modifier("ctrl")
    fresh = SettingsDialog(window)
    try:
        assert fresh.constrain_combo.currentData() == "ctrl"
    finally:
        fresh.close()
        fresh.deleteLater()
    dialog.rebuild_keybinds_tab()
    assert dialog.constrain_combo.currentData() == "ctrl"


def test_the_keybind_filter_finds_the_constrain_row(dialog):
    """Its section and label match, and no command column title is left
    above an empty command table."""
    section = _keybind_section(dialog, "Drawing modifiers")
    dialog.keybind_filter_edit.setText("constrain")
    assert not dialog.constrain_combo.isHidden()
    assert not section.chrome[0].isHidden()
    assert section.divider.isHidden()
    assert _shown_command_rows(dialog) == set()
    assert all(title.isHidden() for title in dialog._keybind_column_titles)

    dialog.keybind_filter_edit.setText("ctrl+o")
    assert dialog.constrain_combo.isHidden()
    assert section.chrome[0].isHidden()


# ----------------------------------------------------------------------
# Reset All confirmation
# ----------------------------------------------------------------------

#: The shipped wheel table, written out rather than read from
#: `DEFAULT_WHEEL_BINDINGS`, so a reset compared against it is not compared
#: against itself.
SHIPPED_WHEEL = {
    "plain": "scroll-vertical",
    "ctrl": "zoom",
    "shift": "scroll-horizontal",
    "alt": "tool-size",
}


def _spy(monkeypatch, owner, name) -> list:
    """Wrap `owner.name` so every call is recorded and still goes through."""
    calls = []
    original = getattr(owner, name)

    def recording(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, recording)
    return calls


def _spies(monkeypatch, *targets) -> dict:
    """`_spy` over several `(owner, name)` pairs, keeping each live list.

    A dict rather than one concatenated list: `+` copies the lists once, so
    calls recorded afterwards land in lists nobody is still looking at."""
    return {name: _spy(monkeypatch, owner, name) for owner, name in targets}


def _ini_bytes(window, tmp_path) -> bytes:
    assert window._settings.flush() is True
    return (tmp_path / "config.ini").read_bytes()


def _settings_from_copy(window, tmp_path, name: str) -> WindowSettings:
    """A store over a byte copy of the window's file under another name, so
    what it answers comes from disk and not from QSettings' same-file cache."""
    from PyQt5.QtCore import QSettings

    copy = tmp_path / name
    copy.write_bytes(_ini_bytes(window, tmp_path))
    return WindowSettings(QSettings(str(copy), QSettings.IniFormat))


@pytest.mark.parametrize(
    "result, expected",
    [
        (QMessageBox.Reset, True),
        (QMessageBox.Cancel, False),
        (0, False),
        (QMessageBox.Yes, False),
        (QMessageBox.Ok, False),
    ],
)
def test_the_reset_box_offers_reset_and_cancel_and_only_reset_says_yes(
    qapp, reset_prompt, monkeypatch, result, expected
):
    """The real function, with `exec_` answered. Cancel is both the default
    and the escape button, so Return on a fresh box and Escape both decline."""
    from PyQt5.QtWidgets import QWidget

    seen = []

    def answer(box):
        seen.append(
            dict(
                parent=box.parent(),
                title=box.windowTitle(),
                text=box.text(),
                buttons=box.standardButtons(),
                default=box.defaultButton() is box.button(QMessageBox.Cancel),
                escape=box.escapeButton() is box.button(QMessageBox.Cancel),
                format=box.textFormat(),
                icon=box.icon(),
            )
        )
        box.setParent(None)
        box.deleteLater()
        return result

    monkeypatch.setattr(QMessageBox, "exec_", answer)
    parent = QWidget()
    try:
        assert reset_prompt.real(parent, "Title?", "<b>Body</b>") is expected
    finally:
        parent.deleteLater()
    assert seen == [
        dict(
            parent=parent,
            title="Title?",
            text="<b>Body</b>",
            buttons=QMessageBox.Reset | QMessageBox.Cancel,
            default=True,
            escape=True,
            format=Qt.PlainText,
            icon=QMessageBox.Question,
        )
    ]


def _press_reset(dialog, scope: str, route: str) -> None:
    if route == "button":
        button = dialog.reset_tools_button if scope == "tools" else dialog.reset_all_button
        button.click()
    elif scope == "tools":
        dialog.reset_all_tool_defaults()
    else:
        dialog.reset_all_keybinds()


@pytest.mark.parametrize("route", ["button", "direct"])
@pytest.mark.parametrize("scope", ["tools", "keybinds"])
def test_each_reset_all_asks_once_with_its_own_scope(
    dialog, reset_prompt, scope, route
):
    """The two buttons share a label, so the copy is checked to belong to its
    own page: a swap would ask about wheel bindings from the Tools page."""
    from daubed.ui import settings_dialog

    _press_reset(dialog, scope, route)

    expected = {
        "tools": (settings_dialog.TOOLS_RESET_TITLE, settings_dialog.TOOLS_RESET_TEXT),
        "keybinds": (
            settings_dialog.KEYBINDS_RESET_TITLE,
            settings_dialog.KEYBINDS_RESET_TEXT,
        ),
    }[scope]
    assert reset_prompt.asked == [(dialog, *expected)]
    title, text = expected
    if scope == "tools":
        assert "tool" in title and "startup tool" in text and "wheel" not in text
    else:
        assert "wheel" in title and "keyboard" in text and "startup" not in text
    assert "cannot be undone" in text


def test_nothing_short_of_a_reset_all_asks(window, dialog, reset_prompt):
    """Opening, refreshing, switching tabs, rebuilding the key rows, every
    per-row reset and Load From Toolbar all act without the bulk question."""
    window.show_preferences()
    shown = window._settings_dialog
    for index in range(shown.tabs.count()):
        shown.tabs.setCurrentIndex(index)
    shown.refresh_tool_defaults()
    shown.rebuild_keybinds_tab()
    shown.close()

    dialog._tool_option_fields[("pencil", "spacing")].setValue(13)
    page = dialog.tabs.widget(tab_index(dialog, "Tools"))
    # Pencil owns Size, Tip, then Spacing: reset the third option row.
    [b for b in page.findChildren(QPushButton) if b.text() == "Default"][2].click()
    assert dialog._tool_option_fields[("pencil", "spacing")].value() == 1
    dialog._keybind_edits["file-open"][0].setKeySequence(QKeySequence("Ctrl+Shift+O"))
    dialog._reset_keybind("file-open")
    dialog._keybind_edits["file-save"][0].clear()
    combo = dialog._wheel_combos["plain"]
    combo.setCurrentIndex(combo.findData("zoom"))
    dialog._reset_wheel_binding("plain")
    window.select_tool("brush")
    window.options_strip.fields["size"].setValue(15)
    dialog.load_from_toolbar_button.click()

    assert reset_prompt.asked == []
    # And each still acted at once.
    assert window._keybinds["file-open"] == ("Ctrl+O", "")
    assert window._keybinds["file-save"] == ("", "")
    assert window.canvas.wheel_bindings["plain"] == "scroll-vertical"
    assert window._settings.tool_defaults == {"brush": {"size": 15}}


@pytest.mark.parametrize("scope", ["tools", "keybinds"])
def test_a_reset_all_asks_even_with_nothing_customized(
    window, dialog, reset_prompt, monkeypatch, scope
):
    """No comparison decides whether to ask, and turning off the unsaved-work
    question does not turn this one off: declined, nothing runs or reports."""
    window._settings.confirm_discard = False
    calls = _spies(
        monkeypatch,
        (window, "reset_tool_defaults"),
        (window, "set_keybind"),
        (window, "set_wheel_binding"),
        (dialog, "_report"),
    )

    _press_reset(dialog, scope, "button")

    assert len(reset_prompt.asked) == 1
    assert not any(calls.values()), calls


def _keybind_state(window, dialog) -> dict:
    """Everything a key or wheel reset could move, live and stored."""
    return dict(
        stored=window._settings.keybinds,
        stored_secondary=window._settings.secondary_keybinds,
        stored_wheel=window._settings.wheel_bindings,
        live=dict(window._keybinds),
        shortcuts={
            cid: (tuple(key.toString() for key in action.shortcuts()), action.toolTip())
            for cid, action in window._actions.items()
        },
        edits={
            cid: tuple(edit.keySequence().toString() for edit in edits)
            for cid, edits in dialog._keybind_edits.items()
        },
        hints={cid: label.text() for cid, label in dialog._keybind_labels.items()},
        canvas_wheel=dict(window.canvas.wheel_bindings),
        combos={slot: combo.currentData() for slot, combo in dialog._wheel_combos.items()},
        tool_defaults=window._settings.tool_defaults,
        status=window.status_message,
    )


def _seed_custom_keybinds(window, macro_dir):
    """A moved built-in, a cleared shipped key, a bound macro, an override
    for a command this session does not have, and two moved wheel slots."""
    from tests.test_macro_keybinds import _save

    _save(macro_dir, "flip", "Flip twice")
    window.reload_macros()
    stored = window._settings.keybinds
    stored["macro-run-absent"] = "F11"
    window._settings.keybinds = stored
    window.set_keybind("file-open", 0, "Ctrl+Shift+O")
    window.set_keybind("file-save", 0, "")
    window.set_keybind("macro-run-flip", 0, "F9")
    window.set_wheel_binding("plain", "zoom")
    window.set_wheel_binding("shift", "zoom")
    window.set_wheel_binding("alt", "zoom")
    window.set_tool_option_default("brush", "size", 13)


def test_declining_the_key_reset_changes_nothing_anywhere(
    window, reset_prompt, monkeypatch, tmp_path, macro_dir
):
    _seed_custom_keybinds(window, macro_dir)
    dialog = SettingsDialog(window)
    try:
        before = _keybind_state(window, dialog)
        before_bytes = _ini_bytes(window, tmp_path)
        setters = _spies(
            monkeypatch, (window, "set_keybind"), (window, "set_wheel_binding")
        )
        pending = []
        reset_prompt.during = lambda: pending.append(_keybind_state(window, dialog))

        dialog.reset_all_button.click()

        assert pending == [before], "something moved while the question was open"
        assert _keybind_state(window, dialog) == before
        assert not any(setters.values()), setters
        assert _ini_bytes(window, tmp_path) == before_bytes
        reread = _settings_from_copy(window, tmp_path, "cancelled-copy.ini")
        assert reread.keybinds == {
            "file-open": "Ctrl+Shift+O",
            "file-save": "",
            "macro-run-flip": "F9",
            "macro-run-absent": "F11",
        }
        assert reread.wheel_bindings == {
            "plain": "zoom",
            "ctrl": "zoom",
            "shift": "zoom",
            "alt": "zoom",
        }
    finally:
        dialog.close()
        dialog.deleteLater()


def test_confirming_the_key_reset_restores_keys_and_wheel_only(
    window, reset_prompt, monkeypatch, tmp_path, macro_dir
):
    """Built-in and macro rows go to their shipped keys (the macro's is none),
    every wheel slot to its own, and only those: the tool default and the
    absent command's override survive, on disk as well as live."""
    _seed_custom_keybinds(window, macro_dir)
    macros_before = sorted(path.name for path in macro_dir.iterdir())
    dialog = SettingsDialog(window)
    try:
        reports = _spy(monkeypatch, dialog, "_report")
        reset_prompt.answer = True

        dialog.reset_all_button.click()

        assert len(reset_prompt.asked) == 1
        assert window._keybinds["file-open"] == ("Ctrl+O", "")
        assert window._keybinds["file-save"] == ("Ctrl+S", "")
        assert window._keybinds["macro-run-flip"] == ("", "")
        assert window._keybinds == command_registry.defaults()
        assert window._actions["file-open"].shortcut() == QKeySequence("Ctrl+O")
        assert window._actions["macro-run-flip"].shortcut().isEmpty()
        assert dialog._keybind_edits["file-save"][0].keySequence() == QKeySequence("Ctrl+S")
        assert dialog._keybind_edits["macro-run-flip"][0].keySequence().isEmpty()
        assert window.canvas.wheel_bindings == SHIPPED_WHEEL
        assert {s: c.currentData() for s, c in dialog._wheel_combos.items()} == (
            SHIPPED_WHEEL
        )
        fresh = SettingsDialog(window)
        try:
            assert {c: lab.text() for c, lab in dialog._keybind_labels.items()} == {
                c: lab.text() for c, lab in fresh._keybind_labels.items()
            }, "the cycle hints did not follow the reset"
        finally:
            fresh.close()
            fresh.deleteLater()
        assert reports == [("All key, wheel and modifier bindings reset to defaults",)]

        reread = _settings_from_copy(window, tmp_path, "confirmed-copy.ini")
        assert reread.keybinds == {"macro-run-absent": "F11"}
        assert reread.wheel_bindings == SHIPPED_WHEEL
        assert reread.tool_defaults == {"brush": {"size": 13}}
        assert sorted(path.name for path in macro_dir.iterdir()) == macros_before
    finally:
        dialog.close()
        dialog.deleteLater()


def test_the_key_reset_passes_through_a_half_reset_clash(
    window, dialog, reset_prompt, monkeypatch
):
    """Open holds Save's default, Save is on F8. Whichever row is reset first
    meets the other still holding its key, which the per-row editor would
    refuse; the bulk reset must not, and both must land."""

    def refuse(*args, **kwargs):
        raise AssertionError("the reset ran into the conflict check")

    for name in ("warning", "critical", "information", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(refuse))
    window.set_keybind("file-save", 0, "F8")
    window.set_keybind("file-open", 0, "Ctrl+S")
    reset_prompt.answer = True

    dialog.reset_all_keybinds()

    assert window._actions["file-open"].shortcut() == QKeySequence("Ctrl+O")
    assert window._actions["file-save"].shortcut() == QKeySequence("Ctrl+S")
    assert window._settings.keybinds == {}


def test_an_open_shortcuts_window_follows_the_key_reset_and_keeps_its_filter(
    window, dialog, reset_prompt
):
    window.set_keybind("file-open", 0, "Ctrl+Shift+O")
    window.show_shortcuts()
    shortcuts = window._shortcuts_dialog
    shortcuts._filter_edit.setText("Open")

    def rows():
        found = []
        tree = shortcuts._tree
        for top in range(tree.topLevelItemCount()):
            section = tree.topLevelItem(top)
            for child in range(section.childCount()):
                item = section.child(child)
                if not item.isHidden():
                    found.append((item.text(0), item.text(1)))
        return found

    assert ("Open...", "Ctrl+Shift+O") in rows()
    reset_prompt.answer = True

    dialog.reset_all_keybinds()

    assert shortcuts._filter_edit.text() == "Open"
    visible = rows()
    assert ("Open...", "Ctrl+O") in visible
    assert all("open" in f"{label} {key}".lower() for label, key in visible)
    shortcuts.close()


def test_two_modifiers_may_hold_the_same_wheel_action(window, dialog, monkeypatch):
    """Unlike two actions sharing a key, two modifiers sharing a wheel action
    is well defined: each modifier still resolves to exactly one action."""

    def refuse(*args, **kwargs):
        raise AssertionError("a wheel binding was refused")

    for name in ("warning", "critical", "information", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(refuse))

    combo = dialog._wheel_combos["plain"]
    combo.setCurrentIndex(combo.findData("zoom"))

    assert combo.currentData() == "zoom"
    assert dialog._wheel_combos["ctrl"].currentData() == "zoom"
    assert window.canvas.wheel_bindings["plain"] == "zoom"
    assert window.canvas.wheel_bindings["ctrl"] == "zoom"


def _wheel(canvas, modifiers=Qt.NoModifier, dy=120) -> None:
    """One notch (away from the user by default), delivered as a real event."""
    from PyQt5.QtCore import QPoint, QPointF
    from PyQt5.QtGui import QWheelEvent

    pos = QPoint(137, 91)
    canvas.wheelEvent(
        QWheelEvent(
            QPointF(pos), QPointF(canvas.mapToGlobal(pos)), QPoint(0, 0),
            QPoint(0, dy), Qt.NoButton, modifiers, Qt.NoScrollPhase, False,
        )
    )


def test_a_wheel_row_changed_in_the_dialog_drives_real_wheel_events(window, dialog):
    """The combo tests above read the canvas's reported bindings; this one
    asks the wheel itself, so a binding the canvas reports but does not act
    on cannot pass. Ends on a row's own Default button and its status line."""
    from PyQt5.QtWidgets import QPushButton

    window._adopt_document(
        Document(
            size=Size(2048, 2048),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=np.zeros((2048, 2048, 4), np.uint8), name="L0")],
        ),
        None,
    )
    canvas = window.canvas
    canvas.zoom_actual()

    plain = dialog._wheel_combos["plain"]
    plain.setCurrentIndex(plain.findData("zoom"))
    _wheel(canvas)
    assert canvas.scale == 1.25
    _wheel(canvas, Qt.ControlModifier)
    assert canvas.scale == 1.5

    canvas.zoom_actual()
    ctrl = dialog._wheel_combos["ctrl"]
    ctrl.setCurrentIndex(ctrl.findData("scroll-vertical"))
    before = canvas.verticalScrollBar().value()
    _wheel(canvas, Qt.ControlModifier, dy=-120)
    assert canvas.scale == 1.0
    assert canvas.verticalScrollBar().value() != before

    grid = ctrl.parentWidget().layout()
    row, _column, _rows, _columns = grid.getItemPosition(grid.indexOf(ctrl))
    default_button = grid.itemAtPosition(row, 5).widget()
    assert isinstance(default_button, QPushButton)
    default_button.click()
    assert window.status_message == "Ctrl + Wheel: Zoom"
    _wheel(canvas, Qt.ControlModifier)
    assert canvas.scale == 1.25


def test_the_wheel_note_has_room_for_all_of_its_text(dialog):
    """A word-wrapped label compresses to one line rather than refusing to fit,
    so the grid could clip it mid-glyph while every minimum reads as met."""
    dialog.tabs.setCurrentIndex(tab_index(dialog, "Keybinds"))
    dialog.show()
    QApplication.processEvents()

    note = dialog.wheel_note
    assert note.isVisible()
    assert note.height() >= note.heightForWidth(note.width())


def test_the_preferences_shortcut_can_unbind_itself_and_the_menu_still_opens_it(
    window, dialog
):
    """A direct consequence of allowing unbinding, and deliberately not fixed:
    the menu item is the route that cannot be taken away."""
    dialog._keybind_edits["edit-preferences"][0].clear()

    assert window._actions["edit-preferences"].shortcut() == QKeySequence()
    assert window._actions["edit-preferences"].isEnabled()


def test_a_row_whose_action_is_missing_fails_loudly(window, monkeypatch):
    """A registry row with no action behind it renders a control that edits
    nothing, and it looks exactly like one that works."""
    ghost = command_registry.Command("file-teleport", "Teleport", "Ctrl+T")
    # The real table is captured *before* the substitution: a replacement that
    # called `commands()` would call the replacement.
    real = command_registry.commands()
    monkeypatch.setattr(command_registry, "commands", lambda: real + (ghost,))
    with pytest.raises(KeyError, match="file-teleport"):
        SettingsDialog(window)


def test_a_dialog_that_fails_to_build_dies_with_its_window(qapp, monkeypatch):
    """The pages built before the failing one must be the dialog's children
    from the start. Parentless, they outlive the window: ~400 widgets, which
    every later `apply_theme` repolishes."""
    # Qt builds its desktop widget pair on first need and keeps it for the
    # process, so it must exist before the snapshot, not appear inside it.
    qapp.desktop()
    # Addresses, not id(): a widget Qt created gets a fresh wrapper per call.
    before = {sip.unwrapinstance(w) for w in qapp.allWidgets()}
    win = MainWindow()
    ghost = command_registry.Command("file-teleport", "Teleport", "Ctrl+T")
    real = command_registry.commands()
    monkeypatch.setattr(command_registry, "commands", lambda: real + (ghost,))
    with pytest.raises(KeyError, match="file-teleport"):
        SettingsDialog(win)
    dispose(qapp, win)

    left = [w for w in qapp.allWidgets() if sip.unwrapinstance(w) not in before]
    assert not left, "leaked widgets:\n" + "\n".join(map(_describe_widget, left))


def _describe_widget(w) -> str:
    """Class, name, parent and window, so a leak names its source under `-q`."""
    top, parent = w.window(), w.parent()
    return (
        f"  {type(w).__name__} {w.objectName()!r}"
        f" parent={type(parent).__name__ if parent is not None else None}"
        f" window={type(top).__name__} {top.objectName()!r} {top.windowTitle()!r}"
    )


# ----------------------------------------------------------------------
# Bare letters against real focus
# ----------------------------------------------------------------------


def test_a_tool_key_switches_tools_from_the_canvas(window, sample_png):
    window.load_path(sample_png)
    window.select_tool("pencil")

    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_F)

    assert window.canvas.tool.name == "fill"
    assert window.tools_panel.selected_tool == "fill"
    assert window._tool_actions["fill"].isChecked()


def test_a_tool_key_does_nothing_while_no_document_is_open(window, sample_png):
    """The Tools panel disables its buttons with nothing open, so the keys have
    to agree with it, otherwise the shortcut is a way round the panel's own
    gating, and the shortcut wins."""
    assert window.document is None
    assert not window.tools_panel.buttons["fill"].isEnabled()
    assert not window._tool_actions["fill"].isEnabled()

    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_F)

    assert window.canvas.tool.name == "pencil"

    # And they come back together once something is open, still agreeing about
    # which tool is live: a group of disabled checkable actions can come back
    # ticking one the canvas is not actually driving.
    window.load_path(sample_png)
    assert window._tool_actions["fill"].isEnabled()
    live = window.canvas.tool.name
    assert window.tools_panel.selected_tool == live
    assert window._tool_actions[live].isChecked()


def test_return_commits_a_floating_paste_via_real_key_delivery(window, sample_png):
    """The physical half of `edit-commit`, which
    `test_main_window.py::test_edit_commit_commits_a_floating_piece_and_deselects`
    cannot cover: `.trigger()` proves the command's own logic, but says
    nothing about whether Qt's `WindowShortcut` context actually delivers a
    real Return keypress to it while the canvas, not a menu, holds focus,
    the exact case Enter exists for. Needs this file's shown-and-activated
    `window` fixture; the plain one in `test_main_window.py` never becomes
    active, so a real shortcut here would report as never firing regardless
    of whether the binding is right."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    assert window.canvas.tool_is_live is True

    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_Return)

    assert window.canvas.tool_is_live is False
    assert window.document.selection is None


def test_a_tool_key_still_fires_with_a_tool_option_focused(window, sample_png):
    """Measured, not assumed, and it was wrong the first time: a plain QSpinBox
    claims unmodified letters through `ShortcutOverride` and swallows them, so
    the key silently did nothing while a brush size had focus."""
    window.load_path(sample_png)
    window.select_tool("brush")
    field = window.options_strip.fields["size"]
    # The strip rebuilds its widgets when the tool changes, so the new spin box
    # has to reach the screen before it can take focus: without this it is
    # the canvas that still holds it, and the test would pass for the wrong
    # reason.
    QApplication.processEvents()

    field.setFocus(Qt.OtherFocusReason)
    QApplication.processEvents()
    assert QApplication.focusWidget() is field
    QTest.keyClick(field, Qt.Key_S)

    assert window.canvas.tool.name == "select"


def test_a_tool_option_still_takes_its_own_keys(window, sample_png):
    """The override is declined only for letters, which the box rejects anyway,
    so nothing it can actually use was given away."""
    window.load_path(sample_png)
    window.select_tool("brush")
    field = window.options_strip.fields["size"]
    field.setValue(3)

    field.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(field, Qt.Key_Up)

    assert field.value() == 4


def test_a_bare_letter_does_not_fire_while_text_is_being_typed(window, sample_png):
    """A text field must win: typing a layer name is not a tool switch."""
    window.load_path(sample_png)
    window.select_tool("pencil")

    typing = QLineEdit(window)
    typing.show()
    typing.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(typing, Qt.Key_F)

    assert typing.text() == "f"
    assert window.canvas.tool.name == "pencil"


def test_a_keybind_editor_row_captures_keys_instead_of_firing_them(window, dialog):
    """The editor is full of text-entry widgets by design: pressing a key in a
    row has to record it, not run the command it names."""
    window.select_tool("pencil")
    edit = dialog._keybind_edits["layer-rename"][0]
    assert isinstance(edit, QKeySequenceEdit)

    edit.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(edit, Qt.Key_F)

    assert window.canvas.tool.name == "pencil", "the tool must not have switched"


def test_a_rebound_tool_key_works_at_its_new_home(window, dialog, sample_png):
    window.load_path(sample_png)
    window.select_tool("pencil")
    dialog._keybind_edits["tool-select"][0].setKeySequence(QKeySequence("N"))

    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_N)

    assert window.canvas.tool.name == "select"


def _brush_at(window, sample_png, size):
    window.load_path(sample_png)
    window.select_tool("brush")
    window.canvas.tool.set_option("size", size)
    window.options_strip.refresh()
    QApplication.processEvents()
    return window.canvas.tool


def test_pencil_bracket_keys_leave_its_fixed_size_and_document_alone(window, sample_png):
    window.load_path(sample_png)
    window.select_tool("pencil")
    tool = window.canvas.tool
    tool.set_option("size", 19)
    before = window.document.layers[0].pixels.copy()
    window.canvas.setFocus(Qt.OtherFocusReason)
    for key in (Qt.Key_BracketRight, Qt.Key_BracketLeft):
        QTest.keyClick(window.canvas, key)
        assert tool.option("size") == 1
    assert not window._actions["tool-size-increase"].isEnabled()
    assert not window._actions["tool-size-decrease"].isEnabled()
    np.testing.assert_array_equal(window.document.layers[0].pixels, before)
    assert not window.document.history.can_undo


def test_the_bracket_keys_step_the_tool_size_from_the_canvas(window, sample_png):
    """One unit per physical press, each way, and repeated presses are
    repeated single steps. A modifier the binding does not name is not a
    bare bracket."""
    tool = _brush_at(window, sample_png, 5)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_BracketRight)
    assert tool.option("size") == 6
    for _ in range(3):
        QTest.keyClick(window.canvas, Qt.Key_BracketRight)
    assert tool.option("size") == 9
    QTest.keyClick(window.canvas, Qt.Key_BracketLeft)
    assert tool.option("size") == 8
    assert window._actions["tool-size-increase"].autoRepeat() is True

    QTest.keyClick(window.canvas, Qt.Key_BracketRight, Qt.AltModifier)
    QTest.keyClick(window.canvas, Qt.Key_BracketLeft, Qt.AltModifier)
    assert tool.option("size") == 8
    assert _ambiguous_sequences(window) == []


def test_ctrl_brackets_step_the_size_and_ctrl_page_keys_move_layers(window, sample_png):
    """Ctrl+brackets were the layer keys until the large size step took them;
    each pair must fire its own command and leave the other's state alone."""
    tool = _brush_at(window, sample_png, 5)
    document = window.document
    document.layers.insert(0, Layer(pixels=document.layers[0].pixels.copy(), name="Low"))
    document.active_index = 0
    window._update_document_actions()
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_BracketRight, Qt.ControlModifier)
    assert tool.option("size") == 5 + window.tool_size_step
    QTest.keyClick(window.canvas, Qt.Key_BracketLeft, Qt.ControlModifier)
    assert tool.option("size") == 5
    assert document.active_index == 0

    QTest.keyClick(window.canvas, Qt.Key_PageUp, Qt.ControlModifier)
    assert document.active_layer.name == "Low"
    assert document.active_index == 1
    QTest.keyClick(window.canvas, Qt.Key_PageDown, Qt.ControlModifier)
    assert document.active_index == 0
    assert tool.option("size") == 5


# Control: put back the bare `tool-` prefix test in `apply_keybind`; the
# rebind never reaches the action, so N does nothing and `]` still steps.
def test_a_rebound_size_key_works_at_its_new_home_and_not_its_old_one(
    window, dialog, sample_png
):
    tool = _brush_at(window, sample_png, 5)
    dialog._keybind_edits["tool-size-increase"][0].setKeySequence(QKeySequence("N"))
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_N)
    assert tool.option("size") == 6
    QTest.keyClick(window.canvas, Qt.Key_BracketRight)
    assert tool.option("size") == 6
    QTest.keyClick(window.canvas, Qt.Key_BracketLeft)
    assert tool.option("size") == 5

    # The selection cycle and the Move pair are untouched by the rebind.
    QTest.keyClick(window.canvas, Qt.Key_S)
    assert window.canvas.tool.name == "select"
    QTest.keyClick(window.canvas, Qt.Key_M)
    assert window.canvas.tool.name == "move"


def test_a_focused_editor_keeps_the_bracket_keys(window, dialog, sample_png):
    """Typing comes first: a size field (whose validator then refuses the
    character), a line edit, an editable combo and a keybind row all keep
    the key, and so does a line edit for a custom binding."""
    from PyQt5.QtWidgets import QComboBox

    tool = _brush_at(window, sample_png, 5)

    field = window.options_strip.fields["size"]
    field.setFocus(Qt.OtherFocusReason)
    QApplication.processEvents()
    assert QApplication.focusWidget() is field
    QTest.keyClick(field, Qt.Key_BracketRight)
    QTest.keyClick(field, Qt.Key_BracketLeft)
    assert tool.option("size") == 5

    typing = QLineEdit(window)
    typing.show()
    typing.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(typing, Qt.Key_BracketRight)
    QTest.keyClick(typing, Qt.Key_BracketLeft)
    assert typing.text() == "]["

    combo = QComboBox(window)
    combo.setEditable(True)
    combo.show()
    combo.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(combo, Qt.Key_BracketRight)
    assert combo.currentText() == "]"

    edit = dialog._keybind_edits["layer-rename"][0]
    edit.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(edit, Qt.Key_BracketRight)
    assert tool.option("size") == 5

    window.set_keybind("tool-size-increase", 0, "N")
    typing.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(typing, Qt.Key_N)
    assert typing.text() == "][n"
    assert tool.option("size") == 5


def test_a_modal_dialog_keeps_the_size_keys_from_its_parent(window, sample_png):
    from PyQt5.QtWidgets import QDialog

    tool = _brush_at(window, sample_png, 5)
    modal = QDialog(window)
    modal.setModal(True)
    modal.show()
    QApplication.setActiveWindow(modal)
    QTest.qWaitForWindowExposed(modal)
    try:
        QTest.keyClick(modal, Qt.Key_BracketRight)
        assert window.adjust_tool_size(1) is False
        assert tool.option("size") == 5
    finally:
        modal.close()
        modal.deleteLater()


def test_the_tools_panel_tooltip_names_the_key_and_follows_a_rebind(window, dialog):
    button = window.tools_panel.buttons["select"]
    assert "(S)" in button.toolTip()

    dialog._keybind_edits["tool-select"][0].setKeySequence(QKeySequence("N"))

    assert "(N)" in button.toolTip()
    assert "(S)" not in button.toolTip()


# ----------------------------------------------------------------------
# One key, four selection tools
# ----------------------------------------------------------------------


def _ambiguous_sequences(window) -> list[str]:
    """Sequences held by more than one *enabled* action on `window`.

    The invariant the whole carrier arrangement exists to hold. Qt activates
    neither of two enabled actions sharing a sequence and reports nothing, so
    a break here reads in the app as a key that simply stopped working.
    """
    holders: dict[str, list[str]] = {}
    for action in window.actions():
        if not action.isEnabled():
            continue
        for key in action.shortcuts():
            sequence = key.toString()
            if sequence:
                holders.setdefault(sequence, []).append(action.text())
    return [sequence for sequence, names in holders.items() if len(names) > 1]


def test_exactly_one_enabled_action_holds_the_cycle_key(window):
    """The positive control on Qt's ambiguity rule: this is what fails if
    someone later "simplifies" the carrier back into four actions each
    carrying `S`, which works in no case at all."""
    for name in ("select", "ellipse", "lasso", "wand"):
        assert window._tool_actions[name].shortcut() == QKeySequence()
    assert window._cycle_actions[0][0].shortcut() == QKeySequence("S")
    assert window._cycle_actions[0][1].shortcut() == QKeySequence()
    assert _ambiguous_sequences(window) == []


def test_the_cycle_key_walks_the_four_selection_tools(window, sample_png):
    """Real key delivery rather than `trigger()`: whether one action out of
    several holds the key is a fact about Qt's shortcut map, and calling the
    slot would show nothing about it."""
    window.load_path(sample_png)
    window.select_tool("pencil")
    window.canvas.setFocus(Qt.OtherFocusReason)

    walked = []
    for _ in range(5):
        QTest.keyClick(window.canvas, Qt.Key_S)
        walked.append(window.canvas.tool.name)

    assert walked == ["select", "ellipse", "lasso", "wand", "select"]


def test_the_cycle_key_restarts_at_the_first_tool_from_outside_the_group(
    window, sample_png
):
    """A deliberate decision: a fixed rotation with no remembered position,
    so the key means exactly what it meant before it cycled."""
    window.load_path(sample_png)
    window.select_tool("wand")
    window.select_tool("pencil")
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_S)

    assert window.canvas.tool.name == "select"


def test_the_panel_and_the_cycle_share_one_position(window, sample_png):
    """The Tools panel's buttons are their own button group rather than views
    onto these actions, so a cycle counting for itself would desync the moment
    a member was clicked. Derived from the active tool, it cannot."""
    window.load_path(sample_png)
    window.tools_panel.buttons["lasso"].click()
    assert window.canvas.tool.name == "lasso"

    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_S)

    assert window.canvas.tool.name == "wand"


def test_the_cycle_key_does_nothing_while_no_document_is_open(window):
    """Asserted on the carrier's own enabled state, not only on the key being
    inert: `select_tool` may be inert with nothing open anyway, so a key press
    that changes nothing can pass here for entirely the wrong reason."""
    assert window.document is None
    assert not window._cycle_actions[0][0].isEnabled()

    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_S)

    assert window.canvas.tool.name == "pencil"


def test_moving_every_cycle_member_to_one_key_is_accepted_at_each_step(
    window, dialog, monkeypatch
):
    """The mid-flow states are the risk, not the end state. Two of four moved
    leaves the group split across two keys, and a rebuild that only ever
    expects one class per group hands the other key back to its member actions:
    two enabled actions on `S`, which Qt answers by activating neither."""
    refusals = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *args, **kwargs: refusals.append(args)
    )

    for command_id in ("tool-select", "tool-ellipse", "tool-lasso", "tool-wand"):
        dialog._keybind_edits[command_id][0].setKeySequence(QKeySequence("Q"))
        assert refusals == [], f"{command_id} was refused"
        assert _ambiguous_sequences(window) == [], f"ambiguous after {command_id}"

    assert window._cycle_actions[0][0].shortcut() == QKeySequence("Q")


def test_a_group_split_between_two_keys_leaves_neither_ambiguous(
    window, dialog, sample_png, monkeypatch
):
    """The split members are interleaved rather than adjacent, because a class
    is whoever holds one key and not a contiguous run of the declared order:
    an adjacent split would pass a scan that assumed otherwise."""
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    window.load_path(sample_png)

    for command_id in ("tool-select", "tool-lasso"):
        dialog._keybind_edits[command_id][0].setKeySequence(QKeySequence("Q"))

    assert _ambiguous_sequences(window) == []
    assert window._cycle_actions[0][0].shortcut() == QKeySequence("Q")
    assert window._cycle_actions[0][1].shortcut() == QKeySequence("S")

    window.select_tool("pencil")
    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_Q)
    assert window.canvas.tool.name == "select"
    QTest.keyClick(window.canvas, Qt.Key_Q)
    assert window.canvas.tool.name == "lasso"

    QTest.keyClick(window.canvas, Qt.Key_S)
    assert window.canvas.tool.name == "ellipse", "the other half walks on its own"


def test_a_member_rebound_away_gets_its_own_key_back(window, dialog, sample_png):
    window.load_path(sample_png)
    dialog._keybind_edits["tool-lasso"][0].setKeySequence(QKeySequence("N"))

    assert window._tool_actions["lasso"].shortcut() == QKeySequence("N")
    assert window._cycle_actions[0][0].shortcut() == QKeySequence("S")
    assert _ambiguous_sequences(window) == []

    window.select_tool("ellipse")
    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_S)

    assert window.canvas.tool.name == "wand", "the cycle must skip the rebound tool"


def test_a_cycle_row_names_what_it_cycles_with_and_drops_it_on_a_rebind(
    window, dialog
):
    """Four rows all reading `S` are indistinguishable from the clash the
    editor refuses, and the hint is the only thing on the row that says which
    of the two this is."""
    label = dialog._keybind_labels["tool-select"]
    assert "cycles with" in label.text()
    assert "Lasso" in label.text()

    dialog._keybind_edits["tool-lasso"][0].setKeySequence(QKeySequence("N"))

    assert "Lasso" not in label.text()
    assert "cycles with" not in dialog._keybind_labels["tool-lasso"].text()


# Control: reverted by making the hint branch of `_refresh_cycle_hints` set
# `Qt.PlainText`, the shape a row-wide plain-text fix would take; this goes red.
def test_a_cycle_hint_still_renders_as_two_lines_on_a_plain_text_row(dialog):
    """Rows are plain text so a macro title cannot turn into markup, but the
    hint's `<br><small>` has to stay markup: drawn literally, the tags make
    the row wider than either of its two lines."""
    label = dialog._keybind_labels["tool-select"]
    literal = QFontMetrics(label.font()).horizontalAdvance(label.text())

    assert "<br>" in label.text()
    assert label.sizeHint().width() < literal


def test_a_cycle_hint_draws_a_second_line_smaller_than_the_first(dialog):
    """Two bands of ink, the hint's shorter than the same words drawn at the
    row's own size. Measured against a twin label in the row's own font, so a
    larger app font cannot change the verdict."""
    from PyQt5.QtGui import QImage
    from PyQt5.QtWidgets import QLabel

    def ink_bands(widget) -> list[int]:
        widget.resize(widget.sizeHint())
        image = widget.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
        ptr = image.constBits()
        ptr.setsize(image.byteCount())
        rows = np.frombuffer(ptr, np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
        grey = rows[:, : image.width(), :3].astype(int).sum(axis=2)
        inked = (np.abs(grey - np.median(grey)) > 60).any(axis=1)
        bands: list[list[int]] = []
        for y, row in enumerate(inked):
            if row and bands and bands[-1][1] == y:
                bands[-1][1] = y + 1
            elif row:
                bands.append([y, y + 1])
        return [end - start for start, end in bands]

    label = dialog._keybind_labels["tool-select"]
    assert "<small>" in label.text()
    assert label.sizeHint().height() > 1.5 * QFontMetrics(label.font()).height()
    twin = QLabel(label.text().replace("<small>", "").replace("</small>", ""))
    twin.setFont(label.font())

    shown, full_size = ink_bands(label), ink_bands(twin)
    twin.deleteLater()

    assert len(shown) == len(full_size) == 2, (shown, full_size)
    assert shown[1] < full_size[1], (shown, full_size)


def test_a_binding_survives_being_reopened(qapp, tmp_path, sample_png):
    """The whole point of persisting: a new window in a later session picks the
    override up rather than the default."""
    from PyQt5.QtCore import QSettings

    path = str(tmp_path / "config.ini")

    first = MainWindow(settings=WindowSettings(QSettings(path, QSettings.IniFormat)))
    first.set_keybind("file-open", 0, "Ctrl+Shift+O")
    first.close()
    first.deleteLater()

    second = MainWindow(settings=WindowSettings(QSettings(path, QSettings.IniFormat)))
    try:
        assert second._actions["file-open"].shortcut() == QKeySequence("Ctrl+Shift+O")
    finally:
        second.close()
        second.deleteLater()


# ----------------------------------------------------------------------
# Appearance
# ----------------------------------------------------------------------


def test_the_theme_grid_starts_from_the_stored_value(window, dialog):
    from daubed.ui import themes

    assert dialog.current_theme_name() == "system"

    window.set_window_theme("dark")
    reopened = SettingsDialog(window)
    try:
        assert reopened.current_theme_name() == "dark"
    finally:
        reopened.close()
        reopened.deleteLater()
    assert themes.active_name() == "dark"


def test_choosing_a_theme_cell_reaches_the_store(window, dialog):
    dialog.select_theme("dark")

    assert window._settings.window_theme == "dark"
    assert window.window_theme == "dark"

    dialog.select_theme("system")
    assert window._settings.window_theme == "system"


def test_the_theme_grid_works_without_a_settings_store(qapp):
    """A window with no store persists nothing, but the live switch still
    has to work: most of this suite runs in this state."""
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        dialog.select_theme("dark")
        assert unstored.window_theme == "dark"
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_tool_icon_size_combo_starts_from_the_stored_value(window, dialog):
    from daubed.ui.settings import DEFAULT_TOOL_ICON_SIZE

    assert dialog.tool_icon_size_combo.currentData() == DEFAULT_TOOL_ICON_SIZE

    window.set_tool_icon_size(32)
    reopened = SettingsDialog(window)
    try:
        assert reopened.tool_icon_size_combo.currentData() == 32
    finally:
        reopened.close()
        reopened.deleteLater()


def test_changing_the_tool_icon_size_combo_applies_live_and_persists(window, dialog):
    """Both halves in one assertion pair: a control that stored the value
    without redrawing the dock would look broken, and one that redrew
    without storing would forget on restart."""
    index = dialog.tool_icon_size_combo.findData(16)
    dialog.tool_icon_size_combo.setCurrentIndex(index)

    assert window._settings.tool_icon_size == 16
    assert window.tools_panel.icon_size() == 16
    assert window.tools_panel.buttons["pencil"].iconSize().width() == 16


def test_the_tool_icon_size_combo_offers_exactly_the_declared_steps(dialog):
    from daubed.ui.settings import TOOL_ICON_SIZES

    offered = [
        dialog.tool_icon_size_combo.itemData(row)
        for row in range(dialog.tool_icon_size_combo.count())
    ]
    assert offered == list(TOOL_ICON_SIZES)


def test_the_theme_grid_offers_every_theme_in_family_order(window, dialog):
    """The registry's rows, in order, and nothing else; no Custom row while
    nothing is imported."""
    from daubed.ui import themes

    shown = [cell.property("themeName") for cell in dialog.theme_grid.cells()]
    assert shown == [theme.name for family in themes.FAMILIES for theme, _ in family.members]
    assert sorted(shown) == sorted(theme.name for theme in themes.all_themes())
    assert [cell.toolTip() for cell in dialog.theme_grid.cells()] == [
        themes.by_name(name).label for name in shown
    ]


def test_the_custom_row_appears_after_an_import_and_goes_with_the_last_remove(
    window, dialog, theme_prompts, tmp_path
):
    assert "Custom" not in dialog.theme_grid.row_labels()
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))
    assert dialog.theme_grid.row_labels()[-1] == "Custom"
    assert dialog.theme_grid.cells()[-1].property("themeName") == "user:blue-fire"
    assert dialog.theme_grid.cells()[-1].isChecked()
    theme_prompts.remove.answer = True
    dialog.remove_theme_button.click()
    assert "Custom" not in dialog.theme_grid.row_labels()


def test_the_theme_page_fits_the_default_dialog_width(qapp, window):
    # The themed font the app runs with; unthemed, every label is a point larger.
    apply_theme(qapp)
    dialog = SettingsDialog(window)
    try:
        dialog.tabs.setCurrentIndex(tab_index(dialog, "Theme"))
        dialog.show()
        QTest.qWaitForWindowExposed(dialog)
        QApplication.processEvents()
        scroll = dialog.tabs.currentWidget()
        if not isinstance(scroll, QScrollArea):
            scroll = scroll.findChild(QScrollArea)
        assert dialog.width() == DEFAULT_DIALOG_SIZE[0]
        assert not scroll.horizontalScrollBar().isVisible()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_the_theme_page_shows_every_built_in_theme_at_the_default_size(qapp, window):
    """The offscreen font may leave the System note below the fold, but not a cell."""
    apply_theme(qapp)
    dialog = SettingsDialog(window)
    try:
        dialog.tabs.setCurrentIndex(tab_index(dialog, "Theme"))
        dialog.show()
        QTest.qWaitForWindowExposed(dialog)
        QApplication.processEvents()
        assert (dialog.width(), dialog.height()) == DEFAULT_DIALOG_SIZE
        scroll = dialog.tabs.currentWidget()
        assert scroll.verticalScrollBar().value() == 0
        viewport = scroll.viewport()
        cells = dialog.theme_grid.cells()
        assert {cell.property("themeName") for cell in cells} == set(themes.BY_NAME)
        buttons = (
            dialog.new_theme_button,
            dialog.edit_theme_button,
            dialog.import_theme_button,
            dialog.export_theme_button,
            dialog.remove_theme_button,
        )
        for control in (*buttons, *cells):
            assert control.isVisibleTo(viewport), control.accessibleName()
            rect = control.rect().translated(control.mapTo(viewport, QPoint()))
            assert viewport.rect().contains(rect), (control.accessibleName(), rect)
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.fixture
def theme_tab(window):
    """The dialog shown on Theme, Mid rose active."""
    window.set_window_theme("mid_rose")
    dialog = SettingsDialog(window)
    dialog.tabs.setCurrentIndex(tab_index(dialog, "Theme"))
    dialog.show()
    QTest.qWaitForWindowExposed(dialog)
    yield dialog
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize("rebuilt", [False, True], ids=["built", "rebuilt"])
def test_tab_reaches_the_theme_buttons_then_the_checked_cell(theme_tab, rebuilt):
    """Rebuilt cells would otherwise join the Tab order last, behind every
    other control on the page."""
    if rebuilt:
        theme_tab._fill_theme_grid()
        # A layout shows a new child through a queued call, as the app's loop would.
        QApplication.processEvents()
    theme_tab.tabs.tabBar().setFocus()
    reached = []
    for _ in range(5):
        QTest.keyClick(QApplication.focusWidget(), Qt.Key_Tab)
        reached.append(QApplication.focusWidget())
    cell = theme_tab.theme_grid.cell("mid_rose")
    buttons = [
        theme_tab.new_theme_button,
        theme_tab.edit_theme_button,
        theme_tab.import_theme_button,
        theme_tab.export_theme_button,
    ]
    # Remove is greyed on a built-in, so Export is the last stop before the cell.
    assert reached == [*buttons, cell]


def test_the_theme_buttons_sit_above_the_grid_in_view(theme_tab):
    """Below the grid, the row sat past the page's bottom edge at the default size."""
    QApplication.processEvents()
    scroll = theme_tab.tabs.currentWidget()
    button = theme_tab.edit_theme_button
    grid = theme_tab.theme_grid
    page = scroll.widget()
    assert (
        button.mapTo(page, button.rect().bottomLeft()).y()
        < grid.mapTo(page, grid.rect().topLeft()).y()
    )
    bottom = button.mapTo(scroll.viewport(), button.rect().bottomLeft()).y()
    assert bottom <= scroll.viewport().height()


def test_an_arrow_choice_scrolls_its_cell_into_view(theme_tab):
    theme_tab.resize(DEFAULT_DIALOG_SIZE[0], 360)
    QApplication.processEvents()
    scroll = theme_tab.tabs.currentWidget()
    theme_tab.select_theme("pale_green")
    cell = theme_tab.theme_grid.cell("pale_green")
    # The first row can already be clipped by the small offscreen overflow.
    target = theme_tab.theme_grid.cell("frost")
    cell.setFocus()
    QApplication.processEvents()
    bar = scroll.verticalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(bar.maximum())
    assert target.mapTo(scroll.viewport(), QPoint()).y() < 0
    QTest.keyClick(cell, Qt.Key_Up)
    chosen = QApplication.focusWidget()
    assert chosen is target
    top = chosen.mapTo(scroll.viewport(), chosen.rect().topLeft()).y()
    assert 0 <= top and top + chosen.height() <= scroll.viewport().height()


def test_the_zoom_interpolation_combo_starts_from_the_stored_value(window, dialog):
    assert dialog.zoom_interpolation_combo.currentData() == "auto"

    window.set_zoom_interpolation("nearest")
    reopened = SettingsDialog(window)
    try:
        assert reopened.zoom_interpolation_combo.currentData() == "nearest"
    finally:
        reopened.close()
        reopened.deleteLater()


def test_changing_the_zoom_interpolation_combo_reaches_the_store_and_the_canvas(
    window, dialog
):
    nearest_index = dialog.zoom_interpolation_combo.findData("nearest")
    dialog.zoom_interpolation_combo.setCurrentIndex(nearest_index)

    assert window._settings.zoom_interpolation == "nearest"
    assert window.canvas.zoom_interpolation == "nearest"

    smooth_index = dialog.zoom_interpolation_combo.findData("smooth")
    dialog.zoom_interpolation_combo.setCurrentIndex(smooth_index)
    assert window._settings.zoom_interpolation == "smooth"
    assert window.canvas.zoom_interpolation == "smooth"


def test_the_zoom_interpolation_combo_works_without_a_settings_store(qapp):
    """A window with no store persists nothing, but the live switch still has
    to work, the same as the theme grid."""
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        nearest_index = dialog.zoom_interpolation_combo.findData("nearest")
        dialog.zoom_interpolation_combo.setCurrentIndex(nearest_index)
        assert unstored.canvas.zoom_interpolation == "nearest"
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_zoom_interpolation_combo_is_built_from_the_mode_list(window, dialog):
    from daubed.ui.settings import ZOOM_INTERPOLATION_MODES

    assert dialog.zoom_interpolation_combo.count() == len(ZOOM_INTERPOLATION_MODES)
    for index, mode in enumerate(ZOOM_INTERPOLATION_MODES):
        assert dialog.zoom_interpolation_combo.itemText(index) == mode.capitalize()
        assert dialog.zoom_interpolation_combo.itemData(index) == mode


def test_the_open_zoom_mode_combo_starts_from_the_stored_value(window, dialog):
    assert dialog.open_zoom_mode_combo.currentData() == "fit"

    window.set_open_zoom_mode("actual")
    reopened = SettingsDialog(window)
    try:
        assert reopened.open_zoom_mode_combo.currentData() == "actual"
    finally:
        reopened.close()
        reopened.deleteLater()


def test_changing_the_open_zoom_mode_combo_reaches_the_store(window, dialog):
    actual_index = dialog.open_zoom_mode_combo.findData("actual")
    dialog.open_zoom_mode_combo.setCurrentIndex(actual_index)
    assert window._settings.open_zoom_mode == "actual"

    fit_index = dialog.open_zoom_mode_combo.findData("fit")
    dialog.open_zoom_mode_combo.setCurrentIndex(fit_index)
    assert window._settings.open_zoom_mode == "fit"


def test_the_open_zoom_mode_combo_is_a_no_op_without_a_settings_store(qapp):
    """No canvas to push into immediately, unlike zoom interpolation: this
    preference is only ever read at the next open. Same shape as
    `open_indexed_as_truecolour`'s setter, which is a no-op for the same
    reason with no store to remember the choice in."""
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        actual_index = dialog.open_zoom_mode_combo.findData("actual")
        dialog.open_zoom_mode_combo.setCurrentIndex(actual_index)
        assert unstored.open_zoom_mode == "fit"
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_open_zoom_mode_combo_is_built_from_the_mode_list(window, dialog):
    from daubed.ui.settings import OPEN_ZOOM_MODES

    assert dialog.open_zoom_mode_combo.count() == len(OPEN_ZOOM_MODES)
    for index, mode in enumerate(OPEN_ZOOM_MODES):
        assert dialog.open_zoom_mode_combo.itemData(index) == mode


def test_the_tagged_profile_combo_offers_keep_then_convert(dialog):
    combo = dialog.open_tagged_profile_combo
    assert [combo.itemData(i) for i in range(combo.count())] == ["keep", "convert"]
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Keep their colours as stored",
        "Convert truecolour images to sRGB",
    ]
    assert combo.currentData() == "keep"


def test_the_tagged_profile_combo_reaches_the_store_and_reopens_on_it(window, dialog):
    combo = dialog.open_tagged_profile_combo
    combo.setCurrentIndex(combo.findData("convert"))
    assert window._settings.open_tagged_profile == "convert"
    assert window.open_tagged_profile == "convert"

    reopened = SettingsDialog(window)
    try:
        assert reopened.open_tagged_profile_combo.currentData() == "convert"
    finally:
        reopened.close()
        reopened.deleteLater()

    combo.setCurrentIndex(combo.findData("keep"))
    assert window._settings.open_tagged_profile == "keep"


def test_the_tagged_profile_combo_is_a_no_op_without_a_settings_store(qapp):
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        combo = dialog.open_tagged_profile_combo
        combo.setCurrentIndex(combo.findData("convert"))
        assert unstored.open_tagged_profile == "keep"
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_thumbnail_size_box_starts_from_the_stored_value(window, dialog):
    assert dialog.thumbnail_size_box.value() == DEFAULT_THUMBNAIL_BOX

    window.set_document_thumbnail_size(96)
    reopened = SettingsDialog(window)
    try:
        assert reopened.thumbnail_size_box.value() == 96
    finally:
        reopened.close()
        reopened.deleteLater()


def test_changing_the_thumbnail_size_box_reaches_the_store_and_the_strip(
    window, dialog
):
    dialog.thumbnail_size_box.setValue(96)

    assert window._settings.document_thumbnail_size == 96
    assert window.document_strip._content.thumbnail_box == 96

    dialog.thumbnail_size_box.setValue(MIN_THUMBNAIL_BOX)
    assert window._settings.document_thumbnail_size == MIN_THUMBNAIL_BOX
    assert window.document_strip._content.thumbnail_box == MIN_THUMBNAIL_BOX


def test_the_thumbnail_size_box_works_without_a_settings_store(qapp):
    """A window with no store persists nothing, but the live strip still has
    to resize, the same as zoom interpolation."""
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        dialog.thumbnail_size_box.setValue(96)
        assert unstored.document_strip._content.thumbnail_box == 96
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_thumbnail_size_box_range_matches_the_module_bounds(dialog):
    assert dialog.thumbnail_size_box.minimum() == MIN_THUMBNAIL_BOX
    assert dialog.thumbnail_size_box.maximum() == MAX_THUMBNAIL_BOX


def test_the_favourite_rows_box_is_labelled_bounded_and_starts_from_the_window(
    window, dialog
):
    box = dialog.favourite_rows_box
    assert (box.minimum(), box.maximum(), box.value()) == (1, 8, 2)
    page = dialog.tabs.widget(tab_index(dialog, "Appearance"))
    labels = [label.text() for label in page.findChildren(QLabel)]
    assert "Favourite palette rows:" in labels
    assert any("Tools" in text and "Drag" in text for text in labels)

    window.set_favourite_rows(6)
    reopened = SettingsDialog(window)
    try:
        assert reopened.favourite_rows_box.value() == 6
    finally:
        reopened.close()
        reopened.deleteLater()


def test_the_favourite_columns_box_is_labelled_bounded_offers_auto_and_is_live(
    window, dialog
):
    box = dialog.favourite_columns_box
    assert (box.minimum(), box.maximum(), box.value()) == (0, 32, 16)
    assert box.specialValueText() == "Auto"
    page = dialog.tabs.widget(tab_index(dialog, "Appearance"))
    labels = [label.text() for label in page.findChildren(QLabel)]
    assert "Favourite palette columns:" in labels
    assert any("Swatches per row" in text and "Auto" in text for text in labels)

    box.setValue(12)
    assert window.favourite_columns == 12
    assert window._settings.favourite_columns == 12
    assert window.colour_dock.favourites_strip.columns == 12
    box.setValue(0)
    assert box.text() == "Auto"
    assert window._settings.favourite_columns == 0
    assert window.colour_dock.favourites_strip.columns == 0


# Control: drop `setKeyboardTracking(False)` on the box; the calls are [1, 16].
def test_typing_a_two_digit_column_count_applies_it_once(window, dialog, monkeypatch):
    """Typing "16" applied 1 column on the way, whose one huge swatch row
    raised the dock's floor and grew the window for good."""
    box = dialog.favourite_columns_box
    box.setValue(8)
    calls = []
    apply = window.set_favourite_columns
    monkeypatch.setattr(
        window, "set_favourite_columns", lambda columns: (calls.append(columns), apply(columns))
    )
    box.selectAll()
    QTest.keyClicks(box, "16")
    QTest.keyClick(box, Qt.Key_Return)
    assert calls == [16]
    assert window.favourite_columns == 16


def test_changing_the_favourite_rows_box_reaches_the_store_and_the_strip(window, dialog):
    dialog.favourite_rows_box.setValue(7)
    assert window._settings.favourite_rows == 7
    assert window.colour_dock.favourites_scroll.preferred_rows == 7


# Control: drop the `show_favourite_rows` push from `MainWindow.set_favourite_rows`;
# the reused dialog still shows 2 and its next step writes 3 over the drag.
def test_a_reused_preferences_dialog_shows_a_dragged_row_count(window):
    """The dialog is built once and reused, and a drag of the strip's handle
    changes the rows behind it, so the box must follow or its next step
    writes the old value plus one over the dragged one."""
    window.show_preferences()
    dialog = window._settings_dialog
    assert dialog.favourite_rows_box.value() == 2
    dialog.close()

    window.colour_dock.favourite_rows_dragged.emit(6)
    window.show_preferences()
    assert window._settings_dialog is dialog
    assert dialog.favourite_rows_box.value() == 6
    assert window.favourite_rows == 6

    dialog.favourite_rows_box.stepUp()
    assert window.favourite_rows == 7
    assert window._settings.favourite_rows == 7
    dialog.close()


def test_the_favourite_rows_box_works_without_a_settings_store(qapp):
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        dialog.favourite_rows_box.setValue(1)
        assert unstored.favourite_rows == 1
        assert unstored.colour_dock.favourites_scroll.preferred_rows == 1
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_thumbnail_size_survives_being_reopened(qapp, tmp_path):
    """The eyes-on ask was "restart and confirm the size came back": the
    existing coverage only ever reopens the *dialog* on the same live window,
    which never lost the in-memory value to begin with. This is the same
    idiom as `test_a_binding_survives_being_reopened` above, a second
    `MainWindow` over the same ini file, the shape that would actually catch
    `MainWindow.__init__` failing to read `document_thumbnail_size` back."""
    from PyQt5.QtCore import QSettings

    path = str(tmp_path / "config.ini")

    first = MainWindow(settings=WindowSettings(QSettings(path, QSettings.IniFormat)))
    first.set_document_thumbnail_size(96)
    first.close()
    first.deleteLater()

    second = MainWindow(settings=WindowSettings(QSettings(path, QSettings.IniFormat)))
    try:
        assert second.document_strip._content.thumbnail_box == 96
    finally:
        second.close()
        second.deleteLater()


def test_the_layer_thumbnail_box_starts_from_the_stored_value(window, dialog):
    assert dialog.layer_thumbnail_size == DEFAULT_LAYER_THUMBNAIL_BOX

    window.set_layer_thumbnail_size(48)
    reopened = SettingsDialog(window)
    try:
        assert reopened.layer_thumbnail_size_box.value() == 48
    finally:
        reopened.close()
        reopened.deleteLater()


def test_the_layer_thumbnail_box_shows_off_at_its_minimum(window, dialog):
    """One step below the smallest size is Off, so 1 to 15 cannot be chosen."""
    box = dialog.layer_thumbnail_size_box
    assert box.minimum() == MIN_LAYER_THUMBNAIL_BOX - 1
    assert box.maximum() == MAX_LAYER_THUMBNAIL_BOX
    box.setValue(box.minimum())
    assert box.text() == "Off"
    assert dialog.layer_thumbnail_size == 0

    window.set_layer_thumbnail_size(0)
    reopened = SettingsDialog(window)
    try:
        assert reopened.layer_thumbnail_size_box.text() == "Off"
    finally:
        reopened.close()
        reopened.deleteLater()


def test_changing_the_layer_thumbnail_box_reaches_the_store_and_the_panel(
    window, dialog
):
    box = dialog.layer_thumbnail_size_box
    assert MIN_LAYER_THUMBNAIL_BOX != DEFAULT_LAYER_THUMBNAIL_BOX
    box.setValue(MIN_LAYER_THUMBNAIL_BOX)
    assert window._settings.layer_thumbnail_size == MIN_LAYER_THUMBNAIL_BOX
    assert window.layers_panel.thumbnail_box == MIN_LAYER_THUMBNAIL_BOX
    assert f"{MIN_LAYER_THUMBNAIL_BOX}px" in window.status_message

    box.setValue(box.minimum())
    assert window._settings.layer_thumbnail_size == 0
    assert window.layers_panel.thumbnail_box == 0
    assert window.status_message.endswith("Off")


def test_the_layer_thumbnail_box_works_without_a_settings_store(qapp):
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        dialog.layer_thumbnail_size_box.setValue(48)
        assert unstored.layers_panel.thumbnail_box == 48
        assert unstored.layer_thumbnail_size == 48
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


@pytest.mark.parametrize("box", [0, 48])
def test_the_layer_thumbnail_size_survives_being_reopened(qapp, tmp_path, box):
    """A second window over the same ini file, so `MainWindow.__init__`
    failing to hand the stored size to the panel is caught; Off included,
    since it is the value a range check would drop."""
    from PyQt5.QtCore import QSettings

    path = str(tmp_path / "config.ini")

    first = MainWindow(settings=WindowSettings(QSettings(path, QSettings.IniFormat)))
    first.set_layer_thumbnail_size(box)
    first.close()
    first.deleteLater()

    second = MainWindow(settings=WindowSettings(QSettings(path, QSettings.IniFormat)))
    try:
        assert second.layers_panel.thumbnail_box == box
    finally:
        second.close()
        second.deleteLater()


def _onion_controls(dialog):
    return {
        "before": dialog.onion_before_box,
        "after": dialog.onion_after_box,
        "opacity": dialog.onion_opacity_box,
        "tint": dialog.onion_tint_box,
        "wrap": dialog.onion_wrap_box,
    }


def _shown(control):
    return control.isChecked() if isinstance(control, QCheckBox) else control.value()


def test_the_onion_controls_start_from_the_stored_values(window, dialog):
    assert {name: _shown(c) for name, c in _onion_controls(dialog).items()} == {
        "before": 1, "after": 1, "opacity": 35, "tint": True, "wrap": False,
    }
    window.set_onion_preference("before", 4)
    window.set_onion_preference("opacity", 20)
    window.set_onion_preference("tint", False)
    reopened = SettingsDialog(window)
    try:
        shown = {name: _shown(c) for name, c in _onion_controls(reopened).items()}
        assert shown == {
            "before": 4, "after": 1, "opacity": 20, "tint": False, "wrap": False,
        }
    finally:
        reopened.close()
        reopened.deleteLater()


def test_the_onion_ranges_are_the_decided_ones(dialog):
    controls = _onion_controls(dialog)
    for name in ("before", "after"):
        assert (controls[name].minimum(), controls[name].maximum()) == (0, 5)
    assert (controls["opacity"].minimum(), controls["opacity"].maximum()) == (5, 90)


def test_changing_the_onion_controls_reaches_the_store_and_the_canvas(window, dialog):
    controls = _onion_controls(dialog)
    controls["before"].setValue(2)
    controls["after"].setValue(0)
    controls["opacity"].setValue(50)
    controls["tint"].setChecked(False)
    controls["wrap"].setChecked(True)

    settings = window._settings
    assert (settings.onion_before, settings.onion_after) == (2, 0)
    assert settings.onion_opacity == 50
    assert settings.onion_tint is False
    assert settings.onion_wrap is True
    onion = window.canvas.onion_skin
    assert (onion.before, onion.after, onion.opacity) == (2, 0, 0.5)
    assert (onion.tint, onion.wrap) == (False, True)
    assert "Onion skin wrap: on" in window.status_message


def test_the_onion_controls_work_without_a_settings_store(qapp):
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        dialog.onion_after_box.setValue(3)
        dialog.onion_wrap_box.setChecked(True)
        assert unstored.canvas.onion_skin.after == 3
        assert unstored.canvas.onion_skin.wrap is True
        assert unstored.onion_preference("after") == 3
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_an_onion_edit_leaves_the_onion_toggle_alone(window, dialog):
    """The toggle is the View menu's; a count change must not switch it."""
    window._actions["view-onion-skin"].setChecked(True)
    dialog.onion_before_box.setValue(2)
    assert window.canvas.onion_skin.enabled is True
    window._actions["view-onion-skin"].setChecked(False)
    dialog.onion_before_box.setValue(3)
    assert window.canvas.onion_skin.enabled is False


def test_the_truecolour_open_box_starts_from_the_stored_value(window, dialog):
    """The one live control on the General tab, so unlike its remaining
    neighbour it has to reflect and change something rather than only be
    visible."""
    assert dialog.open_truecolour_box.isEnabled()
    assert dialog.open_truecolour_box.isChecked() is False

    window.set_open_indexed_as_truecolour(True)
    reopened = SettingsDialog(window)
    try:
        assert reopened.open_truecolour_box.isChecked() is True
    finally:
        reopened.close()
        reopened.deleteLater()


def test_toggling_the_truecolour_open_box_reaches_the_store(window, dialog):
    dialog.open_truecolour_box.setChecked(True)

    assert window._settings.open_indexed_as_truecolour is True
    assert window.open_indexed_as_truecolour is True

    dialog.open_truecolour_box.setChecked(False)
    assert window._settings.open_indexed_as_truecolour is False


def test_the_truecolour_open_box_works_without_a_settings_store(qapp):
    """A window with no store persists nothing, which is a supported state and
    not an error: most of this suite runs in it."""
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        dialog.open_truecolour_box.setChecked(True)
        assert unstored.open_indexed_as_truecolour is False
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_doom_transparent_index_box_is_on_general_and_reaches_the_store(
    window, dialog
):
    box = dialog.doom_transparent_index_box
    page = dialog.tabs.widget(tab_index(dialog, "General"))
    assert page.isAncestorOf(box)
    assert (box.minimum(), box.maximum()) == (0, 255)
    assert box.value() == 247

    box.setValue(37)

    assert window._settings.doom_picture_transparent_index == 37
    assert window.doom_picture_transparent_index == 37
    assert "37" in window.status_message


def test_the_doom_transparent_index_box_starts_from_the_stored_value(window):
    window.set_doom_picture_transparent_index(12)
    reopened = SettingsDialog(window)
    try:
        assert reopened.doom_transparent_index_box.value() == 12
    finally:
        reopened.close()
        reopened.deleteLater()


def test_a_hand_edited_doom_index_still_opens_a_lump_and_shows_247(
    qapp, tmp_path, monkeypatch
):
    """Written to disk as text before anything reads it, so the first read is
    a parse from the file rather than a value cached in this process."""
    from PyQt5.QtCore import QSettings

    from daubed.ui import main_window
    from tests.doom_fixtures import build_picture

    ini = tmp_path / "config.ini"
    ini.write_text("[files]\ndoom_picture_transparent_index=abc\n")
    lump = tmp_path / "gappy.lmp"
    lump.write_bytes(build_picture(2, 1, 0, 0, [[(0, [1])], []]))
    monkeypatch.setattr(
        main_window.QFileDialog, "getOpenFileName", lambda *a, **k: ("", "")
    )
    win = MainWindow(settings=WindowSettings(QSettings(str(ini), QSettings.IniFormat)))
    dialog = SettingsDialog(win)
    try:
        assert dialog.doom_transparent_index_box.value() == 247
        assert win.load_path(lump, report_errors=False) is True
        assert win.document.palette.transparent_indices == (247,)
        assert win.document.layers[0].pixels.tolist() == [[1, 247]]
    finally:
        dialog.close()
        dialog.deleteLater()
        win.close()
        dispose(qapp, win)


def test_choosing_a_wash_colour_reaches_the_canvas_and_the_store(window, dialog):
    dialog._set_wash_colour("#ff0000")

    assert window._settings.selection_shade_colour == "#ff0000"
    assert dialog.wash_button.text() == "#ff0000"


def test_clearing_the_wash_leaves_the_outline_alone(window, dialog):
    dialog._set_wash_colour("")

    assert window._settings.selection_shade_colour == ""
    assert dialog.wash_button.text() == NO_WASH_TEXT


def test_choosing_a_default_primary_colour_reaches_the_panel_and_the_store(
    window, dialog
):
    dialog._window.set_default_primary_colour("#ff8800")
    dialog._refresh_default_colour_buttons()

    assert window._settings.default_primary_colour == "#ff8800"
    assert dialog.default_primary_button.text() == "FF8800FF"
    window.colours_panel.reset_to_defaults()
    assert window.colours_panel.primary_color == (0xFF, 0x88, 0x00, 255)


def test_choosing_a_default_secondary_colour_reaches_the_panel_and_the_store(
    window, dialog
):
    dialog._window.set_default_secondary_colour("#112233")
    dialog._refresh_default_colour_buttons()

    assert window._settings.default_secondary_colour == "#112233"
    assert dialog.default_secondary_button.text() == "112233FF"
    window.colours_panel.reset_to_defaults()
    assert window.colours_panel.secondary_color == (0x11, 0x22, 0x33, 255)


def test_the_default_colour_dialogs_carry_alpha(window, dialog, monkeypatch):
    """The `parse_hex_input`/`QColor(str)` order mismatch is exactly the kind
    of thing that parses without error and produces a silently wrong colour,
    so this pins the round trip end to end rather than just the plumbing.
    Both buttons open daubED's own picker, on the stored colour."""
    asked = []

    def pick(parent, rgba, title, **kwargs):
        asked.append((parent, rgba, title))
        assert kwargs["swatches"].favourites == window.favourites.colours
        return (0x11, 0x22, 0x33, 0x80)

    monkeypatch.setattr("daubed.ui.settings_dialog.ask_colour", pick)
    dialog._choose_default_primary_colour()
    dialog._choose_default_secondary_colour()
    assert asked == [
        (dialog, (0, 0, 0, 255), "Default primary colour"),
        (dialog, (255, 255, 255, 255), "Default secondary colour"),
    ]

    assert window._settings.default_primary_colour == "#11223380"
    assert dialog.default_primary_button.text() == "11223380"
    window.colours_panel.reset_to_defaults()
    assert window.colours_panel.primary_color == (0x11, 0x22, 0x33, 0x80)


def test_a_window_starts_on_the_stored_default_colours_alpha_included(qapp, tmp_path):
    """Revert: drop the `reset_to_defaults` call from `_apply_default_colours`.
    Every session then starts on the panel's own opaque black and white, so a
    default whose only change is its alpha looks ignored."""
    from PyQt5.QtCore import QSettings

    store = WindowSettings(QSettings(str(tmp_path / "stored.ini"), QSettings.IniFormat))
    store.default_primary_colour = "#11223300"
    store.default_secondary_colour = "#FFFFFF00"
    win = MainWindow(settings=store)
    try:
        assert win.colours_panel.primary_color == (0x11, 0x22, 0x33, 0)
        assert win.colours_panel.secondary_color == (0xFF, 0xFF, 0xFF, 0)
    finally:
        win.close()
        dispose(qapp, win)


def test_an_alpha_0_default_paints_a_hole_after_a_restart_and_after_reset(
    qapp, window, dialog, monkeypatch
):
    """From the Settings choosers to the painted pixel, on a truecolour image,
    where a Pencil press writes the RGBA outright and so alpha 0 leaves a hole.
    Revert as above: the restarted window's first two presses paint opaque."""
    from PyQt5.QtCore import QSettings

    from daubed.tools.base import MOD_SECONDARY
    from daubed.tools.pencil import PencilTool

    chosen = iter([(0x11, 0x22, 0x33, 0), (0xFF, 0xFF, 0xFF, 0)])
    monkeypatch.setattr(
        "daubed.ui.settings_dialog.ask_colour", lambda *a, **k: next(chosen)
    )
    dialog._choose_default_primary_colour()
    dialog._choose_default_secondary_colour()
    window._settings.backend.sync()

    restarted = MainWindow(
        settings=WindowSettings(
            QSettings(window._settings.file_name, QSettings.IniFormat)
        )
    )
    try:
        pixels = np.zeros((3, 4, 4), dtype=np.uint8)
        pixels[...] = (200, 10, 10, 255)
        restarted._adopt_document(
            Document(size=Size(4, 3), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)]),
            None,
        )
        pencil = PencilTool()

        def press(x, modifiers=0):
            context = restarted.canvas.tool_context()
            pencil.on_press(context, x, 1, modifiers)
            pencil.on_release(context, x, 1, modifiers)

        press(0)
        press(1, MOD_SECONDARY)
        restarted.colours_panel.set_primary((0, 0, 255, 255))
        restarted.colours_panel.reset_to_defaults()
        press(2)

        assert restarted.document.layers[0].pixels[1].tolist() == [
            [0x11, 0x22, 0x33, 0],
            [0xFF, 0xFF, 0xFF, 0],
            [0x11, 0x22, 0x33, 0],
            [200, 10, 10, 255],
        ]
    finally:
        restarted.close()
        dispose(qapp, restarted)


def test_the_native_truecolour_box_is_dead_while_its_parent_is_off(window, dialog):
    """A preference that only means something under another one must not read
    as live on its own: while the parent is off, nothing consults it."""
    assert dialog.open_truecolour_box.isChecked() is False
    assert dialog.open_truecolour_native_box.isEnabled() is False

    dialog.open_truecolour_box.setChecked(True)
    assert dialog.open_truecolour_native_box.isEnabled() is True

    dialog.open_truecolour_box.setChecked(False)
    assert dialog.open_truecolour_native_box.isEnabled() is False


def test_the_native_truecolour_box_keeps_its_value_across_a_parent_toggle(
    window, dialog
):
    """Stored independently rather than cleared with its parent: turning the
    parent back on must restore the pair the user last chose, not silently
    reset this half."""
    dialog.open_truecolour_box.setChecked(True)
    dialog.open_truecolour_native_box.setChecked(True)

    dialog.open_truecolour_box.setChecked(False)
    dialog.open_truecolour_box.setChecked(True)

    assert dialog.open_truecolour_native_box.isChecked() is True
    assert window.open_indexed_native_as_truecolour is True


def test_toggling_the_native_truecolour_box_reaches_the_store(window, dialog):
    dialog.open_truecolour_box.setChecked(True)
    dialog.open_truecolour_native_box.setChecked(True)

    assert window._settings.open_indexed_native_as_truecolour is True
    assert window.open_indexed_native_as_truecolour is True

    dialog.open_truecolour_native_box.setChecked(False)
    assert window._settings.open_indexed_native_as_truecolour is False


def test_the_native_truecolour_box_starts_from_the_stored_value(window):
    window.set_open_indexed_as_truecolour(True)
    window.set_open_indexed_native_as_truecolour(True)
    reopened = SettingsDialog(window)
    try:
        assert reopened.open_truecolour_native_box.isChecked() is True
        assert reopened.open_truecolour_native_box.isEnabled() is True
    finally:
        reopened.close()
        reopened.deleteLater()


def test_the_confirm_discard_box_starts_from_the_stored_value(window, dialog):
    """Default on, and reflecting the store rather than a hardcoded state:
    an opt-out on a data-loss guard that silently forgot being turned off
    would be worse than not offering one."""
    assert dialog.confirm_discard_box.isChecked() is True

    window.set_confirm_discard(False)
    reopened = SettingsDialog(window)
    try:
        assert reopened.confirm_discard_box.isChecked() is False
    finally:
        reopened.close()
        reopened.deleteLater()


def test_toggling_the_confirm_discard_box_reaches_the_store(window, dialog):
    dialog.confirm_discard_box.setChecked(False)

    assert window._settings.confirm_discard is False
    assert window.confirm_discard is False

    dialog.confirm_discard_box.setChecked(True)
    assert window._settings.confirm_discard is True
    assert window.confirm_discard is True


def test_the_reopen_box_starts_from_the_stored_value(window, dialog):
    """Default off, and read from the store by a fresh dialog: a box seeded
    with a literal would look right on the default and lie once turned on."""
    assert dialog.reopen_activates_existing_box.isChecked() is False

    window.set_reopen_activates_existing(True)
    reopened = SettingsDialog(window)
    try:
        assert reopened.reopen_activates_existing_box.isChecked() is True
    finally:
        reopened.close()
        reopened.deleteLater()


def test_the_new_skip_dialog_box_starts_from_the_stored_value(window, dialog):
    """Default off, and read from the store by a fresh dialog, the same
    reason as the reopen box above."""
    assert dialog.new_image_skip_dialog_box.isChecked() is False

    window.set_new_image_skip_dialog(True)
    reopened = SettingsDialog(window)
    try:
        assert reopened.new_image_skip_dialog_box.isChecked() is True
    finally:
        reopened.close()
        reopened.deleteLater()


def test_toggling_the_new_skip_dialog_box_reaches_the_store(window, dialog):
    dialog.new_image_skip_dialog_box.setChecked(True)
    assert window._settings.new_image_skip_dialog is True
    assert window.new_image_skip_dialog is True

    dialog.new_image_skip_dialog_box.setChecked(False)
    assert window._settings.new_image_skip_dialog is False
    assert window.new_image_skip_dialog is False


def test_the_new_open_on_last_box_starts_off_and_reaches_the_store(window, dialog):
    assert dialog.new_image_open_on_last_box.isChecked() is False
    dialog.new_image_open_on_last_box.setChecked(True)
    assert window._settings.new_image_open_on_last is True
    reopened = SettingsDialog(window)
    try:
        assert reopened.new_image_open_on_last_box.isChecked() is True
    finally:
        reopened.close()
        reopened.deleteLater()
    dialog.new_image_open_on_last_box.setChecked(False)
    assert window.new_image_open_on_last is False


def test_the_keep_favourites_box_starts_on_and_reaches_the_store(window, dialog):
    """Default on (today's behaviour), and both directions reach the store,
    which is what the next launch reads."""
    assert dialog.keep_favourites_box.isChecked() is True

    dialog.keep_favourites_box.setChecked(False)
    assert window._settings.keep_favourites is False
    reopened = SettingsDialog(window)
    try:
        assert reopened.keep_favourites_box.isChecked() is False
    finally:
        reopened.close()
        reopened.deleteLater()

    dialog.keep_favourites_box.setChecked(True)
    assert window._settings.keep_favourites is True


def test_the_new_skip_dialog_box_and_its_note_sit_under_fill_with_white(dialog, qapp):
    """Top to bottom on General, in one left-aligned column: the fill box, its
    note, then the skip box and its own note. Revert: add the skip box above
    the fill box."""
    from PyQt5.QtCore import QPoint
    from PyQt5.QtWidgets import QLabel

    dialog.tabs.setCurrentIndex(0)
    dialog.show()
    qapp.processEvents()

    def note_under(box):
        page = box.parentWidget().layout()
        note = page.itemAt(page.indexOf(box) + 1).widget()
        assert isinstance(note, QLabel) and note.wordWrap()
        return note

    column = [
        dialog.new_image_white_box,
        note_under(dialog.new_image_white_box),
        dialog.new_image_skip_dialog_box,
        note_under(dialog.new_image_skip_dialog_box),
        dialog.new_image_open_on_last_box,
        note_under(dialog.new_image_open_on_last_box),
    ]
    assert all(widget.isVisible() for widget in column)
    tops = [widget.mapToGlobal(QPoint(0, 0)) for widget in column]
    assert len({top.x() for top in tops}) == 1
    assert all(
        above.y() + widget.height() <= below.y()
        for above, below, widget in zip(tops, tops[1:], column)
    )


def test_the_brush_outline_box_starts_from_the_stored_value(window, dialog):
    assert dialog.brush_outline_box.isChecked() is True

    window.set_brush_outline(False)
    reopened = SettingsDialog(window)
    try:
        assert reopened.brush_outline_box.isChecked() is False
    finally:
        reopened.close()
        reopened.deleteLater()


def test_toggling_the_reopen_box_reaches_the_store(window, dialog):
    """Without the wiring the box ticks and unticks normally and persists
    nothing, which no amount of looking at the dialog would reveal."""
    dialog.reopen_activates_existing_box.setChecked(True)

    assert window._settings.reopen_activates_existing is True
    assert window.reopen_activates_existing is True

    dialog.reopen_activates_existing_box.setChecked(False)
    assert window._settings.reopen_activates_existing is False
    assert window.reopen_activates_existing is False


def test_the_reopen_box_works_without_a_settings_store(qapp):
    """A window with no store persists nothing and reads the default back,
    which is a supported state and not an error."""
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        assert dialog.reopen_activates_existing_box.isChecked() is False
        dialog.reopen_activates_existing_box.setChecked(True)
        assert unstored.reopen_activates_existing is False
        assert unstored._settings is None
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_toggling_the_brush_outline_box_reaches_the_store_and_the_canvas(
    window, dialog
):
    assert window.canvas.footprint_preview is True

    dialog.brush_outline_box.setChecked(False)
    assert window._settings.show_brush_outline is False
    assert window.brush_outline is False
    assert window.canvas.footprint_preview is False

    dialog.brush_outline_box.setChecked(True)
    assert window._settings.show_brush_outline is True
    assert window.canvas.footprint_preview is True


def _hover_pencil_at_800(window):
    """Pencil at a zoom where its footprint clears the size threshold, with
    the pointer resting over image pixel (2, 2)."""
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    window._adopt_document(_indexed_document(), None)
    window.select_tool("pencil")
    canvas = window.canvas
    canvas.zoom_actual()
    for _ in range(12):
        canvas.zoom_in()
    pos = canvas.mapFromScene(QPointF(2.5, 2.5))
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, QPointF(pos), Qt.NoButton, Qt.NoButton,
                    Qt.NoModifier)
    )
    return canvas


def test_the_brush_outline_box_hides_and_restores_the_outline_under_a_still_pointer(
    window, dialog
):
    """The box has to reach the outline itself, not only the flag the canvas
    reports: the pointer never moves, so nothing else would repaint it."""
    canvas = _hover_pencil_at_800(window)
    assert canvas._footprint_item.isVisible()

    dialog.brush_outline_box.setChecked(False)
    assert not canvas._footprint_item.isVisible()

    dialog.brush_outline_box.setChecked(True)
    assert canvas._footprint_item.isVisible()


def test_the_tool_icon_cursor_box_starts_from_the_stored_value(window, dialog):
    assert dialog.tool_icon_cursor_box.isChecked() is True

    window.set_tool_icon_cursor(False)
    reopened = SettingsDialog(window)
    try:
        assert reopened.tool_icon_cursor_box.isChecked() is False
    finally:
        reopened.close()
        reopened.deleteLater()


def test_toggling_the_tool_icon_cursor_box_reaches_the_store_and_the_canvas(
    window, dialog
):
    assert window.canvas.tool_icon_cursor is True

    dialog.tool_icon_cursor_box.setChecked(False)
    assert window._settings.show_tool_icon_cursor is False
    assert window.tool_icon_cursor is False
    assert window.canvas.tool_icon_cursor is False

    dialog.tool_icon_cursor_box.setChecked(True)
    assert window._settings.show_tool_icon_cursor is True
    assert window.canvas.tool_icon_cursor is True


def test_the_tool_icon_cursor_box_swaps_the_pointer_under_a_still_pointer(
    window, dialog
):
    """Off gives the Pencil the plain crosshair its outline brings, on gives
    the badge back, with no mouse move in between either way."""
    canvas = _hover_pencil_at_800(window)
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor

    dialog.tool_icon_cursor_box.setChecked(False)
    assert canvas.viewport().cursor().shape() == Qt.CrossCursor

    dialog.tool_icon_cursor_box.setChecked(True)
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor


def test_a_stored_tool_icon_cursor_off_reaches_the_canvas_of_a_new_window(
    qapp, tmp_path
):
    from PyQt5.QtCore import QSettings

    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    WindowSettings(backend).show_tool_icon_cursor = False
    win = MainWindow(settings=WindowSettings(backend))
    try:
        assert win.canvas.tool_icon_cursor is False
    finally:
        win.close()
        win.deleteLater()


def test_a_stored_off_reaches_the_canvas_of_a_new_window(qapp, tmp_path):
    from PyQt5.QtCore import QSettings

    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    WindowSettings(backend).show_brush_outline = False
    win = MainWindow(settings=WindowSettings(backend))
    try:
        assert win.canvas.footprint_preview is False
    finally:
        win.close()
        win.deleteLater()


def test_a_tools_tab_size_edit_resizes_the_live_outline(window, dialog):
    """The Tools tab reaches the live tool through `set_tool_option_default`,
    not the options strip, so it is its own route to the outline."""
    from PyQt5.QtCore import QEvent, QPointF, QRectF
    from PyQt5.QtGui import QMouseEvent

    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    canvas = window.canvas
    canvas.zoom_actual()
    for _ in range(12):
        canvas.zoom_in()
    pos = canvas.mapFromScene(QPointF(2.5, 2.5))
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, QPointF(pos), Qt.NoButton, Qt.NoButton,
                    Qt.NoModifier)
    )
    item = canvas._footprint_item
    assert item.isVisible()
    before = item.path.boundingRect()

    dialog._tool_option_fields[("brush", "size")].setValue(9)
    assert window.canvas.tool.option("size") == 9
    assert item.path.boundingRect() == QRectF(0, 0, 9, 9)
    assert item.path.boundingRect() != before


def test_the_colour_readout_combo_starts_from_the_stored_value(window, dialog):
    assert dialog.colour_readout_combo.currentData() == "rgb"

    window.set_colour_readout_mode("hsv")
    reopened = SettingsDialog(window)
    try:
        assert reopened.colour_readout_combo.currentData() == "hsv"
    finally:
        reopened.close()
        reopened.deleteLater()


def test_choosing_a_colour_readout_mode_reaches_the_window_and_the_store(
    window, dialog
):
    """This preference applies as well as persisting, so the status bar's own
    button has to move with the combo rather than waiting for a restart."""
    dialog.colour_readout_combo.setCurrentText("HSV")

    assert window.colour_readout_mode == "hsv"
    assert window._settings.colour_readout_mode == "hsv"
    assert window._colour_mode_button.text() == "HSV"

    dialog.colour_readout_combo.setCurrentText("RGB")
    assert window._settings.colour_readout_mode == "rgb"


def test_the_colour_readout_combo_works_without_a_settings_store(qapp):
    """A window with no store applies the mode and persists nothing, which is
    a supported state and not an error."""
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        dialog.colour_readout_combo.setCurrentText("HSV")
        assert unstored.colour_readout_mode == "hsv"
        assert unstored._settings is None
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_levels_gamma_combo_starts_from_the_stored_value(window, dialog):
    combo = dialog.levels_gamma_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Above 1 darkens (as in Paint.NET)",
        "Above 1 brightens (as in Photoshop and GIMP)",
    ]
    assert combo.currentData() == "paintnet"

    window.set_levels_gamma_numbering("photoshop")
    reopened = SettingsDialog(window)
    try:
        assert reopened.levels_gamma_combo.currentData() == "photoshop"
    finally:
        reopened.close()
        reopened.deleteLater()


def test_choosing_a_levels_gamma_numbering_reaches_the_window_and_the_store(
    window, dialog
):
    combo = dialog.levels_gamma_combo
    combo.setCurrentIndex(combo.findData("photoshop"))
    assert window.levels_gamma_numbering == "photoshop"
    assert window._settings.levels_gamma_numbering == "photoshop"
    assert window.status_message == (
        "Levels gamma: Above 1 brightens (as in Photoshop and GIMP)"
    )

    combo.setCurrentIndex(combo.findData("paintnet"))
    assert window._settings.levels_gamma_numbering == "paintnet"


# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------


def test_pencil_preferences_size_is_fixed_and_oversized_defaults_clamp(window, dialog):
    window._settings.tool_defaults = {
        "pencil": {"size": 19, "spacing": 3},
        "brush": {"size": 17, "hardness": 30},
    }
    window._restore_tool_defaults()
    dialog.refresh_tool_defaults()
    field = dialog._tool_option_fields[("pencil", "size")]
    reason = "Pencil is always 1 px. Use Brush for larger strokes."
    assert (field.minimum(), field.maximum(), field.value()) == (1, 1, 1)
    assert field.toolTip() == field.statusTip() == reason
    field.setValue(33)
    assert field.value() == window.canvas.tool.option("size") == 1
    assert window.tool_option_default("pencil", "size") == 1
    assert window._settings.tool_defaults["pencil"]["size"] == 19

    window.set_tool_option_default("pencil", "size", 33)
    dialog._tool_option_fields[("pencil", "spacing")].setValue(5)
    assert window.canvas.tool.option("size") == 1
    assert window._settings.tool_defaults == {
        "pencil": {"spacing": 5},
        "brush": {"size": 17, "hardness": 30},
    }
    window.select_tool("brush")
    assert window.canvas.tool.option("size") == 17
    assert window.canvas.tool.option("hardness") == 30


def test_the_tools_tab_opens_showing_a_usable_number_of_rows(window):
    """The Keybinds row test's sibling, and here for the same reason: a
    `QScrollArea` caps its parent's size hint, so a page that renders can still
    open showing almost none of itself.

    Measured on 2026-08-26: 14 rows unthemed, 15 themed, against the same
    `MINIMUM_VISIBLE_ROWS = 8` the Keybinds tab uses.
    """
    dialog = SettingsDialog(window)
    try:
        dialog.tabs.setCurrentIndex(tab_index(dialog, "Tools"))
        dialog.show()
        QApplication.processEvents()

        row_height = dialog._tool_option_fields[("pencil", "size")].height()
        assert row_height > 0, "a row must be laid out before it can be counted"
        visible = dialog.tools_scroll.viewport().height() // row_height

        assert visible >= MINIMUM_VISIBLE_ROWS, (
            f"only {visible} tool option rows fit in a "
            f"{dialog.tools_scroll.viewport().height()}px viewport"
        )
    finally:
        dialog.close()
        dialog.deleteLater()


def test_every_owned_option_of_every_tool_has_a_row(dialog):
    """Generated from `TOOL_CLASSES`, so a tool cannot gain an option without
    gaining a row, the same anti-drift argument that generates the Keybinds
    rows from the registry.

    Unbuilt options are excluded from the field map deliberately, so they are
    subtracted here rather than the assertion being weakened to a subset.
    """
    from daubed.tools import TOOL_CLASSES
    from daubed.tools.defaults import owned_options

    expected = {
        (name, option.name)
        for name in TOOL_CLASSES
        for option in owned_options(name)
        if option.is_built
    }
    assert set(dialog._tool_option_fields) == expected


def _tools_tab_label(dialog, key) -> str:
    """The label in the Tools-tab row holding `key`'s field."""
    field = dialog._tool_option_fields[key]
    grid = field.parentWidget().layout()
    row, _column, _rows, _columns = grid.getItemPosition(grid.indexOf(field))
    return grid.itemAtPosition(row, 0).widget().text()


def test_every_tools_tab_label_is_unique_within_its_tool(dialog):
    """The Tools tab is one long table with no popup to say whose Opacity or
    Colour a field is, so a tool's labels must each read alone."""
    by_tool: dict[str, list[str]] = {}
    for key in dialog._tool_option_fields:
        by_tool.setdefault(key[0], []).append(_tools_tab_label(dialog, key))
    for tool, labels in by_tool.items():
        assert len(labels) == len(set(labels)), (tool, sorted(labels))


def test_a_decorated_choice_in_preferences_shows_its_row_and_persists_the_value(
    qapp, tmp_path, register_addon_tool
):
    from PyQt5.QtCore import QSettings

    from daubed.core.options import ChoiceOption

    option = ChoiceOption(
        "mode", "Demo mode", (("plain", "Plain"), ("fancy", "Fancy")), "plain",
        tip="Choose a rendering mode.",
        icons=(("fancy", "value-reset"),), tips=(("fancy", "An embellished mode."),),
    )
    register_addon_tool(options_schema=lambda self: (option,))
    path = str(tmp_path / "decorated-choice.ini")
    backend = QSettings(path, QSettings.IniFormat)
    window = MainWindow(settings=WindowSettings(backend))
    dialog = SettingsDialog(window)
    try:
        field = dialog._tool_option_fields[("demo_addon", "mode")]
        row = field.findData("fancy")
        assert field.itemText(row) == "Fancy"
        assert not field.itemIcon(row).isNull()
        assert field.itemData(row, Qt.ToolTipRole) == "An embellished mode."
        assert field.toolTip() == "Choose a rendering mode."
        assert field.isEnabled()
        assert field.currentData() == "plain"

        field.setCurrentIndex(row)

        backend.sync()
        reopened = QSettings(path, QSettings.IniFormat)
        assert json.loads(reopened.value("tools/defaults")) == {
            "demo_addon": {"mode": "fancy"},
        }
    finally:
        dialog.close()
        window.close()
        dispose(qapp, window)


def _row_default_button(field):
    grid = field.parentWidget().layout()
    row, _column, _rows, _columns = grid.getItemPosition(grid.indexOf(field))
    return grid.itemAtPosition(row, 2).widget()


def test_a_colour_and_an_index_in_preferences_edit_store_reload_and_prune(
    qapp, tmp_path, register_addon_tool, monkeypatch
):
    """The Tools tab builds both through the shared builder (the number box
    it used before reads a `suffix` an index lacks and a `minimum` a colour
    lacks), stores the colour as a list, reads it back equal in a later
    window, and drops it again once the Default button puts it back."""
    from PyQt5.QtCore import QSettings
    from PyQt5.QtGui import QColor

    from daubed.core.options import ColourOption, IndexOption
    from daubed.ui.option_fields import OptionColourButton, OptionSpinBox

    register_addon_tool(
        options_schema=lambda self: (
            ColourOption("glow_colour", "Glow colour", (0, 0, 0, 255), group="glow"),
            IndexOption("glow_index", "Glow index", 0, 255, 0, group="glow"),
        )
    )
    monkeypatch.setattr(
        "daubed.ui.option_fields.QColorDialog.getColor",
        staticmethod(lambda initial, parent, title, options: QColor(12, 34, 56, 255)),
    )
    path = str(tmp_path / "colour-default.ini")

    def stored():
        backend.sync()
        raw = QSettings(path, QSettings.IniFormat).value("tools/defaults")
        return json.loads(raw) if raw else {}

    backend = QSettings(path, QSettings.IniFormat)
    window = MainWindow(settings=WindowSettings(backend))
    dialog = SettingsDialog(window)
    try:
        colour = dialog._tool_option_fields[("demo_addon", "glow_colour")]
        index = dialog._tool_option_fields[("demo_addon", "glow_index")]
        assert isinstance(colour, OptionColourButton) and colour.isEnabled()
        assert isinstance(index, OptionSpinBox)
        assert (index.minimum(), index.maximum(), index.value()) == (0, 255, 0)

        colour.click()
        assert window.status_message == "Glow colour: #0C2238FF"
        index.setValue(9)
        assert stored() == {"demo_addon": {"glow_colour": [12, 34, 56, 255], "glow_index": 9}}
        assert window.tool_option_default("demo_addon", "glow_colour") == (12, 34, 56, 255)
    finally:
        dialog.close()
        window.close()
        dispose(qapp, window)

    backend = QSettings(path, QSettings.IniFormat)
    window = MainWindow(settings=WindowSettings(backend))
    dialog = SettingsDialog(window)
    try:
        assert window.tool_option_default("demo_addon", "glow_colour") == (12, 34, 56, 255)
        colour = dialog._tool_option_fields[("demo_addon", "glow_colour")]
        assert colour._value == (12, 34, 56, 255)
        assert dialog._tool_option_fields[("demo_addon", "glow_index")].value() == 9

        _row_default_button(colour).click()
        assert colour._value == (0, 0, 0, 255)
        assert stored() == {"demo_addon": {"glow_index": 9}}
        _row_default_button(dialog._tool_option_fields[("demo_addon", "glow_index")]).click()
        assert stored() == {}
    finally:
        dialog.close()
        window.close()
        dispose(qapp, window)


def test_the_shared_mode_appears_once_rather_than_once_per_tool(dialog):
    """**The single largest trap in this page.** The obvious implementation
    (walk `TOOL_CLASSES` and render each `options_schema()`, exactly what the
    options strip does) puts four Mode rows here, each writing one copy of
    one shared value.

    Asserted by counting labels across the "Selection tools" section rather
    than by checking the field map, because four rows would be four
    *widgets*: a field map keyed by tool would happily hold all four and look
    correct.

    **Scoped to the "Selection tools" section, not the whole page.** The
    Gradient tool owns a per-tool option that also happens to be labelled
    "Mode" (a colour-versus-alpha choice, an unrelated concept from the
    selection tools' combine mode), which is a real coincidence rather than a
    duplication of the shared value: a page-wide count would fail on that
    coincidence instead of on the regression this test exists to catch.
    `_build_tools_tab` places the "Selection tools" section strictly after
    every per-tool section, so filtering to rows past its own header isolates
    the shared rows from any other tool's same-named option.
    """
    from PyQt5.QtWidgets import QGridLayout, QLabel

    from daubed.tools.select import SelectionToolBase

    label = SelectionToolBase().find_option("combine").label
    page = dialog.tabs.widget(tab_index(dialog, "Tools"))
    grid = page.findChild(QGridLayout)
    header = next(
        child
        for child in page.findChildren(QLabel)
        if child.text() == "<b>Selection tools</b>"
    )
    header_row = grid.getItemPosition(grid.indexOf(header))[0]
    matching = [
        child
        for child in page.findChildren(QLabel)
        if child.text() == label
        and grid.getItemPosition(grid.indexOf(child))[0] > header_row
    ]
    assert len(matching) == 1, (
        f"{len(matching)} Mode rows in the Selection tools section"
    )


def test_an_unbuilt_option_is_shown_disabled_and_unreachable(
    qapp, tmp_path, register_addon_tool
):
    """The established treatment, shared with the options strip: present so a
    deliberate gap reads as a roadmap, disabled so it cannot be set, carrying
    its reason on **both** tips, and absent from the field map so no refresh or
    reset path can reach a control `set_option` would raise on.

    On an addon stub, registered before the window and the dialog are built
    since both read the registry then: the Recolour's tolerance, the last
    builtin refusal, is built and has a row like the Fill's.
    """
    from PyQt5.QtCore import QSettings

    from daubed.core.options import IntOption
    from daubed.tools.defaults import owned_options

    reason = "Not built yet: the stub's depth."
    register_addon_tool(
        options_schema=lambda self: (
            IntOption("depth", "Stub depth", 0, 4, 2, unbuilt_reason=reason),
        )
    )
    backend = QSettings(str(tmp_path / "unbuilt.ini"), QSettings.IniFormat)
    window = MainWindow(settings=WindowSettings(backend))
    dialog = SettingsDialog(window)
    try:
        depth = {o.name: o for o in owned_options("demo_addon")}["depth"]
        assert depth.is_built is False
        assert ("demo_addon", "depth") not in dialog._tool_option_fields
        for name in ("fill", "recolour"):
            assert (name, "tolerance") in dialog._tool_option_fields, name

        page = dialog.tabs.widget(tab_index(dialog, "Tools"))
        labels = [child.text() for child in page.findChildren(QLabel)]
        assert depth.label in labels, "an unbuilt option is shown, not hidden"

        disabled = [child for child in page.findChildren(QSpinBox) if child.toolTip() == reason]
        assert len(disabled) == 1
        assert disabled[0].isEnabled() is False
        assert disabled[0].statusTip() == reason
    finally:
        dialog.close()
        dialog.deleteLater()
        window.close()
        window.deleteLater()


def test_editing_a_default_reaches_the_live_tool_and_the_strip(window, dialog):
    """Applied live, deliberately: lazy instantiation would otherwise make
    "read at next use" mean *next session* for the tool you are holding and
    *right now* for every tool you are not, with no way to tell them apart."""
    window.select_tool("brush")
    dialog._tool_option_fields[("brush", "size")].setValue(13)

    assert window.canvas.tool.option("size") == 13
    assert window.options_strip.fields["size"].value() == 13
    assert window._settings.tool_defaults["brush"]["size"] == 13


def test_a_default_button_puts_one_row_back(window, dialog):
    """Driven so that the reset path and the edit path cannot disagree. It has
    to land even when the control already displays the schema default, which is
    why it applies rather than only setting the widget."""
    field = dialog._tool_option_fields[("pencil", "spacing")]
    field.setValue(13)
    assert window._settings.tool_defaults["pencil"]["spacing"] == 13

    page = dialog.tabs.widget(tab_index(dialog, "Tools"))
    buttons = [
        child
        for child in page.findChildren(QPushButton)
        if child.text() == "Default"
    ]
    # Pencil owns Size, Tip, then Spacing; the effect pins the third button.
    buttons[2].click()

    assert field.value() == 1
    assert "pencil" not in window._settings.tool_defaults


def test_load_from_toolbar_stores_only_the_diff(window, dialog):
    """**Asserted against the raw stored JSON**, not through the property.

    A round trip through `tool_defaults` passes whether or not pruning
    happened, so only the blob discriminates: `spacing` is left at its schema
    default and must not appear.
    """
    window.select_tool("brush")
    window.options_strip.fields["size"].setValue(15)
    dialog.load_from_toolbar_button.click()

    raw = window._settings.backend.value("tools/defaults")
    assert raw == '{"brush": {"size": 15}}'
    assert dialog._tool_option_fields[("brush", "size")].value() == 15
    assert "Brush" in window.status_message


def test_load_from_toolbar_follows_the_tool_across_reopenings(window):
    """Its effect depends on which tool the *window* has selected, which the
    user can change while this dialog is closed.

    **Driven through `show_preferences` rather than by constructing a dialog**,
    because the program builds one and reuses it, so a test that made a fresh
    dialog per tool would pass over the only path that can go stale. Measured
    before `showEvent` restated it: opened on the Pencil, closed, Move
    selected, reopened, the button stayed enabled and reported "Defaults
    loaded from the Move Selection toolbar" having promoted nothing.

    Both directions, because only one of them fails on a freshly built dialog.
    """
    window.show_preferences()
    dialog = window._settings_dialog
    assert dialog.load_from_toolbar_button.isEnabled() is True
    dialog.close()

    # The bounds tool, which has no options (Move gained Sampling since).
    window.select_tool("bounds")
    window.show_preferences()
    assert dialog is window._settings_dialog, "the program reuses one dialog"
    assert dialog.load_from_toolbar_button.isEnabled() is False
    dialog.close()

    window.select_tool("wand")
    window.show_preferences()
    assert dialog.load_from_toolbar_button.isEnabled() is True
    dialog.close()


def test_reset_all_puts_every_control_and_the_strip_back(window, dialog, reset_prompt):
    window.select_tool("brush")
    dialog._tool_option_fields[("brush", "size")].setValue(13)
    dialog._selection_mode_field.setCurrentIndex(1)
    dialog.startup_tool_combo.setCurrentIndex(
        dialog.startup_tool_combo.findData("wand")
    )
    dialog.tool_size_step_box.setValue(11)
    assert window._settings.tool_size_step == 11, "the box writes the setting"
    reset_prompt.answer = True

    dialog.reset_tools_button.click()

    assert dialog._tool_option_fields[("brush", "size")].value() == BRUSH_SIZE_DEFAULT
    assert dialog._selection_mode_field.currentData() == "replace"
    assert dialog.startup_tool_combo.currentData() == "pencil"
    assert dialog.tool_size_step_box.value() == window._settings.tool_size_step == 5
    assert window._settings.tool_defaults == {}
    # The strip is a view onto the same tool, so it has to have followed.
    assert window.options_strip.fields["size"].value() == BRUSH_SIZE_DEFAULT


def _choose_shift_aspect(dialog, value: str) -> None:
    dialog.shift_aspect_combo.setCurrentIndex(dialog.shift_aspect_combo.findData(value))


def test_the_shift_aspect_combo_reaches_the_tools_and_stores_only_a_change(
    window, dialog, sample_png
):
    """Original by default, from the option's schema; Current reaches every
    tool's context and the store, and going back removes the key again."""
    from daubed.tools.frame import SHIFT_ASPECT_OPTION
    from daubed.ui.settings import KEY_SHIFT_RESIZE_ASPECT

    window.load_path(sample_png)
    combo = dialog.shift_aspect_combo
    assert combo.currentData() == "original"
    assert [
        (combo.itemData(i), combo.itemText(i)) for i in range(combo.count())
    ] == list(SHIFT_ASPECT_OPTION.choices)
    assert combo.toolTip()
    assert window.canvas.tool_context().shift_aspect == "original"

    _choose_shift_aspect(dialog, "current")
    assert window.canvas.tool_context().shift_aspect == "current"
    assert window._settings.backend.value(KEY_SHIFT_RESIZE_ASPECT) == "current"

    _choose_shift_aspect(dialog, "original")
    assert window.canvas.tool_context().shift_aspect == "original"
    assert not window._settings.backend.contains(KEY_SHIFT_RESIZE_ASPECT)


def test_the_shift_aspect_combo_starts_from_the_stored_value(window):
    window._settings.shift_resize_aspect = "current"
    reopened = SettingsDialog(window)
    try:
        assert reopened.shift_aspect_combo.currentData() == "current"
    finally:
        reopened.close()
        reopened.deleteLater()


def test_reset_all_tools_puts_the_shift_aspect_back_and_unstores_it(
    window, dialog, reset_prompt
):
    from daubed.ui.settings import KEY_SHIFT_RESIZE_ASPECT

    _choose_shift_aspect(dialog, "current")
    reset_prompt.answer = True
    dialog.reset_tools_button.click()
    assert dialog.shift_aspect_combo.currentData() == "original"
    assert window.shift_resize_aspect == "original"
    assert not window._settings.backend.contains(KEY_SHIFT_RESIZE_ASPECT)


def test_the_shift_aspect_applies_without_a_settings_store(qapp):
    unstored = MainWindow()
    try:
        unstored.set_shift_resize_aspect("current")
        assert unstored.shift_resize_aspect == "current"
    finally:
        unstored.close()
        dispose(qapp, unstored)


def _field_value(widget):
    for read in ("value", "currentData", "isChecked", "text"):
        if hasattr(widget, read):
            return getattr(widget, read)()
    raise AssertionError(f"no way to read {widget!r}")


def _tools_state(window, dialog) -> dict:
    """Everything a tools reset could move, live and stored."""
    from daubed.tools.defaults import owned_options

    return dict(
        stored=window._settings.tool_defaults,
        startup=window._settings.startup_tool,
        mode=window._settings.default_selection_mode,
        live={
            name: {o.name: tool.option(o.name) for o in owned_options(name)}
            for name, tool in window._tools.items()
        },
        current=window.canvas.tool.name,
        strip={k: _field_value(w) for k, w in window.options_strip.fields.items()},
        fields={k: _field_value(w) for k, w in dialog._tool_option_fields.items()},
        mode_field=dialog._selection_mode_field.currentData(),
        startup_field=dialog.startup_tool_combo.currentData(),
        keybinds=window._settings.keybinds,
        wheel=window._settings.wheel_bindings,
        status=window.status_message,
    )


def _seed_custom_tools(window, dialog):
    """Two tools' stored defaults, a stored default for a tool this session
    lacks, a non-default startup tool and shared mode, an instantiated tool
    left inactive, and a toolbar value on the current tool that differs from
    its stored default. Plus a key, a wheel slot and an unrelated toggle,
    which a tools reset must leave alone."""
    window.set_tool_option_default("pencil", "spacing", 13)
    window.set_tool_option_default("brush", "hardness", 30)
    window._settings.tool_defaults = {
        **window._settings.tool_defaults,
        "absent_tool": {"size": 3},
    }
    dialog.startup_tool_combo.setCurrentIndex(dialog.startup_tool_combo.findData("wand"))
    dialog._selection_mode_field.setCurrentIndex(
        dialog._selection_mode_field.findData("union")
    )
    window.select_tool("brush")
    window.select_tool("wand")
    window.options_strip.fields["tolerance"].setValue(25)
    window.set_keybind("file-open", 0, "Ctrl+Shift+O")
    window.set_wheel_binding("plain", "zoom")
    window._settings.confirm_discard = False


def _rerun_spies(monkeypatch, window) -> list:
    forgotten = []
    for name, tool in window._tools.items():
        original = tool.forget_rerun
        monkeypatch.setattr(
            tool,
            "forget_rerun",
            lambda original=original, name=name: forgotten.append(name) or original(),
        )
    return forgotten


def test_declining_the_tools_reset_changes_nothing_anywhere(
    window, dialog, reset_prompt, monkeypatch, tmp_path
):
    _seed_custom_tools(window, dialog)
    before = _tools_state(window, dialog)
    assert before["live"]["wand"]["tolerance"] == 25
    assert before["live"]["brush"]["hardness"] == 30
    before_bytes = _ini_bytes(window, tmp_path)
    calls = _spies(
        monkeypatch,
        (window, "reset_tool_defaults"),
        (window, "set_tool_option_default"),
        (window, "set_default_selection_mode"),
        (dialog, "refresh_tool_defaults"),
        (dialog, "_report"),
    )
    forgotten = _rerun_spies(monkeypatch, window)
    pending = []
    reset_prompt.during = lambda: pending.append(_tools_state(window, dialog))

    dialog.reset_tools_button.click()

    assert pending == [before], "something moved while the question was open"
    assert _tools_state(window, dialog) == before
    assert not any(calls.values()), calls
    assert forgotten == []
    assert _ini_bytes(window, tmp_path) == before_bytes
    reread = _settings_from_copy(window, tmp_path, "cancelled-copy.ini")
    assert reread.tool_defaults == {
        "pencil": {"spacing": 13},
        "brush": {"hardness": 30},
        "absent_tool": {"size": 3},
    }
    assert (reread.startup_tool, reread.default_selection_mode) == ("wand", "union")


def test_confirming_the_tools_reset_resets_tools_only(
    window, dialog, reset_prompt, monkeypatch, tmp_path
):
    """Every instantiated tool back to its shipped options (the inactive one
    too), re-tuning ended, the current tool kept; the absent tool's stored
    defaults, keys, wheel and other preferences untouched, on disk too."""
    from daubed.tools.defaults import owned_options

    _seed_custom_tools(window, dialog)
    resets = _spy(monkeypatch, window, "reset_tool_defaults")
    reports = _spy(monkeypatch, dialog, "_report")
    forgotten = _rerun_spies(monkeypatch, window)
    reset_prompt.answer = True

    dialog.reset_tools_button.click()

    assert len(reset_prompt.asked) == 1 and len(resets) == 1
    assert window._settings.tool_defaults == {"absent_tool": {"size": 3}}
    assert window._settings.startup_tool == "pencil"
    assert window._settings.default_selection_mode == "replace"
    assert window._tools["pencil"].option("spacing") == 1
    assert window._tools["brush"].option("hardness") == 75
    assert window._tools["wand"].option("tolerance") == 0
    for name, tool in window._tools.items():
        for option in owned_options(name):
            assert tool.option(option.name) == option.default, (name, option.name)
    assert sorted(forgotten) == sorted(window._tools)
    assert window.canvas.tool.name == "wand", "the reset switched tools"
    assert window.options_strip.fields["tolerance"].value() == 0
    assert dialog._tool_option_fields[("brush", "hardness")].value() == 75
    assert dialog.startup_tool_combo.currentData() == "pencil"
    assert window._keybinds["file-open"] == ("Ctrl+Shift+O", "")
    assert window.canvas.wheel_bindings["plain"] == "zoom"
    assert reports == [("All tool defaults reset",)]

    reread = _settings_from_copy(window, tmp_path, "confirmed-copy.ini")
    assert reread.tool_defaults == {"absent_tool": {"size": 3}}
    assert (reread.startup_tool, reread.default_selection_mode) == ("pencil", "replace")
    assert reread.keybinds == {"file-open": "Ctrl+Shift+O"}
    assert reread.wheel_bindings["plain"] == "zoom"
    assert reread.confirm_discard is False


@pytest.mark.parametrize("answer", [False, True])
def test_both_resets_answer_safely_without_a_settings_store(qapp, reset_prompt, answer):
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        unstored.select_tool("brush")
        dialog._tool_option_fields[("brush", "size")].setValue(9)
        combo = dialog._wheel_combos["shift"]
        combo.setCurrentIndex(combo.findData("zoom"))
        reset_prompt.answer = answer

        dialog.reset_tools_button.click()
        dialog.reset_all_button.click()

        assert len(reset_prompt.asked) == 2
        assert unstored.canvas.tool.option("size") == (BRUSH_SIZE_DEFAULT if answer else 9)
        assert unstored.canvas.wheel_bindings["shift"] == (
            "scroll-horizontal" if answer else "zoom"
        )
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


def test_the_startup_tool_combo_offers_every_tool_by_its_full_title(dialog):
    """`Tool.title`, matching the options strip. The Tools *panel* says "Move
    Bounds" where the class says "Move Selection Bounds", which is a dock-width
    concession rather than drift: a settings page has no such constraint.
    """
    from daubed.tools import TOOL_CLASSES
    from daubed.tools.view import VIEW_TOOL_NAMES

    offered = {
        dialog.startup_tool_combo.itemData(i): dialog.startup_tool_combo.itemText(i)
        for i in range(dialog.startup_tool_combo.count())
    }
    # Pan and Zoom are offered only while shown, which is off by default.
    assert offered == {
        name: builder.title
        for name, builder in TOOL_CLASSES.items()
        if name not in VIEW_TOOL_NAMES
    }


def test_the_selection_mode_default_is_stored_under_its_own_scalar_key(
    window, dialog
):
    """One class attribute with one home. Threading it through the per-tool
    blob would invent a second shape for one option and give it four homes."""
    dialog._selection_mode_field.setCurrentIndex(1)

    assert window._settings.default_selection_mode == "union"
    assert window._settings.tool_defaults == {}


def test_an_addon_tool_reaches_every_generated_page(
    qapp, tmp_path, register_addon_tool
):
    """The third surface generated per tool, alongside the panel row and the
    keybind row.

    Worth its own test because a generated surface reads whatever class
    attributes it was written against, and a tool the suite does not cover is
    exactly where a missing one surfaces. The dialog is built after the
    registration, which is the real order: addons load before the window, and
    everything here is generated as the window and the dialog are built.
    """
    from PyQt5.QtCore import QSettings

    from daubed.core.options import IntOption

    register_addon_tool(options_schema=lambda self: (IntOption("width", "W", 1, 9, 3),))
    backend = QSettings(str(tmp_path / "addon.ini"), QSettings.IniFormat)
    window = MainWindow(settings=WindowSettings(backend))
    dialog = SettingsDialog(window)
    try:
        assert "tool-demo_addon" in dialog._keybind_edits
        assert ("demo_addon", "width") in dialog._tool_option_fields
        offered = {
            dialog.startup_tool_combo.itemData(index)
            for index in range(dialog.startup_tool_combo.count())
        }
        assert "demo_addon" in offered
    finally:
        dialog.close()
        dialog.deleteLater()
        window.close()
        window.deleteLater()


def test_the_tools_page_works_without_a_settings_store(qapp, reset_prompt):
    """The dialog's contract: it reads and writes through the window, so it
    still works against one that persists nothing."""
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        unstored.select_tool("brush")
        dialog._tool_option_fields[("brush", "size")].setValue(9)
        assert unstored.canvas.tool.option("size") == 9
        assert unstored._settings is None
        # And the buttons must not raise with nothing to write to.
        reset_prompt.answer = True
        dialog.load_from_toolbar_button.click()
        dialog.reset_tools_button.click()
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


# ----------------------------------------------------------------------
# Settings files
# ----------------------------------------------------------------------


def _settings_file(tmp_path, name="in.daubed-settings.json", **sections):
    document = {"format": settings_transfer.FORMAT, "version": settings_transfer.VERSION}
    document.update(sections)
    path = tmp_path / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _store_snapshot(window) -> dict:
    backend = window._settings.backend
    return {key: backend.value(key) for key in backend.allKeys()}


def test_export_settings_writes_the_chosen_path(
    window, dialog, settings_file_prompts, tmp_path
):
    window.set_onion_preference("wrap", True)
    target = tmp_path / "mine.daubed-settings.json"
    settings_file_prompts.export_path.answer = str(target)
    dialog.export_settings_button.click()
    assert settings_transfer.read(target).values["preferences"] == {"onion_wrap": True}
    assert settings_file_prompts.export_path.asked[0][0].endswith(
        settings_transfer.EXPORT_SUFFIX
    )
    assert "mine.daubed-settings.json" in window.status_message


def test_cancelling_the_summary_writes_nothing_and_calls_no_setter(
    window, dialog, settings_file_prompts, tmp_path, settings_backup_dir, monkeypatch
):
    calls = []
    monkeypatch.setattr(settings_transfer, "apply_change", lambda *a: calls.append(a))
    path = _settings_file(tmp_path, preferences={"onion_wrap": True}, bindings={})
    settings_file_prompts.import_file.answer = str(path)
    before = _store_snapshot(window)
    dialog.import_settings_button.click()
    assert len(settings_file_prompts.summary.asked) == 1
    assert _store_snapshot(window) == before
    assert not settings_backup_dir.exists()
    assert calls == []


def _summary_plan(window, tmp_path, **sections):
    path = _settings_file(tmp_path, **sections)
    return window.plan_settings_import(settings_transfer.read(path))


@pytest.mark.parametrize("how", ["escape", "cancel", "close"])
def test_escape_cancel_and_closing_each_dismiss_the_summary(window, tmp_path, how):
    plan = _summary_plan(window, tmp_path, preferences={"onion_wrap": True})
    summary = SettingsImportDialog(window, plan)
    try:
        assert summary.cancel_button.isDefault()
        assert summary.import_button.isEnabled()
        summary.show()
        QTest.qWaitForWindowExposed(summary)
        if how == "escape":
            QTest.keyClick(summary, Qt.Key_Escape)
        elif how == "cancel":
            summary.cancel_button.click()
        else:
            summary.close()
        assert summary.result() == QDialog.Rejected
        assert not summary.isVisible()
    finally:
        summary.deleteLater()


def test_the_real_summary_answers_none_unless_accepted(
    window, tmp_path, settings_file_prompts, monkeypatch
):
    plan = _summary_plan(window, tmp_path, preferences={"onion_wrap": True})
    ask = settings_file_prompts.real["ask_settings_import"]
    monkeypatch.setattr(SettingsImportDialog, "exec_", lambda self: QDialog.Rejected)
    assert ask(window, plan) is None
    monkeypatch.setattr(SettingsImportDialog, "exec_", lambda self: QDialog.Accepted)
    assert ask(window, plan) == {"preferences"}


def test_import_is_greyed_until_a_section_with_changes_is_ticked(
    window, tmp_path, monkeypatch
):
    """Preferences changes something; Tool defaults holds nothing new; the
    bindings cannot be imported at all, faked with a shipped clash."""
    real = command_registry.defaults

    def clashing_defaults():
        table = real()
        table["file-new"] = table["file-open"]
        return table

    monkeypatch.setattr(command_registry, "defaults", clashing_defaults)
    plan = _summary_plan(
        window, tmp_path, preferences={"onion_wrap": True}, tools={}, bindings={}
    )
    summary = SettingsImportDialog(window, plan)
    try:
        boxes = summary.section_boxes
        assert boxes["preferences"].isEnabled() and boxes["preferences"].isChecked()
        assert not boxes["tools"].isEnabled()
        assert "no changes" in boxes["tools"].text()
        assert not boxes["bindings"].isEnabled()
        assert "share" in boxes["bindings"].toolTip()
        assert summary.import_button.isEnabled()
        boxes["preferences"].setChecked(False)
        assert not summary.import_button.isEnabled()
    finally:
        summary.deleteLater()


def test_the_summary_is_plain_text_and_caps_its_lists(window, tmp_path):
    unknown = {f"<b>no_such_{n}</b>": 1 for n in range(30)}
    names = ("pencil", "brush", "eraser", "fill", "line", "text", "gradient", "clone")
    keys = {f"tool-{name}": f"Ctrl+Alt+F{n}" for n, name in enumerate(names, 1)}
    keys.update({"file-new": "Ctrl+Alt+F9", "file-open": "Ctrl+Alt+F10"})
    keys.update({"file-save": "Ctrl+Alt+F11", "file-close": "Ctrl+Alt+F12"})
    plan = _summary_plan(
        window,
        tmp_path,
        name=f"{MARKUP_NAME}bold.json",
        preferences=unknown,
        bindings={"keys": keys},
    )
    summary = SettingsImportDialog(window, plan)
    try:
        assert summary.heading.textFormat() == Qt.PlainText
        assert f"{MARKUP_NAME}bold.json" in summary.heading.text()
        details = summary.details.toPlainText()
        assert f"... and {30 - MAX_THEME_LINES} more" in details
        assert f"... and {len(keys) - MAX_THEME_LINES} more" in details
    finally:
        summary.deleteLater()


def test_the_summary_names_wheel_actions_as_the_keybinds_tab_does(window, tmp_path):
    plan = _summary_plan(window, tmp_path, bindings={"wheel": {"alt": "zoom"}})
    summary = SettingsImportDialog(window, plan)
    try:
        details = summary.details.toPlainText()
        assert "Alt + Wheel: Adjust tool size -> Zoom" in details
        assert "tool-size" not in details
    finally:
        summary.deleteLater()


def test_accepting_an_import_rebuilds_the_dialog_on_the_same_tab(
    window, settings_file_prompts, tmp_path, qapp
):
    window.show_preferences()
    old = window._settings_dialog
    old.tabs.setCurrentIndex(tab_index(old, "Canvas"))
    gone = []
    old.destroyed.connect(lambda *_: gone.append(True))
    path = _settings_file(tmp_path, preferences={"onion_wrap": True})
    settings_file_prompts.import_file.answer = str(path)
    settings_file_prompts.summary.answer = {"preferences"}
    old.import_settings_button.click()
    qapp.processEvents()
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    new = window._settings_dialog
    assert new is not None and new is not old
    assert gone == [True]
    assert new.tabs.currentIndex() == tab_index(new, "Canvas")
    assert new.onion_wrap_box.isChecked()
    assert "Backup: before-import-" in window.status_message


def test_a_refused_settings_file_warns_and_opens_no_summary(
    window, dialog, settings_file_prompts, tmp_path
):
    bad = tmp_path / "bad.json"
    bad.write_text('{"format": "daubED theme", "version": 1}', encoding="utf-8")
    settings_file_prompts.import_file.answer = str(bad)
    dialog.import_settings_button.click()
    assert "not a settings file" in settings_file_prompts.error.asked[0][0]
    assert settings_file_prompts.summary.asked == []


@pytest.mark.parametrize("failure", ["partial", "oserror"])
def test_a_failed_import_says_what_happened(
    window, dialog, settings_file_prompts, tmp_path, monkeypatch, failure
):
    backup = tmp_path / "before-import-20261105-120000-1.daubed-settings.json"

    def fail(_plan):
        if failure == "partial":
            raise settings_transfer.SettingsImportPartial(backup, RuntimeError("boom"))
        raise OSError("disk gone")

    monkeypatch.setattr(window, "import_settings", fail)
    settings_file_prompts.import_file.answer = str(
        _settings_file(tmp_path, preferences={"onion_wrap": True})
    )
    settings_file_prompts.summary.answer = {"preferences"}
    dialog.import_settings_button.click()
    text = settings_file_prompts.error.asked[0][0]
    if failure == "partial":
        assert backup.name in text and "part-way" in text
    else:
        assert "Nothing was imported" in text


def test_the_settings_file_buttons_are_greyed_without_a_store(qapp):
    unstored = MainWindow()
    dialog = SettingsDialog(unstored)
    try:
        for button in (dialog.export_settings_button, dialog.import_settings_button):
            assert not button.isEnabled()
            assert button.toolTip() == NO_SETTINGS_STORE
    finally:
        dialog.close()
        dialog.deleteLater()
        unstored.close()
        unstored.deleteLater()


# ----------------------------------------------------------------------
# Theme files
# ----------------------------------------------------------------------


def _theme_file(path, name="Blue Fire", window="#102030", **fields):
    data = {
        "format": theme_store.FORMAT,
        "version": theme_store.VERSION,
        "name": name,
        "colours": {"window": window},
    }
    data.update(fields)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _import(dialog, theme_prompts, path):
    theme_prompts.import_file.answer = str(path)
    theme_prompts.ask_import.answer = True
    dialog.import_theme_button.click()


def _combo_labels(dialog):
    """Every cell's full label, the tooltip a custom cell keeps unelided."""
    return [cell.toolTip() for cell in dialog.theme_grid.cells()]


def _checked_label(dialog):
    return dialog.theme_grid.cell(dialog.current_theme_name()).toolTip()


def test_an_import_applies_live_persists_and_selects(
    window, dialog, theme_prompts, tmp_path, qapp
):
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))

    assert window.window_theme == "user:blue-fire"
    assert window._settings.window_theme == "user:blue-fire"
    assert dialog.current_theme_name() == "user:blue-fire"
    assert _checked_label(dialog) == "Blue Fire"
    assert qapp.palette().color(QPalette.Window).name() == "#102030"
    assert dialog.remove_theme_button.isEnabled()


def test_cancelling_an_import_changes_nothing(
    window, dialog, theme_prompts, tmp_path, theme_dir
):
    theme_prompts.import_file.answer = str(_theme_file(tmp_path / "source.json"))
    theme_prompts.ask_import.answer = False
    dialog.import_theme_button.click()

    assert window.window_theme == "system"
    assert not theme_dir.exists()
    assert "Blue Fire" not in _combo_labels(dialog)


def test_a_refused_file_warns_and_changes_nothing(
    window, dialog, theme_prompts, tmp_path, theme_dir
):
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    theme_prompts.import_file.answer = str(bad)
    dialog.import_theme_button.click()

    assert "JSON" in theme_prompts.error.asked[0][0]
    assert theme_prompts.ask_import.asked == []
    assert window.window_theme == "system"
    assert not theme_dir.exists()


def test_a_re_import_replaces_with_no_second_row(
    window, dialog, theme_prompts, tmp_path, theme_dir, qapp
):
    source = _theme_file(tmp_path / "source.json")
    _import(dialog, theme_prompts, source)
    _import(dialog, theme_prompts, _theme_file(source, window="#203040"))

    assert _combo_labels(dialog).count("Blue Fire") == 1
    assert [entry.name for entry in theme_dir.iterdir()] == ["blue-fire.json"]
    assert "replaces" in theme_prompts.ask_import.asked[-1][0]
    assert qapp.palette().color(QPalette.Window).name() == "#203040"


def test_a_built_in_name_imports_beside_the_built_in_and_re_imports_onto_itself(
    window, dialog, theme_prompts, tmp_path, theme_dir
):
    source = _theme_file(tmp_path / "source.json", name="dark")
    _import(dialog, theme_prompts, source)
    _import(dialog, theme_prompts, source)

    labels = [label.casefold() for label in _combo_labels(dialog)]
    assert labels.count("dark") == 1
    assert labels.count("dark (imported)") == 1
    assert len(list(theme_dir.iterdir())) == 1


def test_the_summary_says_what_was_filled_skipped_and_hard_to_read(
    dialog, theme_prompts, tmp_path
):
    colours = {"window": "#000000", "text": "#000000", "base": "#000000", "nope": "#000000"}
    _import(dialog, theme_prompts, _theme_file(tmp_path / "a.json", colours=colours))

    summary = theme_prompts.ask_import.asked[0][0]
    assert "taken from Dark" in summary and "button_text" in summary
    assert "'nope'" in summary
    assert "Text: 1.00:1" in summary


def test_the_summary_caps_a_file_full_of_bad_keys(dialog, theme_prompts, tmp_path):
    colours = {"window": "#000000", **{f"key{n}": "#000000" for n in range(500)}}
    _import(dialog, theme_prompts, _theme_file(tmp_path / "a.json", colours=colours))

    summary = theme_prompts.ask_import.asked[0][0]
    assert "key499" not in summary
    assert f"and {500 - MAX_THEME_LINES} more" in summary


def test_an_export_writes_what_is_on_screen(window, dialog, theme_prompts, tmp_path):
    from daubed.ui import themes

    window.set_window_theme("dim")
    path = tmp_path / "out"
    theme_prompts.export_path.answer = str(path)
    dialog.export_theme_button.click()

    assert theme_prompts.export_path.asked[0][0] == f"dim{theme_store.EXPORT_SUFFIX}"
    written = theme_store.read(path)
    assert written.name == "Dim"
    assert written.colours == themes._DIM_COLOURS
    assert written.canvas == themes.canvas_colours_of(themes.DIM.canvas)
    assert [entry.name for entry in tmp_path.iterdir() if entry.name.startswith("out")] == ["out"]


def test_remove_returns_to_system_and_greys_on_a_built_in(
    window, dialog, theme_prompts, tmp_path, theme_dir
):
    assert not dialog.remove_theme_button.isEnabled()
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))

    theme_prompts.remove.answer = False
    dialog.remove_theme_button.click()
    assert window.window_theme == "user:blue-fire"

    theme_prompts.remove.answer = True
    dialog.remove_theme_button.click()
    assert window.window_theme == "system"
    assert dialog.current_theme_name() == "system"
    assert "Blue Fire" not in _combo_labels(dialog)
    assert list(theme_dir.iterdir()) == []
    assert not dialog.remove_theme_button.isEnabled()


def test_a_failed_save_reports_and_changes_nothing(
    window, dialog, theme_prompts, tmp_path, monkeypatch
):
    def refuse(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(theme_store.atomic, "write_bytes", refuse)
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))

    assert "disk full" in theme_prompts.error.asked[0][0]
    assert window.window_theme == "system"
    assert "Blue Fire" not in _combo_labels(dialog)


def test_a_failed_delete_reports_and_changes_nothing(
    window, dialog, theme_prompts, tmp_path, monkeypatch
):
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))

    def refuse(*_args, **_kwargs):
        raise OSError("read only")

    monkeypatch.setattr(theme_store, "delete", refuse)
    theme_prompts.remove.answer = True
    dialog.remove_theme_button.click()

    assert "read only" in theme_prompts.error.asked[0][0]
    assert window.window_theme == "user:blue-fire"


def test_a_file_deleted_under_the_active_theme_leaves_the_grid_on_it(
    window, theme_prompts, tmp_path, theme_dir
):
    first = SettingsDialog(window)
    _import(first, theme_prompts, _theme_file(tmp_path / "source.json"))
    first.close()
    first.deleteLater()
    (theme_dir / "blue-fire.json").unlink()

    from daubed.ui import themes

    themes.load_user_themes()
    reopened = SettingsDialog(window)
    assert reopened.current_theme_name() == "user:blue-fire"
    assert themes.active().label == "Blue Fire"
    reopened.close()
    reopened.deleteLater()


def test_the_folder_note_counts_bad_files_and_escapes_what_they_said(window, theme_dir):
    assert SettingsDialog(window).theme_failures_note.isHidden()

    theme_dir.mkdir()
    (theme_dir / f"{MARKUP_NAME}bad.json").write_text("{", encoding="utf-8")
    note = SettingsDialog(window).theme_failures_note
    assert not note.isHidden()
    assert "1 file" in note.text()
    assert f"{MARKUP_NAME_ESCAPED}bad" in note.toolTip()


def test_the_theme_message_boxes_never_read_a_files_text_as_rich_text(
    qapp, theme_prompts, monkeypatch
):
    """Run for real with `exec_` answered: a box left on its default format
    guesses rich text from what a file said."""
    formats = []

    def answer(box):
        formats.append(box.textFormat())
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, "exec_", answer)
    theme_prompts.real["ask_theme_import"](None, "<b>x</b>")
    theme_prompts.real["confirm_remove"](None, "<b>x</b>")
    theme_prompts.real["confirm_replace_theme"](None, "<b>x</b>")
    theme_prompts.real["show_error"](None, "<b>x</b>")
    assert formats == [Qt.PlainText] * 4


def test_remove_follows_the_grid_and_edit_stays_on(window, dialog, theme_prompts, tmp_path):
    """The dialog is built once and kept, so a pick has to update it. Edit
    works on every theme; only its tooltip follows the pick."""
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))
    imported_tip = dialog.edit_theme_button.toolTip()
    dialog.select_theme("dim")
    assert not dialog.remove_theme_button.isEnabled()
    assert dialog.edit_theme_button.isEnabled()
    built_in_tip = dialog.edit_theme_button.toolTip()
    assert "copy" in built_in_tip and "copy" not in imported_tip
    dialog.select_theme("user:blue-fire")
    assert dialog.remove_theme_button.isEnabled()
    assert dialog.edit_theme_button.isEnabled()
    assert dialog.edit_theme_button.toolTip() == imported_tip
    dialog.select_theme("dark")
    assert dialog.edit_theme_button.toolTip() == built_in_tip


def _run_editor(monkeypatch, name=None, edits=None):
    """Stand a real editor in for the modal one: built from what Settings
    seeds it with, edited by typing, its result returned as Save would.
    Returns the list of seeds it was given."""
    from daubed.ui import settings_dialog
    from daubed.ui.theme_editor import ThemeEditorDialog

    seeds = []

    def run(parent, title, seed_name, colours, canvas, swatches=None):
        seeds.append({"title": title, "name": seed_name, "colours": colours, "canvas": canvas})
        editor = ThemeEditorDialog(seed_name, colours, canvas, parent, title=title)
        try:
            if name is not None:
                editor.name_edit.setText(name)
            for key, value in (edits or {}).items():
                field = editor.hex_fields[key]
                field.selectAll()
                QTest.keyClicks(field, value)
            return editor.result_file()
        finally:
            editor.deleteLater()

    monkeypatch.setattr(settings_dialog, "edit_theme", run)
    return seeds


def test_new_theme_starts_from_the_screen_and_saves_one_file_it_selects(
    window, dialog, theme_dir, qapp, monkeypatch
):
    from daubed.ui import themes

    window.set_window_theme("dim")
    seeds = _run_editor(monkeypatch, name="Ember", edits={"window": "#5a2010"})
    dialog.new_theme_button.click()

    assert seeds[0]["name"] == "Dim copy"
    assert seeds[0]["colours"] == themes._DIM_COLOURS
    assert seeds[0]["canvas"] == themes.canvas_colours_of(themes.DIM.canvas)
    assert [entry.name for entry in theme_dir.iterdir()] == ["ember.json"]
    assert theme_store.read(theme_dir / "ember.json").colours["window"] == "#5a2010"
    assert window.window_theme == "user:ember"
    assert _checked_label(dialog) == "Ember"
    assert qapp.palette().color(QPalette.Window).name() == "#5a2010"
    assert dialog.edit_theme_button.isEnabled()
    assert dialog.remove_theme_button.isEnabled()
    assert window.status_message == "Theme: Ember"


def test_saving_an_imported_edit_under_its_own_name_replaces_it(
    window, dialog, theme_prompts, tmp_path, theme_dir, monkeypatch
):
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))
    assert dialog.edit_theme_button.isEnabled()

    seeds = _run_editor(monkeypatch, edits={"text": "#ffeedd"})
    dialog.edit_theme_button.click()

    assert seeds[0]["name"] == "Blue Fire"
    # The file held only `window`; the editor opens on every colour.
    assert seeds[0]["colours"]["window"] == "#102030"
    assert set(seeds[0]["colours"]) == set(theme_store.COLOUR_KEYS)
    assert theme_prompts.replace.asked == []
    assert [entry.name for entry in theme_dir.iterdir()] == ["blue-fire.json"]
    assert theme_store.read(theme_dir / "blue-fire.json").colours["text"] == "#ffeedd"
    assert window.window_theme == "user:blue-fire"


def test_a_renamed_edit_saves_beside_the_original(
    window, dialog, theme_prompts, tmp_path, theme_dir, monkeypatch
):
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))
    _run_editor(monkeypatch, name="Blue Ice")
    dialog.edit_theme_button.click()

    assert sorted(entry.name for entry in theme_dir.iterdir()) == [
        "blue-fire.json",
        "blue-ice.json",
    ]
    assert window.window_theme == "user:blue-ice"
    assert theme_prompts.replace.asked == []


def test_editing_a_built_in_saves_a_copy_and_leaves_the_built_in(
    window, dialog, theme_prompts, theme_dir, qapp, monkeypatch
):
    from daubed.ui import themes

    dialog.select_theme("dim")
    seeds = _run_editor(monkeypatch, name="Ember", edits={"window": "#5a2010"})
    dialog.edit_theme_button.click()

    assert seeds[0]["title"] == "Edit a copy of Dim"
    assert seeds[0]["name"] == "Dim copy"
    assert seeds[0]["colours"] == themes._DIM_COLOURS
    assert seeds[0]["canvas"] == themes.canvas_colours_of(themes.DIM.canvas)
    assert [entry.name for entry in theme_dir.iterdir()] == ["ember.json"]
    assert window.window_theme == "user:ember"
    assert _checked_label(dialog) == "Ember"
    assert themes.by_name("dim") is themes.DIM
    assert dialog.theme_grid.cell("dim") is not None


def test_a_built_in_edit_seeds_from_the_theme_not_the_screen(
    window, dialog, qapp, monkeypatch
):
    """The screen is made to differ from the theme on purpose: normally the
    two are equal and the test could not tell which seed was taken."""
    from PyQt5.QtGui import QColor

    from daubed.ui import themes

    dialog.select_theme("dim_green")
    theme = themes.by_name("dim_green")
    seeds = _run_editor(monkeypatch)
    before = QPalette(qapp.palette())
    try:
        qapp.setPalette(QPalette(QColor("#123456")))
        dialog.edit_theme_button.click()
    finally:
        qapp.setPalette(before)

    assert seeds[0]["title"] == f"Edit a copy of {theme.label}"
    assert seeds[0]["colours"] == themes.colours_of(theme.palette())
    assert seeds[0]["colours"]["window"] != "#123456"


def test_system_edits_as_a_copy(window, dialog, monkeypatch):
    """Under System the screen is the desktop palette, so which of the two
    it seeds from cannot be told apart here: this checks the route only."""
    dialog.select_theme("system")
    seeds = _run_editor(monkeypatch)
    dialog.edit_theme_button.click()

    assert seeds[0]["title"] == "Edit a copy of System"
    assert seeds[0]["name"] == "System copy"


def test_a_built_in_copy_taking_an_imported_name_asks_first(
    window, dialog, theme_prompts, tmp_path, theme_dir, monkeypatch
):
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))
    dialog.select_theme("dim")
    _run_editor(monkeypatch, name="Blue Fire", edits={"window": "#777777"})
    theme_prompts.replace.answer = False
    dialog.edit_theme_button.click()

    assert theme_prompts.replace.asked == [("Blue Fire",)]
    assert [entry.name for entry in theme_dir.iterdir()] == ["blue-fire.json"]
    assert theme_store.read(theme_dir / "blue-fire.json").colours["window"] == "#102030"
    assert window.window_theme == "dim"


def _menu_entries(dialog):
    menu = dialog._theme_menu()
    try:
        return [(action.text(), action.isEnabled()) for action in menu.actions()]
    finally:
        menu.deleteLater()


def test_a_cell_menu_applies_its_theme_then_asks_for_the_menu(window, dialog, monkeypatch):
    from PyQt5.QtWidgets import QMenu

    # Dismissed: a real menu's `exec_` would wait forever offscreen.
    monkeypatch.setattr(QMenu, "exec_", lambda *_: None)
    chosen, requested = [], []
    dialog.theme_grid.chosen.connect(chosen.append)
    dialog.theme_grid.menu_requested.connect(lambda name, pos: requested.append(name))
    dialog.select_theme("dim")
    chosen.clear()

    dialog.theme_grid.cell("dark").customContextMenuRequested.emit(QPoint())

    assert window.window_theme == "dark"
    assert dialog.current_theme_name() == "dark"
    assert chosen == ["dark"]
    assert requested == ["dark"]
    # The active cell again: nothing to apply, the menu still comes.
    dialog.theme_grid.cell("dark").customContextMenuRequested.emit(QPoint())
    assert chosen == ["dark"]
    assert requested == ["dark", "dark"]


def test_the_cell_menu_mirrors_the_buttons(window, dialog, theme_prompts, tmp_path):
    dialog.select_theme("dim")
    assert _menu_entries(dialog) == [
        ("Edit Theme...", True),
        ("Export Theme...", True),
        ("Remove Theme", False),
    ]
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))
    assert _menu_entries(dialog)[2] == ("Remove Theme", True)


def _choose_from_menu(monkeypatch, text):
    from PyQt5.QtWidgets import QMenu

    monkeypatch.setattr(
        QMenu,
        "exec_",
        lambda menu, *_: next(a for a in menu.actions() if a.text() == text),
    )


def test_a_menu_edit_runs_after_the_event_loop_turns(window, dialog, qapp, monkeypatch):
    from daubed.ui import themes

    dialog.select_theme("dim")
    seeds = _run_editor(monkeypatch, name="Ember")
    _choose_from_menu(monkeypatch, "Edit Theme...")
    dialog.theme_grid.cell("dim").customContextMenuRequested.emit(QPoint())
    # Edit rebuilds the grid, so it must not run inside the cell's handler.
    assert seeds == []
    QTest.qWait(0)

    assert seeds[0]["colours"] == themes._DIM_COLOURS
    assert window.window_theme == "user:ember"


def test_a_menu_remove_drops_the_theme_and_its_cell(
    window, dialog, theme_prompts, tmp_path, theme_dir, monkeypatch
):
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))
    theme_prompts.remove.answer = True
    _choose_from_menu(monkeypatch, "Remove Theme")
    dialog.theme_grid.cell("user:blue-fire").customContextMenuRequested.emit(QPoint())
    assert theme_prompts.remove.asked == []
    QTest.qWait(0)

    assert window.window_theme == "system"
    assert dialog.theme_grid.cell("user:blue-fire") is None
    assert list(theme_dir.iterdir()) == []


def test_a_new_theme_taking_an_imported_name_asks_before_replacing_it(
    window, dialog, theme_prompts, tmp_path, theme_dir, monkeypatch
):
    _import(dialog, theme_prompts, _theme_file(tmp_path / "source.json"))
    window.set_window_theme("dim")
    _run_editor(monkeypatch, name="blue fire", edits={"window": "#777777"})

    theme_prompts.replace.answer = False
    dialog.new_theme_button.click()
    # Named as the existing theme is listed, not as the new one was typed.
    assert theme_prompts.replace.asked == [("Blue Fire",)]
    assert theme_store.read(theme_dir / "blue-fire.json").colours["window"] == "#102030"
    assert window.window_theme == "dim"

    theme_prompts.replace.answer = True
    dialog.new_theme_button.click()
    assert [entry.name for entry in theme_dir.iterdir()] == ["blue-fire.json"]
    assert theme_store.read(theme_dir / "blue-fire.json").colours["window"] == "#777777"
    assert window.window_theme == "user:blue-fire"


def test_cancel_in_the_theme_editor_writes_nothing(
    window, dialog, theme_prompts, theme_dir
):
    dialog.new_theme_button.click()

    assert len(theme_prompts.edit.asked) == 1
    assert not theme_dir.exists()
    assert window.window_theme == "system"


def test_removing_a_built_in_is_refused_and_leaves_its_namesake_file(window, theme_dir):
    theme_dir.mkdir()
    namesake = theme_dir / "dim.json"
    namesake.write_text("{}", encoding="utf-8")
    window.set_window_theme("dim")
    with pytest.raises(ValueError):
        window.remove_user_theme()
    assert namesake.exists()


def test_a_theme_whose_file_went_is_gone_once_another_is_imported(
    window, dialog, theme_prompts, tmp_path, theme_dir
):
    _import(dialog, theme_prompts, _theme_file(tmp_path / "a.json"))
    (theme_dir / "blue-fire.json").unlink()
    _import(dialog, theme_prompts, _theme_file(tmp_path / "b.json", name="Other"))
    assert "Blue Fire" not in _combo_labels(dialog)
    assert window.window_theme == "user:other"


def test_the_recent_files_box_shows_and_writes_the_preference(window, dialog):
    from daubed.ui.settings import DEFAULT_RECENT_LIMIT, MAX_RECENT_LIMIT

    assert dialog.recent_limit_box.value() == window._settings.recent_limit
    assert window._settings.recent_limit == DEFAULT_RECENT_LIMIT
    assert dialog.recent_limit_box.maximum() == MAX_RECENT_LIMIT
    dialog.recent_limit_box.setValue(0)
    assert window._settings.recent_limit == 0
