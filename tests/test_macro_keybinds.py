"""A key per saved macro: its registry row, its action, and how the binding
survives a menu reopen, a restart, a rename, a delete and a clash."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtGui import QFontMetrics, QKeySequence
from PyQt5.QtWidgets import QLabel

from daubed import macro_store
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.io import png_doc
from daubed.ops.macro import Macro, MacroStep
from daubed.ui import command_registry

FLIP = "macro-run-flip"


def _save(macro_dir, name, title, *steps) -> Macro:
    steps = steps or (("invert", {}),)
    macro = Macro(name, title, tuple(MacroStep(op, dict(values)) for op, values in steps))
    macro_store.save(macro, macro_dir)
    return macro


def _png(tmp_path):
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(6, dtype=np.uint8) * 30
    pixels[:, :, 2] = 200
    pixels[:, :, 3] = 255
    path = tmp_path / "a.png"
    png_doc.save(
        Document(size=Size(6, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]),
        path,
    )
    return path


def _pixels(document) -> bytes:
    return b"".join(layer.pixels.tobytes() for layer in document.layers)


def _stored(settings) -> dict:
    return settings.keybinds


@pytest.fixture
def ini(tmp_path):
    return tmp_path / "daubED.ini"


@pytest.fixture
def open_window(qapp, ini):
    """Builds `MainWindow`s over one settings file, as successive launches
    would, and disposes of every one it built."""
    from PyQt5.QtCore import QSettings

    from daubed.ui.main_window import MainWindow
    from daubed.ui.settings import WindowSettings
    from tests.qt_teardown import dispose

    built = []

    def build(stored: dict | None = None):
        settings = WindowSettings(QSettings(str(ini), QSettings.IniFormat))
        if stored is not None:
            settings.keybinds = stored
        window = MainWindow(settings=settings)
        built.append(window)
        return window, settings

    yield build
    for window in built:
        window.close()
        dispose(qapp, window)


# Control: reverted by removing the join into `_actions` in `reload_macros`;
# this goes red.
def test_a_saved_macro_has_an_unbound_row_with_its_action_behind_it(window, macro_dir):
    _save(macro_dir, "flip", "Flip twice")
    window.reload_macros()

    command = command_registry.by_id()[FLIP]
    assert (command.label, command.default) == ("Flip twice", "")
    assert command_registry.section_of(FLIP) == "Macros"
    assert window._actions[FLIP] is window._macro_row_actions["flip"]
    for command in command_registry.commands():
        assert command.id in window._actions, f"{command.id} has no action"


def test_the_placeholder_row_has_no_command(window):
    assert "" in window._macro_row_actions
    assert not any(cid.startswith("macro-run-") for cid in window._actions)
    assert not any(c.id.startswith("macro-run-") for c in command_registry.commands())


def test_reopening_the_menu_keeps_the_same_action_and_its_binding(window, macro_dir):
    _save(macro_dir, "flip", "Flip")
    window.reload_macros()
    action = window._macro_row_actions["flip"]
    window.set_keybind(FLIP, 0, "F9")

    window.reload_macros()

    assert window._macro_row_actions["flip"] is action
    assert window._actions[FLIP] is action
    assert action.shortcut() == QKeySequence("F9")


def test_a_bound_key_runs_the_macro_as_one_undo_entry(window, tmp_path, macro_dir):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    _save(macro_dir, "flip", "Flip", ("invert", {}), ("brightness_contrast", {"brightness": 30}))
    window.reload_macros()
    window.load_path(_png(tmp_path))
    window.set_keybind(FLIP, 0, "F9")
    assert window._macro_row_actions["flip"].shortcut() == QKeySequence("F9")
    before = _pixels(window.document)
    items = len(window.document.history.undo_items())
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_F9)

    assert _pixels(window.document) != before
    assert len(window.document.history.undo_items()) == items + 1
    assert window.document.history.undo_description == 'Macro "Flip"'


def test_a_binding_survives_a_restart(open_window, macro_dir):
    _save(macro_dir, "flip", "Flip")
    first, settings = open_window()
    first.set_keybind(FLIP, 0, "F9")
    settings.flush()
    assert _stored(settings) == {FLIP: "F9"}

    second, _ = open_window()

    assert second._keybinds[FLIP] == ("F9", "")
    assert second._macro_row_actions["flip"].shortcut() == QKeySequence("F9")


def test_a_rename_keeps_the_binding_and_the_row_takes_the_new_title(open_window, macro_dir):
    _save(macro_dir, "flip", "Flip")
    window, settings = open_window()
    window.set_keybind(FLIP, 0, "F9")

    assert window.rename_macro("flip", "Mirror & Flip")

    assert command_registry.by_id()[FLIP].label == "Mirror & Flip"
    assert window._macro_row_actions["flip"].text() == "Mirror && Flip"
    assert window._macro_row_actions["flip"].shortcut() == QKeySequence("F9")
    assert _stored(settings) == {FLIP: "F9"}


# Control: reverted by removing the stored-override drop from `delete_macro`;
# this goes red.
def test_an_in_app_delete_drops_the_key_so_a_same_stem_macro_starts_unbound(
    open_window, macro_dir
):
    _save(macro_dir, "flip", "Flip")
    window, settings = open_window()
    window.set_keybind(FLIP, 0, "F9")
    window.set_keybind(FLIP, 1, "F10")

    assert window.delete_macro("flip")
    assert FLIP not in _stored(settings)
    assert FLIP not in settings.secondary_keybinds
    assert FLIP not in window._actions
    assert FLIP not in command_registry.by_id()

    _save(macro_dir, "flip", "Flip again")
    window.reload_macros()

    assert window._keybinds[FLIP] == ("", "")
    assert window._macro_row_actions["flip"].shortcut().isEmpty()


def test_a_file_removed_outside_keeps_its_stored_key_until_it_returns(open_window, macro_dir):
    macro = _save(macro_dir, "flip", "Flip")
    window, settings = open_window()
    window.set_keybind(FLIP, 0, "F9")

    (macro_dir / "flip.json").unlink()
    window.reload_macros()

    assert FLIP not in window._keybinds
    assert FLIP not in window._actions
    assert FLIP not in command_registry.by_id()
    assert _stored(settings) == {FLIP: "F9"}

    macro_store.save(macro, macro_dir)
    window.reload_macros()

    assert window._macro_row_actions["flip"].shortcut() == QKeySequence("F9")


# Control: reverted by removing the clash check in `_merge_macro_keybinds`;
# this goes red.
def test_a_stored_macro_key_that_clashes_is_left_off_stored_and_reported_once(
    open_window, macro_dir
):
    _save(macro_dir, "flip", "Flip")

    window, settings = open_window({FLIP: "Ctrl+S", "file-save": "Ctrl+S"})

    assert window._keybinds[FLIP] == ("", "")
    assert window._macro_row_actions["flip"].shortcut().isEmpty()
    assert window._actions["file-save"].shortcut() == QKeySequence("Ctrl+S")
    assert _stored(settings) == {FLIP: "Ctrl+S", "file-save": "Ctrl+S"}
    assert window.status_message == (
        'Macro "Flip" was left without its key Ctrl+S: Save already uses it'
    )

    window._show_status_message("Something else")
    window.reload_macros()
    assert window.status_message == "Something else"


# Control: reverted by dropping the `set_macro_rows(())` reset before
# `resolve`; the first window's row keeps the stored key in the second
# window's table, its clash check is skipped and this goes red.
def test_a_second_window_still_checks_a_stored_macro_key_for_a_clash(open_window, macro_dir):
    _save(macro_dir, "flip", "Flip")
    open_window()

    second, _settings = open_window({FLIP: "Ctrl+S", "file-save": "Ctrl+S"})

    assert second._keybinds[FLIP] == ("", "")
    assert second._macro_row_actions["flip"].shortcut().isEmpty()


def test_the_live_table_refuses_a_menu_key_for_a_macro_naming_its_holder(window, macro_dir):
    _save(macro_dir, "flip", "Flip")
    window.reload_macros()
    assert command_registry.conflicts_with(FLIP, ("Ctrl+S", ""), window._keybinds) == (
        "file-save", 0
    )


# The two views of the table: Preferences, built once and kept, and the
# Shortcuts window.


def _preferences(window):
    window.show_preferences()
    return window._settings_dialog


def _macro_labels(dialog) -> dict[str, str]:
    return {
        cid: label.text()
        for cid, label in dialog._keybind_labels.items()
        if cid.startswith("macro-run-")
    }


# Control: reverted by removing the `rebuild_keybinds_tab` call from
# `reload_macros`; this goes red.
def test_open_preferences_gain_the_row_of_a_macro_recorded_meanwhile(
    window, tmp_path, macro_title_prompt
):
    dialog = _preferences(window)
    assert _macro_labels(dialog) == {}
    window.load_path(_png(tmp_path))
    record = window._actions["macro-record"]
    record.trigger()
    window._apply_operation("invert", {})
    macro_title_prompt.answer = "Flip it"
    record.trigger()

    assert _macro_labels(dialog) == {"macro-run-flip-it": "Flip it"}
    dialog._keybind_edits["macro-run-flip-it"][0].setKeySequence(QKeySequence("F9"))
    assert window._macro_row_actions["flip-it"].shortcut() == QKeySequence("F9")


def test_open_preferences_follow_a_rename_and_a_delete(window, macro_dir):
    """A deleted macro's stale row would break the next edit anywhere on the
    tab: the cycle hints look every row's label up in the registry."""
    _save(macro_dir, "flip", "Flip")
    window.reload_macros()
    dialog = _preferences(window)
    assert _macro_labels(dialog) == {FLIP: "Flip"}

    window.rename_macro("flip", "Mirror")
    assert _macro_labels(dialog) == {FLIP: "Mirror"}

    window.delete_macro("flip")
    assert _macro_labels(dialog) == {}
    assert FLIP not in dialog._keybind_edits
    dialog._keybind_edits["file-open"][0].setKeySequence(QKeySequence("Ctrl+Shift+O"))
    assert window._actions["file-open"].shortcut() == QKeySequence("Ctrl+Shift+O")


def test_the_editor_refuses_a_menu_key_for_a_macro_and_names_the_holder(
    window, macro_dir, monkeypatch
):
    from PyQt5.QtWidgets import QMessageBox

    seen = []
    monkeypatch.setattr(
        QMessageBox, "warning", staticmethod(lambda _p, _t, text, *a, **k: seen.append(text))
    )
    _save(macro_dir, "flip", "Flip")
    window.reload_macros()
    dialog = _preferences(window)

    dialog._keybind_edits[FLIP][0].setKeySequence(QKeySequence("Ctrl+S"))

    assert len(seen) == 1 and "Save" in seen[0]
    assert window._keybinds[FLIP] == ("", "")
    assert window._macro_row_actions["flip"].shortcut().isEmpty()
    assert window._actions["file-save"].shortcut() == QKeySequence("Ctrl+S")


# Control: reverted by rebuilding whether or not the rows changed; this goes red.
def test_a_menu_reopen_that_changes_nothing_leaves_the_tab_alone(window, macro_dir):
    _save(macro_dir, "flip", "Flip")
    window.reload_macros()
    dialog = _preferences(window)
    tab = dialog._keybinds_tab

    window.reload_macros()

    assert dialog._keybinds_tab is tab


def test_a_rebuild_keeps_the_page_shown_and_the_scroll_position(window, qapp, macro_dir):
    from PyQt5.QtWidgets import QApplication

    dialog = _preferences(window)
    keybinds = dialog.tabs.indexOf(dialog._keybinds_tab)
    dialog.tabs.setCurrentIndex(keybinds)
    QApplication.processEvents()
    bar = dialog.keybind_scroll.verticalScrollBar()
    assert bar.maximum() > 200
    bar.setValue(200)

    _save(macro_dir, "flip", "Flip")
    window.reload_macros()
    QApplication.processEvents()

    assert dialog.tabs.currentIndex() == keybinds
    assert dialog.tabs.indexOf(dialog._keybinds_tab) == keybinds
    assert dialog.keybind_scroll.verticalScrollBar().value() == 200


def _laid_out_width(label) -> tuple[int, int]:
    """The width a label asks for, beside the width of its text drawn literally.

    A render fact rather than `textFormat()`, which would only echo the setter:
    `<b>x</b>` taken as markup lays out as one bold "x", far narrower than
    the eight characters it is when shown as typed.
    """
    return label.sizeHint().width(), QFontMetrics(label.font()).horizontalAdvance(label.text())


# Control: reverted by deleting both `setTextFormat(Qt.PlainText)` calls in
# `settings_dialog`; the `<b>x</b>` case goes red. The `a < b` case stays green
# under that revert, since Qt's rich-text guess does not fire on it.
@pytest.mark.parametrize("stem, title", [("bold", "<b>x</b>"), ("less", "a < b")])
def test_a_macro_title_that_looks_like_markup_reads_as_typed(window, macro_dir, stem, title):
    _save(macro_dir, stem, title)
    window.reload_macros()
    label = _preferences(window)._keybind_labels[command_registry.macro_command_id(stem)]

    assert label.text() == title
    wanted, literal = _laid_out_width(label)
    assert wanted >= literal


# Guard: pins that the section headers stay markup, so a fix scoped to the
# rows cannot widen to them. It cannot go red on the rows' revert.
def test_the_macros_section_header_is_still_bold(window, macro_dir):
    _save(macro_dir, "bold", "<b>x</b>")
    window.reload_macros()
    dialog = _preferences(window)
    (header,) = [
        label
        for label in dialog._keybinds_tab.findChildren(QLabel)
        if label.text() == "<b>Macros</b>"
    ]

    wanted, literal = _laid_out_width(header)
    assert wanted < literal


def test_the_shortcuts_window_follows_a_new_macro(window, macro_dir):
    window.show_shortcuts()
    tree = window._shortcuts_dialog._tree

    _save(macro_dir, "flip", "Flip")
    window.reload_macros()

    rows = [
        tree.topLevelItem(i).child(j).text(0)
        for i in range(tree.topLevelItemCount())
        for j in range(tree.topLevelItem(i).childCount())
    ]
    assert "Flip" in rows
    window._shortcuts_dialog.close()


def test_a_stored_blob_is_written_pruned(open_window, macro_dir):
    _save(macro_dir, "flip", "Flip")
    window, settings = open_window()
    window.set_keybind(FLIP, 0, "F9")
    window.set_keybind(FLIP, 0, "")
    assert _stored(settings) == {}
