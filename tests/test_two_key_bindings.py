"""Independent shortcut slots, their stored diffs and Qt delivery."""

import json
import re

import pytest
from PyQt5.QtCore import QSettings, Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLineEdit, QMessageBox, QToolButton

from daubed import session_log
from daubed.ui import command_registry as registry
from daubed.ui import settings_dialog, settings_transfer
from daubed.ui.main_window import MainWindow
from daubed.ui.return_claim import claim_return
from daubed.ui.settings import KEY_KEYBINDS, KEY_KEYBINDS_SECONDARY, WindowSettings
from daubed.ui.settings_dialog import SettingsDialog
from daubed.ui.shortcuts_window import ShortcutsDialog, shortcuts_text
from tests.qt_teardown import dispose
from tests.test_macro_keybinds import _save
from tests.test_settings_dialog import _ambiguous_sequences
from tests.test_settings_dialog import sample_png as sample_png


@pytest.fixture
def windows(qapp, tmp_path):
    made = []

    def build(primary=None, secondary=None, *, store=None):
        backend = store or QSettings(str(tmp_path / f"keys-{len(made)}.ini"), QSettings.IniFormat)
        settings = WindowSettings(backend)
        if primary is not None:
            settings.keybinds = primary
        if secondary is not None:
            settings.secondary_keybinds = secondary
        window = MainWindow(settings=settings)
        made.append(window)
        return window, backend

    yield build
    for window in reversed(made):
        if window.document is not None:
            window.document.history.mark_clean()
        window.close()
        dispose(qapp, window)


def _logged() -> list[str]:
    """The real session log's lines, a coalesced `(xN)` line counted N times."""
    lines = []
    for line in session_log.get_log_text().splitlines():
        match = re.search(r" \(x(\d+)\)$", line)
        lines += [line] * (int(match.group(1)) if match else 1)
    return lines


def _activate(window, qapp):
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()


def test_secondary_diffs_do_not_rewrite_old_primary_blob(windows):
    window, backend = windows({"file-open": "Ctrl+E"})
    before = backend.value(KEY_KEYBINDS)
    assert window._keybinds["file-open"] == ("Ctrl+E", "")
    assert window._keybinds["edit-commit"] == ("Return", "Enter")
    assert backend.value(KEY_KEYBINDS_SECONDARY) is None
    window.set_keybind("file-open", 1, "Ctrl+O")
    assert backend.value(KEY_KEYBINDS) == before
    assert json.loads(backend.value(KEY_KEYBINDS_SECONDARY)) == {"file-open": "Ctrl+O"}


def test_cleared_secondary_leaves_no_override(windows):
    window, backend = windows()
    window.set_keybind("file-open", 1, "F9")
    window.set_keybind("file-open", 1, "")
    assert json.loads(backend.value(KEY_KEYBINDS_SECONDARY)) == {}


def test_both_writers_keep_primary_blob_string_only(windows):
    window, backend = windows()
    window.set_keybind("file-open", 0, "F9")
    window.set_keybinds("file-save", ("F10", "F11"))
    assert json.loads(backend.value(KEY_KEYBINDS)) == {"file-open": "F9", "file-save": "F10"}
    assert all(isinstance(value, str) for value in json.loads(backend.value(KEY_KEYBINDS)).values())


@pytest.mark.parametrize("reset", ["row", "all"])
def test_suppressed_storage_survives_other_slot_edit_but_not_reset(windows, monkeypatch, reset):
    window, backend = windows({"file-open": "Ctrl+O"}, {"file-new": "Ctrl+O"})
    assert window._keybinds["file-new"][1] == ""
    dialog = SettingsDialog(window)
    try:
        dialog._keybind_edits["file-new"][0].setKeySequence(QKeySequence("F9"))
        assert json.loads(backend.value(KEY_KEYBINDS_SECONDARY)) == {"file-new": "Ctrl+O"}
        monkeypatch.setattr(settings_dialog, "confirm_bulk_reset", lambda *a: True)
        if reset == "row":
            dialog._reset_keybind("file-new")
        else:
            dialog.reset_all_keybinds()
        assert "file-new" not in json.loads(backend.value(KEY_KEYBINDS))
        assert "file-new" not in json.loads(backend.value(KEY_KEYBINDS_SECONDARY))
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize("kind", ["macro", "script", "addon"])
def test_dynamic_stored_slots_displace_defaults_not_overrides(
    windows, macro_dir, script_dir, monkeypatch, kind
):
    cid = f"{kind}-run-example" if kind != "addon" else "addon-example"
    if kind == "macro":
        _save(macro_dir, "example", "Example")
    elif kind == "script":
        script_dir.mkdir()
        (script_dir / "example.py").write_text("pass\n")
    window, _ = windows({cid: "["}, {cid: "F10"})
    if kind == "addon":
        window.add_addon_menu_action("test", "example", "Example", "Test", lambda: None)
    assert window._keybinds[cid] == ("[", "F10")
    assert window._keybinds["tool-size-decrease"] == ("", "")
    assert window._actions["tool-size-decrease"].shortcuts() == []
    assert sum("Decrease Tool Size" in text and "left off" in text for text in _logged()) == 1
    other, _ = windows({"file-open": "F9", cid: "F9"}, {cid: "F10"})
    if kind == "addon":
        other.add_addon_menu_action("test", "example", "Example", "Test", lambda: None)
    assert other._keybinds[cid] == ("", "F10")
    assert other._actions["file-open"].shortcuts() == [QKeySequence("F9")]
    assert sum('was left without its key F9' in text for text in _logged()) == 1


# Controls: `_report_key_suppression` or `_report_row_key_clash` naming the
# command by `label` logs bare "Horizontal": red.
def test_a_startup_key_notice_names_a_tiling_mode_with_its_submenu(windows, macro_dir):
    """Pixel Grid comes first in the table, so its stored F9 stands."""
    windows({"view-grid": "F9", "view-tile-h": "F9"})
    assert sum(
        "Tiling: Horizontal: primary key F9 was left off: Pixel Grid already uses it" in text
        for text in _logged()
    ) == 1
    _save(macro_dir, "example", "Example")
    windows({"view-tile-v": "F11", "macro-run-example": "F11"})
    assert sum(
        "was left without its key F11: Tiling: Vertical already uses it" in text
        for text in _logged()
    ) == 1


@pytest.mark.parametrize("key", ["H", "Z"])
def test_a_saved_h_or_z_raises_no_notice_about_the_hidden_view_tools(
    windows, macro_dir, key
):
    """Pan and Zoom ship unbound: with default keys, a saved macro on `H` or
    `Z` drew a startup notice naming a tool hidden by default."""
    _save(macro_dir, "example", "Example")
    window, _ = windows({"macro-run-example": key})
    assert window._keybinds["macro-run-example"][0] == key
    # Queued for the status bar until the window is first shown.
    assert window._key_suppression_notices == []
    assert window._displaced_defaults == {}


@pytest.mark.parametrize("kind", ["menu", "macro"])
def test_either_key_triggers_exactly_once(windows, qapp, sample_png, macro_dir, kind):
    if kind == "macro":
        _save(macro_dir, "example", "Example")
    window, _ = windows()
    window.load_path(sample_png)
    cid = "view-grid" if kind == "menu" else "macro-run-example"
    window.set_keybinds(cid, ("F9", "F10"))
    seen = []
    window._actions[cid].triggered.connect(lambda: seen.append(True))
    _activate(window, qapp)
    QTest.keyClick(window.canvas, Qt.Key_F9)
    assert len(seen) == 1
    QTest.keyClick(window.canvas, Qt.Key_F10)
    assert len(seen) == 2


def test_secondary_restart_reaches_action_and_editor(windows):
    first, backend = windows()
    first.set_keybind("file-open", 1, "F10")
    second, _ = windows(store=backend)
    assert second._keybinds["file-open"] == ("Ctrl+O", "F10")
    assert second._actions["file-open"].shortcuts() == [QKeySequence("Ctrl+O"), QKeySequence("F10")]
    dialog = SettingsDialog(second)
    try:
        assert dialog._keybind_edits["file-open"][1].keySequence() == QKeySequence("F10")
    finally:
        dialog.deleteLater()


def test_editor_conflicts_name_primary_secondary_and_self(windows, monkeypatch):
    window, _ = windows()
    window.set_keybind("file-save", 1, "F10")
    dialog = SettingsDialog(window)
    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: seen.append(text))
    try:
        secondary = dialog._keybind_edits["file-open"][1]
        secondary.setKeySequence(QKeySequence("Ctrl+S"))
        assert "primary key for Save" in seen[-1]
        secondary.setKeySequence(QKeySequence("Ctrl+O"))
        assert "this command's primary key" in seen[-1]
        secondary.setKeySequence(QKeySequence("F10"))
        assert "secondary key for Save" in seen[-1]
        assert window._keybinds["file-open"] == ("Ctrl+O", "")
        assert secondary.keySequence().isEmpty()
        dialog._keybind_edits["tool-select"][1].setKeySequence(QKeySequence("S"))
        assert "this command's primary key" in seen[-1]
        dialog._keybind_edits["tool-select"][0].setKeySequence(QKeySequence("N"))
        dialog._keybind_edits["tool-select"][1].setKeySequence(QKeySequence("S"))
        assert window._keybinds["tool-select"] == ("N", "S")
    finally:
        dialog.deleteLater()


def test_clear_buttons_keep_other_slot_and_default_resets_atomically(windows, monkeypatch):
    window, _ = windows()
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    window.set_keybinds("file-open", ("F9", "Ctrl+O"))
    dialog = SettingsDialog(window)
    try:
        primary, secondary = dialog._keybind_edits["file-open"]
        grid = primary.parentWidget().layout()
        row = grid.getItemPosition(grid.indexOf(primary))[0]
        clear_primary = grid.itemAtPosition(row, 2).widget()
        clear_secondary = grid.itemAtPosition(row, 4).widget()
        assert isinstance(clear_primary, QToolButton)
        assert clear_primary.accessibleName() == "Clear primary key"
        assert clear_secondary.accessibleName() == "Clear secondary key"
        clear_primary.click()
        assert window.keybinds_for("file-open") == ("Ctrl+O",)
        primary.setKeySequence(QKeySequence("F9"))
        clear_secondary.click()
        assert window.keybinds_for("file-open") == ("F9",)
        secondary.setKeySequence(QKeySequence("Ctrl+O"))
        dialog._reset_keybind("file-open")
        assert window._keybinds["file-open"] == ("Ctrl+O", "")
        assert primary.keySequence() == QKeySequence("Ctrl+O")
        assert secondary.keySequence().isEmpty()
        assert grid.itemAtPosition(row, 5).widget().toolTip() == "Default: Ctrl+O"
    finally:
        dialog.deleteLater()


def test_both_family_keys_cycle_and_unshared_secondary_selects(windows, qapp, sample_png):
    window, _ = windows()
    window.load_path(sample_png)
    _activate(window, qapp)
    for group, primary, secondary in ((registry.CYCLE_GROUPS[0], "S", "Shift+S"),
                                      (registry.CYCLE_GROUPS[1], "M", "Shift+M")):
        for cid in group:
            window.set_keybinds(cid, (primary, secondary))
        assert _ambiguous_sequences(window) == []
        for modifiers in (Qt.NoModifier, Qt.ShiftModifier):
            window.select_tool("pencil")
            for cid in group:
                QTest.keyClick(window.canvas, Qt.Key_S if primary == "S" else Qt.Key_M, modifiers)
                assert window.canvas.tool.name == cid.removeprefix("tool-")
    window.set_keybind("tool-lasso", 1, "F9")
    window.select_tool("pencil")
    QTest.keyClick(window.canvas, Qt.Key_F9)
    assert window.canvas.tool.name == "lasso"
    assert _ambiguous_sequences(window) == []


def test_a_four_member_group_can_hold_four_cycle_classes(windows):
    window, _ = windows()
    for cid, pair in zip(registry.CYCLE_GROUPS[0],
                         (("S", "N"), ("S", "J"), ("Q", "N"), ("Q", "J"))):
        window.set_keybinds(cid, pair)
    assert [key.toString() for action in window._cycle_actions[0]
            for key in action.shortcuts()] == ["S", "N", "J", "Q"]
    assert _ambiguous_sequences(window) == []


def test_load_override_suppresses_default_once_without_storing_it(windows, monkeypatch, qapp):
    window, backend = windows({"view-grid": "Ctrl+O"})
    _activate(window, qapp)
    assert window._keybinds["file-open"] == ("", "")
    assert window._actions["view-grid"].shortcuts() == [QKeySequence("Ctrl+O")]
    assert window._actions["file-open"].shortcuts() == []
    assert _ambiguous_sequences(window) == []
    assert json.loads(backend.value(KEY_KEYBINDS)) == {"view-grid": "Ctrl+O"}
    assert sum("Open..." in text and "left off" in text for text in _logged()) == 1
    assert "left off" in window.status_message


def test_reset_all_cancel_and_accept_cover_both_slots_and_absent_rows(windows, monkeypatch):
    window, _ = windows({"absent": "F11"}, {"absent": "F12"})
    window.set_keybinds("file-open", ("F9", "F10"))
    window.set_wheel_binding("plain", "zoom")
    dialog = SettingsDialog(window)
    try:
        before = (dict(window._keybinds), window._settings.keybinds,
                  window._settings.secondary_keybinds, window.wheel_bindings,
                  {cid: tuple(edit.keySequence().toString() for edit in edits)
                   for cid, edits in dialog._keybind_edits.items()})
        monkeypatch.setattr(settings_dialog, "confirm_bulk_reset", lambda *a: False)
        dialog.reset_all_keybinds()
        after = (dict(window._keybinds), window._settings.keybinds,
                 window._settings.secondary_keybinds, window.wheel_bindings,
                 {cid: tuple(edit.keySequence().toString() for edit in edits)
                  for cid, edits in dialog._keybind_edits.items()})
        assert after == before
        monkeypatch.setattr(settings_dialog, "confirm_bulk_reset", lambda *a: True)
        dialog.reset_all_keybinds()
        assert window._keybinds == registry.defaults()
        assert window._settings.keybinds == {"absent": "F11"}
        assert window._settings.secondary_keybinds == {"absent": "F12"}
        assert window.wheel_bindings == settings_dialog.DEFAULT_WHEEL_BINDINGS
        for cid, edits in dialog._keybind_edits.items():
            assert tuple(edit.keySequence().toString() for edit in edits) == tuple(
                QKeySequence(key).toString() for key in registry.default_for(cid)
            )
    finally:
        dialog.deleteLater()


def test_shortcuts_text_filter_and_cycle_hint_name_each_sequence(qapp):
    table = registry.defaults()
    table["edit-undo"] = ("Ctrl+Z", "Ctrl+Y")
    table["tool-select"] = ("S", "Shift+S")
    text = shortcuts_text(registry.shortcut_rows(table))
    assert "Undo: Ctrl+Z or Ctrl+Y" in text
    assert "Ctrl+Z, Ctrl+Y" not in text
    select = next(line for line in text.splitlines() if line.startswith("Select Tool"))
    assert "S cycles with" in select and "Shift+S cycles with" not in select
    dialog = ShortcutsDialog(None, table)
    try:
        dialog._filter_edit.setText("Ctrl+Y")
        visible = [item for i in range(dialog._tree.topLevelItemCount())
                   for item in [dialog._tree.topLevelItem(i)]
                   for item in [item.child(j) for j in range(item.childCount())]
                   if not item.isHidden()]
        assert [(item.text(0), item.text(1)) for item in visible] == [("Undo", "Ctrl+Z or Ctrl+Y")]
    finally:
        dialog.deleteLater()


def test_keypad_enter_commits_live_tool_but_entry_field_claims_it(windows, qapp, sample_png):
    window, _ = windows()
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    _activate(window, qapp)
    assert window.canvas.tool_is_live
    field = claim_return(QLineEdit(window))
    field.show()
    field.setFocus()
    QTest.keyClick(field, Qt.Key_Enter, Qt.KeypadModifier)
    assert window.canvas.tool_is_live
    window.canvas.setFocus()
    QTest.keyClick(window.canvas, Qt.Key_Enter, Qt.KeypadModifier)
    assert not window.canvas.tool_is_live


@pytest.mark.parametrize("enabled", [True, False])
def test_palette_grid_return_and_keypad_enter_have_parity(
    windows, qapp, sample_png, enabled, monkeypatch
):
    window, _ = windows()
    seen = []
    monkeypatch.setattr(window, "_ask_for_colour", lambda *args: seen.append(True))
    window.load_path(sample_png)
    _activate(window, qapp)
    for key, modifiers in ((Qt.Key_Return, Qt.NoModifier), (Qt.Key_Enter, Qt.KeypadModifier)):
        window.select_all() if enabled else window.deselect()
        grid = window.palette_panel.strip
        grid.setFocus()
        QTest.keyClick(grid, key, modifiers)
        assert window.document.selection is None
    assert len(seen) == (0 if enabled else 2)


def test_commit_primary_enter_silently_suppresses_its_duplicate_default(windows, monkeypatch):
    window, _ = windows({"edit-commit": "Enter"})
    assert window._keybinds["edit-commit"] == ("Enter", "")
    assert not any("left off" in text for text in _logged())


@pytest.mark.parametrize("route", ["macro", "override", "self"])
def test_a_displaced_default_comes_back_live_once_its_key_is_free(
    windows, macro_dir, monkeypatch, route
):
    """Named control: without the re-admission, the default stays dead for
    the rest of the session once whatever displaced it lets go of the key."""
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail("refused"))
    if route == "macro":
        _save(macro_dir, "example", "Example")
        stored, (cid, slot, key) = {"macro-run-example": "Enter"}, ("edit-commit", 1, "Enter")
    elif route == "override":
        stored, (cid, slot, key) = {"view-grid": "Ctrl+O"}, ("file-open", 0, "Ctrl+O")
    else:
        stored, (cid, slot, key) = {"edit-commit": "Enter"}, ("edit-commit", 1, "Enter")
    window, backend = windows(stored)
    assert window._keybinds[cid][slot] == ""
    window.reload_macros()
    assert window._keybinds[cid][slot] == "", "nothing freed the key yet"
    dialog = SettingsDialog(window)
    window._settings_dialog = dialog
    try:
        if route == "macro":
            assert window.delete_macro("example")
        elif route == "override":
            dialog._keybind_edits["view-grid"][0].setKeySequence(QKeySequence("F9"))
            assert window._keybinds["view-grid"][0] == "F9"
        else:
            window.set_keybind("edit-commit", 0, "Return")
        assert window._keybinds[cid][slot] == key
        assert QKeySequence(key) in window._actions[cid].shortcuts()
        assert _ambiguous_sequences(window) == []
        prop = KEY_KEYBINDS if slot == 0 else KEY_KEYBINDS_SECONDARY
        assert cid not in json.loads(backend.value(prop) or "{}")
        assert sum("is back" in text and key in text for text in _logged()) == 1
        assert dialog._keybind_edits[cid][slot].keySequence() == QKeySequence(key)
    finally:
        window._settings_dialog = None
        dialog.close()
        dialog.deleteLater()


def test_a_whole_default_cycle_class_comes_back_when_its_macro_is_deleted(
    windows, macro_dir, monkeypatch
):
    _save(macro_dir, "example", "Example")
    window, _ = windows({"macro-run-example": "S"})
    group = registry.CYCLE_GROUPS[0]
    assert all(window._keybinds[cid][0] == "" for cid in group)
    assert window.delete_macro("example")
    assert [window._keybinds[cid][0] for cid in group] == ["S"] * len(group)
    assert any(QKeySequence("S") in action.shortcuts() for action in window._cycle_actions[0])
    assert _ambiguous_sequences(window) == []
    assert sum("is back" in text for text in _logged()) == len(group)


def test_a_key_edit_to_a_default_its_row_already_holds_drops_the_default_live(windows):
    """The window half of an import setting Commit's primary to `Enter`: the
    live row ends as startup would leave it, the default stored nowhere."""
    window, backend = windows()
    window.set_keybind("edit-commit", 0, "Enter")
    assert window._keybinds["edit-commit"] == ("Enter", "")
    assert window._actions["edit-commit"].shortcuts() == [QKeySequence("Enter")]
    assert json.loads(backend.value(KEY_KEYBINDS)) == {"edit-commit": "Enter"}
    assert backend.value(KEY_KEYBINDS_SECONDARY) is None
    window.set_keybind("edit-commit", 0, "Return")
    assert window._keybinds["edit-commit"] == ("Return", "Enter")


def test_key_edits_have_headers_accessible_names_and_minimum_readable_width(windows):
    window, _ = windows()
    dialog = SettingsDialog(window)
    try:
        for cid, edits in dialog._keybind_edits.items():
            for slot, edit in enumerate(edits):
                minimum = edit.fontMetrics().horizontalAdvance("Ctrl+Shift+Tab") + 16
                assert edit.minimumWidth() >= minimum
                assert edit.accessibleName() == (
                    f"{registry.by_id()[cid].listed_label} {('primary', 'secondary')[slot]} key"
                )
        primary = dialog._keybind_edits["file-open"][0]
        grid = primary.parentWidget().layout()
        assert grid.columnStretch(1) == grid.columnStretch(3) == 1
        labels = [getattr(grid.itemAt(i).widget(), "text", lambda: "")()
                  for i in range(grid.count())]
        assert "Primary" in labels and "Secondary" in labels
    finally:
        dialog.deleteLater()


def test_transfer_round_trips_both_slots_and_keeps_absent_secondary(windows, tmp_path):
    source, _ = windows()
    source.set_keybinds("edit-undo", ("F9", "F10"))
    source._settings.secondary_keybinds = {"edit-undo": "F10", "absent": "F12"}
    path = tmp_path / "two-keys.json"
    settings_transfer.write_export(path, settings_transfer.export_document(source._settings))
    target, _ = windows()
    plan = settings_transfer.plan_import(target._settings, settings_transfer.read(path))
    settings_transfer.write_store_only(target._settings, plan)
    for change in plan.changes:
        settings_transfer.apply_change(target, change)
    assert target._keybinds["edit-undo"] == ("F9", "F10")
    assert target._settings.secondary_keybinds == {"edit-undo": "F10", "absent": "F12"}


def test_transfer_of_commit_primary_enter_lands_in_the_window_as_startup_has_it(
    windows, tmp_path
):
    source, _ = windows({"edit-commit": "Enter"})
    path = tmp_path / "commit-enter.json"
    settings_transfer.write_export(path, settings_transfer.export_document(source._settings))
    target, _ = windows()
    plan = settings_transfer.plan_import(target._settings, settings_transfer.read(path))
    assert plan.sections[settings_transfer.BINDINGS].notes == ()
    settings_transfer.write_store_only(target._settings, plan)
    for change in plan.changes:
        settings_transfer.apply_change(target, change)
    assert target._keybinds["edit-commit"] == source._keybinds["edit-commit"] == ("Enter", "")
    assert target._settings.keybinds == {"edit-commit": "Enter"}
    assert target._settings.secondary_keybinds == {}
    assert _ambiguous_sequences(target) == []


@pytest.mark.parametrize("primary,secondary,holder_slot", [
    ({"file-new": "F9"}, {"file-open": "F9"}, "secondary"),
    ({}, {"file-new": "Ctrl+O"}, "primary"),
])
def test_transfer_checks_clashes_across_slots(windows, tmp_path, primary, secondary, holder_slot):
    source, _ = windows(primary, secondary)
    path = tmp_path / "clashing-keys.json"
    settings_transfer.write_export(path, settings_transfer.export_document(source._settings))
    target, _ = windows()
    plan = settings_transfer.plan_import(target._settings, settings_transfer.read(path))
    notes = plan.sections[settings_transfer.BINDINGS].notes
    assert any(holder_slot in note and "Open..." in note for note in notes)
    settings_transfer.apply_to_store(target._settings, plan)
    table, suppressed = registry.resolve(
        target._settings.keybinds, target._settings.secondary_keybinds
    )
    assert not suppressed
    assert not registry.conflicts_with("file-new", table["file-new"], table)


@pytest.mark.parametrize("overridden_member", [False, True])
def test_dynamic_key_displaces_entire_default_cycle_or_none(windows, macro_dir, overridden_member):
    _save(macro_dir, "example", "Example")
    primary = {"macro-run-example": "S"}
    if overridden_member:
        primary["tool-lasso"] = "S"
    window, _ = windows(primary, {"tool-select": "F10"})
    assert window._keybinds["macro-run-example"][0] == ("" if overridden_member else "S")
    for cid in registry.CYCLE_GROUPS[0]:
        assert window._keybinds[cid][0] == ("S" if overridden_member else "")
    assert window._tool_actions["select"].shortcuts() == [QKeySequence("F10")]
    assert _ambiguous_sequences(window) == []


@pytest.mark.parametrize("operation_name", ["curves", "gradient_map"])
def test_both_undo_and_redo_keys_reach_operation_fields(windows, qapp, operation_name):
    from ops_fixtures import rgba_doc

    from daubed.ops.curves import CurvesOperation
    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ui.operation_dialog import OperationDialog

    window, _ = windows()
    window.set_keybinds("edit-undo", ("F9", "F10"))
    window.set_keybinds("edit-redo", ("F11", "F12"))
    operation = CurvesOperation() if operation_name == "curves" else GradientMapOperation()
    dialog = OperationDialog(operation, rgba_doc(), window)
    name = "curve" if operation_name == "curves" else "gradient"
    field = dialog._resettable[name][1]
    before = field.value()
    after = ({**before, "mode": "hsv"} if operation_name == "curves"
             else ((0, (0, 0, 0)), (128, (255, 0, 0)), (255, (255, 255, 255))))
    dialog.show()
    QApplication.setActiveWindow(dialog)
    QTest.qWaitForWindowExposed(dialog)
    try:
        for undo, redo in ((Qt.Key_F9, Qt.Key_F11), (Qt.Key_F10, Qt.Key_F12)):
            field.show_value_undoably(after)
            QTest.keyClick(dialog, undo)
            assert field.value() == before
            QTest.keyClick(dialog, redo)
            assert field.value() == after
            field.undo()
        assert "F9" in field._undo_button.toolTip()
        assert "F10" not in field._undo_button.toolTip()
    finally:
        dialog.close()
        dialog.deleteLater()
