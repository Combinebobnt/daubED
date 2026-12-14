"""The macro manager's selected-image target and dispatch contract."""

import pytest

from daubed import macro_store
from daubed.ops.macro import Macro, MacroStep
from daubed.ui import prompts
from daubed.ui.macro_dialog import MacroDialog
from daubed.ui.main_window import (
    MACRO_SCOPE_ACTIVE,
    MACRO_SCOPE_ALL,
    MACRO_SCOPE_GROUP,
    MACRO_SCOPE_SELECTED,
    STOP_RECORDING_FIRST,
)


@pytest.fixture
def manager(window, macro_dir, qapp):
    macro_store.save(Macro("picked", "Picked", (MacroStep("invert", {}),)), macro_dir)
    window.reload_macros()
    dialogs = []

    def build():
        dialog = MacroDialog(window)
        dialogs.append(dialog)
        return dialog

    yield build
    for dialog in dialogs:
        dialog.close()
    qapp.processEvents()


@pytest.mark.parametrize("open_count, selected_count", [(0, 0), (4, 1), (4, 2), (4, 3)])
def test_the_manager_offers_and_preselects_selected_images_only_when_multi(
    window, manager, tmp_path, open_count, selected_count,
):
    for _ in range(open_count):
        window.new_file()
    entries = list(window._docset)
    if entries:
        window._docset.select_range([entry.uid for entry in entries[-selected_count:]], add=False)
    window.document_groups.add("Group", paths=[tmp_path / "closed.png"])

    dialog = manager()
    combo = dialog.target_combo
    offered = [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]
    expected = [
        ("Active image", (MACRO_SCOPE_ACTIVE, None)),
        ("All open images", (MACRO_SCOPE_ALL, None)),
        ('Group "Group"', (MACRO_SCOPE_GROUP, "Group")),
    ]
    if selected_count > 1:
        expected.insert(0, (f"Selected images ({selected_count})", (MACRO_SCOPE_SELECTED, None)))
    assert offered == expected
    assert combo.currentData() == expected[0][1]


def test_the_manager_opens_application_modal_so_its_selected_count_cannot_go_stale(
    window, macro_dir, qapp,
):
    """The "Selected images (N)" label is read once at open. That holds only
    while nothing behind the manager can change the strip selection: the
    window ignores input and the file-open relay holds files while it is up."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    for _ in range(3):
        window.new_file()
    dialog = window.show_macro_manager()
    try:
        assert isinstance(dialog, MacroDialog)
        assert dialog.windowModality() == Qt.ApplicationModal
        assert QApplication.activeModalWidget() is dialog
        assert window.is_busy()
    finally:
        dialog.close()
        qapp.processEvents()


@pytest.mark.parametrize("active_only", [False, True])
def test_the_manager_dispatches_its_explicit_scope_without_a_confirmation(
    window, manager, monkeypatch, active_only,
):
    for _ in range(4):
        window.new_file()
    selected = list(window._docset)[1:]
    window._docset.select_range([entry.uid for entry in selected], add=False)
    dialog = manager()
    if active_only:
        index = dialog.target_combo.findText("Active image")
        assert index >= 0
        dialog.target_combo.setCurrentIndex(index)
        assert dialog.target_combo.currentData() == (MACRO_SCOPE_ACTIVE, None)
    called = []
    results = []

    def run(name, scope, target):
        called.append((name, scope, target))
        window._show_status_message("Run summary", 5000)
        window.last_macro_summary = ["One image: applied", "Another image: applied"]
        return results

    def unexpected_prompt(*args):
        pytest.fail("The target combo already specifies this run's scope.")

    monkeypatch.setattr(window, "run_macro", run)
    monkeypatch.setattr(prompts, "ask_selection_run", unexpected_prompt)
    assert dialog.run_selected() is results
    scope = MACRO_SCOPE_ACTIVE if active_only else MACRO_SCOPE_SELECTED
    assert called == [("picked", scope, None)]
    expected = ["Run summary"]
    if not active_only:
        expected += window.last_macro_summary
    assert dialog.summary.text().splitlines() == expected
    assert window._docset.selection() == selected


def test_the_selected_target_does_not_enable_running_while_recording(window, manager):
    for _ in range(2):
        window.new_file()
    window._docset.toggle_selected(window._docset[0].uid)
    window.start_macro_recording()
    try:
        dialog = manager()
        assert dialog.target_combo.currentData() == (MACRO_SCOPE_SELECTED, None)
        assert not dialog.run_button.isEnabled()
        assert dialog.run_button.toolTip() == STOP_RECORDING_FIRST
    finally:
        window.macro_recorder.stop()
