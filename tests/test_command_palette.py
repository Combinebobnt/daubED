"""Help > Find Command: the popup, and the window side that builds its rows.

The matching rule itself is `test_command_search.py`'s; these tests are about
what the window hands it (paths, keys, reasons) and what a run does.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed import macro_store
from daubed.core.document import Document, PixelKind
from daubed.core.favourites import NOTHING_TO_SAVE_REASON, FavouriteColours
from daubed.core.geometry import Size
from daubed.core.layer import Layer
from daubed.ops.apply_translation import NEEDS_INDEXED
from daubed.ops.macro import Macro, MacroStep
from daubed.ui import command_registry
from daubed.ui.layers_panel import MERGE_SELECTED_ONE_TIP
from daubed.ui.main_window import (
    GENERIC_REFUSAL,
    NO_DOCUMENT_REASON,
    PANEL_COMMAND_PREFIX,
    SCRIPTS_DISABLED,
    MainWindow,
)
from daubed.ui.settings import WindowSettings
from daubed.ui.settings_transfer import MemoryBackend
from tests.qt_teardown import dispose

#: Rows greyed on a plain truecolour image with no selection whose action
#: names no reason of its own, so Find Command shows the generic text. Pinned
#: so a new command reaching the fallback shows up here, and giving one a real
#: reason shrinks this set deliberately.
GENERIC_REASON_COMMANDS = frozenset({
    "edit-clear-clipboard-history",
    "edit-commit",
    "edit-copy",
    "edit-copy-selection",
    "edit-cut",
    "edit-deselect",
    "edit-erase-selection",
    "edit-feather-selection",
    "edit-paste",
    "edit-paste-from-history",
    "edit-paste-selection",
    "edit-place-text",
    "edit-redo",
    "edit-undo",
    "file-clear-recent",
    "file-close-selected",
    "file-first-document",
    "file-last-document",
    "file-next-document",
    "file-previous-document",
    "frame-first",
    "frame-last",
    "frame-next",
    "frame-play",
    "frame-prev",
    "image-crop",
    "image-flatten",
    "image-offsets-apply",
    "image-offsets-copy",
    "layer-delete",
    "layer-lower",
    "layer-merge",
    "layer-move-bottom",
    "layer-move-top",
    "layer-raise",
    "palette-load",
    "palette-recolour",
    "palette-recolour-many",
    "palette-save",
    "palette-save-as-indexed",
    "palette-sort-hue",
    "palette-sort-luminance",
    "palette-sort-saturation",
    "palette-sort-view",
    "palette-to-rgba",
    "tool-size-decrease",
    "tool-size-decrease-large",
    "tool-size-increase",
    "tool-size-increase-large",
    "view-light-preview",
    "view-onion-skin",
    "view-palette-cycle",
    "window-deselect-images",
    "window-group-close",
    "window-group-collapse",
    "window-group-delete",
    "window-group-new",
    "window-group-remove-image",
    "window-group-rename",
})


def _truecolour() -> Document:
    pixels = np.full((6, 8, 4), 200, dtype=np.uint8)
    return Document(size=Size(8, 6), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


def _build(qapp, settings=None):
    win = MainWindow(settings=settings)
    win.show()
    QApplication.setActiveWindow(win)
    QTest.qWaitForWindowExposed(win)
    return win


@pytest.fixture(autouse=True)
def _clean_system_clipboard(qapp):
    """Paste's row reads the system clipboard, which outlives a test: an
    image an earlier one left there would enable it and move it out of the
    pinned generic-reason set, depending on run order."""
    qapp.clipboard().clear()
    yield
    qapp.clipboard().clear()


@pytest.fixture
def window(qapp):
    win = _build(qapp)
    yield win
    win.close()
    dispose(qapp, win)


def _open_palette(window):
    window._actions["help-command-palette"].trigger()
    palette = window._command_palette
    assert palette is not None and palette.isVisible()
    return palette


def _spy(window, command_id):
    fired = []
    window._actions[command_id].triggered.connect(lambda *_: fired.append(command_id))
    return fired


def _entries(window):
    return {entry.id: entry for entry in window.palette_entries()}


def test_the_command_carries_ctrl_shift_p_and_opens_the_palette_with_the_query_focused(window):
    action = window._actions["help-command-palette"]
    assert [key.toString() for key in action.shortcuts()] == ["Ctrl+Shift+P"]
    palette = _open_palette(window)
    assert palette.edit.hasFocus() or QApplication.focusWidget() is palette.edit
    assert palette.edit.text() == ""
    palette.hide()


def test_typing_filters_and_the_first_row_starts_selected(window):
    palette = _open_palette(window)
    QTest.keyClicks(palette.edit, "brightmap")
    assert palette.visible_entries()[0].id == "image-make-brightmap"
    assert palette.list.currentRow() == 0
    palette.hide()


def test_enter_runs_the_selected_row_after_the_popup_closes(window):
    fired = _spy(window, "view-wrap-tool-options")
    palette = _open_palette(window)
    QTest.keyClicks(palette.edit, "wrap tool options")
    assert palette.selected_entry().id == "view-wrap-tool-options"
    QTest.keyClick(palette.edit, Qt.Key_Return)
    assert not palette.isVisible()
    assert fired == []  # deferred one event-loop turn
    QTest.qWait(20)
    assert fired == ["view-wrap-tool-options"]


def test_enter_on_a_greyed_row_neither_runs_nor_closes_and_shows_why(window):
    fired = _spy(window, "effects-glow")
    palette = _open_palette(window)
    QTest.keyClicks(palette.edit, "glow")
    entry = palette.selected_entry()
    assert entry.id == "effects-glow" and not entry.enabled
    QTest.keyClick(palette.edit, Qt.Key_Return)
    QTest.qWait(20)
    assert palette.isVisible()
    assert fired == []
    assert palette.footer.text() == NO_DOCUMENT_REASON
    palette.hide()


def test_a_row_greyed_before_the_deferred_run_does_not_trigger(window):
    fired = _spy(window, "view-wrap-tool-options")
    assert window.run_palette_command("view-wrap-tool-options")
    window._actions["view-wrap-tool-options"].setEnabled(False)
    QTest.qWait(20)
    assert fired == []


def test_escape_closes_and_runs_nothing(window):
    fired = _spy(window, "view-wrap-tool-options")
    palette = _open_palette(window)
    QTest.keyClicks(palette.edit, "wrap tool options")
    QTest.keyClick(palette.edit, Qt.Key_Escape)
    QTest.qWait(20)
    assert not palette.isVisible()
    assert fired == []


def _run_from_palette(window, query, command_id):
    palette = _open_palette(window)
    QTest.keyClicks(palette.edit, query)
    assert palette.selected_entry().id == command_id
    QTest.keyClick(palette.edit, Qt.Key_Return)
    QTest.qWait(20)


def test_a_palette_run_comes_first_on_the_next_empty_open_without_a_store(window):
    _run_from_palette(window, "wrap tool options", "view-wrap-tool-options")
    palette = _open_palette(window)
    assert palette.visible_entries()[0].id == "view-wrap-tool-options"
    palette.hide()


def test_a_palette_run_is_persisted_in_the_store(qapp):
    settings = WindowSettings(MemoryBackend())
    win = _build(qapp, settings)
    try:
        _run_from_palette(win, "wrap tool options", "view-wrap-tool-options")
        assert settings.recent_commands() == ["view-wrap-tool-options"]
        palette = _open_palette(win)
        assert palette.visible_entries()[0].id == "view-wrap-tool-options"
        palette.hide()
    finally:
        win.close()
        dispose(qapp, win)


def test_the_rows_are_every_command_plus_the_panel_toggles(window):
    ids = [entry.id for entry in window.palette_entries()]
    hidden = {
        f"tool-{name}"
        for name in ("pan", "zoom")
        if f"tool-{name}" in window._actions and not window._tool_offered(name)
    }
    registry = [c.id for c in command_registry.commands() if c.id not in hidden]
    panels = [command_id for command_id in ids if command_id.startswith(PANEL_COMMAND_PREFIX)]
    assert ids == registry + panels
    assert f"{PANEL_COMMAND_PREFIX}LayersPanel" in panels
    assert len(set(ids)) == len(ids)


def test_hidden_view_tools_are_left_out_not_greyed(window):
    window.set_show_view_tools(False)
    ids = {entry.id for entry in window.palette_entries()}
    assert "tool-pan" not in ids and "tool-zoom" not in ids


def test_a_cycle_group_member_shows_its_shared_key(window):
    assert _entries(window)["tool-select"].keys == ("S",)


@pytest.mark.parametrize(
    ("command_id", "path"),
    [
        ("image-make-brightmap", "Image"),
        ("effects-glow", "Effects > Edges"),
        ("favourites-load", "Colours panel > More"),
        ("effects-brush-settings", "Effect Brush options"),
        ("help-command-palette", "Help"),
    ],
)
def test_a_row_names_where_its_command_lives(window, command_id, path):
    assert window.command_menu_path(command_id) == path


def test_an_adjustment_path_ends_in_its_category_submenu(window):
    path = window.command_menu_path("adjustments-color_balance")
    assert path.startswith("Adjustments > ") and path.count(" > ") == 1


def test_every_action_has_a_captured_tip_after_construction_and_after_a_rescan(
    window, macro_dir
):
    assert set(window._actions) <= set(window._command_tips)
    macro_store.save(Macro("fresh", "Fresh", (MacroStep("invert", {}),)), macro_dir)
    window.palette_entries()
    row = command_registry.macro_command_id("fresh")
    assert row in window._actions
    assert set(window._actions) <= set(window._command_tips)
    assert set(window._actions) <= set(window._command_tooltips)


def test_a_reason_already_on_the_tip_at_startup_is_still_shown(qapp):
    """Stored empty favourites grey Save and Clear while the window builds,
    before any capture; their reason must not become their baseline."""
    settings = WindowSettings(MemoryBackend())
    settings.favourite_colours = FavouriteColours().to_json_ready()
    win = _build(qapp, settings)
    try:
        assert _entries(win)["favourites-save"].reason == NOTHING_TO_SAVE_REASON
    finally:
        win.close()
        dispose(qapp, win)


def test_a_layer_sweeps_own_reason_is_shown(window):
    window._adopt_document(_truecolour(), None)
    assert _entries(window)["layer-merge-selected"].reason == MERGE_SELECTED_ONE_TIP


def test_a_descriptive_tooltip_is_not_taken_for_a_reason(window):
    window._adopt_document(_truecolour(), None)
    entry = _entries(window)["palette-recolour-many"]
    assert not entry.enabled
    assert entry.reason in (GENERIC_REFUSAL, window._actions["palette-recolour-many"].statusTip())
    assert "Shift-click" not in entry.reason


def test_a_click_runs_once_even_if_the_row_is_activated_too(window):
    fired = _spy(window, "view-wrap-tool-options")
    palette = _open_palette(window)
    QTest.keyClicks(palette.edit, "wrap tool options")
    palette.run_selected(clicked=True)
    palette.run_selected()
    QTest.qWait(20)
    assert fired == ["view-wrap-tool-options"]


def test_a_row_greyed_since_the_open_flashes_its_reason_and_stays_open(window):
    fired = _spy(window, "view-wrap-tool-options")
    palette = _open_palette(window)
    QTest.keyClicks(palette.edit, "wrap tool options")
    window._actions["view-wrap-tool-options"].setEnabled(False)
    QTest.keyClick(palette.edit, Qt.Key_Return)
    QTest.qWait(20)
    assert palette.isVisible()
    assert fired == []
    assert palette.footer.text() == NO_DOCUMENT_REASON
    palette.hide()


def test_with_no_image_a_greyed_row_with_its_own_reason_shows_that_reason(window):
    window.set_favourite_colours(FavouriteColours())
    window.addons_disabled = True
    entries = _entries(window)
    assert entries["favourites-save"].reason == NOTHING_TO_SAVE_REASON
    assert entries["script-console"].reason == SCRIPTS_DISABLED
    assert entries["effects-glow"].reason == NO_DOCUMENT_REASON


def test_an_operation_refusing_the_image_shows_its_own_reason(window):
    window._adopt_document(_truecolour(), None)
    entry = _entries(window)["adjustments-apply_translation"]
    assert not entry.enabled
    assert entry.reason == NEEDS_INDEXED


def test_the_rows_falling_back_to_the_generic_reason_are_the_pinned_ones(window):
    window._adopt_document(_truecolour(), None)
    generic = {
        entry.id for entry in window.palette_entries() if entry.reason == GENERIC_REFUSAL
    }
    assert generic == GENERIC_REASON_COMMANDS


def test_a_state_settled_only_as_a_menu_shows_is_current_without_opening_it(window):
    window._adopt_document(_truecolour(), None)
    repeat = command_registry.EFFECTS_COMMANDS[0].id
    assert not window._actions[repeat].isEnabled()
    window._last_effect = ("invert", {})
    assert not window._actions[repeat].isEnabled()
    assert _entries(window)[repeat].enabled
