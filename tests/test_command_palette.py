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
from daubed.core.frames import TOO_FEW_FRAMES_REASON
from daubed.core.geometry import Size
from daubed.core.layer import Layer
from daubed.core.palette import Palette
from daubed.ops.apply_translation import NEEDS_INDEXED
from daubed.ops.macro import Macro, MacroStep
from daubed.ops.macro_commands import FEATHER_SELECTION_INDEXED
from daubed.tools.pencil import FIXED_SIZE_REASON
from daubed.ui import command_registry
from daubed.ui.layers_panel import MERGE_SELECTED_ONE_TIP
from daubed.ui.main_window import (
    CLEAR_RECENT_FILES_TIP,
    FRAME_VIEW_OFF,
    GENERIC_REFUSAL,
    NO_DOCUMENT_REASON,
    NOT_IN_GROUP,
    NOTHING_HELD,
    NOTHING_TO_FLATTEN,
    ONE_IMAGE_OPEN,
    PALETTE_NEEDS_INDEXED,
    PANEL_COMMAND_PREFIX,
    SCRIPTS_DISABLED,
    SELECT_FIRST,
    MainWindow,
)
from daubed.ui.settings import WindowSettings
from daubed.ui.settings_transfer import MemoryBackend
from tests.qt_teardown import dispose

#: Rows whose sweep names a reason on the status tip when it greys them, which
#: until then fell through to the generic text on a plain image.
REASONED_COMMANDS = frozenset({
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
    "palette-primary",
    "palette-recolour",
    "palette-recolour-many",
    "palette-save",
    "palette-save-as-indexed",
    "palette-sort-hue",
    "palette-sort-luminance",
    "palette-sort-saturation",
    "palette-sort-view",
    "palette-to-indexed",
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

#: The reasoned rows that keep their own reason with nothing open: the
#: clipboard history and the recent-files list outlive every image.
REASONED_WITHOUT_DOCUMENT = {
    "edit-paste-from-history": "The clipboard history is empty.",
    "edit-clear-clipboard-history": "The clipboard history is empty.",
    "file-clear-recent": "There are no recent files to clear.",
}


def _truecolour(layers: int = 1) -> Document:
    return Document(
        size=Size(8, 6),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=np.full((6, 8, 4), 200, dtype=np.uint8), name=f"Layer {n}")
            for n in range(layers)
        ],
    )


def _indexed() -> Document:
    entries = np.array([[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8)
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.arange(48, dtype=np.uint8).reshape(6, 8) % 3)],
        palette=Palette(entries=entries, trns_length=3),
    )


#: The states the generic-reason sweep visits, by name.
STATES = {
    "no document": None,
    "truecolour, one layer": _truecolour,
    "truecolour, three layers": lambda: _truecolour(3),
    "indexed, one layer": _indexed,
}


def _build(qapp, settings=None):
    win = MainWindow(settings=settings)
    win.show()
    QApplication.setActiveWindow(win)
    QTest.qWaitForWindowExposed(win)
    return win


@pytest.fixture(autouse=True)
def _clean_system_clipboard(qapp):
    """Paste's row reads the system clipboard, which outlives a test: an
    image an earlier one left there would enable it and change its reason,
    depending on run order."""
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
    assert entry.reason == PALETTE_NEEDS_INDEXED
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


def _enter(window, state: str) -> None:
    build = STATES[state]
    if build is not None:
        window._adopt_document(build(), None)


@pytest.mark.parametrize("state", list(STATES))
def test_no_greyed_row_falls_back_to_the_generic_reason(window, state):
    _enter(window, state)
    generic = sorted(
        entry.id for entry in window.palette_entries() if entry.reason == GENERIC_REFUSAL
    )
    assert generic == []


def test_with_nothing_open_a_reasoned_row_says_to_open_an_image(window):
    """A reason is only true of an open image; three rows outlive images."""
    entries = _entries(window)
    for command_id in sorted(REASONED_COMMANDS):
        entry = entries[command_id]
        assert not entry.enabled, command_id
        expected = REASONED_WITHOUT_DOCUMENT.get(command_id, NO_DOCUMENT_REASON)
        assert entry.reason == expected, command_id


@pytest.mark.parametrize(
    ("state", "command_id", "reason"),
    [
        ("truecolour, one layer", "edit-undo", "Nothing to undo."),
        ("truecolour, one layer", "edit-redo", "Nothing to redo."),
        ("truecolour, one layer", "edit-copy", SELECT_FIRST),
        ("truecolour, one layer", "edit-cut", SELECT_FIRST),
        ("truecolour, one layer", "image-crop", SELECT_FIRST),
        ("truecolour, one layer", "edit-feather-selection", SELECT_FIRST),
        ("indexed, one layer", "edit-feather-selection", FEATHER_SELECTION_INDEXED),
        ("truecolour, one layer", "edit-deselect", NOTHING_HELD),
        ("truecolour, one layer", "edit-paste", "The clipboard holds no image."),
        ("truecolour, one layer", "edit-paste-selection",
         "The clipboard holds no selection shape."),
        ("truecolour, one layer", "edit-paste-from-history", "The clipboard history is empty."),
        ("truecolour, one layer", "edit-place-text", "Type some text with the Text tool first."),
        ("truecolour, one layer", "file-clear-recent", "There are no recent files to clear."),
        ("truecolour, one layer", "file-next-document", ONE_IMAGE_OPEN),
        ("truecolour, one layer", "file-close-selected",
         "Select more than one image in the open-images strip first."),
        ("truecolour, one layer", "window-group-new",
         "Save the image first: a group lists saved files."),
        ("truecolour, one layer", "window-group-remove-image", "No selected image is in a group."),
        ("truecolour, one layer", "window-group-rename", NOT_IN_GROUP),
        ("truecolour, one layer", "frame-next", FRAME_VIEW_OFF),
        ("truecolour, one layer", "view-onion-skin", FRAME_VIEW_OFF),
        ("truecolour, one layer", "layer-raise", "This image has only one layer."),
        # The bottom layer is the active one on a fresh image.
        ("truecolour, three layers", "layer-lower", "Already at the bottom."),
        ("truecolour, three layers", "layer-move-bottom", "Already at the bottom."),
        ("truecolour, one layer", "layer-merge",
         "The bottom layer has nothing beneath it to merge into."),
        ("truecolour, one layer", "layer-delete", "An image needs at least one layer."),
        ("truecolour, one layer", "image-flatten", NOTHING_TO_FLATTEN),
        ("truecolour, one layer", "image-offsets-copy", "This image has no sprite offsets."),
        ("truecolour, one layer", "image-offsets-apply",
         "Copy sprite offsets from an image first."),
        ("truecolour, one layer", "palette-load", PALETTE_NEEDS_INDEXED),
        ("truecolour, one layer", "palette-to-rgba", "No selected image is indexed."),
        ("truecolour, one layer", "palette-save-as-indexed",
         "This image was never indexed, so there is no palette to save into."),
        ("indexed, one layer", "palette-save-as-indexed", "The image is already indexed."),
        ("indexed, one layer", "palette-to-indexed", "Every selected image is already indexed."),
        ("indexed, one layer", "palette-primary",
         "An indexed image paints with the selected palette entry."),
        ("truecolour, one layer", "view-light-preview",
         "A truecolour image has no palette indices to preview."),
        ("indexed, one layer", "view-palette-cycle",
         "Needs a 256-colour palette; this image's has 3."),
    ],
)
def test_a_greyed_row_names_its_own_reason(window, state, command_id, reason):
    _enter(window, state)
    entry = _entries(window)[command_id]
    assert not entry.enabled
    assert entry.reason == reason


def test_a_raise_refused_by_group_depth_says_so_rather_than_at_the_top(window):
    """The full-depth chain's last group, beside a group "Next" above it:
    raising it would step it into Next, one level too deep."""
    from daubed.core.layer import next_uid
    from daubed.core.layer_tree import MAX_GROUP_DEPTH, LayerGroup
    from daubed.ui.layers_panel import GROUP_DEPTH_TIP

    chain = [LayerGroup(next_uid(), "Root", None)]
    for i in range(1, MAX_GROUP_DEPTH):
        chain.append(LayerGroup(next_uid(), str(i), chain[-1].uid))
    next_group = LayerGroup(next_uid(), "Next", chain[-2].uid)

    def layer(parent):
        return Layer(np.zeros((4, 4, 4), np.uint8), group_uid=parent)

    doc = Document(
        Size(4, 4), PixelKind.RGBA8, [layer(chain[-1].uid), layer(next_group.uid)],
        layer_groups=(*chain, next_group), active_group=chain[-1].uid,
    )
    window._adopt_document(doc, None)
    entry = _entries(window)["layer-raise"]
    assert not entry.enabled
    assert entry.reason == GROUP_DEPTH_TIP


def test_the_palette_reason_names_where_the_conversion_lives(window):
    assert f"({window.command_menu_path('palette-to-indexed')} > Convert to Indexed)" in (
        PALETTE_NEEDS_INDEXED
    )


def test_frame_steps_with_frame_view_on_need_two_frames(window):
    window._adopt_document(_truecolour(), None)
    window._set_frame_view(True)
    assert _entries(window)["frame-next"].reason == TOO_FEW_FRAMES_REASON
    assert _entries(window)["view-onion-skin"].enabled


def test_the_size_commands_name_the_default_tools_reason(window):
    """The Pencil's Size is greyed by `option_state`, whose reason is shown."""
    window._adopt_document(_truecolour(), None)
    assert window.canvas.tool.name == "pencil"
    for command_id in ("tool-size-increase", "tool-size-decrease-large"):
        entry = _entries(window)[command_id]
        assert not entry.enabled
        assert entry.reason == FIXED_SIZE_REASON


def test_a_size_command_names_a_tool_without_a_size(window):
    window._adopt_document(_truecolour(), None)
    window.select_tool("fill")
    entry = _entries(window)["tool-size-increase"]
    assert not entry.enabled
    assert entry.reason == "The Fill tool has no size."


def _assert_plain_again(window, command_id: str) -> None:
    action = window._actions[command_id]
    assert action.isEnabled(), command_id
    assert action.statusTip() == window._command_tips[command_id]
    assert window.command_refusal(command_id) == ""


def test_a_reason_does_not_outlive_its_state(window):
    window._adopt_document(_truecolour(), None)
    entries = _entries(window)
    for command_id in ("edit-copy", "edit-undo", "file-next-document", "palette-load"):
        assert entries[command_id].reason not in ("", GENERIC_REFUSAL), command_id

    window._actions["edit-select-all"].trigger()
    _assert_plain_again(window, "edit-copy")
    window._actions["image-flip-h"].trigger()
    _assert_plain_again(window, "edit-undo")
    window._adopt_document(_indexed(), None, append=True)
    _assert_plain_again(window, "file-next-document")
    _assert_plain_again(window, "palette-load")


def test_clear_recent_keeps_its_description_when_its_first_sweep_greys_it(window):
    """Greyed while the window builds, before any capture: the reason must
    not become the description Find Command shows under the row."""
    entry = _entries(window)["file-clear-recent"]
    assert entry.reason == "There are no recent files to clear."
    assert entry.tip == CLEAR_RECENT_FILES_TIP


def test_a_state_settled_only_as_a_menu_shows_is_current_without_opening_it(window):
    window._adopt_document(_truecolour(), None)
    repeat = command_registry.EFFECTS_COMMANDS[0].id
    assert not window._actions[repeat].isEnabled()
    window._last_effect = ("invert", {})
    assert not window._actions[repeat].isEnabled()
    assert _entries(window)[repeat].enabled
