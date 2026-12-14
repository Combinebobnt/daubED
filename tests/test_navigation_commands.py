"""The deterministic navigation commands, through the window: Select Layer
Above/Below and Top/Bottom Layer, First/Last Image, First/Last Frame, and
recording the layer and selection commands into a macro.

The Qt-free targets and the macro format are `test_macro_navigation.py`'s;
this file is about menus, enablement, the Layers panel path and the recorder.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.ops.macro import MacroCommandStep, MacroStep
from tests.test_frame_view import indexed_animation

LAYER_ROWS = (
    "layer-select-above",
    "layer-select-below",
    "layer-select-top",
    "layer-select-bottom",
)


def _stack(active: int = 1, layers: int = 3) -> Document:
    """A truecolour stack whose layers each hold one distinct flat colour."""
    return Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(
                pixels=np.full((3, 4, 4), (30 * n + 10, 60, 90, 255), dtype=np.uint8),
                name=f"L{n}",
            )
            for n in range(layers)
        ],
        active_index=active,
    )


def _open(window, document: Document) -> Document:
    window._adopt_document(document, None, append=True)
    return document


def _menu(window, title: str):
    for action in window.menuBar().actions():
        if action.text() == title:
            return action.menu()
    raise AssertionError(title)


def _labels(menu):
    return [a.text() if not a.isSeparator() else "-" for a in menu.actions()]


def _row(window) -> int:
    panel = window.layers_panel
    return panel._model_index_for(panel.list.currentRow())


# ----------------------------------------------------------------------
# Menus
# ----------------------------------------------------------------------


def test_the_moves_to_an_end_follow_raise_and_lower(window):
    labels = _labels(_menu(window, "&Layers"))
    start = labels.index("Raise Layer")
    assert labels[start - 1 : start + 5] == [
        "-",
        "Raise Layer",
        "Lower Layer",
        "Move Layer to Top",
        "Move Layer to Bottom",
        "-",
    ]


def test_the_layer_commands_are_their_own_block_after_raise_and_lower(window):
    labels = _labels(_menu(window, "&Layers"))
    start = labels.index("Move Layer to Bottom") + 1
    assert labels[start : start + 6] == [
        "-",
        "Select Layer Above",
        "Select Layer Below",
        "Select Top Layer",
        "Select Bottom Layer",
        "-",
    ]


def test_first_and_last_image_follow_previous_image_in_the_file_menu(window):
    labels = _labels(_menu(window, "&File"))
    start = labels.index("&Previous Image")
    assert labels[start : start + 4] == [
        "&Previous Image", "&First Image", "Las&t Image", "E&xit",
    ]


# ----------------------------------------------------------------------
# Layer navigation
# ----------------------------------------------------------------------


def test_the_layer_commands_are_live_at_both_ends_but_not_with_nothing_open(window):
    actions = [window._actions[key] for key in LAYER_ROWS]
    assert not any(action.isEnabled() for action in actions)
    document = _open(window, _stack(active=2))
    assert all(action.isEnabled() for action in actions)
    window.layers_panel.select_layer(0)
    assert document.active_index == 0
    assert all(action.isEnabled() for action in actions)


@pytest.mark.parametrize(
    "command, active, expected",
    [
        ("layer-select-above", 0, 1),
        ("layer-select-below", 2, 1),
        ("layer-select-top", 0, 2),
        ("layer-select-bottom", 2, 0),
    ],
)
def test_each_layer_command_moves_the_panel_row_and_records_no_edit(
    window, command, active, expected
):
    document = _open(window, _stack(active=active))
    changes = []
    window.layers_panel.active_layer_changed.connect(lambda: changes.append(1))
    depth = len(document.history.undo_items())
    window._actions[command].trigger()
    assert document.active_index == expected
    assert _row(window) == expected
    assert changes
    assert len(document.history.undo_items()) == depth


@pytest.mark.parametrize(
    "command, active, message",
    [
        ("layer-select-above", 2, "Already the top layer."),
        ("layer-select-top", 2, "Already the top layer."),
        ("layer-select-below", 0, "Already the bottom layer."),
        ("layer-select-bottom", 0, "Already the bottom layer."),
    ],
)
def test_at_an_end_a_layer_command_stays_put_and_says_so(window, command, active, message):
    """No wrapping: a key script needs "below" to mean the same on every image."""
    document = _open(window, _stack(active=active))
    window._actions[command].trigger()
    assert document.active_index == active
    assert window.status_message == message


def test_a_layer_row_click_regreys_raise_lower_and_merge(window):
    """The Layers menu's stack rows follow the active row, not the row the
    last document-level sweep saw, and the navigation rows stay live."""
    _open(window, _stack(active=1))
    actions = window._actions
    panel = window.layers_panel

    panel.list.setCurrentRow(panel._row_for(2))
    assert not actions["layer-raise"].isEnabled()
    assert actions["layer-lower"].isEnabled()
    assert not actions["layer-move-top"].isEnabled()
    assert actions["layer-move-bottom"].isEnabled()
    assert actions["layer-merge"].isEnabled()
    assert all(actions[key].isEnabled() for key in LAYER_ROWS)

    panel.list.setCurrentRow(panel._row_for(0))
    assert actions["layer-raise"].isEnabled()
    assert not actions["layer-lower"].isEnabled()
    assert actions["layer-move-top"].isEnabled()
    assert not actions["layer-move-bottom"].isEnabled()
    assert not actions["layer-merge"].isEnabled()
    assert all(actions[key].isEnabled() for key in LAYER_ROWS)


@pytest.mark.parametrize(
    ("command_id", "start", "end"),
    [("layer-move-top", 0, 3), ("layer-move-bottom", 3, 0)],
)
def test_move_to_an_end_goes_all_the_way_in_one_undo_step(window, command_id, start, end):
    """Three places in one move, from a four-layer stack: a Raise or Lower
    repeated would leave three undo steps, and stop one place along."""
    document = _open(window, _stack(active=start, layers=4))
    order = list(document.layers)
    depth = len(document.history.undo_items())

    window._actions[command_id].trigger()
    assert document.layers[end] is order[start]
    assert document.active_index == end
    assert _row(window) == end
    assert len(document.history.undo_items()) == depth + 1
    document.validate()

    window._actions["edit-undo"].trigger()
    assert list(document.layers) == order
    assert document.active_index == start


@pytest.mark.parametrize(
    ("command_id", "method", "at_its_end", "elsewhere"),
    [
        ("layer-move-top", "move_layer_to_top", 3, 1),
        ("layer-move-bottom", "move_layer_to_bottom", 0, 2),
    ],
)
def test_move_to_an_end_is_greyed_and_inert_already_there(
    window, command_id, method, at_its_end, elsewhere
):
    document = _open(window, _stack(active=elsewhere, layers=4))
    panel = window.layers_panel
    assert window._actions[command_id].isEnabled()

    panel.list.setCurrentRow(panel._row_for(at_its_end))
    assert document.active_index == at_its_end
    assert not window._actions[command_id].isEnabled()
    order = list(document.layers)
    depth = len(document.history.undo_items())
    # Called directly, past the greyed action, as a stale key press would.
    getattr(window, method)()
    assert list(document.layers) == order
    assert len(document.history.undo_items()) == depth


@pytest.mark.parametrize("focus", ["canvas", "layers list"])
def test_the_alt_keys_reach_the_layer_commands(window, focus):
    """Through Qt's shortcut dispatch, which a direct trigger skips. A focused
    list handles bare Home/End itself; the Alt forms must still arrive."""
    document = _open(window, _stack(active=1))
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    target = window.canvas if focus == "canvas" else window.layers_panel.list
    target.setFocus(Qt.OtherFocusReason)

    visited = []
    for key in (Qt.Key_Home, Qt.Key_BracketLeft, Qt.Key_End, Qt.Key_BracketRight):
        QTest.keyClick(target, key, Qt.AltModifier)
        visited.append(document.active_index)
    window.hide()
    assert visited == [2, 1, 0, 1]


# ----------------------------------------------------------------------
# First and last image
# ----------------------------------------------------------------------


def test_first_and_last_image_need_two_images(window):
    actions = [window._actions[key] for key in ("file-first-document", "file-last-document")]
    assert not any(action.isEnabled() for action in actions)
    _open(window, _stack())
    assert not any(action.isEnabled() for action in actions)
    _open(window, _stack())
    assert all(action.isEnabled() for action in actions)


def test_first_and_last_image_switch_through_the_funnel(window):
    """The image left keeps its zoom, which only `activate_document` saves,
    and a jump to where the strip already is changes nothing."""
    for _ in range(3):
        _open(window, _stack())
    docset = window._docset
    assert docset.active_index == 2
    window.canvas.set_zoom_index(window.canvas.zoom_index + 2)
    zoom = window.canvas.zoom_index

    window._actions["file-first-document"].trigger()
    assert docset.active_index == 0
    assert docset[2].zoom_index == zoom
    assert window.document is docset[0].document

    window._actions["file-first-document"].trigger()
    assert docset.active_index == 0

    window._actions["file-last-document"].trigger()
    assert docset.active_index == 2
    window._actions["file-last-document"].trigger()
    assert docset.active_index == 2


def test_first_image_reaches_a_member_of_a_collapsed_group(window, tmp_path):
    """The strip's order is the open set's, and a collapsed group's members
    stay in it, the same as for Ctrl+Tab."""
    from daubed.io import png_doc

    path = tmp_path / "first.png"
    png_doc.save(_stack(active=0, layers=1), path)
    window.load_path(path)
    _open(window, _stack())
    window.document_groups.add("Front", paths=[path])
    window.toggle_group_collapsed("Front")
    assert window.document_groups["Front"].collapsed
    assert window._docset.active_index == 1

    window._actions["file-first-document"].trigger()
    assert window._docset.active_index == 0
    assert window._docset.active.path == path


# ----------------------------------------------------------------------
# First and last frame
# ----------------------------------------------------------------------


def test_first_and_last_frame_need_frame_view_and_two_frames(window):
    actions = [window._actions[key] for key in ("frame-first", "frame-last")]
    assert not any(action.isEnabled() for action in actions)
    _open(window, indexed_animation())
    assert all(action.isEnabled() for action in actions)
    window._frame_view_action.setChecked(False)
    assert not any(action.isEnabled() for action in actions)


def test_first_and_last_frame_go_to_the_visible_ends_without_wrapping(window):
    document = _open(window, indexed_animation())
    window.layers_panel.select_layer(1)

    window._actions["frame-last"].trigger()
    assert document.active_index == 4
    assert _row(window) == 4
    window._actions["frame-last"].trigger()
    assert document.active_index == 4

    window._actions["frame-first"].trigger()
    assert document.active_index == 0
    window._actions["frame-first"].trigger()
    assert document.active_index == 0

    # The top layer hidden: the last frame is the highest visible layer.
    commands.set_layer_field(document, 4, "visible", False)
    window._after_layer_change()
    window._actions["frame-last"].trigger()
    assert document.active_index == 3


# ----------------------------------------------------------------------
# Recording
# ----------------------------------------------------------------------


def test_each_navigation_and_selection_command_records_while_recording(window):
    _open(window, _stack(active=1))
    window.start_macro_recording()
    order = (*LAYER_ROWS, "edit-select-all", "edit-deselect")
    for command in order:
        window._actions[command].trigger()
    assert window.macro_recorder.steps == tuple(MacroCommandStep(c) for c in order)


def test_nothing_records_when_not_recording(window):
    _open(window, _stack(active=1))
    window._actions["layer-select-top"].trigger()
    window._actions["edit-select-all"].trigger()
    window.start_macro_recording()
    assert window.macro_recorder.steps == ()


def test_deselect_is_live_while_recording_with_nothing_selected(window):
    document = _open(window, _stack())
    deselect = window._actions["edit-deselect"]
    assert document.selection is None
    assert not deselect.isEnabled()

    window.start_macro_recording()
    assert deselect.isEnabled()
    depth = len(document.history.undo_items())
    deselect.trigger()
    assert window.status_message == "Nothing is selected."
    assert len(document.history.undo_items()) == depth
    assert window.macro_recorder.steps == (MacroCommandStep("edit-deselect"),)

    window.stop_macro_recording()
    assert not deselect.isEnabled()


def test_escape_commit_and_a_row_click_do_not_record(window):
    _open(window, _stack(active=1))
    window.start_macro_recording()
    window.select_all()
    window.canvas.deselect_requested.emit()
    window.select_all()
    window.commit_or_deselect()
    assert window.document.selection is None
    panel = window.layers_panel
    panel.list.setCurrentRow(panel._row_for(2))
    assert window.document.active_index == 2
    assert window.macro_recorder.steps == ()


def test_a_recorded_top_layer_step_lands_on_the_next_images_top_layer(
    window, macro_title_prompt
):
    """Recorded with the top layer already active, so the step moved nothing
    on the first image and still has to move the second one's."""
    _open(window, _stack(active=2))
    window.start_macro_recording()
    window._actions["layer-select-top"].trigger()
    window._apply_operation("invert", {})
    macro_title_prompt.answer = "Top invert"
    assert window.stop_macro_recording() is not None
    (macro,) = window.macros
    assert macro.steps == (MacroCommandStep("layer-select-top"), MacroStep("invert"))

    second = _open(window, _stack(active=0))
    before = [layer.pixels.copy() for layer in second.layers]
    window.run_macro(macro.name)

    assert second.active_index == 2
    assert _row(window) == 2
    np.testing.assert_array_equal(second.layers[0].pixels, before[0])
    np.testing.assert_array_equal(second.layers[1].pixels, before[1])
    assert not np.array_equal(second.layers[2].pixels, before[2])
