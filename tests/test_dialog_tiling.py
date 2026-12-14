"""An effect dialog's Tiled box: tile copies for the dialog's life.

Make Seamless answers `tiled_preview_axes`, so its generated dialog offers a
Tiled box that adds copies to the canvas's ring while it is open, whatever
View > Tiling says, and the window puts the ring, zoom and centre back when
it closes, however it closes.
"""

from __future__ import annotations

import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.geometry import Size
from daubed.ops.blur import BlurOperation
from daubed.ops.seamless import AXIS_BOTH, AXIS_HORIZONTAL, AXIS_VERTICAL, SeamlessOperation
from daubed.ui.operation_dialog import OperationDialog


def test_seamless_answers_the_axes_it_tiles_and_other_operations_answer_none():
    op = SeamlessOperation()
    assert op.tiled_preview_axes({"axis": AXIS_BOTH}) == (True, True)
    assert op.tiled_preview_axes({"axis": AXIS_HORIZONTAL}) == (True, False)
    assert op.tiled_preview_axes({"axis": AXIS_VERTICAL}) == (False, True)
    assert BlurOperation().tiled_preview_axes({}) is None


def test_the_override_adds_to_the_ring_even_with_copies_hidden_and_leaves_tools_alone(window):
    window.new_file(Size(64, 64))
    canvas = window.canvas
    window.set_show_tile_copies(False)
    window.set_tile_mode(True, False)
    assert canvas.ring_axes == (False, False)

    canvas.set_ring_override((False, True))
    assert canvas.ring_axes == (False, True)
    assert (canvas.symmetry.tile_horizontal, canvas.symmetry.tile_vertical) == (True, False)
    window.set_show_tile_copies(True)
    assert canvas.ring_axes == (True, True)
    canvas.set_ring_override(None)
    assert canvas.ring_axes == (True, False)


def _seamless_dialog(document=None, **kwargs):
    reports = []
    dialog = OperationDialog(SeamlessOperation(), document, tiling=reports.append, **kwargs)
    return dialog, reports


def test_the_tiled_box_reports_edits_but_never_during_construction(qapp):
    dialog, reports = _seamless_dialog()
    assert dialog.tiling_box is not None and dialog.tiling_box.isChecked()
    assert reports == []
    assert dialog.tiled_axes() == (True, True)

    dialog._set_value("axis", AXIS_HORIZONTAL)
    assert reports == [(True, False)]
    dialog._set_value("band", 8)
    assert reports == [(True, False)]
    dialog.tiling_box.setChecked(False)
    assert reports == [(True, False), None] and dialog.tiled_axes() is None
    dialog.deleteLater()


def test_the_tiled_box_opens_as_remembered_and_needs_both_a_listener_and_an_answer(qapp):
    dialog, _ = _seamless_dialog(tiled=False)
    assert not dialog.tiling_box.isChecked() and dialog.tiled_axes() is None
    assert OperationDialog(SeamlessOperation()).tiling_box is None
    assert OperationDialog(BlurOperation(), tiling=print).tiling_box is None


class _Boom(Exception):
    pass


@pytest.mark.parametrize("ending", ["accept", "reject", "raise"])
def test_the_window_shows_copies_while_open_and_restores_ring_zoom_and_centre(
    window, monkeypatch, ending
):
    window.new_file(Size(64, 64))
    canvas = window.canvas
    canvas.zoom_fit()
    canvas.set_zoom_index(canvas.zoom_index + 2)
    canvas.horizontalScrollBar().setValue(canvas.horizontalScrollBar().maximum())
    zoom = canvas.zoom_index
    scroll = (canvas.horizontalScrollBar().value(), canvas.verticalScrollBar().value())
    seen = []

    def exec_(dialog):
        seen.append((canvas.ring_axes, canvas.zoom_index))
        dialog._set_value("axis", AXIS_VERTICAL)
        seen.append(canvas.ring_axes)
        if ending == "raise":
            raise _Boom
        return QDialog.Accepted if ending == "accept" else QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", exec_)
    if ending == "raise":
        with pytest.raises(_Boom):
            window.run_operation("seamless")
    else:
        window.run_operation("seamless")
    assert seen[0][0] == (True, True) and seen[0][1] < zoom
    assert seen[1] == (False, True)
    assert canvas.ring_axes == (False, False) and canvas.ring_override is None
    assert canvas.zoom_index == zoom
    assert (canvas.horizontalScrollBar().value(), canvas.verticalScrollBar().value()) == scroll


def test_unticking_is_remembered_for_the_next_dialog(window, monkeypatch):
    window.new_file(Size(64, 64))
    rings = []

    def untick(dialog):
        rings.append(window.canvas.ring_axes)
        dialog.tiling_box.setChecked(False)
        rings.append(window.canvas.ring_axes)
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", untick)
    window.run_operation("seamless")
    assert rings == [(True, True), (False, False)]
    assert window.dialog_tile_copies is False

    rings.clear()
    window.run_operation("seamless")
    assert rings == [(False, False), (False, False)]


def test_the_users_own_copies_are_left_where_they_were(window, monkeypatch):
    window.new_file(Size(64, 64))
    canvas = window.canvas
    window.set_tile_mode(True, True)
    canvas.set_zoom_index(canvas.zoom_index + 2)
    canvas.horizontalScrollBar().setValue(canvas.horizontalScrollBar().maximum())
    view = (canvas.zoom_index, canvas.horizontalScrollBar().value())
    seen = []

    def exec_(dialog):
        seen.append((canvas.zoom_index, canvas.horizontalScrollBar().value()))
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", exec_)
    window.run_operation("seamless")
    assert seen == [view]
    assert canvas.ring_axes == (True, True)
    assert (canvas.zoom_index, canvas.horizontalScrollBar().value()) == view


def test_the_box_state_is_stored_only_as_a_change(qapp, tmp_path, prompt, monkeypatch):
    from PyQt5.QtCore import QSettings

    from daubed.ui.main_window import MainWindow
    from daubed.ui.settings import KEY_DIALOG_TILE_COPIES, WindowSettings
    from tests.qt_teardown import dispose

    store = QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat)
    settings = WindowSettings(store)
    ticks = []

    def set_box(dialog):
        ticks.append(dialog.tiling_box.isChecked())
        dialog.tiling_box.setChecked(not ticks[-1])
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", set_box)
    window = MainWindow(settings=settings)
    try:
        window.new_file(Size(64, 64))
        window.run_operation("seamless")
        assert settings.dialog_tile_copies is False and store.contains(KEY_DIALOG_TILE_COPIES)
    finally:
        dispose(qapp, window)
    window = MainWindow(settings=settings)
    try:
        window.new_file(Size(64, 64))
        window.run_operation("seamless")
        assert ticks == [True, False]
        assert settings.dialog_tile_copies is True and not store.contains(KEY_DIALOG_TILE_COPIES)
    finally:
        dispose(qapp, window)
