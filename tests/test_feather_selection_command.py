"""Edit > Feather Selection: the menu command, its dialog, and its gating.

The model underneath (`Selection.coverage`, `feather_selection`) is tested in
`test_selection.py` and `test_feather.py`; this file is the window's half.
Every test that records a feathered selection uses a truecolour document,
because `Document.validate` rejects coverage on an indexed one.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtGui import QStatusTipEvent
from PyQt5.QtWidgets import QApplication, QDialog

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import CancelAfter
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops.feather import DEFAULT_RADIUS, RADIUS_RANGE
from daubed.ops.macro_commands import RADIUS_OPTION
from daubed.tools.move import MoveTool
from daubed.ui.main_window import (
    FEATHER_SELECTION_BELOW_HALF,
    FEATHER_SELECTION_INDEXED,
    FEATHER_SELECTION_NO_EDGE,
    FEATHER_SELECTION_NOTHING_LEFT,
    FEATHER_SELECTION_TIP,
)
from daubed.ui.selection_command_dialog import (
    NO_PREVIEW_WITHOUT_IMAGE,
    SelectionCommandDialog,
    pixels_text,
)
from tests.test_main_window import _indexed_document

COMMAND = "edit-feather-selection"


def _truecolour_document() -> Document:
    pixels = np.zeros((32, 32, 4), dtype=np.uint8)
    pixels[:, :] = (200, 40, 40, 255)
    return Document(
        size=Size(32, 32), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


@pytest.fixture
def truecolour_png(tmp_path):
    path = tmp_path / "truecolour.png"
    png_doc.save(_truecolour_document(), path)
    return path


@pytest.fixture
def indexed_png(tmp_path):
    path = tmp_path / "indexed.png"
    png_doc.save(_indexed_document(), path)
    return path


class _Answer:
    """Stands in for `SelectionCommandDialog.exec_`: answers with `radius`,
    or rejects when it is None, and remembers the radius each dialog opened
    with."""

    def __init__(self, radius: int | None):
        self.radius = radius
        self.opened_with: list[int] = []

    def __call__(self, dialog) -> int:
        self.opened_with.append(dialog.values()[RADIUS_OPTION])
        if self.radius is not None:
            dialog.fields[RADIUS_OPTION].setValue(self.radius)
        # Accepts even with OK greyed, so the window's own refusals stay tested.
        result = QDialog.Rejected if self.radius is None else QDialog.Accepted
        dialog.done(result)  # what a real exec_ ends with
        return result


@pytest.fixture
def answer(monkeypatch):
    recorder = _Answer(8)
    monkeypatch.setattr(SelectionCommandDialog, "exec_", lambda self: recorder(self))
    return recorder


def _select(window, rect: Rect) -> None:
    commands.set_selection(window.document, Selection.from_rect(rect))
    window._after_selection_change()


# ----------------------------------------------------------------------
# Gating
# ----------------------------------------------------------------------


def test_it_is_greyed_on_an_indexed_document_with_the_reason_and_live_on_truecolour(
    window, indexed_png, truecolour_png
):
    action = window._actions[COMMAND]
    window.load_path(indexed_png)
    window.select_all()
    assert not action.isEnabled()
    assert action.statusTip() == FEATHER_SELECTION_INDEXED

    window.load_path(truecolour_png)
    window.select_all()
    assert action.isEnabled()
    assert action.statusTip() == FEATHER_SELECTION_TIP


def test_it_is_greyed_with_nothing_selected(window, truecolour_png):
    action = window._actions[COMMAND]
    assert not action.isEnabled()
    window.load_path(truecolour_png)
    assert window.document.selection is None
    assert not action.isEnabled()
    _select(window, Rect(4, 4, 10, 10))
    assert action.isEnabled()
    window.deselect()
    assert not action.isEnabled()


def test_it_ships_unbound_and_lives_in_the_edit_menu_after_the_region_commands(window):
    action = window._actions[COMMAND]
    assert action.shortcut().isEmpty()
    edit = window.menuBar().actions()[1].menu()
    texts = [a.text() for a in edit.actions() if not a.isSeparator()]
    start = texts.index("&Deselect")
    assert texts[start:start + 5] == [
        "&Deselect",
        "&Invert Selection",
        "Select by &Colour...",
        "Select Palette &Range...",
        "&Feather Selection...",
    ]


# ----------------------------------------------------------------------
# Running it
# ----------------------------------------------------------------------


def test_it_feathers_the_selection_as_one_undo_step(window, truecolour_png, answer):
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 12, 12))
    before = window.document.selection
    count = len(window.document.history.undo_items())

    window._actions[COMMAND].trigger()

    feathered = window.document.selection
    assert feathered.coverage is not None
    assert feathered.bounds == Rect(0, 0, 28, 28)
    assert len(window.document.history.undo_items()) == count + 1
    assert window.document.history.undo_description == "Feather Selection"
    assert window.canvas.selection is feathered

    window._actions["edit-undo"].trigger()
    assert window.document.selection is before


def test_a_live_move_lands_first_then_the_feather_as_two_steps(
    window, truecolour_png, answer
):
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 8, 8))
    window.copy()
    window.paste()
    assert window.canvas.tool_is_live
    assert isinstance(window.canvas.tool, MoveTool)
    count = len(window.document.history.undo_items())

    window._actions[COMMAND].trigger()

    assert not window.canvas.tool_is_live
    items = window.document.history.undo_items()
    assert len(items) == count + 2
    assert window.document.history.undo_description == "Feather Selection"
    assert window.document.selection.coverage is not None


def test_cancel_records_nothing(window, truecolour_png, answer):
    answer.radius = None
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 12, 12))
    before = window.document.selection
    count = len(window.document.history.undo_items())

    window._actions[COMMAND].trigger()

    assert window.document.selection is before
    assert len(window.document.history.undo_items()) == count


def test_a_cancel_mid_blur_leaves_the_selection_and_history_as_they_were(
    window, truecolour_png, answer, progress_dialog
):
    """A Cancel press in the progress dialog, standing in as `CancelAfter`.

    Called directly rather than through the action: an uncaught `Cancelled`
    escaping a Qt slot aborts the test process instead of failing this test.
    """
    progress_dialog.progress = CancelAfter(3)
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 12, 12))
    before = window.document.selection
    count = len(window.document.history.undo_items())

    window.feather_selection()

    assert progress_dialog.opened == [(window, "Feather Selection")]
    calls = progress_dialog.progress.calls
    assert len(calls) == 3
    assert calls[-1][0] < calls[-1][1]
    assert window.document.selection is before
    assert window.canvas.selection is before
    assert len(window.document.history.undo_items()) == count


def test_a_cancel_mid_blur_puts_nothing_on_the_status_bar(
    window, truecolour_png, answer, progress_dialog
):
    progress_dialog.progress = CancelAfter(3)
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 12, 12))
    before = window.status_message

    window.feather_selection()

    assert len(progress_dialog.progress.calls) == 3
    assert window.status_message == before


def test_the_selection_readout_survives_a_cancel_picked_from_the_menu(
    window, truecolour_png, answer, progress_dialog
):
    """The tips a menu pick sends, in Qt's order: an empty one as the menu
    opens, the item's, an empty one as it closes. A cancel changes no
    selection, so nothing else would put the readout back."""
    progress_dialog.progress = CancelAfter(3)
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 12, 12))
    readout = window.status_message
    assert readout.startswith("Sel. ")

    QApplication.sendEvent(window.menuBar(), QStatusTipEvent(""))
    window._actions[COMMAND].showStatusText(window.menuBar())
    QApplication.sendEvent(window.menuBar(), QStatusTipEvent(""))
    window.feather_selection()

    assert len(progress_dialog.progress.calls) == 3
    assert window.status_message == readout


def test_a_completed_feather_reports_through_the_dialog_to_the_end(
    window, truecolour_png, answer, progress_dialog
):
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 12, 12))

    window._actions[COMMAND].trigger()

    assert progress_dialog.opened == [(window, "Feather Selection")]
    done, total, _ = progress_dialog.progress.calls[-1]
    assert done == total == 2 * (2 * answer.radius + 1)
    assert window.document.history.undo_description == "Feather Selection"


def test_a_quick_feather_never_shows_the_real_progress_dialog(
    window, truecolour_png, answer, monkeypatch
):
    """A real `DialogProgress` this time, at radius 4 on a small image: every
    report reaches its `setValue`, and it finishes before the dialog's delay,
    so no Show event ever arrives.

    The delay is raised far past any run here: Qt shows the dialog once its
    own estimate passes the delay, so the shipped 300 ms flakes on a busy
    machine. `test_progress_dialog.py` pins the shipped value on its own."""
    from PyQt5.QtCore import QEvent, QObject

    from daubed.ui import progress

    monkeypatch.setattr(progress, "MINIMUM_DURATION_MS", 600_000)
    shows, reports = [], []

    class _ShowSpy(QObject):
        def eventFilter(self, watched, event):
            if event.type() == QEvent.Show:
                shows.append(watched)
            return False

    spy = _ShowSpy()

    def real_progress(parent, title):
        made = progress.DialogProgress(parent, title)
        made.dialog.installEventFilter(spy)
        report = made.report
        made.report = lambda *args: (reports.append(args), report(*args))[1]
        return made

    monkeypatch.setattr(progress, "open_progress", real_progress)
    answer.radius = 4
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 12, 12))

    window._actions[COMMAND].trigger()

    assert window.document.history.undo_description == "Feather Selection"
    assert len(reports) == 2 * (2 * answer.radius + 1)
    assert shows == []


def test_a_feather_asked_for_while_an_operation_runs_is_ignored(
    window, truecolour_png, answer, progress_dialog
):
    """The progress dialog pumps events, so the same guard `run_operation`
    keeps stops a second long run starting underneath the first."""
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 12, 12))
    before = window.document.selection
    window._operation_running = True
    try:
        window._actions[COMMAND].trigger()
    finally:
        window._operation_running = False

    assert answer.opened_with == []
    assert progress_dialog.opened == []
    assert window.document.selection is before


def test_the_radius_is_remembered_for_the_next_run(window, truecolour_png, answer):
    window.load_path(truecolour_png)
    _select(window, Rect(8, 8, 12, 12))
    answer.radius = 3
    window._actions[COMMAND].trigger()
    window._actions[COMMAND].trigger()
    assert answer.opened_with == [DEFAULT_RADIUS, 3]


def test_a_feather_that_leaves_nothing_is_refused_rather_than_deselecting(
    window, truecolour_png, answer
):
    answer.radius = 50
    window.load_path(truecolour_png)
    _select(window, Rect(15, 15, 1, 1))
    before = window.document.selection
    count = len(window.document.history.undo_items())

    window._actions[COMMAND].trigger()

    assert window.document.selection is before
    assert len(window.document.history.undo_items()) == count
    assert window.status_message == FEATHER_SELECTION_NOTHING_LEFT


def test_select_all_is_left_alone_and_says_why(window, truecolour_png, answer):
    window.load_path(truecolour_png)
    window.select_all()
    before = window.document.selection
    count = len(window.document.history.undo_items())

    window._actions[COMMAND].trigger()

    assert window.document.selection is before
    assert len(window.document.history.undo_items()) == count
    assert window.status_message == FEATHER_SELECTION_NO_EDGE


def test_select_all_never_runs_the_blur_so_the_progress_dialog_never_shows(
    window, truecolour_png, answer, progress_dialog
):
    """The dialog appears only once a report lands past its minimum duration,
    so a run that reports nothing can never show it, whatever the image size."""
    answer.radius = 50
    window.load_path(truecolour_png)
    window.select_all()

    window._actions[COMMAND].trigger()

    assert progress_dialog.progress.calls == []
    assert window.status_message == FEATHER_SELECTION_NO_EDGE


def test_a_feather_with_nothing_at_half_is_kept_and_warned_about(
    window, truecolour_png, answer
):
    """Photoshop's behaviour: allowed, with no ants to show for it."""
    answer.radius = 50
    window.load_path(truecolour_png)
    _select(window, Rect(14, 14, 4, 4))

    window._actions[COMMAND].trigger()

    feathered = window.document.selection
    assert feathered.coverage is not None
    assert feathered.pixel_count == 0
    assert window.document.history.undo_description == "Feather Selection"
    assert window.status_message == FEATHER_SELECTION_BELOW_HALF


def test_convert_to_indexed_shows_the_half_shape_it_leaves(window, indexed_png):
    """The canvas is told what the conversion left selected, so the wash
    stops showing a feather the document no longer has."""
    window.load_path(indexed_png)
    window.convert_to_truecolour()
    coverage = np.array(
        [[255, 200, 90, 20], [255, 170, 60, 10], [40, 128, 127, 5]], dtype=np.uint8
    )
    bounds = Rect(1, 0, 4, 3)
    assert commands.set_selection(
        window.document, Selection.from_coverage(bounds, coverage)
    )
    window._after_selection_change()

    window.convert_to_indexed()

    document = window.document
    assert document.kind is PixelKind.INDEX8
    assert document.selection == Selection.from_mask(bounds, coverage >= 128)
    assert window.canvas.selection is document.selection
    assert not window._actions[COMMAND].isEnabled()


# ----------------------------------------------------------------------
# The dialog
# ----------------------------------------------------------------------


class _Previews:
    """Records what the dialog hands the canvas as its preview."""

    def __init__(self):
        self.calls: list = []

    def __call__(self, selection, **kwargs) -> None:
        self.calls.append(selection)


def _dialog(document, radius=DEFAULT_RADIUS, **kwargs):
    previews = _Previews()
    dialog = SelectionCommandDialog(
        COMMAND, document, {RADIUS_OPTION: radius}, previews, **kwargs
    )
    return dialog, previews


def _selected_document(rect: Rect) -> Document:
    document = _truecolour_document()
    document.selection = Selection.from_rect(rect)
    return document


def test_the_dialog_offers_the_feather_effects_range_in_pixels(qapp):
    dialog, _previews = _dialog(_selected_document(Rect(8, 8, 16, 16)))
    field = dialog.fields[RADIUS_OPTION]
    assert dialog.values() == {RADIUS_OPTION: DEFAULT_RADIUS}
    assert (field.spin.minimum(), field.spin.maximum()) == RADIUS_RANGE
    assert field.spin.suffix() == ""
    assert field.unit_label.text() == "px"
    dialog.deleteLater()


def test_the_preview_follows_the_radius(qapp):
    document = _selected_document(Rect(8, 8, 16, 16))
    dialog, previews = _dialog(document, 2)
    first = previews.calls[-1]
    assert first is not None and first.coverage is not None
    assert dialog.ok_button.isEnabled()
    assert dialog.readout.text() == pixels_text(first.pixel_count)

    dialog.fields[RADIUS_OPTION].setValue(9)
    dialog.recompute()

    second = previews.calls[-1]
    assert second.bounds != first.bounds
    assert second.bounds.intersect(first.bounds) == first.bounds
    assert document.selection == Selection.from_rect(Rect(8, 8, 16, 16))
    dialog.reject()
    assert previews.calls[-1] is None
    dialog.deleteLater()


def test_select_all_greys_ok_and_says_there_is_no_edge(qapp):
    document = _selected_document(Rect(0, 0, 32, 32))
    dialog, _previews = _dialog(document, 10)
    assert dialog.readout.text() == FEATHER_SELECTION_NO_EDGE
    assert not dialog.ok_button.isEnabled()
    dialog.deleteLater()


def test_a_result_below_half_keeps_ok_and_says_so(qapp):
    dialog, previews = _dialog(_selected_document(Rect(14, 14, 4, 4)), 50)
    assert previews.calls[-1].pixel_count == 0
    assert dialog.readout.text() == FEATHER_SELECTION_BELOW_HALF
    assert dialog.ok_button.isEnabled()
    dialog.deleteLater()


def test_with_no_image_it_previews_nothing_and_keeps_ok(qapp):
    """The macro editor's case: a radius needs no image."""
    dialog, previews = _dialog(None, 12)
    assert previews.calls == [None]
    assert dialog.readout.text() == NO_PREVIEW_WITHOUT_IMAGE
    assert dialog.ok_button.isEnabled()
    dialog.deleteLater()


def test_the_window_opens_on_the_remembered_radius_and_resets_to_the_default(
    window, truecolour_png, monkeypatch
):
    seen = []

    def exec_(dialog):
        seen.append(dialog.values()[RADIUS_OPTION])
        dialog.restore_defaults()
        seen.append(dialog.values()[RADIUS_OPTION])
        dialog.done(QDialog.Rejected)
        return QDialog.Rejected

    window.load_path(truecolour_png)
    _select(window, Rect(4, 4, 8, 8))
    window._region_values[COMMAND] = {RADIUS_OPTION: 17}
    monkeypatch.setattr(SelectionCommandDialog, "exec_", exec_)

    window._actions[COMMAND].trigger()

    assert seen == [17, DEFAULT_RADIUS]
