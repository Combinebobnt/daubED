"""Image > Image Statistics: the dialog, and the window paths that keep it
current. The numbers themselves are `test_image_stats.py`'s."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed.core import image_stats
from daubed.core.document import Document, PixelKind
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer
from daubed.core.palette import Palette
from daubed.core.progress import CancelAfter
from daubed.core.selection import Selection
from daubed.ui.image_stats_dialog import NO_DOCUMENT_TEXT, ImageStatsDialog
from daubed.ui.main_window import MainWindow
from tests.qt_teardown import dispose


def _truecolour(layers=1) -> Document:
    rng = np.random.default_rng(1)
    built = []
    for i in range(layers):
        pixels = rng.integers(0, 256, (6, 8, 4), dtype=np.uint8)
        pixels[:, :, 3] = 255
        built.append(Layer(pixels=pixels, name=f"L{i}"))
    return Document(size=Size(8, 6), kind=PixelKind.RGBA8, layers=built)


def _indexed() -> Document:
    entries = np.array(
        [(0, 0, 0, 255), (200, 0, 0, 255), (0, 200, 0, 255), (0, 0, 200, 255),
         (90, 90, 90, 255), (7, 7, 7, 0)],
        dtype=np.uint8,
    )
    pixels = np.array([[5, 1, 2, 3], [4, 1, 5, 2]], dtype=np.uint8)
    return Document(
        size=Size(4, 2),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=pixels, name="L0"),
            Layer(pixels=np.full((2, 4), 5, np.uint8), name="L1"),
        ],
        palette=Palette(entries=entries, trns_length=6),
    )


@pytest.fixture
def window(qapp):
    win = MainWindow()
    win.show()
    QApplication.setActiveWindow(win)
    QTest.qWaitForWindowExposed(win)
    yield win
    win.close()
    dispose(qapp, win)


@pytest.fixture
def computes(monkeypatch):
    """Every call the dialog makes to `compute`, still computing."""
    calls = []
    real = image_stats.compute

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(image_stats, "compute", spy)
    return calls


def _open(window, document) -> ImageStatsDialog:
    window._adopt_document(document, None)
    window.show_image_statistics()
    return window._image_stats_dialog


def _settle(dialog) -> None:
    """Fire the debounce now, as its timeout would."""
    if dialog._timer.isActive():
        dialog._timer.stop()
        dialog._timer.timeout.emit()


def test_the_dialog_shows_what_compute_says(window):
    dialog = _open(window, _truecolour())
    expected = image_stats.compute(window.document)
    assert dialog.stats == expected
    red = expected.channel("red")
    assert dialog.cells[("red", "mean")].text() == f"{red.mean:.1f}"
    assert dialog.cells[("luma", "median")].text() == str(expected.channel("luma").median)
    assert dialog.header.text() == "Whole image, 48 visible pixels"
    assert not dialog.isModal()
    assert dialog.copy_button.isEnabled()
    dialog.close()


def test_it_opens_from_the_image_menu_and_greys_with_no_document(window):
    action = window._actions["image-statistics"]
    assert not action.isEnabled()
    window._adopt_document(_truecolour(), None)
    assert action.isEnabled()
    action.trigger()
    assert window._image_stats_dialog.isVisible()
    window.close_file()
    _settle(window._image_stats_dialog)
    assert window._image_stats_dialog.empty_label.text() == NO_DOCUMENT_TEXT
    assert window._image_stats_dialog.empty_label.isVisibleTo(window._image_stats_dialog)
    assert not window._image_stats_dialog.copy_button.isEnabled()
    assert not action.isEnabled()
    window._image_stats_dialog.close()


def test_a_change_notice_recomputes_only_after_the_debounce_and_only_while_visible(
    window, computes
):
    dialog = _open(window, _truecolour())
    computes.clear()
    dialog.mark_stale()
    assert computes == []
    _settle(dialog)
    assert len(computes) == 1
    dialog.close()
    window._sync_image_stats_dialog()
    dialog.mark_stale()
    dialog._timer.timeout.emit()
    assert len(computes) == 1


def _changed_by(window, change) -> bool:
    dialog = window._image_stats_dialog
    dialog._timer.stop()
    change()
    return dialog._timer.isActive()


def _record_stroke(window):
    doc = window.document
    layer = doc.layers[doc.active_index]
    before = layer.clone_content()
    layer.pixels[0, 0] = (1, 2, 3, 255)
    layer.touch()
    commands.record_snapshot(doc, before, doc.active_index, description="Pencil")
    window.canvas.stroke_finished.emit()


def _drag_opacity(window, value):
    """The Layers panel's own route, `document_changed`, not the menu's."""
    slider = window.layers_panel.opacity
    slider.setSliderDown(True)
    slider.setValue(value)
    slider.setSliderDown(False)


def test_each_window_path_marks_it_stale(window):
    dialog = _open(window, _truecolour(layers=2))
    assert _changed_by(window, lambda: _record_stroke(window))
    assert _changed_by(window, window.undo)
    assert _changed_by(window, window.toggle_layer_visibility)
    assert _changed_by(window, lambda: _drag_opacity(window, 50))
    assert _changed_by(window, window.select_all)
    window._adopt_document(_truecolour(), None, append=True)
    assert len(window._docset) == 2
    other = 1 - window._docset.active_index
    assert _changed_by(window, lambda: window.activate_document(other))
    dialog.close()


def test_an_indexed_palette_recolour_marks_it_stale(window, monkeypatch):
    dialog = _open(window, _indexed())
    window.palette_panel.strip.set_selected(1)
    monkeypatch.setattr(window, "_ask_for_colour", lambda current, title: (1, 2, 3, 255))
    assert _changed_by(window, window.recolour_palette_entry)
    _settle(dialog)
    assert dialog.stats.channel("red").maximum == 90
    dialog.close()


def test_frame_view_samples_the_active_layer_and_stepping_marks_it_stale(window):
    dialog = _open(window, _truecolour(layers=3))
    assert _changed_by(window, lambda: window._set_frame_view(True))
    _settle(dialog)
    doc = window.document
    assert dialog.stats.frame == doc.active_index
    assert dialog.header.text().startswith(f"Frame {doc.active_index + 1} of 3")
    assert _changed_by(window, lambda: window.step_frame(-1))
    _settle(dialog)
    assert dialog.stats.frame == window.document.active_index
    window._set_frame_view(False)
    dialog.close()


def test_a_selection_narrows_it(window):
    dialog = _open(window, _truecolour())
    window.document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._after_selection_change()
    _settle(dialog)
    assert dialog.header.text() == "Selection, 4 visible pixels"
    dialog.close()


def test_over_budget_it_waits_for_refresh(window, computes, monkeypatch):
    dialog = _open(window, _truecolour())
    dialog.rates[("truecolour", "single")] = 1.0
    computes.clear()
    dialog.mark_stale()
    _settle(dialog)
    assert computes == []
    assert dialog.is_stale
    dialog.refresh_button.click()
    assert len(computes) == 1
    assert not dialog.is_stale
    dialog.close()


def test_a_slow_refresh_shows_progress_and_a_cancel_stays_out_of_date(
    window, progress_dialog
):
    dialog = _open(window, _truecolour())
    dialog.rates[("truecolour", "single")] = 1.0
    progress_dialog.progress = CancelAfter(1)
    dialog.refresh_from_document()
    assert progress_dialog.opened == [(dialog, "Image Statistics")]
    assert dialog.is_stale
    dialog.close()


def test_swatches_pick_ints_on_indexed_and_int_tuples_on_truecolour(window):
    dialog = _open(window, _indexed())
    picked = []
    dialog.colour_chosen.connect(lambda value, secondary: picked.append((value, secondary)))
    QTest.mouseClick(dialog.swatches["Most common"], Qt.LeftButton)
    QTest.mouseClick(dialog.swatches["Darkest"], Qt.RightButton)
    QTest.mouseClick(dialog.swatches["Mean colour"], Qt.LeftButton)
    stats = dialog.stats
    assert picked == [(stats.most_common.index, False), (stats.darkest.index, True)]
    assert all(type(value) is int for value, _ in picked)
    assert not dialog.swatches["Mean colour"].clickable
    assert window.palette_panel.strip.secondary_index == dialog.stats.darkest.index
    dialog.close()

    dialog = _open(window, _truecolour())
    picked.clear()
    QTest.mouseClick(dialog.swatches["Mean colour"], Qt.LeftButton, Qt.ShiftModifier)
    ((value, secondary),) = picked
    assert secondary
    assert isinstance(value, tuple) and all(type(c) is int for c in value)
    dialog.close()


def test_copy_puts_the_report_on_the_clipboard(window):
    dialog = _open(window, _truecolour())
    dialog.copy_button.click()
    assert QApplication.clipboard().text() == image_stats.report_text(
        dialog.stats, dialog.header.text()
    )
    dialog.close()



def test_a_tiny_compute_teaches_no_rate(window):
    """A one-pixel selection's fixed cost would otherwise read as a huge
    per-pixel rate and grey every small image afterwards."""
    dialog = _open(window, _truecolour())
    rates = dict(dialog.rates)
    window.document.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    dialog.refresh_from_document()
    assert dialog.rates == rates
    dialog.close()


def test_a_stack_and_a_single_layer_keep_separate_rates(window):
    dialog = _open(window, _truecolour(layers=2))
    assert dialog._scope(window.document)[1] == ("truecolour", "stack")
    window._set_frame_view(True)
    assert dialog._scope(window.document)[1] == ("truecolour", "single")
    window._set_frame_view(False)
    dialog.close()


def test_out_of_date_swatches_pick_nothing(window):
    dialog = _open(window, _indexed())
    picked = []
    dialog.colour_chosen.connect(lambda value, secondary: picked.append(value))
    dialog.rates[("indexed", "stack")] = 1.0
    dialog.mark_stale()
    _settle(dialog)
    assert dialog.is_stale
    QTest.mouseClick(dialog.swatches["Most common"], Qt.LeftButton)
    assert picked == []
    assert not any(swatch.clickable for swatch in dialog.swatches.values())
    dialog.refresh_button.click()
    QTest.mouseClick(dialog.swatches["Most common"], Qt.LeftButton)
    assert picked == [dialog.stats.most_common.index]
    dialog.close()


def test_closing_the_last_image_clears_out_of_date(window):
    dialog = _open(window, _truecolour())
    dialog.rates[("truecolour", "single")] = 1.0
    dialog.mark_stale()
    _settle(dialog)
    assert dialog.is_stale
    window.close_file()
    dialog.refresh_from_document()
    assert not dialog.is_stale
    dialog.close()


def test_frame_view_with_a_selection_says_both(window):
    dialog = _open(window, _truecolour(layers=3))
    window._set_frame_view(True)
    window.document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    dialog.refresh_from_document()
    position = window.document.active_index + 1
    assert dialog.header.text() == f"Frame {position} of 3, selection, 4 visible pixels"
    window._set_frame_view(False)
    dialog.close()


def _focus_in_active_dialog(window, control: str):
    """Open the dialog, make it the active window and focus one control.

    A window shortcut is matched against the active window, so a test that
    leaves the main window active proves nothing."""
    dialog = _open(window, _truecolour())
    QApplication.setActiveWindow(dialog)
    QTest.qWaitForWindowExposed(dialog)
    widget = getattr(dialog, control)
    widget.setFocus()
    return dialog, widget


def test_it_is_a_tool_window_of_the_main_window(window):
    dialog = _open(window, _truecolour())
    assert dialog.windowType() == Qt.Tool
    assert dialog.parent() is window
    dialog.close()


@pytest.mark.parametrize("control", ["copy_button", "refresh_button"])
def test_a_tool_key_reaches_the_window_from_the_dialog(window, control):
    """As a plain dialog it was its own top-level window, so no window
    shortcut fired while it had focus, as it does after a swatch click."""
    window.select_tool("brush")
    dialog, widget = _focus_in_active_dialog(window, control)
    QTest.keyClick(widget, Qt.Key_P)
    assert window.canvas.tool.name == "pencil"
    dialog.close()


def test_ctrl_z_from_the_dialog_undoes_in_the_window(window):
    dialog, widget = _focus_in_active_dialog(window, "copy_button")
    window._actions["edit-select-all"].trigger()
    assert window.document.selection is not None
    widget.setFocus()
    QTest.keyClick(widget, Qt.Key_Z, Qt.ControlModifier)
    assert window.document.selection is None
    dialog.close()


@pytest.mark.parametrize(
    "key, modifier",
    [(Qt.Key_Return, Qt.NoModifier), (Qt.Key_Enter, Qt.KeypadModifier)],
    ids=["Return", "Enter"],
)
def test_return_stays_the_dialogs_and_leaves_the_selection_alone(window, key, modifier):
    """The window binds Return and Enter to Commit and Deselect; here they
    press the focused button."""
    dialog, widget = _focus_in_active_dialog(window, "copy_button")
    window._actions["edit-select-all"].trigger()
    clicks = []
    widget.clicked.connect(lambda: clicks.append(1))
    QTest.keyClick(widget, key, modifier)
    assert clicks == [1]
    assert window.document.selection is not None
    dialog.close()


def test_delete_in_the_dialog_does_not_erase_the_canvas_selection(window):
    dialog, widget = _focus_in_active_dialog(window, "copy_button")
    window._actions["edit-select-all"].trigger()
    pixels = window.document.layers[0].pixels.copy()
    QTest.keyClick(widget, Qt.Key_Delete)
    assert np.array_equal(window.document.layers[0].pixels, pixels)
    assert dialog.isVisible()
    dialog.close()


@pytest.mark.parametrize("letter, button", [("C", "copy_button"), ("R", "refresh_button")])
def test_its_mnemonics_beat_the_menu_bars(window, letter, button):
    """Alt+C is also the menu bar's Effe&cts once the window's keys reach the
    dialog; the dialog's own button must win."""
    dialog, widget = _focus_in_active_dialog(window, "refresh_button")
    clicks = []
    getattr(dialog, button).clicked.connect(lambda: clicks.append(letter))
    QTest.keyClick(widget, getattr(Qt, f"Key_{letter}"), Qt.AltModifier)
    popup = QApplication.activePopupWidget()
    if popup is not None:
        popup.close()
    assert popup is None
    QTest.qWait(300)  # a mnemonic clicks through animateClick's 100 ms timer
    assert clicks == [letter]
    assert dialog._pending_mnemonic is None
    dialog.close()


def test_an_alt_letter_the_dialog_does_not_use_still_opens_the_windows_menu(window):
    dialog, widget = _focus_in_active_dialog(window, "copy_button")
    QTest.keyClick(widget, Qt.Key_F, Qt.AltModifier)
    popup = QApplication.activePopupWidget()
    if popup is not None:
        popup.close()
    assert popup is not None and popup.title().replace("&", "") == "File"
    dialog.close()
