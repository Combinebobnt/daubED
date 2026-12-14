"""Threshold draft, keyboard, preview, preset and input histogram behaviour."""

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PyQt5.QtGui import QColor, QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QColorDialog, QDialog, QDialogButtonBox, QLabel

from daubed.core import threshold
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import LayersPreview, WindowPreview
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops.threshold import ThresholdOperation
from daubed.ui.custom_dialogs import dialog_for
from daubed.ui.threshold_dialog import ThresholdDialog


def _indexed(entries=None):
    if entries is None:
        entries = [(210, 210, 210, 255), (0, 0, 0, 0), (30, 30, 30, 255)]
    palette = Palette(np.array(entries, dtype=np.uint8))
    return Document(
        size=Size(3, 1), kind=PixelKind.INDEX8, palette=palette,
        layers=[Layer(np.array([[0, 1, 2]], dtype=np.uint8))],
    )


def _rgba():
    return Document(
        size=Size(3, 1),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(
                np.array(
                    [[(127, 127, 127, 255), (128, 128, 128, 255), (7, 6, 5, 0)]], dtype=np.uint8
                )
            )
        ],
    )


def _field(dialog, name):
    return dialog._resettable[name][1]


def _buttons(dialog):
    return dialog.findChild(QDialogButtonBox)


def _choose_source(dialog, source):
    field = _field(dialog, "source")
    field.setCurrentIndex(field.findData(source))


def _type_number(field, value):
    field.setFocus()
    QTest.keyClick(field, Qt.Key_A, Qt.ControlModifier)
    QTest.keyClicks(field, str(value))


@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Enter])
def test_refused_open_offers_preview_and_blocks_keyboard_acceptance_until_corrected(qapp, key):
    operation = ThresholdOperation()
    operation.set_option("low_index", 200)
    document = _indexed()
    assert operation.can_open(document).enabled
    received = []
    dialog = dialog_for(operation.dialog)(operation, document, preview=received.append)
    assert isinstance(dialog, ThresholdDialog)
    finished = []
    dialog.finished.connect(finished.append)
    dialog.show()
    try:
        assert dialog.preview_box is not None and dialog.preview_box.isChecked()
        assert received == [None]
        low = _field(dialog, "low_index")
        assert low.text() == "200" and dialog.values()["low_index"] == 200
        assert dialog.refusal.isVisible()
        assert "Below cutoff index 200" in dialog.refusal.text()
        assert "0 to 2" in dialog.refusal.text()
        ok = _buttons(dialog).button(QDialogButtonBox.Ok)
        assert not ok.isEnabled()
        QTest.keyClick(low, key)
        QTest.keyClick(dialog, key)
        assert dialog.isVisible() and finished == []

        _type_number(low, 2)
        QTest.keyClick(low, Qt.Key_Tab)
        assert low.text() == "2"
        assert ok.isEnabled() and not dialog.refusal.isVisible()
        assert isinstance(received[-1], WindowPreview)
        dialog.preview_box.click()
        assert received[-1] is None
        QTest.keyClick(dialog, key)
        assert finished == [QDialog.Accepted]
        assert dialog.values()["low_index"] == 2
        assert operation.option("low_index") == 200
    finally:
        dialog.close()


def test_an_accepted_auto_stays_a_sentinel_even_when_its_readout_is_an_index(qapp):
    dialog = ThresholdDialog(ThresholdOperation(), _indexed())
    dialog.show()
    try:
        assert _field(dialog, "low_index").text() == _field(dialog, "high_index").text() == "Auto"
        assert dialog._rows["low_index"].unit_label.text() == "Index 2"
        assert dialog._rows["high_index"].unit_label.text() == "Index 0"
        QTest.keyClick(dialog, Qt.Key_Return)
        assert dialog.result() == QDialog.Accepted
        values = dialog.values()
        assert (values["low_index"], values["high_index"]) == (-1, -1)
    finally:
        dialog.close()


def test_typing_the_cutoff_moves_the_marker_and_dragging_updates_the_same_draft(qapp):
    received = []
    dialog = ThresholdDialog(ThresholdOperation(), _rgba(), preview=received.append)
    dialog.adjustSize()
    dialog.layout().activate()
    view = dialog.histogram
    cutoff = _field(dialog, "cutoff")
    assert view.marker_level("cutoff") == 128
    _type_number(cutoff, 73)
    assert cutoff.value() == dialog.values()["cutoff"] == 73
    assert view.marker_level("cutoff") == 73
    assert isinstance(received[-1], WindowPreview)

    received.clear()
    y = view.height() - 3
    start = QPoint(round(view.x_for_level(73)), y)
    end = QPoint(round(view.x_for_level(165)), y)
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, start)
    try:
        # Offscreen cursor motion is not delivered reliably to a widget.
        move = QMouseEvent(
            QEvent.MouseMove, QPointF(end), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
        )
        QApplication.sendEvent(view, move)
    finally:
        QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, end)
    assert cutoff.value() == dialog.values()["cutoff"] == view.marker_level("cutoff") == 165
    assert len(received) == 1 and isinstance(received[0], WindowPreview)


def test_indexed_swatch_copy_keeps_literal_indices_and_refreshes_once(qapp):
    operation = ThresholdOperation()
    operation.set_option("low_colour", (3, 4, 5, 255))
    received = []
    document = _indexed()
    dialog = ThresholdDialog(operation, document, primary=1, secondary=2, preview=received.append)
    assert dialog.use_drawing_button.isEnabled()
    assert "palette indices" in dialog.use_drawing_button.toolTip()
    assert "truecolour" in _field(dialog, "low_colour").toolTip()
    assert not _field(dialog, "low_colour").isEnabled()
    assert _field(dialog, "low_colour").styleSheet() == ""
    assert _field(dialog, "low_index").isEnabled() and dialog.reset_buttons["low_index"].isEnabled()
    assert "default (Auto)" in dialog.reset_buttons["low_index"].toolTip()
    assert dialog._labels["low_index"].text() == "Below cutoff"
    assert dialog._labels["high_index"].text() == "At or above cutoff"
    assert any(
        "zero alpha makes pixels transparent" in label.text()
        for label in dialog.findChildren(QLabel)
    )

    received.clear()
    dialog.use_drawing_button.click()
    assert len(received) == 1 and isinstance(received[0], WindowPreview)
    assert dialog.values()["low_index"] == _field(dialog, "low_index").value() == 1
    assert dialog.values()["high_index"] == _field(dialog, "high_index").value() == 2
    assert "Transparent output" in dialog._rows["low_index"].unit_label.text()
    assert dialog.values()["low_colour"] == (3, 4, 5, 255)
    assert operation.option("low_index") == -1
    assert document.history.undo_items() == ()
    dialog.reset_buttons["low_index"].click()
    assert _field(dialog, "low_index").text() == "Auto"
    assert dialog.values()["low_index"] == -1 and dialog.values()["high_index"] == 2
    _buttons(dialog).button(QDialogButtonBox.RestoreDefaults).click()
    assert dialog.values() == operation.options


@pytest.mark.parametrize("swatches", [(None, 2), (1, None), (1, 200), ((4, 5, 6, 255), 2)])
def test_unavailable_or_wrong_kind_swatch_snapshots_are_disabled(qapp, swatches):
    dialog = ThresholdDialog(
        ThresholdOperation(), _indexed(), primary=swatches[0], secondary=swatches[1]
    )
    assert not dialog.use_drawing_button.isEnabled()
    assert "Both drawing swatches" in dialog.use_drawing_button.toolTip()


def test_rgb_swatch_copy_and_picker_never_use_or_offer_alpha(qapp, monkeypatch):
    operation = ThresholdOperation()
    operation.set_option("low_index", 200)
    received = []
    dialog = ThresholdDialog(
        operation,
        _rgba(),
        primary=(4, 5, 6, 120),
        secondary=(200, 201, 202, 0),
        preview=received.append,
    )
    assert _buttons(dialog).button(QDialogButtonBox.Ok).isEnabled()
    low_index = _field(dialog, "low_index")
    assert not low_index.isEnabled() and "indexed images" in low_index.toolTip()
    assert not dialog.reset_buttons["low_index"].isEnabled()
    assert "ignoring drawing alpha" in dialog.use_drawing_button.toolTip()
    received.clear()
    dialog.use_drawing_button.click()
    assert len(received) == 1 and isinstance(received[0], WindowPreview)
    assert dialog.values()["low_colour"] == (4, 5, 6, 255)
    assert dialog.values()["high_colour"] == (200, 201, 202, 255)
    low_colour = _field(dialog, "low_colour")
    assert low_colour.text() == "#040506"
    picker_calls = []

    def choose(initial, parent, title, options=QColorDialog.ColorDialogOptions()):
        picker_calls.append((initial.getRgb(), options))
        return QColor(1, 2, 3, 4)

    monkeypatch.setattr(QColorDialog, "getColor", choose)
    low_colour.click()
    [(initial, options)] = picker_calls
    assert initial == (4, 5, 6, 255) and not options & QColorDialog.ShowAlphaChannel
    assert dialog.values()["low_colour"] == (1, 2, 3, 255)
    assert low_colour.text() == "#010203"
    _buttons(dialog).button(QDialogButtonBox.RestoreDefaults).click()
    assert dialog.values() == operation.options


def test_source_explanation_and_help_explain_alpha_and_cutoff_direction(qapp):
    dialog = ThresholdDialog(ThresholdOperation(), _rgba())
    assert "stay unchanged" in dialog.source_hint.text()
    assert "Below goes left; at or above goes right" in dialog.histogram.toolTip()
    assert "Rec.601" in _field(dialog, "source").toolTip()
    _choose_source(dialog, "alpha")
    assert "fully transparent pixels" in dialog.source_hint.text()
    assert "opaque colour" in dialog.source_hint.text()
    dialog.help_button.click()
    try:
        popup = dialog.help_button.popup
        text = popup.browser.toPlainText()
        assert "Alpha includes them and writes opaque colours" in text
        assert "The cutoff itself and higher levels" in text
        assert "Index outputs are only used on indexed images." in text
    finally:
        dialog.help_button.popup.close()


def test_preset_round_trip_keeps_auto_and_uses_the_receiving_palettes_extrema(qapp, monkeypatch):
    monkeypatch.setattr("daubed.ui.preset_row.ask_preset_name", lambda _: "Alpha mask")
    dialog = ThresholdDialog(ThresholdOperation(), _indexed())
    _choose_source(dialog, "alpha")
    _field(dialog, "cutoff").setValue(77)
    _field(dialog, "high_index").setValue(0)
    assert dialog.preset_row.save_current()

    palette = [(15, 15, 15, 255), (80, 80, 80, 0), (220, 220, 220, 255)]
    received = []
    reopened = ThresholdDialog(ThresholdOperation(), _indexed(palette), preview=received.append)
    combo = reopened.preset_row.combo
    row = combo.findText("Alpha mask")
    assert row > 0
    received.clear()
    combo.setCurrentIndex(row)
    combo.activated.emit(row)
    values = reopened.values()
    assert (values["source"], values["cutoff"], values["low_index"], values["high_index"]) == (
        "alpha",
        77,
        -1,
        0,
    )
    assert reopened._rows["low_index"].unit_label.text() == "Index 0"
    assert reopened.histogram.marker_level("cutoff") == 77
    assert len(received) == 1 and isinstance(received[0], WindowPreview)


def test_macro_edit_without_document_keeps_both_kinds_editable(qapp):
    dialog = ThresholdDialog(ThresholdOperation())
    assert dialog.preview_box is None and dialog.histogram.isHidden()
    assert _field(dialog, "low_colour").isEnabled() and _field(dialog, "low_index").isEnabled()
    assert not dialog.use_drawing_button.isEnabled()
    assert _buttons(dialog).button(QDialogButtonBox.Ok).isEnabled()


def test_indexed_plot_uses_only_selected_active_input_even_with_a_grouped_preview(
    qapp, monkeypatch
):
    palette = Palette(np.array([
        [210, 210, 210, 255], [0, 0, 0, 0], [30, 30, 30, 64],
        [70, 70, 70, 255], [199, 199, 199, 255],
    ], dtype=np.uint8))
    document = Document(
        Size(6, 1),
        PixelKind.INDEX8,
        [
            Layer(np.full((1, 6), 4, dtype=np.uint8)),
            Layer(np.array([[4, 0, 3, 1, 2, 4]], dtype=np.uint8)),
        ],
        palette=palette,
        active_index=1,
        selection=Selection.from_mask(Rect(1, 0, 4, 1), np.array([[True, False, True, True]])),
    )
    scans = []
    count = threshold.count_active_indices

    def count_once(doc):
        scans.append(doc)
        return count(doc)

    monkeypatch.setattr(threshold, "count_active_indices", count_once)
    received = []
    dialog = ThresholdDialog(ThresholdOperation(), document, layers=(0, 1), preview=received.append)
    assert isinstance(received[0], LayersPreview)
    assert [part.layer_uid for part in received[0].parts] == [
        layer.uid for layer in document.layers
    ]
    assert "Active layer input" in dialog.source_hint.text()
    counts = np.zeros(256)
    counts[[30, 210]] = 1
    np.testing.assert_array_equal(dialog.histogram.counts, counts)
    _choose_source(dialog, "alpha")
    assert "Output opacity comes from the chosen indices" in dialog.source_hint.text()
    counts.fill(0)
    counts[[0, 64, 255]] = 1
    np.testing.assert_array_equal(dialog.histogram.counts, counts)
    assert len(scans) == 1 and scans[0] is document


def test_float_histogram_bins_are_cached_by_source_and_unaffected_by_cutoff_or_output(
    qapp, monkeypatch
):
    pixels = np.array([[
        (15, 15, 15, 255), (127, 127, 127, 255), (50, 40, 30, 0),
        (100, 100, 100, 255), (128, 128, 128, 64),
    ]], dtype=np.uint8)
    document = Document(
        Size(5, 1),
        PixelKind.RGBA8,
        [Layer(pixels)],
        selection=Selection.from_coverage(
            Rect(1, 0, 4, 1), np.array([[128, 255, 0, 255]], dtype=np.uint8)
        ),
    )
    scans, requests = [], []
    count_levels = threshold.count_truecolour_levels
    cached_counts = threshold.ThresholdHistogramCache.counts

    def scan(doc, source, *, max_samples):
        assert max_samples is None  # Small selections keep every covered input.
        scans.append(source)
        return count_levels(doc, source, max_samples=max_samples)

    def request(cache, source):
        requests.append(source)
        return cached_counts(cache, source)

    monkeypatch.setattr(threshold, "count_truecolour_levels", scan)
    monkeypatch.setattr(threshold.ThresholdHistogramCache, "counts", request)
    dialog = ThresholdDialog(
        ThresholdOperation(), document, primary=(8, 9, 10, 255), secondary=(12, 13, 14, 255)
    )
    luma = np.zeros(256)
    luma[[127, 128]] = [128 / 255, 1]
    np.testing.assert_array_equal(dialog.histogram.counts, luma)
    _field(dialog, "cutoff").setValue(200)
    dialog.use_drawing_button.click()
    assert scans == requests == ["luma"]
    np.testing.assert_array_equal(dialog.histogram.counts, luma)

    _choose_source(dialog, "alpha")
    alpha = np.zeros(256)
    alpha[[0, 64, 255]] = [1, 1, 128 / 255]
    np.testing.assert_array_equal(dialog.histogram.counts, alpha)
    assert dialog.histogram.marker_level("cutoff") == 200
    _choose_source(dialog, "luma")
    np.testing.assert_array_equal(dialog.histogram.counts, luma)
    assert scans == ["luma", "alpha"] and requests == ["luma", "alpha", "luma"]


def test_large_plot_reports_sampling_but_preview_classifies_unsampled_pixels(qapp, monkeypatch):
    monkeypatch.setattr("daubed.ui.threshold_dialog.PLOT_SAMPLE_LIMIT", 256)
    size = Size(513, 513)
    pixels = np.full((size.h, size.w, 4), (127, 127, 127, 255), dtype=np.uint8)
    pixels[1, 1] = (128, 128, 128, 255)
    document = Document(size, PixelKind.RGBA8, [Layer(pixels)])
    received = []
    dialog = ThresholdDialog(ThresholdOperation(), document, preview=received.append)
    assert "Active layer input (sampled)" in dialog.source_hint.text()
    assert dialog.histogram.counts.sum() == pytest.approx(256)
    assert dialog.histogram.counts[128] == 0
    [preview] = received
    assert preview.render(Rect(1, 1, 1, 1)).tolist() == [[[255, 255, 255, 255]]]


def test_window_cancels_the_draft_and_undo_does_not_forget_an_accepted_cutoff(
    window, tmp_path, monkeypatch
):
    path = tmp_path / "ramp.png"
    png_doc.save(_rgba(), path)
    window.load_path(path)
    document = window.document
    before = document.active_layer.pixels.copy()
    operation = window._operation("threshold")
    opened = []
    actions = iter([(99, Qt.Key_Escape), (129, Qt.Key_Return), (None, Qt.Key_Escape)])

    def drive(dialog):
        opened.append((dialog.values()["cutoff"], window.canvas.preview))
        value, key = next(actions)

        def edit_and_close():
            if value is not None:
                _type_number(_field(dialog, "cutoff"), value)
            QTest.keyClick(dialog, key)
            if dialog.isVisible():
                dialog.reject()  # A broken keyboard path must fail, not leave exec_ waiting.

        QTimer.singleShot(0, edit_and_close)
        return QDialog.exec_(dialog)

    monkeypatch.setattr(ThresholdDialog, "exec_", drive)
    window.run_operation("threshold")
    assert window.canvas.preview is None and document.history.undo_items() == ()
    np.testing.assert_array_equal(document.active_layer.pixels, before)
    assert operation.option("cutoff") == 128

    window.run_operation("threshold")
    assert window.canvas.preview is None and operation.option("cutoff") == 129
    assert [item.description for item in document.history.undo_items()] == ["Threshold"]
    after = before.copy()
    after[0, :2, :3] = 0
    np.testing.assert_array_equal(document.active_layer.pixels, after)
    window.undo()
    np.testing.assert_array_equal(document.active_layer.pixels, before)
    window.run_operation("threshold")
    assert [value for value, _ in opened] == [128, 128, 129]
    assert all(isinstance(spec, WindowPreview) for _, spec in opened)
    window.redo()
    np.testing.assert_array_equal(document.active_layer.pixels, after)
