"""Channel Mixer editors, complete drafts, and the standard operation lifecycle."""

import numpy as np
import pytest
from ops_fixtures import multi_layer_rgba_doc, rgba_doc
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QSignalSpy, QTest
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QLabel

from daubed import preset_store
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.preview import LayersPreview, TransformPreview
from daubed.ops.channel_mixer import ChannelMixerOperation
from daubed.ui import preset_row
from daubed.ui.channel_mixer_dialog import ChannelMixerDialog
from daubed.ui.operation_dialog import OperationDialog


def _choose(combo, value):
    index = combo.findData(value)
    assert index >= 0
    combo.setCurrentIndex(index)


def _mode(dialog, value):
    _choose(dialog.fields["mode"], value)


def _visible(dialog):
    return {key for key, field in dialog.fields.items() if field.isVisibleTo(dialog)}


def _buttons(dialog):
    return dialog.findChild(QDialogButtonBox)


def _choose_preset(dialog, name):
    combo = dialog.preset_row.combo
    index = combo.findText(name)
    assert index >= 0
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def test_colour_matrix_has_labelled_percent_cells_and_identity_defaults(qapp):
    dialog = ChannelMixerDialog(ChannelMixerOperation())
    assert dialog.windowTitle() == "Channel Mixer..."
    assert dialog.preview_box is None
    assert dialog.fields["mode"].currentData() == "mix"
    assert [dialog.fields["mode"].itemText(i) for i in range(5)] == [
        "Mix", "Swap", "Copy", "Extract", "Invert",
    ]
    assert {label.text() for label in dialog.findChildren(QLabel) if label.isVisibleTo(dialog)} == {
        "Preset", "Mode", "Output", "Input weights", "Red (%)", "Green (%)", "Blue (%)",
        "Constant (%)", "Red", "Green", "Blue",
    }
    matrix = ("red", "green", "blue")
    for output in matrix:
        for term in (*matrix, "constant"):
            field = dialog.fields[f"{output}_{term}"]
            assert field.isVisibleTo(dialog) and field.isEnabled()
            assert (field.minimum(), field.maximum()) == (-200, 200)
            assert field.value() == (100 if term == output else 0)
    assert dialog.fields["red_blue"].accessibleName() == "Red output, blue input (%)"
    assert "original blue channel" in dialog.fields["red_blue"].toolTip()
    assert "percentage of 255" in dialog.fields["blue_constant"].toolTip()


def test_quick_modes_only_show_their_channels_and_keep_hidden_drafts(qapp):
    dialog = ChannelMixerDialog(ChannelMixerOperation())
    dialog.fields["red_green"].setValue(-73)
    _mode(dialog, "swap")
    assert dialog.fields["source"].currentText() == "Red"
    assert dialog.fields["destination"].currentText() == "Blue"
    _choose(dialog.fields["destination"], "green")
    for mode in ("copy", "extract", "invert", "swap"):
        _mode(dialog, mode)
        both = mode in ("copy", "swap")
        assert _visible(dialog) == (
            {"mode", "source", "destination"} if both else {"mode", "source"}
        )
        assert any(
            label.text() == "Destination" and label.isVisibleTo(dialog)
            for label in dialog.findChildren(QLabel)
        ) == both
    assert dialog.fields["destination"].currentData() == "green"
    _mode(dialog, "mix")
    assert not {"source", "destination"} & _visible(dialog)
    assert dialog.fields["red_green"].value() == -73
    assert dialog.values()["red_green"] == -73


def test_monochrome_switch_keeps_both_matrices_and_disables_only_luminosity(qapp):
    dialog = ChannelMixerDialog(ChannelMixerOperation())
    fields = dialog.fields
    luminosity = fields["preserve_luminosity"]
    assert luminosity.text() == "Preserve luminosity"
    assert luminosity.isEnabled() and not luminosity.isChecked()
    luminosity.setChecked(True)
    fields["green_blue"].setValue(-150)

    fields["monochrome"].setChecked(True)
    assert _visible(dialog) == {
        "mode", "monochrome", "preserve_luminosity", "grey_red", "grey_green", "grey_blue",
        "grey_constant",
    }
    assert [fields[f"grey_{term}"].value() for term in ("red", "green", "blue", "constant")] == [
        30, 59, 11, 0,
    ]
    assert luminosity.isChecked() and not luminosity.isEnabled()
    assert "would undo the Grey weights" in luminosity.toolTip()
    help_entry = next(
        e for e in dialog.help_button.current_entries() if e.label == luminosity.text()
    )
    assert "would undo the Grey weights" in help_entry.reason
    fields["grey_constant"].setValue(28)

    _mode(dialog, "copy")
    _mode(dialog, "mix")
    assert fields["grey_constant"].isVisibleTo(dialog) and fields["grey_constant"].value() == 28
    fields["monochrome"].setChecked(False)
    assert luminosity.isChecked() and luminosity.isEnabled()
    assert "would undo the Grey weights" not in luminosity.toolTip()
    assert fields["green_blue"].value() == -150
    assert dialog.values()["grey_constant"] == 28


def test_matrix_accepts_signed_typing_and_tabs_in_visible_row_order(qapp):
    dialog = ChannelMixerDialog(ChannelMixerOperation())
    dialog.show()
    qapp.setActiveWindow(dialog)
    try:
        field = dialog.fields["red_constant"]
        field.setFocus(Qt.TabFocusReason)
        QTest.keyClick(field, Qt.Key_A, Qt.ControlModifier)
        QTest.keyClicks(field, "-125")
        QTest.keyClick(field, Qt.Key_Tab)
        assert dialog.values()["red_constant"] == -125
        assert qapp.focusWidget() is dialog.fields["green_red"]

        field = dialog.fields["blue_constant"]
        field.setFocus(Qt.TabFocusReason)
        QTest.keyClick(field, Qt.Key_Tab)
        assert qapp.focusWidget() is dialog.fields["preserve_luminosity"]
    finally:
        dialog.close()


def test_opening_preview_and_toggle_cover_all_requested_layers(qapp):
    document = multi_layer_rgba_doc()
    operation = ChannelMixerOperation()
    operation.set_option("mode", "invert")
    operation.set_option("source", "blue")
    specs = []
    dialog = ChannelMixerDialog(operation, document, preview=specs.append, layers=[1, 0])
    assert len(specs) == 1 and isinstance(specs[0], LayersPreview)
    assert [part.layer_uid for part in specs[0].parts] == [layer.uid for layer in document.layers]
    rgb = np.array([[10, 40, 90]], dtype=np.uint8)
    for part in specs[0].parts:
        assert part.transform(rgb).tolist() == [[10, 40, 165]]

    assert dialog.preview_box.text() == "Preview" and dialog.preview_box.isChecked()
    dialog.preview_box.setChecked(False)
    _mode(dialog, "swap")
    _choose(dialog.fields["source"], "red")
    assert specs[-1] is None
    dialog.preview_box.setChecked(True)
    assert [part.transform(rgb).tolist() for part in specs[-1].parts] == [
        [[90, 40, 10]], [[90, 40, 10]],
    ]
    assert operation.option("mode") == "invert"


def test_a_partial_preset_sets_hidden_values_and_refreshes_preview_once(qapp, preset_dir):
    preset_store.save("Variant", "channel_mixer", {
        "mode": "copy", "source": "green", "grey_blue": -17,
    }, preset_dir)
    specs = []
    dialog = ChannelMixerDialog(ChannelMixerOperation(), rgba_doc(), preview=specs.append)
    dialog.fields["red_constant"].setValue(50)
    specs.clear()
    _choose_preset(dialog, "Variant")
    assert len(specs) == 1
    assert isinstance(specs[0], TransformPreview)
    assert specs[0].transform(np.array([[10, 40, 90]], dtype=np.uint8)).tolist() == [[10, 40, 40]]
    assert dialog.fields["mode"].currentData() == "copy"
    assert dialog.fields["source"].currentData() == "green"
    assert dialog.values()["red_constant"] == 50
    assert dialog.values()["grey_blue"] == -17 and "grey_blue" not in _visible(dialog)
    assert dialog.preset_row.combo.currentText() == "Variant"
    _choose(dialog.fields["source"], "blue")
    assert dialog.preset_row.combo.currentText() == "Custom"


def test_saved_preset_round_trips_the_whole_draft_and_defaults_reset_it(qapp, monkeypatch):
    operation = ChannelMixerOperation()
    first = ChannelMixerDialog(operation)
    first.fields["preserve_luminosity"].setChecked(True)
    first.fields["red_constant"].setValue(-24)
    first.fields["monochrome"].setChecked(True)
    first.fields["grey_blue"].setValue(75)
    _mode(first, "extract")
    _choose(first.fields["source"], "green")
    monkeypatch.setattr(preset_row, "ask_preset_name", lambda _parent: "Saved draft")
    assert first.preset_row.save_current()
    specs = []
    second = ChannelMixerDialog(operation, rgba_doc(), preview=specs.append)
    _choose_preset(second, "Saved draft")
    assert second.values() == first.values()
    assert _visible(second) == {"mode", "source"}

    specs.clear()
    _buttons(second).button(QDialogButtonBox.RestoreDefaults).click()
    assert len(specs) == 1
    assert second.values() == operation.options
    assert second.preset_row.combo.currentText() == "Custom"
    assert second.fields["mode"].currentData() == "mix"
    assert second.fields["red_constant"].value() == 0
    second.fields["monochrome"].setChecked(True)
    assert second.fields["grey_blue"].value() == 11


@pytest.mark.parametrize("reject_with_escape", [False, True], ids=["cancel", "escape"])
def test_window_clears_preview_and_only_accept_creates_an_undo_item(
    window, monkeypatch, reject_with_escape,
):
    def generated_dialog(_dialog):
        pytest.fail("Channel Mixer opened a generated dialog")

    answers = iter((False, True))
    previews = []
    results = []

    def interact(dialog):
        finished = QSignalSpy(dialog.finished)
        _mode(dialog, "swap")
        previews.append(window.canvas.preview)
        if next(answers):
            _buttons(dialog).button(QDialogButtonBox.Ok).click()
        elif reject_with_escape:
            QTest.keyClick(dialog, Qt.Key_Escape)
        else:
            _buttons(dialog).button(QDialogButtonBox.Cancel).click()
        results.extend(args[0] for args in finished)
        return dialog.result()

    monkeypatch.setattr(OperationDialog, "exec_", generated_dialog)
    monkeypatch.setattr(ChannelMixerDialog, "exec_", interact)
    before = np.array([[[10, 40, 90, 64]]], dtype=np.uint8)
    document = Document(Size(1, 1), PixelKind.RGBA8, [Layer(pixels=before.copy(), name="Sprite")])
    window._document = document

    window.run_operation("channel_mixer")
    assert isinstance(previews[-1], TransformPreview)
    assert window.canvas.preview is None
    assert document.history.undo_items() == ()
    np.testing.assert_array_equal(document.active_layer.pixels, before)
    assert window._operation("channel_mixer").option("mode") == "mix"
    assert results == [QDialog.Rejected]

    window.run_operation("channel_mixer")
    assert isinstance(previews[-1], TransformPreview)
    assert window.canvas.preview is None
    assert results == [QDialog.Rejected, QDialog.Accepted]
    assert [item.description for item in document.history.undo_items()] == ["Channel Mixer"]
    assert document.active_layer.pixels.tolist() == [[[90, 40, 10, 64]]]
    assert (
        ChannelMixerDialog(window._operation("channel_mixer")).fields["mode"].currentData()
        == "swap"
    )
    window._actions["edit-undo"].trigger()
    np.testing.assert_array_equal(document.active_layer.pixels, before)
    window._actions["edit-redo"].trigger()
    assert document.active_layer.pixels.tolist() == [[[90, 40, 10, 64]]]
