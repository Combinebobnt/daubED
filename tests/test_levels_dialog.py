"""`LevelsDialog` and the `HistogramView` it draws with.

The dialog is built through `dialog_for(LevelsOperation.dialog)` wherever
the key matters, so the one-word `dialog = "levels"` on the operation is
what these tests stand on: without it the lookup raises before a marker
exists to drag.
"""

from __future__ import annotations

import numpy as np
import pytest
from ops_fixtures import indexed_doc, rgba_doc
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QColor, QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QDialogButtonBox

from daubed import preset_store
from daubed.core.histogram import channel_histograms, mapped_histogram
from daubed.core.levels import luts_from_values
from daubed.core.preview import TransformPreview
from daubed.ops.levels import LevelsOperation
from daubed.ui import preset_row
from daubed.ui.custom_dialogs import dialog_for
from daubed.ui.histogram_view import HistogramView
from daubed.ui.levels_dialog import LevelsDialog, gamma_for_marker, gamma_marker_level

PROBE = np.array([[10, 10, 10]], dtype=np.uint8)


class _Spy:
    def __init__(self):
        self.specs = []

    def __call__(self, spec):
        self.specs.append(spec)

    @property
    def last(self):
        return self.specs[-1]


def _open(document=None, operation=None, spy=None, **extra):
    """Build the dialog the way `run_operation` does, by the operation's key."""
    operation = operation or LevelsOperation()
    dialog = dialog_for(operation.dialog)(operation, document, None, preview=spy, **extra)
    dialog.adjustSize()
    dialog.layout().activate()
    return dialog


def _drag(view: HistogramView, start_level: float, end_level: float) -> None:
    y = view.height() - 3
    start = QPoint(round(view.x_for_level(start_level)), y)
    end = QPoint(round(view.x_for_level(end_level)), y)
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, start)
    # Sent directly: `QTest.mouseMove` moves the real cursor, which reaches no
    # widget that has not been shown.
    move = QMouseEvent(QEvent.MouseMove, QPointF(end), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(view, move)
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, end)


# ----------------------------------------------------------------------
# The named control
# ----------------------------------------------------------------------


def test_dragging_the_input_black_marker_previews_and_stores_the_new_point(qapp):
    """The positive control for the histogram markers.

    A real press, move and release on the input histogram's black marker,
    from level 0 to level 10. The preview callable must be handed a spec
    whose transform takes the probe `(10, 10, 10)` to black, and `values()`
    must hold the moved point.
    """
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy)
    assert dialog.input_view.width() > 256

    _drag(dialog.input_view, 0, 10)

    assert isinstance(spy.last, TransformPreview)
    assert spy.last.transform(PROBE).tolist() == [[0, 0, 0]]
    assert dialog.values()["rgb_in_black"] == 10


# ----------------------------------------------------------------------
# The seam
# ----------------------------------------------------------------------


def test_the_levels_key_names_this_dialog():
    assert LevelsOperation.dialog == "levels"
    assert dialog_for("levels") is LevelsDialog


def test_running_levels_opens_the_hand_built_dialog_and_applies_on_accept(
    window, monkeypatch
):
    import daubed.ui.operation_dialog as operation_dialog

    def refuse(self):
        raise AssertionError("the generated dialog was opened")

    def accept(self):
        self._set("in_black", 30)
        return QDialog.Accepted

    monkeypatch.setattr(operation_dialog.OperationDialog, "exec_", refuse)
    monkeypatch.setattr(LevelsDialog, "exec_", accept)
    document = indexed_doc()
    window._document = document
    window.run_operation("levels")

    assert np.asarray(document.palette.entries)[1].tolist() == [11, 23, 34, 64]
    assert [item.description for item in document.history.undo_items()] == ["Levels"]
    assert window.canvas.preview is None
    assert window._operation("levels").option("rgb_in_black") == 30


def test_ctrl_l_and_the_menu_row_both_open_the_levels_dialog(window, tmp_path, monkeypatch):
    """Ctrl+L through Qt's shortcut dispatch, which a direct trigger skips."""
    from daubed.io import png_doc

    opened = []

    def reject(self):
        opened.append(type(self))
        return QDialog.Rejected

    monkeypatch.setattr(LevelsDialog, "exec_", reject)
    path = tmp_path / "indexed.png"
    png_doc.save(indexed_doc(), path)
    window.load_path(path)

    window._operation_actions["levels"].trigger()
    assert opened == [LevelsDialog]

    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_L, Qt.ControlModifier)

    assert opened == [LevelsDialog, LevelsDialog]
    assert window.document.history.undo_items() == ()


def test_cancel_after_an_edit_records_nothing_and_a_reopen_after_undo_keeps_the_accepted(
    window, monkeypatch
):
    """Cancel clears the pushed preview with no undo item; after an accepted
    run and Ctrl+Z, the next dialog still opens on the accepted values."""
    answers = iter([QDialog.Rejected, QDialog.Accepted, QDialog.Rejected])
    previews, opened_on = [], []

    def exec_(self):
        opened_on.append(self.values()["rgb_in_black"])
        self._edit("in_black", 30)
        previews.append(window.canvas.preview)
        return next(answers)

    monkeypatch.setattr(LevelsDialog, "exec_", exec_)
    document = indexed_doc()
    window._document = document
    before = np.asarray(document.palette.entries).copy()

    window.run_operation("levels")
    assert isinstance(previews[0], TransformPreview)
    assert window.canvas.preview is None
    assert document.history.undo_items() == ()
    np.testing.assert_array_equal(np.asarray(document.palette.entries), before)

    window.run_operation("levels")
    assert [item.description for item in document.history.undo_items()] == ["Levels"]
    window._actions["edit-undo"].trigger()
    np.testing.assert_array_equal(np.asarray(document.palette.entries), before)

    window.run_operation("levels")
    assert opened_on == [0, 0, 30]


def test_a_reopened_dialog_starts_from_the_last_accepted_values(qapp):
    operation = LevelsOperation()
    operation.set_option("green_gamma", 1.4)
    operation.set_option("rgb_out_white", 200)
    dialog = _open(rgba_doc(), operation)
    assert dialog.fields["out_white"].value() == 200
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("green"))
    assert dialog.fields["gamma"].value() == pytest.approx(1.4)


def test_the_preview_is_pushed_on_open_before_any_edit(qapp):
    operation = LevelsOperation()
    operation.set_option("rgb_in_black", 10)
    spy = _Spy()
    _open(rgba_doc(), operation, spy)
    assert len(spy.specs) == 1
    assert spy.last.transform(PROBE).tolist() == [[0, 0, 0]]


def test_no_document_and_no_preview_still_builds(qapp):
    dialog = _open()
    assert dialog.input_view.counts.sum() == 0


def test_the_dialog_fits_the_same_width_cap_as_a_generated_one(qapp):
    """The generated dialogs' 500 pixel cap, applied here by hand, since the
    registry walk that enforces it builds only the generated dialog."""
    assert _open(rgba_doc()).sizeHint().width() <= 500


# ----------------------------------------------------------------------
# Markers and fields
# ----------------------------------------------------------------------


def test_the_input_markers_refuse_to_cross(qapp):
    dialog = _open(rgba_doc())
    dialog._set("in_white", 100)
    dialog._refresh()
    _drag(dialog.input_view, 0, 200)
    assert dialog.values()["rgb_in_black"] == 99
    _drag(dialog.input_view, 100, 5)
    assert dialog.values()["rgb_in_white"] == 100


def test_the_output_markers_may_cross_since_that_inverts(qapp):
    dialog = _open(rgba_doc())
    _drag(dialog.output_view, 0, 255)
    assert dialog.values()["rgb_out_black"] == 255
    assert dialog.values()["rgb_out_white"] == 255
    _drag(dialog.output_view, 255, 0)
    values = dialog.values()
    assert (values["rgb_out_black"], values["rgb_out_white"]) in ((255, 0), (0, 255))


def test_a_gamma_drag_is_rounded_before_it_is_previewed(qapp):
    """What is previewed is what `set_option` will commit: gamma on its
    stored grid, never the raw drag value."""
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy)
    _drag(dialog.input_view, 127.5, 64)
    gamma = dialog.values()["rgb_gamma"]
    assert gamma == round(gamma, 2)
    # A drag toward black brightens, which is a gamma below 1 by this numbering.
    assert gamma < 1.0
    assert luts_from_values(dialog.values())[0][128] > 128
    committed = LevelsOperation()
    for name, value in dialog.values().items():
        committed.set_option(name, value)
    assert committed.option("rgb_gamma") == gamma
    rgb = np.arange(256, dtype=np.uint8).repeat(3).reshape(-1, 3)
    expected = luts_from_values(committed.options)
    assert np.array_equal(spy.last.transform(rgb), expected.T)


def test_a_typed_three_decimal_gamma_shows_previews_and_commits_on_two(qapp):
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy)
    dialog.fields["gamma"].setValue(1.234)

    assert dialog.fields["gamma"].value() == pytest.approx(1.23)
    assert dialog.values()["rgb_gamma"] == pytest.approx(1.23)
    committed = LevelsOperation()
    for name, value in dialog.values().items():
        committed.set_option(name, value)
    assert committed.option("rgb_gamma") == pytest.approx(1.23)
    rgb = np.arange(256, dtype=np.uint8).repeat(3).reshape(-1, 3)
    expected = luts_from_values({**committed.options, "rgb_gamma": 1.23})
    assert np.array_equal(spy.last.transform(rgb), expected.T)


def test_the_gamma_arrows_step_a_tenth_and_typing_keeps_the_shown_grid(qapp):
    """One arrow, wheel notch or key press moves gamma by 0.1, not 0.01; the
    showing numbering's 0.01 grid still holds for what is typed."""
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy)
    field = dialog.fields["gamma"]
    assert field.singleStep() == pytest.approx(0.1)
    assert field.decimals() == 2

    field.stepUp()
    assert dialog.values()["rgb_gamma"] == pytest.approx(1.1)
    field.stepDown()
    field.stepDown()
    assert dialog.values()["rgb_gamma"] == pytest.approx(0.9)

    field.setValue(1.23)
    assert dialog.values()["rgb_gamma"] == pytest.approx(1.23)


@pytest.mark.parametrize("numbering", ["paintnet", "photoshop"])
def test_opening_on_a_four_decimal_gamma_writes_nothing(qapp, numbering):
    """0.9091 is off the 3-decimal grid, so a box that re-rounded and emitted
    while being built would store something else, and under the Photoshop
    numbering would read its own number back as typed and flip the curve."""
    operation = LevelsOperation()
    operation.set_option("rgb_gamma", 0.9091)
    spy = _Spy()
    dialog = _open(rgba_doc(), operation, spy, gamma_numbering=numbering)
    dialog.accept()
    assert dialog.values()["rgb_gamma"] == 0.9091
    assert len(spy.specs) == 1


def test_the_photoshop_numbering_brightens_above_one(qapp):
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy, gamma_numbering="photoshop")
    field = dialog.fields["gamma"]
    assert dialog.gamma_numbering == "photoshop"

    field.setValue(2.0)
    assert dialog.values()["rgb_gamma"] == 0.5
    assert luts_from_values(dialog.values())[0][128] > 128
    rgb = np.arange(256, dtype=np.uint8).repeat(3).reshape(-1, 3)
    assert spy.last.transform(rgb)[128][0] > 128
    assert field.cleanText() == "2.00"

    field.setValue(1.0)
    field.stepUp()
    assert dialog.values()["rgb_gamma"] == round(1 / 1.1, 4)
    assert field.cleanText() == "1.10"


def test_a_photoshop_numbered_left_drag_shows_above_one_and_brightens(qapp):
    dialog = _open(rgba_doc(), gamma_numbering="photoshop")
    _drag(dialog.input_view, 127.5, 64)
    shown = dialog.fields["gamma"].value()
    assert shown > 1.0
    assert shown == round(shown, 2)
    assert luts_from_values(dialog.values())[0][128] > 128


def test_the_photoshop_numbering_relabels_the_gamma_tips(qapp):
    dialog = _open(rgba_doc(), gamma_numbering="photoshop")
    field = dialog.fields["gamma"]
    assert "Above 1 brightens the midtones" in field.toolTip()
    assert field.statusTip() == "Above 1 brightens the midtones, below 1 darkens them."
    assert dialog.reset_buttons["gamma"].accessibleName() == (
        "Reset RGB input gamma to default (1.00)"
    )
    dialog.help_button.click()
    text = dialog.help_button.popup.browser.toPlainText()
    assert "Above 1 brightens the midtones, below 1 darkens them." in text
    assert "0.10 to 10.00, default 1.00" in text
    dialog.reject()
    dialog.deleteLater()


def test_the_default_numbering_keeps_the_paint_net_tips(qapp):
    dialog = _open(rgba_doc(), gamma_numbering="no-such-numbering")
    assert dialog.gamma_numbering == "paintnet"
    assert "Above 1 darkens the midtones" in dialog.fields["gamma"].toolTip()


@pytest.mark.parametrize(
    "stored, text",
    [(0.81, "1.235"), (0.11, "9.09"), (0.73, "1.370"), (0.5, "2.00")],
)
def test_a_gamma_off_the_photoshop_grid_shows_three_decimals_and_is_kept(
    qapp, stored, text
):
    """Made under the other numbering: shown closer than two decimals could,
    and left exactly as stored by an OK with no edit."""
    operation = LevelsOperation()
    operation.set_option("rgb_gamma", stored)
    dialog = _open(rgba_doc(), operation, gamma_numbering="photoshop")
    assert dialog.fields["gamma"].cleanText() == text
    dialog.accept()
    assert dialog.values()["rgb_gamma"] == stored


def test_the_gamma_marker_sits_where_its_level_maps_to_half_way():
    assert gamma_marker_level(0, 255, 1.0) == 127.5
    assert gamma_marker_level(0, 255, 0.5) == 63.75
    assert gamma_marker_level(0, 255, 2.0) == pytest.approx(255 * 0.5**0.5)
    assert gamma_marker_level(55, 255, 1.0) == 155.0
    assert gamma_for_marker(0, 255, 63.75) == pytest.approx(0.5)
    assert gamma_for_marker(0, 255, 127.5) == pytest.approx(1.0)


def test_a_field_edit_lands_on_the_showing_channel(qapp):
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy)
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("red"))
    dialog.fields["out_white"].setValue(128)
    assert dialog.values()["red_out_white"] == 128
    assert dialog.values()["rgb_out_white"] == 255
    assert spy.last.transform(np.array([[255, 255, 255]], dtype=np.uint8)).tolist() == [
        [128, 255, 255]
    ]


def test_switching_channel_shows_that_channels_values(qapp):
    operation = LevelsOperation()
    operation.set_option("blue_in_black", 40)
    dialog = _open(rgba_doc(), operation)
    assert dialog.fields["in_black"].value() == 0
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("blue"))
    assert dialog.fields["in_black"].value() == 40
    assert dialog.input_view.marker_level("in_black") == 40


def test_switching_channel_retints_both_bars(qapp):
    from daubed.ui.levels_dialog import CHANNEL_TINTS

    dialog = _open(rgba_doc())
    assert dialog.input_view._tint is None and dialog.output_view._tint is None
    for channel in ("red", "green", "blue"):
        dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData(channel))
        for view in (dialog.input_view, dialog.output_view):
            assert view._tint.rgb() == CHANNEL_TINTS[channel].rgb(), channel
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("rgb"))
    assert dialog.input_view._tint is None and dialog.output_view._tint is None


def test_restore_defaults_resets_every_value_and_pushes_the_preview(qapp):
    from PyQt5.QtWidgets import QDialogButtonBox

    operation = LevelsOperation()
    operation.set_option("red_in_black", 40)
    operation.set_option("rgb_gamma", 3.0)
    spy = _Spy()
    dialog = _open(rgba_doc(), operation, spy)
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
    defaults = {option.name: option.default for option in operation.options_schema()}
    assert dialog.values() == defaults
    assert spy.last.transform(PROBE).tolist() == PROBE.tolist()
    assert dialog.fields["gamma"].value() == 1.0


#: Every one of the twenty knobs off its default, outputs reversed.
LEVELS_EDITED = {
    "in_black": 20,
    "gamma": 1.7,
    "in_white": 200,
    "out_black": 230,
    "out_white": 15,
}
LEVELS_DEFAULTS = {"in_black": 0, "gamma": 1.0, "in_white": 255, "out_black": 0, "out_white": 255}


def _edited_levels():
    operation = LevelsOperation()
    for channel in ("rgb", "red", "green", "blue"):
        for knob, value in LEVELS_EDITED.items():
            operation.set_option(f"{channel}_{knob}", value)
    return operation


@pytest.mark.parametrize("channel", ["rgb", "red", "green", "blue"])
@pytest.mark.parametrize("knob", sorted(LEVELS_DEFAULTS))
def test_a_reset_puts_one_knob_on_the_showing_channel_back(qapp, channel, knob):
    """Only that channel's knob changes; field, markers, both histograms and
    the preview follow. Positive control: name the knob on RGB when the
    button is built rather than when it is pressed."""
    spy = _Spy()
    document = rgba_doc()
    dialog = _open(document, _edited_levels(), spy)
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData(channel))
    before = dialog.values()
    pushed = len(spy.specs)

    dialog.reset_buttons[knob].click()

    name = f"{channel}_{knob}"
    assert dialog.values() == {**before, name: LEVELS_DEFAULTS[knob]}
    assert dialog.fields[knob].value() == pytest.approx(LEVELS_DEFAULTS[knob])
    assert len(spy.specs) == pushed + 1
    rgb = np.arange(256, dtype=np.uint8).repeat(3).reshape(-1, 3)
    assert np.array_equal(spy.last.transform(rgb), luts_from_values(dialog.values()).T)
    view = dialog.input_view if knob in ("in_black", "in_white") else dialog.output_view
    if knob != "gamma":
        assert view.marker_level(knob) == LEVELS_DEFAULTS[knob]
    if channel != "rgb":
        c = ("red", "green", "blue").index(channel)
        final = luts_from_values(dialog.values())[c]
        expected = mapped_histogram(channel_histograms(document)[c], final)
        assert np.array_equal(dialog.output_view.counts, expected)


def test_a_reset_button_is_named_for_the_showing_channel(qapp):
    dialog = _open(rgba_doc(), _edited_levels())
    assert dialog.reset_buttons["in_black"].accessibleName() == (
        "Reset RGB input black to default (0)"
    )
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("red"))
    names = {knob: button.accessibleName() for knob, button in dialog.reset_buttons.items()}
    assert names == {
        "in_black": "Reset Red input black to default (0)",
        "gamma": "Reset Red input gamma to default (1.00)",
        "in_white": "Reset Red input white to default (255)",
        "out_black": "Reset Red output black to default (0)",
        "out_white": "Reset Red output white to default (255)",
    }


def test_a_reset_leaves_a_presets_crossed_inputs_as_they_are(qapp, preset_dir):
    """A preset may cross a channel's inputs; resetting one leaves the other
    exactly where the preset put it rather than repairing it."""
    preset_store.save("Crossed", "levels", {"red_in_black": 200, "red_in_white": 50}, preset_dir)
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy)
    _choose_preset(dialog, "Crossed")
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("red"))
    dialog.reset_buttons["in_white"].click()
    assert (dialog.values()["red_in_black"], dialog.values()["red_in_white"]) == (200, 255)
    dialog.reset_buttons["in_black"].click()
    assert (dialog.values()["red_in_black"], dialog.values()["red_in_white"]) == (0, 255)
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM


def test_an_unchanged_reset_pushes_nothing_but_replaces_typed_text(qapp):
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy)
    gamma = dialog.fields["gamma"]
    gamma.lineEdit().setText("2.50")
    assert gamma.text() == "2.50"
    pushed = len(spy.specs)
    dialog.reset_buttons["gamma"].click()
    assert len(spy.specs) == pushed
    assert gamma.text() == "1.00" and dialog.values()["rgb_gamma"] == 1.0


@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space])
def test_a_focused_levels_reset_takes_its_key_without_accepting(qapp, key):
    dialog = _open(rgba_doc(), _edited_levels())
    dialog.show()
    QApplication.setActiveWindow(dialog)
    QTest.qWaitForWindowExposed(dialog)
    button = dialog.reset_buttons["out_white"]
    button.setFocus(Qt.TabFocusReason)
    modifiers = Qt.KeypadModifier if key == Qt.Key_Enter else Qt.NoModifier
    QTest.keyClick(button, key, modifiers)
    assert dialog.values()["rgb_out_white"] == 255
    assert dialog.isVisible() and dialog.result() == QDialog.Rejected
    dialog.close()


def _three_ranges():
    """A truecolour image whose channels each span a different range, and
    whose spread is wide enough that all six points are interior levels."""
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    rng = np.random.default_rng(11)
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    for channel, (low, high) in enumerate(((30, 200), (10, 120), (100, 250))):
        pixels[:, :, channel] = rng.integers(low, high + 1, size=(16, 16))
    pixels[:, :, 3] = 255
    return Document(
        size=Size(16, 16), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def test_auto_then_ok_gives_exactly_what_the_auto_level_command_does(window, monkeypatch):
    """Through `run_operation`, with a master left off its defaults before
    Auto is pressed. Revert Auto to write only the six derived points: the
    master survives into the commit and the pixels differ."""
    from daubed.ops.auto_level import AutoLevelOperation

    def press_auto_then_ok(self):
        self.auto_actions["auto_level"].trigger()
        return QDialog.Accepted

    monkeypatch.setattr(LevelsDialog, "exec_", press_auto_then_ok)
    window._operation("levels").set_option("rgb_gamma", 2.0)
    window._operation("levels").set_option("rgb_out_white", 200)
    document = _three_ranges()
    reference = _three_ranges()
    window._document = document

    window.run_operation("levels")
    assert AutoLevelOperation().apply(reference, {}) is True

    np.testing.assert_array_equal(document.layers[0].pixels, reference.layers[0].pixels)


def test_auto_writes_the_derived_points_and_pushes_a_fresh_preview(qapp):
    from daubed.core.levels import auto_values

    document = _three_ranges()
    spy = _Spy()
    dialog = _open(document, spy=spy)
    opened = len(spy.specs)
    expected = auto_values(channel_histograms(document))

    dialog.auto_actions["auto_level"].trigger()

    assert dialog.values()["red_in_black"] == expected["red_in_black"]
    assert 30 <= dialog.values()["red_in_black"] < 40
    assert len(spy.specs) == opened + 1
    assert isinstance(spy.last, TransformPreview)


def test_auto_moves_the_showing_channels_markers_to_the_derived_points(qapp):
    """Pressed with Red showing: its markers jump at once, not only after a
    channel switch, and each channel's markers match Auto's values."""
    from daubed.core.levels import auto_values

    document = _three_ranges()
    dialog = _open(document)
    expected = auto_values(channel_histograms(document))

    def assert_markers(channel):
        def value(knob):
            return expected[f"{channel}_{knob}"]

        black, white = value("in_black"), value("in_white")
        assert dialog.input_view.marker_level("in_black") == black, channel
        assert dialog.input_view.marker_level("in_white") == white, channel
        assert dialog.input_view.marker_level("gamma") == pytest.approx(
            gamma_marker_level(black, white, value("gamma"))
        ), channel
        assert dialog.output_view.marker_level("out_black") == value("out_black"), channel
        assert dialog.output_view.marker_level("out_white") == value("out_white"), channel

    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("red"))
    assert dialog.input_view.marker_level("in_black") != expected["red_in_black"]
    dialog.auto_actions["auto_level"].trigger()
    assert_markers("red")
    for channel in ("green", "blue"):
        dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData(channel))
        assert_markers(channel)


def test_auto_on_a_solid_colour_leaves_every_channel_at_identity(qapp):
    from daubed.core.levels import IDENTITY_LUTS

    document = rgba_doc()
    document.layers[0].pixels[:, :] = (90, 90, 90, 255)
    dialog = _open(document)

    dialog.auto_actions["auto_level"].trigger()

    np.testing.assert_array_equal(luts_from_values(dialog.values()), IDENTITY_LUTS)


# ----------------------------------------------------------------------
# Histograms
# ----------------------------------------------------------------------


def test_the_input_histogram_is_counted_once_not_per_drag(qapp, monkeypatch):
    import daubed.ui.levels_dialog as levels_dialog

    calls = []
    real = levels_dialog.channel_histograms

    def counting(document, **kwargs):
        calls.append(document)
        return real(document, **kwargs)

    monkeypatch.setattr(levels_dialog, "channel_histograms", counting)
    dialog = _open(rgba_doc())
    _drag(dialog.input_view, 0, 30)
    _drag(dialog.input_view, 255, 200)
    assert len(calls) == 1


def test_a_channel_view_draws_that_channels_counts_and_their_mapped_output(qapp):
    document = indexed_doc()
    operation = LevelsOperation()
    operation.set_option("green_in_black", 60)
    dialog = _open(document, operation)
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("green"))
    counts = channel_histograms(document)
    assert np.array_equal(dialog.input_view.counts, counts[1])
    expected = mapped_histogram(counts[1], luts_from_values(operation.options)[1])
    assert np.array_equal(dialog.output_view.counts, expected)


def test_a_field_edit_redraws_the_output_histogram_through_the_new_table(qapp):
    """What a marker drag also reaches, since both land in `_changed`."""
    document = indexed_doc()
    dialog = _open(document)
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("green"))
    counts = channel_histograms(document)
    assert np.array_equal(dialog.output_view.counts, counts[1])

    dialog.fields["out_white"].setValue(100)

    expected = mapped_histogram(counts[1], luts_from_values(dialog.values())[1])
    assert not np.array_equal(expected, counts[1])
    assert np.array_equal(dialog.output_view.counts, expected)


def test_the_master_input_is_the_channels_pooled_after_their_own_tables(qapp):
    """Red's input black at 255 sends every red level to 0 before the master
    sees it, so the master's input histogram must hold every opaque red count
    at level 0."""
    document = indexed_doc()
    operation = LevelsOperation()
    operation.set_option("red_in_black", 254)
    dialog = _open(document, operation)
    counts = channel_histograms(document)
    red_total = counts[0].sum()
    master = dialog.input_view.counts
    assert master.sum() == counts.sum()
    assert master[0] >= red_total
    expected_zero = red_total + counts[1][0] + counts[2][0]
    assert master[0] == expected_zero


# ----------------------------------------------------------------------
# HistogramView on its own
# ----------------------------------------------------------------------


def test_bars_scale_to_the_percentile_so_one_spike_does_not_flatten_the_rest(qapp):
    view = HistogramView()
    counts = np.full(256, 10.0)
    counts[0] = 100000
    view.set_histogram(counts)
    assert view.scale() == pytest.approx(10.0)


def test_an_all_zero_histogram_scales_without_dividing_by_zero(qapp):
    view = HistogramView()
    view.set_histogram(np.zeros(256))
    assert view.scale() == 1.0
    view.grab()


def test_a_sparse_histogram_still_scales_to_a_real_count(qapp):
    view = HistogramView()
    counts = np.zeros(256)
    counts[[3, 90]] = [5, 7]
    view.set_histogram(counts)
    assert view.scale() > 0


def test_the_wrong_shape_is_refused(qapp):
    with pytest.raises(ValueError):
        HistogramView().set_histogram(np.zeros(255))


def test_with_no_markers_the_view_ignores_the_mouse(qapp):
    view = HistogramView()
    view.resize(view.sizeHint())
    dragged = []
    view.marker_dragged.connect(lambda key, level: dragged.append(key))
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, QPoint(50, 50))
    assert dragged == []
    # A press left unreleased stays held app-wide and turns a later test's hover into a drag.
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, QPoint(50, 50))


def test_a_marker_drag_reports_the_level_but_leaves_the_marker_to_its_owner(qapp):
    view = HistogramView()
    view.resize(view.sizeHint())
    view.set_markers({"a": (0, QColor(0, 0, 0))})
    dragged = []
    view.marker_dragged.connect(lambda key, level: dragged.append((key, level)))
    _drag(view, 0, 100)
    assert dragged[0][0] == "a"
    assert dragged[-1][1] == pytest.approx(100, abs=0.6)
    assert view.marker_level("a") == 0
    view.grab()


def test_a_press_off_centre_does_not_jump_the_marker_and_a_drag_keeps_the_offset(qapp):
    view = HistogramView()
    view.resize(view.sizeHint())
    view.set_markers({"a": (100, QColor(0, 0, 0))})
    dragged = []
    view.marker_dragged.connect(lambda key, level: dragged.append(level))
    y = view.height() - 3
    press = QPoint(round(view.x_for_level(103)), y)
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, press)
    assert dragged == []
    end = QPointF(view.x_for_level(123), y)
    QApplication.sendEvent(
        view, QMouseEvent(QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
    )
    assert dragged[-1] == pytest.approx(120, abs=0.6)
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, end.toPoint())


def test_level_and_x_round_trip(qapp):
    view = HistogramView()
    view.resize(view.sizeHint())
    for level in (0, 1, 127.5, 254, 255):
        assert view.level_for_x(view.x_for_level(level)) == pytest.approx(level)


def test_the_levels_dialog_carries_a_checked_preview_checkbox(qapp):
    spy = _Spy()
    dialog = _open(rgba_doc(), LevelsOperation(), spy)
    assert dialog.preview_box is not None and dialog.preview_box.isChecked()
    assert dialog.layout().indexOf(dialog.preview_box) >= 0
    dialog.preview_box.setChecked(False)
    assert spy.last is None
    dialog.preview_box.setChecked(True)
    assert isinstance(spy.last, TransformPreview)


def _choose_preset(dialog, name):
    combo = dialog.preset_row.combo
    index = combo.findText(name)
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def test_a_preset_sits_above_the_channel_and_sets_a_channel_not_showing(qapp, preset_dir):
    preset_store.save("Warm", "levels", {"red_in_black": 40, "rgb_gamma": 1.5}, preset_dir)
    operation = LevelsOperation()
    operation.set_option("blue_out_white", 200)
    spy = _Spy()
    dialog = LevelsDialog(operation, rgba_doc(), preview=spy)
    spy.specs.clear()
    _choose_preset(dialog, "Warm")
    values = dialog.values()
    assert values["red_in_black"] == 40 and values["rgb_gamma"] == 1.5
    assert values["blue_out_white"] == 200
    assert dialog.fields["gamma"].value() == pytest.approx(1.5)
    assert len(spy.specs) == 1
    dialog.deleteLater()


def test_an_edit_auto_and_restore_defaults_each_flip_the_preset_to_custom(qapp, preset_dir):
    preset_store.save("Warm", "levels", {"rgb_in_black": 40}, preset_dir)
    dialog = LevelsDialog(LevelsOperation(), rgba_doc())
    combo = dialog.preset_row.combo
    _choose_preset(dialog, "Warm")
    assert combo.currentText() == "Warm"
    dialog.fields["in_black"].setValue(41)
    assert combo.currentText() == preset_row.CUSTOM
    dialog.fields["in_black"].setValue(40)
    assert combo.currentText() == "Warm"
    dialog._restore_defaults()
    assert combo.currentText() == preset_row.CUSTOM
    _choose_preset(dialog, "Warm")
    dialog._auto()
    assert combo.currentText() == preset_row.CUSTOM
    dialog.deleteLater()


def test_a_hand_written_preset_crossing_its_input_points_still_opens_and_previews(
    qapp, preset_dir
):
    # A file can hold what the dialog's own drags refuse; `levels_lut` widens it.
    held = {"rgb_in_black": 200, "rgb_in_white": 100}
    preset_store.save("Crossed", "levels", held, preset_dir)
    spy = _Spy()
    dialog = LevelsDialog(LevelsOperation(), rgba_doc(), preview=spy)
    _choose_preset(dialog, "Crossed")
    assert isinstance(spy.last, TransformPreview)
    assert dialog.preset_row.combo.currentText() == "Crossed"
    widened = {**dialog.values(), "rgb_in_white": 201}
    assert np.array_equal(luts_from_values(dialog.values()), luts_from_values(widened))
    dialog.deleteLater()


# ----------------------------------------------------------------------
# RGB changes brightness only
# ----------------------------------------------------------------------


def test_ticking_brightness_only_sets_it_previews_and_syncs_the_preset_row(
    qapp, preset_dir
):
    preset_store.save("Lift", "levels", {"rgb_gamma": 0.5, "brightness_only": True}, preset_dir)
    operation = LevelsOperation()
    operation.set_option("rgb_gamma", 0.5)
    spy = _Spy()
    dialog = _open(rgba_doc(), operation, spy)
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM
    opened = len(spy.specs)
    colour = np.array([[100, 50, 25]], dtype=np.uint8)
    assert spy.last.transform(colour).tolist() == [[160, 113, 80]]

    dialog.mode_box.setChecked(True)

    assert dialog.values()["brightness_only"] is True
    assert len(spy.specs) == opened + 1
    assert spy.last.transform(colour).tolist() == [[203, 102, 51]]
    assert dialog.preset_row.combo.currentText() == "Lift"


def test_the_brightness_box_shows_on_every_channel(qapp):
    dialog = _open(rgba_doc())
    for channel in ("rgb", "red", "green", "blue"):
        dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData(channel))
        assert not dialog.mode_box.isHidden() and dialog.mode_box.isEnabled(), channel


def test_an_old_preset_unticks_the_box_and_a_new_one_ticks_it(qapp, preset_dir):
    """A preset saved before the option holds no key for it; it holds all four
    channels per-channel, so applying it turns the mode off. Its combo name
    then survives a tick, because a preset matches on the keys it holds."""
    preset_store.save("Old", "levels", {"rgb_gamma": 0.5}, preset_dir)
    preset_store.save("New", "levels", {"rgb_gamma": 0.5, "brightness_only": True}, preset_dir)
    dialog = LevelsDialog(LevelsOperation(), rgba_doc())
    dialog.mode_box.setChecked(True)
    _choose_preset(dialog, "Old")
    assert dialog.values()["brightness_only"] is False
    assert not dialog.mode_box.isChecked()
    _choose_preset(dialog, "New")
    assert dialog.mode_box.isChecked()
    _choose_preset(dialog, "Old")
    dialog.mode_box.setChecked(True)
    assert dialog.preset_row.combo.currentText() == "Old"
    dialog.deleteLater()


def test_restore_defaults_unticks_the_brightness_box(qapp):
    from PyQt5.QtWidgets import QDialogButtonBox

    operation = LevelsOperation()
    operation.set_option("brightness_only", True)
    dialog = _open(rgba_doc(), operation)
    assert dialog.mode_box.isChecked()
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
    assert not dialog.mode_box.isChecked()
    assert dialog.values()["brightness_only"] is False


def test_auto_leaves_the_box_ticked_and_still_matches_auto_level(window, monkeypatch):
    from daubed.ops.auto_level import AutoLevelOperation

    def press_auto_then_ok(self):
        self.auto_actions["auto_level"].trigger()
        assert self.mode_box.isChecked()
        return QDialog.Accepted

    monkeypatch.setattr(LevelsDialog, "exec_", press_auto_then_ok)
    window._operation("levels").set_option("brightness_only", True)
    window._operation("levels").set_option("rgb_gamma", 2.0)
    document = _three_ranges()
    reference = _three_ranges()
    window._document = document

    window.run_operation("levels")
    assert AutoLevelOperation().apply(reference, {}) is True

    assert window._operation("levels").option("brightness_only") is True
    np.testing.assert_array_equal(document.layers[0].pixels, reference.layers[0].pixels)


def test_auto_contrast_unticks_the_box_and_matches_the_command(window, monkeypatch):
    """With the box ticked and the master off its defaults beforehand.
    Positive control: drop `_auto_contrast`'s untick line and the pooled
    points go through luma, so the pixels differ."""
    from daubed.ops.auto_contrast import AutoContrastOperation

    def press_auto_contrast_then_ok(self):
        self.auto_actions["auto_contrast"].trigger()
        assert not self.mode_box.isChecked()
        return QDialog.Accepted

    monkeypatch.setattr(LevelsDialog, "exec_", press_auto_contrast_then_ok)
    window._operation("levels").set_option("brightness_only", True)
    window._operation("levels").set_option("rgb_gamma", 2.0)
    window._operation("levels").set_option("red_out_white", 200)
    document = _three_ranges()
    reference = _three_ranges()
    window._document = document

    window.run_operation("levels")
    assert AutoContrastOperation().apply(reference, {}) is True

    assert window._operation("levels").option("brightness_only") is False
    np.testing.assert_array_equal(document.layers[0].pixels, reference.layers[0].pixels)


def test_auto_contrast_sets_only_the_master_points_and_tells_the_preset_row(qapp):
    from daubed.core.levels import auto_contrast_values, default_values

    document = _three_ranges()
    operation = LevelsOperation()
    operation.set_option("green_gamma", 1.5)
    spy = _Spy()
    dialog = _open(document, operation, spy)
    opened = len(spy.specs)
    expected = auto_contrast_values(channel_histograms(document))
    synced = []
    dialog.preset_row.sync = lambda values: synced.append(dict(values))

    dialog.auto_actions["auto_contrast"].trigger()

    values = dialog.values()
    defaults = default_values()
    assert (values["rgb_in_black"], values["rgb_in_white"]) == (
        expected["rgb_in_black"],
        expected["rgb_in_white"],
    )
    assert values["rgb_in_black"] > 0 and values["rgb_in_white"] < 255
    assert all(
        values[name] == defaults[name]
        for name in defaults
        if name not in ("rgb_in_black", "rgb_in_white")
    )
    assert len(spy.specs) == opened + 1
    assert synced and synced[-1]["rgb_in_black"] == expected["rgb_in_black"]


def _dark_skewed():
    """`_three_ranges`' shape with each channel's levels drawn along a square,
    so most pixels sit low in each range and every Auto Level and Midtones
    gamma is below 1, a different one per channel."""
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    rng = np.random.default_rng(12)
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    for channel, (low, high) in enumerate(((30, 200), (10, 120), (100, 250))):
        skewed = rng.random((16, 16)) ** 2
        pixels[:, :, channel] = np.floor(low + (high - low) * skewed + 0.5)
    pixels[:, :, 3] = 255
    return Document(
        size=Size(16, 16), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def test_the_auto_menu_lists_the_three_commands_in_the_tone_menus_order(qapp):
    dialog = _open(_three_ranges())

    titles = [action.text() for action in dialog.auto_button.menu().actions()]

    assert titles == ["Auto Contrast", "Auto Level", "Auto Level and Midtones"]
    assert list(dialog.auto_actions) == ["auto_contrast", "auto_level", "auto_level_midtones"]
    assert all(title in dialog.auto_button.toolTip() for title in titles)
    assert "Auto Level and Midtones does" in (
        dialog.auto_actions["auto_level_midtones"].statusTip()
    )


@pytest.mark.parametrize("numbering", ["paintnet", "photoshop"])
def test_auto_midtones_then_ok_gives_exactly_what_the_command_does(
    window, monkeypatch, numbering
):
    """With the master off its defaults beforehand, under both gamma
    numberings: Photoshop's box shows a 2-decimal reciprocal, so a box that
    stored back what it shows would move the showing gamma (unblock
    `_show_gamma`'s signals and both legs go red). Positive control: wire
    the item to `auto_values` without `midtones=True` and the pixels differ."""
    from daubed.ops.auto_level import AutoLevelMidtonesOperation

    seen = []

    def press_midtones_then_ok(self):
        seen.append(self.gamma_numbering)
        # Green showing, so a derived gamma goes through the Gamma box.
        self.channel_combo.setCurrentIndex(self.channel_combo.findData("green"))
        self.auto_actions["auto_level_midtones"].trigger()
        return QDialog.Accepted

    monkeypatch.setattr(LevelsDialog, "exec_", press_midtones_then_ok)
    monkeypatch.setattr(type(window), "levels_gamma_numbering", property(lambda _w: numbering))
    window._operation("levels").set_option("rgb_gamma", 2.0)
    window._operation("levels").set_option("rgb_out_white", 200)
    document = _dark_skewed()
    reference = _dark_skewed()
    window._document = document

    window.run_operation("levels")
    assert AutoLevelMidtonesOperation().apply(reference, {}) is True

    assert seen == [numbering]
    np.testing.assert_array_equal(document.layers[0].pixels, reference.layers[0].pixels)
    gammas = [window._operation("levels").option(f"{c}_gamma") for c in ("red", "green", "blue")]
    assert all(gamma < 1.0 for gamma in gammas) and len(set(gammas)) == 3


def test_auto_midtones_leaves_the_box_ticked_and_still_matches_the_command(
    window, monkeypatch
):
    from daubed.ops.auto_level import AutoLevelMidtonesOperation

    def press_midtones_then_ok(self):
        self.auto_actions["auto_level_midtones"].trigger()
        assert self.mode_box.isChecked()
        return QDialog.Accepted

    monkeypatch.setattr(LevelsDialog, "exec_", press_midtones_then_ok)
    window._operation("levels").set_option("brightness_only", True)
    window._operation("levels").set_option("rgb_gamma", 2.0)
    document = _dark_skewed()
    reference = _dark_skewed()
    window._document = document

    window.run_operation("levels")
    assert AutoLevelMidtonesOperation().apply(reference, {}) is True

    assert window._operation("levels").option("brightness_only") is True
    np.testing.assert_array_equal(document.layers[0].pixels, reference.layers[0].pixels)


def test_auto_midtones_shows_the_gammas_and_tells_the_preset_row(qapp):
    from daubed.core.levels import auto_values

    document = _dark_skewed()
    spy = _Spy()
    dialog = _open(document, spy=spy)
    opened = len(spy.specs)
    expected = auto_values(channel_histograms(document), midtones=True)
    synced = []
    dialog.preset_row.sync = lambda values: synced.append(dict(values))
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("green"))

    dialog.auto_actions["auto_level_midtones"].trigger()

    assert dialog.values()["green_gamma"] == expected["green_gamma"] < 1.0
    assert dialog.fields["gamma"].value() == pytest.approx(expected["green_gamma"], abs=0.005)
    assert len(spy.specs) == opened + 1
    assert synced and synced[-1]["green_gamma"] == expected["green_gamma"]


def test_auto_midtones_then_cancel_leaves_the_image_alone(window, monkeypatch):
    def press_midtones_then_cancel(self):
        self.auto_actions["auto_level_midtones"].trigger()
        return QDialog.Rejected

    monkeypatch.setattr(LevelsDialog, "exec_", press_midtones_then_cancel)
    document = _dark_skewed()
    before = document.layers[0].pixels.copy()
    window._document = document

    window.run_operation("levels")

    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert document.history.undo_items() == ()


def _luma_counts(rgb, weights):
    from daubed.core.histogram import luma_levels

    return np.rint(np.bincount(luma_levels(rgb), weights=weights, minlength=256)).astype(
        np.int64
    )


def test_brightness_mode_plots_luma_before_and_after_and_red_is_unchanged(qapp):
    """Exact on an indexed document: the plot reads every used palette entry,
    each weighted by its pixel count."""
    from daubed.core.levels import channel_luts, levels_transform
    from daubed.core.palette_ops import index_counts

    document = indexed_doc()
    operation = LevelsOperation()
    operation.set_option("red_in_black", 40)
    operation.set_option("rgb_gamma", 0.5)
    operation.set_option("rgb_out_black", 30)
    operation.set_option("brightness_only", True)
    dialog = _open(document, operation)

    entries = np.asarray(document.palette.entries, dtype=np.uint8)
    counts = index_counts(document)[: len(entries)]
    used = entries[: len(counts)]
    opaque = used[:, 3] > 0
    rgb, weights = used[opaque][:, :3], counts[opaque]
    tables = channel_luts(operation.options)
    mapped = np.stack([tables[c][rgb[:, c]] for c in range(3)], axis=-1)
    final = levels_transform(operation.options)(rgb)

    assert np.array_equal(dialog.input_view.counts, _luma_counts(mapped, weights))
    assert np.array_equal(dialog.output_view.counts, _luma_counts(final, weights))
    assert not np.array_equal(dialog.input_view.counts, dialog.output_view.counts)

    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("red"))
    histograms = channel_histograms(document)
    assert np.array_equal(dialog.input_view.counts, histograms[0])


def test_brightness_samples_are_taken_lazily_and_once(qapp, monkeypatch):
    import daubed.ui.levels_dialog as levels_dialog

    calls = []
    real = levels_dialog.plot_samples

    def counting(document, **kwargs):
        calls.append(document)
        return real(document, **kwargs)

    monkeypatch.setattr(levels_dialog, "plot_samples", counting)
    dialog = _open(rgba_doc())
    _drag(dialog.input_view, 0, 30)
    assert calls == []
    dialog.mode_box.setChecked(True)
    _drag(dialog.input_view, 30, 50)
    _drag(dialog.input_view, 255, 200)
    assert len(calls) == 1


def _duplicate_colour_doc():
    """Palette entries repeating a colour out of sorted order, so the plot's
    collapse to unique colours must sum their use counts to match."""
    from daubed.core.palette import Palette

    entries = np.array(
        [[200, 10, 10, 255], [10, 20, 30, 255], [200, 10, 10, 255], [90, 90, 90, 255]],
        dtype=np.uint8,
    )
    document = indexed_doc(Palette(entries=entries, trns_length=0), w=7, h=5)
    document.layers[0].pixels[:] = np.array(
        [0, 0, 0, 1, 2, 2, 3] * 5, dtype=np.uint8
    ).reshape(5, 7)
    return document


@pytest.mark.parametrize("make", [_duplicate_colour_doc, rgba_doc], ids=["indexed", "truecolour"])
def test_the_brightness_input_plot_at_defaults_is_the_luma_row(qapp, make):
    """With nothing moved, the plot is `tone_histograms`' luma row exactly:
    same samples, same weights after collapsing duplicates, same rounding."""
    from daubed.core.histogram import LUMA_ROW, tone_histograms

    document = make()
    operation = LevelsOperation()
    operation.set_option("brightness_only", True)
    dialog = _open(document, operation)
    expected = tone_histograms(document)[LUMA_ROW]
    assert expected.sum() > 0
    assert np.array_equal(dialog.input_view.counts, expected)
    assert np.array_equal(dialog.output_view.counts, expected)


def test_a_colour_channels_output_plot_follows_brightness_mode(qapp):
    """Red showing with the box ticked: the output is red after the whole
    transform, which no per-channel table can give."""
    from daubed.core.levels import levels_transform

    document = _duplicate_colour_doc()
    operation = LevelsOperation()
    operation.set_option("rgb_gamma", 0.5)
    operation.set_option("brightness_only", True)
    dialog = _open(document, operation)
    dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData("red"))

    rgb = np.asarray(document.palette.entries)[:, :3]
    uses = np.bincount(document.layers[0].pixels.ravel(), minlength=len(rgb))
    red = levels_transform(operation.options)(rgb)[:, 0].astype(np.intp)
    expected = np.bincount(red, weights=uses, minlength=256).astype(np.int64)
    assert np.array_equal(dialog.output_view.counts, expected)
    per_channel = mapped_histogram(
        channel_histograms(document)[0], luts_from_values(operation.options)[0]
    )
    assert not np.array_equal(expected, per_channel)
    assert np.array_equal(dialog.input_view.counts, channel_histograms(document)[0])


# ----------------------------------------------------------------------
# Point pickers
# ----------------------------------------------------------------------


@pytest.fixture
def armed(monkeypatch):
    """Picking reported as supported and every grab granted: the grab's own
    lifecycle is `modal_pick`'s and tested there."""
    from daubed.ui import modal_pick

    monkeypatch.setattr(modal_pick, "picking_supported", lambda: True)
    monkeypatch.setattr(modal_pick.ModalPickGrab, "start", lambda self: True)


def _pick_with(dialog, kind, point=QPoint(5, 5)):
    dialog.pick_buttons[kind].click()
    dialog._finish_pick(point)


@pytest.mark.parametrize(
    ("kind", "knob", "sample", "status"),
    [
        ("black", "in_black", (30, 40, 50, 255), "Black point set on Red, Green and Blue."),
        ("white", "in_white", (200, 210, 220, 255), "White point set on Red, Green and Blue."),
    ],
)
def test_an_end_picker_sets_every_colour_channel_once_and_leaves_the_master(
    qapp, armed, kind, knob, sample, status
):
    asked = []
    spy = _Spy()
    operation = LevelsOperation()
    operation.set_option("brightness_only", True)
    dialog = _open(rgba_doc(), operation, spy, pick=lambda point: asked.append(point) or sample)
    opened = len(spy.specs)

    dialog.pick_buttons[kind].click()
    assert dialog.pick_status.text().startswith(f"Click a pixel that should be {kind}")
    dialog._finish_pick(QPoint(5, 5))

    values = dialog.values()
    assert asked == [QPoint(5, 5)]
    assert [values[f"{c}_{knob}"] for c in ("red", "green", "blue")] == list(sample[:3])
    assert values[f"rgb_{knob}"] == LevelsOperation().option(f"rgb_{knob}")
    assert values["brightness_only"] is True
    assert len(spy.specs) == opened + 1
    assert dialog.pick_status.text() == status


def test_the_grey_picker_sets_the_colour_gammas(qapp, armed):
    from daubed.core.levels import grey_point_values

    dialog = _open(rgba_doc(), pick=lambda _point: (80, 180, 60, 255))
    expected = grey_point_values(dialog.values(), (80, 180, 60, 255))

    _pick_with(dialog, "grey")

    assert {c: dialog.values()[f"{c}_gamma"] for c in ("red", "green", "blue")} == {
        c: expected[f"{c}_gamma"] for c in ("red", "green", "blue")
    }
    assert dialog.values()["rgb_gamma"] == 1.0
    assert dialog.pick_status.text() == "Grey point set on Red, Green and Blue."


@pytest.mark.parametrize(
    ("sample", "message"),
    [
        ((128, 128, 128, 0), "That pixel is fully transparent. Pick a visible one."),
        (None, "Click a pixel in the image."),
    ],
)
def test_a_refused_or_missed_pick_keeps_every_value(qapp, armed, sample, message):
    spy = _Spy()
    dialog = _open(rgba_doc(), spy=spy, pick=lambda _point: sample)
    before, opened = dialog.values(), len(spy.specs)

    _pick_with(dialog, "black")

    assert dialog.values() == before
    assert len(spy.specs) == opened
    assert dialog.pick_status.text() == message


def test_a_cancelled_pick_samples_nothing(qapp, armed):
    asked = []
    dialog = _open(rgba_doc(), pick=asked.append)
    before = dialog.values()

    _pick_with(dialog, "white", None)

    assert asked == [] and dialog.values() == before
    assert dialog.pick_status.text() == "Pick cancelled."


@pytest.mark.parametrize(
    ("pick", "reason"),
    [(None, "Picking needs the live image."), (lambda _point: None, "Picking needs X11 (xcb).")],
)
def test_the_pickers_are_disabled_with_the_reason(qapp, pick, reason):
    """Offscreen, `picking_supported` is false on its own."""
    dialog = _open(rgba_doc(), pick=pick)

    assert [button.text() for button in dialog.pick_buttons.values()] == ["Black", "Grey", "White"]
    assert not any(button.isEnabled() for button in dialog.pick_buttons.values())
    assert all(button.toolTip() == reason for button in dialog.pick_buttons.values())
    assert dialog.pick_status.text() == reason


def test_the_live_document_gets_a_pick_and_a_stand_in_does_not(window):
    from daubed.ops.levels import LevelsOperation as Levels

    window._document = rgba_doc()
    live = window.operation_dialog(Levels(), window._document, None, preview=None)
    other = window.operation_dialog(Levels(), rgba_doc(), None, preview=None)

    assert live._pick == window._pick_document_colour
    assert other._pick is None


def test_a_later_edit_clears_the_picks_report(qapp, armed):
    dialog = _open(rgba_doc(), pick=lambda _point: (200, 210, 220, 255))
    _pick_with(dialog, "white")
    assert dialog.pick_status.text() == "White point set on Red, Green and Blue."

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

    assert dialog.pick_status.text() == ""
