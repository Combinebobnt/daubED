import json
import math

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QGuiApplication, QKeyEvent, QMouseEvent, QWindow
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QDialogButtonBox

from daubed import preset_store
from daubed.core.document import Document, blank_document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import preview_for, previewed_palette, previewed_window
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from daubed.ops.white_balance import WhiteBalanceOperation, neutral_values
from daubed.render.viewport import ZOOM_STEPS
from daubed.ui import modal_pick
from daubed.ui.recolour_wizard_dialog import RecolourWizardDialog
from daubed.ui.white_balance_dialog import WhiteBalanceDialog
from tests.display_oracle import DISPLAY_TOLERANCE

CAST = (143, 177, 103, 255)
OP = "white_balance"
PICKED = {"temperature": -0.509, "tint": 1.188}
DEFAULTS = {"temperature": 0, "tint": 0}


def _decode(code):
    value = code / 255
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _encode(value):
    value = min(value, 1.0)
    srgb = 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055
    return math.floor(255 * srgb + 0.5)


def _reference(rgb, temperature, tint):
    gains = (2**temperature, 2**(-tint), 2**(-temperature))
    normalizer = math.fsum(gain * weight for gain, weight in zip(gains, (0.2126, 0.7152, 0.0722)))
    return tuple(_encode(_decode(code) * gain / normalizer) for code, gain in zip(rgb, gains))


def _transform(values, rgb):
    doc = blank_document(Size(1, 1))
    return WhiteBalanceOperation().preview_transform(values, doc)(np.asarray(rgb, dtype=np.uint8))


@pytest.mark.parametrize("temperature,tint", [(1.271, 0.852), (-1.43, -0.37), (2, -2)])
def test_gains_follow_independent_linear_light_reference(temperature, tint):
    rgb = [(0, 0, 0), (4, 8, 16), (101, 101, 101), (210, 220, 230), (255, 255, 255)]
    actual = _transform({"temperature": temperature, "tint": tint}, rgb)
    np.testing.assert_array_equal(actual, [_reference(c, temperature, tint) for c in rgb])


def test_white_balance_resolves_schema_not_remembered_values():
    operation = WhiteBalanceOperation()
    operation.set_option("temperature", 0.7)
    operation.set_option("tint", -1.3)
    doc = blank_document(Size(1, 1))
    rgb = np.array([CAST[:3]], dtype=np.uint8)
    assert operation.preview_transform({}, doc)(rgb) is rgb
    actual = operation.preview_transform({"temperature": 9, "tint": -0.1366}, doc)(rgb)
    np.testing.assert_array_equal(actual, [_reference(rgb[0], 2, -0.137)])


def test_neutral_pick_flattens_a_warm_green_cast():
    values = neutral_values(CAST)
    assert values["temperature"] < 0
    corrected = _transform(values, [CAST[:3]])[0]
    assert int(np.ptp(corrected)) <= 1, corrected
    assert values["tint"] > 0


@pytest.mark.parametrize("rgba", [(16, 16, 16, 1), (249, 249, 249, 255)])
def test_neutral_pick_accepts_boundary_midtones_and_partial_alpha(rgba):
    assert neutral_values(rgba) == {"temperature": 0, "tint": 0}


REFUSALS = [
    ((143, 177, 103, 0), "That pixel is transparent."),
    ((100, 15, 100, 255), "A channel is too dark. Pick a midtone."),
    ((100, 100, 250, 255), "A channel is too bright. Pick a midtone."),
    ((16, 65, 249, 255), "Correction out of range. Pick a less saturated pixel."),
    ((100, 249, 100, 255), "Correction out of range. Pick a less saturated pixel."),
]


@pytest.mark.parametrize("rgba,message", REFUSALS)
def test_neutral_pick_rejects_unusable_samples(rgba, message):
    with pytest.raises(ValueError) as error:
        neutral_values(rgba)
    assert str(error.value) == message


@pytest.fixture
def grabs(qapp, monkeypatch):
    """Simulate native grab results only; route input through Qt's event filters."""
    state = {"held": set(), "fail": None, "calls": []}

    def grab(kind):
        def set_grab(window, enabled):
            state["calls"].append((kind, enabled))
            if enabled and state["fail"] == kind:
                return False
            key = (kind, window)
            held = state["held"]
            assert enabled != (key in held)
            (held.add if enabled else held.remove)(key)
            return True
        return set_grab

    monkeypatch.setattr(modal_pick, "picking_supported", lambda: True)
    monkeypatch.setattr(QWindow, "setMouseGrabEnabled", grab("mouse"))
    monkeypatch.setattr(QWindow, "setKeyboardGrabEnabled", grab("keyboard"))
    return state


@pytest.fixture
def dialog_factory(qapp):
    dialogs = []

    def build(*, pick=None, preview=None):
        dialog = WhiteBalanceDialog(
            WhiteBalanceOperation(), _rgba_doc(), pick=pick, preview=preview
        )
        dialogs.append(dialog)
        _show(dialog)
        return dialog

    yield build
    for dialog in dialogs:
        dialog.close()
        dialog.deleteLater()
    qapp.processEvents()


def _show(widget):
    widget.show()
    assert QTest.qWaitForWindowExposed(widget)


def _press(dialog, point, button=Qt.LeftButton):
    local = QPointF(dialog.mapFromGlobal(point))
    return QMouseEvent(
        QEvent.MouseButtonPress, local, QPointF(point), button, button, Qt.NoModifier
    )


def _outside(dialog):
    return dialog.frameGeometry().topLeft() - QPoint(12, 12)


def _click(dialog, point, button=Qt.LeftButton):
    QApplication.sendEvent(dialog.windowHandle(), _press(dialog, point, button))


def _pick(dialog, point=None):
    dialog.pick_button.click()
    assert dialog._pick_grab.active, dialog.pick_status.text()
    _click(dialog, _outside(dialog) if point is None else point)
    assert not dialog._pick_grab.active


def _fields(dialog):
    return {name: field for name, (_option, field) in dialog._resettable.items()}


def _rgba_doc(*, colour=CAST, layered=False):
    pixels = np.full((6, 9, 4), colour, dtype=np.uint8)
    layers = [Layer(pixels=pixels, name="Original")]
    if layered:
        cover = np.zeros_like(pixels)
        cover[0, 0] = (20, 90, 110, 255)
        layers.append(Layer(pixels=cover, name="Overlay"))
    return Document(size=Size(9, 6), kind=PixelKind.RGBA8, layers=layers)


def _indexed_doc():
    entries = np.array([CAST, (*CAST[:3], 0), (97, 131, 64, 170), (201, 123, 90, 255)],
                       dtype=np.uint8)
    return Document(
        size=Size(3, 2), kind=PixelKind.INDEX8, save_bit_depth=2,
        layers=[Layer(pixels=np.array([[0, 1, 2], [1, 2, 0]], dtype=np.uint8), name="One"),
                Layer(pixels=np.array([[1, 1, 1], [1, 0, 1]], dtype=np.uint8), name="Two")],
        palette=Palette(entries=entries, trns_length=3),
    )


def _expected(pixels, values=PICKED):
    out = pixels.copy()
    for index in np.ndindex(pixels.shape[:-1]):
        out[index][:3] = _reference(pixels[index][:3], **values)
    return out


def test_picker_is_explained_and_disabled_off_xcb(dialog_factory):
    dialog = dialog_factory(pick=lambda _point: CAST)
    assert dialog.pick_button.text() == "Pick Neutral from Image"
    assert not dialog.pick_button.isEnabled()
    assert dialog.pick_status.text() == dialog.pick_button.toolTip() == "Picking needs X11 (xcb)."
    assert all(field.isEnabled() for field in _fields(dialog).values())


def test_generated_fields_show_both_pick_values_in_one_refresh(dialog_factory, grabs):
    pushed = []
    dialog = dialog_factory(pick=lambda _point: CAST, preview=pushed.append)
    fields = _fields(dialog)
    for name, field in fields.items():
        spin = field.spin
        shown = (spin.minimum(), spin.maximum(), spin.decimals(), spin.singleStep())
        assert shown == (-2, 2, 3, 0.05)
        assert dialog._labels[name].text() == name.title()
    assert "not Kelvin" in fields["temperature"].toolTip()
    assert "magenta" in fields["tint"].toolTip()
    assert dialog.pick_button.toolTip() == "Pick a neutral midtone from the original active layer."
    assert dialog.values() == DEFAULTS
    pushed.clear()
    _pick(dialog)
    assert not grabs["held"]
    assert dialog.pick_status.text() == "Neutral correction set."
    assert dialog.values() == PICKED
    assert {name: field.value() for name, field in fields.items()} == PICKED
    (spec,) = pushed
    corrected = spec.transform(np.array([CAST[:3]], dtype=np.uint8))[0]
    assert int(np.ptp(corrected)) <= 1
    fields["tint"].setValue(0.57)
    assert dialog.values() == {**PICKED, "tint": 0.57}
    buttons = dialog.findChild(QDialogButtonBox)
    buttons.button(QDialogButtonBox.RestoreDefaults).click()
    assert dialog.values() == DEFAULTS


@pytest.mark.parametrize("rgba,message", REFUSALS + [(None, "Click a pixel in the image.")])
def test_refused_pick_reports_reason_without_moving_either_field(
    dialog_factory, grabs, rgba, message
):
    pushed = []
    dialog = dialog_factory(pick=lambda _point: rgba, preview=pushed.append)
    dialog._apply_preset(PICKED)
    pushed.clear()
    _pick(dialog)
    assert dialog.pick_status.text() == message
    assert dialog.values() == PICKED
    assert pushed == []
    assert not grabs["held"]


@pytest.mark.parametrize(
    "end", ["escape", "right", "middle", "chrome", "hide", "close", "deactivate"]
)
def test_picker_ends_without_sampling_on_cancel(dialog_factory, grabs, end):
    asked = []
    dialog = dialog_factory(pick=asked.append)
    dialog.pick_button.click()
    assert len(grabs["held"]) == 2
    assert QGuiApplication.overrideCursor().shape() == Qt.CrossCursor
    assert dialog.pick_status.text() == "Click a neutral midtone, or press Esc."
    if end == "escape":
        event = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        QApplication.sendEvent(dialog.windowHandle(), event)
        assert event.isAccepted()
        assert dialog.isVisible(), "Escape must not reject the operation dialog"
    elif end == "deactivate":
        QApplication.sendEvent(dialog, QEvent(QEvent.WindowDeactivate))
    elif end in ("hide", "close"):
        getattr(dialog, end)()
    elif end == "chrome":
        cancel = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Cancel)
        _click(dialog, cancel.mapToGlobal(cancel.rect().center()))
        assert dialog.isVisible()
    else:
        _click(dialog, _outside(dialog), Qt.RightButton if end == "right" else Qt.MiddleButton)
    assert not dialog._pick_grab.active and not grabs["held"]
    assert QGuiApplication.overrideCursor() is None
    assert dialog.pick_status.text() == "Pick cancelled."
    assert asked == [] and dialog.values() == DEFAULTS


@pytest.mark.parametrize("failed", ["mouse", "keyboard"])
def test_failed_native_grab_does_not_leave_picker_armed(dialog_factory, grabs, failed):
    dialog = dialog_factory(pick=lambda _point: CAST)
    grabs["fail"] = failed
    dialog.pick_button.click()
    assert dialog.pick_status.text() == "Could not start the pick. Try again."
    assert not dialog._pick_grab.active and not grabs["held"]
    assert QGuiApplication.overrideCursor() is None
    assert grabs["calls"] == (
        [("mouse", True)] if failed == "mouse" else
        [("mouse", True), ("keyboard", True), ("mouse", False)]
    )


def test_sampler_exception_does_not_strand_the_grabs(dialog_factory, grabs):
    def broken(_point):
        raise RuntimeError("sampler failed")

    dialog = dialog_factory(pick=broken)
    dialog.pick_button.click()
    with pytest.raises(RuntimeError, match="sampler failed"):
        dialog._pick_grab.eventFilter(dialog.windowHandle(), _press(dialog, _outside(dialog)))
    assert not dialog._pick_grab.active and not grabs["held"]
    assert QGuiApplication.overrideCursor() is None


def test_repeated_live_pick_does_not_sample_the_preview(window, qapp, grabs):
    doc = _rgba_doc(layered=True)
    window._adopt_document(doc, None)
    _show(window)
    canvas = window.canvas
    canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
    canvas.center_on_image()
    qapp.processEvents()
    viewport = canvas.viewport()
    point = viewport.mapToGlobal(canvas.mapFromScene(QPointF(4.5, 3.5)))
    local = viewport.mapFromGlobal(point)
    tool = canvas.tool
    swatches = (
        tuple(window.colours_panel.primary_color),
        tuple(window.colours_panel.secondary_color),
    )
    before = [layer.pixels.copy() for layer in doc.layers]
    dialog = window.operation_dialog(WhiteBalanceOperation(), doc, window,
                                     preview=window._set_operation_preview)
    dialog.setModal(True)
    _show(dialog)
    dialog.move(point + QPoint(24, -100))
    qapp.processEvents()
    try:
        assert QApplication.widgetAt(point) is viewport
        dialog.preview_box.setChecked(False)
        _pick(dialog, point)
        first = dialog.values()
        assert first == PICKED
        assert canvas.preview is None
        dialog.preview_box.setChecked(True)
        # A screen-sampling implementation would see gray here, not the original cast.
        shown = viewport.grab().toImage().pixelColor(local).getRgb()
        expected = _expected(np.array([CAST], dtype=np.uint8))[0]
        assert (
            max(abs(actual - int(want)) for actual, want in zip(shown, expected))
            <= DISPLAY_TOLERANCE
        )
        assert np.ptp(shown[:3]) <= 1 and shown != CAST
        _pick(dialog, point)
        assert dialog.values() == first
        assert canvas.tool is tool
        assert (
            tuple(window.colours_panel.primary_color),
            tuple(window.colours_panel.secondary_color),
        ) == swatches
        for layer, original in zip(doc.layers, before):
            np.testing.assert_array_equal(layer.pixels, original)
        assert doc.history.is_clean and not doc.history.can_undo
    finally:
        dialog.close()
        window._set_operation_preview(None)


def test_wizard_step_refuses_a_canvas_pick_but_can_edit_and_load_named_presets(
    window, monkeypatch, grabs, preset_dir,
):
    doc = _rgba_doc()
    window._adopt_document(doc, None)
    saved = preset_store.save("Neutral from cast", OP, PICKED, preset_dir)
    assert json.loads(saved.path.read_text())["values"] == PICKED
    from daubed.ops.recolour_chain import as_recipe

    wizard = RecolourWizardDialog(window, doc, as_recipe((MacroStep(OP, DEFAULTS),)))

    def edit(dialog):
        assert isinstance(dialog, WhiteBalanceDialog)
        assert dialog._document is not doc
        assert not dialog.pick_button.isEnabled()
        assert (
            dialog.pick_button.toolTip()
            == dialog.pick_status.text()
            == "Picking needs the live image."
        )
        assert all(field.isEnabled() for field in _fields(dialog).values())
        combo = dialog.preset_row.combo
        index = combo.findText("Neutral from cast")
        assert index >= 0
        combo.setCurrentIndex(index)
        combo.activated.emit(index)
        assert dialog.values() == PICKED
        _fields(dialog)["tint"].setValue(0.45)
        return QDialog.Accepted

    monkeypatch.setattr(WhiteBalanceDialog, "exec_", edit)
    assert wizard.edit_row(0)
    (step,) = wizard.enabled_steps()
    assert step.values == {**PICKED, "tint": 0.45}
    assert not grabs["calls"] and doc.history.is_clean
    wizard.close()


@pytest.mark.parametrize("decision", ["cancel", "apply", "neutral", "byte-identical"])
def test_operation_runner_history_preview_and_macro(window, monkeypatch, decision):
    doc = _rgba_doc(colour=(0, 0, 0, 255) if decision == "byte-identical" else CAST)
    window._adopt_document(doc, None)
    window.macro_recorder.start()
    original = doc.active_layer.pixels.copy()
    chosen = DEFAULTS if decision == "neutral" else PICKED

    def edit(dialog):
        dialog._apply_preset(chosen)
        assert window.macro_recorder.steps == () and doc.history.is_clean
        np.testing.assert_array_equal(doc.active_layer.pixels, original)
        spec = window.canvas.preview
        assert spec is not None
        np.testing.assert_array_equal(
            previewed_window(doc, spec, doc.rect), _expected(original, chosen)
        )
        return QDialog.Rejected if decision == "cancel" else QDialog.Accepted

    monkeypatch.setattr(WhiteBalanceDialog, "exec_", edit)
    window.run_operation(OP)
    assert window.canvas.preview is None
    if decision != "apply":
        assert not doc.history.can_undo and doc.history.is_clean
        np.testing.assert_array_equal(doc.active_layer.pixels, original)
    if decision == "cancel":
        assert window.macro_recorder.stop() == ()
        assert window._operation(OP).options == DEFAULTS
        return
    (step,) = window.macro_recorder.stop()
    assert step.operation == OP and step.values == chosen
    assert window._operation(OP).options == chosen
    reopened = window.operation_dialog(window._operation(OP), doc, window, preview=None)
    assert {name: field.value() for name, field in _fields(reopened).items()} == chosen
    if decision != "apply":
        return
    assert len(doc.history.undo_items()) == 1 and not doc.history.is_clean
    expected = _expected(original)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    window.undo()
    assert doc.history.is_clean
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    window.redo()
    assert not doc.history.is_clean
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)

    macro = Macro("neutral", "Neutral", (step,))
    serial = json.loads(json.dumps(macro.to_json_ready()))
    assert serial["steps"][0]["values"] == PICKED
    other = _rgba_doc(colour=(79, 124, 92, 80))
    expected_other = _expected(other.active_layer.pixels)
    outcome = replay(Macro.from_json_ready(serial, name="neutral"), other)
    assert outcome.completed and outcome.applied
    np.testing.assert_array_equal(other.active_layer.pixels, expected_other)


@pytest.mark.parametrize("feathered", [False, True])
def test_selection_limits_writes_and_keeps_alpha(feathered):
    doc = _rgba_doc(colour=(*CAST[:3], 137))
    pixels = doc.active_layer.pixels
    pixels[1, 1, 3] = 0  # Full coverage may edit hidden RGB, even inside a feathered selection.
    original = pixels.copy()
    box = Rect(1, 1, 2, 2)
    coverage = np.array([[255, 128], [127, 255]], dtype=np.uint8)
    doc.selection = (
        Selection.from_coverage(box, coverage) if feathered else Selection.from_rect(box)
    )
    expected = original.copy()
    candidate = _expected(original[box.slices()])
    expected[box.slices()] = (blend_through(original[box.slices()], candidate, coverage)
                              if feathered else candidate)
    assert WhiteBalanceOperation().apply(doc, PICKED)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    np.testing.assert_array_equal(doc.active_layer.pixels[..., 3], original[..., 3])
    assert doc.selection.bounds == box


def test_indexed_palette_is_previewed_and_written_once_with_no_index_changes(window):
    doc = _indexed_doc()
    window._adopt_document(doc, None)
    operation = WhiteBalanceOperation()
    original = doc.palette.entries.copy()
    indices = [layer.pixels.copy() for layer in doc.layers]
    expected = _expected(original)
    assert np.all(np.any(original[:, :3] != expected[:, :3], axis=1))
    spec = preview_for(operation, PICKED, doc, layers=(0, 1))
    np.testing.assert_array_equal(previewed_palette(doc.palette, spec.transform).entries, expected)
    np.testing.assert_array_equal(doc.palette.entries, original)
    assert doc.history.is_clean
    assert window._apply_operation_over_layers(OP, PICKED, (0, 1))
    assert doc.save_bit_depth == 2 and doc.palette.trns_length == 3
    assert len(doc.history.undo_items()) == 1
    np.testing.assert_array_equal(doc.palette.entries, expected)
    for layer, before in zip(doc.layers, indices):
        np.testing.assert_array_equal(layer.pixels, before)
    doc.history.undo(doc)
    assert doc.history.is_clean
    np.testing.assert_array_equal(doc.palette.entries, original)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.palette.entries, expected)


def test_indexed_selection_refuses_the_action(window, monkeypatch):
    doc = _indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    window._adopt_document(doc, None)
    original = doc.palette
    reason = (
        "This adjustment recolours the whole palette; a selection cannot narrow that. Deselect "
        "first."
    )
    action = window._operation_actions[OP]
    assert not action.isEnabled() and action.statusTip() == reason
    monkeypatch.setattr(
        window, "operation_dialog", lambda *_a, **_kw: pytest.fail("opened a refused dialog")
    )
    action.trigger()
    window.run_operation(OP)
    assert window.status_message == reason
    assert doc.palette is original and doc.history.is_clean and not doc.history.can_undo


@pytest.mark.parametrize("entry", ["preview_transform", "preview_for", "apply"])
def test_indexed_selection_refuses_direct_entry(entry):
    doc = _indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    original = doc.palette
    operation = WhiteBalanceOperation()
    if entry == "preview_transform":
        assert operation.preview_transform(PICKED, doc) is None
    elif entry == "preview_for":
        assert preview_for(operation, PICKED, doc) is None
    else:
        assert not operation.apply(doc, PICKED)
    assert doc.palette is original and doc.history.is_clean and not doc.history.can_undo


def test_selected_layers_use_their_own_originals_and_leave_other_layers_alone():
    doc = _rgba_doc(layered=True)
    doc.add_layer(
        Layer(pixels=np.full((6, 9, 4), (90, 120, 79, 128), dtype=np.uint8), name="Upper")
    )
    originals = [layer.pixels.copy() for layer in doc.layers]
    operation = WhiteBalanceOperation()
    expected = [_expected(originals[0]), originals[1], _expected(originals[2])]
    spec = preview_for(operation, PICKED, doc, layers=(0, 2))
    for index in (0, 2):
        np.testing.assert_array_equal(
            previewed_window(doc, spec, doc.rect, frame=doc.layers[index].uid), expected[index]
        )
    outcome = apply_over_layers(operation, doc, (0, 2), PICKED, describe=lambda _n: "White Balance")
    assert outcome.changed == 2 and len(doc.history.undo_items()) == 1
    for layer, pixels in zip(doc.layers, expected):
        np.testing.assert_array_equal(layer.pixels, pixels)
    doc.history.undo(doc)
    for layer, pixels in zip(doc.layers, originals):
        np.testing.assert_array_equal(layer.pixels, pixels)
