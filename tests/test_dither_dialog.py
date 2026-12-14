"""The Dither form's draft, palette picker and portable operation values."""

import json
from contextlib import nullcontext

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QMessageBox

from daubed import macro_store, preset_store
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import RgbListOption
from daubed.core.palette import Palette
from daubed.core.preview import LayersPreview
from daubed.core.progress import NULL_PROGRESS
from daubed.io import palette_io, png_doc
from daubed.ops import macro
from daubed.ops.dither import DitherOperation
from daubed.ui.custom_dialogs import dialog_for
from daubed.ui.dither_dialog import DitherDialog


def _document(*, layers=1, former=None):
    pixels = np.full((3, 4, 4), (128, 128, 128, 198), dtype=np.uint8)
    return Document(
        size=Size(4, 3), kind=PixelKind.RGBA8,
        layers=[Layer(pixels.copy(), name=f"Layer {i}") for i in range(layers)],
        former_palette=former,
    )


def _choose(dialog, name, value):
    field = dialog._fields[name]
    index = field.findData(value)
    assert index >= 0
    field.setCurrentIndex(index)


def _browse(dialog, monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    assert dialog.browse_button.isEnabled()
    dialog.browse_button.click()


def _ok(dialog):
    return dialog._buttons.button(QDialogButtonBox.Ok)


def _playpal(path, *blocks):
    path.write_bytes(bytes(c for block in blocks for rgb in block for c in rgb))
    return path


def test_target_and_method_grey_only_irrelevant_fields_and_restore_defaults(qapp):
    operation = DitherOperation()
    dialog = dialog_for(operation.dialog)(operation, _document())
    levels, period, angle = (dialog._fields[k] for k in ("levels", "period", "angle"))
    assert dialog.values() == operation.options
    assert dialog.preview_box.isChecked()
    assert levels.isEnabled() and not period.isEnabled() and not angle.isEnabled()
    assert not dialog._fields["colour_a"].isEnabled() and not dialog.browse_button.isEnabled()
    assert "still quantizes" in dialog._fields["strength"].toolTip()
    assert "Feathered edges" in dialog._fields["alpha"].toolTip()
    levels.setValue(9)
    _choose(dialog, "method", "lines")
    assert period.isEnabled() and angle.isEnabled()
    period.setValue(13)
    angle.setValue(53)
    _choose(dialog, "target", "two")
    assert not levels.isEnabled() and not dialog.reset_buttons["levels"].isEnabled()
    assert dialog._fields["colour_b"].isEnabled()
    _choose(dialog, "method", "floyd-steinberg")
    assert not period.isEnabled() and not angle.isEnabled()
    _choose(dialog, "target", "luma")
    _choose(dialog, "method", "dots")
    assert (levels.value(), period.value(), angle.value()) == (9, 13, 53)
    dialog.reset_buttons["period"].click()
    assert dialog.values()["period"] == period.value() == 8
    dialog._buttons.button(QDialogButtonBox.RestoreDefaults).click()
    assert dialog.values() == operation.options
    assert not period.isEnabled() and levels.value() == 4


@pytest.mark.parametrize("target", ["former", "loaded"])
def test_only_initial_stale_target_falls_back_and_explicit_invalid_target_clears_preview(
    qapp, target
):
    operation = DitherOperation()
    operation.set_option("target", target)
    received = []
    document = _document(layers=2)
    dialog = DitherDialog(operation, document, preview=received.append, layers=(0, 1))

    assert dialog.values()["target"] == dialog._fields["target"].currentData() == "rgb"
    assert operation.option("target") == target
    assert _ok(dialog).isEnabled()
    assert isinstance(received[-1], LayersPreview)
    assert [part.layer_uid for part in received[-1].parts] == [
        layer.uid for layer in document.layers
    ]
    _choose(dialog, "target", target)
    assert dialog.values()["target"] == target
    assert not _ok(dialog).isEnabled() and "palette" in dialog._refusal.text().lower()
    assert received[-1] is None
    dialog.accept()
    assert dialog.result() != QDialog.Accepted
    _choose(dialog, "target", "luma")
    assert _ok(dialog).isEnabled() and received[-1] is not None
    dialog.preview_box.setChecked(False)
    assert received[-1] is None


def test_playpal_block_switch_and_cancel_or_parse_error_keep_last_choice(
    qapp, tmp_path, monkeypatch
):
    first = ((23, 12, 45), (99, 37, 14))
    second = ((129, 4, 27), (7, 59, 3))
    path = _playpal(tmp_path / "source.playpal", first * 128, second * 128)
    received = []
    dialog = DitherDialog(DitherOperation(), _document(), preview=received.append)
    _choose(dialog, "target", "loaded")
    _browse(dialog, monkeypatch, path)
    assert dialog.values()["palette"] == first
    assert dialog.block_combo.count() == 2 and not dialog.block_combo.isHidden()
    assert dialog.block_combo.itemText(0) == "0 - base"
    dialog.block_combo.setCurrentIndex(1)
    assert dialog.values()["palette"] == second and _ok(dialog).isEnabled()
    previous_preview = received[-1]
    _browse(dialog, monkeypatch, "")
    bad = tmp_path / "broken.playpal"
    bad.write_bytes(b"broken")
    errors = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda _p, title, text: errors.append((title, text))
    )
    _browse(dialog, monkeypatch, bad)
    assert errors[0][0] == "Could not read palette" and "broken.playpal" in errors[0][1]
    assert received[-1] is previous_preview
    assert dialog.values()["palette"] == second and dialog.block_combo.currentIndex() == 1
    dialog._buttons.button(QDialogButtonBox.RestoreDefaults).click()
    assert dialog.values()["palette"] == () and dialog.block_combo.count() == 0


def test_paintnet_import_keeps_partly_clear_rgb_and_filters_duplicates(qapp, tmp_path, monkeypatch):
    usable = tmp_path / "usable.txt"
    usable.write_text("00112233\n80234567\nFF234567\n", encoding="ascii")
    dialog = DitherDialog(DitherOperation(), _document())
    _choose(dialog, "target", "loaded")
    _browse(dialog, monkeypatch, usable)
    assert dialog.values()["palette"] == ((35, 69, 103),)
    assert _ok(dialog).isEnabled()


def test_explicit_transparent_paintnet_block_is_not_padded_or_replaced(qapp, tmp_path, monkeypatch):
    usable = _playpal(tmp_path / "usable.playpal", ((35, 69, 103),) * 256)
    clear = tmp_path / "all-clear.txt"
    clear.write_text("00112233\n00ABCDEF\n", encoding="ascii")
    received = []
    dialog = DitherDialog(DitherOperation(), _document(), preview=received.append)
    _choose(dialog, "target", "loaded")
    _browse(dialog, monkeypatch, usable)
    assert dialog.values()["palette"] == ((35, 69, 103),)
    assert _ok(dialog).isEnabled() and received[-1] is not None
    _browse(dialog, monkeypatch, clear)
    assert dialog.values()["target"] == "loaded"
    assert dialog.values()["palette"] == ()
    assert "all entries are transparent" in dialog._refusal.text()
    assert not _ok(dialog).isEnabled() and received[-1] is None
    _choose(dialog, "target", "rgb")
    assert _ok(dialog).isEnabled() and received[-1] is not None


@pytest.mark.parametrize("malformed", [
    "source.playpal", [[1, 2]], [[1, 2, 3, 4]], [[1, True, 3]], [[1, 2.0, 3]],
    [[1, "2", 3]], [[-1, 2, 3]], [[1, 2, 256]], [[1, 2, 3]] * 257,
])
def test_rgb_list_schema_macro_and_preset_refuse_malformed_palette(malformed):
    operation = DitherOperation()
    option = operation.find_option("palette")
    assert isinstance(option, RgbListOption) and option.default == ()
    with pytest.raises(ValueError):
        option.clamp(malformed)
    values = {"palette": malformed}
    prepared, row, reason = macro.prepare(
        macro.Macro("bad", "Bad", (macro.MacroStep(operation.name, values),)),
        {operation.name: type(operation)},
    )
    assert prepared is None and row == 0 and "usable RGB list" in reason
    resolved, reason = preset_store.resolve_values(operation, values, "test preset")
    assert resolved is None and "usable RGB list" in reason


def test_palette_round_trips_through_preset_macro_and_transfer_after_source_deletion(
    window, tmp_path, monkeypatch,
):
    colours = tuple((255 - i, i, 17) for i in range(256))
    palette_path = _playpal(tmp_path / "source.playpal", colours)
    operation = DitherOperation()
    dialog = DitherDialog(operation, _document())
    _choose(dialog, "target", "loaded")
    _browse(dialog, monkeypatch, palette_path)
    values = dialog.values()
    assert values["palette"] == colours and _ok(dialog).isEnabled()
    palette_path.unlink()
    operations = {operation.name: type(operation)}
    preset_root = tmp_path / "presets"
    monkeypatch.setenv(preset_store.ENV_PRESET_PATH, str(preset_root))
    saved = preset_store.save("Imported", operation.name, values, preset_root, operations)
    [preset], failures = preset_store.load_all(preset_root, operation.name, operations)
    assert not failures and preset.values == values == saved.values
    assert json.loads(saved.path.read_text())["version"] == 1
    assert str(palette_path) not in saved.path.read_text()
    opened = DitherDialog(operation, _document())
    index = opened.preset_row.combo.findText("Imported")
    assert index > 0
    opened.preset_row.combo.setCurrentIndex(index)
    opened.preset_row.combo.activated.emit(index)
    assert opened.values() == values and _ok(opened).isEnabled()

    paths = [tmp_path / f"{stem}.png" for stem in ("before", "receiving")]
    for path in paths:
        png_doc.save(_document(), path)
        window.load_path(path)
    source, receiver = list(window._docset)
    window.activate_document(window._docset.index_of(source))
    monkeypatch.setattr(
        "daubed.ui.main_window.progress.open_progress", lambda *_: nullcontext(NULL_PROGRESS),
    )

    def forbidden(*_args, **_kwargs):
        pytest.fail("applied an imported palette by reopening a file")

    monkeypatch.setattr(palette_io, "read_palettes", forbidden)
    assert window._apply_operation(operation.name, values)
    transfer = window.show_transfer_steps()
    try:
        step, = transfer.checked_steps()
        assert step.values == values
        assert "Palette: 256 colours" in transfer.step_list.item(0).text()
        assert "Palette 256 colours" in macro.describe_step(step, operations)
        assert "Palette 256 colours" in macro.short_description(step, operations)
        recorded = macro.Macro("from-transfer", "From transfer", (step,))
        path = macro_store.save(recorded, tmp_path / "macros")
        [loaded], failures = macro_store.load_all(path.parent)
        assert not failures and loaded.steps == recorded.steps
        assert str(palette_path) not in path.read_text()
        assert json.loads(path.read_text())["version"] == 1
        assert (
            macro.replay(loaded, dialog_document := _document(), operations=operations).applied == 1
        )
        [(entry, outcome)] = transfer.apply()
        assert entry is receiver and outcome.applied == 1
        np.testing.assert_array_equal(
            source.document.active_layer.pixels, entry.document.active_layer.pixels
        )
        np.testing.assert_array_equal(
            source.document.active_layer.pixels, dialog_document.active_layer.pixels
        )
    finally:
        transfer.close()


def test_former_palette_replay_resolves_on_receiver_or_refuses():
    step = macro.MacroStep("dither", {"target": "former"})
    recorded = macro.Macro("former-source", "Former palette", (step,))
    former = Palette(np.array([(123, 199, 20, 0), (48, 0, 232, 1)], dtype=np.uint8), trns_length=2)
    assert macro.replay(recorded, doc := _document(former=former)).applied == 1
    assert tuple(doc.active_layer.pixels[0, 0]) == (48, 0, 232, 198)
    receiving = _document()
    before = receiving.active_layer.pixels.copy()
    outcome = macro.replay(recorded, receiving)
    assert not outcome.completed and "no usable former palette" in outcome.reason
    np.testing.assert_array_equal(receiving.active_layer.pixels, before)


def test_factory_copies_open_time_drawing_colours_as_opaque_rgb_then_replay_ignores_panel(window):
    panel = window.colours_panel
    panel.set_primary((2, 4, 6, 0))
    panel.set_secondary((201, 105, 203, 9))
    dialog = window.operation_dialog(DitherOperation(), _document(), window, preview=None)
    assert isinstance(dialog, DitherDialog)
    _choose(dialog, "target", "two")
    panel.set_primary((11, 12, 13, 255))
    panel.set_secondary((18, 17, 16, 255))
    dialog.use_drawing_button.click()
    values = dialog.values()
    assert values["colour_a"] == (2, 4, 6, 255)
    assert values["colour_b"] == (201, 105, 203, 255)
    assert dialog._fields["colour_b"].text() == "#C969CB"
    recorded = macro.Macro("picked", "Picked", (macro.MacroStep("dither", values),))
    assert macro.replay(recorded, receiving := _document()).applied == 1
    rgb = {tuple(pixel[:3]) for pixel in receiving.active_layer.pixels.reshape(-1, 4)}
    assert rgb == {(2, 4, 6), (201, 105, 203)}


def test_rejection_discards_the_draft_and_main_window_clears_its_preview(
    window, tmp_path, monkeypatch
):
    path = tmp_path / "image.png"
    png_doc.save(_document(), path)
    window.load_path(path)
    remembered = window._operation("dither")
    original = window.document.active_layer.pixels.copy()

    def reject(dialog):
        assert window.canvas.preview is not None
        _choose(dialog, "method", "dots")
        assert window.canvas.preview is not None
        dialog._buttons.button(QDialogButtonBox.Cancel).click()
        return dialog.result()

    monkeypatch.setattr(DitherDialog, "exec_", reject)
    window.run_operation("dither")
    assert window.canvas.preview is None
    assert remembered.option("method") == "bayer4"
    np.testing.assert_array_equal(window.document.active_layer.pixels, original)
