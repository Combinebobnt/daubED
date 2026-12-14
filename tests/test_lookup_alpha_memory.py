"""Color Lookup and Alpha from Layer reopen on their last accepted answer.

Color Lookup comes back holding the applied table itself, so a reopen with
the reader failing still shows and applies it. Alpha from Layer's source is
a layer of this image, so it comes back only while the image still has it.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.ui import dialog_memory
from daubed.ui.alpha_from_layer_dialog import AlphaFromLayerDialog, AlphaSourceAnswer
from daubed.ui.color_lookup_dialog import ColorLookupDialog
from tests.test_channel_commands import _adopt as _adopt_masks
from tests.test_color_lookup import _adopt, _rgba_doc, _write_cube


def _drive(monkeypatch, cls, act=None, result=QDialog.Accepted) -> list:
    seen = []

    def fake_exec(self):
        seen.append(self)
        if act is not None:
            act(self)
        if result == QDialog.Accepted:
            self.accept()
            return self.result()
        return result

    monkeypatch.setattr(cls, "exec_", fake_exec)
    return seen


def _restore_button(dialog):
    return dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults)


# ----------------------------------------------------------------------
# Color Lookup
# ----------------------------------------------------------------------


def _load_at_40(path):
    def act(dialog):
        dialog.load_path(path)
        dialog.strength.setValue(40)
    return act


def test_lookup_undo_reopen_holds_the_table_and_strength(window, monkeypatch, tmp_path):
    doc = _adopt(window, _rgba_doc())
    path = _write_cube(tmp_path / "swap.cube")
    _drive(monkeypatch, ColorLookupDialog, _load_at_40(path))
    window.color_lookup()
    applied = doc.active_layer.pixels.copy()
    window.undo()

    (tmp_path / "swap.cube").write_text("garbage")
    previews = []
    seen = _drive(
        monkeypatch, ColorLookupDialog,
        lambda _dialog: previews.append(window.canvas.preview), result=QDialog.Rejected,
    )
    window.color_lookup()

    assert previews[0] is not None, "the held table did not preview as the dialog opened"
    dialog = seen[0]
    lut, held_path, strength = dialog.values()
    assert lut is not None and held_path == path and strength == 40
    assert dialog.file_name.text() == "swap.cube"
    assert "3D, 2 x 2 x 2" in dialog.summary.text()
    assert dialog._ok.isEnabled()

    _drive(monkeypatch, ColorLookupDialog)
    window.color_lookup()
    np.testing.assert_array_equal(doc.active_layer.pixels, applied)


def test_lookup_cancel_records_nothing(window, monkeypatch, tmp_path):
    _adopt(window, _rgba_doc())
    path = _write_cube(tmp_path / "swap.cube")
    _drive(monkeypatch, ColorLookupDialog, _load_at_40(path), result=QDialog.Rejected)
    window.color_lookup()
    assert window._dialog_memory.recall(dialog_memory.COLOR_LOOKUP) is None


def test_lookup_restore_defaults_drops_the_table(window, monkeypatch, tmp_path):
    _adopt(window, _rgba_doc())
    path = _write_cube(tmp_path / "swap.cube")
    _drive(monkeypatch, ColorLookupDialog, _load_at_40(path))
    window.color_lookup()
    before = window._dialog_memory.recall(dialog_memory.COLOR_LOOKUP)

    def restore(dialog):
        _restore_button(dialog).click()
        assert dialog.lut is None
        assert dialog.strength.value() == 100
        assert dialog.file_name.text() == "No lookup table loaded."
        assert dialog.summary.text() == ""
        assert not dialog._ok.isEnabled()
        assert window.canvas.preview is None

    _drive(monkeypatch, ColorLookupDialog, restore, result=QDialog.Rejected)
    window.color_lookup()
    assert window._dialog_memory.recall(dialog_memory.COLOR_LOOKUP) is before
    assert before.strength == 40


# ----------------------------------------------------------------------
# Alpha from Layer
# ----------------------------------------------------------------------


def _pick(uid, mode):
    def act(dialog):
        dialog.source.setCurrentIndex(dialog.source.findData(uid))
        dialog.mode.setCurrentIndex(dialog.mode.findData(mode))
    return act


def test_alpha_undo_reopen_holds_source_and_channel(window, monkeypatch):
    _doc, _target, _first, second = _adopt_masks(window)
    _drive(monkeypatch, AlphaFromLayerDialog, _pick(second.uid, "luma"))
    window.alpha_from_layer()
    window.undo()

    seen = _drive(monkeypatch, AlphaFromLayerDialog, result=QDialog.Rejected)
    window.alpha_from_layer()
    assert seen[0].values() == (second.uid, "luma")


def test_alpha_restore_defaults_then_cancel_leaves_the_memory(window, monkeypatch):
    _doc, _target, _first, second = _adopt_masks(window)
    _drive(monkeypatch, AlphaFromLayerDialog, _pick(second.uid, "luma"))
    window.alpha_from_layer()
    window.undo()
    before = window._dialog_memory.recall(dialog_memory.ALPHA_FROM_LAYER)
    assert before is not None

    def restore(dialog):
        _restore_button(dialog).click()
        assert dialog.values() == (None, "alpha")

    _drive(monkeypatch, AlphaFromLayerDialog, restore, result=QDialog.Rejected)
    window.alpha_from_layer()

    assert window._dialog_memory.recall(dialog_memory.ALPHA_FROM_LAYER) is before


def test_a_deleted_source_reopens_unchosen_with_the_channel_kept(qapp):
    target = Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="Ink")
    other = Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="Mask")
    doc = Document(size=Size(2, 2), kind=PixelKind.RGBA8, layers=[other, target])
    gone_uid = max(other.uid, target.uid) + 1000

    dialog = AlphaFromLayerDialog(
        doc, target, lambda uid: (None, ""), None, preview=lambda spec: None,
        remembered=AlphaSourceAnswer(gone_uid, "luma"),
    )
    assert dialog.values() == (None, "luma")
    assert dialog.source.currentIndex() == 0  # the "Choose a source layer" row


def test_alpha_restore_defaults(qapp):
    target = Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="Ink")
    other = Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="Mask")
    doc = Document(size=Size(2, 2), kind=PixelKind.RGBA8, layers=[other, target])
    dialog = AlphaFromLayerDialog(
        doc, target, lambda uid: (None, ""), None, preview=lambda spec: None,
        remembered=AlphaSourceAnswer(other.uid, "luma"),
    )
    assert dialog.values() == (other.uid, "luma")
    _restore_button(dialog).click()
    assert dialog.values() == (None, "alpha")
