"""Convert to Indexed and Load Palette reopen on their last accepted answer.

A file palette comes back as the blocks that were read, never read again,
so each reopen here patches the reader to fail. A remembered source the
image can no longer take falls back to the default with match, method and
amount kept.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from daubed.core import convert
from daubed.core.document import Document
from daubed.core.document_set import DocumentSet, OpenDocument
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import palette_io
from daubed.ui import dialog_memory
from daubed.ui.palette_dialogs import (
    DITHER_METHODS,
    ConvertAnswer,
    ConvertToIndexedDialog,
    LoadPaletteDialog,
)
from tests.test_editing_window import (  # noqa: F401  (fixtures)
    _pick_palette_file,
    _write_pal,
    foreign,
    opened,
)

#: Not the combo's first entry, so a restore that drops it reads as a change.
OTHER_METHOD = DITHER_METHODS[2][1]


def _forbid_reading(monkeypatch):
    def fail(*_a, **_k):
        raise AssertionError("a remembered palette was read again")

    monkeypatch.setattr(palette_io, "read_palettes", fail)


def _drive(monkeypatch, cls, act=None, result=QDialog.Accepted) -> list:
    seen = []

    def fake_exec(self):
        seen.append(self)
        if act is not None:
            act(self)
        return result

    monkeypatch.setattr(cls, "exec_", fake_exec)
    return seen


def _indexed_entry() -> OpenDocument:
    entries = np.array([(0, 0, 0, 0), (200, 10, 10, 255), (10, 10, 200, 255)], dtype=np.uint8)
    doc = Document(
        size=Size(2, 2), kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ones((2, 2), dtype=np.uint8), name="L0")],
        palette=Palette(entries=entries, trns_length=3),
    )
    return OpenDocument(document=doc)


def _docset(*entries) -> DocumentSet:
    docset = DocumentSet()
    for entry in entries:
        docset.insert(entry)
    return docset


def _rgba_doc() -> Document:
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[:] = (200, 10, 10, 255)
    return Document(size=Size(2, 2), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


# ----------------------------------------------------------------------
# Convert to Indexed
# ----------------------------------------------------------------------


def test_convert_from_a_file_undo_reopen_holds_source_and_matching(
    foreign, tmp_path, monkeypatch
):
    window = foreign
    pal_path = tmp_path / "three.pal"
    _write_pal(pal_path, blocks=3)
    palette_set = palette_io.read_palettes(str(pal_path))

    def pick(dialog):
        dialog._hold_file(palette_set, 1)
        dialog._from_file_radio.setChecked(True)
        dialog._nearest_radio.setChecked(True)
        dialog._method.setCurrentIndex(dialog._method.findData(OTHER_METHOD))
        dialog._dither.setValue(60)

    _drive(monkeypatch, ConvertToIndexedDialog, pick)
    window.convert_to_indexed()
    assert window.document.kind is PixelKind.INDEX8

    window.undo()
    assert window.document.kind is PixelKind.RGBA8
    _forbid_reading(monkeypatch)
    seen = _drive(monkeypatch, ConvertToIndexedDialog, result=QDialog.Rejected)
    window.convert_to_indexed()

    dialog = seen[0]
    assert dialog._from_file_radio.isChecked()
    assert dialog._block_combo.currentIndex() == 1
    assert dialog.chosen_palette() is palette_set.palettes[1]
    assert dialog.match() is convert.MatchStrategy.CLOSEST
    assert dialog.dither_method() == OTHER_METHOD
    assert dialog.dither_amount() == 60


def test_a_closed_open_image_source_falls_back_keeping_the_rest(qapp):
    gone = _indexed_entry()
    remembered = ConvertAnswer(
        source="open", file_set=None, block=0, open_uid=gone.uid,
        nearest=True, method=OTHER_METHOD, amount=60,
    )
    dialog = ConvertToIndexedDialog(
        _rgba_doc(), _docset(_indexed_entry()), remembered=remembered
    )

    assert dialog.uses_own_colours()
    assert dialog._nearest_radio.isChecked()
    assert dialog._method.currentData() == OTHER_METHOD
    assert dialog._dither.value() == 60


def test_a_still_open_image_source_comes_back(qapp):
    first, kept = _indexed_entry(), _indexed_entry()
    remembered = ConvertAnswer(
        source="open", file_set=None, block=0, open_uid=kept.uid,
        nearest=False, method=OTHER_METHOD, amount=60,
    )
    dialog = ConvertToIndexedDialog(_rgba_doc(), _docset(first, kept), remembered=remembered)

    assert dialog._from_open_radio.isChecked()
    assert dialog.chosen_palette() is kept.document.palette


def _too_many_colours_doc() -> Document:
    """17 x 17 distinct opaque colours, past the 256 an own palette can hold."""
    values = np.arange(17 * 17, dtype=np.uint32)
    pixels = np.zeros((17, 17, 4), dtype=np.uint8)
    pixels[..., 0] = (values % 256).reshape(17, 17)
    pixels[..., 1] = (values // 256).reshape(17, 17)
    pixels[..., 3] = 255
    return Document(
        size=Size(17, 17), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def test_a_remembered_own_colours_source_falls_back_past_256_colours(qapp):
    remembered = ConvertAnswer(
        source="own", file_set=None, block=0, open_uid=None,
        nearest=True, method=OTHER_METHOD, amount=60,
    )
    dialog = ConvertToIndexedDialog(_too_many_colours_doc(), remembered=remembered)

    assert not dialog._own_radio.isEnabled()
    assert not dialog.uses_own_colours()
    assert dialog._from_file_radio.isChecked()
    assert dialog._nearest_radio.isChecked()
    assert dialog._method.currentData() == OTHER_METHOD
    assert dialog._dither.value() == 60


def test_convert_restore_defaults_then_cancel_leaves_the_memory(foreign, monkeypatch):
    def pick(dialog):
        dialog._dither.setValue(60)

    _drive(monkeypatch, ConvertToIndexedDialog, pick)
    foreign.convert_to_indexed()
    foreign.undo()
    before = foreign._dialog_memory.recall(dialog_memory.CONVERT_TO_INDEXED)
    assert before is not None and before.amount == 60

    def restore(dialog):
        dialog._buttons.button(QDialogButtonBox.RestoreDefaults).click()
        assert dialog._dither.value() == 100

    _drive(monkeypatch, ConvertToIndexedDialog, restore, result=QDialog.Rejected)
    foreign.convert_to_indexed()

    assert foreign._dialog_memory.recall(dialog_memory.CONVERT_TO_INDEXED) is before


def test_convert_cancel_records_nothing(foreign, monkeypatch):
    def pick(dialog):
        dialog._dither.setValue(60)

    _drive(monkeypatch, ConvertToIndexedDialog, pick, result=QDialog.Rejected)
    foreign.convert_to_indexed()
    assert foreign._dialog_memory.recall(dialog_memory.CONVERT_TO_INDEXED) is None


def test_convert_restore_defaults_drops_the_held_file(qapp, tmp_path):
    pal_path = tmp_path / "three.pal"
    _write_pal(pal_path, blocks=3)
    remembered = ConvertAnswer(
        source="file", file_set=palette_io.read_palettes(str(pal_path)), block=2,
        open_uid=None, nearest=True, method=OTHER_METHOD, amount=60,
    )
    dialog = ConvertToIndexedDialog(_rgba_doc(), remembered=remembered)
    assert dialog._from_file_radio.isChecked()

    dialog._buttons.button(QDialogButtonBox.RestoreDefaults).click()

    assert dialog.uses_own_colours()
    assert dialog._file_label.text() == "(none chosen)"
    assert dialog._block_combo.count() == 0
    assert dialog.answer().file_set is None
    assert dialog._exact_radio.isChecked()
    assert dialog._method.currentIndex() == 0
    assert dialog._dither.value() == 100


# ----------------------------------------------------------------------
# Load Palette
# ----------------------------------------------------------------------


def _remap_block_2(dialog):
    dialog._remap_radio.setChecked(True)
    dialog._method.setCurrentIndex(dialog._method.findData(OTHER_METHOD))
    dialog._dither.setValue(60)
    dialog._combo.setCurrentIndex(2)


def test_load_palette_undo_reopen_same_file_holds_everything(opened, tmp_path, monkeypatch):
    window, _ = opened
    pal_path = tmp_path / "three.pal"
    _write_pal(pal_path, blocks=3)
    _pick_palette_file(monkeypatch, pal_path)
    _drive(monkeypatch, LoadPaletteDialog, _remap_block_2)
    window.load_palette()
    window.undo()

    seen = _drive(monkeypatch, LoadPaletteDialog, result=QDialog.Rejected)
    window.load_palette()

    dialog = seen[0]
    assert dialog.mode() == "remap"
    assert dialog.dither_method() == OTHER_METHOD
    assert dialog.dither_amount() == 60
    assert dialog._combo.currentIndex() == 2


def test_load_palette_from_another_file_keeps_mode_not_block(opened, tmp_path, monkeypatch):
    window, _ = opened
    first, second = tmp_path / "first.pal", tmp_path / "second.pal"
    _write_pal(first, blocks=3)
    _write_pal(second, blocks=3, seed=2)
    _pick_palette_file(monkeypatch, first)
    _drive(monkeypatch, LoadPaletteDialog, _remap_block_2)
    window.load_palette()

    _pick_palette_file(monkeypatch, second)
    seen = _drive(monkeypatch, LoadPaletteDialog, result=QDialog.Rejected)
    window.load_palette()

    assert seen[0].mode() == "remap"
    assert seen[0]._combo.currentIndex() == 0


def test_load_palette_restore_defaults_then_cancel_leaves_the_memory(
    opened, tmp_path, monkeypatch
):
    window, _ = opened
    pal_path = tmp_path / "three.pal"
    _write_pal(pal_path, blocks=3)
    _pick_palette_file(monkeypatch, pal_path)
    _drive(monkeypatch, LoadPaletteDialog, _remap_block_2)
    window.load_palette()
    window.undo()
    before = window._dialog_memory.recall(dialog_memory.LOAD_PALETTE)
    assert before is not None

    def restore(dialog):
        dialog._buttons.button(QDialogButtonBox.RestoreDefaults).click()
        assert dialog.mode() == "attach"

    _drive(monkeypatch, LoadPaletteDialog, restore, result=QDialog.Rejected)
    window.load_palette()

    assert window._dialog_memory.recall(dialog_memory.LOAD_PALETTE) is before


def test_load_palette_restore_defaults(opened, tmp_path):
    window, _ = opened
    pal_path = tmp_path / "three.pal"
    _write_pal(pal_path, blocks=3)
    palette_set = palette_io.read_palettes(str(pal_path))
    from daubed.ui.palette_dialogs import LoadPaletteAnswer

    dialog = LoadPaletteDialog(
        palette_set, window.document, initial_block=2,
        remembered=LoadPaletteAnswer("remap", OTHER_METHOD, 60, str(pal_path), 2),
    )
    assert dialog.mode() == "remap"
    dialog._buttons.button(QDialogButtonBox.RestoreDefaults).click()

    assert dialog.mode() == "attach"
    assert dialog._method.currentIndex() == 0
    assert dialog._dither.value() == 100
    assert dialog._combo.currentIndex() == 0
