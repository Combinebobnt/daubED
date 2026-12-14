"""The New Image dialog as a widget: `exec_()` is never called here, so
nothing here can hit the "an unpatched modal aborts the process under
offscreen" trap. The window-level round trip through `_new_file_command`
lives in `test_main_window.py`, with `exec_` and the value accessors patched
the same way `test_editing_window.py` patches `LoadPaletteDialog`.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialogButtonBox

from daubed.core.document import Document, blank_document
from daubed.core.document_set import DocumentSet, OpenDocument
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.ui.new_image_dialog import NewImageDialog


def _palette(size=8, transparent_index=4) -> Palette:
    entries = np.zeros((size, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(size, dtype=np.uint8)
    entries[:, 3] = 255
    entries[transparent_index, 3] = 0
    return Palette(entries=entries, trns_length=transparent_index + 1)


def _indexed_document(palette=None) -> Document:
    palette = palette if palette is not None else _palette()
    return Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((3, 4), dtype=np.uint8), name="L0")],
        palette=palette,
    )


def _dialog(qapp, document_set=None, *, white=False) -> NewImageDialog:
    return NewImageDialog(Size(32, 24), white, document_set)


def _ok(dialog) -> bool:
    return dialog._buttons.button(QDialogButtonBox.Ok).isEnabled()


@pytest.fixture
def docset_with_both(qapp) -> DocumentSet:
    """One indexed document and one truecolour, so "listed the indexed ones"
    and "listed everything" are different answers."""
    docset = DocumentSet()
    docset.insert(OpenDocument(document=_indexed_document()))
    docset.insert(OpenDocument(document=blank_document(Size(4, 3))))
    return docset


def test_new_image_dialog_opens_on_truecolour_with_the_seeded_size(qapp):
    dialog = _dialog(qapp)
    assert dialog.result_size() == Size(32, 24)
    assert dialog.chosen_palette() is None
    assert _ok(dialog) is True


def test_new_image_dialog_can_open_on_indexed_with_ok_waiting_for_a_palette(qapp):
    """The pre-fill a remembered indexed answer asks for: no palette comes
    with it, so OK stays disabled until one is chosen."""
    dialog = NewImageDialog(Size(32, 24), True, None, indexed=True)
    assert dialog._indexed_radio.isChecked()
    assert not dialog._truecolour_radio.isChecked()
    assert dialog._palette_box.isEnabled()
    assert _ok(dialog) is False
    assert dialog.white_background() is True


def test_new_image_dialog_disables_ok_until_a_palette_is_chosen(qapp):
    dialog = _dialog(qapp)
    dialog._indexed_radio.setChecked(True)
    assert dialog.chosen_palette() is None
    assert _ok(dialog) is False, "Indexed with no palette is not a buildable document"

    dialog._truecolour_radio.setChecked(True)
    assert _ok(dialog) is True


def test_indexed_with_no_palette_says_what_is_missing(qapp):
    dialog = _dialog(qapp)
    dialog._indexed_radio.setChecked(True)
    assert dialog._consequence.text() == (
        "Choose a palette: an indexed image is defined by one."
    )


def _browse_to(monkeypatch, dialog, path):
    from daubed.ui import new_image_dialog

    monkeypatch.setattr(
        new_image_dialog.QFileDialog,
        "getOpenFileName",
        lambda *a, **k: (str(path), ""),
    )
    dialog._browse_for_palette()


def test_browsing_to_a_wad_names_its_playpal_and_offers_every_block(
    qapp, tmp_path, monkeypatch
):
    """The Block combo is live only because the file holds several blocks,
    the preview shows the chosen block, and switching blocks moves both."""
    from tests.test_palette_io import _build_wad, _rgb_block

    wad = tmp_path / "doom.wad"
    wad.write_bytes(
        _build_wad({"PLAYPAL": _rgb_block(1) + _rgb_block(2) + _rgb_block(3)})
    )
    dialog = _dialog(qapp)

    _browse_to(monkeypatch, dialog, wad)

    assert dialog._indexed_radio.isChecked()
    assert dialog._file_label.text() == "PLAYPAL"
    combo = dialog._block_combo
    assert combo.count() == 3
    assert combo.itemText(0) == "0 - base"
    assert combo.isEnabled()
    assert dialog.chosen_palette().to_rgb_bytes() == _rgb_block(1)
    assert dialog._preview._palette is dialog.chosen_palette()
    assert _ok(dialog) is True

    combo.setCurrentIndex(2)

    assert dialog.chosen_palette().to_rgb_bytes() == _rgb_block(3)
    assert dialog._preview._palette is dialog.chosen_palette()


def test_a_single_block_palette_file_leaves_the_block_combo_greyed(
    qapp, tmp_path, monkeypatch
):
    from tests.test_palette_io import _rgb_block

    raw = tmp_path / "one.pal"
    raw.write_bytes(_rgb_block(7))
    dialog = _dialog(qapp)

    _browse_to(monkeypatch, dialog, raw)

    assert dialog._block_combo.count() == 1
    assert not dialog._block_combo.isEnabled()
    assert dialog.chosen_palette().to_rgb_bytes() == _rgb_block(7)


def test_the_open_image_row_names_the_file_and_its_colour_count(qapp, tmp_path):
    from pathlib import Path

    docset = DocumentSet()
    docset.insert(
        OpenDocument(document=_indexed_document(), path=Path(tmp_path / "imp.png"))
    )
    docset.insert(
        OpenDocument(document=blank_document(Size(4, 3)), path=Path(tmp_path / "rgb.png"))
    )

    dialog = _dialog(qapp, docset)

    assert [dialog._open_combo.itemText(n) for n in range(dialog._open_combo.count())] == [
        "imp.png (8 colours)"
    ]


def test_new_image_dialog_lists_only_indexed_open_documents(docset_with_both, qapp):
    dialog = _dialog(qapp, docset_with_both)
    assert len(dialog._open_documents) == 1
    assert dialog._open_documents[0].document.kind is PixelKind.INDEX8

    dialog._indexed_radio.setChecked(True)
    dialog._from_open_radio.setChecked(True)
    assert dialog.chosen_palette() is docset_with_both[0].document.palette
    assert _ok(dialog) is True


def test_new_image_dialog_disables_the_copy_source_with_nothing_indexed_open(qapp):
    docset = DocumentSet()
    docset.insert(OpenDocument(document=blank_document(Size(4, 3))))
    dialog = _dialog(qapp, docset)
    assert dialog._from_open_radio.isEnabled() is False
    assert dialog._from_open_radio.toolTip()


def test_new_image_dialog_warns_when_the_palette_has_no_white_entry(
    docset_with_both, qapp
):
    """The consequence line is `blank_fill_index`'s own warning, not a second
    description that could disagree with the document actually built."""
    dialog = _dialog(qapp, docset_with_both, white=True)
    dialog._indexed_radio.setChecked(True)
    dialog._from_open_radio.setChecked(True)
    assert "no white entry" in dialog._consequence.text()

    dialog._white_box.setChecked(False)
    assert "no white entry" not in dialog._consequence.text()


def test_new_image_dialog_names_the_background_index_it_will_fill_with(qapp):
    """With nothing to warn about, the line still says which entry the
    background got, since on a Doom palette white is index 4, not 0."""
    entries = _palette(transparent_index=2).entries.copy()
    entries[5] = (255, 255, 255, 255)
    palette = Palette(entries=entries, trns_length=3)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=_indexed_document(palette)))
    dialog = _dialog(qapp, docset, white=True)
    dialog._indexed_radio.setChecked(True)
    dialog._from_open_radio.setChecked(True)
    assert dialog._consequence.text() == "8 colours. Background: index 5 (white)."

    dialog._white_box.setChecked(False)
    assert dialog._consequence.text() == (
        "8 colours. Background: index 2 (transparent)."
    )


def test_new_image_dialog_warns_that_a_fully_opaque_palette_cannot_take_layers(qapp):
    entries = np.array([[10, 20, 30, 255], [40, 50, 60, 255]], dtype=np.uint8)
    docset = DocumentSet()
    docset.insert(
        OpenDocument(document=_indexed_document(Palette(entries=entries, trns_length=None)))
    )
    dialog = _dialog(qapp, docset)
    dialog._indexed_radio.setChecked(True)
    dialog._from_open_radio.setChecked(True)
    assert "new layers cannot be added" in dialog._consequence.text()
    assert _ok(dialog) is True, "a fully opaque palette warns rather than refuses"


def test_two_open_copies_of_one_file_get_distinguishable_combo_rows(qapp, tmp_path):
    """Selection is by index, so two identical rows still work, which is
    exactly why this goes unnoticed: the user picks one of two rows nothing on
    screen can tell apart."""
    from pathlib import Path

    path = Path(tmp_path / "sprite.png")
    docset = DocumentSet()
    docset.insert(OpenDocument(document=_indexed_document(), path=path))
    docset.insert(OpenDocument(document=_indexed_document(), path=path))

    dialog = _dialog(qapp, docset)
    labels = [dialog._open_combo.itemText(n) for n in range(2)]

    assert labels[0].startswith("sprite.png (1)")
    assert labels[1].startswith("sprite.png (2)")
