"""Load Palette and Recolour Entries as widgets: `exec_()` is never called
here, so nothing here can hit the "an unpatched modal aborts the process
under offscreen" trap. Window-level round trips through the real slots live
in `test_editing_window.py`, with `exec_` and the value accessors patched the
same way `test_geometry_menu.py` patches `GeometryDialog`.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialogButtonBox

from daubed.core import palette_ops
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io.palette_io import PaletteSet
from daubed.ui.palette_dialogs import (
    LoadPaletteDialog,
    RecolourEntriesDialog,
    consequences_for,
)


def _palette(size=4, transparent_index=0) -> Palette:
    entries = np.zeros((size, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(size, dtype=np.uint8)
    entries[:, 3] = 255
    if transparent_index is not None:
        entries[transparent_index, 3] = 0
    return Palette(entries=entries, trns_length=size)


def _document(palette=None, max_index=1, save_bit_depth=8) -> Document:
    pixels = np.zeros((3, 4), dtype=np.uint8)
    pixels[0, 0] = max_index
    return Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        palette=palette if palette is not None else _palette(),
        save_bit_depth=save_bit_depth,
        layers=[Layer(pixels=pixels)],
    )


# ----------------------------------------------------------------------
# consequences_for: pure logic, no Qt
# ----------------------------------------------------------------------


def test_no_consequence_for_a_plain_same_size_swap():
    doc = _document(max_index=1)
    lines, refusal = consequences_for(doc, _palette(size=4, transparent_index=0))
    assert lines == []
    assert refusal is None


def test_refusal_when_the_palette_is_shorter_than_the_highest_index_in_use():
    doc = _document(max_index=5)
    lines, refusal = consequences_for(doc, _palette(size=4))
    assert refusal is not None
    assert "index 5" in refusal
    assert lines == []


def test_a_floating_pieces_index_counts_toward_the_too_short_refusal():
    """A lifted Move piece is erased from the layer, so its indices reach the
    check only as `floating_max_index`. Here the layer alone would pass.

    Revert: read `document.max_index_in_use()` alone in `consequences_for`.
    The refusal is None and the short palette would attach.
    """
    doc = _document(max_index=1)
    lines, refusal = consequences_for(doc, _palette(size=4), floating_max_index=5)
    assert refusal is not None
    assert "index 5" in refusal
    assert lines == []


def test_no_floating_piece_leaves_the_refusal_to_the_layers():
    """Guard: without a piece (None) the answer is the layers' alone."""
    doc = _document(max_index=1)
    assert consequences_for(doc, _palette(size=4), floating_max_index=None) == (
        consequences_for(doc, _palette(size=4))
    )
    assert consequences_for(doc, _palette(size=4))[1] is None


IMAGE_ONLY = "but the image uses"
IMAGE_OR_PIECE = "but the image or the piece being moved uses"


def test_the_refusal_names_the_piece_when_only_the_piece_is_out_of_range():
    """The image alone fits, so "the image uses index 5" would send the user
    looking through layers that do not hold it.

    Revert: drop the `piece_exceeds` subject in `consequences_for`. The
    refusal says "the image uses" again.
    """
    doc = _document(max_index=1)
    _lines, refusal = consequences_for(doc, _palette(size=4), floating_max_index=5)
    assert IMAGE_OR_PIECE in refusal
    assert "index 5" in refusal


def test_the_refusal_names_the_piece_whenever_it_is_out_of_range():
    """With both past the end the piece is still named, whichever index is
    higher: it is one of the things the user has to fix."""
    doc = _document(max_index=7)
    _lines, refusal = consequences_for(doc, _palette(size=4), floating_max_index=5)
    assert IMAGE_OR_PIECE in refusal
    assert "index 7" in refusal


@pytest.mark.parametrize("floating_max_index", [None, 2])
def test_the_refusal_names_only_the_image_when_no_piece_is_out_of_range(
    floating_max_index,
):
    """No piece, or one that fits: the image is what is too high."""
    doc = _document(max_index=5)
    _lines, refusal = consequences_for(
        doc, _palette(size=4), floating_max_index=floating_max_index
    )
    assert IMAGE_ONLY in refusal
    assert "piece" not in refusal
    assert "index 5" in refusal


def test_a_promotion_is_named_when_the_new_palette_needs_more_bits():
    doc = _document(max_index=1, save_bit_depth=4)
    lines, refusal = consequences_for(doc, _palette(size=256))
    assert refusal is None
    assert any("promoted to 8" in line for line in lines)


def test_a_lost_transparent_entry_is_named():
    doc = _document(palette=_palette(size=4, transparent_index=0), max_index=1)
    opaque = _palette(size=4, transparent_index=None)
    lines, refusal = consequences_for(doc, opaque)
    assert refusal is None
    assert any("no transparent entry" in line for line in lines)


def test_no_transparency_warning_when_neither_palette_has_one():
    doc = _document(palette=_palette(size=4, transparent_index=None), max_index=1)
    lines, _refusal = consequences_for(doc, _palette(size=4, transparent_index=None))
    assert not any("transparent" in line for line in lines)


# ----------------------------------------------------------------------
# LoadPaletteDialog: widget state, never exec_()'d
# ----------------------------------------------------------------------


def test_ok_is_disabled_when_the_palette_refuses(qapp):
    doc = _document(max_index=5)
    palette_set = PaletteSet(
        palettes=(_palette(size=4),), source="test", block_labels=("0",)
    )
    dialog = LoadPaletteDialog(palette_set, doc)
    assert not dialog._buttons.button(QDialogButtonBox.Ok).isEnabled()
    dialog.deleteLater()


def test_ok_is_disabled_when_only_the_floating_piece_is_out_of_range(qapp):
    """The layer fits a 4-entry palette; the floating piece's index 200 does
    not, so the dialog greys OK just as the window would refuse.

    Revert: drop `floating_max_index=` from `_refresh`'s `consequences_for`
    call. OK stays enabled.
    """
    doc = _document(max_index=1)
    palette_set = PaletteSet(
        palettes=(_palette(size=4),), source="test", block_labels=("0",)
    )
    dialog = LoadPaletteDialog(palette_set, doc, floating_max_index=200)
    assert not dialog._buttons.button(QDialogButtonBox.Ok).isEnabled()
    assert "index 200" in dialog._consequence.text()
    assert IMAGE_OR_PIECE in dialog._consequence.text()
    dialog.deleteLater()


def test_ok_is_enabled_for_an_unremarkable_swap(qapp):
    doc = _document(max_index=1)
    palette_set = PaletteSet(
        palettes=(_palette(size=4),), source="test", block_labels=("0",)
    )
    dialog = LoadPaletteDialog(palette_set, doc)
    assert dialog._buttons.button(QDialogButtonBox.Ok).isEnabled()
    dialog.deleteLater()


def test_switching_blocks_changes_the_chosen_palette(qapp):
    doc = _document(max_index=1)
    block_a, block_b = _palette(size=4), _palette(size=8)
    palette_set = PaletteSet(
        palettes=(block_a, block_b), source="test", block_labels=("0", "1")
    )
    dialog = LoadPaletteDialog(palette_set, doc)
    assert dialog.chosen_palette() is block_a

    dialog._combo.setCurrentIndex(1)
    assert dialog.chosen_palette() is block_b
    dialog.deleteLater()


def test_an_initial_block_is_honoured(qapp):
    doc = _document(max_index=1)
    block_a, block_b = _palette(size=4), _palette(size=8)
    palette_set = PaletteSet(
        palettes=(block_a, block_b), source="test", block_labels=("0", "1")
    )
    dialog = LoadPaletteDialog(palette_set, doc, initial_block=1)
    assert dialog.chosen_palette() is block_b
    dialog.deleteLater()


def test_the_preview_scrolls_rather_than_clips_a_full_256_entry_block(qapp):
    """Regression: an earlier version fixed the preview to a size sized for
    the worst case, which fit a 256-entry block but could not compress when
    the dialog was resized smaller than that - the layout overlapped the
    consequence text below it instead of scrolling. A scroll area is the
    fix, the same one `PalettePanel.strip_scroll` uses and for the same
    reason: every entry must stay reachable regardless of how little height
    the dialog has, and the widgets around the preview must not overlap it."""
    doc = _document(max_index=1)
    wide = _palette(size=256, transparent_index=None)
    palette_set = PaletteSet(
        palettes=(wide,), source="PLAYPAL", block_labels=("0",)
    )
    dialog = LoadPaletteDialog(palette_set, doc)
    assert dialog._preview.rows() == 16
    dialog.resize(300, 500)
    dialog.show()
    qapp.processEvents()
    dialog.resize(300, 120)
    qapp.processEvents()

    assert dialog._preview_scroll.verticalScrollBar().isVisible()
    # Still reachable at the bottom of a squeezed dialog: nothing about the
    # widget shrinking makes the last swatch permanently unreachable.
    dialog._preview.set_selected(255)
    assert dialog._preview.selected_index == 255
    dialog.deleteLater()


# ----------------------------------------------------------------------
# ConvertToIndexedDialog: widget state, never exec_()'d
# ----------------------------------------------------------------------


def _truecolour(colours) -> Document:
    pixels = np.array([colours], dtype=np.uint8)
    return Document(
        size=Size(len(colours), 1),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels)],
    )


def _ok(dialog) -> bool:
    return dialog._buttons.button(QDialogButtonBox.Ok).isEnabled()


@pytest.fixture
def convert_dialog(qapp):
    """Builds the dialog and disposes of it at teardown."""
    from daubed.ui.palette_dialogs import ConvertToIndexedDialog
    from tests.qt_teardown import dispose

    built = []

    def build(document, document_set=None, **kwargs):
        dialog = ConvertToIndexedDialog(document, document_set, **kwargs)
        built.append(dialog)
        return dialog

    yield build
    for dialog in built:
        dispose(qapp, dialog)


def test_the_images_own_colours_are_the_default_and_convert_exactly(convert_dialog):
    doc = _truecolour([(9, 0, 0, 255), (1, 0, 0, 255), (4, 4, 4, 0)])
    dialog = convert_dialog(doc)

    assert dialog._own_radio.isChecked()
    assert "(3)" in dialog._own_radio.text()
    palette = dialog.chosen_palette()
    np.testing.assert_array_equal(
        palette.entries, [(0, 0, 0, 0), (1, 0, 0, 255), (9, 0, 0, 255)]
    )
    assert dialog._preview._palette is palette
    assert dialog._consequence.text() == "3 colours. Converts exactly."
    assert _ok(dialog)


def test_more_than_256_colours_disables_the_own_colours_source(convert_dialog):
    colours = [(n % 256, n // 256, 0, 255) for n in range(300)]
    dialog = convert_dialog(_truecolour(colours))

    assert not dialog._own_radio.isEnabled()
    assert "300" in dialog._own_radio.text()
    assert dialog._from_file_radio.isChecked()
    assert dialog.chosen_palette() is None
    assert not _ok(dialog)


def _open_indexed(palette):
    from daubed.core.document_set import DocumentSet, OpenDocument

    docset = DocumentSet()
    docset.insert(
        OpenDocument(
            document=Document(
                size=Size(1, 1),
                kind=PixelKind.INDEX8,
                layers=[Layer(pixels=np.zeros((1, 1), np.uint8))],
                palette=palette,
            )
        )
    )
    return docset


def test_an_open_images_palette_missing_a_colour_names_the_refusal(convert_dialog):
    doc = _truecolour([(1, 0, 0, 255), (2, 0, 0, 255)])
    palette = _palette(size=2, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette))

    dialog._from_open_radio.setChecked(True)

    assert dialog.chosen_palette() is palette
    assert "no exact entry" in dialog._consequence.text()
    assert not _ok(dialog)


def test_an_open_images_palette_holding_every_colour_converts(convert_dialog):
    doc = _truecolour([(1, 0, 0, 255), (2, 0, 0, 255)])
    palette = _palette(size=4, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette))

    dialog._from_open_radio.setChecked(True)

    assert dialog._consequence.text() == "4 colours. Converts exactly."
    assert _ok(dialog)


def test_the_open_image_source_is_disabled_with_nothing_indexed_open(convert_dialog):
    dialog = convert_dialog(_truecolour([(1, 0, 0, 255)]))
    assert not dialog._from_open_radio.isEnabled()


def test_a_palette_file_offers_every_block_and_dry_runs_the_chosen_one(
    convert_dialog, tmp_path, monkeypatch
):
    from daubed.ui import palette_dialogs
    from tests.test_palette_io import _build_wad, _rgb_block

    wad = tmp_path / "doom.wad"
    wad.write_bytes(_build_wad({"PLAYPAL": _rgb_block(1) + _rgb_block(2)}))
    monkeypatch.setattr(
        palette_dialogs.QFileDialog,
        "getOpenFileName",
        lambda *a, **k: (str(wad), ""),
    )
    dialog = convert_dialog(_truecolour([(250, 250, 250, 255)]))

    dialog._browse_for_palette()

    assert dialog._from_file_radio.isChecked()
    assert dialog._block_combo.count() == 2
    assert dialog._block_combo.isEnabled()
    assert dialog.chosen_palette().to_rgb_bytes() == _rgb_block(1)
    assert "no exact entry" in dialog._consequence.text()
    assert not _ok(dialog)
    dialog._block_combo.setCurrentIndex(1)
    assert dialog.chosen_palette().to_rgb_bytes() == _rgb_block(2)


# ----------------------------------------------------------------------
# RecolourEntriesDialog: widget state, never exec_()'d
# ----------------------------------------------------------------------


def test_header_names_a_contiguous_range(qapp):
    palette = _palette(size=16)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(palette, (4, 5, 6), counts, lambda c, t: None)
    assert dialog._header_text() == "3 entries selected (indices 4-6)"
    dialog.deleteLater()


def test_header_names_only_a_count_when_not_contiguous(qapp):
    palette = _palette(size=16)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(palette, (4, 6, 9), counts, lambda c, t: None)
    assert dialog._header_text() == "3 entries selected"
    dialog.deleteLater()


def test_set_all_to_applies_the_chosen_colour_to_every_marked_entry(qapp):
    palette = _palette(size=16)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(
        palette, (2, 3), counts, lambda current, title: (9, 9, 9, 200)
    )
    dialog._pick_colour()
    assert dialog.changes() == {2: (9, 9, 9, 200), 3: (9, 9, 9, 200)}
    dialog.deleteLater()


def test_a_cancelled_colour_pick_leaves_the_mode_unchanged(qapp):
    palette = _palette(size=16)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(palette, (2, 3), counts, lambda c, t: None)
    before = dialog.changes()
    dialog._pick_colour()
    assert dialog.changes() == before
    dialog.deleteLater()


def test_shift_by_never_touches_alpha(qapp):
    palette = _palette(size=16, transparent_index=2)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(palette, (2, 3), counts, lambda c, t: None)
    dialog._shift_radio.setChecked(True)
    dialog._hue.setValue(90)
    dialog._recompute()

    changes = dialog.changes()
    for index, rgba in changes.items():
        assert rgba[3] == palette.entries[index][3]
    dialog.deleteLater()


def test_turning_a_shift_knob_switches_out_of_set_all_to(qapp):
    """Regression: `_pick_colour` selects Set all to when the colour button is
    used, but a Shift knob had no matching side, so turning it while Set all
    to was checked silently recomputed as Set all to instead."""
    palette = _palette(size=16)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(
        palette, (2, 3), counts, lambda current, title: (9, 9, 9, 255)
    )
    assert dialog._set_all_radio.isChecked()

    dialog._hue.setValue(90)
    assert dialog._shift_radio.isChecked()
    expected = palette_ops.shifted_entries(palette.entries, (2, 3), hue=90)
    assert dialog.changes() == expected
    dialog.deleteLater()


def test_dragging_the_hue_slider_switches_out_of_set_all_to(qapp):
    """A drag on the slider half has to reach `_use_shift_mode` the same way
    a spin-box edit does: `OptionSliderField` wires its own `valueChanged`,
    not `.spin`'s, to the composite's public signal, so connecting to that
    composite signal (as this dialog does) has to cover the slider path too."""
    palette = _palette(size=16)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(
        palette, (2, 3), counts, lambda current, title: (9, 9, 9, 255)
    )
    assert dialog._set_all_radio.isChecked()

    dialog._hue.slider.setValue(90)
    assert dialog._shift_radio.isChecked()
    expected = palette_ops.shifted_entries(palette.entries, (2, 3), hue=90)
    assert dialog.changes() == expected
    dialog.deleteLater()


def test_dragging_the_hue_slider_updates_the_live_after_swatch(qapp):
    """`dialog.changes()` is the data the dialog will apply on accept; the
    after-row swatch is a separate paint-state update inside `_recompute()`
    that a regression could leave stale even while `changes()` stays
    correct, since nothing else reads `_after_row` back."""
    palette = _palette(size=16)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(
        palette, (2, 3), counts, lambda current, title: (9, 9, 9, 255)
    )
    dialog._hue.slider.setValue(90)

    expected = palette_ops.shifted_entries(palette.entries, (2, 3), hue=90)
    assert dialog._after_row._colours == tuple(expected[i] for i in (2, 3))
    dialog.deleteLater()


def test_the_footnote_counts_pixels_across_every_marked_index(qapp):
    palette = _palette(size=4)
    pixels = np.array([[0, 1, 1], [2, 2, 2]], dtype=np.uint8)
    doc = Document(
        size=Size(3, 2),
        kind=PixelKind.INDEX8,
        palette=palette,
        layers=[Layer(pixels=pixels)],
    )
    counts = palette_ops.index_counts(doc)
    dialog = RecolourEntriesDialog(
        palette, (1, 2), counts, lambda c, t: (0, 0, 0, 255)
    )
    # Picked, so both entries change: the default colour is entry 1's own.
    dialog._pick_colour()
    assert "5 pixels" in dialog._footnote.text()
    dialog.deleteLater()


# ----------------------------------------------------------------------
# RecolourEntriesDialog: the Colorize and Tint modes
# ----------------------------------------------------------------------


def _saturated_palette(transparent_index=2) -> Palette:
    """Saturated entries with the transparent index away from 0, so "wrote
    to column 0" and "wrote to the transparent index" stay distinguishable,
    and so an absolute colorize has real hues to collapse."""
    entries = np.array(
        [
            [255, 0, 0, 255],
            [0, 255, 0, 64],
            [0, 0, 255, 0],
            [255, 255, 0, 128],
            [128, 64, 192, 255],
        ],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=4)


def test_turning_a_colorize_knob_selects_the_colorize_mode(qapp):
    """The trap the Shift knobs already guard against: turning a knob while
    another mode is checked would recompute in that mode, so the knob
    visibly does nothing with no indication why."""
    palette = _saturated_palette()
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(palette, (0, 1), counts, lambda c, t: None)
    assert dialog._set_all_radio.isChecked() is True

    dialog._colorize_hue.slider.setValue(200)

    assert dialog._colorize_radio.isChecked() is True
    dialog.deleteLater()


def test_turning_the_tint_amount_selects_the_tint_mode(qapp):
    palette = _saturated_palette()
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(palette, (0, 1), counts, lambda c, t: None)

    dialog._tint_amount.slider.setValue(50)

    assert dialog._tint_radio.isChecked() is True
    dialog.deleteLater()


def test_picking_a_tint_colour_selects_the_tint_mode_not_set_all_to(qapp):
    """Two colour buttons in one form, and they mean different things: the
    Tint one must not select "Set all to", which would replace each entry
    outright instead of blending toward the colour."""
    palette = _saturated_palette()
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(
        palette, (0, 1), counts, lambda current, title: (10, 20, 30, 255)
    )
    dialog._tint_amount.slider.setValue(100)

    dialog._pick_tint_colour()

    assert dialog._tint_radio.isChecked() is True
    assert dialog._set_all_radio.isChecked() is False
    assert dialog.changes()[0][:3] == (10, 20, 30)
    dialog.deleteLater()


def test_the_colorize_mode_matches_colorized_entries(qapp):
    palette = _saturated_palette()
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(palette, (0, 1, 3), counts, lambda c, t: None)

    dialog._colorize_hue.slider.setValue(200)
    dialog._colorize_saturation.slider.setValue(50)

    expected = palette_ops.colorized_entries(
        palette.entries, (0, 1, 3), hue=200, saturation=50
    )
    assert dialog.changes() == expected
    dialog.deleteLater()


def test_the_tint_mode_matches_tinted_entries(qapp):
    palette = _saturated_palette()
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(
        palette, (0, 1, 3), counts, lambda current, title: (10, 20, 30, 255)
    )
    dialog._pick_tint_colour()
    dialog._tint_amount.slider.setValue(50)

    expected = palette_ops.tinted_entries(
        palette.entries, (0, 1, 3), colour=(10, 20, 30), amount=50
    )
    assert dialog.changes() == expected
    dialog.deleteLater()


@pytest.mark.parametrize("mode", ["colorize", "tint"])
def test_colorize_and_tint_never_change_an_entrys_alpha(qapp, mode):
    """Routed through `colorized_entries`/`tinted_entries` rather than
    `set_entries`, which writes the whole RGBA tuple: on the transparent
    index that would make it opaque and punch a hole in the image. The
    transparent index here is 2, not 0.
    """
    palette = _saturated_palette(transparent_index=2)
    indices = (0, 1, 2, 3, 4)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(
        palette, indices, counts, lambda current, title: (10, 20, 30, 255)
    )
    if mode == "colorize":
        dialog._colorize_hue.slider.setValue(200)
        dialog._colorize_saturation.slider.setValue(50)
    else:
        dialog._pick_tint_colour()
        dialog._tint_amount.slider.setValue(50)

    changes = dialog.changes()
    for index in indices:
        assert changes[index][3] == int(palette.entries[index, 3]), (
            f"entry {index} had its alpha rewritten"
        )
    assert changes[2][3] == 0, "the transparent index must stay transparent"
    assert changes[1][3] == 64, "a partial alpha must survive too"
    dialog.deleteLater()


# ----------------------------------------------------------------------
# RecolourEntriesDialog: the Ramp mode
# ----------------------------------------------------------------------


def _ramp_dialog(indices, answer=(10, 20, 30, 255)):
    palette = _saturated_palette()
    counts = palette_ops.index_counts(_document(palette=palette))
    return palette, RecolourEntriesDialog(
        palette, indices, counts, lambda current, title: answer
    )


def test_the_ramp_row_is_greyed_with_a_reason_for_a_single_entry(qapp):
    from daubed.ui.palette_dialogs import RAMP_NEEDS_TWO

    _palette, one = _ramp_dialog((3,))
    for widget in (
        one._ramp_radio,
        one._ramp_from_button,
        one._ramp_to_button,
        one._ramp_swap_button,
    ):
        assert not widget.isEnabled()
        assert widget.toolTip() == RAMP_NEEDS_TWO
    one.deleteLater()

    _palette, two = _ramp_dialog((1, 3))
    assert two._ramp_radio.isEnabled()
    assert two._ramp_swap_button.isEnabled()
    two.deleteLater()


def test_picking_a_ramp_end_selects_the_ramp_mode(qapp):
    palette, dialog = _ramp_dialog((0, 1, 3, 4))

    dialog._pick_ramp_from()

    assert dialog._ramp_radio.isChecked()
    assert dialog._set_all_radio.isChecked() is False
    assert dialog.changes() == palette_ops.ramped_entries(
        palette.entries, (0, 1, 3, 4), (10, 20, 30), tuple(palette.entries[4, :3])
    )
    dialog.deleteLater()


def test_swap_reverses_the_after_row(qapp):
    palette, dialog = _ramp_dialog((0, 1, 3, 4))
    dialog._ramp_radio.click()
    forward = [dialog.changes()[i][:3] for i in (0, 1, 3, 4)]

    dialog._ramp_swap_button.click()

    backward = [dialog.changes()[i][:3] for i in (0, 1, 3, 4)]
    assert backward == forward[::-1]
    assert dialog._after_row._colours[0][:3] == backward[0]
    dialog.deleteLater()


def test_the_default_ramp_leaves_both_ends_byte_identical(qapp):
    """Accepting straight away fills the interior only. The run spans the
    transparent index 2, which keeps its alpha."""
    palette, dialog = _ramp_dialog((0, 1, 2, 3, 4))
    dialog._ramp_radio.click()

    changes = dialog.changes()

    assert changes[0] == tuple(int(v) for v in palette.entries[0])
    assert changes[4] == tuple(int(v) for v in palette.entries[4])
    assert changes[2][3] == 0
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Load Palette's Remap mode
# ----------------------------------------------------------------------

#: Away from 0 on purpose: every other indexed fixture puts the hole at 0,
#: where a zero-filled buffer is accidentally correct.
REMAP_HOLE = 5


def _remap_source(size=8) -> Palette:
    """Distinct opaque colours, transparent at `REMAP_HOLE`."""
    entries = np.zeros((size, 4), dtype=np.uint8)
    for i in range(size):
        entries[i] = (i * 30 % 256, 255 - (i * 20 % 256), i * 7 % 256, 255)
    entries[REMAP_HOLE, 3] = 0
    return Palette(entries=entries, trns_length=REMAP_HOLE + 1)


def _remap_document(palette=None, pixels=None, save_bit_depth=8) -> Document:
    palette = palette if palette is not None else _remap_source()
    if pixels is None:
        pixels = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [1, 1, 5, 5]], dtype=np.uint8)
    return Document(
        size=Size(pixels.shape[1], pixels.shape[0]),
        kind=PixelKind.INDEX8,
        palette=palette,
        save_bit_depth=save_bit_depth,
        layers=[Layer(pixels=np.asarray(pixels, dtype=np.uint8))],
    )


def _one_block(palette) -> PaletteSet:
    return PaletteSet(palettes=(palette,), source="test", block_labels=("0",))


def test_the_short_palette_refusal_belongs_to_attach_alone():
    """Both halves in one test, so a version that refuses nothing in either
    mode fails as surely as one that refuses in both."""
    doc = _document(palette=_palette(size=8), max_index=5)
    short = _palette(size=4)

    _lines, attach_refusal = consequences_for(doc, short, mode="attach")
    lines, remap_refusal = consequences_for(doc, short, mode="remap")

    assert attach_refusal is not None and "vanish" in attach_refusal
    assert remap_refusal is None
    assert any("pixels change colour" in line for line in lines)


def test_an_unknown_mode_is_an_error():
    with pytest.raises(ValueError):
        consequences_for(_document(), _palette(), mode="blend")


def test_a_permuted_palette_changes_no_pixel_colour():
    """Every used index moves to a new number and keeps its colour, so the
    count reads the colours rather than the numbers."""
    from daubed.core import palette_reorder

    doc = _remap_document()
    order = np.array([3, 0, 7, 1, 6, REMAP_HOLE, 2, 4], dtype=np.intp)
    target = palette_reorder.permuted_palette(doc.palette, order)

    lines, refusal = consequences_for(doc, target, mode="remap")

    assert refusal is None
    assert "0 pixels change colour." in lines


def test_the_pixel_count_names_exactly_the_pixels_whose_colour_moves():
    """Entries 1 and 6 get a colour nothing else in the source is near; every
    other entry is untouched. Index 1 is used three times and 6 once."""
    source = _remap_source()
    entries = source.entries.copy()
    entries[1, :3] = (1, 2, 3)
    entries[6, :3] = (250, 250, 250)
    target = Palette(entries=entries, trns_length=source.trns_length)
    doc = _remap_document(palette=source)

    lines, refusal = consequences_for(doc, target, mode="remap")

    assert refusal is None
    assert "4 pixels change colour." in lines


def test_a_carrier_is_named_when_the_new_palette_had_a_colour_there():
    doc = _remap_document()
    target = Palette(entries=np.full((8, 4), 255, dtype=np.uint8), trns_length=None)
    lines, _refusal = consequences_for(doc, target, mode="remap")
    assert any(f"Index {REMAP_HOLE} stays transparent" in line for line in lines)


def test_no_carrier_line_when_the_new_palette_is_already_transparent_there():
    doc = _remap_document()
    entries = np.full((8, 4), 255, dtype=np.uint8)
    entries[REMAP_HOLE, 3] = 0
    lines, _refusal = consequences_for(
        doc, Palette(entries=entries, trns_length=8), mode="remap"
    )
    assert not any("stays transparent" in line for line in lines)


def test_the_depth_line_names_a_promotion():
    doc = _remap_document(save_bit_depth=4)
    target = Palette(entries=np.full((256, 4), 200, dtype=np.uint8), trns_length=None)
    lines, _refusal = consequences_for(doc, target, mode="remap")
    assert any("promoted to 8" in line for line in lines)


def test_partly_transparent_pixels_in_use_are_named():
    source = _remap_source()
    entries = source.entries.copy()
    entries[3, 3] = 128
    doc = _remap_document(palette=Palette(entries=entries, trns_length=8))
    lines, _refusal = consequences_for(doc, _palette(size=8, transparent_index=None), mode="remap")
    assert any("Partly transparent" in line for line in lines)


def test_an_identical_palette_says_nothing_will_change():
    doc = _remap_document()
    lines, refusal = consequences_for(doc, doc.palette, mode="remap")
    assert refusal is None
    assert any("already in that palette" in line for line in lines)


def test_a_carrier_past_the_end_of_the_new_palette_refuses():
    """A stray 200 renders as a hole today, and a 4-entry palette has no
    entry 200 to keep it in."""
    doc = _remap_document(pixels=np.array([[200, 1], [2, 3]], dtype=np.uint8))
    _lines, refusal = consequences_for(doc, _palette(size=4), mode="remap")
    assert refusal is not None and "nowhere to go" in refusal


def test_ok_is_disabled_for_a_carrier_past_the_end_in_remap_mode(qapp):
    doc = _remap_document(pixels=np.array([[200, 1], [2, 3]], dtype=np.uint8))
    dialog = LoadPaletteDialog(_one_block(_palette(size=4)), doc)
    dialog._remap_radio.setChecked(True)
    assert dialog.mode() == "remap"
    assert not dialog._buttons.button(QDialogButtonBox.Ok).isEnabled()
    assert "nowhere to go" in dialog._consequence.text()
    dialog.deleteLater()


def test_the_dialog_opens_in_attach_with_the_dither_greyed(qapp):
    """Remap alone does not ungrey the amount: the method defaults to None,
    which has no amount to set."""
    dialog = LoadPaletteDialog(_one_block(_palette(size=4)), _document())
    assert dialog.mode() == "attach"
    assert not dialog._method.isEnabled()
    assert not dialog._dither.isEnabled()
    assert dialog.dither_method() == "none"
    assert dialog.dither_amount() == 0

    dialog._remap_radio.setChecked(True)
    assert dialog._method.isEnabled()
    assert dialog._method.currentData() == "none"
    assert dialog._dither.value() == 100

    dialog._attach_radio.setChecked(True)
    assert not dialog._method.isEnabled()
    assert not dialog._dither.isEnabled()
    dialog.deleteLater()


def test_the_dither_methods_are_exactly_the_remaps_in_order(qapp):
    from daubed.core import palette_remap

    dialog = LoadPaletteDialog(_one_block(_palette(size=4)), _document())
    keys = [dialog._method.itemData(i) for i in range(dialog._method.count())]
    assert tuple(keys) == palette_remap.METHODS
    for i in range(dialog._method.count()):
        assert dialog._method.itemData(i, Qt.ToolTipRole)
    dialog.deleteLater()


def test_the_amount_is_greyed_under_none_and_live_under_every_real_method(qapp):
    """Revert: grey the amount under Attach only. It stays live under None,
    a knob with nothing downstream of it."""
    dialog = LoadPaletteDialog(_one_block(_palette(size=4)), _document())
    dialog._remap_radio.setChecked(True)
    assert not dialog._dither.isEnabled()
    assert dialog.dither_amount() == 0

    for key in ("ordered", "floyd-steinberg", "atkinson"):
        dialog._method.setCurrentIndex(dialog._method.findData(key))
        assert dialog._dither.isEnabled(), key
        assert dialog.dither_method() == key
        assert dialog.dither_amount() == 100

    dialog._method.setCurrentIndex(dialog._method.findData("none"))
    assert not dialog._dither.isEnabled()
    dialog.deleteLater()


def test_flipping_back_to_attach_reports_no_dither_method(qapp):
    """Revert: return the combo's choice whatever the mode. Attach would
    then carry Floyd-Steinberg into a load that never remaps."""
    dialog = LoadPaletteDialog(_one_block(_palette(size=4)), _document())
    dialog._remap_radio.setChecked(True)
    dialog._method.setCurrentIndex(dialog._method.findData("floyd-steinberg"))
    assert dialog.dither_method() == "floyd-steinberg"

    dialog._attach_radio.setChecked(True)

    assert dialog.dither_method() == "none"
    assert dialog.dither_amount() == 0
    dialog.deleteLater()


@pytest.mark.parametrize("half", ["spin", "slider"])
def test_setting_the_dither_under_attach_leaves_the_mode_on_attach(qapp, half):
    """The slider is greyed under Attach, so a user cannot turn it, and a
    value set in code must not switch the mode either. Both halves, since
    the composite's signal covers a slider drag as well as the spin box."""
    dialog = LoadPaletteDialog(_one_block(_palette(size=8)), _document())
    assert dialog.mode() == "attach"

    getattr(dialog._dither, half).setValue(40)

    assert dialog.mode() == "attach"
    assert dialog.dither_amount() == 0
    assert not dialog._dither.isEnabled()
    dialog.deleteLater()


def test_switching_to_remap_lifts_the_attach_refusal(qapp):
    doc = _document(palette=_palette(size=8), max_index=5)
    dialog = LoadPaletteDialog(_one_block(_palette(size=4)), doc)
    ok = dialog._buttons.button(QDialogButtonBox.Ok)
    assert not ok.isEnabled()

    dialog._remap_radio.setChecked(True)
    assert ok.isEnabled()

    dialog._attach_radio.setChecked(True)
    assert not ok.isEnabled()
    dialog.deleteLater()


def test_an_opaque_palette_with_room_says_it_gains_a_transparent_entry(
    convert_dialog,
):
    """The erased pixel has no entry in an opaque palette, so one is appended
    and the consequence line says where."""
    doc = _truecolour([(1, 0, 0, 255), (3, 4, 5, 0)])
    palette = _palette(size=4, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette))

    dialog._from_open_radio.setChecked(True)

    assert dialog._consequence.text() == (
        "5 colours, with a transparent entry added at 4. Converts exactly."
    )
    assert _ok(dialog)


def test_the_preview_shows_the_appended_transparent_entry(convert_dialog):
    """The strip shows the palette the image would carry, so the entry the
    line announces is there to see; the chosen palette stays unappended.
    Revert: preview the chosen palette, and the strip holds 4 entries."""
    doc = _truecolour([(1, 0, 0, 255), (3, 4, 5, 0)])
    palette = _palette(size=4, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette))

    dialog._from_open_radio.setChecked(True)

    shown = dialog._preview._palette
    assert len(shown) == len(palette) + 1
    assert tuple(shown.entries[4]) == (0, 0, 0, 0)
    assert dialog.chosen_palette() is palette


def test_a_palette_with_a_transparent_entry_previews_at_its_own_length(
    convert_dialog,
):
    doc = _truecolour([(1, 0, 0, 255), (3, 4, 5, 0)])
    palette = _palette(size=4, transparent_index=0)
    dialog = convert_dialog(doc, _open_indexed(palette))

    dialog._from_open_radio.setChecked(True)

    assert dialog._preview._palette is palette
    assert len(dialog._preview._palette) == 4


def test_a_refused_palette_previews_as_chosen(convert_dialog):
    doc = _truecolour([(1, 0, 0, 255), (2, 0, 0, 255)])
    palette = _palette(size=2, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette))

    dialog._from_open_radio.setChecked(True)

    assert not _ok(dialog)
    assert dialog._preview._palette is palette


# ----------------------------------------------------------------------
# ConvertToIndexedDialog: Match, Exact or Nearest colour
# ----------------------------------------------------------------------


def test_match_defaults_to_exact_with_its_dither_greyed(convert_dialog):
    from daubed.core.convert import MatchStrategy

    palette = _palette(size=4, transparent_index=None)
    dialog = convert_dialog(_truecolour([(1, 0, 0, 255)]), _open_indexed(palette))
    dialog._from_open_radio.setChecked(True)

    assert dialog._exact_radio.isChecked()
    assert dialog._exact_radio.isEnabled() and dialog._nearest_radio.isEnabled()
    assert not dialog._method.isEnabled()
    assert not dialog._dither.isEnabled()
    assert dialog.match() is MatchStrategy.EXACT
    assert (dialog.dither_method(), dialog.dither_amount()) == ("none", 0)


def test_nearest_enables_the_method_and_a_dithering_method_the_amount(convert_dialog):
    from daubed.core.convert import MatchStrategy

    palette = _palette(size=4, transparent_index=None)
    dialog = convert_dialog(_truecolour([(1, 0, 0, 255)]), _open_indexed(palette))
    dialog._from_open_radio.setChecked(True)

    dialog._nearest_radio.setChecked(True)
    assert dialog._method.isEnabled()
    assert not dialog._dither.isEnabled()
    assert dialog.match() is MatchStrategy.CLOSEST
    assert (dialog.dither_method(), dialog.dither_amount()) == ("none", 0)

    dialog._method.setCurrentIndex(dialog._method.findData("floyd-steinberg"))
    assert dialog._dither.isEnabled()
    dialog._dither.setValue(60)
    assert (dialog.dither_method(), dialog.dither_amount()) == ("floyd-steinberg", 60)


def test_the_images_own_colours_grey_the_whole_match_row(convert_dialog):
    """Own colours convert exactly by construction, so even a Nearest choice
    left over from another source reads back as Exact.
    Revert: leave the radios enabled in `_refresh`, and they stay live."""
    from daubed.core.convert import MatchStrategy

    palette = _palette(size=4, transparent_index=None)
    dialog = convert_dialog(_truecolour([(1, 0, 0, 255)]), _open_indexed(palette))
    dialog._from_open_radio.setChecked(True)
    dialog._nearest_radio.setChecked(True)
    dialog._method.setCurrentIndex(dialog._method.findData("ordered"))

    dialog._own_radio.setChecked(True)

    assert not dialog._exact_radio.isEnabled()
    assert not dialog._nearest_radio.isEnabled()
    assert not dialog._method.isEnabled()
    assert not dialog._dither.isEnabled()
    assert dialog.match() is MatchStrategy.EXACT
    assert (dialog.dither_method(), dialog.dither_amount()) == ("none", 0)
    assert dialog._consequence.text().endswith("Converts exactly.")


def test_nearest_converts_a_palette_exact_refuses_and_says_what_moves(convert_dialog):
    """Exact refuses and points at Nearest colour; Nearest names what moves,
    the entry it appends, and turns OK on."""
    from daubed.ui.palette_dialogs import TRY_NEAREST

    doc = _truecolour(
        [(1, 0, 0, 255), (9, 0, 0, 255), (9, 0, 0, 255), (8, 0, 0, 255), (3, 4, 5, 0)]
    )
    palette = _palette(size=2, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette))
    dialog._from_open_radio.setChecked(True)

    assert "no exact entry" in dialog._consequence.text()
    assert dialog._consequence.text().endswith(TRY_NEAREST)
    assert not _ok(dialog)

    dialog._nearest_radio.setChecked(True)

    assert dialog._consequence.text() == (
        "3 colours, with a transparent entry added at 2. "
        "3 pixels (2 colours) move to their nearest entry."
    )
    assert _ok(dialog)
    assert len(dialog._preview._palette) == 3

    dialog._exact_radio.setChecked(True)
    assert not _ok(dialog)


def test_a_partly_transparent_miss_refuses_under_both_and_names_alpha_threshold(
    convert_dialog,
):
    """Nearest colour cannot answer it, so Exact does not suggest it, and
    Nearest's own refusal names the step that does."""
    from daubed.ui.palette_dialogs import TRY_NEAREST

    doc = _truecolour([(1, 0, 0, 255), (9, 0, 0, 255), (1, 0, 0, 128)])
    palette = _palette(size=4, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette))
    dialog._from_open_radio.setChecked(True)

    assert TRY_NEAREST not in dialog._consequence.text()
    assert not _ok(dialog)

    dialog._nearest_radio.setChecked(True)

    assert "Adjustments > Alpha > Alpha Threshold" in dialog._consequence.text()
    assert "1 partly transparent pixel" in dialog._consequence.text()
    assert not _ok(dialog)


def test_a_blended_layer_refuses_under_both_without_suggesting_nearest(
    convert_dialog,
):
    """The refusal carries no colours, so the partly-transparent test alone
    would offer Nearest colour, which refuses it just the same. Revert: drop
    the `LayerBlendRefused` exclusion in `_exact_dry_run`."""
    from daubed.core.layer import BlendMode
    from daubed.ui.palette_dialogs import TRY_NEAREST

    doc = _truecolour([(1, 0, 0, 255), (9, 0, 0, 255)])
    doc.layers[0].set_blend_mode(BlendMode.MULTIPLY)
    palette = _palette(size=4, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette))
    dialog._from_open_radio.setChecked(True)

    assert "own opacity or blend mode" in dialog._consequence.text()
    assert TRY_NEAREST not in dialog._consequence.text()
    assert not _ok(dialog)

    dialog._nearest_radio.setChecked(True)

    assert "own opacity or blend mode" in dialog._consequence.text()
    assert not _ok(dialog)


@pytest.mark.parametrize("hole", [5, 247])
def test_a_full_palette_previews_its_hole_index_transparent_under_nearest(
    convert_dialog, hole
):
    """A PLAYPAL-shaped palette: Exact refuses the clear pixels, Nearest makes
    the Settings index the hole. Not index 0, so a blank answer cannot pass."""
    from daubed.ui.palette_dialogs import TRY_NEAREST

    doc = _truecolour([(1, 0, 0, 255), (3, 4, 5, 0)])
    palette = _palette(size=256, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette), hole_index=hole)
    dialog._from_open_radio.setChecked(True)

    assert dialog._consequence.text().endswith(TRY_NEAREST)
    dialog._nearest_radio.setChecked(True)

    shown = dialog._preview._palette
    assert shown.transparent_indices == (hole,)
    assert tuple(shown.entries[hole, :3]) == tuple(palette.entries[hole, :3])
    assert dialog._consequence.text() == (
        f"256 colours. Converts exactly. Index {hole} becomes transparent for "
        "the image's clear pixels, so its colour goes unused."
    )
    assert _ok(dialog)
    assert dialog.chosen_palette() is palette


def test_the_dither_choice_changes_neither_the_line_nor_ok(convert_dialog):
    doc = _truecolour([(1, 0, 0, 255), (9, 0, 0, 255)])
    palette = _palette(size=4, transparent_index=None)
    dialog = convert_dialog(doc, _open_indexed(palette))
    dialog._from_open_radio.setChecked(True)
    dialog._nearest_radio.setChecked(True)
    before = dialog._consequence.text()

    for key in ("ordered", "floyd-steinberg", "atkinson"):
        dialog._method.setCurrentIndex(dialog._method.findData(key))
        assert dialog._consequence.text() == before
        assert _ok(dialog)


def _greys_and_a_red():
    """Entries 0-7 grey, 8 red; every entry used by 3 pixels."""
    entries = np.zeros((9, 4), dtype=np.uint8)
    for index in range(8):
        entries[index] = (index * 30, index * 30, index * 30, 255)
    entries[8] = (200, 0, 0, 255)
    palette = Palette(entries=entries, trns_length=None)
    pixels = np.tile(np.arange(9, dtype=np.uint8), (3, 1))
    doc = Document(
        size=Size(9, 3),
        kind=PixelKind.INDEX8,
        palette=palette,
        layers=[Layer(pixels=pixels)],
    )
    return palette, palette_ops.index_counts(doc)


def test_a_hue_shift_on_greys_counts_no_pixels_changing(qapp):
    """A grey has no hue to shift, so the After row equals Before and nothing
    changes colour. Revert: count every marked entry's pixels again, and this
    reads 24."""
    palette, counts = _greys_and_a_red()
    dialog = RecolourEntriesDialog(palette, range(8), counts, lambda c, t: None)

    dialog._hue.setValue(40)

    assert dialog._shift_radio.isChecked()
    assert dialog._after_row._colours == dialog._before_row._colours
    assert "0 pixels change colour" in dialog._footnote.text()
    dialog.deleteLater()


def test_the_footnote_counts_only_the_entries_a_shift_moves(qapp):
    palette, counts = _greys_and_a_red()
    dialog = RecolourEntriesDialog(palette, range(9), counts, lambda c, t: None)

    dialog._hue.setValue(40)

    assert "3 pixels change colour" in dialog._footnote.text()
    dialog.deleteLater()


def test_the_recolour_knobs_show_their_units_beside_the_boxes(qapp):
    palette = _palette(size=16, transparent_index=2)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(palette, (2, 3), counts, lambda c, t: None)
    knobs = (dialog._hue, dialog._saturation, dialog._tint_amount)
    assert [k.unit_label.text() for k in knobs] == ["° hue", "% saturation", "% amount"]
    assert all(k.spin.suffix() == "" for k in knobs)
    dialog.deleteLater()


def test_recolour_entries_colour_buttons_show_their_colour_before_any_pick(qapp):
    palette = _palette(size=16)
    counts = palette_ops.index_counts(_document(palette=palette))
    dialog = RecolourEntriesDialog(palette, (4, 5, 6), counts, lambda c, t: None)
    red, green, blue, alpha = (int(v) for v in palette.entries[4])
    painted = f"rgba({red}, {green}, {blue}, {alpha})"
    assert painted in dialog._colour_button.styleSheet()
    assert painted in dialog._tint_button.styleSheet()
    dialog.deleteLater()


# ----------------------------------------------------------------------
# RecolourEntriesDialog: the Aim row
# ----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _aim_row_collapsed(monkeypatch):
    """The row's expanded state is a class attribute shared for the session."""
    from daubed.ui.aim_row import AimRow

    monkeypatch.setattr(AimRow, "expanded", False)


def _aim_dialog(indices=(0, 4), counts=(5, 0, 0, 0, 3), ask=lambda c, t: None):
    from daubed.ui.aim_row import AimRow

    AimRow.expanded = True
    palette = _saturated_palette()
    counts = np.array(counts, dtype=np.int64)
    return palette, RecolourEntriesDialog(palette, indices, counts, ask)


def test_aim_selects_shift_by_and_sets_its_sliders_in_one_recompute(qapp, monkeypatch):
    palette, dialog = _aim_dialog(ask=lambda c, t: (9, 9, 9, 255))
    dialog._pick_colour()
    assert dialog._set_all_radio.isChecked()
    recomputes = []
    original = dialog._recompute
    monkeypatch.setattr(dialog, "_recompute", lambda: (recomputes.append(1), original()))
    row = dialog.aim_row
    for name, value in (("saturation", 40), ("lightness", 70)):
        row.ticks[name].setChecked(True)
        row.spins[name].setValue(value)
    row.aim_button.click()

    assert recomputes == [1]
    assert dialog._shift_radio.isChecked()
    shift = dialog._shift_values()
    assert shift["lightness"] > 0 and shift["saturation"] < 0
    assert dialog.changes() == palette_ops.shifted_entries(palette.entries, (0, 4), **shift)
    aimed = row.figures.text().splitlines()[1]
    assert aimed.startswith("After Aim: saturation ") and "hue" not in aimed
    saturation, lightness = (int(word) for word in aimed.split() if word.isdigit())
    assert abs(saturation - 40) <= 1 and abs(lightness - 70) <= 1
    dialog.deleteLater()


def test_now_reads_shift_by_whichever_mode_shows(qapp):
    _palette_, dialog = _aim_dialog()
    row = dialog.aim_row
    before = row.figures.text()
    assert before.startswith("Now: ")
    assert row.region_label.full_text().endswith("(Shift by)")
    dialog._lightness.setValue(30)
    assert row.figures.text() != before
    dialog.deleteLater()


def test_unused_entries_each_count_once_and_the_notes_say_so(qapp):
    from daubed.ops.aim import UNUSED_NOTE

    _palette_, dialog = _aim_dialog(counts=(0, 0, 0, 0, 0))
    row = dialog.aim_row
    assert row.notes.text() == UNUSED_NOTE
    row.ticks["lightness"].setChecked(True)
    row.spins["lightness"].setValue(60)
    row.aim_button.click()
    assert UNUSED_NOTE in row.notes.text() or UNUSED_NOTE in row.notes.toolTip()
    dialog.deleteLater()
    _palette_, used = _aim_dialog()
    assert used.aim_row.notes.text() == ""
    used.deleteLater()


def test_only_transparent_entries_marked_leaves_nothing_to_aim(qapp):
    from daubed.ui.palette_dialogs import NOTHING_TO_AIM

    _palette_, dialog = _aim_dialog(indices=(2,))
    row = dialog.aim_row
    row.spins["hue"].setValue(30)
    assert row.figures.text() == NOTHING_TO_AIM
    assert not row.aim_button.isEnabled() and not row.use_current_button.isEnabled()
    dialog.deleteLater()


def test_choose_colour_fills_the_targets_from_the_asked_colour(qapp):
    asked = []

    def ask(current, title):
        asked.append((current, title))
        return (0, 0, 255, 255)

    palette, dialog = _aim_dialog(ask=ask)
    row = dialog.aim_row
    row.choose_button.click()
    assert asked == [(tuple(int(v) for v in palette.entries[0]), "Aim at")]
    assert all(tick.isChecked() for tick in row.ticks.values())
    assert row.spins["hue"].value() == 240 and row.spins["lightness"].value() == 50
    assert dialog._set_all_radio.isChecked() or not dialog.changes()
    dialog.deleteLater()


def test_the_measure_row_counts_the_entries_measured(qapp):
    for indices, counts, name in (
        ((0, 4), (5, 0, 0, 0, 3), "the 2 marked entries in use (Shift by)"),
        ((0, 1, 4), (5, 0, 0, 0, 3), "the 2 marked entries in use (Shift by)"),
        ((0, 1), (5, 0, 0, 0, 3), "the marked entry in use (Shift by)"),
        ((0, 1, 4), (0, 0, 0, 0, 0), "the 3 marked entries (Shift by)"),
        ((4,), (0, 0, 0, 0, 0), "the marked entry (Shift by)"),
    ):
        _palette_, dialog = _aim_dialog(indices=indices, counts=counts)
        assert dialog.aim_row.region_label.full_text() == f"of {name}", indices
        dialog.deleteLater()


def test_aim_says_when_it_switched_to_shift_by(qapp):
    from daubed.ui.palette_dialogs import SWITCHED_TO_SHIFT

    def aim(dialog):
        row = dialog.aim_row
        row.ticks["lightness"].setChecked(True)
        row.spins["lightness"].setValue(70)
        row.aim_button.click()
        return row.notes.text() + row.notes.toolTip()

    _palette_, switched = _aim_dialog(ask=lambda c, t: (9, 9, 9, 255))
    switched._pick_colour()
    assert SWITCHED_TO_SHIFT in aim(switched)
    switched.deleteLater()
    _palette_, already = _aim_dialog()
    already._shift_radio.setChecked(True)
    assert SWITCHED_TO_SHIFT not in aim(already)
    already.deleteLater()
