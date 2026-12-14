"""The sprite sheet grid dialog: readout, OK gating and the grid it returns.

The dialog is never `exec_`-ed here, only built and driven, so nothing modal
can block the offscreen run.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import sheet
from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.sheet import SheetGrid, SliceRefused
from daubed.ui import sheet_dialog
from daubed.ui.settings import SlicerGrid, SlicerMode
from daubed.ui.sheet_dialog import SheetSliceDialog
from tests.qt_teardown import dispose


def make_palette() -> Palette:
    """Opaque entries, transparent only at 5 (never 0, so zeros are content)."""
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(8) * 30
    entries[:, 3] = 255
    entries[5] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=8)


def indexed_sheet(width: int, height: int, fill: int = 1) -> Document:
    doc = Document(
        size=Size(width, height),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((height, width), fill, dtype=np.uint8), name="Sheet")],
        palette=make_palette(),
    )
    doc.validate()
    return doc


@pytest.fixture
def dialog_for(qapp):
    made = []

    def build(source: Document, remembered: SlicerGrid | None = None) -> SheetSliceDialog:
        dialog = SheetSliceDialog(source, "Slice into Layers", remembered=remembered)
        made.append(dialog)
        return dialog

    yield build
    for dialog in made:
        dispose(qapp, dialog)


def test_the_readout_names_cells_empties_and_both_unused_strips(dialog_for):
    """A 35x20 sheet with a 4x2 grid of 8x8 cells after a 1px margin and 1px
    gutter; cell 2 is transparent. Reach is 1 + 4*8 + 3 = 36 > 35, so three
    columns fit: 1 + 3*8 + 2 = 27, leaving 8 at right; rows reach 1 + 16 + 1
    = 18, leaving 2 at bottom."""
    source = indexed_sheet(35, 20)
    source.layers[0].pixels[1:9, 10:18] = 5
    dialog = dialog_for(source)
    dialog.cell_w.setValue(8)
    dialog.cell_h.setValue(8)
    dialog.margin_x.setValue(1)
    dialog.margin_y.setValue(1)
    dialog.spacing_x.setValue(1)
    dialog.spacing_y.setValue(1)

    assert dialog.readout.text() == (
        "6 cells of 8x8 (1 empty), 8 px unused at right, 2 px unused at bottom."
    )
    assert dialog.ok_button.isEnabled()


def test_a_square_sheet_opens_on_one_whole_sheet_cell(dialog_for):
    dialog = dialog_for(indexed_sheet(16, 16))

    assert dialog.grid() == SheetGrid(cell=Size(16, 16))
    assert dialog.readout.text().startswith("1 cell of 16x16 (0 empty)")
    assert dialog.ok_button.isEnabled()


def test_ok_is_greyed_with_the_reason_when_no_cell_fits(dialog_for):
    dialog = dialog_for(indexed_sheet(16, 8))
    dialog.cell_w.setValue(20)

    assert not dialog.ok_button.isEnabled()
    assert dialog.readout.text() == "No whole 20x8 cell fits in this 16x8 image."


def test_ok_is_greyed_with_the_reason_over_the_cell_cap(dialog_for, monkeypatch):
    monkeypatch.setattr(sheet, "MAX_CELLS", 3)
    dialog = dialog_for(indexed_sheet(16, 4))
    dialog.cell_w.setValue(4)
    dialog.cell_h.setValue(4)

    assert not dialog.ok_button.isEnabled()
    assert "4 cells, more than the 3" in dialog.readout.text()


def test_ok_is_greyed_when_skipping_would_leave_nothing_and_back_when_not(dialog_for):
    dialog = dialog_for(indexed_sheet(8, 4, fill=5))
    dialog.cell_w.setValue(4)
    dialog.cell_h.setValue(4)

    assert not dialog.ok_button.isEnabled()
    assert dialog.readout.text() == (
        "All 2 cells are empty, so there is nothing to slice."
    )

    dialog.skip_empty_box.setChecked(False)
    assert dialog.ok_button.isEnabled()
    assert dialog.readout.text().startswith("2 cells of 4x4 (2 empty)")


def test_by_count_yields_the_count_grid_and_greys_the_cell_fields(dialog_for):
    source = indexed_sheet(10, 6)
    dialog = dialog_for(source)
    dialog.by_count_radio.setChecked(True)
    dialog.columns.setValue(4)
    dialog.rows.setValue(2)
    dialog.spacing_x.setValue(0)

    assert dialog.grid() == sheet.grid_from_count(source.size, 4, 2)
    assert dialog.grid().columns == 4
    assert dialog.readout.text().startswith("8 cells of 2x3")
    assert not dialog.cell_w.isEnabled() and not dialog.cell_h.isEnabled()
    assert dialog.columns.isEnabled() and dialog.rows.isEnabled()


def test_a_count_that_does_not_fit_greys_ok_with_the_cores_reason(dialog_for):
    dialog = dialog_for(indexed_sheet(4, 4))
    dialog.by_count_radio.setChecked(True)
    dialog.columns.setValue(5)

    assert not dialog.ok_button.isEnabled()
    with pytest.raises(SliceRefused):
        dialog.grid()
    assert dialog.readout.text().startswith("5 columns by 1 rows do not fit")


def test_the_preview_draws_a_line_on_the_grid_and_washes_skipped_cells(dialog_for):
    """A 4x2 sheet of 2x2 cells previews 256 wide, so each sheet pixel is 64
    preview pixels: the gridline sits at x=128 and the transparent left cell
    is washed, while the opaque right cell's interior is left untouched."""
    source = indexed_sheet(4, 2, fill=1)
    source.layers[0].pixels[:, 0:2] = 5
    dialog = dialog_for(source)
    dialog.cell_w.setValue(2)
    dialog.cell_h.setValue(2)
    image = dialog.preview.pixmap().toImage()

    assert image.width() == 257
    assert image.pixelColor(128, 64).rgb() == 0xFFFF00FF
    # The closing right and bottom edges, at the sheet's extent.
    assert image.pixelColor(256, 64).rgb() == 0xFFFF00FF
    assert image.pixelColor(64, 128).rgb() == 0xFFFF00FF
    base = dialog.palette().base().color()
    washed = image.pixelColor(64, 64)
    assert washed.lightness() < base.lightness()
    r, g, b, _ = (int(v) for v in make_palette().entries[1])
    assert image.pixelColor(192, 64).rgb() == 0xFF000000 | r << 16 | g << 8 | b


def test_a_multi_layer_source_is_refused_before_the_dialog_builds(qapp):
    source = indexed_sheet(4, 4)
    source.layers.append(Layer(pixels=np.ones((4, 4), dtype=np.uint8), name="Two"))

    with pytest.raises(SliceRefused, match="flatten it before slicing"):
        SheetSliceDialog(source, "Slice into Layers")


def test_the_grid_fields_carry_margin_and_spacing_into_the_grid(dialog_for):
    dialog = dialog_for(indexed_sheet(20, 20))
    dialog.cell_w.setValue(5)
    dialog.cell_h.setValue(6)
    dialog.margin_x.setValue(1)
    dialog.margin_y.setValue(2)
    dialog.spacing_x.setValue(3)
    dialog.spacing_y.setValue(4)

    assert dialog.grid() == SheetGrid(
        cell=Size(5, 6), margin=Point(1, 2), spacing=Point(3, 4)
    )


def test_a_remembered_grid_fills_every_field(dialog_for):
    remembered = SlicerGrid(
        mode=SlicerMode.COUNT, cell=(5, 6), count=(3, 2), margin=(1, 2),
        spacing=(3, 4), skip_empty=False, merge=7, align="centre",
    )
    dialog = dialog_for(indexed_sheet(40, 30), remembered)

    assert dialog.by_count() is True
    assert not dialog.cell_w.isEnabled(), "count mode greys the cell fields"
    assert dialog.skip_empty() is False
    assert dialog.answer() == remembered


def test_the_answer_leaves_a_default_cell_unremembered(dialog_for):
    """A cell still at this sheet's square default is None, so the next
    sheet opens on its own square rather than this one's."""
    dialog = dialog_for(indexed_sheet(20, 12))
    assert dialog.answer() == SlicerGrid()

    dialog.cell_w.setValue(6)
    assert dialog.answer().cell == (6, 12)


def test_a_default_cell_past_the_spin_limit_is_still_unremembered(dialog_for, monkeypatch):
    """A shorter side past the spin boxes' limit clamps in the box, so the
    default must clamp the same way or an unchanged accept stores the limit.
    The limit is shrunk rather than building a sheet over 10000px a side."""
    monkeypatch.setattr(sheet_dialog, "MAX_DIMENSION", 8)
    dialog = dialog_for(indexed_sheet(12, 10))

    assert (dialog.cell_w.value(), dialog.cell_h.value()) == (8, 8)
    assert dialog.answer() == SlicerGrid()


def test_a_remembered_cell_too_wide_for_the_sheet_falls_back_not_clamps(dialog_for):
    """32x48 on a 64x40 sheet: clamping would give 32x40, a shape nobody
    chose; the fallback is the sheet's own 40x40 square."""
    dialog = dialog_for(indexed_sheet(64, 40), SlicerGrid(cell=(32, 48)))

    assert (dialog.cell_w.value(), dialog.cell_h.value()) == (40, 40)


def test_a_remembered_cell_that_fits_is_kept(dialog_for):
    dialog = dialog_for(indexed_sheet(64, 40), SlicerGrid(cell=(32, 40)))

    assert (dialog.cell_w.value(), dialog.cell_h.value()) == (32, 40)


def test_a_remembered_count_past_the_sheet_falls_back_to_one_cell(dialog_for):
    dialog = dialog_for(
        indexed_sheet(8, 40), SlicerGrid(mode=SlicerMode.COUNT, count=(9, 2))
    )

    assert (dialog.columns.value(), dialog.rows.value()) == (1, 1)
    assert dialog.ok_button.isEnabled()


def test_a_remembered_margin_is_kept_and_the_readout_explains_it(dialog_for):
    dialog = dialog_for(indexed_sheet(8, 8), SlicerGrid(margin=(4, 0)))

    assert dialog.margin_x.value() == 4
    assert not dialog.ok_button.isEnabled()
    assert dialog.readout.text() == "No whole 8x8 cell fits in this 8x8 image."


# Detection

#: Three sprites at irregular spots on a 40x30 transparent (index 5) sheet.
SPRITES = [Rect(2, 4, 6, 10), Rect(14, 2, 4, 14), Rect(26, 6, 9, 5)]


def sprite_sheet(width: int = 40, height: int = 30) -> Document:
    doc = indexed_sheet(width, height, fill=5)
    for value, rect in enumerate(SPRITES, start=1):
        doc.layers[0].pixels[rect.y : rect.bottom, rect.x : rect.right] = value
    return doc


def test_detection_reads_out_sprites_cell_and_background(dialog_for):
    dialog = dialog_for(sprite_sheet())
    dialog.by_detection_radio.setChecked(True)

    assert dialog.readout.text() == (
        "3 sprites found, each in a 9x14 cell; background: transparent."
    )
    assert dialog.ok_button.isEnabled()
    assert dialog.boxes() == SPRITES
    assert dialog.kept() == {0, 1, 2}
    assert dialog.align() is sheet.Align.BOTTOM


def test_switching_modes_refreshes_the_fields_and_the_readout(dialog_for):
    dialog = dialog_for(sprite_sheet())
    grids = (dialog.cell_w, dialog.columns, dialog.margin_x, dialog.spacing_y)
    dialog.by_count_radio.setChecked(True)
    count_text = dialog.readout.text()
    dialog.by_detection_radio.setChecked(True)
    assert dialog.readout.text().startswith("3 sprites found")
    assert not any(box.isEnabled() for box in grids)
    assert not dialog.skip_empty_box.isEnabled()
    assert dialog.merge.isEnabled() and dialog.align_combo.isEnabled()
    dialog.by_size_radio.setChecked(True)
    assert dialog.cell_w.isEnabled() and not dialog.columns.isEnabled()
    assert dialog.skip_empty_box.isEnabled() and not dialog.merge.isEnabled()
    assert "cell" in dialog.readout.text() and dialog.readout.text() != count_text


def _click(qapp, dialog, sheet_x: float, sheet_y: float) -> None:
    """Click at a sheet point, placed through Qt's own alignment rule rather
    than a copy of the dialog's."""
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QStyle

    label = dialog.preview
    pixmap = label.pixmap()
    scale = (pixmap.width() - 1) / dialog._source.size.w
    placed = QStyle.alignedRect(
        label.layoutDirection(), label.alignment(), pixmap.size(), label.contentsRect()
    )
    point = QPoint(
        placed.x() + int(sheet_x * scale), placed.y() + int(sheet_y * scale)
    )
    QTest.mouseClick(label, Qt.LeftButton, Qt.NoModifier, point)
    qapp.processEvents()


def test_a_click_on_a_box_leaves_it_out_and_a_second_brings_it_back(qapp, dialog_for):
    dialog = dialog_for(sprite_sheet())
    dialog.by_detection_radio.setChecked(True)
    # Wider and taller than the pixmap, so both centring offsets are mapped.
    dialog.preview.setMinimumHeight(dialog.preview.pixmap().height() + 120)
    dialog.resize(700, dialog.sizeHint().height())
    dialog.show()
    qapp.processEvents()
    assert dialog.preview.width() > dialog.preview.pixmap().width() + 100
    assert dialog.preview.height() > dialog.preview.pixmap().height() + 100

    _click(qapp, dialog, 30, 8)
    assert dialog.kept() == {0, 1}
    assert dialog.readout.text() == (
        "3 sprites found (1 left out), each in a 6x14 cell; background: transparent."
    )
    _click(qapp, dialog, 30, 8)
    assert dialog.kept() == {0, 1, 2}


def test_one_kept_sprite_reads_without_each(qapp, dialog_for):
    dialog = dialog_for(sprite_sheet())
    dialog.by_detection_radio.setChecked(True)
    dialog.show()
    qapp.processEvents()
    _click(qapp, dialog, 4, 8)
    _click(qapp, dialog, 30, 8)
    assert dialog.readout.text() == (
        "3 sprites found (2 left out), in a 4x14 cell; background: transparent."
    )


def test_leaving_every_box_out_greys_ok(qapp, dialog_for):
    dialog = dialog_for(sprite_sheet())
    dialog.by_detection_radio.setChecked(True)
    dialog.show()
    qapp.processEvents()
    for rect in SPRITES:
        _click(qapp, dialog, rect.x + rect.w / 2, rect.y + rect.h / 2)
    assert dialog.kept() == set()
    assert not dialog.ok_button.isEnabled()
    assert "nothing to slice" in dialog.readout.text()


def test_a_busy_sheet_greys_ok_with_the_reason(dialog_for, monkeypatch):
    monkeypatch.setattr(sheet, "MAX_DETECT_RUNS", 2)
    dialog = dialog_for(sprite_sheet())
    dialog.by_detection_radio.setChecked(True)
    assert not dialog.ok_button.isEnabled()
    assert "too busy" in dialog.readout.text()
    with pytest.raises(SliceRefused):
        dialog.boxes()


def test_the_byte_cap_greys_ok_with_the_reason(dialog_for, monkeypatch):
    monkeypatch.setattr(sheet, "MAX_SLICE_BYTES", 100)
    dialog = dialog_for(sprite_sheet())
    dialog.by_detection_radio.setChecked(True)
    assert not dialog.ok_button.isEnabled()
    assert "MiB" in dialog.readout.text()


def test_changing_the_merge_distance_redetects_and_resets_left_out(qapp, dialog_for):
    dialog = dialog_for(sprite_sheet())
    dialog.by_detection_radio.setChecked(True)
    dialog.show()
    qapp.processEvents()
    _click(qapp, dialog, 4, 8)
    assert dialog.kept() == {1, 2}

    # Gaps are 6 and 8 pixels: a merge of 6 joins the first two.
    dialog.merge.setValue(6)
    assert dialog.readout.text() == "Detecting..."
    assert not dialog.ok_button.isEnabled()
    # A click mid-debounce hits nothing: no boxes are on show.
    _click(qapp, dialog, 4, 8)
    dialog._detect_timer.stop()
    dialog._detect_timer.timeout.emit()
    assert dialog.boxes() == [Rect(2, 2, 16, 14), SPRITES[2]]
    assert dialog.kept() == {0, 1}
    assert dialog.readout.text().startswith("2 sprites found, each in a 16x14")
    # A merge value already detected refreshes at once.
    dialog.merge.setValue(2)
    assert dialog.readout.text().startswith("3 sprites found")


def test_detection_reopens_from_remembered_values(dialog_for):
    remembered = SlicerGrid(mode=SlicerMode.DETECT, merge=6, align="top_left")
    dialog = dialog_for(sprite_sheet(), remembered)
    assert dialog.detecting()
    assert dialog.merge.value() == 6
    assert dialog.align() is sheet.Align.TOP_LEFT
    assert dialog.readout.text().startswith("2 sprites found")
    assert dialog.answer() == remembered


def test_an_unknown_stored_mode_opens_by_cell_size(dialog_for, tmp_path):
    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_SLICER_MODE, WindowSettings

    raw = QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat)
    raw.setValue(KEY_SLICER_MODE, "spiral")
    dialog = dialog_for(sprite_sheet(), WindowSettings(raw).slicer_grid)
    assert dialog.by_size_radio.isChecked()
    assert dialog.mode() is SlicerMode.SIZE


def test_the_preview_explains_its_click_only_in_detection_mode(dialog_for):
    from daubed.ui.sheet_dialog import PREVIEW_DETECT_TIP

    dialog = dialog_for(sprite_sheet())
    assert dialog.preview.toolTip() == ""
    dialog.by_detection_radio.setChecked(True)
    assert dialog.preview.toolTip() == PREVIEW_DETECT_TIP
