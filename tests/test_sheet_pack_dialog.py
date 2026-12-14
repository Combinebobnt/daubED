"""The Pack into Sheet dialog: readout, OK gating, the layout it returns and
the remembered margin and spacing. Built and driven, never `exec_`-ed."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.sheet import PackLayout
from daubed.ui.settings import PackerLayout, WindowSettings
from daubed.ui.sheet_pack_dialog import SheetPackDialog
from tests.qt_teardown import dispose


def make_palette(transparent: bool = True) -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(8) * 30
    entries[:, 3] = 255
    if transparent:
        entries[5] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=8)


def frames_doc(count: int, *, transparent: bool = True, hidden: int = 0) -> Document:
    layers = [
        Layer(pixels=np.full((3, 4), 1 + k % 4, dtype=np.uint8), name=f"F{k}")
        for k in range(count)
    ]
    for layer in layers[:hidden]:
        layer.visible = False
    doc = Document(
        size=Size(4, 3), kind=PixelKind.INDEX8, layers=layers,
        palette=make_palette(transparent),
    )
    doc.validate()
    return doc


@pytest.fixture
def dialog_for(qapp):
    made = []

    def build(source: Document, remembered: PackerLayout | None = None) -> SheetPackDialog:
        dialog = SheetPackDialog(source, remembered=remembered)
        made.append(dialog)
        return dialog

    yield build
    for dialog in made:
        dispose(qapp, dialog)


def test_the_readout_gives_frames_cells_and_sheet_size(dialog_for):
    dialog = dialog_for(frames_doc(12))
    assert dialog.columns.value() == 4  # ceil(sqrt(12))
    dialog.margin_x.setValue(2)
    dialog.spacing_y.setValue(1)
    # 2*2 + 4*4 = 20 wide; 3*3 + 2*1 = 11 tall.
    assert dialog.readout.text() == "12 frames in 4 x 3 cells of 4x3, sheet 20x11."
    assert dialog.ok_button.isEnabled()


def test_the_readout_carries_the_pack_notes(dialog_for):
    dialog = dialog_for(frames_doc(4, hidden=1))
    assert dialog.readout.text().splitlines()[1:] == ["1 hidden layer skipped."]
    assert dialog.readout.text().startswith("3 frames in 2 x 2 cells")


def test_columns_range_up_to_the_frame_count(dialog_for):
    dialog = dialog_for(frames_doc(5))
    assert (dialog.columns.minimum(), dialog.columns.maximum()) == (1, 5)


def test_a_fill_refusal_greys_ok_with_the_reason(dialog_for):
    dialog = dialog_for(frames_doc(4, transparent=False))
    dialog.columns.setValue(2)
    assert dialog.ok_button.isEnabled()
    dialog.margin_x.setValue(1)
    assert not dialog.ok_button.isEnabled()
    assert "no transparent colour" in dialog.readout.text()
    dialog.margin_x.setValue(0)
    dialog.columns.setValue(3)
    assert not dialog.ok_button.isEnabled()


@pytest.mark.parametrize("count, columns", [(3, 1), (5, 1), (6, 3), (8, 2), (9, 3)])
def test_with_no_transparent_colour_it_opens_on_a_count_that_packs(
    dialog_for, count, columns
):
    dialog = dialog_for(frames_doc(count, transparent=False))
    assert dialog.columns.value() == columns
    assert dialog.ok_button.isEnabled()


def test_a_size_refusal_greys_ok_with_the_reason(dialog_for, monkeypatch):
    from daubed.core import sheet

    monkeypatch.setattr(sheet, "MAX_SHEET_SIDE", 20)
    dialog = dialog_for(frames_doc(3))
    dialog.columns.setValue(3)
    dialog.spacing_x.setValue(5)
    assert not dialog.ok_button.isEnabled()
    assert "20 pixel limit" in dialog.readout.text()


def test_the_layout_and_answer_match_the_fields(dialog_for):
    dialog = dialog_for(frames_doc(6))
    dialog.columns.setValue(2)
    dialog.margin_x.setValue(1)
    dialog.margin_y.setValue(2)
    dialog.spacing_x.setValue(3)
    dialog.spacing_y.setValue(4)
    assert dialog.layout_answer() == PackLayout(2, Point(1, 2), Point(3, 4))
    assert dialog.answer() == PackerLayout(margin=(1, 2), spacing=(3, 4))


def test_it_opens_on_the_remembered_margin_and_spacing(dialog_for):
    dialog = dialog_for(frames_doc(3), PackerLayout(margin=(2, 1), spacing=(0, 3)))
    assert dialog.answer() == PackerLayout(margin=(2, 1), spacing=(0, 3))


def test_packer_layout_is_stored_as_a_diff(tmp_path):
    from PyQt5.QtCore import QSettings

    ini = tmp_path / "s.ini"
    written = WindowSettings(QSettings(str(ini), QSettings.IniFormat))
    assert written.packer_layout == PackerLayout()
    written.packer_layout = PackerLayout(margin=(1, 2), spacing=(3, 4))
    written.backend.sync()
    assert WindowSettings(QSettings(str(ini), QSettings.IniFormat)).packer_layout == (
        PackerLayout(margin=(1, 2), spacing=(3, 4))
    )
    written.packer_layout = PackerLayout(spacing=(3, 4))
    written.backend.sync()
    keys = sorted(QSettings(str(ini), QSettings.IniFormat).allKeys())
    assert keys == ["packer/spacing_x", "packer/spacing_y"]


def test_the_core_side_cap_is_the_ui_dimension_limit():
    from daubed.core.sheet import MAX_SHEET_SIDE
    from daubed.ui.geometry_dialog import MAX_DIMENSION

    assert MAX_SHEET_SIDE == MAX_DIMENSION
