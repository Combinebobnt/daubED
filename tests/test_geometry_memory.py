"""Resize Image and Canvas Size reopen on their last accepted answer.

The request's own case: apply a resize, undo it, reopen the dialog, and it
holds the values that were applied rather than the image's restored size.
`opening_state` carries the rule for what a remembered size means over an
image of another size, so it is tested on its own without a widget.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from daubed.core.document import Document
from daubed.core.geom_ops import Anchor
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.transform import Resample
from daubed.ui import dialog_memory
from daubed.ui.geometry_dialog import (
    UNIT_PERCENT,
    UNIT_PIXELS,
    FillChoice,
    GeometryAnswer,
    GeometryDialog,
    Mode,
    opening_state,
)


def _answer(**fields) -> GeometryAnswer:
    base = dict(
        unit=UNIT_PIXELS, source=Size(128, 128), result=Size(64, 64),
        percent=(50, 50), maintain_aspect=True, anchor=Anchor.CENTER,
        fill=FillChoice.TRANSPARENT, resample=Resample.NEAREST,
    )
    base.update(fields)
    return GeometryAnswer(**base)


def _rgba(size: Size) -> Document:
    pixels = np.full((size.h, size.w, 4), 200, dtype=np.uint8)
    return Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _indexed(size: Size, *, transparent: bool = True) -> Document:
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    if transparent:
        entries[0, 3] = 0
    return Document(
        size=size, kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ones((size.h, size.w), dtype=np.uint8), name="L0")],
        palette=Palette(entries=entries, trns_length=4),
    )


def _open(window, document: Document) -> None:
    window._document = document
    window._update_document_actions()


def _drive(monkeypatch, act=None, result=QDialog.Accepted) -> dict:
    """Patch `exec_` to run `act` on the real dialog, then return `result`."""
    seen = {}

    def fake_exec(self):
        seen["dialog"] = self
        if act is not None:
            act(self)
        return result

    monkeypatch.setattr(GeometryDialog, "exec_", fake_exec)
    return seen


def _peek(window, monkeypatch, command) -> GeometryDialog:
    seen = _drive(monkeypatch, result=QDialog.Rejected)
    command()
    return seen["dialog"]


def _set_size(dialog, w, h, *, aspect=False):
    dialog.maintain_aspect.setChecked(aspect)
    dialog.width_box.setValue(w)
    dialog.height_box.setValue(h)


# ----------------------------------------------------------------------
# opening_state
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer, current, expected",
    [
        (None, Size(30, 20), (UNIT_PIXELS, Size(30, 20), (30, 20))),
        (_answer(), Size(128, 128), (UNIT_PIXELS, Size(64, 64), (64, 64))),
        (_answer(), Size(32, 16), (UNIT_PIXELS, Size(32, 16), (32, 16))),
        (_answer(unit=UNIT_PERCENT, percent=(50, 25)), Size(40, 40),
         (UNIT_PERCENT, Size(20, 10), (50, 25))),
        (_answer(unit=UNIT_PERCENT, percent=(50, 50)), Size(7, 7),
         (UNIT_PERCENT, Size(4, 4), (50, 50))),
        (_answer(unit=UNIT_PERCENT, source=Size(1000, 1000), result=Size(333, 333),
                 percent=(33, 33)), Size(1000, 1000),
         (UNIT_PERCENT, Size(333, 333), (33, 33))),
    ],
    ids=["none", "same-size", "other-size", "percent", "odd-percent", "percent-same-size"],
)
def test_opening_state(answer, current, expected):
    assert opening_state(answer, current) == expected


# ----------------------------------------------------------------------
# Through the window
# ----------------------------------------------------------------------


def _resize_to_100x50_bilinear(dialog):
    _set_size(dialog, 100, 50)
    dialog.resample_combo.setCurrentIndex(dialog.resample_combo.findData(Resample.BILINEAR))


def test_resize_undo_reopen_holds_the_applied_values(window, monkeypatch):
    doc = _rgba(Size(128, 128))
    _open(window, doc)
    _drive(monkeypatch, _resize_to_100x50_bilinear)
    window._resize_image_command()
    assert doc.size == Size(100, 50)

    window.undo()
    assert window.document.size == Size(128, 128)
    dialog = _peek(window, monkeypatch, window._resize_image_command)

    assert (dialog.width_box.value(), dialog.height_box.value()) == (100, 50)
    assert dialog.result_size() == Size(100, 50)
    assert dialog.resample_filter() is Resample.BILINEAR
    assert not dialog.maintain_aspect.isChecked()


def test_resize_reopened_over_another_size_offers_that_size(window, monkeypatch):
    _open(window, _rgba(Size(128, 128)))
    _drive(monkeypatch, _resize_to_100x50_bilinear)
    window._resize_image_command()

    _open(window, _rgba(Size(32, 24)))
    dialog = _peek(window, monkeypatch, window._resize_image_command)

    assert (dialog.width_box.value(), dialog.height_box.value()) == (32, 24)
    assert dialog.resample_filter() is Resample.BILINEAR


def test_resize_percent_reopens_at_the_same_percent_on_another_image(window, monkeypatch):
    def half(dialog):
        dialog.unit_combo.setCurrentText(UNIT_PERCENT)
        dialog.width_box.setValue(50)

    _open(window, _rgba(Size(128, 128)))
    _drive(monkeypatch, half)
    window._resize_image_command()
    assert window.document.size == Size(64, 64)

    _open(window, _rgba(Size(40, 20)))
    dialog = _peek(window, monkeypatch, window._resize_image_command)

    assert dialog.unit_combo.currentText() == UNIT_PERCENT
    assert (dialog.width_box.value(), dialog.height_box.value()) == (50, 50)
    assert dialog.result_size() == Size(20, 10)


def test_a_remembered_filter_opens_as_nearest_on_an_indexed_image(window, monkeypatch):
    _open(window, _rgba(Size(128, 128)))
    _drive(monkeypatch, _resize_to_100x50_bilinear)
    window._resize_image_command()

    _open(window, _indexed(Size(128, 128)))
    dialog = _peek(window, monkeypatch, window._resize_image_command)

    assert dialog.resample_filter() is Resample.NEAREST
    assert (dialog.width_box.value(), dialog.height_box.value()) == (100, 50)


def test_cancel_records_nothing(window, monkeypatch):
    _open(window, _rgba(Size(128, 128)))
    _drive(monkeypatch, _resize_to_100x50_bilinear, result=QDialog.Rejected)
    window._resize_image_command()

    assert window._dialog_memory.recall(dialog_memory.RESIZE) is None
    dialog = _peek(window, monkeypatch, window._resize_image_command)
    assert (dialog.width_box.value(), dialog.height_box.value()) == (128, 128)
    assert dialog.resample_filter() is Resample.NEAREST


def test_canvas_size_anchor_and_fill_come_back(window, monkeypatch):
    def grow(dialog):
        _set_size(dialog, 40, 30)
        dialog.anchor.set_selected(Anchor.BOTTOM_RIGHT)
        dialog.fill_combo.setCurrentIndex(dialog.fill_combo.findData(FillChoice.WHITE))

    _open(window, _rgba(Size(16, 16)))
    _drive(monkeypatch, grow)
    window._canvas_size_command()
    window.undo()
    dialog = _peek(window, monkeypatch, window._canvas_size_command)

    assert (dialog.width_box.value(), dialog.height_box.value()) == (40, 30)
    assert dialog.anchor_value() is Anchor.BOTTOM_RIGHT
    assert dialog.fill_choice() is FillChoice.WHITE


def test_a_remembered_colour_fill_opens_as_transparent_on_an_indexed_image(qapp):
    remembered = _answer(anchor=Anchor.BOTTOM_RIGHT, fill=FillChoice.WHITE)
    dialog = GeometryDialog(
        Size(16, 16), Mode.CANVAS_SIZE, kind=PixelKind.INDEX8, remembered=remembered
    )

    assert dialog.fill_choice() is FillChoice.TRANSPARENT
    assert dialog.anchor_value() is Anchor.BOTTOM_RIGHT


def test_resize_and_canvas_size_remember_apart(window, monkeypatch):
    _open(window, _rgba(Size(128, 128)))
    _drive(monkeypatch, _resize_to_100x50_bilinear)
    window._resize_image_command()
    window.undo()

    dialog = _peek(window, monkeypatch, window._canvas_size_command)
    assert (dialog.width_box.value(), dialog.height_box.value()) == (128, 128)


def test_a_refused_canvas_size_reopens_on_the_refused_values(window, monkeypatch):
    def grow(dialog):
        _set_size(dialog, 12, 9)
        dialog.anchor.set_selected(Anchor.TOP_LEFT)

    doc = _indexed(Size(8, 6), transparent=False)
    _open(window, doc)
    _drive(monkeypatch, grow)
    window._canvas_size_command()
    assert doc.size == Size(8, 6)

    dialog = _peek(window, monkeypatch, window._canvas_size_command)
    assert (dialog.width_box.value(), dialog.height_box.value()) == (12, 9)
    assert dialog.anchor_value() is Anchor.TOP_LEFT


def test_restore_defaults_puts_back_the_unremembered_state(qapp):
    remembered = _answer(
        unit=UNIT_PERCENT, percent=(50, 25), maintain_aspect=False,
        anchor=Anchor.TOP, fill=FillChoice.BLACK, resample=Resample.BILINEAR,
    )
    dialog = GeometryDialog(
        Size(128, 128), Mode.CANVAS_SIZE, kind=PixelKind.RGBA8, remembered=remembered
    )
    assert dialog.unit_combo.currentText() == UNIT_PERCENT

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

    assert dialog.unit_combo.currentText() == UNIT_PIXELS
    assert (dialog.width_box.value(), dialog.height_box.value()) == (128, 128)
    assert dialog.result_size() == Size(128, 128)
    assert dialog.maintain_aspect.isChecked()
    assert dialog.anchor_value() is Anchor.CENTER
    assert dialog.fill_choice() is FillChoice.TRANSPARENT
    assert dialog.resample_filter() is Resample.NEAREST


@pytest.mark.parametrize("lead", ["width", "height"])
def test_a_locked_percent_is_recorded_as_typed_not_as_rounded(qapp, lead):
    dialog = GeometryDialog(Size(7, 7), Mode.RESIZE, kind=PixelKind.RGBA8)
    dialog.unit_combo.setCurrentText(UNIT_PERCENT)
    assert dialog.maintain_aspect.isChecked()
    getattr(dialog, f"{lead}_box").setValue(50)
    answer = dialog.answer()
    assert answer.percent == (50, 50)

    reopened = GeometryDialog(Size(128, 128), Mode.RESIZE, kind=PixelKind.RGBA8, remembered=answer)
    assert reopened.result_size() == Size(64, 64)


def test_restore_defaults_then_cancel_leaves_the_memory(window, monkeypatch):
    _open(window, _rgba(Size(128, 128)))
    _drive(monkeypatch, _resize_to_100x50_bilinear)
    window._resize_image_command()
    before = window._dialog_memory.recall(dialog_memory.RESIZE)

    def restore(dialog):
        dialog.restore_defaults()

    _drive(monkeypatch, restore, result=QDialog.Rejected)
    window._resize_image_command()

    assert window._dialog_memory.recall(dialog_memory.RESIZE) == before


# ----------------------------------------------------------------------
# Offset
# ----------------------------------------------------------------------


def _drive_offset(monkeypatch, act=None, result=QDialog.Accepted) -> dict:
    from daubed.ui.offset_dialog import OffsetDialog

    seen = {}

    def fake_exec(self):
        seen["dialog"] = self
        if act is not None:
            act(self)
        return result

    monkeypatch.setattr(OffsetDialog, "exec_", fake_exec)
    return seen


def _offset_by(dx, dy):
    def act(dialog):
        dialog._x.setValue(dx)
        dialog._y.setValue(dy)
    return act


def test_offset_undo_reopen_holds_the_applied_amount(window, monkeypatch):
    _open(window, _rgba(Size(16, 16)))
    _drive_offset(monkeypatch, _offset_by(5, -3))
    window._offset_image_command()
    window.undo()

    seen = _drive_offset(monkeypatch, result=QDialog.Rejected)
    window._offset_image_command()
    assert seen["dialog"].result_delta() == (5, -3)


def test_a_remembered_offset_is_clamped_into_a_smaller_image(window, monkeypatch):
    _open(window, _rgba(Size(64, 64)))
    _drive_offset(monkeypatch, _offset_by(40, -3))
    window._offset_image_command()

    _open(window, _rgba(Size(32, 32)))
    seen = _drive_offset(monkeypatch, result=QDialog.Rejected)
    window._offset_image_command()
    assert seen["dialog"].result_delta() == (32, -3)


def test_image_and_layer_offsets_remember_apart(window, monkeypatch):
    from tests.test_layer_geometry_menu import _adopt, _two_layer_document

    _adopt(window, _two_layer_document(Size(6, 6)))
    _drive_offset(monkeypatch, _offset_by(2, 1))
    assert window._offset_layer_command()

    seen = _drive_offset(monkeypatch, result=QDialog.Rejected)
    window._offset_image_command()
    assert seen["dialog"].result_delta() == (0, 0)

    _drive_offset(monkeypatch, _offset_by(-1, 4))
    window._offset_image_command()
    seen = _drive_offset(monkeypatch, result=QDialog.Rejected)
    window._offset_layer_command()
    assert seen["dialog"].result_delta() == (2, 1)


def test_offset_restore_defaults_then_cancel_leaves_the_memory(window, monkeypatch):
    _open(window, _rgba(Size(16, 16)))
    _drive_offset(monkeypatch, _offset_by(5, -3))
    window._offset_image_command()
    before = window._dialog_memory.recall(dialog_memory.OFFSET_IMAGE)
    assert before is not None

    def restore(dialog):
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
        assert dialog.result_delta() == (0, 0)

    _drive_offset(monkeypatch, restore, result=QDialog.Rejected)
    window._offset_image_command()

    assert window._dialog_memory.recall(dialog_memory.OFFSET_IMAGE) is before


def test_offset_restore_defaults_puts_back_zero(qapp):
    from daubed.ui.offset_dialog import OffsetAnswer, OffsetDialog

    dialog = OffsetDialog(Size(16, 16), remembered=OffsetAnswer(5, -3))
    assert dialog.result_delta() == (5, -3)
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
    assert dialog.result_delta() == (0, 0)
