"""The Sprite Offsets dialog's reference ghost: which image it is, where both
panes place it, how it paints, and Use Its Offsets."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QImage, QPainter
from PyQt5.QtTest import QTest

from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.io import png_doc
from daubed.ui.offsets_dialog import (
    DEFAULT_DIALOG_SIZE,
    REFERENCE_IS_ACTIVE_NOTE,
    REFERENCE_NO_FRAME_NOTE,
    REFERENCE_NO_ORIGIN_NOTE,
    REFERENCE_NONE,
    REFERENCE_PREVIOUS,
    USE_ITS_OFFSETS_NO_ORIGIN_TIP,
)


def _solid(size: Size, rgb, offsets: Point | None) -> Document:
    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    pixels[..., :3] = rgb
    pixels[..., 3] = 255
    return Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
        offsets=offsets,
    )


def _open(window, tmp_path, *specs):
    """`(stem, size, rgb, offsets)` per image, in order; the last is active."""
    entries = {}
    for stem, size, rgb, offsets in specs:
        path = tmp_path / f"{stem}.png"
        png_doc.save(_solid(size, rgb, offsets), path)
        assert window.load_path(path)
        entries[stem] = window._docset.active
    return entries


def _frames(window, tmp_path, *stems, offsets=Point(2, 3)):
    return _open(
        window, tmp_path, *((stem, Size(6, 4), (0, 255, 0), offsets) for stem in stems)
    )


def _activate(window, entry) -> None:
    window.activate_document(window._docset.index_of(entry))


def _editor(window):
    window.show_offsets_editor()
    dialog = window._offsets_dialog
    QTest.qWaitForWindowExposed(dialog)
    return dialog


def _choose(dialog, data) -> None:
    combo = dialog.reference_choice
    index = combo.findData(data)
    assert index >= 0, data
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def _reference_doc(dialog):
    return dialog.sprite_preview._reference.document


# ----------------------------------------------------------------------
# Placement
# ----------------------------------------------------------------------


@pytest.fixture
def placed(window, tmp_path):
    """An active 8x6 at (4, 6), pinned against a 10x10 reference at (5, 10)."""
    yield from _place(window, tmp_path)


@pytest.fixture
def themed_placed(qapp, request, tmp_path):
    """`placed` in a window built after the theme, as the app always is: the
    bare font is a point larger, and a test that does not theme first measures
    whichever font an earlier test on its worker left."""
    from daubed.ui.theme import apply_theme

    apply_theme(qapp)
    yield from _place(request.getfixturevalue("window"), tmp_path)


def _place(window, tmp_path):
    e = _open(
        window,
        tmp_path,
        ("ref", Size(10, 10), (255, 0, 0), Point(5, 10)),
        ("act", Size(8, 6), (0, 255, 0), Point(4, 6)),
    )
    dialog = _editor(window)
    _choose(dialog, e["ref"].uid)
    yield dialog
    dialog.close()


def test_the_reference_hangs_from_the_same_spot_by_its_own_origin(placed):
    """Named control: flipping the sign (`ref_at - at`) turns this red."""
    pane = placed.sprite_preview
    assert pane.reference_rect() == QRectF(-1, -4, 10, 10)
    content = pane.content_rect()
    assert content.contains(pane.reference_rect())
    assert content.contains(QRectF(0, 0, 8, 6))


def test_the_ghost_moves_with_a_drag_in_progress(placed):
    pane = placed.sprite_preview
    pane.set_dragging_at(Point(6, 6))
    assert pane.reference_rect() == QRectF(1, -4, 10, 10)
    pane.set_dragging_at(None)


def test_the_hud_pane_puts_the_reference_at_minus_its_own_offset(placed):
    assert placed.hud_preview.reference_rect() == QRectF(-5, -10, 10, 10)


def _sample(pane, at: QPointF) -> QColor:
    shot = pane.grab().toImage()
    ratio = shot.devicePixelRatio()
    return QColor(shot.pixel(int(at.x() * ratio), int(at.y() * ratio)))


def _red_over(under: QColor, opacity: float) -> QColor:
    """The same painter operations on a scratch image."""
    scratch = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
    scratch.fill(under)
    red = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
    red.fill(QColor(255, 0, 0))
    painter = QPainter(scratch)
    painter.setOpacity(opacity)
    painter.drawImage(QPointF(0, 0), red)
    painter.end()
    return QColor(scratch.pixel(0, 0))


def _assert_close(got: QColor, want: QColor) -> None:
    for channel in ("red", "green", "blue"):
        assert abs(getattr(got, channel)() - getattr(want, channel)()) <= 1, (
            channel, got.name(), want.name()
        )


def test_the_ghost_paints_at_its_opacity_over_the_pane(placed):
    """One pixel inside the ghost and outside the active image, Tint off."""
    placed.reference_tint.setChecked(False)
    pane = placed.sprite_preview
    got = _sample(pane, pane._transform().to_pane(8.5, -2.0))
    _assert_close(got, _red_over(pane.palette().window().color(), 0.5))


def test_the_ghost_is_drawn_over_the_image_not_under_it(placed):
    """Inside both: the opaque green image shows the red ghost on top. Drawn
    under, the green would hide it entirely."""
    placed.reference_tint.setChecked(False)
    pane = placed.sprite_preview
    got = _sample(pane, pane._transform().to_pane(2.5, 2.5))
    _assert_close(got, _red_over(QColor(0, 255, 0), 0.5))


def test_the_hud_pane_paints_the_ghost_too(window, tmp_path):
    e = _open(
        window,
        tmp_path,
        ("ref", Size(10, 10), (255, 0, 0), Point(-20, -30)),
        ("act", Size(8, 6), (0, 255, 0), Point(-100, -100)),
    )
    dialog = _editor(window)
    dialog.view_choice.setCurrentIndex(1)
    dialog.reference_tint.setChecked(False)
    pane = dialog.hud_preview
    at = pane._transform().to_pane(25.0, 35.0)
    under = _sample(pane, at)
    _choose(dialog, e["ref"].uid)
    _assert_close(_sample(pane, at), _red_over(under, 0.5))
    dialog.close()


def test_a_reference_with_no_origin_sits_at_zero_and_says_so(window, tmp_path):
    e = _open(
        window,
        tmp_path,
        ("ref", Size(10, 10), (255, 0, 0), None),
        ("act", Size(8, 6), (0, 255, 0), Point(4, 6)),
    )
    dialog = _editor(window)
    _choose(dialog, e["ref"].uid)
    assert dialog.sprite_preview.reference_rect() == QRectF(4, 6, 10, 10)
    assert dialog.reference_note.text() == REFERENCE_NO_ORIGIN_NOTE.format(name="ref.png")
    assert not dialog.use_its_offsets.isEnabled()
    assert dialog.use_its_offsets.toolTip() == USE_ITS_OFFSETS_NO_ORIGIN_TIP
    dialog.close()


# ----------------------------------------------------------------------
# Which image
# ----------------------------------------------------------------------


def test_none_is_the_default_and_the_active_image_is_not_offered(window, tmp_path):
    e = _frames(window, tmp_path, "TROOA1", "TROOB1")
    dialog = _editor(window)
    combo = dialog.reference_choice
    assert combo.currentText() == REFERENCE_NONE
    assert _reference_doc(dialog) is None
    offered = [combo.itemText(i) for i in range(combo.count())]
    assert offered == [REFERENCE_NONE, REFERENCE_PREVIOUS, "TROOA1.png"]
    assert combo.findData(e["TROOB1"].uid) == -1
    dialog.close()


def test_previous_frame_follows_the_active_image(window, tmp_path):
    e = _frames(window, tmp_path, "TROOA1", "TROOB1", "TROOC1", "TROOA2")
    _activate(window, e["TROOB1"])
    dialog = _editor(window)
    _choose(dialog, REFERENCE_PREVIOUS)
    assert _reference_doc(dialog) is e["TROOA1"].document

    _activate(window, e["TROOA1"])
    assert _reference_doc(dialog) is e["TROOB1"].document, "falls back to later"
    assert dialog.reference_choice.currentText() == REFERENCE_PREVIOUS
    dialog.close()


def test_previous_frame_never_takes_another_rotation(window, tmp_path):
    e = _frames(window, tmp_path, "TROOA2", "TROOB1")
    _activate(window, e["TROOB1"])
    dialog = _editor(window)
    _choose(dialog, REFERENCE_PREVIOUS)
    assert _reference_doc(dialog) is None
    assert dialog.reference_note.text() == REFERENCE_NO_FRAME_NOTE.format(
        prefix="TROO", rotation="1"
    )
    dialog.close()


def test_previous_frame_never_takes_a_mirrored_second_pair(window, tmp_path):
    e = _frames(window, tmp_path, "TROOA2A8", "TROOB8")
    _activate(window, e["TROOB8"])
    dialog = _editor(window)
    _choose(dialog, REFERENCE_PREVIOUS)
    assert _reference_doc(dialog) is None
    dialog.close()


def test_a_pinned_reference_survives_a_refresh_and_an_edit(window, tmp_path):
    e = _frames(window, tmp_path, "TROOA1", "TROOB1")
    dialog = _editor(window)
    _choose(dialog, e["TROOA1"].uid)
    dialog.x_box.setValue(5)
    dialog.refresh_from_document()
    assert _reference_doc(dialog) is e["TROOA1"].document
    assert dialog.reference_choice.currentData() == e["TROOA1"].uid
    dialog.close()


def test_a_pinned_reference_made_active_shows_nothing_and_says_so(window, tmp_path):
    e = _frames(window, tmp_path, "TROOA1", "TROOB1")
    dialog = _editor(window)
    _choose(dialog, e["TROOA1"].uid)
    _activate(window, e["TROOA1"])
    assert _reference_doc(dialog) is None
    assert dialog.reference_note.text() == REFERENCE_IS_ACTIVE_NOTE
    assert dialog.reference_choice.currentData() == e["TROOA1"].uid
    dialog.close()


def test_closing_a_pinned_reference_from_the_strip_drops_it(window, tmp_path):
    e = _frames(window, tmp_path, "TROOA1", "TROOB1")
    dialog = _editor(window)
    _choose(dialog, e["TROOA1"].uid)
    window._close_entry(e["TROOA1"].uid)
    assert _reference_doc(dialog) is None
    assert dialog.reference_choice.currentText() == REFERENCE_NONE
    assert not dialog.reference_note.isVisible()
    dialog.close()


def test_closing_a_pinned_reference_among_several_drops_it(window, tmp_path):
    """Close Selected Images with the active image staying open: the bulk
    path's non-active branch, which did not reach the editor before."""
    e = _frames(window, tmp_path, "TROOA1", "TROOB1", "TROOC1")
    dialog = _editor(window)
    _choose(dialog, e["TROOA1"].uid)
    window._close_selected_entries({e["TROOA1"].uid, e["TROOB1"].uid})
    assert len(window._docset) == 1
    assert _reference_doc(dialog) is None
    assert dialog.reference_choice.currentText() == REFERENCE_NONE
    dialog.close()


# ----------------------------------------------------------------------
# Use Its Offsets and the row's controls
# ----------------------------------------------------------------------


def test_use_its_offsets_records_one_set_offsets_and_tells_the_window(
    window, tmp_path
):
    e = _open(
        window,
        tmp_path,
        ("ref", Size(10, 10), (255, 0, 0), Point(5, 10)),
        ("act", Size(8, 6), (0, 255, 0), Point(4, 6)),
    )
    dialog = _editor(window)
    _choose(dialog, e["ref"].uid)
    document = e["act"].document
    before = len(document.history.undo_items())
    rows = window.history_panel.list.count()
    assert dialog.use_its_offsets.isEnabled()

    QTest.mouseClick(dialog.use_its_offsets, Qt.LeftButton)

    assert document.offsets == Point(5, 10)
    assert [i.description for i in document.history.undo_items()[before:]] == [
        "Set Offsets"
    ]
    assert window.history_panel.list.count() == rows + 1
    assert not dialog.use_its_offsets.isEnabled(), "the two now match"
    dialog.close()


def test_opacity_slider_and_box_agree_and_reach_the_panes(placed):
    placed.reference_opacity_slider.setValue(30)
    assert placed.reference_opacity.value() == 30
    assert placed.sprite_preview._reference.opacity == pytest.approx(0.3)
    placed.reference_opacity.setValue(70)
    assert placed.reference_opacity_slider.value() == 70
    assert placed.hud_preview._reference.opacity == pytest.approx(0.7)
    placed.reference_tint.setChecked(False)
    assert placed.sprite_preview._reference.tint is False


def test_enter_in_the_opacity_box_fires_no_button(window, tmp_path):
    e = _open(
        window,
        tmp_path,
        ("ref", Size(10, 10), (255, 0, 0), Point(5, 10)),
        ("act", Size(8, 6), (0, 255, 0), Point(4, 6)),
    )
    dialog = _editor(window)
    _choose(dialog, e["ref"].uid)
    before = len(e["act"].document.history.undo_items())
    dialog.reference_opacity.setFocus()
    dialog.reference_opacity.lineEdit().selectAll()
    QTest.keyClicks(dialog.reference_opacity, "40")
    QTest.keyClick(dialog.reference_opacity, Qt.Key_Return)
    assert dialog.reference_opacity.value() == 40
    assert len(e["act"].document.history.undo_items()) == before
    assert not dialog.use_its_offsets.autoDefault()
    dialog.close()


def test_a_hidden_editor_skips_the_reference_and_catches_up_on_show(
    window, tmp_path, monkeypatch
):
    """The window refreshes the editor on every stroke whether it shows or
    not, so listing the open images must wait for it to be seen."""
    e = _frames(window, tmp_path, "TROOA1", "TROOB1")
    dialog = _editor(window)
    _choose(dialog, e["TROOA1"].uid)
    dialog.close()
    calls = []
    real = window.open_documents
    monkeypatch.setattr(window, "open_documents", lambda: calls.append(1) or real())
    dialog.refresh_from_document()
    assert calls == []
    assert _reference_doc(dialog) is None, "a hidden editor holds no document"

    window.show_offsets_editor()
    assert calls
    assert _reference_doc(dialog) is e["TROOA1"].document
    dialog.close()


def test_the_opacity_controls_grey_with_no_reference(placed):
    assert placed.reference_opacity.isEnabled()
    _choose(placed, None)
    assert not placed.reference_opacity.isEnabled()
    assert not placed.reference_opacity_slider.isEnabled()
    assert not placed.reference_tint.isEnabled()


def test_the_dialog_still_fits_its_default_size(themed_placed):
    """Control: a fixed-height dummy row added to the layout turns this red."""
    layout = themed_placed.layout()
    layout.invalidate()
    layout.activate()
    hint = themed_placed.minimumSizeHint()
    assert hint.width() <= DEFAULT_DIALOG_SIZE[0], hint
    assert hint.height() <= DEFAULT_DIALOG_SIZE[1], hint
