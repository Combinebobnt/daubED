"""The Build Engine tile picker: which tiles it lists and how, what the detail
line says, what it returns, and how its thumbnails are drawn."""

from __future__ import annotations

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor

from daubed.io.art_codec import ANIM_OSCILLATING, decode_art, thumbnail_indices
from daubed.ui.art_tile_dialog import (
    THUMBNAIL_SIDE,
    ArtTileDialog,
    ask_art_tile,
    detail_text,
    thumbnail,
)
from tests.art_fixtures import build_art, picanm, solid


@pytest.fixture
def art_data():
    return build_art(
        [
            (solid(3, 2, 10), 0),
            (0, 4, 0),
            (solid(1, 5, 20), picanm(frames=4, kind=ANIM_OSCILLATING, xoff=2, yoff=-5, speed=3)),
            (solid(2, 2, 30), picanm(extra=5)),
        ],
        start=38,
    )


@pytest.fixture
def dialog(qapp, art_data):
    from tests.qt_teardown import dispose

    d = ArtTileDialog("TILES000.ART", decode_art(art_data), art_data)
    yield d
    dispose(qapp, d)


def _labels(dialog):
    return [dialog.tile_list.item(i).text() for i in range(dialog.tile_list.count())]


def test_only_tiles_with_pixels_are_listed_by_number_then_size(dialog):
    assert _labels(dialog) == ["38  3x2", "40  1x5", "41  2x2"]


def test_the_first_tile_starts_selected_and_is_what_ok_returns(dialog):
    assert dialog.tile_list.currentRow() == 0
    assert dialog.chosen_tile() == 38


def test_typing_a_number_selects_that_tile(dialog):
    dialog.tile_list.keyboardSearch("41")
    assert dialog.chosen_tile() == 41


def test_the_detail_line_names_animation_offsets_and_extra_bits(dialog):
    dialog.tile_list.setCurrentRow(1)
    assert dialog.detail_label.text() == (
        "Tile 40, 1x5; animation oscillating over tiles 40 to 44, speed 3; offsets (2, -5)"
    )
    dialog.tile_list.setCurrentRow(2)
    assert dialog.detail_label.text().endswith("offsets (0, 0); extra bits 5")


def test_detail_text_omits_extra_bits_when_zero(art_data):
    tile = decode_art(art_data).tiles[0]
    assert detail_text(tile) == "Tile 38, 3x2; animation none; offsets (0, 0)"


def test_every_item_has_a_thumbnail_icon(dialog):
    for i in range(dialog.tile_list.count()):
        assert not dialog.tile_list.item(i).icon().isNull()


def test_thumbnail_indices_fit_the_side_keeping_the_aspect():
    rows = [[1, 2, 3, 4], [5, 6, 7, 8]]
    data = build_art([(rows, 0)])
    small = thumbnail_indices(data, decode_art(data).tiles[0], 8)
    assert small.shape == (4, 8)
    assert small[:, ::2].tolist() == [[1, 2, 3, 4], [1, 2, 3, 4], [5, 6, 7, 8], [5, 6, 7, 8]]
    assert small.flags.writeable

    big = build_art([(200, 100, 0)], data=bytes(range(200)) * 100)
    shrunk = thumbnail_indices(big, decode_art(big).tiles[0], 64)
    assert shrunk.shape == (32, 64)


def test_the_see_through_index_is_drawn_over_the_checkerboard(qapp):
    from daubed.ui.canvas_widget import checker_pixmap

    data = build_art([([[10, 255]], 0)])
    image = thumbnail(data, decode_art(data).tiles[0]).toImage()
    assert (image.width(), image.height()) == (THUMBNAIL_SIDE, THUMBNAIL_SIDE)
    top = THUMBNAIL_SIDE // 4
    assert QColor(image.pixel(5, top + 5)).rgb() == QColor(10, 10, 10).rgb()
    checker = checker_pixmap().toImage()
    checker_colours = {
        checker.pixel(x, y) for x in range(checker.width()) for y in range(checker.height())
    }
    assert image.pixel(THUMBNAIL_SIDE - 5, top + 5) in checker_colours
    # Above and below the fitted thumbnail is left clear.
    assert QColor.fromRgba(image.pixel(5, 2)).alpha() == 0


def test_the_patch_target_returns_none_on_cancel_and_the_number_on_ok(qapp, art_data, monkeypatch):
    from PyQt5.QtWidgets import QDialog

    # Imported at collection, before the autouse recorder replaced it.
    real = ask_art_tile
    art = decode_art(art_data)
    monkeypatch.setattr(ArtTileDialog, "exec_", lambda self: QDialog.Rejected)
    assert real(None, "TILES000.ART", art, art_data) is None

    def choose_last(self):
        self.tile_list.setCurrentRow(self.tile_list.count() - 1)
        return QDialog.Accepted

    monkeypatch.setattr(ArtTileDialog, "exec_", choose_last)
    assert real(None, "TILES000.ART", art, art_data) == 41


def test_item_data_holds_the_global_number(dialog):
    numbers = [dialog.tile_list.item(i).data(Qt.UserRole) for i in range(dialog.tile_list.count())]
    assert numbers == [38, 40, 41]
