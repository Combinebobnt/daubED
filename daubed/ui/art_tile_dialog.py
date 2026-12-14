"""Which tile of a Build Engine tile file to open.

An `.art` file is a tileset, so an open asks once per file which tile to
load, showing every tile that has pixels as a thumbnail labelled by its
global number then its size (`12  64x64`), so typing a number jumps to it.
Empty tiles are left out, and the labels keep the file's own numbering, so a
gap in the numbers is a gap in the file. A detail line names the selected
tile's animation, offsets and any `extra` bits, all of which the open drops.

**Thumbnails are Qt-allocated** and filled through one `bits()` view, never
built over the tile's own numpy buffer, and they show the see-through index
over the canvas's own checkerboard.

`ask_art_tile` is the patch target, the same arrangement as
`svg_size_dialog`: an unanswered modal under the `offscreen` platform aborts
the test process.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QBrush, QIcon, QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from daubed.io.art_codec import (
    TRANSPARENT_INDEX,
    ArtFile,
    ArtTile,
    animation_text,
    thumbnail_indices,
)
from daubed.ui.canvas_widget import checker_pixmap

THUMBNAIL_SIDE = 64


def item_label(tile: ArtTile) -> str:
    return f"{tile.number}  {tile.width}x{tile.height}"


def detail_text(tile: ArtTile) -> str:
    """The selected tile's metadata, every field the open will drop."""
    parts = [
        f"Tile {tile.number}, {tile.width}x{tile.height}",
        f"animation {animation_text(tile)}",
        f"offsets ({tile.xoff}, {tile.yoff})",
    ]
    if tile.extra:
        parts.append(f"extra bits {tile.extra}")
    return "; ".join(parts)


def thumbnail(data: bytes, tile: ArtTile) -> QPixmap:
    """The tile on a grey ramp over the checkerboard, fitted to the side."""
    indices = thumbnail_indices(data, tile, THUMBNAIL_SIDE)
    th, tw = indices.shape
    image = QImage(tw, th, QImage.Format_ARGB32)
    buffer = image.bits()
    buffer.setsize(image.byteCount())
    view = np.frombuffer(buffer, dtype=np.uint8).reshape(th, image.bytesPerLine() // 4, 4)
    # Grey, so the byte order of ARGB32 in memory does not matter for RGB.
    view[:, :tw, :3] = indices[:, :, None]
    view[:, :tw, 3] = np.where(indices == TRANSPARENT_INDEX, 0, 255)
    pixmap = QPixmap(THUMBNAIL_SIDE, THUMBNAIL_SIDE)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    left, top = (THUMBNAIL_SIDE - tw) // 2, (THUMBNAIL_SIDE - th) // 2
    painter.fillRect(left, top, tw, th, QBrush(checker_pixmap()))
    painter.drawImage(left, top, image)
    painter.end()
    return pixmap


class ArtTileDialog(QDialog):
    """An icon list of the file's non-empty tiles, a detail line, OK and Cancel."""

    def __init__(self, name: str, art: ArtFile, data: bytes, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Open Build Engine Tile")
        self._tiles = art.nonempty()

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                f"{name}: {len(self._tiles)} tiles with pixels, numbered "
                f"{art.tilestart} to {art.tileend}"
            )
        )
        self.tile_list = QListWidget()
        self.tile_list.setViewMode(QListView.IconMode)
        self.tile_list.setIconSize(QSize(THUMBNAIL_SIDE, THUMBNAIL_SIDE))
        self.tile_list.setResizeMode(QListView.Adjust)
        self.tile_list.setMovement(QListView.Static)
        self.tile_list.setUniformItemSizes(True)
        self.tile_list.setSelectionMode(QListWidget.SingleSelection)
        for tile in self._tiles:
            item = QListWidgetItem(QIcon(thumbnail(data, tile)), item_label(tile))
            item.setData(Qt.UserRole, tile.number)
            self.tile_list.addItem(item)
        layout.addWidget(self.tile_list, 1)

        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.tile_list.currentRowChanged.connect(self._on_row_changed)
        self.tile_list.itemDoubleClicked.connect(lambda _item: self.accept())
        self.tile_list.setCurrentRow(0)
        self.resize(560, 440)

    def _on_row_changed(self, row: int) -> None:
        self.detail_label.setText(detail_text(self._tiles[row]) if row >= 0 else "")

    def chosen_tile(self) -> int | None:
        """The selected tile's global number. Meaningful only after
        `exec_()` returns `Accepted`."""
        item = self.tile_list.currentItem()
        return None if item is None else int(item.data(Qt.UserRole))


def ask_art_tile(parent, path: Path, art: ArtFile, data: bytes) -> int | None:
    """Ask which tile of `path` to open. None on Cancel."""
    dialog = ArtTileDialog(Path(path).name, art, data, parent)
    if dialog.exec_() != QDialog.Accepted:
        return None
    return dialog.chosen_tile()
