#!/usr/bin/env python3
"""Contact sheet of the drawn icon set, for reviewing it at the sizes it ships.

Menus and the main toolbar paint these at 16px, where a detail that reads
fine at 24 can merge into a smudge. Checking that menu by menu means a
screenshot per menu per theme; this puts every icon on one image instead, at
16 and 24px, on each palette theme's own window colour with that theme's own
ink. System has no palette of its own to read.

The colours come from the theme registry rather than being written down here,
so the sheet shows what the program paints and cannot drift from it.

Usage:
    python3 tools/icon_sheet.py [--out sheet.png] [--zoom N] [NAME ...]
    python3 tools/icon_sheet.py --pages DIRECTORY [--surface button] [NAME ...]

`NAME` limits the sheet to those icons, in the order given. `--zoom` scales
the finished sheet up by an integer factor with no smoothing, so each 16px
pixel becomes an N by N block: it is for looking closely, and the 1:1 sheet
is the one that says whether an icon reads.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: The sizes every icon is shown at. 16 is what menus and the main toolbar
#: use; 24 is the design grid at 1:1.
SIZES = (16, 24)

PAD = 4
GAP = 6
NAME_WIDTH = 170
COLUMNS = 3


def _theme_colours():
    """`(label, backdrop, ink)` for each theme the sheet shows."""
    from PyQt5.QtGui import QPalette

    from daubed.ui import themes

    colours = []
    for theme in themes.THEMES[1:]:
        palette = theme.palette()
        colours.append(
            (
                theme.label,
                palette.color(QPalette.Window),
                palette.color(QPalette.ButtonText),
            )
        )
    return colours


def render_sheet(names, zoom: int = 1):
    """The sheet for `names` as a `QImage`, scaled by `zoom`."""
    from PyQt5.QtCore import QRectF, Qt
    from PyQt5.QtGui import QImage, QPainter

    from daubed.ui.icon_art import paint_icon

    colours = _theme_colours()
    panel_width = PAD + sum(SIZES) + GAP * (len(SIZES) - 1) + PAD
    row_height = PAD + max(SIZES) + PAD
    cell_width = panel_width * len(colours) + NAME_WIDTH
    rows = (len(names) + COLUMNS - 1) // COLUMNS

    # The first theme's backdrop behind the labels, with its own ink as text.
    _, label_backdrop, label_ink = colours[0]
    sheet = QImage(cell_width * COLUMNS, row_height * rows, QImage.Format_ARGB32)
    sheet.fill(label_backdrop)

    painter = QPainter(sheet)
    try:
        painter.setPen(label_ink)
        for index, name in enumerate(names):
            left = (index % COLUMNS) * cell_width
            top = (index // COLUMNS) * row_height
            for panel, (_, backdrop, ink) in enumerate(colours):
                panel_left = left + panel * panel_width
                painter.fillRect(panel_left, top, panel_width, row_height, backdrop)
                x = panel_left + PAD
                for size in SIZES:
                    y = top + PAD + (max(SIZES) - size) // 2
                    painter.drawPixmap(x, y, paint_icon(name, size, ink))
                    x += size + GAP
            text_rect = QRectF(
                left + panel_width * len(colours) + PAD, top, NAME_WIDTH - PAD, row_height
            )
            painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, name)
    finally:
        painter.end()

    if zoom > 1:
        sheet = sheet.scaled(
            sheet.width() * zoom, sheet.height() * zoom, transformMode=Qt.FastTransformation
        )
    return sheet


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help="icons to show (default: all)")
    parser.add_argument(
        "--out", type=Path, default=Path(tempfile.gettempdir()) / "daubed_icon_sheet.png"
    )
    parser.add_argument("--zoom", type=int, default=1, help="integer upscale factor")
    parser.add_argument("--pages", type=Path, help="write labelled native-size pages by theme")
    parser.add_argument("--surface", choices=("window", "button", "base", "menu-active"),
                        help="palette backdrop for pages (default: window)")
    args = parser.parse_args(argv)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from daubed.ui.icons import ICON_NAMES

    app = QApplication.instance() or QApplication([])  # noqa: F841

    unknown = [name for name in args.names if name not in ICON_NAMES]
    if unknown:
        parser.error(f"no such icon: {', '.join(unknown)}")
    if args.zoom < 1:
        parser.error("--zoom must be 1 or more")

    if args.pages:
        if args.zoom != 1:
            parser.error("paged comparisons are always at actual size")
        write_pages(args.pages, list(args.names) or list(ICON_NAMES), args.surface or "window")
        return 0
    if args.surface:
        parser.error("--surface needs --pages")

    sheet = render_sheet(list(args.names) or list(ICON_NAMES), args.zoom)
    if not sheet.save(str(args.out)):
        print(f"could not write {args.out}", file=sys.stderr)
        return 1
    print(f"Wrote {args.out} ({sheet.width()}x{sheet.height()})")
    return 0


def write_pages(directory, names, surface):
    """Show provider pixmaps on uniform palette faces, not simulated widgets."""
    from PyQt5.QtGui import QIcon, QImage, QPainter, QPalette
    from PyQt5.QtWidgets import QApplication

    from daubed.ui import themes
    from daubed.ui.icon_art import TOOLBAR_AND_LAYERS
    from daubed.ui.icons import DrawnIconProvider

    face, text_role, mode = {
        "window": (QPalette.Window, QPalette.WindowText, QIcon.Normal),
        "button": (QPalette.Button, QPalette.ButtonText, QIcon.Normal),
        "base": (QPalette.Base, QPalette.Text, QIcon.Normal),
        "menu-active": (QPalette.Highlight, QPalette.HighlightedText, QIcon.Active),
    }[surface]
    directory.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance()
    original = app.palette()
    try:
        for theme in themes.THEMES:
            palette = theme.palette() if theme.palette is not None else original
            app.setPalette(palette)
            provider = DrawnIconProvider()
            for start in range(0, len(names), 48):
                page = names[start:start + 48]
                rows = (len(page) + 2) // 3
                image = QImage(900, 32 + rows * 32, QImage.Format_RGB32)
                image.fill(palette.color(face))
                painter = QPainter(image)
                try:
                    painter.setPen(palette.color(text_role))
                    painter.drawText(6, 20, f"{theme.label}  /  {surface}  /  16 and 24 px")
                    for i, name in enumerate(page):
                        x, y = 300 * (i % 3) + 6, 32 + 32 * (i // 3)
                        normal = QPalette.Base if mode == QIcon.Active else face
                        active = palette.color(face) if mode == QIcon.Active else None
                        icon = (provider.surface_icon(name, palette.color(normal), active)
                                if name in TOOLBAR_AND_LAYERS else provider.icon(name))
                        for size in SIZES:
                            painter.drawPixmap(
                                x, y + (32 - size) // 2, icon.pixmap(size, size, mode)
                            )
                            x += size + GAP
                        painter.drawText(x, y + 21, name)
                finally:
                    painter.end()
                path = directory / f"{surface}-{theme.name}-{start // 48 + 1}.png"
                if not image.save(str(path)):
                    raise OSError(f"could not write {path}")
    finally:
        app.setPalette(original)


if __name__ == "__main__":
    raise SystemExit(main())
