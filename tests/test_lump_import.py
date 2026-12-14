"""Importing a palette-less lump through the window: Import from File (by way
of `_import_paths`, which the drop route shares) and Import Sprite Sheet.

A Doom picture opens on a placeholder grey ramp. Into an indexed image it
must land by index with no question asked; into a truecolour one it must ask
for a palette once per batch, or skip the lumps on Cancel. Every target keeps
its transparent index at 5, so a gap landing on the picture's 247 shows.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QMessageBox

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import palette_io, png_doc
from daubed.ui import main_window
from daubed.ui.sheet_dialog import SheetSliceDialog
from tests.doom_fixtures import build_picture

SIZE = Size(8, 6)
#: Column 0 paints 1 then 2, column 1 paints 3 over one gap, column 2 is all gap.
GAPPY = [[(0, [1, 2])], [(0, [3])], []]
GAPPY_INDICES = [[1, 3, None], [2, None, None]]


def _palette(count=256, transparent_at=5) -> Palette:
    entries = np.zeros((count, 4), dtype=np.uint8)
    for i in range(count):
        entries[i] = (1 + (i * 11) % 254, 1 + (i * 37) % 254, 1 + (i * 71) % 254, 255)
    entries[transparent_at] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=count)


def _indexed_target(window, palette=None) -> Document:
    pixels = np.full((SIZE.h, SIZE.w), 1, dtype=np.uint8)
    document = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Base")],
        palette=palette if palette is not None else _palette(),
    )
    window._adopt_document(document, None, append=True)
    return document


def _truecolour_target(window) -> Document:
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, :] = (40, 50, 60, 255)
    document = Document(
        size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="Base")]
    )
    window._adopt_document(document, None, append=True)
    return document


def _lump(tmp_path, name="wall.lmp", columns=GAPPY, width=3, height=2):
    path = tmp_path / name
    path.write_bytes(build_picture(width, height, 0, 0, columns))
    return path


def _region(layer, w=3, h=2):
    return layer.pixels[:h, :w]


def _lands(pixels, expected, gap):
    return pixels.tolist() == [
        [gap if value is None else value for value in row] for row in expected
    ]


@pytest.fixture
def dialogs(monkeypatch):
    """Answers each file dialog by its title's first word, recording titles."""

    class Recorder:
        def __init__(self):
            self.titles = []
            self.answers = {}

        def __call__(self, _parent, title, *args, **kwargs):
            self.titles.append(title)
            for prefix, answer in self.answers.items():
                if title.startswith(prefix):
                    return (str(answer), "")
            return ("", "")

    recorder = Recorder()
    monkeypatch.setattr(main_window.QFileDialog, "getOpenFileName", recorder)
    return recorder


@pytest.fixture
def boxes(monkeypatch):
    """Records any message box, which unpatched would abort the process."""
    seen = []
    for name in ("question", "critical", "warning"):
        monkeypatch.setattr(
            QMessageBox,
            name,
            staticmethod(lambda _p, title, *a, **k: seen.append(title) or QMessageBox.No),
        )
    return seen


@pytest.fixture
def no_offer(monkeypatch):
    def refuse(self, refusal):
        raise AssertionError(f"truecolour offer raised: {refusal}")

    monkeypatch.setattr(main_window.MainWindow, "_offer_truecolour_paste", refuse)


def _palette_file(tmp_path, palette) -> object:
    path = tmp_path / "game.pal"
    palette_io.write_palette(path, palette, "jasc")
    return path


def test_a_lump_into_an_indexed_image_lands_by_index_without_a_question(
    window, tmp_path, dialogs, boxes, no_offer
):
    document = _indexed_target(window)

    window._import_paths([_lump(tmp_path)])

    assert dialogs.titles == [] and boxes == []
    assert len(document.layers) == 2
    assert _lands(_region(document.layers[1]), GAPPY_INDICES, gap=5)
    assert document.history.undo_description == "Import Layers"
    assert window.status_message.startswith("Imported by palette index")
    document.validate()


def test_a_lump_into_a_truecolour_image_takes_the_chosen_palettes_colours(
    window, tmp_path, dialogs, boxes
):
    document = _truecolour_target(window)
    game = _palette(transparent_at=0)
    dialogs.answers["Palette"] = _palette_file(tmp_path, game)

    window._import_paths([_lump(tmp_path)])

    assert dialogs.titles == ["Palette for wall.lmp"]
    imported = _region(document.layers[1])
    assert imported[0, 0].tolist() == game.entries[1].tolist()
    assert imported[0, 1].tolist() == game.entries[3].tolist()
    assert imported[1, 1, 3] == 0 and imported[0, 2, 3] == 0
    document.validate()


def test_a_cancelled_palette_skips_every_lump_and_imports_the_rest(
    window, tmp_path, dialogs, boxes
):
    document = _truecolour_target(window)
    png = tmp_path / "plain.png"
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, :] = (9, 8, 7, 255)
    png_doc.save(
        Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="P")]),
        png,
    )

    window._import_paths([_lump(tmp_path, "a.lmp"), png, _lump(tmp_path, "b.lmp")])

    assert dialogs.titles == ["Palette for 2 imported lumps"]
    assert [layer.name for layer in document.layers] == ["Base", "plain"]
    assert "Skipped a.lmp, b.lmp: no palette attached" in window.status_message


def test_a_failed_file_is_still_named_beside_a_lump_landed_by_index(
    window, tmp_path, dialogs, boxes, no_offer
):
    _indexed_target(window)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")

    window._import_paths([bad, _lump(tmp_path)])

    assert "Could not import: bad.png" in window.status_message
    assert "Imported by palette index" in window.status_message


def test_paint_on_a_transparent_entry_is_still_reported_when_the_batch_converts(
    window, tmp_path, dialogs, boxes, monkeypatch
):
    _indexed_target(window)
    png = tmp_path / "odd.png"
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, :] = (250, 3, 250, 255)
    png_doc.save(
        Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="P")]),
        png,
    )
    monkeypatch.setattr(
        main_window.MainWindow, "_offer_truecolour_paste", lambda self, refusal: True
    )

    window._import_paths([_lump(tmp_path, columns=[[(0, [5, 5])], [(0, [3])], []]), png])

    assert "'wall': 2 pixel(s) use index 5, which is transparent" in window.status_message


def _sheet_into_truecolour(window, tmp_path, dialogs, monkeypatch):
    document = _truecolour_target(window)
    dialogs.answers["Import Sprite Sheet"] = _lump(
        tmp_path, "walk.lmp", columns=[[(0, [1, 2])], [(0, [3, 4])]], width=2
    )
    sliced = []
    monkeypatch.setattr(
        window, "_slice_with_dialog", lambda source, *_: sliced.append(source)
    )
    return document, sliced


def test_a_lump_sheet_into_truecolour_is_sliced_in_the_chosen_colours(
    window, tmp_path, dialogs, boxes, monkeypatch
):
    document, sliced = _sheet_into_truecolour(window, tmp_path, dialogs, monkeypatch)
    game = _palette(transparent_at=0)
    dialogs.answers["Palette"] = _palette_file(tmp_path, game)

    window.import_sprite_sheet()

    assert dialogs.titles == ["Import Sprite Sheet", "Palette for walk.lmp"]
    assert sliced[0].palette.entries[1].tolist() == game.entries[1].tolist()


def test_a_lump_sheet_into_truecolour_with_no_palette_imports_nothing(
    window, tmp_path, dialogs, boxes, monkeypatch
):
    document, sliced = _sheet_into_truecolour(window, tmp_path, dialogs, monkeypatch)

    window.import_sprite_sheet()

    assert sliced == [] and len(document.layers) == 1
    assert window.status_message == "Skipped walk.lmp: no palette attached"


def test_a_lump_beside_an_off_palette_png_takes_the_pre_conversion_colours(
    window, tmp_path, dialogs, boxes, monkeypatch
):
    palette = _palette()
    document = _indexed_target(window, palette)
    png = tmp_path / "odd.png"
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, :] = (250, 3, 250, 255)
    png_doc.save(
        Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="P")]),
        png,
    )
    monkeypatch.setattr(
        main_window.MainWindow, "_offer_truecolour_paste", lambda self, refusal: True
    )

    window._import_paths([_lump(tmp_path), png])

    assert document.kind is PixelKind.RGBA8
    imported = _region(document.layers[1])
    assert imported[0, 0].tolist() == palette.entries[1].tolist()
    assert imported[1, 0].tolist() == palette.entries[2].tolist()
    assert imported[1, 1, 3] == 0
    assert dialogs.titles == []
    document.validate()


def test_a_lump_sprite_sheet_into_an_indexed_image_lands_its_cells_by_index(
    window, tmp_path, dialogs, boxes, no_offer, monkeypatch
):
    document = _indexed_target(window)
    sheet = _lump(
        tmp_path,
        "walk.lmp",
        columns=[[(0, [1, 2])], [(0, [3, 4])], [(0, [6])], [(0, [7, 8])]],
        width=4,
    )
    dialogs.answers["Import Sprite Sheet"] = sheet

    def answer(self):
        self.cell_w.setValue(2)
        self.cell_h.setValue(2)
        return SheetSliceDialog.Accepted

    monkeypatch.setattr(SheetSliceDialog, "exec_", answer)

    window.import_sprite_sheet()

    assert dialogs.titles == ["Import Sprite Sheet"]
    cells = [_region(layer, 2, 2).tolist() for layer in document.layers[1:]]
    assert cells == [[[1, 3], [2, 4]], [[6, 7], [5, 8]]]


def test_an_index_past_the_images_palette_imports_nothing(
    window, tmp_path, dialogs, boxes
):
    document = _indexed_target(window, _palette(16))

    window._import_paths([_lump(tmp_path, columns=[[(0, [1, 200])], [(0, [3])], []])])

    assert window.status_message.startswith("Cannot import: 'wall' uses palette index 200")
    assert len(document.layers) == 1
    assert not document.history.can_undo
    assert boxes == []


def test_an_index_refusal_outranks_an_earlier_sources_truecolour_offer(
    window, tmp_path, dialogs, boxes, no_offer
):
    """Converting would not give index 200 a colour, so an off-palette PNG
    ahead of the lump must not get to offer it."""
    document = _indexed_target(window, _palette(16))
    png = tmp_path / "odd.png"
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, :] = (250, 3, 250, 255)
    png_doc.save(
        Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="P")]),
        png,
    )

    window._import_paths([png, _lump(tmp_path, columns=[[(0, [1, 200])], [(0, [3])], []])])

    assert window.status_message.startswith("Cannot import: 'wall' uses palette index 200")
    assert document.kind is PixelKind.INDEX8 and len(document.layers) == 1
