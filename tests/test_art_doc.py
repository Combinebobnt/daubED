"""The Document <- Build Engine tile file bridge: one tile per open, chosen by
its global number, the face-sprite anchor as offsets, MIPTEX's palette seam,
and the window's tile prompt.

Pixels avoid index 255 except where a test is about it, and one tile holds
index 0, so a fully opaque ramp or a transparent entry at 0 cannot pass by
accident.
"""

from __future__ import annotations

import pytest

from daubed.core.geometry import Point, Size
from daubed.core.layer import PixelKind
from daubed.io import art_doc, formats
from daubed.io.art_codec import ArtError
from tests.art_fixtures import build_art, picanm, solid

NON_SQUARE = [[1, 2, 3, 4], [5, 6, 7, 8]]


def _write(tmp_path, data, name="TILES000.ART"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _three_tiles(start: int = 0) -> bytes:
    """Tile `start` is empty; `start + 1` and `start + 2` have pixels."""
    return build_art(
        [(0, 4, 0), (NON_SQUARE, 0), ([[0, 9], [9, 0]], 0)], start=start
    )


def test_a_tile_loads_as_one_indexed_layer_of_its_rows(tmp_path):
    doc = art_doc.load(_write(tmp_path, build_art([(NON_SQUARE, 0)])))
    assert doc.kind is PixelKind.INDEX8
    assert doc.size == Size(4, 2)
    (layer,) = doc.layers
    assert layer.pixels.tolist() == NON_SQUARE
    assert doc.warnings == []


def test_offsets_are_the_face_sprite_anchor(tmp_path):
    data = build_art([(solid(7, 3, 1), picanm(xoff=-2, yoff=3))])
    doc = art_doc.load(_write(tmp_path, data))
    assert doc.offsets == Point(1, 6)


def test_zero_offsets_still_carry_the_bottom_centre_anchor(tmp_path):
    doc = art_doc.load(_write(tmp_path, build_art([(solid(5, 4, 1), 0)])))
    assert doc.offsets == Point(2, 4)


def test_tile_names_a_global_number_and_the_layer_carries_it(tmp_path):
    path = _write(tmp_path, build_art([(solid(1, 1, 1), 0), (solid(2, 1, 2), 0)], start=256))
    doc = art_doc.load(path, tile=257)
    assert doc.size == Size(2, 1)
    assert doc.layers[0].name == "TILES000 tile 257"
    with pytest.raises(ArtError, match="tile 1 is not in this file"):
        art_doc.load(path, tile=1)


def test_no_tile_opens_the_first_with_pixels_and_says_so_once(tmp_path):
    doc = art_doc.load(_write(tmp_path, _three_tiles()))
    assert doc.layers[0].pixels.tolist() == NON_SQUARE
    assert doc.layers[0].name == "TILES000 tile 1"
    assert doc.warnings == [
        "Opened tile 1, the first of 2 tiles in this file; File > Open asks which one."
    ]


def test_an_empty_or_missing_tile_is_refused_by_its_own_wording(tmp_path):
    path = _write(tmp_path, build_art([(solid(1, 1, 1), 0), (solid(1, 1, 2), 0), (0, 5, 0)]))
    with pytest.raises(ArtError, match=r"tile 2 is empty \(0x5\)"):
        art_doc.load(path, tile=2)
    with pytest.raises(ArtError, match="tile 7 is not in this file"):
        art_doc.load(path, tile=7)


def test_a_file_with_no_tiles_with_pixels_is_refused(tmp_path):
    with pytest.raises(ArtError, match="no tiles with pixels"):
        art_doc.load(_write(tmp_path, build_art([(0, 3, 0), (2, 0, 0)])))


def test_index_0_stays_opaque_and_entry_255_is_see_through(tmp_path):
    doc = art_doc.load(_write(tmp_path, _three_tiles()), tile=2)
    assert doc.layers[0].pixels[0, 0] == 0
    assert doc.palette.alphas[0] == 255
    assert doc.palette.transparent_indices == (255,)


def test_art_is_registered_read_only_and_not_layered_or_animated():
    assert formats.codec_for("a.art") is art_doc
    assert not formats.keeps_layers("a.art")
    assert not formats.is_animated("a.art")


# Through the window.


def _palette_dat(tmp_path):
    path = tmp_path / "PALETTE.DAT"
    path.write_bytes(bytes((i * 5) % 64 for i in range(768)) + b"\x20\x00")
    return path


def _expected_rgb(dat) -> bytes:
    return bytes((v << 2) | (v >> 4) for v in dat.read_bytes()[:768])


def _through_the_window(monkeypatch, palette_answer: str = ""):
    from PyQt5.QtWidgets import QMessageBox

    from daubed.ui import main_window

    boxes = []
    monkeypatch.setattr(
        main_window.QFileDialog, "getOpenFileName", lambda *a, **k: (palette_answer, "")
    )
    for name in ("question", "critical", "warning", "information"):
        monkeypatch.setattr(
            QMessageBox, name, staticmethod(lambda _p, t, *a, **k: boxes.append(t))
        )
    return boxes


def test_the_picker_chooses_the_tile_and_an_attached_palette_keeps_255_clear(
    window, tmp_path, monkeypatch, art_tile_prompt
):
    path = _write(tmp_path, _three_tiles())
    dat = _palette_dat(tmp_path)
    boxes = _through_the_window(monkeypatch, str(dat))
    art_tile_prompt.answer = 2

    assert window.load_path(path) is True

    (asked,) = art_tile_prompt.asked
    assert asked[0] == path
    assert [t.number for t in asked[1].nonempty()] == [1, 2]
    document = window.document
    assert boxes == []
    assert document.layers[0].name == "TILES000 tile 2"
    assert document.warnings == []
    assert document.palette.entries[:, :3].tobytes() == _expected_rgb(dat)
    assert document.palette.transparent_indices == (255,)


def test_a_cancelled_picker_skips_the_open_quietly(window, tmp_path, monkeypatch, art_tile_prompt):
    boxes = _through_the_window(monkeypatch)
    assert window.load_path(_write(tmp_path, _three_tiles())) is False
    assert len(art_tile_prompt.asked) == 1
    assert boxes == []
    assert len(window._docset) == 0


def test_a_file_with_one_tile_with_pixels_opens_without_asking_or_warning(
    window, tmp_path, monkeypatch, art_tile_prompt
):
    _through_the_window(monkeypatch)
    path = _write(tmp_path, build_art([(0, 2, 0), (NON_SQUARE, 0)]))
    assert window.load_path(path) is True
    assert art_tile_prompt.asked == []
    assert window.document.warnings == []
    assert window.document.layers[0].name == "TILES000 tile 1"


def test_a_prompt_free_open_takes_the_default_without_asking(window, tmp_path, art_tile_prompt):
    path = _write(tmp_path, _three_tiles())
    assert window._load_options_for(path, ask=False) == {}
    assert art_tile_prompt.asked == []


def test_a_truncated_file_reaches_the_ordinary_failure_report(window, tmp_path, monkeypatch):
    data = _three_tiles()[:-3]
    boxes = _through_the_window(monkeypatch)
    assert window.load_path(_write(tmp_path, data)) is False
    assert boxes == ["Could not open file"]


def test_a_cancelled_attach_leaves_the_tile_indexed_even_opening_as_truecolour(
    window, tmp_path, monkeypatch, art_tile_prompt
):
    monkeypatch.setattr(type(window), "open_indexed_as_truecolour", property(lambda _s: True))
    assert window.open_indexed_as_truecolour is True
    _through_the_window(monkeypatch, "")
    art_tile_prompt.answer = 1

    assert window.load_path(_write(tmp_path, _three_tiles())) is True

    assert window.document.kind is PixelKind.INDEX8


def test_reopening_an_open_tile_file_asks_again_with_reopen_on(
    window, tmp_path, monkeypatch, art_tile_prompt
):
    monkeypatch.setattr(type(window), "reopen_activates_existing", property(lambda _s: True))
    _through_the_window(monkeypatch)
    path = _write(tmp_path, _three_tiles())
    art_tile_prompt.answer = 1
    assert window.load_path(path) is True

    art_tile_prompt.answer = 2
    assert window.load_path(path) is True

    assert len(art_tile_prompt.asked) == 2
    assert len(window._docset) == 2
    assert window.document.layers[0].name == "TILES000 tile 2"


def test_reopening_switches_when_nothing_would_be_asked(
    window, tmp_path, monkeypatch, art_tile_prompt
):
    monkeypatch.setattr(type(window), "reopen_activates_existing", property(lambda _s: True))
    _through_the_window(monkeypatch)
    single = _write(tmp_path, build_art([(NON_SQUARE, 0)]), name="ONE.ART")
    multi = _write(tmp_path, _three_tiles())
    art_tile_prompt.answer = 1
    assert window.load_path(single) is True
    assert window.load_path(multi) is True

    assert window.load_path(single) is True
    assert window.load_path(multi, ask_options=False) is True

    assert len(window._docset) == 2
    assert len(art_tile_prompt.asked) == 1


def test_import_from_file_keeps_the_tile_number_in_the_layer_name(
    window, tmp_path, monkeypatch, art_tile_prompt
):
    _through_the_window(monkeypatch)
    art_tile_prompt.answer = 1
    window.load_path(_write(tmp_path, _three_tiles(), name="host.art"))
    sources = []
    monkeypatch.setattr(
        window, "_import_sources", lambda batch, *_a, **_k: sources.extend(batch)
    )
    art_tile_prompt.answer = 12
    path = _write(tmp_path, build_art([(solid(1, 1, 1), 0), (solid(2, 2, 3), 0)], start=11))

    window._import_paths([path])

    assert [s.layers[0].name for s in sources] == ["TILES000 tile 12"]
