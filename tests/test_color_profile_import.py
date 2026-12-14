"""Import Layers and Import Sprite Sheet against a source's colour profile.

An import compares the source's tag with the destination's. The same space
(both sRGB or untagged, or the same profile) says and does nothing. Otherwise,
under the Convert preference, a truecolour source with a convertible tag is
converted to sRGB before it is planned, into a destination that reads as
sRGB; everything else lands as stored with a note saying so.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import color_profile as cp
from daubed.core import importing, sheet
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import daub_doc, formats, png_doc
from daubed.ui import main_window
from daubed.ui.main_window import MainWindow
from tests.doom_fixtures import build_picture
from tests.test_color_profile_open import (
    COLOURS,
    P3_ICC,
    SRGB_ICC,
    iccp,
    indexed_png,
    settings,  # noqa: F401 (a fixture)
    truecolour_png,
    window,  # noqa: F401 (a fixture)
)

P3 = cp.ColorProfile(icc=P3_ICC)
#: The same space in other bytes: another creation date in the ICC header, as
#: two applications' copies of Display P3 differ.
P3_REDATED = cp.ColorProfile(icc=P3_ICC[:24] + bytes([7, 230]) + P3_ICC[26:])
STORED = np.dstack(
    [np.repeat(COLOURS[:, None, :], 4, axis=1), np.full((4, 4), 255, np.uint8)]
)
CONVERTED = cp.to_srgb(STORED, P3)
CONVERTED_NOTE = cp.IMPORT_CONVERTED_NOTE.format(description="Display P3")
KEPT_NOTE = cp.IMPORT_KEPT_NOTE.format(source="Display P3", target="sRGB")
KEPT_INTO_P3 = cp.IMPORT_KEPT_NOTE.format(source="sRGB", target="Display P3")
P3_WARNING = cp.TAGGED_WARNING.format(description="Display P3")
SAID = (CONVERTED_NOTE, KEPT_NOTE, KEPT_INTO_P3, cp.IMPORT_UNREADABLE_NOTE, P3_WARNING)


@pytest.fixture
def no_offer(monkeypatch):
    def refuse(self, refusal):
        raise AssertionError(f"truecolour offer raised: {refusal}")

    monkeypatch.setattr(MainWindow, "_offer_truecolour_paste", refuse)


def _rgba_target(window, profile=None, size=Size(4, 4)) -> Document:
    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    pixels[:, :] = (40, 50, 60, 255)
    document = Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Base")],
        color_profile=profile,
    )
    window._adopt_document(document, None, append=True)
    return document


def _indexed_target(window, palette, profile=None, size=Size(4, 4)) -> Document:
    document = Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((size.h, size.w), np.uint8), name="Base")],
        palette=palette,
        color_profile=profile,
    )
    window._adopt_document(document, None, append=True)
    return document


def _palette(colours, transparent_at=5, count=8) -> Palette:
    entries = np.zeros((count, 4), dtype=np.uint8)
    entries[:, 3] = 255
    slots = [i for i in range(count) if i != transparent_at]
    for slot, colour in zip(slots, colours):
        entries[slot, :3] = colour
    entries[transparent_at] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=count)


def _said(window) -> list[str]:
    return [note for note in SAID if note in window.status_message]


# ---------------------------------------------------------------- the decision


def _doc(kind=PixelKind.RGBA8, profile=None) -> Document:
    if kind is PixelKind.RGBA8:
        return Document(
            size=Size(4, 4),
            kind=kind,
            layers=[Layer(pixels=STORED.copy(), name="L")],
            color_profile=profile,
        )
    return Document(
        size=Size(4, 4),
        kind=kind,
        layers=[Layer(pixels=np.zeros((4, 4), np.uint8), name="L")],
        palette=_palette(COLOURS),
        color_profile=profile,
    )


SRGB_ICC_TAG = cp.ColorProfile(icc=SRGB_ICC)
UNREADABLE = cp.ColorProfile(iccp_payload=b"x\x00\x00garbage")
GAMMA_18 = cp.ColorProfile(gamma=55556)
RGB, IDX = PixelKind.RGBA8, PixelKind.INDEX8

DECISIONS = [
    # (source kind, source tag, target kind, target tag, convert, by_index) -> (convert, note)
    ((RGB, None, RGB, None, True, False), (False, None)),
    ((RGB, SRGB_ICC_TAG, RGB, None, True, False), (False, None)),
    ((RGB, P3, RGB, P3, True, False), (False, None)),
    ((RGB, P3, RGB, P3_REDATED, True, False), (False, None)),
    ((RGB, P3_REDATED, RGB, None, True, False), (True, CONVERTED_NOTE)),
    ((RGB, P3, RGB, None, False, False), (False, KEPT_NOTE)),
    ((RGB, P3, RGB, None, True, False), (True, CONVERTED_NOTE)),
    ((RGB, P3, RGB, SRGB_ICC_TAG, True, False), (True, CONVERTED_NOTE)),
    ((RGB, P3, IDX, None, True, False), (True, CONVERTED_NOTE)),
    ((IDX, P3, RGB, None, True, False), (False, KEPT_NOTE)),
    ((IDX, P3, IDX, None, True, False), (False, KEPT_NOTE)),
    ((RGB, None, RGB, P3, True, False), (False, KEPT_INTO_P3)),
    ((RGB, GAMMA_18, RGB, None, True, False),
     (False, cp.IMPORT_KEPT_NOTE.format(source="gamma 1.8", target="sRGB"))),
    ((RGB, UNREADABLE, RGB, None, True, False), (False, cp.IMPORT_UNREADABLE_NOTE)),
    ((RGB, UNREADABLE, RGB, None, False, False), (False, cp.IMPORT_UNREADABLE_NOTE)),
    ((IDX, None, IDX, P3, True, True), (False, None)),
    ((IDX, P3, IDX, None, True, True), (False, None)),
]


def test_profile_on_import_decision_table():
    failures = []
    for (skind, stag, tkind, ttag, convert, by_index), expected in DECISIONS:
        got = importing.profile_on_import(
            _doc(skind, stag), _doc(tkind, ttag), convert=convert, by_index=by_index
        )
        if (got.convert, got.note) != expected:
            failures.append(((skind, stag, tkind, ttag, convert, by_index), got))
    assert failures == []


# ---------------------------------------------------------------- Import Layers


def test_keep_imports_a_p3_file_as_stored_and_says_so(window, tmp_path):
    document = _rgba_target(window)
    window._import_paths([truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC)))])

    assert np.array_equal(document.layers[1].pixels, STORED)
    assert _said(window) == [KEPT_NOTE]


def test_convert_converts_a_p3_file_in_one_undoable_item(window, tmp_path):
    document = _rgba_target(window)
    assert not np.array_equal(CONVERTED, STORED)
    window.set_open_tagged_profile("convert")

    window._import_paths([truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC)))])

    layer = document.layers[1]
    assert np.array_equal(layer.pixels, CONVERTED)
    assert layer.name == "p3"
    assert document.color_profile is None
    assert _said(window) == [CONVERTED_NOTE]
    assert [item.description for item in document.history.undo_items()] == ["Import Layers"]
    window.undo()
    assert len(document.layers) == 1


def test_convert_runs_before_an_indexed_destination_matches_colours(
    window, tmp_path, no_offer
):
    palette = _palette([tuple(c) for c in CONVERTED[:, 0, :3]])
    document = _indexed_target(window, palette)
    window.set_open_tagged_profile("convert")

    window._import_paths([truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC)))])

    assert document.kind is PixelKind.INDEX8
    landed = palette.entries[document.layers[1].pixels]
    assert np.array_equal(landed, CONVERTED)
    assert _said(window) == [CONVERTED_NOTE]


def test_convert_never_converts_an_indexed_source(window, tmp_path):
    document = _rgba_target(window)
    window.set_open_tagged_profile("convert")
    path = indexed_png(tmp_path / "p3-indexed.png", ("iCCP", iccp(P3_ICC)))
    stored = png_doc.load(path)

    window._import_paths([path])

    expected = stored.palette.entries[stored.layers[0].pixels]
    assert np.array_equal(document.layers[1].pixels, expected)
    assert _said(window) == [KEPT_NOTE]


def test_convert_converts_a_daub_source_keeping_its_layer_settings(window, tmp_path):
    source = Document(
        size=Size(4, 4),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=STORED.copy(), name="under"),
            Layer(pixels=STORED.copy(), name="over", opacity=0.5,
                  blend_mode=BlendMode.MULTIPLY),
        ],
        color_profile=P3,
    )
    path = tmp_path / "p3.daub"
    daub_doc.save(source, path)
    document = _rgba_target(window)
    window.set_open_tagged_profile("convert")

    window._import_paths([path])

    under, over = document.layers[1:]
    assert (under.name, over.name) == ("under", "over")
    assert over.opacity == 0.5 and over.blend_mode is BlendMode.MULTIPLY
    assert np.array_equal(under.pixels, CONVERTED)
    assert np.array_equal(over.pixels, CONVERTED)
    assert _said(window) == [CONVERTED_NOTE]


def test_p3_into_p3_is_silent_and_untagged_into_p3_says_so(window, tmp_path):
    document = _rgba_target(window, profile=P3)
    window.set_open_tagged_profile("convert")

    window._import_paths([truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC)))])
    assert np.array_equal(document.layers[1].pixels, STORED)
    assert _said(window) == []

    window._import_paths([truecolour_png(tmp_path / "plain.png")])
    assert np.array_equal(document.layers[2].pixels, STORED)
    assert _said(window) == [KEPT_INTO_P3]


@pytest.mark.parametrize("mode", ["keep", "convert"])
@pytest.mark.parametrize(
    "chunks",
    [(), (("iCCP", iccp(SRGB_ICC, b"sRGB")),), (("sRGB", b"\x00"),)],
    ids=["untagged", "srgb-icc", "srgb-chunk"],
)
def test_the_common_case_stays_silent(window, tmp_path, mode, chunks):
    document = _rgba_target(window)
    window.set_open_tagged_profile(mode)

    window._import_paths([truecolour_png(tmp_path / "plain.png", *chunks)])

    assert np.array_equal(document.layers[1].pixels, STORED)
    assert _said(window) == []


@pytest.mark.parametrize("mode", ["keep", "convert"])
def test_an_unreadable_profile_imports_as_stored(window, tmp_path, mode):
    document = _rgba_target(window)
    window.set_open_tagged_profile(mode)
    bad = b"Broken\x00\x00not zlib at all"

    window._import_paths([truecolour_png(tmp_path / "bad.png", ("iCCP", bad))])

    assert np.array_equal(document.layers[1].pixels, STORED)
    assert _said(window) == [cp.IMPORT_UNREADABLE_NOTE]
    assert cp.UNREADABLE_WARNING not in window.status_message


def test_a_batch_is_one_item_and_says_the_note_once(window, tmp_path):
    document = _rgba_target(window)
    window.set_open_tagged_profile("convert")
    paths = [
        truecolour_png(tmp_path / "a.png", ("iCCP", iccp(P3_ICC))),
        truecolour_png(tmp_path / "b.png"),
        truecolour_png(tmp_path / "c.png", ("iCCP", iccp(P3_ICC))),
    ]

    window._import_paths(paths)

    assert [item.description for item in document.history.undo_items()] == ["Import Layers"]
    assert window.status_message.count(CONVERTED_NOTE) == 1
    assert np.array_equal(document.layers[1].pixels, CONVERTED)
    assert np.array_equal(document.layers[2].pixels, STORED)
    assert np.array_equal(document.layers[3].pixels, CONVERTED)


def test_a_lump_by_index_into_a_p3_indexed_image_says_nothing(window, tmp_path):
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[:, 0] = np.arange(256)
    entries[5] = (0, 0, 0, 0)
    document = _indexed_target(
        window, Palette(entries=entries, trns_length=256), profile=P3
    )
    lump = tmp_path / "wall.lmp"
    lump.write_bytes(build_picture(2, 2, 0, 0, [[(0, [1, 2])], [(0, [3, 4])]]))

    window._import_paths([lump])

    assert window.status_message.startswith("Imported by palette index")
    assert _said(window) == []
    assert document.layers[1].pixels[:2, :2].tolist() == [[1, 3], [2, 4]]


# ---------------------------------------------------------- Import Sprite Sheet


@pytest.fixture
def sheet_import(window, monkeypatch):
    """Import Sprite Sheet on `path`, sliced into 2x2 cells with no dialog."""

    def run(path):
        monkeypatch.setattr(
            main_window.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), "")
        )
        monkeypatch.setattr(
            window,
            "_slice_with_dialog",
            lambda source, _title, name: sheet.slice_sheet(
                source, sheet.SheetGrid(cell=Size(2, 2)), name=name
            ),
        )
        window.import_sprite_sheet()

    return run


@pytest.mark.parametrize("mode", ["keep", "convert"])
def test_a_p3_sheet_follows_the_setting(window, tmp_path, sheet_import, mode):
    document = _rgba_target(window)
    window.set_open_tagged_profile(mode)

    sheet_import(truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC))))

    expected = CONVERTED if mode == "convert" else STORED
    assert len(document.layers) == 5
    assert np.array_equal(document.layers[1].pixels[:2, :2], expected[:2, :2])
    assert _said(window) == [CONVERTED_NOTE if mode == "convert" else KEPT_NOTE]


def test_a_sheet_shows_its_other_load_warnings(window, tmp_path, sheet_import, monkeypatch):
    _rgba_target(window)
    real = formats.load_any

    def load_any(path, **options):
        document = real(path, **options)
        document.warnings.append("a loader warning")
        return document

    monkeypatch.setattr(formats, "load_any", load_any)
    sheet_import(truecolour_png(tmp_path / "plain.png"))

    assert "a loader warning" in window.status_message
