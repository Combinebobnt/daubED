"""The Document <-> ICO bridge: what a load makes of each payload shape, what a
save writes, and the contract the dispatch layer relies on. Cursor saves are
in `test_cur_doc.py`.

Fixtures are hand-built (`tests/ico_fixtures.py`, `tests/png_fixtures.py`).
Pillow appears only as an outside oracle on the bare-DIB path, where it and this
codec share no code; on the PNG-payload path both sides would run the same zlib
and chunk reader, so it proves nothing there and is not used.
"""

from __future__ import annotations

import io
import os
import struct

import ico_fixtures as fx
import numpy as np
import png_fixtures as pfx
import pytest

from daubed.core.document import Document, SourceInfo, choose_color_type, save_flatten
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import cur_doc, formats, ico_codec, ico_doc
from daubed.io.ico_codec import (
    IcoError,
    decode_dib,
    parse_directory,
    peek_directory,
    read_container,
)
from daubed.io.refusal import SaveRefusal
from tests import timing_fixtures as tf
from tests.save_prompts import listed_losses, save_prompt_texts

RED, GREEN, BLUE, WHITE, GREY = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 255),
    (90, 90, 90),
)


def load_bytes(data: bytes):
    return ico_doc.document_from_bytes(data)


def rgba_of(doc) -> np.ndarray:
    """The document's pixels as RGBA, resolving an indexed one through its palette."""
    pixels = doc.layers[0].pixels
    if doc.kind is PixelKind.INDEX8:
        return doc.palette.lut_straight[pixels]
    return pixels


def pillow_rgba(data: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return np.array(im.convert("RGBA"))


# ----------------------------------------------------------------------
# Indexed: per-index versus per-pixel transparency
# ----------------------------------------------------------------------

PALETTE4 = [RED, GREEN, BLUE, WHITE, GREY]


def disjoint_icon():
    # Index 3 is transparent wherever it appears and nowhere else is it opaque.
    rows = [[0, 3, 1], [3, 2, 0], [1, 1, 3]]
    mask = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    return fx.single(rows, 4, palette=PALETTE4, mask=mask)


def overlapping_icon():
    # Index 0 is transparent at (0,0) and opaque at (0,1): no palette can say it.
    rows = [[0, 0, 1]]
    mask = [[1, 0, 0]]
    return fx.single(rows, 4, palette=PALETTE4, mask=mask)


def test_a_disjoint_mask_stays_indexed_and_marks_exactly_the_transparent_index():
    doc = load_bytes(disjoint_icon())
    assert doc.kind is PixelKind.INDEX8
    assert doc.save_bit_depth == 4
    assert (doc.palette.alphas[:5] == [255, 255, 255, 0, 255]).all()
    assert doc.layers[0].pixels.tolist() == [[0, 3, 1], [3, 2, 0], [1, 1, 3]]


def test_an_overlapping_mask_widens_to_truecolour_and_says_so():
    doc = load_bytes(overlapping_icon())
    assert doc.kind is PixelKind.RGBA8
    assert doc.warnings[-1] == ico_doc.WIDENED_WARNING
    assert doc.layers[0].pixels.tolist() == [
        [list(RED) + [0], list(RED) + [255], list(GREEN) + [255]]
    ]


def test_an_indexed_icon_with_no_transparent_pixel_keeps_a_plain_palette():
    doc = load_bytes(fx.single([[0, 1]], 8, palette=[RED, GREEN]))
    assert doc.kind is PixelKind.INDEX8
    assert (doc.palette.alphas == 255).all()


def test_a_sixteen_colour_icon_exports_to_png_at_four_bits_not_eight():
    doc = load_bytes(disjoint_icon())
    assert doc.save_bit_depth == 4


# ----------------------------------------------------------------------
# Truecolour
# ----------------------------------------------------------------------


def test_a_twenty_four_bit_icon_takes_its_alpha_from_the_mask():
    rows = [[RED, GREEN], [BLUE, WHITE]]
    doc = load_bytes(fx.single(rows, 24, mask=[[0, 1], [1, 0]]))
    assert doc.kind is PixelKind.RGBA8
    assert doc.layers[0].pixels[..., 3].tolist() == [[255, 0], [0, 255]]
    assert doc.layers[0].pixels[0, 1, :3].tolist() == list(GREEN)  # colour kept under it


def test_a_thirty_two_bit_icon_with_real_alpha_ignores_a_junk_mask():
    """Applying the mask over a good alpha channel is the classic decoder bug:
    real 32bpp icons routinely ship a mask marking everything transparent."""
    rows = [[RED + (200,), GREEN + (0,)]]
    doc = load_bytes(fx.single(rows, 32, mask=[[1, 1]]))
    assert doc.layers[0].pixels[0, :, 3].tolist() == [200, 0]


def test_a_thirty_two_bit_icon_with_all_zero_alpha_uses_its_mask_instead():
    rows = [[RED + (0,), GREEN + (0,), BLUE + (0,)]]
    doc = load_bytes(fx.single(rows, 32, mask=[[0, 1, 0]]))
    assert doc.layers[0].pixels[0, :, 3].tolist() == [255, 0, 255]
    assert doc.warnings == []


@pytest.mark.parametrize(
    "data",
    [
        fx.single([[RED, GREEN, BLUE]] * 2, 24, mask=[[0, 1, 0], [1, 0, 0]]),
        fx.single([[RED + (128,), GREEN + (255,)]], 32, mask=[[1, 0]]),
        disjoint_icon(),
        overlapping_icon(),
        fx.single(
            [[(x * 3 + y) % 16 for x in range(9)] for y in range(3)],
            4,
            palette=[(i * 16, 255 - i * 16, i * 8) for i in range(16)],
            mask=[[(x + y) % 2 for x in range(9)] for y in range(3)],
        ),
    ],
    ids=["24bpp", "32bpp-alpha", "4bpp-disjoint", "4bpp-overlap", "4bpp-w9"],
)
def test_pillow_as_an_outside_oracle_agrees_on_the_dib_path(data):
    """Not run on the all-zero-alpha 32bpp shape: Pillow reads that alpha
    literally, so the whole icon vanishes, where this codec falls back to the
    AND mask. That difference is deliberate and pinned by its own test above."""
    ours = rgba_of(load_bytes(data)).astype(int)
    theirs = pillow_rgba(data).astype(int)
    opaque = theirs[..., 3] > 0
    assert (ours[..., 3] == 0).tolist() == (theirs[..., 3] == 0).tolist()
    assert (ours[opaque] == theirs[opaque]).all()


# ----------------------------------------------------------------------
# PNG payloads
# ----------------------------------------------------------------------


def png_indexed():
    pixels = np.array([[0, 1], [2, 0]], dtype=np.uint8)
    palette = bytes(RED + GREEN + BLUE)
    return pfx.build_png(2, 2, 8, 3, pixels, palette=palette, trns=bytes([0]))


def png_rgba():
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[..., 0] = 200
    pixels[..., 3] = 255
    return pfx.build_png(2, 2, 8, 6, pixels)


def test_a_png_payload_keeps_its_indices_and_trns_and_carries_no_source():
    file = fx.container([fx.entry_spec(png_indexed(), 2, 2, bits=32)])
    doc = load_bytes(file)
    assert doc.kind is PixelKind.INDEX8
    assert doc.layers[0].pixels.tolist() == [[0, 1], [2, 0]]
    assert doc.palette.alphas[0] == 0
    assert doc.source is None


def test_a_png_payload_and_a_dib_payload_export_alike_because_neither_pins_a_type():
    png = load_bytes(fx.container([fx.entry_spec(png_rgba(), 2, 2)]))
    assert png.source is None
    assert choose_color_type(png, save_flatten(png)) == 2  # opaque, so RGB


def test_a_png_payload_in_a_cursor_takes_its_hotspot():
    file = fx.container([fx.entry_spec(png_rgba(), 2, 2, hotspot=(1, 1))], cursor=True)
    assert load_bytes(file).offsets == Point(1, 1)


# ----------------------------------------------------------------------
# Cursors, provenance, warnings
# ----------------------------------------------------------------------


def test_a_cursor_hotspot_lands_in_the_documents_offsets():
    doc = load_bytes(fx.single([[RED + (255,)] * 3] * 2, 32, cursor=True, hotspot=(2, 1)))
    assert doc.offsets == Point(2, 1)


def test_an_icon_has_no_offsets():
    assert load_bytes(fx.single([[RED + (255,)]], 32)).offsets is None


def test_a_type_two_file_stored_under_an_ico_name_is_still_a_cursor(tmp_path):
    path = tmp_path / "pointer.ico"
    path.write_bytes(fx.single([[RED + (255,)]] * 2, 32, cursor=True, hotspot=(0, 1)))
    assert ico_doc.load(path).offsets == Point(0, 1)


def test_a_cursor_opened_in_the_window_puts_its_hotspot_in_the_offsets_editor(
    window, tmp_path
):
    path = tmp_path / "pointer.cur"
    path.write_bytes(fx.single([[RED + (255,)] * 3] * 2, 32, cursor=True, hotspot=(2, 1)))

    assert window.load_path(path, report_errors=False) is True
    window.show_offsets_editor()
    editor = window._offsets_dialog
    try:
        assert editor.has_offset.isChecked()
        assert (editor.x_box.value(), editor.y_box.value()) == (2, 1)
    finally:
        editor.close()


def test_a_small_indexed_icon_opened_in_the_window_stays_indexed(window, tmp_path):
    """A 16x16 4-bit icon whose mask agrees with one palette index."""
    rows = [[3 if (x * y) % 5 == 0 else (x + y) % 3 for x in range(16)] for y in range(16)]
    mask = [[1 if value == 3 else 0 for value in row] for row in rows]
    path = tmp_path / "favicon.ico"
    path.write_bytes(fx.single(rows, 4, palette=PALETTE4, mask=mask))
    assert window.open_indexed_as_truecolour is False

    assert window.load_path(path, report_errors=False) is True

    document = window.document
    assert document.kind is PixelKind.INDEX8
    assert document.palette.transparent_indices == (3,)
    assert np.array_equal(document.layers[0].pixels, np.array(rows, dtype=np.uint8))


def test_a_dib_document_carries_no_source_and_an_opaque_one_exports_to_png_as_rgb():
    """`source=None` for the reason DDS sets out: pinning 32bpp to PNG colour
    type 6 would make every later export carry alpha the picture does not have."""
    doc = load_bytes(fx.single([[RED + (255,), GREEN + (255,)]], 32))
    assert doc.source is None
    assert choose_color_type(doc, save_flatten(doc)) == 2


def _multi_size_overlapping():
    small = fx.dib([[0]], 4, palette=PALETTE4)
    # Index 5 sits past a two-entry table, so the codec has a warning of its own
    # too and the order of all three is what is asserted.
    big = fx.dib([[0, 0, 5]], 4, palette=[RED, GREEN], clr_used=2, mask=[[1, 0, 0]])
    return fx.container([fx.entry_spec(small, 1, 1, bits=4), fx.entry_spec(big, 3, 1, bits=4)])


def test_dropped_sizes_are_said_first_and_the_widening_last():
    """`_report_warnings` shows `warnings[-1]` only, and the widening is the
    one that changed the document the user is now editing."""
    doc = load_bytes(_multi_size_overlapping())
    assert "1x1" in doc.warnings[0]
    assert "colour table" in doc.warnings[1]
    assert doc.warnings[-1] == ico_doc.WIDENED_WARNING


def test_the_largest_size_is_the_one_opened_and_the_file_is_not_the_first_entry():
    doc = load_bytes(_multi_size_overlapping())
    assert (doc.size.w, doc.size.h) == (3, 1)


def test_a_multi_size_icon_opened_in_the_window_names_the_sizes_it_left_out(
    window, tmp_path
):
    """No widening here, so the sizes warning is the last one and the one the
    status bar shows."""
    path = tmp_path / "app.ico"
    path.write_bytes(multi_size("dib"))

    assert window.load_path(path, report_errors=False) is True

    assert (window.document.size.w, window.document.size.h) == (2, 2)
    assert "1x1" in window.status_message and "1x2" in window.status_message
    assert window.status_message == window.document.warnings[-1]


# ----------------------------------------------------------------------
# The sizes left out: carried on the document, named by a save, then forgotten
# ----------------------------------------------------------------------


def multi_size(payload: str, *, cursor: bool = False) -> bytes:
    """A 1x1, the 2x2 that opens, and a 1x2, in that directory order."""
    big = png_rgba() if payload == "png" else fx.dib([[RED + (255,)] * 2] * 2, 32)
    return fx.container(
        [
            fx.entry_spec(fx.dib([[0]], 4, palette=PALETTE4), 1, 1, bits=4),
            fx.entry_spec(big, 2, 2, hotspot=(1, 0)),
            fx.entry_spec(fx.dib([[0], [0]], 4, palette=PALETTE4), 1, 2, bits=4),
        ],
        cursor=cursor,
    )


OTHERS = ((1, 1), (1, 2))


def sizes_sentence(noun: str) -> str:
    return ico_doc.OTHER_SIZES_DROPPED.format(sizes="1x1, 1x2", noun=noun)


def target_sentence(noun: str, sizes: str = "1x1, 1x2") -> str:
    return ico_doc.TARGET_SIZES_REMOVED.format(sizes=sizes, noun=noun)


@pytest.mark.parametrize("cursor", [False, True], ids=["ico", "cur"])
@pytest.mark.parametrize("payload", ["dib", "png"])
def test_the_sizes_left_out_are_carried_on_the_document(payload, cursor):
    doc = load_bytes(multi_size(payload, cursor=cursor))
    assert (doc.size.w, doc.size.h) == (2, 2)
    assert doc.other_icon_sizes == OTHERS


def test_a_single_size_file_carries_no_other_sizes():
    assert load_bytes(fx.single([[RED + (255,)]], 32)).other_icon_sizes is None
    assert load_bytes(fx.container([fx.entry_spec(png_rgba(), 2, 2)])).other_icon_sizes is None


@pytest.mark.parametrize("codec, noun", [(ico_doc, "icon"), (cur_doc, "cursor")])
def test_an_icon_or_cursor_save_names_the_sizes_left_out(codec, noun):
    doc = load_bytes(multi_size("dib"))
    assert codec.losses(doc)[0] == sizes_sentence(noun)


def test_a_png_target_says_nothing_about_icon_sizes():
    doc = load_bytes(multi_size("dib"))
    reported = formats.losses_for(doc, "app.png")
    assert not any("sizes" in sentence for sentence in reported)


@pytest.mark.parametrize("ext", [".ico", ".cur"])
def test_a_save_forgets_the_sizes_so_the_next_save_is_quiet(tmp_path, ext):
    """After the write the file on disk holds one size, so Ctrl+S again must
    not name sizes that are already gone."""
    doc = load_bytes(multi_size("dib"))
    target = tmp_path / f"app{ext}"
    formats.save_any(doc, target)
    assert doc.other_icon_sizes is None
    assert formats.losses_for(doc, target) == ()
    assert formats.load_any(target).other_icon_sizes is None


def test_a_png_export_keeps_the_sizes_for_a_later_icon_save(tmp_path):
    doc = load_bytes(multi_size("dib"))
    formats.save_any(doc, tmp_path / "app.png")
    assert doc.other_icon_sizes == OTHERS
    assert ico_doc.losses(doc)[0] == sizes_sentence("icon")


def test_a_refused_save_keeps_the_sizes(tmp_path):
    doc = indexed([[0] * 257], write_palette(16), 4)
    doc.other_icon_sizes = OTHERS
    with pytest.raises(IcoError):
        formats.save_any(doc, tmp_path / "wide.ico")
    assert doc.other_icon_sizes == OTHERS


@pytest.mark.parametrize("ext, noun", [(".ico", "icon"), (".cur", "cursor")])
def test_ctrl_s_over_a_multi_size_file_names_the_sizes_then_goes_quiet(
    window, tmp_path, monkeypatch, ext, noun
):
    """Saving over the file it came from, the file's own sentence is the one
    named: it says what the save does to that file."""
    shown = save_prompt_texts(monkeypatch)
    path = tmp_path / f"app{ext}"
    path.write_bytes(multi_size("dib", cursor=ext == ".cur"))
    assert window.load_path(path, report_errors=False) is True

    assert window.save_file() is True
    assert len(shown) == 1
    assert listed_losses(shown[0])[0] == target_sentence(noun)

    assert window.save_file() is True
    assert len(shown) == 1


@pytest.mark.parametrize("ext", [".ico", ".cur"])
def test_the_sizes_lead_the_list_when_the_save_loses_something_else_too(
    window, tmp_path, monkeypatch, ext
):
    """Offsets outside the image give an icon and a cursor each a second
    sentence, so "first" is decided rather than true by default."""
    from daubed.core.history import commands

    shown = save_prompt_texts(monkeypatch)
    path = tmp_path / f"app{ext}"
    path.write_bytes(multi_size("dib", cursor=ext == ".cur"))
    assert window.load_path(path, report_errors=False) is True
    commands.set_offsets(window.document, Point(-3, 7))

    assert window.save_file() is True

    listed = listed_losses(shown[0])
    assert len(listed) == 2
    assert listed[0] == target_sentence("cursor" if ext == ".cur" else "icon")


def test_a_png_export_from_the_window_says_nothing_about_icon_sizes(
    window, tmp_path, monkeypatch
):
    shown = save_prompt_texts(monkeypatch)
    path = tmp_path / "app.ico"
    path.write_bytes(multi_size("dib"))
    assert window.load_path(path, report_errors=False) is True

    assert window._write_to(tmp_path / "app.png") is True

    assert not any("other sizes" in text for text in shown)


def test_the_sizes_outlive_a_daub_save_close_and_reopen_into_an_ico_save(
    window, tmp_path, monkeypatch
):
    shown = save_prompt_texts(monkeypatch)
    path = tmp_path / "app.ico"
    path.write_bytes(multi_size("dib"))
    assert window.load_path(path, report_errors=False) is True
    native = tmp_path / "app.daub"
    assert window._write_to(native) is True
    assert shown == []
    window.close_file()

    assert window.load_path(native, report_errors=False) is True
    assert window._write_to(tmp_path / "again.ico") is True

    assert len(shown) == 1
    assert listed_losses(shown[0])[0] == sizes_sentence("icon")


# ----------------------------------------------------------------------
# The file being saved over: its directory read, its other sizes named
# ----------------------------------------------------------------------

CODEC_NOUNS = [(ico_doc, "icon"), (cur_doc, "cursor")]
DIRECTORY_END = 6 + 3 * 16  # `multi_size`'s header and three entries


def on_disk(tmp_path, data: bytes, name: str = "target.ico"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def opaque(width: int, height: int) -> Document:
    """Nothing else for a save to report, so a sizes sentence stands alone."""
    return truecolour(np.full((height, width, 4), 255, dtype=np.uint8))


def two_depths(*, cursor: bool = False) -> bytes:
    """One 16x16 twice, at 4-bit and at 32-bit, in that order."""
    return fx.container(
        [
            fx.entry_spec(fx.dib([[0] * 16] * 16, 4, palette=PALETTE4), 16, 16, bits=4),
            fx.entry_spec(fx.dib([[RED + (255,)] * 16] * 16, 32), 16, 16, bits=32),
        ],
        cursor=cursor,
    )


def test_peek_directory_gives_a_multi_size_files_entries(tmp_path):
    entries = peek_directory(on_disk(tmp_path, multi_size("dib")))
    assert [(e.width, e.height, e.bit_count) for e in entries] == [
        (1, 1, 4),
        (2, 2, 32),
        (1, 2, 4),
    ]


@pytest.mark.parametrize("tail", [b"\xff" * 300, b""], ids=["garbage", "absent"])
def test_peek_directory_never_reads_a_payload(tmp_path, tail):
    data = multi_size("dib")[:DIRECTORY_END] + tail
    entries = peek_directory(on_disk(tmp_path, data))
    assert [(e.width, e.height) for e in entries] == [(1, 1), (2, 2), (1, 2)]


@pytest.mark.parametrize(
    "case", ["missing", "png", "directory", "zero count", "cut short"]
)
def test_peek_directory_is_none_for_anything_it_cannot_read(tmp_path, case):
    path = tmp_path / "target.ico"
    if case == "png":
        path.write_bytes(png_rgba())
    elif case == "directory":
        path.mkdir()
    elif case == "zero count":
        path.write_bytes(struct.pack("<HHH", 0, 1, 0))
    elif case == "cut short":
        path.write_bytes(multi_size("dib")[: DIRECTORY_END - 5])
    assert peek_directory(path) is None


def counting_open(monkeypatch) -> list[int]:
    """Route `ico_codec`'s `open` through a wrapper; the list gains each read's length."""
    reads: list[int] = []

    class Counting:
        def __init__(self, f):
            self._f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._f.close()

        def read(self, n=-1):
            data = self._f.read(n)
            reads.append(len(data))
            return data

    monkeypatch.setattr(
        ico_codec, "open", lambda *a, **k: Counting(open(*a, **k)), raising=False
    )
    return reads


@pytest.mark.parametrize(
    "case, expected",
    [("icon", DIRECTORY_END), ("png", 6)],
)
def test_peek_directory_reads_the_directory_and_nothing_more(
    tmp_path, monkeypatch, case, expected
):
    """A payload a megabyte long after the directory, or a PNG whose bytes 4-5
    read as a count of 2573, must cost only the bytes the answer needs."""
    data = multi_size("dib")[:DIRECTORY_END] if case == "icon" else png_rgba()
    path = on_disk(tmp_path, data + b"\xff" * (1 << 20))
    reads = counting_open(monkeypatch)
    peek_directory(path)
    assert sum(reads) == expected


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes")
def test_peek_directory_never_opens_a_named_pipe(tmp_path, monkeypatch):
    """Opening a FIFO with no writer blocks forever, on the GUI thread."""
    path = tmp_path / "target.ico"
    os.mkfifo(path)

    def refuse(*_a, **_k):
        raise AssertionError("opened a named pipe")

    monkeypatch.setattr(ico_codec, "open", refuse, raising=False)
    assert peek_directory(path) is None


@pytest.mark.parametrize("codec, noun", CODEC_NOUNS)
def test_a_save_over_a_multi_size_file_names_every_size_but_the_one_it_replaces(
    tmp_path, codec, noun
):
    """The document has no `other_icon_sizes`, so only the target read can
    say this, and the 2x2 the save replaces is not among the names."""
    doc = opaque(2, 2)
    assert doc.other_icon_sizes is None
    target = on_disk(tmp_path, multi_size("dib", cursor=codec is cur_doc))
    assert codec.losses(doc, target=target) == (target_sentence(noun),)


@pytest.mark.parametrize("codec, noun", CODEC_NOUNS)
def test_a_target_with_nothing_at_the_images_size_has_every_size_named(
    tmp_path, codec, noun
):
    data = fx.container(
        [
            fx.entry_spec(fx.dib([[0]], 4, palette=PALETTE4), 1, 1, bits=4),
            fx.entry_spec(fx.dib([[0], [0]], 4, palette=PALETTE4), 1, 2, bits=4),
        ],
        cursor=codec is cur_doc,
    )
    target = on_disk(tmp_path, data)
    assert codec.losses(opaque(2, 2), target=target) == (target_sentence(noun),)


@pytest.mark.parametrize("codec", [ico_doc, cur_doc])
@pytest.mark.parametrize("size", [(1, 1), (2, 2)], ids=["same size", "other size"])
def test_a_single_image_target_is_an_ordinary_overwrite(tmp_path, codec, size):
    target = on_disk(tmp_path, fx.single([[RED + (255,)]], 32, cursor=codec is cur_doc))
    assert codec.losses(opaque(*size), target=target) == ()


@pytest.mark.parametrize("codec, noun", CODEC_NOUNS)
def test_a_missing_target_falls_back_to_the_sizes_the_document_carries(
    tmp_path, codec, noun
):
    missing = tmp_path / "nowhere.ico"
    doc = opaque(2, 2)
    assert codec.losses(doc, target=missing) == ()
    doc.other_icon_sizes = OTHERS
    assert codec.losses(doc, target=missing) == (sizes_sentence(noun),)


@pytest.mark.parametrize("codec, noun", CODEC_NOUNS)
def test_only_the_targets_sentence_is_said_when_both_would_fire(tmp_path, codec, noun):
    """Different sizes on the two sides, so which sentence survived is visible."""
    doc = opaque(2, 2)
    doc.other_icon_sizes = ((4, 4),)
    target = on_disk(tmp_path, multi_size("dib", cursor=codec is cur_doc))
    reported = codec.losses(doc, target=target)
    assert [s for s in reported if "sizes" in s] == [target_sentence(noun)]


@pytest.mark.parametrize(
    "codec, noun, removed",
    [(ico_doc, "icon", "16x16 at 4-bit"), (cur_doc, "cursor", "another 16x16")],
)
def test_a_target_holding_one_size_at_two_depths_tells_them_apart(
    tmp_path, codec, noun, removed
):
    """A cursor's bit-count word is its hotspot, so no depth is known there."""
    target = on_disk(tmp_path, two_depths(cursor=codec is cur_doc))
    expected = target_sentence(noun, sizes=removed)
    assert codec.losses(opaque(16, 16), target=target) == (expected,)


@pytest.mark.parametrize(
    "cursor, others, chosen",
    [(False, "16x16 at 4-bit", "16x16 at 32-bit"), (True, "another 16x16", "16x16")],
    ids=["ico", "cur"],
)
def test_opening_one_size_at_two_depths_names_both_sides_apart(cursor, others, chosen):
    from daubed.io.ico_codec import SIZES_WARNING

    doc = load_bytes(two_depths(cursor=cursor))
    assert doc.warnings[0] == SIZES_WARNING.format(
        count=1, plural="", sizes=others, chosen=chosen
    )


def test_a_document_opened_from_two_depths_names_the_other_as_another():
    """Only (w, h) is kept on the document, so no depth is known there."""
    doc = load_bytes(two_depths())
    assert doc.other_icon_sizes == ((16, 16),)
    expected = ico_doc.OTHER_SIZES_DROPPED.format(sizes="another 16x16", noun="icon")
    assert ico_doc.losses(doc)[0] == expected


@pytest.mark.parametrize("ext, noun", [(".ico", "icon"), (".cur", "cursor")])
def test_a_save_as_elsewhere_then_back_over_the_original_names_its_sizes(
    window, tmp_path, monkeypatch, ext, noun
):
    """The first save clears `other_icon_sizes`, so the second prompt is
    the target read's alone."""
    shown = save_prompt_texts(monkeypatch)
    original = on_disk(tmp_path, multi_size("dib", cursor=ext == ".cur"), f"a{ext}")
    assert window.load_path(original, report_errors=False) is True

    assert window._write_to(tmp_path / f"b{ext}") is True
    assert window.document.other_icon_sizes is None
    assert window._write_to(original) is True

    assert len(shown) == 2
    assert listed_losses(shown[0])[0] == sizes_sentence(noun)
    assert listed_losses(shown[1])[0] == target_sentence(noun)


# ----------------------------------------------------------------------
# The writable contract
# ----------------------------------------------------------------------


def test_ico_and_cur_are_two_rows_and_both_are_offered_as_save_targets():
    ico_rows = [row for row in formats.FORMATS if ".ico" in row[1]]
    cur_rows = [row for row in formats.FORMATS if ".cur" in row[1]]
    assert ico_rows == [("Windows icons", (".ico",))]
    assert cur_rows == [("Windows cursors", (".cur",))]
    assert formats.codec_for("a.ico") is formats.codec_for("a.ICO") is ico_doc
    assert formats.codec_for("a.cur") is formats.codec_for("a.CUR") is cur_doc
    assert formats.is_writable("a.ico") and formats.is_writable("a.cur")
    assert "Windows icons (*.ico)" in formats.save_filter_string()
    assert "Windows cursors (*.cur)" in formats.save_filter_string()


def test_the_windows_save_as_dialog_lists_icons_and_cursors(window, monkeypatch):
    from daubed.ui import main_window

    offered = []

    def save_dialog(_parent, _caption, _start, filters, *args, **kwargs):
        offered.extend(filters.split(";;"))
        return "", ""

    monkeypatch.setattr(main_window, "ask_save_image_path", save_dialog)
    window._adopt_document(truecolour(np.zeros((2, 2, 4), np.uint8)), None, append=True)

    assert window.save_file_as() is False

    assert "Windows icons (*.ico)" in offered
    assert "Windows cursors (*.cur)" in offered


def test_a_typed_ico_or_cur_extension_is_honoured_whatever_filter_is_chosen():
    native = formats.save_filter_string().split(";;")[0]
    assert formats.ensure_extension("pointer.cur", native).name == "pointer.cur"
    assert formats.ensure_extension("app.ico", native).name == "app.ico"
    ico_filter = next(f for f in formats.save_filter_string().split(";;") if "*.ico" in f)
    assert formats.ensure_extension("app", ico_filter).name == "app.ico"


# ----------------------------------------------------------------------
# Writing: helpers
# ----------------------------------------------------------------------

#: Index 5 is the transparent one, never 0: a mask built from index 0 (or from
#: a zeroed buffer) would pass a fixture with the transparent index at 0.
TRANSPARENT = 5


def write_palette(n: int = 16, transparent=(TRANSPARENT,), partial=()) -> Palette:
    rgb = bytes(v for i in range(n) for v in ((i * 37) % 256, (i * 91) % 256, (255 - i * 13) % 256))
    alphas = bytearray(b"\xff" * n)
    for i in transparent:
        alphas[i] = 0
    for i in partial:
        alphas[i] = 128
    return Palette.from_rgb_bytes(rgb, bytes(alphas))


def indexed(rows, palette: Palette, depth: int) -> Document:
    pixels = np.array(rows, dtype=np.uint8)
    return Document(
        size=Size(pixels.shape[1], pixels.shape[0]),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=depth,
        active_index=0,
    )


def truecolour(pixels: np.ndarray) -> Document:
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    return Document(
        size=Size(pixels.shape[1], pixels.shape[0]),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
        active_index=0,
    )


def written_bit_count(data: bytes) -> int:
    """The DIB header's own bit count, independent of the directory's."""
    _cursor, entries = parse_directory(data)
    return struct.unpack_from("<H", data, entries[0].offset + 14)[0]


def blackened(palette: Palette) -> Palette:
    """`palette` as an icon holds it: every fully transparent entry black."""
    entries = palette.entries.copy()
    entries[entries[:, 3] == 0, :3] = 0
    return Palette(entries=entries, trns_length=palette.trns_length)


def expected_rgba(doc: Document) -> np.ndarray:
    """What a reader should see: the document's RGBA, black under alpha 0."""
    rgba = rgba_of(doc).copy()
    rgba[rgba[..., 3] == 0, :3] = 0
    return rgba


def rows_for(width: int, height: int, colours: int) -> list[list[int]]:
    # Top-to-bottom asymmetric by construction: every row differs.
    return [[(x * 3 + y * 5) % colours for x in range(width)] for y in range(height)]


INDEXED_CASES = [
    # (depth, width, height, palette entries, transparent indices)
    pytest.param(1, 9, 3, 2, (), id="1bpp-w9"),
    pytest.param(1, 33, 2, 2, (1,), id="1bpp-w33-transparent-1"),
    pytest.param(4, 9, 3, 16, (TRANSPARENT,), id="4bpp-w9"),
    pytest.param(4, 9, 3, 16, (TRANSPARENT, 9), id="4bpp-two-transparent"),
    pytest.param(8, 5, 4, 256, (TRANSPARENT,), id="8bpp-w5"),
    pytest.param(8, 5, 4, 12, (TRANSPARENT,), id="8bpp-short-palette"),
]


@pytest.mark.parametrize("depth, width, height, n, transparent", INDEXED_CASES)
def test_pillow_reads_an_indexed_icon_as_the_image_that_was_saved(
    depth, width, height, n, transparent
):
    """The outside oracle: Pillow shares no code with this encoder, so a writer
    and reader inverted together (a flip, a mask polarity) still goes red here.
    Widths 9 and 5 are there because a 4x4 image cannot fail on a bad XOR/AND
    split."""
    doc = indexed(rows_for(width, height, n), write_palette(n, transparent), depth)
    data = ico_doc.document_to_ico(doc, cursor=False)
    assert written_bit_count(data) == depth
    assert (pillow_rgba(data) == expected_rgba(doc)).all()


@pytest.mark.parametrize("depth, width, height, n, transparent", INDEXED_CASES)
def test_our_own_reader_gets_back_the_indices_palette_and_depth(
    depth, width, height, n, transparent
):
    """Palette colours match over the original length only: the table is padded
    to 2^bits, and transparent entries come back black. Alpha comes back only
    for indices the image uses, since the mask is per pixel, so every case here
    uses its transparent indices."""
    palette = write_palette(n, transparent)
    doc = indexed(rows_for(width, height, n), palette, depth)
    back = load_bytes(ico_doc.document_to_ico(doc, cursor=False))

    assert back.kind is PixelKind.INDEX8
    assert back.save_bit_depth == depth
    assert (back.layers[0].pixels == doc.layers[0].pixels).all()
    assert len(back.palette) == 1 << depth
    assert back.palette.to_rgb_bytes()[: n * 3] == blackened(palette).to_rgb_bytes()
    assert back.palette.transparent_indices == tuple(sorted(transparent))
    assert back.offsets is None


def test_the_written_dib_decodes_to_the_same_arrays_as_the_hand_built_fixture():
    """`tests/ico_fixtures.py` builds its DIB with plain loops and shares no code
    with `encode_dib`, so agreeing with it is agreeing with the format rather
    than with ourselves. Compared decoded, not byte for byte."""
    palette = write_palette(16)
    rows = rows_for(9, 3, 16)
    doc = indexed(rows, palette, 4)
    ours = ico_doc.document_to_ico(doc, cursor=False)
    rgb = blackened(palette).to_rgb_bytes()
    mask = [[1 if v == TRANSPARENT else 0 for v in row] for row in rows]
    theirs = fx.single(
        rows, 4, palette=[tuple(rgb[i * 3 : i * 3 + 3]) for i in range(16)], mask=mask
    )

    a = decode_dib(read_container(ours).payload)
    b = decode_dib(read_container(theirs).payload)
    assert (a.pixels == b.pixels).all()
    assert a.palette == b.palette
    assert (a.and_mask == b.and_mask).all()


def test_the_top_row_is_the_top_row_in_both_the_pixels_and_the_mask():
    """Row 0 opaque, the last row fully transparent, so a missing bottom-up
    flip in either the XOR rows or the AND mask lands on a named row."""
    rows = [[1, 2, 3], [4, 6, 7], [TRANSPARENT] * 3]
    doc = indexed(rows, write_palette(16), 4)
    theirs = pillow_rgba(ico_doc.document_to_ico(doc, cursor=False))

    assert theirs[0, :, 3].tolist() == [255, 255, 255]
    assert theirs[2, :, 3].tolist() == [0, 0, 0]
    assert (theirs[0] == expected_rgba(doc)[0]).all()


def test_the_mask_follows_the_transparent_index_not_index_zero():
    rows = [[0, TRANSPARENT, 0, 9], [TRANSPARENT, 0, 9, 1]]
    doc = indexed(rows, write_palette(16, (TRANSPARENT, 9)), 4)
    alpha = pillow_rgba(ico_doc.document_to_ico(doc, cursor=False))[..., 3]
    assert alpha.tolist() == [[255, 0, 255, 0], [0, 255, 0, 255]]


def test_truecolour_is_always_thirty_two_bit_and_keeps_its_alpha():
    pixels = np.zeros((3, 5, 4), dtype=np.uint8)
    pixels[..., 0] = np.arange(5) * 40
    pixels[..., 1] = np.arange(3)[:, None] * 70
    pixels[..., 3] = [[255, 128, 0, 255, 1]] * 3
    doc = truecolour(pixels)
    data = ico_doc.document_to_ico(doc, cursor=False)

    assert written_bit_count(data) == 32
    assert parse_directory(data)[1][0].bit_count == 32
    assert (pillow_rgba(data) == expected_rgba(doc)).all()
    back = load_bytes(data)
    assert back.kind is PixelKind.RGBA8
    assert (back.layers[0].pixels == expected_rgba(doc)).all()
    # The mask is written for readers that ignore alpha, so it must agree with it.
    mask = decode_dib(read_container(data).payload).and_mask
    assert (mask == (pixels[..., 3] == 0)).all()


def test_an_opaque_truecolour_image_is_still_thirty_two_bit():
    pixels = np.full((2, 2, 4), 200, dtype=np.uint8)
    pixels[..., 3] = 255
    data = ico_doc.document_to_ico(truecolour(pixels), cursor=False)
    assert written_bit_count(data) == 32
    assert ico_doc.losses(truecolour(pixels)) == ()


def test_a_fully_transparent_truecolour_image_reads_back_fully_transparent():
    """Our reader treats an all-zero alpha channel as absent and falls back to
    the mask, which is all set, so both paths agree it is empty."""
    pixels = np.zeros((2, 3, 4), dtype=np.uint8)
    data = ico_doc.document_to_ico(truecolour(pixels), cursor=False)
    assert (load_bytes(data).layers[0].pixels[..., 3] == 0).all()
    assert (pillow_rgba(data)[..., 3] == 0).all()


def test_partial_palette_alpha_saves_as_thirty_two_bit_and_says_so():
    palette = write_palette(16, (TRANSPARENT,), partial=(3,))
    doc = indexed(rows_for(9, 3, 16), palette, 4)
    assert ico_doc.losses(doc) == (
        ico_doc.PARTIAL_ALPHA_WIDENED.format(noun="icon"),
        ico_doc.TRANSPARENT_ENTRY_BLACKENED.format(noun="icon"),
    )

    data = ico_doc.document_to_ico(doc, cursor=False)
    assert written_bit_count(data) == 32
    assert (pillow_rgba(data) == expected_rgba(doc)).all()


def test_only_fully_transparent_or_opaque_palette_colours_stay_indexed_silently():
    doc = indexed(rows_for(9, 3, 16), blackened(write_palette(16, (TRANSPARENT, 9))), 4)
    assert ico_doc.losses(doc) == ()
    assert written_bit_count(ico_doc.document_to_ico(doc, cursor=False)) == 4


def test_a_two_bit_image_widens_to_four_and_says_so():
    doc = indexed(rows_for(9, 2, 4), write_palette(4, ()), 2)
    assert ico_doc.losses(doc) == (ico_doc.TWO_BIT_WIDENED.format(noun="icon"),)
    data = ico_doc.document_to_ico(doc, cursor=False)
    assert written_bit_count(data) == 4
    assert (pillow_rgba(data) == expected_rgba(doc)).all()


def test_sprite_offsets_are_reported_lost_in_an_icon():
    doc = indexed(rows_for(4, 4, 16), blackened(write_palette(16)), 4)
    doc.offsets = Point(2, 3)
    assert ico_doc.losses(doc) == (ico_doc.OFFSETS_LOST,)
    assert load_bytes(ico_doc.document_to_ico(doc, cursor=False)).offsets is None


def test_png_metadata_is_reported_by_name_but_grab_is_not_named_twice():
    doc = indexed(rows_for(4, 4, 16), write_palette(16), 4)
    doc.offsets = Point(1, 2)
    doc.source = SourceInfo(
        color_type=3,
        bit_depth=4,
        ancillary=(("grAb", b"\x00" * 8), ("pHYs", b"\x00" * 9)),
    )
    reported = ico_doc.losses(doc)
    assert ico_doc.METADATA_LOST.format(chunks="pHYs", noun="icon") in reported
    assert not any("grAb" in sentence for sentence in reported)


# ----------------------------------------------------------------------
# Writing: the 256 limit and atomicity
# ----------------------------------------------------------------------


def test_a_side_of_256_is_stored_as_zero_and_read_back_as_256():
    doc = indexed([[i % 16 for i in range(256)]], write_palette(16), 4)
    data = ico_doc.document_to_ico(doc, cursor=False)
    assert data[6] == 0 and data[7] == 1
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        assert im.size == (256, 1)
    assert load_bytes(data).size.w == 256


def test_a_side_over_256_is_refused_and_its_drops_are_still_listed():
    doc = indexed([[0] * 257], write_palette(16), 4)
    doc.offsets = Point(1, 1)
    assert ico_doc.refusal(doc) == (
        ico_doc.SIZE_REFUSED.format(width=257, height=1, noun="icon")
    )
    assert ico_doc.OFFSETS_LOST in ico_doc.losses(doc)
    assert ico_doc.refusal(doc) not in ico_doc.losses(doc)


def test_a_refused_save_raises_and_leaves_no_file_behind(tmp_path):
    doc = indexed([[0]] * 257, write_palette(16), 4)
    with pytest.raises(IcoError, match="Resize") as caught:
        formats.save_any(doc, tmp_path / "tall.ico")
    assert isinstance(caught.value, SaveRefusal)
    assert list(tmp_path.iterdir()) == []


def test_a_refused_save_leaves_an_existing_file_byte_identical(tmp_path):
    target = tmp_path / "app.ico"
    formats.save_any(indexed(rows_for(4, 4, 16), write_palette(16), 4), target)
    before = target.read_bytes()
    with pytest.raises(IcoError):
        formats.save_any(indexed([[0] * 300], write_palette(16), 4), target)
    assert target.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["app.ico"]


def test_saving_a_257_wide_image_from_the_window_refuses_and_keeps_the_old_file(
    window, tmp_path, monkeypatch, save_refusal_prompt
):
    shown = save_prompt_texts(monkeypatch)
    target = tmp_path / "app.ico"
    formats.save_any(indexed(rows_for(4, 4, 16), write_palette(16), 4), target)
    before = target.read_bytes()
    window._adopt_document(indexed([[0] * 257], write_palette(16), 4), None, append=True)

    assert window._write_to(target) is False

    assert shown == []
    assert len(save_refusal_prompt.asked) == 1
    title, text = save_refusal_prompt.asked[0]
    assert title == "Cannot save as Windows icon"
    assert "Image > Resize Image" in text
    assert target.read_bytes() == before


def test_save_any_writes_an_ico_that_loads_back(tmp_path):
    doc = indexed(rows_for(9, 3, 16), write_palette(16), 4)
    formats.save_any(doc, tmp_path / "app.ico")
    back = formats.load_any(tmp_path / "app.ico")
    assert (back.layers[0].pixels == doc.layers[0].pixels).all()


# ----------------------------------------------------------------------
# Writing: back into the palette a document was opened out of
# ----------------------------------------------------------------------


def opened_as_truecolour(palette: Palette) -> Document:
    indices = np.array(rows_for(9, 3, 16), dtype=np.uint8)
    doc = truecolour(palette.lut_straight[indices])
    doc.former_palette = palette
    doc.former_save_bit_depth = 4
    doc.restore_indexed_on_save = True
    return doc


def test_a_document_opened_as_truecolour_saves_back_into_its_own_palette():
    doc = opened_as_truecolour(write_palette(16))
    data = ico_doc.document_to_ico(doc, cursor=False)
    assert written_bit_count(data) == 4
    assert (pillow_rgba(data) == expected_rgba(doc)).all()


def test_one_that_has_outgrown_its_palette_goes_out_as_thirty_two_bit():
    doc = opened_as_truecolour(write_palette(16))
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)
    data = ico_doc.document_to_ico(doc, cursor=False)
    assert written_bit_count(data) == 32
    assert (pillow_rgba(data) == expected_rgba(doc)).all()


def test_losses_reads_the_former_palette_for_partial_alpha():
    doc = opened_as_truecolour(write_palette(16, (TRANSPARENT,), partial=(3,)))
    assert ico_doc.losses(doc) == (
        ico_doc.PARTIAL_ALPHA_WIDENED.format(noun="icon"),
        ico_doc.TRANSPARENT_ENTRY_BLACKENED.format(noun="icon"),
    )
    assert written_bit_count(ico_doc.document_to_ico(doc, cursor=False)) == 32


# ----------------------------------------------------------------------
# Writing: black under a transparent pixel
# ----------------------------------------------------------------------


def written_dib(data: bytes):
    return decode_dib(read_container(data).payload)


def test_fully_transparent_palette_colours_are_written_black_used_or_not():
    """Index 5 is used and coloured, index 9 is transparent too but no pixel uses
    it. Both go out black; every opaque entry goes out as it was."""
    palette = write_palette(16, (TRANSPARENT, 9))
    rows = [[v for v in row if v != 9][:8] for row in rows_for(10, 3, 16)]
    assert any(TRANSPARENT in row for row in rows) and not any(9 in row for row in rows)
    doc = indexed(rows, palette, 4)
    assert palette.entries[TRANSPARENT, :3].any() and palette.entries[9, :3].any()
    data = ico_doc.document_to_ico(doc, cursor=False)

    table = np.frombuffer(written_dib(data).palette, dtype=np.uint8).reshape(-1, 3)
    assert table[TRANSPARENT].tolist() == [0, 0, 0]
    assert table[9].tolist() == [0, 0, 0]
    opaque = palette.alphas == 255
    assert (table[:16][opaque] == palette.entries[opaque, :3]).all()

    theirs = pillow_rgba(data)
    assert (theirs[..., 3] == 0).any()
    assert (theirs[theirs[..., 3] == 0, :3] == 0).all()


def test_colour_under_a_transparent_truecolour_pixel_is_written_black():
    """Partial alpha is left alone: only a pixel the mask hides is XORed over
    the background by a mask-drawing reader."""
    pixels = np.full((2, 4, 4), 90, dtype=np.uint8)
    pixels[..., 3] = [[255, 0, 128, 1], [0, 255, 0, 255]]
    doc = truecolour(pixels)
    written = written_dib(ico_doc.document_to_ico(doc, cursor=False)).pixels

    hidden = pixels[..., 3] == 0
    assert (written[hidden, :3] == 0).all()
    assert (written[~hidden] == pixels[~hidden]).all()
    assert (written[..., 3] == pixels[..., 3]).all()


def test_a_widened_partial_alpha_palette_writes_its_transparent_pixels_black():
    palette = write_palette(16, (TRANSPARENT,), partial=(3,))
    doc = indexed(rows_for(9, 3, 16), palette, 4)
    written = written_dib(ico_doc.document_to_ico(doc, cursor=False)).pixels
    indices = doc.layers[0].pixels

    assert written.shape == (3, 9, 4)
    assert (written[indices == TRANSPARENT, :3] == 0).all()
    assert (written[indices == 3] == palette.entries[3]).all()


def test_losses_names_a_coloured_transparent_palette_entry():
    doc = indexed(rows_for(9, 3, 16), write_palette(16, (TRANSPARENT,)), 4)
    assert ico_doc.losses(doc) == (ico_doc.TRANSPARENT_ENTRY_BLACKENED.format(noun="icon"),)


def test_losses_is_quiet_about_a_black_transparent_entry_or_none_at_all():
    black = blackened(write_palette(16, (TRANSPARENT,)))
    assert ico_doc.losses(indexed(rows_for(9, 3, 16), black, 4)) == ()
    assert ico_doc.losses(indexed(rows_for(9, 3, 16), write_palette(16, ()), 4)) == ()


def test_losses_names_colour_hidden_under_a_single_layers_transparent_pixels():
    pixels = np.full((2, 3, 4), 200, dtype=np.uint8)
    pixels[0, 1, 3] = 0
    assert ico_doc.losses(truecolour(pixels)) == (
        ico_doc.TRANSPARENT_PIXEL_BLACKENED.format(noun="icon"),
    )
    pixels[0, 1, :3] = 0
    assert ico_doc.losses(truecolour(pixels)) == ()


def _sprite_png(tmp_path):
    """A Doom-style sprite: offsets (-190, -89) in grAb, a pHYs chunk, and a
    coloured palette entry at transparent index 5."""
    from daubed.io.ext_chunks import build_grab

    palette = write_palette(16)
    pixels = np.array(rows_for(9, 3, 16), dtype=np.uint8)
    assert (pixels == TRANSPARENT).any() and palette.entries[TRANSPARENT, :3].any()
    path = tmp_path / "sprite.png"
    path.write_bytes(
        pfx.build_png(
            9, 3, 8, 3, pixels,
            palette=palette.entries[:, :3].tobytes(),
            trns=palette.entries[:, 3].tobytes(),
            extra_chunks=(
                ("after_plte", "grAb", build_grab(-190, -89)),
                ("after_plte", "pHYs", struct.pack(">IIB", 2835, 2835, 1)),
            ),
        )
    )
    return path


@pytest.mark.parametrize("ext, noun", [(".ico", "icon"), (".cur", "cursor")])
def test_saving_a_sprite_from_the_window_names_each_loss_then_reopens_black(
    window, tmp_path, monkeypatch, ext, noun
):
    """What the prompt says for each target, and what reopening the file
    shows: the see-through swatch black, the picture itself unchanged."""
    from daubed.render.buffers import pack_premultiplied

    shown = save_prompt_texts(monkeypatch)
    assert window.load_path(_sprite_png(tmp_path), report_errors=False) is True
    original = window.document
    assert original.offsets == Point(-190, -89)
    out = tmp_path / f"sprite{ext}"

    assert window._write_to(out) is True

    assert len(shown) == 1
    assert ico_doc.METADATA_LOST.format(chunks="pHYs", noun=noun) in shown[0]
    assert ico_doc.TRANSPARENT_ENTRY_BLACKENED.format(noun=noun) in shown[0]
    clamped = ico_doc.HOTSPOT_CLAMPED.format(x=-190, y=-89, hx=0, hy=0)
    if ext == ".ico":
        assert ico_doc.OFFSETS_LOST in shown[0] and clamped not in shown[0]
    else:
        assert clamped in shown[0] and ico_doc.OFFSETS_LOST not in shown[0]

    assert window.load_path(out, report_errors=False) is True
    reopened = window.document
    assert reopened is not original
    assert reopened.kind is PixelKind.INDEX8
    assert reopened.palette.entries[TRANSPARENT].tolist() == [0, 0, 0, 0]
    assert np.array_equal(reopened.layers[0].pixels, original.layers[0].pixels)
    assert np.array_equal(
        pack_premultiplied(rgba_of(reopened)),
        pack_premultiplied(rgba_of(original)),
    )


def test_the_window_names_hidden_pixel_colour_for_one_layer_but_not_a_stack(
    window, tmp_path, monkeypatch
):
    shown = save_prompt_texts(monkeypatch)
    pixels = np.full((2, 3, 4), 200, dtype=np.uint8)
    pixels[0, 1, 3] = 0
    window._adopt_document(truecolour(pixels), None, append=True)
    sentence = ico_doc.TRANSPARENT_PIXEL_BLACKENED.format(noun="icon")

    assert window._write_to(tmp_path / "one.ico") is True
    window.add_layer()
    assert len(window.document.layers) == 2
    assert window._write_to(tmp_path / "two.ico") is True

    assert len(shown) == 2
    assert sentence in shown[0]
    assert sentence not in shown[1]
    assert "cannot hold a layer stack" in shown[1]


def test_a_layer_stack_flattens_to_black_under_alpha_zero_so_nothing_is_named():
    """The general composite is premultiplied, so a hidden colour on either of
    two layers never reaches the file and there is nothing to report."""
    lower = np.zeros((2, 3, 4), dtype=np.uint8)
    upper = np.full((2, 3, 4), 200, dtype=np.uint8)
    upper[0, 1, 3] = 0
    lower[0, 1, :3] = 77
    doc = Document(
        size=Size(3, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=lower, name="lower"), Layer(pixels=upper, name="upper")],
        active_index=1,
    )
    assert ico_doc.losses(doc) == ()
    written = written_dib(ico_doc.document_to_ico(doc, cursor=False)).pixels
    assert written[0, 1].tolist() == [0, 0, 0, 0]


def test_a_one_layer_animation_names_the_timing_an_icon_drops(tmp_path):
    """An icon has no frames, so one layer's delay or loop count is lost and
    said so, a one-frame APNG's as timing rather than as `acTL, fcTL`; a
    stack and a still GIF's loop 1 are not.

    Revert: drop the `still_timing_loss` append from `ico_doc._write_plan`.
    The delay case comes back without it.
    """
    tf.check_still_timing(ico_doc.losses, tmp_path, names_source_chunks=True)
