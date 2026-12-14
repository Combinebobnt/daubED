"""The Document -> CUR half: the hotspot, and the sentences that differ from an
icon's. Reading a cursor is `test_ico_doc.py`'s, since cursor-ness comes from
the file rather than from the extension.
"""

from __future__ import annotations

import io
import struct

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import cur_doc, formats, ico_doc
from daubed.io.ico_codec import IcoError, parse_directory
from tests import timing_fixtures as tf

#: Transparent index 5, not 0, for the reason `test_ico_doc.py` gives.
TRANSPARENT = 5


def palette16(hidden_colour: bool = False) -> Palette:
    """The transparent entry is black unless asked otherwise, as a written file
    holds it, so only the hotspot tests have anything to report."""
    rgb = bytearray(v for i in range(16) for v in (i * 15, 255 - i * 15, (i * 40) % 256))
    if not hidden_colour:
        rgb[TRANSPARENT * 3 : TRANSPARENT * 3 + 3] = b"\x00\x00\x00"
    alphas = bytearray(b"\xff" * 16)
    alphas[TRANSPARENT] = 0
    return Palette.from_rgb_bytes(bytes(rgb), bytes(alphas))


def indexed(width: int = 7, height: int = 5, offsets: Point | None = None) -> Document:
    pixels = np.array(
        [[(x + 2 * y) % 16 for x in range(width)] for y in range(height)], dtype=np.uint8
    )
    doc = Document(
        size=Size(width, height),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette16(),
        save_bit_depth=4,
        active_index=0,
    )
    doc.offsets = offsets
    return doc


def written_hotspot(data: bytes) -> tuple[int, int]:
    """Read straight off the directory entry's two words, not through our reader."""
    assert struct.unpack_from("<HHH", data, 0) == (0, 2, 1)
    return struct.unpack_from("<HH", data, 6 + 4)


def test_in_range_offsets_are_saved_as_the_hotspot_and_read_back(tmp_path):
    doc = indexed(offsets=Point(3, 4))
    assert cur_doc.losses(doc) == ()
    formats.save_any(doc, tmp_path / "pointer.cur")

    data = (tmp_path / "pointer.cur").read_bytes()
    assert written_hotspot(data) == (3, 4)
    back = formats.load_any(tmp_path / "pointer.cur")
    assert back.offsets == Point(3, 4)
    assert (back.layers[0].pixels == doc.layers[0].pixels).all()


def test_pillow_reads_it_as_a_cursor_with_the_same_colours():
    """Colours only: Pillow's cursor reader (12.3.0) never applies an indexed
    entry's AND mask, so its alpha says nothing about ours. The mask itself is
    checked through Pillow's icon reader in `test_ico_doc.py`."""
    from PIL import Image

    doc = indexed(offsets=Point(1, 1))
    data = ico_doc.document_to_ico(doc, cursor=True)
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "CUR"
        assert im.size == (7, 5)
        theirs = np.array(im.convert("RGB"))
    ours = doc.palette.lut_straight[doc.layers[0].pixels][..., :3]
    assert (theirs == ours).all()


def test_no_offsets_is_a_hotspot_at_the_origin_and_nothing_to_report():
    doc = indexed()
    assert cur_doc.losses(doc) == ()
    data = ico_doc.document_to_ico(doc, cursor=True)
    assert written_hotspot(data) == (0, 0)
    assert parse_directory(data)[1][0].hotspot == (0, 0)


@pytest.mark.parametrize(
    "offsets, saved",
    [
        (Point(-4, 2), (0, 2)),
        (Point(3, -1), (3, 0)),
        (Point(40, 90), (6, 4)),
        (Point(-8, 99), (0, 4)),
    ],
)
def test_offsets_outside_the_image_are_clamped_and_both_values_named(offsets, saved):
    doc = indexed(offsets=offsets)
    sentence = ico_doc.HOTSPOT_CLAMPED.format(
        x=offsets.x, y=offsets.y, hx=saved[0], hy=saved[1]
    )
    assert cur_doc.losses(doc) == (sentence,)
    assert f"({offsets.x}, {offsets.y})" in sentence and f"({saved[0]}, {saved[1]})" in sentence
    assert written_hotspot(ico_doc.document_to_ico(doc, cursor=True)) == saved


def test_a_cursor_never_reports_its_offsets_as_lost_and_an_icon_does():
    doc = indexed(offsets=Point(2, 2))
    assert ico_doc.OFFSETS_LOST not in cur_doc.losses(doc)
    assert ico_doc.OFFSETS_LOST in ico_doc.losses(doc)


def test_the_cursor_sentences_say_cursor():
    doc = indexed(width=300, height=2)
    assert cur_doc.refusal(doc) == (
        ico_doc.SIZE_REFUSED.format(width=300, height=2, noun="cursor")
    )
    with pytest.raises(IcoError, match="cursor"):
        ico_doc.document_to_ico(doc, cursor=True)


def test_a_coloured_transparent_entry_is_named_for_a_cursor_and_written_black():
    doc = indexed()
    doc.palette = palette16(hidden_colour=True)
    assert cur_doc.losses(doc) == (
        ico_doc.TRANSPARENT_ENTRY_BLACKENED.format(noun="cursor"),
    )
    back = ico_doc.document_from_bytes(ico_doc.document_to_ico(doc, cursor=True))
    assert back.palette.entries[TRANSPARENT].tolist() == [0, 0, 0, 0]


def test_the_cursor_module_keeps_the_whole_write_contract():
    assert cur_doc.WRITABLE is True
    assert cur_doc.FORMAT_NAME == "Windows cursor"
    assert callable(cur_doc.save) and callable(cur_doc.losses) and callable(cur_doc.load)


def test_a_one_layer_animation_names_the_timing_a_cursor_drops(tmp_path):
    """A static cursor has no frames, so one layer's delay or loop count is
    lost and said so, a one-frame APNG's as timing rather than as `acTL,
    fcTL`; a stack and a still GIF's loop 1 are not. The sentence comes from
    the icon's write plan.

    Revert: drop the `still_timing_loss` append from `ico_doc._write_plan`.
    The delay case comes back without it.
    """
    tf.check_still_timing(cur_doc.losses, tmp_path, names_source_chunks=True)
