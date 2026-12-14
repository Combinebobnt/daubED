"""Chunk-level tests: signature, CRC policy, truncation, trailing data."""

from __future__ import annotations

import pytest

from daubed.io import png_chunks
from tests import png_fixtures


def _minimal_png_chunks() -> list[png_chunks.Chunk]:
    """IHDR + a 1x1 grayscale IDAT + IEND, the smallest valid PNG."""
    import zlib

    ihdr = png_fixtures.build_ihdr(1, 1, 8, 0)
    compressed = zlib.compress(bytes([0, 0]))  # filter byte + one gray sample
    return [
        png_chunks.Chunk("IHDR", ihdr),
        png_chunks.Chunk("IDAT", compressed),
        png_chunks.Chunk("IEND", b""),
    ]


def test_write_then_read_round_trips():
    chunks = _minimal_png_chunks()
    data = png_chunks.write_chunks(chunks)
    read_back = png_chunks.read_chunks(data)
    assert [c.type for c in read_back] == ["IHDR", "IDAT", "IEND"]
    assert read_back[0].data == chunks[0].data
    assert all(c.crc_ok for c in read_back)


def test_write_always_recomputes_crc_even_if_input_marked_bad():
    chunks = _minimal_png_chunks()
    chunks[0].crc_ok = False  # should have no effect on write_chunks' output
    data = png_chunks.write_chunks(chunks)
    read_back = png_chunks.read_chunks(data)
    assert read_back[0].crc_ok


def test_bad_signature_raises():
    with pytest.raises(png_chunks.PngError, match="signature"):
        png_chunks.read_chunks(b"not a png at all")


def test_truncated_chunk_header_raises():
    data = png_chunks.PNG_SIGNATURE + b"\x00\x00\x00"  # length field cut short
    with pytest.raises(png_chunks.PngError):
        png_chunks.read_chunks(data)


def test_truncated_chunk_body_raises():
    chunks = _minimal_png_chunks()
    full = png_chunks.write_chunks(chunks)
    with pytest.raises(png_chunks.PngError):
        png_chunks.read_chunks(full[:-20])


def test_trailing_bytes_after_iend_raises():
    chunks = _minimal_png_chunks()
    full = png_chunks.write_chunks(chunks) + b"\x00\x01\x02\x03"
    with pytest.raises(png_chunks.PngError, match="trailing"):
        png_chunks.read_chunks(full)


def test_missing_iend_raises():
    chunks = _minimal_png_chunks()[:-1]  # drop IEND
    full = png_chunks.write_chunks(chunks)
    with pytest.raises(png_chunks.PngError, match="IEND"):
        png_chunks.read_chunks(full)


def test_bad_crc_on_ancillary_chunk_is_accepted_and_flagged():
    chunks = _minimal_png_chunks()
    bad = png_fixtures.raw_chunk_bad_crc("tEXt", b"hi")
    full = (
        png_chunks.PNG_SIGNATURE
        + png_fixtures.raw_chunk("IHDR", chunks[0].data)
        + bad
        + png_fixtures.raw_chunk("IDAT", chunks[1].data)
        + png_fixtures.raw_chunk("IEND", b"")
    )
    read_back = png_chunks.read_chunks(full)
    text_chunk = [c for c in read_back if c.type == "tEXt"][0]
    assert text_chunk.crc_ok is False
    assert text_chunk.data == b"hi"  # payload still readable despite bad CRC


@pytest.mark.parametrize("critical_type", ["IHDR", "PLTE", "IDAT", "IEND"])
def test_bad_crc_on_critical_chunk_raises(critical_type):
    chunks = _minimal_png_chunks()
    by_type = {c.type: c.data for c in chunks}
    by_type.setdefault("PLTE", b"\x00\x00\x00")  # only needed to exercise this case

    parts = [png_chunks.PNG_SIGNATURE]
    order = (
        ["IHDR", "PLTE", "IDAT", "IEND"]
        if critical_type == "PLTE"
        else ["IHDR", "IDAT", "IEND"]
    )
    for t in order:
        data = by_type.get(t, b"")
        if t == critical_type:
            parts.append(png_fixtures.raw_chunk_bad_crc(t, data))
        else:
            parts.append(png_fixtures.raw_chunk(t, data))
    full = b"".join(parts)

    with pytest.raises(png_chunks.PngError, match="bad CRC"):
        png_chunks.read_chunks(full)
