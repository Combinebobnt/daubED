"""bKGD and hIST rewritten for a reordered palette.

Every test here is about a payload the helpers must *refuse* as much as one
they must rewrite. The failure this module is careful about is a helper that
pads or truncates a malformed payload into something well-formed, which turns
a file's own oddity into a plausible-looking lie about its palette.
"""

from __future__ import annotations

import numpy as np

from daubed.core.palette_reorder import index_lut
from daubed.io import std_chunks

#: [0,1,2,3] -> [2,0,3,1]: position 0 shows old entry 2, and so on.
ORDER = np.array([2, 0, 3, 1], dtype=np.intp)


def test_bkgd_is_remapped_to_the_entrys_new_position():
    lut = index_lut(ORDER)
    # Old entry 2 now sits at position 0, so a bKGD naming 2 must name 0.
    assert std_chunks.remap_indexed_bkgd(bytes([2]), lut) == bytes([0])
    assert std_chunks.remap_indexed_bkgd(bytes([0]), lut) == bytes([1])


def test_a_bkgd_index_past_the_end_of_a_short_palette_survives_unchanged():
    """`index_lut` is 256 wide and seeded with `np.arange`, so an index no
    PLTE entry describes passes through rather than collapsing onto 0."""
    lut = index_lut(ORDER)
    assert std_chunks.remap_indexed_bkgd(bytes([200]), lut) == bytes([200])


def test_a_bkgd_that_is_not_the_indexed_form_is_refused():
    """2 bytes is the greyscale form and 6 the truecolour one, both belonging
    to colour types that carry no palette. A colour-type-3 file holding one is
    malformed, and dropped rather than reinterpreted."""
    lut = index_lut(ORDER)
    assert std_chunks.remap_indexed_bkgd(bytes([0, 3]), lut) is None
    assert std_chunks.remap_indexed_bkgd(bytes(6), lut) is None
    assert std_chunks.remap_indexed_bkgd(b"", lut) is None


def test_hist_is_permuted_the_same_direction_as_the_entries():
    data = np.array([10, 20, 30, 40], dtype=">u2").tobytes()
    out = std_chunks.permute_hist(data, ORDER, entries=4)
    assert np.frombuffer(out, dtype=">u2").tolist() == [30, 10, 40, 20]


def test_a_hist_of_the_wrong_length_is_refused():
    """hIST is exactly one uint16 per PLTE entry, so any other length does not
    describe this palette and cannot be permuted into one that does."""
    short = np.array([10, 20, 30], dtype=">u2").tobytes()
    assert std_chunks.permute_hist(short, ORDER, entries=4) is None
    long = np.array([10, 20, 30, 40, 50], dtype=">u2").tobytes()
    assert std_chunks.permute_hist(long, ORDER, entries=4) is None
    assert std_chunks.permute_hist(b"\x00", ORDER, entries=4) is None


def test_a_hist_against_a_mismatched_order_is_refused():
    data = np.array([10, 20, 30, 40], dtype=">u2").tobytes()
    assert std_chunks.permute_hist(data, np.array([1, 0]), entries=4) is None


def test_remap_rewrites_both_and_leaves_everything_else_alone():
    ancillary = (
        ("sRGB", bytes([0])),
        ("bKGD", bytes([2])),
        ("hIST", np.array([10, 20, 30, 40], dtype=">u2").tobytes()),
        ("pHYs", b"physdata"),
    )
    out, failed = std_chunks.remap_palette_chunks(
        ancillary, lut=index_lut(ORDER), order=ORDER, entries=4
    )
    assert failed == frozenset()
    assert [name for name, _ in out] == ["sRGB", "bKGD", "hIST", "pHYs"]
    by_type = dict(out)
    assert by_type["bKGD"] == bytes([0])
    assert np.frombuffer(by_type["hIST"], dtype=">u2").tolist() == [30, 10, 40, 20]
    assert by_type["sRGB"] == bytes([0])
    assert by_type["pHYs"] == b"physdata"


def test_one_malformed_chunk_does_not_take_the_other_down_with_it():
    """Granularity is per type, which the caller's name-keyed dropped set
    expresses for free. An all-or-nothing answer would throw away a bKGD that
    had an exact rewrite available."""
    ancillary = (
        ("bKGD", bytes([2])),
        ("hIST", b"\x00\x0a"),  # one entry for a four-entry palette
    )
    out, failed = std_chunks.remap_palette_chunks(
        ancillary, lut=index_lut(ORDER), order=ORDER, entries=4
    )
    assert failed == frozenset({"hIST"})
    assert dict(out)["bKGD"] == bytes([0])
    # Left verbatim in the sequence: it is the caller's dropped set that
    # removes it, so the positional pairing the slot rebuild does still lines
    # up with the order the chunks were read in.
    assert dict(out)["hIST"] == b"\x00\x0a"


def test_a_type_with_one_bad_instance_is_dropped_whole():
    """Two chunks of one type is already malformed per spec; keeping the good
    one would be inventing an answer about which of the pair counted."""
    ancillary = (("bKGD", bytes([2])), ("bKGD", bytes([0, 3])))
    _out, failed = std_chunks.remap_palette_chunks(
        ancillary, lut=index_lut(ORDER), order=ORDER, entries=4
    )
    assert failed == frozenset({"bKGD"})


def test_a_file_with_neither_chunk_comes_back_unchanged():
    ancillary = (("sRGB", bytes([0])),)
    out, failed = std_chunks.remap_palette_chunks(
        ancillary, lut=index_lut(ORDER), order=ORDER, entries=4
    )
    assert out == ancillary
    assert failed == frozenset()
