"""The Document <-> Doom flat bridge: what survives a load, what a save
writes, and what `losses` promises about the difference.

Same `make_palette` shape as `test_picture_doc.py` and `test_bmp_doc.py`: the
transparent index sits at 247, not 0, so a `np.zeros` fixture cannot hide the
"writes index 0 over everything" bug class by accident.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.geometry import Point, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import flat_doc
from daubed.io.doom_codec import FLAT_SIDES, DoomLumpError, decode_flat, encode_flat
from daubed.io.refusal import SaveRefusal
from tests import timing_fixtures as tf


def make_palette(n: int = 256, transparent: int | None = 247) -> Palette:
    entries = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        entries[i] = (i * 11 % 256, (255 - i * 9) % 256, i * 5 % 256, 255)
    if transparent is not None:
        entries[transparent, 3] = 0
    return Palette(entries=entries, trns_length=n if transparent is not None else None)


def indexed_doc(size: Size, transparent: int | None = 247, n: int = 256, fill: int = 1):
    palette = make_palette(n, transparent)
    pixels = np.full((size.h, size.w), fill, dtype=np.uint8)
    return Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )


def rgba_doc(size: Size = Size(4, 4)):
    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    return Document(
        size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="Background")]
    )


def reload_through_lump(doc: Document) -> Document:
    return flat_doc.document_from_flat(
        decode_flat(encode_flat(flat_doc.document_to_flat(doc)))
    )


def varied_pixels(size: Size) -> np.ndarray:
    """Every index 0..255 in turn, so index 0 and the transparent 247 are both
    in use and a writeback landing everything on one index cannot pass."""
    count = size.w * size.h
    return (np.arange(count, dtype=np.uint32) % 256).astype(np.uint8).reshape(size.h, size.w)


def opened_as_truecolour(
    size: Size = Size(16, 16), palette: Palette | None = None
) -> Document:
    """An indexed flat put through the conversion opening one as truecolour
    runs, so it is armed and remembers its indices."""
    doc = Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=varied_pixels(size), name="Background")],
        palette=palette if palette is not None else make_palette(256, transparent=None),
        save_bit_depth=8,
    )
    commands.convert_to_rgba(doc, restore_on_save=True)
    assert doc.kind is PixelKind.RGBA8 and doc.restore_indexed_on_save
    return doc


# ----------------------------------------------------------------------
# Round trip across every defined flat size
# ----------------------------------------------------------------------


@pytest.mark.parametrize("side", FLAT_SIDES)
def test_every_flat_side_round_trips_indices_exactly(side):
    size = Size(side, side)
    pixels = (np.arange(side * side, dtype=np.uint32) % 256).astype(np.uint8).reshape(side, side)
    doc = Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=make_palette(256, transparent=None),
        save_bit_depth=8,
    )

    reloaded = reload_through_lump(doc)

    assert np.array_equal(reloaded.layers[0].pixels, pixels)


def test_the_sixty_four_by_sixty_five_heretic_flat_round_trips():
    size = Size(64, 65)
    pixels = (np.arange(64 * 65, dtype=np.uint32) % 256).astype(np.uint8).reshape(65, 64)
    doc = Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=make_palette(256, transparent=None),
        save_bit_depth=8,
    )

    reloaded = reload_through_lump(doc)

    assert np.array_equal(reloaded.layers[0].pixels, pixels)


def test_a_non_flat_size_is_refused_on_save():
    size = Size(100, 50)
    doc = indexed_doc(size, transparent=None)

    assert flat_doc.refusal(doc) == flat_doc.FLAT_SIZE_REFUSED.format(width=100, height=50)
    with pytest.raises(DoomLumpError):
        flat_doc.document_to_flat(doc)


# ----------------------------------------------------------------------
# Losses and refusals
# ----------------------------------------------------------------------


def test_an_opaque_indexed_flat_loses_nothing():
    doc = indexed_doc(Size(8, 8), transparent=None)
    assert flat_doc.losses(doc) == ()


def test_truecolour_document_is_refused_with_a_readable_message():
    doc = rgba_doc()
    assert flat_doc.refusal(doc) == flat_doc.TRUECOLOUR_REFUSED
    with pytest.raises(DoomLumpError, match="convert to indexed"):
        flat_doc.document_to_flat(doc)


def test_offsets_are_dropped_because_a_flat_has_no_slot_for_them():
    doc = indexed_doc(Size(8, 8), transparent=None)
    doc.offsets = Point(3, -7)

    assert flat_doc.OFFSETS_LOST in flat_doc.losses(doc)


def test_png_metadata_is_reported_but_grab_is_not_named_twice_with_offsets():
    doc = indexed_doc(Size(8, 8), transparent=None)
    doc.offsets = Point(1, 2)
    doc.source = SourceInfo(
        color_type=3,
        bit_depth=8,
        ancillary=(("grAb", b"\x00" * 8), ("pHYs", b"\x00" * 9)),
    )

    reported = flat_doc.losses(doc)

    assert flat_doc.OFFSETS_LOST in reported
    assert flat_doc.METADATA_LOST.format(chunks="pHYs") in reported
    assert not any("grAb" in sentence for sentence in reported)


def test_losses_never_flattens_the_document(monkeypatch):
    doc = indexed_doc(Size(8, 8), transparent=247)
    armed = opened_as_truecolour()

    def refuse(*args, **kwargs):
        raise AssertionError("losses() must not flatten")

    monkeypatch.setattr(flat_doc, "save_flatten", refuse)
    monkeypatch.setattr(flat_doc, "writeback_to_source_palette", refuse)
    flat_doc.losses(doc)  # must not raise
    assert flat_doc.losses(armed) == ()


def test_the_plan_the_dialog_reads_is_the_plan_the_encoder_writes():
    for doc in (
        indexed_doc(Size(8, 8), transparent=247),
        indexed_doc(Size(8, 8), transparent=None),
        rgba_doc(),
        opened_as_truecolour(),
        opened_as_truecolour(palette=make_palette(256, transparent=247)),
    ):
        plan_without_flat = flat_doc._write_plan(doc)
        if plan_without_flat.refusal is None:
            flat = save_flatten(doc)
            plan_with_flat = flat_doc._write_plan(doc, flat)
            assert plan_without_flat.drops == plan_with_flat.drops
            assert plan_without_flat.refusal == plan_with_flat.refusal


# ----------------------------------------------------------------------
# The behavioural difference from picture_doc: raw bytes out, alpha ignored
# ----------------------------------------------------------------------


def test_a_transparent_index_is_written_as_its_own_raw_byte_not_a_gap():
    """A flat has no gap concept at all. Unlike a picture, whose write rule
    is `alpha != 0` decides covered-vs-gap, a flat's transparent index is
    just an ordinary byte and comes back exactly as written. This is the
    positive control: reverting `document_to_flat` to picture_doc's
    alpha-gated logic (replacing every alpha-0 pixel with a different index)
    was verified by hand to turn this test red, then the code was restored
    and this test re-verified green."""
    size = Size(8, 8)
    doc = indexed_doc(size, transparent=247, fill=247)

    assert flat_doc.TRANSPARENT_INDEX_LOST in flat_doc.losses(doc)

    img = flat_doc.document_to_flat(doc)
    assert (img.indices == 247).all()

    reloaded = reload_through_lump(doc)
    assert (reloaded.layers[0].pixels == 247).all()


# ----------------------------------------------------------------------
# The writeback into a source palette
# ----------------------------------------------------------------------


def test_a_flat_opened_as_truecolour_saves_back_onto_its_own_indices():
    """Without this the window's own "saving puts it back in its own palette"
    note is a lie for a Doom flat."""
    doc = opened_as_truecolour()

    img = flat_doc.document_to_flat(doc)

    assert np.array_equal(img.indices, varied_pixels(Size(16, 16)))


def test_a_flats_transparent_index_goes_back_as_its_own_raw_byte():
    """The same raw-byte rule an indexed flat follows: the alpha-0 entry is an
    ordinary index here, and the losses sentence reads the palette it goes
    back into rather than the live one, which is `None` while truecolour."""
    doc = opened_as_truecolour(palette=make_palette(256, transparent=247))

    assert flat_doc.losses(doc) == (flat_doc.TRANSPARENT_INDEX_LOST,)
    img = flat_doc.document_to_flat(doc)
    assert np.array_equal(img.indices, varied_pixels(Size(16, 16)))


def test_a_flat_that_has_outgrown_its_palette_is_refused_at_save(tmp_path):
    out = tmp_path / "floor.flat"
    out.write_bytes(b"the file that was here")
    doc = opened_as_truecolour()
    doc.layers[0].pixels[3, 3] = (1, 2, 3, 255)

    assert flat_doc.losses(doc) == ()
    with pytest.raises(DoomLumpError) as caught:
        flat_doc.save(doc, out)
    assert str(caught.value) == flat_doc.PALETTE_OUTGROWN_REFUSED
    assert isinstance(caught.value, SaveRefusal)
    assert flat_doc.refusal(doc) is None
    assert out.read_bytes() == b"the file that was here"


def test_an_erased_flat_is_still_refused_at_save():
    """Guard: a flat has no gaps, so an erased pixel (RGB kept under alpha 0)
    is a colour its palette does not hold, unlike a Doom picture's."""
    doc = opened_as_truecolour()
    doc.layers[0].pixels[3, 3] = (11, 246, 5, 0)

    with pytest.raises(DoomLumpError) as caught:
        flat_doc.document_to_flat(doc)
    assert str(caught.value) == flat_doc.PALETTE_OUTGROWN_REFUSED


def test_a_truecolour_flat_with_its_writeback_disarmed_is_still_refused():
    doc = opened_as_truecolour()
    doc.restore_indexed_on_save = False

    assert flat_doc.refusal(doc) == flat_doc.TRUECOLOUR_REFUSED
    with pytest.raises(DoomLumpError, match="convert to indexed"):
        flat_doc.document_to_flat(doc)


def test_an_armed_flat_is_still_refused_at_a_size_doom_does_not_write():
    doc = opened_as_truecolour(Size(20, 10))

    expected = flat_doc.FLAT_SIZE_REFUSED.format(width=20, height=10)
    assert flat_doc.refusal(doc) == expected
    with pytest.raises(DoomLumpError) as caught:
        flat_doc.document_to_flat(doc)
    assert str(caught.value) == expected


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def test_saving_and_loading_round_trips_through_a_real_file(tmp_path):
    out = tmp_path / "floor.flat"
    doc = indexed_doc(Size(64, 64), transparent=None)

    flat_doc.save(doc, out)
    reloaded = flat_doc.load(out)

    assert np.array_equal(reloaded.layers[0].pixels, doc.layers[0].pixels)
    assert not list(tmp_path.glob(".*tmp"))


def test_a_one_layer_animation_names_the_timing_a_flat_drops(tmp_path):
    """A flat has no frames, so one layer's delay or loop count is lost and
    said so, a one-frame APNG's as timing rather than as `acTL, fcTL`; a
    stack and a still GIF's loop 1 are not.

    Revert: drop the `still_timing_loss` append from `flat_doc._write_plan`.
    The delay case comes back without it.
    """
    tf.check_still_timing(
        flat_doc.losses,
        tmp_path,
        names_source_chunks=True,
        indexed=True,
        refusal=flat_doc.refusal,
    )
