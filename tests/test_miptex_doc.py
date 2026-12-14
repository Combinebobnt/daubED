"""The Document <-> Quake MIPTEX bridge: what a load produces, what a save
writes, and what `losses` promises about the difference.

The fence tests put the transparent index at 255 with a pixel at index 0
beside it, so a loader that reserved index 0 (the usual first guess) or
rewrote indices instead of setting alpha fails rather than passing by
accident.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.geometry import Point, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import formats, miptex_doc
from daubed.io.miptex_codec import MipTexError, decode_miptex
from daubed.io.refusal import SaveRefusal
from tests import timing_fixtures as tf
from tests.miptex_fixtures import build_miptex, flatten_rows, pattern_rows, reference_mip


def make_palette(transparent: tuple[int, ...] = (), partial: int | None = None) -> Palette:
    entries = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        entries[i] = (i * 11 % 256, (255 - i * 9) % 256, i * 5 % 256, 255)
    for i in transparent:
        entries[i, 3] = 0
    if partial is not None:
        entries[partial, 3] = 128
    has_trns = bool(transparent) or partial is not None
    return Palette(entries=entries, trns_length=256 if has_trns else None)


def indexed_doc(size: Size, palette: Palette | None = None, pixels=None) -> Document:
    if pixels is None:
        pixels = np.array(pattern_rows(size.w, size.h), dtype=np.uint8)
    return Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array(pixels, dtype=np.uint8), name="Background")],
        palette=palette if palette is not None else make_palette(),
        save_bit_depth=8,
    )


def opened_as_truecolour(size: Size = Size(16, 16), palette: Palette | None = None) -> Document:
    """An indexed texture put through the conversion opening one as truecolour
    runs, so it is armed and remembers its indices."""
    doc = indexed_doc(size, palette)
    commands.convert_to_rgba(doc, restore_on_save=True)
    assert doc.kind is PixelKind.RGBA8 and doc.restore_indexed_on_save
    return doc


# ----------------------------------------------------------------------
# Round trip
# ----------------------------------------------------------------------


def test_load_then_save_reproduces_a_standard_lump_byte_for_byte(tmp_path):
    rows = pattern_rows(64, 32, seed=9)
    source = tmp_path / "brick1_4.mip"
    source.write_bytes(build_miptex(b"brick1_4", rows))

    doc = miptex_doc.load(source)
    out = tmp_path / "out" / "brick1_4.mip"
    out.parent.mkdir()
    miptex_doc.save(doc, out)

    assert doc.warnings == []
    assert np.array_equal(doc.layers[0].pixels, np.array(rows, dtype=np.uint8))
    assert out.read_bytes() == source.read_bytes()


def test_a_load_is_indexed_on_an_opaque_placeholder_ramp_needing_a_palette(tmp_path):
    path = tmp_path / "wall.mip"
    path.write_bytes(build_miptex(b"wall", pattern_rows(16, 16)))
    doc = miptex_doc.load(path)

    assert miptex_doc.NEEDS_PALETTE_ATTACH is True
    assert doc.kind is PixelKind.INDEX8
    assert len(doc.palette) == 256
    assert (doc.palette.alphas == 255).all()
    assert doc.offsets is None


def test_save_regenerates_mips_from_the_edited_image(tmp_path):
    """The mips in the saved file follow the document, not the file it came
    from: an edit to mip 0 shows up, point-sampled, in mips 1 to 3."""
    rows = pattern_rows(32, 32, seed=2)
    path = tmp_path / "edit.mip"
    path.write_bytes(build_miptex(b"edit", rows))
    doc = miptex_doc.load(path)
    doc.layers[0].pixels[8, 8] = 200
    rows[8][8] = 200

    miptex_doc.save(doc, path)

    data = path.read_bytes()
    assert data == build_miptex(b"edit", rows)
    assert flatten_rows(reference_mip(rows, 3))[1 * 4 + 1] == 200


def _through_the_window(monkeypatch, palette_answer: str = ""):
    """Answer the lump palette prompt with `palette_answer` (empty cancels) and
    record any message box, which unpatched would abort the process."""
    from PyQt5.QtWidgets import QMessageBox

    from daubed.ui import main_window

    boxes = []
    monkeypatch.setattr(
        main_window.QFileDialog, "getOpenFileName", lambda *a, **k: (palette_answer, "")
    )
    for name in ("question", "critical"):
        monkeypatch.setattr(
            QMessageBox, name, staticmethod(lambda _p, t, *a, **k: boxes.append(t))
        )
    return boxes


def test_a_sixty_four_square_texture_saved_from_the_window_reopens_identical(
    window, tmp_path, monkeypatch
):
    boxes = _through_the_window(monkeypatch)
    doc = indexed_doc(Size(64, 64))
    window._adopt_document(doc, None, append=True)
    path = tmp_path / "wall.mip"

    assert window._write_to(path) is True
    assert window.load_path(path) is True

    assert boxes == []
    assert window.document is not doc
    assert window.document.kind is PixelKind.INDEX8
    assert np.array_equal(window.document.layers[0].pixels, doc.layers[0].pixels)


# ----------------------------------------------------------------------
# Fence textures: index 255, and only for a `{` name
# ----------------------------------------------------------------------


def test_a_fence_texture_loads_with_index_255_transparent_and_nothing_else(tmp_path):
    rows = [[255 if (x + y) % 2 else 0 for x in range(16)] for y in range(16)]
    path = tmp_path / "{grate.mip"
    path.write_bytes(build_miptex(b"{grate", rows))

    doc = miptex_doc.load(path)

    assert doc.palette.transparent_indices == (255,)
    assert doc.palette.alphas[0] == 255
    assert np.array_equal(doc.layers[0].pixels, np.array(rows, dtype=np.uint8))


def test_index_255_is_opaque_in_a_texture_whose_name_is_not_a_fence(tmp_path):
    rows = [[255] * 16 for _ in range(16)]
    path = tmp_path / "plain.mip"
    path.write_bytes(build_miptex(b"plain", rows))

    doc = miptex_doc.load(path)

    assert doc.palette.transparent_indices == ()


def test_a_fence_texture_round_trips_under_its_own_name(tmp_path):
    rows = [[255 if x < 8 else 3 for x in range(16)] for _ in range(32)]
    path = tmp_path / "{grate.mip"
    path.write_bytes(build_miptex(b"{grate", rows))

    doc = miptex_doc.load(path)
    miptex_doc.save(doc, path)

    assert decode_miptex(path.read_bytes()).name == b"{grate"
    assert path.read_bytes() == build_miptex(b"{grate", rows)


def _palette_lmp(tmp_path):
    """Quake's own palette file shape: 768 raw RGB bytes, named `.lmp`."""
    path = tmp_path / "palette.lmp"
    path.write_bytes(bytes(c for i in range(256) for c in (i, 255 - i, (i * 7) % 256)))
    return path


def test_a_texture_opened_in_the_window_takes_the_palette_lmp_it_is_offered(
    window, tmp_path, monkeypatch
):
    rows = pattern_rows(16, 16, seed=4)
    path = tmp_path / "wall.mip"
    path.write_bytes(build_miptex(b"wall", rows))
    palette = _palette_lmp(tmp_path)
    boxes = _through_the_window(monkeypatch, str(palette))

    assert window.load_path(path) is True

    document = window.document
    assert boxes == []
    assert document.kind is PixelKind.INDEX8
    assert document.palette.entries[:, :3].tobytes() == palette.read_bytes()
    assert document.palette.transparent_indices == ()
    assert np.array_equal(document.layers[0].pixels, np.array(rows, dtype=np.uint8))


def test_a_fence_texture_opened_in_the_window_displays_255_as_see_through(
    window, tmp_path, monkeypatch
):
    """With a real palette attached, which carries no alpha of its own: 255
    must stay a hole on the canvas and nothing else may become one."""
    rows = [[255 if (x + y) % 2 else 0 for x in range(16)] for y in range(16)]
    path = tmp_path / "{grate.mip"
    path.write_bytes(build_miptex(b"{grate", rows))
    _through_the_window(monkeypatch, str(_palette_lmp(tmp_path)))

    assert window.load_path(path) is True

    assert window.document.palette.transparent_indices == (255,)
    compositor = window.canvas.compositor
    compositor.composite()
    alpha = compositor._buffer.array >> 24
    fence = np.array(rows) == 255
    assert (alpha[fence] == 0).all()
    assert (alpha[~fence] == 255).all()


# ----------------------------------------------------------------------
# Name handling
# ----------------------------------------------------------------------


def test_the_saved_name_is_the_file_stem_cut_to_fifteen_bytes(tmp_path):
    path = tmp_path / "a_very_long_texture_name.mip"
    miptex_doc.save(indexed_doc(Size(16, 16)), path)

    assert decode_miptex(path.read_bytes()).name == b"a_very_long_tex"


def test_a_load_says_so_when_the_stored_name_differs_from_the_file_name(tmp_path):
    path = tmp_path / "renamed.mip"
    path.write_bytes(build_miptex(b"*water1", pattern_rows(16, 16)))

    doc = miptex_doc.load(path)

    assert doc.warnings == [miptex_doc.NAME_DIFFERS_WARNING.format(name="*water1")]


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


@pytest.mark.parametrize("size", [Size(24, 16), Size(16, 24), Size(8, 8), Size(64, 65)])
def test_a_size_that_is_not_a_multiple_of_sixteen_is_refused_in_a_sentence(tmp_path, size):
    doc = indexed_doc(size)
    expected = miptex_doc.SIZE_REFUSED.format(width=size.w, height=size.h)

    assert miptex_doc.refusal(doc) == expected
    path = tmp_path / "bad.mip"
    with pytest.raises(MipTexError) as caught:
        miptex_doc.save(doc, path)
    assert str(caught.value) == expected
    assert not path.exists()


def test_a_multiple_of_sixteen_in_both_directions_is_accepted():
    assert miptex_doc.losses(indexed_doc(Size(16, 48))) == ()
    assert miptex_doc.refusal(indexed_doc(Size(16, 48))) is None


def test_a_truecolour_document_is_refused_not_quantised():
    doc = Document(
        size=Size(16, 16),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((16, 16, 4), dtype=np.uint8), name="Background")],
    )
    assert miptex_doc.refusal(doc) == miptex_doc.TRUECOLOUR_REFUSED
    with pytest.raises(MipTexError):
        miptex_doc.document_to_miptex(doc, b"x")


def test_saving_a_twenty_square_image_from_the_window_shows_one_refusal_box(
    window, tmp_path, monkeypatch, save_refusal_prompt
):
    """The OK-only refusal, not a failed-write error and not a Save prompt."""
    boxes = _through_the_window(monkeypatch)
    window._adopt_document(indexed_doc(Size(20, 20)), None, append=True)
    path = tmp_path / "odd.mip"

    assert window._write_to(path) is False

    assert boxes == []
    assert len(save_refusal_prompt.asked) == 1
    title, text = save_refusal_prompt.asked[0]
    assert title == "Cannot save as Quake MIPTEX"
    assert miptex_doc.SIZE_REFUSED.format(width=20, height=20)[1:] in text
    assert not path.exists()


# ----------------------------------------------------------------------
# losses
# ----------------------------------------------------------------------


def test_losses_are_empty_for_an_opaque_indexed_texture():
    assert miptex_doc.losses(indexed_doc(Size(16, 16))) == ()


def test_losses_name_offsets_and_png_metadata():
    doc = indexed_doc(Size(16, 16))
    doc.offsets = Point(3, 4)
    doc.source = SourceInfo(
        color_type=3, bit_depth=8, ancillary=(("tEXt", b"k\0v"), ("grAb", b"\0" * 8))
    )

    assert miptex_doc.losses(doc) == (
        miptex_doc.OFFSETS_LOST,
        miptex_doc.METADATA_LOST.format(chunks="tEXt"),
    )


def test_a_lone_transparent_255_gets_the_naming_condition_only():
    doc = indexed_doc(Size(16, 16), make_palette(transparent=(255,)))
    assert miptex_doc.losses(doc) == (miptex_doc.FENCE_NAME_CONDITION,)


def test_a_transparent_index_other_than_255_is_reported_lost():
    doc = indexed_doc(Size(16, 16), make_palette(transparent=(247,)))
    assert miptex_doc.losses(doc) == (
        miptex_doc.TRANSPARENT_INDEX_LOST.format(indices="247"),
    )


def test_more_than_one_transparent_index_and_partial_alpha_are_reported():
    doc = indexed_doc(Size(16, 16), make_palette(transparent=(0, 255), partial=5))
    assert miptex_doc.losses(doc) == (
        miptex_doc.PARTIAL_ALPHA_LOST,
        miptex_doc.MULTIPLE_TRANSPARENT_LOST,
        miptex_doc.TRANSPARENT_INDEX_LOST.format(indices="0"),
        miptex_doc.FENCE_NAME_CONDITION,
    )


def test_losses_never_flattens(monkeypatch):
    """`losses` runs on every save, so it answers from the document alone."""
    armed = opened_as_truecolour(palette=make_palette(transparent=(255,)))

    def refuse(*args, **kwargs):
        raise AssertionError("losses flattened the document")

    monkeypatch.setattr(miptex_doc, "save_flatten", refuse)
    monkeypatch.setattr(miptex_doc, "writeback_to_source_palette", refuse)
    miptex_doc.losses(indexed_doc(Size(16, 16), make_palette(transparent=(255,))))
    miptex_doc.losses(indexed_doc(Size(24, 16)))
    assert miptex_doc.losses(armed) == (miptex_doc.FENCE_NAME_CONDITION,)


def test_the_plan_the_dialog_reads_is_the_plan_the_encoder_writes():
    for doc in (
        indexed_doc(Size(16, 16), make_palette(transparent=(0, 255), partial=5)),
        opened_as_truecolour(),
        opened_as_truecolour(palette=make_palette(transparent=(247, 255))),
    ):
        plan_without_flat = miptex_doc._write_plan(doc)
        plan_with_flat = miptex_doc._write_plan(doc, save_flatten(doc))
        assert plan_without_flat.drops == plan_with_flat.drops
        assert plan_without_flat.refusal is plan_with_flat.refusal is None


# ----------------------------------------------------------------------
# The writeback into a source palette
# ----------------------------------------------------------------------


def test_a_texture_opened_as_truecolour_saves_back_onto_its_own_indices(tmp_path):
    """Without this the window's own "saving puts it back in its own palette"
    note is a lie for a MIPTEX texture. Fence palette, so index 255 is the
    transparent one and it has to come back as itself."""
    rows = pattern_rows(32, 16, seed=4)
    rows[0][0], rows[0][1] = 255, 0
    doc = indexed_doc(Size(32, 16), make_palette(transparent=(255,)), rows)
    commands.convert_to_rgba(doc, restore_on_save=True)

    path = tmp_path / "{grate.mip"
    miptex_doc.save(doc, path)

    assert path.read_bytes() == build_miptex(b"{grate", rows)


def test_a_texture_that_has_outgrown_its_palette_is_refused_at_save(tmp_path):
    path = tmp_path / "wall.mip"
    path.write_bytes(b"the file that was here")
    doc = opened_as_truecolour()
    doc.layers[0].pixels[2, 2] = (1, 2, 3, 255)

    assert miptex_doc.losses(doc) == ()
    with pytest.raises(MipTexError) as caught:
        miptex_doc.save(doc, path)
    assert str(caught.value) == miptex_doc.PALETTE_OUTGROWN_REFUSED
    assert isinstance(caught.value, SaveRefusal)
    assert miptex_doc.refusal(doc) is None
    assert path.read_bytes() == b"the file that was here"


def test_a_truecolour_texture_with_its_writeback_disarmed_is_still_refused():
    doc = opened_as_truecolour()
    doc.restore_indexed_on_save = False

    assert miptex_doc.refusal(doc) == miptex_doc.TRUECOLOUR_REFUSED
    with pytest.raises(MipTexError, match="convert to indexed"):
        miptex_doc.document_to_miptex(doc, b"x")


def test_an_armed_texture_is_still_refused_at_a_size_quake_cannot_mip():
    doc = opened_as_truecolour(Size(24, 16))

    expected = miptex_doc.SIZE_REFUSED.format(width=24, height=16)
    assert miptex_doc.refusal(doc) == expected
    with pytest.raises(MipTexError) as caught:
        miptex_doc.document_to_miptex(doc, b"x")
    assert str(caught.value) == expected


def test_an_armed_textures_losses_read_the_palette_it_goes_back_into():
    doc = opened_as_truecolour(palette=make_palette(transparent=(247, 255)))

    assert miptex_doc.losses(doc) == (
        miptex_doc.MULTIPLE_TRANSPARENT_LOST,
        miptex_doc.TRANSPARENT_INDEX_LOST.format(indices="247"),
        miptex_doc.FENCE_NAME_CONDITION,
    )


def test_mip_is_registered_and_does_not_claim_another_formats_extension():
    assert formats.codec_for("texture.mip") is miptex_doc
    assert formats.format_name_for("texture.mip") == "Quake MIPTEX"


def test_a_one_layer_animation_names_the_timing_a_miptex_drops(tmp_path):
    """A MIPTEX lump has no frames, so one layer's delay or loop count is
    lost and said so, a one-frame APNG's as timing rather than as `acTL,
    fcTL`; a stack and a still GIF's loop 1 are not.

    Revert: drop the `still_timing_loss` append from `miptex_doc._write_plan`.
    The delay case comes back without it.
    """
    tf.check_still_timing(
        miptex_doc.losses,
        tmp_path,
        names_source_chunks=True,
        indexed=True,
        refusal=miptex_doc.refusal,
    )
