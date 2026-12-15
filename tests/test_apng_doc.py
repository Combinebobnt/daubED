"""The Document <-> APNG bridge: one layer per frame on load, hidden layers
skipped on save, and the loop count and per-frame delay surviving both this
format and a round trip through `.daub`.

Mirrors `tests/test_bmp_doc.py`'s shape: the tests are mostly about the
agreement between what `losses(doc)` promises and what a save actually does,
plus (unique to an animated format) the composed-frame model itself: what a
single-layer save decides must match what a still PNG save would have
decided, since the two are meant to be exactly the same decision.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import apng_doc, daub_doc, formats, gif_doc, png_chunks, png_doc
from daubed.io.apng_codec import decode_frames, encode_frames
from daubed.io.apng_doc import (
    DISPOSAL_RECOMPUTED_WARNING,
    OPACITY_BLEND_LOST,
    document_from_apng,
    document_to_apng,
    losses,
)
from tests import apng_fixtures as fx

SIZE = Size(3, 2)


def make_palette() -> Palette:
    """A transparent index away from 0, per this repo's own test discipline:
    a `np.zeros` blank layer is accidentally correct at index 0, and would
    hide an "everything defaults to the wrong index" class of bug."""
    entries = np.array(
        [
            [10, 10, 10, 255],
            [200, 20, 20, 255],
            [0, 0, 0, 0],
            [20, 200, 20, 255],
        ],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=3)


def indexed_animation_doc(*, hidden: bool = False) -> Document:
    palette = make_palette()
    l1 = Layer(
        pixels=np.full((SIZE.h, SIZE.w), 1, dtype=np.uint8),
        name="Frame 1",
        frame=FrameInfo(delay_ms=120),
    )
    l2 = Layer(
        pixels=np.full((SIZE.h, SIZE.w), 3, dtype=np.uint8),
        name="Frame 2",
        frame=FrameInfo(delay_ms=340),
    )
    layers = [l1, l2]
    if hidden:
        layers.append(
            Layer(
                pixels=np.full((SIZE.h, SIZE.w), 2, dtype=np.uint8),
                name="Hidden",
                visible=False,
                frame=FrameInfo(delay_ms=999),
            )
        )
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=layers, palette=palette, loop_count=4
    )


def rgba_animation_doc() -> Document:
    l1 = Layer(pixels=np.full((SIZE.h, SIZE.w, 4), 30, dtype=np.uint8), name="Frame 1")
    l1.pixels[:, :, 3] = 255
    l2 = Layer(pixels=np.full((SIZE.h, SIZE.w, 4), 200, dtype=np.uint8), name="Frame 2")
    l2.pixels[:, :, 3] = 128
    return Document(
        size=SIZE, kind=PixelKind.RGBA8, layers=[l1, l2], loop_count=0
    )


# ----------------------------------------------------------------------
# document_from_apng
# ----------------------------------------------------------------------


def test_load_builds_one_layer_per_frame_bottom_first_with_delay():
    doc = indexed_animation_doc()
    img = document_to_apng(doc)
    raw = encode_frames(img)
    reloaded = document_from_apng(decode_frames(raw))

    assert len(reloaded.layers) == 2
    assert reloaded.layers[0].name == "Frame 1"
    assert reloaded.layers[1].name == "Frame 2"
    assert reloaded.layers[0].frame.delay_ms == 120
    assert reloaded.layers[1].frame.delay_ms == 340
    assert np.array_equal(reloaded.layers[0].pixels, doc.layers[0].pixels)
    assert np.array_equal(reloaded.layers[1].pixels, doc.layers[1].pixels)


def test_load_carries_loop_count_from_num_plays():
    doc = indexed_animation_doc()
    reloaded = document_from_apng(decode_frames(encode_frames(document_to_apng(doc))))
    assert reloaded.loop_count == 4


# ----------------------------------------------------------------------
# document_to_apng
# ----------------------------------------------------------------------


def test_a_document_with_every_layer_hidden_is_refused(tmp_path):
    doc = indexed_animation_doc()
    for layer in doc.layers:
        layer.visible = False
    assert apng_doc.refusal(doc) == apng_doc.ALL_HIDDEN_REFUSED
    with pytest.raises(png_doc.PngError, match="hidden"):
        apng_doc.save(doc, tmp_path / "a.apng")
    assert list(tmp_path.iterdir()) == []
    assert apng_doc.refusal(indexed_animation_doc(hidden=True)) is None


def test_hidden_layers_are_skipped_on_export():
    doc = indexed_animation_doc(hidden=True)
    img = document_to_apng(doc)
    assert len(img.frames) == 2


def test_single_layer_save_matches_the_still_png_decision():
    """A one-frame document must save through exactly the same colour type,
    bit depth and palette decision a still PNG save of the same document
    would make: `save_flatten` collapses a single visible layer to its own
    pixels either way, so the two codecs are answering the identical
    question.
    """
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((SIZE.h, SIZE.w), 1, dtype=np.uint8), name="L0")],
        palette=make_palette(),
    )
    still = png_doc.document_to_png(doc)
    animated = document_to_apng(doc)
    assert animated.color_type == still.color_type
    assert animated.bit_depth == still.bit_depth
    assert animated.palette == still.palette
    assert animated.trns == still.trns
    assert len(animated.frames) == 1
    assert np.array_equal(animated.frames[0].pixels, still.pixels)


def test_single_layer_save_reuses_png_docs_trns_dropped_warning():
    """A genuine reuse of `document_to_png`, not a coincidentally-matching
    reimplementation: a truecolour source that carried a non-indexed tRNS
    (a case this program never round-trips, see `png_doc.TRNS_DROPPED_WARNING`)
    must append that exact warning here too, the same way a still PNG save
    of the identical document would. `document_to_apng`'s own multi-frame
    path has no equivalent logic, so this only passes if the single-layer
    branch is really calling into `png_doc.document_to_png` rather than
    happening to compute the same colour type and bit depth by coincidence.
    """
    from daubed.core.document import SourceInfo
    from daubed.io.png_doc import TRNS_DROPPED_WARNING

    pixels = np.full((SIZE.h, SIZE.w, 4), 255, dtype=np.uint8)  # fully opaque
    doc = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
        source=SourceInfo(
            color_type=2, bit_depth=8, chunk_order=("tRNS",), ancillary=()
        ),
    )
    animated = document_to_apng(doc)
    assert animated.color_type == 2
    assert TRNS_DROPPED_WARNING.format(color_type=2) in doc.warnings


def test_multiframe_indexed_round_trips_through_the_codec():
    doc = indexed_animation_doc()
    reloaded = document_from_apng(decode_frames(encode_frames(document_to_apng(doc))))
    assert reloaded.kind is PixelKind.INDEX8
    assert reloaded.palette == doc.palette
    assert len(reloaded.layers) == 2
    for original, back in zip(doc.layers, reloaded.layers):
        assert np.array_equal(original.pixels, back.pixels)


def test_multiframe_truecolour_round_trips_through_the_codec():
    doc = rgba_animation_doc()
    reloaded = document_from_apng(decode_frames(encode_frames(document_to_apng(doc))))
    assert reloaded.kind is PixelKind.RGBA8
    assert len(reloaded.layers) == 2
    for original, back in zip(doc.layers, reloaded.layers):
        assert np.array_equal(original.pixels, back.pixels)


def test_loop_count_survives_dot_apng(tmp_path):
    doc = indexed_animation_doc()
    path = tmp_path / "anim.apng"
    apng_doc.save(doc, path)
    reloaded = apng_doc.load(path)
    assert reloaded.loop_count == 4
    assert len(reloaded.layers) == 2
    assert reloaded.layers[0].frame.delay_ms == 120
    assert reloaded.layers[1].frame.delay_ms == 340


def test_loop_count_and_delay_survive_dot_daub(tmp_path):
    """Without the additive `loop_count`/`frame` manifest fields, an
    animation saved to the native format and reopened would silently lose
    every frame's delay and the loop count, which is exactly the loss the
    native format exists to prevent."""
    doc = indexed_animation_doc()
    path = tmp_path / "anim.daub"
    daub_doc.save(doc, path)
    reloaded = daub_doc.load(path)
    assert reloaded.loop_count == 4
    assert len(reloaded.layers) == 2
    assert reloaded.layers[0].frame.delay_ms == 120
    assert reloaded.layers[1].frame.delay_ms == 340
    for original, back in zip(doc.layers, reloaded.layers):
        assert np.array_equal(original.pixels, back.pixels)


def test_formats_save_any_and_load_any_round_trip_apng(tmp_path):
    doc = indexed_animation_doc()
    path = tmp_path / "anim.apng"
    formats.save_any(doc, path)
    reloaded = formats.load_any(path)
    assert len(reloaded.layers) == 2
    assert reloaded.loop_count == 4


# ----------------------------------------------------------------------
# Independent-decoder oracle: a real player, not this codec's own reader.
#
# Every round trip above reloads through `document_from_apng`/`decode_frames`,
# this codec's own reader, so a writer and reader sharing one wrong
# understanding of the format would still agree with each other and pass.
# Pillow decodes an APNG through libpng-derived logic this project did not
# write, so it stands in for "open it in a browser and watch it play" without
# needing an actual browser or a human's eyes.
# ----------------------------------------------------------------------


def test_a_saved_apng_reads_correct_frames_delays_and_loop_through_pillow(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    doc = indexed_animation_doc()
    path = tmp_path / "anim.apng"
    apng_doc.save(doc, path)

    im = Image.open(path)
    assert im.n_frames == 2
    assert im.info["loop"] == 4
    im.seek(0)
    assert im.info["duration"] == 120
    im.seek(1)
    assert im.info["duration"] == 340


def test_a_hidden_layer_is_not_a_frame_confirmed_through_pillow(tmp_path):
    """`test_hidden_layers_are_skipped_on_export` above proves this against
    this codec's own reader; Pillow's frame count is the independent check
    that the hidden layer was never written as a frame at all, not just
    skipped again on the way back in."""
    Image = pytest.importorskip("PIL.Image")
    doc = indexed_animation_doc(hidden=True)
    path = tmp_path / "anim.apng"
    apng_doc.save(doc, path)

    im = Image.open(path)
    assert im.n_frames == 2


# ----------------------------------------------------------------------
# losses()
# ----------------------------------------------------------------------


def test_losses_is_empty_for_a_plain_animation_with_no_special_layers():
    doc = indexed_animation_doc()
    assert losses(doc) == ()


def test_losses_reports_opacity_and_blend_mode_when_a_visible_layer_uses_them():
    doc = rgba_animation_doc()
    doc.layers[0].opacity = 0.5
    assert losses(doc) == (OPACITY_BLEND_LOST,)

    doc2 = rgba_animation_doc()
    doc2.layers[1].blend_mode = BlendMode.MULTIPLY
    assert losses(doc2) == (OPACITY_BLEND_LOST,)


def test_losses_ignores_opacity_and_blend_on_a_hidden_layer():
    """A hidden layer is a skipped frame: what it is set to has no effect on
    the saved file, so it must not be reported as something that would be
    lost."""
    doc = indexed_animation_doc(hidden=True)
    doc.layers[2].opacity = 0.3
    assert losses(doc) == ()


def test_losses_do_not_report_opacity_when_one_visible_layer_bakes_it():
    """One visible layer saves through the still-PNG flatten, which bakes a
    layer at 50 % into alpha 128, so its opacity is not lost.

    Revert: drop the `len(visible) >= 2 and` clause from `apng_doc.losses`.
    The sentence comes back for the one-frame save.
    """
    doc = rgba_animation_doc()
    doc.layers[1].visible = False
    doc.layers[0].opacity = 0.5
    saved = document_to_apng(doc)
    assert len(saved.frames) == 1
    assert int(saved.frames[0].pixels[0, 0, 3]) == 128
    assert OPACITY_BLEND_LOST not in losses(doc)

    doc.layers[0].opacity = 1.0
    doc.layers[0].blend_mode = BlendMode.MULTIPLY
    assert OPACITY_BLEND_LOST not in losses(doc)


def test_a_one_visible_layer_save_reopens_with_its_opacity_baked_into_alpha(tmp_path):
    """The file on disk, not only the in-memory frame, keeps the 50 %. Revert:
    send the one-visible save down the multi-frame branch in
    `document_to_apng`. It writes the layer's own opaque pixels."""
    doc = rgba_animation_doc()
    doc.layers[1].visible = False
    doc.layers[0].opacity = 0.5
    path = tmp_path / "half.apng"
    apng_doc.save(doc, path)

    reloaded = apng_doc.load(path)

    assert len(reloaded.layers) == 1
    alpha = reloaded.layers[0].pixels[:, :, 3]
    assert set(np.unique(alpha).tolist()) == {128}


def test_losses_still_report_opacity_for_a_multiframe_save():
    """Guard: with two visible layers each is its own frame, and a frame
    cannot carry its layer's opacity."""
    doc = rgba_animation_doc()
    doc.layers[0].opacity = 0.5
    assert len(document_to_apng(doc).frames) == 2
    assert losses(doc) == (OPACITY_BLEND_LOST,)


def test_losses_reports_recomputed_disposal_only_when_the_source_was_animated():
    doc = indexed_animation_doc()
    assert losses(doc) == ()

    reloaded = document_from_apng(decode_frames(encode_frames(document_to_apng(doc))))
    assert losses(reloaded) == (DISPOSAL_RECOMPUTED_WARNING,)


def test_an_apng_saved_as_gif_reports_the_recomputed_disposal_too():
    """One predicate answers for both animated targets, so the APNG's own
    disposal is named whichever of the two it is saved as."""
    doc = indexed_animation_doc()
    reloaded = document_from_apng(decode_frames(encode_frames(document_to_apng(doc))))
    assert not reloaded.from_animated_gif
    assert gif_doc.DISPOSAL_RECOMPUTED_WARNING in gif_doc.losses(reloaded)


def _hand_built_apng(frames: int):
    """An APNG straight from the fixture builder, whose `acTL` declares
    `frames`: `document_to_apng` would write a one-layer document as a still."""
    rng = np.random.default_rng(frames)
    data = fx.build_apng(
        3, 2, 8, 3,
        [
            {"pixels": rng.integers(0, 4, size=(2, 3), dtype=np.uint8)}
            for _ in range(frames)
        ],
        palette=bytes(range(12)),
    )
    return document_from_apng(decode_frames(data))


def test_a_single_frame_apng_is_not_reported_as_an_animation_losing_disposal():
    """Matches GIF: with one frame there is nothing inter-frame to lose,
    even though the file carries `acTL`. A two-frame file still warns, for
    both animated targets.

    Revert: drop the `acTL` frame count from `arrived_from_animation`. The
    single-frame file warns again on the chunk types alone.
    """
    still = _hand_built_apng(1)
    assert any(name == "acTL" for name, _ in still.source.ancillary)
    assert DISPOSAL_RECOMPUTED_WARNING not in losses(still)
    assert gif_doc.DISPOSAL_RECOMPUTED_WARNING not in gif_doc.losses(still)

    animated = _hand_built_apng(2)
    assert DISPOSAL_RECOMPUTED_WARNING in losses(animated)
    assert gif_doc.DISPOSAL_RECOMPUTED_WARNING in gif_doc.losses(animated)


def test_a_single_frame_apng_keeps_png_saves_animation_chunk_warning():
    """Guard: plain PNG still names the `acTL` it drops from a one-frame
    APNG. That warning is about the chunks, not about disposal."""
    still = _hand_built_apng(1)
    assert any("acTL" in w for w in png_doc.losses(still))
    # The chunk sentence already says "single still image": not twice.
    assert png_doc.ANIMATION_DATA_LOST not in png_doc.losses(still)


# ----------------------------------------------------------------------
# Save-corruption guard interaction: an animated document saved back to plain .png
# ----------------------------------------------------------------------


def test_an_animated_document_saved_to_plain_png_still_hits_the_corruption_guard(tmp_path):
    """The APNG save-corruption guard fires the same way whether the
    animated document came from a hand-built fixture (`test_png_doc.py`'s own test) or
    from a real animation now flowing through this codec."""
    doc = indexed_animation_doc()
    apng_path = tmp_path / "anim.apng"
    apng_doc.save(doc, apng_path)
    reloaded = apng_doc.load(apng_path)

    png_path = tmp_path / "flat.png"
    formats.save_any(reloaded, png_path)

    assert any("animation chunks" in w for w in reloaded.warnings)
    flattened = formats.load_any(png_path)
    assert len(flattened.layers) == 1


# ----------------------------------------------------------------------
# bKGD / hIST through the multi-frame save branch. A palette *reorder* is the
# one edit where they have an exact answer, so it is remapped rather than
# dropped, the same as the still path.
# ----------------------------------------------------------------------


def _reorderable_animation(
    seed: int = 70, *, hist: bool = True, bkgd_index: int = 3, frames: int = 2
):
    rng = np.random.default_rng(seed)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))  # 16 entries
    extra = [("after_plte", "bKGD", bytes([bkgd_index]))]
    if hist:
        extra.append(
            ("after_plte", "hIST", np.arange(100, 116, dtype=">u2").tobytes())
        )
    data = fx.build_apng(
        4, 4, 8, 3,
        [
            {
                "pixels": rng.integers(0, 16, size=(4, 4), dtype=np.uint8),
                "delay_num": 100,
                "delay_den": 1000,
            }
            for _ in range(frames)
        ],
        palette=palette,
        extra_chunks=tuple(extra),
    )
    return apng_doc.document_from_apng(decode_frames(data)), data


def _saved(doc) -> bytes:
    return encode_frames(document_to_apng(doc))


def _pre_idat_order(data: bytes) -> list[str]:
    order = []
    for chunk in png_chunks.read_chunks(data):
        if chunk.type in ("IDAT", "acTL"):
            break
        if chunk.type != "IHDR":
            order.append(chunk.type)
    return order


def _chunks_of(data: bytes) -> dict[str, bytes]:
    return {c.type: c.data for c in png_chunks.read_chunks(data)}


def _sorted(doc, mode="hue"):
    from daubed.core import palette_sort

    order = palette_sort.sort_order(doc.palette, mode)
    assert commands.reorder_palette(doc, order) != (), "the fixture sorts to itself"
    return order


def test_a_multiframe_reorder_remaps_bkgd_and_permutes_hist_instead_of_dropping_them():
    from daubed.core.palette_reorder import index_lut

    doc, _ = _reorderable_animation()
    assert len(doc.layers) == 2
    before_hist = np.frombuffer(dict(doc.source.ancillary)["hIST"], dtype=">u2")
    order = _sorted(doc)

    saved = _saved(doc)
    assert _pre_idat_order(saved) == ["PLTE", "bKGD", "hIST"]
    chunks = _chunks_of(saved)
    assert chunks["bKGD"] == bytes([int(index_lut(order)[3])])
    assert np.frombuffer(chunks["hIST"], dtype=">u2").tolist() == (
        before_hist[order].tolist()
    )


def test_a_multiframe_malformed_hist_drops_while_a_valid_bkgd_is_still_remapped():
    from daubed.core.palette_reorder import index_lut

    rng = np.random.default_rng(71)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
    data = fx.build_apng(
        4, 4, 8, 3,
        [
            {"pixels": rng.integers(0, 16, size=(4, 4), dtype=np.uint8)}
            for _ in range(2)
        ],
        palette=palette,
        extra_chunks=(
            ("after_plte", "bKGD", bytes([3])),
            ("after_plte", "hIST", b"\x00\x0a"),  # one entry for sixteen
        ),
    )
    doc = document_from_apng(decode_frames(data))
    order = _sorted(doc)

    saved = _saved(doc)
    assert "hIST" not in _pre_idat_order(saved)
    assert _chunks_of(saved)["bKGD"] == bytes([int(index_lut(order)[3])])


def test_a_multiframe_reorder_followed_by_a_recolour_drops_both():
    """The carried order is stale once the palette is no longer a permutation
    of the loaded one; the save re-derives and compares rather than trusting
    the hint, so this falls back to the drop."""
    doc, _ = _reorderable_animation(seed=72)
    _sorted(doc)
    commands.set_palette(doc, doc.palette.with_entry(1, (9, 9, 9, 255)))

    order = _pre_idat_order(_saved(doc))
    assert "bKGD" not in order
    assert "hIST" not in order


def test_an_untouched_multiframe_apng_keeps_bkgd_and_hist_verbatim():
    """The survival half: a plain save carries both, byte for byte. Not
    discriminating on its own, since today's drop never fires here either."""
    doc, original = _reorderable_animation(seed=73)

    saved = _saved(doc)
    assert _pre_idat_order(saved) == ["PLTE", "bKGD", "hIST"]
    for name in ("bKGD", "hIST"):
        assert _chunks_of(saved)[name] == _chunks_of(original)[name]


def test_an_untouched_multiframe_apng_keeps_other_ancillary_chunks_and_their_order():
    """Guards the positional chunk_order/ancillary pairing against the
    animation markers `decode_frames` appends to both."""
    rng = np.random.default_rng(74)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
    original = fx.build_apng(
        4, 4, 8, 3,
        [
            {"pixels": rng.integers(0, 16, size=(4, 4), dtype=np.uint8)}
            for _ in range(2)
        ],
        palette=palette,
        extra_chunks=(
            ("before_plte", "sRGB", bytes([0])),
            ("after_plte", "tEXt", b"Comment\x00hello"),
        ),
    )
    doc = document_from_apng(decode_frames(original))

    saved = _saved(doc)
    assert _pre_idat_order(saved) == _pre_idat_order(original)
    assert _pre_idat_order(saved) == ["sRGB", "PLTE", "tEXt"]
    for name in ("sRGB", "tEXt"):
        assert _chunks_of(saved)[name] == _chunks_of(original)[name]


def test_an_untouched_multiframe_apng_keeps_a_chunk_between_plte_and_trns():
    """The spec only orders tRNS after PLTE and before the image data, so a
    chunk between them stays there. A multi-frame save places the palette
    markers on its own, apart from the single-image path."""
    rng = np.random.default_rng(76)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
    original = fx.build_apng(
        4, 4, 8, 3,
        [
            {"pixels": rng.integers(0, 16, size=(4, 4), dtype=np.uint8)}
            for _ in range(2)
        ],
        palette=palette,
        trns=bytes([0, 128, 255, 255]),
        extra_chunks=(("between_plte_trns", "tEXt", b"Comment\x00between"),),
    )
    assert _pre_idat_order(original) == ["PLTE", "tEXt", "tRNS"]
    doc = document_from_apng(decode_frames(original))
    assert len(doc.layers) == 2

    assert _pre_idat_order(_saved(doc)) == ["PLTE", "tEXt", "tRNS"]


def test_a_multiframe_writeback_save_of_an_untouched_file_keeps_both_verbatim():
    """The writeback path writes `writebacks[0].palette` while `doc.palette`
    is None; comparing `doc.palette` would read it as a palette edit and drop
    both chunks from a file nothing has touched."""
    doc, original = _reorderable_animation(seed=75)
    commands.convert_to_rgba(doc, restore_on_save=True)
    assert doc.kind is PixelKind.RGBA8

    saved = _saved(doc)
    for name in ("bKGD", "hIST"):
        assert _chunks_of(saved)[name] == _chunks_of(original)[name]


def test_each_frame_comes_back_on_the_indices_it_arrived_on(tmp_path):
    """APNG writes one frame per layer, so it can name which layer a buffer is
    and get that frame's remembered indices back. The palette here holds one
    RGBA twice and both frames sit on the *higher* of the pair, which
    first-match-wins would silently rewrite to the lower one."""
    entries = np.array(
        [
            [10, 10, 10, 255],
            [200, 20, 20, 255],
            [0, 0, 0, 0],  # transparent, deliberately not index 0
            [20, 200, 20, 255],
            [200, 20, 20, 255],  # a duplicate of index 1, all four channels
        ],
        dtype=np.uint8,
    )
    palette = Palette(entries=entries, trns_length=5)
    frames = [
        np.array([[4, 2, 0], [3, 4, 2]], dtype=np.uint8),
        np.array([[2, 4, 3], [4, 0, 2]], dtype=np.uint8),
    ]
    doc = Document(
        size=Size(3, 2),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=frames[0].copy(), name="f0", frame=FrameInfo(delay_ms=100)),
            Layer(pixels=frames[1].copy(), name="f1", frame=FrameInfo(delay_ms=100)),
        ],
        palette=palette,
        loop_count=0,
    )
    commands.convert_to_rgba(doc, restore_on_save=True)

    path = tmp_path / "frames.png"
    apng_doc.save(doc, path)
    reloaded = apng_doc.load(path)

    assert reloaded.kind is PixelKind.INDEX8
    for layer, original in zip(reloaded.layers, frames):
        np.testing.assert_array_equal(layer.pixels, original)


def test_the_resolution_field_is_authoritative_for_an_apng_too():
    """A second call site rather than a wrapper: `apng_doc` reuses
    `png_doc._rebuild_slots` and `_apply_resolution` directly, so the
    resolution field lands twice and needs asserting twice."""
    import struct
    from fractions import Fraction

    from daubed.core.resolution import Resolution, ResolutionUnit
    from daubed.io import apng_codec, png_chunks

    rng = np.random.default_rng(11)
    palette = bytes(rng.integers(0, 256, size=16 * 3, dtype=np.uint8))
    data = fx.build_apng(
        4, 4, 8, 3,
        [{"pixels": rng.integers(0, 16, size=(4, 4), dtype=np.uint8)} for _ in range(2)],
        palette=palette,
        extra_chunks=(("before_plte", "pHYs", struct.pack(">IIB", 2835, 2835, 1)),),
    )
    doc = document_from_apng(apng_codec.decode_frames(data))
    assert doc.resolution == Resolution(
        x=Fraction(2835), y=Fraction(2835), unit=ResolutionUnit.METRE
    )

    doc.resolution = Resolution(
        x=Fraction(11811), y=Fraction(5906), unit=ResolutionUnit.METRE
    )
    reencoded = apng_codec.encode_frames(document_to_apng(doc))
    chunks = {c.type: c.data for c in png_chunks.read_chunks(reencoded)}
    assert chunks["pHYs"] == struct.pack(">IIB", 11811, 5906, 1)


# ----------------------------------------------------------------------
# The multi-frame branch shares the still path's save-time consequences:
# the colour-type warning (and clearing a stale one), the tRNS-dropped
# warning, and the channel guard, all through `png_doc._save_consequences`.
# ----------------------------------------------------------------------


def _colour_dependent_animation(seed: int = 80, *, frames: int = 2):
    """An indexed animation carrying all three chunks a colour type change
    drops, opened the way the truecolour-open preference opens it."""
    rng = np.random.default_rng(seed)
    palette = bytes(rng.integers(0, 256, size=48, dtype=np.uint8))
    data = fx.build_apng(
        4, 4, 8, 3,
        [
            {"pixels": rng.integers(0, 16, size=(4, 4), dtype=np.uint8)}
            for _ in range(frames)
        ],
        palette=palette,
        extra_chunks=(
            ("before_plte", "sBIT", bytes([8, 8, 8])),
            ("after_plte", "bKGD", bytes([3])),
            ("after_plte", "hIST", np.arange(100, 116, dtype=">u2").tobytes()),
        ),
    )
    return document_from_apng(decode_frames(data))


def _painted_off_palette(doc):
    commands.convert_to_rgba(doc, restore_on_save=True)
    for layer in doc.layers:
        layer.pixels[0, 0] = (1, 2, 3, 255)
        layer.touch()
    return doc


def test_a_multiframe_colour_type_change_states_exactly_what_it_dropped():
    doc = _painted_off_palette(_colour_dependent_animation())
    img = document_to_apng(doc)

    assert img.color_type == 2
    expected = (
        f"{png_doc.COLOUR_TYPE_CHANGED_PREFIX}3 to 2; dropped bKGD, hIST, sBIT "
        "(their meaning depends on it)"
    )
    assert expected in doc.warnings
    assert not any(t in w for w in doc.warnings for t in ("acTL", "fcTL", "fdAT"))
    assert not {"bKGD", "hIST", "sBIT"} & set(img.chunk_order)


def test_a_multiframe_save_clears_a_stale_colour_type_warning():
    doc = _painted_off_palette(_colour_dependent_animation(seed=81))
    document_to_apng(doc)
    assert any(w.startswith(png_doc.COLOUR_TYPE_CHANGED_PREFIX) for w in doc.warnings)

    doc.history.undo(doc)
    assert document_to_apng(doc).color_type == 3
    assert not any(
        w.startswith(png_doc.COLOUR_TYPE_CHANGED_PREFIX) for w in doc.warnings
    )


def _carried_trns_truecolour(frames: int, *, source_type: int = 2) -> Document:
    from daubed.core.document import SourceInfo

    pixels = np.full((SIZE.h, SIZE.w, 4), 255, dtype=np.uint8)  # fully opaque
    return Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy(), name=f"L{i}") for i in range(frames)],
        source=SourceInfo(
            color_type=source_type, bit_depth=8, chunk_order=("tRNS",), ancillary=()
        ),
    )


def test_a_multiframe_save_reuses_png_docs_trns_dropped_warning_once():
    """The two-layer twin of the single-layer test above, plus the dedup."""
    doc = _carried_trns_truecolour(2)
    message = png_doc.TRNS_DROPPED_WARNING.format(color_type=2)

    assert document_to_apng(doc).color_type == 2
    assert message in doc.warnings
    document_to_apng(doc)
    assert doc.warnings.count(message) == 1


def test_the_multiframe_channel_guard_names_the_frame(monkeypatch):
    """Unreachable without a broken writeback, which is the future mistake it
    exists for: colour type 3 paired with three-channel arrays."""
    from types import SimpleNamespace

    doc = rgba_animation_doc()
    fake = SimpleNamespace(
        palette=make_palette(),
        bit_depth=8,
        indices=np.zeros((SIZE.h, SIZE.w, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(apng_doc, "writeback_to_source_palette", lambda *a, **k: fake)
    with pytest.raises(png_chunks.PngError, match="frame 0: colour type 3 needs 1 channels, got 3"):
        document_to_apng(doc)


def _twin(case: str, frames: int) -> Document:
    if case == "carried tRNS on truecolour":
        doc = _carried_trns_truecolour(frames)
    else:
        doc = _colour_dependent_animation(seed=82, frames=frames)
        for layer in doc.layers[1:]:
            layer.pixels[...] = doc.layers[0].pixels
            layer.touch()
        if case == "reorder":
            _sorted(doc)
        elif case == "colour type change":
            _painted_off_palette(doc)
    doc.warnings.clear()
    return doc


@pytest.mark.parametrize(
    "case", ["untouched", "reorder", "colour type change", "carried tRNS on truecolour"]
)
def test_one_frame_and_two_identical_frames_make_the_same_decisions(case):
    """The anti-recurrence test: the still path and the multi-frame branch
    reach their colour type differently, so everything after it must agree."""
    one_doc, two_doc = _twin(case, 1), _twin(case, 2)
    one, two = document_to_apng(one_doc), document_to_apng(two_doc)

    assert len(one.frames) == 1 and len(two.frames) == 2
    assert two.color_type == one.color_type
    assert two.bit_depth == one.bit_depth
    assert two.chunk_order == one.chunk_order
    assert two.ancillary == one.ancillary
    assert two_doc.warnings == one_doc.warnings


# ----------------------------------------------------------------------
# Greyscale: every frame written back as greyscale while all are still grey
# ----------------------------------------------------------------------

GREY_SBIT, GREY_BKGD = bytes([4]), bytes([0, 9])


def _grey_frames(color_type: int, bit_depth: int, frames: int, *, seed: int = 90):
    rng = np.random.default_rng(seed)
    if color_type == 4:
        shape, top = (SIZE.h, SIZE.w, 2), 256
    else:
        shape, top = (SIZE.h, SIZE.w), 1 << bit_depth
    return [rng.integers(0, top, size=shape, dtype=np.uint8) for _ in range(frames)]


def _grey_apng(color_type: int, bit_depth: int, frames: list, *, chunks: bool = False):
    extra = (
        (("before_plte", "sBIT", GREY_SBIT), ("before_plte", "bKGD", GREY_BKGD))
        if chunks
        else ()
    )
    raw = fx.build_apng(
        SIZE.w, SIZE.h, bit_depth, color_type, [{"pixels": p} for p in frames],
        extra_chunks=extra,
    )
    return decode_frames(raw)


def _grey_doc(color_type: int, bit_depth: int, frames: int = 2, **kwargs) -> Document:
    frame_list = _grey_frames(color_type, bit_depth, frames)
    return document_from_apng(_grey_apng(color_type, bit_depth, frame_list, **kwargs))


def _save_and_decode(doc: Document):
    return decode_frames(encode_frames(document_to_apng(doc)))


def _paint(layer: Layer, rgba) -> None:
    layer.pixels[0, 0] = rgba
    layer.touch()


def _colour_type_warned(doc: Document) -> bool:
    return any(w.startswith(png_doc.COLOUR_TYPE_CHANGED_PREFIX) for w in doc.warnings)


@pytest.mark.parametrize(
    "color_type,bit_depth", [(0, 1), (0, 2), (0, 4), (0, 8), (4, 8)]
)
def test_an_untouched_multiframe_greyscale_apng_round_trips_bit_exact(color_type, bit_depth):
    source = _grey_apng(color_type, bit_depth, _grey_frames(color_type, bit_depth, 2))
    doc = document_from_apng(source)
    assert doc.kind is PixelKind.RGBA8
    assert not doc.warnings  # no import warning: nothing is lost any more

    saved = _save_and_decode(doc)
    assert (saved.color_type, saved.bit_depth) == (color_type, bit_depth)
    assert len(saved.frames) == 2
    for got, want in zip(saved.frames, source.frames):
        assert np.array_equal(got.pixels, want.pixels)
    assert not _colour_type_warned(doc)


def test_one_coloured_frame_saves_the_whole_greyscale_animation_as_rgb():
    doc = _grey_doc(0, 8)
    _paint(doc.layers[1], (200, 10, 10, 255))

    assert _save_and_decode(doc).color_type == 2
    assert _colour_type_warned(doc)


def test_partial_alpha_in_one_frame_saves_the_greyscale_animation_as_grey_alpha():
    doc = _grey_doc(0, 8)
    _paint(doc.layers[1], (40, 40, 40, 128))

    saved = _save_and_decode(doc)
    assert (saved.color_type, saved.bit_depth) == (4, 8)
    assert saved.frames[1].pixels[0, 0].tolist() == [40, 128]
    assert _colour_type_warned(doc)


def test_an_opaque_grey_alpha_animation_painted_with_colour_keeps_its_alpha_channel():
    """Type 4 goes to 6, never 2: the opaque content does not get to narrow
    away the alpha channel the file arrived with."""
    doc = _grey_doc(4, 8)
    for layer in doc.layers:
        layer.pixels[:, :, 3] = 255
        layer.touch()
    _paint(doc.layers[0], (200, 10, 10, 255))

    assert _save_and_decode(doc).color_type == 6


def test_one_frame_needing_8_bits_promotes_every_frame_and_drops_sbit_and_bkgd():
    """IHDR has one bit depth, so a level only frame 1 holds decides frame 0's
    depth too; the depth-relative chunks go with the promotion."""
    source = _grey_apng(0, 4, _grey_frames(0, 4, 2), chunks=True)
    doc = document_from_apng(source)
    _paint(doc.layers[1], (100, 100, 100, 255))  # not a multiple of 17

    saved = _save_and_decode(doc)
    assert (saved.color_type, saved.bit_depth) == (0, 8)
    assert np.array_equal(saved.frames[0].pixels, source.frames[0].pixels * 17)
    assert saved.frames[1].pixels[0, 0] == 100
    assert not {"sBIT", "bKGD"} & set(saved.chunk_order)


def test_a_4_bit_greyscale_animation_keeps_sbit_and_bkgd_while_every_level_fits():
    doc = _grey_doc(0, 4, chunks=True)
    _paint(doc.layers[1], (170, 170, 170, 255))  # level 10

    saved = _save_and_decode(doc)
    assert (saved.color_type, saved.bit_depth) == (0, 4)
    assert saved.frames[1].pixels[0, 0] == 10
    carried = {c.type: c.data for c in saved.ancillary}
    assert carried["sBIT"] == GREY_SBIT
    assert carried["bKGD"] == GREY_BKGD


def _grey_twin(case: str, frames: int) -> Document:
    """The same frame repeated, so the one-frame twin is the same picture."""
    frame = _grey_frames(0, 4, 1, seed=91)[0]
    doc = document_from_apng(_grey_apng(0, 4, [frame] * frames, chunks=True))
    if case == "greyscale promoted":
        for layer in doc.layers:
            _paint(layer, (100, 100, 100, 255))
    elif case == "greyscale painted with colour":
        for layer in doc.layers:
            _paint(layer, (200, 10, 10, 255))
    doc.warnings.clear()
    return doc


@pytest.mark.parametrize(
    "case", ["greyscale untouched", "greyscale promoted", "greyscale painted with colour"]
)
def test_one_frame_and_two_identical_greyscale_frames_make_the_same_decisions(case):
    """The greyscale leg of the anti-recurrence test above."""
    one_doc, two_doc = _grey_twin(case, 1), _grey_twin(case, 2)
    one, two = document_to_apng(one_doc), document_to_apng(two_doc)

    assert len(one.frames) == 1 and len(two.frames) == 2
    assert two.color_type == one.color_type
    assert two.bit_depth == one.bit_depth
    assert np.array_equal(two.frames[0].pixels, one.frames[0].pixels)
    assert two.chunk_order == one.chunk_order
    assert two.ancillary == one.ancillary
    assert two_doc.warnings == one_doc.warnings


# ----------------------------------------------------------------------
# Chunks after the image data
# ----------------------------------------------------------------------

_TEXT = b"Comment\x00after the frames"


def _apng_with_text_after() -> Document:
    rng = np.random.default_rng(5)
    data = fx.build_apng(
        3, 2, 8, 3,
        [{"pixels": rng.integers(0, 4, size=(2, 3), dtype=np.uint8)} for _ in range(2)],
        palette=bytes(range(12)),
        extra_chunks=(("after_idat", "tEXt", _TEXT),),
    )
    return document_from_apng(decode_frames(data))


def _types_after_idat(data: bytes) -> list[str]:
    types = [c.type for c in png_chunks.read_chunks(data)]
    last = max(i for i, t in enumerate(types) if t in ("IDAT", "fdAT"))
    return types[last + 1 :]


def test_an_apng_saved_as_a_still_keeps_text_after_idat_and_drops_animation():
    still = png_doc.document_to_png(_apng_with_text_after())
    data = png_doc.encode(still)
    types = [c.type for c in png_chunks.read_chunks(data)]
    assert not {"acTL", "fcTL", "fdAT"} & set(types)
    assert _types_after_idat(data) == ["tEXt", "IEND"]


def test_an_apng_reduced_to_one_visible_layer_keeps_text_after_idat():
    """The only path through `_without_animation_markers` that carries chunks:
    the stripped source must keep the IDAT marker."""
    doc = _apng_with_text_after()
    doc.layers[1].visible = False
    data = encode_frames(document_to_apng(doc))
    assert _types_after_idat(data) == ["tEXt", "IEND"]
    assert [c.data for c in png_chunks.read_chunks(data) if c.type == "tEXt"] == [_TEXT]
