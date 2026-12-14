"""Remapping an indexed image onto another palette by nearest colour.

The headline property is that transparency is carried by index, never by
colour: every hole in the source is still a hole in the result, at the same
number, whatever colour the new palette happens to hold there. Most fixtures
here put the transparent index at 5 rather than 0, since a blank `np.zeros`
buffer is accidentally correct when the hole is at 0.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import palette_remap, palette_reorder
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette

SIZE = Size(6, 4)
HOLE = 5


def make_palette(n: int = 8) -> Palette:
    """Distinct colours, transparent at index 5."""
    entries = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        entries[i] = (i * 30 % 256, 255 - (i * 20 % 256), i * 7 % 256, 255)
    entries[HOLE, 3] = 0
    return Palette(entries=entries, trns_length=HOLE + 1)


def opaque_palette(n: int, seed: int = 3) -> Palette:
    """A palette with no tRNS at all, the shape a PLAYPAL read from a WAD has."""
    rng = np.random.default_rng(seed)
    entries = np.full((n, 4), 255, dtype=np.uint8)
    entries[:, :3] = rng.integers(0, 256, size=(n, 3), dtype=np.uint8)
    return Palette(entries=entries, trns_length=None)


def make_doc(
    pixels=None, *, palette: Palette | None = None, save_bit_depth: int = 8
) -> Document:
    palette = palette if palette is not None else make_palette()
    if pixels is None:
        rng = np.random.default_rng(17)
        pixels = rng.integers(0, len(palette), size=(SIZE.h, SIZE.w), dtype=np.uint8)
    pixels = np.asarray(pixels, dtype=np.uint8)
    return Document(
        size=Size(pixels.shape[1], pixels.shape[0]),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels.copy(), name="L0")],
        palette=palette,
        save_bit_depth=save_bit_depth,
    )


def rendered(pixels: np.ndarray, palette: Palette) -> bytes:
    """What a viewer shows: premultiplied, so every hole reads the same
    whatever RGB the palette keeps behind its alpha 0."""
    return palette.lut_premul[pixels].tobytes()


# ----------------------------------------------------------------------
# Transparency is structural
# ----------------------------------------------------------------------


def test_no_opaque_pixel_lands_on_the_hole_even_when_its_colour_is_nearest():
    """The target's entry 5 is exactly source colour 2, and its entry 2 is far
    away, so a search that did not exclude the carrier would send every pixel
    on 2 into the hole."""
    source = make_palette()
    entries = np.full((8, 4), 255, dtype=np.uint8)
    entries[:, :3] = (250, 250, 250)
    entries[HOLE, :3] = source.entries[2, :3]
    entries[2, :3] = (0, 0, 0)
    entries[7, :3] = source.entries[2, :3] + np.array([0, 0, 40], dtype=np.uint8)
    target = Palette(entries=entries, trns_length=None)
    doc = make_doc([[2, 2, HOLE], [HOLE, 2, 0]])

    result = palette_remap.remap(doc, target)
    assert result is not None
    out = result.layers[0].pixels
    palette = result.scalars.palette

    assert palette.alphas[HOLE] == 0
    np.testing.assert_array_equal(out == HOLE, doc.layers[0].pixels == HOLE)
    was_opaque = doc.palette.opaque_lut[doc.layers[0].pixels]
    assert palette.opaque_lut[out][was_opaque].all()


def test_the_transparency_table_grows_to_cover_the_carrier():
    """A PLAYPAL has `trns_length=None`. Setting the carrier's alpha without
    growing the table is correct in memory and loses the hole in the file."""
    doc = make_doc()
    target = opaque_palette(256)
    assert target.trns_length is None

    result = palette_remap.remap(doc, target)
    assert result is not None
    palette = result.scalars.palette
    assert palette.trns_length is not None
    assert palette.trns_length >= HOLE + 1
    assert palette.to_alpha_bytes()[HOLE] == 0


def test_a_stray_index_in_use_keeps_its_number_and_stays_a_hole():
    """Index 200 is past the end of an 8-entry palette, so it renders
    transparent today; it must not collapse onto entry 0."""
    doc = make_doc([[0, 200], [3, 200]])
    assert palette_remap.carrier_indices(doc) == (HOLE, 200)

    result = palette_remap.remap(doc, opaque_palette(256))
    assert result is not None
    out = result.layers[0].pixels
    assert out[0, 1] == 200
    assert out[1, 1] == 200
    assert not result.scalars.palette.opaque_lut[200]
    assert result.lut[200] == 200


def test_every_carrier_keeps_its_own_number():
    entries = make_palette().entries.copy()
    entries[1, 3] = 0
    source = Palette(entries=entries, trns_length=HOLE + 1)
    doc = make_doc([[1, HOLE, 0]], palette=source)

    result = palette_remap.remap(doc, opaque_palette(16))
    assert result is not None
    out = result.layers[0].pixels
    assert out[0, 0] == 1
    assert out[0, 1] == HOLE
    assert result.scalars.palette.transparent_indices == (1, HOLE)


def test_a_stability_match_never_lands_on_a_hole_the_target_already_has():
    """Index 3 has the same RGB in both palettes, but the target's 3 is
    transparent, so keeping the pixel's number would punch a hole."""
    source = make_palette()
    entries = source.entries.copy()
    entries[:, 3] = 255
    entries[3, 3] = 0
    target = Palette(entries=entries, trns_length=4)
    doc = make_doc([[3, 3, 0]])

    result = palette_remap.remap(doc, target)
    assert result is not None
    out = result.layers[0].pixels
    assert out[0, 0] != 3
    assert result.scalars.palette.opaque_lut[out[0, 0]]


# ----------------------------------------------------------------------
# The save bit depth
# ----------------------------------------------------------------------


def test_a_four_bit_document_widens_onto_a_full_palette():
    source = opaque_palette(16, seed=5)
    pixels = np.arange(16, dtype=np.uint8).reshape(2, 8)
    doc = make_doc(pixels, palette=source, save_bit_depth=4)
    assert doc.required_bit_depth() == 4

    result = palette_remap.remap(doc, opaque_palette(256))
    assert result is not None
    assert result.scalars.save_bit_depth == 8


def test_an_eight_bit_document_never_narrows_onto_a_short_palette():
    source = opaque_palette(256, seed=5)
    pixels = np.arange(0, 256, 8, dtype=np.uint8).reshape(4, 8)
    doc = make_doc(pixels, palette=source, save_bit_depth=8)

    result = palette_remap.remap(doc, opaque_palette(16))
    assert result is not None
    assert int(result.layers[0].pixels.max()) < 16
    assert result.scalars.save_bit_depth == 8


# ----------------------------------------------------------------------
# Scalars
# ----------------------------------------------------------------------


def test_the_carried_palette_order_is_cleared():
    doc = make_doc()
    doc.palette_order_since_load = (1, 0, 2, 3, 4, 5, 6, 7)

    result = palette_remap.remap(doc, opaque_palette(256))
    assert result is not None
    assert result.scalars.palette_order_since_load is None


# ----------------------------------------------------------------------
# A permuted palette: same picture, different numbers
# ----------------------------------------------------------------------


def test_a_permuted_target_keeps_the_picture_and_moves_the_indices():
    """Both halves at once: an identical picture alone would also pass if the
    remap moved nothing, and moved indices alone would pass a scramble."""
    doc = make_doc()
    order = np.array([3, 0, 7, 1, 6, HOLE, 2, 4], dtype=np.intp)
    target = palette_reorder.permuted_palette(doc.palette, order)
    before = rendered(save_flatten(doc), doc.palette)

    result = palette_remap.remap(doc, target)
    assert result is not None
    after = Document(
        size=doc.size,
        kind=doc.kind,
        layers=result.layers,
        palette=result.scalars.palette,
        save_bit_depth=result.scalars.save_bit_depth,
    )
    assert rendered(save_flatten(after), after.palette) == before
    assert not np.array_equal(result.layers[0].pixels, doc.layers[0].pixels)


# ----------------------------------------------------------------------
# Duplicate colours, as a real Doom palette has them
# ----------------------------------------------------------------------


def playpal_like() -> Palette:
    """256 entries with twelve byte-identical pairs, the later twin of each
    pair duplicating an earlier one, and a transparent 247 whose RGB also
    duplicates an opaque entry."""
    entries = np.full((256, 4), 255, dtype=np.uint8)
    for i in range(256):
        entries[i, :3] = (i, (i * 7) % 256, (i * 13) % 256)
    for k in range(12):
        entries[200 + k, :3] = entries[10 + k, :3]
    entries[247, :3] = entries[30, :3]
    entries[247, 3] = 0
    return Palette(entries=entries, trns_length=256)


def test_an_edited_copy_of_the_same_palette_moves_only_the_edited_entry():
    source = playpal_like()
    edited = source.entries.copy()
    edited[:, 3] = 255
    edited[100, :3] = (1, 2, 3)
    target = Palette(entries=edited, trns_length=None)

    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    doc = make_doc(pixels, palette=source)

    result = palette_remap.remap(doc, target)
    assert result is not None
    out = result.layers[0].pixels
    moved = np.flatnonzero((out != pixels).ravel())
    assert moved.tolist() == [100]


def test_remapping_onto_the_identical_palette_is_a_no_op():
    doc = make_doc()
    assert palette_remap.remap(doc, doc.palette) is None
    assert palette_remap.remap(doc, doc.palette, dither=100) is None


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


def test_a_hole_past_the_end_of_the_new_palette_is_refused():
    entries = np.full((256, 4), 255, dtype=np.uint8)
    entries[200, 3] = 0
    source = Palette(entries=entries, trns_length=201)
    doc = make_doc([[0, 200]], palette=source)

    with pytest.raises(palette_remap.RemapRefused, match="index 200"):
        palette_remap.remap(doc, opaque_palette(16))


def test_a_target_with_nowhere_for_opaque_colour_is_refused():
    """A one-entry target whose only entry is the carrier: the nearest search
    raises `ValueError`, which must reach the caller as a refusal."""
    entries = make_palette().entries.copy()
    entries[HOLE, 3] = 255
    entries[0, 3] = 0
    source = Palette(entries=entries, trns_length=1)
    doc = make_doc([[0, 1]], palette=source)
    target = Palette(entries=np.array([[9, 9, 9, 255]], dtype=np.uint8))

    with pytest.raises(palette_remap.RemapRefused):
        palette_remap.remap(doc, target)


def test_a_truecolour_document_is_refused():
    doc = Document(
        size=Size(1, 1),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((1, 1, 4), dtype=np.uint8))],
        palette=None,
    )
    with pytest.raises(ValueError):
        palette_remap.remap(doc, opaque_palette(16))


# ----------------------------------------------------------------------
# Shape of the answer
# ----------------------------------------------------------------------


def test_the_index_luts_are_one_plane_repeated_when_undithered():
    source = make_palette()
    target = opaque_palette(256)
    luts = palette_remap.index_luts(source, target, (HOLE,))
    assert luts.shape == (8, 8, 256)
    assert luts.dtype == np.uint8
    assert (luts == luts[0, 0]).all()
    np.testing.assert_array_equal(luts[0, 0, 8:], np.arange(8, 256, dtype=np.uint8))


def test_the_remap_carries_the_undithered_lut_and_its_warning():
    doc = make_doc()
    result = palette_remap.remap(doc, opaque_palette(256))
    assert result is not None
    assert result.lut.shape == (256,)
    np.testing.assert_array_equal(
        result.layers[0].pixels, result.lut[doc.layers[0].pixels]
    )
    assert palette_remap.RENUMBERED_WARNING in result.warnings


def test_replacement_layers_are_new_objects_keeping_their_uid_and_scalars():
    doc = make_doc()
    layer = doc.layers[0]
    layer.visible = False
    layer.locked = True
    layer.opacity = 0.5
    layer.blend_mode = BlendMode.MULTIPLY

    result = palette_remap.remap(doc, opaque_palette(256))
    assert result is not None
    new = result.layers[0]
    assert new is not layer
    assert new.pixels is not layer.pixels
    assert new.uid == layer.uid
    assert (new.name, new.visible, new.locked) == (layer.name, False, True)
    assert (new.opacity, new.blend_mode) == (0.5, BlendMode.MULTIPLY)


def test_the_source_document_is_not_mutated():
    doc = make_doc()
    palette_before = doc.palette
    pixels_before = doc.layers[0].pixels.copy()

    palette_remap.remap(doc, opaque_palette(256))

    assert doc.palette is palette_before
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels_before)


# ----------------------------------------------------------------------
# Ordered dither
# ----------------------------------------------------------------------


def grey_palette(levels, *, pad_to: int | None = None) -> Palette:
    """Opaque greys, optionally padded to `pad_to` with repeats of the first,
    the way a short palette saved as a full PLAYPAL-sized block looks."""
    levels = list(levels)
    if pad_to is not None:
        levels += [levels[0]] * (pad_to - len(levels))
    entries = np.full((len(levels), 4), 255, dtype=np.uint8)
    entries[:, :3] = np.array(levels, dtype=np.uint8)[:, None]
    return Palette(entries=entries, trns_length=None)


def flat_doc(grey: int, *, size: int = 16) -> Document:
    """A flat field of one grey, on index 0 of a two-entry source whose other
    entry is a far-off colour, so no stability match applies to index 0."""
    entries = np.array([[grey, grey, grey, 255], [255, 0, 255, 255]], dtype=np.uint8)
    source = Palette(entries=entries, trns_length=None)
    return make_doc(np.zeros((size, size), dtype=np.uint8), palette=source)


def mean_grey(result) -> float:
    return float(result.scalars.palette.entries[result.layers[0].pixels, 0].mean())


def test_zero_dither_is_the_undithered_search_in_every_cell():
    source = opaque_palette(64, seed=11)
    target = grey_palette(range(0, 256, 9))
    expected = target.nearest_indices(source.entries[:, :3])

    luts = palette_remap.index_luts(source, target, (), dither=0)
    assert (luts == luts[0, 0]).all()
    np.testing.assert_array_equal(luts[0, 0, :64], expected)

    doc = make_doc(
        np.random.default_rng(2).integers(0, 64, size=(16, 16), dtype=np.uint8),
        palette=source,
    )
    result = palette_remap.remap(doc, target, dither=0)
    assert result is not None
    np.testing.assert_array_equal(
        result.layers[0].pixels, expected[doc.layers[0].pixels]
    )


def test_spread_is_the_median_nonzero_nearest_neighbour_gap():
    assert palette_remap.spread(grey_palette(range(0, 256, 17))) == pytest.approx(
        17 * np.sqrt(3)
    )
    padded = grey_palette(range(0, 256, 17), pad_to=256)
    assert palette_remap.spread(padded) == pytest.approx(17 * np.sqrt(3))


def test_spread_falls_back_when_there_is_no_gap_to_measure():
    assert palette_remap.spread(grey_palette([40])) == palette_remap.FALLBACK_SPREAD
    assert palette_remap.spread(grey_palette([40] * 9)) == palette_remap.FALLBACK_SPREAD


def test_a_target_padded_with_duplicates_still_dithers():
    """240 of 256 entries repeat entry 0, so a plain median of the
    nearest-neighbour gaps is 0 and would switch dither off entirely."""
    target = grey_palette(range(0, 256, 17), pad_to=256)
    result = palette_remap.remap(flat_doc(42), target, dither=100)
    assert result is not None
    assert np.unique(result.layers[0].pixels).size > 1


def test_a_flat_colour_dithers_across_the_document():
    target = grey_palette([100, 112])
    result = palette_remap.remap(flat_doc(106), target, dither=100)
    assert result is not None
    pixels = result.layers[0].pixels
    assert set(np.unique(pixels).tolist()) == {0, 1}
    # Anchored to the document, so the pattern repeats every eight pixels.
    np.testing.assert_array_equal(pixels[:8, :8], pixels[8:, 8:])


def test_a_dithered_flat_field_keeps_its_mean_colour():
    """A colour exactly halfway between two neighbours: a centred offset
    splits it about evenly, an uncentred one pushes nearly every cell up."""
    result = palette_remap.remap(flat_doc(106), grey_palette([100, 112]), dither=100)
    assert result is not None
    assert mean_grey(result) == pytest.approx(106, abs=1.0)


def test_sub_step_offsets_round_symmetrically_rather_than_truncate():
    """Neighbours one channel step either side: correct rounding sends as many
    cells up as down, truncation sends every negative offset down and none up."""
    result = palette_remap.remap(flat_doc(100), grey_palette([99, 100, 101]), dither=100)
    assert result is not None
    pixels = result.layers[0].pixels
    assert set(np.unique(pixels).tolist()) == {0, 1, 2}
    assert mean_grey(result) == pytest.approx(100, abs=0.25)


def test_dither_never_lands_on_a_hole_or_moves_a_carrier():
    doc = make_doc(
        np.random.default_rng(4).integers(0, 8, size=(16, 16), dtype=np.uint8)
    )
    target = grey_palette(range(0, 256, 4))
    result = palette_remap.remap(doc, target, dither=100)
    assert result is not None
    out = result.layers[0].pixels
    source_pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(out == HOLE, source_pixels == HOLE)
    assert result.scalars.palette.opaque_lut[out[source_pixels != HOLE]].all()


def test_dither_does_not_move_an_unchanged_colour_off_its_number():
    source = playpal_like()
    edited = source.entries.copy()
    edited[:, 3] = 255
    edited[100, :3] = (1, 2, 3)
    target = Palette(entries=edited, trns_length=None)
    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)

    result = palette_remap.remap(make_doc(pixels, palette=source), target, dither=100)
    assert result is not None
    moved = np.unique(pixels[result.layers[0].pixels != pixels])
    assert moved.tolist() == [100]


def test_the_remap_lut_stays_undithered_when_the_layers_dither():
    doc = flat_doc(106)
    target = grey_palette([100, 112])
    result = palette_remap.remap(doc, target, dither=100)
    undithered = palette_remap.remap(doc, target, dither=0)
    assert result is not None and undithered is not None
    np.testing.assert_array_equal(result.lut, undithered.lut)
    assert not np.array_equal(result.layers[0].pixels, undithered.layers[0].pixels)


# ----------------------------------------------------------------------
# Error diffusion
# ----------------------------------------------------------------------


@pytest.mark.parametrize("method", ["floyd-steinberg", "atkinson"])
def test_diffusion_keeps_the_hole_a_hole_on_its_own_number(method):
    """Transparent at 5, not 0, onto an all-opaque 256-colour target.

    Revert: leave the carriers out of the barriers. The hole's pixels are
    then diffused like any others and land on opaque entries."""
    pixels = np.random.default_rng(8).integers(0, 8, size=(24, 24), dtype=np.uint8)
    pixels[6:12, 6:12] = HOLE
    doc = make_doc(pixels)

    result = palette_remap.remap(doc, opaque_palette(256), method=method, dither=100)

    assert result is not None
    out = result.layers[0].pixels
    np.testing.assert_array_equal(out == HOLE, pixels == HOLE)
    assert result.scalars.palette.entries[HOLE, 3] == 0
    assert result.scalars.palette.opaque_lut[out[pixels != HOLE]].all()


@pytest.mark.parametrize("method", ["floyd-steinberg", "atkinson"])
def test_diffusion_does_not_move_an_unchanged_colour_off_its_number(method):
    """The duplicate-bearing palette the ordered dither is held to, with one
    entry edited: only the pixel on that entry moves. Its error is aimed at
    neighbours whose colour did not change, which are barriers.

    Revert: leave the stable indices out of the barriers. The later twin of
    each duplicate pair moves to the earlier one, and the edited pixel's
    error moves its neighbours."""
    source = playpal_like()
    edited = source.entries.copy()
    edited[:, 3] = 255
    edited[100, :3] = (1, 2, 3)
    target = Palette(entries=edited, trns_length=None)
    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)

    result = palette_remap.remap(
        make_doc(pixels, palette=source), target, method=method, dither=100
    )

    assert result is not None
    moved = np.unique(pixels[result.layers[0].pixels != pixels])
    assert moved.tolist() == [100]


def test_a_diffused_pixel_lands_on_the_palette_index_not_its_candidate_position():
    """The target swaps the colours at 6 and 7, so neither is stable, and the
    hole at 5 is not a candidate: a colour found at candidate position 6 is
    palette index 7.

    Revert: use the candidate positions as palette indices. Both land one
    lower, the one meant for 6 on the hole itself."""
    source = make_palette()
    swapped = source.entries.copy()
    swapped[[6, 7]] = swapped[[7, 6]]
    swapped[:, 3] = 255
    target = Palette(entries=swapped, trns_length=None)
    pixels = np.array([[6, 7, 6, 7], [7, 6, 7, 6]], dtype=np.uint8)

    result = palette_remap.remap(
        make_doc(pixels, palette=source), target, method="floyd-steinberg", dither=100
    )

    assert result is not None
    np.testing.assert_array_equal(result.layers[0].pixels, 13 - pixels)


@pytest.mark.parametrize("method", ["ordered", "floyd-steinberg", "atkinson"])
def test_a_target_with_nowhere_for_opaque_colour_is_refused_before_any_pixel_work(
    method,
):
    """The same refusal for every method, from `precheck` and so from `remap`.

    Revert: drop the "every entry excluded" refusal from `precheck`. The
    search raises a raw `ValueError` instead of a refusal the UI can show."""
    entries = make_palette().entries.copy()
    entries[HOLE, 3] = 255
    entries[0, 3] = 0
    source = Palette(entries=entries, trns_length=1)
    doc = make_doc([[0, 1]], palette=source)
    target = Palette(entries=np.array([[9, 9, 9, 255]], dtype=np.uint8))

    with pytest.raises(palette_remap.RemapRefused, match="nowhere to go"):
        palette_remap.precheck(doc, target)
    with pytest.raises(palette_remap.RemapRefused, match="nowhere to go"):
        palette_remap.remap(doc, target, method=method, dither=100)


def test_precheck_answers_the_no_op_and_the_result_palette():
    doc = make_doc()
    assert palette_remap.precheck(doc, doc.palette) is None
    target = opaque_palette(16)
    checked = palette_remap.precheck(doc, target)
    assert checked == palette_remap.remap(doc, target).scalars.palette


@pytest.mark.parametrize("method", ["none", "floyd-steinberg", "atkinson"])
def test_no_dither_or_zero_amount_is_the_undithered_remap(method):
    """`"none"` ignores the amount, and any method at 0 is the plain LUT."""
    doc = flat_doc(106)
    target = grey_palette([100, 112])
    plain = palette_remap.remap(doc, target, dither=0)
    amount = 100 if method == "none" else 0

    result = palette_remap.remap(doc, target, method=method, dither=amount)

    np.testing.assert_array_equal(result.layers[0].pixels, plain.layers[0].pixels)


@pytest.mark.parametrize("method", ["floyd-steinberg", "atkinson"])
def test_a_diffused_flat_field_mixes_both_neighbours_and_keeps_its_mean(method):
    doc = flat_doc(106, size=32)
    target = grey_palette([100, 112])

    result = palette_remap.remap(doc, target, method=method, dither=100)

    out = result.layers[0].pixels
    assert set(np.unique(out).tolist()) == {0, 1}
    if method == "floyd-steinberg":
        # Atkinson drops a quarter of the error by design, so only FS keeps it.
        assert abs(mean_grey(result) - 106) < 1.0
    np.testing.assert_array_equal(result.lut, palette_remap.remap(doc, target).lut)


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="unknown dither method"):
        palette_remap.remap(make_doc(), opaque_palette(16), method="serpentine")


def _two_layer_doc():
    rng = np.random.default_rng(12)
    doc = make_doc(rng.integers(0, 8, size=(10, 14), dtype=np.uint8))
    doc.layers.append(
        Layer(pixels=rng.integers(0, 8, size=(10, 14), dtype=np.uint8), name="L1")
    )
    doc.layers[1].visible = False
    return doc


def test_diffusion_reports_every_layer_as_one_run_and_remaps_hidden_ones():
    from daubed.core.error_diffusion import FLOYD_STEINBERG, step_count
    from daubed.core.progress import RecordingProgress

    doc = _two_layer_doc()
    progress = RecordingProgress()

    result = palette_remap.remap(
        doc, opaque_palette(64), method="floyd-steinberg", dither=100,
        progress=progress,
    )

    total = 2 * step_count(10, 14, FLOYD_STEINBERG)
    done = [call[0] for call in progress.calls]
    assert done == sorted(done)
    assert {call[1] for call in progress.calls} == {total}
    assert done[-1] == total
    assert not np.array_equal(result.layers[1].pixels, doc.layers[1].pixels)


def test_a_cancel_in_the_second_layer_leaves_the_document_untouched():
    from daubed.core.error_diffusion import FLOYD_STEINBERG, step_count
    from daubed.core.progress import CancelAfter, Cancelled

    doc = _two_layer_doc()
    palette_before = doc.palette
    before = [layer.pixels.copy() for layer in doc.layers]
    progress = CancelAfter(step_count(10, 14, FLOYD_STEINBERG) + 3)

    with pytest.raises(Cancelled):
        palette_remap.remap(
            doc, opaque_palette(64), method="floyd-steinberg", dither=100,
            progress=progress,
        )

    assert doc.palette is palette_before
    for layer, pixels in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, pixels)
