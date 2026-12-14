"""Palette tests.

The cases that matter most here are the ones the corpus round-trip gate
cannot see. Byte-identical PLTE/tRNS round-tripping is checked over the
generated corpus's shapes; beyond that, the two-transparent-index and
partial-alpha palettes (both found in real sprite sets) and the trns_length
extension case are pinned by hand-built fixtures, because a corpus file that
merely loads and saves never exercises them.

Immutability is tested directly rather than assumed: the stale-derived-table
bug in the implementation this replaces is the specific defect these tests
exist to prevent.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from daubed.core.palette import LUT_SIZE, Palette


def _rgb_bytes(n: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    return bytes(rng.integers(0, 256, size=n * 3, dtype=np.uint8))


# (palette entries, tRNS length): the shape combinations real files carry.
CORPUS_SHAPES = [(256, 256), (256, 1), (5, None), (2, 2), (10, 3)]


@pytest.mark.parametrize("n,trns_len", CORPUS_SHAPES)
def test_rgb_and_alpha_bytes_round_trip_byte_identically(n, trns_len):
    rgb = _rgb_bytes(n, seed=n)
    trns = (
        bytes(np.random.default_rng(1).integers(0, 256, size=trns_len, dtype=np.uint8))
        if trns_len is not None
        else None
    )
    pal = Palette.from_rgb_bytes(rgb, trns)

    assert len(pal) == n
    assert pal.to_rgb_bytes() == rgb
    assert pal.to_alpha_bytes() == trns
    assert pal.trns_length == trns_len


def test_palette_length_is_never_padded_to_256():
    pal = Palette.from_rgb_bytes(_rgb_bytes(5))
    assert len(pal) == 5
    assert len(pal.to_rgb_bytes()) == 15
    # But the display LUTs are full-size regardless.
    assert pal.lut_premul.shape == (LUT_SIZE,)
    assert pal.lut_straight.shape == (LUT_SIZE, 4)
    assert pal.opaque_lut.shape == (LUT_SIZE,)


def test_alpha_defaults_to_opaque_past_the_trns_length():
    # PNG spec: alpha[i] = trns[i] if i < len(trns) else 255.
    pal = Palette.from_rgb_bytes(_rgb_bytes(6), bytes([0, 128]))
    assert list(pal.alphas) == [0, 128, 255, 255, 255, 255]


def test_single_transparent_index_derivation():
    pal = Palette.from_rgb_bytes(_rgb_bytes(8), bytes([255] * 4 + [0]))
    assert pal.transparent_indices == (4,)
    assert pal.transparent_index == 4


def test_two_transparent_indices_are_both_reported():
    """Mirrors real files with a length-2 tRNS of two zeros,
    the case a scalar transparent_index cannot describe."""
    pal = Palette.from_rgb_bytes(_rgb_bytes(16), bytes([0, 0]))
    assert pal.transparent_indices == (0, 1)
    assert pal.transparent_index == 0
    # The compositing authority knows about both; a `!= transparent_index`
    # test would treat index 1 as opaque and punch a black hole in the image.
    assert not pal.opaque_lut[0]
    assert not pal.opaque_lut[1]
    assert pal.opaque_lut[2]


def test_no_transparent_index_when_no_trns():
    pal = Palette.from_rgb_bytes(_rgb_bytes(4))
    assert pal.transparent_indices == ()
    assert pal.transparent_index is None
    assert pal.to_alpha_bytes() is None
    assert pal.opaque_lut[:4].all()


def test_partial_alpha_is_opaque_for_occlusion_but_carried_in_the_premul_lut():
    """The other real-world shape: a genuine alpha ramp, not a single value.
    'Indexed documents do not blend' is a *stacking* rule, so only alpha == 0
    counts as transparent for occlusion; the ramp is honoured once, in the
    terminal LUT expansion."""
    pal = Palette.from_rgb_bytes(bytes([200, 100, 50] * 3), bytes([0, 128, 255]))
    assert pal.has_partial_alpha
    assert pal.transparent_indices == (0,)  # 128 is not transparent
    assert not pal.opaque_lut[0]
    assert pal.opaque_lut[1]  # partial alpha still occludes
    assert pal.opaque_lut[2]
    # ... and the ramp survives into the display LUT, premultiplied.
    assert (pal.lut_premul[1] >> 24) & 0xFF == 128


def test_lut_premul_hand_computed_for_a_three_entry_palette():
    rgb = bytes([255, 0, 0, 0, 255, 0, 8, 16, 32])
    pal = Palette.from_rgb_bytes(rgb, bytes([255, 0, 128]))

    # Opaque red: alpha 255, no premultiplication effect.
    assert pal.lut_premul[0] == (255 << 24) | (255 << 16)
    # Fully transparent green premultiplies to nothing but keeps alpha 0.
    assert pal.lut_premul[1] == 0
    # alpha 128: round((c * 128) / 255) with round-to-nearest.
    expected_r = (8 * 128 + 127) // 255
    expected_g = (16 * 128 + 127) // 255
    expected_b = (32 * 128 + 127) // 255
    assert pal.lut_premul[2] == (
        (128 << 24) | (expected_r << 16) | (expected_g << 8) | expected_b
    )


def test_luts_are_padded_so_an_out_of_range_index_disappears_rather_than_raising():
    pal = Palette.from_rgb_bytes(_rgb_bytes(5))
    indices = np.array([[0, 200], [4, 255]], dtype=np.uint8)

    gathered = pal.lut_premul[indices]  # must not raise
    assert gathered.shape == (2, 2)
    assert pal.lut_premul[200] == 0
    assert pal.lut_straight[200].tolist() == [0, 0, 0, 0]
    # Padding is non-opaque, so an out-of-range index also does not occlude.
    assert not pal.opaque_lut[200]
    assert not pal.opaque_lut[5]


def test_entries_and_luts_are_read_only():
    pal = Palette.from_rgb_bytes(_rgb_bytes(4))
    assert pal.entries.flags.writeable is False
    assert pal.lut_premul.flags.writeable is False
    assert pal.lut_straight.flags.writeable is False
    assert pal.opaque_lut.flags.writeable is False
    with pytest.raises(ValueError):
        pal.entries[0, 0] = 1


def test_with_entry_returns_a_new_palette_and_leaves_the_original_untouched():
    """The direct regression test for the stale-cache defect in the
    implementation this replaces: editing must not be able to leave an old
    palette's derived tables disagreeing with its entries."""
    pal = Palette.from_rgb_bytes(bytes([1, 2, 3, 4, 5, 6]))
    original_premul = pal.lut_premul.copy()
    original_entries = pal.entries.copy()

    edited = pal.with_entry(0, (255, 0, 0, 255))

    assert edited is not pal
    assert np.array_equal(pal.entries, original_entries)
    assert np.array_equal(pal.lut_premul, original_premul)
    assert edited.entries[0].tolist() == [255, 0, 0, 255]
    assert edited.lut_premul[0] != original_premul[0]


def test_with_entries_changes_several_at_once():
    pal = Palette.from_rgb_bytes(_rgb_bytes(6))
    edited = pal.with_entries({1: (10, 20, 30, 255), 4: (40, 50, 60, 255)})
    assert edited.entries[1].tolist() == [10, 20, 30, 255]
    assert edited.entries[4].tolist() == [40, 50, 60, 255]


def test_with_entry_extends_trns_length_so_new_alpha_survives_a_save():
    """Without the extension, setting alpha at an index past the original
    tRNS length is in memory but never written to the file: silent data
    loss at save, with no error anywhere."""
    pal = Palette.from_rgb_bytes(_rgb_bytes(10), bytes([255, 0]))
    assert pal.trns_length == 2

    edited = pal.with_entry(7, (1, 2, 3, 0))
    assert edited.trns_length == 8
    alpha_bytes = edited.to_alpha_bytes()
    assert alpha_bytes is not None
    assert len(alpha_bytes) == 8
    assert alpha_bytes[7] == 0


def test_with_entry_creates_a_trns_where_there_was_none():
    pal = Palette.from_rgb_bytes(_rgb_bytes(10))
    assert pal.trns_length is None
    edited = pal.with_entry(3, (1, 2, 3, 0))
    assert edited.trns_length == 4
    assert edited.to_alpha_bytes() == bytes([255, 255, 255, 0])


def test_with_entry_never_shrinks_an_existing_trns_length():
    # Preserving the original length is the whole point: trimming trailing
    # 255s would rewrite the common 256-byte tRNS of real files down to 1.
    pal = Palette.from_rgb_bytes(_rgb_bytes(256), bytes([255] * 255 + [0]))
    edited = pal.with_entry(0, (9, 9, 9, 128))
    assert edited.trns_length == 256


def test_dropping_all_alpha_drops_the_trns_entirely():
    pal = Palette.from_rgb_bytes(_rgb_bytes(4), bytes([0, 255, 255, 255]))
    edited = pal.with_entry(0, (1, 2, 3, 255))
    assert edited.trns_length is None
    assert edited.to_alpha_bytes() is None


def test_with_rgb_from_takes_rgb_from_source_and_keeps_own_alpha():
    """The Doom lump load merge: `self` is the placeholder ramp a lump codec
    invents, `source` is the real palette the user picked. RGB moves from
    `source`; alpha, which already encodes the lump's own transparency, must
    survive untouched. The transparent index sits at 247, not 0, so a merge
    that accidentally overwrote alpha at index 0 (the index every other
    fixture in the suite uses) would not be caught here."""
    ramp_entries = np.zeros((256, 4), dtype=np.uint8)
    ramp = np.linspace(0, 255, 256).astype(np.uint8)
    ramp_entries[:, :3] = ramp[:, None]
    ramp_entries[:, 3] = 255
    ramp_entries[247, 3] = 0
    ramp_palette = Palette(entries=ramp_entries, trns_length=248)

    source = Palette.from_rgb_bytes(_rgb_bytes(256, seed=7))

    merged = ramp_palette.with_rgb_from(source)

    assert np.array_equal(merged.entries[:, :3], source.entries[:, :3])
    assert np.array_equal(merged.alphas, ramp_palette.alphas)
    assert merged.alphas[247] == 0
    assert merged.trns_length == ramp_palette.trns_length


def test_with_rgb_from_keeps_its_own_rgb_past_a_too_short_source():
    """A source palette shorter than `self` is a deliberate simplification,
    not a refusal case: indices beyond the source's length keep `self`'s own
    RGB (the ramp's own grey) rather than erroring."""
    self_palette = Palette.from_rgb_bytes(_rgb_bytes(10, seed=1), bytes([255] * 9 + [0]))
    source = Palette.from_rgb_bytes(_rgb_bytes(4, seed=2))

    merged = self_palette.with_rgb_from(source)

    assert np.array_equal(merged.entries[:4, :3], source.entries[:4, :3])
    assert np.array_equal(merged.entries[4:, :3], self_palette.entries[4:, :3])
    assert np.array_equal(merged.alphas, self_palette.alphas)


def test_index_of_returns_the_opaque_index_when_an_rgb_duplicate_is_transparent():
    """The 249-unique-triples-out-of-256 hazard, in miniature: index 0 and
    index 2 share an RGB triple but differ in alpha. Matching on RGB alone
    would hand back the transparent one for an opaque colour."""
    rgb = bytes([10, 20, 30, 99, 99, 99, 10, 20, 30])
    pal = Palette.from_rgb_bytes(rgb, bytes([0]))  # index 0 transparent

    assert pal.index_of((10, 20, 30, 255)) == 2
    assert pal.index_of((10, 20, 30, 0)) == 0
    assert pal.indices_of((10, 20, 30, 255)) == (2,)
    assert pal.index_of((1, 1, 1, 255)) is None


def test_indices_of_returns_every_exact_duplicate():
    rgb = bytes([7, 7, 7] * 3)
    pal = Palette.from_rgb_bytes(rgb)
    assert pal.indices_of((7, 7, 7, 255)) == (0, 1, 2)


def test_equality_and_hash_work_on_ndarray_bearing_frozen_instances():
    a = Palette.from_rgb_bytes(_rgb_bytes(6, seed=3), bytes([0, 255]))
    b = Palette.from_rgb_bytes(_rgb_bytes(6, seed=3), bytes([0, 255]))
    c = Palette.from_rgb_bytes(_rgb_bytes(6, seed=4), bytes([0, 255]))

    assert a == b  # must not raise "truth value of an array is ambiguous"
    assert a != c
    assert hash(a) == hash(b)
    assert len({a, b}) == 1
    assert a != "not a palette"


def test_equality_distinguishes_trns_length():
    rgb = _rgb_bytes(4, seed=5)
    a = Palette.from_rgb_bytes(rgb, bytes([255, 255]))
    b = Palette.from_rgb_bytes(rgb, bytes([255, 255, 255, 255]))
    assert np.array_equal(a.entries, b.entries)
    assert a != b  # same colours, different original tRNS length


def _rgbw_palette(transparent: tuple[int, ...] = (0,)) -> Palette:
    """Index 0 black (transparent by default), 1 red, 2 green, 3 blue - four
    corners of RGB space, so "nearest" always has one clear answer."""
    entries = np.array(
        [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]],
        dtype=np.uint8,
    )
    entries[list(transparent), 3] = 0
    return Palette(entries=entries, trns_length=4)


def test_nearest_indices_picks_the_closest_entry_by_squared_distance():
    pal = _rgbw_palette(transparent=())
    rgb = np.array([[250, 5, 5], [5, 250, 5], [5, 5, 250], [5, 5, 5]], dtype=np.uint8)
    assert np.array_equal(pal.nearest_indices(rgb), [1, 2, 3, 0])


def test_nearest_indices_excludes_transparent_entries_by_default():
    """An opaque source colour must not quantise onto a hole by proximity
    alone - the same reasoning `index_of`'s own docstring gives for matching
    alpha, applied to a nearest search with no exact-match fallback."""
    pal = _rgbw_palette(transparent=(0,))
    # An exact match for the transparent entry (black): with it excluded,
    # the nearest *eligible* entry must win instead of the perfect match.
    black = np.array([[0, 0, 0]], dtype=np.uint8)
    assert pal.nearest_indices(black, exclude_transparent=False)[0] == 0
    assert 0 not in pal.nearest_indices(black, exclude_transparent=True)


def test_nearest_indices_exclude_drops_named_indices_too():
    pal = _rgbw_palette(transparent=())
    red = np.array([[255, 0, 0]], dtype=np.uint8)
    assert pal.nearest_indices(red)[0] == 1
    assert pal.nearest_indices(red, exclude=[1])[0] != 1


def test_nearest_indices_ties_break_toward_the_lowest_index():
    """No stated tie-break in the docstring beyond `argmin`'s own default,
    so this pins the behaviour rather than leaving it to whatever numpy's
    internals happen to do."""
    pal = _rgbw_palette(transparent=())
    origin = np.array([[0, 0, 0]], dtype=np.uint8)  # equidistant from 1, 2, 3
    with_black_excluded = pal.nearest_indices(origin, exclude=[0])
    assert with_black_excluded[0] == 1


def test_nearest_indices_preserves_the_input_shape():
    pal = _rgbw_palette(transparent=())
    rgb = np.zeros((3, 5, 3), dtype=np.uint8)
    rgb[..., 0] = 255  # every pixel red
    result = pal.nearest_indices(rgb)
    assert result.shape == (3, 5)
    assert result.dtype == np.uint8
    assert (result == 1).all()


@pytest.mark.parametrize("block", [3, 16384])
@pytest.mark.parametrize("low, high", [(0, 256), (-40, 300)])
def test_nearest_indices_matches_a_per_pixel_integer_reference(monkeypatch, block, low, high):
    """Blocks, the packed unique and the matrix-product distance are all
    pure refactors: whatever the block size (3 splits every few rows, uneven
    at the end), the answer is the plain per-pixel squared distance's,
    ties included (a coarse palette and repeated colours make plenty).
    Values outside 0..255 take the unpacked path and must agree too."""
    from daubed.core import palette as palette_module

    rng = np.random.default_rng(76)
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, :3] = rng.integers(0, 256, size=(256, 3)) // 32 * 32
    entries[:, 3] = 255
    entries[7, 3] = 0
    pal = Palette(entries=entries, trns_length=256)
    rgb = rng.integers(low, high, size=(23, 31, 3)).astype(np.int32)
    rgb[5:9] = rgb[0]

    candidates = pal.eligible_indices(exclude=[3])
    diff = rgb.reshape(-1, 1, 3).astype(np.int64) - entries[candidates, :3].astype(np.int64)
    expected = candidates[np.argmin((diff * diff).sum(axis=-1), axis=1)].reshape(23, 31)

    monkeypatch.setattr(palette_module, "NEAREST_BLOCK_ROWS", block)
    np.testing.assert_array_equal(pal.nearest_indices(rgb, exclude=[3]), expected)


def test_nearest_indices_refuses_when_every_candidate_is_excluded():
    pal = _rgbw_palette(transparent=(0, 1, 2, 3))
    with pytest.raises(ValueError, match="no palette entry is eligible"):
        pal.nearest_indices(np.zeros((1, 3), dtype=np.uint8))


def test_nearest_indices_refuses_a_non_rgb_shape():
    pal = _rgbw_palette(transparent=())
    with pytest.raises(ValueError, match="3 channels"):
        pal.nearest_indices(np.zeros((2, 4), dtype=np.uint8))


def test_invalid_constructions_are_rejected():
    with pytest.raises(ValueError, match="multiple of 3"):
        Palette.from_rgb_bytes(bytes([1, 2, 3, 4]))
    with pytest.raises(ValueError, match="empty"):
        Palette.from_rgb_bytes(b"")
    with pytest.raises(ValueError, match="not valid PNG"):
        Palette.from_rgb_bytes(_rgb_bytes(2), bytes([0, 0, 0]))
    with pytest.raises(ValueError, match=r"\(N,4\)"):
        Palette(entries=np.zeros((4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="1..256 entries"):
        Palette(entries=np.zeros((300, 4), dtype=np.uint8))


def test_with_entry_rejects_out_of_range_index_and_bad_shape():
    pal = Palette.from_rgb_bytes(_rgb_bytes(4))
    with pytest.raises(IndexError, match="outside"):
        pal.with_entry(9, (1, 2, 3, 4))
    with pytest.raises(ValueError, match="4 values"):
        pal.with_entry(0, (1, 2, 3))


@given(
    n=st.integers(min_value=1, max_value=256),
    trns_len=st.integers(min_value=0, max_value=256),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_property_rgb_and_alpha_bytes_always_round_trip(n, trns_len, seed):
    trns_len = min(trns_len, n)
    rng = np.random.default_rng(seed)
    rgb = bytes(rng.integers(0, 256, size=n * 3, dtype=np.uint8))
    trns = bytes(rng.integers(0, 256, size=trns_len, dtype=np.uint8))

    pal = Palette.from_rgb_bytes(rgb, trns)
    assert pal.to_rgb_bytes() == rgb
    assert pal.to_alpha_bytes() == trns
    # opaque_lut and transparent_indices must always agree with each other.
    for i in pal.transparent_indices:
        assert not pal.opaque_lut[i]
    assert pal.opaque_lut[:n].sum() == n - len(pal.transparent_indices)
