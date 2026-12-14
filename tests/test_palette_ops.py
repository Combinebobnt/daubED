"""Pure palette-space operations: index counting and HSL entry shifts.

No Qt, no document mutation: `core/palette_ops.py` hands back plain arrays
and change dicts for a caller to apply through `Palette.with_entries`.
"""

from __future__ import annotations

import numpy as np

from daubed.core import palette_ops
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from tests.hue_saturation_reference import apply_perceptual

SIZE = Size(4, 3)


def _indexed_document(layers: int = 2) -> Document:
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 255]],
        dtype=np.uint8,
    )
    palette = Palette(entries=entries)
    rng = np.random.default_rng(3)
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        palette=palette,
        layers=[
            Layer(
                pixels=rng.integers(0, len(entries), size=(SIZE.h, SIZE.w), dtype=np.uint8),
                name=f"Layer {i}",
            )
            for i in range(layers)
        ],
    )


def test_index_counts_agrees_with_a_naive_per_pixel_count():
    doc = _indexed_document(layers=2)
    counts = palette_ops.index_counts(doc)

    naive = np.zeros(len(doc.palette), dtype=np.int64)
    for layer in doc.layers:
        for value in layer.pixels.ravel():
            naive[int(value)] += 1

    np.testing.assert_array_equal(counts, naive)


def test_index_counts_is_empty_for_a_truecolour_document():
    doc = _indexed_document(layers=1)
    doc.kind = PixelKind.RGBA8
    doc.palette = None
    assert palette_ops.index_counts(doc).size == 0


def test_shifted_entries_never_touches_alpha():
    entries = np.array(
        [
            [0, 0, 0, 0],  # fully transparent
            [10, 20, 30, 128],  # partial alpha
            [255, 128, 0, 255],  # opaque
        ],
        dtype=np.uint8,
    )
    changes = palette_ops.shifted_entries(
        entries, [0, 1, 2], hue=90, saturation=20, lightness=-10
    )
    for index, rgba in changes.items():
        assert rgba[3] == entries[index][3]


def test_set_entries_sets_every_named_index_to_the_same_colour():
    entries = np.array([[0, 0, 0, 0], [1, 1, 1, 255], [2, 2, 2, 255]], dtype=np.uint8)
    changes = palette_ops.set_entries(entries, [0, 2], (10, 20, 30, 200))
    assert changes == {0: (10, 20, 30, 200), 2: (10, 20, 30, 200)}


#: Transparent at 5, inside the marked run 2..9, not at 0 where a
#: zero-filled buffer would be accidentally correct.
RAMP_HOLE = 5


def _ramp_palette() -> np.ndarray:
    entries = np.full((12, 4), 255, dtype=np.uint8)
    entries[:, 0] = np.arange(12) * 20
    entries[RAMP_HOLE, 3] = 0
    entries[7, 3] = 128
    return entries


def test_a_ramp_keeps_every_entrys_own_alpha_including_the_hole():
    """Revert: lerp alpha too (both ends are opaque). The hole at 5 turns
    opaque and punches a pixel back into the image."""
    entries = _ramp_palette()
    run = list(range(2, 10))

    changes = palette_ops.ramped_entries(entries, run, (0, 0, 0), (250, 250, 250))

    assert changes[RAMP_HOLE][3] == 0
    assert changes[7][3] == 128
    assert all(changes[i][3] == 255 for i in run if i not in (RAMP_HOLE, 7))


def test_a_ramp_hits_both_ends_exactly_and_rounds_its_steps():
    """0 to 10 over four entries is 0, 3.33, 6.67, 10. Rounding gives 7 for
    the third; truncation would give 6.

    Revert: build the ramp by truncating `start + (end - start) * t`."""
    entries = _ramp_palette()

    changes = palette_ops.ramped_entries(entries, [1, 2, 3, 4], (0, 0, 0), (10, 20, 30))

    assert [changes[i][:3] for i in (1, 2, 3, 4)] == [
        (0, 0, 0),
        (3, 7, 10),
        (7, 13, 20),
        (10, 20, 30),
    ]


def test_a_gapped_run_ramps_by_rank_not_by_index_value():
    """(2, 3, 9) is three even steps, t = 0, 0.5, 1.

    Revert: t from the index value, (index - 2) / 7. Entry 3 then sits a
    seventh of the way along instead of halfway."""
    entries = _ramp_palette()

    changes = palette_ops.ramped_entries(entries, [2, 3, 9], (0, 0, 0), (100, 200, 40))

    assert changes[3][:3] == (50, 100, 20)
    assert changes[2][:3] == (0, 0, 0)
    assert changes[9][:3] == (100, 200, 40)


def test_a_ramp_over_one_or_no_entries():
    entries = _ramp_palette()
    assert palette_ops.ramped_entries(entries, [], (1, 2, 3), (4, 5, 6)) == {}
    assert palette_ops.ramped_entries(entries, [4], (1, 2, 3), (4, 5, 6)) == {
        4: (1, 2, 3, 255)
    }


def test_shifted_entries_matches_the_independent_per_pixel_port():
    """`shifted_entries` runs `hsl_shift_rgb` (a vectorised numpy routine,
    Perceptual by default). This computes the expected RGB independently,
    through the per-pixel port of Hue / Saturation's Perceptual method, so
    it is a real cross-check rather than a test of `shifted_entries`
    calling itself. Within one level, the port's rounding tolerance; alpha
    exactly.
    """
    entries = np.array(
        [
            [0, 0, 0, 0],  # fully transparent
            [10, 20, 30, 128],  # partial alpha
            [255, 128, 0, 255],  # opaque
            [128, 128, 128, 255],  # grey: rangec == 0
        ],
        dtype=np.uint8,
    )
    hue, saturation, lightness = 90, 20, -10
    changes = palette_ops.shifted_entries(
        entries, [0, 1, 2, 3], hue=hue, saturation=saturation, lightness=lightness
    )
    expected = apply_perceptual(entries[:, :3], hue, saturation, lightness)
    for index in (0, 1, 2, 3):
        got = np.array(changes[index][:3], dtype=int)
        assert np.abs(got - expected[index].astype(int)).max() <= 1, index
        assert changes[index][3] == entries[index, 3]
    # A grey keeps its greyness: Perceptual saturation has no chroma to scale.
    assert len(set(changes[3][:3])) == 1
