"""Scatter Colours: picking values from a weighted pool, on both document kinds.

The indexed fixture puts the transparent index at 5, not 0, and carries a
second alpha-0 entry at 6, so "is transparent" and "equals the document's
transparent index" disagree on real pixels.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.noise import coverage_mask
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.kernel import EdgeBehaviour, tiled
from daubed.ops.scatter import DEFAULT_POOL, ScatterColoursOperation, _kernel_for

SIZE = 64


def _palette() -> Palette:
    entries = np.array(
        [
            [10, 20, 30, 255],
            [40, 50, 60, 255],
            [70, 80, 90, 128],
            [100, 110, 120, 255],
            [130, 140, 150, 255],
            [0, 0, 0, 0],  # 5: the transparent index
            [9, 9, 9, 0],  # 6: alpha 0 as well, but not the transparent index
            [190, 200, 210, 255],
        ],
        dtype=np.uint8,
    )
    return Palette(entries=entries)


def _indexed() -> Document:
    rng = np.random.default_rng(11)
    pixels = rng.integers(0, 8, size=(SIZE, SIZE), dtype=np.uint8)
    return Document(
        size=Size(SIZE, SIZE),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_palette(),
    )


def _rgba() -> Document:
    rng = np.random.default_rng(3)
    pixels = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    pixels[:, :, :3] = rng.integers(0, 256, size=(SIZE, SIZE, 3), dtype=np.uint8)
    pixels[:, :, 3] = rng.choice(np.array([0, 90, 255], dtype=np.uint8), size=(SIZE, SIZE))
    return Document(
        size=Size(SIZE, SIZE), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _values(**over):
    base = {
        "pool": {
            "indices": ((1, 1), (3, 2)),
            "colours": (((1, 2, 3), 1), ((200, 100, 50), 2)),
        },
        "density": 100,
        "seed": 3,
        "onto_transparent": False,
    }
    base.update(over)
    return base


def _pixels(doc):
    return doc.layers[0].pixels


def test_scatter_is_registered_with_presets_and_a_stepped_preview():
    operation = OPERATIONS["scatter"]()
    assert isinstance(operation, ScatterColoursOperation)
    assert operation.presets and operation.pointwise_window
    assert operation.option("pool") == DEFAULT_POOL


# ----------------------------------------------------------------------
# Transparency
# ----------------------------------------------------------------------


def test_indexed_off_leaves_every_alpha_zero_index_alone():
    """Revert: test eligibility with `!= palette.transparent_index` instead of
    the palette's alphas, and the index-6 pixels change."""
    doc = _indexed()
    before = _pixels(doc).copy()
    assert ScatterColoursOperation().apply(doc, _values()) is True
    after = _pixels(doc)
    hidden = (before == 5) | (before == 6)
    assert hidden[before == 6].any()
    np.testing.assert_array_equal(after[hidden], before[hidden])
    # Every visible pixel took a pool index, at density 100.
    assert set(np.unique(after[~hidden])) <= {1, 3}


def test_indexed_on_writes_alpha_zero_pixels_too():
    doc = _indexed()
    before = _pixels(doc).copy()
    ScatterColoursOperation().apply(doc, _values(onto_transparent=True))
    assert set(np.unique(_pixels(doc))) <= {1, 3}
    assert ((before == 6) & (_pixels(doc) != 6)).any()


def test_a_pool_naming_the_transparent_index_punches_holes():
    doc = _indexed()
    pool = {"indices": ((5, 1),), "colours": DEFAULT_POOL["colours"]}
    ScatterColoursOperation().apply(doc, _values(pool=pool))
    visible_before = doc.palette.opaque_lut[_indexed().layers[0].pixels]
    assert (_pixels(doc)[visible_before] == 5).all()


def test_an_index_past_the_palette_end_counts_as_transparent():
    doc = _indexed()
    _pixels(doc)[0, 0] = 200
    ScatterColoursOperation().apply(doc, _values())
    assert _pixels(doc)[0, 0] == 200


def test_truecolour_alpha_rules():
    doc = _rgba()
    before = _pixels(doc).copy()
    ScatterColoursOperation().apply(doc, _values())
    after = _pixels(doc)
    clear = before[:, :, 3] == 0
    np.testing.assert_array_equal(after[clear], before[clear])
    # Visible pixels keep their own alpha, semi-transparent ones included.
    np.testing.assert_array_equal(after[~clear, 3], before[~clear, 3])
    assert (before[:, :, 3] == 90).any()
    colours = {tuple(c) for c in after[~clear, :3]}
    assert colours <= {(1, 2, 3), (200, 100, 50)}


def test_truecolour_on_writes_alpha_255_into_transparent_pixels():
    doc = _rgba()
    before = _pixels(doc).copy()
    ScatterColoursOperation().apply(doc, _values(onto_transparent=True))
    clear = before[:, :, 3] == 0
    assert (_pixels(doc)[clear, 3] == 255).all()
    np.testing.assert_array_equal(_pixels(doc)[~clear, 3], before[~clear, 3])


# ----------------------------------------------------------------------
# Density, out-of-range entries, undo
# ----------------------------------------------------------------------


@pytest.mark.parametrize("builder", [_indexed, _rgba])
def test_density_zero_records_nothing(builder):
    doc = builder()
    before = _pixels(doc).copy()
    assert ScatterColoursOperation().apply(doc, _values(density=0)) is False
    np.testing.assert_array_equal(_pixels(doc), before)
    assert not doc.history.can_undo


def test_density_gates_exactly_the_coverage_mask():
    doc = _indexed()
    before = _pixels(doc).copy()
    pool = {"indices": ((7, 1),), "colours": DEFAULT_POOL["colours"]}
    ScatterColoursOperation().apply(doc, _values(pool=pool, density=30, onto_transparent=True))
    xx = np.arange(SIZE, dtype=np.int64)[None, :]
    yy = np.arange(SIZE, dtype=np.int64)[:, None]
    gate = coverage_mask(xx, yy, 3, 30)
    assert (_pixels(doc)[gate] == 7).all()
    np.testing.assert_array_equal(_pixels(doc)[~gate], before[~gate])


def test_out_of_range_entries_are_dropped_and_the_rest_share_the_picks():
    doc = _indexed()
    pool = {"indices": ((1, 1), (40, 5), (3, 1)), "colours": DEFAULT_POOL["colours"]}
    ScatterColoursOperation().apply(doc, _values(pool=pool, onto_transparent=True))
    shares = np.bincount(_pixels(doc).ravel(), minlength=256)
    assert shares[40] == 0
    assert shares[1] + shares[3] == SIZE * SIZE
    assert abs(shares[1] / (SIZE * SIZE) - 0.5) < 0.05


def test_a_pool_entirely_past_the_palette_end_records_nothing():
    doc = _indexed()
    pool = {"indices": ((8, 1), (255, 1)), "colours": DEFAULT_POOL["colours"]}
    assert ScatterColoursOperation().apply(doc, _values(pool=pool)) is False
    assert not doc.history.can_undo


@pytest.mark.parametrize("builder", [_indexed, _rgba])
def test_undo_restores_the_original_pixels(builder):
    doc = builder()
    before = _pixels(doc).copy()
    assert ScatterColoursOperation().apply(doc, _values()) is True
    doc.history.undo(doc)
    np.testing.assert_array_equal(_pixels(doc), before)


# ----------------------------------------------------------------------
# Anchoring
# ----------------------------------------------------------------------


@pytest.mark.parametrize("builder", [_indexed, _rgba])
def test_a_tiled_render_is_bit_identical_to_an_untiled_one(builder):
    """Revert: anchor the hash to the window (`rect.x` -> 0)."""
    doc = builder()
    kernel = _kernel_for(doc, _values(density=50))
    rect = Rect(0, 0, 200, 200)
    rng = np.random.default_rng(17)
    if doc.palette is not None:
        window = rng.integers(0, 8, size=(200, 200, 1), dtype=np.uint8)
    else:
        window = rng.integers(0, 256, size=(200, 200, 4), dtype=np.uint8)
    direct = kernel(window, rect)
    via_tiles = tiled(kernel, radius=0, edge=EdgeBehaviour.CLAMP, tile=48)(window, rect)
    np.testing.assert_array_equal(via_tiles, direct)


@pytest.mark.parametrize("builder", [_indexed, _rgba])
def test_a_selected_render_matches_the_same_region_of_an_unselected_one(builder):
    """Revert: the same anchoring mistake, reached from the selection."""
    whole = builder()
    ScatterColoursOperation().apply(whole, _values(density=50))
    expected = _pixels(whole)

    partial = builder()
    before = _pixels(partial).copy()
    partial.selection = Selection.from_rect(Rect(12, 20, 25, 17))
    ScatterColoursOperation().apply(partial, _values(density=50))
    after = _pixels(partial)

    inside = (slice(20, 37), slice(12, 37))
    np.testing.assert_array_equal(after[inside], expected[inside])
    untouched = np.ones(after.shape[:2], dtype=bool)
    untouched[inside] = False
    np.testing.assert_array_equal(after[untouched], before[untouched])


def test_scatter_is_enabled_on_an_indexed_document_with_a_selection():
    doc = _indexed()
    doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))
    assert ScatterColoursOperation().availability(doc).enabled is True


def test_a_feathered_selection_writes_partial_alpha_onto_transparent_pixels():
    """Decision: an alpha-0 pixel written with Onto transparent on gets alpha
    255, which a feather's coverage blends down to partial alpha."""
    from tests.ops_fixtures import half_feathered_selection

    doc = _rgba()
    _pixels(doc)[:, :, 3] = 0
    doc.selection = half_feathered_selection(Rect(4, 4, 40, 30))
    assert ScatterColoursOperation().apply(doc, _values(onto_transparent=True)) is True
    alpha = _pixels(doc)[:, :, 3]
    assert alpha.max() == 255
    assert ((alpha > 0) & (alpha < 255)).any()
    assert (alpha[:, 50:] == 0).all()
