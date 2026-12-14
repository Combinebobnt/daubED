"""Independent clamped rank/vote oracles and selection/cancel controls."""

from collections import Counter

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.ops.kernel import EdgeBehaviour, tiled, unplaced
from daubed.ops.median import MedianOperation, median_kernel
from tests.ops_fixtures import indexed_doc, opaque_rgba_doc


def _palette():
    return Palette(entries=np.array([
        (10, 10, 10, 255), (70, 70, 70, 255), (90, 90, 90, 255),
        (30, 30, 30, 255), (0, 0, 0, 0), (40, 40, 40, 128),
        (20, 20, 20, 0), (70, 70, 70, 255),
    ], dtype=np.uint8), trns_length=7)


def _reference(window, radius, percentile, palette):
    def opacity(pixel):
        if palette is None:
            return pixel[3]
        index = pixel[0]
        return palette.entries[index, 3] if index < len(palette) else 0

    result = window.copy()
    h, w = window.shape[:2]
    for y, x in np.ndindex(h, w):
        alpha = opacity(window[y, x])
        if alpha == 0:
            continue
        samples = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                value = window[min(h - 1, max(0, y + dy)), min(w - 1, max(0, x + dx))]
                if opacity(value) == alpha:
                    samples.append(value)
        if palette is None:
            rank = min(len(samples) - 1, percentile * len(samples) // 100)
            result[y, x, :3] = [sorted(p[c] for p in samples)[rank] for c in range(3)]
        else:
            votes = Counter(p[0] for p in samples).most_common(2)
            if len(votes) == 1 or votes[0][1] > votes[1][1]:
                result[y, x, 0] = votes[0][0]
    return result


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (5, 9)])
@pytest.mark.parametrize("radius,percentile", [(1, 0), (2, 50), (4, 100), (3, 63)])
@pytest.mark.parametrize("indexed", [True, False])
def test_median_matches_reference_and_irregular_tiles(shape, radius, percentile, indexed):
    rng = np.random.default_rng(362)
    palette = _palette() if indexed else None
    if indexed:
        pixels = rng.integers(0, 10, size=(*shape, 1), dtype=np.uint8)
    else:
        pixels = rng.integers(0, 256, size=(*shape, 4), dtype=np.uint8)
        pixels[..., 3] = rng.choice([0, 64, 128, 255], size=shape)
    kernel = median_kernel(radius, percentile, palette)
    expected = _reference(pixels, radius, percentile, palette)
    np.testing.assert_array_equal(kernel(pixels), expected)
    for workers in (1, 2):
        render = tiled(unplaced(kernel), radius=radius, edge=EdgeBehaviour.CLAMP,
                       tile=3, workers=workers)
        np.testing.assert_array_equal(render(pixels, Rect(0, 0, shape[1], shape[0])), expected)


def test_rgb_uses_the_upper_rank_and_excludes_other_alpha_samples():
    pixels = np.full((3, 3, 4), (255, 255, 255, 0), dtype=np.uint8)
    pixels[1, 1] = (20, 80, 50, 128)
    pixels[0, 0] = (10, 10, 70, 128)
    pixels[0, 1] = (60, 60, 0, 128)
    pixels[0, 2] = (80, 40, 20, 128)
    pixels[2, 2] = (0, 0, 255, 255)
    for percentile, expected in ((0, [10, 10, 0]), (50, [60, 60, 50]), (100, [80, 80, 70])):
        result = median_kernel(1, percentile)(pixels)
        np.testing.assert_array_equal(result[1, 1], [*expected, 128])
        np.testing.assert_array_equal(result[pixels[..., 3] == 0], pixels[pixels[..., 3] == 0])


def test_index_mode_is_not_the_numeric_median_and_ignores_percentile():
    pixels = np.array([[7, 7, 7], [7, 3, 2], [2, 1, 1]], dtype=np.uint8)[..., None]
    for percentile in (0, 50, 100):
        assert median_kernel(1, percentile, _palette())(pixels)[1, 1, 0] == 7


def test_duplicate_rgb_indices_tie_individually_leaving_the_centre():
    pixels = np.array([[7, 7, 7], [7, 3, 1], [1, 1, 1]], dtype=np.uint8)[..., None]
    assert median_kernel(1, 50, _palette())(pixels)[1, 1, 0] == 3


def test_indexed_selection_reads_original_neighbours_and_preserves_palette():
    palette = _palette()
    doc = indexed_doc(palette, w=7, h=5)
    pixels = doc.layers[0].pixels
    pixels[:] = 1
    pixels[2, 2:4] = 7
    before = pixels.copy()
    expected = before.copy()
    expected[2, 2] = 1
    doc.selection = Selection.from_mask(Rect(2, 2, 3, 2), np.array([[1, 0, 0], [0, 0, 1]], bool))
    operation = MedianOperation()
    operation.set_option("percentile", 100)
    disabled = operation.option_state("percentile", doc)
    assert not disabled.enabled and disabled.reason and disabled.value == 100
    assert operation.options["percentile"] == 100
    rev = doc.layers[0].revision
    np.testing.assert_array_equal(
        operation.preview_window(operation.options, doc)(doc.rect), expected
    )
    assert doc.layers[0].revision == rev and not doc.history.undo_items()
    np.testing.assert_array_equal(pixels, before)
    assert operation.apply(doc, operation.options, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    assert doc.palette is palette
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_cancel_after_a_changed_tile_keeps_pixels_revision_and_redo():
    doc = opaque_rgba_doc(w=5, h=7)
    operation = MedianOperation()
    assert operation.apply(doc, {}, NULL_PROGRESS)
    doc.history.undo(doc)
    before = doc.layers[0].pixels.copy()
    revision = doc.layers[0].revision
    reporter = CancelAfter(2)
    with pytest.raises(Cancelled):
        operation.apply(doc, {}, reporter)
    assert reporter.calls[-1][:2] == (1, 1)  # cancel even at the final report
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.undo_items() and len(doc.history.redo_items()) == 1
    assert doc.layers[0].revision == revision


@pytest.mark.parametrize("indexed", [True, False])
def test_uniform_median_creates_no_history(indexed):
    doc = indexed_doc(_palette()) if indexed else opaque_rgba_doc()
    pixels = doc.layers[0].pixels
    pixels[:] = 5 if indexed else (1, 190, 200, 125)
    before = pixels.copy()
    assert not MedianOperation().apply(doc, {"radius": 4}, NULL_PROGRESS)
    np.testing.assert_array_equal(pixels, before)
    assert not doc.history.undo_items()
