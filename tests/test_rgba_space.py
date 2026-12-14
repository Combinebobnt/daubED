"""`ops/rgba_space.py`: a transform that writes RGB and alpha together, over
the whole layer, a hard selection and a feathered one."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history.snapshot import MultiSnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops.rgba_space import apply_rgba_layers, apply_rgba_transform, rgba_region
from tests.ops_fixtures import (
    assert_blended_through,
    half_feathered_selection,
    indexed_doc,
    opaque_rgba_doc,
    rgba_doc,
)


def _invert_and_halve_alpha(pixels: np.ndarray) -> np.ndarray:
    out = 255 - pixels
    out[..., 3] = pixels[..., 3] // 2
    return out


def _invert_rgb(pixels: np.ndarray) -> np.ndarray:
    out = 255 - pixels
    out[..., 3] = pixels[..., 3]
    return out


def _stripes() -> Selection:
    """Not a rectangle, so its bounds are not the selection itself."""
    bounds = Rect(5, 4, 13, 10)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[::3, :] = True
    mask[:, 1::4] = True
    return Selection.from_mask(bounds, mask)


def _undo_count(document) -> int:
    return len(document.history.undo_items())


def test_the_whole_layer_takes_the_transform_and_one_undo_step():
    document = rgba_doc(w=12, h=9)
    before = document.layers[0].pixels.copy()
    assert apply_rgba_transform(document, _invert_and_halve_alpha, description="t")
    assert np.array_equal(document.layers[0].pixels, _invert_and_halve_alpha(before))
    assert _undo_count(document) == 1


def test_a_hard_selection_transforms_only_its_selected_pixels():
    """Reddens if the hard branch transforms its whole bounds rectangle: the
    stripes leave pixels inside the bounds unselected."""
    document = rgba_doc(w=24, h=20)
    selection = _stripes()
    document.selection = selection
    before = document.layers[0].pixels.copy()
    assert apply_rgba_transform(document, _invert_and_halve_alpha, description="t")
    mask = selection.to_mask(document.size)
    after = document.layers[0].pixels
    assert np.array_equal(after[mask], _invert_and_halve_alpha(before[mask]))
    assert np.array_equal(after[~mask], before[~mask])
    assert (~mask)[selection.bounds.slices()].any()


def test_a_feathered_selection_blends_through_its_coverage():
    document = opaque_rgba_doc(w=12, h=9)
    selection = half_feathered_selection(Rect(2, 1, 8, 6))
    document.selection = selection
    before = document.layers[0].pixels.copy()
    assert apply_rgba_transform(document, _invert_rgb, description="t")
    assert_blended_through(document.layers[0].pixels, before, _invert_rgb(before), selection)


def test_the_region_matches_what_apply_writes():
    document = rgba_doc(w=24, h=20)
    document.selection = _stripes()
    rect = Rect(3, 2, 10, 9)
    preview = rgba_region(_invert_and_halve_alpha, document.selection)(
        document.layers[0].pixels, rect
    )
    apply_rgba_transform(document, _invert_and_halve_alpha, description="t")
    assert np.array_equal(preview, document.layers[0].pixels[rect.slices()])


def test_a_no_op_records_nothing():
    document = rgba_doc()
    before = document.layers[0].pixels.copy()
    assert not apply_rgba_transform(document, lambda pixels: pixels.copy(), description="t")
    assert _undo_count(document) == 0
    assert np.array_equal(document.layers[0].pixels, before)


def test_an_indexed_document_raises():
    with pytest.raises(ValueError):
        apply_rgba_transform(indexed_doc(), _invert_rgb, description="t")


def _where_it_is(pixels: np.ndarray, rect: Rect, step: int = 1) -> np.ndarray:
    """A placed transform: each pixel's document column into red and row into
    green, so a wrong column or row origin both show."""
    out = pixels.copy()
    out[..., 0] = (np.arange(rect.x, rect.x + rect.w, step) % 256)[None, :]
    out[..., 1] = (np.arange(rect.y, rect.y + rect.h, step) % 256)[:, None]
    return out


def test_a_placed_transform_is_told_where_the_whole_layer_is():
    document = rgba_doc(w=12, h=9)
    before = document.layers[0].pixels.copy()
    assert apply_rgba_transform(document, _where_it_is, description="t", placed=True)
    assert np.array_equal(document.layers[0].pixels, _where_it_is(before, Rect(0, 0, 12, 9)))
    assert _undo_count(document) == 1


def test_a_placed_transform_under_a_hard_selection_writes_only_its_pixels():
    """Reddens if the hard branch writes the whole transformed rect: the
    stripes leave pixels inside the bounds unselected."""
    document = rgba_doc(w=24, h=20)
    selection = _stripes()
    document.selection = selection
    before = document.layers[0].pixels.copy()
    assert apply_rgba_transform(document, _where_it_is, description="t", placed=True)
    mask = selection.to_mask(document.size)
    after = document.layers[0].pixels
    assert np.array_equal(after[mask], _where_it_is(before, Rect(0, 0, 24, 20))[mask])
    assert np.array_equal(after[~mask], before[~mask])
    assert (~mask)[selection.bounds.slices()].any()


def test_a_placed_transform_blends_through_a_feathered_selection():
    document = opaque_rgba_doc(w=12, h=9)
    selection = half_feathered_selection(Rect(2, 1, 8, 6))
    document.selection = selection
    before = document.layers[0].pixels.copy()
    assert apply_rgba_transform(document, _where_it_is, description="t", placed=True)
    after = document.layers[0].pixels
    assert_blended_through(after, before, _where_it_is(before, Rect(0, 0, 12, 9)), selection)
    outside = selection.filled_coverage_window(Rect(0, 0, 12, 9)) == 0
    assert outside.any() and np.array_equal(after[outside], before[outside])


@pytest.mark.parametrize("selected", [False, True], ids=["whole", "stripes"])
def test_a_placed_sub_window_matches_the_same_area_of_the_whole_run(selected):
    document = rgba_doc(w=24, h=20)
    if selected:
        document.selection = _stripes()
    rect = Rect(3, 5, 11, 9)
    preview = rgba_region(_where_it_is, document.selection, placed=True)(
        document.layers[0].pixels, rect
    )
    apply_rgba_transform(document, _where_it_is, description="t", placed=True)
    assert np.array_equal(preview, document.layers[0].pixels[rect.slices()])


@pytest.mark.parametrize("selected", [False, True], ids=["whole", "stripes"])
def test_a_stepped_placed_region_is_the_stride_of_the_full_one(selected):
    document = rgba_doc(w=24, h=20)
    if selected:
        document.selection = _stripes()
    rect = Rect(3, 5, 17, 13)
    region = rgba_region(_where_it_is, document.selection, placed=True)
    pixels = document.layers[0].pixels
    assert np.array_equal(region(pixels, rect, step=3), region(pixels, rect)[::3, ::3])


def _layers_doc(count: int = 3) -> Document:
    rng = np.random.default_rng(14)
    layers = [
        Layer(pixels=rng.integers(0, 256, size=(9, 12, 4), dtype=np.uint8), name=f"L{index}")
        for index in range(count)
    ]
    return Document(size=Size(12, 9), kind=PixelKind.RGBA8, layers=layers)


def test_layers_take_their_own_transforms_as_one_undo_step():
    document = _layers_doc()
    before = [layer.pixels.copy() for layer in document.layers]
    runs = [(0, _invert_rgb, False), (2, _invert_and_halve_alpha, False)]
    assert apply_rgba_layers(document, iter(runs), description="t") is True

    assert np.array_equal(document.layers[0].pixels, _invert_rgb(before[0]))
    assert np.array_equal(document.layers[1].pixels, before[1])
    assert np.array_equal(document.layers[2].pixels, _invert_and_halve_alpha(before[2]))
    assert _undo_count(document) == 1
    assert isinstance(document.history.undo_items()[-1], MultiSnapshotItem)
    document.history.undo(document)
    for layer, original in zip(document.layers, before):
        assert np.array_equal(layer.pixels, original)


def test_a_layer_left_as_it_was_stays_out_of_the_step_and_keeps_its_revision():
    """No undo test sees a missing `touch()`: the compositor's stale pixels
    show only on screen, so the revision is what is asserted. Revert: drop
    the `touch()`."""
    document = _layers_doc()
    revisions = [layer.revision for layer in document.layers]
    runs = [(0, _invert_rgb, False), (1, lambda pixels: pixels.copy(), False)]
    assert apply_rgba_layers(document, runs, description="t") is True
    assert document.layers[0].revision > revisions[0]
    assert document.layers[1].revision == revisions[1]
    item = document.history.undo_items()[-1]
    assert {snapshot.layer_uid for snapshot in item.items} == {document.layers[0].uid}


def test_layers_narrow_to_the_selection_and_a_placed_transform_keeps_its_rect():
    document = _layers_doc()
    document.selection = Selection.from_rect(Rect(2, 1, 5, 4))
    mask = document.selection.to_mask(document.size)
    before = [layer.pixels.copy() for layer in document.layers]
    assert apply_rgba_layers(
        document, [(0, _invert_rgb, False), (1, _where_it_is, True)], description="t"
    )
    assert np.array_equal(document.layers[0].pixels[mask], _invert_rgb(before[0][mask]))
    assert np.array_equal(document.layers[0].pixels[~mask], before[0][~mask])
    assert np.array_equal(
        document.layers[1].pixels[mask],
        _where_it_is(before[1], document.rect)[mask],
    )


def test_layers_with_nothing_to_write_record_nothing():
    document = _layers_doc()
    assert apply_rgba_layers(document, [], description="t") is False
    unchanged = (0, lambda pixels: pixels.copy(), False)
    assert apply_rgba_layers(document, [unchanged], description="t") is False
    document.selection = Selection.from_rect(Rect(0, 0, 0, 0))
    assert apply_rgba_layers(document, [(0, _invert_rgb, False)], description="t") is False
    assert _undo_count(document) == 0


def test_layers_refuse_an_indexed_document():
    with pytest.raises(ValueError):
        apply_rgba_layers(indexed_doc(), [(0, _invert_rgb, False)], description="t")
