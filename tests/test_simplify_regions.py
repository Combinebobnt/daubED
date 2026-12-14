"""Simplify Regions as a document operation: indices, alpha, selection, preview, cancel, undo."""

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.ops.simplify_regions import SimplifyRegionsOperation, simplify
from tests.ops_fixtures import indexed_doc, rgba_doc

OP = SimplifyRegionsOperation()


def _palette():
    return Palette(np.array([
        (200, 30, 30, 255),   # 0
        (40, 40, 100, 255),   # 1
        (60, 200, 60, 255),   # 2
        (198, 32, 30, 255),   # 3, the same tone band as 0
        (250, 250, 250, 128),  # 4, partial alpha
        (0, 0, 0, 0),         # 5, transparent, not index 0
        (10, 10, 10, 255),    # 6
    ], dtype=np.uint8), trns_length=7)


def _doc(pixels, palette=None):
    h, w = pixels.shape[:2]
    doc = indexed_doc(palette, w=w, h=h) if palette is not None else rgba_doc(w=w, h=h)
    doc.active_layer.pixels[...] = pixels
    return doc


def _noisy_indexed(seed=3, size=24):
    rng = np.random.default_rng(seed)
    pixels = np.where(np.arange(size)[None, :] < size // 2, 0, 1).repeat(size, 0).astype(np.uint8)
    flecks = rng.random((size, size)) < 0.15
    pixels[flecks] = rng.choice([2, 3, 4, 6], flecks.sum())
    pixels[:3, :3] = 5
    pixels[10, 10] = 5
    return pixels


def _noisy_rgba(seed=4, size=24):
    rng = np.random.default_rng(seed)
    base = np.linspace(0, 255, size)[None, :, None].repeat(size, 0).repeat(3, 2)
    rgb = np.clip(base + rng.normal(0, 30, (size, size, 3)), 0, 255).astype(np.uint8)
    alpha = np.full((size, size, 1), 255, np.uint8)
    alpha[:4, :4] = 0
    alpha[5, :] = 90
    return np.concatenate([rgb, alpha], axis=2)


def _apply(doc, progress=NULL_PROGRESS, **values):
    return OP.apply(doc, values, progress)


@pytest.mark.parametrize("group_by", ["tone", "exact"])
def test_indexed_writes_only_indices_already_in_each_region_and_keeps_the_palette(group_by):
    palette = _palette()
    original = _noisy_indexed()
    doc = _doc(original, palette)
    entries = palette.entries.copy()
    assert _apply(doc, group_by=group_by, min_area=25)
    after = doc.active_layer.pixels
    assert np.array_equal(doc.palette.entries, entries)
    transparent = original == 5
    assert np.array_equal(after[transparent], original[transparent])
    assert not np.isin(after[~transparent], [5]).any()
    assert set(np.unique(after)) <= set(np.unique(original))


def test_indexed_tone_bands_join_indices_of_one_band():
    pixels = np.zeros((8, 8), np.uint8)
    pixels[:, 4:] = 1
    pixels[1:3, 1:3] = 3  # Same band as 0, so part of the 0s' region and refilled with 0.
    pixels[5, 6] = 4  # A band of its own: merges into the 1s.
    exact = simplify(pixels, _palette(), {"group_by": "exact", "levels": 16, "min_area": 4})
    assert (exact[1:3, 1:3] == 3).all()  # At area 4 the block is not small on its own.
    doc = _doc(pixels, _palette())
    _apply(doc, group_by="tone", levels=16, min_area=4)
    after = doc.active_layer.pixels
    assert (after[1:3, 1:3] == 0).all() and after[5, 6] == 1


def test_truecolour_keeps_alpha_and_leaves_transparent_pixels_alone():
    original = _noisy_rgba()
    doc = _doc(original)
    assert _apply(doc, min_area=25)
    after = doc.active_layer.pixels
    assert np.array_equal(after[:, :, 3], original[:, :, 3])
    clear = original[:, :, 3] == 0
    assert np.array_equal(after[clear], original[clear])
    assert (
        np.unique(after[~clear][:, :3], axis=0).shape[0]
        < np.unique(original[~clear][:, :3], axis=0).shape[0]
    )


def test_most_common_fill_adds_no_colour():
    original = _noisy_rgba()
    doc = _doc(original)
    _apply(doc, fill="common", min_area=25)
    seen = {tuple(p) for p in original[:, :, :3].reshape(-1, 3)}
    assert {tuple(p) for p in doc.active_layer.pixels[:, :, :3].reshape(-1, 3)} <= seen


@pytest.mark.parametrize("indexed", [False, True])
def test_a_hard_selection_writes_only_inside_and_matches_the_whole_run(indexed):
    original = _noisy_indexed() if indexed else _noisy_rgba()
    palette = _palette() if indexed else None
    whole = simplify(original, palette, {"min_area": 25})
    doc = _doc(original, palette)
    mask = np.zeros(original.shape[:2], bool)
    mask[5:19, 2:15] = True
    mask[8, 2:15] = False
    doc.selection = Selection.from_mask(doc.rect, mask)
    _apply(doc, min_area=25)
    after = doc.active_layer.pixels
    assert np.array_equal(after[~mask], original[~mask])
    assert np.array_equal(after[mask], whole[mask])


def test_a_feathered_selection_blends_by_coverage():
    original = _noisy_rgba()
    whole = simplify(original, None, {"min_area": 25})
    far = np.abs(whole[:, :, :3].astype(int) - original[:, :, :3]).max(axis=2) > 20
    y, x = np.argwhere(far & (original[:, :, 3] == 255))[0]
    doc = _doc(original)
    doc.selection = Selection.from_coverage(Rect(int(x), int(y), 1, 1), np.array([[128]], np.uint8))
    _apply(doc, min_area=25)
    got = doc.active_layer.pixels[y, x, :3].astype(int)
    before, full = original[y, x, :3].astype(int), whole[y, x, :3].astype(int)
    assert (np.abs(got - (before + full) / 2) <= 1).all()
    outside = np.ones(original.shape[:2], bool)
    outside[y, x] = False
    assert np.array_equal(doc.active_layer.pixels[outside], original[outside])


@pytest.mark.parametrize("indexed", [False, True])
def test_the_preview_equals_the_applied_layer(indexed):
    original = _noisy_indexed() if indexed else _noisy_rgba()
    doc = _doc(original, _palette() if indexed else None)
    values = {"min_area": 25, "diagonals": True}
    preview = OP.preview_window(values, doc)(doc.rect)
    _apply(doc, **values)
    assert np.array_equal(preview, doc.active_layer.pixels)


def test_a_cancel_mid_merge_changes_nothing():
    original = _noisy_rgba()
    doc = _doc(original)
    progress = CancelAfter(3)
    with pytest.raises(Cancelled):
        _apply(doc, progress, min_area=25)
    assert progress.calls[-1][2] == "Merging areas"
    assert np.array_equal(doc.active_layer.pixels, original)
    assert doc.history.undo_items() == ()


def test_undo_restores_the_original():
    original = _noisy_rgba()
    doc = _doc(original)
    _apply(doc, min_area=25)
    assert [item.description for item in doc.history.undo_items()] == ["Simplify Regions"]
    doc.history.undo(doc)
    assert np.array_equal(doc.active_layer.pixels, original)


def test_fill_is_hidden_on_indexed_and_shown_on_truecolour():
    assert OP.dialog_option_visible("fill", {}, _doc(_noisy_indexed(), _palette())) is False
    assert OP.dialog_option_visible("fill", {}, _doc(_noisy_rgba())) is True
    assert OP.dialog_option_visible("levels", {}, _doc(_noisy_rgba())) is None
