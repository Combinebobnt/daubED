"""Whole-image scalar oracle and placed Despeckle regression controls."""

from collections import Counter

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.ops import despeckle
from daubed.ops.despeckle import DespeckleOperation, despeckle_kernel
from daubed.ops.kernel import EdgeBehaviour, tiled
from daubed.ops.over_layers import apply_over_layers
from tests.ops_fixtures import indexed_doc, multi_layer_rgba_doc, rgba_doc


def _palette():
    return Palette(np.array([
        (12, 15, 30, 255),  # 0, ordinary visible background
        (12, 15, 30, 255),  # 1, same bytes as 0 but a different index
        (99, 65, 11, 255),  # 2, ordinary speck
        (90, 20, 10, 0),    # 3, transparent but not index 0
        (99, 65, 11, 96),   # 4, visible at a different alpha than 2
        (55, 23, 66, 0),    # 5, another transparent entry
        (20, 35, 40, 255),  # 6, other opaque boundary
    ], dtype=np.uint8), trns_length=7)


def _document(pixels, palette=None):
    height, width = pixels.shape[:2]
    doc = (indexed_doc(palette, w=width, h=height) if palette is not None
           else rgba_doc(w=width, h=height))
    doc.active_layer.pixels[...] = pixels
    return doc


def _reference(pixels, area, detached, palette=None):
    """Find complete components on the original image, without tiles or padding."""
    data = pixels.tolist()
    h, w = pixels.shape[:2]
    alphas = None if palette is None else palette.entries[:, 3].tolist()
    result = pixels.copy()
    seen = set()

    def value(y, x):
        v = data[y][x]
        return tuple(v) if alphas is None else v

    def alpha(v):
        return v[3] if alphas is None else alphas[v] if v < len(alphas) else -1

    for y, x in np.ndindex(h, w):
        key = value(y, x)
        if (y, x) in seen or alpha(key) <= 0:
            continue
        component = [(y, x)]
        seen.add((y, x))
        boundary = set()
        for cy, cx in component:
            for ny in range(max(0, cy - 1), min(h, cy + 2)):
                for nx in range(max(0, cx - 1), min(w, cx + 2)):
                    if value(ny, nx) != key:
                        boundary.add((ny, nx))
                    elif (ny, nx) not in seen:
                        component.append((ny, nx))
                        seen.add((ny, nx))
        if len(component) > area or not boundary:
            continue
        values = [value(*p) for p in sorted(boundary)]
        votes = Counter(v for v in values if alpha(v) == alpha(key))
        replacement = None
        for v, count in votes.items():
            if count > len(component) and 2 * count > len(boundary):
                replacement = v
        if detached and all(alpha(v) == 0 for v in values):
            replacement = (*key[:3], 0) if alphas is None else values[0]
        if replacement is not None:
            for p in component:
                result[p] = replacement
    return result


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_irregular_tiles_and_crops_match_the_scalar_oracle(indexed, workers, monkeypatch):
    rng = np.random.default_rng(362)
    monkeypatch.setattr(despeckle, "_TILE", 4)
    monkeypatch.setattr("daubed.ops.kernel._default_workers", lambda: workers)
    palette = _palette()
    op = DespeckleOperation()
    for h, w in [(1, 1), (1, 12), (12, 1), (2, 3), (11, 17), (16, 9)]:
        for area in range(1, 9):
            indices = rng.choice([0, 1, 2, 3, 4, 5, 6, 200], size=(h, w),
                                 p=[.50, .05, .12, .08, .05, .08, .08, .04])
            if indexed:
                pixels = indices.astype(np.uint8)
            else:
                pixels = palette.entries[np.minimum(indices, 6)].copy()
            doc = _document(pixels, palette if indexed else None)
            detached = area % 2 == 0
            values = {"max_area": area, "remove_detached": detached}
            expected = _reference(pixels, area, detached, doc.palette)
            render = op.preview_window(values, doc)
            for rect in (doc.rect, Rect(0, 0, 1, 1), Rect(w // 3, h // 3, w - w // 3, h - h // 3)):
                np.testing.assert_array_equal(render(rect), expected[rect.slices()])
            assert op.apply(doc, values, NULL_PROGRESS) == (not np.array_equal(pixels, expected))
            np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_diagonal_chain_over_area_cap_survives_tile_and_crop_edges(monkeypatch):
    monkeypatch.setattr(despeckle, "_TILE", 2)
    pixels = np.zeros((6, 7), dtype=np.uint8)
    pixels[[1, 2, 3], [1, 2, 3]] = 2
    doc = _document(pixels, _palette())
    op = DespeckleOperation()
    values = {"max_area": 2}
    crop = Rect(1, 1, 1, 1)
    np.testing.assert_array_equal(op.preview_window(values, doc)(crop), [[2]])
    assert not op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)


@pytest.mark.parametrize("end,expected", [(0, 0), (6, 2)], ids=["all-B", "mixed"])
def test_corner_two_pixel_component_needs_both_halos_and_real_boundary(end, expected, monkeypatch):
    monkeypatch.setattr(despeckle, "_TILE", 1)
    pixels = np.array([[2, 2, end], [0, 0, end]], dtype=np.uint8)
    doc = _document(pixels, _palette())
    op = DespeckleOperation()
    settings = {"max_area": 2}
    render = op.preview_window(settings, doc)
    np.testing.assert_array_equal(render(Rect(0, 0, 1, 1)), [[expected]])
    assert op.apply(doc, settings, NULL_PROGRESS) == (expected != 2)
    np.testing.assert_array_equal(doc.active_layer.pixels[0, :2], [expected, expected])


def test_detached_copies_first_real_transparent_index_in_document_order():
    pixels = np.full((7, 9), 3, dtype=np.uint8)
    pixels[1, 1] = 5  # First in row-major order, not the lowest transparent index.
    pixels[2, 2:4] = 2
    pixels[5, 7] = 2  # Singleton path, also preserves the actual boundary index.
    pixels[4, 6] = 5
    doc = _document(pixels, _palette())
    op = DespeckleOperation()
    assert op.apply(doc, {"max_area": 2, "remove_detached": True}, NULL_PROGRESS)
    expected = pixels.copy()
    expected[2, 2:4] = 5
    expected[5, 7] = 5
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


@pytest.mark.parametrize("neighbour", [4, 200], ids=["visible-other-alpha", "invalid-index"])
def test_detached_requires_every_boundary_pixel_to_be_valid_and_transparent(neighbour):
    pixels = np.full((6, 8), 3, dtype=np.uint8)
    pixels[1, 1:3] = 2
    pixels[2, 3] = neighbour
    pixels[4, 5] = 2
    pixels[4, 6] = neighbour
    doc = _document(pixels, _palette())
    op = DespeckleOperation()
    assert not op.apply(doc, {"max_area": 2, "remove_detached": True}, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)


def test_selection_masks_writes_not_component_members_or_boundary_reads():
    pixels = np.zeros((6, 9), dtype=np.uint8)
    pixels[1, 1:3] = 2  # One selected member, one unselected. Replace only the first.
    pixels[4, 5:8] = 2  # One selected member, but the whole island is too large.
    palette = _palette()
    doc = _document(pixels, palette)
    mask = np.zeros_like(pixels, dtype=bool)
    mask[1, 1] = mask[4, 5] = True
    doc.selection = Selection.from_mask(doc.rect, mask)
    expected = np.where(mask, _reference(pixels, 2, False, palette), pixels)
    assert expected[1, 1] == 0 and expected[1, 2] == expected[4, 5] == 2
    op = DespeckleOperation()
    values = {"max_area": 2}
    before_revision = doc.active_layer.revision
    crop = Rect(1, 1, 3, 2)
    preview = op.preview_window(values, doc)(crop)
    np.testing.assert_array_equal(preview, expected[crop.slices()])
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    assert doc.active_layer.revision == before_revision
    assert doc.history.undo_items() == () and doc.palette is palette
    entries = palette.entries.tobytes()
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    np.testing.assert_array_equal(doc.active_layer.pixels[crop.slices()], preview)
    assert doc.palette is palette and palette.entries.tobytes() == entries
    assert len(palette) == palette.trns_length == 7
    assert doc.active_layer.revision == before_revision + 1
    assert [item.description for item in doc.history.undo_items()] == ["Despeckle"]
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_rgba_feathered_detached_erasure_preserves_source_rgb():
    pixels = np.full((5, 6, 4), (64, 17, 33, 0), dtype=np.uint8)
    pixels[2, 1:4] = (60, 130, 210, 200)
    expected = pixels.copy()
    expected[2, 1, 3] = 100
    expected[2, 2, 3] = 0
    doc = _document(pixels)
    doc.selection = Selection.from_coverage(Rect(1, 2, 2, 1), np.array([[128, 255]], np.uint8))
    op = DespeckleOperation()
    values = {"max_area": 3, "remove_detached": True}
    crop = Rect(0, 1, 5, 3)
    preview = op.preview_window(values, doc)(crop)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    np.testing.assert_array_equal(doc.active_layer.pixels[crop.slices()], preview)


@pytest.mark.parametrize("index", [3, 4, 200])
def test_uniform_tiles_are_byte_exact_no_ops_on_short_palettes(index):
    pixels = np.full((9, 13), index, dtype=np.uint8)
    doc = _document(pixels, _palette())
    rev = doc.active_layer.revision
    op = DespeckleOperation()
    assert not op.apply(doc, {"max_area": 8, "remove_detached": True}, NULL_PROGRESS)
    assert doc.history.undo_items() == () and doc.active_layer.revision == rev
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)


def test_pure_placed_kernel_ignores_off_canvas_bytes_and_leaves_input_alone():
    palette = _palette()
    canvas = np.array([[2, 2, 0], [0, 0, 0]], dtype=np.uint8)
    window = np.full((7, 8, 1), 6, dtype=np.uint8)
    window[3:5, 2:5, 0] = canvas
    before = window.copy()
    window.flags.writeable = False
    kernel = despeckle_kernel(Rect(0, 0, 3, 2), max_area=2, palette=palette)
    run = tiled(kernel, edge=EdgeBehaviour.CLAMP, radius=2, tile=3, workers=2)
    expected = before.copy()
    expected[3:5, 2:5, 0] = _reference(canvas, 2, False, palette)
    np.testing.assert_array_equal(run(window, Rect(-2, -3, 8, 7)), expected)
    np.testing.assert_array_equal(window, before)


def test_schema_normalizes_preview_and_apply_without_changing_stored_options():
    op = DespeckleOperation()
    area, detached = op.options_schema()
    assert (op.name, op.title, op.menu, op.category) == (
        "despeckle", "Despeckle...", "effects", "Noise"
    )
    assert (op.dialog, op.presets, op.long_running, op.pointwise_window) == (
        "", True, True, False
    )
    assert (area.label, area.minimum, area.maximum, area.default) == ("Max area", 1, 8, 1)
    assert (detached.label, detached.default) == ("Remove detached specks", False)
    assert all(row.text for row in op.help_entries())
    pixels = np.zeros((6, 9), dtype=np.uint8)
    pixels[2, :9] = 2
    doc = _document(pixels, _palette())
    values = {"max_area": 100}
    np.testing.assert_array_equal(op.preview_window(values, doc)(doc.rect), pixels)
    assert not op.apply(doc, values, NULL_PROGRESS)
    assert op.options == {"max_area": 1, "remove_detached": False}


def test_runs_on_active_layer_only_and_groups_selected_layers():
    doc = multi_layer_rgba_doc(w=8, h=7)
    op = DespeckleOperation()
    originals = []
    for i, layer in enumerate(doc.layers):
        layer.pixels[...] = (i + 10, 20, 30, 200)
        layer.pixels[3, 3] = (5, 60, i + 80, 200)
        originals.append(layer.pixels.copy())
    assert op.apply(doc, {}, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.layers[0].pixels, originals[0])
    doc.history.undo(doc)
    outcome = apply_over_layers(op, doc, [0, 1], {}, describe=lambda n: f"Despeckle {n} layers")
    assert (outcome.changed, outcome.no_ops, doc.active_index) == (2, 0, 1)
    assert [item.description for item in doc.history.undo_items()] == ["Despeckle 2 layers"]
    for layer, before in zip(doc.layers, originals):
        np.testing.assert_array_equal(layer.pixels, _reference(before, 1, False))
    doc.history.undo(doc)
    for layer, before in zip(doc.layers, originals):
        np.testing.assert_array_equal(layer.pixels, before)


@pytest.mark.parametrize(
    "field,value,reason", [("locked", True, "locked"), ("visible", False, "hidden")]
)
def test_keeps_the_normal_active_layer_guard(field, value, reason):
    doc = rgba_doc()
    setattr(doc.active_layer, field, value)
    availability = DespeckleOperation().can_run(doc)
    assert not availability.enabled and reason in availability.reason.lower()


def test_cancel_after_first_changing_tile_preserves_pixels_revision_history_and_redo(monkeypatch):
    monkeypatch.setattr(despeckle, "_TILE", 6)
    monkeypatch.setattr("daubed.ops.kernel._default_workers", lambda: 1)
    pixels = np.zeros((9, 13), dtype=np.uint8)
    pixels[1, 1] = pixels[7, 11] = 2  # First and later tiles both have real edits.
    doc = _document(pixels, _palette())
    op = DespeckleOperation()
    assert op.apply(doc, {}, NULL_PROGRESS)
    doc.history.undo(doc)
    before = (doc.active_layer.revision, doc.history.undo_items(), doc.history.redo_items())
    assert before[2]
    reporter = CancelAfter(2)
    with pytest.raises(Cancelled):
        op.apply(doc, {}, reporter)
    assert [done for done, _, _ in reporter.calls] == [0, 1]
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    assert (doc.active_layer.revision, doc.history.undo_items(), doc.history.redo_items()) == before
