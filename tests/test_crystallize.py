"""Exhaustive small-canvas reference and integration checks for Crystallize."""

from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np
import pytest

from daubed.core.document import Document, PixelKind
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer
from daubed.core.noise import hash32
from daubed.core.palette import Palette
from daubed.core.progress import (
    NULL_PROGRESS,
    CancelAfter,
    Cancelled,
    CancelToken,
    RecordingProgress,
    cancel_scope,
)
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through
from daubed.ops import crystallize as crystal
from daubed.ops.crystallize import CrystallizeOperation
from daubed.ops.over_layers import apply_over_layers


def _doc(source, twins_opaque=False):
    h, w = source.shape[:2]
    layers = [Layer(source.copy())]
    if source.ndim == 3:
        return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=layers)
    entries = np.array([[i * 20, 50, 120, 255] for i in range(8)], dtype=np.uint8)
    entries[7] = entries[5]
    entries[5, 3] = 255 if twins_opaque else 0
    entries[2, 3] = 128
    return Document(size=Size(w, h), kind=PixelKind.INDEX8, layers=layers,
                    palette=Palette(entries), save_bit_depth=4)


def _ref_sites(w, h, s, irregularity, seed):
    for row, y in enumerate(range(0, h, s)):
        for col, x in enumerate(range(0, w, s)):
            point = []
            for origin, limit, stream in ((x, w, 1280), (y, h, 1281)):
                travel = min(s, limit - origin) - 1
                span = (travel * irregularity + 50) // 100
                point.append(
                    origin
                    + (travel - span) // 2
                    + hash32(col, row, seed, stream) * (span + 1) // 2**32
                )
            yield tuple(point)


def _ref(source, cell_size, irregularity=75, seed=1, sites=None):
    h, w = source.shape[:2]
    positions = list(_ref_sites(w, h, cell_size, irregularity, seed)) if sites is None else sites
    cells = defaultdict(list)
    for y, x in np.ndindex(h, w):
        key = min(positions, key=lambda p: (x - p[0]) ** 2 + (y - p[1]) ** 2)
        cells[key].append((y, x))
    out = np.empty_like(source)
    for pixels in cells.values():
        values = [source[pos] for pos in pixels]
        if source.ndim == 2:
            counts = Counter(int(i) for i in values)
            fill = min(counts, key=lambda i: (-counts[i], i))
        else:
            scalar = [list(map(int, pixel)) for pixel in values]
            total = sum(pixel[3] for pixel in scalar)
            a = round(Fraction(total, len(scalar)))
            fill = [
                round(Fraction(sum(p[c] * p[3] for p in scalar), total)) if a else 0
                for c in range(3)
            ] + [a]
        for pos in pixels:
            out[pos] = fill
    return out


def _source(w, h, indexed):
    yy, xx = np.indices((h, w))
    if indexed:
        return ((xx * (yy + 2) + yy * yy + xx // 3) % 8).astype(np.uint8)
    return np.stack(((xx * 19 + yy * 27) % 256, (xx * xx + yy * 17) % 256,
                     (xx * 3 + yy * yy) % 256, (xx * 31 + yy * 11) % 256), axis=-1).astype(np.uint8)


def test_site_golden():
    x, y = crystal._sites(13, 11, 8, 75, 1, np.arange(2)[None, :], np.arange(2)[:, None])
    assert list(zip(x.ravel(), y.ravel())) == [(2, 1), (10, 4), (4, 10), (8, 9)]


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("w,h,s,irregularity,seed", [
    (13, 11, 8, 75, 1), (21, 14, 4, 100, 98213), (9, 7, 2, 100, 998),
    (1, 23, 6, 100, 21), (29, 1, 5, 100, 22), (1, 1, 64, 100, 7), (33, 19, 8, 0, 42),
    (81, 40, 32, 83, 709),
])
def test_full_cells_match_all_sites_oracle(indexed, w, h, s, irregularity, seed, monkeypatch):
    # Deliberately split both classifications and reductions, including cache hits for S=32.
    monkeypatch.setattr(crystal, "_TILE", 13)
    monkeypatch.setattr(crystal, "_DONOR_TILE", 11)
    monkeypatch.setattr(crystal, "_LABEL_SPAN", 16)
    monkeypatch.setattr(crystal, "_LABEL_LIMIT", 5)
    src = _source(w, h, indexed)
    doc = _doc(src)
    values = dict(cell_size=s, irregularity=irregularity, seed=seed)
    op = CrystallizeOperation()
    render = op.preview_window(values, doc)
    expected = _ref(src, **values)
    obtained = render(doc.rect)
    np.testing.assert_array_equal(obtained, expected)
    assert not np.shares_memory(obtained, doc.active_layer.pixels)
    np.testing.assert_array_equal(doc.active_layer.pixels, src)
    assert op.apply(doc, values, NULL_PROGRESS) == (not np.array_equal(src, expected))
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_cached_chunks_cross_site_window_origins_and_match_uncached(monkeypatch):
    monkeypatch.setattr(crystal, "_TILE", 64)
    src = _source(673, 359, True)
    doc = _doc(src)
    render = CrystallizeOperation().preview_window(
        dict(cell_size=32, irregularity=100, seed=19), doc
    )
    crop = Rect(37, 19, 588, 310)
    ran = []
    unwrapped = crystal._donor_owners

    def record(sites, chunk):
        ran.append((sites.left, sites.top, sites.columns))
        return unwrapped(sites, chunk)

    monkeypatch.setattr(crystal, "_donor_owners", record)
    cached = render(crop, 3)
    cached_calls = len(ran)
    assert len({left for left, _, _ in ran}) > 1 and len({width for _, _, width in ran}) > 1
    # Evict on every insert to run the same exact chunks without cache reuse.
    monkeypatch.setattr(crystal, "_CACHE_LIMIT", 0)
    monkeypatch.setattr(crystal, "_LABEL_LIMIT", 0)
    ran.clear()
    uncached = render(crop, 3)
    assert len(ran) > cached_calls
    np.testing.assert_array_equal(cached, uncached)
    np.testing.assert_array_equal(cached, render(crop)[::3, ::3])


@pytest.mark.parametrize("indexed", [False, True])
def test_packed_and_feathered_crop_step_and_apply_agree(indexed, monkeypatch):
    monkeypatch.setattr(crystal, "_TILE", 11)
    src = _source(24, 19, indexed)
    doc = _doc(src)
    doc.offsets = Point(-3, 17)
    box = Rect(5, 4, 12, 11)
    mask = _source(box.w, box.h, True) * np.uint8(36)
    selection = (
        Selection.from_mask(box, mask > 75) if indexed else Selection.from_coverage(box, mask)
    )
    doc.selection = selection
    palette = doc.palette
    values = dict(cell_size=5, irregularity=97, seed=13)
    full = _ref(src, **values)
    expected = src.copy()
    expected[box.slices()] = (
        np.where(mask > 75, full[box.slices()], src[box.slices()]) if indexed
        else blend_through(src[box.slices()], full[box.slices()], mask)
    )
    assert not np.array_equal(expected, src)
    crop = Rect(2, 2, 19, 14)  # selection starts between step-4 samples on both axes
    op = CrystallizeOperation()
    render = op.preview_window(values, doc)
    np.testing.assert_array_equal(render(crop), expected[crop.slices()])
    np.testing.assert_array_equal(render(crop, 4), expected[crop.slices()][::4, ::4])
    np.testing.assert_array_equal(render(crop, 29), expected[crop.slices()][::29, ::29])
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.palette is palette and doc.save_bit_depth == (4 if indexed else 8)
    assert doc.selection is selection and doc.offsets == Point(-3, 17)


def _inject_sites(monkeypatch, points, columns):
    xy = np.asarray(points, dtype=np.int32).reshape(-1, columns, 2)

    def sites(_w, _h, _s, _irregularity, _seed, cols, rows):
        return xy[rows, cols, 0], xy[rows, cols, 1]

    monkeypatch.setattr(crystal, "_sites", sites)


def _far_sites(exclude_red=False):
    points = [(x + (7 if x + 7 - 23 > 23 - x else 0), y + (7 if y + 7 - 16 > 16 - y else 0))
              for y in range(0, 40, 8) for x in range(0, 40, 8)]
    points[14] = (32, 16)
    if exclude_red:
        points[11] = (15, 16)
    return points


def test_nearest_site_can_be_two_blocks_away(monkeypatch):
    _inject_sites(monkeypatch, _far_sites(), 5)
    rect = Rect(23, 16, 1, 1)
    sites = crystal._SiteWindow(Rect(0, 0, 40, 40), rect, 1, 8, 100, 1)
    assert sites._owners(rect, 1).item() == 14


def test_nearest_site_ties_go_to_first_row_major(monkeypatch):
    _inject_sites(monkeypatch, [(0, 0), (2, 0)], 2)
    doc = _doc(np.array([[6, 6, 3, 3]], dtype=np.uint8))
    assert (
        CrystallizeOperation().preview_window(dict(cell_size=2), doc)(Rect(1, 0, 1, 1)).item() == 6
    )


@pytest.mark.parametrize("exclude_red", [False, True])
def test_full_donor_reach_and_candidates_outside_donor_box(exclude_red, monkeypatch):
    points = _far_sites(exclude_red)
    _inject_sites(monkeypatch, points, 5)
    src = np.zeros((40, 40, 4), dtype=np.uint8)
    src[..., 3] = 255
    src[16, 23, 0] = 255
    doc = _doc(src)
    target = Rect(32, 16, 1, 1)
    want = _ref(src, 8, sites=points)[target.slices()]
    assert (want[0, 0, 0] > 0) != exclude_red
    np.testing.assert_array_equal(
        CrystallizeOperation().preview_window(dict(cell_size=8), doc)(target), want
    )


def test_stepped_selected_pixel_reads_off_grid_and_off_selection_premultiplied_donors():
    doc = _doc(np.array([[(255, 0, 0, 255), (0, 0, 255, 128), (0, 255, 0, 0)]], dtype=np.uint8))
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    render = CrystallizeOperation().preview_window(dict(cell_size=8), doc)
    np.testing.assert_array_equal(render(doc.rect, 2), [[(170, 0, 85, 128), (0, 255, 0, 0)]])


def test_non_origin_preview_does_not_restart_grid():
    src = _source(13, 11, False)
    doc = _doc(src)
    crop = Rect(4, 2, 8, 6)
    want = _ref(src, 8)[crop.slices()]
    assert tuple(want[0, 0]) != tuple(want[0, -1])
    assert not np.array_equal(want, _ref(src[crop.slices()], 8))
    np.testing.assert_array_equal(CrystallizeOperation().preview_window({}, doc)(crop), want)


@pytest.mark.parametrize("alphas,colors,want", [
    ([1, 2], [13, 13], (13, 13, 13, 2)),  # 1.5 alpha rounds up to even
    ([2, 3], [13, 13], (13, 13, 13, 2)),  # 2.5 alpha rounds down to even
    ([100, 100], [12, 13], (12, 12, 12, 100)),
    ([100, 100], [13, 14], (14, 14, 14, 100)),
    ([1, 0], [255, 255], (0, 0, 0, 0)),
    ([0, 0], [255, 255], (0, 0, 0, 0)),
])
def test_rgba_round_once_to_even_and_clear_hidden_colours(alphas, colors, want):
    doc = _doc(np.array([[(*[c] * 3, a) for c, a in zip(colors, alphas)]], dtype=np.uint8))
    np.testing.assert_array_equal(
        CrystallizeOperation().preview_window({}, doc)(doc.rect), [[want, want]]
    )


@pytest.mark.parametrize("source,twins_opaque,expected", [
    ([7, 7, 5, 2], False, 7), ([7, 7, 5, 2], True, 7), ([7, 5, 7, 5], False, 5),
    ([5, 7, 5, 2], False, 5), ([2, 5, 2, 7], False, 2),
])
def test_indexed_mode_is_raw_with_lowest_index_tie(source, twins_opaque, expected):
    doc = _doc(np.array([source], dtype=np.uint8), twins_opaque)
    assert (CrystallizeOperation().preview_window({}, doc)(doc.rect) == expected).all()


def test_zero_irregularity_has_no_seed_dependence():
    doc = _doc(_source(20, 16, False))
    op = CrystallizeOperation()
    np.testing.assert_array_equal(op.preview_window(dict(seed=9, irregularity=0), doc)(doc.rect),
                                  op.preview_window(dict(seed=12, irregularity=0), doc)(doc.rect))


def test_flat_and_empty_selection_leave_history_untouched():
    doc = _doc(np.full((12, 17), 5, dtype=np.uint8))
    revision = doc.active_layer.revision
    op = CrystallizeOperation()
    assert not op.apply(doc, {}, NULL_PROGRESS)
    doc.selection = Selection.from_rect(Rect(50, 50, 10, 10))
    assert not op.apply(doc, {}, NULL_PROGRESS)
    assert not doc.history.can_undo and doc.active_layer.revision == revision


@pytest.mark.parametrize("indexed", [False, True])
def test_selected_layers_use_their_own_source_with_one_undo(indexed):
    first = _source(17, 13, indexed)
    second = first[:, ::-1].copy()
    unselected = first[::-1].copy()
    doc = _doc(first)
    doc.layers.extend((Layer(unselected.copy()), Layer(second.copy())))
    values = dict(cell_size=5, irregularity=86, seed=71)
    want_first, want_second = (_ref(pixels, **values) for pixels in (first, second))
    assert not np.array_equal(want_first, want_second)
    outcome = apply_over_layers(CrystallizeOperation(), doc, [0, 2], values,
                                describe=lambda count: f"Crystallize ({count} layers)")
    assert outcome.changed == 2 and len(doc.history.undo_items()) == 1
    np.testing.assert_array_equal(doc.layers[0].pixels, want_first)
    np.testing.assert_array_equal(doc.layers[1].pixels, unselected)
    np.testing.assert_array_equal(doc.layers[2].pixels, want_second)
    assert doc.history.undo(doc) and not doc.history.can_undo
    for layer, original in zip(doc.layers, (first, unselected, second)):
        np.testing.assert_array_equal(layer.pixels, original)
    assert doc.history.redo(doc)
    for layer, expected in zip(doc.layers, (want_first, unselected, want_second)):
        np.testing.assert_array_equal(layer.pixels, expected)


@pytest.mark.parametrize("before_commit", [False, True])
def test_cancel_after_first_tile_or_at_commit_preserves_live_pixels(before_commit, monkeypatch):
    monkeypatch.setattr(crystal, "_TILE", 8)
    monkeypatch.setattr(crystal, "_DONOR_TILE", 8)
    src = _source(29, 21, True)
    doc = _doc(src)
    op = CrystallizeOperation()
    progress = RecordingProgress()
    assert op.apply(_doc(src), {}, progress)
    counts = [row[0] for row in progress.calls]
    assert counts == sorted(set(counts)) and len({row[1] for row in progress.calls}) == 1
    assert counts[0] == 0 and counts[-1] == progress.calls[-1][1]
    first = counts.index(crystal._TILE_PROGRESS)
    cancel_at = len(counts) if before_commit else first + 2
    revision = doc.active_layer.revision
    with pytest.raises(Cancelled):
        op.apply(doc, {}, CancelAfter(cancel_at))
    np.testing.assert_array_equal(doc.active_layer.pixels, src)
    assert not doc.history.can_undo and doc.active_layer.revision == revision


def test_preview_cancels_at_next_donor_chunk(monkeypatch):
    monkeypatch.setattr(crystal, "_DONOR_TILE", 8)
    doc = _doc(_source(50, 50, False))
    token = CancelToken()
    visited = []
    classify = crystal._donor_owners

    def cancel_on_first(sites, chunk):
        visited.append(chunk)
        token.cancel()
        return classify(sites, chunk)

    monkeypatch.setattr(crystal, "_donor_owners", cancel_on_first)
    with cancel_scope(token), pytest.raises(Cancelled):
        CrystallizeOperation().preview_window({}, doc)(Rect(18, 21, 1, 1))
    assert len(visited) == 1
