"""Byte-exact tests of inverse sampling and the shared warp adapter."""

from itertools import product
from math import floor

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.edges import EdgeBehaviour
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import LayersPreview, WindowPreview, previewed_indices, previewed_window
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled, CancelToken, cancel_scope
from daubed.core.selection import Selection
from daubed.core.warp import sample_warp
from daubed.ops import warp as warp_ops
from daubed.ops.warp import Warp, apply_warp, warp_preview


def _scalar_tap(source, col, row, edge, clear):
    height, width = source.shape[:2]
    if edge == "transparent" and not (0 <= col < width and 0 <= row < height):
        return clear

    def address(i, n):
        if edge == "clamp":
            return max(0, min(n - 1, i))
        if edge == "wrap":
            return divmod(i, n)[1]
        if edge == "mirror":
            cycle = tuple(range(n)) + tuple(range(n - 2, 0, -1))
            return cycle[i % len(cycle)]
        assert edge == "transparent"
        return i

    return source[address(row, height), address(col, width)]


def _scalar_sample(source, x, y, inverse, edge, quality):
    """One destination at a time, with tent weights measured from tap centres."""
    u, v = inverse(x, y)
    col, row = floor(u), floor(v)
    if quality == "nearest":
        return _scalar_tap(source, col, row, edge, 233)
    clear = (0, 0, 0, 0)
    fixed = (u, v) == (x, y) if quality == "2x2" else (u, v) == (col + .5, row + .5)
    if fixed:
        return _scalar_tap(source, col, row, edge, clear)

    offsets = list(product((-.25, .25), repeat=2)) if quality == "2x2" else [(0, 0)]
    sums = [0.0] * 4
    for dx, dy in offsets:
        u, v = inverse(x + dx, y + dy)
        for j in range(floor(v) - 1, floor(v) + 2):
            for i in range(floor(u) - 1, floor(u) + 2):
                weight = max(0, 1 - abs(u - (i + .5))) * max(0, 1 - abs(v - (j + .5)))
                if weight:
                    r, g, b, a = map(int, _scalar_tap(source, i, j, edge, clear))
                    for channel, value in enumerate((r * a, g * a, b * a, a)):
                        sums[channel] += value * weight
    alpha = floor(sums[3] / len(offsets) + .5)
    if alpha == 0:
        return clear
    return (*(floor(value / sums[3] + .5) for value in sums[:3]), alpha)


@pytest.mark.parametrize("edge", ["clamp", "wrap", "mirror", "transparent"])
@pytest.mark.parametrize("shape", [(3, 5), (1, 5), (3, 1), (1, 1)])
@pytest.mark.parametrize("quality", ["nearest", "bilinear", "2x2"])
def test_scalar_reference_at_both_edges_and_over_many_periods(edge, shape, quality):
    h, w = shape
    ids = np.arange(h * w, dtype=np.uint8).reshape(shape)
    source = ids if quality == "nearest" else np.stack(
        (21 * ids + 9, 41 * ids + 3, 17 * ids + 7, 57 * ids), axis=-1
    )
    source.flags.writeable = False
    us = np.array([-41.375, -1.125, -1., -.125, 0., .125, .5, 1.,
                   w - .5, w - .125, w, w + .125, 49.25])
    vs = np.array([-33.125, -.25, 0., .5, 1., h - .25, h, h + .25, 37.375])
    rect = Rect(7, 9, 2 * len(us) - 1, 2 * len(vs) - 1)

    def axis(value, origin, taps, slope):
        index = np.floor((value - origin) / 2).astype(int)
        return taps[index] + slope * (value - (origin + 2 * index + .5))

    def vector_inverse(x, y):
        return axis(x, rect.x, us, .5), axis(y, rect.y, vs, 1.5)

    def scalar_inverse(x, y):
        i, j = floor((x - 7) / 2), floor((y - 9) / 2)
        return (float(us[i]) + (x - (7.5 + 2 * i)) / 2,
                float(vs[j]) + 1.5 * (y - (9.5 + 2 * j)))

    expected = np.array([
        [_scalar_sample(source, x + .5, y + .5, scalar_inverse, edge, quality)
         for x in range(rect.x, rect.right, 2)]
        for y in range(rect.y, rect.bottom, 2)
    ], dtype=np.uint8)
    actual = sample_warp(
        source,
        rect,
        vector_inverse,
        step=2,
        edge=EdgeBehaviour(edge),
        sampling="supersample" if quality == "2x2" else "bilinear",
        clear_index=233,
    )
    assert actual.shape == expected.shape
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 2**50 + 1, -(2**50 + 1), np.zeros(3)])
def test_rejects_bad_map_coordinates_before_building_taps(bad):
    with pytest.raises(ValueError):
        sample_warp(np.zeros((2, 2), np.uint8), Rect(0, 0, 2, 2), lambda x, y: (bad, y))


def test_validates_quarter_coordinates_even_with_a_valid_centre():
    def inverse(x, y):
        return np.where(x % 1 == .5, x + .25, np.inf), y

    with pytest.raises(ValueError):
        sample_warp(
            np.zeros((1, 1, 4), np.uint8), Rect(0, 0, 1, 1), inverse, sampling="supersample"
        )


def test_coordinate_limit_is_inclusive_and_not_truncated_to_32_bits():
    source = np.arange(15, dtype=np.uint8).reshape(3, 5)
    actual = sample_warp(source, Rect(2, 1, 3, 2), lambda x, y: (2**50, -2**50),
                         edge=EdgeBehaviour.WRAP)
    # The wrapped source column is 4 and the row is 2.
    np.testing.assert_array_equal(actual, np.full((2, 3), 14, dtype=np.uint8))


def test_cropped_source_coordinates_are_local_to_the_supplied_plane():
    source = np.arange(80, dtype=np.uint8).reshape(8, 10)
    crop = source[2:7, 3:9]
    rect = Rect(4, 3, 5, 4)
    actual = sample_warp(crop, rect, lambda x, y: (x - 3, y - 2), step=2)
    np.testing.assert_array_equal(actual, source[rect.slices()][::2, ::2])


def test_indexed_transparent_requires_an_explicit_clear_byte():
    with pytest.raises(ValueError, match="clear index"):
        sample_warp(np.zeros((1, 1), np.uint8), Rect(0, 0, 1, 1), lambda x, y: (x, y),
                    edge=EdgeBehaviour.TRANSPARENT)


def _document(pixels, *, palette=None, depth=8, selection=None, lower=None):
    h, w = pixels.shape[:2]
    layers = [] if lower is None else [Layer(pixels=lower.copy(), name="Lower")]
    layers.append(Layer(pixels=pixels.copy(), name="Target"))
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8 if palette is None else PixelKind.INDEX8,
        layers=layers, active_index=len(layers) - 1, palette=palette,
        save_bit_depth=depth, selection=selection, offsets=Point(-5, 9),
    )


def test_transparent_fill_keeps_duplicate_rgb_and_sampled_clear_indices_distinct():
    palette = Palette(np.array([
        [8, 9, 10, 255], [201, 77, 23, 255], [201, 77, 23, 0],
        [201, 77, 23, 255], [31, 99, 177, 128], [201, 77, 23, 0],
    ], dtype=np.uint8), trns_length=6)
    original = np.array([[3, 4, 5, 1, 0, 2]], dtype=np.uint8)
    doc = _document(original, palette=palette, depth=4)
    assert palette.transparent_index == 2
    warp = Warp(lambda x, y: (x - 1, y), EdgeBehaviour.TRANSPARENT,
                sampling="supersample", clear_index=palette.transparent_index)
    expected = np.array([[2, 3, 4, 5, 1, 0]], dtype=np.uint8)

    preview = warp_preview(doc, warp)(doc.rect)
    np.testing.assert_array_equal(preview, expected)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert apply_warp(doc, warp, description="Warp", progress=NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    (item,) = doc.history.undo_items()
    assert item.description == "Warp"
    assert doc.history.undo(doc) is item
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert doc.history.redo(doc) is item
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.palette is palette
    assert doc.save_bit_depth == 4
    assert doc.offsets == Point(-5, 9)


def test_bilinear_does_not_tint_visible_red_with_hidden_blue():
    source = np.array([[[255, 0, 0, 255], [0, 0, 255, 0]]], dtype=np.uint8)
    actual = sample_warp(source, Rect(0, 0, 1, 1), lambda x, y: (1., .5))
    assert tuple(actual[0, 0]) == (255, 0, 0, 128)


def test_fractional_transparent_edge_does_not_renormalize_the_missing_tap():
    source = np.array([[[243, 11, 37, 255]]], dtype=np.uint8)
    actual = sample_warp(source, Rect(0, 0, 1, 1), lambda x, y: (0., .5),
                         edge=EdgeBehaviour.TRANSPARENT)
    assert tuple(actual[0, 0]) == (243, 11, 37, 128)


def test_exact_hidden_rgb_survives_but_filtered_zero_alpha_is_clear_black():
    source = np.array([[[9, 8, 200, 0], [200, 67, 17, 1]]], dtype=np.uint8)
    actual = sample_warp(source, Rect(0, 0, 2, 1), lambda x, y: (np.array([.5, .75]), y))
    np.testing.assert_array_equal(actual, [[[9, 8, 200, 0], [0, 0, 0, 0]]])


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("u", [-0.5, 0.5])
@pytest.mark.parametrize("readonly", [False, True])
def test_scalar_transparent_gathers_do_not_write_to_the_source(indexed, u, readonly):
    source = np.array([[13]] if indexed else [[[11, 22, 33, 44]]], dtype=np.uint8)
    old = source.copy()
    source.flags.writeable = not readonly
    out = sample_warp(source, Rect(2, 3, 3, 2), lambda x, y: (u, 0.5),
                      edge=EdgeBehaviour.TRANSPARENT, clear_index=5)
    expected = old if u > 0 else np.full_like(old, 5 if indexed else 0)
    np.testing.assert_array_equal(out, np.broadcast_to(expected, (2, 3) + old.shape[2:]))
    np.testing.assert_array_equal(source, old)


def test_supersampling_keeps_a_fixed_centre_next_to_a_moving_one():
    source = np.zeros((3, 9, 4), dtype=np.uint8)
    source[..., 3] = 255
    source[1, 4] = 255
    actual = sample_warp(source, Rect(3, 1, 2, 1), lambda x, y: (np.maximum(x, 4.5), y),
                         sampling="supersample")
    assert 0 < actual[0, 0, 0] < 255, "the moving neighbour must still be filtered"
    assert tuple(actual[0, 1]) == (255, 255, 255, 255)


def test_supersampling_marks_a_white_column_from_quarter_pixel_centres():
    source = np.zeros((3, 9, 4), dtype=np.uint8)
    source[..., 3] = 255
    source[:, 4] = 255
    rect = Rect(3, 1, 1, 1)

    def inverse(x, y):
        return 4 * (x - 3.5) + 5.25, y

    assert tuple(sample_warp(source, rect, inverse)[0, 0]) == (64, 64, 64, 255)
    assert tuple(sample_warp(source, rect, inverse, sampling="supersample")[0, 0]) == (
        96,
        96,
        96,
        255,
    )


def _index_pattern(h, w):
    y, x = np.indices((h, w))
    return ((7 * x + 37 * y) % 251).astype(np.uint8)


def _grey_palette():
    tones = np.arange(251, dtype=np.uint8)
    return Palette(np.column_stack((tones, tones, tones, np.full_like(tones, 255))))


def test_off_origin_preview_maps_only_requested_samples_from_the_full_source(monkeypatch):
    monkeypatch.setattr(warp_ops, "_TILE_SAMPLES", 2)
    original = _index_pattern(27, 31)
    selection = Selection.from_rect(Rect(8, 6, 12, 11))
    doc = _document(original, palette=_grey_palette(), selection=selection)
    touched = []

    def inverse(x, y):
        touched.extend(zip(*(axis.ravel() for axis in np.broadcast_arrays(x, y))))
        return x - 7, y + 11

    rect = Rect(5, 3, 17, 15)
    spec = WindowPreview(doc.active_layer.uid, warp_preview(doc, Warp(inverse)),
                         selection=selection, pointwise=True)
    actual, _ = previewed_indices(doc, spec, rect, step=4)
    expected = original[rect.slices()][::4, ::4].copy()
    # The selected samples (x=9,13,17; y=7,11,15) all read below the preview crop.
    expected[1:4, 1:4] = original[18:27:4, 2:11:4]
    np.testing.assert_array_equal(actual, expected)
    assert sorted(touched) == list(product((9.5, 13.5, 17.5), (7.5, 11.5, 15.5)))


def _rgba_pattern(h, w):
    ids = _index_pattern(h, w)
    return np.stack((ids, ids ^ 185, ids ^ 91, ids ^ 74), axis=-1)


def test_feathered_preview_matches_apply_and_its_off_origin_stride(monkeypatch):
    monkeypatch.setattr(warp_ops, "_TILE_SAMPLES", 4)
    source = _rgba_pattern(23, 29)
    selection = Selection.from_coverage(Rect(8, 5, 17, 15), np.full((15, 17), 63, np.uint8))
    doc = _document(source, selection=selection)
    layer = doc.active_layer
    live = layer.pixels
    revision = layer.revision
    warp = Warp(lambda x, y: (x - 7.25, y + 4.5), EdgeBehaviour.WRAP, sampling="supersample")
    render = warp_preview(doc, warp)
    full = render(doc.rect)
    crop = Rect(5, 3, 23, 18)
    np.testing.assert_array_equal(render(crop), full[crop.slices()])
    np.testing.assert_array_equal(render(crop, step=4), full[crop.slices()][::4, ::4])
    assert not np.shares_memory(full, live)
    np.testing.assert_array_equal(live, source)
    assert layer.revision == revision and doc.history.undo_items() == ()

    assert apply_warp(doc, warp, description="Warp", progress=NULL_PROGRESS)
    assert layer.pixels is live and layer.revision == revision + 1
    np.testing.assert_array_equal(live, full)
    assert doc.selection is selection and doc.size == Size(29, 23)
    assert not np.array_equal(full[selection.bounds.slices()], source[selection.bounds.slices()])


def test_below_outline_feather_blends_the_selected_destination_in_premultiplied_space():
    original = np.array([[[0, 0, 255, 0], [255, 0, 0, 255]]], dtype=np.uint8)
    selection = Selection.from_coverage(Rect(0, 0, 1, 1), np.array([[63]], dtype=np.uint8))
    doc = _document(original, selection=selection)
    actual = warp_preview(doc, Warp(lambda x, y: (x + 1, y)))(doc.rect)
    np.testing.assert_array_equal(actual, [[[255, 0, 0, 63], [255, 0, 0, 255]]])


def test_identity_with_feather_and_hidden_rgb_bypasses_sampling(monkeypatch):
    selection = Selection.from_coverage(Rect(0, 0, 2, 1), np.array([[63, 192]], np.uint8))
    original = np.array([[[1, 2, 3, 0], [91, 109, 125, 0]]], dtype=np.uint8)
    doc = _document(original, selection=selection)
    monkeypatch.setattr(warp_ops, "sample_warp", lambda *a, **kw: pytest.fail("sampled identity"))
    warp = Warp(None, sampling="supersample")
    progress = CancelAfter(1)
    revision = doc.active_layer.revision

    np.testing.assert_array_equal(warp_preview(doc, warp)(doc.rect), original)
    assert not apply_warp(doc, warp, description="Warp", progress=progress)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert doc.active_layer.revision == revision
    assert doc.history.undo_items() == () and progress.calls == []


def test_equal_output_from_a_one_entry_palette_has_no_history():
    doc = _document(np.zeros((2, 3), np.uint8), depth=1,
                    palette=Palette(np.array([[1, 2, 3, 255]], dtype=np.uint8)))
    warp = Warp(lambda x, y: (x - 19, y + 31), EdgeBehaviour.MIRROR)
    revision = doc.active_layer.revision
    assert not apply_warp(doc, warp, description="Warp", progress=NULL_PROGRESS)
    assert doc.active_layer.revision == revision and doc.history.undo_items() == ()
    assert len(doc.palette) == 1 and doc.save_bit_depth == 1


@pytest.mark.parametrize("step", [1, 4])
def test_preview_cancellation_stops_before_mapping_the_second_tile(step):
    doc = _document(_rgba_pattern(9, 128 * step + 5))
    token = CancelToken()
    mapped = []

    def inverse(x, y):
        mapped.append((x[0, 0], y[0, 0]))
        token.cancel()
        return x + 1, y

    render = warp_preview(doc, Warp(inverse))
    with cancel_scope(token), pytest.raises(Cancelled):
        render(doc.rect, step=step)
    assert mapped == [(.5, .5)], "a later cancellation check must not hide extra tile work"


def test_apply_cancel_after_staging_one_tile_preserves_live_pixels_and_redo():
    original = _rgba_pattern(9, 261)
    doc = _document(original)
    selection = Selection.from_rect(Rect(2, 1, 259, 7))
    assert commands.set_selection(doc, selection)
    assert commands.set_offsets(doc, Point(17, -8))
    pending_redo = doc.history.undo(doc)
    assert pending_redo is not None
    undo, redo = doc.history.undo_items(), doc.history.redo_items()
    assert len(undo) == 1 and redo == (pending_redo,)
    layer = doc.active_layer
    live = layer.pixels
    revisions = doc.revision, layer.revision
    mapped = []

    def inverse(x, y):
        mapped.append((x[0, 0], y[0, 0]))
        return x - 1, y

    progress = CancelAfter(2)
    with pytest.raises(Cancelled):
        apply_warp(doc, Warp(inverse), description="Warp", progress=progress)
    assert [(done, total) for done, total, _ in progress.calls] == [(0, 3), (1, 3)]
    assert mapped == [(2.5, 1.5)]
    assert doc.active_layer is layer and layer.pixels is live
    np.testing.assert_array_equal(live, original)
    assert (doc.revision, layer.revision) == revisions
    assert doc.history.undo_items() == undo and doc.history.redo_items() == redo
    assert doc.history.redo(doc) is pending_redo
    assert doc.offsets == Point(17, -8)


@pytest.mark.parametrize("kind", ["packed", "feather"])
@pytest.mark.parametrize("rect", [Rect(2, 6, 28, 13), Rect(11, 14, 24, 12), Rect(50, 6, 7, 5),
                                  Rect(1, 5, 5, 3)],
                         ids=["near-edges", "far-edges", "disjoint", "between-samples"])
def test_stepped_selection_matches_the_request_stride_across_packed_bytes(kind, rect):
    bounds = Rect(5, 8, 19, 11)
    y, x = np.indices((bounds.h, bounds.w))
    mask = ((3 * x + 5 * y) % 11) < 6
    coverage = (17 + (29 * x + 73 * y) % 225).astype(np.uint8)
    selection = (Selection.from_mask(bounds, mask) if kind == "packed"
                 else Selection.from_coverage(bounds, coverage))
    values = mask.astype(np.uint8) * 255 if kind == "packed" else coverage
    assert selection.bounds == bounds and selection.packed is not None
    expected = np.array([
        [values[row - bounds.y, col - bounds.x] if bounds.contains(Point(col, row)) else 0
         for col in range(rect.x, rect.right, 4)]
        for row in range(rect.y, rect.bottom, 4)
    ], dtype=np.uint8)
    for read, oracle in (
        (selection.window, expected >= 128),
        (selection.coverage_window, expected),
    ):
        actual = read(rect, step=4)
        assert actual.dtype == oracle.dtype
        np.testing.assert_array_equal(actual, oracle)
        np.testing.assert_array_equal(actual, read(rect)[::4, ::4])


def test_contained_hard_rectangle_needs_no_stepped_selection_array():
    selection = Selection.from_rect(Rect(5, 7, 13, 16))
    rect = Rect(7, 8, 9, 11)
    assert selection.window(rect, step=3) is None
    assert selection.coverage_window(rect, step=3) is None


@pytest.mark.parametrize("kind", ["packed", "feather"])
@pytest.mark.parametrize("frame_view", [False, True], ids=["composite", "frame"])
def test_layered_minified_preview_reads_only_its_stepped_selection_tiles(
    monkeypatch, kind, frame_view
):
    monkeypatch.setattr(warp_ops, "_TILE_SAMPLES", 4)
    bounds = Rect(6, 7, 34, 16)
    y, x = np.indices((bounds.h, bounds.w))
    if kind == "packed":
        selection = Selection.from_mask(bounds, (x + 2 * y) % 5 < 3)
        original = _index_pattern(31, 47)
        doc = _document(original, palette=_grey_palette(), selection=selection,
                        lower=np.zeros_like(original))
        read_name = "window"
    else:
        selection = Selection.from_coverage(bounds, (17 + (x + 2 * y) % 93).astype(np.uint8))
        original = _rgba_pattern(31, 47)
        # Keep display compositing out of this read-count test.
        original[..., 3] = 255
        doc = _document(original, selection=selection, lower=np.zeros_like(original))
        read_name = "coverage_window"

    warp = Warp(lambda x, y: (x - 4, y + 5), EdgeBehaviour.WRAP)

    def spec_for(index):
        doc.active_index = index
        return WindowPreview(doc.active_layer.uid, warp_preview(doc, warp),
                             selection=selection, pointwise=True)

    spec = LayersPreview(tuple(spec_for(i) for i in range(2)))
    render = spec.parts[-1].render
    rect = Rect(3, 5, 42, 25)
    expected = render(rect)[::4, ::4]
    rendered_layers = 1 if frame_view else 2
    frame = spec.parts[-1].layer_uid if frame_view else None
    reads = []
    read = getattr(Selection, read_name)

    def recorded(self, region, *, step=1):
        window = read(self, region, step=step)
        reads.append((region, step, window.shape))
        return window

    monkeypatch.setattr(Selection, read_name, recorded)
    if kind == "packed":
        monkeypatch.setattr(
            Selection, "_unpack", lambda *a: pytest.fail("unpacked a minified mask")
        )
        actual, _ = previewed_indices(doc, spec, rect, step=4, frame=frame)
    else:
        actual = previewed_window(doc, spec, rect, step=4, frame=frame)

    assert reads == [
        (Rect(7, 9, 16, 14), 4, (4, 4)),
        (Rect(23, 9, 16, 14), 4, (4, 4)),
        (Rect(39, 9, 1, 14), 4, (4, 1)),
    ] * rendered_layers
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dense", [False, True], ids=["sparse", "dense"])
@pytest.mark.parametrize("kind", ["indexed", "nearest", "bilinear-exact", "bilinear"])
def test_a_wrapped_x_axis_with_a_transparent_y_axis_clears_reads_past_the_bottom(kind, dense):
    rng = np.random.default_rng(447)
    indexed = kind == "indexed"
    source = (rng.integers(0, 7, (5, 6), dtype=np.uint8) if indexed
              else rng.integers(1, 256, (5, 6, 4), dtype=np.uint8))
    if not indexed:
        source[..., 3] = 255
    shift = 1.5 if kind == "bilinear" else 1

    def mapper(x, y):
        u, v = x + shift, y + 2
        return tuple(np.broadcast_arrays(u, v)) if dense else (u, v)

    out = sample_warp(
        source,
        Rect(0, 0, 6, 5),
        mapper,
        edge=EdgeBehaviour.TRANSPARENT,
        edge_x=EdgeBehaviour.WRAP,
        sampling="nearest" if kind == "nearest" else "bilinear",
        clear_index=7 if indexed else None,
    )
    if kind == "bilinear":
        assert (out[3:, :, 3] == 0).all() and (out[:3, :, 3] == 255).all()
        return
    expected = np.roll(source, -1, axis=1)[2:]
    np.testing.assert_array_equal(out[:3], expected)
    assert (out[3:] == (7 if indexed else 0)).all()


@pytest.mark.parametrize("sampling", ["nearest", "bilinear"])
def test_a_transparent_x_axis_alone_clears_reads_past_the_right(sampling):
    source = np.full((4, 5, 4), 200, np.uint8)
    out = sample_warp(source, Rect(0, 0, 5, 4), lambda x, y: (x + 2, y - 9),
                      edge=EdgeBehaviour.CLAMP, edge_x=EdgeBehaviour.TRANSPARENT, sampling=sampling)
    assert (out[:, :3, 3] == 200).all() and (out[:, 3:, 3] == 0).all()


def test_indexed_transparent_on_the_x_axis_alone_needs_a_clear_index():
    with pytest.raises(ValueError, match="clear index"):
        sample_warp(np.zeros((3, 3), np.uint8), Rect(0, 0, 3, 3), lambda x, y: (x, y),
                    edge_x=EdgeBehaviour.TRANSPARENT)
    with pytest.raises(ValueError, match="horizontal edge"):
        sample_warp(np.zeros((3, 3, 4), np.uint8), Rect(0, 0, 3, 3), lambda x, y: (x, y),
                    box_mix=10, edge_x=EdgeBehaviour.WRAP)
