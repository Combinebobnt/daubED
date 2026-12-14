"""Edge Detection's detector, exact index writes, and shared operation seam."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import LayersPreview, preview_for, previewed_window
from daubed.core.selection import Selection
from daubed.ops.edge_detection import EdgeDetectionOperation, edge_detection_kernel
from daubed.ops.kernel import EdgeBehaviour, tiled, unplaced
from daubed.ops.over_layers import apply_over_layers, layers_refusal

_DEFAULTS = dict(
    operator="sobel", source="luma", direction="all", angle=0, threshold=15,
    grow=0, rgba_output="magnitude", ink_colour=(0, 0, 0, 255), edge_index=0,
)
_TAPS = {
    "sobel": ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1)),
    "prewitt": ((-1, 0, 1), (-1, 0, 1), (-1, 0, 1)),
    "scharr": ((-3, 0, 3), (-10, 0, 10), (-3, 0, 3)),
    "thin": ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1)),
}


def _kernel(**values):
    return edge_detection_kernel(**(_DEFAULTS | values))


def _doc(*pixels, palette=None):
    h, w = pixels[0].shape[:2]
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8 if palette is None else PixelKind.INDEX8,
        layers=[Layer(pixels=p.copy(), name=f"Layer {i}") for i, p in enumerate(pixels)],
        palette=palette, save_bit_depth=8 if palette is None else 4, offsets=Point(-3, 11),
    )


def _rgba_row(colours, height=5):
    return np.repeat(np.array([colours], dtype=np.uint8), height, axis=0)


def _grey_row(levels, height=5):
    return _rgba_row([(level, level, level, 255) for level in levels], height)


def _short_palette():
    return Palette.from_rgb_bytes(
        bytes([255, 255, 255, 12, 65, 230, 221, 6, 15, 0, 0, 0, 230, 30, 0, 255, 255, 255]),
        bytes([255, 0, 0, 255, 128]),
    )


def _oracle(rgba, operator, source, angle, threshold, grow):
    """Scalar responses in byte units. Only `sample` clamps coordinates."""
    h, w = rgba.shape[:2]
    planes = 3 if source == "rgb" else 1
    unit = {"luma": 255000, "rgb": 255, "alpha": 1}[source]
    scale = {"sobel": 4, "prewitt": 3, "scharr": 16, "laplacian": 4, "thin": 48}[operator]

    @cache
    def sample(y, x, channel):
        r, g, b, a = map(int, rgba[min(max(y, 0), h - 1), min(max(x, 0), w - 1)])
        if source == "alpha":
            return a
        if source == "luma":
            return (299 * r + 587 * g + 114 * b) * a
        return (r, g, b)[channel] * a

    @cache
    def field(y, x, channel):
        if operator != "thin":
            return sample(y, x, channel)
        return sum(
            wy * wx * sample(y + j - 1, x + i - 1, channel)
            for j, wy in enumerate((1, 2, 1)) for i, wx in enumerate((1, 2, 1))
        )

    @cache
    def gradient(y, x, channel):
        taps = _TAPS[operator]
        cells = [[field(y + j, x + i, channel) for i in (-1, 0, 1)] for j in (-1, 0, 1)]
        gx = sum(cells[j][i] * taps[j][i] for j in range(3) for i in range(3))
        gy = sum(cells[j][i] * taps[i][j] for j in range(3) for i in range(3))
        return gx, gy, math.hypot(gx, gy)

    @cache
    def thresholded(y, x):
        responses = []
        for c in range(planes):
            if operator == "laplacian":
                response = abs(
                    sample(y - 1, x, c) + sample(y + 1, x, c) + sample(y, x - 1, c)
                    + sample(y, x + 1, c) - 4 * sample(y, x, c)
                )
            else:
                gx, gy, m = gradient(y, x, c)
                if operator == "thin":
                    degrees = math.degrees(math.atan2(gy, gx)) % 180
                    axis = math.floor((degrees + 22.5) / 45) % 4
                    dy, dx = ((0, 1), (1, 1), (1, 0), (-1, 1))[axis]
                    if m <= gradient(y + dy, x + dx, c)[2] or m < gradient(y - dy, x - dx, c)[2]:
                        responses.append(0)
                        continue
                if angle is None:
                    response = m
                elif angle == 0:
                    response = abs(gx)
                elif angle == 90:
                    response = abs(gy)
                else:
                    a = math.radians(angle)
                    response = abs(gx * math.cos(a) + gy * math.sin(a))
            responses.append(min(255, response / (unit * scale)))
        return responses if max(responses) >= 255 * threshold / 100 else [0] * planes

    return np.array([
        [
            [max(thresholded(y + j, x + i)[c]
                 for j in range(-grow, grow + 1) for i in range(-grow, grow + 1))
             for c in range(planes)]
            for x in range(w)
        ]
        for y in range(h)
    ])


@pytest.mark.parametrize("operator", [*list(_TAPS), "laplacian"])
@pytest.mark.parametrize(
    "source,angle,grow", [("luma", None, 0), ("alpha", 37, 2), ("rgb", 127, 1)]
)
def test_matches_scalar_stencils_on_mixed_rgba(operator, source, angle, grow):
    rng = np.random.default_rng(423)
    rgba = rng.integers(0, 256, size=(9, 11, 4), dtype=np.uint8)
    rgba[1:5, :4, 3] = 0
    rgba[5:, :4, 3] = 255
    got = _kernel(
        operator=operator, source=source, direction="all" if angle is None else "angle",
        angle=angle or 0, threshold=13, grow=grow, rgba_output="transparent",
    )(rgba)
    channels = _oracle(rgba, operator, source, angle, 13, grow)
    strongest = channels.max(axis=2)
    expected = np.zeros_like(rgba)
    expected[..., 3] = np.floor(strongest + 0.5)
    visible = expected[..., 3] > 0
    expected[visible, :3] = np.floor(255 * channels[visible] / strongest[visible, None] + 0.5)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("operator", [*list(_TAPS), "laplacian"])
@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1)])
def test_small_axes_use_clamped_source_not_wrapped_or_zero_padded(operator, shape):
    rng = np.random.default_rng(121)
    rgba = rng.integers(0, 256, size=(*shape, 4), dtype=np.uint8)
    got = _kernel(operator=operator, source="alpha", grow=1, rgba_output="transparent")(rgba)
    expected = _oracle(rgba, operator, "alpha", None, 15, 1)[..., 0]
    np.testing.assert_array_equal(got[..., 3], np.floor(expected + 0.5))


@pytest.mark.parametrize("operator", [*list(_TAPS), "laplacian"])
def test_flat_partial_alpha_never_inks_at_threshold_zero(operator):
    rgba = _rgba_row([(52, 187, 207, 169)] * 7)
    assert np.array_equal(_kernel(operator=operator, threshold=0, rgba_output="ink")(rgba), rgba)


def test_rgb_detects_equal_luma_hues_that_brightness_ignores():
    """Mutation: route Colour channels through the luma source."""
    rgba = _rgba_row([(0, 0, 238, 255)] * 4 + [(77, 7, 0, 255)] * 4)
    values = dict(threshold=0, rgba_output="transparent")
    luma = _kernel(source="luma", **values)(rgba)
    rgb = _kernel(source="rgb", **values)(rgba)
    assert not luma.any()
    np.testing.assert_array_equal(rgb[2, 3:5], [(83, 8, 255, 238)] * 2)
    assert not _kernel(source="alpha", **values)(rgba).any()


def test_hidden_rgb_noise_cannot_change_premultiplied_edges():
    """Mutation: bypass alpha weighting in the source conversion."""
    clear = _rgba_row([(0, 0, 0, 0)] * 5 + [(160, 160, 160, 255)] * 5)
    noisy = clear.copy()
    noisy[:, :5, :3] = np.random.default_rng(36).integers(0, 256, size=(5, 5, 3), dtype=np.uint8)
    for source in ("luma", "rgb"):
        kernel = _kernel(source=source, threshold=0, rgba_output="transparent")
        expected = np.zeros_like(clear)
        expected[:, 4:6] = (255, 255, 255, 160)
        np.testing.assert_array_equal(kernel(clear), expected)
        np.testing.assert_array_equal(kernel(noisy), expected)


@pytest.mark.parametrize(
    "operator,peak", [("sobel", 255), ("prewitt", 255), ("scharr", 255), ("laplacian", 64)]
)
def test_full_step_peaks_direction_and_threshold_inclusivity(operator, peak):
    rgba = _grey_row([0] * 4 + [255] * 4)
    inclusive = 25 if operator == "laplacian" else 100
    opts = dict(
        operator=operator, direction="angle", threshold=inclusive, rgba_output="transparent"
    )
    expected = [0, 0, 0, peak, peak, 0, 0, 0]
    np.testing.assert_array_equal(_kernel(**opts)(rgba)[2, :, 3], expected)
    np.testing.assert_array_equal(_kernel(**opts)(rgba.transpose(1, 0, 2))[:, 2, 3],
                                  expected if operator == "laplacian" else np.zeros(8))
    across = _kernel(**(opts | {"angle": 90}))
    np.testing.assert_array_equal(across(rgba.transpose(1, 0, 2))[:, 2, 3], expected)
    assert bool(_kernel(**(opts | {"angle": 90, "threshold": 0}))(rgba).any()) == (
        operator == "laplacian"
    )
    if operator == "laplacian":
        assert not _kernel(**(opts | {"threshold": 26}))(rgba).any()


@pytest.mark.parametrize("operator", [*list(_TAPS), "laplacian"])
@pytest.mark.parametrize("slope", [-1, 1])
def test_diagonal_steps_match_oracle_and_reversing_polarity_keeps_the_ridges(operator, slope):
    y, x = np.mgrid[0:9, 0:9]
    rgba = np.full((9, 9, 4), 255, dtype=np.uint8)
    rgba[..., :3] = np.where((x + slope * (y - 4) >= 4)[..., None], 255, 0)
    inverse = rgba.copy()
    inverse[..., :3] = 255 - rgba[..., :3]
    kernel = _kernel(operator=operator, source="luma", threshold=0, rgba_output="transparent")
    actual = kernel(rgba)
    expected = _oracle(rgba, operator, "luma", None, 0, 0)[..., 0]
    assert np.count_nonzero(expected) > 0
    np.testing.assert_array_equal(actual[..., 3], np.floor(expected + 0.5))
    np.testing.assert_array_equal(kernel(inverse), actual)


@pytest.mark.parametrize(("angle", "row"), [(45, 1), (135, 3)])
@pytest.mark.parametrize("indexed", [False, True])
def test_perpendicular_diagonal_does_not_ink_at_threshold_zero(angle, row, indexed):
    # At the centre one corner tap contributes gx=1 and gy=-1 or +1.
    values = dict(source="alpha", direction="angle", angle=angle, threshold=0, rgba_output="ink")
    if indexed:
        palette = Palette(entries=np.array(
            [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 255]], np.uint8,
        ))
        pixels = np.zeros((5, 5, 1), np.uint8)
        pixels[row, 3, 0] = 1
        values.update(palette=palette, edge_index=2)
    else:
        pixels = np.zeros((5, 5, 4), np.uint8)
        pixels[row, 3, 3] = 1
    got = _kernel(**values)(pixels)
    assert not np.array_equal(got, pixels), "the fixture must still detect other edges"
    np.testing.assert_array_equal(got[2, 2], pixels[2, 2])


def test_thin_keeps_only_one_side_of_a_straight_tied_ridge():
    """Mutation: use >= for the forward peak comparison, keeping both columns."""
    rgba = _grey_row([0] * 4 + [255] * 5)
    opts = dict(operator="thin", rgba_output="transparent", threshold=100)
    kernel = _kernel(**opts)
    expected = np.zeros_like(rgba)
    expected[:, 4] = 255
    np.testing.assert_array_equal(kernel(rgba), expected)
    inverse = rgba.copy()
    inverse[..., :3] = 255 - rgba[..., :3]
    np.testing.assert_array_equal(kernel(inverse), expected)
    np.testing.assert_array_equal(kernel(rgba.transpose(1, 0, 2)), expected.transpose(1, 0, 2))
    grown = _kernel(**(opts | {"grow": 1}))(rgba)
    np.testing.assert_array_equal(np.flatnonzero(grown[2, :, 3]), [3, 4, 5])
    perpendicular = _kernel(**(opts | {"direction": "angle", "angle": 90, "threshold": 0}))
    assert not perpendicular(rgba).any()


def test_below_threshold_edges_cannot_grow():
    rgba = _grey_row([0, 0, 26, 26, 26, 128, 128])
    got = _kernel(threshold=40, grow=1, rgba_output="transparent")(rgba)
    np.testing.assert_array_equal(got[2, :, 3], [0, 0, 0, 102, 102, 102, 102])
    assert not _kernel(threshold=41, grow=1, rgba_output="transparent")(rgba).any()


@pytest.mark.parametrize("output,flat,edge", [("magnitude", 0, 128), ("inverted", 255, 127)])
def test_grey_outputs_preserve_alpha_and_hidden_rgb(output, flat, edge):
    left, right = (170, 10, 20, 0), (255, 255, 255, 128)
    rgba = _rgba_row([left, left, right, right])
    actual = _kernel(rgba_output=output)(rgba)
    expected = _rgba_row([left, left, (edge, edge, edge, 128), (flat, flat, flat, 128)])
    np.testing.assert_array_equal(actual, expected)


def test_transparent_output_keeps_channel_ratios_and_draws_on_both_sides_of_alpha_edge():
    left, right = (170, 10, 20, 0), (200, 100, 50, 128)
    rgba = _rgba_row([left, left, right, right])
    blank, edge = (0, 0, 0, 0), (255, 128, 64, 100)
    np.testing.assert_array_equal(
        _kernel(source="rgb", rgba_output="transparent")(rgba),
        _rgba_row([blank, edge, edge, blank]),
    )
    weak = _rgba_row([(0, 0, 0, 255), (1, 0, 0, 255)])
    assert not _kernel(threshold=0, rgba_output="transparent")(weak).any()
    assert (_kernel(threshold=0, rgba_output="ink")(weak)[..., :3] == 0).all()


def test_alpha_source_picks_up_a_black_silhouette_and_half_alpha_ink_composites():
    left, right = (170, 10, 20, 0), (0, 0, 0, 255)
    rgba = _rgba_row([left, left, right, right])
    assert not _kernel(rgba_output="transparent")(rgba).any()  # Black has no luma.
    actual = _kernel(source="alpha", rgba_output="ink", ink_colour=(255, 0, 0, 128))(rgba)
    expected = _rgba_row([left, (255, 0, 0, 128), (128, 0, 0, 255), right])
    np.testing.assert_array_equal(actual, expected)


def test_thin_with_grow_reads_the_outermost_source_tap_across_a_crop():
    """Mutation: shrink the operation's declared Thin plus Grow halo by one."""
    pixels = _grey_row([0, 0, 0, 0, 0, 0, 0, 255, 255, 0])
    doc = _doc(pixels)
    operation = EdgeDetectionOperation()
    values = {"operator": "thin", "grow": 1}
    crop = Rect(5, 2, 1, 1)
    # At x=6 the ridge survives because the smoothing tap at x=9 lowers
    # its forward neighbour. Grow spreads the surviving ridge back to x=5.
    render = operation.preview_window(values, doc)
    np.testing.assert_array_equal(render(crop), [[[255, 255, 255, 255]]])
    assert operation.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels[crop.slices()], [[[255, 255, 255, 255]]])


@pytest.mark.parametrize("operator,grow", [("sobel", 0), ("laplacian", 2), ("thin", 3)])
@pytest.mark.parametrize("indexed", [False, True])
def test_tiles_and_operation_crops_match_untiled_bytes(operator, grow, indexed):
    rng = np.random.default_rng(13)
    palette = _short_palette() if indexed else None
    # Larger than a production tile on both axes; the small tiles below
    # also force a separate tiling phase with halos wider than some cores.
    shape = (263, 267)
    pixels = (rng.integers(0, len(palette), size=shape, dtype=np.uint8) if indexed else
              rng.integers(0, 256, size=(*shape, 4), dtype=np.uint8))
    doc = _doc(pixels, palette=palette)
    values = {
        "operator": operator,
        "grow": grow,
        "source": "rgb",
        "rgba_output": "transparent",
        "edge_index": 4,
    }
    kernel = _kernel(**values, palette=palette)
    window = pixels[..., None] if indexed else pixels
    expected = kernel(window)
    radius = (3 if operator == "thin" else 1) + grow
    probe = window[:31, :33]
    small_tiles = tiled(unplaced(kernel), radius=radius, edge=EdgeBehaviour.CLAMP, tile=5)
    np.testing.assert_array_equal(small_tiles(probe, Rect(0, 0, 33, 31)), kernel(probe))
    if indexed:
        expected = expected[..., 0]

    operation = EdgeDetectionOperation()
    render = operation.preview_window(values, doc)
    for crop in (Rect(0, 3, 9, 7), Rect(250, 249, 17, 14), Rect(47, 31, 15, 9)):
        np.testing.assert_array_equal(render(crop), expected[crop.slices()])
    assert operation.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


@pytest.mark.parametrize("source", ["luma", "rgb", "alpha"])
def test_indexed_sources_match_scalar_oracle_and_do_not_change_the_palette(source):
    palette = _short_palette()
    indices = np.random.default_rng(20).integers(0, len(palette), size=(8, 9), dtype=np.uint8)
    rgba = palette.entries[indices]
    responses = _oracle(rgba, "thin", source, None, 17, 1)
    expected = np.where(responses.max(axis=2) > 0, 4, indices)
    doc = _doc(indices, palette=palette)
    values = {"operator": "thin", "source": source, "threshold": 17, "grow": 1, "edge_index": 4}
    assert EdgeDetectionOperation().apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.palette is palette


def test_exact_duplicate_edge_index_and_history_keep_every_other_byte():
    """Mutation: replace the chosen index with the first matching RGBA entry."""
    palette = _short_palette()
    indices = np.array([[1, 1, 2, 2, 0, 0, 5, 5]] * 5, dtype=np.uint8)
    doc = _doc(indices, palette=palette)
    operation = EdgeDetectionOperation()
    values = {"source": "rgb", "threshold": 0, "edge_index": 5}
    expected = indices.copy()
    expected[:, 3:5] = 5
    assert np.array_equal(palette.entries[0], palette.entries[5])
    preview = operation.preview_window(values, doc)(doc.rect)
    np.testing.assert_array_equal(preview, expected)
    revision = doc.active_layer.revision
    assert operation.apply(doc, values)
    assert doc.active_layer.revision == revision + 1
    items = doc.history.undo_items()
    assert len(items) == 1 and isinstance(items[0], SnapshotItem)
    assert items[0].description == "Edge Detection"
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.history.undo(doc) is items[0]
    np.testing.assert_array_equal(doc.active_layer.pixels, indices)
    assert doc.history.redo(doc) is items[0]
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.palette is palette
    assert doc.palette.to_alpha_bytes() == bytes([255, 0, 0, 255, 128])
    np.testing.assert_array_equal(doc.palette.entries, _short_palette().entries)
    assert doc.kind is PixelKind.INDEX8 and doc.save_bit_depth == 4
    assert doc.offsets == Point(-3, 11)


@pytest.mark.parametrize("index,alpha", [(2, 0), (4, 128), (209, 255)])
def test_index_output_keeps_selected_entry_alpha_and_resolves_short_palette(index, alpha):
    palette = _short_palette()
    indices = np.array([[1, 1, 3, 3]] * 2, dtype=np.uint8)
    doc = _doc(indices, palette=palette)
    operation = EdgeDetectionOperation()
    operation.set_option("edge_index", index)
    effective = min(len(palette) - 1, index)
    values = {"source": "alpha", "edge_index": index, "rgba_output": "inverted"}
    assert operation.option_state("edge_index", doc).value == effective
    assert operation.option_state_at("edge_index", {"edge_index": 253}, doc).value == 5
    assert operation.option("edge_index") == index
    expected = indices.copy()
    expected[:, 1:3] = effective
    np.testing.assert_array_equal(operation.preview_window(values, doc)(doc.rect), expected)
    assert operation.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert (doc.palette.entries[doc.active_layer.pixels[:, 1:3], 3] == alpha).all()
    assert operation.option("edge_index") == index


@pytest.mark.parametrize("flat", [(0, 5), (1, 2)])
def test_flat_indexed_ink_is_a_noop_even_when_indices_differ(flat):
    indices = np.array([[flat[0]] * 4 + [flat[1]] * 4], dtype=np.uint8)
    doc = _doc(indices, palette=_short_palette())
    operation = EdgeDetectionOperation()
    revision = doc.active_layer.revision
    assert not operation.apply(
        doc, {"source": "rgb", "threshold": 0, "edge_index": 4, "rgba_output": "ink"}
    )
    assert doc.active_layer.revision == revision
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(doc.active_layer.pixels, indices)


def test_hard_selection_reads_neighbours_outside_it_and_preserves_holes():
    pixels = _grey_row([16, 16, 16, 255, 255, 255])
    doc = _doc(pixels)
    mask = np.array([[True, False], [False, True], [True, True]])
    bounds = Rect(1, 1, 2, 3)  # The producing white column lies outside these bounds.
    doc.selection = Selection.from_mask(bounds, mask)
    op = EdgeDetectionOperation()
    expected = pixels.copy()
    expected[bounds.slices()][mask, :3] = 0
    expected[2:4, 2, :3] = 239
    np.testing.assert_array_equal(op.preview_window({}, doc)(doc.rect), expected)
    assert op.apply(doc, {})
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_truecolour_feathered_selection_blends_through_coverage_in_preview_and_apply():
    hidden, white = (240, 40, 20, 0), (255, 255, 255, 255)
    pixels = _rgba_row([hidden, hidden, white, white])
    doc = _doc(pixels)
    doc.selection = Selection.from_coverage(
        Rect(0, 2, 4, 1), np.array([[80, 128, 64, 64]], dtype=np.uint8)
    )
    values = {"source": "alpha", "rgba_output": "transparent"}
    expected = pixels.copy()
    expected[2, 1] = (255, 255, 255, 128)
    expected[2, 3] = (255, 255, 255, 191)
    op = EdgeDetectionOperation()
    crop = Rect(1, 1, 3, 3)
    np.testing.assert_array_equal(op.preview_window(values, doc)(crop), expected[crop.slices()])
    assert op.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_preview_reads_the_active_layer_not_the_visible_composite():
    bottom = _grey_row([0] * 3 + [255] * 5)
    top = _rgba_row([(0, 0, 0, 255)] * 2 + [(255, 255, 255, 0)] * 6)
    doc = _doc(bottom, top)
    doc.active_index = 1
    op = EdgeDetectionOperation()
    values = {"source": "alpha", "rgba_output": "transparent"}
    preview = preview_for(op, values, doc)
    assert preview.layer_uid == doc.active_layer.uid and not preview.pointwise
    expected = np.zeros_like(top)
    expected[:, 1:3] = 255
    np.testing.assert_array_equal(preview.render(doc.rect), expected)
    composed = previewed_window(doc, preview, doc.rect)
    assert op.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    np.testing.assert_array_equal(doc.layers[0].pixels, bottom)
    np.testing.assert_array_equal(composed, save_flatten(doc))


@pytest.mark.parametrize("indexed", [False, True])
def test_multi_layer_preview_matches_grouped_apply_and_exact_undo(indexed):
    palette = _short_palette() if indexed else None
    if indexed:
        layers = [np.array([[3] * x + [0] * (9 - x)] * 5, dtype=np.uint8) for x in (2, 4, 6)]
    else:
        layers = [_grey_row([27] * x + [255] * (9 - x)) for x in (2, 4, 6)]
    doc = _doc(*layers, palette=palette)
    doc.active_index = 1
    op = EdgeDetectionOperation()
    values = {"operator": "thin", "grow": 1, "edge_index": 4, "rgba_output": "ink"}
    preview = preview_for(op, values, doc, layers=[0, 2])
    assert isinstance(preview, LayersPreview) and not preview.pointwise
    assert [part.layer_uid for part in preview.parts] == [doc.layers[i].uid for i in (0, 2)]
    expected = (preview.parts[0].render(doc.rect), layers[1], preview.parts[1].render(doc.rect))
    assert not np.array_equal(expected[0], layers[0])
    assert not np.array_equal(expected[2], layers[2])
    outcome = apply_over_layers(
        op, doc, [2, 0], values, describe=lambda n: f"Edge Detection ({n} layers)"
    )
    assert outcome.changed == 2 and outcome.no_ops == 0
    assert doc.active_index == 1 and len(doc.history.undo_items()) == 1
    for layer, result in zip(doc.layers, expected):
        np.testing.assert_array_equal(layer.pixels, result)
    doc.history.undo(doc)
    for layer, original in zip(doc.layers, layers):
        np.testing.assert_array_equal(layer.pixels, original)


def test_schema_defaults_document_only_states_and_layer_refusals():
    op = EdgeDetectionOperation()
    assert op.options == _DEFAULTS
    assert all(option.tip for option in op.options_schema())
    rgba = _doc(_grey_row([27, 27, 230, 230]))
    indexed = _doc(np.array([[3, 3, 0, 0]], dtype=np.uint8), palette=_short_palette())
    tested = {"operator": "laplacian", "rgba_output": "magnitude"}
    for doc, disabled in (
        (None, set()),
        (rgba, {"edge_index"}),
        (indexed, {"rgba_output", "ink_colour"}),
    ):
        assert {
            name for name in op.options if not op.option_state_at(name, tested, doc).enabled
        } == disabled
    assert (
        op.option_state("rgba_output", indexed).reason
        == "Indexed images paint edges with the chosen palette index."
    )
    for doc in (rgba, indexed):
        explicit = _doc(doc.active_layer.pixels, palette=doc.palette)
        assert op.can_run(doc).enabled
        assert op.apply(doc, {}) and op.apply(explicit, _DEFAULTS)
        np.testing.assert_array_equal(doc.active_layer.pixels, explicit.active_layer.pixels)
        doc.active_layer.locked = True
        assert "locked" in layers_refusal(op, doc, [0])
        doc.active_layer.locked = False
        doc.active_layer.visible = False
        assert "hidden" in layers_refusal(op, doc, [0])
