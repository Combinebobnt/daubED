"""Surface Blur's numerical contract and operation seam, without registry setup."""

from math import exp, floor, fsum

import numpy as np
import pytest

from daubed import preset_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.ops import surface_blur
from daubed.ops.kernel import EdgeBehaviour, tiled, unplaced
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from daubed.ops.surface_blur import SurfaceBlurOperation, surface_blur_kernel
from tests.ops_fixtures import adversarial_palette


def _reference(pixels, radius, threshold):
    """Independent scalar oracle: collect samples for one centre at a time."""
    result = pixels.copy()
    if threshold == 0:
        return result
    height, width = pixels.shape[:2]
    sigma = radius / 2
    for y, x in np.ndindex(height, width):
        centre = tuple(map(int, pixels[y, x]))
        if not centre[3]:
            continue
        samples = []
        for sy in range(y - radius, y + radius + 1):
            for sx in range(x - radius, x + radius + 1):
                row, col = min(height - 1, max(0, sy)), min(width - 1, max(0, sx))
                r, g, b, alpha = map(int, pixels[row, col])
                distance = max(abs(r - centre[0]), abs(g - centre[1]), abs(b - centre[2]))
                if not alpha or distance >= threshold:
                    continue
                spatial = exp(-((sy - y) ** 2 + (sx - x) ** 2) / (2 * sigma**2))
                samples.append((spatial * (1 - distance / threshold) * alpha, (r, g, b)))
        total = fsum(weight for weight, _ in samples)
        for ch in range(3):
            value = fsum(weight * rgb[ch] for weight, rgb in samples) / total
            result[y, x, ch] = floor(value + 0.5)
    return result


def _grain(height, width):
    rng = np.random.default_rng(523)
    rgb = np.array([122, 141, 162]) + rng.integers(-7, 8, (height, width, 3))
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = rng.choice([0, 1, 88, 160, 255], (height, width))
    return rgba


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (8, 1), (7, 13)])
@pytest.mark.parametrize("radius,threshold", [(1, 0), (2, 1), (1, 9), (3, 24), (5, 255)])
def test_surface_matches_scalar_reference(shape, radius, threshold):
    pixels = _grain(*shape)[:, ::-1]
    original = pixels.copy()
    pixels.setflags(write=False)
    actual = surface_blur_kernel(radius, threshold)(pixels)
    np.testing.assert_array_equal(actual, _reference(original, radius, threshold))
    np.testing.assert_array_equal(pixels, original)


def test_surface_edge_vs_grain():
    rng = np.random.default_rng(748)
    # Within 0.1 BT.601 luma steps before grain, but very different hues.
    left = np.array([200, 0, 53]) + 5
    right = np.array([0, 112, 0]) + 5
    height, width = 13, 19
    split = 8
    pixels = np.full((height, width, 4), 255, dtype=np.uint8)
    pixels[:, :split, :3] = left + rng.integers(-5, 6, (height, split, 3))
    pixels[:, split:, :3] = right + rng.integers(-5, 6, (height, width - split, 3))
    kernel = surface_blur_kernel(2, 24)
    actual = kernel(pixels)
    # Zero the opposite side's weight independently without removing edge taps.
    for start, end, base in [(0, split, left), (split, width, right)]:
        isolated = pixels.copy()
        isolated[:, :start, 3] = 0
        isolated[:, end:, 3] = 0
        side = np.s_[:, start:end, :3]
        np.testing.assert_array_equal(actual[side], kernel(isolated)[side])
        assert np.mean((actual[side] - base) ** 2) < np.mean((pixels[side] - base) ** 2)


def test_surface_alpha_weights_and_hidden_rgb():
    pixels = np.array([[[53, 66, 71, 4], [62, 55, 80, 205], [70, 64, 86, 0]]], dtype=np.uint8)
    kernel = surface_blur_kernel(2, 24)
    actual = kernel(pixels)
    hidden_changed = pixels.copy()
    hidden_changed[0, 2, :3] = [49, 70, 65]
    np.testing.assert_array_equal(actual[:, :2], kernel(hidden_changed)[:, :2])
    np.testing.assert_array_equal(actual[:, :, 3], pixels[:, :, 3])
    np.testing.assert_array_equal(actual[:, 2], pixels[:, 2])
    np.testing.assert_array_equal(actual, _reference(pixels, 2, 24))
    assert not np.array_equal(actual[0, 0], pixels[0, 0])


def test_surface_same_colour_partial_alpha_plane_is_byte_exact():
    pixels = _grain(8, 9)
    visible = pixels[:, :, 3] != 0
    pixels[visible, :3] = (201, 103, 55)
    np.testing.assert_array_equal(surface_blur_kernel(5, 255)(pixels), pixels)


def test_surface_threshold_excludes_exact_cutoff_in_both_directions():
    pixels = np.array([[[0, 40, 50, 255], [255, 40, 50, 255]]], dtype=np.uint8)
    np.testing.assert_array_equal(surface_blur_kernel(5, 255)(pixels), pixels)


def test_surface_rounds_half_up_without_rounding_the_float_below_it_up():
    values = np.array([np.nextafter(0.5, 0), 0.5, np.nextafter(0.5, 1), 12.5, 254.5, 256.0])
    surface_blur._round_rgb(values, np.empty_like(values))
    np.testing.assert_array_equal(values, [0, 1, 1, 13, 255, 255])


@pytest.mark.parametrize("tile", [1, 4, 7])
def test_surface_is_byte_exact_across_tiles_and_workers(tile):
    pixels = _grain(9, 11)
    radius = 3
    kernel = surface_blur_kernel(radius, 24)
    expected = _reference(pixels, radius, 24)
    for workers in (1, 2):
        run = tiled(
            unplaced(kernel), radius=radius, edge=EdgeBehaviour.CLAMP, tile=tile, workers=workers
        )
        np.testing.assert_array_equal(run(pixels, Rect(19, -7, 11, 9)), expected)


def _document(pixels):
    h, w = pixels.shape[:2]
    return Document(
        size=Size(w, h),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.full_like(pixels, 245)), Layer(pixels=pixels.copy())],
        active_index=1,
    )


@pytest.mark.parametrize("feathered", [False, True], ids=["hard", "feathered"])
def test_surface_preview_and_apply_use_selection_only_for_writes(feathered, monkeypatch):
    monkeypatch.setattr(surface_blur, "_TILE", 4)
    pixels = _grain(12, 17)
    document = _document(pixels)
    bounds = Rect(3, 0, 10, 9)
    coverage = np.zeros(pixels.shape[:2], dtype=np.uint8)
    patch = coverage[bounds.slices()]
    patch[::3, :] = 255
    patch[:, 1::3] = 126 if feathered else 255
    selection = (
        Selection.from_coverage(bounds, patch) if feathered
        else Selection.from_mask(bounds, patch != 0)
    )
    commands.set_selection(document, selection)
    before_history = document.history.undo_items()
    before_revision = document.active_layer.revision
    bottom = document.layers[0].pixels.copy()
    operation = SurfaceBlurOperation()
    values = {"radius": 3, "threshold": 30}
    unmasked = _reference(pixels, **values)
    # Alpha is identical on both sides of the coverage blend. It cancels from
    # the premultiplied RGB lerp on visible pixels; the denominator 255 is odd.
    mixed = (
        pixels.astype(np.int32) * (255 - coverage[:, :, None])
        + unmasked.astype(np.int32) * coverage[:, :, None] + 127
    ) // 255
    expected = mixed.astype(np.uint8)
    assert np.any(pixels != expected)
    assert np.any(unmasked[coverage == 0] != pixels[coverage == 0])
    render = operation.preview_window(values, document)
    rects = [document.rect, Rect(0, 0, 7, 6), Rect(3, 4, 9, 4), Rect(15, 10, 2, 2)]
    previews = [render(rect) for rect in rects]
    assert document.history.undo_items() == before_history
    assert document.active_layer.revision == before_revision
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)

    assert operation.apply(document, values, NULL_PROGRESS)
    np.testing.assert_array_equal(document.active_layer.pixels, expected)
    np.testing.assert_array_equal(document.layers[0].pixels, bottom)
    for rect, preview in zip(rects, previews):
        np.testing.assert_array_equal(preview, document.active_layer.pixels[rect.slices()])
    assert len(document.history.undo_items()) == len(before_history) + 1
    assert document.history.undo_description == "Surface Blur"
    document.history.undo(document)
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)
    document.history.redo(document)
    np.testing.assert_array_equal(document.active_layer.pixels, expected)


def test_surface_cancel_after_a_changing_tile_preserves_history_and_redo():
    pixels = _grain(7, 11)
    document = _document(pixels)
    commands.set_layer_field(document, 1, "name", "rename for redo")
    document.history.undo(document)
    before, redo = document.history.undo_items(), document.history.redo_items()
    revision = document.active_layer.revision
    operation = SurfaceBlurOperation()
    assert not np.array_equal(operation.preview_window({}, document)(document.rect), pixels)
    progress = CancelAfter(2)
    with pytest.raises(Cancelled):
        operation.apply(document, {}, progress)
    assert [call[:2] for call in progress.calls] == [(0, 1), (1, 1)]
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)
    assert document.active_layer.revision == revision
    assert document.history.undo_items() == before
    assert document.history.redo_items() == redo


def test_surface_threshold_zero_is_a_no_op_with_no_history():
    pixels = _grain(6, 9)
    document = _document(pixels)
    operation = SurfaceBlurOperation()
    values = {"threshold": 0}
    revision = document.active_layer.revision
    assert not operation.apply(document, values, NULL_PROGRESS)
    assert not document.history.undo_items()
    assert document.active_layer.revision == revision
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)
    np.testing.assert_array_equal(operation.preview_window(values, document)(document.rect), pixels)


def test_surface_refuses_indexed_even_on_direct_calls():
    palette = adversarial_palette()
    pixels = np.arange(8, dtype=np.uint8).reshape(2, 4)
    document = Document(
        size=Size(4, 2),
        kind=PixelKind.INDEX8,
        palette=palette,
        layers=[Layer(pixels=pixels.copy())],
    )
    operation = SurfaceBlurOperation()
    availability = operation.availability(document)
    assert not availability.enabled
    assert "Convert to Truecolour" in availability.reason
    assert not operation.apply(document, {}, NULL_PROGRESS)
    assert operation.preview_window({}, document) is None
    assert not document.history.undo_items()
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)
    assert document.palette is palette


@pytest.mark.parametrize("name,value", [("locked", True), ("visible", False)])
def test_surface_uses_the_normal_active_layer_guard(name, value):
    document = _document(_grain(5, 7))
    operation = SurfaceBlurOperation()
    commands.set_layer_field(document, 0, name, value)
    assert operation.can_run(document).enabled
    commands.set_layer_field(document, 1, name, value)
    assert not operation.can_run(document).enabled


def test_surface_generated_schema_and_direct_value_normalization():
    operation = SurfaceBlurOperation()
    assert (operation.name, operation.title, operation.menu, operation.category) == (
        "surface_blur", "Surface Blur...", "effects", "Blur and Sharpen"
    )
    assert operation.dialog == ""
    assert operation.presets and operation.long_running and operation.per_layer
    assert not operation.pointwise_window
    radius, threshold = operation.options_schema()
    assert (radius.name, radius.label, radius.minimum, radius.maximum, radius.default) == (
        "radius", "Radius", 1, 5, 2
    )
    assert (threshold.name, threshold.label, threshold.minimum, threshold.maximum,
            threshold.default) == ("threshold", "Threshold", 0, 255, 24)
    assert [entry.label for entry in operation.help_entries()] == ["Preset", "Radius", "Threshold"]
    assert radius.tip and threshold.tip
    pixels = _grain(6, 9)
    document = _document(pixels)
    expected = _reference(pixels, 5, 255)
    values = {"radius": 80, "threshold": 500}
    np.testing.assert_array_equal(
        operation.preview_window(values, document)(document.rect), expected
    )
    assert operation.apply(document, values, NULL_PROGRESS)
    np.testing.assert_array_equal(document.active_layer.pixels, expected)


def test_surface_groups_edits_over_selected_layers():
    top = _grain(7, 11)
    bottom = np.roll(top, 1, axis=1)
    document = _document(top)
    document.layers[0].pixels[...] = bottom
    values = {"radius": 2, "threshold": 24}
    outcome = apply_over_layers(
        SurfaceBlurOperation(),
        document,
        [0, 1],
        values,
        describe=lambda count: f"Surface Blur ({count} layers)",
    )
    assert outcome.changed == 2
    assert document.active_index == 1
    assert len(document.history.undo_items()) == 1
    for layer, original in zip(document.layers, (bottom, top)):
        np.testing.assert_array_equal(layer.pixels, _reference(original, **values))
    document.history.undo(document)
    for layer, original in zip(document.layers, (bottom, top)):
        np.testing.assert_array_equal(layer.pixels, original)


def test_surface_preset_schema_round_trip_and_macro_replay(tmp_path):
    # The local stage has no dependency on installation in the global registry.
    operations = {"surface_blur": SurfaceBlurOperation}
    values = {"radius": 3, "threshold": 55}
    preset_store.save("Smooth grain", "surface_blur", values, tmp_path, operations)
    presets, failures = preset_store.load_all(tmp_path, "surface_blur", operations)
    assert not failures
    assert [(preset.name, preset.values) for preset in presets] == [("Smooth grain", values)]
    pixels = _grain(8, 11)
    document = _document(pixels)
    macro = Macro("surface", "Surface", (MacroStep("surface_blur", presets[0].values),))
    loaded = Macro.from_json_ready(macro.to_json_ready(), macro.name)
    outcome = replay(loaded, document, operations)
    assert outcome.completed and outcome.applied == 1
    np.testing.assert_array_equal(document.active_layer.pixels, _reference(pixels, **values))
