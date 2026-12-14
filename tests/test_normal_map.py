"""Normal Map from synthetic height fields, through the same seam the UI uses."""

from itertools import product

import numpy as np
import pytest
from ops_fixtures import indexed_doc, opaque_rgba_doc, rgba_doc

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled, RecordingProgress
from daubed.core.selection import Selection
from daubed.ops import Operation
from daubed.ops.kernel import EdgeBehaviour, tiled, unplaced
from daubed.ops.macro import Macro, MacroStep, check
from daubed.ops.normal_map import NormalMapOperation, encode_normals, normal_map_kernel


def _gray(height):
    pixels = np.full((*height.shape, 4), 255, dtype=np.uint8)
    pixels[..., :3] = height[..., None]
    return pixels


def _document(pixels):
    h, w = pixels.shape[:2]
    return Document(
        Size(w, h), PixelKind.RGBA8, layers=[Layer(pixels=pixels.copy(), name="Height")]
    )


def _apply(pixels, **values):
    document = _document(pixels)
    assert NormalMapOperation().apply(document, values, NULL_PROGRESS)
    return document.active_layer.pixels


def _decode(pixels):
    # GZDoom's main.fp, ApplyNormalMap, before optional negation of y.
    return (pixels[..., :3].astype(np.float64) - 128) / 127


def _pyramid():
    y, x = np.mgrid[-16:17, -16:17]
    return _gray(12 * (16 - np.maximum(abs(y), abs(x))))


@pytest.mark.parametrize("source", ["brightness", "red", "green", "blue", "alpha"])
def test_flat_is_exact_in_every_mode(source):
    pixels = np.full((4, 5, 4), (17, 95, 233, 255), dtype=np.uint8)
    flat = np.full_like(pixels, (128, 128, 255, 255))
    for depth, smoothing, invert, green, wrap in product(
        (1, 8, 100), (0, 2, 20), (False, True), ("up", "down"), (False, True),
    ):
        np.testing.assert_array_equal(
            _apply(pixels, source=source, depth=depth, smoothing=smoothing,
                   invert=invert, green=green, wrap=wrap),
            flat,
        )


@pytest.mark.parametrize("axis", ["x", "y"])
def test_ramp_encoding_matches_the_engine_decode(axis):
    """Revert: use half-up rounding with `(n + 1) / 2 * 255`."""
    y, x = np.mgrid[:9, :11]
    # 15 * 17/255 = 1 exactly, for a 45-degree normal.
    height = 17 * (x if axis == "x" else y)
    raw = _apply(_gray(height), source="red", depth=15, green="down")
    ideal = np.array((-1, 0, 1) if axis == "x" else (0, -1, 1)) / np.sqrt(2)
    got = _decode(raw)[1:-1, 1:-1]
    np.testing.assert_allclose(got, np.broadcast_to(ideal, got.shape), atol=0.5 / 127, rtol=0)


def test_encoding_helper_handles_axis_aligned_normals():
    vectors = np.array(((-1, 0, 0), (0, 1, 0), (0, 0, 1)), dtype=np.float64)
    np.testing.assert_array_equal(
        encode_normals(vectors), ((1, 128, 128), (128, 255, 128), (128, 128, 255))
    )


def test_green_up_pyramid_lights_on_its_upper_face():
    """Revert: omit the green-up flip of the normal's image-space y."""
    pixels = _pyramid()
    up = _apply(pixels, green="up")
    down = _apply(pixels, green="down")
    assert up[8, 16, 1] > 128 > down[8, 16, 1]
    assert up[16, 8, 0] < 128
    np.testing.assert_array_equal(up[..., 0], down[..., 0])

    # ApplyNormalMap flips green before the image-space tangent frame.
    normal = _decode(up) * (1, -1, 1)
    light = np.array((0, -1, 1)) / np.sqrt(2)
    lit = np.maximum(0, normal @ light)
    assert lit[8, 16] > lit[24, 16]


@pytest.mark.parametrize("depth", [8, 32])
def test_depth_sets_the_ramp_tilt(depth):
    pixels = _gray(np.tile(5 * np.arange(32), (7, 1)))
    nx, _, nz = _decode(_apply(pixels, depth=depth))[3, 8]
    assert np.arctan2(-nx, nz) == pytest.approx(np.arctan(depth * 5 / 255), abs=1 / 127)


def test_invert_mirrors_red_and_green_on_an_opaque_pyramid():
    pixels = _pyramid()
    normal = _apply(pixels)
    inverted = _apply(pixels, invert=True)
    assert normal[16, 8, 0] < 128 < inverted[16, 8, 0]
    np.testing.assert_array_equal(normal[..., :2].astype(int) + inverted[..., :2], 256)
    np.testing.assert_array_equal(normal[..., 2:], inverted[..., 2:])


@pytest.mark.parametrize(
    "source, slope", [("brightness", 0.587), ("red", 0), ("green", 1), ("blue", 0)]
)
def test_height_channel_and_opacity_set_the_slope(source, slope):
    pixels = np.full((7, 32, 4), (21, 0, 74, 160), dtype=np.uint8)
    pixels[..., 1] = 8 * np.arange(32)
    nx, _, nz = _decode(_apply(pixels, source=source, depth=15))[3, 8]
    assert -nx / nz == pytest.approx(15 * slope * 8 / 255 * 160 / 255, abs=0.006)


@pytest.mark.parametrize("invert", [False, True])
def test_alpha_source_reads_no_rgb(invert):
    pixels = np.full((9, 12, 4), 0, dtype=np.uint8)
    pixels[..., 3] = 20 * np.arange(12)
    other = pixels.copy()
    other[..., :3] = opaque_rgba_doc(w=12, h=9).active_layer.pixels[..., :3]
    first = _apply(pixels, source="alpha", invert=invert)
    np.testing.assert_array_equal(first, _apply(other, source="alpha", invert=invert))
    assert (int(first[4, 4, 0]) - 128) * (1 if invert else -1) > 0


def test_smoothing_keeps_the_sub_byte_slopes_of_a_staircase():
    """Revert: round the blurred height back to byte levels before Sobel."""
    height = np.tile(50 + np.arange(128) // 4, (9, 1))
    normal = _decode(_apply(_gray(height), source="red", depth=100, smoothing=2))
    nx, _, nz = normal[4, 8:-8].T
    slope = -nx / nz / 100
    assert np.all(slope > 0)
    assert slope.mean() == pytest.approx(1 / (4 * 255), abs=0.00003)


def test_wrap_matches_every_quarter_of_a_two_by_two_repeat():
    """Revert: select CLAMP even with Wrap enabled."""
    y, x = np.mgrid[:64, :64]
    pixels = _gray(np.where((x < 32) ^ (y < 32), 192, 48))
    got = _apply(pixels, smoothing=2)
    repeated = _apply(np.tile(pixels, (2, 2, 1)), smoothing=2)
    np.testing.assert_array_equal(repeated, np.tile(got, (2, 2, 1)))
    # The two samples on opposite sides of each seam see the same rise/fall.
    assert got[16, 0, 0] == got[16, -1, 0] > 128
    assert got[0, 16, 1] == got[-1, 16, 1] < 128
    assert _apply(pixels, smoothing=2, wrap=False)[16, 0, 0] == 128


@pytest.mark.parametrize("invert", [False, True])
def test_sprite_silhouette_points_outward_and_ignores_hidden_rgb(invert):
    pixels = np.zeros((24, 26, 4), dtype=np.uint8)
    body = (slice(5, 19), slice(7, 21))
    pixels[body] = (0, 0, 0, 255) if invert else (255, 255, 255, 255)
    other = pixels.copy()
    other[other[..., 3] == 0, :3] = 210
    got = _apply(pixels, invert=invert)
    np.testing.assert_array_equal(got, _apply(other, invert=invert))
    np.testing.assert_array_equal(got[..., 3], 255)
    assert got[12, 7, 0] < 128 < got[12, 20, 0]
    assert got[18, 14, 1] < 128 < got[5, 14, 1]


@pytest.mark.parametrize("edge", [EdgeBehaviour.WRAP, EdgeBehaviour.CLAMP])
def test_max_smoothing_is_identical_across_tiles_and_worker_counts(edge):
    pixels = rgba_doc(w=521, h=271).active_layer.pixels
    rect = Rect(0, 0, 521, 271)
    kernel = normal_map_kernel("brightness", 76, 20, False, "up", edge)
    direct = kernel(pixels)
    parallel = tiled(unplaced(kernel), radius=21, edge=edge, tile=256)(pixels, rect)
    serial = tiled(unplaced(kernel), radius=21, edge=edge, tile=256, workers=1)(pixels, rect)
    np.testing.assert_array_equal(parallel, direct)
    np.testing.assert_array_equal(serial, parallel)
    np.testing.assert_array_equal(_apply(pixels, depth=76, smoothing=20,
                                         wrap=edge is EdgeBehaviour.WRAP), direct)


@pytest.mark.parametrize("feathered", [False, True])
def test_selection_bounds_the_write_and_blends_by_coverage(feathered):
    document = opaque_rgba_doc(w=27, h=31)
    before = document.active_layer.pixels.copy()
    values = {"smoothing": 3, "depth": 37}
    full = _apply(before, **values)
    bounds = Rect(4, 7, 11, 13)
    region = bounds.slices()
    want = before.copy()
    if feathered:
        coverage = np.tile(np.array([64, 128, 255, 0, 255, 255, 255, 0, 255, 128, 64],
                                    dtype=np.uint8), (bounds.h, 1))
        document.selection = Selection.from_coverage(bounds, coverage)
        a = coverage[..., None].astype(int)
        want[region] = ((255 - a) * before[region] + a * full[region] + 127) // 255
    else:
        document.selection = Selection.from_rect(bounds)
        want[region] = full[region]
    rect = Rect(1, 5, 19, 11)
    operation = NormalMapOperation()
    shown = operation.preview_window(values, document)(rect)
    assert operation.apply(document, values, NULL_PROGRESS)
    np.testing.assert_array_equal(document.active_layer.pixels, want)
    np.testing.assert_array_equal(shown, want[rect.slices()])


def test_apply_records_one_undo_step_and_redo_restores_its_bytes():
    document = rgba_doc()
    before = document.active_layer.pixels.copy()
    operation = NormalMapOperation()
    expected = operation.preview_window({}, document)(document.rect)
    assert operation.apply(document, {}, NULL_PROGRESS)
    assert [item.description for item in document.history.undo_items()] == ["Normal Map"]
    assert document.history.undo(document)
    np.testing.assert_array_equal(document.active_layer.pixels, before)
    assert document.history.redo(document)
    np.testing.assert_array_equal(document.active_layer.pixels, expected)


@pytest.mark.parametrize("w, h", [(1, 1), (1, 7), (7, 1), (3, 5)])
@pytest.mark.parametrize("wrap", [False, True])
def test_max_smoothing_on_tiny_images(w, h, wrap):
    document = rgba_doc(w=w, h=h)
    values = {"smoothing": 20, "wrap": wrap}
    operation = NormalMapOperation()
    shown = operation.preview_window(values, document)(document.rect)
    assert operation.apply(document, values, NULL_PROGRESS)
    np.testing.assert_array_equal(document.active_layer.pixels, shown)
    if w == 1:
        np.testing.assert_array_equal(shown[..., 0], 128)
    if h == 1:
        np.testing.assert_array_equal(shown[..., 1], 128)


def test_indexed_refusal_is_the_reason_seen_by_macros():
    operation = NormalMapOperation()
    document = indexed_doc()
    reason = (
        "This document is indexed: a normal map is truecolour data, not colours from the palette. "
        "Use Image > Convert to Truecolour first, or run Effects > Texture > Normal Map from the "
        "menu, which makes a new image."
    )
    assert Operation.opens_new_image is False
    assert operation.opens_new_image is True
    assert not operation.can_run(document).enabled
    assert operation.can_run(document).reason == reason
    macro = Macro("normals", "Normals", (MacroStep("normal_map"),))
    assert reason in check(macro, document)
    assert operation.preview_window({}, document) is None
    assert not operation.apply(document, {}, NULL_PROGRESS)
    assert not document.history.undo_items()


def test_progress_cancel_at_last_checkpoint_leaves_document_untouched():
    document = rgba_doc(w=261, h=259)
    before = document.active_layer.pixels.copy()
    operation = NormalMapOperation()
    progress = CancelAfter(6)
    with pytest.raises(Cancelled):
        operation.apply(document, {"smoothing": 2}, progress)
    assert progress.calls[-1] == (5, 5, "Preparing edit")
    assert not document.history.undo_items()
    np.testing.assert_array_equal(document.active_layer.pixels, before)

    completed = RecordingProgress()
    assert operation.apply(document, {"smoothing": 2}, completed)
    assert [done for done, _, _ in completed.calls] == list(range(6))


def test_dialog_options_text_tips_and_sliders(qapp):
    from daubed.ui.operation_dialog import OperationDialog
    from daubed.ui.option_fields import OptionSliderField

    operation = NormalMapOperation()
    dialog = OperationDialog(operation, rgba_doc())
    try:
        assert dialog.windowTitle() == "Normal Map..."
        assert dialog.preview_box is not None and not dialog.preview_box.isChecked()
        assert dialog.values() == {"source": "brightness", "depth": 8, "smoothing": 0,
                                   "invert": False, "green": "up", "wrap": True}
        assert list(dialog._labels) == ["source", "depth", "smoothing", "invert", "green", "wrap"]
        assert [label.text() for label in dialog._labels.values()] == [
            "Height from",
            "Depth",
            "Smoothing",
            "Invert height",
            "Green channel",
            "Wrap around edges",
        ]
        fields = {name: field for name, (_, field) in dialog._resettable.items()}
        assert {name for name, field in fields.items() if isinstance(field, OptionSliderField)} == {
            "depth", "smoothing",
        }
        assert (fields["depth"].slider.minimum(), fields["depth"].slider.maximum()) == (1, 100)
        assert (fields["smoothing"].slider.minimum(), fields["smoothing"].slider.maximum()) == (
            0,
            20,
        )
        assert all(field.isEnabled() and field.toolTip() for field in fields.values())
        assert "8 px" in fields["depth"].toolTip() and "128 px texture" in fields["depth"].toolTip()
        assert [fields["source"].itemText(i) for i in range(fields["source"].count())] == [
            "Brightness", "Red", "Green", "Blue", "Alpha",
        ]
        assert [fields["green"].itemText(i) for i in range(fields["green"].count())] == [
            "Up (OpenGL, GZDoom)", "Down (DirectX)",
        ]
        assert dialog.preset_row is not None
    finally:
        dialog.deleteLater()
