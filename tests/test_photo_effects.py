"""Independent numeric and cancellation checks for the two spatial corrections."""

import math

import numpy as np
import pytest

from daubed.core.document import blank_document
from daubed.core.geometry import Rect, Size
from daubed.core.photo_corrections import (
    LINEAR_LEVELS,
    encode_tone,
    linear_luminance,
    map_tone,
    rounded_byte,
)
from daubed.core.progress import CancelAfter, Cancelled, RecordingProgress
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through
from daubed.ops import kernel
from daubed.ops.photo_effects import LocalContrastOperation, VignetteOperation


def _document(pixels):
    doc = blank_document(Size(pixels.shape[1], pixels.shape[0]))
    doc.active_layer.pixels[:] = pixels
    return doc


def test_vignette_is_symmetric_and_keeps_rgb_under_zero_alpha():
    pixels = np.full((9, 17, 4), 128, dtype=np.uint8)
    pixels[1, 1] = [173, 30, 221, 0]
    doc = _document(pixels)
    out = VignetteOperation().preview_window({"amount": -100}, doc)(doc.rect)
    np.testing.assert_array_equal(out[:, 8], out[::-1, 8])
    np.testing.assert_array_equal(out[4, :], out[4, ::-1])
    np.testing.assert_array_equal(out[..., 3], pixels[..., 3])
    np.testing.assert_array_equal(out[1, 1], pixels[1, 1])
    assert out[4, 8, 0] == 128 > out[4, 0, 0]


def test_vignette_uses_the_document_centre_on_stepped_and_cropped_windows():
    pixels = np.full((39, 55, 4), 128, dtype=np.uint8)
    doc = _document(pixels)
    values = {"amount": 100, "size": 0, "softness": 65, "center_x": 100, "center_y": -100}
    render = VignetteOperation().preview_window(values, doc)
    full = render(doc.rect)
    assert full[0, -1, 0] == 128 < full[0, 0, 0]
    assert full[0, -1, 0] < full[-1, -1, 0]
    crop = Rect(3, 11, 34, 22)
    for step in (1, 2, 5):
        np.testing.assert_array_equal(render(crop, step=step), full[crop.slices()][::step, ::step])


def _decode(encoded):
    return encoded / 12.92 if encoded <= 0.04045 else ((encoded + 0.055) / 1.055) ** 2.4


def _encode(linear):
    linear = min(1, max(0, linear))
    return 12.92 * linear if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055


def _reference(pixels, radius, amount):
    h, w = pixels.shape[:2]
    luminance = {}
    channels = {}
    tones = {}
    for y in range(h):
        for x in range(w):
            channels[y, x] = [_decode(int(item) / 255) for item in pixels[y, x, :3]]
            luminance[y, x] = sum(a * b for a, b in zip(channels[y, x], (0.2126, 0.7152, 0.0722)))
            tones[y, x] = _encode(luminance[y, x])
    out = pixels.copy()
    for y in range(h):
        for x in range(w):
            if not pixels[y, x, 3]:
                continue
            weighted = weight = 0.0
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    j = min(max(y + dy, 0), h - 1)
                    i = min(max(x + dx, 0), w - 1)
                    tap = math.exp(-(dx * dx + dy * dy) / (2 * (radius / 2) ** 2))
                    visible = tap * int(pixels[j, i, 3]) / 255
                    weight += visible
                    weighted += visible * tones[j, i]
            tone = tones[y, x]
            change = max(-0.1, min(0.1, (tone - weighted / weight) * amount / 100))
            target = _decode(min(1, max(0, tone + change)))
            old = luminance[y, x]
            rgb = [c * target / old for c in channels[y, x]] if old else [target] * 3
            largest = max(rgb)
            if largest > 1:
                rgb = [
                    target + (value - target) * (1 - target) / (largest - target) for value in rgb
                ]
            out[y, x, :3] = [math.floor(_encode(value) * 255 + 0.5) for value in rgb]
    return out


@pytest.mark.parametrize("rows", [
    [(225, 117, 75, 255), (78, 127, 230, 117)],
    [(31, 31, 31, 255), (227, 227, 227, 255)],
])
def test_local_contrast_scalar_oracle_for_chromatic_and_capped_steps(rows):
    pixels = np.empty((3, 8, 4), dtype=np.uint8)
    pixels[:, :4], pixels[:, 4:] = rows
    doc = _document(pixels)
    out = LocalContrastOperation().preview_window({"amount": 100, "radius": 4}, doc)(doc.rect)
    assert not np.array_equal(out, pixels)
    np.testing.assert_array_equal(out, _reference(pixels, 4, 100))
    if rows[0][0] == 31:
        delta = out[1, 3:5, 0].astype(int) - [31, 227]
        assert -26 <= delta[0] <= -25 and 25 <= delta[1] <= 26


def test_local_contrast_neighbour_weight_excludes_hidden_rgb():
    pixels = np.full((1, 17, 4), 64, dtype=np.uint8)
    pixels[0, :, 3] = np.linspace(0, 255, 17, dtype=np.uint8)
    pixels[0, 0] = [255, 180, 255, 0]
    doc = _document(pixels)
    out = LocalContrastOperation().preview_window({"amount": 100, "radius": 4}, doc)(doc.rect)
    np.testing.assert_array_equal(out, pixels)


def test_local_contrast_changes_the_shoulders_and_radius_changes_the_reach():
    pixels = np.full((1, 81, 4), 255, dtype=np.uint8)
    pixels[:, :40, :3] = 50
    pixels[:, 40:, :3] = 160
    doc = _document(pixels)
    op = LocalContrastOperation()
    narrow = op.preview_window({"amount": 100, "radius": 4}, doc)(doc.rect)
    broad = op.preview_window({"amount": 100, "radius": 24}, doc)(doc.rect)
    soft = op.preview_window({"amount": -100, "radius": 24}, doc)(doc.rect)
    assert narrow[0, 39, 0] < 50 < soft[0, 39, 0]
    assert narrow[0, 40, 0] > 160 > soft[0, 40, 0]
    assert broad[0, 30, 0] < narrow[0, 30, 0] == 50
    assert broad[0, 50, 0] > narrow[0, 50, 0] == 160


@pytest.mark.parametrize("feather", [False, True])
def test_local_contrast_window_crosses_tile_and_selection_with_real_neighbours(
    monkeypatch, feather
):
    pixels = np.full((11, 550, 4), 255, dtype=np.uint8)
    pixels[:, :, :3] = 64
    pixels[:, :11, :3] = 196  # Visible neighbour just outside the selection.
    pixels[:, 270:276, :3] = 202
    doc = _document(pixels)
    operation = LocalContrastOperation()
    values = {"amount": 100, "radius": 8}
    monkeypatch.setattr(kernel, "_default_workers", lambda: 1)
    full = operation.preview_window(values, doc)(doc.rect)
    bounds = Rect(11, 0, 529, 11)
    assert full[5, 11, 0] < 64
    coverage = np.full((bounds.h, bounds.w), 137 if feather else 255, dtype=np.uint8)
    doc.selection = (Selection.from_coverage(bounds, coverage) if feather
                     else Selection.from_rect(bounds))
    expected = pixels.copy()
    expected[bounds.slices()] = blend_through(
        pixels[bounds.slices()], full[bounds.slices()], coverage
    )
    monkeypatch.setattr(kernel, "_default_workers", lambda: 3)
    render = operation.preview_window(values, doc)
    crop = Rect(6, 2, 273, 5)
    np.testing.assert_array_equal(render(crop), expected[crop.slices()])
    np.testing.assert_array_equal(render(doc.rect), expected)


@pytest.mark.parametrize("size", [Size(1, 1), Size(13, 1), Size(1, 13)])
def test_spatial_operations_work_on_one_pixel_axes(size):
    doc = blank_document(size, white_background=True)
    doc.active_layer.pixels[..., :3] = 130
    lp = LocalContrastOperation().preview_window({"amount": 100, "radius": 4}, doc)(doc.rect)
    vp = VignetteOperation().preview_window({"amount": -100, "size": 0}, doc)(doc.rect)
    np.testing.assert_array_equal(lp, doc.active_layer.pixels)
    if size == Size(1, 1):
        np.testing.assert_array_equal(vp, lp)
    else:
        assert vp[0, 0, 0] < 130


@pytest.mark.parametrize("checkpoint", [1, 3, -1])
def test_local_contrast_cancel_leaves_source_and_history_unchanged(checkpoint):
    pixels = np.random.default_rng(14).integers(0, 256, (43, 550, 4), dtype=np.uint8)
    control = _document(pixels)
    operation = LocalContrastOperation()
    values = {"amount": 67, "radius": 4}
    reports = RecordingProgress()
    assert operation.apply(control, values, reports)
    assert len(reports.calls) >= 4
    doc = _document(pixels)
    state = doc.history.is_clean
    with pytest.raises(Cancelled):
        operation.apply(
            doc, values, CancelAfter(len(reports.calls) if checkpoint == -1 else checkpoint)
        )
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    assert doc.history.is_clean == state and not doc.history.can_undo


def test_shared_tone_mapping_lifts_black_and_reaches_black_white_and_gamut():
    rgb = np.array([[0, 0, 0], [0, 134, 255], [0, 134, 255], [255, 32, 99]], dtype=np.uint8)
    linear = LINEAR_LEVELS[rgb]
    luma = linear_luminance(linear)
    out = map_tone(rgb, linear, luma, encode_tone(luma), np.array([0.37, 0, 1, 0.92]))
    np.testing.assert_array_equal(out[:3], [[94, 94, 94], [0, 0, 0], [255, 255, 255]])
    assert out[-1, 0] == 255 and out[-1, 2] > out[-1, 1] > 200
    np.testing.assert_array_equal(rounded_byte(np.array([0.5, 18.5, 254.5])), [1, 19, 255])
