"""Discrete donor choice, indexed fidelity, and straight-alpha diffusion."""

import numpy as np
import pytest
from test_warp import _document, _scalar_tap

from daubed.core.geometry import Rect
from daubed.core.noise import hash32
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS
from daubed.core.selection import Selection
from daubed.core.warp import sample_warp
from daubed.ops.distort import FrostedGlassOperation


def donor(x, y, seed, radius):
    disk = [(dx, dy) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
            if dx**2 + dy**2 <= radius**2]
    dx, dy = disk[hash32(x, y, seed, 10 << 8) * len(disk) // 2**32]
    return x + dx, y + dy


def soft_pixel(pixels, x, y, edge, softness):
    def tap(dx, dy):
        return _scalar_tap(pixels, x + dx, y + dy, edge, (0, 0, 0, 0))
    if not softness:
        return tap(0, 0)
    r, g, b, a = map(int, tap(0, 0))
    weight = 900 - 8 * softness
    alpha = a * weight
    rgb = [alpha * c for c in (r, g, b)]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                r, g, b, a = map(int, tap(dx, dy))
                alpha += a * softness
                rgb = [p + a * c * softness for p, c in zip(rgb, (r, g, b))]
    opacity = int(alpha / 900 + .5)
    return (*(int(p / alpha + .5) for p in rgb), opacity) if opacity else (0, 0, 0, 0)


def index_palette(*, clear=True):
    entries = np.array([[i * 12, i * 15, i * 17, 255] for i in range(16)], np.uint8)
    entries[7] = entries[2]
    if clear:
        entries[5:7, 3] = 0
    entries[8, 3] = 127
    return Palette(entries, trns_length=9)


@pytest.mark.parametrize("radius", [1, 3, 16])
@pytest.mark.parametrize("edge", ["clamp", "wrap", "mirror", "transparent"])
def test_disk_pick_copies_the_raw_index(radius, edge):
    original = np.arange(63, dtype=np.uint8).reshape(7, 9) % 16
    doc = _document(original, palette=index_palette(), depth=4)
    op = FrostedGlassOperation()
    values = {"radius": radius, "seed": 111, "softness": 100, "edge": edge}
    out = op.preview_window(values, doc)(doc.rect)
    expected = [[_scalar_tap(original, *donor(x, y, 111, radius), edge, 5)
                 for x in range(9)] for y in range(7)]
    np.testing.assert_array_equal(out, expected)
    assert not np.array_equal(op.preview_window({**values, "seed": 17}, doc)(doc.rect), out)


def test_selected_pixel_reads_duplicate_index_outside_selection():
    pixels = np.full((5, 7), 2, dtype=np.uint8)
    pixels[2, 3] = pixels[2, 5] = 7  # duplicate colours, not duplicate IDs
    selection = Selection.from_rect(Rect(2, 2, 1, 1))
    doc = _document(pixels, palette=index_palette(), depth=4, selection=selection)
    expected = pixels.copy()
    expected[2, 2] = 7
    op = FrostedGlassOperation()
    for radius in (1, 3):
        values = {"radius": radius, "seed": 111, "softness": 100}
        render = op.preview_window(values, doc)
        np.testing.assert_array_equal(render(doc.rect), expected)
        np.testing.assert_array_equal(render(Rect(2, 2, 1, 1)), [[7]])
        assert op.apply(doc, values, NULL_PROGRESS)
        np.testing.assert_array_equal(doc.active_layer.pixels, expected)
        assert doc.history.undo(doc)


@pytest.mark.parametrize("shape", [(7, 9), (1, 5), (5, 1), (1, 1)])
@pytest.mark.parametrize("edge", ["clamp", "wrap", "mirror", "transparent"])
@pytest.mark.parametrize("softness", [0, 35, 100])
def test_weighted_rgba_taps_against_scalar_oracle(shape, edge, softness):
    h, w = shape
    pixels = np.random.default_rng(355).integers(0, 256, (h, w, 4), dtype=np.uint8)
    pixels[::2, ::2, 3] = 0  # nonzero hidden RGB, exact only on the zero-softness path
    doc = _document(pixels)
    render = FrostedGlassOperation().preview_window(
        {"radius": 3, "softness": softness, "seed": 111, "edge": edge}, doc)
    expected = [[soft_pixel(pixels, *donor(x, y, 111, 3), edge, softness) for x in range(w)]
                for y in range(h)]
    np.testing.assert_array_equal(render(doc.rect), expected)


@pytest.mark.parametrize("softness,alpha", [(0, 127), (35, 87), (100, 14)])
def test_softness_is_premultiplied_and_centred_on_donor(softness, alpha):
    pixels = np.full((5, 7, 4), [0, 255, 0, 0], dtype=np.uint8)
    pixels[2, 3] = (255, 0, 0, 127)
    rect = Rect(2, 2, 1, 1)
    doc = _document(pixels, selection=Selection.from_rect(rect))
    op = FrostedGlassOperation()
    values = {"radius": 1, "seed": 111, "softness": softness}
    expected = (255, 0, 0, alpha)
    np.testing.assert_array_equal(op.preview_window(values, doc)(rect)[0, 0], expected)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels[2, 2], expected)


@pytest.mark.parametrize("softness,alpha", [(35, 10), (100, 28)])
def test_transparent_taps_keep_weight_and_donor_is_not_preclamped(softness, alpha):
    doc = _document(np.array([[[65, 31, 239, 255]]], dtype=np.uint8))
    op = FrostedGlassOperation()
    values = {"radius": 1, "seed": 111, "softness": softness, "edge": "transparent"}
    expected = [[[65, 31, 239, alpha]]]
    np.testing.assert_array_equal(op.preview_window(values, doc)(doc.rect), expected)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


@pytest.mark.parametrize("mix,channels,sampling,shift,error", [
    (-1, 4, "bilinear", 0, ValueError), (101, 4, "bilinear", 0, ValueError),
    (3.5, 4, "bilinear", 0, TypeError), (35, 1, "bilinear", 0, ValueError),
    (35, 4, "supersample", 0, ValueError), (35, 4, "bilinear", .25, ValueError),
])
def test_box_mix_rejects_incompatible_requests(mix, channels, sampling, shift, error):
    pixels = np.zeros((2, 3) if channels == 1 else (2, 3, channels), dtype=np.uint8)
    with pytest.raises(error):
        sample_warp(pixels, Rect(0, 0, 2, 2), lambda x, y: (x + shift, y),
                    box_mix=mix, sampling=sampling)
