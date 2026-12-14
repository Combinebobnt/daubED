"""Polar Coordinates: landmark donors, the two maps as inverses, and the seams
a ring's wrapped angle axis, its centre and its tangent points would show."""

import numpy as np
import pytest

from daubed import macro_store, preset_store
from daubed.core.geometry import Rect, Size
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS
from daubed.ops.distort import PolarCoordinatesOperation
from daubed.ops.macro import Macro, MacroStep, replay
from tests.test_warp import _document


def _grid_doc(w=8, h=8):
    entries = np.array([(i, 255 - i, 3 * i % 256, 255) for i in range(w * h)], np.uint8)
    return _document(np.arange(w * h, dtype=np.uint8).reshape(h, w), palette=Palette(entries))


def _opaque(w, h):
    rng = np.random.default_rng(447)
    pixels = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    return _document(pixels)


def _render(doc, **values):
    return PolarCoordinatesOperation().preview_window(values, doc)(doc.rect)


@pytest.mark.parametrize("mode, rotation, dest, donor", [
    ("to_polar", 0, (4, 1), (7, 5)),
    ("to_polar", 0, (1, 4), (2, 5)),
    ("to_polar", 0, (4, 6), (4, 5)),
    ("to_polar", 0, (6, 3), (6, 5)),
    ("to_polar", 90, (6, 3), (0, 5)),
    ("to_rectangular", 0, (0, 0), (3, 3)),
    ("to_rectangular", 0, (2, 7), (0, 5)),
    ("to_rectangular", 0, (4, 7), (5, 7)),
    ("to_rectangular", 0, (6, 4), (6, 3)),
    ("to_rectangular", 0, (7, 7), (5, 0)),
])
def test_indexed_landmarks(mode, rotation, dest, donor):
    out = _render(_grid_doc(), mode=mode, rotation=rotation, edge="clamp")
    assert out[dest[1], dest[0]] == donor[1] * 8 + donor[0]


def test_the_two_modes_are_inverse_maps():
    size = Size(23, 17)
    values = dict(radius=60, rotation=-37, centre_x=30, centre_y=-20)
    to_polar = PolarCoordinatesOperation._map(values | {"mode": "to_polar"}, size)
    to_rect = PolarCoordinatesOperation._map(values | {"mode": "to_rectangular"}, size)
    cx = size.w / 2 + (size.w - 1) * 30 / 200
    cy = size.h / 2 - (size.h - 1) * 20 / 200
    ring = min(size.w, size.h) / 2 * 0.6
    x, y = np.meshgrid(np.linspace(0.3, 22.7, 97), np.linspace(0.3, 16.7, 89))
    r = np.hypot(x - cx, y - cy)
    u, v = to_polar(x, y)
    keep = (r < ring) & (v > 0.5) & (u > 0.5) & (u < size.w - 0.5)
    assert keep.sum() > 500
    bx, by = to_rect(u[keep], v[keep])
    np.testing.assert_allclose(bx, x[keep], atol=1e-9)
    np.testing.assert_allclose(by, y[keep], atol=1e-9)


@pytest.mark.parametrize("sampling", ["bilinear", "supersample"])
@pytest.mark.parametrize("n", [8, 9])
def test_the_twelve_oclock_seam_stays_opaque_inside_the_rim(n, sampling):
    out = _render(_opaque(n, n), sampling=sampling, edge="transparent")
    y, x = np.mgrid[0:n, 0:n] + 0.5
    inside = np.hypot(x - n / 2, y - n / 2) <= n / 2 - 0.75
    assert (out[..., 3][inside] == 255).all()


def test_the_ring_centre_reads_a_whole_row():
    out = _render(_opaque(13, 9), sampling="bilinear", edge="transparent")
    assert out[4, 6, 3] == 255


@pytest.mark.parametrize("n", [9, 64])
def test_unrolling_an_inscribed_ring_reads_no_transparency(n):
    out = _render(_opaque(n, n), mode="to_rectangular", sampling="bilinear", edge="transparent")
    assert (out[..., 3] == 255).all()


def test_reads_past_the_rim_are_the_clear_index_or_clamped():
    entries = np.array([(10 * i, 9 * i, 8 * i, 255) for i in range(12)], np.uint8)
    entries[7, 3] = 0
    source = np.full((9, 13), 3, np.uint8)
    source[np.arange(9) % 2 == 0] = 4
    doc = _document(source, palette=Palette(entries), depth=4)
    row = _render(doc, edge="transparent")[4]
    assert list(row[:2]) == [7, 7] and list(row[-2:]) == [7, 7]
    assert 7 not in row[2:-2]
    assert 7 not in _render(doc, edge="clamp")


def test_defaults_and_the_no_clear_index_fallback():
    op = PolarCoordinatesOperation()
    assert {option.name: option.default for option in op.options_schema()} == dict(
        edge="transparent", sampling="nearest", mode="to_polar", radius=100, rotation=0,
        centre_x=0, centre_y=0)
    entries = np.array([(20 * i, 7 * i, 5 * i, 255) for i in range(12)], np.uint8)
    doc = _document(np.arange(72, dtype=np.uint8).reshape(6, 12) % 12, palette=Palette(entries))
    state = op.option_state_at("edge", {"edge": "transparent"}, doc)
    assert state.value == "clamp" and state.disabled_choices
    np.testing.assert_array_equal(_render(doc), _render(doc, edge="clamp"))


@pytest.mark.parametrize("mode", ["to_polar", "to_rectangular"])
def test_one_pixel_is_identity(mode):
    doc = _document(np.array([[[9, 8, 7, 255]]], np.uint8))
    op = PolarCoordinatesOperation()
    assert op._warp({"mode": mode}, doc).mapper is None
    assert not op.apply(doc, {"mode": mode}, NULL_PROGRESS)


@pytest.mark.parametrize("mode", ["to_polar", "to_rectangular"])
def test_preview_matches_apply_at_a_stepped_window_with_one_undo(mode):
    doc = _opaque(37, 29)
    original = doc.active_layer.pixels.copy()
    op = PolarCoordinatesOperation()
    values = dict(mode=mode, sampling="bilinear", rotation=33, radius=120, centre_x=-25)
    window = Rect(3, 5, 31, 22)
    stepped = op.preview_window(values, doc)(window, 3)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(stepped, doc.active_layer.pixels[window.slices()][::3, ::3])
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)


def test_preset_and_macro_round_trip(tmp_path):
    op = PolarCoordinatesOperation()
    values = dict(edge="mirror", sampling="supersample", mode="to_rectangular", radius=142,
                  rotation=-90, centre_x=10, centre_y=-5)
    preset_store.save("Unroll", op.name, values, tmp_path)
    presets, errors = preset_store.load_all(tmp_path, op.name)
    assert not errors and presets[0].values == values
    macro_store.save(Macro("unroll", "Unroll", (MacroStep(op.name, presets[0].values),)), tmp_path)
    macros, errors = macro_store.load_all(tmp_path)
    assert not errors and macros[0].steps[0].values == values
    doc = _opaque(15, 11)
    expected = op.preview_window(values, doc)(doc.rect)
    assert replay(macros[0], doc).applied == 1
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
