"""Independent pixel oracles and edit lifecycle for the four new blurs."""

from math import ceil, cos, floor, fsum, hypot, radians, sin

import numpy as np
import pytest

from daubed import preset_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS, path_blurs
from daubed.ops.box_blur import BoxBlurOperation, box_blur_kernel
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from daubed.ops.path_blurs import MotionBlurOperation, RadialBlurOperation, ZoomBlurOperation
from tests.ops_fixtures import adversarial_palette

CASES = [
    (MotionBlurOperation, {"distance": 7, "angle": 33, "centered": False}, "distance"),
    (ZoomBlurOperation, {"amount": 50, "centre_x": -100, "centre_y": 50}, "amount"),
    (RadialBlurOperation, {"angle": 90, "centre_x": -100, "centre_y": 50}, "angle"),
    (BoxBlurOperation, {"radius": 2}, "radius"),
]


def _doc(pixels, *others):
    h, w = pixels.shape[:2]
    return Document(Size(w, h), PixelKind.RGBA8,
                    layers=[Layer(pixels=a.copy()) for a in (pixels, *others)])


def _fixture(h, w):
    rgba = np.random.default_rng(361).integers(0, 256, (h, w, 4), dtype=np.uint8)
    rgba[::2, ::3, 3] = 0
    return rgba


def _render(cls, rgba, **values):
    doc = _doc(rgba)
    return cls().preview_window(values, doc)(doc.rect)


def _pixel(pixels, weighted_taps):
    h, w = pixels.shape[:2]
    taps = [(weight, tuple(map(int, pixels[min(h-1, max(0, y)), min(w-1, max(0, x))])))
            for x, y, weight in weighted_taps]
    total = fsum(weight * rgba[3] for weight, rgba in taps)
    alpha = floor(total + 0.50000000001)
    if not alpha:
        return (0, 0, 0, 0)
    rgb = [floor(fsum(weight * rgba[3] * rgba[c] for weight, rgba in taps) / total + 0.50000000001)
           for c in range(3)]
    return (*rgb, alpha)


def _path_reference(pixels, name, values, *, rect=None, sample_cap=None):
    h, w = pixels.shape[:2]
    # Scalar oracle in integer-centred rather than edge coordinates.
    cx = (w-1) * (1 + values.get("centre_x", 0) / 100) / 2
    cy = (h-1) * (1 + values.get("centre_y", 0) / 100) / 2
    far = max(hypot(x-cx, y-cy) for x in (0, w-1) for y in (0, h-1))
    span = radians(values.get("angle", 0))
    fraction = values.get("amount", 0) / 100
    distance = values.get("distance", 0)
    reach = {"motion_blur": distance, "zoom_blur": far*fraction, "radial_blur": far*span}[name]
    limit = sample_cap or int(values.get("sample_limit", "129" if distance else "65"))
    intervals = min(2*ceil(reach/2), limit-1)
    rect = rect or Rect(0, 0, w, h)
    result = pixels[rect.slices()].copy()
    for j, i in np.ndindex(rect.h, rect.w):
        y, x = rect.y + j, rect.x + i
        if not intervals or (name != "motion_blur" and (x, y) == (cx, cy)):
            continue
        taps = []
        for station in range(intervals + 1):
            t = station / intervals
            if name == "motion_blur":
                d = distance * (t-0.5 if values.get("centered", True) else -t)
                u, v = x+d*cos(span), y+d*sin(span)
            elif name == "zoom_blur":
                u, v = x+(cx-x)*(t*fraction), y+(cy-y)*(t*fraction)
            else:
                angle = (t-0.5)*span
                z = complex(x-cx, y-cy) * complex(cos(angle), sin(angle))
                u, v = cx+z.real, cy+z.imag
            weight = (0.5 if station in (0, intervals) else 1) / intervals
            for cyi in (floor(v), floor(v)+1):
                for cxi in (floor(u), floor(u)+1):
                    taps.append((cxi, cyi, weight*(1-abs(cxi-u))*(1-abs(cyi-v))))
        result[j, i] = _pixel(pixels, taps)
    return result


@pytest.mark.parametrize("cls,values,strength", CASES)
@pytest.mark.parametrize("height,width", [(5, 7), (1, 13), (13, 1)])
def test_small_blurs_match_scalar_reference(cls, values, strength, height, width):
    pixels = _fixture(height, width)
    if cls is BoxBlurOperation:
        radius = values[strength]
        area = (2*radius+1)**2
        expected = pixels.copy()
        for y, x in np.ndindex(height, width):
            expected[y, x] = _pixel(pixels, [(i, j, 1/area)
                                           for j in range(y-radius, y+radius+1)
                                           for i in range(x-radius, x+radius+1)])
    else:
        expected = _path_reference(pixels, cls.name, values)
    np.testing.assert_array_equal(_render(cls, pixels, **values), expected)


@pytest.mark.parametrize("cls,values", [(ZoomBlurOperation, {"amount": 50}),
                                       (RadialBlurOperation, {"angle": 90})])
@pytest.mark.parametrize("width,height,limit,effective", [
    (1025, 640, "129", 129), (1026, 640, "129", 127),
    (2048, 2048, "33", 7), (2048, 2048, "65", 11), (2048, 2048, "129", 21),
])
def test_sample_budget_caps_the_whole_document_even_for_a_small_selection(
    cls, values, width, height, limit, effective,
):
    pixels = _fixture(height, width)
    doc = _doc(pixels)
    rect = Rect(9, 11, 9, 5)
    doc.selection = Selection.from_rect(rect)
    values = {**values, "centre_x": 61, "centre_y": -57, "sample_limit": limit}
    expected = _path_reference(pixels, cls.name, values, rect=rect, sample_cap=effective)
    if effective < int(limit):
        uncapped = _path_reference(pixels, cls.name, values, rect=rect)
        assert np.any(expected != uncapped)
    op = cls()
    render = op.preview_window(values, doc)
    padded = Rect(8, 9, 11, 8)
    np.testing.assert_array_equal(render(padded, step=3), render(padded)[::3, ::3])
    np.testing.assert_array_equal(render(rect), expected)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels[rect.slices()], expected)


def test_motion_moves_an_impulse_in_the_chosen_direction_or_both():
    pixels = np.zeros((7, 19, 4), np.uint8)
    pixels[..., 3] = 255
    pixels[3, 9, 0] = 255
    trailing = _render(MotionBlurOperation, pixels, distance=6, centered=False)
    centred = _render(MotionBlurOperation, pixels, distance=6, centered=True)
    assert trailing[3, 8, 0] == 0 < trailing[3, 10, 0]
    assert centred[3, 8, 0] == centred[3, 10, 0] > 0
    assert trailing[3, 15, 0] > 0 == centred[3, 15, 0]


@pytest.mark.parametrize("a,b,centered", [(0, -180, True), (180, -180, True), (90, -90, True),
                                          (33, -147, True), (180, -180, False)])
def test_equivalent_motion_angles_have_identical_stations_and_bytes(a, b, centered):
    pixels = _fixture(7, 11)
    line_a = path_blurs._motion_line(10, a, centered)
    line_b = path_blurs._motion_line(10, b, centered)
    for t in (0, 0.25, 0.5, 0.75, 1):
        assert line_a(t) == line_b(t)
    np.testing.assert_array_equal(_render(MotionBlurOperation, pixels, angle=a, centered=centered),
                                  _render(MotionBlurOperation, pixels, angle=b, centered=centered))


@pytest.mark.parametrize("angle,axis", [(0, 1), (90, 0)])
def test_motion_cardinal_inactive_axis_and_half_up_tie(angle, axis):
    pixels = np.zeros((3, 3, 4), np.uint8)
    pixels[..., 3] = 255
    pixels[1, [0, 2], 0] = 255
    if angle:
        pixels = pixels.swapaxes(0, 1)
    assert path_blurs._motion_line(2, angle, True)(1)[axis] == 0
    assert _render(MotionBlurOperation, pixels, distance=2, angle=angle)[1, 1, 0] == 128


def test_zoom_rays_and_radial_arcs_around_an_absolute_fixed_centre():
    pixels = np.zeros((17, 37, 4), np.uint8)
    pixels[..., 3] = 255
    pixels[8, 20, 0] = 255
    pixels[8, 9] = (0, 23, 255, 0)
    values = {"centre_x": -50}
    zoom = _render(ZoomBlurOperation, pixels, amount=50, **values)
    radial = _render(RadialBlurOperation, pixels, angle=90, **values)
    assert zoom[8, 24, 0] > 0 == radial[8, 24, 0]
    for y in (4, 12):
        assert radial[y, 19, 0] > 0 == zoom[y, 19, 0]
    np.testing.assert_array_equal(zoom[8, 9], pixels[8, 9])
    np.testing.assert_array_equal(radial[8, 9], pixels[8, 9])


@pytest.mark.parametrize("cls,values,_", CASES)
def test_premultiplied_once_and_no_hidden_colour_leak(cls, values, _):
    pixels = np.tile(np.array([200, 50, 7, 128], np.uint8), (11, 19, 1))
    np.testing.assert_array_equal(_render(cls, pixels, **values), pixels)
    pixels[:, :9] = (0, 0, 255, 0)
    first = _render(cls, pixels, **values)
    pixels[:, :9] = (0, 255, 0, 0)
    second = _render(cls, pixels, **values)
    visible = first[..., 3] > 0
    # This is an actual translucent boundary, not just a flat kept opaque.
    assert np.any((first[..., 3] > 0) & (first[..., 3] < 128))
    np.testing.assert_array_equal(first[visible], second[visible])


def test_box_selection_can_read_a_corner_at_the_full_halo():
    pixels = np.zeros((11, 13, 4), np.uint8)
    pixels[..., 3] = 255
    pixels[5, 6, 0] = 255
    doc = _doc(pixels)
    doc.selection = Selection.from_rect(Rect(8, 7, 1, 1))
    op = BoxBlurOperation()
    assert op.preview_window({"radius": 2}, doc)(Rect(8, 7, 1, 1))[0, 0, 0] == 10
    assert op.apply(doc, {"radius": 2}, NULL_PROGRESS)
    assert doc.active_layer.pixels[7, 8, 0] == 10
    assert np.count_nonzero(doc.active_layer.pixels != pixels) == 1


def test_box_inner_tile_reads_full_halo_and_wide_integer_sums():
    pixels = np.full((260, 260, 4), 255, np.uint8)
    pixels[256, 256, 0] = 5
    expected = box_blur_kernel(2)(np.pad(pixels, ((2, 2), (2, 2), (0, 0)), mode="edge"))
    actual = _render(BoxBlurOperation, pixels, radius=2)
    assert expected[254, 254, 0] == 245
    np.testing.assert_array_equal(actual, expected)
    pixels[...] = (255, 67, 7, 255)
    np.testing.assert_array_equal(_render(BoxBlurOperation, pixels, radius=100), pixels)


@pytest.mark.parametrize("cls,values,strength", CASES)
def test_preview_matches_commit_at_odd_origin_across_tiles_and_feather(
    cls, values, strength, monkeypatch,
):
    monkeypatch.setattr(path_blurs, "_TILE", 5)
    pixels = _fixture(15, 21)
    doc = _doc(pixels)
    bounds = Rect(4, 3, 14, 10)
    doc.selection = Selection.from_coverage(bounds, _fixture(10, 14)[..., 3])
    crop = Rect(1, 2, 18, 12)
    op = cls()
    render = op.preview_window(values, doc)
    preview = render(crop)
    if op.pointwise_window:
        np.testing.assert_array_equal(render(crop, step=3), preview[::3, ::3])
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    assert not doc.history.undo_items()
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels[crop.slices()], preview)
    np.testing.assert_array_equal(doc.active_layer.pixels[:3], pixels[:3])
    np.testing.assert_array_equal(doc.active_layer.pixels[:, :4], pixels[:, :4])
    assert doc.history.undo_description == cls.title.removesuffix("...")
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)


@pytest.mark.parametrize("cls,values,strength", CASES)
def test_cancel_after_first_changing_tile_and_zero_strength_keep_redo(cls, values, strength):
    pixels = _fixture(70, 265)
    op = cls()
    doc = _doc(pixels)
    commands.set_layer_field(doc, 0, "name", "redo marker")
    doc.history.undo(doc)
    revision, redo = doc.active_layer.revision, doc.history.redo_items()
    assert np.any(op.preview_window(values, doc)(Rect(0, 0, 32, 30)) != pixels[:30, :32])
    progress = CancelAfter(2)
    with pytest.raises(Cancelled):
        op.apply(doc, values, progress)
    assert [call[0] for call in progress.calls] == [0, 1]
    assert progress.calls[-1][1] > 1
    zero = {**values, strength: 0}
    doc.selection = Selection.from_coverage(Rect(0, 0, 2, 2), np.full((2, 2), 127, np.uint8))
    assert not op.apply(doc, zero, NULL_PROGRESS)
    np.testing.assert_array_equal(op.preview_window(zero, doc)(doc.rect), pixels)
    assert doc.active_layer.revision == revision
    assert not doc.history.undo_items()
    assert doc.history.redo_items() == redo
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    one = _doc(np.array([[[1, 2, 3, 0]]], np.uint8))
    assert not op.apply(one, values, NULL_PROGRESS)
    assert op.preview_window(values, one)(one.rect)[0, 0].tolist() == [1, 2, 3, 0]


@pytest.mark.parametrize("cls,values,_", CASES)
def test_preset_replay_and_grouped_undo(cls, values, _, tmp_path):
    preset_store.save("Test blur", cls.name, values, tmp_path, OPERATIONS)
    presets, errors = preset_store.load_all(tmp_path, cls.name, OPERATIONS)
    assert not errors and len(presets) == 1
    assert all(presets[0].values[k] == v for k, v in values.items())
    other_name = "surface_blur" if cls is not BoxBlurOperation else "motion_blur"
    assert not preset_store.load_all(tmp_path, other_name, OPERATIONS)[0]
    pixels = _fixture(11, 19)
    doc = _doc(pixels)
    macro = Macro("test", "Test", (MacroStep(cls.name, presets[0].values),))
    assert replay(macro, doc, OPERATIONS).applied == 1
    result = doc.active_layer.pixels.copy()
    other = np.flip(pixels, axis=1)
    layered = _doc(pixels, pixels, other)
    outcome = apply_over_layers(cls(), layered, [0, 2], values, describe=lambda n: "Group blur")
    assert outcome.changed == 2 and len(layered.history.undo_items()) == 1
    np.testing.assert_array_equal(layered.layers[0].pixels, result)
    np.testing.assert_array_equal(layered.layers[1].pixels, pixels)
    np.testing.assert_array_equal(layered.layers[2].pixels, _render(cls, other, **values))
    layered.history.undo(layered)
    np.testing.assert_array_equal(layered.layers[0].pixels, pixels)
    np.testing.assert_array_equal(layered.layers[2].pixels, other)
    layered.history.redo(layered)
    np.testing.assert_array_equal(layered.layers[0].pixels, result)
    palette = adversarial_palette()
    indexed = Document(Size(3, 1), PixelKind.INDEX8, palette=palette,
                       layers=[Layer(pixels=np.array([[5, 7, 1]], np.uint8))])
    assert not replay(macro, indexed, OPERATIONS).applied
    assert not cls().apply(indexed, values, NULL_PROGRESS)
    assert cls().preview_window(values, indexed) is None
    assert "Convert to Truecolour" in cls().can_run(indexed).reason
    assert indexed.palette is palette and not indexed.history.undo_items()
