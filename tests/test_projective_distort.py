"""Geometric oracles, exact donors and editing contracts for the planar warps."""

from math import cos, hypot, radians, sin, tan

import numpy as np
import pytest

from daubed import macro_store, preset_store
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history import commands
from daubed.core.layer import FrameInfo, Layer
from daubed.core.palette import Palette
from daubed.core.preview import preview_for
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through
from daubed.ops import warp as warp_ops
from daubed.ops.distort import Perspective3DOperation, SkewOperation, WobbleOperation
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from tests.test_warp import _document

CASES = [pytest.param(SkewOperation, dict(angle_x=28, angle_y=-17), id="skew"),
         pytest.param(Perspective3DOperation, dict(tilt_x=35, tilt_y=40, fov=50), id="perspective")]


def _palette(*, clear=True):
    entries = np.array([(11*i, 19*i, 7*i, 255) for i in range(13)], np.uint8)
    entries[7] = entries[2]
    if clear:
        entries[5:7, 3] = 0
    return Palette(entries)


def _shear_inverse(point, size, ax, ay):
    x, y = point
    # Undo the vertical motion at destination x, then the horizontal motion at recovered y.
    source_y = y - (x - size.w / 2) * tan(radians(ay))
    return x - (source_y - size.h / 2) * tan(radians(ax)), source_y


def _camera(size, tx, ty, fov):
    cx, cy = size.w / 2, size.h / 2
    a, b = radians(tx), radians(ty)
    # Tilt the original horizontal and vertical unit vectors in space.
    horizontal = np.array((cos(b), 0, sin(b)))
    vertical = np.array((-sin(a)*sin(b), cos(a), sin(a)*cos(b)))
    return np.array((cx, cy)), hypot(cx, cy) / tan(radians(fov / 2)), horizontal, vertical


def _ray_plane(point, camera):
    centre, distance, horizontal, vertical = camera
    normal = np.cross(horizontal, vertical)
    eye = np.array((0, 0, -distance))
    ray = np.array((*((point - centre) / distance), 1))
    hit = eye - (normal @ eye) / (normal @ ray) * ray
    return centre + (hit @ horizontal, hit @ vertical)


@pytest.mark.parametrize("size", [Size(9, 9), Size(18, 6), Size(7, 12), Size(1, 8), Size(11, 1)])
@pytest.mark.parametrize("axes", [(27, -39), (-30, 15), (0, 33), (-26, 0)])
def test_absolute_maps_agree_with_scalar_geometry(size, axes):
    ax, ay = axes
    shear = SkewOperation._map(dict(angle_x=ax, angle_y=ay), size)
    perspective = Perspective3DOperation._map(dict(tilt_x=ax, tilt_y=ay, fov=42), size)
    camera = _camera(size, ax, ay, 42)
    for point in [(0.25, 0.75), (size.w - 0.25, size.h - 0.75), (size.w / 2, size.h / 2)]:
        np.testing.assert_allclose(
            shear(*point), _shear_inverse(point, size, ax, ay), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            perspective(*point), _ray_plane(point, camera), atol=1e-12, rtol=0
        )
    centre = (size.w / 2, size.h / 2)
    assert shear(*centre) == perspective(*centre) == centre


@pytest.mark.parametrize("tilts, point", [
    ((0, -40), (0.5, 42.5)), ((0, 40), (120.5, 42.5)),
    ((-35, 0), (60.5, 0.5)), ((35, 0), (60.5, 84.5)),
])
def test_projected_edge_point_recovers_original_donor(tilts, point):
    size = Size(121, 85)
    tx, ty = tilts
    centre, distance, horizontal, vertical = _camera(size, tx, ty, 48)
    sx, sy = point - centre
    vector = sx*horizontal + sy*vertical
    dest = centre + vector[:2] * distance / (distance + vector[2])
    assert np.all((0 < dest) & (dest < (size.w, size.h)))
    mapper = Perspective3DOperation._map(dict(tilt_x=tx, tilt_y=ty, fov=48), size)
    np.testing.assert_allclose(mapper(*dest), point, atol=1e-12, rtol=0)


@pytest.mark.parametrize("tx", [-45, 45])
@pytest.mark.parametrize("ty", [-45, 45])
def test_extreme_perspective_has_finite_rays_at_tile_centres_and_quarters(tx, ty):
    size = Size(101, 143)
    mapper = Perspective3DOperation._map(dict(tilt_x=tx, tilt_y=ty, fov=50), size)
    camera = _camera(size, tx, ty, 50)
    for offset in (0.25, 0.5, 0.75):
        x = np.array([[offset, size.w - 1 + offset]])
        y = np.array([[offset], [size.h - 1 + offset]])
        coords = np.stack(mapper(x, y), axis=-1)
        assert np.isfinite(coords).all()
        expected = [[_ray_plane((u, v), camera) for u in x[0]] for v in y[:, 0]]
        np.testing.assert_allclose(coords, expected, atol=1e-11, rtol=0)
        if (tx, ty) == (45, 45):
            # The lower right ray is almost parallel to the sheet, but still hits it.
            assert np.max(coords[-1, -1]) > 4 * size.h


@pytest.mark.parametrize(
    "op, values, size, dest, donor",
    [
        pytest.param(
            SkewOperation, dict(angle_x=45, angle_y=45), (9, 9), (6, 5), (7, 3), id="skew-order"
        ),
        pytest.param(SkewOperation, dict(angle_x=45), (9, 8), (0, 0), (4, 0), id="skew-tie"),
        *[
            pytest.param(
                Perspective3DOperation,
                dict(tilt_x=tx, tilt_y=ty, fov=fov),
                (13, 9),
                dest,
                donor,
                id=label,
            )
            for label, tx, ty, fov, dest, donor in [
                ("perspective-order", 35, 40, 50, (9, 5), (12, 6)),
                ("narrow-fov", 35, 40, 15, (9, 5), (11, 5)),
                ("right-away", 0, 40, 50, (9, 2), (11, 2)),
                ("right-near", 0, -40, 50, (9, 2), (9, 2)),
                ("bottom-away", 35, 0, 50, (3, 6), (3, 7)),
                ("bottom-near", -35, 0, 50, (3, 6), (3, 6)),
            ]
        ],
    ],
)
def test_exact_indexed_landmarks(op, values, size, dest, donor):
    axes = np.meshgrid(*(np.arange(n, dtype=np.uint8) for n in size))
    for plane, expected in zip(axes, donor, strict=True):
        doc = _document(plane, palette=_palette(), depth=4)
        render = op().preview_window(values, doc)
        assert render(Rect(*dest, 1, 1)).item() == expected
    if size == (9, 8):
        assert op()._warp(values, doc).mapper(0.5, 0.5) == (4.0, 0.5)


@pytest.mark.parametrize(
    "edge, donor", [("clamp", 11), ("wrap", 12), ("mirror", 10), ("transparent", 5)]
)
def test_skew_edge_reads_exact_donor_or_nonzero_clear_index(edge, donor):
    source = np.zeros((9, 9), np.uint8)
    source[8, [0, 5, 4]] = (11, 12, 10)
    doc = _document(source, palette=_palette(), depth=4)
    assert (
        SkewOperation().preview_window(dict(angle_x=45, edge=edge), doc)(Rect(0, 8, 1, 1)).item()
        == donor
    )


@pytest.mark.parametrize("donor", [7, 6], ids=["duplicate", "secondary-clear"])
@pytest.mark.parametrize("packed", [False, True], ids=["rect", "packed"])
def test_perspective_one_pixel_reads_full_source_and_not_canonical_colour(donor, packed):
    source = np.full((9, 13), 2, np.uint8)
    source[6, 12] = donor
    dest = Rect(9, 5, 1, 1)
    selection = Selection.from_rect(dest)
    if packed:
        # Include the fixed centre (6, 4) to keep a nonrectangular mask after trimming.
        mask = np.array([[1, 0, 0, 0], [0, 0, 0, 1]], dtype=bool)
        selection = Selection.from_mask(Rect(6, 4, 4, 2), mask)
        assert selection.packed is not None
    doc = _document(source.copy(), palette=_palette(), depth=4, selection=selection)
    op = Perspective3DOperation()
    values = dict(tilt_x=35, tilt_y=40, fov=50, sampling="supersample")
    render = op.preview_window(values, doc)
    assert render(dest).item() == donor
    expected = source.copy()
    expected[5, 9] = donor
    np.testing.assert_array_equal(render(doc.rect), expected)
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert not doc.history.undo_items()
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_skew_interpolates_premultiplied_rgba():
    source = np.zeros((9, 9, 4), np.uint8)
    source[5, 4] = (255, 0, 0, 255)
    source[5, 3] = (0, 0, 255, 0)
    render = SkewOperation().preview_window(
        dict(angle_x=30, sampling="bilinear"), _document(source)
    )
    np.testing.assert_array_equal(render(Rect(4, 5, 1, 1))[0, 0], (255, 0, 0, 108))


def test_skew_supersample_uses_four_distinct_quarter_samples():
    source = np.zeros((9, 9, 4), np.uint8)
    source[..., 3] = 255
    source[:, 3] = 255
    doc = _document(source)
    for sampling, expected in [("bilinear", 255), ("supersample", 191)]:
        render = SkewOperation().preview_window(dict(angle_x=45, sampling=sampling), doc)
        np.testing.assert_array_equal(
            render(Rect(4, 5, 1, 1))[0, 0], (expected, expected, expected, 255)
        )


@pytest.mark.parametrize("op, values", CASES)
def test_defaults_coercion_and_equal_output(op, values):
    op = op()
    doc = _document(np.random.default_rng(357).integers(0, 256, (9, 13, 4), dtype=np.uint8))
    expected = dict(edge="transparent", sampling="nearest")
    expected |= (
        dict(angle_x=0, angle_y=0) if op.name == "skew" else dict(tilt_x=0, tilt_y=0, fov=35)
    )
    assert {option.name: option.default for option in op.options_schema()} == expected
    assert WobbleOperation().option("edge") == "clamp"
    coerced, extreme = {}, {}
    for option in op.options_schema()[2:]:
        coerced[option.name] = 500 if option.name.endswith("x") else -500
        extreme[option.name] = option.maximum if option.name.endswith("x") else option.minimum
    def render(settings):
        return op.preview_window(settings, doc)(doc.rect)

    observed = render(coerced | {"edge": "invalid"})
    np.testing.assert_array_equal(observed, render(extreme))
    assert not np.array_equal(observed, render(values))
    flat = _document(np.full((9, 13, 4), 255, np.uint8))
    revision = flat.active_layer.revision
    assert not op.apply(flat, values | dict(edge="clamp"), NULL_PROGRESS)
    assert flat.active_layer.revision == revision and not flat.history.undo_items()


@pytest.mark.parametrize("op, values", CASES)
@pytest.mark.parametrize("single", [False, True])
def test_neutral_or_single_pixel_has_no_mapper_and_never_stages(op, values, single, monkeypatch):
    shape = (1, 1) if single else (3, 5)
    source = np.full((*shape, 4), (33, 67, 131, 0), np.uint8)
    coverage = np.full(shape, 121, np.uint8)
    doc = _document(
        source.copy(), selection=Selection.from_coverage(Rect(0, 0, shape[1], shape[0]), coverage)
    )
    options = (values if single else {"fov": 50} if op is Perspective3DOperation else {}) | {
        "sampling": "supersample"
    }
    op = op()
    revision = doc.active_layer.revision

    def no_render(*args, **kwargs):
        pytest.fail("an identity warp started sampling")

    monkeypatch.setattr(warp_ops, "sample_warp", no_render)
    np.testing.assert_array_equal(op.preview_window(options, doc)(doc.rect), source)
    assert not op.apply(doc, options, NULL_PROGRESS)
    assert op._warp(options, doc).mapper is None
    assert doc.active_layer.revision == revision and not doc.history.undo_items()
    np.testing.assert_array_equal(doc.active_layer.pixels, source)


@pytest.mark.parametrize("op, values", CASES)
@pytest.mark.parametrize("kind", ["indexed", "bilinear", "supersample"])
def test_preview_uses_absolute_sparse_grid_over_multiple_tiles(op, values, kind, monkeypatch):
    indexed = kind == "indexed"
    rng = np.random.default_rng(357)
    source = (rng.integers(0, 13, (549, 541), dtype=np.uint8) if indexed
              else rng.integers(0, 256, (549, 541, 4), dtype=np.uint8))
    doc = _document(source, palette=_palette() if indexed else None, depth=4 if indexed else 8)
    settings = values | dict(edge="mirror", sampling="supersample" if indexed else kind)
    render = preview_for(op(), settings, doc).render
    full = render(doc.rect)
    assert not np.array_equal(full, source)
    settings.update(edge="wrap", sampling="bilinear")
    crop = Rect(7, 9, 529, 535)
    np.testing.assert_array_equal(render(crop), full[crop.slices()])
    sample = warp_ops.sample_warp
    calls = []

    def spy(source, tile, mapper, **kwargs):
        counts = []
        calls.append(counts)

        def tapped(x, y):
            assert x.shape[0] == y.shape[1] == 1 and max(x.size, y.size) <= 128
            counts.append(x.size * y.size)
            return mapper(x, y)
        return sample(source, tile, tapped, **kwargs)

    monkeypatch.setattr(warp_ops, "sample_warp", spy)
    expected = full[crop.slices()][::4, ::4]
    np.testing.assert_array_equal(render(crop, step=4), expected)
    assert len(calls) == 4
    assert {len(c) for c in calls} == {5 if kind == "supersample" else 1}
    assert sum(c[0] for c in calls) == np.prod(expected.shape[:2])


@pytest.mark.parametrize("op, values", CASES)
def test_feathered_apply_blends_warp_over_original(op, values):
    source = np.random.default_rng(357).integers(0, 256, (11, 13, 4), dtype=np.uint8)
    source[0, :, 3] = 0
    doc = _document(source.copy())
    op = op()
    values = values | dict(sampling="supersample")
    unmasked = op.preview_window(values, doc)(doc.rect)
    coverage = np.tile(np.arange(13, dtype=np.uint8) * 17, (11, 1))
    doc.selection = Selection.from_coverage(doc.rect, coverage)
    expected = blend_through(source, unmasked, coverage)
    assert not np.array_equal(expected, source) and not np.array_equal(expected, unmasked)
    np.testing.assert_array_equal(op.preview_window(values, doc)(doc.rect), expected)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


@pytest.mark.parametrize("op, values", CASES)
def test_layer_group_refusals_undo_redo_and_metadata(op, values):
    palette = _palette()
    rng = np.random.default_rng(35)
    originals = rng.integers(0, 13, (2, 9, 13), dtype=np.uint8)
    selection = Selection.from_rect(Rect(1, 1, 11, 7))
    doc = _document(originals[0].copy(), palette=palette, depth=4, selection=selection)
    doc.offsets = Point(-14, 27)
    doc.layers[0].frame = FrameInfo(80)
    doc.layers.append(Layer(pixels=originals[1].copy(), name="Upper", frame=FrameInfo(130)))
    op = op()
    for field, value, reason in [("locked", True, "locked"), ("visible", False, "hidden")]:
        setattr(doc.layers[1], field, value)
        with pytest.raises(ValueError, match=reason):
            apply_over_layers(op, doc, [0, 1], values, describe=str)
        setattr(doc.layers[1], field, not value)
    assert not doc.history.undo_items()
    np.testing.assert_array_equal([layer.pixels for layer in doc.layers], originals)
    previews = preview_for(op, values, doc, layers=[0, 1]).parts
    expected = [part.render(doc.rect) for part in previews]
    assert not np.array_equal(expected[0], expected[1])
    description = op.title.removesuffix("...") + " (2 layers)"
    assert apply_over_layers(op, doc, [0, 1], values, describe=lambda n: description).changed == 2
    assert [item.description for item in doc.history.undo_items()] == [description]
    np.testing.assert_array_equal([layer.pixels for layer in doc.layers], expected)
    assert doc.history.undo(doc)
    np.testing.assert_array_equal([layer.pixels for layer in doc.layers], originals)
    assert doc.history.redo(doc)
    np.testing.assert_array_equal([layer.pixels for layer in doc.layers], expected)
    assert [layer.frame.delay_ms for layer in doc.layers] == [80, 130]
    assert doc.active_index == 0 and doc.layers[1].name == "Upper"
    assert (doc.save_bit_depth, doc.size, doc.offsets) == (4, Size(13, 9), Point(-14, 27))
    assert doc.palette is palette and doc.selection is selection


@pytest.mark.parametrize("op, values", CASES)
def test_cancelled_staged_apply_keeps_pixels_and_pending_redo(op, values):
    source = np.random.default_rng(357).integers(0, 256, (9, 261, 4), dtype=np.uint8)
    doc = _document(source.copy())
    assert commands.set_offsets(doc, Point(5, -19))
    pending = doc.history.undo(doc)
    revision = doc.active_layer.revision
    progress = CancelAfter(2)
    with pytest.raises(Cancelled):
        op().apply(doc, values | dict(sampling="supersample"), progress)
    assert [(done, total) for done, total, _ in progress.calls] == [(0, 3), (1, 3)]
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert doc.active_layer.revision == revision and not doc.history.undo_items()
    assert pending is not None and doc.history.redo(doc) is pending


@pytest.mark.parametrize("op, values, shape, dest, clamped_donor", [
    (SkewOperation, dict(angle_x=45), (9, 9), (0, 8), (0, 8)),
    (Perspective3DOperation, dict(tilt_x=35, tilt_y=40, fov=50), (9, 13), (12, 8), (12, 8)),
])
def test_preset_and_macro_preserve_requested_edge_and_quality(
    op, values, shape, dest, clamped_donor, tmp_path
):
    op = op()
    values |= dict(edge="transparent", sampling="supersample")
    preset_store.save("Tilted panel", op.name, values, tmp_path)
    presets, errors = preset_store.load_all(tmp_path, op.name)
    assert not errors and presets[0].values == values
    macro_store.save(Macro("panel", "Panel", (MacroStep(op.name, presets[0].values),)), tmp_path)
    macros, errors = macro_store.load_all(tmp_path)
    assert not errors and macros[0].steps[0].values == values

    for clear, expected in [(True, 5), (False, 11)]:
        source = np.zeros(shape, np.uint8)
        source[clamped_donor[1], clamped_donor[0]] = 11
        doc = _document(source, palette=_palette(clear=clear), depth=4)
        edge = op.option_state_at("edge", values, doc)
        quality = op.option_state_at("sampling", values, doc)
        assert edge.value == ("transparent" if clear else "clamp")
        assert bool(edge.disabled_choices) != clear
        assert not quality.enabled and quality.value == "nearest"
        window = Rect(*dest, 1, 1)
        assert op.preview_window(values, doc)(window).item() == expected
        assert op.preview_window(values | {"sampling": "bilinear"}, doc)(window).item() == expected
        assert replay(macros[0], doc).applied == 1
        assert doc.active_layer.pixels[dest[1], dest[0]] == expected

    rgba = _document(np.random.default_rng(357).integers(0, 256, (15, 11, 4), dtype=np.uint8))
    expected = op.preview_window(values, rgba)(rgba.rect)
    for change in (dict(sampling="bilinear"), dict(edge="clamp")):
        assert not np.array_equal(expected, op.preview_window(values | change, rgba)(rgba.rect))
    assert replay(macros[0], rgba).applied == 1
    np.testing.assert_array_equal(rgba.active_layer.pixels, expected)
    assert macros[0].steps[0].values == values
