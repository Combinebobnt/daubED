"""Geometric oracles and sampling contracts for one-point perspective."""

import warnings
from fractions import Fraction

import numpy as np
import pytest

from daubed.core.geometry import Rect, Size
from daubed.core.progress import NULL_PROGRESS
from daubed.ops.vanishing_point import VanishingPointOperation, _plane
from tests.test_projective_distort import _palette
from tests.test_warp import _document

EDGES = ("bottom", "top", "left", "right")


def _normalize(points):
    centre = points.mean(axis=0)
    scale = np.sqrt(2) / np.linalg.norm(points - centre, axis=1).mean()
    transform = np.array([[scale, 0, -scale*centre[0]], [0, scale, -scale*centre[1]], [0, 0, 1]])
    return (points - centre) * scale, transform


def _fit_homography(source, dest):
    """Fit the forward map by Hartley-normalized DLT, then invert in the test."""
    src, ts = _normalize(source)
    dst, td = _normalize(dest)
    design = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        design += [[x, y, 1, 0, 0, 0, -u*x, -u*y, -u],
                   [0, 0, 0, x, y, 1, -v*x, -v*y, -v]]
    return np.linalg.inv(td) @ np.linalg.svd(design)[2][-1].reshape(3, 3) @ ts


@pytest.mark.parametrize("near", EDGES)
@pytest.mark.parametrize("size", [Size(13, 13), Size(16, 16), Size(58, 9), Size(9, 42)])
def test_landmark_fit_is_the_same_projective_map(near, size):
    w, h = size.w, size.h
    corners = np.array([(0, 0), (w, 0), (w, h), (0, h)], dtype=float)
    axis, edge = {"bottom": (1, h), "top": (1, 0), "left": (0, 0), "right": (0, w)}[near]
    point = np.array([0.39*w, 0.71*h])
    dest = corners.copy()
    far = corners[:, axis] != edge
    dest[far] = point + 0.36*(dest[far] - point)
    dest[far, axis] = point[axis] + 0.36*(edge - point[axis])
    inverse = np.linalg.inv(_fit_homography(corners, dest))
    plane = _plane(dict(near_edge=near, vanish_x=39, vanish_y=71, far_edge=36), size)
    rng = np.random.default_rng(419)
    samples = rng.uniform((0, 0), (w, h), (50, 2))
    samples[:, axis] = point[axis] + rng.uniform(0.02, 1, 50)*(edge - point[axis])
    expected = np.column_stack((samples, np.ones(50))) @ inverse.T
    u, v, valid, _, _, _ = plane.sample(*samples.T)
    assert valid.all()
    np.testing.assert_allclose(np.column_stack((u, v)), expected[:, :2] / expected[:, 2:],
                               rtol=1e-7, atol=1e-8)
    near_corners = corners[~far]
    np.testing.assert_array_equal(np.array(plane.sample(*near_corners.T)[:2]).T, near_corners)
    along_ray = point + 0.46*(near_corners[0] - point)
    assert plane.sample(*along_ray)[1 - axis] == pytest.approx(near_corners[0, 1 - axis])


@pytest.mark.parametrize("near, vanish_y, dest, donor", [
    ("bottom", 20, (8, 7), (9, 8)), ("right", 65, (9, 6), (10, 6)),
])
def test_exact_indexed_donors(near, vanish_y, dest, donor):
    axes = np.meshgrid(np.arange(12, dtype=np.uint8), np.arange(9, dtype=np.uint8))
    for source, expected in zip(axes, donor, strict=True):
        doc = _document(source, palette=_palette(), depth=4)
        values = dict(
            near_edge=near, vanish_x=25, vanish_y=vanish_y, far_edge=25, sampling="filtered"
        )
        assert (
            VanishingPointOperation().preview_window(values, doc)(Rect(*dest, 1, 1)).item()
            == expected
        )


@pytest.mark.parametrize("edge", ["wrap", "transparent"])
def test_exact_far_boundary_does_not_read_the_previous_index(edge):
    doc = _document(
        np.tile(np.arange(5, dtype=np.uint8)[:, None], (1, 5)), palette=_palette(), depth=4
    )
    values = dict(vanish_y=25, far_edge=60, edge=edge)
    horizon, extent = Fraction(5, 4), 5
    assert horizon + (extent - horizon)*Fraction(60, 100) == Fraction(7, 2)
    assert VanishingPointOperation().preview_window(values, doc)(Rect(2, 3, 1, 1)).item() == 0


def test_large_near_horizon_coordinates_are_finite():
    plane = _plane(dict(near_edge="bottom", vanish_x=50, vanish_y=51, far_edge=99), Size(7, 4999))
    with np.errstate(all="raise"):
        _, v, valid, _, _, _ = plane.sample(np.array([3.5]), np.array([2549.5]))
        _, exact_v = plane.nearest(np.array([3]), np.array([2549]), valid)
    exact = 4999 - 4999 * 99 * ((4999 - Fraction(4999*51, 100)) / Fraction(1, 100) - 1)
    assert valid.item()
    assert v.item() == pytest.approx(exact)
    assert exact_v.item() == exact


def test_transparent_road_ends_at_the_far_edge():
    pixels = np.full((12, 17), 7, np.uint8)
    doc = _document(pixels, palette=_palette(), depth=4)
    values = dict(edge="transparent", vanish_y=25, far_edge=50)
    result = VanishingPointOperation().preview_window(values, doc)(doc.rect)
    assert np.all(result[:7] == 5)  # horizon at 3, far edge at 7.5
    assert result[-1, 8] == 7 and result[8, 0] == result[8, -1] == 5


@pytest.mark.parametrize("sampling", ["nearest", "bilinear", "filtered"])
def test_horizon_line_and_back_are_exact_fill(sampling):
    doc = _document(np.full((10, 13, 4), 255, np.uint8))
    fill = (210, 33, 168, 37)
    values = dict(vanish_y=25, beyond="fill", fill_colour=fill, sampling=sampling, fog=60)
    result = VanishingPointOperation().preview_window(values, doc)(doc.rect)
    assert np.all(result[:3] == fill)  # y=2.5 is exactly on the line
    assert np.any(result[3:] != fill)


def test_horizon_near_singular_rays_and_single_pixel():
    plane = _plane(
        dict(near_edge="bottom", vanish_x=50, vanish_y=25 - 1e-12, far_edge=25), Size(13, 10)
    )
    _, _, valid, *_ = plane.sample(8.5, 2.5)
    assert not valid
    doc = _document(np.full((1, 1, 4), 255, np.uint8))
    op = VanishingPointOperation()
    assert not op.preview_window(dict(vanish_y=50), doc)(doc.rect).any()
    doc = _document(np.zeros((1, 1, 4), np.uint8))
    assert not op.apply(doc, {}, NULL_PROGRESS)
    assert not doc.history.undo_items()


@pytest.mark.parametrize("near", EDGES)
def test_all_whole_slider_positions_are_warning_free(near):
    doc = _document(np.random.default_rng(419).integers(0, 256, (9, 13, 4), dtype=np.uint8))
    op = VanishingPointOperation()
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        for p in range(101):
            for sampling in ("nearest", "bilinear", "filtered"):
                # Each slider visits every value, including collapse against the near edge.
                values = dict(near_edge=near, vanish_x=p, vanish_y=100-p, sampling=sampling, fog=99)
                assert op.preview_window(values, doc)(doc.rect).shape == (9, 13, 4)


@pytest.mark.parametrize("clear, fill", [(True, 5), (False, 12)])
def test_indexed_fills_and_requested_values(clear, fill):
    doc = _document(np.full((10, 13), 7, np.uint8), palette=_palette(clear=clear), depth=4)
    op = VanishingPointOperation()
    values = dict(vanish_y=25, fill_index=200, fill_colour=(41, 12, 20, 255),
                  sampling="bilinear", fog=60, edge="transparent")
    for key, value in values.items():
        op.set_option(key, value)
    assert not op.option_state("fog", doc).enabled and op.option_state("fog", doc).value == 0
    assert (
        not op.option_state("sampling", doc).enabled
        and op.option_state("sampling", doc).value == "nearest"
    )
    assert not op.option_state("fill_colour", doc).enabled
    assert op.option("fill_colour") == values["fill_colour"] and op.option("sampling") == "bilinear"
    assert op.option("fill_index") == 200 and op.option_state("fill_index", doc).value == 12
    result = op.preview_window(values, doc)(doc.rect)
    assert np.all(result[:3] == fill)
    if not clear:
        assert op.option_state("edge", doc).value == "clamp"
        assert op.option_state("beyond", doc).value == "fill"
        assert np.all(result[3:] == 7)


def test_options_have_stable_defaults_and_slider_shape():
    schema = {opt.name: opt for opt in VanishingPointOperation().options_schema()}
    assert {name: opt.default for name, opt in schema.items()} == dict(
        near_edge="bottom", vanish_x=50, vanish_y=30, far_edge=25, edge="wrap", sampling="filtered",
        beyond="transparent", fill_colour=(0, 0, 0, 255), fill_index=0, fog=0)
    assert schema["sampling"].choices == (("nearest", "Nearest Neighbor"), ("bilinear", "Bilinear"),
                                         ("filtered", "Filtered"))
    assert schema["near_edge"].choices == tuple((edge, edge.title()) for edge in EDGES)
    assert schema["beyond"].choices == (("transparent", "Transparent"), ("fill", "Fill"))
    assert all(schema[name].slider for name in ("vanish_x", "vanish_y", "far_edge", "fog"))


def test_wrap_tile_boundaries_and_clamp_footprint_clip():
    # In this size, s=4 at the first repeat, s=7 at the second.
    values = dict(near_edge="bottom", vanish_x=50, vanish_y=0, far_edge=25)
    plane = _plane(values, Size(13, 9))
    for repeats in (1, 2, 3):
        y = 9 / (1 + 3*repeats)
        _, v, valid, *_ = plane.sample(6.5, y)
        assert valid and v == pytest.approx(9 * (1 - repeats))
    source = np.full((9, 13, 4), (200, 211, 222, 255), np.uint8)
    source[0] = (33, 55, 77, 127)
    doc = _document(source)
    op = VanishingPointOperation()
    for sampling in ("nearest", "filtered"):
        result = op.preview_window(values | dict(sampling=sampling, edge="clamp"), doc)(doc.rect)
        assert np.all(result[:2] == source[0, 0])
        wrapped = op.preview_window(values | dict(sampling=sampling, edge="wrap"), doc)(doc.rect)
        assert np.any(wrapped[:2] != source[0, 0])
    # Four box-filtered taps on a constant edge would still fail if the mips
    # themselves mixed in interior rows, even after zeroing the depth derivative.


def test_filtered_reduces_checkerboard_aliasing_without_softening_small_footprints():
    source = np.empty((64, 64, 4), np.uint8)
    source[..., :3] = ((np.indices((64, 64)).sum(axis=0) % 2) * 255)[..., None]
    source[..., 3] = 255
    doc = _document(source)
    op = VanishingPointOperation()
    results = {key: op.preview_window(dict(sampling=key), doc)(doc.rect)
               for key in ("nearest", "bilinear", "filtered")}
    band = slice(19, 27)  # horizon at 19.2, first live centre at 19.5
    distant = results["filtered"][band, :, 0]
    assert abs(distant.mean() - 127.5) < 4 and distant.std() < 8
    assert results["nearest"][band, :, 0].std() > 100
    y, x = np.indices(source.shape[:2]) + 0.5
    s = (64 - 19.2) / np.where(y > 19.2, y - 19.2, 1)
    ds = s*s / (64 - 19.2)
    small = (y > 19.2) & (s <= 1.25) & (np.hypot((x - 32)*ds, (64/3)*ds) <= 1.25)
    assert small.any()
    np.testing.assert_array_equal(results["filtered"][small], results["bilinear"][small])


def test_fog_premultiplies_and_tracks_depth_not_scale():
    source = np.full((32, 31, 4), (240, 50, 0, 255), np.uint8)
    doc = _document(source)
    op = VanishingPointOperation()
    # The nearest pixel centre stays close to unfogged, but is not exactly on the edge.
    values = dict(
        vanish_y=0, far_edge=25, beyond="fill", fill_colour=(0, 50, 200, 255), sampling="nearest"
    )
    dry = op.preview_window(values | dict(fog=0), doc)(doc.rect)
    np.testing.assert_array_equal(dry, source)
    fogged = op.preview_window(values | dict(fog=60), doc)(doc.rect)
    assert abs(int(fogged[-1, 15, 0]) - 240) <= 2
    assert (np.diff(fogged[:, 15, 0].astype(int)) >= 0).all()
    for row in (0, 7, 8, 16, 31):
        s = 32 / (row + 0.5)
        expected = 0.4**((s - 1) / 3)
        assert int(fogged[row, 15, 0]) == round(240*expected)
    translucent = op.preview_window(values | dict(fog=60, fill_colour=(0, 0, 255, 0)), doc)(
        doc.rect
    )
    assert tuple(translucent[7, 15, :3]) == (240, 50, 0)
    assert abs(int(translucent[7, 15, 3]) - round(255*0.4)) <= 10


def test_stepped_preview_is_independent_of_tile_size_and_origin():
    pixels = np.random.default_rng(419).integers(0, 256, (549, 541, 4), dtype=np.uint8)
    doc = _document(pixels)
    render = VanishingPointOperation().preview_window(
        dict(near_edge="right", vanish_y=23, fog=17), doc
    )
    crop = Rect(7, 9, 529, 535)
    full = render(crop)
    np.testing.assert_array_equal(render(crop, 4), full[::4, ::4])
