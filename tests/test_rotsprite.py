"""RotSprite against a slow, obviously-correct reference.

The reference below builds the whole 8x image with three full Scale2x passes
and reads it at `floor(8 * (s + 1))`; the module under test holds only the 4x
level and applies the third pass pointwise. The two must agree exactly, on
values and on footprint, so the reference is kept permanently beside the
tests, the arrangement the compositor uses.

**Fixtures never put the transparent index at 0.** Index 0 is opaque magenta
throughout, so a zero fill or an unselected cell leaking into a result shows
up as index 0 rather than passing as transparency. The two-transparent
fixture uses indices 5 and 9, placed so a Scale2x corner rule fires on
exactly one reading of the keying: at the opaque pixel P, the cells above and
to the left hold 5 and the cells below and to the right hold 9. Keyed, all
four are one class and no corner rule fires; keyed by value, two do.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pytest

from daubed.core import rotsprite
from daubed.core import transform as transform_module
from daubed.core.geometry import Rect
from daubed.core.transform import AffineTransform, PointF, _continuous_source

TRANSPARENT = (5,)
BOTH_TRANSPARENT = (5, 9)


def fixture_lut() -> np.ndarray:
    lut = np.zeros((256, 4), np.uint8)
    lut[:] = (90, 90, 90, 255)
    lut[:10] = [
        (255, 0, 255, 255),  # 0: loud magenta, so a leak shows
        (255, 255, 255, 255),
        (220, 30, 30, 255),  # 2: the diagonal line, and P
        (30, 60, 220, 255),  # 3: the rectangle outline
        (40, 180, 40, 255),
        (0, 0, 0, 0),  # 5: transparent, deliberately not 0
        (240, 220, 40, 255),
        (128, 128, 128, 255),
        (10, 10, 10, 255),
        (255, 255, 255, 0),  # 9: a second transparent index
    ]
    return lut


LUT = fixture_lut()


# ----------------------------------------------------------------------
# The reference: full 8x image, then a centre sample
# ----------------------------------------------------------------------


def reference_keyed(pixels, mask, transparent):
    """Labels over every cell (unselected cells relabelled outside), and a
    label-to-key table sharing one key across the transparent class."""
    if pixels.ndim == 2:
        vals, inv = np.unique(pixels, return_inverse=True)
        trans = np.isin(vals, transparent)
    else:
        packed = np.ascontiguousarray(pixels).view("<u4")[..., 0]
        vals, inv = np.unique(packed, return_inverse=True)
        trans = (vals >> 24) == 0
    labels = inv.reshape(pixels.shape[:2]).astype(np.int32)
    n = len(vals)
    if mask is not None:
        labels[~mask] = n
    keyof = np.arange(n + 1, dtype=np.int32)
    if trans.any():
        keyof[:n][trans] = n + 1
    return labels, vals, keyof, n


def reference_scale2x(lab, keyof, eq):
    k = np.pad(keyof[lab], 1, mode="edge")
    lp = np.pad(lab, 1, mode="edge")
    B, H = k[:-2, 1:-1], k[2:, 1:-1]
    D, F = k[1:-1, :-2], k[1:-1, 2:]
    lD, lF = lp[1:-1, :-2], lp[1:-1, 2:]
    db, bf, dh, hf = eq(D, B), eq(B, F), eq(D, H), eq(H, F)
    h, w = lab.shape
    out = np.empty((2 * h, 2 * w), lab.dtype)
    out[0::2, 0::2] = np.where(db & ~bf & ~dh, lD, lab)
    out[0::2, 1::2] = np.where(bf & ~db & ~hf, lF, lab)
    out[1::2, 0::2] = np.where(dh & ~db & ~hf, lD, lab)
    out[1::2, 1::2] = np.where(hf & ~dh & ~bf, lF, lab)
    return out


def reference_intermediate(labels, keyof, n):
    lab = np.pad(labels, 1, constant_values=n)
    for _ in range(3):
        lab = reference_scale2x(lab, keyof, lambda a, b: a == b)
    return lab


def reference_sample_big(big, factor, sx, sy, outside):
    bx = np.floor(factor * (sx + 1.0)).astype(np.int64)
    by = np.floor(factor * (sy + 1.0)).astype(np.int64)
    inside = (bx >= 0) & (bx < big.shape[1]) & (by >= 0) & (by < big.shape[0])
    out = np.full(sx.shape, outside, big.dtype)
    out[inside] = big[by[inside], bx[inside]]
    return out


def reference(pixels, sx, sy, mask=None, transparent=()):
    labels, vals, keyof, n = reference_keyed(pixels, mask, transparent)
    big = reference_intermediate(labels, keyof, n)
    lab = reference_sample_big(big, 8, sx, sy, n)
    footprint = lab != n
    if pixels.ndim == 2:
        out = np.zeros(lab.shape, np.uint8)
        out[footprint] = vals[lab[footprint]]
    else:
        rgba = vals.astype("<u4").view(np.uint8).reshape(-1, 4)
        out = np.zeros(lab.shape + (4,), np.uint8)
        out[footprint] = rgba[lab[footprint]]
    return out, footprint


# ----------------------------------------------------------------------
# Fixtures and helpers
# ----------------------------------------------------------------------


def diagonal() -> np.ndarray:
    pixels = np.full((40, 40), 5, np.uint8)
    for i in range(4, 36):
        pixels[i, i] = 2
    return pixels


def rect_outline() -> np.ndarray:
    pixels = np.full((28, 40), 5, np.uint8)
    pixels[4, 4:36] = 3
    pixels[23, 4:36] = 3
    pixels[4:24, 4] = 3
    pixels[4:24, 35] = 3
    return pixels


def random_labels(seed: int = 7) -> np.ndarray:
    """23x17 over a small alphabet, so equal neighbours (and the rules) are common."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([0, 1, 2, 5, 9], np.uint8), size=(17, 23))


P = (8, 6)


def two_transparent() -> np.ndarray:
    """16x16: 5 above and left of the anti-diagonal through P, 9 on and below it."""
    yy, xx = np.mgrid[:16, :16]
    pixels = np.where(xx + yy < P[0] + P[1], 5, 9).astype(np.uint8)
    pixels[P] = 2
    return pixels


def about_centre(shape, *, angle=0.0, scale=1.0) -> AffineTransform:
    h, w = shape[:2]
    return AffineTransform(
        sx=scale, sy=scale, angle=math.radians(angle), pivot=PointF(w / 2.0, h / 2.0)
    )


def coords(shape, transform):
    src = Rect(0, 0, shape[1], shape[0])
    return _continuous_source(src, transform, transform.bbox_of(src))


def run(pixels, transform, mask=None, transparent=()):
    sx, sy = coords(pixels.shape, transform)
    built = rotsprite.build(pixels, mask, transparent)
    return rotsprite.sample(built, sx, sy)


def components8(mask: np.ndarray) -> int:
    seen = np.zeros_like(mask)
    h, w = mask.shape
    count = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        count += 1
        seen[y0, x0] = True
        queue = deque([(y0, x0)])
        while queue:
            y, x = queue.popleft()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        queue.append((yy, xx))
    return count


TRANSFORMS = {
    "rot15": dict(angle=15.0),
    "rot30": dict(angle=30.0),
    "rot45": dict(angle=45.0),
    "scale2x": dict(scale=2.0),
    "scale0.5x": dict(scale=0.5),
    "scale1.5x_rot30": dict(scale=1.5, angle=30.0),
}

FIXTURES = {
    "diagonal": diagonal,
    "rect_outline": rect_outline,
    "random_23x17": random_labels,
    "two_transparent": two_transparent,
}


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("fixture", sorted(FIXTURES))
@pytest.mark.parametrize("transform", sorted(TRANSFORMS))
def test_the_pointwise_last_pass_equals_the_full_8x_reference(kind, fixture, transform):
    pixels = FIXTURES[fixture]()
    if kind == "rgba":
        pixels = LUT[pixels]
    t = about_centre(pixels.shape, **TRANSFORMS[transform])
    sx, sy = coords(pixels.shape, t)
    want, want_footprint = reference(pixels, sx, sy, transparent=BOTH_TRANSPARENT)
    got, footprint = run(pixels, t, transparent=BOTH_TRANSPARENT)
    np.testing.assert_array_equal(footprint, want_footprint)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("transform", sorted(TRANSFORMS))
def test_a_masked_block_equals_the_reference(kind, transform):
    rng = np.random.default_rng(11)
    pixels = random_labels(3)
    mask = rng.random(pixels.shape) < 0.75
    if kind == "rgba":
        pixels = LUT[pixels]
    t = about_centre(pixels.shape, **TRANSFORMS[transform])
    sx, sy = coords(pixels.shape, t)
    want, want_footprint = reference(pixels, sx, sy, mask, BOTH_TRANSPARENT)
    got, footprint = run(pixels, t, mask, BOTH_TRANSPARENT)
    np.testing.assert_array_equal(footprint, want_footprint)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("angle", [15.0, 30.0])
def test_a_one_pixel_diagonal_stays_one_connected_line(angle):
    # Not 45 degrees: the centreline lands exactly on a column boundary there.
    pixels = diagonal()
    out, footprint = run(pixels, about_centre(pixels.shape, angle=angle), None, TRANSPARENT)
    assert components8(footprint & (out == 2)) == 1


def _cells_in_p(shape, transform):
    sx, sy = coords(shape, transform)
    in_p = (np.floor(sy) == P[0]) & (np.floor(sx) == P[1])
    assert in_p.any(), "no destination centre lands in P"
    return in_p


@pytest.mark.parametrize("spec", [dict(scale=2.0), dict(angle=15.0)], ids=["2x", "rot15"])
def test_two_transparent_indices_compare_as_one_class(spec):
    pixels = two_transparent()
    t = about_centre(pixels.shape, **spec)
    out, footprint = run(pixels, t, None, BOTH_TRANSPARENT)
    in_p = _cells_in_p(pixels.shape, t)
    assert (out[in_p] == 2).all() and footprint[in_p].all()


@pytest.mark.parametrize("spec", [dict(scale=2.0), dict(angle=15.0)], ids=["2x", "rot15"])
def test_every_alpha_0_rgba_value_compares_as_one_class(spec):
    pixels = LUT[two_transparent()]
    assert tuple(LUT[5]) == (0, 0, 0, 0) and tuple(LUT[9]) == (255, 255, 255, 0)
    t = about_centre(pixels.shape, **spec)
    out, footprint = run(pixels, t)
    in_p = _cells_in_p(pixels.shape, t)
    assert (out[in_p] == LUT[2]).all() and footprint[in_p].all()


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("spec", [dict(scale=2.0), dict(angle=15.0)], ids=["2x", "rot15"])
def test_a_transparent_pixel_comes_out_as_its_own_value(kind, spec):
    source = two_transparent()
    pixels = source if kind == "indexed" else LUT[source]
    t = about_centre(pixels.shape, **spec)
    out, footprint = run(pixels, t, None, BOTH_TRANSPARENT)
    sx, sy = coords(pixels.shape, t)
    col, row = np.floor(sx).astype(int), np.floor(sy).astype(int)
    # Deep: every cell within two of the source cell is 9.
    padded = np.pad(source, 2, constant_values=0)
    deep = np.zeros(source.shape, bool)
    for y in range(source.shape[0]):
        for x in range(source.shape[1]):
            deep[y, x] = (padded[y : y + 5, x : x + 5] == 9).all()
    inside = (col >= 0) & (col < 16) & (row >= 0) & (row < 16)
    hits = np.zeros(out.shape[:2], bool)
    hits[inside] = deep[row[inside], col[inside]]
    assert hits.sum() > 10
    assert footprint[hits].all()
    want = 9 if kind == "indexed" else LUT[9]
    assert (out[hits] == want).all()


def lasso_on_index_0():
    """Selected cells hold 1, 2, 3, 5 and 9 (5 transparent); unselected cells 0."""
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:24, :30]
    mask = ((yy - 12) / 10.0) ** 2 + ((xx - 15) / 13.0) ** 2 <= 1.0
    mask[10:14, 20:] = False  # a notch cut into one side
    pixels = rng.choice(np.array([1, 2, 3, 5, 9], np.uint8), size=mask.shape)
    pixels[~mask] = 0
    return pixels, mask


@pytest.mark.parametrize(
    "spec",
    [dict(scale=2.0), dict(scale=1.5), dict(angle=30.0)],
    ids=["2x", "1.5x", "rot30"],
)
def test_unselected_cells_never_reach_the_footprint(spec):
    pixels, mask = lasso_on_index_0()
    assert not (pixels[mask] == 0).any()
    t = about_centre(pixels.shape, **spec)
    sx, sy = coords(pixels.shape, t)
    col, row = np.floor(sx).astype(int), np.floor(sy).astype(int)
    inside = (col >= 0) & (col < mask.shape[1]) & (row >= 0) & (row < mask.shape[0])
    assert (~mask[row[inside], col[inside]]).sum() > 20, "nothing samples an unselected cell"
    out, footprint = run(pixels, t, mask, TRANSPARENT)
    assert footprint.any()
    assert not (out[footprint] == 0).any()


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("transform", ["rot15", "rot30", "scale2x", "scale0.5x", "scale1.5x_rot30"])
def test_every_output_value_is_a_selected_source_value(kind, seed, transform):
    rng = np.random.default_rng(seed)
    source = rng.choice(np.array([0, 1, 2, 3, 5, 9], np.uint8), size=(19, 26))
    mask = rng.random(source.shape) < 0.7
    pixels = source if kind == "indexed" else LUT[source]
    t = about_centre(pixels.shape, **TRANSFORMS[transform])
    out, footprint = run(pixels, t, mask, BOTH_TRANSPARENT)
    assert footprint.any()
    if kind == "indexed":
        assert set(np.unique(out[footprint])) <= set(np.unique(pixels[mask]))
    else:
        have = {tuple(v) for v in pixels[mask]}
        assert {tuple(v) for v in out[footprint]} <= have


class _NumpyWithoutUnique:
    """numpy, except that reaching `unique` fails loudly (and not as a ValueError)."""

    def __getattr__(self, name):
        if name == "unique":
            raise AssertionError("np.unique was reached before the size check")
        return getattr(np, name)


def test_build_refuses_above_max_cells_before_labelling(monkeypatch):
    monkeypatch.setattr(rotsprite, "MAX_CELLS", 100)
    exact = np.full((10, 10), 2, np.uint8)
    assert rotsprite.build(exact).shape == (10, 10)
    monkeypatch.setattr(rotsprite, "np", _NumpyWithoutUnique())
    for pixels in (np.full((10, 11), 2, np.uint8), np.zeros((11, 10, 4), np.uint8)):
        with pytest.raises(ValueError, match="100"):
            rotsprite.build(pixels)


def test_labels_take_the_smallest_dtype_that_holds_them():
    at_most_255 = np.arange(255, dtype=np.uint8).reshape(15, 17)
    assert rotsprite.build(at_most_255).level4.dtype == np.uint8
    all_256 = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert rotsprite.build(all_256).level4.dtype == np.uint16
    many = np.zeros((256, 257, 4), np.uint8)
    count = np.arange(many.shape[0] * many.shape[1]).reshape(many.shape[:2])
    many[..., 0], many[..., 1], many[..., 2] = count & 255, (count >> 8) & 255, count >> 16
    many[..., 3] = 255
    assert len(np.unique(many.reshape(-1, 4), axis=0)) == 256 * 257
    assert rotsprite.build(many).level4.dtype == np.int32


# ----------------------------------------------------------------------
# The image edge kept: Resize Image's RotSprite
# ----------------------------------------------------------------------


def reference_edges_kept(pixels, sx, sy, transparent=()):
    """The per-pass-clamp reference: no outside label, each of the three
    passes replicating its own edge, then a centre sample clamped to the image."""
    labels, vals, keyof, n = reference_keyed(pixels, None, transparent)
    big = labels
    for _ in range(3):
        big = reference_scale2x(big, keyof, lambda a, b: a == b)
    bx = np.clip(np.floor(8 * sx).astype(np.int64), 0, big.shape[1] - 1)
    by = np.clip(np.floor(8 * sy).astype(np.int64), 0, big.shape[0] - 1)
    lab = big[by, bx]
    if pixels.ndim == 2:
        return vals[lab].astype(np.uint8)
    return vals.astype("<u4").view(np.uint8).reshape(-1, 4)[lab]


def reference_pad_once(labels, keyof, pad):
    """Edge-pad once at 1x, three passes, crop back: equal to the per-pass clamp."""
    big = np.pad(labels, pad, mode="edge")
    for _ in range(3):
        big = reference_scale2x(big, keyof, lambda a, b: a == b)
    return big[8 * pad : -8 * pad, 8 * pad : -8 * pad]


def resize_coords(shape, dst_w, dst_h):
    h, w = shape[:2]
    t = AffineTransform(sx=dst_w / w, sy=dst_h / h)
    src, dst = Rect(0, 0, w, h), Rect(0, 0, dst_w, dst_h)
    return src, t, dst, _continuous_source(src, t, dst)


def edges_kept(pixels, dst_w, dst_h, transparent=BOTH_TRANSPARENT):
    src, t, dst, _ = resize_coords(pixels.shape, dst_w, dst_h)
    return transform_module.resample_rotsprite_edges_kept(
        pixels, src, t, dst, transparent if pixels.ndim == 2 else None
    )


def odd_8x_indices(pixels_shape, dst_w, dst_h) -> bool:
    _, _, _, (sx, sy) = resize_coords(pixels_shape, dst_w, dst_h)
    return bool(((np.floor(8 * sx) % 2) == 1).any() or ((np.floor(8 * sy) % 2) == 1).any())


RESIZE_FIXTURES = {
    "diagonal": diagonal,
    "rect_outline": rect_outline,
    "two_transparent": two_transparent,
    "random_23x17": random_labels,
    "random_26x30": lambda: np.random.default_rng(9).choice(
        np.array([0, 1, 2, 5, 9], np.uint8), size=(30, 26)
    ),
}

#: (x scale, y scale) of each destination size, per path.
SHRINKS = {
    "0.5x": (0.5, 0.5),
    "0.25x": (0.25, 0.25),
    "0.75x_0.5x": (0.75, 0.5),
    "third": (1 / 3, 1 / 3),
}
ENLARGES = {"2x": (2.0, 2.0), "1.5x": (1.5, 1.5), "3x_0.75x": (3.0, 0.75)}


def _sized(pixels, scale):
    h, w = pixels.shape[:2]
    return max(1, round(w * scale[0])), max(1, round(h * scale[1]))


@pytest.mark.parametrize("pad", [1, 2, 3])
def test_padding_once_at_1x_equals_clamping_every_pass(pad):
    """A guard, not a control: a clamped outward neighbour is the cell
    itself, so no rule writes an outward sub-cell with anything but the
    centre, and edge-padding once gives the same image as clamping each pass."""
    rng = np.random.default_rng(pad)
    for _ in range(40):
        h, w = rng.integers(1, 12, 2)
        pixels = rng.choice(np.array([0, 1, 2, 5, 9], np.uint8), size=(h, w))
        labels, _vals, keyof, _n = reference_keyed(pixels, None, BOTH_TRANSPARENT)
        per_pass = labels
        for _ in range(3):
            per_pass = reference_scale2x(per_pass, keyof, lambda a, b: a == b)
        np.testing.assert_array_equal(reference_pad_once(labels, keyof, pad), per_pass)


# Control: swapping the first pass's top-right and bottom-left rules turned
# every scale red, the odd-index 0.75x by 0.5x included.
@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("fixture", sorted(RESIZE_FIXTURES))
@pytest.mark.parametrize("scale", sorted(SHRINKS))
def test_the_shrink_path_equals_the_per_pass_clamp_reference(monkeypatch, kind, fixture, scale):
    monkeypatch.setattr(transform_module, "_ROTSPRITE_SLAB_RATIO", float("inf"))
    source = RESIZE_FIXTURES[fixture]()
    pixels = source if kind == "indexed" else LUT[source]
    dst_w, dst_h = _sized(pixels, SHRINKS[scale])
    _, _, _, (sx, sy) = resize_coords(pixels.shape, dst_w, dst_h)
    want = reference_edges_kept(pixels, sx, sy, BOTH_TRANSPARENT)
    np.testing.assert_array_equal(edges_kept(pixels, dst_w, dst_h), want)


def test_the_shrink_cases_include_odd_8x_indices():
    """The first-pass control is only discriminating where a sample lands on
    an odd 8x index; at 0.5x about the origin every one is even."""
    pixels = random_labels()
    odd = {name: odd_8x_indices(pixels.shape, *_sized(pixels, s)) for name, s in SHRINKS.items()}
    assert odd["0.75x_0.5x"], odd


# Control: `_ROTSPRITE_HALO = 0` turned the one-row-band cases red.
@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("fixture", sorted(RESIZE_FIXTURES))
@pytest.mark.parametrize("scale", sorted(ENLARGES))
def test_the_enlarge_path_equals_the_reference_in_one_row_bands(monkeypatch, kind, fixture, scale):
    monkeypatch.setattr(transform_module, "_ROTSPRITE_SLAB_RATIO", 0.0)
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    source = RESIZE_FIXTURES[fixture]()
    pixels = source if kind == "indexed" else LUT[source]
    dst_w, dst_h = _sized(pixels, ENLARGES[scale])
    assert odd_8x_indices(pixels.shape, dst_w, dst_h) or scale == "2x"
    _, _, _, (sx, sy) = resize_coords(pixels.shape, dst_w, dst_h)
    want = reference_edges_kept(pixels, sx, sy, BOTH_TRANSPARENT)
    np.testing.assert_array_equal(edges_kept(pixels, dst_w, dst_h), want)


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("size", [(9, 7), (40, 28), (13, 51), (5, 3)])
def test_the_ratio_picks_the_path_and_either_gives_the_same_image(monkeypatch, kind, size):
    """Guard: the crossover is a speed choice only. The spy proves each
    setting really took a different path."""
    source = random_labels(4)
    pixels = source if kind == "indexed" else LUT[source]
    built = []
    real = rotsprite.dense_passes
    monkeypatch.setattr(
        rotsprite, "dense_passes", lambda *a: built.append(1) or real(*a)
    )
    results = {}
    for ratio in (0.0, float("inf")):
        built.clear()
        monkeypatch.setattr(transform_module, "_ROTSPRITE_SLAB_RATIO", ratio)
        results[ratio] = edges_kept(pixels, *size)
        assert bool(built) == (ratio == 0.0)
    np.testing.assert_array_equal(results[0.0], results[float("inf")])


def test_edges_kept_refuses_a_rotation_and_indices_without_transparency():
    pixels = random_labels()
    src = Rect(0, 0, pixels.shape[1], pixels.shape[0])
    turned = about_centre(pixels.shape, angle=30.0)
    with pytest.raises(ValueError, match="axis-aligned"):
        transform_module.resample_rotsprite_edges_kept(
            pixels, src, turned, turned.bbox_of(src), BOTH_TRANSPARENT
        )
    doubled = AffineTransform(sx=2.0, sy=2.0)
    with pytest.raises(ValueError, match="transparent indices"):
        transform_module.resample_rotsprite_edges_kept(
            pixels, src, doubled, doubled.bbox_of(src), None
        )


# ----------------------------------------------------------------------
# The band pool: the edge-kept resize gives the same bytes on it as off it
# ----------------------------------------------------------------------


# Control: ending the band list one row early (`range(0, height - 1, rows)`)
# dropped the last row from every one-row-band run and turned every case red.
@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("ratio", [0.0, float("inf")], ids=["slab", "pointwise"])
@pytest.mark.parametrize("scale", ["1.5x", "3x_0.75x", "0.75x_0.5x", "third"])
def test_edges_kept_on_the_pool_equals_one_worker_and_one_band(monkeypatch, kind, ratio, scale):
    """Three ways to the same bytes on both paths: one band, one-row bands
    on one worker, and one-row bands on the pool. Transparent indices 5 and
    9, and index 0 opaque, as everywhere in this file."""
    from daubed.core import bands

    built = []
    real = bands.ThreadPoolExecutor
    monkeypatch.setattr(
        bands, "ThreadPoolExecutor", lambda *a, **k: built.append(1) or real(*a, **k)
    )
    monkeypatch.setattr(transform_module, "_ROTSPRITE_SLAB_RATIO", ratio)
    source = RESIZE_FIXTURES["random_26x30"]()
    pixels = source if kind == "indexed" else LUT[source]
    size = _sized(pixels, {**SHRINKS, **ENLARGES}[scale])

    whole = edges_kept(pixels, *size)
    assert not built, "the default budget is one band here"
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    monkeypatch.setattr(bands, "workers", lambda: 2)
    pooled = edges_kept(pixels, *size)
    assert built == [1]
    monkeypatch.setattr(bands, "workers", lambda: 1)
    serial = edges_kept(pixels, *size)
    assert built == [1]

    assert whole[-1].any(), "the last row must hold something, or a dropped row hides"
    np.testing.assert_array_equal(serial, whole)
    np.testing.assert_array_equal(pooled, whole)
