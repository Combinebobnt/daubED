"""`core/noise.py`: the position hash and the fractal cloud field.

Verified by reverting the implementation and watching each control turn red,
not by reading it. The mutation each control catches is named beside it.
"""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import pytest

import daubed.core.noise as noise
from daubed.core.geometry import Rect, Size
from daubed.core.noise import (
    OCTAVE_MOMENTS,
    ST_CELL_X,
    ST_CELL_Y,
    ST_OCTAVE_OFFSET,
    ST_PIXEL,
    ST_SCATTER,
    clamp_round,
    cloud_field,
    coverage_mask,
    gauss_grid,
    hash32,
    hash32_grid,
    octave_count,
    position_hash,
    value_fbm,
    weighted_pick,
)

# --- the hash ---------------------------------------------------------------


def test_position_hash_is_deterministic_and_within_a_byte():
    xx = np.arange(64, dtype=np.int64)[None, :]
    yy = np.arange(48, dtype=np.int64)[:, None]
    first = position_hash(xx, yy, 3)
    second = position_hash(xx, yy, 3)

    assert np.array_equal(first, second)
    assert first.min() >= 0
    assert first.max() <= 255


def test_position_hash_mixes_its_seed():
    """Revert that reddens this: drop `seed` from the hash mix."""
    xx = np.arange(64, dtype=np.int64)[None, :]
    yy = np.arange(48, dtype=np.int64)[:, None]

    assert not np.array_equal(position_hash(xx, yy, 1), position_hash(xx, yy, 2))


# --- the octave ramp --------------------------------------------------------


def test_octave_count_halves_until_the_cell_is_under_two_pixels():
    assert octave_count(2) == 1
    assert octave_count(4) == 2
    assert octave_count(32) == 5
    assert octave_count(256) == 8  # capped, not 8 by arithmetic accident
    assert octave_count(1024) == 8


# --- the field --------------------------------------------------------------


BASES = ("value", "perlin", "simplex", "cells", "cell_edges")
FRACTALS = ("fbm", "turbulence", "ridged")
PAIRS = [(b, f) for b in BASES for f in FRACTALS]
TILEABLE_BASES = tuple(b for b in BASES if b != "simplex")
WINDOW_CASES = [
    (b, f, tileable) for b, f in PAIRS for tileable in (False, True)
    if not tileable or b in TILEABLE_BASES
]


@pytest.mark.parametrize("basis,digest", (
    ("value", "467be9138bd55afe5be861965adf6807fee2298dce358bdbd452e8b1ffe55547"),
    ("perlin", "3159a0391a70b6631c38f7f61aea4c7846c3ddcc2d120ad431ad0e64bcb31086"),
    ("simplex", "8ef16fee7a89f5137d5375c9f56fe0309203921b22d0a97a9eb128bf91bd066a"),
    ("cells", "67d66c8274c6e14754414cdd17122441cd26feccf25dac19cf77e71a64c4c65c"),
    ("cell_edges", "909fd1e652a91c9069479dbfb689f043756951c040165d9fad7d9673e480eab8"),
))
def test_cloud_field_bytes_survive_shared_octave_extraction(basis, digest):
    fields = (cloud_field(Rect(5, 3, 49, 37), Size(83, 61), scale=23,
                          roughness=37, seed=17, step=3, tileable=tileable,
                          basis=basis, fractal=fractal)
              for fractal in FRACTALS for tileable in (False, True))
    assert sha256(b"".join(field.astype("<f4").tobytes() for field in fields)).hexdigest() == digest


@pytest.mark.parametrize("step,digest", [
    (1, "ca8173cf0b8fd820a3e9696ba9ebe128e6dbcb7d8220ae2c0078f83b5cbfeb50"),
    (4, "7db93b71077cd30a00a75fd4263c76e6cbe51910ddf9c367199696c03689ddf5"),
    (17, "4ea9d30b39ccbb0c5382004d04380e7c61ea2eca70de5178c403afbad29fd02d"),
])
def test_value_fbm_reusing_rows_keeps_fractional_field_bytes(step, digest):
    axis = np.arange(128) * step
    field = value_fbm(axis - 11.25, axis - 9.75, scale=256, roughness=100, seed=123456)
    assert sha256(field.astype("<f8").tobytes()).hexdigest() == digest


def _field(**kwargs):
    defaults = dict(scale=32, roughness=50, seed=1, tileable=False)
    defaults.update(kwargs)
    rect = defaults.pop("rect", Rect(0, 0, 128, 96))
    size = defaults.pop("size", Size(128, 96))
    return cloud_field(rect, size, **defaults)


@pytest.mark.parametrize(
    "rect,scale,roughness,tileable,digest",
    [
        (Rect(0, 0, 23, 19), 8, 0, False,
         "299dfac17547f9d43d70171e225257855d68b217b5d7524363b4fc0887be4088"),
        (Rect(-9, -5, 23, 19), 8, 70, True,
         "cf64af7b0356fa5049bef3721c183f038ac2f51fde14f67afcfafbf4004ae746"),
        (Rect(-9, -5, 23, 19), 32, 70, False,
         "e34aca43f1d12de5e4a1e9022b5750980bdc35b660458c9ee4e909e8f35f19f8"),
        (Rect(0, 0, 23, 19), 32, 0, True,
         "ce3f5b3c6954c627c998dcd7ad1c52783e651e9b323d49f69ba4a8991f149c51"),
    ],
)
def test_value_fbm_field_is_pinned(rect, scale, roughness, tileable, digest):
    """Pre-selector float32 bytes. Revert: change the legacy octave's fade."""
    field = _field(
        rect=rect, size=Size(45, 37), scale=scale, roughness=roughness,
        seed=9234, tileable=tileable,
    )
    assert field.dtype == np.float32
    assert sha256(field.astype("<f4").tobytes()).hexdigest() == digest


@pytest.mark.parametrize("basis", BASES)
def test_the_same_seed_is_byte_identical_and_a_different_seed_differs(basis):
    """Revert: drop `seed` from the hash mix."""
    assert np.array_equal(_field(seed=7, basis=basis), _field(seed=7, basis=basis))
    assert not np.array_equal(_field(seed=7, basis=basis), _field(seed=8, basis=basis))


@pytest.mark.parametrize(
    "basis,fractal,size",
    [(b, f, Size(96, 64)) for b in TILEABLE_BASES for f in FRACTALS]
    + [(b, f, Size(97, 63)) for b in TILEABLE_BASES[1:] for f in FRACTALS],
)
def test_a_tileable_field_repeats_at_the_document_period(basis, fractal, size):
    """Revert: remove the modulo wrap on the lattice coordinates."""
    doubled = cloud_field(
        Rect(-21, -39, 2 * size.w, 2 * size.h),
        size,
        scale=32,
        roughness=50,
        seed=4,
        tileable=True,
        basis=basis,
        fractal=fractal,
    )

    assert np.array_equal(doubled[:, : size.w], doubled[:, size.w :])
    assert np.array_equal(doubled[: size.h, :], doubled[size.h :, :])


@pytest.mark.parametrize("basis", BASES)
def test_a_non_tileable_field_does_not_repeat(basis):
    """The guard that the control above can fail at all: with `tileable` off
    the same two comparisons must differ."""
    size = Size(96, 64)
    doubled = cloud_field(
        Rect(0, 0, 2 * size.w, 2 * size.h),
        size,
        scale=32,
        roughness=50,
        seed=4,
        tileable=False,
        basis=basis,
    )

    assert not np.array_equal(doubled[:, : size.w], doubled[:, size.w :])
    assert not np.array_equal(doubled[: size.h, :], doubled[size.h :, :])


@pytest.mark.parametrize("basis,fractal,tileable", WINDOW_CASES)
def test_a_sub_rect_equals_the_matching_slice_of_the_whole_field(basis, fractal, tileable):
    """The anchoring invariant. Revert: anchor the lattice to `rect`'s own
    origin instead of the document's, so the sub-rect restarts the field."""
    settings = dict(size=Size(127, 95), scale=24, roughness=60, seed=9, tileable=tileable,
                    basis=basis, fractal=fractal)
    whole = cloud_field(Rect(-29, -37, 128, 96), **settings)
    rect = Rect(-12, -14, 40, 31)
    part = cloud_field(rect, **settings)

    assert np.array_equal(part, whole[23 : 23 + 31, 17 : 17 + 40])
    # A sparse stride can use a different lattice lookup than the full field.
    assert np.array_equal(cloud_field(rect, step=11, **settings), part[::11, ::11])


@pytest.mark.parametrize("fractal", FRACTALS)
def test_simplex_ignores_tileable_before_frequency_snapping(fractal):
    """Revert: snap to the document period before selecting untiled Simplex."""
    settings = dict(basis="simplex", fractal=fractal, size=Size(97, 63), scale=24)
    assert np.array_equal(_field(tileable=False, **settings), _field(tileable=True, **settings))


@pytest.mark.parametrize("basis,fractal", PAIRS)
@pytest.mark.parametrize("roughness", [0, 50, 100])
def test_the_field_stays_within_zero_and_one(basis, fractal, roughness):
    """A cheap invariant, not a discriminating control: the final clip holds
    it up whatever the octave sum does, so no revert to the weighting can
    redden it. The control that actually catches a missing weight-sum
    normalisation is the one below."""
    field = _field(roughness=roughness, basis=basis, fractal=fractal)

    assert field.min() >= 0.0
    assert field.max() <= 1.0


@pytest.mark.parametrize("basis,fractal", PAIRS)
@pytest.mark.parametrize("roughness", [0, 50, 100])
def test_the_field_is_not_flattened_against_a_clip(basis, fractal, roughness):
    """Revert: drop the weight-sum normalisation.

    Without it the octave sum has mean `sum(w)/2` rather than 0.5, so the
    stretch recentres a field that is already off-centre and almost every
    pixel saturates. The range check above cannot see that, because clipping
    to 0..1 is exactly what a saturated field satisfies.
    """
    field = _field(roughness=roughness, basis=basis, fractal=fractal, seed=12)
    interior = ((field > 0.05) & (field < 0.95)).mean()

    assert interior > 0.5


@pytest.mark.parametrize("basis,fractal", PAIRS)
@pytest.mark.parametrize("roughness", [0, 50, 100])
def test_the_field_reaches_both_ends_after_the_contrast_stretch(basis, fractal, roughness):
    """Revert: drop the analytic contrast stretch. Without it the practical
    range at these settings is about 0.15..0.85 and both tails are empty."""
    size = Size(512, 512)
    field = cloud_field(
        Rect(0, 0, 512, 512), size, scale=32, roughness=roughness, seed=2, tileable=False,
        basis=basis, fractal=fractal,
    )

    assert (field < 0.05).mean() >= 0.01
    assert (field > 0.95).mean() >= 0.01


@pytest.mark.parametrize("basis,fractal", PAIRS[1:])
def test_each_basis_and_fractal_changes_the_field(basis, fractal):
    actual = _field(basis=basis, fractal=fractal)
    if basis != "value":
        assert not np.array_equal(actual, _field(basis="value", fractal=fractal))
    if fractal != "fbm":
        assert not np.array_equal(actual, _field(basis=basis, fractal="fbm"))


def _horizontal_energy(field: np.ndarray) -> float:
    return float(np.abs(np.diff(field.astype(np.float64), axis=1)).mean())


def test_roughness_adds_high_frequency_energy():
    """Revert: ignore `roughness` and hardcode the persistence."""
    smooth = _field(roughness=0, seed=5)
    grainy = _field(roughness=100, seed=5)

    assert _horizontal_energy(grainy) > _horizontal_energy(smooth)


@pytest.mark.parametrize("basis,fractal", PAIRS)
def test_a_larger_scale_is_smoother(basis, fractal):
    """Revert: ignore `scale`."""
    fine = _field(scale=4, seed=5, basis=basis, fractal=fractal)
    coarse = _field(scale=64, seed=5, basis=basis, fractal=fractal)

    assert _horizontal_energy(coarse) < _horizontal_energy(fine)


def test_roughness_zero_uses_the_base_octave_alone():
    """Persistence 0 must weight octave 0 at 1 and every later octave at 0,
    which is `0 ** 0 == 1` doing real work rather than an accident."""
    base_only = _field(roughness=0, scale=32, seed=6)
    single_octave = _field(roughness=0, scale=2, seed=6)

    assert base_only.shape == single_octave.shape
    assert not np.array_equal(base_only, single_octave)
    assert base_only.min() >= 0.0


@pytest.mark.parametrize("basis", BASES)
def test_the_measured_per_octave_variance_matches_the_stretch_constant(basis):
    """Measure all three shapes from one raw octave, independently of the stretch.

    Average four seeds because the spread depends on the number of lattice
    cells, not the pixel count. The window is separate from the measurement
    probe's origin, and the test keeps the legacy variance tolerance.
    """
    axis = np.arange(256, 1280, dtype=np.float64)
    measured = {fractal: [] for fractal in FRACTALS}
    for seed in (13, 14, 15, 16):
        octave = noise._OCTAVES[basis](
            axis, axis, freq_x=1 / 16, freq_y=1 / 16, cells_x=None, cells_y=None, seed=seed,
        )
        for fractal in FRACTALS:
            shaped = noise._shape_octave(octave, basis, fractal)
            measured[fractal].append((shaped.mean(), shaped.var()))

    for fractal, stats in measured.items():
        mean, variance, *_ = OCTAVE_MOMENTS[basis, fractal]
        actual_mean, actual_variance = np.mean(stats, axis=0)
        assert actual_variance == pytest.approx(variance, abs=0.002), fractal
        assert actual_mean == pytest.approx(mean, abs=0.02), fractal


@pytest.mark.parametrize("fractal", ["turbulence", "ridged"])
def test_perlin_offsets_break_the_coarse_vertex_grid(fractal):
    """Revert: no offset, so every coarse vertex is a zero of every octave."""
    field = _field(basis="perlin", fractal=fractal, roughness=75)
    vertices = field[::32, ::32]
    assert np.ptp(vertices) > 0.01


def test_simplex_offsets_break_the_coarse_vertex_grid():
    """Sample the actual unshifted vertices, not nearby integer pixel positions."""
    # Skew-lattice vertices (i, 0) unskew to these paired Cartesian positions.
    i = np.arange(-3, 4)
    g2 = (3.0 - np.sqrt(3.0)) / 6.0
    xs = (i - i * g2) * 32
    ys = (-i * g2) * 32
    diagonal = noise._simplex_octave(
        xs, ys, freq_x=1 / 8, freq_y=1 / 8, cells_x=None, cells_y=None, seed=9,
    ).diagonal()
    assert np.max(np.abs(diagonal)) > 0.01


def test_simplex_lookup_hashes_in_int64_even_with_an_int32_default(monkeypatch):
    """NumPy 1.x on Windows can otherwise overflow only in the cached path."""
    arange = np.arange
    axis = arange(96, 160, dtype=np.float64)
    position_hash = noise.position_hash
    hash_calls = []

    def checked_hash(x, y, seed):
        hash_calls.append((x.dtype, y.dtype))
        return position_hash(x, y, seed)

    monkeypatch.setattr(noise, "position_hash", checked_hash)
    monkeypatch.setattr(np, "arange", lambda *args, dtype=np.int32: arange(*args, dtype=dtype))
    cached = noise._simplex_raw(axis, axis, 1 / 16, 1 / 16, 4)
    assert hash_calls == [(np.dtype("int64"), np.dtype("int64"))]
    hash_calls.clear()
    sparse = noise._simplex_raw(axis[:1], axis[:1], 1 / 16, 1 / 16, 4)
    assert len(hash_calls) == 3
    np.testing.assert_array_equal(cached[:1, :1], sparse)


def _cell_oracle(axis, seed, jitter):
    """Enumerate all 49 candidates per sample, then sort, using the scalar hash."""
    ox, oy = (hash32(0, 0, seed, ST_OCTAVE_OFFSET | lane) / 2**32 for lane in (0, 1))
    x = axis[None, :] / 8 + ox
    y = axis[:, None] / 8 + oy
    gx, gy = np.floor(x).astype(int), np.floor(y).astype(int)
    tx, ty = x - gx, y - gy
    cols = range(int(gx.min()) - 3, int(gx.max()) + 4)
    rows = range(int(gy.min()) - 3, int(gy.max()) + 4)
    px, py = (np.array([[hash32(c, r, seed, stream) / 2**32 for c in cols] for r in rows])
              for stream in (ST_CELL_X, ST_CELL_Y))
    margin = (1 - jitter) / 2
    px, py = margin + jitter * px, margin + jitter * py
    distances = []
    for j in range(-3, 4):
        for i in range(-3, 4):
            cells = gy + j - rows.start, gx + i - cols.start
            dx = tx - (i + px[cells])
            dy = ty - (j + py[cells])
            distances.append(dx * dx + dy * dy)
    return np.sort(distances, axis=0)[:2]


@pytest.mark.parametrize("jitter", [0.6, 1.0])
def test_the_cells_search_matches_the_brute_force_oracle(jitter, monkeypatch):
    """Revert: 3x3 with full jitter misses second neighbours (~0.013% of pixels)."""
    monkeypatch.setattr(noise, "_CELL_JITTER", jitter)
    axis = np.arange(-96, 96, dtype=np.float64)
    seed = 13
    expected = _cell_oracle(axis, seed, jitter)
    got = noise._cell_distances(
        axis, axis, freq_x=1 / 8, freq_y=1 / 8, cells_x=None, cells_y=None, seed=seed, second=True,
    )
    np.testing.assert_array_equal(got, expected)


def test_full_jitter_can_put_the_nearest_site_two_cells_away(monkeypatch):
    """An adversarial F1 miss even when the random test hits only F2 misses."""
    monkeypatch.setattr(noise, "_CELL_JITTER", 1.0)
    monkeypatch.setattr(noise, "_octave_offset", lambda _seed: (0., 0.))
    x, y = 1 / 64, 1 / 8
    almost_zero, almost_one = 1 << 22, 2**32 - (1 << 22)

    def corners(col, row, seed, stream):
        outside = (col == -2) & (row == 0)
        if stream == ST_CELL_X:
            return np.where(outside | (col >= 0), almost_one, almost_zero)
        return np.where(outside, int(y * 2**32), np.where(row >= 0, almost_one, almost_zero))

    monkeypatch.setattr(noise, "hash32_grid", corners)
    nearest, _ = noise._cell_distances(
        np.array([x]), np.array([y]), freq_x=1.0, freq_y=1.0,
        cells_x=None, cells_y=None, seed=0, second=False,
    )
    assert nearest.item() == (1 + 1 / 1024 + x)**2


# ---------------------------------------------------------------------------
# The 32-bit hash family, and the gaussian built on it.
#
# The golden vectors are copied from the CC0 plugin this arithmetic comes
# from, never recomputed here: a vector derived from the implementation under
# test checks only that the implementation equals itself.
# ---------------------------------------------------------------------------

#: `(x, y, seed, stream) -> expected`. The last two rows are the ones that
#: matter most: negative lattice indices exercise the 32-bit masking, and the
#: large-coordinate row exercises the uint64 accumulator.
HASH32_GOLDEN = (
    ((0, 0, 0, 0), 0x4997EB7B),
    ((1, 0, 0, 0), 0x62376CF6),
    ((0, 1, 0, 0), 0x4B7AC4C9),
    ((0, 0, 1, 0), 0x4953F7DE),
    ((0, 0, 0, 1), 0x6C8B7CEE),
    ((-1, -1, 0, 0x204), 0x86487663),
    ((100000, 65535, 255, 0x412), 0x8134E522),
)

#: Preserve the source effect's published `ST_SITE | 0x20` vector. Clouds uses
#: the same base number only as the standalone feature-point y stream.
_ST_SITE = 4 << 8

GAUSS_GOLDEN = (
    ((0, 0, ST_PIXEL | 0x00), 0.28611987858544924),
    ((7, 11, ST_PIXEL | 0x10), -0.10680662055057512),
    ((-3, -5, _ST_SITE | 0x20), 0.60737339211552455),
)


@pytest.mark.parametrize("args,expected", HASH32_GOLDEN)
def test_the_scalar_hash32_golden_vectors(args, expected):
    """Revert: change any FNV or fmix constant, or drop a `& 0xFFFFFFFF`."""
    assert hash32(*args) == expected


@pytest.mark.parametrize("args,expected", HASH32_GOLDEN)
def test_the_vectorised_hash32_golden_vectors(args, expected):
    x, y, seed, stream = args
    got = hash32_grid(np.array(x), np.array(y), seed, stream)

    assert int(got) == expected


def test_hash32_grid_equals_the_scalar_oracle_over_a_whole_grid():
    """Revert: accumulate in int64 instead of uint64, so
    `2246822507 * (2**32 - 1)` overflows and the answer is silently wrong."""
    xx = np.arange(-8, 56, dtype=np.int64)[None, :]
    yy = np.arange(-8, 56, dtype=np.int64)[:, None]
    grid = hash32_grid(xx, yy, 5, ST_PIXEL | 0x10)

    expected = np.array(
        [[hash32(int(x), int(y), 5, ST_PIXEL | 0x10) for x in xx[0]] for y in yy[:, 0]],
        dtype=np.uint64,
    )
    np.testing.assert_array_equal(grid.astype(np.uint64), expected)


@pytest.mark.parametrize("args,expected", GAUSS_GOLDEN)
def test_the_gauss_golden_vectors(args, expected):
    """Revert: reorder the four lane draws, or fuse them into one hash."""
    x, y, stream_base = args
    got = gauss_grid(np.array(x), np.array(y), 0, stream_base)

    assert float(got) == expected


def test_gauss_grid_has_unit_variance_and_zero_mean():
    """Revert: drop the `- 2.0` recentre, or the `* SQRT3` rescale."""
    xx = np.arange(1000, dtype=np.int64)[None, :]
    yy = np.arange(1000, dtype=np.int64)[:, None]
    field = gauss_grid(xx, yy, 21, ST_PIXEL | 0x00)

    assert field.mean() == pytest.approx(0.0, abs=0.01)
    assert field.var() == pytest.approx(1.0, abs=0.01)


def test_gauss_grid_is_bounded_so_there_are_no_rare_specks():
    """Revert: sum three uniforms instead of four, which changes the bound.

    The bound is a qualitative property of this grain rather than a detail:
    an unbounded normal would put occasional isolated white and black pixels
    into a flat area at any intensity.
    """
    xx = np.arange(700, dtype=np.int64)[None, :]
    yy = np.arange(700, dtype=np.int64)[:, None]
    field = gauss_grid(xx, yy, 2, ST_PIXEL | 0x00)

    assert np.abs(field).max() <= 3.4642


@pytest.mark.parametrize("coverage,low,high", [(50, 0.45, 0.55), (25, 0.20, 0.30)])
def test_coverage_mask_gates_about_the_fraction_it_was_asked_for(coverage, low, high):
    """Revert: flip the comparison in the gate."""
    xx = np.arange(512, dtype=np.int64)[None, :]
    yy = np.arange(512, dtype=np.int64)[:, None]
    gated = coverage_mask(xx, yy, 6, coverage)

    assert low < gated.mean() < high


def test_coverage_mask_is_exact_at_both_ends():
    """`uniform` is half-open, so 100 gates nothing out and 0 gates
    everything. Revert: use `<=` in the gate and coverage 0 lets a pixel
    through wherever the hash happens to be exactly 0."""
    xx = np.arange(256, dtype=np.int64)[None, :]
    yy = np.arange(256, dtype=np.int64)[:, None]

    assert coverage_mask(xx, yy, 6, 100).all()
    assert not coverage_mask(xx, yy, 6, 0).any()


def test_a_different_seed_decorrelates_the_gaussian():
    """Revert: drop `seed` from the hash mix."""
    xx = np.arange(400, dtype=np.int64)[None, :]
    yy = np.arange(400, dtype=np.int64)[:, None]
    first = gauss_grid(xx, yy, 1, ST_PIXEL | 0x00).ravel()
    second = gauss_grid(xx, yy, 2, ST_PIXEL | 0x00).ravel()

    assert abs(float(np.corrcoef(first, second)[0, 1])) < 0.01


def test_the_three_pixel_channel_streams_are_independent_of_each_other():
    """The saturation blend is only meaningful if the per-channel draws do
    not correlate. Revert: use one stream for all three channels."""
    xx = np.arange(400, dtype=np.int64)[None, :]
    yy = np.arange(400, dtype=np.int64)[:, None]
    draws = [gauss_grid(xx, yy, 3, ST_PIXEL | (c << 4)).ravel() for c in range(3)]

    for first in range(3):
        for second in range(first + 1, 3):
            correlation = float(np.corrcoef(draws[first], draws[second])[0, 1])
            assert abs(correlation) < 0.01


def test_the_coverage_gate_is_independent_of_the_grain_it_gates():
    """Revert: hash coverage on `ST_PIXEL | 0` inside `coverage_mask` instead
    of on its own stream, which correlates *which* pixels are perturbed with
    *how hard* they are pushed and shows up as visible structure.

    Driven through `coverage_mask` itself, not through `hash32_grid` with
    `ST_COVERAGE` passed in by the test: comparing two streams the test names
    only proves the two streams differ, which is true however the function
    under test picks one.
    """
    xx = np.arange(400, dtype=np.int64)[None, :]
    yy = np.arange(400, dtype=np.int64)[:, None]
    gated = coverage_mask(xx, yy, 4, 50).ravel()
    grain = gauss_grid(xx, yy, 4, ST_PIXEL | 0x00).ravel()

    assert abs(float(np.corrcoef(gated.astype(np.float64), grain)[0, 1])) < 0.01
    # And the grain's own distribution must not shift between the two sides.
    assert grain[gated].mean() == pytest.approx(grain[~gated].mean(), abs=0.02)


def test_clamp_round_clamps_after_rounding_never_in_byte_arithmetic():
    """Revert: cast to uint8 before clamping, and 280 wraps to 24."""
    values = np.array([-30.0, -0.4, 0.5, 1.5, 127.5, 254.6, 280.0], dtype=np.float64)
    result = clamp_round(values)

    # Half to even: 0.5 -> 0, 1.5 -> 2, 127.5 -> 128.
    np.testing.assert_array_equal(result, np.array([0, 0, 0, 2, 128, 255, 255], dtype=np.uint8))
    assert result.dtype == np.uint8


# --- the weighted pick --------------------------------------------------------


def test_the_scatter_stream_is_pinned():
    assert ST_SCATTER == 2 << 8


def test_the_clouds_streams_follow_scatter_in_append_only_order():
    assert (ST_CELL_X, ST_CELL_Y, ST_OCTAVE_OFFSET) == (3 << 8, 4 << 8, 5 << 8)


def test_weighted_pick_is_a_pure_function_of_coordinates():
    xx = np.arange(40, 90, dtype=np.int64)[None, :]
    yy = np.arange(-20, 30, dtype=np.int64)[:, None]
    whole = weighted_pick(xx, yy, 9, (1, 2, 3))
    part = weighted_pick(xx[:, 10:20], yy[5:15], 9, (1, 2, 3))
    np.testing.assert_array_equal(part, whole[5:15, 10:20])


def test_weighted_pick_follows_the_weights():
    xx = np.arange(512, dtype=np.int64)[None, :]
    yy = np.arange(512, dtype=np.int64)[:, None]
    picks = weighted_pick(xx, yy, 4, (1, 3))
    assert abs(picks.mean() - 0.75) < 0.01


def test_weighted_pick_never_runs_past_the_end(monkeypatch):
    """Weights whose float-normalised sum rounds below 1, at hashes up to
    2**32 - 1: an integer cumulative sum keeps every pick in range."""
    import daubed.core.noise as noise

    weights = (1,) * 10 + (3,)
    extremes = np.array(
        [[0, 1, 2**31, 2**32 - 2, 2**32 - 1]], dtype=np.uint64
    )
    monkeypatch.setattr(noise, "hash32_grid", lambda *_args: extremes)
    picks = noise.weighted_pick(0, 0, 0, weights)
    assert picks.max() == len(weights) - 1
    assert picks.min() == 0


def test_weighted_pick_never_picks_a_zero_weight():
    xx = np.arange(256, dtype=np.int64)[None, :]
    yy = np.arange(256, dtype=np.int64)[:, None]
    assert 1 not in set(np.unique(weighted_pick(xx, yy, 2, (1, 0, 1))))
