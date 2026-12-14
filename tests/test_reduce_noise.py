"""Reduce Noise's numerical contract and operation seam, without registry setup."""

from math import exp, modf

import numpy as np
import pytest

from daubed import preset_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.ops import reduce_noise
from daubed.ops.kernel import EdgeBehaviour, read_window, tiled, unplaced
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from daubed.ops.reduce_noise import (
    ReduceNoiseOperation,
    grid_phase,
    reduce_noise_kernel,
    reduce_noise_placed_kernel,
)
from tests.ops_fixtures import adversarial_palette

# ---------------------------------------------------------------- reference


def _ycc(r, g, b):
    return (
        0.299 * r + 0.587 * g + 0.114 * b,
        128 - 0.168736 * r - 0.331264 * g + 0.5 * b,
        128 + 0.5 * r - 0.418688 * g - 0.081312 * b,
    )


def _rgb(y, cb, cr):
    cb, cr = cb - 128, cr - 128
    return y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb


def _round(value):
    fraction, whole = modf(value)
    whole += fraction >= 0.5
    whole -= fraction < -0.5
    return int(min(255, max(0, whole)))


def _deblock_reference(planes, alpha, phase):
    """Scalar deblock over a whole canvas at the origin: columns, then rows."""
    height, width = alpha.shape

    def one_axis(get, put, real, length, count, boundary_phase):
        for b in range(boundary_phase, length, 8):
            if b < 3 or b + 2 >= length:
                continue
            for line in range(count):
                if not all(real(line, b + k) for k in range(-3, 3)):
                    continue
                for plane in planes:
                    p2, p1, p0, q0, q1, q2 = (get(plane, line, b + k) for k in range(-3, 3))
                    if abs(p0 - q0) > 20:
                        continue
                    if any(abs(u - v) > 4 for u, v in ((p2, p1), (p1, p0), (q0, q1), (q1, q2))):
                        continue
                    for k in range(1, 5):
                        put(plane, line, b - 3 + k, p2 + (q2 - p2) * (k / 5))

    phase_x, phase_y = phase
    if phase_x is not None:
        one_axis(
            lambda p, row, col: p[row][col],
            lambda p, row, col, v: p[row].__setitem__(col, v),
            lambda row, col: alpha[row, col] == 255,
            width, height, phase_x,
        )
    if phase_y is not None:
        one_axis(
            lambda p, col, row: p[row][col],
            lambda p, col, row, v: p[row].__setitem__(col, v),
            lambda col, row: alpha[row, col] == 255,
            height, width, phase_y,
        )


def _reference(pixels, radius=3, strength=40, colour_noise=50, phase=None):
    """Independent per-pixel oracle in Python floats, summing in the kernel's order."""
    height, width = pixels.shape[:2]
    result = pixels.copy()
    hy, hc = 0.3 * strength, 0.2 * colour_noise
    if not (hy or hc or phase):
        return result
    planes = [[[0.0] * width for _ in range(height)] for _ in range(3)]
    alpha = pixels[:, :, 3]
    a = [[int(alpha[y, x]) / 255 for x in range(width)] for y in range(height)]
    for y, x in np.ndindex(height, width):
        values = _ycc(*(float(v) for v in pixels[y, x, :3]))
        for plane, value in zip(planes, values):
            plane[y][x] = value
    if phase:
        _deblock_reference(planes, alpha, phase)
    Y, CB, CR = planes

    def at(plane, y, x):
        return plane[min(height - 1, max(0, y))][min(width - 1, max(0, x))]

    def premul(y, x):
        alpha_s = at(a, y, x)
        return alpha_s * at(Y, y, x), alpha_s * (at(CB, y, x) - 128), alpha_s * (at(CR, y, x) - 128)

    def box(fn):
        rows = []
        for i in (-1, 0, 1):
            rows.append(fn(i, -1) + fn(i, 0) + fn(i, 1))
        return (rows[0] + rows[1] + rows[2]) / 9

    out = [[row[:] for row in plane] for plane in planes]
    for y, x in np.ndindex(height, width):
        if not alpha[y, x]:
            continue
        num_y = den_y = max_y = 0.0
        num_cb = num_cr = den_c = max_c = 0.0
        # The kernel's summation order: each (o, -o) pair, o row-major over one half.
        half = [
            (dy, dx)
            for dy in range(radius + 1)
            for dx in range(-radius, radius + 1)
            if dy > 0 or dx > 0
        ]
        for dy, dx in (pair for o in half for pair in (o, (-o[0], -o[1]))):

            def term(i, j, part):
                c = premul(y + i, x + j)
                s = premul(y + i + dy, x + j + dx)
                return part(c, s)

            a_s = at(a, y + dy, x + dx)
            if hy:
                d = box(lambda i, j: term(i, j, lambda c, s: (c[0] - s[0]) * (c[0] - s[0])))
                w = exp(-(d / (hy * hy)))
                max_y = max(max_y, w)
                w *= a_s
                den_y += w
                num_y += w * at(Y, y + dy, x + dx)
            if hc:
                d = box(
                    lambda i, j: term(
                        i,
                        j,
                        lambda c, s: (
                            ((c[1] - s[1]) * (c[1] - s[1]) + (c[2] - s[2]) * (c[2] - s[2])) * 0.5
                        ),
                    )
                )
                w = exp(-(d / (hc * hc)))
                max_c = max(max_c, w)
                w *= a_s
                den_c += w
                num_cb += w * at(CB, y + dy, x + dx)
                num_cr += w * at(CR, y + dy, x + dx)
        a_c = a[y][x]
        if hy:
            w = max_y * a_c
            den_y += w
            num_y += w * Y[y][x]
            out[0][y][x] = num_y / den_y if den_y > 0 else Y[y][x]
        if hc:
            w = max_c * a_c
            den_c += w
            num_cb += w * CB[y][x]
            num_cr += w * CR[y][x]
            if den_c > 0:
                out[1][y][x] = num_cb / den_c
                out[2][y][x] = num_cr / den_c
        rgb = _rgb(out[0][y][x], out[1][y][x], out[2][y][x])
        result[y, x, :3] = [_round(v) for v in rgb]
    return result


# ---------------------------------------------------------------- fixtures


def _grain(height, width, seed=523, spread=9):
    rng = np.random.default_rng(seed)
    rgb = np.array([122, 141, 162]) + rng.integers(-spread, spread + 1, (height, width, 3))
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = rng.choice([0, 1, 88, 160, 255, 255], (height, width))
    return rgba


def _opaque(rgb):
    rgba = np.empty(rgb.shape[:2] + (4,), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(np.rint(rgb), 0, 255)
    rgba[:, :, 3] = 255
    return rgba


def _blocky(height, width, phase=(3, 5), step=10, seed=7):
    """Block-constant grey with 8x8 blocks whose boundaries sit at `phase`."""
    rng = np.random.default_rng(seed)
    px, py = phase
    bx = (np.arange(width) - px) // 8
    by = (np.arange(height) - py) // 8
    levels = 100 + step * rng.integers(-1, 2, (by.max() - by.min() + 1, bx.max() - bx.min() + 1))
    grey = levels[(by - by.min())[:, None], (bx - bx.min())[None, :]].astype(float)
    return _opaque(np.repeat(grey[:, :, None], 3, axis=2))


SETTINGS = [
    dict(radius=1, strength=40, colour_noise=50),
    dict(radius=2, strength=100, colour_noise=0),
    dict(radius=1, strength=0, colour_noise=100),
    dict(radius=3, strength=15, colour_noise=20),
]


# ---------------------------------------------------------------- kernel contract


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (8, 1), (7, 13)])
@pytest.mark.parametrize(
    "settings", SETTINGS, ids=lambda s: "r{radius}s{strength}c{colour_noise}".format(**s)
)
def test_kernel_matches_scalar_reference(shape, settings):
    pixels = _grain(*shape)[:, ::-1]
    original = pixels.copy()
    pixels.setflags(write=False)
    actual = reduce_noise_kernel(**settings)(pixels)
    np.testing.assert_array_equal(actual, _reference(original, **settings))
    np.testing.assert_array_equal(pixels, original)
    np.testing.assert_array_equal(actual[:, :, 3], original[:, :, 3])
    hidden = original[:, :, 3] == 0
    np.testing.assert_array_equal(actual[hidden], original[hidden])


def test_deblocking_kernel_matches_scalar_reference():
    rng = np.random.default_rng(31)
    pixels = _blocky(21, 27)
    pixels[:, :, :3] = np.clip(
        pixels[:, :, :3].astype(int) + rng.integers(-2, 3, (21, 27, 3)), 0, 255
    )
    pixels[4, 9:12, 3] = 200  # partial alpha beside a boundary blocks it there
    pixels[15:17, 20, :3] = (10, 200, 30)  # a real edge, not ramped
    canvas = Rect(0, 0, 27, 21)
    for settings in (SETTINGS[0], dict(radius=1, strength=0, colour_noise=0)):
        kernel = reduce_noise_placed_kernel(**settings, canvas=canvas, phase=(3, 5))
        expected = _reference(pixels, **settings, phase=(3, 5))
        np.testing.assert_array_equal(kernel(pixels, canvas), expected)


def test_uniform_layer_is_a_byte_exact_no_op_at_every_setting():
    pixels = _opaque(np.full((9, 10, 3), (201, 103, 55)))
    pixels[2:4, 3:6, 3] = 90
    for settings in SETTINGS + [dict(radius=5, strength=100, colour_noise=100)]:
        np.testing.assert_array_equal(reduce_noise_kernel(**settings)(pixels), pixels)
    kernel = reduce_noise_placed_kernel(1, 100, 100, canvas=Rect(0, 0, 10, 9), phase=(0, 0))
    np.testing.assert_array_equal(kernel(pixels, Rect(0, 0, 10, 9)), pixels)


@pytest.mark.parametrize("tile", [1, 4, 7])
def test_kernel_is_byte_exact_across_tiles_and_workers(tile):
    pixels = _grain(9, 11)
    settings = dict(radius=2, strength=60, colour_noise=40)
    expected = _reference(pixels, **settings)
    halo = settings["radius"] + 1
    kernel = reduce_noise_kernel(**settings)
    for workers in (1, 2):
        run = tiled(
            unplaced(kernel), radius=halo, edge=EdgeBehaviour.CLAMP, tile=tile, workers=workers
        )
        np.testing.assert_array_equal(run(pixels, Rect(19, -7, 11, 9)), expected)


@pytest.mark.parametrize("tile", [1, 3, 8])
def test_deblocking_kernel_is_byte_exact_across_tiles(tile):
    pixels = _blocky(26, 30)
    pixels[:, :, :3] = np.clip(
        pixels[:, :, :3].astype(int) + np.random.default_rng(4).integers(-2, 3, (26, 30, 3)), 0, 255
    )
    canvas = Rect(0, 0, 30, 26)
    kernel = reduce_noise_placed_kernel(1, 30, 30, canvas=canvas, phase=(3, 5))
    expected = kernel(pixels, canvas)
    run = tiled(kernel, radius=1 + 5, edge=EdgeBehaviour.CLAMP, tile=tile, workers=2)
    np.testing.assert_array_equal(run(pixels, canvas), expected)


# ---------------------------------------------------------------- discriminating controls


def test_patch_weighting_keeps_a_luma_step():
    rng = np.random.default_rng(80)
    height, width, split = 24, 24, 12
    clean = np.where(np.arange(width) < split, 90.0, 170.0)[None, :].repeat(height, 0)
    noisy = clean + rng.normal(0, 8, clean.shape)
    pixels = _opaque(np.repeat(noisy[:, :, None], 3, axis=2))
    actual = reduce_noise_kernel(3, 40, 0)(pixels)[:, :, 0].astype(float)
    before = pixels[:, :, 0].astype(float)
    for cols, level in ((np.s_[:split], 90), (np.s_[split:], 170)):
        assert actual[:, cols].var() < before[:, cols].var() / 2
    # Each edge-adjacent column keeps its mean. Measured against the noisy input's
    # column, since 24 samples of sigma-8 grain already sit up to 4 off the clean level.
    for col in (split - 1, split):
        assert abs(actual[:, col].mean() - before[:, col].mean()) <= 2


def test_hidden_rgb_never_moves_an_output():
    pixels = _grain(10, 12, seed=91)
    other = pixels.copy()
    hidden = pixels[:, :, 3] == 0
    assert hidden.sum() > 5
    other[hidden, :3] = np.random.default_rng(3).integers(0, 256, (hidden.sum(), 3))
    for settings in SETTINGS:
        kernel = reduce_noise_kernel(**settings)
        np.testing.assert_array_equal(kernel(pixels)[~hidden], kernel(other)[~hidden])


def test_luma_and_chroma_are_filtered_separately():
    rng = np.random.default_rng(12)
    grey = 128 + rng.integers(-20, 21, (12, 13))
    pixels = _opaque(np.repeat(grey[:, :, None], 3, axis=2))
    np.testing.assert_array_equal(reduce_noise_kernel(2, 0, 100)(pixels), pixels)

    y = np.full((12, 13), 120.0)
    cb = 128 + rng.normal(0, 10, y.shape)
    cr = 128 + rng.normal(0, 10, y.shape)
    pixels = _opaque(np.stack(reduce_noise.to_rgb(y, cb, cr), axis=-1))
    actual = reduce_noise_kernel(2, 100, 0)(pixels)
    _, cb_in, cr_in = reduce_noise.to_ycc(pixels)
    _, cb_out, cr_out = reduce_noise.to_ycc(actual)
    assert np.abs(cb_out - cb_in).max() <= 1 and np.abs(cr_out - cr_in).max() <= 1


def _isolated(amplitude, noise_sigma, seed=5):
    rng = np.random.default_rng(seed)
    grey = 100 + rng.normal(0, noise_sigma, (15, 15)) if noise_sigma else np.full((15, 15), 100.0)
    grey[7, 7] = 100 + amplitude
    return _opaque(np.repeat(grey[:, :, None], 3, axis=2))


def test_centre_takes_the_largest_neighbour_weight():
    strength = 40
    amplitude = 4 * 0.3 * strength
    pixels = _isolated(amplitude, 0)
    remaining = int(reduce_noise_kernel(1, strength, 0)(pixels)[7, 7, 0]) - 100
    # Max rule: each neighbour patch differs at two cells, about A/9 remains;
    # weight 1 for the centre would leave about 0.8A.
    assert remaining <= 0.2 * amplitude
    np.testing.assert_array_equal(
        reduce_noise_kernel(1, strength, 0)(pixels)[7, 7, 0],
        _reference(pixels, 1, strength, 0, 0)[7, 7, 0],
    )


def test_grid_phase_detection():
    assert grid_phase(_blocky(40, 48, phase=(3, 5))) == (3, 5)
    assert grid_phase(_blocky(40, 48, phase=(0, 7))) == (0, 7)
    ramp = np.add.outer(np.arange(40) * 2.0, np.arange(48) * 2.0)
    assert grid_phase(_opaque(np.repeat(ramp[:, :, None], 3, axis=2))) == (None, None)
    assert grid_phase(_blocky(15, 48)) == (3, None)
    # Two-pixel stripes step at every even column; only smooth steps vote.
    stripes = np.where((np.arange(48) // 2) % 2, 110.0, 200.0)[None, :].repeat(40, 0)
    assert grid_phase(_opaque(np.repeat(stripes[:, :, None], 3, axis=2))) == (None, None)
    # One soft edge in a flat image wins its column on mean step alone.
    edge = np.where(np.arange(64) < 37, 100.0, 110.0)[None, :].repeat(64, 0)
    assert grid_phase(_opaque(np.repeat(edge[:, :, None], 3, axis=2))) == (None, None)
    hidden = _blocky(40, 48)
    hidden[:, :, 3] = 0
    assert grid_phase(hidden) == (None, None)


def test_grid_phase_reads_across_its_row_bands(monkeypatch):
    monkeypatch.setattr(reduce_noise, "_PHASE_ROWS", 3)
    assert grid_phase(_blocky(40, 48, phase=(6, 2))) == (6, 2)


def test_deblock_ramps_small_steps_and_keeps_edges():
    pixels = _blocky(24, 24, phase=(3, 5))
    canvas = Rect(0, 0, 24, 24)
    phase = grid_phase(pixels)
    assert phase == (3, 5)
    out = reduce_noise_placed_kernel(1, 0, 0, canvas=canvas, phase=phase)(pixels, canvas)
    row = out[12, :, 0].astype(int)
    before = pixels[12, :, 0].astype(int)
    for b in (11, 19):
        if before[b - 1] != before[b]:
            assert np.all(np.abs(np.diff(row[b - 3 : b + 3])) < abs(before[b] - before[b - 1]))
    assert not np.array_equal(out, pixels)

    edge = pixels.copy()
    edge[:, 11:, :3] = np.clip(edge[:, 11:, :3].astype(int) + 60, 0, 255)
    out = reduce_noise_placed_kernel(1, 0, 0, canvas=canvas, phase=(3, None))(edge, canvas)
    np.testing.assert_array_equal(out[:, 8:14], edge[:, 8:14])


def test_deblock_reads_only_real_canvas_pixels():
    # A small step at x = 2, whose p2 at x = -1 exists only as clamp padding.
    grey = np.where(np.arange(16) < 2, 100.0, 104.0)[None, :].repeat(16, 0)
    pixels = _opaque(np.repeat(grey[:, :, None], 3, axis=2))
    canvas = Rect(0, 0, 16, 16)
    rect = Rect(-3, 0, 19, 16)
    window = read_window(pixels, rect, EdgeBehaviour.CLAMP)
    out = reduce_noise_placed_kernel(1, 0, 0, canvas=canvas, phase=(2, None))(window, rect)
    np.testing.assert_array_equal(out, window)
    # The same step one pixel in has all six pixels real, and is ramped.
    out = reduce_noise_placed_kernel(1, 0, 0, canvas=Rect(-1, 0, 17, 16), phase=(2, None))(
        window, rect
    )
    assert not np.array_equal(out[:, 3:7], window[:, 3:7])


# ---------------------------------------------------------------- operation seam


def _document(pixels):
    h, w = pixels.shape[:2]
    return Document(
        size=Size(w, h),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.full_like(pixels, 245)), Layer(pixels=pixels.copy())],
        active_index=1,
    )


@pytest.mark.parametrize("jpeg", [False, True], ids=["nlm", "jpeg"])
@pytest.mark.parametrize("feathered", [False, True], ids=["hard", "feathered"])
def test_preview_and_apply_use_selection_only_for_writes(feathered, jpeg, monkeypatch):
    monkeypatch.setattr(reduce_noise, "_TILE", 4)
    pixels = _blocky(20, 25, phase=(3, 5)) if jpeg else _grain(12, 17)
    if jpeg:
        noise = np.random.default_rng(2).integers(-2, 3, pixels[:, :, :3].shape)
        pixels[:, :, :3] = np.clip(pixels[:, :, :3].astype(int) + noise, 0, 255)
    document = _document(pixels)
    height, width = pixels.shape[:2]
    bounds = Rect(3, 0, width - 7, height - 3)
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
    operation = ReduceNoiseOperation()
    values = {"radius": 2, "strength": 50, "colour_noise": 60, "jpeg": jpeg}
    phase = grid_phase(pixels) if jpeg else None
    if jpeg:
        assert phase == (3, 5)
    unmasked = _reference(pixels, 2, 50, 60, phase=phase)
    mixed = (
        pixels.astype(np.int32) * (255 - coverage[:, :, None])
        + unmasked.astype(np.int32) * coverage[:, :, None] + 127
    ) // 255
    expected = mixed.astype(np.uint8)
    assert np.any(pixels != expected)
    render = operation.preview_window(values, document)
    rects = [document.rect, Rect(0, 0, 7, 6), Rect(3, 4, 9, 4), Rect(width - 2, height - 2, 2, 2)]
    if jpeg:
        rects.append(Rect(7, 9, 5, 5))  # an edge 4 px from the x = 3 + 8 grid line
    previews = [render(rect) for rect in rects]
    assert document.history.undo_items() == before_history
    assert document.active_layer.revision == before_revision

    assert operation.apply(document, values, NULL_PROGRESS)
    np.testing.assert_array_equal(document.active_layer.pixels, expected)
    for rect, preview in zip(rects, previews):
        np.testing.assert_array_equal(preview, document.active_layer.pixels[rect.slices()])
    assert len(document.history.undo_items()) == len(before_history) + 1
    assert document.history.undo_description == "Reduce Noise"
    document.history.undo(document)
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)
    document.history.redo(document)
    np.testing.assert_array_equal(document.active_layer.pixels, expected)


def test_jpeg_halo_covers_the_deblock_reach(monkeypatch):
    # One-pixel tiles put a window edge beside every grid line.
    monkeypatch.setattr(reduce_noise, "_TILE", 1)
    pixels = _blocky(26, 30)
    noise = np.random.default_rng(4).integers(-2, 3, pixels[:, :, :3].shape)
    pixels[:, :, :3] = np.clip(pixels[:, :, :3].astype(int) + noise, 0, 255)
    document = _document(pixels)
    values = {"radius": 1, "strength": 8, "colour_noise": 8, "jpeg": True}
    expected = _reference(pixels, 1, 8, 8, phase=(3, 5))
    render = ReduceNoiseOperation().preview_window(values, document)
    np.testing.assert_array_equal(render(document.rect), expected)
    np.testing.assert_array_equal(render(Rect(7, 9, 5, 5)), expected[9:14, 7:12])


def test_cancel_after_a_changing_tile_preserves_history_and_redo(monkeypatch):
    monkeypatch.setattr(reduce_noise, "_TILE", 4)
    pixels = _grain(7, 11)
    document = _document(pixels)
    commands.set_layer_field(document, 1, "name", "rename for redo")
    document.history.undo(document)
    before, redo = document.history.undo_items(), document.history.redo_items()
    revision = document.active_layer.revision
    operation = ReduceNoiseOperation()
    assert not np.array_equal(operation.preview_window({}, document)(document.rect), pixels)
    progress = CancelAfter(2)
    with pytest.raises(Cancelled):
        operation.apply(document, {}, progress)
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)
    assert document.active_layer.revision == revision
    assert document.history.undo_items() == before
    assert document.history.redo_items() == redo


@pytest.mark.parametrize(
    "pixels", [_grain(6, 9), _opaque(np.random.default_rng(1).integers(0, 256, (20, 20, 3)))]
)
def test_all_zero_is_a_no_op_with_no_history(pixels):
    document = _document(pixels)
    operation = ReduceNoiseOperation()
    for values in (
        {"strength": 0, "colour_noise": 0},
        {"strength": 0, "colour_noise": 0, "jpeg": True},
    ):
        revision = document.active_layer.revision
        assert not operation.apply(document, values, NULL_PROGRESS)
        assert not document.history.undo_items()
        assert document.active_layer.revision == revision
        np.testing.assert_array_equal(document.active_layer.pixels, pixels)
        np.testing.assert_array_equal(
            operation.preview_window(values, document)(document.rect), pixels
        )


def test_refuses_indexed_even_on_direct_calls():
    palette = adversarial_palette()
    pixels = np.arange(8, dtype=np.uint8).reshape(2, 4)
    document = Document(
        size=Size(4, 2),
        kind=PixelKind.INDEX8,
        palette=palette,
        layers=[Layer(pixels=pixels.copy())],
    )
    operation = ReduceNoiseOperation()
    availability = operation.availability(document)
    assert not availability.enabled
    assert "Convert to Truecolour" in availability.reason and "Despeckle" in availability.reason
    assert not operation.apply(document, {}, NULL_PROGRESS)
    assert operation.preview_window({}, document) is None
    assert not document.history.undo_items()
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)


@pytest.mark.parametrize("name,value", [("locked", True), ("visible", False)])
def test_uses_the_normal_active_layer_guard(name, value):
    document = _document(_grain(5, 7))
    operation = ReduceNoiseOperation()
    commands.set_layer_field(document, 0, name, value)
    assert operation.can_run(document).enabled
    commands.set_layer_field(document, 1, name, value)
    assert not operation.can_run(document).enabled


def test_schema_and_direct_value_normalization():
    operation = ReduceNoiseOperation()
    assert (operation.name, operation.title, operation.menu, operation.category) == (
        "reduce_noise", "Reduce Noise...", "effects", "Noise"
    )
    assert operation.presets and operation.long_running and operation.per_layer
    assert not operation.pointwise_window
    names = [option.name for option in operation.options_schema()]
    assert names == ["strength", "colour_noise", "radius", "jpeg"]
    assert all(option.tip for option in operation.options_schema())
    pixels = _grain(6, 9)
    document = _document(pixels)
    expected = _reference(pixels, 5, 100, 100)
    values = {"radius": 80, "strength": 500, "colour_noise": 101}
    np.testing.assert_array_equal(
        operation.preview_window(values, document)(document.rect), expected
    )
    assert operation.apply(document, values, NULL_PROGRESS)
    np.testing.assert_array_equal(document.active_layer.pixels, expected)


def test_groups_edits_over_selected_layers():
    top = _grain(7, 11)
    bottom = np.roll(top, 1, axis=1)
    document = _document(top)
    document.layers[0].pixels[...] = bottom
    values = {"radius": 1, "strength": 40, "colour_noise": 50}
    outcome = apply_over_layers(
        ReduceNoiseOperation(), document, [0, 1], values,
        describe=lambda count: f"Reduce Noise ({count} layers)",
    )
    assert outcome.changed == 2
    assert len(document.history.undo_items()) == 1
    for layer, original in zip(document.layers, (bottom, top)):
        np.testing.assert_array_equal(layer.pixels, _reference(original, **values))
    document.history.undo(document)
    for layer, original in zip(document.layers, (bottom, top)):
        np.testing.assert_array_equal(layer.pixels, original)


def test_each_layer_gets_its_own_grid_phase():
    top, bottom = _blocky(24, 24, phase=(3, 5)), _blocky(24, 24, phase=(6, 1), seed=9)
    document = _document(top)
    document.layers[0].pixels[...] = bottom
    values = {"radius": 1, "strength": 0, "colour_noise": 0, "jpeg": True}
    apply_over_layers(ReduceNoiseOperation(), document, [0, 1], values, describe=lambda c: "x")
    for layer, original, phase in zip(document.layers, (bottom, top), ((6, 1), (3, 5))):
        np.testing.assert_array_equal(layer.pixels, _reference(original, 1, 0, 0, phase=phase))


def test_preset_schema_round_trip_and_macro_replay(tmp_path):
    operations = {"reduce_noise": ReduceNoiseOperation}
    values = {"strength": 55, "colour_noise": 70, "radius": 2, "jpeg": True}
    preset_store.save("Photo grain", "reduce_noise", values, tmp_path, operations)
    presets, failures = preset_store.load_all(tmp_path, "reduce_noise", operations)
    assert not failures
    assert [(preset.name, preset.values) for preset in presets] == [("Photo grain", values)]
    pixels = _grain(8, 11)
    document = _document(pixels)
    macro = Macro("rn", "Reduce", (MacroStep("reduce_noise", presets[0].values),))
    loaded = Macro.from_json_ready(macro.to_json_ready(), macro.name)
    outcome = replay(loaded, document, operations)
    assert outcome.completed and outcome.applied == 1
    expected = _reference(pixels, 2, 55, 70, phase=grid_phase(pixels))
    np.testing.assert_array_equal(document.active_layer.pixels, expected)


def test_grid_phase_is_remembered_per_layer_revision(monkeypatch):
    calls = []
    monkeypatch.setattr(
        reduce_noise, "grid_phase", lambda pixels: calls.append(1) or grid_phase(pixels)
    )
    layer = Layer(pixels=_blocky(24, 24, phase=(3, 5)))
    assert reduce_noise._layer_phase(layer) == (3, 5)
    # A content clone (the Effect Brush's frozen copy) keeps uid and revision.
    assert reduce_noise._layer_phase(layer.clone_content()) == (3, 5)
    assert len(calls) == 1
    layer.pixels[...] = _blocky(24, 24, phase=(6, 1))
    layer.touch()
    assert reduce_noise._layer_phase(layer) == (6, 1)
    assert len(calls) == 2
