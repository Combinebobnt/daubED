"""Add Noise Cells, pinned to `Advanced Noise.cs` (CC0-1.0) and document seams.

The scalar oracle uses the shared scalar hash primitive, but no production
streams, geometry, mixing, gate, or rounding helper. The reference bytes from
the plugin also pin the oracle itself without needing Paint.NET.
"""

import math

import numpy as np
import pytest

from daubed.core import noise_cells
from daubed.core.geometry import Rect
from daubed.core.noise import hash32
from daubed.core.noise_cells import CellNoise
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS
from daubed.core.selection import Selection
from daubed.ops.kernel import EdgeBehaviour, kernel_preview, tiled
from daubed.ops.noise import AddNoiseOperation, _kernel_for
from daubed.ops.over_layers import apply_over_layers, layers_refusal
from tests.ops_fixtures import adversarial_palette, indexed_doc, multi_layer_rgba_doc, rgba_doc


def _u(x, y, seed, stream):
    return hash32(x, y, seed, stream) / 4294967296.0


def _gauss(x, y, seed, stream):
    u0, u1, u2, u3 = (_u(x, y, seed, stream + lane) for lane in range(4))
    return (u0 + u1 + u2 + u3 - 2.0) * 1.7320508075688772


def _scalar_claim(x, y, p, ring=1):
    """Winner and two lowest *claimant* scores, from a stable ordered list."""
    a = max(2, min(64, p.get("cell_min", 6)))
    b = max(2, min(64, p.get("cell_max", 12)))
    min_radius, spacing = min(a, b) / 2, max(a, b) / 2
    mode = p.get("cell_mode", "off")
    sx = math.sqrt(p.get("cell_stretch", 100) / 100) if mode == "stretched" else 1.0
    cx, cy = (x + 0.5) / sx, (y + 0.5) / (1.0 / sx)
    home_x, home_y = math.floor(cx / spacing), math.floor(cy / spacing)
    seed = p["seed"]
    claimants = []
    for j in range(home_y - ring, home_y + ring + 1):
        for i in range(home_x - ring, home_x + ring + 1):
            dx = cx - (i + _u(i, j, seed, 0x200)) * spacing
            dy = cy - (j + _u(i, j, seed, 0x201)) * spacing
            radius = min_radius + (spacing - min_radius) * _u(i, j, seed, 0x300)
            distance = max(abs(dx), abs(dy)) if mode == "blocks" else math.sqrt(dx * dx + dy * dy)
            score = distance / radius
            if score <= 1:
                claimants.append((score, (i, j)))
    claimants.sort(key=lambda claim: claim[0])  # a tie keeps the row-major first site
    if not claimants:
        return None, 1e30, 1e30
    best, winner = claimants[0]
    return winner, best, claimants[1][0] if len(claimants) > 1 else 1e30


def _scalar_grain(x, y, p, channels):
    seed = p["seed"]
    pixel = [_gauss(x, y, seed, 0x100 + 16 * c) for c in range(channels)]
    amount = p.get("cell_amount", 100) / 100
    if p.get("cell_mode", "off") == "off" or amount == 0:
        return pixel
    winner, q1, q2 = _scalar_claim(x, y, p)
    if winner is None:
        return pixel
    softness = p.get("cell_softness", 30) / 100
    if softness > 0:
        edge = max(q1, 1 - (q2 - q1))
        t = max(0, min(1, (edge - (1 - softness)) / softness))
        amount *= 1 - t * t * (3 - 2 * t)
    v = p.get("cell_variation", 50) / 100
    a = amount * (1 - v)
    b = amount * v + (1 - amount)
    norm = math.sqrt(a * a + b * b)
    return [
        (a * _gauss(*winner, seed, 0x400 + 16 * c) + b * g) / norm
        for c, g in enumerate(pixel)
    ]


def _scalar_rgba(pixel, x, y, p, *, mask=255):
    """RGBA as in Paint.NET, including its divergent fractional mask behaviour."""
    if pixel[3] == 0 or _u(x, y, p["seed"], 0) >= p.get("coverage", 100) / 100:
        return tuple(pixel)
    r, g, b = _scalar_grain(x, y, p, 3)
    mean = (r + g + b) / 3
    sat = p.get("saturation", 0) / 100
    intensity = p.get("intensity", 16)
    scale = (0.16 * intensity * math.sqrt(intensity)) * (mask / 255)
    return (
        *(max(0, min(255, round(float(c) + (mean + (v - mean) * sat) * scale)))
          for c, v in zip(pixel[:3], (r, g, b))),
        pixel[3],
    )


def _render(document, values):
    return _kernel_for(document, values)(document.active_layer.pixels, document.rect)


@pytest.mark.parametrize("mode,intensity,wanted", [
    ("off", 16, [136, 131, 130, 131, 123]),
    ("blocks", 50, [169, 148, 143, 121, 112]),
    ("organic", 50, [175, 148, 143, 121, 104]),
])
def test_cell_noise_matches_the_plugin_goldens(mode, intensity, wanted):
    doc = rgba_doc(w=32, h=32)
    doc.active_layer.pixels[:] = (128, 128, 128, 255)
    values = dict(seed=0, cell_mode=mode, intensity=intensity)
    out = _render(doc, values)
    for (x, y), v in zip(((0, 0), (1, 0), (0, 1), (17, 5), (31, 31)), wanted):
        expected = (v, v, v, 255)
        assert _scalar_rgba((128, 128, 128, 255), x, y, values) == expected
        assert tuple(out[y, x]) == expected


@pytest.mark.parametrize("mode,stretch", [
    ("blocks", 100), ("organic", 100), ("stretched", 10), ("stretched", 400),
])
@pytest.mark.parametrize("seed", [9, 87654])
def test_active_rgba_matches_scalar_grain_with_clipping_and_alpha(mode, stretch, seed):
    doc = rgba_doc(w=21, h=17)
    src = doc.active_layer.pixels
    src[:, 0, 3] = 0
    src[:, 1, 3] = 117
    p = dict(seed=seed, intensity=96, saturation=173, coverage=67, cell_amount=73,
             cell_mode=mode, cell_min=15, cell_max=4, cell_variation=19, cell_stretch=stretch)
    expected = np.array([
        [_scalar_rgba(pixel, x, y, p) for x, pixel in enumerate(row)]
        for y, row in enumerate(src)
    ], dtype=np.uint8)
    out = _render(doc, p)
    assert np.any((out[:, :, :3] == 255) & (src[:, :, :3] != 255))
    assert np.any((out[:, :, :3] == 0) & (src[:, :, :3] != 0))
    assert np.any(out[:, 1, :3] != src[:, 1, :3])
    np.testing.assert_array_equal(out[:, 0], src[:, 0])
    np.testing.assert_array_equal(out, expected)


def test_overlapping_claims_soften_the_output_even_inside_the_rim():
    """Revert: set the fade metric to the best score only."""
    doc = rgba_doc(w=23, h=19)
    src = doc.active_layer.pixels
    src[:] = (128, 128, 128, 255)
    p = dict(seed=0, intensity=65, cell_mode="organic", cell_min=12,
             cell_variation=0, cell_softness=40)
    soft = _render(doc, p)
    hard = _render(doc, dict(p, cell_softness=0))
    overlap = []
    for y, x in np.ndindex(src.shape[:2]):
        _, q1, q2 = _scalar_claim(x, y, p)
        # Rim-only softening is inert here, at a real overlap near a bisector.
        if q1 < 0.60 and q2 - q1 < 0.25:
            overlap.append((y, x))
    assert len(overlap) >= 5
    rows, cols = zip(*overlap)
    expected = [_scalar_rgba(src[y, x], x, y, p) for y, x in overlap]
    assert np.any(hard[rows, cols] != expected)
    np.testing.assert_array_equal(soft[rows, cols], expected)


@pytest.mark.parametrize("mode,stretch", [
    ("blocks", 100), ("organic", 100), ("stretched", 10), ("stretched", 400),
])
@pytest.mark.parametrize("size", [(2, 2), (2, 64), (13, 13)])
def test_three_by_three_winners_and_runner_ups_match_a_wider_scan(mode, stretch, size):
    p = dict(seed=42, cell_mode=mode, cell_stretch=stretch, cell_min=size[0], cell_max=size[1])
    xs = np.arange(-9, 18, 2)
    ys = np.arange(-11, 23, 3)
    claims = CellNoise.from_values(p)._claims(xs, ys, p["seed"])
    for iy, y in enumerate(ys.tolist()):
        for ix, x in enumerate(xs.tolist()):
            q1, q2 = claims.best[iy, ix], claims.second[iy, ix]
            row, col = divmod(claims.winner[iy, ix], claims.cols.size)
            winner = (claims.cols[col], claims.rows[row]) if q1 <= 1 else None
            assert (winner, q1, q2) == _scalar_claim(x, y, p, ring=2)


def test_equal_scores_keep_the_first_site_and_the_second_claim(monkeypatch):
    def fixed_hash(i, j, seed, stream):
        # Two sites 1/2 unit away on the same row, a farther site on either side.
        pattern = 0.5 if stream == 0x201 else 0.0
        return np.full((j.size, i.size), pattern * 2**32, dtype=np.uint64)

    monkeypatch.setattr(noise_cells, "hash32_grid", fixed_hash)
    p = dict(cell_mode="organic", cell_min=2, cell_max=2)
    claims = CellNoise.from_values(p)._claims(np.array([0]), np.array([0]), 0)
    row, col = divmod(claims.winner.item(), claims.cols.size)
    assert (claims.cols[col], claims.rows[row]) == (0, 0)
    assert claims.best.item() == claims.second.item() == 0.5


def test_stretch_at_100_and_sorted_clamped_cell_ranges_preserve_output():
    doc = rgba_doc(w=32, h=25)
    p = dict(seed=28, intensity=70, cell_mode="organic", cell_min=2, cell_max=64)
    organic = _render(doc, p)
    assert np.any(organic != _render(doc, dict(p, cell_mode="off")))
    np.testing.assert_array_equal(organic, _render(doc, dict(p, cell_mode="stretched")))
    np.testing.assert_array_equal(organic, _render(doc, dict(p, cell_min=64, cell_max=2)))
    np.testing.assert_array_equal(organic, _render(doc, dict(p, cell_min=999, cell_max=-7)))


def test_unclaimed_pixels_have_plain_grain_and_claimed_neighbours_do_not():
    doc = rgba_doc(w=39, h=35)
    doc.active_layer.pixels[:] = (128, 128, 128, 255)
    p = dict(seed=0, intensity=65, cell_mode="organic", cell_min=2, cell_max=64)
    gaps = np.array([[_scalar_claim(x, y, p)[0] is None for x in range(doc.size.w)]
                     for y in range(doc.size.h)])
    plain = _render(doc, dict(p, cell_mode="off"))
    cells = _render(doc, p)
    assert gaps.sum() > 30
    assert np.any(plain[gaps] != doc.active_layer.pixels[gaps])
    assert np.any(cells[~gaps] != plain[~gaps])
    np.testing.assert_array_equal(cells[gaps], plain[gaps])


def test_off_and_zero_cell_amount_do_not_scan_sites(monkeypatch):
    def unexpected_sites(*args):
        pytest.fail("plain grain must not allocate cell sites")

    monkeypatch.setattr(CellNoise, "_claims", unexpected_sites)
    doc = rgba_doc(w=25, h=29)
    p = dict(seed=350, intensity=64, saturation=65, coverage=83)
    plain = _render(doc, p)
    assert np.any(plain != doc.active_layer.pixels)
    np.testing.assert_array_equal(
        plain, _render(doc, dict(p, cell_mode="stretched", cell_amount=0))
    )


@pytest.mark.parametrize("builder", [rgba_doc, indexed_doc])
@pytest.mark.parametrize("no_op", [dict(intensity=0), dict(coverage=0)])
def test_active_cells_at_zero_intensity_or_coverage_commit_nothing(builder, no_op):
    doc = builder(w=28, h=25)
    before = doc.active_layer.pixels.copy()
    revision = doc.active_layer.revision
    p = dict(dict(seed=5, intensity=100, cell_mode="organic"), **no_op)
    assert not AddNoiseOperation().apply(doc, p, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert not doc.history.can_undo and doc.active_layer.revision == revision


@pytest.mark.parametrize("tile", [7, 13, 18])
def test_active_noises_tiled_bytes_match_off_origin_rect(tile):
    """Revert: pass only tile-local coordinates into the cell site scan."""
    doc = rgba_doc(w=61, h=44)
    src = doc.active_layer.pixels
    rect = Rect(5, 9, 47, 31)
    p = dict(seed=77, intensity=74, cell_mode="organic", cell_min=5, cell_max=17)
    kernel = _kernel_for(doc, p)
    direct = kernel(src[rect.slices()], rect)
    plain = _kernel_for(doc, dict(p, cell_mode="off"))(src[rect.slices()], rect)
    assert np.any(direct != plain)
    chunks = tiled(kernel, radius=0, edge=EdgeBehaviour.CLAMP, tile=tile, workers=2)
    np.testing.assert_array_equal(chunks(src[rect.slices()], rect), direct)
    np.testing.assert_array_equal(direct, kernel(src, doc.rect)[rect.slices()])


def test_hard_selected_cell_commit_and_stepped_preview_match_scalar_bytes():
    doc = rgba_doc(w=39, h=36)
    src = doc.active_layer.pixels.copy()
    p = dict(seed=700, intensity=63, cell_mode="stretched", cell_stretch=10, coverage=84)
    selected = Rect(7, 5, 27, 26)
    yy, xx = np.indices((selected.h, selected.w))
    mask = (xx + yy) % 4 != 0
    doc.selection = Selection.from_mask(selected, mask)
    expected = src.copy()
    for y, x in zip(*np.nonzero(mask)):
        dx, dy = int(x) + selected.x, int(y) + selected.y
        expected[dy, dx] = _scalar_rgba(src[dy, dx], dx, dy, p)
    assert np.any(expected != src)
    op = AddNoiseOperation()
    render = op.preview_window(p, doc)
    viewport = Rect(3, 3, 34, 31)  # no selection edge is on the step-3 grid
    for step in (1, 3):
        cropped = expected[viewport.slices()][::step, ::step]
        assert np.any(cropped != src[viewport.slices()][::step, ::step])
        np.testing.assert_array_equal(render(viewport, step=step), cropped)
    np.testing.assert_array_equal(doc.active_layer.pixels, src)
    assert op.apply(doc, p, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_feathered_highlight_blends_the_clamped_highlight_not_the_raw_grain():
    doc = rgba_doc(w=41, h=1)
    src = doc.active_layer.pixels.copy()
    src[:] = (250, 250, 250, 255)
    doc.active_layer.pixels[:] = src
    p = dict(seed=7, intensity=85, cell_mode="organic", cell_variation=13)
    coverage = np.full((1, 41), 128, dtype=np.uint8)
    coverage[0, :3] = 0
    coverage[0, -3:] = 255
    doc.selection = Selection.from_coverage(doc.rect, coverage)
    hard = np.array([_scalar_rgba(px, x, 0, p) for x, px in enumerate(src[0])])
    expected = np.rint(250 + (hard[:, :3] - 250) * (coverage[0, :, None] / 255))
    pdn = np.array([_scalar_rgba(px, x, 0, p, mask=int(coverage[0, x]))
                    for x, px in enumerate(src[0])])
    clipped = (hard[:, 0] == 255) & (coverage[0] == 128)
    assert np.any(clipped & (expected[:, 0] == 253) & (pdn[:, 0] == 255))
    op = AddNoiseOperation()
    preview = op.preview_window(p, doc)(doc.rect)
    np.testing.assert_array_equal(preview[0, :, :3], expected)
    np.testing.assert_array_equal(preview[:, :, 3], src[:, :, 3])
    assert op.apply(doc, p, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, preview)


@pytest.mark.parametrize("endpoints,high", [((6, 2), 6), ((200, 2), 7)])
def test_short_indexed_run_clamps_and_keeps_duplicate_colours_and_transparency(endpoints, high):
    """Revert: bypass the result clamp, or skip clamping a requested endpoint to the palette."""
    original_palette = adversarial_palette().entries.copy()
    original_palette[2] = original_palette[5]
    assert original_palette[4, 3] == 0
    fixture = indexed_doc(Palette(original_palette.copy(), trns_length=6), w=45, h=40)
    src = fixture.active_layer.pixels.copy()
    p = dict(seed=29, intensity=100, cell_mode="stretched", cell_stretch=400,
             cell_min=3, cell_max=13, saturation=400, index_a=endpoints[0], index_b=endpoints[1])
    selected = Rect(6, 7, 35, 29)
    yy, xx = np.indices((selected.h, selected.w))
    mask = (xx + yy) % 5 != 0
    fixture.selection = Selection.from_mask(selected, mask)
    expected = src.copy()
    for y, x in zip(*np.nonzero(mask)):
        dx, dy = int(x) + selected.x, int(y) + selected.y
        index = int(src[dy, dx])
        if 2 <= index <= high:
            d, = _scalar_grain(dx, dy, p, 1)
            expected[dy, dx] = max(2, min(high, round(index + d * (160 * (high - 2) / 255))))
    assert np.any((src == 4) & (expected != 4)) and np.any((src != 4) & (expected == 4))
    assert np.any((src == 2) & (expected == 5)) or np.any((src == 5) & (expected == 2))

    op = AddNoiseOperation()
    viewport = Rect(3, 3, 39, 35)
    render = op.preview_window(p, fixture)
    for step in (1, 4):
        wanted = expected[viewport.slices()][::step, ::step]
        assert np.any(wanted != src[viewport.slices()][::step, ::step])
        np.testing.assert_array_equal(render(viewport, step=step), wanted)
    assert op.apply(fixture, p, NULL_PROGRESS)
    np.testing.assert_array_equal(fixture.active_layer.pixels, expected)
    np.testing.assert_array_equal(fixture.palette.entries, original_palette)


def test_sparse_preview_hashes_only_sites_in_the_sample_rings(monkeypatch):
    doc = rgba_doc(w=378, h=307)
    p = dict(seed=17, intensity=80, cell_mode="stretched", cell_stretch=10,
             cell_min=2, cell_max=2)
    original_hash = noise_cells.hash32_grid
    spans = []

    def spy_hash(i, j, seed, stream):
        spans.append((i.size, j.size))
        return original_hash(i, j, seed, stream)

    viewport = Rect(7, 11, 365, 283)
    step = 31
    # Force multiple preview tiles so the last partial tile also uses the sample stride.
    kernel = tiled(_kernel_for(doc, p), radius=0, edge=EdgeBehaviour.CLAMP, tile=5, workers=1)
    render = kernel_preview(doc, kernel, radius=0, edge=EdgeBehaviour.CLAMP)
    monkeypatch.setattr(noise_cells, "hash32_grid", spy_hash)
    out = render(viewport, step=step)
    assert out.shape == (10, 12, 4)
    assert spans and all(cols <= 15 and rows <= 15 for cols, rows in spans)
    src = doc.active_layer.pixels
    expected = [
        [_scalar_rgba(src[y, x], x, y, p) for x in range(viewport.x, viewport.right, step)]
        for y in range(viewport.y, viewport.bottom, step)
    ]
    np.testing.assert_array_equal(out, expected)


def test_cells_over_selected_layers_respect_visibility_lock_and_undo():
    doc = multi_layer_rgba_doc(w=22, h=19)
    doc.layers.append(rgba_doc(w=22, h=19).active_layer)
    doc.layers[2].name = "Non-active target"
    op = AddNoiseOperation()
    p = dict(seed=13, intensity=79, cell_mode="blocks")
    layers = (1, 2)
    start = [layer.pixels.copy() for layer in doc.layers]
    for field, state, reason in [("locked", True, "locked"), ("visible", False, "hidden")]:
        setattr(doc.layers[2], field, state)
        assert reason in layers_refusal(op, doc, layers, p).lower()
        with pytest.raises(ValueError, match=reason):
            apply_over_layers(op, doc, layers, p, describe=str)
        assert not doc.history.can_undo
        for layer, original in zip(doc.layers, start):
            np.testing.assert_array_equal(layer.pixels, original)
        setattr(doc.layers[2], field, not state)

    outcome = apply_over_layers(op, doc, layers, p, describe=lambda n: f"Add Noise ({n} layers)")
    assert outcome.changed == 2 and doc.active_index == 1 and len(doc.history.undo_items()) == 1
    result = [layer.pixels.copy() for layer in doc.layers]
    np.testing.assert_array_equal(result[0], start[0])
    for i in layers:
        assert np.any(result[i] != start[i])
    doc.history.undo(doc)
    for layer, original in zip(doc.layers, start):
        np.testing.assert_array_equal(layer.pixels, original)
    doc.history.redo(doc)
    for layer, rendered in zip(doc.layers, result):
        np.testing.assert_array_equal(layer.pixels, rendered)
