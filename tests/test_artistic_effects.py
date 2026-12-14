"""Clamped scalar oracles and direct operation controls for Oil Paint and Pastel."""

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

from daubed.core import noise
from daubed.core.geometry import Rect
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled, RecordingProgress
from daubed.core.selection import Selection
from daubed.ops import kernel as kernel_module
from daubed.ops import oil_paint, pastel
from daubed.ops.kernel import EdgeBehaviour, tiled, unplaced
from tests.ops_fixtures import indexed_doc, opaque_rgba_doc

_OPERATIONS = ((oil_paint, oil_paint.OIL_PAINT), (pastel, pastel.PASTEL))


def _tap(image, x, y):
    iy = min(max(y, 0), image.shape[0] - 1)
    ix = min(max(x, 0), image.shape[1] - 1)
    return tuple(int(channel) for channel in image[iy, ix])


def _oil_reference(image, radius, strength):
    result = image.copy()
    for y, x in np.ndindex(image.shape[:2]):
        *original, alpha = _tap(image, x, y)
        if not alpha:
            continue
        quadrants = []
        for y0, x0 in ((-radius, -radius), (-radius, 0), (0, -radius), (0, 0)):
            samples = [_tap(image, x + dx, y + dy)
                       for dy in range(y0, y0 + radius + 1)
                       for dx in range(x0, x0 + radius + 1)]
            weight = sum(p[3] for p in samples)
            if not weight:
                continue
            mean = [Fraction(sum(p[c] * p[3] for p in samples), weight) for c in range(3)]
            variance = sum(p[3] * sum((value - avg)**2 for value, avg in zip(p, mean))
                           for p in samples) / weight
            quadrants.append((variance, -weight, mean))
        _, _, colour = min(quadrants, key=lambda q: q[:2])
        result[y, x, :3] = [round(a + Fraction(strength, 100) * (b - a))
                            for a, b in zip(original, colour)]
    return result


def _light(pixel):
    r, g, b, a = pixel
    return (299 * r + 587 * g + 114 * b + 500) // 1000, a


def _pastel_reference(image, radius, strength, grain, seed, origin=(0, 0), *, clip_early=False):
    result = image.copy()
    for y, x in np.ndindex(image.shape[:2]):
        centre = _tap(image, x, y)
        if not centre[3]:
            continue
        light, _ = _light(centre)
        left, right, up, down = [_light(_tap(image, x + dx, y + dy))
                                 for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))]
        gx = right[1] * (right[0] - light) - left[1] * (left[0] - light)
        gy = down[1] * (down[0] - light) - up[1] * (up[0] - light)
        dx, dy = (
            min(
                ((1, 0), (1, 1), (0, 1), (1, -1)),
                key=lambda d: Fraction((gx * d[0] + gy * d[1]) ** 2, d[0] ** 2 + d[1] ** 2),
            )
            if gx or gy
            else (1, 1)
        )
        taps = {(x + round(dx * d / math.hypot(dx, dy)), y + round(dy * d / math.hypot(dx, dy)))
                for length in (0, radius // 2, radius) for d in (length, -length)}
        samples = [_tap(image, tx, ty) for tx, ty in taps]
        weight = sum(p[3] for p in samples)
        ox, oy = origin
        chalk = Fraction(
            sum(noise.hash32(ox + tx, oy + ty, seed, 0x600) for tx, ty in taps), len(taps) * 2**32
        )
        paper = Fraction(noise.hash32(ox + x, oy + y, seed, 0x700), 2**32)
        texture = Fraction(grain, 100) * (32 * (2 * chalk - 1) + 16 * (2 * paper - 1))
        for c in range(3):
            mean = Fraction(sum(p[c] * p[3] for p in samples), weight)
            washed = mean + Fraction(15, 100) * (235 - mean) + texture
            if clip_early:
                washed = min(255, max(0, washed))
            mixed = centre[c] + Fraction(strength, 100) * (washed - centre[c])
            result[y, x, c] = min(255, max(0, round(mixed)))
    return result


def _grey(values, alpha=255):
    values = np.asarray(values, dtype=np.uint8)
    pixels = np.empty((*values.shape, 4), np.uint8)
    pixels[..., :3] = values[..., None]
    pixels[..., 3] = alpha
    return pixels


def _doc(pixels):
    h, w = pixels.shape[:2]
    doc = opaque_rgba_doc(w=w, h=h)
    doc.active_layer.pixels[:] = pixels
    return doc


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (6, 1), (5, 8)])
@pytest.mark.parametrize("radius,strength", [(1, 100), (12, 67)])
def test_oil_matches_scalar_in_full_and_split_windows(shape, radius, strength):
    rng = np.random.default_rng(364)
    image = rng.integers(0, 256, (*shape, 4), dtype=np.uint8)
    image[..., 3] = rng.choice([0, 7, 110, 254, 255], shape)
    expected = _oil_reference(image, radius, strength)
    paint = oil_paint.oil_paint_kernel(radius, strength)
    np.testing.assert_array_equal(paint(image), expected)
    render = tiled(unplaced(paint), radius=radius, edge=EdgeBehaviour.CLAMP, tile=3, workers=2)
    np.testing.assert_array_equal(render(image, Rect(17, -14, shape[1], shape[0])), expected)


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (6, 1), (5, 8)])
@pytest.mark.parametrize("radius,strength,grain", [(2, 100, 0), (7, 89, 51), (12, 67, 100)])
def test_pastel_matches_scalar_in_full_and_split_windows(shape, radius, strength, grain):
    rng = np.random.default_rng(364)
    image = rng.integers(0, 256, (*shape, 4), dtype=np.uint8)
    image[..., 3] = rng.choice([0, 7, 110, 254, 255], shape)
    rect = Rect(-7, 13, shape[1], shape[0])
    expected = _pastel_reference(image, radius, strength, grain, 413, (-7, 13))
    paint = pastel.pastel_kernel(radius, strength, grain, 413)
    np.testing.assert_array_equal(paint(image, rect), expected)
    render = tiled(paint, radius=radius, edge=EdgeBehaviour.CLAMP, tile=3, workers=2)
    np.testing.assert_array_equal(render(image, rect), expected)


def test_oil_preserves_equal_luma_chromatic_edges():
    a, b = (0, 0, 238, 255), (77, 7, 0, 255)
    image = np.array([[a, b, b]], np.uint8)
    assert _light(a) == _light(b)
    np.testing.assert_array_equal(oil_paint.oil_paint_kernel(1, 100)(image)[0, 1], b)


def test_oil_breaks_score_ties_by_visible_support():
    image = _grey([[60, 100, 150]], [[50, 50, 200]])
    np.testing.assert_array_equal(
        oil_paint.oil_paint_kernel(1, 100)(image)[0, 1], [140, 140, 140, 50]
    )


def test_oil_ignores_hidden_rgb_as_a_donor():
    image = _grey([[0, 100, 200]], [[0, 255, 255]])
    for hidden in ((0, 0, 0), (255, 0, 255)):
        image[0, 0, :3] = hidden
        result = oil_paint.oil_paint_kernel(1, 100)(image)
        np.testing.assert_array_equal(result[0, 1], [100, 100, 100, 255])
        np.testing.assert_array_equal(result[0, 0], [*hidden, 0])


def test_oil_reads_outside_preview_crop_and_one_pixel_tile(monkeypatch):
    monkeypatch.setattr(oil_paint, "TILE", 1)
    doc = _doc(_grey([[0, 128, 255]]))
    centre = Rect(1, 0, 1, 1)
    doc.selection = Selection.from_rect(centre)
    render = oil_paint.OIL_PAINT.preview_window({"radius": 1}, doc)
    assert render(centre)[0, 0].tolist() == [192, 192, 192, 255]


def test_oil_rounds_once_and_breaks_equal_support_ties_in_quadrant_order():
    row = _grey([[0, 1, 2]])
    assert oil_paint.oil_paint_kernel(1, 100)(row)[0, 1, 0] == 0  # NW wins, 0.5 -> 0
    assert oil_paint.oil_paint_kernel(1, 75)(row)[0, 1, 0] == 1  # 0.625 -> 1
    assert oil_paint.oil_paint_kernel(1, 100)(_grey([[1, 2, 3]]))[0, 1, 0] == 2  # 1.5 -> 2


def test_oil_maximum_radius_flat_high_rgb_with_variable_alpha_creates_no_edit():
    rng = np.random.default_rng(34)
    pixels = rng.integers(245, 256, (21, 37, 4), dtype=np.uint8)
    pixels[..., 3] = rng.choice([0, 250, 254, 255], pixels.shape[:2])
    pixels[pixels[..., 3] != 0, :3] = (255, 249, 254)
    doc = _doc(pixels)
    revision = doc.active_layer.revision
    assert not oil_paint.OIL_PAINT.apply(doc, {"radius": 12}, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    assert doc.active_layer.revision == revision and not doc.history.undo_items()


def test_pastel_ignores_hidden_rgb_in_contrast_and_stroke_donors():
    image = _grey([[55, 65, 100, 120, 155], [60, 65, 100, 160, 140], [55, 55, 130, 120, 155]],
                  [[0, 0, 128, 255, 0], [0, 80, 128, 255, 64], [0, 0, 128, 255, 0]])
    changed_hidden = image.copy()
    visible = image[..., 3] != 0
    changed_hidden[~visible, :3] = (255, 0, 255)
    rect = Rect(0, 0, 5, 3)
    paint = pastel.pastel_kernel(2, 100, 0, 1)
    first = paint(image, rect)
    second = paint(changed_hidden, rect)
    np.testing.assert_array_equal(first, _pastel_reference(image, 2, 100, 0, 1))
    np.testing.assert_array_equal(first[visible], second[visible])
    np.testing.assert_array_equal(second[~visible], changed_hidden[~visible])


def test_pastel_follows_a_vertical_edge():
    image = _grey(np.tile([64, 64, 64, 192, 192], (5, 1)))
    result = pastel.pastel_kernel(2, 100, 0, 1)(image, Rect(0, 0, 5, 5))
    assert result[2, 2, 0] == 90


def test_pastel_normalizes_direction_scores_and_counts_distinct_taps():
    image = _grey(np.full((5, 5), 100))
    for x, y, value in ((1, 2, 90), (3, 2, 110), (2, 1, 95), (2, 3, 104), (3, 1, 160), (1, 3, 160)):
        image[y, x, :3] = value
    result = pastel.pastel_kernel(2, 100, 0, 1)(image, Rect(0, 0, 5, 5))
    assert result[2, 2, 0] == 154


@pytest.mark.parametrize("gx,gy", [(0, 20), (20, -20), (20, 0), (20, 20), (0, 0), (40, 40)])
def test_pastel_direction_classes_and_inverted_contrast(gx, gy):
    rng = np.random.default_rng(88)
    image = _grey(rng.integers(50, 151, (9, 9)))
    for x, y, value in ((3, 4, 100 - gx // 2), (5, 4, 100 + gx // 2),
                        (4, 3, 100 - gy // 2), (4, 5, 100 + gy // 2), (4, 4, 100)):
        image[y, x, :3] = value
    rect = Rect(0, 0, 9, 9)
    paint = pastel.pastel_kernel(4, 100, 100, 41)
    for source in (image, _grey(255 - image[..., 0])):
        np.testing.assert_array_equal(
            paint(source, rect), _pastel_reference(source, 4, 100, 100, 41)
        )


def test_pastel_last_tap_crosses_preview_crop(monkeypatch):
    monkeypatch.setattr(pastel, "TILE", 1)
    image = _grey(np.repeat(np.arange(100, 150, 10)[:, None], 5, axis=1))
    image[2, 4, :3] = 170
    doc = _doc(image)
    render = pastel.PASTEL.preview_window({"radius": 2, "strength": 100, "grain": 0}, doc)
    assert render(Rect(2, 2, 1, 1))[0, 0, 0] == 146


def test_pastel_rounds_once_and_blends_before_clipping():
    rect = Rect(0, 0, 1, 1)
    assert pastel.pastel_kernel(2, 100, 0, 1)(_grey([[25]]), rect)[0, 0, 0] == 56
    assert pastel.pastel_kernel(2, 90, 0, 1)(_grey([[105]]), rect)[0, 0, 0] == 123
    image = _grey([[240]])
    discriminates = False
    for seed in range(24):
        expected = _pastel_reference(image, 2, 50, 100, seed)
        early = _pastel_reference(image, 2, 50, 100, seed, clip_early=True)
        discriminates |= not np.array_equal(early, expected)
        np.testing.assert_array_equal(pastel.pastel_kernel(2, 50, 100, seed)(image, rect), expected)
    assert discriminates


def test_pastel_texture_is_anchored_across_tiles_and_at_canvas_edge(monkeypatch):
    monkeypatch.setattr(pastel, "TILE", 3)
    image = _grey(np.full((12, 17), 100))
    doc = _doc(image)
    render = pastel.PASTEL.preview_window(
        {"radius": 4, "strength": 100, "grain": 100, "seed": 364}, doc
    )
    expected = _pastel_reference(image, 4, 100, 100, 364)
    # First starts inside horizontally and meets the real top edge (negative padded y).
    for crop in (Rect(3, 0, 8, 7), Rect(11, 7, 6, 5), doc.rect):
        np.testing.assert_array_equal(render(crop), expected[crop.slices()])


def test_pastel_zero_grain_skips_hashing_and_ignores_seed(monkeypatch):
    def unexpected(*_args):
        pytest.fail("Grain 0 must skip hashing")

    monkeypatch.setattr(pastel, "hash32_grid", unexpected)
    pixels = _grey(np.full((5, 6), 100))
    rect = Rect(0, 0, 6, 5)
    for seed in (1, 99999):
        result = pastel.pastel_kernel(2, 100, 0, seed)(pixels, rect)
        np.testing.assert_array_equal(result, _grey(np.full((5, 6), 120)))


def test_pastel_chalk_retains_directional_correlation_after_removing_paper():
    image = _grey(np.full((40, 48), 100))
    rect = Rect(0, 0, 48, 40)
    first = pastel.pastel_kernel(4, 100, 100, 31)(image, rect)
    second = pastel.pastel_kernel(4, 100, 100, 721)(image, rect)
    assert not np.array_equal(first, second)
    paper = np.array([[16 * (2 * noise.hash32(x, y, 31, 0x700) / 2**32 - 1)
                       for x in range(rect.w)] for y in range(rect.h)])
    chalk = first[..., 0].astype(float) - 120.25 - paper
    chalk -= chalk.mean()
    along = np.mean(chalk[1:, 1:] * chalk[:-1, :-1])
    across = np.mean(chalk[1:, :-1] * chalk[:-1, 1:])
    assert along - across > 12


def test_pastel_hash_streams_are_reserved_and_have_literal_signed_coordinate_vectors():
    assert (noise.ST_PASTEL_CHALK, noise.ST_PASTEL_PAPER) == (0x600, 0x700)
    other = {getattr(noise, name) for name in dir(noise) if name.startswith("ST_")
             and name not in ("ST_PASTEL_CHALK", "ST_PASTEL_PAPER")}
    assert {0x600, 0x700}.isdisjoint(other)
    for x, y, seed, chalk, paper in (
        (-3, -2, 0, 0x4555D32E, 0x4CD5545D), (0, 0, 1, 0xA6062482, 0x47351B6E),
        (13, 5, 364, 0xC4E0E05A, 0x7426E159), (1024, -7, 99999, 0x16C3E672, 0x86C83353),
    ):
        for stream, expected in ((noise.ST_PASTEL_CHALK, chalk), (noise.ST_PASTEL_PAPER, paper)):
            assert noise.hash32(x, y, seed, stream) == expected
            assert noise.hash32_grid(x, y, seed, stream) == expected


@pytest.mark.parametrize("module,operation", _OPERATIONS, ids=["oil", "pastel"])
@pytest.mark.parametrize("selection", ["rectangle", "disjoint", "feather"])
def test_artistic_preview_apply_and_selection_share_full_source(
    module, operation, selection, monkeypatch
):
    monkeypatch.setattr(module, "TILE", 4)
    doc = opaque_rgba_doc(w=9, h=7)
    before = doc.active_layer.pixels.copy()
    values = {"radius": 12, "strength": 87, "grain": 100, "seed": 43}
    full = (_oil_reference(before, 12, 87) if module is oil_paint
            else _pastel_reference(before, 12, 87, 100, 43))
    bounds = Rect(2, 0, 6, 5)
    coverage = np.full((5, 6), 255, np.uint8)
    if selection == "rectangle":
        sel = Selection.from_rect(bounds)
    elif selection == "disjoint":
        coverage[:, 2:4] = 0
        sel = Selection.from_mask(bounds, coverage != 0)
    else:
        coverage[:, 1:5] = [64, 128, 0, 200]
        sel = Selection.from_coverage(bounds, coverage)
    doc.selection = sel
    expected = before.copy()
    for y, x in np.ndindex(coverage.shape):
        dx, dy = bounds.x + x, bounds.y + y
        for c in range(3):
            a, b = int(before[dy, dx, c]), int(full[dy, dx, c])
            expected[dy, dx, c] = round(a + Fraction(int(coverage[y, x]), 255) * (b - a))
    assert not np.array_equal(expected, before)
    render = operation.preview_window(values, doc)
    for crop in (doc.rect, Rect(0, 0, 5, 4), Rect(5, 1, 4, 6)):
        np.testing.assert_array_equal(render(crop), expected[crop.slices()])
    assert operation.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.selection is sel


@pytest.mark.parametrize("module,operation", _OPERATIONS, ids=["oil", "pastel"])
def test_artistic_direct_wrappers_clamp_values_and_refuse_indexed(module, operation):
    doc = opaque_rgba_doc()
    minimum = 1 if module is oil_paint else 2
    clamped = {"radius": minimum, "strength": 100, "grain": 100, "seed": 0}
    raw = {"radius": -10, "strength": 130, "grain": 200, "seed": -99}
    expected = operation.preview_window(clamped, doc)(doc.rect)
    np.testing.assert_array_equal(operation.preview_window(raw, doc)(doc.rect), expected)
    assert operation.apply(doc, raw, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    indexed = indexed_doc()
    before, palette = indexed.active_layer.pixels.copy(), indexed.palette
    assert not operation.apply(indexed, raw, NULL_PROGRESS)
    assert operation.preview_window(raw, indexed) is None
    assert not operation.availability(indexed).enabled
    assert indexed.palette is palette
    np.testing.assert_array_equal(indexed.active_layer.pixels, before)


@pytest.mark.parametrize("_module,operation", _OPERATIONS, ids=["oil", "pastel"])
def test_artistic_zero_strength_is_an_exact_no_op(_module, operation):
    pixels = _grey([[0, 100, 200], [25, 100, 250]], [[0, 115, 255], [1, 0, 128]])
    doc = _doc(pixels)
    doc.selection = Selection.from_coverage(
        doc.rect, np.array([[64, 255, 0], [255, 128, 64]], np.uint8)
    )
    revision = doc.active_layer.revision
    progress = RecordingProgress()
    values = {"strength": 0}
    assert not operation.apply(doc, values, progress)
    np.testing.assert_array_equal(operation.preview_window(values, doc)(doc.rect), pixels)
    assert not progress.calls and not doc.history.undo_items()
    assert doc.active_layer.revision == revision


def _redo_doc(operation, *, feather=False):
    doc = opaque_rgba_doc(w=9, h=7)
    if feather:
        bounds = Rect(1, 1, 5, 4)
        doc.selection = Selection.from_coverage(bounds, np.full((4, 5), 128, np.uint8))
    before = doc.active_layer.pixels.copy()
    assert operation.apply(doc, {}, NULL_PROGRESS)
    after = doc.active_layer.pixels.copy()
    assert not np.array_equal(before, after)
    doc.history.undo(doc)
    assert doc.history.redo_items()
    return doc, before


@pytest.mark.parametrize("module,operation", _OPERATIONS, ids=["oil", "pastel"])
@pytest.mark.parametrize("workers", [1, 2])
def test_artistic_apply_reports_monotonic_progress_through_commit(
    module, operation, workers, monkeypatch
):
    monkeypatch.setattr(module, "TILE", 4)
    monkeypatch.setattr(kernel_module, "_default_workers", lambda: workers)
    caller = threading.get_ident()

    class Progress(RecordingProgress):
        def report(self, done, total, note=""):
            assert threading.get_ident() == caller
            super().report(done, total, note)

    doc = opaque_rgba_doc(w=9, h=7)
    progress = Progress()
    radius = operation.options["radius"]
    tiles = math.ceil((9 + 2 * radius) / 4) * math.ceil((7 + 2 * radius) / 4)
    assert operation.apply(doc, {}, progress)
    assert [(done, total) for done, total, _ in progress.calls] == [
        (done, tiles + 1) for done in range(tiles + 2)
    ]


@pytest.mark.parametrize("module,operation", _OPERATIONS, ids=["oil", "pastel"])
def test_artistic_cancel_after_completing_a_tile_preserves_pixels_and_redo(
    module, operation, monkeypatch
):
    monkeypatch.setattr(module, "TILE", 4)
    monkeypatch.setattr(kernel_module, "_default_workers", lambda: 1)
    doc, before = _redo_doc(operation)
    revision, redo = doc.active_layer.revision, doc.history.redo_items()
    reporter = CancelAfter(2)
    cancelled = False
    try:
        operation.apply(doc, {}, reporter)
    except Cancelled:
        cancelled = True
    assert (
        np.array_equal(doc.active_layer.pixels, before),
        doc.active_layer.revision == revision,
        not doc.history.undo_items(),
        doc.history.redo_items() == redo,
        cancelled,
    ) == (True,) * 5
    assert [done for done, _total, _note in reporter.calls] == [0, 1]
    assert reporter.calls[-1][1] > 1


@pytest.mark.parametrize("_module,operation", _OPERATIONS, ids=["oil", "pastel"])
def test_artistic_cancel_after_masking_precedes_snapshot_and_write(_module, operation, monkeypatch):
    doc, before = _redo_doc(operation, feather=True)
    revision, redo = doc.active_layer.revision, doc.history.redo_items()
    caller = threading.get_ident()
    masked = False
    original = kernel_module.masked_candidate

    def mark_masked(source, candidate, selection, *args):
        result = original(source, candidate, selection, *args)
        assert selection.coverage is not None and not np.array_equal(result, source)
        nonlocal masked
        masked = True
        return result

    class Progress(RecordingProgress):
        def report(self, done, total, note=""):
            assert threading.get_ident() == caller
            super().report(done, total, note)
            if masked:
                raise Cancelled

    def unexpected_snapshot(_self):
        pytest.fail("The final checkpoint must run before taking a snapshot")

    monkeypatch.setattr(kernel_module, "masked_candidate", mark_masked)
    monkeypatch.setattr(type(doc.active_layer), "clone_content", unexpected_snapshot)
    progress = Progress()
    with pytest.raises(Cancelled):
        operation.apply(doc, {}, progress)
    assert masked and progress.calls[-1][0] == progress.calls[-1][1]
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert doc.active_layer.revision == revision
    assert not doc.history.undo_items() and doc.history.redo_items() == redo


@pytest.mark.parametrize("module,operation", _OPERATIONS, ids=["oil", "pastel"])
def test_artistic_pooled_apply_cancellation_joins_and_bounds_work(module, operation, monkeypatch):
    doc, before = _redo_doc(operation)
    submitted, entered = [], []
    running = threading.Event()
    executor_exiting = threading.Event()
    running_finished = threading.Event()
    caller = threading.get_ident()
    original_tiled = module.tiled

    class ControlledPool(ThreadPoolExecutor):
        def submit(self, fn, rect):
            submitted.append(rect)
            return super().submit(fn, rect)

        def __exit__(self, *exc):
            executor_exiting.set()
            return super().__exit__(*exc)

    def controlled_tiled(paint, **kwargs):
        def hold(window, rect):
            entered.append(rect)
            if rect.x > -2 * kwargs["radius"]:
                running.set()
                assert executor_exiting.wait(5)
                running_finished.set()
            return paint(window, rect)

        return original_tiled(hold, workers=2, **kwargs)

    class Progress(RecordingProgress):
        def report(self, done, total, note=""):
            assert threading.get_ident() == caller
            super().report(done, total, note)
            if done:
                assert running.wait(5) and not running_finished.is_set()
                raise Cancelled

    monkeypatch.setattr(kernel_module, "ThreadPoolExecutor", ControlledPool)
    monkeypatch.setattr(module, "TILE", 4)
    monkeypatch.setattr(module, "tiled", controlled_tiled)
    reporter = Progress()
    with pytest.raises(Cancelled):
        operation.apply(doc, {}, reporter)
    assert len(submitted) == len(entered) == 2
    assert running_finished.is_set()
    assert [done for done, _total, _note in reporter.calls] == [0, 1]
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
