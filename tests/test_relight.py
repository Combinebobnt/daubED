"""Relight: the light moves, the identity is exact, alpha and detail stay."""

import numpy as np
import pytest

from daubed.core import relight as core
from daubed.core.document import blank_document
from daubed.core.geometry import Rect, Size
from daubed.core.options import BoolOption
from daubed.core.progress import (
    NULL_PROGRESS,
    CancelAfter,
    Cancelled,
    CancelToken,
    RecordingProgress,
    cancel_scope,
)
from daubed.core.relight import (
    MAX_CELLS,
    cell_stride,
    grid_shape,
    prepass_steps,
    relit,
    shading_fields,
)
from daubed.ops import kernel
from daubed.ops import relight as op_module
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.relight import RelightOperation

_LUMA = np.array([0.2126, 0.7152, 0.0722])


def _sphere(size=128):
    """A ball lit from the left (180), on a flat ground."""
    yy, xx = np.mgrid[0:size, 0:size] + 0.5
    c, r = size / 2, size * 0.42
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    nz = np.sqrt(np.clip(r * r - d2, 0, None)) / r
    inside = d2 <= r * r
    nxl = np.where(inside, -(xx - c) / r, 0)
    shade = np.where(inside, 0.25 + 0.6 * np.clip(0.7 * nxl + 0.7 * nz, 0, 1), 0.35)
    v = (np.clip(shade, 0, 1) * 200).astype(np.uint8)
    return np.dstack([v, v, (v * 0.8).astype(np.uint8), np.full_like(v, 255)]), inside


def _noisy(size=128, seed=4):
    rng = np.random.default_rng(seed)
    out = rng.integers(40, 220, (size, size, 4), dtype=np.uint8)
    out[..., 3] = 255
    return out


def _luma(rgba):
    return rgba[..., :3].astype(np.float64) @ _LUMA


def _run(rgba, *, old=180, new=0, strength=1.0, width=16, wrap=False, stride=None):
    fields = shading_fields(rgba, old_angle=old, new_angle=new, strength=strength,
                            width=width, wrap=wrap, stride=stride)
    h, w = rgba.shape[:2]
    return relit(rgba, Rect(0, 0, w, h), 1, fields)


def _halves(rgba, inside, axis):
    lum = _luma(rgba)
    coord = np.mgrid[0:rgba.shape[0], 0:rgba.shape[1]][axis]
    mid = rgba.shape[axis] / 2
    return lum[inside & (coord < mid - 4)].mean(), lum[inside & (coord >= mid + 4)].mean()


def _document(pixels):
    doc = blank_document(Size(pixels.shape[1], pixels.shape[0]))
    doc.active_layer.pixels[:] = pixels
    return doc


def test_the_light_moves_from_left_to_right_by_a_margin():
    img, inside = _sphere()
    left, right = _halves(img, inside, axis=1)
    assert left - right >= 15
    left, right = _halves(_run(img, old=180, new=0), inside, axis=1)
    # Measured 27.6; a lamp over brightness-as-height moved it 0.6 to 3.
    assert right - left >= 15


def test_angles_increase_clockwise_so_ninety_is_light_from_below():
    img, inside = _sphere()
    top, bottom = _halves(_run(img, old=180, new=90), inside, axis=0)
    # Measured 34.2 (113.5 against 79.3).
    assert bottom - top >= 15


@pytest.mark.parametrize("make", [_sphere, _noisy], ids=["sphere", "noisy"])
def test_the_same_angle_at_full_strength_is_the_identity_byte_for_byte(make):
    img = make()
    img = img[0] if isinstance(img, tuple) else img
    np.testing.assert_array_equal(_run(img, old=37, new=37, strength=1.0), img)
    np.testing.assert_array_equal(_run(img, old=37, new=37, strength=1.0, wrap=True), img)


def test_the_identity_through_the_operation_records_nothing():
    doc = _document(_sphere()[0])
    assert not RelightOperation().apply(doc, {"old_angle": 90, "new_angle": 90}, NULL_PROGRESS)
    assert not doc.history.can_undo


def _ramp(size=128):
    v = np.tile((np.linspace(0.2, 0.9, size) * 255).astype(np.uint8), (size, 1))
    return np.dstack([v, v, v, np.full_like(v, 255)])


def _spread(rgba):
    lum = _luma(rgba)
    return lum.max() - lum.min()


def test_strength_zero_evens_a_ramp_along_the_old_light():
    ramp = _ramp()
    flat = _run(ramp, old=180, strength=0.0, width=12)
    # Measured 178 down to 30.
    assert _spread(flat) < 0.3 * _spread(ramp)
    # Wrapping a ramp that does not tile turns its seam into shading to remove.
    wrapped = _run(ramp, old=180, strength=0.0, width=12, wrap=True)
    assert _spread(wrapped) > 2 * _spread(flat)


def test_strength_zero_keeps_stripes_running_across_the_old_light():
    """Luma varying only along y is not something light from 180 explains."""
    rows = 128 * (1 + np.sin(2 * np.pi * np.arange(128) / 64)) / 2 + 60
    v = np.repeat(rows.astype(np.uint8)[:, None], 128, axis=1)
    stripes = np.dstack([v, v, v, np.full_like(v, 255)])
    out = _run(stripes, old=180, strength=0.0, width=12)
    assert np.abs(out.astype(int) - stripes.astype(int)).max() <= 1


def test_a_tiling_texture_relit_with_wrap_matches_its_tiled_copy():
    tile = _noisy(96, seed=9)
    light = 0.6 + 0.4 * np.cos(np.linspace(0, 2 * np.pi, 96, endpoint=False))
    tile[..., :3] = (tile[..., :3] * light[None, :, None]).astype(np.uint8)
    big = np.tile(tile, (2, 2, 1))
    assert cell_stride(96, 96, 12) == 3 and grid_shape(96, 96, 3) == (32, 32)
    assert grid_shape(192, 192, cell_stride(192, 192, 12)) == (64, 64)
    one = _run(tile, old=200, new=30, width=12, wrap=True).astype(int)
    four = _run(big, old=200, new=30, width=12, wrap=True).astype(int)
    # Exact: the edge pixels sample across the wrap, where clamping would not.
    for y in (0, 96):
        for x in (0, 96):
            np.testing.assert_array_equal(four[y:y + 96, x:x + 96], one)
    unwrapped = _run(big, old=200, new=30, width=12, wrap=False).astype(int)
    assert np.abs(unwrapped[:96, :96] - unwrapped[96:, 96:]).max() > 1


def test_area_means_are_exact_over_fractional_cells():
    values = np.arange(10, dtype=np.float64)[None, :] ** 2
    means = core._area_means(values, 3, axis=1)[0]
    # Cells span 10/3 pixels: [0, 3.33), [3.33, 6.67), [6.67, 10).
    expected = [
        (0 + 1 + 4 + 9 / 3) * 0.3,
        (9 * 2 / 3 + 16 + 25 + 36 * 2 / 3) * 0.3,
        (36 / 3 + 49 + 64 + 81) * 0.3,
    ]
    np.testing.assert_allclose(means, expected)
    assert means.mean() == pytest.approx(values.mean())


def test_the_grid_is_never_full_resolution_or_wider_than_the_cap():
    assert grid_shape(13, 4999, cell_stride(13, 4999, 12)) == (3, 1000)
    assert grid_shape(5000, 5000, cell_stride(5000, 5000, 2)) == (1000, 1000)
    assert grid_shape(200, 200, cell_stride(200, 200, 12)) == (67, 67)
    assert max(grid_shape(9000, 9000, cell_stride(9000, 9000, 2))) <= MAX_CELLS


@pytest.mark.parametrize("make", [_sphere, _noisy], ids=["sphere", "noisy"])
def test_the_grid_lands_near_the_full_resolution_maths(make):
    img = make()
    img = img[0] if isinstance(img, tuple) else img
    coarse = _run(img, old=180, new=0, width=16).astype(int)
    fine = _run(img, old=180, new=0, width=16, stride=1).astype(int)
    # Measured 4 on the sphere, 2 on noise; the bound leaves room for numerical reordering.
    assert np.abs(coarse - fine).max() <= 6


def test_alpha_and_hidden_pixels_are_untouched_and_hidden_rgb_has_no_say():
    img = _noisy(64, seed=2)
    img[..., 3] = np.random.default_rng(3).integers(0, 256, (64, 64))
    img[10:30, 5:25, 3] = 0
    out = _run(img, old=225, new=315, width=8)
    np.testing.assert_array_equal(out[..., 3], img[..., 3])
    hidden = img[..., 3] == 0
    np.testing.assert_array_equal(out[hidden], img[hidden])
    other = img.copy()
    other[hidden, :3] = 255 - other[hidden, :3]
    np.testing.assert_array_equal(_run(other, old=225, new=315, width=8)[~hidden], out[~hidden])


@pytest.mark.parametrize("strength", [0.0, 1.0, 2.0])
def test_pure_black_stays_black(strength):
    img = _sphere()[0]
    img[::5, ::5, :3] = 0
    out = _run(img, old=180, new=0, strength=strength)
    assert not out[::5, ::5, :3].any()


@pytest.mark.parametrize("shape", [(1, 1), (1, 40), (40, 1), (6, 9)])
def test_hostile_sizes_run(shape):
    img = np.full((*shape, 4), 120, dtype=np.uint8)
    img[..., 0] = np.arange(shape[1], dtype=np.uint8)[None, :] * 3
    out = _run(img, old=0, new=180, width=64)
    assert out.shape == img.shape
    if shape == (1, 1):
        np.testing.assert_array_equal(out, img)


def test_building_the_kernel_computes_nothing_and_the_first_render_computes_once(monkeypatch):
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return shading_fields(*args, **kwargs)

    monkeypatch.setattr(op_module, "shading_fields", counting)
    doc = _document(_noisy(600))
    render = RelightOperation().preview_window({"width": 8}, doc)
    big = blank_document(Size(2048, 2048))
    big.active_layer.pixels[..., 3] = 255
    RelightOperation().preview_window({}, big)
    assert calls == []
    render(Rect(0, 0, 600, 600))
    render(Rect(3, 5, 77, 31), 3)
    assert calls == [1]


def test_a_preview_cancelled_mid_prepass_stops_and_the_next_render_retries(monkeypatch):
    token = CancelToken()
    chunks = []
    real = op_module.shading_fields.__globals__["_area_means"]

    def cancelling(*args, **kwargs):
        chunks.append(1)
        if len(chunks) == 2:
            token.cancel()
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "_area_means", cancelling)
    doc = _document(_noisy(600, seed=3))
    render = RelightOperation().preview_window({}, doc)
    with cancel_scope(token), pytest.raises(Cancelled):
        render(Rect(0, 0, 600, 600))
    assert len(chunks) == 2
    out = render(Rect(0, 0, 600, 600))
    assert not np.array_equal(out, doc.active_layer.pixels)


def test_one_worker_and_the_pool_agree(monkeypatch):
    pixels = _noisy(600, seed=8)
    pool = _document(pixels)
    assert RelightOperation().apply(pool, {"width": 8}, NULL_PROGRESS)
    monkeypatch.setattr(kernel, "_default_workers", lambda: 1)
    single = _document(pixels)
    assert RelightOperation().apply(single, {"width": 8}, NULL_PROGRESS)
    np.testing.assert_array_equal(pool.active_layer.pixels, single.active_layer.pixels)


def test_undo_redo_and_progress_reach_the_end_once():
    pixels = _noisy(600, seed=1)
    doc = _document(pixels)
    reports = RecordingProgress()
    assert RelightOperation().apply(doc, {}, reports)
    after = doc.active_layer.pixels.copy()
    assert reports.calls[0][0] == 0
    # The prepass's steps come first, then the nine tiles after them.
    prepass = prepass_steps(600)
    assert prepass == 5
    assert reports.calls[prepass][:2] == (prepass, prepass + 1)
    assert reports.calls[prepass + 1][:2] == (prepass, prepass + 9 + 1)
    assert [done == total for done, total, _ in reports.calls].count(True) == 1
    assert reports.calls[-1][0] == reports.calls[-1][1]
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, after)


# 600 rows: reports 1 to 6 are the prepass (start, three row chunks, blur,
# rotation), 7 is the first tile's.
@pytest.mark.parametrize("checkpoint", [1, 3, 6, 7, -1])
def test_cancel_leaves_the_layer_and_history_untouched(checkpoint):
    pixels = _noisy(600, seed=6)
    reports = RecordingProgress()
    assert RelightOperation().apply(_document(pixels), {}, reports)
    doc = _document(pixels)
    after = len(reports.calls) if checkpoint == -1 else checkpoint
    with pytest.raises(Cancelled):
        RelightOperation().apply(doc, {}, CancelAfter(after))
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    assert not doc.history.can_undo


def test_a_macro_replays_what_the_menu_applies():
    pixels = _noisy(80, seed=5)
    values = {"old_angle": 10, "new_angle": 250, "strength": 140, "width": 6, "wrap": True}
    direct = _document(pixels)
    assert RelightOperation().apply(direct, values, NULL_PROGRESS)
    replayed = _document(pixels)
    replay(Macro("m", "M", (MacroStep("relight", values),)), replayed)
    np.testing.assert_array_equal(replayed.active_layer.pixels, direct.active_layer.pixels)


def test_hostile_documents_apply_and_preview():
    one = _document(np.full((1, 1, 4), 200, dtype=np.uint8))
    assert not RelightOperation().apply(one, {}, NULL_PROGRESS)
    row = np.full((1, 50, 4), 255, dtype=np.uint8)
    row[0, :, :3] = np.linspace(40, 220, 50).astype(np.uint8)[:, None]
    doc = _document(row)
    preview = RelightOperation().preview_window({"width": 64}, doc)(Rect(0, 0, 50, 1))
    RelightOperation().apply(doc, {"width": 64}, NULL_PROGRESS)
    np.testing.assert_array_equal(preview, doc.active_layer.pixels)


def test_a_sprite_on_transparency_does_not_hang_on_the_coverage_cutoff(monkeypatch):
    """Shading fades out with coverage, so the cutoff below which coverage
    counts as none barely moves the visible pixels."""
    img, inside = _sphere(256)
    img[~inside] = 0
    outs = []
    for cutoff in (1e-12, 1e-9, 1e-6):
        monkeypatch.setattr(core, "_COVERED", cutoff)
        outs.append(_run(img, old=180, new=0, width=12).astype(int))
    # Measured 0; without the taper it was up to 6.
    assert max(np.abs(o - outs[1]).max() for o in outs) <= 1


def test_a_layer_with_nothing_visible_is_a_no_op():
    doc = _document(np.zeros((20, 20, 4), dtype=np.uint8))
    assert not RelightOperation().apply(doc, {}, NULL_PROGRESS)


def test_four_sliders_and_one_check_box():
    schema = RelightOperation().options_schema()
    assert [o.name for o in schema] == ["old_angle", "new_angle", "strength", "width", "wrap"]
    assert all(o.slider for o in schema[:4])
    assert isinstance(schema[4], BoolOption) and schema[4].default is False
