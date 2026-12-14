"""Displace by Map, headless: the map's fields, the inverse map, the document half.

The sampler itself is pinned by `tests/test_warp.py`. This file is about what
Displace adds: how a map pixel becomes an offset, how the map is laid over the
canvas, and that the write is the Distort one (edges, indices, selection).

Controls, each run red against mutated source and then restored:

- `_numerator` centred on 127.5: the neutral grey test.
- `_numerator` ignoring alpha: the transparent map and the alpha-weight tests.
- The mapper adding instead of subtracting, and its two fields swapped: the
  landmark tests and the oracle.
- The Stretch and Tile branches swapped: the fit tests.
- Brightness read in one piece, and red and green reading only the first
  band: the banding test.
- A layer snapshot that copies nothing: the snapshot test.
- The map laid from the tile's first sample, not the canvas: the window test.
- `apply_warp` skipping `before_write`: the cancel test.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import displace as core
from daubed.core.displace import (
    CHANNELS_BRIGHTNESS,
    CHANNELS_RED_GREEN,
    FIELD_SCALE,
    FIT_STRETCH,
    FIT_TILE,
    displace_mapper,
    displacement_fields,
    sample_field,
)
from daubed.core.document import Document
from daubed.core.edges import EdgeBehaviour
from daubed.core.geometry import Rect, Size
from daubed.core.histogram import luma_levels
from daubed.core.image_source import SourceSnapshot, snapshot_layer
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import Cancelled
from daubed.core.selection import Selection
from daubed.core.warp import BILINEAR, NEAREST, SUPERSAMPLE
from daubed.ops.displace import (
    DESCRIPTION,
    OPTIONS,
    Settings,
    apply_displace,
    displace_warp,
    map_fields,
    settings_from,
)
from daubed.ops.warp import warp_preview

#: Transparent index 5, never 0: a blank made of zeros would pass by accident.
CLEAR = 5


def _palette(clear=True):
    entries = np.array([
        [10, 40, 90, 255], [200, 190, 60, 255], [90, 52, 11, 255], [90, 52, 11, 255],
        [240, 240, 230, 255], [200, 10, 10, 0 if clear else 255], [3, 4, 5, 255],
        [120, 128, 7, 255],
    ], dtype=np.uint8)
    return Palette(entries, trns_length=6)


def _indexed(h=8, w=8, *, clear=True, seed=11):
    """Every row and column differs, so a shift along either axis shows."""
    opaque = np.array([0, 1, 2, 3, 4, 6, 7], dtype=np.uint8)
    pixels = opaque[np.random.default_rng(seed).integers(0, len(opaque), size=(h, w))]
    return Document(size=Size(w, h), kind=PixelKind.INDEX8, palette=_palette(clear),
                    layers=[Layer(pixels=pixels, name="Target")], active_index=0)


def _rgba(h=8, w=8, seed=3):
    pixels = np.random.default_rng(seed).integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    return Document(size=Size(w, h), kind=PixelKind.RGBA8,
                    layers=[Layer(pixels=pixels, name="Target")], active_index=0)


def _doc(kind, **kwargs):
    return _indexed(**kwargs) if kind == "indexed" else _rgba(**kwargs)


def _flat(rgb, alpha=255, h=4, w=4) -> SourceSnapshot:
    """A map of one colour: `rgb` is a grey level or an (r, g, b) triple."""
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha
    return SourceSnapshot(rgba=rgba)


def _noise_map(h, w, seed=5) -> SourceSnapshot:
    return SourceSnapshot(
        rgba=np.random.default_rng(seed).integers(0, 256, size=(h, w, 4), dtype=np.uint8))


def _warp(doc, snapshot, **settings):
    chosen = Settings(**settings)
    return displace_warp(doc, map_fields(snapshot, chosen.channels), chosen)


def _run(doc, snapshot, **settings):
    return apply_displace(doc, _warp(doc, snapshot, **settings))


def _shifted(pixels, dx=0, dy=0):
    """`pixels` with each destination reading `(x - dx, y - dy)`, clamped."""
    h, w = pixels.shape[:2]
    rows = np.clip(np.arange(h) - dy, 0, h - 1)
    cols = np.clip(np.arange(w) - dx, 0, w - 1)
    return pixels[rows[:, None], cols[None, :]]


# What a map pixel means.


@pytest.mark.parametrize("kind", ["indexed", "truecolour"])
@pytest.mark.parametrize("channels", [CHANNELS_BRIGHTNESS, CHANNELS_RED_GREEN])
@pytest.mark.parametrize("neutral", ["mid-grey", "transparent"])
def test_mid_grey_and_transparent_map_pixels_move_nothing_and_record_nothing(
    kind, channels, neutral,
):
    doc = _doc(kind)
    before = doc.active_layer.pixels.copy()
    snapshot = _flat(128) if neutral == "mid-grey" else _flat((250, 3, 90), alpha=0)
    warp = _warp(doc, snapshot, channels=channels, horizontal=256, vertical=256,
                 sampling=BILINEAR)
    assert warp.mapper is None
    assert apply_displace(doc, warp) is False
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(doc.active_layer.pixels, before)


def test_zero_amounts_are_neutral_whatever_the_map_and_one_axis_can_be_idle():
    doc = _indexed()
    assert _warp(doc, _flat(192), horizontal=0, vertical=0).mapper is None
    # Red and green: a map with no green moves nothing vertically, and an
    # amount with nothing to read is not a reason to render.
    red_only = _flat((192, 128, 128))
    assert (
        _warp(doc, red_only, channels=CHANNELS_RED_GREEN, horizontal=0, vertical=9).mapper is None
    )
    assert _warp(doc, red_only, channels=CHANNELS_RED_GREEN, horizontal=4, vertical=9).mapper


def test_the_fields_are_int16_numerators_and_brightness_shares_one():
    rgba = _noise_map(6, 7).rgba
    fx, fy = displacement_fields(rgba, CHANNELS_BRIGHTNESS)
    assert fx is fy and fx.dtype == np.int16 and fx.shape == (6, 7)
    alpha = rgba[..., 3].astype(np.int64)
    np.testing.assert_array_equal(fx, (luma_levels(rgba[..., :3]) - 128) * alpha)

    red, green = displacement_fields(rgba, CHANNELS_RED_GREEN)
    assert red is not green and red.dtype == green.dtype == np.int16
    np.testing.assert_array_equal(red, (rgba[..., 0].astype(np.int64) - 128) * alpha)
    np.testing.assert_array_equal(green, (rgba[..., 1].astype(np.int64) - 128) * alpha)

    # The ends of the range: black is a whole step, white 127/128 of one.
    ends = displacement_fields(np.array([[[0, 0, 0, 255], [255, 255, 255, 255]]], np.uint8),
                               CHANNELS_BRIGHTNESS)[0]
    assert ends.tolist() == [[-FIELD_SCALE, 127 * 255]]
    with pytest.raises(ValueError):
        displacement_fields(rgba, "hue")
    with pytest.raises(ValueError):
        displacement_fields(rgba[..., :3], CHANNELS_BRIGHTNESS)


def test_brightness_is_read_in_bands_and_equals_the_whole_read(monkeypatch):
    rgba = _noise_map(9, 16).rgba
    monkeypatch.setattr(core, "BAND_PIXELS", 64)
    seen = []

    def recording(rgb):
        seen.append(rgb.shape[0] * rgb.shape[1])
        return luma_levels(rgb)

    monkeypatch.setattr(core, "luma_levels", recording)
    field = displacement_fields(rgba, CHANNELS_BRIGHTNESS)[0]
    assert len(seen) > 1 and max(seen) <= core.BAND_PIXELS and sum(seen) == 9 * 16
    reference = (luma_levels(rgba[..., :3]) - 128) * rgba[..., 3].astype(np.int64)
    np.testing.assert_array_equal(field, reference)
    # Red and green go through the same bands.
    for read, channel in zip(displacement_fields(rgba, CHANNELS_RED_GREEN), (0, 1)):
        np.testing.assert_array_equal(
            read, (rgba[..., channel].astype(np.int64) - 128) * rgba[..., 3])
    # A map wider than a band still makes progress, one row at a time.
    seen.clear()
    wide = _noise_map(2, 100).rgba
    displacement_fields(wide, CHANNELS_BRIGHTNESS)
    assert seen == [100, 100]


# Which way, and how far.


@pytest.mark.parametrize("kind", ["indexed", "truecolour"])
def test_white_moves_pixels_right_and_down_black_the_other_way(kind):
    def result(snapshot, **settings):
        doc = _doc(kind)
        before = doc.active_layer.pixels.copy()
        assert _run(doc, snapshot, **settings) is True
        return before, doc.active_layer.pixels

    light, dark = _flat(192), _flat(64)
    for snapshot, amount, shift in ((light, 4, 2), (dark, 4, -2), (light, -4, -2), (dark, -4, 2)):
        before, after = result(snapshot, horizontal=amount, vertical=0)
        np.testing.assert_array_equal(after, _shifted(before, dx=shift))
        before, after = result(snapshot, horizontal=0, vertical=amount)
        np.testing.assert_array_equal(after, _shifted(before, dy=shift))

    # One field drives both axes in Brightness; red and green drive one each.
    before, after = result(_flat(192), horizontal=4, vertical=4)
    np.testing.assert_array_equal(after, _shifted(before, dx=2, dy=2))
    before, after = result(_flat((192, 64, 7)), channels=CHANNELS_RED_GREEN,
                           horizontal=4, vertical=4)
    np.testing.assert_array_equal(after, _shifted(before, dx=2, dy=-2))


def test_a_map_pixels_alpha_weighs_its_shift():
    doc = _indexed()
    before = doc.active_layer.pixels.copy()
    # Half a step at a fifth of the alpha, of 20 px: two columns.
    assert _run(doc, _flat(192, alpha=51), horizontal=20, vertical=0)
    np.testing.assert_array_equal(doc.active_layer.pixels, _shifted(before, dx=2))


# How the map lies over the canvas.


def _row_offsets(fit, width=8):
    """The horizontal offset, in steps, a 2x1 light-then-dark map gives each column."""
    rgba = np.array([[[192, 192, 192, 255], [64, 64, 64, 255]]], dtype=np.uint8)
    fx, fy = displacement_fields(rgba, CHANNELS_BRIGHTNESS)
    mapper = displace_mapper(fx, fy, Size(width, 3), 2, 0, fit)
    x = np.arange(width)[None, :] + 0.5
    y = np.arange(3)[:, None] + 0.5
    u, v = mapper(x, y)
    assert v is y
    return np.broadcast_to(x - u, (3, width))[1]


def test_stretch_scales_the_map_over_the_canvas_and_tile_repeats_it():
    stretched = _row_offsets(FIT_STRETCH)
    # Pure left, pure right, and blends between the two map pixels' centres.
    assert stretched.tolist() == [1, 1, 0.75, 0.25, -0.25, -0.75, -1, -1]
    tiled = _row_offsets(FIT_TILE)
    assert tiled.tolist() == [1, -1, 1, -1, 1, -1, 1, -1]


def test_a_tiled_checker_alternates_per_pixel_without_blending_across_the_wrap():
    doc = _indexed()
    before = doc.active_layer.pixels.copy()
    checker = np.empty((2, 2, 4), dtype=np.uint8)
    checker[...] = 255
    checker[..., :3] = np.array([[192, 64], [64, 192]], dtype=np.uint8)[..., None]
    assert _run(doc, SourceSnapshot(rgba=checker), horizontal=4, vertical=0, fit=FIT_TILE)
    y, x = np.mgrid[0:8, 0:8]
    shift = np.where((x + y) % 2 == 0, 2, -2)
    np.testing.assert_array_equal(doc.active_layer.pixels, before[y, np.clip(x - shift, 0, 7)])


def test_a_field_read_at_pixel_centres_is_exact_and_past_the_edge_wraps_or_clamps():
    field = np.array([[-32640, 7, 32385], [1, -1, 0]], dtype=np.int16)
    x = np.arange(-1, 4)[None, :] + 0.5
    y = np.arange(-1, 3)[:, None] + 0.5
    np.testing.assert_array_equal(
        sample_field(field, x, y, wrap=True), field[np.ix_([1, 0, 1, 0], [2, 0, 1, 2, 0])])
    np.testing.assert_array_equal(
        sample_field(field, x, y, wrap=False), field[np.ix_([0, 0, 1, 1], [0, 0, 1, 2, 2])])
    # Between centres it interpolates, and across the wrap it meets the far side.
    assert sample_field(field, 1.0, 0.5, wrap=False) == (-32640 + 7) / 2
    assert sample_field(field, 0.0, 0.5, wrap=True) == (32385 - 32640) / 2
    assert sample_field(field, 0.0, 0.5, wrap=False) == -32640


def _oracle(pixels, fields, settings, edge, clear):
    """Nearest displacement one pixel at a time, in plain Python."""
    fx, fy = fields
    h, w = pixels.shape[:2]
    mh, mw = fx.shape
    wrap = settings.fit == FIT_TILE

    def tap(i, size):
        return i % size if wrap else min(max(i, 0), size - 1)

    def read(field, mu, mv):
        cu, cv = mu - 0.5, mv - 0.5
        x0, y0 = int(np.floor(cu)), int(np.floor(cv))
        tx, ty = cu - x0, cv - y0
        rows = [int(field[tap(y0 + j, mh), tap(x0, mw)]) * (1 - tx)
                + int(field[tap(y0 + j, mh), tap(x0 + 1, mw)]) * tx for j in (0, 1)]
        return rows[0] * (1 - ty) + rows[1] * ty

    def remap(i, size):
        if edge is EdgeBehaviour.CLAMP:
            return min(max(i, 0), size - 1)
        if edge is EdgeBehaviour.WRAP:
            return i % size
        if edge is EdgeBehaviour.MIRROR:
            period = 2 * (size - 1)
            folded = i % period
            return folded if folded < size else period - folded
        return i if 0 <= i < size else None

    out = np.empty_like(pixels)
    for row in range(h):
        for col in range(w):
            x, y = col + 0.5, row + 0.5
            mu, mv = (x, y) if wrap else (x * mw / w, y * mh / h)
            u = x - settings.horizontal * read(fx, mu, mv) / FIELD_SCALE
            v = y - settings.vertical * read(fy, mu, mv) / FIELD_SCALE
            sx, sy = remap(int(np.floor(u)), w), remap(int(np.floor(v)), h)
            out[row, col] = clear if sx is None or sy is None else pixels[sy, sx]
    return out


@pytest.mark.parametrize("fit", [FIT_STRETCH, FIT_TILE])
@pytest.mark.parametrize("channels", [CHANNELS_BRIGHTNESS, CHANNELS_RED_GREEN])
def test_an_indexed_result_equals_the_scalar_oracle_on_every_edge(fit, channels):
    wrong = []
    for seed in range(4):
        for edge in EdgeBehaviour:
            doc = _indexed(7, 9, seed=seed)
            before = doc.active_layer.pixels.copy()
            snapshot = _noise_map(4, 3, seed=seed + 20)
            settings = Settings(channels=channels, horizontal=5, vertical=-7, fit=fit,
                                edge=edge.value)
            fields = map_fields(snapshot, channels)
            apply_displace(doc, displace_warp(doc, fields, settings))
            expected = _oracle(before, fields, settings, edge, CLEAR)
            if not np.array_equal(doc.active_layer.pixels, expected):
                wrong.append((seed, edge.value))
    assert not wrong


# The document half: it is the Distort write.


@pytest.mark.parametrize("edge", [edge.value for edge in EdgeBehaviour])
def test_indexed_output_holds_only_source_indices_and_the_clear_one(edge):
    doc = _indexed()
    source = set(np.unique(doc.active_layer.pixels).tolist())
    assert CLEAR not in source, "the premise"
    # A map on another palette entirely: only its colours are read.
    foreign = _noise_map(5, 6)
    snapshot = SourceSnapshot(
        rgba=foreign.rgba, indices=np.zeros((5, 6), dtype=np.uint8),
        palette_entries=np.full((3, 4), 77, dtype=np.uint8),
    )
    assert _run(doc, snapshot, horizontal=40, vertical=40, edge=edge, sampling=SUPERSAMPLE)
    after = set(np.unique(doc.active_layer.pixels).tolist())
    assert after <= source | ({CLEAR} if edge == "transparent" else set())
    if edge == "transparent":
        assert CLEAR in after, "the premise: reads past the canvas happened"


def test_transparent_falls_back_to_clamp_on_a_palette_with_no_clear_entry():
    doc = _indexed(clear=False)
    assert doc.palette.transparent_index is None
    warp = _warp(doc, _flat(192), edge="transparent", sampling=BILINEAR)
    assert warp.edge is EdgeBehaviour.CLAMP and warp.sampling == NEAREST
    assert warp.clear_index is None
    assert _warp(_indexed(), _flat(192), edge="transparent").clear_index == CLEAR
    truecolour = _warp(_rgba(), _flat(192), edge="transparent", sampling=BILINEAR)
    assert truecolour.edge is EdgeBehaviour.TRANSPARENT and truecolour.sampling == BILINEAR


@pytest.mark.parametrize("kind", ["indexed", "truecolour"])
@pytest.mark.parametrize("fit", [FIT_STRETCH, FIT_TILE])
def test_a_stepped_off_origin_window_is_a_stride_of_the_whole_and_a_selection_only_masks(
    kind, fit,
):
    # Wider than one 128-sample tile, so the map must line up across tiles.
    h, w = 140, 150
    snapshot = _noise_map(24, 20)
    settings = dict(horizontal=9, vertical=-6, fit=fit, edge="wrap", sampling=BILINEAR)

    plain = _doc(kind, h=h, w=w)
    before = plain.active_layer.pixels.copy()
    assert _run(plain, snapshot, **settings)
    unselected = plain.active_layer.pixels

    doc = _doc(kind, h=h, w=w)
    area = Rect(13, 7, 131, 126)
    doc.selection = Selection.from_rect(area)
    render = warp_preview(doc, _warp(doc, snapshot, **settings))
    # Rendered before the apply, which writes into the pixels a preview reads.
    windows = [(rect, step, render(rect, step)) for rect, step in (
        (Rect(5, 3, 140, 133), 3), (Rect(126, 120, 20, 17), 1), (Rect(2, 1, 147, 138), 5))]
    assert _run(doc, snapshot, **settings)
    whole = doc.active_layer.pixels
    inside = np.zeros((h, w), dtype=bool)
    inside[area.slices()] = True
    np.testing.assert_array_equal(whole[~inside], before[~inside])
    np.testing.assert_array_equal(whole[inside], unselected[inside])
    assert (whole[inside] != before[inside]).any()

    for rect, step, shown in windows:
        np.testing.assert_array_equal(shown, whole[rect.slices()][::step, ::step])


def test_the_map_is_a_snapshot_a_later_edit_to_its_layer_changes_nothing():
    doc = _rgba()
    light = np.full((8, 8, 4), 255, dtype=np.uint8)
    light[..., :3] = 192
    doc.layers.append(Layer(pixels=light, name="Map"))
    before = doc.active_layer.pixels.copy()
    snapshot = snapshot_layer(doc, doc.layers[1])
    # Edited before the fields are read, or they would be the copy under test.
    doc.layers[1].pixels[..., :3] = 64
    assert apply_displace(doc, _warp(doc, snapshot, horizontal=4, vertical=0))
    np.testing.assert_array_equal(doc.active_layer.pixels, _shifted(before, dx=2))


def test_an_apply_is_one_undo_step_and_a_refusing_layer_raises():
    doc = _indexed()
    before = doc.active_layer.pixels.copy()
    assert _run(doc, _flat(192), horizontal=4, vertical=0)
    assert [item.description for item in doc.history.undo_items()] == [DESCRIPTION]
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, before)

    doc.active_layer.locked = True
    with pytest.raises(ValueError, match="locked"):
        _run(doc, _flat(192))
    np.testing.assert_array_equal(doc.active_layer.pixels, before)


def test_a_cancel_raised_before_the_write_leaves_the_layer_alone():
    doc = _indexed()
    before = doc.active_layer.pixels.copy()
    calls = []

    def before_write():
        calls.append(doc.active_layer.pixels.copy())
        raise Cancelled

    with pytest.raises(Cancelled):
        apply_displace(doc, _warp(doc, _flat(192)), before_write=before_write)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], before)
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert not doc.history.undo_items()


def test_settings_default_to_the_schema_and_clamp_through_it():
    assert Settings() == settings_from({})
    assert [option.name for option in OPTIONS] == list(Settings.__dataclass_fields__)
    clamped = settings_from({"horizontal": 9999, "vertical": -9999})
    amounts = {option.name: option for option in OPTIONS}
    assert clamped.horizontal == amounts["horizontal"].maximum
    assert clamped.vertical == amounts["vertical"].minimum
