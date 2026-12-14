"""Auto Contrast: one stretch for all three channels, from their pooled
0.5 and 99.5 percentile levels, so the image keeps its colour."""

from __future__ import annotations

import colorsys

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.histogram import channel_histograms
from daubed.core.layer import Layer, PixelKind
from daubed.core.levels import (
    CHANNELS,
    IDENTITY_LUTS,
    KNOBS,
    auto_contrast_values,
    default_values,
    luts_from_values,
)
from daubed.core.selection import Selection
from daubed.ops.auto_contrast import AutoContrastOperation
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
from tests.ops_fixtures import indexed_doc


def _document(rgb: np.ndarray) -> Document:
    h, w = rgb.shape[:2]
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = rgb
    pixels[:, :, 3] = 255
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _tinted() -> np.ndarray:
    """A dark red ramp: every pixel `k * (1.0, 0.45, 0.3)` for k in 40..160,
    the shape of the corpus's tinted sprites that per-channel Auto turns grey."""
    k = np.tile(np.arange(40, 161, dtype=np.float64), (8, 1))
    rgb = np.stack([k * 1.0, k * 0.45, k * 0.3], axis=-1)
    return np.floor(rgb + 0.5).astype(np.uint8)


def _mean_hue_degrees(rgb: np.ndarray) -> float:
    r, g, b = (rgb.reshape(-1, 3).mean(axis=0) / 255.0).tolist()
    return colorsys.rgb_to_hsv(r, g, b)[0] * 360.0


def test_one_table_for_every_channel_keeps_the_hue_and_widens_the_range():
    """Positive control: swap `auto_contrast_values` for `auto_values` and the
    hue assertion goes red (each channel stretched alone turns the red grey)."""
    rgb = _tinted()
    values = auto_contrast_values(channel_histograms(_document(rgb)))
    luts = luts_from_values(values)
    after = np.stack([luts[c][rgb[..., c]] for c in range(3)], axis=-1)

    assert np.array_equal(luts[0], luts[1]) and np.array_equal(luts[1], luts[2])
    assert abs(_mean_hue_degrees(after) - _mean_hue_degrees(rgb)) < 1.0
    assert int(after.max()) - int(after.min()) > int(rgb.max()) - int(rgb.min())


def test_only_the_masters_input_points_move():
    values = auto_contrast_values(channel_histograms(_document(_tinted())))

    assert set(values) == {f"{c}_{k}" for c in CHANNELS for k in KNOBS}
    moved = {name for name, value in values.items() if value != default_values()[name]}
    assert moved == {"rgb_in_black", "rgb_in_white"}
    assert values["rgb_in_black"] < 40 and values["rgb_in_white"] > 150


def test_a_solid_colour_and_an_empty_histogram_keep_identity():
    """Revert the guard, and a solid grey's table steps it to black."""
    solid = np.zeros((3, 256), dtype=np.int64)
    solid[:, 128] = 100
    for histograms in (solid, np.zeros((3, 256), dtype=np.int64)):
        values = auto_contrast_values(histograms)
        np.testing.assert_array_equal(luts_from_values(values), IDENTITY_LUTS)


def test_a_solid_colour_document_is_a_no_op():
    document = _document(np.full((4, 4, 3), 128, dtype=np.uint8))

    assert AutoContrastOperation().apply(document, {}) is False
    assert document.history.undo_items() == ()


def test_an_indexed_apply_recolours_only_the_palettes_rgb():
    """The fixture's transparent index is 4, not 0: alpha, `trns_length`,
    palette length and every index survive, in one step."""
    document = indexed_doc()
    palette = document.palette
    pixels = document.layers[0].pixels.copy()

    assert AutoContrastOperation().apply(document, {}) is True

    after = document.palette
    assert not np.array_equal(after.entries[:, :3], palette.entries[:, :3])
    np.testing.assert_array_equal(after.alphas, palette.alphas)
    assert (len(after), after.trns_length) == (len(palette), palette.trns_length)
    np.testing.assert_array_equal(document.layers[0].pixels, pixels)
    assert [item.description for item in document.history.undo_items()] == ["Auto Contrast"]


def test_a_selection_is_both_what_is_measured_and_what_changes():
    """Grey 10 outside the selected tinted ramp: measured, it would pull the
    black point to 10; written, it would go to 0."""
    rgb = np.full((12, 121, 3), 10, dtype=np.uint8)
    rgb[2:10] = _tinted()
    document = _document(rgb)
    inside = Rect(0, 2, 121, 8)
    document.selection = Selection.from_rect(inside)
    before = document.layers[0].pixels.copy()

    assert AutoContrastOperation().apply(document, {}) is True

    after = document.layers[0].pixels
    outside = np.ones(after.shape[:2], dtype=bool)
    outside[inside.slices()] = False
    np.testing.assert_array_equal(after[outside], before[outside])
    assert int(after[5, :, 2].min()) == 0


def test_the_preview_is_the_commit():
    document = _document(_tinted())
    shown = AutoContrastOperation().preview_transform({}, document)(
        document.layers[0].pixels[:, :, :3]
    )

    AutoContrastOperation().apply(document, {})

    np.testing.assert_array_equal(shown, document.layers[0].pixels[:, :, :3])


def test_the_menu_row_greys_on_an_indexed_selection(window):
    action = window._operation_actions["auto_contrast"]
    window._document = _document(_tinted())
    window._update_document_actions()
    assert action.isEnabled() is True

    indexed = indexed_doc()
    indexed.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = indexed
    window._update_document_actions()
    assert action.isEnabled() is False
    assert action.statusTip() == SELECTION_ON_INDEXED_REASON
