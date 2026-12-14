"""Auto Level: each channel stretched between its 0.5 and 99.5 percentile
levels, through the Levels maths.

Every assertion here is a literal, so a formula that drifts cannot carry its
own expected value along with it.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.histogram import channel_histograms, mean_level
from daubed.core.layer import Layer, PixelKind
from daubed.core.levels import (
    CHANNELS,
    DEFAULTS,
    IDENTITY_LUTS,
    KNOBS,
    auto_values,
    luts_from_values,
)
from daubed.core.selection import Selection
from daubed.ops.auto_level import AutoLevelMidtonesOperation, AutoLevelOperation
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
from tests.ops_fixtures import indexed_doc


def _histograms(red=None, green=None, blue=None) -> np.ndarray:
    """`(3, 256)` counts from `{level: count}` per channel, empty if None."""
    out = np.zeros((3, 256), dtype=np.int64)
    for row, counts in enumerate((red, green, blue)):
        for level, count in (counts or {}).items():
            out[row, level] = count
    return out


#: 1000 samples: one at each extreme, the rest split between 50 and 200.
OUTLIERS = {0: 1, 50: 499, 200: 499, 255: 1}


def test_single_outliers_are_clipped_rather_than_taken_as_the_range():
    """Revert: take the channel's minimum and maximum, which gives 0 and 255."""
    values = auto_values(_histograms(red=OUTLIERS))

    assert (values["red_in_black"], values["red_in_white"]) == (50, 200)


def test_a_solid_channel_keeps_its_identity_points():
    """Revert the degenerate guard, and 128's table is a step that sends 128
    itself to 0."""
    values = auto_values(_histograms(red={128: 500}))

    assert (values["red_in_black"], values["red_in_white"]) == (0, 255)
    assert luts_from_values(values)[0][128] == 128


def test_an_empty_channel_keeps_its_defaults_and_does_not_raise():
    values = auto_values(_histograms())

    assert values == auto_values(_histograms(red={}, green={}, blue={}))
    assert all(values[f"{c}_in_black"] == 0 for c in ("red", "green", "blue"))
    assert all(values[f"{c}_in_white"] == 255 for c in ("red", "green", "blue"))


def test_a_channel_already_spanning_the_range_is_left_as_the_identity():
    """More than 0.5 % of the samples sit at each end. A plain 0..255 ramp
    would not do: one sample per level gives 1 and 254 under this rule, and
    that one-level clip of a gradient is standard Auto Level behaviour."""
    full = {level: 1 for level in range(256)}
    full[0] = full[255] = 10
    histograms = _histograms(red=full, green=full, blue=full)

    np.testing.assert_array_equal(luts_from_values(auto_values(histograms)), IDENTITY_LUTS)


def test_a_plain_ramp_clips_one_level_at_each_end():
    ramp = {level: 1 for level in range(256)}
    values = auto_values(_histograms(red=ramp))

    assert (values["red_in_black"], values["red_in_white"]) == (1, 254)


def test_each_channel_is_stretched_on_its_own_and_the_master_stays_put():
    values = auto_values(_histograms(red={20: 50, 120: 50}, blue={90: 50, 240: 50}))

    assert (values["red_in_black"], values["red_in_white"]) == (20, 120)
    assert (values["blue_in_black"], values["blue_in_white"]) == (90, 240)
    assert (values["green_in_black"], values["green_in_white"]) == (0, 255)
    assert {knob: values[f"rgb_{knob}"] for knob in KNOBS} == DEFAULTS


def test_every_knob_is_present_and_gamma_is_never_moved():
    """The whole twenty-key dict, so Auto replaces the Levels state outright.
    And a literal table entry between the points: 125 maps to
    `(125 - 50) / 150 * 255 = 127.5`, rounded half up to 128. A gamma derived
    from the mean would move it."""
    values = auto_values(_histograms(red=OUTLIERS))

    assert set(values) == {f"{c}_{k}" for c in CHANNELS for k in KNOBS}
    assert all(values[f"{c}_gamma"] == 1.0 for c in CHANNELS)
    assert luts_from_values(values)[0][125] == 128


# ----------------------------------------------------------------------
# The operation
# ----------------------------------------------------------------------


def _grey_document(values: np.ndarray, alpha: np.ndarray | None = None) -> Document:
    """A truecolour document whose every pixel is the grey `values[y, x]`."""
    h, w = values.shape
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = values[:, :, None]
    pixels[:, :, 3] = 255 if alpha is None else alpha
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


#: 10 rows of an opaque 60..180 ramp, every level at 10 of 1210 samples, so
#: more than 0.5 % sit at each end and the points land exactly on 60 and 180.
RAMP_60_180 = np.tile(np.arange(60, 181, dtype=np.uint8), (10, 1))


def test_an_indexed_apply_recolours_only_the_palettes_rgb():
    """Guard: palette space is `apply_rgb_transform`'s. The fixture's
    transparent index is 4, not 0; the alpha column, `trns_length`, the
    palette's length and every index survive, in one step named Auto Level."""
    document = indexed_doc()
    palette = document.palette
    pixels = document.layers[0].pixels.copy()

    assert AutoLevelOperation().apply(document, {}) is True

    after = document.palette
    assert not np.array_equal(after.entries[:, :3], palette.entries[:, :3])
    np.testing.assert_array_equal(after.alphas, palette.alphas)
    assert (len(after), after.trns_length) == (len(palette), palette.trns_length)
    np.testing.assert_array_equal(document.layers[0].pixels, pixels)
    assert [item.description for item in document.history.undo_items()] == ["Auto Level"]


def test_junk_colour_under_transparent_pixels_does_not_move_the_points():
    """Rows of alpha-0 pixels holding 0 and 255 above and below an opaque
    60..180 ramp. The revert target is the histogram's own `alpha > 0`
    filter, which Auto Level inherits: without it the junk rows put the points
    at 0 and 255. The commit still rewrites that hidden RGB, as every
    adjustment does; only the measurement leaves it out."""
    values = np.vstack(
        [np.zeros((2, 121), np.uint8), RAMP_60_180, np.full((2, 121), 255, np.uint8)]
    )
    alpha = np.zeros(values.shape, dtype=np.uint8)
    alpha[2:12] = 255
    document = _grey_document(values, alpha)

    points = auto_values(channel_histograms(document))

    assert (points["red_in_black"], points["red_in_white"]) == (60, 180)


def test_a_selection_is_both_what_is_measured_and_what_changes():
    """Grey 30 above and below the selected ramp: measured, it would pull the
    black point down to 30, and written, it would go to 0."""
    values = np.full((14, 121), 30, dtype=np.uint8)
    values[2:12] = RAMP_60_180
    document = _grey_document(values)
    inside = Rect(0, 2, 121, 10)
    document.selection = Selection.from_rect(inside)
    before = document.layers[0].pixels.copy()

    assert AutoLevelOperation().apply(document, {}) is True

    after = document.layers[0].pixels
    outside = np.ones(after.shape[:2], dtype=bool)
    outside[inside.slices()] = False
    np.testing.assert_array_equal(after[outside], before[outside])
    row = after[5, :, 0]
    assert (row[0], row[-1]) == (0, 255)


def test_a_solid_colour_is_a_no_op():
    document = _grey_document(np.full((4, 4), 128, dtype=np.uint8))

    assert AutoLevelOperation().apply(document, {}) is False
    assert document.history.undo_items() == ()


def test_an_image_already_spanning_the_range_is_a_no_op():
    values = np.tile(np.arange(256, dtype=np.uint8), (2, 1))
    values[:, :10] = 0
    values[:, -10:] = 255
    document = _grey_document(values)

    assert AutoLevelOperation().apply(document, {}) is False
    assert document.history.undo_items() == ()


def test_the_preview_is_the_commit():
    document = _grey_document(RAMP_60_180)
    preview = AutoLevelOperation().preview_transform({}, document)
    shown = preview(document.layers[0].pixels[:, :, :3])

    AutoLevelOperation().apply(document, {})

    np.testing.assert_array_equal(shown, document.layers[0].pixels[:, :, :3])


@pytest.mark.parametrize("name", ["auto_level", "auto_level_midtones"])
def test_the_menu_row_is_live_on_truecolour_and_greyed_on_an_indexed_selection(window, name):
    action = window._operation_actions[name]
    document = _grey_document(RAMP_60_180)
    document.selection = Selection.from_rect(Rect(0, 0, 4, 4))
    window._document = document
    window._update_document_actions()
    assert action.isEnabled() is True

    indexed = indexed_doc()
    indexed.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = indexed
    window._update_document_actions()
    assert action.isEnabled() is False
    assert action.statusTip() == SELECTION_ON_INDEXED_REASON


# ----------------------------------------------------------------------
# Auto Level and Midtones
# ----------------------------------------------------------------------

#: A dark-skewed grey channel: ends 30 and 140 under the 0.5 % rule, mean
#: 68.96 (69 as a level), median 45. Gamma `ln 0.5 / ln(39 / 110)` is 0.6685.
DARK_SKEW = {30: 10, 45: 652, 100: 200, 140: 138}

#: The same with 0.3 % outliers at each extreme, which the 0.5 % rule clips.
#: Their pull on the mean leaves it at 69.31, still 69 as a level.
DARK_SKEW_OUTLIERS = {0: 3, **DARK_SKEW, 255: 3}


def _grey(counts) -> np.ndarray:
    return _histograms(red=counts, green=counts, blue=counts)


def test_mean_level_rounds_half_up_and_is_none_with_no_samples():
    assert mean_level(_histograms(red=DARK_SKEW)[0]) == 69
    assert mean_level(_histograms(red={10: 1, 11: 1})[0]) == 11
    assert mean_level(np.zeros(256, dtype=np.int64)) is None


def test_midtones_sets_each_channels_gamma_to_land_its_mean_on_grey():
    """Literal from the formula on a dark image's shape: below 1, so it
    brightens. Revert to the median (45): the gamma comes out about 0.35."""
    values = auto_values(_grey(DARK_SKEW), midtones=True)

    for channel in ("red", "green", "blue"):
        assert values[f"{channel}_in_black"] == 30
        assert values[f"{channel}_in_white"] == 140
        assert values[f"{channel}_gamma"] == 0.6685
    assert {knob: values[f"rgb_{knob}"] for knob in KNOBS} == DEFAULTS


def test_midtones_ignores_the_clipped_outliers_when_setting_the_ends():
    """Revert the ends to the channel's minimum and maximum: 0 and 255, and
    the gamma comes out about 0.53."""
    values = auto_values(_grey(DARK_SKEW_OUTLIERS), midtones=True)

    assert (values["red_in_black"], values["red_in_white"]) == (30, 140)
    assert values["red_gamma"] == 0.6685


def test_a_centred_mean_keeps_gamma_one_and_matches_auto_level():
    histograms = _grey({50: 500, 150: 500})

    values = auto_values(histograms, midtones=True)

    assert all(values[f"{c}_gamma"] == 1.0 for c in ("red", "green", "blue"))
    assert values == auto_values(histograms)


def test_the_gamma_clamps_at_ten_and_the_low_end_reaches_its_literal():
    """A mean one level below the top of 0..255 asks for about 176, clamped
    to 10. The low clamp is out of reach from whole levels: a mean one level
    above the bottom gives 0.1251, so that literal is pinned instead."""
    high = auto_values(_histograms(red={0: 11, 255: 1989}), midtones=True)
    low = auto_values(_histograms(red={0: 1989, 255: 11}), midtones=True)

    assert (high["red_in_black"], high["red_in_white"], high["red_gamma"]) == (0, 255, 10.0)
    assert (low["red_in_black"], low["red_in_white"], low["red_gamma"]) == (0, 255, 0.1251)


@pytest.mark.parametrize(
    "counts",
    [
        # Ends 50 and 100, mean exactly 50: on the black point.
        {0: 5, 50: 990, 100: 5},
        # Ends 50 and 100, mean 99.7, 100 as a level: on the white point.
        {50: 6, 100: 994},
    ],
)
def test_a_mean_on_an_end_keeps_gamma_one(counts):
    """Revert the `low < mid < high` guard and both clamp to 0.1: the log of
    0 on the black point, a division by the log of 1 on the white."""
    values = auto_values(_histograms(red=counts), midtones=True)

    assert values["red_in_black"] < values["red_in_white"]
    assert values["red_gamma"] == 1.0


def test_midtones_keeps_the_shared_guard_on_a_solid_and_an_empty_channel():
    np.testing.assert_array_equal(
        luts_from_values(auto_values(_histograms(red={128: 500}), midtones=True)),
        IDENTITY_LUTS,
    )
    assert auto_values(_histograms(), midtones=True) == auto_values(_histograms())


#: 16 rows of a grey ramp from 30 to 140 along a square, so most pixels are
#: dark like `DARK_SKEW`'s and every channel's gamma comes out below 1.
DARK_RAMP = np.tile(
    np.floor(30 + 110 * (np.arange(111) / 110.0) ** 2 + 0.5).astype(np.uint8), (16, 1)
)


def test_the_midtones_command_applies_the_derived_gammas():
    """The command applies `auto_values(midtones=True)`, not Auto Level's
    pixels: the gammas are not 1. The formula itself is pinned by the literal
    gamma tests above."""
    document = _grey_document(DARK_RAMP)
    values = auto_values(channel_histograms(document), midtones=True)
    assert values["red_gamma"] < 1.0
    levels = {f"{c}_{k}": values[f"{c}_{k}"] for c in ("red", "green", "blue") for k in KNOBS}
    expected = luts_from_values(levels)[0][DARK_RAMP]
    plain = _grey_document(DARK_RAMP)
    AutoLevelOperation().apply(plain, {})

    assert AutoLevelMidtonesOperation().apply(document, {}) is True

    np.testing.assert_array_equal(document.layers[0].pixels[:, :, 0], expected)
    assert not np.array_equal(document.layers[0].pixels, plain.layers[0].pixels)
    assert [item.description for item in document.history.undo_items()] == [
        "Auto Level and Midtones"
    ]


def test_an_indexed_midtones_apply_recolours_only_the_palettes_rgb():
    """The fixture's transparent index is 4, not 0; the alpha column,
    `trns_length`, the palette's length and every index survive."""
    document = indexed_doc()
    palette = document.palette
    pixels = document.layers[0].pixels.copy()
    assert any(
        auto_values(channel_histograms(document), midtones=True)[f"{c}_gamma"] != 1.0
        for c in ("red", "green", "blue")
    )

    assert AutoLevelMidtonesOperation().apply(document, {}) is True

    after = document.palette
    assert not np.array_equal(after.entries[:, :3], palette.entries[:, :3])
    np.testing.assert_array_equal(after.alphas, palette.alphas)
    assert (len(after), after.trns_length) == (len(palette), palette.trns_length)
    np.testing.assert_array_equal(document.layers[0].pixels, pixels)
    assert [item.description for item in document.history.undo_items()] == [
        "Auto Level and Midtones"
    ]


def test_a_midtones_selection_is_both_what_is_measured_and_what_changes():
    """Grey 200 above and below the selected ramp: measured, it would move
    the white point and the mean, and written, it would change."""
    values = np.full((20, 111), 200, dtype=np.uint8)
    values[2:18] = DARK_RAMP
    document = _grey_document(values)
    inside = Rect(0, 2, 111, 16)
    document.selection = Selection.from_rect(inside)
    before = document.layers[0].pixels.copy()
    alone = _grey_document(DARK_RAMP)
    AutoLevelMidtonesOperation().apply(alone, {})

    assert AutoLevelMidtonesOperation().apply(document, {}) is True

    after = document.layers[0].pixels
    outside = np.ones(after.shape[:2], dtype=bool)
    outside[inside.slices()] = False
    np.testing.assert_array_equal(after[outside], before[outside])
    np.testing.assert_array_equal(after[2:18], alone.layers[0].pixels)


def test_the_midtones_preview_is_the_commit():
    document = _grey_document(DARK_RAMP)
    preview = AutoLevelMidtonesOperation().preview_transform({}, document)
    shown = preview(document.layers[0].pixels[:, :, :3])

    AutoLevelMidtonesOperation().apply(document, {})

    np.testing.assert_array_equal(shown, document.layers[0].pixels[:, :, :3])


def test_midtones_on_a_solid_colour_is_a_no_op():
    document = _grey_document(np.full((4, 4), 128, dtype=np.uint8))

    assert AutoLevelMidtonesOperation().apply(document, {}) is False
    assert document.history.undo_items() == ()
