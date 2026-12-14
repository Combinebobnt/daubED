"""Every pointwise operation's preview equals its commit.

The oracle `core/preview.py`'s own tests run against a hand-built transform,
run here against each real registered operation: build the spec through
`preview_for`, render it, apply the operation to a fresh copy, flatten that,
and require the two to be identical. Truecolour runs over two blended layers,
with and without a selection; indexed runs over two layers whose palette puts
the transparent index at 4, not 0.
"""

from __future__ import annotations

import numpy as np
import pytest
from ops_fixtures import (
    adversarial_palette,
    half_feathered_selection,
    indexed_doc,
    multi_layer_rgba_doc,
)

from daubed.core.document import Document
from daubed.core.flatten import flatten_indices, flatten_rgba
from daubed.core.geometry import Rect
from daubed.core.layer import Layer
from daubed.core.metallize import MATERIALS
from daubed.core.preview import TransformPreview, preview_for, previewed_indices, previewed_window
from daubed.core.selection import Selection
from daubed.core.tone_curve import ALPHA_MODE, default_curves
from daubed.ops.alpha_threshold import AlphaThresholdOperation
from daubed.ops.black_and_white import BlackAndWhiteOperation
from daubed.ops.brightness_contrast import BrightnessContrastOperation
from daubed.ops.color_balance import ColorBalanceOperation
from daubed.ops.colorize import ColorizeOperation
from daubed.ops.curves import CurvesOperation
from daubed.ops.gradient_map import GradientMapOperation
from daubed.ops.hue_saturation import HueSaturationOperation
from daubed.ops.invert import InvertOperation
from daubed.ops.json_op import _build_class
from daubed.ops.levels import LevelsOperation
from daubed.ops.metallize import MetallizeOperation
from daubed.ops.posterize import PosterizeOperation
from daubed.ops.quantize import QuantizeOperation
from daubed.ops.sepia import SepiaOperation
from daubed.ops.set_alpha_max import SetAlphaMaxOperation
from daubed.ops.tint import TintOperation
from daubed.render.compositor import document_fingerprint

W, H = 8, 6
RECTS = {
    "whole": Rect(0, 0, W, H),
    "interior": Rect(2, 1, 3, 3),
    "left_edge": Rect(0, 2, 2, 2),
    "right_edge": Rect(6, 2, 2, 2),
    "top_edge": Rect(3, 0, 2, 2),
    "bottom_edge": Rect(3, 4, 2, 2),
    "one_by_one": Rect(4, 3, 1, 1),
    "straddles_selection": Rect(1, 1, 4, 3),
    "outside_selection": Rect(0, 0, 2, 2),
}
SELECTION = Selection.from_rect(Rect(3, 2, 3, 3))
#: Coverage 128 in its left column, 64 along its bottom row, 255 elsewhere.
FEATHERED = half_feathered_selection(Rect(3, 2, 3, 3))

EXPRESSION_ADDON = {
    "name": "test_lift",
    "title": "Test Lift",
    "status_tip": "Adds a lift to red.",
    "kind": "expression",
    "parameters": [
        {"type": "int", "name": "lift", "minimum": 0, "maximum": 40, "default": 10}
    ],
    "expressions": {"r": "r + lift", "g": "g", "b": "b - lift"},
}
LUT_ADDON = {
    "name": "test_lut",
    "title": "Test LUT",
    "status_tip": "Crushes the shadows.",
    "kind": "lut",
    "points": [[0, 0], [64, 16], [255, 255]],
}


def _curve(mode, **curves):
    channels = default_curves()
    channels.update(curves)
    return {"curve": {"mode": mode, "style": "spline", "channels": channels}}


DARKEN = ((0, 0), (128, 64), (255, 255))

#: Master plus edits in three ranges, one with moved bounds. The indexed
#: fixture's palette is low-chroma blue, so Blues is the range that reaches it.
HUE_SATURATION_RANGES = {
    "hue": 10,
    "reds_hue": 60,
    "blues_saturation": -50,
    "blues_core_start": 200,
    "greens_lightness": 20,
}

#: `(id, operation factory, values)`. The zero-valued rows are where `apply`
#: records nothing, so their preview has to be the unchanged image.
COLOUR_CASES = [
    ("black_and_white", BlackAndWhiteOperation, {}),
    ("invert", InvertOperation, {}),
    ("brightness_contrast", BrightnessContrastOperation, {"brightness": 30, "contrast": -40}),
    ("brightness_contrast_noop", BrightnessContrastOperation, {"brightness": 0, "contrast": 0}),
    (
        "color_balance",
        ColorBalanceOperation,
        {"range": "midtones", "cyan_red": 40, "magenta_green": -25, "yellow_blue": 60},
    ),
    (
        "color_balance_shadows_loose",
        ColorBalanceOperation,
        {"range": "shadows", "cyan_red": -70, "yellow_blue": 35, "preserve_luminosity": False},
    ),
    (
        "color_balance_noop",
        ColorBalanceOperation,
        {"cyan_red": 0, "magenta_green": 0, "yellow_blue": 0},
    ),
    (
        "color_balance_simple",
        ColorBalanceOperation,
        {"method": "simple", "cyan_red": 37, "magenta_green": -51, "yellow_blue": 99},
    ),
    (
        "color_balance_simple_noop",
        ColorBalanceOperation,
        {"method": "simple", "cyan_red": 50, "magenta_green": 50, "yellow_blue": 50},
    ),
    ("colorize", ColorizeOperation, {"hue": 200, "saturation": 70}),
    ("hue_saturation", HueSaturationOperation, {"hue": 45, "saturation": -30, "lightness": 12}),
    ("hue_saturation_noop", HueSaturationOperation, {"hue": 0, "saturation": 0, "lightness": 0}),
    ("hue_saturation_ranges", HueSaturationOperation, HUE_SATURATION_RANGES),
    (
        "hue_saturation_bounds_only",
        HueSaturationOperation,
        {"reds_core_start": 300, "blues_falloff_left": 0, "cyans_core_end": 20},
    ),
    (
        "hue_saturation_bands_only",
        HueSaturationOperation,
        {"reds_lightness_high": 40, "blues_saturation_low": 60, "cyans_lightness_falloff_low": 9},
    ),
    (
        "hue_saturation_banded",
        HueSaturationOperation,
        {"reds_hue": 60, "reds_lightness_high": 40, "reds_lightness_falloff_high": 20},
    ),
    (
        "posterize_per_channel",
        PosterizeOperation,
        {"mode": "per_channel", "red": 5, "green": 7, "blue": 2, "linked": False},
    ),
    ("posterize_luminance", PosterizeOperation, {"mode": "luminance", "luminance_levels": 3}),
    (
        "levels_brightness_only",
        LevelsOperation,
        {"brightness_only": True, "rgb_gamma": 0.5, "rgb_out_black": 20, "red_in_white": 200},
    ),
    ("sepia", SepiaOperation, {"intensity": 60}),
    ("sepia_matrix", SepiaOperation, {"method": "matrix", "intensity": 60}),
    ("sepia_colorize", SepiaOperation, {"method": "colorize", "intensity": 60}),
    ("sepia_noop", SepiaOperation, {"intensity": 0}),
    ("tint", TintOperation, {"colour": (20, 200, 90, 255), "amount": 35}),
    ("tint_noop", TintOperation, {"amount": 0}),
    ("curves_rgb", CurvesOperation, _curve("rgb", red=DARKEN)),
    (
        "gradient_map_stops",
        GradientMapOperation,
        {
            "gradient": (
                (0, (20, 0, 60)),
                (128, (200, 40, 10)),
                (128, (250, 200, 0)),
                (255, (255, 255, 230)),
            )
        },
    ),
    (
        "metallize_gold",
        MetallizeOperation,
        {
            "material": "gold",
            "gradient": MATERIALS["gold"],
            "black": 30,
            "white": 210,
            "midtones": 1.3,
            "bands": 3,
            "shift": 20,
            "mix": 70,
        },
    ),
    (
        "gradient_map_hue_offset",
        GradientMapOperation,
        {
            "channel": "hue",
            "offset": 90,
            "wrap": True,
            "gradient": ((0, (20, 0, 60)), (128, (200, 40, 10)), (255, (255, 255, 230))),
        },
    ),
    (
        "gradient_map_linear_alpha_stops",
        GradientMapOperation,
        {
            "interpolation": "linear",
            "alpha": "keep",
            "gradient": ((0, (255, 0, 0, 0)), (100.5, (0, 200, 40, 128)), (255, (0, 0, 255))),
        },
    ),
    (
        "gradient_map_oklab_steps_repeat",
        GradientMapOperation,
        {
            "interpolation": "oklab",
            "steps": "flat",
            "step_count": 5,
            "repeat": 3,
            "offset": 30,
            "gradient": ((0, (20, 0, 60)), (128, (200, 40, 10)), (255, (40, 255, 230))),
        },
    ),
    (
        "gradient_map_hue_long_midpoints",
        GradientMapOperation,
        {
            "interpolation": "hsv_long",
            "mirror": True,
            "repeat": 2,
            "gradient": ((0, (255, 0, 0), 0.3), (128, (0, 0, 255), 0.8), (255, (255, 255, 0))),
        },
    ),
    (
        "gradient_map_smooth_range_mix",
        GradientMapOperation,
        {
            "smooth": True,
            "black": 30,
            "white": 200,
            "mix": 40,
            "gradient": (
                (0, (0, 0, 0)),
                (70, (180, 20, 20), 0.3),
                (150, (250, 200, 40)),
                (255, (255, 255, 255)),
            ),
        },
    ),
    # On truecolour the palette source runs as the stops, so this row checks
    # that coercion previews as it commits too.
    (
        "gradient_map_palette",
        GradientMapOperation,
        {"source": "palette", "first": 7, "last": 1, "reverse": True},
    ),
    ("json_lut", lambda: _build_class(LUT_ADDON)(), {}),
    ("json_expression", lambda: _build_class(EXPRESSION_ADDON)(), {"lift": 25}),
    # Out of range on purpose: the preview has to clamp exactly as `apply` does.
    ("json_expression_clamped", lambda: _build_class(EXPRESSION_ADDON)(), {"lift": 200}),
]

ALPHA_CASES = [
    ("alpha_threshold", AlphaThresholdOperation, {"threshold": 100}),
    ("set_alpha_max", SetAlphaMaxOperation, {"include_transparent": False}),
    ("set_alpha_max_include", SetAlphaMaxOperation, {"include_transparent": True}),
]
TRUECOLOUR_ALPHA_CASES = ALPHA_CASES + [
    ("curves_alpha", CurvesOperation, _curve(ALPHA_MODE, alpha=DARKEN)),
]


def _truecolour() -> Document:
    return multi_layer_rgba_doc(w=W, h=H)


def _indexed() -> Document:
    """`indexed_doc`'s palette (transparent index 4, partial alphas) over two
    layers, the top one transparent every other column."""
    document = indexed_doc(w=W, h=H)
    top = np.array(document.layers[0].pixels, copy=True)
    top[:, ::2] = 4
    bottom = np.random.default_rng(13).integers(0, 8, size=top.shape, dtype=np.uint8)
    document.layers = [Layer(pixels=bottom, name="L0"), Layer(pixels=top, name="L1")]
    document.active_index = 1
    return document


def _truecolour_matches(factory, values, selection, rect):
    operation = factory()
    document = _truecolour()
    document.selection = selection
    spec = preview_for(operation, values, document)
    assert isinstance(spec, TransformPreview)
    previewed = previewed_window(document, spec, rect)

    applied = _truecolour()
    applied.selection = selection
    operation.apply(applied, values)
    return np.array_equal(previewed, flatten_rgba(applied.layers, applied.size, rect))


def _indexed_matches(factory, values, rect):
    operation = factory()
    document = _indexed()
    spec = preview_for(operation, values, document)
    assert isinstance(spec, TransformPreview)
    indices, palette = previewed_indices(document, spec, rect)

    applied = _indexed()
    operation.apply(applied, values)
    oracle = flatten_indices(applied.layers, applied.size, applied.palette, rect)
    return (
        np.array_equal(indices, oracle)
        and np.array_equal(palette.entries, applied.palette.entries)
        and palette.trns_length == applied.palette.trns_length
    )


def _ids(cases):
    return [case[0] for case in cases]


@pytest.mark.parametrize("rect", list(RECTS.values()), ids=list(RECTS))
@pytest.mark.parametrize(
    "selection",
    [None, SELECTION, FEATHERED],
    ids=["whole", "selection", "feathered"],
)
@pytest.mark.parametrize(
    "case",
    COLOUR_CASES + TRUECOLOUR_ALPHA_CASES,
    ids=_ids(COLOUR_CASES + TRUECOLOUR_ALPHA_CASES),
)
def test_a_truecolour_preview_equals_the_commit(case, selection, rect):
    """The feathered row blends through coverage on both sides. Revert: leave
    `core/preview.py`'s `_active_window` on the gather when coverage is present."""
    _, factory, values = case
    assert _truecolour_matches(factory, values, selection, rect)


@pytest.mark.parametrize("rect", list(RECTS.values()), ids=list(RECTS))
@pytest.mark.parametrize("case", COLOUR_CASES + ALPHA_CASES, ids=_ids(COLOUR_CASES + ALPHA_CASES))
def test_an_indexed_preview_equals_the_commit(case, rect):
    _, factory, values = case
    assert _indexed_matches(factory, values, rect)


def test_the_clamped_json_case_actually_needs_the_clamp():
    """Without this the clamped row could pass because 200 and 40 happened to
    render alike, and it would prove nothing about the shared helper."""
    operation = _build_class(EXPRESSION_ADDON)()
    sample = np.array([[100, 100, 100]], dtype=np.uint8)
    at_max = operation.preview_transform({"lift": 40}, None)(sample)
    at_200 = operation.preview_transform({"lift": 200}, None)(sample)
    assert np.array_equal(at_max, at_200)
    assert at_max[0, 0] == 140


@pytest.mark.parametrize("indexed", [False, True], ids=["truecolour", "indexed"])
def test_the_hue_saturation_range_case_really_moves_colours_master_alone_would_not(indexed):
    """Without this the range row could pass with every range weight 0 on
    these fixtures, and prove nothing about the range path's preview."""
    if indexed:
        rgb = _indexed().palette.entries[:, :3]
    else:
        layers = _truecolour().layers
        rgb = np.concatenate([layer.pixels[:, :, :3].reshape(-1, 3) for layer in layers])
    operation = HueSaturationOperation()
    with_ranges = operation.preview_transform(HUE_SATURATION_RANGES, None)(rgb)
    master_only = operation.preview_transform({"hue": 10}, None)(rgb)
    assert not np.array_equal(with_ranges, master_only)


def test_set_alpha_max_include_on_indexed_really_meets_a_transparent_entry():
    """The indexed include row is only a control for the forced-off refusal if
    the palette holds a fully transparent entry for it to fill in."""
    assert (adversarial_palette().entries[:, 3] == 0).any()
    document = _indexed()
    spec = preview_for(SetAlphaMaxOperation(), {"include_transparent": True}, document)
    _, palette = previewed_indices(document, spec, RECTS["whole"])
    assert palette.entries[4, 3] == 0


# ----------------------------------------------------------------------
# Quantize: truecolour only, onto the former palette
# ----------------------------------------------------------------------


def _quantizable() -> Document:
    document = _truecolour()
    document.former_palette = adversarial_palette()
    return document


@pytest.mark.parametrize("rect", list(RECTS.values()), ids=list(RECTS))
@pytest.mark.parametrize(
    "selection",
    [None, SELECTION, FEATHERED],
    ids=["whole", "selection", "feathered"],
)
def test_a_quantize_preview_equals_the_commit(selection, rect):
    document = _quantizable()
    document.selection = selection
    previewed = previewed_window(
        document, preview_for(QuantizeOperation(), {}, document), rect
    )
    applied = _quantizable()
    applied.selection = selection
    assert QuantizeOperation().apply(applied, {})
    assert np.array_equal(previewed, flatten_rgba(applied.layers, applied.size, rect))


def test_quantize_previews_nothing_where_it_is_refused():
    assert preview_for(QuantizeOperation(), {}, _truecolour()) is None
    assert preview_for(QuantizeOperation(), {}, _indexed()) is None


# ----------------------------------------------------------------------
# the preview touches nothing
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "case", COLOUR_CASES + TRUECOLOUR_ALPHA_CASES, ids=_ids(COLOUR_CASES + TRUECOLOUR_ALPHA_CASES)
)
def test_building_and_rendering_a_preview_moves_nothing(case):
    _, factory, values = case
    document = _truecolour()
    before = (
        document_fingerprint(document),
        document.revision,
        [layer.revision for layer in document.layers],
        len(document.history.undo_items()),
    )
    previewed_window(document, preview_for(factory(), values, document), RECTS["whole"])
    after = (
        document_fingerprint(document),
        document.revision,
        [layer.revision for layer in document.layers],
        len(document.history.undo_items()),
    )
    assert after == before
