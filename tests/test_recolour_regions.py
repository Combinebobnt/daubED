"""The Recolour Wizard's regions: what each kind reaches, and the recipe file."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from daubed.core import recolour_regions
from daubed.core.palette import Palette
from daubed.core.palette_ops import (
    ANY_BAND,
    BandBounds,
    HueRangeBounds,
    measure_colours,
    normalised_bounds,
    range_weights,
)
from daubed.core.recolour_regions import (
    FORMAT,
    KIND_COLOUR,
    KIND_INDICES,
    KIND_REST,
    KIND_WHOLE,
    QUICK_LIMITS,
    Quick,
    Recipe,
    RecipeError,
    Region,
    entry_weights,
    measure_pixels,
    pixel_coverage,
    pixel_weights,
    remainder,
)
from daubed.ops import OPERATIONS
from daubed.ops.brightness_contrast import BRIGHTNESS_RANGE, CONTRAST_RANGE
from daubed.ops.macro import MacroStep, prepare
from daubed.ops.recolour_chain import as_macro, recipe_from_json

REDS = HueRangeBounds(345, 15, 30, 30)

#: A Colour range with all three limits, each with a falloff.
LIMITED = Region(
    KIND_COLOUR,
    hue=REDS,
    saturation=BandBounds(20, 90, 10, 10),
    lightness=BandBounds(15, 85, 10, 10),
)


def _rgba(h=40, w=30, seed=5) -> np.ndarray:
    """Random colours with greys, near-greys and transparent pixels among them."""
    rng = np.random.default_rng(seed)
    rgba = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    rgba[0, :, :3] = rgba[0, :, :1]
    rgba[1, :, 1:3] = rgba[1, :, :1] + np.uint8(3)
    rgba[2, :, 3] = 0
    rgba[3:, :, 3] = np.maximum(rgba[3:, :, 3], 1)
    return rgba


def _oracle(region: Region, rgba: np.ndarray) -> np.ndarray:
    """Hue / Saturation's own weight function on the same pixels, in one
    piece: the measurement the regions keep must not move a single float."""
    weights = range_weights(
        *measure_colours(rgba[:, :, :3]), region.hue, region.saturation, region.lightness
    )
    return weights * (rgba[:, :, 3] > 0)


@pytest.mark.parametrize(
    "region",
    [
        LIMITED,
        Region(KIND_COLOUR, hue=REDS),
        Region(KIND_COLOUR, hue=None, saturation=BandBounds(0, 10, 0, 5)),
        Region(KIND_COLOUR, hue=HueRangeBounds(200, 200, 0, 90), lightness=BandBounds(50, 100)),
    ],
    ids=["all-three", "hue-only", "any-hue-greys", "hard-edge"],
)
@pytest.mark.parametrize("band_pixels", [recolour_regions.BAND_PIXELS, 90])
def test_a_colour_range_weighs_exactly_as_hue_saturation_does(region, band_pixels, monkeypatch):
    # 90 pixels a band cuts the 40 rows into bands of three.
    monkeypatch.setattr(recolour_regions, "BAND_PIXELS", band_pixels)
    rgba = _rgba()
    expected = _oracle(region, rgba)
    assert 0 < np.count_nonzero(expected) < expected.size

    measure = measure_pixels(rgba)
    weights = pixel_weights(region, measure)
    assert weights.dtype == np.float32
    np.testing.assert_array_equal(weights, expected.astype(np.float32))
    coverage = pixel_coverage(region, measure)
    assert coverage.dtype == np.uint8
    np.testing.assert_array_equal(coverage, np.rint(expected * 255.0))


def test_a_grey_is_no_hue_and_a_transparent_pixel_is_in_no_colour_range():
    rgba = np.array(
        [[[128, 128, 128, 255], [255, 0, 0, 255], [255, 0, 0, 0], [130, 128, 128, 255]]],
        dtype=np.uint8,
    )
    weights = pixel_weights(Region(KIND_COLOUR, hue=REDS), measure_pixels(rgba))
    # A grey reads as hue 0, the middle of the reds; only the chroma gate keeps it out.
    assert weights[0, 0] == 0
    assert weights[0, 1] == 1
    assert weights[0, 2] == 0
    assert 0 < weights[0, 3] < 0.2
    any_hue = pixel_weights(Region(KIND_COLOUR), measure_pixels(rgba))
    np.testing.assert_array_equal(any_hue[0], [1, 1, 0, 1])


def test_only_a_colour_range_has_pixel_weights():
    measure = measure_pixels(_rgba(4, 4))
    for kind in (KIND_WHOLE, KIND_REST, KIND_INDICES):
        with pytest.raises(ValueError):
            pixel_weights(Region(kind), measure)
    with pytest.raises(ValueError):
        entry_weights(Region(KIND_WHOLE), _palette())


def _palette() -> Palette:
    """Transparent at 5 and 7, never 0; entries 1 and 2 duplicates; entry 8 an
    opaque copy of transparent entry 5's colour."""
    entries = np.array(
        [
            [10, 20, 30, 255],
            [200, 30, 30, 255],
            [200, 30, 30, 255],
            [40, 200, 40, 255],
            [128, 128, 128, 255],
            [220, 20, 20, 0],
            [250, 250, 250, 255],
            [210, 25, 25, 0],
            [220, 20, 20, 255],
        ],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=8)


def test_entry_weights_measure_each_entry_and_skip_the_transparent_ones():
    palette = _palette()
    weights = entry_weights(Region(KIND_COLOUR, hue=REDS), palette)
    assert weights.shape == (9,)
    assert weights[5] == 0 and weights[7] == 0
    assert weights[8] == 1
    assert weights[1] == weights[2] == 1
    assert weights[3] == 0 and weights[4] == 0
    rgb = palette.entries[:, :3]
    expected = range_weights(*measure_colours(rgb), REDS) * (palette.entries[:, 3] > 0)
    np.testing.assert_array_equal(weights, expected)


def test_palette_indices_reach_a_run_of_entries_clamped_to_the_palette():
    palette = _palette()
    np.testing.assert_array_equal(
        entry_weights(Region(KIND_INDICES, first_index=3, last_index=6), palette),
        [0, 0, 0, 1, 1, 0, 1, 0, 0],
    )
    past_the_end = entry_weights(Region(KIND_INDICES, first_index=6, last_index=200), palette)
    np.testing.assert_array_equal(past_the_end, [0, 0, 0, 0, 0, 0, 1, 0, 1])
    assert not entry_weights(Region(KIND_INDICES, first_index=9, last_index=20), palette).any()
    swapped = Region(KIND_INDICES, first_index=6, last_index=3)
    assert (swapped.first_index, swapped.last_index) == (3, 6)


def test_the_remainder_is_what_the_other_regions_leave():
    nothing = remainder([], (2, 3))
    np.testing.assert_array_equal(nothing, np.ones((2, 3)))
    a = np.array([0.0, 0.25, 1.0, 0.5])
    b = np.array([0.5, 0.0, 0.0, 0.75])
    np.testing.assert_array_equal(remainder([a], (4,)), [1.0, 0.75, 0.0, 0.5])
    np.testing.assert_array_equal(remainder([a, b], (4,)), [0.5, 0.75, 0.0, 0.25])
    coverage = remainder(
        [np.array([0, 255, 64], dtype=np.uint8), np.array([10, 0, 200], dtype=np.uint8)],
        (3,),
        np.uint8,
    )
    assert coverage.dtype == np.uint8
    np.testing.assert_array_equal(coverage, [245, 0, 55])
    np.testing.assert_array_equal(remainder([], (2,), np.uint8), [255, 255])


def test_a_region_keeps_only_the_criterion_its_kind_reads():
    whole = Region(KIND_WHOLE, hue=REDS, saturation=BandBounds(10, 20), first_index=4)
    assert whole == Region(KIND_WHOLE)
    assert whole.criterion == Region(KIND_WHOLE, name="other").criterion
    assert Region(KIND_COLOUR, hue=REDS).criterion != Region(KIND_COLOUR).criterion
    assert Region(KIND_REST).label == "Everything else"
    assert Region(KIND_REST, name=" Skin ").label == "Skin"
    assert Region(KIND_COLOUR).is_colour_defined and Region(KIND_INDICES).is_colour_defined
    assert not Region(KIND_WHOLE).is_colour_defined and not Region(KIND_REST).is_colour_defined


def test_out_of_range_criteria_clamp():
    region = Region(
        KIND_COLOUR,
        hue=HueRangeBounds(400, -30, 500, -4),
        saturation=BandBounds(-5, 120, 300, 0),
        quick=Quick(hue=999, saturation=-999, lightness=40.4),
    )
    assert region.hue == HueRangeBounds(40.0, 330.0, 70.0, 0.0)
    assert region.saturation == BandBounds(0.0, 100.0, 100.0, 0.0)
    assert region.quick == Quick(180, -100, 40)
    indices = Region(KIND_INDICES, first_index=-3, last_index=300)
    assert (indices.first_index, indices.last_index) == (0, 255)


def _recipe() -> Recipe:
    return Recipe(
        "skin",
        "Skin to green",
        (
            Region(KIND_WHOLE, steps=(MacroStep("levels", {"rgb_gamma": 1.5}),)),
            Region(
                KIND_COLOUR,
                name="Reds",
                hue=HueRangeBounds(345, 15.5, 30, 30),
                lightness=BandBounds(10, 90, 5, 5),
                quick=Quick(hue=120, brightness=-25, contrast=200),
                steps=(MacroStep("curves", {"points": [[0, 0], [128, 160], [255, 255]]}),),
            ),
            Region(KIND_COLOUR, name="Greys", enabled=False, saturation=BandBounds(0, 10)),
            Region(KIND_INDICES, first_index=16, last_index=31),
            Region(KIND_REST, steps=(MacroStep("invert", {}),)),
        ),
    )


def test_a_recipe_survives_its_own_json():
    recipe = _recipe()
    text = json.dumps(recipe.to_json_ready(), allow_nan=False)
    data = json.loads(text)
    assert data["format"] == FORMAT and data["version"] == 1
    assert "name" not in data
    assert data["regions"][1]["hue_start"] == 345 and data["regions"][1]["hue_end"] == 15.5
    assert data["regions"][2] == {
        "kind": "colour_range",
        "name": "Greys",
        "enabled": False,
        "any_hue": True,
        "saturation_low": 0,
        "saturation_high": 10,
        "saturation_falloff_low": 0,
        "saturation_falloff_high": 0,
        "lightness_low": 0,
        "lightness_high": 100,
        "lightness_falloff_low": 0,
        "lightness_falloff_high": 0,
        "quick": {"hue": 0, "saturation": 0, "lightness": 0, "brightness": 0, "contrast": 0},
        "steps": [],
    }
    assert recipe_from_json(data, "skin") == recipe


@pytest.mark.parametrize(
    "knob,limits", [("brightness", BRIGHTNESS_RANGE), ("contrast", CONTRAST_RANGE)]
)
def test_quick_tone_limits_match_the_operation(knob, limits):
    assert QUICK_LIMITS[knob] == limits
    for value, expected in ((-999, limits[0]), (999, limits[1])):
        quick = Quick(**{knob: value})
        assert getattr(quick, knob) == expected
        assert not quick.is_zero


def test_three_slider_recipe_defaults_brightness_and_contrast_to_zero():
    data = _region(quick={"hue": 25, "saturation": -17, "lightness": 32})
    quick = recipe_from_json(data, "older").regions[0].quick
    assert (quick.hue, quick.saturation, quick.lightness, quick.brightness, quick.contrast) == (
        25, -17, 32, 0, 0
    )


def test_saved_hue_bounds_read_back_as_themselves():
    """Falloffs that lap the circle are scaled to fit, and the scaled pair
    must not be scaled again on load, or a recipe differs from its own file."""
    failures = []
    for start in range(0, 360, 11):
        for end in range(3, 360, 25):
            for left, right in ((170, 180), (90, 133), (55, 21), (179, 1), (120, 120)):
                once = normalised_bounds(HueRangeBounds(start, end, left, right))
                if normalised_bounds(once) != once:
                    failures.append((start, end, left, right))
                region = Region(KIND_COLOUR, hue=HueRangeBounds(start, end, left, right))
                recipe = Recipe("r", "R", (region,))
                data = json.loads(json.dumps(recipe.to_json_ready()))
                if recipe_from_json(data, "r") != recipe:
                    failures.append(("json", start, end, left, right))
    assert failures == []


def test_a_hand_written_region_takes_defaults_for_what_it_leaves_out():
    data = {
        "format": FORMAT,
        "version": 1.0,
        "title": "Short",
        "regions": [
            {"kind": "colour_range", "hue_start": 400, "hue_end": 20, "saturation_high": 120},
            {"kind": "palette_indices", "last_index": 300},
            {"kind": "everything_else"},
        ],
    }
    recipe = recipe_from_json(data, "short")
    first, second, third = recipe.regions
    assert first.hue == HueRangeBounds(40.0, 20.0, 0.0, 0.0)
    assert first.saturation == ANY_BAND and first.lightness == ANY_BAND
    assert first.enabled and first.name == "" and first.quick.is_zero and first.steps == ()
    assert (second.first_index, second.last_index) == (0, 255)
    assert third == Region(KIND_REST)


def _file(**changes) -> dict:
    data = {
        "format": FORMAT,
        "version": 1,
        "title": "T",
        "regions": [{"kind": "colour_range", "hue_start": 0, "hue_end": 30}],
    }
    data.update(changes)
    return data


def _region(**changes) -> dict:
    region = {"kind": "colour_range", "hue_start": 0, "hue_end": 30}
    region.update(changes)
    return _file(regions=[region])


REFUSED = {
    "not-an-object": ([], "holds an object"),
    "wrong-format": (_file(format="daubED macro"), "not a recolour recipe file"),
    "no-version": ({k: v for k, v in _file().items() if k != "version"}, "version None"),
    "bool-version": (_file(version=True), "version True"),
    "version-zero": (_file(version=0), "version 0"),
    "version-two": (_file(version=2), "version 2"),
    "no-title": (_file(title=None), "text 'title'"),
    "blank-title": (_file(title="  "), "non-empty title"),
    "regions-not-a-list": (_file(regions={}), "'regions' list"),
    "no-regions": (_file(regions=[]), "has no regions"),
    "region-not-an-object": (_file(regions=["reds"]), "region 1 is a str"),
    "unknown-kind": (_region(kind="near_colour"), "region 1: 'near_colour' is not a region kind"),
    "two-everything-else": (
        _file(regions=[{"kind": "everything_else"}, {"kind": "everything_else"}]),
        "more than one Everything else",
    ),
    "steps-not-a-list": (_region(steps={"operation": "invert"}), "region 1 needs a 'steps' list"),
    "command-step": (
        _region(steps=[{"operation": "invert"}, {"command": "edit-select-all"}]),
        "region 1: step 2 is a command",
    ),
    "step-without-an-operation": (_region(steps=[{}]), "region 1: step 1 needs exactly one"),
    "text-criterion": (_region(hue_start="red"), "region 1: 'hue_start' must be a number"),
    "bool-criterion": (_region(saturation_low=True), "region 1: 'saturation_low' must be a number"),
    "nan-criterion": (_region(hue_end=math.nan), "region 1: 'hue_end' is nan"),
    "infinite-criterion": (_region(lightness_high=math.inf), "region 1: 'lightness_high' is inf"),
    "text-index": (
        _file(regions=[{"kind": "palette_indices", "first_index": "0"}]),
        "region 1: 'first_index' must be a number",
    ),
    "no-hue": (_file(regions=[{"kind": "colour_range"}]), "region 1 needs a 'hue_start' number"),
    # JSON reads an integer of hundreds of digits; a float cannot hold it.
    "huge-index": (
        _file(regions=[{"kind": "palette_indices", "first_index": 10**400}]),
        "region 1: 'first_index' is too large",
    ),
    "huge-quick": (_region(quick={"hue": 10**400}), "'hue' is too large"),
    "any-hue-not-a-bool": (_region(any_hue="yes"), "region 1: 'any_hue' must be true or false"),
    "enabled-not-a-bool": (_region(enabled=1), "'enabled' must be true or false"),
    "name-not-text": (_region(name=7), "name must be text"),
    "quick-not-an-object": (_region(quick=[0, 0, 0]), "region 1: 'quick' is a list"),
    "text-quick": (_region(quick={"hue": "12"}), "region 1 quick: 'hue' must be a number"),
}


@pytest.mark.parametrize("case", list(REFUSED), ids=list(REFUSED))
def test_a_malformed_recipe_file_is_refused_whole_with_its_reason(case):
    data, reason = REFUSED[case]
    with pytest.raises(RecipeError) as raised:
        recipe_from_json(data, "broken")
    assert reason in str(raised.value)


def test_a_recipe_needs_a_file_name_that_stays_in_its_folder():
    for name in ("", "  ", ".hidden", "..", "a/b", "a\\b"):
        with pytest.raises(RecipeError):
            Recipe(name, "T", (Region(KIND_WHOLE),))


def test_an_unknown_step_key_is_kept_at_load_and_dropped_when_it_runs():
    data = _region(
        steps=[{"operation": "levels", "values": {"rgb_gamma": 1.5, "from_a_later_build": 9}}]
    )
    step = recipe_from_json(data, "later").regions[0].steps[0]
    assert step.values == {"rgb_gamma": 1.5, "from_a_later_build": 9}
    prepared, _index, reason = prepare(as_macro((step,)), OPERATIONS)
    assert reason == ""
    values = prepared[0][1]
    assert values["rgb_gamma"] == 1.5 and "from_a_later_build" not in values
