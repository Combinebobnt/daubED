"""The option dataclasses in `core/options.py`, direct rather than through a
tool or an operation.

`IntOption` and `ChoiceOption` already have incidental coverage through the
tools and operations that declare them; the three added alongside them
(`IndexOption`, `ColourOption`, `BoolOption`) get their own direct coverage
here since nothing else in the suite exercises `clamp` and `is_built` on
them yet.
"""

from __future__ import annotations

import json
import typing

import pytest

from daubed.core.options import (
    GRADIENT_NAMES,
    BoolOption,
    ColourOption,
    CurveOption,
    FloatOption,
    GradientOption,
    IndexOption,
    IntOption,
    Option,
    OptionState,
    PoolOption,
    RemapOption,
    TextOption,
    slider_expected,
    validate_pool,
)
from daubed.core.tone_curve import CHANNELS, IDENTITY, default_curves

# ----------------------------------------------------------------------
# IndexOption
# ----------------------------------------------------------------------


def test_an_index_option_clamps_into_its_declared_range():
    option = IndexOption("shadow", "Shadow index", 0, 15, 0)
    assert option.clamp(-3) == 0
    assert option.clamp(99) == 15
    assert option.clamp(7) == 7


def test_an_index_option_with_a_reason_is_not_built():
    built = IndexOption("shadow", "Shadow index", 0, 15, 0)
    unbuilt = IndexOption(
        "shadow", "Shadow index", 0, 15, 0, unbuilt_reason="no palette open"
    )
    assert built.is_built
    assert not unbuilt.is_built


# ----------------------------------------------------------------------
# ColourOption
# ----------------------------------------------------------------------


def test_a_colour_option_clamps_each_component_into_0_255():
    option = ColourOption("outline", "Outline colour", (0, 0, 0, 255))
    assert option.clamp((-10, 40, 300, 128)) == (0, 40, 255, 128)


def test_a_colour_option_falls_back_to_its_default_on_a_malformed_value():
    """A settings file hand-edited into the wrong shape (missing a
    component, say) must not raise: the settings layer degrades a broken
    config to defaults rather than refusing to start."""
    option = ColourOption("outline", "Outline colour", (10, 20, 30, 40))
    assert option.clamp((1, 2, 3)) == (10, 20, 30, 40)
    assert option.clamp("not a colour") == (10, 20, 30, 40)
    assert option.clamp(None) == (10, 20, 30, 40)


def test_a_colour_option_with_a_reason_is_not_built():
    built = ColourOption("outline", "Outline colour", (0, 0, 0, 255))
    unbuilt = ColourOption(
        "outline", "Outline colour", (0, 0, 0, 255), unbuilt_reason="indexed document"
    )
    assert built.is_built
    assert not unbuilt.is_built


# ----------------------------------------------------------------------
# BoolOption
# ----------------------------------------------------------------------


def test_a_bool_option_coerces_truthiness():
    option = BoolOption("linked", "Linked", True)
    assert option.clamp(0) is False
    assert option.clamp(1) is True
    assert option.clamp(False) is False
    assert option.clamp(True) is True


def test_a_bool_option_with_a_reason_is_not_built():
    built = BoolOption("linked", "Linked", True)
    unbuilt = BoolOption("linked", "Linked", True, unbuilt_reason="not built yet")
    assert built.is_built
    assert not unbuilt.is_built


# ----------------------------------------------------------------------
# IntOption slider/gradient
# ----------------------------------------------------------------------


def test_an_int_option_defaults_to_no_slider():
    option = IntOption("amount", "Amount", -50, 50, 0)
    assert option.slider is False
    assert option.gradient == ""


def test_a_gradient_without_a_slider_is_refused():
    with pytest.raises(ValueError, match="slider"):
        IntOption("hue", "Hue", -180, 180, 0, gradient="hue-delta")


def test_an_unknown_gradient_name_is_refused():
    with pytest.raises(ValueError, match="gradient"):
        IntOption("hue", "Hue", -180, 180, 0, slider=True, gradient="not-a-real-name")


def test_a_slider_option_may_declare_any_known_gradient_name():
    for name in GRADIENT_NAMES:
        option = IntOption("hue", "Hue", -180, 180, 0, slider=True, gradient=name)
        assert option.gradient == name


# ----------------------------------------------------------------------
# FloatOption
# ----------------------------------------------------------------------


def test_a_float_option_clamps_into_range_and_keeps_the_fraction():
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0)
    assert option.clamp(2.35) == 2.35
    assert option.clamp(0.0) == 0.1
    assert option.clamp(99.0) == 10.0


def test_a_float_option_rounds_to_its_declared_decimals():
    """The grid the value is stored on, not only the one it is shown on: a
    value off it would display as one number and apply as another."""
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, decimals=2)
    assert option.clamp(1.23456) == 1.23
    coarse = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, decimals=1)
    assert coarse.clamp(1.23456) == 1.2


def test_a_float_option_reads_a_string_the_way_an_int_option_does():
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0)
    assert option.clamp("2.5") == 2.5


def test_a_float_option_reports_built_and_unbuilt():
    built = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0)
    unbuilt = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, unbuilt_reason="not built yet")
    assert built.is_built
    assert not unbuilt.is_built


def test_a_float_option_refuses_a_slider_with_too_many_grid_steps():
    """One QSlider tick per grid step: a million is the cap, so a wide range
    at fine decimals is refused rather than handed to the slider."""
    FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, slider=True)
    FloatOption("wide", "Wide", 0.0, 1000.0, 1.0, decimals=3, slider=True)
    with pytest.raises(ValueError, match="slider"):
        FloatOption("wide", "Wide", 0.0, 1000.0, 1.0, decimals=4, slider=True)


def test_a_float_option_refuses_a_gradient():
    with pytest.raises(ValueError, match="gradient"):
        FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, slider=True, gradient="darken")


def test_a_float_option_without_a_step_steps_by_one_unit_in_its_last_place():
    assert FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0).single_step == 0.01
    coarse = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, decimals=1)
    assert coarse.single_step == 0.1


def test_a_float_option_step_changes_the_step_and_leaves_the_grid_alone():
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, decimals=2, step=0.1)
    assert option.single_step == 0.1
    assert option.clamp(1.23456) == 1.23


@pytest.mark.parametrize("step", [0.0, -0.1, 0.001, float("nan")])
def test_a_float_option_refuses_a_step_its_spin_box_would_round_away(step):
    with pytest.raises(ValueError, match="step"):
        FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, decimals=2, step=step)


def test_a_float_option_is_in_the_option_union():
    assert FloatOption in typing.get_args(Option)


# ----------------------------------------------------------------------
# CurveOption
# ----------------------------------------------------------------------

def _option() -> CurveOption:
    return CurveOption(
        "curve",
        "Curve",
        {"mode": "rgb", "style": "spline", "channels": default_curves()},
    )


def test_a_curve_option_is_in_the_option_union():
    assert CurveOption in typing.get_args(Option)


def test_a_curve_option_is_built_unless_it_carries_a_reason():
    assert _option().is_built
    assert not CurveOption("c", "C", {}, unbuilt_reason="Not yet.").is_built


def test_clamp_canonicalises_json_lists_into_tuples():
    """The realistic input, not a synthetic one: every persistence layer that
    round-trips this value hands the points back as lists, and a stored value
    that differs from the schema default by type alone compares unequal to it
    forever."""
    value = _option().clamp(
        {"mode": "rgb", "style": "line", "channels": {"red": [[0, 0], [128, 60], [255, 255]]}}
    )
    assert value["channels"]["red"] == ((0, 0), (128, 60), (255, 255))
    assert all(
        isinstance(point, tuple)
        for points in value["channels"].values()
        for point in points
    )


def test_clamp_fills_every_declared_channel():
    value = _option().clamp({"mode": "rgb", "style": "line", "channels": {}})
    assert set(value["channels"]) == set(CHANNELS)


def test_clamp_replaces_an_unknown_mode_or_style_with_the_default():
    value = _option().clamp({"mode": "advanced", "style": "pencil", "channels": {}})
    assert value["mode"] == "rgb"
    assert value["style"] == "spline"


def test_clamp_keeps_the_good_channels_when_one_is_unusable():
    """Part by part rather than all or nothing, which is where this departs
    from `ColourOption.clamp`. The realistic older build is one that had
    fewer modes, and falling back wholesale would throw away curves that are
    perfectly readable because one neighbour is not."""
    value = _option().clamp(
        {
            "mode": "rgb",
            "style": "line",
            "channels": {
                "red": [[0, 0], [128, 60], [255, 255]],
                "green": [[200, 0], [10, 255]],  # unsorted
                "blue": "nonsense",
                "cyan": [[0, 300], [255, 255]],  # out of range
            },
        }
    )
    assert value["channels"]["red"] == ((0, 0), (128, 60), (255, 255))
    assert value["channels"]["green"] == IDENTITY
    assert value["channels"]["blue"] == IDENTITY
    assert value["channels"]["cyan"] == IDENTITY


def test_clamp_refuses_a_fractional_coordinate_rather_than_truncating_it():
    """Validated before coercion, never after: `int(0.5)` would turn a value
    the shared rule refuses into one it silently accepts."""
    value = _option().clamp(
        {"mode": "rgb", "style": "line", "channels": {"red": [[0, 0], [128.5, 60], [255, 255]]}}
    )
    assert value["channels"]["red"] == IDENTITY


@pytest.mark.parametrize("junk", [None, "curve", 7, [], {"channels": 3}])
def test_clamp_never_raises_on_junk(junk):
    value = _option().clamp(junk)
    assert value["mode"] == "rgb"
    assert value["style"] == "spline"
    assert set(value["channels"]) == set(CHANNELS)


def test_clamp_is_idempotent():
    option = _option()
    once = option.clamp(
        {"mode": "hsv", "style": "line", "channels": {"hue": [[0, 20], [255, 240]]}}
    )
    assert option.clamp(once) == once


# ----------------------------------------------------------------------
# GradientOption
# ----------------------------------------------------------------------

_STOPS = ((0, (0, 0, 0)), (128, (200, 100, 0)), (255, (255, 255, 255)))


def _gradient() -> GradientOption:
    return GradientOption("gradient", "Gradient", _STOPS)


def test_a_gradient_option_is_in_the_option_union():
    assert GradientOption in typing.get_args(Option)


def test_a_gradient_default_survives_a_json_round_trip():
    option = _gradient()
    assert option.clamp(json.loads(json.dumps(option.default))) == option.default


def test_a_gradient_clamp_sorts_stably():
    stops = [[255, [1, 1, 1]], [9, [2, 2, 2]], [9, [3, 3, 3]]]
    assert _gradient().clamp(stops) == (
        (9, (2, 2, 2)),
        (9, (3, 3, 3)),
        (255, (1, 1, 1)),
    )


@pytest.mark.parametrize(
    "junk",
    [
        None,
        "white",
        [[0, [0, 0, 0]]],
        [[0, [0, 0, 0]], [256, [0, 0, 0]]],
        [[0, [0, 0, 0]], [10, [0, 0]]],
        [[0, [0, 0, 0]], [float("nan"), [0, 0, 0]]],
        [[0, [0, 0, 0]], [10, [0, 0, 0, 128]]],
        [[0, [0, 0, 0]], [10, [0, 0, 0]], "x"],
    ],
)
def test_a_malformed_gradient_falls_back_to_the_default_whole(junk):
    assert _gradient().clamp(junk) == _STOPS


def test_a_gradient_keeps_a_fractional_position_and_alpha_where_allowed():
    """A fractional position is a real stop now (an imported gradient needs
    the precision); a four-channel colour only where the option allows it."""
    assert _gradient().clamp([[0, [0, 0, 0]], [10.5, [0, 0, 0]]]) == (
        (0, (0, 0, 0)),
        (10.5, (0, 0, 0)),
    )
    option = GradientOption("g", "G", _STOPS, alpha=True)
    stops = [[0, [0, 0, 0, 0]], [255.0, [1, 2, 3, 255]]]
    assert option.clamp(stops) == ((0, (0, 0, 0, 0)), (255, (1, 2, 3, 255)))
    assert option.clamp(json.loads(json.dumps(option.clamp(stops)))) == option.clamp(stops)


def test_a_gradient_outside_the_declared_stop_count_falls_back():
    option = GradientOption("g", "G", _STOPS, min_stops=3, max_stops=4)
    assert option.clamp(((0, (1, 1, 1)), (255, (2, 2, 2)))) == _STOPS
    assert option.clamp(tuple((i, (i, i, i)) for i in range(5))) == _STOPS
    assert option.clamp(tuple((i, (i, i, i)) for i in range(4))) != _STOPS


def test_a_gradient_keeps_a_long_list_up_to_the_core_cap():
    """The positive control for the stop cap: the option's own default bound
    follows the core's, so `clamp` (and the editor and macro replay, which
    read `max_stops`) keeps a 200-stop list rather than resetting it to the
    default. Reddens if `max_stops` keeps a literal 16."""
    from daubed.core.gradient_map import MAX_STOPS, validate_stops

    option = _gradient()
    long = tuple((round(i * 255 / 199), (i, 255 - i, i // 2)) for i in range(200))
    assert validate_stops(long) is None
    assert option.clamp(long) == long
    assert option.max_stops == MAX_STOPS
    full = tuple((i, (i, i, i)) for i in range(MAX_STOPS))
    assert option.clamp(full) == full
    assert option.clamp((*full, (255, (0, 0, 0)))) == _STOPS


def test_an_option_state_offers_no_disabled_choices_by_default():
    assert OptionState(True, 3).disabled_choices == ()


# ----------------------------------------------------------------------
# PoolOption
# ----------------------------------------------------------------------

_POOL = {
    "indices": ((0, 1), (4, 1)),
    "colours": (((0, 0, 0), 1), ((255, 255, 255), 1)),
}


def _pool() -> PoolOption:
    return PoolOption("pool", "Colours", _POOL)


def test_a_pool_option_is_in_the_option_union():
    assert PoolOption in typing.get_args(Option)


def test_a_pool_clamp_canonicalises_a_json_round_trip_to_tuples():
    """Revert: drop the list-to-tuple step in `PoolOption.clamp`."""
    value = {"indices": ((3, 2), (9, 5)), "colours": (((1, 2, 3), 4),)}
    through_json = json.loads(json.dumps(value))
    assert through_json != value
    assert _pool().clamp(through_json) == value


def test_a_pool_clamp_replaces_only_the_unusable_half():
    good_indices = ((7, 3),)
    clamped = _pool().clamp({"indices": good_indices, "colours": "red"})
    assert clamped == {"indices": good_indices, "colours": _POOL["colours"]}
    assert _pool().clamp(None) == _POOL


@pytest.mark.parametrize(
    ("value", "fragment"),
    [
        (None, "not a pair"),
        ({"colours": _POOL["colours"]}, "no indices"),
        ({**_POOL, "indices": ()}, "holds 0 indices"),
        ({**_POOL, "indices": tuple((i, 1) for i in range(65))}, "holds 65 indices"),
        ({**_POOL, "indices": ((256, 1),)}, "not an index"),
        ({**_POOL, "indices": ((True, 1),)}, "not an index"),
        ({**_POOL, "indices": ((1.0, 1),)}, "not an index"),
        ({**_POOL, "indices": ((1, 0),)}, "weight"),
        ({**_POOL, "indices": ((1, 101),)}, "weight"),
        ({**_POOL, "indices": ((1, 1.5),)}, "weight"),
        ({**_POOL, "indices": ((1,),)}, "not a value and a weight"),
        ({**_POOL, "colours": (((0, 0), 1),)}, "three whole numbers"),
        ({**_POOL, "colours": (((0, 0, 256), 1),)}, "three whole numbers"),
    ],
)
def test_validate_pool_refuses(value, fragment):
    problem = validate_pool(value)
    assert problem is not None and fragment in problem


def test_validate_pool_accepts_the_bounds():
    assert validate_pool(_POOL) is None
    full = {"indices": tuple((i, 100) for i in range(64)), "colours": (((255, 0, 0), 1),)}
    assert validate_pool(full) is None


# Text and index-table options: refused, never repaired.


def test_a_text_option_refuses_non_text_and_over_long_text_rather_than_cutting_it():
    option = TextOption("translation", "Translation", max_length=10)
    assert option.clamp("112:127=96") == "112:127=96"
    for bad in (None, 3, ["a"], "x" * 11):
        with pytest.raises(ValueError):
            option.clamp(bad)


def test_a_remap_option_takes_256_indices_from_json_and_refuses_any_other_shape():
    option = RemapOption("remap", "Row")
    assert option.default == tuple(range(256))
    assert option.clamp([255 - i for i in range(256)]) == tuple(255 - i for i in range(256))
    for bad in (list(range(255)), [0] * 257, [256] + [0] * 255, [True] * 256,
                [0.0] * 256, "row", None):
        with pytest.raises(ValueError):
            option.clamp(bad)


def test_neither_new_data_option_expects_a_slider():
    assert not slider_expected(TextOption("t", "T"))
    assert not slider_expected(RemapOption("r", "R"))

