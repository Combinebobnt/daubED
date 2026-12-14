"""Levels' black, grey and white point solvers: what a picked pixel sets."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.levels import (
    BRIGHTNESS_ONLY,
    TRANSPARENT_PICK,
    black_point_values,
    default_values,
    grey_point_values,
    levels_transform,
    white_point_values,
)

LUMA = np.array([0.299, 0.587, 0.114])


def _apply(values, sample) -> np.ndarray:
    rgb = np.array([[sample[:3]]], dtype=np.uint8)
    return levels_transform(values)(rgb)[0, 0].astype(np.int64)


# ----------------------------------------------------------------------
# Black and white
# ----------------------------------------------------------------------


def test_black_sets_each_colour_channels_input_black_and_leaves_the_master():
    values = default_values()
    values["rgb_in_black"] = 12

    out = black_point_values(values, (30, 40, 50, 255))

    assert (out["red_in_black"], out["green_in_black"], out["blue_in_black"]) == (30, 40, 50)
    assert out["rgb_in_black"] == 12
    assert {k: v for k, v in out.items() if "in_black" not in k} == {
        k: v for k, v in values.items() if "in_black" not in k
    }
    assert values["red_in_black"] == 0
    assert black_point_values(out, (30, 40, 50, 255)) == out
    assert _apply(out, (30, 40, 50)).tolist() == [0, 0, 0]


def test_white_sets_each_colour_channels_input_white():
    out = white_point_values(default_values(), (200, 210, 220, 128))

    assert (out["red_in_white"], out["green_in_white"], out["blue_in_white"]) == (200, 210, 220)
    assert white_point_values(out, (200, 210, 220, 128)) == out
    assert _apply(out, (200, 210, 220)).tolist() == [255, 255, 255]


@pytest.mark.parametrize(
    ("solver", "knob", "sample", "message"),
    [
        (
            black_point_values,
            "green_in_white",
            (10, 90, 10, 255),
            "Too bright for a black point on Green.",
        ),
        (
            white_point_values,
            "blue_in_black",
            (200, 200, 90, 255),
            "Too dark for a white point on Blue.",
        ),
    ],
)
def test_an_end_point_meeting_the_other_end_is_refused(solver, knob, sample, message):
    values = default_values()
    values[knob] = 90
    kept = dict(values)

    with pytest.raises(ValueError, match=message):
        solver(values, sample)
    assert values == kept


@pytest.mark.parametrize("solver", [black_point_values, white_point_values, grey_point_values])
def test_a_transparent_pixel_is_refused(solver):
    with pytest.raises(ValueError, match=TRANSPARENT_PICK):
        solver(default_values(), (128, 128, 128, 0))


# ----------------------------------------------------------------------
# Grey
# ----------------------------------------------------------------------


def _tangled() -> dict:
    """Every colour channel with its own non-default input and output range."""
    values = default_values()
    for channel, (ib, iw, ob, ow) in {
        "red": (10, 240, 0, 255),
        "green": (20, 220, 30, 230),
        "blue": (0, 200, 10, 250),
    }.items():
        values.update(
            {f"{channel}_in_black": ib, f"{channel}_in_white": iw,
             f"{channel}_out_black": ob, f"{channel}_out_white": ow}
        )
    return values


#: Strongly green, so its luma and its plain mean differ by far more than a
#: code value.
SAMPLE = (80, 180, 60, 255)


def _gamma_one_outputs(values, sample) -> np.ndarray:
    """What each channel stage outputs at gamma 1, unrounded."""
    out = []
    for index, channel in enumerate(("red", "green", "blue")):
        ib, iw = values[f"{channel}_in_black"], values[f"{channel}_in_white"]
        ob, ow = values[f"{channel}_out_black"], values[f"{channel}_out_white"]
        out.append(ob + (sample[index] - ib) / (iw - ib) * (ow - ob))
    return np.array(out)


@pytest.mark.parametrize("brightness", [False, True])
def test_grey_lands_the_pixel_neutral_through_a_non_identity_master(brightness):
    """Positive controls: solve from `v / 255` instead of `t`, or ignore the
    output stage (`u = Y / 255`), and the spread goes red. The master is off
    identity, or the brightness leg would skip luma and could not fail."""
    values = grey_point_values(_tangled(), SAMPLE)
    values.update({"rgb_in_black": 20, "rgb_gamma": 1.3, BRIGHTNESS_ONLY: brightness})

    out = _apply(values, SAMPLE)

    assert out.max() - out.min() <= 1, out.tolist()


def test_grey_keeps_the_luma_the_channels_had_at_gamma_one():
    """Positive control: take the plain mean of the stage outputs as the
    target, and this goes red (a different target alone keeps the spread)."""
    before = float(LUMA @ _gamma_one_outputs(_tangled(), SAMPLE))

    out = _apply(grey_point_values(_tangled(), SAMPLE), SAMPLE)

    assert abs(float(LUMA @ out) - before) <= 1.0


def test_grey_sets_only_the_colour_gammas_and_is_idempotent():
    values = _tangled()
    out = grey_point_values(values, SAMPLE)

    changed = {k for k in out if out[k] != values[k]}
    assert changed == {"red_gamma", "green_gamma", "blue_gamma"}
    assert all(round(out[k], 4) == out[k] for k in changed)
    assert grey_point_values(out, SAMPLE) == out


def test_grey_on_default_values_gives_literal_gammas():
    """Red: the luma 116.16 of (64, 128, 192) over 255 is 0.4555, and
    ln(0.4555) / ln(64 / 255) is 0.5688."""
    out = grey_point_values(default_values(), (64, 128, 192, 255))

    assert (out["red_gamma"], out["green_gamma"], out["blue_gamma"]) == (0.5688, 1.1408, 2.7709)


def test_grey_on_default_values_with_a_grey_pixel_changes_nothing():
    values = default_values()
    assert grey_point_values(values, (128, 128, 128, 255)) == values


@pytest.mark.parametrize(
    ("edit", "sample", "message"),
    [
        ({"green_out_white": 30}, SAMPLE, "Green has no output range"),
        # Green and Blue can output no darker than 200, the dark red needs less.
        ({"green_out_black": 200, "blue_out_black": 200, "red_out_black": 0,
          "red_in_black": 0, "red_in_white": 255, "green_in_black": 0,
          "green_in_white": 255, "blue_in_black": 0, "blue_in_white": 255},
         (30, 128, 128, 255), "Green cannot reach that grey."),
        ({}, (2, 128, 128, 255), "Too dark or too bright on Red"),
        ({}, (128, 128, 253, 255), "Too dark or too bright on Blue"),
        ({}, (20, 30, 194, 255), "Blue would need a gamma outside"),
    ],
)
def test_grey_refusals_keep_every_value(edit, sample, message):
    values = {**_tangled(), **edit}
    kept = dict(values)

    with pytest.raises(ValueError, match=message):
        grey_point_values(values, sample)
    assert values == kept
