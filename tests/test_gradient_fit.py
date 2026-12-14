"""`fit_stops`, `fit_segment` and `joined_stops`: holding a foreign gradient
in a stop list within a level."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.gradient_map import (
    INTERP_LINEAR,
    INTERP_SRGB,
    MAX_STOPS,
    build_ramp_rgba,
    fit_segment,
    fit_stops,
    joined_stops,
    linear_to_srgb,
    srgb_to_linear,
    stops_preset,
    validate_stops,
)

WHOLE = np.arange(256, dtype=np.float64)


def _opaque(red, green, blue):
    return np.stack([red, green, blue, np.full_like(red, 255.0)], axis=1)


def _curve(samples):
    tone = 255.0 * (np.asarray(samples, dtype=np.float64) / 255.0) ** 3
    return _opaque(tone, 255.0 - tone, tone / 2.0)


def _worst(stops, colour_at, interpolation=INTERP_SRGB):
    drawn = build_ramp_rgba(stops, interpolation=interpolation).astype(np.int32)
    truth = np.rint(np.clip(colour_at(WHOLE), 0.0, 255.0)).astype(np.int32)
    return int(np.abs(drawn - truth).max())


def test_a_straight_ramp_fits_to_its_two_ends():
    line = lambda samples: _opaque(*(np.asarray(samples, dtype=np.float64),) * 3)  # noqa: E731
    assert fit_stops(line, WHOLE) == ((0, (0, 0, 0)), (255, (255, 255, 255)))


def test_a_smooth_curve_holds_within_a_level_at_every_position_between_stops():
    stops = fit_stops(_curve, WHOLE)
    assert 2 < len(stops) < MAX_STOPS
    assert _worst(stops, _curve) <= 1


def test_a_curve_in_linear_light_is_fitted_in_that_blend():
    def colour_at(samples):
        near, far = srgb_to_linear(np.array([10.0, 200.0, 30.0])), srgb_to_linear(
            np.array([250.0, 20.0, 90.0])
        )
        t = (np.asarray(samples, dtype=np.float64) / 255.0)[:, None]
        return np.column_stack((linear_to_srgb(near + (far - near) * t), np.full(len(t), 255.0)))

    stops = fit_stops(colour_at, WHOLE, interpolation=INTERP_LINEAR)
    assert len(stops) == 2 and _worst(stops, colour_at, INTERP_LINEAR) <= 1


def test_noise_falls_back_to_one_stop_per_position_and_stays_exact():
    table = np.random.default_rng(5).integers(0, 256, (256, 4)).astype(np.float64)
    table[::2, :3] = 255.0 - table[::2, :3]
    table[:, 3] = 255.0
    table[:, 0] = np.arange(256) % 2 * 255.0
    stops = fit_stops(lambda samples: table[np.asarray(samples).astype(int)], WHOLE)
    assert len(stops) == MAX_STOPS and validate_stops(stops, alpha=True) is None
    assert _worst(stops, lambda samples: table[np.asarray(samples).astype(int)]) == 0


def test_a_fit_needs_two_positions():
    with pytest.raises(ValueError):
        fit_stops(_curve, [7.0, 7.0])


def test_a_jump_between_segments_stays_a_hard_step():
    def low(samples):
        return _opaque(*(np.full(len(samples), 10.0),) * 3)

    def high(samples):
        return _opaque(*(np.full(len(samples), 200.0),) * 3)

    joined = joined_stops((fit_segment(low, 0.0, 99.5), fit_segment(high, 99.5, 255.0)))
    assert [stop[0] for stop in joined] == [0, 99.5, 99.5, 255]
    ramp = build_ramp_rgba(joined)
    assert ramp[99, 0] == 10 and ramp[100, 0] == 200


def test_segments_that_meet_on_one_colour_share_a_stop():
    def rising(samples):
        tone = np.asarray(samples, dtype=np.float64)
        return _opaque(tone, tone, tone)

    joined = joined_stops((fit_segment(rising, 0.0, 100.0), fit_segment(rising, 100.0, 255.0)))
    assert [stop[0] for stop in joined] == [0, 100, 255]


def test_a_segment_keeps_a_midpoint_its_two_ends_can_hold():
    def bent(samples):
        t = np.asarray(samples, dtype=np.float64) / 255.0
        tone = np.where(t <= 0.25, 0.5 * t / 0.25, 0.5 + 0.5 * (t - 0.25) / 0.75) * 255.0
        return _opaque(tone, tone, tone)

    stops = fit_segment(bent, 0.0, 255.0, midpoint=0.25)
    assert len(stops) == 2 and stops[0] == (0, (0, 0, 0), 0.25)


def test_a_midpoint_past_what_a_stop_holds_is_fitted_instead():
    def bent(samples):
        t = np.asarray(samples, dtype=np.float64) / 255.0
        tone = np.where(t <= 0.01, 0.5 * t / 0.01, 0.5 + 0.5 * (t - 0.01) / 0.99) * 255.0
        return _opaque(tone, tone, tone)

    stops = fit_segment(bent, 0.0, 255.0, midpoint=0.01)
    assert all(len(stop) == 2 for stop in stops) and len(stops) > 2
    assert _worst(stops, bent) <= 1


def test_blending_two_alphas_apart_is_fitted_since_a_stop_weights_its_neighbours():
    left, right = np.array([255.0, 0.0, 0.0, 255.0]), np.array([0.0, 0.0, 255.0, 0.0])

    def separately(samples):
        t = (np.asarray(samples, dtype=np.float64) / 255.0)[:, None]
        return left + (right - left) * t

    stops = fit_segment(separately, 0.0, 255.0)
    assert len(stops) > 2 and _worst(stops, separately) <= 1


def test_an_imported_preset_has_smooth_and_reverse_off():
    stops = ((0, (0, 0, 0)), (255, (9, 9, 9)))
    assert stops_preset(stops, INTERP_LINEAR) == {
        "source": "stops",
        "gradient": stops,
        "reverse": False,
        "interpolation": INTERP_LINEAR,
        "smooth": False,
    }
