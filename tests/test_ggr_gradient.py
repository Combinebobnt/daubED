"""GIMP `.ggr` import, on synthetic files only. The formulas are restated here
from GIMP's `gimpgradient.c`, so a slip in the reader cannot agree with itself."""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.core.gradient_map import build_ramp_rgba
from daubed.io import ggr_gradient
from daubed.io.ggr_gradient import GgrGradientError, read_ggr_gradient

BLACK = (0, 0, 0, 1)
WHITE = (1, 1, 1, 1)
RED = (1, 0, 0, 1)
BLUE = (0, 0, 1, 1)


def _line(left, middle, right, near, far, blending=0, colouring=0, ends=(0, 0)):
    numbers = (left, middle, right, *near, *far)
    return " ".join(f"{n:.6f}" for n in numbers) + f" {blending} {colouring} {ends[0]} {ends[1]}"


def _write(tmp_path, *lines, name="Test Ramp", count=None):
    header = ["GIMP Gradient", *([f"Name: {name}"] if name is not None else [])]
    text = "\n".join([*header, str(len(lines) if count is None else count), *lines]) + "\n"
    path = tmp_path / "file-stem.ggr"
    path.write_text(text, encoding="utf-8")
    return path


def _read(tmp_path, *lines, **kwargs):
    return read_ggr_gradient(_write(tmp_path, *lines, **kwargs))


def _ramp(values):
    return build_ramp_rgba(values["gradient"], interpolation=values["interpolation"])


def _refused(tmp_path, words, *lines, **kwargs):
    with pytest.raises(GgrGradientError) as caught:
        _read(tmp_path, *lines, **kwargs)
    assert words in str(caught.value)


def test_a_linear_two_segment_file_maps_exactly_midpoint_included(tmp_path):
    name, values = _read(
        tmp_path, _line(0, 0.15, 0.5, BLACK, RED), _line(0.5, 0.75, 1, RED, BLUE)
    )
    assert name == "Test Ramp"
    (first, second, third) = values["gradient"]
    assert first[0] == 0 and first[1] == (0, 0, 0) and first[2] == pytest.approx(0.3)
    assert second[0] == 127.5 and second[1] == (255, 0, 0)
    assert third[:2] == (255, (0, 0, 255))
    assert values["source"] == "stops" and values["interpolation"] == "srgb"
    assert values["smooth"] is False and values["reverse"] is False


def test_the_midpoint_lands_the_half_blend_on_the_files_middle(tmp_path):
    """The revert control: a middle read as 0.5 puts the half blend at 127."""
    _name, values = _read(tmp_path, _line(0, 0.2, 1, BLACK, WHITE))
    ramp = _ramp(values)
    assert abs(int(ramp[51, 0]) - 128) <= 1
    assert abs(int(ramp[153, 0]) - 191) <= 1


def test_a_name_falls_back_to_the_file_stem(tmp_path):
    assert _read(tmp_path, _line(0, 0.5, 1, BLACK, WHITE), name=None)[0] == "file-stem"
    assert _read(tmp_path, _line(0, 0.5, 1, BLACK, WHITE), name="  ")[0] == "file-stem"


def test_an_older_line_without_end_types_reads(tmp_path):
    line = " ".join(_line(0, 0.5, 1, BLACK, WHITE).split()[:13])
    assert _read(tmp_path, line)[1]["gradient"] == ((0, (0, 0, 0)), (255, (255, 255, 255)))


def test_a_step_segment_is_a_hard_step_at_its_middle(tmp_path):
    _name, values = _read(tmp_path, _line(0, 0.4, 1, RED, BLUE, blending=5))
    assert [stop[0] for stop in values["gradient"]] == [0, 102, 102, 255]
    ramp = _ramp(values)
    assert tuple(ramp[101, :3]) == (255, 0, 0) and tuple(ramp[102, :3]) == (0, 0, 255)


@pytest.mark.parametrize(
    ("middle", "expected"),
    (
        (0.0, ((0, (0, 0, 255)), (255, (0, 0, 255)))),
        (1.0, ((0, (255, 0, 0)), (255, (255, 0, 0)), (255, (0, 0, 255)))),
    ),
)
def test_a_step_at_either_end_of_its_segment(tmp_path, middle, expected):
    assert _read(tmp_path, _line(0, middle, 1, RED, BLUE, blending=5))[1]["gradient"] == expected


def test_neighbouring_segments_of_different_colours_meet_in_a_hard_step(tmp_path):
    _name, values = _read(
        tmp_path, _line(0, 0.25, 0.5, BLACK, RED), _line(0.5, 0.75, 1, BLUE, WHITE)
    )
    assert [stop[0] for stop in values["gradient"]] == [0, 127.5, 127.5, 255]
    ramp = _ramp(values)
    assert ramp[127, 0] >= 250 and ramp[128, 0] <= 5


def _assert_within_a_level(values, factor, near, far):
    ramp = _ramp(values)[:, :3].astype(int)
    near, far = np.array(near[:3]) * 255.0, np.array(far[:3]) * 255.0
    for x in range(256):
        expected = near + (far - near) * factor(x / 255.0)
        assert np.abs(ramp[x] - np.rint(expected)).max() <= 1, x


def test_a_curved_segment_holds_within_a_level_of_gimps_formula(tmp_path):
    _name, values = _read(tmp_path, _line(0, 0.25, 1, BLACK, WHITE, blending=1))
    assert len(values["gradient"]) > 2

    def factor(pos):
        return 0.0 if pos == 0 else math.exp(-math.log(2) * math.log(pos) / math.log(0.25))

    _assert_within_a_level(values, factor, BLACK, WHITE)


@pytest.mark.parametrize(
    ("blending", "factor"),
    (
        (2, lambda p: (math.sin(-math.pi / 2 + math.pi * p) + 1) / 2),
        (3, lambda p: math.sqrt(1 - (p - 1) ** 2)),
        (4, lambda p: 1 - math.sqrt(1 - p**2)),
    ),
)
def test_sine_and_sphere_segments_hold_within_a_level(tmp_path, blending, factor):
    _name, values = _read(tmp_path, _line(0, 0.5, 1, BLACK, WHITE, blending=blending))
    _assert_within_a_level(values, factor, BLACK, WHITE)


def test_hsv_counter_clockwise_walks_the_wheel_upward_from_red_to_blue(tmp_path):
    _name, values = _read(tmp_path, _line(0, 0.5, 1, RED, BLUE, colouring=1))
    ramp = _ramp(values)
    # Red to blue upward is 240 degrees, so halfway along is pure green.
    assert np.abs(ramp[127, :3].astype(int) - (0, 255, 0)).max() <= 3
    assert tuple(ramp[0, :3]) == (255, 0, 0) and tuple(ramp[255, :3]) == (0, 0, 255)


def test_hsv_clockwise_goes_the_other_way_through_magenta(tmp_path):
    _name, values = _read(tmp_path, _line(0, 0.5, 1, RED, BLUE, colouring=2))
    # Clockwise from red to blue is 120 degrees, so halfway along is magenta.
    assert np.abs(_ramp(values)[127, :3].astype(int) - (255, 0, 255)).max() <= 3


def test_two_ends_of_one_hue_are_a_full_turn_as_in_gimp(tmp_path):
    _name, values = _read(tmp_path, _line(0, 0.5, 1, RED, RED, colouring=1))
    assert np.abs(_ramp(values)[127, :3].astype(int) - (0, 255, 255)).max() <= 3


def test_blending_alpha_keeps_colour_and_alpha_separate_as_gimp_does(tmp_path):
    near, far = (1, 0, 0, 1), (0, 0, 1, 0)
    _name, values = _read(tmp_path, _line(0, 0.5, 1, near, far))
    ramp = _ramp(values).astype(int)
    assert np.abs(ramp[127, :3] - (128, 0, 127)).max() <= 1
    assert abs(ramp[127, 3] - 128) <= 1


def test_a_middle_outside_the_midpoint_range_is_fitted(tmp_path):
    _name, values = _read(tmp_path, _line(0, 0.01, 1, BLACK, WHITE))
    assert all(len(stop) == 2 for stop in values["gradient"])

    def factor(pos):
        return 0.5 * pos / 0.01 if pos <= 0.01 else 0.5 + 0.5 * (pos - 0.01) / 0.99

    _assert_within_a_level(values, factor, BLACK, WHITE)


def test_a_seam_written_a_rounding_apart_is_one_position(tmp_path):
    _name, values = _read(
        tmp_path, _line(0, 0.25, 0.500001, BLACK, RED), _line(0.500002, 0.75, 1, RED, BLUE)
    )
    assert len(values["gradient"]) == 3


def test_a_segment_of_no_width_is_dropped(tmp_path):
    _name, values = _read(
        tmp_path,
        _line(0, 0.25, 0.5, BLACK, RED),
        _line(0.5, 0.5, 0.5, WHITE, WHITE),
        _line(0.5, 0.75, 1, RED, BLUE),
    )
    assert len(values["gradient"]) == 3


@pytest.mark.parametrize("ends", ((1, 0), (0, 2), (3, 0), (0, 4)))
def test_an_end_from_gimps_foreground_or_background_is_refused(tmp_path, ends):
    _refused(tmp_path, "foreground or background", _line(0, 0.5, 1, BLACK, WHITE, ends=ends))


@pytest.mark.parametrize("count", ("x", "0", "-1", "2", "300"))
def test_a_malformed_count_is_refused(tmp_path, count):
    with pytest.raises(GgrGradientError):
        _read(tmp_path, _line(0, 0.5, 1, BLACK, WHITE), count=count)


def test_a_file_holding_more_than_its_count_is_refused(tmp_path):
    _refused(
        tmp_path,
        "says 1",
        _line(0, 0.25, 0.5, BLACK, RED),
        _line(0.5, 0.75, 1, RED, BLUE),
        count=1,
    )


@pytest.mark.parametrize("bad", ("nan", "inf", "1_0", "1.5", "-0.5", "x"))
def test_a_number_that_is_not_one_in_range_is_refused(tmp_path, bad):
    fields = _line(0, 0.5, 1, BLACK, WHITE).split()
    fields[4] = bad
    with pytest.raises(GgrGradientError):
        _read(tmp_path, " ".join(fields))


@pytest.mark.parametrize(
    ("line", "words"),
    (
        (_line(0, 0.5, 0.25, BLACK, WHITE), "out of order"),
        (_line(0, 0.5, 1, BLACK, WHITE, blending=6), "does not know"),
        (_line(0, 0.5, 1, BLACK, WHITE, colouring=3), "does not know"),
        (_line(0.1, 0.5, 1, BLACK, WHITE), "0 to 1"),
        (_line(0, 0.5, 0.9, BLACK, WHITE), "0 to 1"),
        ("0 0.5 1", "not 13 or 15"),
    ),
)
def test_a_malformed_segment_is_refused(tmp_path, line, words):
    _refused(tmp_path, words, line)


def test_a_gap_between_segments_is_refused(tmp_path):
    _refused(
        tmp_path, "gap", _line(0, 0.2, 0.4, BLACK, RED), _line(0.6, 0.8, 1, RED, BLUE)
    )


def test_a_gradient_past_the_stop_limit_after_fitting_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(ggr_gradient, "MAX_STOPS", 3)
    _refused(tmp_path, "at most 3", _line(0, 0.25, 1, BLACK, WHITE, blending=1))


def test_a_file_that_is_not_a_gradient_is_refused(tmp_path):
    path = tmp_path / "x.ggr"
    for data in (b"", b"GIMP Palette\n", b"GIMP Gradient\nName: x\n", b"\xff\xfe\x00"):
        path.write_bytes(data)
        with pytest.raises(GgrGradientError):
            read_ggr_gradient(path)


def test_the_read_is_bounded(tmp_path):
    path = tmp_path / "huge.ggr"
    path.write_bytes(b"GIMP Gradient\n" + b" " * ggr_gradient.MAX_BYTES)
    with pytest.raises(GgrGradientError) as caught:
        read_ggr_gradient(path)
    assert "too large" in str(caught.value)


def test_a_missing_file_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        read_ggr_gradient(tmp_path / "missing.ggr")


@pytest.mark.parametrize(
    "line",
    [
        "0 0.5 1 0 0 0 1 1 1 1 1 \u00b2 0",
        "0 0.5 1 0 0 0 1 1 1 1 1 " + "1" * 5000 + " 0",
    ],
)
def test_a_type_field_that_is_not_a_small_number_is_worded(line):
    with pytest.raises(GgrGradientError, match="not a type"):
        ggr_gradient.parse_segments(f"GIMP Gradient\n1\n{line}\n")


def test_a_huge_segment_count_is_worded():
    with pytest.raises(GgrGradientError, match="no segment count"):
        ggr_gradient.parse_segments("GIMP Gradient\n" + "1" * 5000 + "\n")
