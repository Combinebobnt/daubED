"""Doom sprite lump names: parsing and the previous-frame pick."""

from __future__ import annotations

import pytest

from daubed.core.sprite_names import SpriteName, parse, previous_frame


def test_a_one_pair_name_parses():
    assert parse("TROOA1") == SpriteName("TROO", "A", "1")


def test_a_two_pair_name_keeps_the_mirrored_pair_apart():
    assert parse("TROOA2A8") == SpriteName("TROO", "A", "2", ("A", "8"))


def test_parsing_ignores_case():
    assert parse("trooa1") == SpriteName("TROO", "A", "1")


@pytest.mark.parametrize("frame", ["[", "\\", "]", "^"])
def test_the_four_extra_frames_parse(frame):
    assert parse(f"TROO{frame}1").frame == frame


@pytest.mark.parametrize("rotation", list("0123456789ABCDEFG"))
def test_all_sixteen_rotations_and_zero_parse(rotation):
    assert parse(f"TROOA{rotation}").rotation == rotation


@pytest.mark.parametrize(
    "stem", ["", None, "TROO", "TROOA", "TROOA1A", "TROOA1A8X", "TROOAH", "TR.OA1", "sprite_sheet"]
)
def test_other_names_are_not_sprite_names(stem):
    assert parse(stem) is None


def _pick(active, *names):
    return previous_frame(active, [(name, name) for name in names])


def test_the_previous_frame_is_the_nearest_earlier_one():
    assert _pick("TROOC1", "TROOA1", "TROOB1", "TROOD1") == "TROOB1"


def test_the_first_frame_falls_back_to_the_nearest_later_one():
    assert _pick("TROOA1", "TROOC1", "TROOB1") == "TROOB1"


def test_nothing_matches_with_no_other_frame_open():
    assert _pick("TROOA1", "POSSA1", "TROOA2") is None


def test_the_extra_frames_order_after_z_by_character_code():
    assert _pick("TROO]1", "TROOZ1", "TROO[1", "TROO\\1", "TROO^1") == "TROO\\1"


def test_rotation_zero_matches_only_zero():
    assert _pick("TROOB0", "TROOA1", "TROOA0") == "TROOA0"
    assert _pick("TROOB1", "TROOA0") is None


def test_a_second_pair_is_never_matched_on():
    """TROOA2A8's frame A at rotation 8 is drawn mirrored; it must not stand
    in for rotation 8."""
    assert _pick("TROOB8", "TROOA2A8") is None
    assert _pick("TROOB2", "TROOA2A8") == "TROOA2A8"


def test_a_tie_goes_to_the_first_in_order():
    assert previous_frame("TROOB1", [("TROOA1", 1), ("trooa1", 2)]) == 1


def test_an_unparseable_active_name_picks_nothing():
    assert _pick("Untitled", "TROOA1") is None
