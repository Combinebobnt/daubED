"""The favourites strip's model: an app-level list of RGBA colours.

Qt-free by construction. What is pinned here is the three rules the strip's UI
leans on: a full strip refuses rather than evicts, a colour already present
takes no second slot (judged on all four channels), and a stored blob with bad
entries loses those entries rather than being repaired or thrown away whole.
"""

import numpy as np
import pytest

from daubed.core.availability import Availability
from daubed.core.favourites import (
    CAPACITY,
    FULL_REASON,
    PRESENT_REASON,
    RECENT_CAPACITY,
    SAME_COLOUR_REASON,
    FavouriteColours,
    RecentColours,
    from_hex,
    to_hex,
)

RED = (255, 0, 0, 255)
HALF_RED = (255, 0, 0, 128)
GREEN = (0, 255, 0, 255)
BLUE = (0, 0, 255, 255)


def full_strip() -> FavouriteColours:
    strip = FavouriteColours()
    for i in range(CAPACITY):
        strip = strip.add((i, 0, 0, 255))
    return strip


def distinct(count: int) -> tuple[tuple[int, int, int, int], ...]:
    """`count` different valid colours, past 256 too."""
    return tuple((i % 256, i // 256, 0, 255) for i in range(count))


def test_a_new_strip_is_empty():
    strip = FavouriteColours()
    assert len(strip) == 0
    assert list(strip) == []
    assert not strip.is_full


def test_the_starter_set_has_a_grey_row_halved_hues_and_an_earth_row_and_bare_stays_empty():
    """Relations for the 16x2 default strip: 32 distinct colours, one fully
    transparent; the top row opens with a grey ramp brightening from black to
    white, and from column 8 each bottom colour is the bright hue above it at
    half brightness, rounded down; the bottom row opens with eight opaque
    non-grey earth tones. The bare constructor stays empty because Clear
    means empty."""
    columns = 16  # the strip's default width, kept local: this suite stays Qt-free
    starter = FavouriteColours.starter()
    colours = starter.colours
    assert len(colours) == 2 * columns
    assert len(set(colours)) == len(colours)
    assert [c for c in colours if c[3] != 255] == [(0, 0, 0, 0)]
    top, bottom = colours[:columns], colours[columns:]
    greys = top[:7]
    assert greys[0] == (0, 0, 0, 255) and greys[-1] == (255, 255, 255, 255)
    assert all(r == g == b and a == 255 for r, g, b, a in greys)
    assert all(a[0] < b[0] for a, b in zip(greys, greys[1:]))
    for full, halved in zip(top[8:], bottom[8:]):
        assert max(full[:3]) == 255 and full[3] == 255
        assert halved == (*(v // 2 for v in full[:3]), 255)
    for r, g, b, a in bottom[:8]:
        assert a == 255 and not r == g == b
    assert len(FavouriteColours()) == 0
    assert FavouriteColours.starter() == starter


def test_the_starter_set_is_the_approved_one_exactly():
    """The relations above admit many sets; this pins the one chosen."""
    from daubed.core.favourites import STARTER_COLOURS

    expected = (
        (0, 0, 0, 255), (42, 42, 42, 255), (85, 85, 85, 255), (127, 127, 127, 255),
        (170, 170, 170, 255), (212, 212, 212, 255), (255, 255, 255, 255), (0, 0, 0, 0),
        (255, 0, 0, 255), (255, 127, 0, 255), (255, 255, 0, 255), (0, 255, 0, 255),
        (0, 255, 255, 255), (0, 0, 255, 255), (127, 0, 255, 255), (255, 0, 255, 255),
        (240, 200, 160, 255), (200, 160, 100, 255), (122, 69, 40, 255), (70, 41, 26, 255),
        (127, 159, 63, 255), (47, 79, 31, 255), (127, 175, 223, 255), (63, 79, 111, 255),
        (127, 0, 0, 255), (127, 63, 0, 255), (127, 127, 0, 255), (0, 127, 0, 255),
        (0, 127, 127, 255), (0, 0, 127, 255), (63, 0, 127, 255), (127, 0, 127, 255),
    )
    assert STARTER_COLOURS == expected
    assert FavouriteColours.starter().colours == expected


def test_deduplicated_keeps_first_occurrences_in_order_and_alpha_variants():
    colours = [RED, GREEN, RED, HALF_RED, GREEN, BLUE]
    assert FavouriteColours.deduplicated(colours).colours == (RED, GREEN, HALF_RED, BLUE)


def test_deduplicated_refuses_more_distinct_colours_than_fit():
    """256 repeats of nothing new fit; a 257th distinct colour is refused,
    never truncated away."""
    assert len(FavouriteColours.deduplicated(distinct(256) + distinct(256))) == 256
    with pytest.raises(ValueError):
        FavouriteColours.deduplicated(distinct(257))


def test_add_returns_a_new_value_and_leaves_the_old_one_alone():
    empty = FavouriteColours()
    one = empty.add(RED)
    assert list(one) == [RED]
    assert len(empty) == 0


def test_the_strip_is_frozen():
    strip = FavouriteColours().add(RED)
    with pytest.raises(AttributeError):
        strip.colours = ()


def test_add_keeps_insertion_order():
    strip = FavouriteColours().add(BLUE).add(RED).add(GREEN)
    assert list(strip) == [BLUE, RED, GREEN]
    assert strip[1] == RED


def test_adding_a_colour_already_present_takes_no_second_slot():
    strip = FavouriteColours().add(RED).add(GREEN)
    again = strip.add(RED)
    assert again is strip
    assert list(again) == [RED, GREEN]


def test_alpha_participates_in_the_duplicate_check():
    """An opaque and a half-transparent red are two favourites: an indexed
    palette can hold both as different entries."""
    strip = FavouriteColours().add(RED).add(HALF_RED)
    assert list(strip) == [RED, HALF_RED]
    assert len(strip.add(RED)) == 2


def test_a_numpy_colour_is_stored_as_plain_ints_and_dedupes_against_a_tuple():
    strip = FavouriteColours().add(np.array(RED, dtype=np.uint8))
    assert list(strip) == [RED]
    assert all(type(c) is int for c in strip[0])
    assert strip.add(RED) is strip
    assert np.array(RED, dtype=np.uint8) in strip


def test_a_full_strip_refuses_and_says_so_rather_than_evicting():
    strip = full_strip()
    assert len(strip) == CAPACITY
    assert strip.is_full
    before = list(strip)
    with pytest.raises(ValueError, match="full"):
        strip.add(BLUE)
    assert list(strip) == before


def test_a_full_strip_still_accepts_a_duplicate_as_a_no_op():
    strip = full_strip()
    assert strip.add(strip[0]) is strip


def test_a_whole_256_colour_palette_fits_and_a_257th_colour_does_not():
    """The literal bound, so a palette file of any supported format loads in
    one go. A duplicate takes no slot, and an alpha variant is a new colour."""
    strip = FavouriteColours(distinct(256))
    assert len(strip) == 256
    assert strip.is_full
    assert strip.add(distinct(256)[10]) is strip
    with pytest.raises(ValueError, match="full"):
        strip.add((0, 0, 1, 255))
    with pytest.raises(ValueError, match="full"):
        strip.add((0, 0, 0, 128))
    room = FavouriteColours(distinct(255))
    assert len(room.add((0, 0, 0, 128))) == 256


def test_a_stored_32_colour_strip_from_before_the_larger_capacity_survives():
    blob = [to_hex(c) for c in distinct(32)]
    assert FavouriteColours.from_json_ready(blob).colours == distinct(32)


@pytest.mark.parametrize(
    "bad",
    [
        (255, 0, 0),
        (255, 0, 0, 255, 0),
        (256, 0, 0, 255),
        (-1, 0, 0, 255),
        (1.5, 0, 0, 255),
        ("255", 0, 0, 255),
        (None, 0, 0, 255),
        (True, 0, 0, 255),
        "#ff0000ff",
        None,
    ],
)
def test_add_rejects_anything_that_is_not_four_channels_in_range(bad):
    with pytest.raises(ValueError):
        FavouriteColours().add(bad)


def test_constructing_directly_is_validated_too():
    with pytest.raises(ValueError):
        FavouriteColours((RED, RED))
    with pytest.raises(ValueError):
        FavouriteColours(distinct(CAPACITY + 1))
    with pytest.raises(ValueError):
        FavouriteColours(((256, 0, 0, 255),))


def test_add_availability_names_both_refusals():
    assert FavouriteColours().add_availability(RED) == Availability(True)
    present = FavouriteColours().add(RED).add_availability(RED)
    assert present == Availability(False, PRESENT_REASON)
    full = full_strip().add_availability(BLUE)
    assert full == Availability(False, FULL_REASON)


def test_add_availability_of_a_present_colour_on_a_full_strip_says_present():
    strip = full_strip()
    assert strip.add_availability(strip[0]).reason == PRESENT_REASON


def test_remove_drops_one_slot_and_keeps_the_rest_in_order():
    strip = FavouriteColours().add(RED).add(GREEN).add(BLUE)
    assert list(strip.remove(1)) == [RED, BLUE]
    assert list(strip.remove(0)) == [GREEN, BLUE]
    assert list(strip.remove(2)) == [RED, GREEN]
    assert list(strip) == [RED, GREEN, BLUE]


@pytest.mark.parametrize("slot", [-1, 3, 99])
def test_remove_out_of_range_is_an_index_error_not_a_wraparound(slot):
    strip = FavouriteColours().add(RED).add(GREEN).add(BLUE)
    with pytest.raises(IndexError):
        strip.remove(slot)


def test_a_removed_slot_frees_room_on_a_full_strip():
    strip = full_strip().remove(0)
    assert not strip.is_full
    assert list(strip.add(BLUE))[-1] == BLUE


RGB = FavouriteColours((RED, GREEN, BLUE))
WHITE = (255, 255, 255, 255)


@pytest.mark.parametrize(
    ("slot", "expected"),
    [
        (0, (WHITE, RED, GREEN, BLUE)),
        (1, (RED, WHITE, GREEN, BLUE)),
        (3, (RED, GREEN, BLUE, WHITE)),
    ],
)
def test_insert_puts_a_colour_at_any_position_including_the_end(slot, expected):
    assert RGB.insert(slot, WHITE).colours == expected
    assert RGB.colours == (RED, GREEN, BLUE)


def test_insert_matches_add_at_the_end_and_takes_no_second_slot():
    assert RGB.insert(len(RGB), WHITE) == RGB.add(WHITE)
    assert RGB.insert(0, BLUE) is RGB


@pytest.mark.parametrize("slot", [-1, 4, True])
def test_insert_out_of_range_is_an_index_error(slot):
    with pytest.raises(IndexError):
        RGB.insert(slot, WHITE)


def test_insert_into_a_full_strip_refuses_with_the_full_reason():
    with pytest.raises(ValueError, match="full"):
        full_strip().insert(0, WHITE)
    assert full_strip().insert(5, (3, 0, 0, 255)) == full_strip()


@pytest.mark.parametrize(
    ("slot", "colour", "expected"),
    [
        (0, WHITE, (WHITE, GREEN, BLUE)),
        (2, WHITE, (RED, GREEN, WHITE)),
        (1, HALF_RED, (RED, HALF_RED, BLUE)),
    ],
)
def test_replace_changes_one_slot_in_place(slot, colour, expected):
    assert RGB.replace(slot, colour).colours == expected
    assert RGB.replace_availability(slot, colour) == Availability(True)


def test_replacing_a_slot_with_its_own_colour_is_a_reported_no_op():
    assert RGB.replace(1, GREEN) is RGB
    assert RGB.replace_availability(1, GREEN) == Availability(False, SAME_COLOUR_REASON)


def test_replacing_with_a_colour_another_slot_holds_refuses():
    with pytest.raises(ValueError, match="already a favourite"):
        RGB.replace(0, BLUE)
    assert RGB.replace_availability(0, BLUE) == Availability(False, PRESENT_REASON)


@pytest.mark.parametrize("slot", [-1, 3])
def test_replace_out_of_range_is_an_index_error(slot):
    with pytest.raises(IndexError):
        RGB.replace(slot, WHITE)
    with pytest.raises(IndexError):
        RGB.replace_availability(slot, WHITE)


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        (0, 2, (GREEN, BLUE, RED)),
        (2, 0, (BLUE, RED, GREEN)),
        (0, 1, (GREEN, RED, BLUE)),
        (1, 2, (RED, BLUE, GREEN)),
    ],
)
def test_move_counts_the_target_after_the_colour_is_taken_out(source, target, expected):
    assert RGB.move(source, target).colours == expected


def test_moving_a_colour_to_where_it_is_returns_the_same_value():
    assert RGB.move(1, 1) is RGB


@pytest.mark.parametrize(("source", "target"), [(-1, 0), (0, 3), (3, 0)])
def test_move_out_of_range_is_an_index_error(source, target):
    with pytest.raises(IndexError):
        RGB.move(source, target)


def test_clear_empties_the_strip():
    strip = FavouriteColours().add(RED).add(GREEN)
    assert len(strip.clear()) == 0
    assert len(strip) == 2


def test_hex_form_writes_alpha_even_when_opaque():
    assert to_hex(RED) == "#ff0000ff"
    assert to_hex((0x12, 0xAB, 0x0C, 0x80)) == "#12ab0c80"


def test_hex_parses_case_insensitively():
    assert from_hex("#12AB0C80") == (0x12, 0xAB, 0x0C, 0x80)


@pytest.mark.parametrize(
    "bad",
    [
        "#ff0000",
        "ff0000ff",
        "#ff0000ff0",
        "#gg0000ff",
        "#+f0000ff",
        "#f_0000ff",
        " #ff0000ff",
        "#ff0000ff\n",
        "",
        None,
        255,
        ["#ff0000ff"],
    ],
)
def test_from_hex_refuses_anything_but_exactly_eight_digits(bad):
    assert from_hex(bad) is None


def test_json_round_trip_keeps_order_and_alpha():
    strip = FavouriteColours().add(HALF_RED).add(BLUE).add(RED)
    blob = strip.to_json_ready()
    assert blob == ["#ff000080", "#0000ffff", "#ff0000ff"]
    assert FavouriteColours.from_json_ready(blob) == strip


def test_a_full_strip_round_trips():
    strip = full_strip()
    assert FavouriteColours.from_json_ready(strip.to_json_ready()) == strip


def test_malformed_entries_are_discarded_and_the_good_ones_kept():
    blob = ["#ff0000ff", "#ff0000", 7, None, {"r": 1}, "#zz0000ff", "#0000ffff"]
    strip = FavouriteColours.from_json_ready(blob)
    assert list(strip) == [RED, BLUE]


def test_a_repeated_stored_colour_keeps_its_first_slot_only():
    blob = ["#ff0000ff", "#0000ffff", "#FF0000FF", "#ff000080"]
    strip = FavouriteColours.from_json_ready(blob)
    assert list(strip) == [RED, BLUE, HALF_RED]


def test_a_stored_blob_past_capacity_keeps_the_first_capacity_colours():
    blob = [to_hex(c) for c in distinct(CAPACITY + 5)]
    strip = FavouriteColours.from_json_ready(blob)
    assert len(strip) == CAPACITY
    assert strip[CAPACITY - 1] == distinct(CAPACITY)[-1]


def test_capacity_counts_kept_colours_not_raw_entries():
    blob = ["junk"] * 10 + [to_hex((i, 0, 0, 255)) for i in range(CAPACITY)]
    assert len(FavouriteColours.from_json_ready(blob)) == CAPACITY


@pytest.mark.parametrize("blob", [None, "#ff0000ff", {"a": 1}, 3, ("#ff0000ff",)])
def test_a_blob_that_is_not_a_list_yields_an_empty_strip(blob):
    assert len(FavouriteColours.from_json_ready(blob)) == 0


def test_recent_pushes_to_the_front_without_changing_the_old_value():
    empty = RecentColours()
    first = empty.pushed(RED)
    assert empty.colours == ()
    assert first.colours == (RED,)
    assert first.pushed(GREEN).pushed(BLUE).colours == (BLUE, GREEN, RED)


def test_a_recent_repeat_moves_to_the_front_without_duplicating():
    recent = RecentColours((BLUE, GREEN, RED))
    assert recent.pushed(RED).colours == (RED, BLUE, GREEN)
    assert recent.pushed(BLUE).colours == recent.colours


def test_recents_keep_ten_and_drop_the_oldest():
    assert RECENT_CAPACITY == 10
    recent = RecentColours()
    for colour in distinct(12):
        recent = recent.pushed(colour)
    assert recent.colours == tuple(reversed(distinct(12)[2:]))
    assert FavouriteColours(recent.colours).colours == recent.colours


def test_recent_alpha_variants_are_distinct_and_numpy_is_normalised():
    recent = RecentColours().pushed(RED).pushed(HALF_RED)
    assert recent.colours == (HALF_RED, RED)
    recent = recent.pushed(np.array(RED, dtype=np.uint8))
    assert recent.colours == (RED, HALF_RED)
    assert all(type(channel) is int for colour in recent.colours for channel in colour)


def test_recent_is_frozen_and_has_no_persisted_form():
    recent = RecentColours([list(RED)])
    assert recent.colours == (RED,)
    with pytest.raises(AttributeError):
        recent.colours = ()
    assert not hasattr(recent, "to_json_ready")
    assert not hasattr(recent, "from_json_ready")


@pytest.mark.parametrize(
    "bad", [None, (1, 2, 3), (256, 0, 0, 255), (True, 0, 0, 255),
            (1.5, 0, 0, 255), ("1", 0, 0, 255)],
)
def test_recent_rejects_invalid_colours_on_push_and_construction(bad):
    with pytest.raises(ValueError):
        RecentColours().pushed(bad)
    with pytest.raises(ValueError):
        RecentColours((bad,))


def test_recent_direct_construction_refuses_repeats_and_over_capacity():
    with pytest.raises(ValueError, match="repeat"):
        RecentColours((RED, RED))
    with pytest.raises(ValueError, match="10"):
        RecentColours(distinct(11))
