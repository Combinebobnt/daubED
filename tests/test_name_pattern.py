"""The Qt-free naming core behind Save Batch As."""

from pathlib import Path

import pytest

from daubed.core import name_pattern as np_
from daubed.core.name_pattern import (
    NOTE_IN_PLACE,
    NOTE_LONG,
    NOTE_REPLACES,
    BatchSource,
    PatternError,
    name_problem,
    parse,
    path_key,
    plan_batch,
)

FOLDER = Path("/data/sprites")


def _rows(*stems, current=None):
    current = current or {}
    return [BatchSource(f"{s}.png", s, current.get(s)) for s in stems]


def _png(_row):
    return ".png"


def _plan(rows, pattern, **kw):
    return plan_batch(rows, pattern, FOLDER, kw.pop("ext_for", _png), **kw)


def _names(plan):
    return [row.target.name if row.target else None for row in plan.rows]


# Tokens


def test_each_token_expands():
    pattern = parse("{name}-{n}-{n:3}-{A}-{a}-{{x}}")
    assert pattern.expand(0, "troo", 1, "A") == "troo-1-001-A-a-{x}"
    assert pattern.expand(2, "troo", 7, "C") == "troo-9-009-E-e-{x}"


def test_padding_never_truncates():
    assert parse("{n:2}").expand(0, "", 123, "A") == "123"


@pytest.mark.parametrize(
    "pattern, message",
    [
        ("X{x}", "Unknown token {x}"),
        ("X{N}", "Unknown token {N}"),
        ("X{n", "Unclosed {"),
        ("X{n{A}}", "Unclosed {"),
        ("{n:0}", "A width must be 1 to 9: {n:0}"),
        ("{n:10}", "A width must be 1 to 9: {n:10}"),
        ("{n:x}", "A width must be 1 to 9: {n:x}"),
        ("X}", "A lone } must be written }}"),
    ],
)
def test_every_pattern_error_names_itself(pattern, message):
    with pytest.raises(PatternError) as caught:
        parse(pattern)
    assert str(caught.value) == message
    plan = _plan(_rows("a"), pattern)
    assert plan.blocked_reason == message
    assert not plan.ok


def test_counter_flags():
    assert not parse("{name}").has_counter
    assert parse("x{n}").has_counter
    assert parse("x{a}").has_counter and parse("x{a}").uses_letters


# Letters


def test_letters_stop_at_z_with_the_shortfall_sentence():
    plan = _plan(_rows(*[f"s{i}" for i in range(30)]), "TROO{A}1")
    assert plan.blocked_reason == "Letters run out at Z: 30 images from A need 4 more"
    assert _names(plan)[25] == "TROOZ1.png"
    assert _names(plan)[26:] == [None] * 4


def test_letters_from_a_later_start():
    pattern = parse("{A}")
    assert pattern.letters_needed(3, "X") == 0
    assert pattern.letters_needed(4, "X") == 1
    plan = _plan(_rows("a", "b", "c"), "F{A}", letter_start="X")
    assert plan.ok and _names(plan) == ["FX.png", "FY.png", "FZ.png"]


# Name problems


@pytest.mark.parametrize(
    "name",
    ["", "a/b", "a\\b", "a:b", "a*b", "a?b", 'a"b', "a<b", "a>b", "a|b", "a\tb",
     "name.", "name ", "CON", "con.png", "Lpt9", "com1.txt", "NUL"],
)
def test_name_problem_refuses(name):
    assert name_problem(name) is not None


@pytest.mark.parametrize("name", ["TROOA1", "brick_01", "CONSOLE", "COM10", "a.b"])
def test_name_problem_accepts(name):
    assert name_problem(name) is None


def test_a_name_problem_blocks_its_row():
    plan = _plan(_rows("a"), "CON")
    assert "reserves" in plan.blocked_reason


# Planning


def test_duplicates_are_blocked_including_a_case_only_pair():
    plan = _plan(_rows("a", "A"), "{name}")
    assert plan.blocked_reason == "2 images would both be a.png: add {n} or {A}"
    plan = _plan(_rows("a", "b", "c"), "X")
    assert plan.blocked_reason == "3 images would all be X.png: add {n} or {A}"


def test_a_case_variant_of_its_own_path_is_not_in_place_and_is_blocked():
    """On a case-sensitive filesystem these are two files, so a folded match
    must not count as a plain Save that skips every other check."""
    own = str(FOLDER / "trooa1.png")
    rows = [BatchSource("trooa1.png", "trooa1", own)]
    plan = _plan(rows, "TROO{A}1", other_entry_paths={path_key(own)},
                 existing_names={"trooa1.png", "TROOA1.png"})
    assert not plan.rows[0].in_place
    assert plan.blocked_reason == (
        "TROOA1.png differs from this image's own file name only in case"
    )


def test_a_symlink_at_the_target_is_judged_by_where_it_points():
    elsewhere = "/elsewhere/y.png"
    links = {"link.png": elsewhere}
    plan = _plan(_rows("a"), "link", links=links, other_entry_paths={path_key(elsewhere)})
    assert plan.blocked_reason == "link.png is open as another image"
    plan = _plan(_rows("a"), "link", links=links, group_member_paths={path_key(elsewhere)})
    assert plan.blocked_reason == "link.png belongs to a document group"


def test_two_names_reaching_one_file_through_a_link_are_duplicates():
    links = {"b.png": str(FOLDER / "a.png")}
    rows = [BatchSource("x", "a"), BatchSource("y", "b")]
    plan = _plan(rows, "{name}", links=links)
    assert "would both be" in plan.blocked_reason


def test_a_folder_problem_blocks():
    plan = _plan(_rows("a"), "X{n}", folder_problem="There is no folder /nope")
    assert plan.blocked_reason == "There is no folder /nope"
    assert not plan.ok


def test_a_pattern_with_no_counter_over_two_rows_gets_the_counter_hint():
    plan = _plan(_rows("a", "b"), "TROOA1")
    assert "add {n} or {A}" in plan.blocked_reason


def test_name_alone_over_distinct_stems_is_allowed():
    plan = _plan(_rows("a", "b"), "{name}", ext_for=lambda row: ".bmp")
    assert plan.ok and _names(plan) == ["a.bmp", "b.bmp"]


def test_a_shifted_set_is_blocked_on_its_first_row():
    a = path_key(FOLDER / "a.png")
    b = path_key(FOLDER / "b.png")
    rows = [BatchSource("a.png", "a", a), BatchSource("b.png", "b", b)]
    plan = _plan(rows, "{a}", letter_start="B", other_entry_paths={a, b})
    assert plan.rows[0].block == "b.png is open as another image"
    assert plan.blocked_reason == plan.rows[0].block


def test_a_target_held_by_an_entry_outside_the_batch_is_blocked():
    other = path_key(FOLDER / "X1.png")
    plan = _plan(_rows("a"), "X{n}", other_entry_paths={other})
    assert plan.blocked_reason == "X1.png is open as another image"


def test_a_group_member_target_is_blocked():
    member = path_key(FOLDER / "X1.png")
    plan = _plan(_rows("a"), "X{n}", group_member_paths={member})
    assert plan.blocked_reason == "X1.png belongs to a document group"


def test_a_row_targeting_its_own_path_is_saved_in_place_even_with_a_second_copy_open():
    own = str(FOLDER / "a.png")
    rows = [BatchSource("a.png (1)", "a", own)]
    plan = _plan(rows, "{name}", other_entry_paths={path_key(own)},
                 group_member_paths={path_key(own)},
                 existing_names={"a.png"})
    assert plan.ok
    assert plan.rows[0].notes == (NOTE_IN_PLACE,)
    assert plan.replace_count == 0


def test_comparison_is_case_folded():
    own = path_key(FOLDER / "Other.PNG")
    plan = _plan(_rows("a"), "other", other_entry_paths={own})
    assert plan.blocked_reason == "other.png is open as another image"


def test_replace_and_lump_notes():
    plan = _plan(_rows("a", "b"), "LONGNAME{n}", existing_names={"longname1.png"})
    assert plan.rows[0].notes == (NOTE_REPLACES, NOTE_LONG)
    assert plan.rows[1].notes == (NOTE_LONG,)
    assert plan.replace_count == 1
    assert _plan(_rows("a"), "EIGHTCH8").rows[0].notes == ()


def test_the_core_appends_the_format_extension_itself():
    plan = _plan(_rows("a"), "X{A}.png", ext_for=lambda row: ".bmp")
    assert _names(plan) == ["XA.png.bmp"]


def test_same_as_each_image_takes_each_rows_own_extension():
    exts = {"a": ".bmp", "b": ".png"}
    plan = _plan(_rows("a", "b"), "{name}_{n:2}", ext_for=lambda row: exts[row.stem])
    assert _names(plan) == ["a_01.bmp", "b_02.png"]


def test_an_empty_batch_is_not_ok():
    assert not _plan([], "{n}").ok


def test_module_exports_resolve():
    for name in np_.__all__:
        assert hasattr(np_, name)
