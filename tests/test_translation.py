"""ZDoom `Translation` strings: `core/translation.py`.

Every expected table here is worked by hand from the engine lines the
module docstring names, not computed by a second copy of the arithmetic. The
palette is a grey ramp (entry i is (i, i, i)), so the colour matcher's answer
for a grey is that grey's own level, clamped to 1..254.
"""

import numpy as np
import pytest

from daubed.core.palette import Palette
from daubed.core.translation import (
    TranslationError,
    parse,
    split_clauses,
    translation_table,
)


def grey_ramp(n: int = 256, **overrides) -> Palette:
    entries = np.zeros((n, 4), dtype=np.uint8)
    entries[:, :3] = np.arange(n, dtype=np.uint8)[:, None]
    entries[:, 3] = 255
    for key, rgba in overrides.items():
        entries[int(key.lstrip("_"))] = rgba
    return Palette(entries=entries, trns_length=None)


def table(text, engine, palette=None):
    return translation_table(text, palette or grey_ramp(), engine).astype(int)


def changed(result) -> dict:
    return {i: int(v) for i, v in enumerate(result) if v != i}


# Index ranges.


@pytest.mark.parametrize(
    "engine, expected",
    [("uzdoom", [0, 1, 1]), ("zandronum", [0, 0, 1])],
)
def test_an_index_range_halfway_step_rounds_per_engine(engine, expected):
    """UZDoom: C round of 0.5 gives 1. Zandronum: 16.16 integer part gives 0."""
    assert list(table("0:2=0:1", engine)[:3]) == expected


@pytest.mark.parametrize(
    "engine, expected",
    [("uzdoom", [2, 1, 1, 0]), ("zandronum", [2, 1, 0, 0])],
)
def test_a_descending_index_range_never_wraps_to_255(engine, expected):
    """Zandronum's step is -131072/3, truncated toward zero to -43690; a
    floored -43691 would end at -1 and wrap to 255."""
    assert list(table("0:3=2:0", engine)[:4]) == expected


@pytest.mark.parametrize("engine", ["uzdoom", "zandronum"])
def test_a_reversed_index_range_swaps_both_ends(engine):
    assert list(table("3:0=0:2", engine)) == list(table("0:3=2:0", engine))


@pytest.mark.parametrize("engine", ["uzdoom", "zandronum"])
def test_a_single_index_takes_the_first_target(engine):
    assert changed(table("5:5=9:200", engine)) == {5: 9}


# Colour ranges.


@pytest.mark.parametrize(
    "engine, expected",
    [("uzdoom", [1, 33, 66, 100]), ("zandronum", [1, 33, 66, 99])],
)
def test_a_colour_range_steps_per_engine(engine, expected):
    """0 to 100 over three steps. UZDoom's doubles reach 100; Zandronum's
    step is 6553600/3 truncated, so its last value is 6553599 >> 16 = 99.
    Black matches 1, since the matcher never picks 0."""
    assert list(table("10:13=[0,0,0]:[100,100,100]", engine)[10:14]) == expected


@pytest.mark.parametrize("engine", ["uzdoom", "zandronum"])
def test_a_descending_colour_range_never_wraps(engine):
    """Zandronum's step -6553600/3 truncates to -2184533 and ends at 1 >> 16
    = 0; a floored step ends at -2, which wraps to 255 as a byte."""
    assert list(table("10:13=[100,100,100]:[0,0,0]", engine)[10:14]) == [100, 66, 33, 1]


@pytest.mark.parametrize("engine", ["uzdoom", "zandronum"])
def test_a_reversed_colour_range_swaps_its_colours(engine):
    forward = table("10:13=[0,0,0]:[100,100,100]", engine)
    assert list(table("13:10=[100,100,100]:[0,0,0]", engine)) == list(forward)


# Desaturation.


@pytest.mark.parametrize("engine", ["uzdoom", "zandronum"])
def test_desaturation_scales_intensity_and_clamps_factors(engine):
    """Entry 20's intensity is 20 * 257 / 256 = 20.078; at factor 2 that is
    40.16, so 40. A factor of 5 clamps to 2."""
    assert changed(table("20:20=%[0,0,0]:[2,2,2]", engine)) == {20: 40}
    assert changed(table("20:20=%[0,0,0]:[5,5,5]", engine)) == {20: 40}
    assert changed(table("20:20=%[0.5,0.5,0.5]:[0.5,0.5,0.5]", engine)) == {20: 127}


@pytest.mark.parametrize("engine", ["uzdoom", "zandronum"])
def test_a_reversed_desaturation_swaps_its_factors(engine):
    forward = table("20:21=%[0,0,0]:[2,2,2]", engine)
    assert list(table("21:20=%[2,2,2]:[0,0,0]", engine)) == list(forward)


# Colourise and tint (UZDoom).


def test_colourise_is_end_exclusive():
    """Entries 30 and 31 are white, so their grey is 1 and they take the
    colour itself; (200, 100, 50) is nearest the grey 117. 32 is untouched."""
    palette = grey_ramp(_30=(255, 255, 255, 255), _31=(255, 255, 255, 255))
    assert changed(table("30:32=#[200,100,50]", "uzdoom", palette)) == {30: 117, 31: 117}


def test_tint_is_end_exclusive_and_mixes_by_percent():
    """Half of 40 and of 41 toward black: 20 and 20.5, truncated to 20."""
    assert changed(table("40:42=@50[0,0,0]", "uzdoom")) == {40: 20, 41: 20}


@pytest.mark.parametrize("text", ["30:32=#[200,100,50]", "40:42=@50[0,0,0]"])
def test_zandronum_refuses_colourise_and_tint(text):
    with pytest.raises(TranslationError, match="Zandronum's DECORATE parser has no # or @"):
        parse(text, "zandronum")


# Clause order.


@pytest.mark.parametrize("engine", ["uzdoom", "zandronum"])
def test_a_later_clause_overrides_an_earlier_one(engine):
    assert changed(table("10:12=50:52, 11:11=99:99", engine)) == {10: 50, 11: 99, 12: 52}


@pytest.mark.parametrize("engine", ["uzdoom", "zandronum"])
def test_colour_clauses_read_the_original_palette_not_the_running_table(engine):
    """20 is first sent to 200; desaturating 20 still reads grey 20."""
    assert changed(table("20:20=200:200, 20:20=%[0,0,0]:[1,1,1]", engine)) == {}


# Parsing.


@pytest.mark.parametrize(
    "text",
    [
        '"112:127=96:111", "128:143=[255,0,0]:[64,0,0]"',
        'Translation "112:127=96:111", "128:143=[255,0,0]:[64,0,0]"',
        "translation 112:127=96:111, 128:143=[255, 0, 0]:[64, 0, 0]",
        'Translation "112:127=96:111", "128:143=[255,0,0]:[64,0,0]";',
        'Translation "112:127=96:111", // the ramp\n  "128:143=[255,0,0]:[64,0,0]" /* red */',
        '"0x70:0x7F=0140:0157", "128:143=[0xFF,0,0]:[64,00,0]"',
    ],
)
def test_the_pasted_shapes_all_parse_alike(text):
    clauses = parse(text, "zandronum")
    assert [(c.kind, c.start, c.end, c.values) for c in clauses] == [
        ("index", 112, 127, (96, 111)),
        ("colour", 128, 143, (255, 0, 0, 64, 0, 0)),
    ]


def test_a_leading_zero_is_octal_as_the_engines_read_it():
    assert parse("010:011=1:2", "uzdoom")[0].start == 8
    with pytest.raises(TranslationError, match="octal"):
        parse("1:2=08:9", "uzdoom")


def test_a_quoted_string_holding_two_clauses_is_refused():
    # The engines apply only the first clause of a quoted string, so baking both would differ in
    # game.
    with pytest.raises(TranslationError, match="only the first clause") as raised:
        split_clauses('"112:127=96:111, 128:143=[255,0,0]:[64,0,0]"')
    assert raised.value.clause == 0
    assert split_clauses('"1:2=[1,2,3]:[4,5,6]"') == ("1:2=[1,2,3]:[4,5,6]",)


def test_a_malformed_tail_names_its_form_with_the_right_article():
    with pytest.raises(TranslationError, match=r"= an index range is written pal1:pal2"):
        parse("1:2=3", "uzdoom")
    with pytest.raises(TranslationError, match=r"= a colour range is written"):
        parse("1:2=[1,2]:[3,4,5]", "uzdoom")


@pytest.mark.parametrize("text", ["Ice", '"Ice"', "Translation Ice", "1", "Translation 2"])
def test_a_standard_translation_is_refused_with_a_reason(text):
    with pytest.raises(TranslationError, match="standard translation"):
        parse(text, "uzdoom")


@pytest.mark.parametrize(
    "text, clause, fragment",
    [
        ("1:2=3:4, 5:6=[1,2]:[3,4,5]", 2, "5:6=[1,2]:[3,4,5]"),
        ("1:2=3:4, 300:301=1:2", 2, "300:301=1:2"),
        ("1:2=3:4,, 5:6=7:8", 2, ""),
        ("1:2=3", 1, "1:2=3"),
        ("1:2=[0,0,256]:[0,0,0]", 1, "1:2=[0,0,256]:[0,0,0]"),
        ("1:2=@101[0,0,0]", 1, "1:2=@101[0,0,0]"),
        ("1:2=3:4 junk", 1, "1:2=3:4 junk"),
    ],
)
def test_an_error_names_the_clause_and_its_text(text, clause, fragment):
    with pytest.raises(TranslationError) as raised:
        parse(text, "uzdoom")
    assert (raised.value.clause, raised.value.fragment) == (clause, fragment)
    assert str(raised.value).startswith(f"Clause {clause} ({fragment})")


@pytest.mark.parametrize("text", ['"1:2=3:4', "1:2=[1,2,3:[4,5,6]", "1:2=3:4]", "", "   "])
def test_malformed_text_as_a_whole_is_refused(text):
    with pytest.raises(TranslationError) as raised:
        split_clauses(text)
    assert raised.value.clause == 0


def test_an_index_past_a_short_palette_is_refused():
    with pytest.raises(TranslationError, match="past this palette"):
        parse("10:20=1:2", "zandronum", palette_size=16)
    with pytest.raises(TranslationError, match="target index 20"):
        parse("1:2=3:20", "zandronum", palette_size=16)
    assert parse("1:2=3:15", "zandronum", palette_size=16)
