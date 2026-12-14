"""The Text tool's Qt-free typing buffer and the caret positions it is drawn at."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from daubed.core import text_render
from daubed.core.text_render import BUILTIN_FACE, caret_stops
from daubed.tools import text_edit
from daubed.tools.text_edit import (
    BACKSPACE,
    CHAR,
    CUT,
    DELETE,
    DOCUMENT,
    INSERT,
    LINE,
    MOVE,
    SELECT_ALL,
    WORD,
    TextBuffer,
    TextEdit,
    index_at,
    selection_boxes,
    vertical_target,
    word_at,
)


def _typed(text: str) -> TextBuffer:
    buffer = TextBuffer()
    for ch in text:
        buffer.apply(TextEdit(INSERT, ch))
    return buffer


def test_the_module_imports_neither_qt_nor_numpy():
    source = Path(text_edit.__file__).read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert not names & {"PyQt5", "numpy"}


# Editing


def test_typing_inserts_at_the_caret_and_newline_is_a_character():
    buffer = _typed("ab\ncd")
    assert (buffer.text, buffer.caret) == ("ab\ncd", 5)
    buffer.apply(TextEdit(MOVE, unit=CHAR, direction=-1))
    buffer.apply(TextEdit(INSERT, "X"))
    assert buffer.text == "ab\ncXd"


@pytest.mark.parametrize(
    ("kind", "unit", "expected", "caret"),
    [
        (BACKSPACE, CHAR, "one twothree", 7),
        (DELETE, CHAR, "one two hree", 8),
        (BACKSPACE, WORD, "one three", 4),
        (DELETE, WORD, "one two ", 8),
    ],
)
def test_backspace_and_delete_by_character_and_by_word(kind, unit, expected, caret):
    buffer = TextBuffer("one two three")
    buffer.set_caret(8)
    buffer.apply(TextEdit(kind, unit=unit))
    assert (buffer.text, buffer.caret) == (expected, caret)


def test_backspace_at_the_start_and_delete_at_the_end_change_nothing():
    buffer = TextBuffer("ab")
    assert not buffer.apply(TextEdit(DELETE))
    buffer.set_caret(0)
    assert not buffer.apply(TextEdit(BACKSPACE))
    assert not buffer.can_undo


def test_word_moves_land_on_word_starts():
    text = "one  two\nthree"
    assert text_edit.word_boundary(text, 0, 1) == 5
    assert text_edit.word_boundary(text, 5, 1) == 9
    assert text_edit.word_boundary(text, 9, -1) == 5
    assert text_edit.word_boundary(text, 4, -1) == 0


def test_line_and_document_moves():
    buffer = TextBuffer("ab\ncde\nf")
    buffer.set_caret(4)
    buffer.apply(TextEdit(MOVE, unit=LINE, direction=-1))
    assert buffer.caret == 3
    buffer.apply(TextEdit(MOVE, unit=LINE, direction=1))
    assert buffer.caret == 6
    buffer.apply(TextEdit(MOVE, unit=DOCUMENT, direction=-1))
    assert buffer.caret == 0


def test_shift_moves_select_and_typing_replaces_the_selection():
    buffer = TextBuffer("hello world")
    buffer.set_caret(0)
    for _ in range(5):
        buffer.apply(TextEdit(MOVE, unit=CHAR, direction=1, extend=True))
    assert buffer.selected_text() == "hello"
    buffer.apply(TextEdit(INSERT, "J"))
    assert (buffer.text, buffer.caret, buffer.selection()) == ("J world", 1, None)


def test_a_plain_arrow_collapses_the_selection_to_the_side_it_points():
    buffer = TextBuffer("abcdef")
    buffer.select(1, 4)
    buffer.apply(TextEdit(MOVE, unit=CHAR, direction=-1))
    assert (buffer.caret, buffer.selection()) == (1, None)


def test_select_all_then_backspace_empties_it():
    buffer = TextBuffer("abc\ndef")
    buffer.apply(TextEdit(SELECT_ALL))
    assert buffer.selected_text() == "abc\ndef"
    buffer.apply(TextEdit(BACKSPACE))
    assert buffer.text == ""


def test_cut_returns_the_selection_and_removes_it():
    buffer = TextBuffer("abcdef")
    buffer.select(2, 4)
    assert buffer.cut() == "cd"
    assert buffer.text == "abef"
    assert buffer.cut() == ""


def test_word_at_selects_the_word_or_the_space_run():
    assert word_at("one  two", 1) == (0, 3)
    assert word_at("one  two", 4) == (3, 5)
    assert word_at("one\ntwo", 5) == (4, 7)
    assert word_at("", 0) == (0, 0)


# Undo


def test_typing_abc_is_one_undo_step():
    buffer = _typed("abc")
    assert buffer.undo()
    assert buffer.text == ""
    assert not buffer.can_undo
    assert buffer.redo()
    assert (buffer.text, buffer.caret) == ("abc", 3)


def test_insert_then_backspace_is_two_steps():
    buffer = _typed("abc")
    buffer.apply(TextEdit(BACKSPACE))
    buffer.apply(TextEdit(BACKSPACE))
    buffer.undo()
    assert buffer.text == "abc"
    buffer.undo()
    assert buffer.text == ""


def test_a_caret_move_ends_the_run():
    buffer = _typed("ab")
    buffer.apply(TextEdit(MOVE, unit=CHAR, direction=-1))
    buffer.apply(TextEdit(INSERT, "X"))
    buffer.undo()
    assert buffer.text == "ab"
    buffer.undo()
    assert buffer.text == ""


def test_each_paste_and_each_cut_is_its_own_step():
    buffer = _typed("ab")
    buffer.apply(TextEdit(INSERT, "PP", paste=True))
    buffer.apply(TextEdit(INSERT, "QQ", paste=True))
    buffer.apply(TextEdit(INSERT, "c"))
    buffer.select(0, 2)
    buffer.apply(TextEdit(CUT))
    history = []
    while buffer.undo():
        history.append(buffer.text)
    assert history == ["abPPQQc", "abPPQQ", "abPP", "ab", ""]


def test_a_new_edit_clears_redo():
    buffer = _typed("ab")
    buffer.undo()
    buffer.apply(TextEdit(INSERT, "z"))
    assert not buffer.can_redo


# Caret stops


@pytest.mark.parametrize(
    "options",
    [{}, {"letter_spacing": 5}, {"align": "centre"}, {"rendering": "smooth"}],
    ids=["plain", "spaced", "centred", "smooth"],
)
def test_caret_stops_agree_with_the_layout(options):
    """The first stop of each line is its pen x and the last within a pixel
    of its advance, both measured by `layout`'s own per-line boxes."""
    text = "Hello\nW"
    stop_options = {k: v for k, v in options.items() if k != "rendering"}
    stops = caret_stops(text, BUILTIN_FACE, 16, **stop_options)
    laid_out = text_render.layout(text, BUILTIN_FACE, 16, **options)
    assert [line.start for line in stops] == [0, 6]
    for stop, line in zip(stops, laid_out.lines):
        pen_x = line.box.x + laid_out.offset.x
        assert abs(stop.xs[0] - pen_x) <= 1
        assert abs(stop.xs[-1] - (line.box.right + laid_out.offset.x)) <= 1
        assert stop.top == line.box.y + laid_out.offset.y
        assert stop.height == line.box.h


def test_an_empty_text_has_one_stop_at_the_origin_a_line_high():
    (stop,) = caret_stops("", BUILTIN_FACE, 16)
    ascent, descent = text_render._metrics(text_render._load_font(BUILTIN_FACE, 16))
    assert (stop.start, stop.xs, stop.top, stop.height) == (0, (0,), 0, ascent + descent)


def test_stops_increase_along_a_line():
    (stop,) = caret_stops("Wide", BUILTIN_FACE, 24)
    assert list(stop.xs) == sorted(stop.xs) and len(set(stop.xs)) == 5


def test_up_and_down_keep_the_x_and_clamp_at_the_ends():
    stops = caret_stops("abcdef\nab\nabcdef", BUILTIN_FACE, 16)
    assert vertical_target(stops, 5, 1) == 9
    assert vertical_target(stops, 9, 1) == 12
    assert vertical_target(stops, 2, -1) == 0
    assert vertical_target(stops, 14, 1) == 16


def test_a_point_maps_to_its_nearest_stop():
    stops = caret_stops("ab\ncd", BUILTIN_FACE, 16)
    second = stops[1]
    assert index_at(stops, second.xs[1] + 0.2, second.top + 1) == 4
    assert index_at(stops, -50, -50) == 0


def test_selection_boxes_span_each_line_selected():
    stops = caret_stops("abc\ndef", BUILTIN_FACE, 16)
    boxes = selection_boxes(stops, 1, 6)
    assert len(boxes) == 2
    assert boxes[0][0] == stops[0].xs[1]
    assert boxes[1][0] == stops[1].xs[0] and boxes[1][2] == stops[1].xs[2] - stops[1].xs[0]
    assert selection_boxes(stops, 2, 2) == ()
